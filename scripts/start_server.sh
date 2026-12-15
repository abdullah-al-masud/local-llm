#!/usr/bin/env bash
# scripts/start_server.sh
# ==============================================================================
# Launch Script for Primary Agent LLM Server (dynamic model discovery)
# Default Port: 8080 (OpenAI-compatible /v1/chat/completions)
#
# Models are discovered at runtime from MODEL_DIR (LOCAL_LLM_MODEL_DIR) via
# scripts/gguf_info.py, which reads GGUF headers only (arch, block count,
# context capability, quant, size) — no model load, no hardcoded roster.
# Split GGUF shards are grouped automatically. Interactive model + VRAM
# (GPU-layer) selection; the model menu defaults to the largest file on disk
# (best quantization of the discovered roster).
#
# Qwen4-35B-A3B-family models (filename heuristic: contains "qwen4"/"35b-a3b";
# they ship MTP draft weights) also offer speed modes, merged from the retired
# start_qwen4.sh on 2026-12-14:
#   baseline = q8_0 KV, no speculation        (stable, ~120 tok/s)
#   maxspeed = MTP n-max 2 + q4_0 KV + -bs    (fastest, +24-61% decode)
#   ngram    = ngram-mod speculation, q8_0 KV (VRAM-neutral)
# Safety merged too: already-running guard, VRAM-free wait, health check, logs.
#
# NOTE: maxspeed MTP at 256k is most reliable on llama.cpp b13200+. On b13185
#   (installed) the MTP draft context OOMs at ~130k-token depth (F-002); use
#   baseline for deep sessions or upgrade llama.cpp. See docs/performance/.
#
# Env overrides (skip prompts / script it):
#   LLM_MODEL=<n|substring|path>   model selection: menu number, case-insensitive
#                                  substring of name/alias/path, or a GGUF file
#                                  path. If a substring matches several quants of
#                                  the same model, the largest file wins.
#   LLM_VRAM=22                     target VRAM GB (skip prompt)
#   LLM_KV=baseline|maxspeed|ngram  Qwen4 speed mode (default maxspeed)
#   LLM_CTX=131072                  override context window
#   LLM_MTP_DRAFTS=2                MTP draft count
#   LLM_DRY_RUN=1                   resolve selection + print config, don't launch
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared, env-overridable paths: MODEL_DIR, LOG_DIR, BIN_DIR, PATH (see config.env.example).
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

PORT=8080
HOST="0.0.0.0"

DRY="${LLM_DRY_RUN:-0}"

# ---- 0. Discover models in MODEL_DIR (GGUF headers only; no model load) ----
if ! command -v python3 >/dev/null 2>&1; then
    echo "[!] python3 is required for model discovery (scripts/gguf_info.py)." >&2
    exit 1
fi
if [ ! -d "${MODEL_DIR}" ]; then
    echo "[!] MODEL_DIR does not exist: ${MODEL_DIR}" >&2
    echo "    Set LOCAL_LLM_MODEL_DIR (env or config.env) and retry." >&2
    exit 1
fi

MODEL_TSV="$(python3 "${SCRIPT_DIR}/gguf_info.py" --all --tsv "${MODEL_DIR}")" || MODEL_TSV=""
if [ -z "${MODEL_TSV}" ]; then
    echo "[!] No GGUF models discovered under ${MODEL_DIR}." >&2
    echo "    Run ./scripts/download_models.sh or set LOCAL_LLM_MODEL_DIR." >&2
    exit 1
fi

# TSV columns: path, display, arch, quant, size_gb, layers, ctx, alias
MODEL_PATHS=(); MODEL_DISPLAY=(); MODEL_QUANTS=()
MODEL_SIZES=(); MODEL_LAYERS=(); MODEL_CTXS=(); MODEL_ALIASES=()
while IFS=$'\t' read -r p d a q sg l c al; do
    MODEL_PATHS+=("$p"); MODEL_DISPLAY+=("$d"); MODEL_QUANTS+=("$q")
    MODEL_SIZES+=("$sg"); MODEL_LAYERS+=("$l"); MODEL_CTXS+=("$c")
    MODEL_ALIASES+=("$al")
done <<< "${MODEL_TSV}"

# Default selection = largest model by on-disk size (GB column, col 5).
# One awk pass over the TSV; MODEL_TSV is non-empty (checked above).
DEFAULT_CHOICE="$(printf '%s\n' "${MODEL_TSV}" | awk -F'\t' '
    BEGIN { max = -1; idx = 1 }
    { s = $5 + 0; if (s > max) { max = s; idx = NR } }
    END { print idx }')"

# ---- Already-running guard (fail fast, merged from start_qwen4.sh) ----
if [ "${DRY}" != "1" ] && pgrep -f llama-server >/dev/null 2>&1; then
    echo "[!] llama-server is already running:"
    pgrep -af llama-server || true
    echo "    Stop it first:  pkill -TERM -f llama-server"
    exit 1
fi

# ---- Qwen4 speed-mode resolution (merged from start_qwen4.sh) ----
KV_MODE="${LLM_KV:-maxspeed}"

KV="q8_0"          # KV cache type (q8_0 baseline/ngram, q4_0 maxspeed)
SPEC_ARGS=()       # speculative-decoding flags
BS_ARGS=()         # -bs (GPU/backend sampling, byte-identical) when set
LOG="${LOG_DIR}/llama-server.log"

# ---- 1. Model selection (dynamic; resolution shared with benchmark.sh) ----
echo "================================================================="
echo "Local LLM Inference Server (Port: ${PORT})"
echo "================================================================="
echo "Models discovered in ${MODEL_DIR}:"
_i=0
for _p in "${MODEL_PATHS[@]}"; do
    printf "  %d) %s" "$((_i + 1))" "${MODEL_DISPLAY[$_i]}"
    if [ -n "${MODEL_QUANTS[$_i]}" ]; then printf "  [%s]" "${MODEL_QUANTS[$_i]}"; fi
    printf "  %s GB" "${MODEL_SIZES[$_i]}"
    if [ -n "${MODEL_LAYERS[$_i]}" ]; then printf "  %s blocks" "${MODEL_LAYERS[$_i]}"; fi
    if [ -n "${MODEL_CTXS[$_i]}" ]; then printf "  cap ctx<=%s" "${MODEL_CTXS[$_i]}"; fi
    if [ "$((_i + 1))" -eq "${DEFAULT_CHOICE}" ]; then printf "  <- default (largest)"; fi
    printf "\n"
    _i=$((_i + 1))
done
echo ""

if [ -z "${LLM_MODEL:-}" ] && [ "${DRY}" != "1" ] && [ -t 0 ]; then
    if [ "${#MODEL_PATHS[@]}" -eq 1 ]; then
        model_choice=1
    else
        read -rp "Choice [1-${#MODEL_PATHS[@]}, default: ${DEFAULT_CHOICE} (largest)]: " model_choice
        model_choice="${model_choice:-${DEFAULT_CHOICE}}"
    fi
else
    model_choice="${LLM_MODEL:-${DEFAULT_CHOICE}}"
    echo "[*] Model selection: ${model_choice}"
fi

# Resolution (number / substring / file path; largest file wins between quants
# of the same model). On failure gguf_info.py prints the menu to stderr.
MODEL_ROW="$(python3 "${SCRIPT_DIR}/gguf_info.py" --all --resolve "${model_choice}" "${MODEL_DIR}")" || exit 1
IFS=$'\t' read -r ACTIVE_MODEL MODEL_NAME MODEL_ARCH MODEL_QUANT \
    MODEL_SIZE_GB MODEL_LAYERS MODEL_CTX MODEL_ALIAS <<< "${MODEL_ROW}"

if [ ! -f "${ACTIVE_MODEL}" ]; then
    echo "[!] Error: Model file not found at ${ACTIVE_MODEL}."
    echo "    Please run './scripts/download_models.sh' first."
    exit 1
fi

# Integer GB of weights (on-disk size) for the VRAM layer calculation.
WEIGHT_TOTAL_GB="${MODEL_SIZE_GB%.*}"
if [ -z "${WEIGHT_TOTAL_GB}" ] || [ "${WEIGHT_TOTAL_GB}" -lt 1 ]; then
    WEIGHT_TOTAL_GB=1
fi

# Block count drives the dynamic layer calculator; when metadata is missing,
# assume full offload (-ngl 99) and let llama-server report if it cannot fit.
if [ -z "${MODEL_LAYERS}" ]; then
    echo "[!] Warning: block count not detected for ${MODEL_NAME}; assuming full offload (-ngl 99)."
    TOTAL_LAYERS=99
else
    TOTAL_LAYERS="${MODEL_LAYERS}"
fi

# Qwen4-family heuristic: those models ship MTP draft weights and get the
# speed-mode menu (baseline/maxspeed/ngram) merged from start_qwen4.sh.
lf_model="$(printf '%s %s %s' "${ACTIVE_MODEL}" "${MODEL_NAME}" "${MODEL_ALIAS}" | tr '[:upper:]' '[:lower:]')"
IS_QWEN4=0
case "${lf_model}" in
    *qwen4*|*35b-a3b*) IS_QWEN4=1 ;;
esac

# Reference-roster context tuning (machine defaults, not model hard limits):
#   Qwen4 family    -> 256k default (capability is 1M; 256k keeps KV sane)
#   everything else -> 32k default for safe full-offload KV sizing.
# The detected capability always caps the default; LLM_CTX overrides all.
if [ "${IS_QWEN4}" = "1" ]; then
    MAX_CTX=262144
else
    MAX_CTX=32768
fi
if [ -n "${MODEL_CTX}" ] && [ "${MODEL_CTX}" -lt "${MAX_CTX}" ]; then
    MAX_CTX="${MODEL_CTX}"
fi
# LLM_CTX passes through even when it exceeds the model's detected cap:
# upstream llama.cpp only warns "possible training context overflow" and
# continues (src/llama-context.cpp), and some GGUFs ship YaRN scaling that
# legitimately stretches the trained range. Warn, but do not clamp or fail.
if [[ "${LLM_CTX:-}" =~ ^[0-9]+$ ]] && [[ "${MODEL_CTX:-}" =~ ^[0-9]+$ ]] && [ "${LLM_CTX}" -gt "${MODEL_CTX}" ]; then
    echo "[!] Warning: LLM_CTX=${LLM_CTX} exceeds detected model cap ${MODEL_CTX}."
    echo "[!]         llama.cpp will warn 'possible training context overflow' and continue;"
    echo "[!]         quality may degrade past the trained range (RoPE extrapolation)."
    echo "[!]         Passing through (legitimate for YaRN-stretched GGUFs)."
fi
# Effective ctx honors LLM_CTX (same precedence as the launch flag below).
EFFECTIVE_CTX="${LLM_CTX:-${MAX_CTX}}"
if [ -n "${MODEL_CTX}" ] && [ "${MODEL_CTX}" != "${EFFECTIVE_CTX}" ]; then
    echo "[*] Selected: ${MODEL_NAME} [${MODEL_QUANT:-?}] ${MODEL_SIZE_GB} GB, ${TOTAL_LAYERS} blocks, ctx ${EFFECTIVE_CTX} (model cap ${MODEL_CTX})"
else
    echo "[*] Selected: ${MODEL_NAME} [${MODEL_QUANT:-?}] ${MODEL_SIZE_GB} GB, ${TOTAL_LAYERS} blocks, ctx ${EFFECTIVE_CTX}"
fi

# ---- Qwen4 speed mode: interactive prompt (skipped if LLM_KV set or non-tty) ----
if [ "${IS_QWEN4}" = "1" ]; then
    if [ -z "${LLM_KV:-}" ] && [ -t 0 ] && [ "${DRY}" != "1" ]; then
        echo ""
        echo "Qwen4 speed mode:"
        echo "  1) baseline  (q8_0 KV, no speculation)   - stable, ~120 tok/s"
        echo "  2) maxspeed  (MTP n2 + q4_0 KV + -bs)    - fastest, +24-61%*"
        echo "  3) ngram     (ngram-mod, q8_0 KV)        - VRAM-neutral"
        echo "  *maxspeed MTP OOMs at ~130k depth on b13185 (F-002); use baseline for deep sessions."
        read -rp "Speed mode [1-3, default: 2]: " speed_choice
        speed_choice="${speed_choice:-2}"
        case "${speed_choice}" in
            1) KV_MODE="baseline" ;;
            3) KV_MODE="ngram" ;;
            *) KV_MODE="maxspeed" ;;
        esac
    fi
    case "${KV_MODE}" in
        baseline)
            KV="q8_0"; LOG="${LOG_DIR}/llama-server.log"
            echo "[*] Qwen4 mode: BASELINE (q8_0 KV, no speculation)."
            ;;
        ngram)
            KV="q8_0"
            SPEC_ARGS+=(--spec-type ngram-mod)
            SPEC_ARGS+=(--spec-ngram-mod-n-max "${LLM_NGRAM_NMAX:-64}")
            SPEC_ARGS+=(--spec-ngram-mod-n-min "${LLM_NGRAM_NMIN:-48}")
            SPEC_ARGS+=(--spec-ngram-mod-n-match "${LLM_NGRAM_NMATCH:-24}")
            LOG="${LOG_DIR}/llama-server-ngram.log"
            echo "[*] Qwen4 mode: NGRAM (ngram-mod, q8_0 KV)."
            ;;
        *)
            KV="q4_0"
            SPEC_ARGS+=(--spec-type draft-mtp)
            SPEC_ARGS+=(--spec-draft-n-max "${LLM_MTP_DRAFTS:-2}")
            SPEC_ARGS+=(--ubatch-size "${LLM_MTP_UBATCH:-256}")
            SPEC_ARGS+=(--batch-size "${LLM_MTP_BATCH:-1024}")
            SPEC_ARGS+=(--spec-draft-n-ubatch "${LLM_MTP_DRAFT_UBATCH:-64}")
            SPEC_ARGS+=(--spec-draft-sampling greedy)
            BS_ARGS=(-bs)
            LOG="${LOG_DIR}/llama-server-mtp.log"
            echo "[*] Qwen4 mode: MAX-SPEED (MTP n-max=${LLM_MTP_DRAFTS:-2}, q4_0 KV, -bs)."
            echo "[*]   WARNING: MTP draft ctx OOMs at ~130k depth on b13185 (F-002)."
            echo "[*]   baseline instead: re-run, pick mode 1, or set LLM_KV=baseline."
            ;;
    esac
fi

# ---- 2. Dynamic VRAM Budget Calculator ----
FREE_VRAM_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
FREE_VRAM_GB=$(( FREE_VRAM_MIB / 1024 ))
echo ""
echo "-----------------------------------------------------------------"
echo "GPU Memory Status: ${FREE_VRAM_GB} GB currently free on RTX 3090 Ti"
echo "-----------------------------------------------------------------"
echo "How much GPU VRAM (in GB) would you like to allocate to this LLM?"
echo "  - Enter '0' for CPU-only (0 GB VRAM, 100% in System RAM)"
echo "  - Enter a number between 4 and 23 (e.g. 8, 10, 12, 16, 22)"
echo "  - Press Enter to use current free memory safe default (${FREE_VRAM_GB} GB)"
if [ -z "${LLM_VRAM:-}" ] && [ "${DRY}" != "1" ]; then
    read -rp "Target VRAM (GB) [default: ${FREE_VRAM_GB}]: " TARGET_VRAM_GB
    TARGET_VRAM_GB="${TARGET_VRAM_GB:-$FREE_VRAM_GB}"
else
    TARGET_VRAM_GB="${LLM_VRAM:-$FREE_VRAM_GB}"
    echo "[*] Target VRAM: ${TARGET_VRAM_GB} GB"
fi

if ! [[ "${TARGET_VRAM_GB}" =~ ^[0-9]+$ ]]; then
    echo "[!] Invalid number: ${TARGET_VRAM_GB}. Defaulting to ${FREE_VRAM_GB}."
    TARGET_VRAM_GB="${FREE_VRAM_GB}"
fi

KV_RESERVE_GB=2
if [ "${TARGET_VRAM_GB}" -le 2 ]; then
    GPU_LAYERS=0
    CONTEXT_SIZE=16384
    echo "[*] Mode: CPU Only. 0 MB VRAM. Running 100% in 64 GB System RAM."
elif [ "${TARGET_VRAM_GB}" -ge 21 ]; then
    GPU_LAYERS=99
    CONTEXT_SIZE="${MAX_CTX}"
    echo "[*] Mode: Full GPU offload. ${GPU_LAYERS} layers, ${CONTEXT_SIZE} ctx."
else
    WEIGHT_VRAM_GB=$(( TARGET_VRAM_GB - KV_RESERVE_GB ))
    if [ "${WEIGHT_VRAM_GB}" -lt 1 ]; then WEIGHT_VRAM_GB=1; fi
    GPU_LAYERS=$(( (WEIGHT_VRAM_GB * TOTAL_LAYERS) / WEIGHT_TOTAL_GB ))
    if [ "${GPU_LAYERS}" -gt "${TOTAL_LAYERS}" ]; then GPU_LAYERS="${TOTAL_LAYERS}"; fi
    CONTEXT_SIZE=16384
    echo "[*] Mode: Dynamic Hybrid. ${GPU_LAYERS}/${TOTAL_LAYERS} layers, ${CONTEXT_SIZE} ctx."
fi

# Optional context override, e.g.: LLM_CTX=131072 ./scripts/start_server.sh
CONTEXT_SIZE="${LLM_CTX:-${CONTEXT_SIZE}}"

echo "================================================================="
echo "[*] Launching llama-server:"
echo "    - Model:          ${ACTIVE_MODEL}"
echo "    - GPU Layers:     ${GPU_LAYERS}"
echo "    - Context Window: ${CONTEXT_SIZE} tokens"
echo "    - KV Cache:       ${KV}"
echo "    - FlashAttention: Enabled"
echo "    - Prompt Caching: Enabled"
if [ "${#SPEC_ARGS[@]}" -gt 0 ]; then echo "    - Speculation:    ${SPEC_ARGS[*]}"; fi
if [ "${#BS_ARGS[@]}" -gt 0 ]; then echo "    - GPU sampling:   -bs"; fi
echo "    - Log:            ${LOG}"
echo "================================================================="

if [ "${DRY}" = "1" ]; then
    echo "[dry-run] LLM_DRY_RUN=1: selection resolved above; not launching."
    exit 0
fi

# ---- VRAM-free wait (merged from start_qwen4.sh): prevents 'failed to fit
# params' aborts when restarting quickly after a stop (23+ GB frees slowly). ----
VRAM_FREE_MIB=2000
VRAM_WAIT_S="${LLM_VRAM_WAIT:-180}"
_elapsed=0
while [ "${_elapsed}" -lt "${VRAM_WAIT_S}" ]; do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo 999999)
    if [ "${USED}" -lt "${VRAM_FREE_MIB}" ]; then
        echo "[+] VRAM free enough to start (used: ${USED} MiB after ${_elapsed}s)."
        break
    fi
    if [ $((_elapsed % 30)) -eq 0 ]; then
        echo "[*] Waiting for VRAM to free (used: ${USED} MiB, ${_elapsed}s/${VRAM_WAIT_S}s)..."
    fi
    sleep 2
    _elapsed=$((_elapsed + 2))
done

# ---- Live metrics monitor (restored) ----
# Polls llama-server's /metrics endpoint and renders one in-place updating line:
#   decode tok/s | prompt tok/s | spec-accept % | ctx peak | VRAM | busy slots
# Rates are deltas between polls, so they reflect current activity, not lifetime.
monitor_metrics() {
    local interval="$1"
    local prev_pred=0 prev_pred_s=0 prev_prompt=0 prev_prompt_s=0
    local prev_draft=0 prev_acc=0
    local pred pred_s prompt prompt_s draft acc ctx busy used total dec pr accr m
    while kill -0 "${PID}" 2>/dev/null; do
        m=$(curl -sf --max-time 2 "http://127.0.0.1:${PORT}/metrics" 2>/dev/null || true)
        if [ -n "${m}" ]; then
            read -r pred pred_s prompt prompt_s draft acc ctx busy <<<"$(
                printf '%s\n' "${m}" | awk '
                    /^llamacpp:tokens_predicted_total /              {pred=$2}
                    /^llamacpp:tokens_predicted_seconds_total /      {pred_s=$2}
                    /^llamacpp:prompt_tokens_total /                 {prompt=$2}
                    /^llamacpp:prompt_seconds_total /                {prompt_s=$2}
                    /^llamacpp:spec_decode_num_draft_tokens_total /  {draft=$2}
                    /^llamacpp:spec_decode_num_accepted_tokens_total /{acc=$2}
                    /^llamacpp:n_tokens_max /                        {ctx=$2}
                    /^llamacpp:requests_processing /                 {busy=$2}
                    END {printf "%d %d %d %d %d %d %d %d", pred, pred_s, prompt, prompt_s, draft, acc, ctx, busy}'
            )"
            read -r dec pr accr <<<"$(awk -v pred="${pred}" -v prev_pred="${prev_pred}" \
                -v pred_s="${pred_s}" -v prev_pred_s="${prev_pred_s}" \
                -v prompt="${prompt}" -v prev_prompt="${prev_prompt}" \
                -v prompt_s="${prompt_s}" -v prev_prompt_s="${prev_prompt_s}" \
                -v draft="${draft}" -v prev_draft="${prev_draft}" \
                -v acc="${acc}" -v prev_acc="${prev_acc}" 'BEGIN {
                ds  = pred_s - prev_pred_s
                dps = prompt_s - prev_prompt_s
                dd  = draft - prev_draft
                printf "%s %s %s",
                    (ds  > 0 ? sprintf("%.1f", (pred  - prev_pred)  / ds)  : "idle"),
                    (dps > 0 ? sprintf("%.0f", (prompt - prev_prompt) / dps) : "-"),
                    (dd  > 0 ? sprintf("%.0f%%", 100 * (acc - prev_acc) / dd) : "-")
            }')"
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)
            total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)
            printf '\r\033[K[live] decode %s tok/s | prompt %s tok/s | spec accept %s | ctx peak %s | VRAM %s/%s MiB | busy %s   ' \
                "${dec}" "${pr}" "${accr}" "${ctx:-?}" "${used:-?}" "${total:-?}" "${busy:-?}"
        else
            printf '\r\033[K[live] (metrics not reachable yet)   '
        fi
        prev_pred="${pred:-0}"; prev_pred_s="${pred_s:-0}"
        prev_prompt="${prompt:-0}"; prev_prompt_s="${prompt_s:-0}"
        prev_draft="${draft:-0}"; prev_acc="${acc:-0}"
        sleep "${interval}"
    done
    printf '\n'
}

# ---- Launch: background + log + health check + wait (Ctrl+C reaches the server) ----
llama-server \
    --model "${ACTIVE_MODEL}" \
    --alias "${MODEL_ALIAS},coder-primary" \
    --host "${HOST}" \
    --port "${PORT}" \
    -ngl "${GPU_LAYERS}" \
    -c "${CONTEXT_SIZE}" \
    -np 1 \
    -ctk "${KV}" \
    -ctv "${KV}" \
    -fa on \
    ${BS_ARGS[@]+"${BS_ARGS[@]}"} \
    --cache-prompt \
    --metrics \
    ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
    > "${LOG}" 2>&1 &

PID=$!
echo "[*] llama-server started (PID ${PID}), log: ${LOG}"
echo "[*] Waiting for model load..."

for _ in $(seq 1 60); do
    # -f: fail on HTTP >= 400 so a still-loading (503) or dying server is not
    # reported as ready (fixes the false "Server ready" from start_qwen4.sh).
    if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        N_CTX=$(curl -s "http://127.0.0.1:${PORT}/props" \
            | python3 -c "import json,sys; print(json.load(sys.stdin)['default_generation_settings']['n_ctx'])" 2>/dev/null || echo '?')
        echo "[+] Server ready. n_ctx = ${N_CTX}"
        break
    fi
    sleep 2
done

echo "[*] Server running in foreground. Press Ctrl+C to stop."
echo "[*] Live log (from another terminal):  tail -f ${LOG}"

# ---- Live metrics monitor: one updating line while the server runs ----
MONITOR_INTERVAL="${LLM_MONITOR_INTERVAL:-2}"
MON_PID=""
if [ "${LLM_MONITOR:-1}" != "0" ] && [ "${MONITOR_INTERVAL}" != "0" ]; then
    monitor_metrics "${MONITOR_INTERVAL}" &
    MON_PID=$!
    # shellcheck disable=SC2064
    trap "[ -n \"\${MON_PID}\" ] && kill \"\${MON_PID}\" 2>/dev/null || true" EXIT
fi

RC=0
wait "${PID}" || RC=$?
if [ "${RC}" -ne 0 ]; then
    echo "[!] llama-server exited with code ${RC} — check log: tail -50 ${LOG}"
fi
exit "${RC}"