#!/usr/bin/env bash
# scripts/start_server.sh
# ==============================================================================
# Launch Script for Primary Agent LLM Server (RTX 3090 Ti Optimized)
# Default Port: 8080 (OpenAI-compatible /v1/chat/completions)
#
# Flexible multi-model launcher: interactive model + VRAM (GPU-layer) selection.
# Qwen4-35B-A3B (choice 3) also supports speed modes, merged from the retired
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
#   HELPME_MODEL=3                     model non-interactively (1/2/3)
#   HELPME_VRAM=22                     target VRAM GB (skip prompt)
#   HELPME_KV=baseline|maxspeed|ngram  Qwen4 speed mode (default maxspeed)
#   HELPME_CTX=131072                  override context window
#   HELPME_MTP_DRAFTS=2                MTP draft count
#   HELPME_MONITOR=0                   disable the live metrics monitor
#   HELPME_MONITOR_INTERVAL=2          metrics poll interval in seconds
#   (legacy) HELPME_NOMTP=1 / HELPME_NGRAM=1 map to HELPME_KV baseline/ngram
# ==============================================================================
set -euo pipefail

# Shared, env-overridable paths: MODEL_DIR, LOG_DIR, BIN_DIR, PATH (see config.env.example).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

PORT=8080
HOST="0.0.0.0"

# Target model paths
MODEL_QWEN="${MODEL_DIR}/qwen2.5-coder-32b-instruct-q4_k_m.gguf"
MODEL_R1="${MODEL_DIR}/DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf"
# Qwen 4 35B A3B: prioritize UD-IQ4_XS if present, fallback to UD-IQ3_S
MODEL_QWEN4_IQ4="${MODEL_DIR}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MODEL_QWEN4_IQ3="${MODEL_DIR}/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"

if [ -f "${MODEL_QWEN4_IQ4}" ]; then
    MODEL_QWEN4="${MODEL_QWEN4_IQ4}"
    QWEN4_DESC="Qwen 4 35B A3B UD-IQ4_XS (4-bit Flagship, fits 24GB VRAM)"
    WEIGHT_TOTAL_GB=30
else
    MODEL_QWEN4="${MODEL_QWEN4_IQ3}"
    QWEN4_DESC="Qwen 4 35B A3B UD-IQ3_S (35B MoE Flagship)"
    WEIGHT_TOTAL_GB=28
fi

# ---- Already-running guard (fail fast, merged from start_qwen4.sh) ----
if pgrep -f llama-server >/dev/null 2>&1; then
    echo "[!] llama-server is already running:"
    pgrep -af llama-server || true
    echo "    Stop it first:  pkill -TERM -f llama-server"
    exit 1
fi

# ---- Qwen4 speed-mode resolution (merged from start_qwen4.sh) ----
# Legacy env mapping: HELPME_NOMTP/HELPME_NGRAM -> HELPME_KV
if [ -z "${HELPME_KV:-}" ]; then
    if [ "${HELPME_NOMTP:-0}" = "1" ]; then KV_MODE="baseline"
    elif [ "${HELPME_NGRAM:-0}" = "1" ]; then KV_MODE="ngram"
    else KV_MODE="maxspeed"; fi
else
    KV_MODE="${HELPME_KV}"
fi

KV="q8_0"          # KV cache type (q8_0 baseline/ngram, q4_0 maxspeed)
SPEC_ARGS=()       # speculative-decoding flags
BS_ARGS=()         # -bs (GPU/backend sampling, byte-identical) when set
LOG="${LOG_DIR}/llama-server.log"

# ---- 1. Model selection ----
echo "================================================================="
echo "Local LLM Inference Server (Port: ${PORT})"
echo "================================================================="
echo "Select model to run:"
echo "1) Qwen 2.5 Coder 32B Instruct (Default daily driver agent)"
echo "2) DeepSeek R1 Distill Qwen 32B (Deep reasoning & thinking model)"
echo "3) ${QWEN4_DESC}"
if [ -z "${HELPME_MODEL:-}" ]; then
    read -rp "Choice [1-3, default: 3]: " model_choice
    model_choice="${model_choice:-3}"
else
    model_choice="${HELPME_MODEL}"
    echo "[*] Model (HELPME_MODEL): ${model_choice}"
fi

if [ "$model_choice" = "2" ]; then
    ACTIVE_MODEL="${MODEL_R1}"
    MODEL_ALIAS="deepseek-r1-distill-qwen-32b"
    MAX_CTX=32768
    TOTAL_LAYERS=64
    WEIGHT_TOTAL_GB=19
    IS_QWEN4=0
elif [ "$model_choice" = "3" ]; then
    ACTIVE_MODEL="${MODEL_QWEN4}"
    MODEL_ALIAS="qwen4-35b-a3b,qwen4"
    # 256k context default (hybrid linear attention); override with HELPME_CTX
    MAX_CTX=262144
    TOTAL_LAYERS=40
    IS_QWEN4=1
else
    ACTIVE_MODEL="${MODEL_QWEN}"
    MODEL_ALIAS="qwen2.5-coder-32b-instruct"
    MAX_CTX=32768
    TOTAL_LAYERS=64
    WEIGHT_TOTAL_GB=19
    IS_QWEN4=0
fi

if [ ! -f "${ACTIVE_MODEL}" ]; then
    echo "[!] Error: Model file not found at ${ACTIVE_MODEL}."
    echo "    Please run './scripts/download_models.sh' first."
    exit 1
fi

# ---- Qwen4 speed mode: interactive prompt (skipped if HELPME_KV set or non-tty) ----
if [ "${IS_QWEN4}" = "1" ]; then
    if [ -z "${HELPME_KV:-}" ] && [ -t 0 ]; then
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
            SPEC_ARGS+=(--spec-ngram-mod-n-max "${HELPME_NGRAM_NMAX:-64}")
            SPEC_ARGS+=(--spec-ngram-mod-n-min "${HELPME_NGRAM_NMIN:-48}")
            SPEC_ARGS+=(--spec-ngram-mod-n-match "${HELPME_NGRAM_NMATCH:-24}")
            LOG="${LOG_DIR}/llama-server-ngram.log"
            echo "[*] Qwen4 mode: NGRAM (ngram-mod, q8_0 KV)."
            ;;
        *)
            KV="q4_0"
            SPEC_ARGS+=(--spec-type draft-mtp)
            SPEC_ARGS+=(--spec-draft-n-max "${HELPME_MTP_DRAFTS:-2}")
            SPEC_ARGS+=(--ubatch-size "${HELPME_MTP_UBATCH:-256}")
            SPEC_ARGS+=(--batch-size "${HELPME_MTP_BATCH:-1024}")
            SPEC_ARGS+=(--spec-draft-n-ubatch "${HELPME_MTP_DRAFT_UBATCH:-64}")
            SPEC_ARGS+=(--spec-draft-sampling greedy)
            BS_ARGS=(-bs)
            LOG="${LOG_DIR}/llama-server-mtp.log"
            echo "[*] Qwen4 mode: MAX-SPEED (MTP n-max=${HELPME_MTP_DRAFTS:-2}, q4_0 KV, -bs)."
            echo "[*]   WARNING: MTP draft ctx OOMs at ~130k depth on b13185 (F-002)."
            echo "[*]   baseline instead: re-run, pick mode 1, or set HELPME_KV=baseline."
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
if [ -z "${HELPME_VRAM:-}" ]; then
    read -rp "Target VRAM (GB) [default: ${FREE_VRAM_GB}]: " TARGET_VRAM_GB
    TARGET_VRAM_GB="${TARGET_VRAM_GB:-$FREE_VRAM_GB}"
else
    TARGET_VRAM_GB="${HELPME_VRAM}"
    echo "[*] Target VRAM (HELPME_VRAM): ${TARGET_VRAM_GB} GB"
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

# Optional context override, e.g.: HELPME_CTX=131072 ./scripts/start_server.sh
CONTEXT_SIZE="${HELPME_CTX:-${CONTEXT_SIZE}}"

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

# ---- VRAM-free wait (merged from start_qwen4.sh): prevents 'failed to fit
# params' aborts when restarting quickly after a stop (23+ GB frees slowly). ----
VRAM_FREE_MIB=2000
VRAM_WAIT_S="${HELPME_VRAM_WAIT:-180}"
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
MONITOR_INTERVAL="${HELPME_MONITOR_INTERVAL:-2}"
MON_PID=""
if [ "${HELPME_MONITOR:-1}" != "0" ] && [ "${MONITOR_INTERVAL}" != "0" ]; then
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