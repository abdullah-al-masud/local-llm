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
# The VRAM prompt defaults to 24 GB (full card); LLM_VRAM overrides.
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
#   LLM_CTX=320k|512k|524288       context window: raw token count or shorthand
#                                  (any Nk/Nm, e.g. 100k, 320k, 1m). Skips the
#                                  interactive prompt (default when unset: 256k).
#   LLM_MTP_DRAFTS=2                MTP draft count
#   LLM_MTP_UBATCH=512              prefill micro-batch size (maxspeed default)
#   LLM_VISION=0                    disable vision (ON by default: attaches a
#                                  multimodal projector (mmproj-*.gguf) found
#                                  next to the model or in MODEL_DIR, so image
#                                  inputs work — Qwen4-35B-A3B is natively
#                                  multimodal; ~0.9 GB extra VRAM for F16)
#   LLM_MMPROJ=/path/to/mmproj.gguf explicit projector path (overrides search)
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

# ---- Vision (multimodal) projector — ON by default; opt out via LLM_VISION=0 ----
# Qwen4-35B-A3B is natively multimodal (image-text-to-text); vision needs the
# companion projector file (mmproj-F16.gguf, ~858 MB) passed as --mmproj.
# Search order: explicit $LLM_MMPROJ -> same dir as the model -> MODEL_DIR root;
# prefers mmproj-F16.gguf, then mmproj-BF16.gguf, then any mmproj-*.gguf.
MMPROJ=""
MM_ARGS=()
if [ -n "${LLM_MMPROJ:-}" ]; then
    if [ -f "${LLM_MMPROJ}" ]; then
        MMPROJ="${LLM_MMPROJ}"
    else
        echo "[!] LLM_MMPROJ not found: ${LLM_MMPROJ} — continuing text-only."
    fi
fi
if [ -z "${MMPROJ}" ] && [ "${LLM_VISION:-1}" = "1" ]; then
    _model_dir="$(dirname "${ACTIVE_MODEL}")"
    for _pref in mmproj-F16.gguf mmproj-BF16.gguf; do
        for _d in "${_model_dir}" "${MODEL_DIR}"; do
            if [ -f "${_d}/${_pref}" ]; then MMPROJ="${_d}/${_pref}"; break 2; fi
        done
    done
    if [ -z "${MMPROJ}" ]; then
        for _d in "${_model_dir}" "${MODEL_DIR}"; do
            for _f in "${_d}"/mmproj-*.gguf; do
                if [ -f "${_f}" ]; then MMPROJ="${_f}"; break 2; fi
            done
        done
    fi
    if [ -z "${MMPROJ}" ]; then
        echo "[!] Vision enabled but no mmproj-*.gguf found next to the model or in"
        echo "[!]   ${MODEL_DIR}. Continuing text-only. Download one with:"
        echo "[!]   hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir ${MODEL_DIR}"
    fi
fi
if [ -n "${MMPROJ}" ]; then
    MM_ARGS=(--mmproj "${MMPROJ}")
    echo "[*] Vision enabled: projector ${MMPROJ} (~0.9 GB extra VRAM; image inputs now supported)."
fi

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
# ---- Context window selection: free-form Nk/Nm or raw tokens (default 256k) ----
# LLM_CTX accepts a raw token count or a shorthand (e.g. 320k, 1m). When unset
# and interactive, prompt for the exact value; non-tty / dry-run falls back to
# 256k for Qwen4. The warning below still applies when it exceeds MODEL_CTX.
if [[ "${LLM_CTX:-}" =~ ^([0-9]+)[kK]$ ]]; then
    LLM_CTX=$(( ${BASH_REMATCH[1]} * 1024 ))
elif [[ "${LLM_CTX:-}" =~ ^([0-9]+)[mM]$ ]]; then
    LLM_CTX=$(( ${BASH_REMATCH[1]} * 1024 * 1024 ))
fi
if [ -z "${LLM_CTX:-}" ] && [ "${IS_QWEN4}" = "1" ]; then
    if [ -t 0 ] && [ "${DRY}" != "1" ]; then
        echo ""
        echo "Context window size - enter any multiple of k (e.g. 100k, 200k, 320k),"
        echo "a multiple of m (e.g. 1m), or a raw token count."
        echo "KV cache VRAM grows ~linearly with ctx: 256k measured ~23.7 GB total"
        echo "with MTP+vision (fits a 24 GB card); beyond that use partial offload."
        while :; do
            read -rp "Context window [default: 256k]: " ctx_input
            ctx_input="${ctx_input//[[:space:]]/}"
            if [ -z "${ctx_input}" ]; then
                LLM_CTX=262144
                break
            elif [[ "${ctx_input}" =~ ^([0-9]+)[kK]$ ]]; then
                LLM_CTX=$(( ${BASH_REMATCH[1]} * 1024 ))
                break
            elif [[ "${ctx_input}" =~ ^([0-9]+)[mM]$ ]]; then
                LLM_CTX=$(( ${BASH_REMATCH[1]} * 1024 * 1024 ))
                break
            elif [[ "${ctx_input}" =~ ^[0-9]+$ ]]; then
                LLM_CTX="${ctx_input}"
                break
            else
                echo "  Invalid '${ctx_input}'. Use e.g. 100k, 320k, 1m, or a raw token count."
            fi
        done
    else
        LLM_CTX=262144
    fi
    echo "[*] Context window: ${LLM_CTX} tokens."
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
            SPEC_ARGS+=(--ubatch-size "${LLM_MTP_UBATCH:-512}")
            SPEC_ARGS+=(--batch-size "${LLM_MTP_BATCH:-1024}")
            SPEC_ARGS+=(--spec-draft-n-ubatch "${LLM_MTP_DRAFT_UBATCH:-64}")
            SPEC_ARGS+=(--spec-draft-sampling greedy)
            BS_ARGS=(-bs)
            LOG="${LOG_DIR}/llama-server-mtp.log"
            echo "[*] Qwen4 mode: MAX-SPEED (MTP n-max=${LLM_MTP_DRAFTS:-2}, ubatch=${LLM_MTP_UBATCH:-512}, q4_0 KV, -bs)."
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
# Default target = 24 GB (full card); override via LLM_VRAM or the prompt.
DEFAULT_VRAM_GB=24
echo "How much GPU VRAM (in GB) would you like to allocate to this LLM?"
echo "  - Enter '0' for CPU-only (0 GB VRAM, 100% in System RAM)"
echo "  - Enter a number between 4 and 24 (e.g. 8, 10, 12, 16, 22, 24)"
echo "  - Press Enter to use the default (${DEFAULT_VRAM_GB} GB, full offload)"
if [ "${FREE_VRAM_GB}" -lt "${DEFAULT_VRAM_GB}" ]; then
    echo "[!] Only ${FREE_VRAM_GB} GB currently free — accepting the ${DEFAULT_VRAM_GB} GB"
    echo "[!]   default may OOM while other processes hold VRAM. The launcher waits"
    echo "[!]   for VRAM to free before starting, or type a smaller number."
fi
if [ -z "${LLM_VRAM:-}" ] && [ "${DRY}" != "1" ]; then
    read -rp "Target VRAM (GB) [default: ${DEFAULT_VRAM_GB}]: " TARGET_VRAM_GB
    TARGET_VRAM_GB="${TARGET_VRAM_GB:-$DEFAULT_VRAM_GB}"
else
    TARGET_VRAM_GB="${LLM_VRAM:-$DEFAULT_VRAM_GB}"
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

# ---- Large-context note (INFORMATIONAL ONLY — never blocks the load) ----
# The old guard estimated KV VRAM and refused to launch; estimates don't
# reflect the real allocation behavior, so the actual load attempt is always
# allowed to run. If the KV cache doesn't fit, llama.cpp fails at load and
# the genuine error is printed on the cmd (see the post-launch diagnostics).
if [ "${CONTEXT_SIZE}" -gt 262144 ] && [ "${GPU_LAYERS}" -ge "${TOTAL_LAYERS}" ]; then
    echo "[i] Note: ctx ${CONTEXT_SIZE} exceeds the measured full-offload fit on this card"
    echo "[i]   (~23.7 GB used at 256k). Proceeding anyway — if the KV cache doesn't fit,"
    echo "[i]   llama.cpp will fail at load and the real error will be shown below."
fi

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
if [ -n "${MMPROJ}" ]; then echo "    - Vision:         ${MMPROJ}"; fi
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
if [ "${USED:-0}" -ge "${VRAM_FREE_MIB}" ]; then
    echo "[!] Warning: VRAM still occupied after ${VRAM_WAIT_S}s wait (used: ${USED} MiB)."
    echo "[!]   Launching anyway; llama.cpp may fail or stall if VRAM is not free."
fi

# ---- Launch: FOREGROUND — server logs stream to the cmd and Ctrl+C stops it.
# Output is also saved to ${LOG} via tee. The old background+monitor mode was
# removed: the metrics poller fought the server's own stdout for the terminal,
# and llama-server already logs per-request throughput itself.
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
    ${MM_ARGS[@]+"${MM_ARGS[@]}"} \
    2>&1 | tee "${LOG}"
RC=${PIPESTATUS[0]}

if [ "${RC}" -eq 130 ] || [ "${RC}" -eq 143 ]; then
    echo "[*] llama-server stopped (Ctrl+C / SIGTERM). Log: ${LOG}"
elif [ "${RC}" -ne 0 ]; then
    # Surface the actual failure reason: VRAM/OOM-related lines first, so a
    # KV-cache overflow (e.g. an oversized ctx on a 24 GB card) is obvious on
    # the cmd instead of a bare exit code.
    echo "[!] llama-server exited with code ${RC}." >&2
    oom_lines=$(grep -inE 'out of memory|OOM|cuda.*(malloc|alloc).*fail|failed to (allocate|fit|alloc)|GGML_ASSERT|CUDA error|abort' "${LOG}" 2>/dev/null | tail -n 10)
    if [ -n "${oom_lines}" ]; then
        echo "[!] Failure reason (matched in ${LOG}):" >&2
        echo "${oom_lines}" >&2
        if [ "${CONTEXT_SIZE}" -gt 262144 ]; then
            echo "[!] This looks like a VRAM overflow at ctx ${CONTEXT_SIZE}." >&2
            echo "[!] Fix options: lower the context window (e.g. LLM_CTX=256k)," >&2
            echo "[!]   partial offload (LLM_VRAM=16..20), or free VRAM from other processes." >&2
        fi
    fi
    echo "[!] Last 30 log lines:" >&2
    tail -n 30 "${LOG}" >&2 || true
fi
exit "${RC}"