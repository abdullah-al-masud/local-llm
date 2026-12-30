#!/usr/bin/env bash
# scripts/start_server.sh
# ==============================================================================
# Launch Script for Primary Agent LLM Server (dynamic model discovery)
# OpenAI-compatible /v1/chat/completions; host/port come from
# configs/settings.yaml (server.host / server.port; default 8080).
#
# Policy defaults (VRAM targets, speed-mode profiles, per-model context /
# vision / DFlash behaviour) live in configs/settings.yaml +
# configs/models.yaml and are read through scripts/yconf.py; the LLM_* env
# vars below still override everything.
#
# Models are discovered at runtime from MODEL_DIR (LOCAL_LLM_MODEL_DIR) plus
# any `search_dirs:` declared in configs/models.yaml (per-model extra roots —
# e.g. hot models on an SSD, bulk on an HDD) via scripts/gguf_info.py, which
# reads GGUF headers only (arch, block count, context capability, quant, size)
# — no model load, no hardcoded roster. Split GGUF shards are grouped
# automatically. Interactive model + VRAM (GPU-layer) selection; the model menu
# defaults to the largest file on disk (best quantization of the discovered
# roster). Server aliases come from the registry (`alias:` field) too.
# The VRAM prompt defaults to the registry's per-model `vram_target_gb`
# (settings.yaml vram.default_target_gb as fallback); LLM_VRAM overrides.
#
# Speed modes are gated by a capability probe (gguf_info.py --caps scans the
# GGUF tensor directories for MTP/nextn draft weights — not a filename
# heuristic). MTP-capable checkpoints (e.g. the Qwen4-35B-A3B family) get the
# interactive menu, merged from the retired start_qwen4.sh on 2026-12-14:
#   baseline = q8_0 KV, no speculation        (stable, ~120 tok/s)
#   maxspeed = MTP n-max 2 + q4_0 KV + -bs    (fastest, +24-61% decode)
#   ngram    = ngram-mod speculation, q8_0 KV (VRAM-neutral)
# LLM_KV=ngram works with ANY model (ngram-mod needs no draft weights); MTP
# modes on a non-MTP checkpoint fall back to baseline with a warning.
# Safety: already-running guard, VRAM-free wait, foreground logging.
#
# NOTE: installed llama.cpp is b13792 (source build, CUDA 11.8, F-002 patch
#   applied): the MTP draft ctx is capped at 128k tokens (override with
#   LLAMA_MTP_DRAFT_CTX) and requests past the cap degrade gracefully to
#   baseline speed instead of dying. See patches/README.md and docs/details/.
#
# Env overrides (skip prompts / script it):
#   LLM_MODEL=<n|substring|path>   model selection: menu number, case-insensitive
#                                  substring of name/alias/path, or a GGUF file
#                                  path. If a substring matches several quants of
#                                  the same model, the largest file wins.
#   LLM_VRAM=22                     target VRAM GB (skip prompt)
#   LLM_NGL=auto                    use llama.cpp auto-fit regardless of target
#   LLM_KV=baseline|maxspeed|ngram  Speed mode (default: the model's registry
#                                  `default_speed` from configs/models.yaml,
#                                  else settings.yaml defaults.speed_mode; MTP
#                                  modes need detected MTP draft weights, ngram
#                                  works with any model)
#   LLM_CTX=320k|512k|524288       context window: raw token count or shorthand
#                                  (any Nk/Nm, e.g. 100k, 320k, 1m). Skips the
#                                  interactive prompt (default depends on model).
#   LLM_MTP_DRAFTS=2                MTP draft count
#   LLM_MTP_UBATCH=512              prefill micro-batch size (maxspeed default)
#   LLM_VISION=0                    disable automatic projector selection
#   LLM_MMPROJ=/path/to/mmproj.gguf explicit projector path (overrides search)
#   LLM_SLOTS=2                    concurrent request slots (-np N); the ctx
#                                  window is split across slots (~ctx/N tokens
#                                  each), total KV memory roughly unchanged
#   LLM_DFLASH=0                   disable Muse-Glimmer DFlash speculation
#                                  (auto-attaches dflash-*.gguf when present)
#   LLM_DRY_RUN=1                   resolve selection + print config, don't launch
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared, env-overridable paths: MODEL_DIR, LOG_DIR, BIN_DIR, PATH (see config.env.example).
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

# ---- Central YAML config (configs/settings.yaml + configs/models.yaml) ----
# All policy defaults (host/port, VRAM targets, speed-mode profiles, per-model
# context/vision/dflash behaviour) live in YAML and are served through
# scripts/yconf.py. Env vars (LLM_*) still override everything.
if ! command -v python3 >/dev/null 2>&1; then
    echo "[!] python3 is required (model discovery + configs/yconf.py)." >&2
    exit 1
fi
eval "$(python3 "${SCRIPT_DIR}/yconf.py" shell settings)" || exit 1

PORT="${YCONF_SV_PORT}"
HOST="${YCONF_SV_HOST}"

DRY="${LLM_DRY_RUN:-0}"

# ---- 0. Discover models: MODEL_DIR + registry search_dirs -------------------
# (python3 availability was already validated when loading the YAML config.)
if [ ! -d "${MODEL_DIR}" ]; then
    echo "[!] MODEL_DIR does not exist: ${MODEL_DIR}" >&2
    echo "    Set LOCAL_LLM_MODEL_DIR (env or config.env) and retry." >&2
    exit 1
fi

# Extra model roots declared per-model in configs/models.yaml (`search_dirs:`)
# — lets hot models live on an SSD and bulk models on an HDD. Missing dirs are
# skipped with a warning; duplicates of MODEL_DIR are collapsed.
MODEL_ROOTS=("${MODEL_DIR}")
while IFS= read -r _sd; do
    [ -n "${_sd}" ] || continue
    if [ ! -d "${_sd}" ]; then
        echo "[!] models.yaml search_dir does not exist (skipped): ${_sd}" >&2
        continue
    fi
    _dup=0
    for _r in "${MODEL_ROOTS[@]}"; do
        if [ "${_r}" = "${_sd}" ]; then _dup=1; break; fi
    done
    if [ "${_dup}" = "0" ]; then MODEL_ROOTS+=("${_sd}"); fi
done < <(python3 "${SCRIPT_DIR}/yconf.py" search-dirs)
unset _sd _dup _r

MODEL_TSV="$(python3 "${SCRIPT_DIR}/gguf_info.py" --all --tsv "${MODEL_ROOTS[@]}")" || MODEL_TSV=""
if [ -z "${MODEL_TSV}" ]; then
    echo "[!] No GGUF models discovered under ${MODEL_ROOTS[*]}." >&2
    echo "    Run ./scripts/download_models.sh or set LOCAL_LLM_MODEL_DIR." >&2
    exit 1
fi

# TSV columns: path, display, arch, quant, size_gb, layers, ctx, alias
MODEL_PATHS=(); MODEL_DISPLAY=(); MODEL_QUANTS=()
MODEL_SIZES=(); MODEL_LAYERS=(); MODEL_CTXS=(); MODEL_ALIASES=()
while IFS=$'\034' read -r p d a q sg l c al; do
    MODEL_PATHS+=("$p"); MODEL_DISPLAY+=("$d"); MODEL_QUANTS+=("$q")
    MODEL_SIZES+=("$sg"); MODEL_LAYERS+=("$l"); MODEL_CTXS+=("$c")
    MODEL_ALIASES+=("$al")
done <<< "${MODEL_TSV//$'\t'/$'\034'}"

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

# ---- Speed-mode resolution (profiles from configs/settings.yaml) ----
KV_MODE="${LLM_KV:-${YCONF_DEF_SPEED_MODE}}"

KV=""              # KV cache type (from the resolved speed profile)
SPEC_ARGS=()       # speculative-decoding flags (from the resolved profile)
BS_ARGS=()         # -bs (GPU/backend sampling, byte-identical) when set
LOG=""

# Apply a speed profile from YAML: KV type, log name, -bs, and spec args
# (yconf.py applies LLM_MTP_*/LLM_NGRAM_* env overrides to the arg values).
resolve_speed_profile() {
    local name="$1"
    eval "$(python3 "${SCRIPT_DIR}/yconf.py" shell speed-profile --name "${name}")" || exit 1
    KV="${YCONF_PROFILE_KV}"
    LOG="${LOG_DIR}/${YCONF_PROFILE_LOG}"
    BS_ARGS=()
    if [ "${YCONF_PROFILE_BATCH_SAMPLING}" = "1" ]; then BS_ARGS=(-bs); fi
    SPEC_ARGS=()
    local _line _parts
    while IFS= read -r _line; do
        [ -n "${_line}" ] || continue
        read -ra _parts <<< "${_line}"
        SPEC_ARGS+=("${_parts[@]}")
    done < <(python3 "${SCRIPT_DIR}/yconf.py" speed-args --name "${name}")
    unset _line _parts
}
# Default state = baseline profile (no speculation, q8_0 KV) until a mode is
# selected interactively or via LLM_KV.
resolve_speed_profile baseline

# ---- 1. Model selection (dynamic; resolution shared with benchmark.sh) ----
echo "================================================================="
echo "Local LLM Inference Server (Port: ${PORT})"
echo "================================================================="
echo "Models discovered in ${MODEL_ROOTS[*]}:"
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
    read -rp "Choice [1-${#MODEL_PATHS[@]}, default: ${DEFAULT_CHOICE} (largest)]: " model_choice
    model_choice="${model_choice:-${DEFAULT_CHOICE}}"
else
    model_choice="${LLM_MODEL:-${DEFAULT_CHOICE}}"
    echo "[*] Model selection: ${model_choice}"
fi

# Resolution (number / substring / file path; largest file wins between quants
# of the same model). On failure gguf_info.py prints the menu to stderr.
MODEL_ROW="$(python3 "${SCRIPT_DIR}/gguf_info.py" --all --resolve "${model_choice}" "${MODEL_ROOTS[@]}")" || exit 1
IFS=$'\034' read -r ACTIVE_MODEL MODEL_NAME MODEL_ARCH MODEL_QUANT \
    MODEL_SIZE_GB MODEL_LAYERS MODEL_CTX MODEL_ALIAS <<< "${MODEL_ROW//$'\t'/$'\034'}"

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

# Block count drives the dynamic layer calculator for pinned hybrid offload.
if [ -z "${MODEL_LAYERS}" ]; then
    echo "[!] Warning: block count not detected for ${MODEL_NAME}; hybrid layer estimates are unavailable."
    TOTAL_LAYERS=0
else
    TOTAL_LAYERS="${MODEL_LAYERS}"
fi

# ---- Model registry lookup (configs/models.yaml via yconf.py) ----
# Replaces the old name-based family heuristics: the registry entry matching
# path/name/alias supplies default_ctx, default_speed, vram_target_gb, vision
# shared-dir search, DFlash attachment, and the eval tokenizer. Unregistered
# models fall back to the registry defaults below + settings.yaml.
eval "$(python3 "${SCRIPT_DIR}/yconf.py" model-config \
    --path "${ACTIVE_MODEL}" --name "${MODEL_NAME}" --alias "${MODEL_ALIAS}")" || exit 1
if [ -n "${YCONF_MC_ID}" ]; then
    echo "[*] Model registry entry: ${YCONF_MC_ID} (ctx default ${YCONF_MC_CTX_DEFAULT}, dir ${YCONF_MC_DIR:-<MODEL_DIR>}, speed default ${YCONF_MC_SPEED_MODE:-<settings>}, VRAM target ${YCONF_MC_VRAM_TARGET_GB:-<settings>} GB, shared-mmproj ${YCONF_MC_VISION_SHARED}, dflash ${YCONF_MC_DFLASH})"
fi

# Registry per-model speed default (models.yaml `default_speed:`) — applies
# when LLM_KV is unset. MTP profiles still require detected MTP draft weights
# (capability probe below); non-MTP models fall back to baseline with a note.
if [ -z "${LLM_KV:-}" ] && [ -n "${YCONF_MC_SPEED_MODE}" ]; then
    KV_MODE="${YCONF_MC_SPEED_MODE}"
fi

# Capability probe (authoritative): scan the GGUF tensor directories for
# MTP/nextn draft weights (gguf_info.py --caps). Any MTP-capable checkpoint
# gets the speed-mode menu; non-MTP checkpoints never see MTP options.
HAS_MTP=0
_caps="$(python3 "${SCRIPT_DIR}/gguf_info.py" --caps "${ACTIVE_MODEL}" 2>/dev/null || true)"
case " ${_caps} " in *mtp*) HAS_MTP=1 ;; esac

# ---- Vision (multimodal) projector — ON by default; opt out via LLM_VISION=0 ----
# Qwen4-35B-A3B is natively multimodal (image-text-to-text); vision needs the
# companion projector file (mmproj-F16.gguf, ~858 MB) passed as --mmproj.
# Search a dedicated model directory first. The shared MODEL_DIR projector is
# only used for the Qwen4 family, not unrelated models in the same directory.
MMPROJ=""
MM_ARGS=()
if [ -n "${LLM_MMPROJ:-}" ]; then
    if [ -f "${LLM_MMPROJ}" ]; then
        MMPROJ="${LLM_MMPROJ}"
    else
        echo "[!] LLM_MMPROJ not found: ${LLM_MMPROJ}" >&2
        exit 1
    fi
fi
if [ -z "${MMPROJ}" ] && [ "${LLM_VISION:-${YCONF_VISION_ENABLED_BY_DEFAULT}}" = "1" ]; then
    _model_dir="$(dirname "${ACTIVE_MODEL}")"
    # Per-directory preference (settings.yaml vision.mmproj_prefs), then glob.
    # The shared MODEL_DIR projector is only searched for registry models with
    # vision_shared_dir: true (e.g. the Qwen4 family), not unrelated models.
    _projector_dirs=()
    if [ "${_model_dir%/}" != "${MODEL_DIR%/}" ]; then
        _projector_dirs+=("${_model_dir}")
    fi
    if [ "${YCONF_MC_VISION_SHARED}" = "1" ]; then
        _projector_dirs+=("${MODEL_DIR}")
    fi
    _prefs_src="${YCONF_VISION_MMPROJ_PREFS}"
    if [ -n "${YCONF_MC_MMPROJ_PREFS}" ]; then
        _prefs_src="${YCONF_MC_MMPROJ_PREFS}"   # per-model override (models.yaml)
    fi
    read -ra _mmproj_prefs <<< "${_prefs_src}"
    for _d in "${_projector_dirs[@]}"; do
        for _pref in "${_mmproj_prefs[@]}"; do
            if [ -f "${_d}/${_pref}" ]; then MMPROJ="${_d}/${_pref}"; break 2; fi
        done
        for _f in "${_d}"/${YCONF_VISION_MMPROJ_GLOB}; do
            if [ -f "${_f}" ]; then MMPROJ="${_f}"; break 2; fi
        done
    done
    if [ -z "${MMPROJ}" ]; then
        echo "[i] No model-specific projector found; running text-only."
        echo "[i] Set LLM_MMPROJ to a compatible projector to enable vision."
    fi
fi
if [ -n "${MMPROJ}" ]; then
    MM_ARGS=(--mmproj "${MMPROJ}")
    echo "[*] Vision enabled: projector ${MMPROJ} (~0.9 GB extra VRAM; image inputs now supported)."
fi

# Context default: 256k for EVERY model, in EVERY offload mode (CPU-only,
# hybrid, auto-fit) — policy 2026-12-29. The registry (configs/models.yaml)
# may define a per-model default_ctx; LLM_CTX overrides everything. A model's
# trained cap never clamps the default — exceeding it only warns (same
# warn-and-pass-through policy as an explicit LLM_CTX).
MAX_CTX="${YCONF_MC_CTX_DEFAULT}"

# Pretty-print a token count as Nk when it is a clean multiple of 1024.
_ctx_pretty() {
    local n="$1"
    if [ "${n}" -ge 1024 ] && [ $(( n % 1024 )) -eq 0 ]; then
        echo "$(( n / 1024 ))k"
    else
        echo "${n}"
    fi
}
# ---- Context window selection: free-form Nk/Nm or raw tokens ----
# A blank choice uses the 256k default above.
if [[ "${LLM_CTX:-}" =~ ^([0-9]+)[kK]$ ]]; then
    LLM_CTX=$(( ${BASH_REMATCH[1]} * 1024 ))
elif [[ "${LLM_CTX:-}" =~ ^([0-9]+)[mM]$ ]]; then
    LLM_CTX=$(( ${BASH_REMATCH[1]} * 1024 * 1024 ))
fi
if [ -z "${LLM_CTX:-}" ]; then
    if [ -t 0 ] && [ "${DRY}" != "1" ]; then
        echo ""
        echo "Context window size - enter any multiple of k (e.g. 100k, 200k, 320k),"
        echo "a multiple of m (e.g. 1m), or a raw token count."
        echo "KV cache VRAM grows ~linearly with context size."
        if [ "${YCONF_MC_CTX_SET}" = "1" ] && [ -n "${YCONF_MC_CTX_NOTE}" ]; then
            echo "${YCONF_MC_CTX_NOTE}"
        fi
        ctx_default="$(_ctx_pretty "${MAX_CTX}")"
        while :; do
            read -rp "Context window [default: ${ctx_default}]: " ctx_input
            ctx_input="${ctx_input//[[:space:]]/}"
            if [ -z "${ctx_input}" ]; then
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
    fi
    if [ -z "${LLM_CTX:-}" ]; then
        LLM_CTX="${MAX_CTX}"
    fi
fi
if [ -n "${LLM_CTX:-}" ] && ! [[ "${LLM_CTX}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[!] Invalid context window: ${LLM_CTX}." >&2
    exit 1
fi
if [ -n "${LLM_CTX:-}" ]; then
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
if [ -z "${LLM_CTX:-}" ]; then
    echo "[*] Selected: ${MODEL_NAME} [${MODEL_QUANT:-?}] ${MODEL_SIZE_GB} GB, ${TOTAL_LAYERS} blocks, ctx determined by GPU offload"
elif [ -n "${MODEL_CTX}" ] && [ "${MODEL_CTX}" != "${LLM_CTX}" ]; then
    echo "[*] Selected: ${MODEL_NAME} [${MODEL_QUANT:-?}] ${MODEL_SIZE_GB} GB, ${TOTAL_LAYERS} blocks, ctx ${LLM_CTX} (model cap ${MODEL_CTX})"
else
    echo "[*] Selected: ${MODEL_NAME} [${MODEL_QUANT:-?}] ${MODEL_SIZE_GB} GB, ${TOTAL_LAYERS} blocks, ctx ${LLM_CTX}"
fi

# ---- Speed mode: interactive menu (MTP-capable models) + env resolution ----
# ngram-mod needs no draft weights, so LLM_KV=ngram works with ANY model.
# MTP modes (maxspeed) require detected MTP draft weights; without them the
# run falls back to baseline instead of failing at server start.
if [ "${HAS_MTP}" = "1" ]; then
    if [ -z "${LLM_KV:-}" ] && [ -t 0 ] && [ "${DRY}" != "1" ]; then
        echo ""
        echo "Speed mode (MTP draft weights detected):"
        echo "  1) baseline  ($(python3 "${SCRIPT_DIR}/yconf.py" get speed_profiles.baseline.description))"
        echo "  2) maxspeed  ($(python3 "${SCRIPT_DIR}/yconf.py" get speed_profiles.maxspeed.description))"
        echo "  3) ngram     ($(python3 "${SCRIPT_DIR}/yconf.py" get speed_profiles.ngram.description))"
        echo "  *maxspeed MTP draft ctx caps at 128k (F-002 patch); deeper sessions"
        echo "    automatically continue at baseline speed — no OOM, no dead request."
        # Menu default follows the registry's default_speed for this model
        # (models.yaml), falling back to maxspeed for MTP-capable models.
        _menu_default=2
        case "${KV_MODE}" in
            baseline) _menu_default=1 ;;
            ngram)    _menu_default=3 ;;
        esac
        read -rp "Speed mode [1-3, default: ${_menu_default}]: " speed_choice
        speed_choice="${speed_choice:-${_menu_default}}"
        case "${speed_choice}" in
            1) KV_MODE="baseline" ;;
            3) KV_MODE="ngram" ;;
            *) KV_MODE="maxspeed" ;;
        esac
    fi
    case "${KV_MODE}" in
        baseline)
            resolve_speed_profile baseline
            echo "[*] Speed mode: BASELINE (${YCONF_PROFILE_DESCRIPTION})."
            ;;
        ngram)
            resolve_speed_profile ngram
            echo "[*] Speed mode: NGRAM (${YCONF_PROFILE_DESCRIPTION})."
            ;;
        *)
            resolve_speed_profile maxspeed
            echo "[*] Speed mode: MAX-SPEED (${YCONF_PROFILE_DESCRIPTION})."
            echo "[*]   NOTE: MTP draft ctx capped at 128k (LLAMA_MTP_DRAFT_CTX)."
            echo "[*]   Past that depth the request continues at baseline speed"
            echo "[*]   (F-002 patch guard) — or pick mode 1 for q8_0/no speculation."
            ;;
    esac
elif [ -n "${LLM_KV:-}" ] || [ -n "${YCONF_MC_SPEED_MODE}" ]; then
    # Non-MTP model with an explicit request (LLM_KV or registry
    # default_speed): ngram is universally supported; MTP modes are
    # not — say so instead of silently ignoring the request.
    case "${KV_MODE}" in
        ngram)
            resolve_speed_profile ngram
            echo "[*] Speed mode: NGRAM (${YCONF_PROFILE_DESCRIPTION}) — no MTP weights, ngram only."
            ;;
        baseline)
            resolve_speed_profile baseline
            echo "[*] Speed mode: BASELINE (${YCONF_PROFILE_DESCRIPTION})."
            ;;
        *)
            echo "[!] LLM_KV=${KV_MODE} requested but ${MODEL_NAME} has no MTP"
            echo "[!]   draft weights (tensor probe found none) — falling back to"
            echo "[!]   baseline (q8_0 KV, no speculation). Use LLM_KV=ngram for"
            echo "[!]   speculation on this model."
            resolve_speed_profile baseline
            ;;
    esac
fi

# ---- DFlash speculative decoding (registry-driven) ----
# Models with `dflash: true` in configs/models.yaml (e.g. Muse-Glimmer-1.5-30B,
# which ships an official ~1.9 GB draft model) get dflash-*.gguf attached
# automatically when found next to the target or in MODEL_DIR, unless
# LLM_DFLASH=0:  --model-draft <dflash gguf> --spec-type draft-dflash
# Requires llama.cpp b13792+ (muse-glimmer arch + draft-dflash spec type).
if [ "${YCONF_MC_DFLASH}" = "1" ] && [ "${LLM_DFLASH:-1}" != "0" ]; then
    _dft=""
    for _d in "$(dirname "${ACTIVE_MODEL}")" "${MODEL_DIR}"; do
        for _f in "${_d}"/${YCONF_VISION_DFLASH_GLOB}; do
            if [ -f "${_f}" ]; then _dft="${_f}"; break 2; fi
        done
    done
    if [ -n "${_dft}" ]; then
        SPEC_ARGS+=(--model-draft "${_dft}")
        SPEC_ARGS+=(--spec-type draft-dflash)
        echo "[*] Registry '${YCONF_MC_ID}': DFlash speculation enabled (draft: $(basename "${_dft}"))."
        echo "[*]   Disable with LLM_DFLASH=0 if needed."
    else
        echo "[i] ${YCONF_MC_ID} detected but no ${YCONF_VISION_DFLASH_GLOB} next to the model;"
        echo "[i]   running without speculation. Download one with:"
        echo "[i]   ${YCONF_MC_DFLASH_HINT//<model-dir>/$(dirname "${ACTIVE_MODEL}")}"
    fi
fi
unset _dft _d _f

# ---- 2. Dynamic VRAM Budget Calculator ----
FREE_VRAM_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
FREE_VRAM_GB=$(( FREE_VRAM_MIB / 1024 ))
echo ""
echo "-----------------------------------------------------------------"
echo "GPU Memory Status: ${FREE_VRAM_GB} GB currently free on ${YCONF_VRAM_GPU_LABEL}"
echo "-----------------------------------------------------------------"
# Default target: registry per-model vram_target_gb (models.yaml — model-
# dependent), else settings.yaml vram.default_target_gb (machine fallback);
# LLM_VRAM/prompt override.
DEFAULT_VRAM_GB="${YCONF_MC_VRAM_TARGET_GB:-${YCONF_VRAM_DEFAULT_TARGET_GB}}"
echo "How much GPU VRAM (in GB) would you like to allocate to this LLM?"
echo "  - Enter '0' for CPU-only (0 GB VRAM, 100% in System RAM)"
echo "  - Enter a number of GB (e.g. 8, 10, 12, 16, 22, ${DEFAULT_VRAM_GB})"
echo "  - Press Enter for the default (${DEFAULT_VRAM_GB} GB, automatic GPU fit)"
if [ "${FREE_VRAM_GB}" -lt "${DEFAULT_VRAM_GB}" ]; then
    echo "[!] Only ${FREE_VRAM_GB} GB currently free — accepting the ${DEFAULT_VRAM_GB} GB"
    echo "[!]   default may OOM while other processes hold VRAM. The launcher waits"
    echo "[!]   for VRAM to free before starting, or type a smaller number."
fi
if [ -z "${LLM_VRAM:-}" ] && [ "${DRY}" != "1" ] && [ -t 0 ]; then
    read -rp "Target VRAM (GB) [default: ${DEFAULT_VRAM_GB}]: " TARGET_VRAM_GB
    TARGET_VRAM_GB="${TARGET_VRAM_GB:-$DEFAULT_VRAM_GB}"
else
    TARGET_VRAM_GB="${LLM_VRAM:-$DEFAULT_VRAM_GB}"
    echo "[*] Target VRAM: ${TARGET_VRAM_GB} GB"
fi

if ! [[ "${TARGET_VRAM_GB}" =~ ^[0-9]+$ ]]; then
    echo "[!] Invalid VRAM target: ${TARGET_VRAM_GB}." >&2
    exit 1
fi

KV_RESERVE_GB="${YCONF_VRAM_KV_RESERVE_GB}"
if [ "${TARGET_VRAM_GB}" -le "${YCONF_VRAM_CPU_ONLY_MAX_TARGET_GB}" ]; then
    GPU_LAYERS=0
    CONTEXT_SIZE="${MAX_CTX}"
    echo "[*] Mode: CPU Only. 0 MB VRAM. Running 100% in ${YCONF_VRAM_SYSTEM_RAM_GB} GB System RAM."
elif [ "${TARGET_VRAM_GB}" -ge "${YCONF_VRAM_AUTOFIT_MIN_TARGET_GB}" ]; then
    GPU_LAYERS=auto
    CONTEXT_SIZE="${MAX_CTX}"
    echo "[*] Mode: Automatic GPU fit; remaining layers use system RAM."
else
    if [ "${TOTAL_LAYERS}" -eq 0 ] && [ "${LLM_NGL:-}" != "auto" ]; then
        echo "[!] Cannot estimate hybrid GPU layers without a model block count; use LLM_NGL=auto or LLM_VRAM=0." >&2
        exit 1
    fi
    WEIGHT_VRAM_GB=$(( TARGET_VRAM_GB - KV_RESERVE_GB ))
    if [ "${WEIGHT_VRAM_GB}" -lt 1 ]; then WEIGHT_VRAM_GB=1; fi
    GPU_LAYERS=$(( (WEIGHT_VRAM_GB * TOTAL_LAYERS) / WEIGHT_TOTAL_GB ))
    if [ "${GPU_LAYERS}" -gt "${TOTAL_LAYERS}" ]; then GPU_LAYERS="${TOTAL_LAYERS}"; fi
    CONTEXT_SIZE="${MAX_CTX}"
    echo "[*] Mode: Dynamic Hybrid. ${GPU_LAYERS}/${TOTAL_LAYERS} layers, ${CONTEXT_SIZE} ctx."
fi

# Optional context override, e.g.: LLM_CTX=131072 ./scripts/start_server.sh
CONTEXT_SIZE="${LLM_CTX:-${CONTEXT_SIZE}}"

# ---- Large-context note (INFORMATIONAL ONLY — never blocks the load) ----
# The old guard estimated KV VRAM and refused to launch; estimates don't
# reflect the real allocation behavior, so the actual load attempt is always
# allowed to run. If the KV cache doesn't fit, llama.cpp fails at load and
# the genuine error is printed on the cmd (see the post-launch diagnostics).
if [ "${CONTEXT_SIZE}" -gt "${YCONF_VRAM_NOTE_CTX_TOKENS}" ] && [ "${GPU_LAYERS}" = "auto" ]; then
    echo "[i] Note: ctx ${CONTEXT_SIZE} exceeds the measured full-offload fit on this card"
    echo "[i]   (~23.7 GB used at 256k). Proceeding anyway — if the KV cache doesn't fit,"
    echo "[i]   llama.cpp will fail at load and the real error will be shown below."
fi

# ---- Concurrent slots (LLM_SLOTS) ----
# -np N lets N requests run in parallel (e.g. several VS Code windows, or an
# RPi/edge client hitting the LAN endpoint). llama-server divides the context
# window across the slots, so with N slots each concurrent request gets
# ~CONTEXT_SIZE/N tokens; total KV memory is roughly unchanged but per-request
# headroom shrinks. Default 1 (single slot, full ctx per request).
SLOTS="${LLM_SLOTS:-${YCONF_VRAM_SLOTS_DEFAULT}}"
if ! [[ "${SLOTS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[!] Invalid slot count: ${SLOTS}." >&2
    exit 1
fi
if [ "${SLOTS}" -gt 1 ]; then
    echo "[i] LLM_SLOTS=${SLOTS}: ctx ${CONTEXT_SIZE} split across ${SLOTS} slots"
    echo "[i]   (~$((CONTEXT_SIZE / SLOTS)) tokens per concurrent request)."
fi

echo "================================================================="
echo "[*] Launching llama-server:"
echo "    - Model:          ${ACTIVE_MODEL}"
echo "    - GPU Layers:     ${LLM_NGL:-${GPU_LAYERS}}"
echo "    - Context Window: ${CONTEXT_SIZE} tokens"
echo "    - Slots:          ${SLOTS} concurrent request slot(s)"
echo "    - KV Cache:       ${KV}"
echo "    - FlashAttention: Enabled"
echo "    - Prompt Caching: Enabled"
if [ "${#SPEC_ARGS[@]}" -gt 0 ]; then echo "    - Speculation:    ${SPEC_ARGS[*]}"; fi
if [ "${#BS_ARGS[@]}" -gt 0 ]; then echo "    - GPU sampling:   -bs"; fi
if [ -n "${MMPROJ}" ]; then echo "    - Vision:         ${MMPROJ}"; fi
echo "    - Log:            ${LOG}"
echo "    - Foreground:     keep this terminal open; Ctrl+C stops the server"
echo "================================================================="

if [ "${DRY}" = "1" ]; then
    echo "[dry-run] LLM_DRY_RUN=1: selection resolved above; not launching."
    exit 0
fi

# ---- VRAM-free wait (merged from start_qwen4.sh): prevents 'failed to fit
# params' aborts when restarting quickly after a stop (23+ GB frees slowly). ----
VRAM_FREE_MIB="${YCONF_VRAM_WAIT_FREE_MIB}"
VRAM_WAIT_S="${LLM_VRAM_WAIT:-${YCONF_VRAM_WAIT_TIMEOUT_S}}"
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
#
# Auto-fit is the default for the full-card target. Pinned partial/CPU targets
# are not retried with auto-fit because that could exceed the requested budget.
if [ "${LLM_NGL:-}" = "auto" ]; then
    NGL_ARGS=(-ngl auto --fit on)
    echo "[*] LLM_NGL=auto: llama.cpp auto-fit will decide GPU layers."
elif [ "${GPU_LAYERS}" = "auto" ]; then
    NGL_ARGS=(-ngl auto --fit on)
else
    NGL_ARGS=(-ngl "${GPU_LAYERS}")
fi

# Always-on llama-server flags from settings.yaml (server.always_flags).
read -ra ALWAYS_ARGS <<< "${YCONF_SV_ALWAYS_FLAGS}"

launch_server() {
    llama-server \
        --model "${ACTIVE_MODEL}" \
        --alias "${MODEL_ALIAS},${YCONF_SV_ALIAS_SUFFIX}" \
        --host "${HOST}" \
        --port "${PORT}" \
        ${NGL_ARGS[@]+"${NGL_ARGS[@]}"} \
        -c "${CONTEXT_SIZE}" \
        -np "${SLOTS}" \
        -ctk "${KV}" \
        -ctv "${KV}" \
        ${ALWAYS_ARGS[@]+"${ALWAYS_ARGS[@]}"} \
        ${BS_ARGS[@]+"${BS_ARGS[@]}"} \
        ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
        ${MM_ARGS[@]+"${MM_ARGS[@]}"} \
        2>&1 | tee "${LOG}"
    local -a status=("${PIPESTATUS[@]}")
    if [ "${status[0]}" -ne 0 ]; then
        return "${status[0]}"
    fi
    return "${status[1]}"
}

if launch_server; then
    RC=0
else
    RC=$?
fi

if [ "${RC}" -eq 130 ] || [ "${RC}" -eq 143 ]; then
    echo "[*] llama-server stopped (Ctrl+C / SIGTERM). Log: ${LOG}"
elif [ "${RC}" -ne 0 ]; then
    # Surface the actual failure reason: VRAM/OOM-related lines first, so a
    # KV-cache overflow (e.g. an oversized ctx on a 24 GB card) is obvious on
    # the cmd instead of a bare exit code.
    echo "[!] llama-server exited with code ${RC}." >&2
    oom_lines=$(grep -inE 'out of memory|OOM|cuda.*(malloc|alloc).*fail|failed to (allocate|fit|alloc)|GGML_ASSERT|CUDA error|abort' "${LOG}" 2>/dev/null | tail -n 10 || true)
    if [ -n "${oom_lines}" ]; then
        echo "[!] Failure reason (matched in ${LOG}):" >&2
        echo "${oom_lines}" >&2
        if [ "${CONTEXT_SIZE}" -gt "${YCONF_VRAM_NOTE_CTX_TOKENS}" ]; then
            echo "[!] This looks like a VRAM overflow at ctx ${CONTEXT_SIZE}." >&2
            echo "[!] Fix options: lower the context window (e.g. LLM_CTX=256k)," >&2
            echo "[!]   partial offload (LLM_VRAM=16..20), or free VRAM from other processes." >&2
        fi
    fi
    echo "[!] Last 30 log lines:" >&2
    tail -n 30 "${LOG}" >&2 || true
fi
exit "${RC}"