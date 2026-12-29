# scripts/env.sh
# ==============================================================================
# Shared environment for every script in this repository.
# Source it instead of hardcoding machine-specific paths:
#
#   source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
#
# Resolution order for each setting:
#   1. A pre-set environment variable (e.g. LOCAL_LLM_MODEL_DIR=... ./scripts/...)
#   2. A value from <repo-root>/config.env  (copy config.env.example to config.env)
#   3. The default below (matches the reference machine; adjust via config.env)
# ==============================================================================

# Resolve the repo root from this file's location so scripts work from any CWD.
_ENV_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_ENV_SH_DIR}/.." && pwd)"

# Optional machine-specific overrides (gitignored).
if [ -f "${REPO_ROOT}/config.env" ]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/config.env"
fi

# llama.cpp git checkout used to build llama-server / llama-cli.
LLAMA_CPP_DIR="${LOCAL_LLM_LLAMA_CPP_DIR:-${HOME}/local-llm-bin/llama.cpp}"

# Directory where GGUF model files live (any disk works — an HDD only slows the
# initial load into VRAM; ~70 GB for the full roster).
MODEL_DIR="${LOCAL_LLM_MODEL_DIR:-${HOME}/hdd/local-llm/downloads}"

# Directory where llama-server logs are written.
LOG_DIR="${LOCAL_LLM_LOG_DIR:-${HOME}}"

# Directory holding the llama-server / llama-cli binaries (install script symlinks here).
BIN_DIR="${LOCAL_LLM_BIN_DIR:-${HOME}/.local/bin}"

export PATH="${BIN_DIR}:${PATH}"

# YAML config bridge (next to this file) — used by model_search_roots().
YCONF_PY="${_ENV_SH_DIR}/yconf.py"

# Prefer a local CUDA toolkit on PATH when present (reference machine had
# /usr/local/cuda-11.8). Skipped silently when the directory does not exist.
for _cuda_dir in "${LOCAL_LLM_CUDA_PATH:-}" /usr/local/cuda-11.8/bin /usr/local/cuda/bin; do
    if [ -n "${_cuda_dir}" ] && [ -d "${_cuda_dir}" ]; then
        export PATH="${_cuda_dir}:${PATH}"
        break
    fi
done
unset _cuda_dir

# Print GGUF discovery roots, one per line: MODEL_DIR plus every existing
# registry-declared `search_dirs` entry (configs/models.yaml), deduplicated.
# Missing directories are skipped with a warning on stderr. This is how a
# model on a second disk (e.g. SSD for hot models, HDD for bulk) is found
# without changing LOCAL_LLM_MODEL_DIR.
# Usage:  mapfile -t MODEL_ROOTS < <(model_search_roots)
model_search_roots() {
    local _sd _seen _dup _r
    _seen=("${MODEL_DIR}")
    printf '%s\n' "${MODEL_DIR}"
    command -v python3 >/dev/null 2>&1 || return 0
    [ -f "${YCONF_PY}" ] || return 0
    while IFS= read -r _sd; do
        [ -n "${_sd}" ] || continue
        if [ ! -d "${_sd}" ]; then
            echo "[!] models.yaml search_dir does not exist (skipped): ${_sd}" >&2
            continue
        fi
        _dup=0
        for _r in "${_seen[@]}"; do
            if [ "${_r}" = "${_sd}" ]; then _dup=1; break; fi
        done
        if [ "${_dup}" = "0" ]; then
            _seen+=("${_sd}")
            printf '%s\n' "${_sd}"
        fi
    done < <(python3 "${YCONF_PY}" search-dirs 2>/dev/null)
}

unset _ENV_SH_DIR