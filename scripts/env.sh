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

# Prefer a local CUDA toolkit on PATH when present (reference machine had
# /usr/local/cuda-11.8). Skipped silently when the directory does not exist.
for _cuda_dir in "${LOCAL_LLM_CUDA_PATH:-}" /usr/local/cuda-11.8/bin /usr/local/cuda/bin; do
    if [ -n "${_cuda_dir}" ] && [ -d "${_cuda_dir}" ]; then
        export PATH="${_cuda_dir}:${PATH}"
        break
    fi
done
unset _cuda_dir _ENV_SH_DIR