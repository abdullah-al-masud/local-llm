#!/usr/bin/env bash
# ==============================================================================
# Setup & Build llama.cpp with CUDA support.
# CUDA compute architecture is auto-detected from the installed GPU
# (nvidia-smi compute_cap); override with LLM_CUDA_ARCH=NN or
# CMAKE_CUDA_ARCHITECTURES='NN;MM'.
# ==============================================================================

set -euo pipefail

# Shared, env-overridable paths: LLAMA_CPP_DIR, BIN_DIR (see config.env.example).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

INSTALL_DIR="${LLAMA_CPP_DIR}"
BIN_TARGET="${BIN_DIR}"
REPO_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MTP_PATCH="${REPO_ROOT_DIR}/patches/llama-cpp-mtp-draft-ctx-cap.patch"

mkdir -p "$(dirname "${INSTALL_DIR}")"
mkdir -p "${BIN_TARGET}"

echo "[*] Checking for build dependencies..."
if ! command -v cmake &>/dev/null || ! command -v nvcc &>/dev/null; then
    echo "Notice: cmake or nvcc not found. Please install CUDA toolkit and build-essential if building from source:"
    echo "  sudo apt update && sudo apt install -y build-essential cmake ccache"
fi

# Ensure modern CUDA 11.8+ toolkit is prioritized over system legacy nvcc
if [ -d "/usr/local/cuda-11.8/bin" ]; then
    export PATH="/usr/local/cuda-11.8/bin:${PATH}"
    export CUDA_PATH="/usr/local/cuda-11.8"
    export CUDACXX="/usr/local/cuda-11.8/bin/nvcc"
elif [ -d "/usr/local/cuda/bin" ]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
    export CUDA_PATH="/usr/local/cuda"
    export CUDACXX="/usr/local/cuda/bin/nvcc"
fi

echo "[*] Using CUDA Compiler: $(which nvcc) ($(nvcc --version | grep release || true))"

# ---- CUDA compute-architecture detection (G3) -------------------------------
# The old hardcoded "86" only fit the reference RTX 3090 Ti (Ampere).
# Precedence: CMAKE_CUDA_ARCHITECTURES (exact CMake value, e.g. "80;86;89")
#   -> LLM_CUDA_ARCH (single arch, e.g. "89", "120")
#   -> nvidia-smi compute_cap of the first GPU ("8.6" -> "86")
#   -> 86 with a warning (keeps the historical reference behaviour).
detect_cuda_arch() {
    if [ -n "${CMAKE_CUDA_ARCHITECTURES:-}" ]; then
        printf '%s' "${CMAKE_CUDA_ARCHITECTURES}"
        return 0
    fi
    local arch="${LLM_CUDA_ARCH:-}"
    if [ -z "${arch}" ] && command -v nvidia-smi >/dev/null 2>&1; then
        arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
            | head -1 | tr -d '[:space:].')"
    fi
    if [ -z "${arch}" ]; then
        echo "[!] Could not detect GPU compute capability (no nvidia-smi?);" >&2
        echo "    defaulting to 86 (Ampere). Override with LLM_CUDA_ARCH=NN or" >&2
        echo "    CMAKE_CUDA_ARCHITECTURES='NN;MM'." >&2
        arch="86"
    fi
    printf '%s' "${arch}"
}
CUDA_ARCH="$(detect_cuda_arch)"

if [ -d "${INSTALL_DIR}" ]; then
    echo "[*] llama.cpp repository exists at ${INSTALL_DIR}."
    cd "${INSTALL_DIR}"
else
    echo "[*] Cloning llama.cpp repository..."
    git clone https://github.com/ggml-org/llama.cpp "${INSTALL_DIR}"
    cd "${INSTALL_DIR}"
fi

echo "[*] Building llama.cpp with CUDA compute architecture ${CUDA_ARCH}..."
cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DCMAKE_CUDA_COMPILER="${CUDACXX:-/usr/local/cuda/bin/nvcc}" \
    -DGGML_CUDA_FA_ALL_QUANTS=ON

cmake --build build --config Release -j "$(nproc)" --target llama-server llama-cli

echo "[*] Symlinking binaries to ${BIN_TARGET}..."
ln -sf "${INSTALL_DIR}/build/bin/llama-server" "${BIN_TARGET}/llama-server"
ln -sf "${INSTALL_DIR}/build/bin/llama-cli" "${BIN_TARGET}/llama-cli"

# ---- Optional: apply the MTP draft-ctx cap patch (F-002 guard) ----
# Idempotent; inert unless --spec-type draft-mtp is used. Disable with
# APPLY_MTP_PATCH=0 ./scripts/install_llama_cpp.sh
if [ "${APPLY_MTP_PATCH:-1}" = "1" ]; then
    if grep -q 'LLAMA_MTP_DRAFT_CTX' common/speculative.cpp 2>/dev/null; then
        echo "[=] MTP draft-ctx patch already applied — skipping."
    elif [ -f "${MTP_PATCH}" ]; then
        echo "[+] Applying MTP draft-ctx patch (patches/llama-cpp-mtp-draft-ctx-cap.patch)..."
        if git apply "${MTP_PATCH}"; then
            echo "[+] Patch applied — rebuilding llama-server..."
            cmake --build build --config Release -j "$(nproc)" --target llama-server
            ln -sf "${INSTALL_DIR}/build/bin/llama-server" "${BIN_TARGET}/llama-server"
        else
            echo "[!] Patch did not apply cleanly (upstream may have changed)."
            echo "    Continuing with an UNPATCHED build; MTP at 256k ctx may hit F-002."
            echo "    See patches/README.md."
        fi
    else
        echo "[!] Patch file not found at ${MTP_PATCH}; building unpatched."
    fi
fi

echo "[✓] Build successful. 'llama-server' is installed in ${BIN_TARGET}/llama-server."
echo "Ensure ${BIN_TARGET} is in your PATH."
