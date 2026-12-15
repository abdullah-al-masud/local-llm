#!/usr/bin/env bash
# scripts/switch_mtp.sh
# ==============================================================================
# Task 2 switchover: stop server -> ensure the MTP draft-ctx patch is applied to
# the llama.cpp checkout (patches/llama-cpp-mtp-draft-ctx-cap.patch) -> rebuild
# -> start Qwen4 max-speed mode (MTP n2 + q4_0 KV + -bs) at 256k ctx.
#
# Run when no active session depends on the server: the restart wipes the KV
# cache (clients re-prefill their conversation).
#
# The patch is inert unless --spec-type draft-mtp is passed, so baseline and
# ngram modes are unaffected — no code rollback needed to restore normal
# service; just run ./scripts/start_server.sh and pick baseline (or LLM_KV=baseline).
#
# To remove the patch entirely:
#   git -C "$LLAMA_CPP_DIR" checkout -- common/speculative.cpp
#   cmake --build "$LLAMA_CPP_DIR/build" --target llama-server
#
# Tune the draft-ctx cap without rebuilding:
#   LLAMA_MTP_DRAFT_CTX=65536 (tokens; default 131072)
# ==============================================================================
set -euo pipefail

# Shared, env-overridable paths: LLAMA_CPP_DIR, REPO_ROOT (see config.env.example).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

SRC="${LLAMA_CPP_DIR}"
BUILD="${SRC}/build"
PATCH="${REPO_ROOT}/patches/llama-cpp-mtp-draft-ctx-cap.patch"

if [ ! -d "${SRC}/.git" ]; then
    echo "[!] llama.cpp checkout not found at ${SRC}."
    echo "    Set LOCAL_LLM_LLAMA_CPP_DIR in config.env, or run ./scripts/install_llama_cpp.sh first."
    exit 1
fi

echo "[*] Stopping llama-server (KV cache will be lost)..."
pkill -TERM -f llama-server 2>/dev/null || true
for _ in $(seq 1 90); do
    pgrep -f llama-server >/dev/null 2>&1 || break
    sleep 2
done
if pgrep -f llama-server >/dev/null 2>&1; then
    echo "[!] llama-server still running after 180s; aborting (stop it manually and re-run)."
    exit 1
fi

# ---- Ensure the MTP draft-ctx patch is applied (idempotent) ----
if grep -q 'LLAMA_MTP_DRAFT_CTX' "${SRC}/common/speculative.cpp" 2>/dev/null; then
    echo "[=] MTP draft-ctx patch already present in ${SRC}/common/speculative.cpp."
elif [ -f "${PATCH}" ]; then
    echo "[+] Applying MTP draft-ctx patch from ${PATCH}..."
    if ! git -C "${SRC}" apply "${PATCH}"; then
        echo "[!] Patch application FAILED (upstream llama.cpp may have moved)."
        echo "    The patch targets commit 62e9a6c56; see patches/README.md for options."
        echo "    Server left stopped. Resolve manually, then re-run this script."
        exit 1
    fi
    echo "[+] Patch applied."
else
    echo "[!] Patch file not found at ${PATCH}; building UNPATCHED llama-server."
    echo "    MTP at -c 262144 will likely hit F-002 (draft-ctx OOM). See patches/README.md."
fi

echo "[*] Rebuilding llama-server (one TU + link; server stopped so no ETXTBSY)..."
if ! cmake --build "${BUILD}" --target llama-server -j "$(nproc)"; then
    echo "[!] Build FAILED — server left stopped. Fix compile errors, then re-run:"
    echo "    cmake --build ${BUILD} --target llama-server -j\$(nproc)"
    exit 1
fi
echo "[+] Build OK."

cd "${REPO_ROOT}"
echo "[*] Starting with MTP speculation (draft-ctx cap patch active)..."
# Resolve by name, not index: indices shift when GGUFs are added/removed, but
# "Qwen4" matches the Qwen4-35B-A3B quants and the largest wins automatically.
exec env LLM_MODEL=Qwen4 LLM_KV=maxspeed ./scripts/start_server.sh