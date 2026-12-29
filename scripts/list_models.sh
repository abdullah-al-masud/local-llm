#!/usr/bin/env bash
# scripts/list_models.sh
# ==============================================================================
# Lists the models discovered in MODEL_DIR (LOCAL_LLM_MODEL_DIR) plus the
# registry-declared search_dirs (configs/models.yaml), using the same
# GGUF-header discovery as start_server.sh and benchmark.sh — no model load.
#
# Usage:
#   ./scripts/list_models.sh          # numbered menu with metadata
#   ./scripts/list_models.sh --json   # full JSON (all metadata fields)
#   ./scripts/list_models.sh --tsv    # raw TSV rows (path/name/arch/quant/
#                                     # size_gb/layers/ctx/alias)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared, env-overridable paths: MODEL_DIR, LOG_DIR, BIN_DIR, PATH.
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[!] python3 is required for model discovery (scripts/gguf_info.py)." >&2
    exit 1
fi
if [ ! -d "${MODEL_DIR}" ]; then
    echo "[!] MODEL_DIR does not exist: ${MODEL_DIR}" >&2
    echo "    Set LOCAL_LLM_MODEL_DIR (env or config.env) and retry." >&2
    exit 1
fi

mapfile -t MODEL_ROOTS < <(model_search_roots)

case "${1:-}" in
    --json) exec python3 "${SCRIPT_DIR}/gguf_info.py" --all "${MODEL_ROOTS[@]}" ;;
    --tsv)  exec python3 "${SCRIPT_DIR}/gguf_info.py" --all --tsv "${MODEL_ROOTS[@]}" ;;
    "")     exec python3 "${SCRIPT_DIR}/gguf_info.py" --all --menu "${MODEL_ROOTS[@]}" ;;
    *)      echo "Usage: $0 [--json|--tsv]" >&2; exit 2 ;;
esac