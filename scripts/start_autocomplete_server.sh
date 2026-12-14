#!/usr/bin/env bash
# ==============================================================================
# Launch Script for Inline Autocomplete Server (FIM - Fill In The Middle)
# Port: 8081 (OpenAI-compatible /v1/completions)
# ==============================================================================

set -euo pipefail

# Shared, env-overridable paths: MODEL_DIR, BIN_DIR, PATH (see config.env.example).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

PORT=8081
HOST="0.0.0.0"
MODEL_AUTOCOMPLETE="${MODEL_DIR}/qwen2.5-coder-1.5b-instruct-q8_0.gguf"

if [ ! -f "${MODEL_AUTOCOMPLETE}" ]; then
    echo "[!] Error: Autocomplete model not found at ${MODEL_AUTOCOMPLETE}."
    echo "    Run './scripts/download_models.sh' (option 4) to fetch it."
    exit 1
fi

echo "[*] Launching secondary FIM Autocomplete server on port ${PORT}..."

exec llama-server \
    --model "${MODEL_AUTOCOMPLETE}" \
    --alias "qwen2.5-coder-1.5b,autocomplete-model" \
    --host "${HOST}" \
    --port "${PORT}" \
    -ngl 99 \
    -c 4096 \
    -fa on \
    --metrics
