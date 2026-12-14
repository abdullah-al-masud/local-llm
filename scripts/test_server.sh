#!/usr/bin/env bash
# ==============================================================================
# Healthcheck & Verification Script for Local LLM Server
# Tests whether port 8080 is up, models are loaded, and returns test completions
# ==============================================================================

set -euo pipefail

ENDPOINT="http://127.0.0.1:8080/v1"

echo "================================================================="
echo "Checking Local LLM Inference Server at ${ENDPOINT}"
echo "================================================================="

# 1. Test /models endpoint
echo "[1/3] Querying available models..."
if ! curl -sf "${ENDPOINT}/models" | grep -o '"id":"[^"]*"' | head -n 5; then
    echo "[-] Error: Could not connect to ${ENDPOINT}/models."
    echo "    Make sure './scripts/start_server.sh' is running."
    exit 1
fi

echo "[✓] Server is reachable and models are registered."

# 2. Test chat completion latency and output
echo ""
echo "[2/3] Sending test completion request (Euler's formula check)..."
START_TIME=$(date +%s%N)

RESPONSE=$(curl -s -X POST "${ENDPOINT}/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "coder-primary",
        "messages": [
            {"role": "system", "content": "You are a concise programming assistant."},
            {"role": "user", "content": "Write a 3-line Python function to compute factorial."}
        ],
        "max_tokens": 128,
        "temperature": 0.2
    }')

END_TIME=$(date +%s%N)
DURATION_MS=$(( (END_TIME - START_TIME) / 1000000 ))

CONTENT=$(echo "$RESPONSE" | grep -o '"content":"[^"]*"' | head -n 1 || echo "")

if [ -n "$CONTENT" ]; then
    echo "[✓] Response received in ${DURATION_MS} ms:"
    echo "    ${CONTENT}"
else
    echo "[-] Raw response:"
    echo "$RESPONSE"
fi

# 3. Check VRAM usage
echo ""
echo "[3/3] Inspecting Current GPU VRAM status:"
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader

echo "================================================================="
echo "Healthcheck complete."
