# scripts/test_gpu_fit.sh
# Test whether each discovered model can be FULLY offloaded to GPU
# (-ngl 99). Loads each model on a scratch port with a small ctx, records
# success/failure + VRAM used + the genuine error text, then moves on.
#
# The roster is DISCOVERY-DRIVEN: every model gguf_info.py finds under
# MODEL_DIR is tested (split shards grouped, mmproj/draft companions skipped
# by the scanner) — no hardcoded list, so new downloads are covered
# automatically. Filter with LLM_TEST_ONLY=<substring>.
#
# Usage (run in your own terminal — the script starts/stops a temporary
# llama-server per model and needs the GPU free):
#   pkill -TERM -f llama-server        # stop the live server first
#   bash scripts/test_gpu_fit.sh
#   LLM_TEST_ONLY=kimi bash scripts/test_gpu_fit.sh    # subset filter
#
# Env overrides: LLM_TEST_CTX (default 32768), LLM_TEST_PORT (8099),
#   LLM_TEST_TIMEOUT (300s per model), LLM_TEST_ONLY (name/path substring),
#   LOCAL_LLM_MODEL_DIR.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${LOCAL_LLM_MODEL_DIR:-$HOME/hdd/local-llm/downloads}"
PORT="${LLM_TEST_PORT:-8099}"
CTX="${LLM_TEST_CTX:-32768}"
TIMEOUT="${LLM_TEST_TIMEOUT:-300}"
LOG_DIR="${LOG_DIR:-$HOME}"
SUMMARY="/tmp/llm-gpu-fit-summary.log"

mapfile -t ROWS < <(python3 "${SCRIPT_DIR}/gguf_info.py" --all --tsv "${MODEL_DIR}")
if [ "${#ROWS[@]}" -eq 0 ]; then
    echo "[!] No models discovered under ${MODEL_DIR} — nothing to test."
    exit 1
fi

if pgrep -f llama-server >/dev/null 2>&1; then
    echo "[!] A llama-server is already running — stop it first:"
    pgrep -af llama-server | head -3
    echo "    pkill -TERM -f llama-server   (or Ctrl+C in its terminal)"
    exit 1
fi

: > "$SUMMARY"
printf '%-58s %-8s %-9s %s\n' "MODEL" "RESULT" "VRAM_MiB" "NOTE" | tee "$SUMMARY"

for row in "${ROWS[@]}"; do
    # TSV fields: path, name, arch, quant, GB, layers, ctx, alias (path is absolute)
    IFS=$'\t' read -r path name _arch _quant _gb _layers _ctx _alias <<< "$row"
    if [ -n "${LLM_TEST_ONLY:-}" ] && ! printf '%s' "$row" | grep -qaiF -- "$LLM_TEST_ONLY"; then
        continue
    fi
    log="${LOG_DIR}/llama-gpu-fit-test.log"
    echo "============================================================="
    echo "[*] Testing: ${name}  (ctx=${CTX}, -ngl 99, port ${PORT})"
    if [ ! -f "$path" ]; then
        echo "[!] Missing file: $path"
        printf '%-58s %-8s %-9s %s\n' "$name" "MISSING" "-" "file not found" | tee -a "$SUMMARY"
        continue
    fi

    llama-server --model "$path" --host 127.0.0.1 --port "$PORT" \
        -ngl 99 -c "$CTX" -np 1 -fa on > "$log" 2>&1 &
    pid=$!
    status="TIMEOUT"; note="no 'listening' within ${TIMEOUT}s"
    _el=0
    while [ "$_el" -lt "$TIMEOUT" ]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid"; rc=$?
            status="FAILED"; note="exited rc=${rc}"
            break
        fi
        if grep -qa 'listening on' "$log" 2>/dev/null; then
            status="OK"; note="loaded at ctx ${CTX}"
            break
        fi
        sleep 2; _el=$((_el + 2))
    done
    vram="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo '?')"
    if [ "$status" != "OK" ]; then
        err="$(grep -aiE 'error|failed|out of memory|unsupported|abort|invalid|unknown' "$log" \
               | tail -3 | tr '\n' ';' | cut -c1-180)"
        [ -n "$err" ] && note="${note} | ${err}"
    fi

    # tear down and wait for VRAM to release before the next model
    kill -TERM "$pid" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$pid" 2>/dev/null
    for _ in $(seq 1 30); do
        used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo 99999)"
        [ "${used}" -lt 2000 ] && break
        sleep 2
    done

    printf '%-58s %-8s %-9s %s\n' "$name" "$status" "$vram" "$note" | tee -a "$SUMMARY"
    echo "[*] ${name}: ${status} (VRAM ${vram} MiB) ${note}"
done

echo "============================================================="
echo "[*] Summary saved to ${SUMMARY}"
echo "[*] Note: baseline test (no MTP, no mmproj/vision). Vision adds ~0.9 GB,"
echo "[*]   MTP adds draft buffers; leave headroom when comparing to your card."