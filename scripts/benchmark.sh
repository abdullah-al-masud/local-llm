#!/usr/bin/env bash
# scripts/benchmark.sh
# ==============================================================================
# Benchmark wrapper (Task 1): runs the fixed workload suite against the live
# llama-server and saves a timestamped JSON result under benchmarks/results/.
#
# Usage:
#   ./scripts/benchmark.sh baseline              # tag=baseline, standard suite
#   ./scripts/benchmark.sh mtp --long            # extra args pass to bench_llm.py
#   ./scripts/benchmark.sh compare a.json b.json # diff two runs (delegates)
#
# Env: BENCH_URL (default http://127.0.0.1:8080), BENCH_MODEL (default qwen4-35b-a3b)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
URL="${BENCH_URL:-http://127.0.0.1:8080}"
MODEL="${BENCH_MODEL:-qwen4-35b-a3b}"

if [ "${1:-}" = "compare" ]; then
    shift
    python3 "${SCRIPT_DIR}/bench_llm.py" --compare "$@"
    exit $?
fi

TAG="${1:-run}"

# Health check before spending minutes on a run.
if ! curl -sf --max-time 5 "${URL}/health" >/dev/null 2>&1; then
    echo "[!] No healthy llama-server at ${URL}. Start it first:"
    echo "    ./scripts/start_server.sh   (interactive: model 3 + speed mode)"
    echo "    HELPME_MODEL=3 HELPME_KV=maxspeed ./scripts/start_server.sh   (Qwen4 max-speed)"
    exit 1
fi

echo "[*] Benchmarking ${URL} (model: ${MODEL}, tag: ${TAG})"
python3 "${SCRIPT_DIR}/bench_llm.py" --url "${URL}" --model "${MODEL}" --tag "${TAG}" "${@:2}"