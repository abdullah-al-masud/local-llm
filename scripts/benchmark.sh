#!/usr/bin/env bash
# scripts/benchmark.sh
# ==============================================================================
# Benchmark wrapper: runs the fixed workload suite (scripts/bench_llm.py)
# against the live llama-server and saves a timestamped JSON result under
# benchmarks/results/. Model selection uses the same GGUF-header discovery as
# start_server.sh, so BENCH_MODEL can be a menu number or a substring.
#
# Usage:
#   ./scripts/benchmark.sh baseline               # tag=baseline, standard suite
#   ./scripts/benchmark.sh mtp --long             # extra args pass to bench_llm.py
#   ./scripts/benchmark.sh --list                 # models discovered in MODEL_DIR
#   ./scripts/benchmark.sh report [results-dir]   # cross-run / cross-model table
#   ./scripts/benchmark.sh compare a.json b.json  # diff two runs (delegates)
#
# Env:
#   BENCH_URL    server URL (default http://127.0.0.1:8080)
#   BENCH_MODEL  number from --list, substring of a discovered name/alias/path,
#                or an exact alias (default qwen4-35b-a3b)
#
# Comparing models: start each model's server, run `benchmark.sh <tag>`, then
# `benchmark.sh report` to pivot every saved run into decode/TTFT/prefill tables.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared, env-overridable paths: MODEL_DIR, REPO_ROOT, PATH (see env.sh).
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

URL="${BENCH_URL:-http://127.0.0.1:8080}"

case "${1:-}" in
    compare) shift; exec python3 "${SCRIPT_DIR}/bench_llm.py" --compare "$@" ;;
    report)  shift; exec python3 "${SCRIPT_DIR}/bench_llm.py" --report "${1:-${REPO_ROOT}/benchmarks/results}" ;;
    --list|-l|list) exec "${SCRIPT_DIR}/list_models.sh" ;;
esac

TAG="${1:-run}"

# Health check before spending minutes on a run.
if ! curl -sf --max-time 5 "${URL}/health" >/dev/null 2>&1; then
    echo "[!] No healthy llama-server at ${URL}. Start it first:"
    echo "    ./scripts/start_server.sh                             (interactive)"
    echo "    LLM_MODEL=qwen4 LLM_KV=maxspeed ./scripts/start_server.sh"
    exit 1
fi

# Resolve BENCH_MODEL through the shared discovery (number / substring / path).
# Falls back to using the value verbatim (exact alias or server-side model name).
MODEL_SPEC="${BENCH_MODEL:-qwen4-35b-a3b}"
MODEL_ROW="$(python3 "${SCRIPT_DIR}/gguf_info.py" --all --resolve "${MODEL_SPEC}" "${MODEL_DIR}" 2>/dev/null || true)"
if [ -n "${MODEL_ROW}" ]; then
    # TSV column 8 is the alias list; the server registers "<alias>,coder-primary",
    # so target the base alias (before the first comma).
    MODEL="$(printf '%s' "${MODEL_ROW}" | cut -f8 | cut -d, -f1)"
    echo "[*] Resolved BENCH_MODEL='${MODEL_SPEC}' -> '${MODEL}'"
else
    MODEL="${MODEL_SPEC}"
fi

echo "[*] Benchmarking ${URL} (model: ${MODEL}, tag: ${TAG})"
python3 "${SCRIPT_DIR}/bench_llm.py" --url "${URL}" --model "${MODEL}" --tag "${TAG}" "${@:2}"