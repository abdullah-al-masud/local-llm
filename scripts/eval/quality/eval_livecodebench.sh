#!/usr/bin/env bash
# scripts/eval/quality/eval_livecodebench.sh
# ==============================================================================
# LiveCodeBench (LCB) quality evaluation against the LIVE llama-server
# (:8080, OpenAI-compatible /v1/chat/completions). Complements
# scripts/eval_quality.sh (lm-eval harness): LCB is NOT in lm-eval — it uses
# its own harness (repos/LiveCodeBench, gitignored upstream clone) with a
# dedicated venv (.venv-lcb).
#
# What it does:
#   1. Generates Python solutions for LCB code-generation problems via the
#      server's chat endpoint (OpenAIChat style -> OpenAIRunner).
#   2. Executes model-generated code against public+private tests
#      (LCB's own executor, resource-limited subprocesses).
#   3. Copies the result JSONs into benchmarks/results/livecodebench/<tag>/.
#
# Usage:
#   ./scripts/eval/quality/eval_livecodebench.sh smoke     # 15 problems (pipeline check)
#   ./scripts/eval/quality/eval_livecodebench.sh full      # whole release (default)
#   ./scripts/eval/quality/eval_livecodebench.sh full --release_version release_v1
#   Any extra args are passed through to lcb_runner.runner.main.
#
# Env:
#   LCB_PORT      server port              (default: eval.port from settings.yaml)
#   LCB_MODEL     served model alias       (default coder-primary)
#   LCB_N         samples per problem      (default 1; pass@1 from a single
#                 sample. Multi-sample pass@k needs enough server slots —
#                 llama-server caps per-request n (n_cmpl) at -np — so start
#                 the server with LLM_SLOTS>=LCB_N; preflight enforces it.)
#   LCB_TEMPERATURE  sampling temp         (default 0.2, LCB paper default)
#   LCB_MAX_TOKENS   max tokens/sample     (default 2000, LCB default)
#   LCB_MULTIPROCESS  parallel HTTP clients (default 4; server serializes,
#                 this only hides client-side latency)
#   LCB_NUM_PROCESS_EVALUATE  test-executor processes (default 8)
#   LCB_RELEASE   dataset release tag      (default release_latest = all
#                 releases v1..v6, ~4.5 GB first download, then cached)
#
# Notes:
#   - The server must already be running (scripts/start_server.sh).
#   - Must run from repos/LiveCodeBench CWD (LCB loads few-shot example files
#     via repo-relative paths).
#   - First run downloads the dataset from HF Hub (livecodebench/
#     code_generation_lite — not gated) into the HF cache.
#   - Results: repos/LiveCodeBench/output/<model_repr>/<scenario>_<n>_<temp>
#     .json (+ _eval.json, _eval_all.json), copied under
#     benchmarks/results/livecodebench/<tag>/<timestamp>/.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Repo root: scripts/eval/quality -> repo. (repos/, .venv-lcb and benchmarks/
# live at the repo root, NOT under scripts/ — the eval/ reorg kept ../../ here
# by mistake; fixed 2026-12-30.)
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
LCB_REPO="${REPO_ROOT}/repos/LiveCodeBench"
LCB_PY="${REPO_ROOT}/.venv-lcb/bin/python"

# Eval defaults from configs/settings.yaml (eval: section); LCB_* overrides.
eval "$(python3 "${SCRIPT_DIR}/../../yconf.py" shell settings)" || exit 1

PORT="${LCB_PORT:-${YCONF_EVAL_PORT}}"
MODEL="${LCB_MODEL:-coder-primary}"
N="${LCB_N:-1}"
TEMPERATURE="${LCB_TEMPERATURE:-0.2}"
MAX_TOKENS="${LCB_MAX_TOKENS:-2000}"
MULTIPROCESS="${LCB_MULTIPROCESS:-4}"
NUM_PROCESS_EVALUATE="${LCB_NUM_PROCESS_EVALUATE:-8}"
RELEASE="${LCB_RELEASE:-release_latest}"

MODE="${1:-full}"
shift || true

case "${MODE}" in
  smoke)
    EXTRA=(--debug)
    ;;
  full)
    EXTRA=()
    ;;
  *)
    echo "ERROR: unknown mode '${MODE}' (expected: smoke | full)" >&2
    exit 1
    ;;
esac

# --- Preflight ----------------------------------------------------------------
if [[ ! -x "${LCB_PY}" ]]; then
  echo "ERROR: ${LCB_PY} not found. Recreate the LCB venv (docs/EVALUATION.md §6)." >&2
  exit 1
fi

if [[ ! -d "${LCB_REPO}" ]]; then
  echo "ERROR: ${LCB_REPO} missing. Run ./scripts/clone_reference_repos.sh first." >&2
  exit 1
fi

if ! curl -s -m 5 "http://127.0.0.1:${PORT}/v1/models" | grep -q '"models"'; then
  echo "ERROR: no llama-server responding on :${PORT}. Start it first:" >&2
  echo "       ./scripts/start_server.sh" >&2
  exit 1
fi

# Multi-sample guard: llama-server caps OpenAI "n" (n_cmpl) at its -np slot
# count (server-schema.cpp: hard_limits(1, n_parallel)). With LCB_N > 1 the
# server must have been started with LLM_SLOTS >= LCB_N, or every request
# fails with a schema error.
if [ "${N}" -gt 1 ]; then
  SLOTS="$(curl -s -m 5 "http://127.0.0.1:${PORT}/props" \
    | grep -o '"total_slots":[0-9]*' | head -1 | cut -d: -f2)"
  if [ -n "${SLOTS}" ] && [ "${N}" -gt "${SLOTS}" ]; then
    echo "ERROR: LCB_N=${N} but the server on :${PORT} has total_slots=${SLOTS}." >&2
    echo "       llama-server caps per-request n at -np. Restart with:" >&2
    echo "         LLM_SLOTS=${N} ./scripts/start_server.sh" >&2
    exit 1
  fi
fi

# Cache-protection guard: LCB traffic evicts the live server's single
# --cache-prompt slot (the agent's long-prefix cache). Require explicit ack.
if [ "${PORT}" = "${YCONF_SV_PORT}" ] && [ "${LCB_ACK_CACHE_EVICTION:-0}" != "1" ]; then
  echo "[!] Target :${PORT} is the live server; this run will evict its prompt cache." >&2
  if [ -t 0 ]; then
    read -rp "    Continue and evict the cache? [y/N] " _ack
    case "${_ack}" in
      [yY]*) ;;
      *) echo "    Aborted. Set LCB_ACK_CACHE_EVICTION=1 to skip this prompt." >&2; exit 1 ;;
    esac
  else
    echo "    Aborted (non-interactive). Set LCB_ACK_CACHE_EVICTION=1 to proceed." >&2
    exit 1
  fi
fi

# --- Run ----------------------------------------------------------------------
# OPENAI_KEY: any non-empty string (llama-server ignores auth; the OpenAI SDK
# refuses to initialize without a key). OPENAI_BASE_URL points the SDK at the
# local server's chat endpoint.
cd "${LCB_REPO}"

echo "=== LiveCodeBench eval: mode=${MODE} model=${MODEL} n=${N} temp=${TEMPERATURE} (extra args: $*) ==="
echo "Results (upstream): ${LCB_REPO}/output/"

OPENAI_KEY="EMPTY" \
OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1" \
LCB_MODEL="${MODEL}" \
"${LCB_PY}" "${SCRIPT_DIR}/lcb_local_entry.py" \
  --model "${MODEL}" \
  --scenario codegeneration \
  --release_version "${RELEASE}" \
  --n "${N}" \
  --temperature "${TEMPERATURE}" \
  --max_tokens "${MAX_TOKENS}" \
  --multiprocess "${MULTIPROCESS}" \
  --openai_timeout 600 \
  --num_process_evaluate "${NUM_PROCESS_EVALUATE}" \
  --timeout 6 \
  --evaluate \
  "${EXTRA[@]}" "$@"

# --- Collect results ----------------------------------------------------------
STAMP="$(date +%Y%m%dT%H%M%S)"
TAG="$(echo "${MODEL}" | tr '[:upper:]' '[:lower:]')"
OUT_DIR="${REPO_ROOT}/benchmarks/results/livecodebench/${TAG}/${STAMP}_${MODE}_${RELEASE}"
mkdir -p "${OUT_DIR}"

shopt -s nullglob
for f in "${LCB_REPO}"/output/*/Scenario.codegeneration_${N}_${TEMPERATURE}*.json; do
  cp "${f}" "${OUT_DIR}/"
done
shopt -u nullglob

if compgen -G "${OUT_DIR}/*.json" > /dev/null; then
  echo "Done. Results copied to ${OUT_DIR}"
else
  echo "WARNING: no result JSONs found under ${LCB_REPO}/output/ — check the run log." >&2
  exit 1
fi