#!/usr/bin/env bash
# scripts/eval/quality/eval_quality.sh
# ==============================================================================
# Quality-evaluation wrapper: runs lm-evaluation-harness tasks against the
# LIVE llama-server (:8080, OpenAI-compatible /v1/completions) and saves a
# timestamped result bundle under benchmarks/results/eval/<model-tag>/.
#
# This is the benchmark-level QUALITY gate (complementing the speed benchmarks
# in scripts/eval/speed/benchmark*.sh and the greedy output-hash gate). See
# docs/EVALUATION.md for benchmark selection rationale, raw-harness usage,
# and gotchas.
#
# Usage:
#   ./scripts/eval/quality/eval_quality.sh smoke            # gsm8k --limit 5 (pipeline check)
#   ./scripts/eval/quality/eval_quality.sh core             # humaneval, humaneval_plus, mbpp, gsm8k
#   ./scripts/eval/quality/eval_quality.sh frontier         # gpqa_diamond, aime25, mmlu_pro, ifeval
#   ./scripts/eval/quality/eval_quality.sh full             # core + gpqa_diamond + mmlu + ifeval
#   EVAL_TASKS="humaneval mbpp" \
#     ./scripts/eval/quality/eval_quality.sh custom         # arbitrary task list (dashboard)
#   ./scripts/eval/quality/eval_quality.sh core --limit 20  # extra args pass to lm_eval
#   ./scripts/eval/quality/eval_quality.sh --list-tasks     # show tier task lists
#
# Env:
#   EVAL_PORT     server port            (default 8080)
#   EVAL_MODEL    served model name      (default coder-primary; any string —
#                 the server ignores it, it's just a result tag)
#   EVAL_TOKENIZER  local tokenizer dir (default: MODEL_DIR/tokenizers/
#                 Qwen4-35B-A3B/tokenizer-compat; auto-downloaded if missing)
#   EVAL_CONCURRENCY  parallel requests  (default 2)
#   EVAL_ACK_CACHE_EVICTION  1 = skip the prompt-cache-eviction confirmation
#   EVAL_TIMEOUT  per-request timeout s  (default 900)
#
# Notes:
#   - The server must already be running (scripts/start_server.sh); this
#     script does NOT launch one (quality runs share the speed-bench server
#     config on purpose).
#   - Tasks use raw completion prompts -> /v1/completions (NOT chat).
#   - humaneval* tasks execute model-generated code in a sandboxed test
#     harness; --confirm_run_unsafe_code is passed for them.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env.sh
source "${SCRIPT_DIR}/../../env.sh"

PORT="${EVAL_PORT:-8080}"
MODEL="${EVAL_MODEL:-coder-primary}"
TOKENIZER="${EVAL_TOKENIZER:-${MODEL_DIR}/tokenizers/Qwen4-35B-A3B/tokenizer-compat}"
CONCURRENCY="${EVAL_CONCURRENCY:-2}"
TIMEOUT="${EVAL_TIMEOUT:-900}"

LM_EVAL="${SCRIPT_DIR}/../../.venv-eval/bin/lm_eval"

# --- Tier definitions ---------------------------------------------------------
TIER_SMOKE="gsm8k"
TIER_CORE="humaneval humaneval_plus mbpp gsm8k"
# Frontier-grade benchmarks frontier labs report (late-2026): AIME 2025,
# MMLU-Pro (5-shot, 14 subjects, 12k items), IFEval. All validated end-to-end
# against local-completions on lm-eval 0.4.13.
# NOTE: gpqa_diamond_* is deliberately EXCLUDED — Idavidrein/gpqa is a gated
# HF dataset (needs HF_TOKEN + gate acceptance at
# https://huggingface.co/datasets/Idavidrein/gpqa). Add it back to this tier
# once authenticated. LiveCodeBench / SWE-bench / tau2 / Terminal-Bench are
# NOT in lm-eval — separate harnesses.
TIER_FRONTIER="aime25 mmlu_pro ifeval"
# NOTE: lm-eval >= 0.4.10 renamed 'mmlu_flan_n_shot' -> '*_generative' /
# '*_loglikelihood' variants (verified against installed 0.4.13).
TIER_FULL="${TIER_CORE} gpqa_diamond_cot_n_shot mmlu_flan_n_shot_generative ifeval"

# --- Args ---------------------------------------------------------------------
TIER="${1:-core}"
shift || true
# Result-dir suffix; 'custom' refines it to the actual task list (below).
TIER_TAG="${TIER}"

# Extract wrapper-consumed --limit (both "--limit N" and "--limit=N" forms);
# everything else passes through to lm_eval.
LIMIT=()
EXTRA_ARGS=()
WAIT_NEXT=0
for a in "$@"; do
  if [[ ${WAIT_NEXT} -eq 1 ]]; then
    # Value belonging to a preceding bare "--limit".
    LIMIT=(--limit "${a}")
    WAIT_NEXT=0
    continue
  fi
  if [[ "${a}" == "--limit" ]]; then
    WAIT_NEXT=1
    continue
  fi
  if [[ "${a}" == --limit=* ]]; then
    LIMIT=("${a}")
    continue
  fi
  EXTRA_ARGS+=("${a}")
done

case "${TIER}" in
  --list-tasks|-l)
    echo "smoke: ${TIER_SMOKE}"
    echo "core:  ${TIER_CORE}"
    echo "frontier: ${TIER_FRONTIER}"
    echo "full:  ${TIER_FULL}"
    echo "custom: (set EVAL_TASKS=\"task1 task2 ...\")"
    exit 0
    ;;
  smoke) TASKS="${TIER_SMOKE}" ;;
  core)  TASKS="${TIER_CORE}" ;;
  frontier) TASKS="${TIER_FRONTIER}" ;;
  full)  TASKS="${TIER_FULL}" ;;
  custom)
    TASKS="${EVAL_TASKS:-}"
    if [[ -z "${TASKS//[[:space:]]/}" ]]; then
      echo "ERROR: tier 'custom' requires EVAL_TASKS=\"task1 task2 ...\" (space-separated lm-eval task names)" >&2
      exit 1
    fi
    TIER_TAG="custom-$(echo "${TASKS}" | tr ' ' '+' | tr ',' '+')"
    ;;
  *)
    echo "ERROR: unknown tier '${TIER}' (expected: smoke | core | frontier | full | custom | --list-tasks)" >&2
    exit 1
    ;;
esac

# --- Preflight ----------------------------------------------------------------
if [[ ! -x "${LM_EVAL}" ]]; then
  echo "ERROR: ${LM_EVAL} not found. Recreate the eval venv (docs/EVALUATION.md §5)." >&2
  exit 1
fi

if ! curl -s -m 5 "http://127.0.0.1:${PORT}/v1/models" | grep -q '"models"'; then
  echo "ERROR: no llama-server responding on :${PORT}. Start it first:" >&2
  echo "       ./scripts/start_server.sh" >&2
  exit 1
fi

# Cache-protection guard: eval traffic (raw completion prompts, concurrency
# ${CONCURRENCY}) evicts the live server's single --cache-prompt slot.
if [ "${PORT}" = "8080" ] && [ "${EVAL_ACK_CACHE_EVICTION:-0}" != "1" ]; then
  echo "[!] Target :${PORT} is the live server; this eval run will evict its prompt cache." >&2
  if [ -t 0 ]; then
    read -rp "    Continue and evict the cache? [y/N] " _ack
    case "${_ack}" in
      [yY]*) ;;
      *) echo "    Aborted. Set EVAL_ACK_CACHE_EVICTION=1 to skip this prompt." >&2; exit 1 ;;
    esac
  else
    echo "    Aborted (non-interactive). Set EVAL_ACK_CACHE_EVICTION=1 to proceed." >&2
    exit 1
  fi
fi

if [[ ! -d "${TOKENIZER}" ]]; then
  echo "Tokenizer dir missing: ${TOKENIZER}"
  echo "Downloading tokenizer-compat files from Qwen/Qwen4-35B-A3B ..."
  hf download Qwen/Qwen4-35B-A3B --include 'tokenizer-compat/*' \
    --local-dir "${MODEL_DIR}/tokenizers/Qwen4-35B-A3B"
fi

# humaneval* executes generated code: task yaml marks unsafe_code (harness
# flag) AND the code_eval metric requires HF_ALLOW_CODE_EVAL=1 (its own gate).
UNSAFE_FLAG=()
for t in ${TASKS}; do
  if [[ "${t}" == humaneval* ]]; then
    UNSAFE_FLAG=(--confirm_run_unsafe_code)
    export HF_ALLOW_CODE_EVAL=1
    break
  fi
done

# --- Result path --------------------------------------------------------------
STAMP="$(date +%Y%m%dT%H%M%S)"
TAG="$(echo "${MODEL}" | tr '[:upper:]' '[:lower:]')"
OUT_DIR="${SCRIPT_DIR}/../../benchmarks/results/eval/${TAG}/${STAMP}_${TIER_TAG}"
mkdir -p "${OUT_DIR}"

echo "=== Quality eval: tier=${TIER} tasks=[${TASKS}] model=${MODEL} ==="
echo "Results -> ${OUT_DIR}"

# --- Run ----------------------------------------------------------------------
"${LM_EVAL}" \
  --model local-completions \
  --model_args "model=${MODEL},base_url=http://127.0.0.1:${PORT}/v1/completions,tokenizer=${TOKENIZER},num_concurrency=${CONCURRENCY},timeout=${TIMEOUT}" \
  --tasks ${TASKS} \
  "${UNSAFE_FLAG[@]}" \
  "${LIMIT[@]}" \
  "${EXTRA_ARGS[@]}" \
  --output_path "${OUT_DIR}" \
  2>&1 | tee "${OUT_DIR}/stdout.log"

echo
echo "Done. Results in ${OUT_DIR} (results_*.json + stdout.log)."