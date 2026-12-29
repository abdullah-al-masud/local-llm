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
#   ./scripts/eval/quality/eval_quality.sh frontier         # aime25, mmlu_pro, ifeval
#   ./scripts/eval/quality/eval_quality.sh full             # core + gpqa_diamond + mmlu + ifeval
#   EVAL_TASKS="humaneval mbpp" \
#     ./scripts/eval/quality/eval_quality.sh custom         # arbitrary task list (dashboard)
#   ./scripts/eval/quality/eval_quality.sh core --limit 20  # extra args pass to lm_eval
#   ./scripts/eval/quality/eval_quality.sh --list-tasks     # show tier task lists
#
# Env:
#   EVAL_PORT     server port            (default: eval.port from settings.yaml)
#   EVAL_MODEL    served model name      (default coder-primary; any string —
#                 the server ignores it, it's just a result tag)
#   EVAL_TOKENIZER  local tokenizer dir (default: the models.yaml registry
#                 `tokenizer:` pairing for the SERVED model, resolved from
#                 /v1/models; auto-downloaded from its HF repo if missing.
#                 No pairing + no env -> loud failure, no silent default)
#   EVAL_CONCURRENCY  parallel requests  (default: eval.concurrency)
#   EVAL_TIMEOUT  per-request timeout s  (default: eval.timeout)
#   EVAL_MAX_LENGTH  harness context assumption (default: eval.max_length;
#                 passed to lm-eval as model_args max_length=... — see
#                 settings.yaml eval.max_length for why this must not be 2048)
#   EVAL_ACK_CACHE_EVICTION  1 = skip the prompt-cache-eviction confirmation
#
# Notes:
#   - The server must already be running (scripts/start_server.sh); this
#     script does NOT launch one (quality runs share the speed-bench server
#     config on purpose).
#   - Tasks use raw completion prompts -> /v1/completions (NOT chat).
#   - Task-config overrides live in scripts/eval/quality/tasks/ and are
#     loaded via --include_path (they shadow the packaged lm-eval tasks of
#     the same name; see tasks/aime25.yaml for the Q1 stop-token fix).
#   - humaneval* tasks execute model-generated code in a sandboxed test
#     harness; --confirm_run_unsafe_code is passed for them.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Repo root: scripts/eval/quality -> repo. (.venv-eval and benchmarks/ live
# at the repo root, NOT under scripts/ — the eval/ reorg kept ../../ paths
# here by mistake; fixed 2026-12-30.)
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../env.sh
source "${SCRIPT_DIR}/../../env.sh"

# Eval defaults from configs/settings.yaml (eval: section); EVAL_* overrides.
eval "$(python3 "${SCRIPT_DIR}/../../yconf.py" shell settings)" || exit 1

PORT="${EVAL_PORT:-${YCONF_EVAL_PORT}}"
MODEL="${EVAL_MODEL:-coder-primary}"
CONCURRENCY="${EVAL_CONCURRENCY:-${YCONF_EVAL_CONCURRENCY}}"
TIMEOUT="${EVAL_TIMEOUT:-${YCONF_EVAL_TIMEOUT}}"
MAX_LENGTH="${EVAL_MAX_LENGTH:-${YCONF_EVAL_MAX_LENGTH}}"

LM_EVAL="${REPO_ROOT}/.venv-eval/bin/lm_eval"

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

# Served model identity — drives registry tokenizer lookup. The GGUF path is
# the reliable key (the server alias may be a machine-wide suffix like
# 'coder-primary' that matches no registry entry); alias/name are fallbacks.
SERVED_PATH="$(curl -s -m 5 "http://127.0.0.1:${PORT}/props" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin).get("model_path",""))' \
  2>/dev/null || true)"
SERVED_ALIAS="$(curl -s -m 5 "http://127.0.0.1:${PORT}/v1/models" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' \
  2>/dev/null || true)"

# Cache-protection guard: eval traffic (raw completion prompts, concurrency
# ${CONCURRENCY}) evicts the live server's single --cache-prompt slot.
if [ "${PORT}" = "${YCONF_SV_PORT}" ] && [ "${EVAL_ACK_CACHE_EVICTION:-0}" != "1" ]; then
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

# --- Tokenizer resolution (G1) ------------------------------------------------
# Order: EVAL_TOKENIZER env -> models.yaml registry pairing for the SERVED
# model -> fail loudly. The old hardcoded Qwen4 default silently tokenized
# other models' outputs with the wrong vocabulary; now a model with no
# registry `tokenizer:` entry and no EVAL_TOKENIZER aborts with instructions.
resolve_tokenizer() {
  if [[ -n "${EVAL_TOKENIZER:-}" ]]; then
    if [[ ! -d "${EVAL_TOKENIZER}" ]]; then
      echo "ERROR: EVAL_TOKENIZER=${EVAL_TOKENIZER} is not a directory." >&2
      return 1
    fi
    printf '%s' "${EVAL_TOKENIZER}"
    return 0
  fi

  local tok repo include local_dir
  tok="$(python3 "${SCRIPT_DIR}/../../yconf.py" tokenizer-for \
    --path "${SERVED_PATH}" --alias "${SERVED_ALIAS:-${MODEL}}")" || true
  IFS=$'\t' read -r repo include local_dir <<< "${tok}"

  if [[ -z "${local_dir}" ]]; then
    echo "ERROR: no eval tokenizer pairing for served model" >&2
    echo "       (path='${SERVED_PATH}', alias='${SERVED_ALIAS:-${MODEL}}')." >&2
    echo "       Add a 'tokenizer:' block (repo/include/local) to its models.yaml" >&2
    echo "       registry entry, or set EVAL_TOKENIZER=/path/to/tokenizer/dir." >&2
    return 1
  fi

  local_dir="${MODEL_DIR}/${local_dir}"
  if [[ -d "${local_dir}" ]]; then
    printf '%s' "${local_dir}"
    return 0
  fi

  # Missing locally: auto-download from the registry's HF repo when possible.
  if [[ -n "${repo}" && -n "${include}" ]]; then
    echo "[*] Tokenizer dir missing: ${local_dir}"
    echo "    Downloading '${include}' from ${repo} ..."
    hf download "${repo}" --include "${include}" --local-dir "${local_dir}" || return 1
    printf '%s' "${local_dir}"
    return 0
  fi

  echo "ERROR: tokenizer dir ${local_dir} is missing and the registry entry" >&2
  echo "       for '${SERVED_ALIAS:-${MODEL}}' has no repo/include to download it from." >&2
  return 1
}

TOKENIZER="$(resolve_tokenizer)" || exit 1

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
OUT_DIR="${REPO_ROOT}/benchmarks/results/eval/${TAG}/${STAMP}_${TIER_TAG}"
mkdir -p "${OUT_DIR}"

echo "=== Quality eval: tier=${TIER} tasks=[${TASKS}] model=${MODEL} ==="
echo "Results -> ${OUT_DIR}"

# --- Run ----------------------------------------------------------------------
# tasks/ overrides (aime25 stop tokens) shadow the packaged lm-eval configs;
# max_length must exceed the largest task's max_gen_toks + prompt length
# (settings.yaml eval.max_length — the 2048 default emptied AIME prompts).
# tokenized_requests=False sends the ORIGINAL prompt strings (the server
# tokenizes with its own vocabulary — no detokenize round-trip). Required:
# the current llama-server build rejects token-ID-array prompts with
# "[json.exception.type_error.302] type must be string, but is array"
# (verified 2026-12-30 against the live patched build; the 2026-12-22 server
# accepted arrays). With it off, harness-side max_length truncation is
# skipped — the server's -c context is the limit and rejects loudly.
INCLUDE_PATH_ARGS=()
if [ -d "${SCRIPT_DIR}/tasks" ]; then
    INCLUDE_PATH_ARGS=(--include_path "${SCRIPT_DIR}/tasks")
fi

"${LM_EVAL}" \
  --model local-completions \
  --model_args "model=${MODEL},base_url=http://127.0.0.1:${PORT}/v1/completions,tokenizer=${TOKENIZER},num_concurrency=${CONCURRENCY},timeout=${TIMEOUT},max_length=${MAX_LENGTH},tokenized_requests=False" \
  --tasks ${TASKS} \
  "${UNSAFE_FLAG[@]}" \
  "${LIMIT[@]}" \
  "${EXTRA_ARGS[@]}" \
  "${INCLUDE_PATH_ARGS[@]}" \
  --output_path "${OUT_DIR}" \
  2>&1 | tee "${OUT_DIR}/stdout.log"

echo
echo "Done. Results in ${OUT_DIR} (results_*.json + stdout.log)."