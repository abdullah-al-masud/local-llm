#!/usr/bin/env bash
# scripts/eval/quality/kv_quality_gate.sh
# ==============================================================================
# Q3 gate: A/B quality measurement of KV-cache quantization (q4_0 vs q8_0).
#
# WHY THIS EXISTS (docs/reviews.md Q3, 2026-12-30): the live default speed
# profile (maxspeed) runs q4_0 KV. KV quantization is the only numerics change
# in the whole stack, and until now it was "user-waived" — a 2026-12-20 core
# run on q4_0 existed but had no q8_0 counterpart, and "a number without a
# baseline is not a gate". This script makes the A/B reproducible:
#
#   run <kv-type> [tier-or-args...]
#       Runs the quality eval against a server started with the given KV type
#       and tags results under the model tag with the KV type:
#         benchmarks/results/eval/<model-tag>-kv-<kv-type>/<stamp>_kv-<kv>_<tier>/
#       Preflight inspects the RUNNING llama-server's command line for a
#       matching -ctk/-ctv value and aborts on mismatch (llama-server /props
#       does not expose the KV type, the process cmdline is the truth).
#       Example (quiet window, restart the server first):
#         LLM_KV=baseline ./scripts/start_server.sh        # q8_0 KV profile
#         ./scripts/eval/quality/kv_quality_gate.sh run q8_0 core
#
#   compare <dir-a> <dir-b> [--delta 0.02]
#       Compares two result bundles (e.g. a q4_0 run vs the q8_0 run) task by
#       task, metric by metric. FAILS (exit 1) when any shared metric differs
#       by more than --delta (absolute, default 0.02 = 2 points). Prints
#       per-metric stderr so noise can be judged alongside the delta.
#
# Full procedure (server restarts, needle workload, interpretation):
# docs/EVALUATION.md §4.1 "KV quality gate (Q3 — q4_0 vs q8_0)".
#
# Env:
#   EVAL_PORT    server port (default: eval.port from settings.yaml)
#   EVAL_MODEL   base model tag (default coder-primary; the KV type is
#                appended as -kv-<type>, so bundles never collide)
#   KV_GATE_DELTA  default --delta for compare
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../env.sh
source "${SCRIPT_DIR}/../../env.sh"

eval "$(python3 "${SCRIPT_DIR}/../../yconf.py" shell settings)" || exit 1

PORT="${EVAL_PORT:-${YCONF_EVAL_PORT}}"
BASE_TAG="${EVAL_MODEL:-coder-primary}"
DELTA="${KV_GATE_DELTA:-0.02}"

# Speed profiles whose KV type matches a requested raw KV type (settings.yaml
# speed_profiles.*.kv) — used to print the right restart command.
profile_for_kv() {
    local want="$1" name
    for name in baseline ngram maxspeed; do
        if [ "$(python3 "${SCRIPT_DIR}/../../yconf.py" get "speed_profiles.${name}.kv")" = "${want}" ]; then
            printf '%s' "${name}"
            return 0
        fi
    done
    return 0
}

cmd_run() {
    local kv="${1:-}"
    shift || true
    if [ -z "${kv}" ]; then
        echo "Usage: $0 run <kv-type> [tier-or-args for eval_quality.sh ...]" >&2
        echo "       kv-type: q8_0 | q4_0 | f16 | ... (llama-server -ctk values)" >&2
        exit 2
    fi

    # --- Preflight: the running server must actually use this KV type --------
    # pgrep -x matches the executable name exactly — a plain `pgrep -f
    # llama-server` ALSO matches the invoking shell's own command string (it
    # contains the word), which made the first match the wrapper, not the
    # server. /props does not expose the KV type; the process cmdline is the
    # truth.
    local pids pid cmdline actual_ctk matched="" seen_ctk=""
    pids="$(pgrep -x llama-server 2>/dev/null || true)"
    if [ -z "${pids}" ]; then
        echo "ERROR: no llama-server running. Start one with the ${kv} KV profile:" >&2
        local prof
        prof="$(profile_for_kv "${kv}")"
        if [ -n "${prof}" ]; then
            echo "       LLM_KV=${prof} ./scripts/start_server.sh   (profile '${prof}' uses kv=${kv})" >&2
        else
            echo "       (no settings.yaml speed profile uses kv=${kv}; start one manually with -ctk ${kv} -ctv ${kv})" >&2
        fi
        exit 1
    fi
    if [ "$(printf '%s\n' "${pids}" | wc -l)" -gt 1 ]; then
        echo "[!] More than one llama-server process running; checking each." >&2
    fi
    for pid in ${pids}; do
        cmdline="$(ps -o args= -p "${pid}" 2>/dev/null || true)"
        actual_ctk="$(printf '%s' "${cmdline}" | grep -oE -- '-ctk[= ][A-Za-z0-9_]+' | head -1 | awk '{print $NF}' | tr -d '=')"
        [ -n "${actual_ctk}" ] && seen_ctk="${actual_ctk}"
        if [ "${actual_ctk}" = "${kv}" ]; then
            matched=1
            break
        fi
    done
    if [ -z "${matched}" ]; then
        echo "ERROR: no running llama-server uses -ctk ${kv} (found: ${seen_ctk:-<none>})." >&2
        echo "       Restart it first — this gate measures a DIFFERENT KV config otherwise:" >&2
        local prof
        prof="$(profile_for_kv "${kv}")"
        [ -n "${prof}" ] && echo "         LLM_KV=${prof} ./scripts/start_server.sh"
        exit 1
    fi
    echo "[*] Server KV type confirmed: ${kv}"

    # --- Run eval_quality.sh with the KV type in the result tag --------------
    local tag="${BASE_TAG}-kv-${kv}"
    echo "[*] Quality eval under KV=${kv} (tag '${tag}'); results:"
    echo "    ${REPO_ROOT}/benchmarks/results/eval/${tag}/"
    EVAL_MODEL="${tag}" \
    EVAL_PORT="${PORT}" \
    EVAL_ACK_CACHE_EVICTION="${EVAL_ACK_CACHE_EVICTION:-1}" \
    "${SCRIPT_DIR}/eval_quality.sh" "$@"
}

cmd_compare() {
    local dir_a="" dir_b=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --delta) DELTA="$2"; shift 2 ;;
            *) if [ -z "${dir_a}" ]; then dir_a="$1"; elif [ -z "${dir_b}" ]; then dir_b="$1"; fi; shift ;;
        esac
    done
    if [ -z "${dir_a}" ] || [ -z "${dir_b}" ]; then
        echo "Usage: $0 compare <dir-a> <dir-b> [--delta 0.02]" >&2
        echo "       (result dirs from 'run', e.g. .../eval/coder-primary-kv-q4_0/<stamp>_*)" >&2
        exit 2
    fi
    for d in "${dir_a}" "${dir_b}"; do
        if [ ! -d "${d}" ]; then
            echo "ERROR: not a directory: ${d}" >&2
            exit 1
        fi
    done
    python3 "${SCRIPT_DIR}/kv_gate_compare.py" "${dir_a}" "${dir_b}" --delta "${DELTA}"
}

case "${1:-}" in
    run) shift; cmd_run "$@" ;;
    compare) shift; cmd_compare "$@" ;;
    *)
        echo "Usage: $0 {run <kv-type> [eval args...] | compare <dir-a> <dir-b> [--delta N]}" >&2
        echo "See docs/EVALUATION.md §4.1 for the full Q3 procedure." >&2
        exit 2
        ;;
esac