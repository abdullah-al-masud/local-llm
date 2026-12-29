#!/usr/bin/env bash
# scripts/eval/speed/benchmark_all.sh
# ==============================================================================
# Batch benchmark runner: for EACH selected model, launches a fresh
# llama-server, runs the fixed workload suite (scripts/eval/speed/bench_llm.py), stops
# the server, waits for VRAM to free, then moves on. Ends with the
# cross-run/cross-model comparison table (bench_llm.py --report).
#
# Model selection uses the same GGUF-header discovery as start_server.sh, so
# specs can be menu numbers, case-insensitive substrings of name/alias/path,
# or GGUF file paths.
#
# Usage:
#   ./scripts/eval/speed/benchmark_all.sh                  # interactive: menu + pick models
#   ./scripts/eval/speed/benchmark_all.sh --all            # every discovered model, no prompt
#   ./scripts/eval/speed/benchmark_all.sh 1 3 qwen4       # selected models (space/comma lists ok)
#   ./scripts/eval/speed/benchmark_all.sh --all --long    # --long & friends pass to bench_llm.py
#   ./scripts/eval/speed/benchmark_all.sh iq4_xs --modes baseline,mtp
#                                               # both speed modes for one model
#   ./scripts/eval/speed/benchmark_all.sh --list          # models discovered in MODEL_DIR
#
# Env:
#   BENCH_PORT          port for each per-model server (default 8080)
#   BENCH_CTX           context window per launch        (default 16384)
#   BENCH_NGL           GPU layers, -ngl                (default 99 = full offload)
#   BENCH_KV            KV cache type for baseline mode (default q8_0; mtp
#                       mode always forces q4_0 to match start_server.sh maxspeed)
#   BENCH_MODES         comma-separated speed modes: baseline|mtp
#                       (default baseline; --modes flag overrides). With more
#                       than one mode, result tags get a -<mode> suffix.
#   BENCH_LOAD_TIMEOUT  seconds to wait for model load  (default 300)
#   BENCH_DRY_RUN=1     resolve + print launch commands; launch nothing
#
# Speed-mode profiles (mirror scripts/start_server.sh LLM_KV=baseline|maxspeed):
#   baseline  q8_0 KV (BENCH_KV), no speculation — stable reference
#   mtp       q4_0 KV + --spec-type draft-mtp --spec-draft-n-max 2 + -bs
#             (MTP needs models shipping draft/nextn weights — Qwen4-35B-A3B
#             family; other models are skipped for mtp with a warning). At the
#             default BENCH_CTX=16384 the F-002 deep-context draft OOM does
#             not apply (it bites at ~130k+ depth).
#
# Notes:
#   - Refuses to start while a llama-server is already running (it needs the
#     port and free VRAM). To benchmark a server you started yourself, use
#     ./scripts/eval/speed/benchmark.sh instead.
#   - Each run is saved as benchmarks/results/bench_<stamp>_<tag>.json; the
#     final report pivots every saved run, so results accumulate across
#     invocations.
#   - After the batch, scripts/eval/speed/bench_summary.py regenerates the combined
#     comparison tables: benchmarks/results/benchmark_summary.csv plus the
#     README-friendly benchmark_summary_presentation.csv (the terminal
#     --report output is not saved anywhere; the CSVs are the persistent
#     copies). Then scripts/eval/speed/update_readme_benchmarks.py syncs the benchmark
#     table in README.md from the presentation CSV. Both steps can also be
#     run manually any time to refresh the tables.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared, env-overridable paths: MODEL_DIR, LOG_DIR, BIN_DIR, PATH (see env.sh).
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../../env.sh"

# Defaults from configs/settings.yaml (bench: section); BENCH_* env vars override.
eval "$(python3 "${SCRIPT_DIR}/../../yconf.py" shell settings)" || exit 1

PORT="${BENCH_PORT:-${YCONF_BENCH_PORT}}"
URL="http://127.0.0.1:${PORT}"
MODES="${BENCH_MODES:-${YCONF_BENCH_MODES}}"
CTX="${BENCH_CTX:-${YCONF_BENCH_CTX}}"
NGL="${BENCH_NGL:-${YCONF_BENCH_NGL}}"
KV="${BENCH_KV:-${YCONF_BENCH_KV}}"
LOAD_TIMEOUT="${BENCH_LOAD_TIMEOUT:-${YCONF_BENCH_LOAD_TIMEOUT_S}}"
DRY="${BENCH_DRY_RUN:-0}"

# ---- Arg split: positionals = model specs; -flags forward to bench_llm.py ----
SPECS=()
BENCH_ARGS=()
ALL=0
while [ $# -gt 0 ]; do
    case "$1" in
        --list|-l|list) exec "${SCRIPT_DIR}/../../list_models.sh" ;;
        --all|-a)       ALL=1; shift ;;
        --modes)
            [ $# -ge 2 ] || { echo "[!] --modes needs a value, e.g. --modes baseline,mtp" >&2; exit 1; }
            MODES="$2"; shift 2 ;;
        --modes=*)       MODES="${1#--modes=}"; shift ;;
        -*)              BENCH_ARGS+=("$1"); shift ;;
        *)               SPECS+=("$1"); shift ;;
    esac
done

# ---- Validate the mode list (baseline|mtp, comma-separated) ----
MODE_LIST=()
IFS=',' read -ra MODE_LIST <<< "${MODES}"
for m in "${MODE_LIST[@]}"; do
    case "${m}" in
        baseline|mtp) ;;
        *) echo "[!] Unknown speed mode '${m}' in BENCH_MODES/--modes='${MODES}' (valid: baseline, mtp)." >&2
           exit 1 ;;
    esac
done
MULTI_MODE=0
[ "${#MODE_LIST[@]}" -gt 1 ] && MULTI_MODE=1

# ---- Discovery (same GGUF-header scan as start_server.sh / benchmark.sh) ----
if ! command -v python3 >/dev/null 2>&1; then
    echo "[!] python3 is required for model discovery (scripts/gguf_info.py)." >&2
    exit 1
fi
if [ ! -d "${MODEL_DIR}" ]; then
    echo "[!] MODEL_DIR does not exist: ${MODEL_DIR}" >&2
    echo "    Set LOCAL_LLM_MODEL_DIR (env or config.env) and retry." >&2
    exit 1
fi
# MODEL_DIR + registry-declared search_dirs (configs/models.yaml) so models
# on other disks (SSD/HDD) are discovered too — same roots as start_server.sh.
mapfile -t MODEL_ROOTS < <(model_search_roots)
MODEL_TSV="$(python3 "${SCRIPT_DIR}/../../gguf_info.py" --all --tsv "${MODEL_ROOTS[@]}")" || MODEL_TSV=""
if [ -z "${MODEL_TSV}" ]; then
    echo "[!] No GGUF models discovered under ${MODEL_ROOTS[*]}." >&2
    exit 1
fi

# ---- Guard: this script launches its own server per model ----
if [ "${DRY}" != "1" ] && pgrep -f llama-server >/dev/null 2>&1; then
    echo "[!] llama-server is already running; benchmark_all.sh launches one per model."
    pgrep -af llama-server || true
    echo "    Stop it first:  pkill -TERM -f llama-server"
    echo "    (or benchmark the running server with ./scripts/eval/speed/benchmark.sh)"
    exit 1
fi

# ---- Resolve the selection into TSV rows ----
resolve_spec() {
    python3 "${SCRIPT_DIR}/../../gguf_info.py" --all --resolve "$1" "${MODEL_ROOTS[@]}"
}

SELECTED=()
if [ "${#SPECS[@]}" -gt 0 ]; then
    for spec in "${SPECS[@]}"; do
        row="$(resolve_spec "${spec}")" || exit 1
        SELECTED+=("${row}")
    done
elif [ "${ALL}" = "1" ]; then
    while IFS= read -r row; do SELECTED+=("${row}"); done <<< "${MODEL_TSV}"
elif [ -t 0 ]; then
    python3 "${SCRIPT_DIR}/../../gguf_info.py" --all --menu "${MODEL_ROOTS[@]}"
    echo ""
    read -rp "Models to benchmark: numbers (comma-separated), substrings, or 'a' for all [default: all]: " reply
    reply="${reply:-a}"
    if [ "${reply}" = "a" ] || [ "${reply}" = "all" ]; then
        while IFS= read -r row; do SELECTED+=("${row}"); done <<< "${MODEL_TSV}"
    else
        IFS=',' read -ra tokens <<< "${reply}"
        for spec in "${tokens[@]}"; do
            # trim surrounding whitespace
            spec="${spec#"${spec%%[![:space:]]*}"}"
            spec="${spec%"${spec##*[![:space:]]}"}"
            [ -n "${spec}" ] || continue
            row="$(resolve_spec "${spec}")" || exit 1
            SELECTED+=("${row}")
        done
    fi
else
    echo "[!] No model specs given and stdin is not a tty; pass specs or --all." >&2
    exit 1
fi

if [ "${#SELECTED[@]}" -eq 0 ]; then
    echo "[!] Nothing selected; aborting." >&2
    exit 1
fi

# ---- Pre-compute result tags; disambiguate duplicates ----
# Several quants of the same model share one alias base (alias_for()), which
# would collide result files (bench_<stamp>_<tag>.json) and report rows. When
# a base appears more than once in this selection, append the quant.
SELECTED_TAGS=()
for i in "${!SELECTED[@]}"; do
    alias_base="$(printf '%s' "${SELECTED[$i]}" | cut -f8 | cut -d, -f1)"
    tag="$(printf '%s' "${alias_base}" | sed 's/[^A-Za-z0-9._-]/-/g')"
    dup="$(printf '%s\n' "${SELECTED[@]}" | cut -f8 | cut -d, -f1 | grep -Fxc "${alias_base}" || true)"
    if [ "${dup:-1}" -gt 1 ]; then
        quant="$(printf '%s' "${SELECTED[$i]}" | cut -f4 | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9._-]/-/g')"
        tag="${tag}-${quant:-model}"
    fi
    SELECTED_TAGS+=("${tag}")
done

echo "[*] Will benchmark ${#SELECTED[@]} model(s) x modes [${MODES}] (tag, size, quant):"
for i in "${!SELECTED[@]}"; do
    row="${SELECTED[$i]}"
    printf '    - %s  [%s]  %s GB  (tag: %s)\n' \
        "$(printf '%s' "${row}" | cut -f2)" \
        "$(printf '%s' "${row}" | cut -f4)" \
        "$(printf '%s' "${row}" | cut -f5)" \
        "${SELECTED_TAGS[$i]}"
done
echo "[*] Server per model: -ngl ${NGL}, ctx ${CTX}, port ${PORT}; modes:"
for m in "${MODE_LIST[@]}"; do
    if [ "${m}" = "mtp" ]; then
        echo "      mtp      -> q4_0 KV + draft-mtp n-max 2 + -bs (start_server.sh maxspeed profile)"
    else
        echo "      baseline -> ${KV} KV, no speculation"
    fi
done

# ---- Per-model server lifecycle ----
SERVER_PID=""
cleanup() {
    if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill -TERM "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

wait_vram_free() {
    local used elapsed=0
    while [ "${elapsed}" -lt "${YCONF_BENCH_VRAM_WAIT_S}" ]; do
        used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 0)"
        [ -n "${used}" ] || used=0
        if [ "${used}" -lt "${YCONF_VRAM_WAIT_FREE_MIB}" ]; then
            echo "[*] VRAM free enough for next model (used: ${used} MiB after ${elapsed}s)."
            return 0
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
    echo "[!] VRAM still busy after ${YCONF_BENCH_VRAM_WAIT_S}s; continuing anyway." >&2
}

run_one() {
    local row="$1" tag="$2" mode="$3" path name quant size alias log rc=0
    IFS=$'\t' read -r path name _arch quant size _layers _ctx alias <<< "${row}"
    alias="${alias%%,*}"                       # base alias = bench target
    log="${LOG_DIR}/llama-server-bench-${tag}.log"

    # ---- Per-mode server profile (mirrors start_server.sh LLM_KV modes) ----
    local kv_type="${KV}" spec_args=()
    case "${mode}" in
        baseline)
            : ;;                                # kv_type stays ${KV}; no speculation
        mtp)
            # Shared maxspeed profile from configs/settings.yaml — the SAME
            # source as start_server.sh LLM_KV=maxspeed (LLM_MTP_* env
            # overrides are applied by yconf.py).
            eval "$(python3 "${SCRIPT_DIR}/../../yconf.py" shell speed-profile --name maxspeed)" || exit 1
            kv_type="${YCONF_PROFILE_KV}"
            spec_args=()
            local _line _parts
            while IFS= read -r _line; do
                [ -n "${_line}" ] || continue
                read -ra _parts <<< "${_line}"
                spec_args+=("${_parts[@]}")
            done < <(python3 "${SCRIPT_DIR}/../../yconf.py" speed-args --name maxspeed)
            if [ "${YCONF_PROFILE_BATCH_SAMPLING}" = "1" ]; then spec_args+=(-bs); fi
            # MTP needs the model to ship draft/nextn weights — authoritative
            # tensor probe (same as start_server.sh), not a filename heuristic.
            local _caps
            _caps="$(python3 "${SCRIPT_DIR}/../../gguf_info.py" --caps "${path}" 2>/dev/null || true)"
            case " ${_caps} " in
                *mtp*) ;;
                *) echo "[!] ${name} [${quant:-?}] ships no MTP draft weights; skipping mtp mode." >&2
                   return 2 ;;
            esac
            ;;
    esac

    echo ""
    echo "================================================================="
    echo "[*] Model: ${name} [${quant:-?}] ${size} GB   (tag: ${tag}, mode: ${mode})"
    echo "================================================================="

    if [ "${DRY}" = "1" ]; then
        echo "[dry-run] would launch:"
        echo "  llama-server --model ${path} --alias ${alias} --host 127.0.0.1 --port ${PORT} \\"
        echo "      -ngl ${NGL} -c ${CTX} -np 1 -ctk ${kv_type} -ctv ${kv_type} -fa on --cache-prompt${spec_args[*]+ ${spec_args[*]}}"
        echo "[dry-run] then: python3 bench_llm.py --url ${URL} --model ${alias} --tag ${tag}${BENCH_ARGS[*]+ ${BENCH_ARGS[*]}}"
        echo "[dry-run] log: ${log}"
        return 0
    fi

    llama-server \
        --model "${path}" \
        --alias "${alias}" \
        --host 127.0.0.1 \
        --port "${PORT}" \
        -ngl "${NGL}" \
        -c "${CTX}" \
        -np 1 \
        -ctk "${kv_type}" \
        -ctv "${kv_type}" \
        -fa on \
        --cache-prompt \
        ${spec_args[@]+"${spec_args[@]}"} \
        > "${log}" 2>&1 &
    SERVER_PID=$!
    echo "[*] llama-server started (PID ${SERVER_PID}), log: ${log}"

    # Wait for health; big GGUFs can take minutes to load from disk.
    local waited=0 ready=0
    while [ "${waited}" -lt "${LOAD_TIMEOUT}" ]; do
        if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
            echo "[!] Server died during load; last log lines:" >&2
            tail -n 20 "${log}" >&2 || true
            SERVER_PID=""
            return 1
        fi
        if curl -sf --max-time 2 "${URL}/health" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 2
        waited=$((waited + 2))
    done
    if [ "${ready}" != "1" ]; then
        echo "[!] Model not healthy after ${LOAD_TIMEOUT}s; skipping. Check ${log}" >&2
        cleanup
        wait "${SERVER_PID}" 2>/dev/null || true
        SERVER_PID=""
        return 1
    fi

    echo "[*] Server ready after ${waited}s; running benchmark suite..."
    python3 "${SCRIPT_DIR}/bench_llm.py" --url "${URL}" --model "${alias}" --tag "${tag}" \
        ${BENCH_ARGS[@]+"${BENCH_ARGS[@]}"} || rc=$?
    if [ "${rc}" -ne 0 ]; then
        echo "[!] bench_llm.py exited ${rc} for tag '${tag}'; continuing with next model." >&2
    fi

    # Stop this model's server, reap it, then wait for VRAM before the next.
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
    wait_vram_free
    return "${rc}"
}

FAILED=0
DONE=0
SKIPPED=0
for i in "${!SELECTED[@]}"; do
    for mode in "${MODE_LIST[@]}"; do
        run_tag="${SELECTED_TAGS[$i]}"
        # Suffix the tag per mode so baseline/mtp runs never collide in the
        # result files, report rows, or summary CSVs.
        [ "${MULTI_MODE}" = "1" ] && run_tag="${run_tag}-${mode}"
        rc=0
        run_one "${SELECTED[$i]}" "${run_tag}" "${mode}" || rc=$?
        case "${rc}" in
            0) DONE=$((DONE + 1)) ;;
            2) SKIPPED=$((SKIPPED + 1)) ;;   # mode not applicable to this model
            *) FAILED=$((FAILED + 1)) ;;
        esac
    done
done

echo ""
echo "================================================================="
if [ "${DRY}" = "1" ]; then
    echo "[dry-run] done; nothing launched."
    exit 0
fi
TOTAL_RUNS=$(( ${#SELECTED[@]} * ${#MODE_LIST[@]} ))
echo "[*] Benchmarked ${DONE}/${TOTAL_RUNS} run(s) (${#MODE_LIST[@]} mode(s) x ${#SELECTED[@]} model(s))."
if [ "${SKIPPED}" -gt 0 ]; then
    echo "[!] ${SKIPPED} run(s) skipped (mode not applicable to that model, e.g. mtp without draft weights)."
fi
if [ "${FAILED}" -gt 0 ]; then
    echo "[!] ${FAILED} run(s) failed (see warnings above)."
fi
echo "[*] Cross-run comparison (all saved results):"
python3 "${SCRIPT_DIR}/bench_llm.py" --report
echo "[*] Writing summary tables (CSV + README presentation CSV) ..."
python3 "${SCRIPT_DIR}/bench_summary.py" --presentation \
    || echo "[!] bench_summary.py failed; the JSON results are still saved." >&2
echo "[*] Syncing benchmark table in README.md ..."
python3 "${SCRIPT_DIR}/update_readme_benchmarks.py" \
    || echo "[!] update_readme_benchmarks.py failed; README left unchanged." >&2
if [ "${FAILED}" -gt 0 ]; then
    exit 1
fi
exit 0