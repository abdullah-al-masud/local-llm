#!/usr/bin/env bash
# scripts/eval/eval_dashboard.sh
# ==============================================================================
# Launcher for the Streamlit eval dashboard (scripts/eval/eval_dashboard.py).
# Creates .venv-dash (streamlit + requests) on first run, then serves the UI:
# select local models + benchmarks, queue eval runs, watch live progress,
# and browse saved results under benchmarks/results/.
#
# Usage:
#   ./scripts/eval/eval_dashboard.sh                  # http://127.0.0.1:8501
#   DASH_PORT=9000 ./scripts/eval/eval_dashboard.sh  # custom port
#   DASH_BROWSER=1 ./scripts/eval/eval_dashboard.sh # auto-open a browser window
#
# Env:
#   DASH_PORT        UI port            (default 8501)
#   DASH_BROWSER     1 = open browser   (default: headless, print URL)
#   EVAL_DASH_STATE  job-state dir      (default /tmp/eval-dashboard)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Repo root: scripts/eval -> repo (.venv-dash lives at the repo root; the
# eval/ reorg kept the old scripts/-relative .. here by mistake — fixed
# 2026-12-30).
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV="${REPO_ROOT}/.venv-dash"
PORT="${DASH_PORT:-8501}"

if [[ ! -x "${VENV}/bin/streamlit" ]]; then
    echo "[*] Creating dashboard venv at ${VENV} ..."
    if command -v uv >/dev/null 2>&1; then
        uv venv "${VENV}" --python 3.11
        uv pip install --python "${VENV}/bin/python" streamlit requests pyyaml
    else
        python3 -m venv "${VENV}"
        "${VENV}/bin/pip" install --upgrade pip
        "${VENV}/bin/pip" install streamlit requests pyyaml
    fi
fi

HEADLESS=(--server.headless true)
if [[ "${DASH_BROWSER:-0}" == "1" ]]; then
    HEADLESS=(--server.headless false)
fi

echo "[*] Eval dashboard: http://127.0.0.1:${PORT}"
exec "${VENV}/bin/streamlit" run "${SCRIPT_DIR}/eval_dashboard.py" \
    --server.port "${PORT}" \
    --server.address 127.0.0.1 \
    "${HEADLESS[@]}" \
    --browser.gatherUsageStats false