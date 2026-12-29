#!/usr/bin/env bash
# scripts/clone_reference_repos.sh
# ==============================================================================
# Re-create the optional external reference clones under repos/ (gitignored —
# they are separate upstream repositories and are NOT part of this repo).
#
# Nothing in this repository *requires* these clones: the assembled artifacts
# (.clinerules/, patches/, docs/) are already committed here. Clone them only
# if you want to browse the upstream sources referenced in docs/RESOURCES.md.
#
# Usage: ./scripts/clone_reference_repos.sh [target-dir]   (default: <repo>/repos)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET="${1:-${REPO_ROOT}/repos}"

mkdir -p "${TARGET}"

clone() {
    local url="$1" dir="$2" desc="$3"
    if [ -d "${TARGET}/${dir}/.git" ]; then
        echo "[=] ${dir} already cloned — skipping."
    else
        echo "[+] Cloning ${desc}: ${url} -> ${TARGET}/${dir}"
        git clone "${url}" "${TARGET}/${dir}"
    fi
}

clone "https://github.com/FlorianBruniaux/claude-code-ultimate-guide.git" claude-code  "Claude Code ultimate guide (agentic workflows)"
clone "https://github.com/cline/clinerules.git"                            cline-rules  "Community Cline rules & workflows"
clone "https://github.com/QwenLM/Qwen4.git"                               Qwen4        "Qwen4 official model repo & tech report"
clone "https://github.com/sudoingX/qwen4-35b-mtp.git"                     qwen4-35b-mtp "Qwen4-35B MTP speculative-decoding experiments (probe.py, sweeps)"
clone "https://github.com/LiveCodeBench/LiveCodeBench.git"                LiveCodeBench "LiveCodeBench harness (code-generation eval; see scripts/eval_livecodebench.sh)"

echo ""
echo "[✓] Reference clones ready in ${TARGET} (see docs/RESOURCES.md)."