#!/usr/bin/env bash
# scripts/download_models.sh
# ==============================================================================
# Model downloader — recipes live in configs/models.yaml (downloads: section),
# served through scripts/yconf.py. No hardcoded roster in this script: to add
# a model, append a `downloads:` entry (HF repo + file paths) to the YAML and
# it shows up in the menu automatically.
#
# Usage:
#   ./scripts/download_models.sh              # interactive menu
#   ./scripts/download_models.sh --list       # show recipes, download nothing
#   ./scripts/download_models.sh <id|N>       # direct: recipe id or menu number
#                                             # (bundles like 'all' expand)
#
# Existing files are skipped (hf download is resumable anyway).
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared, env-overridable paths: MODEL_DIR (see config.env.example).
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[!] python3 is required (configs/yconf.py + hf CLI wrapper)." >&2
    exit 1
fi

YCONF="${SCRIPT_DIR}/yconf.py"

mkdir -p "${MODEL_DIR}"

echo "================================================================="
echo "Target Model Storage Directory: ${MODEL_DIR}"
echo "Recipes: ${SCRIPT_DIR}/../configs/models.yaml"
echo "================================================================="

download_model() {
    local repo="$1"
    local filename="$2"
    # Optional per-recipe dest_dir (models.yaml); "" = MODEL_DIR. Lets hot
    # models download straight to an SSD while bulk stays on the HDD.
    local dest_dir="${3:-${MODEL_DIR}}"

    echo ""
    echo "[+] Downloading: ${filename}"
    echo "    Repository: ${repo}"

    if [ -f "${dest_dir}/${filename}" ]; then
        echo "    --> File already exists at ${dest_dir}/${filename}. Skipping."
    else
        mkdir -p "${dest_dir}"
        hf download "${repo}" "${filename}" \
            --local-dir "${dest_dir}"
        echo "    --> Completed: ${filename}"
    fi
}

# Download every (repo, file, dest) triple printed by yconf for one
# recipe/bundle id; empty dest falls back to MODEL_DIR.
download_recipe() {
    local id="$1" repo file dest files
    files="$(python3 "${YCONF}" download-files --id "${id}")" || exit 1
    echo ""
    echo "[*] Recipe '${id}':"
    while IFS=$'\t' read -r repo file dest; do
        [ -n "${repo}" ] || continue
        download_model "${repo}" "${file}" "${dest:-${MODEL_DIR}}"
    done <<< "${files}"
}

# Resolve a user selection (menu number or recipe id) to a recipe id.
resolve_selection() {
    local sel="$1"
    if [[ "${sel}" =~ ^[0-9]+$ ]]; then
        python3 "${YCONF}" download-id --index "${sel}"
    else
        printf '%s' "${sel}"
    fi
}

MENU="$(python3 "${YCONF}" download-menu)" || exit 1

case "${1:-}" in
    --list|-l|list)
        echo "${MENU}"
        exit 0
        ;;
    "")
        echo "Select which models to download:"
        echo "${MENU}"
        echo "q) Quit"
        echo ""
        read -rp "Enter choice [menu number, recipe id, or q]: " choice
        if [ "${choice}" = "q" ] || [ "${choice}" = "Q" ]; then
            echo "Exiting."
            exit 0
        fi
        RECIPE_ID="$(resolve_selection "${choice:-}")" || exit 1
        ;;
    *)
        RECIPE_ID="$(resolve_selection "$1")" || exit 1
        ;;
esac

download_recipe "${RECIPE_ID}"

echo ""
echo "================================================================="
echo "Models ready in ${MODEL_DIR}:"
ls -lh "${MODEL_DIR}"/*.gguf "${MODEL_DIR}"/*/*.gguf 2>/dev/null || echo "No .gguf files found."
echo "================================================================="