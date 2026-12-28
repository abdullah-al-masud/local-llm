#!/usr/bin/env bash
# ==============================================================================
# Model Downloader for Local Agentic Code Studio
# Selected Models:
#   1. Qwen2.5-Coder-32B-Instruct-GGUF (Q4_K_M) - Daily Driver Agent
#   2. DeepSeek-R1-Distill-Qwen-32B-GGUF (Q4_K_M) - Reasoning & Logic Specialist
#   3. Qwen2.5-Coder-1.5B-GGUF (Q8_0) - Fast Background Tab Autocomplete
#   4. Qwen4-35B-A3B-GGUF (UD-IQ3_S) - 35B MoE Flagship (3B active params, ~20-30 t/s)
#   5. mmproj-F16.gguf (Qwen4 vision projector, ~0.9 GB) - image inputs for
#      Qwen4-35B-A3B (natively multimodal); attach with LLM_VISION=1
# ==============================================================================

set -euo pipefail

# Shared, env-overridable paths: MODEL_DIR (see config.env.example).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "${MODEL_DIR}"

echo "================================================================="
echo "Target Model Storage Directory: ${MODEL_DIR}"
echo "================================================================="

download_model() {
    local repo="$1"
    local filename="$2"
    local desc="$3"

    echo ""
    echo "[+] Downloading: ${desc}"
    echo "    Repository: ${repo}"
    echo "    File:       ${filename}"

    if [ -f "${MODEL_DIR}/${filename}" ]; then
        echo "    --> File already exists at ${MODEL_DIR}/${filename}. Skipping."
    else
        hf download "${repo}" "${filename}" \
            --local-dir "${MODEL_DIR}"
        echo "    --> Completed: ${filename}"
    fi
}

echo "Select which models to download:"
echo "1) All models (Qwen 32B Coder + DeepSeek R1 32B + Qwen 1.5B Autocomplete + Qwen 4 35B) [~71 GB total]"
echo "2) Qwen2.5-Coder-32B-Instruct Q4_K_M only [~19.8 GB]"
echo "3) DeepSeek-R1-Distill-Qwen-32B Q4_K_M only [~19.8 GB]"
echo "4) Qwen2.5-Coder-1.5B-Instruct Q8_0 only (Autocomplete) [~1.8 GB]"
echo "5) Qwen4-35B-A3B UD-IQ4_XS only (~29.8 GB - 4-bit Flagship, Fits 100% in 24GB VRAM) + vision projector"
echo "6) Qwen4-35B-A3B UD-IQ3_S only (~27.8 GB - High speed 3-bit) + vision projector"
echo "q) Quit"

read -rp "Enter choice [1-6 or q]: " choice

case "$choice" in
    1)
        download_model "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF" "qwen2.5-coder-32b-instruct-q4_k_m.gguf" "Qwen 2.5 Coder 32B Instruct (Q4_K_M)"
        download_model "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF" "DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf" "DeepSeek R1 Distill Qwen 32B (Q4_K_M)"
        download_model "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF" "qwen2.5-coder-1.5b-instruct-q8_0.gguf" "Qwen 2.5 Coder 1.5B (Q8_0 for Autocomplete)"
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" "Qwen 4 35B A3B (UD-IQ4_XS Part 1/2)"
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" "Qwen 4 35B A3B (UD-IQ4_XS Part 2/2)"
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "mmproj-F16.gguf" "Qwen 4 35B A3B Vision Projector (F16, enables image input)"
        ;;
    2)
        download_model "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF" "qwen2.5-coder-32b-instruct-q4_k_m.gguf" "Qwen 2.5 Coder 32B Instruct (Q4_K_M)"
        ;;
    3)
        download_model "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF" "DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf" "DeepSeek R1 Distill Qwen 32B (Q4_K_M)"
        ;;
    4)
        download_model "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF" "qwen2.5-coder-1.5b-instruct-q8_0.gguf" "Qwen 2.5 Coder 1.5B (Q8_0 for Autocomplete)"
        ;;
    5)
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" "Qwen 4 35B A3B (UD-IQ4_XS Part 1/2)"
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" "Qwen 4 35B A3B (UD-IQ4_XS Part 2/2)"
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "mmproj-F16.gguf" "Qwen 4 35B A3B Vision Projector (F16, enables image input)"
        ;;
    6)
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf" "Qwen 4 35B A3B (UD-IQ3_S Part 1/2)"
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf" "Qwen 4 35B A3B (UD-IQ3_S Part 2/2)"
        download_model "unsloth/Qwen4-35B-A3B-GGUF" "mmproj-F16.gguf" "Qwen 4 35B A3B Vision Projector (F16, enables image input)"
        ;;
    q|Q)
        echo "Exiting."
        exit 0
        ;;
    *)
        echo "Invalid selection."
        exit 1
        ;;
esac

echo ""
echo "================================================================="
echo "Models ready in ${MODEL_DIR}:"
ls -lh "${MODEL_DIR}"/*.gguf "${MODEL_DIR}"/*/*.gguf 2>/dev/null || echo "No .gguf files found."
echo "================================================================="
