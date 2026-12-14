# docs/RESOURCES.md — External resources used by this setup

Curated catalog of every external project, model, and reference this repository
builds on. **None of these are committed here** — optional clones live under
gitignored `repos/` (recreate with `scripts/clone_reference_repos.sh`), and
weights are downloaded to `$LOCAL_LLM_MODEL_DIR` by `scripts/download_models.sh`.

---

## 1. Models (Hugging Face)

| Resource | URL | Used for |
|---|---|---|
| `unsloth/Qwen4-35B-A3B-GGUF` | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF | **Primary model.** UD-IQ4_XS (2 shards, ~30 GB) flagship; UD-IQ3_S fallback |
| `Qwen/Qwen4` | https://huggingface.co/Qwen/Qwen4 | Official weights & tech report (local clone: `repos/Qwen4`) |
| `Qwen/Qwen2.5-Coder-32B-Instruct-GGUF` | https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct-GGUF | Dense daily-driver agent (Q4_K_M) |
| `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` | https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF | Tab-autocomplete sidecar (Q8_0, FIM) |
| `unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF` | https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF | Deep-reasoning model (Q4_K_M) |

## 2. Inference engine & tooling

| Resource | URL | Used for |
|---|---|---|
| `ggml-org/llama.cpp` | https://github.com/ggml-org/llama.cpp | Inference engine (`llama-server`), built with `GGML_CUDA_FA_ALL_QUANTS=ON`. **Locally patched** — see `patches/README.md` |
| `ggml-org/llama.cpp` PR #27569 / issue tracker | https://github.com/ggml-org/llama.cpp | Context for the MTP draft-ctx behavior our patch caps |
| Hugging Face Hub CLI (`hf`) | https://github.com/huggingface/huggingface_hub | Model downloads (`hf download`) |
| `unslothai/unsloth` | https://github.com/unslothai/unsloth | Dynamic quantization tooling (UD-IQ4_XS quants) |
| aider | https://github.com/Aider-AI/aider | Terminal pair programming (`configs/.aider.conf.yml`) |
| Cline | https://github.com/cline/cline | Primary VS Code agent (OpenAI-compatible provider) |
| Continue.dev | https://github.com/continuedev/continue | Chat + tab autocomplete (`configs/continue-config.json`) |
| Roo Code | https://github.com/RooCodeInc/Roo-Code | Alternative VS Code agent (`configs/roo-code-settings.json`) |

## 3. Agent rules & workflows (sources for `.clinerules/`)

| Resource | URL | Used for |
|---|---|---|
| `cline/clinerules` | https://github.com/cline/clinerules | Community Cline rules & workflows (local clone: `repos/cline-rules`) |
| `FlorianBruniaux/claude-code-ultimate-guide` | https://github.com/FlorianBruniaux/claude-code-ultimate-guide | Agentic workflow patterns, skills structure (local clone: `repos/claude-code`) |

The assembled, cache-friendly ruleset in `.clinerules/` is a hybrid derived from
these plus project-specific rules (baby-steps, context-budget, testing strategy,
security audit, etc.).

## 4. Qwen4 / MTP speculative-decoding research

Primary references behind `RESEARCH_INFERENCE_SPEEDUPS.md` and
`docs/performance/`:

| Resource | URL | Relevance |
|---|---|---|
| `sudoingX/qwen4-35b-mtp` | https://github.com/sudoingX/qwen4-35b-mtp | **Closest match to our hardware+model** (RTX 3090 24 GB, UD-IQ4_XS, llama.cpp). Source of `probe.py` acceptance harness & MTP sweeps (Apache-2.0). Local clone: `repos/qwen4-35b-mtp` |
| `UnsignedChad/qwen4-freetoken-mtp` | https://github.com/UnsignedChad/qwen4-freetoken-mtp | Reference repo for Qwen4 MTP techniques |
| `thc1006/qwen3.6-speculative-decoding-rtx3090` | https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090 | Cautionary 3000+ arm benchmark (retracted its own headline claim) — shaped our guardrail methodology |
| `Redstone-UI/qwen4-mtp-research` | https://github.com/Redstone-UI/qwen4-mtp-research | Fresh Qwen4 MTP research |
| `0xSero/turboquant` | https://github.com/0xSero/turboquant | KV-cache compression (ICLR 2026) |
| `QwenLM/Qwen4` | https://github.com/QwenLM/Qwen4 | Official model & deployment guidance (local clone: `repos/Qwen4`) |

## 5. Broader catalog

[`docs/recommended-repos.csv`](recommended-repos.csv) — 100-repo machine-readable
catalog (engines, quantization, kernels, KV-cache/spec-decode, evaluation)
screened during the research phase. `RESEARCH_INFERENCE_SPEEDUPS.md` contains the
tiered analysis and verdicts for each.

---

## Licensing & attribution notes

- **llama.cpp** — MIT. Our `patches/` modifications are distributed separately
  here and do not alter upstream's license.
- **Qwen4 / Qwen2.5 weights & quants** — governed by the Qwen license and the
  respective Hugging Face repo terms; unsloth dynamic quants follow their repo.
- **`.clinerules/` content** — derived from community repositories listed in §3;
  review upstream licenses before redistribution if you fork this setup
  commercially.
- **`sudoingX/qwen4-35b-mtp`** — Apache-2.0.