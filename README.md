# Local Agentic LLM Code Studio

![Local Agentic LLM Code Studio — VS Code with Cline drives an OpenAI-compatible llama.cpp server that fully offloads Qwen4-35B, Qwen2.5-Coder-32B and DeepSeek-R1-32B onto a single RTX 3090 Ti: zero API cost, full code privacy](assets/hero.svg)

Run a Cursor/Copilot-class AI coding assistant **entirely on your own hardware** —
zero API cost, full code privacy, no rate limits.

This repository is a complete, reproducible workstation setup:
**Qwen4-35B-A3B (35B MoE, 3B active) served by llama.cpp on a single RTX 3090 Ti
(24 GB VRAM)**, wired into VS Code agents — **Cline** as the primary agent —
plus a curated `.clinerules/` framework, the benchmarking harness, performance
research, and a llama.cpp patch that make deep-context agent loops fast and stable.

> **Hardware reference target:** NVIDIA RTX 3090 Ti 24 GB · Intel i7-12700K · 64 GB RAM · Ubuntu/Debian Linux. Model weights live on a 4 TB HDD — an SSD/NVMe drive is optional and only shortens model load time.
> The setup degrades gracefully: smaller GPUs use fewer offloaded layers (the launcher asks for a VRAM budget).

---

## 1. What is layered on top of the vanilla model

| Layer | What it adds | Where |
|---|---|---|
| **Model & quantization** | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS (2 shards, ~30 GB), full GPU offload `-ngl 99`, 256k context (`-c 262144`, hybrid linear attention) | `scripts/download_models.sh`, `scripts/start_server.sh` |
| **Inference engine** | llama.cpp built from source with `GGML_CUDA_FA_ALL_QUANTS=ON` (FlashAttention for all KV quants), q8_0 KV cache baseline (`-ctk/-ctv q8_0`), `--cache-prompt` prefix caching, `-np 1` | `scripts/install_llama_cpp.sh` |
| **Engine patch** | MTP draft-context cap + graceful degradation at deep context (fixes failure **F-002**: `failed to process speculative batch` OOM); tunable via `LLAMA_MTP_DRAFT_CTX` without rebuilding | `patches/llama-cpp-mtp-draft-ctx-cap.patch`, `patches/README.md` |
| **Speed modes** | One launcher, three Qwen4 modes: `baseline` (q8_0 KV, stable ~120–134 tok/s), `maxspeed` (embedded MTP n2 + q4_0 KV + `-bs`, +24–61% decode), `ngram` (ngram-mod speculation, VRAM-neutral) | `scripts/start_server.sh`, `scripts/switch_mtp.sh` |
| **Autocomplete sidecar** | Yes, a **separate** model on purpose: Qwen2.5-Coder-1.5B FIM server on `:8081` for instant tab completion — sub-100ms latency without churning the agent's prompt cache. Strictly opt-in (~2–3 GB VRAM; never auto-started by the launcher or the systemd unit) | `scripts/start_autocomplete_server.sh` |
| **Agent framework** | 11 `.clinerules` rule files + workflows (AI-DLC, PR review, CI/CD) + skills (audit, diagnose, tests, design patterns, explain) — ~13k tokens, cache-friendly static prefix; assembled from community repos | `.clinerules/` |
| **Client configs** | systemd unit template + optional backup client configuration; Cline is configured step-by-step in the guides | `configs/` |
| **Measurement harness** | A/B benchmark suite with greedy output-hash guardrails, server-side timings, `--compare`; GPU thermal logger; persistent progress/failure records | `scripts/bench_llm.py`, `scripts/benchmark.sh`, `scripts/gpu_thermal_logger.sh`, `docs/performance/` |
| **Research** | 450-line survey of inference-speedup repos/techniques for this exact model class + GPU, with verdicts and a retry ladder | `RESEARCH_INFERENCE_SPEEDUPS.md`, `docs/RESOURCES.md` |

## 2. Measured results (RTX 3090 Ti 24 GB, llama.cpp b13185+)

- **Decode:** ~120–134 tok/s at short context; **~49–62 tok/s sustained at 63k–153k context** (latency-bound, *not* resource-bound — max 64 °C, clocks held).
- **Prompt caching:** `--cache-prompt` delivered a **~95% cache hit on a 128k-token agent task** — the single biggest agent-loop win (first-turn prefill minutes → sub-second follow-ups).
- **MTP max-speed:** +24–61% decode when the draft KV fits (q4_0); the F-002 guard converts deep-context OOM crashes into graceful baseline-speed degradation.
- Full evidence: [`docs/performance/`](docs/performance/README.md) (BENCHMARKS.md, PROGRESS.md, FAILURES.md, DIAGRAMS.md).

## 3. Requirements

| Component | Minimum | Reference |
|---|---|---|
| GPU | NVIDIA, 16 GB+ VRAM (Ampere sm_86+ recommended) | RTX 3090 Ti 24 GB |
| RAM | 32 GB (64 GB allows hybrid offload of bigger models) | 64 GB |
| Disk | ~75 GB free for weights (any disk — an HDD works; NVMe/SSD only shortens load time) | 4 TB HDD |
| OS / drivers | Linux + NVIDIA driver (CUDA 11.8+ toolkit for building) | Ubuntu, CUDA 11.8 |
| Software | `git`, `cmake`, `g++`, `python3`, `pipx`, Hugging Face CLI (`hf`) | see §5 Quick start |

## 4. Quick start

> **New to local LLMs?** Start with **[GETTING_STARTED.md](GETTING_STARTED.md)** —
> a manual, no-assistance walkthrough from a bare Linux machine to a working
> model chatting in Cline.

Full details — including every env knob, client configuration, and troubleshooting —
in **[FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md)**.

```bash
# 1. Get this repository
git clone <your-fork-url> local-llm && cd local-llm

# 2. Point the scripts at your machine's paths (models, llama.cpp, logs)
cp config.env.example config.env
$EDITOR config.env

# 3. Build llama.cpp with CUDA (auto-applies the MTP draft-ctx patch)
./scripts/install_llama_cpp.sh

# 4. Download model weights (~30 GB for the Qwen4 flagship)
./scripts/download_models.sh        # interactive menu; pick Qwen4 UD-IQ4_XS

# 5. Serve (OpenAI-compatible API on :8080)
./scripts/start_server.sh           # interactive: model + VRAM + speed mode
#   or non-interactive:
LLM_MODEL=3 LLM_KV=baseline ./scripts/start_server.sh

# 6. Verify
./scripts/test_server.sh
```

Then connect your editor (Cline: API provider *OpenAI Compatible*, base URL
`http://127.0.0.1:8080/v1`, model `coder-primary`) — step-by-step in
[GETTING_STARTED.md](GETTING_STARTED.md) Steps 6–8 or
[FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) §7.

## 5. Repository layout

```
local-llm/
├── README.md                     ← you are here
├── GETTING_STARTED.md            ← manual zero-to-Cline setup (no assistant needed)
├── FULL_SETUP_GUIDE.md          ← canonical end-to-step-by-step setup
├── DAILY_WORKFLOW.md            ← day-2 operations (start/stop/service modes)
├── MODEL_SELECTION_MATRIX.md    ← model roster & editor setup matrix
├── RESEARCH_INFERENCE_SPEEDUPS.md ← optimization research + verdicts
├── config.env.example           ← copy to config.env (gitignored) for your paths
├── .clinerules/                 ← agent rules, workflows & skills (the deliverable)
├── configs/                     ← systemd unit template + backup client config
├── assets/                      ← README hero figure (SVG)
├── scripts/                     ← build, download, launch, benchmark, service tooling
│   └── env.sh                   ← shared portable-path resolver used by all scripts
├── patches/                     ← local patches to external projects (llama.cpp MTP cap)
├── benchmarks/results/          ← machine-readable JSON from every benchmark run
├── docs/
│   ├── performance/             ← live status, benchmarks, failures (F-001/F-002), diagrams
│   ├── RESOURCES.md             ← curated catalog of every external resource used
│   └── recommended-repos.csv    ← broader machine-readable repo catalog
└── repos/                       ← OPTIONAL external clones (gitignored; see below)
```

### What lives *outside* this repository (and how to recreate it)

Nothing in this repo is committed that belongs to someone else:

- **Model weights** (~70 GB) live in `$LOCAL_LLM_MODEL_DIR` (default
  `~/hdd/local-llm/downloads`) — recreated by `scripts/download_models.sh`.
- **The llama.cpp build** lives in `$LOCAL_LLM_LLAMA_CPP_DIR` (default
  `~/local-llm-bin/llama.cpp`) — recreated by `scripts/install_llama_cpp.sh`,
  which also applies our `patches/` modifications.
- **`repos/`** holds optional reference clones of *external* projects
  (QwenLM/Qwen4, cline/clinerules, FlorianBruniaux/claude-code-ultimate-guide,
  sudoingX/qwen4-35b-mtp). They are separate GitHub repositories and are
  gitignored; run `scripts/clone_reference_repos.sh` if you want them locally.
  Everything we actually *need* from them (`.clinerules/`, the llama.cpp patch,
  the resource catalog) is already committed here.

All machine-specific paths are resolved through `scripts/env.sh`:
environment variable → `config.env` → default. See `config.env.example`.

## 6. Documentation map

| Document | Purpose |
|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | **First time with local LLMs? Start here.** Manual setup: drivers → build → model → server → Cline |
| [FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) | Complete end-to-end reference: every phase, env knob, and troubleshooting path |
| [DAILY_WORKFLOW.md](DAILY_WORKFLOW.md) | Day-2 operations: manual launch vs systemd service, stopping/freeing VRAM |
| [MODEL_SELECTION_MATRIX.md](MODEL_SELECTION_MATRIX.md) | Which model to run when (roster + quant + speeds for 24 GB) |
| [RESEARCH_INFERENCE_SPEEDUPS.md](RESEARCH_INFERENCE_SPEEDUPS.md) | Research foundation: every technique evaluated, verdicts, retry ladder |
| [docs/performance/README.md](docs/performance/README.md) | Live performance status, benchmark tables, numbered failure records |
| [docs/RESOURCES.md](docs/RESOURCES.md) | Curated catalog of external repos, models, and tools referenced |
| [patches/README.md](patches/README.md) | What the llama.cpp MTP patch does, how to apply/remove/tune it |

## 7. License & attribution

Scripts, docs, configs, and the llama.cpp patch in this repository are yours to
reuse. External projects keep their own licenses: llama.cpp (MIT), Qwen4 weights
(per Qwen license), unsloth GGUF quants (per repo), `.clinerules` content
derived from community repos (attribution in [docs/RESOURCES.md](docs/RESOURCES.md)).