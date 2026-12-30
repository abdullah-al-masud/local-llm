# Local Agentic LLM Code Studio

![Local Agentic LLM Code Studio — animated system flow: the YAML config registry and model discovery feed the launcher, which serves an OpenAI-compatible llama.cpp server on :8080 with full GPU offload (hybrid RAM overflow) to agentic clients, with speed benchmarks, quality evals, and a results dashboard wired in](docs/details/assets/system-flow.gif)

A reusable system architecture for running open-weight LLMs locally as a
practical coding-assistant service: model download, inference server, agentic
workflows, speed optimizations, benchmarking, and service automation.

---

## 1. Introduction

**What this repo is:** a reusable system architecture for local LLM services.
Agentic coding support needs five things working together — an LLM model, a
coding editor, an LM server, an agentic workflow for the model, and seamless
integration between all of them. This repo provides each piece and the wiring
between them:

- **LLM download support** — scripted, interactive downloads of open-weight
  GGUF models from Hugging Face, plus model discovery and a multi-model roster
  with quantization guidance.
- **LM server support** — llama.cpp's `llama-server` exposing an
  OpenAI-compatible API on `:8080`, with launch modes tuned for agent loops
  (prompt prefix caching, KV-quantization presets, optional speculative
  decoding) and full GPU offload.
- **Strong agentic workflow** — a curated `.clinerules/` framework (rules,
  workflows, skills) collected and adapted from multiple open sources,
  consumed by Cline in VS Code through the OpenAI-compatible provider.
- **Token-speed optimization** — techniques gathered from public research and
  repos (MTP speculative decoding, prefix caching, KV quantization) plus a
  small llama.cpp patch for deep-context stability, each with measured
  verdicts.
- **Benchmarking pipeline** — a reproducible A/B harness with greedy
  double-pass SHA-256 output-hash guardrails, dataset quality benchmarks
  (lm-evaluation-harness + LiveCodeBench + Streamlit dashboard), GPU
  power/temperature logging, and README auto-sync of results.
- **LLM service automation** — one launcher serving multiple models from a
  YAML model registry, a registry-aware systemd service template, and
  portable machine-specific path resolution (env → `config.env` →
  `configs/settings.yaml` → defaults) so the stack runs unattended.

**What it demonstrates:** local open-weight models can deliver a genuinely
usable LLM service experience — responsive generation, long-context agent
loops, and reproducible quality. Every speed claim here is measured with the
harness above, every failure is logged with raw evidence, and every external
resource used is catalogued.

> **Scope note — hardware & OS:** this setup was developed and tested on a
> single Linux testbed: NVIDIA RTX 3090 Ti 24 GB · Intel i7-12700K · 64 GB
> RAM · Ubuntu/Debian. It is **not tied to that hardware** — the scripts take
> a VRAM budget and discover models from your directory, so the repo works on
> other setups with eligible models for that hardware. It has **not** been
> tested on other systems (macOS, Windows, other GPUs); treat those as
> unverified. Model weights live on a 4 TB HDD — an SSD/NVMe drive is optional
> and only shortens model load time.

---

## 2. Features

The features map onto the layers of the architecture — model → server → agent
workflow → optimization → measurement → automation:

| Layer | Feature | What it gives you | Where |
|---|---|---|---|
| **System architecture** | **End-to-end integration** | Model, editor, LM server, and agent workflow wired into one stack; the OpenAI-compatible API boundary keeps editor and engine swappable | whole repo, `scripts/env.sh` |
| **Model management** | **LLM download support** | Interactive Hugging Face download menu, model discovery, multi-model roster with quant guidance — pick models that fit your hardware's VRAM | `scripts/download_models.sh`, `scripts/list_models.sh`, `MODEL_SELECTION_MATRIX.md` |
| **LM server** | **llama.cpp `llama-server`** | OpenAI-compatible API on `:8080`, automatic GPU offload with RAM fallback, large context windows (up to 256k on flagship MoE models) | `scripts/start_server.sh`, `scripts/install_llama_cpp.sh` |
| **LM server** | **Three speed modes** | One launcher, three modes: `baseline` (q8_0 KV, stable), `maxspeed` (embedded MTP n2 + q4_0 KV + `-bs`), `ngram` (VRAM-neutral speculation) | `scripts/start_server.sh`, `scripts/switch_mtp.sh` |
| **LM server** | **Vision (multimodal)** | Qwen4-35B-A3B is natively image-text-to-text — attach the 858 MB `mmproj-F16.gguf` projector (`LLM_VISION=1`) and the OpenAI-compatible endpoint accepts image inputs | `scripts/start_server.sh`, `scripts/download_models.sh` |
| **LM server** | **Prompt caching** | `--cache-prompt` prefix caching — ~95% cache hit on a 128k-token agent task; first-turn prefill minutes → sub-second follow-ups (the single biggest agent-loop win) | `scripts/start_server.sh` |
| **Agent workflow** | **Agentic framework** | 5 slim `.clinerules` rule files (~1k tokens, injected every prompt) + on-demand workflows (AI-DLC, PR review, CI/CD, review protocols, memory bank) + skills (audit, diagnose, tests, design patterns, explain) — slimmed 2026-12-16 for faster agent loops; cache-friendly static prefix | `.clinerules/` |
| **Speed optimization** | **Research-driven tuning** | 450-line survey of inference-speedup repos/techniques with verdicts and a retry ladder — every technique kept or dropped on measured evidence | `RESEARCH_INFERENCE_SPEEDUPS.md` |
| **Speed optimization** | **Engine patch** | MTP draft-context cap + graceful degradation at deep context (fixes failure **F-002**: `failed to process speculative batch` OOM); tunable via `LLAMA_MTP_DRAFT_CTX` without rebuilding | `patches/llama-cpp-mtp-draft-ctx-cap.patch`, `patches/README.md` |
| **Benchmarking** | **Reproducible benchmarks** | A/B harness with greedy output-hash guardrails, server-side timings, `--compare`/`--report`, cache-protection guards, GPU thermal/power logging, README auto-sync | `scripts/eval/speed/bench_llm.py`, `scripts/eval/speed/benchmark.sh`, `scripts/eval/speed/benchmark_all.sh`, `scripts/eval/speed/update_readme_benchmarks.py`, `scripts/power_logger.py` |
| **Benchmarking** | **Quality evaluation** | Dataset benchmarks against the live server: lm-evaluation-harness tiers (smoke/core/frontier/full — gsm8k, humaneval(+), mbpp, mmlu_pro, aime25, ifeval) + LiveCodeBench via its own harness + a Streamlit dashboard to queue/track runs — quality gate alongside speed | `scripts/eval/quality/eval_quality.sh`, `scripts/eval/quality/eval_livecodebench.sh`, `scripts/eval/eval_dashboard.sh`, `docs/EVALUATION.md` |
| **Benchmarking** | **Failure memory** | Numbered failure reports with raw log evidence, root cause, and status — never silently fixed | `docs/performance/FAILURES.md` |
| **Service automation** | **Multi-model service** | One launcher serving any discovered model from the YAML registry; the systemd unit is rendered registry-aware (per-model VRAM/ctx/speed) — the stack runs unattended | `scripts/service_manager.sh`, `configs/`, `DAILY_WORKFLOW.md` |
| **Portability** | **Portable paths & config** | Machine paths resolve env var → `config.env` → `configs/settings.yaml` (`paths:`) → built-in default; per-model behavior (ctx, speed default, VRAM target, on-disk `dir:`) lives in the `configs/models.yaml` registry — adapt the stack to your machine without editing scripts | `scripts/env.sh`, `configs/settings.yaml`, `configs/models.yaml`, `scripts/yconf.py` |

---

## 3. Installation

### Requirements

| Component | Minimum | Reference |
|---|---|---|
| GPU | NVIDIA, 16 GB+ VRAM (Ampere sm_86+ recommended) for the flagship; the starter model runs on any GPU — or CPU-only (see Quick start) | RTX 3090 Ti 24 GB |
| RAM | 32 GB (64 GB allows hybrid offload of bigger models) | 64 GB |
| Disk | ~75 GB free for weights (any disk — an HDD works; NVMe/SSD only shortens load time) | 4 TB HDD |
| OS / drivers | Linux + NVIDIA driver (CUDA 11.8+ toolkit for building) | Ubuntu, CUDA 11.8 |
| Software | `git`, `cmake`, `g++`, `python3`, `pipx`, Hugging Face CLI (`hf`) | see Quick start |

### Quick start

> **New to local LLMs?** Start with **[GETTING_STARTED.md](GETTING_STARTED.md)** —
> a manual, no-assistance walkthrough from a bare Linux machine to a working
> model chatting in Cline.

**Phase 1 — start small and safe.** Prove the whole pipeline (build →
download → serve → verify → Cline) with the smallest model first: a ~1.8 GB
download and minutes of setup, on any NVIDIA GPU *or CPU-only*.

```bash
# 1. Get this repository
git clone <your-fork-url> local-llm && cd local-llm

# 2. (Optional) point the scripts at your machine's paths. The checked-in
#    defaults work as-is; to change them edit the `paths:` section of
#    configs/settings.yaml (model_dir, llama_cpp_dir, log_dir, bin_dir).
#    config.env is an OPTIONAL per-machine override layered on top.

# 3. Build llama.cpp with CUDA (auto-applies the MTP draft-ctx patch)
./scripts/install_llama_cpp.sh

# 4. Download the STARTER model (~1.8 GB — Qwen2.5-Coder-1.5B Q8_0)
./scripts/download_models.sh qwen25-coder-1.5b-q8_0

# 5. Serve (OpenAI-compatible API on :8080). At the VRAM prompt enter your
#    GPU size in GB — or 0 for CPU-only mode (no GPU required).
./scripts/start_server.sh

# 6. Verify: /models listing, a test completion, VRAM snapshot
./scripts/test_server.sh
```

Then connect Cline (next section) and have a first conversation. The full
manual walkthrough — screenshots, CPU-only build, troubleshooting — is
[GETTING_STARTED.md](GETTING_STARTED.md).

**Phase 2 — go bigger once the pipeline is proven.** Pick by your hardware:

| Your machine | Model (download-recipe id) | Size | Notes |
|---|---|---|---|
| No GPU (CPU-only) | `qwen25-coder-1.5b-q8_0` | ~1.8 GB | Enter `0` at the VRAM prompt; ~8 GB RAM minimum; build llama.cpp with `-DGGML_CUDA=OFF` (Getting Started appendix) |
| Any small GPU (≤8 GB) | `qwen25-coder-1.5b-q8_0` | ~1.8 GB | Fully in VRAM; measured ~310 tok/s |
| 16–20 GB VRAM | `qwen25-coder-32b-q4km` | ~19.8 GB | Dense daily-driver agent; hybrid RAM offload |
| 24 GB VRAM | `qwen4-35b-a3b-iq4xs` | ~29.8 GB | **Flagship:** MTP `maxspeed` mode, 256k ctx, vision via `mmproj-F16.gguf` |
| 24 GB VRAM (alternative) | `muse-glimmer-30b-q4kxl` | ~15.7 GB | DFlash draft speculation + its own vision projector |

```bash
# Example: add the flagship after the starter model works
./scripts/download_models.sh qwen4-35b-a3b-iq4xs    # interactive menu works too
LLM_MODEL=qwen4 ./scripts/start_server.sh          # registry defaults apply
                                                   # (256k ctx, maxspeed, 24 GB)
#   ...or with vision (image inputs; needs mmproj-F16.gguf, see download menu):
LLM_MODEL=qwen4 LLM_VISION=1 ./scripts/start_server.sh
```

The launcher is **registry-aware**: `configs/models.yaml` supplies per-model
defaults (context, speed mode, VRAM target, aliases, on-disk `dir:`), and
`configs/settings.yaml` supplies machine policy (paths, speed-profile
definitions, VRAM mechanics). Any GGUF you drop into the model dir is
discovered and served even without a registry entry.

### Connect your editor

In VS Code, install **Cline** and configure the API provider:

- **Provider:** OpenAI Compatible
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model:** `coder-primary` (or any alias your server exposes)

Step-by-step screenshots and troubleshooting: [GETTING_STARTED.md](GETTING_STARTED.md)
Steps 6–8, or [FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) §7. Optional extras:
systemd service (`configs/`, `scripts/service_manager.sh`) and the daily-ops
runbook ([DAILY_WORKFLOW.md](DAILY_WORKFLOW.md)).

### Use this stack in a new project

The LLM service itself is **machine-global, not per-project**: model weights
(`$LOCAL_LLM_MODEL_DIR`), the llama.cpp build (`$LOCAL_LLM_LLAMA_CPP_DIR`), and
the `llama-server` process all live *outside* this repo and serve every project
on the machine via `http://127.0.0.1:8080/v1`. Cline's MCP server config
(`~/.cline/data/settings/cline_mcp_settings.json`) is likewise global.

**New project on the same machine** — copy just one thing:

```bash
cp -r /path/to/local-llm/.clinerules /path/to/new-project/
```

That's it. Then point Cline in the new project's workspace at the same
provider (OpenAI Compatible → `http://127.0.0.1:8080/v1`).

- **Do NOT copy** `config.env` / `config.env.example`, `scripts/`, model
  weights, or anything else. `config.env` is **optional everywhere**: every
  script resolves paths via env var → `config.env` (if present) → built-in
  default, and the defaults match a standard install — so a project without it
  works fine.
- To control the server from the new project, call this repo's scripts
  directly (`~/path/to/local-llm/scripts/service_manager.sh`) rather than
  copying them — the scripts resolve their own repo root from their location.
- To manage the server as a systemd service instead, see
  [DAILY_WORKFLOW.md](DAILY_WORKFLOW.md).

**New machine** — follow the Quick start above (clone this repo, create
`config.env` if your paths differ from the defaults, build, download, serve),
then copy `.clinerules/` into each project as above.

---

## 4. Benchmarks

### Reference testbed

> All results below come from this single Linux system. The repo's scripts and
> architecture are hardware-agnostic, but the numbers here say nothing about
> other GPUs, OSes, or machines — the setup has not been tested elsewhere.

| Component | Detail |
|---|---|
| **GPU** | NVIDIA RTX 3090 Ti — 24 GB VRAM (24,564 MiB usable) |
| **CPU** | Intel Core i7-12700K |
| **RAM** | 64 GB |
| **Storage** | Model weights on 4 TB HDD (SSD/NVMe optional — load-time only) |
| **OS** | Ubuntu / Debian Linux |
| **CUDA** | Toolkit 11.8 |
| **Engine** | llama.cpp **b13185** (`llama-server`), built with `GGML_CUDA_FA_ALL_QUANTS=ON`, locally patched (MTP draft-ctx cap) |
| **Flagship model** | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS (2 shards, ~30 GB), `-ngl 99`, 256k context — natively multimodal (image input via `mmproj-F16.gguf`) |
| **Harness** | `scripts/eval/speed/bench_llm.py` — greedy, fixed token caps, server-side `timings`, SHA-256 output-hash double-pass |

### Headline results

- **Decode:** ~120–134 tok/s at short context; **~49–62 tok/s sustained at
  63k–153k context** (latency-bound, *not* resource-bound — max 64 °C, clocks held).
- **Prompt caching:** `--cache-prompt` delivered a **~95% cache hit on a
  128k-token agent task** — the single biggest agent-loop win.
- **MTP max-speed:** **+24–61% decode** when the draft KV fits (q4_0; 217 tok/s
  peak at 89% draft acceptance); the F-002 guard converts deep-context OOM
  crashes into graceful baseline-speed degradation.
- Full evidence: [`docs/performance/`](docs/performance/README.md)
  (BENCHMARKS.md, PROGRESS.md, FAILURES.md, DIAGRAMS.md).

### Run table

<!-- benchmark-table:start -->

### Benchmark runs (auto-generated)

| Run | Model | Date | Context (tokens) | Short Q&A - decode (tok/s) | Short Q&A - first token (s) | Code gen - decode (tok/s) | Code gen - first token (s) | Long prompt (~2-3k tok) - cold prefill (tok/s) | Peak VRAM (GiB) | Hash-stable |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b-ud-iq3_s-mtp | qwen4-35b-a3b | 2026-12-15 21:55 | 16384 | 171.8 | 0.18 | 218.2 | 0.12 | 1887.6 | 17.8 | yes |
| qwen4-35b-a3b-ud-iq4_xs-mtp | qwen4-35b-a3b | 2026-12-15 21:51 | 16384 | 161.6 | 0.17 | 216.9 | 0.11 | 1925.4 | 19.9 | yes |
| qwen4-35b-a3b-ud-iq3_s-baseline | qwen4-35b-a3b | 2026-12-15 21:54 | 16384 | 130.0 | 2.08 | 135.4 | 2.45 | 117.6 | 17.4 | yes |
| qwen4-35b-a3b-ud-iq4_xs-baseline | qwen4-35b-a3b | 2026-12-15 21:51 | 16384 | 129.6 | 1.94 | 134.1 | 2.33 | 126.8 | 19.4 | yes |
| qwen2.5-coder-32b-instruct-baseline | qwen2.5-coder-32b-instruct | 2026-12-15 21:45 | 16384 | 40.9 | 0.07 | 41.0 | 0.07 | 1456.7 | 21.2 | yes |
| deepseek-r1-distill-qwen-32b-baseline | deepseek-r1-distill-qwen-32b | 2026-12-15 21:43 | 16384 | 40.1 | 0.10 | 40.1 | 0.14 | 1144.9 | 21.2 | no |
| qwen3.8-27b-ud-q4_k_m-baseline | qwen3.8-27b-ud-q4_k_m | 2026-12-15 21:48 | 16384 | 50.1 | 0.26 | 50.0 | 0.16 | 1283.5 | 16.0 | yes |
| qwen2.5-coder-1.5b-instruct-q8_0-baseline | qwen2.5-coder-1.5b-instruct-q8_0 | 2026-12-15 21:43 | 16384 | 312.9 | 0.01 | 319.8 | 0.01 | 12219.5 | 2.6 | no |

> Generated from `benchmarks/results/benchmark_summary_presentation.csv` by `scripts/eval/speed/update_readme_benchmarks.py` — do not edit between the markers; refresh with `python3 scripts/eval/speed/bench_summary.py --presentation && python3 scripts/eval/speed/update_readme_benchmarks.py`.

<!-- benchmark-table:end -->

> **Running & comparing runs:** `./scripts/eval/speed/benchmark.sh <tag> [--long]` wraps the
> harness with a health check and a **cache-protection guard** (benchmark traffic
> evicts the live server's warm `--cache-prompt` slot — acknowledge with
> `BENCH_ACK_CACHE_EVICTION=1` for non-interactive runs). Pivot or diff saved runs
> without touching the server: `./scripts/eval/speed/benchmark.sh report` /
> `compare A.json B.json`. Dataset-based quality gates (lm-eval, LiveCodeBench,
> dashboard): [docs/EVALUATION.md](docs/EVALUATION.md).

<!-- quality-table:start -->

### Quality evaluation results (auto-generated)

Scores are the primary metric per benchmark in % (higher is better); the latest saved run per model+benchmark wins.

| Model | humaneval | humaneval_plus | mbpp | gsm8k | aime25 | mmlu_pro | ifeval | codegeneration | Latest run |
|---|---|---|---|---|---|---|---|---|---|
| coder-primary | 84.1 | 78.0 | 58.2 | 100.0 | 0.0 | 67.7 | 40.3 | 52.1 | 2026-12-23 |

> Generated from `benchmarks/results/` by `scripts/eval/quality/update_readme_quality.py` — do not edit between the markers; refresh after any eval run (the eval dashboard's Results tab has a sync button).

<!-- quality-table:end -->

---

## 5. Resource links

Everything this repository builds on — models, engine, agent-rule sources, and
research references. The full curated catalog (with usage notes) lives in
[`docs/RESOURCES.md`](docs/RESOURCES.md); a 100-repo machine-readable catalog
is in [`docs/recommended-repos.csv`](docs/recommended-repos.csv). Optional
clones of external repos are recreated with `scripts/clone_reference_repos.sh`.

### Models (Hugging Face)

| Resource | Link | Used for |
|---|---|---|
| `unsloth/Qwen4-35B-A3B-GGUF` | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF | **Primary model** — UD-IQ4_XS flagship, UD-IQ3_S fallback; also ships `mmproj-F16.gguf` (vision projector) |
| `Qwen/Qwen2.5-Coder-32B-Instruct-GGUF` | https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct-GGUF | Dense agent model (Q4_K_M) |
| `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` | https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF | Small/fast model (Q8_0, FIM) |
| `unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF` | https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF | Deep-reasoning model (Q4_K_M) |

### Inference engine & tooling

| Resource | Link | Used for |
|---|---|---|
| `ggml-org/llama.cpp` | https://github.com/ggml-org/llama.cpp | Inference engine (`llama-server`); **locally patched** — see `patches/README.md` |
| Hugging Face Hub CLI (`hf`) | https://github.com/huggingface/huggingface_hub | Model downloads (`hf download`) |
| `unslothai/unsloth` | https://github.com/unslothai/unsloth | Dynamic quantization tooling (UD-IQ4_XS quants) |
| `cline/cline` | https://github.com/cline/cline | Primary VS Code agent (OpenAI-compatible provider) |

### Agent rules & workflows (sources for `.clinerules/`)

| Resource | Link | Used for |
|---|---|---|
| `cline/clinerules` | https://github.com/cline/clinerules | Community Cline rules & workflows |
| `FlorianBruniaux/claude-code-ultimate-guide` | https://github.com/FlorianBruniaux/claude-code-ultimate-guide | Agentic workflow patterns, skills structure |

### Qwen4 / MTP speculative-decoding research

| Resource | Link | Relevance |
|---|---|---|
| `sudoingX/qwen4-35b-mtp` | https://github.com/sudoingX/qwen4-35b-mtp | **Closest match to our hardware+model**; source of `probe.py` acceptance harness & MTP sweeps |
| `UnsignedChad/qwen4-freetoken-mtp` | https://github.com/UnsignedChad/qwen4-freetoken-mtp | Reference repo for Qwen4 MTP techniques |
| `thc1006/qwen3.6-speculative-decoding-rtx3090` | https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090 | Cautionary 3000+ arm benchmark — shaped our guardrail methodology |
| `Redstone-UI/qwen4-mtp-research` | https://github.com/Redstone-UI/qwen4-mtp-research | Fresh Qwen4 MTP research |
| `0xSero/turboquant` | https://github.com/0xSero/turboquant | KV-cache compression (ICLR 2026) |
| `QwenLM/Qwen4` | https://github.com/QwenLM/Qwen4 | Official model & deployment guidance |

---

## 6. Documentation

| Document | Purpose |
|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | **First time with local LLMs? Start here.** Manual setup: drivers → build → model → server → Cline |
| [FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) | Complete end-to-end reference: every phase, env knob, and troubleshooting path |
| [DAILY_WORKFLOW.md](DAILY_WORKFLOW.md) | Day-2 operations: manual launch vs systemd service, stopping/freeing VRAM |
| [MODEL_SELECTION_MATRIX.md](MODEL_SELECTION_MATRIX.md) | Which model to run when (roster + quant + speeds for 24 GB) |
| [RESEARCH_INFERENCE_SPEEDUPS.md](RESEARCH_INFERENCE_SPEEDUPS.md) | Research foundation: every technique evaluated, verdicts, retry ladder |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Quality-eval guide: benchmark selection (lm-eval tiers, LiveCodeBench), raw-harness usage, gotchas, dashboard |
| [docs/SPEED_MODES_AND_AUTOMATION.md](docs/SPEED_MODES_AND_AUTOMATION.md) | Speed-mode system (baseline/maxspeed/ngram), capability-gated modes, registry, automation roadmap |
| [docs/details/](docs/details/README.md) | Building-block deep dives 01–13 (GGUF, quantization, KV cache, MTP, benchmarks, YAML config) + the animated system diagram |
| [docs/performance/README.md](docs/performance/README.md) | Live performance status, benchmark tables, numbered failure records |
| [docs/RESOURCES.md](docs/RESOURCES.md) | Curated catalog of external repos, models, and tools referenced |
| [patches/README.md](patches/README.md) | What the llama.cpp MTP patch does, how to apply/remove/tune it |

### Repository layout

```
local-llm/
├── README.md                     ← you are here
├── GETTING_STARTED.md            ← manual zero-to-Cline setup (no assistant needed)
├── FULL_SETUP_GUIDE.md           ← canonical end-to-step-by-step setup
├── DAILY_WORKFLOW.md             ← day-2 operations (start/stop/service modes)
├── MODEL_SELECTION_MATRIX.md     ← model roster & editor setup matrix
├── RESEARCH_INFERENCE_SPEEDUPS.md ← optimization research + verdicts
├── config.env.example            ← OPTIONAL: copy to config.env (gitignored) only to override default paths
├── .clinerules/                  ← agent rules, workflows & skills (the deliverable)
├── configs/                      ← settings.yaml (machine policy + paths) + models.yaml (model registry) + systemd unit template
├── assets/                       ← README hero figure (SVG)
├── scripts/                      ← build, download, launch, service tooling
│   ├── env.sh                    ← shared portable-path resolver used by all scripts
│   └── eval/                     ← eval dashboard + quality/ (lm-eval, LiveCodeBench) + speed/ (benchmark suite) tooling
├── patches/                      ← local patches to external projects (llama.cpp MTP cap)
├── benchmarks/results/           ← machine-readable JSON from every benchmark run
├── docs/
│   ├── details/                  ← building-block deep dives 01–13 + animated system flow
│   ├── performance/              ← live status, benchmarks, failures (F-001/F-002), diagrams
│   ├── EVALUATION.md             ← quality-eval guide: lm-eval tiers, LiveCodeBench, dashboard
│   ├── SPEED_MODES_AND_AUTOMATION.md ← speed-mode system + automation roadmap
│   ├── RESOURCES.md              ← curated catalog of every external resource used
│   └── recommended-repos.csv     ← broader machine-readable repo catalog
└── repos/                        ← OPTIONAL external clones (gitignored; see below)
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
environment variable → `config.env` → `configs/settings.yaml` (`paths:`) →
built-in default. Machine paths normally live in `configs/settings.yaml`;
`config.env` is an optional per-machine override (see `config.env.example`).
Per-model behavior (context, speed default, VRAM target, on-disk `dir:`)
lives in the `configs/models.yaml` registry — see
[docs/details/13-yaml-configuration.md](docs/details/13-yaml-configuration.md).