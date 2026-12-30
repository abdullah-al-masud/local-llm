# Full Setup Guide — Local Agentic Code Studio (end to end)

> **Reference system:** NVIDIA RTX 3090 Ti (24 GB VRAM) · Intel i7-12700K · 64 GB RAM · Ubuntu/Debian Linux
> **Core stack:** patched `llama.cpp` (`llama-server`) + **Qwen4-35B-A3B MoE** (unsloth UD-IQ4_XS GGUF) + **Cline** (primary agent) + curated `.clinerules/`
>
> **New to local LLMs?** Follow [GETTING_STARTED.md](GETTING_STARTED.md) first —
> a manual, no-assistance walkthrough. This guide is the full reference.
>
> Machine-specific paths are configured in `configs/settings.yaml` (`paths:`)
> with optional per-machine overrides via `config.env` (see Phase 1).
> Defaults shown match the reference machine.

## Table of contents
1. [Overview & architectural decisions](#1-overview--architectural-decisions)
2. [Phase 0: Host system preparation](#2-phase-0-host-system-preparation)
3. [Phase 1: Clone this repo & configure paths](#3-phase-1-clone-this-repo--configure-paths)
4. [Phase 2: Build llama.cpp (+ MTP patch)](#4-phase-2-build-llamacpp--mtp-patch)
5. [Phase 3: Download model weights](#5-phase-3-download-model-weights)
6. [Phase 4: Launch & operate the inference server](#6-phase-4-launch--operate-the-inference-server)
7. [Phase 5: Editor & agent client setup](#7-phase-5-editor--agent-client-setup)
8. [Phase 6: Install the .clinerules framework](#8-phase-6-install-the-clinerules-framework)
9. [Phase 7: systemd background service (optional)](#9-phase-7-systemd-background-service-optional)
10. [Phase 8: Benchmarking & performance tracking](#10-phase-8-benchmarking--performance-tracking)
11. [Phase 9: Troubleshooting](#11-phase-9-troubleshooting)

---

## 1. Overview & architectural decisions

### Why Qwen4-35B-A3B?
- **35B total / ~3B active parameters per token** (Mixture-of-Experts) — flagship-level coding quality at dense-model speed.
- **Hybrid linear attention:** 30 of 40 layers are recurrent linear-attention layers with O(1) memory; only 10 are full GQA self-attention. With q8_0 KV cache, a **64k-token context consumes only ~640 MB of VRAM**, making a 256k context window practical on 24 GB.
- **Quantization:** `UD-IQ4_XS` (Unsloth dynamic 4-bit importance-matrix, 2 shards, ~30 GB on disk) fits fully on the GPU with `-ngl 99`.
- **Natively multimodal:** the model is image-text-to-text (HF `pipeline_tag`), so with the companion `mmproj-F16.gguf` projector (~858 MB, `--mmproj`) the server accepts image inputs — no separate vision model needed. Text-only remains the default; opt in with `LLM_VISION=1`.

### Why llama.cpp (not vLLM/Ollama)?
`llama-server` gives the finest VRAM control, native KV-cache quantization (`-ctk/-ctv`), and — critically for agent loops — **prefix prompt caching** (`--cache-prompt`). In an agent loop every turn resends the system prompt, rules, and repo map; with prompt caching the KV of that static prefix is reused, so time-to-first-token drops from minutes to sub-second on follow-up turns (measured ~95% cache hit on a 128k-token task).

### The three Qwen4 speed modes
| Mode | Flags | Character |
|---|---|---|
| `baseline` | `-ctk q8_0 -ctv q8_0`, no speculation | Stable; ~120–134 tok/s short-ctx; pick for ultra-deep sessions |
| `maxspeed` | embedded MTP (`--spec-type draft-mtp`, n-max 2) + q4_0 KV + `-bs` | **Launcher default.** Fastest (+24–61% decode); requires the draft-ctx patch for deep contexts (F-002) |
| `ngram` | `--spec-type ngram-mod`, q8_0 KV | VRAM-neutral; tested neutral/negative at long context |

**Default behavior:** `scripts/start_server.sh` applies the per-model
registry entry (`configs/models.yaml`): Qwen4 defaults to `maxspeed` — MTP
draft weights are verified by a capability probe (`gguf_info.py --caps`
tensor scan), not by a name heuristic — other registered models default to
`baseline`, and `ngram` is available for any model. F-002 caveat: the MTP
draft context can exhaust VRAM at ~130k-token depth; the Phase 2 patch turns
that crash into graceful degradation to baseline speed. For guaranteed
deep-session behavior use `LLM_KV=baseline` or llama.cpp b13200+.

Measured decode curve and all evidence: [`docs/performance/`](docs/performance/README.md).

---

## 2. Phase 0: Host system preparation

### 2.1 Verify GPU & driver
```bash
nvidia-smi        # driver + GPU visible; note VRAM (24564 MiB on reference)
```

### 2.2 Install build toolchain & CUDA toolkit
```bash
sudo apt update
sudo apt install -y build-essential cmake ccache git curl python3 python3-pip pipx

# CUDA toolkit (11.8+). If not already installed, follow NVIDIA's official
# repo instructions for your distro, e.g.:
#   https://developer.nvidia.com/cuda-downloads
nvcc --version    # confirm; reference machine uses /usr/local/cuda-11.8
```

### 2.3 Install the Hugging Face CLI (for model downloads)
```bash
pipx install "huggingface_hub[cli]"     # provides the `hf` command
# Optional but recommended for gated/large downloads:
pipx inject huggingface_hub hf_transfer
hf auth whoami || hf auth login         # only needed if you hit rate limits
```

### 2.4 (Optional) aider
```bash
pipx install aider-chat
```

---

## 3. Phase 1: Clone this repo & configure paths

```bash
git clone <your-fork-url> ~/workspace/local-llm   # or any location
cd ~/workspace/local-llm
```

Machine paths live in the `paths:` section of `configs/settings.yaml` — the
checked-in defaults suit a standard install, so editing is **optional**:

```bash
$EDITOR configs/settings.yaml    # only if your disk layout differs
```

| `paths:` key | Env var override | Default | Meaning |
|---|---|---|---|
| `model_dir` | `LOCAL_LLM_MODEL_DIR` | `~/hdd/local-llm/downloads` | GGUF weights (any disk — an HDD is fine) |
| `llama_cpp_dir` | `LOCAL_LLM_LLAMA_CPP_DIR` | `~/local-llm-bin/llama.cpp` | llama.cpp checkout that gets built |
| `log_dir` | `LOCAL_LLM_LOG_DIR` | `~` | where `llama-server*.log` files go |
| `bin_dir` | `LOCAL_LLM_BIN_DIR` | `~/.local/bin` | where `llama-server`/`llama-cli` binaries are symlinked (must be on `PATH`) |

All scripts resolve paths through `scripts/env.sh`: **env var → `config.env`
(optional, gitignored) → `configs/settings.yaml` `paths:` → built-in
default**. Per-model behavior (aliases, context default, speed-mode default,
VRAM target, extra search dirs / canonical on-disk `dir:`) lives in the
`configs/models.yaml` registry — see
[docs/details/13-yaml-configuration.md](docs/details/13-yaml-configuration.md).

> Weights can live on a spinning disk: disk speed only affects how long the
> ~30 GB GGUF takes to load into VRAM at start-up — inference speed afterwards
> is identical on any disk. The default `~/hdd/...` path is an HDD by design.
>
> The llama.cpp build lives in your home directory (`~/local-llm-bin/llama.cpp`
> by default) — no root-level `/home/local-llm-bin/` path is needed anywhere.

---

## 4. Phase 2: Build llama.cpp (+ MTP patch)

One command does everything (clone if missing → CUDA build → symlink binaries → apply the MTP draft-ctx patch → rebuild):

```bash
./scripts/install_llama_cpp.sh
# Skip the patch with:  APPLY_MTP_PATCH=0 ./scripts/install_llama_cpp.sh
```

What it does under the hood:
```bash
git clone https://github.com/ggml-org/llama.cpp "$LOCAL_LLM_LLAMA_CPP_DIR"
cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="86" \          # 86 = Ampere sm_86 (RTX 30-series)
    -DGGML_CUDA_FA_ALL_QUANTS=ON               # FlashAttention for every KV quant
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-cli
ln -sf build/bin/llama-server ~/.local/bin/llama-server
git apply ../local-llm/patches/llama-cpp-mtp-draft-ctx-cap.patch   # F-002 guard
```

**About the patch** (`patches/README.md`): upstream gives the MTP speculative
draft the target's full `n_ctx`, so at `-c 262144` the draft KV alone demands
~512 MiB that doesn't fit on 24 GB — the request dies with `failed to process
speculative batch` (failure record **F-002**). The patch caps the draft context
(default 131072 tokens; override **without rebuilding** via `LLAMA_MTP_DRAFT_CTX`)
and degrades gracefully to non-speculative decoding instead of crashing. It is
inert unless `--spec-type draft-mtp` is used.

**Verify:**
```bash
llama-server --version    # e.g. v1.1.1-dev (b13185-62e9a6c56)
```

> **Already have a llama.cpp checkout?** The build script reuses it. To update:
> `git -C "$LOCAL_LLM_LLAMA_CPP_DIR" pull` then re-run the script.

---

## 5. Phase 3: Download model weights

Interactive menu (`./scripts/download_models.sh`) offers:

| # | Model | Size | Role |
|---|---|---|---|
| 1 | All models (full roster bundle) | ~71 GB | Everything below |
| 2 | Qwen2.5-Coder-32B Q4_K_M | ~19.8 GB | Dense daily-driver agent |
| 3 | DeepSeek-R1-Distill-Qwen-32B Q4_K_M | ~19.8 GB | Deep reasoning (`<think>` tokens) |
| 4 | Qwen2.5-Coder-1.5B Q8_0 | ~1.8 GB | Small/fast model for quick tests |
| 5 | **Qwen4-35B-A3B UD-IQ4_XS** | **~29.8 GB** | **Flagship (recommended)** |
| 6 | Qwen4-35B-A3B UD-IQ3_S | ~27.8 GB | Fallback 3-bit |
| 7 | Muse-Glimmer-1.5-30B UD-Q4_K_XL | ~15.7 GB | + DFlash draft (~1.9 GB) + vision projector |

Options 1, 5 and 6 also fetch `mmproj-F16.gguf` (~0.9 GB, repo root) — the
vision projector for Qwen4's multimodal (image) input. It is quant-agnostic:
one copy serves every Qwen4 quant on the machine. Option 7 fetches
Muse-Glimmer's own BF16 projector + DFlash draft model.

> **First time here?** Start with option 4 (Qwen2.5-Coder-1.5B, ~1.8 GB) to
> prove the pipeline end-to-end, then move up the table —
> [GETTING_STARTED.md](GETTING_STARTED.md) walks through it.

Manual equivalent for the flagship:
```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ4_XS/*" \
  --local-dir "$LOCAL_LLM_MODEL_DIR"
# optional: vision projector (image inputs; enable with LLM_VISION=1)
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf \
  --local-dir "$LOCAL_LLM_MODEL_DIR"
```
llama.cpp resolves shard 2 automatically from shard 1 — point the server at
`.../UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`.

---

## 6. Phase 4: Launch & operate the inference server

### 6.1 Start
```bash
./scripts/start_server.sh                                    # interactive menu (auto-discovered models)
LLM_MODEL=qwen4 LLM_KV=baseline ./scripts/start_server.sh   # Qwen4, stable
LLM_MODEL=qwen4 LLM_KV=maxspeed ./scripts/start_server.sh   # Qwen4, fastest (F-002 patched)
LLM_CTX=131072 ./scripts/start_server.sh                    # smaller context window
LLM_MODEL=qwen4 LLM_VISION=1 ./scripts/start_server.sh      # Qwen4 + image inputs
```

Behavior worth knowing:
- **Model discovery:** the menu is built at runtime from `LOCAL_LLM_MODEL_DIR` by reading GGUF headers only (`scripts/gguf_info.py`; see the roster with `./scripts/list_models.sh`). No hardcoded model list — any GGUF you place there is offered, split shards included. `LLM_MODEL` accepts a menu number, a case-insensitive substring of name/alias/path, or a GGUF file path; when a substring matches several quantizations of the same model, the largest file wins. Per-model behavior (aliases, ctx/speed/VRAM defaults, extra search dirs, canonical `dir:`) comes from the `configs/models.yaml` registry when a matching entry exists; roots declared there (or via `dir:`) join the scan.
- **Already-running guard:** refuses to start if a `llama-server` exists (prints its PID).
- **VRAM-free wait:** 23+ GB frees slowly after a stop; the script waits (up to 180 s, `LLM_VRAM_WAIT`) instead of aborting with "failed to fit params".
- **Offload:** the default full-card target uses llama.cpp auto-fit, which may place layers in system RAM. Smaller VRAM targets use an estimated fixed layer count; they are not hard memory limits. Reduce `LLM_CTX` if the chosen context still does not fit.
- **Maxspeed micro-batch:** `maxspeed` passes `--ubatch-size ${LLM_MTP_UBATCH:-512}` (raised from 256 on 2026-12-25 for faster prefill; ubatch affects prompt processing only, not decode). Lower to 256 if startup OOMs on tight VRAM.
- **Vision:** the launcher searches the model's dedicated directory for a projector; the shared `MODEL_DIR` projector is used only for the Qwen4 family. Use `LLM_MMPROJ=/path/to/compatible.gguf` to specify another projector, or `LLM_VISION=0` to disable automatic selection. Colocation alone does not guarantee compatibility. Budget additional VRAM and reduce `LLM_CTX` if needed.
- **Foreground:** `Ctrl+C` stops cleanly; logs at `$LOCAL_LLM_LOG_DIR/llama-server{,-mtp,-ngram}.log` (`tail -f`).
- Stop from anywhere: `pkill -TERM -f llama-server`.

### 6.2 The command it builds (Qwen4 baseline)
```bash
llama-server \
    --model "$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    --alias "qwen4-35b-a3b,qwen4,coder-primary" \
    --host 0.0.0.0 --port 8080 \
    -ngl auto --fit on -c 262144 -np 1 \
    -ctk q8_0 -ctv q8_0 -fa on \
    --cache-prompt --metrics
```
Key flags: `-fa on` (FlashAttention), `-ctk/-ctv q8_0` (halves KV VRAM, negligible quality loss), `--cache-prompt` (prefix reuse — the biggest agent-loop win), `-np 1` (single slot keeps the cache un-contended), `--metrics` (Prometheus endpoint used by the live monitor).

### 6.3 Verify
```bash
./scripts/test_server.sh          # /models, a test completion, VRAM snapshot
curl -s http://127.0.0.1:8080/slots | python3 -m json.tool   # slot state
```

### 6.4 Understanding the first-turn delay
The first message ingests Cline's tool schemas + all `.clinerules` (after the 2026-12-16 slim-down and the 2026-12-25 MCP trim: 5 rule files ≈1k tokens + **4 enabled MCP servers** — serena, desktop-commander, playwright, context7; previously ~47 KB of rules + 113+ MCP servers):
minutes on first prefill, then **sub-second** follow-ups because `--cache-prompt`
keeps the static prefix in VRAM. Keep rules/config static across a session —
editing them mid-session invalidates the cache.

---

## 7. Phase 5: Editor & agent client setup

All clients speak the OpenAI-compatible API at `http://127.0.0.1:8080/v1` with
model id **`coder-primary`** (the alias every launcher registers) and API key
`not-needed`.

### 7.1 Cline (primary agent) — VS Code `saoudrizwan.claude-dev`
1. Cline panel → Gear (⚙️) → **API Provider: OpenAI Compatible**
2. **Base URL:** `http://127.0.0.1:8080/v1` · **API Key:** `not-needed` · **Model ID:** `coder-primary`
3. **Context Window:** match the server's `-c` (e.g. `131072`–`262144`)
4. Enable **Search-and-Replace** diff strategy; check **Supports Prompt Cache: Yes**
5. Auto-approve: at least *read files/directories* to keep the loop moving.

### 7.2 Other OpenAI-compatible clients (optional)
Any client that speaks the OpenAI-compatible API works with the same values:
base URL `http://127.0.0.1:8080/v1`, model `coder-primary`, API key `not-needed`.
For cache-friendly agent loops prefer settings that enable prompt caching and
a diff/search-replace edit format (e.g. aider's `cache-prompts: true`,
`edit-format: diff`, `map-tokens: 2048`, model `openai/coder-primary`).

---

## 8. Phase 6: Install the .clinerules framework

`.clinerules/` in this repo is the assembled, cache-friendly ruleset (5 slim rule
files + on-demand `workflows/` + `skills/`), slimmed on 2026-12-16 to cut
per-prompt overhead; originals are preserved in `repos/cline-rules/`. Derived
from community sources attributed in [docs/RESOURCES.md](docs/RESOURCES.md).

To use it in your own project:
```bash
cp -r /path/to/local-llm/.clinerules /path/to/your-project/
```
Guidance:
- Keep the ruleset **identical across sessions** so the prompt-cache prefix stays valid.
- The static prefix (rule files + enabled MCP tool schemas) is ingested once; `--cache-prompt` makes every later turn cheap. Fewer enabled MCP servers = smaller prefix = faster first turn (see `docs/agent-toolkit.md`).
- Prefer editing rules between sessions, not during one.

Optional reference clones (not required): `./scripts/clone_reference_repos.sh`
fetches the upstream sources under gitignored `repos/`.

---

## 9. Phase 7: systemd background service (optional)

For boot-time auto-start instead of manual launches:

1. **Install & manage** — `service_manager.sh install` renders the template
   (`configs/local-llm.service`) into `~/.config/systemd/user/`, substituting
   the repo path and the `LLM_*` defaults from your `configs/models.yaml`
   registry entry + `configs/settings.yaml` (override with
   `LLM_MODEL=... LLM_VRAM=... ./scripts/service_manager.sh install`; it
   prompts for the model when unset):
```bash
./scripts/service_manager.sh install    # render + enable on boot
./scripts/service_manager.sh start|stop|restart|status|logs
```
The unit execs `scripts/start_server.sh` with the rendered `Environment=LLM_*`
lines, so the service uses exactly the same config/registry/flag logic as a
manual launch — no hand-edited flags to keep in sync. Preview the rendered
unit without installing: `LLM_MODEL=qwen4 ./scripts/service_manager.sh render`.
Manual launch (Phase 4) remains the recommended daily path — it offers the
speed-mode menu and live metrics.

---

## 10. Phase 8: Benchmarking & performance tracking

```bash
python3 scripts/eval/speed/bench_llm.py --tag baseline          # A/B suite -> benchmarks/results/*.json
python3 scripts/eval/speed/bench_llm.py --tag mtp --long        # include long-context suite
python3 scripts/eval/speed/bench_llm.py --compare A.json B.json # diff runs (decode t/s, TTFT, output hashes)
python3 scripts/eval/speed/bench_llm.py --report [DIR]          # cross-run/model comparison tables
./scripts/eval/speed/benchmark.sh <tag> [--long]               # wrapper: health-check + cache-protection guard + bench
./scripts/eval/speed/benchmark.sh report|compare [args]        # pivot saved runs / diff two runs (no server needed)
./scripts/eval/speed/benchmark_all.sh --all                    # bench EVERY discovered model (launches its own server per model)
nohup ./scripts/gpu_thermal_logger.sh >/dev/null 2>&1 </dev/null &   # temp/clock sampler
```

**Cache-protection guard:** benchmark traffic evicts the live server's single
`--cache-prompt` slot (the agent's long-prefix cache), so every bench/eval
wrapper checks this before running: interactive shells ask for confirmation;
non-interactive runs abort unless acknowledged with `BENCH_ACK_CACHE_EVICTION=1`
(`benchmark.sh`), `EVAL_ACK_CACHE_EVICTION=1` (`eval_quality.sh`), or
`LCB_ACK_CACHE_EVICTION=1` (`eval_livecodebench.sh`).

Quality evaluation against benchmark datasets (selection rationale, raw-harness
usage, gotchas: [docs/EVALUATION.md](docs/EVALUATION.md)):

```bash
./scripts/eval/quality/eval_quality.sh smoke|core|frontier|full  # lm-evaluation-harness tiers vs the live server
./scripts/eval/quality/eval_livecodebench.sh smoke|full          # LiveCodeBench via its own harness (.venv-lcb)
./scripts/eval/eval_dashboard.sh                         # Streamlit UI: queue runs, track progress, browse results (:8501)
```

README run-table sync (two steps — `benchmark_all.sh` refreshes
`benchmark_summary.csv` automatically, but the README table needs both):

```bash
python3 scripts/eval/speed/bench_summary.py --presentation      # -> benchmarks/results/benchmark_summary_presentation.csv
python3 scripts/eval/speed/update_readme_benchmarks.py          # syncs the README table between the markers (--check to verify)
```

Conventions (why they exist: see F-002 in [`docs/performance/FAILURES.md`](docs/performance/FAILURES.md)):
1. **Benchmark every claim** — greedy output hashes catch silent quality regressions.
2. **Validate under realistic load** — short greedy benches passed a config that crashed under long-context sampled traffic.
3. **Log every change** in `docs/performance/PROGRESS.md`; every failure gets an `F-xxx` number with raw evidence.
4. **Keep escape hatches** — `LLM_KV=baseline` must always restore known-good service.

---

## 11. Phase 9: Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'` | llama.cpp too old for Qwen4 — rebuild from current master (`scripts/install_llama_cpp.sh`) |
| `failed to fit params` on restart | VRAM not freed yet — the launcher waits automatically; or `pkill -TERM -f llama-server` and retry |
| `failed to process speculative batch` in MTP mode | F-002: draft ctx exhausted. With the patch it degrades gracefully; without it, rebuild patched or lower `LLAMA_MTP_DRAFT_CTX` (65536 → 32768) |
| Server 503 right after start | Model still loading — `/health` returns non-200 until ready; wait for startup to finish |
| First turn takes minutes | Normal: initial prefill of tool schemas + `.clinerules`. Follow-ups are cached. (If it regresses, check how many MCP servers are enabled — see `docs/agent-toolkit.md`.) |
| Slow decode at >60k context | Expected: ~49–62 tok/s sustained at 63k–153k ctx (latency-bound, not thermal). Reduce context or checkpoint the session |
| OOM at max-speed + 256k | q4_0 KV + MTP is tight on 24 GB; use `LLM_KV=baseline` for deep sessions (see `docs/performance/reports/`) |
| Bench/eval aborts with a "will evict its prompt cache" warning | Cache-protection guard (see Phase 9). Confirm the prompt, or re-run with `BENCH_ACK_CACHE_EVICTION=1` / `EVAL_ACK_CACHE_EVICTION=1` / `LCB_ACK_CACHE_EVICTION=1` |
| Maxspeed server OOMs at startup | `--ubatch-size 512` may not fit alongside q4_0 KV + MTP draft — retry with `LLM_MTP_UBATCH=256` |
| Image inputs ignored / "image not supported" | Server was started without a projector — relaunch with `LLM_VISION=1` (needs `mmproj-F16.gguf` in `MODEL_DIR`; download menu option 5 fetches it) |
| Vision server OOMs at startup | mmproj adds ~0.9 GB — reduce context (`LLM_CTX=131072`) or use `LLM_KV=baseline` |

Full failure records, benchmark tables, and diagrams: [`docs/performance/`](docs/performance/README.md).
External resources & attribution: [`docs/RESOURCES.md`](docs/RESOURCES.md).