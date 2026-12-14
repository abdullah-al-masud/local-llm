<!-- docs/performance/README.md -->
# LLM Inference Performance — Progress & Failure Records

> **Purpose:** a persistent log of every inference-performance change on this
> workstation, what was tested, the benchmark evidence, and — just as important —
> what *failed* and why. We keep improving speed over time; this folder is the
> institutional memory so we never repeat a mistake and always know the current
> baseline.
>
> **Scope:** Qwen4-35B-A3B (UD-IQ4_XS) on RTX 3090 Ti 24 GB, llama.cpp
> `llama-server`, OpenAI-compatible API on `:8080`.

---

## 📊 Current status (live, as of 2026-12-14 ~18:05)

| Item | Value |
|---|---|
| **Model** | Qwen4-35B-A3B UD-IQ4_XS (2 shards, 32 GB on disk) |
| **Weights** | *unchanged since 2026-12-11* — no re-quantization, no edits |
| **Engine** | llama.cpp **b13185** (`~/.local/bin/llama-server`), CUDA 11.8 |
| **Live config** | **BASELINE** — `-ctk q8_0 -ctv q8_0 -fa on -np 1 -c 262144`, **no MTP, no `-bs`** |
| **Live server** | PID 774501, healthy, 0.0.0.0:8080, aliases `qwen4-35b-a3b,qwen4,coder-primary` |
| **VRAM** | ~23,510 / 24,564 MiB |
| **Decode speed** | ~120–134 tok/s short-ctx; ~50–62 tok/s sustained at 63k–153k ctx |
| **Max-speed config** | ⚠️ **built & benchmarked (+25–56%) but REVERTED** — see [FAILURES.md](FAILURES.md) F-002 (deep-context MTP OOM) |

**Read this first:** the fastest config we found is *not* currently running,
because it crashed under real long-context load. The live server is the stable
baseline. The path to re-enabling max-speed safely is in
[reports/2026-12-14-mtp-maxspeed.md](reports/2026-12-14-mtp-maxspeed.md) §Next steps.

---

## 📁 Folder layout

| File | What's in it |
|---|---|
| [README.md](README.md) | this index, status dashboard, conventions, quick commands |
| [PROGRESS.md](PROGRESS.md) | chronological progress log (newest first) — every change, why, result |
| [FAILURES.md](FAILURES.md) | numbered failure reports — evidence, root cause, resolution, status |
| [BENCHMARKS.md](BENCHMARKS.md) | all benchmark tables + ASCII charts + measurement methodology |
| [DIAGRAMS.md](DIAGRAMS.md) | figures: MTP mechanism, VRAM budget, KV-quant trade-off, config decision tree, day timeline |
| [reports/2026-12-14-mtp-maxspeed.md](reports/2026-12-14-mtp-maxspeed.md) | the detailed deep-dive for the max-speed attempt |

Source data (raw, machine-readable): [`../../benchmarks/results/`](../../benchmarks/results/) —
one JSON per benchmark run. Research foundation: [`../../RESEARCH_INFERENCE_SPEEDUPS.md`](../../RESEARCH_INFERENCE_SPEEDUPS.md).

---

## 🧭 Conventions (follow these for every future change)

1. **One progress entry per change** in `PROGRESS.md`, newest at the top:
   date, what changed, *why*, the repo/source that inspired it, the benchmark
   result, and a link to any failure it caused.
2. **Failures get a number** (`F-001`, `F-002`, …) in `FAILURES.md` and are
   *always* logged with the raw evidence (log excerpt), root cause, and status
   (`RESOLVED` / `MITIGATED` / `OPEN` / `WONTFIX`). Never silently fix a failure.
3. **Benchmark every claim.** Use `scripts/bench_llm.py` (A/B harness) +
   [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) `probe.py` (MTP acceptance; optional clone via `scripts/clone_reference_repos.sh`). Tag runs descriptively
   (`--tag maxspeed`), save the JSON, and `--compare` against the baseline.
   Record VRAM and build version with every run.
4. **Validate under realistic load, not just greedy short prompts.** F-002 is the
   cautionary tale: short greedy benches passed, real long-context + sampled
   traffic crashed it. Always run a long-context check before declaring a win.
5. **Weights are sacred.** No speed change may alter model weights or quant.
   Runtime flags, KV-cache type, and speculation are the only levers.
6. **Keep the escape hatches.** `start_server.sh` must always offer a known-good
   baseline mode (`HELPME_KV=baseline`) so any change is reversible in one command.

---

## ⚡ Quick-reference commands

```bash
# --- start configs (scripts/start_server.sh — interactive model + VRAM menu) ---
./scripts/start_server.sh                                     # interactive: pick model 3 + speed mode
HELPME_MODEL=3 HELPME_KV=maxspeed ./scripts/start_server.sh  # MAX-SPEED: MTP n2 + q4_0 + -bs  ⚠ F-002
HELPME_MODEL=3 HELPME_KV=baseline ./scripts/start_server.sh  # BASELINE: q8_0, no MTP (stable)
HELPME_MODEL=3 HELPME_KV=ngram ./scripts/start_server.sh     # ngram-mod speculation (VRAM-neutral)

# --- measure ---
python3 scripts/bench_llm.py --tag <name>            # A/B suite -> benchmarks/results/
python3 scripts/bench_llm.py --compare A.json B.json # diff two runs (decode t/s, TTFT, hashes)
python3 <qwen4-35b-mtp>/probe.py --runs 3          # MTP acceptance (clone: scripts/clone_reference_repos.sh)

# --- manage the live server ---
pgrep -af llama-server                  # is it running? with what flags?
curl -s http://127.0.0.1:8080/health    # health
pkill -TERM -f llama-server             # stop (frees VRAM)
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
```

> **Note:** the live server is currently started *manually* from a terminal
> (baseline config), not via the script. On 2026-12-14 `start_qwen4.sh` was
> **merged into `start_server.sh`** (single flexible launcher) and deleted — see
> PROGRESS.md for the consolidation entry and the full timeline of today.