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

## 📊 Current status (live, as of 2026-12-15)

| Item | Value |
|---|---|
| **Model** | Qwen4-35B-A3B UD-IQ4_XS (2 shards, ~30 GB on disk) |
| **Weights** | *unchanged since 2026-12-11* — no re-quantization, no edits |
| **Engine** | llama.cpp **b13185** (`~/.local/bin/llama-server`), CUDA 11.8, **locally patched** (MTP draft-ctx cap — `patches/`) |
| **Live config** | **MAX-SPEED (patched)** — `-ctk q4_0 -ctv q4_0 -fa on -bs --spec-type draft-mtp --spec-draft-n-max 2`, `-c 262144`, `--cache-prompt` |
| **Live server** | PID 712447, healthy, 0.0.0.0:8080, aliases `qwen4-35b-a3b,qwen4,coder-primary` |
| **VRAM** | ~22.9 GB loaded (q4_0 KV frees ~725 MiB vs q8_0 baseline) |
| **Decode speed** | ~131–135 tok/s short-ctx (MTP); ~120–134 tok/s baseline; ~50–62 tok/s sustained at 63k–153k ctx (baseline) |
| **F-002 status** | **MITIGATED** — the draft-ctx cap patch converts deep-context OOM crashes into graceful degradation to baseline speed; `maxspeed` is the launcher default again |

**Read this first:** max-speed is running again — but only safely because of the
draft-ctx patch ([`patches/README.md`](../../patches/README.md)): past the draft-ctx
window the MTP path **degrades gracefully to baseline speed instead of crashing**
(F-002). Deep sessions that must never lose speed should still use
`LLM_KV=baseline` (q8_0, no MTP). History of the original revert:
[reports/2026-12-14-mtp-maxspeed.md](reports/2026-12-14-mtp-maxspeed.md).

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
3. **Benchmark every claim.** Use `scripts/eval/speed/bench_llm.py` (A/B harness) +
   [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) `probe.py` (MTP acceptance; optional clone via `scripts/clone_reference_repos.sh`). Tag runs descriptively
   (`--tag maxspeed`), save the JSON, and `--compare` against the baseline.
   Record VRAM and build version with every run.
4. **Validate under realistic load, not just greedy short prompts.** F-002 is the
   cautionary tale: short greedy benches passed, real long-context + sampled
   traffic crashed it. Always run a long-context check before declaring a win.
5. **Weights are sacred.** No speed change may alter model weights or quant.
   Runtime flags, KV-cache type, and speculation are the only levers.
6. **Keep the escape hatches.** `start_server.sh` must always offer a known-good
   baseline mode (`LLM_KV=baseline`) so any change is reversible in one command.

---

## ⚡ Quick-reference commands

```bash
# --- start configs (scripts/start_server.sh — interactive model + VRAM menu) ---
# LLM_MODEL accepts a menu number, a name/alias substring, or a GGUF path.
# Prefer the substring form: it survives models being added/removed.
./scripts/start_server.sh                                     # interactive: pick model + speed mode
LLM_MODEL=Qwen4 LLM_KV=maxspeed ./scripts/start_server.sh  # MAX-SPEED: MTP n2 + q4_0 + -bs  ⚠ F-002
LLM_MODEL=Qwen4 LLM_KV=baseline ./scripts/start_server.sh  # BASELINE: q8_0, no MTP (stable)
LLM_MODEL=Qwen4 LLM_KV=ngram ./scripts/start_server.sh     # ngram-mod speculation (VRAM-neutral)

# --- measure ---
python3 scripts/eval/speed/bench_llm.py --tag <name>            # A/B suite -> benchmarks/results/
python3 scripts/eval/speed/bench_llm.py --compare A.json B.json # diff two runs (decode t/s, TTFT, hashes)
python3 <qwen4-35b-mtp>/probe.py --runs 3          # MTP acceptance (clone: scripts/clone_reference_repos.sh)

# --- batch benchmark + README sync ---
./scripts/eval/speed/benchmark.sh <tag> [--long]               # single A/B run (health-check + cache-protection guard)
./scripts/eval/speed/benchmark.sh report                       # pivot saved runs; `compare A.json B.json` diffs two
./scripts/eval/speed/benchmark_all.sh --all                     # bench every discovered model (own server each; refuses while one runs)
python3 scripts/eval/speed/bench_summary.py --presentation      # combined comparison CSV (source for the README run table)
python3 scripts/eval/speed/update_readme_benchmarks.py          # sync the README benchmark table from that CSV

# --- quality evaluation (lm-eval + LiveCodeBench; see docs/EVALUATION.md) ---
./scripts/eval/quality/eval_quality.sh smoke --limit 5            # ~1 min gsm8k sanity check
./scripts/eval/quality/eval_quality.sh core                       # humaneval+ mbpp gsm8k (hours; run in background)
./scripts/eval/quality/eval_quality.sh frontier                   # aime25 mmlu_pro ifeval (many hours)
./scripts/eval/quality/eval_quality.sh full                       # + mmlu ifeval (longer still)
./scripts/eval/quality/eval_livecodebench.sh smoke|full           # LiveCodeBench (own harness; .venv-lcb)
./scripts/eval/eval_dashboard.sh                          # Streamlit UI for queueing/tracking evals (:8501)

# --- manage the live server ---
pgrep -af llama-server                  # is it running? with what flags?
curl -s http://127.0.0.1:8080/health    # health
pkill -TERM -f llama-server             # stop (frees VRAM)
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
```

> **Note:** the live server currently runs the **patched max-speed config**
> (q4_0 KV + MTP n2 + `-bs`). On 2026-12-14 `start_qwen4.sh` was **merged into
> `start_server.sh`** (single flexible launcher) and deleted — see PROGRESS.md
> for the consolidation entry and the full timeline.