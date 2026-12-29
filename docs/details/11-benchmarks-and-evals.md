# 11 — Benchmarks & Evaluations

Related: [README](README.md) · [Token speed](04-inference-and-token-speed.md) · [System design](12-system-design.md)

The system measures models along **two independent axes**: speed
(how fast) and quality (how smart). They are measured by separate tooling
because a speed change (e.g. speculation settings) must never silently
alter quality, and vice versa.

```mermaid
flowchart TD
    ENG["llama-server :8080<br/>(any model, any config)"] --> SPEED["SPEED axis<br/>bench_llm.py<br/>benchmark_all.sh<br/>bench_summary.py"]
    ENG --> QUAL["QUALITY axis<br/>eval_quality.sh (lm-eval)<br/>eval_livecodebench.sh"]
    SPEED --> SUM["bench summaries<br/>tok/s per model/config"]
    QUAL --> DASH["eval_dashboard.py :8501<br/>results viewer"]
    QUAL --> MEM["memory-bank baselines<br/>humaneval 0.84, LCB 0.5213"]
    SUM --> COMP["comparisons:<br/>mode A vs B,<br/>build X vs Y"]
    MEM --> COMP
```

## Speed benchmarking

| Script | Role |
|--------|------|
| `scripts/eval/speed/bench_llm.py` | Sends standardized prompts to the API; reports prompt-eval tok/s, decode tok/s, tokens, wall time ([doc 04](04-inference-and-token-speed.md)) |
| `scripts/eval/speed/benchmark_all.sh` | Runs the bench across all discovered models — the fleet-wide speed picture |
| `scripts/eval/speed/bench_summary.py` | Aggregates runs into comparable tables |

Rules that keep numbers meaningful:

- **Same config for both sides of a comparison** (same ctx, same KV type,
  same speculation) — otherwise you're measuring the config, not the model.
- **llama-server's own log** (`~/llama-server-mtp.log`) carries per-request
  throughput during normal use; the bench scripts are for controlled
  comparisons.
- After a **llama.cpp upgrade**, re-run the bench pair (small 1.5B model +
  Qwen4) before trusting old numbers — build-to-build drift is real
  ([doc 03](03-llama-cpp-and-server.md#builds-and-version-numbers)).

## Quality evaluation

| Tool | What it measures |
|------|------------------|
| `scripts/eval/quality/eval_quality.sh` | lm-eval-harness tiers — academic benchmarks (reasoning, knowledge, code). Your recorded baseline: **HumanEval 0.84** |
| `scripts/eval/quality/eval_livecodebench.sh` | LiveCodeBench — contamination-resistant competitive programming. Baseline: **LCB 0.5213** (Qwen4 IQ4_XS) |
| `scripts/eval/eval_dashboard.py` | Streamlit viewer on **:8501** — browses past results, auto-discovers models |

Why these two specifically:

- **HumanEval** is classic but increasingly contaminated (models may have
  seen the problems in training).
- **LiveCodeBench** uses recently-contest problems, so a score genuinely
  reflects capability, not memorization. It's the stricter of the two.

## What the numbers mean in practice

- Quality scores are **comparable across models** at the same eval tier —
  this is how you decide "is the new Kimi distill actually better than the
  base Qwen4?"
- They are **not comparable across llama.cpp builds** without re-validation
  (sampler/kernel changes shift scores slightly).
- Speed numbers **are** comparable across builds only after re-running the
  bench pair (see upgrade pipeline, [doc 12](12-system-design.md)).

## Supporting instrumentation

| Script | Records |
|--------|---------|
| `power_logger.py` | GPU/CPU power draw (W) during runs — efficiency per tok/s |
| thermal loggers | temperatures — throttling explains anomalous slow runs |
| hash-stability checks | confirm benchmark prompts/configs didn't change between runs |

## The comparison workflow (how to judge a change)

1. Pick ONE variable to change (model, mode, or build).
2. Run `benchmark_all.sh` (or the bench pair) → speed table.
3. Run `eval_livecodebench.sh` (or the relevant tier) → quality table.
4. Compare against the memory-bank baseline; flag regressions >5%.
5. Record both in memory-bank so future comparisons have a reference.

This workflow is what the planned **upgrade validation hook**
(SPEED_MODES_AND_AUTOMATION Layer B/C) automates: build → smoke test →
bench pair → eval smoke → flag regressions → swap symlink only if clean.

---

## Deep dive: the speed-benchmark methodology

The harness is built around one principle: **a speed number is only
meaningful if the computation was identical on both sides.** Hence:

```mermaid
flowchart TD
    A["pick config A and config B<br/>(model, mode, or build)"] --> B["run identical standardized prompts<br/>against the live server"]
    B --> C["greedy decoding (temp 0)<br/>→ deterministic output"]
    C --> D["SHA-256 hash of each output<br/>compared across A/B runs"]
    D --> E{"hashes match?"}
    E -- no --> F["INVALID comparison:<br/>something non-deterministic changed<br/>(cache state, build, flags)"]
    E -- yes --> G["report prompt-eval tok/s,<br/>decode tok/s, wall time"]
    G --> H["--compare / --report tables;<br/>README auto-sync of recorded results"]
```

Why each guard exists:

- **Greedy double-pass hash** — if two runs of the "same" config produce
  different text, the measurement environment changed mid-comparison; the
  hash catches that silently otherwise.
- **Cache-protection guards** — prompt caching can make a re-run trivially
  fast (prefill skipped); the harness controls cache state so prefill
  numbers reflect real work.
- **Server-side timings** — `prompt eval time` / `eval time` from the
  server log are the source of truth, not client wall clock (which includes
  network and client overhead).
- **Power/thermal logging during runs** — a throttled GPU produces a slow
  number that looks like a config regression; the power logger separates
  the two.

## Deep dive: the quality-eval catalog

| Benchmark | What it measures | Contamination risk |
|-----------|------------------|--------------------|
| gsm8k | grade-school math reasoning | high (widely seen) |
| humaneval(+) | code generation from docstrings | high (in most training corpora) |
| mbpp | basic Python problems | high |
| mmlu_pro | broad knowledge, multiple choice | medium |
| aime25 | competition math | low-medium (recent) |
| ifeval | instruction-following exactness | low |
| **LiveCodeBench** | competitive programming, **recent contests** | **low by design** |

Recorded baselines on this system: HumanEval 0.84, LCB 0.5213 (Qwen4
IQ4_XS). LCB is the stricter signal because its problems post-date most
training data — a model can't memorize its way to a good score.

Eval tiers (`smoke/core/frontier/full`) exist so iteration doesn't always
pay full-benchmark cost: smoke for "did I break something", full for
release-grade comparisons.

## Deep dive: interpreting results like a reviewer

- **Speed regression >5%** after a build change → investigate before
  accepting: check throttle logs, cache-hit rates, and whether a default
  flag shifted between builds.
- **Quality regression** after a quant/KV change → expected magnitude is
  small for 4-bit on large MoE; anything larger suggests a config error
  (wrong KV type, disabled flash-attn) rather than quantization itself.
- **Acceptance-rate shifts** ([doc 06 §9](06-speculative-decoding.md#9-reading-acceptance-from-the-logs))
  explain speed changes without quality changes — check before blaming the
  model.
- **Never compare across builds without re-running the pair** — baselines
  are build-scoped by design.

The dashboard (`eval_dashboard.py`, :8501) exists to make all of this
browsable: queue runs, track history, compare tables — instead of
grepping logs by hand.
