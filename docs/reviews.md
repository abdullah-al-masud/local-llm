<!-- docs/reviews.md -->
# Repository Review — Architecture, Speed & Accuracy Recommendations

> **Review date:** 2026-12-29
> **Scope:** full-repo review of `local-llm` — scripts, research docs, performance
> records, eval results, and git history. Covers current-state assessment,
> accuracy improvements, inference-speed improvements, and architectural
> recommendations, ranked by (expected gain × confidence ÷ effort).
> **Testbed context:** RTX 3090 Ti 24 GB · i7-12700K · 64 GB RAM · llama.cpp
> b13185 (patched) · Qwen4-35B-A3B UD-IQ4_XS · live config = maxspeed
> (q4_0 KV + MTP n2 + `-bs`, 256k ctx, `--cache-prompt`, `-np 1`).

---

## 1. Overall verdict

The repository's engineering discipline is its biggest asset: A/B benchmarking
with greedy-hash guardrails, numbered failure memory (`FAILURES.md`),
"benchmark every claim" convention, and honest self-refuted hypotheses (thermal
theory, MTP q8_0→q4_0 revision). The research foundation
(`RESEARCH_INFERENCE_SPEEDUPS.md`) is deep and current.

The main risk is not bad ideas — it is **measured-but-unlanded** improvements
sitting in docs (q4_0 KV quality gate, clock lock, PLE engrams, Layer B upgrade
script) and **unresolved open loops** from the repo's own records.

---

## 2. Accuracy improvements (ranked)

### Q1. Close the q4_0 KV quality gate — TOP PRIORITY

The live production config (`maxspeed`) uses q4_0 KV, but the only numerics
change in it was "user-waived" and **never measured** (see
`docs/performance/PROGRESS.md` 2026-12-14 session 3). TurboQuant evidence
(4-bit ≈ lossless, cos_sim 0.997) is from Qwen3.5, not Qwen4.

- **Action:** one quiet window — needle-in-haystack + `eval_quality.sh core`
  A/B (q8_0 vs q4_0), per the gate already defined in the research docs.
- **Fallback ready:** q8_0 KV @ 196k + MTP n2 (zero KV-quality risk, covers
  the 63k–153k working range).
- **Why first:** a silent quality regression could be live in the daily driver.

### Q2. Fix the eval-harness gaps found in recorded results

- **AIME25 scored exact_match = 0.0** (0/30, frontier run 2026-12-22). Almost
  certainly an answer-extraction / prompt-format failure, not a real score —
  a broken benchmark gives no signal and false confidence.
- **The recorded `core` tier run contains only gsm8k** — no humaneval /
  humaneval_plus / mbpp results, despite `docs/EVALUATION.md` defining core as
  those three. Either truncated or results not captured.
- **LiveCodeBench is single-sample** (`-np 1` rejects n>1). Single-sample
  @ temp 0.2 is too noisy to detect small KV-quant regressions. Loop
  client-side or spin a temporary `-np 4` eval server (eval traffic already
  requires cache-eviction ack, so this is free).

### Q3. PLE / n-gram embeddings — free quality win, identified but never taken

Research pass 2, lead #3: "improves quality at NO speed cost; needs engram
download + flag + restart." The engram file is not loaded. Verify availability
for Qwen4-35B-A3B, test with the quality suite, adopt if it holds.

### Q4. Root-cause the two non-reproducible greedy runs

deepseek-r1-distill and coder-1.5b were flagged "reproducible: no" on
2026-12-15; investigation still OPEN. Greedy hash-equality is the backbone of
the guardrail methodology — if greedy decoding doesn't reproduce on some
models, the gate can't distinguish real drift from noise elsewhere. Qwen4
hashes match, so it may be model/kernel-specific — but it needs an answer.
Also: the reproducibility column disappeared from the README run table —
restore it so the flag stays visible.

### Q5. Agent-level accuracy levers

- **Grammar-constrained decoding for tool calls** (llama-server supports
  GBNF / JSON-schema); malformed tool-call retries are pure wasted latency.
- **Sampling-parameter audit:** Cline's temp/top_p vs the Qwen4 card
  recommendations.
- **Task-based model routing:** DeepSeek-R1-distill is already on the roster as
  the "highest intelligence & self-correction" model — route hard tasks to it,
  easy tasks to the flagship (feeds into the router idea, §4 A3).

---

## 3. Inference-speed improvements (ranked by measured evidence)

Research correctly concluded the single-stream latency wall is largely
physical (~6% HBM bandwidth at batch-1, issue #34485). What remains:

| # | Lever | Expected gain | Status |
|---|---|---|---|
| S1 | **llama.cpp upgrade (b13200+/master) + CUDA 12.x** (Layer B) | Fixes F-002 properly (MTP safe at depth); +3–4% kernel fusions (#33707/#33868); unlocks newer arch support | Designed in `docs/SPEED_MODES_AND_AUTOMATION.md`, not built |
| S2 | **Clock lock** `sudo nvidia-smi -lgc 2130 2130` | +~5%, safe at measured 64 °C max | Identified in research, **not applied anywhere** — no script, not in DAILY_WORKFLOW. 10-minute change; add a cleanup trap so clocks reset |
| S3 | **`LLAMA_MOE_CACHE_IN_GRAPH=1` guarded test** | Unquantified; "really speeded up decoding" per #34508, but breaks qwen4 on some builds (first-bad b13146) | One quiet-window experiment with the existing hash harness |
| S4 | **Context right-sizing** (196k or 128k instead of 256k) | Small speed gain; frees VRAM headroom; makes the F-002 draft-ctx patch moot at 196k (q8_0+MTP ceiling) | Working range is 63k–153k; 256k is over-provisioned |
| S5 | ngram-mod small drafts (n-max 8–16) for short/code workloads | Marginal | Repo's own data: huge drafts net-negative on agent work; low priority |

---

## 4. Architecture improvements

### A1. Control plane / service supervisor — biggest structural gap

Today `start_server.sh` is configurator *and* launcher, and lifecycle logic is
duplicated and fragile across scripts:

- the eval dashboard SIGTERMs + health-polls for up to 25 min,
- `benchmark_all.sh` launches its own servers,
- `test_gpu_fit.sh` does its own load loop,
- research notes: "no watchdog/auto-restart exists".

**Recommendation:** extract a small supervisor (systemd unit with
`Restart=on-failure` + health check, or a thin Python daemon) that owns
start/stop/switch/health; scripts and dashboard become clients. This also
enables graceful drain on restart — important when a Cline session is
mid-flight.

### A2. Build the repo's own Layer A/B/C roadmap, in its recommended order

1. **Layer B** (side-by-side upgrade script with smoke test + rollback) —
   unlocks the 4 currently-dead models and kills F-002.
2. **Layer A** (capability probe replacing the `IS_QWEN4` name heuristic —
   GGUF-metadata probing for MTP tensors, companion draft GGUFs, ngram
   fallback). The name heuristic means every non-Qwen4 model silently runs
   baseline-equivalent even when faster modes are available. ~30–60 lines.
3. **Layer C** (per-model config table `configs/models/*.env`) — optional
   polish once A/B land.

### A3. Model router on a stable port

A thin OpenAI-compatible proxy routing to per-model backends would let clients
keep one endpoint while models switch underneath, and enables the task-based
routing from Q5. The autocomplete sidecar on :8081 is the seed of this
pattern. On 24 GB two 35B models can't co-serve, but router + supervised
on-demand switch is strictly better than the dashboard's kill-and-pray hack.

### A4. Repo hygiene

- `scripts/test_gpu_fit.sh` hardcodes a 5-model roster — contradicts the
  repo's own "no hardcoded roster, discovery via `gguf_info.py`" philosophy.
  Make it discovery-driven (would then automatically cover the 4 dead models
  Layer B unlocks).
- `xx00.mmd` / `xx01.mmd` / `xx02.mmd` at the repo root are scratch copies of
  diagrams that live in `docs/SPEED_MODES_AND_AUTOMATION.md` — delete or move.
- Uncommitted work is piling up: modified `start_server.sh`, `README.md`,
  `DAILY_WORKFLOW.md`, `.clinerules/first-principles.md`; untracked `AGENTS.md`,
  `docs/SPEED_MODES_AND_AUTOMATION.md`, `docs/details/`,
  `scripts/test_gpu_fit.sh`. Commit before it drifts further.
- README run table lost its reproducibility column (see Q4) — restore it.

---

## 5. Recommended sequence

1. **Quiet window #1:** q4_0-vs-q8_0 KV quality gate (Q1) +
   `LLAMA_MOE_CACHE_IN_GRAPH` test (S3) + clock lock (S2). All three use
   existing infra; together they validate or fix the live config.
2. **Fix the eval harness** (Q2: AIME extraction, core-tier completeness,
   multi-sample LCB) so every future gate is trustworthy.
3. **Build Layer B** (side-by-side upgrade script) → upgrade llama.cpp →
   F-002 dies, MTP becomes safe at depth, maxspeed's +24–61% stops being
   conditional.
4. **Layer A capability probe** + **Layer C config table** → generalize speed
   modes beyond Qwen4.
5. **Supervisor + router** (A1/A3) when day-2 operations start hurting more.

---

## 6. Quick wins (self-contained, doable immediately)

- Clock-lock script with cleanup trap (S2).
- Delete/move the `xx*.mmd` scratch files; commit the uncommitted work (A4).
- Restore the reproducibility column in the README benchmark table (Q4).
- Investigate the AIME25 zero-score extraction (Q2).