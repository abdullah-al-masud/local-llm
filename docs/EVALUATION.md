<!-- docs/EVALUATION.md -->
# LLM Evaluation — Benchmark Selection & Usage

> **Scope:** *output-quality* evaluation of the served model (does it still
> answer/reason/code correctly after engine changes, KV-cache quantization,
> speculative decoding, rebuilds?). Complements the **speed** benchmarks in
> [`performance/BENCHMARKS.md`](performance/BENCHMARKS.md) and the greedy
> output-hash gate — this doc adds the missing *benchmark-level quality
> signal*.
>
> **Harness:** [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
> (the de-facto standard for LLM quality eval; used by the Open LLM
> Leaderboard and most model releases). Clone lives in
> `repos/lm-evaluation-harness/` (gitignored; see
> `scripts/clone_reference_repos.sh`); the installed eval environment is
> `.venv-eval/` with `lm-eval[api]` + `transformers` + `sentencepiece`.
>
> **Validated end-to-end 2026-12-20** against the live `:8080` llama-server
> (Qwen4-35B-A3B UD-IQ4_XS, served as `coder-primary`): gsm8k 5-item smoke
> returned `exact_match 0.8`, results JSON written. See "Gotchas" (§3) for
> the two non-obvious requirements this run established.

## 1. Selected benchmark suite
> Chosen for: recognition (paper/leaderboard-grade), fit to this repo's goals
> (code agent + reasoning specialist), and verified availability in the
> installed harness (lm-eval 0.4.13 — the latest PyPI release, Aug 2026).
harness (v0.4.14.dev0, 221 task dirs).

| Tier | Task(s) | Measures | Why |
|---|---|---|---|
| **Core code** | `humaneval` | pass@1 (unit tests executed) | The canonical code-generation benchmark (Chen et al. 2021); every model release reports it. 164 problems. |
| **Core code (hardened)** | `humaneval_plus` | pass@1 on evalplus's rewritten tests | Fixes HumanEval's flawed test oracle — catches solutions the original under-tests. Same 164 prompts, better measurement. |
| **Core code (practical)** | `mbpp` | pass@1 | Intro-level practical Python (Chen et al. 2021), complements HumanEval's algorithmic flavor. 510 problems (`mbpp_plus` = rewritten tests). |
| **Reasoning (math)** | `gsm8k` | exact_match, 5-shot CoT | Grade-school math word problems (Cobbe et al. 2021); the standard cheap reasoning proxy. `gsm8k_platinum` is the cleaner re-annotated variant. |
| **Reasoning (grad-level)** | `gpqa_diamond_cot_n_shot` | accuracy, 5-shot CoT | Graduate-level QA (OpenAI GPQA, "Google-proof" questions); Diamond subset is the recognized hard split. |
| **Knowledge** | `mmlu_flan_n_shot` (or per-subject) | accuracy, 5-shot | Broad knowledge sanity check; cheap and universally reported. |
| **Instruction following** | `ifeval` | prompt-level strict accuracy | Measures whether the model obeys format/constraint instructions — directly relevant to agent use. |
| | **Frontier math** | `aime25` | exact_match, 0-shot | AIME 2025 (30 problems) — the competition-math benchmark frontier labs report alongside HLE/GPQA. |
| | **Frontier knowledge** | `mmlu_pro` | exact_match, 5-shot, 14 subjects | MMLU-Pro (12,032 items) — the harder successor to MMLU reported in most 2025–2026 model cards. |

**Deliberately excluded (for now):**
- `gpqa_diamond_*` — `Idavidrein/gpqa` is a **gated** HF dataset (verified
  2026-12-22: `DatasetNotFoundError: gated dataset`). Needs `HF_TOKEN` + gate
  acceptance at https://huggingface.co/datasets/Idavidrein/gpqa, then add it
  back to `TIER_FRONTIER` in `scripts/eval/quality/eval_quality.sh`.
- `tau2-bench`, `swe-bench`, `terminal-bench`, agentic/
  tool-use evals — **not in lm-eval at all** (verified against the 0.4.13
  task registry); they are separate harnesses. SWE-bench/τ²/Terminal-Bench
  need Docker + agent scaffolds.
- ~~`livecode_bench`~~ — **integrated 2026-12-22** via its own harness
  (`repos/LiveCodeBench` + `.venv-lcb`); see §6 below. Not in lm-eval.
- `bigcodebench` — not in lm-eval.
- Full `bbh` — 27 subtasks; only add if the core suite looks stable and you
  want broader reasoning coverage.

**Suggested runs:**

```bash
# Smoke (fast, ~1 min; validates the whole pipeline):
scripts/eval/quality/eval_quality.sh smoke

# Core gate (code + reasoning, the numbers you A/B across engine changes):
scripts/eval/quality/eval_quality.sh core

# Frontier tier (AIME 2025 + MMLU-Pro + IFEval — the benchmarks frontier
# labs report; ~12.6k items, expect many hours at concurrency 2):
scripts/eval/quality/eval_quality.sh frontier

# Full suite (adds knowledge + instruction following):
scripts/eval/quality/eval_quality.sh full
```

> **Cache-protection guard:** `eval_quality.sh` and `eval_livecodebench.sh`
> refuse to run against the live `:8080` server until you acknowledge that the
> eval traffic will evict its warm `--cache-prompt` slot (the agent's
> long-prefix cache). Interactive shells prompt; non-interactive runs abort
> unless you set `EVAL_ACK_CACHE_EVICTION=1` / `LCB_ACK_CACHE_EVICTION=1`.
> The guard protects the *server's* cache — quality scores themselves are
> unaffected by acknowledging it.

**IFEval deps:** `ifeval` needs `langdetect`, `immutabledict`, `absl-py`
(installed into `.venv-eval` via `uv pip install --python .venv-eval/bin/python`
on 2026-12-22; the venv is uv-managed and has no `pip` binary).

Results land in `benchmarks/results/eval/<model-tag>/<timestamp>/` (JSON +
stdout log), mirroring how speed results are kept under `benchmarks/results/`.

## 2. How to run (raw harness, without the wrapper)

The llama-server on `:8080` exposes an OpenAI-compatible `/v1/completions`
endpoint. The harness model type is `local-completions`:

```bash
.venv-eval/bin/lm_eval \
  --model local-completions \
  --model_args model=coder-primary,base_url=http://127.0.0.1:8080/v1/completions,tokenizer=/home/masud/hdd/local-llm/downloads/tokenizers/Qwen4-35B-A3B/tokenizer-compat,num_concurrency=2,timeout=900,max_length=65536,tokenized_requests=False \
  --tasks gsm8k --limit 5 \
  --include_path scripts/eval/quality/tasks \
  --output_path /tmp/eval-smoke
```

Key `model_args`:

| Arg | Value / meaning |
|---|---|
| `model` | The alias the server reports (`coder-primary`; aliases `qwen4`, `qwen4-35b-a3b` also work). Any string — the server ignores it. |
| `base_url` | Must be the **completions** endpoint (`/v1/completions`), not chat. |
| `tokenizer` | **Local path** to the HF tokenizer files (see §3 gotcha #2). Required. |
| `num_concurrency` | Parallel requests. Keep 2–4; the server serializes anyway and high concurrency skews per-request timings (doesn't affect correctness — tasks are greedy, `do_sample: false`). |
| `timeout` | 900 s is safe for long CoT generations on a cold 35B model. |
| `max_length` | Harness-side context assumption. **Must exceed the largest task's `max_gen_toks` + prompt length** — lm-eval truncates every prompt to `max_length - 1 - max_gen_toks` tokens before sending (gotcha #6). Default in `configs/settings.yaml` (`eval.max_length`): 65536; the wrapper passes it automatically. |
| `tokenized_requests` | **`False` (required with the current server build).** lm-eval's default sends prompts as token-ID arrays; the patched llama-server build rejects those with `[json.exception.type_error.302] type must be string, but is array` (verified 2026-12-30; the 2026-12-22 server build accepted them). With it off, the original prompt strings are sent and the server tokenizes with its own vocabulary; harness-side truncation is skipped (the server's `-c` is the limit). |

Useful flags: `--limit N` (smoke only — the harness warns not to report
metrics from limited runs), `--num_fewshot` override, `--output_path DIR`
(writes `<model>/results_<stamp>.json` + `stdout`),
`--confirm_run_unsafe_code` (required for `humaneval*` — the task yaml sets
`unsafe_code: true`; the wrapper passes it).

## 3. Gotchas established by the validated run (2026-12-20)

1. **`tokenizer_backend=remote` does NOT work with llama-server.** The
   harness's `RemoteTokenizer` calls vLLM-style endpoints
   (`GET /tokenizer_info`, `/tokenize`) which llama-server doesn't implement
   (404). Use the HuggingFace backend with an explicit local `tokenizer=`
   path instead.
2. **The Qwen4 tokenizer cannot be loaded from the HF repo id.**
   `Qwen/Qwen4-35B-A3B` ships a custom `tokenization_qwen4.py` that needs
   `trust_remote_code=True` **and** `xgrammar`; plain `from_pretrained` fails
   even with `sentencepiece` installed. Fix: download the official
   `tokenizer-compat/` folder (standard BPE `tokenizer.json` + `vocab.json` +
   `merges.txt`, vocab 248044) once:
   ```bash
   hf download Qwen/Qwen4-35B-A3B --include 'tokenizer-compat/*' \
     --local-dir ~/hdd/local-llm/downloads/tokenizers/Qwen4-35B-A3B
   ```
   Then pass `tokenizer=<that>/tokenizer-compat` as above. The wrapper script
   does this automatically if the directory is missing.
3. **`transformers` is a hard dependency** of the api model path in the
   installed harness version (imported eagerly for the HF tokenizer
   backend). Already installed in `.venv-eval` alongside `sentencepiece`.
4. **Chat vs completions:** these tasks use `generate_until` with raw
   prompts (e.g. gsm8k's `Question: …\nAnswer:`), sent to `/v1/completions`.
   Do **not** point `base_url` at `/v1/chat/completions` — the harness would
   double-apply a chat template. (For chat-template evals you'd use
   `local-chat-completions`, but the selected tasks are all completion-style.)
5. **Server must be running** (`scripts/start_server.sh`), and quality runs
   are slow: measured ~6.5 s/item at concurrency 2 on the live server, and
   code tasks generate long outputs (1024-token HumanEval, multi-sample
   humaneval_plus), so the `core` tier takes **hours** per model (first
   task alone: 2147 items ≈ 4 h), `full` longer. Run these in the background
   (`nohup … &`) and poll the log; use `--limit N` for quick checks.
6. **The harness `max_length` default (2048) silently destroys generations**
   (root cause of AIME25 = 0/30 in the 2026-12-22 frontier run, and of the
   suspiciously low IFEval 0.403). `APIModel` truncates every prompt to
   `max_length - 1 - max_gen_toks` tokens *before sending*. With the default
   2048: aime25 (`max_gen_toks: 32768`) got a **negative** budget → every
   prompt was sliced to empty; ifeval (`1280`) kept only the last 767 tokens
   of long instruction prompts. Tasks with small gen budgets (gsm8k, humaneval,
   mmlu_pro) were unaffected, which is why core scores looked plausible.
   Fix: pass `max_length=65536` (wrapper does it automatically from
   `eval.max_length` in `configs/settings.yaml`; keep ≤ server ctx).
   **Third layer (2026-12-30):** the current llama-server build rejects
   lm-eval's default token-ID-array prompts outright (400 "type must be
   string, but is array") — the wrapper passes `tokenized_requests=False`
   (string prompts, server-side tokenization). The three fixes belong
   together; a 0-score AIME run can now only mean the model failed the
   problems, not the harness.
7. **Task stop-token lists are model-family-specific.** The packaged aime25
   `until: ["Question:", "</s>", "##", "<|eot_id|>"]` is Llama-tuned: `##`
   stops thinking-model generations at the first markdown heading (answer
   never reached → 0/30 even with non-empty prompts), and the Llama tokens
   don't exist in Qwen4. The Qwen family ends assistant turns with ``
   (server EOS stops generation by default). Repo-specific overrides live in
   `scripts/eval/quality/tasks/` (loaded via `--include_path`; a same-named
   YAML shadows the packaged task — verified on lm-eval 0.4.13). Add an
   override there rather than editing the venv.

## 4. Using results as a quality gate

- **A/B protocol:** for any engine change (KV quant, MTP speculation,
  llama.cpp rebuild), run `scripts/eval/quality/eval_quality.sh core` with the same
  server config as the speed benchmark, then diff the JSONs
  (`results_*.json` → `groups.<task>.filters.<filter>.exact_match,strict-match`
  / `pass_1`). Greedy decoding means zero run-to-run noise for the *same*
  build; a real score change indicates generation actually changed (e.g. KV
  quantization) — inspect whether it's harmful.
- **Combine with the existing gates:** greedy-hash equality catches *any*
  output drift; the benchmark suite tells you whether drift is *harmful*.
  Hash differs → run the suite; score holds → acceptable drift.
- **Reference numbers:** published Qwen4-35B-A3B-class figures exist on the
  model card; treat ours as internal-consistency baselines, not leaderboard
  submissions (quantization + harness settings differ).
- **Comparing models:** the wrapper tags result dirs by model alias, so
  `benchmarks/results/eval/qwen4-35b-a3b-…/` vs `…deepseek-r1…/` can be
  compared side by side.

### 4.1 KV quality gate (Q3 — q4_0 vs q8_0)

The live default speed profile (`maxspeed`) runs **q4_0 KV**; KV quantization
is the only numerics change in the stack, so it needs a *measured* A/B gate,
not a waiver (`scripts/eval/quality/kv_quality_gate.sh` + `kv_gate_compare.py`):

**Procedure (one quiet window — each side needs a server restart):**

```bash
# 1. q8_0 side: restart the server on the baseline profile (kv=q8_0), then
LLM_KV=baseline ./scripts/start_server.sh          # in your own terminal
./scripts/eval/quality/kv_quality_gate.sh run q8_0 core
#    -> benchmarks/results/eval/<tag>-kv-q8_0/<stamp>_kv-q8_0_core/
# 2. q4_0 side: restart on maxspeed (kv=q4_0) and run again
./scripts/eval/quality/kv_quality_gate.sh run q4_0 core
# 3. Needle (long-context retrieval, speed harness):
./scripts/eval/speed/benchmark.sh kv-q8_0 --long   # under each server config
# 4. Verdict:
./scripts/eval/quality/kv_quality_gate.sh compare \
    benchmarks/results/eval/<tag>-kv-q4_0/<stamp>_kv-q4_0_core \
    benchmarks/results/eval/<tag>-kv-q8_0/<stamp>_kv-q8_0_core --delta 0.02
```

- `run` preflights the **running server's** `-ctk` value (from its cmdline —
  `/props` does not expose the KV type) and aborts on mismatch, so a bundle
  can never be tagged with a KV type the server did not use.
- `compare` prints per-task/per-metric deltas + stderr and exits 1 when any
  shared metric exceeds `--delta` (default 0.02 absolute; symmetric — a
  suspicious *improvement* fails too). Judge deltas against the printed
  stderr: greedy tasks should show near-zero noise, but Q4 (two models with
  non-reproducible greedy runs) says "small" is not "zero".
- **Fallback if the gate fails:** `q8_0` KV @ 196k + MTP n2 (zero KV-quality
  risk) — i.e. keep `maxspeed`'s speculation but pin `kv: q8_0` in
  `settings.yaml speed_profiles.maxspeed`.

## 5. Environment details

- Venv: `.venv-eval/` (Python 3.11) — `lm-eval[api]` (harness 0.4.14.dev0,
  installed from the `repos/lm-evaluation-harness` clone via
  `uv pip install -e`), `transformers` 5.27.1, `sentencepiece` 0.2.3.
  Recreate with:
  ```bash
  uv venv .venv-eval --python 3.11
  VIRTUAL_ENV=.venv-eval uv pip install -e 'repos/lm-evaluation-harness[api]' \
    transformers sentencepiece
  ```
- Datasets are fetched from HF Hub on first run (gsm8k already cached;
  set `HF_TOKEN` if you hit rate limits).
- `repos/lm-evaluation-harness/` is gitignored (upstream clone, see
  `scripts/clone_reference_repos.sh`); `.venv-eval/` is local-only.
## 6. LiveCodeBench (separate harness, not lm-eval)

LiveCodeBench (Jain et al., 2024 — contamination-controlled competitive
programming problems) is not part of lm-eval, so it runs through its own
upstream harness:

- Clone: `repos/LiveCodeBench/` (added to `scripts/clone_reference_repos.sh`,
  gitignored upstream repo).
- Venv: `.venv-lcb/` (Python 3.11) — `datasets==3.5.0`, `openai`, `pebble`,
  `anthropic<0.26`, `torch` (CPU), and `livecodebench` installed editable with
  `--no-deps` from the clone. Recreate with:
  ```bash
  python3.11 -m venv .venv-lcb
  .venv-lcb/bin/pip install datasets==3.5.0 openai pebble 'anthropic<0.26' torch --index-url https://download.pytorch.org/whl/cpu
  .venv-lcb/bin/pip install -e repos/LiveCodeBench --no-deps
  ```
- Wrapper: `scripts/eval/quality/eval_livecodebench.sh` — talks to the live llama-server
  (`:8080`, alias `coder-primary`) through the OpenAI SDK
  (`OPENAI_BASE_URL=http://127.0.0.1:8080/v1`, `OPENAI_KEY=EMPTY`), generates
  solutions, then executes them against public+private tests with LCB's
  resource-limited executor. Result JSONs are copied to
  `benchmarks/results/livecodebench/<model-tag>/<timestamp>_<mode>_<release>/`.

```bash
scripts/eval/quality/eval_livecodebench.sh smoke                    # 15 problems (pipeline check, ~2 min)
scripts/eval/quality/eval_livecodebench.sh full                     # whole release (release_latest = v1..v6)
scripts/eval/quality/eval_livecodebench.sh full --release_version release_v1   # extra args pass through
```

**Key facts / limitations (validated 2026-12-22):**

- **n=1 only.** The server runs `-np 1` and rejects `n>1` per request, so each
  problem gets a single sample → this is **pass@1 from one sample**, not the
  LCB leaderboard protocol (which uses n up to 10+ for unbiased pass@k
  estimates). Treat numbers as a rough internal signal, not leaderboard-grade.
- `scripts/eval/quality/lcb_local_entry.py` registers the local model in LCB's
  `LanguageModelStore` (upstream only knows cloud models) with `OpenAIChat`
  style → `OpenAIRunner`.
- The runner must execute with CWD = `repos/LiveCodeBench/` (few-shot prompt
  JSONs are loaded via repo-relative paths) — the wrapper handles this.
- Dataset: HF `livecodebench/code_generation_lite` (ungated). First run
  downloads ~4.5 GB for `release_latest` (all releases v1..v6), then cached.
  `--release_version release_v1` is a smaller (1.25 GB) subset for quick checks.
- Generation settings: `--temperature 0.2` (LCB paper default),
  `--max_tokens 2000` (LCB default), `--openai_timeout 600`,
  `--multiprocess 4` HTTP clients (server serializes anyway).
- Test execution: `--timeout 6` s per test, `--num_process_evaluate 8`.
  Generated code is **untrusted** — executed in subprocesses with resource
  limits, but keep the host otherwise idle if you care about isolation.
- Smoke run (release_v1, 15 problems) scored **0.733** (11/15) on
  2026-12-22 — pipeline verified end to end.
- **Full run (release_latest, 1055 problems) completed 2026-12-22 13:10:**
  **pass@1 = 0.5213** (550/1055, single sample @ temp 0.2, ~4 h wall time,
  exc=0). Results:
  `benchmarks/results/livecodebench/coder-primary/20261222T131004_full_release_latest/`
  (also browsable in the dashboard Results tab). Per-problem outcomes and the
  full evaluation detail are in `Scenario.codegeneration_1_0.2_eval_all.json`.

---

## 7. Eval dashboard (GUI)

`scripts/eval/eval_dashboard.py` (+ launcher `scripts/eval/eval_dashboard.sh`) is a
Streamlit app that wraps the CLI harnesses from §1–§6 behind a browser UI:

```bash
./scripts/eval/eval_dashboard.sh            # http://127.0.0.1:8501
DASH_PORT=9000 DASH_BROWSER=1 ./scripts/eval/eval_dashboard.sh
```

The launcher creates `.venv-dash/` (Python 3.11 + `streamlit` + `requests` +
`pyyaml`, gitignored via `.venv-*/`) on first run, then serves the UI headless
on `127.0.0.1`.

**What it does**

- **Sidebar** — shows the live llama-server status on a configurable port
  (default from `settings.yaml server.port`), lists discovered GGUFs
  (`scripts/list_models.sh --json`, incl. registry `search_dirs`), and lets
  you multi-select models and benchmarks: any lm-eval task from §1 (with
  `--limit`; concurrency/timeout default from `settings.yaml eval:`; tokenizer
  blank = the model's registry pairing) and/or LiveCodeBench (smoke/full +
  release picker). GPQA Diamond is excluded (gated dataset), matching §1.
  Auto-switch VRAM/KV defaults come from the registry (`vram_target_gb`,
  `speed_profiles`); a warning flags maxspeed selections for models without
  MTP draft weights (`gguf_info.py --caps`).
- **▶ Queue runs** — jobs are appended to a file-backed queue
  (`/tmp/eval-dashboard/jobs.json`, override `EVAL_DASH_STATE`) and executed
  **sequentially** by a daemon thread inside the Streamlit process. Each job
  delegates to the existing wrappers (`scripts/eval/quality/eval_quality.sh custom`,
  `scripts/eval/quality/eval_livecodebench.sh`) so result layout, tokenizer handling and
  preflight checks stay identical to CLI usage.
- **Runs tab** — live progress bars parsed from each job's log tail
  (tqdm-style `N/M` fractions), log tail view, cancel button, and status
  counters; auto-refreshes every 3 s via `st.fragment`.
- **Results tab** — scans `benchmarks/results/eval/**/results_*.json` and
  `benchmarks/results/livecodebench/*/*/Scenario.*_eval.json` into one
  filterable table (model / benchmark / metric / value / date) with CSV
  download.

**Design notes / caveats**

- One llama-server instance serves ONE model at a time, so evaluating several
  models requires server switches. That is **opt-in** ("Auto-switch server
  between models" checkbox): the dashboard SIGTERMs the running server, waits
  for VRAM release, then launches `scripts/start_server.sh` with
  `LLM_MODEL`/`LLM_VRAM`/`LLM_KV`/`LLM_CTX` and health-polls `/v1/models`
  (up to 25 min). It **interrupts any in-flight requests** — don't enable it
  while other evals are using the server. Without it, models that aren't
  currently served are skipped with a warning.
- Job state survives UI reloads; on app restart, jobs left `running` are
  reconciled to `failed` and orphaned process groups are killed.
- Logs live in `/tmp/eval-dashboard/logs/<job-id>.log`.