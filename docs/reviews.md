<!-- docs/reviews.md -->
# Repository Review — Public-Release Readiness, Accuracy, Inference & Generalization

> **Review date:** 2026-12-30 (replaces the 2026-12-29 review in full)
> **Scope:** full-repo review of `local-llm` — scripts, YAML config layer,
> research docs, performance records, eval results, tests, git state, and a
> documentation consistency/staleness audit (details/ series, guides,
> `.clinerules/`, orphaned files).
> **Goal:** finalize the repo for public release; assess inference/accuracy
> headroom, documentation quality, generalization to future models/settings,
> and configuration organization.
> **Note on concurrent work:** a second agent is actively refactoring parts of
> this repo (the YAML config layer — `configs/*.yaml`, `scripts/yconf.py`,
> launcher/download/bench integration — is uncommitted and in flux). Findings
> below are written at the policy/architecture level so they stay valid after
> that refactor lands; files it is touching are marked *(in flux)*.

---

## 0. Status update (2026-12-30, post-review remediation)

Work rounds landed as commits `6ecdeb9` → `37c01a1` → `5da62d5` → `b4b72e3`
→ `e7fb467` → `68689b8` → `d0adbac` → `20d92c9` on top of baseline `8700ad4`.
The findings below are kept verbatim as the historical record; this section is
the authoritative status.

| Item | Status | Detail |
|---|---|---|
| **Q1** AIME25 = 0.0 | **FIXED — verified live 2/2** | Four root causes, all fixed: (1) lm-eval `max_length=2048` emptying prompts (`6ecdeb9`, `eval.max_length: 65536`); (2) packaged `until` list tuned for Llama (`6ecdeb9`, task override `scripts/eval/quality/tasks/aime25.yaml`); (3) patched server rejects token-ID-array prompts (`e7fb467`, `tokenized_requests=False`); (4) bare completion prompt never entering chat/thinking format → 133-answer runaway generations (`68689b8`, chat-structured `doc_to_text`). Verification run `20261230T092643`: both samples single-problem, full reasoning, `\boxed{}` answers, clean stop. |
| **Q2** IFEval low | **User re-run pending** | Owner re-running IFEval to confirm; no code change made. |
| **Q3** KV quality gate | **Tooling complete; A/B run pending owner window** | `kv_quality_gate.sh` (run with KV-tag preflight) + `kv_gate_compare.py` (threshold verdict) + procedure `docs/EVALUATION.md` §4.1 (`b4b72e3`). The actual q8_0-vs-q4_0 comparison needs server restarts — deferred to the owner's quiet window. Fallback if gate fails: q8_0 KV @ 196k + MTP n2. |
| **Q4–Q6, §4 speed items** | **Out of scope (owner decision)** | Explicitly deferred: "not real improvements" / not accuracy blockers. |
| **G1** eval tokenizer | **FIXED** (`37c01a1`) | Registry `tokenizer:` pairing → auto-download → fail loudly; resolved from the *served* GGUF path via `/props`, never a silent default. |
| **G2** hardcoded aliases | **FIXED** (`37c01a1`) | `gguf_info.py` registry-first lookup (stdlib-only degradation); historical aliases kept in `models.yaml` for benchmark-tag comparability. |
| **G3** Ampere-only install | **FIXED** (`5da62d5`) | CUDA arch auto-detected from `nvidia-smi compute_cap`; overrides `LLM_CUDA_ARCH` / `CMAKE_CUDA_ARCHITECTURES`. |
| **G4** 256k-everywhere ctx | **PARTIAL** | Per-model `default_ctx` now possible in `models.yaml` (registry); the reference-machine 256k default remains in `settings.yaml` by design. |
| **G5** systemd bypasses config | **FIXED** (`5da62d5`) | `configs/local-llm.service` is now a launcher-based template (execs `start_server.sh`, `Environment=LLM_*`); `service_manager.sh` gained `render`/`uninstall` (placeholder rendering verified with `systemd-analyze verify`). |
| **G6** dashboard config-blind | **FIXED** (`5da62d5`) | Dashboard imports `yconf` (port/VRAM/profile/eval defaults); KV selectbox from `speed_profiles`; MTP options capability-gated via `gguf_info.py --caps`; `pyyaml` added to `.venv-dash`. |
| **G7** misc nits | **Deferred** | Not in the approved round scope. |
| **C1–C5** config organization | **DONE** (`37c01a1`) | Generic `shell_settings()` leaf-walker with section-prefix map; model-dependent params in `models.yaml` (alias/default_speed/vram_target_gb/tokenizer/search_dirs/downloads), model-independent in `settings.yaml`; per-model model paths (HDD/SSD freedom) via `search_dirs` + `model_search_roots()`; `yconf validate` for schema hardening. |
| **R1** no LICENSE | **OPEN — owner decision** | License choice (MIT vs Apache-2.0) + attribution story for `patches/` and `.clinerules/` provenance. Top remaining release blocker. |
| **R2** malformed tables | **FIXED** (`20d92c9`) | README model table + EVALUATION frontier rows; repo-wide scan now reports zero cell-count mismatches. |
| **R3** version story | **Deferred (docs pass)** | Docs still say b13185; live engine is the patched b13792-src build (reports `b0-unknown`). Needs one canonical statement + provenance fix for the tarball build. |
| **R4** stale behavior claims | **PARTIAL** | `details/01` download_hf.py ref fixed (`d0adbac`); `details/13`'s "YAML configs committed" claim is now true (baseline). Vision-default, download-menu numbers, Layer-A-claims, OOM-retry phantom, `details/10` resolution order: still open — docs pass. |
| **R5** uncommitted work + dead artifacts | **RESOLVED** | Config layer committed at baseline `8700ad4` + rounds. The failed-run `stdout.log`-only dirs are untracked (gitignored via `*.log`) and will not publish; they remain on disk only. |
| **R6** machine values in policy files | **PARTIAL** | Service template placeholders fixed via G5; per-model `vram_target_gb` overrides added. `settings.yaml` still carries `gpu_label`/`system_ram_gb`/`default_target_gb: 24` — auto-detect or config.env move still open. |
| **D1–D6, H1** docs strategy / CI | **Deferred** | Not in the approved round scope. |

**Integration review (2026-12-30):** bash/py syntax clean repo-wide; every
`yconf` subcommand and `YCONF_*` variable referenced by scripts is emitted;
registry lookup verified with realistic path/name/alias inputs; dashboard
deps resolve in `.venv-dash`; zero broken relative links and zero table
mismatches across all markdown; 41 tests pass. The live llama-server
(PID 2580094) and the owner's dashboard (:8501) were never touched.

**Remaining before public release:** R1 (LICENSE — owner decision), then the
deferred docs pass (R3 version story, R4 stale claims, D-section), optionally
R6 auto-detect, Q2 IFEval re-run, and the Q3 A/B in a quiet window.

---

## 1. Overall verdict

The repo has moved decisively in the right direction since the last review.
The three structural recommendations from 2026-12-29 have **landed**:

- **Layer A (capability gating)** — `gguf_info.py --caps` probes GGUF tensor
  directories for MTP/nextn weights; the `IS_QWEN4` name heuristic is gone.
  Speed modes are now offered by detected capability, not filename.
- **Layer C (model registry)** — `configs/models.yaml` + `configs/settings.yaml`
  read through `scripts/yconf.py` replace per-model env heuristics with a real
  registry: default ctx, shared-mmproj search, DFlash attachment, download
  recipes. Adding a model is now a YAML edit, not a code edit.
- **Harness trust fixes** — `benchmark_all.sh` mtp mode now uses the *same*
  maxspeed profile as the launcher (the ubatch 256-vs-512 drift is gone);
  `test_gpu_fit.sh` is discovery-driven (hardcoded roster removed);
  `eval_livecodebench.sh` has an `LLM_SLOTS` preflight for multi-sample runs;
  the README run table regained its Hash-stable column; `xx*.mmd` scratch
  files and the autocomplete sidecar/continue-config are deleted.

Test suite is green (17 tests: yconf bridge, GGUF discovery, launcher arg
construction). The engineering discipline — greedy-hash guardrails, numbered
failure memory, "benchmark every claim" — remains the repo's biggest asset.

**The main gap for public release is not engineering — it's release
packaging:** no LICENSE, a handful of broken/stale doc claims that undercut
credibility on first contact, machine-specific values sitting in files that
claim to be machine-independent, and a few eval-validity bugs (AIME25 = 0.0,
low IFEval, failed multi-model eval artifacts) that would embarrass the repo
if a reader digs into `benchmarks/results/`.

---

## 2. Release blockers (must-fix before publishing)

### R1. No LICENSE file — **top blocker**
The repo contains adapted third-party content (`.clinerules/` derived from
community sources, a llama.cpp patch, curated catalogs) and original scripts.
Without a license, "public release" legally means *all rights reserved* —
nobody can fork, and the attribution story in `docs/RESOURCES.md` has no
legal frame. Add a `LICENSE` (MIT or Apache-2.0 matches the referenced
upstreams; note `patches/` and `.clinerules/` provenance either way).

### R2. Malformed Markdown tables (README + EVALUATION.md)
- `README.md` §5 "Models (Hugging Face)": the first two rows have **4 cells
  under a 3-column header** (empty leading `Resource` cell shifts every column
  — Link renders under "Resource", the URL under "Link", etc.).
- `docs/EVALUATION.md` §1: the two "Frontier math/knowledge" rows have the
  same 5-cells-under-4-columns problem.
Both render broken on GitHub. Fix the row cell counts.

### R3. Version story is inconsistent (b13185 docs vs b13792 reality)
Verified on the testbed (2026-12-30): `~/.local/bin/llama-server` symlinks to
`~/local-llm-bin/llama.cpp-builds/b13792-src/build/bin/llama-server` — a
**source build of b13792 with the F-002 patch applied** — while the old
`~/local-llm-bin/llama.cpp` checkout (commit `62e9a6c56` = **b13185**, also
patched) sits beside it, and `llama.cpp-builds/b13792/` holds official CUDA
12.8 prebuilt binaries. `scripts/start_server.sh`'s header correctly says
b13792, but every tracked doc still says **b13185**: README §4,
GETTING_STARTED step 3, FULL_SETUP_GUIDE §4, `docs/details/README.md`
(glossary), `details/01`, `details/03` ("Your system pins b13185, commit
62e9a6c56"), `details/12` (diagram), and both `recommended-repos*` triage
docs. `patches/README.md` claims base commit `62e9a6c56` (~b13185) — the
patch applies to both builds, but the doc should say which build the repo
currently targets. (The `docs/performance/*` mentions are dated historical
records and are fine as such.) Two extra wrinkles:
- The b13792 source build reports `version 1.2.0-dev (build 0, commit
  unknown)` — it was built from a tarball without git metadata, which
  breaks the repo's own "record build version with every run" convention.
  Build from a git clone (or record the tarball's commit) so bench JSONs
  carry a real provenance string.
- A public reader cannot tell which build the repo ships/needs. Pick one
  canonical statement (recommend: "developed/validated on bXXXX; works on
  any build with arch support for your model — see install script").

### R4. Stale behavior claims that contradict the code
Top credibility items (fix in the docs pass):
- **Vision default flipped:** `settings.yaml` enables projector auto-attach by
  default (`vision.enabled_by_default: true`; `LLM_VISION=0` opts out), but
  README quick-start/features, GETTING_STARTED steps 5/9, FULL_SETUP_GUIDE §1
  ("Text-only remains the default; opt in with `LLM_VISION=1`") and
  DAILY_WORKFLOW all still describe vision as opt-in via `LLM_VISION=1`.
- **Download menu numbers:** GETTING_STARTED step 4 and FULL_SETUP_GUIDE §5
  list 6 menu options; `models.yaml` now has 7 (Muse-Glimmer-30B added), and
  the `all` bundle excludes both IQ3_S and Muse-Glimmer. Numbers in prose
  rot fastest — prefer recipe ids or "see `download_models.sh --list`".
- **GETTING_STARTED step 5** says the launcher "reports the health check as
  OK" — the launcher no longer post-checks health (foreground `tee` launch;
  the old monitor mode was removed). It also prompts in a different order
  now (model → ctx → speed mode → VRAM).
- **README repo layout** says `configs/` holds "systemd unit template +
  backup client config" — continue-config is deleted and the YAML configs
  aren't mentioned; `docs/details/` is missing from the layout tree entirely
  (see D1).
- **"Layer A is planned" claims are everywhere** even though it landed:
  `details/12` ("speed mode per IS_QWEN4 until Layer A lands"), `details/07`
  ("gated on a Qwen4 name heuristic"), `details/08` ("the mode that *will*
  become the default for non-MTP models once Layer A lands" — ngram is
  already universally selectable), and `SPEED_MODES_AND_AUTOMATION.md`
  §2/§4/§5 (IS_QWEN4 diagram, "Qwen4-specific gates" table, Layer A as
  future work, plus a reference to an `LLM_SPEED=auto` env var that doesn't
  exist — the mode knob is `LLM_KV`).
- **Phantom "OOM auto-retry":** `SPEED_MODES_AND_AUTOMATION.md` (diagram +
  §4 "✅ already"), `details/12` (twice) and `details/README.md` (doc-10
  key terms) all claim the launcher retries on OOM by dropping `-ngl`. It
  doesn't: `start_server.sh` launches once, prints matched failure lines,
  and *deliberately* doesn't retry pinned partial/CPU targets. Either
  implement the retry or delete every claim of it.
- **`details/10` config-resolution section is wrong:** it documents
  "env var → `config.env` → script default" and an `LLM_CTX` line in
  `config.env`; resolution is now **env → YAML (`configs/*.yaml` via
  `yconf.py`) → built-in default**, and `config.env` holds only machine
  paths. Its env-var reference also lists 3 knobs while the launcher honors
  ~12 (`LLM_KV`, `LLM_SLOTS`, `LLM_DFLASH`, `LLM_VISION`, `LLM_MMPROJ`,
  `LLM_MTP_*`, `LLM_NGRAM_*`, `LLM_DRY_RUN`, `LLM_VRAM_WAIT`, …).
- **`details/13` says both YAML files "are committed to git"** — they (and
  `yconf.py`, doc 13 itself) are untracked. Commit before publishing or the
  statement ships false.

Additional stale claims (input for the docs upgrade pass, not blockers):

| Where | Stale claim | Current state |
|---|---|---|
| `details/01` | points to `scripts/download_hf.py` | script is `download_models.sh` |
| `details/01` | Kimi-K3 alias collision "known issue" | impossible — `alias_for()` only special-cases 3 roster models, else filename stem |
| `details/01`, `SPEED_MODES` | unknown block count → "99 layers fallback" | launcher now **errors** on hybrid targets without block count (`LLM_NGL=auto` escape) |
| `details/10` | "Empty ctx → model-dependent default"; "0 = CPU-only"; "21–24 = full offload `-ngl 99`" | blank → 256k for every model; ≤2 GB = CPU-only; full-card target = `-ngl auto --fit on`. (The launcher's own echo "ctx determined by GPU offload" is stale too — fix both.) |
| `details/03` | "Server log: `~/llama-server-mtp.log`" | log filename is per speed profile (`llama-server{,-mtp,-ngram}.log`) |
| `details/09` | shared projector "only for the Qwen4 family" | registry-driven (`vision_shared_dir: true` on the entry) |
| `details/03,06,07,11,12` | cite `memory-bank/…` | gitignored dir — public readers get dangling references |
| `eval_quality.sh` usage header | frontier tier includes gpqa_diamond | `TIER_FRONTIER` deliberately excludes it (gated dataset) — comment is stale |
| `docs/RESOURCES.md` | roster predates Muse-Glimmer; "FA_ALL_QUANTS=ON" unverified for b13792 | refresh or verify |

### R5. Uncommitted work + failed eval artifacts in `benchmarks/results/`
- The entire YAML config layer (16 modified files + 5 untracked) is
  uncommitted. Commit it before anything else drifts or the concurrent
  refactor collides with it.
- `benchmarks/results/eval/{deepseek-r1-distill-qwen-32b,
  qwen2.5-coder-1.5b-instruct-q8_0}/…` contain **only stdout.log with HTTP
  400 tracebacks** (runs died at 0/26973), and the `qwen3.8-27b` run's log
  stops at 68% after ~19 h. These are committed dead artifacts: either
  complete the runs or delete the logs (they cost GPU-hours and prove
  nothing). Diagnose the 400s first — likely model-id/alias mismatch or
  ctx-overflow rejection against those servers; the wrapper docs claim "any
  string works" for `EVAL_MODEL`, which the 400s contradict.

### R6. Machine-specific values in "machine-independent" files
`configs/settings.yaml` is documented as machine-independent policy, yet
carries `gpu_label: "RTX 3090 Ti"`, `system_ram_gb: 64`,
`default_target_gb: 24`, `autofit_min_target_gb: 21`. A 16 GB-card user who
presses Enter gets a 24 GB target. Either move these to `config.env`
(machine state) or auto-detect (nvidia-smi VRAM, `/proc/meminfo` RAM) with
the YAML values as fallback. `configs/local-llm.service` containing literal
`/home/masud/...` paths is documented as a template, but ship it with
`<PLACEHOLDER>`-style paths or a generate-from-config.env step so a fresh
clone can't accidentally install the maintainer's paths.

---

## 3. Accuracy & evaluation validity

### Q1. AIME25 = 0.0 is still broken (carried, still OPEN)
The 2026-12-22 frontier run scored **0/30** again. The stdout log shows the
likely causes:
- `gen_kwargs.until` = `['Question:', '</s>', '##', '<|eot_id|>']` — Llama-
  style stop tokens; Qwen4's stop token (`<|im_end|>`-class) is missing, and
  `##`/`<|eot_id|>` are meaningless here.
- Repeated `contexts exceeded (max length: 2047) … left truncated` warnings —
  prompts are being cut, possibly mid-question.
- Qwen4 is a thinking model: without a chat template on `/v1/completions`,
  generation format (and answer placement) is unconstrained, so the exact-
  match extractor may never find a final answer.
**Action:** re-run `aime25 --limit 5 --log_samples` and inspect generations;
fix via task gen_kwargs (correct `until`, adequate `max_gen_toks`) or switch
frontier tasks to `local-chat-completions` with the model's chat template.
A broken benchmark in a repo that preaches "benchmark every claim" is a
credibility bug, not just a missing number.

### Q2. IFEval 0.403 prompt-level-strict looks suspiciously low (new)
Qwen4-class models publish IFEval in the ~0.7+ range; 0.40 suggests the same
template/format issue as Q1 (raw completion prompts + thinking-mode output
polluting the strict matcher). Verify with `--log_samples` before quoting the
number anywhere. If thinking output is the cause, document that frontier-tier
scores for this model class are *format-limited*, not capability-limited.

### Q3. The q4_0 KV quality gate is still unclosed (carried, TOP accuracy priority)
The live default profile (`maxspeed`) uses q4_0 KV; the only numerics change
in the whole stack was "user-waived" and never A/B measured (research doc
session-2 gate: needle + code eval, q4_0 vs q8_0). The 2026-12-20 `core` run
(humaneval 0.841 / humaneval_plus 0.780 / mbpp 0.582 / gsm8k 0.873) was run
*on* q4_0 but has no q8_0 counterpart to compare against — a number without
a baseline is not a gate. One quiet window: `eval_quality.sh core` under
q8_0 vs the saved q4_0 run + `bench_llm.py --long` needle. Fallback remains
q8_0 KV @ 196k + MTP n2 (zero KV-quality risk).

### Q4. Two non-reproducible greedy runs (carried, OPEN)
`deepseek-r1-distill` and `coder-1.5b` still show Hash-stable: **no** in the
README table; the investigation flagged in PROGRESS.md is still open. Greedy
hash-equality is the backbone of every guardrail in this repo — if greedy
decoding doesn't reproduce on some models, the gate can't distinguish drift
from noise elsewhere. Likely harness-side (reasoning-content capture, F-003
sibling) but it needs an answer, not a footnote.

### Q5. LiveCodeBench multi-sample is now *possible* — use it
The `LLM_SLOTS` preflight guard landed, so `LCB_N=4` works if the server runs
`LLM_SLOTS=4`. Single-sample @ temp 0.2 is too noisy to detect small KV-quant
regressions (Q3's gate needs this). Note the cost: slots split the ctx
(~ctx/N each), so pair multi-sample runs with a reduced `LLM_CTX`.

### Q6. Speed bench coverage gaps (small, cheap)
- `benchmark_all.sh` supports `baseline|mtp` but not `ngram` — the third
  profile can't be benchmarked through the batch runner (only via
  `benchmark.sh` against a manually started server).
- Decode speed rests on **one** prompt per workload (`short_greedy`,
  `code_greedy`). The repo's own thc1006 lesson (9.4 pp noise) argues for a
  `--repeats N` (or 3-prompt decode suite) before trusting ±5% deltas — which
  is exactly the resolution needed for clock-lock (+~5%) and
  `LLAMA_MOE_CACHE_IN_GRAPH` verdicts.
- The `--long` needle workload is opt-in; make it part of the default gate
  for any KV/spec change (F-002's lesson: short greedy benches missed a
  deep-context crash).

---

## 4. Inference-speed improvements (ranked)

The research correctly concluded single-stream latency is largely physical
(~6% HBM bandwidth at batch-1, #34485). What remains, in order:

| # | Lever | Expected gain | Status / action |
|---|---|---|---|
| S1 | **Clock lock** `sudo nvidia-smi -lgc 2130 2130` | +~5% | Identified in research, **still not scripted anywhere**. 10-minute change: a `scripts/lock_clocks.sh` with a cleanup trap + a DAILY_WORKFLOW note. Needs Q6's repeat-capable bench to verify at all. |
| S2 | **llama.cpp upgrade path (Layer B)** | fixes F-002 class issues, +3–4% kernel fusions, unlocks newer archs | **Already happened informally on this machine**: `llama.cpp-builds/bXXXX/` side-by-side dirs + symlink re-point (b13792 is live). Formalize it as `scripts/upgrade_llama_cpp.sh` per the `docs/SPEED_MODES_AND_AUTOMATION.md` design (smoke test, rollback, keep N builds) and document the layout. Note the F-002 patch is *still applied* on the b13792 build — check whether upstream fixed draft-ctx inheritance there before assuming the patch is still load-bearing. |
| S3 | **`LLAMA_MOE_CACHE_IN_GRAPH=1` guarded test** | unquantified | One quiet window with the hash harness (hashes match + t/s up = win). Still pending. |
| S4 | **Context right-sizing** | small speed gain + VRAM headroom | 256k default is over-provisioned for the measured 63k–153k working range. See G4 below for making the *default* adaptive rather than hard-coding a smaller number. |
| S5 | ngram small-draft tuning (n-max 8–16) | marginal for code/short work | Repo's own data says huge drafts are net-negative; low priority, but see Q6 (no batch-runner support) if revisited. |
| S6 | **PLE / n-gram embeddings (engram file)** | quality win, no speed cost | Research lead #3 from pass 2 — verify engram availability for the Qwen4 GGUFs, test via the quality suite, adopt if it holds. Still unlanded. |

**Generalized framing for the public:** the repo's honest conclusion —
"single-stream decode on this class is latency-bound; the wins are
speculation, concurrency, and toolchain currency" — is itself a valuable
public artifact. Keep the evidence chain (FAILURES.md, PROGRESS.md) intact
when packaging; it's what separates this from another hype repo.

---

## 5. Generalization for future models & settings

What generalizes **today** (verified in code): discovery (any GGUF on disk),
MTP capability probe (tensor names, any model), ngram mode (any model),
registry-driven per-model ctx/vision/DFlash, download recipes, VRAM modes,
benchmark/eval tooling (OpenAI-API-level, model-agnostic).

Remaining gaps, ranked by how much they'd bite a new user/model:

### G1. Eval tokenizer is hardwired to Qwen4 (high impact)
`eval_quality.sh` defaults `EVAL_TOKENIZER` to
`MODEL_DIR/tokenizers/Qwen4-35B-A3B/tokenizer-compat` and auto-downloads it
from `Qwen/Qwen4-35B-A3B` — for *every* model. Evaluating DeepSeek-R1 or
Muse-Glimmer with the default silently uses the wrong tokenizer (or fails).
**Fix:** put a `tokenizer:` field (HF repo + subpath, or local dir) in each
`models.yaml` registry entry and resolve it there; keep `EVAL_TOKENIZER` as
the override. Same for `eval_livecodebench.sh` (its `LCB_MODEL` default is
fine, but the model↔tokenizer pairing should come from the registry too).

### G2. `alias_for()` still hardcodes three roster aliases (medium)
`gguf_info.py` returns hand-picked aliases for qwen4/deepseek/qwen2.5-coder
and filename-stem for everything else — the last hardcoded roster in a repo
that advertises "no hardcoded roster". The registry (`models.yaml`) is the
natural home: an `alias:` field per entry with the current behavior as
fallback. (Keep the historical aliases so saved benchmark tags stay
comparable.)

### G3. Install script is Ampere-only (medium-high for other users)
`install_llama_cpp.sh` hardcodes `-DCMAKE_CUDA_ARCHITECTURES="86"` and
`env.sh` prefers `/usr/local/cuda-11.8`. RTX 40 (sm_89), H100 (sm_90), and
AMD/Apple users get a broken or slow build silently. **Fix:** accept
`LLM_CUDA_ARCH` / `CMAKE_CUDA_ARCHITECTURES` env override, or auto-detect
from `nvidia-smi --query-gpu=compute_cap`; document the arch table (GETTING
_STARTED's manual appendix already has it — move it into the script's help).

### G4. The 256k-everywhere ctx policy is a reference-machine policy (medium)
`defaults.ctx_tokens: 262144` "for every model, regardless of offload mode"
plus `note_ctx_tokens: 262144` means the over-cap note **never fires** at
default, and a 16 GB / 32 GB-RAM user's first launch OOMs at load with no
warning. The registry already supports per-model `default_ctx` — use it:
set conservative defaults for big-KV models (32B dense, Muse-Glimmer) and
keep 256k only where measured (Qwen4 hybrid). Alternatively make the launcher
estimate KV at the requested ctx against free VRAM and *warn* (not clamp —
the warn-and-pass-through policy is right) before launching. Either way, the
public docs should carry a "smaller card" recipe.

### G5. systemd template bypasses the whole config layer (medium)
`configs/local-llm.service` runs raw `llama-server` with literal flags — no
YAML config, no speed profiles, no discovery, no VRAM-free wait, and it
pins a model file that may not exist on a fresh clone. Since `start_server.sh`
is fully non-interactive when `LLM_MODEL`/`LLM_VRAM`/`LLM_CTX`/`LLM_KV` are
set, a unit that execs the launcher with env (or a small generator that
renders the unit from `config.env` + `settings.yaml`) would make the service
path first-class instead of a drift-prone snapshot. (Keep `Restart=on-failure`
and consider the health-check/watchdog idea from the previous review — still
open, still worth it for day-2 ops.)

### G6. Dashboard doesn't read the config layer (low-medium)
`eval_dashboard.py` hardcodes port 8080, VRAM 22, "KV mode (Qwen4 only)"
selectbox. It should pull `server.port`, `vram.default_target_gb`, and the
speed profiles from `yconf.py` like everything else — and the KV selectbox
should list the profiles that exist in `settings.yaml` (capability-gated per
selected model via `gguf_info.py --caps`, which the dashboard can call per
discovered GGUF).

### G7. Misc generalization nits
- `switch_mtp.sh` hardcodes `LLM_MODEL=Qwen4` — parameterize or fold into the
  launcher (its patch-ensure + rebuild logic is still useful).
- `try_context_1m.sh` references a dead `LLM_MONITOR` env var and launches
  the server **detached** (`setsid nohup`), contradicting both the foreground
  policy and `AGENTS.md`. Delete it or move it to an experiments note.
- `benchmark.sh` / `test_server.sh` hardcode `127.0.0.1:8080` instead of
  `server.port` from YAML (the bench section exists; they just don't read
  it).
- Non-MTP models get **no interactive speed menu** — ngram (which works on
  any model) is only reachable via `LLM_KV=ngram`. Showing the menu with
  MTP options filtered out would surface a real capability for free.
- If a model ever ships both MTP tensors and a DFlash companion, the launcher
  can emit two `--spec-type` flags (maxspeed args + `--spec-type
  draft-dflash`); last-one-wins is not a designed behavior. Guard: skip DFlash
  attach when an MTP profile is active (or vice versa) with a warning.

---

## 6. Configuration organization — assessment

The YAML layer (`settings.yaml` + `models.yaml` + `yconf.py` bridge) is the
right call and well-executed: single source of truth, env-override precedence
preserved, `validate` subcommand, shell-eval bridge with `shlex` quoting,
regression tests, and a dedicated doc (`details/13`). Precedence
(env → YAML → script default) is consistent everywhere I checked.

Improvements, in order of value:

### C1. `shell_settings()` hardcodes the key list — the emitter should be generic
Adding a key to `settings.yaml` currently requires editing `yconf.py` too,
which quietly contradicts the "edit YAML, no script changes" promise. Emit
assignments for *all* leaf keys (dotted path → `YCONF_<PATH>` upper-snake)
and keep hand-written emitters only where custom formatting is needed.
~20 lines, removes a whole class of drift.

### C2. Finish Layer C inside the existing registry, not new files
`docs/SPEED_MODES_AND_AUTOMATION.md` still proposes `configs/models/<id>.env`
per-model files — that plan predates the registry and would fragment config
again. Extend `models.yaml` entries instead: `kv:` / `spec_args:` overrides
per model (or per speed profile), `tokenizer:` (G1), `alias:` (G2),
`min_llama_build:` (arch-support gate, see G3/S2). One file, one schema,
`validate` already has a place to check it.

### C3. Split policy from machine state explicitly
`settings.yaml` header says machine-independent; `gpu_label`/`system_ram_gb`/
VRAM targets say otherwise (R6). Decide the boundary in writing:
`config.env` = paths + hardware identity; `settings.yaml` = behavior policy;
anything derivable (VRAM total, RAM total) = auto-detected. A short table in
`details/13` would settle it for contributors.

### C4. Schema hardening
`yconf.py validate` checks required top-level keys, profile keys, download
ids/bundles. Add: type checks (ints for ports/ctx/GB values), `match:` pattern
collision warning (first-match-wins makes ordering load-bearing — a too-
generic pattern like `"qwen"` silently shadowing a specific entry deserves a
warning), and a `--strict` mode for CI. Also consider rejecting duplicate
`models:` ids (downloads already checked).

### C5. `bench:` section could carry the eval defaults too
`eval_quality.sh` / `eval_livecodebench.sh` / dashboard all hardcode 8080 +
concurrency 2 + timeout 900. A single `eval:` section in `settings.yaml`
(port, concurrency, timeout, cache-ack policy) would complete the config
story and let the cache-protection guards key off "is this the live port"
consistently (today each script re-implements the guard with its own env
var: `BENCH_ACK_*`, `EVAL_ACK_*`, `LCB_ACK_*` — fine, but one shared helper
would be cleaner).

---

## 7. Documentation strategy

(The stale-content inventory in §2 R3/R4 covers the *facts*; this section is
about *structure*, since the content pass is planned separately.)

### D1. The best doc set is orphaned — the public entry points don't reach it
`docs/details/` (13-file Building Blocks series) is the newest and arguably
highest-quality documentation in the repo, and **its own index
(`docs/details/README.md`) is linked from nothing**: the README docs table
and layout tree never mention `docs/details/` at all (the only trace is the
hero GIF that happens to live in its assets folder). Same for
`docs/SPEED_MODES_AND_AUTOMATION.md`, `docs/reviews.md`,
`docs/SETUP_GUIDE_ARCHIVE.md`, and both `recommended-repos*` triage docs —
all orphaned (reachable only from gitignored `memory-bank/` or each other).
**Fix first:** add `docs/details/` to the README docs table + layout tree,
and decide the fate of the four orphaned files (keep labeled, or drop).
Naming is also inconsistent (`UPPER_SNAKE` vs kebab-case vs `NN-kebab`) —
cosmetic, normalize only if touching the tree.

### D2. Consolidate the three-way speed-modes overlap
`docs/SPEED_MODES_AND_AUTOMATION.md`, `details/10`, and `details/12` carry
near-duplicate speed-mode tables, launch-pipeline diagrams, and
generalization-status tables (stale in the same ways). The maxspeed flag
bundle alone is restated in **four** places (SPEED_MODES §1, details/06 §7,
details/07 §6, details/10) — the ubatch 256→512 drift is the proof this
doesn't scale. Recommendation: make `details/10` the single "how modes work
now" source (with flags single-sourced from `settings.yaml`/doc 13 and
linked, not restated); shrink SPEED_MODES to a forward-looking roadmap
(Layer B only — Layer A is done, Layer C is superseded by the registry) or
fold it into `details/12`. Its "Layer B unlocks 4 dead models" claim is also
moot on b13792 (new archs already load).

### D3. Triage reader-path vs internal-memory docs
For a public repo, decide what a *reader* needs vs what is *internal memory*:

- **Reader path (keep, polish):** README → GETTING_STARTED → FULL_SETUP_GUIDE
  → DAILY_WORKFLOW → MODEL_SELECTION_MATRIX → docs/details/ (concept series)
  → docs/EVALUATION.md → docs/performance/ (evidence).
- **Internal/research artifacts (mark or move):** RESEARCH_INFERENCE_SPEEDUPS.md
  is genuinely interesting but is a working log with self-refuted verdicts
  interleaved — keep it, but add a "this is a research log; conclusions are
  in §Synthesis and docs/performance/" banner. Same treatment for the two
  triage docs (dated, overlapping each other, one cites a gitignored CSV),
  `docs/performance/reports/`, and `docs/SETUP_GUIDE_ARCHIVE.md` (its banner
  should say *what superseded it*). Consider a `docs/internal/` folder or an
  "Archive & working notes" section in the README doc table so the public
  path is obvious.
- **Drop from the public tree:** `docs/agent-toolkit.md` is the maintainer's
  personal Cline/MCP environment journal (and references a
  `.clinerules/skills/searching-sourcegraph` skill that doesn't exist).
  `docs/reviews.md` (this file) should ship clearly labeled as a dated
  point-in-time review record — the repo's "never hide failures" philosophy
  supports keeping it, but mark it as such so readers don't treat it as
  current status.

### D4. `.clinerules/` + release-packaging hygiene
- `.clinerules/` top-level files are clean of secrets/personal paths, but
  carry workspace residue to generalize if they ship as a deliverable:
  `general-development-rules.md` ("in **this workspace**" /tmp-log
  workaround), `context-budget.md` (checkpoints point at gitignored
  `memory-bank/`), `first-principles.md` (cites gitignored
  `repos/cline-rules`). Also state which Cline version the ruleset was
  validated against — it references `cline_mcp_settings.json` paths and MCP
  server counts that drift.
- `memory-bank/` is correctly gitignored — but build the release from a
  **git archive/checkout**, never a working-tree copy (memory-bank,
  `config.env`, `.venv-*/` all exist locally).
- Remove the tracked-doc citations of `memory-bank/` (see R4 table) so
  public readers aren't pointed at a directory that won't exist.

### D5. Cross-reference hygiene
`docs/details/README.md` links `../SPEED_MODES_AND_AUTOMATION.md`; several
docs link `docs/performance/` relatively — fine. But when the concurrent
refactor renames/moves scripts, run a link check; a tiny
`scripts/check_docs_links.sh` (grep for `](path)` and stat the targets)
would keep this honest. Same for referenced env vars and script names:
`LLM_MONITOR` in `try_context_1m.sh` and `download_hf.py` in `details/01`
are exactly the kind of dead references such a checker would catch.

### D6. One "current state" dashboard, generated not hand-written
The repo already generates the benchmark table from CSV — extend that
discipline: a small "repo status" block (engine build, live config, model
roster, last eval scores) generated from `configs/` + `benchmarks/results/`
would kill the b13185-vs-b13792 class of drift permanently.
`docs/performance/README.md`'s hand-written status (with a live PID!) is
the anti-pattern; date-stamp or generate it.

---

## 8. Repo hygiene & release engineering

### H1. CI: none today — add a minimal one
`.github/` doesn't exist. For this repo, a ~30-line workflow buys a lot:
`python3 -m unittest discover tests` + `python3 scripts/yconf.py validate` +
`shellcheck scripts/*.sh` + `python3 scripts/update_readme_benchmarks.py
--check` (README table stays in sync) + a `bash -n` pass. That's the repo's
own conventions, enforced.

### H2. Tests: good base, three cheap additions
17 tests pass. Add: (a) `gguf_info.detect_caps` test with a synthetic
GGUF containing `blk.N.mtp`-style tensors (the capability probe is now
load-bearing and untested); (b) a `benchmark_all.sh --all --dry-run` smoke
against a fake MODEL_DIR (the launcher tests prove the pattern works);
(c) a yconf test that every `settings.yaml` leaf is emitted by `shell
settings` (would have caught C1's class of drift immediately).

### H3. Commit discipline
Commit the YAML layer (R5) as its own well-scoped commit(s); the repo's
history is otherwise clean and conventional. Before pushing public:
`git log` review for personal paths/notes (none found in committed files
today — `configs/local-llm.service` is the only `/home/masud` leak and it's
a documented template, but R6 says make it explicit).

### H4. `benchmarks/results/` (12 MB) is fine to keep
It's the evidence layer and the repo's differentiator. Just prune the failed
eval artifacts (R5) and consider a one-paragraph "what's in here" note at the
top of the directory or in EVALUATION.md.

### H5. Small stuff
- `assets/hero.svg` is referenced only by memory-bank (gitignored) — README
  uses the GIF. Either feature it in README or drop it.
- `docs/recommended-repos.csv` (committed) vs `repos/recommended-repos.csv`
  (gitignored clone dir) — confusingly similar names; the repos/ copies
  aren't even in the clone script's list. Remove or rename the strays.
- `scripts/eval_dashboard.sh` installs `streamlit requests` but the app also
  imports `pandas` (works only because streamlit pulls it transitively —
  pin it explicitly).
- `.gitignore` covers `config.env`, `repos/`, `memory-bank/`, `.venv-*/`,
  logs — good. `benchmarks/results/eval/**/stdout.log` files are the only
  chatty artifacts; decide intentionally whether logs ship (they document
  failures — arguably yes, after R5 cleanup).

---

## 9. Recommended sequence

1. **Packaging pass (R1–R6):** LICENSE, table fixes, version reconciliation,
   stale-claim sweep (vision default, menu numbers, health-check wording,
   layout section), commit the YAML layer, prune/complete failed eval
   artifacts, move machine-specific values. *(Days, no GPU needed.)*
2. **Eval-validity window (Q1, Q2, Q4):** `--log_samples` on aime25 + ifeval,
   fix gen kwargs/template handling; root-cause the two non-reproducible
   greedy runs. Everything downstream (Q3 gate, S1/S3 verdicts) depends on
   trusting these tools.
3. **Quality gate (Q3):** q4_0-vs-q8_0 KV A/B (core tier + needle), with
   multi-sample LCB (Q5) if the verdict is close. Adopt or fall back.
4. **Generalization pass (G1, G2, G3, G4):** registry tokenizer + alias,
   CUDA arch auto-detect/override, adaptive ctx defaults. This is what makes
   "works on your machine, your model" true rather than aspirational.
5. **Config polish (C1–C5):** generic yconf emitter, registry schema
   extension, policy/machine-state split, CI (H1) + new tests (H2).
6. **Speed window (S1–S4):** clock-lock script, LLAMA_MOE_CACHE_IN_GRAPH
   test, Layer B upgrade script (verify first whether b13792 already fixed
   the draft-ctx class), context right-sizing — each gated by the now-fixed
   harness.
7. **Docs upgrade pass (D1–D6)** with the concurrent refactor's final shape
   in hand: link `docs/details/` from the README entry points, fix the R3/R4
   stale-claim inventory, consolidate the speed-modes docs, triage the
   orphaned/archival files, clean `.clinerules/` residue — then build the
   release from a git archive and push.

---

## 10. What's genuinely good (keep all of it)

- Failure memory (`FAILURES.md` F-001…F-006 with raw log evidence) and the
  progress log — rare and valuable; the refuted-thermal-theory and
  self-revised-MTP-verdict entries model exactly the right epistemics.
- Greedy-hash double-pass guardrails + cache-protection guards on every
  bench/eval wrapper.
- Discovery-first design: GGUF header scanning, capability tensor probe,
  registry-driven behavior, no model loading for metadata.
- The research doc's honest A-vs-B classification and transition watchlist.
- Tests that stub `llama-server`/`nvidia-smi` and assert on constructed
  launch args — cheap, fast, and they catch real regressions.
- The eval dashboard's flock-based engine ownership and job reconciliation —
  the kind of thing that usually gets discovered in production, not designed
  in.