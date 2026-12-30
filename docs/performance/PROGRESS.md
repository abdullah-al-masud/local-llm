<!-- docs/performance/PROGRESS.md -->
# Progress Log — LLM Inference Performance

> Chronological record of every change, newest entry first. Each entry: **what
> changed, why, the source/repo that drove it, the measured result, and any
> failure it caused.** Raw benchmark JSON lives in
> [`../../benchmarks/results/`](../../benchmarks/results/).

---

## 2026-12-15 — F-002 guard patch, benchmark automation, roster benchmark, README rewrite

**What changed:**
1. **`patches/llama-cpp-mtp-draft-ctx-cap.patch` landed** (`patches/README.md`):
   caps the MTP draft context (default 131072; `LLAMA_MTP_DRAFT_CTX` env
   override, no rebuild) and degrades gracefully to non-speculative decoding
   instead of `failed to process speculative batch`. **F-002 → MITIGATED.**
   `maxspeed` (patched build) is the `start_server.sh` default again and is the
   live config (q4_0 KV + MTP n2 + `-bs`, 256k ctx, `--cache-prompt`).
2. **Benchmark automation:** `scripts/eval/speed/benchmark_all.sh` (launches its own server
   per discovered model, benches, regenerates `benchmark_summary.csv`),
   `scripts/eval/speed/bench_summary.py` (`--presentation` CSV),
   `scripts/eval/speed/update_readme_benchmarks.py` (syncs the README run table between
   markers), `scripts/list_models.sh` + `scripts/gguf_info.py` (GGUF-header
   model auto-discovery — no hardcoded model list), `scripts/power_logger.py`
   (RAPL CPU power).
3. **Roster benchmark (6 GGUFs, ctx 16384):** Qwen4-35B UD-IQ4_XS **131–135
   tok/s** decode @ 19.3 GiB VRAM; UD-IQ3_S 131–135 @ 17.4 GiB; Qwen3.8-27B
   Q4_K_M ~50 @ 15.9 GiB; Qwen2.5-Coder-32B ~41 @ 21.1 GiB; DeepSeek-R1-32B
   ~41 @ 21.1 GiB; Coder-1.5B Q8_0 **302–320** @ 2.5 GiB. Two runs
   (deepseek-r1, coder-1.5b) failed the greedy hash-equality check → flagged
   *reproducible: no* in the README table; investigation OPEN. Table in
   [BENCHMARKS.md](BENCHMARKS.md) §Roster benchmark.
4. **README + hero rewrite:** six-section README (Introduction / Features /
   Installation / Benchmarks / Resource links / Documentation) and a new
   `assets/hero.svg` flowchart visual; benchmark block auto-synced from the
   presentation CSV (`update_readme_benchmarks.py --check` passes).
5. **`LLM_CTX` over-cap policy:** warn + pass through (mirrors upstream
   llama.cpp `llama-context.cpp` behavior), not clamp — preserves legitimate
   YaRN-stretched GGUF use.

**Verified:** `update_readme_benchmarks.py --check` → up to date; benchmark
markers intact; SVG well-formed XML; docs cross-references audited (no dangling
script/section refs); full documentation pass over README, GETTING_STARTED,
FULL_SETUP_GUIDE, DAILY_WORKFLOW, MODEL_SELECTION_MATRIX, docs/*.

---

## 2026-12-14 (session 3, later) — Consolidated launchers: start_qwen4.sh → start_server.sh

**What changed:** merged the Qwen4 speed modes + safety hardening from
`start_qwen4.sh` into the flexible `start_server.sh` (interactive model menu +
VRAM allocation), then **deleted `start_qwen4.sh`**. `start_server.sh` now offers
a Qwen4 speed-mode prompt (baseline / maxspeed / ngram) plus the already-running
guard, VRAM-free wait, `curl -sf` health check, and per-mode logging. Env overrides
(`LLM_MODEL`, `LLM_KV`, `LLM_VRAM`, `LLM_CTX`) allow non-interactive use.

**Why:** the user prefers `start_server.sh`'s flexibility (model choice, RAM
assignment) and wanted a single launcher. Also fixed stale docs that referenced the
non-existent `start_primary_server.sh` (that script had been renamed to
`start_server.sh`).

**Result:** verified via `bash -n` + a stubbed functional test (maxspeed →
`-ctk q4_0 -ctv q4_0 -bs --spec-type draft-mtp ...`; baseline → `-ctk q8_0`, no
spec). Repointed `switch_mtp.sh` + `benchmark.sh`; updated DAILY_WORKFLOW,
FULL_SETUP_GUIDE, MODEL_SELECTION_MATRIX. The max-speed config still carries the
**F-002** deep-context caveat (unchanged by the merge).

---

## 2026-12-14 (session 3) — Max-speed config built, benchmarked, then REVERTED

**What changed:** `scripts/start_qwen4.sh` default switched from baseline
(q8_0, no MTP) to **max-speed: MTP n-max 2 + q4_0 KV + `-bs`** @ 256k. Added
legacy no-MTP / ngram env escape hatches (since removed); fixed the stale "MTP
blocked at 256k" header note.

**Why / source:** the session-2 revision in
[`RESEARCH_INFERENCE_SPEEDUPS.md`](../../RESEARCH_INFERENCE_SPEEDUPS.md) showed
the earlier "MTP infeasible at 256k" verdict was **q8_0-specific** — it never
tested the q4_0 KV path. The reference repo
[`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) (measured on our exact
card family + model) validated the 24 GB ceilings:

| KV cache | MTP n2 max window | source |
|---|---|---|
| f16 | 135,168 | sudoingX `sweeps/rtx-3090.md` |
| q8_0 | **196,608** ← why session-2 OOM'd at 256k | same |
| **q4_0** | **278,528** ← fits 256k; the fix | same |

So q4_0 KV was the documented lever to make MTP fit the full 256k window.

**What was done:**
1. Edited `start_qwen4.sh` (3 edits: header, mode logic, launch flags). Syntax-checked.
2. Stopped the live q8_0 server, started max-speed detached (`setsid`), validated.
3. Benchmarked: `probe.py` + `scripts/eval/speed/bench_llm.py --tag maxspeed` (+ warm re-run) + `--compare`.

**Measured result (the win):** decode **+24% to +61%** vs baseline (warm runs;
the cold first run measured +25–56%); probe peak
**217 tok/s** at **89% MTP draft acceptance**. Detail in [BENCHMARKS.md](BENCHMARKS.md)
and [reports/2026-12-14-mtp-maxspeed.md](reports/2026-12-14-mtp-maxspeed.md).

**VRAM:** max-speed used **22,957 MiB** vs baseline **23,492 MiB** — *lower*
despite adding MTP, because q4_0 KV freed ~725 MiB.

**⚠ Failure (F-002):** under **real long-context load** (~130k tokens), the MTP
draft context OOM'd — **24× `failed to process speculative batch`** ("failed to
find a memory slot for batch of size 1024" at `pos=130482`). Short greedy benches
passed, but deep sessions crashed. Server stopped; **baseline (q8_0, no MTP)
restored** — it is the live config now. Analysis in [FAILURES.md](FAILURES.md) F-002.

**Quality verdict (answered for the user):** the change does **not** weaken the
model. Weights/quant/scope untouched; MTP is lossless (greedy verify); `-bs` is
byte-identical; q4_0 KV is the only numerics trade (small at shallow depths,
user-waived). The crash was a **b13185 runtime VRAM bug, not quality loss.**

**Net state:** max-speed is *built and proven faster on short/medium workloads*
but *not safe for deep sessions on b13185/24GB*. Live = baseline. Next step to
re-enable safely: upgrade llama.cpp (b13200+/master) and/or cap the draft context.

---

## 2026-12-14 (session 2, earlier) — MTP feasibility REVISED: q4_0 KV unlocks 256k

**What changed:** the session-1 verdict "MTP infeasible at 256k on 24 GB" was
correct **for q8_0 KV** but incomplete. Research identified q4_0 KV as the
untested path (its own option B, dismissed as "hashes differ by design").

**Source:** [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) (Apache-2.0). Measured RTX 3090 +
UD-IQ4_XS + b12974: short-ctx **122.3 → 177.7 tok/s (+45%)** @ n-max 2 (80%
acceptance); n-max 2 is the NVIDIA peak (n3 = 172.0). Deep: q4_0+MTP @130K =
**109.6 tok/s (1.88×)**, @262K = **76.2 (2.01×)**. Also: `-bs` = +5–6%,
byte-identical; built-in MTP head (776 MiB) beats the separate Q8_0 MTP file
(2,164 MiB, "buys nothing").

**Root-cause insight:** in b12974, single-token decode on q8_0/q4_0 KV uses a
**dense kernel** (reads every cached token); f16 KV gets the **sparse kernel**
(~2,048 selected keys). MTP's batched verify takes the fast kernel → recovers the
long-ctx loss. This matched our measured long-ctx curve (49–62 t/s @ 63k–153k),
and *refined* the "#34485 physically latency-bound" finding: the long-ctx penalty
is partly a KV-kernel issue MTP fixes, not purely physical.

**Quality gate defined:** MTP lossless (on/off at identical KV must hash-match);
q4_0 KV is the numerics change — sudoingX did *not* measure KV quality, so it must
be validated (needle + code eval) before trusting deep-window recall.

---

## 2026-12-14 (session 1, earlier) — Task 1/2/3: harness, MTP attempt, research

Full detail in [`RESEARCH_INFERENCE_SPEEDUPS.md`](../../RESEARCH_INFERENCE_SPEEDUPS.md). Summary:

- **Task 1 — measurement harness** ([`scripts/eval/speed/bench_llm.py`](../../scripts/eval/speed/bench_llm.py)):
  built the A/B guardrail harness (decode/TTFT/prefill/VRAM + greedy hashes +
  needle). *Methodology source:* `thc1006` audit (9.4 pp noise on identical configs
  → matched in-run baselines, fixed token caps) + `freetoken-mtp` (greedy-hash
  equality proves exactness achievable).
- **Task 2 — MTP at 256k on q8_0: FAILED (F-001).** Draft context inherits
  `n_ctx` (upstream **#27569**); needed a fixed 512 MiB KV on top of 23.5 GiB
  idle → `cudaMalloc` OOM. Cap patch (`LLAMA_MTP_DRAFT_CTX`, in the separate
  `~/local-llm-bin/llama.cpp` build) cut it to 256/32 MiB — **still OOM**.
  Verdict then: *MTP infeasible at 256k on q8_0*. (Revised in session 2.)
- **ngram-mod fallback:** engages, VRAM-neutral (23,485 MiB, no 2nd context), but
  acceptance 0–55% and a **net loss** on long-context agentic work (huge drafts
  mostly miss). Tuned-small (n-max 8–16) only for short/code.
- **Long-context decode curve measured** from live logs: **~50–62 tok/s sustained
  at 63k–153k ctx** (2.2–2.7× below the 134 tok/s short-ctx bench). **Thermal
  hypothesis REFUTED** (passive logger: max 64 °C, SM holds 2025 MHz, power
  356 W < 450 W). Decode is **latency-bound**, not resource-bound (issue #34485:
  batch-1 uses ~6% HBM bandwidth).
- **Task 3 — checkpointing: engine-blocked.** b13185 clamps recurrent partial
  rollback to 0 (`llama-context.cpp:194`); Qwen4's 30 DeltaNet layers can't
  snapshot/roll (#24055/#25004 open upstream). moex-style host-RAM checkpoints
  not implementable on this build+model.
- **Research pass 2:** confirmed the latency wall is physical (#34485); ruled out
  GDN kernel (sm_86 already fast path), cmoe expert cache (model fits VRAM),
  memory OC (latency-bound), concurrency (N/A for `-np 1`). Actionable leads:
  clock lock (+5%), `LLAMA_MOE_CACHE_IN_GRAPH` (guarded test), PLE/n-gram
  embeddings (quality win), rebuild newer llama.cpp.

---

## Repos that drove what (index)

| Repo / source | Helped with | Where documented |
|---|---|---|
| [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) | q4_0 KV ceiling table (MTP fits 256k), n-max 2 = NVIDIA peak, `-bs` byte-identical, depth speedups, `probe.py`/`serve.sh` tooling | session 2/3; [reports](reports/2026-12-14-mtp-maxspeed.md) |
| `thc1006/qwen3.6-speculative-decoding-rtx3090` | benchmark discipline (matched baselines, manual acceptance), "external drafts slower for MoE-hybrid", upstream issue list (#24670/#27572/#27569) | session 1; [RESEARCH](../../RESEARCH_INFERENCE_SPEEDUPS.md) §2 |
| `UnsignedChad/qwen4-freetoken-mtp` | original embedded-MTP reference (+35% on exact model/GPU) | [RESEARCH](../../RESEARCH_INFERENCE_SPEEDUPS.md) §1 |
| `0xSero/turboquant` | KV-quant quality theory (4-bit ≈ lossless cos_sim 0.997; 2-bit degrades) → informed q4_0 expectation | [RESEARCH](../../RESEARCH_INFERENCE_SPEEDUPS.md) §5 |
| `neerajdad123-byte/moe` (moex) | prompt-checkpointing + FA2 prefill patterns (Task 3) | [RESEARCH](../../RESEARCH_INFERENCE_SPEEDUPS.md) §4 |
| llama.cpp upstream #27569 | draft-ctx inherits n_ctx — root cause of F-001 *and* F-002 | [FAILURES](FAILURES.md) |
| llama.cpp upstream #34485 | decode latency wall is physical (~6% HBM bandwidth) | session 1; [RESEARCH](../../RESEARCH_INFERENCE_SPEEDUPS.md) |
| [`scripts/eval/speed/bench_llm.py`](../../scripts/eval/speed/bench_llm.py) | the A/B measurement harness used for every result here | [BENCHMARKS](BENCHMARKS.md) |