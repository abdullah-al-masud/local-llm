<!-- docs/performance/reports/2026-12-14-mtp-maxspeed.md -->
# Report — Max-Speed Config (MTP + q4_0 KV): Build, Benchmark, Revert

| | |
|---|---|
| **Date** | 2026-12-14 (session 3) |
| **Goal** | Maximize inference speed of Qwen4-35B-A3B; quality/KV fidelity waived |
| **Outcome** | ⚡ Built & benchmarked (**+24–61% decode, warm**, 217 tok/s peak, 89% MTP acceptance) → **REVERTED** after deep-context OOM (F-002) |
| **Live config now** | Baseline (q8_0, no MTP), stable |
| **Status of max-speed** | Built in `start_qwen4.sh`, proven faster on short/medium work, **unsafe for deep sessions on b13185** |
| **Companion docs** | [PROGRESS](../PROGRESS.md) · [FAILURES](../FAILURES.md) · [BENCHMARKS](../BENCHMARKS.md) · [DIAGRAMS](../DIAGRAMS.md) |

> **Update (2026-12-15):** F-002 is now **MITIGATED**, not open. The draft-ctx
> cap patch ([`patches/README.md`](../../../patches/README.md)) converts the
> deep-context OOM into graceful degradation to baseline speed, and `maxspeed`
> (patched build) is the launcher default and live config again. The max-speed
> build now lives in `start_server.sh` — `start_qwen4.sh` was merged into it and
> deleted. This report otherwise stands as the historical record of 2026-12-14.

---

## TL;DR

We switched the default `start_qwen4.sh` profile from baseline (q8_0 KV, no
**max-speed: embedded MTP (n-max 2) + q4_0 KV cache + `-bs`** at
the full 256k window, driven by `sudoingX/qwen4-35b-mtp`'s validated 24 GB
ceilings showing q4_0 KV lets MTP fit 256k. It **worked**: decode jumped
**+24% to +61%** (warm), the acceptance probe hit **217 tok/s at 89% draft acceptance**,
and VRAM actually *dropped* ~725 MiB (q4_0 KV more than paid for the MTP draft).

Then it **crashed under real long-context load**: at ~130k tokens the MTP draft
context OOM'd (**24× `failed to process speculative batch`**, "failed to find a
memory slot for batch of size 1024"), cancelling a 125k-token task. Short greedy
benches never reached that depth, so they missed it. **We reverted to baseline**
(the live config). The path to re-enabling max-speed safely is in §Next steps.

---

## Background — why MTP + q4_0

Single-stream decode on this model is **latency-bound** (~6% HBM bandwidth,
upstream #34485): ~50–62 tok/s sustained at 63k–153k context vs ~134 tok/s
short-ctx. The only lever that breaks this wall is **speculative decoding**
(more tokens per latency-bound step). Embedded **MTP** is lossless (greedy
verify) and needs no separate draft model.

Session 1 found MTP **OOM'd at startup on q8_0 KV** (F-001: draft ctx inherits
`n_ctx`, #27569, and there wasn't headroom for its KV). Session 2's research
(`sudoingX/qwen4-35b-mtp`, measured on our exact card family + model) showed the
fix: **q4_0 KV** shrinks the window's KV enough for MTP to fit 256k.

### Validated 24 GB ceilings (sudoingX `sweeps/rtx-3090.md`)

| KV cache | MTP n2 max window | verdict |
|---|---|---|
| f16 | 135,168 | ❌ |
| q8_0 | 196,608 | ❌ (F-001 OOM at 256k) |
| **q4_0** | **278,528** | ✅ fits 256k — **the lever** |

sudoingX measured short-ctx **122.3 → 177.7 tok/s (+45%)** @ n-max 2 (80%
accept), deep **@262K = 76.2 tok/s (2.01×)**, `-bs` = +5–6% byte-identical, and
**n-max 2 is the NVIDIA peak** (n-max 3 = 172.0, slower — F-006).

---

## The change

`scripts/start_qwen4.sh` default flipped to max-speed; a legacy env escape hatch
kept the old baseline one command away.

| Flag | Baseline | **Max-speed (new default)** |
|---|---|---|
| KV cache | `-ctk q8_0 -ctv q8_0` | **`-ctk q4_0 -ctv q4_0`** |
| Speculation | none | **`--spec-type draft-mtp --spec-draft-n-max 2`** |
| Backend sampling | off | **`-bs`** |
| Context / offload | `-c 262144 -ngl 99 -np 1` | same |
| Batch | `--ubatch-size 256 --batch-size 1024` | same |
| Flash-attn | `-fa on` | same |

**Untouched (deliberately):** model weights/GGUF (same files, mtime 2026-12-11),
quantization (UD-IQ4_XS), layer offload (`-ngl 99`, all layers), context window
(full 256k), sampling defaults. **Only** runtime KV type + speculation + `-bs`.

### Rationale / source attribution

- **`sudoingX/qwen4-35b-mtp`** — the q4_0 ceiling table (why q4_0 fits 256k),
  n-max 2 = NVIDIA peak, `-bs` byte-identical, depth speedups, `probe.py` tooling.
- **`thc1006/qwen3.6-speculative-decoding-rtx3090`** — benchmark discipline
  (matched baselines, manual acceptance because the counter lies on MoE-hybrid);
  warned external drafts are slower for this class (we used *embedded* MTP, correct).
- **llama.cpp #27569** — draft ctx inherits `n_ctx` (root of F-001 *and* F-002).
- **`0xSero/turboquant`** — 4-bit KV ≈ lossless (cos_sim 0.997) theory backing q4_0.

---

## Results (summary — full tables in [BENCHMARKS.md](../BENCHMARKS.md))

| Workload | baseline | max-speed (warm) | Δ |
|---|---|---|---|
| short_greedy | 120.6 | 149.1 | **+24%** |
| code_greedy | 121.4 | 195.3 | **+61%** |
| prefill_med | 116.6 | 174.9 | **+50%** |
| probe peak | — | **217.1 tok/s @ 89% accept** | — |
| VRAM | 23,492 MiB | **22,957 MiB** | **−725 MiB** |

Consistent with sudoingX's +45% short-ctx figure. The probe's **89% acceptance**
(327/367 drafts accepted) is healthy and matches their 80% greedy figure.

## Quality verdict — "did we weaken the model?"

**No.** Evidence:
- **Weights identical** — same GGUF (mtime 2026-12-11), no re-quantization, no
  layer reduction (`-ngl 99`), full 256k context.
- **MTP is lossless** — greedy verification is bit-exact; on/off at identical KV
  hash-matches (the standard exactness gate).
- **`-bs` is byte-identical** — sudoingX verified; +5–6% with no output change.
- **q4_0 KV is the only numerics trade** — within ~3% of f16 at 1K depth; turboquant
  finds 4-bit values ≈ lossless. **User explicitly waived quality/KV fidelity** for
  this speed push, so this was accepted.

The later crash (F-002) was a **b13185 runtime VRAM bug, not quality degradation** —
the model's outputs were fine; the server just couldn't allocate draft memory at depth.

## Failure encountered (F-002 — see [FAILURES.md](../FAILURES.md))

Under real long-context load (~130k tokens), the MTP draft context OOM'd:
```
E init_batch: failed to prepare attention ubatches
W decode: failed to find a memory slot for batch of size 1024
E spec  process: llama_process(ctx_dft) head=0 failed rc=1 (pos=130482)
E srv   decode: failed to process speculative batch        (×24)
```
The draft context's memory **grows with context depth** (inherits `n_ctx`, #27569)
and exhausts VRAM around ~130k on b13185/24GB. Short greedy benches (≤512 tok)
never reached that depth, so they missed it. **Reverted to baseline.**

## Current state & decision

- **Live:** baseline (q8_0, no MTP), PID 774501, healthy, stable. No speedup.
- **Max-speed:** built in `start_qwen4.sh` but **must not be used for deep
  (>100k) sessions on b13185**. Fine for short/medium experiments if desired.

## Next steps (to re-enable max-speed safely)

1. **Upgrade llama.cpp to b13200+/master** (`install_llama_cpp.sh`) — newer builds
   fix Qwen4 kernel/MTP issues (#33707, #33868) and may resolve draft memory
   management. *Preferred path.*
2. **Re-validate under realistic load** — not just greedy short prompts: long
   context (≥130k), sampled (non-greedy), and tool grammars. Add a long-context
   check to the gate (the F-002 lesson).
3. **If upgrade insufficient:** cap the draft context (`LLAMA_MTP_DRAFT_CTX` patch
   in `~/local-llm-bin/llama.cpp`) and/or reduce `--batch-size` to 512, then OOM-test.
4. **Operational fallback:** restrict MTP to ≤100k sessions; baseline for deep work.
5. **Optional:** refresh `configs/local-llm.service` (stale: old qwen2.5-coder, 32k)
   for reboot persistence + auto-restart; raise `--ubatch-size` (q4_0 headroom) to
   recover cold-prefill speed (F-005), OOM-testing first.

## Source references

| Source | Contribution |
|---|---|
| [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) | q4_0 ceiling (278k fits 256k), n-max 2 peak, `-bs` byte-identical, depth speedups, `probe.py` |
| `thc1006/qwen3.6-speculative-decoding-rtx3090` | benchmark discipline, manual acceptance, "no external drafts for MoE-hybrid" |
| `UnsignedChad/qwen4-freetoken-mtp` | original embedded-MTP reference (+35% same model/GPU) |
| `0xSero/turboquant` | 4-bit KV ≈ lossless (cos_sim 0.997) |
| llama.cpp #27569 / #34485 / #33707 / #33868 | draft-ctx inherits n_ctx; latency wall; kernel fixes in newer builds |
| [`RESEARCH_INFERENCE_SPEEDUPS.md`](../../../RESEARCH_INFERENCE_SPEEDUPS.md) | full research foundation (Tasks 1/2/3, session 1–2 history) |