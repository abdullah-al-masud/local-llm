<!-- RESEARCH_INFERENCE_SPEEDUPS.md -->
# Research: LLM Pipeline Speed Optimizations (Qwen4-35B-A3B @ RTX 3090 Ti)

> **Research date:** 2026-12-14
> **Target system:** RTX 3090 Ti (24 GB, sm_86) | i7-12700K | 64 GB RAM | llama.cpp (source build, CUDA 11.8)
> **Current model:** Qwen4-35B-A3B UD-IQ4_XS, `llama-server`, 256k ctx, q8 KV, FA on, prompt cache → 22–30 t/s

---

## Tier 1 — Directly applicable (same model class and/or same GPU)

### 1. `UnsignedChad/qwen4-freetoken-mtp` ⭐ THE reference repo
- **What:** Qwen4-35B-A3B on one RTX 3090. FreeToken MTP port + llama.cpp launch profiles + reproducible benchmarks. Uses the same Unsloth UD-IQ4_XS GGUF we run.
- **Measured (RTX 3090, greedy, 60-in/160-out):**
  | Config | Decode tok/s |
  |---|---|
  | llama.cpp baseline | 109.6 |
  | llama.cpp + native (embedded) MTP head | **147.6 (+35%)** |
  | FreeToken + Q8_0 MTP (fused experts) | **198.0 (+81%)** |
  | FreeToken DFlash2 draft @ 57k ctx | 251.3 median (learned attention inputs) |
- **Key tricks:** embedded MTP head speculation (no separate draft model), expert-bank fusion on GPU, INT8 KV for 131k–188k ctx profiles, storage placement (expert table on SSD/HDD).
- **Accuracy:** all image/tool/51K-recall checks passed; greedy paths verified (one sampling run differed by hash, expected).
- **Apply:** `runtime/README.md` has launch commands for `llama-baseline` vs `llama` (native MTP) profiles — lowest-risk first step is the embedded-MTP llama.cpp profile.

### 2. `thc1006/qwen3.6-speculative-decoding-rtx3090` ⭐ THE cautionary guide (34★)
- **What:** 3,000+ arm-run audited benchmark of speculative decoding for the 35B-A3B MoE class on one RTX 3090 with llama.cpp. Includes an errata that **retracted its own headline claim**.
- **Critical findings for us:**
  - **External draft models are SLOWER** than baseline for this MoE-hybrid class (extra target forward per rejected step; MoE expert-loading overhead). Don't waste time on EAGLE-style external drafts here.
  - llama.cpp's "100% draft acceptance" counter is an artefact on this model class — verify acceptance yourself.
  - Upstream issues to track: **#24055** (checkpoint invalidation on hybrid/recurrent models), **#25004** (recurrent rollback), **#24670** (draft-MTP not activating on hybrid Qwen 35B-A3B), **#27572** (draft-MTP acceptance collapses under `-np N` — we run `-np 1`, safe), **#27569** (draft context batch cap), **#22105** (DFlash + MoE expert-activation effect).
- **Apply:** read `ERRATA.md` + upstream-status table before attempting any speculation change; it defines which levers actually work on this architecture.

### 3. `cutlerbenjamin1-cmd/qwen38-megakernel` (33★) — technique donor
- **What:** Custom CUDA megakernel engine for Qwen3.8-27B on a single 24 GB RTX 3090: **1.7–2.2× faster than tuned llama.cpp**, bit-exact output.
- **Techniques (model-agnostic, transferable):**
  - MTP speculation with the model's own head, up to 7 drafts/step, GPU-verified (int8 tensor cores: verifying 8 tokens ≈ 29 ms vs 22 ms for 1).
  - One persistent cooperative kernel per decode cycle (~340 phases, single launch).
  - **Exact conversation caching:** editing an earlier message in an 11.7k-token chat: 268 ms → 70 ms (3.9×) — directly attacks our agent-loop pain (Cline resends edited histories).
  - Mixed-precision KV ring: old K/V at 5–6 bits (Hadamard-rotated), newest ~3k positions in q8_0 → full 262k context on 24 GB, 19.9 GiB idle.
  - DeltaNet (linear-attention) rollback by lazy replay — relevant to Qwen4's 30 recurrent layers.
- **Caveats:** built for Qwen3.8-27B dense (not our MoE), requires CUDA 13.2 + llama.cpp b12359 (we're on CUDA 11.8), AGPL. Based on `L-Forster/open-jet`.
- **Apply:** study `docs/ENGINE.md`; harvest kernel/caching ideas; consider CUDA toolkit upgrade as prerequisite for anything modern.

### 4. `neerajdad123-byte/moe` (moex, 14★) — MoE offload + checkpointing masterclass
- **What:** Qwen3.6-35B-A3B at 68 tok/s on a 6 GB laptop GPU (1.9× tuned llama.cpp) via expert streaming + MTP. Linux build supported.
- **Techniques:**
  - **Prompt checkpoints:** host-RAM DeltaNet-state snapshots (63 MB) every 8k tokens → edited-history TTFT **18.7 s → 0.63 s**; regenerate **18.6 s → 0.28 s**. This is the fix pattern for our "first-turn 2–3 min" and Cline edit/regenerate flows.
  - FlashAttention-2 prefill kernel (`mma.sync` m16n8k16, int8 KV in smem): 2.4–2.5× prefill; 252k prompt ~21 min → ~9 min. Works on sm_80+ (our 3090 Ti qualifies).
  - Prefill chunk 2048 (vs 1024): ~1,100 tok/s on streamed prompts; 4096 measured slower.
  - Expert VRAM caching + PCIe streaming for MoE; TurboQuant KV opt-in (K4/V3, Walsh-Hadamard + Lloyd-Max).
  - Full validation harness (kernel-vs-reference tests, KL checks) — good template for our own accuracy guardrails.
- **Apply:** borrow checkpoint design + FA2 prefill ideas; its `tools/bench.py` is a ready benchmark protocol.

---

## Tier 2 — Strong supporting repos (KV cache, quantization, engines)

### 5. `0xSero/turboquant` (1.8k★) — KV cache compression, ICLR 2026
- Near-optimal KV quantization (3-bit keys / 2-bit values), Triton kernels, vLLM integration. Tested on 8× RTX 3090 with **Qwen3.5-35B-A3B — the same 10-full-attn + 30-linear-attn hybrid as Qwen4**.
- **Key numbers:** 77% KV savings on dense models; only ~31% on our hybrid class (linear-attn layers are incompressible). 2-bit values degrade cos_sim to 0.94 — **use 4-bit values (cos_sim 0.997) for code work**. Decode at 131k ctx: 133 → 98 tok/s baseline shows KV-readback is the long-context bottleneck.
- **Apply:** if we stay on llama.cpp, its `-ctk/-ctv` + the turboquant-in-llama.cpp fork below are the practical routes; this repo is the theory + vLLM route.

### 6. `atomicmilkshake/llama-cpp-turboquant` (59★) — llama.cpp fork w/ turbo KV quant
- llama.cpp fork adding turbo2/3/4 KV quantization + TriAttention GPU KV pruning. 75 tok/s on Qwen3-8B / RTX 3080.
- **Apply:** evaluate as a patch source for our existing llama.cpp build (KV quant → more ctx or faster long-ctx decode with measured quality checks).

### 7. `VeroFess/llama.cpp_3090x2_qwen3.8_q8_opt` (25★) — tuned llama.cpp fork (2× 3090)
- Single-GPU relevance is partial, but documents: MTP 2-token draft profiles, MTP acceptance 60–91% on coding workloads, `--ubatch-size 1024`, thermal-throttling pitfalls on 3090s during long runs, 262k acceptance run method.
- **Apply:** flag/tuning reference; thermal monitoring advice applies to our single 3090 Ti too.

### 8. `tfriedel/qwen3.6-rtx3090-lab` (21★) — 4× RTX 3090 benchmark lab
- Benchmarks + compose files for Qwen3.6 27B dense & 35B-A3B MoE on 3090s; vLLM/AWQ vs llama.cpp/GGUF and MTP findings.
- **Apply:** engine-choice data (GGUF vs AWQ) and reproducible bench harness patterns.

### 9. `kadenball/qwen-38-27b-rtx3060-dcfr` (36★) — RouteWeaver
- Cache-safe speculative inference + CPU/GPU transfer optimization for low-VRAM GPUs. "Cache-safe" = speculation that never corrupts the prompt cache — our `-np 1` + `--cache-prompt` setup cares about exactly this.

### 10. `Redstone-UI/qwen4-mtp-research` (0★, very fresh)
- Adaptive MTP for Qwen4-35B-A3B on a 32 GB PC; technical report + verification traces + copy-patchable configs. Small but exactly on-target; watch it.

---

## Tier 3 — Learning / breadth

| Repo | ★ | Why keep |
|---|---|---|
| `TensorTonic/llm-optimization-handbook` | 106 | 48-topic roadmap; Stages 3 (KV/attention) & 4 (speculative decoding + MoE) map 1:1 to our problem. Practice problems in Triton/CUDA. |
| `zellige-ai/basinkv` | 231 | Bounded-VRAM sparse KV serving for llama.cpp/SGLang/vLLM — pattern for our 256k-ctx-on-24GB tension. |
| `quantumaikr/quant.cpp` | 405 | Lossless KV compression, pure C, single-header — embeddable idea source. |
| `hogeheer499-commits/strix-halo-guide` | 382 | Evidence-backed MTP speculation guide (AMD); good methodology reference for benchmarking. |
| `Helldez/BigMoeOnEdge` | 1.6k | Frontier MoE streaming on small memory via stock llama.cpp — relevant if we ever go below 24 GB. |
| `L-Forster/open-jet` | — | The megakernel upstream that qwen38-megakernel was built from. |
| `FlashML-org/FreeToken` | — | Upstream FreeToken engine + paper (arXiv:2608.16157) behind repo #1. |

---

## Synthesis: what actually moves the needle for OUR setup

Ranked by (expected gain × confidence ÷ effort):

1. **Enable embedded MTP speculation in llama.cpp** (repos #1, #3): +35–80% decode is demonstrated on this exact model/GPU. Verify against llama.cpp issues #24670/#27572 first; keep `-np 1`; measure acceptance manually (counter is unreliable, repo #2).
2. **Fix the prefill/edit pain with prompt checkpoints** (repo #4): Cline edits/regenerates invalidate the prompt cache → 2–3 min re-ingest. Host-RAM state checkpoints cut this to <1 s in moex's measurements. Also audit llama.cpp #24055 (hybrid-model checkpoint invalidation).
3. **Right-size context & KV** (repos #5, #6): 256k `-c` is over-provisioned for agent use; q8 KV is already on. Consider turbo3/4 KV (4-bit values minimum for code quality) to buy speed/headroom, with perplexity/needle checks.
4. **Upgrade toolchain** (repo #3 prerequisite): CUDA 11.8 → 12.8/13.x unlocks newer llama.cpp optimizations and any megakernel-class work. Rebuild with `GGML_CUDA_FA_ALL_QUANTS=ON` (already done) and current master.
5. **Do NOT try external draft models** (repo #2): audited negative result for 35B-A3B MoE on 3090.
6. **Benchmark discipline** (repos #2, #4, #8): fixed token caps, matched baselines in-run, per-request acceptance logging, GPU telemetry, KL/needle accuracy checks before/after — otherwise results are noise (repo #2 saw 9.4 pp spread on identical configs).

### Accuracy guardrails (from repo evidence)
- Greedy-path output hashes must match baseline (repos #1, #3 demonstrate exactness is achievable).
- Needle-in-haystack + a small code-task eval after any KV-quantization change (repo #5: 2-bit values = cos_sim 0.94, measurable quality loss; 4-bit ≈ lossless).
- moex's kernel-vs-reference + KL test harness is a reusable template.

---

## Classification: Setup-Specific vs Scalable Optimizations

> **Heuristic:** if it survives a model/GPU/engine swap as a pattern, flag-class, or methodology → **Scalable (B)**.
> If it encodes numbers/weights/flags tied to this GGUF, this 24 GB card, or this llama.cpp build → **Setup-Specific (A)**.
> Note: items in A often *become* B as the ecosystem standardizes them (e.g., embedded MTP heads). Re-sort quarterly.

### Category A — Setup-specific (high payoff now, limited portability)

**A1. Model-weight-level choices (tied to Qwen4-35B-A3B + 24 GB VRAM)**
| Item | Source | Why it's tied |
|---|---|---|
| UD-IQ4_XS quant pick & VRAM math (~29.8 GB → offload plan) | FULL_SETUP_GUIDE | Numbers derive from this GGUF + 24 GB card |
| Embedded MTP head enablement for Qwen4 GGUF | freetoken-mtp | MTP head weights are per-model; only the *path* generalizes (see B1) |
| FreeToken fused expert bank (16.2 GiB placement on GPU) | freetoken-mtp | Qwen4-specific port patch |
| INT8 KV profiles for 131k–188k ctx | freetoken-mtp | Tuned to this model's hybrid-attn KV shape |

**A2. Hardware-tuned runtime flags (tied to 3090 Ti + llama.cpp build)**
| Item | Why it's tied |
|---|---|
| `-ngl 99` full-offload math, `-np 1`, `--ubatch-size` | VRAM/SM-count specific (sm_86, 84 SMs) |
| CUDA 11.8 + `CMAKE_CUDA_ARCHITECTURES=86` build | Locked to this GPU gen & driver stack |
| Thermal envelope management for long runs (throttles ~89–91 °C) | This card's cooling |
| Shard-on-HDD / expert-table-on-SSD storage placement | This machine's disks |

**A3. Workflow-tuned serving config (tied to our Cline/Aider agent loop)**
| Item | Why it's tied |
|---|---|
| `-c 262144` default (right-size to 32–64k for agent use) | Matches Cline's context cap & our VRAM budget |
| `--cache-prompt` + model aliases + Cline "prompt cache: yes" | Client-specific integration |
| 13k-token `.clinerules` ingest cost & first-turn latency tuning | Our specific rules footprint |
| Autocomplete sidecar model on :8081 | Our dual-port workflow |

**A4. Client-side tuning (tied to specific editor/agent tools)**
- Diff strategy (search-replace), max output tokens (8192), tool-schema size, auto-approve rules — all Cline/Roo/Aider-specific knobs.

### Category B — Scalable (applies to future models & configurations)

**B1. Engine-level technique classes vendors are standardizing**
| Technique class | Evidence it generalizes | What changes per model |
|---|---|---|
| **Speculative decoding via embedded MTP heads** | Qwen3.5 → 3.6 → 4 all ship MTP; DeepSeek too. llama.cpp draft-mtp path + issues (#24670 etc.) are being fixed for the whole hybrid class | Draft weights only; launch flags & verification logic persist |
| **Hybrid/linear-attention state management** (checkpoint recurrent state, lazy rollback) | Qwen4 = 30 DeltaNet + 10 GQA layers; hybrid attention is the industry direction for long ctx | State snapshot size; rollback mechanics |
| **KV-cache quantization tiers** (q8 → turbo4/3, TurboQuant-class) | Engine feature, model-agnostic; quality rule "values ≥ 4-bit" held across dense + MoE tests | Which layers are compressible (full-attn only on hybrids) |
| **FlashAttention-family prefill kernels** (FA2, int8-KV-in-smem) | Universal across models; moex FA2 works sm_80+ on any model it supports | Kernel tuning per head_dim |
| **Expert offload/streaming for MoE** (VRAM-cached expert bank, PCIe streaming, chunk 2048) | MoE is becoming the default architecture (A3B pattern); technique is engine-level | Expert bank size & placement math |

**B2. Agent-loop & serving architecture patterns**
| Pattern | Why scalable |
|---|---|
| **Prompt/state checkpointing for edited histories** (cache-safe conversation reuse; 18.7 s → 0.63 s TTFT in moex) | Any agent × any model; fixes cache-invalidation on edit/regenerate universally |
| **Cache-aware request routing / sticky sessions** (RouteWeaver pattern) | Prevents speculation/side-requests from evicting the main conversation cache — matters at any scale |
| **OpenAI-compatible API abstraction layer** | Already adopted; keeps every client config stable across engine AND model swaps. Protect this boundary |
| **Multi-model tiering** (workhorse + fast aux + autocomplete specialist) | Architectural pattern; roster changes, structure persists |
| **Continuous batching / multi-slot serving** (`-np N`, `--agents`) | Upgrade path from single-agent to parallel agents; note issue #27572 (MTP acceptance collapses under `-np N`) |
| **Chunked prefill tuning; prefill/decode disaggregation** | Handbook Stages 6–7; relevant as workloads grow beyond one workstation |

**B3. Methodology & process (infinitely scalable — the meta-layer)**
| Practice | Source evidence |
|---|---|
| **Benchmark discipline:** matched in-run baselines, fixed token caps, GPU telemetry, manual acceptance measurement (counters lie on MoE-hybrid) | thc1006 audit: 9.4 pp spread on identical configs |
| **Accuracy guardrail pipeline:** greedy-hash equality vs baseline, KL-divergence check, needle-in-haystack, small code eval — every speed change gated | freetoken-mtp + megakernel prove exactness achievable; turboquant shows 2-bit KV = measurable loss |
| **VRAM budget framework:** weights + KV + activation buffer, recomputed on every model swap | README §2 math; reusable as a script |
| **Toolchain currency as a repeatable procedure:** fetch master → rebuild → re-verify (new archs like `qwen4` pre-tokenizer *require* new builds) | Phase-2 build steps; generalize into `scripts/rebuild_llamacpp.sh` |
| **Parameterized launch profiles:** one script template + env overrides (`HELPME_CTX`, `MTP_STEPS`, model path) | start_qwen4.sh pattern; freetoken-mtp's profile table |
| **Evaluation-first adoption:** no optimization lands without A/B numbers on our own workload | Every Tier-1 repo's methodology |

### Transition watchlist (A → B candidates)
1. **Embedded MTP** — model-specific today, near-standard tomorrow; build the enablement path once, reuse per model.
2. **Expert offload/streaming** — becomes table-stakes as MoE-dominant architectures ship.
3. **Hybrid-attention checkpointing** — llama.cpp issues #24055/#25004/#24670 being fixed upstream; tracking them = free scalability.
4. **TurboQuant-class KV compression** — ICLR 2026 paper + multiple implementations; expect native engine support.

---

## Top 3 Primary Optimization Tasks (2026-12-14)

> Verified: our llama.cpp b13185 build already exposes `--spec-type draft-mtp,draft-dflash2,ngram-*`
> (tools/server/README.md L283) — MTP is a launch-flag change, no rebuild needed.

### Task 1 — Measurement & accuracy guardrail harness — Category B3 (methodology)
Do FIRST: every later change is gated by it. Fixes current blindness (22–30 t/s is anecdotal).
- Measures: decode t/s, TTFT, prefill t/s, VRAM, manual MTP acceptance (counter unreliable on MoE-hybrid).
- Guardrails: greedy output-hash equality vs baseline, needle-in-haystack, small code eval.
- Method: matched in-run baselines, fixed token caps (thc1006: 9.4 pp noise on identical configs).

### Task 2 — Enable embedded MTP speculation — Category A→B transition
Biggest token-speed lever: `--spec-type draft-mtp` in start_qwen4.sh (keep `-np 1`).
- How: model's own MTP head drafts k tokens; main model verifies them in one GPU pass → multiple tokens per forward. Lossless (bit-exact greedy verification).
- Evidence: +35% measured on exact model/GPU (109.6 → 147.6 tok/s); +81% with fused experts (separate engine).
- Risks: llama.cpp #24670 (draft-mtp may not activate on hybrid 35B-A3B) — verify activation empirically; fallback: `ngram-mod` speculation (free for code's repetitive content).

### Task 3 — Agent-loop cache fix: context right-sizing + checkpointing — Category B2 pattern (A numbers)
Biggest wall-clock lever for Cline sessions: edits/regenerates invalidate prompt cache → 2–3 min re-ingest.
- Right-size `-c 262144` → 65536–131072: frees VRAM headroom for MTP drafts, cuts KV-readback cost at long ctx, reduces hybrid-model checkpoint thrash (#24055).
- Track upstream recurrent-state checkpointing (#25004) and moex-style host-RAM state snapshots (18.7 s → 0.63 s edited-history TTFT class).
- Track upstream recurrent-state checkpointing (#25004) and moex-style host-RAM state snapshots (18.7 s → 0.63 s edited-history TTFT class).
- Scalable: the pattern applies to any agent × any model; only snapshot sizes change.

---

## Task 2 Results — MTP & ngram-mod on 24 GB @ 256k (2026-12-14)

### Verdict: embedded MTP is structurally blocked at `-c 262144` on this GPU (b13185)

**Root cause (source-confirmed):** `common/speculative.cpp` builds the MTP draft
context with `cparams.n_ctx = llama_n_ctx(ctx_tgt)` — the draft **inherits the
target's full 256k context** (hardcoded; no flag caps it; upstream #27569).
Draft-context init then needs: nextn head weights + draft compute buffers +
a **fixed 512 MiB KV cache** — on top of the baseline's 23.5 GiB idle usage
(24,564 MiB total). `cudaMalloc` fails on the 512 MiB KV every time.

**Attempts (all failed at the identical 512 MiB draft-KV allocation):**
1. defaults + `--spec-draft-n-ubatch 128`, drafts=3 → OOM
2. + main `--ubatch-size 256 --batch-size 1024`, draft-ubatch 64 → OOM
3. (earlier) drafts=4, draft-ubatch default → OOM (`failed to fit params` race ruled out via VRAM-wait loop; VRAM was free at start each time)

**Unblock options (in order of preference):**
- **A. Patch + incremental rebuild — PREPARED 2026-12-14**: cap MTP draft `n_ctx`
  in `common/speculative.cpp` (default 131072, env `LLAMA_MTP_DRAFT_CTX`
  overrides without rebuild; draft KV 512 MiB → ~256 MiB). Patch is compile-verified
  (`-fsyntax-only`, RC 0) and **inert unless `--spec-type draft-mtp`** — baseline
  and ngram modes unaffected, no code rollback needed. Switchover runbook:
  `scripts/switch_mtp.sh` (stop server → rebuild → start MTP; run when no active
  session, since restart wipes KV cache). Build env verified: `~/.local/bin/llama-server`
  symlinks to `~/local-llm-bin/llama.cpp/build/bin`, cmake/ninja caches intact.
  Note: source-mem analysis shows a catch-up-decode path when the draft ctx does
  NOT share target KV — the 128k default cap covers sessions ≤128k tokens on that
  path; bench `--long` needle test must validate before trusting long sessions.
- **B. Free ~600 MiB via `-ctv q4_0`** (V-only 4-bit KV): fits MTP but changes
  numerics → requires full guardrail A/B (hashes will differ by design).
- **C. Reduce context**: excluded by requirement (≥256k must stay).
- The research repos' +35% MTP figure (109.6 → 147.6 t/s) presumably ran with
  more VRAM headroom or smaller ctx; not directly transferable here.

### ngram-mod fallback: engages, VRAM-neutral, but defaults hurt long-context work

- Starts clean at 256k: `--spec-type ngram-mod --spec-ngram-mod-n-max 64
  --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-match 24`; idle VRAM identical
  to baseline (23,485 MiB) — confirms zero extra allocation (no 2nd context).
- Speculation verified active: acceptance 0–55%, mean draft len 1–36.
- **Live long-context agentic session (76k → 103k tokens)**: effective 42–55
  t/s; recent tasks showed 14.8% and **0.0% acceptance** (0/64 drafted) —
  with n-min=48/n-max=64 the huge drafts are mostly misses on non-repetitive
  content → verification + lookup overhead makes it a net **loss** there.
- May still win on short repetitive/code workloads (bench `code_greedy`,
  needle test) — controlled A/B pending a quiet server window.
- Tuning direction if revisited: much smaller drafts (n-max 8–16, n-min 4–8).

### Harness/state notes
- Authoritative speeds come from server-side `timings` (client SSE timing is
  buffering-distorted); baseline JSON: `benchmarks/results/bench_20261214_080356_baseline2.json`
  (~124 t/s decode short-ctx, ~117 t/s prefill_med).
- Baseline decode at 85–103k ctx is **unmeasured** — required for a fair
  ngram-mod/MTP verdict at realistic agent-session lengths.
- Launcher (`scripts/start_qwen4.sh`): `HELPME_MTP=1` (MTP, blocked @256k/24GB),
  `HELPME_NGRAM=1` (ngram-mod), VRAM-free wait loop, per-mode log files.
- An unidentified client drove heavy traffic during testing (task-id flood,
  ~34/s creations vs 22 launches, no visible TCP in lsof) — likely user
  tooling; controlled benchmarks need that session paused.
- Scalable: the pattern applies to any agent × any model; only snapshot sizes change.

### MTP draft-ctx patch — runtime verification & retry plan (2026-12-14)
- Patch confirmed live: `speculative.cpp.o` (09:06:56) contains the
  `LLAMA_MTP_DRAFT_CTX` getenv; the MTP run failed allocating **256 MiB** draft KV
  (was 512 MiB pre-patch) → the 131072 cap is applied at runtime. (Note: `grep`
  on the binary gives false negatives — positive control also missed; trust the
  `.o` + runtime evidence.)
- **Still OOM**: even 256 MiB doesn't fit — MTP mode has <256 MiB free VRAM at
  draft-KV allocation (extra overhead beyond the plain-mode 23,485 MiB idle).
  Retry ladder: `LLAMA_MTP_DRAFT_CTX=65536` (128 MiB KV), then 32768 (64 MiB).
  Env override needs no rebuild.
- Plain-server re-measurement (same day): decode **134.5 / 134.8 / 131.7 t/s**,
  hashes identical to baseline2 → run-to-run variance ~8%; the MTP bar is now
  **~134 t/s**, not 124. Saved as `bench_20261214_090835_plain2.json` (was
  mislabeled "mtp" — the MTP server had crashed; the bench hit a plain instance).
- Harness fix: `scripts/bench_llm.py` shebang moved to line 1 + chmod +x, so
  `./scripts/bench_llm.py --compare ...` works (was being interpreted by bash).

### MTP verdict: infeasible at 256k ctx on 24 GB (2026-12-14, attempt 3)
- Cap ladder exhausted — draft-KV `cudaMalloc` failed at **512 MiB** (no patch),
  **256 MiB** (cap 131072), and **32 MiB** (`LLAMA_MTP_DRAFT_CTX=65536` run).
  Even the smallest tested allocation OOMs: MTP-specific overhead (nextn weights
  + draft/verify buffers, ~0.7–1 GiB) exceeds the ~1.08 GiB total headroom, so
  **no draft-ctx size fits alongside a 256k target on this card.**
- Anomaly (unresolved, verdict unaffected): env=65536 implies n_ctx 65536 →
  128 MiB KV, yet the failed allocation was 32 MiB (n_ctx 16384). The cap math
  (speculative.cpp:3292-3302) is correct and neither script overrides the env;
  mechanism unclear. Irrelevant to the verdict: 32 MiB failing means infeasible
  at any useful window.
- No watchdog/auto-restart exists: the "phantom" servers behind false
  "Server ready" messages were manual restarts (`ps`: parent = user shell).
  Launcher health check fixed (`curl -f` in start_qwen4.sh): it previously
  accepted any HTTP response (incl. 503 mid-load), printing "Server ready.
  n_ctx = ?" for a dying server.
- Decision: **stop pursuing MTP on this hardware.** Remaining levers: measure
  the long-context baseline (still unmeasured), Task 3 (cache-safe routing,
  state checkpointing), and optionally tuned-small ngram-mod (n-max 8-16) for
  short/code workloads only.

### Long-context decode curve — measured from live session logs (2026-12-14)
Source: `~/llama-server.log` print_timing blocks (plain server: q8 KV, FA,
`-np 1`, `--cache-prompt`); 17 tasks as the session grew 63.5k → 153.3k tokens.

| Context | Sustained decode (1.5k–12.5k-token gens) | Burst decode (44–97-token gens) |
|---|---|---|
| 63k–86k | 56–62 t/s | — |
| 86k–114k | 54–60 t/s | 103 t/s (1 task) |
| 114k–153k | 49–59 t/s | 64–90 t/s |
| <1k (bench) | ~134 t/s | ~134 t/s |

- **The real workload runs at ~50–60 t/s sustained** — 2.2–2.7× below the
  134.5 t/s short-context bench number. Earlier ngram observations ("effective
  42–55 t/s") were on par with plain long-ctx decode → ngram was
  neutral-to-negative, not catastrophic (Task 2 verdict unchanged).
- No sharp knee: flat ~49–62 t/s from 63k to 153k context.
- Burst-vs-sustained gap at the *same* context (86–103 vs 49–62): **thermal
  hypothesis REFUTED by the passive logger** (2026-12-14 11:16–11:43, 325
  samples). Under sustained load (38 samples ≥70% util): max **64 °C**, avg
  59.8 °C — far below the 83 °C target / 94 °C slowdown temps. SM clock holds
  **2025 MHz** under load (max 2130); power peaks **356 W** (< 450 W limit);
  only one transient HW-slowdown flag (0x4) at 60 °C / 2040 MHz with *no*
  clock drop. The "burst 86–103 t/s" numbers were artifacts of very short
  (44–97 token) generations where tg is unreliable; real sustained decode
  converges to **~59–70 t/s** (tg rises from ~55 warmup to ~58–59 on a 5.3k
  -token gen). **Cooling/power tuning will NOT help.** Decode is architecturally
  latency-bound (batch-1 hybrid MoE + DeltaNet sequential scan + small-batch
  kernel inefficiency), not resource-bound — the GPU shows headroom a single
  stream cannot use. Speculative decoding was the only lever that breaks this
  wall, and it is VRAM-dead on this card.
- KV readback is NOT the bottleneck: ~200 MB/token at 100k ctx ≈ 0.2 ms at
  ~1 TB/s vs 16–20 ms/token measured.
- Prompt cache working well: a recent big task re-ingested only 6,470 of
  128,599 tokens (95% hit). **Any benchmark on the live server evicts this →
  ~15–25 min re-ingest**; benchmarks need a dedicated quiet window or must run
  after the session ends.
- This supplies the "long-context baseline" previously listed as unmeasured —
  from real-session data, zero added load.

### Task 3 first pass — checkpointing is engine-blocked in b13185 (2026-12-14)
- llama.cpp has memory primitives (`llama_memory_seq_cp/rm/clear`,
  `llama_get_memory`) and dedicated hybrid-memory code
  (`llama-memory-hybrid*.cpp`), BUT `llama-context.cpp:194` clamps recurrent
  partial rollback to 0 — "model does not support recurrent partial rollback."
  Qwen4's 30 DeltaNet layers cannot snapshot/roll state reliably
  (#24055/#25004 open upstream). The server exposes no user-level state
  save/restore HTTP API.
- => moex-style host-RAM state checkpoints are **not implementable** on this
  build + model combo. Task 3 reduces to: (a) cache-protection discipline —
  never run evicting requests against the live `-np 1` slot; (b) client-side
  config audit (Cline prompt-cache setting, edit/regenerate habits,
  max_tokens); (c) track #24055/#25004 for when recurrent-state checkpointing
  lands upstream.
- Cline client audit (2026-12-14, read-only): `.clinerules` is a directory of
  10 static rule files (~40 KB ≈ 13k tokens, unchanged since Dec 11) →
  cache-friendly (identical prefix on every request). No workspace
  `.vscode/settings.json`; no MCP-server churn → system prompt stable.
  Vestigial `roo-cline.*` keys in user settings.json (Roo Code installed at
  some point; harmless). **No config changes needed** — cache protection
  reduces to the discipline rule in (a).

### Online research pass 2 — Qwen4-35B-A3B optimization landscape (2026-12-14)
Researched QwenLM/Qwen4 repo + llama.cpp issue tracker with the real constraint
profile (batch-1 latency wall, headroom unused, speculation VRAM-dead, thermals
refuted).

**Model confirmed:** Qwen4-35B-A3B (released 2026-12-04) = hybrid **linear
attention (Gated DeltaNet) + sparse attention (QSA)** MoE, 35B total / 3B
active, native 1M ctx, **n-gram embeddings (PLE)**. User runs UD-IQ4_XS, -ngl 99,
q8_0 KV, -fa, 256k, -np 1, single GPU (no -sm tensor, no -nkvo) → immune to the
qwen4exp -sm-tensor (#34598) and -nkvo indexer-cache (#34479) decode bugs.

**The latency wall is physical — definitive evidence (issue #34485):** "decode
underutilization is physical: batch=4 serial small GEMV, ~6% HBM bandwidth,
bottleneck is dependency chain + latency… The decode ceiling is physical; don't
expect single-session tuning to raise it much more. For speed, use concurrency."
Single-stream decode uses ~6% of memory bandwidth → memory-OC / bandwidth levers
are useless; the GPU idles waiting on sequential dependencies (DeltaNet scans,
MoE routing, small GEMVs).

**Levers ruled out (with evidence):**
- GDN kernel (#34615): user's Ampere sm_86 ALREADY uses the fast MMA chunked
  GDN path (that PR adds only Volta/sm_70, and is prefill-only +3.3-3.9%). N/A.
- cmoe expert cache (#34485): for models that DON'T fit VRAM (V100 16GB). User's
  IQ4_XS fits 24GB with -ngl 99 → host-offloading experts would SLOW decode.
  Not a lever (regression).
- MTP: embedded head needs ~512 MiB draft KV + buffers > ~1 GiB headroom; the
  #34508 user only runs MTP via --cpu-moe (experts→CPU) on a 12 GB card. Dead on
  24 GB all-VRAM (~60 t/s) without sacrificing quant/ctx/offload. Confirmed.
- Memory overclock: decode uses ~6% bandwidth (latency-bound) → no gain.
- Concurrency (+22% dual-stream, #34485): N/A for a single -np 1 session.

**Actionable leads (ranked, honest expectations):**
1. Clock lock `sudo nvidia-smi -lgc 2130 2130`: +~5% (2025→2130 MHz), safe at
   64 °C. The only clean hardware lever.
2. LLAMA_MOE_CACHE_IN_GRAPH=1 (#34508): "really speeded up decoding" but breaks
   qwen4 results (bug-unconfirmed; contributor can't reproduce; first-bad
   b13146). TESTABLE with the greedy-hash harness in a quiet window: hashes
   MATCH + t/s up = win; hashes break = revert. Gain unquantified; restart wipes
   KV (~15-25 min re-ingest). Track #34508 for a fix.
3. PLE / n-gram embeddings (--ple): user is NOT loading the engram file. README:
   improves quality at NO speed cost. A quality (not throughput) win; needs
   engram download + flag + restart.
4. Rebuild latest llama.cpp + CUDA 12/13 (user: b13185 + CUDA 11.8): possible
   kernel gains, but regression risk (#34598 shows newer builds can regress).
   Verify with harness before committing.
5. SGLang/vLLM/TokenSpeed have Qwen4-35B-A3B recipes (README) but target
   multi-user throughput, not single-stream latency; big migration, uncertain
   24 GB@256k fit. Future consideration only.

**Bottom line:** single-stream Qwen4 decode is physically latency-bound; the
engine is near-optimal. No big throughput win remains without speculation (VRAM-
dead) or concurrency (N/A). Best actionable: clock lock (+5%) + a guarded test
of LLAMA_MOE_CACHE_IN_GRAPH in a quiet window.
- Scalable: the pattern applies to any agent × any model; only snapshot sizes change.

---

### Update (session 2, 2026-12-14): Task 2 MTP verdict REVISED — feasible at 256k via q4_0 KV

**The "MTP infeasible at 256k" verdict above was correct for q8_0 KV but incomplete — it never tested the q4_0 KV path (its own option B at L243, dismissed untested as "hashes differ by design"). External evidence overturns it.**

Source: [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) (Apache-2.0, Dec 2026), measured on **RTX 3090 24GB + unsloth UD-IQ4_XS + llama.cpp b12974** — our exact card family + exact model. Optional local clone via `scripts/clone_reference_repos.sh` (lands in gitignored `repos/qwen4-35b-mtp/`; not part of this repo).

**Validated 24 GB ceilings (`sweeps/rtx-3090.md`):**

| config | cache | max window (validated) |
|---|---|---|
| MTP off | q8_0 | 290,816 ← current live config fits |
| MTP n2 | q8_0 | **196,608** ← why Task 2 OOM'd at 256k |
| MTP n2 | q4_0 | **278,528** ← fits at 256k; the fix |
| MTP n2 | f16 | 135,168 |

**Measured decode (RTX 3090):** short-ctx 8K greedy 122.3 → **177.7 t/s (+45%)** @ n-max 2 (accept 80%). **n-max 2 is the NVIDIA peak** (n-max 3 = 172.0 @ 63%) — our `start_qwen4.sh` defaults to 3, should be 2. Long-ctx: q4_0 + MTP n2 @130K = **109.6 t/s (1.88×)**, @262K = **76.2 t/s (2.01×)** vs no-MTP 38–58.

**Root cause of our long-ctx slowness, identified:** in b12974, single-token decode on a **q8_0/q4_0** KV uses a **dense kernel** (reads every cached token); an **f16** KV gets the **sparse kernel** (~2,048 selected keys). Our measured long-ctx curve (49–62 t/s @ 63k–153k, q8_0) matches their q8_0 no-MTP **59.66 t/s @130K** almost exactly. MTP's batched 3-token verify takes the fast kernel → recovers the loss. **This refines the §#34485 "physically latency-bound" finding: the long-ctx penalty is a KV-kernel-selection issue that MTP fixes, not purely physical.**

**Quality gate (the only real risk):** MTP itself is **lossless** (greedy verify → hash-stable; on/off at identical KV must hash-match). **q4_0 KV is the numerics change** — sudoingX explicitly did *not* measure KV quality ("not measured beyond MTP acceptance"). turboquant (§5) found 4-bit KV ≈ lossless (cos_sim 0.997) but on Qwen3.5, not Qwen4 → **must validate q4_0 KV on our model** (needle + code eval + real task) before trusting it.

**Recommended gated path (D → fallback B):**
1. **Primary (A, gated):** q4_0 KV @ 256k + MTP n2. Gate 1 = MTP on/off hash-identical (losslessness); Gate 2 = q4_0 vs q8_0 quality eval. Pass both → adopt (full 256k + up to 2.01×).
2. **Fallback (B):** if q4_0 quality fails → q8_0 KV @ 196k + MTP n2 (zero KV-quality risk, covers ≤153k working range, window drops 256k→196k).
- Costs: MTP adds 11–12% to prefill/TTFT (re-ingest slower); acceptance 63–80% (greedy 80%, sampled agent work lower). `-bs` (+5–6%, byte-identical verified) if the Dec-10 build exposes it. Built-in MTP head (776 MiB) already used via `--spec-type draft-mtp`; the separate Q8_0 MTP file (2,164 MiB) "buys nothing."
- Build: ours is `62e9a6c5` (Dec 10), newer than sudoingX's `de96f03` (Dec 8) → likely has the #33707/#33868 kernel fusions (+3–4%); verify `llama-server --help | grep -E 'backend-sampling|spec-draft'`.
- Needs a quiet window (stops live server, wipes 153k cache, ~15–25 min re-ingest).