# 06 — Speculative Decoding

Related: [README](README.md) · [Token speed](04-inference-and-token-speed.md) ·
[MTP](07-mtp.md) · [ngram](08-ngram-speculation.md) · [Speed modes](10-speed-modes-and-launch.md)

This doc explains speculative decoding from first principles: why it works,
exactly how the draft-verify loop runs, why it never changes model output,
how acceptance rate translates into speedup, and where drafters come from.

---

## 1. The baseline problem: one token per memory read

Autoregressive generation emits **one token per forward pass**. In a
single-user, batch-1 setting, each pass reads essentially all *active*
weights from VRAM once, does the math, and stalls waiting for the next
bytes. The GPU's compute units are mostly idle — decode is
**memory-bandwidth-bound** ([doc 04](04-inference-and-token-speed.md)).

Concrete shape on this testbed: ~20 GB of active weights at 4-bit against
~1 TB/s-class bandwidth puts a ceiling around ~50 tok/s; measured decode is
25–55 tok/s. The model isn't "thinking slowly" — it's **waiting on memory**.
Any technique that gets more tokens out of each memory read is a win.

## 2. The asymmetry that makes speculation work

**A forward pass over K tokens costs nearly the same as a pass over 1
token, for small K.**

Why: the weight read dominates the pass. Once the weights are streamed in,
processing 3 candidate tokens reuses them — the extra matrix rows ride
along at near-zero marginal cost until *compute* becomes the bottleneck
(large K or large batch). So:

```mermaid
flowchart TD
    subgraph ONE["baseline pass (1 token)"]
        W1["read all active weights<br/>~20 GB"] --> M1["math for 1 token<br/>(GPU mostly idle)"]
        M1 --> T1["emit 1 token"]
    end
    subgraph VER["verify pass (K candidates)"]
        W2["read the SAME weights<br/>~20 GB"] --> M2["math for K tokens<br/>(still cheap vs the read)"]
        M2 --> TK["emit up to K+1 tokens<br/>(accepted prefix + 1 resample)"]
    end
```

If we can **cheaply guess** the next few tokens and then verify all guesses
in one pass, each pass can yield 1…K+1 tokens instead of exactly 1. The
guessing must be much cheaper than the pass — that's the whole game.

## 3. The draft-verify loop, step by step

```mermaid
flowchart TD
    S1["1. DRAFT: drafter proposes k candidate<br/>tokens for positions n+1 .. n+k"] --> S2["2. VERIFY: target model runs ONE<br/>forward pass over context + candidates"]
    S2 --> S3["3. COMPARE: at each position, does the<br/>target agree with the draft?"]
    S3 --> S4["4. ACCEPT the agreeing prefix.<br/>At the FIRST disagreement, drop the<br/>draft from there and sample the<br/>correct token from the target"]
    S4 --> S5["5. APPEND accepted tokens + resample<br/>to the context, advance, repeat"]
    S5 --> S1
```

Worked example (draft length 3):

| Step | Draft | Target's own choice | Result |
|------|-------|--------------------|--------|
| pos n+1 | `the` | `the` | ✅ accepted |
| pos n+2 | `cat` | `cat` | ✅ accepted |
| pos n+3 | `sat` | `skipped` | ❌ rejected → sample `skipped` from target |
| outcome | | | **3 tokens in one pass** (`the cat skipped`) |

Best case: all k accepted plus one resampled token → **k+1 tokens per
pass**. Worst case: rejection at position 1 → 1 token, i.e. baseline speed
*minus* the draft overhead. Speculation's payoff is entirely a function of
how often drafts agree with the target.

## 4. Why it never hurts quality (losslessness)

**Greedy decoding:** accept a draft token iff it equals the target's argmax
at that position. The emitted sequence is then *identical* to what the
target would have produced token-by-token.

**Stochastic sampling:** plain "accept if equal" would bias the output
toward the drafter. The correct rule is **rejection sampling**:

1. Accept draft token *d* with probability `min(1, p_target(d) / p_draft(d))`.
2. On rejection, resample from the corrected distribution
   `max(0, p_target − p_draft)` normalized (the part of the target the
   drafter *under*-covers).

This procedure is provably distribution-preserving: the output statistics
match plain target sampling exactly. Speculation changes **speed, not
semantics**.

Caveats: "lossless" assumes the drafter sees the same context and the
implementation is correct. A buggy draft path (or a grammar-constraint
mismatch — see §9) can still corrupt output, which is why quality evals
are re-run after any speculation change ([doc 11](11-benchmarks-and-evals.md)).

## 5. The math: acceptance rate drives everything

With per-token acceptance probability *p* and draft length *k*, the
expected tokens per pass (greedy-style acceptance) is:

```
E[tokens] = 1 + p + p² + … + p^k = (1 − p^(k+1)) / (1 − p)
```

and realized speedup ≈ `E / (1 + k·r)`, where *r* is the draft+verify
overhead relative to a baseline pass.

| p (acceptance) | k=2 → E | k=3 → E | note |
|----------------|---------|---------|------|
| 0.5 | 1.75 | 1.88 | weak drafter; overhead eats much of it |
| 0.7 | 2.38 | 2.67 | typical ngram/code mix |
| 0.9 | 2.71 | 3.44 | MTP-class drafter |

Two observations:

- **p^k decays fast** — each extra draft position is only kept if *all*
  previous ones agreed *and* this one matches. Hence diminishing returns
  on long drafts, and why adaptive schemes shrink *k* when acceptance sags.
- **Theoretical ceiling ≠ measured speedup.** Our measured maxspeed gain is
  **+24–61%** ([doc 04](04-inference-and-token-speed.md)), below the ~2.7x
  ceiling, because *r* is non-zero (draft compute, KV rollback for rejected
  positions, bookkeeping) and *p* varies with content.

## 6. Where the drafter comes from — taxonomy

```mermaid
flowchart TD
    ROOT["drafter options"] --> A["separate draft model<br/>(small model drafts, target verifies)"]
    ROOT --> B["built-in heads<br/>MTP — trained inside the model"]
    ROOT --> C["companion draft GGUF<br/>author-shipped matched draft<br/>(DFlash2, DSpark)"]
    ROOT --> D["retrieval / ngram<br/>copy repeated patterns from context"]
    ROOT --> E["self-speculative<br/>early-exit / layer-skip drafts"]
    B --> B2["Qwen4-35B-A3B here<br/>see doc 07"]
    C --> C2["GLM-5.4 DFlash2, Kimi K3.1 DSpark<br/>see doc 06 §6 table below"]
    D --> D2["works on ANY model<br/>see doc 08"]
```

| Drafter | How it guesses | Extra memory | Acceptance quality | In this repo |
|---------|----------------|--------------|--------------------|--------------|
| Separate draft model | small model proposes | draft weights + its own KV | medium | not used |
| **MTP heads** | extra prediction heads in the same file | tiny (heads only) | **high** (trained for it) | Qwen4 — [doc 07](07-mtp.md) |
| Companion draft GGUF | author-shipped small draft matched to target | draft file size | medium-high | GLM/Kimi families |
| **ngram / prompt lookup** | copy continuations of repeated context patterns | **zero** | text-dependent | universal fallback — [doc 08](08-ngram-speculation.md) |
| Self-speculative | prefix of the target's own layers | zero | medium | not used |
| Medusa/EAGLE-style heads | trained extra heads on top | small-medium | medium-high | not used |

## 7. Tuning draft length — our flags

The maxspeed bundle uses:

```
--spec-type draft-mtp --spec-draft-n-max 2
--spec-draft-n-ubatch 64 --spec-draft-sampling greedy
```

- **`--spec-draft-n-max 2`** — propose up to 2 tokens. At our measured
  acceptance (~0.7–0.9), k=2 sits near the sweet spot of E vs overhead;
  k=3 is an open A/B question in the memory-bank.
- **`--spec-draft-sampling greedy`** — the drafter always takes its argmax,
  maximizing agreement under greedy-like decoding; stochastic acceptance
  (§4) applies when temperature is raised.
- **`--spec-draft-n-ubatch 64`** — batch size for the draft passes.
- Too-large *k*: wasted verification on rejected tails. Too-small *k*:
  capped gain. The right *k* depends on *p*, which depends on content and
  drafter type.

## 8. Interactions with the rest of the system

- **Batch size**: speculation pays at **low batch** (agent loops, single
  user). At large batch, verification becomes compute-bound and the
  "free riders" effect shrinks.
- **KV cache**: accepted tokens append K/V as usual; K/V written for
  *rejected* draft positions must be rolled back — llama.cpp handles this,
  and it's part of why deep-context draft memory matters (finding F-002,
  [doc 07](07-mtp.md#4-the-f-002-bug-and-patch)).
- **VRAM**: drafters compete with context for memory
  ([doc 05](05-context-window-and-kv-cache.md)). MTP heads are tiny;
  separate draft models are not.
- **Quality evals**: speed and quality are measured on separate axes;
  after any spec change, re-run LCB/HumanEval to confirm losslessness in
  practice ([doc 11](11-benchmarks-and-evals.md)).

## 9. Reading acceptance from the logs

llama-server prints per completed task:

```
draft acceptance = 0.69455 ( 2881 accepted / 4148 generated), mean len =  2.39
```

- **acceptance** — fraction of proposed draft tokens accepted.
- **mean len** — mean tokens produced per draft round, bounded by
  `[1, n-max + 1]` (accepted prefix + resampled fallback). 2.39 with
  n-max 2 means ~1.4 extra tokens per pass on average.
- Compare `tg` tok/s in the same log with spec on/off for the realized
  speedup.

Observed range across tasks on this system: **0.67–0.99** — content-driven
(code/repetitive high, novel prose low). A near-zero acceptance means the
drafter is useless for that content and you're paying overhead.

## 10. Failure modes and diagnostics

| Symptom | Cause | Where |
|---------|-------|-------|
| Slower than baseline | acceptance ≈ 0 (drafter can't predict this content) | §5, §9 |
| Fails at load | drafter architecture unknown to the build | [doc 03](03-llama-cpp-and-server.md) |
| OOM at load with spec on | draft KV/ctx memory on top of deep ctx | [doc 07](07-mtp.md) (F-002) |
| Spec silently disabled | sampler/grammar incompatibility (`backend sampling is not compatible with grammar` log line) | §4 |

## 11. Next

- MTP in depth: [doc 07](07-mtp.md)
- ngram in depth: [doc 08](08-ngram-speculation.md)
- How the modes bundle these: [doc 10](10-speed-modes-and-launch.md)
