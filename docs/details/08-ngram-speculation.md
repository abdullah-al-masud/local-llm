# 08 — ngram Speculation

Related: [README](README.md) · [Speculative decoding](06-speculative-decoding.md) ·
[MTP](07-mtp.md) · [Speed modes](10-speed-modes-and-launch.md)

ngram speculation (a.k.a. **prompt lookup decoding**) is the one technique
that works on *every* model with *zero* extra memory. This doc explains its
mechanism, parameters, when it pays off, and how to read its behavior.

---

## 1. Mechanism: copy what repeated itself

The drafter has no weights at all. It uses the context itself:

1. Take the last **w** tokens of the current context (the *match window*).
2. Search **earlier in the context** for an identical w-token sequence.
3. If found at position *j*, propose the tokens that **followed** it there
   (up to n-max tokens) as the draft.
4. The target model verifies them exactly as in [doc 06 §3](06-speculative-decoding.md) —
   lossless, same acceptance rules.

```mermaid
flowchart TD
    CTX["current context:<br/>... def validate(settings):<br/>     return True<br/><br/>def validate"] --> MATCH["match window w = 'def validate'<br/>(last w tokens)"]
    MATCH --> SEARCH["search earlier context for<br/>the same w-token sequence"]
    SEARCH --> FOUND{"found at j?"}
    FOUND -- yes --> PROP["propose tokens that<br/>followed j earlier:<br/>'(' 'settings' ')' ':'"]
    FOUND -- no --> NONE["no proposal this step<br/>(fall back to normal decode)"]
    PROP --> VERIFY["target verifies the proposal<br/>(one parallel pass, doc 06)"]
    VERIFY --> ACC{"agrees?"}
    ACC -- yes --> WIN["several tokens gained<br/>for free"]
    ACC -- no --> LOSE["discard; pay only the<br/>tiny matching cost"]
```

Worked example (code): the context contains `def validate(settings):`
earlier. The model has just written `def validate`; the matcher finds the
earlier occurrence and proposes `( settings ) :` — almost certainly correct,
because the same function signature appears again. All four verified in one
pass.

## 2. Why it's lossless (and nearly free)

Verification is identical to any speculation scheme: accepted tokens are
exactly what the target would have produced; rejections fall back to normal
sampling ([doc 06 §4](06-speculative-decoding.md#4-why-it-never-hurts-quality-losslessness)).
Costs:

- **VRAM**: zero — no extra weights, no extra KV (draft proposals are
  verified against the main cache; rejected positions roll back as usual).
- **Compute**: a CPU-side string/token match per step — negligible.
- **Risk**: none to quality; worst case is a wasted proposal.

## 3. Parameters

llama.cpp exposes ngram speculation via `--spec-type ngram-mod` (or
`ngram-simple`), with knobs like:

| Knob | Meaning | Trade-off |
|------|---------|-----------|
| match window *w* (`--spec-ngram-size`) | how many tokens must match | larger *w* = more precise but rarer matches; smaller *w* = more hits, noisier proposals |
| min proposals | skip drafting when context too short | avoids degenerate matches |
| n-max | max tokens proposed per step | same draft-length trade-off as [doc 06 §7](06-speculative-decoding.md#7-tuning-draft-length--our-flags) |

## 4. When it shines, when it doesn't

Acceptance depends entirely on **how repetitive the work is**:

| Content | Acceptance | Why |
|---------|-----------|-----|
| Code editing / refactoring | **high** | identifiers, signatures, and blocks repeat constantly |
| Quoting, pasting, RAG-grounded answers | **high** | the answer text literally exists earlier in context |
| Agent loops re-reading similar history | **high** | long shared prefixes |
| Structured output (JSON, tables, templates) | **high** | boilerplate repeats |
| Novel prose, translation, first-draft creative writing | **low → ~0** | nothing to copy; you pay only the tiny match cost |

This content dependence is visible in our own logs: across tasks on this
system, draft acceptance ranges from ~0.67 (open prose) to ~0.99
(repetitive/structured) — the same spread ngram exhibits.

## 5. Comparison with the other drafters

| Property | ngram | MTP (doc 07) | draft-model spec |
|----------|-------|--------------|------------------|
| Works on any architecture | ✅ | ❌ (needs trained heads) | ❌ (needs matching draft) |
| Extra VRAM | none | tiny | draft model size |
| Extra download | no | no | yes (DFlash/DSpark GGUF) |
| Acceptance on code/repetition | high | high | medium |
| Acceptance on novel prose | low | medium | medium |
| Quality risk | none (verified) | none | none |
| Drafter "intelligence" | pattern copying only | trained prediction | small model |

ngram's weakness (no understanding) is exactly its strength (no failure
modes, no memory). It is the **universal fallback** in the planned
capability-based speed system (Layer A): every model gets *some*
speculation option even with no MTP heads and no companion draft.

## 6. Reading it in the logs

The same per-task line as MTP appears when ngram spec is active:

```
draft acceptance = 0.xxxxx ( a accepted / b generated), mean len =  x.xx
```

- Low acceptance with ngram simply means the content wasn't repetitive —
  not a misconfiguration.
- If acceptance is ~0 *and* you're slower than baseline, the match window
  or n-max is mistuned for the workload; shrink *w* or reduce n-max.
- Compare `tg` tok/s across tasks to see the workload dependence directly.

## 7. Where it fits in our modes

The launcher's **ngram speed mode** applies a tuned bundle (KV settings +
`-bs` + ngram spec args) and is offered for every model — it's the mode
that will become the default for non-MTP models once Layer A lands
([SPEED_MODES_AND_AUTOMATION](../SPEED_MODES_AND_AUTOMATION.md)). Baseline
mode runs with no speculation at all; maxspeed uses MTP where available
([doc 10](10-speed-modes-and-launch.md)).
