<!-- docs/performance/DIAGRAMS.md -->
# Diagrams — LLM Inference Performance

> Visual explanations of the mechanisms behind the numbers. Mermaid diagrams
> render in VS Code (Markdown Preview Mermaid) and GitHub; ASCII charts render
> everywhere.

## 1. How MTP speculative decoding works (the speed source)

Qwen4-35B-A3B ships an **embedded MTP (multi-token prediction) head**. Instead of
generating 1 token per expensive forward pass, the MTP head *drafts* n=2 candidate
tokens, and the target model *verifies* both in a single batched pass. Accepted
drafts = up to 3 tokens per step → **2–3× throughput**, and it's **lossless**
(greedy verification, bit-exact).

```mermaid
flowchart TD
    A["Current context + prompt"] --> B["MTP draft head (nextn, 776 MiB)<br/>proposes n=2 candidate tokens"]
    B --> C["Target model VERIFIES both in ONE batched forward pass<br/>(batched verify uses the fast sparse KV kernel)"]
    C --> D{"Accept?"}
    D -->|"accept (89% measured)"| E["Keep draft tokens → up to 3 tokens/step"]
    D -->|reject| F["Discard draft, fall back to target's own token"]
    E --> G["Next step: draft again from accepted tokens"]
    F --> G
    G --> A
    style C fill:#e8f5e9
    style D fill:#fff3e0
```

**Why it beats the latency wall:** single-stream decode is latency-bound (~6% HBM
bandwidth, issue #34485). MTP packs more tokens into each latency-bound step.
**Key kernel insight** (sudoingX): single-token decode on q8_0/q4_0 KV uses a
*dense* kernel (reads every cached token); the **batched** MTP verify uses the
*fast sparse* kernel → recovers the long-context loss.

## 2. VRAM budget — why max-speed uses LESS memory than baseline

Counter-intuitive: adding MTP *reduced* VRAM, because q4_0 KV is ~725 MiB smaller
than q8_0, more than paying for the MTP draft.

```
24,564 MiB total (RTX 3090 Ti)

BASELINE  (q8_0 KV, no MTP)
used 23,492 |████████████████████████████████████████░░| ~1,072 free
  weights(IQ4_XS) ~19.6 GiB + q8_0 KV @256k + compute buffers

MAX-SPEED (q4_0 KV + MTP n2 + -bs)
used 22,957 |███████████████████████████████████████░░░| ~1,607 free
  weights(same) ~19.6 GiB + q4_0 KV @256k (−725 MiB) + MTP draft (+~400 MiB)

  ⇒ q4_0 KV savings (725) > MTP draft cost (~400) ⇒ net −725 MiB, more headroom
```

> ⚠ **But headroom ≠ depth safety.** The MTP draft context's memory *grows with
> context depth* (it inherits `n_ctx`). At ~130k tokens the draft can't get a
> memory slot → OOM (F-002). Fitting at startup ≠ surviving deep sessions.

## 3. KV-cache type trade-off (the lever that unlocked MTP)

KV cache type decides (a) how much VRAM the 256k window costs, and (b) whether
MTP fits. From sudoingX `sweeps/rtx-3090.md` (validated on RTX 3090 24 GB):

| KV cache | MTP n2 max window | Fits 256k? | Quality | Used by us |
|---|---|---|---|---|
| f16 | 135,168 | ❌ | best | no |
| **q8_0** | **196,608** | ❌ (OOM @256k = F-001) | high | **baseline (live)** |
| **q4_0** | **278,528** | ✅ | within ~3% of f16 @1K depth¹ | max-speed (F-002 risk) |

¹ sudoingX did **not** measure Qwen4 KV quality beyond MTP acceptance; turboquant
found 4-bit values ≈ lossless (cos_sim 0.997) on Qwen3.5. User waived quality here.

```mermaid
flowchart LR
    Q["KV cache choice @ 256k + MTP n2"] --> F["f16: 135k ❌"]
    Q --> Q8["q8_0: 196k ❌ (F-001 OOM)"]
    Q --> Q4["q4_0: 278k ✅ fits"]
    Q4 --> R["⚠ F-002: draft ctx OOM at ~130k depth on b13185"]
    style Q4 fill:#e8f5e9
    style R fill:#ffebee
```

## 4. Which config to run — decision tree

```mermaid
flowchart TD
    A["Serve Qwen4-35B-A3B on 24 GB"] --> B{"Expected session depth?"}
    B -->|"Deep (>130k tokens)"| D["✅ BASELINE: q8_0, no MTP<br/>stable · ~50–62 t/s sustained"]
    B -->|"Short/medium (≤100k)"| C{"Stability required?"}
    C -->|"Yes (production / long run)"| D
    C -->|"No (experiments, speed test)"| E["⚡ MAX-SPEED: q4_0 + MTP n2 + -bs<br/>+24–61% decode (warm) · launcher default"]
    E --> F{"llama.cpp build?"}
    F -->|"b13200+/master"| G["Re-validate under REALISTIC load<br/>(long ctx + sampled + grammars)"]
    F -->|"b13185 + draft-ctx patch (current)"| H["✅ F-002 mitigated: deep ctx degrades<br/>gracefully to baseline speed (no crash)"]
    style D fill:#e8f5e9
    style E fill:#fff3e0
    style H fill:#ffebee
```

## 5. Failure mechanism — how F-002 happened despite passing benchmarks

```mermaid
flowchart TD
    A["Server start: MTP draft ctx allocated<br/>q4_0 KV @256k → 22,957 MiB → FITS ✅"] --> B["Short greedy benches ≤512 tok<br/>pass · 89% acceptance ✅"]
    B --> C["Real agent session grows<br/>63k → 130k+ tokens"]
    C --> D["MTP draft ctx memory GROWS with depth<br/>(inherits target n_ctx — #27569)"]
    D --> E{"At ~130k: draft needs memory<br/>for a 1024-token attention batch"}
    E --> F["❌ failed to find a memory slot for batch<br/>failed to process speculative batch ×24"]
    F --> G["125k-token task cancelled → server exits<br/>→ REVERT to baseline"]
    style A fill:#e8f5e9
    style B fill:#e8f5e9
    style F fill:#ffebee
    style G fill:#ffebee
```

**The trap:** every validation step (startup, short bench, probe) passed because
none reached ~130k context. Only real long-session traffic exposed the draft's
depth-dependent memory growth. **Lesson:** gate speed changes with a long-context
check, not just greedy short prompts.

## 6. The day's journey (2026-12-14)

```mermaid
timeline
    title Max-speed attempt — full timeline
    section Morning (session 1)
        07:59 : baseline bench (F-003: code_greedy empty)
        09:08 : plain2 re-measure ~134 t/s
        09:23 : MTP q8_0 startup OOM (F-001)
    section Afternoon (session 2)
        research : q4_0 KV unlocks MTP @256k (sudoingX ceilings)
    section Evening (session 3)
        17:16 : clean baseline re-run (120/121/117 t/s)
        17:24 : switchover → MTP q4_0 + -bs (22,957 MiB)
        17:27 : maxspeed bench +24–61% decode (warm)
        17:31 : probe → 217 t/s peak, 89% acceptance
        17:37 : F-002 deep-context OOM begins (24×)
        18:05 : revert to baseline (live, stable)
```