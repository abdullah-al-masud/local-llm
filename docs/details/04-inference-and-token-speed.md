# 04 — Inference & Token Speed

Related: [README](README.md) · [KV cache](05-context-window-and-kv-cache.md) ·
[Speculative decoding](06-speculative-decoding.md) · [Benchmarks](11-benchmarks-and-evals.md)

This doc explains how a model "thinks" at the mechanical level — tokens,
the two inference phases, why decode is slow, the roofline intuition behind
every optimization in this repo, and exactly which numbers we measure.

---

## 1. Tokens — the unit of everything

Models read and write **tokens**, not words or letters. A tokenizer splits
text into pieces from a fixed vocabulary (~150k entries for Qwen4):

- 1 token ≈ 0.75 English words ≈ 3–4 characters
- `"unbelievable"` → maybe 3 tokens; `" the"` → 1 token; code is denser
- Common phrases may be single tokens; rare words split into many

Everything in this system is counted in tokens: speeds (tok/s), context
windows (256k), KV cache size, benchmark volumes. When a log says
`n_tokens = 65941`, that's prompt + output tokens for the task.

## 2. The two phases of inference

Every request goes through two mechanically different phases:

```mermaid
flowchart LR
    P["prompt<br/>(your message)"] --> PRE["PREFILL<br/>all prompt tokens processed<br/>in ONE parallel batch<br/>(compute-bound)"]
    PRE --> KV["KV cache filled<br/>(doc 05)"]
    KV --> DEC["DECODE<br/>tokens generated ONE AT A TIME<br/>(memory-bandwidth-bound)"]
    DEC -->|"each token appended<br/>to KV cache"| DEC
    DEC --> OUT["response"]
```

### Prefill (prompt processing)

All prompt tokens flow through the network **in parallel** — big batched
matrix multiplies. The GPU's compute units are the bottleneck here, and it
has plenty of work, so prefill throughput is high (hundreds to thousands of
tok/s). This phase determines **TTFT** and builds the KV cache
([doc 05 §5](05-context-window-and-kv-cache.md#5-ttft--time-to-first-token)).

### Decode (generation)

Output tokens are produced **one at a time**: to emit token N, the model
must read its weights (or the active experts, for MoE) from memory once.
Between math bursts, the GPU waits on memory. Decode throughput is the
number everyone quotes ("tok/s"), and it's the slow half.

## 3. Why decode is slow: the roofline intuition

Every operation has an **arithmetic intensity** = FLOPs per byte moved from
memory.

- **Prefill** (batch of n tokens): intensity ∝ n — high. Compute-bound.
- **Decode** (batch of 1): intensity ≈ 2 FLOPs per weight byte — very low.
  Memory-bandwidth-bound: the GPU finishes the math for a token long
  before the next byte arrives.

```mermaid
flowchart TD
    R["roofline: performance = min(peak FLOPS, bandwidth × intensity)"] --> A["prefill: intensity high<br/>→ FLOPS-limited (fast per token)"]
    R --> B["decode: intensity ~2<br/>→ BANDWIDTH-limited (slow per token)"]
    B --> C["therefore: fewer bytes per token = faster.<br/>quantization (doc 02), MoE (doc 01),<br/>speculation (doc 06) all reduce<br/>bytes-or-reads per emitted token"]
```

This single fact explains most of the repo's design:

- **Quantization helps speed** — 4-bit = 4x fewer bytes streamed per token.
- **MoE helps speed** — only ~3B of 35B parameters read per token.
- **Speculative decoding helps enormously** — verifying 3 candidates costs
  about the same one weight-read as emitting 1 ([doc 06 §2](06-speculative-decoding.md#2-the-asymmetry-that-makes-speculation-work)).
- **Batch size barely matters for one user** — the weight read is shared by
  the whole batch, so batching helps *throughput* (many users), not single-
  stream latency.

## 4. The decode loop, mechanically

```mermaid
sequenceDiagram
    participant M as weights (VRAM)
    participant C as KV cache (VRAM)
    participant G as GPU compute
    loop per emitted token
        G->>M: read active weights (the expensive part)
        G->>C: read cached K of ALL previous tokens
        C-->>G: attention output (doc 05 §4)
        G->>G: matmuls, sampling
        G->>C: append new token's K,V
        G-->>G: emit token → next step
    end
```

Two reads dominate per step: **weights** (constant size) and **cached keys**
(grows with context). That's why decode tok/s falls as conversations grow
even with unchanged settings — visible in your logs as `tg` dropping from
~54 to ~25 t/s across a long task.

## 5. How we measure speed

`scripts/eval/speed/bench_llm.py` (and `benchmark_all.sh` fleet-wide) sends
standardized prompts to the server and reports:

| Metric | Meaning | Phase |
|--------|---------|-------|
| **prompt eval tok/s** | prefill throughput | prefill |
| **decode (eval) tok/s** | generation throughput — headline number | decode |
| tokens generated | volume of the test response | — |
| wall time | total request duration | both |

llama-server logs the same per request in `~/llama-server-mtp.log`:

```
prompt eval time =  1646.68 ms /  3720 tokens (  0.44 ms per token, 2259.09 tokens per second)
       eval time =  2854.03 ms /   180 tokens ( 15.94 ms per token,   62.72 tokens per second)
      total time =  4500.71 ms /  3900 tokens
draft acceptance =  0.86364 (  114 accepted /   132 generated), mean len =  2.73
```

- The `0.44 ms/token, 2259 t/s` line is prefill — note how fast it is when
  the prefix is cached (prompt caching hit).
- `tg` / `tg_3s` lines during generation show instantaneous decode speed.
- **TTFT ≈ prompt_tokens ÷ prompt_eval_speed** plus queue/network.

Measured reference points (Qwen4-35B-A3B IQ4_XS, full offload, 24 GB):

| Config | Decode tok/s (approx) |
|--------|----------------------|
| baseline (q8_0 KV, no spec) | ~35–45 |
| maxspeed (MTP + q4_0 KV + `-bs`) | +24–61% over baseline |

Exact numbers vary with context length and content (spec acceptance); the
harness records per-run values so comparisons are apples-to-apples
([doc 11](11-benchmarks-and-evals.md)).

## 6. Inference efficiency — what "good" means here

For this hardware class, efficiency is judged by four numbers together:

1. **Decode tok/s** at your *working* context length (not just 1k tokens).
2. **VRAM headroom** — how much context fits before OOM ([doc 05](05-context-window-and-kv-cache.md)).
3. **Quality per benchmark** — speed is worthless if answers degrade
   ([doc 11](11-benchmarks-and-evals.md)).
4. **Power draw** — `power_logger.py` records W during runs; MoE at 4-bit
   is unusually efficient (few active params, few bytes moved).

The maxspeed mode exists to move all four at once — see
[doc 10](10-speed-modes-and-launch.md).

## 7. Glossary of speed terms you'll see

| Term | Meaning |
|------|---------|
| **TTFT** | time to first token (prefill-dominated) — [doc 05 §5](05-context-window-and-kv-cache.md#5-ttft--time-to-first-token) |
| **ITL / per-token ms** | inter-token latency during decode (the `ms per token` log field) |
| **tg / tg_3s** | instantaneous generation tok/s, 3-second window |
| **prompt eval speed** | prefill throughput |
| **throughput** | tokens/sec across *all* concurrent requests (matters at batch > 1) |
| **acceptance** | speculative draft acceptance fraction ([doc 06 §9](06-speculative-decoding.md#9-reading-acceptance-from-the-logs)) |
