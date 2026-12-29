# 05 — Context Window & KV Cache

Related: [README](README.md) · [Token speed](04-inference-and-token-speed.md) ·
[Speed modes](10-speed-modes-and-launch.md) · [Benchmarks](11-benchmarks-and-evals.md)

This doc explains the KV cache **from the transformer architecture up**:
what K and V are, why they get cached, how the cache is stored and consumed
during generation, and why the time to the first token (TTFT) behaves the
way it does.

---

## 1. Transformer refresher: where Q, K, V come from

A transformer layer processes every token into **three vectors** by
multiplying the token's representation with three learned matrices:

- **Q (query)** — "what am I looking for?"
- **K (key)** — "what do I contain?" (an index label for this token)
- **V (value)** — "what do I contribute if selected?" (the content)

Attention is then a **retrieval operation**: each token's query is compared
against every *previous* token's key; the comparison scores are turned into
weights (softmax), and the output is a weighted sum of the corresponding
values:

```mermaid
flowchart LR
    Q["query of the new token<br/>(what am I looking for?)"] --> SCORE
    K1["key of token 1"] --> SCORE["score = Q · Kᵀ<br/>for every previous token"]
    K2["key of token 2"] --> SCORE
    KN["key of token n"] --> SCORE
    SCORE --> W["softmax → attention weights<br/>(how relevant is each token?)"]
    W --> SUM["output = Σ weightᵢ · valueᵢ<br/>(blend the selected contents)"]
    V1["value of token 1"] --> SUM
    V2["value of token 2"] --> SUM
    VN["value of token n"] --> SUM
    SUM --> OUT["this token's attention output<br/>→ feeds the next layer"]
```

Two facts matter for everything below:

1. **Every layer has its own K and V.** A 99-layer model stores 99 sets of
   keys/values per token — one per layer, each with different content.
2. **K and V of past tokens never change.** The model weights are fixed and
   a token's representation is fixed once computed. Token 5's key is the
   same vector at generation step 6, step 600, and step 6000.

Fact 2 is the entire justification for the KV cache.

## 2. Why cache: recompute vs. cache

When generating token *n+1*, its query must attend to the keys of tokens
1…*n*. Two implementations:

```mermaid
flowchart TD
    subgraph NAIVE["without cache (recompute)"]
        N1["step n+1: re-run tokens 1..n<br/>through ALL layers to rebuild<br/>their K and V"] --> N2["work per step grows<br/>with n → O(n²) total"]
    end
    subgraph CACHED["with KV cache"]
        C1["step n+1: compute Q, K, V<br/>ONLY for the new token"] --> C2["append its K, V to cache"]
        C2 --> C3["attend new Q against<br/>all cached K, blend cached V"]
        C3 --> C4["work per step grows<br/>linearly with n → O(n) total"]
    end
```

Without the cache you redo *all* the past computation at every step —
quadratic waste. With the cache, each step does one token's worth of work
plus a linear scan of the cache. The cache trades **memory for compute**,
and since generation is memory-bandwidth-bound anyway
([doc 04](04-inference-and-token-speed.md)), the trade is almost always
worth it — until the cache itself becomes the memory problem (section 6).

## 3. How the cache is stored

The KV cache is a set of tensors in VRAM, laid out per layer:

```mermaid
flowchart TD
    subgraph L["KV cache layout (one set per layer)"]
        direction LR
        subgraph L1["layer 1"]
            K1["K: n_kv_heads × head_dim<br/>per cached token"]
            V1["V: n_kv_heads × head_dim<br/>per cached token"]
        end
        subgraph L2["layer 2"]
            K2["K ..."]
            V2["V ..."]
        end
        subgraph LL["layer 99 (Qwen4)"]
            K99["K ..."]
            V99["V ..."]
        end
    end
    NOTE["each cached token occupies<br/>2 vectors in EVERY layer:<br/>2 × n_layers × n_kv_heads × head_dim<br/>numbers, at the cache element size"]
    NOTE --- L
```

Total size:

```
KV bytes ≈ 2 (K and V) × n_layers × n_kv_heads × head_dim × n_tokens × bytes_per_element
```

Notes:

- **GQA** (grouped-query attention — used by Qwen4 and most modern models)
  gives *fewer K/V heads than Q heads*, sharing each K/V across several
  queries. That's why `n_kv_heads` (not `n_heads`) appears in the formula —
  it shrinks the cache several-fold.
- The cache is **pre-allocated for the whole context window** at startup
  (`-c 262144` reserves space for 262144 tokens up front), which is why a
  too-large ctx fails *at load* with `cudaMalloc failed` rather than
  mid-conversation.
- llama-server logs the real numbers at startup: `n_ctx_slot` (tokens the
  slot can hold) and `KV self size` (bytes the cache occupies).

## 4. How generation uses the cache, step by step

```mermaid
sequenceDiagram
    participant P as prompt (tokens 1..n)
    participant C as KV cache (VRAM)
    participant M as model layer
    Note over P,M: PREFILL — all prompt tokens at once
    P->>M: tokens 1..n processed in parallel
    M->>C: append K,V of tokens 1..n (all layers)
    Note over M,C: DECODE — one token per step
    M->>M: step 1: compute Q,K,V of token n+1
    M->>C: append K,V of token n+1
    M->>C: read ALL cached K (tokens 1..n+1)
    C-->>M: attention scores + blended V
    M->>M: sample token n+2
    Note over M,C: step 2: repeat — cache grows by<br/>one token's K,V each step
    M->>C: append K,V of token n+2 ...
```

Two costs per decode step, both growing with context length:

1. **Write**: append the new token's K,V (constant size — one token).
2. **Read**: the new query must scan **every cached key** and fetch the
   matching values. At 256k tokens that's a huge read *every single step* —
   this is why decode tok/s **drops as the conversation grows**, even
   though the weights read stays constant.

This is also why **prompt caching** (`--cache-prompt`) is such a big agent
win on this system: an unchanged prompt prefix (system prompt, history)
doesn't need its K,V recomputed — the server reuses the cached blocks and
only prefills the new tail. Your measured ~95% cache hit on a 128k-token
agent task turns minutes of prefill into sub-second follow-ups.

## 5. TTFT — time to first token

**TTFT** is the wall-clock time from sending a request to receiving the
*first* generated token. It is dominated by **prefill**, not decode:

```mermaid
sequenceDiagram
    participant U as client
    participant S as llama-server
    participant G as GPU
    U->>S: request (prompt of n tokens)
    Note over S: 1. queue / slot check (fast)
    Note over S,G: 2. PREFILL — the TTFT bulk
    S->>G: run prompt tokens 1..n through all 99 layers
    Note over G: attention over n tokens is O(n²) compute,<br/>weights streamed once per layer
    G->>G: 3. build KV cache for tokens 1..n
    Note over S,G: 4. first decode step (one token)
    S-->>U: first token out — TTFT measured here
    Note over S,U: subsequent tokens stream at decode tok/s
```

TTFT ≈ queue wait + **prefill time** + first decode step + network.
Prefill dominates for any non-trivial prompt.

### Why prefill (and therefore TTFT) takes large time

| Cause | Effect | Scales with |
|-------|--------|-------------|
| **Quadratic attention** | attending n tokens against each other is O(n²) — 10x the prompt ≈ 100x the attention work | prompt length² |
| **Full weight streaming** | every one of the 99 layers must run over the whole prompt; at 4-bit that's still ~20 GB read per prefill pass on a cold cache | model size |
| **KV cache build** | writing K,V for *all* n tokens × 99 layers into VRAM | prompt length |
| **Partial offload** | if some layers live in system RAM ([doc 10](10-speed-modes-and-launch.md)), prefill crosses the PCIe bus every layer | offloaded layer count |
| **Cold vs warm cache** | a brand-new prefix pays full prefill; a repeated prefix is nearly free via prompt caching | cache hit rate |

The quadratic term is why TTFT grows *disproportionately* with prompt
length — rough shape (prefill-dominated regime):

| Prompt size | Attention work (relative) | Typical feel |
|-------------|---------------------------|--------------|
| 1k tokens | 1x | instant |
| 10k | ~100x | seconds |
| 50k | ~2500x | tens of seconds |
| 128k+ | ~16000x+ | minutes — *unless prompt-cached* |

(Real numbers on this testbed depend on GPU, quant, and offload; the
relative growth is the point. Measure with `bench_llm.py` — it reports
prompt-eval tok/s, from which TTFT ≈ prompt_tokens ÷ prompt_eval_speed.)

### TTFT vs decode speed — two different bottlenecks

- **Prefill/TTFT** is *compute*-bound: big parallel matrix multiplies. GPU
  FLOPS matter; batching many tokens is efficient.
- **Decode** is *memory-bandwidth*-bound: one token at a time, streaming
  weights. Fewer bytes (quantization) and fewer reads (speculative
  decoding, [doc 06](06-speculative-decoding.md)) matter.

Optimizations target one or the other: KV quantization and prompt caching
help TTFT/memory; MTP speculation helps decode. That's why maxspeed mode
bundles several of each ([doc 10](10-speed-modes-and-launch.md)).

## 6. Context window — the memory consequence

The **context window** is how many tokens (prompt + output) the model can
see at once. The model declares its trained maximum in GGUF metadata
(your Qwen4: 1,048,576), but the *usable* maximum is set by **VRAM**,
because the KV cache for the whole window must be resident:

```mermaid
flowchart TD
    A["ctx size chosen at launch (-c)"] --> B["KV cache pre-allocated:<br/>2 × layers × kv_heads × head_dim × ctx × bytes"]
    B --> C{"fits in 24 GB alongside<br/>weights + MTP + vision?"}
    C -- yes --> D["server runs;<br/>n_ctx_slot = ctx"]
    C -- no --> E["cudaMalloc failed:<br/>out of memory at load<br/>(genuine error printed on cmd)"]
```

**Measured on this system** (Qwen4-35B-A3B, 99 layers, full offload):

| Config | Total VRAM |
|--------|-----------|
| 256k ctx, q4_0 KV, MTP + vision | ~23.7 GB of 24 GB |
| +256k extra ctx | ≈ +1.5 GB more KV |

So 256k is the practical ceiling at full offload with everything enabled —
which is why the launcher defaults to 256k, and why pushing beyond it
requires partial offload (`LLM_VRAM=16..20`) or accepting the real OOM
error. The old estimate-based pre-rejection guard was removed so the
underlying mechanism's genuine error always reaches the cmd (see
[doc 10](10-speed-modes-and-launch.md)).

### KV cache quantization

Just like weights ([doc 02](02-quantization.md)), the cache can be stored
in fewer bits:

| KV type | Bytes/element | Effect |
|---------|--------------|--------|
| `f16` (default) | 2 | baseline quality, 2x the memory |
| `q8_0` | ~1.1 | near-lossless, ~45% less memory |
| `q4_0` | ~0.6 | halves memory vs f16; small quality cost — **what maxspeed uses** |

Chosen at launch: `--cache-type-k q4_0 --cache-type-v q4_0` (requires
flash attention). Quantizing the cache is the single biggest lever for
context headroom on a 24 GB card.

## 7. Related launch flags

| Flag | Meaning |
|------|---------|
| `-c 262144` | context window size (what the free-form prompt sets) |
| `n_ctx_slot` in logs | per-slot context actually allocated |
| `KV self size` in logs | bytes the KV cache occupies |
| `--cache-type-k/v` | KV quantization (q8_0 / q4_0) |
| `--flash-attn` | required for KV quant; also speeds attention |
| `--cache-prompt` | reuse KV for identical prompt prefixes — attacks TTFT |

## 8. Probing your context limit safely

1. Run `./scripts/start_server.sh` (foreground).
2. Enter an increasing ctx value (`300k`, `350k`, ...).
3. If it loads: watch `KV self size` in the log and `nvidia-smi` VRAM.
4. If it doesn't: llama.cpp fails during KV allocation and the script
   prints the **genuine error** (`cudaMalloc failed: out of memory`, etc.)
   on the cmd — no estimate-based pre-rejection.
5. Alternatives when you hit the wall: partial offload
   (`LLM_VRAM=16..20`) moves weights to RAM, freeing VRAM for a bigger
   cache; or KV quantization (`q4_0`, already maxspeed's choice).
