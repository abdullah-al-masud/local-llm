# 02 — Quantization

Related: [README](README.md) · [GGUF & Models](01-gguf-and-models.md) ·
[KV cache quantization](05-context-window-and-kv-cache.md#kv-cache-quantization) ·
[Token speed](04-inference-and-token-speed.md)

This doc explains what quantization actually *does* to the numbers, how
the K-quant and I-quant schemes work under the hood, why a "nominal 32 GB"
model runs on 24 GB, and how quality is affected.

---

## 1. The problem quantization solves

A 35-billion-parameter model at full precision (16-bit floats) needs ~70 GB
of weights. At 4 bits per weight: ~18–20 GB. Quantization stores each
weight in fewer bits, trading a small amount of accuracy for:

- **a much smaller file** (fits on smaller disks / downloads faster),
- **less VRAM** (more room for the KV cache — [doc 05](05-context-window-and-kv-cache.md)),
- **faster generation** — the dominant effect: decode streams weights from
  memory per token, so 4-bit weights mean ~4x fewer bytes per token
  ([doc 04](04-inference-and-token-speed.md)).

The intuition: a weight of `0.5234567…` does not need 16 bits. Round it to
the nearest of ~16 representable 4-bit values and behavior barely changes —
because neural networks are redundant and trained to be robust to
perturbation.

## 2. How a quantized weight is stored: blocks, scales, zeros

You can't store every weight in 4 bits *independently* with good accuracy —
the dynamic range within a layer is too wide. The standard trick is
**block quantization**:

```mermaid
flowchart TD
    subgraph BLK["one block of 32 weights (example)"]
        W["weights: 0.12, -1.9, 0.03, 1.7, ... (32 values)"]
        S["block scale = max|w| / 7<br/>(fits the range into 4-bit codes 0..15)"]
        Z["block zero-point<br/>(centers an asymmetric range)"]
    end
    S --> Q["each weight → 4-bit code:<br/>code = round((w - zero) / scale)"]
    Q --> STORE["stored per block:<br/>32 codes (16 bytes) + scale (+ zero)<br/>≈ 4.5 bits/weight effective"]
    STORE --> DEQ["at compute time:<br/>w ≈ code × scale + zero<br/>(dequantized on the fly, in registers)"]
```

Key consequences:

- The **scale is per-block**, so each block adapts to its own range — this
  is why block quantization beats naive per-tensor 4-bit.
- Dequantization happens **on the fly during compute**; the GPU never
  stores FP16 weights, it converts codes back in registers as it reads them.
  The memory traffic is still the *quantized* bytes — that's the speed win.
- Smaller blocks = more scale overhead but finer adaptation. This is where
  the scheme letters come from.

## 3. Decoding quantization names

| Name | Decodes as |
|------|-----------|
| **Q4_K_M** | **Q**uantized, **4**-bit, **K**-quant scheme (super-blocks of blocks, two-level scales), **M**edium variant |
| **IQ4_XS** | **I**-quant (codebook/lattice + importance matrix), **4**-bit, e**X**tra **S**mall variant |
| **Q8_0** | 8-bit, simplest scheme (one scale per 32-block, no zero) — near-lossless, ~2x smaller than FP16 |
| **IQ2_XXS** | 2-bit, extra-extra-small — extreme compression; only usable with mixed-precision layouts |
| **GPTQ3** | GPTQ algorithm (calibration-based, second-order error compensation), 3-bit |
| **BF16p** | BFloat16 packed — essentially uncompressed, for comparison |

Pattern: **the digit is the average bits per weight; the letters are the
scheme and the quality/size variant.** Lower bits = smaller file, less
bandwidth, more quality loss — but modern schemes decide *which* weights
get the low bits, which is where the quality survives.

### K-quants in one paragraph

K-quants organize weights into **super-blocks** (e.g. 256 weights) made of
**sub-blocks** (e.g. 32). Each sub-block has its own scale; the super-block
stores *two-level* scales so sub-block scales are themselves cheap. The
"M/L/S" variants choose how many weights get the full 4-bit treatment vs
lower precision (e.g. Q4_K_M keeps some attention matrices at higher
precision). Result: good quality at ~4.5 bits/weight effective.

### I-quants in one paragraph

I-quants replace plain codes with a **codebook/lattice** of optimal 4-bit
patterns, and use an **importance matrix (imatrix)** from a calibration run
to weight which weights matter most during quantization error minimization.
At very low bitrates (2–3 bits) this beats K-quants decisively; at 4 bits
IQ4_XS is among the best quality-per-byte formats — which is why your
flagship model ships as IQ4_XS.

## 4. Quantization happens in two independent places

```mermaid
flowchart TD
    subgraph WEIGHTS["weight quantization (this doc)"]
        W["model weights<br/>FP16 → 4-bit etc.<br/>fixed at download time"]
    end
    subgraph KVV["KV-cache quantization (doc 05)"]
        K["attention cache<br/>FP16 → q8_0 / q4_0<br/>chosen at launch"]
    end
    W --> VRAM["total VRAM usage"]
    K --> VRAM
```

Weights are fixed when you pick the GGUF; the KV cache is chosen per launch
(`--cache-type-k q4_0` in maxspeed). They multiply: a 4-bit model with a
q4_0 cache is what fits 256k on a 24 GB card.

## 5. Nominal size vs real VRAM — why "32 GB" runs on 24 GB

File size on Hugging Face is an **upper bound**, not a requirement, because:

1. **MoE models** (Qwen4-35B-A3B, GLM-4.7-Flash, NemoChonk): all weights
   are *stored*, but only the ~active experts are *read* per token; with
   partial offload, rarely-active experts can live in system RAM at modest
   cost ([doc 01](01-gguf-and-models.md)).
2. **mmap**: llama.cpp maps weight files instead of copying them fully; the
   OS pages in what's needed.
3. **KV quantization + partial offload** trade cache size and layer
   placement for fit ([doc 05](05-context-window-and-kv-cache.md),
   [doc 10](10-speed-modes-and-launch.md)).

Practical rule for this system: **the KV cache and the active working set
must fit in VRAM; the file size is context, not a constraint.**

## 6. Quality impact — measured, not assumed

- 4-bit K/I-quants of large MoE models score close to their FP16 reference
  on benchmarks: your Qwen4 IQ4_XS records **LiveCodeBench 0.5213** and
  HumanEval 0.84 ([doc 11](11-benchmarks-and-evals.md)) — the accuracy cost
  of 4-bit at this model size is small.
- Quality loss grows for **smaller** models (less redundancy) and at
  **2-bit** — hence IQ2_XXS (NemoChonk) being an experimental mixed-precision
  "wicktrim" layout, not a mainstream choice.
- KV quantization (q4_0) has its own small cost, mostly on long-context
  recall; maxspeed accepts it for the context headroom.
- The eval harness exists precisely so quant choices are **measured**, not
  trusted: re-run LCB/HumanEval after switching quants.

## 7. Choosing a quant for your hardware

| Situation | Reasonable choice |
|-----------|-------------------|
| Plenty of VRAM, max quality | Q8_0 / BF16p |
| 24 GB card, flagship MoE | IQ4_XS / Q4_K_M (your current setup) |
| Tight VRAM, accept quality loss | IQ3_XXS / IQ2_XXS mixed-precision |
| CPU-heavy hybrid | Q4_K_M (good CPU dequant speed) |

And remember the speed side: every bit saved is bandwidth saved, and
bandwidth is decode's bottleneck ([doc 04](04-inference-and-token-speed.md)).
