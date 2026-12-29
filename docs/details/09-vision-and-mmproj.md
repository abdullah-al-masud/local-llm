# 09 — Vision & mmproj

Related: [README](README.md) · [GGUF & Models](01-gguf-and-models.md) · [KV cache](05-context-window-and-kv-cache.md)

## What mmproj is

A language model only understands text. To *see* images, it needs a
**vision encoder** — a separate neural network (often a CLIP-style model)
that converts an image into embeddings the language model can consume.

In the GGUF ecosystem that encoder + its adapter is packaged as a separate
file called **mmproj** ("multimodal projection"), e.g. your
`mmproj-F16.gguf`:

- **mmproj** = the vision encoder + a projection layer mapping image
  embeddings into the language model's token space
- **F16** = stored at full 16-bit precision (vision encoders are small;
  quantizing them saves little and can hurt grounding accuracy)

```mermaid
flowchart LR
    IMG["image"] --> VE["vision encoder<br/>(inside mmproj gguf)"]
    VE --> PROJ["projection layer<br/>image → model embedding space"]
    PROJ --> CTX["inserted as 'image tokens'<br/>into the prompt"]
    TXT["text prompt"] --> CTX
    CTX --> LM["language model<br/>(the main GGUF)"]
    LM --> OUT["text answer about the image"]
```

The language model itself is unchanged — it just sees extra "tokens" that
happen to represent image content.

## How our system handles it

`start_server.sh` **auto-discovers** the mmproj: when a model is selected,
the script searches for `mmproj-*.gguf` in the model's dedicated directory.
The shared model-directory projector is automatically used only for the Qwen4
family. Use `LLM_MMPROJ=/path/to/compatible.gguf` for an explicit projector;
`LLM_VISION=0` disables automatic selection. Verify compatibility: colocation
alone does not guarantee a match.

Not every downloaded model has a matching mmproj yet; the script simply
runs text-only when none is found.

## Image tokens and the warnings you see

Every image consumes context tokens. Your server log shows two relevant
lines at load:

```
W load_hparams: Qwen-VL models require at minimum 1024 image tokens
                to function correctly on grounding tasks
W load_hparams: image max tokens is capped to 2116 by default,
                the model supports up to 4096
```

Meaning:

- **Minimum ~1024 tokens/image** for good grounding (locating objects);
  below that, accuracy suffers.
- **Default cap 2116 tokens/image** to protect VRAM; raising it
  (`--image-max-tokens 4096`) gives sharper vision but more memory.

Each image's tokens live in the **KV cache** like text tokens
([doc 05](05-context-window-and-kv-cache.md)) — so a vision-heavy
conversation shrinks your effective context headroom. At 256k ctx with
q4_0 KV you're already at ~23.7 GB total, so images compete directly with
context length for the same VRAM.

## VRAM cost summary

| Component | Approx size |
|-----------|------------|
| mmproj-F16 (vision encoder) | ~0.6-0.9 GB |
| Per image (2116 tokens, q4_0 KV) | tens of MB |

Small, but on a 24 GB card running 256k it's the difference between fitting
and not — which is why maxspeed's q4_0 KV choice
([doc 10](10-speed-modes-and-launch.md)) buys back the room vision needs.

---

## Deep dive: the vision pipeline, step by step

```mermaid
flowchart TD
    IMG["input image (any resolution)"] --> PATCH["split into patches<br/>(e.g. 14×14 px tiles)"]
    PATCH --> VIT["vision encoder (ViT)<br/>inside mmproj gguf:<br/>patches → image embeddings"]
    VIT --> MERGE["projection / merger layer:<br/>image embedding space →<br/>the LLM's token embedding space"]
    MERGE --> INS["inserted into the prompt<br/>as 'image tokens' at the<br/>position of the image in the message"]
    TXT["text tokens of the message"] --> CTX["combined token sequence"]
    INS --> CTX
    CTX --> LM["language model trunk<br/>(the main GGUF)"]
    LM --> OUT["text answer —<br/>the model 'saw' the image<br/>as ordinary tokens"]
```

The key mental model: **the LLM never sees pixels.** The mmproj file
converts an image into a sequence of embeddings that live in the same space
as token embeddings; from the trunk's perspective an image *is* a run of
tokens. That's why image handling costs context
([doc 05](05-context-window-and-kv-cache.md)) and why "vision" needs no
changes to the language model itself.

## Deep dive: image token accounting

Your startup log carries two policy lines:

```
W load_hparams: Qwen-VL models require at minimum 1024 image tokens
                to function correctly on grounding tasks
W load_hparams: image max tokens is capped to 2116 by default,
                the model supports up to 4096
```

What they mean operationally:

- **Minimum ~1024 tokens/image** — below this, grounding (locating objects,
  reading dense text) degrades; the encoder is under-resolved.
- **Default cap 2116** — protects VRAM and prefill time; raising to 4096
  (`--image-max-tokens`) sharpens vision at the cost of more KV and slower
  prefill per image.
- **Cost per image** = image_tokens × per-token KV size
  ([doc 05 §3](05-context-window-and-kv-cache.md#3-how-the-cache-is-stored)).
  At q4_0 KV, ~2116 tokens ≈ tens of MB — small, but at 256k ctx you're
  already at ~23.7 GB, so images directly compete with context headroom.
- **Multiple images stack** linearly; a vision-heavy agent loop can eat
  context faster than text alone.

## Deep dive: mmproj variants and failure modes

| Situation | What happens |
|-----------|--------------|
| No mmproj found near model | server runs text-only (script silently skips `--mmproj`) |
| mmproj arch mismatch with model | load error at startup — genuine error printed (fail-fast) |
| Quantized mmproj (e.g. Q8) | saves a few hundred MB, slight grounding loss; F16 is the safe default |
| Image sent but no mmproj loaded | API rejects or ignores image content depending on client |

The script searches a dedicated model directory and, for Qwen4, the shared
model directory. A compatible colocated mmproj enables vision
([README features](../../README.md)).
