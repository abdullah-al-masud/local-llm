# 10 — Speed Modes & Launch

Related: [README](README.md) · [Speculative decoding](06-speculative-decoding.md) · [MTP](07-mtp.md) · [ngram](08-ngram-speculation.md) · [Strategy doc](../SPEED_MODES_AND_AUTOMATION.md)

This doc explains what `scripts/start_server.sh` *does* and what each speed
mode *changes*. The concepts behind each ingredient live in docs 02-09.

## The launch pipeline

```mermaid
flowchart TD
    A["./scripts/start_server.sh<br/>(FOREGROUND only - never backgrounded)"] --> B["gguf_info.py discovery<br/>all models under downloads/"]
    B --> C["model menu<br/>default = largest"]
    C --> D{"IS_QWEN4?<br/>(name heuristic today;<br/>capability probe = planned Layer A)"}
    D -- yes --> E["speed mode menu:<br/>baseline / maxspeed / ngram"]
    D -- no --> F["no speed menu<br/>KV=q8_0, no speculation, no -bs"]
    E --> G["context window prompt<br/>free-form: 100k / 320k / 1m / raw tokens<br/>default 256k"]
    F --> G
    G --> H["VRAM target prompt<br/>0 = CPU-only<br/>4-20 = hybrid (weights split GPU/RAM)<br/>21-24 = full offload (-ngl 99)"]
    H --> I["vision: auto-find mmproj"]
    I --> J["llama-server ... | tee log<br/>FOREGROUND, Ctrl+C stops it"]
    J --> K{"failed with VRAM/OOM error?"}
    K -- yes --> L["auto-retry WITHOUT -ngl:<br/>llama.cpp auto-fit layers,<br/>rest stays in system RAM"]
    K -- no --> M["running / genuine error printed"]
```

## What each speed mode changes

All modes share the same model and KV type choice; they differ in the
**speed bundle** applied:

| Ingredient | baseline | maxspeed | ngram |
|------------|----------|----------|-------|
| Speculation | none | **MTP heads** (doc 07): `--spec-type draft-mtp --spec-draft-n-max 2 ...` | **ngram** (doc 08): `--spec-type ngram-*` |
| KV cache type | q8_0 | **q4_0** (halves KV, doc 05) | q8_0 |
| GPU sampling | off | **`-bs`** on | `-bs` on |
| Batch sizes | defaults | ubatch 512 / batch 1024 / draft-ubatch 64 | defaults |
| Expected decode speed | reference | **+24-61%** | model/text dependent |

So **maxspeed ≠ MTP**: MTP is just the speculation ingredient; maxspeed
bundles it with KV quantization, GPU sampling, and batch tuning
([doc 06](06-speculative-decoding.md) covers the general principle).

## VRAM modes (the second menu)

| Target | What happens | When |
|--------|--------------|------|
| **Full offload** (21-24 GB) | `-ngl 99` — all 99 layers on GPU | default; fastest |
| **Hybrid** (4-20 GB) | layer count computed from VRAM target; remainder in system RAM | MoE models tolerate this well (doc 01); frees VRAM for bigger ctx |
| **CPU-only** (0) | all layers in RAM | last resort |

**llama.cpp auto-fit**: if a pinned `-ngl` attempt dies with a VRAM error,
the script retries once *without* `-ngl` — letting llama.cpp's built-in
`common_fit_params` load as many layers as fit and keep the rest in RAM.
Non-VRAM failures (e.g. unsupported architecture) are never retried; the
genuine error is printed and the script exits.

## Context window input

Free-form at the prompt: `100k`, `320K`, `1m`, or a raw token count
(`350000`). Empty → **256k default**. `LLM_CTX` env accepts the same. The
old estimate-based pre-rejection guard was **removed** — the script always
attempts the real load so the underlying mechanism's genuine error appears
on the cmd (per user request). Force-skip prompts with `LLM_CTX_FORCE=1`;
skip straight to auto-fit with `LLM_NGL=auto`.

## Environment variables quick reference

| Var | Effect |
|-----|--------|
| `LLM_CTX` | context window (e.g. `320k`) |
| `LLM_VRAM` | VRAM target GB → full/hybrid/CPU mode |
| `LLM_NGL` | `auto` = start in llama.cpp auto-fit mode |
| `LLM_CTX_FORCE` | `1` = skip "launch anyway?" confirmations |

## Failure behavior (fail-fast diagnostics)

If llama-server exits during startup, the script prints, on the cmd:

1. `[!] llama-server exited during startup (exit code N).`
2. Matched failure lines from the log (`out of memory`, `cudaMalloc failed`,
   `GGML_ASSERT`, `failed to fit params`, ...)
3. Context-specific advice when applicable
4. Last 30 log lines for full context

A clean Ctrl+C (exit 130/143) prints "stopped" with no noise.

## Known limitation (being fixed — Layer A)

The speed menu is gated on `IS_QWEN4` (name match `*qwen4*` / `*35b-a3b*`).
Passing `--spec-type draft-mtp` to a model without MTP heads **fails at
load**. The planned fix: probe GGUF metadata for draft tensors / companion
draft files and offer only supported modes per model — zero code changes for
future models. See
[SPEED_MODES_AND_AUTOMATION](../SPEED_MODES_AND_AUTOMATION.md).

---

## Deep dive: exact flag bundles per mode

What the launcher actually passes, per speed mode (Qwen4-class models):

| Ingredient | baseline | maxspeed | ngram |
|------------|----------|----------|-------|
| Speculation | *(none)* | `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 64 --spec-draft-sampling greedy` | `--spec-type ngram-mod` + match-size args |
| KV type | `--cache-type-k q8_0 --cache-type-v q8_0` | `--cache-type-k q4_0 --cache-type-v q4_0` | q8_0 |
| GPU sampling | off | `-bs` | `-bs` |
| Batches | defaults | `--ubatch-size 512 --batch-size 1024` | defaults |
| Flash attention | on | on | on |
| Prompt caching | on | on | on |

Plus mode-independent flags: `-ngl 99` (full offload; or computed for
hybrid), `-c <ctx>` from the prompt, `--mmproj` when found, `--host
0.0.0.0 --port 8080`, log tee.

Why each maxspeed ingredient is there:

- **q4_0 KV** — halves cache bytes → context headroom + faster cache reads
  ([doc 05](05-context-window-and-kv-cache.md)).
- **`-bs`** — runs sampling on GPU, removing a CPU round-trip per token
  (small but free at batch 1).
- **ubatch 512 / batch 1024** — sized so prefill batches fill the GPU
  without overflowing compute buffers at deep ctx; draft ubatch 64 keeps
  draft passes cheap.
- **MTP n2 greedy** — the drafter bundle from
  [doc 07 §6](07-mtp.md#6-tuning-knobs).

## Deep dive: config resolution order

Every setting resolves: **env var → `config.env` → script default**.
Example: `LLM_CTX` env beats `config.env`'s `LLM_CTX=` line beats the 256k
default. This is what makes the stack portable across machines without
editing scripts ([README portability row](../../README.md)).

## Deep dive: the OOM auto-retry, precisely

```mermaid
flowchart TD
    A["launch with pinned -ngl 99"] --> B{"server exits<br/>during startup?"}
    B -- "exit 130/143 (Ctrl+C)" --> Z["clean stop, no retry"]
    B -- "VRAM-class error in log<br/>(out of memory / cudaMalloc /<br/>GGML_ASSERT / failed to fit)" --> C["print matched error lines<br/>+ last 30 log lines"]
    C --> D["retry ONCE without -ngl:<br/>llama.cpp auto-fit loads max<br/>layers that fit, rest in RAM"]
    B -- "non-VRAM error (e.g. arch)" --> E["print genuine error, exit 1<br/>NO retry — offload can't fix it"]
    D --> F{"second attempt ok?"}
    F -- yes --> G["running in hybrid mode"]
    F -- no --> E
```

Design notes:

- The retry is **once only** — no retry loops.
- VRAM-class detection is a log grep, not an estimate: the *real* error
  text decides (this is why the estimate-based pre-guard was removed).
- Non-VRAM failures (unsupported architecture, missing file) are never
  retried — the genuine error is the answer.

## Deep dive: troubleshooting table

| Symptom | Likely cause | First check |
|---------|--------------|-------------|
| `key not found in model: <arch>...` | build too old for architecture | `llama-server --version`; upgrade build ([doc 03](03-llama-cpp-and-server.md)) |
| `cudaMalloc failed: out of memory` at load | ctx too large / KV too big | smaller ctx, q4_0 KV, or partial offload |
| Server starts but slow | hybrid mode engaged after OOM retry, or CPU layers | log for auto-fit retry line; `nvidia-smi` usage |
| Decode slows over time | KV read growth at long ctx | expected ([doc 04 §4](04-inference-and-token-speed.md#4-the-decode-loop-mechanically)) |
| `failed to fit params ... abort` warning | `-ngl` pinned, auto-fit stood aside | benign if `listening on` follows |
| Vision ignored | no mmproj found | place `mmproj-*.gguf` beside model ([doc 09](09-vision-and-mmproj.md)) |
