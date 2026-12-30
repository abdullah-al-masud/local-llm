# 10 — Speed Modes & Launch

Related: [README](README.md) · [Speculative decoding](06-speculative-decoding.md) · [MTP](07-mtp.md) · [ngram](08-ngram-speculation.md) · [Strategy doc](../SPEED_MODES_AND_AUTOMATION.md)

This doc explains what `scripts/start_server.sh` *does* and what each speed
mode *changes*. The concepts behind each ingredient live in docs 02-09.

## The launch pipeline

```mermaid
flowchart TD
    A["./scripts/start_server.sh<br/>(FOREGROUND only - never backgrounded)"] --> B["gguf_info.py discovery<br/>all models under downloads/"]
    B --> C["model menu<br/>default = largest"]
    C --> D{"MTP draft weights detected?"}
    D -- yes --> E["speed mode menu:<br/>baseline / maxspeed / ngram"]
    D -- no --> F["no speed menu<br/>KV=q8_0, no speculation, no -bs"]
    E --> G["context window prompt<br/>free-form: 100k / 320k / 1m / raw tokens<br/>default 256k"]
    F --> G
    G --> H["VRAM target prompt<br/>0 = CPU-only<br/>4-20 = hybrid (estimated)<br/>21-24 = auto-fit"]
    H --> I["vision: auto-find mmproj"]
    I --> J["llama-server ... | tee log<br/>FOREGROUND, Ctrl+C stops it"]
    J --> M["running / genuine error printed"]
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
| **Auto-fit** (21-24 GB) | `-ngl auto --fit on` — llama.cpp chooses GPU layers | default; remaining layers use RAM |
| **Hybrid** (4-20 GB) | layer count computed from VRAM target; remainder in system RAM | MoE models tolerate this well (doc 01); frees VRAM for bigger ctx |
| **CPU-only** (0) | all layers in RAM | last resort |

**llama.cpp auto-fit** selects layers before loading. A fixed context can still
exceed available memory; reduce `LLM_CTX` if necessary. Explicit hybrid or CPU
targets are not retried with auto-fit because it could exceed the requested
budget. Estimated VRAM targets are not hard allocation limits.

## Context window input

Free-form at the prompt: `100k`, `320K`, `1m`, or a raw token count
(`350000`). Empty → model-dependent default. `LLM_CTX` env accepts the same. The
old estimate-based pre-rejection guard was **removed** — the script always
attempts the real load so the underlying mechanism's genuine error appears
on the cmd (per user request). Select auto-fit regardless of VRAM target with
`LLM_NGL=auto`.

## Environment variables quick reference

| Var | Effect |
|-----|--------|
| `LLM_CTX` | context window (e.g. `320k`) |
| `LLM_VRAM` | VRAM target GB → auto-fit/hybrid/CPU mode |
| `LLM_NGL` | `auto` = start in llama.cpp auto-fit mode |

## Failure behavior (fail-fast diagnostics)

If llama-server exits during startup, the script prints, on the cmd:

1. `[!] llama-server exited during startup (exit code N).`
2. Matched failure lines from the log (`out of memory`, `cudaMalloc failed`,
   `GGML_ASSERT`, `failed to fit params`, ...)
3. Context-specific advice when applicable
4. Last 30 log lines for full context

A clean Ctrl+C (exit 130/143) prints "stopped" with no noise.

The MTP menu is gated by a tensor-directory capability probe. Ngram mode can
also be selected explicitly for models without MTP weights.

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

Plus mode-independent flags: `-ngl auto --fit on` (or computed for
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

Every setting resolves: **env var → `config.env` → model registry
(`configs/models.yaml`) / machine policy (`configs/settings.yaml`) → script
default**. Example: `LLM_CTX` env beats the registry entry's `default_ctx`
beats the `defaults:` / settings.yaml fallback. Machine paths resolve
env → `config.env` → `settings.yaml` `paths:` → built-in default. Speed-mode
defaults come from the registry's `default_speed`, gated by a capability
probe (`gguf_info.py --caps` scans the GGUF for MTP draft tensors). This is
what makes the stack portable across machines without editing scripts
([README portability row](../../README.md),
[doc 13](13-yaml-configuration.md)).

## Offload failure handling

The default starts with auto-fit. A pinned hybrid/CPU attempt is not retried
with a larger GPU allocation. Startup errors are printed from the log.

## Deep dive: troubleshooting table

| Symptom | Likely cause | First check |
|---------|--------------|-------------|
| `key not found in model: <arch>...` | build too old for architecture | `llama-server --version`; upgrade build ([doc 03](03-llama-cpp-and-server.md)) |
| `cudaMalloc failed: out of memory` at load | ctx too large / KV too big | smaller ctx, q4_0 KV, or partial offload |
| Server starts but slow | auto-fit placed layers on CPU | inspect the server log and `nvidia-smi` usage |
| Decode slows over time | KV read growth at long ctx | expected ([doc 04 §4](04-inference-and-token-speed.md#4-the-decode-loop-mechanically)) |
| `failed to fit params ... abort` warning | `-ngl` pinned, auto-fit stood aside | benign if `listening on` follows |
| Vision ignored | no mmproj found | place `mmproj-*.gguf` beside model ([doc 09](09-vision-and-mmproj.md)) |
