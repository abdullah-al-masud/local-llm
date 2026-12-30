# 01 — GGUF & Models

Related: [README](README.md) · [Quantization](02-quantization.md) · [llama.cpp](03-llama-cpp-and-server.md)

## What is a "model", physically?

A trained language model is ultimately **a large file of numbers** —
billions of learned parameters ("weights"), organized into layers. Nothing
about it is executable; it's data. Two more things are needed to use it:

1. **A file format** so programs can read the numbers reliably → **GGUF**
2. **A program** that knows how to *interpret* those numbers → **llama.cpp**
   (see [03](03-llama-cpp-and-server.md))

## GGUF — the file format

GGUF is llama.cpp's container format. Think of it as a ZIP file with a
table of contents:

```mermaid
flowchart LR
    subgraph GGUF["one .gguf file"]
        META["metadata header<br/>(name, architecture,<br/>context length, block count)"]
        TENSORS["tensors<br/>(the actual weights,<br/>quantized - see doc 02)"]
        VOCAB["vocabulary / tokenizer data"]
    end
    META -->|"llama.cpp reads this<br/>to know HOW to run the file"| LOAD["model load"]
    TENSORS --> LOAD
    VOCAB --> LOAD
```

Key metadata fields your system's `gguf_info.py` reads:

| Field | Meaning | Example |
|-------|---------|---------|
| `general.architecture` | Which model family — **must be known by your llama.cpp build** | `qwen4exp`, `deepseek2`, `kimi-linear` |
| `*_block_count` | Number of transformer layers | 99 (Qwen4-35B) |
| `*_context_length` | Max context the model was trained with | 1048576 (1M) |
| quantization info | Which format the weights are stored in | `IQ4_XS` |

**This is exactly why some of your new models fail to load**: the file is a
valid GGUF, but its `architecture` value (`kimi-k31`, `nemochonk`,
`kimi-linear`) isn't in your b13185 build's registry. The file is fine; the
program is too old. See [03 — builds](03-llama-cpp-and-server.md#why-new-models-need-a-new-llamacpp).

## Split files

Large models are split across files: `...-00001-of-00002.gguf`,
`...-00002-of-00002.gguf`. llama.cpp loads them in order; you only need the
first one listed in the menu (the loader follows the split references).
Your Qwen4 model is a 2-file split — that's normal, not a corruption.

## Parameters and the "A3B" notation

"Qwen4-**35B-A3B**" decodes as:

- **35B** — 35 billion *total* parameters
- **A3B** — only ~3 billion are *active* per token

This is a **Mixture of Experts (MoE)** design: the model contains many
parallel sub-networks ("experts"); for each token, a router picks a few
experts to do the work. Consequences you've already observed on this
system:

- **Memory**: you must store all 35B parameters → the file is big (nominal
  32 GB class), even though compute per token is small.
- **Speed**: only ~3B parameters are touched per token → decode is fast for
  its size. MoE models punch above their active-parameter weight in speed.
- **Partial offload works well**: if some expert layers sit in system RAM,
  only the *active* ones matter per token — this is why hybrid CPU/GPU
  loading is far less punishing for MoE than for dense models.

## Aliases

Each model gets a short name (alias) sent to the server, e.g.
`qwen4-35b-a3b`. Aliases are cosmetic — used in API calls and logs.
Known issue: the Kimi-K3-distilled model currently shares an alias with the
original Qwen4 models (tracked in the automation doc).

## How models get onto this system

```mermaid
flowchart LR
    HF["Hugging Face<br/>(ggufs-org, unsloth,<br/>mradermacher, ...)"] -->|"hf download<br/>(scripts/download_models.sh)"| DL["~/hdd/local-llm/downloads/<br/>&lt;ModelDir&gt;/"]
    DL --> SCAN["gguf_info.py<br/>recursive scan + header parse"]
    SCAN --> MENU["start_server.sh<br/>model menu"]
```

Discovery is fully automatic: drop a model anywhere under `downloads/` and
it appears in the menu on the next launch — no code changes. The scanner
reads GGUF headers directly (no model load), so scanning is instant and
safe.

---

## Deep dive: GGUF file internals

A GGUF file is a flat binary with a small header and an aligned payload:

```mermaid
flowchart TD
    H["header:<br/>magic 0x46554747 ('GGUF'),<br/>version, tensor count,<br/>KV-pair count"] --> MT["metadata section:<br/>key-value pairs —<br/>general.architecture, *_block_count,<br/>*_context_length, quantization info,<br/>tokenizer vocab/merges"]
    MT --> TI["tensor info table:<br/>per tensor: name, n_dims, shape,<br/>type (quant format), offset"]
    TI --> TD["tensor data:<br/>aligned payload of quantized weights"]
    TD --> USE["llama.cpp mmaps or reads this;<br/>alignment lets it map tensors<br/>straight into memory"]
```

Why this matters practically:

- **Discovery is free**: `gguf_info.py` reads only the header + metadata +
  tensor-info table (a few KB) — no model load, no VRAM. That's why
  scanning 11 models is instant.
- **The `architecture` string lives in metadata** — the single field that
  decides whether your llama.cpp build can run the file at all
  ([doc 03](03-llama-cpp-and-server.md)).
- **Alignment enables mmap** — weights can be memory-mapped rather than
  copied, which is part of why nominal file size ≠ required RAM
  ([doc 02 §5](02-quantization.md#5-nominal-size-vs-real-vram--why-32-gb-runs-on-24-gb)).
- **Missing metadata is possible**: custom-merged files (e.g. the
  Kimi-K3.1-Pro trunk) may lack `block_count`/`context_length` keys —
  discovery then falls back to defaults (99 layers, menu shows no ctx cap).

## Deep dive: how MoE routing actually works

"35B-A3B" means 35B total parameters, ~3B active per token. Mechanically,
each MoE layer replaces its single feed-forward network with **N experts**
(parallel FFNs) plus a small **router**:

```mermaid
flowchart LR
    X["token hidden state"] --> R["router: small matmul<br/>→ scores per expert"]
    R --> TOP["pick top-k experts<br/>(e.g. 8 of 64)"]
    TOP --> E1["expert 12 FFN"]
    TOP --> E2["expert 37 FFN"]
    TOP --> EK["expert 51 FFN"]
    E1 --> SUM["weighted sum of outputs"]
    E2 --> SUM
    EK --> SUM
```

Consequences you can observe on this system:

- **Storage vs compute split**: all 64 experts must be *resident* (VRAM or
  RAM), but only k are *read* per token → file is big, decode is fast.
- **Partial offload is gentle**: an expert sitting in system RAM only
  slows the tokens routed to it; MoE tolerates hybrid CPU/GPU far better
  than dense models ([doc 10](10-speed-modes-and-launch.md)).
- **Some models add a shared expert** always active regardless of routing —
  it behaves like a dense FFN and is usually kept on GPU.
- **Expert locality varies by layer**: early layers route more uniformly;
  later layers specialize — relevant when reasoning about which layers to
  offload.

## Deep dive: split files and the loader

Large models ship as `...-00001-of-00002.gguf` + `...-00002-of-00002.gguf`.
The first file's metadata references the split; llama.cpp loads parts in
order and stitches tensors. Practical notes:

- The menu lists the **first** file; both must be present or the load fails
  with a file-not-found during tensor loading.
- Split boundaries are at tensor granularity — a tensor is never split
  across files, so a missing second file fails cleanly at load
  (genuine error on cmd, per the fail-fast diagnostics).
