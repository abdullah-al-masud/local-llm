# 07 — MTP (Multi-Token Prediction)

Related: [README](README.md) · [Speculative decoding](06-speculative-decoding.md) ·
[llama.cpp patch](03-llama-cpp-and-server.md#the-f-002-patch) · [Speed modes](10-speed-modes-and-launch.md)

MTP is the speculation technique this system's flagship model uses. This
doc covers what MTP is in *training*, why its heads make excellent
drafters, what ships inside the GGUF, the F-002 bug and patch, and our
measured numbers.

---

## 1. What MTP is in training

Standard language-model training teaches one head: "predict token t+1 from
the representation at t". **Multi-Token Prediction** adds *k* extra
sequential modules on top:

```mermaid
flowchart LR
    T["token t representation<br/>(main trunk)"] --> H0["main head:<br/>predict t+1"]
    T --> M1["MTP module 1"]
    M1 --> H1["head 1:<br/>predict t+2"]
    M1 --> M2["MTP module 2"]
    M2 --> H2["head 2:<br/>predict t+3"]
    NOTE["each module sees the trunk state AND<br/>its own previous prediction,<br/>so later heads predict further ahead"]
    NOTE --- M2
```

The training goal is denser (more future tokens per position), which
improves representations; the **side effect** is that the model ships with
ready-made drafters for positions t+2, t+3, … — exactly what speculative
decoding ([doc 06](06-speculative-decoding.md)) needs.

## 2. At inference: built-in drafters

```mermaid
flowchart LR
    subgraph FILE["the same GGUF file"]
        TRUNK["main trunk (99 layers)<br/>= verifier"]
        HEADS["MTP modules + heads<br/>(tiny extra tensors)"]
    end
    HEADS -->|"propose up to n-max tokens<br/>(--spec-draft-n-max 2)"| V["verify pass:<br/>trunk checks proposals<br/>in ONE forward pass"]
    TRUNK --> V
    V -->|"accept prefix + resample<br/>(doc 06 §3)"| OUT["1..n-max+1 tokens<br/>per pass"]
```

Why MTP heads are *better* drafters than a bolted-on small model:

1. **Trained for exactly this job** — their objective was predicting
   further-ahead tokens from the same hidden state, so their argmax agrees
   with the target more often (higher *p* in [doc 06 §5](06-speculative-decoding.md#5-the-math-acceptance-rate-drives-everything)).
2. **Cheap** — the trunk's hidden state is already computed for the verify
   pass; the heads add a thin matmul, not a whole second model.
3. **Zero extra download** — everything lives in the one GGUF.

## 3. What ships in the GGUF

- Extra tensors for the MTP modules/heads, stored alongside the main
  weights (this is why a Qwen4 MTP file is slightly larger than a plain
  variant of the same quant).
- Metadata marking the architecture as MTP-capable; llama.cpp detects it
  and, with `--spec-type draft-mtp`, initializes a **draft context** at
  load — visible in the startup log as:
  `creating MTP draft context against the target model ...`.
- The draft context is a *separate* small KV region the draft passes use
  so they don't clobber the main cache. Its size is what caused F-002 (§4).

## 4. The F-002 bug and patch

**The bug:** naive llama.cpp sized the MTP draft context from the main
`-c` value. At deep context (256k+), draft allocation **doubled** the KV
memory footprint → VRAM overflow at load: server "stuck while loading",
GPU memory flat, or `failed to process speculative batch` OOM (finding
**F-002** in `docs/performance/FAILURES.md`).

**The fix:** local patch `patches/llama-cpp-mtp-draft-ctx-cap.patch`
(modifies `common/speculative.cpp`) decouples the two allocations and caps
the draft context via the `LLAMA_MTP_DRAFT_CTX` environment variable:

```mermaid
flowchart TD
    subgraph BEFORE["before patch (F-002)"]
        B1["main KV: ctx-sized"] --> B2["draft KV: ALSO ctx-sized"] --> B3["2x KV at deep ctx<br/>→ OOM at load"]
    end
    subgraph AFTER["after patch (F-002 fixed)"]
        A1["main KV: ctx-sized"] --> A2["draft KV: capped by<br/>LLAMA_MTP_DRAFT_CTX<br/>(only needs a few tokens of lookback)"] --> A3["fits; deep ctx loads"]
    end
```

Why capping is safe: the draft only proposes a couple of tokens ahead; it
needs a short lookback window, not the full conversation. Verification
always happens against the **main** cache anyway, so draft-context size
has no effect on output quality.

**Patch lifecycle on upgrades** ([doc 03](03-llama-cpp-and-server.md#the-f-002-patch)):

| New-build situation | Behavior |
|---------------------|----------|
| Patch applies cleanly | keep it — bug still upstream |
| Patch fails to apply | build unpatched + warn; check upstream fix |
| Upstream fixed draft-ctx sizing | patch obsolete — retire it |

## 5. Measured behavior on this system

Real lines from `~/llama-server-mtp.log` (maxspeed, MTP n2):

```
draft acceptance = 0.67573 ( 1342 accepted / 1986 generated), mean len =  2.35
draft acceptance = 0.99300 ( 2411 accepted / 2428 generated), mean len =  2.99
draft acceptance = 0.69455 ( 2881 accepted / 4148 generated), mean len =  2.39
```

Reading them with [doc 06 §5/§9](06-speculative-decoding.md):

- Acceptance ranges **0.67–0.99** across tasks — content-driven. The 0.99
  task was highly repetitive/predictable; the 0.67 task was open prose.
- Mean len 2.35–2.99 with n-max 2 (bound: 1…3) → roughly **1.4–2.0 extra
  tokens per pass** on average.
- End-to-end effect: **+24–61% decode tok/s** over baseline (memory-bank
  benchmarks). Below the ~2.7x theoretical ceiling because of draft
  overhead, KV rollback, and content-varying *p*.
- The same logs show decode slowing as context grows (tg falling from
  ~54 to ~25 t/s across a long task) — that's the KV-read cost of
  [doc 05 §4](05-context-window-and-kv-cache.md), independent of MTP.

## 6. Tuning knobs

| Knob | Current | Notes |
|------|---------|-------|
| `--spec-draft-n-max` | 2 | k=3 is an open A/B (memory-bank): higher E, more overhead |
| `--spec-draft-sampling` | greedy | maximizes agreement under greedy decoding |
| `--spec-draft-n-ubatch` | 64 | draft-pass batch size |
| `LLAMA_MTP_DRAFT_CTX` | patch default | raise only if draft lookback is ever insufficient |
| MTP on/off | mode-gated | baseline mode runs without spec entirely |

## 7. Why MTP is not universal

MTP requires the model to have been **trained with MTP heads**. Models
without them have nothing for `--spec-type draft-mtp` to load — the loader
finds no draft tensors and the mode fails. Other families use *different*
speculation:

- **GLM-5.4** → DFlash2 companion draft GGUF
- **Kimi K3.1** → DSpark companion draft GGUF
- **any model** → ngram ([doc 08](08-ngram-speculation.md))

This is why the launcher's speed menu is currently gated on a Qwen4 name
heuristic, and why the planned generalization (Layer A in
[SPEED_MODES_AND_AUTOMATION](../SPEED_MODES_AND_AUTOMATION.md)) probes the
GGUF for draft tensors / companion draft files and offers only the modes a
model actually supports.
