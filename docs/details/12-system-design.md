# 12 — System Design

Related: [README](README.md) · every building-block doc · [Strategy doc](../SPEED_MODES_AND_AUTOMATION.md)

The big picture: how every piece fits, how a request flows, and how the
system evolves (upgrades, new models).

## Full system architecture

```mermaid
flowchart TB
    subgraph INPUT["inputs"]
        U["you (terminal)"]
        APPS["clients / apps<br/>OpenAI-compatible API"]
    end

    subgraph LAUNCH["launch layer — scripts/start_server.sh (FOREGROUND)"]
        DISC["gguf_info.py<br/>recursive GGUF scan"]
        MENU["model menu"]
        SPEED["speed mode<br/>(baseline/maxspeed/ngram)"]
        CTX["ctx prompt<br/>default 256k"]
        VRAM["VRAM target<br/>full/hybrid/CPU"]
        VIS["mmproj auto-find"]
    end

    subgraph ENGINE["engine — llama-server (llama.cpp b13185 + F-002 patch)"]
        API["HTTP API :8080"]
        PREFILL["prefill"]
        DECODE["decode<br/>+ MTP speculation"]
        KVC["KV cache<br/>q4_0/q8_0"]
    end

    subgraph HW["hardware"]
        GPU["GPU 24 GB<br/>weights + KV + compute"]
        RAM["system RAM<br/>hybrid overflow"]
    end

    subgraph MEASURE["measurement layer"]
        BENCH["bench_llm.py /<br/>benchmark_all.sh"]
        EVAL["eval_quality.sh /<br/>eval_livecodebench.sh"]
        DASH["eval_dashboard.py :8501"]
        POWER["power_logger.py /<br/>thermal loggers"]
    end

    U --> LAUNCH
    LAUNCH --> ENGINE
    APPS --> API
    API --> PREFILL --> DECODE
    DECODE --> KVC
    ENGINE --> GPU
    ENGINE -. hybrid .-> RAM
    BENCH --> API
    EVAL --> API
    EVAL --> DASH
    POWER -.-> GPU
```

## Request lifecycle (one chat message, end to end)

```mermaid
sequenceDiagram
    participant C as client
    participant S as llama-server :8080
    participant G as GPU
    C->>S: POST /v1/chat/completions
    S->>G: PREFILL — process prompt tokens<br/>(parallel, compute-bound)
    G-->>S: KV cache filled
    loop per output token (or accepted draft batch)
        S->>G: MTP draft proposes 2 tokens
        S->>G: verify in one pass<br/>(one weight-read)
        G-->>S: accept 1-3 tokens
    end
    S-->>C: streamed response<br/>(log shows tok/s per request)
```

Memory accounting for that request: weights (fixed, ~20 GB class) +
KV cache (grows with context, doc 05) + MTP draft ctx (capped by F-002
patch) + mmproj (doc 09) + compute buffers — all within the 24 GB card at
the 256k/q4_0/maxspeed configuration (~23.7 GB measured).

## Component inventory

| Layer | Component | Doc |
|-------|-----------|-----|
| Files | GGUF models, mmproj, splits | [01](01-gguf-and-models.md), [09](09-vision-and-mmproj.md) |
| Compression | weight quantization, KV quantization | [02](02-quantization.md), [05](05-context-window-and-kv-cache.md) |
| Engine | llama.cpp, llama-server, builds, F-002 patch | [03](03-llama-cpp-and-server.md) |
| Speed | prefill/decode, tok/s measurement | [04](04-inference-and-token-speed.md) |
| Memory | context window, KV cache | [05](05-context-window-and-kv-cache.md) |
| Acceleration | speculative decoding, MTP, ngram | [06](06-speculative-decoding.md), [07](07-mtp.md), [08](08-ngram-speculation.md) |
| Launch | start_server.sh modes, VRAM targets, OOM retry | [10](10-speed-modes-and-launch.md) |
| Measurement | benchmarks, evals, dashboard, power/thermal | [11](11-benchmarks-and-evals.md) |

## How the system evolves

### New model arrives

```mermaid
flowchart LR
    A["download GGUF<br/>into downloads/"] --> B["gguf_info.py picks it up<br/>automatically (no code change)"]
    B --> C{"architecture known<br/>by current build?"}
    C -- yes --> D["selectable in menu;<br/>speed mode per capability probe<br/>+ registry default_speed"]
    C -- no --> E["needs newer llama.cpp build<br/>(upgrade pipeline below)"]
```

### llama.cpp upgrade (planned — Layer B)

Side-by-side build in `llama.cpp-builds/bXXXX/`, current build untouched
and still serving; F-002 patch re-applied if clean, retired if upstream
fixed it; smoke test on the 1.5B model; atomic symlink swap only on pass;
3 builds kept for rollback; optional bench-pair + eval-smoke validation
with >5% regression flagging. Full design and rationale:
[SPEED_MODES_AND_AUTOMATION](../SPEED_MODES_AND_AUTOMATION.md).

### Generalization status (summary)

| Building block | Generalized? |
|----------------|--------------|
| Discovery, menu, ctx input, VRAM modes, OOM retry, fail-fast | ✅ already model-agnostic |
| Benchmarks & evals (API-based) | ✅ work against any loaded model |
| Speed mode selection | ✅ capability-gated (tensor probe) + registry `default_speed` |
| MTP / draft speculation | ✅ probe detects draft weights in any GGUF; DFlash companions auto-attach; ngram anywhere |
| Architecture support | ❌ binary-side only — needs newer llama.cpp |
| Upgrade automation | 🔜 Layer B design complete, not yet implemented |

## Hard operational rules

1. **Foreground only**: `start_server.sh` (and its test launches) run in
   the user's terminal, never backgrounded/detached (`.clinerules/first-principles.md`,
   `AGENTS.md`).
2. **Genuine errors, not estimates**: the launcher never pre-rejects a load
   based on VRAM estimates; the real llama.cpp error is surfaced on the cmd.
3. **One logical change per commit**, conventional commits, English-only
   artifacts (`.clinerules/general-development-rules.md`).
4. **No secrets in code**; no destructive commands without confirmation
   (`.clinerules/first-principles.md`).

---

## Deep dive: request lifecycle in the running server

What happens between "client sends a chat message" and "first token
streams back", in the order the server does it:

```mermaid
sequenceDiagram
    participant C as client
    participant S as llama-server (slot manager)
    participant K as KV cache / prompt cache
    participant G as GPU
    C->>S: POST /v1/chat/completions
    S->>S: 1. select slot by LCP similarity<br/>(log: f_sim_best = 0.999)
    S->>K: 2. reuse cached prefix blocks<br/>(prompt caching hit)
    Note over S,K: miss → full prefill of the tail only
    S->>G: 3. prefill new tokens (parallel)
    G->>K: 4. append K,V for new tokens
    loop decode
        G->>K: 5. read cached K (all context)
        G->>G: 6. draft (MTP/ngram) + verify<br/>(doc 06/07/08)
        G->>K: 7. append accepted K,V<br/>roll back rejected
        G-->>C: 8. stream token
    end
    S->>S: 9. log timings + draft acceptance<br/>release or keep slot (cache reuse)
```

Observations that matter operationally:

- **Step 1–2 are why agent loops feel instant after turn one**: the
  system prompt + history prefix is already cached; only the new tail is
  prefilled. The `f_sim_best` value in the log tells you how much reuse you
  got.
- **Step 7's rollback** is part of why deep-context speculation memory
  matters (F-002, [doc 07 §4](07-mtp.md#4-the-f-002-bug-and-patch)).
- **Slot retention**: after a request, the slot keeps its cache for the
  next similar request — this is also why churning the main server with
  unrelated work hurts the hit rate.

## Deep dive: failure taxonomy (how this repo records pain)

Failures are numbered and archived in `docs/performance/FAILURES.md` with
raw log evidence, root cause, and status — never silently fixed. Examples
that shaped the current design:

| Finding | Symptom | Resolution baked into the system |
|---------|---------|----------------------------------|
| **F-002** | speculative-batch OOM at deep ctx | MTP draft-ctx cap patch + `LLAMA_MTP_DRAFT_CTX` |
| (guard removal) | estimate-based pre-rejection blocked valid loads | launcher attempts real load; genuine error surfaced |
| (background-launch incidents) | server detached, unkillable, logs lost | foreground-only rule in `.clinerules` + AGENTS.md |

The taxonomy exists because local-LLM debugging is mostly *memory and
version* archaeology: keeping the raw error text is what makes the next
occurrence a five-minute diagnosis instead of an afternoon.

## Deep dive: deployment topologies

| Topology | Pieces | When |
|----------|--------|------|
| **Single server** | llama-server :8080 + launcher | default; agent work |
| **+ service** | systemd unit via `service_manager.sh` | unattended uptime; boot-time start |
| **+ measurement** | bench/eval scripts + dashboard | tuning sessions, upgrade validation |

Portability glue: `scripts/env.sh` resolves machine-specific paths
(env var → `config.env` → `configs/settings.yaml` `paths:` → default) and
the `configs/models.yaml` registry supplies per-model behavior, so the same
scripts run on a different disk layout or machine without edits — the reason
this repo claims to be hardware-agnostic despite being developed on one
testbed ([README scope note](../../README.md),
[doc 13](13-yaml-configuration.md)).

## Deep dive: what "done" looks like for an upgrade

Combining the layers from
[SPEED_MODES_AND_AUTOMATION](../SPEED_MODES_AND_AUTOMATION.md):

1. New build compiled **side-by-side** (running build untouched).
2. F-002 patch re-applied if clean; retired if upstream fixed it.
3. Smoke test: smallest model loads on a scratch port.
4. Bench pair + eval smoke re-run; regressions >5% flagged.
5. Symlink swapped only if clean; previous builds kept (rollback).
6. Baselines re-recorded; memory-bank checkpoint updated.

Until Layer B is implemented, steps 1–6 are a manual checklist — but every
piece (install script, bench pair, eval tiers, rollback symlink) already
exists, which is why the automation is an assembly job rather than new
engineering.
