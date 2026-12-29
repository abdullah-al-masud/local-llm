# 03 — llama.cpp & llama-server

Related: [README](README.md) · [GGUF & Models](01-gguf-and-models.md) · [MTP patch](07-mtp.md#4-the-f-002-bug-and-patch)

## What llama.cpp is

**llama.cpp** is the C++ program that actually *runs* GGUF model files
([doc 01](01-gguf-and-models.md)). It contains:

- **Tensor loaders** — read GGUF files, dequantize weights on the fly
- **The compute graph** — the actual math (matrix multiplies, attention, ...)
- **Backends** — CUDA (NVIDIA GPU), CPU, Metal, etc. Yours is compiled with
  CUDA for `sm_86` (your GPU's compute capability)
- **An architecture registry** — a table mapping `general.architecture`
  values (e.g. `qwen4exp`) to the code that interprets them

**llama-server** is a thin HTTP wrapper around the same engine. It exposes
an **OpenAI-compatible API** (`/v1/chat/completions`, `/v1/completions`,
`/health`) on port **8080**, so any OpenAI client works against it. When
`start_server.sh` says "launching llama-server", that's this program.

## What a launch actually assembles

```mermaid
flowchart LR
    SH["start_server.sh"] -->|"flags: -m model -ngl 99<br/>-c ctx --spec-type draft-mtp<br/>--cache-type-k q4_0 -bs ..."| LS["llama-server"]
    LS --> LOAD["load GGUF<br/>(weights + metadata)"]
    LOAD --> KV["allocate KV cache<br/>(size = ctx x layers, doc 05)"]
    LOAD --> SPEC["init speculation<br/>(MTP draft ctx, doc 07)"]
    KV --> SERVE["listen on :8080"]
    SPEC --> SERVE
```

Every knob your script sets maps to one of these stages — there's no magic
beyond the flags.

## Builds and version numbers

llama.cpp doesn't ship stable "releases" in the traditional sense; people
track **build numbers** (b13185, b13710, ...) corresponding to git commits.
Your system pins **b13185** (commit `62e9a6c56`), installed via
`scripts/install_llama_cpp.sh` into `~/local-llm-bin/`, symlinked as
`~/.local/bin/llama-server`.

### Why new models need a new llama.cpp

Each architecture needs *code* — tensor-name mappings, hyperparameter
schemas, and sometimes brand-new math kernels. When a model published in
December 2026 declares `architecture: kimi-k31` and your mid-2026 build's
registry has never heard of `kimi-k31`, the loader aborts:

```
key not found in model: kimi-k31.context_length
```

That error means: *"the file contains a kimi-k31 metadata block, but this
build has no kimi-k31 loader."* No flag or setting can fix it — the code
doesn't exist in this binary. This is the one limitation that **no
scripting in our repo can work around**; only a newer build helps
(see [SPEED_MODES_AND_AUTOMATION](../SPEED_MODES_AND_AUTOMATION.md) Layer B
for the automated side-by-side upgrade design).

Conversely, **old models keep working on new builds** — upstream doesn't
remove architectures. The risk isn't compatibility, it's *behavior drift*:
sampler defaults, kernel heuristics, and performance change between builds
(your memory-bank notes b13200+ for MTP reliability, and open A/B questions
on ubatch sizes). Hence: upgrade side-by-side, smoke-test, keep rollback.

## The F-002 patch

Your build carries **one local patch**:
`patches/llama-cpp-mtp-draft-ctx-cap.patch`, which modifies
`common/speculative.cpp` to cap the MTP draft context (controlled by the
`LLAMA_MTP_DRAFT_CTX` environment variable). It fixes a VRAM-overflow crash
when the MTP draft context tried to allocate as much as the main context
(finding F-002 in the memory-bank).

Implications:

- The patch targets commit `62e9a6c56`. On a newer build it may **fail to
  apply** (upstream code moved) — the install script then builds unpatched
  and warns; it never blocks.
- Upstream may have **fixed the same bug independently** by the time you
  upgrade — then the patch is obsolete and should be retired.
- The upgrade automation (Layer B) includes a step that detects both cases.

See [07 — MTP](07-mtp.md#4-the-f-002-bug-and-patch) for what the draft context is and
why it overflowed.

## Where everything lives

| Item | Path |
|------|------|
| llama.cpp source + build | `~/local-llm-bin/llama.cpp` |
| Active binary (symlink) | `~/.local/bin/llama-server` |
| Server log | `~/llama-server-mtp.log` |
| Local patch | `patches/llama-cpp-mtp-draft-ctx-cap.patch` |
| Install/upgrade script | `scripts/install_llama_cpp.sh` |

## Foreground execution rule

`start_server.sh` runs the server **in the foreground**
(`llama-server ... | tee log`): logs stream to your terminal and Ctrl+C
stops the server cleanly (exit 130/143, which the script recognizes and
does *not* treat as a failure). This is a hard rule in
`.clinerules/first-principles.md` and `AGENTS.md` — the script (and any
test launches of it) must never be backgrounded or detached.

---

## Deep dive: what the install/build pipeline does

`scripts/install_llama_cpp.sh` is the reproducible path from source to a
running binary:

```mermaid
flowchart TD
    S1["clone / fetch llama.cpp source<br/>at a pinned commit"] --> S2["configure with cmake:<br/>CUDA backend, arch sm_86,<br/>build type"]
    S2 --> S3["apply local patches if clean<br/>(F-002 MTP draft-ctx cap);<br/>else build unpatched + warn"]
    S3 --> S4["compile (parallel)"]
    S4 --> S5["install into ~/local-llm-bin/<br/>symlink ~/.local/bin/llama-server"]
    S5 --> S6["record build number + commit<br/>for baselines and rollbacks"]
```

Why each step exists:

- **Pinned commit** — your benchmarks and eval baselines are
  build-specific; an unpinned build silently invalidates comparisons
  ([doc 11](11-benchmarks-and-evals.md)).
- **sm_86** — CUDA kernels compiled for *your* GPU's compute capability
  (RTX 3090 Ti class). A binary built for other archs won't run or runs
  via slow fallback.
- **Patch-then-build, never fail** — the F-002 patch is best-effort: if it
  stops applying, the build proceeds and warns, because an unpatched build
  with a *known-fixed* upstream is still better than no build
  ([doc 07 §4](07-mtp.md#4-the-f-002-bug-and-patch)).
- **Symlink swap** — the active binary is a symlink; upgrades can re-point
  it atomically and keep N previous builds for rollback
  ([doc 12](12-system-design.md)).

## Deep dive: llama-server runtime — slots, caching, eviction

llama-server is not "one request at a time". Its runtime concepts:

- **Slots**: each concurrent sequence gets a slot with its own context
  window and KV region (`n_ctx_slot` in logs). Your single-user setup runs
  one active slot; the autocomplete sidecar is a *separate server* on
  :8081 precisely to avoid churning the main slot's cache
  ([README features](../../README.md)).
- **Slot selection by LCP similarity**: on a new request, the server picks
  the slot whose cached prefix shares the longest common prefix (LCP) with
  the new prompt — log line `selected slot by LCP similarity, f_sim_best
  = 0.999`. High `f_sim` = near-perfect prompt-cache reuse; low = full
  prefill. This is the mechanism behind the ~95% cache-hit win
  ([doc 05 §4](05-context-window-and-kv-cache.md#4-how-generation-uses-the-cache-step-by-step)).
- **Grammar/sampler constraints**: log line `backend sampling is not
  compatible with grammar, disabling` means a constrained-decoding request
  fell back from GPU sampling — a small speed loss, not an error.
- **Context eviction**: when a slot's context overflows, old tokens are
  evicted (or the request truncated — `truncated = 1` in logs); the cache
  for evicted ranges is freed. This is why very long single conversations
  eventually lose early context even inside a large `-c`.

## Deep dive: reading the startup log like an operator

Key lines at launch, in order, and what each tells you:

| Log line | Meaning |
|----------|---------|
| `loading model '...'` | GGUF open began |
| `failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort` | auto-fit wanted to reduce offload but `-ngl` is pinned — benign; load continues full-offload |
| `creating MTP draft context against the target model` | speculation init (MTP) starting |
| `loaded multimodal model, '...mmproj...'` | vision encoder attached ([doc 09](09-vision-and-mmproj.md)) |
| `initializing, n_slots = 1, n_ctx_slot = 262144, kv_unified = 'false'` | the real allocated context and slot count |
| `model loaded` / `listening on http://0.0.0.0:8080` | ready — everything above the error lines is informational |

The `common_fit_params ... abort` warning is the most-misread line in the
log: it means auto-fit **gave up adjusting**, not that the load failed.
As long as `listening on` follows, the server is fully on GPU as configured
([doc 03](03-llama-cpp-and-server.md)).
