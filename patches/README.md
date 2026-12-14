# patches/ — local modifications to external projects

This directory holds patches that this setup applies to **external** codebases
(kept out of those projects' own repos so they survive re-clones and are
reviewable here).

## `llama-cpp-mtp-draft-ctx-cap.patch`

**What it does:** caps the MTP speculative-decoding draft context in
llama.cpp's `common/speculative.cpp` and adds a graceful-degradation guard
(failure report **F-002** in [`docs/performance/FAILURES.md`](../docs/performance/FAILURES.md)):

1. Upstream inherits the *target's* full `n_ctx` for the MTP draft context, so
   at `-c 262144` the draft KV cache demands ~512 MiB that does not fit on a
   24 GB GPU next to the model. The patch caps the draft context
   (default **131072** tokens, overridable **without rebuilding** via the
   `LLAMA_MTP_DRAFT_CTX` environment variable, in tokens).
2. When a session grows past the draft-ctx window, the patch stops throwing
   `failed to process speculative batch` (which killed the whole request) and
   instead disables speculation for that request — the target decodes alone at
   baseline speed until the next request resets the flag.

The patch is **inert** unless `--spec-type draft-mtp` is passed, so baseline
and ngram modes are unaffected.

**Base commit:** llama.cpp `62e9a6c56` (master, ~b13185+, Dec 2026).

**Apply** (from the llama.cpp checkout, e.g. `~/local-llm-bin/llama.cpp`):

```bash
git apply /path/to/local-llm/patches/llama-cpp-mtp-draft-ctx-cap.patch  # if not already applied
cmake --build build --target llama-server -j"$(nproc)"
```

`scripts/switch_mtp.sh` applies it automatically if missing, then rebuilds.

**Remove:**

```bash
git -C "${LOCAL_LLM_LLAMA_CPP_DIR:-$HOME/local-llm-bin/llama.cpp}" checkout -- common/speculative.cpp
cmake --build "${LOCAL_LLM_LLAMA_CPP_DIR:-$HOME/local-llm-bin/llama.cpp}/build" --target llama-server
```

**Tune without rebuilding:** `LLAMA_MTP_DRAFT_CTX=65536 ./scripts/start_server.sh`
(retry ladder per F-002: 131072 → 65536 → 32768).

> Note: applying this patch to a *different* llama.cpp commit may fail if
> `common/speculative.cpp` changed upstream; check whether the MTP draft-ctx
> issue was fixed upstream first (ggml-org/llama.cpp issues for
> `--spec-type draft-mtp` OOM at long context).