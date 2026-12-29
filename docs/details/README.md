# Building Blocks — Documentation Index

Detailed, standalone documentation for every building block of the
local-LLM system. Written for readers who are not yet familiar with the
terminology (GGUF, quantization, MTP, speculative decoding, KV cache, ...).

For the speed-modes and upgrade-automation strategy specifically, see
[../SPEED_MODES_AND_AUTOMATION.md](../SPEED_MODES_AND_AUTOMATION.md).
This folder explains the *concepts and components*; that doc explains the
*mode system and automation plan*.

---

## The system in one diagram

![Animated system flow — colored dots travel along each connection showing the direction of flow](assets/system-flow.gif)

Colored dots show the direction of flow along each connection:
🔵 launch/control · 🟢 discovery & API · 🟠 compute/memory data (dashed =
hybrid RAM overflow) · 🟣 benchmarks/evals.

Two versions of the animation:

- **GIF (above)** — [assets/system-flow.gif](assets/system-flow.gif):
  renders inline on GitHub and in VS Code preview; loops forever.
- **Interactive (HTML)** — [assets/system-flow.html](assets/system-flow.html):
  open in any browser for the live animation at full smoothness (the GIF is
  a slowed 8 fps capture of it). On GitHub, download the HTML file and open
  it locally, since GitHub does not run embedded scripts.

---

## Document map

| # | Document | What it explains | Key terms covered |
|---|----------|------------------|-------------------|
| 01 | [GGUF & Models](01-gguf-and-models.md) | What a "model" actually is, the GGUF file format, architectures, how we find models | GGUF, tensor, metadata, architecture, alias, MoE |
| 02 | [Quantization](02-quantization.md) | Why models are compressed, what Q4_K_M / IQ4_XS / q4_0 / GPTQ mean | quantization, bits-per-weight, K-quants, I-quants |
| 03 | [llama.cpp & llama-server](03-llama-cpp-and-server.md) | The inference engine, the HTTP server, builds, versions, our patch | llama.cpp, build number, CUDA, patch, symlink |
| 04 | [Inference & Token Speed](04-inference-and-token-speed.md) | How a model "thinks", prefill vs decode, how we measure tok/s | token, tokenization, prompt processing, decode, tok/s, TTFT |
| 05 | [Context Window & KV Cache](05-context-window-and-kv-cache.md) | What the context window is, why KV cache eats VRAM, KV quantization | context window, KV cache, n_ctx, prompt caching |
| 06 | [Speculative Decoding](06-speculative-decoding.md) | The umbrella technique that makes generation 2-3x faster | speculative decoding, draft model, draft weights, DFlash, DSpark |
| 07 | [MTP — Multi-Token Prediction](07-mtp.md) | Qwen4's built-in speculation heads, our patch, our measurements | MTP, draft heads, LLAMA_MTP_DRAFT_CTX |
| 08 | [ngram Speculation](08-ngram-speculation.md) | The weight-free speedup that works on any model | ngram-mod, pattern matching |
| 09 | [Vision & mmproj](09-vision-and-mmproj.md) | How the model sees images, the mmproj companion file | multimodal, vision encoder, image tokens |
| 10 | [Speed Modes & Launch](10-speed-modes-and-launch.md) | Our baseline/maxspeed/ngram modes, VRAM modes, launcher behavior | speed mode, full offload, hybrid, OOM retry |
| 11 | [Benchmarks & Evaluations](11-benchmarks-and-evals.md) | How we measure speed and quality, and what the numbers mean | benchmark, lm-eval, LiveCodeBench, baselines |
| 12 | [System Design](12-system-design.md) | Everything together: launch flow, request lifecycle, upgrade pipeline | end-to-end architecture |
| 13 | [YAML Configuration](13-yaml-configuration.md) | How settings/models are governed from `configs/*.yaml` instead of hardcoded scripts | settings.yaml, models.yaml, yconf.py, model registry |

---

## Suggested reading paths

**"I just want to understand what everything means"** — read in order:
01 → 02 → 03 → 04 → 05. That covers files, engine, speed, memory.

**"I want to understand the speed tricks (MTP, maxspeed)"** —
06 → 07 → 08 → 10 → [SPEED_MODES_AND_AUTOMATION](../SPEED_MODES_AND_AUTOMATION.md).

**"I want to understand the numbers we report"** —
04 → 11.

**"I want the big picture only"** —
[12-system-design.md](12-system-design.md) first, then dive into whatever
box interests you.

---

## One-minute glossary

| Term | One-line meaning | Doc |
|------|------------------|-----|
| **GGUF** | The file format model weights are stored in (like a ZIP for neural nets) | 01 |
| **Parameter / weight** | One learned number in the model; "35B model" = 35 billion of them | 01 |
| **MoE** | Mixture of Experts — a model with many sub-networks ("experts"), using only a few per token | 01 |
| **Quantization** | Storing weights in fewer bits (4 instead of 16) to shrink the model | 02 |
| **IQ4_XS / Q4_K_M** | Specific quantization formats; "4-bit-ish, medium/small variant" | 02 |
| **llama.cpp** | The C++ program that actually runs GGUF models | 03 |
| **llama-server** | llama.cpp's HTTP wrapper giving an OpenAI-compatible API | 03 |
| **Build (b13185)** | A version of llama.cpp; new model architectures need newer builds | 03 |
| **Token** | The unit of text a model reads/writes (~0.75 words) | 04 |
| **Prefill** | Processing your prompt (fast, parallel) | 04 |
| **Decode** | Generating output tokens one at a time (the slow part) | 04 |
| **tok/s** | Tokens per second — our headline speed metric | 04 |
| **Context window** | How much text (prompt + output) the model can see at once | 05 |
| **KV cache** | Memory holding attention state for all context; grows with ctx | 05 |
| **Speculative decoding** | Draft-then-verify trick: guess tokens cheaply, verify in parallel | 06 |
| **Draft weights** | The cheap "guesser" part of speculation (extra heads or a small model) | 06 |
| **MTP** | Multi-Token Prediction — Qwen4's built-in draft heads | 07 |
| **ngram** | Weight-free speculation by copying repeated patterns | 08 |
| **mmproj** | The vision "projection" file that lets a text model see images | 09 |
| **Speed mode** | Our bundle: baseline / maxspeed / ngram | 10 |
| **Full offload** | Putting all model layers on the GPU (`-ngl 99`) | 10 |
