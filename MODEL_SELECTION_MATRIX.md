# Curated Model Roster & Editor Setup Matrix

## 1. Top 1–2 Models Per Provider for RTX 3090 Ti (24 GB VRAM + 64 GB RAM)

| Provider | Model Option | Quantization | Where it Runs | Generation Speed | Why It's Selected & When to Use It |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen (Alibaba)** | **1. Qwen4-35B-A3B (MoE Flagship)** | `UD-IQ4_XS` (~29.8 GB; `UD-IQ3_S` ~27.8 GB fallback) | 100% VRAM (~23 GB) | ~120 tok/s short-ctx (measured: `docs/performance/`) | **S-Tier coding & reasoning flagship.** 35B MoE with 3B active weights, hybrid linear attention, and up to 256k context. Operational default via `./scripts/start_server.sh`: 256k context (`-c 262144`, q8_0 KV baseline / q4_0 KV max-speed, `-np 1`, ~23 GB VRAM). |
| | **2. Qwen2.5-Coder-32B-Instruct** | `Q4_K_M` (~19.8 GB) | 100% VRAM | ~41 t/s (measured 2026-12-15) | Dense daily driver agent with 100% VRAM fit and reliable tool calling. |
| **DeepSeek** | **1. DeepSeek-R1-Distill-Qwen-32B** | `Q4_K_M` (~19.8 GB) | 100% VRAM | ~41 t/s (measured 2026-12-15) | **Highest intelligence & self-correction.** Uses test-time reasoning (`<think>` tokens) before code generation. Catches subtle bugs. |
| | **2. DeepSeek-Coder-V2-Lite-Instruct (16B MoE)** | `Q8_0` / FP16 (~16 GB) | 100% VRAM | 65–85 t/s | 300+ programming languages supported, 128k context, extremely fast token generation. |
| **Llama (Meta)** | **1. Llama-3.3-70B-Instruct** | `Q3_K_M` (~33 GB) | Hybrid (20 GB GPU + RAM) | 5–8 t/s | **Highest architectural planning ceiling.** Broad reasoning, macro-architecture, edge-case analysis. |
| | **2. Llama-3.1-8B-Instruct** | `Q8_0` (~8.5 GB) | 100% VRAM | 110–130 t/s | Lightning-fast auxiliary model for docstrings, git commit messages, and PR summarization. |
| **Others (Mistral & BigCode)** | **1. Codestral 22B (Mistral)** | `Q5_K_M` (~16 GB) | 100% VRAM | 45–55 t/s | Dual-purpose powerhouse: strong agentic chat + built-in Fill-In-The-Middle (FIM) for 80k context. |
| | **2. StarCoder2-3B (BigCode)** | `FP16` (~6 GB) / `Q8_0` (~3.5 GB) | 100% VRAM | >150 t/s | Dedicated background Tab autocomplete specialist; sub-50ms latency. |

> **Measured 2026-12-15** (`./scripts/benchmark_all.sh`, ctx 16384 — full table in
> [README.md](README.md) §4 / [docs/performance/BENCHMARKS.md](docs/performance/BENCHMARKS.md)):
> Qwen4-35B UD-IQ4_XS **131–135 t/s** @ 19.3 GiB VRAM · UD-IQ3_S 131–135 @ 17.4 GiB ·
> Qwen3.8-27B UD Q4_K_M ~50 @ 15.9 GiB · Qwen2.5-Coder-32B ~41 @ 21.1 GiB ·
> DeepSeek-R1-32B ~41 @ 21.1 GiB · Qwen2.5-Coder-1.5B Q8_0 (autocomplete sidecar)
> **302–320** @ 2.5 GiB. Other roster entries above are pre-measurement estimates.

---

## 2. The Recommended Editor & Agent Setup

To achieve an autonomous, Cursor/Copilot-style workflow without paying any subscription fees:

### Primary Agent Extension: **Cline in VS Code**
- **Role:** Autonomous Software Engineer (equivalent to Cursor Composer / Agent).
- **How it works:** You give it a task; it inspects files, lists directories, writes code via search-and-replace diffs, runs tests in the integrated terminal, analyzes errors, and iterates until the feature passes.
- **Provider Setting:** `OpenAI Compatible` -> `http://localhost:8080/v1` -> Model: `qwen4-35b-a3b` or `coder-primary`.

### Optional: Tab Autocomplete Sidecar
- **Role:** inline ghost-text tab completions from a separate small FIM model — `qwen2.5-coder-1.5b` (or `starcoder2-3b`) on port `8081`; see [FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) §9.

### Terminal Companion (optional): **Aider (CLI)**
- **Role:** Terminal pair programming with automated git commits and AST repo mapping.
- **Setup:** any OpenAI-compatible client works — base URL `http://127.0.0.1:8080/v1`, model `coder-primary`, API key `not-needed`. Aider-specific cache-friendly settings: `cache-prompts: true`, `edit-format: diff`, `map-tokens: 2048`, model `openai/coder-primary` (see [FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) §7.2).
