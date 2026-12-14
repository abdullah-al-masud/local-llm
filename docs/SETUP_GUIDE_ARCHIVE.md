> **ARCHIVED — historical planning document.** This is the original
> model-landscape/planning doc from before the Qwen4-35B-A3B stack became
> operational; its paths and model recommendations are outdated.
> Canonical current setup: [../FULL_SETUP_GUIDE.md](../FULL_SETUP_GUIDE.md) ·
> current model roster: [../MODEL_SELECTION_MATRIX.md](../MODEL_SELECTION_MATRIX.md).

# Model Landscape, Architecture Extensibility & Step-by-Step Implementation

---

## Part 1: Advanced Open-Weight Model Landscape & Frontiers

Your 24 GB VRAM + 64 GB Host RAM setup has several tiers of models you can target, ranging from pure GPU acceleration to hybrid GPU/CPU offloading and Mixture-of-Experts (MoE) architectures.

### 1. Model Tier Matrix for 24 GB VRAM (+ 64 GB RAM)

| Model Tier | Architecture & Parameter Size | Target Quantization | Memory Location | Typical Speed (3090 Ti + 12700K) | Agentic / Coding Capability | Best Use Cases |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pure GPU Heavyweight** | **Qwen 2.5 Coder 32B Instruct** | Q4_K_M (~19.8 GB) / Q3_K_M (~16.2 GB) | 100% VRAM | 25 – 38 t/s | **S-Tier** (approaches Claude 3.5 Sonnet / GPT-4o on code benchmarks) | Main daily driver for complex agentic tasks, refactoring, full stack features |
| **Pure GPU High-Precision** | **Qwen 2.5 Coder 14B Instruct** / **DeepSeek-Coder-V2-Lite-16B** | Q8_0 (15.5 GB) or FP16 (28 GB -> Q6_K ~12 GB) | 100% VRAM | 60 – 90 t/s | **A-Tier** (beats original GPT-4 on Python/JS, very low hallucinations) | High-speed iterations, multi-agent debates, real-time code generation |
| **Dense General Frontier** | **Llama 3.3 70B Instruct** | Q3_K_M (~33 GB) / Q4_K_M (~42 GB) | Hybrid: ~18–22 GB on VRAM, rest in 64GB RAM | 5 – 9 t/s | **S+ Tier** for broad reasoning, system architecture, and non-trivial algorithms | High-level planning, complex edge-case debugging where 32B struggles |
| **MoE Frontier (Mixture of Experts)** | **DeepSeek-Coder-V2-236B** / **Qwen2.5-MoE / Mixtral 8x22B** | IQ2_XXS or Q3_K_M (~80–120 GB total) | Heavy CPU offload (or multiple NVRAM swap) | 1.5 – 3.5 t/s (bottlenecked by PCIe/DDR4-DDR5 bandwidth) | **Frontier Tier** | Architecture design, theoretical analysis (too slow for rapid interactive agent loops) |
| **Small Specialized (Agent / Code)** | **Mistral Nemo 12B Instruct** / **Codestral 22B** | Q5_K_M (~15.8 GB) / Q4_K_M (~13.5 GB) | 100% VRAM | 40 – 55 t/s | **A-Tier** (strong FIM, 32k–128k context support, strict license awareness) | Inline completions, quick edits, script generation |
| **Ultra-fast Autocomplete (FIM)** | **Qwen 2.5 Coder 1.5B / 0.5B** or **DeepSeek-Coder 1.3B** | Q8_0 (~1.8 GB) or F16 (~3 GB) | 100% VRAM (co-located) | > 120 t/s | Specialized Fill-In-The-Middle (FIM) | Real-time Tab completion without interrupting main agent |

---

## Part 2: Future-Proofing Architecture: Adapting to New Models Easily

Open-weight models evolve rapidly. To ensure your system can swap any newly released model in under 2 minutes without reconfiguring your IDE or clients, we design an **Engine-Agnostic, Standardized Gateway Architecture**.

```
       VS Code (Roo Code / Continue / Aider / Cursor via API)
                             │
                             ▼ OpenAI-Compatible Standard (/v1)
               ┌───────────────────────────────┐
               │    Local Model Router / Proxy │
               │ (LiteLLM or Open WebUI Proxy) │
               │          Port 8000            │
               └──────────────┬────────────────┘
                              │
          ┌───────────────────┴───────────────────┐
          ▼                                       ▼
 ┌───────────────────────┐              ┌───────────────────────┐
 │   Backend A: llama.cpp│              │     Backend B: vLLM   │
 │   (llama-server)      │              │ (AWQ / GPTQ / FP8)    │
 │   - GGUF format       │              │ - Safetensors         │
 │   - Prompt caching    │              │ - Continuous batching │
 │   - Low VRAM overhead │              │ - High concurrency    │
 │   Port 8080           │              │ Port 8081             │
 └───────────────────────┘              └───────────────────────┘
          │                                       │
          └───────────────────┬───────────────────┘
                              ▼
                 Unified Model Directory
              /home/masud/models/
                 ├── gguf/
                 │     ├── qwen2.5-coder-32b-instruct-q4_k_m.gguf
                 │     ├── qwen2.5-coder-1.5b-base-q8_0.gguf
                 │     └── future-model-*.gguf
                 └── hf_cache/
                       └── safetensors/...
```

### Why this design is future-proof:
1. **OpenAI API Standard as the Contract:** Roo Code, Continue, and Aider only care about standard `/v1/chat/completions` and `/v1/embeddings`. Any engine (llama.cpp, vLLM, Aphrodite, Ollama) serves this standard.
2. **Unified Models Directory:** Models are kept in a single location (`~/models/gguf`). Swapping models is just changing an environment variable (`MODEL_PATH`) or a symlink.
3. **Engine Decoupling:**
   - **`llama.cpp`** supports new GGUF architectures usually within 24–48 hours of any model release (Llama 3, Qwen 2.5, Gemma 2, etc. all got day-1 support).
   - **`vLLM`** handles PyTorch/Safetensors formats natively with PagedAttention and FP8 KV caches.
4. **Model Aliasing (Virtual Model Names):**
   - By creating alias names in the proxy/server (e.g., `coder-primary` and `coder-autocomplete`), your VS Code extensions never need config updates when you upgrade from Qwen 2.5 to Qwen 3 or DeepSeek-V3.

---

## Part 3: Step-by-Step Implementation Plan

Here is the exact operational sequence to build, verify, and run this system.

---

### Step 1: Host System & GPU Foundation Verification
- **Objectives:**
  - Verify NVIDIA Driver, CUDA runtime, and GPU capability.
  - Verify persistence mode and maximum compute clocks.
  - Install core tools: `git`, `curl`, `build-essential`, `cmake`, `python3-pip`, `pipx`, `direnv`.
- **Key Commands:**
  ```bash
  nvidia-smi
  nvcc --version
  ```

---

### Step 2: Storage & Directory Layout Setup
- **Objectives:**
  - Fast NVMe paths for models, weights, and caches.
  - Secondary HDD paths for raw archive, weights backup, and datasets.
- **Recommended Structure:**
  ```bash
  mkdir -p ~/models/{gguf,embeddings,archive}
  mkdir -p ~/local-llm/{scripts,configs,logs}
  ```

---

### Step 3: Inference Server Deployment (llama.cpp / llama-server)
- **Objectives:**
  - Compile or pull pre-built `llama.cpp` with CUDA (cuBLAS) and FlashAttention-2 support.
  - Test `llama-server` CLI parameters tailored specifically for RTX 3090 Ti:
    - `-ngl 99`: Offload all layers to GPU.
    - `-c 32768`: 32k context window.
    - `-fa`: Enable Flash Attention.
    - `--cache-prompt`: Enable prompt KV cache reuse across multi-turn agent turns.
    - `-ctk q8_0 -ctv q8_0`: 8-bit quantized Key/Value cache to fit 32k context into 24 GB VRAM alongside 32B model weights.
    - `--host 0.0.0.0 --port 8080`.
- **Automation:** Create a `systemd` user service or a `docker-compose.yml` so the server runs smoothly in the background, starts on boot, and auto-restarts on failure.

---

### Step 4: Model Acquisition & Benchmarking
- **Objectives:**
  - Download official GGUFs using `huggingface-cli` or `aria2c` directly to `~/models/gguf`.
  - Recommended starter kit:
    1. `Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf` (Primary reasoning / agentic coder).
    2. `Qwen2.5-Coder-1.5B-Base-Q8_0.gguf` (FIM Tab autocomplete).
    3. `bge-large-en-v1.5-q8_0.gguf` or `nomic-embed-text-v1.5.gguf` (Codebase embeddings).
  - Benchmark inference speed:
    - Measure tokens/sec on generation.
    - Measure Time-To-First-Token (TTFT) on cached vs non-cached prompts.

---

### Step 5: VS Code Client Setup (Roo Code & Continue)
- **Objectives:**
  - Install **Roo Code** (agentic task runner) and **Continue** (autocomplete & codebase chat) via VS Code extension gallery.
  - Configure **Continue** (`~/.continue/config.json` or `config.yaml`):
    - `models`: point to `http://localhost:8080/v1` with model `qwen2.5-coder-32b`.
    - `tabAutocompleteModel`: point to `http://localhost:8081/v1` with `qwen2.5-coder-1.5b`.
    - `embeddingsProvider`: local nomic/bge embedding server.
  - Configure **Roo Code**:
    - Select API Provider: `OpenAI Compatible`.
    - Base URL: `http://localhost:8080/v1`.
    - Context Window: 32,768 tokens.
    - System prompt: Set to Coding / Software Engineering profile with diff editing mode.

---

### Step 6: Terminal Pair Programming Setup (Aider CLI)
- **Objectives:**
  - Install `aider-chat`:
    ```bash
    pipx install aider-chat
    ```
  - Create `~/.aider.conf.yml` or repo-level `.aider.conf.yml`:
    ```yaml
    openai-api-base: http://localhost:8080/v1
    openai-api-key: not-needed
    model: openai/qwen2.5-coder-32b
    cache-prompts: true
    edit-format: diff
    map-tokens: 2048
    ```
  - Test Aider on a real repository with automated Git commits and Tree-sitter repo mapping.

---

### Step 7: Dual-Model Serving / Multiplexing Strategy
To run both **Agentic Coding (32B)** and **Instant Tab Autocomplete (1.5B)** simultaneously without VRAM contention:
- **Option A (Shared VRAM Co-hosting):**
  - Allocate 32B model with Q3_K_M (~16 GB) + 1.5B model (~2 GB) + KV caches (~5 GB) = ~23 GB total VRAM. Both servers run on different ports (`8080` and `8081`).
- **Option B (Speed-Optimized 14B + 1.5B):**
  - Qwen2.5-Coder-14B-Q8_0 (~15 GB) + 1.5B (~2 GB) with 32k context leaves plenty of headroom, running at blistering 70+ t/s.
- **Option C (On-demand Swapping via Ollama or llama-swap):**
  - Dynamically swaps models in VRAM within 3 seconds from NVMe SSD.

---

### Step 8: End-to-End Validation & Stress Testing
- **Verification Tests:**
  1. **Autonomy Test:** Give Roo Code a prompt: *"Create a Python FastAPI project with JWT authentication, SQLite, and 5 pytest unit tests; run pytest and fix any failures."* Monitor VRAM, tool calls, and completion reliability.
  2. **Latency Test:** Type code in VS Code to ensure Tab suggestions appear in under 100ms without freezing the IDE.
  3. **Context Length Test:** Test a query referencing 10+ workspace files (~20k tokens) to ensure KV cache handles it without Out-Of-Memory (OOM) errors.
