# Getting Started — Manual Setup From Zero (No AI Assistant Needed)

This guide is for someone with **no prior local-LLM experience and no AI
coding assistant yet**. Follow it top to bottom and you will end up with a
working local model, served on your own machine, chatting and coding inside
**Cline** in VS Code.

Once Cline works, you can ask Cline itself to help with the advanced parts
(rules, autocomplete, systemd service) — that is what it is for.

**Total time estimate:** ~1–2 hours of waiting (mostly model download) plus
~30–60 minutes of actual work. **Disk needed:** ~35 GB free for the flagship
model. **GPU needed:** NVIDIA with 24 GB VRAM for the flagship model
(16 GB+ works with smaller models — see Step 4).

---

## What you are building

```
┌─────────────────────────────────────────────────────────┐
│ Your machine (Linux + NVIDIA GPU)                       │
│                                                         │
│  llama-server  ←── serves the LLM as an API on port 8080│
│       ▲                                                 │
│       │ http://127.0.0.1:8080/v1 (OpenAI-compatible)   │
│       ▼                                                 │
│  VS Code + Cline extension  ←── the chat/agent panel    │
└─────────────────────────────────────────────────────────┘
```

Three moving parts:
1. **llama.cpp / `llama-server`** — the engine that runs the model.
2. **A model** — GGUF weight files downloaded from Hugging Face.
3. **Cline** — a VS Code extension that talks to the server.

---

## Step 1 — Prepare your machine (one-time)

### 1.1 Check the GPU and driver

```bash
nvidia-smi
```

You should see your GPU listed with its memory (e.g. `24564MiB`). If this
command fails, install the NVIDIA driver for your distribution first
(Ubuntu: `sudo ubuntu-drivers install`, then reboot).

### 1.2 Install build tools and the CUDA toolkit

```bash
sudo apt update
sudo apt install -y build-essential cmake ccache git curl python3 python3-pip pipx
```

Then check for the CUDA toolkit:

```bash
nvcc --version
```

If `nvcc` is not found, install it following NVIDIA's official guide for
your distro: <https://developer.nvidia.com/cuda-downloads> (version 11.8 or
newer). **This is the step most people skip — without CUDA, llama.cpp cannot
use your GPU and everything runs painfully slow on the CPU.**

### 1.3 Install the Hugging Face download tool

```bash
pipx install "huggingface_hub[cli]"
```

This provides the `hf` command used to download model weights.

**Checkpoint:** `nvidia-smi`, `nvcc --version`, and `hf version` all run
without errors. Only then continue.

---

## Step 2 — Get this repository

```bash
git clone <your-fork-url> ~/workspace/local-llm
cd ~/workspace/local-llm
```

The repository contains helper scripts that do the fiddly parts for you
(building llama.cpp, downloading models, launching the server with good
defaults). You can also do everything manually — the manual commands are
shown in the appendix at the end.

### Configure your paths

```bash
cp config.env.example config.env
nano config.env        # or any editor you like
```

Set the four variables to where things should live on **your** machine:

| Variable | What it is | Suggested |
|---|---|---|
| `LOCAL_LLM_MODEL_DIR` | where model files download to | any drive with ~35 GB free — an HDD is fine (default: `~/hdd/local-llm/downloads`) |
| `LOCAL_LLM_LLAMA_CPP_DIR` | where llama.cpp is cloned & built | any folder, e.g. `~/local-llm-bin/llama.cpp` |
| `LOCAL_LLM_LOG_DIR` | where server logs go | `~` is fine |
| `LOCAL_LLM_BIN_DIR` | where the `llama-server` binary is symlinked | `~/.local/bin` |

> **Storage speed barely matters:** the model is loaded into VRAM at start-up
> and inference never touches the disk afterwards. An SSD/NVMe drive only
> shortens the cold start (seconds vs minutes for a ~30 GB model) — weights on
> a spinning HDD work fine, which is what the default `~/hdd/...` path assumes.
>
> **Where llama.cpp lives:** the build directory defaults to
> `~/local-llm-bin/llama.cpp` inside your home directory (resolved by
> `scripts/env.sh`) — no root-level `/home/local-llm-bin/` path is needed
> anywhere.

---

## Step 3 — Build the inference server (llama.cpp)

```bash
./scripts/install_llama_cpp.sh
```

This clones llama.cpp, compiles it with GPU (CUDA) support, and symlinks
`llama-server` into `~/.local/bin` (the default `LOCAL_LLM_BIN_DIR`). It takes
10–30 minutes depending on your CPU. (If the version check below says
"command not found", open a new terminal or add `~/.local/bin` to your PATH.)

When it finishes, verify:

```bash
llama-server --version
```

You should see a version string like `v1.1.1-dev (b13185-...)`.

> If you see build errors about CUDA, revisit Step 1.2 — almost always a
> missing or mismatched CUDA toolkit.

---

## Step 4 — Download a model

```bash
./scripts/download_models.sh
```

An interactive menu appears. Which one to pick:

| Your GPU | Pick | Why |
|---|---|---|
| 24 GB VRAM (e.g. RTX 3090/3090 Ti/4090) | **Option 5 — Qwen4-35B-A3B UD-IQ4_XS** (~29.8 GB) | Best quality; the flagship of this setup |
| 16–20 GB VRAM | Option 2 — Qwen2.5-Coder-32B Q4_K_M (~19.8 GB) | Good dense coder that fits |
| Just experimenting | Option 4 — Qwen2.5-Coder-1.5B Q8_0 (~1.8 GB) | Tiny; fast to download, much weaker |

(The rest of the menu: Option 1 downloads the whole roster ~71 GB, Option 3 is
DeepSeek-R1-Distill-Qwen-32B for deep reasoning, Option 6 is the 3-bit Qwen4
fallback for tighter VRAM.)

The download takes a while (30 GB on a typical connection: 30 min–3 h).

---

## Step 5 — Start the server

```bash
./scripts/start_server.sh
```

The script asks which model to run and how much VRAM to use, then starts
`llama-server`. When it reports the health check as OK, the API is live on
`http://127.0.0.1:8080`.

> **Speed modes come by default:** for the flagship Qwen4 the launcher
> defaults to **`maxspeed`** — embedded MTP speculative decoding (+24–61%
> faster replies) with nothing to configure. One caveat (failure record
> F-002): at very deep contexts the draft-context cap can degrade to
> baseline speed; for ultra-long sessions pick `baseline` in the menu (or
> run `LLM_KV=baseline`).

**Keep this terminal open** — the server runs in the foreground. To stop it
later, press `Ctrl+C` (or from another terminal: `pkill -TERM -f llama-server`).

### Verify it actually works

Open a **second** terminal:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "coder-primary",
       "messages": [{"role": "user", "content": "Say hello in one word."}],
       "max_tokens": 10}'
```

You should get a JSON reply containing a short completion from the model.
If you get a connection error, the server is not running yet — go back and
check the server terminal for errors (and give it a minute: large models
take time to load into VRAM).

---

## Step 6 — Install VS Code and Cline

1. Install VS Code: <https://code.visualstudio.com/> (or it may already be there).
2. Open VS Code → Extensions panel (`Ctrl+Shift+X`).
3. Search for **Cline** (publisher id `saoudrizwan.claude-dev`) → Install.

---

## Step 7 — Configure Cline to use your local model

1. Make sure the server from Step 5 is still running.
2. Open the Cline panel (robot icon in the activity bar).
3. Click the **gear icon (⚙️)** — either in Cline's header or on the setup
   screen — to open settings.
4. Fill in exactly these values:

| Setting | Value |
|---|---|
| API Provider | **OpenAI Compatible** |
| Base URL | `http://127.0.0.1:8080/v1` |
| API Key | `not-needed` (any text works; it is never checked) |
| Model ID | `coder-primary` |
| Context Window | match the server's `-c` value the launcher printed (e.g. `262144` for the flagship at full GPU offload) |
| Diff strategy | **Search and Replace** |
| Supports Prompt Cache | **Yes** |

5. Save. In the auto-approve settings, at minimum allow **read files** and
   **read directory structure** so the agent can explore without asking
   every five seconds.

---

## Step 8 — First conversation

In the Cline panel, type something simple:

> "List the files in this project and tell me what it does."

- **The first message is slow** (it can take a minute or more). That is
  normal: the model reads Cline's tool definitions and warms up.
- **Follow-up messages are fast** — the server caches the repeated prefix.

If it replies coherently, 🎉 you have a fully local AI coding assistant.
Try a small real task next: "Add a comment header to scripts/test_server.sh".

---

## Step 9 — After it works: optional upgrades

Now that you have a working baseline, everything else is optional. The best
part: **you can now ask Cline to do these with you** — it can read this
repository's docs and configure itself.

| Upgrade | What it gives you | Where |
|---|---|---|
| Agent rules (`.clinerules/`) | Structured workflows, coding standards, skills | Copy `.clinerules/` into your project; see [FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) §8 |
| Tab autocomplete | A second tiny model (`:8081`) for instant completions | `scripts/start_autocomplete_server.sh` |
| Auto-start at boot | Server runs as a systemd service | `configs/local-llm.service` + `scripts/service_manager.sh` |
| Speed modes | Qwen4 already defaults to `maxspeed` (+24–61%); switch to `baseline` for ultra-deep sessions | `LLM_KV=baseline` with `start_server.sh` |

---

## Troubleshooting (the common ones)

| Symptom | Fix |
|---|---|
| `nvidia-smi` not found | NVIDIA driver not installed — see Step 1.1 |
| Build fails with CUDA errors | CUDA toolkit missing/mismatched — see Step 1.2 |
| `llama-server: command not found` | The build script's symlink dir isn't on your PATH — open a new terminal, or add `~/.local/bin` to PATH |
| Server exits with "failed to fit params" / OOM | Model too big for your VRAM — pick a smaller model in Step 4, or lower the context the launcher asks for |
| `curl` gets "connection refused" | Server not running — start it (Step 5) and wait until the health check passes |
| Cline says "Connection error" / 404 | Check Base URL is exactly `http://127.0.0.1:8080/v1` and Model ID is exactly `coder-primary` |
| First reply takes minutes | Normal (cold cache). Later replies are fast. |
| Everything is very slow (single-digit tok/s) | Model is running on CPU — the CUDA build failed in Step 3; rebuild |

For deeper issues (crashes at long context, benchmark failures, etc.) see
[FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) §12 and
[docs/performance/](docs/performance/README.md).

---

## Appendix — Doing it manually (without the repo's scripts)

If you prefer raw commands (or want to understand what the scripts do):

```bash
# 1. Build llama.cpp with CUDA
git clone https://github.com/ggml-org/llama.cpp ~/local-llm-bin/llama.cpp
cd ~/local-llm-bin/llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86" -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-cli
mkdir -p ~/.local/bin
ln -sf ~/local-llm-bin/llama.cpp/build/bin/llama-server ~/.local/bin/llama-server
ln -sf ~/local-llm-bin/llama.cpp/build/bin/llama-cli   ~/.local/bin/llama-cli
# (CMAKE_CUDA_ARCHITECTURES: 86 = RTX 30-series, 89 = RTX 40-series,
#  90 = H100. Check your GPU generation.)

# 2. Download the flagship model
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ4_XS/*" \
  --local-dir ~/hdd/local-llm/downloads

# 3. Run the server (Qwen4 flagship, 24 GB GPU)
llama-server \
  --model ~/hdd/local-llm/downloads/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --alias coder-primary \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 -c 131072 -np 1 \
  -ctk q8_0 -ctv q8_0 -fa on \
  --cache-prompt
```

Flag glossary: `-ngl 99` = offload all layers to GPU · `-c` = context window
(tokens) · `-ctk/-ctv q8_0` = 8-bit KV cache (halves memory use, negligible
quality loss) · `-fa on` = FlashAttention · `--cache-prompt` = reuse the
repeated system-prompt prefix between turns (the biggest speed win for agent
use) · `-np 1` = one request slot (keeps the cache un-contended).

The model file is split in 2 shards; llama.cpp finds shard 2 automatically
from shard 1 — always point `--model` at the `-00001-of-00002` file.

---

*Next reading: [README.md](README.md) (repository overview) ·
[FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) (every phase, every knob) ·
[DAILY_WORKFLOW.md](DAILY_WORKFLOW.md) (day-2 operations).*