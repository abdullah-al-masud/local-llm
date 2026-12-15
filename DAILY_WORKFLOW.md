# Daily Usage & Boot Workflows

Two workflows are available to start and use your local AI coding assistant in VS Code.

> All scripts resolve machine-specific paths via `config.env`
> (copy `config.env.example`; see FULL_SETUP_GUIDE.md Phase 1). Commands below
> assume you are in your clone of this repository.

---

## Option A: On-Demand Manual Launch (Recommended)

Best when balancing machine learning training runs with software engineering. Gives you full manual control over GPU VRAM.

### 1. Start the Server
Open a terminal and run:
```bash
cd /path/to/local-llm   # your clone of this repository
./scripts/start_server.sh
```
- The menu now **auto-discovers every GGUF model** in `LOCAL_LLM_MODEL_DIR` (`./scripts/list_models.sh` shows the roster with size/blocks/ctx). Pick the number for your model — typically **Qwen 4 35B A3B** (flagship; 256k context default), **Qwen 2.5 Coder 32B** (daily driver), or **DeepSeek R1 Distill 32B** (deep reasoning).
- You are then asked how much VRAM (GB) to allocate — press Enter for the safe default (all current free VRAM).
- Wait ~90–120 seconds while weights load. The script runs in the **foreground**: keep the terminal open.

**Fast path (no prompts):** for the daily Qwen 4 driver, pick model + speed mode via env:
```bash
LLM_MODEL=qwen4 LLM_KV=maxspeed ./scripts/start_server.sh   # Qwen4 max-speed (MTP n2 + q4_0 + -bs)
```
Or run `./scripts/start_server.sh` interactively (pick the Qwen4 entry, then speed mode). Foreground (`Ctrl+C` to stop). Logs: `~/llama-server-mtp.log` (max-speed) / `~/llama-server.log` (baseline).
Override context if needed: `LLM_CTX=131072 ./scripts/start_server.sh`.

### 2. Open VS Code & Work
Open VS Code:
```bash
code .
```
- **Agent & Chat (Cursor Composer / Copilot Chat alternative):** Click **Cline** on the sidebar. Type your prompt to create/edit files, run tests, debug autonomously, or ask questions about the codebase.

### 3. Stop / Free VRAM for Training
Press `Ctrl+C` in the server terminal. All 24 GB of VRAM is freed immediately for PyTorch/CUDA training.
(Or from any terminal: `pkill -TERM -f llama-server`.)

---

## Option B: Automatic Background Service (systemd)

Best for zero friction. Starts automatically on system boot like an operating system daemon.

### One-Time Setup:
```bash
cd /path/to/local-llm   # your clone of this repository
./scripts/service_manager.sh install
```

### Daily Operations:
- **Auto-started on boot:** Open VS Code and start coding immediately.
- **Check server status:**
  ```bash
  ./scripts/service_manager.sh status
  ```
- **View live server logs:**
  ```bash
  ./scripts/service_manager.sh logs
  ```
- **Temporarily stop (to free VRAM for GPU training):**
  ```bash
  ./scripts/service_manager.sh stop
  ```
- **Restart after training finishes:**
  ```bash
  ./scripts/service_manager.sh start
  ```

---

## Optional: Batch Benchmarks

Measure every model in `LOCAL_LLM_MODEL_DIR` end-to-end (each gets its own fresh
server; the script refuses to run while a `llama-server` is already up, so stop
your daily server first):

```bash
./scripts/benchmark_all.sh --all            # or: ./scripts/benchmark_all.sh qwen4 deepseek
python3 scripts/bench_summary.py --presentation && python3 scripts/update_readme_benchmarks.py   # refresh the README run table
```

Results: `benchmarks/results/*.json` + `benchmark_summary.csv`; see
[FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md) §11 and
[docs/performance/](docs/performance/README.md).

---

## Quick Reference Summary

| Action | Option A (Manual) | Option B (Service) |
| :--- | :--- | :--- |
| **Start** | `./scripts/start_server.sh` (interactive: auto-discovered model menu + VRAM + speed mode; or `LLM_MODEL=qwen4 LLM_KV=maxspeed` for no-prompts) | `./scripts/service_manager.sh start` |
| **Stop (Free VRAM)** | Press `Ctrl+C` in terminal | `./scripts/service_manager.sh stop` |
| **Status Check** | Check open terminal | `./scripts/service_manager.sh status` |
| **Change Model** | Select any model from the auto-discovered menu (`./scripts/list_models.sh`) | Edit model path in `configs/local-llm.service` |
| **Change Context Size** | `LLM_CTX=<tokens>` env var before launch | Edit `configs/local-llm.service` |
| **Benchmark all models** | `./scripts/benchmark_all.sh --all` (stop the daily server first) | — |
