# Daily Usage & Boot Workflows

Two workflows are available to start and use your local AI coding assistant in VS Code.

> Machine paths resolve env var → `config.env` → `configs/settings.yaml`
> (`paths:`) → built-in default (see FULL_SETUP_GUIDE.md Phase 1); per-model
> defaults (context, speed mode, VRAM target, aliases, on-disk `dir:`) come
> from the `configs/models.yaml` registry. Commands below assume you are in
> your clone of this repository.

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
- Choose a context window, or press Enter for the model's registry default (256k policy). The speed mode defaults per model (Qwen4 → `maxspeed` via the MTP capability probe; others → `baseline`; `ngram` works on any model) and can be overridden with `LLM_KV=`.
- You are then asked how much VRAM (GB) to allocate — press Enter for the default (24 GB, full offload).
- Wait ~90–120 seconds while weights load. The script runs in the **foreground**: keep the terminal open.

**Fast path (no prompts):** for the daily Qwen 4 driver, pick model + speed mode via env:
```bash
LLM_MODEL=qwen4 LLM_KV=maxspeed ./scripts/start_server.sh   # Qwen4 max-speed (MTP n2 + q4_0 + -bs)
LLM_MODEL=qwen4 LLM_VISION=1 ./scripts/start_server.sh      # Qwen4 + image inputs (needs mmproj-F16.gguf, ~0.9 GB extra VRAM)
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

The installer renders `configs/local-llm.service` (a pure template, no policy
of its own) into `~/.config/systemd/user/`: it substitutes this repo's path
and renders the `LLM_VRAM` / `LLM_CTX` / `LLM_KV` environment defaults
**from the served model's `configs/models.yaml` registry entry** (falling
back to `configs/settings.yaml`), prompting for the model if needed. The
unit execs `scripts/start_server.sh`, so the service uses exactly the same
registry/config/flag logic as a manual launch. To preview instead of install:
`./scripts/service_manager.sh render`; override defaults with
`LLM_MODEL=qwen4 LLM_VRAM=24 ./scripts/service_manager.sh install`.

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
./scripts/eval/speed/benchmark.sh <tag> --long        # single A/B run (health-check + cache-protection guard)
./scripts/eval/speed/benchmark.sh report              # pivot saved runs; `compare A.json B.json` diffs two
./scripts/eval/speed/benchmark_all.sh --all            # or: ./scripts/eval/speed/benchmark_all.sh qwen4 deepseek
python3 scripts/eval/speed/bench_summary.py --presentation && python3 scripts/eval/speed/update_readme_benchmarks.py   # refresh the README run table
```

Results: `benchmarks/results/*.json` + `benchmark_summary.csv`. Benches ask
before evicting the live server's warm prompt cache (confirm at the prompt, or
set `BENCH_ACK_CACHE_EVICTION=1`); see [FULL_SETUP_GUIDE.md](FULL_SETUP_GUIDE.md)
§10 and [docs/performance/](docs/performance/README.md).

---

## Optional: Quality Evaluation

Score response quality/reasoning of the running server against benchmark datasets
(completion-style, greedy — zero run-to-run noise):

```bash
./scripts/eval/quality/eval_quality.sh smoke --limit 5    # ~1 min gsm8k sanity check
./scripts/eval/quality/eval_quality.sh core               # humaneval, humaneval_plus, mbpp, gsm8k
./scripts/eval/quality/eval_quality.sh frontier           # aime25, mmlu_pro, ifeval (many hours)
./scripts/eval/quality/eval_livecodebench.sh smoke        # LiveCodeBench (own harness, .venv-lcb)
./scripts/eval/eval_dashboard.sh                  # Streamlit UI: queue/track runs, browse results (:8501)
```

Results: `benchmarks/results/eval/<model-tag>/<stamp>_<tier>/` and
`benchmarks/results/livecodebench/<model-tag>/<stamp>_<mode>_<release>/`
(JSON + logs). The eval wrappers carry the same cache-protection guard as the
benches (`EVAL_ACK_CACHE_EVICTION=1` / `LCB_ACK_CACHE_EVICTION=1` to
acknowledge non-interactively); suite selection, harness details, and gotchas
documented in [docs/EVALUATION.md](docs/EVALUATION.md).

---

## Quick Reference Summary

| Action | Option A (Manual) | Option B (Service) |
| :--- | :--- | :--- |
| **Start** | `./scripts/start_server.sh` (interactive: auto-discovered model menu + VRAM + speed mode; or `LLM_MODEL=qwen4 LLM_KV=maxspeed` for no-prompts) | `./scripts/service_manager.sh start` |
| **Stop (Free VRAM)** | Press `Ctrl+C` in terminal | `./scripts/service_manager.sh stop` |
| **Status Check** | Check open terminal | `./scripts/service_manager.sh status` |
| **Change Model** | Select any model from the auto-discovered menu (`./scripts/list_models.sh`) | Edit `Environment=LLM_MODEL=` in `~/.config/systemd/user/local-llm.service`, then `restart` |
| **Change Context Size** | `LLM_CTX=<tokens>` env var before launch | Edit `Environment=LLM_CTX=` in the installed unit, then `restart` |
| **Vision (image input)** | `LLM_VISION=1` env var before launch (attaches `mmproj-F16.gguf` via `--mmproj`; download it with `./scripts/download_models.sh` option 5/6 or `hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir $LOCAL_LLM_MODEL_DIR`) | Add `Environment=LLM_VISION=1` to the installed unit (the launcher finds the projector itself), then `restart` |
| **Benchmark all models** | `./scripts/eval/speed/benchmark_all.sh --all` (stop the daily server first) | — |
| **Quality evaluation** | `./scripts/eval/quality/eval_quality.sh smoke/core/frontier`; LiveCodeBench via `eval_livecodebench.sh`; UI via `eval_dashboard.sh` (server must be running; cache-eviction ack may be required) | same — the service is just the server |
