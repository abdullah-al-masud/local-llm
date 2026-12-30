# 13 — YAML Configuration (settings + model registry)

**Goal:** one governable place for every default the scripts use — where the
server listens, how much VRAM to target, what each speed mode passes to
llama-server, which context window a model defaults to, and what to download
for each model — instead of values scattered through bash scripts.

---

## The two files

| File | Governs | Edited by |
|------|---------|-----------|
| `configs/settings.yaml` | **Model-independent** policy: server host/port/alias/flags, VRAM policy (targets, thresholds, waits), **speed-mode profiles** (baseline/ngram/maxspeed), vision companion conventions, on-disk layout (`paths:`), benchmark + eval-wrapper defaults (`eval:`), and the fallbacks used when a model has no registry entry | Anyone changing behaviour |
| `configs/models.yaml` | The **model registry**: everything that plausibly differs **per model** — `models:` (alias, default ctx, default speed, VRAM target, canonical `dir:`, vision/DFlash, eval tokenizer, extra `search_dirs:` on other disks) + `downloads:` recipes (optional `dest_dir:` / `model:` link) | Anyone adding/configuring a model |

Both files are committed to git (they are policy, not machine state). The
`paths:` section of settings.yaml holds the on-disk layout as portable `~`
values; per-machine deviations go in the (gitignored) `config.env` — see
`config.env.example`. Precedence for paths: env var -> `config.env` ->
`paths:` -> script built-in default.

## The bridge: `scripts/yconf.py`

Scripts never parse YAML themselves; everything goes through the bridge
(system `python3` + PyYAML):

```bash
python3 scripts/yconf.py validate                  # sanity-check both files
python3 scripts/yconf.py get server.port           # one value
python3 scripts/yconf.py shell settings            # eval-able YCONF_* assignments
python3 scripts/yconf.py shell speed-profile --name maxspeed
python3 scripts/yconf.py speed-args --name maxspeed  # spec args, env overrides applied
python3 scripts/yconf.py model-config --path P --name N --alias A
python3 scripts/yconf.py search-dirs                # extra model roots (models.yaml)
python3 scripts/yconf.py models-list               # id/match/alias registry table
python3 scripts/yconf.py download-menu
python3 scripts/yconf.py download-files --id qwen4-35b-a3b-iq4xs
```

`shell settings` emits every leaf of the served sections (`server`,
`defaults`, `paths`, `vram`, `vision`, `bench`, `eval`) as
`YCONF_<PREFIX>_<KEY>` —
adding a key to the YAML needs no code change.

## Precedence (unchanged philosophy)

```
environment variable (LLM_*/BENCH_*)  ->  YAML  ->  built-in default
```

Every `LLM_*` / `BENCH_*` override that worked before still works: e.g.
`LLM_MTP_UBATCH=256` replaces the `--ubatch-size` value from the
`maxspeed` profile (the flag→env mapping lives in `yconf.py`).

## Who reads what

- `env.sh` — resolves `MODEL_DIR` / `LOG_DIR` / `BIN_DIR` / `LLAMA_CPP_DIR`
  from the `paths:` section (env vars and `config.env` override), and exposes
  `model_search_roots()` = MODEL_DIR + every registry `dir:`/`search_dirs:`.
- `start_server.sh` — host/port, alias suffix, always-on flags, VRAM policy,
  speed profiles, context defaults, per-model speed/VRAM/dir defaults, vision/
  DFlash behaviour, eval tokenizer (all via the model registry), wait-loop
  settings. Model discovery scans `MODEL_DIR` **plus** every registry-declared
  `dir:` / `search_dirs:` root (hot models on an SSD, bulk on an HDD).
- `gguf_info.py` — server aliases come from the registry `alias:` field
  (single source of truth; the old hardcoded roster is now only a no-PyYAML
  fallback), and `--all` accepts multiple scan roots.
- `benchmark_all.sh` / `benchmark.sh` — bench defaults; discovery over the
  same registry roots. The `mtp` benchmark mode uses the **same** maxspeed
  profile as the launcher (previously the two had drifted: ubatch 256 vs 512).
  MTP applicability uses the authoritative tensor probe
  (`gguf_info.py --caps`), not a filename heuristic.
- `download_models.sh` — the entire menu; recipes come from `models.yaml`
  (per-recipe `dest_dir:`, or a `model: <id>` link that targets the model's
  `dir:`, overrides the MODEL_DIR destination).
- `service_manager.sh` — renders `configs/local-llm.service`; the rendered
  `LLM_VRAM`/`LLM_CTX`/`LLM_KV` defaults come from the **registry entry of
  the model being served** (falling back to settings.yaml), so the boot unit
  matches per-model policy instead of a global default.
- `eval/quality/eval_quality.sh` — port/concurrency/timeout/`max_length` from
  `settings.yaml eval:`; tokenizer pairing from the registry `tokenizer:`.

## Common tasks

**Change a default** (e.g. VRAM target, port, ngram parameters):
edit `configs/settings.yaml`, then `python3 scripts/yconf.py validate`.
No script edits, no restarts of anything except the next launch.

**Add a new model:**
1. Append a `downloads:` entry to `configs/models.yaml` (HF repo id + exact
   file paths — shards and companions like `mmproj`/`dflash`; optional
   `dest_dir:` to bypass MODEL_DIR, e.g. straight to an SSD).
2. Optionally append a `models:` entry if it needs non-default behaviour:
   - `match:` — case-insensitive substrings against path/name/alias
   - `alias:` — server alias list (keep historical aliases so saved benchmark
     tags stay comparable)
   - `default_ctx:` — context default applied when the prompt is left blank
   - `default_speed:` / `vram_target_gb:` — per-model launch defaults
     (fall through to `settings.yaml` when absent)
   - `vision_shared_dir: true` — also search MODEL_DIR root for `mmproj`
   - `dflash: true` — auto-attach `dflash-*.gguf` draft models
   - `tokenizer:` — eval pairing (`repo:` + `include:` + `local:` under
     MODEL_DIR); `EVAL_TOKENIZER` still overrides
   - `search_dirs:` — extra directories to scan for this model's GGUFs
     (machine-local; lets a model live on a second disk)
   - `dir:` — the model's canonical on-disk directory (absolute/~ path);
     discovery scans it automatically and download recipes can target it via
     `model: <id>`
3. `./scripts/download_models.sh` → pick the new menu entry.

Discovery (`gguf_info.py`) still scans the disk; the registry only supplies
behaviour. Unregistered models keep working with the fallback defaults
(`models.yaml defaults:` + `settings.yaml`), exactly as before.

**Tune a speed mode:** edit `speed_profiles.<name>` in `settings.yaml`
(`kv`, `log`, `batch_sampling`, `spec_args`). Both the launcher and the
benchmark runner pick the change up automatically.

**Put a hot model on an SSD** (faster first load / prefill):
1. Set `dir: "/mnt/ssd/local-llm/<model>"` on its `models:` entry (or a
   `search_dirs:` root if the files are already spread across a disk).
2. Move the existing GGUFs there — or re-download: give the recipe
   `model: <model-id>` so it lands in the model's `dir:` (or set `dest_dir:`
   explicitly; `dest_dir` wins over the link).
3. Nothing else: every discovery path (launcher, `list_models.sh`,
   benchmarks) scans the registry roots, and `yconf.py validate` checks the
   wiring. Keep bulk models under MODEL_DIR — the SSD stays free for other
   tasks.

## Failure behaviour

- Missing/unparseable YAML → scripts exit with a clear `[!] yconf: ...`
  error (fail fast, no silent defaults).
- `yconf.py validate` checks required keys, unique download ids, and that
  bundles only reference existing ids — run it after editing.
- Regression tests: `tests/test_yconf.py` (run via
  `python3 -m unittest discover -s tests`).