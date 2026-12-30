# Speed Modes & Automation Roadmap

<!-- docs/SPEED_MODES_AND_AUTOMATION.md -->
How inference speed modes work today — capability-gated and registry-driven
since the 2026-12 config rework — and what remains on the automation
roadmap (automated side-by-side llama.cpp upgrades) without breaking
existing setups.

---

## 1. The three speed modes explained

`scripts/start_server.sh` offers three launch presets. They differ in **four
independent ingredients**:

| Ingredient | baseline | maxspeed | ngram |
|---|---|---|---|
| **Speculative decoding** | none | **MTP** — the model's own draft heads predict ~2 extra tokens per step, verified in parallel (`--spec-type draft-mtp --spec-draft-n-max 2`) | **ngram-mod** — pattern-matches repeated spans from the prompt/context; needs no model weights (`--spec-type ngram-mod`) |
| **KV cache quantization** | `q8_0` | `q4_0` (≈ halves KV VRAM → more context headroom on 24 GB) | `q8_0` |
| **GPU sampling** | off | **`-bs`** (sampling on GPU, avoids CPU round-trips) | off |
| **Batch sizing** | llama.cpp defaults | tuned: `--ubatch-size 512 --batch-size 1024 --spec-draft-n-ubatch 64 --spec-draft-sampling greedy` | defaults |

Measured effect on Qwen4-35B-A3B (UD-IQ4_XS, warm): **maxspeed +24–61%**
decode tok/s vs baseline; ngram is VRAM-neutral and helps repetitive/agentic
workloads most.

### "maxspeed" vs "MTP" — the relationship

MTP is the *engine*; maxspeed is the *car* (engine + fuel + tires):

```
maxspeed = MTP speculation  (the big win: parallel draft verification)
         + q4_0 KV cache    (memory: bigger ctx fits)
         + -bs GPU sampling (latency: no CPU sampling round-trip)
         + tuned batch sizes (throughput)
```

You cannot get maxspeed without MTP on Qwen4, but MTP alone is only one of
the four ingredients. Conversely, ngram mode proves speedups are possible
*without* MTP — any model can use it.

### Why MTP is not universal

MTP speculative decoding requires **draft weights baked into the GGUF** —
extra prediction heads the model was trained with (Qwen4-35B-A3B ships them;
that's why `--spec-type draft-mtp` works). Models without MTP heads cannot
use it; there is nothing to draft from. Other families use *different*
speculation mechanisms:

| Family | Speculation mechanism | Needs |
|---|---|---|
| Qwen4 / Qwen4-exp | MTP draft heads | weights inside the main GGUF |
| GLM-5.4 | DFlash2 draft model | a **second** GGUF (e.g. `GLM-5.4-DFlash2`) |
| Kimi K3.1 | DSpark draft model | a **second** GGUF (e.g. `Kimi-K3.1-Pro-DSpark-Q4_0.gguf`) |
| **Any model** | ngram-mod | **nothing** — pure pattern matching |

---

## 2. Current architecture (registry + capability-gated modes)

The old `IS_QWEN4` name heuristic is **gone**. Two mechanisms replaced it
(config rework, 2026-12): the **model registry** (`configs/models.yaml` —
per-model `default_speed`, `default_ctx`, `vram_target_gb`, aliases,
on-disk `dir:`) and a **capability probe** (`gguf_info.py --caps` scans the
GGUF's tensor directories for MTP/nextn draft weights). A mode is applied
only when its ingredients actually exist for the selected file.

```mermaid
flowchart TD
    A["start_server.sh"] --> R["registry lookup<br/>configs/models.yaml match →<br/>alias, default_ctx, default_speed,<br/>vram_target_gb, dir / search_dirs"]
    R --> B["gguf_info.py discovery<br/>recursive scan (MODEL_DIR + declared dirs),<br/>reads GGUF headers: arch, quant,<br/>size, layers, ctx cap"]
    B --> C{"model menu<br/>default = largest"}
    C --> P["capability probe<br/>gguf_info.py --caps:<br/>MTP draft tensors in this GGUF?"]
    P --> D{"modes this model supports"}
    D -- "MTP detected + registry<br/>default_speed: maxspeed" --> E["maxspeed applied<br/>(menu can still pick<br/>baseline / ngram)"]
    D -- "no MTP weights" --> F["baseline default<br/>(fallback printed); ngram<br/>still offered — weight-free"]
    E --> G["context window prompt<br/>default from registry (256k policy);<br/>free-form: 100k / 320k / 1m / raw"]
    F --> G
    G --> H["VRAM target prompt<br/>0=CPU-only, mid=hybrid layer calc,<br/>≥autofit-min=auto-fit; default from<br/>registry vram_target_gb"]
    H --> I["vision: auto-find mmproj gguf"]
    I --> J["launch FOREGROUND:<br/>llama-server + tee log"]
    J --> K{"load failed with<br/>VRAM / OOM error?"}
    K -- yes --> L["auto-retry WITHOUT -ngl:<br/>llama.cpp auto-fit layers,<br/>rest stays in system RAM"]
    K -- no --> M["run / fail with genuine<br/>error printed on cmd"]
```

### What gates what today

| Gate | Mechanism | Effect |
|---|---|---|
| MTP availability | capability probe (`gguf_info.py --caps` tensor scan), **not** a name heuristic | `maxspeed`'s MTP branch applies only when draft weights are detected in the selected GGUF; otherwise the launcher falls back to baseline with a printed note. Any MTP-capable checkpoint gets maxspeed with zero code changes |
| Per-model defaults | `configs/models.yaml` registry (`default_speed`, `default_ctx`, `vram_target_gb`, `alias`, `dir:`) | Registered models launch with tuned defaults; unregistered ones fall through to `defaults:` → `settings.yaml` → script defaults |
| DFlash companions | registry `dflash: true` + auto-attach of `dflash-*.gguf` | Muse-Glimmer gets draft-model speculation without MTP |
| ngram speculation | weight-free (`--spec-type ngram-mod`) | Offered / works on **any** model |
| q4_0 KV assumption | speed profiles in `configs/settings.yaml` | KV economics still fixed per profile — per-arch KV sizing remains a future knob (MLA models differ) |
| F-002 MTP draft-ctx patch | patches/ + `LLAMA_MTP_DRAFT_CTX` | Qwen4-at-256k mitigation with graceful degradation; other models have their own failure modes |
| Layer/ctx metadata | gguf_info.py | Some GGUFs (e.g. Kimi trunk GPTQ) lack headers → `TOTAL_LAYERS=99` fallback |

**What already generalizes (no change needed):** model discovery, registry
defaults, capability-gated speed modes, ctx shorthand input, VRAM modes, OOM
auto-retry, vision auto-search, fail-fast diagnostics, and *all*
benchmarking/eval tooling (they talk to the OpenAI-compatible API on :8080,
model-agnostic by construction).

---

## 3. Target architecture (automated building blocks)

Three automation layers, each independently useful:

### Layer A — Capability-based auto-speed ✅ IMPLEMENTED (2026-12)

The `IS_QWEN4` name heuristic was replaced by the **capability probe**
(`gguf_info.py --caps`) plus the `configs/models.yaml` registry: the probe
decides which modes a model can run, the registry's `default_speed` decides
what it runs by default, and `LLM_KV=` overrides interactively or from env.
What shipped is described in §2; the original design sketch is kept below
for reference:

```mermaid
flowchart TD
    A["model selected"] --> B["probe capabilities"]
    B --> B1{"GGUF metadata:<br/>MTP draft tensors present?"}
    B --> B2{"companion draft GGUF found<br/>next to model?<br/>DFlash2 / DSpark / draft-mtp"}
    B --> B3["ngram-mod always available<br/>(weight-free)"]
    B1 -- yes --> C["MTP mode available"]
    B2 -- yes --> D["draft-model spec mode<br/>auto-add spec-draft-path"]
    B3 --> E["ngram mode available"]
    C --> F{"interactive or auto?"}
    D --> F
    E --> F
    F -- interactive --> G["menu shows ONLY modes<br/>this model supports"]
    F -- "LLM_SPEED=auto" --> H["pick best available:<br/>MTP, then draft-model,<br/>then ngram, then baseline"]
    G --> I["apply mode bundle:<br/>spec args + KV quant + -bs + batches"]
    H --> I
    I --> J["per-model config overrides<br/>configs/models/tag.env<br/>KV type, spec args, ctx default"]
```

**Key rule:** a mode is offered only if its *ingredients* exist for that
model. Qwen4 keeps today's exact behavior (MTP detected via metadata instead
of name); a future MTP-capable model gets maxspeed automatically with zero
code changes; a non-MTP model still gets ngram + `-bs` + tuned KV instead of
nothing.

### Layer B — Automated llama.cpp upgrades (side-by-side, never in-place)

```mermaid
flowchart TD
    A["upgrade_llama_cpp.sh"] --> B["git fetch in<br/>local-llm-bin/llama.cpp"]
    B --> C["build in llama.cpp-builds/bXXXX/<br/>CURRENT BUILD UNTOUCHED,<br/>server keeps serving"]
    C --> D{"MTP draft-ctx patch<br/>applies cleanly?"}
    D -- yes --> E["patched build"]
    D -- no --> F{"upstream fixed<br/>draft-ctx OOM?"}
    F -- yes --> G["unpatched build:<br/>patch obsolete, retire it"]
    F -- unknown --> H["unpatched build +<br/>warning: F-002 may return"]
    E --> I["SMOKE TEST:<br/>load 1.5B model on scratch port,<br/>require listening + 1 completion"]
    G --> I
    H --> I
    I -- pass --> J["atomically re-point<br/>local/bin/llama-server symlink"]
    I -- fail --> K["nothing changed,<br/>report why, old build stays"]
    J --> L["keep N=3 builds,<br/>llama-server-rollback to revert"]
    L --> M["optional validation run:<br/>bench pair 1.5B + Qwen4 +<br/>eval smoke, flag regressions over 5%"]
```

**Safety rails:** refuses to run while a server is active; the old build is
functional until the new one passes smoke test; rollback is one command;
upgrade is manual or reminder-triggered — never an unattended swap.

### Layer C — Per-model config table ✅ IMPLEMENTED (as one YAML registry, 2026-12)

Shipped differently than the sketch below: instead of one `.env` file per
model, a single **`configs/models.yaml` registry** holds all per-model
fields (`match`, `alias`, `default_ctx`, `default_speed`, `vram_target_gb`,
vision/DFlash behaviour, eval tokenizer pairing, `search_dirs`, canonical
`dir:`). Resolution chain: registry entry → registry `defaults:` →
`configs/settings.yaml` → script default. New model → new GGUF lands →
discovery picks it up → registry entry optional (absent entry = sensible
settings.yaml defaults). See
[details/13-yaml-configuration.md](details/13-yaml-configuration.md).

Original sketch (superseded):

```
configs/models/
  qwen4-35b-a3b.env      # KV=maxspeed-tuned, spec=draft-mtp, ctx_default=256k
  glm-4.7-flash.env      # KV=auto (MLA arch), spec=none, note: chonk quant
  kimi-linear-48b.env    # requires llama.cpp >= bXXXX (kimi-linear arch)
  ...
```

---

## 4. Generalization summary

| Building block | Today | Generalized? | Change needed |
|---|---|---|---|
| Model discovery / menu | recursive GGUF scan | ✅ already | none |
| ctx input (100k/320k/1m/raw) | free-form parser | ✅ already | none |
| VRAM modes (full/hybrid/CPU) | target-GB → layer calc | ✅ already | none |
| OOM auto-retry (drop -ngl → auto-fit) | VRAM-error grep + relaunch | ✅ already | none |
| Vision (mmproj auto-search) | dir scan | ✅ already | none |
| Benchmarks & evals (bench_llm, lm-eval, LCB, dashboard) | OpenAI API on :8080 | ✅ already | none |
| Fail-fast diagnostics | log grep + print | ✅ already | none |
| **Speed modes** | capability-gated (tensor probe) + registry `default_speed` | ✅ done | — |
| **MTP applicability** | probe detects draft tensors in any GGUF; DFlash companions auto-attach; ngram everywhere | ✅ done | — |
| **KV quant choice** | q4_0/q8_0 fixed per profile in `settings.yaml` | ⚠️ | per-arch KV economics as a profile knob |
| **llama.cpp upgrades** | manual rebuild | ❌ | Layer B: side-by-side build script (~150 lines) |
| **MTP patch lifecycle** | manual apply/check | ⚠️ | auto-try on upgrade; retire if upstream fixed |
| **Architecture support** | binary-dependent | ❌ never in our code | only newer llama.cpp (Layer B solves) |
| GGUF metadata gaps (Kimi trunk) | TOTAL_LAYERS=99 fallback | ⚠️ | per-format parsing or config override |

## 5. Recommended order (updated after the 2026-12 config rework)

1. ~~Layer A (capability probe)~~ — **done**: probe + registry removed the
   Qwen4 name gate; any MTP-capable model now gets maxspeed automatically.
2. ~~Layer C (per-model config)~~ — **done**: `configs/models.yaml` registry.
3. **Layer B** (side-by-side upgrade script) — the remaining roadmap item;
   unlocks models that need newer llama.cpp builds; everything else keeps
   working unchanged.
4. **Validation hook** — bench pair + eval smoke after each upgrade.