<!-- docs/performance/FAILURES.md -->
# Failure Reports — LLM Inference Performance

> Every failure that cost time or blocked a gain, with **raw evidence, root
> cause, resolution, and status**. Never silently fixed — logged so we never
> repeat it. Statuses: `RESOLVED` (fixed & verified) · `MITIGATED` (workaround
> in place, root cause open) · `OPEN` (unfixed, blocking) · `EXPLAINED` (not a
> defect; behavior understood) · `WORKAROUND` (avoided, root cause unknown).

## Summary table

| ID | Title | Severity | Status | Caused by |
|---|---|---|---|---|
| [F-001](#f-001) | MTP draft-context OOM at **startup** on q8_0 KV @ 256k | High | RESOLVED (q4_0 KV) | upstream #27569 + no VRAM headroom |
| [F-002](#f-002) | MTP draft-context OOM at **depth (~130k)** under real load | **Critical** | **MITIGATED** (draft-ctx cap patch, 2026-12-15) | draft ctx memory grows with depth; b13185 |
| [F-003](#f-003) | bench `code_greedy` returned empty output (one run) | Low | WORKAROUND | harness timing/reasoning capture |
| [F-004](#f-004) | foreground benchmark killed by next tool command | Low | RESOLVED | process management (use `setsid`) |
| [F-005](#f-005) | cold TTFT 13.8s looked like a prefill regression | Low | EXPLAINED | cold prompt cache + reduced ubatch |
| [F-006](#f-006) | MTP 3-block crash on b13185 (n-max 3) | Medium | MITIGATED (n-max 2) | b13185 MTP path |

---

## F-001 — MTP draft-context OOM at startup on q8_0 KV @ 256k

- **Date:** 2026-12-14 (session 1, ~09:23) · **Severity:** High · **Status:** RESOLVED (by q4_0 KV, session 2/3)
- **Symptom:** `llama-server` with `--spec-type draft-mtp` failed to load at
  `-c 262144`; server exited immediately.

**Evidence** (`~/llama-server-mtp.log`, the q8_0 attempt):
```
common_speculative_init_result: creating MTP draft context against the target model ...
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 32.00 MiB on device 0: cudaMalloc failed: out of memory
llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache
common_speculative_init_result: failed to create MTP context
load_model: failed to create MTP context
server_run_i: exiting due to model loading error
```

**Root cause:** the MTP draft context **inherits the target's full `n_ctx`**
(hardcoded, no flag caps it — upstream **#27569**), so it needs nextn-head
weights + draft/verify buffers + a KV cache sized for 256k *on top of* the
baseline's 23.5 GiB idle (24,564 MiB total). With **q8_0 KV** there was < 1 GiB
headroom, so even the draft KV allocation failed. Session 1 tried capping the
draft ctx (`LLAMA_MTP_DRAFT_CTX` = 131072/65536 → 256/32 MiB) — **still OOM**,
because MTP's total overhead (~0.7–1 GiB) exceeded the ~1.08 GiB headroom.

**Resolution:** switch the **main KV cache q8_0 → q4_0** (session 2 insight from
`sudoingX/qwen4-35b-mtp`: q4_0 + MTP n2 ceiling = 278,528 > 256k). q4_0 KV freed
~725 MiB, letting the draft context allocate at startup. **Verified:** max-speed
server loaded healthy at 22,957 MiB, `n_ctx=262144`, MTP draft context created.
> ⚠ This resolved the *startup* OOM but led directly to **F-002** (runtime OOM at
> depth) — fitting at startup ≠ surviving deep sessions.

**Lesson:** "it loads" is not "it works." Always test under realistic load (see F-002).

---

## F-002 — MTP draft-context OOM at depth (~130k) under real long-context load

- **Date:** 2026-12-14 (session 3, ~17:37–18:03) · **Severity:** **Critical** · **Status:** **MITIGATED** (2026-12-15: draft-ctx cap patch; max-speed re-enabled as launcher default)
- **Symptom:** the max-speed server (MTP n2 + q4_0 + `-bs`) ran fine for ~13 min
  and passed all short greedy benchmarks, then began failing **real long-context
  requests**. 24 errors total; a 125k-token task was cancelled and the server shut down.

**Evidence** (`~/llama-server-mtp.log`, first failure at uptime 13:28, `pos=130482`):
```
E init_batch: failed to prepare attention ubatches
W decode: failed to find a memory slot for batch of size 1024
E spec  process: llama_process(ctx_dft) head=0 failed rc=1 (pos=130482)
E srv   decode: failed to process speculative batch
E srv   update_slots: decode() failed: failed to process speculative batch
I slot  release: id 0 | task 12496 | stop processing: n_tokens = 131506
```
…repeated **24×** (last at uptime 19:46), always deep in long contexts. Final lines
show a cancelled 125,251-token task then `cleaning up before exit`.

**Root cause:** the MTP **draft context's memory grows with context depth**. At
~130k tokens the draft's attention compute/KV for a 1024-token batch could no
longer get a memory slot ("failed to find a memory slot for batch of size 1024")
→ the speculative batch failed → request errored. This is the runtime face of
upstream **#27569** (draft ctx inherits `n_ctx`) compounded by b13185's draft
memory management: the repo (`sudoingX`) notes MTP "VRAM grows with the window"
and recommends smaller `-ub` to fit deeper — but on b13185/24GB the draft path
still exhausts VRAM around ~130k even with q4_0 KV and `-ub 256`.

**Why benchmarks missed it:** `probe.py` (512 tokens) and `bench_llm.py`
(≤384-token completions, greedy) never reached ~130k context, and used greedy
sampling. Real agent traffic (long context + non-greedy + tool grammars) hit the
deep-context draft path and crashed. **Synthetic short-prompt benches are not
sufficient validation.**

**Resolution / current state (2026-12-14):** server **stopped**; **baseline restored**
(q8_0, no MTP) — stable, no speedup. The max-speed config remained built into
`start_server.sh` (maxspeed mode) but was not safe for deep sessions on b13185.

**Mitigation landed (2026-12-15):** `patches/llama-cpp-mtp-draft-ctx-cap.patch`
caps the MTP draft context (default **131072** tokens; overridable **without
rebuilding** via `LLAMA_MTP_DRAFT_CTX`) and, when a session grows past the cap,
**disables speculation for that request instead of crashing** — the target
decodes alone at baseline speed until the next request. `maxspeed` (patched
build) is the launcher default again and is the live config. Trade-off: deep
sessions past ~130k tokens lose MTP speed (graceful degradation, not a crash);
use `LLM_KV=baseline` when predictable deep-session behavior matters.

**Mitigations to explore (OPEN):**
1. **Upgrade llama.cpp to b13200+/master** — newer builds fix Qwen4 kernel/MTP
   issues (#33707, #33868) and may resolve draft memory management. *Preferred.*
2. ~~**Cap the draft context** so the draft doesn't inherit 256k.~~ **DONE
   (2026-12-15):** `patches/llama-cpp-mtp-draft-ctx-cap.patch` + the
   `LLAMA_MTP_DRAFT_CTX` env override; deep-context requests now degrade
   gracefully instead of crashing.
3. **Smaller `--batch-size`** (e.g. 512) to shrink the draft's per-batch memory.
4. **Restrict MTP to short/medium sessions** (≤ ~100k ctx), baseline for deep
   work — operational workaround, not a fix.

**Lesson:** validate speed changes under **realistic load** (long context +
sampled traffic), not just greedy short prompts. Add a long-context check to the
gate before declaring any win.

---

## F-003 — bench `code_greedy` returned empty output (one run)

- **Date:** 2026-12-14 (~07:59) · **Severity:** Low · **Status:** WORKAROUND
- **Symptom:** in `bench_20261214_075919_baseline.json`, the `code_greedy` row
  had `completion_tokens: 384`, `decode_s: 0.0`, `decode_tps: null`, and
  `sha256: e3b0c442…` (the SHA-256 of the **empty string**), `text_head: ""`.
  The other two prompts returned normally.
- **Root cause (probable):** harness reasoning-content/timing capture on that run
  — the server generated tokens but the client didn't record decode timing or
  text. Not a server defect (later runs of the same prompt produced full output).
- **Workaround:** re-run the benchmark; `bench_20261214_171621_baseline.json`
  and later runs all have valid `code_greedy` decode numbers. The empty-output
  row is excluded from comparisons.
- **Action:** if it recurs, inspect `bench_llm.py` reasoning-delta handling for
  the first request after server start.

## F-004 — foreground benchmark killed by the next tool command

- **Date:** 2026-12-14 (session 3) · **Severity:** Low · **Status:** RESOLVED
- **Symptom:** a foreground `probe.py` run produced a 0-byte log — the shell
  integration closed the terminal (and the process) when the next command ran.
- **Root cause:** this terminal's output capture is unreliable; foreground jobs
  get killed when a subsequent command opens a new shell.
- **Resolution:** run all long jobs **detached** with a done-flag:
  `setsid nohup bash -c '... ; echo DONE > /tmp/x.done' > /tmp/x.log 2>&1 < /dev/null &`,
  then poll for the done-flag. Adopted for every benchmark/switchover since.

## F-005 — cold TTFT 13.8s looked like a prefill regression

- **Date:** 2026-12-14 (session 3) · **Severity:** Low · **Status:** EXPLAINED
- **Symptom:** first `bench_llm.py --tag maxspeed` run showed `prefill_med`
  TTFT = **13.76s** (vs baseline ~0.3–0.5s warm). Looked like max-speed wrecked
  prefill.
- **Diagnosis:** the max-speed server had just started with a **cold prompt
  cache** (nothing cached), and the first request re-ingested the full prompt.
  Warm re-run: TTFT dropped to **1.87s**; short/code TTFT 0.11–0.14s. The cold
  number is a first-request artifact, not a regression. MTP does add ~11–12% to
  prefill/TTFT (sudoingX) but not 13.8s.
- **Action (optional):** if cold-prefill speed matters, raise `--ubatch-size`
  (q4_0 freed headroom) and OOM-test. Otherwise ignore.

## F-006 — MTP 3-block crash on b13185 (n-max 3)

- **Date:** pre-session-3 (known from repo + prior notes) · **Severity:** Medium · **Status:** MITIGATED
- **Symptom:** MTP with `--spec-draft-n-max 3` crashed on b13185.
- **Resolution:** use **n-max 2** (also the NVIDIA throughput peak per sudoingX
  sweep: n2 = 177.7 tok/s @ 80% accept vs n3 = 172.0 @ 63%). `start_server.sh`
  (maxspeed mode) defaults to n-max 2.
- **Note:** a newer build may fix 3-block; not worth chasing while n-max 2 wins.