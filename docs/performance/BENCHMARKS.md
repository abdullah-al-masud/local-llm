<!-- docs/performance/BENCHMARKS.md -->
# Benchmarks — LLM Inference Performance

> All speed numbers from `scripts/eval/speed/bench_llm.py` (server-side `timings` are
> authoritative) and [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) `probe.py` (MTP acceptance; optional clone via `scripts/clone_reference_repos.sh`). Raw JSON in
> [`../../benchmarks/results/`](../../benchmarks/results/). Hardware: RTX 3090 Ti
> 24 GB, llama.cpp b13185, Qwen4-35B-A3B UD-IQ4_XS.

## Measurement methodology

- **Harness:** [`scripts/eval/speed/bench_llm.py`](../../scripts/eval/speed/bench_llm.py) — 3 prompts
  (`short_greedy` ≤128 tok, `code_greedy` ≤384 tok, `prefill_med` ~537 tok),
  greedy, fixed `max_tokens`, records decode t/s, TTFT, prefill t/s, VRAM, and a
  SHA-256 of the output for hash-equality checks. `--compare A.json B.json` diffs
  two runs.
- **Acceptance probe:** [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) `probe.py`
  (optional clone: `scripts/clone_reference_repos.sh`)
  — measures real MTP draft acceptance + peak decode tok/s (the server's own
  "100% acceptance" counter is unreliable on this MoE-hybrid class, per the
  `thc1006` audit, so we measure manually).
- **Discipline** (from `thc1006`: 9.4 pp noise on identical configs): matched
  baselines, fixed token caps, VRAM + build recorded per run. **Caveat learned
  in F-002:** short greedy benches do **not** predict deep-session stability.

## Run timeline (2026-12-14)

| Time | Tag | Config | Decode (short/code/prefill_med) | Note |
|---|---|---|---|---|
| 07:59 | baseline | q8_0, no MTP | — / **empty** / — | F-003 (code_greedy empty) |
| 08:03 | baseline2 | q8_0, no MTP | ~124 / — / ~117 | early |
| 09:08 | plain2 | q8_0, no MTP | 134.5 / 134.8 / 131.7 | mislabeled "mtp"; MTP had crashed |
| 09:23 | — | q8_0 + MTP | — | **F-001** startup OOM |
| 17:16 | baseline | q8_0, no MTP | 120.6 / 121.4 / 116.6 | clean re-run (the comparison baseline) |
| 17:24 | *switchover* | → MTP n2 + q4_0 + `-bs` | — | max-speed server live |
| 17:27 | maxspeed | MTP n2 + q4_0 + `-bs` | 150.5 / 189.2 / 179.0 | **cold** (first run) |
| 17:29 | maxspeed_warm | MTP n2 + q4_0 + `-bs` | 149.1 / 195.3 / 174.9 | **warm** |
| ~17:31 | probe | MTP n2 + q4_0 + `-bs` | **217.1 peak, 89% accept** | acceptance probe |
| 17:37–18:03 | — | MTP under real load | — | **F-002** deep-context OOM (24×) |
| ~18:05 | restart | q8_0, no MTP (baseline) | — | baseline restored (live at the time) |

## Roster benchmark (2026-12-15, all discovered models, ctx 16384)

Batch run via `./scripts/eval/speed/benchmark_all.sh` (fresh `llama-server` per model,
harness defaults: `-ngl 99`, `-c 16384`, q8_0 KV). Source:
`benchmarks/results/benchmark_summary_presentation.csv`; the README run table is
synced from the same CSV by `scripts/eval/speed/update_readme_benchmarks.py`.

| Model (tag) | Short decode | Code decode | Cold prefill (~2–3k tok) | Peak VRAM | Hash-stable |
|---|---|---|---|---|---|
| **qwen4-35b-a3b UD-IQ4_XS** | **131.0** | **134.0** | 123.5 tok/s | 19.3 GiB | yes |
| qwen4-35b-a3b UD-IQ3_S | 131.2 | 135.3 | 114.4 tok/s | 17.4 GiB | yes |
| qwen3.8-27b UD Q4_K_M | 49.7 | 49.6 | 1248.0 tok/s | 15.9 GiB | yes |
| qwen2.5-coder-32b-instruct | 41.1 | 41.0 | 1348.6 tok/s | 21.1 GiB | yes |
| deepseek-r1-distill-qwen-32b | 41.1 | 40.9 | 1150.8 tok/s | 21.1 GiB | **no** |
| qwen2.5-coder-1.5b-instruct-q8_0 | 302.3 | 320.0 | 11812.4 tok/s | 2.5 GiB | **no** |

Notes:
- The two `no` rows mean the two greedy passes did not produce byte-identical
  output — speed numbers are approximate for those runs; **investigation OPEN**
  (suspect harness reasoning-content capture on those model/chat-template
  combinations, cf. F-003).
- These runs used the harness-launched servers (q8_0 KV, no MTP), so the Qwen4
  numbers (~131–135 tok/s) are the *baseline-path* bar; the live max-speed
  server adds MTP speculation on top.
- Cold-prefill outliers from the 2026-12-14 max-speed runs (38.9 tok/s) remain
  unexplained (F-005 class: first-request re-ingest); the 2026-12-15 cold
  numbers above are consistent within the roster.

## Headline: decode speed (tok/s) — baseline vs max-speed

| Workload | baseline (q8_0) | max-speed **cold** | max-speed **warm** | Δ (warm) |
|---|---|---|---|---|
| short_greedy | 120.6 | 150.5 | 149.1 | **+24%** |
| code_greedy | 121.4 | 189.2 | 195.3 | **+61%** |
| prefill_med | 116.6 | 179.0 | 174.9 | **+50%** |
| *probe (peak)* | — | **217.1** | — | MTP 89% accept |

```
decode tok/s   (1 block ≈ 5 tok/s)
short_greedy
  baseline      120.6 |████████████████████████████
  maxspeed      150.5 |██████████████████████████████████████
  maxspeed-warm 149.1 |██████████████████████████████████████▌
code_greedy
  baseline      121.4 |████████████████████████████
  maxspeed      189.2 |██████████████████████████████████████████████
  maxspeed-warm 195.3 |████████████████████████████████████████████████
prefill_med
  baseline      116.6 |███████████████████████████
  maxspeed      179.0 |██████████████████████████████████████████
  maxspeed-warm 174.9 |██████████████████████████████████████████▌
probe (peak)    217.1 |██████████████████████████████████████████████████
```

## VRAM budget (MiB)

| Config | Idle/loaded VRAM | Headroom (of 24,564) |
|---|---|---|
| baseline (q8_0, no MTP) | 23,492 – 23,541 | ~1,020–1,070 |
| **max-speed (q4_0 + MTP n2 + `-bs`)** | **22,767 (load) / 22,939–22,970 (steady)** | **~1,600** |

**Counter-intuitive result:** max-speed uses **~725 MiB LESS** than baseline
*despite adding the MTP draft*, because q4_0 KV is ~725 MiB smaller than q8_0.
The freed headroom is what let MTP fit at startup — but see F-002: the draft's
memory still **grows with context depth** and OOMs around ~130k tokens.

## TTFT / prefill

| Workload | baseline TTFT | maxspeed cold | maxspeed warm | Note |
|---|---|---|---|---|
| short_greedy | 0.14s | 0.14s | 0.11s | prompt cached |
| code_greedy | 0.10s | 0.14s | 0.11s | prompt cached |
| prefill_med | 0.19s | **13.76s** | **1.87s** | cold = first-request re-ingest (F-005) |

MTP adds ~11–12% to prefill/TTFT (sudoingX). The 13.8s cold number is a
first-request artifact, not a regression (F-005).

## Long-context decode curve (baseline, from live session logs)

Sustained decode drops sharply with context depth — the motivation for MTP:

| Context | Sustained decode (1.5k–12.5k gens) |
|---|---|
| < 1k (bench) | ~134 tok/s |
| 63k – 86k | 56 – 62 tok/s |
| 86k – 114k | 54 – 60 tok/s |
| 114k – 153k | 49 – 59 tok/s |

sudoingX measured q4_0+MTP n2 recovering much of this: @130K = **109.6 tok/s
(1.88×)**, @262K = **76.2 (2.01×)**. Our own probe hit **217 tok/s** at short ctx
with 89% acceptance — consistent with their +45% short-ctx figure. **But** the
deep-context recovery is exactly where F-002's draft-ctx OOM bites on b13185.

## Quality / hash checks

- **Weights:** identical GGUF (mtime 2026-12-11), no re-quant — every run loads
  the same `Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}.gguf`.
- **MTP:** lossless by design (greedy verify). On/off at identical KV should
  hash-match (gate not fully run before F-002 interrupted).
- **`-bs`:** byte-identical output (sudoingX verified; documented +5–6%).
- **q4_0 KV:** the only numerics change. turboquant: 4-bit values ≈ lossless
  (cos_sim 0.997) on Qwen3.5; sudoingX did *not* measure Qwen4 KV quality beyond
  MTP acceptance. **User waived quality/KV fidelity for this speed push.**