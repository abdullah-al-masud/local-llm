<!-- docs/recommended-repos-ttft-triage.md -->
# Triage: repos/recommended_repos_ttft.csv (2026-12-25)

> **Goal:** find repos that improve *time-to-first-token* (cold prefill of very
> large agent prompts, cache-miss re-ingest) on the current stack:
> RTX 3090 Ti 24 GB (sm_86) · llama.cpp b13185 (patched) · Qwen4-35B-A3B
> UD-IQ4_XS · maxspeed mode · `-np 1` · `--cache-prompt`.
>
> **Method:** 50 CSV rows mapped against the existing 100-row triage
> (`docs/recommended-repos-triage.md`, 2026-12-16) and
> `RESEARCH_INFERENCE_SPEEDUPS.md`. Non-obvious candidates had READMEs fetched
> (GitHub pages + GitHub API). ~35 rows overlap the prior triage; verdicts
> carry over unless new evidence below changes them.
>
> **CSV data-quality notes (LLM-agent-generated list):**
> - `EdenEm/mistral.rs` → **404**; canonical repo is `EricLBuehler/mistral.rs`.
> - `NVIDIA/GenAI-Perf` → **404 / removed**; only unrelated mirrors remain.
> - `SJTU-IPADS/PowerInfer` → renamed **`Tiiny-AI/PowerInfer`**.
> - `PygmalionAI/aphrodite-engine` → renamed/redirected **`dphnAI/sonar`**.

---

## Bottom line

**Nothing on this list changes the ranked TTFT action plan** (shrink cold
prompt / protect prompt cache / model→NVMe / `--ubatch-size` / warmup ping).
The only two categories that actually target TTFT are:

1. **Prefix/KV-cache reuse across requests** — LMCache, SGLang
   RadixAttention, vLLM prefix caching. All require **migrating off
   llama.cpp** (vLLM/SGLang ecosystem). Research pass 2 already assessed and
   deferred this (multi-user-throughput focus; 24 GB @ 256k fit uncertain;
   Qwen4-hybrid support unverified). We approximate the same win in-place via
   `--cache-prompt` + cache-protection discipline (never point eval/benchmark
   traffic at live `:8080`).
2. **Prefill attention kernels** — FlashAttention/FlashInfer. llama.cpp
   already builds with its own FA (`-fa on`); FlashInfer is vLLM/SGLang-only.

Speculative-decoding repos (Medusa, EAGLE, self-spec, lucidrains) target
**decode throughput, not TTFT** — and Qwen4 already ships an MTP head that
maxspeed mode uses. Quantization-tool repos don't apply: the model is already
UD-IQ4_XS and quality-validated (weights are sacred).

**Watch trigger:** if we ever migrate to vLLM/SGLang for Qwen4 (e.g., if
llama.cpp hybrid-model support stalls or a 24 GB fit is proven), LMCache
(CacheBlend prefix reuse, KV offload) becomes the right TTFT tool — revisit
then, not before.

---

## Newly verified this pass (not in the 2026-12-16 triage)

| Repo | Verdict | Evidence |
|---|---|---|
| `EricLBuehler/mistral.rs` (CSV URL wrong) | SKIP | Rust engine; no verified Qwen4-hybrid path; migration off patched llama.cpp without demonstrated gain |
| `SJTU-IPADS/PowerInfer` (→ `Tiiny-AI/PowerInfer`) | SKIP | README verified: **only ReLU/ReGLU/Squared-ReLU activation models — "we do not support Qwen … now"**; designed for models that *don't fit* VRAM; ours fits with `-ngl 99` and research showed expert offload is a regression |
| `SafeAILab/EAGLE` | SKIP | Speculative decoding = decode speedup (2–3×), **not TTFT**; needs per-model draft-head training (1–2 days on 8×3090) or pretrained EAGLE3 head (none for Qwen4-hybrid); integrates vLLM/SGLang, not llama.cpp; our MTP head already deployed |
| `dilab-zju/self-speculative-decoding` | SKIP | Exists (ACL'24, 231★); research code, Llama-only (`modeling_llama.py`), per-model skip-layer Bayesian search; decode-only, no engine integration |
| `lucidrains/speculative-decoding` | SKIP | Exists (307★); exploratory PyTorch research (early-exit, ProphetNet); not production, no serving-engine integration |
| `NVIDIA/kvpress` | SKIP | Exists (1.3k★); KV-cache compression **research/benchmark lib for HF transformers**; not a serving integration; we already run q4_0 KV in llama.cpp |
| `NVIDIA/GenAI-Perf` | SKIP | **URL dead (404)**; was Triton/TRT-LLM/vLLM benchmarking anyway; `scripts/eval/speed/bench_llm.py` + bench JSONs already cover our harness |
| `PygmalionAI/aphrodite-engine` (→ `dphnAI/sonar`) | SKIP | Repo renamed; vLLM-based engine (continuous batching, prefix caching, MTP/EAGLE spec-dec) for Dolphin/Pygmalion roleplay serving; same migration class as vLLM/SGLang, no unique single-stream TTFT win |
| `LostRuins/koboldcpp` | SKIP | Verified: **fork of llama.cpp** + KoboldAI UI single-file wrapper; no inference feature beyond our tuned patched build |
| `turboderp/exllamav2` | SKIP | Verified: **archived** — "Development continues on ExLlamaV3"; exllamav3 is already SHORTLIST in the 2026-12-16 triage (and that's a decode-speed play, not TTFT) |
| `microsoft/BitNet` | SKIP | Exists (42.9k★); 1-bit/1.58-bit CPU-focused inference framework; no Qwen4-hybrid path |
| `huggingface/candle` | SKIP | Exists (21.6k★); Rust ML framework; no Qwen4-hybrid serving path; migration without proven gain |

## Carried over from the 2026-12-16 triage (overlap rows)

| # | Repo | Verdict | Reason (prior triage / research doc) |
|---|---|---|---|
| 1 | llama.cpp | EXPLORED | Our engine; b13185 locally patched |
| 2 | Ollama | SKIP | Wraps llama.cpp-class engines; no edge over tuned server |
| 3 | vLLM | SKIP | Multi-user throughput serving; assessed research pass 2; 24 GB@256k fit uncertain |
| 4 | SGLang | SKIP | Same as vLLM (RadixAttention is the TTFT-relevant feature, but migration-gated) |
| 5 | MLC LLM | WATCH | Compiled engine; Qwen4-hybrid unconfirmed; migration without proven gain |
| 6 | TensorRT-LLM | SKIP | Datacenter/Hopper-oriented; CUDA 13; large migration |
| 7 | MLX-LM | SKIP | Apple Silicon only |
| 10 | LMDeploy | WATCH | Engine migration (HF/AWQ, CUDA 12.8); no proven single-stream win |
| 11 | Text Generation Inference | SKIP | Serving migration; no demonstrated gain for this class on 24 GB |
| 12 | llamafile | SKIP | llama.cpp single-file packaging; no speed change |
| 14 | LocalAI | SKIP | Wrapper over llama.cpp-class engines |
| 15 | ONNX Runtime GenAI | SKIP | On-device/CPU/NPU focus; no Qwen4-hybrid path |
| 16 | ONNX Runtime | SKIP | ONNX LLM path weak for this class on Linux/CUDA |
| 17 | OpenVINO GenAI | SKIP | Intel hardware target |
| 18 | IPEX-LLM | SKIP | Intel CPU/GPU hardware target |
| 21 | MLX | SKIP | Apple Silicon framework |
| 22 | MNN | SKIP | Mobile/edge runtime |
| 23 | MediaPipe | SKIP | On-device/mobile pipelines |
| 24 | FastChat | SKIP | Aging serving/eval framework; no unique value |
| 25 | DeepSpeed | SKIP | Distributed training/inference; single-GPU workstation |
| 26 | Modular MAX | SKIP | Platform migration; heavy lock-in, uncertain LLM maturity |
| 27 | ggml | SKIP | Tensor library underneath llama.cpp; tracks automatically |
| 28 | Optimum Intel | SKIP | Intel hardware target |
| 29 | Optimum | SKIP | Export/integration tooling; not a TTFT lever |
| 30 | LLM Compressor | SKIP | Quantization for vLLM path; wrong ecosystem; weights already final |
| 31 | NVIDIA Model Optimizer | SKIP | TensorRT-ecosystem tooling |
| 32 | bitsandbytes | SKIP | PyTorch fine-tuning/memory tool; not a GGUF lever |
| 33 | HQQ | SKIP | Research quantization format; not a lever |
| 34 | LLM-AWQ | SKIP | AWQ requires vLLM/TRT-style migration |
| 35 | GPTQModel | SKIP | Re-quantization tooling; model already UD-quantized & quality-validated |
| 36 | TorchAO | SKIP | PyTorch quantization lib; not in stack |
| 37 | FlashAttention | SKIP | llama.cpp already builds with its own FA (`-fa on`) |
| 38 | FlashInfer | SKIP | Kernels for vLLM/SGLang stacks only |
| 39 | Triton | SKIP | Custom kernel dev = major effort; engine near-optimal per research |
| 40 | CUTLASS | SKIP | Low-level kernel library; not a direct lever |
| 41 | Transformer Engine | SKIP | FP8 requires Hopper+; we're Ampere sm_86 |
| 42 | LMCache | SKIP → **WATCH** | KV tiering for vLLM/SGLang only; no llama.cpp integration (topics: vllm/pytorch). See Watch trigger above |
| 43 | Medusa | SKIP | Needs fine-tuned extra heads; Qwen4 ships MTP (better, already deployed) |

*(Row numbers refer to the `recommended_repos_ttft.csv` rank column.)*

---

## Conclusion

The CSV is a generic popularity-ranked list, not tailored to this stack: 4 of
50 URLs are wrong/renamed, ~35 rows duplicate the December triage, and the
TTFT-relevant minority (LMCache, SGLang/vLLM prefix caching, FlashInfer) is
all gated behind an engine migration that prior research deferred. The
effective TTFT levers remain operational, not new repos:

1. Shrink the cold prompt (MCP tool-schema trim — biggest single win).
2. Protect the single prompt-cache slot (`-np 1`; never cross-contaminate with eval traffic).
3. Move model shards HDD → NVMe (kills mmap page-fault stalls during prefill).
4. Raise `--ubatch-size` (512 first, measure cold-prefill tok/s).
5. Startup warmup ping in `start_server.sh`.
