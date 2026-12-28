<!-- docs/recommended-repos-triage.md -->
# Triage: docs/recommended-repos.csv (2026-12-16)

> **Goal:** find repos that improve *single-stream token speed* (agent loop /
> code generation) **without degrading response quality**, on the current stack:
> RTX 3090 Ti 24 GB (sm_86) · llama.cpp b13185 (patched) · Qwen4-35B-A3B
> UD-IQ4_XS · maxspeed mode (MTP n2 + q4_0 KV + `-bs`) · `--cache-prompt`.
>
> **Method:** every CSV row triaged against established constraints and prior
> research (`RESEARCH_INFERENCE_SPEEDUPS.md`). Non-obvious candidates had their
> READMEs fetched and — for the shortlist — were shallow-cloned into `repos/`
> (gitignored) and inspected at source level.

---

## Shortlist (verified by clone)

### 1. `turboderp-org/exllamav3` — engine A/B candidate (highest potential, highest effort)
- **Verified in clone:** `architecture/qwen4_exp.py` implements our exact model
  class — `GatedDeltaNet`, `QSAIndexer` (sparse attention), `PLELayer` (n-gram
  embeddings), MoE, hyper-connections — and registers `Qwen4MoeModel` /
  `Qwen4ExpModel` ("the same model under its release name"). MIT license, 2k★.
- **MTP:** `qwen4_exp_mtp.py` exists (MTP draft head for this architecture),
  but its own comments call the input-combine handling "a semantic guess that
  must be confirmed by acceptance" → experimental; would need our greedy-hash
  harness before trusting.
- **Server:** OpenAI-compatible API via **TabbyAPI** (official recommendation,
  separate repo) → could slot behind the same Cline provider boundary.
- **Features relevant to us:** EXL3 quantization (QTIP-based, Hessians on the
  fly), 2–8-bit KV cache quantization, PLE table streamed from disk by default
  (ties into our `--ple` quality lead), tensor/expert parallelism, CPU offload.
- **Blockers / costs (why this is an experiment, not a quick win):**
  1. No GGUF path — requires re-downloading HF safetensors weights (~70 GB)
     and running `convert.py` (hours for 35B-class).
  2. `torch>=2.6` with cu124–cu132 wheels → NVIDIA **driver upgrade** required
     (we are on CUDA 11.8 toolkit); Ampere sm_86 supported, but exllamav3's
     biggest kernel wins target newer architectures.
  3. Single-stream decode advantage over tuned llama.cpp on sm_86 is
     **unproven** — no published head-to-head for this model class.
- **Verdict:** SHORTLIST — time-boxed engine A/B if the cheap leads (PLE,
  `LLAMA_MOE_CACHE_IN_GRAPH`, clock lock) plateau. Gate everything through the
  existing greedy-hash + quality harness.

### 2. `EleutherAI/lm-evaluation-harness` — quality guardrail (adopt)
- **Verified in clone:** `lm_eval/models/` contains `openai_completions.py`,
  `api_models.py`, `litellm_llms.py` → can evaluate **our `:8080`
  llama-server endpoint directly** (`pip install lm_eval[api]`; base package
  no longer pulls torch since 2025/12). Code tasks present: `humaneval`
  (+plus/instruct variants), `mbpp` (+plus/instruct).
- **Why:** the stated requirement is "improve token speed **without decreasing
  response quality**". Today quality gating = greedy output-hash equality
  (catches numeric regressions) but has **no benchmark-level quality signal**.
  This adds code-gen quality A/B for: q4_0 KV vs q8_0, PLE engram on/off, any
  engine swap (exllamav3), or llama.cpp rebuilds.
- **Verdict:** SHORTLIST — highest value-per-effort on the list. Wire as a
  phase-2 gate in `benchmark_all.sh` (speed pass → quality pass → compare).

### 3. `huggingface/lighteval` — alternative quality harness (fallback only)
- **Verified in clone:** `src/lighteval/models/endpoints/` backend exists
  (litellm-based, OpenAI-compatible endpoints); 1000+ tasks, lighter install
  than OpenCompass.
- **Verdict:** SHORTLIST (low priority) — adopt only if lm-evaluation-harness
  task coverage or API ergonomics fall short. Do not run both.

## Watchlist (README-verified, not cloned)

| Repo | Why not now | Trigger to revisit |
|---|---|---|
| `thu-ml/SageAttention` | PyTorch SDPA replacement (int8/fp8 attention); **no llama.cpp integration**; porting to GGML CUDA is major effort; our decode is latency-bound (dependency chains), not attention-bound, and prefill is cache-dominated. | If prefill/TTFT ever becomes the wall and llama.cpp exposes pluggable attention |
| `kvcache-ai/ktransformers` | Heterogeneous CPU/GPU for MoE models that **don't fit** VRAM; ours fits with `-ngl 99` — research already showed expert offload is a *regression* here. | Future models >24 GB |
| `InternLM/lmdeploy` | TurboMind engine migration (HF/AWQ weights, CUDA 12.8 wheels); no demonstrated single-stream win for Qwen4-hybrid on 24 GB. | llama.cpp stalls on this model class |
| `mlc-ai/mlc-llm` | Compiled engine, no GGUF, Qwen4-hybrid support unconfirmed; migration cost without proven gain. | Same trigger as lmdeploy |

## Already explored / in use (skipped per instruction)

`QwenLM/Qwen4` (cloned, `repos/Qwen4`), `ggml-org/llama.cpp` + `ggml-org/ggml`
(our engine, patched), `unslothai/unsloth` (UD quants), `sudoingX/qwen4-35b-mtp`
(cloned; source of the maxspeed config), `sgl-project/sglang`,
`vllm-project/vllm`, `lightseekorg/tokenspeed` (all three assessed in
`RESEARCH_INFERENCE_SPEEDUPS.md` pass 2: multi-user throughput engines, not
single-stream latency; 24 GB@256k fit uncertain), `0xSero/turboquant`
(research §5; theory + vLLM route; llama.cpp fork route noted there).

---

## Full triage (CSV order, 100 rows)

Verdicts: **SKIP** (reason) · **EXPLORED** (done/in-use) · **SHORTLIST** · **WATCH**.

| # | Repository | Verdict | Reason |
|---|---|---|---|
| 1 | QwenLM/Qwen4 | EXPLORED | Official guidance; cloned in `repos/Qwen4`; cited throughout research doc |
| 2 | ggml-org/llama.cpp | EXPLORED | Our engine; b13185 locally patched (MTP draft-ctx cap) |
| 3 | unslothai/unsloth | EXPLORED | Source of UD-IQ4_XS/UD-IQ3_S quants we run |
| 4 | sgl-project/sglang | SKIP | Multi-user throughput serving; assessed pass 2 — wrong target for single-stream latency |
| 5 | vllm-project/vllm | SKIP | Same as sglang |
| 6 | lightseekorg/tokenspeed | SKIP | Assessed pass 2: Qwen4 recipes exist but target multi-user throughput |
| 7 | google-ai-edge/LiteRT-LM | SKIP | Mobile/edge (MediaPipe/Litert), not desktop GPU serving |
| 8 | Blaizzy/mlx-vlm | SKIP | Apple Silicon only — no Mac in testbed |
| 9 | sudoingX/qwen4-35b-mtp | EXPLORED | Cloned; source of MTP n2 + q4_0 maxspeed config & sweeps |
| 10 | ollama/ollama | SKIP | Wraps llama.cpp-class engines; no speed edge over our tuned patched server; different model store |
| 11 | turboderp-org/exllamav3 | **SHORTLIST** | Qwen4Moe/Qwen4Exp verified in source (GDN+QSA+PLE+MTP); TabbyAPI server; needs HF re-download + conversion + driver upgrade; see Shortlist §1 |
| 12 | huggingface/transformers | SKIP | Reference implementation; slow; not a serving path for GGUF |
| 13 | NVIDIA/TensorRT-LLM | SKIP | Datacenter/Hopper-oriented; CUDA 13; large migration; Qwen4-hybrid support uncertain |
| 14 | openvinotoolkit/openvino | SKIP | Intel CPU/iGPU hardware target |
| 15 | kvcache-ai/ktransformers | WATCH | For MoE that doesn't fit VRAM; ours fits → offload = regression (research-confirmed). See Watchlist |
| 16 | microsoft/onnxruntime | SKIP | ONNX LLM path weak for this class on Linux/CUDA; conversion + quality risk |
| 17 | ml-explore/mlx-lm | SKIP | Apple Silicon only |
| 18 | ModelCloud/GPTQModel | SKIP | Re-quantization tooling; model already UD-quantized & quality-validated |
| 19 | vllm-project/llm-compressor | SKIP | Quantization for the vLLM path; wrong engine ecosystem |
| 20 | huggingface/optimum-quanto | SKIP | PyTorch quantization; not in stack |
| 21 | mit-han-lab/llm-awq | SKIP | AWQ requires vLLM/TRT-style engine migration |
| 22 | IST-DASLab/gptq | SKIP | Research GPTQ implementation; superseded |
| 23 | NVIDIA/Model-Optimizer | SKIP | TensorRT-ecosystem quant/prune/spec-dec tooling |
| 24 | pytorch/ao | SKIP | PyTorch quantization lib; not in stack |
| 25 | triton-lang/triton | SKIP | Custom kernel dev = major effort; research verdict: engine near-optimal, decode latency-bound |
| 26 | Dao-AILab/flash-attention | SKIP | llama.cpp already builds with its own FA (`GGML_CUDA_FA_ALL_QUANTS=ON`) |
| 27 | flashinfer-ai/flashinfer | SKIP | Kernels for vLLM/SGLang stacks only |
| 28 | NVIDIA/cutlass | SKIP | Low-level kernel library; not a direct lever |
| 29 | deepspeedai/DeepSpeed | SKIP | Distributed training/inference; single-GPU workstation |
| 30 | EleutherAI/lm-evaluation-harness | **SHORTLIST** | API backends (`openai_completions.py`) + HumanEval/MBPP verified → quality gate on `:8080`; see Shortlist §2 |
| 31 | mlcommons/inference | SKIP | MLPerf datacenter benchmarking; heavy, wrong scale |
| 32 | ml-explore/mlx | SKIP | Apple Silicon framework |
| 33 | lm-sys/FastChat | SKIP | Aging serving/eval framework; no unique value vs our stack |
| 34 | InternLM/lmdeploy | WATCH | Engine migration (HF/AWQ, CUDA 12.8); no proven single-stream win for this class. See Watchlist |
| 35 | xorbitsai/inference | SKIP | Xinference = orchestration over llama.cpp/vLLM/etc.; we already own the launcher; zero inherent decode gain |
| 36 | ai-dynamo/dynamo | SKIP | Distributed multi-GPU serving |
| 37 | llm-d/llm-d | SKIP | Kubernetes-scale distributed inference |
| 38 | bentoml/llm-optimizer | SKIP | App-level eval/benchmarking; lm-evaluation-harness covers quality gating more directly |
| 39 | bentoml/BentoML | SKIP | Serving platform; adds no decode speed |
| 40 | mudler/LocalAI | SKIP | Wrapper over llama.cpp-class engines; no edge over direct tuned server |
| 41 | mozilla-ai/llamafile | SKIP | llama.cpp single-file packaging; no speed change |
| 42 | ray-project/ray | SKIP | Distributed infra; single-GPU workload |
| 43 | vllm-project/production-stack | SKIP | K8s production stack |
| 44 | triton-inference-server/server | SKIP | NVIDIA serving server; datacenter-oriented |
| 45 | microsoft/onnxruntime-genai | SKIP | README verified: on-device/CPU/NPU focus; no Qwen4-hybrid path; low activity (14★ mirror state) |
| 46 | openvinotoolkit/openvino.genai | SKIP | Intel hardware target |
| 47 | pytorch/executorch | SKIP | Mobile/edge runtime |
| 48 | NVIDIA/TensorRT | SKIP | Low-level graph compiler; datacenter GPU focus |
| 49 | intel/neural-compressor | SKIP | Intel quantization tooling |
| 50 | openvinotoolkit/nncf | SKIP | Intel quantization (QDQ) tooling |
| 51 | dropbox/hqq | SKIP | Research quantization format; not a decode lever |
| 52 | Vahe1994/AQLM | SKIP | Extreme low-bit research format; compute-heavy decode, quality risk |
| 53 | OpenGVLab/OmniQuant | SKIP | Research quantization |
| 54 | Tencent/AngelSlim | SKIP | Pruning/compression for edge deployment |
| 55 | IST-DASLab/marlin | SKIP | GPTQ kernel for vLLM/TensorRT-LLM ecosystem; N/A to llama.cpp |
| 56 | mit-han-lab/TinyChatEngine | SKIP | Mobile inference engine |
| 57 | thu-ml/SageAttention | WATCH | PyTorch SDPA replacement; no llama.cpp path; decode latency-bound not attention-bound. See Watchlist |
| 58 | thu-ml/SpargeAttn | SKIP | Sparse-attention research; same integration barrier as SageAttention |
| 59 | facebookresearch/xformers | SKIP | PyTorch memory-efficient attention; not in stack |
| 60 | linkedin/Liger-Kernel | SKIP | Triton kernels for training workloads |
| 61 | NVIDIA/TransformerEngine | SKIP | FP8 requires Hopper+; we're Ampere sm_86 |
| 62 | NVIDIA/apex | SKIP | Training utilities |
| 63 | deepseek-ai/FlashMLA | SKIP | MLA kernels for Hopper; Qwen4 uses GQA+QSA, not MLA |
| 64 | deepseek-ai/DeepGEMM | SKIP | FP8 GEMM, Hopper-oriented |
| 65 | deepseek-ai/DeepEP | SKIP | MoE expert-parallel communication for distributed setups |
| 66 | LMCache/LMCache | SKIP | KV tiering for vLLM/SGLang; we have `--cache-prompt` + cache-protection discipline |
| 67 | mit-han-lab/streaming-llm | SKIP | Streaming-attention research; trades away long-context quality |
| 68 | facebookresearch/LayerSkip | SKIP | Early-exit speculation requires per-model training |
| 69 | FasterDecoding/Medusa | SKIP | Needs fine-tuned extra heads; Qwen4 ships its own MTP head (better, already deployed) |
| 70 | hao-ai-lab/LookaheadDecoding | SKIP | README verified: HF-Transformers research code, per-model adaptation, no llama.cpp/vLLM integration; stale (30 commits); 35B fp16 wouldn't fit 24 GB anyway |
| 71 | intel/auto-round | SKIP | Quantization tooling; model already quantized; Intel-oriented |
| 72 | modelscope/ms-swift | SKIP | Fine-tuning framework; not a speed lever |
| 73 | hiyouga/LlamaFactory | SKIP | Fine-tuning framework |
| 74 | artidoro/qlora | SKIP | Fine-tuning method |
| 75 | deepspeedai/DeepSpeed-MII | SKIP | Serving infra; archived direction |
| 76 | vllm-project/vllm-ascend | SKIP | Huawei Ascend NPU |
| 77 | vllm-project/vllm-gaudi | SKIP | Intel Gaudi |
| 78 | AI-Hypercomputer/JetStream | SKIP | TPU/JAX serving |
| 79 | OpenBMB/CPM.cu | SKIP | Legacy CUDA engine; no Qwen4 |
| 80 | mit-han-lab/omniserve | SKIP | Research disaggregated serving; datacenter scale |
| 81 | ROCm/aiter | SKIP | AMD GPU kernels |
| 82 | modular/modular | SKIP | Mojo/MAX platform migration; heavy lock-in, uncertain LLM maturity |
| 83 | openxla/xla | SKIP | Compiler infrastructure; not a direct lever |
| 84 | apache/tvm | SKIP | Compiler infrastructure (underlies mlc-llm — see #85) |
| 85 | mlc-ai/mlc-llm | WATCH | Compiled engine; no GGUF; Qwen4-hybrid unconfirmed; migration without proven gain. See Watchlist |
| 86 | mlc-ai/web-llm | SKIP | In-browser inference |
| 87 | open-compass/opencompass | SKIP | README verified: heavy platform (conda + dataset prep); lm-evaluation-harness is the lighter API-backed fit |
| 88 | huggingface/lighteval | **SHORTLIST** (low prio) | `endpoints/` backend verified; alternative to lm-eval-harness only. See Shortlist §3 |
| 89 | NVIDIA/FasterTransformer | SKIP | Archived/deprecated |
| 90 | ggml-org/ggml | SKIP | Tensor library underneath llama.cpp; tracks it automatically |
| 91 | 0xSero/turboquant | EXPLORED | Research §5: KV-compression theory + vLLM route; llama.cpp fork route noted there |
| 92 | ModelTC/LightCompress | SKIP | Compression for vLLM/transformers ecosystem |
| 93 | FujitsuResearch/OneCompression | SKIP | Pruning research |
| 94 | SqueezeAILab/SqueezeLLM | SKIP | Research quantization (dense-layer sensitivity); not a decode lever |
| 95 | zhihu/ZhiLight | SKIP | README verified: Llama/DeepSeek-focused engine for PCIe GPUs; benchmarks are QPS/TTFT/TPOT vs vLLM; no Qwen4-hybrid; news ends 2025/05 |
| 96 | huggingface/optimum-intel | SKIP | Intel hardware target |
| 97 | iree-org/iree | SKIP | Compiler infrastructure |
| 98 | jax-ml/jax | SKIP | Framework; not a serving path here |
| 99 | neuralmagic/compressed-tensors | SKIP | Quantization format library for vLLM/TS ecosystem |
| 100 | bitsandbytes-foundation/bitsandbytes | SKIP | NF4/LLM.int8 for PyTorch fine-tuning/memory-constrained use; not a GGUF decode-speed lever |

*(Row-order note: `bitsandbytes` is CSV line 26 — between `pytorch/ao` (#24)
and `triton-lang/triton` (#25) — listed here as row 100 to avoid renumbering
the table. Total verified = 100 rows.)*

---

## Recommended next actions (ranked)

1. **Adopt `lm-evaluation-harness` as the quality gate** (`pip install lm_eval[api]`
   into a venv; run HumanEval/MBPP against `http://127.0.0.1:8080/v1` before
   and after each speed change). Directly serves "speed without quality loss".
2. **Close the cheap research-doc leads first** (they need no new repos):
   PLE engram (`--ple`, quality win at no speed cost), guarded test of
   `LLAMA_MOE_CACHE_IN_GRAPH=1`, clock lock (+~5%).
3. **Time-boxed exllamav3 A/B** (only if 1–2 plateau): driver upgrade check →
   download HF weights → convert at ~4 bpw → TabbyAPI → bench through the
   existing harness (greedy hashes + HumanEval/MBPP) vs llama.cpp maxspeed.
   Decision rule: adopt only if decode is faster *and* quality gate passes.
4. **Track the watchlist triggers** (SageAttention/llama.cpp pluggable
   attention; lmdeploy/mlc Qwen4-hybrid support; ktransformers for >24 GB
   models).