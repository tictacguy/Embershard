# Local LLM inference on Apple Silicon: state of the art as of December 2026

Research note, 2026-12-17. Scope: single-user, batch-one inference of decoder-only LLMs on Apple Silicon Macs, with emphasis on what is relevant to Embershard (a GGUF loader and forward graph built directly on ggml's Metal backend, `llama` and `qwen2` architectures only).

## 0. Method and conventions

- Sources are primary where possible: arXiv papers, official repositories and their pull requests (PRs), release notes, and vendor technical posts. Each claim carries a link and the source date.
- Each topic separates **Verified** (a primary source states it with numbers, or the code was inspected) from **Speculative / unverified** (vendor marketing, forum or social media posts, secondary write-ups, claims without a reproducible setup).
- Sources dated before 2025 are marked **[pre-2025]**: they are background and may be superseded.
- Code statements about llama.cpp/ggml refer to the copy vendored in Embershard at `vendor/llama.cpp`, commit `20c5266f` (2026-06-15). Upstream has moved since; where a later PR matters it is cited separately.
- Three measurements were made locally for this note and are labelled **[local]**: a sampler micro-benchmark, and two tokenizer parity runs with Embershard's own `tok_test`. They are small and are reported with their exact conditions.
- Throughput is in tokens per second (t/s). "pp" is prompt processing (prefill), "tg" is token generation (decode). "KLD" is the mean Kullback-Leibler divergence of the quantized model's next-token distribution from the reference.

### 0.1 A first-order model of where time goes

Decode at batch one reads every active weight once per token, plus the KV cache for the current context. On Apple Silicon this makes decode memory-bandwidth bound and prefill compute bound, a split that every source below confirms (for example [Apple ML Research, 2025-11-19](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) and [BaseRT, arXiv 2607.19438](https://arxiv.org/abs/2607.19438)). A useful roofline is

    tg_max ≈ B / (W_active + KV_bytes(context))

where B is the unified memory bandwidth. Example, derived from [llama.cpp discussion #4167](https://github.com/ggml-org/llama.cpp/discussions/4167): Llama 2 7B Q4_0 is about 3.8 GB (6.74 B parameters at 4.5 bits per weight). On an M5 Max (614 GB/s) the bound is about 162 t/s and the measured tg128 is 119.92 t/s (74 percent); on an M2 Ultra (800 GB/s) the bound is about 211 t/s and the measured tg128 with flash attention at commit `c1d0e7a` is 125.21 t/s (59 percent). The ratio is the headroom that kernels, dispatch overhead and host work can still recover.

---

## 1. Metal kernels and Apple GPU features

### 1.1 Verified

**ggml-metal (llama.cpp), from the vendored source at `20c5266f`.**

- Matrix-vector and small-batch kernels. `ggml_mul_mat` dispatches to a matrix-vector kernel at batch 1, to `mul_mv_ext` kernels for batch 2 to 8 (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, IQ4_NL, F16, BF16) or 4 to 8 (k-quants), and to the simdgroup matrix-matrix kernel above 8 rows (`ggml-metal-ops.cpp`, `ne11_mm_min = 8`). The batch 2 to 8 path is what speculative verification uses.
- Flash attention. `kernel_flash_attn_ext` (tiled, for prefill) and `kernel_flash_attn_ext_vec` (for fewer than 20 query rows, i.e. decode and short verify batches). The vec kernel splits the KV sequence across up to 32 workgroups and reduces partial results in a second kernel (`flash_attn_ext_vec_reduce`), the "flash decoding" scheme. Supported K/V cache types are F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, with the restriction that K and V have the same type (`ggml_metal_device_supports_op`). Head sizes 32 to 576 are supported. The original quantized-KV Metal FA kernel was [PR #9735](https://github.com/ggml-org/llama.cpp/pull/9735) (2024-10) **[pre-2025]**.
- Metal 4 tensor API. [PR #16634](https://github.com/ggml-org/llama.cpp/pull/16634) (merged 2025-11-06) rewrote `mul_mm` and `mul_mm_id` to use `mpp::tensor_ops::matmul2d` from Metal Performance Primitives when available. In the vendored code the path is enabled only when the GPU name contains M5, M6, A19 or A20, because on M2 Ultra it was about 5 percent slower and on M4/M4 Max not faster (code comment in `ggml-metal-device.m`). Reported numbers in the PR, MacBook Pro M5 32 GB, Llama 3.1 8B Q4_0, `-ub 2048 -fa 1`: pp512 257.25 to 609.26 t/s, pp2048 247.79 to 540.15 t/s, tg128 22.56 to 22.88 t/s. Prefill gains, decode unchanged.
- Fusion and concurrency. The Metal backend fuses some op sequences at encode time and can reorder the graph to increase concurrent kernels (`GGML_METAL_FUSION_DISABLE`, `GGML_METAL_CONCURRENCY_DISABLE`, `GGML_METAL_GRAPH_OPTIMIZE_DISABLE`). The reorder pass (`ggml_metal_graph_optimize`) is invoked through the backend's `graph_optimize` hook, which `ggml-backend.cpp` calls only from the scheduler (`ggml_backend_sched`, line 1417), not from a direct `ggml_backend_graph_compute` call.
- Graph reuse. [PR #14482](https://github.com/ggml-org/llama.cpp/pull/14482) (merged 2025-07-17) reuses the previous `ggml_cgraph` when topology is unchanged. M2 Ultra, tg32: 1.02x to 1.04x (for example qwen2 1.5B Q4_0 206.63 to 215.55 t/s). The author found reusing Metal command buffers "not worth pursuing".
- Command-buffer pipelining. [PR #32947](https://github.com/ggml-org/llama.cpp/pull/32947) (merged 2026-11-25, after the vendored commit) encodes and commits the graph in 256-node chunks so the GPU starts earlier. Qwen3.5-0.8B Q8_0 tg128: M5 Ultra 305.9 to 357.6 t/s (+16.9 percent), M2 Ultra 230.0 to 256.1 t/s (+11.4 percent); prefill unchanged; a 27B Q4_0 on M3 Ultra unchanged; a downstream M5 Pro report +3.2 percent on a small model. The gain is per-token CPU encode latency, so it is largest for small models.
- Weight residency. ggml Metal maps mmapped model files with `newBufferWithBytesNoCopy` (no copy) and keeps buffers wired with residency sets on macOS 15 and later, with a keep-alive heartbeat (`ggml-metal-device.m`).

**MLX.**

- Kernel inventory ([mlx/backend/metal/kernels](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal/kernels), read 2026-12-17): `steel/` (tiled GEMM and attention), `sdpa_vector.h` (decode attention), `quantized.metal` and `fp_quantized.metal` (affine and microscaling formats), and `*_nax` variants (`quantized_nax`, `fp_quantized_nax`, `gated_delta_update_nax`) that target the M5 GPU Neural Accelerators.
- Release notes ([MLX releases](https://github.com/ml-explore/mlx/releases)): v0.32.2 (2026-08-25) "gqa-8 decode path reads each K/V byte only once"; v0.32.3 (2026-09-29) M5 Ultra matmul tunings and NAX attention for more head sizes; v0.32.5 (2026-11-25) `sdpa_split` kernels "for mid-sized rows, aimed at speculative decoding", `affine_qmv_nax`, `qmv_mma` for 3 to 16 rows, and sliding-window attention.

**Hardware.**

- M5 (base) GPU: 10 cores, "a dedicated Neural Accelerator in each core", programmable through "Tensor APIs in Metal 4"; unified memory bandwidth 153 GB/s ([Apple Newsroom, 2025-10-15](https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/)).
- Apple's own LLM measurements ([Apple ML Research, 2025-11-19](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)), `mlx_lm.generate`, 4096-token prompt, 128 generated tokens, MacBook Pro M5 24 GB vs a "similarly configured" M4: time-to-first-token speedup 3.33x to 4.06x, generation speedup 1.19x to 1.27x (Qwen3 1.7B/8B/14B, Qwen3-30B-A3B, gpt-oss-20b). The generation gain tracks the 120 to 153 GB/s bandwidth increase. Requires macOS 26.2 for the Neural Accelerators.
- Per-chip llama.cpp baselines ([discussion #4167](https://github.com/ggml-org/llama.cpp/discussions/4167), opened 2023-11-22, M5 rows added in 2026), Llama 2 7B, `llama-bench -p 512 -n 128 -ngl 99`: M5 Max 40-core (614 GB/s) Q4_0 pp512 3219.99, tg128 119.92; M5 Ultra 80-core (1228 GB/s) Q4_0 pp512 4944.66, tg128 179.10; M4 Max 40-core (546 GB/s) Q4_0 885.68 / 83.06. Caveat stated in the thread: M1 to M4 rows use build `8e672ef` (2023-11-21) and M5 rows use `c1d0e7a`, so cross-generation ratios mix hardware and software gains. The M2 Ultra re-run at `c1d0e7a` with FA (Q4_0 pp 1488.81, tg 125.21 vs 1238.48 / 94.27 at `8e672ef`) isolates about 33 percent of software gain in decode.
- [BaseRT (arXiv 2607.19438, 2026-07-21)](https://arxiv.org/abs/2607.19438) states that the M5 still advertises the `MTLGPUFamily.apple9` feature set, so the accelerators are not discoverable through the family query and are reached only through the Metal 4 tensor API; it reports that staging operands in threadgroup memory is unnecessary for peak GEMM on Apple GPUs.
- [Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon (arXiv 2610.31479, 2026-10-22)](https://arxiv.org/abs/2610.31479) ported CUDA kernels to Metal: FlashInfer-style split-KV attention gave +20 percent on M4 Pro and -3 percent on M2; Marlin-style W4A16 GEMM was negligible at M = 1; an MoE gather kernel gave +3 to 12 percent. It attributes partial transfer to public Metal lacking asynchronous copy and to batch-one decode.

### 1.2 Speculative / unverified

- M3 "Dynamic Caching" allocates GPU local memory "in hardware in real time" and "dramatically increases the average utilization of the GPU" ([Apple Newsroom, 2023-10-30](https://www.apple.com/newsroom/2023/10/apple-unveils-m3-m3-pro-and-m3-max-the-most-advanced-chips-for-a-personal-computer/)) **[pre-2025]**. No source found that quantifies its effect on LLM kernels (occupancy of register-heavy attention or dequantization kernels). M5 has "second-generation dynamic caching", also unquantified.
- "Over 4x the peak GPU compute performance for AI compared to M4" (Apple Newsroom, 2025-10-15). Peak, preproduction hardware, vendor test. Measured prefill gains in llama.cpp (about 2.4x at pp512) and MLX (3.3x to 4.1x TTFT) are lower or comparable.
- [Issue #30287](https://github.com/ggml-org/llama.cpp/issues/30287) proposes about 68 percent more prefill on M5 Max via tensor-API lane-occupancy tuning; [PR #29570](https://github.com/ggml-org/llama.cpp/pull/29570) adds a tensor-API flash attention kernel for F16 KV. Status and numbers not verified for this note.
- BaseRT headline claims (up to 6.4x prefill over llama.cpp, 3.9x over MLX, decode up to 1.75x / 1.33x on M5 Pro) come from the runtime's own authors; the code is public but no independent reproduction was found. See section 2 for the raw tables.
- The 2025 ggml Metal graph-reorder pass has no published end-to-end number that I could find; its effect for a given graph is unknown.

---

## 2. MLX vs llama.cpp on Apple Silicon

### 2.1 Architecture

| Aspect | llama.cpp / ggml (Metal) | MLX / mlx-lm |
|---|---|---|
| Execution model | Static `ggml_cgraph` built per ubatch, reused when topology is unchanged ([#14482](https://github.com/ggml-org/llama.cpp/pull/14482)); encoded to Metal command buffers | Lazy arrays; a graph is recorded and evaluated at `mx.eval` ([docs](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html)); `mx.compile` fuses elementwise chains and caches traced graphs, retracing on shape change ([docs](https://ml-explore.github.io/mlx/build/html/usage/compile.html)) |
| Weights | GGUF, mmapped, no-copy Metal buffers, many block formats (k-quants, i-quants, MXFP4, NVFP4, ternary) | safetensors; affine 1 to 8 bit with group 32/64/128, plus mxfp4, mxfp8, nvfp4 ([`mx.quantize`, v0.32.5](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)) |
| Attention | FA tiled + vec (split-KV) kernels, quantized KV read in-kernel | `steel` attention + `sdpa_vector`; SDPA accepts only fp16/bf16/fp32 K/V ([issue #3404](https://github.com/ml-explore/mlx/issues/3404), 2026-04) |
| M5 accelerators | Tensor API in `mul_mm`/`mul_mm_id` (2025-11), FA kernel proposed | `*_nax` kernels for GEMM, quantized GEMM, attention |
| Host language | C/C++, single binary | Python (mlx-lm) or Swift (mlx-swift-lm) over a C++ core |

### 2.2 Verified comparisons

1. **BaseRT paper, M5 Pro 48 GB, macOS (Darwin 25.4), llama.cpp build b9960 (Metal, defaults), mlx-lm 0.31.3 with MLX 0.32.0, five repetitions** ([arXiv 2607.19438](https://arxiv.org/abs/2607.19438), 2026-07). Same checkpoints "at matched quantisation" (GGUF Q4 vs MLX 4-bit are not bit-identical formats). Decode tg128, llama.cpp vs mlx-lm:

   | Model (4-bit) | llama.cpp | mlx-lm |
   |---|---|---|
   | Qwen3-0.6B | 386.1 | 398.1 |
   | Llama-3.2-1B | 267.1 | 298.0 |
   | Llama-3.2-3B | 120.0 | 131.0 |
   | Qwen3-30B-A3B | 96.7 | 97.7 |
   | Qwen3.6-35B-A3B | 63.1 | 101.9 |
   | Qwen3.6-27B (dense) | 15.4 | 18.4 |

   Prefill is mixed: at pp128 llama.cpp is ahead on small dense models (Qwen3-0.6B 10,559 vs 4,600 t/s) while at pp2048 MLX is ahead on several (Gemma-4-E2B 2,656 vs 13,187; Qwen3-30B-A3B 1,740 vs 2,676). Reading: on dense models decode differs by about 3 to 12 percent in MLX's favour; MoE decode and long-prompt prefill on M5 are where the two diverge, which is consistent with MLX's NAX kernels covering more of the prefill and MoE paths at that date.

2. **Rajesh et al., "Production-Grade Local LLM Inference on Apple Silicon"** ([arXiv 2511.05502](https://arxiv.org/abs/2511.05502), v1 2025-10-09). Mac Studio M2 Ultra 192 GB, MLX v0.26, llama.cpp b5963, Ollama 0.10.1, MLC-LLM 3d42929; primary model Qwen-2.5-Coder 3B. Reports steady-state decode MLX about 230 t/s, MLC-LLM about 190, llama.cpp about 150 ("short-context only"), Ollama 20 to 40, PyTorch MPS 7 to 9, and llama.cpp falling to about 1.2 t/s at 32k context. Assessment: the quantization format per framework is not matched in the text and the 32k llama.cpp figure is far below what FA-enabled llama.cpp shows elsewhere, so a configuration issue (for example FA off, or prompt reprocessing) is likely. Useful as a data point, not as a ranking.

3. **Within-framework baselines** that are reproducible by command: discussion #4167 for llama.cpp (section 1), Apple's M5 table for MLX (section 1).

### 2.3 Speculative / unverified

- Blog comparisons of mlx-lm vs llama.cpp (for example M3 Ultra Qwen3.5 9B 107.5 vs 77.8 t/s, "MLX halves at 30k context") were found only in secondary posts ([compute-market.com](https://www.compute-market.com/blog/mlx-vs-llama-cpp-apple-silicon-2026), [stridenote.net](https://stridenote.net/mlx-llamacpp-metalrt-apple-silicon/)) without commands or versions that I could check.
- A secondary summary of [arXiv 2601.19139](https://arxiv.org/abs/2601.19139) (vllm-mlx) reports 21 to 87 percent higher throughput than llama.cpp; not read in full for this note.
- General claim worth testing rather than citing: reported MLX decode numbers often exclude prefill, so end-to-end comparisons at long context can invert the ranking.

---

## 3. Quantization

### 3.1 Verified

**GGUF block formats.**

- k-quants ([PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684), 2023-06-05) **[pre-2025]**: Q2_K 2.5625, Q3_K 3.4375, Q4_K 4.5, Q5_K 5.5, Q6_K 6.5625 bpw (as stated in the PR; a later commenter notes the struct comment says 2.625 for Q2_K). LLaMA 7B wikitext perplexity: F16 5.9066, Q4_K_M 5.9601, Q6_K 5.9110.
- Importance matrix ([PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861), 2024-01-12) **[pre-2025]**: per-tensor diagonal of `<a_i^2>` from calibration activations, used as weights in the rounding objective; i-quants (IQ1_S to IQ4_XS) are designed around it.
- Quality table, LLaMA 3 8B, wikitext-2, CUDA, revision `f364eb6f` ([tools/perplexity/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)) **[pre-2025 model, still the reference table in the repo]**:

  | Type | imatrix | Size GiB | PPL | KLD | Same top token |
  |---|---|---|---|---|---|
  | f16 | none | 14.97 | 6.2332 | 0.00055 | n/a |
  | q8_0 | none | 7.96 | 6.2343 | 0.00136 | 97.67 % |
  | q6_K | none | 6.14 | 6.2534 | 0.00545 | 96.03 % |
  | q5_K_M | none | 5.33 | 6.2886 | 0.01076 | n/a |
  | q4_K_M | WT 10m | 4.58 | 6.3829 | 0.02815 | n/a |
  | q4_K_M | none | 4.58 | 6.4071 | 0.03127 | 91.90 % |
  | iq4_XS | WT 10m | 4.14 | 6.4597 | 0.03633 | n/a |
  | q4_0 | none | 4.34 | 6.7001 | 0.07194 | n/a |
  | iq3_M | WT 10m | 3.53 | 6.8983 | 0.10253 | n/a |
  | q2_K | WT 10m | 2.96 | 8.6478 | 0.33222 | n/a |
  | iq2_XXS | WT 10m | 2.24 | 14.0918 | 0.81202 | n/a |

  Two observations matter for a local engine: Q4_0 has more than twice the KLD of Q4_K_M at a similar size, and the same table shows LLaMA 3 8B degrading more than LLaMA 2 7B at equal format (Q4_K_M KLD 0.0313 vs 0.0127), so tables do not transfer across model families.
- Newer ggml types present in the vendored `ggml.h`: TQ1_0, TQ2_0 (ternary), MXFP4, NVFP4, Q1_0. MXFP4 is the native format of gpt-oss MoE weights, 4.25 bits per parameter, covering 90+ percent of parameters ([gpt-oss model card, arXiv 2508.10925](https://arxiv.org/html/2508.10925), 2025-08).
- [PR #12557](https://github.com/ggml-org/llama.cpp/pull/12557) (opened 2025-03-25, still a draft when read) changes only the rounding search, so files stay format-compatible. Its "master" columns are a second, more recent quality reference and include a `qwen2` model. Conditions: wikitext-2 test, 512-token chunks, "PURE" quantization (one type for all tensors), token embeddings and output at Q8_0, imatrix from bartowski. KLD on master, with imatrix: Llama-3.1-8B-Instruct Q4_0 0.047153, IQ4_XS 0.028266, Q5_0 0.012266; Qwen2.5-Coder-3B-Instruct Q4_0 0.047984, IQ4_XS 0.026373, Q5_0 0.010146. The PR lowers Q4_0 to about 0.035 on both models. Without imatrix, Qwen2.5-Coder-3B IQ4_XS is 0.042532, i.e. the imatrix accounts for a large share of the quality at 4 bits.

**Vector and codebook methods (research, mostly CUDA-first).**

- AQLM, additive quantization, "Pareto optimal ... below 3 bits per parameter" ([arXiv 2401.06118](https://arxiv.org/abs/2401.06118), 2024-01, ICML 2024) **[pre-2025]**.
- QuIP#, randomized Hadamard incoherence plus E8 lattice codebooks plus fine-tuning, at 4 bits or fewer ([arXiv 2402.04396](https://arxiv.org/abs/2402.04396), 2024-02) **[pre-2025]**.
- QTIP, trellis-coded quantization for high-dimensional codes ([arXiv 2406.11235](https://arxiv.org/abs/2406.11235), 2024-06, NeurIPS 2024) **[pre-2025]**.
- HQQ, calibration-free half-quadratic optimization of zero-point and scale, 1 to 8 bits ([repository](https://github.com/mobiusml/hqq), [blog](https://dropbox.github.io/hqq_blog/), 2023-11) **[pre-2025]**.
- None of these has a Metal kernel in llama.cpp or MLX as of the sources read; codebook lookup is reported to be 3 to 5x slower than scalar dequantization on Apple GPUs in an MLX experiment ([issue #3404](https://github.com/ml-explore/mlx/issues/3404), 2026-04, M5 Max).

**MLX formats and learned quantization.**

- `mx.quantize` modes (v0.32.5): affine (1 to 8 bits, groups 32/64/128, scale and bias per group), mxfp4 and mxfp8 (group 32, E8M0 scale), nvfp4 (group 16, E4M3 scale, optional global scale) ([docs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)).
- mlx-lm learned quantization ([LEARNED_QUANTS.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LEARNED_QUANTS.md)): DWQ (distils scales and biases against the unquantized teacher; "works best" at 2 to 4 bits), AWQ, GPTQ, and dynamic mixed precision by layer sensitivity (default 4/5 bits, 4.5 to 5.5 bpw). The document gives no quality numbers.
- [arXiv 2610.31479](https://arxiv.org/abs/2610.31479) (2026-10), LFM2.5-8B-A1B on M2 Pro and M3 Ultra: MLX native affine/DWQ is "the best combined trade-off"; QuaRot rotation "does not pay off on Apple Silicon without low-precision activation kernels".

**Quantization-aware training (QAT) releases.**

- Gemma 3 QAT ([Google Developers Blog, 2025-04-18](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/)): about 5,000 QAT steps with the BF16 model's probabilities as targets; "We reduce the perplexity drop by 54% (using llama.cpp perplexity evaluation) when quantizing down to Q4_0"; released as Q4_0 GGUF and MLX. Note that the relevant comparison is PTQ Q4_0 vs QAT Q4_0, not QAT Q4_0 vs Q4_K_M.
- Apple Foundation Models 2025 ([arXiv 2507.13575](https://arxiv.org/abs/2507.13575), 2025-07): the 3B on-device model uses "2-bit quantization-aware training" and KV-cache sharing.
- ParetoQ ([arXiv 2502.02631](https://arxiv.org/abs/2502.02631), 2025-02, NeurIPS 2025): unified QAT comparison across 1, 1.58, 2, 3, 4 bits; reports a sharp change in behaviour below 3 bits and that ternary, 2-bit and 3-bit QAT models are competitive with 4-bit at equal size.

### 3.2 Speculative / unverified

- Gemma 4 QAT checkpoints in GGUF (for example `gemma-4-26B-A4B-it-qat-GGUF`) are mentioned in a llama.cpp issue thread; the [Gemma 4 technical report](https://arxiv.org/abs/2607.02770) abstract (2026-07) does not mention QAT. Not verified.
- Community "dynamic" GGUF quants (per-layer mixed types) are widely recommended in forums; no primary KLD table was checked for this note.
- Statements that MLX 4-bit and GGUF Q4_K_M have "equal" quality: no matched KLD comparison across the two formats was found.

---

## 4. Speculative decoding

### 4.1 Methods (verified, primary papers)

| Method | Idea | Reported speedup (source conditions) |
|---|---|---|
| Draft model ([Leviathan et al., arXiv 2211.17192](https://arxiv.org/abs/2211.17192)) **[pre-2025]** | small model proposes, target verifies in one batch, lossless | depends on acceptance and cost ratio |
| Medusa ([arXiv 2401.10774](https://arxiv.org/abs/2401.10774), 2024-01) **[pre-2025]** | extra decoding heads on the target | 2.2x (frozen backbone), 2.3 to 3.6x (joint), NVIDIA GPUs |
| EAGLE-2 ([arXiv 2406.16858](https://arxiv.org/abs/2406.16858), 2024-06) **[pre-2025]** | feature-level drafter, dynamic draft tree | 3.05 to 4.26x, GPU |
| EAGLE-3 ([arXiv 2503.01840](https://arxiv.org/abs/2503.01840), 2025-03) | multi-layer feature fusion, "training-time test" | up to 6.5x, about 1.4x over EAGLE-2, GPU |
| Lookahead ([arXiv 2402.02057](https://arxiv.org/abs/2402.02057), 2024-02) **[pre-2025]** | Jacobi iteration plus n-gram pool, no draft model | up to 1.8x MT-bench, 4x code with multiple GPUs |
| Prompt lookup ([repository](https://github.com/apoorvumang/prompt-lookup-decoding), 2023-11) **[pre-2025]** | copy n-gram continuations from the prompt | "2.4x" average on summarization and context QA, non-Apple hardware |
| ReDrafter ([arXiv 2403.09919](https://arxiv.org/abs/2403.09919), Apple, v5 2024-12) **[pre-2025]** | RNN drafter on target hidden states, beam plus tree attention | MLX: M2 Ultra Vicuna 13B 1.94x (43.5 t/s, beam width 2 to 3), M1 Max 7B 1.32x; falls to 0.97x at beam width 4 |
| MTP heads (model-native) | extra prediction heads shipped in the checkpoint (Qwen3.6, Gemma 4, DeepSeek) | see llama.cpp below |

### 4.2 Implementations (verified)

- **llama.cpp** (vendored `common/common.h`, 2026-06): speculative types `draft-simple`, `draft-eagle3`, `draft-mtp`, and n-gram self-speculation (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`).
  - EAGLE-3: [PR #18039](https://github.com/ggml-org/llama.cpp/pull/18039), merged 2026-06-12. All benchmarks in the PR are CUDA: RTX A6000, Llama 3.1 8B Q4_K_M 121.5 to 274.4 t/s (2.26x, acceptance 92.5 percent) on a code prompt; Qwen3-32B Q4_K_M 1.16 to 1.30x; on DGX Spark gpt-oss-20B 0.89 to 1.06x and gpt-oss-120B 0.83 to 1.08x (MoE targets gain little or lose).
  - MTP: [PR #22673](https://github.com/ggml-org/llama.cpp/pull/22673), merged 2026-05-16, "Vulkan and Metal also tested" but no Metal numbers on the page. DGX Spark, Qwen3.6-27B Q8_0, 3 draft tokens: aggregate acceptance 0.72, total wall time 201.07 s to 83.8 s. An RTX 3090 report shows prefill halved (1315 to 665 t/s) with MTP on, a cost to watch for long prompts. A post-merge TODO is "Metal drafting improvements" (reuse K/V in FA vec for spec-decode).
  - Classic draft on Apple: [PR #2926](https://github.com/ggml-org/llama.cpp/pull/2926) (2023-09) **[pre-2025]**, M2 Ultra, Code Llama 34B F16 target with 7B Q4_1 draft, greedy, code prompt: about 10 t/s to about 20 to 25 t/s, acceptance 82.7 percent. [PR #10455](https://github.com/ggml-org/llama.cpp/pull/10455) (server, 2024-11) **[pre-2025]** has one M4 Max anecdote (Llama 3.3 70B with a 3B draft, 8.7 t/s) without a baseline.
- **mlx-lm**: `--draft-model` and `--num-draft-tokens` in `generate.py` (main branch, read 2026-12-17). [mlx-examples issue #1281](https://github.com/ml-explore/mlx-examples/issues/1281) (2025-02 to 2025-04), temp 0, code prompt:
  - M2 Ultra, Qwen2.5-Coder-32B 4-bit target, 0.5B 4-bit draft: 29.80 to 29.05 t/s (no gain).
  - M4 Max, Qwen2.5-72B 6-bit target, 0.5B 8-bit draft: 7.92 to 11.78 t/s (1.49x). M3 Ultra same pair: 11.35 to 13.82 t/s (1.22x).
  - M2 Max, 32B 6-bit targets, short outputs: slight losses.
  - Maintainer explanation: the target's time per step grows with the number of verified tokens much more on M2 Ultra than on M3 Max; better small-batch quantized matmul is the proposed fix. MLX v0.32.5 (2026-11) adds `qmv_mma` for 3 to 16 rows and `sdpa_split` kernels for exactly this regime.
- **Controlled Apple study**: [arXiv 2610.31479](https://arxiv.org/abs/2610.31479) (2026-10), MLX, Qwen3-4B 4-bit and BF16 targets, M2 Pro and M3 Ultra, 100 conversational prompts averaging 1,776 input tokens and about 54 to 62 output tokens, greedy, batch one. **No method improved end-to-end throughput.** With the 4-bit target, decode throughput changes were: classic draft -43.8 percent (M2 Pro) / -24.0 percent (M3 Ultra), n-gram -25.2 / -8.9, EAGLE-3 -27.3 / -16.8, DFlash -69.8 / -61.7, DDTree -63.7 / -60.8. Example: classic draft accepted 2.41 to 2.51 tokens per round yet decode fell from 56.65 to 31.86 t/s on M2 Pro. The paper frames the condition as round cost (draft + verify + commit) versus τ·t_AR.

### 4.3 Synthesis and speculative claims

- Verified pattern: on Apple Silicon, speculative decoding pays when the target step is expensive (large or high-precision target, low baseline t/s) and the verify step at batch 4 to 16 costs close to a batch-1 step. It does not pay for small 4-bit targets with short outputs (2610.31479) and is fragile on chips whose small-batch matmul scales poorly (M2 Ultra in #1281). Most published multi-x speedups (EAGLE family, MTP, Medusa) are on NVIDIA GPUs and do not transfer as numbers.
- Unverified: EAGLE-3 and MTP speedups on Metal in llama.cpp. No Metal numbers were found in the primary PRs.
- Unverified: later upstream llama.cpp is reported to add `draft-dflash` and `draft-dspark` types ([PR #22105](https://github.com/ggml-org/llama.cpp/pull/22105) for DFlash); not checked in code. Note that DFlash was the worst performer on Apple in 2610.31479.
- Unverified: social media reports of 2 to 3x on Macs with MTP models.

---

## 5. KV cache

### 5.1 Verified

**Quantized KV.**

- llama.cpp, CUDA demo [PR #7412](https://github.com/ggml-org/llama.cpp/pull/7412) (2024-05, closed as obsolete; superseded by in-kernel support) **[pre-2025]**, model not named (its F16 perplexity 6.2322 matches the LLaMA 3 8B scoreboard), F16 weights unless noted:

  | K / V | KV bits per value | PPL | KLD |
  |---|---|---|---|
  | f16 / f16 | 16 | 6.2322 | 0.00019 |
  | q8_0 / q8_0 | 8.5 | 6.2344 | 0.00098 |
  | f16 / q4_0 | 10.25 | 6.2518 | 0.00499 |
  | q8_0 / q4_0 | 6.5 | 6.2541 | 0.00508 |
  | q4_0 / f16 | 10.25 | 6.4207 | 0.03292 |
  | q4_0 / q4_0 | 4.5 | 6.4384 | 0.03651 |

  The K cache is the sensitive half: q4_0 K costs about as much as Q4_K_M weights (KLD 0.031), q4_0 V costs a sixth of that. The author: "no significant quality loss from using q8_0 instead of FP16 for the KV cache."
- In the vendored llama.cpp a quantized V cache requires flash attention (`llama-context.cpp`: "quantized V cache was requested, but this requires Flash Attention"); Metal FA reads Q8_0/Q4_0/Q4_1/Q5_0/Q5_1 KV directly but requires K and V of the same type.
- KIVI ([arXiv 2402.02750](https://arxiv.org/abs/2402.02750), 2024-02) **[pre-2025]**: keys quantized per channel, values per token, 2-bit, 2.6x less peak memory including weights, batch-serving throughput 2.35 to 3.47x. This per-channel-K insight explains the K sensitivity above, since ggml blocks are per token along the head dimension.
- TurboQuant ([arXiv 2504.19874](https://arxiv.org/abs/2504.19874), 2025-04): random rotation plus scalar/vector quantization with a 1-bit QJL residual; "absolute quality neutrality with 3.5 bits per channel" for KV.
- MLX: `QuantizedKVCache` via `--kv-bits`, `--kv-group-size`, `--quantized-kv-start` (default 5000 tokens) in mlx-lm `generate.py`; the fused SDPA does not read quantized K/V ([issue #3404](https://github.com/ml-explore/mlx/issues/3404), closed 2026-04-14 without a kernel). The issue measures, on M5 Max, that "dequantize the whole cache then native SDPA" is 2.9 to 17.9x faster than a Python-level fused TurboQuant kernel, at the cost of a full fp16 copy (31 GB spike at 128k on a 31B model).

**Paging and prefix reuse.**

- PagedAttention / vLLM ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180), 2023-09) **[pre-2025]**: near-zero KV fragmentation, 2 to 4x serving throughput. RadixAttention / SGLang ([arXiv 2312.07104](https://arxiv.org/abs/2312.07104), 2023-12) **[pre-2025]**: prefix tree of KV blocks, up to 6.4x throughput. Both target multi-request serving; at batch one the benefit reduces to prefix reuse.
- llama.cpp server: `--cache-reuse N` (reuse chunks via KV shifting), and a host-RAM prompt cache `--cache-ram` (default 8192 MiB in the vendored `common.h`) from [PR #16391](https://github.com/ggml-org/llama.cpp/pull/16391) (2025-10-09), which hot-swaps saved prompt states into the context when that reduces reprocessing. No TTFT numbers in the PR.
- mlx-lm: `mlx_lm.cache_prompt` and `--prompt-cache-file` ([README](https://github.com/ml-explore/mlx-lm)); `PromptTrie` and `LRUPromptCache` classes in `models/cache.py`.
- [arXiv 2610.31479](https://arxiv.org/abs/2610.31479): in an MLX-LM multi-turn conversation, persistent prefix reuse cut wall time by 57 percent at turn 9.

**Sliding window, attention sinks, context shifting.**

- StreamingLLM ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453), 2023-09, ICLR 2024) **[pre-2025]**: plain window attention "breaks down" once the initial tokens are evicted, because they act as attention sinks; keeping their KV restores stable perplexity up to 4 million tokens; 22.2x faster than window-with-recomputation.
- mlx-lm: `--max-kv-size n` creates `RotatingKVCache(max_size=n, keep=4)` (`models/cache.py`, line 37), i.e. a rotating window that always keeps 4 sink tokens.
- llama.cpp (vendored): `--context-shift` is **off by default** (`ctx_shift = false`), with `--keep N` to preserve the start of the prompt; shifting re-ropes the remaining K. SWA models use a dedicated cache (`llama-kv-cache-iswa`, `--swa-full`).
- gpt-oss builds the sink into the model: alternating 128-token banded and dense attention layers, and "each attention head has a learned bias in the denominator of the softmax" ([arXiv 2508.10925](https://arxiv.org/html/2508.10925)). The vendored Metal FA kernels take a `sinks` input for this.

**KV pruning on Apple Silicon.** [arXiv 2610.31479](https://arxiv.org/abs/2610.31479): post-prefill pruning (SnapKV, ExpectedAttention, StreamingLLM, others) on Qwen3-4B BF16 at 4,096-token context and 256 output tokens gives 1.36x to 1.75x end-to-end on M2 Pro, M3 Ultra, M4 Pro, but 0.98x to 1.02x on an RTX 4090; at 512-token context pruning increased peak memory by up to 155.5 percent. Quality effects were measured separately and are task dependent.

### 5.2 Speculative / unverified

- Third-party guides report large decode slowdowns with quantized KV on some backends (for example q4_0 KV at 4k depth dropping tg from 111 to 52 t/s, [axiomi.si](https://axiomi.si/guides/kv-cache-quantization)); hardware and backend unclear. On Metal this needs measurement: the vec kernel dequantizes in registers, so the expected cost is small, but no primary Metal number was found.

---

## 6. MoE models on unified memory

### 6.1 Verified

- Why MoE suits Macs: decode cost scales with active parameters, memory with total parameters, and unified memory is large relative to bandwidth. gpt-oss-120b has 117B total / 5.1B active parameters and gpt-oss-20b 21B / 3.6B, checkpoints 60.8 GiB and 12.8 GiB ([OpenAI, 2025-08-05](https://openai.com/index/introducing-gpt-oss/); [model card](https://arxiv.org/html/2508.10925)). Apple's M5 table includes Qwen3-30B-A3B 4-bit at 17.31 GB and gpt-oss-20b at 12.08 GB.
- Throughput evidence (M5 Pro, BaseRT paper, section 2): Qwen3-30B-A3B 4-bit decodes at 96.7 (llama.cpp) / 97.7 (mlx-lm) t/s, while the dense Qwen3.6-27B 4-bit decodes at 15.4 / 18.4 t/s on the same machine, a factor of about 5 to 6 at similar quality class. llama.cpp's Qwen3.6-35B-A3B decode (63.1 t/s) lagged MLX (101.9) at build b9960.
- Kernels: ggml has `mul_mat_id` (gathered expert matmul) with a tensor-API path on M5 (PR #16634); MLX has `gather_qmm` and NAX MoE kernels (release notes 0.32.2 to 0.32.5). [arXiv 2610.31479](https://arxiv.org/abs/2610.31479) measured +3 to 12 percent from an MoE gather kernel port.
- Memory ceiling: macOS limits the GPU working set below physical RAM; mlx-lm documents raising it with `sudo sysctl iogpu.wired_limit_mb=N` and wiring model memory on macOS 15+ ([mlx-lm README](https://github.com/ml-explore/mlx-lm)). CPU "offload" of experts (llama.cpp `--n-cpu-moe`, `-ot`) does not save memory on a Mac because CPU and GPU share the same pool; only storage-backed streaming extends capacity.
- Storage-backed inference:
  - "LLM in a flash" ([arXiv 2312.11514](https://arxiv.org/abs/2312.11514), Apple, 2023-12) **[pre-2025]**: models up to 2x DRAM, 4 to 5x (CPU) and 20 to 25x (GPU) faster than naive loading, using windowing and row-column bundling.
  - Eliseev and Mazur ([arXiv 2312.17238](https://arxiv.org/abs/2312.17238), 2023-12) **[pre-2025]**: expert LRU caching and speculative expert loading for Mixtral-8x7B on consumer hardware.
  - [Flash-MoE](https://github.com/danveloper/flash-moe) (single-author repository with code, 2026): Qwen3.5-397B-A17B with 4-bit experts (209 GB on disk) on an M3 Max 48 GB with a 17.5 GB/s internal SSD, 4.36 t/s; 2-bit experts 5.74 t/s, but 2-bit "breaks JSON/tool calling". Findings: relying on the OS page cache (about 71 percent hit rate) beat custom caches; prefetching gave net 0 because SSD DMA slowed the GPU by 73 percent (shared memory controller); mmap of expert files was 5x slower than parallel `pread`; speculative decoding was break-even.
  - [mlx-lm issue #1438](https://github.com/ml-explore/mlx-lm/issues/1438) (opened 2026-06-27, open): community measurements of 0.3 to 0.6 ms per cold expert read, and Qwen3.6-35B-A3B 4-bit decode dropping from 57.1 t/s (all resident) to 10.8 t/s with 30 percent of experts resident. No maintainer commitment in the visible thread.

### 6.2 Speculative / unverified

- "DeepSeek V3 0324 in 4-bit runs at > 20 toks/sec on a 512GB M3 Ultra with mlx-lm" ([X post by the MLX maintainer, 2025-03-24](https://x.com/awnihannun/status/1904177084609827054)): no prefill, context or memory figures.
- Apple's 2026 MLX distributed post (four M5 Ultra Mac Studios over Thunderbolt 5 RDMA, an 816B MoE at 36.73 t/s; M5 Ultra 4.6x TTFT and 1.6x decode vs M3 Ultra) was found only through secondary coverage ([mixed-news.com](https://mixed-news.com/en/apple-mlx-muse-spark-open-four-mac-studios-36-tokens/)); the Apple page itself was not read.
- Multiple 2026 streaming projects (Slotstream, Edge0, ExpertFlow) claim 35B to 685B MoE models on 3 to 48 GB; numbers are self-reported.

---

## 7. Tokenizers

### 7.1 Verified

- Families: byte-level BPE with a regex pre-tokenizer (GPT-2, Llama 3 "llama-bpe", Qwen2, tiktoken encodings such as `o200k_base`; gpt-oss uses `o200k_harmony`, a superset of the GPT-4o tokenizer, [OpenAI 2025-08](https://openai.com/index/introducing-gpt-oss/)) and SentencePiece (unigram or BPE over U+2581 with byte fallback, Llama 2, Mistral v0.1/0.2). "tiktoken-style" differs from Hugging Face BPE mainly in implementation (rank-based merges over a byte vocabulary with a fixed regex), not in the algorithm's output.
- Correctness is mostly a pre-tokenizer problem. llama.cpp [PR #6920](https://github.com/ggml-org/llama.cpp/pull/6920) (2024-04-29) **[pre-2025]** found that running all BPE models through the GPT-2 pre-tokenizer caused "poor generation quality", that C++ `std::regex` cannot express the required regexes, and introduced the `tokenizer.ggml.pre` GGUF key with hand-written splitters and native `\p{L}`, `\p{N}`, `\p{P}` handling. Errors of this kind still appear: [issue #30894](https://github.com/ggml-org/llama.cpp/issues/30894) (Nemotron GGUFs mapped to the wrong pre-tokenizer, fixed 2026-10-22) and [issue #32953](https://github.com/ggml-org/llama.cpp/issues/32953) (falcon-h1 whitespace before punctuation, 2026-11).
- Speed: tiktoken claims 3 to 6x over Hugging Face `GPT2TokenizerFast` on 1 GB of text ([README](https://github.com/openai/tiktoken)) **[benchmark versions from 2022-23, pre-2025]**. GitHub's `bpe` crate ([GitHub blog, 2024-12-12](https://github.blog/ai-and-ml/llms/so-many-tokens-so-little-time-introducing-a-faster-more-flexible-byte-pair-tokenizer/)) **[pre-2025]** is linear time and incremental (append/prepend with O(1) token counts), and on an Apple M1 single thread is "almost 4x" faster than tiktoken and "about 10x" faster than Hugging Face on o200k_base with pre-tokenization. Naive BPE is quadratic in word length; heap-based is O(n log n).
- **[local] Embershard tokenizer on non-ASCII text.** `es_tok.c` classifies every non-ASCII, non-whitespace code point as a letter (`is_let`) and only ASCII 0-9 as digits (`is_dig`). Running Embershard's own `build/tok_test` (built 2026-12-17) with an 8-line corpus of non-ASCII text against llama.cpp's tokenizer:
  - `qwen2.5-0.5b-instruct-q4_k_m.gguf`: 6/8 lines identical. Mismatches: full-width digits `２０２６` (llama.cpp splits per digit as Qwen's `\p{N}` rule requires; Embershard merges `２０`), and the superscript `³` after a space.
  - `Llama-3.2-3B-Instruct-Q4_K_M.gguf`: 6/8 lines identical. Mismatches: Arabic-Indic digits `٣٤٥` after a space, and `。` followed by a newline (llama.cpp emits one `。\n` token; Embershard emits `。` and `\n`).
  - The built-in 12-case parity set passes on both, but contains no CJK, non-ASCII digits or non-ASCII punctuation.

### 7.2 Speculative / unverified

- Claims that tokenizer speed matters for chat latency: for typical chat turns tokenization is a negligible fraction of TTFT; it matters for very long pasted documents and pathological inputs (long runs without pre-token boundaries), where quadratic merge loops can dominate. No primary end-to-end measurement was found.

---

## 8. Gaps relevant to Embershard

All items are **hypotheses to be tested**, derived from comparing Embershard's code (`src/es_gx.c`, `src/es_tok.c`, read 2026-12-17) with the sources above. Impact and cost are estimates (H/M/L). Order: impact over cost (H=3, M=2, L=1), ties broken by impact.

| # | Gap (topic) | Evidence in Embershard | Expected impact | Cost | How to measure |
|---|---|---|---|---|---|
| 1 | Decode attention uses the manual path: a full `ggml_cont` copy of the permuted V cache every token, plus a full-cache cast to F16 when KV is Q8_0/Q4_0 (topics 1, 5) | `es_gx.c` decode branch; comment says the manual path is faster for decode, but the vendored ggml has a split-KV vec FA kernel for fewer than 20 queries that reads quantized KV in-kernel | **H** at long context. Estimate: Qwen2.5-0.5B F16 KV is 12 KiB per token, 402 MB at 32k, comparable to the weights; the copy adds two extra passes over V | **L** (use `ggml_flash_attn_ext` for all `n_tok`, keep parity gate) | tg at context depth 0, 4k, 16k, 32k for F16/Q8_0/Q4_0, vs `llama-bench -fa 1 -d`; logit cosine vs llama.cpp |
| 2 | Prefill is not chunked, and with a quantized KV cache flash attention is disabled ("flash needs F16 KV", no longer true) so prefill materialises the full `[n_kv, n_tok, n_head]` F32 score matrix (topics 1, 5) | `es_gx_ingest` evaluates a whole message in one graph; `use_flash=false` when `kv_type != F16` | **H** (robustness and memory). Estimate: an 8k-token paste on Qwen2.5-7B with Q8_0 KV needs about 8192² × 28 × 4 B ≈ 7.5 GB of scores | **L** (ubatch loop of 512 to 2048; enable FA for Q8_0/Q4_0) | Peak Metal allocation and TTFT vs prompt length (1k to 32k) per KV type |
| 3 | Host sampler sorts the full vocabulary every token (`qsort` over 151,936 entries even with `top_k = 40`) (topic 2, overhead) | `gx_sample`; app default temp 0.7, top_k 40 | **H** for small models. [local] M4, `-O2`, synthetic logits: 16.3 ms per call at 151,936 entries vs 0.11 ms for an argmax scan. A 0.6B to 1B Q4 model decodes in about 2.5 to 4 ms per token on recent Macs (section 2 table), so this could dominate | **L** (partial selection or heap for top-k, then sort K; or `ggml_top_k` on GPU) | Per-token wall time split (GPU wait vs host) at temp 0 vs 0.7; tg with `gen_gx` before/after |
| 4 | Sliding window evicts the oldest quarter including BOS and the system prompt; no attention sinks, no `n_keep` (topic 5) | `es_gx_eval` shift, `es_gx_kv_shift` | **M** (quality after the first overflow in long chats; StreamingLLM shows perplexity blow-up without sinks) | **L** (keep first k slots fixed, shift only the rest; RoPE positions are already absolute) | Perplexity on a long text past `n_ctx` with keep = 0, 4, system-prompt length; instruction-following probe after a shift |
| 5 | Vendored ggml is from 2026-06-15; upstream has since added chunked command-buffer commits (+11 to 17 percent tg on small models on Ultra chips) and M5 tensor-API work (topics 1, 2) | `vendor/llama.cpp` at `20c5266f` | **M** (larger on small models and on M5 prefill) | **L** (bump, rebuild, rerun `test_gx` and `tok_test`) | Same `gen_gx`/bench script before and after, three models (0.5B, 3B, 7B) |
| 6 | Tokenizer approximates Unicode classes (all non-ASCII non-space as letters, ASCII-only digits) (topic 7) | [local] 2/8 non-ASCII lines differ from llama.cpp on both Qwen2.5 and Llama 3.2 vocabularies | **M** for CJK, Arabic, technical text; **L** for English and Italian | **L** (Unicode category tables as in llama.cpp `unicode-data.cpp`) | `tok_test` on a multilingual corpus (for example a FLORES-200 sample plus code and math), report mismatched lines |
| 7 | Model catalogue and defaults do not encode quantization quality: Q4_0 has about 2.3x the KLD of Q4_K_M at similar size; QAT Q4_0 releases exist for some families; Q8_0 KV is near-lossless while Q4_0 K is not (topics 3, 5) | Browser shows official GGUFs; Settings offers F16/Q8_0/Q4_0 KV | **M** (quality per byte) | **L** (prefer Q4_K_M/IQ4_XS-imatrix or QAT files; label Q4_0 KV as lossy) | KLD vs a BF16/Q8_0 reference with `llama-perplexity --kl-divergence` on the same text, per offered file |
| 8 | No MoE architectures (qwen2moe/qwen3moe, gpt-oss) (topic 6) | README limits | **H** on 32 GB+ Macs (MoE 30B-A3B decodes about 5x faster than a dense 27B on the same M5 Pro) | **M** (router, top-k, `ggml_mul_mat_id`; gpt-oss also needs sinks, banded attention, MXFP4 and an o200k tokenizer) | tg/pp and KLD vs llama.cpp on Qwen3-30B-A3B; memory footprint |
| 9 | Weights are copied (fread into staging, then `tensor_set`) instead of mmapped no-copy buffers (topic 6) | `es_gx_load` | **M** (load time, transient double residency; prerequisite for any SSD streaming) | **M** (page-aligned mapping, `ggml_backend_dev_buffer_from_host_ptr`) | Cold and warm load time; `footprint`/`vmmap` peak during load |
| 10 | One resident KV per model; switching chats or Arena panes re-prefills (topic 5) | `es_gx_reset` per conversation | **M** (TTFT when returning to long chats; 57 percent wall-time cut at turn 9 in an MLX study) | **M** (save/restore KV slices per chat to RAM or disk, prefix match on resume) | TTFT when resuming a 4k to 16k-token chat, with and without restore |
| 11 | No speculative decoding (topic 4) | none | **M** for 14B+ targets (Apple evidence 1.2x to 2x), likely **negative** for small 4-bit targets | **M** (batched verify uses ggml's batch 2 to 8 kernels; rollback is `n_past` reset on the linear cache; lossless sampling rule) | tg and acceptance on a fixed prompt set, temp 0 and 0.7, target sizes 3B/7B/14B/32B with Qwen2.5-0.5B draft; also prompt-lookup on editing tasks |
| 12 | Graph rebuilt and re-allocated every token; Metal graph-reorder pass never runs because `ggml_backend_graph_compute` is called directly (topic 1) | `es_gx_eval` | **L** (llama.cpp graph reuse gave 2 to 4 percent on M2 Ultra) | **L** (cache decode graph per `n_kv` bucket or use `ggml_backend_sched`) | CPU time per token outside GPU wait; Metal System Trace gaps between command buffers |
| 13 | No custom Metal kernels (fused decode, M5 tensor kernels) (topic 1) | by design | **M** (BaseRT claims 1.02 to 1.75x decode over llama.cpp, unverified) | **H** | Only after items 1 to 5; compare against llama.cpp and mlx-lm on the same machine |
| 14 | No SSD expert streaming (topic 6) | README "future work" | **L** for typical users (decode drops to about 2 to 11 t/s in public measurements) | **H** | t/s vs resident fraction on a 35B-A3B model, page-cache hit rate |

Notes on the ordering. Items 1 to 3 are cheap and each could change user-visible latency or reliability on the default configuration (F16 KV at 8k context for item 1, temp 0.7 for item 3; item 2 only when Q8_0/Q4_0 KV is selected or a long paste arrives). Items 8 and 11 are the largest feature gaps but each needs a new code path and its own parity gate. Item 11 should not be started before items 1 and 3, because a slow host sampler or attention copy inflates the per-round cost that decides whether speculation pays.

---

## References

Papers (arXiv; first submission date)

- Leviathan, Kalman, Matias. Fast Inference from Transformers via Speculative Decoding. 2022-11. https://arxiv.org/abs/2211.17192
- Xiao et al. Efficient Streaming Language Models with Attention Sinks (StreamingLLM). 2023-09. https://arxiv.org/abs/2309.17453
- Kwon et al. Efficient Memory Management for LLM Serving with PagedAttention. 2023-09. https://arxiv.org/abs/2309.06180
- Zheng et al. SGLang: Efficient Execution of Structured Language Model Programs. 2023-12. https://arxiv.org/abs/2312.07104
- Alizadeh et al. LLM in a flash. 2023-12. https://arxiv.org/abs/2312.11514
- Eliseev, Mazur. Fast Inference of Mixture-of-Experts Language Models with Offloading. 2023-12. https://arxiv.org/abs/2312.17238
- Egiazarian et al. AQLM: Extreme Compression of LLMs via Additive Quantization. 2024-01. https://arxiv.org/abs/2401.06118
- Cai et al. Medusa. 2024-01. https://arxiv.org/abs/2401.10774
- Fu et al. Lookahead Decoding. 2024-02. https://arxiv.org/abs/2402.02057
- Liu et al. KIVI. 2024-02. https://arxiv.org/abs/2402.02750
- Tseng et al. QuIP#. 2024-02. https://arxiv.org/abs/2402.04396
- Cheng et al. Recurrent Drafter (ReDrafter). 2024-03. https://arxiv.org/abs/2403.09919
- Tseng et al. QTIP. 2024-06. https://arxiv.org/abs/2406.11235
- Li et al. EAGLE-2. 2024-06. https://arxiv.org/abs/2406.16858
- Liu et al. ParetoQ. 2025-02. https://arxiv.org/abs/2502.02631
- Li et al. EAGLE-3. 2025-03. https://arxiv.org/abs/2503.01840
- Zandieh et al. TurboQuant. 2025-04. https://arxiv.org/abs/2504.19874
- Apple. Apple Intelligence Foundation Language Models: Tech Report 2025. 2025-07. https://arxiv.org/abs/2507.13575
- OpenAI. gpt-oss-120b and gpt-oss-20b model card. 2025-08. https://arxiv.org/html/2508.10925
- Rajesh et al. Production-Grade Local LLM Inference on Apple Silicon. 2025-10. https://arxiv.org/abs/2511.05502
- vllm-mlx (not read in full). 2026. https://arxiv.org/abs/2601.19139
- Gemma Team. Gemma 4 Technical Report. 2026-07. https://arxiv.org/abs/2607.02770
- Waschkowski, Rathnayaka, Wesemann. BaseRT: Advancing Best-in-Class LLM Inference with Apple M5 Neural Accelerators. 2026-07. https://arxiv.org/abs/2607.19438
- Yemets et al. Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon. 2026-10. https://arxiv.org/abs/2610.31479

llama.cpp / ggml (GitHub, merge or opening date)

- Discussion #4167, Performance of llama.cpp on Apple Silicon M-series (2023-11, updated 2026). https://github.com/ggml-org/llama.cpp/discussions/4167
- PR #1684, k-quants (2023-06-05). https://github.com/ggml-org/llama.cpp/pull/1684
- PR #2926, speculative decoding PoC (2023-09-03). https://github.com/ggml-org/llama.cpp/pull/2926
- PR #4861, importance matrix (2024-01-12). https://github.com/ggml-org/llama.cpp/pull/4861
- PR #6920, BPE pre-processing and `tokenizer.ggml.pre` (2024-04-29). https://github.com/ggml-org/llama.cpp/pull/6920
- PR #7412, CUDA quantized KV cache demo (2024-05, closed). https://github.com/ggml-org/llama.cpp/pull/7412
- PR #9735, Metal FA kernel for quantized KV (2024-10). https://github.com/ggml-org/llama.cpp/pull/9735
- PR #10455, server speculative decoding (2024-11-25). https://github.com/ggml-org/llama.cpp/pull/10455
- PR #12557, weighted rounding algorithms (opened 2025-03-25, draft). https://github.com/ggml-org/llama.cpp/pull/12557
- PR #22105, DFlash (2026, not read in full). https://github.com/ggml-org/llama.cpp/pull/22105
- PR #14482, graph reuse (2025-07-17). https://github.com/ggml-org/llama.cpp/pull/14482
- PR #16391, host-memory prompt cache (2025-10-09). https://github.com/ggml-org/llama.cpp/pull/16391
- PR #16634, Metal4 tensor API (2025-11-06). https://github.com/ggml-org/llama.cpp/pull/16634
- PR #18039, EAGLE3 (2026-06-12). https://github.com/ggml-org/llama.cpp/pull/18039
- PR #22673, MTP (2026-05-16). https://github.com/ggml-org/llama.cpp/pull/22673
- PR #29570, tensor-API flash attention (status not verified). https://github.com/ggml-org/llama.cpp/pull/29570
- Issue #30287, M5 Max prefill tuning (2026). https://github.com/ggml-org/llama.cpp/issues/30287
- Issue #30894, Nemotron pre-tokenizer (2026-10). https://github.com/ggml-org/llama.cpp/issues/30894
- PR #32947, Metal chunked graph commit (2026-11-25). https://github.com/ggml-org/llama.cpp/pull/32947
- Issue #32953, falcon-h1 pre-tokenizer (2026-11). https://github.com/ggml-org/llama.cpp/issues/32953
- Perplexity README with LLaMA 3 8B scoreboard. https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md

MLX (GitHub and docs)

- MLX Metal kernels directory. https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal/kernels
- MLX releases (v0.32.1 to v0.32.5, 2026-08 to 2026-11). https://github.com/ml-explore/mlx/releases
- `mlx.core.quantize` (docs v0.32.5). https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html
- Lazy evaluation. https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html
- Compilation. https://ml-explore.github.io/mlx/build/html/usage/compile.html
- Issue #3404, quantized KV in SDPA (2026-04). https://github.com/ml-explore/mlx/issues/3404
- mlx-lm README. https://github.com/ml-explore/mlx-lm
- mlx-lm LEARNED_QUANTS.md. https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LEARNED_QUANTS.md
- mlx-lm `generate.py` and `models/cache.py` (main, read 2026-12-17). https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py , https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py
- mlx-lm issue #1438, MoE expert streaming (2026-06). https://github.com/ml-explore/mlx-lm/issues/1438
- mlx-examples issue #1281, speculative decoding on M2 Ultra (2025-02). https://github.com/ml-explore/mlx-examples/issues/1281

Vendor and other primary sources

- Apple ML Research. Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU (2025-11-19). https://machinelearning.apple.com/research/exploring-llms-mlx-m5
- Apple Newsroom. M5 announcement (2025-10-15). https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/
- Apple Newsroom. M3 family announcement (2023-10-30). https://www.apple.com/newsroom/2023/10/apple-unveils-m3-m3-pro-and-m3-max-the-most-advanced-chips-for-a-personal-computer/
- Google Developers Blog. Gemma 3 QAT (2025-04-18). https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/
- OpenAI. Introducing gpt-oss (2025-08-05). https://openai.com/index/introducing-gpt-oss/
- OpenAI tiktoken README. https://github.com/openai/tiktoken
- GitHub Blog. A faster, more flexible byte-pair tokenizer (2024-12-12). https://github.blog/ai-and-ml/llms/so-many-tokens-so-little-time-introducing-a-faster-more-flexible-byte-pair-tokenizer/
- HQQ repository and blog (2023-11). https://github.com/mobiusml/hqq , https://dropbox.github.io/hqq_blog/
- Prompt lookup decoding (2023-11). https://github.com/apoorvumang/prompt-lookup-decoding
- Flash-MoE (2026). https://github.com/danveloper/flash-moe
- Qwen2.5 configs used for KV-size estimates. https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json , https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json

Secondary or unverified (cited only in "Speculative / unverified" subsections)

- https://x.com/awnihannun/status/1904177084609827054
- https://mixed-news.com/en/apple-mlx-muse-spark-open-four-mac-studios-36-tokens/
- https://www.compute-market.com/blog/mlx-vs-llama-cpp-apple-silicon-2026
- https://stridenote.net/mlx-llamacpp-metalrt-apple-silicon/
- https://axiomi.si/guides/kv-cache-quantization
