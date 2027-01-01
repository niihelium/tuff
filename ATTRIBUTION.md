# Attribution and Licensing

Tuff incorporates code, architecture specs, and mathematical formulations inspired by or ported from open-source projects:

## 1. llama.cpp
- **License:** MIT License — Copyright (c) 2023-2024 The ggml authors
- **Upstream Repository:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Reference commit:** `84e908c`
- **Ported Components:**
  - GGML quantization layout definitions (`block_q8_0`, `block_q4_K`, `block_q6_K`) from `ggml/src/ggml-common.h`.
  - Single-token autoregressive Gated Delta-Net forward pass math (`build_delta_net_autoregressive`) from `src/models/delta-net-base.cpp` and `src/models/qwen35moe.cpp`.
  - Quantized mat-vec CUDA kernel math (`mmvq.cu`, `vecdotq.cuh`) from `ggml/src/ggml-cuda/`.
  - **MMVQ routed-expert decode path** (`src/gpu/*.cu`, parity.md P3), ported from llama.cpp
    @ `84e908c`:
    - `vec_dot_q4_K_q8_1` + `vec_dot_q4_K_q8_1_impl_vmmq` (`ggml/src/ggml-cuda/vecdotq.cuh:910, 508`)
      and `vec_dot_q6_K_q8_1` + `vec_dot_q6_K_q8_1_impl_mmvq` (`vecdotq.cuh:1002, 627`),
      including `VDR_Q4_K_Q8_1_MMVQ`/`VDR_Q6_K_Q8_1_MMVQ` and the `get_int_b2`/`get_int_b4`
      unaligned block readers → `vec_dot_q4_K_q8_1_c` / `vec_dot_q6_K_q8_1_c`.
    - Launch shape and reduction of `mul_mat_vec_q` (`ggml/src/ggml-cuda/mmvq.cu:480-700`),
      with `calc_nwarps`/`calc_rows_per_block` (`mmvq.cu:354, 460`) — Ampere/GENERIC at
      `ncols_dst=1`: nwarps=4, rows_per_cuda_block=1, plus the `small_k` variant used for the
      down projection → `mmvq_q4_K_expert_kernel` / `mmvq_q6_K_expert_kernel` and the
      `*_warprow_kernel` small-K forms.
    - The `ids` expert indirection `channel_x = ids[channel_dst]` (`mmvq.cu:516`), mapped onto
      Tuff's existing LFRU slot table `d_slots[e]`.
    - Activation quantization to Q8_1: `quantize_q8_1` (`ggml/src/ggml-cuda/quantize.cu:53`)
      and the `block_q8_1` layout (`ggml/src/ggml-common.h:258`) → `quantize_q8_1_kernel`,
      `block_q8_1_c`.
    - GLU fusion epilogue: `ggml_cuda_mm_fusion_args_device` (`ggml/src/ggml-cuda/common.cuh:1528`)
      and the fused `tmp`/`tmp_gate` + SwiGLU epilogue (`mmvq.cu:588, 617, 657`) →
      `mmvq_q4_K_gateup_swiglu_kernel`.
  - **AVX2 int8 CPU expert kernels (P2)** — into `src/cpu_ops.c` / `include/cpu_ops.h`:

    | ported symbol | upstream file:line | tuff symbol |
    |---|---|---|
    | `block_q8_K` layout | `ggml/src/ggml-common.h:371` | `block_q8_K` (`include/cpu_ops.h`) |
    | `quantize_row_q8_K_ref` | `ggml/src/ggml-quants.c:2768` | `quantize_row_q8_K` |
    | `nearest_int` | `ggml/src/ggml-impl.h` | `cpu_nearest_int` |
    | `hsum_float_8` | `ggml/src/ggml-cpu/arch/x86/quants.c:43` | `cpu_hsum_float_8` |
    | `get_scale_shuffle_k4` | `ggml/src/ggml-cpu/arch/x86/quants.c:527` | `cpu_get_scale_shuffle_k4` |
    | `get_scale_shuffle` | `ggml/src/ggml-cpu/arch/x86/quants.c:540` | `cpu_get_scale_shuffle` |
    | `MM256_SET_M128I` | `ggml/src/ggml-cpu/arch/x86/quants.c:26` | `MM256_SET_M128I` |
    | `ggml_vec_dot_q4_K_q8_K` (AVX2 branch) | `ggml/src/ggml-cpu/arch/x86/quants.c:2038` | `cpu_vec_dot_q4_K_q8_K` |
    | `ggml_vec_dot_q6_K_q8_K` (AVX2 branch) | `ggml/src/ggml-cpu/arch/x86/quants.c:2426` | `cpu_vec_dot_q6_K_q8_K` |

    Adapted only in mechanical ways: tuff's `uint16_t` fp16 fields and `fp16_to_fp32()`
    helper replace `ggml_half` / `GGML_CPU_FP16_TO_FP32`, the `bs`/`bx`/`by`/`nrc` strided
    signature is dropped (tuff only ever calls `nrc == 1`), and the dot products are
    wrapped in OpenMP row loops (`mat_vec_q4_K_q8K`, `mat_vec_q6_K_q8K`). The arithmetic,
    shuffle tables and accumulation order are unchanged from upstream.
  - **Fused device top-k MoE routing (H1)** (`src/gpu/*.cu`):
    - Ported from `ggml/src/ggml-cuda/topk-moe.cu`: `topk_moe_cuda` with warp-level `softmax_warp_inplace_f` and iterative argmax top-8 selection and weight normalization (`topk_moe_resident_kernel`).
  - **MMVQ output head (H3)** (`src/gpu/*.cu`):
    - Ported `vec_dot_q6_K_q8_1` / `mul_mat_vec_q` dense warp-row dot kernel from `ggml/src/ggml-cuda/mmvq.cu` and `vecdotq.cuh` for the 248320-row Q6_K output projection (`mmvq_q6_K_dense_warprow_kernel`).
  - **MMVQ dense Q8_0 projections (H9)** (`src/gpu/*.cu`):
    - Ported `vec_dot_q8_0_q8_1` (`ggml/src/ggml-cuda/vecdotq.cuh:170`) with `QI8_0` /
      `VDR_Q8_0_Q8_1_MMVQ`, reading the 2-byte-aligned `block_q8_0::qs` through the same
      unaligned block reader used for Q6_K → `vec_dot_q8_0_q8_1_c`, on the `mul_mat_vec_q`
      warp-row launch shape (`mmvq_q8_0_dense_warprow_kernel`), for the dense Q8_0 projections
      (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q/k/v`, `attn_output`, shared expert).
  - **Fused Gated Delta-Net (H5)** (`src/gpu/*.cu`):
    - Ported and fused single-token autoregressive Gated Delta-Net forward pass math from `ggml/src/ggml-cuda/gated_delta_net.cu` and `delta-net-base.cpp` (`fused_gated_delta_net_ar_kernel`, `gpu_delta_fused_gdn_dev`), fusing L2 norm, gating, recurrent state update, per-head RMSNorm, and SiLU gating into a single launch.
  - **CUDA Graph capture and executable update (H2)** (`src/gpu/*.cu`, `src/engine.c`):
    - Ported CUDA graph capture and executable update mechanism from `ggml/src/ggml-cuda/ggml-cuda.cu:2540–2647, 4180–4210` using `cudaStreamCaptureModeRelaxed`, `--default-stream per-thread`, and `cudaGraphExecUpdate` fallback logic (`cuda_graph_update_exec`, `gpu_capture_delta_graphs`, `gpu_launch_delta_layer_graph`).

## 1b. Qwen3.5-0.8B decode megakernel (sm_120 reference implementation)
- **License:** MIT License — Copyright (c) 2025 Samuel Reeder
- **Upstream Repository:** [samuelreeder/qwen3.5-0.8b](https://github.com/samuelreeder/qwen3.5-0.8b)
- **Ported Components (Phase 1, `runtime/src/qwen35/`):**
  - The persistent one-CTA-per-SM decode kernel structure, the flag-in-data activation handoff
    (`(epoch << 32) | fp32` + `ld/st.relaxed.gpu`), the fused GEMV prologue/epilogue layout, the
    Gated DeltaNet recurrence task decomposition (`[head][v][k]`, 32 value columns per task), the
    split-K gated attention with deterministic partial merge, and the LM-head argmax reduction
    (`csrc/megakernel.cu`, `csrc/megakernel.h`).
  - The sm_120 TMA producer was rewritten for sm_86 as a 32-lane `cp.async` 16-byte ring with
    `mbarrier` full / shared-counter empty handshakes and `prefetch.global.L2`; weight scales are
    the GGUF's fp16 values (the reference rounds them to bf16), and norm weights are used as stored
    in the GGUF.
  - `tools/bw_sm86.cu` is the sm_86 port of `common/bw.cu` (plain loads, `cp.async` ring,
    `evict_first`, prefetch cursor).
- **Not ported:** the MTP/speculative path (the 0.8B/2B GGUFs carry no MTP head), PyTorch hosting,
  and the sm_120-only TMA / bulk-copy code.

## 2. Colibrì
- **License:** Apache License 2.0
- **Upstream Repository:** [JustVugg/colibri](https://github.com/JustVugg/colibri)
- **Ported Components:**
  - LFRU cache eviction algorithms and score decay policies (`tier.h`, `expert_store.h`).

## 3. Strata — GSQ-RCO Q2_0 / Q2_K / Q3_K quant support for Qwen4
- **License:** MIT License — Copyright (c) 2026 Niko1221 and the Strata contributors;
  portions derived from ggml / llama.cpp, MIT License, Copyright (c) 2023-2026 The ggml authors
  (`engine/third_party/ggml/LICENSE`).
- **Upstream checkout:** `/home/nii/src/Strata` (GSQ-RCO Q3_K support, Dec 2026 checkout).
- **Reference files / functions:**
  - `engine/include/strata/quant/strata-quant-common.h`: `QK2_0` / `block_q2_0`
    (64 values, 18 bytes, sequential 2-bit codes mapped `{0,1,2,3} -> {-1,0,+1,+2}`),
    `block_q2_K` (256 values, 84 bytes), `block_q3_K` (256 values, 110 bytes).
  - `engine/include/strata/quant/types.hpp` + `engine/src/quant/types.cpp`: GGUF type ids
    `Q2_K = 10`, `Q3_K = 11`, `Q2_0 = 42` and their block geometry.
  - `engine/src/quant/dequant.cpp`: `dequant_q2_0`, `dequant_q2_K`, `dequant_q3_K`
    (the K-quant decoders follow ggml's `dequantize_row_*`, llama.cpp pin
    `3cf03257f219afbe7334045ff7c6a06ac68c627d`).
  - `engine/src/quant/x86/x86_dots.inc`: AVX2 `dot_q2_K_q8_K` and `dot_q3_K_q8_K`;
    `engine/src/quant/x86/x86_helpers.inc`: `get_scale_shuffle_q3k` (ggml AVX2 branch).
  - `engine/src/quant/dot_generic.cpp`: `dot_q2_0_q8_0_generic` code mapping (adapted to
    tuff's Q8_K activation path).
- **Ported / adapted into Tuff:**
  - `include/ggml_types.h`: `block_q2_0` (`QK2_0=64`, 18 B), `block_q2_K` (84 B),
    `block_q3_K` (110 B), `GGML_TYPE_Q2_0 = 42`, and type-traits entries.
  - `src/cpu_ops.c`: `dequantize_q2_0`, `dequantize_q2_K`, `dequantize_q3_K`;
    `cpu_vec_dot_q2_K_q8_K`, `cpu_vec_dot_q3_K_q8_K` (AVX2, plus
    `cpu_get_scale_shuffle_q3k`), `cpu_vec_dot_q2_0_q8_K`; multi-column adapters;
    `dequantize_row` dispatch.
  - `src/qwen4_gpu.cu`: device helpers `d_dot_q2_0`, `d_dot_q2k`, `d_dot_q3k`,
    `d_q3k_unpack_scales`; grouped-MoE branches in `d_quant_tile_accum`; per-token and
    grouped kernel dispatch; Tensor-Core prefill/selftest wiring.
  - `src/tuff_prefill_gemm.cu`: `RawW` fetch/store dequantize-to-fp16 specializations and
    dispatch for `GGML_TYPE_Q2_0`, `GGML_TYPE_Q2_K`, `GGML_TYPE_Q3_K`.
  - `src/qwen4_engine.c`, `src/qwen4_cpu_expert.c`: CPU fallback dequant/dot paths.
- **DFlash-2 block drafter (math and pack format; kernels written for Tuff):**
  - References: `terminal/tools/dflash2/dflash2_ref.py`, `engine/src/core/dflash2.cpp`,
    `engine/src/kernels/cuda/dflash2.cu`, `engine/include/strata/core/tap_plan.hpp`.
  - Tuff files: `src/dflash2_drafter.{hpp,cu}` (DF2P v1 loader, context ring, causal block,
    top-16 selector), `tests/test_dflash2.py` (numpy port of the reference math).
  - Weights are not included: `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0.
- **Chunked GDN prefill scan (algebra; kernel written for Tuff):**
  - Reference: `gdn_chunk_prep_kernel` / `gdn_chunk_scan_kernel` in `engine/src/prefill/kernels.cu`.
  - Tuff kernel: `k_gdn_state_update_prefill_chunk` in `src/kernels_gdn_qsa.cu`. It takes 16 tokens per step instead
    of 32, one block per value head, and solves the tokens in order instead of inverting `I + A`.
- **QSA / indexer sparse attention (ported/adapted):**
  - Upstream checkout commit: `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2`
    (`/home/nii/src/Strata`, Dec 2026); Strata is MIT, Copyright (c) 2026 Niko1221
    and the Strata contributors, with portions derived from ggml/llama.cpp (MIT,
    Copyright (c) 2023-2026 The ggml authors).
  - **Math/spec references read:**
    - `engine/tests/q4lite/q4_attn_ref.py`: `attn_ref` (complete 4-token group
      mean + RMSNorm + partial NeoX RoPE at the group's first position, per-head
      ReLU indexer score, top-512 groups + unfinished tail, causal token list,
      GQA softmax and sigmoid output gate).
    - `engine/src/q4lite/q4_attn.cu`: `steps_kernel` / `upload_steps`
      (HF selection width `min(n_kv, top_k + n_kv % idx_block)`),
      `attn_run` (append keys before querying; per-query block selection and
      attention), `split_idx_kernel` (indexer q/k projection split layout).
    - `engine/include/strata/core/geometry.hpp` and
      `engine/include/strata/kernels/qsa.hpp`: Qwen4 geometry (4 indexer heads,
      128 dims, block 4, top-k 2048 cells, 64 rotated dims, theta 1e7, eps
      1e-6), step-record layout and selection/tie semantics.
    - `engine/include/strata/kernels/qsa_select.hpp` and
      `engine/src/kernels/cuda/native_qsa_indexer.hpp` /
      `native_qsa_indexer.cu`: indexer key append/pooling contract (raw keys,
      4-token mean, block-first-position RoPE), and
      `engine/src/kernels/cuda/native_qsa_score.cu`: block score contract
      (ReLU per head summed, completed blocks, positive common score scale
      omitted from selection).
    - `engine/third_party/strata-gguf-py/converter/conversion/qwen4exp.py`:
      GGUF tensor mapping (`indexer.q_proj` / `k_proj` split from
      `index_qk_proj`, `q_norm` / `k_norm` zero-centred gammas, compress ratio
      metadata).
  - **Ported/adapted directly into Tuff (`include/qwen4_qsa.cuh`, used by
    `src/qwen4_gpu.cu`):**
    - `qsa_order_key` from `src/kernels/cuda/qsa.cu` / `qsa_select.cu`
      (`order_key`: total order over f32, -0.0 == +0.0, NaNs lowest).
    - `k_qsa_block_scores` from `src/kernels/cuda/qsa_select.cu`
      (`block_scores_kernel`): one warp per (query, block), `float4` key/query
      loads, one warp-shuffle dot per indexer head, per-head ReLU summed.
    - `k_qsa_block_topk` from `src/kernels/cuda/qsa_select.cu`
      (`block_topk_kernel`): 4-pass 8-bit radix threshold select over block
      scores, exact tie rule (lowest block index first), ascending cell ids,
      plus the incomplete tail; Tuff returns the identity when
      `n_kv <= 2051` (handled inside the attention kernel).
    - `k_qsa_indexer_append` / `k_qsa_ix_q_norm_rope` adapted from
      `src/kernels/cuda/qsa.cu` (`indexer_key_append_kernel`) and
      `native_qsa_indexer.cu` (`append_body` / `pooled_value`): raw 128-dim
      keys, 4-cell mean, RMSNorm with the GGUF `k_norm` gamma (the GGUF already
      stores `1 + w`), partial NeoX RoPE on the first 64 dims at the block's
      first position; query RMSNorm + partial RoPE at token position.
    - `k_qsa_attn_split`, `k_qsa_attn_row`, `k_qsa_attn_row_shared`,
      `k_qsa_attn_split_shared`: Tuff-original GQA sparse attention kernels
      (q8_0 and fp16 KV cache, causal selected-cell lists, online softmax,
      sigmoid gate), using the existing `k_attn_sdpa_combine` merge for the
      split decode path. Only the QSA reference math and indexer/selection
      kernels above are ported from Strata; Strata's FlashNext TF32/INT8/FP8
      tensor-core prefill kernels, ward/LSA clustering, KV streaming/seal-kv
      formats, paged pools and CUDA-graph step-buffer machinery are not
      copied.
  - **Tuff integration (`src/qwen4_engine.c`, `src/qwen4_gpu.cu`,
    `include/qwen4.h`, `include/qwen4_qsa.cuh`):** GGUF metadata/tensor binding
    (`compress_ratios`, `attention.indexer.*`, `blk.N.indexer.{q_proj,k_proj,
    q_norm,k_norm}`), BF16 indexer projections on the existing GEMV / prefill
    GEMM paths, per-layer f32 pooled-key cache and raw tail, chunked prefill
    and decode/MTP integration, CUDA-graph-capturable device-position kernels,
    `TUFF_QWEN4_QSA=0` dense-GQA fallback, and `tests/test_qwen4_qsa.cu`.
- **Independent Tuff work (no Strata code copied):** BF16 `ple_conv1d` decode fix (GSQ-RCO
  stores `blk.1.ple_conv1d.weight` as BF16 where the earlier Q4_K_XL file used F16), BF16/F16
  `host_dequant_row`, split-shard ngram symlink loading, `--kv-quant int8/q8_0` wiring for
  Qwen4, MTP checkpoint/prefill decoupling, server MTP path, and the parity tests
  `tests/test_qwen4_quant.c` and `qwen4_gpu_quant_selftest()`. The QSA
  shared-memory tiled prefill/split attention kernels and the CPU-vs-GPU
  parity test are Tuff-original.
