#pragma once
#include "pack_format.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace leanlab {

struct DevTensor {
    const void *dev;
    uint32_t    qtype;
    int         in_dim;
    int         out_dim;
};

struct DenseQ81Block {
    float  d;
    int8_t qs[32];
};

struct alignas(4) DenseQ8KBlock {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(DenseQ8KBlock) == 292, "DenseQ8KBlock must be 292 bytes");

// Quantize activation matrix d_x [T, in_dim] into DenseQ81Block [T, in_dim/32].
void dense_quant_q8_1(const float *d_x, DenseQ81Block *d_q8, int in_dim, int T, cudaStream_t s);

// Quantize activation matrix d_x [T, in_dim] into DenseQ8KBlock [T, in_dim/256].
// Exact match to cpu_miss_pool.cpp::quantize_row_q8_K.
void dense_quant_q8_K(const float *d_x, DenseQ8KBlock *d_q8k, int in_dim, int T, cudaStream_t s);

// Batched dense GEMV (supports T = 1..4 with weight reuse; chunks larger T in slices of 4).
// Handles QT_Q8_0, QT_Q6_K, QT_Q4_K, QT_Q5_K, QT_BF16, QT_F16, QT_F32.
// When d_q8 != nullptr, QT_Q8_0 and QT_Q6_K take the __dp4a path assuming d_q8 holds
// the output of dense_quant_q8_1(d_x, d_q8, W.in_dim, T, s).
void dense_gemv(const DevTensor &W, const float *d_x, DenseQ81Block *d_q8, float *d_y, int T, cudaStream_t s);

// Chunked-prefill dense GEMV: wider token tiles (weight read once per 32/64-token tile)
// for Q8_0 / BF16 / F32; falls back to dense_gemv for tiny T or other qtypes.
// Decode path (forward_verify / spec_step) remains on dense_gemv untouched.
void dense_gemv_prefill(const DevTensor &W, const float *d_x, DenseQ81Block *d_q8, float *d_y, int T, cudaStream_t s);

// One token, n <= 4 QT_Q8_0 matrices of one in_dim on the same quantized input, in one launch; bit-identical to
// dense_gemv. false, and nothing launched, for anything else.
bool dense_gemv_q8_0_multi(const DevTensor *const *W, int n, const DenseQ81Block *d_q8, float *const *d_y, cudaStream_t s);

// HyperConnection init: replicate d_emb [T, Q4_N_EMBD] across Q4_HC streams -> d_res_hc [T, Q4_HC_DIM].
void dense_hc_init(const float *d_emb, float *d_res_hc, int T, cudaStream_t s);

// HyperConnection mix: RMSNorm -> down_inject -> SiLU/inject split -> up -> sigmoid gate reduce.
// Layouts:
//   d_res_hc:    [T, Q4_HC_DIM]
//   w_norm:      QT_F32 or QT_BF16, length Q4_HC_DIM
//   w_down_inj:  [out_dim, Q4_HC_DIM] where out_dim = n_lo + (has_inject ? Q4_HC : 0)
//   w_up:        [Q4_HC_DIM, n_lo]
//   d_xn:        [T, Q4_HC_DIM]
//   d_lo_inj:    [T, out_dim]
//   d_lo_packed: [T, n_lo]
//   d_hc_gate:   [T, Q4_HC_DIM]
//   d_cur:       [T, Q4_N_EMBD]
//   d_inject:    [T, Q4_HC] (used when has_inject != 0)
void dense_hc_mix(
    const float *d_res_hc,
    const DevTensor &w_norm,
    const DevTensor &w_down_inj,
    const DevTensor &w_up,
    float *d_xn,
    float *d_lo_inj,
    float *d_lo_packed,
    float *d_hc_gate,
    float *d_cur,
    float *d_inject,
    int has_inject,
    int T,
    cudaStream_t s,
    DenseQ81Block *d_xq8 = nullptr);

void dense_hc_mix_prenorm(
    const float *d_res_hc,
    const DevTensor &w_norm,
    const DevTensor &w_down_inj,
    const DevTensor &w_up,
    float *d_xn,
    float *d_lo_inj,
    float *d_lo_packed,
    float *d_hc_gate,
    float *d_cur,
    float *d_inject,
    int has_inject,
    int T,
    cudaStream_t s,
    DenseQ81Block *d_xq8 = nullptr);

// Prefill variants of HyperConnection mix using dense_gemv_prefill.
void dense_hc_mix_prefill(
    const float *d_res_hc,
    const DevTensor &w_norm,
    const DevTensor &w_down_inj,
    const DevTensor &w_up,
    float *d_xn,
    float *d_lo_inj,
    float *d_lo_packed,
    float *d_hc_gate,
    float *d_cur,
    float *d_inject,
    int has_inject,
    int T,
    cudaStream_t s,
    DenseQ81Block *d_xq8 = nullptr);

void dense_hc_mix_prenorm_prefill(
    const float *d_res_hc,
    const DevTensor &w_norm,
    const DevTensor &w_down_inj,
    const DevTensor &w_up,
    float *d_xn,
    float *d_lo_inj,
    float *d_lo_packed,
    float *d_hc_gate,
    float *d_cur,
    float *d_inject,
    int has_inject,
    int T,
    cudaStream_t s,
    DenseQ81Block *d_xq8 = nullptr);

// HyperConnection combine: d_res_hc[t,s,j] += d_block_out[t,j] * 2 * sigmoid(d_inject[t*Q4_HC + s]).
void dense_hc_combine(
    float *d_res_hc,
    const float *d_block_out,
    const float *d_inject,
    int T,
    cudaStream_t s);

// Fused HyperConnection combine + RMSNorm (H9): updates d_res_hc in place and writes d_xn
// in a single kernel launch (1 global read of d_res_hc instead of 2).
void dense_hc_combine_norm(
    float *d_res_hc,
    const float *d_block_out,
    const float *d_inject,
    const DevTensor &w_norm,
    float *d_xn,
    int T,
    cudaStream_t s);

// Device-side MTP pointer gather for graphed blk.40.
void dense_gather_mtp_ptrs(
    const int *d_top_idx,             // [Q4_K_USED]
    const uint8_t *const *d_gu_table, // [Q4_N_EXPERTS]
    const uint8_t *const *d_dn_table, // [Q4_N_EXPERTS]
    const uint8_t **d_gu_out,         // [Q4_K_USED]
    const uint8_t **d_dn_out,         // [Q4_K_USED]
    uint32_t *d_tok_mask_out,         // [Q4_K_USED]
    int *d_n_uniq_out,                // [1]
    cudaStream_t s);

// d_out[t*n + i] = silu(d_sg[t*n + i]) * d_su[t*n + i].
void dense_swiglu_shexp_set(
    const float *d_sg,
    const float *d_su,
    float *d_out,
    int n,
    int T,
    cudaStream_t s);

// d_block_out[t*Q4_N_EMBD + i] = sigmoid(d_sdot[t]) * d_sd[t*Q4_N_EMBD + i].
void dense_shexp_set_block_out(
    const float *d_sd,
    const float *d_sdot,
    float *d_block_out,
    int T,
    cudaStream_t s);

// Shared expert in 2 launches per T<=4 slice, bitwise equal to the
// gemv/swiglu/quant/gemv/set_block_out sequence. d_q8 is Q8_1 of d_x; d_act_q8 is scratch
// [T, Q4_INTER/32] and must not alias d_q8. Returns false (nothing launched) for unsupported
// tensor types or TUFF_FUSED_SHEXP=0.
bool dense_shexp_fused(
    const DevTensor &gate, const DevTensor &up, const DevTensor &gate_inp, const DevTensor &down,
    const float *d_x, const DenseQ81Block *d_q8, DenseQ81Block *d_act_q8,
    float *d_sdot, float *d_block_out, int T, cudaStream_t s);

// d_dst[t*n + i] += d_src[t*n + i].
void dense_add_vec(float *d_dst, const float *d_src, int n, int T, cudaStream_t s);

// Conditional d_dst[t*n + i] += d_src[t*n + i]; early-exits if *d_n_miss <= 0.
void dense_add_vec_if(
    float *d_dst,
    const float *d_src,
    const int *d_n_miss,
    int n,
    int T,
    cudaStream_t s);

// Router softmax + top-8 selection + renormalization (matches qwen4_gpu.cu k_moe_router_topk).
// d_logits: [T, Q4_N_EXPERTS], d_top_idx: [T, Q4_K_USED], d_top_w: [T, Q4_K_USED].
void dense_router_topk(
    const float *d_logits,
    int *d_top_idx,
    float *d_top_w,
    int T,
    cudaStream_t s);

// Two-stage argmax over d_logits [T, vocab].
// d_blk_val: [T, 256], d_blk_idx: [T, 256], d_best_tok: [T].
void dense_argmax(
    const float *d_logits,
    float *d_blk_val,
    int *d_blk_idx,
    int *d_best_tok,
    int T,
    int vocab,
    cudaStream_t s);

// Two-stage argmax + exact global top1 - top2 margin over d_logits [T, vocab].
// d_blk_val: [T, 256], d_blk_val2: [T, 256], d_blk_idx: [T, 256],
// d_best_tok: [T], d_margin: [T] (0.0f on tie or vocab <= 1).
void dense_argmax_margin(
    const float *d_logits,
    float *d_blk_val,
    float *d_blk_val2,
    int *d_blk_idx,
    int *d_best_tok,
    float *d_margin,
    int T,
    int vocab,
    cudaStream_t s);

// Mapped-memory system-scope doorbell signaling (1-block, 1-thread).
void dense_ring_doorbell(volatile int *d_flag, int val, cudaStream_t s);
// H2D copy of a small pinned buffer by a kernel: unlike cudaMemcpyAsync it does not queue behind uploads of other
// streams on the copy engine. Both buffers are 16-byte aligned and hold `bytes` rounded up to 16.
void dense_copy_pinned(void *d_dst, const void *h_src, size_t bytes, cudaStream_t s);
// Row copy / add by index, n rows of row_bytes (multiple of 16) / n_embd floats. The compact side and the row list may
// be pinned host memory (same copy-engine reason as above).
void dense_gather_rows(void *dst, const void *d_src, const int *rows, size_t row_bytes, int n, cudaStream_t s);
void dense_scatter_add_rows(float *d_dst, const float *src, const int *rows, int n_embd, int n, cudaStream_t s);
void dense_wait_doorbell(volatile int *d_flag, int val, volatile int *d_abort, cudaStream_t s, int sleep_ns = 64);

// MTP layer 40 input builder (matches qwen4_gpu.cu k_mtp_enorm_repeat + k_mtp_hnorm_concat).
// d_eh_in: [Q4_HC, 2 * Q4_N_EMBD].
void dense_mtp_build_eh(
    const float *d_tok_emb,
    const float *d_enorm,
    const float *d_res_hc,
    const float *d_hnorm,
    int hnorm_full_hc,
    float *d_eh_in,
    cudaStream_t s);

// Batched variant for MTP warm-up: builds T rows.
// d_tok_emb: [T, Q4_N_EMBD], d_res_hc: [T, Q4_HC_DIM],
// d_eh_in: [T, Q4_HC, 2 * Q4_N_EMBD].
void dense_mtp_build_eh_batch(
    const float *d_tok_emb,
    const float *d_enorm,
    const float *d_res_hc,
    const float *d_hnorm,
    int hnorm_full_hc,
    float *d_eh_in,
    int T,
    cudaStream_t s);

// PLE norm-gate + dilated causal conv1d + residual add (matches qwen4_gpu.cu k_ple_norm_gate + k_ple_conv_add).
// d_ple_key/d_res_hc/d_ple_gated/d_ple_norm_conv/d_res_hc_out: [T, Q4_HC_DIM] (d_res_hc_out may alias d_res_hc).
// d_ple_val: [T, Q4_N_EMBD]. d_norm_k/d_norm_q/d_norm_c: [Q4_HC_DIM].
// d_ple_hist: [Q4_HC_DIM, Q4_PLE_HIST].
void dense_ple_norm_gate_conv(
    const float *d_ple_key,
    const float *d_ple_val,
    const float *d_res_hc,
    const float *d_norm_k,
    const float *d_norm_q,
    const float *d_norm_c,
    const void *d_conv1d,
    uint32_t conv_qtype,
    float *d_ple_gated,
    float *d_ple_norm_conv,
    float *d_ple_hist,
    float *d_res_hc_out,
    int T,
    cudaStream_t s);

// Save PLE conv history checkpoint (~288 KiB).
void dense_ple_save_ckpt(const float *d_ple_hist, float *d_ckpt, cudaStream_t s);

} // namespace leanlab
