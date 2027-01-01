#pragma once
#include "kernels_sm86_dense.cuh"
#include "pack_format.h"
#include "core/ops/attn_decode.cuh"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace leanlab {

// ----------------------------------------------------------------------------
// 0-copy GDN verify & commit
//
// During speculative verify (T = 1..4), d_conv_state_ro and d_ssm_state_ro are
// strictly read-only. Final post-verify states are written to reusable scratch
// d_tmp_conv / d_tmp_ssm (optional, may be nullptr). Upon acceptance of
// n_accept in [1..T], gdn_commit_one_layer / gdn_commit_all replays only the
// accepted tokens directly into the live conv/ssm states — zero rollback copies.
// ----------------------------------------------------------------------------
struct GdnVerifyTape {
    float *d_qkv_conv; // [Q4_MAX_VERIFY_T, Q4_SSM_CONV_CH] (post-conv + SiLU + L2 norm)
    float *d_z;        // [Q4_MAX_VERIFY_T, Q4_SSM_Z_DIM]
    float *d_ba;       // [Q4_MAX_VERIFY_T, 2 * Q4_SSM_NV]
    float *d_out_v;    // [Q4_MAX_VERIFY_T, Q4_SSM_Z_DIM]
};

// Descriptor for committing one GDN layer's accepted tokens (used by gdn_commit_all).
struct GdnCommitLayerDesc {
    const float *d_qkv_raw;      // [T, qkv_raw_stride] raw pre-conv QKV (first Q4_SSM_CONV_CH cols)
    const float *d_qkv_conv;     // [T, Q4_SSM_CONV_CH] post-conv + SiLU + L2-normed QKV
    const float *d_ba;           // [T, 2 * Q4_SSM_NV]
    const float *d_a;            // [Q4_SSM_NV]
    const float *d_dt_bias;      // [Q4_SSM_NV]
    float       *d_conv_state;   // [Q4_SSM_CONV_CH, Q4_SSM_CONV_K - 1] (updated in-place)
    float       *d_ssm_state;    // [Q4_SSM_NV, Q4_SSM_HD, Q4_SSM_HD] (updated in-place)
    int          qkv_raw_stride; // >= Q4_SSM_CONV_CH (e.g. Q4_SSM_CONV_CH + Q4_SSM_Z_DIM)
};

// Read-only speculative verify forward for one GDN layer (T = 1..4).
// d_qkvz:         [T, Q4_SSM_CONV_CH + Q4_SSM_Z_DIM]
// d_ba:           [T, 2 * Q4_SSM_NV]
// d_conv_w:       [Q4_SSM_CONV_CH, Q4_SSM_CONV_K]
// d_a, d_dt_bias: [Q4_SSM_NV]
// d_ssm_norm:     [Q4_SSM_HD]
// d_conv_state_ro:[Q4_SSM_CONV_CH, 3] (read-only)
// d_ssm_state_ro: [Q4_SSM_NV, 128, 128] (read-only)
// d_tmp_conv:     [Q4_SSM_CONV_CH, 3] reusable scratch (may be nullptr)
// d_tmp_ssm:      [Q4_SSM_NV, 128, 128] reusable scratch (may be nullptr)
// d_qkv_conv_out: [T, Q4_SSM_CONV_CH] (stores post-conv+SiLU+L2-normed QKV for commit replay)
// d_out_v:        [T, Q4_SSM_Z_DIM]
void gdn_verify_forward(
    int gdn_idx,
    const float *d_qkvz,
    const float *d_ba,
    const float *d_conv_w,
    const float *d_a,
    const float *d_dt_bias,
    const float *d_ssm_norm,
    const float *d_conv_state_ro,
    const float *d_ssm_state_ro,
    float *d_tmp_conv,
    float *d_tmp_ssm,
    float *d_qkv_conv_out,
    float *d_out_v,
    int T,
    cudaStream_t s);

// Chunked-prefill GDN forward: exact sequential recurrence across T tokens
// (conv1d + L2 norm + register-resident state update) writing out_v and updating
// live conv/ssm states in place. Decode verify/commit path is untouched.
void gdn_prefill_forward(
    int gdn_idx,
    const float *d_qkvz,
    const float *d_ba,
    const float *d_conv_w,
    const float *d_a,
    const float *d_dt_bias,
    const float *d_ssm_norm,
    float *d_conv_state,
    float *d_ssm_state,
    float *d_qkv_conv_out,
    float *d_out_v,
    int T,
    cudaStream_t s);

// Replay `n_accept` (1..Q4_MAX_VERIFY_T) accepted tokens into live conv_state & ssm_state for 1 layer.
void gdn_commit_one_layer(
    int gdn_idx,
    const float *d_qkv_raw,
    int qkv_raw_stride,
    const float *d_qkv_conv,
    const float *d_ba,
    const float *d_a,
    const float *d_dt_bias,
    float *d_conv_state,
    float *d_ssm_state,
    int n_accept,
    cudaStream_t s);

// Batched single-launch commit across all `n_layers` GDN layers (typically 30).
// `d_descs` points to device memory holding `n_layers` GdnCommitLayerDesc entries.
void gdn_commit_all(
    const GdnCommitLayerDesc *d_descs,
    int n_layers,
    int n_accept,
    cudaStream_t s);

// ----------------------------------------------------------------------------
// QSA + KV cache (KV_INT8 and KV_K8V4 with Signed-FWHT-256 + HayateQuant B.16)
//   K uses Norm-Conserving (NC) scale: d_NC = ||y||_2 / ||c||_2
//   V uses Least-Squares   (LS) scale: d_LS = <y, c> / ||c||_2^2
//   KV_K8V4 rotates V with deterministic Signed-FWHT-256 and quantizes to int4.
// ----------------------------------------------------------------------------
enum KvMode : int {
    KV_INT8 = 0,
    KV_K8V4 = 1,
};

constexpr int Q4_QSA_ID_STRIDE = Q4_IDX_TOPK + Q4_IDX_BLOCK; // 2052 (16B aligned)

// Split K and V row byte sizes per token per layer (Q4_N_KV_HEADS = 2, Q4_HEAD_DIM = 256).
static constexpr inline size_t q4_k_row_bytes(KvMode /*mode*/) {
    // 2 * (256 int8 + 8 fp16 scales = 272 B) = 544 B
    return (size_t)Q4_N_KV_HEADS * (size_t)(Q4_HEAD_DIM / 32) * 34ULL;
}

static constexpr inline size_t q4_v_row_bytes(KvMode mode) {
    // KV_INT8: 2 * 272 = 544 B; KV_K8V4: 2 * (128 packed int4 + 8 fp16 scales = 144 B) = 288 B
    return (mode == KV_K8V4)
        ? (size_t)Q4_N_KV_HEADS * (size_t)(Q4_HEAD_DIM / 32) * 18ULL
        : (size_t)Q4_N_KV_HEADS * (size_t)(Q4_HEAD_DIM / 32) * 34ULL;
}

// Average bytes per K-or-V row (KV_INT8: 544 B, KV_K8V4: 416 B).
static constexpr inline size_t q4_kv_row_bytes(KvMode mode) {
    return (q4_k_row_bytes(mode) + q4_v_row_bytes(mode)) / 2ULL;
}

// Combined K+V bytes per token per layer (KV_INT8: 1088 B, KV_K8V4: 832 B).
static constexpr inline size_t q4_kv_pair_row_bytes(KvMode mode) {
    return q4_k_row_bytes(mode) + q4_v_row_bytes(mode);
}

// Split qfull -> (q, gate), RMSNorm Q/K, partial NeoX RoPE, quantize and write K/V cache at pos0..pos0+T-1.
// d_qfull: [T, 2 * Q4_N_HEADS * Q4_HEAD_DIM]
// d_kcur, d_vcur: [T, Q4_KV_DIM]
// d_qn, d_kn: [Q4_HEAD_DIM]
// d_q, d_gate: [T, Q4_N_HEADS * Q4_HEAD_DIM]
void attn_prep_rope_kv(
    const float *d_qfull,
    const float *d_kcur,
    const float *d_vcur,
    const float *d_qn,
    const float *d_kn,
    float *d_q,
    float *d_gate,
    void *d_k_cache,
    void *d_v_cache,
    KvMode mode,
    int pos0,
    int T,
    int layer_id,
    cudaStream_t s);

// K/V-only variant of attn_prep_rope_kv for MTP warm-up: RMSNorm K + partial NeoX RoPE,
// quantize, and write K/V cache at pos0..pos0+T-1 with identical math/cache layout, without
// reading d_qfull or writing d_q/d_gate (skips Q GEMV and Q norm/RoPE entirely).
// d_kcur, d_vcur: [T, Q4_KV_DIM]; d_kn: [Q4_HEAD_DIM].
void attn_prep_rope_kv_only(
    const float *d_kcur,
    const float *d_vcur,
    const float *d_kn,
    void *d_k_cache,
    void *d_v_cache,
    KvMode mode,
    int pos0,
    int T,
    int layer_id,
    cudaStream_t s);

// CUDA-graph-capturable variant of attn_prep_rope_kv: reads pos0 from device/mapped memory.
void attn_prep_rope_kv_devpos(
    const float *d_qfull,
    const float *d_kcur,
    const float *d_vcur,
    const float *d_qn,
    const float *d_kn,
    float *d_q,
    float *d_gate,
    void *d_k_cache,
    void *d_v_cache,
    KvMode mode,
    const int *d_pos0,
    int T,
    int layer_id,
    cudaStream_t s);

// Indexer block scores sum_h relu(q_h . k_b) for T queries at pos0.. (or *d_pos0..); called by the two below.
void qsa_block_scores(
    const float *d_pooled,
    const float *d_ix_q,
    int pos0,
    const int *d_pos0,
    int T,
    int n_blocks,
    int scores_stride,
    float *d_scores,
    cudaStream_t s
);

// QSA indexer projection + block pooling + block top-k selection + shared-KV GQA attention.
// Matches runtime/include/qwen4_qsa.cuh math; applies inverse Signed-FWHT-256 on V output in KV_K8V4 mode.
// Note: d_ix_scores must hold at least max(T * max_blocks, T * Q4_IDX_DIM) floats because it is
// reused as transient storage for w_ik raw keys before block scoring runs.
// d_ix_ids: [T, Q4_QSA_ID_STRIDE].
// d_attn_pre: [T, Q4_N_HEADS * Q4_HEAD_DIM].
void qsa_indexer_and_attn(
    int attn_idx,
    const float *d_cur,
    const DevTensor &w_iq,
    const DevTensor &w_ik,
    const float *d_iqn,
    const float *d_ikn,
    float *d_ix_pooled,
    float *d_ix_raw_tail,
    float *d_ix_q,
    float *d_ix_scores,
    int *d_ix_ids,
    const void *d_k_cache,
    const void *d_v_cache,
    KvMode mode,
    const float *d_q,
    const float *d_gate,
    float *d_attn_pre,
    int pos0,
    int T,
    int max_seq_len,
    int layer_id,
    cudaStream_t s);

// CUDA-graph-capturable variant of qsa_indexer_and_attn: reads pos0 from device/mapped memory
// with static grid sizing bounded by max_seq_len (no host-side branches on pos0).
void qsa_indexer_and_attn_devpos(
    int attn_idx,
    const float *d_cur,
    const DevTensor &w_iq,
    const DevTensor &w_ik,
    const float *d_iqn,
    const float *d_ikn,
    float *d_ix_pooled,
    float *d_ix_raw_tail,
    float *d_ix_q,
    float *d_ix_scores,
    int *d_ix_ids,
    const void *d_k_cache,
    const void *d_v_cache,
    KvMode mode,
    const float *d_q,
    const float *d_gate,
    float *d_attn_pre,
    const int *d_pos0,
    int T,
    int max_seq_len,
    int layer_id,
    cudaStream_t s);

// Append-only QSA indexer: projects raw keys and appends to block pool + raw tail.
// Skips w_iq projection, Q norm+RoPE, block scoring, top-k, and attention.
// Preserves d_ix_pooled and d_ix_raw_tail identically to qsa_indexer_and_attn.
void qsa_indexer_append_only(
    const float *d_cur,
    const DevTensor &w_ik,
    const float *d_ikn,
    float *d_ix_pooled,
    float *d_ix_raw_tail,
    float *d_ix_scores,
    int pos0,
    int T,
    cudaStream_t s);

} // namespace leanlab
