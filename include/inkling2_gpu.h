#ifndef INKLING2_GPU_H
#define INKLING2_GPU_H

#include "inkling2_model.h"
#include "inkling2_doorbell.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Select CUDA stream for all inkling2 kernel launches (0 = default stream).
void inkling2_gpu_set_stream(cudaStream_t s);

// Initialize device constant-memory LUTs for NVFP4 (idempotent, thread-safe).
void inkling2_gpu_init_luts(void);

// Cached env toggles (read once on first call, default 1).
int inkling2_q8_tc_enabled(void);
int inkling2_swz_moe_enabled(void);

// Upload dense Q8_0 weight tensor repacked as 16-byte-aligned split planes
// (int8_t codes[total_rows * in_dim], half scales[total_rows * (in_dim / 32)])
// inside the exact same byte footprint, and register it for Q8Planes kernels.
// Falls back to raw block_q8_0 upload if INKLING2_Q8_TC=0 or shape constraints are not met.
void inkling2_q8_0_upload_dense(
    const void *h_data,
    size_t      size_bytes,
    int         in_dim,
    int         total_rows,
    void      **d_out);

// Unregister a dense Q8_0 tensor pointer before freeing device memory.
void inkling2_q8_0_unregister_dense(const void *d_ptr);

// Matrix-vector products: y[out_dim] = W[in_dim, out_dim] @ x[in_dim].
// Weights are GGML row-major (ne[0] = in_dim fastest-varying, ne[1] = out_dim).
void inkling2_mat_vec_q8_0_f32(const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim);
void inkling2_mat_vec_bf16_f32(const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim);
void inkling2_mat_vec_f32_f32(const float *d_w, const float *d_x, float *d_y, int in_dim, int out_dim);
void inkling2_mat_vec_nvfp4_f32(const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim, float scale);

// Quantize `n` FP32 activations into Q8_1 blocks (`36` bytes per `32` floats: `__half2 ds; int8_t qs[32]`).
// `n` must be a multiple of 32. `d_xq8` must hold at least `(n / 32) * 36` bytes.
void inkling2_quantize_q8_1(const float *d_x, void *d_xq8, int n);

// __dp4a MMVQ matrix-vector products against Q8_1-quantized activations `d_xq8`.
void inkling2_mat_vec_q8_0_q8_1(const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim);
void inkling2_mat_vec_nvfp4_q8_1(const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim, float scale);

// Extract and dequantize row `token` from Q8_0 tok_embd [n_embd, vocab_size].
void inkling2_embed_q8_0_f32(const void *d_tok_embd, int token, float *d_out, int n_embd);

// Batched RMSNorm across `n_vecs` contiguous vectors of length `dim`.
// `d_w` may be NULL (unweighted RMSNorm, e.g. Vcur per-head norm). Safe for in-place (d_out == d_x).
void inkling2_rmsnorm_f32(const float *d_x, const float *d_w, float *d_out, int dim, int n_vecs, float eps);

// Per-head L2 norm clipping with optional per-element scale and optional post-clip scalar multiplier:
//   x = d_scale ? d_x * d_scale : d_x
//   d_out = x * (threshold / fmaxf(norm2(x), threshold)) * extra_scale
// Safe for in-place (d_out == d_x).
void inkling2_l2_clip_heads_f32(
    const float *d_x,
    const float *d_scale,
    float       *d_out,
    int          head_dim,
    int          n_heads,
    float        threshold,
    float        extra_scale);

// Device-pointer variant of `inkling2_l2_clip_heads_f32` (graph-capturable):
// when `use_tau != 0`, multiplies by `*d_tau` read on device; otherwise `1.0f`.
void inkling2_l2_clip_heads_f32_dev(
    const float *d_x,
    const float *d_scale,
    float       *d_y,
    int          head_dim,
    int          n_heads,
    float        threshold,
    const float *d_tau,
    int          use_tau);

// Depth attention residual across `n_states` vectors (`h_states` holds host array of device pointers).
// Normalizes each state with rms_norm(..., eps), scores against `d_query` [n_embd, n_queries] / sqrt(n_embd),
// softmaxes over `0..n_states-1`, and writes [n_queries, n_embd] to `d_out`.
// `d_scratch` must hold at least `n_states + n_queries * n_states` floats.
void inkling2_mix_blocks_f32(
    const float *const *h_states,
    int                 n_states,
    const float        *d_query,
    float              *d_out,
    float              *d_scratch,
    int                 n_embd,
    int                 n_queries,
    float               eps);

// Loop cross-pass gated residual control:
//   gate_in = [rms_norm(d_cur, eps), rms_norm(d_msg, eps)]  [2 * n_embd]
//   h = ctrl_down @ gate_in                                  [gate_rank]
//   gain = tanh(ctrl_gain @ h), forget = tanh(ctrl_forget @ h)
//   d_out = (d_cur - forget * d_cur) + gain * d_msg
// `d_scratch` must hold at least `2 * n_embd + gate_rank` floats.
void inkling2_loop_control_f32(
    const float *d_cur,
    const float *d_msg,
    const float *d_ctrl_down,
    const float *d_ctrl_gain,
    const float *d_ctrl_forget,
    float       *d_out,
    float       *d_scratch,
    int          n_embd,
    int          gate_rank,
    float        eps);

// Causal short convolution step (n_conv = 4) with optional per-head dynamic taps:
//   d_state has [n_channels, n_conv - 1] history [t-3, t-2, t-1].
//   d_weight has [n_conv, n_channels] (contiguous 4 taps per channel).
//   d_dynamic (if non-NULL) has [n_conv, n_heads] where lag=0..n_conv-1 multiplies x[t - lag].
//   Output: (cur[t] + conv_out) / sqrtf((d_dynamic ? 2 : 1) * n_conv + 1).
// Safe for in-place (d_out == d_cur).
void inkling2_shortconv_step_f32(
    const float *d_cur,
    const float *d_weight,
    const float *d_dynamic,
    float       *d_state,
    float       *d_out,
    int          n_channels,
    int          n_conv,
    int          n_heads);

// Store Kcur/Vcur into F16 KV cache slot and run causal attention with relative-position bias,
// virtual-zero sink logit (`sink_h` subtracted from score), and output sigmoid gate.
// `d_k_cache_slot` / `d_v_cache_slot` are F16 buffers of [n_head_kv, kv_cap, head_dim].
#define INKLING2_KV_F16  0
#define INKLING2_KV_Q8   1
#define INKLING2_KV_K8V4 2

void inkling2_attn_f32(
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_r,
    const float *d_rel_bias,
    const float *d_sinks,
    const float *d_gate,
    void        *d_k_cache_slot,
    void        *d_v_cache_slot,
    float       *d_out,
    int          n_head,
    int          n_head_kv,
    int          head_dim,
    int          n_rel,
    int          n_extent,
    int          kv_cap,
    int          is_swa,
    int          pos);

// Device-pointer variant of `inkling2_attn_f32` (graph-capturable):
// reads `*d_pos` on device in both KV write and decode kernels.
void inkling2_attn_f32_dev(
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_r,
    const float *d_rel_bias,
    const float *d_sinks,
    const float *d_gate,
    void        *d_k_cache,
    void        *d_v_cache,
    float       *d_out,
    int          n_head,
    int          n_kv,
    int          head_dim,
    int          n_rel,
    int          n_extent,
    int          kv_cap,
    int          is_swa,
    const int   *d_pos);

void inkling2_attn_f32_dev_kv(
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_r,
    const float *d_rel_bias,
    const float *d_sinks,
    const float *d_gate,
    void        *d_k_cache,
    void        *d_v_cache,
    void        *d_k_scale,
    void        *d_v_scale,
    int          kv_type,
    float       *d_out,
    int          n_head,
    int          n_kv,
    int          head_dim,
    int          n_rel,
    int          n_extent,
    int          kv_cap,
    int          is_swa,
    const int   *d_pos);

// MoE router: sigmoid(gate_inp @ cur), optional bias for top-k selection only,
// normalized top-k weights scaled by `expert_weights_scale`.
void inkling2_router_top8_f32(
    const float *d_cur,
    const float *d_gate_inp,
    const float *d_exp_probs_b,
    int         *d_ids_out,
    float       *d_w_out,
    int          n_embd,
    int          n_expert,
    int          top_k,
    float        expert_weights_scale);

// Evaluate `n_hits` cache-hit MoE experts on GPU (NVFP4 or Q8_0), applying SiTU activation
// and accumulating w[i] * scale_down[i] * (W_down[i] @ act[i]) into `d_out`.
// `d_act_scratch` must hold at least `n_hits * ffn_dim` floats.
// When `n_hits == 0`, zeros `d_out[0..n_embd-1]`.
void inkling2_hit_experts_eval(
    int                exps_type,
    const float       *d_x,
    int                n_hits,
    const void *const *h_d_gu,
    const void *const *h_d_down,
    const float       *h_scale_gu,
    const float       *h_scale_down,
    const float       *h_w,
    float             *d_act_scratch,
    float             *d_out,
    int                n_embd,
    int                ffn_dim,
    float              situ_beta,
    float              situ_linear_beta);

// __dp4a Q8_1 variant of `inkling2_hit_experts_eval`:
// - `d_xq8` holds Q8_1-quantized `d_x` (`(n_embd / 32) * 36` bytes; if NULL, falls back to F32).
// - `d_act_scratch` holds at least `n_hits * ffn_dim` floats.
// - `d_act_q8_scratch` holds at least `n_hits * (ffn_dim / 32) * 36` bytes.
void inkling2_hit_experts_eval_q8_1(
    int                exps_type,
    const float       *d_x,
    const void        *d_xq8,
    int                n_hits,
    const void *const *h_d_gu,
    const void *const *h_d_down,
    const float       *h_scale_gu,
    const float       *h_scale_down,
    const float       *h_w,
    float             *d_act_scratch,
    void              *d_act_q8_scratch,
    float             *d_out,
    int                n_embd,
    int                ffn_dim,
    float              situ_beta,
    float              situ_linear_beta);

// Elementwise vector addition: d_out[i] = d_a[i] + d_b[i]. Safe in-place.
void inkling2_add_vec_f32(const float *d_a, const float *d_b, float *d_out, int n);

// Apply final logit softcapping (if softcap > 0) in-place on `d_logits[0..vocab_unpadded-1]`
// and compute device argmax into `*d_best_token`.
// `d_block_max` and `d_block_idx` must hold at least `(vocab_unpadded + 255) / 256` elements.
void inkling2_logit_softcap_argmax_f32(
    float *d_logits,
    float *d_block_max,
    int   *d_block_idx,
    int   *d_best_token,
    int    vocab_unpadded,
    float  softcap);

// -----------------------------------------------------------------------------
// Batched (`ncols`) shared-weight kernels for lockstep multi-token verification
// -----------------------------------------------------------------------------

// Batch Q8_1 quantization: quantizes `ncols` contiguous vectors of length `dim` (each padded to `dim` floats)
// into `ncols` contiguous Q8_1 rows of `(dim / 32) * 36` bytes each.
void inkling2_quantize_q8_1_ncols(const float *d_x, void *d_xq8, int dim, int ncols);

// Shared-weight multi-column Q8_0 MMVQ & F32 mat-vec (`d_xq8` has `ncols` rows, `d_y` has [ncols, out_dim]).
void inkling2_mat_vec_q8_0_q8_1_ncols(const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim, int ncols);
void inkling2_mat_vec_q8_0_q8_1_ncols_stream(const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim, int ncols, cudaStream_t stream);
void inkling2_mat_vec_q8_0_f32_ncols(const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim, int ncols);

// Shared-weight multi-column BF16 mat-vec (`d_x` has [ncols, in_dim], `d_y` has [ncols, out_dim]).
void inkling2_mat_vec_bf16_f32_ncols(const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim, int ncols);

// Batched depth attention residual across `ncols` columns.
// `h_states` holds `n_states` device pointers, each pointing to a [ncols, n_embd] buffer.
// `d_query` is [n_queries, n_embd] (same query weights for all columns).
// `d_out` is [n_queries, ncols, n_embd], so query `j`, column `c` is at `d_out + ((size_t)j * ncols + c) * n_embd`.
// `d_scratch` must hold at least `(size_t)ncols * (n_states + n_queries * n_states)` floats.
void inkling2_mix_blocks_f32_ncols(
    const float *const *h_states,
    int                 n_states,
    const float        *d_query,
    float              *d_out,
    float              *d_scratch,
    int                 n_embd,
    int                 n_queries,
    float               eps,
    int                 ncols);

// Batched loop control across `ncols` columns:
// `d_cur` is [ncols, n_embd], `d_msg` is [ncols, n_embd], `d_out` is [ncols, n_embd].
// `d_scratch` must hold at least `(size_t)ncols * (2 * n_embd + gate_rank)` floats.
void inkling2_loop_control_f32_ncols(
    const float *d_cur,
    const float *d_msg,
    const float *d_ctrl_down,
    const float *d_ctrl_gain,
    const float *d_ctrl_forget,
    float       *d_out,
    float       *d_scratch,
    int          n_embd,
    int          gate_rank,
    float        eps,
    int          ncols);

// Batched per-head L2 norm clipping across `ncols` columns (`d_x` and `d_y` are [ncols, n_heads * head_dim]).
// If `use_tau != 0`, `d_tau_arr` holds `ncols` floats `[tau_0, ..., tau_{ncols-1}]` on device; otherwise `1.0f`.
void inkling2_l2_clip_heads_f32_ncols(
    const float *d_x,
    const float *d_scale,
    float       *d_y,
    int          head_dim,
    int          n_heads,
    float        threshold,
    const float *d_tau_arr,
    int          use_tau,
    int          ncols);

// Sequential-across-columns causal short convolution step (`ncols <= 8`):
// `d_cur` and `d_out` are [ncols, n_channels].
// `d_dynamic` (if non-NULL) is [ncols, n_conv * n_heads].
// `d_state` is [n_channels, n_conv - 1], updated to state after column `ncols - 1`.
// If `d_state_snaps != NULL`, saves post-column `c` state at `d_state_snaps + (size_t)c * snap_col_stride + ch * (n_conv - 1)`.
void inkling2_shortconv_step_f32_ncols(
    const float *d_cur,
    const float *d_weight,
    const float *d_dynamic,
    float       *d_state,
    float       *d_state_snaps,
    size_t       snap_col_stride,
    float       *d_out,
    int          n_channels,
    int          n_conv,
    int          n_heads,
    int          ncols);

// Multi-column causal attention: stores K/V for columns `0..ncols-1` at `pos0 + c`,
// then attends causally for each column `c` up to key position `pos0 + c`.
// `d_q`, `d_gate`, `d_out` are [ncols, n_head * head_dim]; `d_k`, `d_v` are [ncols, n_kv * head_dim];
// `d_r` is [ncols, n_head * n_rel]; `d_sinks` is [ncols, n_head].
void inkling2_attn_f32_ncols(
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_r,
    const float *d_rel_bias,
    const float *d_sinks,
    const float *d_gate,
    void        *d_k_cache,
    void        *d_v_cache,
    float       *d_out,
    int          n_head,
    int          n_kv,
    int          head_dim,
    int          n_rel,
    int          n_extent,
    int          kv_cap,
    int          is_swa,
    int          pos0,
    int          ncols);

// Chunked prefill causal attention across arbitrary `ncols` tokens (attends before writing F16 KV cache
// so SWA ring wraparound never clobbers earlier columns in the chunk).
void inkling2_attn_prefill_f32(
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_r,
    const float *d_rel_bias,
    const float *d_sinks,
    const float *d_gate,
    void        *d_k_cache,
    void        *d_v_cache,
    float       *d_out,
    int          n_head,
    int          n_kv,
    int          head_dim,
    int          n_rel,
    int          n_extent,
    int          kv_cap,
    int          is_swa,
    int          pos0,
    int          ncols);

void inkling2_attn_prefill_f32_kv(
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_r,
    const float *d_rel_bias,
    const float *d_sinks,
    const float *d_gate,
    void        *d_k_cache,
    void        *d_v_cache,
    void        *d_k_scale,
    void        *d_v_scale,
    int          kv_type,
    float       *d_out,
    int          n_head,
    int          n_kv,
    int          head_dim,
    int          n_rel,
    int          n_extent,
    int          kv_cap,
    int          is_swa,
    int          pos0,
    int          ncols);

// Device-pointer variant of `inkling2_attn_f32_ncols` (graph-capturable):
// reads `*d_pos0` on device in both decode and KV write kernels.
void inkling2_attn_f32_ncols_dev(
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_r,
    const float *d_rel_bias,
    const float *d_sinks,
    const float *d_gate,
    void        *d_k_cache,
    void        *d_v_cache,
    float       *d_out,
    int          n_head,
    int          n_kv,
    int          head_dim,
    int          n_rel,
    int          n_extent,
    int          kv_cap,
    int          is_swa,
    const int   *d_pos0,
    int          ncols);

void inkling2_attn_f32_ncols_dev_kv(
    const float *d_q,
    const float *d_k,
    const float *d_v,
    const float *d_r,
    const float *d_rel_bias,
    const float *d_sinks,
    const float *d_gate,
    void        *d_k_cache,
    void        *d_v_cache,
    void        *d_k_scale,
    void        *d_v_scale,
    int          kv_type,
    float       *d_out,
    int          n_head,
    int          n_kv,
    int          head_dim,
    int          n_rel,
    int          n_extent,
    int          kv_cap,
    int          is_swa,
    const int   *d_pos0,
    int          ncols);

// Batched MoE router across `ncols` columns:
// `d_cur` is [ncols, n_embd]; `d_ids_out` is [ncols, top_k]; `d_w_out` is [ncols, top_k].
void inkling2_router_top8_f32_ncols(
    const float *d_cur,
    const float *d_gate_inp,
    const float *d_exp_probs_b,
    int         *d_ids_out,
    float       *d_w_out,
    int          n_embd,
    int          n_expert,
    int          top_k,
    float        expert_weights_scale,
    int          ncols);

// Deduplicated union-of-hits MoE evaluation across `ncols` columns (NVFP4 or Q8_0):
// - `d_x` is [ncols, n_embd], `d_xq8` is `ncols` Q8_1 rows of `(n_embd / 32) * 36` bytes.
// - `n_unique_hits` unique experts in cache (`0 <= n_unique_hits <= 64`).
// - `h_d_gu[u]`, `h_d_down[u]`, `h_scale_gu[u]`, `h_scale_down[u]` describe unique expert `u`.
// - `h_col_w` is row-major `[ncols, n_unique_hits]` (size `ncols * n_unique_hits`): routing weight of unique expert `u`
//   for column `c` (`0.0f` if column `c` did not hit/select expert `u`).
// - `h_col_mask[u]` has bit `c` set iff column `c` uses unique expert `u` (`uint32_t`).
// - `d_act_scratch` holds at least `n_active_pairs * ffn_dim` floats (or `64 * ffn_dim` floats).
// - `d_act_q8_scratch` holds at least `64 * (ffn_dim / 32) * 36` bytes.
// - `d_out` is [ncols, n_embd] (zeroed when a column has no hits, otherwise sum of hit contributions).
void inkling2_hit_experts_eval_q8_1_ncols(
    int                exps_type,
    const float       *d_x,
    const void        *d_xq8,
    int                n_unique_hits,
    const void *const *h_d_gu,
    const void *const *h_d_down,
    const float       *h_scale_gu,
    const float       *h_scale_down,
    const uint32_t    *h_col_mask,
    const float       *h_col_w,
    float             *d_act_scratch,
    void              *d_act_q8_scratch,
    float             *d_out,
    int                n_embd,
    int                ffn_dim,
    float              situ_beta,
    float              situ_linear_beta,
    int                ncols);

// Batched logit softcap (in-place on [ncols, vocab_unpadded]) + per-column argmax (`d_best_tokens[ncols]`).
// `d_block_max` and `d_block_idx` must hold at least `ncols * ((vocab_unpadded + 255) / 256)` elements.
void inkling2_logit_softcap_argmax_f32_ncols(
    float *d_logits,
    float *d_block_max,
    int   *d_block_idx,
    int   *d_best_tokens,
    int    vocab_unpadded,
    float  softcap,
    int    ncols);

// -----------------------------------------------------------------------------
// H80: Fused mix + optional residual pre-add + optional RMSNorm + optional Q8_1
// -----------------------------------------------------------------------------
// Computes depth-attention mix across `n_states` vectors (if `d_last_a != NULL`,
// state `n_states - 1` is `d_last_a + d_last_b` when `d_last_b != NULL`, else `d_last_a`;
// if `d_last_out != NULL`, writes that last state to `d_last_out`).
// If `h_norm_w != NULL`, applies RMSNorm with `h_norm_w[q]` per query `q` into `h_norm_out[q]`,
// and if `d_xq8 != NULL`, quantizes query `0`'s normed output into `d_xq8`.
// If `h_norm_w == NULL`, writes raw mixed vectors into `h_norm_out[0..n_queries-1]`.
void inkling2_mix_rmsnorm_q8_1_f32(
    const float *const *h_states,
    int                 n_states,
    const float        *d_last_a,
    const float        *d_last_b,
    float              *d_last_out,
    const float        *d_query,
    const float *const *h_norm_w,
    float *const       *h_norm_out,
    void               *d_xq8,
    int                 n_embd,
    int                 n_queries,
    float               eps);

void inkling2_mix_rmsnorm_q8_1_f32_ncols(
    const float *const *h_states,
    int                 n_states,
    const float        *d_last_a,
    const float        *d_last_b,
    float              *d_last_out,
    const float        *d_query,
    const float *const *h_norm_w,
    float *const       *h_norm_out,
    void               *d_xq8,
    int                 n_embd,
    int                 n_queries,
    float               eps,
    int                 ncols);

// -----------------------------------------------------------------------------
// H80: Fused MoE epilogue (GPU + optional CPU add -> post-ShortConv -> residual add)
// -----------------------------------------------------------------------------
void inkling2_moe_epilogue_f32(
    const float *d_moe_out,
    const float *d_cpu_out,
    const int   *d_has_cpu,
    const float *d_ffn_inp,
    const float *d_conv_w,
    float       *d_conv_state,
    float       *d_cur_out,
    int          n_embd,
    int          n_conv);

void inkling2_moe_epilogue_f32_ncols(
    const float *d_moe_out,
    const float *d_cpu_out,
    const int   *d_has_cpu,
    const float *d_ffn_inp,
    const float *d_conv_w,
    float       *d_conv_state,
    float       *d_state_snaps,
    size_t       snap_col_stride,
    float       *d_cur_out,
    int          n_embd,
    int          n_conv,
    int          ncols);

// Graph-capturable MoE dispatch with mapped-memory CPU doorbell (H73).
// Runs ring -> concurrent GPU hit eval -> wait & merge CPU misses into `d_moe_out`.
void inkling2_doorbell_moe_step(
    int                             visit,
    int                             phys_layer,
    int                             exps_type,
    int                             n_experts,
    int                             k_used,
    int                             ncols,
    int                             exact,
    int                             n_embd,
    int                             ffn_dim,
    float                           situ_beta,
    float                           situ_linear_beta,
    const inkling2_db_layer_pool_t *d_layer_pools,
    const int32_t                  *d_slot_of,
    const int32_t                  *d_topk_ids,
    const float                    *d_topk_w,
    const float                    *d_norm_x,
    const void                     *d_xq8,
    float                          *d_act_scratch,
    void                           *d_act_q8_scratch,
    float                          *d_moe_out,
    inkling2_doorbell_t            *d_bell,
    float                          *d_bell_x,
    const float                    *d_bell_out,
    uint32_t                       *d_seq_dev,
    inkling2_db_plan_t             *d_plan,
    uint64_t                        watchdog_ns);

#ifdef __cplusplus
}
#endif

#endif // INKLING2_GPU_H
