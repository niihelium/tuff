#ifndef TUFF_PREFILL_GEMM_H
#define TUFF_PREFILL_GEMM_H
#include <cuda_runtime.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Activation modes for grouped MoE gate+up GEMM
typedef enum {
    TUFF_MOE_ACT_SWIGLU = 0, // silu(gate) * up (Qwen3.6)
    TUFF_MOE_ACT_SITU   = 1  // beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta) (Inkling-2)
} tuff_moe_act_t;

// Dense FP16 Tensor-Core dequant-on-the-fly GEMM (FP32 accumulation):
// Computes Y[S, out_dim] = X[S, in_dim] @ W[out_dim, in_dim]^T.
// Supports GGML types: Q4_K(12), Q6_K(14), Q8_0(8), NVFP4(40), BF16(30), F32(0).
// If `add_to_y != 0`, accumulates `Y += X @ W^T`; otherwise overwrites `Y`.
void tuff_prefill_gemm_dense(
    int          w_type,
    const void  *d_w,
    const float *d_x,
    float       *d_y,
    int          S,
    int          in_dim,
    int          out_dim,
    int          add_to_y,
    cudaStream_t stream);

// Grouped MoE gate+up+act Tensor-Core GEMM over `n_active_exps` experts in one launch.
// For expert e in 0..n_active_exps-1:
//   - token range in sorted pair array is [d_exp_offs[e], d_exp_offs[e+1])
//   - pair p maps to input row `d_tok_idx[p]` in `d_x[S, in_dim]` and writes `d_act[p, ffn_dim]`
//   - if `fused_gu != 0`, `d_w_gate[e]` holds `[2 * ffn_dim, in_dim]` (gate rows 0..ffn_dim-1, up rows ffn_dim..2*ffn_dim-1)
//     and `d_w_up` is ignored; else `d_w_gate[e]` and `d_w_up[e]` are separate `[ffn_dim, in_dim]` matrices.
//   - `d_scale_gu` (may be NULL) holds per-expert scalar multiplier applied to gate & up pre-activation.
void tuff_prefill_gemm_moe_gu(
    int                 w_type,
    int                 fused_gu,
    tuff_moe_act_t      act_mode,
    float               act_beta,
    float               act_linear_beta,
    int                 n_active_exps,
    const void *const  *d_w_gate,
    const void *const  *d_w_up,
    const float        *d_scale_gu,
    const int          *d_exp_offs,
    const int          *d_tok_idx,
    const float        *d_x,
    float              *d_act,
    int                 in_dim,
    int                 ffn_dim,
    cudaStream_t        stream);

// Grouped MoE down Tensor-Core GEMM + weighted scatter-add into `d_out[S, out_dim]`.
// For pair p in [d_exp_offs[e], d_exp_offs[e+1]):
//   `d_out[d_tok_idx[p], :] += (d_pair_w[p] * (d_scale_down ? d_scale_down[e] : 1.0f)) * (d_act[p, :] @ W_down[e]^T)`.
// Caller must zero `d_out` before the first batch (hits) of a layer.
void tuff_prefill_gemm_moe_down(
    int                 w_type,
    int                 n_active_exps,
    const void *const  *d_w_down,
    const float        *d_scale_down,
    const int          *d_exp_offs,
    const int          *d_tok_idx,
    const float        *d_pair_w,
    const float        *d_act,
    float              *d_out,
    int                 ffn_dim,
    int                 out_dim,
    cudaStream_t        stream);

#ifdef __cplusplus
}
#endif
#endif
