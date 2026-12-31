#pragma once
#include "../runtime/model_spec.hpp"
#include "../../kernels_sm86_moe.cuh"

namespace leanlab {
namespace ops {

// Thin unified contract for the sm_86 grouped-MoE kernels.
//
// kernels_sm86_moe.cu compiles its hot kernels for the active MoESpec geometry;
// other models validate their MoESpec here before reusing the same launcher.
// TUFF_WIDE_T=0/1 (default-OFF) and the Q2_K 16-warp T>6 zero-spill
// specialization remain inside the proven kernels untouched.
inline constexpr bool moe_spec_supported(const MoESpec &spec) {
    return spec.n_embd == Q4_N_EMBD && spec.inter == Q4_INTER &&
           spec.n_experts == Q4_N_EXPERTS && spec.top_k == Q4_K_USED &&
           spec.max_verify_t == Q4_MAX_VERIFY_T &&
           spec.max_pf_chunk == Q4_PF_MAX_CHUNK;
}

// Forwarding overloads taking a MoESpec; return false if the compiled kernels
// do not match the requested MoE geometry.
inline bool moe_launch_grouped_hits(
    const MoESpec &spec,
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,
    const uint8_t *const *d_dn_ptrs,
    const uint32_t *d_tok_mask,
    const float *d_tok_w,
    const MoeQ81Block *d_x_q8,
    const float *d_x_f32,
    float *d_act,
    MoeQ81Block *d_act_q8,
    float *d_block_out,
    int n_uniq,
    int T,
    cudaStream_t stream
) {
    if (!moe_spec_supported(spec)) return false;
    ::leanlab::moe_launch_grouped_hits(
        desc, d_gu_ptrs, d_dn_ptrs, d_tok_mask, d_tok_w, d_x_q8, d_x_f32,
        d_act, d_act_q8, d_block_out, n_uniq, T, stream);
    return true;
}

inline bool moe_launch_grouped_hits_devn(
    const MoESpec &spec,
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,
    const uint8_t *const *d_dn_ptrs,
    const uint32_t *d_tok_mask,
    const float *d_tok_w,
    const MoeQ81Block *d_x_q8,
    const float *d_x_f32,
    float *d_act,
    MoeQ81Block *d_act_q8,
    float *d_block_out,
    const int *d_n_uniq,
    int T,
    cudaStream_t stream,
    int max_uniq = Q4_MAX_VERIFY_T * Q4_K_USED
) {
    if (!moe_spec_supported(spec)) return false;
    ::leanlab::moe_launch_grouped_hits_devn(
        desc, d_gu_ptrs, d_dn_ptrs, d_tok_mask, d_tok_w, d_x_q8, d_x_f32,
        d_act, d_act_q8, d_block_out, d_n_uniq, T, stream, max_uniq);
    return true;
}

} // namespace ops
} // namespace leanlab
