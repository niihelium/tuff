#pragma once
#include "../../pack_format.h"
#include <cuda_runtime.h>

namespace leanlab {
namespace ops {

// KV encodings used by the shared Split-K decode attention path.
enum class AttnKvMode : int {
    KV_INT8 = 0, // Q8_0 K + Q8_0 V (NC/LS scales)
    KV_K8V4 = 1, // Q8_0 K (NC) + Signed-FWHT-256 packed Q4 V (LS)
};

// Parameterized Split-K decode attention contract.
//
// head_dim / n_q_heads / n_kv_heads describe the cache geometry; n_splits == 0
// keeps the existing auto policy (TUFF_SPLIT_K_ATTN=1 default-ON, per-row split
// count capped at 16 and only for T <= Q4_MAX_VERIFY_T). n_splits > 0 requests
// an explicit split count, clamped to [1, 16] and forced to 1 above the verify
// window. The proven kernels remain k_qsa_attn_split_shared +
// k_qsa_attn_merge (or k_qsa_attn_row_shared when n == 1) with their existing
// <= 48 KB SMEM and zero-spill budgets.
struct AttnDecodeSpec {
    int head_dim;
    int n_q_heads;
    int n_kv_heads;
    int n_splits;
    AttnKvMode kv_mode;
};

inline constexpr AttnDecodeSpec qwen4_attn_decode_spec(AttnKvMode kv_mode, int n_splits = 0) {
    return AttnDecodeSpec{Q4_HEAD_DIM, Q4_N_HEADS, Q4_N_KV_HEADS, n_splits, kv_mode};
}

// Launch decode attention behind the parameterized contract. Returns false when
// the requested geometry is not the compiled QSA geometry (callers can then
// fall back to their model-specific path).
bool attn_decode_split_launch(
    const AttnDecodeSpec &spec,
    const void *k_cache,
    const void *v_cache,
    const float *q,
    const float *gate,
    const int *ids,
    int pos0,
    int T,
    int layer_id,
    float *attn_pre,
    const int *d_pos0,
    int max_n_ids,
    cudaStream_t stream);

} // namespace ops
} // namespace leanlab
