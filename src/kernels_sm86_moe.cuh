#pragma once
#include "pack_format.h"
#include <cuda_runtime.h>

namespace leanlab {

// Q8_1 activation block with exact FP32 scale & sum (40 B, 4-byte aligned, zero half overflow).
struct MoeQ81Block {
    float  d;
    float  s;       // exact FP32 sum of the 32 original float elements
    int8_t qs[32];
};
static_assert(sizeof(MoeQ81Block) == 40 && alignof(MoeQ81Block) == 4, "MoeQ81Block layout mismatch");

// Quantize X [T, in_dim] (T in 1..Q4_MAX_VERIFY_T) -> MoeQ81Block [T, in_dim/32]
void moe_launch_quant_q8_1(
    const float *d_x, MoeQ81Block *d_q8, int in_dim, int T, cudaStream_t stream);

// Launch fused [gate_r, up_r] + SiLU(g)*u, masked Q8_1 activation quantization,
// and deterministic weighted down accumulation into d_block_out [T * Q4_N_EMBD]
// for all unique hit experts of a verify window (T in 1..Q4_MAX_VERIFY_T).
// Supports QT_Q3_K, QT_Q2_K, QT_Q2_0, QT_IQ3_S, QT_IQ4_XS, QT_IQ4_NL (planar SoA)
// and QT_Q4_K, QT_Q5_K (raw 16B-aligned).
// When down_qtype consumes Q8_1 activations (Q3_K/Q2_K/Q2_0/IQ3_S/IQ4_XS/IQ4_NL/Q4_K),
// quantization is fused into the GU epilogue (32 rows/CTA) and d_act_q8 is written
// directly with no d_act round-trip; QT_Q5_K down keeps the FP32 d_act path.
void moe_launch_grouped_hits(
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,   // [n_uniq]
    const uint8_t *const *d_dn_ptrs,   // [n_uniq]
    const uint32_t       *d_tok_mask,  // [n_uniq], bit t set => token t uses expert
    const float          *d_tok_w,     // [n_uniq * T]
    const MoeQ81Block    *d_x_q8,      // [T * (Q4_N_EMBD/32)]
    const float          *d_x_f32,     // [T * Q4_N_EMBD] (fallback for Q4_K/Q5_K)
    float                *d_act,       // [n_uniq * T * Q4_INTER]
    MoeQ81Block          *d_act_q8,    // [n_uniq * T * (Q4_INTER/32)]
    float                *d_block_out, // [T * Q4_N_EMBD], ADDED INTO (deterministic)
    int                   n_uniq,
    int                   T,           // 1..Q4_MAX_VERIFY_T
    cudaStream_t          stream
);

// CUDA-graph-capturable variant of moe_launch_grouped_hits: reads active unique
// expert count from device/mapped pointer d_n_uniq while launching a fixed static
// grid sized by max_uniq (defaults to Q4_MAX_VERIFY_T * Q4_K_USED).
void moe_launch_grouped_hits_devn(
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,   // [max_uniq]
    const uint8_t *const *d_dn_ptrs,   // [max_uniq]
    const uint32_t       *d_tok_mask,  // [max_uniq], bit t set => token t uses expert
    const float          *d_tok_w,     // [max_uniq * T]
    const MoeQ81Block    *d_x_q8,      // [T * (Q4_N_EMBD/32)]
    const float          *d_x_f32,     // [T * Q4_N_EMBD] (fallback for Q4_K/Q5_K)
    float                *d_act,       // [max_uniq * T * Q4_INTER]
    MoeQ81Block          *d_act_q8,    // [max_uniq * T * (Q4_INTER/32)]
    float                *d_block_out, // [T * Q4_N_EMBD], ADDED INTO (deterministic)
    const int            *d_n_uniq,    // device/mapped active unique expert count
    int                   T,           // 1..Q4_MAX_VERIFY_T
    cudaStream_t          stream,
    int                   max_uniq = Q4_MAX_VERIFY_T * Q4_K_USED
);

// -----------------------------------------------------------------------------
// Chunked-prefill grouped MoE path (C tokens, expert-major over compact pair lists).
// Each active expert is visited ONCE per tile of <= moe_prefill_tile() assigned tokens.
// Metadata arrays are built on host grouped by hit expert:
//   task_ex[task] -> index in gu_ptrs/dn_ptrs; task_off/task_nt -> slice of pair list.
//   act/act_q8 are laid out by pair index (n_pairs rows), block_out is [C, Q4_N_EMBD] ADDED INTO.
// -----------------------------------------------------------------------------
inline constexpr int Q4_PF_MOE_TILE = 8;
inline constexpr int Q4_PF_MMA_TILE = 32; // tensor-core kernels (TUFF_PF_MOE_BIGTILE)

// Tile size to cut tasks with for this layer; pass it on to moe_launch_prefill_hits.
int moe_prefill_tile(const LayerExpDescGPU &desc);

void moe_launch_prefill_hits(
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,   // [n_uniq]
    const uint8_t *const *d_dn_ptrs,   // [n_uniq]
    const int *d_task_ex,              // [n_tasks]
    const int *d_task_off,             // [n_tasks]
    const int *d_task_nt,              // [n_tasks]
    const int *d_pair_tok,             // [n_pairs]
    const float *d_pair_w,             // [n_pairs]
    const MoeQ81Block *d_x_q8,         // [C * (Q4_N_EMBD/32)]
    const float *d_x_f32,              // [C * Q4_N_EMBD] (QT_Q4_K/QT_Q5_K GU path)
    float *d_act,                      // [n_pairs * Q4_INTER]
    MoeQ81Block *d_act_q8,             // [n_pairs * (Q4_INTER/32)]
    float *d_block_out,                // [C * Q4_N_EMBD], ADDED INTO
    int n_uniq,
    int n_tasks,
    int n_pairs,
    int C,
    int tile,                          // moe_prefill_tile(desc)
    cudaStream_t stream
);

} // namespace leanlab
