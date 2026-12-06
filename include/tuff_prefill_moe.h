#ifndef TUFF_PREFILL_MOE_H
#define TUFF_PREFILL_MOE_H
#include "tuff_prefill_gemm.h"
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct tuff_prefill_moe_ctx tuff_prefill_moe_ctx_t;

// Allocate temporary 2-bank ping-pong PCIe staging buffers + pair/act scratch for chunked prefill.
// Sized to fit safely inside available VRAM headroom (e.g. max_bank_bytes ~ 24-32 MiB per bank, 2 banks).
// Caller destroys immediately after prefill finishes so decode keeps 100% of VRAM.
tuff_prefill_moe_ctx_t* tuff_prefill_moe_ctx_create(
    int    max_S,
    int    k_used,
    int    max_experts,
    int    max_ffn_dim,
    size_t max_expert_total_bytes);

void tuff_prefill_moe_ctx_free(tuff_prefill_moe_ctx_t *ctx);

// Host/device descriptor for one MoE layer's experts.
typedef struct {
    int            n_experts;
    int            k_used;
    int            in_dim;
    int            ffn_dim;
    int            gu_type;       // GGML type for gate/up
    int            down_type;     // GGML type for down
    int            fused_gu;      // 1 = gate_up fused (Inkling-2), 0 = separate gate & up (Qwen3.6)
    size_t         gate_bytes;    // per-expert bytes of gate (or fused gate_up when fused_gu=1)
    size_t         up_bytes;      // per-expert bytes of up (0 when fused_gu=1)
    size_t         down_bytes;    // per-expert bytes of down
    tuff_moe_act_t act_mode;
    float          act_beta;
    float          act_linear_beta;
    // Per-expert tables of length `n_experts`:
    // If `d_gate[e] != NULL`, expert e is VRAM-resident (hit); else streamed from `h_gate[e]`, `h_up[e]`, `h_down[e]`.
    const void *const *d_gate;
    const void *const *d_up;      // NULL if fused_gu=1
    const void *const *d_down;
    const void *const *h_gate;
    const void *const *h_up;      // NULL if fused_gu=1
    const void *const *h_down;
    const float       *h_scale_gu;   // NULL if 1.0
    const float       *h_scale_down; // NULL if 1.0
    // Optional callback invoked on `compute_stream` right after each miss batch arrives in device staging banks.
    void (*on_miss_staged)(void *user, int exp_id, const void *d_gate, const void *d_up, const void *d_down, cudaStream_t stream);
    void  *on_miss_user;
} tuff_prefill_moe_layer_desc_t;

// Execute one full MoE layer over S tokens:
// 1. Groups `(token, rank)` by expert_id on host.
// 2. Runs all VRAM-resident hit experts immediately on `compute_stream`.
// 3. Streams all routed non-resident miss experts via 2-bank ping-pong pinned H2D on `copy_stream`
//    overlapped with `compute_stream` Tensor-Core GEMMs.
// Writes accumulated expert outputs to `d_out[S, in_dim]` (zeroes `d_out` first).
// Entries of h_topk_ids equal to -1 are skipped (used by the PF11 hybrid path
// for pairs routed to the CPU tail).  Returns 0 on success, -1 on error.
int tuff_prefill_moe_layer(
    tuff_prefill_moe_ctx_t              *ctx,
    const tuff_prefill_moe_layer_desc_t *desc,
    int                                  S,
    const int                           *h_topk_ids, // [S * k_used]
    const float                         *h_topk_w,   // [S * k_used]
    const float                         *d_x,        // [S, in_dim]
    float                               *d_out,      // [S, in_dim]
    cudaStream_t                         compute_stream);

#ifdef __cplusplus
}
#endif
#endif
