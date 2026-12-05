#ifndef INKLING2_CPU_EXPERT_H
#define INKLING2_CPU_EXPERT_H

#include <stdint.h>
#include <stddef.h>
#include "ggml_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inkling2_cpu_expert inkling2_cpu_expert_t;

// Create persistent worker thread pool for CPU-evaluated MoE misses.
// nthreads <= 0 uses default physical core count (8).
inkling2_cpu_expert_t* inkling2_cpu_expert_create(int nthreads, int dim, int ffn_dim);
void inkling2_cpu_expert_free(inkling2_cpu_expert_t *ce);
int  inkling2_cpu_expert_threads(const inkling2_cpu_expert_t *ce);

// Evaluate `n_miss` missed experts on CPU for a single token:
//   For each missed expert k in [0 .. n_miss-1]:
//     gate_up = (W_gate_up[k] @ x_host) * miss_scale_gu[k]
//     gate = gate_up[0 .. ffn_dim-1], up = gate_up[ffn_dim .. 2*ffn_dim-1]
//     act = situ(gate, up, situ_beta, situ_linear_beta)
//     down = (W_down[k] @ act) * miss_scale_down[k]
//     out_host += miss_weight[k] * down
// exps_type is GGML_TYPE_NVFP4 (layers 0..19) or GGML_TYPE_Q8_0 (layers 20..23).
// out_host[dim] is overwritten (zero-initialized when n_miss == 0).
void inkling2_cpu_expert_eval(
    inkling2_cpu_expert_t *ce,
    ggml_type_t            exps_type,
    int                    dim,
    int                    ffn_dim,
    float                  situ_beta,
    float                  situ_linear_beta,
    const float           *x_host,
    int                    n_miss,
    const void *const     *miss_gu,
    const void *const     *miss_down,
    const float           *miss_scale_gu,
    const float           *miss_scale_down,
    const float           *miss_weight,
    float                 *out_host);

// Evaluate `n_unique_miss` deduplicated missed experts across `ncols` tokens (columns):
//   col_mask[u] has bit c set iff column c uses unique expert u.
//   col_w[c * n_unique_miss + u] is the routing weight for column c, unique expert u.
//   out_host[c * dim .. (c + 1) * dim - 1] is overwritten (zero-initialized).
void inkling2_cpu_expert_eval_ncols(
    inkling2_cpu_expert_t *ce,
    ggml_type_t            exps_type,
    int                    dim,
    int                    ffn_dim,
    float                  situ_beta,
    float                  situ_linear_beta,
    const float           *x_host,        // [ncols, dim]
    int                    ncols,
    int                    n_unique_miss,
    const void *const     *miss_gu,       // [n_unique_miss]
    const void *const     *miss_down,     // [n_unique_miss]
    const float           *miss_scale_gu, // [n_unique_miss]
    const float           *miss_scale_down,// [n_unique_miss]
    const uint32_t        *col_mask,      // [n_unique_miss], bit c set iff col c uses expert u
    const float           *col_w,         // [ncols * n_unique_miss], row-major [c * n_unique_miss + u]
    float                 *out_host);     // [ncols, dim], zero-initialized

// Reference NVFP4 row dequantization matching ggml dequantize_row_nvfp4 bit-for-bit.
void inkling2_dequant_nvfp4_row(const void *src, float *dst, int n);

// Exact scalar matvec helpers for unit tests and TUFF_EXACT=1.
void inkling2_matvec_nvfp4_f32(const void *w, const float *x, float *y, int in_dim, int out_dim);
void inkling2_matvec_q8_0_f32(const void *w, const float *x, float *y, int in_dim, int out_dim);

#ifdef __cplusplus
}
#endif

#endif // INKLING2_CPU_EXPERT_H
