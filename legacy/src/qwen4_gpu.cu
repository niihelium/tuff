#include "qwen4_gpu.h"
#include "qwen4_qsa.cuh"
#include "cpu_ops.h"
#include "tuff_exact.h"
#include "tuff_prefill_gemm.h"
#include "tuff_prefill_moe.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// PF13: 512 -> 1024 MoE prefill chunk.  The full-batch residual/routing
// buffers (d_res_hc, d_cur, d_block_out, d_inject, d_sd/d_sdot, the router
// top-k arrays and the MoE hit metadata) stay sized for Q4_MAX_BATCH so that
// tuff_prefill_moe_layer() can run on the whole S=1024 batch.  Everything that
// only lives inside one Attention/GDN/PLE/Shared-Expert phase (d_xn,
// d_hc_gate, d_qfull/d_qkvz, d_ple_*, d_sg/d_su, ...) is micro-sliced to
// Q4_SUB_BATCH so its VRAM footprint stays at the old 256-token size.  At
// n_embd=2048, hc=4, ffn=512 this saves ~100 MiB versus allocating every
// scratch buffer for 512 tokens while still supporting Q4_MAX_BATCH=1024.
#define Q4_MAX_BATCH 1024
#define Q4_SUB_BATCH 256

static inline double q4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

#define Q4_CUDA_CHECK(call) do {                                                \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
        fprintf(stderr, "[qwen4_gpu CUDA ERROR] %s:%d: %s\n",                  \
                __FILE__, __LINE__, cudaGetErrorString(err__));                 \
        return NULL;                                                            \
    }                                                                           \
} while (0)

#define Q4_CUDA_CHECK_VOID(call) do {                                           \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
        fprintf(stderr, "[qwen4_gpu CUDA ERROR] %s:%d: %s\n",                  \
                __FILE__, __LINE__, cudaGetErrorString(err__));                 \
    }                                                                           \
} while (0)

// ============================================================================
// Device helpers & block structs
// ============================================================================

typedef struct {
    uint16_t d;
    int8_t   qs[QK8_0];
} q4_blk_q8_0;

typedef struct {
    float  d;
    int8_t qs[QK8_0];
} q4_blk_q8_1;

__device__ __forceinline__ float d_fp16(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

__device__ __forceinline__ float d_bf16(uint16_t u) {
    return __uint_as_float(((uint32_t)u) << 16);
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ int load_i32_unaligned(const void *p) {
    int v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const void *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ void q5k_sc_min_dev(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__device__ __forceinline__ void q4k_sc_min_dev(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// ============================================================================
// Activation Q8_1 quantization + GEMV kernels (warp-per-row)
// ============================================================================

__global__ void k_quantize_q8_1(const float * __restrict__ x, q4_blk_q8_1 * __restrict__ out, int in_dim) {
    int b = blockIdx.x * blockDim.y + threadIdx.y;
    int nb = in_dim >> 5;
    if (b >= nb) return;
    int lane = threadIdx.x; // 0..31
    float v = x[(b << 5) + lane];
    float amax = fabsf(v);
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
    }
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    out[b].qs[lane] = (int8_t)q;
    if (lane == 0) out[b].d = d;
}

__device__ __forceinline__ int q4_load_i32_2b(const void *p) {
    const uint16_t *h = (const uint16_t *)p;
    return (int)((uint32_t)h[0] | ((uint32_t)h[1] << 16));
}

__global__ void k_gemv_q8_0_f32(
    const uint8_t * __restrict__ W,
    const float * __restrict__ x,
    float * __restrict__ y,
    int in_dim,
    int n_rows
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int nb = in_dim >> 5;
    size_t row_bytes = (size_t)nb * sizeof(block_q8_0);
    const uint8_t *row = W + (size_t)warp_id * row_bytes;
    const float4 *x4 = (const float4 *)x;

    // 4 sub-warps of 8 threads each: each thread handles 4 int8 weights + float4 per block
    int sub = lane >> 3; // 0..3
    int seg = lane & 7;  // 0..7

    float sum = 0.0f;
    for (int b_idx = sub; b_idx < nb; b_idx += 4) {
        const block_q8_0 *b = (const block_q8_0 *)(row + (size_t)b_idx * sizeof(block_q8_0));
        float d = d_fp16(b->d);
        int w4 = q4_load_i32_2b(b->qs + (seg << 2));
        float4 xf = x4[(b_idx << 3) + seg];
        float w0 = (float)(int8_t)(w4 & 0xff);
        float w1 = (float)(int8_t)((w4 >> 8) & 0xff);
        float w2 = (float)(int8_t)((w4 >> 16) & 0xff);
        float w3 = (float)(int8_t)((w4 >> 24) & 0xff);
        sum += d * (w0 * xf.x + w1 * xf.y + w2 * xf.z + w3 * xf.w);
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp_id] = sum;
}

__global__ void k_gemv_q8_0_q8_1(
    const uint8_t * __restrict__ W,
    const q4_blk_q8_1 * __restrict__ x,
    float * __restrict__ y,
    int in_dim,
    int n_rows
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int nb = in_dim >> 5;
    size_t row_bytes = (size_t)nb * sizeof(block_q8_0);
    const uint8_t *row = W + (size_t)warp_id * row_bytes;

    // 4 sub-warps of 8 threads each: each thread handles 4 int8 weights + q8_1 per block
    int sub = lane >> 3; // 0..3
    int seg = lane & 7;  // 0..7

    float sum = 0.0f;
    for (int b_idx = sub; b_idx < nb; b_idx += 4) {
        const block_q8_0 *b = (const block_q8_0 *)(row + (size_t)b_idx * sizeof(block_q8_0));
        float dw = d_fp16(b->d);
        int w4 = q4_load_i32_2b(b->qs + (seg << 2));
        const q4_blk_q8_1 *xb = x + b_idx;
        int x4 = ((const int *)xb->qs)[seg];
        int dot = __dp4a(w4, x4, 0);
        sum += dw * xb->d * (float)dot;
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp_id] = sum;
}

__global__ void k_gemv_q8_0_q8_1_gateup_swiglu(
    const uint8_t * __restrict__ W_gate,
    const uint8_t * __restrict__ W_up,
    const q4_blk_q8_1 * __restrict__ x,
    float * __restrict__ out,
    int in_dim,
    int n_rows
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int nb = in_dim >> 5;
    size_t row_bytes = (size_t)nb * sizeof(block_q8_0);
    const uint8_t *row_g = W_gate + (size_t)warp_id * row_bytes;
    const uint8_t *row_u = W_up   + (size_t)warp_id * row_bytes;

    int sub = lane >> 3; // 0..3
    int seg = lane & 7;  // 0..7

    float sum_g = 0.0f;
    float sum_u = 0.0f;
    for (int b_idx = sub; b_idx < nb; b_idx += 4) {
        const q4_blk_q8_1 *xb = x + b_idx;
        int x4 = ((const int *)xb->qs)[seg];
        float xd = xb->d;

        const block_q8_0 *bg = (const block_q8_0 *)(row_g + (size_t)b_idx * sizeof(block_q8_0));
        float dwg = d_fp16(bg->d);
        int wg4 = q4_load_i32_2b(bg->qs + (seg << 2));
        sum_g += dwg * xd * (float)__dp4a(wg4, x4, 0);

        const block_q8_0 *bu = (const block_q8_0 *)(row_u + (size_t)b_idx * sizeof(block_q8_0));
        float dwu = d_fp16(bu->d);
        int wu4 = q4_load_i32_2b(bu->qs + (seg << 2));
        sum_u += dwu * xd * (float)__dp4a(wu4, x4, 0);
    }
    sum_g = warp_sum(sum_g);
    sum_u = warp_sum(sum_u);
    if (lane == 0) out[warp_id] = d_silu(sum_g) * sum_u;
}
__global__ void k_gemv_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int in_dim, int n_rows) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    const float4 *row4 = (const float4 *)(W + (size_t)warp_id * in_dim);
    const float4 *x4 = (const float4 *)x;
    int n4 = in_dim >> 2;
    float sum = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        float4 wv = row4[i];
        float4 xv = x4[i];
        sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp_id] = sum;
}
__global__ void k_gemv_bf16(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int in_dim, int n_rows) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    const uint2 *row2 = (const uint2 *)(W + (size_t)warp_id * in_dim);
    const float4 *x4 = (const float4 *)x;
    int n4 = in_dim >> 2;
    float sum = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uint2 w2 = row2[i];
        float4 xv = x4[i];
        sum += d_bf16((uint16_t)(w2.x & 0xffffU)) * xv.x
             + d_bf16((uint16_t)(w2.x >> 16))     * xv.y
             + d_bf16((uint16_t)(w2.y & 0xffffU)) * xv.z
             + d_bf16((uint16_t)(w2.y >> 16))     * xv.w;
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp_id] = sum;
}
__global__ void k_gemv_f16(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int in_dim, int n_rows) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    const uint2 *row2 = (const uint2 *)(W + (size_t)warp_id * in_dim);
    const float4 *x4 = (const float4 *)x;
    int n4 = in_dim >> 2;
    float sum = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uint2 w2 = row2[i];
        float4 xv = x4[i];
        sum += d_fp16((uint16_t)(w2.x & 0xffffU)) * xv.x
             + d_fp16((uint16_t)(w2.x >> 16))     * xv.y
             + d_fp16((uint16_t)(w2.y & 0xffffU)) * xv.z
             + d_fp16((uint16_t)(w2.y >> 16))     * xv.w;
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp_id] = sum;
}
__global__ void k_gemv_q6_K(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int in_dim, int n_rows) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int nb = in_dim / QK_K;
    size_t row_bytes = (size_t)nb * sizeof(block_q6_K);
    const uint8_t *row = W + (size_t)warp_id * row_bytes;

    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q6_K *b = (const block_q6_K *)(row + (size_t)b_idx * sizeof(block_q6_K));
        float d = d_fp16(b->d);
        const float *xp = x + b_idx * QK_K;
        // 2 halves of 128; lane 0..31 handles l = lane in each 32-step
        for (int n = 0; n < QK_K; n += 128) {
            const uint8_t *ql = b->ql + (n >> 1);
            const uint8_t *qh = b->qh + (n >> 2);
            const int8_t *sc = b->scales + (n >> 4);
            int l = lane;
            int is = l >> 4;
            int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            sum += d * (
                (float)sc[is + 0] * (float)q1 * xp[n + l + 0] +
                (float)sc[is + 2] * (float)q2 * xp[n + l + 32] +
                (float)sc[is + 4] * (float)q3 * xp[n + l + 64] +
                (float)sc[is + 6] * (float)q4 * xp[n + l + 96]
            );
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp_id] = sum;
}

__global__ void k_gemv_q6_K_q8_1(
    const uint8_t * __restrict__ W,
    const q4_blk_q8_1 * __restrict__ x,
    float * __restrict__ y,
    int in_dim,
    int n_rows
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int nb = in_dim / QK_K;
    size_t row_bytes = (size_t)nb * sizeof(block_q6_K);
    const uint8_t *row = W + (size_t)warp_id * row_bytes;

    // 2 sub-warps of 16 threads each; within each sub-warp:
    //   n   = (lane & 8) ? 128 : 0  (which 128-element half of QK_K=256)
    //   seg = lane & 7              (which 4-element chunk of a 32-element group)
    int sub = lane >> 4;
    int n   = (lane & 8) ? 128 : 0;
    int seg = lane & 7;
    int is  = seg >> 2;
    int xb_off = (lane & 8) >> 1;

    float sum = 0.0f;
    for (int b_idx = sub; b_idx < nb; b_idx += 2) {
        const block_q6_K *b = (const block_q6_K *)(row + (size_t)b_idx * sizeof(block_q6_K));
        float d = d_fp16(b->d);
        const uint8_t *ql = b->ql + (n >> 1);
        const uint8_t *qh = b->qh + (n >> 2);
        const int8_t  *sc = b->scales + (n >> 4);

        int ql_0 = q4_load_i32_2b(ql + (seg << 2));
        int ql_1 = q4_load_i32_2b(ql + 32 + (seg << 2));
        int qh_0 = q4_load_i32_2b(qh + (seg << 2));

        int q1_4 = __vsubss4(( ql_0       & 0x0F0F0F0F) | ((qh_0 << 4) & 0x30303030), 0x20202020);
        int q2_4 = __vsubss4(( ql_1       & 0x0F0F0F0F) | ((qh_0 << 2) & 0x30303030), 0x20202020);
        int q3_4 = __vsubss4(((ql_0 >> 4) & 0x0F0F0F0F) | ( qh_0       & 0x30303030), 0x20202020);
        int q4_4 = __vsubss4(((ql_1 >> 4) & 0x0F0F0F0F) | ((qh_0 >> 2) & 0x30303030), 0x20202020);

        const q4_blk_q8_1 *xb = x + (b_idx << 3) + xb_off;
        int x4_0 = ((const int *)xb[0].qs)[seg];
        int x4_1 = ((const int *)xb[1].qs)[seg];
        int x4_2 = ((const int *)xb[2].qs)[seg];
        int x4_3 = ((const int *)xb[3].qs)[seg];

        float bsum =
            xb[0].d * (float)(sc[is + 0] * __dp4a(q1_4, x4_0, 0)) +
            xb[1].d * (float)(sc[is + 2] * __dp4a(q2_4, x4_1, 0)) +
            xb[2].d * (float)(sc[is + 4] * __dp4a(q3_4, x4_2, 0)) +
            xb[3].d * (float)(sc[is + 6] * __dp4a(q4_4, x4_3, 0));
        sum += d * bsum;
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp_id] = sum;
}

template <int N_TOK>
__global__ void k_gemv_q8_0_f32_batch(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int stride_x,
    int stride_y
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int nb = in_dim >> 5;
    size_t row_bytes = (size_t)nb * sizeof(block_q8_0);
    const uint8_t *row = W + (size_t)warp_id * row_bytes;
    int sub = lane >> 3;
    int seg = lane & 7;

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = sub; b_idx < nb; b_idx += 4) {
        const block_q8_0 *b = (const block_q8_0 *)(row + (size_t)b_idx * sizeof(block_q8_0));
        float d = d_fp16(b->d);
        int w4 = q4_load_i32_2b(b->qs + (seg << 2));
        float w0 = d * (float)(int8_t)(w4 & 0xff);
        float w1 = d * (float)(int8_t)((w4 >> 8) & 0xff);
        float w2 = d * (float)(int8_t)((w4 >> 16) & 0xff);
        float w3 = d * (float)(int8_t)((w4 >> 24) & 0xff);
        int xoff = (b_idx << 3) + seg;
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            float4 xf = ((const float4 *)(X + (size_t)t * stride_x))[xoff];
            sum[t] += w0 * xf.x + w1 * xf.y + w2 * xf.z + w3 * xf.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = warp_sum(sum[t]);
        if (lane == 0) Y[(size_t)t * stride_y + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_f32_batch(
    const float * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int stride_x,
    int stride_y
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    const float4 *row4 = (const float4 *)(W + (size_t)warp_id * in_dim);
    int n4 = in_dim >> 2;
    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        float4 wv = row4[i];
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            float4 xv = ((const float4 *)(X + (size_t)t * stride_x))[i];
            sum[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = warp_sum(sum[t]);
        if (lane == 0) Y[(size_t)t * stride_y + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_bf16_batch(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int stride_x,
    int stride_y
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    const uint2 *row2 = (const uint2 *)(W + (size_t)warp_id * in_dim);
    int n4 = in_dim >> 2;
    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uint2 w2 = row2[i];
        float w0 = d_bf16((uint16_t)(w2.x & 0xffffU));
        float w1 = d_bf16((uint16_t)(w2.x >> 16));
        float w2f = d_bf16((uint16_t)(w2.y & 0xffffU));
        float w3 = d_bf16((uint16_t)(w2.y >> 16));
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            float4 xv = ((const float4 *)(X + (size_t)t * stride_x))[i];
            sum[t] += w0 * xv.x + w1 * xv.y + w2f * xv.z + w3 * xv.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = warp_sum(sum[t]);
        if (lane == 0) Y[(size_t)t * stride_y + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_f16_batch(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int stride_x,
    int stride_y
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    const uint2 *row2 = (const uint2 *)(W + (size_t)warp_id * in_dim);
    int n4 = in_dim >> 2;
    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uint2 w2 = row2[i];
        float w0 = d_fp16((uint16_t)(w2.x & 0xffffU));
        float w1 = d_fp16((uint16_t)(w2.x >> 16));
        float w2f = d_fp16((uint16_t)(w2.y & 0xffffU));
        float w3 = d_fp16((uint16_t)(w2.y >> 16));
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            float4 xv = ((const float4 *)(X + (size_t)t * stride_x))[i];
            sum[t] += w0 * xv.x + w1 * xv.y + w2f * xv.z + w3 * xv.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = warp_sum(sum[t]);
        if (lane == 0) Y[(size_t)t * stride_y + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_q6_K_batch(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int stride_x,
    int stride_y
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int nb = in_dim / QK_K;
    size_t row_bytes = (size_t)nb * sizeof(block_q6_K);
    const uint8_t *row = W + (size_t)warp_id * row_bytes;

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q6_K *b = (const block_q6_K *)(row + (size_t)b_idx * sizeof(block_q6_K));
        float d = d_fp16(b->d);
        for (int n = 0; n < QK_K; n += 128) {
            const uint8_t *ql = b->ql + (n >> 1);
            const uint8_t *qh = b->qh + (n >> 2);
            const int8_t *sc = b->scales + (n >> 4);
            int l = lane;
            int is = l >> 4;
            float w1 = d * (float)sc[is + 0] * (float)((int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
            float w2 = d * (float)sc[is + 2] * (float)((int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
            float w3 = d * (float)sc[is + 4] * (float)((int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            float w4 = d * (float)sc[is + 6] * (float)((int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            int xbase = b_idx * QK_K + n + l;
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const float *xp = X + (size_t)t * stride_x + xbase;
                sum[t] += w1 * xp[0] + w2 * xp[32] + w3 * xp[64] + w4 * xp[96];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = warp_sum(sum[t]);
        if (lane == 0) Y[(size_t)t * stride_y + warp_id] = sum[t];
    }
}

// ============================================================================
// Batched GPU MoE Kernels (supports Q4_K, Q5_K, Q6_K, Q8_0 per layer)
// ============================================================================

__device__ __forceinline__ float d_dot_q4k(const uint8_t *row, const float *x, int in_dim, int lane) {
    int nb = in_dim / QK_K;
    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q4_K *b = (const block_q4_K *)(row + (size_t)b_idx * sizeof(block_q4_K));
        float d = d_fp16(b->d), min = d_fp16(b->dmin);
        const float *xp = x + b_idx * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, mn1, sc2, mn2;
            q4k_sc_min_dev(is + 0, b->scales, &sc1, &mn1);
            q4k_sc_min_dev(is + 1, b->scales, &sc2, &mn2);
            float d1 = d * sc1, m1 = min * mn1;
            float d2 = d * sc2, m2 = min * mn2;
            const uint8_t *q = b->qs + (j >> 1);
            sum += (d1 * (float)(q[lane] & 0xF) - m1) * xp[j + lane]
                 + (d2 * (float)(q[lane] >> 4)  - m2) * xp[j + 32 + lane];
            is += 2;
        }
    }
    return sum;
}

__device__ __forceinline__ float d_dot_q5k(const uint8_t *row, const float *x, int in_dim, int lane) {
    int nb = in_dim / QK_K;
    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q5_K *b = (const block_q5_K *)(row + (size_t)b_idx * sizeof(block_q5_K));
        float d = d_fp16(b->d), min = d_fp16(b->dmin);
        const float *xp = x + b_idx * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        const uint8_t *ql = b->qs;
        const uint8_t *qh = b->qh;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, mn1, sc2, mn2;
            q5k_sc_min_dev(is + 0, b->scales, &sc1, &mn1);
            q5k_sc_min_dev(is + 1, b->scales, &sc2, &mn2);
            float d1 = d * sc1, m1 = min * mn1;
            float d2 = d * sc2, m2 = min * mn2;
            float w1 = d1 * (float)((ql[lane] & 0xF) + ((qh[lane] & u1) ? 16 : 0)) - m1;
            float w2 = d2 * (float)((ql[lane] >> 4)  + ((qh[lane] & u2) ? 16 : 0)) - m2;
            sum += w1 * xp[j + lane] + w2 * xp[j + 32 + lane];
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return sum;
}

__device__ __forceinline__ float d_dot_q6k(const uint8_t *row, const float *x, int in_dim, int lane) {
    int nb = in_dim / QK_K;
    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q6_K *b = (const block_q6_K *)(row + (size_t)b_idx * sizeof(block_q6_K));
        float d = d_fp16(b->d);
        const float *xp = x + b_idx * QK_K;
        for (int n = 0; n < QK_K; n += 128) {
            const uint8_t *ql = b->ql + (n >> 1);
            const uint8_t *qh = b->qh + (n >> 2);
            const int8_t *sc = b->scales + (n >> 4);
            int is = lane >> 4;
            int8_t q1 = (int8_t)((ql[lane] & 0xF) | (((qh[lane] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[lane + 32] & 0xF) | (((qh[lane] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[lane] >> 4) | (((qh[lane] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3) << 4)) - 32;
            sum += d * (
                (float)sc[is + 0] * (float)q1 * xp[n + lane + 0] +
                (float)sc[is + 2] * (float)q2 * xp[n + lane + 32] +
                (float)sc[is + 4] * (float)q3 * xp[n + lane + 64] +
                (float)sc[is + 6] * (float)q4 * xp[n + lane + 96]
            );
        }
    }
    return sum;
}

__device__ __forceinline__ void d_q3k_unpack_scales(const uint8_t *sc12, int8_t out[16]) {
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    aux[0] = (uint32_t)sc12[0]  | ((uint32_t)sc12[1]  << 8) | ((uint32_t)sc12[2]  << 16) | ((uint32_t)sc12[3]  << 24);
    aux[1] = (uint32_t)sc12[4]  | ((uint32_t)sc12[5]  << 8) | ((uint32_t)sc12[6]  << 16) | ((uint32_t)sc12[7]  << 24);
    aux[2] = (uint32_t)sc12[8]  | ((uint32_t)sc12[9]  << 8) | ((uint32_t)sc12[10] << 16) | ((uint32_t)sc12[11] << 24);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t *s = (const int8_t *)aux;
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = s[i];
}

__device__ __forceinline__ float d_dot_q2k(const uint8_t *row, const float *x, int in_dim, int lane) {
    int nb = in_dim / QK_K;
    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q2_K *b = (const block_q2_K *)(row + (size_t)b_idx * sizeof(block_q2_K));
        float d = d_fp16(b->d), min = d_fp16(b->dmin);
        const float *xp = x + b_idx * QK_K;
        const uint8_t *q = b->qs;
        int is = 0;
        for (int half = 0; half < 2; ++half) {
            const uint8_t *qh = q + half * 32;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = b->scales[is + ((lane >> 4) & 1)];
                is += 2;
                float dl = d * (float)(sc & 0xF);
                float ml = min * (float)(sc >> 4);
                int qv = (qh[lane] >> (2 * j)) & 3;
                sum += (dl * (float)qv - ml) * xp[half * 128 + j * 32 + lane];
            }
        }
    }
    return sum;
}

__device__ __forceinline__ float d_dot_q3k(const uint8_t *row, const float *x, int in_dim, int lane) {
    int nb = in_dim / QK_K;
    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q3_K *b = (const block_q3_K *)(row + (size_t)b_idx * sizeof(block_q3_K));
        float d = d_fp16(b->d);
        const float *xp = x + b_idx * QK_K;
        int8_t scales[16];
        d_q3k_unpack_scales(b->scales, scales);
        const uint8_t *q = b->qs;
        const uint8_t *hm = b->hmask;
        uint8_t m = 1;
        for (int half = 0; half < 2; ++half) {
            const uint8_t *qh = q + half * 32;
            for (int j = 0; j < 4; ++j) {
                int pos = half * 128 + j * 32 + lane;
                int qv = (int)((qh[lane] >> (2 * j)) & 3) - ((hm[lane] & m) ? 0 : 4);
                int s_idx = half * 8 + j * 2 + (lane >> 4);
                float w = d * (float)(scales[s_idx] - 32) * (float)qv;
                sum += w * xp[pos];
                m = (uint8_t)(m << 1);
            }
        }
    }
    return sum;
}

__device__ __forceinline__ float d_dot_q2_0(const uint8_t *row, const float *x, int in_dim, int lane) {
    int nb = in_dim / QK2_0;
    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q2_0 *b = (const block_q2_0 *)(row + (size_t)b_idx * sizeof(block_q2_0));
        float d = d_fp16(b->d);
        const float *xp = x + b_idx * QK2_0;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int idx = lane + k * 32;
            int qv = (b->qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
            sum += ((float)qv - 1.0f) * d * xp[idx];
        }
    }
    return sum;
}

__device__ __forceinline__ float d_dot_quant_row(const uint8_t *row, int type, const float *x, int in_dim, int lane) {
    if (type == GGML_TYPE_Q4_K) return d_dot_q4k(row, x, in_dim, lane);
    if (type == GGML_TYPE_Q5_K) return d_dot_q5k(row, x, in_dim, lane);
    if (type == GGML_TYPE_Q6_K) return d_dot_q6k(row, x, in_dim, lane);
    if (type == GGML_TYPE_Q2_0) return d_dot_q2_0(row, x, in_dim, lane);
    if (type == GGML_TYPE_Q2_K) return d_dot_q2k(row, x, in_dim, lane);
    if (type == GGML_TYPE_Q3_K) return d_dot_q3k(row, x, in_dim, lane);
    return 0.0f;
}

// ============================================================================
// H53: Shared-memory Q8_1 staging + vectorized DP4A kernels for Q3_K / Q2_K
// (covers 37/41 gate/up and 39/41 down layers in GSQ-RCO Q3_K)
// ============================================================================

__device__ __forceinline__ void d_smem_quant_q8_1_f32(
    const float * __restrict__ x,
    int8_t *sq,
    float *sd,
    float *ssum16, // optional (may be NULL if only Q3_K)
    int in_dim,
    int tid,
    int nthreads
) {
    // Each warp cooperatively handles one 32-element block at a time (or 2x 16-elem half-sums).
    int nblk = in_dim >> 5;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int nwarps = nthreads >> 5;
    for (int b = warp_id; b < nblk; b += nwarps) {
        int i = (b << 5) + lane;
        float v = x[i];
        float av = fabsf(v);
        for (int mask = 16; mask > 0; mask >>= 1) {
            av = fmaxf(av, __shfl_xor_sync(0xffffffff, av, mask));
        }
        float d = av / 127.0f;
        float id = (av > 0.0f) ? (127.0f / av) : 0.0f;
        int q = __float2int_rn(v * id);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        sq[i] = (int8_t)q;
        if (lane == 0) sd[b] = d;
        if (ssum16) {
            float sv = v;
            for (int mask = 8; mask > 0; mask >>= 1) {
                sv += __shfl_xor_sync(0xffffffff, sv, mask);
            }
            if ((lane & 15) == 0) ssum16[(b << 1) + (lane >> 4)] = sv;
        }
    }
}

__device__ __forceinline__ float d_dot_q3k_q8(
    const uint8_t *row,
    const int8_t *sq,
    const float *sd,
    int in_dim,
    int lane
) {
    int nb = in_dim >> 8; // / 256
    int j = lane >> 3;    // 0..3
    int g = lane & 7;     // 0..7
    int idx = g << 2;     // 0,4,8,12,16,20,24,28
    uint32_t shift_q = (uint32_t)(2 * j);
    int s_off_g = (j << 1) + (idx >> 4);
    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q3_K *b = (const block_q3_K *)(row + (size_t)b_idx * sizeof(block_q3_K));
        float d = d_fp16(b->d);
        int8_t scales[16];
        d_q3k_unpack_scales(b->scales, scales);
        uint32_t h4 = load_u32_unaligned(b->hmask + idx);
        int base_x = (b_idx << 8);
        int base_d = (b_idx << 3);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t q4 = load_u32_unaligned(b->qs + half * 32 + idx);
            uint32_t bit_m = 1u << (half * 4 + j);
            int q0 = (int)((q4 >> (0  + shift_q)) & 3u) - (((h4 >> 0)  & bit_m) ? 0 : 4);
            int q1 = (int)((q4 >> (8  + shift_q)) & 3u) - (((h4 >> 8)  & bit_m) ? 0 : 4);
            int q2 = (int)((q4 >> (16 + shift_q)) & 3u) - (((h4 >> 16) & bit_m) ? 0 : 4);
            int q3 = (int)((q4 >> (24 + shift_q)) & 3u) - (((h4 >> 24) & bit_m) ? 0 : 4);
            int qp = (int)((uint32_t)(uint8_t)q0 |
                           ((uint32_t)(uint8_t)q1 << 8) |
                           ((uint32_t)(uint8_t)q2 << 16) |
                           ((uint32_t)(uint8_t)q3 << 24));
            int x_pos = base_x + half * 128 + j * 32 + idx;
            int x4 = load_i32_unaligned(sq + x_pos);
            int dot = __dp4a(qp, x4, 0);
            int s_idx = half * 8 + s_off_g;
            sum += d * (float)(scales[s_idx] - 32) * sd[base_d + half * 4 + j] * (float)dot;
        }
    }
    return sum;
}

__device__ __forceinline__ float d_dot_q2k_q8(
    const uint8_t *row,
    const int8_t *sq,
    const float *sd,
    const float *ssum16,
    int in_dim,
    int lane
) {
    int nb = in_dim >> 8; // / 256
    int j = lane >> 3;    // 0..3
    int g = lane & 7;     // 0..7
    int idx = g << 2;     // 0,4,8,12,16,20,24,28
    uint32_t shift_q = (uint32_t)(2 * j);
    int s_off_g = (j << 1) + (idx >> 4);
    int is_first_in_16 = ((g & 3) == 0);
    float sum = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q2_K *b = (const block_q2_K *)(row + (size_t)b_idx * sizeof(block_q2_K));
        float d = d_fp16(b->d);
        float dmin = d_fp16(b->dmin);
        int base_x = (b_idx << 8);
        int base_d = (b_idx << 3);
        int base_s16 = (b_idx << 4);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t q4 = load_u32_unaligned(b->qs + half * 32 + idx);
            uint32_t q0 = (q4 >> (0  + shift_q)) & 3u;
            uint32_t q1 = (q4 >> (8  + shift_q)) & 3u;
            uint32_t q2 = (q4 >> (16 + shift_q)) & 3u;
            uint32_t q3 = (q4 >> (24 + shift_q)) & 3u;
            int qp = (int)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
            int x_pos = base_x + half * 128 + j * 32 + idx;
            int x4 = load_i32_unaligned(sq + x_pos);
            int dot = __dp4a(qp, x4, 0);
            int s_idx = half * 8 + s_off_g;
            uint8_t sc = b->scales[s_idx];
            float dl = d * (float)(sc & 0xF);
            sum += dl * sd[base_d + half * 4 + j] * (float)dot;
            if (is_first_in_16) {
                float ml = dmin * (float)(sc >> 4);
                sum -= ml * ssum16[base_s16 + s_idx];
            }
        }
    }
    return sum;
}

__device__ __forceinline__ int d_h53_dp4a_type_ok(int type) {
    return (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q2_K);
}

__device__ __forceinline__ float d_dot_h53_q8(
    const uint8_t *row, int type,
    const int8_t *sq, const float *sd, const float *ssum16,
    int in_dim, int lane
) {
    if (type == GGML_TYPE_Q3_K) return d_dot_q3k_q8(row, sq, sd, in_dim, lane);
    if (type == GGML_TYPE_Q2_K) return d_dot_q2k_q8(row, sq, sd, ssum16, in_dim, lane);
    return 0.0f;
}

// H53 v2: single-pass global Q8_1+sum16 quantization helper (launched ONCE per layer,
// NOT redundantly inside every MoE block!), plus pure-copy smem staging in the MoE kernels.
// Buffer layout per row of `in_dim` floats (in_dim multiple of 256):
//   int8_t  q[in_dim]
//   float   d[in_dim / 32]
//   float   s16[in_dim / 16]

// One warp per 32-element block; grid = (n_rows * (in_dim / 32) + 7) / 8, block = 256 (8 warps)
__global__ void k_h53_quant_q8_s16(
    const float * __restrict__ x,
    int8_t * __restrict__ out_q,
    float * __restrict__ out_d,
    float * __restrict__ out_s16,
    int in_dim,
    int n_rows
) {
    int nblk_row = in_dim >> 5;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_blks = n_rows * nblk_row;
    if (warp_global >= total_blks) return;
    int row = warp_global / nblk_row;
    int b = warp_global % nblk_row;
    int i = row * in_dim + (b << 5) + lane;
    float v = x[i];
    float av = fabsf(v);
    for (int mask = 16; mask > 0; mask >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xffffffff, av, mask));
    }
    float d = av / 127.0f;
    float id = (av > 0.0f) ? (127.0f / av) : 0.0f;
    int q = __float2int_rn(v * id);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    out_q[i] = (int8_t)q;
    if (lane == 0) out_d[row * nblk_row + b] = d;
    if (out_s16) {
        float sv = v;
        for (int mask = 8; mask > 0; mask >>= 1) {
            sv += __shfl_xor_sync(0xffffffff, sv, mask);
        }
        if ((lane & 15) == 0) out_s16[row * (in_dim >> 4) + (b << 1) + (lane >> 4)] = sv;
    }
}

// 2D grid: dim3((inter + 7) / 8, n_hits), block = 256 (reads pre-quantized q8_1+sum16 from L2/smem!)
__global__ void k_moe_gateup_swiglu_h53(
    const uint8_t * __restrict__ d_gate_pool,
    const uint8_t * __restrict__ d_up_pool,
    const int * __restrict__ slots,
    const float * __restrict__ x,
    const int8_t * __restrict__ x_q,
    const float * __restrict__ x_d,
    const float * __restrict__ x_s16,
    float * __restrict__ act_out,
    size_t gate_slot_bytes,
    size_t up_slot_bytes,
    size_t g_row_bytes,
    size_t u_row_bytes,
    int gtype,
    int utype,
    int in_dim,
    int inter
) {
    __shared__ int8_t sq[2048];
    __shared__ float  sd[64];
    __shared__ float  ssum16[128];

    const int n_i32 = in_dim >> 2;
    const int32_t *src_q4 = (const int32_t *)x_q;
    int32_t *dst_q4 = (int32_t *)sq;
    for (int i = threadIdx.x; i < n_i32; i += blockDim.x) dst_q4[i] = src_q4[i];
    int nblk = in_dim >> 5;
    if (threadIdx.x < nblk) sd[threadIdx.x] = x_d[threadIdx.x];
    int ns16 = in_dim >> 4;
    if ((gtype == GGML_TYPE_Q2_K || utype == GGML_TYPE_Q2_K) && threadIdx.x < ns16) {
        ssum16[threadIdx.x] = x_s16[threadIdx.x];
    }
    __syncthreads();

    int k = blockIdx.y;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = (blockIdx.x << 3) + warp_in_blk;
    if (r >= inter) return;

    int slot = slots[k];
    const uint8_t *gw = d_gate_pool + (size_t)slot * gate_slot_bytes + (size_t)r * g_row_bytes;
    const uint8_t *uw = d_up_pool   + (size_t)slot * up_slot_bytes   + (size_t)r * u_row_bytes;

    float sg_p = d_h53_dp4a_type_ok(gtype) ? d_dot_h53_q8(gw, gtype, sq, sd, ssum16, in_dim, lane)
                                           : d_dot_quant_row(gw, gtype, x, in_dim, lane);
    float su_p = d_h53_dp4a_type_ok(utype) ? d_dot_h53_q8(uw, utype, sq, sd, ssum16, in_dim, lane)
                                           : d_dot_quant_row(uw, utype, x, in_dim, lane);
    float sg = warp_sum(sg_p);
    float su = warp_sum(su_p);
    if (lane == 0) {
        act_out[(size_t)k * inter + r] = d_silu(sg) * su;
    }
}

// 1D grid: (n_embd + 7) / 8, block = 256; reads pre-quantized act_q8 directly from L2 (zero redundant quant!)
__global__ void k_moe_down_accum_h53(
    const uint8_t * __restrict__ d_down_pool,
    const int * __restrict__ slots,
    const float * __restrict__ weights,
    const int8_t * __restrict__ act_q,
    const float * __restrict__ act_d,
    const float * __restrict__ act_s16,
    float * __restrict__ block_out,
    size_t down_slot_bytes,
    size_t d_row_bytes,
    int dtype,
    int inter,
    int n_embd,
    int n_hits
) {
    int r = (blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= n_embd) return;

    int nblk_k = inter >> 5;
    int ns16_k = inter >> 4;
    float total = 0.0f;
    for (int k = 0; k < n_hits; ++k) {
        const uint8_t *dw = d_down_pool + (size_t)slots[k] * down_slot_bytes + (size_t)r * d_row_bytes;
        float sp = d_dot_h53_q8(
            dw, dtype,
            act_q + (size_t)k * inter,
            act_d + (size_t)k * nblk_k,
            act_s16 + (size_t)k * ns16_k,
            inter, lane
        );
        float sum = warp_sum(sp);
        if (lane == 0) total += weights[k] * sum;
    }
    if (lane == 0) block_out[r] += total;
}

// Batch H53 v2: 2D grid dim3((inter + 7) / 8, n_hits_total), reads pre-quantized x_q8 per tok
__global__ void k_moe_gateup_swiglu_batch_h53(
    const uint8_t * __restrict__ d_gate_pool,
    const uint8_t * __restrict__ d_up_pool,
    const int * __restrict__ slots,
    const int * __restrict__ hit_tok,
    const float * __restrict__ x_batch,
    const int8_t * __restrict__ x_q_batch,
    const float * __restrict__ x_d_batch,
    const float * __restrict__ x_s16_batch,
    float * __restrict__ act_all,
    size_t gate_slot_bytes,
    size_t up_slot_bytes,
    size_t g_row_bytes,
    size_t u_row_bytes,
    int gtype,
    int utype,
    int in_dim,
    int inter
) {
    __shared__ int8_t sq[2048];
    __shared__ float  sd[64];
    __shared__ float  ssum16[128];

    int k = blockIdx.y;
    int tok = hit_tok[k];
    int nblk = in_dim >> 5;
    int ns16 = in_dim >> 4;
    const int32_t *src_q4 = (const int32_t *)(x_q_batch + (size_t)tok * in_dim);
    int32_t *dst_q4 = (int32_t *)sq;
    int n_i32 = in_dim >> 2;
    for (int i = threadIdx.x; i < n_i32; i += blockDim.x) dst_q4[i] = src_q4[i];
    if (threadIdx.x < nblk) sd[threadIdx.x] = x_d_batch[(size_t)tok * nblk + threadIdx.x];
    if ((gtype == GGML_TYPE_Q2_K || utype == GGML_TYPE_Q2_K) && threadIdx.x < ns16) {
        ssum16[threadIdx.x] = x_s16_batch[(size_t)tok * ns16 + threadIdx.x];
    }
    __syncthreads();

    int r = (blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= inter) return;

    int slot = slots[k];
    const float *x = x_batch + (size_t)tok * in_dim;
    const uint8_t *gw = d_gate_pool + (size_t)slot * gate_slot_bytes + (size_t)r * g_row_bytes;
    const uint8_t *uw = d_up_pool   + (size_t)slot * up_slot_bytes   + (size_t)r * u_row_bytes;

    float sg_p = d_h53_dp4a_type_ok(gtype) ? d_dot_h53_q8(gw, gtype, sq, sd, ssum16, in_dim, lane)
                                           : d_dot_quant_row(gw, gtype, x, in_dim, lane);
    float su_p = d_h53_dp4a_type_ok(utype) ? d_dot_h53_q8(uw, utype, sq, sd, ssum16, in_dim, lane)
                                           : d_dot_quant_row(uw, utype, x, in_dim, lane);
    float sg = warp_sum(sg_p);
    float su = warp_sum(su_p);
    if (lane == 0) act_all[(size_t)k * inter + r] = d_silu(sg) * su;
}

// Batch H53 v2 down accum: grid dim3((n_embd + 7) / 8, n_tok), reads pre-quantized act_q8 from L2!
__global__ void k_moe_down_accum_batch_h53(
    const uint8_t * __restrict__ d_down_pool,
    const int * __restrict__ slots,
    const int * __restrict__ hit_tok,
    const float * __restrict__ weights,
    const int8_t * __restrict__ act_q,
    const float * __restrict__ act_d,
    const float * __restrict__ act_s16,
    float * __restrict__ block_out_batch,
    size_t down_slot_bytes,
    size_t d_row_bytes,
    int dtype,
    int inter,
    int n_embd,
    int n_hits_total
) {
    int r = (blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int tok = blockIdx.y;
    if (r >= n_embd) return;

    int nblk_k = inter >> 5;
    int ns16_k = inter >> 4;
    float total = 0.0f;
    for (int k = 0; k < n_hits_total; ++k) {
        if (hit_tok[k] != tok) continue;
        const uint8_t *dw = d_down_pool + (size_t)slots[k] * down_slot_bytes + (size_t)r * d_row_bytes;
        float sp = d_dot_h53_q8(
            dw, dtype,
            act_q + (size_t)k * inter,
            act_d + (size_t)k * nblk_k,
            act_s16 + (size_t)k * ns16_k,
            inter, lane
        );
        float sum = warp_sum(sp);
        if (lane == 0) total += weights[k] * sum;
    }
    if (lane == 0) block_out_batch[(size_t)tok * n_embd + r] += total;
}

__global__ void k_moe_gateup_swiglu(
    const uint8_t * __restrict__ d_gate_pool,
    const uint8_t * __restrict__ d_up_pool,
    const int * __restrict__ slots,
    const float * __restrict__ x,
    float * __restrict__ act_out, // [n_hits * inter]
    size_t gate_slot_bytes,
    size_t up_slot_bytes,
    size_t g_row_bytes,
    size_t u_row_bytes,
    int gtype,
    int utype,
    int in_dim,
    int inter,
    int n_hits
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= n_hits * inter) return;

    int k = warp_global / inter;
    int r = warp_global % inter;
    int slot = slots[k];

    const uint8_t *gw = d_gate_pool + (size_t)slot * gate_slot_bytes + (size_t)r * g_row_bytes;
    const uint8_t *uw = d_up_pool   + (size_t)slot * up_slot_bytes   + (size_t)r * u_row_bytes;

    float sg = warp_sum(d_dot_quant_row(gw, gtype, x, in_dim, lane));
    float su = warp_sum(d_dot_quant_row(uw, utype, x, in_dim, lane));
    if (lane == 0) {
        act_out[k * inter + r] = d_silu(sg) * su;
    }
}

__global__ void k_moe_down_accum(
    const uint8_t * __restrict__ d_down_pool,
    const int * __restrict__ slots,
    const float * __restrict__ weights,
    const float * __restrict__ act_all, // [n_hits * inter]
    float * __restrict__ block_out,     // [n_embd], added into!
    size_t down_slot_bytes,
    size_t d_row_bytes,
    int dtype,
    int inter,
    int n_embd,
    int n_hits
) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (r >= n_embd) return;

    float total = 0.0f;
    for (int k = 0; k < n_hits; ++k) {
        const uint8_t *dw = d_down_pool + (size_t)slots[k] * down_slot_bytes + (size_t)r * d_row_bytes;
        const float *act = act_all + k * inter;
        float sum = warp_sum(d_dot_quant_row(dw, dtype, act, inter, lane));
        if (lane == 0) total += weights[k] * sum;
    }
    if (lane == 0) {
        block_out[r] += total;
    }
}

__global__ void k_moe_gateup_swiglu_batch(
    const uint8_t * __restrict__ d_gate_pool,
    const uint8_t * __restrict__ d_up_pool,
    const int * __restrict__ slots,
    const int * __restrict__ hit_tok,
    const float * __restrict__ x_batch,
    float * __restrict__ act_all,
    size_t gate_slot_bytes,
    size_t up_slot_bytes,
    size_t g_row_bytes,
    size_t u_row_bytes,
    int gtype,
    int utype,
    int in_dim,
    int inter,
    int n_hits_total
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int k = warp_id / inter;
    int r = warp_id % inter;
    if (k >= n_hits_total) return;

    int s = slots[k];
    int tok = hit_tok[k];
    const float *x = x_batch + (size_t)tok * in_dim;
    const uint8_t *gw = d_gate_pool + (size_t)s * gate_slot_bytes + (size_t)r * g_row_bytes;
    const uint8_t *uw = d_up_pool   + (size_t)s * up_slot_bytes   + (size_t)r * u_row_bytes;

    float sg = warp_sum(d_dot_quant_row(gw, gtype, x, in_dim, lane));
    float su = warp_sum(d_dot_quant_row(uw, utype, x, in_dim, lane));
    if (lane == 0) {
        act_all[(size_t)k * inter + r] = d_silu(sg) * su;
    }
}

__global__ void k_moe_down_accum_batch(
    const uint8_t * __restrict__ d_down_pool,
    const int * __restrict__ slots,
    const int * __restrict__ hit_tok,
    const float * __restrict__ weights,
    const float * __restrict__ act_all,
    float * __restrict__ block_out_batch,
    size_t down_slot_bytes,
    size_t d_row_bytes,
    int dtype,
    int inter,
    int n_embd,
    int n_hits_total
) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int tok = blockIdx.y;
    if (r >= n_embd) return;

    float total = 0.0f;
    for (int k = 0; k < n_hits_total; ++k) {
        if (hit_tok[k] != tok) continue;
        const uint8_t *dw = d_down_pool + (size_t)slots[k] * down_slot_bytes + (size_t)r * d_row_bytes;
        const float *act = act_all + (size_t)k * inter;
        float sum = warp_sum(d_dot_quant_row(dw, dtype, act, inter, lane));
        if (lane == 0) total += weights[k] * sum;
    }
    if (lane == 0) {
        block_out_batch[(size_t)tok * n_embd + r] += total;
    }
}

// ============================================================================
// Grouped-by-slot batched GPU MoE (P2)
//
// Each cached expert weight row is loaded from VRAM once per sub-tile of
// Q4_GROUP_T tokens, dequantized once into registers, and reused for every
// token in the sub-tile.  Per-token accumulation keeps exactly the same
// floating-point operation order as d_dot_quant_row(), so the grouped path is
// numerically identical to the per-token path (and can be toggled freely).
// ============================================================================

#define Q4_GROUP_T 8

// Accumulate NTOK dot products of one quantized weight row against NTOK
// activation vectors.  Weight blocks are decoded once; m <= NTOK valid tokens.
template <int QTYPE, int NTOK>
__device__ __forceinline__ void d_quant_tile_accum(
    const uint8_t * __restrict__ row,
    const float * const * __restrict__ xt,
    int in_dim,
    int lane,
    int m,
    float * __restrict__ sum
) {
    int nb = in_dim / QK_K;
    if constexpr (QTYPE == GGML_TYPE_Q4_K) {
        for (int b_idx = 0; b_idx < nb; ++b_idx) {
            const block_q4_K *b = (const block_q4_K *)(row + (size_t)b_idx * sizeof(block_q4_K));
            float d = d_fp16(b->d), min = d_fp16(b->dmin);
            int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc1, mn1, sc2, mn2;
                q4k_sc_min_dev(is + 0, b->scales, &sc1, &mn1);
                q4k_sc_min_dev(is + 1, b->scales, &sc2, &mn2);
                float d1 = d * sc1, m1 = min * mn1;
                float d2 = d * sc2, m2 = min * mn2;
                const uint8_t *q = b->qs + (j >> 1);
                float w1 = d1 * (float)(q[lane] & 0xF) - m1;
                float w2 = d2 * (float)(q[lane] >> 4)  - m2;
                #pragma unroll
                for (int t = 0; t < NTOK; ++t) {
                    if (t < m) {
                        const float *xp = xt[t] + b_idx * QK_K;
                        sum[t] += w1 * xp[j + lane] + w2 * xp[j + 32 + lane];
                    }
                }
                is += 2;
            }
        }
    } else if constexpr (QTYPE == GGML_TYPE_Q5_K) {
        for (int b_idx = 0; b_idx < nb; ++b_idx) {
            const block_q5_K *b = (const block_q5_K *)(row + (size_t)b_idx * sizeof(block_q5_K));
            float d = d_fp16(b->d), min = d_fp16(b->dmin);
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            const uint8_t *ql = b->qs;
            const uint8_t *qh = b->qh;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc1, mn1, sc2, mn2;
                q5k_sc_min_dev(is + 0, b->scales, &sc1, &mn1);
                q5k_sc_min_dev(is + 1, b->scales, &sc2, &mn2);
                float d1 = d * sc1, m1 = min * mn1;
                float d2 = d * sc2, m2 = min * mn2;
                float w1 = d1 * (float)((ql[lane] & 0xF) + ((qh[lane] & u1) ? 16 : 0)) - m1;
                float w2 = d2 * (float)((ql[lane] >> 4)  + ((qh[lane] & u2) ? 16 : 0)) - m2;
                #pragma unroll
                for (int t = 0; t < NTOK; ++t) {
                    if (t < m) {
                        const float *xp = xt[t] + b_idx * QK_K;
                        sum[t] += w1 * xp[j + lane] + w2 * xp[j + 32 + lane];
                    }
                }
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if constexpr (QTYPE == GGML_TYPE_Q6_K) {
        for (int b_idx = 0; b_idx < nb; ++b_idx) {
            const block_q6_K *b = (const block_q6_K *)(row + (size_t)b_idx * sizeof(block_q6_K));
            float d = d_fp16(b->d);
            for (int n = 0; n < QK_K; n += 128) {
                const uint8_t *ql = b->ql + (n >> 1);
                const uint8_t *qh = b->qh + (n >> 2);
                const int8_t *sc = b->scales + (n >> 4);
                int is = lane >> 4;
                int8_t q1 = (int8_t)((ql[lane] & 0xF) | (((qh[lane] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[lane + 32] & 0xF) | (((qh[lane] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[lane] >> 4) | (((qh[lane] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3) << 4)) - 32;
                #pragma unroll
                for (int t = 0; t < NTOK; ++t) {
                    if (t < m) {
                        const float *xp = xt[t] + b_idx * QK_K;
                        sum[t] += d * (
                            (float)sc[is + 0] * (float)q1 * xp[n + lane + 0] +
                            (float)sc[is + 2] * (float)q2 * xp[n + lane + 32] +
                            (float)sc[is + 4] * (float)q3 * xp[n + lane + 64] +
                            (float)sc[is + 6] * (float)q4 * xp[n + lane + 96]
                        );
                    }
                }
            }
        }
    } else if constexpr (QTYPE == GGML_TYPE_Q2_K) {
        for (int b_idx = 0; b_idx < nb; ++b_idx) {
            const block_q2_K *b = (const block_q2_K *)(row + (size_t)b_idx * sizeof(block_q2_K));
            float d = d_fp16(b->d), min = d_fp16(b->dmin);
            const uint8_t *q = b->qs;
            int is = 0;
            for (int half = 0; half < 2; ++half) {
                const uint8_t *qh = q + half * 32;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = b->scales[is + ((lane >> 4) & 1)];
                    is += 2;
                    float dl = d * (float)(sc & 0xF);
                    float ml = min * (float)(sc >> 4);
                    int qv = (qh[lane] >> (2 * j)) & 3;
                    float w = dl * (float)qv - ml;
                    int pos = half * 128 + j * 32 + lane;
                    #pragma unroll
                    for (int t = 0; t < NTOK; ++t) {
                        if (t < m) {
                            const float *xp = xt[t] + b_idx * QK_K;
                            sum[t] += w * xp[pos];
                        }
                    }
                }
            }
        }
    } else if constexpr (QTYPE == GGML_TYPE_Q3_K) {
        for (int b_idx = 0; b_idx < nb; ++b_idx) {
            const block_q3_K *b = (const block_q3_K *)(row + (size_t)b_idx * sizeof(block_q3_K));
            float d = d_fp16(b->d);
            int8_t scales[16];
            d_q3k_unpack_scales(b->scales, scales);
            const uint8_t *q = b->qs;
            const uint8_t *hm = b->hmask;
            uint8_t msk = 1;
            for (int half = 0; half < 2; ++half) {
                const uint8_t *qh = q + half * 32;
                for (int j = 0; j < 4; ++j) {
                    int pos = half * 128 + j * 32 + lane;
                    int qv = (int)((qh[lane] >> (2 * j)) & 3) - ((hm[lane] & msk) ? 0 : 4);
                    int s_idx = half * 8 + j * 2 + (lane >> 4);
                    float w = d * (float)(scales[s_idx] - 32) * (float)qv;
                    msk = (uint8_t)(msk << 1);
                    #pragma unroll
                    for (int t = 0; t < NTOK; ++t) {
                        if (t < m) {
                            const float *xp = xt[t] + b_idx * QK_K;
                            sum[t] += w * xp[pos];
                        }
                    }
                }
            }
        }
    } else if constexpr (QTYPE == GGML_TYPE_Q2_0) {
        int nb0 = in_dim / QK2_0;
        for (int b_idx = 0; b_idx < nb0; ++b_idx) {
            const block_q2_0 *b = (const block_q2_0 *)(row + (size_t)b_idx * sizeof(block_q2_0));
            float d = d_fp16(b->d);
            int idx0 = lane;
            int idx1 = lane + 32;
            int q0 = (b->qs[idx0 >> 2] >> ((idx0 & 3) * 2)) & 3;
            int q1 = (b->qs[idx1 >> 2] >> ((idx1 & 3) * 2)) & 3;
            float w0 = ((float)q0 - 1.0f) * d;
            float w1 = ((float)q1 - 1.0f) * d;
            #pragma unroll
            for (int t = 0; t < NTOK; ++t) {
                if (t < m) {
                    const float *xp = xt[t] + b_idx * QK2_0;
                    sum[t] += w0 * xp[idx0] + w1 * xp[idx1];
                }
            }
        }
    }
}

template <int GT, int UT, int NTOK>
__global__ void k_moe_gateup_swiglu_grouped(
    const uint8_t * __restrict__ d_gate_pool,
    const uint8_t * __restrict__ d_up_pool,
    const int * __restrict__ g_slot,
    const int * __restrict__ g_off,
    const int * __restrict__ g_len,
    const int * __restrict__ sorted_tok,
    const float * __restrict__ x_batch,
    float * __restrict__ act_out, // [n_hit_total * inter], in grouped order
    size_t gate_slot_bytes,
    size_t up_slot_bytes,
    size_t g_row_bytes,
    size_t u_row_bytes,
    int in_dim,
    int inter,
    int n_groups
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id / inter;
    int r = warp_id - g * inter;
    if (g >= n_groups) return;

    int slot = g_slot[g];
    int off = g_off[g];
    int len = g_len[g];
    const uint8_t *gw = d_gate_pool + (size_t)slot * gate_slot_bytes + (size_t)r * g_row_bytes;
    const uint8_t *uw = d_up_pool   + (size_t)slot * up_slot_bytes   + (size_t)r * u_row_bytes;

    for (int p = 0; p < len; p += NTOK) {
        int m = len - p;
        if (m > NTOK) m = NTOK;
        const float *xt[NTOK];
        #pragma unroll
        for (int t = 0; t < NTOK; ++t) {
            int tt = (t < m) ? t : (m - 1);
            xt[t] = x_batch + (size_t)sorted_tok[off + p + tt] * in_dim;
        }
        float sg[NTOK], su[NTOK];
        #pragma unroll
        for (int t = 0; t < NTOK; ++t) { sg[t] = 0.0f; su[t] = 0.0f; }

        d_quant_tile_accum<GT, NTOK>(gw, xt, in_dim, lane, m, sg);
        d_quant_tile_accum<UT, NTOK>(uw, xt, in_dim, lane, m, su);

        #pragma unroll
        for (int t = 0; t < NTOK; ++t) {
            if (t < m) {
                float a = warp_sum(sg[t]);
                float b = warp_sum(su[t]);
                if (lane == 0) {
                    act_out[(size_t)(off + p + t) * inter + r] = d_silu(a) * b;
                }
            }
        }
    }
}

template <int DT, int NTOK>
__global__ void k_moe_down_accum_grouped(
    const uint8_t * __restrict__ d_down_pool,
    const int * __restrict__ g_slot,
    const int * __restrict__ g_off,
    const int * __restrict__ g_len,
    const int * __restrict__ sorted_tok,
    const float * __restrict__ sorted_w,
    const int * __restrict__ sorted_orig,
    const float * __restrict__ act_all, // [n_hit_total * inter], in grouped order
    float * __restrict__ terms,         // [n_hit_total], in original hit order
    size_t down_slot_bytes,
    size_t d_row_bytes,
    int inter,
    int n_embd,
    int n_groups
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id / n_embd;
    int r = warp_id - g * n_embd;
    if (g >= n_groups) return;

    int slot = g_slot[g];
    int off = g_off[g];
    int len = g_len[g];
    const uint8_t *dw = d_down_pool + (size_t)slot * down_slot_bytes + (size_t)r * d_row_bytes;

    for (int p = 0; p < len; p += NTOK) {
        int m = len - p;
        if (m > NTOK) m = NTOK;
        const float *xt[NTOK];
        #pragma unroll
        for (int t = 0; t < NTOK; ++t) {
            int tt = (t < m) ? t : (m - 1);
            xt[t] = act_all + (size_t)(off + p + tt) * inter;
        }
        float s[NTOK];
        #pragma unroll
        for (int t = 0; t < NTOK; ++t) s[t] = 0.0f;

        d_quant_tile_accum<DT, NTOK>(dw, xt, inter, lane, m, s);

        #pragma unroll
        for (int t = 0; t < NTOK; ++t) {
            if (t < m) {
                float v = warp_sum(s[t]);
                if (lane == 0) {
                    int i = off + p + t;
                    atomicAdd(terms + (size_t)sorted_tok[i] * n_embd + r, sorted_w[i] * v);
                }
            }
        }
    }
}

// Fold the per-hit down terms back into block_out in the original hit order.
// This reproduces the exact left-to-right accumulation of
// k_moe_down_accum_batch even though the dot products were computed grouped.
__global__ void k_moe_down_finalize_grouped(
    const int * __restrict__ hit_tok,
    const float * __restrict__ terms,
    float * __restrict__ block_out,
    int n_embd,
    int n_hit_total
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (r >= n_embd) return;

    float total = 0.0f;
    for (int k = 0; k < n_hit_total; ++k) {
        if (hit_tok[k] == tok) total += terms[k];
    }
    atomicAdd(block_out + (size_t)tok * n_embd + r, total);
}

static inline int q4_grouped_type_ok(int type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K;
}

static inline int q4_grouped_pair_ok(int gtype, int utype) {
    if (!q4_grouped_type_ok(gtype) || !q4_grouped_type_ok(utype)) return 0;
    if (gtype == GGML_TYPE_Q2_0 || gtype == GGML_TYPE_Q2_K || gtype == GGML_TYPE_Q3_K)
        return gtype == utype;
    if (utype == GGML_TYPE_Q2_0 || utype == GGML_TYPE_Q2_K || utype == GGML_TYPE_Q3_K)
        return 0;   // no mixed new/old instantiations
    return 1;
}

static void launch_moe_gateup_swiglu_grouped(
    cudaStream_t stream,
    const uint8_t *d_gate_pool,
    const uint8_t *d_up_pool,
    const int *g_slot,
    const int *g_off,
    const int *g_len,
    const int *sorted_tok,
    const float *x_batch,
    float *act_out,
    size_t gate_slot_bytes,
    size_t up_slot_bytes,
    size_t g_row_bytes,
    size_t u_row_bytes,
    int gtype,
    int utype,
    int in_dim,
    int inter,
    int n_groups
) {
    int total_warps = n_groups * inter;
    dim3 grid((total_warps + 7) / 8);
#define Q4_GU_LAUNCH(GT, UT)                                                              \
    if (gtype == (GT) && utype == (UT)) {                                                 \
        k_moe_gateup_swiglu_grouped<GT, UT, Q4_GROUP_T><<<grid, 256, 0, stream>>>(        \
            d_gate_pool, d_up_pool, g_slot, g_off, g_len, sorted_tok, x_batch, act_out,   \
            gate_slot_bytes, up_slot_bytes, g_row_bytes, u_row_bytes,                     \
            in_dim, inter, n_groups);                                                     \
        return;                                                                           \
    }
    Q4_GU_LAUNCH(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q5_K, GGML_TYPE_Q4_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q6_K, GGML_TYPE_Q4_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q6_K, GGML_TYPE_Q5_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q6_K, GGML_TYPE_Q6_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q2_0, GGML_TYPE_Q2_0)
    Q4_GU_LAUNCH(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K)
    Q4_GU_LAUNCH(GGML_TYPE_Q3_K, GGML_TYPE_Q3_K)
#undef Q4_GU_LAUNCH
}

static void launch_moe_down_accum_grouped(
    cudaStream_t stream,
    const uint8_t *d_down_pool,
    const int *g_slot,
    const int *g_off,
    const int *g_len,
    const int *sorted_tok,
    const float *sorted_w,
    const int *sorted_orig,
    const float *act_all,
    float *terms,
    size_t down_slot_bytes,
    size_t d_row_bytes,
    int dtype,
    int inter,
    int n_embd,
    int n_groups
) {
    int total_warps = n_groups * n_embd;
    dim3 grid((total_warps + 7) / 8);
#define Q4_DN_LAUNCH(DT)                                                                  \
    if (dtype == (DT)) {                                                                  \
        k_moe_down_accum_grouped<DT, Q4_GROUP_T><<<grid, 256, 0, stream>>>(                \
            d_down_pool, g_slot, g_off, g_len, sorted_tok, sorted_w, sorted_orig,          \
            act_all, terms, down_slot_bytes, d_row_bytes, inter, n_embd, n_groups);        \
        return;                                                                            \
    }
    Q4_DN_LAUNCH(GGML_TYPE_Q4_K)
    Q4_DN_LAUNCH(GGML_TYPE_Q5_K)
    Q4_DN_LAUNCH(GGML_TYPE_Q6_K)
    Q4_DN_LAUNCH(GGML_TYPE_Q2_0)
    Q4_DN_LAUNCH(GGML_TYPE_Q2_K)
    Q4_DN_LAUNCH(GGML_TYPE_Q3_K)
#undef Q4_DN_LAUNCH
}

static int q4_group_hits(
    const int *hit_slots,
    const int *hit_tok,
    const float *hit_w,
    int n_hit,
    int *g_slot,
    int *g_off,
    int *g_len,
    int *sorted_tok,
    float *sorted_w,
    int *sorted_orig
) {
    enum { Q4_GROUP_CAP = 65536 }; // power of two, > 2 * Q4_MAX_BATCH * 16
    int hkey[Q4_GROUP_CAP];
    int hval[Q4_GROUP_CAP];
    for (int i = 0; i < Q4_GROUP_CAP; ++i) hkey[i] = -1;

    int n_groups = 0;
    for (int i = 0; i < n_hit; ++i) {
        int s = hit_slots[i];
        unsigned h = ((unsigned)s * 2654435761u) & (Q4_GROUP_CAP - 1);
        while (hkey[h] != -1 && hkey[h] != s) h = (h + 1) & (Q4_GROUP_CAP - 1);
        int g;
        if (hkey[h] == -1) {
            hkey[h] = s;
            g = hval[h] = n_groups++;
            g_slot[g] = s;
            g_len[g] = 0;
        } else {
            g = hval[h];
        }
        g_len[g]++;
    }

    int acc = 0;
    for (int g = 0; g < n_groups; ++g) {
        g_off[g] = acc;
        acc += g_len[g];
    }

    int cursor[Q4_MAX_BATCH * 16];
    for (int g = 0; g < n_groups; ++g) cursor[g] = g_off[g];

    for (int i = 0; i < n_hit; ++i) {
        int s = hit_slots[i];
        unsigned h = ((unsigned)s * 2654435761u) & (Q4_GROUP_CAP - 1);
        while (hkey[h] != -1 && hkey[h] != s) h = (h + 1) & (Q4_GROUP_CAP - 1);
        int g = hval[h];
        int pos = cursor[g]++;
        sorted_tok[pos] = hit_tok[i];
        sorted_w[pos] = hit_w[i];
        sorted_orig[pos] = i;
    }
    return n_groups;
}

__global__ void k_gemv_q5_K(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int in_dim, int n_rows) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    size_t row_bytes = (size_t)(in_dim / QK_K) * sizeof(block_q5_K);
    float sum = warp_sum(d_dot_q5k(W + (size_t)warp_id * row_bytes, x, in_dim, lane));
    if (lane == 0) y[warp_id] = sum;
}

__global__ void k_gemv_q4_K(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int in_dim, int n_rows) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    size_t row_bytes = (size_t)(in_dim / QK_K) * sizeof(block_q4_K);
    float sum = warp_sum(d_dot_q4k(W + (size_t)warp_id * row_bytes, x, in_dim, lane));
    if (lane == 0) y[warp_id] = sum;
}

template <int N_TOK>
__global__ void k_gemv_q5_K_batch(const uint8_t * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
                                  int in_dim, int n_rows, int stride_x, int stride_y) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    int nb = in_dim / QK_K;
    const uint8_t *row = W + (size_t)warp_id * (size_t)nb * sizeof(block_q5_K);
    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q5_K *b = (const block_q5_K *)(row + (size_t)b_idx * sizeof(block_q5_K));
        float d = d_fp16(b->d), min = d_fp16(b->dmin);
        int is = 0; uint8_t u1 = 1, u2 = 2;
        const uint8_t *ql = b->qs, *qh = b->qh;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, mn1, sc2, mn2;
            q5k_sc_min_dev(is + 0, b->scales, &sc1, &mn1);
            q5k_sc_min_dev(is + 1, b->scales, &sc2, &mn2);
            float w1 = (d * sc1) * (float)((ql[lane] & 0xF) + ((qh[lane] & u1) ? 16 : 0)) - (min * mn1);
            float w2 = (d * sc2) * (float)((ql[lane] >> 4)  + ((qh[lane] & u2) ? 16 : 0)) - (min * mn2);
            int xo = b_idx * QK_K + j + lane;
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const float *xp = X + (size_t)t * stride_x + xo;
                sum[t] += w1 * xp[0] + w2 * xp[32];
            }
            is += 2; ql += 32; u1 <<= 2; u2 <<= 2;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = warp_sum(sum[t]);
        if (lane == 0) Y[(size_t)t * stride_y + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_q4_K_batch(const uint8_t * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
                                  int in_dim, int n_rows, int stride_x, int stride_y) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    int nb = in_dim / QK_K;
    const uint8_t *row = W + (size_t)warp_id * (size_t)nb * sizeof(block_q4_K);
    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;
    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const block_q4_K *b = (const block_q4_K *)(row + (size_t)b_idx * sizeof(block_q4_K));
        float d = d_fp16(b->d), min = d_fp16(b->dmin);
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, mn1, sc2, mn2;
            q4k_sc_min_dev(is + 0, b->scales, &sc1, &mn1);
            q4k_sc_min_dev(is + 1, b->scales, &sc2, &mn2);
            const uint8_t *q = b->qs + (j >> 1);
            float w1 = (d * sc1) * (float)(q[lane] & 0xF) - (min * mn1);
            float w2 = (d * sc2) * (float)(q[lane] >> 4)  - (min * mn2);
            int xo = b_idx * QK_K + j + lane;
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const float *xp = X + (size_t)t * stride_x + xo;
                sum[t] += w1 * xp[0] + w2 * xp[32];
            }
            is += 2;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = warp_sum(sum[t]);
        if (lane == 0) Y[(size_t)t * stride_y + warp_id] = sum[t];
    }
}

// ============================================================================
// Trunk kernels: HyperConnections, PLE, GDN, Full GQA Attention, Router, Argmax
// ============================================================================

__global__ void k_hc_init(const float * __restrict__ inpL, float * __restrict__ res_hc, int n_embd, int hc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < hc * n_embd) {
        res_hc[idx] = inpL[idx % n_embd];
    }
}

// PF7: one launch for all tokens; same math as k_hc_init.
__global__ void k_hc_init_batch(const float * __restrict__ inpL, float * __restrict__ res_hc, int n_embd, int hc) {
    int t = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int hc_dim = hc * n_embd;
    if (idx < hc_dim) {
        res_hc[(size_t)t * hc_dim + idx] = inpL[(size_t)t * n_embd + (idx % n_embd)];
    }
}

// 4 blocks (1 per stream s=0..3), 256 threads/block
__global__ void k_hc_norm(const float * __restrict__ res_hc, const float * __restrict__ wn, float * __restrict__ xn, int n_embd, float eps) {
    int s = blockIdx.x;
    const float *x = res_hc + s * n_embd;
    const float *w = wn + s * n_embd;
    float *y = xn + s * n_embd;

    __shared__ float s_sum[256];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    s_sum[threadIdx.x] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] / (float)n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        y[i] = x[i] * inv * w[i];
    }
}

// PF7: 2D grid (hc streams, n_tok tokens); same math as k_hc_norm.
__global__ void k_hc_norm_batch(const float * __restrict__ res_hc, const float * __restrict__ wn, float * __restrict__ xn, int n_embd, int hc, float eps) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    int hc_dim = hc * n_embd;
    const float *x = res_hc + (size_t)t * hc_dim + s * n_embd;
    const float *w = wn + s * n_embd;
    float *y = xn + (size_t)t * hc_dim + s * n_embd;

    __shared__ float s_sum[256];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    s_sum[threadIdx.x] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] / (float)n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        y[i] = x[i] * inv * w[i];
    }
}

__global__ void k_hc_lo_inject(float * __restrict__ lo_inj, float * __restrict__ inject_out, int n_lo, int hc, float inv_hc, int has_inject) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_lo) {
        lo_inj[i] = d_silu(lo_inj[i] * inv_hc);
    } else if (has_inject && i < n_lo + hc) {
        inject_out[i - n_lo] = lo_inj[i] * inv_hc;
    }
}

// PF7: 2D grid (out_dim rows, n_tok tokens).  Reads the tightly-strided GEMM
// output (row stride = out_dim), writes the SiLU'd low-rank activations into a
// packed (row stride = n_lo) buffer and the inject values into d_inject.
__global__ void k_hc_lo_inject_batch(const float * __restrict__ lo_inj, float * __restrict__ lo_packed, float * __restrict__ inject_out, int out_dim, int n_lo, int hc, float inv_hc, int has_inject) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_dim) return;
    float v = lo_inj[(size_t)t * out_dim + i];
    if (i < n_lo) {
        lo_packed[(size_t)t * n_lo + i] = d_silu(v * inv_hc);
    } else if (has_inject && i < n_lo + hc) {
        inject_out[(size_t)t * 16 + (i - n_lo)] = v * inv_hc;
    }
}

__global__ void k_hc_gate_reduce(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ cur, int n_embd, int hc, float inv_hc) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        acc += xn[s * n_embd + j] * d_sigmoid(gate[s * n_embd + j]);
    }
    cur[j] = acc * inv_hc;
}

// PF7: 2D grid (n_embd columns, n_tok tokens); same math as k_hc_gate_reduce.
__global__ void k_hc_gate_reduce_batch(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ cur, int n_embd, int hc, float inv_hc) {
    int t = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    int hc_dim = hc * n_embd;
    const float *x = xn + (size_t)t * hc_dim;
    const float *g = gate + (size_t)t * hc_dim;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        acc += x[s * n_embd + j] * d_sigmoid(g[s * n_embd + j]);
    }
    cur[(size_t)t * n_embd + j] = acc * inv_hc;
}

__global__ void k_hc_combine(float * __restrict__ res_hc, const float * __restrict__ block_out, const float * __restrict__ inject, int n_embd, int hc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hc * n_embd) return;
    int s = idx / n_embd;
    int j = idx % n_embd;
    float w = 2.0f * d_sigmoid(inject[s]);
    res_hc[idx] += block_out[j] * w;
}

__global__ void k_hc_combine_batch(float * __restrict__ res_hc, const float * __restrict__ block_out, const float * __restrict__ inject, int n_embd, int hc) {
    int t = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int hc_dim = hc * n_embd;
    if (idx >= hc_dim) return;
    int s = idx / n_embd;
    int j = idx % n_embd;
    float w = 2.0f * d_sigmoid(inject[(size_t)t * 16 + s]);
    res_hc[(size_t)t * hc_dim + idx] += block_out[(size_t)t * n_embd + j] * w;
}

// Fused k_hc_combine + k_hc_norm: 4 blocks (1 per stream s=0..3), 256 threads/block
__global__ void k_hc_combine_norm(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ inject,
    const float * __restrict__ wn,
    float * __restrict__ xn,
    int n_embd,
    float eps
) {
    int s = blockIdx.x;
    float *x = res_hc + s * n_embd;
    const float *w = wn + s * n_embd;
    float *y = xn + s * n_embd;
    float scale = 2.0f * d_sigmoid(inject[s]);

    __shared__ float s_sum[256];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float v = x[i] + block_out[i] * scale;
        x[i] = v;
        ss += v * v;
    }
    s_sum[threadIdx.x] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] / (float)n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        y[i] = x[i] * inv * w[i];
    }
}

// PLE stage 1: key/query RMSNorm + dot + gate * val + norm_conv (4 blocks, 256 threads)
__global__ void k_ple_norm_gate(
    const float * __restrict__ key,
    const float * __restrict__ res_hc,
    const float * __restrict__ val,
    const float * __restrict__ wn_k,
    const float * __restrict__ wn_q,
    const float * __restrict__ wn_c,
    float * __restrict__ gated_out,
    float * __restrict__ norm_conv_out,
    int n_embd,
    float eps
) {
    int s = blockIdx.x;
    const float *ks = key + s * n_embd;
    const float *qs = res_hc + s * n_embd;
    const float *wk = wn_k + s * n_embd;
    const float *wq = wn_q + s * n_embd;
    const float *wc = wn_c + s * n_embd;

    __shared__ float s_k[256], s_q[256], s_dot[256], s_c[256];
    float sk = 0.0f, sq = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float vk = ks[j], vq = qs[j];
        sk += vk * vk;
        sq += vq * vq;
    }
    s_k[threadIdx.x] = sk;
    s_q[threadIdx.x] = sq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_k[threadIdx.x] += s_k[threadIdx.x + off];
            s_q[threadIdx.x] += s_q[threadIdx.x + off];
        }
        __syncthreads();
    }
    float inv_k = rsqrtf(s_k[0] / (float)n_embd + eps);
    float inv_q = rsqrtf(s_q[0] / (float)n_embd + eps);

    float dot = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float kn = ks[j] * inv_k * wk[j];
        float qn = qs[j] * inv_q * wq[j];
        dot += kn * qn;
    }
    s_dot[threadIdx.x] = dot;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_dot[threadIdx.x] += s_dot[threadIdx.x + off];
        __syncthreads();
    }
    float sc = s_dot[0] * rsqrtf((float)n_embd);
    float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    float g = d_sigmoid((sc >= 0.0f ? 1.0f : -1.0f) * mag);

    float sc_norm = 0.0f;
    float *gs = gated_out + s * n_embd;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float gv = val[j] * g;
        gs[j] = gv;
        sc_norm += gv * gv;
    }
    s_c[threadIdx.x] = sc_norm;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_c[threadIdx.x] += s_c[threadIdx.x + off];
        __syncthreads();
    }
    float inv_c = rsqrtf(s_c[0] / (float)n_embd + eps);
    float *nc = norm_conv_out + s * n_embd;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        nc[j] = gs[j] * inv_c * wc[j];
    }
}

// PF7: 2D grid (hc streams, n_tok tokens); same math as k_ple_norm_gate.
__global__ void k_ple_norm_gate_batch(
    const float * __restrict__ key,
    const float * __restrict__ res_hc,
    const float * __restrict__ val,
    const float * __restrict__ wn_k,
    const float * __restrict__ wn_q,
    const float * __restrict__ wn_c,
    float * __restrict__ gated_out,
    float * __restrict__ norm_conv_out,
    int n_embd,
    int hc,
    float eps
) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    int hc_dim = hc * n_embd;
    const float *ks = key + (size_t)t * hc_dim + s * n_embd;
    const float *qs = res_hc + (size_t)t * hc_dim + s * n_embd;
    const float *v = val + (size_t)t * n_embd;
    const float *wk = wn_k + s * n_embd;
    const float *wq = wn_q + s * n_embd;
    const float *wc = wn_c + s * n_embd;

    __shared__ float s_k[256], s_q[256], s_dot[256], s_c[256];
    float sk = 0.0f, sq = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float vk = ks[j], vq = qs[j];
        sk += vk * vk;
        sq += vq * vq;
    }
    s_k[threadIdx.x] = sk;
    s_q[threadIdx.x] = sq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_k[threadIdx.x] += s_k[threadIdx.x + off];
            s_q[threadIdx.x] += s_q[threadIdx.x + off];
        }
        __syncthreads();
    }
    float inv_k = rsqrtf(s_k[0] / (float)n_embd + eps);
    float inv_q = rsqrtf(s_q[0] / (float)n_embd + eps);

    float dot = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float kn = ks[j] * inv_k * wk[j];
        float qn = qs[j] * inv_q * wq[j];
        dot += kn * qn;
    }
    s_dot[threadIdx.x] = dot;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_dot[threadIdx.x] += s_dot[threadIdx.x + off];
        __syncthreads();
    }
    float sc = s_dot[0] * rsqrtf((float)n_embd);
    float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    float g = d_sigmoid((sc >= 0.0f ? 1.0f : -1.0f) * mag);

    float sc_norm = 0.0f;
    float *gs = gated_out + (size_t)t * hc_dim + s * n_embd;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float gv = v[j] * g;
        gs[j] = gv;
        sc_norm += gv * gv;
    }
    s_c[threadIdx.x] = sc_norm;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_c[threadIdx.x] += s_c[threadIdx.x + off];
        __syncthreads();
    }
    float inv_c = rsqrtf(s_c[0] / (float)n_embd + eps);
    float *nc = norm_conv_out + (size_t)t * hc_dim + s * n_embd;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        nc[j] = gs[j] * inv_c * wc[j];
    }
}

__global__ void k_ple_conv_add(
    const float * __restrict__ gated,
    const float * __restrict__ norm_conv,
    const uint16_t * __restrict__ cw16,
    int cw_type,
    float * __restrict__ ple_conv_hist,
    float * __restrict__ res_hc,
    int hc_dim,
    int kern,
    int dil,
    int hist
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float *ch = ple_conv_hist + (size_t)c * hist;
    float acc = 0.0f;
    const bool cw_bf16 = (cw_type == GGML_TYPE_BF16);
    for (int k = 0; k < kern - 1; ++k) {
        uint16_t w = cw16[(size_t)c * kern + k];
        acc += (cw_bf16 ? d_bf16(w) : d_fp16(w)) * ch[k * dil];
    }
    float cur_nc = norm_conv[c];
    {
        uint16_t w = cw16[(size_t)c * kern + (kern - 1)];
        acc += (cw_bf16 ? d_bf16(w) : d_fp16(w)) * cur_nc;
    }
    for (int k = 0; k < hist - 1; ++k) ch[k] = ch[k + 1];
    if (hist > 0) ch[hist - 1] = cur_nc;
    res_hc[c] += gated[c] + d_silu(acc);
}

// GDN Conv1d + SiLU (1 thread per channel, 8192 channels)
__global__ void k_gdn_conv_silu(
    const float * __restrict__ qkv_raw,
    const float * __restrict__ cw,
    float * __restrict__ conv_state,
    float * __restrict__ qkv_conv,
    int conv_ch,
    int kern,
    int hist
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_ch) return;
    float *ch = conv_state + (size_t)c * hist;
    float acc = 0.0f;
    for (int k = 0; k < hist; ++k) acc += cw[(size_t)c * kern + k] * ch[k];
    float xr = qkv_raw[c];
    acc += cw[(size_t)c * kern + hist] * xr;
    for (int k = 0; k < hist - 1; ++k) ch[k] = ch[k + 1];
    if (hist > 0) ch[hist - 1] = xr;
    qkv_conv[c] = d_silu(acc);
}

// GDN L2 norm on Q and K heads (2 * nk blocks = 32 blocks, 128 threads/block)
__global__ void k_gdn_l2_norm(float * __restrict__ qk, int hd, float eps) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    float v = qk[h * hd + d];
    __shared__ float s_sum[128];
    s_sum[d] = v * v;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) s_sum[d] += s_sum[d + off];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] + eps);
    qk[h * hd + d] = v * inv;
}

// GDN state update + gated RMSNorm: 32 blocks (1 per V-head), 128 threads/block (j = 0..127)
__global__ void k_gdn_state_update(
    const float * __restrict__ qc,
    const float * __restrict__ kc,
    const float * __restrict__ vc,
    const float * __restrict__ z_raw,
    const float * __restrict__ ba,
    const float * __restrict__ ssm_a,
    const float * __restrict__ dt_b,
    const float * __restrict__ sn_w,
    float * __restrict__ ssm_state_layer,
    float * __restrict__ out_v,
    int nk,
    int nv,
    int hd,
    float eps
) {
    int h = blockIdx.x;
    int j = threadIdx.x; // 0..127
    int kh = h % nk;

    __shared__ float s_k[128], s_q[128], s_oh[128];
    s_k[j] = kc[kh * hd + j];
    s_q[j] = qc[kh * hd + j] * rsqrtf((float)hd);
    __syncthreads();

    float beta = d_sigmoid(ba[h]);
    float alpha_sp = log1pf(expf(ba[nv + h] + dt_b[h]));
    float decay = expf(alpha_sp * ssm_a[h]);

    float *S = ssm_state_layer + (size_t)h * hd * hd;

    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < hd; ++i) {
        float s_ij = S[i * hd + j] * decay;
        S[i * hd + j] = s_ij;
        kv_mem += s_ij * s_k[i];
    }
    float delta = beta * (vc[h * hd + j] - kv_mem);

    float oh = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < hd; ++i) {
        float s_ij = S[i * hd + j] + s_k[i] * delta;
        S[i * hd + j] = s_ij;
        oh += s_ij * s_q[i];
    }
    s_oh[j] = oh * oh;
    __syncthreads();

    for (int off = 64; off > 0; off >>= 1) {
        if (j < off) s_oh[j] += s_oh[j + off];
        __syncthreads();
    }
    float inv = rsqrtf(s_oh[0] / (float)hd + eps);
    float norm_v = oh * inv * sn_w[j];
    out_v[h * hd + j] = norm_v * d_sigmoid(z_raw[h * hd + j]);
}

// ============================================================================
// PF4: fused GDN batch kernels (TUFF_QWEN4_GDN_FUSED, default on).
//
// The prefill/batched path used to launch conv1d + L2-norm + state-update once
// per token for every DeltaNet layer (3 * n_tok launches/layer) and round-trip
// the conv history and the hd x hd SSM state through global memory every token.
// The three kernels below march all t = 0..n_tok-1 inside a *single* launch and
// touch the recurrent state exactly once. They are used only when
// n_tok > 1, allow_ckpt == 0 (checkpoint snapshots are per-token), hist == 3
// and hd == 128, which is the Qwen3.5 GDN configuration.
// ============================================================================

// 1 thread per conv channel (conv_ch = 8192), 256 threads/block. Each thread
// keeps the kern-1 == 3 sliding-window history elements in registers while it
// walks all tokens, then writes the final history back once.
__global__ void k_gdn_conv1d_batch(
    const float * __restrict__ qkv_raw,
    const float * __restrict__ cw,
    float * __restrict__ conv_state,
    float * __restrict__ qkv_conv,
    int conv_ch,
    int kern,
    int hist,
    int qkvz_stride,
    int conv_stride,
    int n_tok
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_ch) return;

    // hist == 3 is guaranteed by the host-side fast-path predicate.
    float *ch = conv_state + (size_t)c * hist;
    float h0 = ch[0], h1 = ch[1], h2 = ch[2];
    const float w0 = cw[(size_t)c * kern + 0];
    const float w1 = cw[(size_t)c * kern + 1];
    const float w2 = cw[(size_t)c * kern + 2];
    const float w3 = cw[(size_t)c * kern + 3];

    for (int t = 0; t < n_tok; ++t) {
        float xr = qkv_raw[(size_t)t * qkvz_stride + c];
        float acc = 0.0f;
        acc += w0 * h0;
        acc += w1 * h1;
        acc += w2 * h2;
        acc += w3 * xr;
        qkv_conv[(size_t)t * conv_stride + c] = d_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = xr;
    }

    ch[0] = h0;
    ch[1] = h1;
    ch[2] = h2;
}

// L2 norm on Q and K heads for all tokens at once: grid (2 * nk, n_tok),
// 128 threads/block. Same block-level reduction order as k_gdn_l2_norm.
__global__ void k_gdn_l2_norm_batch(
    float * __restrict__ qk,
    int hd,
    float eps,
    int conv_stride
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    float *row = qk + (size_t)t * conv_stride + h * hd;
    float v = row[d];
    __shared__ float s_sum[128];
    s_sum[d] = v * v;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) s_sum[d] += s_sum[d + off];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] + eps);
    row[d] = v * inv;
}

// DeltaNet state update for all tokens in one launch: grid nv (one block per
// V-head), hd threads/block (one thread per state column j). The hd x hd state
// matrix lives in shared memory (hd * hd * 4 = 64 KiB for hd = 128) for the
// whole token loop: loaded from d_ssm_states once and stored once instead of
// once per token. Each thread owns column j, so the shared accesses are
// conflict-free (consecutive j) and need no cross-thread sync. With nv = 32
// blocks on a 40-SM RTX 3070 this is already one block per SM; keeping S in
// shared rather than 128 registers/thread avoids register spills entirely.
// Arithmetic mirrors k_gdn_state_update exactly, in the same order.
template <int HD>
__global__ __launch_bounds__(HD)
void k_gdn_state_update_batch(
    const float * __restrict__ qkv_conv,
    const float * __restrict__ qkvz,
    const float * __restrict__ ba,
    const float * __restrict__ ssm_a,
    const float * __restrict__ dt_b,
    const float * __restrict__ sn_w,
    float * __restrict__ ssm_state_layer,
    float * __restrict__ out_v,
    int nk,
    int nv,
    int conv_stride,
    int qkvz_stride,
    int ba_stride,
    int out_v_stride,
    int n_tok,
    float eps
) {
    int h = blockIdx.x;
    int j = threadIdx.x; // 0..HD-1
    int kh = h % nk;
    const int key_dim = nk * HD;
    const int conv_ch = 2 * key_dim + nv * HD;

    __shared__ float s_k[HD], s_q[HD], s_oh[HD];
    extern __shared__ float s_state[]; // HD * HD

    // Column j of S is owned by thread j for the whole token loop.
    float *S = ssm_state_layer + (size_t)h * HD * HD;
    #pragma unroll 4
    for (int i = 0; i < HD; ++i) s_state[i * HD + j] = S[i * HD + j];

    for (int t = 0; t < n_tok; ++t) {
        const float *qkv_conv_t = qkv_conv + (size_t)t * conv_stride;
        const float *qkvz_t = qkvz + (size_t)t * qkvz_stride;
        const float *ba_t = ba + (size_t)t * ba_stride;
        float *out_v_t = out_v + (size_t)t * out_v_stride;

        s_k[j] = qkv_conv_t[key_dim + kh * HD + j];
        s_q[j] = qkv_conv_t[kh * HD + j] * rsqrtf((float)HD);
        __syncthreads();

        float beta = d_sigmoid(ba_t[h]);
        float alpha_sp = log1pf(expf(ba_t[nv + h] + dt_b[h]));
        float decay = expf(alpha_sp * ssm_a[h]);

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < HD; ++i) {
            float s_ij = s_state[i * HD + j] * decay;
            s_state[i * HD + j] = s_ij;
            kv_mem += s_ij * s_k[i];
        }
        float delta = beta * (qkv_conv_t[2 * key_dim + h * HD + j] - kv_mem);

        float oh = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < HD; ++i) {
            float s_ij = s_state[i * HD + j] + s_k[i] * delta;
            s_state[i * HD + j] = s_ij;
            oh += s_ij * s_q[i];
        }
        s_oh[j] = oh * oh;
        __syncthreads();

        for (int off = HD / 2; off > 0; off >>= 1) {
            if (j < off) s_oh[j] += s_oh[j + off];
            __syncthreads();
        }
        float inv = rsqrtf(s_oh[0] / (float)HD + eps);
        float norm_v = oh * inv * sn_w[j];
        out_v_t[h * HD + j] = norm_v * d_sigmoid(qkvz_t[conv_ch + h * HD + j]);
        __syncthreads();
    }

    // Store the final column of S once.
    #pragma unroll 4
    for (int i = 0; i < HD; ++i) S[i * HD + j] = s_state[i * HD + j];
}

// Opt in to the 64 KiB dynamic shared-memory carveout required by the fused
// state-update kernel. Done once; if the device cannot provide it the caller
// falls back to the legacy per-token loop.
static int q4_gdn_state_batch_smem_ok(void) {
    static int ok = -1;
    if (ok < 0) {
        cudaError_t err = cudaFuncSetAttribute(
            k_gdn_state_update_batch<128>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            128 * 128 * (int)sizeof(float));
        ok = (err == cudaSuccess) ? 1 : 0;
        if (!ok) (void)cudaGetLastError();
    }
    return ok;
}

// Full GQA Attention: split qfull -> q + gate, RMSNorm Q/K, NeoX RoPE, write F16 KV cache
// Launch (nh + nkv) blocks x 256 threads
__device__ __forceinline__ void d_attn_prep_rope_kv(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    __half * __restrict__ k_cache_pos,
    __half * __restrict__ v_cache_pos,
    int nh,
    int nkv,
    int hd,
    int half_rot,
    int pos,
    float rope_base,
    float eps
) {
    int b = blockIdx.x;
    int d = threadIdx.x; // 0..255
    __shared__ float s_buf[256], s_ss[256];

    if (b < nh) {
        const float *qh = qfull + b * 2 * hd;
        const float *gh = qh + hd;
        gate_out[b * hd + d] = gh[d];
        float x = qh[d];
        s_buf[d] = x;
        s_ss[d] = x * x;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (d < off) s_ss[d] += s_ss[d + off];
            __syncthreads();
        }
        float inv = rsqrtf(s_ss[0] / (float)hd + eps);
        s_buf[d] = x * inv * qn_w[d];
        __syncthreads();
        if (d < half_rot) {
            float freq = (float)pos / powf(rope_base, (2.0f * d) / (float)(2 * half_rot));
            float cs = cosf(freq), sn = sinf(freq);
            float x0 = s_buf[d], x1 = s_buf[d + half_rot];
            q_out[b * hd + d]            = x0 * cs - x1 * sn;
            q_out[b * hd + d + half_rot] = x0 * sn + x1 * cs;
        } else if (d >= 2 * half_rot) {
            q_out[b * hd + d] = s_buf[d];
        }
    } else {
        int kvh = b - nh;
        v_cache_pos[kvh * hd + d] = __float2half(vcur[kvh * hd + d]);
        float x = kcur[kvh * hd + d];
        s_buf[d] = x;
        s_ss[d] = x * x;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (d < off) s_ss[d] += s_ss[d + off];
            __syncthreads();
        }
        float inv = rsqrtf(s_ss[0] / (float)hd + eps);
        s_buf[d] = x * inv * kn_w[d];
        __syncthreads();
        if (d < half_rot) {
            float freq = (float)pos / powf(rope_base, (2.0f * d) / (float)(2 * half_rot));
            float cs = cosf(freq), sn = sinf(freq);
            float x0 = s_buf[d], x1 = s_buf[d + half_rot];
            k_cache_pos[kvh * hd + d]            = __float2half(x0 * cs - x1 * sn);
            k_cache_pos[kvh * hd + d + half_rot] = __float2half(x0 * sn + x1 * cs);
        } else if (d >= 2 * half_rot) {
            k_cache_pos[kvh * hd + d] = __float2half(s_buf[d]);
        }
    }
}

__global__ void k_attn_prep_rope_kv(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    __half * __restrict__ k_cache_pos,
    __half * __restrict__ v_cache_pos,
    int nh,
    int nkv,
    int hd,
    int half_rot,
    int pos,
    float rope_base,
    float eps
) {
    d_attn_prep_rope_kv(qfull, kcur, vcur, qn_w, kn_w, q_out, gate_out,
                        k_cache_pos, v_cache_pos, nh, nkv, hd, half_rot, pos, rope_base, eps);
}

__global__ void k_attn_prep_rope_kv_dpos(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    __half * __restrict__ k_cache,
    __half * __restrict__ v_cache,
    int nh,
    int nkv,
    int hd,
    int half_rot,
    const int * __restrict__ d_pos,
    float rope_base,
    float eps
) {
    const int pos = *d_pos;
    const size_t off = (size_t)pos * (size_t)(nkv * hd);
    d_attn_prep_rope_kv(qfull, kcur, vcur, qn_w, kn_w, q_out, gate_out,
                        k_cache + off, v_cache + off, nh, nkv, hd, half_rot, pos, rope_base, eps);
}

// PF8: 2D batched RoPE+KV prep. grid = (nh + nkv, n_tok), block = hd.
// t = blockIdx.y, pos = pos0 + t. Same per-head math and KV-cache writes as
// the single-token kernel above; strides are explicit because the caller's
// qfull/kcur/vcur/q/gate buffers may not be packed at nh*hd.
__global__ void k_attn_prep_rope_kv_batch(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    __half * __restrict__ k_cache,
    __half * __restrict__ v_cache,
    int nh,
    int nkv,
    int hd,
    int half_rot,
    int pos0,
    float rope_base,
    float eps,
    int qfull_stride,
    int kcur_stride,
    int vcur_stride,
    int q_stride
) {
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const size_t kv_off = (size_t)pos * (size_t)(nkv * hd);
    d_attn_prep_rope_kv(qfull + (size_t)t * qfull_stride,
                        kcur  + (size_t)t * kcur_stride,
                        vcur  + (size_t)t * vcur_stride,
                        qn_w, kn_w,
                        q_out    + (size_t)t * q_stride,
                        gate_out + (size_t)t * q_stride,
                        k_cache + kv_off, v_cache + kv_off,
                        nh, nkv, hd, half_rot, pos, rope_base, eps);
}

// Full GQA SDPA + sigmoid gate: nh blocks (16), 256 threads/block (d = 0..255)
__device__ __forceinline__ void d_attn_sdpa_gate(
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ attn_pre,
    int nh,
    int nkv,
    int hd,
    int seq_len
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int kvh = h / (nh / nkv);
    int kv_dim = nkv * hd;
    float qd = q[h * hd + d];
    float kq_scale = rsqrtf((float)hd);

    __shared__ float s_dot[256];
    float max_s = -1e30f;
    float sum_e = 0.0f;
    float out_acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const __half *kt = k_cache + (size_t)t * kv_dim + kvh * hd;
        const __half *vt = v_cache + (size_t)t * kv_dim + kvh * hd;
        s_dot[d] = qd * __half2float(kt[d]);
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (d < off) s_dot[d] += s_dot[d + off];
            __syncthreads();
        }
        float sc = s_dot[0] * kq_scale;
        float new_max = fmaxf(max_s, sc);
        float exp_old = (t == 0) ? 0.0f : expf(max_s - new_max);
        float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
        out_acc = out_acc * exp_old + exp_cur * __half2float(vt[d]);
        max_s = new_max;
    }
    float val = out_acc / sum_e;
    attn_pre[h * hd + d] = val * d_sigmoid(gate[h * hd + d]);
}

__global__ void k_attn_sdpa_gate(
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ attn_pre,
    int nh,
    int nkv,
    int hd,
    int seq_len
) {
    d_attn_sdpa_gate(q, gate, k_cache, v_cache, attn_pre, nh, nkv, hd, seq_len);
}

__global__ void k_attn_sdpa_gate_dpos(
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ attn_pre,
    int nh,
    int nkv,
    int hd,
    const int * __restrict__ d_pos
) {
    d_attn_sdpa_gate(q, gate, k_cache, v_cache, attn_pre, nh, nkv, hd, (*d_pos) + 1);
}

#define Q4_SDPA_SPLITS 16

__device__ __forceinline__ float d_sdpa_warp_reduce_sum_256(
    float dot,
    int d,
    int iter,
    float s_warp[2][8]
) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        dot += __shfl_xor_sync(0xffffffff, dot, mask);
    }
    if ((d & 31) == 0) {
        s_warp[iter & 1][d >> 5] = dot;
    }
    __syncthreads();
    float total = s_warp[iter & 1][d & 7];
    total += __shfl_xor_sync(0xffffffff, total, 4);
    total += __shfl_xor_sync(0xffffffff, total, 2);
    total += __shfl_xor_sync(0xffffffff, total, 1);
    return total;
}

__device__ __forceinline__ void d_attn_sdpa_split_fp16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out_m,
    float * __restrict__ out_l,
    float * __restrict__ out_o,
    int nh,
    int nkv,
    int hd,
    int seq_len
) {
    int h = blockIdx.x;
    int s = blockIdx.y;
    int d = threadIdx.x;
    int chunk = (seq_len + Q4_SDPA_SPLITS - 1) / Q4_SDPA_SPLITS;
    int t_beg = s * chunk;
    int t_end = t_beg + chunk;
    if (t_end > seq_len) t_end = seq_len;

    int split_idx = h * Q4_SDPA_SPLITS + s;
    if (t_beg >= t_end) {
        out_o[(size_t)split_idx * hd + d] = 0.0f;
        if (d == 0) {
            out_m[split_idx] = -1e30f;
            out_l[split_idx] = 0.0f;
        }
        return;
    }

    int kvh = h / (nh / nkv);
    int kv_dim = nkv * hd;
    float qd = q[h * hd + d];
    float kq_scale = rsqrtf((float)hd);

    __shared__ float s_warp[2][8];
    float max_s = -1e30f;
    float sum_e = 0.0f;
    float out_acc = 0.0f;

    for (int t = t_beg; t < t_end; ++t) {
        const __half *kt = k_cache + (size_t)t * kv_dim + kvh * hd;
        const __half *vt = v_cache + (size_t)t * kv_dim + kvh * hd;
        float dot = qd * __half2float(kt[d]);
        float sc = d_sdpa_warp_reduce_sum_256(dot, d, t - t_beg, s_warp) * kq_scale;
        float new_max = fmaxf(max_s, sc);
        float exp_old = (t == t_beg) ? 0.0f : expf(max_s - new_max);
        float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
        out_acc = out_acc * exp_old + exp_cur * __half2float(vt[d]);
        max_s = new_max;
    }

    out_o[(size_t)split_idx * hd + d] = out_acc;
    if (d == 0) {
        out_m[split_idx] = max_s;
        out_l[split_idx] = sum_e;
    }
}

__global__ void k_attn_sdpa_split_fp16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out_m,
    float * __restrict__ out_l,
    float * __restrict__ out_o,
    int nh,
    int nkv,
    int hd,
    int seq_len
) {
    d_attn_sdpa_split_fp16(q, k_cache, v_cache, out_m, out_l, out_o, nh, nkv, hd, seq_len);
}

__global__ void k_attn_sdpa_split_fp16_dpos(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out_m,
    float * __restrict__ out_l,
    float * __restrict__ out_o,
    int nh,
    int nkv,
    int hd,
    const int * __restrict__ d_pos
) {
    d_attn_sdpa_split_fp16(q, k_cache, v_cache, out_m, out_l, out_o, nh, nkv, hd, (*d_pos) + 1);
}

__global__ void k_attn_sdpa_combine(
    const float * __restrict__ in_m,
    const float * __restrict__ in_l,
    const float * __restrict__ in_o,
    const float * __restrict__ gate,
    float * __restrict__ attn_pre,
    int nh,
    int hd
) {
    int h = blockIdx.x;
    int d = threadIdx.x;

    __shared__ float s_m[Q4_SDPA_SPLITS];
    __shared__ float s_l[Q4_SDPA_SPLITS];
    if (d < Q4_SDPA_SPLITS) {
        int idx = h * Q4_SDPA_SPLITS + d;
        s_m[d] = in_m[idx];
        s_l[d] = in_l[idx];
    }
    __syncthreads();

    float M = -1e30f;
    for (int s = 0; s < Q4_SDPA_SPLITS; ++s) {
        if (s_l[s] > 0.0f) {
            M = fmaxf(M, s_m[s]);
        }
    }

    float L = 0.0f;
    float O = 0.0f;
    for (int s = 0; s < Q4_SDPA_SPLITS; ++s) {
        float l_s = s_l[s];
        if (l_s > 0.0f) {
            float w = expf(s_m[s] - M);
            L += l_s * w;
            O += in_o[(size_t)(h * Q4_SDPA_SPLITS + s) * hd + d] * w;
        }
    }

    float val = (L > 0.0f) ? (O / L) : 0.0f;
    attn_pre[h * hd + d] = val * d_sigmoid(gate[h * hd + d]);
}

__global__ void k_attn_sdpa_batch_fp16(
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ attn_pre,
    int nh,
    int nkv,
    int hd,
    int pos0,
    int q_stride,
    int attn_pre_stride
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int d = threadIdx.x;
    int seq_len = pos0 + tok + 1;
    int kvh = h / (nh / nkv);
    int kv_dim = nkv * hd;
    size_t q_off = (size_t)tok * (size_t)q_stride;
    size_t pre_off = (size_t)tok * (size_t)attn_pre_stride;
    float qd = q[q_off + h * hd + d];
    float kq_scale = rsqrtf((float)hd);

    __shared__ float s_warp[2][8];
    float max_s = -1e30f;
    float sum_e = 0.0f;
    float out_acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const __half *kt = k_cache + (size_t)t * kv_dim + kvh * hd;
        const __half *vt = v_cache + (size_t)t * kv_dim + kvh * hd;
        float dot = qd * __half2float(kt[d]);
        float sc = d_sdpa_warp_reduce_sum_256(dot, d, t, s_warp) * kq_scale;
        float new_max = fmaxf(max_s, sc);
        float exp_old = (t == 0) ? 0.0f : expf(max_s - new_max);
        float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
        out_acc = out_acc * exp_old + exp_cur * __half2float(vt[d]);
        max_s = new_max;
    }
    float val = out_acc / sum_e;
    attn_pre[pre_off + h * hd + d] = val * d_sigmoid(gate[q_off + h * hd + d]);
}

// Q8_0 KV cache kernels (34 bytes per 32 floats; warp-per-block quantization)
__device__ __forceinline__ void d_quantize_q8_0_warp(float val, int d, q4_blk_q8_0 * __restrict__ out_blocks) {
    float amax = fabsf(val);
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
    }
    float d_scale = amax / 127.0f;
    float id = (d_scale > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    q4_blk_q8_0 *blk = out_blocks + (d >> 5);
    blk->qs[d & 31] = (int8_t)q;
    if ((d & 31) == 0) {
        blk->d = __half_as_ushort(__float2half(d_scale));
    }
}

__device__ __forceinline__ void d_attn_prep_rope_kv_q8(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    q4_blk_q8_0 * __restrict__ k_cache_pos,
    q4_blk_q8_0 * __restrict__ v_cache_pos,
    int nh,
    int nkv,
    int hd,
    int half_rot,
    int pos,
    float rope_base,
    float eps
) {
    int b = blockIdx.x;
    int d = threadIdx.x; // 0..255
    __shared__ float s_buf[256], s_ss[256];

    if (b < nh) {
        const float *qh = qfull + b * 2 * hd;
        const float *gh = qh + hd;
        gate_out[b * hd + d] = gh[d];
        float x = qh[d];
        s_buf[d] = x;
        s_ss[d] = x * x;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (d < off) s_ss[d] += s_ss[d + off];
            __syncthreads();
        }
        float inv = rsqrtf(s_ss[0] / (float)hd + eps);
        s_buf[d] = x * inv * qn_w[d];
        __syncthreads();
        if (d < half_rot) {
            float freq = (float)pos / powf(rope_base, (2.0f * d) / (float)(2 * half_rot));
            float cs = cosf(freq), sn = sinf(freq);
            float x0 = s_buf[d], x1 = s_buf[d + half_rot];
            q_out[b * hd + d]            = x0 * cs - x1 * sn;
            q_out[b * hd + d + half_rot] = x0 * sn + x1 * cs;
        } else if (d >= 2 * half_rot) {
            q_out[b * hd + d] = s_buf[d];
        }
    } else {
        int kvh = b - nh;
        int blk_per_head = hd >> 5;
        d_quantize_q8_0_warp(vcur[kvh * hd + d], d, v_cache_pos + kvh * blk_per_head);

        float x = kcur[kvh * hd + d];
        s_buf[d] = x;
        s_ss[d] = x * x;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (d < off) s_ss[d] += s_ss[d + off];
            __syncthreads();
        }
        float inv = rsqrtf(s_ss[0] / (float)hd + eps);
        s_buf[d] = x * inv * kn_w[d];
        __syncthreads();
        if (d < half_rot) {
            float freq = (float)pos / powf(rope_base, (2.0f * d) / (float)(2 * half_rot));
            float cs = cosf(freq), sn = sinf(freq);
            float x0 = s_buf[d], x1 = s_buf[d + half_rot];
            s_buf[d]            = x0 * cs - x1 * sn;
            s_buf[d + half_rot] = x0 * sn + x1 * cs;
        }
        __syncthreads();
        d_quantize_q8_0_warp(s_buf[d], d, k_cache_pos + kvh * blk_per_head);
    }
}

__global__ void k_attn_prep_rope_kv_q8(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    q4_blk_q8_0 * __restrict__ k_cache_pos,
    q4_blk_q8_0 * __restrict__ v_cache_pos,
    int nh,
    int nkv,
    int hd,
    int half_rot,
    int pos,
    float rope_base,
    float eps
) {
    d_attn_prep_rope_kv_q8(qfull, kcur, vcur, qn_w, kn_w, q_out, gate_out,
                           k_cache_pos, v_cache_pos, nh, nkv, hd, half_rot, pos, rope_base, eps);
}

__global__ void k_attn_prep_rope_kv_q8_dpos(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    q4_blk_q8_0 * __restrict__ k_cache,
    q4_blk_q8_0 * __restrict__ v_cache,
    int nh,
    int nkv,
    int hd,
    int half_rot,
    const int * __restrict__ d_pos,
    float rope_base,
    float eps
) {
    const int pos = *d_pos;
    const size_t off = (size_t)pos * (size_t)(nkv * (hd >> 5));
    d_attn_prep_rope_kv_q8(qfull, kcur, vcur, qn_w, kn_w, q_out, gate_out,
                           k_cache + off, v_cache + off, nh, nkv, hd, half_rot, pos, rope_base, eps);
}

// PF8: 2D batched Q8 KV-cache RoPE+prep. grid = (nh + nkv, n_tok), block = hd.
// t = blockIdx.y, pos = pos0 + t. Identical math/writes to the single-token q8
// kernel; strides are explicit so non-packed caller layouts are handled.
__global__ void k_attn_prep_rope_kv_q8_batch(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    q4_blk_q8_0 * __restrict__ k_cache,
    q4_blk_q8_0 * __restrict__ v_cache,
    int nh,
    int nkv,
    int hd,
    int half_rot,
    int pos0,
    float rope_base,
    float eps,
    int qfull_stride,
    int kcur_stride,
    int vcur_stride,
    int q_stride
) {
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const size_t kv_off = (size_t)pos * (size_t)(nkv * (hd >> 5));
    d_attn_prep_rope_kv_q8(qfull + (size_t)t * qfull_stride,
                           kcur  + (size_t)t * kcur_stride,
                           vcur  + (size_t)t * vcur_stride,
                           qn_w, kn_w,
                           q_out    + (size_t)t * q_stride,
                           gate_out + (size_t)t * q_stride,
                           k_cache + kv_off, v_cache + kv_off,
                           nh, nkv, hd, half_rot, pos, rope_base, eps);
}

__device__ __forceinline__ void d_attn_sdpa_gate_q8(
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const q4_blk_q8_0 * __restrict__ k_cache,
    const q4_blk_q8_0 * __restrict__ v_cache,
    float * __restrict__ attn_pre,
    int nh,
    int nkv,
    int hd,
    int seq_len
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int kvh = h / (nh / nkv);
    int blk_per_head = hd >> 5;
    int kv_blks = nkv * blk_per_head;
    int blk = d >> 5;
    int lane = d & 31;
    float qd = q[h * hd + d];
    float kq_scale = rsqrtf((float)hd);

    __shared__ float s_dot[256];
    float max_s = -1e30f;
    float sum_e = 0.0f;
    float out_acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const q4_blk_q8_0 *kt = k_cache + (size_t)t * kv_blks + kvh * blk_per_head;
        const q4_blk_q8_0 *vt = v_cache + (size_t)t * kv_blks + kvh * blk_per_head;
        float k_val = d_fp16(kt[blk].d) * (float)kt[blk].qs[lane];
        float v_val = d_fp16(vt[blk].d) * (float)vt[blk].qs[lane];
        s_dot[d] = qd * k_val;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (d < off) s_dot[d] += s_dot[d + off];
            __syncthreads();
        }
        float sc = s_dot[0] * kq_scale;
        float new_max = fmaxf(max_s, sc);
        float exp_old = (t == 0) ? 0.0f : expf(max_s - new_max);
        float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
        out_acc = out_acc * exp_old + exp_cur * v_val;
        max_s = new_max;
    }
    float val = out_acc / sum_e;
    attn_pre[h * hd + d] = val * d_sigmoid(gate[h * hd + d]);
}

__global__ void k_attn_sdpa_gate_q8(
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const q4_blk_q8_0 * __restrict__ k_cache,
    const q4_blk_q8_0 * __restrict__ v_cache,
    float * __restrict__ attn_pre,
    int nh,
    int nkv,
    int hd,
    int seq_len
) {
    d_attn_sdpa_gate_q8(q, gate, k_cache, v_cache, attn_pre, nh, nkv, hd, seq_len);
}

__global__ void k_attn_sdpa_gate_q8_dpos(
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const q4_blk_q8_0 * __restrict__ k_cache,
    const q4_blk_q8_0 * __restrict__ v_cache,
    float * __restrict__ attn_pre,
    int nh,
    int nkv,
    int hd,
    const int * __restrict__ d_pos
) {
    d_attn_sdpa_gate_q8(q, gate, k_cache, v_cache, attn_pre, nh, nkv, hd, (*d_pos) + 1);
}

__device__ __forceinline__ void d_attn_sdpa_split_q8(
    const float * __restrict__ q,
    const q4_blk_q8_0 * __restrict__ k_cache,
    const q4_blk_q8_0 * __restrict__ v_cache,
    float * __restrict__ out_m,
    float * __restrict__ out_l,
    float * __restrict__ out_o,
    int nh,
    int nkv,
    int hd,
    int seq_len
) {
    int h = blockIdx.x;
    int s = blockIdx.y;
    int d = threadIdx.x;
    int chunk = (seq_len + Q4_SDPA_SPLITS - 1) / Q4_SDPA_SPLITS;
    int t_beg = s * chunk;
    int t_end = t_beg + chunk;
    if (t_end > seq_len) t_end = seq_len;

    int split_idx = h * Q4_SDPA_SPLITS + s;
    if (t_beg >= t_end) {
        out_o[(size_t)split_idx * hd + d] = 0.0f;
        if (d == 0) {
            out_m[split_idx] = -1e30f;
            out_l[split_idx] = 0.0f;
        }
        return;
    }

    int kvh = h / (nh / nkv);
    int blk_per_head = hd >> 5;
    int kv_blks = nkv * blk_per_head;
    int blk = d >> 5;
    int lane = d & 31;
    float qd = q[h * hd + d];
    float kq_scale = rsqrtf((float)hd);

    __shared__ float s_warp[2][8];
    float max_s = -1e30f;
    float sum_e = 0.0f;
    float out_acc = 0.0f;

    for (int t = t_beg; t < t_end; ++t) {
        const q4_blk_q8_0 *kt = k_cache + (size_t)t * kv_blks + kvh * blk_per_head;
        const q4_blk_q8_0 *vt = v_cache + (size_t)t * kv_blks + kvh * blk_per_head;
        float k_val = d_fp16(kt[blk].d) * (float)kt[blk].qs[lane];
        float v_val = d_fp16(vt[blk].d) * (float)vt[blk].qs[lane];
        float dot = qd * k_val;
        float sc = d_sdpa_warp_reduce_sum_256(dot, d, t - t_beg, s_warp) * kq_scale;
        float new_max = fmaxf(max_s, sc);
        float exp_old = (t == t_beg) ? 0.0f : expf(max_s - new_max);
        float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
        out_acc = out_acc * exp_old + exp_cur * v_val;
        max_s = new_max;
    }

    out_o[(size_t)split_idx * hd + d] = out_acc;
    if (d == 0) {
        out_m[split_idx] = max_s;
        out_l[split_idx] = sum_e;
    }
}

__global__ void k_attn_sdpa_split_q8(
    const float * __restrict__ q,
    const q4_blk_q8_0 * __restrict__ k_cache,
    const q4_blk_q8_0 * __restrict__ v_cache,
    float * __restrict__ out_m,
    float * __restrict__ out_l,
    float * __restrict__ out_o,
    int nh,
    int nkv,
    int hd,
    int seq_len
) {
    d_attn_sdpa_split_q8(q, k_cache, v_cache, out_m, out_l, out_o, nh, nkv, hd, seq_len);
}

__global__ void k_attn_sdpa_split_q8_dpos(
    const float * __restrict__ q,
    const q4_blk_q8_0 * __restrict__ k_cache,
    const q4_blk_q8_0 * __restrict__ v_cache,
    float * __restrict__ out_m,
    float * __restrict__ out_l,
    float * __restrict__ out_o,
    int nh,
    int nkv,
    int hd,
    const int * __restrict__ d_pos
) {
    d_attn_sdpa_split_q8(q, k_cache, v_cache, out_m, out_l, out_o, nh, nkv, hd, (*d_pos) + 1);
}

__global__ void k_attn_sdpa_batch_q8(
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const q4_blk_q8_0 * __restrict__ k_cache,
    const q4_blk_q8_0 * __restrict__ v_cache,
    float * __restrict__ attn_pre,
    int nh,
    int nkv,
    int hd,
    int pos0,
    int q_stride,
    int attn_pre_stride
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int d = threadIdx.x;
    int seq_len = pos0 + tok + 1;
    int kvh = h / (nh / nkv);
    int blk_per_head = hd >> 5;
    int kv_blks = nkv * blk_per_head;
    int blk = d >> 5;
    int lane = d & 31;
    size_t q_off = (size_t)tok * (size_t)q_stride;
    size_t pre_off = (size_t)tok * (size_t)attn_pre_stride;
    float qd = q[q_off + h * hd + d];
    float kq_scale = rsqrtf((float)hd);

    __shared__ float s_warp[2][8];
    float max_s = -1e30f;
    float sum_e = 0.0f;
    float out_acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const q4_blk_q8_0 *kt = k_cache + (size_t)t * kv_blks + kvh * blk_per_head;
        const q4_blk_q8_0 *vt = v_cache + (size_t)t * kv_blks + kvh * blk_per_head;
        float k_val = d_fp16(kt[blk].d) * (float)kt[blk].qs[lane];
        float v_val = d_fp16(vt[blk].d) * (float)vt[blk].qs[lane];
        float dot = qd * k_val;
        float sc = d_sdpa_warp_reduce_sum_256(dot, d, t, s_warp) * kq_scale;
        float new_max = fmaxf(max_s, sc);
        float exp_old = (t == 0) ? 0.0f : expf(max_s - new_max);
        float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
        out_acc = out_acc * exp_old + exp_cur * v_val;
        max_s = new_max;
    }
    float val = out_acc / sum_e;
    attn_pre[pre_off + h * hd + d] = val * d_sigmoid(gate[q_off + h * hd + d]);
}

// Router softmax + top-k on device (1 block, 256 threads)
__global__ void k_moe_router_topk(
    const float * __restrict__ r_logits,
    int * __restrict__ top_idx,
    float * __restrict__ top_w,
    int n_exp,
    int k_used
) {
    int tid = threadIdx.x;
    __shared__ float s_p[256];
    float v = (tid < n_exp) ? r_logits[tid] : -1e30f;
    s_p[tid] = v;
    __syncthreads();

    // max
    __shared__ float s_red[256];
    s_red[tid] = v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    float mx = s_red[0];
    float ev = (tid < n_exp) ? expf(v - mx) : 0.0f;
    s_p[tid] = ev;
    s_red[tid] = ev;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    float inv = 1.0f / s_red[0];
    if (tid < n_exp) s_p[tid] *= inv;
    __syncthreads();

    if (tid == 0) {
        float sum_tw = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            int best = 0; float bv = -1.0f;
            for (int e = 0; e < n_exp; ++e) {
                if (s_p[e] > bv) { bv = s_p[e]; best = e; }
            }
            top_idx[k] = best;
            top_w[k] = bv;
            sum_tw += bv;
            s_p[best] = -2.0f;
        }
        for (int k = 0; k < k_used; ++k) top_w[k] /= sum_tw;
    }
}

__global__ void k_swiglu_vec(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_silu(g[i]) * u[i];
}

__global__ void k_shexp_accum(const float * __restrict__ sd, const float * __restrict__ sdot, float * __restrict__ block_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        block_out[i] += d_sigmoid(sdot[0]) * sd[i];
    }
}

__global__ void k_shexp_set(const float * __restrict__ sd, const float * __restrict__ sdot, float * __restrict__ block_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        block_out[i] = d_sigmoid(sdot[0]) * sd[i];
    }
}

__global__ void k_moe_router_topk_batch(
    const float * __restrict__ r_logits,
    int * __restrict__ top_idx,
    float * __restrict__ top_w,
    int n_exp,
    int k_used,
    int r_stride
) {
    int t = blockIdx.y;
    int tid = threadIdx.x;
    const float *rl = r_logits + (size_t)t * r_stride;
    int *ti = top_idx + (size_t)t * 16;
    float *tw = top_w + (size_t)t * 16;
    __shared__ float s_p[256];
    float v = (tid < n_exp) ? rl[tid] : -1e30f;
    s_p[tid] = v;
    __syncthreads();

    __shared__ float s_red[256];
    s_red[tid] = v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    float mx = s_red[0];
    float ev = (tid < n_exp) ? expf(v - mx) : 0.0f;
    s_p[tid] = ev;
    s_red[tid] = ev;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    float inv = 1.0f / s_red[0];
    if (tid < n_exp) s_p[tid] *= inv;
    __syncthreads();

    if (tid == 0) {
        float sum_tw = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            int best = 0; float bv = -1.0f;
            for (int e = 0; e < n_exp; ++e) {
                if (s_p[e] > bv) { bv = s_p[e]; best = e; }
            }
            ti[k] = best;
            tw[k] = bv;
            sum_tw += bv;
            s_p[best] = -2.0f;
        }
        for (int k = 0; k < k_used; ++k) tw[k] /= sum_tw;
    }
}

__global__ void k_swiglu_vec_batch(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ out, int n) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        size_t idx = (size_t)t * n + i;
        out[idx] = d_silu(g[idx]) * u[idx];
    }
}

__global__ void k_shexp_set_batch(const float * __restrict__ sd, const float * __restrict__ sdot, float * __restrict__ block_out, int n, int sdot_stride) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        size_t idx = (size_t)t * n + i;
        block_out[idx] = d_sigmoid(sdot[(size_t)t * sdot_stride]) * sd[idx];
    }
}

// PF6: accumulate the shared-expert output on top of an already-written MoE
// output.  tuff_prefill_moe_layer() zeroes d_out before it writes the routed
// experts, so the shared expert cannot be written first (as the PF2+PF3 path
// does); it is added here instead, reusing d_sd/d_sdot with no extra VRAM.
__global__ void k_shexp_accum_batch(const float * __restrict__ sd, const float * __restrict__ sdot, float * __restrict__ block_out, int n, int sdot_stride) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        size_t idx = (size_t)t * n + i;
        block_out[idx] += d_sigmoid(sdot[(size_t)t * sdot_stride]) * sd[idx];
    }
}

__global__ void k_add_vec(float * __restrict__ dst, const float * __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_argmax_stage1(const float * __restrict__ logits, int n, float * __restrict__ blk_val, int * __restrict__ blk_idx) {
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    int tid = threadIdx.x;
    float bv = -1e30f;
    int bi = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    s_v[tid] = bv;
    s_i[tid] = bi;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_v[tid + off] > s_v[tid]) {
            s_v[tid] = s_v[tid + off];
            s_i[tid] = s_i[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_val[blockIdx.x] = s_v[0];
        blk_idx[blockIdx.x] = s_i[0];
    }
}

__global__ void k_argmax_stage2(const float * __restrict__ blk_val, const int * __restrict__ blk_idx, int n_blk, int * __restrict__ out_tok) {
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    int tid = threadIdx.x;
    float bv = (tid < n_blk) ? blk_val[tid] : -1e30f;
    int bi = (tid < n_blk) ? blk_idx[tid] : 0;
    s_v[tid] = bv;
    s_i[tid] = bi;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_v[tid + off] > s_v[tid]) {
            s_v[tid] = s_v[tid + off];
            s_i[tid] = s_i[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) out_tok[0] = s_i[0];
}

__global__ void k_mtp_p1_stage1(const float * __restrict__ logits, int n, const float * __restrict__ blk_val, float * __restrict__ blk_sum) {
    __shared__ float s_v[256];
    int tid = threadIdx.x;
    s_v[tid] = blk_val[tid];
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_v[tid + off] > s_v[tid]) s_v[tid] = s_v[tid + off];
        __syncthreads();
    }
    float max_l = s_v[0];
    __syncthreads();

    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        sum += __expf(logits[i] - max_l);
    }
    s_v[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_v[tid] += s_v[tid + off];
        __syncthreads();
    }
    if (tid == 0) blk_sum[blockIdx.x] = s_v[0];
}

__global__ void k_mtp_p1_stage2(const float * __restrict__ blk_sum, int n_blk, float * __restrict__ out_p1) {
    __shared__ float s_v[256];
    int tid = threadIdx.x;
    s_v[tid] = (tid < n_blk) ? blk_sum[tid] : 0.0f;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_v[tid] += s_v[tid + off];
        __syncthreads();
    }
    if (tid == 0) out_p1[0] = (s_v[0] > 0.0f) ? (1.0f / s_v[0]) : 0.0f;
}

// ============================================================================
// LFRU GPU Expert Cache
// ============================================================================

#define Q4_EV_RING 128
#define Q4_STAGE_BUFS 16
#define Q4_ADMIT_Q 512

typedef struct {
    int layer;
    int ex;
    int slot;
} q4_admit_job_t;

typedef struct {
    const qwen4_model_t *m;
    int n_layers, n_experts, n_slots;
    size_t gate_slot, up_slot, down_slot;
    size_t layer_g_bytes[64], layer_u_bytes[64], layer_d_bytes[64];
    uint8_t *d_gate, *d_up, *d_down;

    int      *map;
    uint16_t *heat;
    uint8_t  *in_flight;
    int      *slot_key;
    uint64_t *slot_use;
    uint64_t *slot_prot;
    uint32_t *slot_cnt;
    int      *slot_ev;
    uint64_t  tick;
    uint64_t  since_decay;

    int       use_2gen;
    uint8_t  *slot_gen;
    uint16_t *slot_age;
    int       n_old;
    int       old_cap;
    uint64_t  since_old_decay;

    cudaStream_t copy_stream;
    cudaEvent_t  ring[Q4_EV_RING];
    int          ring_head;

    uint8_t     *stage[Q4_STAGE_BUFS];
    cudaEvent_t  stage_done[Q4_STAGE_BUFS];
    int          stage_head;
    size_t       stage_bytes;

    pthread_t       admit_thr;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             stop;
    q4_admit_job_t  q[Q4_ADMIT_Q];
    int             q_head, q_tail;

    uint64_t hits, misses;
} q4_exp_cache_t;

static void* q4_admit_worker(void *arg) {
    q4_exp_cache_t *c = (q4_exp_cache_t *)arg;
    for (;;) {
        pthread_mutex_lock(&c->mu);
        while (c->q_head == c->q_tail && !c->stop) {
            pthread_cond_wait(&c->cv, &c->mu);
        }
        if (c->stop && c->q_head == c->q_tail) {
            pthread_mutex_unlock(&c->mu);
            break;
        }
        q4_admit_job_t job = c->q[c->q_head];
        c->q_head = (c->q_head + 1) % Q4_ADMIT_Q;
        pthread_mutex_unlock(&c->mu);

        int st = c->stage_head;
        c->stage_head = (c->stage_head + 1) % Q4_STAGE_BUFS;
        cudaEventSynchronize(c->stage_done[st]);

        const q4_layer_t *l = (job.layer < (int)c->m->block_count) ? &c->m->layers[job.layer] : &c->m->mtp_layer;
        uint8_t *buf = c->stage[st];
        size_t gb = c->layer_g_bytes[job.layer];
        size_t ub = c->layer_u_bytes[job.layer];
        size_t db = c->layer_d_bytes[job.layer];
        memcpy(buf,           l->ffn_gate_exps.data + (size_t)job.ex * gb, gb);
        memcpy(buf + gb,      l->ffn_up_exps.data   + (size_t)job.ex * ub, ub);
        memcpy(buf + gb + ub, l->ffn_down_exps.data + (size_t)job.ex * db, db);

        cudaMemcpyAsync(c->d_gate + (size_t)job.slot * c->gate_slot, buf,           gb, cudaMemcpyHostToDevice, c->copy_stream);
        cudaMemcpyAsync(c->d_up   + (size_t)job.slot * c->up_slot,   buf + gb,      ub, cudaMemcpyHostToDevice, c->copy_stream);
        cudaMemcpyAsync(c->d_down + (size_t)job.slot * c->down_slot, buf + gb + ub, db, cudaMemcpyHostToDevice, c->copy_stream);
        cudaEventRecord(c->stage_done[st], c->copy_stream);

        int ev_idx = c->ring_head;
        c->ring_head = (c->ring_head + 1) % Q4_EV_RING;
        cudaEventRecord(c->ring[ev_idx], c->copy_stream);

        int key = job.layer * c->n_experts + job.ex;
        pthread_mutex_lock(&c->mu);
        c->in_flight[key] = 0;
        c->slot_ev[job.slot] = ev_idx;
        c->slot_key[job.slot] = key;
        c->map[key] = job.slot;
        pthread_mutex_unlock(&c->mu);
    }
    return NULL;
}

// PF6: Tensor-Core streaming MoE prefill.  Default on; TUFF_QWEN4_PREFILL_MOE=0
// restores the PF2+PF3 grouped-GPU/CPU-miss path for every batch size.
static inline int q4_prefill_moe_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_PREFILL_MOE");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached && !tuff_exact();
}

// PF10: minimum prompt length at which the streaming MoE prefill engine is
// used.  Its first cudaHostAlloc/cudaMalloc setup costs 200-300 ms, which is
// pure overhead for the 40-60 token prompts that the benchmark exercises; for
// those, the PF2+PF3 grouped GPU/CPU path is faster end-to-end.  Default 64,
// overridable with TUFF_QWEN4_PF_MOE_MIN_TOK and clamped to [16, Q4_MAX_BATCH].
static inline int q4_prefill_moe_min_tok(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_PF_MOE_MIN_TOK");
        int v = (e && *e) ? atoi(e) : 64;
        if (v < 16) v = 16;
        if (v > Q4_MAX_BATCH) v = Q4_MAX_BATCH;
        cached = v;
    }
    return cached;
}

static q4_exp_cache_t* q4_cache_create(const qwen4_model_t *m, int has_mtp, int allow_ckpt) {
    size_t g_sz = 0, u_sz = 0, d_sz = 0;
    size_t lg[64] = {0}, lu[64] = {0}, ld[64] = {0};
    for (uint32_t i = 0; i < m->block_count && i < 64; ++i) {
        lg[i] = ggml_row_size((ggml_type_t)m->layers[i].ffn_gate_exps.info.type, m->n_embd) * m->expert_ffn_len;
        lu[i] = ggml_row_size((ggml_type_t)m->layers[i].ffn_up_exps.info.type,   m->n_embd) * m->expert_ffn_len;
        ld[i] = ggml_row_size((ggml_type_t)m->layers[i].ffn_down_exps.info.type, m->expert_ffn_len) * m->n_embd;
        if (lg[i] > g_sz) g_sz = lg[i];
        if (lu[i] > u_sz) u_sz = lu[i];
        if (ld[i] > d_sz) d_sz = ld[i];
    }
    if (has_mtp && m->nextn_predict_layers > 0 && m->block_count < 64) {
        uint32_t i = m->block_count;
        lg[i] = ggml_row_size((ggml_type_t)m->mtp_layer.ffn_gate_exps.info.type, m->n_embd) * m->expert_ffn_len;
        lu[i] = ggml_row_size((ggml_type_t)m->mtp_layer.ffn_up_exps.info.type,   m->n_embd) * m->expert_ffn_len;
        ld[i] = ggml_row_size((ggml_type_t)m->mtp_layer.ffn_down_exps.info.type, m->expert_ffn_len) * m->n_embd;
        if (lg[i] > g_sz) g_sz = lg[i];
        if (lu[i] > u_sz) u_sz = lu[i];
        if (ld[i] > d_sz) d_sz = ld[i];
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return NULL;
    // PF10+PF13: tuff_prefill_moe_ctx_create() needs d_act/meta scratch (~16.2 MiB at
    // S=1024, k=8, ffn=512) plus two ping-pong banks sized from the free VRAM
    // with a 32 MiB headroom.  With 160 MiB free it picks ~28 MiB per bank, so
    // its whole footprint is ~72 MiB and ~88 MiB still remains untouched.
    int reserve_mib = (has_mtp || allow_ckpt) ? 384
                                             : (q4_prefill_moe_enabled() ? 160 : 128);
    const char *res_env = getenv("TUFF_QWEN4_RESERVE_MIB");
    if (res_env && *res_env) {
        int r = atoi(res_env);
        if (r >= 64 && r <= 4096) reserve_mib = r;
    }
    size_t reserve = (size_t)reserve_mib * 1024ULL * 1024ULL;
    if (free_b <= reserve) return NULL;
    size_t avail = free_b - reserve;
    size_t per_slot = g_sz + u_sz + d_sz;
    int n_slots = (int)(avail / per_slot);
    if (n_slots < 16) return NULL;
    if (n_slots > 4096) n_slots = 4096;

    q4_exp_cache_t *c = (q4_exp_cache_t *)calloc(1, sizeof(q4_exp_cache_t));
    c->m = m;
    c->n_layers = (int)m->block_count + (has_mtp ? 1 : 0);
    c->n_experts = (int)m->expert_count;
    c->n_slots = n_slots;
    c->gate_slot = g_sz;
    c->up_slot = u_sz;
    c->down_slot = d_sz;
    memcpy(c->layer_g_bytes, lg, sizeof(lg));
    memcpy(c->layer_u_bytes, lu, sizeof(lu));
    memcpy(c->layer_d_bytes, ld, sizeof(ld));

    if (cudaMalloc(&c->d_gate, (size_t)n_slots * g_sz) != cudaSuccess ||
        cudaMalloc(&c->d_up,   (size_t)n_slots * u_sz) != cudaSuccess ||
        cudaMalloc(&c->d_down, (size_t)n_slots * d_sz) != cudaSuccess) {
        if (c->d_gate) cudaFree(c->d_gate);
        if (c->d_up) cudaFree(c->d_up);
        if (c->d_down) cudaFree(c->d_down);
        free(c);
        return NULL;
    }

    c->map = (int *)malloc((size_t)c->n_layers * c->n_experts * sizeof(int));
    for (int i = 0; i < c->n_layers * c->n_experts; ++i) c->map[i] = -1;
    c->heat      = (uint16_t *)calloc((size_t)c->n_layers * c->n_experts, sizeof(uint16_t));
    c->in_flight = (uint8_t *)calloc((size_t)c->n_layers * c->n_experts, sizeof(uint8_t));
    c->slot_key  = (int *)malloc((size_t)n_slots * sizeof(int));
    c->slot_use  = (uint64_t *)calloc((size_t)n_slots, sizeof(uint64_t));
    c->slot_prot = (uint64_t *)calloc((size_t)n_slots, sizeof(uint64_t));
    c->slot_cnt  = (uint32_t *)calloc((size_t)n_slots, sizeof(uint32_t));
    c->slot_ev   = (int *)malloc((size_t)n_slots * sizeof(int));
    for (int s = 0; s < n_slots; ++s) { c->slot_key[s] = -1; c->slot_ev[s] = -1; }

    c->use_2gen = 0;
    const char *env_2gen = getenv("TUFF_QWEN4_LFRU_2GEN");
    if (env_2gen && strcmp(env_2gen, "1") == 0) c->use_2gen = 1;
    c->old_cap  = (n_slots * 7) / 10;
    c->slot_gen = (uint8_t *)calloc((size_t)n_slots, sizeof(uint8_t));
    c->slot_age = (uint16_t *)calloc((size_t)n_slots, sizeof(uint16_t));

    cudaStreamCreateWithFlags(&c->copy_stream, cudaStreamNonBlocking);
    for (int i = 0; i < Q4_EV_RING; ++i) cudaEventCreateWithFlags(&c->ring[i], cudaEventDisableTiming);

    c->stage_bytes = per_slot;
    for (int i = 0; i < Q4_STAGE_BUFS; ++i) {
        cudaMallocHost(&c->stage[i], c->stage_bytes);
        cudaEventCreateWithFlags(&c->stage_done[i], cudaEventDisableTiming);
    }
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv, NULL);
    pthread_create(&c->admit_thr, NULL, q4_admit_worker, c);
    fprintf(stderr, "[qwen4_gpu] LFRU expert cache: %d slots (%.1f MiB VRAM, %.2f MiB/slot, async admit)\n",
            n_slots, (double)n_slots * per_slot / (1024.0 * 1024.0), (double)per_slot / (1024.0 * 1024.0));
    return c;
}

static void q4_cache_free(q4_exp_cache_t *c) {
    if (!c) return;
    pthread_mutex_lock(&c->mu);
    c->stop = 1;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    pthread_join(c->admit_thr, NULL);
    pthread_cond_destroy(&c->cv);
    pthread_mutex_destroy(&c->mu);

    if (c->hits + c->misses > 0) {
        fprintf(stderr, "[qwen4_gpu] LFRU stats: %llu hits / %llu misses (%.1f%% hit rate)\n",
                (unsigned long long)c->hits, (unsigned long long)c->misses,
                100.0 * (double)c->hits / (double)(c->hits + c->misses));
    }
    cudaStreamSynchronize(c->copy_stream);
    for (int i = 0; i < Q4_STAGE_BUFS; ++i) {
        if (c->stage[i]) cudaFreeHost(c->stage[i]);
        cudaEventDestroy(c->stage_done[i]);
    }
    for (int i = 0; i < Q4_EV_RING; ++i) cudaEventDestroy(c->ring[i]);
    cudaStreamDestroy(c->copy_stream);
    cudaFree(c->d_gate); cudaFree(c->d_up); cudaFree(c->d_down);
    free(c->map); free(c->heat); free(c->in_flight); free(c->slot_key); free(c->slot_use);
    free(c->slot_prot); free(c->slot_cnt); free(c->slot_ev);
    free(c->slot_gen); free(c->slot_age);
    free(c);
}

static int q4_cache_pick_victim(q4_exp_cache_t *c, uint16_t cand_heat) {
    // Free slot first (slot_key == -1; -2 means async admit pending)
    for (int s = 0; s < c->n_slots; ++s) {
        if (c->slot_key[s] == -1) {
            c->slot_key[s] = -2;
            return s;
        }
    }
    // Admission filter: do not evict a cached expert for a one-off miss
    if (cand_heat < 2) return -1;

    uint64_t prot = c->tick;
    int best_s = -1;
    if (c->use_2gen) {
        int best_y_s = -1;
        uint32_t best_y_cnt = 0xffffffffU;
        uint64_t best_y_use = 0xffffffffffffffffULL;
        int best_o_s = -1;
        uint32_t best_o_cnt = 0xffffffffU;
        uint64_t best_o_use = 0xffffffffffffffffULL;
        for (int s = 0; s < c->n_slots; ++s) {
            if (c->slot_key[s] < 0) continue; // skip pending (-2)
            if (c->slot_prot[s] >= prot) continue;
            if (c->slot_gen[s] == 0) {
                if (c->slot_cnt[s] < best_y_cnt || (c->slot_cnt[s] == best_y_cnt && c->slot_use[s] < best_y_use)) {
                    best_y_cnt = c->slot_cnt[s];
                    best_y_use = c->slot_use[s];
                    best_y_s = s;
                }
            } else {
                if (c->slot_cnt[s] < best_o_cnt || (c->slot_cnt[s] == best_o_cnt && c->slot_use[s] < best_o_use)) {
                    best_o_cnt = c->slot_cnt[s];
                    best_o_use = c->slot_use[s];
                    best_o_s = s;
                }
            }
        }
        if (best_y_s >= 0 && best_y_cnt <= cand_heat) {
            best_s = best_y_s;
        } else if (best_o_s >= 0 && cand_heat >= 4 && (uint64_t)best_o_cnt * 2ULL <= (uint64_t)cand_heat) {
            best_s = best_o_s;
            c->n_old--;
            c->slot_gen[best_s] = 0;
        } else {
            return -1;
        }
    } else {
        uint32_t best_cnt = 0xffffffffU;
        uint64_t best_use = 0xffffffffffffffffULL;
        for (int s = 0; s < c->n_slots; ++s) {
            if (c->slot_key[s] < 0) continue; // skip pending (-2)
            if (c->slot_prot[s] >= prot) continue;
            if (c->slot_cnt[s] < best_cnt || (c->slot_cnt[s] == best_cnt && c->slot_use[s] < best_use)) {
                best_cnt = c->slot_cnt[s];
                best_use = c->slot_use[s];
                best_s = s;
            }
        }
        if (best_s < 0 || best_cnt > cand_heat) return -1;
    }
    int old_key = c->slot_key[best_s];
    if (old_key >= 0) c->map[old_key] = -1;
    c->slot_key[best_s] = -2;
    return best_s;
}

static unsigned q4_cache_lookup_cpu(q4_exp_cache_t *c, int layer, const int *ids, int n, int *slots_out, cudaStream_t consumer) {
    pthread_mutex_lock(&c->mu);
    c->tick++;
    if (++c->since_decay >= 256) {
        c->since_decay = 0;
        if (c->use_2gen) {
            for (int s = 0; s < c->n_slots; ++s) {
                if (c->slot_gen[s] == 0) c->slot_cnt[s] >>= 1;
            }
        } else {
            for (int s = 0; s < c->n_slots; ++s) c->slot_cnt[s] >>= 1;
        }
        int total_exp = c->n_layers * c->n_experts;
        for (int k = 0; k < total_exp; ++k) c->heat[k] >>= 1;
    }
    if (c->use_2gen && ++c->since_old_decay >= 2048) {
        c->since_old_decay = 0;
        for (int s = 0; s < c->n_slots; ++s) {
            if (c->slot_gen[s] == 1) c->slot_cnt[s] >>= 1;
        }
    }
    unsigned miss_mask = 0;
    for (int i = 0; i < n; ++i) {
        int key = layer * c->n_experts + ids[i];
        if (c->heat[key] < 65535) c->heat[key]++;
        int s = c->map[key];
        if (s >= 0) {
            c->hits++;
            c->slot_use[s] = c->tick;
            c->slot_prot[s] = c->tick;
            c->slot_cnt[s]++;
            if (c->use_2gen) {
                if (c->slot_age[s] < 65535) c->slot_age[s]++;
                if (c->slot_gen[s] == 0 && c->slot_age[s] >= 2 && c->n_old < c->old_cap) {
                    c->slot_gen[s] = 1;
                    c->n_old++;
                }
            }
            if (c->slot_ev[s] >= 0) {
                cudaStreamWaitEvent(consumer, c->ring[c->slot_ev[s]], 0);
                c->slot_ev[s] = -1;
            }
            slots_out[i] = s;
        } else {
            c->misses++;
            slots_out[i] = -1;
            miss_mask |= (1U << i);
        }
    }
    pthread_mutex_unlock(&c->mu);
    return miss_mask;
}

static void q4_cache_admit(q4_exp_cache_t *c, const q4_layer_t *l, int layer, const int *miss_ids, int n_miss) {
    (void)l;
    if (!c || n_miss <= 0) return;
    int queued = 0;
    pthread_mutex_lock(&c->mu);
    for (int i = 0; i < n_miss; ++i) {
        int ex = miss_ids[i];
        int key = layer * c->n_experts + ex;
        if (c->map[key] >= 0 || c->in_flight[key]) continue;

        int next_tail = (c->q_tail + 1) % Q4_ADMIT_Q;
        if (next_tail == c->q_head) break;

        int s = q4_cache_pick_victim(c, c->heat[key]);
        if (s < 0) continue;

        c->slot_use[s] = c->tick;
        c->slot_prot[s] = c->tick;
        c->slot_cnt[s] = c->heat[key];
        c->slot_ev[s] = -1;
        if (c->use_2gen) {
            c->slot_gen[s] = 0;
            c->slot_age[s] = 1;
        }
        c->in_flight[key] = 1;

        c->q[c->q_tail] = (q4_admit_job_t){ layer, ex, s };
        c->q_tail = next_tail;
        queued = 1;
    }
    if (queued) pthread_cond_signal(&c->cv);
    pthread_mutex_unlock(&c->mu);
}

// PF9: instant DeviceToDevice LFRU admission.
//
// tuff_prefill_moe_layer() already copied each miss expert into a VRAM staging
// bank before invoking desc.on_miss_staged() on compute_stream (== c->stream).
// Instead of repeating the CPU memcpy + PCIe H2D in q4_cache_admit(), we copy
// the staged expert straight into its cache slot with three D2D memcpys.  The
// callback is called before the bank is recycled (bank reuse waits on
// ev_comp_done, recorded after the callback), so the source pointers are valid.
//
// Slot visibility / event handling:
//   * c->map is updated immediately under c->mu, so later lookups see the hit.
//   * slot_ev is cleared (-1) because this copy was enqueued on compute_stream,
//     which is the same stream every prefill lookup consumer uses.  Leaving a
//     stale copy_stream ring event would make lookups wait on an unrelated
//     admission.
//   * q4_cache_pick_victim() protects every slot touched by the current layer's
//     lookups (slot_prot == c->tick), so hits from this layer are never evicted
//     by a miss staged later in the same layer.  This is extra safety on top of
//     compute_stream's in-order execution (all hit GEMMs are launched first).
static void q4_cache_admit_d2d(q4_exp_cache_t *c, int layer, int ex,
                               const void *d_gate, const void *d_up, const void *d_down,
                               size_t gb, size_t ub, size_t db, cudaStream_t stream) {
    if (!c || !d_gate || !d_down || gb == 0 || db == 0) return;
    if (layer < 0 || layer >= c->n_layers || ex < 0 || ex >= c->n_experts) return;
    if (ub > 0 && !d_up) return;

    pthread_mutex_lock(&c->mu);
    int key = layer * c->n_experts + ex;
    // Already resident, or an async H2D admit for this exact expert is still in
    // flight (it will publish the same mapping when it completes).
    if (c->map[key] >= 0 || c->in_flight[key]) {
        pthread_mutex_unlock(&c->mu);
        return;
    }

    int s = q4_cache_pick_victim(c, c->heat[key]);
    if (s < 0) {
        pthread_mutex_unlock(&c->mu);
        return;
    }

    // q4_cache_pick_victim() leaves the slot as pending (-2).  Publish it now:
    // the D2D copies below are ordered before any later consumer on `stream`.
    c->slot_key[s]  = key;
    c->map[key]     = s;
    c->slot_use[s]  = c->tick;
    c->slot_prot[s] = c->tick;
    c->slot_cnt[s]  = c->heat[key];
    c->slot_ev[s]   = -1; // no copy_stream event: ordering via compute_stream
    if (c->use_2gen) {
        c->slot_gen[s] = 0;
        c->slot_age[s] = 1;
    }
    pthread_mutex_unlock(&c->mu);

    cudaMemcpyAsync(c->d_gate + (size_t)s * c->gate_slot, d_gate, gb,
                    cudaMemcpyDeviceToDevice, stream);
    if (ub > 0) {
        cudaMemcpyAsync(c->d_up + (size_t)s * c->up_slot, d_up, ub,
                        cudaMemcpyDeviceToDevice, stream);
    }
    cudaMemcpyAsync(c->d_down + (size_t)s * c->down_slot, d_down, db,
                    cudaMemcpyDeviceToDevice, stream);
}

// Per-layer callback state for q4_cache_admit_d2d().
typedef struct {
    q4_exp_cache_t *cache;
    int             layer;
    size_t          gb, ub, db;
    uint8_t         allow_admit[256];
} q4_prefill_d2d_cb_t;

static void q4_prefill_on_miss_staged(void *user, int exp_id,
                                      const void *d_gate, const void *d_up,
                                      const void *d_down, cudaStream_t stream) {
    q4_prefill_d2d_cb_t *cb = (q4_prefill_d2d_cb_t *)user;
    if (exp_id < 0 || exp_id >= 256 || !cb->allow_admit[exp_id]) return;
    q4_cache_admit_d2d(cb->cache, cb->layer, exp_id, d_gate, d_up, d_down,
                       cb->gb, cb->ub, cb->db, stream);
}

// PF11: persistent CPU-tail worker.  During streaming prefill the rare miss
// experts (routed to <= TUFF_QWEN4_HYBRID_MAX_TOK tokens) are evaluated on the
// CPU while tuff_prefill_moe_layer() packs and queues the PCIe H2D transfers
// for the heavier misses.  The worker is a dedicated pthread so the CPU-tail
// path never blocks the CUDA submission thread; qwen4_cpu_eval_misses_batch()
// uses its own tuff_cpool (independent of tuff_prefill_moe's packing pool), so
// the two pools run concurrently and each tuff_cpool_run() is mutex-serialized
// per pool (see src/tuff_cpu_pool.c).
typedef struct {
    const q4_layer_t *l;
    const float      *cur;
    int               n_tok;
    const int        *ids;
    const float      *w;
    const int        *n_miss;
    int               n_embd;
    int               inter;
    float            *out;
} q4_hybrid_tail_job_t;

typedef struct {
    pthread_t            th;
    pthread_mutex_t      mu;
    pthread_cond_t       cv;
    q4_hybrid_tail_job_t job;
    int                  has_job;
    int                  done;
    int                  quit;
} q4_hybrid_tail_t;

static void *q4_hybrid_tail_worker(void *arg) {
    q4_hybrid_tail_t *h = (q4_hybrid_tail_t *)arg;
    pthread_mutex_lock(&h->mu);
    for (;;) {
        while (!h->quit && !h->has_job) pthread_cond_wait(&h->cv, &h->mu);
        if (h->quit) break;
        q4_hybrid_tail_job_t job = h->job;
        h->has_job = 0;
        pthread_mutex_unlock(&h->mu);

        qwen4_cpu_eval_misses_batch(job.l, job.cur, job.n_tok, job.ids, job.w,
                                    job.n_miss, job.n_embd, job.inter, job.out);

        pthread_mutex_lock(&h->mu);
        h->done = 1;
        pthread_cond_broadcast(&h->cv);
    }
    pthread_mutex_unlock(&h->mu);
    return NULL;
}

static q4_hybrid_tail_t *q4_hybrid_tail_create(void) {
    q4_hybrid_tail_t *h = (q4_hybrid_tail_t *)calloc(1, sizeof(*h));
    if (!h) return NULL;
    if (pthread_mutex_init(&h->mu, NULL) != 0) { free(h); return NULL; }
    if (pthread_cond_init(&h->cv, NULL) != 0) {
        pthread_mutex_destroy(&h->mu);
        free(h);
        return NULL;
    }
    if (pthread_create(&h->th, NULL, q4_hybrid_tail_worker, h) != 0) {
        pthread_cond_destroy(&h->cv);
        pthread_mutex_destroy(&h->mu);
        free(h);
        return NULL;
    }
    return h;
}

static void q4_hybrid_tail_destroy(q4_hybrid_tail_t *h) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->quit = 1;
    pthread_cond_broadcast(&h->cv);
    pthread_mutex_unlock(&h->mu);
    pthread_join(h->th, NULL);
    pthread_cond_destroy(&h->cv);
    pthread_mutex_destroy(&h->mu);
    free(h);
}

static void q4_hybrid_tail_submit(q4_hybrid_tail_t *h, const q4_hybrid_tail_job_t *job) {
    pthread_mutex_lock(&h->mu);
    h->job = *job;
    h->done = 0;
    h->has_job = 1;
    pthread_cond_broadcast(&h->cv);
    pthread_mutex_unlock(&h->mu);
}

static void q4_hybrid_tail_wait(q4_hybrid_tail_t *h) {
    pthread_mutex_lock(&h->mu);
    while (!h->done) pthread_cond_wait(&h->cv, &h->mu);
    h->done = 0;
    pthread_mutex_unlock(&h->mu);
}


// ============================================================================
// GPU Context & Upload
// ============================================================================

typedef struct {
    void *dev;
    int type;
    int in_dim;
    int out_dim;
} q4_dev_t;

typedef struct {
    q4_dev_t hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    q4_dev_t hc_ffn_norm,  hc_ffn_down_inject,  hc_ffn_up;
    q4_dev_t ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    q4_dev_t attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm;
    q4_dev_t ix_q_proj, ix_k_proj, ix_q_norm, ix_k_norm;
    q4_dev_t attn_qkv_gate, ssm_beta_alpha, ssm_conv1d, ssm_a, ssm_dt_bias, ssm_norm, ssm_out;
    q4_dev_t ffn_gate_inp, ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
} q4_dev_layer_t;

#define Q4_CKPT_MAX  3
#define Q4_QSA_QTILE 16
#define Q4_QSA_SCORE_GRID_MAX 256
static_assert(QSA_ATTN_SPLITS == Q4_SDPA_SPLITS, "QSA split count must match combine kernel");

struct qwen4_gpu_ctx {
    const qwen4_model_t *m;
    int max_seq_len;
    cudaStream_t stream;
    cudaEvent_t ev_router;

    q4_dev_t output_hc_norm, output_hc_down, output_hc_up, output_weight;
    q4_dev_layer_t *layers;

    // Device states (sized for Q4_MAX_BATCH)
    float *d_res_hc, *d_xn, *d_lo_inj, *d_lo_packed, *d_hc_gate, *d_cur, *d_block_out, *d_inject;
    float *d_ple_emb, *d_ple_key, *d_ple_val, *d_ple_gated, *d_ple_norm_conv, *d_ple_conv_hist;
    float *d_qfull, *d_kcur, *d_vcur, *d_q, *d_gate, *d_attn_pre;
    float *d_sdpa_m, *d_sdpa_l, *d_sdpa_o;
    float *d_qkvz, *d_ba, *d_qkv_conv, *d_out_v;
    float *d_r_logits, *d_miss_buf;
    float *d_sg, *d_su, *d_sd, *d_sdot;
    float *d_hit_act;
    float *d_logits, *d_blk_val;
    int   *d_blk_idx, *d_best_tok, *d_hit_slots, *d_hit_tok, *d_top_idx;
    float *d_hit_w, *d_top_w;
    // Grouped-by-slot MoE metadata (sized Q4_MAX_BATCH * 16)
    int   *d_g_slot, *d_g_off, *d_g_len, *d_sorted_tok, *d_sorted_orig;
    float *d_sorted_w, *d_hit_term;
    q4_blk_q8_1 *d_xq8;

    float  *d_conv_pool, *d_ssm_pool;
    size_t  conv_pool_bytes, ssm_pool_bytes, ple_hist_bytes;
    size_t  conv_layer_bytes, ssm_layer_bytes;
    int    *gdn_idx_of_layer;
    float  *d_ckpt_conv[Q4_CKPT_MAX];
    float  *d_ckpt_ssm[Q4_CKPT_MAX];
    float  *d_ckpt_ple[Q4_CKPT_MAX];
    int     ckpt_allocated;
    int     allow_ckpt;
    int     last_batch_n;
    int     last_batch_pos0;

    float  **d_conv_states;
    float  **d_ssm_states;
    void   **d_k_caches;
    void   **d_v_caches;
    int      q8_kv;
    // Qwen4 QSA indexer state (TUFF_QWEN4_QSA, default on when tensors exist)
    int      use_qsa;
    int      max_blocks;
    int      qsa_id_stride;
    float  **d_ix_pooled;   // per layer [max_blocks, 128]
    float  **d_ix_tail;     // per layer [3, 128]
    float   *d_ix_q;        // [Q4_SUB_BATCH, 4*128] indexer query projection / normed+rotated
    float   *d_ix_raw;      // [Q4_SUB_BATCH, 128] raw indexer keys
    float   *d_ix_scores;   // [Q4_QSA_QTILE, max_blocks]
    int     *d_ix_ids;      // [Q4_SUB_BATCH, qsa_id_stride]

    // Pinned host bounce buffers (sized for Q4_MAX_BATCH)
    float *h_inpL, *h_ple_emb, *h_cur, *h_miss_accum, *h_top_w;
    int   *h_top_idx;
    int   *b_hit_slots, *b_hit_tok, *b_miss_ids, *b_uniq_miss, *b_cpu_miss_ids;
    float *b_hit_w, *b_miss_w, *b_cpu_miss_w;
    // PF11: per-(token, rank) miss flag, so hybrid masking never confuses a
    // hit occurrence of an expert with a miss occurrence of the same expert.
    uint8_t *b_pair_miss;
    int   *b_g_slot, *b_g_off, *b_g_len, *b_sorted_tok, *b_sorted_orig;
    float *b_sorted_w;
    int32_t *tok_hist;

    q4_exp_cache_t *cache;

    // NextN MTP (blk.40)
    int has_mtp;
    q4_dev_layer_t mtp_layer;
    q4_dev_t nextn_enorm, nextn_hnorm, nextn_eh_proj;
    q4_dev_t nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up;
    __half *d_mtp_k_cache, *d_mtp_v_cache;
    float  *d_mtp_eh_in, *d_mtp_res_hc;

    // PCIe zero-idle miss split (2 ping-pong sets x 2 slots = 4 slots, ~8.8 MiB VRAM)
    cudaStream_t pcie_stream;
    cudaEvent_t  ev_pcie_h2d, ev_pcie_free[2];
    uint8_t     *h_pcie_stage[2];
    uint8_t     *d_pcie_gate, *d_pcie_up, *d_pcie_down;
    float       *d_pcie_act, *d_pcie_w;
    int         *d_pcie_slots, *d_pcie_tok;
    size_t       pcie_g_slot, pcie_u_slot, pcie_d_slot;
    int          pcie_ping, pcie_enabled;

    // PF6: Tensor-Core streaming MoE prefill engine (lazily created on the first
    // n_tok >= q4_prefill_moe_min_tok() batch so short prompts and decode-only
    // runs never pay for its VRAM).
    tuff_prefill_moe_ctx_t *prefill_moe_ctx;
    int                     prefill_moe_tried;
    // PF11: dedicated pthread running the rare-expert CPU tail concurrently
    // with tuff_prefill_moe_layer()'s PCIe staging.
    q4_hybrid_tail_t       *hybrid_tail;
    // Host-side per-expert pointer tables handed to tuff_prefill_moe_layer():
    // d_* point at LFRU cache slots (hits) or stay NULL (misses); h_* always
    // point at the mmap'ed expert weights.
    const void **d_gate_tbl, **d_up_tbl, **d_down_tbl;
    const void **h_gate_tbl, **h_up_tbl, **h_down_tbl;
    // Packed (token, rank) routing without the 16-wide padding of h_top_idx/w.
    int   *h_topk_ids;
    float *h_topk_w;

    // CUDA Graphs + device position scalar (TUFF_QWEN4_GRAPH, default 1)
    int             *d_pos;
    int              use_graph;
    cudaGraphExec_t  graph_trunk[64];
    cudaGraphExec_t  graph_shexp[64];
    // H57: fused single-token per-layer graph (trunk + 3x D2H, ev_router recorded outside!)
    //      & verify graphs (n_tok=2..4, no pos dep, ev_router recorded outside!)
    cudaGraphExec_t  graph_layer[64];
    int              graph_layer_tried[64];
    cudaGraphExec_t  graph_verify_a[Q4_CKPT_MAX][64]; // GDN Phase A + ckpt
    cudaGraphExec_t  graph_verify_b[Q4_CKPT_MAX][64]; // Phase B (hc_mix + router + topk + 3x D2H)
    cudaGraphExec_t  graph_verify_s[Q4_CKPT_MAX][64]; // Shared expert batched
    int              graph_verify_tried_a[Q4_CKPT_MAX][64];
    int              graph_verify_tried_b[Q4_CKPT_MAX][64];
    int              graph_verify_tried_s[Q4_CKPT_MAX][64];
    // H53 v2: tiny reusable Q8_1+sum16 staging buffers (~64 KiB total)
    int8_t          *d_h53_q;
    float           *d_h53_d;
    float           *d_h53_s16;
    int              h53_cap_floats;
};

static int upload_tensor(const q4_tensor_t *src, q4_dev_t *dst) {
    if (!src->data) { memset(dst, 0, sizeof(*dst)); return 0; }
    dst->type = (int)src->info.type;
    dst->in_dim = (int)src->info.dims[0];
    dst->out_dim = (src->info.n_dims > 1) ? (int)src->info.dims[1] : 1;
    size_t bytes = src->info.size_bytes;
    if (cudaMalloc(&dst->dev, bytes) != cudaSuccess) return -1;
    if (cudaMemcpy(dst->dev, src->data, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    return 0;
}

static inline int q4_dp4a_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_DP4A");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached && !tuff_exact();
}

static inline int q4_merge_proj_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_MERGE_PROJ");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached;
}

static inline int q4_grouped_moe_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_GROUPED_MOE");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached;
}

static inline int q4_batch_moe_h53_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_BATCH_MOE");
        // Opt-in (=1): 84-run randomized A/B was NOISE (+0.69% vs off, -1.6% vs h57)
        // with Q8_1 near-tie drift; 110B unaligned Q3_K blocks cap bandwidth.
        cached = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return cached && q4_dp4a_enabled();
}

static inline int q4_big_graph_h57_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_BIG_GRAPH");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached;
}

static inline int in_dim_ok_h53(int in_dim) {
    return in_dim > 0 && in_dim <= 2048 && (in_dim % QK_K) == 0;
}

static inline int q4_hc_opt_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_HC_OPT");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached;
}

// PF7: batch the per-token HyperConnections / PLE norm launches into 2D-grid
// kernels and give the HC down/up GEMMs tightly-packed strides so they can use
// the Tensor-Core prefill path. Default on; TUFF_QWEN4_HC_BATCH=0 restores the
// per-token loop path (also disabled in exact mode).
static inline int q4_hc_batch_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_HC_BATCH");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached && !tuff_exact();
}

static inline int q4_flash_sdpa_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_FLASH_SDPA");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached;
}

// Qwen4 QSA sparse attention toggle: default on when the GGUF carries indexer
// tensors/metadata (qwen4exp); TUFF_QWEN4_QSA=0 forces the legacy dense GQA
// path for A/B comparison.
static inline int q4_qsa_env_enabled(void) {
    const char *e = getenv("TUFF_QWEN4_QSA");
    if (!e || !e[0]) return 1;
    return atoi(e) != 0;
}

// PF9: prefill LFRU cache admission mode.
//   2 (default): instant D2D via tuff_prefill_moe_layer's on_miss_staged hook
//   1: legacy async CPU memcpy + PCIe H2D via q4_cache_admit
//   0: disabled (clean A/B)
// TUFF_QWEN4_PREFILL_ADMIT selects the mode; values are clamped to 0..2.
static inline int q4_prefill_admit_mode(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_PREFILL_ADMIT");
        int v = (e && e[0]) ? atoi(e) : 2;
        if (v < 0) v = 0;
        if (v > 2) v = 2;
        cached = v;
    }
    return cached;
}

// PF11: Hybrid CPU-tail + PCIe-streaming MoE prefill.  Rare miss experts
// (routed to at most TUFF_QWEN4_HYBRID_MAX_TOK tokens in this chunk) are
// evaluated by the CPU-tail worker while the heavier misses stream over PCIe.
// Default on; TUFF_QWEN4_HYBRID_PREFILL_MOE=0 restores pure PCIe streaming.
// Disabled in exact mode, and requires the PF6 streaming engine to be active.
static inline int q4_hybrid_prefill_moe_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_HYBRID_PREFILL_MOE");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached && !tuff_exact();
}

static inline int q4_hybrid_max_tok(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_HYBRID_MAX_TOK");
        int v = (e && e[0]) ? atoi(e) : 2;
        if (v < 1) v = 1;
        if (v > 16) v = 16;
        cached = v;
    }
    return cached;
}

// PF4: fuse the per-token GDN kernel loop (conv1d + L2 norm + state update)
// into three batch-wide launches. Default on; TUFF_QWEN4_GDN_FUSED=0 restores
// the old per-token loop (also used automatically when checkpoints are on).
static inline int q4_gdn_fused_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_GDN_FUSED");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached;
}

static inline void q4_quantize_if_dp4a(const float *d_x, q4_blk_q8_1 *d_xq8, int in_dim, cudaStream_t stream) {
    if (q4_dp4a_enabled() && d_xq8 != NULL && (in_dim & 31) == 0 && (in_dim >> 5) <= 512) {
        k_quantize_q8_1<<<in_dim >> 5, 32, 0, stream>>>(d_x, d_xq8, in_dim);
    }
}

static void launch_gemv_impl(const q4_dev_t *W, const float *d_x, q4_blk_q8_1 *d_xq8, float *d_y, cudaStream_t stream, int prequantized) {
    int in_dim = W->in_dim;
    int n_rows = W->out_dim;
    int grid = (n_rows + 7) >> 3;
    int use_dp4a = q4_dp4a_enabled() && d_xq8 != NULL && (in_dim & 31) == 0 && (in_dim >> 5) <= 512;
    if (W->type == GGML_TYPE_Q8_0) {
        if (use_dp4a) {
            if (!prequantized) {
                k_quantize_q8_1<<<in_dim >> 5, 32, 0, stream>>>(d_x, d_xq8, in_dim);
            }
            k_gemv_q8_0_q8_1<<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_xq8, d_y, in_dim, n_rows);
        } else {
            k_gemv_q8_0_f32<<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_x, d_y, in_dim, n_rows);
        }
    } else if (W->type == GGML_TYPE_F32) {
        k_gemv_f32<<<grid, 256, 0, stream>>>((const float *)W->dev, d_x, d_y, in_dim, n_rows);
    } else if (W->type == GGML_TYPE_BF16) {
        k_gemv_bf16<<<grid, 256, 0, stream>>>((const uint16_t *)W->dev, d_x, d_y, in_dim, n_rows);
    } else if (W->type == GGML_TYPE_F16) {
        k_gemv_f16<<<grid, 256, 0, stream>>>((const uint16_t *)W->dev, d_x, d_y, in_dim, n_rows);
    } else if (W->type == GGML_TYPE_Q6_K) {
        if (use_dp4a && (in_dim % QK_K) == 0) {
            if (!prequantized) {
                k_quantize_q8_1<<<in_dim >> 5, 32, 0, stream>>>(d_x, d_xq8, in_dim);
            }
            k_gemv_q6_K_q8_1<<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_xq8, d_y, in_dim, n_rows);
        } else {
            k_gemv_q6_K<<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_x, d_y, in_dim, n_rows);
        }
    } else if (W->type == GGML_TYPE_Q5_K) {
        k_gemv_q5_K<<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_x, d_y, in_dim, n_rows);
    } else if (W->type == GGML_TYPE_Q4_K) {
        k_gemv_q4_K<<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_x, d_y, in_dim, n_rows);
    }
}

static void launch_gemv(const q4_dev_t *W, const float *d_x, q4_blk_q8_1 *d_xq8, float *d_y, cudaStream_t stream) {
    launch_gemv_impl(W, d_x, d_xq8, d_y, stream, 0);
}

static void launch_gemv_preq(const q4_dev_t *W, const float *d_x, q4_blk_q8_1 *d_xq8, float *d_y, cudaStream_t stream) {
    launch_gemv_impl(W, d_x, d_xq8, d_y, stream, 1);
}

template <int N_TOK>
static void launch_gemv_batch_n(const q4_dev_t *W, const float *d_x, float *d_y,
                                  int stride_x, int stride_y, cudaStream_t stream) {
    int in_dim = W->in_dim;
    int n_rows = W->out_dim;
    int grid = (n_rows + 7) >> 3;
    if (W->type == GGML_TYPE_Q8_0) {
        k_gemv_q8_0_f32_batch<N_TOK><<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_x, d_y, in_dim, n_rows, stride_x, stride_y);
    } else if (W->type == GGML_TYPE_F32) {
        k_gemv_f32_batch<N_TOK><<<grid, 256, 0, stream>>>((const float *)W->dev, d_x, d_y, in_dim, n_rows, stride_x, stride_y);
    } else if (W->type == GGML_TYPE_BF16) {
        k_gemv_bf16_batch<N_TOK><<<grid, 256, 0, stream>>>((const uint16_t *)W->dev, d_x, d_y, in_dim, n_rows, stride_x, stride_y);
    } else if (W->type == GGML_TYPE_F16) {
        k_gemv_f16_batch<N_TOK><<<grid, 256, 0, stream>>>((const uint16_t *)W->dev, d_x, d_y, in_dim, n_rows, stride_x, stride_y);
    } else if (W->type == GGML_TYPE_Q6_K) {
        k_gemv_q6_K_batch<N_TOK><<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_x, d_y, in_dim, n_rows, stride_x, stride_y);
    } else if (W->type == GGML_TYPE_Q5_K) {
        k_gemv_q5_K_batch<N_TOK><<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_x, d_y, in_dim, n_rows, stride_x, stride_y);
    } else if (W->type == GGML_TYPE_Q4_K) {
        k_gemv_q4_K_batch<N_TOK><<<grid, 256, 0, stream>>>((const uint8_t *)W->dev, d_x, d_y, in_dim, n_rows, stride_x, stride_y);
    }
}

static inline int q4_prefill_gemm_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_PREFILL_GEMM");
        cached = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return cached && !tuff_exact();
}

static inline int q4_prefill_fast_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("TUFF_QWEN4_PREFILL_FAST");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached && !tuff_exact();
}

static inline int q4_prefill_gemm_supports(int w_type, int in_dim) {
    switch (w_type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
            return 1;
        case GGML_TYPE_Q8_0:
            return (in_dim % QK8_0) == 0;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
            return (in_dim % QK_K) == 0;
        case GGML_TYPE_Q2_0:
            return (in_dim % QK2_0) == 0;
        default:
            return 0;
    }
}

// PF6: lazily create the tuff_prefill_moe context on the first batch with
// n_tok >= q4_prefill_moe_min_tok() (default 64).  Shorter prompts stay on the
// zero-setup PF2+PF3 grouped GPU/CPU path, so they never pay the one-time
// streaming-engine allocation cost.  Sizing is derived from the model's largest
// expert footprint so the engine's 2-bank staging + activation scratch always
// fit in the headroom that q4_cache_create() left behind (see the 160 MiB
// reserve there).
static int q4_prefill_moe_ensure(qwen4_gpu_ctx_t *c) {
    if (!c) return 0;
    if (c->prefill_moe_ctx) return 1;
    if (c->prefill_moe_tried) return 0;
    c->prefill_moe_tried = 1;
    if (!q4_prefill_moe_enabled()) return 0;
    if (!c->d_gate_tbl || !c->d_up_tbl || !c->d_down_tbl ||
        !c->h_gate_tbl || !c->h_up_tbl || !c->h_down_tbl ||
        !c->h_topk_ids || !c->h_topk_w || !c->b_pair_miss) {
        return 0;
    }

    const qwen4_model_t *m = c->m;
    const int n_experts = (int)m->expert_count;
    const int k_used    = (int)m->expert_used_count;
    int    max_ffn      = 0;
    size_t max_exp_bytes = 0;

    for (uint32_t i = 0; i < m->block_count; ++i) {
        const q4_layer_t *l = &m->layers[i];
        if (!l->ffn_gate_exps.data || !l->ffn_up_exps.data || !l->ffn_down_exps.data) continue;
        const size_t gb = ggml_row_size((ggml_type_t)l->ffn_gate_exps.info.type, m->n_embd) * (size_t)m->expert_ffn_len;
        const size_t ub = ggml_row_size((ggml_type_t)l->ffn_up_exps.info.type,   m->n_embd) * (size_t)m->expert_ffn_len;
        const size_t db = ggml_row_size((ggml_type_t)l->ffn_down_exps.info.type, m->expert_ffn_len) * (size_t)m->n_embd;
        if ((int)m->expert_ffn_len > max_ffn) max_ffn = (int)m->expert_ffn_len;
        if (gb + ub + db > max_exp_bytes) max_exp_bytes = gb + ub + db;
    }
    if (n_experts <= 0 || k_used <= 0 || k_used > 16 || max_ffn <= 0 || max_exp_bytes == 0) {
        return 0;
    }

    c->prefill_moe_ctx = tuff_prefill_moe_ctx_create(
        Q4_MAX_BATCH, k_used, n_experts, max_ffn, max_exp_bytes);
    if (!c->prefill_moe_ctx) {
        fprintf(stderr, "[qwen4_gpu] PF6: tuff_prefill_moe ctx creation failed (need ~%.1f MiB); "
                        "using PF2+PF3 fallback\n", (double)max_exp_bytes / (1024.0 * 1024.0));
        return 0;
    }
    fprintf(stderr, "[qwen4_gpu] PF6: Tensor-Core streaming MoE prefill enabled "
                    "(S<=%d k=%d experts=%d ffn=%d expert=%.2f MiB)\n",
            Q4_MAX_BATCH, k_used, n_experts, max_ffn, (double)max_exp_bytes / (1024.0 * 1024.0));
    return 1;
}

static void launch_gemv_batch(const q4_dev_t *W, const float *d_x, float *d_y,
                              int n_tok, int stride_x, int stride_y, cudaStream_t stream) {
    int in_dim = W->in_dim;
    int n_rows = W->out_dim;
    if (n_tok >= 4 && (q4_prefill_gemm_enabled() || q4_prefill_fast_enabled()) &&
        stride_x == in_dim && stride_y == n_rows &&
        q4_prefill_gemm_supports(W->type, in_dim)) {
        tuff_prefill_gemm_dense(W->type, W->dev, d_x, d_y, n_tok, in_dim, n_rows, 0, stream);
        return;
    }
    int off = 0;
    while (off < n_tok) {
        int ch = n_tok - off;
        if (ch > 4) ch = 4;
        const float *xp = d_x + (size_t)off * stride_x;
        float       *yp = d_y + (size_t)off * stride_y;
        if (ch == 1)      launch_gemv(W, xp, NULL, yp, stream);
        else if (ch == 2) launch_gemv_batch_n<2>(W, xp, yp, stride_x, stride_y, stream);
        else if (ch == 3) launch_gemv_batch_n<3>(W, xp, yp, stride_x, stride_y, stream);
        else              launch_gemv_batch_n<4>(W, xp, yp, stride_x, stride_y, stream);
        off += ch;
    }
}

qwen4_gpu_ctx_t* qwen4_gpu_init(const qwen4_model_t *m, int max_seq_len) {
    if (getenv("TUFF_QWEN4_CPU") && strcmp(getenv("TUFF_QWEN4_CPU"), "1") == 0) return NULL;
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) return NULL;

    qwen4_gpu_ctx_t *c = (qwen4_gpu_ctx_t *)calloc(1, sizeof(qwen4_gpu_ctx_t));
    c->m = m;
    c->max_seq_len = max_seq_len > 0 ? max_seq_len : 2048;
    c->max_blocks = c->max_seq_len / QSA_IDX_BLOCK + 1;
    c->qsa_id_stride = QSA_TOPK_CELLS + QSA_IDX_BLOCK;
    {
        const int qsa_env = q4_qsa_env_enabled();
        const int qsa_geom = (m->idx_head_count == QSA_IDX_HEADS &&
                              m->idx_key_length == QSA_IDX_DIM &&
                              m->idx_top_k == QSA_TOPK_CELLS &&
                              m->idx_block == QSA_IDX_BLOCK &&
                              m->qsa_layer_count > 0);
        c->use_qsa = (qsa_env && qsa_geom) ? 1 : 0;
    }
    Q4_CUDA_CHECK(cudaStreamCreate(&c->stream));
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&c->ev_router, cudaEventDisableTiming));

    if (upload_tensor(&m->output_hc_norm, &c->output_hc_norm) ||
        upload_tensor(&m->output_hc_down, &c->output_hc_down) ||
        upload_tensor(&m->output_hc_up,   &c->output_hc_up)   ||
        upload_tensor(&m->output_weight,  &c->output_weight)) {
        qwen4_gpu_free(c); return NULL;
    }

    const char *mtp_env = getenv("TUFF_QWEN4_MTP");
    int want_mtp = (mtp_env && strcmp(mtp_env, "1") == 0) ? 1 : 0;
    const char *ckpt_env = getenv("TUFF_QWEN4_CKPTS");
    c->allow_ckpt = want_mtp || (ckpt_env && strcmp(ckpt_env, "1") == 0);

    c->layers = (q4_dev_layer_t *)calloc(m->block_count, sizeof(q4_dev_layer_t));
    uint32_t n_upload = m->block_count + ((m->nextn_predict_layers > 0 && want_mtp) ? 1 : 0);
    for (uint32_t idx = 0; idx < n_upload; ++idx) {
        const q4_layer_t *s = (idx < m->block_count) ? &m->layers[idx] : &m->mtp_layer;
        q4_dev_layer_t *d = (idx < m->block_count) ? &c->layers[idx] : &c->mtp_layer;
        int err = 0;
        err |= upload_tensor(&s->hc_attn_norm,        &d->hc_attn_norm);
        err |= upload_tensor(&s->hc_attn_down_inject, &d->hc_attn_down_inject);
        err |= upload_tensor(&s->hc_attn_up,          &d->hc_attn_up);
        err |= upload_tensor(&s->hc_ffn_norm,         &d->hc_ffn_norm);
        err |= upload_tensor(&s->hc_ffn_down_inject,  &d->hc_ffn_down_inject);
        err |= upload_tensor(&s->hc_ffn_up,           &d->hc_ffn_up);
        if (s->is_ple) {
            err |= upload_tensor(&s->ple_key,        &d->ple_key);
            err |= upload_tensor(&s->ple_value,      &d->ple_value);
            err |= upload_tensor(&s->ple_norm_key,   &d->ple_norm_key);
            err |= upload_tensor(&s->ple_norm_query, &d->ple_norm_query);
            err |= upload_tensor(&s->ple_norm_conv,  &d->ple_norm_conv);
            err |= upload_tensor(&s->ple_conv1d,     &d->ple_conv1d);
        }
        if (s->is_attn) {
            err |= upload_tensor(&s->attn_q,      &d->attn_q);
            err |= upload_tensor(&s->attn_k,      &d->attn_k);
            err |= upload_tensor(&s->attn_v,      &d->attn_v);
            err |= upload_tensor(&s->attn_output, &d->attn_output);
            err |= upload_tensor(&s->attn_q_norm, &d->attn_q_norm);
            err |= upload_tensor(&s->attn_k_norm, &d->attn_k_norm);
            if (c->use_qsa && s->is_qsa) {
                err |= upload_tensor(&s->ix_q_proj, &d->ix_q_proj);
                err |= upload_tensor(&s->ix_k_proj, &d->ix_k_proj);
                err |= upload_tensor(&s->ix_q_norm, &d->ix_q_norm);
                err |= upload_tensor(&s->ix_k_norm, &d->ix_k_norm);
            }
        } else {
            err |= upload_tensor(&s->attn_qkv_gate,  &d->attn_qkv_gate);
            err |= upload_tensor(&s->ssm_beta_alpha, &d->ssm_beta_alpha);
            err |= upload_tensor(&s->ssm_conv1d,     &d->ssm_conv1d);
            err |= upload_tensor(&s->ssm_a,          &d->ssm_a);
            err |= upload_tensor(&s->ssm_dt_bias,    &d->ssm_dt_bias);
            err |= upload_tensor(&s->ssm_norm,       &d->ssm_norm);
            err |= upload_tensor(&s->ssm_out,        &d->ssm_out);
        }
        err |= upload_tensor(&s->ffn_gate_inp,       &d->ffn_gate_inp);
        err |= upload_tensor(&s->ffn_gate_inp_shexp, &d->ffn_gate_inp_shexp);
        err |= upload_tensor(&s->ffn_gate_shexp,     &d->ffn_gate_shexp);
        err |= upload_tensor(&s->ffn_up_shexp,       &d->ffn_up_shexp);
        err |= upload_tensor(&s->ffn_down_shexp,     &d->ffn_down_shexp);
        if (idx == m->block_count) {
            err |= upload_tensor(&s->nextn_enorm,        &c->nextn_enorm);
            err |= upload_tensor(&s->nextn_hnorm,        &c->nextn_hnorm);
            err |= upload_tensor(&s->nextn_eh_proj,      &c->nextn_eh_proj);
            err |= upload_tensor(&s->nextn_hc_head_norm, &c->nextn_hc_head_norm);
            err |= upload_tensor(&s->nextn_hc_head_down, &c->nextn_hc_head_down);
            err |= upload_tensor(&s->nextn_hc_head_up,   &c->nextn_hc_head_up);
            if (!err) c->has_mtp = 1;
        }
        if (err) { qwen4_gpu_free(c); return NULL; }
    }

    uint32_t hc_dim = m->hc_count * m->n_embd;
    // PF13: full-batch trunk state (lives across the whole layer).
    Q4_CUDA_CHECK(cudaMalloc(&c->d_res_hc, Q4_MAX_BATCH * hc_dim * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_cur, Q4_MAX_BATCH * m->n_embd * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_block_out, Q4_MAX_BATCH * m->n_embd * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_inject, Q4_MAX_BATCH * 16 * sizeof(float)));
    // PF13: micro-slice transient scratch (only one Q4_SUB_BATCH slice is live).
    Q4_CUDA_CHECK(cudaMalloc(&c->d_xn, Q4_SUB_BATCH * hc_dim * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_lo_inj, Q4_SUB_BATCH * 512 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_lo_packed, Q4_SUB_BATCH * 512 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_hc_gate, Q4_SUB_BATCH * hc_dim * sizeof(float)));

    size_t ple_emb_stride = (size_t)m->ple_n_heads * m->ple_head_dim + 1;
    Q4_CUDA_CHECK(cudaMalloc(&c->d_ple_emb, Q4_SUB_BATCH * ple_emb_stride * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_ple_key, Q4_SUB_BATCH * hc_dim * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_ple_val, Q4_SUB_BATCH * m->n_embd * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_ple_gated, Q4_SUB_BATCH * hc_dim * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_ple_norm_conv, Q4_SUB_BATCH * hc_dim * sizeof(float)));
    uint32_t ple_hist = (m->ple_conv_kernel > 0 ? m->ple_conv_kernel - 1 : 3) * m->ple_ngram_size;
    c->ple_hist_bytes = (size_t)ple_hist * hc_dim * sizeof(float);
    Q4_CUDA_CHECK(cudaMalloc(&c->d_ple_conv_hist, c->ple_hist_bytes));
    cudaMemset(c->d_ple_conv_hist, 0, c->ple_hist_bytes);

    Q4_CUDA_CHECK(cudaMalloc(&c->d_qfull, Q4_SUB_BATCH * 16384 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_kcur, Q4_SUB_BATCH * 512 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_vcur, Q4_SUB_BATCH * 512 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_q, Q4_SUB_BATCH * 4096 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_gate, Q4_SUB_BATCH * 4096 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_attn_pre, Q4_SUB_BATCH * 4096 * sizeof(float)));
    // PF9: only one token's SDPA scratch is live at a time.  The FlashDecoding
    // split path is single-token by construction, and the per-token fallback
    // loop below reuses this slot sequentially on c->stream.
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sdpa_m, (size_t)m->head_count * Q4_SDPA_SPLITS * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sdpa_l, (size_t)m->head_count * Q4_SDPA_SPLITS * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sdpa_o, (size_t)m->head_count * Q4_SDPA_SPLITS * m->key_length * sizeof(float)));

    Q4_CUDA_CHECK(cudaMalloc(&c->d_qkvz, Q4_SUB_BATCH * 12288 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_ba, Q4_SUB_BATCH * 64 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_qkv_conv, Q4_SUB_BATCH * 8192 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_out_v, Q4_SUB_BATCH * 4096 * sizeof(float)));

    // Router logits are written for the full batch (consumed by top-k in a
    // second phase); size by the widest router output so the micro-sliced
    // stores stay contiguous.
    int router_cols = 256;
    for (uint32_t i = 0; i < m->block_count; ++i) {
        if (c->layers[i].ffn_gate_inp.out_dim > router_cols) router_cols = c->layers[i].ffn_gate_inp.out_dim;
    }
    if (c->has_mtp && c->mtp_layer.ffn_gate_inp.out_dim > router_cols) router_cols = c->mtp_layer.ffn_gate_inp.out_dim;
    Q4_CUDA_CHECK(cudaMalloc(&c->d_r_logits, (size_t)Q4_MAX_BATCH * router_cols * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_miss_buf, Q4_MAX_BATCH * m->n_embd * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sg, Q4_SUB_BATCH * m->expert_ffn_len * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_su, Q4_SUB_BATCH * m->expert_ffn_len * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sd, Q4_MAX_BATCH * m->n_embd * sizeof(float)));
    // The generic batched path keeps 4 shared-expert gate outputs per token; the fast path
    // uses the model's ffn_gate_inp_shexp.out_dim stride.  Size for the larger of the two.
    int sdot_cols = 4;
    for (uint32_t i = 0; i < m->block_count; ++i) {
        if (c->layers[i].ffn_gate_inp_shexp.out_dim > sdot_cols) sdot_cols = c->layers[i].ffn_gate_inp_shexp.out_dim;
    }
    if (c->has_mtp && c->mtp_layer.ffn_gate_inp_shexp.out_dim > sdot_cols) sdot_cols = c->mtp_layer.ffn_gate_inp_shexp.out_dim;
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sdot, (size_t)Q4_MAX_BATCH * sdot_cols * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_hit_act, Q4_MAX_BATCH * 16 * m->expert_ffn_len * sizeof(float)));

    Q4_CUDA_CHECK(cudaMalloc(&c->d_logits, 4 * m->vocab_size * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_blk_val, 256 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_blk_idx, 256 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_best_tok, Q4_MAX_BATCH * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_hit_slots, Q4_MAX_BATCH * 16 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_hit_tok, Q4_MAX_BATCH * 16 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_hit_w, Q4_MAX_BATCH * 16 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_g_slot, Q4_MAX_BATCH * 16 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_g_off, Q4_MAX_BATCH * 16 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_g_len, Q4_MAX_BATCH * 16 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sorted_tok, Q4_MAX_BATCH * 16 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sorted_orig, Q4_MAX_BATCH * 16 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_sorted_w, Q4_MAX_BATCH * 16 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_hit_term, Q4_MAX_BATCH * 16 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_top_idx, Q4_MAX_BATCH * 16 * sizeof(int)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_top_w, Q4_MAX_BATCH * 16 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_xq8, 512 * sizeof(q4_blk_q8_1)));
    Q4_CUDA_CHECK(cudaMalloc(&c->d_pos, sizeof(int)));
    {
        const char *gr_env = getenv("TUFF_QWEN4_GRAPH");
        c->use_graph = (gr_env && strcmp(gr_env, "0") == 0) ? 0 : 1;
    }

    c->d_conv_states = (float **)calloc(m->block_count, sizeof(float *));
    c->d_ssm_states  = (float **)calloc(m->block_count, sizeof(float *));
    c->d_k_caches    = (void **)calloc(m->block_count, sizeof(void *));
    c->d_v_caches    = (void **)calloc(m->block_count, sizeof(void *));
    c->gdn_idx_of_layer = (int *)malloc(m->block_count * sizeof(int));

    uint32_t conv_ch = m->ssm_state_size * m->ssm_group_count * 2 + m->ssm_state_size * m->ssm_time_step_rank;
    uint32_t kv_dim  = m->head_count_kv * m->key_length;
    {
        const char *q8kv_env = getenv("TUFF_QWEN4_Q8KV");
        int want_q8kv = (!tuff_exact() && q8kv_env && strcmp(q8kv_env, "1") == 0) ? 1 : 0;
        c->q8_kv = (want_q8kv && (kv_dim % QK8_0) == 0 && (m->key_length % QK8_0) == 0) ? 1 : 0;
    }
    size_t kv_cache_bytes = c->q8_kv
        ? (size_t)c->max_seq_len * (kv_dim / QK8_0) * sizeof(q4_blk_q8_0)
        : (size_t)c->max_seq_len * kv_dim * sizeof(__half);
    c->conv_layer_bytes = (size_t)(m->ssm_conv_kernel - 1) * conv_ch * sizeof(float);
    c->ssm_layer_bytes  = (size_t)m->ssm_time_step_rank * m->ssm_state_size * m->ssm_state_size * sizeof(float);
    int n_gdn = 0;
    for (uint32_t i = 0; i < m->block_count; ++i) {
        if (!m->layers[i].is_attn) c->gdn_idx_of_layer[i] = n_gdn++;
        else c->gdn_idx_of_layer[i] = -1;
    }
    c->conv_pool_bytes = (size_t)n_gdn * c->conv_layer_bytes;
    c->ssm_pool_bytes  = (size_t)n_gdn * c->ssm_layer_bytes;
    if (n_gdn > 0) {
        Q4_CUDA_CHECK(cudaMalloc(&c->d_conv_pool, c->conv_pool_bytes));
        Q4_CUDA_CHECK(cudaMalloc(&c->d_ssm_pool,  c->ssm_pool_bytes));
        cudaMemset(c->d_conv_pool, 0, c->conv_pool_bytes);
        cudaMemset(c->d_ssm_pool,  0, c->ssm_pool_bytes);
    }
    for (uint32_t i = 0; i < m->block_count; ++i) {
        if (m->layers[i].is_attn) {
            Q4_CUDA_CHECK(cudaMalloc(&c->d_k_caches[i], kv_cache_bytes));
            Q4_CUDA_CHECK(cudaMalloc(&c->d_v_caches[i], kv_cache_bytes));
            cudaMemset(c->d_k_caches[i], 0, kv_cache_bytes);
            cudaMemset(c->d_v_caches[i], 0, kv_cache_bytes);
        } else {
            int g = c->gdn_idx_of_layer[i];
            c->d_conv_states[i] = (float *)((uint8_t *)c->d_conv_pool + (size_t)g * c->conv_layer_bytes);
            c->d_ssm_states[i]  = (float *)((uint8_t *)c->d_ssm_pool  + (size_t)g * c->ssm_layer_bytes);
        }
    }

    cudaMallocHost(&c->h_inpL, Q4_MAX_BATCH * m->n_embd * sizeof(float));
    cudaMallocHost(&c->h_ple_emb, Q4_SUB_BATCH * ple_emb_stride * sizeof(float));
    cudaMallocHost(&c->h_cur, Q4_MAX_BATCH * m->n_embd * sizeof(float));
    cudaMallocHost(&c->h_miss_accum, Q4_MAX_BATCH * m->n_embd * sizeof(float));
    cudaMallocHost(&c->h_top_idx, Q4_MAX_BATCH * 16 * sizeof(int));
    cudaMallocHost(&c->h_top_w, Q4_MAX_BATCH * 16 * sizeof(float));
    // PF6: per-expert pointer tables + packed routing for tuff_prefill_moe_layer().
    c->d_gate_tbl = (const void **)malloc((size_t)m->expert_count * sizeof(void *));
    c->d_up_tbl   = (const void **)malloc((size_t)m->expert_count * sizeof(void *));
    c->d_down_tbl = (const void **)malloc((size_t)m->expert_count * sizeof(void *));
    c->h_gate_tbl = (const void **)malloc((size_t)m->expert_count * sizeof(void *));
    c->h_up_tbl   = (const void **)malloc((size_t)m->expert_count * sizeof(void *));
    c->h_down_tbl = (const void **)malloc((size_t)m->expert_count * sizeof(void *));
    c->h_topk_ids = (int *)malloc((size_t)Q4_MAX_BATCH * 16 * sizeof(int));
    c->h_topk_w   = (float *)malloc((size_t)Q4_MAX_BATCH * 16 * sizeof(float));
    c->b_hit_slots    = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_hit_tok      = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_hit_w        = (float *)malloc(Q4_MAX_BATCH * 16 * sizeof(float));
    c->b_g_slot       = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_g_off        = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_g_len        = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_sorted_tok   = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_sorted_orig  = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_sorted_w     = (float *)malloc(Q4_MAX_BATCH * 16 * sizeof(float));
    c->b_miss_ids     = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_miss_w       = (float *)malloc(Q4_MAX_BATCH * 16 * sizeof(float));
    c->b_uniq_miss    = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_cpu_miss_ids = (int *)malloc(Q4_MAX_BATCH * 16 * sizeof(int));
    c->b_cpu_miss_w   = (float *)malloc(Q4_MAX_BATCH * 16 * sizeof(float));
    c->b_pair_miss    = (uint8_t *)calloc((size_t)Q4_MAX_BATCH * 16, sizeof(uint8_t));
    c->tok_hist = (int32_t *)calloc((size_t)c->max_seq_len, sizeof(int32_t));

    if (c->has_mtp) {
        Q4_CUDA_CHECK(cudaMalloc(&c->d_mtp_k_cache, (size_t)c->max_seq_len * kv_dim * sizeof(__half)));
        Q4_CUDA_CHECK(cudaMalloc(&c->d_mtp_v_cache, (size_t)c->max_seq_len * kv_dim * sizeof(__half)));
        cudaMemset(c->d_mtp_k_cache, 0, (size_t)c->max_seq_len * kv_dim * sizeof(__half));
        cudaMemset(c->d_mtp_v_cache, 0, (size_t)c->max_seq_len * kv_dim * sizeof(__half));
        Q4_CUDA_CHECK(cudaMalloc(&c->d_mtp_eh_in, (size_t)m->hc_count * 2 * m->n_embd * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&c->d_mtp_res_hc, (size_t)m->hc_count * m->n_embd * sizeof(float)));
    }

    // Qwen4 QSA indexer state: per-layer pooled blocks + raw tail, plus shared
    // projection/score/selection scratch.  Allocated before q4_cache_create so
    // the expert cache shrinks by exactly the added VRAM.
    if (c->use_qsa) {
        const size_t pooled_bytes = (size_t)c->max_blocks * QSA_IDX_DIM * sizeof(float);
        const size_t tail_bytes = (size_t)(QSA_IDX_BLOCK - 1) * QSA_IDX_DIM * sizeof(float);
        c->d_ix_pooled = (float **)calloc((size_t)m->block_count + 1, sizeof(float *));
        c->d_ix_tail = (float **)calloc((size_t)m->block_count + 1, sizeof(float *));
        int n_qsa_states = 0;
        for (uint32_t idx = 0; idx <= m->block_count; ++idx) {
            if (idx == m->block_count && !c->has_mtp) continue;
            const q4_layer_t *l = (idx < m->block_count) ? &m->layers[idx] : &m->mtp_layer;
            if (!l->is_qsa) continue;
            Q4_CUDA_CHECK(cudaMalloc(&c->d_ix_pooled[idx], pooled_bytes));
            Q4_CUDA_CHECK(cudaMalloc(&c->d_ix_tail[idx], tail_bytes));
            cudaMemset(c->d_ix_pooled[idx], 0, pooled_bytes);
            cudaMemset(c->d_ix_tail[idx], 0, tail_bytes);
            n_qsa_states++;
        }
        Q4_CUDA_CHECK(cudaMalloc(&c->d_ix_q, (size_t)Q4_SUB_BATCH * QSA_IDX_HEADS * QSA_IDX_DIM * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&c->d_ix_raw, (size_t)Q4_SUB_BATCH * QSA_IDX_DIM * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&c->d_ix_scores, (size_t)Q4_QSA_QTILE * (size_t)c->max_blocks * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&c->d_ix_ids, (size_t)Q4_SUB_BATCH * (size_t)c->qsa_id_stride * sizeof(int)));
        const double pooled_mib = (double)n_qsa_states * (double)pooled_bytes / (1024.0 * 1024.0);
        const double scratch_mib = ((double)Q4_SUB_BATCH * QSA_IDX_HEADS * QSA_IDX_DIM +
                                    (double)Q4_SUB_BATCH * QSA_IDX_DIM +
                                    (double)Q4_QSA_QTILE * (double)c->max_blocks) * sizeof(float) / (1024.0 * 1024.0) +
                                   ((double)Q4_SUB_BATCH * (double)c->qsa_id_stride * sizeof(int)) / (1024.0 * 1024.0);
        fprintf(stderr, "[qwen4_gpu] QSA enabled: %d indexer layers, pooled cache %.1f MiB (%.1f MiB/layer), scratch %.1f MiB\n",
                n_qsa_states, pooled_mib, (double)pooled_bytes / (1024.0 * 1024.0), scratch_mib);
    } else {
        fprintf(stderr, "[qwen4_gpu] QSA disabled (TUFF_QWEN4_QSA=0 or no indexer tensors/unsupported geometry)\n");
    }

    c->cache = (getenv("TUFF_QWEN4_NO_CACHE") && strcmp(getenv("TUFF_QWEN4_NO_CACHE"), "1") == 0)
                   ? NULL
                   : q4_cache_create(m, c->has_mtp, c->allow_ckpt);

    // Initialize PCIe miss split (4 slots total)
    {
        const char *ps = getenv("TUFF_QWEN4_PCIE_SPLIT");
        c->pcie_enabled = (ps && strcmp(ps, "1") == 0) ? 1 : 0;
        if (c->pcie_enabled) {
            size_t pg = 0, pu = 0, pd = 0;
            for (uint32_t i = 0; i < m->block_count; ++i) {
                size_t gb = ggml_row_size((ggml_type_t)m->layers[i].ffn_gate_exps.info.type, m->n_embd) * m->expert_ffn_len;
                size_t ub = ggml_row_size((ggml_type_t)m->layers[i].ffn_up_exps.info.type,   m->n_embd) * m->expert_ffn_len;
                size_t db = ggml_row_size((ggml_type_t)m->layers[i].ffn_down_exps.info.type, m->expert_ffn_len) * m->n_embd;
                if (gb > pg) pg = gb;
                if (ub > pu) pu = ub;
                if (db > pd) pd = db;
            }
            c->pcie_g_slot = pg; c->pcie_u_slot = pu; c->pcie_d_slot = pd;
            size_t slot_b = pg + pu + pd;
            if (cudaStreamCreateWithFlags(&c->pcie_stream, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&c->ev_pcie_h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&c->ev_pcie_free[0], cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&c->ev_pcie_free[1], cudaEventDisableTiming) == cudaSuccess &&
                cudaMallocHost(&c->h_pcie_stage[0], 2 * slot_b) == cudaSuccess &&
                cudaMallocHost(&c->h_pcie_stage[1], 2 * slot_b) == cudaSuccess &&
                cudaMalloc(&c->d_pcie_gate, 4 * pg) == cudaSuccess &&
                cudaMalloc(&c->d_pcie_up,   4 * pu) == cudaSuccess &&
                cudaMalloc(&c->d_pcie_down, 4 * pd) == cudaSuccess &&
                cudaMalloc(&c->d_pcie_act,  8 * m->expert_ffn_len * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&c->d_pcie_slots, 8 * sizeof(int)) == cudaSuccess &&
                cudaMalloc(&c->d_pcie_tok,   8 * sizeof(int)) == cudaSuccess &&
                cudaMalloc(&c->d_pcie_w,     8 * sizeof(float)) == cudaSuccess) {
            } else {
                c->pcie_enabled = 0;
            }
        }
    }

    fprintf(stderr, "[qwen4_gpu] Initialized GPU trunk (VRAM used: %.1f MiB)\n",
            0.0);
    return c;
}

void qwen4_gpu_reset(qwen4_gpu_ctx_t *c) {
    if (!c) return;
    const qwen4_model_t *m = c->m;
    uint32_t hc_dim = m->hc_count * m->n_embd;
    uint32_t ple_hist = (m->ple_conv_kernel > 0 ? m->ple_conv_kernel - 1 : 3) * m->ple_ngram_size;
    cudaMemsetAsync(c->d_ple_conv_hist, 0, (size_t)ple_hist * hc_dim * sizeof(float), c->stream);
    uint32_t conv_ch = m->ssm_state_size * m->ssm_group_count * 2 + m->ssm_state_size * m->ssm_time_step_rank;
    uint32_t kv_dim  = m->head_count_kv * m->key_length;
    size_t kv_cache_bytes = c->q8_kv
        ? (size_t)c->max_seq_len * (kv_dim / QK8_0) * sizeof(q4_blk_q8_0)
        : (size_t)c->max_seq_len * kv_dim * sizeof(__half);
    for (uint32_t i = 0; i < m->block_count; ++i) {
        if (c->d_k_caches[i]) cudaMemsetAsync(c->d_k_caches[i], 0, kv_cache_bytes, c->stream);
        if (c->d_v_caches[i]) cudaMemsetAsync(c->d_v_caches[i], 0, kv_cache_bytes, c->stream);
        if (c->d_conv_states[i]) cudaMemsetAsync(c->d_conv_states[i], 0, (size_t)(m->ssm_conv_kernel - 1) * conv_ch * sizeof(float), c->stream);
        if (c->d_ssm_states[i]) cudaMemsetAsync(c->d_ssm_states[i], 0, (size_t)m->ssm_time_step_rank * m->ssm_state_size * m->ssm_state_size * sizeof(float), c->stream);
        if (c->use_qsa && c->d_ix_tail && c->d_ix_tail[i])
            cudaMemsetAsync(c->d_ix_tail[i], 0, (size_t)(QSA_IDX_BLOCK - 1) * QSA_IDX_DIM * sizeof(float), c->stream);
    }
    if (c->has_mtp) {
        if (c->d_mtp_k_cache) cudaMemsetAsync(c->d_mtp_k_cache, 0, (size_t)c->max_seq_len * kv_dim * sizeof(__half), c->stream);
        if (c->d_mtp_v_cache) cudaMemsetAsync(c->d_mtp_v_cache, 0, (size_t)c->max_seq_len * kv_dim * sizeof(__half), c->stream);
        if (c->use_qsa && c->d_ix_tail && c->d_ix_tail[m->block_count])
            cudaMemsetAsync(c->d_ix_tail[m->block_count], 0, (size_t)(QSA_IDX_BLOCK - 1) * QSA_IDX_DIM * sizeof(float), c->stream);
    }
    cudaStreamSynchronize(c->stream);
}

static void free_dev_layer(q4_dev_layer_t *d) {
    q4_dev_t *arr = (q4_dev_t *)d;
    int n = (int)(sizeof(*d) / sizeof(q4_dev_t));
    for (int i = 0; i < n; ++i) {
        if (arr[i].dev) cudaFree(arr[i].dev);
    }
}

void qwen4_gpu_free(qwen4_gpu_ctx_t *c) {
    if (!c) return;
    // PF11: join the CPU-tail worker before releasing any host scratch it uses.
    if (c->hybrid_tail) {
        q4_hybrid_tail_destroy(c->hybrid_tail);
        c->hybrid_tail = NULL;
    }
    if (c->prefill_moe_ctx) {
        tuff_prefill_moe_ctx_free(c->prefill_moe_ctx);
        c->prefill_moe_ctx = NULL;
    }
    if (c->cache) q4_cache_free(c->cache);
    if (c->d_ix_pooled) {
        for (uint32_t i = 0; i <= c->m->block_count; ++i)
            if (c->d_ix_pooled[i]) cudaFree(c->d_ix_pooled[i]);
        free(c->d_ix_pooled);
    }
    if (c->d_ix_tail) {
        for (uint32_t i = 0; i <= c->m->block_count; ++i)
            if (c->d_ix_tail[i]) cudaFree(c->d_ix_tail[i]);
        free(c->d_ix_tail);
    }
    if (c->d_ix_q) cudaFree(c->d_ix_q);
    if (c->d_ix_raw) cudaFree(c->d_ix_raw);
    if (c->d_ix_scores) cudaFree(c->d_ix_scores);
    if (c->d_ix_ids) cudaFree(c->d_ix_ids);
    if (c->layers) {
        for (uint32_t i = 0; i < c->m->block_count; ++i) {
            free_dev_layer(&c->layers[i]);
            if (c->d_k_caches    && c->d_k_caches[i])    cudaFree(c->d_k_caches[i]);
            if (c->d_v_caches    && c->d_v_caches[i])    cudaFree(c->d_v_caches[i]);
        }
        free(c->layers);
    }
    if (c->has_mtp) {
        free_dev_layer(&c->mtp_layer);
        if (c->nextn_enorm.dev)        cudaFree(c->nextn_enorm.dev);
        if (c->nextn_hnorm.dev)        cudaFree(c->nextn_hnorm.dev);
        if (c->nextn_eh_proj.dev)      cudaFree(c->nextn_eh_proj.dev);
        if (c->nextn_hc_head_norm.dev) cudaFree(c->nextn_hc_head_norm.dev);
        if (c->nextn_hc_head_down.dev) cudaFree(c->nextn_hc_head_down.dev);
        if (c->nextn_hc_head_up.dev)   cudaFree(c->nextn_hc_head_up.dev);
        if (c->d_mtp_k_cache) cudaFree(c->d_mtp_k_cache);
        if (c->d_mtp_v_cache) cudaFree(c->d_mtp_v_cache);
        if (c->d_mtp_eh_in)   cudaFree(c->d_mtp_eh_in);
        if (c->d_mtp_res_hc)  cudaFree(c->d_mtp_res_hc);
    }
    if (c->d_conv_pool) cudaFree(c->d_conv_pool);
    if (c->d_ssm_pool)  cudaFree(c->d_ssm_pool);
    for (int i = 0; i < Q4_CKPT_MAX; ++i) {
        if (c->d_ckpt_conv[i]) cudaFree(c->d_ckpt_conv[i]);
        if (c->d_ckpt_ssm[i])  cudaFree(c->d_ckpt_ssm[i]);
        if (c->d_ckpt_ple[i])  cudaFree(c->d_ckpt_ple[i]);
    }
    free(c->gdn_idx_of_layer);
    free(c->d_conv_states); free(c->d_ssm_states); free(c->d_k_caches); free(c->d_v_caches);
    if (c->output_hc_norm.dev) cudaFree(c->output_hc_norm.dev);
    if (c->output_hc_down.dev) cudaFree(c->output_hc_down.dev);
    if (c->output_hc_up.dev)   cudaFree(c->output_hc_up.dev);
    if (c->output_weight.dev)  cudaFree(c->output_weight.dev);

    cudaFree(c->d_res_hc); cudaFree(c->d_xn); cudaFree(c->d_lo_inj); cudaFree(c->d_lo_packed); cudaFree(c->d_hc_gate);
    cudaFree(c->d_cur); cudaFree(c->d_block_out); cudaFree(c->d_inject);
    cudaFree(c->d_ple_emb); cudaFree(c->d_ple_key); cudaFree(c->d_ple_val);
    cudaFree(c->d_ple_gated); cudaFree(c->d_ple_norm_conv); cudaFree(c->d_ple_conv_hist);
    cudaFree(c->d_qfull); cudaFree(c->d_kcur); cudaFree(c->d_vcur);
    cudaFree(c->d_q); cudaFree(c->d_gate); cudaFree(c->d_attn_pre);
    cudaFree(c->d_sdpa_m); cudaFree(c->d_sdpa_l); cudaFree(c->d_sdpa_o);
    cudaFree(c->d_qkvz); cudaFree(c->d_ba); cudaFree(c->d_qkv_conv); cudaFree(c->d_out_v);
    cudaFree(c->d_r_logits); cudaFree(c->d_miss_buf);
    cudaFree(c->d_sg); cudaFree(c->d_su); cudaFree(c->d_sd); cudaFree(c->d_sdot);
    cudaFree(c->d_hit_act);
    cudaFree(c->d_logits); cudaFree(c->d_blk_val); cudaFree(c->d_blk_idx); cudaFree(c->d_best_tok);
    cudaFree(c->d_hit_slots); cudaFree(c->d_hit_tok); cudaFree(c->d_hit_w); cudaFree(c->d_top_idx); cudaFree(c->d_top_w);
    cudaFree(c->d_g_slot); cudaFree(c->d_g_off); cudaFree(c->d_g_len);
    cudaFree(c->d_sorted_tok); cudaFree(c->d_sorted_orig); cudaFree(c->d_sorted_w); cudaFree(c->d_hit_term);
    cudaFree(c->d_xq8);
    if (c->d_pos) cudaFree(c->d_pos);
    if (c->d_h53_q) cudaFree(c->d_h53_q);
    if (c->d_h53_d) cudaFree(c->d_h53_d);
    if (c->d_h53_s16) cudaFree(c->d_h53_s16);
    for (int i = 0; i < 64; ++i) {
        if (c->graph_trunk[i]) cudaGraphExecDestroy(c->graph_trunk[i]);
        if (c->graph_shexp[i]) cudaGraphExecDestroy(c->graph_shexp[i]);
        if (c->graph_layer[i]) cudaGraphExecDestroy(c->graph_layer[i]);
        for (int s = 0; s < Q4_CKPT_MAX; ++s) {
            if (c->graph_verify_a[s][i]) cudaGraphExecDestroy(c->graph_verify_a[s][i]);
            if (c->graph_verify_b[s][i]) cudaGraphExecDestroy(c->graph_verify_b[s][i]);
            if (c->graph_verify_s[s][i]) cudaGraphExecDestroy(c->graph_verify_s[s][i]);
        }
    }

    cudaFreeHost(c->h_inpL); cudaFreeHost(c->h_ple_emb); cudaFreeHost(c->h_cur);
    cudaFreeHost(c->h_miss_accum); cudaFreeHost(c->h_top_idx); cudaFreeHost(c->h_top_w);
    free(c->b_hit_slots); free(c->b_hit_tok); free(c->b_hit_w);
    free(c->b_g_slot); free(c->b_g_off); free(c->b_g_len);
    free(c->b_sorted_tok); free(c->b_sorted_orig); free(c->b_sorted_w);
    free(c->b_miss_ids); free(c->b_miss_w); free(c->b_uniq_miss);
    free(c->b_cpu_miss_ids); free(c->b_cpu_miss_w);
    free(c->b_pair_miss);
    free(c->d_gate_tbl); free(c->d_up_tbl); free(c->d_down_tbl);
    free(c->h_gate_tbl); free(c->h_up_tbl); free(c->h_down_tbl);
    free(c->h_topk_ids); free(c->h_topk_w);
    free(c->tok_hist);
    if (c->ev_router) cudaEventDestroy(c->ev_router);
    if (c->pcie_stream) {
        cudaStreamSynchronize(c->pcie_stream);
        cudaStreamDestroy(c->pcie_stream);
    }
    if (c->ev_pcie_h2d) cudaEventDestroy(c->ev_pcie_h2d);
    for (int i = 0; i < 2; ++i) {
        if (c->ev_pcie_free[i]) cudaEventDestroy(c->ev_pcie_free[i]);
        if (c->h_pcie_stage[i]) cudaFreeHost(c->h_pcie_stage[i]);
    }
    if (c->d_pcie_gate)  cudaFree(c->d_pcie_gate);
    if (c->d_pcie_up)    cudaFree(c->d_pcie_up);
    if (c->d_pcie_down)  cudaFree(c->d_pcie_down);
    if (c->d_pcie_act)   cudaFree(c->d_pcie_act);
    if (c->d_pcie_slots) cudaFree(c->d_pcie_slots);
    if (c->d_pcie_tok)   cudaFree(c->d_pcie_tok);
    if (c->d_pcie_w)     cudaFree(c->d_pcie_w);
    cudaStreamDestroy(c->stream);
    free(c);
}

// Host IQ4_NL row dequant for token_embd + per_layer_token_embd
static inline float h_fp16(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000U;
    const uint32_t two_w = w + w;
    union { uint32_t i; float f; } u_norm, u_denorm;
    u_norm.i = (two_w >> 4) + (0xE0U << 23);
    const float normalized_value = u_norm.f * 0x1.0p-112f;
    u_denorm.i = (two_w >> 17) | (126U << 23);
    const float denormalized_value = u_denorm.f - 0.5f;
    return (two_w < (1U << 27)) ? (sign ? -denormalized_value : denormalized_value)
                                : (sign ? -normalized_value : normalized_value);
}

static const int8_t h_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static void host_dequant_row(const q4_tensor_t *W, int64_t row, float *out) {
    int64_t in_dim = (int64_t)W->info.dims[0];
    ggml_type_t type = (ggml_type_t)W->info.type;
    size_t rb = ggml_row_size(type, in_dim);
    const uint8_t *p = W->data + (size_t)row * rb;
    if (type == GGML_TYPE_IQ4_NL) {
        const block_iq4_nl *x = (const block_iq4_nl *)p;
        int64_t nb = in_dim / QK_IQ4_NL;
        for (int64_t i = 0; i < nb; ++i) {
            float d = h_fp16(x[i].d);
            float *y = out + i * QK_IQ4_NL;
            for (int j = 0; j < QK_IQ4_NL / 2; ++j) {
                y[j] = d * (float)h_iq4nl[x[i].qs[j] & 0xF];
                y[j + QK_IQ4_NL / 2] = d * (float)h_iq4nl[x[i].qs[j] >> 4];
            }
        }
    } else if (type == GGML_TYPE_Q8_0) {
        dequantize_q8_0((const block_q8_0 *)p, out, in_dim);
    } else if (type == GGML_TYPE_Q4_K) {
        dequantize_q4_K((const block_q4_K *)p, out, in_dim);
    } else if (type == GGML_TYPE_Q6_K) {
        dequantize_q6_K((const block_q6_K *)p, out, in_dim);
    } else if (type == GGML_TYPE_Q2_0) {
        dequantize_q2_0((const block_q2_0 *)p, out, in_dim);
    } else if (type == GGML_TYPE_Q2_K) {
        dequantize_q2_K((const block_q2_K *)p, out, in_dim);
    } else if (type == GGML_TYPE_Q3_K) {
        dequantize_q3_K((const block_q3_K *)p, out, in_dim);
    } else if (type == GGML_TYPE_BF16) {
        const uint16_t *u = (const uint16_t *)p;
        for (int64_t i = 0; i < in_dim; ++i) {
            union { uint32_t u; float f; } v;
            v.u = (uint32_t)u[i] << 16;
            out[i] = v.f;
        }
    } else if (type == GGML_TYPE_F16) {
        const uint16_t *u = (const uint16_t *)p;
        for (int64_t i = 0; i < in_dim; ++i) out[i] = h_fp16(u[i]);
    } else if (type == GGML_TYPE_F32) {
        memcpy(out, p, (size_t)in_dim * sizeof(float));
    }
}

static void launch_hc_mix(
    qwen4_gpu_ctx_t *c,
    const q4_dev_t *w_norm,
    const q4_dev_t *w_down_inject,
    const q4_dev_t *w_up,
    int has_inject,
    int combine_first = 0
) {
    const qwen4_model_t *m = c->m;
    int hc = (int)m->hc_count;
    int n_embd = (int)m->n_embd;
    float inv_hc = 1.0f / (float)hc;

    if (combine_first) {
        k_hc_combine_norm<<<hc, 256, 0, c->stream>>>(c->d_res_hc, c->d_block_out, c->d_inject, (const float *)w_norm->dev, c->d_xn, n_embd, m->rms_norm_eps);
    } else {
        k_hc_norm<<<hc, 256, 0, c->stream>>>(c->d_res_hc, (const float *)w_norm->dev, c->d_xn, n_embd, m->rms_norm_eps);
    }
    launch_gemv(w_down_inject, c->d_xn, c->d_xq8, c->d_lo_inj, c->stream);
    int n_lo = w_down_inject->out_dim - (has_inject ? hc : 0);
    k_hc_lo_inject<<<(w_down_inject->out_dim + 255) / 256, 256, 0, c->stream>>>(c->d_lo_inj, c->d_inject, n_lo, hc, inv_hc, has_inject);
    launch_gemv(w_up, c->d_lo_inj, c->d_xq8, c->d_hc_gate, c->stream);
    k_hc_gate_reduce<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(c->d_xn, c->d_hc_gate, c->d_cur, n_embd, hc, inv_hc);
}

static inline int q4_qsa_score_grid(const qwen4_gpu_ctx_t *c, int cg_known) {
    int work = (cg_known > 0) ? ((cg_known + 7) / 8) : ((c->max_blocks + 7) / 8);
    if (work > Q4_QSA_SCORE_GRID_MAX) work = Q4_QSA_SCORE_GRID_MAX;
    if (work < 1) work = 1;
    return work;
}

// Single-token QSA attention (decode / MTP draft).  q and gate were produced by
// the existing attn prep kernel in c->d_q / c->d_gate; ix projections run from
// c->d_cur.  Writes c->d_attn_pre (gated attention) via split+combine.
static void launch_qsa_decode_attn(
    qwen4_gpu_ctx_t *c, uint32_t state_idx, const q4_dev_layer_t *dl,
    int use_dpos, int pos, int kv_is_q8, void *k_cache, void *v_cache
) {
    const qwen4_model_t *m = c->m;
    const int nh = (int)m->head_count;
    const int nkv = (int)m->head_count_kv;
    const int hd = (int)m->key_length;
    const int *dpos = use_dpos ? c->d_pos : NULL;

    launch_gemv(&dl->ix_q_proj, c->d_cur, c->d_xq8, c->d_ix_q, c->stream);
    launch_gemv(&dl->ix_k_proj, c->d_cur, c->d_xq8, c->d_ix_raw, c->stream);
    k_qsa_ix_q_norm_rope<<<dim3(QSA_IDX_HEADS, 1), QSA_IDX_DIM, 0, c->stream>>>(
        c->d_ix_q, (const float *)dl->ix_q_norm.dev, 1, dpos, pos,
        m->rope_freq_base, m->rms_norm_eps);
    k_qsa_indexer_append<<<1, QSA_IDX_DIM, 0, c->stream>>>(
        c->d_ix_raw, 1, dpos, pos, (const float *)dl->ix_k_norm.dev,
        c->d_ix_tail[state_idx], c->d_ix_pooled[state_idx],
        m->rms_norm_eps, m->rope_freq_base);

    const int cg = (pos + 1) / QSA_IDX_BLOCK;
    if (use_dpos || cg > QSA_TOPK_BLOCKS) {
        const int gb = q4_qsa_score_grid(c, use_dpos ? 0 : cg);
        k_qsa_block_scores<<<dim3(gb, 1), 256, 0, c->stream>>>(
            c->d_ix_pooled[state_idx], c->d_ix_q, dpos, pos, 1,
            c->max_blocks, c->d_ix_scores);
        k_qsa_block_topk<<<1, 256, 0, c->stream>>>(
            c->d_ix_scores, c->max_blocks, dpos, pos, c->d_ix_ids, c->qsa_id_stride);
    }
    const int gqa_group = (nkv > 0 && nh % nkv == 0) ? (nh / nkv) : 0;
    if (hd <= 256 && gqa_group > 0 && gqa_group <= 32) {
        const unsigned block_threads = (unsigned)(gqa_group * 32);
        if (kv_is_q8) {
            k_qsa_attn_split_shared<true><<<dim3(nkv, QSA_ATTN_SPLITS), block_threads, 0, c->stream>>>(
                k_cache, v_cache, c->d_q, c->d_ix_ids, dpos, pos,
                c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, nh, nkv, hd);
        } else {
            k_qsa_attn_split_shared<false><<<dim3(nkv, QSA_ATTN_SPLITS), block_threads, 0, c->stream>>>(
                k_cache, v_cache, c->d_q, c->d_ix_ids, dpos, pos,
                c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, nh, nkv, hd);
        }
    } else if (kv_is_q8) {
        k_qsa_attn_split<true><<<dim3(nh, QSA_ATTN_SPLITS), 32, 0, c->stream>>>(
            k_cache, v_cache, c->d_q, c->d_ix_ids, dpos, pos,
            c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, nh, nkv, hd);
    } else {
        k_qsa_attn_split<false><<<dim3(nh, QSA_ATTN_SPLITS), 32, 0, c->stream>>>(
            k_cache, v_cache, c->d_q, c->d_ix_ids, dpos, pos,
            c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, nh, nkv, hd);
    }
    k_attn_sdpa_combine<<<nh, hd, 0, c->stream>>>(
        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, c->d_gate, c->d_attn_pre, nh, hd);
}

// Batched QSA attention for a prefill sub-slice of sc tokens at pos_base.
// cur_s points at the sub-slice's input [sc, 2048]; q/gate were produced by the
// existing attn prep kernel in c->d_q / c->d_gate with q_stride.
static void launch_qsa_prefill_attn(
    qwen4_gpu_ctx_t *c, uint32_t state_idx, const q4_dev_layer_t *dl,
    const float *cur_s, int sc, int pos_base, int q_stride, int attn_pre_stride,
    int kv_is_q8, void *k_cache, void *v_cache
) {
    const qwen4_model_t *m = c->m;
    const int nh = (int)m->head_count;
    const int nkv = (int)m->head_count_kv;
    const int hd = (int)m->key_length;

    launch_gemv_batch(&dl->ix_q_proj, cur_s, c->d_ix_q, sc,
                      dl->ix_q_proj.in_dim, dl->ix_q_proj.out_dim, c->stream);
    launch_gemv_batch(&dl->ix_k_proj, cur_s, c->d_ix_raw, sc,
                      dl->ix_k_proj.in_dim, dl->ix_k_proj.out_dim, c->stream);
    k_qsa_ix_q_norm_rope<<<dim3(QSA_IDX_HEADS, sc), QSA_IDX_DIM, 0, c->stream>>>(
        c->d_ix_q, (const float *)dl->ix_q_norm.dev, sc, NULL, pos_base,
        m->rope_freq_base, m->rms_norm_eps);
    k_qsa_indexer_append<<<1, QSA_IDX_DIM, 0, c->stream>>>(
        c->d_ix_raw, sc, NULL, pos_base, (const float *)dl->ix_k_norm.dev,
        c->d_ix_tail[state_idx], c->d_ix_pooled[state_idx],
        m->rms_norm_eps, m->rope_freq_base);

    for (int tb = 0; tb < sc; tb += Q4_QSA_QTILE) {
        int tn = sc - tb;
        if (tn > Q4_QSA_QTILE) tn = Q4_QSA_QTILE;
        const int pos_t = pos_base + tb;
        const int cg_max = (pos_t + tn) / QSA_IDX_BLOCK;
        if (cg_max > QSA_TOPK_BLOCKS) {
            const int gb = q4_qsa_score_grid(c, cg_max);
            const float *qi_t = c->d_ix_q + (size_t)tb * QSA_IDX_HEADS * QSA_IDX_DIM;
            k_qsa_block_scores<<<dim3(gb, tn), 256, 0, c->stream>>>(
                c->d_ix_pooled[state_idx], qi_t, NULL, pos_t, tn,
                c->max_blocks, c->d_ix_scores);
            int *ids_t = c->d_ix_ids + (size_t)tb * c->qsa_id_stride;
            k_qsa_block_topk<<<tn, 256, 0, c->stream>>>(
                c->d_ix_scores, c->max_blocks, NULL, pos_t, ids_t, c->qsa_id_stride);
        }
    }
    const int gqa_group = (nkv > 0 && nh % nkv == 0) ? (nh / nkv) : 0;
    if (hd <= 256 && gqa_group > 0 && gqa_group <= 32) {
        const unsigned block_threads = (unsigned)(gqa_group * 32);
        if (kv_is_q8) {
            k_qsa_attn_row_shared<true><<<(unsigned)(sc * nkv), block_threads, 0, c->stream>>>(
                k_cache, v_cache, c->d_q, c->d_gate, c->d_ix_ids, c->qsa_id_stride,
                NULL, pos_base, sc, c->d_attn_pre, q_stride, attn_pre_stride, nh, nkv, hd);
        } else {
            k_qsa_attn_row_shared<false><<<(unsigned)(sc * nkv), block_threads, 0, c->stream>>>(
                k_cache, v_cache, c->d_q, c->d_gate, c->d_ix_ids, c->qsa_id_stride,
                NULL, pos_base, sc, c->d_attn_pre, q_stride, attn_pre_stride, nh, nkv, hd);
        }
    } else if (kv_is_q8) {
        k_qsa_attn_row<true><<<(unsigned)(sc * nh), 32, 0, c->stream>>>(
            k_cache, v_cache, c->d_q, c->d_gate, c->d_ix_ids, c->qsa_id_stride,
            NULL, pos_base, sc, c->d_attn_pre, q_stride, attn_pre_stride, nh, nkv, hd);
    } else {
        k_qsa_attn_row<false><<<(unsigned)(sc * nh), 32, 0, c->stream>>>(
            k_cache, v_cache, c->d_q, c->d_gate, c->d_ix_ids, c->qsa_id_stride,
            NULL, pos_base, sc, c->d_attn_pre, q_stride, attn_pre_stride, nh, nkv, hd);
    }
}

static void launch_layer_trunk(qwen4_gpu_ctx_t *c, uint32_t il, int pos, int use_dpos) {
    const qwen4_model_t *m = c->m;
    const q4_layer_t *hl = &m->layers[il];
    const q4_dev_layer_t *dl = &c->layers[il];

    int combine_first = (q4_hc_opt_enabled() && il > 0 && !hl->is_ple) ? 1 : 0;
    launch_hc_mix(c, &dl->hc_attn_norm, &dl->hc_attn_down_inject, &dl->hc_attn_up, 1, combine_first);

    if (hl->is_attn) {
        if (q4_merge_proj_enabled() && q4_dp4a_enabled()) {
            q4_quantize_if_dp4a(c->d_cur, c->d_xq8, (int)m->n_embd, c->stream);
            launch_gemv_preq(&dl->attn_q, c->d_cur, c->d_xq8, c->d_qfull, c->stream);
            launch_gemv_preq(&dl->attn_k, c->d_cur, c->d_xq8, c->d_kcur,  c->stream);
            launch_gemv_preq(&dl->attn_v, c->d_cur, c->d_xq8, c->d_vcur,  c->stream);
        } else {
            launch_gemv(&dl->attn_q, c->d_cur, c->d_xq8, c->d_qfull, c->stream);
            launch_gemv(&dl->attn_k, c->d_cur, c->d_xq8, c->d_kcur,  c->stream);
            launch_gemv(&dl->attn_v, c->d_cur, c->d_xq8, c->d_vcur,  c->stream);
        }

        int hd = (int)m->key_length;
        int nh = (int)m->head_count;
        int nkv = (int)m->head_count_kv;
        int half_rot = (int)m->rope_dim_count / 2;
        int flash_sdpa = q4_flash_sdpa_enabled();
        if (use_dpos) {
            if (c->q8_kv) {
                k_attn_prep_rope_kv_q8_dpos<<<nh + nkv, hd, 0, c->stream>>>(
                    c->d_qfull, c->d_kcur, c->d_vcur,
                    (const float *)dl->attn_q_norm.dev, (const float *)dl->attn_k_norm.dev,
                    c->d_q, c->d_gate,
                    (q4_blk_q8_0 *)c->d_k_caches[il], (q4_blk_q8_0 *)c->d_v_caches[il],
                    nh, nkv, hd, half_rot, c->d_pos, m->rope_freq_base, m->rms_norm_eps
                );
                if (c->use_qsa && hl->is_qsa) {
                    launch_qsa_decode_attn(c, il, dl, 1, pos, 1,
                                           c->d_k_caches[il], c->d_v_caches[il]);
                } else if (flash_sdpa) {
                    k_attn_sdpa_split_q8_dpos<<<dim3(nh, Q4_SDPA_SPLITS), hd, 0, c->stream>>>(
                        c->d_q,
                        (const q4_blk_q8_0 *)c->d_k_caches[il], (const q4_blk_q8_0 *)c->d_v_caches[il],
                        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, nh, nkv, hd, c->d_pos
                    );
                    k_attn_sdpa_combine<<<nh, hd, 0, c->stream>>>(
                        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, c->d_gate, c->d_attn_pre, nh, hd
                    );
                } else {
                    k_attn_sdpa_gate_q8_dpos<<<nh, hd, 0, c->stream>>>(
                        c->d_q, c->d_gate,
                        (const q4_blk_q8_0 *)c->d_k_caches[il], (const q4_blk_q8_0 *)c->d_v_caches[il],
                        c->d_attn_pre, nh, nkv, hd, c->d_pos
                    );
                }
            } else {
                k_attn_prep_rope_kv_dpos<<<nh + nkv, hd, 0, c->stream>>>(
                    c->d_qfull, c->d_kcur, c->d_vcur,
                    (const float *)dl->attn_q_norm.dev, (const float *)dl->attn_k_norm.dev,
                    c->d_q, c->d_gate,
                    (__half *)c->d_k_caches[il], (__half *)c->d_v_caches[il],
                    nh, nkv, hd, half_rot, c->d_pos, m->rope_freq_base, m->rms_norm_eps
                );
                if (c->use_qsa && hl->is_qsa) {
                    launch_qsa_decode_attn(c, il, dl, 1, pos, 0,
                                           c->d_k_caches[il], c->d_v_caches[il]);
                } else if (flash_sdpa) {
                    k_attn_sdpa_split_fp16_dpos<<<dim3(nh, Q4_SDPA_SPLITS), hd, 0, c->stream>>>(
                        c->d_q,
                        (const __half *)c->d_k_caches[il], (const __half *)c->d_v_caches[il],
                        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, nh, nkv, hd, c->d_pos
                    );
                    k_attn_sdpa_combine<<<nh, hd, 0, c->stream>>>(
                        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, c->d_gate, c->d_attn_pre, nh, hd
                    );
                } else {
                    k_attn_sdpa_gate_dpos<<<nh, hd, 0, c->stream>>>(
                        c->d_q, c->d_gate,
                        (const __half *)c->d_k_caches[il], (const __half *)c->d_v_caches[il],
                        c->d_attn_pre, nh, nkv, hd, c->d_pos
                    );
                }
            }
        } else {
            int kv_dim = nkv * hd;
            if (c->q8_kv) {
                int kv_blks = kv_dim >> 5;
                k_attn_prep_rope_kv_q8<<<nh + nkv, hd, 0, c->stream>>>(
                    c->d_qfull, c->d_kcur, c->d_vcur,
                    (const float *)dl->attn_q_norm.dev, (const float *)dl->attn_k_norm.dev,
                    c->d_q, c->d_gate,
                    (q4_blk_q8_0 *)c->d_k_caches[il] + (size_t)pos * kv_blks,
                    (q4_blk_q8_0 *)c->d_v_caches[il] + (size_t)pos * kv_blks,
                    nh, nkv, hd, half_rot, pos, m->rope_freq_base, m->rms_norm_eps
                );
                if (c->use_qsa && hl->is_qsa) {
                    launch_qsa_decode_attn(c, il, dl, 0, pos, 1,
                                           c->d_k_caches[il], c->d_v_caches[il]);
                } else if (flash_sdpa) {
                    k_attn_sdpa_split_q8<<<dim3(nh, Q4_SDPA_SPLITS), hd, 0, c->stream>>>(
                        c->d_q,
                        (const q4_blk_q8_0 *)c->d_k_caches[il], (const q4_blk_q8_0 *)c->d_v_caches[il],
                        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, nh, nkv, hd, pos + 1
                    );
                    k_attn_sdpa_combine<<<nh, hd, 0, c->stream>>>(
                        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, c->d_gate, c->d_attn_pre, nh, hd
                    );
                } else {
                    k_attn_sdpa_gate_q8<<<nh, hd, 0, c->stream>>>(
                        c->d_q, c->d_gate,
                        (const q4_blk_q8_0 *)c->d_k_caches[il], (const q4_blk_q8_0 *)c->d_v_caches[il],
                        c->d_attn_pre, nh, nkv, hd, pos + 1
                    );
                }
            } else {
                k_attn_prep_rope_kv<<<nh + nkv, hd, 0, c->stream>>>(
                    c->d_qfull, c->d_kcur, c->d_vcur,
                    (const float *)dl->attn_q_norm.dev, (const float *)dl->attn_k_norm.dev,
                    c->d_q, c->d_gate,
                    (__half *)c->d_k_caches[il] + (size_t)pos * kv_dim,
                    (__half *)c->d_v_caches[il] + (size_t)pos * kv_dim,
                    nh, nkv, hd, half_rot, pos, m->rope_freq_base, m->rms_norm_eps
                );
                if (c->use_qsa && hl->is_qsa) {
                    launch_qsa_decode_attn(c, il, dl, 0, pos, 0,
                                           c->d_k_caches[il], c->d_v_caches[il]);
                } else if (flash_sdpa) {
                    k_attn_sdpa_split_fp16<<<dim3(nh, Q4_SDPA_SPLITS), hd, 0, c->stream>>>(
                        c->d_q,
                        (const __half *)c->d_k_caches[il], (const __half *)c->d_v_caches[il],
                        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, nh, nkv, hd, pos + 1
                    );
                    k_attn_sdpa_combine<<<nh, hd, 0, c->stream>>>(
                        c->d_sdpa_m, c->d_sdpa_l, c->d_sdpa_o, c->d_gate, c->d_attn_pre, nh, hd
                    );
                } else {
                    k_attn_sdpa_gate<<<nh, hd, 0, c->stream>>>(
                        c->d_q, c->d_gate,
                        (const __half *)c->d_k_caches[il], (const __half *)c->d_v_caches[il],
                        c->d_attn_pre, nh, nkv, hd, pos + 1
                    );
                }
            }
        }
        launch_gemv(&dl->attn_output, c->d_attn_pre, c->d_xq8, c->d_block_out, c->stream);
    } else {
        if (q4_merge_proj_enabled() && q4_dp4a_enabled()) {
            q4_quantize_if_dp4a(c->d_cur, c->d_xq8, (int)m->n_embd, c->stream);
            launch_gemv_preq(&dl->attn_qkv_gate,  c->d_cur, c->d_xq8, c->d_qkvz, c->stream);
            launch_gemv_preq(&dl->ssm_beta_alpha, c->d_cur, c->d_xq8, c->d_ba,   c->stream);
        } else {
            launch_gemv(&dl->attn_qkv_gate,  c->d_cur, c->d_xq8, c->d_qkvz, c->stream);
            launch_gemv(&dl->ssm_beta_alpha, c->d_cur, c->d_xq8, c->d_ba,   c->stream);
        }

        int hd = (int)m->ssm_state_size;
        int nk = (int)m->ssm_group_count;
        int nv = (int)m->ssm_time_step_rank;
        int key_dim = nk * hd;
        int val_dim = nv * hd;
        int conv_ch = 2 * key_dim + val_dim;
        int kern = (int)m->ssm_conv_kernel;
        int hist = kern - 1;

        k_gdn_conv_silu<<<(conv_ch + 255) / 256, 256, 0, c->stream>>>(
            c->d_qkvz, (const float *)dl->ssm_conv1d.dev, c->d_conv_states[il], c->d_qkv_conv,
            conv_ch, kern, hist
        );
        k_gdn_l2_norm<<<2 * nk, hd, 0, c->stream>>>(c->d_qkv_conv, hd, m->rms_norm_eps);
        k_gdn_state_update<<<nv, hd, 0, c->stream>>>(
            c->d_qkv_conv, c->d_qkv_conv + key_dim, c->d_qkv_conv + 2 * key_dim,
            c->d_qkvz + conv_ch, c->d_ba,
            (const float *)dl->ssm_a.dev, (const float *)dl->ssm_dt_bias.dev, (const float *)dl->ssm_norm.dev,
            c->d_ssm_states[il], c->d_out_v,
            nk, nv, hd, m->rms_norm_eps
        );
        launch_gemv(&dl->ssm_out, c->d_out_v, c->d_xq8, c->d_block_out, c->stream);
    }

    // Fused k_hc_combine + k_hc_norm followed by MoE FFN hc_mix and router
    launch_hc_mix(c, &dl->hc_ffn_norm, &dl->hc_ffn_down_inject, &dl->hc_ffn_up, 1, 1);

    if (q4_merge_proj_enabled() && q4_dp4a_enabled()) {
        q4_quantize_if_dp4a(c->d_cur, c->d_xq8, (int)m->n_embd, c->stream);
        launch_gemv_preq(&dl->ffn_gate_inp, c->d_cur, c->d_xq8, c->d_r_logits, c->stream);
    } else {
        launch_gemv(&dl->ffn_gate_inp, c->d_cur, c->d_xq8, c->d_r_logits, c->stream);
    }
    int k_used = (int)m->expert_used_count;
    k_moe_router_topk<<<1, 256, 0, c->stream>>>(c->d_r_logits, c->d_top_idx, c->d_top_w, (int)m->expert_count, k_used);
}

static void launch_layer_shexp(qwen4_gpu_ctx_t *c, uint32_t il) {
    const qwen4_model_t *m = c->m;
    const q4_dev_layer_t *dl = &c->layers[il];
    int n_embd = (int)m->n_embd;
    int inter = (int)m->expert_ffn_len;

    if (q4_merge_proj_enabled() && q4_dp4a_enabled()) {
        // Reuse c->d_xq8 (quantized c->d_cur from launch_layer_trunk) before ffn_down_shexp overwrites it with d_sg
        if (dl->ffn_gate_shexp.type == GGML_TYPE_Q8_0 &&
            dl->ffn_up_shexp.type == GGML_TYPE_Q8_0 &&
            c->d_xq8 != NULL && (n_embd & 31) == 0 && (n_embd >> 5) <= 512) {
            int grid = (inter + 7) >> 3;
            k_gemv_q8_0_q8_1_gateup_swiglu<<<grid, 256, 0, c->stream>>>(
                (const uint8_t *)dl->ffn_gate_shexp.dev,
                (const uint8_t *)dl->ffn_up_shexp.dev,
                c->d_xq8, c->d_sg, n_embd, inter);
        } else {
            launch_gemv_preq(&dl->ffn_gate_shexp, c->d_cur, c->d_xq8, c->d_sg, c->stream);
            launch_gemv_preq(&dl->ffn_up_shexp,   c->d_cur, c->d_xq8, c->d_su, c->stream);
            k_swiglu_vec<<<(inter + 255) / 256, 256, 0, c->stream>>>(c->d_sg, c->d_su, c->d_sg, inter);
        }
        launch_gemv_preq(&dl->ffn_gate_inp_shexp, c->d_cur, c->d_xq8, c->d_sdot, c->stream);
        launch_gemv(&dl->ffn_down_shexp, c->d_sg, c->d_xq8, c->d_sd, c->stream);
    } else {
        launch_gemv(&dl->ffn_gate_shexp, c->d_cur, c->d_xq8, c->d_sg, c->stream);
        launch_gemv(&dl->ffn_up_shexp,   c->d_cur, c->d_xq8, c->d_su, c->stream);
        k_swiglu_vec<<<(inter + 255) / 256, 256, 0, c->stream>>>(c->d_sg, c->d_su, c->d_sg, inter);
        launch_gemv(&dl->ffn_down_shexp, c->d_sg, c->d_xq8, c->d_sd, c->stream);
        launch_gemv(&dl->ffn_gate_inp_shexp, c->d_cur, c->d_xq8, c->d_sdot, c->stream);
    }
    k_shexp_set<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(c->d_sd, c->d_sdot, c->d_block_out, n_embd);
}

int32_t qwen4_gpu_forward_token(qwen4_gpu_ctx_t *c, int32_t token, int pos, float *logits_out) {
    const qwen4_model_t *m = c->m;
    const int n_embd = (int)m->n_embd;
    const int hc = (int)m->hc_count;
    const int hc_dim = hc * n_embd;
    if (pos < c->max_seq_len) c->tok_hist[pos] = token;

    static int prof_on = -1;
    if (prof_on < 0) prof_on = (getenv("QWEN4_PROF") && strcmp(getenv("QWEN4_PROF"), "1") == 0) ? 1 : 0;
    static double t_emb = 0, t_trunk = 0, t_cpu_miss = 0, t_admit = 0, t_gpu_hits = 0, t_out = 0;
    static int prof_toks = 0;
    double tp0 = prof_on ? q4_now_ms() : 0.0;

    host_dequant_row(&m->token_embd, token, c->h_inpL);
    cudaMemcpyAsync(c->d_cur, c->h_inpL, (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice, c->stream);
    if (c->use_graph) {
        cudaMemcpyAsync(c->d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, c->stream);
    }
    k_hc_init<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(c->d_cur, c->d_res_hc, n_embd, hc);
    if (prof_on) { cudaStreamSynchronize(c->stream); t_emb += q4_now_ms() - tp0; }

    for (uint32_t il = 0; il < m->block_count; ++il) {
        const q4_layer_t *hl = &m->layers[il];
        const q4_dev_layer_t *dl = &c->layers[il];

        if (hl->is_ple) {
            if (m->per_layer_token_embd.data && m->ple_n_heads > 0) {
                int64_t ctx[8];
                ctx[0] = c->tok_hist[pos];
                bool cut = false;
                for (uint32_t s = 1; s < m->ple_ngram_size; ++s) {
                    int p = pos - (int)s;
                    int32_t t = (cut || p < 0) ? -1 : c->tok_hist[p];
                    if (t < 0 || t == m->ple_eos_token_id) { cut = true; t = m->ple_eos_token_id; }
                    ctx[s] = t;
                }
                for (uint32_t n = 2; n <= m->ple_ngram_size; ++n) {
                    uint64_t mixed = (uint64_t)ctx[0] * m->ple_multipliers[0];
                    for (uint32_t j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * m->ple_multipliers[j];
                    uint32_t base = (n - 2) * m->ple_heads_per_ngram;
                    for (uint32_t g = 0; g < m->ple_heads_per_ngram; ++g) {
                        uint32_t h_i = base + g;
                        uint64_t row = (mixed % m->ple_head_vocab_sizes[h_i]) + m->ple_head_offsets[h_i];
                        host_dequant_row(&m->per_layer_token_embd, (int64_t)row, c->h_ple_emb + h_i * m->ple_head_dim);
                    }
                }
                cudaMemcpyAsync(c->d_ple_emb, c->h_ple_emb, (size_t)m->ple_n_heads * m->ple_head_dim * sizeof(float), cudaMemcpyHostToDevice, c->stream);
            }
            if (q4_merge_proj_enabled() && q4_dp4a_enabled()) {
                q4_quantize_if_dp4a(c->d_ple_emb, c->d_xq8, dl->ple_key.in_dim, c->stream);
                launch_gemv_preq(&dl->ple_key, c->d_ple_emb, c->d_xq8, c->d_ple_key, c->stream);
                launch_gemv_preq(&dl->ple_value, c->d_ple_emb, c->d_xq8, c->d_ple_val, c->stream);
            } else {
                launch_gemv(&dl->ple_key, c->d_ple_emb, c->d_xq8, c->d_ple_key, c->stream);
                launch_gemv(&dl->ple_value, c->d_ple_emb, c->d_xq8, c->d_ple_val, c->stream);
            }
            k_ple_norm_gate<<<hc, 256, 0, c->stream>>>(
                c->d_ple_key, c->d_res_hc, c->d_ple_val,
                (const float *)dl->ple_norm_key.dev, (const float *)dl->ple_norm_query.dev, (const float *)dl->ple_norm_conv.dev,
                c->d_ple_gated, c->d_ple_norm_conv, n_embd, m->rms_norm_eps
            );
            int kern = (int)m->ple_conv_kernel;
            int dil = (int)m->ple_ngram_size;
            int hist = (kern - 1) * dil;
            k_ple_conv_add<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(
                c->d_ple_gated, c->d_ple_norm_conv, (const uint16_t *)dl->ple_conv1d.dev,
                dl->ple_conv1d.type, c->d_ple_conv_hist, c->d_res_hc, hc_dim, kern, dil, hist
            );
        }

        // Attention / GDN block + FFN hc_mix + router (+ H57 fused trunk+3x D2H graph;
        // ev_router MUST be recorded outside capture so host cudaEventSynchronize works!)
        double tp_tr = prof_on ? q4_now_ms() : 0.0;
        int k_used = (int)m->expert_used_count;
        int inter = (int)m->expert_ffn_len;
        int used_big_graph = 0;
        if (c->use_graph && q4_big_graph_h57_enabled() && il < 64) {
            if (!c->graph_layer[il] && !c->graph_layer_tried[il]) {
                c->graph_layer_tried[il] = 1;
                cudaGraph_t g = NULL;
                if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    launch_layer_trunk(c, il, pos, 1);
                    cudaMemcpyAsync(c->h_top_idx, c->d_top_idx, (size_t)k_used * sizeof(int), cudaMemcpyDeviceToHost, c->stream);
                    cudaMemcpyAsync(c->h_top_w,   c->d_top_w,   (size_t)k_used * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
                    cudaMemcpyAsync(c->h_cur,     c->d_cur,     (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
                    if (cudaStreamEndCapture(c->stream, &g) == cudaSuccess && g) {
                        if (cudaGraphInstantiate(&c->graph_layer[il], g, NULL, NULL, 0) != cudaSuccess) {
                            c->graph_layer[il] = NULL;
                        }
                        cudaGraphDestroy(g);
                    }
                }
            }
            if (c->graph_layer[il]) {
                cudaGraphLaunch(c->graph_layer[il], c->stream);
                cudaEventRecord(c->ev_router, c->stream);
                // Shared expert overlaps host router sync + CPU misses
                if (!c->graph_shexp[il]) {
                    cudaGraph_t gs = NULL;
                    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        launch_layer_shexp(c, il);
                        if (cudaStreamEndCapture(c->stream, &gs) == cudaSuccess && gs) {
                            cudaGraphInstantiate(&c->graph_shexp[il], gs, NULL, NULL, 0);
                            cudaGraphDestroy(gs);
                        }
                    }
                }
                if (c->graph_shexp[il]) cudaGraphLaunch(c->graph_shexp[il], c->stream);
                else launch_layer_shexp(c, il);
                used_big_graph = 1;
            }
        }
        if (!used_big_graph) {
            if (c->use_graph && il < 64) {
                if (!c->graph_trunk[il]) {
                    cudaGraph_t g = NULL;
                    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        launch_layer_trunk(c, il, pos, 1);
                        if (cudaStreamEndCapture(c->stream, &g) == cudaSuccess && g) {
                            cudaGraphInstantiate(&c->graph_trunk[il], g, NULL, NULL, 0);
                            cudaGraphDestroy(g);
                        }
                    }
                }
                if (c->graph_trunk[il]) {
                    cudaGraphLaunch(c->graph_trunk[il], c->stream);
                } else {
                    launch_layer_trunk(c, il, pos, 0);
                }
            } else {
                launch_layer_trunk(c, il, pos, 0);
            }

            // Fetch router top-k + cur (in case of cache misses)
            cudaMemcpyAsync(c->h_top_idx, c->d_top_idx, (size_t)k_used * sizeof(int), cudaMemcpyDeviceToHost, c->stream);
            cudaMemcpyAsync(c->h_top_w,   c->d_top_w,   (size_t)k_used * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
            cudaMemcpyAsync(c->h_cur,     c->d_cur,     (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
            cudaEventRecord(c->ev_router, c->stream);

            // Shared expert runs on GPU regardless of routed hits/misses
            if (c->use_graph && il < 64) {
                if (!c->graph_shexp[il]) {
                    cudaGraph_t g = NULL;
                    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        launch_layer_shexp(c, il);
                        if (cudaStreamEndCapture(c->stream, &g) == cudaSuccess && g) {
                            cudaGraphInstantiate(&c->graph_shexp[il], g, NULL, NULL, 0);
                            cudaGraphDestroy(g);
                        }
                    }
                }
                if (c->graph_shexp[il]) {
                    cudaGraphLaunch(c->graph_shexp[il], c->stream);
                } else {
                    launch_layer_shexp(c, il);
                }
            } else {
                launch_layer_shexp(c, il);
            }
        }

        // Wait only for router top_idx/top_w + cur so CPU misses overlap with GPU shared expert
        cudaEventSynchronize(c->ev_router);
        if (prof_on) t_trunk += q4_now_ms() - tp_tr;

        int slots[16];
        int hit_slots[16], miss_ids[16];
        float hit_w[16], miss_w[16];
        int n_hit = 0, n_miss = 0;

        if (c->cache) {
            q4_cache_lookup_cpu(c->cache, (int)il, c->h_top_idx, k_used, slots, c->stream);
            for (int k = 0; k < k_used; ++k) {
                if (slots[k] >= 0) {
                    hit_slots[n_hit] = slots[k];
                    hit_w[n_hit] = c->h_top_w[k];
                    n_hit++;
                } else {
                    miss_ids[n_miss] = c->h_top_idx[k];
                    miss_w[n_miss] = c->h_top_w[k];
                    n_miss++;
                }
            }
        } else {
            for (int k = 0; k < k_used; ++k) {
                miss_ids[n_miss] = c->h_top_idx[k];
                miss_w[n_miss] = c->h_top_w[k];
                n_miss++;
            }
        }

        // Optional lightweight Markov expert predictor accuracy measurement (QWEN4_PRED_MEAS=1)
        {
            static int pred_meas = -1;
            if (pred_meas < 0) pred_meas = (getenv("QWEN4_PRED_MEAS") && strcmp(getenv("QWEN4_PRED_MEAS"), "1") == 0) ? 1 : 0;
            if (pred_meas && c->cache) {
                static uint16_t *xtab = NULL; // [40][256][256] cross-layer
                static uint16_t *ttab = NULL; // [40][256][256] temporal
                static int prev_ids[16];
                static int prev_tok_ids[40][16];
                static int have_prev_tok[40];
                static long long x_pred2 = 0, x_hit2 = 0, x_pred4 = 0, x_hit4 = 0;
                static long long t_pred2 = 0, t_hit2 = 0, t_pred4 = 0, t_hit4 = 0;
                static long long meas_layers = 0;
                if (!xtab) {
                    xtab = (uint16_t *)calloc(40ULL * 256 * 256, sizeof(uint16_t));
                    ttab = (uint16_t *)calloc(40ULL * 256 * 256, sizeof(uint16_t));
                }
                if (il > 0) {
                    uint32_t scores[256] = {0};
                    for (int pk = 0; pk < k_used; ++pk) {
                        const uint16_t *row = xtab + ((size_t)il * 256 + prev_ids[pk]) * 256;
                        for (int e = 0; e < 256; ++e) scores[e] += row[e];
                    }
                    int top4[4] = {-1, -1, -1, -1};
                    uint32_t topv[4] = {0, 0, 0, 0};
                    for (int e = 0; e < 256; ++e) {
                        if (c->cache->map[(int)il * c->cache->n_experts + e] >= 0) continue;
                        uint32_t sc = scores[e];
                        if (sc == 0) continue;
                        for (int r = 0; r < 4; ++r) {
                            if (sc > topv[r]) {
                                for (int s = 3; s > r; --s) { topv[s] = topv[s - 1]; top4[s] = top4[s - 1]; }
                                topv[r] = sc; top4[r] = e; break;
                            }
                        }
                    }
                    for (int r = 0; r < 4; ++r) {
                        if (top4[r] < 0) continue;
                        int is_miss_hit = 0;
                        for (int m_i = 0; m_i < n_miss; ++m_i) if (miss_ids[m_i] == top4[r]) { is_miss_hit = 1; break; }
                        if (r < 2) { x_pred2++; x_hit2 += is_miss_hit; }
                        x_pred4++; x_hit4 += is_miss_hit;
                    }
                    for (int pk = 0; pk < k_used; ++pk) {
                        uint16_t *row = xtab + ((size_t)il * 256 + prev_ids[pk]) * 256;
                        for (int ck = 0; ck < k_used; ++ck) {
                            int ce = c->h_top_idx[ck];
                            if (row[ce] < 65000) row[ce]++;
                        }
                    }
                }
                if (have_prev_tok[il]) {
                    uint32_t scores[256] = {0};
                    for (int pk = 0; pk < k_used; ++pk) {
                        const uint16_t *row = ttab + ((size_t)il * 256 + prev_tok_ids[il][pk]) * 256;
                        for (int e = 0; e < 256; ++e) scores[e] += row[e];
                    }
                    int top4[4] = {-1, -1, -1, -1};
                    uint32_t topv[4] = {0, 0, 0, 0};
                    for (int e = 0; e < 256; ++e) {
                        if (c->cache->map[(int)il * c->cache->n_experts + e] >= 0) continue;
                        uint32_t sc = scores[e];
                        if (sc == 0) continue;
                        for (int r = 0; r < 4; ++r) {
                            if (sc > topv[r]) {
                                for (int s = 3; s > r; --s) { topv[s] = topv[s - 1]; top4[s] = top4[s - 1]; }
                                topv[r] = sc; top4[r] = e; break;
                            }
                        }
                    }
                    for (int r = 0; r < 4; ++r) {
                        if (top4[r] < 0) continue;
                        int is_miss_hit = 0;
                        for (int m_i = 0; m_i < n_miss; ++m_i) if (miss_ids[m_i] == top4[r]) { is_miss_hit = 1; break; }
                        if (r < 2) { t_pred2++; t_hit2 += is_miss_hit; }
                        t_pred4++; t_hit4 += is_miss_hit;
                    }
                    for (int pk = 0; pk < k_used; ++pk) {
                        uint16_t *row = ttab + ((size_t)il * 256 + prev_tok_ids[il][pk]) * 256;
                        for (int ck = 0; ck < k_used; ++ck) {
                            int ce = c->h_top_idx[ck];
                            if (row[ce] < 65000) row[ce]++;
                        }
                    }
                }
                for (int k = 0; k < k_used; ++k) {
                    prev_ids[k] = c->h_top_idx[k];
                    prev_tok_ids[il][k] = c->h_top_idx[k];
                }
                have_prev_tok[il] = 1;
                meas_layers++;
                if (meas_layers % (40 * 32) == 0) {
                    fprintf(stderr, "\n[MARKOV MEAS %lld toks] CrossLayer top2=%.1f%% (%lld/%lld) top4=%.1f%% (%lld/%lld) | Temporal top2=%.1f%% (%lld/%lld) top4=%.1f%% (%lld/%lld)\n",
                            meas_layers / 40,
                            x_pred2 ? 100.0 * x_hit2 / x_pred2 : 0.0, x_hit2, x_pred2,
                            x_pred4 ? 100.0 * x_hit4 / x_pred4 : 0.0, x_hit4, x_pred4,
                            t_pred2 ? 100.0 * t_hit2 / t_pred2 : 0.0, t_hit2, t_pred2,
                            t_pred4 ? 100.0 * t_hit4 / t_pred4 : 0.0, t_hit4, t_pred4);
                }
            }
        }

        // Launch GPU hits (asynchronously on c->stream!)
        double tp_gh = prof_on ? q4_now_ms() : 0.0;
        if (n_hit > 0) {
            cudaMemcpyAsync(c->d_hit_slots, hit_slots, (size_t)n_hit * sizeof(int), cudaMemcpyHostToDevice, c->stream);
            cudaMemcpyAsync(c->d_hit_w,     hit_w,     (size_t)n_hit * sizeof(float), cudaMemcpyHostToDevice, c->stream);
            ggml_type_t gtype = (ggml_type_t)hl->ffn_gate_exps.info.type;
            ggml_type_t utype = (ggml_type_t)hl->ffn_up_exps.info.type;
            ggml_type_t dtype = (ggml_type_t)hl->ffn_down_exps.info.type;
            int h53_ok = 0;
            if (q4_batch_moe_h53_enabled() && in_dim_ok_h53(n_embd) && n_hit <= 8 && inter <= 512 && (inter % QK_K) == 0) {
                int need = (n_embd > n_hit * inter) ? n_embd : (n_hit * inter);
                if (c->h53_cap_floats < need) {
                    if (c->d_h53_q) cudaFree(c->d_h53_q);
                    if (c->d_h53_d) cudaFree(c->d_h53_d);
                    if (c->d_h53_s16) cudaFree(c->d_h53_s16);
                    int cap = need < 32768 ? 32768 : need;
                    if (cudaMalloc(&c->d_h53_q, (size_t)cap) == cudaSuccess &&
                        cudaMalloc(&c->d_h53_d, (size_t)(cap >> 5) * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&c->d_h53_s16, (size_t)(cap >> 4) * sizeof(float)) == cudaSuccess) {
                        c->h53_cap_floats = cap;
                    } else {
                        c->h53_cap_floats = 0;
                    }
                }
                h53_ok = (c->h53_cap_floats >= need);
            }
            int h53_gu = h53_ok &&
                         ((int)gtype == GGML_TYPE_Q3_K || (int)gtype == GGML_TYPE_Q2_K ||
                          (int)utype == GGML_TYPE_Q3_K || (int)utype == GGML_TYPE_Q2_K);
            int h53_dn = h53_ok &&
                         ((int)dtype == GGML_TYPE_Q3_K || (int)dtype == GGML_TYPE_Q2_K);
            if (h53_gu) {
                int nb_x = n_embd >> 5;
                k_h53_quant_q8_s16<<<(nb_x + 7) / 8, 256, 0, c->stream>>>(
                    c->d_cur, c->d_h53_q, c->d_h53_d,
                    ((int)gtype == GGML_TYPE_Q2_K || (int)utype == GGML_TYPE_Q2_K) ? c->d_h53_s16 : NULL,
                    n_embd, 1);
                dim3 gu_grid((inter + 7) / 8, n_hit);
                k_moe_gateup_swiglu_h53<<<gu_grid, 256, 0, c->stream>>>(
                    c->cache->d_gate, c->cache->d_up, c->d_hit_slots, c->d_cur,
                    c->d_h53_q, c->d_h53_d, c->d_h53_s16, c->d_hit_act,
                    c->cache->gate_slot, c->cache->up_slot,
                    ggml_row_size(gtype, n_embd), ggml_row_size(utype, n_embd),
                    (int)gtype, (int)utype, n_embd, inter
                );
            } else {
                int gu_warps = n_hit * inter;
                k_moe_gateup_swiglu<<<(gu_warps + 7) / 8, 256, 0, c->stream>>>(
                    c->cache->d_gate, c->cache->d_up, c->d_hit_slots, c->d_cur, c->d_hit_act,
                    c->cache->gate_slot, c->cache->up_slot,
                    ggml_row_size(gtype, n_embd), ggml_row_size(utype, n_embd),
                    (int)gtype, (int)utype, n_embd, inter, n_hit
                );
            }
            if (h53_dn) {
                int nb_a = n_hit * (inter >> 5);
                k_h53_quant_q8_s16<<<(nb_a + 7) / 8, 256, 0, c->stream>>>(
                    c->d_hit_act, c->d_h53_q, c->d_h53_d,
                    ((int)dtype == GGML_TYPE_Q2_K) ? c->d_h53_s16 : NULL,
                    inter, n_hit);
                k_moe_down_accum_h53<<<(n_embd + 7) / 8, 256, 0, c->stream>>>(
                    c->cache->d_down, c->d_hit_slots, c->d_hit_w,
                    c->d_h53_q, c->d_h53_d, c->d_h53_s16, c->d_block_out,
                    c->cache->down_slot, ggml_row_size(dtype, inter), (int)dtype,
                    inter, n_embd, n_hit
                );
            } else {
                k_moe_down_accum<<<(n_embd + 7) / 8, 256, 0, c->stream>>>(
                    c->cache->d_down, c->d_hit_slots, c->d_hit_w, c->d_hit_act, c->d_block_out,
                    c->cache->down_slot, ggml_row_size(dtype, inter), (int)dtype,
                    inter, n_embd, n_hit
                );
            }
            if (prof_on) { cudaStreamSynchronize(c->stream); t_gpu_hits += q4_now_ms() - tp_gh; }
        }

        // Evaluate CPU misses (with PCIe split to GPU when n_miss >= 3!)
        if (n_miss > 0) {
            int n_pcie = (c->pcie_enabled && n_miss >= 3) ? 1 : 0;
            int n_cpu  = n_miss - n_pcie;

            if (n_pcie > 0) {
                int ping = c->pcie_ping;
                c->pcie_ping ^= 1;
                cudaEventSynchronize(c->ev_pcie_free[ping]);
                size_t gb = ggml_row_size((ggml_type_t)hl->ffn_gate_exps.info.type, n_embd) * (size_t)inter;
                size_t ub = ggml_row_size((ggml_type_t)hl->ffn_up_exps.info.type,   n_embd) * (size_t)inter;
                size_t db = ggml_row_size((ggml_type_t)hl->ffn_down_exps.info.type, inter)  * (size_t)n_embd;
                size_t sb = c->pcie_g_slot + c->pcie_u_slot + c->pcie_d_slot;
                int p_slots[2];
                for (int j = 0; j < n_pcie; ++j) {
                    int ex = miss_ids[j];
                    int sl = ping * 2 + j;
                    p_slots[j] = sl;
                    uint8_t *buf = c->h_pcie_stage[ping] + (size_t)j * sb;
                    memcpy(buf,           hl->ffn_gate_exps.data + (size_t)ex * gb, gb);
                    memcpy(buf + gb,      hl->ffn_up_exps.data   + (size_t)ex * ub, ub);
                    memcpy(buf + gb + ub, hl->ffn_down_exps.data + (size_t)ex * db, db);
                    cudaMemcpyAsync(c->d_pcie_gate + (size_t)sl * c->pcie_g_slot, buf,           gb, cudaMemcpyHostToDevice, c->pcie_stream);
                    cudaMemcpyAsync(c->d_pcie_up   + (size_t)sl * c->pcie_u_slot, buf + gb,      ub, cudaMemcpyHostToDevice, c->pcie_stream);
                    cudaMemcpyAsync(c->d_pcie_down + (size_t)sl * c->pcie_d_slot, buf + gb + ub, db, cudaMemcpyHostToDevice, c->pcie_stream);
                }
                cudaEventRecord(c->ev_pcie_h2d, c->pcie_stream);
                cudaStreamWaitEvent(c->stream, c->ev_pcie_h2d, 0);
                cudaMemcpyAsync(c->d_pcie_slots, p_slots, (size_t)n_pcie * sizeof(int),   cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_pcie_w,     miss_w,  (size_t)n_pcie * sizeof(float), cudaMemcpyHostToDevice, c->stream);
                ggml_type_t gtype = (ggml_type_t)hl->ffn_gate_exps.info.type;
                ggml_type_t utype = (ggml_type_t)hl->ffn_up_exps.info.type;
                ggml_type_t dtype = (ggml_type_t)hl->ffn_down_exps.info.type;
                k_moe_gateup_swiglu<<<(n_pcie * inter + 7) / 8, 256, 0, c->stream>>>(
                    c->d_pcie_gate, c->d_pcie_up, c->d_pcie_slots, c->d_cur, c->d_pcie_act,
                    c->pcie_g_slot, c->pcie_u_slot,
                    ggml_row_size(gtype, n_embd), ggml_row_size(utype, n_embd),
                    (int)gtype, (int)utype, n_embd, inter, n_pcie
                );
                k_moe_down_accum<<<(n_embd + 7) / 8, 256, 0, c->stream>>>(
                    c->d_pcie_down, c->d_pcie_slots, c->d_pcie_w, c->d_pcie_act, c->d_block_out,
                    c->pcie_d_slot, ggml_row_size(dtype, inter), (int)dtype,
                    inter, n_embd, n_pcie
                );
                cudaEventRecord(c->ev_pcie_free[ping], c->stream);
            }

            double tp_ad = prof_on ? q4_now_ms() : 0.0;
            if (c->cache) q4_cache_admit(c->cache, hl, (int)il, miss_ids, n_miss);
            if (prof_on) t_admit += q4_now_ms() - tp_ad;

            if (n_cpu > 0) {
                double tp_cm = prof_on ? q4_now_ms() : 0.0;
                qwen4_cpu_eval_misses(hl, c->h_cur, miss_ids + n_pcie, miss_w + n_pcie, n_cpu, n_embd, inter, c->h_miss_accum);
                if (prof_on) t_cpu_miss += q4_now_ms() - tp_cm;
                cudaMemcpyAsync(c->d_miss_buf, c->h_miss_accum, (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice, c->stream);
                k_add_vec<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(c->d_block_out, c->d_miss_buf, n_embd);
            }
        }

        if (!q4_hc_opt_enabled() || il == m->block_count - 1 || m->layers[il + 1].is_ple) {
            k_hc_combine<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(c->d_res_hc, c->d_block_out, c->d_inject, n_embd, hc);
        }
    }

    // Output HC mix + output projection + argmax on GPU
    double tp_out = prof_on ? q4_now_ms() : 0.0;
    launch_hc_mix(c, &c->output_hc_norm, &c->output_hc_down, &c->output_hc_up, 0);
    launch_gemv(&c->output_weight, c->d_cur, c->d_xq8, c->d_logits, c->stream);

    if (logits_out) {
        cudaMemcpyAsync(logits_out, c->d_logits, (size_t)m->vocab_size * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
    }
    k_argmax_stage1<<<256, 256, 0, c->stream>>>(c->d_logits, (int)m->vocab_size, c->d_blk_val, c->d_blk_idx);
    k_argmax_stage2<<<1, 256, 0, c->stream>>>(c->d_blk_val, c->d_blk_idx, 256, c->d_best_tok);

    int32_t best_tok = 0;
    cudaMemcpyAsync(&best_tok, c->d_best_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, c->stream);
    cudaStreamSynchronize(c->stream);
    if (prof_on) {
        t_out += q4_now_ms() - tp_out;
        prof_toks++;
        if (prof_toks % 32 == 0) {
            double tot = t_emb + t_trunk + t_gpu_hits + t_cpu_miss + t_admit + t_out;
            fprintf(stderr, "[PROF %d toks] total=%.2f ms/tok (%.2f tok/s) | emb=%.2f trunk+router+shexp=%.2f gpu_hits=%.2f cpu_miss=%.2f admit=%.2f out=%.2f\n",
                    prof_toks, tot / prof_toks, 1000.0 * prof_toks / tot,
                    t_emb / prof_toks, t_trunk / prof_toks, t_gpu_hits / prof_toks,
                    t_cpu_miss / prof_toks, t_admit / prof_toks, t_out / prof_toks);
        }
    }
    return best_tok;
}

static void launch_hc_mix_batch(
    qwen4_gpu_ctx_t *c,
    const q4_dev_t *w_norm,
    const q4_dev_t *w_down_inject,
    const q4_dev_t *w_up,
    int has_inject,
    int n_tok,
    int tok_off = 0
) {
    const qwen4_model_t *m = c->m;
    int hc = (int)m->hc_count;
    int n_embd = (int)m->n_embd;
    int hc_dim = hc * n_embd;
    float inv_hc = 1.0f / (float)hc;
    int n_lo = w_down_inject->out_dim - (has_inject ? hc : 0);
    // PF13: the residual/cur/inject buffers are full-batch and shared across
    // micro-slices, while d_xn/d_lo_inj/d_lo_packed/d_hc_gate are per-slice
    // scratch (always indexed from 0).
    float       *res_hc   = c->d_res_hc + (size_t)tok_off * hc_dim;
    float       *cur      = c->d_cur    + (size_t)tok_off * n_embd;
    float       *inject   = has_inject ? c->d_inject + (size_t)tok_off * 16 : c->d_inject;

    if (q4_hc_batch_enabled() && n_tok > 1) {
        // PF7: one 2D launch per stage, and tightly-packed GEMM strides so
        // launch_gemv_batch() selects the Tensor-Core prefill GEMM.
        k_hc_norm_batch<<<dim3(hc, n_tok), 256, 0, c->stream>>>(
            res_hc, (const float *)w_norm->dev, c->d_xn, n_embd, hc, m->rms_norm_eps);
        launch_gemv_batch(w_down_inject, c->d_xn, c->d_lo_inj, n_tok,
                          hc_dim, w_down_inject->out_dim, c->stream);
        k_hc_lo_inject_batch<<<dim3((w_down_inject->out_dim + 255) / 256, n_tok), 256, 0, c->stream>>>(
            c->d_lo_inj, c->d_lo_packed, inject,
            w_down_inject->out_dim, n_lo, hc, inv_hc, has_inject);
        launch_gemv_batch(w_up, c->d_lo_packed, c->d_hc_gate, n_tok,
                          n_lo, hc_dim, c->stream);
        k_hc_gate_reduce_batch<<<dim3((n_embd + 255) / 256, n_tok), 256, 0, c->stream>>>(
            c->d_xn, c->d_hc_gate, cur, n_embd, hc, inv_hc);
        return;
    }

    for (int t = 0; t < n_tok; ++t) {
        k_hc_norm<<<hc, 256, 0, c->stream>>>(
            res_hc + (size_t)t * hc_dim, (const float *)w_norm->dev,
            c->d_xn + (size_t)t * hc_dim, n_embd, m->rms_norm_eps);
    }
    launch_gemv_batch(w_down_inject, c->d_xn, c->d_lo_inj, n_tok, hc_dim, 512, c->stream);
    for (int t = 0; t < n_tok; ++t) {
        k_hc_lo_inject<<<(w_down_inject->out_dim + 255) / 256, 256, 0, c->stream>>>(
            c->d_lo_inj + (size_t)t * 512, inject + (size_t)t * 16, n_lo, hc, inv_hc, has_inject);
    }
    launch_gemv_batch(w_up, c->d_lo_inj, c->d_hc_gate, n_tok, 512, hc_dim, c->stream);
    for (int t = 0; t < n_tok; ++t) {
        k_hc_gate_reduce<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(
            c->d_xn + (size_t)t * hc_dim, c->d_hc_gate + (size_t)t * hc_dim,
            cur + (size_t)t * n_embd, n_embd, hc, inv_hc);
    }
}

static int q4_ensure_ckpts(qwen4_gpu_ctx_t *c, int need) {
    if (need > Q4_CKPT_MAX) return -1;
    if (c->ckpt_allocated >= need) return 0;
    for (int i = c->ckpt_allocated; i < need; ++i) {
        if (c->conv_pool_bytes > 0 && cudaMalloc(&c->d_ckpt_conv[i], c->conv_pool_bytes) != cudaSuccess) return -1;
        if (c->ssm_pool_bytes  > 0 && cudaMalloc(&c->d_ckpt_ssm[i],  c->ssm_pool_bytes)  != cudaSuccess) return -1;
        if (c->ple_hist_bytes  > 0 && cudaMalloc(&c->d_ckpt_ple[i],  c->ple_hist_bytes)  != cudaSuccess) return -1;
        c->ckpt_allocated = i + 1;
    }
    return 0;
}

int qwen4_gpu_forward_batch(qwen4_gpu_ctx_t *c, const int32_t *tokens, int n_tok, int pos0,
                            int32_t *argmax_out, float *logits_out) {
    if (!c || n_tok <= 0 || n_tok > Q4_MAX_BATCH) return -1;
    if (n_tok == 1) {
        int32_t tok = qwen4_gpu_forward_token(c, tokens[0], pos0, logits_out);
        if (argmax_out) argmax_out[0] = tok;
        c->last_batch_n = 1;
        c->last_batch_pos0 = pos0;
        return 0;
    }

    // PF6: the streaming MoE prefill engine is only worth its VRAM for real
    // prefill batches; create it lazily here (never in qwen4_gpu_init()).
    // PF10: prompts below q4_prefill_moe_min_tok() (default 64) skip it
    // entirely and keep the zero-streaming-ctx PF2+PF3 path.
    // Checkpoint buffers are allocated first so the engine sizes itself
    // against the VRAM that will actually remain for the layer loop.
    // Checkpoints are only needed for speculative verify / rollback batches (at most
    // Q4_CKPT_MAX+1 rows).  Prefill chunks must not be capped or failed by them.
    const int want_ckpt = c->allow_ckpt && (n_tok <= Q4_CKPT_MAX + 1);
    if (want_ckpt && q4_ensure_ckpts(c, n_tok - 1) != 0) return -1;
    if (n_tok >= q4_prefill_moe_min_tok()) (void)q4_prefill_moe_ensure(c);

    static int b_prof = -1;
    if (b_prof < 0) b_prof = (getenv("QWEN4_PROF") && strcmp(getenv("QWEN4_PROF"), "1") == 0) ? 1 : 0;
    static double b_ev_ms = 0, b_cpu_ms = 0, b_out_ms = 0;
    static int b_steps = 0;
    static long long b_umiss = 0, b_tmiss = 0;

    const int fast = q4_prefill_fast_enabled();
    const qwen4_model_t *m = c->m;
    const int n_embd = (int)m->n_embd;
    const int hc = (int)m->hc_count;
    const int hc_dim = hc * n_embd;
    const int ple_stride = (((int)m->ple_n_heads * (int)m->ple_head_dim + 3) / 4) * 4;
    const int ple_in_stride = fast ? (int)(m->ple_n_heads * m->ple_head_dim) : ple_stride;
    const int hc_batch = q4_hc_batch_enabled() && n_tok > 1;

    for (int t = 0; t < n_tok; ++t) {
        if (pos0 + t < c->max_seq_len) c->tok_hist[pos0 + t] = tokens[t];
        host_dequant_row(&m->token_embd, tokens[t], c->h_inpL + (size_t)t * n_embd);
    }
    cudaMemcpyAsync(c->d_cur, c->h_inpL, (size_t)n_tok * n_embd * sizeof(float), cudaMemcpyHostToDevice, c->stream);
    if (hc_batch) {
        k_hc_init_batch<<<dim3((hc_dim + 255) / 256, n_tok), 256, 0, c->stream>>>(
            c->d_cur, c->d_res_hc, n_embd, hc);
    } else {
        for (int t = 0; t < n_tok; ++t) {
            k_hc_init<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(
                c->d_cur + (size_t)t * n_embd, c->d_res_hc + (size_t)t * hc_dim, n_embd, hc);
        }
    }

    for (uint32_t il = 0; il < m->block_count; ++il) {
        const q4_layer_t *hl = &m->layers[il];
        const q4_dev_layer_t *dl = &c->layers[il];

        // ------------------------------------------------------------------
        // Phase A: PLE + Attention/GDN block, micro-sliced to Q4_SUB_BATCH.
        // The per-slice scratch (d_xn/d_qfull/d_qkvz/d_ple_*) is shared, while
        // d_res_hc/d_cur/d_block_out/d_inject stay full-batch.
        // ------------------------------------------------------------------
        for (int s0 = 0; s0 < n_tok; s0 += Q4_SUB_BATCH) {
            const int sc = (n_tok - s0 < Q4_SUB_BATCH) ? (n_tok - s0) : Q4_SUB_BATCH;

            if (hl->is_ple) {
                if (m->per_layer_token_embd.data && m->ple_n_heads > 0) {
                    for (int t = 0; t < sc; ++t) {
                        int pos = pos0 + s0 + t;
                        int64_t ctx[8];
                        ctx[0] = c->tok_hist[pos];
                        bool cut = false;
                        for (uint32_t s = 1; s < m->ple_ngram_size; ++s) {
                            int p = pos - (int)s;
                            int32_t tk = (cut || p < 0) ? -1 : c->tok_hist[p];
                            if (tk < 0 || tk == m->ple_eos_token_id) { cut = true; tk = m->ple_eos_token_id; }
                            ctx[s] = tk;
                        }
                        for (uint32_t ng = 2; ng <= m->ple_ngram_size; ++ng) {
                            uint64_t mixed = (uint64_t)ctx[0] * m->ple_multipliers[0];
                            for (uint32_t j = 1; j < ng; ++j) mixed ^= (uint64_t)ctx[j] * m->ple_multipliers[j];
                            uint32_t base = (ng - 2) * m->ple_heads_per_ngram;
                            for (uint32_t g = 0; g < m->ple_heads_per_ngram; ++g) {
                                uint32_t h_i = base + g;
                                uint64_t row = (mixed % m->ple_head_vocab_sizes[h_i]) + m->ple_head_offsets[h_i];
                                host_dequant_row(&m->per_layer_token_embd, (int64_t)row,
                                                 c->h_ple_emb + (size_t)t * ple_in_stride + h_i * m->ple_head_dim);
                            }
                        }
                    }
                    cudaMemcpyAsync(c->d_ple_emb, c->h_ple_emb, (size_t)sc * ple_in_stride * sizeof(float), cudaMemcpyHostToDevice, c->stream);
                }
                launch_gemv_batch(&dl->ple_key, c->d_ple_emb, c->d_ple_key, sc,
                                  fast ? dl->ple_key.in_dim : ple_stride,
                                  fast ? dl->ple_key.out_dim : hc_dim, c->stream);
                launch_gemv_batch(&dl->ple_value, c->d_ple_emb, c->d_ple_val, sc,
                                  fast ? dl->ple_value.in_dim : ple_stride,
                                  fast ? dl->ple_value.out_dim : n_embd, c->stream);
                float *res_hc_s = c->d_res_hc + (size_t)s0 * hc_dim;
                int kern = (int)m->ple_conv_kernel;
                int dil = (int)m->ple_ngram_size;
                int hist = (kern - 1) * dil;
                if (hc_batch) {
                    // PF7: all tokens in one 2D launch.  k_ple_conv_add stays in the
                    // per-token loop below because it carries the temporal history.
                    k_ple_norm_gate_batch<<<dim3(hc, sc), 256, 0, c->stream>>>(
                        c->d_ple_key, res_hc_s, c->d_ple_val,
                        (const float *)dl->ple_norm_key.dev, (const float *)dl->ple_norm_query.dev, (const float *)dl->ple_norm_conv.dev,
                        c->d_ple_gated, c->d_ple_norm_conv, n_embd, hc, m->rms_norm_eps
                    );
                }
                for (int t = 0; t < sc; ++t) {
                    if (!hc_batch) {
                        k_ple_norm_gate<<<hc, 256, 0, c->stream>>>(
                            c->d_ple_key + (size_t)t * hc_dim, res_hc_s + (size_t)t * hc_dim, c->d_ple_val + (size_t)t * n_embd,
                            (const float *)dl->ple_norm_key.dev, (const float *)dl->ple_norm_query.dev, (const float *)dl->ple_norm_conv.dev,
                            c->d_ple_gated + (size_t)t * hc_dim, c->d_ple_norm_conv + (size_t)t * hc_dim, n_embd, m->rms_norm_eps
                        );
                    }
                    k_ple_conv_add<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(
                        c->d_ple_gated + (size_t)t * hc_dim, c->d_ple_norm_conv + (size_t)t * hc_dim,
                        (const uint16_t *)dl->ple_conv1d.dev, dl->ple_conv1d.type,
                        c->d_ple_conv_hist, res_hc_s + (size_t)t * hc_dim, hc_dim, kern, dil, hist
                    );
                    if (want_ckpt && t < sc - 1 && c->ple_hist_bytes > 0) {
                        cudaMemcpyAsync(c->d_ckpt_ple[t], c->d_ple_conv_hist, c->ple_hist_bytes, cudaMemcpyDeviceToDevice, c->stream);
                    }
                }
            }

            // Attention / GDN block (H57: capture GDN Phase A + ckpt into graph_verify_a[vslot][il])
            int can_va_graph = c->use_graph && q4_big_graph_h57_enabled() &&
                               want_ckpt && n_tok >= 2 && n_tok <= Q4_CKPT_MAX + 1 &&
                               !hl->is_attn && !hl->is_ple && s0 == 0 && sc == n_tok && il < 64;
            int vslot = n_tok - 2;
            int ran_va_graph = 0;
            if (can_va_graph && c->graph_verify_a[vslot][il]) {
                cudaGraphLaunch(c->graph_verify_a[vslot][il], c->stream);
                ran_va_graph = 1;
            }
            if (!ran_va_graph) {
                cudaGraph_t vg_a = NULL;
                int cap_va = 0;
                if (can_va_graph && !c->graph_verify_tried_a[vslot][il]) {
                    c->graph_verify_tried_a[vslot][il] = 1;
                    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        cap_va = 1;
                    }
                }
            launch_hc_mix_batch(c, &dl->hc_attn_norm, &dl->hc_attn_down_inject, &dl->hc_attn_up, 1, sc, s0);

            float *cur_s       = c->d_cur + (size_t)s0 * n_embd;
            float *block_out_s = c->d_block_out + (size_t)s0 * n_embd;
            float *res_hc_s    = c->d_res_hc + (size_t)s0 * hc_dim;
            if (hl->is_attn) {
            int nh = (int)m->head_count;
            int nkv = (int)m->head_count_kv;
            int hd = (int)m->key_length;
            int half_rot = (int)m->rope_dim_count / 2;
            int flash_sdpa      = q4_flash_sdpa_enabled();
            int qfull_stride    = fast ? dl->attn_q.out_dim : 16384;
            int kcur_stride     = fast ? dl->attn_k.out_dim : 512;
            int vcur_stride     = fast ? dl->attn_v.out_dim : 512;
            int attn_pre_stride = fast ? dl->attn_output.in_dim : 4096;
            int q_stride        = fast ? (nh * hd) : 4096;
            launch_gemv_batch(&dl->attn_q, cur_s, c->d_qfull, sc, fast ? dl->attn_q.in_dim : n_embd, qfull_stride, c->stream);
            launch_gemv_batch(&dl->attn_k, cur_s, c->d_kcur,  sc, fast ? dl->attn_k.in_dim : n_embd, kcur_stride,  c->stream);
            launch_gemv_batch(&dl->attn_v, cur_s, c->d_vcur,  sc, fast ? dl->attn_v.in_dim : n_embd, vcur_stride,  c->stream);
            if (c->q8_kv) {
                k_attn_prep_rope_kv_q8_batch<<<dim3(nh + nkv, sc), hd, 0, c->stream>>>(
                    c->d_qfull, c->d_kcur, c->d_vcur,
                    (const float *)dl->attn_q_norm.dev, (const float *)dl->attn_k_norm.dev,
                    c->d_q, c->d_gate,
                    (q4_blk_q8_0 *)c->d_k_caches[il], (q4_blk_q8_0 *)c->d_v_caches[il],
                    nh, nkv, hd, half_rot, pos0 + s0, m->rope_freq_base, m->rms_norm_eps,
                    qfull_stride, kcur_stride, vcur_stride, q_stride
                );
            } else {
                k_attn_prep_rope_kv_batch<<<dim3(nh + nkv, sc), hd, 0, c->stream>>>(
                    c->d_qfull, c->d_kcur, c->d_vcur,
                    (const float *)dl->attn_q_norm.dev, (const float *)dl->attn_k_norm.dev,
                    c->d_q, c->d_gate,
                    (__half *)c->d_k_caches[il], (__half *)c->d_v_caches[il],
                    nh, nkv, hd, half_rot, pos0 + s0, m->rope_freq_base, m->rms_norm_eps,
                    qfull_stride, kcur_stride, vcur_stride, q_stride
                );
            }
            if (c->use_qsa && hl->is_qsa) {
                launch_qsa_prefill_attn(c, il, dl, cur_s, sc, pos0 + s0,
                                        q_stride, attn_pre_stride, c->q8_kv,
                                        c->d_k_caches[il], c->d_v_caches[il]);
            } else if (flash_sdpa && sc > 1) {
                if (c->q8_kv) {
                    k_attn_sdpa_batch_q8<<<dim3(nh, sc), hd, 0, c->stream>>>(
                        c->d_q, c->d_gate,
                        (const q4_blk_q8_0 *)c->d_k_caches[il], (const q4_blk_q8_0 *)c->d_v_caches[il],
                        c->d_attn_pre, nh, nkv, hd, pos0 + s0, q_stride, attn_pre_stride
                    );
                } else {
                    k_attn_sdpa_batch_fp16<<<dim3(nh, sc), hd, 0, c->stream>>>(
                        c->d_q, c->d_gate,
                        (const __half *)c->d_k_caches[il], (const __half *)c->d_v_caches[il],
                        c->d_attn_pre, nh, nkv, hd, pos0 + s0, q_stride, attn_pre_stride
                    );
                }
            } else {
                for (int t = 0; t < sc; ++t) {
                    int pos = pos0 + s0 + t;
                    if (flash_sdpa) {
                        // PF9: single-token scratch, reused sequentially per token.
                        float *m_t = c->d_sdpa_m;
                        float *l_t = c->d_sdpa_l;
                        float *o_t = c->d_sdpa_o;
                        if (c->q8_kv) {
                            k_attn_sdpa_split_q8<<<dim3(nh, Q4_SDPA_SPLITS), hd, 0, c->stream>>>(
                                c->d_q + (size_t)t * q_stride,
                                (const q4_blk_q8_0 *)c->d_k_caches[il], (const q4_blk_q8_0 *)c->d_v_caches[il],
                                m_t, l_t, o_t, nh, nkv, hd, pos + 1
                            );
                        } else {
                            k_attn_sdpa_split_fp16<<<dim3(nh, Q4_SDPA_SPLITS), hd, 0, c->stream>>>(
                                c->d_q + (size_t)t * q_stride,
                                (const __half *)c->d_k_caches[il], (const __half *)c->d_v_caches[il],
                                m_t, l_t, o_t, nh, nkv, hd, pos + 1
                            );
                        }
                        k_attn_sdpa_combine<<<nh, hd, 0, c->stream>>>(
                            m_t, l_t, o_t, c->d_gate + (size_t)t * q_stride,
                            c->d_attn_pre + (size_t)t * attn_pre_stride, nh, hd
                        );
                    } else if (c->q8_kv) {
                        k_attn_sdpa_gate_q8<<<nh, hd, 0, c->stream>>>(
                            c->d_q + (size_t)t * q_stride, c->d_gate + (size_t)t * q_stride,
                            (const q4_blk_q8_0 *)c->d_k_caches[il], (const q4_blk_q8_0 *)c->d_v_caches[il],
                            c->d_attn_pre + (size_t)t * attn_pre_stride,
                            nh, nkv, hd, pos + 1
                        );
                    } else {
                        k_attn_sdpa_gate<<<nh, hd, 0, c->stream>>>(
                            c->d_q + (size_t)t * q_stride, c->d_gate + (size_t)t * q_stride,
                            (const __half *)c->d_k_caches[il], (const __half *)c->d_v_caches[il],
                            c->d_attn_pre + (size_t)t * attn_pre_stride,
                            nh, nkv, hd, pos + 1
                        );
                    }
                }
            }
            launch_gemv_batch(&dl->attn_output, c->d_attn_pre, block_out_s, sc,
                              attn_pre_stride, fast ? dl->attn_output.out_dim : n_embd, c->stream);
        } else {
            int qkvz_stride  = fast ? dl->attn_qkv_gate.out_dim : 12288;
            int ba_stride    = fast ? dl->ssm_beta_alpha.out_dim : 64;
            int out_v_stride = fast ? dl->ssm_out.in_dim : 4096;
            launch_gemv_batch(&dl->attn_qkv_gate,  cur_s, c->d_qkvz, sc,
                              fast ? dl->attn_qkv_gate.in_dim : n_embd, qkvz_stride, c->stream);
            launch_gemv_batch(&dl->ssm_beta_alpha, cur_s, c->d_ba,   sc,
                              fast ? dl->ssm_beta_alpha.in_dim : n_embd, ba_stride, c->stream);
            int nk = (int)m->ssm_group_count;
            int nv = (int)m->ssm_time_step_rank;
            int hd = (int)m->ssm_state_size;
            int key_dim = nk * hd;
            int val_dim = nv * hd;
            int conv_ch = 2 * key_dim + val_dim;
            int kern = (int)m->ssm_conv_kernel;
            int hist = kern - 1;
            int gdn_i = c->gdn_idx_of_layer[il];
            // PF4: three batch-wide launches instead of 3 * n_tok per-token
            // launches. Checkpointing needs the intermediate per-token states,
            // so it always takes the legacy loop.
            int gdn_fused = q4_gdn_fused_enabled() && !want_ckpt && sc > 1 &&
                            hist == 3 && hd == 128 && q4_gdn_state_batch_smem_ok();
            if (gdn_fused) {
                k_gdn_conv1d_batch<<<(conv_ch + 255) / 256, 256, 0, c->stream>>>(
                    c->d_qkvz, (const float *)dl->ssm_conv1d.dev,
                    c->d_conv_states[il], c->d_qkv_conv,
                    conv_ch, kern, hist, qkvz_stride, 8192, sc
                );
                k_gdn_l2_norm_batch<<<dim3(2 * nk, sc), hd, 0, c->stream>>>(
                    c->d_qkv_conv, hd, m->rms_norm_eps, 8192
                );
                k_gdn_state_update_batch<128><<<nv, hd, 128 * 128 * sizeof(float), c->stream>>>(
                    c->d_qkv_conv, c->d_qkvz, c->d_ba,
                    (const float *)dl->ssm_a.dev, (const float *)dl->ssm_dt_bias.dev, (const float *)dl->ssm_norm.dev,
                    c->d_ssm_states[il], c->d_out_v,
                    nk, nv, 8192, qkvz_stride, ba_stride, out_v_stride, sc,
                    m->rms_norm_eps
                );
            } else {
                for (int t = 0; t < sc; ++t) {
                    k_gdn_conv_silu<<<(conv_ch + 255) / 256, 256, 0, c->stream>>>(
                        c->d_qkvz + (size_t)t * qkvz_stride, (const float *)dl->ssm_conv1d.dev,
                        c->d_conv_states[il], c->d_qkv_conv + (size_t)t * 8192,
                        conv_ch, kern, hist
                    );
                    k_gdn_l2_norm<<<2 * nk, hd, 0, c->stream>>>(c->d_qkv_conv + (size_t)t * 8192, hd, m->rms_norm_eps);
                    k_gdn_state_update<<<nv, hd, 0, c->stream>>>(
                        c->d_qkv_conv + (size_t)t * 8192,
                        c->d_qkv_conv + (size_t)t * 8192 + key_dim,
                        c->d_qkv_conv + (size_t)t * 8192 + 2 * key_dim,
                        c->d_qkvz + (size_t)t * qkvz_stride + conv_ch,
                        c->d_ba + (size_t)t * ba_stride,
                        (const float *)dl->ssm_a.dev, (const float *)dl->ssm_dt_bias.dev, (const float *)dl->ssm_norm.dev,
                        c->d_ssm_states[il], c->d_out_v + (size_t)t * out_v_stride,
                        nk, nv, hd, m->rms_norm_eps
                    );
                    if (want_ckpt && t < sc - 1) {
                        cudaMemcpyAsync((uint8_t *)c->d_ckpt_conv[t] + (size_t)gdn_i * c->conv_layer_bytes,
                                        c->d_conv_states[il], c->conv_layer_bytes, cudaMemcpyDeviceToDevice, c->stream);
                        cudaMemcpyAsync((uint8_t *)c->d_ckpt_ssm[t] + (size_t)gdn_i * c->ssm_layer_bytes,
                                        c->d_ssm_states[il], c->ssm_layer_bytes, cudaMemcpyDeviceToDevice, c->stream);
                    }
                }
            }
            launch_gemv_batch(&dl->ssm_out, c->d_out_v, block_out_s, sc,
                              out_v_stride, fast ? dl->ssm_out.out_dim : n_embd, c->stream);
        }
        if (fast) {
            k_hc_combine_batch<<<dim3((hc_dim + 255) / 256, sc), 256, 0, c->stream>>>(
                res_hc_s, block_out_s, c->d_inject + (size_t)s0 * 16, n_embd, hc);
        } else {
            for (int t = 0; t < sc; ++t) {
                k_hc_combine<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(
                    res_hc_s + (size_t)t * hc_dim, block_out_s + (size_t)t * n_embd,
                    c->d_inject + (size_t)(s0 + t) * 16, n_embd, hc);
            }
        }
                if (cap_va) {
                    if (cudaStreamEndCapture(c->stream, &vg_a) == cudaSuccess && vg_a) {
                        if (cudaGraphInstantiate(&c->graph_verify_a[vslot][il], vg_a, NULL, NULL, 0) == cudaSuccess) {
                            cudaGraphLaunch(c->graph_verify_a[vslot][il], c->stream);
                        }
                        cudaGraphDestroy(vg_a);
                    }
                }
            } // !ran_va_graph
        } // Phase A micro-slice loop

        // ------------------------------------------------------------------
        // Phase B: FFN HC mix + Router + Shared Expert, micro-sliced to
        // Q4_SUB_BATCH.  FFN HC mix writes full-batch d_cur/d_inject, the
        // router writes full-batch d_r_logits/d_top_*, and the shared expert
        // writes full-batch d_sd/d_sdot while using sub-batch d_sg/d_su.
        // ------------------------------------------------------------------
        int k_used = (int)m->expert_used_count;
        int inter = (int)m->expert_ffn_len;
        int r_stride = fast ? dl->ffn_gate_inp.out_dim : 256;
        int sdot_stride = fast ? dl->ffn_gate_inp_shexp.out_dim : 4;
        // PF6 gate: only the homogeneous gate/up/down quant types supported by
        // both the Tensor-Core grouped GEMM and tuff_prefill_moe_layer() take
        // the streaming path; everything else keeps PF2+PF3 below.
        const int pf_gtype = (int)hl->ffn_gate_exps.info.type;
        const int pf_utype = (int)hl->ffn_up_exps.info.type;
        const int pf_dtype = (int)hl->ffn_down_exps.info.type;
        const int use_pf_moe = q4_prefill_moe_enabled() &&
                               n_tok >= q4_prefill_moe_min_tok() &&
                               c->prefill_moe_ctx != NULL && k_used > 0 && k_used <= 16 &&
                               pf_gtype == pf_utype &&
                               q4_prefill_gemm_supports(pf_gtype, n_embd) &&
                               q4_prefill_gemm_supports(pf_dtype, inter) &&
                               hl->ffn_gate_exps.data && hl->ffn_up_exps.data && hl->ffn_down_exps.data;

        int can_vb_graph = c->use_graph && q4_big_graph_h57_enabled() &&
                           want_ckpt && n_tok >= 2 && n_tok <= Q4_CKPT_MAX + 1 &&
                           n_tok <= Q4_SUB_BATCH && il < 64;
        int vslot_b = n_tok - 2;
        if (can_vb_graph) {
            // Graph B: hc_mix + router + topk + 3x D2H (NO cudaEventRecord inside capture!)
            if (!c->graph_verify_b[vslot_b][il] && !c->graph_verify_tried_b[vslot_b][il]) {
                c->graph_verify_tried_b[vslot_b][il] = 1;
                cudaGraph_t vg_b = NULL;
                if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    launch_hc_mix_batch(c, &dl->hc_ffn_norm, &dl->hc_ffn_down_inject, &dl->hc_ffn_up, 1, n_tok, 0);
                    launch_gemv_batch(&dl->ffn_gate_inp, c->d_cur, c->d_r_logits, n_tok,
                                      fast ? dl->ffn_gate_inp.in_dim : n_embd, r_stride, c->stream);
                    if (fast) {
                        k_moe_router_topk_batch<<<dim3(1, n_tok), 256, 0, c->stream>>>(
                            c->d_r_logits, c->d_top_idx, c->d_top_w,
                            (int)m->expert_count, k_used, r_stride);
                    } else {
                        for (int t = 0; t < n_tok; ++t) {
                            k_moe_router_topk<<<1, 256, 0, c->stream>>>(
                                c->d_r_logits + (size_t)t * 256,
                                c->d_top_idx + (size_t)t * 16,
                                c->d_top_w + (size_t)t * 16,
                                (int)m->expert_count, k_used);
                        }
                    }
                    cudaMemcpyAsync(c->h_top_idx, c->d_top_idx, (size_t)n_tok * 16 * sizeof(int), cudaMemcpyDeviceToHost, c->stream);
                    cudaMemcpyAsync(c->h_top_w,   c->d_top_w,   (size_t)n_tok * 16 * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
                    cudaMemcpyAsync(c->h_cur,     c->d_cur,     (size_t)n_tok * n_embd * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
                    if (cudaStreamEndCapture(c->stream, &vg_b) == cudaSuccess && vg_b) {
                        if (cudaGraphInstantiate(&c->graph_verify_b[vslot_b][il], vg_b, NULL, NULL, 0) != cudaSuccess) {
                            c->graph_verify_b[vslot_b][il] = NULL;
                        }
                        cudaGraphDestroy(vg_b);
                    }
                }
            }
            if (c->graph_verify_b[vslot_b][il]) {
                cudaGraphLaunch(c->graph_verify_b[vslot_b][il], c->stream);
                cudaEventRecord(c->ev_router, c->stream);
                // Graph S: shared expert batched (overlaps host router sync + CPU misses!)
                if (!c->graph_verify_s[vslot_b][il] && !c->graph_verify_tried_s[vslot_b][il]) {
                    c->graph_verify_tried_s[vslot_b][il] = 1;
                    cudaGraph_t vg_s = NULL;
                    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        launch_gemv_batch(&dl->ffn_gate_shexp, c->d_cur, c->d_sg, n_tok,
                                          fast ? dl->ffn_gate_shexp.in_dim : n_embd,
                                          fast ? dl->ffn_gate_shexp.out_dim : inter, c->stream);
                        launch_gemv_batch(&dl->ffn_up_shexp,   c->d_cur, c->d_su, n_tok,
                                          fast ? dl->ffn_up_shexp.in_dim : n_embd,
                                          fast ? dl->ffn_up_shexp.out_dim : inter, c->stream);
                        if (fast) {
                            k_swiglu_vec_batch<<<dim3((inter + 255) / 256, n_tok), 256, 0, c->stream>>>(
                                c->d_sg, c->d_su, c->d_sg, inter);
                        } else {
                            for (int t = 0; t < n_tok; ++t) {
                                k_swiglu_vec<<<(inter + 255) / 256, 256, 0, c->stream>>>(
                                    c->d_sg + (size_t)t * inter, c->d_su + (size_t)t * inter, c->d_sg + (size_t)t * inter, inter);
                            }
                        }
                        launch_gemv_batch(&dl->ffn_down_shexp, c->d_sg, c->d_sd, n_tok,
                                          fast ? dl->ffn_down_shexp.in_dim : inter,
                                          fast ? dl->ffn_down_shexp.out_dim : n_embd, c->stream);
                        launch_gemv_batch(&dl->ffn_gate_inp_shexp, c->d_cur, c->d_sdot, n_tok,
                                          fast ? dl->ffn_gate_inp_shexp.in_dim : n_embd, sdot_stride, c->stream);
                        if (cudaStreamEndCapture(c->stream, &vg_s) == cudaSuccess && vg_s) {
                            if (cudaGraphInstantiate(&c->graph_verify_s[vslot_b][il], vg_s, NULL, NULL, 0) != cudaSuccess) {
                                c->graph_verify_s[vslot_b][il] = NULL;
                            }
                            cudaGraphDestroy(vg_s);
                        }
                    }
                }
                if (c->graph_verify_s[vslot_b][il]) {
                    cudaGraphLaunch(c->graph_verify_s[vslot_b][il], c->stream);
                } else {
                    launch_gemv_batch(&dl->ffn_gate_shexp, c->d_cur, c->d_sg, n_tok,
                                      fast ? dl->ffn_gate_shexp.in_dim : n_embd,
                                      fast ? dl->ffn_gate_shexp.out_dim : inter, c->stream);
                    launch_gemv_batch(&dl->ffn_up_shexp,   c->d_cur, c->d_su, n_tok,
                                      fast ? dl->ffn_up_shexp.in_dim : n_embd,
                                      fast ? dl->ffn_up_shexp.out_dim : inter, c->stream);
                    if (fast) {
                        k_swiglu_vec_batch<<<dim3((inter + 255) / 256, n_tok), 256, 0, c->stream>>>(
                            c->d_sg, c->d_su, c->d_sg, inter);
                    } else {
                        for (int t = 0; t < n_tok; ++t) {
                            k_swiglu_vec<<<(inter + 255) / 256, 256, 0, c->stream>>>(
                                c->d_sg + (size_t)t * inter, c->d_su + (size_t)t * inter, c->d_sg + (size_t)t * inter, inter);
                        }
                    }
                    launch_gemv_batch(&dl->ffn_down_shexp, c->d_sg, c->d_sd, n_tok,
                                      fast ? dl->ffn_down_shexp.in_dim : inter,
                                      fast ? dl->ffn_down_shexp.out_dim : n_embd, c->stream);
                    launch_gemv_batch(&dl->ffn_gate_inp_shexp, c->d_cur, c->d_sdot, n_tok,
                                      fast ? dl->ffn_gate_inp_shexp.in_dim : n_embd, sdot_stride, c->stream);
                }
            } else {
                can_vb_graph = 0;
            }
        }
        if (!can_vb_graph) {
            for (int s0 = 0; s0 < n_tok; s0 += Q4_SUB_BATCH) {
                const int sc = (n_tok - s0 < Q4_SUB_BATCH) ? (n_tok - s0) : Q4_SUB_BATCH;
                float *cur_s = c->d_cur + (size_t)s0 * n_embd;
                launch_hc_mix_batch(c, &dl->hc_ffn_norm, &dl->hc_ffn_down_inject, &dl->hc_ffn_up, 1, sc, s0);
                launch_gemv_batch(&dl->ffn_gate_inp, cur_s, c->d_r_logits + (size_t)s0 * r_stride, sc,
                                  fast ? dl->ffn_gate_inp.in_dim : n_embd, r_stride, c->stream);
                if (fast) {
                    k_moe_router_topk_batch<<<dim3(1, sc), 256, 0, c->stream>>>(
                        c->d_r_logits + (size_t)s0 * r_stride,
                        c->d_top_idx + (size_t)s0 * 16,
                        c->d_top_w + (size_t)s0 * 16,
                        (int)m->expert_count, k_used, r_stride);
                } else {
                    for (int t = 0; t < sc; ++t) {
                        k_moe_router_topk<<<1, 256, 0, c->stream>>>(
                            c->d_r_logits + (size_t)(s0 + t) * 256,
                            c->d_top_idx + (size_t)(s0 + t) * 16,
                            c->d_top_w + (size_t)(s0 + t) * 16,
                            (int)m->expert_count, k_used);
                    }
                }
                launch_gemv_batch(&dl->ffn_gate_shexp, cur_s, c->d_sg, sc,
                                  fast ? dl->ffn_gate_shexp.in_dim : n_embd,
                                  fast ? dl->ffn_gate_shexp.out_dim : inter, c->stream);
                launch_gemv_batch(&dl->ffn_up_shexp,   cur_s, c->d_su, sc,
                                  fast ? dl->ffn_up_shexp.in_dim : n_embd,
                                  fast ? dl->ffn_up_shexp.out_dim : inter, c->stream);
                if (fast) {
                    k_swiglu_vec_batch<<<dim3((inter + 255) / 256, sc), 256, 0, c->stream>>>(
                        c->d_sg, c->d_su, c->d_sg, inter);
                } else {
                    for (int t = 0; t < sc; ++t) {
                        k_swiglu_vec<<<(inter + 255) / 256, 256, 0, c->stream>>>(
                            c->d_sg + (size_t)t * inter, c->d_su + (size_t)t * inter, c->d_sg + (size_t)t * inter, inter);
                    }
                }
                launch_gemv_batch(&dl->ffn_down_shexp, c->d_sg, c->d_sd + (size_t)s0 * n_embd, sc,
                                  fast ? dl->ffn_down_shexp.in_dim : inter,
                                  fast ? dl->ffn_down_shexp.out_dim : n_embd, c->stream);
                launch_gemv_batch(&dl->ffn_gate_inp_shexp, cur_s, c->d_sdot + (size_t)s0 * sdot_stride, sc,
                                  fast ? dl->ffn_gate_inp_shexp.in_dim : n_embd, sdot_stride, c->stream);
            }
            cudaMemcpyAsync(c->h_top_idx, c->d_top_idx, (size_t)n_tok * 16 * sizeof(int), cudaMemcpyDeviceToHost, c->stream);
            cudaMemcpyAsync(c->h_top_w,   c->d_top_w,   (size_t)n_tok * 16 * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
            cudaMemcpyAsync(c->h_cur,     c->d_cur,     (size_t)n_tok * n_embd * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
            cudaEventRecord(c->ev_router, c->stream);
        }

        // ------------------------------------------------------------------
        // Phase C: full-batch routing readback, then MoE on the whole S batch.
        // ------------------------------------------------------------------

        double tb_ev0 = b_prof ? q4_now_ms() : 0.0;
        cudaEventSynchronize(c->ev_router);
        if (b_prof) b_ev_ms += q4_now_ms() - tb_ev0;

        // PF13: the PF2+PF3 fallback accumulates its expert hits/misses into
        // d_block_out, so it must start from zero.  The streaming path zeroes
        // d_block_out itself.  The shared expert is added afterwards on the
        // full batch in both cases.
        if (!use_pf_moe)
            cudaMemsetAsync(c->d_block_out, 0, (size_t)n_tok * n_embd * sizeof(float), c->stream);

        if (use_pf_moe) {
            // PF6: pack routing to k_used stride, translate each unique expert
            // into a cache-slot pointer (hit) or NULL (miss), and let
            // tuff_prefill_moe_layer() run hits on Tensor Cores while streaming
            // misses through its 2-bank pinned ping-pong H2D engine.
            const int    n_experts  = (int)m->expert_count;
            const size_t gate_bytes = ggml_row_size((ggml_type_t)pf_gtype, n_embd) * (size_t)inter;
            const size_t up_bytes   = ggml_row_size((ggml_type_t)pf_utype, n_embd) * (size_t)inter;
            const size_t down_bytes = ggml_row_size((ggml_type_t)pf_dtype, inter)  * (size_t)n_embd;

            for (int e = 0; e < n_experts; ++e) {
                c->h_gate_tbl[e] = (const uint8_t *)hl->ffn_gate_exps.data + (size_t)e * gate_bytes;
                c->h_up_tbl[e]   = (const uint8_t *)hl->ffn_up_exps.data   + (size_t)e * up_bytes;
                c->h_down_tbl[e] = (const uint8_t *)hl->ffn_down_exps.data + (size_t)e * down_bytes;
            }
            memset((void *)c->d_gate_tbl, 0, (size_t)n_experts * sizeof(void *));
            memset((void *)c->d_up_tbl,   0, (size_t)n_experts * sizeof(void *));
            memset((void *)c->d_down_tbl, 0, (size_t)n_experts * sizeof(void *));

            const int admit_mode = q4_prefill_admit_mode();
            int *uniq_miss = c->b_uniq_miss;
            int n_uniq_miss = 0;
            // D2D mode: remember every slot hit by this layer so we can bump its
            // LFRU protection to the final tick after all token lookups.  Without
            // this, a hit found while processing token 0 has an older slot_prot
            // than a later token's lookup tick and could be evicted by a miss
            // staged for the same layer.
            int *layer_hits = (admit_mode == 2) ? c->b_hit_slots : NULL;
            int n_layer_hits = 0;
            int miss_freq[256] = {0};
            for (int t = 0; t < n_tok; ++t) {
                const int *t_top_idx = c->h_top_idx + t * 16;
                const float *t_top_w = c->h_top_w + t * 16;
                int slots[16];
                if (c->cache) {
                    q4_cache_lookup_cpu(c->cache, (int)il, t_top_idx, k_used, slots, c->stream);
                } else {
                    for (int k = 0; k < k_used; ++k) slots[k] = -1;
                }
                memcpy(c->h_topk_ids + (size_t)t * k_used, t_top_idx, (size_t)k_used * sizeof(int));
                memcpy(c->h_topk_w   + (size_t)t * k_used, t_top_w,   (size_t)k_used * sizeof(float));
                const size_t pbase = (size_t)t * (size_t)k_used;
                for (int k = 0; k < k_used; ++k) {
                    const int e = t_top_idx[k];
                    if (slots[k] >= 0) {
                        c->b_pair_miss[pbase + k] = 0;
                        c->d_gate_tbl[e] = c->cache->d_gate + (size_t)slots[k] * c->cache->gate_slot;
                        c->d_up_tbl[e]   = c->cache->d_up   + (size_t)slots[k] * c->cache->up_slot;
                        c->d_down_tbl[e] = c->cache->d_down + (size_t)slots[k] * c->cache->down_slot;
                        if (layer_hits && n_layer_hits < Q4_MAX_BATCH * 16)
                            layer_hits[n_layer_hits++] = slots[k];
                    } else {
                        c->b_pair_miss[pbase + k] = 1;
                        // PF11 needs the miss histogram in every admit mode; D2D
                        // admission and the hybrid CPU/PCIe split both use it.
                        if (e >= 0 && e < 256) miss_freq[e]++;
                        if (admit_mode == 1) {
                            // Legacy path needs the list up-front; D2D mode gets each
                            // miss id from tuff_prefill_moe_layer()'s callback.
                            int seen = 0;
                            for (int u = 0; u < n_uniq_miss; ++u) {
                                if (uniq_miss[u] == e) { seen = 1; break; }
                            }
                            if (!seen && n_uniq_miss < Q4_MAX_BATCH * 16) uniq_miss[n_uniq_miss++] = e;
                        }
                    }
                }
            }
            if (layer_hits && c->cache) {
                pthread_mutex_lock(&c->cache->mu);
                uint64_t tick = c->cache->tick;
                for (int i = 0; i < n_layer_hits; ++i) {
                    int s = layer_hits[i];
                    if (s >= 0 && s < c->cache->n_slots) {
                        c->cache->slot_use[s]  = tick;
                        c->cache->slot_prot[s] = tick;
                    }
                }
                pthread_mutex_unlock(&c->cache->mu);
            }
            // Legacy async CPU+PCIe admission (mode 1 only; mode 2 is D2D below).
            if (admit_mode == 1 && c->cache && n_uniq_miss > 0)
                q4_cache_admit(c->cache, hl, (int)il, uniq_miss, n_uniq_miss);

            q4_prefill_d2d_cb_t d2d_cb;
            memset(d2d_cb.allow_admit, 0, sizeof(d2d_cb.allow_admit));
            if (admit_mode == 2 && c->cache) {
                // Fair per-layer quota: prevent later layers from thrashing
                // earlier layers' hot experts during large-chunk prefill.
                int quota = (c->cache->n_layers > 0) ? (c->cache->n_slots / c->cache->n_layers) : 48;
                int res_cnt = 0;
                pthread_mutex_lock(&c->cache->mu);
                int base_key = (int)il * c->cache->n_experts;
                for (int e = 0; e < n_experts && e < 256; ++e) {
                    if (c->cache->map[base_key + e] >= 0) res_cnt++;
                }
                pthread_mutex_unlock(&c->cache->mu);
                int budget = quota - res_cnt;
                if (budget > 0) {
                    for (int pick = 0; pick < budget; ++pick) {
                        int best_e = -1, best_f = 0;
                        for (int e = 0; e < n_experts && e < 256; ++e) {
                            if (!d2d_cb.allow_admit[e] && miss_freq[e] > best_f) {
                                best_f = miss_freq[e];
                                best_e = e;
                            }
                        }
                        if (best_e < 0) break;
                        d2d_cb.allow_admit[best_e] = 1;
                    }
                }
            }

            // PF11: split rare misses to the CPU tail.  Experts selected by
            // D2D admission must stay in the GPU stream so on_miss_staged()
            // can copy them into the LFRU cache; all other misses with
            // 1 <= miss_freq[e] <= TUFF_QWEN4_HYBRID_MAX_TOK are masked out of
            // the streaming layer and handed to the CPU-tail worker.
            const int hybrid_on      = q4_hybrid_prefill_moe_enabled();
            const int hybrid_max_tok = q4_hybrid_max_tok();
            int *cpu_miss_ids = c->b_cpu_miss_ids;
            float *cpu_miss_w = c->b_cpu_miss_w;
            int cpu_n_miss[Q4_MAX_BATCH];
            memset(cpu_n_miss, 0, sizeof(cpu_n_miss));
            int cpu_total = 0;
            int hybrid_submitted = 0;
            if (hybrid_on) {
                for (int t = 0; t < n_tok; ++t) {
                    const size_t pbase = (size_t)t * (size_t)k_used;
                    for (int k = 0; k < k_used; ++k) {
                        const size_t p = pbase + k;
                        if (!c->b_pair_miss[p]) continue;
                        const int e = c->h_topk_ids[p];
                        if (e < 0 || e >= 256) continue;
                        const int f = miss_freq[e];
                        if (f < 1 || f > hybrid_max_tok) continue;
                        if (admit_mode == 2 && d2d_cb.allow_admit[e]) continue;
                        const int m = cpu_n_miss[t]++;
                        cpu_miss_ids[t * 16 + m] = e;
                        cpu_miss_w[t * 16 + m]   = c->h_topk_w[p];
                        c->h_topk_ids[p] = -1;
                        c->h_topk_w[p]   = 0.0f;
                        cpu_total++;
                    }
                }
            }
            // Start the CPU tail before tuff_prefill_moe_layer() so its expert
            // GEMMs overlap the host packing + PCIe H2D issue of the heavier
            // misses.  tuff_prefill_moe_layer() only queues async GPU work, so
            // the join below overlaps the whole streaming pipeline.
            // Reusing the pinned h_miss_accum is safe because the ev_router
            // sync above was recorded after the previous layer's D2H/H2D use of
            // it on c->stream, i.e. that DMA has already completed.
            if (cpu_total > 0) {
                if (!c->hybrid_tail) c->hybrid_tail = q4_hybrid_tail_create();
                if (c->hybrid_tail) {
                    q4_hybrid_tail_job_t job;
                    job.l      = hl;
                    job.cur    = c->h_cur;
                    job.n_tok  = n_tok;
                    job.ids    = cpu_miss_ids;
                    job.w      = cpu_miss_w;
                    job.n_miss = cpu_n_miss;
                    job.n_embd = n_embd;
                    job.inter  = inter;
                    job.out    = c->h_miss_accum;
                    q4_hybrid_tail_submit(c->hybrid_tail, &job);
                    hybrid_submitted = 1;
                }
            }

            tuff_prefill_moe_layer_desc_t desc;
            memset(&desc, 0, sizeof(desc));
            desc.n_experts       = n_experts;
            desc.k_used          = k_used;
            desc.in_dim          = n_embd;
            desc.ffn_dim         = inter;
            desc.gu_type         = pf_gtype;
            desc.down_type       = pf_dtype;
            desc.fused_gu        = 0;
            desc.gate_bytes      = gate_bytes;
            desc.up_bytes        = up_bytes;
            desc.down_bytes      = down_bytes;
            desc.act_mode        = TUFF_MOE_ACT_SWIGLU;
            desc.act_beta        = 0.0f;
            desc.act_linear_beta = 0.0f;
            desc.d_gate          = c->d_gate_tbl;
            desc.d_up            = c->d_up_tbl;
            desc.d_down          = c->d_down_tbl;
            desc.h_gate          = c->h_gate_tbl;
            desc.h_up            = c->h_up_tbl;
            desc.h_down          = c->h_down_tbl;
            desc.h_scale_gu      = NULL;
            desc.h_scale_down    = NULL;
            desc.on_miss_staged  = NULL;
            desc.on_miss_user    = NULL;

            // PF9: cheat the cache warm-up with instant D2D copies of the
            // experts tuff_prefill_moe_layer() already staged in VRAM.
            if (admit_mode == 2 && c->cache) {
                d2d_cb.cache = c->cache;
                d2d_cb.layer = (int)il;
                d2d_cb.gb    = gate_bytes;
                d2d_cb.ub    = up_bytes;
                d2d_cb.db    = down_bytes;
                desc.on_miss_staged = q4_prefill_on_miss_staged;
                desc.on_miss_user   = &d2d_cb;
            }

            if (tuff_prefill_moe_layer(c->prefill_moe_ctx, &desc, n_tok,
                                       c->h_topk_ids, c->h_topk_w,
                                       c->d_cur, c->d_block_out, c->stream) != 0) {
                if (hybrid_submitted) q4_hybrid_tail_wait(c->hybrid_tail);
                fprintf(stderr, "[qwen4_gpu] PF6: tuff_prefill_moe_layer failed at layer %u (S=%d)\n",
                        il, n_tok);
                return -1;
            }

            // PF11: join the CPU tail and add its (zeroed-for-empty-token)
            // [n_tok, n_embd] accumulator to d_block_out with one launch.
            // h_miss_accum is pinned, so the H2D copy and the add are queued
            // behind the streaming layer on the same compute stream.
            if (cpu_total > 0) {
                if (hybrid_submitted) {
                    q4_hybrid_tail_wait(c->hybrid_tail);
                } else {
                    // Thread creation failed: fall back to running the tail
                    // synchronously after the async streaming work is queued.
                    qwen4_cpu_eval_misses_batch(hl, c->h_cur, n_tok, cpu_miss_ids,
                                                cpu_miss_w, cpu_n_miss, n_embd, inter,
                                                c->h_miss_accum);
                }
                cudaMemcpyAsync(c->d_miss_buf, c->h_miss_accum,
                                (size_t)n_tok * n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, c->stream);
                const size_t n_vals = (size_t)n_tok * (size_t)n_embd;
                k_add_vec<<<(int)((n_vals + 255) / 256), 256, 0, c->stream>>>(
                    c->d_block_out, c->d_miss_buf, (int)n_vals);
            }
        } else {
        int *hit_slots = c->b_hit_slots, *hit_tok = c->b_hit_tok;
        float *hit_w = c->b_hit_w;
        int n_hit_total = 0;
        int *miss_ids = c->b_miss_ids;
        float *miss_w = c->b_miss_w;
        int n_miss_per_tok[Q4_MAX_BATCH] = {0};
        int total_miss = 0;
        int *uniq_miss = c->b_uniq_miss;
        int n_uniq_miss = 0;

        for (int t = 0; t < n_tok; ++t) {
            const int *t_top_idx = c->h_top_idx + t * 16;
            const float *t_top_w = c->h_top_w + t * 16;
            int slots[16];
            if (c->cache) {
                q4_cache_lookup_cpu(c->cache, (int)il, t_top_idx, k_used, slots, c->stream);
            } else {
                for (int k = 0; k < k_used; ++k) slots[k] = -1;
            }
            for (int k = 0; k < k_used; ++k) {
                if (slots[k] >= 0) {
                    hit_slots[n_hit_total] = slots[k];
                    hit_tok[n_hit_total] = t;
                    hit_w[n_hit_total] = t_top_w[k];
                    n_hit_total++;
                } else {
                    int m_idx = n_miss_per_tok[t]++;
                    int ex = t_top_idx[k];
                    miss_ids[t * 16 + m_idx] = ex;
                    miss_w[t * 16 + m_idx] = t_top_w[k];
                    total_miss++;
                    int seen = 0;
                    for (int u = 0; u < n_uniq_miss; ++u) {
                        if (uniq_miss[u] == ex) { seen = 1; break; }
                    }
                    if (!seen && n_uniq_miss < Q4_MAX_BATCH * 16) uniq_miss[n_uniq_miss++] = ex;
                }
            }
        }

        if (n_hit_total > 0) {
            ggml_type_t gtype = (ggml_type_t)hl->ffn_gate_exps.info.type;
            ggml_type_t utype = (ggml_type_t)hl->ffn_up_exps.info.type;
            ggml_type_t dtype = (ggml_type_t)hl->ffn_down_exps.info.type;
            int grouped = q4_grouped_moe_enabled() && n_tok >= 4
                       && q4_grouped_pair_ok((int)gtype, (int)utype)
                       && q4_grouped_type_ok((int)dtype)
                       && (n_embd % QK_K) == 0 && (inter % QK_K) == 0;
            if (grouped) {
                int n_groups = q4_group_hits(
                    hit_slots, hit_tok, hit_w, n_hit_total,
                    c->b_g_slot, c->b_g_off, c->b_g_len,
                    c->b_sorted_tok, c->b_sorted_w, c->b_sorted_orig);

                cudaMemcpyAsync(c->d_g_slot,     c->b_g_slot,     (size_t)n_groups   * sizeof(int),   cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_g_off,      c->b_g_off,      (size_t)n_groups   * sizeof(int),   cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_g_len,      c->b_g_len,      (size_t)n_groups   * sizeof(int),   cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_sorted_tok, c->b_sorted_tok, (size_t)n_hit_total * sizeof(int),  cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_sorted_w,   c->b_sorted_w,   (size_t)n_hit_total * sizeof(float), cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_sorted_orig,c->b_sorted_orig,(size_t)n_hit_total * sizeof(int),  cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_hit_tok,    hit_tok,         (size_t)n_hit_total * sizeof(int),  cudaMemcpyHostToDevice, c->stream);

                size_t g_row = ggml_row_size(gtype, n_embd);
                size_t u_row = ggml_row_size(utype, n_embd);
                size_t d_row = ggml_row_size(dtype, inter);

                launch_moe_gateup_swiglu_grouped(
                    c->stream, c->cache->d_gate, c->cache->d_up,
                    c->d_g_slot, c->d_g_off, c->d_g_len, c->d_sorted_tok,
                    c->d_cur, c->d_hit_act,
                    c->cache->gate_slot, c->cache->up_slot, g_row, u_row,
                    (int)gtype, (int)utype, n_embd, inter, n_groups);

                launch_moe_down_accum_grouped(
                    c->stream, c->cache->d_down,
                    c->d_g_slot, c->d_g_off, c->d_g_len,
                    c->d_sorted_tok, c->d_sorted_w, c->d_sorted_orig,
                    c->d_hit_act, c->d_block_out,
                    c->cache->down_slot, d_row, (int)dtype, inter, n_embd, n_groups);
            } else {
                cudaMemcpyAsync(c->d_hit_slots, hit_slots, (size_t)n_hit_total * sizeof(int), cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_hit_tok,   hit_tok,   (size_t)n_hit_total * sizeof(int), cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_hit_w,     hit_w,     (size_t)n_hit_total * sizeof(float), cudaMemcpyHostToDevice, c->stream);
                int h53_ok = 0;
                if (q4_batch_moe_h53_enabled() && in_dim_ok_h53(n_embd) && inter <= 512 && (inter % QK_K) == 0) {
                    int need_x = n_tok * n_embd;
                    int need_a = n_hit_total * inter;
                    int need = need_x > need_a ? need_x : need_a;
                    if (c->h53_cap_floats < need) {
                        if (c->d_h53_q) cudaFree(c->d_h53_q);
                        if (c->d_h53_d) cudaFree(c->d_h53_d);
                        if (c->d_h53_s16) cudaFree(c->d_h53_s16);
                        int cap = need < 32768 ? 32768 : need;
                        if (cudaMalloc(&c->d_h53_q, (size_t)cap) == cudaSuccess &&
                            cudaMalloc(&c->d_h53_d, (size_t)(cap >> 5) * sizeof(float)) == cudaSuccess &&
                            cudaMalloc(&c->d_h53_s16, (size_t)(cap >> 4) * sizeof(float)) == cudaSuccess) {
                            c->h53_cap_floats = cap;
                        } else {
                            c->h53_cap_floats = 0;
                        }
                    }
                    h53_ok = (c->h53_cap_floats >= need);
                }
                int h53_gu = h53_ok &&
                             ((int)gtype == GGML_TYPE_Q3_K || (int)gtype == GGML_TYPE_Q2_K ||
                              (int)utype == GGML_TYPE_Q3_K || (int)utype == GGML_TYPE_Q2_K);
                int h53_dn = h53_ok &&
                             ((int)dtype == GGML_TYPE_Q3_K || (int)dtype == GGML_TYPE_Q2_K);
                if (h53_gu) {
                    int nb_x = n_tok * (n_embd >> 5);
                    k_h53_quant_q8_s16<<<(nb_x + 7) / 8, 256, 0, c->stream>>>(
                        c->d_cur, c->d_h53_q, c->d_h53_d,
                        ((int)gtype == GGML_TYPE_Q2_K || (int)utype == GGML_TYPE_Q2_K) ? c->d_h53_s16 : NULL,
                        n_embd, n_tok);
                    dim3 gu_grid((inter + 7) / 8, n_hit_total);
                    k_moe_gateup_swiglu_batch_h53<<<gu_grid, 256, 0, c->stream>>>(
                        c->cache->d_gate, c->cache->d_up, c->d_hit_slots, c->d_hit_tok, c->d_cur,
                        c->d_h53_q, c->d_h53_d, c->d_h53_s16, c->d_hit_act,
                        c->cache->gate_slot, c->cache->up_slot,
                        ggml_row_size(gtype, n_embd), ggml_row_size(utype, n_embd),
                        (int)gtype, (int)utype, n_embd, inter
                    );
                } else {
                    int gu_warps = n_hit_total * inter;
                    k_moe_gateup_swiglu_batch<<<(gu_warps + 7) / 8, 256, 0, c->stream>>>(
                        c->cache->d_gate, c->cache->d_up, c->d_hit_slots, c->d_hit_tok, c->d_cur, c->d_hit_act,
                        c->cache->gate_slot, c->cache->up_slot,
                        ggml_row_size(gtype, n_embd), ggml_row_size(utype, n_embd),
                        (int)gtype, (int)utype, n_embd, inter, n_hit_total
                    );
                }
                dim3 dn_grid((n_embd + 7) / 8, n_tok);
                if (h53_dn) {
                    int nb_a = n_hit_total * (inter >> 5);
                    k_h53_quant_q8_s16<<<(nb_a + 7) / 8, 256, 0, c->stream>>>(
                        c->d_hit_act, c->d_h53_q, c->d_h53_d,
                        ((int)dtype == GGML_TYPE_Q2_K) ? c->d_h53_s16 : NULL,
                        inter, n_hit_total);
                    k_moe_down_accum_batch_h53<<<dn_grid, 256, 0, c->stream>>>(
                        c->cache->d_down, c->d_hit_slots, c->d_hit_tok, c->d_hit_w,
                        c->d_h53_q, c->d_h53_d, c->d_h53_s16, c->d_block_out,
                        c->cache->down_slot, ggml_row_size(dtype, inter), (int)dtype,
                        inter, n_embd, n_hit_total
                    );
                } else {
                    k_moe_down_accum_batch<<<dn_grid, 256, 0, c->stream>>>(
                        c->cache->d_down, c->d_hit_slots, c->d_hit_tok, c->d_hit_w, c->d_hit_act, c->d_block_out,
                        c->cache->down_slot, ggml_row_size(dtype, inter), (int)dtype,
                        inter, n_embd, n_hit_total
                    );
                }
            }
        }

        if (total_miss > 0) {
            // No on_miss_staged hook on the PF2+PF3 fallback path, so both
            // admission modes 1 and 2 use the legacy async H2D admit here.
            if (q4_prefill_admit_mode() != 0 && c->cache && n_uniq_miss > 0)
                q4_cache_admit(c->cache, hl, (int)il, uniq_miss, n_uniq_miss);
            int n_pcie_u = 0;
            if (c->pcie_enabled && n_uniq_miss >= 4) {
                n_pcie_u = (n_uniq_miss >= 5) ? 2 : 1;
            }
            if (n_pcie_u > 0) {
                int ping = c->pcie_ping;
                c->pcie_ping ^= 1;
                cudaEventSynchronize(c->ev_pcie_free[ping]);
                size_t gb = ggml_row_size((ggml_type_t)hl->ffn_gate_exps.info.type, n_embd) * (size_t)inter;
                size_t ub = ggml_row_size((ggml_type_t)hl->ffn_up_exps.info.type,   n_embd) * (size_t)inter;
                size_t db = ggml_row_size((ggml_type_t)hl->ffn_down_exps.info.type, inter)  * (size_t)n_embd;
                size_t sb = c->pcie_g_slot + c->pcie_u_slot + c->pcie_d_slot;
                for (int j = 0; j < n_pcie_u; ++j) {
                    int ex = uniq_miss[j];
                    int sl = ping * 2 + j;
                    uint8_t *buf = c->h_pcie_stage[ping] + (size_t)j * sb;
                    memcpy(buf,           hl->ffn_gate_exps.data + (size_t)ex * gb, gb);
                    memcpy(buf + gb,      hl->ffn_up_exps.data   + (size_t)ex * ub, ub);
                    memcpy(buf + gb + ub, hl->ffn_down_exps.data + (size_t)ex * db, db);
                    cudaMemcpyAsync(c->d_pcie_gate + (size_t)sl * c->pcie_g_slot, buf,           gb, cudaMemcpyHostToDevice, c->pcie_stream);
                    cudaMemcpyAsync(c->d_pcie_up   + (size_t)sl * c->pcie_u_slot, buf + gb,      ub, cudaMemcpyHostToDevice, c->pcie_stream);
                    cudaMemcpyAsync(c->d_pcie_down + (size_t)sl * c->pcie_d_slot, buf + gb + ub, db, cudaMemcpyHostToDevice, c->pcie_stream);
                }
                cudaEventRecord(c->ev_pcie_h2d, c->pcie_stream);
                cudaStreamWaitEvent(c->stream, c->ev_pcie_h2d, 0);

                // Collect (slot, tok, w) pairs handled by PCIe and filter remaining for CPU
                int p_slots[8], p_tok[8];
                float p_w[8];
                int n_p_pairs = 0;
                int *cpu_miss_ids = c->b_cpu_miss_ids;
                float *cpu_miss_w = c->b_cpu_miss_w;
                int cpu_n_miss[Q4_MAX_BATCH] = {0};
                int cpu_total = 0;
                for (int t = 0; t < n_tok; ++t) {
                    for (int k = 0; k < n_miss_per_tok[t]; ++k) {
                        int ex = miss_ids[t * 16 + k];
                        float w = miss_w[t * 16 + k];
                        int p_j = -1;
                        for (int j = 0; j < n_pcie_u; ++j) {
                            if (uniq_miss[j] == ex) { p_j = j; break; }
                        }
                        if (p_j >= 0 && n_p_pairs < 8) {
                            p_slots[n_p_pairs] = ping * 2 + p_j;
                            p_tok[n_p_pairs] = t;
                            p_w[n_p_pairs] = w;
                            n_p_pairs++;
                        } else {
                            int cm = cpu_n_miss[t]++;
                            cpu_miss_ids[t * 16 + cm] = ex;
                            cpu_miss_w[t * 16 + cm] = w;
                            cpu_total++;
                        }
                    }
                }
                if (n_p_pairs > 0) {
                    cudaMemcpyAsync(c->d_pcie_slots, p_slots, (size_t)n_p_pairs * sizeof(int),   cudaMemcpyHostToDevice, c->stream);
                    cudaMemcpyAsync(c->d_pcie_tok,   p_tok,   (size_t)n_p_pairs * sizeof(int),   cudaMemcpyHostToDevice, c->stream);
                    cudaMemcpyAsync(c->d_pcie_w,     p_w,     (size_t)n_p_pairs * sizeof(float), cudaMemcpyHostToDevice, c->stream);
                    ggml_type_t gtype = (ggml_type_t)hl->ffn_gate_exps.info.type;
                    ggml_type_t utype = (ggml_type_t)hl->ffn_up_exps.info.type;
                    ggml_type_t dtype = (ggml_type_t)hl->ffn_down_exps.info.type;
                    k_moe_gateup_swiglu_batch<<<(n_p_pairs * inter + 7) / 8, 256, 0, c->stream>>>(
                        c->d_pcie_gate, c->d_pcie_up, c->d_pcie_slots, c->d_pcie_tok, c->d_cur, c->d_pcie_act,
                        c->pcie_g_slot, c->pcie_u_slot,
                        ggml_row_size(gtype, n_embd), ggml_row_size(utype, n_embd),
                        (int)gtype, (int)utype, n_embd, inter, n_p_pairs
                    );
                    dim3 dn_grid((n_embd + 7) / 8, n_tok);
                    k_moe_down_accum_batch<<<dn_grid, 256, 0, c->stream>>>(
                        c->d_pcie_down, c->d_pcie_slots, c->d_pcie_tok, c->d_pcie_w, c->d_pcie_act, c->d_block_out,
                        c->pcie_d_slot, ggml_row_size(dtype, inter), (int)dtype,
                        inter, n_embd, n_p_pairs
                    );
                    cudaEventRecord(c->ev_pcie_free[ping], c->stream);
                }
                if (cpu_total > 0) {
                    double tb_c0 = b_prof ? q4_now_ms() : 0.0;
                    qwen4_cpu_eval_misses_batch(hl, c->h_cur, n_tok, cpu_miss_ids, cpu_miss_w, cpu_n_miss, n_embd, inter, c->h_miss_accum);
                    if (b_prof) { b_cpu_ms += q4_now_ms() - tb_c0; b_umiss += (n_uniq_miss - n_pcie_u); b_tmiss += cpu_total; }
                    cudaMemcpyAsync(c->d_miss_buf, c->h_miss_accum, (size_t)n_tok * n_embd * sizeof(float), cudaMemcpyHostToDevice, c->stream);
                    for (int t = 0; t < n_tok; ++t) {
                        if (cpu_n_miss[t] > 0) {
                            k_add_vec<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(
                                c->d_block_out + (size_t)t * n_embd, c->d_miss_buf + (size_t)t * n_embd, n_embd);
                        }
                    }
                }
            } else {
                double tb_c0 = b_prof ? q4_now_ms() : 0.0;
                qwen4_cpu_eval_misses_batch(hl, c->h_cur, n_tok, miss_ids, miss_w, n_miss_per_tok, n_embd, inter, c->h_miss_accum);
                if (b_prof) { b_cpu_ms += q4_now_ms() - tb_c0; b_umiss += n_uniq_miss; b_tmiss += total_miss; }
                cudaMemcpyAsync(c->d_miss_buf, c->h_miss_accum, (size_t)n_tok * n_embd * sizeof(float), cudaMemcpyHostToDevice, c->stream);
                for (int t = 0; t < n_tok; ++t) {
                    if (n_miss_per_tok[t] > 0) {
                        k_add_vec<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(
                            c->d_block_out + (size_t)t * n_embd, c->d_miss_buf + (size_t)t * n_embd, n_embd);
                    }
                }
            }
        }
        } // !use_pf_moe (PF2+PF3 fallback)

        // PF13: deferred shared-expert add on the full n_tok batch, after the
        // routed MoE output has been written by either path.
        if (fast) {
            k_shexp_accum_batch<<<dim3((n_embd + 255) / 256, n_tok), 256, 0, c->stream>>>(
                c->d_sd, c->d_sdot, c->d_block_out, n_embd, sdot_stride);
        } else {
            for (int t = 0; t < n_tok; ++t) {
                k_shexp_accum<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(
                    c->d_sd + (size_t)t * n_embd, c->d_sdot + (size_t)t * 4,
                    c->d_block_out + (size_t)t * n_embd, n_embd);
            }
        }

        if (fast) {
            k_hc_combine_batch<<<dim3((hc_dim + 255) / 256, n_tok), 256, 0, c->stream>>>(
                c->d_res_hc, c->d_block_out, c->d_inject, n_embd, hc);
        } else {
            for (int t = 0; t < n_tok; ++t) {
                k_hc_combine<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(
                    c->d_res_hc + (size_t)t * hc_dim, c->d_block_out + (size_t)t * n_embd,
                    c->d_inject + (size_t)t * 16, n_embd, hc);
            }
        }
    }

    // Output HC mix + batched output projection + argmax
    double tb_o0 = b_prof ? q4_now_ms() : 0.0;
    int32_t h_best[Q4_MAX_BATCH] = {0};
    if (logits_out || argmax_out) {
        // PF13: output HC mix is micro-sliced too (d_xn/d_lo_* are per-slice
        // scratch); it writes the full-batch d_cur consumed below.
        for (int s0 = 0; s0 < n_tok; s0 += Q4_SUB_BATCH) {
            const int sc = (n_tok - s0 < Q4_SUB_BATCH) ? (n_tok - s0) : Q4_SUB_BATCH;
            launch_hc_mix_batch(c, &c->output_hc_norm, &c->output_hc_down, &c->output_hc_up, 0, sc, s0);
        }
        for (int off = 0; off < n_tok; off += 4) {
            int c_out = (n_tok - off > 4) ? 4 : (n_tok - off);
            launch_gemv_batch(&c->output_weight, c->d_cur + (size_t)off * n_embd, c->d_logits,
                              c_out, n_embd, (int)m->vocab_size, c->stream);
            if (logits_out) {
                cudaMemcpyAsync(logits_out + (size_t)off * m->vocab_size, c->d_logits,
                                (size_t)c_out * m->vocab_size * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
            }
            if (argmax_out) {
                for (int t = 0; t < c_out; ++t) {
                    k_argmax_stage1<<<256, 256, 0, c->stream>>>(
                        c->d_logits + (size_t)t * m->vocab_size, (int)m->vocab_size, c->d_blk_val, c->d_blk_idx);
                    k_argmax_stage2<<<1, 256, 0, c->stream>>>(c->d_blk_val, c->d_blk_idx, 256, c->d_best_tok + off + t);
                }
            }
        }
        if (argmax_out) {
            cudaMemcpyAsync(h_best, c->d_best_tok, (size_t)n_tok * sizeof(int32_t), cudaMemcpyDeviceToHost, c->stream);
        }
    }
    cudaStreamSynchronize(c->stream);
    if (b_prof) {
        b_out_ms += q4_now_ms() - tb_o0;
        b_steps++;
        if (b_steps % 16 == 0) {
            fprintf(stderr, "[BATCH PROF %d steps] ev_router_wait=%.2f ms cpu_miss=%.2f ms out=%.2f ms (uniq_miss=%.1f tot_miss=%.1f/step)\n",
                    b_steps, b_ev_ms / b_steps, b_cpu_ms / b_steps, b_out_ms / b_steps,
                    (double)b_umiss / b_steps, (double)b_tmiss / b_steps);
        }
    }
    if (argmax_out) {
        for (int t = 0; t < n_tok; ++t) argmax_out[t] = h_best[t];
    }
    c->last_batch_n = n_tok;
    c->last_batch_pos0 = pos0;
    return 0;
}

int qwen4_gpu_max_batch(const qwen4_gpu_ctx_t *c) {
    if (!c) return 4;
    if (q4_prefill_fast_enabled()) {
        static int chunk = -1;
        if (chunk < 0) {
            const char *e = getenv("TUFF_QWEN4_PREFILL_CHUNK");
            // PF13: default chunk is now 1024 (Q4_MAX_BATCH); clamped to a valid range.
            int v = (e && e[0]) ? atoi(e) : 1024;
            if (v < 1) v = 1;
            if (v > Q4_MAX_BATCH) v = Q4_MAX_BATCH;
            chunk = v;
        }
        return chunk;
    }
    if (q4_prefill_gemm_enabled()) return 16;
    return 4;
}

int qwen4_gpu_rollback(qwen4_gpu_ctx_t *c, int n_keep) {
    if (!c) return -1;
    if (n_keep < 1 || n_keep >= c->last_batch_n) return 0;
    int idx = n_keep - 1;
    if (idx >= c->ckpt_allocated) return -1;
    if (c->conv_pool_bytes > 0) {
        cudaMemcpyAsync(c->d_conv_pool, c->d_ckpt_conv[idx], c->conv_pool_bytes, cudaMemcpyDeviceToDevice, c->stream);
    }
    if (c->ssm_pool_bytes > 0) {
        cudaMemcpyAsync(c->d_ssm_pool, c->d_ckpt_ssm[idx], c->ssm_pool_bytes, cudaMemcpyDeviceToDevice, c->stream);
    }
    if (c->ple_hist_bytes > 0) {
        cudaMemcpyAsync(c->d_ple_conv_hist, c->d_ckpt_ple[idx], c->ple_hist_bytes, cudaMemcpyDeviceToDevice, c->stream);
    }
    cudaStreamSynchronize(c->stream);
    return 0;
}

__global__ void k_mtp_enorm_repeat(
    const float * __restrict__ tok_embd,
    const float * __restrict__ enorm_w,
    float * __restrict__ eh_in,
    int n_embd,
    int hc,
    float eps
) {
    __shared__ float s_sum[256];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float v = tok_embd[i];
        ss += v * v;
    }
    s_sum[threadIdx.x] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] / (float)n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float val = tok_embd[i] * inv * enorm_w[i];
        for (int s = 0; s < hc; ++s) {
            eh_in[(size_t)s * (2 * n_embd) + i] = val;
        }
    }
}

__global__ void k_mtp_hnorm_concat(
    const float * __restrict__ res_hc,
    const float * __restrict__ hnorm_w,
    float * __restrict__ eh_in,
    int n_embd,
    int hc,
    int hnorm_full_hc,
    float eps
) {
    __shared__ float s_sum[256];
    if (hnorm_full_hc) {
        int hc_dim = hc * n_embd;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < hc_dim; i += blockDim.x) {
            float v = res_hc[i];
            ss += v * v;
        }
        s_sum[threadIdx.x] = ss;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
            __syncthreads();
        }
        float inv = rsqrtf(s_sum[0] / (float)hc_dim + eps);
        for (int i = threadIdx.x; i < hc_dim; i += blockDim.x) {
            int s = i / n_embd;
            int d = i % n_embd;
            eh_in[(size_t)s * (2 * n_embd) + n_embd + d] = res_hc[i] * inv * hnorm_w[i];
        }
    } else {
        int s = blockIdx.x;
        const float *x = res_hc + (size_t)s * n_embd;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            float v = x[i];
            ss += v * v;
        }
        s_sum[threadIdx.x] = ss;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
            __syncthreads();
        }
        float inv = rsqrtf(s_sum[0] / (float)n_embd + eps);
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            eh_in[(size_t)s * (2 * n_embd) + n_embd + i] = x[i] * inv * hnorm_w[i];
        }
    }
}

int qwen4_gpu_has_mtp(const qwen4_gpu_ctx_t *c) {
    return (c && c->has_mtp) ? 1 : 0;
}

static inline int q4_mtp_vocab(int full_vocab) {
    static int raw_v = -2;
    if (raw_v == -2) {
        const char *e = getenv("TUFF_QWEN4_MTP_VOCAB");
        raw_v = (e && *e) ? atoi(e) : 96000;
    }
    return (raw_v <= 0 || raw_v >= full_vocab) ? full_vocab : raw_v;
}

int32_t qwen4_gpu_mtp_draft(qwen4_gpu_ctx_t *c, int32_t token, int pos, int res_idx, float *out_p1) {
    if (!c || !c->has_mtp) return -1;
    const qwen4_model_t *m = c->m;
    const int n_embd = (int)m->n_embd;
    const int hc = (int)m->hc_count;
    const int hc_dim = hc * n_embd;
    const q4_layer_t *hl = &m->mtp_layer;
    const q4_dev_layer_t *dl = &c->mtp_layer;
    int mtp_layer_id = (int)m->block_count;

    host_dequant_row(&m->token_embd, token, c->h_inpL);
    cudaMemcpyAsync(c->d_cur, c->h_inpL, (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice, c->stream);

    k_mtp_enorm_repeat<<<1, 256, 0, c->stream>>>(
        c->d_cur, (const float *)c->nextn_enorm.dev, c->d_mtp_eh_in, n_embd, hc, m->rms_norm_eps);
    int hnorm_full = (c->nextn_hnorm.in_dim == hc_dim) ? 1 : 0;
    k_mtp_hnorm_concat<<<hnorm_full ? 1 : hc, 256, 0, c->stream>>>(
        c->d_res_hc + (size_t)res_idx * hc_dim, (const float *)c->nextn_hnorm.dev,
        c->d_mtp_eh_in, n_embd, hc, hnorm_full, m->rms_norm_eps);
    launch_gemv_batch(&c->nextn_eh_proj, c->d_mtp_eh_in, c->d_mtp_res_hc, hc, 2 * n_embd, n_embd, c->stream);

    float *saved_res_hc = c->d_res_hc;
    c->d_res_hc = c->d_mtp_res_hc;

    launch_hc_mix(c, &dl->hc_attn_norm, &dl->hc_attn_down_inject, &dl->hc_attn_up, 1);
    launch_gemv(&dl->attn_q, c->d_cur, c->d_xq8, c->d_qfull, c->stream);
    launch_gemv(&dl->attn_k, c->d_cur, c->d_xq8, c->d_kcur,  c->stream);
    launch_gemv(&dl->attn_v, c->d_cur, c->d_xq8, c->d_vcur,  c->stream);
    int hd = (int)m->key_length;
    int nh = (int)m->head_count;
    int nkv = (int)m->head_count_kv;
    int half_rot = (int)m->rope_dim_count / 2;
    int kv_dim = nkv * hd;
    k_attn_prep_rope_kv<<<nh + nkv, hd, 0, c->stream>>>(
        c->d_qfull, c->d_kcur, c->d_vcur,
        (const float *)dl->attn_q_norm.dev, (const float *)dl->attn_k_norm.dev,
        c->d_q, c->d_gate,
        c->d_mtp_k_cache + (size_t)pos * kv_dim,
        c->d_mtp_v_cache + (size_t)pos * kv_dim,
        nh, nkv, hd, half_rot, pos, m->rope_freq_base, m->rms_norm_eps
    );
    if (c->use_qsa && hl->is_qsa) {
        launch_qsa_decode_attn(c, (uint32_t)m->block_count, dl, 0, pos, 0,
                               c->d_mtp_k_cache, c->d_mtp_v_cache);
    } else {
        k_attn_sdpa_gate<<<nh, hd, 0, c->stream>>>(
            c->d_q, c->d_gate, c->d_mtp_k_cache, c->d_mtp_v_cache, c->d_attn_pre,
            nh, nkv, hd, pos + 1
        );
    }
    launch_gemv(&dl->attn_output, c->d_attn_pre, c->d_xq8, c->d_block_out, c->stream);
    k_hc_combine<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(c->d_res_hc, c->d_block_out, c->d_inject, n_embd, hc);

    launch_hc_mix(c, &dl->hc_ffn_norm, &dl->hc_ffn_down_inject, &dl->hc_ffn_up, 1);
    launch_gemv(&dl->ffn_gate_inp, c->d_cur, c->d_xq8, c->d_r_logits, c->stream);
    int k_used = (int)m->expert_used_count;
    int inter = (int)m->expert_ffn_len;
    k_moe_router_topk<<<1, 256, 0, c->stream>>>(c->d_r_logits, c->d_top_idx, c->d_top_w, (int)m->expert_count, k_used);
    cudaMemcpyAsync(c->h_top_idx, c->d_top_idx, (size_t)k_used * sizeof(int), cudaMemcpyDeviceToHost, c->stream);
    cudaMemcpyAsync(c->h_top_w,   c->d_top_w,   (size_t)k_used * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
    cudaMemcpyAsync(c->h_cur,     c->d_cur,     (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
    cudaEventRecord(c->ev_router, c->stream);

    launch_gemv(&dl->ffn_gate_shexp, c->d_cur, c->d_xq8, c->d_sg, c->stream);
    launch_gemv(&dl->ffn_up_shexp,   c->d_cur, c->d_xq8, c->d_su, c->stream);
    k_swiglu_vec<<<(inter + 255) / 256, 256, 0, c->stream>>>(c->d_sg, c->d_su, c->d_sg, inter);
    launch_gemv(&dl->ffn_down_shexp, c->d_sg, c->d_xq8, c->d_sd, c->stream);
    launch_gemv(&dl->ffn_gate_inp_shexp, c->d_cur, c->d_xq8, c->d_sdot, c->stream);
    k_shexp_set<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(c->d_sd, c->d_sdot, c->d_block_out, n_embd);

    cudaEventSynchronize(c->ev_router);

    int slots[16], hit_slots[16], miss_ids[16];
    float hit_w[16], miss_w[16];
    int n_hit = 0, n_miss = 0;
    if (c->cache) {
        q4_cache_lookup_cpu(c->cache, mtp_layer_id, c->h_top_idx, k_used, slots, c->stream);
        for (int k = 0; k < k_used; ++k) {
            if (slots[k] >= 0) { hit_slots[n_hit] = slots[k]; hit_w[n_hit] = c->h_top_w[k]; n_hit++; }
            else { miss_ids[n_miss] = c->h_top_idx[k]; miss_w[n_miss] = c->h_top_w[k]; n_miss++; }
        }
    } else {
        for (int k = 0; k < k_used; ++k) { miss_ids[n_miss] = c->h_top_idx[k]; miss_w[n_miss] = c->h_top_w[k]; n_miss++; }
    }

    if (n_hit > 0) {
        cudaMemcpyAsync(c->d_hit_slots, hit_slots, (size_t)n_hit * sizeof(int), cudaMemcpyHostToDevice, c->stream);
        cudaMemcpyAsync(c->d_hit_w,     hit_w,     (size_t)n_hit * sizeof(float), cudaMemcpyHostToDevice, c->stream);
        int gu_warps = n_hit * inter;
        ggml_type_t gtype = (ggml_type_t)hl->ffn_gate_exps.info.type;
        ggml_type_t utype = (ggml_type_t)hl->ffn_up_exps.info.type;
        ggml_type_t dtype = (ggml_type_t)hl->ffn_down_exps.info.type;
        k_moe_gateup_swiglu<<<(gu_warps + 7) / 8, 256, 0, c->stream>>>(
            c->cache->d_gate, c->cache->d_up, c->d_hit_slots, c->d_cur, c->d_hit_act,
            c->cache->gate_slot, c->cache->up_slot,
            ggml_row_size(gtype, n_embd), ggml_row_size(utype, n_embd),
            (int)gtype, (int)utype, n_embd, inter, n_hit
        );
        k_moe_down_accum<<<(n_embd + 7) / 8, 256, 0, c->stream>>>(
            c->cache->d_down, c->d_hit_slots, c->d_hit_w, c->d_hit_act, c->d_block_out,
            c->cache->down_slot, ggml_row_size(dtype, inter), (int)dtype,
            inter, n_embd, n_hit
        );
    }
    if (n_miss > 0) {
        qwen4_cpu_eval_misses(hl, c->h_cur, miss_ids, miss_w, n_miss, n_embd, inter, c->h_miss_accum);
        cudaMemcpyAsync(c->d_miss_buf, c->h_miss_accum, (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice, c->stream);
        k_add_vec<<<(n_embd + 255) / 256, 256, 0, c->stream>>>(c->d_block_out, c->d_miss_buf, n_embd);
        if (c->cache) q4_cache_admit(c->cache, hl, mtp_layer_id, miss_ids, n_miss);
    }
    k_hc_combine<<<(hc_dim + 255) / 256, 256, 0, c->stream>>>(c->d_res_hc, c->d_block_out, c->d_inject, n_embd, hc);

    launch_hc_mix(c, &c->nextn_hc_head_norm, &c->nextn_hc_head_down, &c->nextn_hc_head_up, 0);
    c->d_res_hc = saved_res_hc;

    int mtp_vocab = q4_mtp_vocab((int)m->vocab_size);
    q4_dev_t mtp_out = c->output_weight;
    mtp_out.out_dim = mtp_vocab;
    launch_gemv(&mtp_out, c->d_cur, c->d_xq8, c->d_logits, c->stream);
    k_argmax_stage1<<<256, 256, 0, c->stream>>>(c->d_logits, mtp_vocab, c->d_blk_val, c->d_blk_idx);
    k_argmax_stage2<<<1, 256, 0, c->stream>>>(c->d_blk_val, c->d_blk_idx, 256, c->d_best_tok);

    int32_t draft_tok = -1;
    float p1 = 1.0f;
    cudaMemcpyAsync(&draft_tok, c->d_best_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, c->stream);
    if (out_p1) {
        k_mtp_p1_stage1<<<256, 256, 0, c->stream>>>(c->d_logits, mtp_vocab, c->d_blk_val, (float *)c->d_blk_idx);
        k_mtp_p1_stage2<<<1, 256, 0, c->stream>>>((const float *)c->d_blk_idx, 256, c->d_sdot);
        cudaMemcpyAsync(&p1, c->d_sdot, sizeof(float), cudaMemcpyDeviceToHost, c->stream);
    }
    cudaStreamSynchronize(c->stream);
    if (out_p1) *out_p1 = p1;
    return draft_tok;
}

// ============================================================================
// Synthetic GPU parity self-test for the new GSQ-RCO quant types.
// ============================================================================
__global__ void k_q4_selftest_rowdot(
    const uint8_t * __restrict__ W, const float * __restrict__ x,
    float * __restrict__ y, int n_rows, int in_dim, size_t row_bytes, int type) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (w >= n_rows) return;
    float s = warp_sum(d_dot_quant_row(W + (size_t)w * row_bytes, type, x, in_dim, lane));
    if (lane == 0) y[w] = s;
}

static uint32_t q4st_rand_state = 0x9e3779b9u;
static uint32_t q4st_rand(void) {
    uint32_t x = q4st_rand_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    q4st_rand_state = x;
    return x;
}
static float q4st_frand(void) {
    return ((float)(int32_t)(q4st_rand() & 0xffffu) - 32768.0f) / 32768.0f;
}
static uint16_t q4st_f2h(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    memcpy(&u, &h, sizeof(u));
    return u;
}
static void q4st_fill_blocks(int type, uint8_t *buf, int n_rows, int in_dim) {
    const ggml_type_traits_t *tr = ggml_get_type_traits((ggml_type_t)type);
    size_t rb = ggml_row_size((ggml_type_t)type, in_dim);
    int nb_blk = in_dim / tr->block_size;
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb_blk; ++b) {
            uint8_t *p = buf + (size_t)r * rb + (size_t)b * tr->type_size;
            for (size_t k = 0; k < tr->type_size; ++k) p[k] = (uint8_t)q4st_rand();
            if (type == GGML_TYPE_Q2_0) {
                uint16_t d = q4st_f2h(0.03f); memcpy(p, &d, 2);
            } else if (type == GGML_TYPE_Q2_K) {
                uint16_t d = q4st_f2h(0.02f), dmin = q4st_f2h(0.01f);
                memcpy(p + 80, &d, 2); memcpy(p + 82, &dmin, 2);
            } else if (type == GGML_TYPE_Q3_K) {
                uint16_t d = q4st_f2h(0.005f); memcpy(p + 108, &d, 2);
            }
        }
    }
}
static double q4st_dot_row_deq(int type, const uint8_t *row, int in_dim, const float *x, float *tmp) {
    dequantize_row((ggml_type_t)type, row, tmp, in_dim);
    double s = 0.0;
    for (int i = 0; i < in_dim; ++i) s += (double)tmp[i] * (double)x[i];
    return s;
}

extern "C" int qwen4_gpu_quant_selftest(void) {
    int total_bad = 0;
    const int types[3] = { GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K };
    const char *names[3] = { "Q2_0", "Q2_K", "Q3_K" };
    cudaStream_t st = 0;

    for (int ti = 0; ti < 3; ++ti) {
        const int type = types[ti];
        const int in_dim = 256;
        const int rows = 8;
        const size_t rb = ggml_row_size((ggml_type_t)type, in_dim);
        uint8_t *hW = (uint8_t *)malloc(rb * rows);
        uint8_t *hWg = (uint8_t *)malloc(rb * in_dim);
        uint8_t *hWu = (uint8_t *)malloc(rb * in_dim);
        uint8_t *hWd = (uint8_t *)malloc(rb * 64);
        q4st_fill_blocks(type, hW, rows, in_dim);
        q4st_fill_blocks(type, hWg, in_dim, in_dim);
        q4st_fill_blocks(type, hWu, in_dim, in_dim);
        q4st_fill_blocks(type, hWd, 64, in_dim);
        float *hx = (float *)malloc(sizeof(float) * in_dim);
        for (int i = 0; i < in_dim; ++i) hx[i] = 0.4f * q4st_frand();
        float *htmp = (float *)malloc(sizeof(float) * in_dim);

        // ---- 1. per-row dot kernel (decode per-token path) ----
        uint8_t *dW = NULL; float *dx = NULL, *dy = NULL;
        cudaMalloc(&dW, rb * rows);
        cudaMalloc(&dx, sizeof(float) * in_dim);
        cudaMalloc(&dy, sizeof(float) * rows);
        cudaMemcpy(dW, hW, rb * rows, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx, sizeof(float) * in_dim, cudaMemcpyHostToDevice);
        k_q4_selftest_rowdot<<<(rows * 32 + 255) / 256, 256>>>(dW, dx, dy, rows, in_dim, rb, type);
        float hgot[8] = {0};
        cudaMemcpy(hgot, dy, sizeof(float) * rows, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (int r = 0; r < rows; ++r) {
            double ref = q4st_dot_row_deq(type, hW + (size_t)r * rb, in_dim, hx, htmp);
            if (fabs((double)hgot[r] - ref) > 2e-3 * fmax(1.0, fabs(ref))) bad++;
        }
        printf("[qwen4-gpu-selftest] %s row dot: %s (%d bad)\n", names[ti], bad ? "FAIL" : "PASS", bad);
        total_bad += bad;
        cudaFree(dW); cudaFree(dx); cudaFree(dy);

        // ---- 2. grouped MoE kernels (2 tokens, 1 expert) ----
        const int n_tok = 2, ffn = 256, out_dim = 64;
        float *hx2 = (float *)malloc(sizeof(float) * n_tok * in_dim);
        for (int t = 0; t < n_tok; ++t)
            for (int i = 0; i < in_dim; ++i) hx2[t * in_dim + i] = 0.4f * q4st_frand();
        float *ref_act = (float *)calloc((size_t)n_tok * ffn, sizeof(float));
        float *ref_out = (float *)calloc((size_t)n_tok * out_dim, sizeof(float));
        float *tmpffn = (float *)malloc(sizeof(float) * ffn);
        for (int t = 0; t < n_tok; ++t) {
            for (int r = 0; r < ffn; ++r) {
                double g = q4st_dot_row_deq(type, hWg + (size_t)r * rb, in_dim, hx2 + t * in_dim, htmp);
                double u = q4st_dot_row_deq(type, hWu + (size_t)r * rb, in_dim, hx2 + t * in_dim, htmp);
                float gg = (float)g;
                ref_act[t * ffn + r] = (gg / (1.0f + expf(-gg))) * (float)u;
            }
            for (int c = 0; c < out_dim; ++c) {
                dequantize_row((ggml_type_t)type, hWd + (size_t)c * rb, tmpffn, ffn);
                double s = 0.0;
                for (int r = 0; r < ffn; ++r) s += (double)tmpffn[r] * (double)ref_act[t * ffn + r];
                ref_out[t * out_dim + c] = (float)s;
            }
        }
        uint8_t *dWg = NULL, *dWu = NULL, *dWd = NULL;
        float *dx2 = NULL, *dact = NULL, *dterms = NULL;
        int *d_gs = NULL, *d_go = NULL, *d_gl = NULL, *d_st = NULL, *d_so = NULL;
        float *d_sw = NULL;
        cudaMalloc(&dWg, rb * ffn); cudaMalloc(&dWu, rb * ffn); cudaMalloc(&dWd, rb * out_dim);
        cudaMemcpy(dWg, hWg, rb * ffn, cudaMemcpyHostToDevice);
        cudaMemcpy(dWu, hWu, rb * ffn, cudaMemcpyHostToDevice);
        cudaMemcpy(dWd, hWd, rb * out_dim, cudaMemcpyHostToDevice);
        cudaMalloc(&dx2, sizeof(float) * n_tok * in_dim);
        cudaMemcpy(dx2, hx2, sizeof(float) * n_tok * in_dim, cudaMemcpyHostToDevice);
        cudaMalloc(&dact, sizeof(float) * n_tok * ffn);
        cudaMalloc(&dterms, sizeof(float) * n_tok * out_dim);
        cudaMemset(dterms, 0, sizeof(float) * n_tok * out_dim);
        cudaMalloc(&d_gs, sizeof(int)); cudaMalloc(&d_go, sizeof(int)); cudaMalloc(&d_gl, sizeof(int));
        cudaMalloc(&d_st, sizeof(int) * n_tok); cudaMalloc(&d_so, sizeof(int) * n_tok);
        cudaMalloc(&d_sw, sizeof(float) * n_tok);
        int h_gs = 0, h_go = 0, h_gl = n_tok, h_st[2] = {0, 1}, h_so[2] = {0, 1};
        float h_sw[2] = {1.0f, 1.0f};
        cudaMemcpy(d_gs, &h_gs, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_go, &h_go, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gl, &h_gl, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_st, h_st, sizeof(h_st), cudaMemcpyHostToDevice);
        cudaMemcpy(d_so, h_so, sizeof(h_so), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sw, h_sw, sizeof(h_sw), cudaMemcpyHostToDevice);

#define Q4ST_LAUNCH_GU(GT) \
        k_moe_gateup_swiglu_grouped<GT, GT, Q4_GROUP_T><<<(ffn + 7) / 8, 256, 0, st>>>( \
            dWg, dWu, d_gs, d_go, d_gl, d_st, dx2, dact, rb * ffn, rb * ffn, rb, rb, in_dim, ffn, 1)
#define Q4ST_LAUNCH_DN(DT) \
        k_moe_down_accum_grouped<DT, Q4_GROUP_T><<<(out_dim + 7) / 8, 256, 0, st>>>( \
            dWd, d_gs, d_go, d_gl, d_st, d_sw, d_so, dact, dterms, rb * out_dim, rb, ffn, out_dim, 1)
        if (type == GGML_TYPE_Q2_0) { Q4ST_LAUNCH_GU(GGML_TYPE_Q2_0); Q4ST_LAUNCH_DN(GGML_TYPE_Q2_0); }
        else if (type == GGML_TYPE_Q2_K) { Q4ST_LAUNCH_GU(GGML_TYPE_Q2_K); Q4ST_LAUNCH_DN(GGML_TYPE_Q2_K); }
        else { Q4ST_LAUNCH_GU(GGML_TYPE_Q3_K); Q4ST_LAUNCH_DN(GGML_TYPE_Q3_K); }
#undef Q4ST_LAUNCH_GU
#undef Q4ST_LAUNCH_DN
        float *h_act_got = (float *)malloc(sizeof(float) * n_tok * ffn);
        float *h_terms_got = (float *)malloc(sizeof(float) * n_tok * out_dim);
        cudaMemcpy(h_act_got, dact, sizeof(float) * n_tok * ffn, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_terms_got, dterms, sizeof(float) * n_tok * out_dim, cudaMemcpyDeviceToHost);
        bad = 0;
        for (int i = 0; i < n_tok * ffn; ++i)
            if (fabsf(h_act_got[i] - ref_act[i]) > 2e-2f * fmaxf(1.0f, fabsf(ref_act[i]))) bad++;
        for (int i = 0; i < n_tok * out_dim; ++i)
            if (fabsf(h_terms_got[i] - ref_out[i]) > 3e-2f * fmaxf(1.0f, fabsf(ref_out[i]))) bad++;
        printf("[qwen4-gpu-selftest] %s grouped MoE: %s (%d bad)\n", names[ti], bad ? "FAIL" : "PASS", bad);
        total_bad += bad;

        // ---- 3. Tensor-Core prefill dense GEMM ----
        const int S = 8, od = 64;
        size_t rb_od = ggml_row_size((ggml_type_t)type, in_dim);
        uint8_t *hWp = (uint8_t *)malloc(rb_od * od);
        q4st_fill_blocks(type, hWp, od, in_dim);
        float *hXp = (float *)malloc(sizeof(float) * S * in_dim);
        for (int i = 0; i < S * in_dim; ++i) hXp[i] = 0.4f * q4st_frand();
        float *refY = (float *)calloc((size_t)S * od, sizeof(float));
        for (int s = 0; s < S; ++s)
            for (int c = 0; c < od; ++c)
                refY[s * od + c] = (float)q4st_dot_row_deq(type, hWp + (size_t)c * rb_od, in_dim, hXp + s * in_dim, htmp);
        uint8_t *dWp = NULL; float *dXp = NULL, *dYp = NULL;
        cudaMalloc(&dWp, rb_od * od); cudaMalloc(&dXp, sizeof(float) * S * in_dim); cudaMalloc(&dYp, sizeof(float) * S * od);
        cudaMemcpy(dWp, hWp, rb_od * od, cudaMemcpyHostToDevice);
        cudaMemcpy(dXp, hXp, sizeof(float) * S * in_dim, cudaMemcpyHostToDevice);
        cudaMemset(dYp, 0, sizeof(float) * S * od);
        tuff_prefill_gemm_dense(type, dWp, dXp, dYp, S, in_dim, od, 0, st);
        float *hYp = (float *)malloc(sizeof(float) * S * od);
        cudaMemcpy(hYp, dYp, sizeof(float) * S * od, cudaMemcpyDeviceToHost);
        bad = 0;
        for (int i = 0; i < S * od; ++i)
            if (fabsf(hYp[i] - refY[i]) > 3e-2f * fmaxf(1.0f, fabsf(refY[i]))) bad++;
        printf("[qwen4-gpu-selftest] %s prefill dense GEMM: %s (%d bad)\n", names[ti], bad ? "FAIL" : "PASS", bad);
        total_bad += bad;

        // ---- 4. Tensor-Core prefill MoE GEMM (gu + down) ----
        // Reuse hWg/hWu/hWd and hx2; 1 active expert, 2 pairs.
        int h_offs[2] = {0, 2}, h_tok[2] = {0, 1};
        float h_pw[2] = {1.0f, 1.0f};
        const void **d_wg_tbl = NULL, **d_wu_tbl = NULL, **d_wd_tbl = NULL;
        int *d_offs = NULL, *d_tok = NULL;
        float *d_pw = NULL, *d_act2 = NULL, *d_out2 = NULL;
        cudaMalloc(&d_wg_tbl, sizeof(void *)); cudaMalloc(&d_wu_tbl, sizeof(void *)); cudaMalloc(&d_wd_tbl, sizeof(void *));
        cudaMemcpy(d_wg_tbl, &dWg, sizeof(void *), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wu_tbl, &dWu, sizeof(void *), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wd_tbl, &dWd, sizeof(void *), cudaMemcpyHostToDevice);
        cudaMalloc(&d_offs, sizeof(int) * 2); cudaMalloc(&d_tok, sizeof(int) * 2);
        cudaMemcpy(d_offs, h_offs, sizeof(h_offs), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, h_tok, sizeof(h_tok), cudaMemcpyHostToDevice);
        cudaMalloc(&d_pw, sizeof(float) * 2);
        cudaMemcpy(d_pw, h_pw, sizeof(h_pw), cudaMemcpyHostToDevice);
        cudaMalloc(&d_act2, sizeof(float) * n_tok * ffn);
        cudaMalloc(&d_out2, sizeof(float) * n_tok * out_dim);
        cudaMemset(d_act2, 0, sizeof(float) * n_tok * ffn);
        cudaMemset(d_out2, 0, sizeof(float) * n_tok * out_dim);
        tuff_prefill_gemm_moe_gu(type, 0, TUFF_MOE_ACT_SWIGLU, 0.0f, 0.0f, 1,
                                 d_wg_tbl, d_wu_tbl, NULL, d_offs, d_tok,
                                 dx2, d_act2, in_dim, ffn, st);
        tuff_prefill_gemm_moe_down(type, 1, d_wd_tbl, NULL, d_offs, d_tok, d_pw,
                                   d_act2, d_out2, ffn, out_dim, st);
        float *h_gu2 = (float *)malloc(sizeof(float) * n_tok * ffn);
        float *h_dn2 = (float *)malloc(sizeof(float) * n_tok * out_dim);
        cudaMemcpy(h_gu2, d_act2, sizeof(float) * n_tok * ffn, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dn2, d_out2, sizeof(float) * n_tok * out_dim, cudaMemcpyDeviceToHost);
        bad = 0;
        for (int i = 0; i < n_tok * ffn; ++i)
            if (fabsf(h_gu2[i] - ref_act[i]) > 4e-2f * fmaxf(1.0f, fabsf(ref_act[i]))) bad++;
        for (int i = 0; i < n_tok * out_dim; ++i)
            if (fabsf(h_dn2[i] - ref_out[i]) > 5e-2f * fmaxf(1.0f, fabsf(ref_out[i]))) bad++;
        printf("[qwen4-gpu-selftest] %s prefill MoE GEMM: %s (%d bad)\n", names[ti], bad ? "FAIL" : "PASS", bad);
        total_bad += bad;

        // cleanup
        cudaFree(dWg); cudaFree(dWu); cudaFree(dWd);
        cudaFree(dx2); cudaFree(dact); cudaFree(dterms);
        cudaFree(d_gs); cudaFree(d_go); cudaFree(d_gl); cudaFree(d_st); cudaFree(d_so); cudaFree(d_sw);
        cudaFree(dWp); cudaFree(dXp); cudaFree(dYp);
        cudaFree(d_wg_tbl); cudaFree(d_wu_tbl); cudaFree(d_wd_tbl);
        cudaFree(d_offs); cudaFree(d_tok); cudaFree(d_pw); cudaFree(d_act2); cudaFree(d_out2);
        free(hW); free(hWg); free(hWu); free(hWd); free(hx); free(htmp);
        free(hx2); free(ref_act); free(ref_out); free(tmpffn);
        free(h_act_got); free(h_terms_got);
        free(hWp); free(hXp); free(refY); free(hYp);
        free(h_gu2); free(h_dn2);
    }
    printf("[qwen4-gpu-selftest] %s (%d total bad)\n", total_bad ? "OVERALL FAIL" : "OVERALL PASS", total_bad);
    return total_bad ? 1 : 0;
}
