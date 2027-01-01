#include "kernels_sm86_dense.cuh"
#include "core/quant/block_layouts.cuh"
#include "core/ops/mma.cuh"
#include "core/runtime/env_flags.hpp"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <type_traits>

namespace leanlab {

namespace {

// ----------------------------------------------------------------------------
// Shared packed GGML block layouts (matching q4_ggml_row_bytes in pack_format.h)
// ----------------------------------------------------------------------------
using quant::QK_K;
using quant::BlkQ8_0;
using quant::BlkQ4_K;
using quant::BlkQ5_K;
using quant::BlkQ6_K;

// ----------------------------------------------------------------------------
// Device math helpers
// ----------------------------------------------------------------------------
__device__ __forceinline__ float d_fp16(uint16_t h) {
    return quant::fp16_to_float(h);
}

__device__ __forceinline__ float d_bf16(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ int d_load_i32_2b(const void *p) {
    return quant::load_i32_2b(p);
}

// Strata 0a8e0a148: each Q6_K code is in [0, 63]. Adding 96 per byte cannot
// carry between bytes, and flipping the high bit gives the signed byte
// code - 32 (bit-identical to __vsubss4(v, 0x20202020) for every code).
__device__ __forceinline__ int d_center_q6k_4(uint32_t v) {
    return static_cast<int>((v + 0x60606060u) ^ 0x80808080u);
}

// Bank-conflict-free permutation for Q8_1 int32 shared memory staging in Q6_K GEMV.
// Within each 64- or 128-int32 tile, XORs bank-group bits 3..4 with bits 5..6 so that
// blocks at stride 4 (0, 4, 8, 12) map to disjoint groups of 8 banks.
__device__ __forceinline__ int d_swz_q8_i32(int i) {
    return i ^ ((i >> 2) & 24);
}

__device__ __forceinline__ float d_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ void d_qk_sc_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)   | ((q[j] >> 6) << 4);
    }
}

// One warp quantizes one 32-element block.
__device__ __forceinline__ void d_quant_q8_1_lane(float v, DenseQ81Block *dst, int lane) {
    float amax = fabsf(v);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float d  = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127)  q = 127;
    if (q < -127) q = -127;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) dst->d = d;
}

// ----------------------------------------------------------------------------
// Activation Q8_1 quantization
// ----------------------------------------------------------------------------
__global__ void k_dense_quant_q8_1(
    const float * __restrict__ x,
    DenseQ81Block * __restrict__ out,
    int in_dim,
    int nb
) {
    const int t = blockIdx.y;
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= nb) return;
    const int lane = threadIdx.x;
    const float v = x[static_cast<size_t>(t) * in_dim + (b << 5) + lane];
    d_quant_q8_1_lane(v, out + static_cast<size_t>(t) * nb + b, lane);
}

__device__ __forceinline__ int d_nearest_int_q8k(float fval) {
    if (isnan(fval)) return 0;
    if (fval > 127.0f) return 127;
    if (fval < -127.0f) return -127;
    return static_cast<int>(lrintf(fval));
}

__device__ __forceinline__ void d_argamax_merge(
    float &a_val, float &a_amax, int &a_idx,
    float b_val, float b_amax, int b_idx
) {
    if (b_amax > a_amax || (b_amax == a_amax && b_idx < a_idx)) {
        a_amax = b_amax;
        a_val  = b_val;
        a_idx  = b_idx;
    }
}

__global__ void k_dense_quant_q8_K(
    const float * __restrict__ x,
    DenseQ8KBlock * __restrict__ out,
    int in_dim,
    int nb
) {
    const int b   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const float val = x[static_cast<size_t>(t) * in_dim + (b << 8) + tid];

    // Exact deterministic tie-break matching CPU loop: `if (ax > amax) { amax = ax; max_v = x[j]; }`
    float m_val  = val;
    float m_amax = fabsf(val);
    int   m_idx  = tid;
    // Note: NaN yields ax > 0 == false on CPU, so ignore NaN candidates during reduction.
    if (isnan(m_amax)) {
        m_val  = 0.0f;
        m_amax = 0.0f;
        m_idx  = QK_K;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float o_val  = __shfl_xor_sync(0xffffffffu, m_val,  mask);
        const float o_amax = __shfl_xor_sync(0xffffffffu, m_amax, mask);
        const int   o_idx  = __shfl_xor_sync(0xffffffffu, m_idx,  mask);
        d_argamax_merge(m_val, m_amax, m_idx, o_val, o_amax, o_idx);
    }

    __shared__ float s_val[8];
    __shared__ float s_amax[8];
    __shared__ int   s_idx[8];
    __shared__ float s_b_val;
    __shared__ float s_b_amax;

    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) {
        s_val[wid]  = m_val;
        s_amax[wid] = m_amax;
        s_idx[wid]  = m_idx;
    }
    __syncthreads();
    if (wid == 0) {
        float w_val  = (lane < 8) ? s_val[lane]  : 0.0f;
        float w_amax = (lane < 8) ? s_amax[lane] : 0.0f;
        int   w_idx  = (lane < 8) ? s_idx[lane]  : QK_K;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            const float o_val  = __shfl_xor_sync(0xffffffffu, w_val,  mask);
            const float o_amax = __shfl_xor_sync(0xffffffffu, w_amax, mask);
            const int   o_idx  = __shfl_xor_sync(0xffffffffu, w_idx,  mask);
            d_argamax_merge(w_val, w_amax, w_idx, o_val, o_amax, o_idx);
        }
        if (lane == 0) {
            s_b_val  = w_val;
            s_b_amax = w_amax;
        }
    }
    __syncthreads();

    DenseQ8KBlock *dst = out + static_cast<size_t>(t) * nb + b;
    const float amax = s_b_amax;
    if (amax == 0.0f) {
        dst->qs[tid] = 0;
        if (tid < 16) dst->bsums[tid] = 0;
        if (tid == 0) dst->d = 0.0f;
        return;
    }

    const float iscale = -127.0f / s_b_val;
    int v = d_nearest_int_q8k(iscale * val);
    v = (v < 127) ? v : 127;
    dst->qs[tid] = static_cast<int8_t>(v);

    int bsum = v;
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        bsum += __shfl_xor_sync(0xffffffffu, bsum, mask);
    }
    if ((tid & 15) == 0) {
        dst->bsums[tid >> 4] = static_cast<int16_t>(bsum);
    }
    if (tid == 0) {
        dst->d = 1.0f / iscale;
    }
}

// ----------------------------------------------------------------------------
// Batched GEMV kernels (weight reuse across T = 1..4; 5..8 and 12 for Q8_0/Q6_K smem and BF16)
// ----------------------------------------------------------------------------
// Shared by the Q8_0 GEMV and the fused shared expert so both keep the same FP op order.
template <int N_TOK>
__device__ __forceinline__ void d_stage_q8_1(const DenseQ81Block *X, int nb, int *s_xqs, float *s_xd) {
    const int total_i32 = N_TOK * nb * 8;
    for (int i = threadIdx.x; i < total_i32; i += blockDim.x) {
        const int blk = i >> 3;
        const int seg = i & 7;
        s_xqs[i] = reinterpret_cast<const int *>(X[blk].qs)[seg];
    }
    for (int i = threadIdx.x; i < N_TOK * nb; i += blockDim.x) {
        s_xd[i] = X[i].d;
    }
}

// One Q8_0 row against N_TOK staged Q8_1 vectors, one warp; every lane gets the sums.
template <int N_TOK>
__device__ __forceinline__ void d_q8_0_row_dot(const uint8_t *row, const int *s_xqs, const float *s_xd,
                                               int nb, int lane, float *sum) {
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    const int n_halves = nb << 1;
    for (int i = lane; i < n_halves; i += 32) {
        const int b_idx = i >> 1;
        const int h     = i & 1;
        const uint8_t *bp = row + static_cast<size_t>(b_idx) * sizeof(BlkQ8_0);
        const float dw = d_fp16(*reinterpret_cast<const uint16_t *>(bp));
        const uint16_t *p = reinterpret_cast<const uint16_t *>(bp + 2 + (h << 4));
        const int w0 = static_cast<int>(p[0]) | (static_cast<int>(p[1]) << 16);
        const int w1 = static_cast<int>(p[2]) | (static_cast<int>(p[3]) << 16);
        const int w2 = static_cast<int>(p[4]) | (static_cast<int>(p[5]) << 16);
        const int w3 = static_cast<int>(p[6]) | (static_cast<int>(p[7]) << 16);
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const int xoff = (t * nb + b_idx) * 8 + (h << 2);
            int acc = __dp4a(w0, s_xqs[xoff + 0], 0);
            acc = __dp4a(w1, s_xqs[xoff + 1], acc);
            acc = __dp4a(w2, s_xqs[xoff + 2], acc);
            acc = __dp4a(w3, s_xqs[xoff + 3], acc);
            sum[t] += dw * s_xd[t * nb + b_idx] * static_cast<float>(acc);
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
    }
}

// Fast sm_86 Q8_0 x Q8_1 GEMV: stages X in shared memory, 1 lane reads 16B (half-block)
// coalesced across warp -> 325.5 GB/s (84.8% of 384 GB/s) on RTX 3070 with zero repack!
// GATED: Y[t] = sigmoid(gate[t]) * dot (fused shared-expert down projection).
template <int N_TOK, int ROWS_PER_BLK, bool GATED = false>
__global__ void k_gemv_q8_0_q8_1_smem_t(
    const uint8_t * __restrict__ W,
    const DenseQ81Block * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    const float * __restrict__ gate = nullptr
) {
    const int nb = in_dim >> 5;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int r    = blockIdx.x * ROWS_PER_BLK + wid;

    extern __shared__ uint8_t smem[];
    int   *s_xqs = reinterpret_cast<int *>(smem); // [N_TOK * nb * 8] int32 (32 B/block)
    float *s_xd  = reinterpret_cast<float *>(smem + static_cast<size_t>(N_TOK) * nb * 32);
    d_stage_q8_1<N_TOK>(X, nb, s_xqs, s_xd);
    __syncthreads();
    if (r >= n_rows) return;

    const uint8_t *row = W + static_cast<size_t>(r) * static_cast<size_t>(nb) * sizeof(BlkQ8_0);
    float sum[N_TOK];
    d_q8_0_row_dot<N_TOK>(row, s_xqs, s_xd, nb, lane, sum);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            if constexpr (GATED) sum[t] = d_sigmoid(gate[t]) * sum[t];
            Y[static_cast<size_t>(t) * n_rows + r] = sum[t];
        }
    }
}

// k_gemv_q8_0_q8_1_smem_t<1> (bit-identical) over up to 4 matrices with the same input, ROWS rows per block.
// X is staged as raw 16-byte words: its 36-byte blocks keep their layout.
struct Q80Set {
    const uint8_t *W[4];
    float *Y[4];
    int rows[4];
};

template <int ROWS>
__global__ void __launch_bounds__(ROWS * 32) k_gemv_q8_0_multi(Q80Set set, const uint4 * __restrict__ X, int in_dim) {
    const uint8_t * __restrict__ W = nullptr;
    float * __restrict__ Y = nullptr;
    int n_rows = 0, blk = blockIdx.x; // block blk of the matrix it falls in
    #pragma unroll
    for (int m = 0; m < 4; ++m) { // constant indices: a variable one would move the set to the stack
        const int blocks = (set.rows[m] + ROWS - 1) / ROWS;
        if (!W && blk < blocks) { W = set.W[m]; Y = set.Y[m]; n_rows = set.rows[m]; }
        else if (!W) blk -= blocks;
    }
    const int nb = in_dim >> 5, lane = threadIdx.x & 31, r = blk * ROWS + (threadIdx.x >> 5);

    extern __shared__ uint8_t smem[];
    #pragma unroll 4
    for (int i = threadIdx.x; i < nb * 9 / 4; i += ROWS * 32) reinterpret_cast<uint4 *>(smem)[i] = X[i];
    __syncthreads();
    if (r >= n_rows) return;

    const int *s_x = reinterpret_cast<const int *>(smem);
    const uint8_t * __restrict__ row = W + static_cast<size_t>(r) * nb * sizeof(BlkQ8_0);
    float sum = 0.0f;
    #pragma unroll 3 // +2% decode: loads of the next half blocks are issued early
    for (int i = lane; i < nb * 2; i += 32) {
        const uint8_t *bp = row + static_cast<size_t>(i >> 1) * sizeof(BlkQ8_0);
        const uint16_t *p = reinterpret_cast<const uint16_t *>(bp + 2 + ((i & 1) << 4));
        const float dw = d_fp16(*reinterpret_cast<const uint16_t *>(bp));
        const int *xb = s_x + (i >> 1) * 9, *xq = xb + 1 + ((i & 1) << 2);
        int acc = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc = __dp4a(static_cast<int>(p[2 * j]) | (static_cast<int>(p[2 * j + 1]) << 16), xq[j], acc);
        sum += dw * __int_as_float(xb[0]) * static_cast<float>(acc);
    }
    sum = d_warp_sum(sum);
    if (lane == 0) Y[r] = sum;
}

template <int N_TOK>
__global__ void k_gemv_q8_0_q8_1_t(
    const uint8_t * __restrict__ W,
    const DenseQ81Block * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    const int nb = in_dim >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlkQ8_0);
    const uint8_t *row = W + static_cast<size_t>(warp_id) * row_bytes;
    const int sub = lane >> 3;
    const int seg = lane & 7;

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = sub; b_idx < nb; b_idx += 4) {
        const BlkQ8_0 *b = reinterpret_cast<const BlkQ8_0 *>(row + static_cast<size_t>(b_idx) * sizeof(BlkQ8_0));
        const float dw = d_fp16(b->d);
        const int w4 = d_load_i32_2b(b->qs + (seg << 2));
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const DenseQ81Block *xb = X + static_cast<size_t>(t) * nb + b_idx;
            const int x4 = reinterpret_cast<const int *>(xb->qs)[seg];
            sum[t] += dw * xb->d * static_cast<float>(__dp4a(w4, x4, 0));
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_q8_0_f32_t(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    const int nb = in_dim >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlkQ8_0);
    const uint8_t *row = W + static_cast<size_t>(warp_id) * row_bytes;
    const int sub = lane >> 3;
    const int seg = lane & 7;

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = sub; b_idx < nb; b_idx += 4) {
        const BlkQ8_0 *b = reinterpret_cast<const BlkQ8_0 *>(row + static_cast<size_t>(b_idx) * sizeof(BlkQ8_0));
        const float d = d_fp16(b->d);
        const int w4 = d_load_i32_2b(b->qs + (seg << 2));
        const float w0 = d * static_cast<float>(static_cast<int8_t>(w4 & 0xff));
        const float w1 = d * static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xff));
        const float w2 = d * static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xff));
        const float w3 = d * static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xff));
        const int xoff = (b_idx << 3) + seg;
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const float4 xf = reinterpret_cast<const float4 *>(X + static_cast<size_t>(t) * in_dim)[xoff];
            sum[t] += w0 * xf.x + w1 * xf.y + w2 * xf.z + w3 * xf.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

// Fast sm_86 Q6_K x Q8_1 GEMV: stages X in shared memory with zero-bank-conflict
// swizzle (int32 loads, never unaligned int4), reads BlkQ6_K via 4B-aligned streaming
// uint32 loads + __shfl_sync + __funnelshift_r (handles both 0 mod 4 and 2 mod 4
// block offsets branchlessly with 100% bounds safety).
// minBlocks caps registers. Wide: smem at in_dim 2048 limits blocks/SM anyway.
constexpr int q6_min_blocks(int n_tok, int rows) {
    if (n_tok > 4) return n_tok > 8 ? 3 : 5;
    return rows == 4 ? (n_tok == 1 ? 12 : 10) : (n_tok == 1 ? 6 : 5);
}

template <int N_TOK, int ROWS_PER_BLK>
__global__ void __launch_bounds__(ROWS_PER_BLK * 32, q6_min_blocks(N_TOK, ROWS_PER_BLK))
k_gemv_q6_K_q8_1_smem_t(
    const uint8_t * __restrict__ W,
    const DenseQ81Block * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int nb    = in_dim / QK_K;
    const int nb_q8 = in_dim >> 5;
    const int lane  = threadIdx.x & 31;
    const int wid   = threadIdx.x >> 5;
    const int r     = blockIdx.x * ROWS_PER_BLK + wid;

    extern __shared__ uint8_t smem[];
    int   *s_xqs = reinterpret_cast<int *>(smem); // [N_TOK * nb_q8 * 8] int32 (32 B/block)
    float *s_xd  = reinterpret_cast<float *>(smem + static_cast<size_t>(N_TOK) * nb_q8 * 32);

    const int total_i32 = N_TOK * nb_q8 * 8;
    for (int i = threadIdx.x; i < total_i32; i += blockDim.x) {
        const int blk = i >> 3;
        const int seg_i = i & 7;
        s_xqs[d_swz_q8_i32(i)] = reinterpret_cast<const int *>(X[blk].qs)[seg_i];
    }
    for (int i = threadIdx.x; i < N_TOK * nb_q8; i += blockDim.x) {
        s_xd[i] = X[i].d;
    }
    __syncthreads();
    if (r >= n_rows) return;

    const uint8_t *row = W + static_cast<size_t>(r) * static_cast<size_t>(nb) * sizeof(BlkQ6_K);

    const int sub     = lane >> 4;          // 0 or 1 (2 blocks/warp/iter)
    const int l       = lane & 15;          // 0..15 within half-warp
    const int base    = lane & 16;          // 0 or 16
    const int n_bit   = (l >> 3) & 1;       // 0 (n=0) or 1 (n=128)
    const int seg     = l & 7;              // 0..7
    const int is      = seg >> 2;           // 0 or 1
    const int shift_is = is << 3;           // 0 or 8
    const int xb_off  = n_bit << 2;         // 0 or 4
    const int ql0_idx = (n_bit << 4) + seg; // 0..7 or 16..23
    const int ql1_idx = ql0_idx + 8;        // 8..15 or 24..31
    const int qh0_idx = 32 + (n_bit << 3) + seg; // 32..39 or 40..47
    const int sc_idx  = 48 + (l & 3);       // 48..51

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    // Main loop: both half-warps (sub = 0, 1) are always active for convergent shuffles.
    const int nb_even = nb & ~1;
    for (int b = 0; b < nb_even; b += 2) {
        const int b_idx = b + sub;
        const uint8_t *bp = row + static_cast<size_t>(b_idx) * sizeof(BlkQ6_K);
        const uintptr_t bp_addr = reinterpret_cast<uintptr_t>(bp);
        const uint32_t hi = (bp_addr & 2u) ? 16u : 0u;
        const uint32_t *a_bp = reinterpret_cast<const uint32_t *>(bp_addr & ~static_cast<uintptr_t>(3));

        const uint32_t w_ql0 = __ldcs(a_bp + ql0_idx);
        const uint32_t w_ql1 = __ldcs(a_bp + ql1_idx);
        const uint32_t w_qh0 = __ldcs(a_bp + qh0_idx);
        const uint32_t w_sc  = __ldcs(a_bp + sc_idx);
        const uint16_t sc_14_15 = __ldcs(reinterpret_cast<const uint16_t *>(bp + 206));
        const uint16_t d_u16    = __ldcs(reinterpret_cast<const uint16_t *>(bp + 208));

        const uint32_t ql0_s1 = __shfl_sync(0xffffffffu, w_ql0, base + ((l + 1) & 15));
        const uint32_t ql1_s0 = __shfl_sync(0xffffffffu, w_ql1, base + (l & 8));
        const uint32_t ql0_hi = (seg < 7) ? ql0_s1 : ql1_s0;

        const uint32_t ql1_s1 = __shfl_sync(0xffffffffu, w_ql1, base + ((l + 1) & 15));
        const uint32_t ql0_n1 = __shfl_sync(0xffffffffu, w_ql0, base + 8);
        const uint32_t qh0_n0 = __shfl_sync(0xffffffffu, w_qh0, base + 0);
        const uint32_t ql1_hi = (seg < 7) ? ql1_s1 : (n_bit ? qh0_n0 : ql0_n1);

        const uint32_t qh0_s1 = __shfl_sync(0xffffffffu, w_qh0, base + ((l + 1) & 15));
        const uint32_t sc_0   = __shfl_sync(0xffffffffu, w_sc,  base + 0);
        const uint32_t qh0_hi = (l == 15) ? sc_0 : qh0_s1;

        const uint32_t sc_s1  = __shfl_sync(0xffffffffu, w_sc,  base + ((l + 1) & 3));
        const uint32_t sc_hi  = ((l & 3) == 3) ? static_cast<uint32_t>(sc_14_15) : sc_s1;

        const int ql_0 = static_cast<int>(__funnelshift_r(w_ql0, ql0_hi, hi));
        const int ql_1 = static_cast<int>(__funnelshift_r(w_ql1, ql1_hi, hi));
        const int qh_0 = static_cast<int>(__funnelshift_r(w_qh0, qh0_hi, hi));
        const uint32_t sc_al = __funnelshift_r(w_sc, sc_hi, hi);

        const uint32_t sc_w0 = __shfl_sync(0xffffffffu, sc_al, base + (n_bit << 1) + 0);
        const uint32_t sc_w1 = __shfl_sync(0xffffffffu, sc_al, base + (n_bit << 1) + 1);

        const int q1_4 = d_center_q6k_4(( ql_0       & 0x0F0F0F0F) | ((qh_0 << 4) & 0x30303030));
        const int q2_4 = d_center_q6k_4(( ql_1       & 0x0F0F0F0F) | ((qh_0 << 2) & 0x30303030));
        const int q3_4 = d_center_q6k_4(((ql_0 >> 4) & 0x0F0F0F0F) | ( qh_0       & 0x30303030));
        const int q4_4 = d_center_q6k_4(((ql_1 >> 4) & 0x0F0F0F0F) | ((qh_0 >> 2) & 0x30303030));

        const float d = d_fp16(d_u16);
        const float ds0 = d * static_cast<float>(static_cast<int8_t>((sc_w0 >> shift_is) & 0xffu));
        const float ds2 = d * static_cast<float>(static_cast<int8_t>((sc_w0 >> (shift_is + 16)) & 0xffu));
        const float ds4 = d * static_cast<float>(static_cast<int8_t>((sc_w1 >> shift_is) & 0xffu));
        const float ds6 = d * static_cast<float>(static_cast<int8_t>((sc_w1 >> (shift_is + 16)) & 0xffu));

        const int xb_base = (b_idx << 3) + xb_off;
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const int db = t * nb_q8 + xb_base;
            const int xoff = (db << 3) + seg;
            const int x4_0 = s_xqs[d_swz_q8_i32(xoff + 0)];
            const int x4_1 = s_xqs[d_swz_q8_i32(xoff + 8)];
            const int x4_2 = s_xqs[d_swz_q8_i32(xoff + 16)];
            const int x4_3 = s_xqs[d_swz_q8_i32(xoff + 24)];
            sum[t] += ds0 * s_xd[db + 0] * static_cast<float>(__dp4a(q1_4, x4_0, 0))
                    + ds2 * s_xd[db + 1] * static_cast<float>(__dp4a(q2_4, x4_1, 0))
                    + ds4 * s_xd[db + 2] * static_cast<float>(__dp4a(q3_4, x4_2, 0))
                    + ds6 * s_xd[db + 3] * static_cast<float>(__dp4a(q4_4, x4_3, 0));
        }
    }

    // Tail block if nb is odd (safe fallback with no cross-lane shuffles).
    if ((nb & 1) && sub == 0) {
        const int b_idx = nb - 1;
        const int n = n_bit ? 128 : 0;
        const BlkQ6_K *blk = reinterpret_cast<const BlkQ6_K *>(row + static_cast<size_t>(b_idx) * sizeof(BlkQ6_K));
        const float d = d_fp16(__ldcs(&blk->d));
        const uint8_t *ql = blk->ql + (n >> 1);
        const uint8_t *qh = blk->qh + (n >> 2);
        const int8_t  *sc = blk->scales + (n >> 4);

        const int ql_0 = d_load_i32_2b(ql + (seg << 2));
        const int ql_1 = d_load_i32_2b(ql + 32 + (seg << 2));
        const int qh_0 = d_load_i32_2b(qh + (seg << 2));

        const int q1_4 = d_center_q6k_4(( ql_0       & 0x0F0F0F0F) | ((qh_0 << 4) & 0x30303030));
        const int q2_4 = d_center_q6k_4(( ql_1       & 0x0F0F0F0F) | ((qh_0 << 2) & 0x30303030));
        const int q3_4 = d_center_q6k_4(((ql_0 >> 4) & 0x0F0F0F0F) | ( qh_0       & 0x30303030));
        const int q4_4 = d_center_q6k_4(((ql_1 >> 4) & 0x0F0F0F0F) | ((qh_0 >> 2) & 0x30303030));

        const float ds0 = d * static_cast<float>(__ldcs(&sc[is + 0]));
        const float ds2 = d * static_cast<float>(__ldcs(&sc[is + 2]));
        const float ds4 = d * static_cast<float>(__ldcs(&sc[is + 4]));
        const float ds6 = d * static_cast<float>(__ldcs(&sc[is + 6]));

        const int xb_base = (b_idx << 3) + xb_off;
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const int db = t * nb_q8 + xb_base;
            const int xoff = (db << 3) + seg;
            const int x4_0 = s_xqs[d_swz_q8_i32(xoff + 0)];
            const int x4_1 = s_xqs[d_swz_q8_i32(xoff + 8)];
            const int x4_2 = s_xqs[d_swz_q8_i32(xoff + 16)];
            const int x4_3 = s_xqs[d_swz_q8_i32(xoff + 24)];
            sum[t] += ds0 * s_xd[db + 0] * static_cast<float>(__dp4a(q1_4, x4_0, 0))
                    + ds2 * s_xd[db + 1] * static_cast<float>(__dp4a(q2_4, x4_1, 0))
                    + ds4 * s_xd[db + 2] * static_cast<float>(__dp4a(q3_4, x4_2, 0))
                    + ds6 * s_xd[db + 3] * static_cast<float>(__dp4a(q4_4, x4_3, 0));
        }
    }

    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = sum[t];
    }
}

// TUFF_ITER4_Q6K: same math and accumulation order as k_gemv_q6_K_q8_1_smem_t (bit-identical),
// but X is staged transposed so each lane gets its four x words (and four d's) from one 16B
// smem load each. Requires even nb and N_TOK 2..8; dense_gemv keeps everything else on the old kernel.
// Geometry is the fastest spill-free (STACK/LOCAL 0) choice measured per N_TOK on sm_86.
constexpr int q6_i4_rows(int n_tok) { return (n_tok == 2 || n_tok == 6 || n_tok == 7) ? 8 : 16; }
constexpr int q6_i4_min_blocks(int n_tok) {
    return q6_i4_rows(n_tok) == 8 ? (n_tok == 7 ? 3 : 5) : (n_tok <= 4 ? 3 : 2);
}

template <int N_TOK>
__global__ void __launch_bounds__(q6_i4_rows(N_TOK) * 32, q6_i4_min_blocks(N_TOK))
k_gemv_q6_K_q8_1_i4_t(
    const uint8_t * __restrict__ W,
    const DenseQ81Block * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int nb    = in_dim / QK_K;
    const int nb_q8 = in_dim >> 5;
    const int lane  = threadIdx.x & 31;
    const int r     = blockIdx.x * q6_i4_rows(N_TOK) + (threadIdx.x >> 5);

    // s_x4[(t * nb_q8 + xb) * 2 + seg] = word seg of x-blocks xb..xb+3 (xb % 4 == 0).
    extern __shared__ __align__(16) uint8_t smem[];
    int   *s_xqs = reinterpret_cast<int *>(smem);
    float *s_xd  = reinterpret_cast<float *>(smem + static_cast<size_t>(N_TOK) * nb_q8 * 32);
    const int4   *s_x4  = reinterpret_cast<const int4 *>(s_xqs);
    const float4 *s_xd4 = reinterpret_cast<const float4 *>(s_xd);

    const int total_i32 = N_TOK * nb_q8 * 8;
    for (int i = threadIdx.x; i < total_i32; i += blockDim.x) {
        const int blk = i >> 3;
        const int seg_i = i & 7;
        s_xqs[((blk & ~3) << 3) + (seg_i << 2) + (blk & 3)] = reinterpret_cast<const int *>(X[blk].qs)[seg_i];
    }
    for (int i = threadIdx.x; i < N_TOK * nb_q8; i += blockDim.x) {
        s_xd[i] = X[i].d;
    }
    __syncthreads();
    if (r >= n_rows) return;

    const uint8_t *row = W + static_cast<size_t>(r) * static_cast<size_t>(nb) * sizeof(BlkQ6_K);

    const int sub     = lane >> 4;
    const int l       = lane & 15;
    const int base    = lane & 16;
    const int n_bit   = (l >> 3) & 1;
    const int seg     = l & 7;
    const int shift_is = (seg >> 2) << 3;
    const int xb_off  = n_bit << 2;
    const int ql0_idx = (n_bit << 4) + seg;
    const int ql1_idx = ql0_idx + 8;
    const int qh0_idx = 32 + (n_bit << 3) + seg;
    const int sc_idx  = 48 + (l & 3);

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    // Weight decode as in k_gemv_q6_K_q8_1_smem_t.
    for (int b = 0; b < nb; b += 2) {
        const int b_idx = b + sub;
        const uint8_t *bp = row + static_cast<size_t>(b_idx) * sizeof(BlkQ6_K);
        const uintptr_t bp_addr = reinterpret_cast<uintptr_t>(bp);
        const uint32_t hi = (bp_addr & 2u) ? 16u : 0u;
        const uint32_t *a_bp = reinterpret_cast<const uint32_t *>(bp_addr & ~static_cast<uintptr_t>(3));

        const uint32_t w_ql0 = __ldcs(a_bp + ql0_idx);
        const uint32_t w_ql1 = __ldcs(a_bp + ql1_idx);
        const uint32_t w_qh0 = __ldcs(a_bp + qh0_idx);
        const uint32_t w_sc  = __ldcs(a_bp + sc_idx);
        const uint16_t sc_14_15 = __ldcs(reinterpret_cast<const uint16_t *>(bp + 206));
        const uint16_t d_u16    = __ldcs(reinterpret_cast<const uint16_t *>(bp + 208));

        const uint32_t ql0_s1 = __shfl_sync(0xffffffffu, w_ql0, base + ((l + 1) & 15));
        const uint32_t ql1_s0 = __shfl_sync(0xffffffffu, w_ql1, base + (l & 8));
        const uint32_t ql0_hi = (seg < 7) ? ql0_s1 : ql1_s0;

        const uint32_t ql1_s1 = __shfl_sync(0xffffffffu, w_ql1, base + ((l + 1) & 15));
        const uint32_t ql0_n1 = __shfl_sync(0xffffffffu, w_ql0, base + 8);
        const uint32_t qh0_n0 = __shfl_sync(0xffffffffu, w_qh0, base + 0);
        const uint32_t ql1_hi = (seg < 7) ? ql1_s1 : (n_bit ? qh0_n0 : ql0_n1);

        const uint32_t qh0_s1 = __shfl_sync(0xffffffffu, w_qh0, base + ((l + 1) & 15));
        const uint32_t sc_0   = __shfl_sync(0xffffffffu, w_sc,  base + 0);
        const uint32_t qh0_hi = (l == 15) ? sc_0 : qh0_s1;

        const uint32_t sc_s1  = __shfl_sync(0xffffffffu, w_sc,  base + ((l + 1) & 3));
        const uint32_t sc_hi  = ((l & 3) == 3) ? static_cast<uint32_t>(sc_14_15) : sc_s1;

        const int ql_0 = static_cast<int>(__funnelshift_r(w_ql0, ql0_hi, hi));
        const int ql_1 = static_cast<int>(__funnelshift_r(w_ql1, ql1_hi, hi));
        const int qh_0 = static_cast<int>(__funnelshift_r(w_qh0, qh0_hi, hi));
        const uint32_t sc_al = __funnelshift_r(w_sc, sc_hi, hi);

        const uint32_t sc_w0 = __shfl_sync(0xffffffffu, sc_al, base + (n_bit << 1) + 0);
        const uint32_t sc_w1 = __shfl_sync(0xffffffffu, sc_al, base + (n_bit << 1) + 1);

        const int q1_4 = d_center_q6k_4(( ql_0       & 0x0F0F0F0F) | ((qh_0 << 4) & 0x30303030));
        const int q2_4 = d_center_q6k_4(( ql_1       & 0x0F0F0F0F) | ((qh_0 << 2) & 0x30303030));
        const int q3_4 = d_center_q6k_4(((ql_0 >> 4) & 0x0F0F0F0F) | ( qh_0       & 0x30303030));
        const int q4_4 = d_center_q6k_4(((ql_1 >> 4) & 0x0F0F0F0F) | ((qh_0 >> 2) & 0x30303030));

        const float d = d_fp16(d_u16);
        const float ds0 = d * static_cast<float>(static_cast<int8_t>((sc_w0 >> shift_is) & 0xffu));
        const float ds2 = d * static_cast<float>(static_cast<int8_t>((sc_w0 >> (shift_is + 16)) & 0xffu));
        const float ds4 = d * static_cast<float>(static_cast<int8_t>((sc_w1 >> shift_is) & 0xffu));
        const float ds6 = d * static_cast<float>(static_cast<int8_t>((sc_w1 >> (shift_is + 16)) & 0xffu));

        const int xb_base = (b_idx << 3) + xb_off;
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const int db = t * nb_q8 + xb_base;
            const int4 x4 = s_x4[(db << 1) + seg];
            const float4 xd = s_xd4[db >> 2];
            sum[t] += ds0 * xd.x * static_cast<float>(__dp4a(q1_4, x4.x, 0))
                    + ds2 * xd.y * static_cast<float>(__dp4a(q2_4, x4.y, 0))
                    + ds4 * xd.z * static_cast<float>(__dp4a(q3_4, x4.z, 0))
                    + ds6 * xd.w * static_cast<float>(__dp4a(q4_4, x4.w, 0));
        }
    }

    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_q6_K_q8_1_t(
    const uint8_t * __restrict__ W,
    const DenseQ81Block * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    const int nb = in_dim / QK_K;
    const int nb_q8 = in_dim >> 5;
    const uint8_t *row = W + static_cast<size_t>(warp_id) * static_cast<size_t>(nb) * sizeof(BlkQ6_K);

    const int sub    = lane >> 4;
    const int n      = (lane & 8) ? 128 : 0;
    const int seg    = lane & 7;
    const int is     = seg >> 2;
    const int xb_off = (lane & 8) >> 1;

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = sub; b_idx < nb; b_idx += 2) {
        const BlkQ6_K *b = reinterpret_cast<const BlkQ6_K *>(row + static_cast<size_t>(b_idx) * sizeof(BlkQ6_K));
        const float d = d_fp16(b->d);
        const uint8_t *ql = b->ql + (n >> 1);
        const uint8_t *qh = b->qh + (n >> 2);
        const int8_t  *sc = b->scales + (n >> 4);

        const int ql_0 = d_load_i32_2b(ql + (seg << 2));
        const int ql_1 = d_load_i32_2b(ql + 32 + (seg << 2));
        const int qh_0 = d_load_i32_2b(qh + (seg << 2));

        const int q1_4 = d_center_q6k_4(( ql_0       & 0x0F0F0F0F) | ((qh_0 << 4) & 0x30303030));
        const int q2_4 = d_center_q6k_4(( ql_1       & 0x0F0F0F0F) | ((qh_0 << 2) & 0x30303030));
        const int q3_4 = d_center_q6k_4(((ql_0 >> 4) & 0x0F0F0F0F) | ( qh_0       & 0x30303030));
        const int q4_4 = d_center_q6k_4(((ql_1 >> 4) & 0x0F0F0F0F) | ((qh_0 >> 2) & 0x30303030));

        const float ds0 = d * static_cast<float>(sc[is + 0]);
        const float ds2 = d * static_cast<float>(sc[is + 2]);
        const float ds4 = d * static_cast<float>(sc[is + 4]);
        const float ds6 = d * static_cast<float>(sc[is + 6]);

        const int xb_base = (b_idx << 3) + xb_off;
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const DenseQ81Block *xb = X + static_cast<size_t>(t) * nb_q8 + xb_base;
            const int x4_0 = reinterpret_cast<const int *>(xb[0].qs)[seg];
            const int x4_1 = reinterpret_cast<const int *>(xb[1].qs)[seg];
            const int x4_2 = reinterpret_cast<const int *>(xb[2].qs)[seg];
            const int x4_3 = reinterpret_cast<const int *>(xb[3].qs)[seg];
            sum[t] += ds0 * xb[0].d * static_cast<float>(__dp4a(q1_4, x4_0, 0))
                    + ds2 * xb[1].d * static_cast<float>(__dp4a(q2_4, x4_1, 0))
                    + ds4 * xb[2].d * static_cast<float>(__dp4a(q3_4, x4_2, 0))
                    + ds6 * xb[3].d * static_cast<float>(__dp4a(q4_4, x4_3, 0));
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_q6_K_f32_t(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    const int nb = in_dim / QK_K;
    const uint8_t *row = W + static_cast<size_t>(warp_id) * static_cast<size_t>(nb) * sizeof(BlkQ6_K);

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const BlkQ6_K *b = reinterpret_cast<const BlkQ6_K *>(row + static_cast<size_t>(b_idx) * sizeof(BlkQ6_K));
        const float d = d_fp16(b->d);
        for (int n = 0; n < QK_K; n += 128) {
            const uint8_t *ql = b->ql + (n >> 1);
            const uint8_t *qh = b->qh + (n >> 2);
            const int8_t  *sc = b->scales + (n >> 4);
            const int l  = lane;
            const int is = l >> 4;
            const float w1 = d * static_cast<float>(sc[is + 0]) * static_cast<float>(static_cast<int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
            const float w2 = d * static_cast<float>(sc[is + 2]) * static_cast<float>(static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
            const float w3 = d * static_cast<float>(sc[is + 4]) * static_cast<float>(static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            const float w4 = d * static_cast<float>(sc[is + 6]) * static_cast<float>(static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            const int xbase = b_idx * QK_K + n + l;
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const float *xp = X + static_cast<size_t>(t) * in_dim + xbase;
                sum[t] += w1 * xp[0] + w2 * xp[32] + w3 * xp[64] + w4 * xp[96];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

// Fast sm_86 Q4_K x F32 GEMV: stages X in shared memory (used heavily by blk.40 MTP).
template <int N_TOK, int ROWS_PER_BLK>
__global__ void k_gemv_q4_K_f32_smem_t(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int nb   = in_dim / QK_K;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int r    = blockIdx.x * ROWS_PER_BLK + wid;

    extern __shared__ float s_x[];
    const int total_f4 = (N_TOK * in_dim) >> 2;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float4 *sx4 = reinterpret_cast<float4 *>(s_x);
    for (int i = threadIdx.x; i < total_f4; i += blockDim.x) {
        sx4[i] = x4[i];
    }
    __syncthreads();
    if (r >= n_rows) return;

    const uint8_t *row = W + static_cast<size_t>(r) * static_cast<size_t>(nb) * sizeof(BlkQ4_K);

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const BlkQ4_K *b = reinterpret_cast<const BlkQ4_K *>(row + static_cast<size_t>(b_idx) * sizeof(BlkQ4_K));
        const float d   = d_fp16(__ldcs(&b->d));
        const float min = d_fp16(__ldcs(&b->dmin));
        uint8_t scb[12];
        #pragma unroll
        for (int k = 0; k < 12; ++k) scb[k] = __ldcs(&b->scales[k]);
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, mn1, sc2, mn2;
            d_qk_sc_min(is + 0, scb, &sc1, &mn1);
            d_qk_sc_min(is + 1, scb, &sc2, &mn2);
            const uint8_t qv = __ldcs(b->qs + (j >> 1) + lane);
            const float w1 = (d * sc1) * static_cast<float>(qv & 0xF) - (min * mn1);
            const float w2 = (d * sc2) * static_cast<float>(qv >> 4)  - (min * mn2);
            const int xo = b_idx * QK_K + j + lane;
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const float *xp = s_x + t * in_dim + xo;
                sum[t] += w1 * xp[0] + w2 * xp[32];
            }
            is += 2;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_q4_K_f32_t(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    const int nb = in_dim / QK_K;
    const uint8_t *row = W + static_cast<size_t>(warp_id) * static_cast<size_t>(nb) * sizeof(BlkQ4_K);

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const BlkQ4_K *b = reinterpret_cast<const BlkQ4_K *>(row + static_cast<size_t>(b_idx) * sizeof(BlkQ4_K));
        const float d   = d_fp16(b->d);
        const float min = d_fp16(b->dmin);
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, mn1, sc2, mn2;
            d_qk_sc_min(is + 0, b->scales, &sc1, &mn1);
            d_qk_sc_min(is + 1, b->scales, &sc2, &mn2);
            const uint8_t *q = b->qs + (j >> 1);
            const float w1 = (d * sc1) * static_cast<float>(q[lane] & 0xF) - (min * mn1);
            const float w2 = (d * sc2) * static_cast<float>(q[lane] >> 4)  - (min * mn2);
            const int xo = b_idx * QK_K + j + lane;
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const float *xp = X + static_cast<size_t>(t) * in_dim + xo;
                sum[t] += w1 * xp[0] + w2 * xp[32];
            }
            is += 2;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_q5_K_f32_t(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    const int nb = in_dim / QK_K;
    const uint8_t *row = W + static_cast<size_t>(warp_id) * static_cast<size_t>(nb) * sizeof(BlkQ5_K);

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b_idx = 0; b_idx < nb; ++b_idx) {
        const BlkQ5_K *b = reinterpret_cast<const BlkQ5_K *>(row + static_cast<size_t>(b_idx) * sizeof(BlkQ5_K));
        const float d   = d_fp16(b->d);
        const float min = d_fp16(b->dmin);
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        const uint8_t *ql = b->qs;
        const uint8_t *qh = b->qh;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, mn1, sc2, mn2;
            d_qk_sc_min(is + 0, b->scales, &sc1, &mn1);
            d_qk_sc_min(is + 1, b->scales, &sc2, &mn2);
            const float w1 = (d * sc1) * static_cast<float>((ql[lane] & 0xF) + ((qh[lane] & u1) ? 16 : 0)) - (min * mn1);
            const float w2 = (d * sc2) * static_cast<float>((ql[lane] >> 4)  + ((qh[lane] & u2) ? 16 : 0)) - (min * mn2);
            const int xo = b_idx * QK_K + j + lane;
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const float *xp = X + static_cast<size_t>(t) * in_dim + xo;
                sum[t] += w1 * xp[0] + w2 * xp[32];
            }
            is += 2;
            ql += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_bf16_t(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    const int n4 = in_dim >> 2;
    const uint2 *row2 = reinterpret_cast<const uint2 *>(W + static_cast<size_t>(warp_id) * in_dim);

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int i = lane; i < n4; i += 32) {
        const uint2 w2 = row2[i];
        const float w0 = d_bf16(static_cast<uint16_t>(w2.x & 0xffffu));
        const float w1 = d_bf16(static_cast<uint16_t>(w2.x >> 16));
        const float w2f = d_bf16(static_cast<uint16_t>(w2.y & 0xffffu));
        const float w3 = d_bf16(static_cast<uint16_t>(w2.y >> 16));
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const float4 xv = reinterpret_cast<const float4 *>(X + static_cast<size_t>(t) * in_dim)[i];
            sum[t] += w0 * xv.x + w1 * xv.y + w2f * xv.z + w3 * xv.w;
        }
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + lane; i < in_dim; i += 32) {
        const float wv = d_bf16(W[static_cast<size_t>(warp_id) * in_dim + i]);
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            sum[t] += wv * X[static_cast<size_t>(t) * in_dim + i];
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_f16_t(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    const int n4 = in_dim >> 2;
    const uint2 *row2 = reinterpret_cast<const uint2 *>(W + static_cast<size_t>(warp_id) * in_dim);

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int i = lane; i < n4; i += 32) {
        const uint2 w2 = row2[i];
        const float w0 = d_fp16(static_cast<uint16_t>(w2.x & 0xffffu));
        const float w1 = d_fp16(static_cast<uint16_t>(w2.x >> 16));
        const float w2f = d_fp16(static_cast<uint16_t>(w2.y & 0xffffu));
        const float w3 = d_fp16(static_cast<uint16_t>(w2.y >> 16));
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const float4 xv = reinterpret_cast<const float4 *>(X + static_cast<size_t>(t) * in_dim)[i];
            sum[t] += w0 * xv.x + w1 * xv.y + w2f * xv.z + w3 * xv.w;
        }
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + lane; i < in_dim; i += 32) {
        const float wv = d_fp16(W[static_cast<size_t>(warp_id) * in_dim + i]);
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            sum[t] += wv * X[static_cast<size_t>(t) * in_dim + i];
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

template <int N_TOK>
__device__ __forceinline__ void d_gemv_f32_row(const float *W, const float *X, float *Y,
                                               int in_dim, int n_rows, int warp_id, int lane) {
    const int n4 = in_dim >> 2;
    const float4 *row4 = reinterpret_cast<const float4 *>(W + static_cast<size_t>(warp_id) * in_dim);

    float sum[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int i = lane; i < n4; i += 32) {
        const float4 wv = row4[i];
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const float4 xv = reinterpret_cast<const float4 *>(X + static_cast<size_t>(t) * in_dim)[i];
            sum[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + lane; i < in_dim; i += 32) {
        const float wv = W[static_cast<size_t>(warp_id) * in_dim + i];
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            sum[t] += wv * X[static_cast<size_t>(t) * in_dim + i];
        }
    }
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

template <int N_TOK>
__global__ void k_gemv_f32_t(
    const float * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    d_gemv_f32_row<N_TOK>(W, X, Y, in_dim, n_rows, warp_id, lane);
}

__device__ __constant__ int8_t kD_dense_iq4Values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

template <int N_TOK>
__global__ void k_gemv_iq4_nl_f32_t(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= n_rows) return;
    const int nb = in_dim / 32;
    const uint8_t *row = W + static_cast<size_t>(warp_id) * static_cast<size_t>(nb) * 18;

    float sum[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) sum[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const uint8_t *p = row + static_cast<size_t>(b) * 18;
        uint16_t dh;
        memcpy(&dh, p, 2);
        const float d = d_fp16(dh);
        const uint8_t *qs = p + 2;
        const int xoff = b * 32;
#pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            const float *xp = X + static_cast<size_t>(t) * in_dim + xoff;
            float s = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t qb = qs[j];
                s += static_cast<float>(kD_dense_iq4Values[qb & 15]) * xp[j];
                s += static_cast<float>(kD_dense_iq4Values[qb >> 4]) * xp[j + 16];
            }
            sum[t] += d * s;
        }
    }
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        sum[t] = d_warp_sum(sum[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + warp_id] = sum[t];
    }
}

template <int N_TOK>
static void dispatch_dense_gemv_t(
    const DevTensor &W,
    const float *d_x,
    const DenseQ81Block *d_q8,
    float *d_y,
    cudaStream_t s
) {
    constexpr int warps_per_blk = 4;
    constexpr int threads = warps_per_blk * 32;
    const int grid = (W.out_dim + warps_per_blk - 1) / warps_per_blk;

    switch (W.qtype) {
        case QT_Q8_0:
            if (d_q8 && (W.in_dim & 31) == 0) {
                const size_t smem = static_cast<size_t>(N_TOK) * (W.in_dim >> 5) * 36ULL;
                if (smem <= 48ULL * 1024ULL) {
                    k_gemv_q8_0_q8_1_smem_t<N_TOK, warps_per_blk><<<grid, threads, smem, s>>>(
                        reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y, W.in_dim, W.out_dim);
                } else {
                    k_gemv_q8_0_q8_1_t<N_TOK><<<grid, threads, 0, s>>>(
                        reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y, W.in_dim, W.out_dim);
                }
            } else {
                k_gemv_q8_0_f32_t<N_TOK><<<grid, threads, 0, s>>>(
                    reinterpret_cast<const uint8_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            }
            break;
        case QT_Q6_K:
            if (d_q8 && (W.in_dim % QK_K) == 0) {
                const size_t smem = static_cast<size_t>(N_TOK) * (W.in_dim >> 5) * 36ULL;
                if (smem <= 48ULL * 1024ULL) {
                    if (W.out_dim >= 4096) {
                        constexpr int w8 = 8;
                        const int g8 = (W.out_dim + w8 - 1) / w8;
                        k_gemv_q6_K_q8_1_smem_t<N_TOK, w8><<<g8, w8 * 32, smem, s>>>(
                            reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y, W.in_dim, W.out_dim);
                    } else {
                        k_gemv_q6_K_q8_1_smem_t<N_TOK, warps_per_blk><<<grid, threads, smem, s>>>(
                            reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y, W.in_dim, W.out_dim);
                    }
                } else {
                    k_gemv_q6_K_q8_1_t<N_TOK><<<grid, threads, 0, s>>>(
                        reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y, W.in_dim, W.out_dim);
                }
            } else {
                k_gemv_q6_K_f32_t<N_TOK><<<grid, threads, 0, s>>>(
                    reinterpret_cast<const uint8_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            }
            break;
        case QT_Q4_K:
            if ((W.in_dim % QK_K) == 0) {
                const size_t smem = static_cast<size_t>(N_TOK) * W.in_dim * sizeof(float);
                if (smem <= 48ULL * 1024ULL) {
                    if (W.out_dim >= 4096) {
                        constexpr int w8 = 8;
                        const int g8 = (W.out_dim + w8 - 1) / w8;
                        k_gemv_q4_K_f32_smem_t<N_TOK, w8><<<g8, w8 * 32, smem, s>>>(
                            reinterpret_cast<const uint8_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
                    } else {
                        k_gemv_q4_K_f32_smem_t<N_TOK, warps_per_blk><<<grid, threads, smem, s>>>(
                            reinterpret_cast<const uint8_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
                    }
                } else {
                    k_gemv_q4_K_f32_t<N_TOK><<<grid, threads, 0, s>>>(
                        reinterpret_cast<const uint8_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
                }
            } else {
                k_gemv_q4_K_f32_t<N_TOK><<<grid, threads, 0, s>>>(
                    reinterpret_cast<const uint8_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            }
            break;
        case QT_Q5_K:
            k_gemv_q5_K_f32_t<N_TOK><<<grid, threads, 0, s>>>(
                reinterpret_cast<const uint8_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            break;
        case QT_IQ4_NL:
            if ((W.in_dim & 31) == 0) {
                k_gemv_iq4_nl_f32_t<N_TOK><<<grid, threads, 0, s>>>(
                    reinterpret_cast<const uint8_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            } else {
                std::fprintf(stderr, "[kernels_sm86_dense] IQ4_NL in_dim=%d not multiple of 32\n", W.in_dim);
            }
            break;
        case QT_BF16:
            k_gemv_bf16_t<N_TOK><<<grid, threads, 0, s>>>(
                reinterpret_cast<const uint16_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            break;
        case QT_F16:
            k_gemv_f16_t<N_TOK><<<grid, threads, 0, s>>>(
                reinterpret_cast<const uint16_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            break;
        case QT_F32:
            k_gemv_f32_t<N_TOK><<<grid, threads, 0, s>>>(
                reinterpret_cast<const float *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            break;
        default:
            std::fprintf(stderr, "[kernels_sm86_dense] unsupported qtype=%u\n", W.qtype);
            break;
    }
}

// ----------------------------------------------------------------------------
// HyperConnections kernels
// ----------------------------------------------------------------------------
__global__ void k_dense_hc_init(
    const float * __restrict__ emb,
    float * __restrict__ res_hc
) {
    constexpr int N4 = Q4_N_EMBD / 4;
    constexpr int H4 = Q4_HC_DIM / 4;
    const int t = blockIdx.y;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 < H4) {
        const float4 *e4 = reinterpret_cast<const float4 *>(emb + static_cast<size_t>(t) * Q4_N_EMBD);
        float4 *r4 = reinterpret_cast<float4 *>(res_hc + static_cast<size_t>(t) * Q4_HC_DIM);
        r4[idx4] = e4[idx4 & (N4 - 1)];
    }
}

__global__ void k_dense_hc_norm(
    const float * __restrict__ res_hc,
    const void * __restrict__ wn,
    uint32_t wn_qtype,
    float * __restrict__ xn,
    float eps
) {
    constexpr int N4 = Q4_N_EMBD / 4; // 512 float4s per stream
    static_assert(N4 == 512, "k_dense_hc_norm expects Q4_N_EMBD == 2048");
    const int s   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const float4 *x4 = reinterpret_cast<const float4 *>(res_hc + static_cast<size_t>(t) * Q4_HC_DIM + s * Q4_N_EMBD);
    float4 *y4 = reinterpret_cast<float4 *>(xn + static_cast<size_t>(t) * Q4_HC_DIM + s * Q4_N_EMBD);

    // Single-pass load of both float4 chunks into registers (eliminates 2nd global read).
    const float4 v0 = x4[tid];
    const float4 v1 = x4[tid + 256];
    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;

    __shared__ float s_sum[8];
    __shared__ float s_inv;
    ss = d_warp_sum(ss);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float ws = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            ws += __shfl_xor_sync(0xffffffffu, ws, mask);
        }
        if (lane == 0) s_inv = rsqrtf(ws * (1.0f / static_cast<float>(Q4_N_EMBD)) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    const int wbase = s * Q4_N_EMBD;
    if (wn_qtype == QT_BF16) {
        const uint2 *w2 = reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(wn) + wbase);
        const uint2 a0 = w2[tid];
        const uint2 a1 = w2[tid + 256];
        y4[tid] = make_float4(
            v0.x * inv * d_bf16(static_cast<uint16_t>(a0.x & 0xffffu)),
            v0.y * inv * d_bf16(static_cast<uint16_t>(a0.x >> 16)),
            v0.z * inv * d_bf16(static_cast<uint16_t>(a0.y & 0xffffu)),
            v0.w * inv * d_bf16(static_cast<uint16_t>(a0.y >> 16)));
        y4[tid + 256] = make_float4(
            v1.x * inv * d_bf16(static_cast<uint16_t>(a1.x & 0xffffu)),
            v1.y * inv * d_bf16(static_cast<uint16_t>(a1.x >> 16)),
            v1.z * inv * d_bf16(static_cast<uint16_t>(a1.y & 0xffffu)),
            v1.w * inv * d_bf16(static_cast<uint16_t>(a1.y >> 16)));
    } else if (wn_qtype == QT_F16) {
        const uint2 *w2 = reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(wn) + wbase);
        const uint2 a0 = w2[tid];
        const uint2 a1 = w2[tid + 256];
        y4[tid] = make_float4(
            v0.x * inv * d_fp16(static_cast<uint16_t>(a0.x & 0xffffu)),
            v0.y * inv * d_fp16(static_cast<uint16_t>(a0.x >> 16)),
            v0.z * inv * d_fp16(static_cast<uint16_t>(a0.y & 0xffffu)),
            v0.w * inv * d_fp16(static_cast<uint16_t>(a0.y >> 16)));
        y4[tid + 256] = make_float4(
            v1.x * inv * d_fp16(static_cast<uint16_t>(a1.x & 0xffffu)),
            v1.y * inv * d_fp16(static_cast<uint16_t>(a1.x >> 16)),
            v1.z * inv * d_fp16(static_cast<uint16_t>(a1.y & 0xffffu)),
            v1.w * inv * d_fp16(static_cast<uint16_t>(a1.y >> 16)));
    } else {
        const float4 *w4 = reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(wn) + wbase);
        const float4 a0 = w4[tid];
        const float4 a1 = w4[tid + 256];
        y4[tid] = make_float4(v0.x * inv * a0.x, v0.y * inv * a0.y, v0.z * inv * a0.z, v0.w * inv * a0.w);
        y4[tid + 256] = make_float4(v1.x * inv * a1.x, v1.y * inv * a1.y, v1.z * inv * a1.z, v1.w * inv * a1.w);
    }
}

__global__ void k_dense_hc_lo_inject(
    const float * __restrict__ lo_inj,
    float * __restrict__ lo_packed,
    float * __restrict__ inject_out,
    int out_dim,
    int n_lo,
    float inv_hc,
    int has_inject
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_dim) return;
    const float v = lo_inj[static_cast<size_t>(t) * out_dim + i];
    if (i < n_lo) {
        lo_packed[static_cast<size_t>(t) * n_lo + i] = d_silu(v * inv_hc);
    } else if (has_inject && i < n_lo + Q4_HC) {
        inject_out[static_cast<size_t>(t) * Q4_HC + (i - n_lo)] = v * inv_hc;
    }
}

__global__ void k_dense_hc_gate_reduce(
    const float * __restrict__ xn,
    const float * __restrict__ gate,
    float * __restrict__ cur,
    float inv_hc
) {
    constexpr int N4 = Q4_N_EMBD / 4;
    const int t  = blockIdx.y;
    const int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (j4 >= N4) return;
    const float4 *x4 = reinterpret_cast<const float4 *>(xn + static_cast<size_t>(t) * Q4_HC_DIM);
    const float4 *g4 = reinterpret_cast<const float4 *>(gate + static_cast<size_t>(t) * Q4_HC_DIM);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        const float4 xv = x4[s * N4 + j4];
        const float4 gv = g4[s * N4 + j4];
        acc.x += xv.x * d_sigmoid(gv.x);
        acc.y += xv.y * d_sigmoid(gv.y);
        acc.z += xv.z * d_sigmoid(gv.z);
        acc.w += xv.w * d_sigmoid(gv.w);
    }
    reinterpret_cast<float4 *>(cur + static_cast<size_t>(t) * Q4_N_EMBD)[j4] =
        make_float4(acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc);
}

__global__ void k_dense_hc_combine(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ inject
) {
    constexpr int N4 = Q4_N_EMBD / 4;
    const int t  = blockIdx.y;
    const int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (j4 >= N4) return;
    const float4 bo = reinterpret_cast<const float4 *>(block_out + static_cast<size_t>(t) * Q4_N_EMBD)[j4];
    float4 *r4 = reinterpret_cast<float4 *>(res_hc + static_cast<size_t>(t) * Q4_HC_DIM);
    const float *inj = inject + static_cast<size_t>(t) * Q4_HC;
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        const float w = 2.0f * d_sigmoid(inj[s]);
        float4 rv = r4[s * N4 + j4];
        rv.x += bo.x * w;
        rv.y += bo.y * w;
        rv.z += bo.z * w;
        rv.w += bo.w * w;
        r4[s * N4 + j4] = rv;
    }
}

__global__ void k_dense_hc_combine_norm(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ inject,
    const void * __restrict__ wn,
    uint32_t wn_qtype,
    float * __restrict__ xn,
    float eps
) {
    constexpr int N4 = Q4_N_EMBD / 4; // 512 float4s per stream
    static_assert(N4 == 512, "k_dense_hc_combine_norm expects Q4_N_EMBD == 2048");
    const int s   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x; // 0..255

    const float w = 2.0f * d_sigmoid(inject[static_cast<size_t>(t) * Q4_HC + s]);
    const float4 *bo4 = reinterpret_cast<const float4 *>(block_out + static_cast<size_t>(t) * Q4_N_EMBD);
    float4 *r4 = reinterpret_cast<float4 *>(res_hc + static_cast<size_t>(t) * Q4_HC_DIM + s * Q4_N_EMBD);
    float4 *y4 = reinterpret_cast<float4 *>(xn + static_cast<size_t>(t) * Q4_HC_DIM + s * Q4_N_EMBD);

    const float4 bo0 = bo4[tid];
    const float4 bo1 = bo4[tid + 256];
    float4 v0 = r4[tid];
    float4 v1 = r4[tid + 256];

    v0.x += bo0.x * w; v0.y += bo0.y * w; v0.z += bo0.z * w; v0.w += bo0.w * w;
    v1.x += bo1.x * w; v1.y += bo1.y * w; v1.z += bo1.z * w; v1.w += bo1.w * w;

    r4[tid]       = v0;
    r4[tid + 256] = v1;

    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;

    __shared__ float s_sum[8];
    __shared__ float s_inv;
    ss = d_warp_sum(ss);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float ws = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            ws += __shfl_xor_sync(0xffffffffu, ws, mask);
        }
        if (lane == 0) s_inv = rsqrtf(ws * (1.0f / static_cast<float>(Q4_N_EMBD)) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    const int wbase = s * Q4_N_EMBD;
    if (wn_qtype == QT_BF16) {
        const uint2 *w2 = reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(wn) + wbase);
        const uint2 a0 = w2[tid];
        const uint2 a1 = w2[tid + 256];
        y4[tid] = make_float4(
            v0.x * inv * d_bf16(static_cast<uint16_t>(a0.x & 0xffffu)),
            v0.y * inv * d_bf16(static_cast<uint16_t>(a0.x >> 16)),
            v0.z * inv * d_bf16(static_cast<uint16_t>(a0.y & 0xffffu)),
            v0.w * inv * d_bf16(static_cast<uint16_t>(a0.y >> 16)));
        y4[tid + 256] = make_float4(
            v1.x * inv * d_bf16(static_cast<uint16_t>(a1.x & 0xffffu)),
            v1.y * inv * d_bf16(static_cast<uint16_t>(a1.x >> 16)),
            v1.z * inv * d_bf16(static_cast<uint16_t>(a1.y & 0xffffu)),
            v1.w * inv * d_bf16(static_cast<uint16_t>(a1.y >> 16)));
    } else if (wn_qtype == QT_F16) {
        const uint2 *w2 = reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(wn) + wbase);
        const uint2 a0 = w2[tid];
        const uint2 a1 = w2[tid + 256];
        y4[tid] = make_float4(
            v0.x * inv * d_fp16(static_cast<uint16_t>(a0.x & 0xffffu)),
            v0.y * inv * d_fp16(static_cast<uint16_t>(a0.x >> 16)),
            v0.z * inv * d_fp16(static_cast<uint16_t>(a0.y & 0xffffu)),
            v0.w * inv * d_fp16(static_cast<uint16_t>(a0.y >> 16)));
        y4[tid + 256] = make_float4(
            v1.x * inv * d_fp16(static_cast<uint16_t>(a1.x & 0xffffu)),
            v1.y * inv * d_fp16(static_cast<uint16_t>(a1.x >> 16)),
            v1.z * inv * d_fp16(static_cast<uint16_t>(a1.y & 0xffffu)),
            v1.w * inv * d_fp16(static_cast<uint16_t>(a1.y >> 16)));
    } else {
        const float4 *w4 = reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(wn) + wbase);
        const float4 a0 = w4[tid];
        const float4 a1 = w4[tid + 256];
        y4[tid] = make_float4(v0.x * inv * a0.x, v0.y * inv * a0.y, v0.z * inv * a0.z, v0.w * inv * a0.w);
        y4[tid + 256] = make_float4(v1.x * inv * a1.x, v1.y * inv * a1.y, v1.z * inv * a1.z, v1.w * inv * a1.w);
    }
}

__global__ void k_dense_gather_mtp_ptrs(
    const int * __restrict__ top_idx,
    const uint8_t *const * __restrict__ gu_table,
    const uint8_t *const * __restrict__ dn_table,
    const uint8_t ** __restrict__ gu_out,
    const uint8_t ** __restrict__ dn_out,
    uint32_t * __restrict__ tok_mask_out,
    int * __restrict__ n_uniq_out
) {
    const int k = threadIdx.x;
    if (k < Q4_K_USED) {
        const int ex = top_idx[k];
        if (ex >= 0 && ex < Q4_N_EXPERTS) {
            gu_out[k]       = gu_table[ex];
            dn_out[k]       = dn_table[ex];
            tok_mask_out[k] = 1u;
        } else {
            gu_out[k]       = nullptr;
            dn_out[k]       = nullptr;
            tok_mask_out[k] = 0u;
        }
    }
    if (k == 0) {
        *n_uniq_out = Q4_K_USED;
    }
}

// ----------------------------------------------------------------------------
// Shared expert, vector add, router, argmax
// ----------------------------------------------------------------------------
__global__ void k_dense_swiglu_batch(
    const float * __restrict__ g,
    const float * __restrict__ u,
    float * __restrict__ out,
    int n
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const size_t idx = static_cast<size_t>(t) * n + i;
        out[idx] = d_silu(g[idx]) * u[idx];
    }
}

__global__ void k_dense_shexp_set(
    const float * __restrict__ sd,
    const float * __restrict__ sdot,
    float * __restrict__ block_out
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Q4_N_EMBD) {
        const size_t idx = static_cast<size_t>(t) * Q4_N_EMBD + i;
        block_out[idx] = d_sigmoid(sdot[t]) * sd[idx];
    }
}

// Fused shared expert, first half: gate + up + SwiGLU + Q8_1. A Q8_1 block spans 32 rows, so one CTA
// owns 32 rows, 32/WARPS per warp. The extra last CTA computes the gate_inp dot.
// N_TOK>=4 needs WARPS=16: at 1024 threads the 64-register cap makes it spill.
template <int N_TOK, int WARPS>
__global__ __launch_bounds__(WARPS * 32, 1)
void k_shexp_gu_q8_1_t(
    const uint8_t * __restrict__ Wg,
    const uint8_t * __restrict__ Wu,
    const float * __restrict__ Wgi,
    const float * __restrict__ x,
    const DenseQ81Block * __restrict__ X,
    DenseQ81Block * __restrict__ out,
    float * __restrict__ sdot,
    int in_dim,
    int inter
) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nb_out = inter >> 5;
    const int blk = blockIdx.x;
    if (blk == nb_out) {
        if (wid == 0) d_gemv_f32_row<N_TOK>(Wgi, x, sdot, in_dim, 1, 0, lane);
        return;
    }

    const int nb = in_dim >> 5;
    extern __shared__ uint8_t smem[];
    int   *s_xqs = reinterpret_cast<int *>(smem);
    float *s_xd  = reinterpret_cast<float *>(smem + static_cast<size_t>(N_TOK) * nb * 32);
    float *s_act = s_xd + N_TOK * nb; // [N_TOK][32]
    d_stage_q8_1<N_TOK>(X, nb, s_xqs, s_xd);
    __syncthreads();

    float sum[N_TOK];
    #pragma unroll 1
    for (int r = wid; r < 32; r += WARPS) {
        const size_t row_off = static_cast<size_t>(blk * 32 + r) * nb * sizeof(BlkQ8_0);
        d_q8_0_row_dot<N_TOK>(Wg + row_off, s_xqs, s_xd, nb, lane, sum);
        if (lane == 0) { // park gate in smem instead of registers across the up row
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) s_act[t * 32 + r] = sum[t];
        }
        d_q8_0_row_dot<N_TOK>(Wu + row_off, s_xqs, s_xd, nb, lane, sum);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) s_act[t * 32 + r] = d_silu(s_act[t * 32 + r]) * sum[t];
        }
    }
    __syncthreads();
    static_assert(N_TOK <= WARPS, "shexp epilogue requires N_TOK <= WARPS");
    if (wid < N_TOK) {
        d_quant_q8_1_lane(s_act[wid * 32 + lane], out + static_cast<size_t>(wid) * nb_out + blk, lane);
    }
}

__global__ void k_dense_add_vec(
    float * __restrict__ dst,
    const float * __restrict__ src,
    int n
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const size_t idx = static_cast<size_t>(t) * n + i;
        dst[idx] += src[idx];
    }
}

__global__ void k_dense_add_vec_if(
    float * __restrict__ dst,
    const float * __restrict__ src,
    const int * __restrict__ d_n_miss,
    int n
) {
    if (*d_n_miss <= 0) return;
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const size_t idx = static_cast<size_t>(t) * n + i;
        dst[idx] += src[idx];
    }
}

__global__ void k_dense_copy16(uint4 * __restrict__ dst, const uint4 * __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_dense_gather_rows(uint4 * __restrict__ dst, const uint4 * __restrict__ src,
                                    const int * __restrict__ rows, int w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (i < w) dst[t * w + i] = src[(size_t)rows[t] * w + i];
}

__global__ void k_dense_scatter_add_rows(float * __restrict__ dst, const float * __restrict__ src,
                                         const int * __restrict__ rows, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (i < n) dst[(size_t)rows[t] * n + i] += src[t * n + i];
}

__global__ void k_dense_ring_doorbell(volatile int *d_flag, int val) {
    __threadfence_system();
    *d_flag = val;
}

__global__ void k_dense_wait_doorbell_spin(volatile int *d_flag, int val, volatile int *d_abort) {
    while (*d_flag < val && (!d_abort || *d_abort == 0)) {
    }
    __threadfence_system();
}

__global__ void k_dense_wait_doorbell_sleep(volatile int *d_flag, int val, volatile int *d_abort, unsigned int sleep_ns) {
    while (*d_flag < val && (!d_abort || *d_abort == 0)) {
        __nanosleep(sleep_ns);
    }
    __threadfence_system();
}

// Matches qwen4_gpu.cu k_moe_router_topk_batch exactly (softmax over 256,
// greedy top-8 with strict '>' tie-breaking, normalize selected weights to 1).
__global__ void k_dense_router_topk(
    const float * __restrict__ r_logits,
    int * __restrict__ top_idx,
    float * __restrict__ top_w
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const float *rl = r_logits + static_cast<size_t>(t) * Q4_N_EXPERTS;
    int   *ti = top_idx + static_cast<size_t>(t) * Q4_K_USED;
    float *tw = top_w   + static_cast<size_t>(t) * Q4_K_USED;

    __shared__ float s_p[Q4_N_EXPERTS];
    __shared__ float s_red[Q4_N_EXPERTS];

    const float v = (tid < Q4_N_EXPERTS) ? rl[tid] : -1e30f;
    s_p[tid]   = v;
    s_red[tid] = v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    const float mx = s_red[0];
    const float ev = (tid < Q4_N_EXPERTS) ? expf(v - mx) : 0.0f;
    s_p[tid]   = ev;
    s_red[tid] = ev;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv = 1.0f / s_red[0];
    if (tid < Q4_N_EXPERTS) s_p[tid] *= inv;
    __syncthreads();

    if (tid == 0) {
        float sum_tw = 0.0f;
        for (int k = 0; k < Q4_K_USED; ++k) {
            int best = 0;
            float bv = -1.0f;
            for (int e = 0; e < Q4_N_EXPERTS; ++e) {
                if (s_p[e] > bv) {
                    bv = s_p[e];
                    best = e;
                }
            }
            ti[k] = best;
            tw[k] = bv;
            sum_tw += bv;
            s_p[best] = -2.0f;
        }
        const float inv_tw = 1.0f / sum_tw;
        for (int k = 0; k < Q4_K_USED; ++k) tw[k] *= inv_tw;
    }
}

__global__ void k_dense_argmax_stage1(
    const float * __restrict__ logits,
    int vocab,
    float * __restrict__ blk_val,
    int * __restrict__ blk_idx
) {
    __shared__ float s_v[256];
    __shared__ int   s_i[256];
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const float *row = logits + static_cast<size_t>(t) * vocab;

    float bv = -1e30f;
    int   bi = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < vocab; i += gridDim.x * blockDim.x) {
        const float v = row[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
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
        blk_val[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = s_v[0];
        blk_idx[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = s_i[0];
    }
}

__global__ void k_dense_argmax_stage2(
    const float * __restrict__ blk_val,
    const int * __restrict__ blk_idx,
    int n_blk,
    int * __restrict__ out_tok
) {
    __shared__ float s_v[256];
    __shared__ int   s_i[256];
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const float *bv_row = blk_val + static_cast<size_t>(t) * n_blk;
    const int   *bi_row = blk_idx + static_cast<size_t>(t) * n_blk;

    s_v[tid] = (tid < n_blk) ? bv_row[tid] : -1e30f;
    s_i[tid] = (tid < n_blk) ? bi_row[tid] : 0;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_v[tid + off] > s_v[tid]) {
            s_v[tid] = s_v[tid + off];
            s_i[tid] = s_i[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) out_tok[t] = s_i[0];
}

__device__ __forceinline__ void d_top2_update(
    float &v1, int &i1, float &v2,
    float v, int idx
) {
    if (v > v1) {
        v2 = v1;
        v1 = v;
        i1 = idx;
    } else if (v > v2) {
        v2 = v;
    }
}

__device__ __forceinline__ void d_top2_merge(
    float &a1, int &ai, float &a2,
    float b1,  int bi,  float b2
) {
    if (b1 > a1) {
        const float old_a1 = a1;
        a1 = b1;
        ai = bi;
        a2 = fmaxf(b2, old_a1);
    } else if (b1 == a1) {
        if (bi < ai) ai = bi;
        a2 = fmaxf(a2, b1);
    } else {
        a2 = fmaxf(a2, b1);
    }
}

__global__ void k_dense_argmax_margin_stage1(
    const float * __restrict__ logits,
    int vocab,
    float * __restrict__ blk_val,
    float * __restrict__ blk_val2,
    int * __restrict__ blk_idx
) {
    __shared__ float s_v1[256];
    __shared__ float s_v2[256];
    __shared__ int   s_i1[256];
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const float *row = logits + static_cast<size_t>(t) * vocab;

    float v1 = -INFINITY;
    float v2 = -INFINITY;
    int   i1 = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < vocab; i += gridDim.x * blockDim.x) {
        d_top2_update(v1, i1, v2, row[i], i);
    }
    s_v1[tid] = v1;
    s_v2[tid] = v2;
    s_i1[tid] = i1;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float a1 = s_v1[tid], a2 = s_v2[tid];
            int   ai = s_i1[tid];
            d_top2_merge(a1, ai, a2, s_v1[tid + off], s_i1[tid + off], s_v2[tid + off]);
            s_v1[tid] = a1;
            s_v2[tid] = a2;
            s_i1[tid] = ai;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const size_t o = static_cast<size_t>(t) * gridDim.x + blockIdx.x;
        blk_val[o]  = s_v1[0];
        blk_val2[o] = s_v2[0];
        blk_idx[o]  = s_i1[0];
    }
}

__global__ void k_dense_argmax_margin_stage2(
    const float * __restrict__ blk_val,
    const float * __restrict__ blk_val2,
    const int * __restrict__ blk_idx,
    int n_blk,
    int vocab,
    int * __restrict__ out_tok,
    float * __restrict__ out_margin
) {
    __shared__ float s_v1[256];
    __shared__ float s_v2[256];
    __shared__ int   s_i1[256];
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const float *bv_row  = blk_val  + static_cast<size_t>(t) * n_blk;
    const float *bv2_row = blk_val2 + static_cast<size_t>(t) * n_blk;
    const int   *bi_row  = blk_idx  + static_cast<size_t>(t) * n_blk;

    s_v1[tid] = (tid < n_blk) ? bv_row[tid]  : -INFINITY;
    s_v2[tid] = (tid < n_blk) ? bv2_row[tid] : -INFINITY;
    s_i1[tid] = (tid < n_blk) ? bi_row[tid]  : 0;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float a1 = s_v1[tid], a2 = s_v2[tid];
            int   ai = s_i1[tid];
            d_top2_merge(a1, ai, a2, s_v1[tid + off], s_i1[tid + off], s_v2[tid + off]);
            s_v1[tid] = a1;
            s_v2[tid] = a2;
            s_i1[tid] = ai;
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_tok[t] = s_i1[0];
        out_margin[t] = (vocab > 1 && isfinite(s_v1[0]) && isfinite(s_v2[0]))
            ? (s_v1[0] - s_v2[0])
            : 0.0f;
    }
}

// ----------------------------------------------------------------------------
// MTP layer 40 input builder (matches qwen4_gpu.cu k_mtp_enorm_repeat + k_mtp_hnorm_concat)
// ----------------------------------------------------------------------------
__global__ void k_dense_mtp_enorm_repeat(
    const float * __restrict__ tok_embd,
    const float * __restrict__ enorm_w,
    float * __restrict__ eh_in,
    float eps
) {
    const int t = blockIdx.y;
    const float *te = tok_embd + static_cast<size_t>(t) * Q4_N_EMBD;
    float *eh = eh_in + static_cast<size_t>(t) * Q4_HC * (2 * Q4_N_EMBD);
    __shared__ float s_sum[256];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < Q4_N_EMBD; i += blockDim.x) {
        const float v = te[i];
        ss += v * v;
    }
    s_sum[threadIdx.x] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = rsqrtf(s_sum[0] * (1.0f / static_cast<float>(Q4_N_EMBD)) + eps);
    for (int i = threadIdx.x; i < Q4_N_EMBD; i += blockDim.x) {
        const float val = te[i] * inv * enorm_w[i];
        #pragma unroll
        for (int s = 0; s < Q4_HC; ++s) {
            eh[static_cast<size_t>(s) * (2 * Q4_N_EMBD) + i] = val;
        }
    }
}

__global__ void k_dense_mtp_hnorm_concat(
    const float * __restrict__ res_hc,
    const float * __restrict__ hnorm_w,
    float * __restrict__ eh_in,
    int hnorm_full_hc,
    float eps
) {
    const int t = blockIdx.y;
    const float *rh = res_hc + static_cast<size_t>(t) * Q4_HC_DIM;
    float *eh = eh_in + static_cast<size_t>(t) * Q4_HC * (2 * Q4_N_EMBD);
    __shared__ float s_sum[256];
    if (hnorm_full_hc) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < Q4_HC_DIM; i += blockDim.x) {
            const float v = rh[i];
            ss += v * v;
        }
        s_sum[threadIdx.x] = ss;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
            __syncthreads();
        }
        const float inv = rsqrtf(s_sum[0] * (1.0f / static_cast<float>(Q4_HC_DIM)) + eps);
        for (int i = threadIdx.x; i < Q4_HC_DIM; i += blockDim.x) {
            const int s = i / Q4_N_EMBD;
            const int d = i % Q4_N_EMBD;
            eh[static_cast<size_t>(s) * (2 * Q4_N_EMBD) + Q4_N_EMBD + d] =
                rh[i] * inv * hnorm_w[i];
        }
    } else {
        const int s = blockIdx.x;
        const float *x = rh + static_cast<size_t>(s) * Q4_N_EMBD;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < Q4_N_EMBD; i += blockDim.x) {
            const float v = x[i];
            ss += v * v;
        }
        s_sum[threadIdx.x] = ss;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
            __syncthreads();
        }
        const float inv = rsqrtf(s_sum[0] * (1.0f / static_cast<float>(Q4_N_EMBD)) + eps);
        for (int i = threadIdx.x; i < Q4_N_EMBD; i += blockDim.x) {
            eh[static_cast<size_t>(s) * (2 * Q4_N_EMBD) + Q4_N_EMBD + i] =
                x[i] * inv * hnorm_w[i];
        }
    }
}

// ----------------------------------------------------------------------------
// PLE norm-gate + dilated causal conv1d + residual add
// ----------------------------------------------------------------------------
__global__ void k_dense_ple_norm_gate(
    const float * __restrict__ key,
    const float * __restrict__ res_hc,
    const float * __restrict__ val,
    const float * __restrict__ wn_k,
    const float * __restrict__ wn_q,
    const float * __restrict__ wn_c,
    float * __restrict__ gated_out,
    float * __restrict__ norm_conv_out,
    float eps
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const float *ks = key    + static_cast<size_t>(t) * Q4_HC_DIM + s * Q4_N_EMBD;
    const float *qs = res_hc + static_cast<size_t>(t) * Q4_HC_DIM + s * Q4_N_EMBD;
    const float *v  = val    + static_cast<size_t>(t) * Q4_N_EMBD;
    const float *wk = wn_k + s * Q4_N_EMBD;
    const float *wq = wn_q + s * Q4_N_EMBD;
    const float *wc = wn_c + s * Q4_N_EMBD;

    __shared__ float s_k[256], s_q[256], s_dot[256], s_c[256];
    float sk = 0.0f, sq = 0.0f;
    for (int j = threadIdx.x; j < Q4_N_EMBD; j += blockDim.x) {
        const float vk = ks[j], vq = qs[j];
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
    const float inv_k = rsqrtf(s_k[0] * (1.0f / static_cast<float>(Q4_N_EMBD)) + eps);
    const float inv_q = rsqrtf(s_q[0] * (1.0f / static_cast<float>(Q4_N_EMBD)) + eps);

    float dot = 0.0f;
    for (int j = threadIdx.x; j < Q4_N_EMBD; j += blockDim.x) {
        dot += (ks[j] * inv_k * wk[j]) * (qs[j] * inv_q * wq[j]);
    }
    s_dot[threadIdx.x] = dot;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_dot[threadIdx.x] += s_dot[threadIdx.x + off];
        __syncthreads();
    }
    const float sc  = s_dot[0] * rsqrtf(static_cast<float>(Q4_N_EMBD));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float g   = d_sigmoid((sc >= 0.0f ? 1.0f : -1.0f) * mag);

    float sc_norm = 0.0f;
    float *gs = gated_out + static_cast<size_t>(t) * Q4_HC_DIM + s * Q4_N_EMBD;
    for (int j = threadIdx.x; j < Q4_N_EMBD; j += blockDim.x) {
        const float gv = v[j] * g;
        gs[j] = gv;
        sc_norm += gv * gv;
    }
    s_c[threadIdx.x] = sc_norm;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_c[threadIdx.x] += s_c[threadIdx.x + off];
        __syncthreads();
    }
    const float inv_c = rsqrtf(s_c[0] * (1.0f / static_cast<float>(Q4_N_EMBD)) + eps);
    float *nc = norm_conv_out + static_cast<size_t>(t) * Q4_HC_DIM + s * Q4_N_EMBD;
    for (int j = threadIdx.x; j < Q4_N_EMBD; j += blockDim.x) {
        nc[j] = gs[j] * inv_c * wc[j];
    }
}

__global__ void k_dense_ple_conv_add_batch(
    const float * __restrict__ gated,
    const float * __restrict__ norm_conv,
    const float * __restrict__ res_hc_in,
    const void * __restrict__ conv_w,
    uint32_t conv_qtype,
    float * __restrict__ ple_hist,
    float * __restrict__ res_hc_out,
    int T
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Q4_HC_DIM) return;

    float w[Q4_PLE_CONV_K];
    if (conv_qtype == QT_BF16) {
        const uint16_t *cw = reinterpret_cast<const uint16_t *>(conv_w) + static_cast<size_t>(c) * Q4_PLE_CONV_K;
        #pragma unroll
        for (int k = 0; k < Q4_PLE_CONV_K; ++k) w[k] = d_bf16(cw[k]);
    } else if (conv_qtype == QT_F16) {
        const uint16_t *cw = reinterpret_cast<const uint16_t *>(conv_w) + static_cast<size_t>(c) * Q4_PLE_CONV_K;
        #pragma unroll
        for (int k = 0; k < Q4_PLE_CONV_K; ++k) w[k] = d_fp16(cw[k]);
    } else {
        const float *cw = reinterpret_cast<const float *>(conv_w) + static_cast<size_t>(c) * Q4_PLE_CONV_K;
        #pragma unroll
        for (int k = 0; k < Q4_PLE_CONV_K; ++k) w[k] = cw[k];
    }

    float *ch = ple_hist + static_cast<size_t>(c) * Q4_PLE_HIST;
    float h[Q4_PLE_HIST];
    #pragma unroll
    for (int k = 0; k < Q4_PLE_HIST; ++k) h[k] = ch[k];

    for (int t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t) * Q4_HC_DIM + c;
        const float cur_nc = norm_conv[idx];
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < Q4_PLE_CONV_K - 1; ++k) {
            acc += w[k] * h[k * Q4_PLE_NGRAM];
        }
        acc += w[Q4_PLE_CONV_K - 1] * cur_nc;

        #pragma unroll
        for (int k = 0; k < Q4_PLE_HIST - 1; ++k) h[k] = h[k + 1];
        h[Q4_PLE_HIST - 1] = cur_nc;

        res_hc_out[idx] = res_hc_in[idx] + gated[idx] + d_silu(acc);
    }

    #pragma unroll
    for (int k = 0; k < Q4_PLE_HIST; ++k) ch[k] = h[k];
}

// Register-tiled Q8_0 x Q8_1 dense GEMM for chunked prefill:
// CTA tile = M tokens x 64 output rows, thread tile = TM x 4, 256 threads.
// Both weight and activation tiles are staged in shared memory per 32-element block.
template <int M = 64, int N = 64, int TM = 4, int TN = 4>
__global__ __launch_bounds__(256, 3)
void k_gemm_q8_0_q8_1_tile_t(
    const uint8_t * __restrict__ W,
    const DenseQ81Block * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int T
) {
    const int nb = in_dim >> 5;
    const int tid = threadIdx.x;
    const int tx = tid & 15;   // token group (16 * TM = M)
    const int ty = tid >> 4;   // row group (16 * TN = N)
    const int tok_tile = blockIdx.y * M;
    const int row_tile = blockIdx.x * N;
    if (tok_tile >= T) return;

    __shared__ int s_w[8 * N];
    __shared__ int s_x[8 * M];
    __shared__ float s_wd[N];
    __shared__ float s_xd[M];

    float acc[TN][TM];
    #pragma unroll
    for (int r = 0; r < TN; ++r)
        #pragma unroll
        for (int t = 0; t < TM; ++t) acc[r][t] = 0.0f;

    const size_t blk_bytes = sizeof(BlkQ8_0);
    for (int kb = 0; kb < nb; ++kb) {
        // Load weight tile (N rows x 8 int32 qs) and fp16 scales.
        for (int j = tid; j < N * 8; j += 256) {
            const int r_local = j >> 3;
            const int seg = j & 7;
            const int r_glob = row_tile + r_local;
            int v = 0;
            if (r_glob < n_rows) {
                const uint8_t *bp = W + (static_cast<size_t>(r_glob) * nb + kb) * blk_bytes;
                const uint16_t *p = reinterpret_cast<const uint16_t *>(bp + 2 + seg * 4);
                v = static_cast<int>(p[0]) | (static_cast<int>(p[1]) << 16);
            }
            s_w[seg * N + r_local] = v;
        }
        // Load activation tile (M tokens x 8 int32 qs) and float scales.
        for (int j = tid; j < M * 8; j += 256) {
            const int t_local = j >> 3;
            const int seg = j & 7;
            const int tok = tok_tile + t_local;
            int v = 0;
            if (tok < T) {
                const DenseQ81Block *xb = X + static_cast<size_t>(tok) * nb + kb;
                v = reinterpret_cast<const int *>(xb->qs)[seg];
            }
            s_x[seg * M + t_local] = v;
        }
        if (tid < N) {
            const int r_glob = row_tile + tid;
            float dw = 0.0f;
            if (r_glob < n_rows) {
                const uint8_t *bp = W + (static_cast<size_t>(r_glob) * nb + kb) * blk_bytes;
                dw = d_fp16(*reinterpret_cast<const uint16_t *>(bp));
            }
            s_wd[tid] = dw;
        }
        if (tid < M) {
            const int tok = tok_tile + tid;
            s_xd[tid] = (tok < T) ? X[static_cast<size_t>(tok) * nb + kb].d : 0.0f;
        }
        __syncthreads();

        float wd[TN], xd[TM];
        #pragma unroll
        for (int r = 0; r < TN; ++r) wd[r] = s_wd[ty * TN + r];
        #pragma unroll
        for (int t = 0; t < TM; ++t) xd[t] = s_xd[tx * TM + t];

        int ia[TN][TM];
        #pragma unroll
        for (int r = 0; r < TN; ++r)
            #pragma unroll
            for (int t = 0; t < TM; ++t) ia[r][t] = 0;

        #pragma unroll
        for (int seg = 0; seg < 8; ++seg) {
            const int *wp = &s_w[seg * N + ty * TN];
            const int *xp = &s_x[seg * M + tx * TM];
            const int w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
            const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            #pragma unroll
            for (int r = 0; r < TN; ++r) {
                const int wv = (r == 0) ? w0 : (r == 1) ? w1 : (r == 2) ? w2 : w3;
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    const int xv = (t == 0) ? x0 : (t == 1) ? x1 : (t == 2) ? x2 : x3;
                    ia[r][t] = __dp4a(wv, xv, ia[r][t]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < TN; ++r)
            #pragma unroll
            for (int t = 0; t < TM; ++t)
                acc[r][t] += (wd[r] * xd[t]) * static_cast<float>(ia[r][t]);
        __syncthreads();
    }

    const int row_base = row_tile + ty * TN;
    const int tok_base = tok_tile + tx * TM;
    #pragma unroll
    for (int r = 0; r < TN; ++r) {
        const int rg = row_base + r;
        if (rg >= n_rows) continue;
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            const int tok = tok_base + t;
            if (tok < T) Y[static_cast<size_t>(tok) * n_rows + rg] = acc[r][t];
        }
    }
}

// Tensor-core version of k_gemm_q8_0_q8_1_tile_t with the same integer sums and float order (bit-identical).
// One warp = 16 rows x 8 * TG tokens; CTA = RW row warps x CW token warps. Grid x = tokens, so that
// CTAs reading the same weights run together and share them through L2.
template <int RW, int CW, int TG>
__global__ __launch_bounds__(RW * CW * 32, 2)
void k_gemm_q8_0_q8_1_mma_t(
    const uint8_t * __restrict__ W,
    const DenseQ81Block * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int T
) {
    constexpr int M = CW * TG * 8;
    constexpr int KS = 4; // blocks staged per round
    const int nb   = in_dim >> 5;
    const int tid  = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int s    = lane & 3;
    const int tok_tile = blockIdx.x * M;
    const int tg0  = (wid / RW) * TG;
    const int row  = blockIdx.y * RW * 16 + (wid % RW) * 16 + (lane >> 2);
    const bool ok0 = row < n_rows, ok1 = row + 8 < n_rows;

    __shared__ uint32_t s_x[KS * M * 8]; // [kb][token group][half][lane]
    __shared__ float s_xd[KS * M];
    constexpr int RS = 36; // words per staged row: 4 blocks = 34 words, which are 8-byte aligned in W
    __shared__ uint32_t s_w[RW * 16 * RS];

    float acc[TG][4];
    #pragma unroll
    for (int g = 0; g < TG; ++g)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;

    for (int kb0 = 0; kb0 < nb; kb0 += KS) {
        for (int j = tid; j < KS * M * 8; j += RW * CW * 32) {
            const int kb = kb0 + j / (M * 8);
            const int tok = tok_tile + ((j % (M * 8)) >> 6) * 8 + ((j & 31) >> 2);
            const int seg = ((j >> 5) & 1) * 4 + (j & 3);
            s_x[j] = (tok < T && kb < nb)
                ? reinterpret_cast<const uint32_t *>(X[static_cast<size_t>(tok) * nb + kb].qs)[seg] : 0u;
        }
        for (int j = tid; j < KS * M; j += RW * CW * 32) {
            const int kb = kb0 + j / M, tok = tok_tile + j % M;
            s_xd[j] = (tok < T && kb < nb) ? X[static_cast<size_t>(tok) * nb + kb].d : 0.0f;
        }
        for (int j = tid; j < RW * 16 * 17; j += RW * CW * 32) {
            const int rl = j / 17, p = j % 17, rg = blockIdx.y * RW * 16 + rl;
            uint2 v = make_uint2(0u, 0u);
            if (rg < n_rows) v = reinterpret_cast<const uint2 *>(W + (static_cast<size_t>(rg) * nb + kb0) * sizeof(BlkQ8_0))[p];
            *reinterpret_cast<uint2 *>(s_w + rl * RS + 2 * p) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < KS; ++k) {
            if (kb0 + k >= nb) break;
            const uint32_t *r0 = s_w + ((wid % RW) * 16 + (lane >> 2)) * RS + (k * 34) / 4, *r1 = r0 + 8 * RS;
            uint32_t a0, a1, a2, a3; float d0, d1;
            if (k & 1) {
                a0 = r0[1 + s]; a2 = r0[5 + s]; a1 = r1[1 + s]; a3 = r1[5 + s];
                d0 = d_fp16(r0[0] >> 16); d1 = d_fp16(r1[0] >> 16);
            } else {
                a0 = __funnelshift_r(r0[s], r0[s + 1], 16); a2 = __funnelshift_r(r0[s + 4], r0[s + 5], 16);
                a1 = __funnelshift_r(r1[s], r1[s + 1], 16); a3 = __funnelshift_r(r1[s + 4], r1[s + 5], 16);
                d0 = d_fp16(r0[0] & 0xffff); d1 = d_fp16(r1[0] & 0xffff);
            }
            #pragma unroll
            for (int g = 0; g < TG; ++g) {
                const uint32_t *xp = s_x + ((k * (M / 8) + tg0 + g) * 2) * 32 + lane;
                const float2 xd = *reinterpret_cast<const float2 *>(s_xd + k * M + (tg0 + g) * 8 + 2 * s);
                int c[4];
                ops::mma_m16n8k32_biased(c, a0, a1, a2, a3, xp[0], xp[32]);
                acc[g][0] += (d0 * xd.x) * ops::mma_f32(c[0]);
                acc[g][1] += (d0 * xd.y) * ops::mma_f32(c[1]);
                acc[g][2] += (d1 * xd.x) * ops::mma_f32(c[2]);
                acc[g][3] += (d1 * xd.y) * ops::mma_f32(c[3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < TG; ++g) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tok = tok_tile + (tg0 + g) * 8 + 2 * s + i;
            if (tok >= T) continue;
            float *y = Y + static_cast<size_t>(tok) * n_rows + row;
            if (ok0) y[0] = acc[g][i];
            if (ok1) y[8] = acc[g][2 + i];
        }
    }
}

// Same sums and float order as k_gemm_q8_0_q8_1_mma_t (bit-identical) with two stages: while 4 blocks of k compute, the
// next 4 load by cp.async, and one barrier per round covers both. CTA = 64 rows x 64 tokens, one warp = 16 rows.
// Needs in_dim % 256 == 0 and 16-byte aligned W, X: a weight row is then a multiple of 272 bytes, and an odd round (at
// 8 mod 16) is copied from 8 bytes earlier, so every round is 144 bytes for a weight row and for a token.
__global__ __launch_bounds__(128)
void k_gemm_q8_0_q8_1_mma_pipe(
    const uint8_t * __restrict__ W,
    const DenseQ81Block * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int T
) {
    constexpr int M = 64, TG = M / 8, KS = 4;
    constexpr int RS = 36; // words per staged row or token
    const int nb   = in_dim >> 5;
    const int tid  = threadIdx.x;
    const int lane = tid & 31, s = lane & 3;
    const int tok_tile = blockIdx.x * M, row_tile = blockIdx.y * M;
    const int rl = (tid >> 5) * 16 + (lane >> 2), row = row_tile + rl;

    __shared__ __align__(16) uint32_t s_w[2][M * RS];
    __shared__ __align__(16) uint32_t s_x[2][M * RS];

    // Rows and tokens past the end stay unset: their results are not written.
    auto stage = [&](int r) {
        for (int j = tid; j < M * RS / 4; j += 128) {
            const int l = j / (RS / 4), p = j % (RS / 4);
            if (row_tile + l < n_rows) {
                ops::cp_async16(s_w[r & 1] + l * RS + p * 4,
                                W + (static_cast<size_t>(row_tile + l) * nb + r * KS) * sizeof(BlkQ8_0) - (r & 1) * 8 + p * 16);
            }
            if (tok_tile + l < T) {
                ops::cp_async16(s_x[r & 1] + l * RS + p * 4,
                                reinterpret_cast<const uint8_t *>(X + static_cast<size_t>(tok_tile + l) * nb + r * KS) + p * 16);
            }
        }
    };

    float acc[TG][4];
    #pragma unroll
    for (int g = 0; g < TG; ++g)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;

    const int rounds = nb / KS;
    stage(0);
    for (int r = 0; r < rounds; ++r) {
        ops::cp_async_wait();
        __syncthreads(); // round r is staged, and round r - 1 is done with the other buffer
        if (r + 1 < rounds) stage(r + 1);
        #pragma unroll
        for (int k = 0; k < KS; ++k) {
            const uint32_t *r0 = s_w[r & 1] + rl * RS + (r & 1) * 2 + (k * 34) / 4, *r1 = r0 + 8 * RS;
            uint32_t a0, a1, a2, a3; float d0, d1;
            if (k & 1) {
                a0 = r0[1 + s]; a2 = r0[5 + s]; a1 = r1[1 + s]; a3 = r1[5 + s];
                d0 = d_fp16(r0[0] >> 16); d1 = d_fp16(r1[0] >> 16);
            } else {
                a0 = __funnelshift_r(r0[s], r0[s + 1], 16); a2 = __funnelshift_r(r0[s + 4], r0[s + 5], 16);
                a1 = __funnelshift_r(r1[s], r1[s + 1], 16); a3 = __funnelshift_r(r1[s + 4], r1[s + 5], 16);
                d0 = d_fp16(r0[0] & 0xffff); d1 = d_fp16(r1[0] & 0xffff);
            }
            #pragma unroll
            for (int g = 0; g < TG; ++g) {
                const uint32_t *x = s_x[r & 1] + g * 8 * RS + k * 9; // {d, qs[8]} of 8 tokens, RS apart
                const uint32_t *xp = x + (lane >> 2) * RS + 1 + s;
                const float x0 = __uint_as_float(x[2 * s * RS]), x1 = __uint_as_float(x[(2 * s + 1) * RS]);
                int c[4];
                ops::mma_m16n8k32_biased(c, a0, a1, a2, a3, xp[0], xp[4]);
                acc[g][0] += (d0 * x0) * ops::mma_f32(c[0]);
                acc[g][1] += (d0 * x1) * ops::mma_f32(c[1]);
                acc[g][2] += (d1 * x0) * ops::mma_f32(c[2]);
                acc[g][3] += (d1 * x1) * ops::mma_f32(c[3]);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < TG; ++g) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tok = tok_tile + g * 8 + 2 * s + i;
            if (tok >= T) continue;
            float *y = Y + static_cast<size_t>(tok) * n_rows + row;
            if (row < n_rows) y[0] = acc[g][i];
            if (row + 8 < n_rows) y[8] = acc[g][2 + i];
        }
    }
}

// FP32 GEMM for chunked prefill, weights F32, BF16 or Q4_K (dequantized while staging).
// CTA = 64 tokens x 64 rows, thread tile 4 x 4; 32 columns of k staged per round.
template <int QT>
__global__ __launch_bounds__(256, 3)
void k_gemm_f32_tile_t(
    const uint8_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int T
) {
    constexpr int M = 64, KS = 32;
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int tok_tile = blockIdx.x * M, row_tile = blockIdx.y * M;

    __shared__ float s_w[KS * M], s_x[KS * M]; // [k][row or token]
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;

    for (int k0 = 0; k0 < in_dim; k0 += KS) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = tid + i * 256;
            const int l = j >> 3, k4 = (j & 7) * 4; // row or token, first of 4 columns
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f), w = x;
            if (tok_tile + l < T) {
                x = *reinterpret_cast<const float4 *>(X + static_cast<size_t>(tok_tile + l) * in_dim + k0 + k4);
            }
            if (row_tile + l < n_rows) {
                const size_t row = row_tile + l;
                if constexpr (QT == QT_F32) {
                    w = *reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(W) + row * in_dim + k0 + k4);
                } else if constexpr (QT == QT_BF16) {
                    const uint2 v = *reinterpret_cast<const uint2 *>(
                        reinterpret_cast<const uint16_t *>(W) + row * in_dim + k0 + k4);
                    w = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                                    __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
                } else {
                    const BlkQ4_K *b = reinterpret_cast<const BlkQ4_K *>(W) + row * (in_dim / QK_K) + k0 / QK_K;
                    const int is = (k0 / 32) & 7;
                    uint8_t sc, mn;
                    d_qk_sc_min(is, b->scales, &sc, &mn);
                    const float d = d_fp16(b->d) * sc, m = d_fp16(b->dmin) * mn;
                    const uint8_t *q = b->qs + (is >> 1) * 32 + k4;
                    const int sh = (is & 1) * 4;
                    w = make_float4(d * static_cast<float>((q[0] >> sh) & 15) - m, d * static_cast<float>((q[1] >> sh) & 15) - m,
                                    d * static_cast<float>((q[2] >> sh) & 15) - m, d * static_cast<float>((q[3] >> sh) & 15) - m);
                }
            }
            float *sx = s_x + k4 * M + l, *sw = s_w + k4 * M + l;
            sx[0] = x.x; sx[M] = x.y; sx[2 * M] = x.z; sx[3 * M] = x.w;
            sw[0] = w.x; sw[M] = w.y; sw[2 * M] = w.z; sw[3 * M] = w.w;
        }
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < KS; ++k) {
            const float4 w = reinterpret_cast<const float4 *>(s_w + k * M)[ty];
            const float4 x = reinterpret_cast<const float4 *>(s_x + k * M)[tx];
            const float wv[4] = {w.x, w.y, w.z, w.w}, xv[4] = {x.x, x.y, x.z, x.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] += wv[r] * xv[t];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int tok = tok_tile + tx * 4 + t;
        if (tok >= T) break;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_tile + ty * 4 + r;
            if (row < n_rows) Y[static_cast<size_t>(tok) * n_rows + row] = acc[r][t];
        }
    }
}

// One FP32 weight row (shared-expert gate): one warp per token, same summation order as k_gemv_16_32_blk_t.
__global__ __launch_bounds__(256)
void k_dot_f32_pf(const float * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y, int in_dim, int T) {
    const int tok = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (tok >= T) return;
    const float4 *w = reinterpret_cast<const float4 *>(W);
    const float4 *x = reinterpret_cast<const float4 *>(X + static_cast<size_t>(tok) * in_dim);
    float sum = 0.0f;
    for (int i = lane; i < in_dim >> 2; i += 32) {
        const float4 a = w[i], b = x[i];
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    sum = d_warp_sum(sum);
    if (lane == 0) Y[tok] = sum;
}

template <int NT, int ROWS, bool IS_BF16>
__global__ __launch_bounds__(ROWS * 32, 2)
void k_gemv_16_32_blk_t(
    const uint16_t * __restrict__ W16,
    const float * __restrict__ W32,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int in_dim,
    int n_rows,
    int T
) {
    constexpr int KB = 256;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int r    = blockIdx.x * ROWS + wid;
    const int tok0 = blockIdx.y * NT;
    if (tok0 >= T) return;
    const int ntok = (T - tok0 < NT) ? (T - tok0) : NT;

    extern __shared__ float s_x[];
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    for (int kb0 = 0; kb0 < in_dim; kb0 += KB) {
        const int nkb = (in_dim - kb0 < KB) ? (in_dim - kb0) : KB;
        for (int i = threadIdx.x; i < NT * nkb; i += blockDim.x) {
            const int tl = i / nkb;
            const int el = i - tl * nkb;
            const int tok = tok0 + tl;
            s_x[i] = (tok < T) ? X[static_cast<size_t>(tok) * in_dim + kb0 + el] : 0.0f;
        }
        __syncthreads();
        if (r < n_rows) {
            const int nkb4 = nkb >> 2;
            for (int i4 = lane; i4 < nkb4; i4 += 32) {
                float w0, w1, w2, w3;
                if constexpr (IS_BF16) {
                    const uint2 w2v = reinterpret_cast<const uint2 *>(
                        W16 + static_cast<size_t>(r) * in_dim + kb0)[i4];
                    w0 = d_bf16(static_cast<uint16_t>(w2v.x & 0xffffu));
                    w1 = d_bf16(static_cast<uint16_t>(w2v.x >> 16));
                    w2 = d_bf16(static_cast<uint16_t>(w2v.y & 0xffffu));
                    w3 = d_bf16(static_cast<uint16_t>(w2v.y >> 16));
                } else {
                    const float4 wv = reinterpret_cast<const float4 *>(
                        W32 + static_cast<size_t>(r) * in_dim + kb0)[i4];
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                }
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 xv = reinterpret_cast<const float4 *>(s_x + t * nkb)[i4];
                    sum[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
            for (int el = (nkb4 << 2) + lane; el < nkb; el += 32) {
                const float wv = IS_BF16
                    ? d_bf16(W16[static_cast<size_t>(r) * in_dim + kb0 + el])
                    : W32[static_cast<size_t>(r) * in_dim + kb0 + el];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    sum[t] += wv * s_x[t * nkb + el];
                }
            }
        }
        __syncthreads();
    }
    if (r < n_rows) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = d_warp_sum(sum[t]);
            if (lane == 0 && t < ntok) {
                Y[static_cast<size_t>(tok0 + t) * n_rows + r] = v;
            }
        }
    }
}

// 5..8 and 12 columns, only for the qtypes/paths dense_gemv marks as wide.
// The smem kernels use 8 warps/block: large smem limits blocks/SM.
template <int N_TOK>
static void dispatch_dense_gemv_wide_t(
    const DevTensor &W,
    const float *d_x,
    const DenseQ81Block *d_q8,
    float *d_y,
    cudaStream_t s
) {
    constexpr int w8 = 8;
    const int g8 = (W.out_dim + w8 - 1) / w8;
    const size_t smem = static_cast<size_t>(N_TOK) * (W.in_dim >> 5) * 36ULL;
    switch (W.qtype) {
        case QT_Q8_0:
            k_gemv_q8_0_q8_1_smem_t<N_TOK, w8><<<g8, w8 * 32, smem, s>>>(
                reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y, W.in_dim, W.out_dim);
            break;
        case QT_Q6_K:
            k_gemv_q6_K_q8_1_smem_t<N_TOK, w8><<<g8, w8 * 32, smem, s>>>(
                reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y, W.in_dim, W.out_dim);
            break;
        case QT_BF16:
            k_gemv_bf16_t<N_TOK><<<(W.out_dim + 3) / 4, 128, 0, s>>>(
                reinterpret_cast<const uint16_t *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            break;
        case QT_F32:
            k_gemv_f32_t<N_TOK><<<(W.out_dim + 3) / 4, 128, 0, s>>>(
                reinterpret_cast<const float *>(W.dev), d_x, d_y, W.in_dim, W.out_dim);
            break;
    }
}

static bool wide_on() {
    static const bool on = runtime::env_on(runtime::kEnvWideT, true);
    return on;
}

static bool q6_i4_on() {
    static const bool on = runtime::env_on(runtime::kEnvIter4Q6k, true);
    return on;
}

template <int N_TOK>
static void launch_q6_i4_t(const DevTensor &W, const DenseQ81Block *d_q8, float *d_y, cudaStream_t s) {
    constexpr int rows = q6_i4_rows(N_TOK);
    const size_t smem = static_cast<size_t>(N_TOK) * (W.in_dim >> 5) * 36ULL;
    k_gemv_q6_K_q8_1_i4_t<N_TOK><<<(W.out_dim + rows - 1) / rows, rows * 32, smem, s>>>(
        reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y, W.in_dim, W.out_dim);
}

// n_tok 2..8.
static void dispatch_q6_i4(int n_tok, const DevTensor &W, const DenseQ81Block *d_q8, float *d_y, cudaStream_t s) {
    switch (n_tok) {
        case 2: launch_q6_i4_t<2>(W, d_q8, d_y, s); break;
        case 3: launch_q6_i4_t<3>(W, d_q8, d_y, s); break;
        case 4: launch_q6_i4_t<4>(W, d_q8, d_y, s); break;
        case 5: launch_q6_i4_t<5>(W, d_q8, d_y, s); break;
        case 6: launch_q6_i4_t<6>(W, d_q8, d_y, s); break;
        case 7: launch_q6_i4_t<7>(W, d_q8, d_y, s); break;
        case 8: launch_q6_i4_t<8>(W, d_q8, d_y, s); break;
    }
}

// Columns for the next weight pass, never more than rem. smem_per_tok = 0: no smem limit.
static int pick_chunk(int rem, bool wide, size_t smem_per_tok) {
    constexpr size_t kMaxSmem = 48ULL * 1024ULL;
    if (wide && rem > 4) {
        if (rem >= 12 && 12 * smem_per_tok <= kMaxSmem) return 12;
        const int n = rem < 8 ? rem : 8;
        if (n * smem_per_tok <= kMaxSmem) return n;
    }
    return rem < 4 ? rem : 4;
}

} // namespace

// ----------------------------------------------------------------------------
// Host entry points
// ----------------------------------------------------------------------------
void dense_quant_q8_1(const float *d_x, DenseQ81Block *d_q8, int in_dim, int T, cudaStream_t s) {
    if (T <= 0 || in_dim <= 0) return;
    const int nb = in_dim >> 5;
    constexpr int warps_per_blk = 4;
    const dim3 block(32, warps_per_blk);
    const dim3 grid((nb + warps_per_blk - 1) / warps_per_blk, T);
    k_dense_quant_q8_1<<<grid, block, 0, s>>>(d_x, d_q8, in_dim, nb);
}

void dense_quant_q8_K(const float *d_x, DenseQ8KBlock *d_q8k, int in_dim, int T, cudaStream_t s) {
    if (!d_x || !d_q8k || T <= 0 || in_dim <= 0 || (in_dim & 255) != 0) return;
    const int nb = in_dim >> 8;
    const dim3 grid(nb, T);
    k_dense_quant_q8_K<<<grid, 256, 0, s>>>(d_x, d_q8k, in_dim, nb);
}

void dense_gemv(
    const DevTensor &W,
    const float *d_x,
    DenseQ81Block *d_q8,
    float *d_y,
    int T,
    cudaStream_t s
) {
    if (T <= 0 || W.in_dim <= 0 || W.out_dim <= 0 || !W.dev) return;
    const int nb_q8 = W.in_dim >> 5;
    const bool q8_in = d_q8 && (W.in_dim & 31) == 0;
    const bool wide = wide_on() && (W.qtype == QT_BF16 || W.qtype == QT_F32 ||
                                    (W.qtype == QT_Q8_0 && q8_in) ||
                                    (W.qtype == QT_Q6_K && q8_in && (W.in_dim % QK_K) == 0));
    const size_t smem_per_tok = W.qtype == QT_BF16 || W.qtype == QT_F32 ? 0 : static_cast<size_t>(nb_q8) * 36ULL;
    // Even block count only; T=1 stays on the old kernel (already at the DRAM read ceiling).
    const bool q6_i4 = q6_i4_on() && W.qtype == QT_Q6_K && q8_in &&
                       (W.in_dim % (2 * QK_K)) == 0 && W.out_dim >= 4096;
    int off = 0;
    while (off < T) {
        const int chunk = pick_chunk(T - off, wide, smem_per_tok);
        const float *xp = d_x + static_cast<size_t>(off) * W.in_dim;
        const DenseQ81Block *qp = d_q8 ? (d_q8 + static_cast<size_t>(off) * nb_q8) : nullptr;
        float *yp = d_y + static_cast<size_t>(off) * W.out_dim;
        const int n4 = T - off < 8 ? T - off : 8;
        // chunk == 12 (TUFF_WIDE_T) is already a single pass: leave it.
        if (q6_i4 && chunk != 12 && n4 >= 2 && n4 * smem_per_tok <= 48ULL * 1024ULL) {
            dispatch_q6_i4(n4, W, qp, yp, s);
            off += n4;
            continue;
        }
        switch (chunk) {
            case 1: dispatch_dense_gemv_t<1>(W, xp, qp, yp, s); break;
            case 2: dispatch_dense_gemv_t<2>(W, xp, qp, yp, s); break;
            case 3: dispatch_dense_gemv_t<3>(W, xp, qp, yp, s); break;
            case 4: dispatch_dense_gemv_t<4>(W, xp, qp, yp, s); break;
            case 5: dispatch_dense_gemv_wide_t<5>(W, xp, qp, yp, s); break;
            case 6: dispatch_dense_gemv_wide_t<6>(W, xp, qp, yp, s); break;
            case 7: dispatch_dense_gemv_wide_t<7>(W, xp, qp, yp, s); break;
            case 8: dispatch_dense_gemv_wide_t<8>(W, xp, qp, yp, s); break;
            case 12: dispatch_dense_gemv_wide_t<12>(W, xp, qp, yp, s); break;
        }
        off += chunk;
    }
}

bool dense_gemv_q8_0_multi(const DevTensor *const *W, int n, const DenseQ81Block *d_q8, float *const *d_y, cudaStream_t s) {
    if (n < 1 || n > 4 || !d_q8 || (reinterpret_cast<uintptr_t>(d_q8) & 15)) return false;
    const int in = W[0]->in_dim;
    const size_t smem = static_cast<size_t>(in >> 5) * sizeof(DenseQ81Block);
    if (in <= 0 || (in & 127) || smem > 48ULL * 1024ULL) return false; // whole 16-byte words of 36-byte blocks
    const int rows = in >= 8192 ? 16 : 8; // staging a wide input costs as much as a few rows
    Q80Set set{};
    int blocks = 0;
    for (int i = 0; i < n; ++i) {
        if (!W[i]->dev || W[i]->qtype != QT_Q8_0 || W[i]->in_dim != in || W[i]->out_dim <= 0) return false;
        set.W[i] = static_cast<const uint8_t *>(W[i]->dev);
        set.Y[i] = d_y[i];
        set.rows[i] = W[i]->out_dim;
        blocks += (W[i]->out_dim + rows - 1) / rows;
    }
    const uint4 *x = reinterpret_cast<const uint4 *>(d_q8);
    if (rows == 16) k_gemv_q8_0_multi<16><<<blocks, 512, smem, s>>>(set, x, in);
    else k_gemv_q8_0_multi<8><<<blocks, 256, smem, s>>>(set, x, in);
    return true;
}

void dense_gemv_prefill(
    const DevTensor &W,
    const float *d_x,
    DenseQ81Block *d_q8,
    float *d_y,
    int T,
    cudaStream_t s
) {
    if (T <= 0 || W.in_dim <= 0 || W.out_dim <= 0 || !W.dev) return;
    if (T >= 8 && (W.in_dim & 127) == 0 && runtime::env_on(runtime::kEnvPfDenseFast, true)) {
        const uint8_t *w = reinterpret_cast<const uint8_t *>(W.dev);
        const int gx = (T + 63) / 64;
        if (W.qtype == QT_Q8_0 && d_q8) {
            const bool aligned = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(d_q8)) & 15) == 0;
            if ((W.in_dim & 255) == 0 && aligned && runtime::env_on(runtime::kEnvPfQ80Pipe, true)) {
                k_gemm_q8_0_q8_1_mma_pipe<<<dim3(gx, (W.out_dim + 63) / 64), 128, 0, s>>>(w, d_q8, d_y, W.in_dim, W.out_dim, T);
            } else if (W.out_dim >= 512) {
                k_gemm_q8_0_q8_1_mma_t<8, 1, 8><<<dim3(gx, (W.out_dim + 127) / 128), 256, 0, s>>>(w, d_q8, d_y, W.in_dim, W.out_dim, T);
            } else {
                k_gemm_q8_0_q8_1_mma_t<4, 2, 4><<<dim3(gx, (W.out_dim + 63) / 64), 256, 0, s>>>(w, d_q8, d_y, W.in_dim, W.out_dim, T);
            }
            return;
        }
        if (W.qtype == QT_F32 && W.out_dim == 1) {
            k_dot_f32_pf<<<(T + 7) / 8, 256, 0, s>>>(reinterpret_cast<const float *>(W.dev), d_x, d_y, W.in_dim, T);
            return;
        }
        // The FP32 tile needs several token tiles to beat the row kernels below.
        if (T >= 128 && W.out_dim >= 64) {
            const dim3 grid(gx, (W.out_dim + 63) / 64);
            if (W.qtype == QT_F32) {
                k_gemm_f32_tile_t<QT_F32><<<grid, 256, 0, s>>>(w, d_x, d_y, W.in_dim, W.out_dim, T);
                return;
            }
            if (W.qtype == QT_BF16) {
                k_gemm_f32_tile_t<QT_BF16><<<grid, 256, 0, s>>>(w, d_x, d_y, W.in_dim, W.out_dim, T);
                return;
            }
            if (W.qtype == QT_Q4_K && W.in_dim % QK_K == 0) {
                k_gemm_f32_tile_t<QT_Q4_K><<<grid, 256, 0, s>>>(w, d_x, d_y, W.in_dim, W.out_dim, T);
                return;
            }
        }
    }
    if (W.qtype == QT_Q8_0 && d_q8 && (W.in_dim & 31) == 0 && W.in_dim >= 256 && T >= 8) {
        constexpr int N = 64;
        const int grid_x = (W.out_dim + N - 1) / N;
        if (T > 32) {
            const dim3 grid(grid_x, (T + 63) / 64);
            k_gemm_q8_0_q8_1_tile_t<64, N, 4, 4><<<grid, 256, 0, s>>>(
                reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y,
                W.in_dim, W.out_dim, T);
        } else if (T > 16) {
            const dim3 grid(grid_x, (T + 31) / 32);
            k_gemm_q8_0_q8_1_tile_t<32, N, 2, 4><<<grid, 256, 0, s>>>(
                reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y,
                W.in_dim, W.out_dim, T);
        } else {
            const dim3 grid(grid_x, (T + 15) / 16);
            k_gemm_q8_0_q8_1_tile_t<16, N, 1, 4><<<grid, 256, 0, s>>>(
                reinterpret_cast<const uint8_t *>(W.dev), d_q8, d_y,
                W.in_dim, W.out_dim, T);
        }
        return;
    }
    if ((W.qtype == QT_BF16 || W.qtype == QT_F32) && (W.in_dim & 3) == 0 && T >= 8) {
        constexpr int ROWS = 8;
        const int grid_x = (W.out_dim + ROWS - 1) / ROWS;
        auto launch = [&](int nt, auto tag) {
            constexpr int NT = decltype(tag)::value;
            (void)nt;
            const dim3 grid(grid_x, (T + NT - 1) / NT);
            const size_t smem = static_cast<size_t>(NT) * 256 * sizeof(float);
            if (W.qtype == QT_BF16) {
                k_gemv_16_32_blk_t<NT, ROWS, true><<<grid, ROWS * 32, smem, s>>>(
                    reinterpret_cast<const uint16_t *>(W.dev), nullptr, d_x, d_y,
                    W.in_dim, W.out_dim, T);
            } else {
                k_gemv_16_32_blk_t<NT, ROWS, false><<<grid, ROWS * 32, smem, s>>>(
                    nullptr, reinterpret_cast<const float *>(W.dev), d_x, d_y,
                    W.in_dim, W.out_dim, T);
            }
        };
        if (T >= 24) launch(32, std::integral_constant<int, 32>{});
        else         launch(16, std::integral_constant<int, 16>{});
        return;
    }
    dense_gemv(W, d_x, d_q8, d_y, T, s);
}

void dense_hc_init(const float *d_emb, float *d_res_hc, int T, cudaStream_t s) {
    if (T <= 0) return;
    constexpr int H4 = Q4_HC_DIM / 4;
    const dim3 grid((H4 + 255) / 256, T);
    k_dense_hc_init<<<grid, 256, 0, s>>>(d_emb, d_res_hc);
}

static void dense_hc_mix_after_norm(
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
    DenseQ81Block *d_xq8
) {
    constexpr float inv_hc = 1.0f / static_cast<float>(Q4_HC);

    if (d_xq8 && (w_down_inj.qtype == QT_Q8_0 || w_down_inj.qtype == QT_Q6_K)) {
        dense_quant_q8_1(d_xn, d_xq8, Q4_HC_DIM, T, s);
        dense_gemv(w_down_inj, d_xn, d_xq8, d_lo_inj, T, s);
    } else {
        dense_gemv(w_down_inj, d_xn, nullptr, d_lo_inj, T, s);
    }

    const int out_dim = w_down_inj.out_dim;
    const int n_lo = out_dim - (has_inject ? Q4_HC : 0);
    k_dense_hc_lo_inject<<<dim3((out_dim + 255) / 256, T), 256, 0, s>>>(
        d_lo_inj, d_lo_packed, d_inject, out_dim, n_lo, inv_hc, has_inject);

    if (d_xq8 && (w_up.qtype == QT_Q8_0 || w_up.qtype == QT_Q6_K)) {
        dense_quant_q8_1(d_lo_packed, d_xq8, n_lo, T, s);
        dense_gemv(w_up, d_lo_packed, d_xq8, d_hc_gate, T, s);
    } else {
        dense_gemv(w_up, d_lo_packed, nullptr, d_hc_gate, T, s);
    }

    constexpr int N4 = Q4_N_EMBD / 4;
    k_dense_hc_gate_reduce<<<dim3((N4 + 127) / 128, T), 128, 0, s>>>(
        d_xn, d_hc_gate, d_cur, inv_hc);
}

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
    DenseQ81Block *d_xq8
) {
    if (T <= 0) return;

    k_dense_hc_norm<<<dim3(Q4_HC, T), 256, 0, s>>>(
        d_res_hc, w_norm.dev, w_norm.qtype, d_xn, Q4_RMS_EPS);

    dense_hc_mix_after_norm(
        w_down_inj, w_up, d_xn, d_lo_inj, d_lo_packed, d_hc_gate,
        d_cur, d_inject, has_inject, T, s, d_xq8);
}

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
    DenseQ81Block *d_xq8
) {
    (void)d_res_hc;
    (void)w_norm;
    if (T <= 0) return;

    dense_hc_mix_after_norm(
        w_down_inj, w_up, d_xn, d_lo_inj, d_lo_packed, d_hc_gate,
        d_cur, d_inject, has_inject, T, s, d_xq8);
}

static void dense_hc_mix_after_norm_prefill(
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
    DenseQ81Block *d_xq8
) {
    constexpr float inv_hc = 1.0f / static_cast<float>(Q4_HC);
    if (d_xq8 && (w_down_inj.qtype == QT_Q8_0 || w_down_inj.qtype == QT_Q6_K)) {
        dense_quant_q8_1(d_xn, d_xq8, Q4_HC_DIM, T, s);
        dense_gemv_prefill(w_down_inj, d_xn, d_xq8, d_lo_inj, T, s);
    } else {
        dense_gemv_prefill(w_down_inj, d_xn, nullptr, d_lo_inj, T, s);
    }
    const int out_dim = w_down_inj.out_dim;
    const int n_lo = out_dim - (has_inject ? Q4_HC : 0);
    k_dense_hc_lo_inject<<<dim3((out_dim + 255) / 256, T), 256, 0, s>>>(
        d_lo_inj, d_lo_packed, d_inject, out_dim, n_lo, inv_hc, has_inject);
    if (d_xq8 && (w_up.qtype == QT_Q8_0 || w_up.qtype == QT_Q6_K)) {
        dense_quant_q8_1(d_lo_packed, d_xq8, n_lo, T, s);
        dense_gemv_prefill(w_up, d_lo_packed, d_xq8, d_hc_gate, T, s);
    } else {
        dense_gemv_prefill(w_up, d_lo_packed, nullptr, d_hc_gate, T, s);
    }
    constexpr int N4 = Q4_N_EMBD / 4;
    k_dense_hc_gate_reduce<<<dim3((N4 + 127) / 128, T), 128, 0, s>>>(
        d_xn, d_hc_gate, d_cur, inv_hc);
}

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
    DenseQ81Block *d_xq8
) {
    if (T <= 0) return;
    k_dense_hc_norm<<<dim3(Q4_HC, T), 256, 0, s>>>(
        d_res_hc, w_norm.dev, w_norm.qtype, d_xn, Q4_RMS_EPS);
    dense_hc_mix_after_norm_prefill(
        w_down_inj, w_up, d_xn, d_lo_inj, d_lo_packed, d_hc_gate,
        d_cur, d_inject, has_inject, T, s, d_xq8);
}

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
    DenseQ81Block *d_xq8
) {
    (void)d_res_hc;
    (void)w_norm;
    if (T <= 0) return;
    dense_hc_mix_after_norm_prefill(
        w_down_inj, w_up, d_xn, d_lo_inj, d_lo_packed, d_hc_gate,
        d_cur, d_inject, has_inject, T, s, d_xq8);
}

void dense_hc_combine(
    float *d_res_hc,
    const float *d_block_out,
    const float *d_inject,
    int T,
    cudaStream_t s
) {
    if (T <= 0) return;
    constexpr int N4 = Q4_N_EMBD / 4;
    k_dense_hc_combine<<<dim3((N4 + 63) / 64, T), 64, 0, s>>>(
        d_res_hc, d_block_out, d_inject);
}

void dense_hc_combine_norm(
    float *d_res_hc,
    const float *d_block_out,
    const float *d_inject,
    const DevTensor &w_norm,
    float *d_xn,
    int T,
    cudaStream_t s
) {
    if (!d_res_hc || !d_block_out || !d_inject || !w_norm.dev || !d_xn || T <= 0) return;
    k_dense_hc_combine_norm<<<dim3(Q4_HC, T), 256, 0, s>>>(
        d_res_hc, d_block_out, d_inject, w_norm.dev, w_norm.qtype, d_xn, Q4_RMS_EPS);
}

void dense_gather_mtp_ptrs(
    const int *d_top_idx,
    const uint8_t *const *d_gu_table,
    const uint8_t *const *d_dn_table,
    const uint8_t **d_gu_out,
    const uint8_t **d_dn_out,
    uint32_t *d_tok_mask_out,
    int *d_n_uniq_out,
    cudaStream_t s
) {
    if (!d_top_idx || !d_gu_table || !d_dn_table || !d_gu_out || !d_dn_out ||
        !d_tok_mask_out || !d_n_uniq_out) return;
    k_dense_gather_mtp_ptrs<<<1, 32, 0, s>>>(
        d_top_idx, d_gu_table, d_dn_table, d_gu_out, d_dn_out, d_tok_mask_out, d_n_uniq_out);
}

void dense_swiglu_shexp_set(
    const float *d_sg,
    const float *d_su,
    float *d_out,
    int n,
    int T,
    cudaStream_t s
) {
    if (T <= 0 || n <= 0) return;
    k_dense_swiglu_batch<<<dim3((n + 255) / 256, T), 256, 0, s>>>(d_sg, d_su, d_out, n);
}

void dense_shexp_set_block_out(
    const float *d_sd,
    const float *d_sdot,
    float *d_block_out,
    int T,
    cudaStream_t s
) {
    if (T <= 0) return;
    k_dense_shexp_set<<<dim3((Q4_N_EMBD + 255) / 256, T), 256, 0, s>>>(d_sd, d_sdot, d_block_out);
}

template <int N_TOK>
static void launch_shexp_fused(
    const DevTensor &gate, const DevTensor &up, const DevTensor &gate_inp, const DevTensor &down,
    const float *d_x, const DenseQ81Block *d_q8, DenseQ81Block *d_act_q8,
    float *d_sdot, float *d_block_out, cudaStream_t s
) {
    const int nb = gate.in_dim >> 5;
    const size_t smem_gu = static_cast<size_t>(N_TOK) * (nb * 36 + 32 * sizeof(float));
    constexpr int WARPS = N_TOK >= 4 ? 16 : 32;
    constexpr int DN_ROWS = N_TOK > 4 ? 8 : 4;
    k_shexp_gu_q8_1_t<N_TOK, WARPS><<<(gate.out_dim >> 5) + 1, WARPS * 32, smem_gu, s>>>(
        reinterpret_cast<const uint8_t *>(gate.dev), reinterpret_cast<const uint8_t *>(up.dev),
        reinterpret_cast<const float *>(gate_inp.dev), d_x, d_q8, d_act_q8, d_sdot,
        gate.in_dim, gate.out_dim);
    const size_t smem_dn = static_cast<size_t>(N_TOK) * (down.in_dim >> 5) * 36;
    k_gemv_q8_0_q8_1_smem_t<N_TOK, DN_ROWS, true><<<(down.out_dim + DN_ROWS - 1) / DN_ROWS, DN_ROWS * 32, smem_dn, s>>>(
        reinterpret_cast<const uint8_t *>(down.dev), d_act_q8, d_block_out,
        down.in_dim, down.out_dim, d_sdot);
}

bool dense_shexp_fused(
    const DevTensor &gate, const DevTensor &up, const DevTensor &gate_inp, const DevTensor &down,
    const float *d_x, const DenseQ81Block *d_q8, DenseQ81Block *d_act_q8,
    float *d_sdot, float *d_block_out, int T, cudaStream_t s
) {
    static const bool on = runtime::env_on(runtime::kEnvFusedShexp, true);
    if (!on || !d_q8 || gate.qtype != QT_Q8_0 || up.qtype != QT_Q8_0 || down.qtype != QT_Q8_0 ||
        gate_inp.qtype != QT_F32 || gate.in_dim != Q4_N_EMBD || gate.out_dim != Q4_INTER ||
        down.in_dim != Q4_INTER || down.out_dim != Q4_N_EMBD) {
        return false;
    }
    const size_t smem_per_tok = static_cast<size_t>(gate.in_dim >> 5) * 36 + 32 * sizeof(float);
    for (int off = 0, chunk = 0; off < T; off += chunk) {
        chunk = pick_chunk(T - off, wide_on(), smem_per_tok);
        const float *x = d_x + static_cast<size_t>(off) * gate.in_dim;
        const DenseQ81Block *q = d_q8 + static_cast<size_t>(off) * (gate.in_dim >> 5);
        DenseQ81Block *aq = d_act_q8 + static_cast<size_t>(off) * (gate.out_dim >> 5);
        float *y = d_block_out + static_cast<size_t>(off) * down.out_dim;
        switch (chunk) {
            case 1: launch_shexp_fused<1>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
            case 2: launch_shexp_fused<2>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
            case 3: launch_shexp_fused<3>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
            case 4: launch_shexp_fused<4>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
            case 5: launch_shexp_fused<5>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
            case 6: launch_shexp_fused<6>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
            case 7: launch_shexp_fused<7>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
            case 8: launch_shexp_fused<8>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
            case 12: launch_shexp_fused<12>(gate, up, gate_inp, down, x, q, aq, d_sdot + off, y, s); break;
        }
    }
    return true;
}

void dense_add_vec(float *d_dst, const float *d_src, int n, int T, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    k_dense_add_vec<<<dim3((n + 255) / 256, T), 256, 0, s>>>(d_dst, d_src, n);
}

void dense_add_vec_if(
    float *d_dst,
    const float *d_src,
    const int *d_n_miss,
    int n,
    int T,
    cudaStream_t s
) {
    if (!d_dst || !d_src || !d_n_miss || T <= 0 || n <= 0) return;
    k_dense_add_vec_if<<<dim3((n + 255) / 256, T), 256, 0, s>>>(d_dst, d_src, d_n_miss, n);
}

void dense_router_topk(
    const float *d_logits,
    int *d_top_idx,
    float *d_top_w,
    int T,
    cudaStream_t s
) {
    if (T <= 0) return;
    k_dense_router_topk<<<T, Q4_N_EXPERTS, 0, s>>>(d_logits, d_top_idx, d_top_w);
}

void dense_argmax(
    const float *d_logits,
    float *d_blk_val,
    int *d_blk_idx,
    int *d_best_tok,
    int T,
    int vocab,
    cudaStream_t s
) {
    if (T <= 0 || vocab <= 0) return;
    int n_blk = (vocab + 255) / 256;
    if (n_blk > 256) n_blk = 256;
    k_dense_argmax_stage1<<<dim3(n_blk, T), 256, 0, s>>>(d_logits, vocab, d_blk_val, d_blk_idx);
    k_dense_argmax_stage2<<<dim3(1, T), 256, 0, s>>>(d_blk_val, d_blk_idx, n_blk, d_best_tok);
}

void dense_argmax_margin(
    const float *d_logits,
    float *d_blk_val,
    float *d_blk_val2,
    int *d_blk_idx,
    int *d_best_tok,
    float *d_margin,
    int T,
    int vocab,
    cudaStream_t s
) {
    if (!d_logits || !d_blk_val || !d_blk_val2 || !d_blk_idx || !d_best_tok || !d_margin ||
        T <= 0 || vocab <= 0) return;
    int n_blk = (vocab + 255) / 256;
    if (n_blk > 256) n_blk = 256;
    k_dense_argmax_margin_stage1<<<dim3(n_blk, T), 256, 0, s>>>(
        d_logits, vocab, d_blk_val, d_blk_val2, d_blk_idx);
    k_dense_argmax_margin_stage2<<<dim3(1, T), 256, 0, s>>>(
        d_blk_val, d_blk_val2, d_blk_idx, n_blk, vocab, d_best_tok, d_margin);
}

void dense_copy_pinned(void *d_dst, const void *h_src, size_t bytes, cudaStream_t s) {
    const int n = static_cast<int>((bytes + 15) / 16);
    if (n > 0) k_dense_copy16<<<(n + 255) / 256, 256, 0, s>>>(static_cast<uint4 *>(d_dst), static_cast<const uint4 *>(h_src), n);
}

void dense_gather_rows(void *dst, const void *d_src, const int *rows, size_t row_bytes, int n, cudaStream_t s) {
    const int w = static_cast<int>(row_bytes / 16);
    if (n > 0) k_dense_gather_rows<<<dim3((w + 255) / 256, n), 256, 0, s>>>(static_cast<uint4 *>(dst), static_cast<const uint4 *>(d_src), rows, w);
}

void dense_scatter_add_rows(float *d_dst, const float *src, const int *rows, int n_embd, int n, cudaStream_t s) {
    if (n > 0) k_dense_scatter_add_rows<<<dim3((n_embd + 255) / 256, n), 256, 0, s>>>(d_dst, src, rows, n_embd);
}

void dense_ring_doorbell(volatile int *d_flag, int val, cudaStream_t s) {
    if (!d_flag) return;
    k_dense_ring_doorbell<<<1, 1, 0, s>>>(d_flag, val);
}

void dense_wait_doorbell(volatile int *d_flag, int val, volatile int *d_abort, cudaStream_t s, int sleep_ns) {
    if (!d_flag) return;
    if (sleep_ns <= 0) {
        k_dense_wait_doorbell_spin<<<1, 1, 0, s>>>(d_flag, val, d_abort);
    } else {
        k_dense_wait_doorbell_sleep<<<1, 1, 0, s>>>(d_flag, val, d_abort, static_cast<unsigned int>(sleep_ns));
    }
}

void dense_mtp_build_eh(
    const float *d_tok_emb,
    const float *d_enorm,
    const float *d_res_hc,
    const float *d_hnorm,
    int hnorm_full_hc,
    float *d_eh_in,
    cudaStream_t s
) {
    dense_mtp_build_eh_batch(d_tok_emb, d_enorm, d_res_hc, d_hnorm, hnorm_full_hc, d_eh_in, 1, s);
}

void dense_mtp_build_eh_batch(
    const float *d_tok_emb,
    const float *d_enorm,
    const float *d_res_hc,
    const float *d_hnorm,
    int hnorm_full_hc,
    float *d_eh_in,
    int T,
    cudaStream_t s
) {
    if (T <= 0) return;
    k_dense_mtp_enorm_repeat<<<dim3(1, T), 256, 0, s>>>(d_tok_emb, d_enorm, d_eh_in, Q4_RMS_EPS);
    k_dense_mtp_hnorm_concat<<<dim3(hnorm_full_hc ? 1 : Q4_HC, T), 256, 0, s>>>(
        d_res_hc, d_hnorm, d_eh_in, hnorm_full_hc, Q4_RMS_EPS);
}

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
    cudaStream_t s
) {
    if (T <= 0) return;
    k_dense_ple_norm_gate<<<dim3(Q4_HC, T), 256, 0, s>>>(
        d_ple_key, d_res_hc, d_ple_val, d_norm_k, d_norm_q, d_norm_c,
        d_ple_gated, d_ple_norm_conv, Q4_RMS_EPS);
    k_dense_ple_conv_add_batch<<<(Q4_HC_DIM + 255) / 256, 256, 0, s>>>(
        d_ple_gated, d_ple_norm_conv, d_res_hc, d_conv1d, conv_qtype,
        d_ple_hist, d_res_hc_out, T);
}

void dense_ple_save_ckpt(const float *d_ple_hist, float *d_ckpt, cudaStream_t s) {
    constexpr size_t bytes = static_cast<size_t>(Q4_HC_DIM) * Q4_PLE_HIST * sizeof(float);
    cudaMemcpyAsync(d_ckpt, d_ple_hist, bytes, cudaMemcpyDeviceToDevice, s);
}

} // namespace leanlab
