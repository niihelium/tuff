#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace leanlab {
namespace ops {

// Shared FP32 elementwise, reduction and RoPE helpers.
//
// Every helper below preserves the exact operation order and association of the
// original kernels_gdn_qsa.cu / dory2_kernels.cu implementations. The build
// omits --use_fast_math, so these inline helpers are bit-for-bit identical to
// the local copies they replace.

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Butterfly warp reductions (16, 8, 4, 2, 1).
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

// warp_sum of N = 2^n values at once, same bits: each exchange halves the values a lane still holds, so N <= 32
// values take about N shuffles instead of 5 N. With M = 16 the sum of value i ends in v[0] of lanes i * 32 / N and up.
// A smaller M sums over groups of 2 M lanes. Recursive, because ptxas keeps v on the stack if this is a loop.
template <int M, int N, int SZ>
__device__ __forceinline__ void warp_sum_halving(float (&v)[SZ], int lane) {
    if constexpr (M > 0) {
        if constexpr (N > 1) {
            const bool up = lane & M;
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) {
                const float a = v[i], b = v[i + N / 2];
                v[i] = (up ? b : a) + __shfl_xor_sync(0xffffffffu, up ? a : b, M);
            }
        } else {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], M);
        }
        warp_sum_halving<M / 2, (N > 1 ? N / 2 : 1)>(v, lane);
    }
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// 128-wide block reduction for Qwen4 GDN heads (4 warps, d = 0..127):
// pairs at distance 64/32 are summed first, then reduced within each warp.
__device__ __forceinline__ float sum128_4warp(const float *s, int d) {
    const int l = d & 31;
    return warp_sum((s[l] + s[l + 64]) + (s[l + 32] + s[l + 96]));
}

// Shared-memory halving tree for block RMSNorm sums (Qwen4 Q/K/indexer/GDN).
// Caller supplies one value per thread in s[0..N); all threads call this.
template <int N>
__device__ __forceinline__ void block_sum_halving(float *s, int d) {
    for (int off = N / 2; off > 0; off >>= 1) {
        if (d < off) s[d] += s[d + off];
        __syncthreads();
    }
}

template <int N>
__device__ __forceinline__ float rms_inv_from_sum(float sum_sq, float eps) {
    return rsqrtf(sum_sq * (1.0f / static_cast<float>(N)) + eps);
}

// Warp-slot block reduction used by Dory 2 group RMSNorm (N_WARPS = 8 slots).
template <int N_WARPS>
__device__ __forceinline__ float block_sum_warp_slots(float v, float *s_slots, int tid) {
    v = warp_sum(v);
    if ((tid & 31) == 0) s_slots[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < N_WARPS; ++i) total += s_slots[i];
    return total;
}

// Partial NeoX RoPE pair rotation. ROT_DIM is the rotated subset width
// (Qwen4 main Q/K: Q4_ROPE_DIM = 64 with d in [0, 32); indexer: 64).
template <int ROT_DIM>
__device__ __forceinline__ void rope_cos_sin(
    int pos, int d, float rope_base, float &cs, float &sn
) {
    const float freq = static_cast<float>(pos) /
        powf(rope_base, (2.0f * d) / static_cast<float>(ROT_DIM));
    cs = cosf(freq);
    sn = sinf(freq);
}

__device__ __forceinline__ void rope_rotate_pair(
    float cs, float sn, float x0, float x1, float &out0, float &out1
) {
    out0 = x0 * cs - x1 * sn;
    out1 = x0 * sn + x1 * cs;
}

} // namespace ops
} // namespace leanlab
