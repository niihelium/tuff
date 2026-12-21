#ifndef INKLING2_KVQ_CUH
#define INKLING2_KVQ_CUH

#include <cuda_fp16.h>
#include <stdint.h>

#define INKLING2_KV_F16  0
#define INKLING2_KV_Q8   1
#define INKLING2_KV_K8V4 2

#define INKLING2_INV_SQRT128 0.08838834764831844f

__device__ __forceinline__ float kvq_warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

__device__ __forceinline__ float kvq_grp8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

// Normalized 128-point WHT for strided warp layout: d = lane + 32*j (j = 0..3)
__device__ __forceinline__ void wht128_warp_strided(float &a0, float &a1, float &a2, float &a3) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float b0 = __shfl_xor_sync(0xffffffffu, a0, mask);
        const float b1 = __shfl_xor_sync(0xffffffffu, a1, mask);
        const float b2 = __shfl_xor_sync(0xffffffffu, a2, mask);
        const float b3 = __shfl_xor_sync(0xffffffffu, a3, mask);
        const bool hi  = (lane & mask) != 0;
        a0 = hi ? (b0 - a0) : (a0 + b0);
        a1 = hi ? (b1 - a1) : (a1 + b1);
        a2 = hi ? (b2 - a2) : (a2 + b2);
        a3 = hi ? (b3 - a3) : (a3 + b3);
    }
    const float t0 = a0 + a1;
    const float t1 = a0 - a1;
    const float t2 = a2 + a3;
    const float t3 = a2 - a3;
    a0 = (t0 + t2) * INKLING2_INV_SQRT128;
    a1 = (t1 + t3) * INKLING2_INV_SQRT128;
    a2 = (t0 - t2) * INKLING2_INV_SQRT128;
    a3 = (t1 - t3) * INKLING2_INV_SQRT128;
}

// Normalized 128-point WHT for float4 warp layout: d = lane*4 + j (j = 0..3)
__device__ __forceinline__ void wht128_warp_f4(float &x0, float &x1, float &x2, float &x3) {
    const int lane = threadIdx.x & 31;
    const float t0 = x0 + x1;
    const float t1 = x0 - x1;
    const float t2 = x2 + x3;
    const float t3 = x2 - x3;
    x0 = t0 + t2;
    x1 = t1 + t3;
    x2 = t0 - t2;
    x3 = t1 - t3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float b0 = __shfl_xor_sync(0xffffffffu, x0, mask);
        const float b1 = __shfl_xor_sync(0xffffffffu, x1, mask);
        const float b2 = __shfl_xor_sync(0xffffffffu, x2, mask);
        const float b3 = __shfl_xor_sync(0xffffffffu, x3, mask);
        const bool hi  = (lane & mask) != 0;
        x0 = hi ? (b0 - x0) : (x0 + b0);
        x1 = hi ? (b1 - x1) : (x1 + b1);
        x2 = hi ? (b2 - x2) : (x2 + b2);
        x3 = hi ? (b3 - x3) : (x3 + b3);
    }
    x0 *= INKLING2_INV_SQRT128;
    x1 *= INKLING2_INV_SQRT128;
    x2 *= INKLING2_INV_SQRT128;
    x3 *= INKLING2_INV_SQRT128;
}

__device__ __forceinline__ void kvq_write_q8_f4(
        int8_t * __restrict__ data_row,
        __half * __restrict__ scale_ptr,
        float x0, float x1, float x2, float x3) {
    const int lane = threadIdx.x & 31;
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = kvq_warp_reduce_max(amax);
    const float s     = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    auto qclamp = [&](float v) -> uint8_t {
        int q = __float2int_rn(v * inv_s);
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        return (uint8_t)(int8_t)q;
    };
    const uint32_t p = (uint32_t)qclamp(x0)
                     | ((uint32_t)qclamp(x1) << 8)
                     | ((uint32_t)qclamp(x2) << 16)
                     | ((uint32_t)qclamp(x3) << 24);
    ((uint32_t *)data_row)[lane] = p;
    if (lane == 0) *scale_ptr = __float2half(s);
}

__device__ __forceinline__ void kvq_write_q4_f4(
        uint8_t * __restrict__ data_row,
        __half  * __restrict__ scale_row,
        float x0, float x1, float x2, float x3) {
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 3; // 0..3 (8 lanes = 32 elems per group)
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = kvq_grp8_reduce_max(amax);
    const float s     = amax * (1.0f / 7.0f);
    const float inv_s = (amax > 0.0f) ? (7.0f / amax) : 0.0f;

    auto qclamp = [&](float v) -> uint32_t {
        int q = __float2int_rn(v * inv_s);
        if (q < -8) q = -8;
        if (q >  7) q =  7;
        return (uint32_t)(q + 8);
    };
    const uint32_t q0 = qclamp(x0);
    const uint32_t q1 = qclamp(x1);
    const uint32_t q2 = qclamp(x2);
    const uint32_t q3 = qclamp(x3);
    const uint16_t p  = (uint16_t)(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
    ((uint16_t *)data_row)[lane] = p;
    if ((lane & 7) == 0) scale_row[grp] = __float2half(s);
}

__device__ __forceinline__ void kvq_read_q8_f4(
        const int8_t * __restrict__ data_row,
        const __half * __restrict__ scale_ptr,
        float &x0, float &x1, float &x2, float &x3) {
    const int lane = threadIdx.x & 31;
    const float s  = __half2float(*scale_ptr);
    const int32_t p = ((const int32_t *)data_row)[lane];
    x0 = (float)((int8_t)(p & 0xFF)) * s;
    x1 = (float)((int8_t)((p >> 8) & 0xFF)) * s;
    x2 = (float)((int8_t)((p >> 16) & 0xFF)) * s;
    x3 = (float)((int8_t)((p >> 24) & 0xFF)) * s;
}

__device__ __forceinline__ void kvq_read_q4_f4(
        const uint8_t * __restrict__ data_row,
        const __half  * __restrict__ scale_row,
        float &x0, float &x1, float &x2, float &x3) {
    const int lane = threadIdx.x & 31;
    const float s  = __half2float(scale_row[lane >> 3]);
    const uint16_t p = ((const uint16_t *)data_row)[lane];
    x0 = (float)((int)(p & 0xF) - 8) * s;
    x1 = (float)((int)((p >> 4) & 0xF) - 8) * s;
    x2 = (float)((int)((p >> 8) & 0xF) - 8) * s;
    x3 = (float)((int)((p >> 12) & 0xF) - 8) * s;
}

__device__ __forceinline__ void kvq_read_q8_strided(
        const int8_t * __restrict__ data_row,
        const __half * __restrict__ scale_ptr,
        float &x0, float &x1, float &x2, float &x3) {
    const int lane = threadIdx.x & 31;
    const float s  = __half2float(*scale_ptr);
    x0 = (float)data_row[lane +  0] * s;
    x1 = (float)data_row[lane + 32] * s;
    x2 = (float)data_row[lane + 64] * s;
    x3 = (float)data_row[lane + 96] * s;
}

__device__ __forceinline__ void kvq_read_q4_strided(
        const uint8_t * __restrict__ data_row,
        const __half  * __restrict__ scale_row,
        float &x0, float &x1, float &x2, float &x3) {
    const int lane  = threadIdx.x & 31;
    const int shift = (lane & 1) ? 4 : 0;
    const float s0  = __half2float(scale_row[0]);
    const float s1  = __half2float(scale_row[1]);
    const float s2  = __half2float(scale_row[2]);
    const float s3  = __half2float(scale_row[3]);
    const uint8_t b0 = data_row[(lane +  0) >> 1];
    const uint8_t b1 = data_row[(lane + 32) >> 1];
    const uint8_t b2 = data_row[(lane + 64) >> 1];
    const uint8_t b3 = data_row[(lane + 96) >> 1];
    x0 = (float)((int)((b0 >> shift) & 0xF) - 8) * s0;
    x1 = (float)((int)((b1 >> shift) & 0xF) - 8) * s1;
    x2 = (float)((int)((b2 >> shift) & 0xF) - 8) * s2;
    x3 = (float)((int)((b3 >> shift) & 0xF) - 8) * s3;
}

#endif /* INKLING2_KVQ_CUH */
