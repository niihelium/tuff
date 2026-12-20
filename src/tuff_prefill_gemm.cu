#include "tuff_prefill_gemm.h"
#include "ggml_types.h"
#include "cuda_check.h"
#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// ============================================================================
// sm_86 FP16 Tensor-Core Dequant-on-the-fly Prefill GEMM
// ============================================================================
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with swizzled shared
// memory (BK = 32 halves = 64 bytes/row) and ldmatrix.sync.aligned.m8n8.x4.
// Double-buffered SMEM stages (2 x [BM, 32] for X and 2 x [BN, 32] for W)
// overlap global loads for k+1 with tensor-core MMA on k using a single
// __syncthreads() per K-step and zero scratch workspace.
// ============================================================================

namespace {

static constexpr int TPG_BK = 32;
static constexpr int TPG_BN = 64;

// Swizzle byte offset for [rows][32] __half tile (4 chunks of 16 bytes/row).
__device__ __forceinline__ unsigned tpg_swz(int r, int c) {
    return (unsigned)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
}

__device__ __forceinline__ __half tpg_clamp_half(float f) {
    return __float2half_rn(f != f ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}

__device__ __forceinline__ uint32_t tpg_h2u(__half2 h) {
    return *reinterpret_cast<uint32_t *>(&h);
}

__device__ __forceinline__ uint32_t tpg_pack_h2(float a, float b) {
    return tpg_h2u(__floats2half2_rn(a, b));
}

__device__ __forceinline__ float tpg_h16_to_f32(uint16_t bits) {
    return __half2float(*reinterpret_cast<const __half *>(&bits));
}

// 2-byte-aligned 32-bit load (safe for Q8_0=34B and Q6_K=210B blocks).
__device__ __forceinline__ uint32_t tpg_ld_u32_2align(const void *p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if ((a & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t *>(p));
    }
    const uint16_t *h = reinterpret_cast<const uint16_t *>(p);
    return (uint32_t)__ldg(h) | ((uint32_t)__ldg(h + 1) << 16);
}

__device__ __forceinline__ void tpg_ldm4(uint32_t (&r)[4], unsigned smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(smem_addr));
}

__device__ __forceinline__ void tpg_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ----------------------------------------------------------------------------
// NVFP4 branchless decoders
// ----------------------------------------------------------------------------
// UE4M3 scale * 32768.0f (compensates for E2M1 * 2^-14 and ggml 2x kvalues_fp4).
__device__ __forceinline__ float tpg_ue4m3_x32768(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFU;
    const uint32_t man = x & 0x7U;
    if (exp == 0) return (float)man * 32.0f;
    return __uint_as_float(((exp + 134U) << 23) | (man << 20));
}

// E2M1 nibble * 2^-14 (exact IEEE fp16 bit construction).
__device__ __forceinline__ float tpg_e2m1_val14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short)(((c & 8u) << 12) | ((c & 7u) << 9))));
}

// ----------------------------------------------------------------------------
// Q4_K 6-bit scale/min unpack (matches get_scale_min_k4 in cpu_ops.c)
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t tpg_k4_byte(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t j) {
    uint32_t w = (j < 4u) ? s0 : (j < 8u ? s1 : s2);
    return (w >> (8u * (j & 3u))) & 255u;
}

__device__ __forceinline__ void tpg_get_scale_min_k4(
        uint32_t j, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t &sc, uint32_t &m) {
    if (j < 4u) {
        sc = tpg_k4_byte(s0, s1, s2, j) & 63u;
        m  = tpg_k4_byte(s0, s1, s2, j + 4u) & 63u;
    } else {
        sc = (tpg_k4_byte(s0, s1, s2, j + 4u) & 0xFu) | ((tpg_k4_byte(s0, s1, s2, j - 4u) >> 6) << 4);
        m  = (tpg_k4_byte(s0, s1, s2, j + 4u) >> 4)   | ((tpg_k4_byte(s0, s1, s2, j)      >> 6) << 4);
    }
}

// ----------------------------------------------------------------------------
// Weight row byte stride helper
// ----------------------------------------------------------------------------
static inline size_t tpg_row_bytes(int w_type, int in_dim) {
    switch (w_type) {
        case GGML_TYPE_F32:   return (size_t)in_dim * sizeof(float);
        case GGML_TYPE_Q8_0:  return (size_t)(in_dim / QK8_0) * sizeof(block_q8_0);
        case GGML_TYPE_Q2_0:  return (size_t)(in_dim / QK2_0) * sizeof(block_q2_0);
        case GGML_TYPE_Q2_K:  return (size_t)(in_dim / QK_K) * sizeof(block_q2_K);
        case GGML_TYPE_Q3_K:  return (size_t)(in_dim / QK_K) * sizeof(block_q3_K);
        case GGML_TYPE_Q4_K:  return (size_t)(in_dim / QK_K) * sizeof(block_q4_K);
        case GGML_TYPE_Q5_K:  return (size_t)(in_dim / QK_K) * sizeof(block_q5_K);
        case GGML_TYPE_Q6_K:  return (size_t)(in_dim / QK_K) * sizeof(block_q6_K);
        case GGML_TYPE_BF16:  return (size_t)in_dim * sizeof(uint16_t);
        case GGML_TYPE_NVFP4: return (size_t)(in_dim / QK_NVFP4) * sizeof(block_nvfp4);
        default:              return 0;
    }
}

// ----------------------------------------------------------------------------
// X fetch (from global float to registers) + store (clamp/fp16 to swizzled SMEM)
// ----------------------------------------------------------------------------
struct RawX {
    float v[8];
};

__device__ __forceinline__ void tpg_fetch_x(
        RawX &rx, const float * __restrict__ x_row, bool row_valid, int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rx.v[i] = 0.0f;
        return;
    }
    const float *src = x_row + k_idx;
    if (k_idx + 8 <= in_dim && (reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const float4 a = __ldg(reinterpret_cast<const float4 *>(src));
        const float4 b = __ldg(reinterpret_cast<const float4 *>(src + 4));
        rx.v[0] = a.x; rx.v[1] = a.y; rx.v[2] = a.z; rx.v[3] = a.w;
        rx.v[4] = b.x; rx.v[5] = b.y; rx.v[6] = b.z; rx.v[7] = b.w;
    } else if (k_idx + 8 <= in_dim) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rx.v[i] = __ldg(src + i);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            rx.v[i] = (k_idx + i < in_dim) ? __ldg(src + i) : 0.0f;
        }
    }
}

__device__ __forceinline__ void tpg_store_x(uint8_t *xs_stage, int row, int c, const RawX &rx) {
    uint4 pack;
    pack.x = tpg_h2u(__halves2half2(tpg_clamp_half(rx.v[0]), tpg_clamp_half(rx.v[1])));
    pack.y = tpg_h2u(__halves2half2(tpg_clamp_half(rx.v[2]), tpg_clamp_half(rx.v[3])));
    pack.z = tpg_h2u(__halves2half2(tpg_clamp_half(rx.v[4]), tpg_clamp_half(rx.v[5])));
    pack.w = tpg_h2u(__halves2half2(tpg_clamp_half(rx.v[6]), tpg_clamp_half(rx.v[7])));
    *reinterpret_cast<uint4 *>(xs_stage + tpg_swz(row, c)) = pack;
}

// ----------------------------------------------------------------------------
// RawW fetch + dequantize-to-fp16 per GGML type (8 weights per thread)
// ----------------------------------------------------------------------------
template <int WT>
struct RawW;

template <>
struct RawW<GGML_TYPE_F32> {
    float v[8];
};

template <>
struct RawW<GGML_TYPE_BF16> {
    uint32_t v[4];
};

template <>
struct RawW<GGML_TYPE_Q8_0> {
    uint32_t q0, q1;
    uint16_t d;
};

template <>
struct RawW<GGML_TYPE_Q4_K> {
    uint32_t dm;
    uint32_t s0, s1, s2;
    uint32_t q0, q1;
    uint32_t g;
};

template <>
struct RawW<GGML_TYPE_Q5_K> {
    uint32_t dm;
    uint32_t s0, s1, s2;
    uint32_t q0, q1;   // 8 low-nibble bytes from qs
    uint32_t h0, h1;   // 8 qh bytes (5th high bit for the fetched 8 quants)
    uint32_t g;        // sub-block index (0..7) = qh bit index
};

template <>
struct RawW<GGML_TYPE_Q6_K> {
    uint32_t ql0, ql1;
    uint32_t qh0, qh1;
    uint16_t d;
    int8_t   sc;
    uint8_t  ql_sh, qh_sh;
};

template <>
struct RawW<GGML_TYPE_NVFP4> {
    uint32_t q0, q1;
    uint8_t  d;
    uint8_t  hi;
};

// New GSQ-RCO types: fetch dequantizes the 8 weights into f32 registers; store
// packs them to fp16 in the swizzled SMEM tile exactly like the F32 path.
template <>
struct RawW<GGML_TYPE_Q2_0> {
    float v[8];
};

template <>
struct RawW<GGML_TYPE_Q2_K> {
    float v[8];
};

template <>
struct RawW<GGML_TYPE_Q3_K> {
    float v[8];
};

template <int WT>
__device__ __forceinline__ void tpg_fetch_w(
        RawW<WT> &rw, const uint8_t * __restrict__ w_row, bool row_valid, int k_idx, int in_dim);

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_F32>(
        RawW<GGML_TYPE_F32> &rw, const uint8_t * __restrict__ w_row, bool row_valid, int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rw.v[i] = 0.0f;
        return;
    }
    const float *src = reinterpret_cast<const float *>(w_row) + k_idx;
    if (k_idx + 8 <= in_dim && (reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const float4 a = __ldg(reinterpret_cast<const float4 *>(src));
        const float4 b = __ldg(reinterpret_cast<const float4 *>(src + 4));
        rw.v[0] = a.x; rw.v[1] = a.y; rw.v[2] = a.z; rw.v[3] = a.w;
        rw.v[4] = b.x; rw.v[5] = b.y; rw.v[6] = b.z; rw.v[7] = b.w;
    } else if (k_idx + 8 <= in_dim) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rw.v[i] = __ldg(src + i);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rw.v[i] = (k_idx + i < in_dim) ? __ldg(src + i) : 0.0f;
    }
}

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_BF16>(
        RawW<GGML_TYPE_BF16> &rw, const uint8_t * __restrict__ w_row, bool row_valid, int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        rw.v[0] = rw.v[1] = rw.v[2] = rw.v[3] = 0u;
        return;
    }
    const uint16_t *src = reinterpret_cast<const uint16_t *>(w_row) + k_idx;
    if (k_idx + 8 <= in_dim) {
        if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
            const uint4 u = __ldg(reinterpret_cast<const uint4 *>(src));
            rw.v[0] = u.x; rw.v[1] = u.y; rw.v[2] = u.z; rw.v[3] = u.w;
        } else {
            rw.v[0] = tpg_ld_u32_2align(src + 0);
            rw.v[1] = tpg_ld_u32_2align(src + 2);
            rw.v[2] = tpg_ld_u32_2align(src + 4);
            rw.v[3] = tpg_ld_u32_2align(src + 6);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = (k_idx + 2 * i + 0 < in_dim) ? (uint32_t)__ldg(src + 2 * i + 0) : 0u;
            const uint32_t hi = (k_idx + 2 * i + 1 < in_dim) ? (uint32_t)__ldg(src + 2 * i + 1) : 0u;
            rw.v[i] = lo | (hi << 16);
        }
    }
}

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_Q8_0>(
        RawW<GGML_TYPE_Q8_0> &rw, const uint8_t * __restrict__ w_row, bool row_valid, int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        rw.q0 = 0u; rw.q1 = 0u; rw.d = 0u;
        return;
    }
    const block_q8_0 *blk = reinterpret_cast<const block_q8_0 *>(w_row) + (k_idx >> 5);
    const int k_in = k_idx & 31;
    rw.d  = __ldg(&blk->d);
    rw.q0 = tpg_ld_u32_2align(blk->qs + k_in);
    rw.q1 = tpg_ld_u32_2align(blk->qs + k_in + 4);
}

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_Q4_K>(
        RawW<GGML_TYPE_Q4_K> &rw, const uint8_t * __restrict__ w_row, bool row_valid, int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        rw.dm = rw.s0 = rw.s1 = rw.s2 = rw.q0 = rw.q1 = rw.g = 0u;
        return;
    }
    const block_q4_K *blk = reinterpret_cast<const block_q4_K *>(w_row) + (k_idx >> 8);
    const uint32_t e = (uint32_t)(k_idx & 255);
    const uint32_t chunk = e >> 6;
    const uint32_t l0 = e & 31u;
    rw.g = e >> 5;
    const uint32_t *hd = reinterpret_cast<const uint32_t *>(blk);
    rw.dm = __ldg(hd + 0);
    rw.s0 = __ldg(hd + 1);
    rw.s1 = __ldg(hd + 2);
    rw.s2 = __ldg(hd + 3);
    const uint32_t *qp = reinterpret_cast<const uint32_t *>(blk->qs + chunk * 32u + l0);
    rw.q0 = __ldg(qp + 0);
    rw.q1 = __ldg(qp + 1);
}

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_Q5_K>(
        RawW<GGML_TYPE_Q5_K> &rw, const uint8_t * __restrict__ w_row, bool row_valid, int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        rw.dm = rw.s0 = rw.s1 = rw.s2 = rw.q0 = rw.q1 = rw.h0 = rw.h1 = rw.g = 0u;
        return;
    }
    const block_q5_K *blk = reinterpret_cast<const block_q5_K *>(w_row) + (k_idx >> 8);
    const uint32_t e = (uint32_t)(k_idx & 255);
    const uint32_t chunk = e >> 6;
    const uint32_t l0 = e & 31u;
    rw.g = e >> 5;
    const uint32_t *hd = reinterpret_cast<const uint32_t *>(blk);
    rw.dm = __ldg(hd + 0);
    rw.s0 = __ldg(hd + 1);
    rw.s1 = __ldg(hd + 2);
    rw.s2 = __ldg(hd + 3);
    const uint32_t *qp = reinterpret_cast<const uint32_t *>(blk->qs + chunk * 32u + l0);
    rw.q0 = __ldg(qp + 0);
    rw.q1 = __ldg(qp + 1);
    // qh bit index for sub-block g is 2*(g/2) + (g&1) == g: qh[l0+i] bit g
    // carries the 5th bit for the quant at (chunk, i).
    const uint32_t *hp = reinterpret_cast<const uint32_t *>(blk->qh + l0);
    rw.h0 = __ldg(hp + 0);
    rw.h1 = __ldg(hp + 1);
}

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_Q6_K>(
        RawW<GGML_TYPE_Q6_K> &rw, const uint8_t * __restrict__ w_row, bool row_valid, int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        rw.ql0 = rw.ql1 = rw.qh0 = rw.qh1 = 0u;
        rw.d = 0u; rw.sc = 0; rw.ql_sh = 0; rw.qh_sh = 0;
        return;
    }
    const block_q6_K *blk = reinterpret_cast<const block_q6_K *>(w_row) + (k_idx >> 8);
    const uint32_t e = (uint32_t)(k_idx & 255);
    const uint32_t n_half = e >> 7;
    const uint32_t r = e & 127u;
    const uint32_t slot = r >> 5;
    const uint32_t l0 = r & 31u;
    const uint32_t ql_off = n_half * 64u + (slot & 1u) * 32u + l0;
    const uint32_t qh_off = n_half * 32u + l0;
    rw.ql0 = tpg_ld_u32_2align(blk->ql + ql_off);
    rw.ql1 = tpg_ld_u32_2align(blk->ql + ql_off + 4u);
    rw.qh0 = tpg_ld_u32_2align(blk->qh + qh_off);
    rw.qh1 = tpg_ld_u32_2align(blk->qh + qh_off + 4u);
    rw.d   = __ldg(&blk->d);
    rw.sc  = (int8_t)__ldg(reinterpret_cast<const uint8_t *>(&blk->scales[e >> 4]));
    rw.ql_sh = (uint8_t)((slot >= 2u) ? 4u : 0u);
    rw.qh_sh = (uint8_t)(slot * 2u);
}

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_NVFP4>(
        RawW<GGML_TYPE_NVFP4> &rw, const uint8_t * __restrict__ w_row, bool row_valid, int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        rw.q0 = rw.q1 = 0u; rw.d = 0u; rw.hi = 0u;
        return;
    }
    const block_nvfp4 *blk = reinterpret_cast<const block_nvfp4 *>(w_row) + (k_idx >> 6);
    const uint32_t e = (uint32_t)(k_idx & 63);
    const uint32_t s = e >> 4;
    rw.hi = (uint8_t)((e >> 3) & 1u);
    rw.d  = __ldg(&blk->d[s]);
    const uint32_t *qp = reinterpret_cast<const uint32_t *>(blk->qs + s * 8u);
    rw.q0 = __ldg(qp + 0);
    rw.q1 = __ldg(qp + 1);
}

__device__ __forceinline__ void tpg_q3k_unpack_scales(const uint8_t *sc12, int8_t out[16]) {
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

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_Q2_0>(
        RawW<GGML_TYPE_Q2_0> &rw, const uint8_t * __restrict__ w_row, bool row_valid,
        int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rw.v[i] = 0.0f;
        return;
    }
    const block_q2_0 *blk = reinterpret_cast<const block_q2_0 *>(w_row) + (k_idx >> 6);
    const float d = tpg_h16_to_f32(blk->d);
    const uint32_t e = (uint32_t)(k_idx & 63);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t j = e + (uint32_t)i;
        const uint32_t q = (blk->qs[j >> 2] >> ((j & 3u) * 2u)) & 3u;
        rw.v[i] = ((float)q - 1.0f) * d;
    }
}

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_Q2_K>(
        RawW<GGML_TYPE_Q2_K> &rw, const uint8_t * __restrict__ w_row, bool row_valid,
        int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rw.v[i] = 0.0f;
        return;
    }
    const block_q2_K *blk = reinterpret_cast<const block_q2_K *>(w_row) + (k_idx >> 8);
    const float d = tpg_h16_to_f32(blk->d);
    const float dmin = tpg_h16_to_f32(blk->dmin);
    const uint32_t e = (uint32_t)(k_idx & 255);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t pos = e + (uint32_t)i;
        const uint32_t half = pos >> 7;
        const uint32_t in128 = pos & 127u;
        const uint32_t j = in128 >> 5;
        const uint32_t l = in128 & 31u;
        const uint8_t qb = blk->qs[half * 32u + l];
        const uint32_t qv = (uint32_t)((qb >> (2u * j)) & 3u);
        const uint32_t sc_idx = half * 8u + j * 2u + (l >> 4);
        const uint8_t sc = blk->scales[sc_idx];
        const float dl = d * (float)(sc & 0xFu);
        const float ml = dmin * (float)(sc >> 4);
        rw.v[i] = dl * (float)qv - ml;
    }
}

template <>
__device__ __forceinline__ void tpg_fetch_w<GGML_TYPE_Q3_K>(
        RawW<GGML_TYPE_Q3_K> &rw, const uint8_t * __restrict__ w_row, bool row_valid,
        int k_idx, int in_dim) {
    if (!row_valid || k_idx >= in_dim) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rw.v[i] = 0.0f;
        return;
    }
    const block_q3_K *blk = reinterpret_cast<const block_q3_K *>(w_row) + (k_idx >> 8);
    const float d = tpg_h16_to_f32(blk->d);
    int8_t scales[16];
    tpg_q3k_unpack_scales(blk->scales, scales);
    const uint32_t e = (uint32_t)(k_idx & 255);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t pos = e + (uint32_t)i;
        const uint32_t half = pos >> 7;
        const uint32_t in128 = pos & 127u;
        const uint32_t j = in128 >> 5;
        const uint32_t l = in128 & 31u;
        const uint8_t qb = blk->qs[half * 32u + l];
        const uint32_t mbit = 1u << (half * 4u + j);
        const int qv = (int)((qb >> (2u * j)) & 3u) - ((blk->hmask[l] & mbit) ? 0 : 4);
        const uint32_t sc_idx = half * 8u + j * 2u + (l >> 4);
        rw.v[i] = d * (float)(scales[sc_idx] - 32) * (float)qv;
    }
}

template <int WT>
__device__ __forceinline__ void tpg_store_w(uint8_t *ws_stage, int row, int c, const RawW<WT> &rw);

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_F32>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_F32> &rw) {
    uint4 pack;
    pack.x = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[0]), tpg_clamp_half(rw.v[1])));
    pack.y = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[2]), tpg_clamp_half(rw.v[3])));
    pack.z = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[4]), tpg_clamp_half(rw.v[5])));
    pack.w = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[6]), tpg_clamp_half(rw.v[7])));
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_BF16>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_BF16> &rw) {
    uint4 pack;
    uint32_t *out = &pack.x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f0 = __uint_as_float(rw.v[i] << 16);
        const float f1 = __uint_as_float(rw.v[i] & 0xffff0000u);
        out[i] = tpg_h2u(__halves2half2(tpg_clamp_half(f0), tpg_clamp_half(f1)));
    }
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_Q8_0>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_Q8_0> &rw) {
    const float d = tpg_h16_to_f32(rw.d);
    uint4 pack;
    pack.x = tpg_pack_h2((float)(int8_t)(rw.q0 & 0xFFu) * d,         (float)(int8_t)((rw.q0 >> 8) & 0xFFu) * d);
    pack.y = tpg_pack_h2((float)(int8_t)((rw.q0 >> 16) & 0xFFu) * d, (float)(int8_t)(rw.q0 >> 24) * d);
    pack.z = tpg_pack_h2((float)(int8_t)(rw.q1 & 0xFFu) * d,         (float)(int8_t)((rw.q1 >> 8) & 0xFFu) * d);
    pack.w = tpg_pack_h2((float)(int8_t)((rw.q1 >> 16) & 0xFFu) * d, (float)(int8_t)(rw.q1 >> 24) * d);
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_Q4_K>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_Q4_K> &rw) {
    const float d    = tpg_h16_to_f32((uint16_t)(rw.dm & 0xFFFFu));
    const float dmin = tpg_h16_to_f32((uint16_t)(rw.dm >> 16));
    uint32_t sc, m;
    tpg_get_scale_min_k4(rw.g, rw.s0, rw.s1, rw.s2, sc, m);
    const float ds = d * (float)sc;
    const float ms = dmin * (float)m;
    const uint32_t sh = (rw.g & 1u) ? 4u : 0u;
    const uint32_t w0 = (rw.q0 >> sh) & 0x0F0F0F0Fu;
    const uint32_t w1 = (rw.q1 >> sh) & 0x0F0F0F0Fu;
    uint4 pack;
    pack.x = tpg_pack_h2(fmaf(ds, (float)(w0 & 0xFu), -ms),         fmaf(ds, (float)((w0 >> 8) & 0xFu), -ms));
    pack.y = tpg_pack_h2(fmaf(ds, (float)((w0 >> 16) & 0xFu), -ms), fmaf(ds, (float)((w0 >> 24) & 0xFu), -ms));
    pack.z = tpg_pack_h2(fmaf(ds, (float)(w1 & 0xFu), -ms),         fmaf(ds, (float)((w1 >> 8) & 0xFu), -ms));
    pack.w = tpg_pack_h2(fmaf(ds, (float)((w1 >> 16) & 0xFu), -ms), fmaf(ds, (float)((w1 >> 24) & 0xFu), -ms));
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_Q5_K>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_Q5_K> &rw) {
    const float d    = tpg_h16_to_f32((uint16_t)(rw.dm & 0xFFFFu));
    const float dmin = tpg_h16_to_f32((uint16_t)(rw.dm >> 16));
    uint32_t sc, m;
    tpg_get_scale_min_k4(rw.g, rw.s0, rw.s1, rw.s2, sc, m);
    const float ds = d * (float)sc;
    const float ms = dmin * (float)m;
    const uint32_t sh = (rw.g & 1u) ? 4u : 0u;
    // 4-bit low nibble plus the 5th high bit (bit g of each qh byte, placed at
    // bit 4 of the same byte) -> 5-bit unsigned quant in bits 0..4.
    const uint32_t hb0 = ((rw.h0 >> rw.g) & 0x01010101u) << 4;
    const uint32_t hb1 = ((rw.h1 >> rw.g) & 0x01010101u) << 4;
    const uint32_t w0 = ((rw.q0 >> sh) & 0x0F0F0F0Fu) | hb0;
    const uint32_t w1 = ((rw.q1 >> sh) & 0x0F0F0F0Fu) | hb1;
    uint4 pack;
    pack.x = tpg_pack_h2(fmaf(ds, (float)(w0 & 0x1Fu), -ms),         fmaf(ds, (float)((w0 >> 8) & 0x1Fu), -ms));
    pack.y = tpg_pack_h2(fmaf(ds, (float)((w0 >> 16) & 0x1Fu), -ms), fmaf(ds, (float)((w0 >> 24) & 0x1Fu), -ms));
    pack.z = tpg_pack_h2(fmaf(ds, (float)(w1 & 0x1Fu), -ms),         fmaf(ds, (float)((w1 >> 8) & 0x1Fu), -ms));
    pack.w = tpg_pack_h2(fmaf(ds, (float)((w1 >> 16) & 0x1Fu), -ms), fmaf(ds, (float)((w1 >> 24) & 0x1Fu), -ms));
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_Q6_K>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_Q6_K> &rw) {
    const float ds = tpg_h16_to_f32(rw.d) * (float)rw.sc;
    const uint32_t ql_sh = rw.ql_sh;
    const uint32_t qh_sh = rw.qh_sh;
    const uint32_t l0 = (rw.ql0 >> ql_sh) & 0x0F0F0F0Fu;
    const uint32_t l1 = (rw.ql1 >> ql_sh) & 0x0F0F0F0Fu;
    const uint32_t h0 = ((rw.qh0 >> qh_sh) & 0x03030303u) << 4;
    const uint32_t h1 = ((rw.qh1 >> qh_sh) & 0x03030303u) << 4;
    const uint32_t q0 = l0 | h0;
    const uint32_t q1 = l1 | h1;
    uint4 pack;
    pack.x = tpg_pack_h2((float)((int)(q0 & 0x3Fu) - 32) * ds,         (float)((int)((q0 >> 8) & 0x3Fu) - 32) * ds);
    pack.y = tpg_pack_h2((float)((int)((q0 >> 16) & 0x3Fu) - 32) * ds, (float)((int)((q0 >> 24) & 0x3Fu) - 32) * ds);
    pack.z = tpg_pack_h2((float)((int)(q1 & 0x3Fu) - 32) * ds,         (float)((int)((q1 >> 8) & 0x3Fu) - 32) * ds);
    pack.w = tpg_pack_h2((float)((int)((q1 >> 16) & 0x3Fu) - 32) * ds, (float)((int)((q1 >> 24) & 0x3Fu) - 32) * ds);
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_NVFP4>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_NVFP4> &rw) {
    const float sc = tpg_ue4m3_x32768(rw.d);
    const uint32_t sh = rw.hi ? 4u : 0u;
    const uint32_t w0 = (rw.q0 >> sh) & 0x0F0F0F0Fu;
    const uint32_t w1 = (rw.q1 >> sh) & 0x0F0F0F0Fu;
    uint4 pack;
    pack.x = tpg_pack_h2(tpg_e2m1_val14(w0 & 0xFu) * sc,         tpg_e2m1_val14((w0 >> 8) & 0xFu) * sc);
    pack.y = tpg_pack_h2(tpg_e2m1_val14((w0 >> 16) & 0xFu) * sc, tpg_e2m1_val14((w0 >> 24) & 0xFu) * sc);
    pack.z = tpg_pack_h2(tpg_e2m1_val14(w1 & 0xFu) * sc,         tpg_e2m1_val14((w1 >> 8) & 0xFu) * sc);
    pack.w = tpg_pack_h2(tpg_e2m1_val14((w1 >> 16) & 0xFu) * sc, tpg_e2m1_val14((w1 >> 24) & 0xFu) * sc);
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_Q2_0>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_Q2_0> &rw) {
    uint4 pack;
    pack.x = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[0]), tpg_clamp_half(rw.v[1])));
    pack.y = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[2]), tpg_clamp_half(rw.v[3])));
    pack.z = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[4]), tpg_clamp_half(rw.v[5])));
    pack.w = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[6]), tpg_clamp_half(rw.v[7])));
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_Q2_K>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_Q2_K> &rw) {
    uint4 pack;
    pack.x = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[0]), tpg_clamp_half(rw.v[1])));
    pack.y = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[2]), tpg_clamp_half(rw.v[3])));
    pack.z = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[4]), tpg_clamp_half(rw.v[5])));
    pack.w = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[6]), tpg_clamp_half(rw.v[7])));
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

template <>
__device__ __forceinline__ void tpg_store_w<GGML_TYPE_Q3_K>(
        uint8_t *ws_stage, int row, int c, const RawW<GGML_TYPE_Q3_K> &rw) {
    uint4 pack;
    pack.x = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[0]), tpg_clamp_half(rw.v[1])));
    pack.y = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[2]), tpg_clamp_half(rw.v[3])));
    pack.z = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[4]), tpg_clamp_half(rw.v[5])));
    pack.w = tpg_h2u(__halves2half2(tpg_clamp_half(rw.v[6]), tpg_clamp_half(rw.v[7])));
    *reinterpret_cast<uint4 *>(ws_stage + tpg_swz(row, c)) = pack;
}

// ----------------------------------------------------------------------------
// Dense GEMM kernel: BM in {64, 128}, BN = 64, BK = 32, 256 threads (8 warps)
//   BM =  64 -> WR=2 (32 rows/warp), WC=4 (16 cols/warp): acc[2][2][4]
//   BM = 128 -> WR=4 (32 rows/warp), WC=2 (32 cols/warp): acc[2][4][4]
// ----------------------------------------------------------------------------
template <int WT, int BM>
__launch_bounds__(256, 2)
__global__ void tpg_dense_kernel(
        const uint8_t * __restrict__ d_w,
        const float   * __restrict__ d_x,
        float         * __restrict__ d_y,
        int S, int in_dim, int out_dim, size_t w_row_bytes, int add_to_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WR = BM / 32; // 2 or 4
    constexpr int WC = 8 / WR;  // 4 or 2
    constexpr int NJ = (WC == 4) ? 2 : 4;
    constexpr int NX = BM / 64; // 1 or 2
    constexpr int XB = BM * TPG_BK * 2;
    constexpr int WB = TPG_BN * TPG_BK * 2;

    __shared__ __align__(128) uint8_t smem[2 * (XB + WB)];
    uint8_t *xs_mem = smem;
    uint8_t *ws_mem = smem + 2 * XB;
    const unsigned xs0 = static_cast<unsigned>(__cvta_generic_to_shared(xs_mem));
    const unsigned ws0 = static_cast<unsigned>(__cvta_generic_to_shared(ws_mem));

    const int m0 = (int)blockIdx.y * BM;
    const int n0 = (int)blockIdx.x * TPG_BN;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int wr = warp % WR;
    const int wc = warp / WR;
    const int wn_off = wc * (NJ * 8);

    const int xr = t >> 2; // 0..63
    const int xc = t & 3;  // 0..3
    const int n_row = n0 + xr;
    const bool w_valid = n_row < out_dim;
    const uint8_t * __restrict__ w_ptr = w_valid ? (d_w + (size_t)n_row * w_row_bytes) : d_w;

    const float *x_ptrs[NX];
    bool x_valid[NX];
    #pragma unroll
    for (int q = 0; q < NX; ++q) {
        const int gr = m0 + xr + 64 * q;
        x_valid[q] = (gr < S);
        x_ptrs[q] = x_valid[q] ? (d_x + (size_t)gr * in_dim) : d_x;
    }

    float acc[2][NJ][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < NJ; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int n_ksteps = (in_dim + TPG_BK - 1) / TPG_BK;
    RawX rx[NX];
    RawW<WT> rw;

    // Prologue: step 0
    #pragma unroll
    for (int q = 0; q < NX; ++q) {
        tpg_fetch_x(rx[q], x_ptrs[q], x_valid[q], xc * 8, in_dim);
    }
    tpg_fetch_w<WT>(rw, w_ptr, w_valid, xc * 8, in_dim);
    #pragma unroll
    for (int q = 0; q < NX; ++q) {
        tpg_store_x(xs_mem, xr + 64 * q, xc, rx[q]);
    }
    tpg_store_w<WT>(ws_mem, xr, xc, rw);
    __syncthreads();

    const int ar = lane & 15, ac = lane >> 4;
    const int bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;

    for (int k = 0; k < n_ksteps; ++k) {
        const int cur = k & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (k + 1 < n_ksteps);
        const int k_next = (k + 1) * TPG_BK + xc * 8;

        if (has_next) {
            #pragma unroll
            for (int q = 0; q < NX; ++q) {
                tpg_fetch_x(rx[q], x_ptrs[q], x_valid[q], k_next, in_dim);
            }
            tpg_fetch_w<WT>(rw, w_ptr, w_valid, k_next, in_dim);
        }

        const unsigned xb = xs0 + (unsigned)(cur * XB);
        const unsigned wb = ws0 + (unsigned)(cur * WB);

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a[2][4];
            uint32_t b[NJ / 2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                tpg_ldm4(a[i], xb + tpg_swz(wr * 32 + i * 16 + ar, kk * 2 + ac));
            }
            #pragma unroll
            for (int jp = 0; jp < NJ / 2; ++jp) {
                tpg_ldm4(b[jp], wb + tpg_swz(wn_off + jp * 16 + bn, kk * 2 + bc));
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    tpg_mma(acc[i][j], a[i], b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                }
            }
        }

        if (has_next) {
            #pragma unroll
            for (int q = 0; q < NX; ++q) {
                tpg_store_x(xs_mem + nxt * XB, xr + 64 * q, xc, rx[q]);
            }
            tpg_store_w<WT>(ws_mem + nxt * WB, xr, xc, rw);
            __syncthreads();
        }
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int c = n0 + wn_off + j * 8 + tig * 2;
            if (c >= out_dim) continue;
            #pragma unroll
            for (int e = 0; e < 4; e += 2) {
                const int r = m0 + wr * 32 + i * 16 + g + (e < 2 ? 0 : 8);
                if (r >= S) continue;
                float *yr = d_y + (size_t)r * out_dim + c;
                if (add_to_y) {
                    yr[0] += acc[i][j][e];
                    if (c + 1 < out_dim) yr[1] += acc[i][j][e + 1];
                } else {
                    if (c + 1 < out_dim && (reinterpret_cast<uintptr_t>(yr) & 7u) == 0u) {
                        *reinterpret_cast<float2 *>(yr) = make_float2(acc[i][j][e], acc[i][j][e + 1]);
                    } else {
                        yr[0] = acc[i][j][e];
                        if (c + 1 < out_dim) yr[1] = acc[i][j][e + 1];
                    }
                }
            }
        }
    }
#else
    (void)d_w; (void)d_x; (void)d_y; (void)S; (void)in_dim; (void)out_dim; (void)w_row_bytes; (void)add_to_y;
#endif
}

// ----------------------------------------------------------------------------
// Grouped MoE Gate + Up + Activation kernel (BM = 64, BN = 64, BK = 32)
//   blockIdx.x = n_tile (0 .. ceil(ffn_dim / 64) - 1)
//   blockIdx.y = expert index e (0 .. n_active_exps - 1)
//   blockIdx.z = m_tile stride index
// ----------------------------------------------------------------------------
template <int WT, int ACT_MODE>
__launch_bounds__(256, 2)
__global__ void tpg_moe_gu_kernel(
        int                  fused_gu,
        float                act_beta,
        float                act_linear_beta,
        const void *const * __restrict__ d_w_gate,
        const void *const * __restrict__ d_w_up,
        const float       * __restrict__ d_scale_gu,
        const int         * __restrict__ d_exp_offs,
        const int         * __restrict__ d_tok_idx,
        const float       * __restrict__ d_x,
        float             * __restrict__ d_act,
        int in_dim, int ffn_dim, size_t w_row_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int XB = BM * TPG_BK * 2;     // 4096 B
    constexpr int WB = TPG_BN * TPG_BK * 2; // 4096 B

    __shared__ __align__(128) uint8_t smem[2 * (XB + 2 * WB)];
    __shared__ int s_tok[BM];
    uint8_t *xs_mem  = smem;
    uint8_t *wgs_mem = smem + 2 * XB;
    uint8_t *wus_mem = wgs_mem + 2 * WB;
    const unsigned xs0  = static_cast<unsigned>(__cvta_generic_to_shared(xs_mem));
    const unsigned wgs0 = static_cast<unsigned>(__cvta_generic_to_shared(wgs_mem));
    const unsigned wus0 = static_cast<unsigned>(__cvta_generic_to_shared(wus_mem));

    const int e = (int)blockIdx.y;
    const int p_start = d_exp_offs[e];
    const int p_end   = d_exp_offs[e + 1];
    if (p_start + (int)blockIdx.z * BM >= p_end) return;

    const int n0 = (int)blockIdx.x * TPG_BN;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int wr = warp & 1;   // 2 warps along M (32 rows/warp)
    const int wc = warp >> 1;  // 4 warps along N (16 cols/warp)
    const int wn_off = wc * 16;

    const int xr = t >> 2; // 0..63
    const int xc = t & 3;  // 0..3
    const int n_row = n0 + xr;
    const bool w_valid = (n_row < ffn_dim);

    const uint8_t * __restrict__ wg_base = static_cast<const uint8_t *>(d_w_gate[e]);
    const uint8_t * __restrict__ wu_base = fused_gu
        ? (wg_base + (size_t)ffn_dim * w_row_bytes)
        : static_cast<const uint8_t *>(d_w_up[e]);
    const uint8_t * __restrict__ wg_ptr = w_valid ? (wg_base + (size_t)n_row * w_row_bytes) : wg_base;
    const uint8_t * __restrict__ wu_ptr = w_valid ? (wu_base + (size_t)n_row * w_row_bytes) : wu_base;
    const float sc_gu = d_scale_gu ? d_scale_gu[e] : 1.0f;

    const int n_ksteps = (in_dim + TPG_BK - 1) / TPG_BK;
    const int ar = lane & 15, ac = lane >> 4;
    const int bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int g = lane >> 2, tig = lane & 3;

    for (int p0 = p_start + (int)blockIdx.z * BM; p0 < p_end; p0 += (int)gridDim.z * BM) {
        if (t < BM) {
            const int p = p0 + t;
            s_tok[t] = (p < p_end) ? d_tok_idx[p] : -1;
        }
        __syncthreads();

        const int tok_r = s_tok[xr];
        const bool x_valid = (tok_r >= 0);
        const float * __restrict__ x_ptr = x_valid ? (d_x + (size_t)tok_r * in_dim) : d_x;

        float acc_g[2][2][4];
        float acc_u[2][2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc_g[i][j][q] = 0.0f;
                    acc_u[i][j][q] = 0.0f;
                }

        RawX rx;
        RawW<WT> rwg, rwu;

        // Prologue: step 0
        tpg_fetch_x(rx, x_ptr, x_valid, xc * 8, in_dim);
        tpg_fetch_w<WT>(rwg, wg_ptr, w_valid, xc * 8, in_dim);
        tpg_fetch_w<WT>(rwu, wu_ptr, w_valid, xc * 8, in_dim);
        tpg_store_x(xs_mem, xr, xc, rx);
        tpg_store_w<WT>(wgs_mem, xr, xc, rwg);
        tpg_store_w<WT>(wus_mem, xr, xc, rwu);
        __syncthreads();

        for (int k = 0; k < n_ksteps; ++k) {
            const int cur = k & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k + 1 < n_ksteps);
            const int k_next = (k + 1) * TPG_BK + xc * 8;

            if (has_next) {
                tpg_fetch_x(rx, x_ptr, x_valid, k_next, in_dim);
                tpg_fetch_w<WT>(rwg, wg_ptr, w_valid, k_next, in_dim);
                tpg_fetch_w<WT>(rwu, wu_ptr, w_valid, k_next, in_dim);
            }

            const unsigned xb  = xs0  + (unsigned)(cur * XB);
            const unsigned wgb = wgs0 + (unsigned)(cur * WB);
            const unsigned wub = wus0 + (unsigned)(cur * WB);

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a[2][4];
                uint32_t bg[4], bu[4];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    tpg_ldm4(a[i], xb + tpg_swz(wr * 32 + i * 16 + ar, kk * 2 + ac));
                }
                tpg_ldm4(bg, wgb + tpg_swz(wn_off + bn, kk * 2 + bc));
                tpg_ldm4(bu, wub + tpg_swz(wn_off + bn, kk * 2 + bc));
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        tpg_mma(acc_g[i][j], a[i], bg[2 * j], bg[2 * j + 1]);
                        tpg_mma(acc_u[i][j], a[i], bu[2 * j], bu[2 * j + 1]);
                    }
                }
            }

            if (has_next) {
                tpg_store_x(xs_mem  + nxt * XB, xr, xc, rx);
                tpg_store_w<WT>(wgs_mem + nxt * WB, xr, xc, rwg);
                tpg_store_w<WT>(wus_mem + nxt * WB, xr, xc, rwu);
                __syncthreads();
            }
        }

        // Epilogue: apply sc_gu + activation directly from registers into d_act[p, ffn_dim]
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = n0 + wn_off + j * 8 + tig * 2;
                if (c >= ffn_dim) continue;
                #pragma unroll
                for (int q = 0; q < 4; q += 2) {
                    const int r_loc = wr * 32 + i * 16 + g + (q < 2 ? 0 : 8);
                    const int p = p0 + r_loc;
                    if (p >= p_end) continue;

                    const float g0 = acc_g[i][j][q + 0] * sc_gu;
                    const float g1 = acc_g[i][j][q + 1] * sc_gu;
                    const float u0 = acc_u[i][j][q + 0] * sc_gu;
                    const float u1 = acc_u[i][j][q + 1] * sc_gu;

                    float out0, out1;
                    if constexpr (ACT_MODE == TUFF_MOE_ACT_SWIGLU) {
                        out0 = (g0 / (1.0f + expf(-g0))) * u0;
                        out1 = (g1 / (1.0f + expf(-g1))) * u1;
                    } else {
                        const float sig0 = 1.0f / (1.0f + expf(-g0));
                        const float sig1 = 1.0f / (1.0f + expf(-g1));
                        const float ag0 = (act_beta > 0.0f) ? (act_beta * tanhf(g0 / act_beta) * sig0) : (g0 * sig0);
                        const float ag1 = (act_beta > 0.0f) ? (act_beta * tanhf(g1 / act_beta) * sig1) : (g1 * sig1);
                        const float au0 = (act_linear_beta > 0.0f) ? (act_linear_beta * tanhf(u0 / act_linear_beta)) : u0;
                        const float au1 = (act_linear_beta > 0.0f) ? (act_linear_beta * tanhf(u1 / act_linear_beta)) : u1;
                        out0 = ag0 * au0;
                        out1 = ag1 * au1;
                    }

                    float *dst = d_act + (size_t)p * ffn_dim + c;
                    if (c + 1 < ffn_dim && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                        *reinterpret_cast<float2 *>(dst) = make_float2(out0, out1);
                    } else {
                        dst[0] = out0;
                        if (c + 1 < ffn_dim) dst[1] = out1;
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)fused_gu; (void)act_beta; (void)act_linear_beta;
    (void)d_w_gate; (void)d_w_up; (void)d_scale_gu; (void)d_exp_offs; (void)d_tok_idx;
    (void)d_x; (void)d_act; (void)in_dim; (void)ffn_dim; (void)w_row_bytes;
#endif
}

// ----------------------------------------------------------------------------
// Grouped MoE Down + Weighted Scatter-Add kernel (BM = 64, BN = 64, BK = 32)
//   blockIdx.x = n_tile (0 .. ceil(out_dim / 64) - 1)
//   blockIdx.y = expert index e (0 .. n_active_exps - 1)
//   blockIdx.z = m_tile stride index
// ----------------------------------------------------------------------------
template <int WT>
__launch_bounds__(256, 2)
__global__ void tpg_moe_down_kernel(
        const void *const * __restrict__ d_w_down,
        const float       * __restrict__ d_scale_down,
        const int         * __restrict__ d_exp_offs,
        const int         * __restrict__ d_tok_idx,
        const float       * __restrict__ d_pair_w,
        const float       * __restrict__ d_act,
        float             * __restrict__ d_out,
        int ffn_dim, int out_dim, size_t w_row_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int XB = BM * TPG_BK * 2;     // 4096 B
    constexpr int WB = TPG_BN * TPG_BK * 2; // 4096 B

    __shared__ __align__(128) uint8_t smem[2 * (XB + WB)];
    __shared__ int   s_tok[BM];
    __shared__ float s_pw[BM];
    uint8_t *xs_mem = smem;
    uint8_t *ws_mem = smem + 2 * XB;
    const unsigned xs0 = static_cast<unsigned>(__cvta_generic_to_shared(xs_mem));
    const unsigned ws0 = static_cast<unsigned>(__cvta_generic_to_shared(ws_mem));

    const int e = (int)blockIdx.y;
    const int p_start = d_exp_offs[e];
    const int p_end   = d_exp_offs[e + 1];
    if (p_start + (int)blockIdx.z * BM >= p_end) return;

    const int n0 = (int)blockIdx.x * TPG_BN;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int wr = warp & 1;   // 2 warps along M (32 rows/warp)
    const int wc = warp >> 1;  // 4 warps along N (16 cols/warp)
    const int wn_off = wc * 16;

    const int xr = t >> 2; // 0..63
    const int xc = t & 3;  // 0..3
    const int n_row = n0 + xr;
    const bool w_valid = (n_row < out_dim);

    const uint8_t * __restrict__ w_base = static_cast<const uint8_t *>(d_w_down[e]);
    const uint8_t * __restrict__ w_ptr  = w_valid ? (w_base + (size_t)n_row * w_row_bytes) : w_base;
    const float sc_down = d_scale_down ? d_scale_down[e] : 1.0f;

    const int n_ksteps = (ffn_dim + TPG_BK - 1) / TPG_BK;
    const int ar = lane & 15, ac = lane >> 4;
    const int bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int g = lane >> 2, tig = lane & 3;

    for (int p0 = p_start + (int)blockIdx.z * BM; p0 < p_end; p0 += (int)gridDim.z * BM) {
        if (t < BM) {
            const int p = p0 + t;
            if (p < p_end) {
                s_tok[t] = d_tok_idx[p];
                s_pw[t]  = (d_pair_w ? d_pair_w[p] : 1.0f) * sc_down;
            } else {
                s_tok[t] = -1;
                s_pw[t]  = 0.0f;
            }
        }
        __syncthreads();

        const int p_xr = p0 + xr;
        const bool x_valid = (p_xr < p_end);
        const float * __restrict__ x_ptr = x_valid ? (d_act + (size_t)p_xr * ffn_dim) : d_act;

        float acc[2][2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

        RawX rx;
        RawW<WT> rw;

        // Prologue: step 0
        tpg_fetch_x(rx, x_ptr, x_valid, xc * 8, ffn_dim);
        tpg_fetch_w<WT>(rw, w_ptr, w_valid, xc * 8, ffn_dim);
        tpg_store_x(xs_mem, xr, xc, rx);
        tpg_store_w<WT>(ws_mem, xr, xc, rw);
        __syncthreads();

        for (int k = 0; k < n_ksteps; ++k) {
            const int cur = k & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k + 1 < n_ksteps);
            const int k_next = (k + 1) * TPG_BK + xc * 8;

            if (has_next) {
                tpg_fetch_x(rx, x_ptr, x_valid, k_next, ffn_dim);
                tpg_fetch_w<WT>(rw, w_ptr, w_valid, k_next, ffn_dim);
            }

            const unsigned xb = xs0 + (unsigned)(cur * XB);
            const unsigned wb = ws0 + (unsigned)(cur * WB);

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a[2][4];
                uint32_t b[4];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    tpg_ldm4(a[i], xb + tpg_swz(wr * 32 + i * 16 + ar, kk * 2 + ac));
                }
                tpg_ldm4(b, wb + tpg_swz(wn_off + bn, kk * 2 + bc));
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        tpg_mma(acc[i][j], a[i], b[2 * j], b[2 * j + 1]);
                    }
                }
            }

            if (has_next) {
                tpg_store_x(xs_mem + nxt * XB, xr, xc, rx);
                tpg_store_w<WT>(ws_mem + nxt * WB, xr, xc, rw);
                __syncthreads();
            }
        }

        // Epilogue: weighted scatter-add into d_out[tok, out_dim]
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = n0 + wn_off + j * 8 + tig * 2;
                if (c >= out_dim) continue;
                #pragma unroll
                for (int q = 0; q < 4; q += 2) {
                    const int r_loc = wr * 32 + i * 16 + g + (q < 2 ? 0 : 8);
                    const int tok = s_tok[r_loc];
                    if (tok < 0) continue;
                    const float pw = s_pw[r_loc];
                    const float v0 = acc[i][j][q + 0] * pw;
                    const float v1 = acc[i][j][q + 1] * pw;
                    float *dst = d_out + (size_t)tok * out_dim + c;
                    atomicAdd(dst + 0, v0);
                    if (c + 1 < out_dim) atomicAdd(dst + 1, v1);
                }
            }
        }
        __syncthreads();
    }
#else
    (void)d_w_down; (void)d_scale_down; (void)d_exp_offs; (void)d_tok_idx;
    (void)d_pair_w; (void)d_act; (void)d_out; (void)ffn_dim; (void)out_dim; (void)w_row_bytes;
#endif
}

// ----------------------------------------------------------------------------
// Validation & dispatch helpers
// ----------------------------------------------------------------------------
static inline void tpg_validate_type_and_k(int w_type, int in_dim, const char *fn) {
    switch (w_type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
            return;
        case GGML_TYPE_Q8_0:
            if (in_dim % QK8_0 != 0) {
                fprintf(stderr, "[tuff_prefill_gemm] %s: Q8_0 in_dim=%d not divisible by 32\n", fn, in_dim);
                abort();
            }
            return;
        case GGML_TYPE_NVFP4:
            if (in_dim % QK_NVFP4 != 0) {
                fprintf(stderr, "[tuff_prefill_gemm] %s: NVFP4 in_dim=%d not divisible by 64\n", fn, in_dim);
                abort();
            }
            return;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
            if (in_dim % QK_K != 0) {
                fprintf(stderr, "[tuff_prefill_gemm] %s: K-quant type=%d in_dim=%d not divisible by 256\n",
                        fn, w_type, in_dim);
                abort();
            }
            return;
        case GGML_TYPE_Q2_0:
            if (in_dim % QK2_0 != 0) {
                fprintf(stderr, "[tuff_prefill_gemm] %s: Q2_0 in_dim=%d not divisible by 64\n", fn, in_dim);
                abort();
            }
            return;
        default:
            fprintf(stderr, "[tuff_prefill_gemm] %s: unsupported w_type=%d\n", fn, w_type);
            abort();
    }
}

static inline int tpg_choose_grid_z(int n_active_exps, int n_tiles_x) {
    const int base_blocks = n_active_exps * n_tiles_x;
    if (base_blocks <= 0) return 1;
    int z = (160 + base_blocks - 1) / base_blocks;
    if (z < 2) z = 2;
    if (z > 16) z = 16;
    return z;
}

} // namespace

// ============================================================================
// Public C API
// ============================================================================

extern "C" void tuff_prefill_gemm_dense(
        int          w_type,
        const void  *d_w,
        const float *d_x,
        float       *d_y,
        int          S,
        int          in_dim,
        int          out_dim,
        int          add_to_y,
        cudaStream_t stream) {
    if (S <= 0 || in_dim <= 0 || out_dim <= 0) return;
    tpg_validate_type_and_k(w_type, in_dim, "tuff_prefill_gemm_dense");
    const size_t row_bytes = tpg_row_bytes(w_type, in_dim);
    const uint8_t *w_u8 = static_cast<const uint8_t *>(d_w);

    const int bm = (S > 64) ? 128 : 64;
    const dim3 grid((unsigned)((out_dim + TPG_BN - 1) / TPG_BN), (unsigned)((S + bm - 1) / bm), 1);
    const dim3 block(256, 1, 1);

    #define LAUNCH_DENSE(WT_) do { \
        if (bm == 128) { \
            tpg_dense_kernel<WT_, 128><<<grid, block, 0, stream>>>(w_u8, d_x, d_y, S, in_dim, out_dim, row_bytes, add_to_y); \
        } else { \
            tpg_dense_kernel<WT_, 64><<<grid, block, 0, stream>>>(w_u8, d_x, d_y, S, in_dim, out_dim, row_bytes, add_to_y); \
        } \
    } while (0)

    switch (w_type) {
        case GGML_TYPE_F32:   LAUNCH_DENSE(GGML_TYPE_F32);   break;
        case GGML_TYPE_Q8_0:  LAUNCH_DENSE(GGML_TYPE_Q8_0);  break;
        case GGML_TYPE_Q4_K:  LAUNCH_DENSE(GGML_TYPE_Q4_K);  break;
        case GGML_TYPE_Q5_K:  LAUNCH_DENSE(GGML_TYPE_Q5_K);  break;
        case GGML_TYPE_Q6_K:  LAUNCH_DENSE(GGML_TYPE_Q6_K);  break;
        case GGML_TYPE_Q2_0:  LAUNCH_DENSE(GGML_TYPE_Q2_0);  break;
        case GGML_TYPE_Q2_K:  LAUNCH_DENSE(GGML_TYPE_Q2_K);  break;
        case GGML_TYPE_Q3_K:  LAUNCH_DENSE(GGML_TYPE_Q3_K);  break;
        case GGML_TYPE_BF16:  LAUNCH_DENSE(GGML_TYPE_BF16);  break;
        case GGML_TYPE_NVFP4: LAUNCH_DENSE(GGML_TYPE_NVFP4); break;
        default: break;
    }
    #undef LAUNCH_DENSE
    CUDA_CHECK_LAST();
}

extern "C" void tuff_prefill_gemm_moe_gu(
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
        cudaStream_t        stream) {
    if (n_active_exps <= 0 || in_dim <= 0 || ffn_dim <= 0) return;
    tpg_validate_type_and_k(w_type, in_dim, "tuff_prefill_gemm_moe_gu");
    const size_t row_bytes = tpg_row_bytes(w_type, in_dim);

    const int nx = (ffn_dim + TPG_BN - 1) / TPG_BN;
    const int nz = tpg_choose_grid_z(n_active_exps, nx);
    const dim3 grid((unsigned)nx, (unsigned)n_active_exps, (unsigned)nz);
    const dim3 block(256, 1, 1);

    #define LAUNCH_GU(WT_, ACT_) \
        tpg_moe_gu_kernel<WT_, ACT_><<<grid, block, 0, stream>>>( \
            fused_gu, act_beta, act_linear_beta, \
            d_w_gate, d_w_up, d_scale_gu, d_exp_offs, d_tok_idx, \
            d_x, d_act, in_dim, ffn_dim, row_bytes)

    if (act_mode == TUFF_MOE_ACT_SWIGLU) {
        switch (w_type) {
            case GGML_TYPE_F32:   LAUNCH_GU(GGML_TYPE_F32,   TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_Q8_0:  LAUNCH_GU(GGML_TYPE_Q8_0,  TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_Q4_K:  LAUNCH_GU(GGML_TYPE_Q4_K,  TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_Q5_K:  LAUNCH_GU(GGML_TYPE_Q5_K,  TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_Q6_K:  LAUNCH_GU(GGML_TYPE_Q6_K,  TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_Q2_0:  LAUNCH_GU(GGML_TYPE_Q2_0,  TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_Q2_K:  LAUNCH_GU(GGML_TYPE_Q2_K,  TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_Q3_K:  LAUNCH_GU(GGML_TYPE_Q3_K,  TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_BF16:  LAUNCH_GU(GGML_TYPE_BF16,  TUFF_MOE_ACT_SWIGLU); break;
            case GGML_TYPE_NVFP4: LAUNCH_GU(GGML_TYPE_NVFP4, TUFF_MOE_ACT_SWIGLU); break;
            default: break;
        }
    } else if (act_mode == TUFF_MOE_ACT_SITU) {
        switch (w_type) {
            case GGML_TYPE_F32:   LAUNCH_GU(GGML_TYPE_F32,   TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_Q8_0:  LAUNCH_GU(GGML_TYPE_Q8_0,  TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_Q4_K:  LAUNCH_GU(GGML_TYPE_Q4_K,  TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_Q5_K:  LAUNCH_GU(GGML_TYPE_Q5_K,  TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_Q6_K:  LAUNCH_GU(GGML_TYPE_Q6_K,  TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_Q2_0:  LAUNCH_GU(GGML_TYPE_Q2_0,  TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_Q2_K:  LAUNCH_GU(GGML_TYPE_Q2_K,  TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_Q3_K:  LAUNCH_GU(GGML_TYPE_Q3_K,  TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_BF16:  LAUNCH_GU(GGML_TYPE_BF16,  TUFF_MOE_ACT_SITU); break;
            case GGML_TYPE_NVFP4: LAUNCH_GU(GGML_TYPE_NVFP4, TUFF_MOE_ACT_SITU); break;
            default: break;
        }
    } else {
        fprintf(stderr, "[tuff_prefill_gemm] tuff_prefill_gemm_moe_gu: unsupported act_mode=%d\n", (int)act_mode);
        abort();
    }
    #undef LAUNCH_GU
    CUDA_CHECK_LAST();
}

extern "C" void tuff_prefill_gemm_moe_down(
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
        cudaStream_t        stream) {
    if (n_active_exps <= 0 || ffn_dim <= 0 || out_dim <= 0) return;
    tpg_validate_type_and_k(w_type, ffn_dim, "tuff_prefill_gemm_moe_down");
    const size_t row_bytes = tpg_row_bytes(w_type, ffn_dim);

    const int nx = (out_dim + TPG_BN - 1) / TPG_BN;
    const int nz = tpg_choose_grid_z(n_active_exps, nx);
    const dim3 grid((unsigned)nx, (unsigned)n_active_exps, (unsigned)nz);
    const dim3 block(256, 1, 1);

    #define LAUNCH_DOWN(WT_) \
        tpg_moe_down_kernel<WT_><<<grid, block, 0, stream>>>( \
            d_w_down, d_scale_down, d_exp_offs, d_tok_idx, d_pair_w, d_act, d_out, ffn_dim, out_dim, row_bytes)

    switch (w_type) {
        case GGML_TYPE_F32:   LAUNCH_DOWN(GGML_TYPE_F32);   break;
        case GGML_TYPE_Q8_0:  LAUNCH_DOWN(GGML_TYPE_Q8_0);  break;
        case GGML_TYPE_Q4_K:  LAUNCH_DOWN(GGML_TYPE_Q4_K);  break;
        case GGML_TYPE_Q5_K:  LAUNCH_DOWN(GGML_TYPE_Q5_K);  break;
        case GGML_TYPE_Q6_K:  LAUNCH_DOWN(GGML_TYPE_Q6_K);  break;
        case GGML_TYPE_Q2_0:  LAUNCH_DOWN(GGML_TYPE_Q2_0);  break;
        case GGML_TYPE_Q2_K:  LAUNCH_DOWN(GGML_TYPE_Q2_K);  break;
        case GGML_TYPE_Q3_K:  LAUNCH_DOWN(GGML_TYPE_Q3_K);  break;
        case GGML_TYPE_BF16:  LAUNCH_DOWN(GGML_TYPE_BF16);  break;
        case GGML_TYPE_NVFP4: LAUNCH_DOWN(GGML_TYPE_NVFP4); break;
        default: break;
    }
    #undef LAUNCH_DOWN
    CUDA_CHECK_LAST();
}
