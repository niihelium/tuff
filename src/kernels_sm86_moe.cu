#include "kernels_sm86_moe.cuh"
#include "core/ops/mma.cuh"
#include "core/ops/moe_sm86.cuh"
#include "core/runtime/env_flags.hpp"
#include "iq_device_tables.cuh"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace leanlab {

static_assert(ops::moe_spec_supported(qwen4_moe_spec()),
              "compiled sm_86 MoE kernels must match the active MoESpec");

namespace {

static constexpr int kWarp    = 32;
static constexpr int kWarps   = 4;
static constexpr int kQK_K    = 256;
static constexpr int kQK2_0   = 64;
static constexpr int kQ8Blk   = 32;

static constexpr int kGuQ3Blk = Q4_N_EMBD / kQK_K;    // 8
static constexpr int kDnQ3Blk = Q4_INTER  / kQK_K;    // 2
static constexpr int kGuQ20Blk = Q4_N_EMBD / kQK2_0;  // 32
static constexpr int kDnQ20Blk = Q4_INTER  / kQK2_0;  // 8
static constexpr int kGuQ8Row = Q4_N_EMBD / kQ8Blk;   // 64
static constexpr int kDnQ8Row = Q4_INTER  / kQ8Blk;   // 16
static constexpr int kQ8Rows  = kQ8Blk;               // 32 rows per Q8_1 block
static_assert(Q4_INTER % kQ8Rows == 0, "Q4_INTER must be divisible by 32");
static_assert(Q4_INTER / kQ8Rows == kDnQ8Row, "Q8_1 row block count mismatch");
static constexpr int kFusedWarps32 = 32;              // 1024 threads, 1 row/warp (Q3_K/Q2_K)
static constexpr int kFusedWarps16 = 16;              // 512 threads, 2 rows/warp (Q2_0/Q4_K/Q5_K)

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset, kWarp);
    }
    return v;
}

__device__ __forceinline__ float warp8_sum(float v) {
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset, kWarp);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset, kWarp));
    }
    return v;
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// (sel ? c : a) via a single LOP3: (a & ~sel) | (c & sel).
__device__ __forceinline__ uint32_t lop3_mux(uint32_t a, uint32_t sel, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xB8;" : "=r"(r) : "r"(a), "r"(sel), "r"(c));
    return r;
}

__device__ __forceinline__ uint4 ld_v4_u32(const uint4 *ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void q3k_unpack_4_lop3(uint32_t vl, uint32_t hm_w, int half,
                                                  int (&vi)[4]) {
    const uint32_t vh_neg = (~hm_w) >> (4 * half);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t h0 = (vh_neg >> j) & 0x01010101u;
        vi[j] = static_cast<int>(lop3_and_or(vl >> (2 * j), 0x03030303u, h0 * 0xFCu));
    }
}

__device__ __forceinline__ void q3k_extract_scales4(uint4 sc_vec, int half, int qhi,
                                                    int (&sc)[4]) {
    const uint32_t sc01 = half ? sc_vec.z : sc_vec.x;
    const uint32_t sc23 = half ? sc_vec.w : sc_vec.y;
    const int sh0 = qhi * 8;
    const int sh1 = sh0 + 16;
    sc[0] = static_cast<int>(static_cast<int8_t>((sc01 >> sh0) & 0xFFu));
    sc[1] = static_cast<int>(static_cast<int8_t>((sc01 >> sh1) & 0xFFu));
    sc[2] = static_cast<int>(static_cast<int8_t>((sc23 >> sh0) & 0xFFu));
    sc[3] = static_cast<int>(static_cast<int8_t>((sc23 >> sh1) & 0xFFu));
}

__device__ __forceinline__ void q2k_extract_sc_mn4(uint4 sc_vec, int half, int qhi,
                                                   int (&sc)[4], int (&mn)[4]) {
    const uint32_t sc01 = half ? sc_vec.z : sc_vec.x;
    const uint32_t sc23 = half ? sc_vec.w : sc_vec.y;
    const int sh0 = qhi * 8;
    const int sh1 = sh0 + 16;
    const uint32_t b0 = (sc01 >> sh0) & 0xFFu;
    const uint32_t b1 = (sc01 >> sh1) & 0xFFu;
    const uint32_t b2 = (sc23 >> sh0) & 0xFFu;
    const uint32_t b3 = (sc23 >> sh1) & 0xFFu;
    sc[0] = static_cast<int>(b0 & 0x0Fu); mn[0] = static_cast<int>(b0 >> 4);
    sc[1] = static_cast<int>(b1 & 0x0Fu); mn[1] = static_cast<int>(b1 >> 4);
    sc[2] = static_cast<int>(b2 & 0x0Fu); mn[2] = static_cast<int>(b2 >> 4);
    sc[3] = static_cast<int>(b3 & 0x0Fu); mn[3] = static_cast<int>(b3 >> 4);
}

// Unpack 1 byte of Q2_0 (4 × 2-bit values) -> packed signed int8x4 in {-1, 0, +1, +2}.
__device__ __forceinline__ int q20_unpack_byte_i8x4(uint32_t b) {
    const uint32_t u = (b & 0x03u)
                     | ((b << 6)  & 0x00000300u)
                     | ((b << 12) & 0x00030000u)
                     | ((b << 18) & 0x03000000u);
    return static_cast<int>(__vsub4(u, 0x01010101u));
}

__device__ __forceinline__ uint32_t qk_scale_byte(uint32_t s0, uint32_t s1, uint32_t s2, int idx) {
    const uint32_t w = (idx < 4) ? s0 : ((idx < 8) ? s1 : s2);
    return (w >> (8 * (idx & 3))) & 0xFFu;
}

__device__ __forceinline__ void q45k_get_scale_min(int is, uint32_t s0, uint32_t s1, uint32_t s2,
                                                   int &sc, int &mn) {
    if (is < 4) {
        sc = static_cast<int>(qk_scale_byte(s0, s1, s2, is) & 63u);
        mn = static_cast<int>(qk_scale_byte(s0, s1, s2, is + 4) & 63u);
    } else {
        const uint32_t hi = qk_scale_byte(s0, s1, s2, is + 4);
        const uint32_t a  = qk_scale_byte(s0, s1, s2, is - 4);
        const uint32_t b  = qk_scale_byte(s0, s1, s2, is);
        sc = static_cast<int>((hi & 0x0Fu) | ((a >> 6) << 4));
        mn = static_cast<int>((hi >> 4)    | ((b >> 6) << 4));
    }
}

__device__ __forceinline__ float2 half2_bits_to_float2(uint32_t bits) {
    const half2 h = *reinterpret_cast<const half2 *>(&bits);
    return __half22float2(h);
}

// -----------------------------------------------------------------------------
// IQ3_S / IQ4_XS / IQ4_NL helpers (planar SoA layout from tools/q4pack.py)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t iq_signs_off(uint32_t hm_off, uint32_t rows, uint32_t n_sb) {
    return (hm_off + rows * n_sb * 8u + 127u) & ~127u;
}

// 4-element IQ3_S grid word with per-element sign applied (signed int8 bytes).
__device__ __forceinline__ uint32_t iq3s_code_word(const uint32_t *__restrict__ s_grid,
                                                   uint8_t qs_byte, uint8_t qh_byte,
                                                   int qh_bit, uint8_t sign_byte) {
    const int idx = static_cast<int>(qs_byte) | (((qh_byte >> qh_bit) & 1u) << 8);
    const uint32_t grid = s_grid[idx];
    const uint32_t sbits = (static_cast<uint32_t>(sign_byte) >> ((qh_bit & 1) * 4)) & 0x0Fu;
    // Spread the 4 sign bits to byte lanes, then expand each bit to 0xFF/0x00.
    const uint32_t smask = ((sbits * 0x00204081u) & 0x01010101u) * 0xFFu;
    // Exact per-byte two's complement for 0..127 without cross-byte borrows:
    // (0x80 - v) ^ 0x80 == (-v) & 0xFF.
    const uint32_t neg = (0x80808080u - grid) ^ 0x80808080u;
    return lop3_mux(grid, smask, neg);
}

// Cooperative global -> shared staging of the 512-entry IQ3_S grid once per CTA.
template <int NTHREADS>
__device__ __forceinline__ void iq3s_load_shared(uint32_t *s_grid, int tid) {
    static_assert(512 % NTHREADS == 0, "IQ3_S grid load must divide 512 entries");
#pragma unroll
    for (int k = 0; k < 512 / NTHREADS; ++k) {
        const int i = tid + k * NTHREADS;
        s_grid[i] = __ldg(&kIq3sGridDev[i]);
    }
}

// 4 IQ4_NL values from a 4-byte qs word, taking low (hi=0) or high (hi=1) nibbles.
// Pure register LUT via __byte_perm (zero memory/constant loads).
template <int HI>
__device__ __forceinline__ uint32_t iq4_nibble_word(uint32_t qs4) {
    const uint32_t nib = HI ? ((qs4 >> 4) & 0x0F0F0F0Fu) : (qs4 & 0x0F0F0F0Fu);
    const uint32_t t = nib & 0x07070707u;
    const uint32_t x = (t | (t >> 4)) & 0x00FF00FFu;
    const uint32_t sel = (x | (x >> 8)) & 0x0000FFFFu;
    const uint32_t lo = __byte_perm(kIq4Lut0, kIq4Lut1, sel);
    const uint32_t hi = __byte_perm(kIq4Lut2, kIq4Lut3, sel);
    const uint32_t hm = ((nib >> 3) & 0x01010101u) * 0xFFu;
    return lop3_mux(lo, hm, hi);
}

// -----------------------------------------------------------------------------
// Q8_1 quantization kernels (1 warp per 32-element block)
// -----------------------------------------------------------------------------
__global__ void quant_q8_1_f32_kernel(const float *__restrict__ x,
                                      MoeQ81Block *__restrict__ dst,
                                      int n_blocks_per_tok, int T) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int blk = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || blk >= n_blocks_per_tok) return;

    const size_t out_idx = static_cast<size_t>(t) * n_blocks_per_tok + blk;
    const float v = x[out_idx * kQ8Blk + lane];
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);

    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));

    dst[out_idx].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst[out_idx].d = d;
        dst[out_idx].s = sum;
    }
}

// Masked quantization of d_act [n_uniq, T, Q4_INTER] -> d_act_q8 [n_uniq, T, 16]
__global__ void quant_act_q8_1_masked_kernel(const float *__restrict__ act,
                                             const uint32_t *__restrict__ tok_mask,
                                             MoeQ81Block *__restrict__ act_q8,
                                             int n_uniq, int T,
                                             const int *__restrict__ d_n_uniq = nullptr) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int blk = static_cast<int>(blockIdx.x) * kWarps + warp_id; // 0..15
    const int t = static_cast<int>(blockIdx.y);
    const int e = static_cast<int>(blockIdx.z);
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff || t >= T || blk >= kDnQ8Row) return;
    if (((tok_mask[e] >> t) & 1u) == 0u) return;

    const size_t row_idx = static_cast<size_t>(e) * T + t;
    const size_t q_idx = row_idx * kDnQ8Row + blk;
    const float v = act[q_idx * kQ8Blk + lane];
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);

    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));

    act_q8[q_idx].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        act_q8[q_idx].d = d;
        act_q8[q_idx].s = sum;
    }
}

// -----------------------------------------------------------------------------
// Fused Gate+Up + SiLU kernels (1 warp per intermediate row r, T in 1..8; SLICED=true handles T=5..Q4_MAX_VERIFY_T via shifted chunks of 8, or 4 with TUFF_WIDE_T=0)
// -----------------------------------------------------------------------------
template <int T>
__device__ __forceinline__ void moe_gu_q3k_row(
    const uint8_t *base, uint32_t mask,
    const MoeQ81Block *__restrict__ x_q8,
    uint32_t qs_off, uint32_t hm_off,
    uint32_t sc_off, uint32_t d_off,
    int lane, int r,
    float *__restrict__ row_out, int row_out_stride) {
    const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
    const uint4 *w_hm = reinterpret_cast<const uint4 *>(base + hm_off);
    const uint4 *w_sc = reinterpret_cast<const uint4 *>(base + sc_off);
    const half  *w_d  = reinterpret_cast<const half  *>(base + d_off);

    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;
    const int b = lane >> 2;
    const int sub = lane & 3;
    const int half_id = sub >> 1;
    const int qhi = sub & 1;

    const size_t g_blk = g_row * kGuQ3Blk + b;
    const size_t u_blk = u_row * kGuQ3Blk + b;

    const uint4 g_qs = ld_v4_u32(w_qs + g_row * 32 + lane);
    const uint4 g_hm = ld_v4_u32(w_hm + g_blk * 2 + qhi);
    const uint4 g_sc_vec = ld_v4_u32(w_sc + g_blk);
    const float g_d3 = __half2float(__ldg(w_d + g_blk));

    const uint4 u_qs = ld_v4_u32(w_qs + u_row * 32 + lane);
    const uint4 u_hm = ld_v4_u32(w_hm + u_blk * 2 + qhi);
    const uint4 u_sc_vec = ld_v4_u32(w_sc + u_blk);
    const float u_d3 = __half2float(__ldg(w_d + u_blk));

    int g_sc[4], u_sc[4];
    q3k_extract_scales4(g_sc_vec, half_id, qhi, g_sc);
    q3k_extract_scales4(u_sc_vec, half_id, qhi, u_sc);

    const uint32_t g_qs_arr[4] = {g_qs.x, g_qs.y, g_qs.z, g_qs.w};
    const uint32_t g_hm_arr[4] = {g_hm.x, g_hm.y, g_hm.z, g_hm.w};
    const uint32_t u_qs_arr[4] = {u_qs.x, u_qs.y, u_qs.z, u_qs.w};
    const uint32_t u_hm_arr[4] = {u_hm.x, u_hm.y, u_hm.z, u_hm.w};

    const MoeQ81Block *xe = x_q8 + b * 8 + half_id * 4;

    float g_acc[T], u_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        g_acc[t] = 0.0f;
        u_acc[t] = 0.0f;
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int lane4 = qhi * 4 + k;
        int g_vi[4], u_vi[4];
        q3k_unpack_4_lop3(g_qs_arr[k], g_hm_arr[k], half_id, g_vi);
        q3k_unpack_4_lop3(u_qs_arr[k], u_hm_arr[k], half_id, u_vi);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block *xb = xe + t * kGuQ8Row;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int act = reinterpret_cast<const int *>(xb[j].qs)[lane4];
                const float d8 = xb[j].d;
                g_acc[t] += d8 * static_cast<float>(__dp4a(g_vi[j], act, 0) * g_sc[j]);
                u_acc[t] += d8 * static_cast<float>(__dp4a(u_vi[j], act, 0) * u_sc[j]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        if ((mask & (1u << t)) == 0u) continue;
        const float gs = warp_sum(g_acc[t] * g_d3);
        const float us = warp_sum(u_acc[t] * u_d3);
        if (lane == 0) {
            row_out[static_cast<size_t>(t) * row_out_stride] = silu_f32(gs) * us;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_q3k_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                  const uint32_t *__restrict__ tok_mask,
                                  const MoeQ81Block *__restrict__ x_q8,
                                  float *__restrict__ act_out,
                                  uint32_t qs_off, uint32_t hm_off,
                                  uint32_t sc_off, uint32_t d_off,
                                  int n_uniq,
                                  const int *__restrict__ d_n_uniq = nullptr,
                                  int t_stride = T,
                                  int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff || r >= Q4_INTER) return;

    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float *row_out = act_out + static_cast<size_t>(e) * stride_t * Q4_INTER + r;
    moe_gu_q3k_row<T>(base, mask, x_q8, qs_off, hm_off, sc_off, d_off,
                      lane, r, row_out, Q4_INTER);
}

template <int T>
__device__ __forceinline__ void moe_gu_q2k_row(
    const uint8_t *base, uint32_t mask,
    const MoeQ81Block *__restrict__ x_q8,
    uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
    int lane, int r,
    float *__restrict__ row_out, int row_out_stride) {
    const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
    const uint4 *w_sc = reinterpret_cast<const uint4 *>(base + sc_off);
    const half2 *w_d  = reinterpret_cast<const half2 *>(base + d_off);

    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;
    const int b = lane >> 2;
    const int sub = lane & 3;
    const int half = sub >> 1;
    const int qhi = sub & 1;

    const size_t g_blk = g_row * kGuQ3Blk + b;
    const size_t u_blk = u_row * kGuQ3Blk + b;

    const uint4 g_qs = ld_v4_u32(w_qs + g_row * 32 + lane);
    const uint4 g_sc_vec = ld_v4_u32(w_sc + g_blk);
    const float2 g_dd = __half22float2(__ldg(w_d + g_blk));

    const uint4 u_qs = ld_v4_u32(w_qs + u_row * 32 + lane);
    const uint4 u_sc_vec = ld_v4_u32(w_sc + u_blk);
    const float2 u_dd = __half22float2(__ldg(w_d + u_blk));

    int g_sc[4], g_mn[4], u_sc[4], u_mn[4];
    q2k_extract_sc_mn4(g_sc_vec, half, qhi, g_sc, g_mn);
    q2k_extract_sc_mn4(u_sc_vec, half, qhi, u_sc, u_mn);

    const uint32_t g_qs_arr[4] = {g_qs.x, g_qs.y, g_qs.z, g_qs.w};
    const uint32_t u_qs_arr[4] = {u_qs.x, u_qs.y, u_qs.z, u_qs.w};
    const MoeQ81Block *xe = x_q8 + b * 8 + half * 4;

    float g_pos[T], g_neg[T], u_pos[T], u_neg[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        g_pos[t] = 0.0f; g_neg[t] = 0.0f;
        u_pos[t] = 0.0f; u_neg[t] = 0.0f;
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int lane4 = qhi * 4 + k;
        const uint32_t g_w = g_qs_arr[k];
        const uint32_t u_w = u_qs_arr[k];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block *xb = xe + t * kGuQ8Row;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int act = reinterpret_cast<const int *>(xb[j].qs)[lane4];
                const float d8 = xb[j].d;
                const int sum_a = __dp4a(0x01010101, act, 0);
                const int gq = static_cast<int>((g_w >> (2 * j)) & 0x03030303u);
                const int uq = static_cast<int>((u_w >> (2 * j)) & 0x03030303u);
                g_pos[t] += d8 * static_cast<float>(__dp4a(gq, act, 0) * g_sc[j]);
                g_neg[t] += d8 * static_cast<float>(sum_a * g_mn[j]);
                u_pos[t] += d8 * static_cast<float>(__dp4a(uq, act, 0) * u_sc[j]);
                u_neg[t] += d8 * static_cast<float>(sum_a * u_mn[j]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        if ((mask & (1u << t)) == 0u) continue;
        const float gs = warp_sum(g_dd.x * g_pos[t] - g_dd.y * g_neg[t]);
        const float us = warp_sum(u_dd.x * u_pos[t] - u_dd.y * u_neg[t]);
        if (lane == 0) {
            row_out[static_cast<size_t>(t) * row_out_stride] = silu_f32(gs) * us;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_q2k_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                  const uint32_t *__restrict__ tok_mask,
                                  const MoeQ81Block *__restrict__ x_q8,
                                  float *__restrict__ act_out,
                                  uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                  int n_uniq,
                                  const int *__restrict__ d_n_uniq = nullptr,
                                  int t_stride = T,
                                  int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff || r >= Q4_INTER) return;

    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float *row_out = act_out + static_cast<size_t>(e) * stride_t * Q4_INTER + r;
    moe_gu_q2k_row<T>(base, mask, x_q8, qs_off, sc_off, d_off,
                      lane, r, row_out, Q4_INTER);
}

template <int T>
__device__ __forceinline__ void moe_gu_q20_row(
    const uint8_t *base, uint32_t mask,
    const MoeQ81Block *__restrict__ x_q8,
    uint32_t qs_off, uint32_t d_off,
    int lane, int r,
    float *__restrict__ row_out, int row_out_stride) {
    const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
    const half  *w_d  = reinterpret_cast<const half  *>(base + d_off);

    const size_t g_idx = (static_cast<size_t>(r) * 2)     * kGuQ20Blk + lane;
    const size_t u_idx = (static_cast<size_t>(r) * 2 + 1) * kGuQ20Blk + lane;

    const uint4 g_qs = ld_v4_u32(w_qs + g_idx);
    const uint4 u_qs = ld_v4_u32(w_qs + u_idx);
    const float g_dw = __half2float(__ldg(w_d + g_idx));
    const float u_dw = __half2float(__ldg(w_d + u_idx));

    const uint32_t g_arr[4] = {g_qs.x, g_qs.y, g_qs.z, g_qs.w};
    const uint32_t u_arr[4] = {u_qs.x, u_qs.y, u_qs.z, u_qs.w};
    const MoeQ81Block *xe = x_q8 + lane * 2;

    float g_acc[T], u_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        g_acc[t] = 0.0f;
        u_acc[t] = 0.0f;
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int half_b = w >> 1; // 0 or 1 (which 32-elem Q8_1 block)
        const int off4 = (w & 1) * 4;
        const uint32_t gw = g_arr[w];
        const uint32_t uw = u_arr[w];
        int g_vi[4], u_vi[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            g_vi[c] = q20_unpack_byte_i8x4((gw >> (8 * c)) & 0xFFu);
            u_vi[c] = q20_unpack_byte_i8x4((uw >> (8 * c)) & 0xFFu);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block &xb = xe[t * kGuQ8Row + half_b];
            const int *aq = reinterpret_cast<const int *>(xb.qs) + off4;
            int gs = 0, us = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                gs = __dp4a(g_vi[c], aq[c], gs);
                us = __dp4a(u_vi[c], aq[c], us);
            }
            g_acc[t] += xb.d * static_cast<float>(gs);
            u_acc[t] += xb.d * static_cast<float>(us);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        if ((mask & (1u << t)) == 0u) continue;
        const float gs = warp_sum(g_acc[t] * g_dw);
        const float us = warp_sum(u_acc[t] * u_dw);
        if (lane == 0) {
            row_out[static_cast<size_t>(t) * row_out_stride] = silu_f32(gs) * us;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_q20_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                  const uint32_t *__restrict__ tok_mask,
                                  const MoeQ81Block *__restrict__ x_q8,
                                  float *__restrict__ act_out,
                                  uint32_t qs_off, uint32_t d_off,
                                  int n_uniq,
                                  const int *__restrict__ d_n_uniq = nullptr,
                                  int t_stride = T,
                                  int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x); // 0..31 = 1 block of 64 elems each
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff || r >= Q4_INTER) return;

    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float *row_out = act_out + static_cast<size_t>(e) * stride_t * Q4_INTER + r;
    moe_gu_q20_row<T>(base, mask, x_q8, qs_off, d_off,
                      lane, r, row_out, Q4_INTER);
}

// Raw 16B-aligned Q4_K / Q5_K helper: compute 1 chunk of 64 elems (j in 0..3) against FP32 x.
template <bool IsQ5K>
__device__ __forceinline__ float q45k_chunk_dot_f32(const uint8_t *blk_ptr, int j,
                                                    const float *xp) {
    const uint4 hdr = ld_v4_u32(reinterpret_cast<const uint4 *>(blk_ptr));
    const float2 dd = half2_bits_to_float2(hdr.x);
    int sc0, mn0, sc1, mn1;
    q45k_get_scale_min(2 * j + 0, hdr.y, hdr.z, hdr.w, sc0, mn0);
    q45k_get_scale_min(2 * j + 1, hdr.y, hdr.z, hdr.w, sc1, mn1);
    const float d0 = dd.x * static_cast<float>(sc0);
    const float m0 = dd.y * static_cast<float>(mn0);
    const float d1 = dd.x * static_cast<float>(sc1);
    const float m1 = dd.y * static_cast<float>(mn1);

    const uint4 *qs_p = reinterpret_cast<const uint4 *>(blk_ptr + (IsQ5K ? 48 : 16)) + j * 2;
    const uint4 *qh_p = IsQ5K ? reinterpret_cast<const uint4 *>(blk_ptr + 16) : nullptr;
    const uint8_t bit0 = static_cast<uint8_t>(1u << (2 * j));
    const uint8_t bit1 = static_cast<uint8_t>(2u << (2 * j));

    float sum = 0.0f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const uint4 qv = ld_v4_u32(qs_p + part);
        const uint32_t qa[4] = {qv.x, qv.y, qv.z, qv.w};
        uint32_t ha[4] = {0, 0, 0, 0};
        if constexpr (IsQ5K) {
            const uint4 hv = ld_v4_u32(qh_p + part);
            ha[0] = hv.x; ha[1] = hv.y; ha[2] = hv.z; ha[3] = hv.w;
        }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qw = qa[w];
            const uint32_t hw = ha[w];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int l = part * 16 + w * 4 + c;
                const uint32_t qb = (qw >> (8 * c)) & 0xFFu;
                int ql = static_cast<int>(qb & 0x0Fu);
                int qh = static_cast<int>(qb >> 4);
                if constexpr (IsQ5K) {
                    const uint32_t hb = (hw >> (8 * c)) & 0xFFu;
                    if (hb & bit0) ql += 16;
                    if (hb & bit1) qh += 16;
                }
                sum += (d0 * static_cast<float>(ql) - m0) * xp[l];
                sum += (d1 * static_cast<float>(qh) - m1) * xp[l + 32];
            }
        }
    }
    return sum;
}

template <bool IsQ5K, int T>
__device__ __forceinline__ void moe_gu_q45k_row(
    const uint8_t *base, uint32_t mask,
    const float *__restrict__ x_f32,
    const MoeQ81Block *__restrict__ x_q8,
    uint32_t qs_off, uint32_t row_stride,
    int lane, int r,
    float *__restrict__ row_out, int row_out_stride) {
    constexpr int kBlkBytes = IsQ5K ? 176 : 144;
    const int b = lane >> 2;  // 0..7
    const int j = lane & 3;   // 0..3
    const uint8_t *g_blk = base + qs_off + static_cast<size_t>(2 * r)     * row_stride + b * kBlkBytes;
    const uint8_t *u_blk = base + qs_off + static_cast<size_t>(2 * r + 1) * row_stride + b * kBlkBytes;

    // Precompute unpacked 64-byte weights once across all tokens t in mask
    float g_acc[T], u_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        g_acc[t] = 0.0f;
        u_acc[t] = 0.0f;
    }

    if (x_f32 != nullptr) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const float *xp = x_f32 + static_cast<size_t>(t) * Q4_N_EMBD + b * kQK_K + j * 64;
            g_acc[t] = q45k_chunk_dot_f32<IsQ5K>(g_blk, j, xp);
            u_acc[t] = q45k_chunk_dot_f32<IsQ5K>(u_blk, j, xp);
        }
    } else {
        // Fallback if caller passed null d_x_f32: dequantize directly from d_x_q8
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block *xb = x_q8 + static_cast<size_t>(t) * kGuQ8Row + b * 8 + j * 2;
            const uint4 ghdr = ld_v4_u32(reinterpret_cast<const uint4 *>(g_blk));
            const uint4 uhdr = ld_v4_u32(reinterpret_cast<const uint4 *>(u_blk));
            const float2 gdd = half2_bits_to_float2(ghdr.x);
            const float2 udd = half2_bits_to_float2(uhdr.x);
            int gsc0, gmn0, gsc1, gmn1, usc0, umn0, usc1, umn1;
            q45k_get_scale_min(2 * j + 0, ghdr.y, ghdr.z, ghdr.w, gsc0, gmn0);
            q45k_get_scale_min(2 * j + 1, ghdr.y, ghdr.z, ghdr.w, gsc1, gmn1);
            q45k_get_scale_min(2 * j + 0, uhdr.y, uhdr.z, uhdr.w, usc0, umn0);
            q45k_get_scale_min(2 * j + 1, uhdr.y, uhdr.z, uhdr.w, usc1, umn1);

            const uint4 *gqs = reinterpret_cast<const uint4 *>(g_blk + (IsQ5K ? 48 : 16)) + j * 2;
            const uint4 *uqs = reinterpret_cast<const uint4 *>(u_blk + (IsQ5K ? 48 : 16)) + j * 2;
            const uint4 *gqh = IsQ5K ? reinterpret_cast<const uint4 *>(g_blk + 16) : nullptr;
            const uint4 *uqh = IsQ5K ? reinterpret_cast<const uint4 *>(u_blk + 16) : nullptr;
            const uint32_t bit0 = 1u << (2 * j);
            const uint32_t bit1 = 2u << (2 * j);

            int gp0 = 0, gp1 = 0, up0 = 0, up1 = 0, s0 = 0, s1 = 0;
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const uint4 gqv = ld_v4_u32(gqs + part);
                const uint4 uqv = ld_v4_u32(uqs + part);
                const uint32_t gqa[4] = {gqv.x, gqv.y, gqv.z, gqv.w};
                const uint32_t uqa[4] = {uqv.x, uqv.y, uqv.z, uqv.w};
                uint32_t gha[4] = {0, 0, 0, 0}, uha[4] = {0, 0, 0, 0};
                if constexpr (IsQ5K) {
                    const uint4 ghv = ld_v4_u32(gqh + part);
                    const uint4 uhv = ld_v4_u32(uqh + part);
                    gha[0] = ghv.x; gha[1] = ghv.y; gha[2] = ghv.z; gha[3] = ghv.w;
                    uha[0] = uhv.x; uha[1] = uhv.y; uha[2] = uhv.z; uha[3] = uhv.w;
                }
                const int *aq0 = reinterpret_cast<const int *>(xb[0].qs) + part * 4;
                const int *aq1 = reinterpret_cast<const int *>(xb[1].qs) + part * 4;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t gl = gqa[w] & 0x0F0F0F0Fu;
                    uint32_t gh = (gqa[w] >> 4) & 0x0F0F0F0Fu;
                    uint32_t ul = uqa[w] & 0x0F0F0F0Fu;
                    uint32_t uh = (uqa[w] >> 4) & 0x0F0F0F0Fu;
                    if constexpr (IsQ5K) {
                        const uint32_t gb0 = ((gha[w] >> (2 * j)) & 0x01010101u) << 4;
                        const uint32_t gb1 = ((gha[w] >> (2 * j + 1)) & 0x01010101u) << 4;
                        const uint32_t ub0 = ((uha[w] >> (2 * j)) & 0x01010101u) << 4;
                        const uint32_t ub1 = ((uha[w] >> (2 * j + 1)) & 0x01010101u) << 4;
                        gl |= gb0; gh |= gb1; ul |= ub0; uh |= ub1;
                    }
                    (void)bit0; (void)bit1;
                    gp0 = __dp4a(static_cast<int>(gl), aq0[w], gp0);
                    gp1 = __dp4a(static_cast<int>(gh), aq1[w], gp1);
                    up0 = __dp4a(static_cast<int>(ul), aq0[w], up0);
                    up1 = __dp4a(static_cast<int>(uh), aq1[w], up1);
                    s0  = __dp4a(0x01010101, aq0[w], s0);
                    s1  = __dp4a(0x01010101, aq1[w], s1);
                }
            }
            const float d80 = xb[0].d, d81 = xb[1].d;
            g_acc[t] = d80 * (gdd.x * static_cast<float>(gp0 * gsc0) - gdd.y * static_cast<float>(s0 * gmn0))
                     + d81 * (gdd.x * static_cast<float>(gp1 * gsc1) - gdd.y * static_cast<float>(s1 * gmn1));
            u_acc[t] = d80 * (udd.x * static_cast<float>(up0 * usc0) - udd.y * static_cast<float>(s0 * umn0))
                     + d81 * (udd.x * static_cast<float>(up1 * usc1) - udd.y * static_cast<float>(s1 * umn1));
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        if ((mask & (1u << t)) == 0u) continue;
        const float gs = warp_sum(g_acc[t]);
        const float us = warp_sum(u_acc[t]);
        if (lane == 0) {
            row_out[static_cast<size_t>(t) * row_out_stride] = silu_f32(gs) * us;
        }
    }
}

template <bool IsQ5K, int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_q45k_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                   const uint32_t *__restrict__ tok_mask,
                                   const float *__restrict__ x_f32,
                                   const MoeQ81Block *__restrict__ x_q8,
                                   float *__restrict__ act_out,
                                   uint32_t qs_off, uint32_t row_stride,
                                   int n_uniq,
                                   const int *__restrict__ d_n_uniq = nullptr,
                                   int t_stride = T,
                                   int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff || r >= Q4_INTER) return;

    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float *row_out = act_out + static_cast<size_t>(e) * stride_t * Q4_INTER + r;
    moe_gu_q45k_row<IsQ5K, T>(base, mask, x_f32, x_q8, qs_off, row_stride,
                              lane, r, row_out, Q4_INTER);
}

// -----------------------------------------------------------------------------
// Fused Gate+Up + SiLU + Q8_1 quantization kernels (32 output rows per CTA).
// A Q8_1 block spans 32 consecutive intermediate rows, so one CTA computes a
// full 32-row block, stages the lane-0 SiLU*Up results in shared memory, and
// warp 0 quantizes all active tokens directly to d_act_q8 (exact same
// warp_max/warp_sum scaling, rounding and amax==0 guard as
// quant_act_q8_1_masked_kernel). No FP32 activation round-trip is performed.
// -----------------------------------------------------------------------------
template <int T>
__device__ __forceinline__ void moe_gu_q8_epilogue(
    const float *__restrict__ s_act,
    MoeQ81Block *__restrict__ act_q8,
    uint32_t mask, int e, int rblk, int stride_t, int lane) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if ((mask & (1u << t)) == 0u) continue;
        const float v = s_act[t * kQ8Rows + lane];
        const float amax = warp_max(fabsf(v));
        const float sum = warp_sum(v);
        const float d = amax * (1.0f / 127.0f);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(stride_t)
                             + static_cast<size_t>(t);
        const size_t q_idx = row_idx * kDnQ8Row + rblk;
        act_q8[q_idx].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            act_q8[q_idx].d = d;
            act_q8[q_idx].s = sum;
        }
    }
}

template <int T, bool SLICED = false, int WARPS = kFusedWarps32>
__launch_bounds__(WARPS * kWarp, 1)
__global__ void moe_gu_q3k_q8_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                     const uint32_t *__restrict__ tok_mask,
                                     const MoeQ81Block *__restrict__ x_q8,
                                     MoeQ81Block *__restrict__ act_q8,
                                     uint32_t qs_off, uint32_t hm_off,
                                     uint32_t sc_off, uint32_t d_off,
                                     int n_uniq,
                                     const int *__restrict__ d_n_uniq = nullptr,
                                     int t_stride = T,
                                     int t_off = 0) {
    static_assert(kQ8Rows % WARPS == 0, "fused GU warps must divide 32 rows");
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff) return;
    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    __shared__ float s_act[T * kQ8Rows];
    const int r0 = static_cast<int>(blockIdx.x) * kQ8Rows;
    constexpr int kRowsPerWarp = kQ8Rows / WARPS;
#pragma unroll 1
    for (int k = 0; k < kRowsPerWarp; ++k) {
        const int local_row = warp_id + k * WARPS;
        moe_gu_q3k_row<T>(base, mask, x_q8, qs_off, hm_off, sc_off, d_off,
                          lane, r0 + local_row, s_act + local_row, kQ8Rows);
    }
    __syncthreads();
    if (warp_id == 0) {
        const int stride_t = SLICED ? t_stride : T;
        moe_gu_q8_epilogue<T>(s_act, act_q8, mask, e,
                              static_cast<int>(blockIdx.x), stride_t, lane);
    }
}

template <int T, bool SLICED = false, int WARPS = kFusedWarps32>
__launch_bounds__(WARPS * kWarp, 1)
__global__ void moe_gu_q2k_q8_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                     const uint32_t *__restrict__ tok_mask,
                                     const MoeQ81Block *__restrict__ x_q8,
                                     MoeQ81Block *__restrict__ act_q8,
                                     uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                     int n_uniq,
                                     const int *__restrict__ d_n_uniq = nullptr,
                                     int t_stride = T,
                                     int t_off = 0) {
    static_assert(kQ8Rows % WARPS == 0, "fused GU warps must divide 32 rows");
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff) return;
    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    __shared__ float s_act[T * kQ8Rows];
    const int r0 = static_cast<int>(blockIdx.x) * kQ8Rows;
    constexpr int kRowsPerWarp = kQ8Rows / WARPS;
#pragma unroll 1
    for (int k = 0; k < kRowsPerWarp; ++k) {
        const int local_row = warp_id + k * WARPS;
        moe_gu_q2k_row<T>(base, mask, x_q8, qs_off, sc_off, d_off,
                          lane, r0 + local_row, s_act + local_row, kQ8Rows);
    }
    __syncthreads();
    if (warp_id == 0) {
        const int stride_t = SLICED ? t_stride : T;
        moe_gu_q8_epilogue<T>(s_act, act_q8, mask, e,
                              static_cast<int>(blockIdx.x), stride_t, lane);
    }
}

template <int T, bool SLICED = false, int WARPS = kFusedWarps16>
__launch_bounds__(WARPS * kWarp, 1)
__global__ void moe_gu_q20_q8_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                     const uint32_t *__restrict__ tok_mask,
                                     const MoeQ81Block *__restrict__ x_q8,
                                     MoeQ81Block *__restrict__ act_q8,
                                     uint32_t qs_off, uint32_t d_off,
                                     int n_uniq,
                                     const int *__restrict__ d_n_uniq = nullptr,
                                     int t_stride = T,
                                     int t_off = 0) {
    static_assert(kQ8Rows % WARPS == 0, "fused GU warps must divide 32 rows");
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff) return;
    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    __shared__ float s_act[T * kQ8Rows];
    const int r0 = static_cast<int>(blockIdx.x) * kQ8Rows;
    constexpr int kRowsPerWarp = kQ8Rows / WARPS;
#pragma unroll 1
    for (int k = 0; k < kRowsPerWarp; ++k) {
        const int local_row = warp_id + k * WARPS;
        moe_gu_q20_row<T>(base, mask, x_q8, qs_off, d_off,
                          lane, r0 + local_row, s_act + local_row, kQ8Rows);
    }
    __syncthreads();
    if (warp_id == 0) {
        const int stride_t = SLICED ? t_stride : T;
        moe_gu_q8_epilogue<T>(s_act, act_q8, mask, e,
                              static_cast<int>(blockIdx.x), stride_t, lane);
    }
}

template <bool IsQ5K, int T, bool SLICED = false, int WARPS = kFusedWarps16>
__launch_bounds__(WARPS * kWarp, 1)
__global__ void moe_gu_q45k_q8_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                      const uint32_t *__restrict__ tok_mask,
                                      const float *__restrict__ x_f32,
                                      const MoeQ81Block *__restrict__ x_q8,
                                      MoeQ81Block *__restrict__ act_q8,
                                      uint32_t qs_off, uint32_t row_stride,
                                      int n_uniq,
                                      const int *__restrict__ d_n_uniq = nullptr,
                                      int t_stride = T,
                                      int t_off = 0) {
    static_assert(kQ8Rows % WARPS == 0, "fused GU warps must divide 32 rows");
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff) return;
    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    __shared__ float s_act[T * kQ8Rows];
    const int r0 = static_cast<int>(blockIdx.x) * kQ8Rows;
    constexpr int kRowsPerWarp = kQ8Rows / WARPS;
#pragma unroll 1
    for (int k = 0; k < kRowsPerWarp; ++k) {
        const int local_row = warp_id + k * WARPS;
        moe_gu_q45k_row<IsQ5K, T>(base, mask, x_f32, x_q8, qs_off, row_stride,
                                  lane, r0 + local_row, s_act + local_row, kQ8Rows);
    }
    __syncthreads();
    if (warp_id == 0) {
        const int stride_t = SLICED ? t_stride : T;
        moe_gu_q8_epilogue<T>(s_act, act_q8, mask, e,
                              static_cast<int>(blockIdx.x), stride_t, lane);
    }
}

// -----------------------------------------------------------------------------
// IQ3_S / IQ4_XS / IQ4_NL Gate+Up + SiLU kernels (1 warp per intermediate row)
// -----------------------------------------------------------------------------
template <int T>
__device__ __forceinline__ void moe_gu_iq3s_row(
    const uint32_t *__restrict__ s_grid,
    const uint8_t *base, uint32_t mask,
    const MoeQ81Block *__restrict__ x_q8,
    uint32_t qs_off, uint32_t qh_off,
    uint32_t sc_off, uint32_t d_off,
    int lane, int r,
    float *__restrict__ row_out, int row_out_stride) {
    const uint32_t signs_off = iq_signs_off(qh_off, 2u * Q4_INTER, kGuQ3Blk);
    const uint8_t *w_qs = base + qs_off;
    const uint8_t *w_qh = base + qh_off;
    const uint8_t *w_sg = base + signs_off;
    const int8_t  *w_sc = reinterpret_cast<const int8_t *>(base + sc_off);
    const half    *w_d  = reinterpret_cast<const half *>(base + d_off);

    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;
    const int g = lane >> 2;
    const int sub = lane & 3;

    float g_acc[T], u_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

#pragma unroll 1
    for (int sb = 0; sb < kGuQ3Blk; ++sb) {
        const size_t g_blk = g_row * kGuQ3Blk + sb;
        const size_t u_blk = u_row * kGuQ3Blk + sb;
        const float gd = __half2float(__ldg(w_d + g_blk));
        const float ud = __half2float(__ldg(w_d + u_blk));
        const int gsc = static_cast<int>(w_sc[g_blk * 8 + g]);
        const int usc = static_cast<int>(w_sc[u_blk * 8 + g]);
        const uint8_t g_qhb = w_qh[g_blk * 8 + g];
        const uint8_t u_qhb = w_qh[u_blk * 8 + g];
        const uint32_t g_qs2 = static_cast<uint32_t>(w_qs[g_blk * 64 + 2 * lane])
                             | (static_cast<uint32_t>(w_qs[g_blk * 64 + 2 * lane + 1]) << 8);
        const uint32_t u_qs2 = static_cast<uint32_t>(w_qs[u_blk * 64 + 2 * lane])
                             | (static_cast<uint32_t>(w_qs[u_blk * 64 + 2 * lane + 1]) << 8);
        const uint8_t g_sgb = w_sg[g_blk * 32 + lane];
        const uint8_t u_sgb = w_sg[u_blk * 32 + lane];
        const uint32_t gw0 = iq3s_code_word(s_grid, static_cast<uint8_t>(g_qs2 & 0xFFu), g_qhb, 2 * sub, g_sgb);
        const uint32_t gw1 = iq3s_code_word(s_grid, static_cast<uint8_t>(g_qs2 >> 8), g_qhb, 2 * sub + 1, g_sgb);
        const uint32_t uw0 = iq3s_code_word(s_grid, static_cast<uint8_t>(u_qs2 & 0xFFu), u_qhb, 2 * sub, u_sgb);
        const uint32_t uw1 = iq3s_code_word(s_grid, static_cast<uint8_t>(u_qs2 >> 8), u_qhb, 2 * sub + 1, u_sgb);

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block *xb = x_q8 + static_cast<size_t>(t) * kGuQ8Row
                                    + sb * 8 + g;
            const int *qi = reinterpret_cast<const int *>(xb->qs);
            const int qlo = qi[sub * 2 + 0];
            const int qhi = qi[sub * 2 + 1];
            const int gp = __dp4a(static_cast<int>(gw0), qlo, 0)
                         + __dp4a(static_cast<int>(gw1), qhi, 0);
            const int up = __dp4a(static_cast<int>(uw0), qlo, 0)
                         + __dp4a(static_cast<int>(uw1), qhi, 0);
            const float dxd = xb->d;
            g_acc[t] += static_cast<float>(gp * gsc) * (dxd * gd);
            u_acc[t] += static_cast<float>(up * usc) * (dxd * ud);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        if ((mask & (1u << t)) == 0u) continue;
        const float gs = warp_sum(g_acc[t]);
        const float us = warp_sum(u_acc[t]);
        if (lane == 0) {
            row_out[static_cast<size_t>(t) * row_out_stride] = silu_f32(gs) * us;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_iq3s_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                   const uint32_t *__restrict__ tok_mask,
                                   const MoeQ81Block *__restrict__ x_q8,
                                   float *__restrict__ act_out,
                                   uint32_t qs_off, uint32_t qh_off,
                                   uint32_t sc_off, uint32_t d_off,
                                   int n_uniq,
                                   const int *__restrict__ d_n_uniq = nullptr,
                                   int t_stride = T,
                                   int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int tid = warp_id * kWarp + lane;
    __shared__ uint32_t s_iq3s[512];
    iq3s_load_shared<kWarps * kWarp>(s_iq3s, tid);
    __syncthreads();
    const int e = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff || r >= Q4_INTER) return;

    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float *row_out = act_out + static_cast<size_t>(e) * stride_t * Q4_INTER + r;
    moe_gu_iq3s_row<T>(s_iq3s, base, mask, x_q8, qs_off, qh_off, sc_off, d_off,
                       lane, r, row_out, Q4_INTER);
}

template <int T>
__device__ __forceinline__ void moe_gu_iq4xs_row(
    const uint8_t *base, uint32_t mask,
    const MoeQ81Block *__restrict__ x_q8,
    uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
    int lane, int r,
    float *__restrict__ row_out, int row_out_stride) {
    const uint32_t *w_qs = reinterpret_cast<const uint32_t *>(base + qs_off);
    const int8_t   *w_sc = reinterpret_cast<const int8_t *>(base + sc_off);
    const half     *w_d  = reinterpret_cast<const half *>(base + d_off);

    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;
    const int g = lane >> 2;
    const int sub = lane & 3;

    float g_acc[T], u_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

#pragma unroll 1
    for (int sb = 0; sb < kGuQ3Blk; ++sb) {
        const size_t g_blk = g_row * kGuQ3Blk + sb;
        const size_t u_blk = u_row * kGuQ3Blk + sb;
        const float gd = __half2float(__ldg(w_d + g_blk));
        const float ud = __half2float(__ldg(w_d + u_blk));
        const int gsc = static_cast<int>(w_sc[g_blk * 8 + g]);
        const int usc = static_cast<int>(w_sc[u_blk * 8 + g]);
        const uint32_t g_qs4 = w_qs[g_blk * 32 + g * 4 + sub];
        const uint32_t u_qs4 = w_qs[u_blk * 32 + g * 4 + sub];
        const uint32_t gwl = iq4_nibble_word<0>(g_qs4);
        const uint32_t gwh = iq4_nibble_word<1>(g_qs4);
        const uint32_t uwl = iq4_nibble_word<0>(u_qs4);
        const uint32_t uwh = iq4_nibble_word<1>(u_qs4);

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block *xb = x_q8 + static_cast<size_t>(t) * kGuQ8Row
                                    + sb * 8 + g;
            const int *qi = reinterpret_cast<const int *>(xb->qs);
            const int qlo = qi[sub];
            const int qhi = qi[4 + sub];
            const int gp = __dp4a(static_cast<int>(gwl), qlo, 0)
                         + __dp4a(static_cast<int>(gwh), qhi, 0);
            const int up = __dp4a(static_cast<int>(uwl), qlo, 0)
                         + __dp4a(static_cast<int>(uwh), qhi, 0);
            const float dxd = xb->d;
            g_acc[t] += static_cast<float>(gp * gsc) * (dxd * gd);
            u_acc[t] += static_cast<float>(up * usc) * (dxd * ud);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        if ((mask & (1u << t)) == 0u) continue;
        const float gs = warp_sum(g_acc[t]);
        const float us = warp_sum(u_acc[t]);
        if (lane == 0) {
            row_out[static_cast<size_t>(t) * row_out_stride] = silu_f32(gs) * us;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_iq4xs_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                    const uint32_t *__restrict__ tok_mask,
                                    const MoeQ81Block *__restrict__ x_q8,
                                    float *__restrict__ act_out,
                                    uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                    int n_uniq,
                                    const int *__restrict__ d_n_uniq = nullptr,
                                    int t_stride = T,
                                    int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff || r >= Q4_INTER) return;

    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float *row_out = act_out + static_cast<size_t>(e) * stride_t * Q4_INTER + r;
    moe_gu_iq4xs_row<T>(base, mask, x_q8, qs_off, sc_off, d_off,
                        lane, r, row_out, Q4_INTER);
}

template <int T>
__device__ __forceinline__ void moe_gu_iq4nl_row(
    const uint8_t *base, uint32_t mask,
    const MoeQ81Block *__restrict__ x_q8,
    uint32_t qs_off, uint32_t d_off,
    int lane, int r,
    float *__restrict__ row_out, int row_out_stride) {
    const uint32_t *w_qs = reinterpret_cast<const uint32_t *>(base + qs_off);
    const half     *w_d  = reinterpret_cast<const half *>(base + d_off);
    constexpr int kNBlk = Q4_N_EMBD / kQ8Blk; // 64 blocks/row, 2 per lane
    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;

    float g_acc[T], u_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

#pragma unroll 1
    for (int bi = 0; bi < 2; ++bi) {
        const int b = lane + bi * 32;
        const size_t g_blk = g_row * kNBlk + b;
        const size_t u_blk = u_row * kNBlk + b;
        const float gd = __half2float(__ldg(w_d + g_blk));
        const float ud = __half2float(__ldg(w_d + u_blk));
        const uint32_t gqs[4] = {w_qs[g_blk * 4 + 0], w_qs[g_blk * 4 + 1],
                                 w_qs[g_blk * 4 + 2], w_qs[g_blk * 4 + 3]};
        const uint32_t uqs[4] = {w_qs[u_blk * 4 + 0], w_qs[u_blk * 4 + 1],
                                 w_qs[u_blk * 4 + 2], w_qs[u_blk * 4 + 3]};

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block *xb = x_q8 + static_cast<size_t>(t) * kGuQ8Row + b;
            const int *qi = reinterpret_cast<const int *>(xb->qs);
            int gp = 0, up = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                gp = __dp4a(static_cast<int>(iq4_nibble_word<0>(gqs[w])), qi[w], gp);
                gp = __dp4a(static_cast<int>(iq4_nibble_word<1>(gqs[w])), qi[4 + w], gp);
                up = __dp4a(static_cast<int>(iq4_nibble_word<0>(uqs[w])), qi[w], up);
                up = __dp4a(static_cast<int>(iq4_nibble_word<1>(uqs[w])), qi[4 + w], up);
            }
            const float dxd = xb->d;
            g_acc[t] += static_cast<float>(gp) * (dxd * gd);
            u_acc[t] += static_cast<float>(up) * (dxd * ud);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        if ((mask & (1u << t)) == 0u) continue;
        const float gs = warp_sum(g_acc[t]);
        const float us = warp_sum(u_acc[t]);
        if (lane == 0) {
            row_out[static_cast<size_t>(t) * row_out_stride] = silu_f32(gs) * us;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_iq4nl_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                    const uint32_t *__restrict__ tok_mask,
                                    const MoeQ81Block *__restrict__ x_q8,
                                    float *__restrict__ act_out,
                                    uint32_t qs_off, uint32_t d_off,
                                    int n_uniq,
                                    const int *__restrict__ d_n_uniq = nullptr,
                                    int t_stride = T,
                                    int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff || r >= Q4_INTER) return;

    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float *row_out = act_out + static_cast<size_t>(e) * stride_t * Q4_INTER + r;
    moe_gu_iq4nl_row<T>(base, mask, x_q8, qs_off, d_off,
                        lane, r, row_out, Q4_INTER);
}

// Fused Gate+Up + SiLU + Q8_1 epilogue kernels for IQ types (32 rows per CTA).
template <int T, bool SLICED = false, int WARPS = kFusedWarps16>
__launch_bounds__(WARPS * kWarp, 1)
__global__ void moe_gu_iq3s_q8_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                      const uint32_t *__restrict__ tok_mask,
                                      const MoeQ81Block *__restrict__ x_q8,
                                      MoeQ81Block *__restrict__ act_q8,
                                      uint32_t qs_off, uint32_t qh_off,
                                      uint32_t sc_off, uint32_t d_off,
                                      int n_uniq,
                                      const int *__restrict__ d_n_uniq = nullptr,
                                      int t_stride = T,
                                      int t_off = 0) {
    static_assert(kQ8Rows % WARPS == 0, "fused GU warps must divide 32 rows");
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int tid = warp_id * kWarp + lane;
    __shared__ float s_act[T * kQ8Rows];
    __shared__ uint32_t s_iq3s[512];
    iq3s_load_shared<WARPS * kWarp>(s_iq3s, tid);
    __syncthreads();
    const int e = static_cast<int>(blockIdx.y);
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff) return;
    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    const int r0 = static_cast<int>(blockIdx.x) * kQ8Rows;
    constexpr int kRowsPerWarp = kQ8Rows / WARPS;
#pragma unroll 1
    for (int k = 0; k < kRowsPerWarp; ++k) {
        const int local_row = warp_id + k * WARPS;
        moe_gu_iq3s_row<T>(s_iq3s, base, mask, x_q8, qs_off, qh_off, sc_off, d_off,
                           lane, r0 + local_row, s_act + local_row, kQ8Rows);
    }
    __syncthreads();
    if (warp_id == 0) {
        const int stride_t = SLICED ? t_stride : T;
        moe_gu_q8_epilogue<T>(s_act, act_q8, mask, e,
                              static_cast<int>(blockIdx.x), stride_t, lane);
    }
}

template <int T, bool SLICED = false, int WARPS = kFusedWarps16>
__launch_bounds__(WARPS * kWarp, 1)
__global__ void moe_gu_iq4xs_q8_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                       const uint32_t *__restrict__ tok_mask,
                                       const MoeQ81Block *__restrict__ x_q8,
                                       MoeQ81Block *__restrict__ act_q8,
                                       uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                       int n_uniq,
                                       const int *__restrict__ d_n_uniq = nullptr,
                                       int t_stride = T,
                                       int t_off = 0) {
    static_assert(kQ8Rows % WARPS == 0, "fused GU warps must divide 32 rows");
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff) return;
    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    __shared__ float s_act[T * kQ8Rows];
    const int r0 = static_cast<int>(blockIdx.x) * kQ8Rows;
    constexpr int kRowsPerWarp = kQ8Rows / WARPS;
#pragma unroll 1
    for (int k = 0; k < kRowsPerWarp; ++k) {
        const int local_row = warp_id + k * WARPS;
        moe_gu_iq4xs_row<T>(base, mask, x_q8, qs_off, sc_off, d_off,
                            lane, r0 + local_row, s_act + local_row, kQ8Rows);
    }
    __syncthreads();
    if (warp_id == 0) {
        const int stride_t = SLICED ? t_stride : T;
        moe_gu_q8_epilogue<T>(s_act, act_q8, mask, e,
                              static_cast<int>(blockIdx.x), stride_t, lane);
    }
}

template <int T, bool SLICED = false, int WARPS = kFusedWarps16>
__launch_bounds__(WARPS * kWarp, 1)
__global__ void moe_gu_iq4nl_q8_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                       const uint32_t *__restrict__ tok_mask,
                                       const MoeQ81Block *__restrict__ x_q8,
                                       MoeQ81Block *__restrict__ act_q8,
                                       uint32_t qs_off, uint32_t d_off,
                                       int n_uniq,
                                       const int *__restrict__ d_n_uniq = nullptr,
                                       int t_stride = T,
                                       int t_off = 0) {
    static_assert(kQ8Rows % WARPS == 0, "fused GU warps must divide 32 rows");
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int e = static_cast<int>(blockIdx.y);
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0 || e >= n_eff) return;
    const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
    const uint8_t *base = gu_ptrs[e];
    if (!base || mask == 0u) return;

    __shared__ float s_act[T * kQ8Rows];
    const int r0 = static_cast<int>(blockIdx.x) * kQ8Rows;
    constexpr int kRowsPerWarp = kQ8Rows / WARPS;
#pragma unroll 1
    for (int k = 0; k < kRowsPerWarp; ++k) {
        const int local_row = warp_id + k * WARPS;
        moe_gu_iq4nl_row<T>(base, mask, x_q8, qs_off, d_off,
                            lane, r0 + local_row, s_act + local_row, kQ8Rows);
    }
    __syncthreads();
    if (warp_id == 0) {
        const int stride_t = SLICED ? t_stride : T;
        moe_gu_q8_epilogue<T>(s_act, act_q8, mask, e,
                              static_cast<int>(blockIdx.x), stride_t, lane);
    }
}

// -----------------------------------------------------------------------------
// Down-projection + deterministic accumulation into d_block_out [T, Q4_N_EMBD]
// 8 threads per output row (4 rows per warp), loops e = 0..n_uniq-1 in fixed order.
// -----------------------------------------------------------------------------
template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q3k_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                  const uint32_t *__restrict__ tok_mask,
                                  const float *__restrict__ tok_w,
                                  const MoeQ81Block *__restrict__ act_q8,
                                  float *__restrict__ block_out,
                                  uint32_t qs_off, uint32_t hm_off,
                                  uint32_t sc_off, uint32_t d_off,
                                  int n_uniq,
                                  const int *__restrict__ d_n_uniq = nullptr,
                                  int t_stride = T,
                                  int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;

    const int b = lane8 >> 2;
    const int sub = lane8 & 3;
    const int half_id = sub >> 1;
    const int qhi = sub & 1;
    const size_t blk = static_cast<size_t>(row) * kDnQ3Blk + b;

    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;

        const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
        const uint4 *w_hm = reinterpret_cast<const uint4 *>(base + hm_off);
        const uint4 *w_sc = reinterpret_cast<const uint4 *>(base + sc_off);
        const __half *w_d = reinterpret_cast<const __half *>(base + d_off);

        const uint4 qs_vec = ld_v4_u32(w_qs + static_cast<size_t>(row) * 8 + lane8);
        const uint4 hm_vec = ld_v4_u32(w_hm + blk * 2 + qhi);
        const uint4 sc_vec = ld_v4_u32(w_sc + blk);
        const float d3 = __half2float(__ldg(w_d + blk));

        int sc[4];
        q3k_extract_scales4(sc_vec, half_id, qhi, sc);

        const uint32_t qs_arr[4] = {qs_vec.x, qs_vec.y, qs_vec.z, qs_vec.w};
        const uint32_t hm_arr[4] = {hm_vec.x, hm_vec.y, hm_vec.z, hm_vec.w};
        const MoeQ81Block *ae = act_q8 + static_cast<size_t>(e) * stride_t * kDnQ8Row + b * 8 + half_id * 4;

        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int lane4 = qhi * 4 + k;
            int vi[4];
            q3k_unpack_4_lop3(qs_arr[k], hm_arr[k], half_id, vi);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if ((mask & (1u << t)) == 0u) continue;
                const MoeQ81Block *xb = ae + t * kDnQ8Row;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int act = reinterpret_cast<const int *>(xb[j].qs)[lane4];
                    const float d8 = xb[j].d;
                    acc[t] += d8 * static_cast<float>(__dp4a(vi[j], act, 0) * sc[j]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] * (acc[t] * d3);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q2k_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                  const uint32_t *__restrict__ tok_mask,
                                  const float *__restrict__ tok_w,
                                  const MoeQ81Block *__restrict__ act_q8,
                                  float *__restrict__ block_out,
                                  uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                  int n_uniq,
                                  const int *__restrict__ d_n_uniq = nullptr,
                                  int t_stride = T,
                                  int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;

    const int b = lane8 >> 2;
    const int sub = lane8 & 3;
    const int half = sub >> 1;
    const int qhi = sub & 1;
    const size_t blk = static_cast<size_t>(row) * kDnQ3Blk + b;

    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;

        const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
        const uint4 *w_sc = reinterpret_cast<const uint4 *>(base + sc_off);
        const half2 *w_d  = reinterpret_cast<const half2 *>(base + d_off);

        const uint4 qs_vec = ld_v4_u32(w_qs + static_cast<size_t>(row) * 8 + lane8);
        const uint4 sc_vec = ld_v4_u32(w_sc + blk);
        const float2 dd = __half22float2(__ldg(w_d + blk));

        int sc[4], mn[4];
        q2k_extract_sc_mn4(sc_vec, half, qhi, sc, mn);

        const uint32_t qs_arr[4] = {qs_vec.x, qs_vec.y, qs_vec.z, qs_vec.w};
        const MoeQ81Block *ae = act_q8 + static_cast<size_t>(e) * stride_t * kDnQ8Row + b * 8 + half * 4;

        float pos[T], neg[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { pos[t] = 0.0f; neg[t] = 0.0f; }

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int lane4 = qhi * 4 + k;
            const uint32_t qw = qs_arr[k];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if ((mask & (1u << t)) == 0u) continue;
                const MoeQ81Block *xb = ae + t * kDnQ8Row;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int act = reinterpret_cast<const int *>(xb[j].qs)[lane4];
                    const float d8 = xb[j].d;
                    const int qv = static_cast<int>((qw >> (2 * j)) & 0x03030303u);
                    const int sa = __dp4a(0x01010101, act, 0);
                    pos[t] += d8 * static_cast<float>(__dp4a(qv, act, 0) * sc[j]);
                    neg[t] += d8 * static_cast<float>(sa * mn[j]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] * (dd.x * pos[t] - dd.y * neg[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q20_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                  const uint32_t *__restrict__ tok_mask,
                                  const float *__restrict__ tok_w,
                                  const MoeQ81Block *__restrict__ act_q8,
                                  float *__restrict__ block_out,
                                  uint32_t qs_off, uint32_t d_off,
                                  int n_uniq,
                                  const int *__restrict__ d_n_uniq = nullptr,
                                  int t_stride = T,
                                  int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7; // 0..7 = 8 blocks of 64 elems in row
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;

    const size_t blk_idx = static_cast<size_t>(row) * kDnQ20Blk + lane8;
    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;

        const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
        const half  *w_d  = reinterpret_cast<const half  *>(base + d_off);

        const uint4 qs_vec = ld_v4_u32(w_qs + blk_idx);
        const float dw = __half2float(__ldg(w_d + blk_idx));
        const uint32_t q_arr[4] = {qs_vec.x, qs_vec.y, qs_vec.z, qs_vec.w};
        const MoeQ81Block *ae = act_q8 + static_cast<size_t>(e) * stride_t * kDnQ8Row + lane8 * 2;

        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;

#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int half_b = w >> 1;
            const int off4 = (w & 1) * 4;
            const uint32_t qw = q_arr[w];
            int vi[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                vi[c] = q20_unpack_byte_i8x4((qw >> (8 * c)) & 0xFFu);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if ((mask & (1u << t)) == 0u) continue;
                const MoeQ81Block &xb = ae[t * kDnQ8Row + half_b];
                const int *aq = reinterpret_cast<const int *>(xb.qs) + off4;
                int s = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = __dp4a(vi[c], aq[c], s);
                }
                acc[t] += xb.d * static_cast<float>(s);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] * (acc[t] * dw);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

template <bool IsQ5K, int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q45k_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                   const uint32_t *__restrict__ tok_mask,
                                   const float *__restrict__ tok_w,
                                   const float *__restrict__ act_f32,
                                   float *__restrict__ block_out,
                                   uint32_t qs_off, uint32_t row_stride,
                                   int n_uniq,
                                   const int *__restrict__ d_n_uniq = nullptr,
                                   int t_stride = T,
                                   int t_off = 0) {
    constexpr int kBlkBytes = IsQ5K ? 176 : 144;
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;

    const int b = lane8 >> 2; // 0..1
    const int j = lane8 & 3;  // 0..3

    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;

        const uint8_t *blk_ptr = base + qs_off + static_cast<size_t>(row) * row_stride + b * kBlkBytes;
        const float *ae = act_f32 + static_cast<size_t>(e) * stride_t * Q4_INTER + b * kQK_K + j * 64;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const float val = q45k_chunk_dot_f32<IsQ5K>(blk_ptr, j, ae + t * Q4_INTER);
            out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] * val;
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

// -----------------------------------------------------------------------------
// IQ3_S / IQ4_XS / IQ4_NL down-projection (Q8_1 activations) and Q4_K down w/ Q8_1
// -----------------------------------------------------------------------------
template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_iq3s_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                   const uint32_t *__restrict__ tok_mask,
                                   const float *__restrict__ tok_w,
                                   const MoeQ81Block *__restrict__ act_q8,
                                   float *__restrict__ block_out,
                                   uint32_t qs_off, uint32_t qh_off,
                                   uint32_t sc_off, uint32_t d_off,
                                   int n_uniq,
                                   const int *__restrict__ d_n_uniq = nullptr,
                                   int t_stride = T,
                                   int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int tid = warp_id * kWarp + lane;
    __shared__ uint32_t s_iq3s[512];
    iq3s_load_shared<kWarps * kWarp>(s_iq3s, tid);
    __syncthreads();
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;

    const uint32_t signs_off = iq_signs_off(qh_off, Q4_N_EMBD, kDnQ3Blk);
    const int g = lane8;
    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;
        const uint8_t *w_qs = base + qs_off;
        const uint8_t *w_qh = base + qh_off;
        const uint8_t *w_sg = base + signs_off;
        const int8_t  *w_sc = reinterpret_cast<const int8_t *>(base + sc_off);
        const half    *w_d  = reinterpret_cast<const half *>(base + d_off);

#pragma unroll 1
        for (int sb = 0; sb < kDnQ3Blk; ++sb) {
            const size_t blk = static_cast<size_t>(row) * kDnQ3Blk + sb;
            const uint8_t qhb = w_qh[blk * 8 + g];
            const int sc = static_cast<int>(w_sc[blk * 8 + g]);
            const float dw = __half2float(__ldg(w_d + blk));
            const uint8_t *qs_p = w_qs + blk * 64 + g * 8;
            const uint8_t *sg_p = w_sg + blk * 32 + g * 4;
            uint32_t ww[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                ww[c] = iq3s_code_word(s_iq3s, qs_p[c], qhb, c, sg_p[c >> 1]);
            }
            const MoeQ81Block *ae = act_q8 + static_cast<size_t>(e) * stride_t * kDnQ8Row
                                    + sb * 8 + g;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if ((mask & (1u << t)) == 0u) continue;
                const MoeQ81Block *xb = ae + static_cast<size_t>(t) * kDnQ8Row;
                const int *qi = reinterpret_cast<const int *>(xb->qs);
                int p = 0;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    p = __dp4a(static_cast<int>(ww[c]), qi[c], p);
                }
                out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] *
                              (static_cast<float>(p * sc) * (xb->d * dw));
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_iq4xs_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                    const uint32_t *__restrict__ tok_mask,
                                    const float *__restrict__ tok_w,
                                    const MoeQ81Block *__restrict__ act_q8,
                                    float *__restrict__ block_out,
                                    uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                    int n_uniq,
                                    const int *__restrict__ d_n_uniq = nullptr,
                                    int t_stride = T,
                                    int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;

    const int g = lane8;
    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;
        const uint32_t *w_qs = reinterpret_cast<const uint32_t *>(base + qs_off);
        const int8_t   *w_sc = reinterpret_cast<const int8_t *>(base + sc_off);
        const half     *w_d  = reinterpret_cast<const half *>(base + d_off);

#pragma unroll 1
        for (int sb = 0; sb < kDnQ3Blk; ++sb) {
            const size_t blk = static_cast<size_t>(row) * kDnQ3Blk + sb;
            const int sc = static_cast<int>(w_sc[blk * 8 + g]);
            const float dw = __half2float(__ldg(w_d + blk));
            const uint32_t *qsw = w_qs + blk * 32 + g * 4;
            uint32_t wl[4], wh[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                wl[w] = iq4_nibble_word<0>(qsw[w]);
                wh[w] = iq4_nibble_word<1>(qsw[w]);
            }
            const MoeQ81Block *ae = act_q8 + static_cast<size_t>(e) * stride_t * kDnQ8Row
                                    + sb * 8 + g;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if ((mask & (1u << t)) == 0u) continue;
                const MoeQ81Block *xb = ae + static_cast<size_t>(t) * kDnQ8Row;
                const int *qi = reinterpret_cast<const int *>(xb->qs);
                int p = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    p = __dp4a(static_cast<int>(wl[w]), qi[w], p);
                    p = __dp4a(static_cast<int>(wh[w]), qi[4 + w], p);
                }
                out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] *
                              (static_cast<float>(p * sc) * (xb->d * dw));
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_iq4nl_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                    const uint32_t *__restrict__ tok_mask,
                                    const float *__restrict__ tok_w,
                                    const MoeQ81Block *__restrict__ act_q8,
                                    float *__restrict__ block_out,
                                    uint32_t qs_off, uint32_t d_off,
                                    int n_uniq,
                                    const int *__restrict__ d_n_uniq = nullptr,
                                    int t_stride = T,
                                    int t_off = 0) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;
    constexpr int kNBlkDn = Q4_INTER / kQ8Blk; // 16 blocks/row, 2 per lane8
    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;
        const uint32_t *w_qs = reinterpret_cast<const uint32_t *>(base + qs_off);
        const half     *w_d  = reinterpret_cast<const half *>(base + d_off);

#pragma unroll 1
        for (int bi = 0; bi < 2; ++bi) {
            const int b = lane8 + bi * 8;
            const size_t blk = static_cast<size_t>(row) * kNBlkDn + b;
            const float dw = __half2float(__ldg(w_d + blk));
            uint32_t wl[4], wh[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t q4 = w_qs[blk * 4 + w];
                wl[w] = iq4_nibble_word<0>(q4);
                wh[w] = iq4_nibble_word<1>(q4);
            }
            const MoeQ81Block *ae = act_q8 + static_cast<size_t>(e) * stride_t * kDnQ8Row + b;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if ((mask & (1u << t)) == 0u) continue;
                const MoeQ81Block *xb = ae + static_cast<size_t>(t) * kDnQ8Row;
                const int *qi = reinterpret_cast<const int *>(xb->qs);
                int p = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    p = __dp4a(static_cast<int>(wl[w]), qi[w], p);
                    p = __dp4a(static_cast<int>(wh[w]), qi[4 + w], p);
                }
                out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] *
                              (static_cast<float>(p) * (xb->d * dw));
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q4k_q8_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                     const uint32_t *__restrict__ tok_mask,
                                     const float *__restrict__ tok_w,
                                     const MoeQ81Block *__restrict__ act_q8,
                                     float *__restrict__ block_out,
                                     uint32_t qs_off, uint32_t row_stride,
                                     int n_uniq,
                                     const int *__restrict__ d_n_uniq = nullptr,
                                     int t_stride = T,
                                     int t_off = 0) {
    constexpr int kBlkBytes = 144;
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;
    const int b = lane8 >> 2;
    const int j = lane8 & 3;
    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;
        const uint8_t *blk_ptr = base + qs_off + static_cast<size_t>(row) * row_stride
                               + b * kBlkBytes;
        const uint4 hdr = ld_v4_u32(reinterpret_cast<const uint4 *>(blk_ptr));
        const float2 dd = half2_bits_to_float2(hdr.x);
        int sc0, mn0, sc1, mn1;
        q45k_get_scale_min(2 * j + 0, hdr.y, hdr.z, hdr.w, sc0, mn0);
        q45k_get_scale_min(2 * j + 1, hdr.y, hdr.z, hdr.w, sc1, mn1);
        const float d0 = dd.x * static_cast<float>(sc0);
        const float m0 = dd.y * static_cast<float>(mn0);
        const float d1 = dd.x * static_cast<float>(sc1);
        const float m1 = dd.y * static_cast<float>(mn1);
        const uint32_t *qsw = reinterpret_cast<const uint32_t *>(blk_ptr + 16 + j * 32);
        const MoeQ81Block *ae = act_q8 + static_cast<size_t>(e) * stride_t * kDnQ8Row
                                + b * 8 + j * 2;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block *xb_lo = ae + static_cast<size_t>(t) * kDnQ8Row;
            const MoeQ81Block *xb_hi = xb_lo + 1;
            const int *alo = reinterpret_cast<const int *>(xb_lo->qs);
            const int *ahi = reinterpret_cast<const int *>(xb_hi->qs);
            int pl = 0, ph = 0, sl = 0, sh = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t qw = qsw[w];
                const int ql = static_cast<int>(qw & 0x0F0F0F0Fu);
                const int qh = static_cast<int>((qw >> 4) & 0x0F0F0F0Fu);
                const int xlo = alo[w];
                const int xhi = ahi[w];
                pl = __dp4a(ql, xlo, pl);
                sl = __dp4a(0x01010101, xlo, sl);
                ph = __dp4a(qh, xhi, ph);
                sh = __dp4a(0x01010101, xhi, sh);
            }
            const float val = xb_lo->d * (d0 * static_cast<float>(pl) - m0 * static_cast<float>(sl))
                            + xb_hi->d * (d1 * static_cast<float>(ph) - m1 * static_cast<float>(sh));
            out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] * val;
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

// moe_dn_q4k_q8_kernel with vector loads, same per-lane FP order (bit-exact).
template <int T, bool SLICED = false>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q4k_q8_v4_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                        const uint32_t *__restrict__ tok_mask,
                                        const float *__restrict__ tok_w,
                                        const MoeQ81Block *__restrict__ act_q8,
                                        float *__restrict__ block_out,
                                        uint32_t qs_off, uint32_t row_stride,
                                        int n_uniq,
                                        const int *__restrict__ d_n_uniq = nullptr,
                                        int t_stride = T,
                                        int t_off = 0) {
    constexpr int kBlkBytes = 144;
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int n_eff = d_n_uniq ? min(*d_n_uniq, n_uniq) : n_uniq;
    if (n_eff <= 0) return;
    const int b = lane8 >> 2;
    const int j = lane8 & 3;
    const size_t stride_t = SLICED ? static_cast<size_t>(t_stride) : static_cast<size_t>(T);
    float out_acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) out_acc[t] = 0.0f;

    for (int e = 0; e < n_eff; ++e) {
        const uint32_t mask = SLICED ? ((tok_mask[e] >> t_off) & ((1u << T) - 1u)) : tok_mask[e];
        const uint8_t *base = dn_ptrs[e];
        if (!base || mask == 0u) continue;
        const uint8_t *blk_ptr = base + qs_off + static_cast<size_t>(row) * row_stride
                               + b * kBlkBytes;
        const uint4 hdr = ld_v4_u32(reinterpret_cast<const uint4 *>(blk_ptr));
        const float2 dd = half2_bits_to_float2(hdr.x);
        int sc0, mn0, sc1, mn1;
        q45k_get_scale_min(2 * j + 0, hdr.y, hdr.z, hdr.w, sc0, mn0);
        q45k_get_scale_min(2 * j + 1, hdr.y, hdr.z, hdr.w, sc1, mn1);
        const float d0 = dd.x * static_cast<float>(sc0);
        const float m0 = dd.y * static_cast<float>(mn0);
        const float d1 = dd.x * static_cast<float>(sc1);
        const float m1 = dd.y * static_cast<float>(mn1);
        const uint4 wa = ld_v4_u32(reinterpret_cast<const uint4 *>(blk_ptr + 16 + j * 32));
        const uint4 wb = ld_v4_u32(reinterpret_cast<const uint4 *>(blk_ptr + 32 + j * 32));
        const uint32_t qsw[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const MoeQ81Block *ae = act_q8 + static_cast<size_t>(e) * stride_t * kDnQ8Row
                                + b * 8 + j * 2;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask & (1u << t)) == 0u) continue;
            const MoeQ81Block *xb_lo = ae + static_cast<size_t>(t) * kDnQ8Row;
            const MoeQ81Block *xb_hi = xb_lo + 1;
            // qs is only 8-byte aligned (40B blocks, qs at +8): v2 loads, never v4.
            const int2 *alo = reinterpret_cast<const int2 *>(xb_lo->qs);
            const int2 *ahi = reinterpret_cast<const int2 *>(xb_hi->qs);
            int pl = 0, ph = 0, sl = 0, sh = 0;
#pragma unroll
            for (int w = 0; w < 8; w += 2) {
                const int2 xlo = __ldg(alo + w / 2);
                const int2 xhi = __ldg(ahi + w / 2);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t qw = qsw[w + i];
                    const int ql = static_cast<int>(qw & 0x0F0F0F0Fu);
                    const int qh = static_cast<int>((qw >> 4) & 0x0F0F0F0Fu);
                    const int xl = i ? xlo.y : xlo.x;
                    const int xh = i ? xhi.y : xhi.x;
                    pl = __dp4a(ql, xl, pl);
                    sl = __dp4a(0x01010101, xl, sl);
                    ph = __dp4a(qh, xh, ph);
                    sh = __dp4a(0x01010101, xh, sh);
                }
            }
            const float val = xb_lo->d * (d0 * static_cast<float>(pl) - m0 * static_cast<float>(sl))
                            + xb_hi->d * (d1 * static_cast<float>(ph) - m1 * static_cast<float>(sh));
            out_acc[t] += tok_w[static_cast<size_t>(e) * stride_t + t] * val;
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp8_sum(out_acc[t]);
        if (lane8 == 0) {
            block_out[static_cast<size_t>(t) * Q4_N_EMBD + row] += sum;
        }
    }
}

inline bool iter2_dn_q4k() {
    static const bool on = runtime::env_on(runtime::kEnvIter2DnQ4k, true);
    return on;
}

template <int T, bool SLICED = false>
void launch_gu_t(const LayerExpDescGPU &desc,
                 const uint8_t *const *d_gu_ptrs,
                 const uint32_t *d_tok_mask,
                 const MoeQ81Block *d_x_q8,
                 const float *d_x_f32,
                 float *d_act,
                 MoeQ81Block *d_act_q8,
                 bool fuse_q8,
                 int n_uniq,
                 const int *d_n_uniq,
                 cudaStream_t stream,
                 int t_stride = T,
                 int t_off = 0) {
    if (fuse_q8) {
        dim3 grid((Q4_INTER + kQ8Rows - 1) / kQ8Rows, n_uniq);
        dim3 block32(kWarp, kFusedWarps32);
        dim3 block16(kWarp, kFusedWarps16);
        switch (desc.gate_qtype) {
            case QT_Q3_K:
                moe_gu_q3k_q8_kernel<T, SLICED, kFusedWarps32><<<grid, block32, 0, stream>>>(
                    d_gu_ptrs, d_tok_mask, d_x_q8, d_act_q8,
                    desc.gu_qs_off, desc.gu_hm_off, desc.gu_sc_off, desc.gu_d_off,
                    n_uniq, d_n_uniq, t_stride, t_off);
                break;
            case QT_Q2_K: {
                constexpr int kQ2kWarps = (T > 6) ? kFusedWarps16 : kFusedWarps32;
                moe_gu_q2k_q8_kernel<T, SLICED, kQ2kWarps><<<grid, (T > 6) ? block16 : block32, 0, stream>>>(
                    d_gu_ptrs, d_tok_mask, d_x_q8, d_act_q8,
                    desc.gu_qs_off, desc.gu_sc_off, desc.gu_d_off,
                    n_uniq, d_n_uniq, t_stride, t_off);
                break;
            }
            case QT_Q2_0:
                moe_gu_q20_q8_kernel<T, SLICED, kFusedWarps16><<<grid, block16, 0, stream>>>(
                    d_gu_ptrs, d_tok_mask, d_x_q8, d_act_q8,
                    desc.gu_qs_off, desc.gu_d_off,
                    n_uniq, d_n_uniq, t_stride, t_off);
                break;
            case QT_IQ3_S:
                moe_gu_iq3s_q8_kernel<T, SLICED, kFusedWarps16><<<grid, block16, 0, stream>>>(
                    d_gu_ptrs, d_tok_mask, d_x_q8, d_act_q8,
                    desc.gu_qs_off, desc.gu_hm_off, desc.gu_sc_off, desc.gu_d_off,
                    n_uniq, d_n_uniq, t_stride, t_off);
                break;
            case QT_IQ4_XS:
                moe_gu_iq4xs_q8_kernel<T, SLICED, kFusedWarps16><<<grid, block16, 0, stream>>>(
                    d_gu_ptrs, d_tok_mask, d_x_q8, d_act_q8,
                    desc.gu_qs_off, desc.gu_sc_off, desc.gu_d_off,
                    n_uniq, d_n_uniq, t_stride, t_off);
                break;
            case QT_IQ4_NL:
                moe_gu_iq4nl_q8_kernel<T, SLICED, kFusedWarps16><<<grid, block16, 0, stream>>>(
                    d_gu_ptrs, d_tok_mask, d_x_q8, d_act_q8,
                    desc.gu_qs_off, desc.gu_d_off,
                    n_uniq, d_n_uniq, t_stride, t_off);
                break;
            case QT_Q4_K: {
                const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q4_K, Q4_N_EMBD), 16));
                moe_gu_q45k_q8_kernel<false, T, SLICED, kFusedWarps16><<<grid, block16, 0, stream>>>(
                    d_gu_ptrs, d_tok_mask, d_x_f32, d_x_q8, d_act_q8,
                    desc.gu_qs_off, stride, n_uniq, d_n_uniq, t_stride, t_off);
                break;
            }
            case QT_Q5_K: {
                const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q5_K, Q4_N_EMBD), 16));
                moe_gu_q45k_q8_kernel<true, T, SLICED, kFusedWarps16><<<grid, block16, 0, stream>>>(
                    d_gu_ptrs, d_tok_mask, d_x_f32, d_x_q8, d_act_q8,
                    desc.gu_qs_off, stride, n_uniq, d_n_uniq, t_stride, t_off);
                break;
            }
            default:
                break;
        }
        return;
    }

    dim3 block(kWarp, kWarps);
    dim3 grid((Q4_INTER + kWarps - 1) / kWarps, n_uniq);
    switch (desc.gate_qtype) {
        case QT_Q3_K:
            moe_gu_q3k_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_gu_ptrs, d_tok_mask, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_hm_off, desc.gu_sc_off, desc.gu_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_Q2_K:
            moe_gu_q2k_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_gu_ptrs, d_tok_mask, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_sc_off, desc.gu_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_Q2_0:
            moe_gu_q20_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_gu_ptrs, d_tok_mask, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_IQ3_S:
            moe_gu_iq3s_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_gu_ptrs, d_tok_mask, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_hm_off, desc.gu_sc_off, desc.gu_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_IQ4_XS:
            moe_gu_iq4xs_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_gu_ptrs, d_tok_mask, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_sc_off, desc.gu_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_IQ4_NL:
            moe_gu_iq4nl_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_gu_ptrs, d_tok_mask, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_Q4_K: {
            const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q4_K, Q4_N_EMBD), 16));
            moe_gu_q45k_kernel<false, T, SLICED><<<grid, block, 0, stream>>>(
                d_gu_ptrs, d_tok_mask, d_x_f32, d_x_q8, d_act,
                desc.gu_qs_off, stride, n_uniq, d_n_uniq, t_stride, t_off);
            break;
        }
        case QT_Q5_K: {
            const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q5_K, Q4_N_EMBD), 16));
            moe_gu_q45k_kernel<true, T, SLICED><<<grid, block, 0, stream>>>(
                d_gu_ptrs, d_tok_mask, d_x_f32, d_x_q8, d_act,
                desc.gu_qs_off, stride, n_uniq, d_n_uniq, t_stride, t_off);
            break;
        }
        default:
            break;
    }
}

template <int T, bool SLICED = false>
void launch_dn_t(const LayerExpDescGPU &desc,
                 const uint8_t *const *d_dn_ptrs,
                 const uint32_t *d_tok_mask,
                 const float *d_tok_w,
                 const float *d_act,
                 const MoeQ81Block *d_act_q8,
                 float *d_block_out,
                 int n_uniq,
                 const int *d_n_uniq,
                 cudaStream_t stream,
                 int t_stride = T,
                 int t_off = 0) {
    dim3 block(kWarp, kWarps);
    dim3 grid((Q4_N_EMBD + kWarps * 4 - 1) / (kWarps * 4));
    switch (desc.down_qtype) {
        case QT_Q3_K:
            moe_dn_q3k_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_dn_ptrs, d_tok_mask, d_tok_w, d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_hm_off, desc.dn_sc_off, desc.dn_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_Q2_K:
            moe_dn_q2k_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_dn_ptrs, d_tok_mask, d_tok_w, d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_sc_off, desc.dn_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_Q2_0:
            moe_dn_q20_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_dn_ptrs, d_tok_mask, d_tok_w, d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_IQ3_S:
            moe_dn_iq3s_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_dn_ptrs, d_tok_mask, d_tok_w, d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_hm_off, desc.dn_sc_off, desc.dn_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_IQ4_XS:
            moe_dn_iq4xs_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_dn_ptrs, d_tok_mask, d_tok_w, d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_sc_off, desc.dn_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_IQ4_NL:
            moe_dn_iq4nl_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                d_dn_ptrs, d_tok_mask, d_tok_w, d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_d_off,
                n_uniq, d_n_uniq, t_stride, t_off);
            break;
        case QT_Q4_K: {
            const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q4_K, Q4_INTER), 16));
            if (d_act_q8 && iter2_dn_q4k()) {
                moe_dn_q4k_q8_v4_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                    d_dn_ptrs, d_tok_mask, d_tok_w, d_act_q8, d_block_out,
                    desc.dn_qs_off, stride, n_uniq, d_n_uniq, t_stride, t_off);
            } else if (d_act_q8) {
                moe_dn_q4k_q8_kernel<T, SLICED><<<grid, block, 0, stream>>>(
                    d_dn_ptrs, d_tok_mask, d_tok_w, d_act_q8, d_block_out,
                    desc.dn_qs_off, stride, n_uniq, d_n_uniq, t_stride, t_off);
            } else {
                moe_dn_q45k_kernel<false, T, SLICED><<<grid, block, 0, stream>>>(
                    d_dn_ptrs, d_tok_mask, d_tok_w, d_act, d_block_out,
                    desc.dn_qs_off, stride, n_uniq, d_n_uniq, t_stride, t_off);
            }
            break;
        }
        case QT_Q5_K: {
            const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q5_K, Q4_INTER), 16));
            moe_dn_q45k_kernel<true, T, SLICED><<<grid, block, 0, stream>>>(
                d_dn_ptrs, d_tok_mask, d_tok_w, d_act, d_block_out,
                desc.dn_qs_off, stride, n_uniq, d_n_uniq, t_stride, t_off);
            break;
        }
        default:
            break;
    }
}

// ============================================================================
// Chunked-prefill grouped MoE kernels (pair-list / expert-task layout)
// ============================================================================
__global__ void quant_act_q8_1_pair_kernel(const float *__restrict__ act,
                                           MoeQ81Block *__restrict__ act_q8,
                                           int n_pairs) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int blk = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int p = static_cast<int>(blockIdx.y);
    if (p >= n_pairs || blk >= kDnQ8Row) return;
    const size_t q_idx = static_cast<size_t>(p) * kDnQ8Row + blk;
    const float v = act[static_cast<size_t>(p) * Q4_INTER + blk * kQ8Blk + lane];
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    act_q8[q_idx].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        act_q8[q_idx].d = d;
        act_q8[q_idx].s = sum;
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_q3k_pf_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                     const int *__restrict__ task_ex,
                                     const int *__restrict__ task_off,
                                     const int *__restrict__ task_nt,
                                     const int *__restrict__ pair_tok,
                                     const MoeQ81Block *__restrict__ x_q8,
                                     float *__restrict__ act_out,
                                     uint32_t qs_off, uint32_t hm_off,
                                     uint32_t sc_off, uint32_t d_off,
                                     int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int task = static_cast<int>(blockIdx.y);
    if (task >= n_tasks || r >= Q4_INTER) return;
    const int e = task_ex[task];
    const int off = task_off[task];
    const int nt = task_nt[task];
    const uint8_t *base = gu_ptrs[e];
    if (!base || nt <= 0) return;

    const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
    const uint4 *w_hm = reinterpret_cast<const uint4 *>(base + hm_off);
    const uint4 *w_sc = reinterpret_cast<const uint4 *>(base + sc_off);
    const half  *w_d  = reinterpret_cast<const half  *>(base + d_off);

    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;
    const int b = lane >> 2;
    const int sub = lane & 3;
    const int half_id = sub >> 1;
    const int qhi = sub & 1;

    const size_t g_blk = g_row * kGuQ3Blk + b;
    const size_t u_blk = u_row * kGuQ3Blk + b;

    const uint4 g_qs = ld_v4_u32(w_qs + g_row * 32 + lane);
    const uint4 g_hm = ld_v4_u32(w_hm + g_blk * 2 + qhi);
    const uint4 g_sc_vec = ld_v4_u32(w_sc + g_blk);
    const float g_d3 = __half2float(__ldg(w_d + g_blk));

    const uint4 u_qs = ld_v4_u32(w_qs + u_row * 32 + lane);
    const uint4 u_hm = ld_v4_u32(w_hm + u_blk * 2 + qhi);
    const uint4 u_sc_vec = ld_v4_u32(w_sc + u_blk);
    const float u_d3 = __half2float(__ldg(w_d + u_blk));

    int g_sc[4], u_sc[4];
    q3k_extract_scales4(g_sc_vec, half_id, qhi, g_sc);
    q3k_extract_scales4(u_sc_vec, half_id, qhi, u_sc);

    const uint32_t g_qs_arr[4] = {g_qs.x, g_qs.y, g_qs.z, g_qs.w};
    const uint32_t g_hm_arr[4] = {g_hm.x, g_hm.y, g_hm.z, g_hm.w};
    const uint32_t u_qs_arr[4] = {u_qs.x, u_qs.y, u_qs.z, u_qs.w};
    const uint32_t u_hm_arr[4] = {u_hm.x, u_hm.y, u_hm.z, u_hm.w};

    float g_acc[TT], u_acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int lane4 = qhi * 4 + k;
        int g_vi[4], u_vi[4];
        q3k_unpack_4_lop3(g_qs_arr[k], g_hm_arr[k], half_id, g_vi);
        q3k_unpack_4_lop3(u_qs_arr[k], u_hm_arr[k], half_id, u_vi);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int tok = pair_tok[off + t];
            const MoeQ81Block *xb0 = x_q8 + static_cast<size_t>(tok) * kGuQ8Row
                                     + b * 8 + half_id * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int act = reinterpret_cast<const int *>(xb0[j].qs)[lane4];
                const float d8 = xb0[j].d;
                g_acc[t] += d8 * static_cast<float>(__dp4a(g_vi[j], act, 0) * g_sc[j]);
                u_acc[t] += d8 * static_cast<float>(__dp4a(u_vi[j], act, 0) * u_sc[j]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= nt) break;
        const float gs = warp_sum(g_acc[t] * g_d3);
        const float us = warp_sum(u_acc[t] * u_d3);
        if (lane == 0) {
            act_out[(static_cast<size_t>(off + t)) * Q4_INTER + r] = silu_f32(gs) * us;
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_q2k_pf_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                     const int *__restrict__ task_ex,
                                     const int *__restrict__ task_off,
                                     const int *__restrict__ task_nt,
                                     const int *__restrict__ pair_tok,
                                     const MoeQ81Block *__restrict__ x_q8,
                                     float *__restrict__ act_out,
                                     uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                     int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int task = static_cast<int>(blockIdx.y);
    if (task >= n_tasks || r >= Q4_INTER) return;
    const int e = task_ex[task];
    const int off = task_off[task];
    const int nt = task_nt[task];
    const uint8_t *base = gu_ptrs[e];
    if (!base || nt <= 0) return;

    const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
    const uint4 *w_sc = reinterpret_cast<const uint4 *>(base + sc_off);
    const half2 *w_d  = reinterpret_cast<const half2 *>(base + d_off);

    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;
    const int b = lane >> 2;
    const int sub = lane & 3;
    const int half = sub >> 1;
    const int qhi = sub & 1;

    const size_t g_blk = g_row * kGuQ3Blk + b;
    const size_t u_blk = u_row * kGuQ3Blk + b;

    const uint4 g_qs = ld_v4_u32(w_qs + g_row * 32 + lane);
    const uint4 g_sc_vec = ld_v4_u32(w_sc + g_blk);
    const float2 g_dd = __half22float2(__ldg(w_d + g_blk));

    const uint4 u_qs = ld_v4_u32(w_qs + u_row * 32 + lane);
    const uint4 u_sc_vec = ld_v4_u32(w_sc + u_blk);
    const float2 u_dd = __half22float2(__ldg(w_d + u_blk));

    int g_sc[4], g_mn[4], u_sc[4], u_mn[4];
    q2k_extract_sc_mn4(g_sc_vec, half, qhi, g_sc, g_mn);
    q2k_extract_sc_mn4(u_sc_vec, half, qhi, u_sc, u_mn);

    const uint32_t g_qs_arr[4] = {g_qs.x, g_qs.y, g_qs.z, g_qs.w};
    const uint32_t u_qs_arr[4] = {u_qs.x, u_qs.y, u_qs.z, u_qs.w};

    float g_pos[TT], g_neg[TT], u_pos[TT], u_neg[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        g_pos[t] = 0.0f; g_neg[t] = 0.0f; u_pos[t] = 0.0f; u_neg[t] = 0.0f;
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int lane4 = qhi * 4 + k;
        const uint32_t g_w = g_qs_arr[k];
        const uint32_t u_w = u_qs_arr[k];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int tok = pair_tok[off + t];
            const MoeQ81Block *xb0 = x_q8 + static_cast<size_t>(tok) * kGuQ8Row
                                     + b * 8 + half * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int act = reinterpret_cast<const int *>(xb0[j].qs)[lane4];
                const float d8 = xb0[j].d;
                const int sum_a = __dp4a(0x01010101, act, 0);
                const int gq = static_cast<int>((g_w >> (2 * j)) & 0x03030303u);
                const int uq = static_cast<int>((u_w >> (2 * j)) & 0x03030303u);
                g_pos[t] += d8 * static_cast<float>(__dp4a(gq, act, 0) * g_sc[j]);
                g_neg[t] += d8 * static_cast<float>(sum_a * g_mn[j]);
                u_pos[t] += d8 * static_cast<float>(__dp4a(uq, act, 0) * u_sc[j]);
                u_neg[t] += d8 * static_cast<float>(sum_a * u_mn[j]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= nt) break;
        const float gs = warp_sum(g_dd.x * g_pos[t] - g_dd.y * g_neg[t]);
        const float us = warp_sum(u_dd.x * u_pos[t] - u_dd.y * u_neg[t]);
        if (lane == 0) {
            act_out[(static_cast<size_t>(off + t)) * Q4_INTER + r] = silu_f32(gs) * us;
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_q20_pf_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                     const int *__restrict__ task_ex,
                                     const int *__restrict__ task_off,
                                     const int *__restrict__ task_nt,
                                     const int *__restrict__ pair_tok,
                                     const MoeQ81Block *__restrict__ x_q8,
                                     float *__restrict__ act_out,
                                     uint32_t qs_off, uint32_t d_off,
                                     int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int task = static_cast<int>(blockIdx.y);
    if (task >= n_tasks || r >= Q4_INTER) return;
    const int e = task_ex[task];
    const int off = task_off[task];
    const int nt = task_nt[task];
    const uint8_t *base = gu_ptrs[e];
    if (!base || nt <= 0) return;

    const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
    const half  *w_d  = reinterpret_cast<const half  *>(base + d_off);

    const size_t g_idx = (static_cast<size_t>(r) * 2)     * kGuQ20Blk + lane;
    const size_t u_idx = (static_cast<size_t>(r) * 2 + 1) * kGuQ20Blk + lane;

    const uint4 g_qs = ld_v4_u32(w_qs + g_idx);
    const uint4 u_qs = ld_v4_u32(w_qs + u_idx);
    const float g_dw = __half2float(__ldg(w_d + g_idx));
    const float u_dw = __half2float(__ldg(w_d + u_idx));
    const uint32_t g_arr[4] = {g_qs.x, g_qs.y, g_qs.z, g_qs.w};
    const uint32_t u_arr[4] = {u_qs.x, u_qs.y, u_qs.z, u_qs.w};

    float g_acc[TT], u_acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int half_b = w >> 1;
        const int off4 = (w & 1) * 4;
        const uint32_t gw = g_arr[w];
        const uint32_t uw = u_arr[w];
        int g_vi[4], u_vi[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            g_vi[c] = q20_unpack_byte_i8x4((gw >> (8 * c)) & 0xFFu);
            u_vi[c] = q20_unpack_byte_i8x4((uw >> (8 * c)) & 0xFFu);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int tok = pair_tok[off + t];
            const MoeQ81Block &xb = x_q8[static_cast<size_t>(tok) * kGuQ8Row + lane * 2 + half_b];
            const int *aq = reinterpret_cast<const int *>(xb.qs) + off4;
            int gs = 0, us = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                gs = __dp4a(g_vi[c], aq[c], gs);
                us = __dp4a(u_vi[c], aq[c], us);
            }
            g_acc[t] += xb.d * static_cast<float>(gs);
            u_acc[t] += xb.d * static_cast<float>(us);
        }
    }

#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= nt) break;
        const float gs = warp_sum(g_acc[t] * g_dw);
        const float us = warp_sum(u_acc[t] * u_dw);
        if (lane == 0) {
            act_out[(static_cast<size_t>(off + t)) * Q4_INTER + r] = silu_f32(gs) * us;
        }
    }
}

template <bool IsQ5K, int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_q45k_pf_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                      const int *__restrict__ task_ex,
                                      const int *__restrict__ task_off,
                                      const int *__restrict__ task_nt,
                                      const int *__restrict__ pair_tok,
                                      const float *__restrict__ x_f32,
                                      float *__restrict__ act_out,
                                      uint32_t qs_off, uint32_t row_stride,
                                      int n_tasks) {
    constexpr int kBlkBytes = IsQ5K ? 176 : 144;
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int task = static_cast<int>(blockIdx.y);
    if (task >= n_tasks || r >= Q4_INTER) return;
    const int e = task_ex[task];
    const int off = task_off[task];
    const int nt = task_nt[task];
    const uint8_t *base = gu_ptrs[e];
    if (!base || nt <= 0) return;

    const int b = lane >> 2;
    const int j = lane & 3;
    const uint8_t *g_blk = base + qs_off + static_cast<size_t>(2 * r)     * row_stride + b * kBlkBytes;
    const uint8_t *u_blk = base + qs_off + static_cast<size_t>(2 * r + 1) * row_stride + b * kBlkBytes;
    for (int t = 0; t < nt; ++t) {
        const int tok = pair_tok[off + t];
        const float *xp = x_f32 + static_cast<size_t>(tok) * Q4_N_EMBD + b * kQK_K + j * 64;
        const float g = q45k_chunk_dot_f32<IsQ5K>(g_blk, j, xp);
        const float u = q45k_chunk_dot_f32<IsQ5K>(u_blk, j, xp);
        const float gs = warp_sum(g);
        const float us = warp_sum(u);
        if (lane == 0) {
            act_out[(static_cast<size_t>(off + t)) * Q4_INTER + r] = silu_f32(gs) * us;
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_iq3s_pf_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                      const int *__restrict__ task_ex,
                                      const int *__restrict__ task_off,
                                      const int *__restrict__ task_nt,
                                      const int *__restrict__ pair_tok,
                                      const MoeQ81Block *__restrict__ x_q8,
                                      float *__restrict__ act_out,
                                      uint32_t qs_off, uint32_t qh_off,
                                      uint32_t sc_off, uint32_t d_off,
                                      int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int tid = warp_id * kWarp + lane;
    __shared__ uint32_t s_iq3s[512];
    iq3s_load_shared<kWarps * kWarp>(s_iq3s, tid);
    __syncthreads();
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int task = static_cast<int>(blockIdx.y);
    if (task >= n_tasks || r >= Q4_INTER) return;
    const int e = task_ex[task];
    const int off = task_off[task];
    const int nt = task_nt[task];
    const uint8_t *base = gu_ptrs[e];
    if (!base || nt <= 0) return;

    const uint32_t signs_off = iq_signs_off(qh_off, 2u * Q4_INTER, kGuQ3Blk);
    const uint8_t *w_qs = base + qs_off;
    const uint8_t *w_qh = base + qh_off;
    const uint8_t *w_sg = base + signs_off;
    const int8_t  *w_sc = reinterpret_cast<const int8_t *>(base + sc_off);
    const half    *w_d  = reinterpret_cast<const half *>(base + d_off);
    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;
    const int g = lane >> 2;
    const int sub = lane & 3;

    float g_acc[TT], u_acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

#pragma unroll 1
    for (int sb = 0; sb < kGuQ3Blk; ++sb) {
        const size_t g_blk = g_row * kGuQ3Blk + sb;
        const size_t u_blk = u_row * kGuQ3Blk + sb;
        const float gd = __half2float(__ldg(w_d + g_blk));
        const float ud = __half2float(__ldg(w_d + u_blk));
        const int gsc = static_cast<int>(w_sc[g_blk * 8 + g]);
        const int usc = static_cast<int>(w_sc[u_blk * 8 + g]);
        const uint8_t g_qhb = w_qh[g_blk * 8 + g];
        const uint8_t u_qhb = w_qh[u_blk * 8 + g];
        const uint32_t g_qs2 = static_cast<uint32_t>(w_qs[g_blk * 64 + 2 * lane])
                             | (static_cast<uint32_t>(w_qs[g_blk * 64 + 2 * lane + 1]) << 8);
        const uint32_t u_qs2 = static_cast<uint32_t>(w_qs[u_blk * 64 + 2 * lane])
                             | (static_cast<uint32_t>(w_qs[u_blk * 64 + 2 * lane + 1]) << 8);
        const uint8_t g_sgb = w_sg[g_blk * 32 + lane];
        const uint8_t u_sgb = w_sg[u_blk * 32 + lane];
        const uint32_t gw0 = iq3s_code_word(s_iq3s, static_cast<uint8_t>(g_qs2 & 0xFFu), g_qhb, 2 * sub, g_sgb);
        const uint32_t gw1 = iq3s_code_word(s_iq3s, static_cast<uint8_t>(g_qs2 >> 8), g_qhb, 2 * sub + 1, g_sgb);
        const uint32_t uw0 = iq3s_code_word(s_iq3s, static_cast<uint8_t>(u_qs2 & 0xFFu), u_qhb, 2 * sub, u_sgb);
        const uint32_t uw1 = iq3s_code_word(s_iq3s, static_cast<uint8_t>(u_qs2 >> 8), u_qhb, 2 * sub + 1, u_sgb);

#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int tok = pair_tok[off + t];
            const MoeQ81Block *xb = x_q8 + static_cast<size_t>(tok) * kGuQ8Row
                                    + sb * 8 + g;
            const int *qi = reinterpret_cast<const int *>(xb->qs);
            const int qlo = qi[sub * 2 + 0];
            const int qhi = qi[sub * 2 + 1];
            const int gp = __dp4a(static_cast<int>(gw0), qlo, 0)
                         + __dp4a(static_cast<int>(gw1), qhi, 0);
            const int up = __dp4a(static_cast<int>(uw0), qlo, 0)
                         + __dp4a(static_cast<int>(uw1), qhi, 0);
            const float dxd = xb->d;
            g_acc[t] += static_cast<float>(gp * gsc) * (dxd * gd);
            u_acc[t] += static_cast<float>(up * usc) * (dxd * ud);
        }
    }

#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= nt) break;
        const float gs = warp_sum(g_acc[t]);
        const float us = warp_sum(u_acc[t]);
        if (lane == 0) {
            act_out[static_cast<size_t>(off + t) * Q4_INTER + r] = silu_f32(gs) * us;
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_iq4xs_pf_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                       const int *__restrict__ task_ex,
                                       const int *__restrict__ task_off,
                                       const int *__restrict__ task_nt,
                                       const int *__restrict__ pair_tok,
                                       const MoeQ81Block *__restrict__ x_q8,
                                       float *__restrict__ act_out,
                                       uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                       int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int task = static_cast<int>(blockIdx.y);
    if (task >= n_tasks || r >= Q4_INTER) return;
    const int e = task_ex[task];
    const int off = task_off[task];
    const int nt = task_nt[task];
    const uint8_t *base = gu_ptrs[e];
    if (!base || nt <= 0) return;

    const uint32_t *w_qs = reinterpret_cast<const uint32_t *>(base + qs_off);
    const int8_t   *w_sc = reinterpret_cast<const int8_t *>(base + sc_off);
    const half     *w_d  = reinterpret_cast<const half *>(base + d_off);
    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;
    const int g = lane >> 2;
    const int sub = lane & 3;

    float g_acc[TT], u_acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

#pragma unroll 1
    for (int sb = 0; sb < kGuQ3Blk; ++sb) {
        const size_t g_blk = g_row * kGuQ3Blk + sb;
        const size_t u_blk = u_row * kGuQ3Blk + sb;
        const float gd = __half2float(__ldg(w_d + g_blk));
        const float ud = __half2float(__ldg(w_d + u_blk));
        const int gsc = static_cast<int>(w_sc[g_blk * 8 + g]);
        const int usc = static_cast<int>(w_sc[u_blk * 8 + g]);
        const uint32_t g_qs4 = w_qs[g_blk * 32 + g * 4 + sub];
        const uint32_t u_qs4 = w_qs[u_blk * 32 + g * 4 + sub];
        const uint32_t gwl = iq4_nibble_word<0>(g_qs4);
        const uint32_t gwh = iq4_nibble_word<1>(g_qs4);
        const uint32_t uwl = iq4_nibble_word<0>(u_qs4);
        const uint32_t uwh = iq4_nibble_word<1>(u_qs4);

#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int tok = pair_tok[off + t];
            const MoeQ81Block *xb = x_q8 + static_cast<size_t>(tok) * kGuQ8Row
                                    + sb * 8 + g;
            const int *qi = reinterpret_cast<const int *>(xb->qs);
            const int qlo = qi[sub];
            const int qhi = qi[4 + sub];
            const int gp = __dp4a(static_cast<int>(gwl), qlo, 0)
                         + __dp4a(static_cast<int>(gwh), qhi, 0);
            const int up = __dp4a(static_cast<int>(uwl), qlo, 0)
                         + __dp4a(static_cast<int>(uwh), qhi, 0);
            const float dxd = xb->d;
            g_acc[t] += static_cast<float>(gp * gsc) * (dxd * gd);
            u_acc[t] += static_cast<float>(up * usc) * (dxd * ud);
        }
    }

#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= nt) break;
        const float gs = warp_sum(g_acc[t]);
        const float us = warp_sum(u_acc[t]);
        if (lane == 0) {
            act_out[static_cast<size_t>(off + t) * Q4_INTER + r] = silu_f32(gs) * us;
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_gu_iq4nl_pf_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                       const int *__restrict__ task_ex,
                                       const int *__restrict__ task_off,
                                       const int *__restrict__ task_nt,
                                       const int *__restrict__ pair_tok,
                                       const MoeQ81Block *__restrict__ x_q8,
                                       float *__restrict__ act_out,
                                       uint32_t qs_off, uint32_t d_off,
                                       int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int task = static_cast<int>(blockIdx.y);
    if (task >= n_tasks || r >= Q4_INTER) return;
    const int e = task_ex[task];
    const int off = task_off[task];
    const int nt = task_nt[task];
    const uint8_t *base = gu_ptrs[e];
    if (!base || nt <= 0) return;

    const uint32_t *w_qs = reinterpret_cast<const uint32_t *>(base + qs_off);
    const half     *w_d  = reinterpret_cast<const half *>(base + d_off);
    constexpr int kNBlk = Q4_N_EMBD / kQ8Blk;
    const size_t g_row = static_cast<size_t>(r) * 2;
    const size_t u_row = g_row + 1;

    float g_acc[TT], u_acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

#pragma unroll 1
    for (int bi = 0; bi < 2; ++bi) {
        const int b = lane + bi * 32;
        const size_t g_blk = g_row * kNBlk + b;
        const size_t u_blk = u_row * kNBlk + b;
        const float gd = __half2float(__ldg(w_d + g_blk));
        const float ud = __half2float(__ldg(w_d + u_blk));
        const uint32_t gqs[4] = {w_qs[g_blk * 4 + 0], w_qs[g_blk * 4 + 1],
                                 w_qs[g_blk * 4 + 2], w_qs[g_blk * 4 + 3]};
        const uint32_t uqs[4] = {w_qs[u_blk * 4 + 0], w_qs[u_blk * 4 + 1],
                                 w_qs[u_blk * 4 + 2], w_qs[u_blk * 4 + 3]};
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int tok = pair_tok[off + t];
            const MoeQ81Block *xb = x_q8 + static_cast<size_t>(tok) * kGuQ8Row + b;
            const int *qi = reinterpret_cast<const int *>(xb->qs);
            int gp = 0, up = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                gp = __dp4a(static_cast<int>(iq4_nibble_word<0>(gqs[w])), qi[w], gp);
                gp = __dp4a(static_cast<int>(iq4_nibble_word<1>(gqs[w])), qi[4 + w], gp);
                up = __dp4a(static_cast<int>(iq4_nibble_word<0>(uqs[w])), qi[w], up);
                up = __dp4a(static_cast<int>(iq4_nibble_word<1>(uqs[w])), qi[4 + w], up);
            }
            const float dxd = xb->d;
            g_acc[t] += static_cast<float>(gp) * (dxd * gd);
            u_acc[t] += static_cast<float>(up) * (dxd * ud);
        }
    }

#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= nt) break;
        const float gs = warp_sum(g_acc[t]);
        const float us = warp_sum(u_acc[t]);
        if (lane == 0) {
            act_out[static_cast<size_t>(off + t) * Q4_INTER + r] = silu_f32(gs) * us;
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q3k_pf_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                     const int *__restrict__ task_ex,
                                     const int *__restrict__ task_off,
                                     const int *__restrict__ task_nt,
                                     const int *__restrict__ pair_tok,
                                     const float *__restrict__ pair_w,
                                     const MoeQ81Block *__restrict__ act_q8,
                                     float *__restrict__ block_out,
                                     uint32_t qs_off, uint32_t hm_off,
                                     uint32_t sc_off, uint32_t d_off,
                                     int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;

    const int b = lane8 >> 2;
    const int sub = lane8 & 3;
    const int half_id = sub >> 1;
    const int qhi = sub & 1;
    const size_t blk = static_cast<size_t>(row) * kDnQ3Blk + b;

    for (int ti = 0; ti < n_tasks; ++ti) {
        const int e = task_ex[ti];
        const uint8_t *base = dn_ptrs[e];
        if (!base) continue;
        const int off = task_off[ti];
        const int nt = task_nt[ti];
        if (nt <= 0) continue;

        const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
        const uint4 *w_hm = reinterpret_cast<const uint4 *>(base + hm_off);
        const uint4 *w_sc = reinterpret_cast<const uint4 *>(base + sc_off);
        const __half *w_d = reinterpret_cast<const __half *>(base + d_off);

        const uint4 qs_vec = ld_v4_u32(w_qs + static_cast<size_t>(row) * 8 + lane8);
        const uint4 hm_vec = ld_v4_u32(w_hm + blk * 2 + qhi);
        const uint4 sc_vec = ld_v4_u32(w_sc + blk);
        const float d3 = __half2float(__ldg(w_d + blk));

        int sc[4];
        q3k_extract_scales4(sc_vec, half_id, qhi, sc);
        const uint32_t qs_arr[4] = {qs_vec.x, qs_vec.y, qs_vec.z, qs_vec.w};
        const uint32_t hm_arr[4] = {hm_vec.x, hm_vec.y, hm_vec.z, hm_vec.w};

        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int lane4 = qhi * 4 + k;
            int vi[4];
            q3k_unpack_4_lop3(qs_arr[k], hm_arr[k], half_id, vi);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= nt) break;
                const int p = off + t;
                const MoeQ81Block *xb0 = act_q8 + static_cast<size_t>(p) * kDnQ8Row
                                         + b * 8 + half_id * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int act = reinterpret_cast<const int *>(xb0[j].qs)[lane4];
                    const float d8 = xb0[j].d;
                    acc[t] += d8 * static_cast<float>(__dp4a(vi[j], act, 0) * sc[j]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int p = off + t;
            const float sum = warp8_sum(acc[t] * d3);
            if (lane8 == 0) {
                const int tok = pair_tok[p];
                block_out[static_cast<size_t>(tok) * Q4_N_EMBD + row] += pair_w[p] * sum;
            }
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q2k_pf_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                     const int *__restrict__ task_ex,
                                     const int *__restrict__ task_off,
                                     const int *__restrict__ task_nt,
                                     const int *__restrict__ pair_tok,
                                     const float *__restrict__ pair_w,
                                     const MoeQ81Block *__restrict__ act_q8,
                                     float *__restrict__ block_out,
                                     uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                     int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;

    const int b = lane8 >> 2;
    const int sub = lane8 & 3;
    const int half = sub >> 1;
    const int qhi = sub & 1;
    const size_t blk = static_cast<size_t>(row) * kDnQ3Blk + b;

    for (int ti = 0; ti < n_tasks; ++ti) {
        const int e = task_ex[ti];
        const uint8_t *base = dn_ptrs[e];
        if (!base) continue;
        const int off = task_off[ti];
        const int nt = task_nt[ti];
        if (nt <= 0) continue;

        const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
        const uint4 *w_sc = reinterpret_cast<const uint4 *>(base + sc_off);
        const half2 *w_d  = reinterpret_cast<const half2 *>(base + d_off);

        const uint4 qs_vec = ld_v4_u32(w_qs + static_cast<size_t>(row) * 8 + lane8);
        const uint4 sc_vec = ld_v4_u32(w_sc + blk);
        const float2 dd = __half22float2(__ldg(w_d + blk));

        int sc[4], mn[4];
        q2k_extract_sc_mn4(sc_vec, half, qhi, sc, mn);
        const uint32_t qs_arr[4] = {qs_vec.x, qs_vec.y, qs_vec.z, qs_vec.w};

        float pos[TT], neg[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) { pos[t] = 0.0f; neg[t] = 0.0f; }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int lane4 = qhi * 4 + k;
            const uint32_t qw = qs_arr[k];
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= nt) break;
                const int p = off + t;
                const MoeQ81Block *xb0 = act_q8 + static_cast<size_t>(p) * kDnQ8Row
                                         + b * 8 + half * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int act = reinterpret_cast<const int *>(xb0[j].qs)[lane4];
                    const float d8 = xb0[j].d;
                    const int qv = static_cast<int>((qw >> (2 * j)) & 0x03030303u);
                    const int sa = __dp4a(0x01010101, act, 0);
                    pos[t] += d8 * static_cast<float>(__dp4a(qv, act, 0) * sc[j]);
                    neg[t] += d8 * static_cast<float>(sa * mn[j]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int p = off + t;
            const float sum = warp8_sum(dd.x * pos[t] - dd.y * neg[t]);
            if (lane8 == 0) {
                const int tok = pair_tok[p];
                block_out[static_cast<size_t>(tok) * Q4_N_EMBD + row] += pair_w[p] * sum;
            }
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q20_pf_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                     const int *__restrict__ task_ex,
                                     const int *__restrict__ task_off,
                                     const int *__restrict__ task_nt,
                                     const int *__restrict__ pair_tok,
                                     const float *__restrict__ pair_w,
                                     const MoeQ81Block *__restrict__ act_q8,
                                     float *__restrict__ block_out,
                                     uint32_t qs_off, uint32_t d_off,
                                     int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const size_t blk_idx = static_cast<size_t>(row) * kDnQ20Blk + lane8;

    for (int ti = 0; ti < n_tasks; ++ti) {
        const int e = task_ex[ti];
        const uint8_t *base = dn_ptrs[e];
        if (!base) continue;
        const int off = task_off[ti];
        const int nt = task_nt[ti];
        if (nt <= 0) continue;

        const uint4 *w_qs = reinterpret_cast<const uint4 *>(base + qs_off);
        const half  *w_d  = reinterpret_cast<const half  *>(base + d_off);
        const uint4 qs_vec = ld_v4_u32(w_qs + blk_idx);
        const float dw = __half2float(__ldg(w_d + blk_idx));
        const uint32_t q_arr[4] = {qs_vec.x, qs_vec.y, qs_vec.z, qs_vec.w};

        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int half_b = w >> 1;
            const int off4 = (w & 1) * 4;
            const uint32_t qw = q_arr[w];
            int vi[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                vi[c] = q20_unpack_byte_i8x4((qw >> (8 * c)) & 0xFFu);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= nt) break;
                const int p = off + t;
                const MoeQ81Block &xb = act_q8[static_cast<size_t>(p) * kDnQ8Row + lane8 * 2 + half_b];
                const int *aq = reinterpret_cast<const int *>(xb.qs) + off4;
                int s = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) s = __dp4a(vi[c], aq[c], s);
                acc[t] += xb.d * static_cast<float>(s);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int p = off + t;
            const float sum = warp8_sum(acc[t] * dw);
            if (lane8 == 0) {
                const int tok = pair_tok[p];
                block_out[static_cast<size_t>(tok) * Q4_N_EMBD + row] += pair_w[p] * sum;
            }
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_iq3s_pf_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                      const int *__restrict__ task_ex,
                                      const int *__restrict__ task_off,
                                      const int *__restrict__ task_nt,
                                      const int *__restrict__ pair_tok,
                                      const float *__restrict__ pair_w,
                                      const MoeQ81Block *__restrict__ act_q8,
                                      float *__restrict__ block_out,
                                      uint32_t qs_off, uint32_t qh_off,
                                      uint32_t sc_off, uint32_t d_off,
                                      int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int tid = warp_id * kWarp + lane;
    __shared__ uint32_t s_iq3s[512];
    iq3s_load_shared<kWarps * kWarp>(s_iq3s, tid);
    __syncthreads();
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const uint32_t signs_off = iq_signs_off(qh_off, Q4_N_EMBD, kDnQ3Blk);
    const int g = lane8;

    for (int ti = 0; ti < n_tasks; ++ti) {
        const int e = task_ex[ti];
        const uint8_t *base = dn_ptrs[e];
        if (!base) continue;
        const int off = task_off[ti];
        const int nt = task_nt[ti];
        if (nt <= 0) continue;
        const uint8_t *w_qs = base + qs_off;
        const uint8_t *w_qh = base + qh_off;
        const uint8_t *w_sg = base + signs_off;
        const int8_t  *w_sc = reinterpret_cast<const int8_t *>(base + sc_off);
        const half    *w_d  = reinterpret_cast<const half *>(base + d_off);

        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.0f;

#pragma unroll 1
        for (int sb = 0; sb < kDnQ3Blk; ++sb) {
            const size_t blk = static_cast<size_t>(row) * kDnQ3Blk + sb;
            const uint8_t qhb = w_qh[blk * 8 + g];
            const int sc = static_cast<int>(w_sc[blk * 8 + g]);
            const float dw = __half2float(__ldg(w_d + blk));
            const uint8_t *qs_p = w_qs + blk * 64 + g * 8;
            const uint8_t *sg_p = w_sg + blk * 32 + g * 4;
            uint32_t ww[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                ww[c] = iq3s_code_word(s_iq3s, qs_p[c], qhb, c, sg_p[c >> 1]);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= nt) break;
                const int p = off + t;
                const MoeQ81Block *xb = act_q8 + static_cast<size_t>(p) * kDnQ8Row
                                        + sb * 8 + g;
                const int *qi = reinterpret_cast<const int *>(xb->qs);
                int dot = 0;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    dot = __dp4a(static_cast<int>(ww[c]), qi[c], dot);
                }
                acc[t] += static_cast<float>(dot * sc) * (xb->d * dw);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int p = off + t;
            const float sum = warp8_sum(acc[t]);
            if (lane8 == 0) {
                const int tok = pair_tok[p];
                block_out[static_cast<size_t>(tok) * Q4_N_EMBD + row] += pair_w[p] * sum;
            }
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_iq4xs_pf_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                       const int *__restrict__ task_ex,
                                       const int *__restrict__ task_off,
                                       const int *__restrict__ task_nt,
                                       const int *__restrict__ pair_tok,
                                       const float *__restrict__ pair_w,
                                       const MoeQ81Block *__restrict__ act_q8,
                                       float *__restrict__ block_out,
                                       uint32_t qs_off, uint32_t sc_off, uint32_t d_off,
                                       int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int g = lane8;

    for (int ti = 0; ti < n_tasks; ++ti) {
        const int e = task_ex[ti];
        const uint8_t *base = dn_ptrs[e];
        if (!base) continue;
        const int off = task_off[ti];
        const int nt = task_nt[ti];
        if (nt <= 0) continue;
        const uint32_t *w_qs = reinterpret_cast<const uint32_t *>(base + qs_off);
        const int8_t   *w_sc = reinterpret_cast<const int8_t *>(base + sc_off);
        const half     *w_d  = reinterpret_cast<const half *>(base + d_off);

        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.0f;

#pragma unroll 1
        for (int sb = 0; sb < kDnQ3Blk; ++sb) {
            const size_t blk = static_cast<size_t>(row) * kDnQ3Blk + sb;
            const int sc = static_cast<int>(w_sc[blk * 8 + g]);
            const float dw = __half2float(__ldg(w_d + blk));
            const uint32_t *qsw = w_qs + blk * 32 + g * 4;
            uint32_t wl[4], wh[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                wl[w] = iq4_nibble_word<0>(qsw[w]);
                wh[w] = iq4_nibble_word<1>(qsw[w]);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= nt) break;
                const int p = off + t;
                const MoeQ81Block *xb = act_q8 + static_cast<size_t>(p) * kDnQ8Row
                                        + sb * 8 + g;
                const int *qi = reinterpret_cast<const int *>(xb->qs);
                int dot = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dot = __dp4a(static_cast<int>(wl[w]), qi[w], dot);
                    dot = __dp4a(static_cast<int>(wh[w]), qi[4 + w], dot);
                }
                acc[t] += static_cast<float>(dot * sc) * (xb->d * dw);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int p = off + t;
            const float sum = warp8_sum(acc[t]);
            if (lane8 == 0) {
                const int tok = pair_tok[p];
                block_out[static_cast<size_t>(tok) * Q4_N_EMBD + row] += pair_w[p] * sum;
            }
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_iq4nl_pf_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                       const int *__restrict__ task_ex,
                                       const int *__restrict__ task_off,
                                       const int *__restrict__ task_nt,
                                       const int *__restrict__ pair_tok,
                                       const float *__restrict__ pair_w,
                                       const MoeQ81Block *__restrict__ act_q8,
                                       float *__restrict__ block_out,
                                       uint32_t qs_off, uint32_t d_off,
                                       int n_tasks) {
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    constexpr int kNBlkDn = Q4_INTER / kQ8Blk;

    for (int ti = 0; ti < n_tasks; ++ti) {
        const int e = task_ex[ti];
        const uint8_t *base = dn_ptrs[e];
        if (!base) continue;
        const int off = task_off[ti];
        const int nt = task_nt[ti];
        if (nt <= 0) continue;
        const uint32_t *w_qs = reinterpret_cast<const uint32_t *>(base + qs_off);
        const half     *w_d  = reinterpret_cast<const half *>(base + d_off);

        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.0f;

#pragma unroll 1
        for (int bi = 0; bi < 2; ++bi) {
            const int b = lane8 + bi * 8;
            const size_t blk = static_cast<size_t>(row) * kNBlkDn + b;
            const float dw = __half2float(__ldg(w_d + blk));
            uint32_t wl[4], wh[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t q4 = w_qs[blk * 4 + w];
                wl[w] = iq4_nibble_word<0>(q4);
                wh[w] = iq4_nibble_word<1>(q4);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= nt) break;
                const int p = off + t;
                const MoeQ81Block *xb = act_q8 + static_cast<size_t>(p) * kDnQ8Row + b;
                const int *qi = reinterpret_cast<const int *>(xb->qs);
                int dot = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dot = __dp4a(static_cast<int>(wl[w]), qi[w], dot);
                    dot = __dp4a(static_cast<int>(wh[w]), qi[4 + w], dot);
                }
                acc[t] += static_cast<float>(dot) * (xb->d * dw);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int p = off + t;
            const float sum = warp8_sum(acc[t]);
            if (lane8 == 0) {
                const int tok = pair_tok[p];
                block_out[static_cast<size_t>(tok) * Q4_N_EMBD + row] += pair_w[p] * sum;
            }
        }
    }
}

template <int TT>
__launch_bounds__(kWarps * kWarp, 4)
__global__ void moe_dn_q4k_q8_pf_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                        const int *__restrict__ task_ex,
                                        const int *__restrict__ task_off,
                                        const int *__restrict__ task_nt,
                                        const int *__restrict__ pair_tok,
                                        const float *__restrict__ pair_w,
                                        const MoeQ81Block *__restrict__ act_q8,
                                        float *__restrict__ block_out,
                                        uint32_t qs_off, uint32_t row_stride,
                                        int n_tasks) {
    constexpr int kBlkBytes = 144;
    const int lane = static_cast<int>(threadIdx.x);
    const int lane8 = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp_id = static_cast<int>(threadIdx.y);
    const int row = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * 4 + row_in_warp;
    if (row >= Q4_N_EMBD) return;
    const int b = lane8 >> 2;
    const int j = lane8 & 3;

    for (int ti = 0; ti < n_tasks; ++ti) {
        const int e = task_ex[ti];
        const uint8_t *base = dn_ptrs[e];
        if (!base) continue;
        const int off = task_off[ti];
        const int nt = task_nt[ti];
        if (nt <= 0) continue;
        const uint8_t *blk_ptr = base + qs_off + static_cast<size_t>(row) * row_stride
                               + b * kBlkBytes;
        const uint4 hdr = ld_v4_u32(reinterpret_cast<const uint4 *>(blk_ptr));
        const float2 dd = half2_bits_to_float2(hdr.x);
        int sc0, mn0, sc1, mn1;
        q45k_get_scale_min(2 * j + 0, hdr.y, hdr.z, hdr.w, sc0, mn0);
        q45k_get_scale_min(2 * j + 1, hdr.y, hdr.z, hdr.w, sc1, mn1);
        const float d0 = dd.x * static_cast<float>(sc0);
        const float m0 = dd.y * static_cast<float>(mn0);
        const float d1 = dd.x * static_cast<float>(sc1);
        const float m1 = dd.y * static_cast<float>(mn1);
        const uint32_t *qsw = reinterpret_cast<const uint32_t *>(blk_ptr + 16 + j * 32);

        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.0f;

#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int p = off + t;
            const MoeQ81Block *xb_lo = act_q8 + static_cast<size_t>(p) * kDnQ8Row
                                       + b * 8 + j * 2;
            const MoeQ81Block *xb_hi = xb_lo + 1;
            const int *alo = reinterpret_cast<const int *>(xb_lo->qs);
            const int *ahi = reinterpret_cast<const int *>(xb_hi->qs);
            int pl = 0, ph = 0, sl = 0, sh = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t qw = qsw[w];
                const int ql = static_cast<int>(qw & 0x0F0F0F0Fu);
                const int qh = static_cast<int>((qw >> 4) & 0x0F0F0F0Fu);
                const int xlo = alo[w];
                const int xhi = ahi[w];
                pl = __dp4a(ql, xlo, pl);
                sl = __dp4a(0x01010101, xlo, sl);
                ph = __dp4a(qh, xhi, ph);
                sh = __dp4a(0x01010101, xhi, sh);
            }
            acc[t] += xb_lo->d * (d0 * static_cast<float>(pl) - m0 * static_cast<float>(sl))
                    + xb_hi->d * (d1 * static_cast<float>(ph) - m1 * static_cast<float>(sh));
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nt) break;
            const int p = off + t;
            const float sum = warp8_sum(acc[t]);
            if (lane8 == 0) {
                const int tok = pair_tok[p];
                block_out[static_cast<size_t>(tok) * Q4_N_EMBD + row] += pair_w[p] * sum;
            }
        }
    }
}

// ============================================================================
// Tensor-core prefill kernels (TUFF_PF_MOE_BIGTILE): int8 mma, tiles of 32 tokens per expert.
// One warp computes 16 weight rows for all tokens of the tile, one 32-element block at a time.
// ============================================================================
static constexpr int kPfDnParts = 4;
static constexpr int kMmaCols = Q4_PF_MMA_TILE / 8; // mma column groups per tile

template <int QT> static constexpr int kMmaHalves = (QT == QT_Q3_K || QT == QT_Q2_K) ? 2 : 1; // scales per 32 elements
template <int QT> static constexpr bool kMmaMins = QT == QT_Q2_K || QT == QT_Q4_K || QT == QT_Q5_K;

struct PfWeightOff { uint32_t qs, hm, sc, d, stride; }; // as in LayerExpDescGPU; stride: row bytes of Q4_K/Q5_K

// Decoder for one 256-element superblock of one row, seen by one lane: words s and s + 4 of each 32-element block.
template <int QT>
struct PfRowSb {
    static constexpr int H = kMmaHalves<QT>;
    const uint8_t *qs, *hm, *sg;
    uint4 hdr;
    uint32_t q3[2][2], h3[2];
    float d, dmin;

    __device__ __forceinline__ void load(const uint8_t *base, const PfWeightOff &o, uint32_t n_rows, int n_sb,
                                         int row, int sb, int s) {
        const size_t blk = static_cast<size_t>(row) * n_sb + sb;
        if constexpr (QT == QT_Q4_K || QT == QT_Q5_K) {
            const uint8_t *b = base + o.qs + static_cast<size_t>(row) * o.stride + sb * (QT == QT_Q5_K ? 176 : 144);
            hdr = ld_v4_u32(reinterpret_cast<const uint4 *>(b));
            const float2 dd = half2_bits_to_float2(hdr.x);
            d = dd.x; dmin = dd.y;
            qs = b + (QT == QT_Q5_K ? 48 : 16) + s * 4;
            if constexpr (QT == QT_Q5_K) {
                h3[0] = reinterpret_cast<const uint32_t *>(b + 16)[s];
                h3[1] = reinterpret_cast<const uint32_t *>(b + 16)[s + 4];
            }
        } else if constexpr (QT == QT_Q3_K || QT == QT_Q2_K) {
            const uint32_t *q = reinterpret_cast<const uint32_t *>(base + o.qs) + blk * 16 + s;
            q3[0][0] = q[0]; q3[0][1] = q[4]; q3[1][0] = q[8]; q3[1][1] = q[12];
            hdr = ld_v4_u32(reinterpret_cast<const uint4 *>(base + o.sc) + blk);
            if constexpr (QT == QT_Q3_K) {
                const uint32_t *h = reinterpret_cast<const uint32_t *>(base + o.hm) + blk * 8 + s;
                h3[0] = h[0]; h3[1] = h[4];
                d = __half2float(reinterpret_cast<const half *>(base + o.d)[blk]);
            } else {
                const float2 dd = __half22float2(reinterpret_cast<const half2 *>(base + o.d)[blk]);
                d = dd.x; dmin = dd.y;
            }
        } else { // IQ3_S, IQ4_XS
            const uint2 sc = reinterpret_cast<const uint2 *>(base + o.sc)[blk];
            hdr.x = sc.x; hdr.y = sc.y;
            d = __half2float(reinterpret_cast<const half *>(base + o.d)[blk]);
            if constexpr (QT == QT_IQ3_S) {
                qs = base + o.qs + blk * 64 + s;
                const uint2 h = reinterpret_cast<const uint2 *>(base + o.hm)[blk];
                h3[0] = h.x; h3[1] = h.y;
                sg = base + iq_signs_off(o.hm, n_rows, n_sb) + blk * 32 + (s >> 1);
            } else {
                qs = base + o.qs + blk * 128 + s * 4;
            }
        }
    }

    // Block k (0..7) of the superblock: a[0] = word s, a[1] = word s + 4; scale and min per half block.
    __device__ __forceinline__ void block(int k, int s, const uint32_t *s_iq3s, uint32_t (&a)[2],
                                          float (&sc)[H], float (&mn)[H]) const {
        if constexpr (QT == QT_Q4_K || QT == QT_Q5_K) {
            const uint32_t *q = reinterpret_cast<const uint32_t *>(qs + (k >> 1) * 32);
            const int sh = (k & 1) * 4;
            a[0] = (q[0] >> sh) & 0x0F0F0F0Fu;
            a[1] = (q[4] >> sh) & 0x0F0F0F0Fu;
            if constexpr (QT == QT_Q5_K) {
                a[0] |= ((h3[0] >> k) & 0x01010101u) << 4;
                a[1] |= ((h3[1] >> k) & 0x01010101u) << 4;
            }
            int isc, imn;
            q45k_get_scale_min(k, hdr.y, hdr.z, hdr.w, isc, imn);
            sc[0] = d * static_cast<float>(isc);
            mn[0] = dmin * static_cast<float>(imn);
        } else if constexpr (QT == QT_Q3_K || QT == QT_Q2_K) {
            const uint32_t w = (k < 2) ? hdr.x : (k < 4) ? hdr.y : (k < 6) ? hdr.z : hdr.w;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t b = (w >> ((k & 1) * 16 + i * 8)) & 0xFFu;
                a[i] = (q3[k >> 2][i] >> (2 * (k & 3))) & 0x03030303u;
                if constexpr (QT == QT_Q3_K) {
                    a[i] |= ((~h3[i] >> k) & 0x01010101u) * 0xFCu;
                    sc[i] = d * static_cast<float>(static_cast<int8_t>(b));
                } else {
                    sc[i] = d * static_cast<float>(b & 0x0Fu);
                    mn[i] = dmin * static_cast<float>(b >> 4);
                }
            }
        } else {
            sc[0] = d * static_cast<float>(static_cast<int8_t>(((k < 4 ? hdr.x : hdr.y) >> (8 * (k & 3))) & 0xFFu));
            if constexpr (QT == QT_IQ3_S) {
                const uint8_t qh = static_cast<uint8_t>((k < 4 ? h3[0] : h3[1]) >> (8 * (k & 3)));
                a[0] = iq3s_code_word(s_iq3s, qs[k * 8], qh, s, sg[k * 4]);
                a[1] = iq3s_code_word(s_iq3s, qs[k * 8 + 4], qh, s + 4, sg[k * 4 + 2]);
            } else {
                const uint32_t q = *reinterpret_cast<const uint32_t *>(qs + k * 16);
                a[0] = iq4_nibble_word<0>(q);
                a[1] = iq4_nibble_word<1>(q);
            }
        }
    }
};

// Staged activations of one tile: KB blocks x 32 tokens, words in mma B-fragment order.
template <int KB>
struct PfActStage {
    static constexpr int PARTS = KB * sizeof(MoeQ81Block) / 8; // uint2 per token
    uint32_t q[KB * kMmaCols * 2 * kWarp]; // [block][column group][half][lane]
    float d[KB * Q4_PF_MMA_TILE];

    // Stores uint2 number `part` of token t. Loading whole words in address order keeps the reads coalesced.
    __device__ __forceinline__ void put(const MoeQ81Block *tok_blocks, int part, int t) {
        const uint2 v = reinterpret_cast<const uint2 *>(tok_blocks)[part];
        const int k = part / 5, w = part % 5; // {d, s} or two words of qs
        if (w == 0) { d[k * Q4_PF_MMA_TILE + t] = __uint_as_float(v.x); return; }
        const int seg = (w - 1) * 2;
        uint32_t *dst = q + ((k * kMmaCols + (t >> 3)) * 2 + (seg >> 2)) * kWarp + (t & 7) * 4 + (seg & 3);
        dst[0] = v.x; dst[1] = v.y;
    }
};
static_assert(sizeof(MoeQ81Block) == 40, "PfActStage::put layout");

// acc[g] += rows {r0, r1} x tokens {8g + 2s, 8g + 2s + 1} over block k of the superblock (kst in the stage).
template <int QT, int KB>
__device__ __forceinline__ void pf_mma_block(const PfRowSb<QT> (&rows)[2], const PfActStage<KB> &st,
                                             const uint32_t *s_iq3s, int k, int kst, int lane, int ng,
                                             float (&acc)[kMmaCols][4]) {
    constexpr int H = kMmaHalves<QT>;
    const int s = lane & 3;
    uint32_t a[2][2];
    float sc[2][H], mn[2][H];
    rows[0].block(k, s, s_iq3s, a[0], sc[0], mn[0]);
    rows[1].block(k, s, s_iq3s, a[1], sc[1], mn[1]);
#pragma unroll
    for (int g = 0; g < kMmaCols; ++g) {
        if (g >= ng) break;
        const uint32_t *b = st.q + (kst * kMmaCols + g) * 2 * kWarp + lane;
        const int t = kst * Q4_PF_MMA_TILE + g * 8 + 2 * s;
        const float2 xd = *reinterpret_cast<const float2 *>(st.d + t);
#pragma unroll
        for (int h = 0; h < H; ++h) {
            int c[4];
            if constexpr (H == 2) ops::mma_m16n8k16_biased(c, a[0][h], a[1][h], b[h * kWarp]);
            else ops::mma_m16n8k32_biased(c, a[0][0], a[1][0], a[0][1], a[1][1], b[0], b[kWarp]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][i] += (sc[i >> 1][h] * ((i & 1) ? xd.y : xd.x)) * ops::mma_f32(c[i]);
            if constexpr (kMmaMins<QT>) {
                constexpr uint32_t one = 0x01010101u; // an all-ones row gives the block sums of the tokens
                int cs[4];
                if constexpr (H == 2) ops::mma_m16n8k16_biased(cs, one, one, b[h * kWarp]);
                else ops::mma_m16n8k32_biased(cs, one, one, one, one, b[0], b[kWarp]);
                const float xs[2] = {xd.x * ops::mma_f32(cs[0]), xd.y * ops::mma_f32(cs[1])};
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[g][i] -= mn[i >> 1][h] * xs[i & 1];
            }
        }
    }
}

// Gate and up of one expert for one tile, then SwiGLU. grid = (Q4_INTER / 64, n_tasks), 8 warps x 8 row pairs.
// A rows 0..7 are gate rows and 8..15 the matching up rows, so each lane holds both factors of its products.
template <int QT>
__launch_bounds__(8 * kWarp, kMmaMins<QT> ? 2 : 3) // 3 would cap registers at 80 and spill the mins
__global__ void moe_gu_mma_pf_kernel(const uint8_t *const *__restrict__ gu_ptrs,
                                     const int *__restrict__ task_ex,
                                     const int *__restrict__ task_off,
                                     const int *__restrict__ task_nt,
                                     const int *__restrict__ pair_tok,
                                     const MoeQ81Block *__restrict__ x_q8,
                                     float *__restrict__ act_out,
                                     PfWeightOff o) {
    const int tid = threadIdx.x, lane = tid & 31, s = lane & 3;
    const int task = blockIdx.y;
    const int off = task_off[task], nt = task_nt[task];
    const uint8_t *base = gu_ptrs[task_ex[task]];
    if (!base || nt <= 0) return;
    if (nt > Q4_PF_MMA_TILE) __trap(); // would overrun the stage; clamping would silently drop tokens
    const int r = blockIdx.x * 64 + (tid >> 5) * 8 + (lane >> 2);
    const int ng = (nt + 7) >> 3;

    __shared__ PfActStage<8> st;
    __shared__ uint32_t s_iq3s[QT == QT_IQ3_S ? 512 : 1];
    if constexpr (QT == QT_IQ3_S) iq3s_load_shared<8 * kWarp>(s_iq3s, tid);

    float acc[kMmaCols][4];
#pragma unroll
    for (int g = 0; g < kMmaCols; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;

#pragma unroll 1
    for (int sb = 0; sb < kGuQ3Blk; ++sb) {
        for (int j = tid; j < nt * st.PARTS; j += 8 * kWarp) {
            const int t = j / st.PARTS;
            st.put(x_q8 + static_cast<size_t>(pair_tok[off + t]) * kGuQ8Row + sb * 8, j % st.PARTS, t);
        }
        PfRowSb<QT> rows[2];
        rows[0].load(base, o, 2u * Q4_INTER, kGuQ3Blk, 2 * r, sb, s);
        rows[1].load(base, o, 2u * Q4_INTER, kGuQ3Blk, 2 * r + 1, sb, s);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 8; ++k) pf_mma_block<QT, 8>(rows, st, s_iq3s, k, k, lane, ng, acc);
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < kMmaCols; ++g) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int t = g * 8 + 2 * s + i;
            if (t < nt) {
                const float x = acc[g][i]; // silu; the plain division would need a stack frame for its slow path
                act_out[static_cast<size_t>(off + t) * Q4_INTER + r] = __fdividef(x, 1.0f + __expf(-x)) * acc[g][2 + i];
            }
        }
    }
}

// Down projection. grid = Q4_N_EMBD / 64; 4 warps x 16 rows for each of NP tasks that run side by side to hide load
// latency. Every CTA adds its tasks to block_out in task order, so the result is deterministic without atomics.
template <int QT, int NP>
__launch_bounds__(NP * 4 * kWarp, 1)
__global__ void moe_dn_mma_pf_kernel(const uint8_t *const *__restrict__ dn_ptrs,
                                     const int *__restrict__ task_ex,
                                     const int *__restrict__ task_off,
                                     const int *__restrict__ task_nt,
                                     const int *__restrict__ pair_tok,
                                     const float *__restrict__ pair_w,
                                     const MoeQ81Block *__restrict__ act_q8,
                                     float *block_out,
                                     PfWeightOff o, int n_tasks) {
    const int tid = threadIdx.x, lane = tid & 31, s = lane & 3;
    const int wr = (tid >> 5) & 3, part = tid >> 7;
    const int row = blockIdx.x * 64 + wr * 16 + (lane >> 2);
    extern __shared__ PfActStage<kDnQ8Row> stage[]; // [NP], kPfDnSmem bytes: above the 48 KiB static limit
    PfActStage<kDnQ8Row> &st = stage[part];

    for (int ti = part; ti < n_tasks + part; ti += NP) {
        const bool live = ti < n_tasks;
        const uint8_t *base = live ? dn_ptrs[task_ex[ti]] : nullptr;
        const int off = live ? task_off[ti] : 0, nt = base ? task_nt[ti] : 0;
        if (nt > Q4_PF_MMA_TILE) __trap();
        const int ng = (nt + 7) >> 3;
        for (int j = tid & 127; j < nt * st.PARTS; j += 4 * kWarp) {
            const int t = j / st.PARTS;
            st.put(act_q8 + static_cast<size_t>(off + t) * kDnQ8Row, j % st.PARTS, t);
        }
        float acc[kMmaCols][4];
#pragma unroll
        for (int g = 0; g < kMmaCols; ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
        __syncthreads();
        if (nt > 0) {
#pragma unroll 1
            for (int sb = 0; sb < kDnQ3Blk; ++sb) {
                PfRowSb<QT> rows[2];
                rows[0].load(base, o, Q4_N_EMBD, kDnQ3Blk, row, sb, s);
                rows[1].load(base, o, Q4_N_EMBD, kDnQ3Blk, row + 8, sb, s);
#pragma unroll
                for (int k = 0; k < 8; ++k) pf_mma_block<QT, kDnQ8Row>(rows, st, nullptr, k, sb * 8 + k, lane, ng, acc);
            }
        }
#pragma unroll 1
        for (int turn = 0; turn < NP; ++turn) {
            __syncthreads();
            if (turn != part) continue;
#pragma unroll
            for (int g = 0; g < kMmaCols; ++g) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int t = g * 8 + 2 * s + i;
                    if (t >= nt) continue;
                    float *y = block_out + static_cast<size_t>(pair_tok[off + t]) * Q4_N_EMBD + row;
                    const float w = pair_w[off + t];
                    y[0] += w * acc[g][i];
                    y[8] += w * acc[g][2 + i];
                }
            }
        }
        __syncthreads();
    }
}

static bool pf_gu_mma_ok(uint32_t qt) {
    return qt == QT_Q3_K || qt == QT_Q2_K || qt == QT_IQ3_S || qt == QT_IQ4_XS || qt == QT_Q4_K || qt == QT_Q5_K;
}
static bool pf_dn_mma_ok(uint32_t qt) { return qt == QT_Q3_K || qt == QT_Q2_K || qt == QT_Q4_K; }

static constexpr int kPfDnSmem = kPfDnParts * static_cast<int>(sizeof(PfActStage<kDnQ8Row>));

static bool pf_dn_ensure_smem() {
    static int ok = -1;
    if (ok < 0) {
        auto set = [](auto kernel) {
            return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfDnSmem) == cudaSuccess;
        };
        ok = set(moe_dn_mma_pf_kernel<QT_Q3_K, kPfDnParts>) && set(moe_dn_mma_pf_kernel<QT_Q2_K, kPfDnParts>) &&
             set(moe_dn_mma_pf_kernel<QT_Q4_K, kPfDnParts>);
        if (!ok) {
            (void)cudaGetLastError();
            fprintf(stderr, "[leanlab] no %d B of shared memory per block: using the old prefill MoE kernels\n", kPfDnSmem);
        }
    }
    return ok != 0;
}

} // namespace

void moe_launch_quant_q8_1(
    const float *d_x, MoeQ81Block *d_q8, int in_dim, int T, cudaStream_t stream) {
    if (!d_x || !d_q8 || in_dim <= 0 || T <= 0) return;
    const int n_blocks = in_dim / kQ8Blk;
    dim3 block(kWarp, kWarps);
    dim3 grid((n_blocks + kWarps - 1) / kWarps, T);
    quant_q8_1_f32_kernel<<<grid, block, 0, stream>>>(d_x, d_q8, n_blocks, T);
}

static void moe_launch_grouped_hits_impl(
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,
    const uint8_t *const *d_dn_ptrs,
    const uint32_t       *d_tok_mask,
    const float          *d_tok_w,
    const MoeQ81Block    *d_x_q8,
    const float          *d_x_f32,
    float                *d_act,
    MoeQ81Block          *d_act_q8,
    float                *d_block_out,
    int                   grid_n_uniq,
    const int            *d_n_uniq,
    int                   T,
    cudaStream_t          stream) {
    if (grid_n_uniq <= 0 || T <= 0 || T > Q4_MAX_VERIFY_T) return;

    const bool dn_needs_q8 = (desc.down_qtype == QT_Q3_K ||
                              desc.down_qtype == QT_Q2_K ||
                              desc.down_qtype == QT_Q2_0 ||
                              desc.down_qtype == QT_IQ3_S ||
                              desc.down_qtype == QT_IQ4_XS ||
                              desc.down_qtype == QT_IQ4_NL ||
                              desc.down_qtype == QT_Q4_K);
    const bool fuse_q8 = dn_needs_q8 && d_act_q8 != nullptr;

    if (T <= 4) {
        switch (T) {
            case 1: launch_gu_t<1>(desc, d_gu_ptrs, d_tok_mask, d_x_q8, d_x_f32, d_act, d_act_q8, fuse_q8, grid_n_uniq, d_n_uniq, stream); break;
            case 2: launch_gu_t<2>(desc, d_gu_ptrs, d_tok_mask, d_x_q8, d_x_f32, d_act, d_act_q8, fuse_q8, grid_n_uniq, d_n_uniq, stream); break;
            case 3: launch_gu_t<3>(desc, d_gu_ptrs, d_tok_mask, d_x_q8, d_x_f32, d_act, d_act_q8, fuse_q8, grid_n_uniq, d_n_uniq, stream); break;
            case 4: launch_gu_t<4>(desc, d_gu_ptrs, d_tok_mask, d_x_q8, d_x_f32, d_act, d_act_q8, fuse_q8, grid_n_uniq, d_n_uniq, stream); break;
        }

        if (dn_needs_q8 && !fuse_q8) {
            dim3 block(kWarp, kWarps);
            dim3 grid((kDnQ8Row + kWarps - 1) / kWarps, T, grid_n_uniq);
            quant_act_q8_1_masked_kernel<<<grid, block, 0, stream>>>(
                d_act, d_tok_mask, d_act_q8, grid_n_uniq, T, d_n_uniq);
        }

        switch (T) {
            case 1: launch_dn_t<1>(desc, d_dn_ptrs, d_tok_mask, d_tok_w, d_act, d_act_q8, d_block_out, grid_n_uniq, d_n_uniq, stream); break;
            case 2: launch_dn_t<2>(desc, d_dn_ptrs, d_tok_mask, d_tok_w, d_act, d_act_q8, d_block_out, grid_n_uniq, d_n_uniq, stream); break;
            case 3: launch_dn_t<3>(desc, d_dn_ptrs, d_tok_mask, d_tok_w, d_act, d_act_q8, d_block_out, grid_n_uniq, d_n_uniq, stream); break;
            case 4: launch_dn_t<4>(desc, d_dn_ptrs, d_tok_mask, d_tok_w, d_act, d_act_q8, d_block_out, grid_n_uniq, d_n_uniq, stream); break;
        }
        return;
    }

    // Multi-slice dispatch for T = 5..Q4_MAX_VERIFY_T (static unroll at CUDA graph capture time).
    static const bool wide = runtime::env_on(runtime::kEnvWideT, false);
    const int step = wide ? 8 : 4;
    for (int t0 = 0; t0 < T; t0 += step) {
        const int c = (T - t0 > step) ? step : (T - t0);
        const MoeQ81Block *xq8 = d_x_q8  ? (d_x_q8  + static_cast<size_t>(t0) * kGuQ8Row)   : nullptr;
        const float       *xf3 = d_x_f32 ? (d_x_f32 + static_cast<size_t>(t0) * Q4_N_EMBD)  : nullptr;
        float             *ao  = (d_act && !fuse_q8) ? (d_act + static_cast<size_t>(t0) * Q4_INTER) : nullptr;
        MoeQ81Block       *aq8 = d_act_q8 ? (d_act_q8 + static_cast<size_t>(t0) * kDnQ8Row) : nullptr;
        switch (c) {
            case 1: launch_gu_t<1, true>(desc, d_gu_ptrs, d_tok_mask, xq8, xf3, ao, aq8, fuse_q8, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 2: launch_gu_t<2, true>(desc, d_gu_ptrs, d_tok_mask, xq8, xf3, ao, aq8, fuse_q8, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 3: launch_gu_t<3, true>(desc, d_gu_ptrs, d_tok_mask, xq8, xf3, ao, aq8, fuse_q8, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 4: launch_gu_t<4, true>(desc, d_gu_ptrs, d_tok_mask, xq8, xf3, ao, aq8, fuse_q8, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 5: launch_gu_t<5, true>(desc, d_gu_ptrs, d_tok_mask, xq8, xf3, ao, aq8, fuse_q8, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 6: launch_gu_t<6, true>(desc, d_gu_ptrs, d_tok_mask, xq8, xf3, ao, aq8, fuse_q8, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 7: launch_gu_t<7, true>(desc, d_gu_ptrs, d_tok_mask, xq8, xf3, ao, aq8, fuse_q8, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 8: launch_gu_t<8, true>(desc, d_gu_ptrs, d_tok_mask, xq8, xf3, ao, aq8, fuse_q8, grid_n_uniq, d_n_uniq, stream, T, t0); break;
        }
    }

    if (dn_needs_q8 && !fuse_q8) {
        dim3 block(kWarp, kWarps);
        dim3 grid((kDnQ8Row + kWarps - 1) / kWarps, T, grid_n_uniq);
        quant_act_q8_1_masked_kernel<<<grid, block, 0, stream>>>(
            d_act, d_tok_mask, d_act_q8, grid_n_uniq, T, d_n_uniq);
    }

    // Experts shared by two chunks have their weights read twice, so Q4_K down stays wide.
    const int dn_step = (desc.down_qtype == QT_Q4_K && d_act_q8 && iter2_dn_q4k()) ? 8 : step;
    for (int t0 = 0; t0 < T; t0 += dn_step) {
        const int c = (T - t0 > dn_step) ? dn_step : (T - t0);
        const float       *tw  = d_tok_w  + t0;
        const float       *af  = d_act    + static_cast<size_t>(t0) * Q4_INTER;
        const MoeQ81Block *aq8 = d_act_q8 ? (d_act_q8 + static_cast<size_t>(t0) * kDnQ8Row) : nullptr;
        float             *bo  = d_block_out + static_cast<size_t>(t0) * Q4_N_EMBD;
        switch (c) {
            case 1: launch_dn_t<1, true>(desc, d_dn_ptrs, d_tok_mask, tw, af, aq8, bo, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 2: launch_dn_t<2, true>(desc, d_dn_ptrs, d_tok_mask, tw, af, aq8, bo, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 3: launch_dn_t<3, true>(desc, d_dn_ptrs, d_tok_mask, tw, af, aq8, bo, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 4: launch_dn_t<4, true>(desc, d_dn_ptrs, d_tok_mask, tw, af, aq8, bo, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 5: launch_dn_t<5, true>(desc, d_dn_ptrs, d_tok_mask, tw, af, aq8, bo, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 6: launch_dn_t<6, true>(desc, d_dn_ptrs, d_tok_mask, tw, af, aq8, bo, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 7: launch_dn_t<7, true>(desc, d_dn_ptrs, d_tok_mask, tw, af, aq8, bo, grid_n_uniq, d_n_uniq, stream, T, t0); break;
            case 8: launch_dn_t<8, true>(desc, d_dn_ptrs, d_tok_mask, tw, af, aq8, bo, grid_n_uniq, d_n_uniq, stream, T, t0); break;
        }
    }
}

void moe_launch_grouped_hits(
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,
    const uint8_t *const *d_dn_ptrs,
    const uint32_t       *d_tok_mask,
    const float          *d_tok_w,
    const MoeQ81Block    *d_x_q8,
    const float          *d_x_f32,
    float                *d_act,
    MoeQ81Block          *d_act_q8,
    float                *d_block_out,
    int                   n_uniq,
    int                   T,
    cudaStream_t          stream) {
    moe_launch_grouped_hits_impl(
        desc, d_gu_ptrs, d_dn_ptrs, d_tok_mask, d_tok_w, d_x_q8, d_x_f32,
        d_act, d_act_q8, d_block_out, n_uniq, nullptr, T, stream);
}

void moe_launch_grouped_hits_devn(
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,
    const uint8_t *const *d_dn_ptrs,
    const uint32_t       *d_tok_mask,
    const float          *d_tok_w,
    const MoeQ81Block    *d_x_q8,
    const float          *d_x_f32,
    float                *d_act,
    MoeQ81Block          *d_act_q8,
    float                *d_block_out,
    const int            *d_n_uniq,
    int                   T,
    cudaStream_t          stream,
    int                   max_uniq) {
    if (!d_n_uniq) return;
    moe_launch_grouped_hits_impl(
        desc, d_gu_ptrs, d_dn_ptrs, d_tok_mask, d_tok_w, d_x_q8, d_x_f32,
        d_act, d_act_q8, d_block_out, max_uniq, d_n_uniq, T, stream);
}

// Skipping a kernel here would silently drop every cached expert of the layer.
[[noreturn]] static void pf_unsupported_qtype(const char *what, uint32_t qtype) {
    fprintf(stderr, "[leanlab] FATAL: no prefill MoE kernel for %s qtype %u\n", what, qtype);
    abort();
}

int moe_prefill_tile(const LayerExpDescGPU &desc) {
    return pf_gu_mma_ok(desc.gate_qtype) && pf_dn_mma_ok(desc.down_qtype) &&
           runtime::env_on(runtime::kEnvPfMoeBigtile, true) && pf_dn_ensure_smem() ? Q4_PF_MMA_TILE : Q4_PF_MOE_TILE;
}

void moe_launch_prefill_hits(
    const LayerExpDescGPU &desc,
    const uint8_t *const *d_gu_ptrs,
    const uint8_t *const *d_dn_ptrs,
    const int *d_task_ex,
    const int *d_task_off,
    const int *d_task_nt,
    const int *d_pair_tok,
    const float *d_pair_w,
    const MoeQ81Block *d_x_q8,
    const float *d_x_f32,
    float *d_act,
    MoeQ81Block *d_act_q8,
    float *d_block_out,
    int n_uniq,
    int n_tasks,
    int n_pairs,
    int C,
    int tile,
    cudaStream_t stream) {
    if (!d_gu_ptrs || !d_dn_ptrs || !d_task_ex || !d_task_off || !d_task_nt ||
        !d_pair_tok || !d_pair_w || !d_x_q8 || !d_act || !d_act_q8 || !d_block_out) return;
    if (n_uniq <= 0 || n_tasks <= 0 || n_pairs <= 0 || C <= 0) return;
    constexpr int TT = Q4_PF_MOE_TILE;
    dim3 block(kWarp, kWarps);
    dim3 grid_q((kDnQ8Row + kWarps - 1) / kWarps, n_pairs);
    if (tile == Q4_PF_MMA_TILE) {
        auto stride = [](uint32_t qt, int n) { return static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(qt, n), 16)); };
        const PfWeightOff go{desc.gu_qs_off, desc.gu_hm_off, desc.gu_sc_off, desc.gu_d_off, stride(desc.gate_qtype, Q4_N_EMBD)};
        const PfWeightOff dno{desc.dn_qs_off, desc.dn_hm_off, desc.dn_sc_off, desc.dn_d_off, stride(desc.down_qtype, Q4_INTER)};
        auto gu = [&](auto kernel) {
            kernel<<<dim3(Q4_INTER / 64, n_tasks), 8 * kWarp, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_q8, d_act, go);
        };
        auto dn = [&](auto kernel) {
            kernel<<<Q4_N_EMBD / 64, kPfDnParts * 4 * kWarp, kPfDnSmem, stream>>>(
                d_dn_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_pair_w, d_act_q8, d_block_out, dno, n_tasks);
        };
        switch (desc.gate_qtype) {
            case QT_Q3_K:   gu(moe_gu_mma_pf_kernel<QT_Q3_K>); break;
            case QT_Q2_K:   gu(moe_gu_mma_pf_kernel<QT_Q2_K>); break;
            case QT_IQ3_S:  gu(moe_gu_mma_pf_kernel<QT_IQ3_S>); break;
            case QT_IQ4_XS: gu(moe_gu_mma_pf_kernel<QT_IQ4_XS>); break;
            case QT_Q4_K:   gu(moe_gu_mma_pf_kernel<QT_Q4_K>); break;
            case QT_Q5_K:   gu(moe_gu_mma_pf_kernel<QT_Q5_K>); break;
            default: pf_unsupported_qtype("gate/up", desc.gate_qtype);
        }
        quant_act_q8_1_pair_kernel<<<grid_q, block, 0, stream>>>(d_act, d_act_q8, n_pairs);
        switch (desc.down_qtype) {
            case QT_Q3_K: dn(moe_dn_mma_pf_kernel<QT_Q3_K, kPfDnParts>); break;
            case QT_Q2_K: dn(moe_dn_mma_pf_kernel<QT_Q2_K, kPfDnParts>); break;
            case QT_Q4_K: dn(moe_dn_mma_pf_kernel<QT_Q4_K, kPfDnParts>); break;
            default: pf_unsupported_qtype("down", desc.down_qtype);
        }
        return;
    }
    dim3 grid_gu((Q4_INTER + kWarps - 1) / kWarps, n_tasks);
    switch (desc.gate_qtype) {
        case QT_Q3_K:
            moe_gu_q3k_pf_kernel<TT><<<grid_gu, block, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_hm_off, desc.gu_sc_off, desc.gu_d_off, n_tasks);
            break;
        case QT_Q2_K:
            moe_gu_q2k_pf_kernel<TT><<<grid_gu, block, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_sc_off, desc.gu_d_off, n_tasks);
            break;
        case QT_Q2_0:
            moe_gu_q20_pf_kernel<TT><<<grid_gu, block, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_d_off, n_tasks);
            break;
        case QT_IQ3_S:
            moe_gu_iq3s_pf_kernel<TT><<<grid_gu, block, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_hm_off, desc.gu_sc_off, desc.gu_d_off, n_tasks);
            break;
        case QT_IQ4_XS:
            moe_gu_iq4xs_pf_kernel<TT><<<grid_gu, block, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_sc_off, desc.gu_d_off, n_tasks);
            break;
        case QT_IQ4_NL:
            moe_gu_iq4nl_pf_kernel<TT><<<grid_gu, block, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_q8, d_act,
                desc.gu_qs_off, desc.gu_d_off, n_tasks);
            break;
        case QT_Q4_K: {
            const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q4_K, Q4_N_EMBD), 16));
            if (!d_x_f32) pf_unsupported_qtype("gate/up without FP32 input", desc.gate_qtype);
            moe_gu_q45k_pf_kernel<false, TT><<<grid_gu, block, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_f32, d_act,
                desc.gu_qs_off, stride, n_tasks);
            break;
        }
        case QT_Q5_K: {
            const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q5_K, Q4_N_EMBD), 16));
            if (!d_x_f32) pf_unsupported_qtype("gate/up without FP32 input", desc.gate_qtype);
            moe_gu_q45k_pf_kernel<true, TT><<<grid_gu, block, 0, stream>>>(
                d_gu_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_x_f32, d_act,
                desc.gu_qs_off, stride, n_tasks);
            break;
        }
        default:
            pf_unsupported_qtype("gate/up", desc.gate_qtype);
    }

    quant_act_q8_1_pair_kernel<<<grid_q, block, 0, stream>>>(d_act, d_act_q8, n_pairs);

    dim3 grid_dn((Q4_N_EMBD + kWarps * 4 - 1) / (kWarps * 4));
    switch (desc.down_qtype) {
        case QT_Q3_K:
            moe_dn_q3k_pf_kernel<TT><<<grid_dn, block, 0, stream>>>(
                d_dn_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_pair_w,
                d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_hm_off, desc.dn_sc_off, desc.dn_d_off, n_tasks);
            break;
        case QT_Q2_K:
            moe_dn_q2k_pf_kernel<TT><<<grid_dn, block, 0, stream>>>(
                d_dn_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_pair_w,
                d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_sc_off, desc.dn_d_off, n_tasks);
            break;
        case QT_Q2_0:
            moe_dn_q20_pf_kernel<TT><<<grid_dn, block, 0, stream>>>(
                d_dn_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_pair_w,
                d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_d_off, n_tasks);
            break;
        case QT_IQ3_S:
            moe_dn_iq3s_pf_kernel<TT><<<grid_dn, block, 0, stream>>>(
                d_dn_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_pair_w,
                d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_hm_off, desc.dn_sc_off, desc.dn_d_off, n_tasks);
            break;
        case QT_IQ4_XS:
            moe_dn_iq4xs_pf_kernel<TT><<<grid_dn, block, 0, stream>>>(
                d_dn_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_pair_w,
                d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_sc_off, desc.dn_d_off, n_tasks);
            break;
        case QT_IQ4_NL:
            moe_dn_iq4nl_pf_kernel<TT><<<grid_dn, block, 0, stream>>>(
                d_dn_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_pair_w,
                d_act_q8, d_block_out,
                desc.dn_qs_off, desc.dn_d_off, n_tasks);
            break;
        case QT_Q4_K: {
            const uint32_t stride = static_cast<uint32_t>(q4_align_up(q4_ggml_row_bytes(QT_Q4_K, Q4_INTER), 16));
            moe_dn_q4k_q8_pf_kernel<TT><<<grid_dn, block, 0, stream>>>(
                d_dn_ptrs, d_task_ex, d_task_off, d_task_nt, d_pair_tok, d_pair_w,
                d_act_q8, d_block_out, desc.dn_qs_off, stride, n_tasks);
            break;
        }
        default:
            pf_unsupported_qtype("down", desc.down_qtype);
    }
}

} // namespace leanlab
