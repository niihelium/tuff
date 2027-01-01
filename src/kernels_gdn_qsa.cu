#include "kernels_gdn_qsa.cuh"
#include "core/ops/elementwise.cuh"
#include "core/ops/gdn_delta.cuh"
#include "core/runtime/env_flags.hpp"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace leanlab {

namespace {

// ----------------------------------------------------------------------------
// Constants & KV block structs
// ----------------------------------------------------------------------------
using Qwen4GdnConfig = ops::GdnDeltaConfig<
    Q4_SSM_NK, Q4_SSM_HD, Q4_SSM_NV, Q4_SSM_HD, Q4_SSM_CONV_K>;
static_assert(Qwen4GdnConfig::kConvHist == Q4_SSM_CONV_K - 1, "GDN conv history");
static_assert(Qwen4GdnConfig::kKeyDim == Q4_SSM_NK * Q4_SSM_HD, "GDN key dim");
static_assert(Qwen4GdnConfig::kConvCh == Q4_SSM_CONV_CH, "GDN conv channels");
static_assert(Qwen4GdnConfig::kValDim == Q4_SSM_Z_DIM, "GDN value/z dim");
static_assert(Qwen4GdnConfig::kStateElems == Q4_SSM_NV * Q4_SSM_HD * Q4_SSM_HD, "GDN state");

constexpr int GDN_HIST        = Qwen4GdnConfig::kConvHist; // 3
constexpr int GDN_KEY_DIM     = Qwen4GdnConfig::kKeyDim; // 2048
constexpr int GDN_QKVZ_STRIDE = Qwen4GdnConfig::kConvCh + Qwen4GdnConfig::kValDim; // 12288
constexpr int GDN_BA_STRIDE   = 2 * Qwen4GdnConfig::HV; // 64

constexpr int QSA_TOPK_BLOCKS     = Q4_IDX_TOPK / Q4_IDX_BLOCK; // 512
constexpr int QSA_ATTN_TILE       = 8;
constexpr int QSA_SCORE_GRID_MAX  = 256;
constexpr int QSA_BLK_PER_HEAD    = Q4_HEAD_DIM / 32; // 8
constexpr int QSA_KV_BLKS         = Q4_N_KV_HEADS * QSA_BLK_PER_HEAD; // 16
constexpr int QSA_Q_STRIDE        = Q4_N_HEADS * Q4_HEAD_DIM; // 4096
constexpr int QSA_HALF_ROT        = Q4_ROPE_DIM / 2; // 32
constexpr int QSA_GQA_GROUP       = Q4_N_HEADS / Q4_N_KV_HEADS; // 8
constexpr float INV_SQRT_256      = 0.0625f;

// Split-K decode attention: per (row, query head, split) partial = {max, sum_exp, acc[HD]}.
constexpr int QSA_SPLIT_CELLS = 128;
constexpr int QSA_MAX_SPLITS  = 16;
constexpr int QSA_PART_STRIDE = Q4_HEAD_DIM + 2;
// Sized for verify windows only; larger T (prefill) already fills the SMs and is never split.
__device__ float d_qsa_part[Q4_MAX_VERIFY_T * Q4_N_HEADS * QSA_MAX_SPLITS * QSA_PART_STRIDE];

// 34 B/block (q8_0): 8 blocks/head -> 272 B/head -> 544 B/row
struct __align__(2) QsaBlkQ8 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(QsaBlkQ8) == 34, "QsaBlkQ8 must be 34 bytes");

// 18 B/block (symmetric int4 + fp16 scale): 8 blocks/head -> 144 B/head -> 288 B/row
struct __align__(2) QsaBlkQ4 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(QsaBlkQ4) == 18, "QsaBlkQ4 must be 18 bytes");

// ----------------------------------------------------------------------------
// Device math helpers
// ----------------------------------------------------------------------------
__device__ __forceinline__ float g_fp16(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t g_f32_to_fp16(float x) {
    return __half_as_ushort(__float2half(x));
}

static_assert(Q4_SSM_HD == 128, "sum128_4warp and its callers assume 128-wide GDN heads");

// Deterministic per-layer Rademacher sign s_d in {-1, +1} (zero VRAM tables).
__device__ __forceinline__ float qsa_rademacher_sign(int layer_id, int d) {
    uint32_t h = (static_cast<uint32_t>(layer_id) * 0x9e3779b1u)
               ^ (static_cast<uint32_t>(d) * 0x85ebca6bu)
               ^ 0xc2b2ae35u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Total order over f32 as an unsigned key (-0.0 == +0.0, NaNs lowest).
__device__ __forceinline__ uint32_t qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ----------------------------------------------------------------------------
// HayateQuant Theorem B.16 warp quantizers
//   K: Norm-Conserving (NC) scale = ||y||_2 / ||c||_2
//   V: Least-Squares   (LS) scale = <y, c> / ||c||_2^2
// ----------------------------------------------------------------------------
__device__ __forceinline__ void qsa_quant_q8_nc_warp(
    float y,
    int d,
    QsaBlkQ8 * __restrict__ out_blocks
) {
    const int lane = d & 31;
    const float amax = ops::warp_max(fabsf(y));
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int c = __float2int_rn(y * id);
    if (c > 127)  c = 127;
    if (c < -127) c = -127;
    const float cf = static_cast<float>(c);
    const float y2 = ops::warp_sum(y * y);
    const float c2 = ops::warp_sum(cf * cf);
    QsaBlkQ8 *blk = out_blocks + (d >> 5);
    blk->qs[lane] = static_cast<int8_t>(c);
    if (lane == 0) {
        const float d_nc = (c2 > 0.0f) ? sqrtf(y2 / c2) : 0.0f;
        blk->d = g_f32_to_fp16(d_nc);
    }
}

__device__ __forceinline__ void qsa_quant_q8_ls_warp(
    float y,
    int d,
    QsaBlkQ8 * __restrict__ out_blocks
) {
    const int lane = d & 31;
    const float amax = ops::warp_max(fabsf(y));
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int c = __float2int_rn(y * id);
    if (c > 127)  c = 127;
    if (c < -127) c = -127;
    const float cf = static_cast<float>(c);
    const float yc = ops::warp_sum(y * cf);
    const float c2 = ops::warp_sum(cf * cf);
    QsaBlkQ8 *blk = out_blocks + (d >> 5);
    blk->qs[lane] = static_cast<int8_t>(c);
    if (lane == 0) {
        const float d_ls = (c2 > 0.0f) ? (yc / c2) : 0.0f;
        blk->d = g_f32_to_fp16(d_ls);
    }
}

__device__ __forceinline__ void qsa_quant_q4_ls_warp(
    float y,
    int d,
    QsaBlkQ4 * __restrict__ out_blocks
) {
    const int lane = d & 31;
    const float amax = ops::warp_max(fabsf(y));
    const float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    int c = __float2int_rn(y * id);
    if (c > 7)  c = 7;
    if (c < -7) c = -7;
    const float cf = static_cast<float>(c);
    const float yc = ops::warp_sum(y * cf);
    const float c2 = ops::warp_sum(cf * cf);
    const uint32_t nib = static_cast<uint32_t>(c + 8);
    const uint32_t nib_next = __shfl_down_sync(0xffffffffu, nib, 1);
    QsaBlkQ4 *blk = out_blocks + (d >> 5);
    if ((lane & 1) == 0) {
        blk->qs[lane >> 1] = static_cast<uint8_t>((nib & 0xFu) | ((nib_next & 0xFu) << 4));
    }
    if (lane == 0) {
        const float d_ls = (c2 > 0.0f) ? (yc / c2) : 0.0f;
        blk->d = g_f32_to_fp16(d_ls);
    }
}

// Normalized in-warp FWHT-256 for strided lane layout d = i * 32 + lane (i = 0..7).
// Sylvester-Hadamard H_256 = H_8 x H_32 is symmetric and self-inverse.
__device__ __forceinline__ void wht256_warp_strided(float a[8]) {
    const int lane = threadIdx.x & 31;
    // Stages 0..4: H_32 across warp lanes
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float b = __shfl_xor_sync(0xffffffffu, a[i], mask);
            a[i] = hi ? (b - a[i]) : (a[i] + b);
        }
    }
    // Stages 5..7: H_8 in registers
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float u = a[i], v = a[i + 1];
        a[i] = u + v;
        a[i + 1] = u - v;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float u0 = a[i], u1 = a[i + 1], v0 = a[i + 2], v1 = a[i + 3];
        a[i] = u0 + v0; a[i + 2] = u0 - v0;
        a[i + 1] = u1 + v1; a[i + 3] = u1 - v1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = a[i], v = a[i + 4];
        a[i] = (u + v) * INV_SQRT_256;
        a[i + 4] = (u - v) * INV_SQRT_256;
    }
}

// ============================================================================
// PART 1: 0-COPY GDN VERIFY & COMMIT KERNELS
// ============================================================================

// Conv1d + SiLU for every channel, plus L2 norm over the q and k heads (not v).
// grid = Q4_SSM_CONV_CH / Q4_SSM_HD, block = Q4_SSM_HD (one head).
__global__ void k_gdn_conv_l2_batch(
    const float * __restrict__ qkvz,
    const float * __restrict__ cw,
    const float *conv_state_ro, // prefill passes d_conv_state as both of these
    float *tmp_conv_out,
    float * __restrict__ qkv_conv_out,
    int T,
    float eps
) {
    const int d = threadIdx.x; // 0..127
    const int c = blockIdx.x * Q4_SSM_HD + d;
    const bool is_qk = blockIdx.x < 2 * Q4_SSM_NK;

    const float *ch = conv_state_ro + static_cast<size_t>(c) * GDN_HIST;
    float h0 = ch[0], h1 = ch[1], h2 = ch[2];
    const float w0 = cw[static_cast<size_t>(c) * Q4_SSM_CONV_K + 0];
    const float w1 = cw[static_cast<size_t>(c) * Q4_SSM_CONV_K + 1];
    const float w2 = cw[static_cast<size_t>(c) * Q4_SSM_CONV_K + 2];
    const float w3 = cw[static_cast<size_t>(c) * Q4_SSM_CONV_K + 3];

    __shared__ float s_sum[Q4_SSM_HD];
    for (int t = 0; t < T; ++t) {
        const float xr = qkvz[static_cast<size_t>(t) * GDN_QKVZ_STRIDE + c];
        const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xr;
        float y = ops::silu(acc);
        if (is_qk) {
            s_sum[d] = y * y;
            __syncthreads();
            y *= rsqrtf(ops::sum128_4warp(s_sum, d) + eps);
            __syncthreads(); // every thread must finish reading before the next t overwrites
        }
        qkv_conv_out[static_cast<size_t>(t) * Q4_SSM_CONV_CH + c] = y;
        h0 = h1;
        h1 = h2;
        h2 = xr;
    }

    if (tmp_conv_out) {
        float *dst = tmp_conv_out + static_cast<size_t>(c) * GDN_HIST;
        dst[0] = h0;
        dst[1] = h1;
        dst[2] = h2;
    }
}

// acc = sum_i S_i * w_i as one serial fma chain over i = 0..RG*RPG-1, handed down the row groups
// through s_acc[j]. Serial for bit-exactness with the commit kernel (greedy token parity).
template <int RG, int RPG>
__device__ __forceinline__ float g_chain_dot(const float (&S)[RPG], const float *w, float *s_acc, int rg, int j) {
    #pragma unroll
    for (int g = 0; g < RG; ++g) {
        if (rg == g) {
            float acc = g ? s_acc[j] : 0.0f;
            #pragma unroll
            for (int l = 0; l < RPG; ++l) acc += S[l] * w[l];
            s_acc[j] = acc;
        }
        __syncthreads();
    }
    return s_acc[j];
}

// Verify state update: each thread keeps HD/4 rows of one value column of the state in
// registers across all T tokens. NEVER writes ssm_state_ro.
// grid = Q4_SSM_NV, block = dim3(HD, 4).
template <int HD>
__global__ __launch_bounds__(4 * HD, 1)
void k_gdn_state_update_ro(
    const float * __restrict__ qkv_conv,
    const float * __restrict__ qkvz,
    const float * __restrict__ ba,
    const float * __restrict__ ssm_a,
    const float * __restrict__ dt_b,
    const float * __restrict__ sn_w,
    const float * __restrict__ ssm_state_ro,
    float * __restrict__ tmp_ssm_out,
    float * __restrict__ out_v,
    int T,
    float eps
) {
    constexpr int RG = 4;
    constexpr int RPG = HD / RG; // 32
    const int h  = blockIdx.x;  // 0..Q4_SSM_NV-1
    const int j  = threadIdx.x; // 0..HD-1, value column
    const int rg = threadIdx.y; // 0..RG-1, row group
    const int i0 = rg * RPG;
    const int kh = h % Q4_SSM_NK;

    __shared__ float s_k[HD], s_q[HD], s_oh[HD];
    __shared__ float s_kv[HD], s_o[HD]; // separate: kv_mem is still being read when o starts

    const float *S_ro = ssm_state_ro + static_cast<size_t>(h) * HD * HD;
    float S[RPG];
    #pragma unroll
    for (int l = 0; l < RPG; ++l) S[l] = S_ro[(i0 + l) * HD + j];

    for (int t = 0; t < T; ++t) {
        const float *qc_t = qkv_conv + static_cast<size_t>(t) * Q4_SSM_CONV_CH;
        const float *ba_t = ba       + static_cast<size_t>(t) * GDN_BA_STRIDE;

        if (rg == 0) {
            s_k[j] = qc_t[GDN_KEY_DIM + kh * HD + j];
            s_q[j] = qc_t[kh * HD + j] * rsqrtf(static_cast<float>(HD));
        }
        const float v        = qc_t[2 * GDN_KEY_DIM + h * HD + j];
        const float beta     = ops::sigmoid(ba_t[h]);
        const float alpha_sp = log1pf(expf(ba_t[Q4_SSM_NV + h] + dt_b[h]));
        const float decay    = expf(alpha_sp * ssm_a[h]);
        __syncthreads();

        #pragma unroll
        for (int l = 0; l < RPG; ++l) S[l] *= decay;
        const float kv_mem = g_chain_dot<RG>(S, s_k + i0, s_kv, rg, j);

        const float delta = beta * (v - kv_mem);
        #pragma unroll
        for (int l = 0; l < RPG; ++l) S[l] += s_k[i0 + l] * delta;
        const float o = g_chain_dot<RG>(S, s_q + i0, s_o, rg, j);

        float oh = 0.0f;
        if (rg == 0) {
            oh = o;
            s_oh[j] = oh * oh;
        }
        __syncthreads();

        if (rg == 0) {
            const float inv = rsqrtf(ops::sum128_4warp(s_oh, j) * (1.0f / static_cast<float>(HD)) + eps);
            const float norm_v = oh * inv * sn_w[j];
            out_v[static_cast<size_t>(t) * Q4_SSM_Z_DIM + h * HD + j] =
                norm_v * ops::sigmoid(qkvz[static_cast<size_t>(t) * GDN_QKVZ_STRIDE + Q4_SSM_CONV_CH + h * HD + j]);
        }
    }

    if (tmp_ssm_out) {
        float *S_dst = tmp_ssm_out + static_cast<size_t>(h) * HD * HD;
        #pragma unroll
        for (int l = 0; l < RPG; ++l) S_dst[(i0 + l) * HD + j] = S[l];
    }
}

// Chunked-prefill GDN state update: column-split i-reduction (4 threads per value
// column, 512 threads/block = 16 warps/head) with the full 128x128 state held in
// registers across all T tokens; updates live state in place and writes out_v.
template <int HD>
__global__ __launch_bounds__(512, 1)
void k_gdn_state_update_prefill(
    const float * __restrict__ qkv_conv,
    const float * __restrict__ qkvz,
    const float * __restrict__ ba,
    const float * __restrict__ ssm_a,
    const float * __restrict__ dt_b,
    const float * __restrict__ sn_w,
    float * __restrict__ ssm_state,
    float * __restrict__ out_v,
    int T,
    float eps
) {
    constexpr int NC = 4;
    constexpr int SEG = HD / NC; // 32
    const int h   = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const int j   = tid >> 2;    // 0..127 value column
    const int c   = tid & 3;     // 0..3 i-segment
    const int kh  = h % Q4_SSM_NK;

    __shared__ float s_k[HD], s_q[HD], s_v[HD], s_oh[HD];
    __shared__ float s_beta, s_decay;

    float *state_col = ssm_state + static_cast<size_t>(h) * HD * HD;
    const int i0 = c * SEG;
    float S[SEG];
    #pragma unroll
    for (int l = 0; l < SEG; ++l) {
        S[l] = state_col[(i0 + l) * HD + j];
    }

    for (int t = 0; t < T; ++t) {
        const float *qc_t   = qkv_conv + static_cast<size_t>(t) * Q4_SSM_CONV_CH;
        const float *qkvz_t = qkvz     + static_cast<size_t>(t) * GDN_QKVZ_STRIDE;
        const float *ba_t   = ba       + static_cast<size_t>(t) * GDN_BA_STRIDE;
        if (tid < HD) {
            s_k[tid] = qc_t[GDN_KEY_DIM + kh * HD + tid];
            s_q[tid] = qc_t[kh * HD + tid] * rsqrtf(static_cast<float>(HD));
            s_v[tid] = qc_t[2 * GDN_KEY_DIM + h * HD + tid];
        }
        if (tid == 0) {
            s_beta = ops::sigmoid(ba_t[h]);
            const float alpha_sp = log1pf(expf(ba_t[Q4_SSM_NV + h] + dt_b[h]));
            s_decay = expf(alpha_sp * ssm_a[h]);
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta  = s_beta;
        float kv_mem = 0.0f;
        #pragma unroll
        for (int l = 0; l < SEG; ++l) {
            float sv = S[l] * decay;
            S[l] = sv;
            kv_mem += sv * s_k[i0 + l];
        }
        kv_mem += __shfl_xor_sync(0xffffffffu, kv_mem, 1);
        kv_mem += __shfl_xor_sync(0xffffffffu, kv_mem, 2);

        const float delta = beta * (s_v[j] - kv_mem);
        float oh = 0.0f;
        #pragma unroll
        for (int l = 0; l < SEG; ++l) {
            const float sv = S[l] + s_k[i0 + l] * delta;
            S[l] = sv;
            oh += sv * s_q[i0 + l];
        }
        oh += __shfl_xor_sync(0xffffffffu, oh, 1);
        oh += __shfl_xor_sync(0xffffffffu, oh, 2);

        if (c == 0) s_oh[j] = oh * oh;
        __syncthreads();
        ops::block_sum_halving<HD>(s_oh, tid);
        const float inv = ops::rms_inv_from_sum<HD>(s_oh[0], eps);
        if (c == 0) {
            float *ov_t = out_v + static_cast<size_t>(t) * Q4_SSM_Z_DIM;
            const float norm_v = oh * inv * sn_w[j];
            ov_t[h * HD + j] = norm_v * ops::sigmoid(qkvz_t[Q4_SSM_CONV_CH + h * HD + j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int l = 0; l < SEG; ++l) {
        state_col[(i0 + l) * HD + j] = S[l];
    }
}

// Same recurrence as k_gdn_state_update_prefill, B = 4 tokens per step. With S the state before the step, P_b the
// product of decays up to token b and f_p the delta of token p decayed up to b:
//   S_b = P_b S + sum_{p <= b} k_p f_p,  so  k_b S_b-1 and q_b S_b follow from S k_b, S q_b and the dots k_p.k_b, k_p.q_b.
// The state is read for 4 tokens at once and written once. Thread tile: 16 keys x 2 value columns.
template <int HD>
__global__ __launch_bounds__(512, 1)
void k_gdn_state_update_prefill_b4(
    const float * __restrict__ qkv_conv,
    const float * __restrict__ qkvz,
    const float * __restrict__ ba,
    const float * __restrict__ ssm_a,
    const float * __restrict__ dt_b,
    const float * __restrict__ sn_w,
    float * __restrict__ ssm_state,
    float * __restrict__ out_v,
    int T,
    float eps
) {
    constexpr int B = 4, NI = 16;
    static_assert(HD == 128, "512 threads = 64 column pairs x 8 key segments");
    const int h = blockIdx.x, kh = h % Q4_SSM_NK;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int i0 = (lane & 7) * 4; // this lane's keys: i0..i0+3 in each run of 32, so a warp reads 32 consecutive words
    auto key = [&](int l) { return (l >> 2) * 32 + i0 + (l & 3); };
    const int j0 = (wid * 4 + (lane >> 3)) * 2;

    __shared__ float s_k[B][HD], s_q[B][HD], s_v[B][HD], s_o[B][HD];
    __shared__ float s_kk[B][B], s_kq[B][B]; // [b][p]
    __shared__ float s_beta[B], s_decay[B], s_inv[B];

    float *state = ssm_state + static_cast<size_t>(h) * HD * HD + j0;
    float S[NI][2];
    #pragma unroll
    for (int l = 0; l < NI; ++l) {
        const float2 v = *reinterpret_cast<const float2 *>(state + key(l) * HD);
        S[l][0] = v.x; S[l][1] = v.y;
    }

    // Inputs of a step are fetched one step ahead, so that the compute hides their latency.
    // Tokens past the end get k = q = 0, beta = 0, decay = 1 and change nothing.
    const int sb = tid >> 7, sd = tid & 127;
    float nk, nq, nv, nbeta = 0.0f, ndecay = 1.0f;
    auto fetch = [&](int t) {
        const bool live = t < T;
        const float *qc = qkv_conv + static_cast<size_t>(live ? t : 0) * Q4_SSM_CONV_CH;
        nk = live ? qc[GDN_KEY_DIM + kh * HD + sd] : 0.0f;
        nq = live ? qc[kh * HD + sd] * rsqrtf(static_cast<float>(HD)) : 0.0f;
        nv = live ? qc[2 * GDN_KEY_DIM + h * HD + sd] : 0.0f;
        if (sd == 0) {
            const float *ba_t = ba + static_cast<size_t>(live ? t : 0) * GDN_BA_STRIDE;
            const float alpha_sp = log1pf(expf(ba_t[Q4_SSM_NV + h] + dt_b[h]));
            nbeta  = live ? ops::sigmoid(ba_t[h]) : 0.0f;
            ndecay = live ? expf(alpha_sp * ssm_a[h]) : 1.0f;
        }
    };
    fetch(sb);

    for (int t0 = 0; t0 < T; t0 += B) {
        s_k[sb][sd] = nk; s_q[sb][sd] = nq; s_v[sb][sd] = nv;
        if (sd == 0) { s_beta[sb] = nbeta; s_decay[sb] = ndecay; }
        __syncthreads();
        fetch(t0 + B + sb);
        float2 z[B];
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            z[b] = make_float2(0.0f, 0.0f);
            if ((lane & 7) == 0 && t0 + b < T) {
                z[b] = *reinterpret_cast<const float2 *>(
                    qkvz + static_cast<size_t>(t0 + b) * GDN_QKVZ_STRIDE + Q4_SSM_CONV_CH + h * HD + j0);
            }
        }

        { // one (b, p) pair of key dots per warp
            const int b = wid >> 2, p = wid & 3;
            const float4 kp = reinterpret_cast<const float4 *>(s_k[p])[lane];
            const float4 kb = reinterpret_cast<const float4 *>(s_k[b])[lane];
            const float4 qb = reinterpret_cast<const float4 *>(s_q[b])[lane];
            const float kk = ops::warp_sum(kp.x * kb.x + kp.y * kb.y + kp.z * kb.z + kp.w * kb.w);
            const float kq = ops::warp_sum(kp.x * qb.x + kp.y * qb.y + kp.z * qb.z + kp.w * qb.w);
            if (lane == 0) { s_kk[b][p] = kk; s_kq[b][p] = kq; }
        }
        float sk[B][2], sq[B][2]; // S k_b, S q_b for this thread's two columns
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float k0 = 0.0f, k1 = 0.0f, q0 = 0.0f, q1 = 0.0f;
            #pragma unroll
            for (int l = 0; l < NI; l += 4) {
                const float4 kv = *reinterpret_cast<const float4 *>(s_k[b] + key(l));
                const float4 qv = *reinterpret_cast<const float4 *>(s_q[b] + key(l));
                k0 += S[l][0] * kv.x; k0 += S[l + 1][0] * kv.y; k0 += S[l + 2][0] * kv.z; k0 += S[l + 3][0] * kv.w;
                k1 += S[l][1] * kv.x; k1 += S[l + 1][1] * kv.y; k1 += S[l + 2][1] * kv.z; k1 += S[l + 3][1] * kv.w;
                q0 += S[l][0] * qv.x; q0 += S[l + 1][0] * qv.y; q0 += S[l + 2][0] * qv.z; q0 += S[l + 3][0] * qv.w;
                q1 += S[l][1] * qv.x; q1 += S[l + 1][1] * qv.y; q1 += S[l + 2][1] * qv.z; q1 += S[l + 3][1] * qv.w;
            }
            #pragma unroll
            for (int m = 1; m < 8; m <<= 1) {
                k0 += __shfl_xor_sync(0xffffffffu, k0, m);
                k1 += __shfl_xor_sync(0xffffffffu, k1, m);
                q0 += __shfl_xor_sync(0xffffffffu, q0, m);
                q1 += __shfl_xor_sync(0xffffffffu, q1, m);
            }
            sk[b][0] = k0; sk[b][1] = k1; sq[b][0] = q0; sq[b][1] = q1;
        }
        __syncthreads();

        float P = 1.0f, f[B][2], o[B][2];
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const float decay = s_decay[b], beta = s_beta[b];
            const float4 kk = *reinterpret_cast<const float4 *>(s_kk[b]), kq = *reinterpret_cast<const float4 *>(s_kq[b]);
            const float kkv[B] = {kk.x, kk.y, kk.z, kk.w}, kqv[B] = {kq.x, kq.y, kq.z, kq.w};
            const float2 v = *reinterpret_cast<const float2 *>(s_v[b] + j0);
            P *= decay;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                float kv_mem = P * sk[b][c], ov = P * sq[b][c];
                #pragma unroll
                for (int p = 0; p < b; ++p) {
                    f[p][c] *= decay;
                    kv_mem += f[p][c] * kkv[p];
                    ov += f[p][c] * kqv[p];
                }
                f[b][c] = beta * ((c ? v.y : v.x) - kv_mem);
                o[b][c] = ov + f[b][c] * kqv[b];
            }
            if ((lane & 7) == 0) *reinterpret_cast<float2 *>(s_o[b] + j0) = make_float2(o[b][0], o[b][1]);
        }
        #pragma unroll
        for (int l = 0; l < NI; l += 4) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { S[l + i][0] *= P; S[l + i][1] *= P; }
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4 kv = *reinterpret_cast<const float4 *>(s_k[b] + key(l));
                S[l][0] += kv.x * f[b][0];     S[l][1] += kv.x * f[b][1];
                S[l + 1][0] += kv.y * f[b][0]; S[l + 1][1] += kv.y * f[b][1];
                S[l + 2][0] += kv.z * f[b][0]; S[l + 2][1] += kv.z * f[b][1];
                S[l + 3][0] += kv.w * f[b][0]; S[l + 3][1] += kv.w * f[b][1];
            }
        }
        __syncthreads();

        if (wid < B) {
            const float4 v = reinterpret_cast<const float4 *>(s_o[wid])[lane];
            const float ss = ops::warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
            if (lane == 0) s_inv[wid] = ops::rms_inv_from_sum<HD>(ss, eps);
        }
        __syncthreads();
        if ((lane & 7) == 0) {
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                const int t = t0 + b;
                if (t >= T) break;
                float *y = out_v + static_cast<size_t>(t) * Q4_SSM_Z_DIM + h * HD + j0;
                #pragma unroll
                for (int c = 0; c < 2; ++c) y[c] = o[b][c] * s_inv[b] * sn_w[j0 + c] * ops::sigmoid(c ? z[b].y : z[b].x);
            }
        }
    }
    #pragma unroll
    for (int l = 0; l < NI; ++l) *reinterpret_cast<float2 *>(state + key(l) * HD) = make_float2(S[l][0], S[l][1]);
}

// Same recurrence and algebra as k_gdn_state_update_prefill_b4, G = 16 tokens per step (chunk size and idea from Strata's
// gdn_chunk_*_kernel, see ATTRIBUTION.md), all FP32. Thread tile: 16 keys x 4 value columns of the state in registers.
// Per step: S k_t, S q_t and the dots k_t.k_i, q_t.k_i; then one thread per value column solves the 16 tokens in order;
// then the state takes the 16 decayed deltas at once.
template <int HD>
__global__ __launch_bounds__(256, 1)
void k_gdn_state_update_prefill_chunk(
    const float * __restrict__ qkv_conv,
    const float * __restrict__ qkvz,
    const float * __restrict__ ba,
    const float * __restrict__ ssm_a,
    const float * __restrict__ dt_b,
    const float * __restrict__ sn_w,
    float * __restrict__ ssm_state,
    float * __restrict__ out_v,
    int T,
    float eps
) {
    static_assert(HD == 128, "256 threads = 32 column groups x 8 key segments");
    constexpr int G = 16, C = 4, NR = 4; // tokens per step, columns per thread, runs of 4 keys per thread
    constexpr int RS = HD + 4;           // padded rows: the 4 tokens of a dot tile fall on different banks
    const int h = blockIdx.x, kh = h % Q4_SSM_NK;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int j0 = (wid * 4 + (lane >> 3)) * C;
    const bool col = tid < HD; // this thread also owns value column tid
    auto key = [&](int l) { return l * 32 + (lane & 7) * 4; };

    __shared__ __align__(16) float s_kq[2][G][RS];   // k, q
    __shared__ __align__(16) float s_skq[2][G][RS];  // S k, S q; after the solve [0] holds the decayed deltas
    __shared__ __align__(16) float s_dot[2][G][G];   // [0][t][i] = k_t.k_i, [1][t][i] = q_t.k_i, for i <= t
    __shared__ float s_beta[G], s_decay[G], s_ss[HD / 32][G];

    float *state = ssm_state + static_cast<size_t>(h) * HD * HD + j0;
    float S[NR][4][C];
    #pragma unroll
    for (int l = 0; l < NR; ++l)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = *reinterpret_cast<const float4 *>(state + (key(l) + i) * HD);
            S[l][i][0] = v.x; S[l][i][1] = v.y; S[l][i][2] = v.z; S[l][i][3] = v.w;
        }

    // k, q, beta and decay are fetched one step ahead, so that the compute hides their latency.
    // Tokens past the end get k = q = 0, beta = 0, decay = 1 and change nothing.
    constexpr int NF = 2 * G * HD / 4 / 256;
    float4 nkq[NF];
    float nbeta, ndecay;
    auto fetch = [&](int t0) {
        #pragma unroll
        for (int m = 0; m < NF; ++m) {
            const int p = tid + m * 256, t = t0 + (p / (HD / 4)) % G;
            nkq[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < T) {
                nkq[m] = *reinterpret_cast<const float4 *>(qkv_conv + static_cast<size_t>(t) * Q4_SSM_CONV_CH +
                                                           (p < G * HD / 4 ? GDN_KEY_DIM : 0) + kh * HD + (p % (HD / 4)) * 4);
            }
        }
        nbeta = 0.0f; ndecay = 1.0f;
        if (tid < G && t0 + tid < T) {
            const float *ba_t = ba + static_cast<size_t>(t0 + tid) * GDN_BA_STRIDE;
            nbeta  = ops::sigmoid(ba_t[h]);
            ndecay = expf(log1pf(expf(ba_t[Q4_SSM_NV + h] + dt_b[h])) * ssm_a[h]);
        }
    };
    fetch(0);

    for (int t0 = 0; t0 < T; t0 += G) {
        #pragma unroll
        for (int m = 0; m < NF; ++m) {
            const int p = tid + m * 256, w = p / (G * HD / 4);
            const float sc = w ? rsqrtf(static_cast<float>(HD)) : 1.0f;
            *reinterpret_cast<float4 *>(&s_kq[w][(p / (HD / 4)) % G][(p % (HD / 4)) * 4]) =
                make_float4(nkq[m].x * sc, nkq[m].y * sc, nkq[m].z * sc, nkq[m].w * sc);
        }
        if (tid < G) { s_beta[tid] = nbeta; s_decay[tid] = ndecay; }
        float v[G], z[G];
        #pragma unroll
        for (int t = 0; t < G; ++t) {
            v[t] = 0.0f; z[t] = 0.0f;
            if (col && t0 + t < T) {
                v[t] = qkv_conv[static_cast<size_t>(t0 + t) * Q4_SSM_CONV_CH + 2 * GDN_KEY_DIM + h * HD + tid];
                z[t] = qkvz[static_cast<size_t>(t0 + t) * GDN_QKVZ_STRIDE + Q4_SSM_CONV_CH + h * HD + tid];
            }
        }
        __syncthreads();
        fetch(t0 + G);

        { // 16 lanes per tile of 4 x 4 tokens
            const int tile = tid >> 4, ti = (tile >> 2) * 4, ii = (tile & 3) * 4;
            if (ii <= ti) {
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float d[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) d[i] = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < HD; r += 64) {
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float4 k = *reinterpret_cast<const float4 *>(&s_kq[0][ii + b][r + (tid & 15) * 4]);
                            #pragma unroll
                            for (int a = 0; a < 4; ++a) {
                                const float4 x = *reinterpret_cast<const float4 *>(&s_kq[w][ti + a][r + (tid & 15) * 4]);
                                float &y = d[a * 4 + b];
                                y += x.x * k.x; y += x.y * k.y; y += x.z * k.z; y += x.w * k.w;
                            }
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 16; ++i)
                        #pragma unroll
                        for (int m = 8; m; m >>= 1) d[i] += __shfl_xor_sync(0xffffu << (lane & 16), d[i], m);
                    if ((tid & 15) < 4) {
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            if ((tid & 15) == a) {
                                *reinterpret_cast<float4 *>(&s_dot[w][ti + a][ii]) =
                                    make_float4(d[a * 4], d[a * 4 + 1], d[a * 4 + 2], d[a * 4 + 3]);
                            }
                        }
                    }
                }
            }
        }
        // S k_t and S q_t, 8 tokens at a time: the 8 lanes of a column group each end with one token's sums
        #pragma unroll
        for (int w = 0; w < 2; ++w)
            #pragma unroll
            for (int tg = 0; tg < G; tg += 8) {
                float x[8 * C];
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    #pragma unroll
                    for (int c = 0; c < C; ++c) x[t * C + c] = 0.0f;
                    #pragma unroll
                    for (int l = 0; l < NR; ++l) {
                        const float4 k = *reinterpret_cast<const float4 *>(&s_kq[w][tg + t][key(l)]);
                        #pragma unroll
                        for (int c = 0; c < C; ++c) {
                            float &y = x[t * C + c];
                            y += S[l][0][c] * k.x; y += S[l][1][c] * k.y; y += S[l][2][c] * k.z; y += S[l][3][c] * k.w;
                        }
                    }
                }
                ops::warp_sum_halving<4, 8 * C>(x, lane);
                *reinterpret_cast<float4 *>(&s_skq[w][tg + (lane & 7)][j0]) = make_float4(x[0], x[1], x[2], x[3]);
            }
        __syncthreads();

        float P = 1.0f, o[G];
        if (col) {
            float f[G];
            #pragma unroll
            for (int t = 0; t < G; ++t) {
                const float decay = s_decay[t];
                P *= decay;
                float kv_mem = P * s_skq[0][t][tid], ov = P * s_skq[1][t][tid], qk = 0.0f;
                #pragma unroll
                for (int i0 = 0; i0 <= t; i0 += 4) {
                    const float4 kk = *reinterpret_cast<const float4 *>(&s_dot[0][t][i0]);
                    const float4 kq = *reinterpret_cast<const float4 *>(&s_dot[1][t][i0]);
                    const float kkv[4] = {kk.x, kk.y, kk.z, kk.w}, kqv[4] = {kq.x, kq.y, kq.z, kq.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i0 + i < t) {
                            f[i0 + i] *= decay;
                            kv_mem += f[i0 + i] * kkv[i];
                            ov += f[i0 + i] * kqv[i];
                        } else if (i0 + i == t) {
                            qk = kqv[i];
                        }
                    }
                }
                f[t] = s_beta[t] * (v[t] - kv_mem);
                o[t] = ov + f[t] * qk;
            }
            float ss[G];
            #pragma unroll
            for (int t = 0; t < G; ++t) { s_skq[0][t][tid] = f[t]; ss[t] = o[t] * o[t]; }
            ops::warp_sum_halving<16, G>(ss, lane);
            if ((lane & 1) == 0) s_ss[wid][lane >> 1] = ss[0];
        } else {
            #pragma unroll
            for (int t = 0; t < G; ++t) P *= s_decay[t];
        }
        __syncthreads();

        #pragma unroll
        for (int l = 0; l < NR; ++l)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int c = 0; c < C; ++c) S[l][i][c] *= P;
        #pragma unroll
        for (int t = 0; t < G; ++t) {
            const float4 f = *reinterpret_cast<const float4 *>(&s_skq[0][t][j0]);
            const float fv[C] = {f.x, f.y, f.z, f.w};
            #pragma unroll
            for (int l = 0; l < NR; ++l) {
                const float4 k = *reinterpret_cast<const float4 *>(&s_kq[0][t][key(l)]);
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    S[l][0][c] += k.x * fv[c]; S[l][1][c] += k.y * fv[c];
                    S[l][2][c] += k.z * fv[c]; S[l][3][c] += k.w * fv[c];
                }
            }
        }
        if (col) {
            const float nw = sn_w[tid];
            #pragma unroll
            for (int t = 0; t < G; ++t) {
                if (t0 + t >= T) break;
                const float inv = ops::rms_inv_from_sum<HD>((s_ss[0][t] + s_ss[1][t]) + (s_ss[2][t] + s_ss[3][t]), eps);
                out_v[static_cast<size_t>(t0 + t) * Q4_SSM_Z_DIM + h * HD + tid] = o[t] * inv * nw * ops::sigmoid(z[t]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int l = 0; l < NR; ++l)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            *reinterpret_cast<float4 *>(state + (key(l) + i) * HD) = make_float4(S[l][i][0], S[l][i][1], S[l][i][2], S[l][i][3]);
}

// Single-launch fused commit kernel: replays conv_state + ssm_state for `n_accept` tokens.
// grid = dim3(Q4_SSM_NV, n_layers), block = Q4_SSM_HD (128).
// Total threads per layer = 32 * 128 = 4096 -> each thread updates 2 conv channels (8192 total).
template <int HD>
__device__ __forceinline__ void d_gdn_commit_impl(
    const GdnCommitLayerDesc &desc,
    int n_accept
) {
    const int h  = blockIdx.x; // 0..Q4_SSM_NV-1
    const int j  = threadIdx.x; // 0..HD-1
    const int kh = h % Q4_SSM_NK;

    // 1. Update conv_state (2 channels per thread, purely in registers)
    if (desc.d_qkv_raw && desc.d_conv_state) {
        const int base_c = h * HD + j;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int c = base_c + pass * (Q4_SSM_NV * HD);
            float *ch = desc.d_conv_state + static_cast<size_t>(c) * GDN_HIST;
            float h0 = ch[0], h1 = ch[1], h2 = ch[2];
            for (int t = 0; t < n_accept; ++t) {
                const float xr = desc.d_qkv_raw[static_cast<size_t>(t) * desc.qkv_raw_stride + c];
                h0 = h1;
                h1 = h2;
                h2 = xr;
            }
            ch[0] = h0;
            ch[1] = h1;
            ch[2] = h2;
        }
    }

    // 2. Update ssm_state in 64 KiB dynamic SMEM (skips output / RMSNorm / z gate!)
    __shared__ float s_k[HD];
    extern __shared__ float s_state[]; // HD * HD

    float *S = desc.d_ssm_state + static_cast<size_t>(h) * HD * HD;
    #pragma unroll 4
    for (int i = 0; i < HD; ++i) s_state[i * HD + j] = S[i * HD + j];

    for (int t = 0; t < n_accept; ++t) {
        const float *qc_t = desc.d_qkv_conv + static_cast<size_t>(t) * Q4_SSM_CONV_CH;
        const float *ba_t = desc.d_ba       + static_cast<size_t>(t) * GDN_BA_STRIDE;

        s_k[j] = qc_t[GDN_KEY_DIM + kh * HD + j];
        __syncthreads();

        const float beta     = ops::sigmoid(ba_t[h]);
        const float alpha_sp = log1pf(expf(ba_t[Q4_SSM_NV + h] + desc.d_dt_bias[h]));
        const float decay    = expf(alpha_sp * desc.d_a[h]);

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < HD; ++i) {
            const float s_ij = s_state[i * HD + j] * decay;
            s_state[i * HD + j] = s_ij;
            kv_mem += s_ij * s_k[i];
        }
        const float delta = beta * (qc_t[2 * GDN_KEY_DIM + h * HD + j] - kv_mem);

        #pragma unroll 4
        for (int i = 0; i < HD; ++i) {
            s_state[i * HD + j] += s_k[i] * delta;
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (int i = 0; i < HD; ++i) S[i * HD + j] = s_state[i * HD + j];
}

template <int HD>
__global__ __launch_bounds__(HD)
void k_gdn_commit_one(GdnCommitLayerDesc desc, int n_accept) {
    d_gdn_commit_impl<HD>(desc, n_accept);
}

template <int HD>
__global__ __launch_bounds__(HD)
void k_gdn_commit_all(const GdnCommitLayerDesc * __restrict__ descs, int n_accept) {
    d_gdn_commit_impl<HD>(descs[blockIdx.y], n_accept);
}

static bool gdn_ensure_smem() {
    static int ok = -1;
    if (ok < 0) {
        constexpr int smem_bytes = Q4_SSM_HD * Q4_SSM_HD * static_cast<int>(sizeof(float));
        cudaError_t e2 = cudaFuncSetAttribute(
            k_gdn_commit_one<Q4_SSM_HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        cudaError_t e3 = cudaFuncSetAttribute(
            k_gdn_commit_all<Q4_SSM_HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        ok = (e2 == cudaSuccess && e3 == cudaSuccess) ? 1 : 0;
        if (!ok) (void)cudaGetLastError();
    }
    return ok != 0;
}

// ============================================================================
// PART 2: QSA + KV CACHE KERNELS (KV_INT8 & KV_K8V4 Signed-FWHT-256)
// ============================================================================

template <KvMode MODE>
__global__ void k_attn_prep_rope_kv(
    const float * __restrict__ qfull,
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ qn_w,
    const float * __restrict__ kn_w,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    void * __restrict__ k_cache,
    void * __restrict__ v_cache,
    int pos0,
    int layer_id,
    float rope_base,
    float eps,
    const int * __restrict__ d_pos0 = nullptr
) {
    const int b   = blockIdx.x; // 0..nh+nkv-1
    const int t   = blockIdx.y;
    const int d   = threadIdx.x; // 0..255
    const int pos = (d_pos0 ? *d_pos0 : pos0) + t;

    __shared__ float s_buf[Q4_HEAD_DIM];
    __shared__ float s_ss[Q4_HEAD_DIM];

    if (b < Q4_N_HEADS) {
        const float *qh = qfull + static_cast<size_t>(t) * (2 * QSA_Q_STRIDE) + b * 2 * Q4_HEAD_DIM;
        const float *gh = qh + Q4_HEAD_DIM;
        float *gout = gate_out + static_cast<size_t>(t) * QSA_Q_STRIDE + b * Q4_HEAD_DIM;
        float *qout = q_out    + static_cast<size_t>(t) * QSA_Q_STRIDE + b * Q4_HEAD_DIM;

        gout[d] = gh[d];
        const float x = qh[d];
        s_buf[d] = x;
        s_ss[d]  = x * x;
        __syncthreads();
        ops::block_sum_halving<Q4_HEAD_DIM>(s_ss, d);
        const float inv = ops::rms_inv_from_sum<Q4_HEAD_DIM>(s_ss[0], eps);
        s_buf[d] = x * inv * qn_w[d];
        __syncthreads();
        if (d < QSA_HALF_ROT) {
            float cs, sn, r0, r1;
            ops::rope_cos_sin<Q4_ROPE_DIM>(pos, d, rope_base, cs, sn);
            const float x0 = s_buf[d], x1 = s_buf[d + QSA_HALF_ROT];
            ops::rope_rotate_pair(cs, sn, x0, x1, r0, r1);
            qout[d]                = r0;
            qout[d + QSA_HALF_ROT] = r1;
        } else if (d >= Q4_ROPE_DIM) {
            qout[d] = s_buf[d];
        }
    } else {
        const int kvh = b - Q4_N_HEADS;
        const float *vc = vcur + static_cast<size_t>(t) * Q4_KV_DIM + kvh * Q4_HEAD_DIM;
        const float *kc = kcur + static_cast<size_t>(t) * Q4_KV_DIM + kvh * Q4_HEAD_DIM;

        // 1. Write V (LS scale; Signed-FWHT-256 + int4 for KV_K8V4)
        if (MODE == KV_K8V4) {
            s_buf[d] = vc[d] * qsa_rademacher_sign(layer_id, d);
            __syncthreads();
            for (int stride = 1; stride < Q4_HEAD_DIM; stride <<= 1) {
                const float partner = s_buf[d ^ stride];
                const float val = (d & stride) ? (partner - s_buf[d]) : (s_buf[d] + partner);
                __syncthreads();
                s_buf[d] = val;
                __syncthreads();
            }
            const float v_rot = s_buf[d] * INV_SQRT_256;
            QsaBlkQ4 *v_row = reinterpret_cast<QsaBlkQ4 *>(v_cache)
                            + static_cast<size_t>(pos) * QSA_KV_BLKS
                            + kvh * QSA_BLK_PER_HEAD;
            qsa_quant_q4_ls_warp(v_rot, d, v_row);
            __syncthreads();
        } else {
            QsaBlkQ8 *v_row = reinterpret_cast<QsaBlkQ8 *>(v_cache)
                            + static_cast<size_t>(pos) * QSA_KV_BLKS
                            + kvh * QSA_BLK_PER_HEAD;
            qsa_quant_q8_ls_warp(vc[d], d, v_row);
        }

        // 2. Write K (unrotated; RMSNorm + partial NeoX RoPE + q8_0 with NC scale)
        const float x = kc[d];
        s_buf[d] = x;
        s_ss[d]  = x * x;
        __syncthreads();
        ops::block_sum_halving<Q4_HEAD_DIM>(s_ss, d);
        const float inv = ops::rms_inv_from_sum<Q4_HEAD_DIM>(s_ss[0], eps);
        s_buf[d] = x * inv * kn_w[d];
        __syncthreads();
        if (d < QSA_HALF_ROT) {
            float cs, sn, r0, r1;
            ops::rope_cos_sin<Q4_ROPE_DIM>(pos, d, rope_base, cs, sn);
            const float x0 = s_buf[d], x1 = s_buf[d + QSA_HALF_ROT];
            ops::rope_rotate_pair(cs, sn, x0, x1, r0, r1);
            s_buf[d]                = r0;
            s_buf[d + QSA_HALF_ROT] = r1;
        }
        __syncthreads();
        QsaBlkQ8 *k_row = reinterpret_cast<QsaBlkQ8 *>(k_cache)
                        + static_cast<size_t>(pos) * QSA_KV_BLKS
                        + kvh * QSA_BLK_PER_HEAD;
        qsa_quant_q8_nc_warp(s_buf[d], d, k_row);
    }
}

// K/V-only variant of k_attn_prep_rope_kv (MTP warm-up). Writes K/V caches with the exact
// same V/K normalization, RoPE, quantization and layout, but launches only the Q4_N_KV_HEADS
// blocks (no q_full read, no q/gate write).
template <KvMode MODE>
__global__ void k_attn_prep_rope_kv_only(
    const float * __restrict__ kcur,
    const float * __restrict__ vcur,
    const float * __restrict__ kn_w,
    void * __restrict__ k_cache,
    void * __restrict__ v_cache,
    int pos0,
    int layer_id,
    float rope_base,
    float eps
) {
    const int kvh = blockIdx.x; // 0..nkv-1
    const int t   = blockIdx.y;
    const int d   = threadIdx.x; // 0..255
    const int pos = pos0 + t;

    __shared__ float s_buf[Q4_HEAD_DIM];
    __shared__ float s_ss[Q4_HEAD_DIM];

    const float *vc = vcur + static_cast<size_t>(t) * Q4_KV_DIM + kvh * Q4_HEAD_DIM;
    const float *kc = kcur + static_cast<size_t>(t) * Q4_KV_DIM + kvh * Q4_HEAD_DIM;

    // 1. Write V (LS scale; Signed-FWHT-256 + int4 for KV_K8V4)
    if (MODE == KV_K8V4) {
        s_buf[d] = vc[d] * qsa_rademacher_sign(layer_id, d);
        __syncthreads();
        for (int stride = 1; stride < Q4_HEAD_DIM; stride <<= 1) {
            const float partner = s_buf[d ^ stride];
            const float val = (d & stride) ? (partner - s_buf[d]) : (s_buf[d] + partner);
            __syncthreads();
            s_buf[d] = val;
            __syncthreads();
        }
        const float v_rot = s_buf[d] * INV_SQRT_256;
        QsaBlkQ4 *v_row = reinterpret_cast<QsaBlkQ4 *>(v_cache)
                        + static_cast<size_t>(pos) * QSA_KV_BLKS
                        + kvh * QSA_BLK_PER_HEAD;
        qsa_quant_q4_ls_warp(v_rot, d, v_row);
        __syncthreads();
    } else {
        QsaBlkQ8 *v_row = reinterpret_cast<QsaBlkQ8 *>(v_cache)
                        + static_cast<size_t>(pos) * QSA_KV_BLKS
                        + kvh * QSA_BLK_PER_HEAD;
        qsa_quant_q8_ls_warp(vc[d], d, v_row);
    }

    // 2. Write K (unrotated; RMSNorm + partial NeoX RoPE + q8_0 with NC scale)
    const float x = kc[d];
    s_buf[d] = x;
    s_ss[d]  = x * x;
    __syncthreads();
    ops::block_sum_halving<Q4_HEAD_DIM>(s_ss, d);
    const float inv = ops::rms_inv_from_sum<Q4_HEAD_DIM>(s_ss[0], eps);
    s_buf[d] = x * inv * kn_w[d];
    __syncthreads();
    if (d < QSA_HALF_ROT) {
        float cs, sn, r0, r1;
        ops::rope_cos_sin<Q4_ROPE_DIM>(pos, d, rope_base, cs, sn);
        const float x0 = s_buf[d], x1 = s_buf[d + QSA_HALF_ROT];
        ops::rope_rotate_pair(cs, sn, x0, x1, r0, r1);
        s_buf[d]                = r0;
        s_buf[d + QSA_HALF_ROT] = r1;
    }
    __syncthreads();
    QsaBlkQ8 *k_row = reinterpret_cast<QsaBlkQ8 *>(k_cache)
                    + static_cast<size_t>(pos) * QSA_KV_BLKS
                    + kvh * QSA_BLK_PER_HEAD;
    qsa_quant_q8_nc_warp(s_buf[d], d, k_row);
}

// QSA indexer query RMSNorm + partial NeoX RoPE (in place).
// grid = dim3(Q4_IDX_HEADS, T), block = Q4_IDX_DIM (128).
__global__ void k_qsa_ix_q_norm_rope(
    float * __restrict__ qi,
    const float * __restrict__ gamma,
    int pos0,
    float rope_base,
    float eps,
    const int * __restrict__ d_pos0 = nullptr
) {
    const int h   = blockIdx.x;
    const int tok = blockIdx.y;
    const int d   = threadIdx.x;
    const int pos = (d_pos0 ? *d_pos0 : pos0) + tok;
    float *row = qi + (static_cast<size_t>(tok) * Q4_IDX_HEADS + h) * Q4_IDX_DIM;

    __shared__ float s_ss[Q4_IDX_DIM];
    __shared__ float s_y[Q4_IDX_DIM];
    const float x = row[d];
    s_ss[d] = x * x;
    __syncthreads();
    ops::block_sum_halving<Q4_IDX_DIM>(s_ss, d);
    const float inv = ops::rms_inv_from_sum<Q4_IDX_DIM>(s_ss[0], eps);
    const float y   = x * inv * gamma[d];
    s_y[d] = y;
    __syncthreads();
    if (d < 32) {
        float cs, sn, r0, r1;
        ops::rope_cos_sin<64>(pos, d, rope_base, cs, sn);
        const float a = s_y[d], z = s_y[d + 32];
        ops::rope_rotate_pair(cs, sn, a, z, r0, r1);
        row[d]      = r0;
        row[d + 32] = r1;
    } else if (d >= 64) {
        row[d] = y;
    }
}

// QSA indexer key append + block-of-4 mean pooling + RMSNorm + NeoX RoPE at block start (4*b).
// grid = 1, block = Q4_IDX_DIM (128).
__global__ void k_qsa_indexer_append(
    const float * __restrict__ raw,
    int T,
    int pos0,
    const float * __restrict__ gamma,
    float * __restrict__ tail,
    float * __restrict__ pooled,
    float eps,
    float rope_base,
    const int * __restrict__ d_pos0 = nullptr
) {
    const int d = threadIdx.x;
    const int pos0_eff = d_pos0 ? *d_pos0 : pos0;
    __shared__ float s_red[4];
    __shared__ float s_y[Q4_IDX_DIM];
    for (int t = 0; t < T; ++t) {
        const int pos  = pos0_eff + t;
        const int slot = pos & (Q4_IDX_BLOCK - 1);
        const float in = raw[static_cast<size_t>(t) * Q4_IDX_DIM + d];
        if (slot < Q4_IDX_BLOCK - 1) {
            tail[static_cast<size_t>(pos & (Q4_IDX_TAIL_RING - 1)) * Q4_IDX_DIM + d] = in;
        }
        if (slot == Q4_IDX_BLOCK - 1) {
            const float mean = (tail[((pos - 3) & (Q4_IDX_TAIL_RING - 1)) * Q4_IDX_DIM + d] +
                                tail[((pos - 2) & (Q4_IDX_TAIL_RING - 1)) * Q4_IDX_DIM + d] +
                                tail[((pos - 1) & (Q4_IDX_TAIL_RING - 1)) * Q4_IDX_DIM + d] + in) * 0.25f;
            const float tot = ops::block_sum_warp_slots<4>(mean * mean, s_red, d);
            const float inv = ops::rms_inv_from_sum<Q4_IDX_DIM>(tot, eps);
            const float y   = mean * inv * gamma[d];
            s_y[d] = y;
            __syncthreads();
            const int b = pos >> 2;
            float *prow = pooled + static_cast<size_t>(b) * Q4_IDX_DIM;
            if (d < 32) {
                const int rot_pos = b * Q4_IDX_BLOCK;
                float cs, sn, r0, r1;
                ops::rope_cos_sin<64>(rot_pos, d, rope_base, cs, sn);
                const float a = s_y[d], z = s_y[d + 32];
                ops::rope_rotate_pair(cs, sn, a, z, r0, r1);
                prow[d]      = r0;
                prow[d + 32] = r1;
            } else if (d >= 64) {
                prow[d] = y;
            }
            __syncthreads();
        }
    }
}

// Block scores: sum_h relu(q_h . k_b). grid = dim3(gb, T), block = 256.
__global__ void k_qsa_block_scores(
    const float * __restrict__ pooled,
    const float * __restrict__ qi,
    int pos0,
    int scores_stride,
    float * __restrict__ scores,
    const int * __restrict__ d_pos0 = nullptr
) {
    const int q   = blockIdx.y;
    const int pos = (d_pos0 ? *d_pos0 : pos0) + q;
    const int cg  = (pos + 1) / Q4_IDX_BLOCK;
    if (cg <= QSA_TOPK_BLOCKS) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride_blocks = gridDim.x * 8;
    const float *qrow = qi + static_cast<size_t>(q) * Q4_IDX_HEADS * Q4_IDX_DIM;
    float qv[Q4_IDX_HEADS][4];
    #pragma unroll
    for (int h = 0; h < Q4_IDX_HEADS; ++h) {
        const float4 f = reinterpret_cast<const float4 *>(qrow + h * Q4_IDX_DIM)[lane];
        qv[h][0] = f.x; qv[h][1] = f.y; qv[h][2] = f.z; qv[h][3] = f.w;
    }
    float *srow = scores + static_cast<size_t>(q) * scores_stride;
    for (int b = blockIdx.x * 8 + warp; b < cg; b += stride_blocks) {
        const float4 k4 = reinterpret_cast<const float4 *>(pooled + static_cast<size_t>(b) * Q4_IDX_DIM)[lane];
        float sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < Q4_IDX_HEADS; ++h) {
            float dot = k4.x * qv[h][0] + k4.y * qv[h][1] + k4.z * qv[h][2] + k4.w * qv[h][3];
            dot = ops::warp_sum(dot);
            if (dot > 0.0f) sum += dot;
        }
        if (lane == 0) srow[b] = sum;
    }
}

// Same scores, same bits, with each pooled key read once per NQ queries. One warp = one block x NQ queries, whose slices
// stay in registers. grid = dim3(ceil(T / NQ), g): warps that read the same keys run together and share them through L2.
template <int NQ>
__global__ __launch_bounds__(128)
void k_qsa_block_scores_rows(
    const float * __restrict__ pooled,
    const float * __restrict__ qi,
    int pos0,
    int T,
    int scores_stride,
    float * __restrict__ scores,
    const int * __restrict__ d_pos0
) {
    constexpr int NV = NQ * Q4_IDX_HEADS, LV = 32 / NV; // sums per warp, lanes per sum
    const int q0  = blockIdx.x * NQ;
    const int nq  = T - q0 < NQ ? T - q0 : NQ;
    const int pos = (d_pos0 ? *d_pos0 : pos0) + q0;
    const int cg_max = (pos + nq) / Q4_IDX_BLOCK;
    if (cg_max <= QSA_TOPK_BLOCKS) return;

    const int lane = threadIdx.x & 31;
    float4 qv[NV];
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i / Q4_IDX_HEADS < nq) qv[i] = reinterpret_cast<const float4 *>(qi + (static_cast<size_t>(q0) * Q4_IDX_HEADS + i) * Q4_IDX_DIM)[lane];
    }
    const int q  = lane / (LV * Q4_IDX_HEADS); // the query whose sums end on this lane
    const int cg = (pos + q + 1) / Q4_IDX_BLOCK;
    const bool writes = lane % (LV * Q4_IDX_HEADS) == 0 && q < nq && cg > QSA_TOPK_BLOCKS;
    float *srow = scores + static_cast<size_t>(q0 + q) * scores_stride;
    for (int b = blockIdx.y * 4 + (threadIdx.x >> 5); b < cg_max; b += gridDim.y * 4) {
        const float4 k4 = reinterpret_cast<const float4 *>(pooled + static_cast<size_t>(b) * Q4_IDX_DIM)[lane];
        float v[NV];
        #pragma unroll
        for (int i = 0; i < NV; ++i) v[i] = k4.x * qv[i].x + k4.y * qv[i].y + k4.z * qv[i].z + k4.w * qv[i].w;
        ops::warp_sum_halving<16, NV>(v, lane);
        const float dot = fmaxf(v[0], 0.0f);
        float sum = dot; // heads in ascending order, as in k_qsa_block_scores
        #pragma unroll
        for (int h = 1; h < Q4_IDX_HEADS; ++h) sum += __shfl_down_sync(0xffffffffu, dot, h * LV);
        if (writes && b < cg) srow[b] = sum;
    }
}

// Radix top-512 block selection (ties -> lowest block id), expanded to cells + tail ascending.
__global__ void k_qsa_block_topk(
    const float * __restrict__ scores,
    int scores_stride,
    int pos0,
    int * __restrict__ ids,
    const int * __restrict__ d_pos0 = nullptr
) {
    const int q    = blockIdx.x;
    const int pos  = (d_pos0 ? *d_pos0 : pos0) + q;
    const int n_kv = pos + 1;
    const int cg   = n_kv / Q4_IDX_BLOCK;
    const int tail = n_kv - cg * Q4_IDX_BLOCK;
    if (cg <= QSA_TOPK_BLOCKS) return;

    const float *sc = scores + static_cast<size_t>(q) * scores_stride;
    int *out = ids + static_cast<size_t>(q) * Q4_QSA_ID_STRIDE;
    constexpr int B = 256;
    const int t = threadIdx.x;
    const int per = (cg + B - 1) / B;
    const int b0 = t * per;
    int b1 = b0 + per;
    if (b1 > cg) b1 = cg;

    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_sel[QSA_TOPK_BLOCKS];

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = qsa_order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= QSA_TOPK_BLOCKS) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = QSA_TOPK_BLOCKS - above;

    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = qsa_order_key(sc[b]);
        if (k > thr) gt++;
        else if (k == thr) eq++;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < B; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    int my_eq = eq_budget - s_b[t];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < B; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    __syncthreads();
    int w = s_a[t];
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = qsa_order_key(sc[b]);
        if (k > thr) s_sel[w++] = b;
        else if (k == thr && eq_left > 0) { s_sel[w++] = b; --eq_left; }
    }
    __syncthreads();
    for (int i = t; i < QSA_TOPK_BLOCKS; i += B) {
        const int b = s_sel[i];
        #pragma unroll
        for (int c = 0; c < Q4_IDX_BLOCK; ++c) {
            out[i * Q4_IDX_BLOCK + c] = b * Q4_IDX_BLOCK + c;
        }
    }
    for (int i = t; i < tail; i += B) {
        out[Q4_IDX_TOPK + i] = cg * Q4_IDX_BLOCK + i;
    }
}

__host__ __device__ __forceinline__ int qsa_n_ids(int n_kv) {
    return (n_kv / Q4_IDX_BLOCK <= QSA_TOPK_BLOCKS) ? n_kv : (Q4_IDX_TOPK + (n_kv % Q4_IDX_BLOCK));
}

__host__ __device__ __forceinline__ int qsa_n_splits(int n_ids) {
    const int n = (n_ids + QSA_SPLIT_CELLS - 1) / QSA_SPLIT_CELLS;
    return n < 1 ? 1 : (n > QSA_MAX_SPLITS ? QSA_MAX_SPLITS : n);
}

// Online softmax over selected cells [j_begin, j_end); one warp per query head, 256 threads.
template <KvMode MODE>
__device__ __forceinline__ void qsa_attn_scan(
    const void *k_cache,
    const void *v_cache,
    const int *ids_row,
    bool identity,
    int j_begin,
    int j_end,
    int kvh,
    const float (&qreg)[8],
    float (&oreg)[8],
    float &max_s,
    float &sum_e,
    float *s_k,
    float *s_v
)
{
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const float scale = rsqrtf(static_cast<float>(Q4_HEAD_DIM));
    const QsaBlkQ8 *kc = reinterpret_cast<const QsaBlkQ8 *>(k_cache);
    const int bi = tid >> 5;
    const int li = tid & 31;

    int j0 = j_begin;
    for (; j0 + QSA_ATTN_TILE <= j_end; j0 += QSA_ATTN_TILE) {
        float kvr[QSA_ATTN_TILE], vvr[QSA_ATTN_TILE];
        #pragma unroll
        for (int c = 0; c < QSA_ATTN_TILE; ++c) {
            const int cell = identity ? (j0 + c) : ids_row[j0 + c];
            const QsaBlkQ8 *kb = kc + static_cast<size_t>(cell) * QSA_KV_BLKS + kvh * QSA_BLK_PER_HEAD;
            kvr[c] = g_fp16(kb[bi].d) * static_cast<float>(kb[bi].qs[li]);
            if (MODE == KV_K8V4) {
                const QsaBlkQ4 *vb = reinterpret_cast<const QsaBlkQ4 *>(v_cache)
                                   + static_cast<size_t>(cell) * QSA_KV_BLKS
                                   + kvh * QSA_BLK_PER_HEAD;
                const uint8_t packed = vb[bi].qs[li >> 1];
                const int nib = (li & 1) ? (packed >> 4) : (packed & 0xF);
                vvr[c] = g_fp16(vb[bi].d) * static_cast<float>(nib - 8);
            } else {
                const QsaBlkQ8 *vb = reinterpret_cast<const QsaBlkQ8 *>(v_cache)
                                   + static_cast<size_t>(cell) * QSA_KV_BLKS
                                   + kvh * QSA_BLK_PER_HEAD;
                vvr[c] = g_fp16(vb[bi].d) * static_cast<float>(vb[bi].qs[li]);
            }
        }
        #pragma unroll
        for (int c = 0; c < QSA_ATTN_TILE; ++c) {
            s_k[c * Q4_HEAD_DIM + tid] = kvr[c];
            s_v[c * Q4_HEAD_DIM + tid] = vvr[c];
        }
        __syncthreads();
        #pragma unroll
        for (int c = 0; c < QSA_ATTN_TILE; ++c) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot += qreg[i] * s_k[c * Q4_HEAD_DIM + i * 32 + lane];
            }
            const float sc = ops::warp_sum(dot) * scale;
            const float new_max = fmaxf(max_s, sc);
            const float exp_old = (j0 + c == j_begin) ? 0.0f : expf(max_s - new_max);
            const float exp_cur = expf(sc - new_max);
            sum_e = sum_e * exp_old + exp_cur;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                oreg[i] = oreg[i] * exp_old + exp_cur * s_v[c * Q4_HEAD_DIM + i * 32 + lane];
            }
            max_s = new_max;
        }
        __syncthreads();
    }

    for (int j = j0; j < j_end; ++j) {
        const int cell = identity ? j : ids_row[j];
        const QsaBlkQ8 *kb = kc + static_cast<size_t>(cell) * QSA_KV_BLKS + kvh * QSA_BLK_PER_HEAD;
        s_k[tid] = g_fp16(kb[bi].d) * static_cast<float>(kb[bi].qs[li]);
        if (MODE == KV_K8V4) {
            const QsaBlkQ4 *vb = reinterpret_cast<const QsaBlkQ4 *>(v_cache)
                               + static_cast<size_t>(cell) * QSA_KV_BLKS
                               + kvh * QSA_BLK_PER_HEAD;
            const uint8_t packed = vb[bi].qs[li >> 1];
            const int nib = (li & 1) ? (packed >> 4) : (packed & 0xF);
            s_v[tid] = g_fp16(vb[bi].d) * static_cast<float>(nib - 8);
        } else {
            const QsaBlkQ8 *vb = reinterpret_cast<const QsaBlkQ8 *>(v_cache)
                               + static_cast<size_t>(cell) * QSA_KV_BLKS
                               + kvh * QSA_BLK_PER_HEAD;
            s_v[tid] = g_fp16(vb[bi].d) * static_cast<float>(vb[bi].qs[li]);
        }
        __syncthreads();
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot += qreg[i] * s_k[i * 32 + lane];
        const float sc = ops::warp_sum(dot) * scale;
        const float new_max = fmaxf(max_s, sc);
        const float exp_old = (j == j_begin) ? 0.0f : expf(max_s - new_max);
        const float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            oreg[i] = oreg[i] * exp_old + exp_cur * s_v[i * 32 + lane];
        }
        max_s = new_max;
        __syncthreads();
    }
}

// Normalise, inverse FWHT (K8V4), sigmoid gate.
template <KvMode MODE>
__device__ __forceinline__ void qsa_attn_finish(
    float (&oreg)[8], float sum_e, const float *grow, int layer_id, float *orow
) {
    const int lane = threadIdx.x & 31;
    const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) oreg[i] *= inv;

    if (MODE == KV_K8V4) {
        wht256_warp_strided(oreg);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            oreg[i] *= qsa_rademacher_sign(layer_id, i * 32 + lane);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        orow[i * 32 + lane] = oreg[i] * ops::sigmoid(grow[i * 32 + lane]);
    }
}

// Shared-KV QSA multi-query attention:
//   grid = dim3(T * Q4_N_KV_HEADS), block = 256 (8 warps = 1 warp per query head in GQA group).
//   Each thread tid (0..255) loads exactly 1 dim of K & V per tile slot into SMEM.
//   In KV_K8V4 mode, inverse Signed-FWHT-256 is applied once per head after softmax aggregation.
template <KvMode MODE>
__global__ void k_qsa_attn_row_shared(
    const void * __restrict__ k_cache,
    const void * __restrict__ v_cache,
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const int * __restrict__ ids,
    int pos0,
    int T,
    int layer_id,
    float * __restrict__ attn_pre,
    const int * __restrict__ d_pos0 = nullptr
) {
    const int kvh  = blockIdx.x % Q4_N_KV_HEADS;
    const int qidx = blockIdx.x / Q4_N_KV_HEADS;
    if (qidx >= T) return;

    const int tid  = threadIdx.x; // 0..255
    const int w    = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int h    = kvh * QSA_GQA_GROUP + w;

    const int pos  = (d_pos0 ? *d_pos0 : pos0) + qidx;
    const int n_kv = pos + 1;
    const int cg   = n_kv / Q4_IDX_BLOCK;
    const bool identity = (cg <= QSA_TOPK_BLOCKS);
    const int n_ids = qsa_n_ids(n_kv);
    const int *ids_row = ids + static_cast<size_t>(qidx) * Q4_QSA_ID_STRIDE;

    const float *qrow = q        + static_cast<size_t>(qidx) * QSA_Q_STRIDE + h * Q4_HEAD_DIM;
    const float *grow = gate     + static_cast<size_t>(qidx) * QSA_Q_STRIDE + h * Q4_HEAD_DIM;
    float *orow       = attn_pre + static_cast<size_t>(qidx) * QSA_Q_STRIDE + h * Q4_HEAD_DIM;

    float qreg[8], oreg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qreg[i] = qrow[i * 32 + lane];
        oreg[i] = 0.0f;
    }

    __shared__ float s_k[QSA_ATTN_TILE * Q4_HEAD_DIM];
    __shared__ float s_v[QSA_ATTN_TILE * Q4_HEAD_DIM];

    float max_s = -1e30f;
    float sum_e = 0.0f;
    qsa_attn_scan<MODE>(k_cache, v_cache, ids_row, identity, 0, n_ids, kvh,
                        qreg, oreg, max_s, sum_e, s_k, s_v);
    qsa_attn_finish<MODE>(oreg, sum_e, grow, layer_id, orow);
}

// Split-K: grid = (T * Q4_N_KV_HEADS, n_splits); each CTA scans one slice of the row's cells.
template <KvMode MODE>
__global__ void k_qsa_attn_split_shared(
    const void * __restrict__ k_cache,
    const void * __restrict__ v_cache,
    const float * __restrict__ q,
    const int * __restrict__ ids,
    int pos0,
    int T,
    const int * __restrict__ d_pos0
) {
    const int kvh   = blockIdx.x % Q4_N_KV_HEADS;
    const int qidx  = blockIdx.x / Q4_N_KV_HEADS;
    const int split = blockIdx.y;
    const int lane  = threadIdx.x & 31;
    const int h     = kvh * QSA_GQA_GROUP + (threadIdx.x >> 5);
    if (qidx >= T) return;

    const int n_kv  = (d_pos0 ? *d_pos0 : pos0) + qidx + 1;
    const int n_ids = qsa_n_ids(n_kv);
    const int n     = qsa_n_splits(n_ids); // per row, so the result does not depend on the grid
    if (split >= n) return;

    float qreg[8], oreg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qreg[i] = q[static_cast<size_t>(qidx) * QSA_Q_STRIDE + h * Q4_HEAD_DIM + i * 32 + lane];
        oreg[i] = 0.0f;
    }

    __shared__ float s_k[QSA_ATTN_TILE * Q4_HEAD_DIM];
    __shared__ float s_v[QSA_ATTN_TILE * Q4_HEAD_DIM];

    float max_s = -1e30f;
    float sum_e = 0.0f;
    qsa_attn_scan<MODE>(k_cache, v_cache, ids + static_cast<size_t>(qidx) * Q4_QSA_ID_STRIDE,
                        n_kv / Q4_IDX_BLOCK <= QSA_TOPK_BLOCKS,
                        n_ids * split / n, n_ids * (split + 1) / n, kvh,
                        qreg, oreg, max_s, sum_e, s_k, s_v);

    float *part = d_qsa_part + ((qidx * Q4_N_HEADS + h) * QSA_MAX_SPLITS + split) * QSA_PART_STRIDE;
    if (lane == 0) {
        part[0] = max_s;
        part[1] = sum_e;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) part[2 + i * 32 + lane] = oreg[i];
}

// Merge the partials in split order; grid = T * Q4_N_KV_HEADS, one warp per query head.
template <KvMode MODE>
__global__ void k_qsa_attn_merge(
    const float * __restrict__ gate,
    int pos0,
    int T,
    int layer_id,
    float * __restrict__ attn_pre,
    const int * __restrict__ d_pos0
) {
    const int kvh  = blockIdx.x % Q4_N_KV_HEADS;
    const int qidx = blockIdx.x / Q4_N_KV_HEADS;
    const int lane = threadIdx.x & 31;
    const int h    = kvh * QSA_GQA_GROUP + (threadIdx.x >> 5);
    if (qidx >= T) return;

    const int n = qsa_n_splits(qsa_n_ids((d_pos0 ? *d_pos0 : pos0) + qidx + 1));
    const float *part = d_qsa_part + (qidx * Q4_N_HEADS + h) * QSA_MAX_SPLITS * QSA_PART_STRIDE;

    float max_s = -1e30f;
    for (int s = 0; s < n; ++s) max_s = fmaxf(max_s, part[s * QSA_PART_STRIDE]);

    float sum_e = 0.0f;
    float oreg[8] = {};
    for (int s = 0; s < n; ++s) {
        const float *p = part + s * QSA_PART_STRIDE;
        const float e = expf(p[0] - max_s);
        sum_e += p[1] * e;
        #pragma unroll
        for (int i = 0; i < 8; ++i) oreg[i] += p[2 + i * 32 + lane] * e;
    }

    const size_t off = static_cast<size_t>(qidx) * QSA_Q_STRIDE + h * Q4_HEAD_DIM;
    qsa_attn_finish<MODE>(oreg, sum_e, gate + off, layer_id, attn_pre + off);
}

// Prefill attention for one (query token, KV head): grid = T * Q4_N_KV_HEADS. Each warp scans one of NP parts of the
// cells for NH of the 8 query heads, so a cell is loaded once per NH heads and never staged in shared memory.
// Lane l holds dims 8l..8l+7. Softmax is rescaled once per tile of NC cells. Tiles are small on purpose: a larger
// unrolled body no longer fits the instruction cache and runs several times slower.
template <KvMode MODE, int NH, int NC, int NP>
__global__ __launch_bounds__(QSA_GQA_GROUP / NH * NP * 32)
void k_qsa_attn_prefill(
    const void * __restrict__ k_cache,
    const void * __restrict__ v_cache,
    const float * __restrict__ q,
    const float * __restrict__ gate,
    const int * __restrict__ ids,
    int pos0,
    int layer_id,
    float * __restrict__ attn_pre
) {
    constexpr int NG = QSA_GQA_GROUP / NH, NV = NH * NC; // head groups, scores per tile
    static_assert(NV <= 32 && (NV & (NV - 1)) == 0 && NH % NP == 0, "QSA prefill tile");
    const int kvh  = blockIdx.x % Q4_N_KV_HEADS;
    const int qidx = blockIdx.x / Q4_N_KV_HEADS;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int part = wid % NP, grp = wid / NP;
    const int n_kv = pos0 + qidx + 1;
    const bool identity = n_kv / Q4_IDX_BLOCK <= QSA_TOPK_BLOCKS;
    const int n_ids = qsa_n_ids(n_kv);
    const int *ids_row = ids + static_cast<size_t>(qidx) * Q4_QSA_ID_STRIDE;
    const size_t row_off = static_cast<size_t>(qidx) * QSA_Q_STRIDE + (kvh * QSA_GQA_GROUP + grp * NH) * Q4_HEAD_DIM;

    __shared__ float s_p[NG * NP][NV + NH]; // softmax weights [head][cell], then the rescale of each head's sums
    __shared__ float s_max[NG][NP][NH], s_sum[NG][NP][NH];
    __shared__ float s_o[NG][NH][Q4_HEAD_DIM];

    float qr[NH][8], o[NH][8];
    #pragma unroll
    for (int h = 0; h < NH; ++h) {
        const float4 *p = reinterpret_cast<const float4 *>(q + row_off + h * Q4_HEAD_DIM) + lane * 2;
        const float4 a = p[0], b = p[1];
        qr[h][0] = a.x; qr[h][1] = a.y; qr[h][2] = a.z; qr[h][3] = a.w;
        qr[h][4] = b.x; qr[h][5] = b.y; qr[h][6] = b.z; qr[h][7] = b.w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[h][i] = 0.0f;
    }

    // 8 int8 values of this lane as two words; blocks are only 2-byte aligned.
    const int blk = kvh * QSA_BLK_PER_HEAD + (lane >> 2), sub = lane & 3;
    auto load8 = [&](const QsaBlkQ8 *b, uint32_t (&w)[2], float &d) {
        const uint16_t *u = reinterpret_cast<const uint16_t *>(b->qs) + sub * 4;
        w[0] = u[0] | (static_cast<uint32_t>(u[1]) << 16);
        w[1] = u[2] | (static_cast<uint32_t>(u[3]) << 16);
        d = g_fp16(b->d);
    };
    auto byte_f = [](const uint32_t (&w)[2], int i) {
        return static_cast<float>(static_cast<int8_t>(w[i >> 2] >> (8 * (i & 3))));
    };
    const float scale = rsqrtf(static_cast<float>(Q4_HEAD_DIM));
    const int my_v = lane & (NV - 1), my_h = my_v / NC, my_c = my_v % NC;
    float max_s = -1e30f, sum_e = 0.0f; // of head my_h

    const int j_end = n_ids * (part + 1) / NP;
    for (int j0 = n_ids * part / NP; j0 < j_end; j0 += NC) {
        uint32_t vw[NC][2];
        float vd[NC], sc[NV];
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            uint32_t kw[2] = {0u, 0u};
            float kd = 0.0f;
            vw[c][0] = vw[c][1] = 0u;
            vd[c] = 0.0f;
            if (j0 + c < j_end) {
                const int cell = identity ? j0 + c : ids_row[j0 + c];
                const size_t b = static_cast<size_t>(cell) * QSA_KV_BLKS + blk;
                load8(reinterpret_cast<const QsaBlkQ8 *>(k_cache) + b, kw, kd);
                if constexpr (MODE == KV_K8V4) {
                    const QsaBlkQ4 *vb = reinterpret_cast<const QsaBlkQ4 *>(v_cache) + b;
                    const uint16_t *u = reinterpret_cast<const uint16_t *>(vb->qs) + sub * 2;
                    vw[c][0] = u[0] | (static_cast<uint32_t>(u[1]) << 16);
                    vd[c] = g_fp16(vb->d);
                } else {
                    load8(reinterpret_cast<const QsaBlkQ8 *>(v_cache) + b, vw[c], vd[c]);
                }
            }
            float kf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) kf[i] = byte_f(kw, i);
            #pragma unroll
            for (int h = 0; h < NH; ++h) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot += qr[h][i] * kf[i];
                sc[h * NC + c] = dot * kd;
            }
        }
        // Reduce all scores over the warp at once: each step halves the list, lane i ends with score i % NV.
        #pragma unroll
        for (int n = NV / 2; n > 0; n >>= 1) {
            const bool up = lane & n;
            #pragma unroll
            for (int i = 0; i < n; ++i) {
                const float keep = up ? sc[i + n] : sc[i], send = up ? sc[i] : sc[i + n];
                sc[i] = keep + __shfl_xor_sync(0xffffffffu, send, n);
            }
        }
        #pragma unroll
        for (int m = NV; m < 32; m <<= 1) sc[0] += __shfl_xor_sync(0xffffffffu, sc[0], m);

        const float s = (j0 + my_c < j_end) ? sc[0] * scale : -1e30f;
        float m = fmaxf(s, max_s);
        #pragma unroll
        for (int k = 1; k < NC; k <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
        const float p = expf(s - m), dec = expf(max_s - m);
        float ps = p;
        #pragma unroll
        for (int k = 1; k < NC; k <<= 1) ps += __shfl_xor_sync(0xffffffffu, ps, k);
        sum_e = sum_e * dec + ps;
        max_s = m;
        __syncwarp(); // every lane has finished reading the previous tile's weights
        if (lane < NV) {
            s_p[wid][lane] = p;
            if (my_c == 0) s_p[wid][NV + my_h] = dec;
        }
        __syncwarp();
        #pragma unroll
        for (int h = 0; h < NH; ++h) {
            const float d = s_p[wid][NV + h];
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[h][i] *= d;
        }
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float vf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (MODE == KV_K8V4) vf[i] = static_cast<float>(static_cast<int>((vw[c][0] >> (4 * i)) & 15u) - 8);
                else vf[i] = byte_f(vw[c], i);
            }
            #pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float w = s_p[wid][h * NC + c] * vd[c];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o[h][i] += w * vf[i];
            }
        }
    }

    // Merge the parts in order; each warp then finishes its share of the group's heads.
    if (lane < NV && my_c == 0) { s_max[grp][part][my_h] = max_s; s_sum[grp][part][my_h] = sum_e; }
    __syncthreads();
    auto weight = [&](int p, int h) {
        float m = s_max[grp][0][h];
        #pragma unroll
        for (int k = 1; k < NP; ++k) m = fmaxf(m, s_max[grp][k][h]);
        return expf(s_max[grp][p][h] - m);
    };
    #pragma unroll 1
    for (int p = 0; p < NP; ++p) {
        if (p == part) {
            #pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float e = weight(p, h);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float &dst = s_o[grp][h][lane * 8 + i];
                    dst = (p ? dst : 0.0f) + o[h][i] * e;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll 1
    for (int h = part; h < NH; h += NP) {
        float sum = 0.0f, oreg[8];
        #pragma unroll
        for (int p = 0; p < NP; ++p) sum += s_sum[grp][p][h] * weight(p, h);
        #pragma unroll
        for (int k = 0; k < 8; ++k) oreg[k] = s_o[grp][h][k * 32 + lane];
        qsa_attn_finish<MODE>(oreg, sum, gate + row_off + h * Q4_HEAD_DIM, layer_id, attn_pre + row_off + h * Q4_HEAD_DIM);
    }
}

bool qsa_split_enabled() {
    static const bool on = runtime::env_on(runtime::kEnvSplitKAttn, true);
    return on;
}

// max_n_ids bounds every row's cell count; on the devpos (graph) path pos is unknown on the host.
template <KvMode MODE>
void qsa_launch_attn_explicit(
    const void *k_cache, const void *v_cache, const float *q, const float *gate, const int *ids,
    int pos0, int T, int layer_id, float *attn_pre, const int *d_pos0, int max_n_ids,
    int requested_splits, cudaStream_t s
) {
    const unsigned grid_x = static_cast<unsigned>(T * Q4_N_KV_HEADS);
    constexpr unsigned block_threads = QSA_GQA_GROUP * 32; // 256
    int n = requested_splits > 0
        ? requested_splits
        : ((qsa_split_enabled() && T <= Q4_MAX_VERIFY_T) ? qsa_n_splits(max_n_ids) : 1);
    if (T > Q4_MAX_VERIFY_T || n < 1) n = 1;
    if (n > QSA_MAX_SPLITS) n = QSA_MAX_SPLITS;
    if (T > Q4_MAX_VERIFY_T && !d_pos0 && runtime::env_on(runtime::kEnvPfQsaFast, true)) {
        k_qsa_attn_prefill<MODE, 8, 1, 4><<<grid_x, 128, 0, s>>>(k_cache, v_cache, q, gate, ids, pos0, layer_id, attn_pre);
        return;
    }
    if (n == 1) {
        k_qsa_attn_row_shared<MODE><<<grid_x, block_threads, 0, s>>>(
            k_cache, v_cache, q, gate, ids, pos0, T, layer_id, attn_pre, d_pos0);
        return;
    }
    k_qsa_attn_split_shared<MODE><<<dim3(grid_x, n), block_threads, 0, s>>>(
        k_cache, v_cache, q, ids, pos0, T, d_pos0);
    k_qsa_attn_merge<MODE><<<grid_x, block_threads, 0, s>>>(
        gate, pos0, T, layer_id, attn_pre, d_pos0);
}

// Qwen4 entry: preserves the existing auto split policy through the shared
// parameterized contract in core/ops/attn_decode.cuh.
template <KvMode MODE>
void qsa_launch_attn(
    const void *k_cache, const void *v_cache, const float *q, const float *gate, const int *ids,
    int pos0, int T, int layer_id, float *attn_pre, const int *d_pos0, int max_n_ids, cudaStream_t s
) {
    const ops::AttnKvMode mode =
        (MODE == KV_K8V4) ? ops::AttnKvMode::KV_K8V4 : ops::AttnKvMode::KV_INT8;
    const ops::AttnDecodeSpec spec = ops::qwen4_attn_decode_spec(mode);
    (void)ops::attn_decode_split_launch(
        spec, k_cache, v_cache, q, gate, ids, pos0, T, layer_id, attn_pre, d_pos0, max_n_ids, s);
}

} // namespace

namespace ops {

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
    cudaStream_t stream
) {
    if (spec.head_dim != Q4_HEAD_DIM || spec.n_q_heads != Q4_N_HEADS ||
        spec.n_kv_heads != Q4_N_KV_HEADS) {
        return false;
    }
    if (spec.kv_mode == AttnKvMode::KV_K8V4) {
        qsa_launch_attn_explicit<KV_K8V4>(
            k_cache, v_cache, q, gate, ids, pos0, T, layer_id, attn_pre, d_pos0,
            max_n_ids, spec.n_splits, stream);
        return true;
    }
    if (spec.kv_mode == AttnKvMode::KV_INT8) {
        qsa_launch_attn_explicit<KV_INT8>(
            k_cache, v_cache, q, gate, ids, pos0, T, layer_id, attn_pre, d_pos0,
            max_n_ids, spec.n_splits, stream);
        return true;
    }
    return false;
}

} // namespace ops

// ----------------------------------------------------------------------------
// Host entry points
// ----------------------------------------------------------------------------
void gdn_verify_forward(
    int /*gdn_idx*/,
    const float *d_qkvz,
    const float *d_ba,
    const float *d_conv_w,
    const float *d_a,
    const float *d_dt_bias,
    const float *d_ssm_norm,
    const float *d_conv_state_ro,
    const float *d_ssm_state_ro,
    float *d_tmp_conv,
    float *d_tmp_ssm,
    float *d_qkv_conv_out,
    float *d_out_v,
    int T,
    cudaStream_t s
) {
    if (T <= 0) return;
    // 1. Read-only conv1d + SiLU + q/k L2 norm -> d_qkv_conv_out (optional final state -> d_tmp_conv)
    k_gdn_conv_l2_batch<<<Q4_SSM_CONV_CH / Q4_SSM_HD, Q4_SSM_HD, 0, s>>>(
        d_qkvz, d_conv_w, d_conv_state_ro, d_tmp_conv, d_qkv_conv_out, T, Q4_RMS_EPS);

    // 2. Read-only SSM state update
    k_gdn_state_update_ro<Q4_SSM_HD><<<Q4_SSM_NV, dim3(Q4_SSM_HD, 4), 0, s>>>(
        d_qkv_conv_out, d_qkvz, d_ba, d_a, d_dt_bias, d_ssm_norm,
        d_ssm_state_ro, d_tmp_ssm, d_out_v, T, Q4_RMS_EPS);
}

void gdn_commit_one_layer(
    int /*gdn_idx*/,
    const float *d_qkv_raw,
    int qkv_raw_stride,
    const float *d_qkv_conv,
    const float *d_ba,
    const float *d_a,
    const float *d_dt_bias,
    float *d_conv_state,
    float *d_ssm_state,
    int n_accept,
    cudaStream_t s
) {
    if (n_accept <= 0) return;
    if (!gdn_ensure_smem()) {
        std::fprintf(stderr, "[kernels_gdn_qsa] gdn_commit_one_layer requires 64 KiB SMEM\n");
        return;
    }
    GdnCommitLayerDesc desc{};
    desc.d_qkv_raw      = d_qkv_raw;
    desc.d_qkv_conv     = d_qkv_conv;
    desc.d_ba           = d_ba;
    desc.d_a            = d_a;
    desc.d_dt_bias      = d_dt_bias;
    desc.d_conv_state   = d_conv_state;
    desc.d_ssm_state    = d_ssm_state;
    desc.qkv_raw_stride = (qkv_raw_stride > 0) ? qkv_raw_stride : Q4_SSM_CONV_CH;

    constexpr size_t smem_bytes = Q4_SSM_HD * Q4_SSM_HD * sizeof(float);
    k_gdn_commit_one<Q4_SSM_HD><<<Q4_SSM_NV, Q4_SSM_HD, smem_bytes, s>>>(desc, n_accept);
}

void gdn_prefill_forward(
    int /*gdn_idx*/,
    const float *d_qkvz,
    const float *d_ba,
    const float *d_conv_w,
    const float *d_a,
    const float *d_dt_bias,
    const float *d_ssm_norm,
    float *d_conv_state,
    float *d_ssm_state,
    float *d_qkv_conv_out,
    float *d_out_v,
    int T,
    cudaStream_t s
) {
    if (T <= 0) return;
    k_gdn_conv_l2_batch<<<Q4_SSM_CONV_CH / Q4_SSM_HD, Q4_SSM_HD, 0, s>>>(
        d_qkvz, d_conv_w, d_conv_state, d_conv_state, d_qkv_conv_out, T, Q4_RMS_EPS);
    const bool fast = runtime::env_on(runtime::kEnvPfGdnFast, true);
    const bool chunk = fast && runtime::env_on(runtime::kEnvPfGdnChunk, true);
    const auto update = chunk ? k_gdn_state_update_prefill_chunk<Q4_SSM_HD>
                      : fast  ? k_gdn_state_update_prefill_b4<Q4_SSM_HD> : k_gdn_state_update_prefill<Q4_SSM_HD>;
    update<<<Q4_SSM_NV, chunk ? 256 : 512, 0, s>>>(
        d_qkv_conv_out, d_qkvz, d_ba, d_a, d_dt_bias, d_ssm_norm,
        d_ssm_state, d_out_v, T, Q4_RMS_EPS);
}

void gdn_commit_all(
    const GdnCommitLayerDesc *d_descs,
    int n_layers,
    int n_accept,
    cudaStream_t s
) {
    if (n_layers <= 0 || n_accept <= 0 || !d_descs) return;
    if (!gdn_ensure_smem()) {
        std::fprintf(stderr, "[kernels_gdn_qsa] gdn_commit_all requires 64 KiB SMEM\n");
        return;
    }
    constexpr size_t smem_bytes = Q4_SSM_HD * Q4_SSM_HD * sizeof(float);
    k_gdn_commit_all<Q4_SSM_HD><<<dim3(Q4_SSM_NV, n_layers), Q4_SSM_HD, smem_bytes, s>>>(
        d_descs, n_accept);
}

void attn_prep_rope_kv(
    const float *d_qfull,
    const float *d_kcur,
    const float *d_vcur,
    const float *d_qn,
    const float *d_kn,
    float *d_q,
    float *d_gate,
    void *d_k_cache,
    void *d_v_cache,
    KvMode mode,
    int pos0,
    int T,
    int layer_id,
    cudaStream_t s
) {
    if (T <= 0) return;
    const dim3 grid(Q4_N_HEADS + Q4_N_KV_HEADS, T);
    if (mode == KV_K8V4) {
        k_attn_prep_rope_kv<KV_K8V4><<<grid, Q4_HEAD_DIM, 0, s>>>(
            d_qfull, d_kcur, d_vcur, d_qn, d_kn, d_q, d_gate,
            d_k_cache, d_v_cache, pos0, layer_id, Q4_ROPE_BASE, Q4_RMS_EPS);
    } else {
        k_attn_prep_rope_kv<KV_INT8><<<grid, Q4_HEAD_DIM, 0, s>>>(
            d_qfull, d_kcur, d_vcur, d_qn, d_kn, d_q, d_gate,
            d_k_cache, d_v_cache, pos0, layer_id, Q4_ROPE_BASE, Q4_RMS_EPS);
    }
}

void attn_prep_rope_kv_only(
    const float *d_kcur,
    const float *d_vcur,
    const float *d_kn,
    void *d_k_cache,
    void *d_v_cache,
    KvMode mode,
    int pos0,
    int T,
    int layer_id,
    cudaStream_t s
) {
    if (T <= 0) return;
    const dim3 grid(Q4_N_KV_HEADS, T);
    if (mode == KV_K8V4) {
        k_attn_prep_rope_kv_only<KV_K8V4><<<grid, Q4_HEAD_DIM, 0, s>>>(
            d_kcur, d_vcur, d_kn, d_k_cache, d_v_cache, pos0, layer_id, Q4_ROPE_BASE, Q4_RMS_EPS);
    } else {
        k_attn_prep_rope_kv_only<KV_INT8><<<grid, Q4_HEAD_DIM, 0, s>>>(
            d_kcur, d_vcur, d_kn, d_k_cache, d_v_cache, pos0, layer_id, Q4_ROPE_BASE, Q4_RMS_EPS);
    }
}

void attn_prep_rope_kv_devpos(
    const float *d_qfull,
    const float *d_kcur,
    const float *d_vcur,
    const float *d_qn,
    const float *d_kn,
    float *d_q,
    float *d_gate,
    void *d_k_cache,
    void *d_v_cache,
    KvMode mode,
    const int *d_pos0,
    int T,
    int layer_id,
    cudaStream_t s
) {
    if (T <= 0 || !d_pos0) return;
    const dim3 grid(Q4_N_HEADS + Q4_N_KV_HEADS, T);
    if (mode == KV_K8V4) {
        k_attn_prep_rope_kv<KV_K8V4><<<grid, Q4_HEAD_DIM, 0, s>>>(
            d_qfull, d_kcur, d_vcur, d_qn, d_kn, d_q, d_gate,
            d_k_cache, d_v_cache, 0, layer_id, Q4_ROPE_BASE, Q4_RMS_EPS, d_pos0);
    } else {
        k_attn_prep_rope_kv<KV_INT8><<<grid, Q4_HEAD_DIM, 0, s>>>(
            d_qfull, d_kcur, d_vcur, d_qn, d_kn, d_q, d_gate,
            d_k_cache, d_v_cache, 0, layer_id, Q4_ROPE_BASE, Q4_RMS_EPS, d_pos0);
    }
}

// Verify windows keep dense_gemv: the committed greedy path must not depend on the prefill kernels.
static auto qsa_ix_gemv(int T) {
    return (T > Q4_MAX_VERIFY_T && runtime::env_on(runtime::kEnvPfDenseFast, true)) ? dense_gemv_prefill : dense_gemv;
}

// Scores of pooled blocks [0, n_blocks) for T queries, one row of scores_stride per query.
void qsa_block_scores(
    const float *d_pooled,
    const float *d_ix_q,
    int pos0,
    const int *d_pos0,
    int T,
    int n_blocks,
    int scores_stride,
    float *d_scores,
    cudaStream_t s
) {
    if (T >= 2 && runtime::env_on(runtime::kEnvQsaRows, true)) {
        const int g_max = T > Q4_MAX_VERIFY_T ? 256 : 512; // many tiles already fill the GPU
        const int g = min((n_blocks + 3) / 4, g_max);
        const auto rows = T <= 4 ? k_qsa_block_scores_rows<4> : k_qsa_block_scores_rows<8>;
        rows<<<dim3(T <= 4 ? 1 : (T + 7) / 8, g), 128, 0, s>>>(d_pooled, d_ix_q, pos0, T, scores_stride, d_scores, d_pos0);
        return;
    }
    const int gb = min((n_blocks + 7) / 8, QSA_SCORE_GRID_MAX);
    k_qsa_block_scores<<<dim3(gb, T), 256, 0, s>>>(d_pooled, d_ix_q, pos0, scores_stride, d_scores, d_pos0);
}

void qsa_indexer_and_attn(
    int /*attn_idx*/,
    const float *d_cur,
    const DevTensor &w_iq,
    const DevTensor &w_ik,
    const float *d_iqn,
    const float *d_ikn,
    float *d_ix_pooled,
    float *d_ix_raw_tail,
    float *d_ix_q,
    float *d_ix_scores,
    int *d_ix_ids,
    const void *d_k_cache,
    const void *d_v_cache,
    KvMode mode,
    const float *d_q,
    const float *d_gate,
    float *d_attn_pre,
    int pos0,
    int T,
    int max_seq_len,
    int layer_id,
    cudaStream_t s
) {
    if (T <= 0) return;

    // 1. Project indexer Q and raw K (d_ix_scores serves as transient [T, Q4_IDX_DIM] buffer
    //    before block scoring overwrites it).
    const auto gemv = qsa_ix_gemv(T);
    gemv(w_iq, d_cur, nullptr, d_ix_q, T, s);
    gemv(w_ik, d_cur, nullptr, d_ix_scores, T, s);

    // 2. Indexer Q RMSNorm + partial NeoX RoPE, and key block-4 pooling append.
    k_qsa_ix_q_norm_rope<<<dim3(Q4_IDX_HEADS, T), Q4_IDX_DIM, 0, s>>>(
        d_ix_q, d_iqn, pos0, Q4_ROPE_BASE, Q4_RMS_EPS);
    k_qsa_indexer_append<<<1, Q4_IDX_DIM, 0, s>>>(
        d_ix_scores, T, pos0, d_ikn, d_ix_raw_tail, d_ix_pooled, Q4_RMS_EPS, Q4_ROPE_BASE);

    // 3. Score + radix top-k only when completed block count exceeds 512 (n_kv > 2051).
    const int cg_max = (pos0 + T) / Q4_IDX_BLOCK;
    if (cg_max > QSA_TOPK_BLOCKS) {
        const int max_blocks = (max_seq_len + Q4_IDX_BLOCK - 1) / Q4_IDX_BLOCK;
        qsa_block_scores(d_ix_pooled, d_ix_q, pos0, nullptr, T, cg_max, max_blocks, d_ix_scores, s);
        k_qsa_block_topk<<<T, 256, 0, s>>>(
            d_ix_scores, max_blocks, pos0, d_ix_ids);
    }

    // 4. Shared-KV GQA attention (with inverse Signed-FWHT-256 on V output in KV_K8V4 mode).
    // Largest cell count over the T rows (the last row, unless top-k already applies).
    const int max_n_ids = ((pos0 + T) / Q4_IDX_BLOCK > QSA_TOPK_BLOCKS) ? Q4_QSA_ID_STRIDE : pos0 + T;
    const auto launch = (mode == KV_K8V4) ? qsa_launch_attn<KV_K8V4> : qsa_launch_attn<KV_INT8>;
    launch(d_k_cache, d_v_cache, d_q, d_gate, d_ix_ids, pos0, T, layer_id, d_attn_pre,
           nullptr, max_n_ids, s);
}

void qsa_indexer_append_only(
    const float *d_cur,
    const DevTensor &w_ik,
    const float *d_ikn,
    float *d_ix_pooled,
    float *d_ix_raw_tail,
    float *d_ix_scores,
    int pos0,
    int T,
    cudaStream_t s
) {
    if (T <= 0) return;
    qsa_ix_gemv(T)(w_ik, d_cur, nullptr, d_ix_scores, T, s);
    k_qsa_indexer_append<<<1, Q4_IDX_DIM, 0, s>>>(
        d_ix_scores, T, pos0, d_ikn, d_ix_raw_tail, d_ix_pooled, Q4_RMS_EPS, Q4_ROPE_BASE);
}

void qsa_indexer_and_attn_devpos(
    int /*attn_idx*/,
    const float *d_cur,
    const DevTensor &w_iq,
    const DevTensor &w_ik,
    const float *d_iqn,
    const float *d_ikn,
    float *d_ix_pooled,
    float *d_ix_raw_tail,
    float *d_ix_q,
    float *d_ix_scores,
    int *d_ix_ids,
    const void *d_k_cache,
    const void *d_v_cache,
    KvMode mode,
    const float *d_q,
    const float *d_gate,
    float *d_attn_pre,
    const int *d_pos0,
    int T,
    int max_seq_len,
    int layer_id,
    cudaStream_t s
) {
    if (T <= 0 || !d_pos0) return;

    // 1. Project indexer Q and raw K (d_ix_scores serves as transient [T, Q4_IDX_DIM] buffer
    //    before block scoring overwrites it).
    dense_gemv(w_iq, d_cur, nullptr, d_ix_q, T, s);
    dense_gemv(w_ik, d_cur, nullptr, d_ix_scores, T, s);

    // 2. Indexer Q RMSNorm + partial NeoX RoPE, and key block-4 pooling append.
    k_qsa_ix_q_norm_rope<<<dim3(Q4_IDX_HEADS, T), Q4_IDX_DIM, 0, s>>>(
        d_ix_q, d_iqn, 0, Q4_ROPE_BASE, Q4_RMS_EPS, d_pos0);
    k_qsa_indexer_append<<<1, Q4_IDX_DIM, 0, s>>>(
        d_ix_scores, T, 0, d_ikn, d_ix_raw_tail, d_ix_pooled, Q4_RMS_EPS, Q4_ROPE_BASE, d_pos0);

    // 3. Score + radix top-k with static grid sized by max_seq_len; kernels early-exit on device
    //    whenever completed block count cg <= QSA_TOPK_BLOCKS (n_kv <= 2051).
    const int max_blocks = (max_seq_len + Q4_IDX_BLOCK - 1) / Q4_IDX_BLOCK;
    if (max_blocks > QSA_TOPK_BLOCKS) {
        qsa_block_scores(d_ix_pooled, d_ix_q, 0, d_pos0, T, max_blocks, max_blocks, d_ix_scores, s);
        k_qsa_block_topk<<<T, 256, 0, s>>>(
            d_ix_scores, max_blocks, 0, d_ix_ids, d_pos0);
    }

    // 4. Shared-KV GQA attention (with inverse Signed-FWHT-256 on V output in KV_K8V4 mode).
    const auto launch = (mode == KV_K8V4) ? qsa_launch_attn<KV_K8V4> : qsa_launch_attn<KV_INT8>;
    launch(d_k_cache, d_v_cache, d_q, d_gate, d_ix_ids, 0, T, layer_id, d_attn_pre,
           d_pos0, max_seq_len, s);
}

} // namespace leanlab
