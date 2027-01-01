// DFlash-2 block drafter. Model and selector math follow Strata's drafter (MIT, see ATTRIBUTION.md) and its
// reference port tools/dflash2/dflash2_ref.py; tests/test_dflash2.py checks this file against a numpy version of it.
#include "dflash2_drafter.hpp"
#include "core/ops/mma.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

namespace leanlab {

struct Df2Mat {
    const uint8_t *q = nullptr;
    const __half  *d = nullptr;
    int n_out = 0, n_in = 0;
};

namespace {
constexpr int H = Q4_N_EMBD, L = 5, NH = 16, NKV = 2, HD = 128, I = 6144, WIN = DFlash2Drafter::kWindow, ROWS = DFlash2Drafter::kRows;
constexpr int ND = DFlash2Drafter::kDrafts;
constexpr int GROUP = 16, GROUPS = H / GROUP, DYN = 4 * GROUPS; // two convolutions of two taps
constexpr int RANK = 256, TOPK = 16, VOCAB = Q4_VOCAB, CB_ROW = RANK / 32 * 18;
constexpr int KV = 2 * NKV * HD;      // K and V of one row and layer
constexpr int QKV = NH * HD + KV;     // q, k, v of one block row
constexpr int CTX = 64;               // context rows per pass
constexpr int KCHUNK = 64, NCHUNK = (WIN + ROWS + KCHUNK - 1) / KCHUNK, QG = NH / 4; // attention: keys per block, 4 query heads per block
constexpr int TK_CHUNK = 4096;
constexpr float EPS = 1e-6f;
constexpr double THETA = 1e7;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
    return v;
}
// A warp quantizes one 32-value block (lane = element).
__device__ __forceinline__ void quant32(float v, int8_t *q, float *d) {
    const float amax = warp_max(fabsf(v)), inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int lane = threadIdx.x & 31;
    q[lane] = (int8_t)__float2int_rn(v * inv);
    if (lane == 0) *d = amax / 127.0f;
}
// 128 threads hold one 128-value head each: RMS norm scale of it.
__device__ __forceinline__ float head_rms_scale(float v, float *red) {
    const float s = warp_sum(v * v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    return rsqrtf((red[0] + red[1] + red[2] + red[3]) / HD + EPS);
}
// Rotary embedding of y[HD]; the angle is reduced in double so that large positions keep their precision.
__device__ __forceinline__ float rope(const float *y, int d, int pos, const double *inv) {
    const double turns = (double)pos * inv[d & 63]; // inv is in turns per position
    float s, c;
    sincospif(2.0f * (float)(turns - rint(turns)), &s, &c);
    return d < 64 ? y[d] * c - y[d + 64] * s : y[d] * c + y[d - 64] * s;
}

// x [rows][K] -> codes/scales with the given row strides. 256 threads, one 32-block per warp.
__global__ void k_quant(const float *__restrict__ x, int K, int8_t *__restrict__ xq, int q_stride, float *__restrict__ xd) {
    const int r = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b * 32 >= K) return;
    quant32(x[(size_t)r * K + b * 32 + (threadIdx.x & 31)], xq + (size_t)r * q_stride + b * 32, xd + (size_t)r * (q_stride / 32) + b);
}

__device__ __forceinline__ uint32_t nib_s8(uint32_t w) { // four codes 0..15 -> code - 8 as int8
    return ((w & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u ^ 0x80808080u;
}

// y [cols][n_out] = x * W^T. One block computes 16 outputs of 8 columns; its 4 warps split the 32-blocks.
// W tile (16 rows, one 32-block): 16 ggml Q4_0 code groups of 16 B, then 16 fp16 scales in a second plane.
__global__ void __launch_bounds__(128) k_gemm(Df2Mat W, const int8_t *__restrict__ xq, const float *__restrict__ xd, float *__restrict__ y) {
    __shared__ float part[4][16][8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, s = lane & 3;
    const int nb = W.n_in / 32, t0 = blockIdx.x * nb, c0 = blockIdx.y * 8;
    const int8_t *xg = xq + (size_t)(c0 + g) * W.n_in + 4 * s;
    const float *xs = xd + (size_t)(c0 + 2 * s) * nb;
    float acc[4] = {};
#pragma unroll 4
    for (int b = warp; b < nb; b += 4) {
        const uint32_t *w = reinterpret_cast<const uint32_t *>(W.q + (size_t)(t0 + b) * 256);
        const uint32_t w0 = __ldg(w + lane), w1 = __ldg(w + 32 + lane);
        const __half *wd = W.d + (size_t)(t0 + b) * 16 + g;
        const float d0 = __half2float(__ldg(wd)), d1 = __half2float(__ldg(wd + 8));
        const uint32_t x0 = __ldg(reinterpret_cast<const uint32_t *>(xg + b * 32)), x1 = __ldg(reinterpret_cast<const uint32_t *>(xg + b * 32 + 16));
        const float e0 = __ldg(xs + b), e1 = __ldg(xs + nb + b);
        int c[4];
        ops::mma_m16n8k32_biased(c, nib_s8(w0), nib_s8(w1), nib_s8(w0 >> 4), nib_s8(w1 >> 4), x0, x1);
        acc[0] += ops::mma_f32(c[0]) * (d0 * e0);
        acc[1] += ops::mma_f32(c[1]) * (d0 * e1);
        acc[2] += ops::mma_f32(c[2]) * (d1 * e0);
        acc[3] += ops::mma_f32(c[3]) * (d1 * e1);
    }
    part[warp][g][2 * s] = acc[0];
    part[warp][g][2 * s + 1] = acc[1];
    part[warp][g + 8][2 * s] = acc[2];
    part[warp][g + 8][2 * s + 1] = acc[3];
    __syncthreads();
    const int r = tid >> 3, c = tid & 7;
    y[(size_t)(c0 + c) * W.n_out + blockIdx.x * 16 + r] = part[0][r][c] + part[1][r][c] + part[2][r][c] + part[3][r][c];
}

// Grouped dynamic 2-tap convolution over the block's rows, at row r and channel c.
__device__ __forceinline__ float conv_at(const float *x, const float *dyn, const float *base, int r, int c) {
    float v = (base[c] + dyn[r * DYN + c / GROUP]) * x[r * H + c];
    if (r > 0) v += (base[H + c] + dyn[r * DYN + GROUPS + c / GROUP]) * x[(r - 1) * H + c];
    return v;
}
__global__ void k_conv_quant(const float *__restrict__ x, const float *__restrict__ dyn, const float *__restrict__ base,
                             int8_t *__restrict__ xq, float *__restrict__ xd) {
    const int r = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5);
    quant32(conv_at(x, dyn, base, r, b * 32 + (threadIdx.x & 31)), xq + r * H + b * 32, xd + r * (H / 32) + b);
}
// h += conv(x) (skipped without x), then RMS norm of h * gamma -> xn (optional) and its codes. One block per row.
__global__ void __launch_bounds__(256) k_add_norm_quant(const float *__restrict__ x, const float *__restrict__ dyn, const float *__restrict__ base,
                                                        float *__restrict__ h, const float *__restrict__ gamma, float *__restrict__ xn,
                                                        int8_t *__restrict__ xq, float *__restrict__ xd) {
    __shared__ float red[8];
    const int r = blockIdx.x, tid = threadIdx.x;
    float v[H / 256], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < H / 256; ++j) {
        const int c = j * 256 + tid;
        v[j] = h[(size_t)r * H + c];
        if (x) h[(size_t)r * H + c] = v[j] += conv_at(x, dyn, base, r, c);
        ss += v[j] * v[j];
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / H + EPS);
#pragma unroll
    for (int j = 0; j < H / 256; ++j) {
        const int c = j * 256 + tid;
        const float y = v[j] * scale * gamma[c];
        if (xn) xn[(size_t)r * H + c] = y;
        quant32(y, xq + (size_t)r * H + (c & ~31), xd + (size_t)r * (H / 32) + c / 32);
    }
}
__global__ void k_swiglu_quant(const float *__restrict__ gu, int8_t *__restrict__ xq, float *__restrict__ xd) {
    const int r = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5), i = b * 32 + (threadIdx.x & 31);
    const float g = gu[r * 2 * I + i];
    quant32(g / (1.0f + __expf(-g)) * gu[r * 2 * I + I + i], xq + r * I + b * 32, xd + r * (I / 32) + b);
}

// Block q and k heads in place: RMS norm and rope at pos + row. Grid (rows, NH + NKV), 128 threads.
__global__ void k_norm_rope_qk(float *__restrict__ qkv, const float *__restrict__ gq, const float *__restrict__ gk, const int32_t *__restrict__ pos,
                               const double *__restrict__ inv) {
    __shared__ float red[4], y[HD];
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    float *p = qkv + r * QKV + hh * HD;
    const float x = p[d];
    y[d] = x * head_rms_scale(x, red) * (hh < NH ? gq : gk)[d];
    __syncthreads();
    p[d] = rope(y, d, *pos + r, inv);
}
// Context K (norm, rope) and V of row r, kv head h, layer l into the ring. kv [rows][L][k | v]. Ring [L][NKV][WIN][HD] bf16.
__global__ void k_ring(const float *__restrict__ kv, const float *const *__restrict__ gk, int pos0, const double *__restrict__ inv,
                       __nv_bfloat16 *__restrict__ kr, __nv_bfloat16 *__restrict__ vr) {
    __shared__ float red[4], y[HD];
    const int r = blockIdx.x, h = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
    const float *p = kv + (size_t)r * (L * KV) + l * KV + h * HD;
    const float x = p[d];
    y[d] = x * head_rms_scale(x, red) * gk[l][d];
    __syncthreads();
    const size_t at = ((size_t)(l * NKV + h) * WIN + (pos0 + r) % WIN) * HD + d;
    kr[at] = __float2bfloat16(rope(y, d, pos0 + r, inv));
    vr[at] = __float2bfloat16(p[NKV * HD + d]);
}

// Attention of 32 queries (8 rows x 4 heads) over KCHUNK keys: [lo, pos) from the ring, then the block's own 8.
// part [chunk][QG][32] = {max score, sum of exp(score - max), weighted values}. Block keys are causal (config.json is_causal).
__global__ void __launch_bounds__(128) k_attn(const float *__restrict__ qkv, const __nv_bfloat162 *__restrict__ kr, const __nv_bfloat162 *__restrict__ vr,
                                              const int32_t *__restrict__ meta, float *__restrict__ part) {
    __shared__ float4 Q[32][HD / 4], T[32][HD / 4];
    __shared__ float S[32][33]; // odd stride: fewer bank conflicts
    __shared__ float corr_s[32];
    const int tid = threadIdx.x, qg = blockIdx.x, chunk = blockIdx.y, kvh = qg / (QG / NKV);
    const int pos = meta[0], lo = meta[1], nctx = pos - lo, nkeys = nctx + ROWS;
    if (chunk * KCHUNK >= nkeys) return;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, qi = i >> 5;
        Q[qi][i & 31] = reinterpret_cast<const float4 *>(qkv + (qi >> 2) * QKV + (qg * 4 + (qi & 3)) * HD)[i & 31];
    }
    auto load = [&](const __nv_bfloat162 *ring, int k0, int blk_off) { // 32 keys or values from key k0 into T
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, k = k0 + (i >> 5), d4 = i & 31;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k < nctx) {
                const __nv_bfloat162 *p = ring + ((size_t)kvh * WIN + (lo + k) % WIN) * (HD / 2) + d4 * 2;
                const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
                v = make_float4(a.x, a.y, b.x, b.y);
            } else if (k < nkeys) {
                v = reinterpret_cast<const float4 *>(qkv + (k - nctx) * QKV + NH * HD + blk_off + kvh * HD)[d4];
            }
            T[i >> 5][d4] = v;
        }
    };
    const int q4 = (tid >> 4) * 4, t2 = (tid & 15) * 2; // 4 queries x 2 keys, later 4 queries x 8 channels
    const int qi = tid >> 2, sub = (tid & 3) * 8;       // softmax: a query's 32 keys on 4 threads
    float m = -INFINITY, l = 0.0f, o[4][8] = {};
    for (int k0 = chunk * KCHUNK; k0 < min((chunk + 1) * KCHUNK, nkeys); k0 += 32) {
        load(kr, k0, 0);
        __syncthreads();
        float a[4][2] = {};
#pragma unroll 4
        for (int d = 0; d < HD / 4; ++d) {
            const float4 x0 = T[t2][d], x1 = T[t2 + 1][d];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 y = Q[q4 + q][d];
                a[q][0] += y.x * x0.x + y.y * x0.y + y.z * x0.z + y.w * x0.w;
                a[q][1] += y.x * x1.x + y.y * x1.y + y.z * x1.z + y.w * x1.w;
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = k0 + t2 + j, row = (q4 + q) >> 2;
                const bool ok = k < nctx ? lo + k > pos + row - WIN : k - nctx <= row;
                S[q4 + q][t2 + j] = ok && k < nkeys ? a[q][j] * 0.08838834764831845f : -INFINITY; // 1 / sqrt(128)
            }
        }
        __syncthreads();
        float mx = m, sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, S[qi][sub + j]);
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float p = mx == -INFINITY ? 0.0f : __expf(S[qi][sub + j] - mx);
            S[qi][sub + j] = p;
            sum += p;
        }
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        const float corr = m == -INFINITY ? 0.0f : __expf(m - mx);
        m = mx;
        l = l * corr + sum;
        if (sub == 0) corr_s[qi] = corr;
        load(vr, k0, NKV * HD);
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float cr = corr_s[q4 + q];
#pragma unroll
            for (int e = 0; e < 8; ++e) o[q][e] *= cr;
        }
#pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            const float4 v0 = T[k][t2], v1 = T[k][t2 + 1];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float p = S[q4 + q][k];
                o[q][0] += p * v0.x; o[q][1] += p * v0.y; o[q][2] += p * v0.z; o[q][3] += p * v0.w;
                o[q][4] += p * v1.x; o[q][5] += p * v1.y; o[q][6] += p * v1.z; o[q][7] += p * v1.w;
            }
        }
        __syncthreads();
    }
    float *out = part + (size_t)(chunk * QG + qg) * 32 * (HD + 2);
    if (sub == 0) { out[qi * (HD + 2)] = m; out[qi * (HD + 2) + 1] = l; }
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int e = 0; e < 8; ++e) out[(q4 + q) * (HD + 2) + 2 + t2 * 4 + e] = o[q][e];
}
// Combine the chunks of one query and quantize for o_proj. Grid QG * 32, 128 threads.
__global__ void k_attn_merge(const float *__restrict__ part, const int32_t *__restrict__ meta, int8_t *__restrict__ xq, float *__restrict__ xd) {
    const int a = blockIdx.x, qi = a & 31, d = threadIdx.x;
    const int n = (meta[0] - meta[1] + ROWS + KCHUNK - 1) / KCHUNK;
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    for (int c = 0; c < n; ++c) m = fmaxf(m, part[(size_t)(c * QG * 32 + a) * (HD + 2)]);
    for (int c = 0; c < n; ++c) {
        const float *p = part + (size_t)(c * QG * 32 + a) * (HD + 2);
        const float w = p[0] == -INFINITY ? 0.0f : __expf(p[0] - m);
        l += p[1] * w;
        o += p[2 + d] * w;
    }
    const int r = qi >> 2, b = ((a >> 5) * 4 + (qi & 3)) * (HD / 32) + (d >> 5);
    quant32(o / l, xq + r * (NH * HD) + b * 32, xd + r * (NH * HD / 32) + b);
}

// Top 16 of each row's TK_CHUNK-wide pieces, best first, ties to the lower position. v [rows][n]; `idx` (optional) renames positions.
__global__ void __launch_bounds__(256) k_topk(const float *__restrict__ v, const int *__restrict__ idx, int n, float *__restrict__ out_v,
                                              int *__restrict__ out_i) {
    __shared__ float val[TK_CHUNK], wv[8];
    __shared__ int wi[8], win;
    const int row = blockIdx.y, c0 = blockIdx.x * TK_CHUNK, cnt = min(TK_CHUNK, n - c0), tid = threadIdx.x, lane = tid & 31;
    const float *src = v + (size_t)row * n + c0;
    for (int i = tid; i < cnt; i += 256) val[i] = src[i];
    __syncthreads();
    float bv = 0.0f;
    int bi = 0;
    for (int k = 0; k < TOPK; ++k) {
        if (k == 0 || (win & 255) == tid) { // only the last winner's thread has to look again
            bv = -INFINITY;
            bi = TK_CHUNK;
            for (int i = tid; i < cnt; i += 256) if (val[i] > bv) { bv = val[i]; bi = i; }
        }
        float mv = bv;
        int mi = bi;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(~0u, mv, o);
            const int oi = __shfl_xor_sync(~0u, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { wv[tid >> 5] = mv; wi[tid >> 5] = mi; }
        __syncthreads();
        if (tid == 0) {
            int w = 0;
            for (int j = 1; j < 8; ++j) if (wv[j] > wv[w] || (wv[j] == wv[w] && wi[j] < wi[w])) w = j;
            const size_t at = (size_t)(row * gridDim.x + blockIdx.x) * TOPK + k;
            win = wi[w];
            out_v[at] = wv[w];
            out_i[at] = win < cnt ? (idx ? idx[(size_t)row * n + win] : c0 + win) : 0; // fewer than 16 values: -inf, never picked
            if (win < cnt) val[win] = -INFINITY;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float cb_at(const uint8_t *row, int i) { // value i of a 256-wide ggml Q4_0 row
    const uint8_t *b = row + (i >> 5) * 18;
    const int j = i & 31, c = b[2 + (j & 15)];
    return (float)((j < 16 ? c & 15 : c >> 4) - 8) * __half2float(*reinterpret_cast<const __half *>(b));
}
// Selector: left to right, each row picks argmax over its 16 candidates of logit + <succ[candidate], pred[previous] * hp>.
__global__ void __launch_bounds__(256) k_select(const float *__restrict__ hp, const float *__restrict__ top_v, const int *__restrict__ top_i,
                                                const int32_t *__restrict__ vocab, const uint8_t *__restrict__ pred, const uint8_t *__restrict__ succ,
                                                const int32_t *__restrict__ anchor, int32_t *__restrict__ out_tok, float *__restrict__ out_prob) {
    __shared__ float vp[RANK], sc[TOPK];
    __shared__ int prev;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid == 0) prev = *anchor;
    __syncthreads();
    auto token = [&](int i, int j) { const int t = top_i[i * TOPK + j]; return vocab ? vocab[t] : t; };
    for (int i = 0; i < ND; ++i) {
        vp[tid] = cb_at(pred + (size_t)prev * CB_ROW, tid) * hp[i * RANK + tid];
        __syncthreads();
#pragma unroll
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const uint8_t *row = succ + (size_t)token(i, j) * CB_ROW;
            float a = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) a += cb_at(row, lane * 8 + e) * vp[lane * 8 + e];
            a = warp_sum(a);
            if (lane == 0) sc[j] = top_v[i * TOPK + j] + a;
        }
        __syncthreads();
        if (tid == 0) {
            int b = 0;
            for (int j = 1; j < TOPK; ++j) if (sc[j] > sc[b]) b = j;
            float z = 0.0f;
            for (int j = 0; j < TOPK; ++j) z += __expf(sc[j] - sc[b]);
            out_tok[i] = prev = token(i, b);
            out_prob[i] = 1.0f / z;
        }
        __syncthreads();
    }
}

void gemm(const Df2Mat &W, const int8_t *xq, const float *xd, float *y, int cols, cudaStream_t s) {
    k_gemm<<<dim3(W.n_out / 16, (cols + 7) / 8), 128, 0, s>>>(W, xq, xd, y);
}
void add_norm_quant(const float *x, const float *dyn, const float *base, float *h, const float *gamma, float *xn, int8_t *xq, float *xd,
                    int rows, cudaStream_t s) {
    k_add_norm_quant<<<rows, 256, 0, s>>>(x, dyn, base, h, gamma, xn, xq, xd);
}

bool fail(const char *fmt, const std::string &a = "", const std::string &b = "") {
    fprintf(stderr, "[dflash2] ");
    fprintf(stderr, fmt, a.c_str(), b.c_str());
    fprintf(stderr, "\n");
    return false;
}
struct Tensor { std::string dtype; int64_t rows, cols; uint64_t off, bytes; };
struct File {
    FILE *f;
    ~File() { if (f) fclose(f); }
};
} // namespace

struct DFlash2Drafter::Layer {
    Df2Mat attn_dyn, qkv, o, mlp_dyn, gu, down;
    const float *attn_base, *mlp_base, *in_norm, *post_norm, *q_norm, *k_norm;
};

template <typename T> bool DFlash2Drafter::dev(T *&p, size_t n) {
    void *v = nullptr;
    if (cudaMalloc(&v, n * sizeof(T)) != cudaSuccess) return fail("out of VRAM");
    allocs_.push_back(v);
    vram_ += n * sizeof(T);
    p = static_cast<T *>(v);
    return true;
}

DFlash2Drafter::DFlash2Drafter() = default;

DFlash2Drafter::~DFlash2Drafter() {
    graph_.reset(); // its nodes point into the buffers below
    for (void *p : allocs_) cudaFree(p);
    for (void *p : host_allocs_) cudaFreeHost(p);
}

bool DFlash2Drafter::load_pack(const char *path) {
    File file{fopen(path, "rb")};
    if (!file.f) return fail("cannot open %s", path);
    const off_t end = fseeko(file.f, 0, SEEK_END) == 0 ? ftello(file.f) : -1;
    if (end < 0 || fseeko(file.f, 0, SEEK_SET) != 0) return fail("cannot read %s", path);
    const uint64_t file_size = (uint64_t)end;
    uint32_t hdr[3] = {};
    if (fread(hdr, 4, 3, file.f) != 3 || memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) return fail("%s is not a DF2P v1 pack", path);
    if (hdr[2] > file_size - 12) return fail("the index is cut short");
    std::string index(hdr[2], ' ');
    if (fread(index.data(), 1, index.size(), file.f) != index.size()) return fail("the index is cut short");
    const uint64_t data = 12 + (uint64_t)hdr[2], data_size = file_size - data;

    std::map<std::string, std::string> cfg;
    std::map<std::string, Tensor> tensors;
    bool ended = false;
    for (size_t i = 0, j; !ended && (j = index.find('\n', i)) != std::string::npos; i = j + 1) {
        const std::string line = index.substr(i, j - i);
        char a[256], b[256];
        long long r, c, off, bytes;
        int used = -1; // set only if the whole line matched
        auto whole = [&] { return used == (int)line.size(); };
        if (sscanf(line.c_str(), "cfg %255s %255s%n", a, b, &used) == 2 && whole()) {
            if (!cfg.emplace(a, b).second) return fail("duplicate cfg %s", a);
        } else if (sscanf(line.c_str(), "t %255s %255s %lld %lld %lld %lld%n", a, b, &r, &c, &off, &bytes, &used) == 6 && whole()) {
            if (r < 1 || c < 1 || r > INT32_MAX || c > INT32_MAX) return fail("tensor %s has a bad shape", a);
            if (off < 0 || bytes < 1 || (uint64_t)off > data_size || (uint64_t)bytes > data_size - (uint64_t)off)
                return fail("tensor %s lies outside the file", a);
            if (!tensors.emplace(a, Tensor{b, r, c, (uint64_t)off, (uint64_t)bytes}).second) return fail("duplicate tensor %s", a);
        } else if (line == "end") {
            ended = true;
        } else {
            return fail("unknown index line '%s'", line);
        }
    }
    if (!ended) return fail("the index has no end line");
    const std::map<std::string, double> want = {
        {"hidden", H}, {"layers", L}, {"heads", NH}, {"kv_heads", NKV}, {"head_dim", HD}, {"inter", I}, {"window", WIN}, {"rope_theta", THETA},
        {"eps", 1e-6}, {"block", ROWS}, {"conv_group", GROUP}, {"conv_kernel", 2}, {"mask_token", kMaskToken}, {"rank", RANK}, {"top_k", TOPK},
        {"vocab", VOCAB}};
    for (const auto &[k, v] : want) {
        const auto it = cfg.find(k);
        char *num_end = nullptr;
        if (it == cfg.end() || strtod(it->second.c_str(), &num_end) != v || *num_end) return fail("cfg %s = %s is not supported", k, it == cfg.end() ? "(missing)" : it->second);
    }
    if (cfg["taps"] != "19,23,27,31,35") return fail("cfg taps = %s is not supported", cfg["taps"]);
    // The released pack has no causal line; its config.json says is_causal.
    if (cfg.count("causal") && cfg["causal"] != "1") return fail("only causal block attention is supported");
    for (const auto &[k, v] : cfg)
        if (!want.count(k) && k != "taps" && k != "causal" && k != "source") return fail("unknown cfg %s", k);

    bool ok = true;
    size_t n_read = 0;
    auto read = [&](const std::string &name, const char *dtype, int64_t rows, int64_t cols) {
        std::vector<uint8_t> buf;
        const uint64_t bytes = (uint64_t)rows * cols / 32 * (dtype[0] == 'q' ? 18 : 128);
        const auto it = tensors.find(name);
        if (!ok) return buf;
        if (it == tensors.end()) ok = fail("tensor %s is missing", name);
        else if (const Tensor &t = it->second; t.dtype != dtype || t.rows * t.cols != rows * cols || (dtype[0] == 'q' && t.rows != rows) || t.bytes != bytes)
            ok = fail("tensor %s has an unexpected type or shape", name);
        else {
            buf.resize(bytes);
            ok = fseeko(file.f, (off_t)(data + t.off), SEEK_SET) == 0 && fread(buf.data(), 1, bytes, file.f) == bytes;
            if (!ok) fail("cannot read tensor %s", name);
            n_read++;
        }
        return buf;
    };
    auto upload = [&](const std::vector<uint8_t> &buf) -> uint8_t * {
        uint8_t *p = nullptr;
        if (ok) ok = dev(p, buf.size()) && cudaMemcpy(p, buf.data(), buf.size(), cudaMemcpyHostToDevice) == cudaSuccess;
        return p;
    };
    auto vec = [&](const std::string &name, int n) { return reinterpret_cast<const float *>(upload(read(name, "f32", n, 1))); };
    using Part = std::pair<std::string, int>; // matrices with the same input, stacked by rows
    std::map<std::string, std::vector<uint8_t>> kept; // K/V projections are used twice: per layer and stacked for the context
    auto mat = [&](const std::vector<Part> &parts, int n_in) {
        Df2Mat m;
        m.n_in = n_in;
        for (const Part &p : parts) m.n_out += p.second;
        const int nb = n_in / 32;
        std::vector<uint8_t> tiled((size_t)m.n_out * nb * 18);
        uint8_t *q = tiled.data(), *d = q + (size_t)m.n_out * nb * 16;
        int r0 = 0;
        for (const Part &p : parts) {
            auto &raw = kept[p.first];
            if (raw.empty()) raw = read(p.first, "q4_0", p.second, n_in);
            if (!ok) return m;
            for (int r = 0; r < p.second; ++r)
                for (int b = 0; b < nb; ++b) {
                    const uint8_t *src = raw.data() + ((size_t)r * nb + b) * 18;
                    const size_t at = ((size_t)((r0 + r) / 16) * nb + b) * 16 + (r0 + r) % 16;
                    memcpy(d + at * 2, src, 2);
                    memcpy(q + at * 16, src + 2, 16);
                }
            r0 += p.second;
            if (p.first.find("k_proj") == std::string::npos && p.first.find("v_proj") == std::string::npos) raw = {};
        }
        m.q = upload(tiled);
        m.d = reinterpret_cast<const __half *>(m.q + (size_t)m.n_out * nb * 16);
        return m;
    };

    mats_.push_back(mat({{"fc.weight", H}}, kTapWidth));
    d_hidden_norm_ = vec("hidden_norm.weight", H);
    d_norm_ = vec("norm.weight", H);
    std::vector<Part> kv_all;
    for (int l = 0; l < L && ok; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.";
        Layer y;
        y.attn_dyn = mat({{p + "attention_conv.kernel_projection.weight", DYN}}, H);
        y.qkv = mat({{a + "q_proj.weight", NH * HD}, {a + "k_proj.weight", NKV * HD}, {a + "v_proj.weight", NKV * HD}}, H);
        y.o = mat({{a + "o_proj.weight", H}}, NH * HD);
        y.mlp_dyn = mat({{p + "mlp_conv.kernel_projection.weight", DYN}}, H);
        y.gu = mat({{p + "mlp.gate_proj.weight", I}, {p + "mlp.up_proj.weight", I}}, H);
        y.down = mat({{p + "mlp.down_proj.weight", H}}, I);
        y.attn_base = vec(p + "attention_conv.base_kernel", 4 * H);
        y.mlp_base = vec(p + "mlp_conv.base_kernel", 4 * H);
        y.in_norm = vec(p + "input_layernorm.weight", H);
        y.post_norm = vec(p + "post_attention_layernorm.weight", H);
        y.q_norm = vec(a + "q_norm.weight", HD);
        y.k_norm = vec(a + "k_norm.weight", HD);
        kv_all.push_back({a + "k_proj.weight", NKV * HD});
        kv_all.push_back({a + "v_proj.weight", NKV * HD});
        layers_.push_back(y);
    }
    if (!ok) return false;
    mats_.push_back(mat(kv_all, H));
    mats_.push_back(mat({{"candidate_selector.hidden_projection.weight", RANK}}, H));
    d_pred_ = upload(read("candidate_selector.predecessor_codebook", "q4_0", VOCAB, RANK));
    d_succ_ = upload(read("candidate_selector.successor_codebook", "q4_0", VOCAB, RANK));
    if (ok && n_read != tensors.size()) return fail("the pack has %s tensors this drafter does not know", std::to_string(tensors.size() - n_read));
    return ok;
}

bool DFlash2Drafter::init(const char *pack, const DevTensor &head, const uint8_t *head_host, const char *vocab_file, int head_rows,
                          const float *mask_emb, float *d_logits, bool use_graph, cudaStream_t s) {
    if (head.in_dim != H || head.out_dim != VOCAB) return fail("the target head has another shape");
    if (!head.dev || !mask_emb || !d_logits) return fail("the target head, mask embedding or logits buffer is missing");
    if (!load_pack(pack)) return false;
    use_graph_ = use_graph;
    d_logits_ = d_logits;
    head_ = head;
    auto put = [](void *dst, const void *src, size_t n) {
        return cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice) == cudaSuccess || fail("upload failed");
    };
    if (vocab_file && vocab_file[0]) {
        if (!head_host) return fail("the target head has no host copy to take the draft vocabulary from");
        File f{fopen(vocab_file, "rb")};
        if (!f.f) return fail("cannot open %s", vocab_file);
        std::vector<int32_t> ids(VOCAB + 1);
        ids.resize(fread(ids.data(), 4, ids.size(), f.f));
        if (ids.size() < TOPK || ids.size() > VOCAB || fgetc(f.f) != EOF) return fail("%s is not a list of int32 token ids", vocab_file);
        const size_t rb = q4_ggml_row_bytes(head.qtype, H);
        std::vector<uint8_t> rows(ids.size() * rb);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= VOCAB) return fail("%s has a token outside the vocabulary", vocab_file);
            memcpy(rows.data() + i * rb, head_host + (size_t)ids[i] * rb, rb);
        }
        uint8_t *d_rows = nullptr;
        if (!dev(d_rows, rows.size()) || !dev(d_vocab_, ids.size())) return false;
        if (!put(d_rows, rows.data(), rows.size()) || !put(d_vocab_, ids.data(), ids.size() * 4)) return false;
        head_.dev = d_rows;
        head_.out_dim = (int)ids.size();
    } else if (head_rows > 0 && head_rows < VOCAB) {
        head_.out_dim = std::max(head_rows, TOPK);
    }

    const size_t cand = (size_t)ND * ((head_.out_dim + TK_CHUNK - 1) / TK_CHUNK) * TOPK;
    const float **d_gk = nullptr;
    if (!dev(d_inv_, 64) || !dev(d_kring_, (size_t)L * NKV * WIN * HD) || !dev(d_vring_, (size_t)L * NKV * WIN * HD) ||
        !dev(d_cfc_, CTX * H) || !dev(d_cxq_, CTX * H) || !dev(d_cxd_, CTX * H / 32) || !dev(d_ckv_, CTX * L * KV) ||
        !dev(d_meta_, 1) || !dev(d_mask_, H * ND) || !dev(d_h_, ROWS * H) || !dev(d_xn_, ROWS * H) || !dev(d_fn_, ROWS * H) ||
        !dev(d_xq_, ROWS * I) || !dev(d_xd_, ROWS * I / 32) || !dev(d_dyn_, ROWS * DYN) || !dev(d_qkv_, ROWS * QKV) ||
        !dev(d_part_, (size_t)NCHUNK * QG * 32 * (HD + 2)) || !dev(d_o_, ROWS * H) || !dev(d_gu_, ROWS * 2 * I) || !dev(d_hsel_, ROWS * RANK) ||
        !dev(d_cand_v_, cand) || !dev(d_cand_i_, cand) || !dev(d_top_v_, ND * TOPK) || !dev(d_top_i_, ND * TOPK) ||
        !dev(d_hq8_, ND * H / 32) || !dev(d_out_, 1) || !dev(d_gk, L)) return false;
    auto host = [&](auto *&p, size_t bytes) {
        void *v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return fail("out of pinned memory");
        host_allocs_.push_back(v);
        p = static_cast<std::remove_reference_t<decltype(p)>>(v);
        return true;
    };
    if (!host(h_meta_, sizeof(Meta)) || !host(h_out_, sizeof(Out)) || !host(h_emb_, H * sizeof(float))) return false;
    double inv[64];
    for (int i = 0; i < 64; ++i) inv[i] = std::pow(THETA, -2.0 * i / HD) / (2.0 * M_PI);
    const float *gk[L];
    for (int l = 0; l < L; ++l) gk[l] = layers_[l].k_norm;
    if (!put(d_inv_, inv, sizeof(inv)) || !put(d_gk, gk, sizeof(gk))) return false;
    d_knorms_ = d_gk;
    for (int r = 0; r < ND; ++r) if (!put(d_mask_ + r * H, mask_emb, H * sizeof(float))) return false;

    // Eager run first (lazy kernel setup), then capture.
    int32_t tok[ND];
    float prob[ND];
    for (int pass = 0; pass < 2; ++pass) if (!draft(mask_emb, 0, 0, tok, prob, s)) return fail("the first draft failed");
    if (use_graph && !graph_) fprintf(stderr, "[dflash2] graph capture failed, drafting without a graph\n");
    fprintf(stderr, "[dflash2] %s: %.1f MiB VRAM, draft head %d rows%s\n", pack, (double)vram_ / (1 << 20), head_.out_dim,
            d_vocab_ ? " (own copy)" : " of the target head");
    return true;
}

void DFlash2Drafter::tap(const float *d_cur, int tap, int T, Taps out, cudaStream_t s) {
    k_quant<<<dim3(H / 256, T), 256, 0, s>>>(d_cur, H, out.q + tap * H, kTapWidth, out.d + tap * (H / 32));
}

void DFlash2Drafter::context(Taps taps, int n, int pos0, cudaStream_t s) {
    if (n <= 0) return;
    if (pos0 > hi_) base_ = pos0;                          // a gap: older rows are not contiguous
    else if (pos0 < hi_) base_ = std::min(pos0, std::max(base_, hi_ - WIN)); // rewound: rows older than the window are gone
    hi_ = pos0 + n;
    for (int t = std::max(0, n - WIN); t < n; t += CTX) {
        const int m = std::min(CTX, n - t);
        const Taps x = taps.row(t);
        gemm(mats_[0], x.q, x.d, d_cfc_, m, s);
        add_norm_quant(nullptr, nullptr, nullptr, d_cfc_, d_hidden_norm_, nullptr, d_cxq_, d_cxd_, m, s);
        gemm(mats_[1], d_cxq_, d_cxd_, d_ckv_, m, s);
        k_ring<<<dim3(m, NKV, L), 128, 0, s>>>(d_ckv_, d_knorms_, pos0 + t, d_inv_, reinterpret_cast<__nv_bfloat16 *>(d_kring_),
                                              reinterpret_cast<__nv_bfloat16 *>(d_vring_));
    }
}

void DFlash2Drafter::record_block(cudaStream_t s) {
    cudaMemcpyAsync(d_meta_, h_meta_, sizeof(Meta), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_h_, h_emb_, H * sizeof(float), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_h_ + H, d_mask_, (size_t)ND * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    const int32_t *meta = &d_meta_->pos;
    add_norm_quant(nullptr, nullptr, nullptr, d_h_, layers_[0].in_norm, d_xn_, d_xq_, d_xd_, ROWS, s);
    for (int l = 0; l < L; ++l) {
        const Layer &y = layers_[l];
        const size_t ring = (size_t)l * NKV * WIN * HD;
        gemm(y.attn_dyn, d_xq_, d_xd_, d_dyn_, ROWS, s);
        k_conv_quant<<<dim3(H / 256, ROWS), 256, 0, s>>>(d_xn_, d_dyn_, y.attn_base, d_xq_, d_xd_);
        gemm(y.qkv, d_xq_, d_xd_, d_qkv_, ROWS, s);
        k_norm_rope_qk<<<dim3(ROWS, NH + NKV), 128, 0, s>>>(d_qkv_, y.q_norm, y.k_norm, meta, d_inv_);
        k_attn<<<dim3(QG, NCHUNK), 128, 0, s>>>(d_qkv_, reinterpret_cast<const __nv_bfloat162 *>(d_kring_ + ring),
                                                reinterpret_cast<const __nv_bfloat162 *>(d_vring_ + ring), meta, d_part_);
        k_attn_merge<<<QG * 32, 128, 0, s>>>(d_part_, meta, d_xq_, d_xd_);
        gemm(y.o, d_xq_, d_xd_, d_o_, ROWS, s);
        add_norm_quant(d_o_, d_dyn_ + DYN / 2, y.attn_base + 2 * H, d_h_, y.post_norm, d_xn_, d_xq_, d_xd_, ROWS, s);
        gemm(y.mlp_dyn, d_xq_, d_xd_, d_dyn_, ROWS, s);
        k_conv_quant<<<dim3(H / 256, ROWS), 256, 0, s>>>(d_xn_, d_dyn_, y.mlp_base, d_xq_, d_xd_);
        gemm(y.gu, d_xq_, d_xd_, d_gu_, ROWS, s);
        k_swiglu_quant<<<dim3(I / 256, ROWS), 256, 0, s>>>(d_gu_, d_xq_, d_xd_);
        gemm(y.down, d_xq_, d_xd_, d_o_, ROWS, s);
        const bool last = l + 1 == L;
        add_norm_quant(d_o_, d_dyn_ + DYN / 2, y.mlp_base + 2 * H, d_h_, last ? d_norm_ : layers_[l + 1].in_norm, last ? d_fn_ : d_xn_,
                       d_xq_, d_xd_, ROWS, s);
    }
    gemm(mats_[2], d_xq_, d_xd_, d_hsel_, ROWS, s);
    dense_quant_q8_1(d_fn_ + H, d_hq8_, H, ND, s);
    dense_gemv(head_, d_fn_ + H, d_hq8_, d_logits_, ND, s);
    const int chunks = (head_.out_dim + TK_CHUNK - 1) / TK_CHUNK;
    k_topk<<<dim3(chunks, ND), 256, 0, s>>>(d_logits_, nullptr, head_.out_dim, d_cand_v_, d_cand_i_);
    k_topk<<<dim3(1, ND), 256, 0, s>>>(d_cand_v_, d_cand_i_, chunks * TOPK, d_top_v_, d_top_i_);
    k_select<<<1, 256, 0, s>>>(d_hsel_ + RANK, d_top_v_, d_top_i_, d_vocab_, d_pred_, d_succ_, &d_meta_->anchor, d_out_->tok, d_out_->prob);
    cudaMemcpyAsync(h_out_, d_out_, sizeof(Out), cudaMemcpyDeviceToHost, s);
}

bool DFlash2Drafter::draft(const float *anchor_emb, int32_t anchor, int pos, int32_t *tok, float *prob, cudaStream_t s) {
    // The anchor's row reads the 2047 positions before it; without contiguous context it still drafts, from the anchor alone.
    *h_meta_ = {pos, pos == hi_ ? std::max(base_, pos - (WIN - 1)) : pos, anchor, 0};
    memcpy(h_emb_, anchor_emb, H * sizeof(float));
    runtime::GraphHandle::launch_or_capture(graph_, warm_, fail_, s, use_graph_, [&] { record_block(s); });
    if (cudaStreamSynchronize(s) != cudaSuccess) return false;
    memcpy(tok, h_out_->tok, sizeof(h_out_->tok));
    memcpy(prob, h_out_->prob, sizeof(h_out_->prob));
    return true;
}

} // namespace leanlab
