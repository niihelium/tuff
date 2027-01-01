#include "dory2_kernels.cuh"
#include "core/ops/elementwise.cuh"
#include "core/ops/gdn_delta.cuh"
#include "core/quant/block_layouts.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace leanlab {
namespace {

constexpr int H = D2_HIDDEN;
constexpr int KV_DIM = D2_KV_DIM;

// Shared GDN/GDP geometry contract (math stays model-specific; see header).
using Dory2GdnConfig = ops::GdnDeltaConfig<
    D2_GDP_HK, D2_GDP_DK, D2_GDP_HV, D2_GDP_DV, D2_CONV_K>;
static_assert(Dory2GdnConfig::kKeyDim == D2_CONV_KEY / D2_GDP_M, "GDP key dim");
static_assert(Dory2GdnConfig::kKeyDim == D2_CONV_Q, "GDP query dim");
static_assert(Dory2GdnConfig::kValDim == D2_CONV_V / D2_GDP_M, "GDP value dim");
static_assert(Dory2GdnConfig::kStateElems ==
              D2_GDP_HV * D2_GDP_DK * D2_GDP_DV, "GDP state size");

__global__ void k_embed(const uint8_t *table, uint32_t qtype, const int32_t *ids, float *out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const size_t row = static_cast<size_t>(ids[blockIdx.y]);
    float v;
    if (qtype == QT_Q8_0) { // block: f16 d, int8 q[32]
        const uint8_t *bp = table + (row * (H / 32) + j / 32) * 34;
        v = __half2float(*reinterpret_cast<const __half *>(bp)) * reinterpret_cast<const int8_t *>(bp + 2)[j % 32];
    } else { // QT_Q6_K block: ql[128], qh[64], int8 scales[16], f16 d
        const uint8_t *bp = table + (row * (H / 256) + j / 256) * 210;
        const int half = (j % 256) / 128, l = j % 128, g = l / 32, ll = l % 32;
        const int lo = (bp[half * 64 + (g & 1) * 32 + ll] >> ((g >> 1) * 4)) & 0xF;
        const int hi = (bp[128 + half * 32 + ll] >> (2 * g)) & 3;
        const int sc = reinterpret_cast<const int8_t *>(bp + 192)[half * 8 + l / 16];
        v = __half2float(*reinterpret_cast<const __half *>(bp + 208)) * sc * ((lo | (hi << 4)) - 32);
    }
    out[static_cast<size_t>(blockIdx.y) * H + j] = v;
}

// Int8 copy of value v at [t, i] of an n-wide output; the warp holds the 32 values of i's block.
// Same numbers as dense_quant_q8_1 / dory2_gemv_quant.
__device__ __forceinline__ void d_quant_out(const D2QuantOut &out, float v, int t, int i, int n) {
    if (!out.q8 && !out.q) return;
    float amax = fabsf(v);
    #pragma unroll
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float d = amax * (1.0f / 127.0f);
    const float id = (out.q8 ? d : amax) > 0.0f ? 127.0f / amax : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    const size_t b = (static_cast<size_t>(t) * n + i) >> 5;
    if (out.q8) {
        out.q8[b].qs[i & 31] = static_cast<int8_t>(q);
        if ((i & 31) == 0) out.q8[b].d = d;
        return;
    }
    out.q[static_cast<size_t>(t) * n + i] = static_cast<int8_t>(q);
    int sum = q;
    #pragma unroll
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    if ((i & 31) == 0) out.a[b] = make_float2(d, d * static_cast<float>(sum));
}

// 1024 threads for a group of 3072, 384 for one of 384: with one block per token, latency is the cost.
// The sum is taken as 256 chains of i, i + 256, ..., then over warps.
template <int GROUP> constexpr int kNormThreads = GROUP == H ? 1024 : GROUP;
template <int GROUP>
__global__ void k_group_norm(const float *x, const float *gate, const float *w, float *y, int n, D2Affine f, D2QuantOut out) {
    constexpr int TH = kNormThreads<GROUP>, N = GROUP / TH;
    __shared__ float s_v[GROUP], s_sum[8], s_inv;
    const int tid = threadIdx.x, t = blockIdx.y, col = blockIdx.x * GROUP + tid;
    const size_t base = static_cast<size_t>(t) * n;
    float v[N], wv[N], fa[N], fb[N], fc[N], fz[N]; // all loads are issued before the first wait
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = col + TH * j;
        v[j] = gate ? x[base + i] * ops::silu(gate[base + i]) : x[base + i];
        wv[j] = w[i];
        fa[j] = f.a ? f.a[i] : 1.0f;
        fb[j] = f.b ? f.b[i] : 0.0f;
        fc[j] = f.z && f.c ? f.c[i] : 1.0f;
        fz[j] = f.z ? f.z[base + i] : 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) s_v[tid + TH * j] = v[j];
    __syncthreads();
    if (tid < 256) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < GROUP; i += 256)
            if (i + tid < GROUP) sum += s_v[i + tid] * s_v[i + tid];
        sum = ops::warp_sum(sum);
        if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += s_sum[i];
        s_inv = rsqrtf(total / GROUP + D2_RMS_EPS);
    }
    __syncthreads();
    const float inv = s_inv;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = col + TH * j;
        float r = v[j] * inv * wv[j];
        if (f.a) r = fa[j] * r;
        if (f.b) r += fb[j];
        if (f.z) r += f.c ? fc[j] * fz[j] : fz[j]; // as in k_affine: the product is rounded, not fused
        y[base + i] = r;
        d_quant_out(out, r, t, i, n);
    }
}

__global__ void k_affine(float *y, const float *x, D2Affine f, int n, D2QuantOut out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t o = static_cast<size_t>(blockIdx.y) * n + i;
    float v = f.a ? f.a[i] * x[o] : x[o];
    if (f.b) v += f.b[i];
    if (f.z) v += f.c ? f.c[i] * f.z[o] : f.z[o];
    y[o] = v;
    d_quant_out(out, v, blockIdx.y, i, n);
}

__global__ void k_relu_sq(float *x, int n, D2QuantOut out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t o = static_cast<size_t>(blockIdx.y) * n + i;
    float v = fmaxf(x[o], 0.0f);
    v *= v;
    x[o] = v;
    d_quant_out(out, v, blockIdx.y, i, n);
}

__global__ void k_state_update(float *state, const float *xr, const float *p, const float *bias, const float *g) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    const size_t o = static_cast<size_t>(blockIdx.y) * H + i;
    const float s = state[o];
    state[o] = s + g[i] * ops::sigmoid(p[o] + bias[i]) * (xr[o] - s);
}

constexpr int kConvTok = 16;
// Block = 256 channels of one of the three inputs x kConvTok tokens. hist holds the 3 tokens before the chunk; only the
// blocks of the first tokens read it, so they also replace it.
__global__ void k_conv(const float *v, const float *k, const float *q, const float *w, float *hist, float *out, int T) {
    int c = blockIdx.x * 256;
    const float *x = v;
    int n = D2_CONV_V, off = 0;
    if (c >= D2_CONV_V + D2_CONV_KEY) { x = q; n = D2_CONV_Q; off = D2_CONV_V + D2_CONV_KEY; }
    else if (c >= D2_CONV_V) { x = k; n = D2_CONV_KEY; off = D2_CONV_V; }
    c += threadIdx.x - off;
    const int t0 = blockIdx.y * kConvTok;
    const float4 wc = reinterpret_cast<const float4 *>(w)[off + c];
    float *hp = hist + static_cast<size_t>(off) * 3 + c;
    auto at = [&](int t) { return t < 0 ? hp[static_cast<size_t>(t + 3) * n] : x[static_cast<size_t>(t) * n + c]; };
    float h0 = at(t0 - 3), h1 = at(t0 - 2), h2 = at(t0 - 1);
    if (t0 == 0) {
        const float n0 = at(T - 3), n1 = at(T - 2), n2 = at(T - 1);
        hp[0] = n0; hp[n] = n1; hp[2 * static_cast<size_t>(n)] = n2;
    }
    for (int t = t0; t < min(t0 + kConvTok, T); ++t) {
        const float xv = x[static_cast<size_t>(t) * n + c];
        out[static_cast<size_t>(t) * D2_CONV_DIM + off + c] = ops::silu(wc.w * xv + wc.z * h2 + wc.y * h1 + wc.x * h0);
        h0 = h1; h1 = h2; h2 = xv;
    }
}

// Segments of 64 channels: 24 keys per token, then 8 queries scaled by dk^-0.5 = 0.125.
__global__ void k_l2norm(float *x) {
    const float scale = blockIdx.x < D2_CONV_KEY / 64 ? 1.0f : 0.125f;
    float *p = x + static_cast<size_t>(blockIdx.y) * D2_CONV_DIM + D2_CONV_V + blockIdx.x * 64 + threadIdx.x;
    const float a = p[0], b = p[32];
    const float m = rsqrtf(ops::warp_sum(a * a + b * b) + D2_L2_EPS) * scale;
    p[0] = a * m;
    p[32] = b * m;
}

// One warp per value head, lane = value column: the 64 rows of that column stay in registers for all T tokens.
// Inputs are staged kGdpTok tokens at a time, so the serial recurrence only waits for shared memory.
constexpr int kGdpTok = 8;
__global__ void __launch_bounds__(32) k_gdp(const float *__restrict__ conv, const float *__restrict__ a,
                                            const float *__restrict__ b, const float *__restrict__ A_log,
                                            const float *__restrict__ dt_bias, float *__restrict__ state,
                                            float *__restrict__ out, int T) {
    const int h = blockIdx.x, lane = threadIdx.x;
    const int kh = h / (D2_GDP_HV / D2_GDP_HK);
    __shared__ float4 s_kq[kGdpTok][D2_GDP_M + 1][D2_GDP_DK / 4]; // the keys, then the query
    __shared__ float s_v[kGdpTok][D2_GDP_M][D2_GDP_DV];
    __shared__ float s_g[kGdpTok][D2_GDP_M + 1]; // step gates, then the decay
    static_assert(kGdpTok * (D2_GDP_M + 1) == 32, "one gate per lane");
    float *sp = state + static_cast<size_t>(h) * D2_GDP_DK * D2_GDP_DV + lane;
    float s[D2_GDP_DK];
    #pragma unroll
    for (int i = 0; i < D2_GDP_DK; ++i) s[i] = sp[i * D2_GDP_DV];
    const float rate = expf(A_log[h]), bias = dt_bias[h];

    for (int t0 = 0; t0 < T; t0 += kGdpTok) {
        const int nt = min(kGdpTok, T - t0);
        #pragma unroll
        for (int t = 0; t < kGdpTok; ++t) {
            if (t >= nt) break;
            const float *ct = conv + static_cast<size_t>(t0 + t) * D2_CONV_DIM;
            #pragma unroll
            for (int j = 0; j < 2; ++j) { // 4 vectors of 16 float4
                const int m = 2 * j + (lane >> 4);
                s_kq[t][m][lane & 15] = reinterpret_cast<const float4 *>(ct + D2_CONV_V + (m * D2_GDP_HK + kh) * D2_GDP_DK)[lane & 15];
            }
            #pragma unroll
            for (int m = 0; m < D2_GDP_M; ++m) s_v[t][m][lane] = ct[(m * D2_GDP_HV + h) * D2_GDP_DV + lane];
        }
        {
            const int t = lane >> 2, m = lane & 3;
            if (t < nt) {
                if (m < D2_GDP_M) {
                    s_g[t][m] = ops::sigmoid(b[(static_cast<size_t>(t0 + t) * D2_GDP_M + m) * D2_GDP_HV + h]);
                } else {
                    const float ax = a[static_cast<size_t>(t0 + t) * D2_GDP_HV + h] + bias;
                    s_g[t][m] = expf(-rate * (ax > 20.0f ? ax : log1pf(expf(ax))));
                }
            }
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            const float decay = s_g[t][D2_GDP_M];
            #pragma unroll
            for (int i = 0; i < D2_GDP_DK; ++i) s[i] *= decay;
            #pragma unroll 1
            for (int m = 0; m < D2_GDP_M; ++m) {
                float4 k[D2_GDP_DK / 4];
                float pred = 0.0f;
                #pragma unroll
                for (int i = 0; i < D2_GDP_DK / 4; ++i) k[i] = s_kq[t][m][i];
                #pragma unroll
                for (int i = 0; i < D2_GDP_DK / 4; ++i) {
                    pred += k[i].x * s[4 * i]; pred += k[i].y * s[4 * i + 1];
                    pred += k[i].z * s[4 * i + 2]; pred += k[i].w * s[4 * i + 3];
                }
                const float err = (s_v[t][m][lane] - pred) * s_g[t][m];
                #pragma unroll
                for (int i = 0; i < D2_GDP_DK / 4; ++i) {
                    s[4 * i] += k[i].x * err; s[4 * i + 1] += k[i].y * err;
                    s[4 * i + 2] += k[i].z * err; s[4 * i + 3] += k[i].w * err;
                }
            }
            float y = 0.0f;
            #pragma unroll
            for (int i = 0; i < D2_GDP_DK / 4; ++i) {
                const float4 q = s_kq[t][D2_GDP_M][i];
                y += q.x * s[4 * i]; y += q.y * s[4 * i + 1]; y += q.z * s[4 * i + 2]; y += q.w * s[4 * i + 3];
            }
            out[static_cast<size_t>(t0 + t) * H + h * D2_GDP_DV + lane] = y;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < D2_GDP_DK; ++i) sp[i * D2_GDP_DV] = s[i];
}

__global__ void k_kv_append(const float *k, const float *v, uint16_t *kc, uint16_t *vc, const int *d_past) {
    const int past = *d_past;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t src = static_cast<size_t>(blockIdx.y) * KV_DIM + i;
    const size_t dst = static_cast<size_t>(past + blockIdx.y) * KV_DIM + i;
    reinterpret_cast<__half *>(kc)[dst] = __float2half(k[src]);
    reinterpret_cast<__half *>(vc)[dst] = __float2half(v[src]);
}

// Normalized 128-point WHT of a warp-held vector, d = lane + 32 * j.
__device__ __forceinline__ void d_wht128(float (&a)[4]) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float b = __shfl_xor_sync(0xffffffffu, a[j], mask);
            a[j] = (lane & mask) ? b - a[j] : a[j] + b;
        }
    }
    const float t0 = a[0] + a[1], t1 = a[0] - a[1], t2 = a[2] + a[3], t3 = a[2] - a[3];
    const float n = rsqrtf(128.0f);
    a[0] = (t0 + t2) * n; a[1] = (t1 + t3) * n; a[2] = (t0 - t2) * n; a[3] = (t1 - t3) * n;
}

__global__ void k_wht(float *x, bool inverse) {
    float *p = x + static_cast<size_t>(blockIdx.x) * D2_HEAD_DIM + threadIdx.x;
    float a[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = p[32 * j] * (inverse ? 1.0f : d2_wht_sign(32 * j + threadIdx.x));
    d_wht128(a);
    #pragma unroll
    for (int j = 0; j < 4; ++j) p[32 * j] = a[j] * (inverse ? d2_wht_sign(32 * j + threadIdx.x) : 1.0f);
}

// One warp per group of 32 values: try the clip factors, keep the code vector closest in angle to y
// (that minimizes the error of both the norm-conserving and the least-squares scale).
template <int BITS, bool NC>
__global__ void k_kv_encode(const float *x, uint8_t *cache, const int *d_past) {
    const int past = *d_past;
    constexpr float kHalf = d2_mid_rise(BITS) ? 0.5f * ((1 << BITS) - 1) : static_cast<float>(1 << (BITS - 1));
    constexpr float kMaxLevel = d2_mid_rise(BITS) ? kHalf : kHalf - 1.0f;
    const int g = blockIdx.x, lane = threadIdx.x; // g: 32 groups per token (head * 4 + group)
    const float y = x[static_cast<size_t>(blockIdx.y) * KV_DIM + g * 32 + lane];
    float amax = fabsf(y);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    int code = 0;
    float best = -INFINITY, best_yc = 0.0f, best_cc = 1.0f;
    for (int i = 0; i < D2_N_CLIP; ++i) {
        const float inv = amax > 0.0f ? kMaxLevel / (amax * d2_clip(i)) : 0.0f;
        const float u = y * inv;
        int c = d2_mid_rise(BITS) ? __float2int_rd(u) + (1 << (BITS - 1)) : __float2int_rn(u) + (1 << (BITS - 1));
        c = c < 0 ? 0 : (c > (1 << BITS) - 1 ? (1 << BITS) - 1 : c);
        const float level = c - kHalf;
        const float yc = ops::warp_sum(y * level), cc = ops::warp_sum(level * level);
        const float score = cc > 0.0f ? yc * fabsf(yc) / cc : 0.0f;
        if (score > best) { best = score; best_yc = yc; best_cc = cc; code = c; }
    }
    const float yy = ops::warp_sum(y * y);
    const float d = best_cc > 0.0f ? (NC ? sqrtf(yy / best_cc) : best_yc / best_cc) : 0.0f;
    constexpr int kHead = 8 + 16 * BITS;
    uint8_t *row = cache + static_cast<size_t>(past + blockIdx.y) * (D2_N_KV_HEADS * kHead) + (g >> 2) * kHead;
    if (lane == 0) reinterpret_cast<__half *>(row)[g & 3] = __float2half(d);
    uint32_t *plane = reinterpret_cast<uint32_t *>(row + 8) + (g & 3) * BITS;
    #pragma unroll
    for (int p = 0; p < BITS; ++p) {
        const uint32_t w = __ballot_sync(0xffffffffu, (code >> p) & 1);
        if (lane == 0) plane[p] = w;
    }
}

// Value `lane` of group `g` of KV head `kvh`; row = one token of the cache.
template <int BITS>
__device__ __forceinline__ float d_kv_value(const uint8_t *row, int kvh, int g, int lane) {
    if constexpr (BITS == 16) {
        return __half2float(reinterpret_cast<const __half *>(row)[kvh * D2_HEAD_DIM + g * 32 + lane]);
    } else {
        constexpr float kHalf = d2_mid_rise(BITS) ? 0.5f * ((1 << BITS) - 1) : static_cast<float>(1 << (BITS - 1));
        const uint8_t *hr = row + kvh * (8 + 16 * BITS);
        const uint32_t *plane = reinterpret_cast<const uint32_t *>(hr + 8) + g * BITS;
        uint32_t c = 0;
        #pragma unroll
        for (int p = 0; p < BITS; ++p) c |= ((plane[p] >> lane) & 1u) << p;
        return __half2float(reinterpret_cast<const __half *>(hr)[g]) * (static_cast<float>(c) - kHalf);
    }
}
template <int BITS> constexpr size_t kRowBytes = BITS == 16 ? KV_DIM * 2 : D2_N_KV_HEADS * (8 + 16 * BITS);

template <int BITS>
__global__ void k_kv_decode(const uint8_t *cache, float *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= KV_DIM) return;
    out[static_cast<size_t>(blockIdx.y) * KV_DIM + i] = d_kv_value<BITS>(
        cache + static_cast<size_t>(blockIdx.y) * kRowBytes<BITS>, i / D2_HEAD_DIM, (i / 32) % 4, i % 32);
}

__device__ __forceinline__ float4 d_half4(uint2 v) {
    auto f = [](uint32_t h) { return quant::fp16_to_float(static_cast<uint16_t>(h)); };
    return make_float4(f(v.x & 0xffffu), f(v.x >> 16), f(v.y & 0xffffu), f(v.y >> 16));
}

constexpr int kKeyTile = 32;   // keys decoded into shared memory at a time
constexpr int kTokPerBlock = 8;
constexpr int kAttnWarps = 3 * kTokPerBlock; // one warp per query: 3 query heads of one KV head x 8 tokens
constexpr int kAttnThreads = 32 * kAttnWarps;

// Block = (KV head, 8 query tokens, key partition). Each key tile is decoded once and shared by the 24
// query warps. Online softmax with a running maximum, one FP32 update per tile (error grows with
// n_keys / 32, not n_keys). No buffer grows with the context length.
template <int BK, int BV>
__global__ void __launch_bounds__(kAttnThreads) k_attention(
    const float *__restrict__ q, const uint8_t *__restrict__ kc, const uint8_t *__restrict__ vc,
    float *__restrict__ part, const int *__restrict__ d_past, int T) {
    const int past = *d_past, n_part = gridDim.z;
    const int part_len = ((past + T + n_part - 1) / n_part + kKeyTile - 1) / kKeyTile * kKeyTile;
    extern __shared__ float4 smem[];
    float4 *s_k = smem, *s_v = smem + kKeyTile * 32;
    const int kvh = blockIdx.x, t0 = blockIdx.y * kTokPerBlock, pz = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = t0 + warp / 3;
    const int head = kvh * (D2_N_HEADS / D2_N_KV_HEADS) + warp % 3;
    const bool active = t < T;
    const int first = pz * part_len;
    const int block_end = min(first + part_len, past + min(t0 + kTokPerBlock, T));
    const int n_valid = active ? past + t + 1 : 0;
    const float scale = rsqrtf(static_cast<float>(D2_HEAD_DIM));
    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) qv = reinterpret_cast<const float4 *>(q + static_cast<size_t>(t) * H + head * D2_HEAD_DIM)[lane];

    float m = -INFINITY, sum = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k0 = first; k0 < block_end; k0 += kKeyTile) {
        if constexpr (BK == 16 && BV == 16) { // one warp per key, 4 values per lane
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int key = warp + j * kAttnWarps, i = k0 + key;
                if (key >= kKeyTile) break;
                uint2 k = make_uint2(0u, 0u), v = k;
                if (i < block_end) {
                    const size_t at = static_cast<size_t>(i) * kRowBytes<16> + kvh * D2_HEAD_DIM * 2 + lane * 8;
                    k = *reinterpret_cast<const uint2 *>(kc + at);
                    v = *reinterpret_cast<const uint2 *>(vc + at);
                }
                s_k[key * 32 + lane] = d_half4(k);
                s_v[key * 32 + lane] = d_half4(v);
            }
        } else
        // item = (key, group of 32) -> one warp per item
        for (int item = warp; item < kKeyTile * 4; item += kAttnWarps) {
            const int key = item >> 2, g = item & 3, i = k0 + key;
            float k = 0.0f, v = 0.0f;
            if (i < block_end) {
                k = d_kv_value<BK>(kc + static_cast<size_t>(i) * kRowBytes<BK>, kvh, g, lane);
                v = d_kv_value<BV>(vc + static_cast<size_t>(i) * kRowBytes<BV>, kvh, g, lane);
            }
            reinterpret_cast<float *>(s_k)[key * D2_HEAD_DIM + g * 32 + lane] = k;
            reinterpret_cast<float *>(s_v)[key * D2_HEAD_DIM + g * 32 + lane] = v;
        }
        __syncthreads();
        if (k0 < n_valid) {
            float s[kKeyTile];
            #pragma unroll
            for (int i = 0; i < kKeyTile; ++i) {
                const float4 kv = s_k[i * 32 + lane];
                s[i] = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
            ops::warp_sum_halving<16, kKeyTile>(s, lane); // afterwards lane i holds the dot product with key i
            const float score = k0 + lane < n_valid ? s[0] * scale : -INFINITY;
            float tm = score;
            #pragma unroll
            for (int n = 16; n > 0; n >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, n));
            const float new_m = fmaxf(m, tm); // finite: key k0 is valid
            const float f = expf(m - new_m), p = expf(score - new_m);
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < kKeyTile; ++i) {
                const float pi = __shfl_sync(0xffffffffu, p, i);
                const float4 vv = s_v[i * 32 + lane];
                b0 += pi * vv.x; b1 += pi * vv.y; b2 += pi * vv.z; b3 += pi * vv.w;
            }
            sum = sum * f + ops::warp_sum(p);
            a0 = a0 * f + b0; a1 = a1 * f + b1; a2 = a2 * f + b2; a3 = a3 * f + b3;
            m = new_m;
        }
        __syncthreads();
    }
    if (!active) return;
    float *out = part + (static_cast<size_t>(pz * T + t) * D2_N_HEADS + head) * D2_ATTN_PART_STRIDE;
    reinterpret_cast<float4 *>(out)[0 + lane] = make_float4(a0, a1, a2, a3);
    if (lane == 0) { out[D2_HEAD_DIM] = m; out[D2_HEAD_DIM + 1] = sum; }
}

// Block = (head, token): combine the key partitions, normalize, undo the rotation once.
__global__ void k_attn_merge(const float *part, float *out, int T, int n_part, bool rotated) {
    const int head = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const size_t stride = static_cast<size_t>(T) * D2_N_HEADS * D2_ATTN_PART_STRIDE;
    const float *p = part + (static_cast<size_t>(t) * D2_N_HEADS + head) * D2_ATTN_PART_STRIDE;
    float M = -INFINITY;
    for (int z = 0; z < n_part; ++z) M = fmaxf(M, p[z * stride + D2_HEAD_DIM]);
    float total = 0.0f, a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int z = 0; z < n_part; ++z) {
        const float *pz = p + z * stride;
        const float f = expf(pz[D2_HEAD_DIM] - M);
        total += f * pz[D2_HEAD_DIM + 1];
        const float4 v = reinterpret_cast<const float4 *>(pz)[lane]; // dims 4*lane .. 4*lane+3
        a[0] += f * v.x; a[1] += f * v.y; a[2] += f * v.z; a[3] += f * v.w;
    }
    // partial sums are stored contiguously (d = 4 * lane + j); the WHT wants d = lane + 32 * j
    __shared__ float s_acc[D2_HEAD_DIM];
    #pragma unroll
    for (int j = 0; j < 4; ++j) s_acc[4 * lane + j] = a[j] / total;
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = s_acc[lane + 32 * j];
    if (rotated) {
        d_wht128(a);
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j] *= d2_wht_sign(lane + 32 * j);
    }
    float *o = out + static_cast<size_t>(t) * H + head * D2_HEAD_DIM + lane;
    #pragma unroll
    for (int j = 0; j < 4; ++j) o[32 * j] = a[j];
}

template <int BK, int BV>
void launch_attention(const float *q, const void *kc, const void *vc, float *part, float *out, const int *d_past,
                      int n_part, int T, bool rotated, cudaStream_t s) {
    const int blocks_q = (T + kTokPerBlock - 1) / kTokPerBlock;
    k_attention<BK, BV><<<dim3(D2_N_KV_HEADS, blocks_q, n_part), kAttnThreads, 2 * kKeyTile * D2_HEAD_DIM * 4, s>>>(
        q, static_cast<const uint8_t *>(kc), static_cast<const uint8_t *>(vc), part, d_past, T);
    k_attn_merge<<<dim3(D2_N_HEADS, T), 32, 0, s>>>(part, out, T, n_part, rotated);
}

template <int BK, int BV>
void launch_write(const float *k, const float *v, void *kc, void *vc, const int *past, int T, cudaStream_t s) {
    k_kv_encode<BK, true><<<dim3(KV_DIM / 32, T), 32, 0, s>>>(k, static_cast<uint8_t *>(kc), past);
    k_kv_encode<BV, false><<<dim3(KV_DIM / 32, T), 32, 0, s>>>(v, static_cast<uint8_t *>(vc), past);
}
} // namespace

void d2_embed(const void *d_table, uint32_t qtype, const int32_t *d_ids, float *d_out, int T, cudaStream_t s) {
    k_embed<<<dim3(H / 256, T), 256, 0, s>>>(static_cast<const uint8_t *>(d_table), qtype, d_ids, d_out);
}
void d2_group_norm(const float *x, const float *gate, const float *w, float *y, int n, int group, int T,
                   cudaStream_t s, const D2Affine &f, const D2QuantOut &out) {
    if (group != H && group != D2_NORM_GROUP_DIM) {
        fprintf(stderr, "[dory2] unsupported group_norm group=%d\n", group);
        std::abort();
    }
    const dim3 grid(n / group, T);
    if (group == H) k_group_norm<H><<<grid, kNormThreads<H>, 0, s>>>(x, gate, w, y, n, f, out);
    else k_group_norm<D2_NORM_GROUP_DIM><<<grid, kNormThreads<D2_NORM_GROUP_DIM>, 0, s>>>(x, gate, w, y, n, f, out);
}
void d2_affine(float *y, const float *x, const D2Affine &f, int n, int T, cudaStream_t s, const D2QuantOut &out) {
    if ((out.q8 || out.q || out.a) && (n & 31)) {
        fprintf(stderr, "[dory2] d2_affine fused quant requires n %% 32 == 0 (got %d)\n", n);
        std::abort();
    }
    k_affine<<<dim3((n + 255) / 256, T), 256, 0, s>>>(y, x, f, n, out);
}
void d2_relu_sq(float *x, int n, int T, cudaStream_t s, const D2QuantOut &out) {
    if ((out.q8 || out.q || out.a) && (n & 31)) {
        fprintf(stderr, "[dory2] d2_relu_sq fused quant requires n %% 32 == 0 (got %d)\n", n);
        std::abort();
    }
    k_relu_sq<<<dim3((n + 255) / 256, T), 256, 0, s>>>(x, n, out);
}
void d2_state_update(float *state, const float *xr, const float *p, const float *bias, const float *g,
                     int T, cudaStream_t s) {
    k_state_update<<<dim3(H / 256, T), 256, 0, s>>>(state, xr, p, bias, g);
}
void d2_gdp_mixer(const float *v, const float *k, const float *q, const float *conv_w, float *hist, float *conv,
                  const float *a, const float *b, const float *A_log, const float *dt_bias, float *state, float *out,
                  int T, cudaStream_t s) {
    static_assert(D2_CONV_V % 256 == 0 && D2_CONV_KEY % 256 == 0 && D2_CONV_Q % 256 == 0, "k_conv blocks");
    k_conv<<<dim3(D2_CONV_DIM / 256, (T + kConvTok - 1) / kConvTok), 256, 0, s>>>(v, k, q, conv_w, hist, conv, T);
    static_assert(D2_GDP_DK == 64, "k_l2norm is written for 64");
    k_l2norm<<<dim3((D2_CONV_KEY + D2_CONV_Q) / D2_GDP_DK, T), 32, 0, s>>>(conv);
    k_gdp<<<D2_GDP_HV, 32, 0, s>>>(conv, a, b, A_log, dt_bias, state, out, T);
}
void d2_wht(float *x, int n, bool inverse, cudaStream_t s) {
    k_wht<<<n, 32, 0, s>>>(x, inverse);
}
void d2_kv_write(KvQuant kvq, const float *k, const float *v, void *kc, void *vc, const int *past, int T, cudaStream_t s) {
    switch (kvq) {
        case KvQuant::F16:
            k_kv_append<<<dim3(KV_DIM / 256, T), 256, 0, s>>>(k, v, static_cast<uint16_t *>(kc),
                                                            static_cast<uint16_t *>(vc), past);
            break;
        case KvQuant::INT8: launch_write<8, 8>(k, v, kc, vc, past, T, s); break;
        case KvQuant::K8V4: launch_write<8, 4>(k, v, kc, vc, past, T, s); break;
        case KvQuant::K5V3: launch_write<5, 3>(k, v, kc, vc, past, T, s); break;
        case KvQuant::K4V2: launch_write<4, 2>(k, v, kc, vc, past, T, s); break;
    }
}
void d2_kv_decode(KvQuant kvq, bool value, const void *cache, int n, float *out, cudaStream_t s) {
    const uint8_t *c = static_cast<const uint8_t *>(cache);
    const dim3 grid(KV_DIM / 256, n);
    switch (d2_kv_bits(kvq, value)) {
        case 2: k_kv_decode<2><<<grid, 256, 0, s>>>(c, out); break;
        case 3: k_kv_decode<3><<<grid, 256, 0, s>>>(c, out); break;
        case 4: k_kv_decode<4><<<grid, 256, 0, s>>>(c, out); break;
        case 5: k_kv_decode<5><<<grid, 256, 0, s>>>(c, out); break;
        case 8: k_kv_decode<8><<<grid, 256, 0, s>>>(c, out); break;
        default: k_kv_decode<16><<<grid, 256, 0, s>>>(c, out); break;
    }
}
int d2_attn_parts(int n_keys, int T) {
    const int blocks_q = (T + kTokPerBlock - 1) / kTokPerBlock;
    const int n = std::min(std::min(40, D2_ATTN_PART_ROWS / T), 320 / (D2_N_KV_HEADS * blocks_q));
    return std::max(1, std::min(n, n_keys / 256));
}
void d2_attention(KvQuant kvq, const float *q, const void *kc, const void *vc, float *part, float *out, const int *past,
                  int n_part, int T, cudaStream_t s) {
    switch (kvq) {
        case KvQuant::F16: launch_attention<16, 16>(q, kc, vc, part, out, past, n_part, T, false, s); break;
        case KvQuant::INT8: launch_attention<8, 8>(q, kc, vc, part, out, past, n_part, T, true, s); break;
        case KvQuant::K8V4: launch_attention<8, 4>(q, kc, vc, part, out, past, n_part, T, true, s); break;
        case KvQuant::K5V3: launch_attention<5, 3>(q, kc, vc, part, out, past, n_part, T, true, s); break;
        case KvQuant::K4V2: launch_attention<4, 2>(q, kc, vc, part, out, past, n_part, T, true, s); break;
    }
}

} // namespace leanlab
