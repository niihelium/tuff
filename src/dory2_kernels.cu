#include "dory2_kernels.cuh"
#include "core/ops/elementwise.cuh"
#include "core/ops/gdn_delta.cuh"
#include <cuda_fp16.h>
#include <algorithm>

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

__global__ void k_group_norm(const float *x, const float *gate, const float *w, float *y, int n, int group) {
    __shared__ float s_sum[8];
    const size_t base = static_cast<size_t>(blockIdx.y) * n + static_cast<size_t>(blockIdx.x) * group;
    const float *wg = w + static_cast<size_t>(blockIdx.x) * group;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = gate ? x[base + i] * ops::silu(gate[base + i]) : x[base + i];
        sum += v * v;
    }
    const float total = ops::block_sum_warp_slots<8>(sum, s_sum, threadIdx.x);
    const float inv = rsqrtf(total / group + D2_RMS_EPS);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = gate ? x[base + i] * ops::silu(gate[base + i]) : x[base + i];
        y[base + i] = v * inv * wg[i];
    }
}

__global__ void k_affine(float *y, const float *x, const float *a, const float *b, const float *c,
                         const float *z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t o = static_cast<size_t>(blockIdx.y) * n + i;
    float v = a ? a[i] * x[o] : x[o];
    if (b) v += b[i];
    if (z) v += c ? c[i] * z[o] : z[o];
    y[o] = v;
}

__global__ void k_relu_sq(float *x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t o = static_cast<size_t>(blockIdx.y) * n + i;
    const float v = fmaxf(x[o], 0.0f);
    x[o] = v * v;
}

__global__ void k_state_update(float *state, const float *xr, const float *p, const float *bias, const float *g) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    const size_t o = static_cast<size_t>(blockIdx.y) * H + i;
    const float s = state[o];
    state[o] = s + g[i] * ops::sigmoid(p[o] + bias[i]) * (xr[o] - s);
}

__global__ void k_conv(const float *x, const float *w, float *hist, float *out, int out_stride, int n, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const float4 wc = reinterpret_cast<const float4 *>(w)[c];
    float h0 = hist[c], h1 = hist[n + c], h2 = hist[2 * n + c];
    for (int t = 0; t < T; ++t) {
        const float v = x[static_cast<size_t>(t) * n + c];
        out[static_cast<size_t>(t) * out_stride + c] = ops::silu(wc.w * v + wc.z * h2 + wc.y * h1 + wc.x * h0);
        h0 = h1; h1 = h2; h2 = v;
    }
    hist[c] = h0; hist[n + c] = h1; hist[2 * n + c] = h2;
}

__global__ void k_l2norm(float *x, int stride, float scale) {
    float *p = x + static_cast<size_t>(blockIdx.y) * stride + blockIdx.x * 64 + threadIdx.x;
    const float a = p[0], b = p[32];
    const float m = rsqrtf(ops::warp_sum(a * a + b * b) + D2_L2_EPS) * scale;
    p[0] = a * m;
    p[32] = b * m;
}

// One warp per value head, lane = value column: the 64 rows of that column stay in registers for all T tokens.
__global__ void __launch_bounds__(32) k_gdp(const float *__restrict__ conv, const float *__restrict__ a,
                                            const float *__restrict__ b, const float *__restrict__ A_log,
                                            const float *__restrict__ dt_bias, float *__restrict__ state,
                                            float *__restrict__ out, int T) {
    const int h = blockIdx.x, lane = threadIdx.x;
    const int kh = h / (D2_GDP_HV / D2_GDP_HK);
    float *sp = state + static_cast<size_t>(h) * D2_GDP_DK * D2_GDP_DV + lane;
    float s[D2_GDP_DK];
    #pragma unroll
    for (int i = 0; i < D2_GDP_DK; ++i) s[i] = sp[i * D2_GDP_DV];
    const float rate = expf(A_log[h]), bias = dt_bias[h];

    for (int t = 0; t < T; ++t) {
        const float *ct = conv + static_cast<size_t>(t) * D2_CONV_DIM;
        const float ax = a[static_cast<size_t>(t) * D2_GDP_HV + h] + bias;
        const float decay = expf(-rate * (ax > 20.0f ? ax : log1pf(expf(ax))));
        #pragma unroll
        for (int i = 0; i < D2_GDP_DK; ++i) s[i] *= decay;
        #pragma unroll 1
        for (int m = 0; m < D2_GDP_M; ++m) {
            const float *kp = ct + D2_CONV_V + (m * D2_GDP_HK + kh) * D2_GDP_DK;
            float k[D2_GDP_DK];
            float pred = 0.0f;
            #pragma unroll
            for (int i = 0; i < D2_GDP_DK; ++i) { k[i] = kp[i]; pred += k[i] * s[i]; }
            const float v = ct[(m * D2_GDP_HV + h) * D2_GDP_DV + lane];
            const float err = (v - pred) * ops::sigmoid(b[(static_cast<size_t>(t) * D2_GDP_M + m) * D2_GDP_HV + h]);
            #pragma unroll
            for (int i = 0; i < D2_GDP_DK; ++i) s[i] += k[i] * err;
        }
        const float *qp = ct + D2_CONV_V + D2_CONV_KEY + kh * D2_GDP_DK;
        float y = 0.0f;
        #pragma unroll
        for (int i = 0; i < D2_GDP_DK; ++i) y += qp[i] * s[i];
        out[static_cast<size_t>(t) * H + h * D2_GDP_DV + lane] = y;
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
            // reduce-scatter over the warp: afterwards lane i holds the dot product with key i
            #pragma unroll
            for (int n = kKeyTile / 2; n > 0; n >>= 1) {
                const int hi = (lane & n) ? n : 0;
                #pragma unroll
                for (int i = 0; i < n; ++i)
                    s[i] = s[i + hi] + __shfl_xor_sync(0xffffffffu, s[i + (n - hi)], n);
            }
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
                   cudaStream_t s) {
    k_group_norm<<<dim3(n / group, T), 256, 0, s>>>(x, gate, w, y, n, group);
}
void d2_affine(float *y, const float *x, const float *a, const float *b, const float *c, const float *z,
               int n, int T, cudaStream_t s) {
    k_affine<<<dim3((n + 255) / 256, T), 256, 0, s>>>(y, x, a, b, c, z, n);
}
void d2_relu_sq(float *x, int n, int T, cudaStream_t s) {
    k_relu_sq<<<dim3((n + 255) / 256, T), 256, 0, s>>>(x, n);
}
void d2_state_update(float *state, const float *xr, const float *p, const float *bias, const float *g,
                     int T, cudaStream_t s) {
    k_state_update<<<dim3(H / 256, T), 256, 0, s>>>(state, xr, p, bias, g);
}
void d2_gdp_mixer(const float *v, const float *k, const float *q, const float *conv_w, float *hist, float *conv,
                  const float *a, const float *b, const float *A_log, const float *dt_bias, float *state, float *out,
                  int T, cudaStream_t s) {
    const float *src[3] = {v, k, q};
    const int width[3] = {D2_CONV_V, D2_CONV_KEY, D2_CONV_Q};
    for (int i = 0, off = 0; i < 3; off += width[i++])
        k_conv<<<(width[i] + 255) / 256, 256, 0, s>>>(src[i], conv_w + static_cast<size_t>(off) * D2_CONV_K,
                                                      hist + static_cast<size_t>(off) * 3, conv + off,
                                                      D2_CONV_DIM, width[i], T);
    // segments of D2_GDP_DK: 24 keys per token, then 8 queries scaled by dk^-0.5 = 0.125
    static_assert(D2_GDP_DK == 64, "k_l2norm is written for 64");
    k_l2norm<<<dim3(D2_CONV_KEY / D2_GDP_DK, T), 32, 0, s>>>(conv + D2_CONV_V, D2_CONV_DIM, 1.0f);
    k_l2norm<<<dim3(D2_GDP_HK, T), 32, 0, s>>>(conv + D2_CONV_V + D2_CONV_KEY, D2_CONV_DIM, 0.125f);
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
