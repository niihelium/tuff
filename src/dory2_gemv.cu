#include "dory2_gemv.cuh"
#include "core/ops/mma.cuh"
#include "core/quant/block_layouts.cuh"
#include <cuda_fp16.h>

namespace leanlab {
namespace {

// Activations are int8 in blocks of 32 values with a = (scale, scale * sum(q)) per block.
// A weight block (256 values) is split over 8 "chunks" c; d_unpack returns chunk c as 8 int32 words
// of 4 int8 weights.
// Both kernels sum in one fixed order, so their results match bit for bit:
//   block = (P0 + P1) + (P2 + P3), P = two 32-value terms; y = (G0 + G1) + (G2 + G3), Gg = blocks k % 4 == g.

template <int F> constexpr int BLK = F == 4 ? static_cast<int>(sizeof(quant::BlkQ4_K))
                                          : F == 5 ? static_cast<int>(sizeof(quant::BlkQ5_K))
                                                   : static_cast<int>(sizeof(quant::BlkQ6_K));

__device__ __forceinline__ float d_half(uint32_t h) {
    return quant::fp16_to_float(static_cast<uint16_t>(h));
}

__device__ __forceinline__ uint32_t d_ld32_2b(const uint8_t *p) {
    return static_cast<uint32_t>(quant::load_i32_2b_cs(p));
}

template <int F>
__device__ __forceinline__ void d_unpack(const uint8_t *bp, int c, int (&w)[8]) {
    if constexpr (F == 6) {
        const int p = c >> 2, j = c & 3;
        #pragma unroll
        for (int x = 0; x < 2; ++x) {
            const uint32_t la = d_ld32_2b(bp + 64 * p + 8 * j + 4 * x);
            const uint32_t lb = d_ld32_2b(bp + 64 * p + 32 + 8 * j + 4 * x);
            const uint32_t h  = d_ld32_2b(bp + 128 + 32 * p + 8 * j + 4 * x);
            const uint32_t v[4] = {
                (la & 0x0F0F0F0Fu) | ((h << 4) & 0x30303030u),
                (lb & 0x0F0F0F0Fu) | ((h << 2) & 0x30303030u),
                ((la >> 4) & 0x0F0F0F0Fu) | (h & 0x30303030u),
                ((lb >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u)};
            // per-byte v - 32 without borrows
            #pragma unroll
            for (int g = 0; g < 4; ++g) w[2 * g + x] = static_cast<int>(((v[g] | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
    } else {
        const uint4 q = __ldcs(reinterpret_cast<const uint4 *>(bp + (F == 5 ? 48 : 16)) + c);
        const uint32_t qv[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i]     = static_cast<int>(qv[i] & 0x0F0F0F0Fu);
            w[i + 4] = static_cast<int>((qv[i] >> 4) & 0x0F0F0F0Fu);
        }
        if constexpr (F == 5) {
            const uint4 h4 = __ldcs(reinterpret_cast<const uint4 *>(bp + 16) + (c & 1));
            const uint32_t h[4] = {h4.x, h4.y, h4.z, h4.w};
            const int sh = 2 * (c >> 1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                w[i]     |= static_cast<int>(((h[i] >> sh) & 0x01010101u) << 4);
                w[i + 4] |= static_cast<int>(((h[i] >> (sh + 1)) & 0x01010101u) << 4);
            }
        }
    }
}

// Q4_K / Q5_K header -> (d * scale, dmin * min) of sub-block s.
__device__ __forceinline__ float2 d_q45_scale(const uint4 h, int s) {
    auto b = [&](int i) { return ((i < 4 ? h.y : i < 8 ? h.z : h.w) >> (8 * (i & 3))) & 255u; };
    uint32_t sc, mn;
    if (s < 4) {
        sc = b(s) & 63;
        mn = b(s + 4) & 63;
    } else {
        sc = (b(s + 4) & 15) | ((b(s - 4) >> 6) << 4);
        mn = (b(s + 4) >> 4) | ((b(s) >> 6) << 4);
    }
    return make_float2(d_half(h.x & 0xffffu) * static_cast<float>(sc), d_half(h.x >> 16) * static_cast<float>(mn));
}

__device__ __forceinline__ float d_pair45(float2 w0, float2 x0, float i0, float2 w1, float2 x1, float i1) {
    return fmaf(w0.x * x0.x, i0, -(w0.y * x0.y)) + fmaf(w1.x * x1.x, i1, -(w1.y * x1.y));
}

// explicit fmaf so that the compiler cannot contract differently in the two kernels
__device__ __forceinline__ float d_pair6(float d, float x0, int j0, float x1, int j1) {
    return fmaf(d * x1, static_cast<float>(j1), (d * x0) * static_cast<float>(j0));
}

__device__ __forceinline__ int d_dot4(const int (&w)[8], int at, int4 x, int acc) {
    acc = __dp4a(w[at + 0], x.x, acc);
    acc = __dp4a(w[at + 1], x.y, acc);
    acc = __dp4a(w[at + 2], x.z, acc);
    return __dp4a(w[at + 3], x.w, acc);
}

__global__ void k_quant32(const float *__restrict__ x, int8_t *__restrict__ q, float2 *__restrict__ a, int in_dim) {
    const int nb = in_dim >> 5;
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= nb) return;
    const int lane = threadIdx.x, t = blockIdx.y;
    const size_t at = static_cast<size_t>(t) * in_dim + (b << 5) + lane;
    const float v = x[at];
    float amax = fabsf(v);
    #pragma unroll
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * id)));
    q[at] = static_cast<int8_t>(qi);
    int sum = qi;
    #pragma unroll
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    if (lane == 0) {
        const float d = amax * (1.0f / 127.0f);
        a[static_cast<size_t>(t) * nb + b] = make_float2(d, d * static_cast<float>(sum));
    }
}

// Up to 4 matrices with the same input: one launch has one tail instead of four.
struct GemvSet {
    const uint8_t *W[4];
    float *Y[4];
    int rows[4];
};

// One warp per (row, token): 4 lane groups of 8, each group walking blocks k = g, g + 4, ...
template <int F>
__global__ void __launch_bounds__(256) k_gemv(GemvSet set, const int *__restrict__ xq,
                                              const float2 *__restrict__ xa, int in_dim) {
    const uint8_t *__restrict__ W = nullptr;
    float *__restrict__ Y = nullptr;
    int n_rows = 0, b = blockIdx.x; // block b of the matrix it falls in
    #pragma unroll
    for (int m = 0; m < 4; ++m) { // constant indices: a variable one would move the set to the stack
        const int blocks = (set.rows[m] + 7) / 8;
        if (!W && b < blocks) { W = set.W[m]; Y = set.Y[m]; n_rows = set.rows[m]; }
        else if (!W) b -= blocks;
    }
    const int r = b * 8 + (threadIdx.x >> 5);
    if (r >= n_rows) return;
    const int lane = threadIdx.x & 31, g = lane >> 3, c = lane & 7, t = blockIdx.y;
    const int nb = in_dim >> 8;
    const uint8_t *row = W + static_cast<size_t>(r) * nb * BLK<F>;
    const int4 *x = reinterpret_cast<const int4 *>(xq + static_cast<size_t>(t) * (in_dim >> 2));
    const float2 *a = xa + static_cast<size_t>(t) * (in_dim >> 5);
    float acc = 0.0f;
    for (int k0 = 0; k0 < nb; k0 += 4) {
        const bool live = k0 + g < nb;
        const int k = live ? k0 + g : 0; // idle groups redo block 0 so that the warp stays converged
        const uint8_t *bp = row + static_cast<size_t>(k) * BLK<F>;
        int w[8];
        d_unpack<F>(bp, c, w);
        float f;
        if constexpr (F == 6) {
            const int p = c >> 2;
            const int2 *x2 = reinterpret_cast<const int2 *>(x + k * 16);
            int J[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int b = 4 * p + e;
                const int2 xv = x2[4 * b + (c & 3)];
                const int sc = static_cast<int8_t>(__ldcs(bp + 192 + 2 * b + ((c >> 1) & 1)));
                int v = sc * __dp4a(w[2 * e + 1], xv.y, __dp4a(w[2 * e], xv.x, 0));
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                J[e] = v;
            }
            const float d = d_half(__ldcs(reinterpret_cast<const uint16_t *>(bp + 208)));
            const float2 *ab = a + 8 * k + 4 * p;
            f = d_pair6(d, ab[0].x, J[0], ab[1].x, J[1]) + d_pair6(d, ab[2].x, J[2], ab[3].x, J[3]);
            f += __shfl_xor_sync(0xffffffffu, f, 4);
        } else {
            const int m = c >> 1;
            const uint4 h = __ldcs(reinterpret_cast<const uint4 *>(bp));
            const int4 *xs = x + k * 16 + 4 * m + (c & 1);
            int i0 = d_dot4(w, 0, xs[0], 0);
            int i1 = d_dot4(w, 4, xs[2], 0);
            i0 += __shfl_xor_sync(0xffffffffu, i0, 1);
            i1 += __shfl_xor_sync(0xffffffffu, i1, 1);
            const float2 *ab = a + 8 * k + 2 * m;
            f = d_pair45(d_q45_scale(h, 2 * m), ab[0], static_cast<float>(i0),
                         d_q45_scale(h, 2 * m + 1), ab[1], static_cast<float>(i1));
            f += __shfl_xor_sync(0xffffffffu, f, 2);
            f += __shfl_xor_sync(0xffffffffu, f, 4);
        }
        if (live) acc += f;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc;
}

constexpr int GN = 64, GM = 64; // rows and tokens per GEMM tile

// Words staged per row and half block (128 weights): Q4/Q5 {(high bits,) nibbles}; Q6 blocks are only 2-byte
// aligned, so each of {nibbles, high bits, scales + d} is copied from the 16-byte boundary below it.
template <int F> constexpr int RS = F == 4 ? 16 : F == 5 ? 24 : 40;
constexpr int XS = 40; // per token: 128 int8 activations, 4 (scale, scale * sum)

__device__ __forceinline__ uint32_t d_word_at(const uint32_t *p, int byte) { // byte is even
    return __funnelshift_r(p[byte >> 2], p[(byte >> 2) + 1], (byte & 2) * 8);
}

// Words w and w + 4 of 32-weight group g (of 4) in half p of a staged row, as int8 weights. skew: Q6 block address % 16.
template <int F>
__device__ __forceinline__ uint2 d_frag(const uint32_t *row, int skew, int p, int g, int w) {
    uint32_t v[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = w + 4 * i;
        if constexpr (F == 6) {
            const uint32_t l = d_word_at(row, skew + 32 * (g & 1) + 4 * e), h = d_word_at(row + 20, skew + 4 * e);
            const uint32_t hi = (g == 0 ? h << 4 : g == 1 ? h << 2 : g == 2 ? h : h >> 2) & 0x30303030u;
            v[i] = ((((l >> (4 * (g >> 1))) & 0x0F0F0F0Fu) | hi | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        } else {
            v[i] = (row[(F == 5 ? 8 : 0) + 8 * (g >> 1) + e] >> (4 * (g & 1))) & 0x0F0F0F0Fu;
            if constexpr (F == 5) v[i] |= ((row[e] >> (4 * p + g)) & 0x01010101u) << 4;
        }
    }
    return make_uint2(v[0], v[1]);
}

// Int8 tensor cores: each warp owns 16 rows x 8 * TG tokens of the output tile; registers are
// kept low enough for two tiles per SM (1.3x; Q6 would spill). Two stages of half a block: one computes
// while the next loads by cp.async. Grid x = tokens, so that tiles reading the same weights share them through L2.
constexpr int TG = 4, GEMM_THREADS = (GN / 16) * (GM / (8 * TG)) * 32;
template <int F>
__global__ void __launch_bounds__(GEMM_THREADS, F == 6 ? 1 : 2) k_gemm(const uint8_t *__restrict__ W, const int *__restrict__ xq,
                                              const float2 *__restrict__ xa, float *__restrict__ Y,
                                              int in_dim, int n_rows, int T) {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, s = lane & 3;
    const int tok0 = blockIdx.x * GM, row0 = blockIdx.y * GN;
    const int rl = (wid & 3) * 16 + (lane >> 2), tg0 = (wid >> 2) * TG, row = row0 + rl;
    const int nb = in_dim >> 8;
    const bool busy = tok0 + tg0 * 8 < T && row0 + (wid & 3) * 16 < n_rows;

    __shared__ __align__(16) uint32_t s_w[2][GN * RS<F>];
    __shared__ __align__(16) uint32_t s_x[2][GM * XS];
    // Scales, decoded once per row: Q4/Q5 as d_q45_scale, from the block header; Q6 {d, the two integers} of half p.
    __shared__ uint4 s_head[F == 6 ? 1 : GN];
    __shared__ __align__(16) float2 s_ws[F == 6 ? 1 : GN][8];
    __shared__ int2 s_sc[F == 6 ? GN : 1][4];
    __shared__ float s_d[F == 6 ? GN : 1];
    __shared__ int s_skew[F == 6 ? GN : 1]; // block address % 16
    static_assert(GEMM_THREADS == 4 * GN, "a thread decodes the scales of a quarter of a row");

    auto block = [&](int r, int k) { return (static_cast<size_t>(r) * nb + k) * BLK<F>; };
    // Rows and tokens past the end stay unset: their results are not written.
    auto stage = [&](int round, int k) {
        const int p = round & 1;
        if (F != 6 && p == 0 && tid < GN && row0 + tid < n_rows) ops::cp_async16(&s_head[tid], W + block(row0 + tid, k));
        #pragma unroll 1
        for (int j = tid; j < GN * RS<F> / 4; j += GEMM_THREADS) {
            const int r = j / (RS<F> / 4), c = j % (RS<F> / 4);
            if (row0 + r >= n_rows) continue;
            const size_t at = block(row0 + r, k);
            size_t src;
            if constexpr (F == 6) {
                if (c < 8) {
                    src = ((at + (c < 5 ? 64 * p : 128 + 32 * p)) & ~static_cast<size_t>(15)) +
                          16 * (c < 5 ? c : c - 5);
                    ops::cp_async16(s_w[p] + r * RS<F> + 4 * c, W + src);
                } else {
                    // Q6_K blocks are 210 bytes (2-byte aligned); only bytes up to at+209 are valid.
                    // Copy the scales+d slice with bounded 16-bit loads so the last block never reads OOB.
                    const size_t base = ((at + 192 + 8 * p) & ~static_cast<size_t>(15)) + 16 * (c - 8);
                    uint16_t *dst16 = reinterpret_cast<uint16_t *>(s_w[p] + r * RS<F> + 4 * c);
                    #pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        const size_t sb = base + 2 * h;
                        dst16[h] = (sb + 2 <= at + BLK<6>)
                                       ? *reinterpret_cast<const uint16_t *>(W + sb)
                                       : static_cast<uint16_t>(0);
                    }
                }
                continue;
            } else {
                constexpr int high = F == 5 ? 2 : 0;
                src = at + 16 + 16 * (c < high ? c : c + 4 * p);
            }
            ops::cp_async16(s_w[p] + r * RS<F> + 4 * c, W + src);
        }
        #pragma unroll 1
        for (int j = tid; j < GM * XS / 4; j += GEMM_THREADS) {
            const int t = j / (XS / 4), c = j % (XS / 4);
            const size_t tok = tok0 + t;
            if (tok0 + t >= T) continue;
            const void *src = c < 8 ? static_cast<const void *>(xq + tok * (in_dim >> 2) + 64 * k + 32 * p + 4 * c)
                                    : static_cast<const void *>(xa + tok * (in_dim >> 5) + 8 * k + 4 * p + 2 * (c - 8));
            ops::cp_async16(s_x[p] + t * XS + 4 * c, src);
        }
    };

    // Blocks are visited group by group (k % 4; nb >= 4), which needs one accumulator, not four: G holds G0, then G2,
    // and G0 + G1 waits in Y.
    float acc[TG][4], lo[TG][4], G[TG][4];
    #pragma unroll
    for (int t = 0; t < TG; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = lo[t][i] = G[t][i] = 0.0f;
    auto next = [&](int k) { return k + 4 < nb ? k + 4 : (k & 3) + 1; };

    stage(0, 0);
    int k = 0;
    for (int round = 0; round < 2 * nb; ++round) {
        const int p = round & 1;
        ops::cp_async_wait();
        __syncthreads(); // this round is staged, and the previous one is done with the other buffer
        if (F != 6 && p == 0) {
            const int e = 2 * (tid & 3);
            const uint4 h = s_head[tid >> 2];
            s_ws[tid >> 2][e] = d_q45_scale(h, e);
            s_ws[tid >> 2][e + 1] = d_q45_scale(h, e + 1);
            __syncthreads();
        }
        if constexpr (F == 6) {
            const int rt = tid >> 2, e = tid & 3;
            const int skew = static_cast<int>(block(row0 + rt, k) & 15);
            // scales + d were copied from the 16-byte boundary below 192 + 8 * p
            const int8_t *sb = reinterpret_cast<const int8_t *>(s_w[p] + rt * RS<F> + 32) + ((skew + 8 * p) & 15);
            s_sc[rt][e] = make_int2(sb[2 * e], sb[2 * e + 1]);
            if (e == 1) s_skew[rt] = skew;
            if (e == 0) s_d[rt] = d_half(*reinterpret_cast<const uint16_t *>(sb + (p ? 8 : 16)));
            __syncthreads();
        }
        const int kn = p ? next(k) : k;
        if (round + 1 < 2 * nb) stage(round + 1, kn);
        const int kc = k;
        k = kn;
        if (!busy) continue;

        const uint32_t *r[2] = {s_w[p] + rl * RS<F>, s_w[p] + (rl + 8) * RS<F>};
        int skew[2] = {0, 0};
        if constexpr (F == 6) {
            skew[0] = s_skew[rl];
            skew[1] = s_skew[rl + 8];
        }
        uint2 wv[2][4]; // [row][32-weight group]
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int q = 0; q < 4; ++q) wv[i][q] = d_frag<F>(r[i], skew[i], p, q, s);
        #pragma unroll
        for (int t = 0; t < TG; ++t) { // one token group at a time: few products are live at once
            float f[4]; // P0 + P1 (or P2 + P3)
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                int I[2][4];
                float fi[2][4];
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int g = 2 * pair + q;
                    const uint32_t *x = s_x[p] + ((tg0 + t) * 8 + (lane >> 2)) * XS + 8 * g + s;
                    if constexpr (F == 6) {
                        int c0[4], c1[4];
                        ops::mma_m16n8k16_biased(c0, wv[0][g].x, wv[1][g].x, x[0]);
                        ops::mma_m16n8k16_biased(c1, wv[0][g].y, wv[1][g].y, x[4]);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int2 sc = s_sc[rl + 8 * (i >> 1)][g];
                            I[q][i] = sc.x * (c0[i] - ops::kMmaBias) + sc.y * (c1[i] - ops::kMmaBias);
                        }
                    } else {
                        int c[4];
                        ops::mma_m16n8k32_biased(c, wv[0][g].x, wv[1][g].x, wv[0][g].y, wv[1][g].y, x[0], x[4]);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) fi[q][i] = ops::mma_f32(c[i]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float4 w{}; // scales of both groups, read again for each t to keep registers free
                    if constexpr (F != 6) w = *reinterpret_cast<const float4 *>(&s_ws[rl + 8 * i][4 * p + 2 * pair]);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float4 x = *reinterpret_cast<const float4 *>(s_x[p] + ((tg0 + t) * 8 + 2 * s + j) * XS + 32 + 4 * pair);
                        const int e = 2 * i + j;
                        float v;
                        if constexpr (F == 6) v = d_pair6(s_d[rl + 8 * i], x.x, I[0][e], x.z, I[1][e]);
                        else v = d_pair45(make_float2(w.x, w.y), make_float2(x.x, x.y), fi[0][e],
                                          make_float2(w.z, w.w), make_float2(x.z, x.w), fi[1][e]);
                        f[e] = pair ? f[e] + v : v;
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (p == 0) lo[t][i] = f[i];
                else acc[t][i] += lo[t][i] + f[i];
            }
        }
        const int g = kc & 3;
        if (!p || kc + 4 < nb) continue; // not the end of a group
        #pragma unroll
        for (int t = 0; t < TG; ++t)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = tok0 + (tg0 + t) * 8 + 2 * s + (i & 1), rg = row + 8 * (i >> 1);
                if ((g & 1) == 0) G[t][i] = acc[t][i];
                else if (tok < T && rg < n_rows) {
                    float &y = Y[static_cast<size_t>(tok) * n_rows + rg];
                    y = g == 1 ? G[t][i] + acc[t][i] : y + (G[t][i] + acc[t][i]);
                }
                acc[t][i] = 0.0f;
            }
    }
}

template <int F>
void run(const DevTensor *const *W, int n, const int *xq, const float2 *xa, float *const *y, int T, cudaStream_t s) {
    const int in = W[0]->in_dim;
    if (T < 6 || in < 1024) { // T bandwidth-bound GEMVs beat one GEMM tile; k_gemm needs 4 blocks per row
        GemvSet set{};
        int blocks = 0;
        for (int i = 0; i < n; ++i) {
            set.W[i] = static_cast<const uint8_t *>(W[i]->dev);
            set.Y[i] = y[i];
            set.rows[i] = W[i]->out_dim;
            blocks += (W[i]->out_dim + 7) / 8;
        }
        k_gemv<F><<<dim3(blocks, T), 256, 0, s>>>(set, xq, xa, in);
        return;
    }
    for (int i = 0; i < n; ++i)
        k_gemm<F><<<dim3((T + GM - 1) / GM, (W[i]->out_dim + GN - 1) / GN), GEMM_THREADS, 0, s>>>(
            static_cast<const uint8_t *>(W[i]->dev), xq, xa, y[i], in, W[i]->out_dim, T);
}

} // namespace

size_t dory2_gemv_ws_bytes(int in_dim, int T) {
    return static_cast<size_t>(T) * (in_dim + (in_dim >> 5) * sizeof(float2));
}

void dory2_gemv_quant(const float *d_x, void *d_ws, int in_dim, int T, cudaStream_t s) {
    int8_t *q = static_cast<int8_t *>(d_ws);
    float2 *a = reinterpret_cast<float2 *>(q + static_cast<size_t>(T) * in_dim);
    k_quant32<<<dim3(((in_dim >> 5) + 3) / 4, T), dim3(32, 4), 0, s>>>(d_x, q, a, in_dim);
}

D2QuantOut dory2_gemv_ws(void *d_ws, int in_dim, int T) {
    int8_t *q = static_cast<int8_t *>(d_ws);
    return {nullptr, q, reinterpret_cast<float2 *>(q + static_cast<size_t>(T) * in_dim)};
}

bool dory2_gemv(const DevTensor *const *W, int n, const void *d_ws, float *const *d_y, int T, cudaStream_t s) {
    if (n < 1 || n > 4 || T <= 0) return false;
    const uint32_t qt = W[0]->qtype;
    const int in = W[0]->in_dim;
    if ((qt != QT_Q4_K && qt != QT_Q5_K && qt != QT_Q6_K) || in <= 0 || (in & 255)) return false;
    for (int i = 0; i < n; ++i)
        if (!W[i]->dev || W[i]->qtype != qt || W[i]->in_dim != in || W[i]->out_dim <= 0) return false;
    const int *xq = static_cast<const int *>(d_ws);
    const float2 *a = reinterpret_cast<const float2 *>(static_cast<const int8_t *>(d_ws) + static_cast<size_t>(T) * in);
    if (qt == QT_Q4_K) run<4>(W, n, xq, a, d_y, T, s);
    else if (qt == QT_Q5_K) run<5>(W, n, xq, a, d_y, T, s);
    else run<6>(W, n, xq, a, d_y, T, s);
    return true;
}

bool dory2_gemv(const DevTensor &W, const void *d_ws, float *d_y, int T, cudaStream_t s) {
    const DevTensor *w = &W;
    return dory2_gemv(&w, 1, d_ws, &d_y, T, s);
}

} // namespace leanlab
