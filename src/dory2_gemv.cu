#include "dory2_gemv.cuh"
#include "core/quant/block_layouts.cuh"
#include <cuda_fp16.h>

namespace leanlab {
namespace {

// Activations are int8 in blocks of 32 values with a = (scale, scale * sum(q)) per block.
// A weight block (256 values) is split over 8 "chunks" c; d_unpack returns chunk c as 8 int32 words
// of 4 int8 weights, and d_word(c, e) is the activation word (of 64) that word e multiplies.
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
__device__ __forceinline__ int d_word(int c, int e) {
    if (F == 6) return 8 * (4 * (c >> 2) + (e >> 1)) + 2 * (c & 3) + (e & 1);
    return 16 * (c >> 1) + 4 * (c & 1) + (e < 4 ? e : e + 4);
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

__device__ __forceinline__ float d_pair45(float2 w0, float2 x0, int i0, float2 w1, float2 x1, int i1) {
    return fmaf(w0.x * x0.x, static_cast<float>(i0), -(w0.y * x0.y)) +
           fmaf(w1.x * x1.x, static_cast<float>(i1), -(w1.y * x1.y));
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

// One warp per (row, token): 4 lane groups of 8, each group walking blocks k = g, g + 4, ...
template <int F>
__global__ void __launch_bounds__(256) k_gemv(const uint8_t *__restrict__ W, const int *__restrict__ xq,
                                              const float2 *__restrict__ xa, float *__restrict__ Y, int in_dim, int n_rows) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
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
            f = d_pair45(d_q45_scale(h, 2 * m), ab[0], i0, d_q45_scale(h, 2 * m + 1), ab[1], i1);
            f += __shfl_xor_sync(0xffffffffu, f, 2);
            f += __shfl_xor_sync(0xffffffffu, f, 4);
        }
        if (live) acc += f;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc;
}

constexpr int GN = 32; // rows per GEMM tile; 16 * TM tokens

// 256 threads, each owning 2 rows x TM tokens of the output tile.
template <int F, int TM>
__global__ void __launch_bounds__(256) k_gemm(const uint8_t *__restrict__ W, const int *__restrict__ xq,
                                              const float2 *__restrict__ xa, float *__restrict__ Y,
                                              int in_dim, int n_rows, int T) {
    constexpr int M = 16 * TM;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.x * GN, tok0 = blockIdx.y * M;
    const int nb = in_dim >> 8;

    __shared__ __align__(16) int s_w[64 * GN];
    __shared__ __align__(16) int s_x[64 * M];
    __shared__ float2 s_wa[8 * GN]; // Q4/Q5: (d*scale, dmin*min); Q6: the two sub-block scales as floats
    __shared__ float s_wd[GN];
    __shared__ float2 s_xa[8 * M];

    float acc[4][2][TM]; // rotated once per block, so acc[0] is always group k % 4
    #pragma unroll
    for (int g = 0; g < 4; ++g)
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int t = 0; t < TM; ++t) acc[g][r][t] = 0.0f;

    for (int k = 0; k < nb; ++k) {
        {
            const int r = tid >> 3, c = tid & 7;
            if (row0 + r < n_rows) {
                const uint8_t *bp = W + (static_cast<size_t>(row0 + r) * nb + k) * BLK<F>;
                int w[8];
                d_unpack<F>(bp, c, w);
                #pragma unroll
                for (int e = 0; e < 8; ++e) s_w[d_word<F>(c, e) * GN + r] = w[e];
                if constexpr (F == 6) {
                    s_wa[c * GN + r] = make_float2(static_cast<float>(static_cast<int8_t>(__ldcs(bp + 192 + 2 * c))),
                                                   static_cast<float>(static_cast<int8_t>(__ldcs(bp + 193 + 2 * c))));
                    if (c == 0) s_wd[r] = d_half(__ldcs(reinterpret_cast<const uint16_t *>(bp + 208)));
                } else {
                    const uint4 h = __ldcs(reinterpret_cast<const uint4 *>(bp));
                    s_wa[c * GN + r] = d_q45_scale(h, c);
                }
            }
        }
        for (int j = tid; j < M * 16; j += 256) {
            const int t = j >> 4, c = j & 15;
            const int tok = tok0 + t;
            if (tok >= T) continue;
            const int4 v = reinterpret_cast<const int4 *>(xq + static_cast<size_t>(tok) * (in_dim >> 2))[k * 16 + c];
            s_x[(4 * c + 0) * M + t] = v.x;
            s_x[(4 * c + 1) * M + t] = v.y;
            s_x[(4 * c + 2) * M + t] = v.z;
            s_x[(4 * c + 3) * M + t] = v.w;
            if (c < 8) s_xa[c * M + t] = xa[static_cast<size_t>(tok) * (in_dim >> 5) + 8 * k + c];
        }
        __syncthreads();

        float lo[2][TM], hi[2][TM], f[2][TM]; // streaming (P0 + P1) + (P2 + P3)
        int prev[2][TM];
        float2 wp[2], xp[TM];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int I[2][TM], I0[2][TM];
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                #pragma unroll
                for (int t = 0; t < TM; ++t) I[r][t] = I0[r][t] = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int2 wv = *reinterpret_cast<const int2 *>(&s_w[(8 * s + i) * GN + 2 * ty]);
                int xv[TM];
                #pragma unroll
                for (int t = 0; t < TM; ++t) xv[t] = s_x[(8 * s + i) * M + tx * TM + t];
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    I[0][t] = __dp4a(wv.x, xv[t], I[0][t]);
                    I[1][t] = __dp4a(wv.y, xv[t], I[1][t]);
                }
                if (F == 6 && i == 3) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                        #pragma unroll
                        for (int t = 0; t < TM; ++t) { I0[r][t] = I[r][t]; I[r][t] = 0; }
                }
            }
            if constexpr (F == 6) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float2 sc = s_wa[s * GN + 2 * ty + r];
                    #pragma unroll
                    for (int t = 0; t < TM; ++t)
                        I[r][t] = static_cast<int>(sc.x) * I0[r][t] + static_cast<int>(sc.y) * I[r][t];
                }
            }
            if ((s & 1) == 0) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    wp[r] = s_wa[s * GN + 2 * ty + r];
                    #pragma unroll
                    for (int t = 0; t < TM; ++t) prev[r][t] = I[r][t];
                }
                #pragma unroll
                for (int t = 0; t < TM; ++t) xp[t] = s_xa[s * M + tx * TM + t];
            } else {
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    const float2 x1 = s_xa[s * M + tx * TM + t];
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        float p;
                        if constexpr (F == 6)
                            p = d_pair6(s_wd[2 * ty + r], xp[t].x, prev[r][t], x1.x, I[r][t]);
                        else
                            p = d_pair45(wp[r], xp[t], prev[r][t], s_wa[s * GN + 2 * ty + r], x1, I[r][t]);
                        if (s == 1) lo[r][t] = p;
                        else if (s == 3) lo[r][t] += p;
                        else if (s == 5) hi[r][t] = p;
                        else f[r][t] = lo[r][t] + (hi[r][t] + p);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int t = 0; t < TM; ++t) {
                const float sum = acc[0][r][t] + f[r][t];
                acc[0][r][t] = acc[1][r][t];
                acc[1][r][t] = acc[2][r][t];
                acc[2][r][t] = acc[3][r][t];
                acc[3][r][t] = sum;
            }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int rg = row0 + 2 * ty + r;
        if (rg >= n_rows) continue;
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            const int tok = tok0 + tx * TM + t;
            if (tok >= T) continue;
            float G[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int at = (g - nb) & 3;
                G[g] = at == 0 ? acc[0][r][t] : at == 1 ? acc[1][r][t] : at == 2 ? acc[2][r][t] : acc[3][r][t];
            }
            Y[static_cast<size_t>(tok) * n_rows + rg] = (G[0] + G[1]) + (G[2] + G[3]);
        }
    }
}

template <int F>
void run(const DevTensor &W, const int *xq, const float2 *xa, float *y, int T, cudaStream_t s) {
    const uint8_t *w = static_cast<const uint8_t *>(W.dev);
    const int in = W.in_dim, out = W.out_dim;
    for (int off = 0; off < T;) {
        const int rem = T - off;
        const int *q = xq + static_cast<size_t>(off) * (in >> 2);
        const float2 *a = xa + static_cast<size_t>(off) * (in >> 5);
        float *yp = y + static_cast<size_t>(off) * out;
        const int gx = (out + GN - 1) / GN;
        int n = rem;
        if (rem < 6) { // below this, T bandwidth-bound GEMVs beat one 16-token tile
            k_gemv<F><<<dim3((out + 7) / 8, rem), 256, 0, s>>>(w, q, a, yp, in, out);
        } else if (rem > 32) {
            if (rem >= 64) n = rem & ~63;
            k_gemm<F, 4><<<dim3(gx, (n + 63) / 64), 256, 0, s>>>(w, q, a, yp, in, out, n);
        } else if (rem > 16) {
            k_gemm<F, 2><<<dim3(gx, 1), 256, 0, s>>>(w, q, a, yp, in, out, n);
        } else {
            k_gemm<F, 1><<<dim3(gx, 1), 256, 0, s>>>(w, q, a, yp, in, out, n);
        }
        off += n;
    }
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

bool dory2_gemv(const DevTensor &W, const void *d_ws, float *d_y, int T, cudaStream_t s) {
    const bool known = W.qtype == QT_Q4_K || W.qtype == QT_Q5_K || W.qtype == QT_Q6_K;
    if (!known || !W.dev || W.in_dim <= 0 || (W.in_dim & 255) || W.out_dim <= 0 || T <= 0) return false;
    const int *xq = static_cast<const int *>(d_ws);
    const float2 *a = reinterpret_cast<const float2 *>(static_cast<const int8_t *>(d_ws) + static_cast<size_t>(T) * W.in_dim);
    if (W.qtype == QT_Q4_K) run<4>(W, xq, a, d_y, T, s);
    else if (W.qtype == QT_Q5_K) run<5>(W, xq, a, d_y, T, s);
    else run<6>(W, xq, a, d_y, T, s);
    return true;
}

} // namespace leanlab
