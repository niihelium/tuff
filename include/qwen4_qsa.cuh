// include/qwen4_qsa.cuh - Qwen4 QSA (sparse full attention) indexer and
// selection kernels for tuff.
//
// Math follows the Qwen4 reference (`q4_attn_ref.py`) and Strata's MIT-licensed
// QSA kernels (`engine/src/kernels/cuda/qsa.cu`, `qsa_select.cu`,
// `native_qsa_score.cu`, `native_qsa_indexer.cu`):
//   - indexer query: 4 heads x 128 dims, RMSNorm(gamma = GGUF norm weight) then
//     partial NeoX RoPE on the first 64 dims at the token position.
//   - indexer keys: raw 128-dim projection per token; every completed block of
//     4 tokens is pooled by its mean, RMSNorm with the stored k_norm gamma,
//     and rotated at the block's FIRST position (4*b).
//   - score for block b: sum over the 4 indexer heads of relu(q_h . k_b)
//     (the positive 1/sqrt(128) factor is common to every block and omitted,
//     exactly as in Strata's kernels; it does not change the selection).
//   - selection: the 512 highest-scoring completed blocks (ties -> lowest
//     block index), emitted ascending, plus the incomplete tail cells.  When
//     n_kv <= top_k + tail (<= 2051 cells) every cell is selected (identity).
//   - attention: standard GQA softmax over the selected cells with the sigmoid
//     output gate from the second half of attn_q.
//
// Self-contained (CUDA runtime + math only) so the parity test can include the
// exact same kernels without pulling in the rest of the engine.
#ifndef QWEN4_QSA_CUH
#define QWEN4_QSA_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define QSA_IDX_DIM        128
#define QSA_IDX_HEADS      4
#define QSA_IDX_BLOCK      4
#define QSA_TOPK_BLOCKS    512       /* idx_top_k (2048) / idx_block (4) */
#define QSA_TOPK_CELLS     2048
#define QSA_ATTN_SPLITS    16
#define QSA_ATTN_TILE      8

typedef struct {
    uint16_t d;
    int8_t   qs[32];
} qsa_blk_q8_0;

static __device__ __forceinline__ float qsa_fp16_to_f32(uint16_t h) {
    union { uint16_t u; __half h; } v;
    v.u = h;
    return __half2float(v.h);
}

static __device__ __forceinline__ float qsa_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Total order over f32 as an unsigned key, matching numpy float ordering with
// -0.0 == +0.0 and NaNs lowest (never selected).  Ported from Strata qsa.cu.
static __device__ __forceinline__ uint32_t qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---------------------------------------------------------------------------
// 1. Indexer query RMSNorm + partial NeoX RoPE (in place).
//    qi: [n_tok, 4, 128].  grid = dim3(4, n_tok), block = 128.
//    d_pos != NULL: single-token decode graph mode (position = *d_pos).
// ---------------------------------------------------------------------------
static __global__ void k_qsa_ix_q_norm_rope(float * __restrict__ qi,
                                            const float * __restrict__ gamma,
                                            int n_tok, const int * __restrict__ d_pos,
                                            int pos_base, float rope_base, float eps) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    if (h >= QSA_IDX_HEADS || tok >= n_tok) return;
    const int d = threadIdx.x; /* 0..127 */
    const int pos = d_pos ? *d_pos : (pos_base + tok);
    float *row = qi + ((size_t)tok * QSA_IDX_HEADS + h) * QSA_IDX_DIM;

    __shared__ float s_ss[QSA_IDX_DIM];
    __shared__ float s_y[QSA_IDX_DIM];
    float x = row[d];
    s_ss[d] = x * x;
    __syncthreads();
    for (int off = QSA_IDX_DIM / 2; off > 0; off >>= 1) {
        if (d < off) s_ss[d] += s_ss[d + off];
        __syncthreads();
    }
    const float inv = rsqrtf(s_ss[0] * (1.0f / (float)QSA_IDX_DIM) + eps);
    const float y = x * inv * gamma[d];
    s_y[d] = y;
    __syncthreads();
    if (d < 32) {
        const float freq = (float)pos / powf(rope_base, (2.0f * (float)d) / 64.0f);
        const float cs = cosf(freq), sn = sinf(freq);
        const float a = s_y[d], z = s_y[d + 32];
        row[d]      = a * cs - z * sn;
        row[d + 32] = a * sn + z * cs;
    } else if (d >= 64) {
        row[d] = y;
    }
}

// ---------------------------------------------------------------------------
// 2. Indexer key append + block pooling.
//    raw: [n_tok, 128] (unnormed, unrotated).  One block of 128 threads walks
//    the tokens in position order so batches crossing block boundaries behave
//    exactly like sequential single-token appends.  grid = 1 block.
//    pooled: [max_blocks, 128].  tail: [3, 128].
//    d_pos != NULL: decode graph mode (n_tok == 1, position = *d_pos).
// ---------------------------------------------------------------------------
static __global__ void k_qsa_indexer_append(const float * __restrict__ raw,
                                            int n_tok, const int * __restrict__ d_pos,
                                            int pos_base,
                                            const float * __restrict__ gamma,
                                            float * __restrict__ tail,
                                            float * __restrict__ pooled,
                                            float eps, float rope_base) {
    const int d = threadIdx.x; /* 0..127 */
    __shared__ float s_red[4];
    __shared__ float s_y[QSA_IDX_DIM];
    for (int t = 0; t < n_tok; ++t) {
        const int pos = d_pos ? *d_pos : (pos_base + t);
        const int slot = pos & (QSA_IDX_BLOCK - 1);
        const float in = raw[(size_t)t * QSA_IDX_DIM + d];
        if (slot < QSA_IDX_BLOCK - 1)
            tail[(size_t)slot * QSA_IDX_DIM + d] = in;
        if (slot == QSA_IDX_BLOCK - 1) {
            const float mean = (tail[0 * QSA_IDX_DIM + d] +
                                tail[1 * QSA_IDX_DIM + d] +
                                tail[2 * QSA_IDX_DIM + d] + in) * 0.25f;
            float ss = mean * mean;
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if ((d & 31) == 0) s_red[d >> 5] = ss;
            __syncthreads();
            const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            const float inv = rsqrtf(tot * (1.0f / (float)QSA_IDX_DIM) + eps);
            const float y = mean * inv * gamma[d];
            s_y[d] = y;
            __syncthreads();
            const int b = pos >> 2;
            float *prow = pooled + (size_t)b * QSA_IDX_DIM;
            if (d < 32) {
                const int rot_pos = b * QSA_IDX_BLOCK;
                const float freq = (float)rot_pos / powf(rope_base, (2.0f * (float)d) / 64.0f);
                const float cs = cosf(freq), sn = sinf(freq);
                const float a = s_y[d], z = s_y[d + 32];
                prow[d]      = a * cs - z * sn;
                prow[d + 32] = a * sn + z * cs;
            } else if (d >= 64) {
                prow[d] = y;
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Indexer block scores.  grid = dim3(score_blocks, n_q), block = 256
//    (8 warps).  Warps stride over completed blocks b in [0, cg), where
//    cg = (pos+1)/4.  Skipped entirely (returns) when cg <= 512 (identity
//    selection, no scoring needed).
//    scores: [n_q, scores_stride].  qi: [n_q, 4, 128].
// ---------------------------------------------------------------------------
static __global__ void k_qsa_block_scores(const float * __restrict__ pooled,
                                          const float * __restrict__ qi,
                                          const int * __restrict__ d_pos,
                                          int pos_base, int n_q, int scores_stride,
                                          float * __restrict__ scores) {
    const int q = blockIdx.y;
    if (q >= n_q) return;
    const int pos = d_pos ? *d_pos : (pos_base + q);
    const int cg = (pos + 1) / QSA_IDX_BLOCK;
    if (cg <= QSA_TOPK_BLOCKS) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride_blocks = gridDim.x * 8;
    const float *qrow = qi + (size_t)q * QSA_IDX_HEADS * QSA_IDX_DIM;
    float qv[QSA_IDX_HEADS][4];
#pragma unroll
    for (int h = 0; h < QSA_IDX_HEADS; ++h) {
        const float4 f = ((const float4 *)(qrow + h * QSA_IDX_DIM))[lane];
        qv[h][0] = f.x; qv[h][1] = f.y; qv[h][2] = f.z; qv[h][3] = f.w;
    }
    float *srow = scores + (size_t)q * scores_stride;
    for (int b = blockIdx.x * 8 + warp; b < cg; b += stride_blocks) {
        const float4 k4 = ((const float4 *)(pooled + (size_t)b * QSA_IDX_DIM))[lane];
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < QSA_IDX_HEADS; ++h) {
            float dot = k4.x * qv[h][0] + k4.y * qv[h][1] + k4.z * qv[h][2] + k4.w * qv[h][3];
            dot = qsa_warp_sum(dot);
            if (dot > 0.0f) sum += dot;
        }
        if (lane == 0) srow[b] = sum;
    }
}

// ---------------------------------------------------------------------------
// 4. Block top-k selection (radix select, exact tie rule).
//    grid = dim3(n_q), block = 256.  Returns immediately when cg <= 512:
//    the attention kernel then uses the identity selection [0, n_kv).
//    Writes 512 selected block ids expanded to cells, followed by the tail
//    cells [cg*4, n_kv), ascending.  Layout ids: [n_q, ids_stride].
// ---------------------------------------------------------------------------
static __global__ void k_qsa_block_topk(const float * __restrict__ scores, int scores_stride,
                                        const int * __restrict__ d_pos, int pos_base,
                                        int * __restrict__ ids, int ids_stride) {
    const int q = blockIdx.x;
    const int pos = d_pos ? *d_pos : (pos_base + q);
    const int n_kv = pos + 1;
    const int cg = n_kv / QSA_IDX_BLOCK;
    const int tail = n_kv - cg * QSA_IDX_BLOCK;
    if (cg <= QSA_TOPK_BLOCKS) return;

    const float *sc = scores + (size_t)q * scores_stride;
    int *out = ids + (size_t)q * ids_stride;
    const int T = blockDim.x; /* 256 */
    const int t = threadIdx.x;
    const int per = (cg + T - 1) / T;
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
        for (int i = t; i < 256; i += T) hist[i] = 0;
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
        prefix |= (uint32_t)s_digit << shift;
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
        for (int i = 0; i < T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int eq_before = s_b[t];
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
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
    const int kcells = QSA_TOPK_BLOCKS * QSA_IDX_BLOCK;
    for (int i = t; i < QSA_TOPK_BLOCKS; i += T) {
        const int b = s_sel[i];
#pragma unroll
        for (int c = 0; c < QSA_IDX_BLOCK; ++c) out[i * QSA_IDX_BLOCK + c] = b * QSA_IDX_BLOCK + c;
    }
    for (int i = t; i < tail; i += T) out[kcells + i] = cg * QSA_IDX_BLOCK + i;
}

// ---------------------------------------------------------------------------
// 5a. Decode/single-query QSA attention with FlashDecoding-style splits.
//     grid = dim3(nh, QSA_ATTN_SPLITS), block = 32 (one warp per split/head).
//     Each lane owns hd/32 = 8 dims.  Writes out_m/out_l/out_o in the same
//     layout as k_attn_sdpa_split_{q8,fp16}; the existing combine kernel adds
//     the sigmoid output gate.  Q8=true: q8_0 KV cache, else fp16.
// ---------------------------------------------------------------------------
template <bool Q8>
static __global__ void k_qsa_attn_split(const void * __restrict__ k_cache,
                                        const void * __restrict__ v_cache,
                                        const float * __restrict__ q,
                                        const int * __restrict__ ids,
                                        const int * __restrict__ d_pos, int pos_arg,
                                        float * __restrict__ out_m,
                                        float * __restrict__ out_l,
                                        float * __restrict__ out_o,
                                        int nh, int nkv, int hd) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int lane = threadIdx.x;
    const int split_idx = h * QSA_ATTN_SPLITS + s;

    const int pos = d_pos ? *d_pos : pos_arg;
    const int n_kv = pos + 1;
    const int cg = n_kv / QSA_IDX_BLOCK;
    const bool identity = (cg <= QSA_TOPK_BLOCKS);
    const int n_ids = identity ? n_kv
                               : QSA_TOPK_BLOCKS * QSA_IDX_BLOCK + (n_kv % QSA_IDX_BLOCK);
    const int chunk = (n_ids + QSA_ATTN_SPLITS - 1) / QSA_ATTN_SPLITS;
    const int j0 = s * chunk;
    int j1 = j0 + chunk;
    if (j1 > n_ids) j1 = n_ids;

    float *op = out_o + (size_t)split_idx * hd;
    if (j0 >= j1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            if (d < hd) op[d] = 0.0f;
        }
        if (lane == 0) { out_m[split_idx] = -1e30f; out_l[split_idx] = 0.0f; }
        return;
    }

    const int kvh = h / (nh / nkv);
    const float scale = rsqrtf((float)hd);
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        qreg[i] = (d < hd) ? q[h * hd + d] : 0.0f;
    }
    float oreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) oreg[i] = 0.0f;
    float max_s = -1e30f, sum_e = 0.0f;
    const int blk_per_head = hd >> 5;
    const int kv_blks = nkv * blk_per_head;
    const int kv_dim = nkv * hd;

    for (int j = j0; j < j1; ++j) {
        const int cell = identity ? j : ids[j];
        float dot = 0.0f;
        if (Q8) {
            const qsa_blk_q8_0 *kc = (const qsa_blk_q8_0 *)k_cache;
            const qsa_blk_q8_0 *vc = (const qsa_blk_q8_0 *)v_cache;
            const qsa_blk_q8_0 *kb = kc + (size_t)cell * kv_blks + kvh * blk_per_head;
            const qsa_blk_q8_0 *vb = vc + (size_t)cell * kv_blks + kvh * blk_per_head;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd)
                    dot += qreg[i] * (qsa_fp16_to_f32(kb[i].d) * (float)kb[i].qs[lane]);
            }
            dot = qsa_warp_sum(dot);
            const float sc = dot * scale;
            const float new_max = fmaxf(max_s, sc);
            const float exp_old = (j == j0) ? 0.0f : expf(max_s - new_max);
            const float exp_cur = expf(sc - new_max);
            sum_e = sum_e * exp_old + exp_cur;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) {
                    const float vv = qsa_fp16_to_f32(vb[i].d) * (float)vb[i].qs[lane];
                    oreg[i] = oreg[i] * exp_old + exp_cur * vv;
                }
            }
            max_s = new_max;
        } else {
            const __half *kc = (const __half *)k_cache;
            const __half *vc = (const __half *)v_cache;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) dot += qreg[i] * __half2float(kc[(size_t)cell * kv_dim + kvh * hd + d]);
            }
            dot = qsa_warp_sum(dot);
            const float sc = dot * scale;
            const float new_max = fmaxf(max_s, sc);
            const float exp_old = (j == j0) ? 0.0f : expf(max_s - new_max);
            const float exp_cur = expf(sc - new_max);
            sum_e = sum_e * exp_old + exp_cur;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) {
                    const float vv = __half2float(vc[(size_t)cell * kv_dim + kvh * hd + d]);
                    oreg[i] = oreg[i] * exp_old + exp_cur * vv;
                }
            }
            max_s = new_max;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        if (d < hd) op[d] = oreg[i];
    }
    if (lane == 0) {
        out_m[split_idx] = max_s;
        out_l[split_idx] = sum_e;
    }
}

// ---------------------------------------------------------------------------
// 5b. Multi-query QSA attention (prefill chunks and verify batches).
//     grid = dim3(n_q * nh), block = 32 (one warp per query-head).
//     ids: [n_q, ids_stride] (ignored when identity selection applies).
//     Writes gated attention directly to attn_pre [n_q, attn_pre_stride].
// ---------------------------------------------------------------------------
template <bool Q8>
static __global__ void k_qsa_attn_row(const void * __restrict__ k_cache,
                                      const void * __restrict__ v_cache,
                                      const float * __restrict__ q,
                                      const float * __restrict__ gate,
                                      const int * __restrict__ ids, int ids_stride,
                                      const int * __restrict__ d_pos, int pos_base,
                                      int n_q, float * __restrict__ attn_pre,
                                      int q_stride, int attn_pre_stride,
                                      int nh, int nkv, int hd) {
    const int qidx = blockIdx.x / nh;
    const int h = blockIdx.x % nh;
    if (qidx >= n_q) return;
    const int lane = threadIdx.x;
    const int pos = d_pos ? *d_pos : (pos_base + qidx);
    const int n_kv = pos + 1;
    const int cg = n_kv / QSA_IDX_BLOCK;
    const bool identity = (cg <= QSA_TOPK_BLOCKS);
    const int n_ids = identity ? n_kv
                               : QSA_TOPK_BLOCKS * QSA_IDX_BLOCK + (n_kv % QSA_IDX_BLOCK);

    const int kvh = h / (nh / nkv);
    const float scale = rsqrtf((float)hd);
    const float *qrow = q + (size_t)qidx * q_stride + h * hd;
    const float *grow = gate + (size_t)qidx * q_stride + h * hd;
    float *orow = attn_pre + (size_t)qidx * attn_pre_stride + h * hd;
    const int *ids_row = ids + (size_t)qidx * ids_stride;

    float qreg[8], oreg[8], greg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        qreg[i] = (d < hd) ? qrow[d] : 0.0f;
        oreg[i] = 0.0f;
        greg[i] = (d < hd) ? grow[d] : 0.0f;
    }
    float max_s = -1e30f, sum_e = 0.0f;
    const int blk_per_head = hd >> 5;
    const int kv_blks = nkv * blk_per_head;
    const int kv_dim = nkv * hd;

    for (int j = 0; j < n_ids; ++j) {
        const int cell = identity ? j : ids_row[j];
        float dot = 0.0f;
        if (Q8) {
            const qsa_blk_q8_0 *kc = (const qsa_blk_q8_0 *)k_cache;
            const qsa_blk_q8_0 *vc = (const qsa_blk_q8_0 *)v_cache;
            const qsa_blk_q8_0 *kb = kc + (size_t)cell * kv_blks + kvh * blk_per_head;
            const qsa_blk_q8_0 *vb = vc + (size_t)cell * kv_blks + kvh * blk_per_head;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd)
                    dot += qreg[i] * (qsa_fp16_to_f32(kb[i].d) * (float)kb[i].qs[lane]);
            }
            dot = qsa_warp_sum(dot);
            const float sc = dot * scale;
            const float new_max = fmaxf(max_s, sc);
            const float exp_old = (j == 0) ? 0.0f : expf(max_s - new_max);
            const float exp_cur = expf(sc - new_max);
            sum_e = sum_e * exp_old + exp_cur;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) {
                    const float vv = qsa_fp16_to_f32(vb[i].d) * (float)vb[i].qs[lane];
                    oreg[i] = oreg[i] * exp_old + exp_cur * vv;
                }
            }
            max_s = new_max;
        } else {
            const __half *kc = (const __half *)k_cache;
            const __half *vc = (const __half *)v_cache;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) dot += qreg[i] * __half2float(kc[(size_t)cell * kv_dim + kvh * hd + d]);
            }
            dot = qsa_warp_sum(dot);
            const float sc = dot * scale;
            const float new_max = fmaxf(max_s, sc);
            const float exp_old = (j == 0) ? 0.0f : expf(max_s - new_max);
            const float exp_cur = expf(sc - new_max);
            sum_e = sum_e * exp_old + exp_cur;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) {
                    const float vv = __half2float(vc[(size_t)cell * kv_dim + kvh * hd + d]);
                    oreg[i] = oreg[i] * exp_old + exp_cur * vv;
                }
            }
            max_s = new_max;
        }
    }
    const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        if (d < hd) {
            const float g = 1.0f / (1.0f + expf(-greg[i]));
            orow[d] = oreg[i] * inv * g;
        }
    }
}


// ---------------------------------------------------------------------------
// 5c. Shared-KV multi-query attention: one block of (nh/nkv)*32 threads per
//     (query, kv_head), one warp per query head.  The block loads K and V for
//     the current selected cell once into shared memory for all 8 GQA heads,
//     removing the 8x duplicate global reads of the per-warp kernel, and
//     256-thread blocks give full occupancy.  Requires hd <= 256.
// ---------------------------------------------------------------------------
template <bool Q8>
static __global__ void k_qsa_attn_row_shared(const void * __restrict__ k_cache,
                                             const void * __restrict__ v_cache,
                                             const float * __restrict__ q,
                                             const float * __restrict__ gate,
                                             const int * __restrict__ ids, int ids_stride,
                                             const int * __restrict__ d_pos, int pos_base,
                                             int n_q, float * __restrict__ attn_pre,
                                             int q_stride, int attn_pre_stride,
                                             int nh, int nkv, int hd) {
    const int kvh = blockIdx.x % nkv;
    const int qidx = blockIdx.x / nkv;
    if (qidx >= n_q) return;
    const int g = nh / nkv;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int h = kvh * g + w;
    const int pos = d_pos ? *d_pos : (pos_base + qidx);
    const int n_kv = pos + 1;
    const int cg = n_kv / QSA_IDX_BLOCK;
    const bool identity = (cg <= QSA_TOPK_BLOCKS);
    const int n_ids = identity ? n_kv
                               : QSA_TOPK_BLOCKS * QSA_IDX_BLOCK + (n_kv % QSA_IDX_BLOCK);
    const int *ids_row = ids + (size_t)qidx * ids_stride;

    const float scale = rsqrtf((float)hd);
    const float *qrow = q + (size_t)qidx * q_stride + h * hd;
    const float *grow = gate + (size_t)qidx * q_stride + h * hd;
    float *orow = attn_pre + (size_t)qidx * attn_pre_stride + h * hd;
    float qreg[8], oreg[8], greg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        qreg[i] = (d < hd) ? qrow[d] : 0.0f;
        oreg[i] = 0.0f;
        greg[i] = (d < hd) ? grow[d] : 0.0f;
    }
    __shared__ float s_k[QSA_ATTN_TILE * 256];
    __shared__ float s_v[QSA_ATTN_TILE * 256];
    const int blk_per_head = hd >> 5;
    const int kv_blks = nkv * blk_per_head;
    const int kv_dim = nkv * hd;
    float max_s = -1e30f, sum_e = 0.0f;

    int j0 = 0;
    for (; j0 + QSA_ATTN_TILE <= n_ids; j0 += QSA_ATTN_TILE) {
        if (Q8) {
            const qsa_blk_q8_0 *kc = (const qsa_blk_q8_0 *)k_cache;
            const qsa_blk_q8_0 *vc = (const qsa_blk_q8_0 *)v_cache;
            float kvr[QSA_ATTN_TILE], vvr[QSA_ATTN_TILE];
#pragma unroll
            for (int c = 0; c < QSA_ATTN_TILE; ++c) {
                const int cell = identity ? (j0 + c) : ids_row[j0 + c];
                const qsa_blk_q8_0 *kb = kc + (size_t)cell * kv_blks + kvh * blk_per_head;
                const qsa_blk_q8_0 *vb = vc + (size_t)cell * kv_blks + kvh * blk_per_head;
                for (int d = tid; d < hd; d += blockDim.x) {
                    const int bi = d >> 5;
                    const int li = d & 31;
                    kvr[c] = qsa_fp16_to_f32(kb[bi].d) * (float)kb[bi].qs[li];
                    vvr[c] = qsa_fp16_to_f32(vb[bi].d) * (float)vb[bi].qs[li];
                }
            }
#pragma unroll
            for (int c = 0; c < QSA_ATTN_TILE; ++c) {
                for (int d = tid; d < hd; d += blockDim.x) {
                    s_k[c * 256 + d] = kvr[c];
                    s_v[c * 256 + d] = vvr[c];
                }
            }
        } else {
            const __half *kc = (const __half *)k_cache;
            const __half *vc = (const __half *)v_cache;
            float kvr[QSA_ATTN_TILE], vvr[QSA_ATTN_TILE];
#pragma unroll
            for (int c = 0; c < QSA_ATTN_TILE; ++c) {
                const int cell = identity ? (j0 + c) : ids_row[j0 + c];
                for (int d = tid; d < hd; d += blockDim.x) {
                    kvr[c] = __half2float(kc[(size_t)cell * kv_dim + kvh * hd + d]);
                    vvr[c] = __half2float(vc[(size_t)cell * kv_dim + kvh * hd + d]);
                }
            }
#pragma unroll
            for (int c = 0; c < QSA_ATTN_TILE; ++c) {
                for (int d = tid; d < hd; d += blockDim.x) {
                    s_k[c * 256 + d] = kvr[c];
                    s_v[c * 256 + d] = vvr[c];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < QSA_ATTN_TILE; ++c) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) dot += qreg[i] * s_k[c * 256 + d];
            }
            dot = qsa_warp_sum(dot);
            const float sc = dot * scale;
            const float new_max = fmaxf(max_s, sc);
            const float exp_old = (j0 + c == 0) ? 0.0f : expf(max_s - new_max);
            const float exp_cur = expf(sc - new_max);
            sum_e = sum_e * exp_old + exp_cur;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) oreg[i] = oreg[i] * exp_old + exp_cur * s_v[c * 256 + d];
            }
            max_s = new_max;
        }
        __syncthreads();
    }
    for (int j = j0; j < n_ids; ++j) {
        const int cell = identity ? j : ids_row[j];
        if (Q8) {
            const qsa_blk_q8_0 *kc = (const qsa_blk_q8_0 *)k_cache;
            const qsa_blk_q8_0 *vc = (const qsa_blk_q8_0 *)v_cache;
            const qsa_blk_q8_0 *kb = kc + (size_t)cell * kv_blks + kvh * blk_per_head;
            const qsa_blk_q8_0 *vb = vc + (size_t)cell * kv_blks + kvh * blk_per_head;
            for (int d = tid; d < hd; d += blockDim.x) {
                const int bi = d >> 5;
                const int li = d & 31;
                s_k[d] = qsa_fp16_to_f32(kb[bi].d) * (float)kb[bi].qs[li];
                s_v[d] = qsa_fp16_to_f32(vb[bi].d) * (float)vb[bi].qs[li];
            }
        } else {
            const __half *kc = (const __half *)k_cache;
            const __half *vc = (const __half *)v_cache;
            for (int d = tid; d < hd; d += blockDim.x) {
                s_k[d] = __half2float(kc[(size_t)cell * kv_dim + kvh * hd + d]);
                s_v[d] = __half2float(vc[(size_t)cell * kv_dim + kvh * hd + d]);
            }
        }
        __syncthreads();
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            if (d < hd) dot += qreg[i] * s_k[d];
        }
        dot = qsa_warp_sum(dot);
        const float sc = dot * scale;
        const float new_max = fmaxf(max_s, sc);
        const float exp_old = (j == 0) ? 0.0f : expf(max_s - new_max);
        const float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            if (d < hd) oreg[i] = oreg[i] * exp_old + exp_cur * s_v[d];
        }
        max_s = new_max;
        __syncthreads();
    }
    const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        if (d < hd) {
            const float gv = 1.0f / (1.0f + expf(-greg[i]));
            orow[d] = oreg[i] * inv * gv;
        }
    }
}


// ---------------------------------------------------------------------------
// 5d. Shared-KV split attention for decode / single query.  blockIdx =
//     (kv_head, split), blockDim = (nh/nkv)*32; each warp owns one query head
//     and writes the same partial layout (out_m/out_l/out_o indexed by
//     h*QSA_ATTN_SPLITS+s) consumed by k_attn_sdpa_combine.
// ---------------------------------------------------------------------------
template <bool Q8>
static __global__ void k_qsa_attn_split_shared(const void * __restrict__ k_cache,
                                               const void * __restrict__ v_cache,
                                               const float * __restrict__ q,
                                               const int * __restrict__ ids,
                                               const int * __restrict__ d_pos, int pos_arg,
                                               float * __restrict__ out_m,
                                               float * __restrict__ out_l,
                                               float * __restrict__ out_o,
                                               int nh, int nkv, int hd) {
    const int kvh = blockIdx.x;
    const int s = blockIdx.y;
    const int g = nh / nkv;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int h = kvh * g + w;
    const int split_idx = h * QSA_ATTN_SPLITS + s;
    const int pos = d_pos ? *d_pos : pos_arg;
    const int n_kv = pos + 1;
    const int cg = n_kv / QSA_IDX_BLOCK;
    const bool identity = (cg <= QSA_TOPK_BLOCKS);
    const int n_ids = identity ? n_kv
                               : QSA_TOPK_BLOCKS * QSA_IDX_BLOCK + (n_kv % QSA_IDX_BLOCK);
    const int chunk = (n_ids + QSA_ATTN_SPLITS - 1) / QSA_ATTN_SPLITS;
    const int j0 = s * chunk;
    int j1 = j0 + chunk;
    if (j1 > n_ids) j1 = n_ids;

    float *op = out_o + (size_t)split_idx * hd;
    if (j0 >= j1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            if (d < hd) op[d] = 0.0f;
        }
        if (lane == 0) { out_m[split_idx] = -1e30f; out_l[split_idx] = 0.0f; }
        return;
    }

    const float scale = rsqrtf((float)hd);
    const float *qrow = q + h * hd;
    float qreg[8], oreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        qreg[i] = (d < hd) ? qrow[d] : 0.0f;
        oreg[i] = 0.0f;
    }
    __shared__ float s_k[QSA_ATTN_TILE * 256];
    __shared__ float s_v[QSA_ATTN_TILE * 256];
    const int blk_per_head = hd >> 5;
    const int kv_blks = nkv * blk_per_head;
    const int kv_dim = nkv * hd;
    float max_s = -1e30f, sum_e = 0.0f;

    int j = j0;
    for (; j + QSA_ATTN_TILE <= j1; j += QSA_ATTN_TILE) {
        if (Q8) {
            const qsa_blk_q8_0 *kc = (const qsa_blk_q8_0 *)k_cache;
            const qsa_blk_q8_0 *vc = (const qsa_blk_q8_0 *)v_cache;
            float kvr[QSA_ATTN_TILE], vvr[QSA_ATTN_TILE];
#pragma unroll
            for (int c = 0; c < QSA_ATTN_TILE; ++c) {
                const int cell = identity ? (j + c) : ids[j + c];
                const qsa_blk_q8_0 *kb = kc + (size_t)cell * kv_blks + kvh * blk_per_head;
                const qsa_blk_q8_0 *vb = vc + (size_t)cell * kv_blks + kvh * blk_per_head;
                for (int d = tid; d < hd; d += blockDim.x) {
                    const int bi = d >> 5;
                    const int li = d & 31;
                    kvr[c] = qsa_fp16_to_f32(kb[bi].d) * (float)kb[bi].qs[li];
                    vvr[c] = qsa_fp16_to_f32(vb[bi].d) * (float)vb[bi].qs[li];
                }
            }
#pragma unroll
            for (int c = 0; c < QSA_ATTN_TILE; ++c) {
                for (int d = tid; d < hd; d += blockDim.x) {
                    s_k[c * 256 + d] = kvr[c];
                    s_v[c * 256 + d] = vvr[c];
                }
            }
        } else {
            const __half *kc = (const __half *)k_cache;
            const __half *vc = (const __half *)v_cache;
            float kvr[QSA_ATTN_TILE], vvr[QSA_ATTN_TILE];
#pragma unroll
            for (int c = 0; c < QSA_ATTN_TILE; ++c) {
                const int cell = identity ? (j + c) : ids[j + c];
                for (int d = tid; d < hd; d += blockDim.x) {
                    kvr[c] = __half2float(kc[(size_t)cell * kv_dim + kvh * hd + d]);
                    vvr[c] = __half2float(vc[(size_t)cell * kv_dim + kvh * hd + d]);
                }
            }
#pragma unroll
            for (int c = 0; c < QSA_ATTN_TILE; ++c) {
                for (int d = tid; d < hd; d += blockDim.x) {
                    s_k[c * 256 + d] = kvr[c];
                    s_v[c * 256 + d] = vvr[c];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < QSA_ATTN_TILE; ++c) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) dot += qreg[i] * s_k[c * 256 + d];
            }
            dot = qsa_warp_sum(dot);
            const float sc = dot * scale;
            const float new_max = fmaxf(max_s, sc);
            const float exp_old = (j + c == j0) ? 0.0f : expf(max_s - new_max);
            const float exp_cur = expf(sc - new_max);
            sum_e = sum_e * exp_old + exp_cur;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                if (d < hd) oreg[i] = oreg[i] * exp_old + exp_cur * s_v[c * 256 + d];
            }
            max_s = new_max;
        }
        __syncthreads();
    }
    for (; j < j1; ++j) {
        const int cell = identity ? j : ids[j];
        if (Q8) {
            const qsa_blk_q8_0 *kc = (const qsa_blk_q8_0 *)k_cache;
            const qsa_blk_q8_0 *vc = (const qsa_blk_q8_0 *)v_cache;
            const qsa_blk_q8_0 *kb = kc + (size_t)cell * kv_blks + kvh * blk_per_head;
            const qsa_blk_q8_0 *vb = vc + (size_t)cell * kv_blks + kvh * blk_per_head;
            for (int d = tid; d < hd; d += blockDim.x) {
                const int bi = d >> 5;
                const int li = d & 31;
                s_k[d] = qsa_fp16_to_f32(kb[bi].d) * (float)kb[bi].qs[li];
                s_v[d] = qsa_fp16_to_f32(vb[bi].d) * (float)vb[bi].qs[li];
            }
        } else {
            const __half *kc = (const __half *)k_cache;
            const __half *vc = (const __half *)v_cache;
            for (int d = tid; d < hd; d += blockDim.x) {
                s_k[d] = __half2float(kc[(size_t)cell * kv_dim + kvh * hd + d]);
                s_v[d] = __half2float(vc[(size_t)cell * kv_dim + kvh * hd + d]);
            }
        }
        __syncthreads();
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            if (d < hd) dot += qreg[i] * s_k[d];
        }
        dot = qsa_warp_sum(dot);
        const float sc = dot * scale;
        const float new_max = fmaxf(max_s, sc);
        const float exp_old = (j == j0) ? 0.0f : expf(max_s - new_max);
        const float exp_cur = expf(sc - new_max);
        sum_e = sum_e * exp_old + exp_cur;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            if (d < hd) oreg[i] = oreg[i] * exp_old + exp_cur * s_v[d];
        }
        max_s = new_max;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        if (d < hd) op[d] = oreg[i];
    }
    if (lane == 0) {
        out_m[split_idx] = max_s;
        out_l[split_idx] = sum_e;
    }
}

#endif /* QWEN4_QSA_CUH */
