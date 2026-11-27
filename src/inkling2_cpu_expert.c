// CPU expert worker pool and NVFP4 / Q8_0 kernels for Inkling2 MoE misses.
// See include/inkling2_cpu_expert.h.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "inkling2_cpu_expert.h"
#include "tuff_exact.h"

#include <assert.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Local NVFP4 constants and block layout (avoids coupling to ggml_types.h edits).
#define INK_GGML_TYPE_NVFP4 40
#define INK_QK_NVFP4        64
#define INK_QK_NVFP4_SUB    16
#define INK_NVFP4_NSUB      (INK_QK_NVFP4 / INK_QK_NVFP4_SUB)

typedef struct {
    uint8_t d[INK_NVFP4_NSUB];       // UE4M3 scales (4 bytes, 1 per 16-element sub-block)
    uint8_t qs[INK_QK_NVFP4 / 2];    // packed 4-bit E2M1 nibbles (32 bytes = 64 weights)
} ink_block_nvfp4_t;
GGML_STATIC_ASSERT(sizeof(ink_block_nvfp4_t) == 36, "wrong nvfp4 block size/padding");

static const int8_t g_kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static float g_ue4m3_lut[256];
static pthread_once_t g_ue4m3_lut_once = PTHREAD_ONCE_INIT;

static inline float ue4m3_to_fp32_exact(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float raw = (exp == 0) ? ldexpf((float)man, -9)
                           : ldexpf(1.0f + (float)man / 8.0f, exp - 7);
    return raw * 0.5f;
}

static void init_ue4m3_lut_impl(void) {
    for (int i = 0; i < 256; ++i) {
        g_ue4m3_lut[i] = ue4m3_to_fp32_exact((uint8_t)i);
    }
}

static inline void ensure_ue4m3_lut(void) {
    pthread_once(&g_ue4m3_lut_once, init_ue4m3_lut_impl);
}

static inline float h2f_c(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float hsum_f32_8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

// ---------------------------------------------------------------------------
// Reference dequantization & exact scalar dot / matvec kernels
// ---------------------------------------------------------------------------

void inkling2_dequant_nvfp4_row(const void *src, float *dst, int n) {
    assert(n >= 0 && (n % INK_QK_NVFP4) == 0);
    if (n <= 0) return;
    ensure_ue4m3_lut();

    const ink_block_nvfp4_t *x = (const ink_block_nvfp4_t *)src;
    const int nb = n / INK_QK_NVFP4;

    for (int i = 0; i < nb; ++i) {
        for (int s = 0; s < INK_NVFP4_NSUB; ++s) {
            const float d = g_ue4m3_lut[x[i].d[s]];
            float *yb = dst + (size_t)i * INK_QK_NVFP4 + (size_t)s * INK_QK_NVFP4_SUB;
            const uint8_t *qs = x[i].qs + s * (INK_QK_NVFP4_SUB / 2);

            for (int j = 0; j < INK_QK_NVFP4_SUB / 2; ++j) {
                const int8_t v0 = g_kvalues_fp4[qs[j] & 0x0F];
                const int8_t v1 = g_kvalues_fp4[qs[j] >> 4];
                yb[j + 0]                    = v0 * d;
                yb[j + INK_QK_NVFP4_SUB / 2] = v1 * d;
            }
        }
    }
}

static float row_dot_nvfp4_scalar(const ink_block_nvfp4_t *row, const float *x, int nblk) {
    float sum = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        for (int s = 0; s < INK_NVFP4_NSUB; ++s) {
            const float d = g_ue4m3_lut[row[b].d[s]];
            const float *xb = x + (size_t)b * INK_QK_NVFP4 + (size_t)s * INK_QK_NVFP4_SUB;
            const uint8_t *qs = row[b].qs + s * (INK_QK_NVFP4_SUB / 2);
            for (int j = 0; j < 8; ++j) {
                const float w0 = (float)g_kvalues_fp4[qs[j] & 0x0F] * d;
                sum += w0 * xb[j];
            }
            for (int j = 0; j < 8; ++j) {
                const float w1 = (float)g_kvalues_fp4[qs[j] >> 4] * d;
                sum += w1 * xb[8 + j];
            }
        }
    }
    return sum;
}

static float row_dot_q8_0_scalar(const block_q8_0 *row, const float *x, int nblk) {
    float sum = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const float d = h2f_c(row[b].d);
        const float *xb = x + (size_t)b * QK8_0;
        for (int j = 0; j < QK8_0; ++j) {
            const float w = (float)row[b].qs[j] * d;
            sum += w * xb[j];
        }
    }
    return sum;
}

void inkling2_matvec_nvfp4_f32(const void *w, const float *x, float *y, int in_dim, int out_dim) {
    assert(in_dim >= 0 && (in_dim % INK_QK_NVFP4) == 0);
    assert(out_dim >= 0);
    ensure_ue4m3_lut();

    const int nblk = in_dim / INK_QK_NVFP4;
    const ink_block_nvfp4_t *mat = (const ink_block_nvfp4_t *)w;
    for (int r = 0; r < out_dim; ++r) {
        y[r] = row_dot_nvfp4_scalar(mat + (size_t)r * nblk, x, nblk);
    }
}

void inkling2_matvec_q8_0_f32(const void *w, const float *x, float *y, int in_dim, int out_dim) {
    assert(in_dim >= 0 && (in_dim % QK8_0) == 0);
    assert(out_dim >= 0);

    const int nblk = in_dim / QK8_0;
    const block_q8_0 *mat = (const block_q8_0 *)w;
    for (int r = 0; r < out_dim; ++r) {
        y[r] = row_dot_q8_0_scalar(mat + (size_t)r * nblk, x, nblk);
    }
}

// ---------------------------------------------------------------------------
// Fast AVX2 int8 kernels (!tuff_exact())
// ---------------------------------------------------------------------------

void quantize_row_q8_0_avx2(const float *x, block_q8_0 *y, int n) {
    assert(n >= 0 && (n % QK8_0) == 0);
    const int nb = n / QK8_0;
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (int i = 0; i < nb; ++i) {
        __m256 v0 = _mm256_loadu_ps(x + 0);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += QK8_0;

        __m256 max_abs = _mm256_andnot_ps(sign_bit, v0);
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v1));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v2));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v3));

        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(max_abs, 1), _mm256_castps256_ps128(max_abs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float amax = _mm_cvtss_f32(max4);

        const float d  = amax / 127.0f;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        y[i].d = (uint16_t)_cvtss_sh(d, 0);

        const __m256 mul = _mm256_set1_ps(id);
        v0 = _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);
        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
    }
}

static inline __m256 q8_0_accum_block_avx2(
        const block_q8_0 *blk,
        __m256i qy,
        float dy,
        __m256i ones16,
        __m256 acc) {
    const __m256 d   = _mm256_set1_ps(h2f_c(blk->d) * dy);
    const __m256i qx = _mm256_loadu_si256((const __m256i *)blk->qs);

    // row may contain -128 whereas xq8 (quantized with 127/amax) stays in [-127, 127],
    // so abs(qx) <= 128 and sign(qy, qx) never overflows int8 or int16 pair sums.
    const __m256i ax  = _mm256_sign_epi8(qx, qx);
    const __m256i sy  = _mm256_sign_epi8(qy, qx);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i p32 = _mm256_madd_epi16(p16, ones16);
    const __m256  q   = _mm256_cvtepi32_ps(p32);
    return _mm256_fmadd_ps(d, q, acc);
}

float row_dot_q8_0_q8_0_avx2(const block_q8_0 *row, const block_q8_0 *xq8, int nblk) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        const float dy = h2f_c(xq8[b].d);
        const __m256i qy = _mm256_loadu_si256((const __m256i *)xq8[b].qs);
        if (b & 1) {
            acc1 = q8_0_accum_block_avx2(row + b, qy, dy, ones16, acc1);
        } else {
            acc0 = q8_0_accum_block_avx2(row + b, qy, dy, ones16, acc0);
        }
    }

    return hsum_f32_8(_mm256_add_ps(acc0, acc1));
}

void row_dot_q8_0_q8_0_2rows_avx2(
        const block_q8_0 *row0,
        const block_q8_0 *row1,
        const block_q8_0 *xq8,
        int nblk,
        float *out0,
        float *out1) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0_0 = _mm256_setzero_ps();
    __m256 acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        _mm_prefetch((const char *)(row0 + b + 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(row1 + b + 4), _MM_HINT_T0);

        const float dy = h2f_c(xq8[b].d);
        const __m256i qy = _mm256_loadu_si256((const __m256i *)xq8[b].qs);

        if (b & 1) {
            acc0_1 = q8_0_accum_block_avx2(row0 + b, qy, dy, ones16, acc0_1);
            acc1_1 = q8_0_accum_block_avx2(row1 + b, qy, dy, ones16, acc1_1);
        } else {
            acc0_0 = q8_0_accum_block_avx2(row0 + b, qy, dy, ones16, acc0_0);
            acc1_0 = q8_0_accum_block_avx2(row1 + b, qy, dy, ones16, acc1_0);
        }
    }

    *out0 = hsum_f32_8(_mm256_add_ps(acc0_0, acc0_1));
    *out1 = hsum_f32_8(_mm256_add_ps(acc1_0, acc1_1));
}

static inline void nvfp4_accum_block_avx2(
        const ink_block_nvfp4_t *blk,
        __m256i q8_01,
        __m256i q8_23,
        float dy0,
        float dy1,
        __m128i lut16,
        __m128i m0f,
        __m256i ones16,
        __m256 *acc0,
        __m256 *acc1) {
    const __m128i q4bits_01 = _mm_loadu_si128((const __m128i *)(blk->qs + 0));
    const __m128i q4bits_23 = _mm_loadu_si128((const __m128i *)(blk->qs + 16));

    const __m128i q4_01_lo = _mm_shuffle_epi8(lut16, _mm_and_si128(q4bits_01, m0f));
    const __m128i q4_01_hi = _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(q4bits_01, 4), m0f));
    const __m128i q4_23_lo = _mm_shuffle_epi8(lut16, _mm_and_si128(q4bits_23, m0f));
    const __m128i q4_23_hi = _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(q4bits_23, 4), m0f));

    // Reorder low/high nibbles so sub-blocks 0,2 occupy the lower 16 bytes and 1,3 occupy the upper 16 bytes.
    const __m256i q4_01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi64(q4_01_lo, q4_01_hi)),
        _mm_unpackhi_epi64(q4_01_lo, q4_01_hi), 1);
    const __m256i q4_23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi64(q4_23_lo, q4_23_hi)),
        _mm_unpackhi_epi64(q4_23_lo, q4_23_hi), 1);

    const __m256i p16_01 = _mm256_maddubs_epi16(_mm256_sign_epi8(q4_01, q4_01), _mm256_sign_epi8(q8_01, q4_01));
    const __m256i p32_01 = _mm256_madd_epi16(p16_01, ones16);
    const __m256i p16_23 = _mm256_maddubs_epi16(_mm256_sign_epi8(q4_23, q4_23), _mm256_sign_epi8(q8_23, q4_23));
    const __m256i p32_23 = _mm256_madd_epi16(p16_23, ones16);

    const float s0 = g_ue4m3_lut[blk->d[0]] * dy0;
    const float s1 = g_ue4m3_lut[blk->d[1]] * dy0;
    const float s2 = g_ue4m3_lut[blk->d[2]] * dy1;
    const float s3 = g_ue4m3_lut[blk->d[3]] * dy1;

    const __m256 scales01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(s0)), _mm_set1_ps(s1), 1);
    const __m256 scales23 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(s2)), _mm_set1_ps(s3), 1);

    *acc0 = _mm256_fmadd_ps(scales01, _mm256_cvtepi32_ps(p32_01), *acc0);
    *acc1 = _mm256_fmadd_ps(scales23, _mm256_cvtepi32_ps(p32_23), *acc1);
}

float row_dot_nvfp4_q8_0_avx2(const ink_block_nvfp4_t *row, const block_q8_0 *xq8, int nblk) {
    const __m128i lut16  = _mm_loadu_si128((const __m128i *)g_kvalues_fp4);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        const block_q8_0 *yq0 = xq8 + (size_t)2 * b + 0;
        const block_q8_0 *yq1 = xq8 + (size_t)2 * b + 1;
        const __m256i q8_01 = _mm256_loadu_si256((const __m256i *)yq0->qs);
        const __m256i q8_23 = _mm256_loadu_si256((const __m256i *)yq1->qs);
        nvfp4_accum_block_avx2(
            row + b, q8_01, q8_23, h2f_c(yq0->d), h2f_c(yq1->d),
            lut16, m0f, ones16, &acc0, &acc1);
    }

    return hsum_f32_8(_mm256_add_ps(acc0, acc1));
}

void row_dot_nvfp4_q8_0_2rows_avx2(
        const ink_block_nvfp4_t *row0,
        const ink_block_nvfp4_t *row1,
        const block_q8_0 *xq8,
        int nblk,
        float *out0,
        float *out1) {
    const __m128i lut16  = _mm_loadu_si128((const __m128i *)g_kvalues_fp4);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0_0 = _mm256_setzero_ps();
    __m256 acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        _mm_prefetch((const char *)(row0 + b + 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(row1 + b + 4), _MM_HINT_T0);

        const block_q8_0 *yq0 = xq8 + (size_t)2 * b + 0;
        const block_q8_0 *yq1 = xq8 + (size_t)2 * b + 1;
        const __m256i q8_01 = _mm256_loadu_si256((const __m256i *)yq0->qs);
        const __m256i q8_23 = _mm256_loadu_si256((const __m256i *)yq1->qs);
        const float dy0 = h2f_c(yq0->d);
        const float dy1 = h2f_c(yq1->d);

        nvfp4_accum_block_avx2(row0 + b, q8_01, q8_23, dy0, dy1, lut16, m0f, ones16, &acc0_0, &acc0_1);
        nvfp4_accum_block_avx2(row1 + b, q8_01, q8_23, dy0, dy1, lut16, m0f, ones16, &acc1_0, &acc1_1);
    }

    *out0 = hsum_f32_8(_mm256_add_ps(acc0_0, acc0_1));
    *out1 = hsum_f32_8(_mm256_add_ps(acc1_0, acc1_1));
}

static inline float eval_row_dot(
        ggml_type_t type,
        int exact,
        const void *row,
        const float *x,
        const block_q8_0 *xq8,
        int nblk) {
    if (type == (ggml_type_t)INK_GGML_TYPE_NVFP4) {
        return exact ? row_dot_nvfp4_scalar((const ink_block_nvfp4_t *)row, x, nblk)
                     : row_dot_nvfp4_q8_0_avx2((const ink_block_nvfp4_t *)row, xq8, nblk);
    }
    return exact ? row_dot_q8_0_scalar((const block_q8_0 *)row, x, nblk)
                 : row_dot_q8_0_q8_0_avx2((const block_q8_0 *)row, xq8, nblk);
}

static inline void eval_row_dot_2rows(
        ggml_type_t type,
        const void *row0,
        const void *row1,
        const block_q8_0 *xq8,
        int nblk,
        float *out0,
        float *out1) {
    if (type == (ggml_type_t)INK_GGML_TYPE_NVFP4) {
        row_dot_nvfp4_q8_0_2rows_avx2(
            (const ink_block_nvfp4_t *)row0,
            (const ink_block_nvfp4_t *)row1,
            xq8, nblk, out0, out1);
    } else {
        row_dot_q8_0_q8_0_2rows_avx2(
            (const block_q8_0 *)row0,
            (const block_q8_0 *)row1,
            xq8, nblk, out0, out1);
    }
}

static inline float eval_situ(float g, float u, float beta, float lbeta) {
    const float sig_g = 1.0f / (1.0f + expf(-g));
    const float act_g = (beta > 0.0f) ? (beta * tanhf(g / beta) * sig_g) : (g * sig_g);
    const float act_u = (lbeta > 0.0f) ? (lbeta * tanhf(u / lbeta)) : u;
    return act_g * act_u;
}

// ---------------------------------------------------------------------------
// Persistent worker thread pool (same spin-then-condvar design as qwen_cpu_expert)
// ---------------------------------------------------------------------------

#define INK_CHUNK_ROWS 32
#define INK_EVAL_BATCH 16

enum {
    INK_JOB_GATE_UP_SITU = 0,
    INK_JOB_DOWN         = 1
};

typedef struct {
    int kind;
    ggml_type_t exps_type;
    int exact;
    int nblk;
    int rows;
    size_t row_bytes;
    const char *w_gate;
    const char *w_up;
    const float *x;
    const block_q8_0 *xq8;
    float *dst;
    block_q8_0 *dst_q8;
    float scale_gu;
    float situ_beta;
    float situ_linear_beta;
    int first_task;
} ink_cjob_t;

typedef struct {
    ink_cjob_t jobs[INK_EVAL_BATCH];
    int njobs;
} ink_cdesc_t;

typedef struct {
    pthread_t *th;
    int nth;
    ink_cdesc_t desc[2];
    int par;
    atomic_uint_fast64_t ctl;
    atomic_int done;
    atomic_int quit;
    atomic_int sleepers;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    long spin_ns;
} ink_cpool_t;

static void run_task(const ink_cdesc_t *d, int t) {
    int j = d->njobs - 1;
    while (j > 0 && d->jobs[j].first_task > t) --j;
    const ink_cjob_t *jb = &d->jobs[j];
    const int r0 = (t - jb->first_task) * INK_CHUNK_ROWS;
    int r1 = r0 + INK_CHUNK_ROWS;
    if (r1 > jb->rows) r1 = jb->rows;

    if (jb->kind == INK_JOB_GATE_UP_SITU) {
        const float scale_gu = jb->scale_gu;
        const float beta = jb->situ_beta;
        const float lbeta = jb->situ_linear_beta;
        int r = r0;
        if (!jb->exact) {
            for (; r + 1 < r1; r += 2) {
                const void *g_row0 = jb->w_gate + (size_t)r * jb->row_bytes;
                const void *g_row1 = (const char *)g_row0 + jb->row_bytes;
                const void *u_row0 = jb->w_up   + (size_t)r * jb->row_bytes;
                const void *u_row1 = (const char *)u_row0 + jb->row_bytes;
                float gd0, gd1, ud0, ud1;
                eval_row_dot_2rows(jb->exps_type, g_row0, g_row1, jb->xq8, jb->nblk, &gd0, &gd1);
                eval_row_dot_2rows(jb->exps_type, u_row0, u_row1, jb->xq8, jb->nblk, &ud0, &ud1);
                jb->dst[r + 0] = eval_situ(gd0 * scale_gu, ud0 * scale_gu, beta, lbeta);
                jb->dst[r + 1] = eval_situ(gd1 * scale_gu, ud1 * scale_gu, beta, lbeta);
            }
        }
        for (; r < r1; ++r) {
            const void *g_row = jb->w_gate + (size_t)r * jb->row_bytes;
            const void *u_row = jb->w_up   + (size_t)r * jb->row_bytes;
            const float gd = eval_row_dot(jb->exps_type, jb->exact, g_row, jb->x, jb->xq8, jb->nblk);
            const float ud = eval_row_dot(jb->exps_type, jb->exact, u_row, jb->x, jb->xq8, jb->nblk);
            jb->dst[r] = eval_situ(gd * scale_gu, ud * scale_gu, beta, lbeta);
        }
        if (!jb->exact && jb->dst_q8 && ((r1 - r0) % QK8_0) == 0) {
            quantize_row_q8_0_avx2(jb->dst + r0, jb->dst_q8 + (r0 / QK8_0), r1 - r0);
        }
    } else {
        int r = r0;
        if (!jb->exact) {
            for (; r + 1 < r1; r += 2) {
                const void *d_row0 = jb->w_gate + (size_t)r * jb->row_bytes;
                const void *d_row1 = (const char *)d_row0 + jb->row_bytes;
                eval_row_dot_2rows(jb->exps_type, d_row0, d_row1, jb->xq8, jb->nblk, &jb->dst[r], &jb->dst[r + 1]);
            }
        }
        for (; r < r1; ++r) {
            const void *d_row = jb->w_gate + (size_t)r * jb->row_bytes;
            jb->dst[r] = eval_row_dot(jb->exps_type, jb->exact, d_row, jb->x, jb->xq8, jb->nblk);
        }
    }
}

static int drain(ink_cpool_t *p) {
    int n = 0;
    for (;;) {
        uint64_t v = atomic_load_explicit(&p->ctl, memory_order_acquire);
        uint32_t idx = (uint32_t)(v & 0xffffffffu);
        uint32_t nt  = (uint32_t)((v >> 32) & 0xffffu);
        if (idx >= nt) return n;
        v = atomic_fetch_add_explicit(&p->ctl, 1, memory_order_acq_rel);
        idx = (uint32_t)(v & 0xffffffffu);
        nt  = (uint32_t)((v >> 32) & 0xffffu);
        if (idx >= nt) continue;
        run_task(&p->desc[(v >> 48) & 1], (int)idx);
        atomic_fetch_add_explicit(&p->done, 1, memory_order_acq_rel);
        ++n;
    }
}

static long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000L + ts.tv_nsec;
}

static void *pool_worker(void *arg) {
    ink_cpool_t *p = (ink_cpool_t *)arg;
    long idle_since = now_ns();
    unsigned spins = 0;
    for (;;) {
        if (atomic_load(&p->quit)) break;
        if (drain(p) > 0) {
            idle_since = now_ns();
            spins = 0;
            continue;
        }
        _mm_pause();
        if ((++spins & 255u) != 0) continue;
        if (now_ns() - idle_since < p->spin_ns) continue;
        pthread_mutex_lock(&p->mu);
        atomic_fetch_add(&p->sleepers, 1);
        for (;;) {
            uint64_t v = atomic_load(&p->ctl);
            if (atomic_load(&p->quit) ||
                (uint32_t)(v & 0xffffffffu) < (uint32_t)((v >> 32) & 0xffffu)) {
                break;
            }
            pthread_cond_wait(&p->cv, &p->mu);
        }
        atomic_fetch_sub(&p->sleepers, 1);
        pthread_mutex_unlock(&p->mu);
        idle_since = now_ns();
    }
    return NULL;
}

static ink_cpool_t *pool_create(int nthreads) {
    ink_cpool_t *p = (ink_cpool_t *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    const char *e = getenv("TUFF_CPU_SPIN_US");
    p->spin_ns = (e && *e ? atol(e) : 2000) * 1000L;
    atomic_init(&p->ctl, 0);
    atomic_init(&p->done, 0);
    atomic_init(&p->quit, 0);
    atomic_init(&p->sleepers, 0);
    p->nth = nthreads > 1 ? nthreads - 1 : 0;
    p->th = (pthread_t *)calloc((size_t)p->nth + 1, sizeof(pthread_t));
    if (!p->th) {
        pthread_mutex_destroy(&p->mu);
        pthread_cond_destroy(&p->cv);
        free(p);
        return NULL;
    }
    int started = 0;
    for (int i = 0; i < p->nth; ++i) {
        if (pthread_create(&p->th[started], NULL, pool_worker, p) == 0) {
            started++;
        }
    }
    p->nth = started;
    return p;
}

static void pool_free(ink_cpool_t *p) {
    if (!p) return;
    atomic_store(&p->quit, 1);
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->nth; ++i) {
        pthread_join(p->th[i], NULL);
    }
    free(p->th);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv);
    free(p);
}

static void pool_run(ink_cpool_t *p, const ink_cjob_t *jobs, int njobs) {
    if (njobs <= 0) return;
    ink_cdesc_t *d = &p->desc[p->par ^ 1];
    int nt = 0;
    for (int j = 0; j < njobs; ++j) {
        d->jobs[j] = jobs[j];
        d->jobs[j].first_task = nt;
        nt += (jobs[j].rows + INK_CHUNK_ROWS - 1) / INK_CHUNK_ROWS;
    }
    d->njobs = njobs;
    if (nt == 0) return;
    p->par ^= 1;
    atomic_store(&p->done, 0);
    atomic_store_explicit(&p->ctl, ((uint64_t)p->par << 48) | ((uint64_t)nt << 32), memory_order_seq_cst);
    if (atomic_load(&p->sleepers) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
    drain(p);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < nt) {
        _mm_pause();
    }
}

// ---------------------------------------------------------------------------
// Public CPU expert pool API
// ---------------------------------------------------------------------------

struct inkling2_cpu_expert {
    ink_cpool_t *pool;
    int nthreads;
    int cap_dim;
    int cap_ffn;
    float *act_buf;       // [INK_EVAL_BATCH * cap_ffn]
    float *down_buf;      // [INK_EVAL_BATCH * cap_dim]
    block_q8_0 *xq8_buf;  // [cap_dim / QK8_0]
    block_q8_0 *act_q8_buf; // [INK_EVAL_BATCH * (cap_ffn / QK8_0)]
};

static void *alloc_aligned_bytes(size_t bytes) {
    if (bytes == 0) bytes = 64;
    bytes = (bytes + 63u) & ~(size_t)63u;
    void *ptr = aligned_alloc(64, bytes);
    if (ptr) memset(ptr, 0, bytes);
    return ptr;
}

static float *alloc_aligned_floats(size_t count) {
    return (float *)alloc_aligned_bytes(count * sizeof(float));
}

inkling2_cpu_expert_t *inkling2_cpu_expert_create(int nthreads, int dim, int ffn_dim) {
    ensure_ue4m3_lut();

    if (nthreads <= 0) {
        const char *e = getenv("TUFF_CPU_THREADS");
        nthreads = (e && *e) ? atoi(e) : 7;
    }
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;

    inkling2_cpu_expert_t *ce = (inkling2_cpu_expert_t *)calloc(1, sizeof(*ce));
    if (!ce) return NULL;

    ce->cap_dim = dim > 0 ? dim : 1;
    ce->cap_ffn = ffn_dim > 0 ? ffn_dim : 1;
    const size_t nblk_dim = (size_t)(ce->cap_dim + QK8_0 - 1) / QK8_0;
    const size_t nblk_ffn = (size_t)(ce->cap_ffn + QK8_0 - 1) / QK8_0;
    ce->act_buf    = alloc_aligned_floats((size_t)INK_EVAL_BATCH * (size_t)ce->cap_ffn);
    ce->down_buf   = alloc_aligned_floats((size_t)INK_EVAL_BATCH * (size_t)ce->cap_dim);
    ce->xq8_buf    = (block_q8_0 *)alloc_aligned_bytes(nblk_dim * sizeof(block_q8_0));
    ce->act_q8_buf = (block_q8_0 *)alloc_aligned_bytes((size_t)INK_EVAL_BATCH * nblk_ffn * sizeof(block_q8_0));
    if (!ce->act_buf || !ce->down_buf || !ce->xq8_buf || !ce->act_q8_buf) {
        inkling2_cpu_expert_free(ce);
        return NULL;
    }

    ce->pool = pool_create(nthreads);
    if (!ce->pool) {
        inkling2_cpu_expert_free(ce);
        return NULL;
    }
    ce->nthreads = ce->pool->nth + 1;
    return ce;
}

void inkling2_cpu_expert_free(inkling2_cpu_expert_t *ce) {
    if (!ce) return;
    pool_free(ce->pool);
    free(ce->act_buf);
    free(ce->down_buf);
    free(ce->xq8_buf);
    free(ce->act_q8_buf);
    free(ce);
}

int inkling2_cpu_expert_threads(const inkling2_cpu_expert_t *ce) {
    return ce ? ce->nthreads : 0;
}

void inkling2_cpu_expert_eval(
    inkling2_cpu_expert_t *ce,
    ggml_type_t            exps_type,
    int                    dim,
    int                    ffn_dim,
    float                  situ_beta,
    float                  situ_linear_beta,
    const float           *x_host,
    int                    n_miss,
    const void *const     *miss_gu,
    const void *const     *miss_down,
    const float           *miss_scale_gu,
    const float           *miss_scale_down,
    const float           *miss_weight,
    float                 *out_host) {
    if (dim <= 0 || !out_host) return;
    memset(out_host, 0, (size_t)dim * sizeof(float));
    if (!ce || n_miss <= 0 || ffn_dim <= 0 || !x_host) return;

    ensure_ue4m3_lut();

    const int is_nvfp4 = (exps_type == (ggml_type_t)INK_GGML_TYPE_NVFP4);
    const int is_q8_0  = (exps_type == GGML_TYPE_Q8_0);
    if (!is_nvfp4 && !is_q8_0) {
        fprintf(stderr, "inkling2_cpu_expert_eval: unsupported exps_type=%d\n", (int)exps_type);
        return;
    }

    const int blk_elems = is_nvfp4 ? INK_QK_NVFP4 : QK8_0;
    const size_t blk_bytes = is_nvfp4 ? sizeof(ink_block_nvfp4_t) : sizeof(block_q8_0);
    assert((dim % blk_elems) == 0 && (ffn_dim % blk_elems) == 0);

    // Grow scratch buffers only if caller passes dims larger than create() capacity.
    if (__builtin_expect(ffn_dim > ce->cap_ffn, 0)) {
        float *nb = alloc_aligned_floats((size_t)INK_EVAL_BATCH * (size_t)ffn_dim);
        block_q8_0 *nq = (block_q8_0 *)alloc_aligned_bytes(
            (size_t)INK_EVAL_BATCH * (size_t)(ffn_dim / QK8_0) * sizeof(block_q8_0));
        if (!nb || !nq) {
            free(nb);
            free(nq);
            return;
        }
        free(ce->act_buf);
        free(ce->act_q8_buf);
        ce->act_buf = nb;
        ce->act_q8_buf = nq;
        ce->cap_ffn = ffn_dim;
    }
    if (__builtin_expect(dim > ce->cap_dim, 0)) {
        float *nb = alloc_aligned_floats((size_t)INK_EVAL_BATCH * (size_t)dim);
        block_q8_0 *nq = (block_q8_0 *)alloc_aligned_bytes(
            (size_t)(dim / QK8_0) * sizeof(block_q8_0));
        if (!nb || !nq) {
            free(nb);
            free(nq);
            return;
        }
        free(ce->down_buf);
        free(ce->xq8_buf);
        ce->down_buf = nb;
        ce->xq8_buf = nq;
        ce->cap_dim = dim;
    }

    const int exact = tuff_exact();
    const int nblk_in = dim / blk_elems;
    const int nblk_dn = ffn_dim / blk_elems;
    const size_t gu_row_bytes = (size_t)nblk_in * blk_bytes;
    const size_t dn_row_bytes = (size_t)nblk_dn * blk_bytes;
    const size_t nq8_ffn = (size_t)(ffn_dim / QK8_0);

    if (!exact) {
        quantize_row_q8_0_avx2(x_host, ce->xq8_buf, dim);
    }

    ink_cjob_t jobs[INK_EVAL_BATCH];

    for (int base = 0; base < n_miss; base += INK_EVAL_BATCH) {
        int batch_n = n_miss - base;
        if (batch_n > INK_EVAL_BATCH) batch_n = INK_EVAL_BATCH;

        // Phase 1: Gate + Up matvec + SiTU activation -> act_buf[k * ffn_dim] (+ Q8_0 quantize in-place per chunk)
        for (int k = 0; k < batch_n; ++k) {
            const int ek = base + k;
            const char *gu = (const char *)miss_gu[ek];
            jobs[k].kind             = INK_JOB_GATE_UP_SITU;
            jobs[k].exps_type        = exps_type;
            jobs[k].exact            = exact;
            jobs[k].nblk             = nblk_in;
            jobs[k].rows             = ffn_dim;
            jobs[k].row_bytes        = gu_row_bytes;
            jobs[k].w_gate           = gu;
            jobs[k].w_up             = gu + (size_t)ffn_dim * gu_row_bytes;
            jobs[k].x                = x_host;
            jobs[k].xq8              = exact ? NULL : ce->xq8_buf;
            jobs[k].dst              = ce->act_buf + (size_t)k * (size_t)ffn_dim;
            jobs[k].dst_q8           = exact ? NULL : (ce->act_q8_buf + (size_t)k * nq8_ffn);
            jobs[k].scale_gu         = miss_scale_gu ? miss_scale_gu[ek] : 1.0f;
            jobs[k].situ_beta        = situ_beta;
            jobs[k].situ_linear_beta = situ_linear_beta;
            jobs[k].first_task       = 0;
        }
        pool_run(ce->pool, jobs, batch_n);

        // Phase 2: Down matvec -> down_buf[k * dim]
        for (int k = 0; k < batch_n; ++k) {
            const int ek = base + k;
            jobs[k].kind             = INK_JOB_DOWN;
            jobs[k].exps_type        = exps_type;
            jobs[k].exact            = exact;
            jobs[k].nblk             = nblk_dn;
            jobs[k].rows             = dim;
            jobs[k].row_bytes        = dn_row_bytes;
            jobs[k].w_gate           = (const char *)miss_down[ek];
            jobs[k].w_up             = NULL;
            jobs[k].x                = ce->act_buf + (size_t)k * (size_t)ffn_dim;
            jobs[k].xq8              = exact ? NULL : (ce->act_q8_buf + (size_t)k * nq8_ffn);
            jobs[k].dst              = ce->down_buf + (size_t)k * (size_t)dim;
            jobs[k].dst_q8           = NULL;
            jobs[k].scale_gu         = 1.0f;
            jobs[k].situ_beta        = 0.0f;
            jobs[k].situ_linear_beta = 0.0f;
            jobs[k].first_task       = 0;
        }
        pool_run(ce->pool, jobs, batch_n);

        // Phase 3: Weighted sum into out_host
        for (int k = 0; k < batch_n; ++k) {
            const int ek = base + k;
            const float scale_down = miss_scale_down ? miss_scale_down[ek] : 1.0f;
            const float weight     = miss_weight ? miss_weight[ek] : 1.0f;
            const float *dn        = ce->down_buf + (size_t)k * (size_t)dim;
            for (int r = 0; r < dim; ++r) {
                out_host[r] += weight * (dn[r] * scale_down);
            }
        }
    }
}
