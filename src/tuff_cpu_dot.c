// Shared AVX2 CPU dot / quantize kernels for the MoE expert-miss paths (qwen35moe, LFM2.5, Inkling2).
// Built with -ffp-contract=off (CMake): the Q4_K/Q6_K kernels must match the GPU float op sequence bit for bit
// (see lfm25_cpu_expert.c for the contract); the Inkling2 kernels were validated at the same setting.
#include "tuff_cpu_dot.h"
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef tuff_q8_1_t q8blk;


static inline int tuff_cpu_nta_enabled(void) {
    static atomic_int v = -1;
    int cur = atomic_load_explicit(&v, memory_order_relaxed);
    if (cur < 0) {
        const char *e = getenv("TUFF_CPU_NTA");
        cur = (e && e[0] == '0') ? 0 : 1;
        atomic_store_explicit(&v, cur, memory_order_relaxed);
    }
    return cur;
}
static inline float reduce_tail16(const float *s) {
    __m128 r0 = _mm_loadu_ps(s), r1 = _mm_loadu_ps(s + 4), r2 = _mm_loadu_ps(s + 8), r3 = _mm_loadu_ps(s + 12);
    __m128 t0 = _mm_add_ps(r0, r2), t1 = _mm_add_ps(r1, r3);      // mask 8
    __m128 u = _mm_add_ps(t0, t1);                                // mask 4
    __m128 v = _mm_add_ps(u, _mm_shuffle_ps(u, u, _MM_SHUFFLE(1, 0, 3, 2)));   // mask 2
    return _mm_cvtss_f32(v) + _mm_cvtss_f32(_mm_shuffle_ps(v, v, 1));          // mask 1
}

static float row_dot_q4k_avx2(const block_q4_K *rw, const q8blk *y, int nblk) {
    __m128 acc[2][4];
    for (int h = 0; h < 2; ++h) for (int g = 0; g < 4; ++g) acc[h][g] = _mm_setzero_ps();
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128 negz = _mm_set1_ps(-0.0f);
    const int nta = tuff_cpu_nta_enabled();
    for (int kbx = 0; kbx < nblk; ++kbx) {
        const block_q4_K *b = rw + kbx;
        if (nta && kbx + 4 < nblk) _mm_prefetch((const char *)(b + 4), _MM_HINT_NTA);
        const q8blk *yb = y + kbx * 8;
        const int h = kbx & 1;
        uint16_t scales[6];
        memcpy(scales, b->scales, 12);
        const __m128 dv = _mm_set1_ps(h2f_c(b->d)), dminv = _mm_set1_ps(h2f_c(b->dmin));
        for (int g = 0; g < 4; ++g) {
            uint16_t aux[2];
            if (g < 2) {
                aux[0] = scales[g + 0] & 0x3f3f;
                aux[1] = scales[g + 2] & 0x3f3f;
            } else {
                aux[0] = ((scales[g + 2] >> 0) & 0x0f0f) | ((scales[g - 2] & 0xc0c0) >> 2);
                aux[1] = ((scales[g + 2] >> 4) & 0x0f0f) | ((scales[g - 0] & 0xc0c0) >> 2);
            }
            const uint8_t *sc = (const uint8_t *)aux;
            const uint8_t *m = sc + 2;
            const __m256i qs = _mm256_loadu_si256((const __m256i *)(b->qs + 32 * g));
            const __m256i lo = _mm256_and_si256(qs, m0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qs, 4), m0f);
            const __m256i y0 = _mm256_loadu_si256((const __m256i *)yb[2 * g].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *)yb[2 * g + 1].qs);
            const __m256i p10 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, y0), ones16);
            const __m256i p11 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, y1), ones16);
            const __m256i p20 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y0), ones16);
            const __m256i p21 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y1), ones16);
            const __m128i dot1_0 = _mm_add_epi32(_mm256_castsi256_si128(p10), _mm256_extracti128_si256(p10, 1));
            const __m128i dot1_1 = _mm_add_epi32(_mm256_castsi256_si128(p11), _mm256_extracti128_si256(p11, 1));
            const __m128i dot2_0 = _mm_add_epi32(_mm256_castsi256_si128(p20), _mm256_extracti128_si256(p20, 1));
            const __m128i dot2_1 = _mm_add_epi32(_mm256_castsi256_si128(p21), _mm256_extracti128_si256(p21, 1));
            const __m128 d8_0 = _mm_set1_ps(h2f_c(yb[2 * g].d)), d8_1 = _mm_set1_ps(h2f_c(yb[2 * g + 1].d));
            __m128 sumf_d = _mm_fmadd_ps(d8_0, _mm_cvtepi32_ps(_mm_mullo_epi32(dot1_0, _mm_set1_epi32(sc[0]))), _mm_setzero_ps());
            sumf_d = _mm_fmadd_ps(d8_1, _mm_cvtepi32_ps(_mm_mullo_epi32(dot1_1, _mm_set1_epi32(sc[1]))), sumf_d);
            __m128 sumf_m = _mm_fmadd_ps(d8_0, _mm_cvtepi32_ps(_mm_mullo_epi32(dot2_0, _mm_set1_epi32(m[0]))), _mm_setzero_ps());
            sumf_m = _mm_fmadd_ps(d8_1, _mm_cvtepi32_ps(_mm_mullo_epi32(dot2_1, _mm_set1_epi32(m[1]))), sumf_m);
            const __m128 negprod = _mm_xor_ps(_mm_mul_ps(sumf_m, dminv), negz);
            const __m128 res = _mm_fmadd_ps(sumf_d, dv, negprod);
            acc[h][g] = _mm_add_ps(acc[h][g], res);
        }
    }
    float s[16];
    for (int g = 0; g < 4; ++g) _mm_storeu_ps(s + 4 * g, _mm_add_ps(acc[0][g], acc[1][g]));   // mask 16
    return reduce_tail16(s);
}

static float row_dot_q6k_avx2(const block_q6_K *rw, const q8blk *y, int nblk) {
    __m256 acc[4];
    for (int i = 0; i < 4; ++i) acc[i] = _mm256_setzero_ps();
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int nta = tuff_cpu_nta_enabled();
    for (int kbx = 0; kbx < nblk; ++kbx) {
        const block_q6_K *b = rw + kbx;
        if (nta && kbx + 4 < nblk) _mm_prefetch((const char *)(b + 4), _MM_HINT_NTA);
        const q8blk *yb = y + kbx * 8;
        const __m256 dv = _mm256_set1_ps(h2f_c(b->d));
        for (int h = 0; h < 2; ++h) {
            const __m256i A = _mm256_loadu_si256((const __m256i *)(b->ql + 64 * h));
            const __m256i B = _mm256_loadu_si256((const __m256i *)(b->ql + 64 * h + 32));
            const __m256i H = _mm256_loadu_si256((const __m256i *)(b->qh + 32 * h));
            __m256 sumf[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
            for (int i = 0; i < 2; ++i) {
                const __m256i nA = i ? _mm256_and_si256(_mm256_srli_epi16(A, 4), m0f) : _mm256_and_si256(A, m0f);
                const __m256i nB = i ? _mm256_and_si256(_mm256_srli_epi16(B, 4), m0f) : _mm256_and_si256(B, m0f);
                const __m256i hA = _mm256_slli_epi16(_mm256_and_si256(i ? _mm256_srli_epi16(H, 4) : H, m03), 4);
                const __m256i hB = _mm256_slli_epi16(_mm256_and_si256(i ? _mm256_srli_epi16(H, 6) : _mm256_srli_epi16(H, 2), m03), 4);
                const __m256i vuA = _mm256_or_si256(nA, hA), vuB = _mm256_or_si256(nB, hB);
                for (int part = 0; part < 2; ++part) {
                    const q8blk *yq = yb + 4 * h + 2 * i + part;
                    const __m256i yv = _mm256_loadu_si256((const __m256i *)yq->qs);
                    const __m256i vu = part ? vuB : vuA;
                    const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(vu, yv), ones16);
                    const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, yv), ones16);
                    const __m256i dot = _mm256_sub_epi32(s1, _mm256_slli_epi32(s2, 5));
                    const int8_t *sp = b->scales + 8 * h + 4 * i + 2 * part;
                    const __m128i sc_lo = _mm_set1_epi32(sp[0]), sc_hi = _mm_set1_epi32(sp[1]);
                    const __m256i sc = _mm256_inserti128_si256(_mm256_castsi128_si256(sc_lo), sc_hi, 1);
                    const __m256 x = _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot, sc));
                    sumf[part] = _mm256_fmadd_ps(_mm256_set1_ps(h2f_c(yq->d)), x, sumf[part]);
                }
            }
            for (int part = 0; part < 2; ++part)
                acc[2 * h + part] = _mm256_fmadd_ps(dv, sumf[part], acc[2 * h + part]);
        }
    }
    float s[16];
    _mm256_storeu_ps(s, _mm256_add_ps(acc[0], acc[2]));        // mask 16
    _mm256_storeu_ps(s + 8, _mm256_add_ps(acc[1], acc[3]));
    return reduce_tail16(s);
}

float tuff_row_dot_q4k_q8_1(int type, const void *row, const q8blk *y, int nblk) {
    return type == GGML_TYPE_Q4_K ? row_dot_q4k_avx2((const block_q4_K *)row, y, nblk)
                                  : row_dot_q6k_avx2((const block_q6_K *)row, y, nblk);
}

static int g_cpu_nta = 1;
static pthread_once_t g_cpu_nta_once = PTHREAD_ONCE_INIT;

static void init_cpu_nta_impl(void) {
    const char *e = getenv("INKLING2_CPU_NTA");
    if (e && *e) {
        g_cpu_nta = (atoi(e) != 0) ? 1 : 0;
    } else {
        g_cpu_nta = 1;
    }
}

int cpu_nta_enabled(void) {
    pthread_once(&g_cpu_nta_once, init_cpu_nta_impl);
    return g_cpu_nta;
}

const int8_t g_kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

float g_ue4m3_lut[256];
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

void ensure_ue4m3_lut(void) {
    pthread_once(&g_ue4m3_lut_once, init_ue4m3_lut_impl);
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
    const int use_nta = cpu_nta_enabled();
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
        }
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
    const int use_nta = cpu_nta_enabled();
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0_0 = _mm256_setzero_ps();
    __m256 acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row0 + b + 4), _MM_HINT_NTA);
            _mm_prefetch((const char *)(row1 + b + 4), _MM_HINT_NTA);
        }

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

static inline __m256 q8_0_accum_preloaded_avx2(
        __m256i qx,
        __m256i ax,
        float dx,
        const block_q8_0 *yblk,
        __m256i ones16,
        __m256 acc) {
    const __m256  d   = _mm256_set1_ps(dx * h2f_c(yblk->d));
    const __m256i qy  = _mm256_loadu_si256((const __m256i *)yblk->qs);
    const __m256i sy  = _mm256_sign_epi8(qy, qx);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i p32 = _mm256_madd_epi16(p16, ones16);
    const __m256  q   = _mm256_cvtepi32_ps(p32);
    return _mm256_fmadd_ps(d, q, acc);
}

static void row_dot_q8_0_q8_0_2cols_avx2(
        const block_q8_0 *row,
        const block_q8_0 *const *xq8_ptrs,
        int nblk,
        float *outs) {
    const int use_nta = cpu_nta_enabled();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const block_q8_0 *x0 = xq8_ptrs[0];
    const block_q8_0 *x1 = xq8_ptrs[1];
    __m256 acc0_0 = _mm256_setzero_ps(), acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps(), acc1_1 = _mm256_setzero_ps();

    for (int b = 0; b + 1 < nblk; b += 2) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
            if (b + 5 < nblk) {
                _mm_prefetch((const char *)(row + b + 5), _MM_HINT_NTA);
            }
        }
        {
            const float   dx = h2f_c(row[b].d);
            const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b].qs);
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            acc0_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b, ones16, acc0_0);
            acc1_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b, ones16, acc1_0);
        }
        {
            const float   dx = h2f_c(row[b + 1].d);
            const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b + 1].qs);
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            acc0_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b + 1, ones16, acc0_1);
            acc1_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b + 1, ones16, acc1_1);
        }
    }
    if (nblk & 1) {
        const int b = nblk - 1;
        const float   dx = h2f_c(row[b].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        acc0_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b, ones16, acc0_0);
        acc1_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b, ones16, acc1_0);
    }

    outs[0] = hsum_f32_8(_mm256_add_ps(acc0_0, acc0_1));
    outs[1] = hsum_f32_8(_mm256_add_ps(acc1_0, acc1_1));
}

static void row_dot_q8_0_q8_0_3cols_avx2(
        const block_q8_0 *row,
        const block_q8_0 *const *xq8_ptrs,
        int nblk,
        float *outs) {
    const int use_nta = cpu_nta_enabled();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const block_q8_0 *x0 = xq8_ptrs[0];
    const block_q8_0 *x1 = xq8_ptrs[1];
    const block_q8_0 *x2 = xq8_ptrs[2];
    __m256 acc0_0 = _mm256_setzero_ps(), acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps(), acc1_1 = _mm256_setzero_ps();
    __m256 acc2_0 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps();

    for (int b = 0; b + 1 < nblk; b += 2) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
            if (b + 5 < nblk) {
                _mm_prefetch((const char *)(row + b + 5), _MM_HINT_NTA);
            }
        }
        {
            const float   dx = h2f_c(row[b].d);
            const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b].qs);
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            acc0_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b, ones16, acc0_0);
            acc1_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b, ones16, acc1_0);
            acc2_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x2 + b, ones16, acc2_0);
        }
        {
            const float   dx = h2f_c(row[b + 1].d);
            const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b + 1].qs);
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            acc0_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b + 1, ones16, acc0_1);
            acc1_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b + 1, ones16, acc1_1);
            acc2_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x2 + b + 1, ones16, acc2_1);
        }
    }
    if (nblk & 1) {
        const int b = nblk - 1;
        const float   dx = h2f_c(row[b].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        acc0_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b, ones16, acc0_0);
        acc1_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b, ones16, acc1_0);
        acc2_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x2 + b, ones16, acc2_0);
    }

    outs[0] = hsum_f32_8(_mm256_add_ps(acc0_0, acc0_1));
    outs[1] = hsum_f32_8(_mm256_add_ps(acc1_0, acc1_1));
    outs[2] = hsum_f32_8(_mm256_add_ps(acc2_0, acc2_1));
}

static void row_dot_q8_0_q8_0_4cols_avx2(
        const block_q8_0 *row,
        const block_q8_0 *const *xq8_ptrs,
        int nblk,
        float *outs) {
    const int use_nta = cpu_nta_enabled();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const block_q8_0 *x0 = xq8_ptrs[0];
    const block_q8_0 *x1 = xq8_ptrs[1];
    const block_q8_0 *x2 = xq8_ptrs[2];
    const block_q8_0 *x3 = xq8_ptrs[3];
    __m256 acc0_0 = _mm256_setzero_ps(), acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps(), acc1_1 = _mm256_setzero_ps();
    __m256 acc2_0 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps();
    __m256 acc3_0 = _mm256_setzero_ps(), acc3_1 = _mm256_setzero_ps();

    for (int b = 0; b + 1 < nblk; b += 2) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
            if (b + 5 < nblk) {
                _mm_prefetch((const char *)(row + b + 5), _MM_HINT_NTA);
            }
        }
        {
            const float   dx = h2f_c(row[b].d);
            const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b].qs);
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            acc0_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b, ones16, acc0_0);
            acc1_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b, ones16, acc1_0);
            acc2_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x2 + b, ones16, acc2_0);
            acc3_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x3 + b, ones16, acc3_0);
        }
        {
            const float   dx = h2f_c(row[b + 1].d);
            const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b + 1].qs);
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            acc0_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b + 1, ones16, acc0_1);
            acc1_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b + 1, ones16, acc1_1);
            acc2_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x2 + b + 1, ones16, acc2_1);
            acc3_1 = q8_0_accum_preloaded_avx2(qx, ax, dx, x3 + b + 1, ones16, acc3_1);
        }
    }
    if (nblk & 1) {
        const int b = nblk - 1;
        const float   dx = h2f_c(row[b].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i *)row[b].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        acc0_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x0 + b, ones16, acc0_0);
        acc1_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x1 + b, ones16, acc1_0);
        acc2_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x2 + b, ones16, acc2_0);
        acc3_0 = q8_0_accum_preloaded_avx2(qx, ax, dx, x3 + b, ones16, acc3_0);
    }

    outs[0] = hsum_f32_8(_mm256_add_ps(acc0_0, acc0_1));
    outs[1] = hsum_f32_8(_mm256_add_ps(acc1_0, acc1_1));
    outs[2] = hsum_f32_8(_mm256_add_ps(acc2_0, acc2_1));
    outs[3] = hsum_f32_8(_mm256_add_ps(acc3_0, acc3_1));
}

void row_dot_q8_0_q8_0_mcols_avx2(
        const block_q8_0 *row,
        const block_q8_0 *const *xq8_ptrs,
        int m,
        int nblk,
        float *outs) {
    for (int col_off = 0; col_off < m; col_off += 4) {
        int chunk = m - col_off;
        if (chunk > 4) chunk = 4;
        if (chunk == 4) {
            row_dot_q8_0_q8_0_4cols_avx2(row, xq8_ptrs + col_off, nblk, outs + col_off);
        } else if (chunk == 3) {
            row_dot_q8_0_q8_0_3cols_avx2(row, xq8_ptrs + col_off, nblk, outs + col_off);
        } else if (chunk == 2) {
            row_dot_q8_0_q8_0_2cols_avx2(row, xq8_ptrs + col_off, nblk, outs + col_off);
        } else {
            outs[col_off] = row_dot_q8_0_q8_0_avx2(row, xq8_ptrs[col_off], nblk);
        }
    }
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
    const int use_nta = cpu_nta_enabled();
    const __m128i lut16  = _mm_loadu_si128((const __m128i *)g_kvalues_fp4);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
        }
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
    const int use_nta = cpu_nta_enabled();
    const __m128i lut16  = _mm_loadu_si128((const __m128i *)g_kvalues_fp4);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0_0 = _mm256_setzero_ps();
    __m256 acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row0 + b + 4), _MM_HINT_NTA);
            _mm_prefetch((const char *)(row1 + b + 4), _MM_HINT_NTA);
        }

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

static inline __m256i nvfp4_unpack_16bytes_avx2(
        const uint8_t *qs16,
        __m128i lut16,
        __m128i m0f) {
    const __m128i q4bits = _mm_loadu_si128((const __m128i *)qs16);
    const __m128i lo = _mm_shuffle_epi8(lut16, _mm_and_si128(q4bits, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(q4bits, 4), m0f));
    return _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi64(lo, hi)),
        _mm_unpackhi_epi64(lo, hi), 1);
}

static inline __m256 nvfp4_d_pair(uint8_t d_lo, uint8_t d_hi) {
    return _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_set1_ps(g_ue4m3_lut[d_lo])),
        _mm_set1_ps(g_ue4m3_lut[d_hi]), 1);
}

static inline __m256 nvfp4_accum_half_avx2(
        __m256i q4,
        __m256i aq4,
        __m256 d_pair,
        const block_q8_0 *yq,
        __m256i ones16,
        __m256 acc) {
    const __m256i q8  = _mm256_loadu_si256((const __m256i *)yq->qs);
    const __m256i sy  = _mm256_sign_epi8(q8, q4);
    const __m256i p16 = _mm256_maddubs_epi16(aq4, sy);
    const __m256i p32 = _mm256_madd_epi16(p16, ones16);
    const __m256  qf  = _mm256_cvtepi32_ps(p32);
    const __m256  sc  = _mm256_mul_ps(d_pair, _mm256_set1_ps(h2f_c(yq->d)));
    return _mm256_fmadd_ps(sc, qf, acc);
}

static void row_dot_nvfp4_q8_0_2cols_avx2(
        const ink_block_nvfp4_t *row,
        const block_q8_0 *const *xq8_ptrs,
        int nblk,
        float *outs) {
    const int use_nta = cpu_nta_enabled();
    const __m128i lut16  = _mm_loadu_si128((const __m128i *)g_kvalues_fp4);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const block_q8_0 *x0 = xq8_ptrs[0];
    const block_q8_0 *x1 = xq8_ptrs[1];
    __m256 acc0_0 = _mm256_setzero_ps(), acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps(), acc1_1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
        }
        const ink_block_nvfp4_t *blk = row + b;
        const size_t yoff = (size_t)2 * (size_t)b;

        {
            const __m256i q4_01  = nvfp4_unpack_16bytes_avx2(blk->qs + 0, lut16, m0f);
            const __m256i aq4_01 = _mm256_sign_epi8(q4_01, q4_01);
            const __m256  d01    = nvfp4_d_pair(blk->d[0], blk->d[1]);
            acc0_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x0 + yoff + 0, ones16, acc0_0);
            acc1_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x1 + yoff + 0, ones16, acc1_0);
        }
        {
            const __m256i q4_23  = nvfp4_unpack_16bytes_avx2(blk->qs + 16, lut16, m0f);
            const __m256i aq4_23 = _mm256_sign_epi8(q4_23, q4_23);
            const __m256  d23    = nvfp4_d_pair(blk->d[2], blk->d[3]);
            acc0_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x0 + yoff + 1, ones16, acc0_1);
            acc1_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x1 + yoff + 1, ones16, acc1_1);
        }
    }

    outs[0] = hsum_f32_8(_mm256_add_ps(acc0_0, acc0_1));
    outs[1] = hsum_f32_8(_mm256_add_ps(acc1_0, acc1_1));
}

static void row_dot_nvfp4_q8_0_3cols_avx2(
        const ink_block_nvfp4_t *row,
        const block_q8_0 *const *xq8_ptrs,
        int nblk,
        float *outs) {
    const int use_nta = cpu_nta_enabled();
    const __m128i lut16  = _mm_loadu_si128((const __m128i *)g_kvalues_fp4);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const block_q8_0 *x0 = xq8_ptrs[0];
    const block_q8_0 *x1 = xq8_ptrs[1];
    const block_q8_0 *x2 = xq8_ptrs[2];
    __m256 acc0_0 = _mm256_setzero_ps(), acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps(), acc1_1 = _mm256_setzero_ps();
    __m256 acc2_0 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
        }
        const ink_block_nvfp4_t *blk = row + b;
        const size_t yoff = (size_t)2 * (size_t)b;

        {
            const __m256i q4_01  = nvfp4_unpack_16bytes_avx2(blk->qs + 0, lut16, m0f);
            const __m256i aq4_01 = _mm256_sign_epi8(q4_01, q4_01);
            const __m256  d01    = nvfp4_d_pair(blk->d[0], blk->d[1]);
            acc0_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x0 + yoff + 0, ones16, acc0_0);
            acc1_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x1 + yoff + 0, ones16, acc1_0);
            acc2_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x2 + yoff + 0, ones16, acc2_0);
        }
        {
            const __m256i q4_23  = nvfp4_unpack_16bytes_avx2(blk->qs + 16, lut16, m0f);
            const __m256i aq4_23 = _mm256_sign_epi8(q4_23, q4_23);
            const __m256  d23    = nvfp4_d_pair(blk->d[2], blk->d[3]);
            acc0_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x0 + yoff + 1, ones16, acc0_1);
            acc1_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x1 + yoff + 1, ones16, acc1_1);
            acc2_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x2 + yoff + 1, ones16, acc2_1);
        }
    }

    outs[0] = hsum_f32_8(_mm256_add_ps(acc0_0, acc0_1));
    outs[1] = hsum_f32_8(_mm256_add_ps(acc1_0, acc1_1));
    outs[2] = hsum_f32_8(_mm256_add_ps(acc2_0, acc2_1));
}

static void row_dot_nvfp4_q8_0_4cols_avx2(
        const ink_block_nvfp4_t *row,
        const block_q8_0 *const *xq8_ptrs,
        int nblk,
        float *outs) {
    const int use_nta = cpu_nta_enabled();
    const __m128i lut16  = _mm_loadu_si128((const __m128i *)g_kvalues_fp4);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const block_q8_0 *x0 = xq8_ptrs[0];
    const block_q8_0 *x1 = xq8_ptrs[1];
    const block_q8_0 *x2 = xq8_ptrs[2];
    const block_q8_0 *x3 = xq8_ptrs[3];
    __m256 acc0_0 = _mm256_setzero_ps(), acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps(), acc1_1 = _mm256_setzero_ps();
    __m256 acc2_0 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps();
    __m256 acc3_0 = _mm256_setzero_ps(), acc3_1 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; ++b) {
        if (use_nta && b + 4 < nblk) {
            _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
        }
        const ink_block_nvfp4_t *blk = row + b;
        const size_t yoff = (size_t)2 * (size_t)b;

        {
            const __m256i q4_01  = nvfp4_unpack_16bytes_avx2(blk->qs + 0, lut16, m0f);
            const __m256i aq4_01 = _mm256_sign_epi8(q4_01, q4_01);
            const __m256  d01    = nvfp4_d_pair(blk->d[0], blk->d[1]);
            acc0_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x0 + yoff + 0, ones16, acc0_0);
            acc1_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x1 + yoff + 0, ones16, acc1_0);
            acc2_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x2 + yoff + 0, ones16, acc2_0);
            acc3_0 = nvfp4_accum_half_avx2(q4_01, aq4_01, d01, x3 + yoff + 0, ones16, acc3_0);
        }
        {
            const __m256i q4_23  = nvfp4_unpack_16bytes_avx2(blk->qs + 16, lut16, m0f);
            const __m256i aq4_23 = _mm256_sign_epi8(q4_23, q4_23);
            const __m256  d23    = nvfp4_d_pair(blk->d[2], blk->d[3]);
            acc0_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x0 + yoff + 1, ones16, acc0_1);
            acc1_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x1 + yoff + 1, ones16, acc1_1);
            acc2_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x2 + yoff + 1, ones16, acc2_1);
            acc3_1 = nvfp4_accum_half_avx2(q4_23, aq4_23, d23, x3 + yoff + 1, ones16, acc3_1);
        }
    }

    outs[0] = hsum_f32_8(_mm256_add_ps(acc0_0, acc0_1));
    outs[1] = hsum_f32_8(_mm256_add_ps(acc1_0, acc1_1));
    outs[2] = hsum_f32_8(_mm256_add_ps(acc2_0, acc2_1));
    outs[3] = hsum_f32_8(_mm256_add_ps(acc3_0, acc3_1));
}

void row_dot_nvfp4_q8_0_mcols_avx2(
        const ink_block_nvfp4_t *row,
        const block_q8_0 *const *xq8_ptrs,
        int m,
        int nblk,
        float *outs) {
    for (int col_off = 0; col_off < m; col_off += 4) {
        int chunk = m - col_off;
        if (chunk > 4) chunk = 4;
        if (chunk == 4) {
            row_dot_nvfp4_q8_0_4cols_avx2(row, xq8_ptrs + col_off, nblk, outs + col_off);
        } else if (chunk == 3) {
            row_dot_nvfp4_q8_0_3cols_avx2(row, xq8_ptrs + col_off, nblk, outs + col_off);
        } else if (chunk == 2) {
            row_dot_nvfp4_q8_0_2cols_avx2(row, xq8_ptrs + col_off, nblk, outs + col_off);
        } else {
            outs[col_off] = row_dot_nvfp4_q8_0_avx2(row, xq8_ptrs[col_off], nblk);
        }
    }
}
