#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "cpu_miss_pool.hpp"
#include "iq_host_dequant.hpp"
#include "core/runtime/env_flags.hpp"

#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace leanlab {

namespace {

constexpr int kQK2_0 = 64;
constexpr int kQK8_0 = 32;
constexpr int kQK_K  = 256;
// Compile-time scratch capacity bounds; the active MoESpec is validated against
// these at init() and drives all runtime dimensions.
constexpr int kMaxMoEEmbd = 2048;
constexpr int kMaxMoEInter = 2048;
constexpr int kMaxMoEExperts = 256;
constexpr int kMaxMoEVerifyT = 12;
constexpr int kMaxMoETopK = 8;
constexpr int kMaxMoEPfChunk = 512;
constexpr int kMaxPairs = kMaxMoEVerifyT * kMaxMoETopK; // 96
constexpr int kMinDnChunks = 16;
constexpr int kMaxDnRows = kMaxMoEEmbd / kMinDnChunks;
constexpr int kPfMaxNb = kMaxMoEEmbd / kQK_K;
static_assert(kMaxMoEEmbd % kQK8_0 == 0, "kMaxMoEEmbd must be a multiple of 32");
static_assert(kMaxMoEInter % kQK8_0 == 0, "kMaxMoEInter must be a multiple of 32");
static_assert(kMaxMoEEmbd % kQK_K == 0, "kMaxMoEEmbd must be a multiple of 256");
static_assert(kMaxMoEInter % kQK_K == 0, "kMaxMoEInter must be a multiple of 256");
static_assert(kPfMaxNb >= 1, "kPfMaxNb must be positive");
constexpr int kMaxThreads = 8;
constexpr int kPhysCores[kMaxThreads] = {0, 2, 4, 6, 8, 10, 12, 14};

static inline bool zen3_kq_enabled() {
    static const bool on = env_on(runtime::kEnvZen3Kq, true);
    return on;
}

static inline bool zen3_q45k_enabled() {
    static const bool on = env_on(runtime::kEnvZen3Q45k, true);
    return on;
}

// Part of the Zen 3 Q4_K family, so TUFF_ZEN3_Q45K=0 disables it too.
static inline bool iter3_q4k_enabled() {
    static const bool on = env_on(runtime::kEnvIter3CpuQ4k, true) && zen3_q45k_enabled();
    return on;
}

static inline bool zen3_iq_enabled() {
    static const bool on = env_on(runtime::kEnvZen3Iq, true);
    return on;
}

static inline bool opt8_cpu_spin_enabled() {
    static const bool on = env_on(runtime::kEnvOpt8CpuSpin, true);
    return on;
}

// Gate/up chunks per missing expert: 8 when 4 would leave threads idle in the last round (1, 3, 5... misses).
// 16 measured no better.
static inline int gu_chunks_for(int n_uniq, int n_threads) {
    return n_uniq * 4 % n_threads != 0 ? 8 : 4;
}

static inline int opt8_cpu_spin_ms() {
    static const int ms = std::max(0, env_int(runtime::kEnvCpuSpinMs, 2));
    return ms;
}

struct block_q2_0 {
    uint16_t d;
    uint8_t  qs[kQK2_0 / 4]; // 16 B
};
static_assert(sizeof(block_q2_0) == 18, "block_q2_0 == 18 B");

struct block_q8_0 {
    uint16_t d;
    int8_t   qs[kQK8_0]; // 32 B
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 == 34 B");

struct block_q2_K {
    uint8_t  scales[kQK_K / 16]; // 16 B
    uint8_t  qs[kQK_K / 4];      // 64 B
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(block_q2_K) == 84, "block_q2_K == 84 B");

struct block_q3_K {
    uint8_t  hmask[kQK_K / 8]; // 32 B
    uint8_t  qs[kQK_K / 4];    // 64 B
    uint8_t  scales[12];       // 12 B
    uint16_t d;
};
static_assert(sizeof(block_q3_K) == 110, "block_q3_K == 110 B");

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[kQK_K / 2]; // 128 B
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K == 144 B");

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[kQK_K / 8]; // 32 B
    uint8_t  qs[kQK_K / 2]; // 128 B
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K == 176 B");

struct block_q8_K {
    float   d;
    int8_t  qs[kQK_K];
    int16_t bsums[kQK_K / 16];
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K == 292 B");

// Pre-decoded Q8_0 activation bundle for fast Q2_0 dot (matches Phase 0 avx2_vec_pre)
struct Q80Act {
    block_q8_0 blk[kMaxMoEEmbd / kQK8_0];
    float      df[kMaxMoEEmbd / kQK8_0];
    int16_t    bsum[kMaxMoEEmbd / kQK8_0];
};

static inline float fp16_to_fp32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline uint16_t fp32_to_fp16(float f) {
    return _cvtss_sh(f, 0);
}

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline void prefetch_row_t0(const uint8_t *p, size_t bytes) {
#if defined(__SSE__) || defined(__AVX2__)
    for (size_t off = 0; off < bytes; off += 64) {
        _mm_prefetch(reinterpret_cast<const char *>(p + off), _MM_HINT_T0);
    }
#else
    (void)p;
    (void)bytes;
#endif
}

static inline void prefetch_row_t1(const uint8_t *p, size_t bytes) {
#if defined(__SSE__) || defined(__AVX2__)
    for (size_t off = 0; off < bytes; off += 64) {
        _mm_prefetch(reinterpret_cast<const char *>(p + off), _MM_HINT_T1);
    }
#else
    (void)p;
    (void)bytes;
#endif
}

static inline __m256i set_m128i(__m128i hi, __m128i lo) {
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline float hsum_float_8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline float hsum_float_4(__m128 x) {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

static inline int nearest_int(float fval) {
    if (std::isnan(fval)) return 0;
    if (fval > 127.0f) return 127;
    if (fval < -127.0f) return -127;
    return static_cast<int>(std::lrintf(fval));
}

static inline void quantize_row_q8_K_scalar(const float *x, block_q8_K *y, int k) {
    const int nb = k / kQK_K;
    for (int i = 0; i < nb; ++i) {
        float max_v = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < kQK_K; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) { amax = ax; max_v = x[j]; }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, kQK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += kQK_K;
            continue;
        }
        const float iscale = -127.0f / max_v;
        for (int j = 0; j < kQK_K; ++j) {
            int v = nearest_int(iscale * x[j]);
            y[i].qs[j] = static_cast<int8_t>(v < 127 ? v : 127);
        }
        for (int j = 0; j < kQK_K / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) sum += y[i].qs[j * 16 + ii];
            y[i].bsums[j] = static_cast<int16_t>(sum);
        }
        y[i].d = 1.0f / iscale;
        x += kQK_K;
    }
}

// Opt 8: AVX2 port of ggml's quantize_row_q8_K_ref (same per-value arithmetic,
// rounding and bsums as Strata's q8k_quant_avx2 so the bytes are identical).
#if defined(__AVX2__)
static inline void quantize_row_q8_K_avx2(const float *x, block_q8_K *y, int k) {
    const int nb = k / kQK_K;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i one16 = _mm256_set1_epi16(1);
    for (int i = 0; i < nb; ++i, x += kQK_K) {
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
        __m256 m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
        for (int j = 0; j < kQK_K; j += 32) {
            m0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m0);
            m1 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 8), absm), m1);
            m2 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 16), absm), m2);
            m3 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 24), absm), m3);
        }
        const __m256 m = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!amax) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, kQK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        float mx = 0.0f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < kQK_K; j += 32) {
            const uint32_t m0k = static_cast<uint32_t>(_mm256_movemask_ps(
                _mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ)));
            const uint32_t m1k = static_cast<uint32_t>(_mm256_movemask_ps(
                _mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 8), absm), va, _CMP_EQ_OQ)));
            const uint32_t m2k = static_cast<uint32_t>(_mm256_movemask_ps(
                _mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 16), absm), va, _CMP_EQ_OQ)));
            const uint32_t m3k = static_cast<uint32_t>(_mm256_movemask_ps(
                _mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 24), absm), va, _CMP_EQ_OQ)));
            const uint32_t msk = m0k | (m1k << 8) | (m2k << 16) | (m3k << 24);
            if (msk) {
#if defined(_MSC_VER)
                unsigned long b = 0;
                _BitScanForward(&b, msk);
                mx = x[j + static_cast<int>(b)];
#else
                mx = x[j + __builtin_ctz(msk)];
#endif
                break;
            }
        }
        const float iscale = -127.0f / mx;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < kQK_K; j += 32) {
            __m256i v[4];
            for (int q = 0; q < 4; ++q) {
                __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
#if defined(__GNUC__) && !defined(__clang__)
                // Keep the reference's separate multiply then add (no FMA contraction).
                __asm__("" : "+x"(p));
#endif
                const __m256 t = _mm256_add_ps(p, magic);
                v[q] = _mm256_min_epi32(
                    _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
                // Cast MIN(127, v) to int8 (keeps low byte), matching the reference.
                v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
            }
            const __m256i p16a = _mm256_packs_epi32(v[0], v[1]);
            const __m256i p16b = _mm256_packs_epi32(v[2], v[3]);
            const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(y[i].qs + j), p8);
            const __m256i psum16 = _mm256_maddubs_epi16(one8, p8);
            const __m256i psum32 = _mm256_madd_epi16(psum16, one16);
            const __m256i h1 = _mm256_hadd_epi32(psum32, psum32);
            const __m256i h2 = _mm256_hadd_epi32(h1, h1);
            y[i].bsums[j / 16 + 0] = static_cast<int16_t>(
                _mm_cvtsi128_si32(_mm256_castsi256_si128(h2)));
            y[i].bsums[j / 16 + 1] = static_cast<int16_t>(
                _mm_cvtsi128_si32(_mm256_extracti128_si256(h2, 1)));
        }
        y[i].d = 1.0f / iscale;
    }
}
#endif

static inline void quantize_row_q8_K(const float *x, block_q8_K *y, int k) {
#if defined(__AVX2__)
    if (opt8_cpu_spin_enabled()) {
        quantize_row_q8_K_avx2(x, y, k);
        return;
    }
#endif
    quantize_row_q8_K_scalar(x, y, k);
}

static inline void quantize_row_q8_0(const float *x, Q80Act *y, int k) {
    const int nb = k / kQK8_0;
    for (int i = 0; i < nb; ++i) {
        const float *xp = x + i * kQK8_0;
        float amax = 0.0f;
        for (int j = 0; j < kQK8_0; ++j) amax = std::max(amax, std::fabs(xp[j]));
        const uint16_t dh = fp32_to_fp16(amax / 127.0f);
        const float d = fp16_to_fp32(dh);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int sum = 0;
        for (int j = 0; j < kQK8_0; ++j) {
            const int q = nearest_int(xp[j] * id);
            y->blk[i].qs[j] = static_cast<int8_t>(q);
            sum += q;
        }
        y->blk[i].d = dh;
        y->df[i] = d;
        y->bsum[i] = static_cast<int16_t>(sum);
    }
}

static inline __m256i get_scale_shuffle_q3k(int i) {
    alignas(32) static const uint8_t k_shuffle[128] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,   2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,   6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,  10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,  14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    return _mm256_load_si256(reinterpret_cast<const __m256i *>(k_shuffle) + i);
}

static inline __m256i get_scale_shuffle_k4(int i) {
    alignas(32) static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    return _mm256_load_si256(reinterpret_cast<const __m256i *>(k_shuffle) + i);
}

// -----------------------------------------------------------------------------
// Phase 0 winning AVX2 1 x T kernels (T in 1..4): Q2_0, Q2_K, Q3_K, Q4_K, Q5_K
// -----------------------------------------------------------------------------
static inline __m256i unpack_q2_0_32(const uint8_t *qs8) {
    const __m256i m_0003 = _mm256_set1_epi16(0x0003);
    const __m256i m_0300 = _mm256_set1_epi16(0x0300);
    __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs8));
    __m128i bh = _mm_srli_epi16(b, 4);
    __m128i nib16 = _mm_unpacklo_epi8(b, bh);
    __m256i w16 = _mm256_cvtepu8_epi16(nib16);
    return _mm256_or_si256(_mm256_and_si256(w16, m_0003),
                           _mm256_and_si256(_mm256_slli_epi16(w16, 6), m_0300));
}

template <int T>
static inline void dot_q2_0_q8_0_avx2_t(int n, const block_q2_0 *__restrict x,
                                        const Q80Act *const *__restrict y,
                                        float *__restrict out) {
    const int nb = n / kQK2_0;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0[T], acc1[T];
    float bias[T];
    for (int t = 0; t < T; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
        bias[t] = 0.0f;
    }

    for (int i = 0; i < nb; ++i) {
        const float d0 = fp16_to_fp32(x[i].d);
        const __m256i w0 = unpack_q2_0_32(&x[i].qs[0]);
        const __m256i w1 = unpack_q2_0_32(&x[i].qs[8]);
        const int b0 = i * 2 + 0;
        const int b1 = i * 2 + 1;

        for (int t = 0; t < T; ++t) {
            const float s0_d = d0 * y[t]->df[b0];
            const float s1_d = d0 * y[t]->df[b1];
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[t]->blk[b0].qs));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[t]->blk[b1].qs));
            const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, y0), ones16);
            const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, y1), ones16);
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(s0_d), _mm256_cvtepi32_ps(s0), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(s1_d), _mm256_cvtepi32_ps(s1), acc1[t]);
            bias[t] += s0_d * static_cast<float>(y[t]->bsum[b0]) + s1_d * static_cast<float>(y[t]->bsum[b1]);
        }
    }
    for (int t = 0; t < T; ++t) {
        out[t] = hsum_float_8(_mm256_add_ps(acc0[t], acc1[t])) - bias[t];
    }
}

template <int T>
static inline void dot_q3_K_q8_K_avx2_t(int n, const block_q3_K *__restrict x,
                                        const block_q8_K *const *__restrict y,
                                        float *__restrict out) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const int nb = n / kQK_K;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);

    __m256 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(x[i].d);
        uint32_t aux[3];
        std::memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
            static_cast<int>(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            static_cast<int>(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            static_cast<int>((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            static_cast<int>((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i ls = _mm256_extracti128_si256(all_scales, 0);
        const __m128i hs = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = { set_m128i(ls, ls), set_m128i(hs, hs) };

        const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].hmask));
        const uint8_t *__restrict q3 = x[i].qs;

        __m256i sumi[T];
        for (int t = 0; t < T; ++t) sumi[t] = _mm256_setzero_si256();

        int bit = 0;
        for (int j = 0; j < kQK_K / 128; ++j) {
            const __m256i q3bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q3));
            q3 += 32;
            const int qoff_base = j * 128;

            #pragma GCC unroll 4
            for (int g = 0; g < 4; ++g) {
                const __m256i q3l = _mm256_and_si256(_mm256_srli_epi16(q3bits, g * 2), m3);
                const __m256i q3h = _mm256_slli_epi16(
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                ++bit;
                const __m256i scg = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(g));
                const int qoff = qoff_base + g * 32;

                #pragma GCC unroll 4
                for (int t = 0; t < T; ++t) {
                    const __m256i q8v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[t][i].qs + qoff));
                    const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l, q8v),
                                                       _mm256_maddubs_epi16(q3h, q8v));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scg, p));
                }
            }
        }

        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = hsum_float_8(acc[t]);
}

template <int T>
static inline void dot_q2_K_q8_K_avx2_t(int n, const block_q2_K *__restrict x,
                                        const block_q8_K *const *__restrict y,
                                        float *__restrict out) {
    const int nb = n / kQK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);

    __m256 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(x[i].d);
        const float dm = -fp16_to_fp32(x[i].dmin);

        const __m128i ms = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x[i].scales));
        const __m128i sc8 = _mm_and_si128(ms, m4);
        const __m128i mn8 = _mm_and_si128(_mm_srli_epi16(ms, 4), m4);
        const __m256i mins = _mm256_cvtepi8_epi16(mn8);

        for (int t = 0; t < T; ++t) {
            const __m256i prod = _mm256_madd_epi16(
                mins, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[t][i].bsums)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dm * y[t][i].d), _mm256_cvtepi32_ps(prod), acc[t]);
        }

        const __m256i all_sc = _mm256_cvtepi8_epi16(sc8);
        const __m128i ls = _mm256_extracti128_si256(all_sc, 0);
        const __m128i hs = _mm256_extracti128_si256(all_sc, 1);
        const __m256i scales[2] = { set_m128i(ls, ls), set_m128i(hs, hs) };

        const uint8_t *__restrict q2 = x[i].qs;
        __m256i sumi[T];
        for (int t = 0; t < T; ++t) sumi[t] = _mm256_setzero_si256();

        for (int j = 0; j < kQK_K / 128; ++j) {
            const __m256i q2bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q2));
            q2 += 32;
            const int qoff_base = j * 128;

            #pragma GCC unroll 4
            for (int g = 0; g < 4; ++g) {
                const __m256i q2g = _mm256_and_si256(_mm256_srli_epi16(q2bits, g * 2), m3);
                const __m256i scg = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(g));
                const int qoff = qoff_base + g * 32;

                #pragma GCC unroll 4
                for (int t = 0; t < T; ++t) {
                    const __m256i q8v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[t][i].qs + qoff));
                    const __m256i p = _mm256_maddubs_epi16(q2g, q8v);
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scg, p));
                }
            }
        }

        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = hsum_float_8(acc[t]);
}

// Ported from Strata 3f64cee2c (perf(cpu,q4_lite): add 0-ULP Zen 3 multi-token
// Q2_K/Q3_K kernels). Register-aware multi-token templates NT=1..8: unpack one
// weight group at a time and accumulate exact int32 lanes across NT tokens, with
// the same per-block FP32 FMA order as dot_q2_K/q3_K_q8_K_avx2_t (bit-identical).
template <int NT>
static inline void dot_q2_K_q8_K_zen3_t(int n, const block_q2_K *__restrict x,
                                        const block_q8_K *const *__restrict y,
                                        float *__restrict out) {
    const int nb = n / kQK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q2_K &xb = x[i];
        const __m128i mins_and_scales = _mm_loadu_si128(
            reinterpret_cast<const __m128i *>(xb.scales));
        const __m256i mins = _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4));
        const __m256i all_sc = _mm256_cvtepi8_epi16(_mm_and_si128(mins_and_scales, m4));
        const __m128i ls = _mm256_extracti128_si256(all_sc, 0);
        const __m128i hs = _mm256_extracti128_si256(all_sc, 1);
        const __m256i scales[2] = { set_m128i(ls, ls), set_m128i(hs, hs) };

        const float dw = fp16_to_fp32(xb.d);
        const float dm = -fp16_to_fp32(xb.dmin);

        // Match dot_q2_K_q8_K: accumulate dmin * bsums first, then d * sumi.
        for (int t = 0; t < NT; ++t) {
            const block_q8_K &yb = y[t][i];
            const __m256i prod = _mm256_madd_epi16(
                mins, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yb.bsums)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dm * yb.d),
                                     _mm256_cvtepi32_ps(prod), acc[t]);
        }

        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();

        const uint8_t *__restrict q2 = xb.qs;
        #pragma GCC unroll 2
        for (int j = 0; j < 2; ++j) {
            const __m256i q2bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q2));
            q2 += 32;
            #pragma GCC unroll 4
            for (int g = 0; g < 4; ++g) {
                const __m256i w = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2 * g), m3);
                const __m256i sc = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(g));
                const int qoff = 128 * j + 32 * g;
                if constexpr (NT <= 4) {
                    #pragma GCC unroll 4
                    for (int t = 0; t < NT; ++t)
                        s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(sc,
                            _mm256_maddubs_epi16(w, _mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(y[t][i].qs + qoff)))));
                } else {
                    for (int t = 0; t < NT; ++t)
                        s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(sc,
                            _mm256_maddubs_epi16(w, _mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(y[t][i].qs + qoff)))));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = dw * y[t][i].d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                     _mm256_cvtepi32_ps(s[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(acc[t]);
}

template <int NT>
static inline void dot_q3_K_q8_K_zen3_t(int n, const block_q3_K *__restrict x,
                                        const block_q8_K *const *__restrict y,
                                        float *__restrict out) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const int nb = n / kQK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m32 = _mm_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q3_K &xb = x[i];
        uint32_t aux[3];
        std::memcpy(aux, xb.scales, 12);
        __m128i scales128 = _mm_set_epi32(
            static_cast<int>(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            static_cast<int>(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            static_cast<int>((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            static_cast<int>((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i ls = _mm256_extracti128_si256(all_scales, 0);
        const __m128i hs = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = { set_m128i(ls, ls), set_m128i(hs, hs) };

        const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.hmask));
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();

        #pragma GCC unroll 2
        for (int j = 0; j < 2; ++j) {
            const __m256i qb = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(xb.qs + 32 * j));
            #pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const int b = 4 * j + k;
                const __m256i wl = _mm256_and_si256(_mm256_srli_epi16(qb, 2 * k), m3);
                const __m256i hm = _mm256_andnot_si256(hbits, _mm256_set1_epi8(static_cast<char>(1u << b)));
                const __m256i wh = (b <= 2) ? _mm256_slli_epi16(hm, 2 - b)
                                            : _mm256_srli_epi16(hm, b - 2);
                const __m256i sc = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(k));
                const int qoff = 128 * j + 32 * k;
                if constexpr (NT <= 4) {
                    #pragma GCC unroll 4
                    for (int t = 0; t < NT; ++t) {
                        const __m256i q8v = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(y[t][i].qs + qoff));
                        const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(wl, q8v),
                                                           _mm256_maddubs_epi16(wh, q8v));
                        s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(sc, p));
                    }
                } else {
                    for (int t = 0; t < NT; ++t) {
                        const __m256i q8v = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(y[t][i].qs + qoff));
                        const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(wl, q8v),
                                                           _mm256_maddubs_epi16(wh, q8v));
                        s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(sc, p));
                    }
                }
            }
        }
        const float dw = fp16_to_fp32(xb.d);
        for (int t = 0; t < NT; ++t) {
            const float d = dw * y[t][i].d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                     _mm256_cvtepi32_ps(s[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(acc[t]);
}

template <int T>
static inline void dot_q4_K_q8_K_avx2_t(int n, const block_q4_K *__restrict x,
                                        const block_q8_K *const *__restrict y,
                                        float *__restrict out) {
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    const int nb = n / kQK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);

    __m256 acc[T];
    __m128 accm[T];
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }

    uint32_t utmp[4];
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(x[i].d);
        const float dm = -fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
                          static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
        const __m128i mins_hi = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = set_m128i(sc128, sc128);

        for (int t = 0; t < T; ++t) {
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[t][i].bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dm * y[t][i].d),
                                   _mm_cvtepi32_ps(_mm_madd_epi16(mins_hi, q8s)), accm[t]);
        }

        __m256i sumi[T];
        for (int t = 0; t < T; ++t) sumi[t] = _mm256_setzero_si256();
        const uint8_t *q4 = x[i].qs;

        for (int j = 0; j < kQK_K / 64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4));
            q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            for (int t = 0; t < T; ++t) {
                const int8_t *q8 = y[t][i].qs + j * 64;
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8));
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32));
                __m256i pl = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
                __m256i ph = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(pl, ph));
            }
        }
        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = hsum_float_8(acc[t]) + hsum_float_4(accm[t]);
}

template <int T>
static inline void dot_q5_K_q8_K_avx2_t(int n, const block_q5_K *__restrict x,
                                        const block_q8_K *const *__restrict y,
                                        float *__restrict out) {
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    const int nb = n / kQK_K;
    const __m256i m4  = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(0x10);

    __m256 acc[T];
    __m128 accm[T];
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }

    uint32_t utmp[4];
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16_to_fp32(x[i].d);
        const float dm = -fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
                          static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
        const __m128i mins_hi = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = set_m128i(sc128, sc128);

        for (int t = 0; t < T; ++t) {
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[t][i].bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dm * y[t][i].d),
                                   _mm_cvtepi32_ps(_mm_madd_epi16(mins_hi, q8s)), accm[t]);
        }

        __m256i sumi[T];
        for (int t = 0; t < T; ++t) sumi[t] = _mm256_setzero_si256();
        const uint8_t *q4 = x[i].qs;
        const __m256i qhbits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].qh));

        for (int j = 0; j < kQK_K / 64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i hm1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * j)));
            const __m256i hm2 = _mm256_set1_epi8(static_cast<char>(2u << (2 * j)));

            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4));
            q4 += 32;
            const __m256i qhl = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhbits, hm1), hm1), m16);
            const __m256i qhh = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhbits, hm2), hm2), m16);
            const __m256i q5l = _mm256_or_si256(_mm256_and_si256(q4bits, m4), qhl);
            const __m256i q5h = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4), qhh);

            for (int t = 0; t < T; ++t) {
                const int8_t *q8 = y[t][i].qs + j * 64;
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8));
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32));
                __m256i pl = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q5l, q8l));
                __m256i ph = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q5h, q8h));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(pl, ph));
            }
        }
        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = hsum_float_8(acc[t]) + hsum_float_4(accm[t]);
}

// -----------------------------------------------------------------------------
// Zen 3 short-batch Q4_K / Q5_K expert rows, ported from Strata v0.2.48
// (75c636b1f, 48165b2a8, e88f2f608). The FP32 accumulation order and the
// four-lane minimum tree stay identical to the AVX2 kernels above, so
// TUFF_ZEN3_Q45K=0 and =1 are bit-for-bit identical.
// -----------------------------------------------------------------------------
static inline __m256i q45k_madd_group(__m256i u8, __m256i s8, __m256i scale16) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16);
}

static inline __m128i q45k_unpack_scales(const uint8_t *scales) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(scales));
    const __m128i n = _mm_unpackhi_epi32(h, _mm_srli_epi16(h, 4));
    const __m128i hi = _mm_or_si128(_mm_and_si128(n, _mm_set1_epi8(15)),
                                    _mm_and_si128(_mm_srli_epi16(h, 2), _mm_set1_epi8(48)));
    return _mm_unpacklo_epi32(_mm_and_si128(h, _mm_set1_epi8(63)), hi);
}

static inline __m128i q45k_unpack_min_pairs(const block_q8_K &y) {
    if (y.d == 0.0f) return _mm_setzero_si128();
    const __m256i sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y.bsums));
    const __m256i s = _mm256_madd_epi16(sums, _mm256_set1_epi16(1));
    return _mm_packs_epi32(_mm256_castsi256_si128(s),
                           _mm256_extracti128_si256(s, 1));
}

template <int NT>
struct alignas(32) Zen3Q4KStrip {
    static constexpr int max_blocks = kPfMaxNb;
    __m256i codes[max_blocks][8][NT];
    __m128i pairs[max_blocks][NT];
    float da[max_blocks][NT];

    void pack(int nb, const block_q8_K *const *act) {
        for (int i = 0; i < nb; ++i) {
            for (int t = 0; t < NT; ++t) {
                const block_q8_K &y = act[t][i];
                da[i][t] = y.d;
                pairs[i][t] = q45k_unpack_min_pairs(y);
                for (int g = 0; g < 8; ++g)
                    codes[i][g][t] = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(y.qs + g * 32));
            }
        }
    }
};

template <int NT>
static inline void q4k_strip_dot_zen3(const uint8_t *xr, int nb,
                                      const Zen3Q4KStrip<NT> &y, float *result) {
    __m256 acc[NT] = {};
    __m128 accm[NT] = {};
    const __m256i lowmask = _mm256_set1_epi8(15);
    for (int i = 0; i < nb; ++i) {
        const block_q4_K &xb = reinterpret_cast<const block_q4_K *>(xr)[i];
        const __m128i sm = q45k_unpack_scales(xb.scales);
        const __m256i sc = _mm256_broadcastsi128_si256(sm);
        const __m128i mm = _mm_cvtepu8_epi16(_mm_srli_si128(sm, 8));
        const float dw = fp16_to_fp32(xb.d);
        const float dm = -fp16_to_fp32(xb.dmin);
        __m256i s[NT] = {};
        for (int g = 0; g < 4; ++g) {
            const __m256i raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(xb.qs + 32 * g));
            const __m256i w0 = _mm256_and_si256(raw, lowmask);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), lowmask);
            const __m256i s0 = _mm256_shuffle_epi8(
                sc, _mm256_set1_epi16(short(0x8000 + g * 2)));
            const __m256i s1 = _mm256_shuffle_epi8(
                sc, _mm256_set1_epi16(short(0x8001 + g * 2)));
            for (int t = 0; t < NT; ++t) {
                const __m256i a = q45k_madd_group(w0, y.codes[i][2 * g][t], s0);
                const __m256i b = q45k_madd_group(w1, y.codes[i][2 * g + 1][t], s1);
                s[t] = _mm256_add_epi32(s[t], _mm256_add_epi32(a, b));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float da = y.da[i][t];
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * da),
                                     _mm256_cvtepi32_ps(s[t]), acc[t]);
            const __m128i p = _mm_madd_epi16(y.pairs[i][t], mm);
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dm * da),
                                   _mm_cvtepi32_ps(p), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t)
        result[t] = hsum_float_8(acc[t]) + hsum_float_4(accm[t]);
}

template <int NT>
static inline void q4k_dot_zen3_t(int n, const block_q4_K *__restrict x,
                                  const block_q8_K *const *__restrict y,
                                  float *__restrict res) {
    const int nb = n / kQK_K;
    __m256 acc[NT] = {};
    __m128 accm[NT] = {};
    const __m256i lowmask = _mm256_set1_epi8(15);
    for (int i = 0; i < nb; ++i) {
        const block_q4_K &xb = x[i];
        const __m128i sm = q45k_unpack_scales(xb.scales);
        const __m256i sc = _mm256_broadcastsi128_si256(sm);
        const __m128i mm = _mm_cvtepu8_epi16(_mm_srli_si128(sm, 8));
        const float dw = fp16_to_fp32(xb.d);
        const float dm = -fp16_to_fp32(xb.dmin);
        __m256i s[NT] = {};
        for (int g = 0; g < 4; ++g) {
            const __m256i raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(xb.qs + 32 * g));
            const __m256i w0 = _mm256_and_si256(raw, lowmask);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), lowmask);
            const __m256i s0 = _mm256_shuffle_epi8(
                sc, _mm256_set1_epi16(short(0x8000 + g * 2)));
            const __m256i s1 = _mm256_shuffle_epi8(
                sc, _mm256_set1_epi16(short(0x8001 + g * 2)));
            for (int t = 0; t < NT; ++t) {
                const int8_t *a = y[t][i].qs + 64 * g;
                const __m256i av0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(a));
                const __m256i av1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(a + 32));
                const __m256i p0 = q45k_madd_group(w0, av0, s0);
                const __m256i p1 = q45k_madd_group(w1, av1, s1);
                s[t] = _mm256_add_epi32(s[t], _mm256_add_epi32(p0, p1));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const block_q8_K &yb = y[t][i];
            const float da = yb.d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * da),
                                     _mm256_cvtepi32_ps(s[t]), acc[t]);
            const __m128i p = _mm_madd_epi16(q45k_unpack_min_pairs(yb), mm);
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dm * da),
                                   _mm_cvtepi32_ps(p), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t)
        res[t] = hsum_float_8(acc[t]) + hsum_float_4(accm[t]);
}

template <int NT, int NB>
struct alignas(32) Zen3Q5KInputs {
    static constexpr bool stage_codes = NT > 2;
    __m256i codes[stage_codes ? NB : 1][stage_codes ? 8 : 1][NT];
    __m128i pairs[NB][NT];
    float scale[NB][NT];
    const block_q8_K *const *source;

    explicit Zen3Q5KInputs(const block_q8_K *const *act) : source(act) {
        for (int i = 0; i < NB; ++i) {
            for (int t = 0; t < NT; ++t) {
                const block_q8_K &y = act[t][i];
                scale[i][t] = y.d;
                pairs[i][t] = q45k_unpack_min_pairs(y);
                if constexpr (stage_codes)
                    for (int g = 0; g < 8; ++g)
                        codes[i][g][t] = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(y.qs + g * 32));
            }
        }
    }

    __m256i code(int i, int g, int t) const {
        if constexpr (stage_codes) return codes[i][g][t];
        return _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(source[t][i].qs + 32 * g));
    }
};

template <int NT, int NB>
static inline void q5k_dot_zen3(const uint8_t *row, const Zen3Q5KInputs<NT, NB> &y,
                                float *result) {
    static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");
    __m256 acc[NT] = {};
    __m128 accm[NT] = {};
    const __m256i low = _mm256_set1_epi8(15);
    const __m256i fifth = _mm256_set1_epi8(16);
    for (int i = 0; i < NB; ++i) {
        const block_q5_K &xb = reinterpret_cast<const block_q5_K *>(row)[i];
        const __m128i sm = q45k_unpack_scales(xb.scales);
        const __m256i sc = _mm256_broadcastsi128_si256(sm);
        const __m128i mm = _mm_cvtepu8_epi16(_mm_srli_si128(sm, 8));
        const float dw = fp16_to_fp32(xb.d);
        const float dm = -fp16_to_fp32(xb.dmin);
        __m256i s[NT] = {};
        __m256i high = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(xb.qh));
        for (int g = 0; g < 4; ++g) {
            const __m256i q = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(xb.qs + 32 * g));
            const __m256i w0 = _mm256_or_si256(
                _mm256_and_si256(q, low),
                _mm256_and_si256(_mm256_slli_epi16(high, 4), fifth));
            const __m256i w1 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(q, 4), low),
                _mm256_and_si256(_mm256_slli_epi16(high, 3), fifth));
            high = _mm256_srli_epi16(high, 2);
            const __m256i s0 = _mm256_shuffle_epi8(
                sc, _mm256_set1_epi16(short(0x8000 + g * 2)));
            const __m256i s1 = _mm256_shuffle_epi8(
                sc, _mm256_set1_epi16(short(0x8001 + g * 2)));
            for (int t = 0; t < NT; ++t) {
                const __m256i a = q45k_madd_group(w0, y.code(i, 2 * g, t), s0);
                const __m256i b = q45k_madd_group(w1, y.code(i, 2 * g + 1, t), s1);
                s[t] = _mm256_add_epi32(s[t], _mm256_add_epi32(a, b));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float da = y.scale[i][t];
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * da),
                                     _mm256_cvtepi32_ps(s[t]), acc[t]);
            const __m128i p = _mm_madd_epi16(y.pairs[i][t], mm);
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dm * da),
                                   _mm_cvtepi32_ps(p), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t)
        result[t] = hsum_float_8(acc[t]) + hsum_float_4(accm[t]);
}

template <int NT>
static inline bool q5k_dot_row_zen3(int n, const uint8_t *row,
                                    const block_q8_K *const *act, float *out) {
    if (n == Q4_N_EMBD) {
        Zen3Q5KInputs<NT, Q4_N_EMBD / kQK_K> inputs(act);
        q5k_dot_zen3<NT, Q4_N_EMBD / kQK_K>(row, inputs, out);
        return true;
    }
    if (n == Q4_INTER && NT >= 2) {
        Zen3Q5KInputs<NT, Q4_INTER / kQK_K> inputs(act);
        q5k_dot_zen3<NT, Q4_INTER / kQK_K>(row, inputs, out);
        return true;
    }
    return false;
}

template <int NT>
static inline void q4k_gu_strip_zen3(const uint8_t *gw, const uint8_t *uw,
                                     size_t gate_rb, size_t up_rb, int nb,
                                     const block_q8_K *const *act,
                                     float *const *ff, int r0, int r1) {
    Zen3Q4KStrip<NT> packed;
    packed.pack(nb, act);
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        if (r + 2 < r1) {
            prefetch_row_t0(gw + static_cast<size_t>(r + 2) * gate_rb, gate_rb);
            prefetch_row_t0(uw + static_cast<size_t>(r + 2) * up_rb, up_rb);
        }
        q4k_strip_dot_zen3<NT>(gw + static_cast<size_t>(r) * gate_rb, nb, packed, g);
        q4k_strip_dot_zen3<NT>(uw + static_cast<size_t>(r) * up_rb, nb, packed, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = silu_f32(g[t]) * u[t];
    }
}

static inline bool q4k_gu_rows_strip_zen3(const uint8_t *gw, const uint8_t *uw,
                                          size_t gate_rb, size_t up_rb, int n,
                                          const block_q8_K *const *act, int nt,
                                          float *const *ff, int r0, int r1) {
    const int nb = n / kQK_K;
    if (n != Q4_N_EMBD || nb <= 0 || nb > Zen3Q4KStrip<1>::max_blocks ||
        r1 - r0 < 8 || nt < 1 || nt > 4)
        return false;
    switch (nt) {
        case 1: q4k_gu_strip_zen3<1>(gw, uw, gate_rb, up_rb, nb, act, ff, r0, r1); break;
        case 2: q4k_gu_strip_zen3<2>(gw, uw, gate_rb, up_rb, nb, act, ff, r0, r1); break;
        case 3: q4k_gu_strip_zen3<3>(gw, uw, gate_rb, up_rb, nb, act, ff, r0, r1); break;
        default: q4k_gu_strip_zen3<4>(gw, uw, gate_rb, up_rb, nb, act, ff, r0, r1); break;
    }
    return true;
}

template <int NT>
static inline void q4k_rows_chunk_zen3(const uint8_t *w, size_t row_bytes, int n,
                                       const block_q8_K *const *act,
                                       float *const *out, int r0, int r1) {
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        if (r + 4 < r1)
            prefetch_row_t0(w + static_cast<size_t>(r + 4) * row_bytes, row_bytes);
        q4k_dot_zen3_t<NT>(n, reinterpret_cast<const block_q4_K *>(
            w + static_cast<size_t>(r) * row_bytes), act, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

static inline bool q4k_rows_zen3(const uint8_t *w, size_t row_bytes, int n,
                                 const block_q8_K *const *act, int nt,
                                 float *const *out, int r0, int r1) {
    const bool wide = iter3_q4k_enabled();
    if (n != Q4_INTER || nt < (wide ? 1 : 2) || nt > (wide ? 8 : 4)) return false;
    switch (nt) {
        case 1: q4k_rows_chunk_zen3<1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: q4k_rows_chunk_zen3<2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: q4k_rows_chunk_zen3<3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: q4k_rows_chunk_zen3<4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: q4k_rows_chunk_zen3<5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: q4k_rows_chunk_zen3<6>(w, row_bytes, n, act, out, r0, r1); break;
        case 7: q4k_rows_chunk_zen3<7>(w, row_bytes, n, act, out, r0, r1); break;
        default: q4k_rows_chunk_zen3<8>(w, row_bytes, n, act, out, r0, r1); break;
    }
    return true;
}

template <int NT, int NB>
static inline void q5k_chunk_zen3(const uint8_t *row0, size_t stride, size_t up_off,
                                  const block_q8_K *const *act,
                                  float *const *out, int r0, int r1) {
    Zen3Q5KInputs<NT, NB> inputs(act);
    float dot[NT], up[NT];
    for (int r = r0; r < r1; ++r) {
        if (r + 4 < r1)
            prefetch_row_t0(row0 + static_cast<size_t>(r + 4) * stride, stride);
        const uint8_t *row = row0 + static_cast<size_t>(r) * stride;
        q5k_dot_zen3<NT, NB>(row, inputs, dot);
        if constexpr (NB == Q4_N_EMBD / kQK_K) {
            q5k_dot_zen3<NT, NB>(row + up_off, inputs, up);
            for (int t = 0; t < NT; ++t) out[t][r] = silu_f32(dot[t]) * up[t];
        } else {
            for (int t = 0; t < NT; ++t) out[t][r] = dot[t];
        }
    }
}

static inline bool q5k_rows_zen3(const uint8_t *row0, size_t stride, size_t up_off,
                                 int n, const block_q8_K *const *act, int nt,
                                 float *const *out, int r0, int r1) {
    if (n != (up_off ? Q4_N_EMBD : Q4_INTER) || r1 - r0 < 8 ||
        nt < (up_off ? 1 : 2) || nt > 4)
        return false;
    switch (nt) {
        case 1:
            q5k_chunk_zen3<1, Q4_N_EMBD / kQK_K>(row0, stride, up_off, act, out, r0, r1);
            break;
        case 2:
            if (up_off)
                q5k_chunk_zen3<2, Q4_N_EMBD / kQK_K>(row0, stride, up_off, act, out, r0, r1);
            else
                q5k_chunk_zen3<2, Q4_INTER / kQK_K>(row0, stride, 0, act, out, r0, r1);
            break;
        case 3:
            if (up_off)
                q5k_chunk_zen3<3, Q4_N_EMBD / kQK_K>(row0, stride, up_off, act, out, r0, r1);
            else
                q5k_chunk_zen3<3, Q4_INTER / kQK_K>(row0, stride, 0, act, out, r0, r1);
            break;
        default:
            if (up_off)
                q5k_chunk_zen3<4, Q4_N_EMBD / kQK_K>(row0, stride, up_off, act, out, r0, r1);
            else
                q5k_chunk_zen3<4, Q4_INTER / kQK_K>(row0, stride, 0, act, out, r0, r1);
            break;
    }
    return true;
}

// Exact integer-based IQ dot kernels against block_q8_K activations.
// IQ3_S / IQ4_XS / IQ4_NL weight codes and scales are unpacked from raw GGML
// blocks; the activation dot uses the Q8_K block's int8 codes and FP32 scale.
static inline float dot_iq3s_q8k_one(int n, const uint8_t *row, const block_q8_K *y) {
    const int nb = n / kQK_K;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = row + static_cast<size_t>(b) * 110;
        const float d = iq_fp16_at(p);
        const float dy = y[b].d;
        const int8_t *yq = y[b].qs;
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 66;
        const uint8_t *signs = p + 74;
        const uint8_t *scales = p + 106;
        for (int g = 0; g < 8; ++g) {
            const int sc = ((g & 1) ? (scales[g / 2] >> 4) : (scales[g / 2] & 15));
            const int mul = 1 + 2 * sc;
            int isum = 0;
            for (int c = 0; c < 8; ++c) {
                const int i = g * 8 + c;
                const int idx = qs[i] | (((qh[i / 8] >> (i & 7)) & 1) << 8);
                const uint32_t grid = kIq3sGrid[idx];
                const uint8_t sbyte = signs[i / 2];
                const int sbase = (i & 1) * 4;
                for (int j = 0; j < 4; ++j) {
                    int v = static_cast<int>((grid >> (8 * j)) & 0xFFu);
                    if (sbyte & kIqMask[sbase + j]) v = -v;
                    isum += v * static_cast<int>(yq[i * 4 + j]);
                }
            }
            acc += static_cast<float>(isum * mul) * (d * dy);
        }
    }
    return acc;
}

static inline float dot_iq4_xs_q8k_one(int n, const uint8_t *row, const block_q8_K *y) {
    const int nb = n / kQK_K;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = row + static_cast<size_t>(b) * 136;
        const float d = iq_fp16_at(p);
        const float dy = y[b].d;
        const int8_t *yq = y[b].qs;
        uint16_t sh;
        memcpy(&sh, p + 2, 2);
        const uint8_t *sl = p + 4;
        const uint8_t *qs = p + 8;
        for (int s = 0; s < 8; ++s) {
            const int ls = ((sl[s / 2] >> (4 * (s & 1))) & 15) | (((sh >> (2 * s)) & 3) << 4);
            const int scale = ls - 32;
            const uint8_t *q = qs + 16 * s;
            const int8_t *ya = yq + 32 * s;
            int isum = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = q[j];
                isum += static_cast<int>(kIq4Values[byte & 15]) * static_cast<int>(ya[j]);
                isum += static_cast<int>(kIq4Values[byte >> 4]) * static_cast<int>(ya[j + 16]);
            }
            acc += static_cast<float>(isum * scale) * (d * dy);
        }
    }
    return acc;
}

static inline float dot_iq4_nl_q8k_one(int n, const uint8_t *row, const block_q8_K *y) {
    const int nb = n / kQK_K;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float dy = y[b].d;
        const int8_t *yq = y[b].qs;
        for (int s = 0; s < 8; ++s) {
            const uint8_t *p = row + (static_cast<size_t>(b) * 8 + s) * 18;
            const float d = iq_fp16_at(p);
            const uint8_t *q = p + 2;
            const int8_t *ya = yq + 32 * s;
            int isum = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = q[j];
                isum += static_cast<int>(kIq4Values[byte & 15]) * static_cast<int>(ya[j]);
                isum += static_cast<int>(kIq4Values[byte >> 4]) * static_cast<int>(ya[j + 16]);
            }
            acc += static_cast<float>(isum) * (d * dy);
        }
    }
    return acc;
}

// -----------------------------------------------------------------------------
// AVX2 multi-token IQ3_S / IQ4_XS / IQ4_NL dot kernels (T = 1..4 tokens share
// one weight decode; integer maddubs+madd sums are exact per token, and each
// token's per-block FP32 FMA order is independent of T so dot_tile stays
// bit-identical to the per-token path).
// -----------------------------------------------------------------------------
static inline uint16_t iq_load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t iq_load_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint64_t iq_load_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

// IQ3_S high index bit (bit k of qh byte) spread to byte k, for unpacklo_epi8
// with the 8 low index bytes.
struct Iq3S_hi_spread {
    uint64_t v[256];
    constexpr Iq3S_hi_spread() : v{} {
        for (int h = 0; h < 256; ++h) {
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k)
                r |= static_cast<uint64_t>((h >> k) & 1) << (8 * k);
            v[h] = r;
        }
    }
};
static constexpr Iq3S_hi_spread kIq3S_hi_spread{};

// Zen 3 (BMI2) spreads all 8 high bits in one PDEP (avoids the 2 KiB table
// load and its L1 port pressure); non-BMI2 falls back to the table.
static inline uint64_t iq3s_hi_spread_opt(uint32_t h) {
#if defined(__BMI2__)
    return _pdep_u64(static_cast<uint64_t>(h), 0x0101010101010101ULL);
#else
    return kIq3S_hi_spread.v[h & 255];
#endif
}

// IQ3_S 1 + 2*sc scale vectors (one 4-bit scale per 32-value half).
struct Iq3S_scale_vecs {
    int16_t s32[16][16];
    constexpr Iq3S_scale_vecs() : s32{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = static_cast<int16_t>(2 * s + 1);
    }
};
static constexpr Iq3S_scale_vecs kIq3S_scale_vecs{};

// 32 sign bits (4 sign bytes) -> 32 bytes of -1 (bit set) / +1, shared by all
// tokens of a 32-value half.
static inline __m256i iq_sgn_vec_at(const uint8_t *p) {
    const __m256i bits = _mm256_shuffle_epi8(
        _mm256_set1_epi32(static_cast<int>(iq_load_u32(p))),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// 16 nibble bytes -> 32 signed IQ4_NL values in q4: low half = low nibbles
// (elements 0..15), high half = high nibbles (elements 16..31).  Also returns
// |w| (unsigned first maddubs operand) and sign(w) (to apply to activations).
static inline void iq4_nl_decode32(const __m128i values, const uint8_t *qs16,
                                   __m256i &g_abs, __m256i &sgn) {
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs16));
    const __m128i lo = _mm_shuffle_epi8(values, _mm_and_si128(bits, m4));
    const __m128i hi = _mm_shuffle_epi8(
        values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4));
    const __m256i q4 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(lo), hi, 1);
    g_abs = _mm256_sign_epi8(q4, q4);
    sgn = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);
}

// Same decode returning the signed IQ4_NL values; vpsignb(y, q4) applies the
// weight sign directly (IQ4 values are never zero), saving one decode op.
static inline __m256i iq4_nl_decode32_signed(const __m128i values,
                                             const uint8_t *qs16,
                                             __m256i &g_abs) {
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs16));
    const __m128i lo = _mm_shuffle_epi8(values, _mm_and_si128(bits, m4));
    const __m128i hi = _mm_shuffle_epi8(
        values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4));
    const __m256i q4 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(lo), hi, 1);
    g_abs = _mm256_sign_epi8(q4, q4);
    return q4;
}

template <int T, bool OPT>
static inline void dot_iq3_s_q8_K_avx2_impl(int n, const uint8_t *__restrict row,
                                            const block_q8_K *const *__restrict y,
                                            float *__restrict out) {
    static_assert(T >= 1 && T <= 8, "T must be 1..8");
    const int nb = n / kQK_K;
    // Independent integer accumulators for small T shorten the add chain;
    // integer sums are associative, so the result is independent of T.
    constexpr int A = T == 1 ? 4 : (T == 2 ? 2 : 1);
    __m256 accf[T];
    for (int t = 0; t < T; ++t) accf[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const uint8_t *blk = row + static_cast<size_t>(i) * 110;
        const float dw = fp16_to_fp32(iq_load_u16(blk));
        __m256i acci[T][A];
        for (int t = 0; t < T; ++t)
            for (int a = 0; a < A; ++a) acci[t][a] = _mm256_setzero_si256();

        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const uint8_t scb = blk[106 + j];
            #pragma GCC unroll 2
            for (int half = 0; half < 2; ++half) {
                const int k = 2 * j + half;
                const uint8_t *q = blk + 2 + 16 * j + 8 * half;
                const uint32_t h = blk[66 + 2 * j + half];
                uint64_t hi_bits;
                if constexpr (OPT)
                    hi_bits = iq3s_hi_spread_opt(h);
                else
                    hi_bits = kIq3S_hi_spread.v[h];
                alignas(16) uint16_t sp[8];
                _mm_storeu_si128(
                    reinterpret_cast<__m128i *>(sp),
                    _mm_unpacklo_epi8(
                        _mm_cvtsi64_si128(static_cast<long long>(iq_load_u64(q))),
                        _mm_cvtsi64_si128(static_cast<long long>(hi_bits))));
                const __m256i g = _mm256_set_epi32(
                    static_cast<int>(kIq3sGrid[sp[7]]),
                    static_cast<int>(kIq3sGrid[sp[6]]),
                    static_cast<int>(kIq3sGrid[sp[5]]),
                    static_cast<int>(kIq3sGrid[sp[4]]),
                    static_cast<int>(kIq3sGrid[sp[3]]),
                    static_cast<int>(kIq3sGrid[sp[2]]),
                    static_cast<int>(kIq3sGrid[sp[1]]),
                    static_cast<int>(kIq3sGrid[sp[0]]));
                const __m256i sgn = iq_sgn_vec_at(blk + 74 + 8 * j + 4 * half);
                const int scv = half ? (scb >> 4) : (scb & 15);
                __m256i sc;
                if constexpr (!OPT || T <= 3)
                    sc = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(kIq3S_scale_vecs.s32[scv]));
                else
                    sc = _mm256_set1_epi16(static_cast<short>(2 * scv + 1));
                const int off = 64 * j + 32 * half;
                #pragma GCC unroll 8
                for (int t = 0; t < T; ++t) {
                    const __m256i yv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    const __m256i p16 = _mm256_maddubs_epi16(g, ys);
                    acci[t][k % A] = _mm256_add_epi32(
                        acci[t][k % A], _mm256_madd_epi16(p16, sc));
                }
            }
        }

        for (int t = 0; t < T; ++t) {
            __m256i sumi = acci[t][0];
            for (int a = 1; a < A; ++a)
                sumi = _mm256_add_epi32(sumi, acci[t][a]);
            const float d = dw * y[t][i].d;
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                      _mm256_cvtepi32_ps(sumi), accf[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = hsum_float_8(accf[t]);
}

template <int T>
static inline void dot_iq3_s_q8_K_avx2_t(int n, const uint8_t *__restrict row,
                                         const block_q8_K *const *__restrict y,
                                         float *__restrict out) {
    dot_iq3_s_q8_K_avx2_impl<T, true>(n, row, y, out);
}

template <int T, bool OPT>
static inline void dot_iq4_xs_q8_K_avx2_impl(int n, const uint8_t *__restrict row,
                                             const block_q8_K *const *__restrict y,
                                             float *__restrict out) {
    static_assert(T >= 1 && T <= 8, "T must be 1..8");
    const int nb = n / kQK_K;
    const __m128i values = _mm_loadu_si128(
        reinterpret_cast<const __m128i *>(kIq4Values));
    __m256 accf[T];
    for (int t = 0; t < T; ++t) accf[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const uint8_t *blk = row + static_cast<size_t>(i) * 136;
        const float dw = fp16_to_fp32(iq_load_u16(blk));
        const uint16_t sh = iq_load_u16(blk + 2);
        __m256i sumi[T];
        for (int t = 0; t < T; ++t) sumi[t] = _mm256_setzero_si256();

        #pragma GCC unroll 4
        for (int s = 0; s < 8; ++s) {
            __m256i g_abs, w_or_sgn;
            if constexpr (OPT)
                w_or_sgn = iq4_nl_decode32_signed(values, blk + 8 + 16 * s, g_abs);
            else
                iq4_nl_decode32(values, blk + 8 + 16 * s, g_abs, w_or_sgn);
            const int ls = ((blk[4 + (s >> 1)] >> (4 * (s & 1))) & 15) |
                           (((sh >> (2 * s)) & 3) << 4);
            const __m256i sc = _mm256_set1_epi16(
                static_cast<short>(ls - 32));
            const int off = 32 * s;
            #pragma GCC unroll 8
            for (int t = 0; t < T; ++t) {
                const __m256i yv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(y[t][i].qs + off));
                const __m256i ys = _mm256_sign_epi8(yv, w_or_sgn);
                const __m256i p16 = _mm256_maddubs_epi16(g_abs, ys);
                sumi[t] = _mm256_add_epi32(
                    sumi[t], _mm256_madd_epi16(p16, sc));
            }
        }

        for (int t = 0; t < T; ++t) {
            const float d = dw * y[t][i].d;
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                      _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = hsum_float_8(accf[t]);
}

template <int T>
static inline void dot_iq4_xs_q8_K_avx2_t(int n, const uint8_t *__restrict row,
                                          const block_q8_K *const *__restrict y,
                                          float *__restrict out) {
    dot_iq4_xs_q8_K_avx2_impl<T, true>(n, row, y, out);
}

template <int T>
static inline void dot_iq4_nl_q8_K_avx2_t(int n, const uint8_t *__restrict row,
                                          const block_q8_K *const *__restrict y,
                                          float *__restrict out) {
    static_assert(T >= 1 && T <= 4, "T must be 1..4");
    const int nb = n / kQK_K;
    const __m128i values = _mm_loadu_si128(
        reinterpret_cast<const __m128i *>(kIq4Values));
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0[T], acc1[T];
    for (int t = 0; t < T; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        #pragma GCC unroll 4
        for (int s = 0; s < 8; ++s) {
            const uint8_t *p =
                row + (static_cast<size_t>(i) * 8 + s) * 18;
            const float dw = fp16_to_fp32(iq_load_u16(p));
            __m256i g_abs, sgn;
            iq4_nl_decode32(values, p + 2, g_abs, sgn);
            const int off = 32 * s;
            #pragma GCC unroll 4
            for (int t = 0; t < T; ++t) {
                const __m256i yv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(y[t][i].qs + off));
                const __m256i ys = _mm256_sign_epi8(yv, sgn);
                const __m256i p32 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(g_abs, ys), ones16);
                const float d = dw * y[t][i].d;
                if (s & 1)
                    acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                              _mm256_cvtepi32_ps(p32), acc1[t]);
                else
                    acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                              _mm256_cvtepi32_ps(p32), acc0[t]);
            }
        }
    }
    for (int t = 0; t < T; ++t)
        out[t] = hsum_float_8(_mm256_add_ps(acc0[t], acc1[t]));
}

static inline void dot_row_dispatch(uint32_t qt, int n, const uint8_t *row,
                                    const block_q8_K *const *yk,
                                    const Q80Act *const *y0,
                                    int nt, float *out) {
    // Zen3 multi-token paths only where they beat the existing 1xT kernels on
    // real Zen 3 rows: Q3_K NT>=4 and Q2_K NT>=5 (TUFF_ZEN3_KQ); Q4_K NT=2..4
    // and Q5_K NT=1..4 (TUFF_ZEN3_Q45K). Everything else stays on the exact
    // previous code path.
    if (((qt == QT_Q3_K && nt >= 4) || (qt == QT_Q2_K && nt >= 5)) && zen3_kq_enabled()) {
        for (int p = 0; p < nt; p += 8) {
            const int nc = std::min(8, nt - p);
            if (qt == QT_Q3_K) {
                const auto *w = reinterpret_cast<const block_q3_K *>(row);
                if (nc <= 3) {
                    if      (nc == 1) dot_q3_K_q8_K_avx2_t<1>(n, w, yk + p, out + p);
                    else if (nc == 2) dot_q3_K_q8_K_avx2_t<2>(n, w, yk + p, out + p);
                    else              dot_q3_K_q8_K_avx2_t<3>(n, w, yk + p, out + p);
                } else {
                    switch (nc) {
                        case 4: dot_q3_K_q8_K_zen3_t<4>(n, w, yk + p, out + p); break;
                        case 5: dot_q3_K_q8_K_zen3_t<5>(n, w, yk + p, out + p); break;
                        case 6: dot_q3_K_q8_K_zen3_t<6>(n, w, yk + p, out + p); break;
                        case 7: dot_q3_K_q8_K_zen3_t<7>(n, w, yk + p, out + p); break;
                        default: dot_q3_K_q8_K_zen3_t<8>(n, w, yk + p, out + p); break;
                    }
                }
            } else {
                const auto *w = reinterpret_cast<const block_q2_K *>(row);
                if (nc <= 4) {
                    if      (nc == 1) dot_q2_K_q8_K_avx2_t<1>(n, w, yk + p, out + p);
                    else if (nc == 2) dot_q2_K_q8_K_avx2_t<2>(n, w, yk + p, out + p);
                    else if (nc == 3) dot_q2_K_q8_K_avx2_t<3>(n, w, yk + p, out + p);
                    else              dot_q2_K_q8_K_avx2_t<4>(n, w, yk + p, out + p);
                } else {
                    switch (nc) {
                        case 5: dot_q2_K_q8_K_zen3_t<5>(n, w, yk + p, out + p); break;
                        case 6: dot_q2_K_q8_K_zen3_t<6>(n, w, yk + p, out + p); break;
                        case 7: dot_q2_K_q8_K_zen3_t<7>(n, w, yk + p, out + p); break;
                        default: dot_q2_K_q8_K_zen3_t<8>(n, w, yk + p, out + p); break;
                    }
                }
            }
        }
        return;
    }
    if (qt == QT_Q4_K && iter3_q4k_enabled()) {
        const auto *w = reinterpret_cast<const block_q4_K *>(row);
        for (int p = 0; p < nt; p += 8) {
            switch (std::min(8, nt - p)) {
                case 1: q4k_dot_zen3_t<1>(n, w, yk + p, out + p); break;
                case 2: q4k_dot_zen3_t<2>(n, w, yk + p, out + p); break;
                case 3: q4k_dot_zen3_t<3>(n, w, yk + p, out + p); break;
                case 4: q4k_dot_zen3_t<4>(n, w, yk + p, out + p); break;
                case 5: q4k_dot_zen3_t<5>(n, w, yk + p, out + p); break;
                case 6: q4k_dot_zen3_t<6>(n, w, yk + p, out + p); break;
                case 7: q4k_dot_zen3_t<7>(n, w, yk + p, out + p); break;
                default: q4k_dot_zen3_t<8>(n, w, yk + p, out + p); break;
            }
        }
        return;
    }
    if (zen3_q45k_enabled() && nt >= 2 && nt <= 4) {
        if (qt == QT_Q4_K) {
            const auto *w = reinterpret_cast<const block_q4_K *>(row);
            switch (nt) {
                case 2: q4k_dot_zen3_t<2>(n, w, yk, out); break;
                case 3: q4k_dot_zen3_t<3>(n, w, yk, out); break;
                default: q4k_dot_zen3_t<4>(n, w, yk, out); break;
            }
            return;
        }
    }
    if (zen3_q45k_enabled() && nt >= 1 && nt <= 4 && qt == QT_Q5_K) {
        switch (nt) {
            case 1:
                if (q5k_dot_row_zen3<1>(n, row, yk, out)) return;
                break;
            case 2:
                if (q5k_dot_row_zen3<2>(n, row, yk, out)) return;
                break;
            case 3:
                if (q5k_dot_row_zen3<3>(n, row, yk, out)) return;
                break;
            default:
                if (q5k_dot_row_zen3<4>(n, row, yk, out)) return;
                break;
        }
    }
    if (zen3_iq_enabled() && (qt == QT_IQ3_S || qt == QT_IQ4_XS)) {
        for (int p = 0; p < nt; p += 8) {
            const int nc = std::min(8, nt - p);
            if (qt == QT_IQ3_S) {
                switch (nc) {
                    case 1: dot_iq3_s_q8_K_avx2_t<1>(n, row, yk + p, out + p); break;
                    case 2: dot_iq3_s_q8_K_avx2_t<2>(n, row, yk + p, out + p); break;
                    case 3: dot_iq3_s_q8_K_avx2_t<3>(n, row, yk + p, out + p); break;
                    case 4: dot_iq3_s_q8_K_avx2_t<4>(n, row, yk + p, out + p); break;
                    case 5: dot_iq3_s_q8_K_avx2_t<5>(n, row, yk + p, out + p); break;
                    case 6: dot_iq3_s_q8_K_avx2_t<6>(n, row, yk + p, out + p); break;
                    case 7: dot_iq3_s_q8_K_avx2_t<7>(n, row, yk + p, out + p); break;
                    default: dot_iq3_s_q8_K_avx2_t<8>(n, row, yk + p, out + p); break;
                }
            } else {
                switch (nc) {
                    case 1: dot_iq4_xs_q8_K_avx2_t<1>(n, row, yk + p, out + p); break;
                    case 2: dot_iq4_xs_q8_K_avx2_t<2>(n, row, yk + p, out + p); break;
                    case 3: dot_iq4_xs_q8_K_avx2_t<3>(n, row, yk + p, out + p); break;
                    case 4: dot_iq4_xs_q8_K_avx2_t<4>(n, row, yk + p, out + p); break;
                    case 5: dot_iq4_xs_q8_K_avx2_t<5>(n, row, yk + p, out + p); break;
                    case 6: dot_iq4_xs_q8_K_avx2_t<6>(n, row, yk + p, out + p); break;
                    case 7: dot_iq4_xs_q8_K_avx2_t<7>(n, row, yk + p, out + p); break;
                    default: dot_iq4_xs_q8_K_avx2_t<8>(n, row, yk + p, out + p); break;
                }
            }
        }
        return;
    }
    switch (qt) {
        case QT_Q3_K: {
            const auto *w = reinterpret_cast<const block_q3_K *>(row);
            if      (nt == 1) dot_q3_K_q8_K_avx2_t<1>(n, w, yk, out);
            else if (nt == 2) dot_q3_K_q8_K_avx2_t<2>(n, w, yk, out);
            else if (nt == 3) dot_q3_K_q8_K_avx2_t<3>(n, w, yk, out);
            else              dot_q3_K_q8_K_avx2_t<4>(n, w, yk, out);
            break;
        }
        case QT_Q2_K: {
            const auto *w = reinterpret_cast<const block_q2_K *>(row);
            if      (nt == 1) dot_q2_K_q8_K_avx2_t<1>(n, w, yk, out);
            else if (nt == 2) dot_q2_K_q8_K_avx2_t<2>(n, w, yk, out);
            else if (nt == 3) dot_q2_K_q8_K_avx2_t<3>(n, w, yk, out);
            else              dot_q2_K_q8_K_avx2_t<4>(n, w, yk, out);
            break;
        }
        case QT_Q2_0: {
            const auto *w = reinterpret_cast<const block_q2_0 *>(row);
            if      (nt == 1) dot_q2_0_q8_0_avx2_t<1>(n, w, y0, out);
            else if (nt == 2) dot_q2_0_q8_0_avx2_t<2>(n, w, y0, out);
            else if (nt == 3) dot_q2_0_q8_0_avx2_t<3>(n, w, y0, out);
            else              dot_q2_0_q8_0_avx2_t<4>(n, w, y0, out);
            break;
        }
        case QT_Q4_K: {
            const auto *w = reinterpret_cast<const block_q4_K *>(row);
            if      (nt == 1) dot_q4_K_q8_K_avx2_t<1>(n, w, yk, out);
            else if (nt == 2) dot_q4_K_q8_K_avx2_t<2>(n, w, yk, out);
            else if (nt == 3) dot_q4_K_q8_K_avx2_t<3>(n, w, yk, out);
            else              dot_q4_K_q8_K_avx2_t<4>(n, w, yk, out);
            break;
        }
        case QT_Q5_K: {
            const auto *w = reinterpret_cast<const block_q5_K *>(row);
            if      (nt == 1) dot_q5_K_q8_K_avx2_t<1>(n, w, yk, out);
            else if (nt == 2) dot_q5_K_q8_K_avx2_t<2>(n, w, yk, out);
            else if (nt == 3) dot_q5_K_q8_K_avx2_t<3>(n, w, yk, out);
            else              dot_q5_K_q8_K_avx2_t<4>(n, w, yk, out);
            break;
        }
        case QT_IQ3_S:
            for (int p = 0; p < nt; p += 4) {
                const int nc = std::min(4, nt - p);
                switch (nc) {
                    case 1: dot_iq3_s_q8_K_avx2_impl<1, false>(n, row, yk + p, out + p); break;
                    case 2: dot_iq3_s_q8_K_avx2_impl<2, false>(n, row, yk + p, out + p); break;
                    case 3: dot_iq3_s_q8_K_avx2_impl<3, false>(n, row, yk + p, out + p); break;
                    default: dot_iq3_s_q8_K_avx2_impl<4, false>(n, row, yk + p, out + p); break;
                }
            }
            break;
        case QT_IQ4_XS:
            for (int p = 0; p < nt; p += 4) {
                const int nc = std::min(4, nt - p);
                switch (nc) {
                    case 1: dot_iq4_xs_q8_K_avx2_impl<1, false>(n, row, yk + p, out + p); break;
                    case 2: dot_iq4_xs_q8_K_avx2_impl<2, false>(n, row, yk + p, out + p); break;
                    case 3: dot_iq4_xs_q8_K_avx2_impl<3, false>(n, row, yk + p, out + p); break;
                    default: dot_iq4_xs_q8_K_avx2_impl<4, false>(n, row, yk + p, out + p); break;
                }
            }
            break;
        case QT_IQ4_NL:
            for (int p = 0; p < nt; p += 4) {
                const int nc = std::min(4, nt - p);
                switch (nc) {
                    case 1: dot_iq4_nl_q8_K_avx2_t<1>(n, row, yk + p, out + p); break;
                    case 2: dot_iq4_nl_q8_K_avx2_t<2>(n, row, yk + p, out + p); break;
                    case 3: dot_iq4_nl_q8_K_avx2_t<3>(n, row, yk + p, out + p); break;
                    default: dot_iq4_nl_q8_K_avx2_t<4>(n, row, yk + p, out + p); break;
                }
            }
            break;
        default:
            for (int t = 0; t < nt; ++t) out[t] = 0.0f;
            break;
    }
}

struct UniqMiss {
    int   expert_id = -1;
    int   nt = 0;
    int   off = 0;
    int   tok[kMaxMoEVerifyT]{};
    float w[kMaxMoEVerifyT]{};
};

struct JobCtx {
    MoESpec                spec{};
    const uint8_t         *layer_base = nullptr;
    LayerExpDescCPU        desc{};
    size_t                 gate_rb = 0;
    size_t                 up_rb = 0;
    size_t                 down_rb = 0;
    int                    T = 0;
    int                    n_uniq = 0;
    bool                   dn_need_q8k = false;
    bool                   dn_need_q80 = false;
    UniqMiss               uniq[kMaxPairs]{};
    const block_q8_K      *x_q8k = nullptr;
    const Q80Act          *x_q80 = nullptr;
    float                 *acts = nullptr;      // [kMaxPairs * spec.inter]
    block_q8_K            *acts_q8k = nullptr;  // [kMaxPairs * (spec.inter / 256)]
    Q80Act                *acts_q80 = nullptr;  // [kMaxPairs]
    float                 *out_accum = nullptr; // [T * spec.n_embd]
    int                    gu_chunks_per_exp = 4;
    int                    dn_chunks = 16;
    bool                   v2 = false;          // TUFF_CPU_POOL_V2
    std::atomic<int>       next{0};             // one queue: gate/up tasks, then down tasks
    std::atomic<int>       exp_gu_done[kMaxPairs]{};
    std::atomic<int>       exp_ready[kMaxPairs]{};
};

static void run_job_worker(JobCtx *c) {
    const int n_embd = c->spec.n_embd;
    const int inter = c->spec.inter;
    const int gu_chunks = c->gu_chunks_per_exp;
    const int total_gu = c->n_uniq * gu_chunks;
    const int gu_rows_per_chunk = (inter + gu_chunks - 1) / gu_chunks;
    constexpr int kGuPrefetchRows = 2;
    constexpr int kDnPrefetchRows = 4;
    const bool zen3_kq = zen3_kq_enabled();
    const bool zen3_gu = zen3_kq &&
        (c->desc.gate_qtype == QT_Q3_K || c->desc.gate_qtype == QT_Q2_K) &&
        (c->desc.up_qtype == QT_Q3_K || c->desc.up_qtype == QT_Q2_K);
    const bool zen3_dn = zen3_kq &&
        (c->desc.down_qtype == QT_Q3_K || c->desc.down_qtype == QT_Q2_K);
    const bool zen3_iq = zen3_iq_enabled();
    const auto iq_t8 = [](uint32_t qt) {
        return qt == QT_IQ3_S || qt == QT_IQ4_XS;
    };
    const bool zen3_gu_iq = zen3_iq &&
        iq_t8(c->desc.gate_qtype) && iq_t8(c->desc.up_qtype);
    const bool zen3_dn_iq = zen3_iq && iq_t8(c->desc.down_qtype);
    const int gu_tok_chunk = (zen3_gu || zen3_gu_iq) ? 8 : 4;
    const bool q4k_dn8 = iter3_q4k_enabled() && c->desc.down_qtype == QT_Q4_K;
    const int dn_tok_chunk = (zen3_dn || zen3_dn_iq || q4k_dn8) ? 8 : 4;
    const bool zen3_q45k = zen3_q45k_enabled();
    const bool zen3_gu45k = zen3_q45k && n_embd == Q4_N_EMBD &&
        inter == Q4_INTER && c->desc.gate_qtype == c->desc.up_qtype &&
        (c->desc.gate_qtype == QT_Q4_K || c->desc.gate_qtype == QT_Q5_K) &&
        c->desc.gate_bytes == c->desc.up_bytes;
    alignas(32) float zen3_down_buf[8][kMaxMoEEmbd];

    // Phase A: Gate + Up + SiLU (1 weight load reused across all nt tokens of expert u)
    int task;
    for (;;) {
        task = c->next.fetch_add(1, std::memory_order_relaxed);
        if (task >= total_gu) break;
        const int u = task / gu_chunks;
        const int ch = task % gu_chunks;
        const int r0 = ch * gu_rows_per_chunk;
        const int r1 = std::min(inter, r0 + gu_rows_per_chunk);

        const UniqMiss &um = c->uniq[u];
        const int nt = um.nt;
        const uint8_t *exp_ptr = c->layer_base + static_cast<size_t>(um.expert_id) * c->desc.expert_stride;
        const uint8_t *gw = exp_ptr;
        const uint8_t *uw = exp_ptr + c->desc.gate_bytes;

        const block_q8_K *yk[kMaxMoEVerifyT];
        const Q80Act *y0[kMaxMoEVerifyT];
        for (int p = 0; p < nt; ++p) {
            yk[p] = c->x_q8k + um.tok[p] * (n_embd / kQK_K);
            y0[p] = &c->x_q80[um.tok[p]];
        }

        bool gu_fast = false;
        if (zen3_gu45k && r1 - r0 >= 8) {
            bool ok = true;
            for (int p0 = 0; p0 < nt && ok; p0 += 4) {
                const int nc = std::min(4, nt - p0);
                const block_q8_K *act_chunk[4];
                float *ff[4];
                for (int p = 0; p < nc; ++p) {
                    act_chunk[p] = yk[p0 + p];
                    ff[p] = c->acts + static_cast<size_t>(um.off + p0 + p) * inter;
                }
                if (c->desc.gate_qtype == QT_Q4_K) {
                    ok = q4k_gu_rows_strip_zen3(gw, uw, c->gate_rb, c->up_rb, n_embd,
                                                act_chunk, nc, ff, r0, r1);
                } else {
                    ok = q5k_rows_zen3(gw, c->gate_rb, c->desc.gate_bytes, n_embd,
                                       act_chunk, nc, ff, r0, r1);
                }
            }
            gu_fast = ok;
        }
        if (!gu_fast) {
            float g_out[kMaxMoEVerifyT];
            float u_out[kMaxMoEVerifyT];
            for (int r = r0; r < r1; ++r) {
                if (r + kGuPrefetchRows < r1) {
                    const size_t pr = static_cast<size_t>(r + kGuPrefetchRows);
                    prefetch_row_t0(gw + pr * c->gate_rb, c->gate_rb);
                    prefetch_row_t0(uw + pr * c->up_rb, c->up_rb);
                }
                const uint8_t *g_row = gw + static_cast<size_t>(r) * c->gate_rb;
                const uint8_t *u_row = uw + static_cast<size_t>(r) * c->up_rb;
                for (int p0 = 0; p0 < nt; p0 += gu_tok_chunk) {
                    const int nc = std::min(gu_tok_chunk, nt - p0);
                    dot_row_dispatch(c->desc.gate_qtype, n_embd, g_row,
                                     yk + p0, y0 + p0, nc, g_out + p0);
                    dot_row_dispatch(c->desc.up_qtype, n_embd, u_row,
                                     yk + p0, y0 + p0, nc, u_out + p0);
                }
                for (int p = 0; p < nt; ++p) {
                    c->acts[static_cast<size_t>(um.off + p) * inter + r] = silu_f32(g_out[p]) * u_out[p];
                }
            }
        }

        if (c->exp_gu_done[u].fetch_add(1, std::memory_order_acq_rel) + 1 == gu_chunks) {
            for (int p = 0; p < nt; ++p) {
                const int pidx = um.off + p;
                const float *ap = c->acts + static_cast<size_t>(pidx) * inter;
                if (c->dn_need_q8k) {
                    quantize_row_q8_K(ap, c->acts_q8k + static_cast<size_t>(pidx) * (inter / kQK_K), inter);
                }
                if (c->dn_need_q80) {
                    quantize_row_q8_0(ap, &c->acts_q80[pidx], inter);
                }
            }
            c->exp_ready[u].store(1, std::memory_order_release);
        }
    }

    // Phase B: Down + deterministic accumulation into strictly disjoint [r0, r1) slices
    const int dn_chunks = c->dn_chunks;
    const int dn_rows_per_chunk = (n_embd + dn_chunks - 1) / dn_chunks;
    const size_t dn_off = c->desc.gate_bytes + c->desc.up_bytes;

    // emit(p, r, v): value v of down row r for the p-th token of expert u.
    const auto down_rows = [&](int u, int r0, int r1, auto &&emit) {
        const UniqMiss &um = c->uniq[u];
        const int nt = um.nt;
        const uint8_t *dw = c->layer_base
                          + static_cast<size_t>(um.expert_id) * c->desc.expert_stride
                          + dn_off;
        // Warm L2 with the first rows of the next random expert while this one computes.
        if (u + 1 < c->n_uniq) {
            const UniqMiss &umn = c->uniq[u + 1];
            const uint8_t *dwn = c->layer_base
                               + static_cast<size_t>(umn.expert_id) * c->desc.expert_stride
                               + dn_off;
            for (int k = 0; k < kDnPrefetchRows && r0 + k < r1; ++k) {
                prefetch_row_t1(dwn + static_cast<size_t>(r0 + k) * c->down_rb, c->down_rb);
            }
        }

        const block_q8_K *yk[kMaxMoEVerifyT];
        const Q80Act *y0[kMaxMoEVerifyT];
        for (int p = 0; p < nt; ++p) {
            const int pidx = um.off + p;
            yk[p] = c->acts_q8k + static_cast<size_t>(pidx) * (inter / kQK_K);
            y0[p] = &c->acts_q80[pidx];
        }

        if (zen3_q45k && n_embd == Q4_N_EMBD && inter == Q4_INTER &&
            (c->desc.down_qtype == QT_Q4_K || c->desc.down_qtype == QT_Q5_K) &&
            (q4k_dn8 ? nt <= 8 : nt >= 2 && nt <= 4)) {
            float *dptr[8] = {zen3_down_buf[0], zen3_down_buf[1],
                              zen3_down_buf[2], zen3_down_buf[3],
                              zen3_down_buf[4], zen3_down_buf[5],
                              zen3_down_buf[6], zen3_down_buf[7]};
            const bool ok = c->desc.down_qtype == QT_Q4_K
                ? q4k_rows_zen3(dw, c->down_rb, inter, yk, nt, dptr, r0, r1)
                : q5k_rows_zen3(dw, c->down_rb, 0, inter, yk, nt, dptr, r0, r1);
            if (ok) {
                for (int r = r0; r < r1; ++r)
                    for (int p = 0; p < nt; ++p) emit(p, r, dptr[p][r]);
                return;
            }
        }

        float d_out[kMaxMoEVerifyT];
        for (int r = r0; r < r1; ++r) {
            if (r + kDnPrefetchRows < r1) {
                const size_t pr = static_cast<size_t>(r + kDnPrefetchRows);
                prefetch_row_t0(dw + pr * c->down_rb, c->down_rb);
            }
            const uint8_t *d_row = dw + static_cast<size_t>(r) * c->down_rb;
            for (int p0 = 0; p0 < nt; p0 += dn_tok_chunk) {
                const int nc = std::min(dn_tok_chunk, nt - p0);
                dot_row_dispatch(c->desc.down_qtype, inter, d_row,
                                 yk + p0, y0 + p0, nc, d_out + p0);
            }
            for (int p = 0; p < nt; ++p) emit(p, r, d_out[p]);
        }
    };

    for (; task < total_gu + dn_chunks; task = c->next.fetch_add(1, std::memory_order_relaxed)) {
        const int r0 = (task - total_gu) * dn_rows_per_chunk;
        const int r1 = std::min(n_embd, r0 + dn_rows_per_chunk);
        if (!c->v2) {
            for (int u = 0; u < c->n_uniq; ++u) {
                while (c->exp_ready[u].load(std::memory_order_acquire) == 0) _mm_pause();
                const UniqMiss &um = c->uniq[u];
                down_rows(u, r0, r1, [&](int p, int r, float v) {
                    c->out_accum[static_cast<size_t>(um.tok[p]) * n_embd + r] += um.w[p] * v;
                });
            }
            continue;
        }
        // Take experts as they become ready, then sum in expert order so the result does not depend on timing.
        alignas(32) float rows[kMaxPairs][kMaxDnRows];
        bool done[kMaxPairs] = {};
        for (int left = c->n_uniq; left > 0;) {
            const int before = left;
            for (int u = 0; u < c->n_uniq; ++u) {
                if (done[u] || c->exp_ready[u].load(std::memory_order_acquire) == 0) continue;
                const int off = c->uniq[u].off;
                down_rows(u, r0, r1, [&](int p, int r, float v) { rows[off + p][r - r0] = v; });
                done[u] = true;
                --left;
            }
            if (left == before) _mm_pause();
        }
        for (int u = 0; u < c->n_uniq; ++u) {
            const UniqMiss &um = c->uniq[u];
            for (int p = 0; p < um.nt; ++p) {
                float *out = c->out_accum + static_cast<size_t>(um.tok[p]) * n_embd;
                for (int r = r0; r < r1; ++r) out[r] += um.w[p] * rows[um.off + p][r - r0];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Prefill Q3_K / Q2_K: unpack kPfRows weight rows once, then run all nt tokens
// against them. Integer block sums are exact per lane and the float ops per token
// are those of the 1xT kernels above, so outputs are bit-identical to them.
// -----------------------------------------------------------------------------
constexpr int kPfRows  = 4;
constexpr int kPfMinNt = 4;

struct PfBlk {
    __m256i w[8];  // int8 weights: Q3_K signed [-4,3], Q2_K [0,3]
    __m256i sc[8]; // int16 group scales
    __m256i adj;   // Q3_K: int32 offset from biasing y by 128; Q2_K: int16 mins
    float   dw, dm;
};

static inline void unpack_row(const block_q3_K *x, int nb, PfBlk *out) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m1 = _mm256_set1_epi8(1);
    for (int i = 0; i < nb; ++i) {
        PfBlk &o = out[i];
        o.dw = fp16_to_fp32(x[i].d);
        uint32_t aux[3];
        std::memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
            static_cast<int>(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            static_cast<int>(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            static_cast<int>((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            static_cast<int>((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, _mm_set1_epi8(32));
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i ls = _mm256_extracti128_si256(all_scales, 0);
        const __m128i hs = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = { set_m128i(ls, ls), set_m128i(hs, hs) };

        const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].hmask));
        __m256i adj = _mm256_setzero_si256();
        for (int c = 0; c < 8; ++c) {
            const __m256i q3bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].qs + (c / 4) * 32));
            const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(q3bits, (c % 4) * 2), m3);
            const __m256i hi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hbits, c), m1), 2);
            o.w[c] = _mm256_sub_epi8(_mm256_or_si256(lo, hi), _mm256_set1_epi8(4));
            o.sc[c] = _mm256_shuffle_epi8(scales[c / 4], get_scale_shuffle_q3k(c % 4));
            adj = _mm256_add_epi32(adj, _mm256_madd_epi16(
                o.sc[c], _mm256_maddubs_epi16(_mm256_set1_epi8(-128), o.w[c])));
        }
        o.adj = adj;
    }
}

static inline void unpack_row(const block_q2_K *x, int nb, PfBlk *out) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    for (int i = 0; i < nb; ++i) {
        PfBlk &o = out[i];
        o.dw = fp16_to_fp32(x[i].d);
        o.dm = -fp16_to_fp32(x[i].dmin);
        const __m128i ms = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x[i].scales));
        o.adj = _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(ms, 4), m4));
        const __m256i all_sc = _mm256_cvtepi8_epi16(_mm_and_si128(ms, m4));
        const __m128i ls = _mm256_extracti128_si256(all_sc, 0);
        const __m128i hs = _mm256_extracti128_si256(all_sc, 1);
        const __m256i scales[2] = { set_m128i(ls, ls), set_m128i(hs, hs) };
        for (int c = 0; c < 8; ++c) {
            const __m256i q2bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].qs + (c / 4) * 32));
            o.w[c] = _mm256_and_si256(_mm256_srli_epi16(q2bits, (c % 4) * 2), m3);
            o.sc[c] = _mm256_shuffle_epi8(scales[c / 4], get_scale_shuffle_q3k(c % 4));
        }
    }
}

// Token t reads activation blocks y + (tok ? tok[t] : t) * nb; out[r * stride + t].
template <bool Q3, int R>
static inline void dot_unpacked(const PfBlk (*rows)[kPfMaxNb], int nb,
                                const block_q8_K *y, const int *tok, int nt,
                                float *__restrict out, int stride) {
    const __m256i sign = _mm256_set1_epi8(-128);
    for (int t = 0; t < nt; ++t) {
        const block_q8_K *yt = y + static_cast<size_t>(tok ? tok[t] : t) * nb;
        __m256 acc[R];
        for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            __m256i sumi[R];
            for (int r = 0; r < R; ++r) sumi[r] = _mm256_setzero_si256();
            if (!Q3) {
                const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yt[i].bsums));
                for (int r = 0; r < R; ++r) {
                    acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(rows[r][i].dm * yt[i].d),
                                             _mm256_cvtepi32_ps(_mm256_madd_epi16(rows[r][i].adj, bsums)),
                                             acc[r]);
                }
            }
            #pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                __m256i q8v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yt[i].qs + c * 32));
                if (Q3) q8v = _mm256_xor_si256(q8v, sign); // unsigned y + 128
                #pragma GCC unroll 4
                for (int r = 0; r < R; ++r) {
                    const __m256i p = Q3 ? _mm256_maddubs_epi16(q8v, rows[r][i].w[c])
                                         : _mm256_maddubs_epi16(rows[r][i].w[c], q8v);
                    sumi[r] = _mm256_add_epi32(sumi[r], _mm256_madd_epi16(rows[r][i].sc[c], p));
                    asm("" : "+x"(sumi[r])); // GCC otherwise spills every partial sum
                }
            }
            for (int r = 0; r < R; ++r) {
                if (Q3) sumi[r] = _mm256_sub_epi32(sumi[r], rows[r][i].adj);
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(rows[r][i].dw * yt[i].d),
                                         _mm256_cvtepi32_ps(sumi[r]), acc[r]);
            }
        }
        for (int r = 0; r < R; ++r) out[r * stride + t] = hsum_float_8(acc[r]);
    }
}

template <bool Q3, class Block>
static inline void dot_tile_unpacked(int nb, const uint8_t *row, size_t rb, int nr,
                                     const block_q8_K *y, const int *tok, int nt,
                                     float *out, int stride) {
    PfBlk rows[kPfRows][kPfMaxNb];
    for (int r = 0; r < nr; ++r) {
        unpack_row(reinterpret_cast<const Block *>(row + r * rb), nb, rows[r]);
    }
    if (nr == kPfRows) {
        dot_unpacked<Q3, kPfRows>(rows, nb, y, tok, nt, out, stride);
    } else {
        for (int r = 0; r < nr; ++r) {
            dot_unpacked<Q3, 1>(rows + r, nb, y, tok, nt, out + r * stride, stride);
        }
    }
}

// -----------------------------------------------------------------------------
// Prefill IQ3_S / IQ4_XS: unpack kPfRows weight rows once, then run all nt
// tokens against them.  IQ3_S stores signed int8 weights and biases the Q8_K
// activation by 128 (y ^ 0x80) in maddubs, subtracting the weight-only bias
// exact in int32.  IQ4_XS stores |w| + signed w because |w| <= 127 with a
// biased activation would overflow int16 maddubs.  Integer lanes and per-block
// FP32 FMA order match the 1xT kernels, so outputs are bit-identical.
// -----------------------------------------------------------------------------
struct Iq3sPfBlk {
    __m256i w[8];
    __m256i sc[8];
    __m256i adj;
    float   dw;
};

struct Iq4xsPfBlk {
    __m256i g_abs[8];
    __m256i w[8];
    int16_t sc[8];
    float   dw;
};

static inline void unpack_row_iq3s(const uint8_t *row, int nb, Iq3sPfBlk *out) {
    const __m256i bias128 = _mm256_set1_epi8(-128);
    for (int i = 0; i < nb; ++i) {
        const uint8_t *blk = row + static_cast<size_t>(i) * 110;
        Iq3sPfBlk &o = out[i];
        o.dw = fp16_to_fp32(iq_load_u16(blk));
        __m256i adj = _mm256_setzero_si256();
        #pragma GCC unroll 8
        for (int k = 0; k < 8; ++k) {
            const int j = k >> 1;
            const int half = k & 1;
            const uint8_t *q = blk + 2 + 8 * k;
            const uint32_t h = blk[66 + k];
            alignas(16) uint16_t sp[8];
            _mm_storeu_si128(
                reinterpret_cast<__m128i *>(sp),
                _mm_unpacklo_epi8(
                    _mm_cvtsi64_si128(static_cast<long long>(iq_load_u64(q))),
                    _mm_cvtsi64_si128(static_cast<long long>(iq3s_hi_spread_opt(h)))));
            const __m256i g = _mm256_set_epi32(
                static_cast<int>(kIq3sGrid[sp[7]]),
                static_cast<int>(kIq3sGrid[sp[6]]),
                static_cast<int>(kIq3sGrid[sp[5]]),
                static_cast<int>(kIq3sGrid[sp[4]]),
                static_cast<int>(kIq3sGrid[sp[3]]),
                static_cast<int>(kIq3sGrid[sp[2]]),
                static_cast<int>(kIq3sGrid[sp[1]]),
                static_cast<int>(kIq3sGrid[sp[0]]));
            const __m256i sgn = iq_sgn_vec_at(blk + 74 + 4 * k);
            const __m256i w = _mm256_sign_epi8(g, sgn);
            const int scv = (blk[106 + j] >> (4 * half)) & 15;
            const __m256i sc = _mm256_set1_epi16(static_cast<short>(2 * scv + 1));
            o.w[k] = w;
            o.sc[k] = sc;
            adj = _mm256_add_epi32(
                adj, _mm256_madd_epi16(_mm256_maddubs_epi16(bias128, w), sc));
        }
        o.adj = adj;
    }
}

static inline void unpack_row_iq4xs(const uint8_t *row, int nb, Iq4xsPfBlk *out) {
    const __m128i values = _mm_loadu_si128(
        reinterpret_cast<const __m128i *>(kIq4Values));
    for (int i = 0; i < nb; ++i) {
        const uint8_t *blk = row + static_cast<size_t>(i) * 136;
        Iq4xsPfBlk &o = out[i];
        o.dw = fp16_to_fp32(iq_load_u16(blk));
        const uint16_t sh = iq_load_u16(blk + 2);
        #pragma GCC unroll 8
        for (int s = 0; s < 8; ++s) {
            __m256i g_abs;
            const __m256i w = iq4_nl_decode32_signed(
                values, blk + 8 + 16 * s, g_abs);
            const int ls = ((blk[4 + (s >> 1)] >> (4 * (s & 1))) & 15) |
                           (((sh >> (2 * s)) & 3) << 4);
            o.g_abs[s] = g_abs;
            o.w[s] = w;
            o.sc[s] = static_cast<int16_t>(ls - 32);
        }
    }
}

template <int R>
static inline void dot_unpacked_iq3s(const Iq3sPfBlk (*rows)[kPfMaxNb], int nb,
                                     const block_q8_K *y, const int *tok, int nt,
                                     float *__restrict out, int stride) {
    const __m256i bias = _mm256_set1_epi8(-128);
    for (int t = 0; t < nt; ++t) {
        const block_q8_K *yt = y + static_cast<size_t>(tok ? tok[t] : t) * nb;
        __m256 acc[R];
        for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            __m256i sumi[R];
            for (int r = 0; r < R; ++r) sumi[r] = _mm256_setzero_si256();
            #pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                __m256i q8v = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(yt[i].qs + 32 * k));
                q8v = _mm256_xor_si256(q8v, bias);
                #pragma GCC unroll 4
                for (int r = 0; r < R; ++r) {
                    const __m256i p = _mm256_maddubs_epi16(q8v, rows[r][i].w[k]);
                    sumi[r] = _mm256_add_epi32(
                        sumi[r], _mm256_madd_epi16(p, rows[r][i].sc[k]));
                    asm("" : "+x"(sumi[r]));
                }
            }
            for (int r = 0; r < R; ++r) {
                sumi[r] = _mm256_sub_epi32(sumi[r], rows[r][i].adj);
                acc[r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(rows[r][i].dw * yt[i].d),
                    _mm256_cvtepi32_ps(sumi[r]), acc[r]);
            }
        }
        for (int r = 0; r < R; ++r) out[r * stride + t] = hsum_float_8(acc[r]);
    }
}

// One unpacked IQ4_XS weight row against K token activations: weights are
// loaded once per 32-value chunk and reused across the K tokens (K=4 keeps
// 4 int32 block sums + 4 FP32 accumulators live without spilling).
template <int K>
static inline void dot_row_iq4xs_tokens(const Iq4xsPfBlk *row, int nb,
                                        const block_q8_K *const *yt,
                                        float *__restrict dst) {
    __m256 acc[K];
    for (int t = 0; t < K; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        __m256i sumi[K];
        for (int t = 0; t < K; ++t) sumi[t] = _mm256_setzero_si256();
        #pragma GCC unroll 8
        for (int s = 0; s < 8; ++s) {
            const __m256i w = row[i].w[s];
            const __m256i g_abs = row[i].g_abs[s];
            const __m256i sc = _mm256_set1_epi16(row[i].sc[s]);
            #pragma GCC unroll 4
            for (int t = 0; t < K; ++t) {
                const __m256i q8v = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(yt[t][i].qs + 32 * s));
                const __m256i ys = _mm256_sign_epi8(q8v, w);
                const __m256i p = _mm256_maddubs_epi16(g_abs, ys);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p, sc));
                asm("" : "+x"(sumi[t]));
            }
        }
        const float dw = row[i].dw;
        for (int t = 0; t < K; ++t) {
            acc[t] = _mm256_fmadd_ps(
                _mm256_set1_ps(dw * yt[t][i].d),
                _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < K; ++t) dst[t] = hsum_float_8(acc[t]);
}

static inline void dot_tile_iq3s(int nb, const uint8_t *row, size_t rb, int nr,
                                 const block_q8_K *y, const int *tok, int nt,
                                 float *out, int stride) {
    Iq3sPfBlk rows[kPfRows][kPfMaxNb];
    for (int r = 0; r < nr; ++r)
        unpack_row_iq3s(row + r * rb, nb, rows[r]);
    if (nr == kPfRows) {
        dot_unpacked_iq3s<kPfRows>(rows, nb, y, tok, nt, out, stride);
    } else {
        for (int r = 0; r < nr; ++r)
            dot_unpacked_iq3s<1>(rows + r, nb, y, tok, nt, out + r * stride, stride);
    }
}

static inline void dot_tile_iq4xs(int nb, const uint8_t *row, size_t rb, int nr,
                                  const block_q8_K *y, const int *tok, int nt,
                                  float *out, int stride) {
    Iq4xsPfBlk rows[kPfRows][kPfMaxNb];
    for (int r = 0; r < nr; ++r)
        unpack_row_iq4xs(row + r * rb, nb, rows[r]);
    for (int r = 0; r < nr; ++r) {
        float *dst = out + r * stride;
        int t0 = 0;
        for (; t0 + 4 <= nt; t0 += 4) {
            const block_q8_K *yt[4];
            for (int k = 0; k < 4; ++k)
                yt[k] = y + static_cast<size_t>(tok ? tok[t0 + k] : t0 + k) * nb;
            dot_row_iq4xs_tokens<4>(rows[r], nb, yt, dst + t0);
        }
        for (; t0 < nt; ++t0) {
            const block_q8_K *yt[1] = {
                y + static_cast<size_t>(tok ? tok[t0] : t0) * nb };
            dot_row_iq4xs_tokens<1>(rows[r], nb, yt, dst + t0);
        }
    }
}

// -----------------------------------------------------------------------------
// Prefill Q4_K: unpack kPfRows weight rows once, then run all nt tokens against
// them. The FP32 FMA and horizontal-sum order is that of q4k_dot_zen3_t, so
// outputs are bit-identical to it. u4 x i8 maddubs pairs stay within int16.
// -----------------------------------------------------------------------------
struct Q4kPfBlk {
    __m256i w[8];  // u8 codes [0,15]
    __m256i sc[8]; // int16 group scales
    __m128i mm;    // int16 group mins
    float   dw, dm;
};

static inline void unpack_row_q4k(const block_q4_K *x, int nb, Q4kPfBlk *out) {
    const __m256i lowmask = _mm256_set1_epi8(15);
    for (int i = 0; i < nb; ++i) {
        Q4kPfBlk &o = out[i];
        o.dw = fp16_to_fp32(x[i].d);
        o.dm = -fp16_to_fp32(x[i].dmin);
        const __m128i sm = q45k_unpack_scales(x[i].scales);
        const __m256i sc = _mm256_broadcastsi128_si256(sm);
        o.mm = _mm_cvtepu8_epi16(_mm_srli_si128(sm, 8));
        for (int g = 0; g < 4; ++g) {
            const __m256i raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(x[i].qs + 32 * g));
            o.w[2 * g] = _mm256_and_si256(raw, lowmask);
            o.w[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), lowmask);
            o.sc[2 * g] = _mm256_shuffle_epi8(sc, _mm256_set1_epi16(short(0x8000 + g * 2)));
            o.sc[2 * g + 1] = _mm256_shuffle_epi8(sc, _mm256_set1_epi16(short(0x8001 + g * 2)));
        }
    }
}

template <int R>
static inline void dot_unpacked_q4k(const Q4kPfBlk (*rows)[kPfMaxNb], int nb,
                                    const block_q8_K *y, const int *tok, int nt,
                                    float *__restrict out, int stride) {
    for (int t = 0; t < nt; ++t) {
        const block_q8_K *yt = y + static_cast<size_t>(tok ? tok[t] : t) * nb;
        __m256 acc[R];
        __m128 accm[R];
        for (int r = 0; r < R; ++r) {
            acc[r] = _mm256_setzero_ps();
            accm[r] = _mm_setzero_ps();
        }
        for (int i = 0; i < nb; ++i) {
            __m256i sumi[R];
            for (int r = 0; r < R; ++r) sumi[r] = _mm256_setzero_si256();
            #pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                const __m256i q8v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yt[i].qs + c * 32));
                #pragma GCC unroll 4
                for (int r = 0; r < R; ++r) {
                    sumi[r] = _mm256_add_epi32(sumi[r], q45k_madd_group(rows[r][i].w[c], q8v, rows[r][i].sc[c]));
                    asm("" : "+x"(sumi[r])); // GCC otherwise spills every partial sum
                }
            }
            const __m128i pairs = q45k_unpack_min_pairs(yt[i]);
            for (int r = 0; r < R; ++r) {
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(rows[r][i].dw * yt[i].d),
                                         _mm256_cvtepi32_ps(sumi[r]), acc[r]);
                accm[r] = _mm_fmadd_ps(_mm_set1_ps(rows[r][i].dm * yt[i].d),
                                       _mm_cvtepi32_ps(_mm_madd_epi16(pairs, rows[r][i].mm)), accm[r]);
            }
        }
        for (int r = 0; r < R; ++r) out[r * stride + t] = hsum_float_8(acc[r]) + hsum_float_4(accm[r]);
    }
}

static inline void dot_tile_q4k(int nb, const uint8_t *row, size_t rb, int nr,
                                const block_q8_K *y, const int *tok, int nt,
                                float *out, int stride) {
    Q4kPfBlk rows[kPfRows][kPfMaxNb];
    for (int r = 0; r < nr; ++r)
        unpack_row_q4k(reinterpret_cast<const block_q4_K *>(row + r * rb), nb, rows[r]);
    if (nr == kPfRows) {
        dot_unpacked_q4k<kPfRows>(rows, nb, y, tok, nt, out, stride);
    } else {
        for (int r = 0; r < nr; ++r)
            dot_unpacked_q4k<1>(rows + r, nb, y, tok, nt, out + r * stride, stride);
    }
}

// nr (<= kPfRows) consecutive weight rows against nt tokens: out[r * stride + t].
static inline void dot_tile(uint32_t qt, int n, const uint8_t *row, size_t rb, int nr,
                            const block_q8_K *y, const Q80Act *yq0, const int *tok, int nt,
                            float *out, int stride) {
    const int nb = n / kQK_K;
    if (nt >= kPfMinNt && nb <= kPfMaxNb && qt == QT_Q3_K) {
        dot_tile_unpacked<true, block_q3_K>(n / kQK_K, row, rb, nr, y, tok, nt, out, stride);
        return;
    }
    if (nt >= kPfMinNt && nb <= kPfMaxNb && qt == QT_Q2_K) {
        dot_tile_unpacked<false, block_q2_K>(n / kQK_K, row, rb, nr, y, tok, nt, out, stride);
        return;
    }
    if (iter3_q4k_enabled() && nt >= kPfMinNt && nb <= kPfMaxNb && qt == QT_Q4_K) {
        dot_tile_q4k(nb, row, rb, nr, y, tok, nt, out, stride);
        return;
    }
    if (zen3_iq_enabled() && nt >= kPfMinNt && nb <= kPfMaxNb &&
        (qt == QT_IQ3_S || qt == QT_IQ4_XS)) {
        if (qt == QT_IQ3_S)
            dot_tile_iq3s(nb, row, rb, nr, y, tok, nt, out, stride);
        else
            dot_tile_iq4xs(nb, row, rb, nr, y, tok, nt, out, stride);
        return;
    }
    for (int r = 0; r < nr; ++r) {
        for (int p0 = 0; p0 < nt; p0 += 4) {
            const int nc = std::min(4, nt - p0);
            const block_q8_K *yk[4];
            const Q80Act *y0[4];
            for (int p = 0; p < nc; ++p) {
                const int t = tok ? tok[p0 + p] : p0 + p;
                yk[p] = y + static_cast<size_t>(t) * (n / kQK_K);
                y0[p] = &yq0[t];
            }
            dot_row_dispatch(qt, n, row + r * rb, yk, y0, nc, out + r * stride + p0);
        }
    }
}

// -----------------------------------------------------------------------------
// Chunked-prefill batch job: each unique missing expert is staged once per call
// (pair list grouped by expert), reused across all nt assigned tokens.
// Kept separate from the decode JobCtx/run_job_worker path above so the decode
// path stays byte-for-byte identical.
// -----------------------------------------------------------------------------
constexpr int kPfMaxPairs = kMaxMoEPfChunk * kMaxMoETopK;

struct PrefillUniq {
    int expert_id = -1;
    int off = 0;
    int nt = 0;
};

struct PrefillJobCtx {
    MoESpec                spec{};
    const uint8_t         *layer_base = nullptr;
    LayerExpDescCPU        desc{};
    size_t                 gate_rb = 0;
    size_t                 up_rb = 0;
    size_t                 down_rb = 0;
    int                    T = 0;
    int                    n_uniq = 0;
    int                    total_pairs = 0;
    bool                   dn_need_q8k = false;
    bool                   dn_need_q80 = false;
    PrefillUniq            uniq[kMaxMoEExperts]{};
    int                   *pair_tok = nullptr;  // [total_pairs]
    float                 *pair_w = nullptr;    // [total_pairs]
    const block_q8_K      *x_q8k = nullptr;
    const Q80Act          *x_q80 = nullptr;
    float                 *acts = nullptr;      // [kPfMaxPairs * spec.inter]
    block_q8_K            *acts_q8k = nullptr;  // [kPfMaxPairs * (spec.inter / 256)]
    Q80Act                *acts_q80 = nullptr;  // [kPfMaxPairs]
    float                 *out_accum = nullptr; // [T * spec.n_embd]
    int                    gu_chunks_per_exp = 4;
    int                    dn_chunks = 32;
    std::atomic<int>       phase_gu{0};
    std::atomic<int>       phase_dn{0};
    std::atomic<int>       exp_gu_done[kMaxMoEExperts]{};
    std::atomic<int>       exp_ready[kMaxMoEExperts]{};
};

static void run_prefill_worker(PrefillJobCtx *c) {
    const int n_embd = c->spec.n_embd;
    const int inter = c->spec.inter;
    const int gu_chunks = c->gu_chunks_per_exp;
    const int total_gu = c->n_uniq * gu_chunks;
    const int gu_rows_per_chunk = (inter + gu_chunks - 1) / gu_chunks;
    constexpr int kPfTokTile = 128; // bounds the stack buffers; 128 tokens of y stay in L2
    constexpr int kDnPrefetchRows = 4;

    // Phase A: Gate + Up + SiLU (weight rows read once, reused across all nt tokens)
    for (;;) {
        const int task = c->phase_gu.fetch_add(1, std::memory_order_relaxed);
        if (task >= total_gu) break;
        const int u = task / gu_chunks;
        const int ch = task % gu_chunks;
        const int r0 = ch * gu_rows_per_chunk;
        const int r1 = std::min(inter, r0 + gu_rows_per_chunk);

        const PrefillUniq &um = c->uniq[u];
        const int nt = um.nt;
        const uint8_t *exp_ptr = c->layer_base + static_cast<size_t>(um.expert_id) * c->desc.expert_stride;
        const uint8_t *gw = exp_ptr;
        const uint8_t *uw = exp_ptr + c->desc.gate_bytes;

        for (int p0 = 0; p0 < nt; p0 += kPfTokTile) {
            const int nc = std::min(kPfTokTile, nt - p0);
            const int *tok = c->pair_tok + um.off + p0;
            for (int r = r0; r < r1; r += kPfRows) {
                const int nr = std::min(kPfRows, r1 - r);
                for (int k = r + kPfRows; k < std::min(r + 2 * kPfRows, r1); ++k) {
                    prefetch_row_t0(gw + static_cast<size_t>(k) * c->gate_rb, c->gate_rb);
                    prefetch_row_t0(uw + static_cast<size_t>(k) * c->up_rb, c->up_rb);
                }
                float g_out[kPfRows][kPfTokTile];
                float u_out[kPfRows][kPfTokTile];
                dot_tile(c->desc.gate_qtype, n_embd, gw + static_cast<size_t>(r) * c->gate_rb,
                         c->gate_rb, nr, c->x_q8k, c->x_q80, tok, nc, g_out[0], kPfTokTile);
                dot_tile(c->desc.up_qtype, n_embd, uw + static_cast<size_t>(r) * c->up_rb,
                         c->up_rb, nr, c->x_q8k, c->x_q80, tok, nc, u_out[0], kPfTokTile);
                for (int k = 0; k < nr; ++k) {
                    for (int p = 0; p < nc; ++p) {
                        c->acts[static_cast<size_t>(um.off + p0 + p) * inter + r + k] =
                            silu_f32(g_out[k][p]) * u_out[k][p];
                    }
                }
            }
        }

        if (c->exp_gu_done[u].fetch_add(1, std::memory_order_acq_rel) + 1 == gu_chunks) {
            for (int p = 0; p < nt; ++p) {
                const int pidx = um.off + p;
                const float *ap = c->acts + static_cast<size_t>(pidx) * inter;
                if (c->dn_need_q8k) {
                    quantize_row_q8_K(ap, c->acts_q8k + static_cast<size_t>(pidx) * (inter / kQK_K), inter);
                }
                if (c->dn_need_q80) {
                    quantize_row_q8_0(ap, &c->acts_q80[pidx], inter);
                }
            }
            c->exp_ready[u].store(1, std::memory_order_release);
        }
    }

    // Phase B: Down + deterministic weighted accumulation into strictly disjoint row slices
    const int dn_chunks = c->dn_chunks;
    const int dn_rows_per_chunk = (n_embd + dn_chunks - 1) / dn_chunks;
    const size_t dn_off = c->desc.gate_bytes + c->desc.up_bytes;

    for (;;) {
        const int ch = c->phase_dn.fetch_add(1, std::memory_order_relaxed);
        if (ch >= dn_chunks) break;
        const int r0 = ch * dn_rows_per_chunk;
        const int r1 = std::min(n_embd, r0 + dn_rows_per_chunk);

        for (int u = 0; u < c->n_uniq; ++u) {
            while (c->exp_ready[u].load(std::memory_order_acquire) == 0) {
                _mm_pause();
            }
            const PrefillUniq &um = c->uniq[u];
            const int nt = um.nt;
            const uint8_t *dw = c->layer_base
                              + static_cast<size_t>(um.expert_id) * c->desc.expert_stride
                              + dn_off;
            if (u + 1 < c->n_uniq) {
                const PrefillUniq &umn = c->uniq[u + 1];
                const uint8_t *dwn = c->layer_base
                                   + static_cast<size_t>(umn.expert_id) * c->desc.expert_stride
                                   + dn_off;
                for (int k = 0; k < kDnPrefetchRows && r0 + k < r1; ++k) {
                    prefetch_row_t1(dwn + static_cast<size_t>(r0 + k) * c->down_rb, c->down_rb);
                }
            }

            for (int p0 = 0; p0 < nt; p0 += kPfTokTile) {
                const int nc = std::min(kPfTokTile, nt - p0);
                const int pidx0 = um.off + p0;
                for (int r = r0; r < r1; r += kPfRows) {
                    const int nr = std::min(kPfRows, r1 - r);
                    for (int k = r + kPfRows; k < std::min(r + 2 * kPfRows, r1); ++k) {
                        prefetch_row_t0(dw + static_cast<size_t>(k) * c->down_rb, c->down_rb);
                    }
                    float d_out[kPfRows][kPfTokTile];
                    dot_tile(c->desc.down_qtype, inter, dw + static_cast<size_t>(r) * c->down_rb,
                             c->down_rb, nr,
                             c->acts_q8k + static_cast<size_t>(pidx0) * (inter / kQK_K),
                             c->acts_q80 + pidx0, nullptr, nc, d_out[0], kPfTokTile);
                    for (int p = 0; p < nc; ++p) {
                        const int tok = c->pair_tok[pidx0 + p];
                        for (int k = 0; k < nr; ++k) {
                            c->out_accum[static_cast<size_t>(tok) * n_embd + r + k] +=
                                c->pair_w[pidx0 + p] * d_out[k][p];
                        }
                    }
                }
            }
        }
    }
}

} // namespace

struct CpuMissPool::Impl {
    int n_threads = 1;
    MoESpec spec{};
    std::vector<std::thread> workers;

    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> workers_done{0};
    std::atomic<bool> stop{false};
    bool v2 = false;                  // TUFF_CPU_POOL_V2, read once per pool
    std::atomic<int>  sleepers{0};    // workers in cv_work.wait
    std::atomic<bool> waiting{false}; // dispatcher in cv_done.wait

    // Heap-allocated 64B-aligned scratch buffers reused across calls
    alignas(64) block_q8_K x_q8k[kMaxMoEVerifyT * (kMaxMoEEmbd / kQK_K)]{};
    alignas(64) Q80Act     x_q80[kMaxMoEVerifyT]{};
    alignas(64) float      acts[kMaxPairs * kMaxMoEInter]{};
    alignas(64) block_q8_K acts_q8k[kMaxPairs * (kMaxMoEInter / kQK_K)]{};
    alignas(64) Q80Act     acts_q80[kMaxPairs]{};
    JobCtx job{};

    // Lazily allocated host-only scratch for chunked prefill batch path
    std::vector<block_q8_K> pf_x_q8k;
    std::vector<Q80Act>     pf_x_q80;
    std::vector<float>      pf_acts;
    std::vector<block_q8_K> pf_acts_q8k;
    std::vector<Q80Act>     pf_acts_q80;
    std::vector<int>        pf_pair_tok;
    std::vector<float>      pf_pair_w;
    int                     pf_exp_slot[kMaxMoEExperts]{};
    int                     pf_exp_fill[kMaxMoEExperts]{};
    PrefillJobCtx           pf_job{};
    std::atomic<int>        job_kind{0}; // JobKind

    enum JobKind { kDecode = 0, kPrefill = 1, kFor = 2 };
    const std::function<void(int)> *for_fn = nullptr;
    int                     for_n = 0;
    std::atomic<int>        for_next{0};

    void run_job(int kind) {
        if (kind == kDecode) {
            run_job_worker(&job);
        } else if (kind == kPrefill) {
            run_prefill_worker(&pf_job);
        } else {
            for (int i; (i = for_next.fetch_add(1, std::memory_order_relaxed)) < for_n;) (*for_fn)(i);
        }
    }

    void start(int nt) {
        n_threads = std::max(1, std::min(kMaxThreads, nt));
        v2 = env_on(runtime::kEnvCpuPoolV2, false);
        if (n_threads == 1) return;
        const bool opt8_spin = opt8_cpu_spin_enabled();
        const int spin_ms = opt8_cpu_spin_ms();
        workers.reserve(n_threads - 1);
        for (int tid = 1; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid, opt8_spin, spin_ms]() {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(kPhysCores[tid], &set);
                pthread_setaffinity_np(pthread_self(), sizeof(set), &set);

                uint64_t seen = 0;
                for (;;) {
                    uint64_t cur = job_gen.load(std::memory_order_acquire);
                    if (cur == seen) {
                        if (opt8_spin) {
                            if (spin_ms > 0) {
                                const auto deadline =
                                    std::chrono::steady_clock::now() +
                                    std::chrono::milliseconds(spin_ms);
                                for (;;) {
                                    for (int s = 0; s < 256; ++s) {
                                        _mm_pause();
                                        cur = job_gen.load(std::memory_order_acquire);
                                        if (cur != seen || stop.load(std::memory_order_relaxed)) break;
                                    }
                                    if (cur != seen || stop.load(std::memory_order_acquire)) break;
                                    if (std::chrono::steady_clock::now() >= deadline) break;
                                }
                            }
                        } else {
                            for (int s = 0; s < 2000; ++s) {
                                _mm_pause();
                                cur = job_gen.load(std::memory_order_acquire);
                                if (cur != seen || stop.load(std::memory_order_relaxed)) break;
                            }
                        }
                    }
                    if (cur == seen && !stop.load(std::memory_order_acquire)) {
                        std::unique_lock<std::mutex> lk(mu);
                        sleepers.fetch_add(1); // seq_cst, paired with dispatch(): it sees us or we see its job
                        cv_work.wait(lk, [&]() {
                            return job_gen.load() != seen || stop.load(std::memory_order_acquire);
                        });
                        sleepers.fetch_sub(1);
                        cur = job_gen.load(std::memory_order_acquire);
                    }
                    if (stop.load(std::memory_order_acquire) && cur == seen) break;
                    seen = cur;
                    run_job(job_kind.load(std::memory_order_acquire));
                    if (workers_done.fetch_add(1) + 1 == n_threads - 1 && (!v2 || waiting.load())) {
                        std::lock_guard<std::mutex> lk(mu);
                        cv_done.notify_one();
                    }
                }
            });
        }
    }

    void dispatch(JobKind kind = kDecode) {
        job_kind.store(kind, std::memory_order_release);
        if (n_threads == 1) {
            run_job(kind);
            return;
        }
        workers_done.store(0, std::memory_order_relaxed);
        if (v2) {
            job_gen.fetch_add(1);
            if (sleepers.load() > 0) {
                std::lock_guard<std::mutex> lk(mu);
                cv_work.notify_all();
            }
        } else {
            std::lock_guard<std::mutex> lk(mu);
            job_gen.fetch_add(1, std::memory_order_release);
            cv_work.notify_all();
        }
        run_job(kind);
        for (int s = 0; s < 4000; ++s) {
            if (workers_done.load(std::memory_order_acquire) == n_threads - 1) return;
            _mm_pause();
        }
        std::unique_lock<std::mutex> lk(mu);
        waiting.store(true);
        cv_done.wait(lk, [&]() { return workers_done.load() == n_threads - 1; });
        waiting.store(false);
    }

    void shutdown() {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true, std::memory_order_release);
            cv_work.notify_all();
        }
        for (auto &th : workers) {
            if (th.joinable()) th.join();
        }
        workers.clear();
        stop.store(false, std::memory_order_relaxed);
    }

    void eval(
        const ExpertsCPUHeader &hdr,
        uint8_t *base,
        int layer,
        const float *x_host,
        const block_q8_K *x_q8k_pre,
        int T,
        const int *miss_ids,
        const float *miss_w,
        float *out_accum) {
        const MoESpec &spec = this->spec;
        if (!out_accum || T <= 0 || T > spec.max_verify_t) return;
        std::memset(out_accum, 0, static_cast<size_t>(T) * spec.n_embd * sizeof(float));
        if (!base || (!x_host && !x_q8k_pre) || !miss_ids || !miss_w) return;
        if (layer < 0 || layer >= static_cast<int>(hdr.n_layers)) return;

        const LayerExpDescCPU &d = hdr.layers[layer];
        const bool gu_need_q8k = (d.gate_qtype != QT_Q2_0 || d.up_qtype != QT_Q2_0);
        const bool gu_need_q80 = (d.gate_qtype == QT_Q2_0 || d.up_qtype == QT_Q2_0);
        if (gu_need_q80 && !x_host) {
            std::fprintf(stderr,
                         "CpuMissPool::eval_misses_q8k layer %d requires Q80Act (QT_Q2_0); use eval_misses()\n",
                         layer);
            return;
        }

        job.n_uniq = 0;
        int total_pairs = 0;

        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < spec.top_k; ++k) {
                const int eid = miss_ids[t * spec.top_k + k];
                if (eid < 0 || eid >= static_cast<int>(hdr.n_experts)) continue;
                const float w = miss_w[t * spec.top_k + k];

                int found = -1;
                for (int u = 0; u < job.n_uniq; ++u) {
                    if (job.uniq[u].expert_id == eid) { found = u; break; }
                }
                if (found < 0) {
                    UniqMiss &um = job.uniq[job.n_uniq++];
                    um.expert_id = eid;
                    um.nt = 1;
                    um.tok[0] = t;
                    um.w[0] = w;
                } else {
                    UniqMiss &um = job.uniq[found];
                    int slot = -1;
                    for (int p = 0; p < um.nt; ++p) {
                        if (um.tok[p] == t) { slot = p; break; }
                    }
                    if (slot >= 0) {
                        um.w[slot] += w;
                    } else {
                        um.tok[um.nt] = t;
                        um.w[um.nt] = w;
                        ++um.nt;
                    }
                }
            }
        }
        if (job.n_uniq == 0) return;

        for (int u = 0; u < job.n_uniq; ++u) {
            job.uniq[u].off = total_pairs;
            total_pairs += job.uniq[u].nt;
        }

        job.dn_need_q8k = (d.down_qtype != QT_Q2_0);
        job.dn_need_q80 = (d.down_qtype == QT_Q2_0);

        if (x_q8k_pre) {
            job.x_q8k = x_q8k_pre;
        } else {
            for (int t = 0; t < T; ++t) {
                const float *xt = x_host + static_cast<size_t>(t) * spec.n_embd;
                if (gu_need_q8k) {
                    quantize_row_q8_K(xt, x_q8k + t * (spec.n_embd / kQK_K), spec.n_embd);
                }
            }
            job.x_q8k = x_q8k;
        }
        if (gu_need_q80) {
            for (int t = 0; t < T; ++t) {
                const float *xt = x_host + static_cast<size_t>(t) * spec.n_embd;
                quantize_row_q8_0(xt, &x_q80[t], spec.n_embd);
            }
        }

        job.layer_base = base + d.file_offset;
        job.desc = d;
        job.spec = spec;
        job.gate_rb = q4_ggml_row_bytes(d.gate_qtype, spec.n_embd);
        job.up_rb   = q4_ggml_row_bytes(d.up_qtype, spec.n_embd);
        job.down_rb = q4_ggml_row_bytes(d.down_qtype, spec.inter);
        job.T = T;
        job.x_q80 = x_q80;
        job.acts = acts;
        job.acts_q8k = acts_q8k;
        job.acts_q80 = acts_q80;
        job.out_accum = out_accum;
        job.v2 = v2;
        job.gu_chunks_per_exp = v2 ? gu_chunks_for(job.n_uniq, n_threads) : 4;
        job.dn_chunks = std::max(n_threads, kMinDnChunks);
        job.next.store(0, std::memory_order_relaxed);
        for (int u = 0; u < job.n_uniq; ++u) {
            job.exp_gu_done[u].store(0, std::memory_order_relaxed);
            job.exp_ready[u].store(0, std::memory_order_relaxed);
        }

        dispatch();
    }

    void eval_batch(
        const ExpertsCPUHeader &hdr,
        uint8_t *base,
        int layer,
        const float *x_host,
        const block_q8_K *x_q8k_pre,
        int T,
        const int *miss_ids,
        const float *miss_w,
        float *out_accum) {
        const MoESpec &spec = this->spec;
        if (!out_accum || T <= 0 || T > spec.max_pf_chunk) return;
        std::memset(out_accum, 0, static_cast<size_t>(T) * spec.n_embd * sizeof(float));
        if (!base || (!x_host && !x_q8k_pre) || !miss_ids || !miss_w) return;
        if (layer < 0 || layer >= static_cast<int>(hdr.n_layers)) return;

        const LayerExpDescCPU &d = hdr.layers[layer];
        const bool gu_need_q8k = (d.gate_qtype != QT_Q2_0 || d.up_qtype != QT_Q2_0);
        const bool gu_need_q80 = (d.gate_qtype == QT_Q2_0 || d.up_qtype == QT_Q2_0);
        if (gu_need_q80 && !x_host) {
            std::fprintf(stderr,
                         "CpuMissPool::eval_misses_batch layer %d requires FP32 x_host (QT_Q2_0)\n",
                         layer);
            return;
        }

        // Lazily size host scratch for the max supported prefill chunk.
        const size_t maxT = static_cast<size_t>(spec.max_pf_chunk);
        const size_t maxPairs = static_cast<size_t>(kPfMaxPairs);
        if (pf_x_q8k.size() < maxT * (spec.n_embd / kQK_K))
            pf_x_q8k.resize(maxT * (spec.n_embd / kQK_K));
        if (pf_x_q80.size() < maxT) pf_x_q80.resize(maxT);
        if (pf_acts.size() < maxPairs * spec.inter) pf_acts.resize(maxPairs * spec.inter);
        if (pf_acts_q8k.size() < maxPairs * (spec.inter / kQK_K))
            pf_acts_q8k.resize(maxPairs * (spec.inter / kQK_K));
        if (pf_acts_q80.size() < maxPairs) pf_acts_q80.resize(maxPairs);
        if (pf_pair_tok.size() < maxPairs) pf_pair_tok.resize(maxPairs);
        if (pf_pair_w.size() < maxPairs) pf_pair_w.resize(maxPairs);

        for (int e = 0; e < spec.n_experts; ++e) { pf_exp_slot[e] = -1; pf_exp_fill[e] = 0; }

        PrefillJobCtx &j = pf_job;
        j.n_uniq = 0;
        j.total_pairs = 0;

        // Pass 1: map unique missing experts (first-appearance order) and count pairs.
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < spec.top_k; ++k) {
                const int eid = miss_ids[t * spec.top_k + k];
                if (eid < 0 || eid >= static_cast<int>(hdr.n_experts)) continue;
                int u = pf_exp_slot[eid];
                if (u < 0) {
                    u = j.n_uniq++;
                    pf_exp_slot[eid] = u;
                    j.uniq[u].expert_id = eid;
                    j.uniq[u].nt = 0;
                    j.uniq[u].off = 0;
                }
                j.uniq[u].nt++;
            }
        }
        if (j.n_uniq == 0) return;

        int total = 0;
        for (int u = 0; u < j.n_uniq; ++u) {
            j.uniq[u].off = total;
            total += j.uniq[u].nt;
        }
        j.total_pairs = total;

        // Pass 2: fill grouped (token, weight) pair lists.
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < spec.top_k; ++k) {
                const int eid = miss_ids[t * spec.top_k + k];
                if (eid < 0 || eid >= static_cast<int>(hdr.n_experts)) continue;
                const int u = pf_exp_slot[eid];
                const int idx = j.uniq[u].off + pf_exp_fill[eid]++;
                pf_pair_tok[idx] = t;
                pf_pair_w[idx] = miss_w[t * spec.top_k + k];
            }
        }
        j.pair_tok = pf_pair_tok.data();
        j.pair_w = pf_pair_w.data();

        j.dn_need_q8k = (d.down_qtype != QT_Q2_0);
        j.dn_need_q80 = (d.down_qtype == QT_Q2_0);

        if (x_q8k_pre) {
            j.x_q8k = x_q8k_pre;
        } else {
            if (gu_need_q8k) {
                for (int t = 0; t < T; ++t) {
                    quantize_row_q8_K(x_host + static_cast<size_t>(t) * spec.n_embd,
                                      pf_x_q8k.data() + static_cast<size_t>(t) * (spec.n_embd / kQK_K),
                                      spec.n_embd);
                }
            }
            j.x_q8k = pf_x_q8k.data();
        }
        if (gu_need_q80) {
            for (int t = 0; t < T; ++t) {
                quantize_row_q8_0(x_host + static_cast<size_t>(t) * spec.n_embd,
                                  &pf_x_q80[t], spec.n_embd);
            }
        }
        j.x_q80 = pf_x_q80.data();

        j.layer_base = base + d.file_offset;
        j.desc = d;
        j.spec = spec;
        j.gate_rb = q4_ggml_row_bytes(d.gate_qtype, spec.n_embd);
        j.up_rb   = q4_ggml_row_bytes(d.up_qtype, spec.n_embd);
        j.down_rb = q4_ggml_row_bytes(d.down_qtype, spec.inter);
        j.T = T;
        j.acts = pf_acts.data();
        j.acts_q8k = pf_acts_q8k.data();
        j.acts_q80 = pf_acts_q80.data();
        j.out_accum = out_accum;
        const int target_gu = n_threads * 2;
        int gch = (target_gu + j.n_uniq - 1) / j.n_uniq;
        if (gch < 4) gch = 4;
        if (gch > 16) gch = 16;
        j.gu_chunks_per_exp = gch;
        j.dn_chunks = std::max(n_threads * 2, 32);
        j.phase_gu.store(0, std::memory_order_relaxed);
        j.phase_dn.store(0, std::memory_order_relaxed);
        for (int u = 0; u < j.n_uniq; ++u) {
            j.exp_gu_done[u].store(0, std::memory_order_relaxed);
            j.exp_ready[u].store(0, std::memory_order_relaxed);
        }

        dispatch(kPrefill);
    }
};

void CpuMissPool::parallel_for(int n, const std::function<void(int)> &fn) {
    if (!impl_ || n <= 0) return;
    impl_->for_fn = &fn;
    impl_->for_n = n;
    impl_->for_next.store(0, std::memory_order_relaxed);
    impl_->dispatch(Impl::kFor);
}

CpuMissPool::CpuMissPool() = default;

CpuMissPool::~CpuMissPool() {
    shutdown();
}

bool CpuMissPool::init(const char *experts_cpu_path, int n_threads, const MoESpec &spec) {
    shutdown();
    if (!experts_cpu_path) return false;
    if (spec.n_embd <= 0 || spec.inter <= 0 || spec.n_experts <= 0 || spec.top_k <= 0 ||
        spec.max_verify_t <= 0 || spec.max_pf_chunk <= 0 ||
        spec.n_embd > kMaxMoEEmbd || spec.inter > kMaxMoEInter ||
        spec.n_experts > kMaxMoEExperts || spec.top_k > kMaxMoETopK ||
        spec.max_verify_t > kMaxMoEVerifyT || spec.max_pf_chunk > kMaxMoEPfChunk) {
        std::fprintf(stderr, "CpuMissPool::init unsupported MoESpec\n");
        return false;
    }

    const int fd = ::open(experts_cpu_path, O_RDONLY);
    if (fd < 0) {
        std::perror("CpuMissPool::init open");
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ExpertsCPUHeader))) {
        std::fprintf(stderr, "CpuMissPool::init invalid file size: %s\n", experts_cpu_path);
        ::close(fd);
        return false;
    }

    const size_t sz = static_cast<size_t>(st.st_size);
    void *p = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        std::perror("CpuMissPool::init mmap");
        return false;
    }
    ::madvise(p, sz, MADV_HUGEPAGE);

    ExpertsCPUHeader hdr{};
    std::memcpy(&hdr, p, sizeof(hdr));
    const uint32_t max_hdr_layers =
        static_cast<uint32_t>(sizeof(hdr.layers) / sizeof(hdr.layers[0]));
    if (hdr.magic != Q4P_MAGIC_EXPC || hdr.version != Q4P_VERSION ||
        hdr.n_layers == 0 || hdr.n_layers > max_hdr_layers ||
        hdr.n_experts != static_cast<uint32_t>(spec.n_experts)) {
        std::fprintf(stderr, "CpuMissPool::init bad header in %s\n", experts_cpu_path);
        ::munmap(p, sz);
        return false;
    }

    for (uint32_t il = 0; il < hdr.n_layers; ++il) {
        const LayerExpDescCPU &d = hdr.layers[il];
        const uint64_t need = static_cast<uint64_t>(hdr.n_experts) * d.expert_stride;
        if (d.file_offset > sz || need > sz - d.file_offset ||
            d.gate_bytes + d.up_bytes + d.down_bytes > d.expert_stride) {
            std::fprintf(stderr, "CpuMissPool::init corrupt layer %u bounds\n", il);
            ::munmap(p, sz);
            return false;
        }
    }

    hdr_ = hdr;
    spec_ = spec;
    base_ = static_cast<uint8_t *>(p);
    map_size_ = sz;
    impl_ = new Impl();
    impl_->spec = spec_;
    impl_->start(n_threads > 0 ? n_threads : kMaxThreads);
    return true;
}

void CpuMissPool::shutdown() {
    if (impl_) {
        impl_->shutdown();
        delete impl_;
        impl_ = nullptr;
    }
    if (base_) {
        ::munmap(base_, map_size_);
        base_ = nullptr;
        map_size_ = 0;
    }
    hdr_ = ExpertsCPUHeader{};
}

const uint8_t *CpuMissPool::expert_ptr(int layer, int expert_id) const {
    if (!base_ || layer < 0 || layer >= static_cast<int>(hdr_.n_layers) ||
        expert_id < 0 || expert_id >= static_cast<int>(hdr_.n_experts)) {
        return nullptr;
    }
    const LayerExpDescCPU &d = hdr_.layers[layer];
    return base_ + d.file_offset + static_cast<size_t>(expert_id) * d.expert_stride;
}

void CpuMissPool::eval_misses(
    int layer,
    const float *x_host,
    int T,
    const int *miss_ids,
    const float *miss_w,
    float *out_accum) {
    if (!out_accum || T <= 0 || T > spec_.max_verify_t) return;
    if (!impl_) {
        std::memset(out_accum, 0, static_cast<size_t>(T) * spec_.n_embd * sizeof(float));
        return;
    }
    impl_->eval(hdr_, base_, layer, x_host, nullptr, T, miss_ids, miss_w, out_accum);
}

void CpuMissPool::eval_misses_q8k(
    int layer,
    const void *x_q8k_host,
    int T,
    const int *miss_ids,
    const float *miss_w,
    float *out_accum) {
    if (!out_accum || T <= 0 || T > spec_.max_verify_t) return;
    if (!impl_) {
        std::memset(out_accum, 0, static_cast<size_t>(T) * spec_.n_embd * sizeof(float));
        return;
    }
    impl_->eval(hdr_, base_, layer, nullptr,
                reinterpret_cast<const block_q8_K *>(x_q8k_host),
                T, miss_ids, miss_w, out_accum);
}

void CpuMissPool::eval_misses_batch(
    int layer,
    const float *x_host,
    const void *x_q8k_host,
    int T,
    const int *miss_ids,
    const float *miss_w,
    float *out_accum) {
    if (!out_accum || T <= 0) return;
    if (!impl_) {
        std::memset(out_accum, 0, static_cast<size_t>(T) * spec_.n_embd * sizeof(float));
        return;
    }
    impl_->eval_batch(hdr_, base_, layer, x_host,
                      reinterpret_cast<const block_q8_K *>(x_q8k_host),
                      T, miss_ids, miss_w, out_accum);
}

} // namespace leanlab
