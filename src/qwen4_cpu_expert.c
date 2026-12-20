#include "qwen4_gpu.h"
#include "cpu_ops.h"
#include "tuff_cpu_pool.h"
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static tuff_cpool_t *g_q4_cpool = NULL;
static pthread_mutex_t g_q4_cpool_mu = PTHREAD_MUTEX_INITIALIZER;

static tuff_cpool_t* get_q4_cpool(void) {
    // PF11: the prefill CPU tail calls this from a dedicated worker thread,
    // concurrently with the main thread, so the lazy init must be locked.
    pthread_mutex_lock(&g_q4_cpool_mu);
    if (!g_q4_cpool) {
        int nth = 0;
        const char *env = getenv("TUFF_Q4_THREADS");
        if (env && atoi(env) > 0) nth = atoi(env);
        g_q4_cpool = tuff_cpool_create(nth, 1);
    }
    tuff_cpool_t *p = g_q4_cpool;
    pthread_mutex_unlock(&g_q4_cpool_mu);
    return p;
}

void qwen4_cpu_pool_shutdown(void) {
    pthread_mutex_lock(&g_q4_cpool_mu);
    tuff_cpool_t *p = g_q4_cpool;
    g_q4_cpool = NULL;
    pthread_mutex_unlock(&g_q4_cpool_mu);
    if (p) tuff_cpool_destroy(p);
}

static inline float q4c_fp16(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000U;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0U << 23;
    union { uint32_t i; float f; } u_norm, u_denorm;
    u_norm.i = (two_w >> 4) + exp_offset;
    const float normalized_value = u_norm.f * 0x1.0p-112f;
    u_denorm.i = (two_w >> 17) | (126U << 23);
    const float denormalized_value = u_denorm.f - 0.5f;
    return (two_w < (1U << 27)) ? (sign ? -denormalized_value : denormalized_value)
                                : (sign ? -normalized_value : normalized_value);
}

static inline void q5k_sc_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// Fast AVX2/FMA Q5_K x fp32 dot product for a single row (k is multiple of 256).
static float dot_q5_K_f32_avx2(const block_q5_K *x, const float *y, int64_t k) {
    int64_t nb = k / QK_K;
    __m256 acc = _mm256_setzero_ps();
    const __m256i mask_lo = _mm256_set1_epi32(0x0F);
    const __m256i v0_7 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    (void)v0_7;

    for (int64_t i = 0; i < nb; ++i) {
        const float d = q4c_fp16(x[i].d);
        const float min = q4c_fp16(x[i].dmin);
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const float *yp = y + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            q5k_sc_min(is + 0, x[i].scales, &sc, &m);
            const __m256 vd1 = _mm256_set1_ps(d * sc);
            const __m256 vm1 = _mm256_set1_ps(min * m);
            q5k_sc_min(is + 1, x[i].scales, &sc, &m);
            const __m256 vd2 = _mm256_set1_ps(d * sc);
            const __m256 vm2 = _mm256_set1_ps(min * m);

            const __m256i vu1 = _mm256_set1_epi32(u1);
            const __m256i vu2 = _mm256_set1_epi32(u2);
            const __m256i v16 = _mm256_set1_epi32(16);

            for (int l = 0; l < 32; l += 8) {
                __m128i ql8 = _mm_loadl_epi64((const __m128i *)(ql + l));
                __m128i qh8 = _mm_loadl_epi64((const __m128i *)(qh + l));
                __m256i ql32 = _mm256_cvtepu8_epi32(ql8);
                __m256i qh32 = _mm256_cvtepu8_epi32(qh8);

                __m256i lo_nib = _mm256_and_si256(ql32, mask_lo);
                __m256i hi_nib = _mm256_srli_epi32(ql32, 4);

                __m256i h1 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi32(_mm256_and_si256(qh32, vu1), _mm256_setzero_si256()),
                    v16
                );
                __m256i h2 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi32(_mm256_and_si256(qh32, vu2), _mm256_setzero_si256()),
                    v16
                );

                __m256 w1 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_add_epi32(lo_nib, h1)), vm1);
                __m256 w2 = _mm256_fmsub_ps(vd2, _mm256_cvtepi32_ps(_mm256_add_epi32(hi_nib, h2)), vm2);

                __m256 y1 = _mm256_loadu_ps(yp + j + l);
                __m256 y2 = _mm256_loadu_ps(yp + j + 32 + l);
                acc = _mm256_fmadd_ps(w1, y1, acc);
                acc = _mm256_fmadd_ps(w2, y2, acc);
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

static float dot_row_cpu(const uint8_t *row_ptr, ggml_type_t type, const float *x, int64_t in_dim) {
    if (type == GGML_TYPE_Q5_K) {
        return dot_q5_K_f32_avx2((const block_q5_K *)row_ptr, x, in_dim);
    }
    float tmp[4096];
    if (type == GGML_TYPE_Q4_K) {
        dequantize_q4_K((const block_q4_K *)row_ptr, tmp, in_dim);
    } else if (type == GGML_TYPE_Q6_K) {
        dequantize_q6_K((const block_q6_K *)row_ptr, tmp, in_dim);
    } else if (type == GGML_TYPE_Q8_0) {
        dequantize_q8_0((const block_q8_0 *)row_ptr, tmp, in_dim);
    } else if (type == GGML_TYPE_Q2_0) {
        dequantize_q2_0((const block_q2_0 *)row_ptr, tmp, in_dim);
    } else if (type == GGML_TYPE_Q2_K) {
        dequantize_q2_K((const block_q2_K *)row_ptr, tmp, in_dim);
    } else if (type == GGML_TYPE_Q3_K) {
        dequantize_q3_K((const block_q3_K *)row_ptr, tmp, in_dim);
    } else {
        return 0.0f;
    }
    float s = 0.0f;
    for (int64_t i = 0; i < in_dim; ++i) s += tmp[i] * x[i];
    return s;
}

static inline int q4_is_exact(void) {
    static int exact = -1;
    if (exact < 0) {
        const char *e = getenv("TUFF_EXACT");
        exact = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return exact;
}

static inline int q4_q5k_fast(void) {
    static int fast = -1;
    if (fast < 0) {
        const char *e = getenv("TUFF_QWEN4_Q5K_FAST");
        fast = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return fast;
}

static inline int q4_type_fast_q8k(ggml_type_t t, int exact, int q5k_fast) {
    if (exact) return 0;
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q2_0 ||
           (q5k_fast && t == GGML_TYPE_Q5_K);
}

static inline int q4_cpu_1bar(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("TUFF_QWEN4_CPU_1BAR");
        on = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return on;
}

// P3: grouped multi-token CPU prefill path. Default on; TUFF_QWEN4_CPU_GROUPED=0 restores the
// legacy per-pair/dual-column evaluator (also used for tiny batches, n_tok < 4).
static inline int q4_cpu_grouped(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("TUFF_QWEN4_CPU_GROUPED");
        on = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return on;
}

typedef struct {
    const q4_layer_t *l;
    const block_q8_K *q8_cur;
    block_q8_K *q8_acts;
    int q8_inter_blocks;
    int exact;
    int q5k_fast;
    const float *cur_host;
    const int *miss_ids;
    const float *miss_weights;
    int n_miss;
    int n_embd;
    int inter;
    size_t g_exp_sz, u_exp_sz, d_exp_sz;
    float *acts;       // [n_miss * inter]
    float *downs;      // [n_miss * n_embd] (2-barrier path only)
    float *out_accum;  // [n_embd] (1-barrier path only)
    atomic_int phase_gu;
    atomic_int phase_dn;
    atomic_int exp_gu_done[16];
    atomic_int exp_ready[16];
} miss_ctx_t;

static void miss_gateup_worker(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    miss_ctx_t *c = (miss_ctx_t *)arg;
    const int chunks_per_exp = 4;
    const int total = c->n_miss * chunks_per_exp;
    const ggml_type_t gtype = (ggml_type_t)c->l->ffn_gate_exps.info.type;
    const ggml_type_t utype = (ggml_type_t)c->l->ffn_up_exps.info.type;
    const int chunk_rows = (c->inter + chunks_per_exp - 1) / chunks_per_exp;
    const int exact = c->exact;

    for (;;) {
        int task = atomic_fetch_add_explicit(&c->phase_gu, 1, memory_order_relaxed);
        if (task >= total) break;
        int m = task / chunks_per_exp;
        int ch = task % chunks_per_exp;
        int r0 = ch * chunk_rows;
        int r1 = r0 + chunk_rows;
        if (r1 > c->inter) r1 = c->inter;
        if (r0 >= r1) continue;

        int ex = c->miss_ids[m];
        const uint8_t *gw = c->l->ffn_gate_exps.data + (size_t)ex * c->g_exp_sz;
        const uint8_t *uw = c->l->ffn_up_exps.data   + (size_t)ex * c->u_exp_sz;
        float *act = c->acts + (size_t)m * c->inter;

        if (!exact && gtype == GGML_TYPE_Q4_K && utype == GGML_TYPE_Q4_K) {
            cpu_expert_gateup_swiglu_rows(act, gw, uw, c->q8_cur, c->n_embd, c->inter, r0, r1);
        } else if (q4_type_fast_q8k(gtype, exact, c->q5k_fast) &&
                   q4_type_fast_q8k(utype, exact, c->q5k_fast)) {
            float g_tmp[1024], u_tmp[1024];
            expert_mat_vec_cpu_rows(g_tmp, gw, gtype, c->n_embd, c->inter, c->q8_cur, r0, r1);
            expert_mat_vec_cpu_rows(u_tmp, uw, utype, c->n_embd, c->inter, c->q8_cur, r0, r1);
            for (int r = r0; r < r1; ++r) {
                float g = g_tmp[r];
                act[r] = (g / (1.0f + expf(-g))) * u_tmp[r];
            }
        } else {
            size_t grb = ggml_row_size(gtype, c->n_embd);
            size_t urb = ggml_row_size(utype, c->n_embd);
            for (int r = r0; r < r1; ++r) {
                float g = dot_row_cpu(gw + (size_t)r * grb, gtype, c->cur_host, c->n_embd);
                float u = dot_row_cpu(uw + (size_t)r * urb, utype, c->cur_host, c->n_embd);
                act[r] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

static void miss_down_worker(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    miss_ctx_t *c = (miss_ctx_t *)arg;
    const int chunks_per_exp = 8;
    const int total = c->n_miss * chunks_per_exp;
    const ggml_type_t dtype = (ggml_type_t)c->l->ffn_down_exps.info.type;
    const size_t drb = ggml_row_size(dtype, c->inter);
    const int chunk_rows = (c->n_embd + chunks_per_exp - 1) / chunks_per_exp;
    const int fast_q8k = q4_type_fast_q8k(dtype, c->exact, c->q5k_fast);

    for (;;) {
        int task = atomic_fetch_add_explicit(&c->phase_dn, 1, memory_order_relaxed);
        if (task >= total) break;
        int m = task / chunks_per_exp;
        int ch = task % chunks_per_exp;
        int r0 = ch * chunk_rows;
        int r1 = r0 + chunk_rows;
        if (r1 > c->n_embd) r1 = c->n_embd;
        if (r0 >= r1) continue;

        int ex = c->miss_ids[m];
        const uint8_t *dw = c->l->ffn_down_exps.data + (size_t)ex * c->d_exp_sz;
        float *dst = c->downs + (size_t)m * c->n_embd;

        if (fast_q8k) {
            expert_mat_vec_cpu_rows(dst, dw, dtype, c->inter, c->n_embd,
                                    c->q8_acts + (size_t)m * c->q8_inter_blocks, r0, r1);
        } else {
            const float *act = c->acts + (size_t)m * c->inter;
            for (int r = r0; r < r1; ++r) {
                dst[r] = dot_row_cpu(dw + (size_t)r * drb, dtype, act, c->inter);
            }
        }
    }
}

static void miss_1bar_worker(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    miss_ctx_t *c = (miss_ctx_t *)arg;
    const int chunks_per_exp = 4;
    const int total_gu = c->n_miss * chunks_per_exp;
    const ggml_type_t gtype = (ggml_type_t)c->l->ffn_gate_exps.info.type;
    const ggml_type_t utype = (ggml_type_t)c->l->ffn_up_exps.info.type;
    const ggml_type_t dtype = (ggml_type_t)c->l->ffn_down_exps.info.type;
    const int chunk_rows_gu = (c->inter + chunks_per_exp - 1) / chunks_per_exp;
    const int exact = c->exact;
    const int fast_q8k_dn = q4_type_fast_q8k(dtype, exact, c->q5k_fast);

    // Phase A: GateUp + SwiGLU + per-expert Q8_K quantization
    for (;;) {
        int task = atomic_fetch_add_explicit(&c->phase_gu, 1, memory_order_relaxed);
        if (task >= total_gu) break;
        int m = task / chunks_per_exp;
        int ch = task % chunks_per_exp;
        int r0 = ch * chunk_rows_gu;
        int r1 = r0 + chunk_rows_gu;
        if (r1 > c->inter) r1 = c->inter;
        if (r0 < r1) {
            int ex = c->miss_ids[m];
            const uint8_t *gw = c->l->ffn_gate_exps.data + (size_t)ex * c->g_exp_sz;
            const uint8_t *uw = c->l->ffn_up_exps.data   + (size_t)ex * c->u_exp_sz;
            float *act = c->acts + (size_t)m * c->inter;

            if (!exact && gtype == GGML_TYPE_Q4_K && utype == GGML_TYPE_Q4_K) {
                cpu_expert_gateup_swiglu_rows(act, gw, uw, c->q8_cur, c->n_embd, c->inter, r0, r1);
            } else if (q4_type_fast_q8k(gtype, exact, c->q5k_fast) &&
                       q4_type_fast_q8k(utype, exact, c->q5k_fast)) {
                float g_tmp[1024], u_tmp[1024];
                expert_mat_vec_cpu_rows(g_tmp, gw, gtype, c->n_embd, c->inter, c->q8_cur, r0, r1);
                expert_mat_vec_cpu_rows(u_tmp, uw, utype, c->n_embd, c->inter, c->q8_cur, r0, r1);
                for (int r = r0; r < r1; ++r) {
                    float g = g_tmp[r];
                    act[r] = (g / (1.0f + expf(-g))) * u_tmp[r];
                }
            } else {
                size_t grb = ggml_row_size(gtype, c->n_embd);
                size_t urb = ggml_row_size(utype, c->n_embd);
                for (int r = r0; r < r1; ++r) {
                    float g = dot_row_cpu(gw + (size_t)r * grb, gtype, c->cur_host, c->n_embd);
                    float u = dot_row_cpu(uw + (size_t)r * urb, utype, c->cur_host, c->n_embd);
                    act[r] = (g / (1.0f + expf(-g))) * u;
                }
            }
        }
        int done_chunks = atomic_fetch_add_explicit(&c->exp_gu_done[m], 1, memory_order_acq_rel) + 1;
        if (done_chunks == chunks_per_exp) {
            if (fast_q8k_dn) {
                quantize_row_q8_K(c->acts + (size_t)m * c->inter,
                                  c->q8_acts + (size_t)m * c->q8_inter_blocks,
                                  c->inter);
            }
            atomic_store_explicit(&c->exp_ready[m], 1, memory_order_release);
        }
    }

    // Phase B: Down-projection + direct weighted accumulation into disjoint [r0, r1) slices
    const int n_dn_chunks = 8;
    const int chunk_rows_dn = (c->n_embd + n_dn_chunks - 1) / n_dn_chunks;
    const size_t drb = ggml_row_size(dtype, c->inter);
    float tmp_dn[2048];

    for (;;) {
        int ch = atomic_fetch_add_explicit(&c->phase_dn, 1, memory_order_relaxed);
        if (ch >= n_dn_chunks) break;
        int r0 = ch * chunk_rows_dn;
        int r1 = r0 + chunk_rows_dn;
        if (r1 > c->n_embd) r1 = c->n_embd;
        if (r0 >= r1) continue;

        for (int m = 0; m < c->n_miss; ++m) {
            while (atomic_load_explicit(&c->exp_ready[m], memory_order_acquire) == 0) {
                _mm_pause();
            }
            int ex = c->miss_ids[m];
            const uint8_t *dw = c->l->ffn_down_exps.data + (size_t)ex * c->d_exp_sz;
            if (fast_q8k_dn) {
                expert_mat_vec_cpu_rows(tmp_dn, dw, dtype, c->inter, c->n_embd,
                                        c->q8_acts + (size_t)m * c->q8_inter_blocks, r0, r1);
            } else {
                const float *act = c->acts + (size_t)m * c->inter;
                for (int r = r0; r < r1; ++r) {
                    tmp_dn[r] = dot_row_cpu(dw + (size_t)r * drb, dtype, act, c->inter);
                }
            }
            float w = c->miss_weights[m];
            for (int r = r0; r < r1; ++r) {
                c->out_accum[r] += w * tmp_dn[r];
            }
        }
    }
}

void qwen4_cpu_eval_misses(
    const q4_layer_t *l,
    const float *cur_host,
    const int *miss_ids,
    const float *miss_weights,
    int n_miss,
    int n_embd,
    int inter,
    float *out_accum
) {
    memset(out_accum, 0, (size_t)n_embd * sizeof(float));
    if (n_miss <= 0) return;

    const int exact = q4_is_exact();
    const int q5k_fast = q4_q5k_fast();
    block_q8_K q8_cur[16]; // 2048 / 256 = 8 blocks
    quantize_row_q8_K(cur_host, q8_cur, n_embd);

    float acts[16 * 512];
    block_q8_K q8_acts[16 * 4];
    int q8_inter_blocks = inter / QK_K;

    miss_ctx_t ctx;
    ctx.l = l;
    ctx.q8_cur = q8_cur;
    ctx.q8_acts = q8_acts;
    ctx.q8_inter_blocks = q8_inter_blocks;
    ctx.exact = exact;
    ctx.q5k_fast = q5k_fast;
    ctx.cur_host = cur_host;
    ctx.miss_ids = miss_ids;
    ctx.miss_weights = miss_weights;
    ctx.n_miss = n_miss;
    ctx.n_embd = n_embd;
    ctx.inter = inter;
    ctx.g_exp_sz = ggml_row_size((ggml_type_t)l->ffn_gate_exps.info.type, n_embd) * (size_t)inter;
    ctx.u_exp_sz = ggml_row_size((ggml_type_t)l->ffn_up_exps.info.type, n_embd) * (size_t)inter;
    ctx.d_exp_sz = ggml_row_size((ggml_type_t)l->ffn_down_exps.info.type, inter) * (size_t)n_embd;
    ctx.acts = acts;
    ctx.downs = NULL;
    ctx.out_accum = out_accum;
    atomic_init(&ctx.phase_gu, 0);
    atomic_init(&ctx.phase_dn, 0);

    tuff_cpool_t *pool = get_q4_cpool();
    if (q4_cpu_1bar() && n_miss <= 16 && n_embd <= 2048) {
        for (int m = 0; m < n_miss; ++m) {
            atomic_init(&ctx.exp_gu_done[m], 0);
            atomic_init(&ctx.exp_ready[m], 0);
        }
        tuff_cpool_run(pool, miss_1bar_worker, &ctx);
        return;
    }

    float downs[16 * 2048];
    ctx.downs = downs;
    tuff_cpool_run(pool, miss_gateup_worker, &ctx);

    const ggml_type_t dtype = (ggml_type_t)l->ffn_down_exps.info.type;
    if (q4_type_fast_q8k(dtype, exact, q5k_fast)) {
        for (int m = 0; m < n_miss; ++m) {
            quantize_row_q8_K(acts + (size_t)m * inter, q8_acts + (size_t)m * q8_inter_blocks, inter);
        }
    }

    tuff_cpool_run(pool, miss_down_worker, &ctx);

    for (int m = 0; m < n_miss; ++m) {
        float w = miss_weights[m];
        const float *dm = downs + (size_t)m * n_embd;
        for (int j = 0; j < n_embd; ++j) {
            out_accum[j] += w * dm[j];
        }
    }
}

// ============================================================================
// Batched CPU-miss evaluator (deduplicates shared experts across n_tok <= 512)
// ============================================================================

typedef struct {
    const q4_layer_t *l;
    const block_q8_K *q8_cur; // [n_tok * q8_embd_blocks]
    const block_q8_K *q8_acts; // [total_pairs * q8_inter_blocks]
    int q8_embd_blocks;
    int q8_inter_blocks;
    int exact;
    int q5k_fast;
    const float *cur_host_batch;
    int n_tok;
    int n_uniq;
    // Unique experts are bounded by the model's expert_count (256 for Qwen4), not by
    // n_tok: even a 512-token batch can touch at most one entry per expert.
    int u_ids[256];
    int u_cnt[256];
    int u_off[256];
    int *u_toks;    // [total_pairs]
    int *u_act_idx; // [total_pairs]
    int total_pairs;
    int n_embd;
    int inter;
    size_t g_exp_sz, u_exp_sz, d_exp_sz;
    float *acts;   // [total_pairs * inter]
    float *downs;  // [total_pairs * n_embd]
    atomic_int phase_gu;
    atomic_int phase_dn;

    // P3 grouped path: one task queue covering (expert, row_tile) for gate/up and down.
    // Gate/up tiles write acts; the last tile of an expert quantizes that expert's acts and
    // publishes group_ready[u]; down tiles spin on it. All buffers are pair-indexed, so tasks
    // never touch the same output element.
    int fast_gu;
    int fast_dn;
    int gu_tiles;
    int dn_tiles;
    int gu_tile_rows;
    int dn_tile_rows;
    int group_total_gu;
    int group_total_tasks;
    float *gu_scratch;        // [nthreads][8 * inter]: 4 gate cols + 4 up cols
    size_t gu_scratch_stride;
    atomic_int group_task;
    atomic_int group_gu_done[256];
    atomic_int group_ready[256];
} batch_miss_ctx_t;

static void batch_miss_gu_worker(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    batch_miss_ctx_t *c = (batch_miss_ctx_t *)arg;
    const int chunks_per_exp = 4;
    const int total = c->n_uniq * chunks_per_exp;
    const ggml_type_t gtype = (ggml_type_t)c->l->ffn_gate_exps.info.type;
    const ggml_type_t utype = (ggml_type_t)c->l->ffn_up_exps.info.type;
    const int chunk_rows = (c->inter + chunks_per_exp - 1) / chunks_per_exp;
    const int exact = c->exact;

    for (;;) {
        int task = atomic_fetch_add_explicit(&c->phase_gu, 1, memory_order_relaxed);
        if (task >= total) break;
        int u = task / chunks_per_exp;
        int ch = task % chunks_per_exp;
        int r0 = ch * chunk_rows;
        int r1 = r0 + chunk_rows;
        if (r1 > c->inter) r1 = c->inter;
        if (r0 >= r1) continue;

        int ex = c->u_ids[u];
        const uint8_t *gw = c->l->ffn_gate_exps.data + (size_t)ex * c->g_exp_sz;
        const uint8_t *uw = c->l->ffn_up_exps.data   + (size_t)ex * c->u_exp_sz;
        int cnt = c->u_cnt[u];
        int base = c->u_off[u];

        int p = 0;
        if (!exact && gtype == GGML_TYPE_Q4_K && utype == GGML_TYPE_Q4_K) {
            for (; p + 1 < cnt; p += 2) {
                int t0 = c->u_toks[base + p], t1 = c->u_toks[base + p + 1];
                float *a0 = c->acts + (size_t)c->u_act_idx[base + p] * c->inter;
                float *a1 = c->acts + (size_t)c->u_act_idx[base + p + 1] * c->inter;
                cpu_expert_gateup_swiglu_dual_rows(a0, a1, gw, uw,
                                                   c->q8_cur + (size_t)t0 * c->q8_embd_blocks,
                                                   c->q8_cur + (size_t)t1 * c->q8_embd_blocks,
                                                   c->n_embd, c->inter, r0, r1);
            }
            for (; p < cnt; ++p) {
                int t0 = c->u_toks[base + p];
                float *a0 = c->acts + (size_t)c->u_act_idx[base + p] * c->inter;
                cpu_expert_gateup_swiglu_rows(a0, gw, uw, c->q8_cur + (size_t)t0 * c->q8_embd_blocks,
                                              c->n_embd, c->inter, r0, r1);
            }
        } else if (q4_type_fast_q8k(gtype, exact, c->q5k_fast) &&
                   q4_type_fast_q8k(utype, exact, c->q5k_fast)) {
            float g_tmp[1024], u_tmp[1024];
            for (p = 0; p < cnt; ++p) {
                int t0 = c->u_toks[base + p];
                float *a0 = c->acts + (size_t)c->u_act_idx[base + p] * c->inter;
                expert_mat_vec_cpu_rows(g_tmp, gw, gtype, c->n_embd, c->inter, c->q8_cur + (size_t)t0 * c->q8_embd_blocks, r0, r1);
                expert_mat_vec_cpu_rows(u_tmp, uw, utype, c->n_embd, c->inter, c->q8_cur + (size_t)t0 * c->q8_embd_blocks, r0, r1);
                for (int r = r0; r < r1; ++r) {
                    float g = g_tmp[r];
                    a0[r] = (g / (1.0f + expf(-g))) * u_tmp[r];
                }
            }
        } else {
            size_t grb = ggml_row_size(gtype, c->n_embd);
            size_t urb = ggml_row_size(utype, c->n_embd);
            for (p = 0; p < cnt; ++p) {
                int t0 = c->u_toks[base + p];
                const float *cur = c->cur_host_batch + (size_t)t0 * c->n_embd;
                float *a0 = c->acts + (size_t)c->u_act_idx[base + p] * c->inter;
                for (int r = r0; r < r1; ++r) {
                    float g = dot_row_cpu(gw + (size_t)r * grb, gtype, cur, c->n_embd);
                    float uval = dot_row_cpu(uw + (size_t)r * urb, utype, cur, c->n_embd);
                    a0[r] = (g / (1.0f + expf(-g))) * uval;
                }
            }
        }
    }
}

static void batch_miss_dn_worker(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    batch_miss_ctx_t *c = (batch_miss_ctx_t *)arg;
    const int chunks_per_exp = 8;
    const int total = c->n_uniq * chunks_per_exp;
    const ggml_type_t dtype = (ggml_type_t)c->l->ffn_down_exps.info.type;
    const size_t drb = ggml_row_size(dtype, c->inter);
    const int chunk_rows = (c->n_embd + chunks_per_exp - 1) / chunks_per_exp;
    const int fast_q8k = q4_type_fast_q8k(dtype, c->exact, c->q5k_fast);

    for (;;) {
        int task = atomic_fetch_add_explicit(&c->phase_dn, 1, memory_order_relaxed);
        if (task >= total) break;
        int u = task / chunks_per_exp;
        int ch = task % chunks_per_exp;
        int r0 = ch * chunk_rows;
        int r1 = r0 + chunk_rows;
        if (r1 > c->n_embd) r1 = c->n_embd;
        if (r0 >= r1) continue;

        int ex = c->u_ids[u];
        const uint8_t *dw = c->l->ffn_down_exps.data + (size_t)ex * c->d_exp_sz;
        int cnt = c->u_cnt[u];
        int base = c->u_off[u];

        if (fast_q8k) {
            int p = 0;
            for (; p + 1 < cnt; p += 2) {
                int idx0 = c->u_act_idx[base + p], idx1 = c->u_act_idx[base + p + 1];
                expert_mat_vec_cpu_dual_rows(
                    c->downs + (size_t)idx0 * c->n_embd,
                    c->downs + (size_t)idx1 * c->n_embd,
                    dw, dtype, c->inter, c->n_embd,
                    c->q8_acts + (size_t)idx0 * c->q8_inter_blocks,
                    c->q8_acts + (size_t)idx1 * c->q8_inter_blocks,
                    r0, r1
                );
            }
            for (; p < cnt; ++p) {
                int idx0 = c->u_act_idx[base + p];
                expert_mat_vec_cpu_rows(
                    c->downs + (size_t)idx0 * c->n_embd,
                    dw, dtype, c->inter, c->n_embd,
                    c->q8_acts + (size_t)idx0 * c->q8_inter_blocks,
                    r0, r1
                );
            }
        } else {
            for (int p = 0; p < cnt; ++p) {
                int idx0 = c->u_act_idx[base + p];
                const float *act = c->acts + (size_t)idx0 * c->inter;
                float *dst = c->downs + (size_t)idx0 * c->n_embd;
                for (int r = r0; r < r1; ++r) {
                    dst[r] = dot_row_cpu(dw + (size_t)r * drb, dtype, act, c->inter);
                }
            }
        }
    }
}

static void batch_group_gateup_task(batch_miss_ctx_t *c, int tid, int u, int r0, int r1) {
    const int cnt = c->u_cnt[u];
    const int base = c->u_off[u];
    const int ex = c->u_ids[u];
    const ggml_type_t gtype = (ggml_type_t)c->l->ffn_gate_exps.info.type;
    const ggml_type_t utype = (ggml_type_t)c->l->ffn_up_exps.info.type;
    const uint8_t *gw = c->l->ffn_gate_exps.data + (size_t)ex * c->g_exp_sz;
    const uint8_t *uw = c->l->ffn_up_exps.data   + (size_t)ex * c->u_exp_sz;

    float *g_base = c->gu_scratch + (size_t)tid * c->gu_scratch_stride;
    float *u_base = g_base + (size_t)4 * c->inter;

    if (c->fast_gu) {
        for (int p = 0; p < cnt; p += 4) {
            int ncols = cnt - p;
            if (ncols > 4) ncols = 4;

            if (ncols == 1) {
                int idx = c->u_act_idx[base + p];
                int tok = c->u_toks[base + p];
                const block_q8_K *q8 = c->q8_cur + (size_t)tok * c->q8_embd_blocks;
                float *act = c->acts + (size_t)idx * c->inter;
                if (gtype == GGML_TYPE_Q4_K && utype == GGML_TYPE_Q4_K) {
                    cpu_expert_gateup_swiglu_rows(act, gw, uw, q8, c->n_embd, c->inter, r0, r1);
                } else {
                    expert_mat_vec_cpu_rows(g_base, gw, gtype, c->n_embd, c->inter, q8, r0, r1);
                    expert_mat_vec_cpu_rows(u_base, uw, utype, c->n_embd, c->inter, q8, r0, r1);
                    for (int r = r0; r < r1; ++r) {
                        float g = g_base[r];
                        act[r] = (g / (1.0f + expf(-g))) * u_base[r];
                    }
                }
                continue;
            }

            float *gdst[4] = { g_base, g_base + c->inter,
                               g_base + 2 * c->inter, g_base + 3 * c->inter };
            float *udst[4] = { u_base, u_base + c->inter,
                               u_base + 2 * c->inter, u_base + 3 * c->inter };
            const block_q8_K *q8[4] = { NULL, NULL, NULL, NULL };
            for (int cc = 0; cc < ncols; ++cc) {
                int tok = c->u_toks[base + p + cc];
                q8[cc] = c->q8_cur + (size_t)tok * c->q8_embd_blocks;
            }

            // Load each gate/up weight row once, dot it against 4 quantized tokens at a time.
            expert_mat_vec_cpu_multi_rows(gdst, gw, gtype, c->n_embd, c->inter, q8, ncols, r0, r1);
            expert_mat_vec_cpu_multi_rows(udst, uw, utype, c->n_embd, c->inter, q8, ncols, r0, r1);

            for (int cc = 0; cc < ncols; ++cc) {
                int idx = c->u_act_idx[base + p + cc];
                float *act = c->acts + (size_t)idx * c->inter;
                for (int r = r0; r < r1; ++r) {
                    float g = gdst[cc][r];
                    act[r] = (g / (1.0f + expf(-g))) * udst[cc][r];
                }
            }
        }
    } else {
        const size_t grb = ggml_row_size(gtype, c->n_embd);
        const size_t urb = ggml_row_size(utype, c->n_embd);
        for (int p = 0; p < cnt; ++p) {
            int idx = c->u_act_idx[base + p];
            int tok = c->u_toks[base + p];
            const float *cur = c->cur_host_batch + (size_t)tok * c->n_embd;
            float *act = c->acts + (size_t)idx * c->inter;
            for (int r = r0; r < r1; ++r) {
                float g = dot_row_cpu(gw + (size_t)r * grb, gtype, cur, c->n_embd);
                float uval = dot_row_cpu(uw + (size_t)r * urb, utype, cur, c->n_embd);
                act[r] = (g / (1.0f + expf(-g))) * uval;
            }
        }
    }
}

static void batch_group_down_task(batch_miss_ctx_t *c, int u, int r0, int r1) {
    const int cnt = c->u_cnt[u];
    const int base = c->u_off[u];
    const int ex = c->u_ids[u];
    const ggml_type_t dtype = (ggml_type_t)c->l->ffn_down_exps.info.type;
    const uint8_t *dw = c->l->ffn_down_exps.data + (size_t)ex * c->d_exp_sz;

    if (c->fast_dn) {
        for (int p = 0; p < cnt; p += 4) {
            int ncols = cnt - p;
            if (ncols > 4) ncols = 4;

            if (ncols == 1) {
                int idx = c->u_act_idx[base + p];
                expert_mat_vec_cpu_rows(c->downs + (size_t)idx * c->n_embd, dw, dtype,
                                        c->inter, c->n_embd,
                                        c->q8_acts + (size_t)idx * c->q8_inter_blocks, r0, r1);
                continue;
            }

            float *dst[4] = { NULL, NULL, NULL, NULL };
            const block_q8_K *q8[4] = { NULL, NULL, NULL, NULL };
            for (int cc = 0; cc < ncols; ++cc) {
                int idx = c->u_act_idx[base + p + cc];
                dst[cc] = c->downs + (size_t)idx * c->n_embd;
                q8[cc] = c->q8_acts + (size_t)idx * c->q8_inter_blocks;
            }
            expert_mat_vec_cpu_multi_rows(dst, dw, dtype, c->inter, c->n_embd, q8, ncols, r0, r1);
        }
    } else {
        const size_t drb = ggml_row_size(dtype, c->inter);
        for (int p = 0; p < cnt; ++p) {
            int idx = c->u_act_idx[base + p];
            const float *act = c->acts + (size_t)idx * c->inter;
            float *dst = c->downs + (size_t)idx * c->n_embd;
            for (int r = r0; r < r1; ++r) {
                dst[r] = dot_row_cpu(dw + (size_t)r * drb, dtype, act, c->inter);
            }
        }
    }
}

// Single task queue: all gate/up (expert, row_tile) tasks come before all down tasks, so a down
// task can only be claimed after every gate/up task has an owner (it then spins until that
// expert's acts are quantized, never deadlocking because the owner makes progress). This keeps
// the whole grouped pass in one parallel region instead of a barrier per expert.
static void batch_group_worker(int tid, int nthreads, void *arg) {
    (void)nthreads;
    batch_miss_ctx_t *c = (batch_miss_ctx_t *)arg;

    for (;;) {
        int task = atomic_fetch_add_explicit(&c->group_task, 1, memory_order_relaxed);
        if (task >= c->group_total_tasks) break;

        if (task < c->group_total_gu) {
            int u = task / c->gu_tiles;
            int ch = task % c->gu_tiles;
            int r0 = ch * c->gu_tile_rows;
            int r1 = r0 + c->gu_tile_rows;
            if (r1 > c->inter) r1 = c->inter;

            if (r0 < r1) batch_group_gateup_task(c, tid, u, r0, r1);

            int done = atomic_fetch_add_explicit(&c->group_gu_done[u], 1, memory_order_acq_rel) + 1;
            if (done == c->gu_tiles) {
                if (c->fast_dn) {
                    int base = c->u_off[u];
                    for (int p = 0; p < c->u_cnt[u]; ++p) {
                        int idx = c->u_act_idx[base + p];
                        quantize_row_q8_K(c->acts + (size_t)idx * c->inter,
                                          (block_q8_K *)c->q8_acts + (size_t)idx * c->q8_inter_blocks,
                                          c->inter);
                    }
                }
                atomic_store_explicit(&c->group_ready[u], 1, memory_order_release);
            }
        } else {
            int dt = task - c->group_total_gu;
            int u = dt / c->dn_tiles;
            int ch = dt % c->dn_tiles;
            int r0 = ch * c->dn_tile_rows;
            int r1 = r0 + c->dn_tile_rows;
            if (r1 > c->n_embd) r1 = c->n_embd;

            while (atomic_load_explicit(&c->group_ready[u], memory_order_acquire) == 0) {
                _mm_pause();
            }
            if (r0 < r1) batch_group_down_task(c, u, r0, r1);
        }
    }
}

void qwen4_cpu_eval_misses_batch(
    const q4_layer_t *l,
    const float *cur_host_batch,
    int n_tok,
    const int *miss_ids,
    const float *miss_weights,
    const int *n_miss_per_tok,
    int n_embd,
    int inter,
    float *out_accum_batch
) {
    memset(out_accum_batch, 0, (size_t)n_tok * n_embd * sizeof(float));
    int total_pairs = 0;
    for (int t = 0; t < n_tok; ++t) total_pairs += n_miss_per_tok[t];
    if (total_pairs <= 0) return;

    const int exact = q4_is_exact();
    const int q5k_fast = q4_q5k_fast();
    const int q8_embd_blocks = n_embd / QK_K;

    static __thread block_q8_K *tl_q8_cur = NULL;
    static __thread int tl_q8_cur_cap = 0;
    int need_q8_cur = n_tok * q8_embd_blocks;
    if (need_q8_cur > tl_q8_cur_cap) {
        int new_cap = (need_q8_cur + 63) & ~63;
        free(tl_q8_cur);
        tl_q8_cur = (block_q8_K *)aligned_alloc(64, (size_t)new_cap * sizeof(block_q8_K));
        tl_q8_cur_cap = new_cap;
    }
    for (int t = 0; t < n_tok; ++t) {
        if (n_miss_per_tok[t] > 0) {
            quantize_row_q8_K(cur_host_batch + (size_t)t * n_embd, tl_q8_cur + (size_t)t * q8_embd_blocks, n_embd);
        }
    }

    batch_miss_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.l = l;
    ctx.q8_cur = tl_q8_cur;
    ctx.q8_embd_blocks = q8_embd_blocks;
    ctx.exact = exact;
    ctx.q5k_fast = q5k_fast;
    ctx.cur_host_batch = cur_host_batch;
    ctx.n_tok = n_tok;
    ctx.n_embd = n_embd;
    ctx.inter = inter;
    ctx.q8_inter_blocks = inter / QK_K;
    ctx.g_exp_sz = ggml_row_size((ggml_type_t)l->ffn_gate_exps.info.type, n_embd) * (size_t)inter;
    ctx.u_exp_sz = ggml_row_size((ggml_type_t)l->ffn_up_exps.info.type, n_embd) * (size_t)inter;
    ctx.d_exp_sz = ggml_row_size((ggml_type_t)l->ffn_down_exps.info.type, inter) * (size_t)n_embd;

    static __thread int   *tl_u_toks = NULL;
    static __thread int   *tl_u_act_idx = NULL;
    static __thread float *tl_u_wts = NULL;
    static __thread float *tl_acts = NULL;
    static __thread float *tl_downs = NULL;
    static __thread block_q8_K *tl_q8_acts = NULL;
    static __thread int tl_cap = 0;
    static __thread int tl_q8_acts_blocks = 0;
    if (total_pairs > tl_cap || ctx.q8_inter_blocks > tl_q8_acts_blocks) {
        int new_cap = (total_pairs > tl_cap) ? ((total_pairs + 15) & ~15) : tl_cap;
        int new_blocks = (ctx.q8_inter_blocks > tl_q8_acts_blocks) ? ctx.q8_inter_blocks : tl_q8_acts_blocks;
        if (new_blocks < 4) new_blocks = 4;
        free(tl_u_toks); free(tl_u_act_idx); free(tl_u_wts);
        free(tl_acts); free(tl_downs); free(tl_q8_acts);
        tl_u_toks    = (int *)aligned_alloc(64, (size_t)new_cap * sizeof(int));
        tl_u_act_idx = (int *)aligned_alloc(64, (size_t)new_cap * sizeof(int));
        tl_u_wts     = (float *)aligned_alloc(64, (size_t)new_cap * sizeof(float));
        tl_acts      = (float *)aligned_alloc(64, (size_t)new_cap * inter * sizeof(float));
        tl_downs     = (float *)aligned_alloc(64, (size_t)new_cap * n_embd * sizeof(float));
        tl_q8_acts   = (block_q8_K *)aligned_alloc(64, (size_t)new_cap * new_blocks * sizeof(block_q8_K));
        tl_cap = new_cap;
        tl_q8_acts_blocks = new_blocks;
    }
    ctx.u_toks = tl_u_toks;
    ctx.u_act_idx = tl_u_act_idx;
    float *u_wts = tl_u_wts;

    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_miss_per_tok[t]; ++k) {
            int ex = miss_ids[t * 16 + k];
            int u = -1;
            for (int j = 0; j < ctx.n_uniq; ++j) {
                if (ctx.u_ids[j] == ex) { u = j; break; }
            }
            if (u < 0) {
                u = ctx.n_uniq++;
                ctx.u_ids[u] = ex;
                ctx.u_cnt[u] = 0;
            }
            ctx.u_cnt[u]++;
        }
    }
    {
        int off = 0;
        for (int u = 0; u < ctx.n_uniq; ++u) {
            ctx.u_off[u] = off;
            off += ctx.u_cnt[u];
            ctx.u_cnt[u] = 0;
        }
    }
    int act_cursor = 0;
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_miss_per_tok[t]; ++k) {
            int ex = miss_ids[t * 16 + k];
            float w = miss_weights[t * 16 + k];
            int u = 0;
            for (int j = 0; j < ctx.n_uniq; ++j) {
                if (ctx.u_ids[j] == ex) { u = j; break; }
            }
            int pos = ctx.u_off[u] + ctx.u_cnt[u]++;
            ctx.u_toks[pos] = t;
            // Pair slots are contiguous per expert, so acts[q8_acts] for one expert form the
            // [M * inter] grouped buffer the P3 kernels stream through.
            ctx.u_act_idx[pos] = pos;
            u_wts[pos] = w;
            act_cursor++;
        }
    }
    ctx.total_pairs = act_cursor;
    ctx.acts = tl_acts;
    ctx.downs = tl_downs;
    ctx.q8_acts = tl_q8_acts;
    atomic_init(&ctx.phase_gu, 0);
    atomic_init(&ctx.phase_dn, 0);

    tuff_cpool_t *pool = get_q4_cpool();
    const ggml_type_t dtype = (ggml_type_t)l->ffn_down_exps.info.type;
    const int fast_dn = q4_type_fast_q8k(dtype, exact, q5k_fast) && (inter % QK_K == 0);

    int grouped = q4_cpu_grouped() && (n_tok >= 4) && (ctx.n_uniq > 0);
    if (grouped) {
        const ggml_type_t gtype = (ggml_type_t)l->ffn_gate_exps.info.type;
        const ggml_type_t utype = (ggml_type_t)l->ffn_up_exps.info.type;
        ctx.fast_gu = q4_type_fast_q8k(gtype, exact, q5k_fast) &&
                      q4_type_fast_q8k(utype, exact, q5k_fast) &&
                      (n_embd % QK_K == 0);
        ctx.fast_dn = fast_dn;
        ctx.gu_tiles = 4;
        ctx.dn_tiles = 8;
        ctx.gu_tile_rows = (inter + ctx.gu_tiles - 1) / ctx.gu_tiles;
        ctx.dn_tile_rows = (n_embd + ctx.dn_tiles - 1) / ctx.dn_tiles;
        ctx.group_total_gu = ctx.n_uniq * ctx.gu_tiles;
        ctx.group_total_tasks = ctx.group_total_gu + ctx.n_uniq * ctx.dn_tiles;

        const int nthreads = tuff_cpool_threads(pool);
        ctx.gu_scratch_stride = (size_t)8 * (size_t)inter;
        ctx.gu_scratch = (float *)malloc((size_t)nthreads * ctx.gu_scratch_stride * sizeof(float));
        if (!ctx.gu_scratch) {
            grouped = 0;
        } else {
            atomic_init(&ctx.group_task, 0);
            for (int u = 0; u < ctx.n_uniq; ++u) {
                atomic_init(&ctx.group_gu_done[u], 0);
                atomic_init(&ctx.group_ready[u], 0);
            }
            tuff_cpool_run(pool, batch_group_worker, &ctx);
            free(ctx.gu_scratch);
            ctx.gu_scratch = NULL;
        }
    }

    if (!grouped) {
        tuff_cpool_run(pool, batch_miss_gu_worker, &ctx);

        if (fast_dn) {
            for (int idx = 0; idx < ctx.total_pairs; ++idx) {
                quantize_row_q8_K(tl_acts + (size_t)idx * inter, tl_q8_acts + (size_t)idx * ctx.q8_inter_blocks, inter);
            }
        }

        tuff_cpool_run(pool, batch_miss_dn_worker, &ctx);
    }

    for (int u = 0; u < ctx.n_uniq; ++u) {
        int base = ctx.u_off[u];
        for (int p = 0; p < ctx.u_cnt[u]; ++p) {
            int t = ctx.u_toks[base + p];
            int idx = ctx.u_act_idx[base + p];
            float w = u_wts[base + p];
            const float *dm = tl_downs + (size_t)idx * n_embd;
            float *out = out_accum_batch + (size_t)t * n_embd;
            for (int j = 0; j < n_embd; ++j) {
                out[j] += w * dm[j];
            }
        }
    }
}
