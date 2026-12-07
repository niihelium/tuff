// CPU evaluation of MoE experts (hybrid miss path). See include/lfm25_cpu_expert.h.
//
// Bit-exactness contract (checked by tests/test_lfm25_cpu_expert.cu against the GPU kernels, memcmp):
//   per lane, per block   Q4_K: integer dp4a sums dot1/dot2, then
//                           sumf_d = fma(d8[0], (float)(dot1_0*sc0), 0); sumf_d = fma(d8[1], (float)(dot1_1*sc1), sumf_d)
//                           sumf_m likewise with dot2/m;  result = fma(sumf_d, d, -(sumf_m*dmin))
//                         Q6_K: sumf = fma(d8[0], (float)(dp4a0*sc0), 0); sumf = fma(d8[1], (float)(dp4a1*sc1), sumf)
//   lane accumulation     Q4_K: tmp += result (plain FADD); Q6_K: tmp = fma(d, sumf, tmp) (nvcc contracts tmp += d*sumf),
//                         over increasing kbx starting from 0.0f
//   warp reduction        for mask in 16,8,4,2,1: x[l] = x[l] + x[l^mask]; lane 0 is the row value
// This file must be compiled with -ffp-contract=off (set in CMake) so the C compiler adds no contractions of its own.
#include "lfm25_cpu_expert.h"
#include "lfm25_engine.h"
#include "tuff_cpu_dot.h"
#include "tuff_cpu_pool.h"
#include "ggml_types.h"
#include "cuda_check.h"
#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef lfm25_q8blk_t q8blk;

static inline int32_t ld32(const void *p) { int32_t v; memcpy(&v, p, 4); return v; }

// ---- scalar reference (literal transcription of the CUDA source) ----------------------------------------------------
static int dp4a_s(int a, int b) {
    int s = 0;
    for (int i = 0; i < 4; ++i) s += (int)(int8_t)((a >> (8 * i)) & 0xff) * (int)(int8_t)((b >> (8 * i)) & 0xff);
    return s;
}

static float dot_q4k_s(const block_q4_K *b, const q8blk *y, int iqs) {
    int v[2], u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const uint8_t *q4 = b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
    v[0] = ld32(q4);
    v[1] = ld32(q4 + 16);
    uint16_t scales[6];
    memcpy(scales, b->scales, 12);
    uint16_t aux[2];
    const int j = bq8_offset / 2;
    if (j < 2) {
        aux[0] = scales[j + 0] & 0x3f3f;
        aux[1] = scales[j + 2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
    }
    const uint8_t *sc = (const uint8_t *)aux;
    const uint8_t *m = sc + 2;
    for (int i = 0; i < 2; ++i) {
        const q8blk *bq8i = y + bq8_offset + i;
        d8[i] = h2f_c(bq8i->d);
        const int8_t *q8 = bq8i->qs + 4 * ((iqs / 2) % 4);
        u[2 * i + 0] = ld32(q8);
        u[2 * i + 1] = ld32(q8 + 16);
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = dp4a_s(v1i, u[2 * i + 1]) + dp4a_s(v0i, u[2 * i + 0]);
        const int dot2 = dp4a_s(0x01010101, u[2 * i + 1]) + dp4a_s(0x01010101, u[2 * i + 0]);
        sumf_d = fmaf(d8[i], (float)(dot1 * (int)sc[i]), sumf_d);
        sumf_m = fmaf(d8[i], (float)(dot2 * (int)m[i]), sumf_m);
    }
    const float prod = sumf_m * h2f_c(b->dmin);
    return fmaf(sumf_d, h2f_c(b->d), -prod);
}

static float dot_q6k_s(const block_q6_K *b, const q8blk *y, int iqs) {
    const int bq8_offset = 2 * 2 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = ld32(b->ql + 4 * iqs);
    const int vh = ld32(b->qh + 4 * (8 * (iqs / 16) + iqs % 8)) >> vh_shift;
    const int8_t *scales = b->scales + scale_offset;
    int u[2];
    float d8[2];
    for (int i = 0; i < 2; ++i) {
        u[i] = ld32(y[bq8_offset + 2 * i].qs + 4 * (iqs % 8));
        d8[i] = h2f_c(y[bq8_offset + 2 * i].d);
    }
    float sumf = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = (int)(((uint32_t)(vh >> (4 * i))) << 4) & 0x30303030;
        const int vv = vil | vih;
        int vi = 0;
        for (int bb = 0; bb < 4; ++bb) {   // __vsubss4: per-byte signed saturating subtract of 0x20
            int t = (int)(int8_t)((vv >> (8 * bb)) & 0xff) - 32;
            if (t < -128) t = -128;
            if (t > 127) t = 127;
            vi |= (t & 0xff) << (8 * bb);
        }
        sumf = fmaf(d8[i], (float)(dp4a_s(vi, u[i]) * sc), sumf);
    }
    return sumf;   // the caller applies d: tmp = fma(d, sumf, tmp) (nvcc contracts `tmp += d*sumf` in the Q6_K kernels)
}

static float reduce32_s(const float *acc) {
    float x[32], t[32];
    memcpy(x, acc, sizeof(x));
    for (int mask = 16; mask > 0; mask >>= 1) {
        for (int l = 0; l < 32; ++l) t[l] = x[l] + x[l ^ mask];
        memcpy(x, t, sizeof(x));
    }
    return x[0];
}

float lfm25_cpu_row_dot_scalar(int type, const void *row, const q8blk *y, int nblk) {
    float acc[32];
    for (int l = 0; l < 32; ++l) {
        float tmp = 0.0f;
        if (type == GGML_TYPE_Q4_K) {
            const int kqs = 2 * (l % 16);
            for (int kbx = l / 16; kbx < nblk; kbx += 2) tmp += dot_q4k_s((const block_q4_K *)row + kbx, y + kbx * 8, kqs);
        } else {
            for (int kbx = 0; kbx < nblk; kbx += 1) {
                const block_q6_K *b6 = (const block_q6_K *)row + kbx;
                tmp = fmaf(h2f_c(b6->d), dot_q6k_s(b6, y + kbx * 8, l), tmp);
            }
        }
        acc[l] = tmp;
    }
    return reduce32_s(acc);
}

// ---- persistent thread pool ---------------------------------------------------------------------------------------------
#define CHUNK_ROWS 8

typedef struct {
    int type, nblk, rows;
    size_t row_bytes;
    const char *w;
    const q8blk *y;
    float *dst;
    int first_task;
} cjob_t;

typedef struct {
    cjob_t jobs[16];
    int njobs;
    int scalar;
    int ntasks;
    atomic_int next_task;
} lfm25_cctx_t;

static void run_task(const lfm25_cctx_t *d, int t) {
    int j = d->njobs - 1;
    while (j > 0 && d->jobs[j].first_task > t) --j;
    const cjob_t *jb = &d->jobs[j];
    const int r0 = (t - jb->first_task) * CHUNK_ROWS;
    int r1 = r0 + CHUNK_ROWS;
    if (r1 > jb->rows) r1 = jb->rows;
    for (int r = r0; r < r1; ++r) {
        const void *row = jb->w + (size_t)r * jb->row_bytes;
        jb->dst[r] = d->scalar ? lfm25_cpu_row_dot_scalar(jb->type, row, jb->y, jb->nblk)
                               : tuff_row_dot_q4k_q8_1(jb->type, row, jb->y, jb->nblk);
    }
}

static void lfm25_pool_fn(int tid, int nthreads, void *arg) {
    (void)tid;
    (void)nthreads;
    lfm25_cctx_t *ctx = (lfm25_cctx_t *)arg;
    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= ctx->ntasks) break;
        run_task(ctx, t);
    }
}

// Run all rows of all jobs; returns when every row is written.
static void pool_run(tuff_cpool_t *p, const cjob_t *jobs, int njobs, int scalar) {
    if (njobs <= 0) return;
    lfm25_cctx_t ctx;
    int nt = 0;
    for (int j = 0; j < njobs; ++j) {
        ctx.jobs[j] = jobs[j];
        ctx.jobs[j].first_task = nt;
        nt += (jobs[j].rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
    }
    ctx.njobs = njobs;
    ctx.scalar = scalar;
    ctx.ntasks = nt;
    atomic_init(&ctx.next_task, 0);
    tuff_cpool_run(p, lfm25_pool_fn, &ctx);
}

// ---- hybrid orchestration ---------------------------------------------------------------------------------------------------
struct lfm25_cpu_expert {
    tuff_cpool_t *pool;
    int nthreads, dim, ffn, scalar;
    void *h_xq8, *h_act_q8;
    float *h_pre_gu, *h_pre_y;
    float *d_pre_gu, *d_pre_y;
};

lfm25_cpu_expert_t* lfm25_cpu_expert_create(int nthreads, int dim, int ffn_dim) {
    if (nthreads <= 0) {
        const char *e = getenv("LFM25_CPU_THREADS");
        nthreads = (e && *e) ? atoi(e) : 0;
    }
    if (nthreads > 64) nthreads = 64;
    const char *aff = getenv("TUFF_CPU_AFFINITY");
    int pin = (aff && aff[0] == '0') ? 0 : 1;
    lfm25_cpu_expert_t *ce = (lfm25_cpu_expert_t *)calloc(1, sizeof(*ce));
    if (!ce) return NULL;
    ce->dim = dim; ce->ffn = ffn_dim;
    CUDA_CHECK(cudaMallocHost(&ce->h_xq8, (size_t)(dim / 32) * 36));
    CUDA_CHECK(cudaMallocHost(&ce->h_act_q8, (size_t)4 * (ffn_dim / 32) * 36));
    CUDA_CHECK(cudaMallocHost((void **)&ce->h_pre_gu, (size_t)8 * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&ce->h_pre_y, (size_t)4 * dim * sizeof(float)));
    memset(ce->h_pre_gu, 0, (size_t)8 * ffn_dim * sizeof(float));
    memset(ce->h_pre_y, 0, (size_t)4 * dim * sizeof(float));
    CUDA_CHECK(cudaMalloc((void **)&ce->d_pre_gu, (size_t)8 * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&ce->d_pre_y, (size_t)4 * dim * sizeof(float)));
    CUDA_CHECK(cudaMemset(ce->d_pre_gu, 0, (size_t)8 * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMemset(ce->d_pre_y, 0, (size_t)4 * dim * sizeof(float)));
    ce->pool = tuff_cpool_create(nthreads, pin);
    if (!ce->pool) { lfm25_cpu_expert_free(ce); return NULL; }
    ce->nthreads = tuff_cpool_threads(ce->pool);
    return ce;
}

void lfm25_cpu_expert_free(lfm25_cpu_expert_t *ce) {
    if (!ce) return;
    tuff_cpool_destroy(ce->pool);
    cudaFreeHost(ce->h_xq8); cudaFreeHost(ce->h_act_q8); cudaFreeHost(ce->h_pre_gu); cudaFreeHost(ce->h_pre_y);
    cudaFree(ce->d_pre_gu); cudaFree(ce->d_pre_y);
    free(ce);
}

int lfm25_cpu_expert_threads(const lfm25_cpu_expert_t *ce) { return ce->nthreads; }
void lfm25_cpu_expert_set_scalar(lfm25_cpu_expert_t *ce, int scalar) { ce->scalar = scalar; }
void* lfm25_cpu_expert_host_xq8(lfm25_cpu_expert_t *ce) { return ce->h_xq8; }

void lfm25_cpu_expert_moe_ffn(lfm25_cpu_expert_t *ce, cudaStream_t stream, const void *d_xq8, const void *h_xq8,
                              const int *d_slot_ids, const float *d_topk_w,
                              const void *d_gate, const void *d_up, const void *d_down, int down_type,
                              float *d_act, void *d_act_q8, float *d_dst, bool accum, int dim, int ffn_dim,
                              size_t gate_stride, size_t up_stride, size_t down_stride,
                              unsigned miss_mask, const void *const hg[4], const void *const hu[4], const void *const hd[4]) {
    const unsigned all = 0xFu;
    miss_mask &= all;
    // 1. gate/up of the resident experts start on the GPU now; they overlap the CPU work below.
    if (miss_mask != all)
        lfm25_gpu_moe_gate_up(d_xq8, d_slot_ids, d_gate, d_up, d_act, dim, ffn_dim, gate_stride, up_stride, miss_mask, 0u, NULL);
    // 2. CPU: raw gate/up row dots of the missed experts.
    const int nblk_in = dim / 256, nblk_dn = ffn_dim / 256;
    cjob_t jobs[8];
    int nj = 0;
    for (int k = 0; k < 4; ++k) {
        if (!((miss_mask >> k) & 1u)) continue;
        cjob_t g = { GGML_TYPE_Q4_K, nblk_in, ffn_dim, (size_t)nblk_in * sizeof(block_q4_K), (const char *)hg[k],
                     (const q8blk *)h_xq8, ce->h_pre_gu + (size_t)(k * 2 + 0) * ffn_dim, 0 };
        cjob_t u = g;
        u.w = (const char *)hu[k];
        u.dst = ce->h_pre_gu + (size_t)(k * 2 + 1) * ffn_dim;
        jobs[nj++] = g;
        jobs[nj++] = u;
    }
    pool_run(ce->pool, jobs, nj, ce->scalar);
    CUDA_CHECK(cudaMemcpyAsync(ce->d_pre_gu, ce->h_pre_gu, (size_t)8 * ffn_dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    lfm25_gpu_moe_gate_up(d_xq8, d_slot_ids, d_gate, d_up, d_act, dim, ffn_dim, gate_stride, up_stride, all & ~miss_mask, miss_mask, ce->d_pre_gu);
    lfm25_gpu_quantize_q8_1(d_act, d_act_q8, 4 * ffn_dim);
    // 3. activations of the missed experts to the host, CPU down rows, back.
    CUDA_CHECK(cudaMemcpyAsync(ce->h_act_q8, d_act_q8, (size_t)4 * (ffn_dim / 32) * 36, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const size_t row_dn = (size_t)nblk_dn * (down_type == GGML_TYPE_Q6_K ? sizeof(block_q6_K) : sizeof(block_q4_K));
    nj = 0;
    for (int k = 0; k < 4; ++k) {
        if (!((miss_mask >> k) & 1u)) continue;
        cjob_t d = { down_type, nblk_dn, dim, row_dn, (const char *)hd[k],
                     (const q8blk *)ce->h_act_q8 + (size_t)k * (ffn_dim / 32), ce->h_pre_y + (size_t)k * dim, 0 };
        jobs[nj++] = d;
    }
    pool_run(ce->pool, jobs, nj, ce->scalar);
    CUDA_CHECK(cudaMemcpyAsync(ce->d_pre_y, ce->h_pre_y, (size_t)4 * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    lfm25_gpu_moe_down(d_act_q8, d_slot_ids, d_topk_w, d_down, down_type, d_dst, accum, dim, ffn_dim, down_stride, miss_mask, ce->d_pre_y);
}
