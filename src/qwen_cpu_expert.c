// Byte-identical CPU miss path for Qwen3.5/3.6 MoE architecture.
// See include/qwen_cpu_expert.h.
#include "qwen_cpu_expert.h"
#include "tuff_cpu_dot.h"
#include "tuff_cpu_pool.h"
#include "cuda_check.h"
#include "ggml_types.h"
#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef lfm25_q8blk_t q8blk;

#define CHUNK_ROWS 8

typedef struct {
    int type;
    int nblk;
    int rows;
    size_t row_bytes;
    const char *w;
    const q8blk *y;
    float *dst;
    int first_task;
} qwen_cjob_t;

typedef struct {
    qwen_cjob_t jobs[16];
    int njobs;
    int ntasks;
    atomic_int next_task;
} qwen_cctx_t;

static void run_task(const qwen_cctx_t *d, int t) {
    int j = d->njobs - 1;
    while (j > 0 && d->jobs[j].first_task > t) --j;
    const qwen_cjob_t *jb = &d->jobs[j];
    const int r0 = (t - jb->first_task) * CHUNK_ROWS;
    int r1 = r0 + CHUNK_ROWS;
    if (r1 > jb->rows) r1 = jb->rows;
    for (int r = r0; r < r1; ++r) {
        const void *row = jb->w + (size_t)r * jb->row_bytes;
        jb->dst[r] = tuff_row_dot_q4k_q8_1(jb->type, row, jb->y, jb->nblk);
    }
}

static void qwen_pool_fn(int tid, int nthreads, void *arg) {
    (void)tid;
    (void)nthreads;
    qwen_cctx_t *ctx = (qwen_cctx_t *)arg;
    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= ctx->ntasks) break;
        run_task(ctx, t);
    }
}

static void pool_run(tuff_cpool_t *p, const qwen_cjob_t *jobs, int njobs) {
    if (njobs <= 0) return;
    qwen_cctx_t ctx;
    int nt = 0;
    for (int j = 0; j < njobs; ++j) {
        ctx.jobs[j] = jobs[j];
        ctx.jobs[j].first_task = nt;
        nt += (jobs[j].rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
    }
    ctx.njobs = njobs;
    ctx.ntasks = nt;
    atomic_init(&ctx.next_task, 0);
    tuff_cpool_run(p, qwen_pool_fn, &ctx);
}

struct qwen_cpu_expert {
    tuff_cpool_t *pool;
    int nthreads, dim, ffn;
    void *h_xq8, *h_act_q8;
    float *h_pre_gu, *h_pre_y;
    float *d_pre_gu, *d_pre_y;
    float *d_act;
    void  *d_act_q8;
};

// Declared in src/gpu.cu
void gpu_qwen_moe_swiglu_pre_gu(cudaStream_t stream, const float *d_pre_gu,
                                float *d_act, void *d_act_q8,
                                unsigned miss_mask, int ffn_dim);

qwen_cpu_expert_t* qwen_cpu_expert_create(int nthreads, int dim, int ffn_dim) {
    if (nthreads <= 0) {
        const char *e = getenv("TUFF_CPU_THREADS");
        nthreads = (e && *e) ? atoi(e) : 0;
    }
    if (nthreads > 64) nthreads = 64;
    const char *aff = getenv("TUFF_CPU_AFFINITY");
    int pin = (aff && aff[0] == '0') ? 0 : 1;

    qwen_cpu_expert_t *ce = (qwen_cpu_expert_t *)calloc(1, sizeof(*ce));
    if (!ce) return NULL;
    ce->dim = dim;
    ce->ffn = ffn_dim;

    CUDA_CHECK(cudaMallocHost(&ce->h_xq8, (size_t)(dim / 32) * 36));
    CUDA_CHECK(cudaMallocHost(&ce->h_act_q8, (size_t)8 * (ffn_dim / 32) * 36));
    CUDA_CHECK(cudaMallocHost((void **)&ce->h_pre_gu, (size_t)8 * 2 * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&ce->h_pre_y, (size_t)8 * dim * sizeof(float)));

    memset(ce->h_pre_gu, 0, (size_t)8 * 2 * ffn_dim * sizeof(float));
    memset(ce->h_pre_y, 0, (size_t)8 * dim * sizeof(float));

    CUDA_CHECK(cudaMalloc((void **)&ce->d_pre_gu, (size_t)8 * 2 * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&ce->d_pre_y, (size_t)8 * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&ce->d_act, (size_t)8 * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ce->d_act_q8, (size_t)8 * (ffn_dim / 32) * 36));
    CUDA_CHECK(cudaMemset(ce->d_pre_gu, 0, (size_t)8 * 2 * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMemset(ce->d_pre_y, 0, (size_t)8 * dim * sizeof(float)));
    CUDA_CHECK(cudaMemset(ce->d_act, 0, (size_t)8 * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMemset(ce->d_act_q8, 0, (size_t)8 * (ffn_dim / 32) * 36));

    ce->pool = tuff_cpool_create(nthreads, pin);
    if (!ce->pool) { qwen_cpu_expert_free(ce); return NULL; }
    ce->nthreads = tuff_cpool_threads(ce->pool);
    return ce;
}

void qwen_cpu_expert_free(qwen_cpu_expert_t *ce) {
    if (!ce) return;
    tuff_cpool_destroy(ce->pool);
    cudaFreeHost(ce->h_xq8);
    cudaFreeHost(ce->h_act_q8);
    cudaFreeHost(ce->h_pre_gu);
    cudaFreeHost(ce->h_pre_y);
    cudaFree(ce->d_pre_gu);
    cudaFree(ce->d_pre_y);
    cudaFree(ce->d_act);
    cudaFree(ce->d_act_q8);
    free(ce);
}

int   qwen_cpu_expert_threads(const qwen_cpu_expert_t *ce) { return ce->nthreads; }
void* qwen_cpu_expert_host_xq8(qwen_cpu_expert_t *ce) { return ce->h_xq8; }
float* qwen_cpu_expert_host_pre_y(qwen_cpu_expert_t *ce) { return ce->h_pre_y; }
float* qwen_cpu_expert_d_pre_gu(qwen_cpu_expert_t *ce) { return ce->d_pre_gu; }
float* qwen_cpu_expert_d_pre_y(qwen_cpu_expert_t *ce) { return ce->d_pre_y; }


void qwen_cpu_expert_eval(qwen_cpu_expert_t *ce, cudaStream_t stream,
                          const void *d_xq8, int down_type,
                          int dim, int ffn_dim,
                          unsigned miss_mask,
                          const void *const hg[8], const void *const hu[8], const void *const hd[8]) {
    miss_mask &= 0xFFu;
    if (miss_mask == 0u) return;

    // 1. Download xq8 to host
    CUDA_CHECK(cudaMemcpyAsync(ce->h_xq8, d_xq8, (size_t)(dim / 32) * 36, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // 2. Gate/Up row dots on CPU
    const int nblk_in = dim / 256;
    const int nblk_dn = ffn_dim / 256;
    qwen_cjob_t jobs[16];
    int nj = 0;
    for (int k = 0; k < 8; ++k) {
        if (!((miss_mask >> k) & 1u)) continue;
        qwen_cjob_t g = { GGML_TYPE_Q4_K, nblk_in, ffn_dim, (size_t)nblk_in * sizeof(block_q4_K),
                          (const char *)hg[k], (const q8blk *)ce->h_xq8,
                          ce->h_pre_gu + (size_t)(2 * k + 0) * ffn_dim, 0 };
        qwen_cjob_t u = g;
        u.w = (const char *)hu[k];
        u.dst = ce->h_pre_gu + (size_t)(2 * k + 1) * ffn_dim;
        jobs[nj++] = g;
        jobs[nj++] = u;
    }
    pool_run(ce->pool, jobs, nj);

    // 3. Upload pre_gu to device and run GPU SwiGLU + Q8_1 quantize
    CUDA_CHECK(cudaMemcpyAsync(ce->d_pre_gu, ce->h_pre_gu, (size_t)8 * 2 * ffn_dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    gpu_qwen_moe_swiglu_pre_gu(stream, ce->d_pre_gu, ce->d_act, ce->d_act_q8, miss_mask, ffn_dim);

    // 4. Download missed experts' act_q8 to host
    CUDA_CHECK(cudaMemcpyAsync(ce->h_act_q8, ce->d_act_q8, (size_t)8 * (ffn_dim / 32) * 36, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // 5. Down row dots on CPU
    const size_t row_dn = (size_t)nblk_dn * (down_type == GGML_TYPE_Q6_K ? sizeof(block_q6_K) : sizeof(block_q4_K));
    nj = 0;
    for (int k = 0; k < 8; ++k) {
        if (!((miss_mask >> k) & 1u)) continue;
        qwen_cjob_t d = { down_type, nblk_dn, dim, row_dn, (const char *)hd[k],
                          (const q8blk *)ce->h_act_q8 + (size_t)k * (ffn_dim / 32),
                          ce->h_pre_y + (size_t)k * dim, 0 };
        jobs[nj++] = d;
    }
    pool_run(ce->pool, jobs, nj);

    // 6. Upload pre_y to device
    CUDA_CHECK(cudaMemcpyAsync(ce->d_pre_y, ce->h_pre_y, (size_t)8 * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
}

// ---------------------------------------------------------------------------------------------
// Cache-invariant CPU miss path (2026-10-18): the pieces of a routed expert, each bit-identical
// to the GPU hit path, so the decode output never depends on which experts are resident.
//   gate/up row dots   = vec_dot_q4_K_q8_1 lane math (tuff_row_dot_q4k_q8_1, proven by qwen-cpu-expert-test)
//   SwiGLU             = tuff_swiglu (include/tuff_silu.h, same IEEE op sequence as the device)
//   act -> q8_1        = quantize_q8_1_kernel (warp-butterfly sum order emulated below)
//   down row dots      = vec_dot_q4_K / q6_K_q8_1 lane math
// This file is compiled with -ffp-contract=off, which the bit-identity relies on.
// ---------------------------------------------------------------------------------------------
#include "tuff_silu.h"

void qwen_exact_gateup_rows(const void *gw, const void *uw, const void *xq8, int dim,
                            float *act, int r0, int r1) {
    const int nblk = dim / 256;
    const size_t rb = (size_t)nblk * sizeof(block_q4_K);
    for (int r = r0; r < r1; ++r) {
        const float g = tuff_row_dot_q4k_q8_1(GGML_TYPE_Q4_K, (const block_q4_K *)((const char *)gw + (size_t)r * rb), (const q8blk *)xq8, nblk);
        const float u = tuff_row_dot_q4k_q8_1(GGML_TYPE_Q4_K, (const block_q4_K *)((const char *)uw + (size_t)r * rb), (const q8blk *)xq8, nblk);
        act[r] = tuff_swiglu(g, u);
    }
}

// quantize_q8_1_kernel, block by block: amax over the 32 lanes (max is order-free), the sum in
// the order lane 0 accumulates it through the xor butterfly, d = amax/127, q = round(x/d).
void qwen_exact_quant_q8_1(const float *x, void *yv, int n) {
    q8blk *y = (q8blk *)yv;
    for (int b = 0; b < n / 32; ++b) {
        const float *xb = x + (size_t)b * 32;
        float v[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) { v[i] = xb[i]; amax = fmaxf(amax, fabsf(xb[i])); }
        for (int m = 16; m > 0; m >>= 1) {
            float w[32];
            for (int i = 0; i < 32; ++i) w[i] = v[i] + v[i ^ m];
            memcpy(v, w, sizeof v);
        }
        const float d = amax / 127.0f;
        for (int i = 0; i < 32; ++i) y[b].qs[i] = amax == 0.0f ? 0 : (int8_t)roundf(xb[i] / d);
        y[b].d = (uint16_t)_cvtss_sh(d, 0);
        y[b].s = (uint16_t)_cvtss_sh(v[0], 0);
    }
}

void qwen_exact_down_rows(int type, const void *dw, const void *aq8, int ffn, float *y, int r0, int r1) {
    const int nblk = ffn / 256;
    const size_t rb = (size_t)nblk * (type == GGML_TYPE_Q6_K ? sizeof(block_q6_K) : sizeof(block_q4_K));
    for (int r = r0; r < r1; ++r)
        y[r] = tuff_row_dot_q4k_q8_1(type, (const char *)dw + (size_t)r * rb, (const q8blk *)aq8, nblk);
}
