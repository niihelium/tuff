#include "tuff_prefill_moe.h"
#include "tuff_cpu_pool.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double tpm_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static inline size_t tpm_align16(size_t v) {
    return (v + 15u) & ~((size_t)15);
}

static inline size_t tpm_align256(size_t v) {
    return (v + 255u) & ~((size_t)255);
}

// Env flag helper: unset/empty -> def, "0..." -> 0, anything else -> 1.
static int tpm_env_flag(const char *name, int def) {
    const char *e = getenv(name);
    if (!e || !e[0]) return def;
    return (e[0] != '0');
}

#if defined(__x86_64__) || defined(__i386__)
#define TPM_NT_X86 1
#else
#define TPM_NT_X86 0
#endif

#if TPM_NT_X86
// PF12: packed host weights are written once by the CPU and then only read by the
// PCIe DMA engine, so non-temporal stores avoid the write-allocate/RFO traffic that
// a regular memcpy() adds to the pinned destination.  GCC 13's <immintrin.h> pulls
// in AMX intrinsics that nvcc 12.4 cannot parse, so emit the AVX store directly
// instead of using _mm256_stream_si256().
__attribute__((always_inline, target("avx2")))
static inline void tpm_nt_store32(void *dst, const void *src) {
    __asm__ __volatile__("vmovdqu (%0), %%ymm0\n\t"
                         "vmovntdq %%ymm0, (%1)"
                         : : "r"(src), "r"(dst) : "ymm0", "memory");
}

__attribute__((target("avx2")))
static void tpm_copy_nt(void *dst, const void *src, size_t n) {
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;

    // Align the destination up to a 32-byte boundary.  The head/tail span a cache
    // line that no NT store touches, so a line is never written by both a normal
    // store and an NT store (which would need extra ordering care).
    const size_t head = (size_t)((uintptr_t)d & 31u);
    if (head) {
        size_t h = 32u - head;
        if (h > n) h = n;
        memcpy(d, s, h);
        d += h; s += h; n -= h;
    }
    while (n >= 128) {
        tpm_nt_store32(d +  0, s +  0);
        tpm_nt_store32(d + 32, s + 32);
        tpm_nt_store32(d + 64, s + 64);
        tpm_nt_store32(d + 96, s + 96);
        d += 128; s += 128; n -= 128;
    }
    while (n >= 32) {
        tpm_nt_store32(d, s);
        d += 32; s += 32; n -= 32;
    }
    if (n) memcpy(d, s, n);

    // Flush the write-combining buffers before cudaMemcpyAsync() hands the buffer
    // to the DMA engine, and drop the dirty upper YMM state.
    __asm__ __volatile__("sfence\n\tvzeroupper" ::: "memory");
}

static int tpm_cpu_has_avx2(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
}
#else
static int tpm_cpu_has_avx2(void) { return 0; }
#endif

static inline void tpm_host_copy(void *dst, const void *src, size_t n, int nt_copy) {
#if TPM_NT_X86
    // Tiny copies do not amortize the NT-store alignment/sfence overhead.
    if (nt_copy && n >= 4096) {
        tpm_copy_nt(dst, src, n);
        return;
    }
#else
    (void)nt_copy;
#endif
    memcpy(dst, src, n);
}

typedef struct {
    size_t off_gate;
    size_t off_up;
    size_t off_down;
    size_t off_sgu;
    size_t off_sdown;
    size_t off_offs;
    size_t off_tok;
    size_t off_pw;
    size_t total_bytes;
} tpm_meta_layout_t;

struct tuff_prefill_moe_ctx {
    int    max_S;
    int    max_k_used;
    int    max_experts;
    int    max_ffn_dim;
    size_t max_pairs;
    size_t bank_bytes;
    size_t meta_bytes;

    // Device & pinned host staging banks (2-bank ping-pong)
    void  *d_bank[2];
    void  *h_bank[2];

    // Device & pinned host metadata buffers: 1 for hits, 2 for miss banks
    void  *d_meta_hit;
    void  *h_meta_hit;
    void  *d_meta[2];
    void  *h_meta[2];

    // Device activation scratch [max_pairs, max_ffn_dim]
    float *d_act;

    // Host grouping scratch (preallocated to avoid per-layer malloc)
    int   *h_exp_counts;
    int   *h_exp_cursor;
    int   *h_hit_exps;
    int   *h_miss_exps;
    int   *h_all_offs;
    int   *h_all_tok_idx;
    float *h_all_pair_w;

    // Async copy stream & synchronization events
    cudaStream_t copy_stream;
    cudaEvent_t  ev_h2d_done[2];
    cudaEvent_t  ev_comp_done[2];
    cudaEvent_t  ev_hit_h2d_done;
    cudaEvent_t  ev_hit_comp_done;

    bool bank_h2d_recorded[2];
    bool bank_comp_recorded[2];
    bool hit_h2d_recorded;
    bool hit_comp_recorded;

    // Persistent pinned physical-core worker pool for high-bandwidth host staging copies
    tuff_cpool_t *cpool;

    // PF12 tuning flags (read once at creation so the hot path does no getenv).
    int fast_pack;   // TUFF_TPM_FAST_PACK: cross-layer overlap, default 1
    int nt_copy;     // TUFF_TPM_NT_COPY:   AVX NT packing stores, default 1
};

static size_t tpm_max_meta_bytes(int max_experts, size_t max_pairs) {
    size_t c = 0;
    c += tpm_align16((size_t)max_experts * sizeof(const void *));       // w_gate
    c += tpm_align16((size_t)max_experts * sizeof(const void *));       // w_up
    c += tpm_align16((size_t)max_experts * sizeof(const void *));       // w_down
    c += tpm_align16((size_t)max_experts * sizeof(float));              // scale_gu
    c += tpm_align16((size_t)max_experts * sizeof(float));              // scale_down
    c += tpm_align16((size_t)(max_experts + 1) * sizeof(int));          // exp_offs
    c += tpm_align16(max_pairs * sizeof(int));                          // tok_idx
    c += tpm_align16(max_pairs * sizeof(float));                        // pair_w
    return tpm_align256(c);
}

static size_t tpm_compute_bank_target(size_t free_b, size_t headroom, size_t min_bank_bytes) {
    if (free_b <= headroom) return 0;
    const size_t avail = free_b - headroom;
    const size_t max_per_bank = avail / 2;
    if (max_per_bank < min_bank_bytes) return 0;

    size_t target = avail / 4;
    const size_t four_exp = (min_bank_bytes <= SIZE_MAX / 4) ? (4u * min_bank_bytes) : SIZE_MAX;
    if (target < four_exp) target = four_exp;

    const size_t cap48 = 48ULL * 1024ULL * 1024ULL;
    if (target > cap48) target = cap48;
    if (target < min_bank_bytes) target = min_bank_bytes;
    if (target > max_per_bank) target = max_per_bank;

    target = (target / 256u) * 256u;
    if (target < min_bank_bytes) return 0;
    return target;
}

tuff_prefill_moe_ctx_t* tuff_prefill_moe_ctx_create(
        int    max_S,
        int    k_used,
        int    max_experts,
        int    max_ffn_dim,
        size_t max_expert_total_bytes) {
    if (max_S <= 0 || k_used <= 0 || max_experts <= 0 || max_ffn_dim <= 0 || max_expert_total_bytes == 0) {
        return NULL;
    }
    if ((size_t)max_S > SIZE_MAX / (size_t)k_used) return NULL;
    const size_t max_pairs = (size_t)max_S * (size_t)k_used;
    if (max_pairs > SIZE_MAX / (size_t)max_ffn_dim) return NULL;
    const size_t act_elems = max_pairs * (size_t)max_ffn_dim;
    if (act_elems > SIZE_MAX / sizeof(float)) return NULL;
    const size_t act_bytes = act_elems * sizeof(float);

    tuff_prefill_moe_ctx_t *ctx = (tuff_prefill_moe_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->max_S       = max_S;
    ctx->max_k_used  = k_used;
    ctx->max_experts = max_experts;
    ctx->max_ffn_dim = max_ffn_dim;
    ctx->max_pairs   = max_pairs;
    ctx->meta_bytes  = tpm_max_meta_bytes(max_experts, max_pairs);

    // Host grouping scratch
    ctx->h_exp_counts  = (int *)malloc((size_t)max_experts * sizeof(int));
    ctx->h_exp_cursor  = (int *)malloc((size_t)max_experts * sizeof(int));
    ctx->h_hit_exps    = (int *)malloc((size_t)max_experts * sizeof(int));
    ctx->h_miss_exps   = (int *)malloc((size_t)max_experts * sizeof(int));
    ctx->h_all_offs    = (int *)malloc((size_t)(max_experts + 1) * sizeof(int));
    ctx->h_all_tok_idx = (int *)malloc(max_pairs * sizeof(int));
    ctx->h_all_pair_w  = (float *)malloc(max_pairs * sizeof(float));
    if (!ctx->h_exp_counts || !ctx->h_exp_cursor || !ctx->h_hit_exps ||
        !ctx->h_miss_exps || !ctx->h_all_offs || !ctx->h_all_tok_idx || !ctx->h_all_pair_w) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }

    // Worst-case per-expert footprint with up to 3 separately 256-aligned weight tensors.
    const size_t min_bank_bytes = tpm_align256(max_expert_total_bytes) + 768u;
    const size_t min_headroom   = 16ULL * 1024ULL * 1024ULL;
    const size_t pref_headroom  = 32ULL * 1024ULL * 1024ULL;
    const size_t scratch_vram   = act_bytes + 3u * ctx->meta_bytes;
    const char  *tm_env         = getenv("TUFF_TIMING");
    const int    log_on         = (tm_env && tm_env[0] == '1');

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }
    (void)total_b;

    if (free_b <= min_headroom + scratch_vram + 2u * min_bank_bytes) {
        if (log_on) {
            fprintf(stderr, "[PREFILL-MOE] init skipped: max_S=%d free=%.1f MiB need>=%.1f MiB\n",
                    max_S, (double)free_b / 1048576.0,
                    (double)(min_headroom + scratch_vram + 2u * min_bank_bytes) / 1048576.0);
        }
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }

    // Allocate device scratch first so remaining free VRAM is exact.
    if (cudaMalloc((void **)&ctx->d_act, act_bytes) != cudaSuccess) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }
    if (cudaMalloc(&ctx->d_meta_hit, ctx->meta_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_meta[0], ctx->meta_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_meta[1], ctx->meta_bytes) != cudaSuccess) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }
    if (cudaMallocHost(&ctx->h_meta_hit, ctx->meta_bytes) != cudaSuccess ||
        cudaMallocHost(&ctx->h_meta[0], ctx->meta_bytes) != cudaSuccess ||
        cudaMallocHost(&ctx->h_meta[1], ctx->meta_bytes) != cudaSuccess) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }

    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }

    size_t target_bank = tpm_compute_bank_target(free_b, pref_headroom, min_bank_bytes);
    if (target_bank == 0) {
        target_bank = tpm_compute_bank_target(free_b, min_headroom, min_bank_bytes);
    }
    if (target_bank == 0) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }

    // Allocate 2 device banks + 2 pinned host banks, halving down to min_bank_bytes if needed.
    bool banks_ok = false;
    while (target_bank >= min_bank_bytes) {
        if (cudaMalloc(&ctx->d_bank[0], target_bank) == cudaSuccess &&
            cudaMalloc(&ctx->d_bank[1], target_bank) == cudaSuccess &&
            cudaMallocHost(&ctx->h_bank[0], target_bank) == cudaSuccess &&
            cudaMallocHost(&ctx->h_bank[1], target_bank) == cudaSuccess) {
            ctx->bank_bytes = target_bank;
            banks_ok = true;
            break;
        }
        // Clear any partial bank allocations before retrying smaller size.
        for (int b = 0; b < 2; ++b) {
            if (ctx->d_bank[b]) { cudaFree(ctx->d_bank[b]);     ctx->d_bank[b] = NULL; }
            if (ctx->h_bank[b]) { cudaFreeHost(ctx->h_bank[b]); ctx->h_bank[b] = NULL; }
        }
        (void)cudaGetLastError();
        if (target_bank == min_bank_bytes) break;
        size_t next_bank = (target_bank / 2u / 256u) * 256u;
        if (next_bank < min_bank_bytes) next_bank = min_bank_bytes;
        target_bank = next_bank;
    }
    if (!banks_ok) {
        if (log_on) {
            fprintf(stderr, "[PREFILL-MOE] bank alloc failed: max_S=%d min_bank=%.1f MiB\n",
                    max_S, (double)min_bank_bytes / 1048576.0);
        }
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }
    if (log_on) {
        size_t f_after = 0, t_after = 0;
        cudaMemGetInfo(&f_after, &t_after);
        fprintf(stderr, "[PREFILL-MOE] max_S=%d bank=%.1f MiB x2 d_act=%.1f MiB free_after=%.1f MiB\n",
                max_S, (double)ctx->bank_bytes / 1048576.0, (double)act_bytes / 1048576.0,
                (double)f_after / 1048576.0);
    }

    if (cudaStreamCreateWithFlags(&ctx->copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }
    for (int b = 0; b < 2; ++b) {
        if (cudaEventCreateWithFlags(&ctx->ev_h2d_done[b], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx->ev_comp_done[b], cudaEventDisableTiming) != cudaSuccess) {
            tuff_prefill_moe_ctx_free(ctx);
            return NULL;
        }
    }
    if (cudaEventCreateWithFlags(&ctx->ev_hit_h2d_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_hit_comp_done, cudaEventDisableTiming) != cudaSuccess) {
        tuff_prefill_moe_ctx_free(ctx);
        return NULL;
    }

    ctx->fast_pack = tpm_env_flag("TUFF_TPM_FAST_PACK", 1);
    ctx->nt_copy   = tpm_env_flag("TUFF_TPM_NT_COPY", 1) && tpm_cpu_has_avx2();

    // Default pool size is min(physical_cores, 8): this 8C/16T host gets 8 threads
    // (7 pinned workers + the unpinned calling thread).  Packing is memory-bandwidth
    // bound, so SMT siblings would only add contention.
    ctx->cpool = tuff_cpool_create(0, 1);

    return ctx;
}

void tuff_prefill_moe_ctx_free(tuff_prefill_moe_ctx_t *ctx) {
    if (!ctx) return;

    if (ctx->copy_stream) {
        (void)cudaStreamSynchronize(ctx->copy_stream);
    }
    if (ctx->hit_h2d_recorded)  (void)cudaEventSynchronize(ctx->ev_hit_h2d_done);
    if (ctx->hit_comp_recorded) (void)cudaEventSynchronize(ctx->ev_hit_comp_done);
    for (int b = 0; b < 2; ++b) {
        if (ctx->bank_h2d_recorded[b])  (void)cudaEventSynchronize(ctx->ev_h2d_done[b]);
        if (ctx->bank_comp_recorded[b]) (void)cudaEventSynchronize(ctx->ev_comp_done[b]);
    }

    if (ctx->ev_hit_comp_done) (void)cudaEventDestroy(ctx->ev_hit_comp_done);
    if (ctx->ev_hit_h2d_done)  (void)cudaEventDestroy(ctx->ev_hit_h2d_done);
    for (int b = 0; b < 2; ++b) {
        if (ctx->ev_comp_done[b]) (void)cudaEventDestroy(ctx->ev_comp_done[b]);
        if (ctx->ev_h2d_done[b])  (void)cudaEventDestroy(ctx->ev_h2d_done[b]);
    }
    if (ctx->copy_stream) (void)cudaStreamDestroy(ctx->copy_stream);

    for (int b = 0; b < 2; ++b) {
        if (ctx->h_bank[b]) (void)cudaFreeHost(ctx->h_bank[b]);
        if (ctx->d_bank[b]) (void)cudaFree(ctx->d_bank[b]);
        if (ctx->h_meta[b]) (void)cudaFreeHost(ctx->h_meta[b]);
        if (ctx->d_meta[b]) (void)cudaFree(ctx->d_meta[b]);
    }
    if (ctx->h_meta_hit) (void)cudaFreeHost(ctx->h_meta_hit);
    if (ctx->d_meta_hit) (void)cudaFree(ctx->d_meta_hit);
    if (ctx->d_act)      (void)cudaFree(ctx->d_act);

    free(ctx->h_exp_counts);
    free(ctx->h_exp_cursor);
    free(ctx->h_hit_exps);
    free(ctx->h_miss_exps);
    free(ctx->h_all_offs);
    free(ctx->h_all_tok_idx);
    free(ctx->h_all_pair_w);
    if (ctx->cpool) tuff_cpool_destroy(ctx->cpool);
    free(ctx);
}

static tpm_meta_layout_t tpm_pack_meta(
        void                                *h_meta_buf,
        const tuff_prefill_moe_layer_desc_t *desc,
        const int                           *exp_ids,
        int                                  n_exps,
        const int                           *all_offs,
        const int                           *all_tok_idx,
        const float                         *all_pair_w,
        bool                                 use_bank,
        const uint8_t                       *bank_dev_base,
        size_t                               g_al,
        size_t                               u_al,
        size_t                               exp_bank_bytes) {
    uint8_t *hb = (uint8_t *)h_meta_buf;
    tpm_meta_layout_t L;
    memset(&L, 0, sizeof(L));

    int total_pairs = 0;
    for (int i = 0; i < n_exps; ++i) {
        const int e = exp_ids[i];
        total_pairs += all_offs[e + 1] - all_offs[e];
    }

    size_t cursor = 0;
    L.off_gate = cursor; cursor += tpm_align16((size_t)n_exps * sizeof(const void *));
    L.off_up   = cursor;
    if (!desc->fused_gu) cursor += tpm_align16((size_t)n_exps * sizeof(const void *));
    L.off_down = cursor; cursor += tpm_align16((size_t)n_exps * sizeof(const void *));
    if (desc->h_scale_gu) {
        L.off_sgu = cursor; cursor += tpm_align16((size_t)n_exps * sizeof(float));
    }
    if (desc->h_scale_down) {
        L.off_sdown = cursor; cursor += tpm_align16((size_t)n_exps * sizeof(float));
    }
    L.off_offs = cursor; cursor += tpm_align16((size_t)(n_exps + 1) * sizeof(int));
    L.off_tok  = cursor; cursor += tpm_align16((size_t)total_pairs * sizeof(int));
    L.off_pw   = cursor; cursor += tpm_align16((size_t)total_pairs * sizeof(float));
    L.total_bytes = cursor;

    const void **w_gate   = (const void **)(hb + L.off_gate);
    const void **w_up     = desc->fused_gu ? NULL : (const void **)(hb + L.off_up);
    const void **w_down   = (const void **)(hb + L.off_down);
    float       *s_gu     = desc->h_scale_gu   ? (float *)(hb + L.off_sgu)   : NULL;
    float       *s_down   = desc->h_scale_down ? (float *)(hb + L.off_sdown) : NULL;
    int         *exp_offs = (int *)(hb + L.off_offs);
    int         *tok_idx  = (int *)(hb + L.off_tok);
    float       *pair_w   = (float *)(hb + L.off_pw);

    int running = 0;
    exp_offs[0] = 0;
    for (int i = 0; i < n_exps; ++i) {
        const int e = exp_ids[i];
        if (use_bank) {
            const uint8_t *ebase = bank_dev_base + (size_t)i * exp_bank_bytes;
            w_gate[i] = ebase;
            if (!desc->fused_gu) w_up[i] = ebase + g_al;
            w_down[i] = ebase + g_al + u_al;
        } else {
            w_gate[i] = desc->d_gate[e];
            if (!desc->fused_gu) w_up[i] = desc->d_up[e];
            w_down[i] = desc->d_down[e];
        }
        if (s_gu)   s_gu[i]   = desc->h_scale_gu[e];
        if (s_down) s_down[i] = desc->h_scale_down[e];

        const int start = all_offs[e];
        const int cnt   = all_offs[e + 1] - start;
        memcpy(tok_idx + running, all_tok_idx + start, (size_t)cnt * sizeof(int));
        memcpy(pair_w  + running, all_pair_w  + start, (size_t)cnt * sizeof(float));
        running += cnt;
        exp_offs[i + 1] = running;
    }

    return L;
}

typedef struct {
    uint8_t       *dst_base;
    const tuff_prefill_moe_layer_desc_t *desc;
    const int     *miss_exps;
    int            batch_n;
    size_t         g_al;
    size_t         u_al;
    size_t         exp_bank_bytes;
    size_t         total_exp_bytes;
    int            nt_copy;
} tpm_pack_ctx_t;

static void tpm_pack_worker(int tid, int nthreads, void *arg) {
    const tpm_pack_ctx_t *p = (const tpm_pack_ctx_t *)arg;
    const size_t total = (size_t)p->batch_n * p->total_exp_bytes;
    const size_t b0 = (total * (size_t)tid) / (size_t)nthreads;
    const size_t b1 = (total * (size_t)(tid + 1)) / (size_t)nthreads;
    if (b0 >= b1) return;

    const size_t g_bytes = p->desc->gate_bytes;
    const size_t u_bytes = p->desc->up_bytes;
    const size_t d_bytes = p->desc->down_bytes;
    const int    fused   = p->desc->fused_gu;

    size_t pos = b0;
    while (pos < b1) {
        const size_t exp_idx = pos / p->total_exp_bytes;
        size_t in_exp        = pos % p->total_exp_bytes;
        const int e          = p->miss_exps[exp_idx];
        uint8_t *exp_dst     = p->dst_base + exp_idx * p->exp_bank_bytes;

        const uint8_t *src = NULL;
        uint8_t       *dst = NULL;
        size_t         rem_seg = 0;

        if (in_exp < g_bytes) {
            src     = (const uint8_t *)p->desc->h_gate[e] + in_exp;
            dst     = exp_dst + in_exp;
            rem_seg = g_bytes - in_exp;
        } else if (!fused && in_exp < g_bytes + u_bytes) {
            const size_t off = in_exp - g_bytes;
            src     = (const uint8_t *)p->desc->h_up[e] + off;
            dst     = exp_dst + p->g_al + off;
            rem_seg = u_bytes - off;
        } else {
            const size_t off = in_exp - g_bytes - (fused ? 0u : u_bytes);
            src     = (const uint8_t *)p->desc->h_down[e] + off;
            dst     = exp_dst + p->g_al + p->u_al + off;
            rem_seg = d_bytes - off;
        }

        const size_t rem_thr = b1 - pos;
        const size_t take    = (rem_seg < rem_thr) ? rem_seg : rem_thr;
        tpm_host_copy(dst, src, take, p->nt_copy);
        pos += take;
    }
}

static void tpm_pack_miss_weights(
        tuff_prefill_moe_ctx_t              *ctx,
        void                                *h_bank_buf,
        const tuff_prefill_moe_layer_desc_t *desc,
        const int                           *miss_exps,
        int                                  batch_n,
        size_t                               g_al,
        size_t                               u_al,
        size_t                               exp_bank_bytes) {
    const size_t total_exp_bytes = desc->gate_bytes + (desc->fused_gu ? 0u : desc->up_bytes) + desc->down_bytes;
    tpm_pack_ctx_t pctx = {
        .dst_base        = (uint8_t *)h_bank_buf,
        .desc            = desc,
        .miss_exps       = miss_exps,
        .batch_n         = batch_n,
        .g_al            = g_al,
        .u_al            = u_al,
        .exp_bank_bytes  = exp_bank_bytes,
        .total_exp_bytes = total_exp_bytes,
        .nt_copy         = ctx->nt_copy,
    };
    if (ctx->cpool && batch_n >= 1) {
        tuff_cpool_run(ctx->cpool, tpm_pack_worker, &pctx);
    } else {
        tpm_pack_worker(0, 1, &pctx);
    }
}

static void tpm_launch_grouped_gemms(
        const tuff_prefill_moe_layer_desc_t *desc,
        int                                  n_active_exps,
        const uint8_t                       *d_meta_base,
        const tpm_meta_layout_t             *L,
        const float                         *d_x,
        float                               *d_act,
        float                               *d_out,
        cudaStream_t                         stream) {
    const void *const *d_w_gate   = (const void *const *)(d_meta_base + L->off_gate);
    const void *const *d_w_up     = desc->fused_gu ? NULL : (const void *const *)(d_meta_base + L->off_up);
    const void *const *d_w_down   = (const void *const *)(d_meta_base + L->off_down);
    const float       *d_scale_gu = desc->h_scale_gu   ? (const float *)(d_meta_base + L->off_sgu)   : NULL;
    const float       *d_scale_dn = desc->h_scale_down ? (const float *)(d_meta_base + L->off_sdown) : NULL;
    const int         *d_exp_offs = (const int *)(d_meta_base + L->off_offs);
    const int         *d_tok_idx  = (const int *)(d_meta_base + L->off_tok);
    const float       *d_pair_w   = (const float *)(d_meta_base + L->off_pw);

    tuff_prefill_gemm_moe_gu(
        desc->gu_type,
        desc->fused_gu,
        desc->act_mode,
        desc->act_beta,
        desc->act_linear_beta,
        n_active_exps,
        d_w_gate,
        d_w_up,
        d_scale_gu,
        d_exp_offs,
        d_tok_idx,
        d_x,
        d_act,
        desc->in_dim,
        desc->ffn_dim,
        stream);

    tuff_prefill_gemm_moe_down(
        desc->down_type,
        n_active_exps,
        d_w_down,
        d_scale_dn,
        d_exp_offs,
        d_tok_idx,
        d_pair_w,
        d_act,
        d_out,
        desc->ffn_dim,
        desc->in_dim,
        stream);
}

static double g_tpm_prof_ev_wait  = 0.0;
static double g_tpm_prof_pack_w   = 0.0;
static double g_tpm_prof_pack_m   = 0.0;
static double g_tpm_prof_h2d_q    = 0.0;

static int tpm_stage_miss_batch(
        tuff_prefill_moe_ctx_t              *ctx,
        int                                  bank,
        const tuff_prefill_moe_layer_desc_t *desc,
        const int                           *batch_exps,
        int                                  batch_n,
        size_t                               g_al,
        size_t                               u_al,
        size_t                               exp_bank_bytes,
        tpm_meta_layout_t                   *out_layout) {
    const size_t weight_bytes = (size_t)batch_n * exp_bank_bytes;
    const char *prof_env = getenv("TUFF_PREFILL_PROF");
    const int prof_on = (prof_env && prof_env[0] == '1');
    double t0 = 0, t1 = 0, t2 = 0, t3 = 0;

    if (prof_on) t0 = tpm_now();
    // The only CPU-side wait before packing is the H2D that last *read* h_bank[bank].
    // There is deliberately no ev_comp_done[bank] wait here: compute only touches
    // d_bank[bank], so packing h_bank[bank] must overlap the GEMMs running from the
    // other bank.  The reuse of d_bank[bank] itself is ordered on copy_stream below.
    if (ctx->bank_h2d_recorded[bank]) {
        if (cudaEventSynchronize(ctx->ev_h2d_done[bank]) != cudaSuccess) return -1;
        ctx->bank_h2d_recorded[bank] = false;
    }
    if (prof_on) { t1 = tpm_now(); g_tpm_prof_ev_wait += t1 - t0; }

    tpm_pack_miss_weights(ctx, ctx->h_bank[bank], desc, batch_exps, batch_n, g_al, u_al, exp_bank_bytes);
    if (prof_on) { t2 = tpm_now(); g_tpm_prof_pack_w += t2 - t1; }

    *out_layout = tpm_pack_meta(
        ctx->h_meta[bank], desc, batch_exps, batch_n,
        ctx->h_all_offs, ctx->h_all_tok_idx, ctx->h_all_pair_w,
        true, (const uint8_t *)ctx->d_bank[bank], g_al, u_al, exp_bank_bytes);
    if (prof_on) { t3 = tpm_now(); g_tpm_prof_pack_m += t3 - t2; }

    // Stream-ordered guard for the device-side reuse: the next DMA into d_bank[bank]
    // (and the metadata upload that points at it) must not start until the GEMMs that
    // last consumed bank[bank] have retired.  cudaStreamWaitEvent snapshots the most
    // recent record, so a later ev_comp_done re-record cannot make this wait chase the
    // future.  This costs zero CPU time.
    if (ctx->bank_comp_recorded[bank]) {
        if (cudaStreamWaitEvent(ctx->copy_stream, ctx->ev_comp_done[bank], 0) != cudaSuccess) return -1;
    }
    if (cudaMemcpyAsync(ctx->d_bank[bank], ctx->h_bank[bank], weight_bytes,
                        cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_meta[bank], ctx->h_meta[bank], out_layout->total_bytes,
                        cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess) {
        return -1;
    }
    if (cudaEventRecord(ctx->ev_h2d_done[bank], ctx->copy_stream) != cudaSuccess) return -1;
    ctx->bank_h2d_recorded[bank] = true;
    if (prof_on) { g_tpm_prof_h2d_q += tpm_now() - t3; }
    return 0;
}

int tuff_prefill_moe_layer(
        tuff_prefill_moe_ctx_t              *ctx,
        const tuff_prefill_moe_layer_desc_t *desc,
        int                                  S,
        const int                           *h_topk_ids,
        const float                         *h_topk_w,
        const float                         *d_x,
        float                               *d_out,
        cudaStream_t                         compute_stream) {
    if (!ctx || !desc || S < 0 || !d_x || !d_out) return -1;
    if (S == 0) return 0;
    if (S > ctx->max_S ||
        desc->k_used <= 0 || desc->k_used > ctx->max_k_used ||
        desc->n_experts <= 0 || desc->n_experts > ctx->max_experts ||
        desc->in_dim <= 0 ||
        desc->ffn_dim <= 0 || desc->ffn_dim > ctx->max_ffn_dim ||
        !h_topk_ids || !h_topk_w ||
        desc->gate_bytes == 0 || desc->down_bytes == 0 ||
        (!desc->fused_gu && desc->up_bytes == 0)) {
        fprintf(stderr, "[TPM] bad args S=%d max_S=%d\n", S, ctx->max_S);
        return -1;
    }

    const int n_experts   = desc->n_experts;
    const int k_used      = desc->k_used;
    const int total_pairs = S * k_used;

    const size_t g_al           = tpm_align256(desc->gate_bytes);
    const size_t u_al           = desc->fused_gu ? 0u : tpm_align256(desc->up_bytes);
    const size_t d_al           = tpm_align256(desc->down_bytes);
    const size_t exp_bank_bytes = g_al + u_al + d_al;

    // 1. Validate routing and count pairs per expert on host.
    int *exp_counts  = ctx->h_exp_counts;
    int *exp_cursor  = ctx->h_exp_cursor;
    int *hit_exps    = ctx->h_hit_exps;
    int *miss_exps   = ctx->h_miss_exps;
    int *all_offs    = ctx->h_all_offs;
    int *all_tok_idx = ctx->h_all_tok_idx;
    float *all_pw    = ctx->h_all_pair_w;

    memset(exp_counts, 0, (size_t)n_experts * sizeof(int));
    for (int p = 0; p < total_pairs; ++p) {
        const int e = h_topk_ids[p];
        // PF11: slots masked by the hybrid CPU-tail path are encoded as -1.
        // Skip them so they are neither counted nor scattered below; the
        // caller accumulates those pairs on the CPU instead.
        if (e < 0) continue;
        if (e >= n_experts) return -1;
        exp_counts[e]++;
    }

    int n_hits = 0;
    int n_misses = 0;
    all_offs[0] = 0;
    for (int e = 0; e < n_experts; ++e) {
        all_offs[e + 1] = all_offs[e] + exp_counts[e];
        exp_cursor[e]   = all_offs[e];
        if (exp_counts[e] > 0) {
            const bool is_hit = (desc->d_gate != NULL && desc->d_gate[e] != NULL);
            if (is_hit) {
                if (!desc->d_down || !desc->d_down[e] ||
                    (!desc->fused_gu && (!desc->d_up || !desc->d_up[e]))) {
                    return -1;
                }
                hit_exps[n_hits++] = e;
            } else {
                if (!desc->h_gate || !desc->h_gate[e] ||
                    !desc->h_down || !desc->h_down[e] ||
                    (!desc->fused_gu && (!desc->h_up || !desc->h_up[e]))) {
                    fprintf(stderr, "[TPM] missing host ptrs e=%d\n", e);
                    return -1;
                }
                miss_exps[n_misses++] = e;
            }
        }
    }

    if (n_misses > 0 && exp_bank_bytes > ctx->bank_bytes) {
        fprintf(stderr, "[TPM] exp_bank_bytes=%zu > bank_bytes=%zu\n", exp_bank_bytes, ctx->bank_bytes);
        return -1;
    }

    // 2. Scatter (token, rank) pairs into CSR arrays in deterministic (t, r) order.
    for (int t = 0; t < S; ++t) {
        const int base = t * k_used;
        for (int r = 0; r < k_used; ++r) {
            const int e = h_topk_ids[base + r];
            if (e < 0) continue;  // PF11 hybrid CPU-tail slot
            const int dst = exp_cursor[e]++;
            all_tok_idx[dst] = t;
            all_pw[dst]      = h_topk_w[base + r];
        }
    }

    // 3. Zero d_out asynchronously on compute_stream while CPU finishes host prep.
    if (cudaMemsetAsync(d_out, 0, (size_t)S * (size_t)desc->in_dim * sizeof(float), compute_stream) != cudaSuccess) {
        return -1;
    }

    // 4. Execute all VRAM-resident hit experts immediately on compute_stream.
    if (n_hits > 0) {
        if (ctx->hit_h2d_recorded) {
            if (cudaEventSynchronize(ctx->ev_hit_h2d_done) != cudaSuccess) return -1;
            ctx->hit_h2d_recorded = false;
        }
        const tpm_meta_layout_t hit_layout = tpm_pack_meta(
            ctx->h_meta_hit, desc, hit_exps, n_hits,
            all_offs, all_tok_idx, all_pw,
            false, NULL, 0, 0, 0);

        if (ctx->hit_comp_recorded) {
            if (cudaStreamWaitEvent(compute_stream, ctx->ev_hit_comp_done, 0) != cudaSuccess) return -1;
        }
        if (cudaMemcpyAsync(ctx->d_meta_hit, ctx->h_meta_hit, hit_layout.total_bytes,
                            cudaMemcpyHostToDevice, compute_stream) != cudaSuccess) {
            return -1;
        }
        if (cudaEventRecord(ctx->ev_hit_h2d_done, compute_stream) != cudaSuccess) return -1;
        ctx->hit_h2d_recorded = true;

        tpm_launch_grouped_gemms(
            desc, n_hits, (const uint8_t *)ctx->d_meta_hit, &hit_layout,
            d_x, ctx->d_act, d_out, compute_stream);

        if (cudaEventRecord(ctx->ev_hit_comp_done, compute_stream) != cudaSuccess) return -1;
        ctx->hit_comp_recorded = true;
    }

    // 5. If 100% hits, skip copy_stream entirely.
    if (n_misses == 0) {
        return 0;
    }

    // 6. Stream routed miss experts via 2-bank ping-pong H2D on copy_stream overlapped with compute_stream.
    const int max_per_batch = (int)(ctx->bank_bytes / exp_bank_bytes);
    const int n_batches     = (n_misses + max_per_batch - 1) / max_per_batch;

    tpm_meta_layout_t batch_layouts[2];

    const char *prof_env = getenv("TUFF_PREFILL_PROF");
    const int prof_on = (prof_env && prof_env[0] == '1');
    static double acc_pre = 0, acc_loop = 0, acc_sync = 0;
    static double acc_miss_bytes = 0;
    static int acc_layers = 0, acc_hits = 0, acc_misses = 0, acc_batches = 0;
    double tp_pre0 = 0, tp_loop0 = 0;

    // Pre-fill both ping-pong banks back-to-back so PCIe DMA has zero bubble between batch 0 and batch 1.
    // With FAST_PACK this normally runs while the previous layer's tail GEMMs are still
    // in flight: tpm_stage_miss_batch() only CPU-waits for the DMA that last read each
    // host bank, never for compute, and the d_bank reuse guard is stream-ordered.
    if (prof_on) tp_pre0 = tpm_now();
    int offset = 0;
    for (int pre = 0; pre < 2 && pre < n_batches; ++pre) {
        const int rem     = n_misses - offset;
        const int batch_n = (rem < max_per_batch) ? rem : max_per_batch;
        if (tpm_stage_miss_batch(ctx, pre, desc, miss_exps + offset, batch_n,
                                 g_al, u_al, exp_bank_bytes, &batch_layouts[pre]) != 0) {
            fprintf(stderr, "[TPM] stage_miss_batch(pre) failed pre=%d\n", pre);
            return -1;
        }
        offset += batch_n;
    }
    if (prof_on) {
        acc_pre += tpm_now() - tp_pre0;
        tp_loop0 = tpm_now();
    }

    for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
        const int cur       = b_idx & 1;
        const int cur_start = b_idx * max_per_batch;
        const int cur_rem   = n_misses - cur_start;
        const int cur_n     = (cur_rem < max_per_batch) ? cur_rem : max_per_batch;

        // Wait on device for current bank H2D, launch grouped GEMMs, and mark bank free on compute_stream.
        if (cudaStreamWaitEvent(compute_stream, ctx->ev_h2d_done[cur], 0) != cudaSuccess) return -1;
        tpm_launch_grouped_gemms(
            desc, cur_n, (const uint8_t *)ctx->d_meta[cur], &batch_layouts[cur],
            d_x, ctx->d_act, d_out, compute_stream);
        if (desc->on_miss_staged) {
            const uint8_t *dbank = (const uint8_t *)ctx->d_bank[cur];
            for (int i = 0; i < cur_n; ++i) {
                const uint8_t *ebase = dbank + (size_t)i * exp_bank_bytes;
                desc->on_miss_staged(
                    desc->on_miss_user,
                    miss_exps[cur_start + i],
                    ebase,
                    desc->fused_gu ? NULL : (ebase + g_al),
                    ebase + g_al + u_al,
                    compute_stream);
            }
        }
        if (cudaEventRecord(ctx->ev_comp_done[cur], compute_stream) != cudaSuccess) return -1;
        ctx->bank_comp_recorded[cur] = true;

        // While GPU computes `cur`, pack & queue batch `b_idx + 2` back into bank `cur`.
        if (b_idx + 2 < n_batches) {
            const int nxt_rem = n_misses - offset;
            const int nxt_n   = (nxt_rem < max_per_batch) ? nxt_rem : max_per_batch;
            if (tpm_stage_miss_batch(ctx, cur, desc, miss_exps + offset, nxt_n,
                                     g_al, u_al, exp_bank_bytes, &batch_layouts[cur]) != 0) {
                fprintf(stderr, "[TPM] stage_miss_batch(loop) failed b_idx=%d\n", b_idx);
                return -1;
            }
            offset += nxt_n;
        }
    }

    if (prof_on) {
        acc_loop += tpm_now() - tp_loop0;
        acc_layers++;
        acc_hits += n_hits;
        acc_misses += n_misses;
        acc_batches += n_batches;
        acc_miss_bytes += (double)n_misses * (double)(desc->gate_bytes + desc->up_bytes + desc->down_bytes);

        const int report_now = ((acc_layers % 40) == 0);

        // PF12: the legacy per-layer drain serialised GPU and CPU at every layer
        // boundary, so the next layer's two-bank prefetch could not overlap the tail
        // of this layer's GEMMs (the measured sync=0.335s).  Buffer lifetime is
        // already guaranteed by events:
        //   h_bank[b]/h_meta[b] -> ev_h2d_done[b] before the CPU rewrites them;
        //   d_bank[b]/d_meta[b] -> ev_comp_done[b] on copy_stream before the next H2D;
        //   d_act/d_out         -> same compute_stream, ordered by stream semantics.
        // FAST_PACK therefore drains only once per profile window (so the printed
        // wall-clock totals stay honest); TUFF_TPM_FAST_PACK=0 restores the old
        // every-layer sync.
        if (!ctx->fast_pack || report_now) {
            double ts0 = tpm_now();
            if (cudaStreamSynchronize(compute_stream) != cudaSuccess) return -1;
            acc_sync += tpm_now() - ts0;
        }

        if (report_now) {
            const int n_thr = ctx->cpool ? tuff_cpool_threads(ctx->cpool) : 1;
            fprintf(stderr, "[TPM-PROF] S=%d cpool=%d hits=%d misses=%d (%.2f GiB, %d batches, max_batch=%d) pre=%.3fs loop=%.3fs sync=%.3fs | ev_wait=%.3fs pack_w=%.3fs pack_m=%.3fs h2d_q=%.3fs (eff=%.2f GB/s)\n",
                    S, n_thr, acc_hits, acc_misses, acc_miss_bytes / (1024.0 * 1024.0 * 1024.0),
                    acc_batches, max_per_batch, acc_pre, acc_loop, acc_sync,
                    g_tpm_prof_ev_wait, g_tpm_prof_pack_w, g_tpm_prof_pack_m, g_tpm_prof_h2d_q,
                    (acc_pre + acc_loop + acc_sync) > 0 ? (acc_miss_bytes / 1e9) / (acc_pre + acc_loop + acc_sync) : 0.0);
            acc_pre = acc_loop = acc_sync = acc_miss_bytes = 0;
            g_tpm_prof_ev_wait = g_tpm_prof_pack_w = g_tpm_prof_pack_m = g_tpm_prof_h2d_q = 0;
            acc_layers = acc_hits = acc_misses = acc_batches = 0;
        }
    }

    return 0;
}
