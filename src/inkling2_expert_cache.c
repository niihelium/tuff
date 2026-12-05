#define _GNU_SOURCE
#include "inkling2_expert_cache.h"
#include "moe_policy.h"
#include "cuda_check.h"
#include "tuff_vmm.h"

#include <cuda_runtime.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define INKLING2_GGML_TYPE_NVFP4 40
#define STAGE_RING_DEFAULT       32
#define BGFILL_QUEUE             128
#define LES_MARGIN_DEFAULT       0.01f
#define Q8_LES_MARGIN_DEFAULT    0.02f
#define LOOP_VISIT_POWER         0.75f
#define CORE_BOOST_DEFAULT       1.5f
#define ADMIT_BUDGET_DEFAULT     2
#define Q8_ADMIT_BUDGET_DEFAULT  1
#define CACHE_BRAKE_WIN          64
#define CACHE_BRAKE_DEFAULT      0
#define CACHE_BRAKE_WARMUP_STEPS 8

typedef struct {
    char       *ptr;
    cudaEvent_t done;
    int         used;
} stage_buf_t;

typedef struct {
    int         pool_id;
    int         slot;
    int         phys_layer;
    int         expert;
    int         has_consumer_ev;
    cudaEvent_t consumer_ev;
} bgfill_req_t;

typedef struct {
    int           pool_id;     // 0 = NVFP4, 1 = Q8_0
    int           n_slots;
    int           n_slots_max;
    int           n_used;
    int           free_cursor;
    size_t        gu_bytes;
    size_t        down_bytes;
    size_t        gu_stride;
    size_t        down_stride;
    char         *d_gu;
    char         *d_down;
    int           is_vmm;
    tuff_vrange_t v_gu;
    tuff_vrange_t v_down;

    int        *slot_key;      // [n_slots] -> layer * n_experts + expert, or -1
    uint64_t   *slot_prot;     // [n_slots] -> tick protecting slot from eviction
    cudaEvent_t *slot_ready_ev;// [n_slots] -> recorded on copy_stream after H2D
    uint8_t    *slot_pending;  // [n_slots] -> 1 if slot_ready_ev may still be pending
    uint64_t   *slot_fill_seq; // [n_slots] -> 1-based bgfill sequence number of last fill

    uint64_t    hits;
    uint64_t    misses;
    uint64_t    admitted;
    uint64_t    les_rejected;
    uint64_t    adm_skipped;
    _Atomic uint64_t up_bytes;
} cache_pool_t;

struct inkling2_expert_cache {
    const inkling2_model_t *model;
    int n_layers;
    int n_experts;

    moe_policy_t *pol;
    cache_pool_t  pools[2];

    int     layer_pool[INKLING2_MAX_LAYERS];
    size_t  layer_gu_bytes[INKLING2_MAX_LAYERS];
    size_t  layer_down_bytes[INKLING2_MAX_LAYERS];
    int     prefill_layer_slots[INKLING2_MAX_LAYERS];

    int      *slot_of;       // [n_layers * n_experts] -> pool-local slot, or -1
    int       slot_of_pinned;
    uint64_t *last_tick;     // [n_layers * n_experts] -> last tick expert was routed (LFRU recency)
    uint64_t  tick;

    // Protected slots for the active layer (also stamped via slot_prot[s] == tick).
    int      prot_layer;
    int      prot_slots[64];
    int      n_prot;

    // LES admission gating, loop-core priority boost, per-layer admit budget, and hit-rate brake.
    float    les_margin;
    float    q8_les_margin;
    float    core_boost;
    int      admit_budget;
    int      q8_admit_budget;
    int      cache_brake;

    // Rolling 64-step hit-rate window for hit-rate brake.
    uint64_t win_hits[CACHE_BRAKE_WIN];
    uint64_t win_lookups[CACHE_BRAKE_WIN];
    int      win_head;
    int      win_count;
    uint64_t win_sum_hits;
    uint64_t win_sum_lookups;
    uint64_t win_prev_hits;
    uint64_t win_prev_misses;
    uint64_t brake_trips;

    // Dedicated copy_stream & bgfill worker pthread + non-blocking ring queue.
    int          cuda_device;
    cudaStream_t copy_stream;
    cudaStream_t last_consumer;
    int          has_consumer;
    cudaEvent_t  snap_ev;
    int          snap_ev_init;

    bgfill_req_t     bg_q[BGFILL_QUEUE];
    _Atomic uint64_t bg_prod_seq;
    _Atomic uint64_t bg_done_seq;
    pthread_t        bg_thread;
    pthread_mutex_t  bg_mtx;
    pthread_cond_t   bg_cv;
    int              bg_sync_init;
    int              bg_running;
    int              bg_stop;

    // Host source:
    //   0 = pageable (direct from mmap)
    //   1 = pinned store (anonymous mmap + parallel copy + cudaHostRegister, INKLING2_PIN_EXPERTS=1)
    //   2 = pinned staging ring (cudaMallocHost ring + async H2D overlap)
    int          host_mode;
    stage_buf_t *stage;
    int          n_stage;
    size_t       stage_bytes;
    int          stage_head;

    char        *pin_base;
    size_t       pin_bytes;
    size_t       pin_gu_off[INKLING2_MAX_LAYERS];
    size_t       pin_down_off[INKLING2_MAX_LAYERS];
};

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int parse_env_u64(const char *name, uint64_t *out) {
    const char *e = getenv(name);
    if (!e || !*e) return 0;
    char *end = NULL;
    unsigned long long v = strtoull(e, &end, 10);
    if (end == e) return 0;
    *out = (uint64_t)v;
    return 1;
}

static float parse_env_float(const char *name, float def_val) {
    const char *e = getenv(name);
    if (!e || !*e) return def_val;
    char *end = NULL;
    float v = strtof(e, &end);
    if (end == e) return def_val;
    return v;
}

static int parse_env_int(const char *name, int def_val) {
    const char *e = getenv(name);
    if (!e || !*e) return def_val;
    char *end = NULL;
    long v = strtol(e, &end, 10);
    if (end == e) return def_val;
    return (int)v;
}

static size_t mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
    }
    fclose(f);
    return kb * 1024;
}

// ---- Optional pinned host store (INKLING2_PIN_EXPERTS=1) --------------------------------------------------------

typedef struct {
    char       *dst;
    const char *src;
    size_t      len;
} copy_seg_t;

typedef struct {
    copy_seg_t   *seg;
    size_t        nseg;
    size_t        chunk;
    atomic_size_t next;
    size_t        ntask;
} copy_job_t;

static void* copy_worker(void *arg) {
    copy_job_t *j = (copy_job_t*)arg;
    for (;;) {
        size_t t = atomic_fetch_add(&j->next, 1);
        if (t >= j->ntask) break;
        size_t rem = t;
        for (size_t s = 0; s < j->nseg; ++s) {
            size_t nc = (j->seg[s].len + j->chunk - 1) / j->chunk;
            if (rem < nc) {
                size_t o = rem * j->chunk;
                size_t n = j->seg[s].len - o;
                if (n > j->chunk) n = j->chunk;
                memcpy(j->seg[s].dst + o, j->seg[s].src + o, n);
                break;
            }
            rem -= nc;
        }
    }
    return NULL;
}

static int build_pinned_store(inkling2_expert_cache_t *c) {
    const inkling2_model_t *m = c->model;
    size_t total = 0;
    for (int l = 0; l < c->n_layers; ++l) {
        const inkling2_layer_t *L = &m->layers[l];
        if (!L->ffn_gate_up_exps.data || !L->ffn_down_exps.data) return 0;
        size_t gu_sz = c->layer_gu_bytes[l] * (size_t)c->n_experts;
        size_t dn_sz = c->layer_down_bytes[l] * (size_t)c->n_experts;
        total += (gu_sz + 4095) & ~(size_t)4095;
        total += (dn_sz + 4095) & ~(size_t)4095;
    }
    if (total == 0) return 0;

    size_t avail = mem_available_bytes();
    const size_t margin = (size_t)4 << 30;
    if (avail > 0 && avail < total + margin) {
        fprintf(stderr, "[INKLING2 CACHE] pinned store skipped: MemAvailable %.1f GiB < experts %.1f GiB + 4 GiB margin\n",
                (double)avail / 1073741824.0, (double)total / 1073741824.0);
        return 0;
    }

    double t0 = now_sec();
    char *base = (char*)mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "[INKLING2 CACHE] pinned store mmap(%.1f GiB) failed; falling back to staging ring\n",
                (double)total / 1073741824.0);
        return 0;
    }

#ifdef MADV_HUGEPAGE
    if (parse_env_int("INKLING2_NO_THP", 0) != 1) {
        const uintptr_t thp_align = (uintptr_t)2u << 20;
        uintptr_t start   = (uintptr_t)base;
        uintptr_t end     = start + (uintptr_t)total;
        uintptr_t a_start = (start + thp_align - 1u) & ~(thp_align - 1u);
        uintptr_t a_end   = end & ~(thp_align - 1u);
        if (a_end > a_start) {
            (void)madvise((void*)a_start, (size_t)(a_end - a_start), MADV_HUGEPAGE);
        }
    }
#endif

    copy_seg_t *seg = (copy_seg_t*)malloc(sizeof(copy_seg_t) * (size_t)c->n_layers * 2);
    if (!seg) { munmap(base, total); return 0; }

    size_t nseg = 0;
    size_t pos = 0;
    for (int l = 0; l < c->n_layers; ++l) {
        const inkling2_layer_t *L = &m->layers[l];
        size_t gu_sz = c->layer_gu_bytes[l] * (size_t)c->n_experts;
        size_t dn_sz = c->layer_down_bytes[l] * (size_t)c->n_experts;

        c->pin_gu_off[l] = pos;
        seg[nseg].dst = base + pos;
        seg[nseg].src = (const char*)L->ffn_gate_up_exps.data;
        seg[nseg].len = gu_sz;
        nseg++;
        pos += (gu_sz + 4095) & ~(size_t)4095;

        c->pin_down_off[l] = pos;
        seg[nseg].dst = base + pos;
        seg[nseg].src = (const char*)L->ffn_down_exps.data;
        seg[nseg].len = dn_sz;
        nseg++;
        pos += (dn_sz + 4095) & ~(size_t)4095;
    }

    copy_job_t job;
    job.seg = seg;
    job.nseg = nseg;
    job.chunk = (size_t)4 << 20;
    atomic_init(&job.next, 0);
    job.ntask = 0;
    for (size_t s = 0; s < nseg; ++s) {
        job.ntask += (seg[s].len + job.chunk - 1) / job.chunk;
    }

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nth = ncpu < 1 ? 1 : (ncpu > 16 ? 16 : (int)ncpu);
    pthread_t th[16];
    int started = 0;
    for (int i = 1; i < nth; ++i) {
        if (pthread_create(&th[started], NULL, copy_worker, &job) == 0) started++;
    }
    copy_worker(&job);
    for (int i = 0; i < started; ++i) pthread_join(th[i], NULL);
    free(seg);

    cudaError_t re = cudaHostRegister(base, total, cudaHostRegisterDefault);
    if (re != cudaSuccess) {
        fprintf(stderr, "[INKLING2 CACHE] pinned store cudaHostRegister(%.1f GiB) failed (%s); using staging ring\n",
                (double)total / 1073741824.0, cudaGetErrorString(re));
        (void)cudaGetLastError();
        munmap(base, total);
        return 0;
    }

    c->pin_base = base;
    c->pin_bytes = total;
    fprintf(stderr, "[INKLING2 CACHE] pinned store: %.2f GiB in %.2f s (%d threads)\n",
            (double)total / 1073741824.0, now_sec() - t0, started + 1);
    return 1;
}

static int init_staging_ring(inkling2_expert_cache_t *c, size_t max_pair_bytes) {
    if (max_pair_bytes == 0) return 0;
    size_t buf_bytes = (max_pair_bytes + 4095) & ~(size_t)4095;

    int try_counts[3] = { STAGE_RING_DEFAULT, 16, 8 };
    for (int t = 0; t < 3; ++t) {
        int n = try_counts[t];
        stage_buf_t *arr = (stage_buf_t*)calloc((size_t)n, sizeof(stage_buf_t));
        if (!arr) continue;

        int ok = 1;
        for (int i = 0; i < n; ++i) {
            cudaError_t err = cudaMallocHost((void**)&arr[i].ptr, buf_bytes);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                arr[i].ptr = NULL;
                ok = 0;
                break;
            }
            CUDA_CHECK(cudaEventCreateWithFlags(&arr[i].done, cudaEventDisableTiming));
        }
        if (ok) {
            c->stage = arr;
            c->n_stage = n;
            c->stage_bytes = buf_bytes;
            c->stage_head = 0;
            return 1;
        }
        for (int i = 0; i < n; ++i) {
            if (arr[i].ptr) {
                cudaEventDestroy(arr[i].done);
                cudaFreeHost(arr[i].ptr);
            }
        }
        free(arr);
    }
    return 0;
}

// ---- Pool allocation & victim selection -------------------------------------------------------------------------

static void init_pool(cache_pool_t *p, int pool_id) {
    p->pool_id = pool_id;
    if (p->n_slots <= 0) {
        p->n_slots = 0;
        p->n_slots_max = 0;
        return;
    }

    p->n_slots_max = p->n_slots;
    p->gu_stride   = ALIGN256(p->gu_bytes);
    p->down_stride = ALIGN256(p->down_bytes);

    size_t gu_tot = (size_t)p->n_slots_max * p->gu_stride;
    size_t dn_tot = (size_t)p->n_slots_max * p->down_stride;
    p->is_vmm = 0;
    if (tuff_vmm_available()) {
        if (tuff_vrange_reserve(&p->v_gu, gu_tot) == 0 &&
            tuff_vrange_reserve(&p->v_down, dn_tot) == 0 &&
            tuff_vrange_map_range(&p->v_gu, 0, gu_tot) == 0 &&
            tuff_vrange_map_range(&p->v_down, 0, dn_tot) == 0) {
            p->d_gu   = (char *)tuff_vrange_ptr(&p->v_gu, 0);
            p->d_down = (char *)tuff_vrange_ptr(&p->v_down, 0);
            p->is_vmm = 1;
        } else {
            tuff_vrange_free(&p->v_gu);
            tuff_vrange_free(&p->v_down);
        }
    }
    if (!p->is_vmm) {
        CUDA_CHECK(cudaMalloc((void**)&p->d_gu,   gu_tot));
        CUDA_CHECK(cudaMalloc((void**)&p->d_down, dn_tot));
    }

    p->slot_key      = (int*)malloc((size_t)p->n_slots_max * sizeof(int));
    p->slot_prot     = (uint64_t*)calloc((size_t)p->n_slots_max, sizeof(uint64_t));
    p->slot_ready_ev = (cudaEvent_t*)malloc((size_t)p->n_slots_max * sizeof(cudaEvent_t));
    p->slot_pending  = (uint8_t*)calloc((size_t)p->n_slots_max, sizeof(uint8_t));
    p->slot_fill_seq = (uint64_t*)calloc((size_t)p->n_slots_max, sizeof(uint64_t));
    if (!p->slot_key || !p->slot_prot || !p->slot_ready_ev || !p->slot_pending || !p->slot_fill_seq) {
        fprintf(stderr, "[INKLING2 CACHE] FATAL: OOM allocating metadata for pool %d\n", pool_id);
        exit(EXIT_FAILURE);
    }

    for (int s = 0; s < p->n_slots_max; ++s) {
        p->slot_key[s] = -1;
        CUDA_CHECK(cudaEventCreateWithFlags(&p->slot_ready_ev[s], cudaEventDisableTiming));
    }
    atomic_init(&p->up_bytes, 0);
}

static void free_pool(cache_pool_t *p) {
    if (p->slot_ready_ev) {
        int cnt = p->n_slots_max > 0 ? p->n_slots_max : p->n_slots;
        for (int s = 0; s < cnt; ++s) {
            cudaEventDestroy(p->slot_ready_ev[s]);
        }
    }
    if (p->is_vmm) {
        tuff_vrange_free(&p->v_gu);
        tuff_vrange_free(&p->v_down);
    } else {
        if (p->d_gu)   cudaFree(p->d_gu);
        if (p->d_down) cudaFree(p->d_down);
    }
    free(p->slot_key);
    free(p->slot_prot);
    free(p->slot_ready_ev);
    free(p->slot_pending);
    free(p->slot_fill_seq);
    memset(p, 0, sizeof(*p));
}

static inline float layer_weight(const inkling2_expert_cache_t *c, int phys_layer) {
    const inkling2_model_t *m = c->model;
    if (m->loop_end > m->loop_start &&
        (m->loop_count == 0 || m->loop_count > 1) &&
        (uint32_t)phys_layer >= m->loop_start &&
        (uint32_t)phys_layer < m->loop_end) {
        return c->core_boost;
    }
    return 1.0f;
}

static inline float weighted_expert_score(const inkling2_expert_cache_t *c, int phys_layer, int expert) {
    float base = moe_policy_score(c->pol, phys_layer, expert) * layer_weight(c, phys_layer);
    if (c->last_tick && phys_layer >= 0 && phys_layer < c->n_layers &&
        expert >= 0 && expert < c->n_experts) {
        uint64_t lt = c->last_tick[(size_t)phys_layer * (size_t)c->n_experts + (size_t)expert];
        if (lt > 0 && c->tick >= lt) {
            uint64_t age = c->tick - lt;
            // Small recency tie-breaker (< 2.56e-4) so LFRU breaks equal-frequency ties by LRU
            // without overriding frequency differences or LES hysteresis margins.
            if (age < 256u) {
                base += (float)(256u - age) * 1e-6f;
            }
        }
    }
    return base;
}

static int slot_in_bg_queue(const inkling2_expert_cache_t *c, const cache_pool_t *p, int s) {
    if (!p->slot_pending[s]) return 0;
    return atomic_load_explicit(&c->bg_done_seq, memory_order_acquire) < p->slot_fill_seq[s];
}

static int slot_is_protected_or_pending(const inkling2_expert_cache_t *c, cache_pool_t *p, int s) {
    if (p->slot_prot[s] == c->tick) return 1;
    if (!p->slot_pending[s]) return 0;
    if (atomic_load_explicit(&c->bg_done_seq, memory_order_acquire) < p->slot_fill_seq[s]) return 1;
    cudaError_t q = cudaEventQuery(p->slot_ready_ev[s]);
    if (q == cudaSuccess) {
        p->slot_pending[s] = 0;
        return 0;
    }
    if (q != cudaErrorNotReady) {
        CUDA_CHECK(q);
    }
    return 1;
}

static inline int is_brake_active(const inkling2_expert_cache_t *c, const cache_pool_t *pool) {
    if (c->cache_brake <= 0) return 0;
    if (pool->n_used < pool->n_slots) return 0;
    if (c->win_count < CACHE_BRAKE_WARMUP_STEPS || c->win_sum_lookups == 0) return 0;
    return (c->win_sum_hits * 100ULL) >= ((uint64_t)c->cache_brake * c->win_sum_lookups);
}

static int enqueue_bgfill(
    inkling2_expert_cache_t *c,
    cache_pool_t            *pool,
    int                      slot,
    int                      phys_layer,
    int                      expert,
    int                     *consumer_synced)
{
    uint64_t prod = atomic_load_explicit(&c->bg_prod_seq, memory_order_relaxed);
    uint64_t done = atomic_load_explicit(&c->bg_done_seq, memory_order_acquire);
    if (prod - done >= BGFILL_QUEUE) return 0;

    int key = phys_layer * c->n_experts + expert;
    if (pool->slot_key[slot] >= 0) {
        c->slot_of[pool->slot_key[slot]] = -1;
    } else {
        pool->n_used++;
    }

    pool->slot_key[slot]      = key;
    c->slot_of[key]           = slot;
    pool->slot_prot[slot]     = c->tick;
    pool->slot_pending[slot]  = 1;
    pool->slot_fill_seq[slot] = prod + 1;

    bgfill_req_t *req = &c->bg_q[prod % BGFILL_QUEUE];
    int has_ev = 0;
    if (consumer_synced && !*consumer_synced && c->has_consumer) {
        CUDA_CHECK(cudaEventRecord(req->consumer_ev, c->last_consumer));
        has_ev = 1;
        *consumer_synced = 1;
    }
    req->pool_id         = pool->pool_id;
    req->slot            = slot;
    req->phys_layer      = phys_layer;
    req->expert          = expert;
    req->has_consumer_ev = has_ev;

    pthread_mutex_lock(&c->bg_mtx);
    atomic_store_explicit(&c->bg_prod_seq, prod + 1, memory_order_release);
    pthread_cond_signal(&c->bg_cv);
    pthread_mutex_unlock(&c->bg_mtx);

    pool->admitted++;
    return 1;
}

static int pick_free_slot(const inkling2_expert_cache_t *c, cache_pool_t *p) {
    if (p->n_slots <= 0 || p->n_used >= p->n_slots) return -1;
    for (int i = 0; i < p->n_slots; ++i) {
        int s = (p->free_cursor + i) % p->n_slots;
        if (p->slot_key[s] < 0 && p->slot_prot[s] != c->tick && !slot_in_bg_queue(c, p, s)) {
            p->free_cursor = (s + 1) % p->n_slots;
            return s;
        }
    }
    return -1;
}

static int select_victim_weighted(const inkling2_expert_cache_t *c, const cache_pool_t *p, float *out_score) {
    int best_slot = -1;
    float lowest_score = 1e30f;

    for (int s = 0; s < p->n_slots; ++s) {
        if (p->slot_prot[s] == c->tick || slot_in_bg_queue(c, p, s)) continue;
        int key = p->slot_key[s];
        if (key < 0) continue;

        int vic_layer = key / c->n_experts;
        int vic_exp   = key % c->n_experts;
        float score   = weighted_expert_score(c, vic_layer, vic_exp);
        if (score < lowest_score) {
            lowest_score = score;
            best_slot = s;
            if (lowest_score <= 0.0f) break;
        }
    }
    if (out_score) *out_score = (best_slot >= 0) ? lowest_score : 0.0f;
    return best_slot;
}

static void bgfill_do(inkling2_expert_cache_t *c, const bgfill_req_t *req) {
    cache_pool_t *pool = &c->pools[req->pool_id];
    const void *src_gu = NULL, *src_dn = NULL;
    inkling2_expert_cache_host_ptrs(c, req->phys_layer, req->expert, &src_gu, &src_dn);
    if (!src_gu || !src_dn) return;

    size_t gu_bytes = c->layer_gu_bytes[req->phys_layer];
    size_t dn_bytes = c->layer_down_bytes[req->phys_layer];
    char *dst_gu = pool->d_gu   + (size_t)req->slot * pool->gu_stride;
    char *dst_dn = pool->d_down + (size_t)req->slot * pool->down_stride;

    if (c->host_mode == 2) {
        stage_buf_t *st = &c->stage[c->stage_head];
        c->stage_head = (c->stage_head + 1) % c->n_stage;
        if (st->used) {
            CUDA_CHECK(cudaEventSynchronize(st->done));
        }
        memcpy(st->ptr, src_gu, gu_bytes);
        memcpy(st->ptr + gu_bytes, src_dn, dn_bytes);
        if (req->has_consumer_ev) {
            CUDA_CHECK(cudaStreamWaitEvent(c->copy_stream, req->consumer_ev, 0));
        }
        CUDA_CHECK(cudaMemcpyAsync(dst_gu, st->ptr, gu_bytes, cudaMemcpyHostToDevice, c->copy_stream));
        CUDA_CHECK(cudaMemcpyAsync(dst_dn, st->ptr + gu_bytes, dn_bytes, cudaMemcpyHostToDevice, c->copy_stream));
        CUDA_CHECK(cudaEventRecord(st->done, c->copy_stream));
        st->used = 1;
    } else {
        if (req->has_consumer_ev) {
            CUDA_CHECK(cudaStreamWaitEvent(c->copy_stream, req->consumer_ev, 0));
        }
        CUDA_CHECK(cudaMemcpyAsync(dst_gu, src_gu, gu_bytes, cudaMemcpyHostToDevice, c->copy_stream));
        CUDA_CHECK(cudaMemcpyAsync(dst_dn, src_dn, dn_bytes, cudaMemcpyHostToDevice, c->copy_stream));
    }

    CUDA_CHECK(cudaEventRecord(pool->slot_ready_ev[req->slot], c->copy_stream));
    atomic_fetch_add_explicit(&pool->up_bytes, (uint64_t)(gu_bytes + dn_bytes), memory_order_relaxed);
}

static void* bgfill_thread_fn(void *arg) {
    inkling2_expert_cache_t *c = (inkling2_expert_cache_t*)arg;
    CUDA_CHECK(cudaSetDevice(c->cuda_device));

    uint64_t seq = 0;
    for (;;) {
        pthread_mutex_lock(&c->bg_mtx);
        while (!c->bg_stop && seq >= atomic_load_explicit(&c->bg_prod_seq, memory_order_acquire)) {
            pthread_cond_wait(&c->bg_cv, &c->bg_mtx);
        }
        uint64_t prod = atomic_load_explicit(&c->bg_prod_seq, memory_order_acquire);
        int stop = (c->bg_stop && seq >= prod);
        pthread_mutex_unlock(&c->bg_mtx);
        if (stop) break;

        bgfill_do(c, &c->bg_q[seq % BGFILL_QUEUE]);
        seq++;
        atomic_store_explicit(&c->bg_done_seq, seq, memory_order_release);
    }
    return NULL;
}

// ---- Public API -------------------------------------------------------------------------------------------------

inkling2_expert_cache_t* inkling2_expert_cache_create(const inkling2_model_t *model) {
    if (!model || model->block_count == 0 || model->block_count > INKLING2_MAX_LAYERS || model->expert_count == 0) {
        fprintf(stderr, "[INKLING2 CACHE] ERROR: invalid model dimensions\n");
        return NULL;
    }

    inkling2_expert_cache_t *c = (inkling2_expert_cache_t*)calloc(1, sizeof(*c));
    if (!c) return NULL;

    c->model     = model;
    c->n_layers  = (int)model->block_count;
    c->n_experts = (int)model->expert_count;
    c->prot_layer = -1;

    c->les_margin      = parse_env_float("INKLING2_LES_MARGIN", LES_MARGIN_DEFAULT);
    c->q8_les_margin   = parse_env_float("INKLING2_Q8_LES_MARGIN", Q8_LES_MARGIN_DEFAULT);

    // Loop-discounted heat: a layer visited v times per token gets v^-0.75 per-visit
    // weight; since moe_policy_score normalizes out v per visit, total layer weight is
    // v * v^-0.75 (~1.32x for v=3 instead of starving prelude/coda at 3.0x).
    uint32_t v_loop = (model->loop_end > model->loop_start && model->loop_count > 1)
                      ? model->loop_count : 1u;
    float default_core_boost = (v_loop > 1u)
                               ? ((float)v_loop * powf((float)v_loop, -LOOP_VISIT_POWER))
                               : CORE_BOOST_DEFAULT;
    c->core_boost      = parse_env_float("INKLING2_CORE_BOOST", default_core_boost);
    if (c->core_boost < 0.0f) c->core_boost = 1.0f;
    c->admit_budget    = parse_env_int("INKLING2_ADMIT_BUDGET", ADMIT_BUDGET_DEFAULT);
    if (c->admit_budget < 0) c->admit_budget = 0;
    c->q8_admit_budget = parse_env_int("INKLING2_Q8_ADMIT_BUDGET", Q8_ADMIT_BUDGET_DEFAULT);
    if (c->q8_admit_budget < 0) c->q8_admit_budget = 0;
    c->cache_brake     = parse_env_int("INKLING2_CACHE_BRAKE", CACHE_BRAKE_DEFAULT);
    if (c->cache_brake < 0)   c->cache_brake = 0;
    if (c->cache_brake > 100) c->cache_brake = 100;

    CUDA_CHECK(cudaGetDevice(&c->cuda_device));

    const size_t dim = (size_t)model->embedding_length;
    const size_t ffn = (size_t)model->expert_ffn_length;

    int n_pool_layers[2] = { 0, 0 };
    for (int l = 0; l < c->n_layers; ++l) {
        const inkling2_layer_t *L = &model->layers[l];
        uint32_t t = L->ffn_gate_up_exps.info.type;
        int p;
        if (t == INKLING2_GGML_TYPE_NVFP4) p = 0;
        else if (t == GGML_TYPE_Q8_0)      p = 1;
        else                               p = (l < 20) ? 0 : 1;

        c->layer_pool[l] = p;
        n_pool_layers[p]++;

        size_t gu_sz = L->ffn_gate_up_exps.info.size_bytes / (size_t)c->n_experts;
        size_t dn_sz = L->ffn_down_exps.info.size_bytes / (size_t)c->n_experts;
        if (gu_sz == 0) {
            gu_sz = (p == 0) ? (dim / 64) * 36 * (2 * ffn) : (dim / 32) * 34 * (2 * ffn);
        }
        if (dn_sz == 0) {
            dn_sz = (p == 0) ? (ffn / 64) * 36 * dim : (ffn / 32) * 34 * dim;
        }
        c->layer_gu_bytes[l]   = gu_sz;
        c->layer_down_bytes[l] = dn_sz;
        if (gu_sz > c->pools[p].gu_bytes)   c->pools[p].gu_bytes   = gu_sz;
        if (dn_sz > c->pools[p].down_bytes) c->pools[p].down_bytes = dn_sz;
    }

    size_t slot_bytes[2] = {
        ALIGN256(c->pools[0].gu_bytes) + ALIGN256(c->pools[0].down_bytes),
        ALIGN256(c->pools[1].gu_bytes) + ALIGN256(c->pools[1].down_bytes),
    };
    size_t max_slots[2] = {
        (size_t)n_pool_layers[0] * (size_t)c->n_experts,
        (size_t)n_pool_layers[1] * (size_t)c->n_experts,
    };

    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    uint64_t headroom_mb = 336;
    (void)parse_env_u64("INKLING2_VRAM_HEADROOM_MB", &headroom_mb);
    size_t headroom_bytes = (size_t)headroom_mb << 20;
    size_t budget = (free_bytes > headroom_bytes) ? (free_bytes - headroom_bytes) : 0;

    uint64_t ov_nvfp4 = 0, ov_q8 = 0;
    int has_ov0 = parse_env_u64("INKLING2_NVFP4_SLOTS", &ov_nvfp4);
    int has_ov1 = parse_env_u64("INKLING2_Q8_SLOTS", &ov_q8);

    size_t ns0 = 0, ns1 = 0;
    if (has_ov0 && has_ov1) {
        ns0 = (size_t)ov_nvfp4;
        ns1 = (size_t)ov_q8;
    } else if (has_ov0) {
        ns0 = (size_t)ov_nvfp4;
        if (ns0 > max_slots[0]) ns0 = max_slots[0];
        size_t used0 = ns0 * slot_bytes[0];
        size_t rem = (budget > used0) ? (budget - used0) : 0;
        ns1 = (slot_bytes[1] > 0 && max_slots[1] > 0) ? (rem / slot_bytes[1]) : 0;
    } else if (has_ov1) {
        ns1 = (size_t)ov_q8;
        if (ns1 > max_slots[1]) ns1 = max_slots[1];
        size_t used1 = ns1 * slot_bytes[1];
        size_t rem = (budget > used1) ? (budget - used1) : 0;
        ns0 = (slot_bytes[0] > 0 && max_slots[0] > 0) ? (rem / slot_bytes[0]) : 0;
    } else {
        // With Q8 LES gating (margin 0.02, budget 1), dedicating ~13% (~96 slots) to Pool 1
        // caches ~62% of L20-23 Q8_0 misses with minimal PCIe traffic, boosting speed +17%.
        double w0 = (max_slots[0] > 0 && max_slots[1] > 0) ? 0.87 : (max_slots[0] > 0 ? 1.0 : 0.0);
        size_t b0 = (size_t)((double)budget * w0);
        size_t b1 = budget - b0;

        ns0 = (slot_bytes[0] > 0 && max_slots[0] > 0) ? (b0 / slot_bytes[0]) : 0;
        if (ns0 > max_slots[0]) {
            ns0 = max_slots[0];
            b1 = budget - ns0 * slot_bytes[0];
        }
        ns1 = (slot_bytes[1] > 0 && max_slots[1] > 0) ? (b1 / slot_bytes[1]) : 0;
        if (ns1 > max_slots[1]) {
            ns1 = max_slots[1];
            size_t b0_extra = budget - ns1 * slot_bytes[1];
            if (slot_bytes[0] > 0 && max_slots[0] > 0) {
                ns0 = b0_extra / slot_bytes[0];
            }
        }
    }
    if (ns0 > max_slots[0]) ns0 = max_slots[0];
    if (ns1 > max_slots[1]) ns1 = max_slots[1];

    c->pools[0].n_slots = (int)ns0;
    c->pools[1].n_slots = (int)ns1;

    c->pol = moe_policy_create(c->n_layers, c->n_experts);
    if (!c->pol) {
        inkling2_expert_cache_free(c);
        return NULL;
    }

    size_t map_len = (size_t)c->n_layers * (size_t)c->n_experts;
    if (cudaMallocHost((void **)&c->slot_of, map_len * sizeof(int)) == cudaSuccess) {
        c->slot_of_pinned = 1;
    } else {
        (void)cudaGetLastError();
        c->slot_of = (int*)malloc(map_len * sizeof(int));
        c->slot_of_pinned = 0;
    }
    c->last_tick = (uint64_t*)calloc(map_len, sizeof(uint64_t));
    if (!c->slot_of || !c->last_tick) {
        inkling2_expert_cache_free(c);
        return NULL;
    }
    for (size_t i = 0; i < map_len; ++i) c->slot_of[i] = -1;

    init_pool(&c->pools[0], 0);
    init_pool(&c->pools[1], 1);

    CUDA_CHECK(cudaStreamCreateWithFlags(&c->copy_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&c->snap_ev, cudaEventDisableTiming));
    c->snap_ev_init = 1;
    for (int i = 0; i < BGFILL_QUEUE; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&c->bg_q[i].consumer_ev, cudaEventDisableTiming));
    }
    atomic_init(&c->bg_prod_seq, 0);
    atomic_init(&c->bg_done_seq, 0);
    if (pthread_mutex_init(&c->bg_mtx, NULL) != 0 || pthread_cond_init(&c->bg_cv, NULL) != 0) {
        fprintf(stderr, "[INKLING2 CACHE] ERROR: failed to init bgfill sync primitives\n");
        inkling2_expert_cache_free(c);
        return NULL;
    }
    c->bg_sync_init = 1;

    size_t max_pair = 0;
    for (int p = 0; p < 2; ++p) {
        if (c->pools[p].n_slots > 0) {
            size_t pair = c->pools[p].gu_bytes + c->pools[p].down_bytes;
            if (pair > max_pair) max_pair = pair;
        }
    }

    const char *pin_env = getenv("INKLING2_PIN_EXPERTS");
    if (pin_env && pin_env[0] == '1' && build_pinned_store(c)) {
        c->host_mode = 1;
    } else if (init_staging_ring(c, max_pair)) {
        c->host_mode = 2;
    } else {
        c->host_mode = 0;
    }

    if (pthread_create(&c->bg_thread, NULL, bgfill_thread_fn, c) != 0) {
        fprintf(stderr, "[INKLING2 CACHE] ERROR: failed to create bgfill worker thread\n");
        inkling2_expert_cache_free(c);
        return NULL;
    }
    c->bg_running = 1;

    static const char *mode_name[3] = {
        "pageable (direct from mmap)",
        "pinned store (cudaHostRegister)",
        "pinned staging ring (cudaMallocHost)"
    };
    double p0_mb = (double)(ns0 * slot_bytes[0]) / 1048576.0;
    double p1_mb = (double)(ns1 * slot_bytes[1]) / 1048576.0;
    fprintf(stderr,
            "[INKLING2 CACHE] free VRAM %.0f MiB (headroom %llu MiB): "
            "Pool0(NVFP4) %d/%zu slots (%.1f MiB, gu %zu + down %zu B), "
            "Pool1(Q8_0) %d/%zu slots (%.1f MiB, gu %zu + down %zu B); host=%s; "
            "les_margin=%.4f, q8_les_margin=%.4f, core_boost=%.3f, admit_budget=%d, q8_admit_budget=%d, brake=%d%%, bgfill_q=%d\n",
            (double)free_bytes / 1048576.0, (unsigned long long)headroom_mb,
            c->pools[0].n_slots, max_slots[0], p0_mb, c->pools[0].gu_bytes, c->pools[0].down_bytes,
            c->pools[1].n_slots, max_slots[1], p1_mb, c->pools[1].gu_bytes, c->pools[1].down_bytes,
            mode_name[c->host_mode],
            c->les_margin, c->q8_les_margin, c->core_boost, c->admit_budget, c->q8_admit_budget, c->cache_brake, BGFILL_QUEUE);

    return c;
}

void inkling2_expert_cache_free(inkling2_expert_cache_t *c) {
    if (!c) return;

    if (c->bg_running) {
        pthread_mutex_lock(&c->bg_mtx);
        c->bg_stop = 1;
        pthread_cond_broadcast(&c->bg_cv);
        pthread_mutex_unlock(&c->bg_mtx);
        pthread_join(c->bg_thread, NULL);
        c->bg_running = 0;
    }

    cudaDeviceSynchronize();
    inkling2_expert_cache_print_stats(c);

    for (int i = 0; i < c->n_stage; ++i) {
        if (c->stage[i].ptr) {
            cudaEventDestroy(c->stage[i].done);
            cudaFreeHost(c->stage[i].ptr);
        }
    }
    free(c->stage);

    if (c->pin_base) {
        cudaHostUnregister(c->pin_base);
        munmap(c->pin_base, c->pin_bytes);
    }

    for (int i = 0; i < BGFILL_QUEUE; ++i) {
        if (c->bg_q[i].consumer_ev) cudaEventDestroy(c->bg_q[i].consumer_ev);
    }
    if (c->snap_ev_init) cudaEventDestroy(c->snap_ev);
    if (c->copy_stream) cudaStreamDestroy(c->copy_stream);

    free_pool(&c->pools[0]);
    free_pool(&c->pools[1]);

    if (c->slot_of) {
        if (c->slot_of_pinned) cudaFreeHost(c->slot_of);
        else free(c->slot_of);
    }
    free(c->last_tick);
    moe_policy_free(c->pol);
    if (c->bg_sync_init) {
        pthread_cond_destroy(&c->bg_cv);
        pthread_mutex_destroy(&c->bg_mtx);
    }
    free(c);
}

void inkling2_expert_cache_step_kept(inkling2_expert_cache_t *c, int n_kept) {
    if (!c || n_kept <= 0) return;
    moe_policy_set_step(c->pol, moe_policy_get_step(c->pol) + n_kept);

    uint64_t cur_hits   = c->pools[0].hits   + c->pools[1].hits;
    uint64_t cur_misses = c->pools[0].misses + c->pools[1].misses;
    uint64_t dhits      = cur_hits   - c->win_prev_hits;
    uint64_t dmisses    = cur_misses - c->win_prev_misses;
    uint64_t dlookups   = dhits + dmisses;
    c->win_prev_hits    = cur_hits;
    c->win_prev_misses  = cur_misses;

    if (dlookups > 0) {
        if (c->win_count == CACHE_BRAKE_WIN) {
            c->win_sum_hits    -= c->win_hits[c->win_head];
            c->win_sum_lookups -= c->win_lookups[c->win_head];
        } else {
            c->win_count++;
        }
        c->win_hits[c->win_head]    = dhits;
        c->win_lookups[c->win_head] = dlookups;
        c->win_sum_hits            += dhits;
        c->win_sum_lookups         += dlookups;
        c->win_head                 = (c->win_head + 1) % CACHE_BRAKE_WIN;
    }
}

void inkling2_expert_cache_step(inkling2_expert_cache_t *c) {
    inkling2_expert_cache_step_kept(c, 1);
}

unsigned inkling2_expert_cache_lookup_cpu(
    inkling2_expert_cache_t *c,
    int                      phys_layer,
    const int               *ids,
    int                      n_ids,
    int                     *slots_out,
    cudaStream_t             consumer)
{
    if (!c || phys_layer < 0 || phys_layer >= c->n_layers || n_ids < 0) return 0;

    c->tick++;
    c->prot_layer = phys_layer;
    c->n_prot = 0;
    c->last_consumer = consumer;
    c->has_consumer = 1;

    cache_pool_t *pool = &c->pools[c->layer_pool[phys_layer]];
    unsigned miss_mask = 0;

    for (int i = 0; i < n_ids; ++i) {
        int exp = ids[i];
        int slot = -1;
        if (exp >= 0 && exp < c->n_experts) {
            size_t key = (size_t)phys_layer * (size_t)c->n_experts + (size_t)exp;
            if (c->last_tick) c->last_tick[key] = c->tick;
            if (pool->n_slots > 0) {
                slot = c->slot_of[key];
            }
        }

        if (slot >= 0) {
            if (slots_out) slots_out[i] = slot;
            pool->slot_prot[slot] = c->tick;
            if (c->n_prot < (int)(sizeof(c->prot_slots) / sizeof(c->prot_slots[0]))) {
                c->prot_slots[c->n_prot++] = slot;
            }
            pool->hits++;

            if (pool->slot_pending[slot]) {
                uint64_t need = pool->slot_fill_seq[slot];
                while (atomic_load_explicit(&c->bg_done_seq, memory_order_acquire) < need) {
                    sched_yield();
                }
                cudaError_t q = cudaEventQuery(pool->slot_ready_ev[slot]);
                if (q == cudaSuccess) {
                    pool->slot_pending[slot] = 0;
                } else if (q == cudaErrorNotReady) {
                    CUDA_CHECK(cudaStreamWaitEvent(consumer, pool->slot_ready_ev[slot], 0));
                } else {
                    CUDA_CHECK(q);
                }
            }
        } else {
            if (slots_out) slots_out[i] = -1;
            if (i < 32) miss_mask |= (1u << i);
            pool->misses++;
        }
    }

    if (ids && n_ids > 0) {
        moe_policy_observe(c->pol, phys_layer, ids, n_ids);
    }
    return miss_mask;
}

void inkling2_expert_cache_admit(
    inkling2_expert_cache_t *c,
    int                      phys_layer,
    const int               *miss_ids,
    int                      n_miss,
    int                      max_inflight)
{
    if (!c || phys_layer < 0 || phys_layer >= c->n_layers || !miss_ids || n_miss <= 0) return;

    int pool_id = c->layer_pool[phys_layer];
    cache_pool_t *pool = &c->pools[pool_id];
    if (pool->n_slots <= 0) return;

    int budget = (pool_id == 1) ? c->q8_admit_budget : c->admit_budget;
    float les_margin = (pool_id == 1) ? c->q8_les_margin : c->les_margin;
    if (max_inflight <= 0 || budget <= 0) {
        pool->adm_skipped += (uint64_t)n_miss;
        return;
    }
    if (is_brake_active(c, pool)) {
        c->brake_trips++;
        pool->adm_skipped += (uint64_t)n_miss;
        return;
    }
    if (max_inflight < budget) budget = max_inflight;

    int consumer_synced = 0;
    int issued = 0;

    for (int i = 0; i < n_miss; ++i) {
        if (issued >= budget) {
            pool->adm_skipped += (uint64_t)(n_miss - i);
            break;
        }

        int exp = miss_ids[i];
        if (exp < 0 || exp >= c->n_experts) continue;

        int key = phys_layer * c->n_experts + exp;
        if (c->slot_of[key] >= 0) continue; // already resident

        const void *src_gu = NULL, *src_dn = NULL;
        inkling2_expert_cache_host_ptrs(c, phys_layer, exp, &src_gu, &src_dn);
        if (!src_gu || !src_dn) {
            pool->adm_skipped++;
            continue;
        }

        uint64_t prod = atomic_load_explicit(&c->bg_prod_seq, memory_order_relaxed);
        uint64_t done = atomic_load_explicit(&c->bg_done_seq, memory_order_acquire);
        if (prod - done >= BGFILL_QUEUE) {
            pool->adm_skipped += (uint64_t)(n_miss - i);
            break;
        }

        int slot = pick_free_slot(c, pool);
        if (slot < 0) {
            float vic_score = 0.0f;
            slot = select_victim_weighted(c, pool, &vic_score);
            if (slot < 0) {
                pool->adm_skipped += (uint64_t)(n_miss - i);
                break;
            }
            if (les_margin >= 0.0f) {
                float cand_score = weighted_expert_score(c, phys_layer, exp);
                float threshold  = vic_score + les_margin;
                if (cand_score <= threshold) {
                    pool->les_rejected++;
                    continue;
                }
            }
        }

        if (!enqueue_bgfill(c, pool, slot, phys_layer, exp, &consumer_synced)) {
            pool->adm_skipped += (uint64_t)(n_miss - i);
            break;
        }
        issued++;
    }
}

void inkling2_expert_cache_populate_from_dev(
    inkling2_expert_cache_t *c,
    int                      phys_layer,
    int                      exp_id,
    const void              *d_gu,
    const void              *d_down,
    cudaStream_t             stream)
{
    if (!c || phys_layer < 0 || phys_layer >= c->n_layers || exp_id < 0 || exp_id >= c->n_experts || !d_gu || !d_down) {
        return;
    }

    const int pool_id = c->layer_pool[phys_layer];
    cache_pool_t *pool = &c->pools[pool_id];
    if (pool->n_slots <= 0 || pool->n_used >= pool->n_slots) return;

    const int key = phys_layer * c->n_experts + exp_id;
    if (c->slot_of[key] >= 0) return;

    int cap = 0;
    if (pool_id == 0) {
        const int loop_start = (int)c->model->loop_start;
        const int loop_end   = (int)c->model->loop_end;
        const int n_loop     = loop_end - loop_start;
        if (n_loop > 0 && (phys_layer < loop_start || phys_layer >= loop_end)) {
            return;
        }
        int denom = n_loop;
        if (denom <= 0) {
            for (int l = 0; l < c->n_layers; ++l) {
                if (c->layer_pool[l] == 0) denom++;
            }
        }
        cap = (denom > 0) ? ((pool->n_slots + denom - 1) / denom) : 0;
    } else {
        int denom = 0;
        for (int l = 0; l < c->n_layers; ++l) {
            if (c->layer_pool[l] == 1) denom++;
        }
        cap = (denom > 0) ? ((pool->n_slots + denom - 1) / denom) : 0;
    }
    if (c->prefill_layer_slots[phys_layer] >= cap) return;

    const int slot = pick_free_slot(c, pool);
    if (slot < 0) return;

    const size_t gu_bytes = c->layer_gu_bytes[phys_layer];
    const size_t dn_bytes = c->layer_down_bytes[phys_layer];
    char *dst_gu = pool->d_gu   + (size_t)slot * pool->gu_stride;
    char *dst_dn = pool->d_down + (size_t)slot * pool->down_stride;

    CUDA_CHECK(cudaMemcpyAsync(dst_gu, d_gu, gu_bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dst_dn, d_down, dn_bytes, cudaMemcpyDeviceToDevice, stream));

    pool->n_used++;
    pool->slot_key[slot]      = key;
    c->slot_of[key]           = slot;
    pool->slot_prot[slot]     = c->tick;
    pool->slot_pending[slot]  = 0;
    pool->slot_fill_seq[slot] = 0;
    pool->admitted++;
    c->prefill_layer_slots[phys_layer]++;
}

typedef struct {
    int   expert;
    int   count;
    float score;
} replan_cand_t;

typedef struct {
    int   slot;
    int   tier;  // 0 = free, 1 = same-layer zero-hit, 2 = pool zero-hit
    float score;
} replan_vic_t;

static int cmp_replan_cand_desc(const void *a, const void *b) {
    const replan_cand_t *ca = (const replan_cand_t *)a;
    const replan_cand_t *cb = (const replan_cand_t *)b;
    if (ca->count != cb->count) return (ca->count > cb->count) ? -1 : 1;
    if (ca->score != cb->score) return (ca->score > cb->score) ? -1 : 1;
    return (ca->expert < cb->expert) ? -1 : (ca->expert > cb->expert ? 1 : 0);
}

static int cmp_replan_vic_asc(const void *a, const void *b) {
    const replan_vic_t *va = (const replan_vic_t *)a;
    const replan_vic_t *vb = (const replan_vic_t *)b;
    if (va->tier != vb->tier) return (va->tier < vb->tier) ? -1 : 1;
    if (va->score != vb->score) return (va->score < vb->score) ? -1 : 1;
    return (va->slot < vb->slot) ? -1 : (va->slot > vb->slot ? 1 : 0);
}

void inkling2_expert_cache_prefill_replan(
    inkling2_expert_cache_t *c,
    int                      phys_layer,
    const int               *counts,
    int                      n_experts,
    int                      max_swaps)
{
    if (!c || phys_layer < 0 || phys_layer >= c->n_layers || !counts || n_experts <= 0 || max_swaps <= 0) {
        return;
    }

    int pool_id = c->layer_pool[phys_layer];
    cache_pool_t *pool = &c->pools[pool_id];
    if (pool->n_slots <= 0) return;

    uint64_t prod = atomic_load_explicit(&c->bg_prod_seq, memory_order_relaxed);
    uint64_t done = atomic_load_explicit(&c->bg_done_seq, memory_order_acquire);
    int q_room = (prod - done < BGFILL_QUEUE) ? (int)(BGFILL_QUEUE - (prod - done)) : 0;
    if (q_room <= 0) return;
    int limit = (max_swaps < q_room) ? max_swaps : q_room;

    int ne = (n_experts < c->n_experts) ? n_experts : c->n_experts;
    replan_cand_t *cands = (replan_cand_t *)malloc((size_t)ne * sizeof(replan_cand_t));
    replan_vic_t  *vics  = (replan_vic_t *)malloc((size_t)pool->n_slots * sizeof(replan_vic_t));
    if (!cands || !vics) {
        free(cands);
        free(vics);
        return;
    }

    int n_cands = 0;
    for (int e = 0; e < ne; ++e) {
        if (counts[e] <= 0) continue;
        if (c->slot_of[phys_layer * c->n_experts + e] >= 0) continue;
        const void *src_gu = NULL, *src_dn = NULL;
        inkling2_expert_cache_host_ptrs(c, phys_layer, e, &src_gu, &src_dn);
        if (!src_gu || !src_dn) continue;
        cands[n_cands].expert = e;
        cands[n_cands].count  = counts[e];
        cands[n_cands].score  = weighted_expert_score(c, phys_layer, e);
        n_cands++;
    }
    if (n_cands == 0) {
        free(cands);
        free(vics);
        return;
    }

    int n_vics = 0;
    for (int s = 0; s < pool->n_slots; ++s) {
        if (slot_is_protected_or_pending(c, pool, s)) continue;
        int key = pool->slot_key[s];
        if (key < 0) {
            vics[n_vics].slot  = s;
            vics[n_vics].tier  = 0;
            vics[n_vics].score = 0.0f;
            n_vics++;
            continue;
        }
        int vic_layer = key / c->n_experts;
        int vic_exp   = key % c->n_experts;
        if (vic_layer == phys_layer) {
            if (vic_exp >= ne || counts[vic_exp] == 0) {
                vics[n_vics].slot  = s;
                vics[n_vics].tier  = 1;
                vics[n_vics].score = weighted_expert_score(c, vic_layer, vic_exp);
                n_vics++;
            }
        } else if (moe_policy_score(c->pol, vic_layer, vic_exp) <= 0.0f) {
            vics[n_vics].slot  = s;
            vics[n_vics].tier  = 2;
            vics[n_vics].score = weighted_expert_score(c, vic_layer, vic_exp);
            n_vics++;
        }
    }

    if (n_vics > 0) {
        qsort(cands, (size_t)n_cands, sizeof(replan_cand_t), cmp_replan_cand_desc);
        qsort(vics,  (size_t)n_vics,  sizeof(replan_vic_t),  cmp_replan_vic_asc);

        int n_do = limit;
        if (n_cands < n_do) n_do = n_cands;
        if (n_vics  < n_do) n_do = n_vics;

        int consumer_synced = 0;
        for (int i = 0; i < n_do; ++i) {
            if (!enqueue_bgfill(c, pool, vics[i].slot, phys_layer, cands[i].expert, &consumer_synced)) {
                break;
            }
        }
    }

    free(cands);
    free(vics);
}

void inkling2_expert_cache_slot_ptrs(
    const inkling2_expert_cache_t *c,
    int                            phys_layer,
    int                            slot,
    void                         **d_gu_out,
    void                         **d_down_out)
{
    if (d_gu_out)   *d_gu_out   = NULL;
    if (d_down_out) *d_down_out = NULL;
    if (!c || phys_layer < 0 || phys_layer >= c->n_layers || slot < 0) return;

    const cache_pool_t *pool = &c->pools[c->layer_pool[phys_layer]];
    if (slot >= pool->n_slots) return;

    if (d_gu_out)   *d_gu_out   = pool->d_gu   + (size_t)slot * pool->gu_stride;
    if (d_down_out) *d_down_out = pool->d_down + (size_t)slot * pool->down_stride;
}

void inkling2_expert_cache_host_ptrs(
    const inkling2_expert_cache_t *c,
    int                            phys_layer,
    int                            expert,
    const void                   **h_gu_out,
    const void                   **h_down_out)
{
    if (h_gu_out)   *h_gu_out   = NULL;
    if (h_down_out) *h_down_out = NULL;
    if (!c || phys_layer < 0 || phys_layer >= c->n_layers || expert < 0 || expert >= c->n_experts) return;

    size_t gu_bytes = c->layer_gu_bytes[phys_layer];
    size_t dn_bytes = c->layer_down_bytes[phys_layer];

    if (c->host_mode == 1 && c->pin_base) {
        if (h_gu_out)   *h_gu_out   = c->pin_base + c->pin_gu_off[phys_layer]   + (size_t)expert * gu_bytes;
        if (h_down_out) *h_down_out = c->pin_base + c->pin_down_off[phys_layer] + (size_t)expert * dn_bytes;
        return;
    }

    const inkling2_layer_t *L = &c->model->layers[phys_layer];
    if (h_gu_out && L->ffn_gate_up_exps.data) {
        *h_gu_out = (const char*)L->ffn_gate_up_exps.data + (size_t)expert * gu_bytes;
    }
    if (h_down_out && L->ffn_down_exps.data) {
        *h_down_out = (const char*)L->ffn_down_exps.data + (size_t)expert * dn_bytes;
    }
}

int inkling2_expert_cache_nvfp4_slots(const inkling2_expert_cache_t *c) {
    return c ? c->pools[0].n_slots : 0;
}

int inkling2_expert_cache_q8_slots(const inkling2_expert_cache_t *c) {
    return c ? c->pools[1].n_slots : 0;
}

void inkling2_expert_cache_print_stats(const inkling2_expert_cache_t *c) {
    if (!c) return;

    const cache_pool_t *p0 = &c->pools[0];
    const cache_pool_t *p1 = &c->pools[1];

    uint64_t up0 = atomic_load_explicit(&p0->up_bytes, memory_order_relaxed);
    uint64_t up1 = atomic_load_explicit(&p1->up_bytes, memory_order_relaxed);

    uint64_t tot0 = p0->hits + p0->misses;
    uint64_t tot1 = p1->hits + p1->misses;
    uint64_t thits = p0->hits + p1->hits;
    uint64_t tmiss = p0->misses + p1->misses;
    uint64_t ttot  = thits + tmiss;
    uint64_t tadm  = p0->admitted + p1->admitted;
    uint64_t trej  = p0->les_rejected + p1->les_rejected;
    uint64_t tskip = p0->adm_skipped + p1->adm_skipped;
    uint64_t tup   = up0 + up1;

    double r0 = tot0 ? 100.0 * (double)p0->hits / (double)tot0 : 0.0;
    double r1 = tot1 ? 100.0 * (double)p1->hits / (double)tot1 : 0.0;
    double rt = ttot ? 100.0 * (double)thits / (double)ttot : 0.0;

    fprintf(stderr,
            "[INKLING2 CACHE] Pool0(NVFP4 %d slots): %llu lookups, %llu hits, %llu misses, hit_rate %.2f%% "
            "(admitted %llu, les_rejected %llu, skipped %llu, %.1f MiB H2D, up_bytes %llu)\n",
            p0->n_slots, (unsigned long long)tot0, (unsigned long long)p0->hits,
            (unsigned long long)p0->misses, r0, (unsigned long long)p0->admitted,
            (unsigned long long)p0->les_rejected, (unsigned long long)p0->adm_skipped,
            (double)up0 / 1048576.0, (unsigned long long)up0);
    fprintf(stderr,
            "[INKLING2 CACHE] Pool1(Q8_0  %d slots): %llu lookups, %llu hits, %llu misses, hit_rate %.2f%% "
            "(admitted %llu, les_rejected %llu, skipped %llu, %.1f MiB H2D, up_bytes %llu)\n",
            p1->n_slots, (unsigned long long)tot1, (unsigned long long)p1->hits,
            (unsigned long long)p1->misses, r1, (unsigned long long)p1->admitted,
            (unsigned long long)p1->les_rejected, (unsigned long long)p1->adm_skipped,
            (double)up1 / 1048576.0, (unsigned long long)up1);
    fprintf(stderr,
            "[INKLING2 CACHE] Total (%d + %d slots): %llu lookups, %llu hits, %llu misses, hit_rate %.2f%% "
            "(admitted %llu, les_rejected %llu, skipped %llu, braked %llu, %.1f MiB H2D, up_bytes %llu)\n",
            p0->n_slots, p1->n_slots, (unsigned long long)ttot, (unsigned long long)thits,
            (unsigned long long)tmiss, rt, (unsigned long long)tadm,
            (unsigned long long)trej, (unsigned long long)tskip,
            (unsigned long long)c->brake_trips,
            (double)tup / 1048576.0, (unsigned long long)tup);
}

void inkling2_expert_cache_pool_info(
    const inkling2_expert_cache_t *c,
    int                            phys_layer,
    void                         **d_gu_base_out,
    void                         **d_down_base_out,
    size_t                        *gu_stride_out,
    size_t                        *down_stride_out)
{
    if (d_gu_base_out)   *d_gu_base_out   = NULL;
    if (d_down_base_out) *d_down_base_out = NULL;
    if (gu_stride_out)   *gu_stride_out   = 0;
    if (down_stride_out) *down_stride_out = 0;
    if (!c || phys_layer < 0 || phys_layer >= c->n_layers) return;

    const cache_pool_t *pool = &c->pools[c->layer_pool[phys_layer]];
    if (d_gu_base_out)   *d_gu_base_out   = pool->d_gu;
    if (d_down_base_out) *d_down_base_out = pool->d_down;
    if (gu_stride_out)   *gu_stride_out   = pool->gu_stride;
    if (down_stride_out) *down_stride_out = pool->down_stride;
}

void inkling2_expert_cache_sync_snapshot(
    inkling2_expert_cache_t *c,
    int32_t                 *d_slot_of,
    cudaStream_t             consumer)
{
    if (!c || !d_slot_of) return;

    // Wait for bgfill worker to finish enqueueing all async H2D uploads from previous token.
    uint64_t prod = atomic_load_explicit(&c->bg_prod_seq, memory_order_acquire);
    while (atomic_load_explicit(&c->bg_done_seq, memory_order_acquire) < prod) {
        sched_yield();
    }

    // Order `consumer` stream after `copy_stream` so every slot >= 0 is 100% resident before the graph runs.
    if (prod > 0) {
        CUDA_CHECK(cudaEventRecord(c->snap_ev, c->copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(consumer, c->snap_ev, 0));
    }

    for (int p = 0; p < 2; ++p) {
        cache_pool_t *pool = &c->pools[p];
        if (pool->n_slots <= 0 || !pool->slot_pending) continue;
        for (int s = 0; s < pool->n_slots; ++s) {
            if (pool->slot_pending[s] && pool->slot_fill_seq[s] <= prod) {
                pool->slot_pending[s] = 0;
            }
        }
    }
    c->has_consumer = 0;

    size_t map_bytes = (size_t)c->n_layers * (size_t)c->n_experts * sizeof(int32_t);
    CUDA_CHECK(cudaMemcpyAsync(d_slot_of, c->slot_of, map_bytes, cudaMemcpyHostToDevice, consumer));
}

void inkling2_expert_cache_post_forward_visits(
    inkling2_expert_cache_t       *c,
    const inkling2_db_visit_log_t *logs,
    int                            n_visits,
    int                            max_inflight)
{
    if (!c || !logs || n_visits <= 0) return;

    // Pass 1: Deterministic hit/miss accounting and moe_policy observation across all visits
    // against the exact snapshot that ran on GPU.
    for (int v = 0; v < n_visits; ++v) {
        const inkling2_db_visit_log_t *vl = &logs[v];
        int phys = vl->phys_layer;
        int n_ids = vl->n_ids;
        if (phys < 0 || phys >= c->n_layers || n_ids <= 0) continue;
        if (n_ids > INKLING2_DB_MAX_PAIRS) n_ids = INKLING2_DB_MAX_PAIRS;

        c->tick++;
        cache_pool_t *pool = &c->pools[c->layer_pool[phys]];
        for (int i = 0; i < n_ids; ++i) {
            int exp  = vl->topk_ids[i];
            int slot = vl->slot_ids[i];
            if (exp >= 0 && exp < c->n_experts) {
                size_t key = (size_t)phys * (size_t)c->n_experts + (size_t)exp;
                if (c->last_tick) c->last_tick[key] = c->tick;
            }
            if (slot >= 0) {
                pool->hits++;
            } else {
                pool->misses++;
            }
        }
        moe_policy_observe(c->pol, phys, vl->topk_ids, n_ids);
    }

    // Pass 2: Deterministic admission across all visits (stream is already synchronized/idle).
    if (max_inflight > 0) {
        c->has_consumer = 0;
        for (int v = 0; v < n_visits; ++v) {
            const inkling2_db_visit_log_t *vl = &logs[v];
            int phys = vl->phys_layer;
            int n_ids = vl->n_ids;
            if (phys < 0 || phys >= c->n_layers || n_ids <= 0) continue;
            if (n_ids > INKLING2_DB_MAX_PAIRS) n_ids = INKLING2_DB_MAX_PAIRS;

            cache_pool_t *pool = &c->pools[c->layer_pool[phys]];
            if (pool->n_slots <= 0) continue;

            c->tick++;
            int uniq_miss[INKLING2_DB_MAX_PAIRS];
            int n_uniq = 0;
            for (int i = 0; i < n_ids; ++i) {
                int exp = vl->topk_ids[i];
                if (exp < 0 || exp >= c->n_experts) continue;
                int cur_slot = c->slot_of[(size_t)phys * (size_t)c->n_experts + (size_t)exp];
                if (cur_slot >= 0) {
                    pool->slot_prot[cur_slot] = c->tick;
                } else {
                    int dup = 0;
                    for (int j = 0; j < n_uniq; ++j) {
                        if (uniq_miss[j] == exp) {
                            dup = 1;
                            break;
                        }
                    }
                    if (!dup && n_uniq < INKLING2_DB_MAX_PAIRS) {
                        uniq_miss[n_uniq++] = exp;
                    }
                }
            }
            if (n_uniq > 0) {
                inkling2_expert_cache_admit(c, phys, uniq_miss, n_uniq, max_inflight);
            }
        }
    }
}

static double cache_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void drain_bgfill_and_copy(inkling2_expert_cache_t *c) {
    uint64_t prod = atomic_load_explicit(&c->bg_prod_seq, memory_order_acquire);
    while (atomic_load_explicit(&c->bg_done_seq, memory_order_acquire) < prod) {
        sched_yield();
    }
    if (c->copy_stream) {
        (void)cudaStreamSynchronize(c->copy_stream);
    }
    for (int p = 0; p < 2; ++p) {
        cache_pool_t *pool = &c->pools[p];
        if (!pool->slot_pending) continue;
        int cnt = pool->n_slots_max > 0 ? pool->n_slots_max : pool->n_slots;
        for (int s = 0; s < cnt; ++s) {
            pool->slot_pending[s] = 0;
        }
    }
    c->has_consumer = 0;
}

static size_t pool_keep_bytes(size_t n_slots, size_t stride, size_t gran) {
    if (n_slots == 0 || stride == 0 || gran == 0) return 0;
    size_t b = n_slots * stride;
    return ((b + gran - 1) / gran) * gran;
}

size_t inkling2_expert_cache_release_bytes(inkling2_expert_cache_t *c, size_t bytes) {
    if (!c || bytes == 0) return 0;
    const double t0 = cache_now_ms();
    drain_bgfill_and_copy(c);

    size_t freed = 0;
    for (int p = 0; p < 2 && freed < bytes; ++p) {
        cache_pool_t *pool = &c->pools[p];
        if (!pool->is_vmm || pool->n_slots <= 0) continue;

        const size_t gran = pool->v_gu.gran ? pool->v_gu.gran : tuff_vmm_granularity();
        const size_t need = bytes - freed;
        const size_t cur_mapped = pool->v_gu.mapped_bytes + pool->v_down.mapped_bytes;

        int n_new = pool->n_slots;
        size_t gu_keep = pool->v_gu.mapped_bytes;
        size_t dn_keep = pool->v_down.mapped_bytes;
        size_t pool_freed = 0;
        while (n_new > 0 && pool_freed < need) {
            n_new--;
            gu_keep = pool_keep_bytes((size_t)n_new, pool->gu_stride, gran);
            dn_keep = pool_keep_bytes((size_t)n_new, pool->down_stride, gran);
            size_t new_mapped = (gu_keep < pool->v_gu.mapped_bytes ? gu_keep : pool->v_gu.mapped_bytes)
                              + (dn_keep < pool->v_down.mapped_bytes ? dn_keep : pool->v_down.mapped_bytes);
            pool_freed = (cur_mapped > new_mapped) ? (cur_mapped - new_mapped) : 0;
        }
        if (pool_freed == 0 || n_new == pool->n_slots) continue;

        const int old_slots = pool->n_slots;
        for (int s = n_new; s < old_slots; ++s) {
            int key = pool->slot_key[s];
            if (key >= 0) {
                if (c->slot_of) c->slot_of[key] = -1;
                pool->slot_key[s] = -1;
                if (pool->n_used > 0) pool->n_used--;
            }
            pool->slot_pending[s] = 0;
            pool->slot_prot[s]    = 0;
        }
        pool->n_slots = n_new;
        if (n_new == 0 || pool->free_cursor >= n_new) pool->free_cursor = 0;

        if (pool->v_gu.reserved > gu_keep) {
            tuff_vrange_unmap_range(&pool->v_gu, gu_keep, pool->v_gu.reserved - gu_keep);
        }
        if (pool->v_down.reserved > dn_keep) {
            tuff_vrange_unmap_range(&pool->v_down, dn_keep, pool->v_down.reserved - dn_keep);
        }
        const size_t after_mapped = pool->v_gu.mapped_bytes + pool->v_down.mapped_bytes;
        const size_t actual = (cur_mapped > after_mapped) ? (cur_mapped - after_mapped) : 0;
        freed += actual;

        fprintf(stderr, "[INKLING2 CACHE] shrink pool%d: %d -> %d slots (freed %.1f MiB, %.1f ms)\n",
                p, old_slots, n_new, (double)actual / 1048576.0, cache_now_ms() - t0);
    }
    return freed;
}

void inkling2_expert_cache_regrow(inkling2_expert_cache_t *c) {
    if (!c) return;
    const double t0 = cache_now_ms();
    const size_t keep_free = 224ULL << 20;

    int old0 = c->pools[0].n_slots;
    int old1 = c->pools[1].n_slots;

    for (int p = 0; p < 2; ++p) {
        cache_pool_t *pool = &c->pools[p];
        if (!pool->is_vmm || pool->n_slots >= pool->n_slots_max) continue;

        const size_t gran = pool->v_gu.gran ? pool->v_gu.gran : tuff_vmm_granularity();
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) continue;
        size_t avail = (free_b > keep_free) ? (free_b - keep_free) : 0;

        while (pool->n_slots < pool->n_slots_max) {
            int next_n = pool->n_slots + 1;
            size_t gu_need = pool_keep_bytes((size_t)next_n, pool->gu_stride, gran);
            size_t dn_need = pool_keep_bytes((size_t)next_n, pool->down_stride, gran);
            size_t add_gu  = (gu_need > pool->v_gu.mapped_bytes)   ? (gu_need - pool->v_gu.mapped_bytes)   : 0;
            size_t add_dn  = (dn_need > pool->v_down.mapped_bytes) ? (dn_need - pool->v_down.mapped_bytes) : 0;
            if (add_gu + add_dn > avail) break;

            if (tuff_vrange_map_range(&pool->v_gu, 0, (size_t)next_n * pool->gu_stride) != 0 ||
                tuff_vrange_map_range(&pool->v_down, 0, (size_t)next_n * pool->down_stride) != 0) {
                /* Roll back partial granule if only one succeeded cleanly? Next check stops anyway. */
                break;
            }
            avail -= (add_gu + add_dn);
            int s = pool->n_slots;
            pool->slot_key[s]     = -1;
            pool->slot_pending[s] = 0;
            pool->slot_prot[s]    = 0;
            pool->n_slots         = next_n;
        }
    }

    if (c->pools[0].n_slots != old0 || c->pools[1].n_slots != old1) {
        fprintf(stderr, "[INKLING2 CACHE] regrow: pool0 %d->%d, pool1 %d->%d (%.1f ms)\n",
                old0, c->pools[0].n_slots, old1, c->pools[1].n_slots, cache_now_ms() - t0);
    }
}
