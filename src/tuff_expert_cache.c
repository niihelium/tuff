#define _GNU_SOURCE
#include "tuff_expert_cache.h"
#include "cuda_check.h"

#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

double tuff_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

size_t tuff_mem_available_bytes(void) {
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

// ---- slot pool ---------------------------------------------------------------------------------------------------
void tuff_slotpool_alloc(tuff_slotpool_t *p, int nreg, const size_t *stride, size_t n_slots, size_t n_extra, int try_vmm) {
    memset(p, 0, sizeof(*p));
    p->nreg = nreg;
    size_t tot[TUFF_POOL_REGIONS];
    for (int r = 0; r < nreg; ++r) { p->stride[r] = stride[r]; tot[r] = (n_slots + n_extra) * stride[r]; }
    if (try_vmm && tuff_vmm_available()) {
        int ok = 1;
        for (int r = 0; r < nreg && ok; ++r) ok = tuff_vrange_reserve(&p->v[r], tot[r]) == 0;
        for (int r = 0; r < nreg && ok; ++r) ok = tuff_vrange_map_range(&p->v[r], 0, tot[r]) == 0;
        if (ok) {
            for (int r = 0; r < nreg; ++r) p->base[r] = (char *)tuff_vrange_ptr(&p->v[r], 0);
            p->is_vmm = 1;
            return;
        }
        for (int r = 0; r < nreg; ++r) tuff_vrange_free(&p->v[r]);
    }
    for (int r = 0; r < nreg; ++r) CUDA_CHECK(cudaMalloc((void **)&p->base[r], tot[r]));
}

void tuff_slotpool_free(tuff_slotpool_t *p) {
    for (int r = 0; r < p->nreg; ++r) {
        if (p->is_vmm) tuff_vrange_free(&p->v[r]);
        else if (p->base[r]) cudaFree(p->base[r]);
    }
    memset(p, 0, sizeof(*p));
}

size_t tuff_slotpool_gran(const tuff_slotpool_t *p) { return p->v[0].gran ? p->v[0].gran : tuff_vmm_granularity(); }

static size_t keep_bytes(size_t n_slots, size_t stride, size_t gran) {
    if (n_slots == 0 || stride == 0 || gran == 0) return 0;
    size_t b = n_slots * stride;
    return ((b + gran - 1) / gran) * gran;
}

static size_t mapped_total(const tuff_slotpool_t *p) {
    size_t m = 0;
    for (int r = 0; r < p->nreg; ++r) m += p->v[r].mapped_bytes;
    return m;
}

int tuff_slotpool_shrink_plan(const tuff_slotpool_t *p, int n_slots, size_t need) {
    const size_t gran = tuff_slotpool_gran(p);
    const size_t cur_mapped = mapped_total(p);
    int n_new = n_slots;
    size_t freed = 0;
    while (n_new > 0 && freed < need) {
        n_new--;
        size_t new_mapped = 0;
        for (int r = 0; r < p->nreg; ++r) {
            size_t keep = keep_bytes((size_t)n_new, p->stride[r], gran);
            new_mapped += keep < p->v[r].mapped_bytes ? keep : p->v[r].mapped_bytes;
        }
        freed = cur_mapped > new_mapped ? cur_mapped - new_mapped : 0;
    }
    return (freed == 0 || n_new == n_slots) ? n_slots : n_new;
}

size_t tuff_slotpool_shrink_apply(tuff_slotpool_t *p, int n_new) {
    const size_t gran = tuff_slotpool_gran(p);
    const size_t before = mapped_total(p);
    for (int r = 0; r < p->nreg; ++r) {
        size_t keep = keep_bytes((size_t)n_new, p->stride[r], gran);
        if (p->v[r].reserved > keep) tuff_vrange_unmap_range(&p->v[r], keep, p->v[r].reserved - keep);
    }
    const size_t after = mapped_total(p);
    return before > after ? before - after : 0;
}

int tuff_slotpool_grow(tuff_slotpool_t *p, int n_slots, int n_max, size_t *avail) {
    const size_t gran = tuff_slotpool_gran(p);
    while (n_slots < n_max) {
        const int next = n_slots + 1;
        size_t add = 0;
        for (int r = 0; r < p->nreg; ++r) {
            size_t need = keep_bytes((size_t)next, p->stride[r], gran);
            add += need > p->v[r].mapped_bytes ? need - p->v[r].mapped_bytes : 0;
        }
        if (add > *avail) break;
        int ok = 1;
        for (int r = 0; r < p->nreg && ok; ++r) ok = tuff_vrange_map_range(&p->v[r], 0, (size_t)next * p->stride[r]) == 0;
        if (!ok) break;
        *avail -= add;
        n_slots = next;
    }
    return n_slots;
}

// ---- pinned host store -------------------------------------------------------------------------------------------
typedef struct {
    tuff_store_seg_t *seg;
    size_t            nseg, chunk, ntask;
    atomic_size_t     next;
    char             *base;
} copy_job_t;

static void *copy_worker(void *arg) {
    copy_job_t *j = (copy_job_t *)arg;
    for (;;) {
        size_t t = atomic_fetch_add(&j->next, 1);
        if (t >= j->ntask) break;
        // task t = (segment index, chunk index) flattened by walking segments
        size_t rem = t;
        for (size_t s = 0; s < j->nseg; ++s) {
            size_t nc = (j->seg[s].len + j->chunk - 1) / j->chunk;
            if (rem < nc) {
                size_t o = rem * j->chunk, n = j->seg[s].len - o;
                if (n > j->chunk) n = j->chunk;
                memcpy(j->base + j->seg[s].off + o, (const char *)j->seg[s].src + o, n);
                break;
            }
            rem -= nc;
        }
    }
    return NULL;
}

int tuff_pinned_store_build(tuff_pinned_store_t *st, tuff_store_seg_t *seg, size_t nseg, const char *tag,
                            size_t margin, int force, int thp) {
    size_t total = 0;
    for (size_t s = 0; s < nseg; ++s) {
        seg[s].off = total;
        total += (seg[s].len + 4095) & ~(size_t)4095;
    }
    if (total == 0) return 0;
    const double GiB = 1073741824.0;
    size_t avail = tuff_mem_available_bytes();
    if (!force && avail > 0 && avail < total + margin) {
        fprintf(stderr, "[%s CACHE] pinned store skipped: MemAvailable %.1f GiB < experts %.1f GiB + %zu GiB margin\n",
                tag, (double)avail / GiB, (double)total / GiB, margin >> 30);
        return 0;
    }
    double t0 = tuff_now_sec();
    // Anonymous private mapping + parallel first-touch (the copy threads take the page faults in parallel), then
    // cudaHostRegister to pin it. This is ~4x faster than a single cudaHostAlloc of the same size (8 s vs 2 s for
    // 12.9 GiB; cudaHostAlloc pins page by page on one thread) and gives the same pinned DMA speed.
    char *base = (char *)mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "[%s CACHE] pinned store: mmap(%.1f GiB) failed; using staging ring\n", tag, (double)total / GiB);
        return 0;
    }
#ifdef MADV_HUGEPAGE
    if (thp) {
        const uintptr_t al = (uintptr_t)2u << 20;
        uintptr_t a0 = ((uintptr_t)base + al - 1u) & ~(al - 1u), a1 = ((uintptr_t)base + total) & ~(al - 1u);
        if (a1 > a0) (void)madvise((void *)a0, (size_t)(a1 - a0), MADV_HUGEPAGE);
    }
#else
    (void)thp;
#endif
    double t1 = tuff_now_sec();

    copy_job_t job;
    job.seg = seg; job.nseg = nseg; job.chunk = (size_t)4 << 20; job.base = base;
    atomic_init(&job.next, 0);
    job.ntask = 0;
    for (size_t s = 0; s < nseg; ++s) job.ntask += (seg[s].len + job.chunk - 1) / job.chunk;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nth = ncpu < 1 ? 1 : ncpu > 16 ? 16 : (int)ncpu;
    pthread_t th[16];
    int started = 0;
    for (int i = 1; i < nth; ++i) {
        if (pthread_create(&th[started], NULL, copy_worker, &job) == 0) started++;
    }
    copy_worker(&job);
    for (int i = 0; i < started; ++i) pthread_join(th[i], NULL);
    double t2 = tuff_now_sec();
    cudaError_t re = cudaHostRegister(base, total, cudaHostRegisterDefault);
    if (re != cudaSuccess) {
        fprintf(stderr, "[%s CACHE] pinned store: cudaHostRegister(%.1f GiB) failed (%s); using staging ring\n",
                tag, (double)total / GiB, cudaGetErrorString(re));
        (void)cudaGetLastError();
        munmap(base, total);
        return 0;
    }
    st->base = base; st->bytes = total; st->nthreads = started + 1;
    st->t_mmap = t1 - t0; st->t_copy = t2 - t1; st->t_reg = tuff_now_sec() - t2;
    fprintf(stderr, "[%s CACHE] pinned expert store: %.2f GiB in %.2f s (mmap %.2f s + parallel copy %.2f s [%d threads, %.2f GB/s] + cudaHostRegister %.2f s)\n",
            tag, (double)total / GiB, tuff_now_sec() - t0, st->t_mmap, st->t_copy, st->nthreads,
            (double)total / st->t_copy / 1e9, st->t_reg);
    return 1;
}

void tuff_pinned_store_release(tuff_pinned_store_t *st) {
    if (st->base) { cudaHostUnregister(st->base); munmap(st->base, st->bytes); }
    memset(st, 0, sizeof(*st));
}

// ---- pinned staging ring -----------------------------------------------------------------------------------------
int tuff_stage_ring_init(tuff_stage_ring_t *r, const int *try_counts, int n_try, size_t max_bytes) {
    if (max_bytes == 0) return 0;
    size_t bytes = (max_bytes + 4095) & ~(size_t)4095;
    for (int t = 0; t < n_try; ++t) {
        int n = try_counts[t];
        tuff_stage_buf_t *arr = (tuff_stage_buf_t *)calloc((size_t)n, sizeof(*arr));
        if (!arr) continue;
        int ok = 1;
        for (int i = 0; i < n; ++i) {
            if (cudaMallocHost((void **)&arr[i].ptr, bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                arr[i].ptr = NULL;
                ok = 0;
                break;
            }
            CUDA_CHECK(cudaEventCreateWithFlags(&arr[i].done, cudaEventDisableTiming));
        }
        if (ok) { r->buf = arr; r->n = n; r->bytes = bytes; r->head = 0; return 1; }
        for (int i = 0; i < n; ++i) {
            if (arr[i].ptr) { cudaEventDestroy(arr[i].done); cudaFreeHost(arr[i].ptr); }
        }
        free(arr);
    }
    return 0;
}

tuff_stage_buf_t *tuff_stage_ring_next(tuff_stage_ring_t *r) {
    tuff_stage_buf_t *b = &r->buf[r->head];
    r->head = (r->head + 1) % r->n;
    if (b->used) CUDA_CHECK(cudaEventSynchronize(b->done));   // previous DMA out of this buffer finished
    return b;
}

void tuff_stage_buf_done(tuff_stage_buf_t *b, cudaStream_t copy_stream) {
    CUDA_CHECK(cudaEventRecord(b->done, copy_stream));
    b->used = 1;
}

void tuff_stage_ring_free(tuff_stage_ring_t *r) {
    for (int i = 0; i < r->n; ++i) {
        if (r->buf[i].ptr) { cudaEventDestroy(r->buf[i].done); cudaFreeHost(r->buf[i].ptr); }
    }
    free(r->buf);
    memset(r, 0, sizeof(*r));
}

// ---- background fill queue ---------------------------------------------------------------------------------------
uint64_t tuff_fillq_prod(const tuff_fillq_t *q) { return __atomic_load_n(&q->prod, __ATOMIC_ACQUIRE); }
uint64_t tuff_fillq_done(const tuff_fillq_t *q) { return __atomic_load_n(&q->done, __ATOMIC_ACQUIRE); }

void tuff_fillq_wait(const tuff_fillq_t *q, uint64_t n) {
    while (tuff_fillq_done(q) < n) sched_yield();
}

static void *fillq_main(void *arg) {
    tuff_fillq_t *q = (tuff_fillq_t *)arg;
    CUDA_CHECK(cudaSetDevice(q->device));
    uint64_t seq = 0;
    for (;;) {
        pthread_mutex_lock(&q->mtx);
        while (!q->stop && seq >= __atomic_load_n(&q->prod, __ATOMIC_ACQUIRE)) pthread_cond_wait(&q->cv, &q->mtx);
        const int stop = q->stop && seq >= __atomic_load_n(&q->prod, __ATOMIC_ACQUIRE);
        pthread_mutex_unlock(&q->mtx);
        if (stop) break;
        q->fn(q->ctx, seq);
        seq++;
        __atomic_store_n(&q->done, seq, __ATOMIC_RELEASE);
    }
    return NULL;
}

int tuff_fillq_start(tuff_fillq_t *q, void (*fn)(void *, uint64_t), void *ctx) {
    if (q->running) return 0;
    q->prod = q->done = 0;
    q->stop = 0;
    q->fn = fn; q->ctx = ctx;
    CUDA_CHECK(cudaGetDevice(&q->device));
    pthread_mutex_init(&q->mtx, NULL);
    pthread_cond_init(&q->cv, NULL);
    if (pthread_create(&q->thread, NULL, fillq_main, q) != 0) {
        pthread_cond_destroy(&q->cv);
        pthread_mutex_destroy(&q->mtx);
        return -1;
    }
    q->running = 1;
    return 0;
}

void tuff_fillq_stop(tuff_fillq_t *q) {
    if (!q->running) return;
    pthread_mutex_lock(&q->mtx);
    q->stop = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mtx);
    pthread_join(q->thread, NULL);
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mtx);
    q->running = 0;
}

void tuff_fillq_push(tuff_fillq_t *q) {
    pthread_mutex_lock(&q->mtx);
    __atomic_store_n(&q->prod, q->prod + 1, __ATOMIC_RELEASE);
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mtx);
}

// ---- victim scan -------------------------------------------------------------------------------------------------
int tuff_pick_lowest(int n, int (*fn)(void *, int, float *), void *ctx, float *lowest_out) {
    int best = -1;
    float lowest = 1e30f;
    for (int i = 0; i < n; ++i) {
        float s;
        if (!fn(ctx, i, &s)) continue;
        if (s < lowest) {
            lowest = s;
            best = i;
            if (lowest <= 0.0f) break;   // cannot get lower than zero
        }
    }
    if (lowest_out) *lowest_out = lowest;
    return best;
}
