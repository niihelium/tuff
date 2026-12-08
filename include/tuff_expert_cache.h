#ifndef TUFF_EXPERT_CACHE_H
#define TUFF_EXPERT_CACHE_H

// Shared mechanism of the VRAM expert caches (qwen35moe, LFM2.5 MoE, Inkling 2). Policy (what to admit / evict, slot
// layout, per-layer quotas, stats text) stays in each engine; this module owns the parts that were copy-pasted:
//   slot pool allocation (cudaMalloc or elastic VMM with graph-invariant base VAs), shrink / regrow geometry,
//   pinned host store, pinned staging ring, the background fill thread's queue counters, lowest-score victim scan.

#include "tuff_vmm.h"
#include <cuda_runtime.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

double tuff_now_sec(void);
size_t tuff_mem_available_bytes(void);
static inline double tuff_hit_pct(uint64_t hits, uint64_t total) { return total ? 100.0 * (double)hits / (double)total : 0.0; }

// ---- slot pool: 1..3 parallel device regions sharing one slot index ------------------------------------------------
#define TUFF_POOL_REGIONS 3
typedef struct {
    int           nreg;
    size_t        stride[TUFF_POOL_REGIONS];
    char         *base[TUFF_POOL_REGIONS];
    int           is_vmm;
    tuff_vrange_t v[TUFF_POOL_REGIONS];
} tuff_slotpool_t;

// n_slots + n_extra slots per region (extras only exist for the cudaMalloc path users: Qwen scratch slots). With try_vmm
// every region is fully mapped from one reserved VA range (base never moves); falls back to cudaMalloc when VMM is
// unavailable or any step fails. Aborts (CUDA_CHECK) when cudaMalloc fails.
void tuff_slotpool_alloc(tuff_slotpool_t *p, int nreg, const size_t *stride, size_t n_slots, size_t n_extra, int try_vmm);
void tuff_slotpool_free(tuff_slotpool_t *p);
// Elastic shrink: largest n_new < n_slots whose unmapped tail frees >= need bytes (or 0). Returns n_new (== n_slots:
// nothing to free). tuff_slotpool_shrink_apply unmaps the tail and returns the bytes actually freed.
int    tuff_slotpool_shrink_plan(const tuff_slotpool_t *p, int n_slots, size_t need);
size_t tuff_slotpool_shrink_apply(tuff_slotpool_t *p, int n_new);
// Regrow one slot at a time while the extra mapping fits in *avail (decremented); returns the new slot count.
int    tuff_slotpool_grow(tuff_slotpool_t *p, int n_slots, int n_max, size_t *avail);
size_t tuff_slotpool_gran(const tuff_slotpool_t *p);

// ---- pinned host store (anonymous mapping + parallel copy + cudaHostRegister) --------------------------------------
typedef struct { const void *src; size_t len; size_t off; } tuff_store_seg_t;   // off: output, 4 KiB-packed
typedef struct { char *base; size_t bytes; int nthreads; double t_mmap, t_copy, t_reg; } tuff_pinned_store_t;
// Returns 1 on success. Skipped (0) when MemAvailable < total + margin unless `force`. `tag` prefixes messages.
int  tuff_pinned_store_build(tuff_pinned_store_t *st, tuff_store_seg_t *seg, size_t nseg, const char *tag,
                             size_t margin, int force, int thp);
void tuff_pinned_store_release(tuff_pinned_store_t *st);

// ---- pinned staging ring: memcpy into buffer k while the DMA out of buffer k-1 is still running -------------------
typedef struct { char *ptr; cudaEvent_t done; int used; } tuff_stage_buf_t;
typedef struct { tuff_stage_buf_t *buf; int n, head; size_t bytes; } tuff_stage_ring_t;
// Tries each count in order; returns 1 on success (nothing is left allocated on failure).
int               tuff_stage_ring_init(tuff_stage_ring_t *r, const int *try_counts, int n_try, size_t max_bytes);
// Next buffer; blocks until the previous DMA out of it finished. Call tuff_stage_buf_done after enqueuing the DMA.
tuff_stage_buf_t *tuff_stage_ring_next(tuff_stage_ring_t *r);
void              tuff_stage_buf_done(tuff_stage_buf_t *b, cudaStream_t copy_stream);
void              tuff_stage_ring_free(tuff_stage_ring_t *r);

// ---- background fill queue ---------------------------------------------------------------------------------------
// One producer (decode thread) publishes requests by bumping `prod`; the worker runs fn(ctx, seq) for every seq in
// order and bumps `done` (release) afterwards. The request ring itself (and its capacity check) belongs to the engine.
typedef struct {
    uint64_t        prod, done;
    pthread_t       thread;
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    int             running, stop, device;
    void          (*fn)(void *ctx, uint64_t seq);
    void           *ctx;
} tuff_fillq_t;
int      tuff_fillq_start(tuff_fillq_t *q, void (*fn)(void *, uint64_t), void *ctx);   // 0 on success
void     tuff_fillq_stop(tuff_fillq_t *q);        // drains the queue, joins the worker
uint64_t tuff_fillq_prod(const tuff_fillq_t *q);  // producer-side load
uint64_t tuff_fillq_done(const tuff_fillq_t *q);  // acquire load: requests < done have been issued
void     tuff_fillq_push(tuff_fillq_t *q);        // publish one request (release) and wake the worker
void     tuff_fillq_wait(const tuff_fillq_t *q, uint64_t n);   // spin until done >= n

// ---- victim scan -------------------------------------------------------------------------------------------------
// Lowest-score candidate among i in [0, n): fn returns 0 for a non-candidate, else writes its score. First minimum
// wins, a score <= 0 ends the scan. Returns -1 if there is none; *lowest_out (optional) is 1e30f in that case.
int tuff_pick_lowest(int n, int (*fn)(void *ctx, int i, float *score), void *ctx, float *lowest_out);

#ifdef __cplusplus
}
#endif

#endif
