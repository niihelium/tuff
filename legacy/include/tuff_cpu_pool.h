#ifndef TUFF_CPU_POOL_H
#define TUFF_CPU_POOL_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct tuff_cpool tuff_cpool_t;
typedef void (*tuff_cpool_fn)(int tid, int nthreads, void *ctx);

// Discover distinct physical CPU IDs on Linux (via sysfs core_id deduplication, respecting sched_getaffinity).
// Writes up to max_out CPU IDs into out_cpus (physical cores first, then SMT siblings if needed).
// Returns total discovered CPU IDs; *out_phys_cores receives the physical core count.
int tuff_cpu_discover_topology(int *out_cpus, int max_out, int *out_phys_cores);

// Create a persistent spin+futex/condvar worker pool of `nthreads` total threads (1 caller + nthreads-1 workers).
// If `nthreads <= 0`, defaults to min(phys_cores, 8). If `pin_affinity != 0`, pins each worker thread to a
// distinct physical core (leaving caller thread affinity untouched).
tuff_cpool_t* tuff_cpool_create(int nthreads, int pin_affinity);
void          tuff_cpool_destroy(tuff_cpool_t *p);
int           tuff_cpool_threads(const tuff_cpool_t *p);
void          tuff_cpool_run(tuff_cpool_t *p, tuff_cpool_fn fn, void *ctx);

// Inward-aligned 2 MiB MADV_HUGEPAGE helper (no-op if TUFF_NO_THP=1 or INKLING2_NO_THP=1 or len < 2 MiB).
// Never prints to stdout.
void tuff_madvise_hugepage(void *addr, size_t len);
#ifdef __cplusplus
}
#endif
#endif
