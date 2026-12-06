#define _GNU_SOURCE
#include "tuff_cpu_pool.h"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

typedef struct {
    tuff_cpool_fn fn;
    void *ctx;
    int nthreads;
} tuff_cdesc_t;

typedef struct {
    tuff_cpool_t *pool;
    int tid;
    int cpu_id;
} tuff_worker_arg_t;

struct tuff_cpool {
    pthread_t *th;
    tuff_worker_arg_t wargs[64];
    int nth;
    tuff_cdesc_t desc[2];
    atomic_uint_fast64_t gen;
    atomic_int done;
    atomic_int quit;
    atomic_int sleepers;
    pthread_mutex_t mu;
    pthread_mutex_t run_mu;
    pthread_cond_t cv;
    long spin_ns;
};

static long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000L + ts.tv_nsec;
}

#ifdef __linux__
typedef struct {
    int pkg_id;
    int core_id;
} tuff_phys_key_t;
#endif

int tuff_cpu_discover_topology(int *out_cpus, int max_out, int *out_phys_cores) {
#ifdef __linux__
    cpu_set_t allowed;
    int has_allowed = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

    long nconf = sysconf(_SC_NPROCESSORS_CONF);
    long nonln = sysconf(_SC_NPROCESSORS_ONLN);
    int max_cpu = (int)(nconf > 0 ? nconf : (nonln > 0 ? nonln : 1));
    if (max_cpu > CPU_SETSIZE) max_cpu = CPU_SETSIZE;
    if (max_cpu > 1024) max_cpu = 1024;

    tuff_phys_key_t seen[1024];
    int extra_cpus[1024];
    int n_phys = 0;
    int n_extra = 0;
    int n_topo_ok = 0;

    for (int cpu = 0; cpu < max_cpu; ++cpu) {
        if (has_allowed && !CPU_ISSET(cpu, &allowed)) continue;

        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/online", cpu);
        FILE *fo = fopen(path, "r");
        if (fo) {
            int online = 1;
            if (fscanf(fo, "%d", &online) == 1 && online == 0) {
                fclose(fo);
                continue;
            }
            fclose(fo);
        }

        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        FILE *fc = fopen(path, "r");
        if (!fc) continue;
        int core_id = -1;
        int ok = (fscanf(fc, "%d", &core_id) == 1);
        fclose(fc);
        if (!ok || core_id < 0) continue;

        int pkg_id = 0;
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        FILE *fp = fopen(path, "r");
        if (fp) {
            if (fscanf(fp, "%d", &pkg_id) != 1) pkg_id = 0;
            fclose(fp);
        }

        n_topo_ok++;
        int dup = 0;
        for (int k = 0; k < n_phys; ++k) {
            if (seen[k].pkg_id == pkg_id && seen[k].core_id == core_id) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            seen[n_phys].pkg_id = pkg_id;
            seen[n_phys].core_id = core_id;
            if (out_cpus && max_out > 0 && n_phys < max_out) {
                out_cpus[n_phys] = cpu;
            }
            n_phys++;
        } else if (n_extra < 1024) {
            extra_cpus[n_extra++] = cpu;
        }
    }

    if (n_topo_ok > 0 && n_phys > 0) {
        if (out_phys_cores) *out_phys_cores = n_phys;
        if (out_cpus) {
            if (max_out <= 0) return 0;
            int listed = (n_phys < max_out) ? n_phys : max_out;
            for (int i = 0; i < n_extra && listed < max_out; ++i) {
                out_cpus[listed++] = extra_cpus[i];
            }
            return listed;
        }
        return n_phys + n_extra;
    }

    // Fallback: prefer even CPU IDs, then odd / 0..n-1.
    int n_onln = (int)(nonln > 0 ? nonln : 1);
    if (n_onln > max_cpu) n_onln = max_cpu;
    int listed = 0;
    if (out_cpus && max_out > 0) {
        for (int pass = 0; pass < 2 && listed < max_out; ++pass) {
            for (int cpu = pass; cpu < max_cpu && listed < max_out; cpu += 2) {
                if (has_allowed && !CPU_ISSET(cpu, &allowed)) continue;
                out_cpus[listed++] = cpu;
            }
        }
        if (listed == 0) {
            for (int cpu = 0; cpu < n_onln && listed < max_out; ++cpu) {
                out_cpus[listed++] = cpu;
            }
        }
    } else if (!out_cpus) {
        for (int cpu = 0; cpu < max_cpu; ++cpu) {
            if (!has_allowed || CPU_ISSET(cpu, &allowed)) listed++;
        }
        if (listed == 0) listed = n_onln;
    }
    int est_phys = (n_onln >= 2) ? ((n_onln + 1) / 2) : 1;
    if (out_phys_cores) *out_phys_cores = est_phys > 0 ? est_phys : 1;
    return listed;
#else
    long onln = sysconf(_SC_NPROCESSORS_ONLN);
    int n_onln = (onln > 0) ? (int)onln : 1;
    if (out_phys_cores) *out_phys_cores = n_onln;
    int listed = 0;
    if (out_cpus && max_out > 0) {
        int lim = n_onln < max_out ? n_onln : max_out;
        for (int i = 0; i < lim; ++i) out_cpus[i] = i;
        listed = lim;
    } else if (!out_cpus) {
        listed = n_onln;
    }
    return listed;
#endif
}

static void *pool_worker(void *arg) {
    tuff_worker_arg_t *warg = (tuff_worker_arg_t *)arg;
    tuff_cpool_t *p = warg->pool;
    const int tid = warg->tid;
#ifdef __linux__
    if (warg->cpu_id >= 0 && warg->cpu_id < CPU_SETSIZE) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(warg->cpu_id, &cpuset);
        (void)sched_setaffinity(0, sizeof(cpuset), &cpuset);
    }
#endif
    uint64_t local_gen = 0;
    long idle_since = now_ns();
    unsigned spins = 0;
    for (;;) {
        if (atomic_load_explicit(&p->quit, memory_order_acquire)) break;
        uint64_t g = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (g != local_gen) {
            local_gen = g;
            tuff_cdesc_t d = p->desc[g & 1u];
            d.fn(tid, d.nthreads, d.ctx);
            atomic_fetch_add_explicit(&p->done, 1, memory_order_acq_rel);
            idle_since = now_ns();
            spins = 0;
            continue;
        }
        _mm_pause();
        if ((++spins & 255u) != 0) continue;
        if (now_ns() - idle_since < p->spin_ns) continue;
        pthread_mutex_lock(&p->mu);
        atomic_fetch_add(&p->sleepers, 1);
        for (;;) {
            if (atomic_load(&p->quit) || atomic_load(&p->gen) != local_gen) {
                break;
            }
            pthread_cond_wait(&p->cv, &p->mu);
        }
        atomic_fetch_sub(&p->sleepers, 1);
        pthread_mutex_unlock(&p->mu);
        idle_since = now_ns();
        spins = 0;
    }
    return NULL;
}

tuff_cpool_t *tuff_cpool_create(int nthreads, int pin_affinity) {
    int cpus[1024];
    int phys_cores = 1;
    int n_cpu_ids = tuff_cpu_discover_topology(cpus, 1024, &phys_cores);

    if (nthreads <= 0) {
        nthreads = phys_cores <= 8 ? phys_cores : 8;
    }
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;

    tuff_cpool_t *p = (tuff_cpool_t *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    pthread_mutex_init(&p->mu, NULL);
    pthread_mutex_init(&p->run_mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    const char *e = getenv("TUFF_CPU_SPIN_US");
    long spin_us = (e && *e) ? atol(e) : 2000L;
    if (spin_us < 0) spin_us = 0;
    p->spin_ns = spin_us * 1000L;

    atomic_init(&p->gen, 0);
    atomic_init(&p->done, 0);
    atomic_init(&p->quit, 0);
    atomic_init(&p->sleepers, 0);

    p->nth = nthreads - 1;
    p->th = (pthread_t *)calloc((size_t)p->nth + 1, sizeof(pthread_t));
    if (!p->th) {
        pthread_mutex_destroy(&p->mu);
        pthread_mutex_destroy(&p->run_mu);
        pthread_cond_destroy(&p->cv);
        free(p);
        return NULL;
    }

    int started = 0;
    for (int i = 0; i < p->nth; ++i) {
        p->wargs[started].pool = p;
        p->wargs[started].tid = started + 1;
        p->wargs[started].cpu_id = (pin_affinity != 0 && n_cpu_ids > 0) ? cpus[(i + 1) % n_cpu_ids] : -1;
        if (pthread_create(&p->th[started], NULL, pool_worker, &p->wargs[started]) == 0) {
            started++;
        }
    }
    p->nth = started;
    return p;
}

void tuff_cpool_destroy(tuff_cpool_t *p) {
    if (!p) return;
    // Wait for an in-flight tuff_cpool_run() before tearing the workers down;
    // otherwise a concurrent master could spin forever on `done`.
    pthread_mutex_lock(&p->run_mu);
    atomic_store(&p->quit, 1);
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->nth; ++i) {
        pthread_join(p->th[i], NULL);
    }
    free(p->th);
    pthread_mutex_unlock(&p->run_mu);
    pthread_mutex_destroy(&p->mu);
    pthread_mutex_destroy(&p->run_mu);
    pthread_cond_destroy(&p->cv);
    free(p);
}

int tuff_cpool_threads(const tuff_cpool_t *p) {
    return p ? (p->nth + 1) : 0;
}

void tuff_cpool_run(tuff_cpool_t *p, tuff_cpool_fn fn, void *ctx) {
    if (!p || !fn) return;
    // PF11: serialize concurrent tuff_cpool_run() calls on the same pool.
    // A pool owns a single generation/descriptor slot pair and a single
    // done counter, so two masters would corrupt each other.  Calls on
    // *different* pools (e.g. tuff_prefill_moe's packing pool vs the qwen4
    // CPU-miss pool) remain fully concurrent: this mutex is per-pool.
    pthread_mutex_lock(&p->run_mu);
    if (p->nth <= 0) {
        fn(0, 1, ctx);
        pthread_mutex_unlock(&p->run_mu);
        return;
    }
    const int total = p->nth + 1;
    uint64_t next_gen = atomic_load_explicit(&p->gen, memory_order_relaxed) + 1;
    p->desc[next_gen & 1u].fn = fn;
    p->desc[next_gen & 1u].ctx = ctx;
    p->desc[next_gen & 1u].nthreads = total;
    atomic_store_explicit(&p->done, 0, memory_order_release);
    atomic_store_explicit(&p->gen, next_gen, memory_order_seq_cst);
    if (atomic_load(&p->sleepers) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
    fn(0, total, ctx);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < p->nth) {
        _mm_pause();
    }
    pthread_mutex_unlock(&p->run_mu);
}

void tuff_madvise_hugepage(void *addr, size_t len) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const uintptr_t hp_align = (uintptr_t)2u << 20;
    if (!addr || len < hp_align) return;

    const char *no_tuff_thp = getenv("TUFF_NO_THP");
    if (no_tuff_thp && *no_tuff_thp && strcmp(no_tuff_thp, "0") != 0) return;

    const char *no_ink_thp = getenv("INKLING2_NO_THP");
    if (no_ink_thp && *no_ink_thp && strcmp(no_ink_thp, "0") != 0) return;

    const uintptr_t raw_beg = (uintptr_t)addr;
    const uintptr_t raw_end = raw_beg + (uintptr_t)len;
    if (raw_end <= raw_beg) return;

    // Align inward to 2 MiB so VM_HUGEPAGE never straddles partial boundary pages.
    const uintptr_t aligned_beg = (raw_beg + hp_align - 1u) & ~(hp_align - 1u);
    const uintptr_t aligned_end = raw_end & ~(hp_align - 1u);
    if (aligned_end > aligned_beg && (aligned_end - aligned_beg) >= hp_align) {
        size_t aligned_len = (size_t)(aligned_end - aligned_beg);
        if (madvise((void *)aligned_beg, aligned_len, MADV_HUGEPAGE) != 0) {
            if (errno != EINVAL && errno != ENOTSUP) {
                fprintf(stderr, "[tuff] madvise(MADV_HUGEPAGE, %zu MiB) skipped: %s\n",
                        aligned_len >> 20, strerror(errno));
            }
        }
    }
#else
    (void)addr;
    (void)len;
#endif
}
