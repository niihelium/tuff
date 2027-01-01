#include "engine.hpp"
#include "vmm_arena.cuh"
#include "expert_cache.hpp"
#include "cpu_miss_pool.hpp"
#include "kernels_sm86_moe.cuh"
#include "kernels_sm86_dense.cuh"
#include "kernels_gdn_qsa.cuh"
#include "core/runtime/graph_doorbell.cuh"
#include "core/runtime/env_flags.hpp"
#include "suffix_drafter.hpp"
#include "draft_policy.hpp"
#include "iq_host_dequant.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <pthread.h>
#include <sched.h>

namespace leanlab {

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Opt4 host affinity map. CpuMissPool workers are pinned by CpuMissPool to
// kPhysCores[1..7] = {2,4,6,8,10,12,14} (physical cores 1..7); its worker 0 is
// the calling/main thread (physical core 0). Legacy PLE CPU 15 is the SMT sibling
// of busy miss worker CPU 14, so TUFF_OPT4_AFF moves PLE to CPU 1 (SMT sibling of
// main CPU 0, which is blocked waiting on PLE at layer 0) and pins main to CPU 0.
static constexpr int kOpt4MainCpu   = 0;
static constexpr int kOpt4PleCpu    = 1;
static constexpr int kLegacyPleCpu  = 15;

static inline void pin_current_thread_to_cpu(int cpu) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

static inline float fp16_to_f32(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Host dequant for token_embd (BF16/F16/F32) and PLE ngram-Q8_0 (Q8_0/BF16/F16/F32)
static void host_dequant_row(const uint8_t *base, uint32_t qt, int n, int64_t row, float *out) {
    size_t rb = q4_ggml_row_bytes(qt, n);
    const uint8_t *p = base + (size_t)row * rb;
    if (qt == QT_BF16) {
        const uint16_t *b = (const uint16_t *)p;
        for (int i = 0; i < n; ++i) out[i] = bf16_to_f32(b[i]);
    } else if (qt == QT_F16) {
        const uint16_t *h = (const uint16_t *)p;
        for (int i = 0; i < n; ++i) out[i] = fp16_to_f32(h[i]);
    } else if (qt == QT_F32) {
        memcpy(out, p, (size_t)n * 4);
    } else if (qt == QT_Q8_0) {
        int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            uint16_t dh;
            memcpy(&dh, p + b * 34, 2);
            float d = fp16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(p + b * 34 + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)qs[j];
        }
    } else if (qt == QT_IQ4_NL) {
        dequant_iq4_nl_row(base, n, row, out);
    } else if (qt == QT_IQ3_S) {
        dequant_iq3_s_row(base, n, row, out);
    } else if (qt == QT_IQ4_XS) {
        dequant_iq4_xs_row(base, n, row, out);
    } else {
        memset(out, 0, (size_t)n * 4);
    }
}

struct MmapFile {
    uint8_t *ptr  = nullptr;
    size_t   size = 0;
    bool     pinned = false;
    bool open_ro(const char *path, bool hugepage = false, bool willneed = false) {
        int fd = ::open(path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[leanlab] open failed: %s\n", path);
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return false; }
        size = (size_t)st.st_size;
        void *m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) { fprintf(stderr, "[leanlab] mmap failed: %s\n", path); return false; }
        ptr = (uint8_t *)m;
        if (hugepage) madvise(ptr, size, MADV_HUGEPAGE);
        if (willneed) madvise(ptr, size, MADV_WILLNEED);
        return true;
    }
    // Swap the mapping for a page-locked copy in anonymous memory. On failure the file mapping stays in use.
    bool pin_copy(const char *path, CpuMissPool &pool) {
        size_t avail_kb = 0;
        if (FILE *f = fopen("/proc/meminfo", "r")) {
            char line[128];
            while (fgets(line, sizeof(line), f) && sscanf(line, "MemAvailable: %zu", &avail_kb) != 1) {}
            fclose(f);
        }
        constexpr size_t HEADROOM = 8ULL << 30, STEP = 16ULL << 20;
        auto fail = [&](const char *why) {
            fprintf(stderr, "[leanlab] WARNING: %s not pinned (%s; %.1f GiB available), using mmap\n",
                    path, why, (double)avail_kb / (1 << 20));
            return false;
        };
        if (avail_kb * 1024 < size + HEADROOM) return fail("needs its size + 8 GiB of free RAM");
        const double t0 = now_ms();
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) return fail("open failed");
        void *m = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) { ::close(fd); return fail("out of memory"); }
        madvise(m, size, MADV_HUGEPAGE);
        std::atomic<bool> ok{true};
        pool.parallel_for((int)((size + STEP - 1) / STEP), [&](int i) {
            const size_t off = (size_t)i * STEP, end = std::min(size, off + STEP);
            for (size_t o = off; o < end && ok;) {
                const ssize_t r = pread(fd, (uint8_t *)m + o, end - o, (off_t)o);
                if (r > 0) o += (size_t)r;
                else if (r == 0 || errno != EINTR) ok = false;
            }
            // Cached file pages would now be a second copy, pushing experts_cpu.q4p out of RAM.
            posix_fadvise(fd, (off_t)off, (off_t)(end - off), POSIX_FADV_DONTNEED);
        });
        ::close(fd);
        const double t1 = now_ms();
        if (!ok || cudaHostRegister(m, size, cudaHostRegisterPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            munmap(m, size);
            return fail(ok ? "cudaHostRegister failed" : "read failed");
        }
        munmap(ptr, size);
        ptr = (uint8_t *)m;
        pinned = true;
        fprintf(stderr, "[leanlab] %s pinned: %.1f GiB in %.0f ms (read %.0f + register %.0f)\n",
                path, (double)size / (1ULL << 30), now_ms() - t0, t1 - t0, now_ms() - t1);
        return true;
    }
    void close() {
        if (pinned) { cudaHostUnregister(ptr); pinned = false; }
        if (ptr) { munmap(ptr, size); ptr = nullptr; size = 0; }
    }
    ~MmapFile() { close(); }
};

// Per-token prefill state that outlives one layer step (chunk scratch or a super-chunk slice).
struct PfRows {
    float *res_hc, *block_out, *inject;
    MoeQ81Block *moe_xq8;
    DFlash2Drafter::Taps taps{}; // DFlash-2 context rows, when wanted
};

struct LayerWeights {
    bool is_attn = false;
    bool is_ple  = false;
    int  gdn_idx = -1;
    int  attn_idx = -1;

    DevTensor hc_attn_norm{}, hc_attn_down{}, hc_attn_up{};
    DevTensor hc_ffn_norm{},  hc_ffn_down{},  hc_ffn_up{};

    DevTensor ple_key{}, ple_value{}, ple_norm_k{}, ple_norm_q{}, ple_norm_c{}, ple_conv1d{};

    DevTensor attn_q{}, attn_k{}, attn_v{}, attn_output{}, attn_q_norm{}, attn_k_norm{};
    DevTensor ix_q_proj{}, ix_k_proj{}, ix_q_norm{}, ix_k_norm{};

    DevTensor attn_qkv_gate{}, ssm_beta_alpha{}, ssm_conv1d{}, ssm_a{}, ssm_dt_bias{}, ssm_norm{}, ssm_out{};

    DevTensor ffn_gate_inp{}, ffn_gate_inp_shexp{};
    DevTensor ffn_gate_shexp{}, ffn_up_shexp{}, ffn_down_shexp{};

    // MTP blk.40 extras
    DevTensor nextn_enorm{}, nextn_hnorm{}, nextn_eh_proj{};
    DevTensor nextn_hc_head_norm{}, nextn_hc_head_down{}, nextn_hc_head_up{};
};

// Temporary per-prefill chunk scratch (allocated from the VRAM reserve region and
// freed at the end of prefill() so decode keeps all ExpertCache slots).
struct PfScratch {
    int cap = 0;
    // Device buffers
    float *d_res_hc = nullptr, *d_xn = nullptr, *d_hc_gate = nullptr;
    float *d_lo_inj = nullptr, *d_lo_packed = nullptr, *d_inject = nullptr;
    float *d_cur = nullptr, *d_block_out = nullptr, *d_miss_buf = nullptr;
    DenseQ81Block *d_xq8 = nullptr;
    float *d_qfull = nullptr, *d_kcur = nullptr, *d_vcur = nullptr;
    float *d_q = nullptr, *d_gate = nullptr, *d_attn_pre = nullptr;
    float *d_ix_q = nullptr, *d_ix_scores = nullptr;
    int   *d_ix_ids = nullptr;
    float *d_qkvz = nullptr, *d_ba = nullptr, *d_qkv_conv = nullptr, *d_out_v = nullptr;
    DenseQ8KBlock *d_cur_q8k = nullptr;
    float *d_r_logits = nullptr;
    int   *d_top_idx = nullptr;
    float *d_top_w = nullptr;
    float *d_sg = nullptr, *d_su = nullptr, *d_sd = nullptr, *d_sdot = nullptr;
    float *d_mtp_eh_in = nullptr, *d_mtp_res_hc = nullptr;
    DenseQ81Block *d_mtp_xq8 = nullptr;
    MoeQ81Block *d_moe_xq8 = nullptr;
    float *d_moe_act = nullptr;
    MoeQ81Block *d_moe_aq8 = nullptr;
    uint8_t *d_meta = nullptr;   // packed MoE hit metadata (ptrs, tasks, pairs)
    // Host pinned buffers
    float *h_emb = nullptr, *h_cur = nullptr, *h_ple_emb = nullptr, *h_miss_out = nullptr;
    DenseQ8KBlock *h_cur_q8k = nullptr;
    int   *h_top_idx = nullptr;
    float *h_top_w = nullptr;
    // Packed pinned metadata: tasks, pairs, pointers, hit maps
    uint8_t *h_meta = nullptr;
    uint8_t *h_meta_up = nullptr; // H2D staging for d_meta, carved from h_meta
    int   *h_task_ex = nullptr, *h_task_off = nullptr, *h_task_nt = nullptr;
    int   *h_pair_tok = nullptr;
    float *h_pair_w = nullptr;
    int   *h_pair_slot = nullptr;
    int   *h_hit_map = nullptr, *h_hit_nt = nullptr, *h_hit_off = nullptr, *h_hit_fill = nullptr;
    const uint8_t **h_gu_ptrs = nullptr, **h_dn_ptrs = nullptr;
    int   *h_uniq_ex = nullptr, *h_uniq_seen = nullptr;
    float *h_uniq_w = nullptr;
    cudaEvent_t ev_router = nullptr;

    static bool dev_alloc(void **p, size_t bytes) {
        if (bytes == 0) { *p = nullptr; return true; }
        return cudaMalloc(p, bytes) == cudaSuccess;
    }
    static bool host_alloc(void **p, size_t bytes) {
        if (bytes == 0) { *p = nullptr; return true; }
        return cudaMallocHost(p, bytes) == cudaSuccess;
    }

    // With `measure` set, allocates nothing and adds up an upper bound of the device bytes alloc() takes.
    bool alloc(int cap_tokens, int max_ctx, size_t *measure = nullptr) {
        free_all();
        const size_t c = static_cast<size_t>(cap_tokens);
        const size_t max_pairs = c * Q4_K_USED;
        const size_t max_tasks = max_pairs / Q4_PF_MOE_TILE + Q4_N_EXPERTS + 8;
        const int max_blocks = (max_ctx + Q4_IDX_BLOCK - 1) / Q4_IDX_BLOCK;
        const size_t ix_stride = static_cast<size_t>(std::max(Q4_IDX_DIM, max_blocks));
        bool ok = true;
        constexpr size_t PAGE = 2ULL << 20; // the driver backs cudaMalloc with 2 MiB pages
#define PF_DALLOC(field, bytes) \
        do { void *_p = nullptr; \
             if (measure) *measure += ((bytes) + PAGE - 1) / PAGE * PAGE; else ok = ok && dev_alloc(&_p, (bytes)); \
             field = reinterpret_cast<decltype(field)>(_p); } while (0)
#define PF_HALLOC(field, bytes) \
        do { void *_p = nullptr; ok = ok && host_alloc(&_p, (bytes)); field = reinterpret_cast<decltype(field)>(_p); } while (0)
        PF_DALLOC(d_res_hc, c * Q4_HC_DIM * sizeof(float));
        PF_DALLOC(d_xn, c * Q4_HC_DIM * sizeof(float));
        PF_DALLOC(d_hc_gate, c * Q4_HC_DIM * sizeof(float));
        PF_DALLOC(d_lo_inj, c * 512 * sizeof(float));
        PF_DALLOC(d_lo_packed, c * Q4_HC_LOWRANK * sizeof(float));
        PF_DALLOC(d_inject, c * 16 * sizeof(float));
        PF_DALLOC(d_cur, c * Q4_N_EMBD * sizeof(float));
        PF_DALLOC(d_block_out, c * Q4_N_EMBD * sizeof(float));
        PF_DALLOC(d_miss_buf, c * Q4_N_EMBD * sizeof(float));
        PF_DALLOC(d_xq8, c * (Q4_HC_DIM / 32) * sizeof(DenseQ81Block));
        PF_DALLOC(d_qfull, c * (2 * Q4_N_HEADS * Q4_HEAD_DIM) * sizeof(float));
        PF_DALLOC(d_kcur, c * Q4_KV_DIM * sizeof(float));
        PF_DALLOC(d_vcur, c * Q4_KV_DIM * sizeof(float));
        PF_DALLOC(d_q, c * (Q4_N_HEADS * Q4_HEAD_DIM) * sizeof(float));
        PF_DALLOC(d_gate, c * (Q4_N_HEADS * Q4_HEAD_DIM) * sizeof(float));
        PF_DALLOC(d_attn_pre, c * (Q4_N_HEADS * Q4_HEAD_DIM) * sizeof(float));
        PF_DALLOC(d_ix_q, c * (Q4_IDX_HEADS * Q4_IDX_DIM) * sizeof(float));
        PF_DALLOC(d_ix_scores, c * ix_stride * sizeof(float));
        PF_DALLOC(d_ix_ids, c * Q4_QSA_ID_STRIDE * sizeof(int));
        PF_DALLOC(d_qkvz, c * 12288 * sizeof(float));
        PF_DALLOC(d_ba, c * 64 * sizeof(float));
        PF_DALLOC(d_qkv_conv, c * Q4_SSM_CONV_CH * sizeof(float));
        PF_DALLOC(d_out_v, c * Q4_SSM_Z_DIM * sizeof(float));
        PF_DALLOC(d_cur_q8k, c * (Q4_N_EMBD / 256) * sizeof(DenseQ8KBlock));
        PF_DALLOC(d_r_logits, c * Q4_N_EXPERTS * sizeof(float));
        PF_DALLOC(d_top_idx, c * Q4_K_USED * sizeof(int));
        PF_DALLOC(d_top_w, c * Q4_K_USED * sizeof(float));
        PF_DALLOC(d_sg, c * Q4_INTER * sizeof(float));
        PF_DALLOC(d_su, c * Q4_INTER * sizeof(float));
        PF_DALLOC(d_sd, c * Q4_N_EMBD * sizeof(float));
        PF_DALLOC(d_sdot, c * 4 * sizeof(float));
        PF_DALLOC(d_mtp_eh_in, c * Q4_HC * 2 * Q4_N_EMBD * sizeof(float));
        PF_DALLOC(d_mtp_res_hc, c * Q4_HC_DIM * sizeof(float));
        PF_DALLOC(d_mtp_xq8, c * Q4_HC * (2 * Q4_N_EMBD / 32) * sizeof(DenseQ81Block));
        PF_DALLOC(d_moe_xq8, c * (Q4_N_EMBD / 32) * sizeof(MoeQ81Block));
        PF_DALLOC(d_moe_act, c * Q4_K_USED * Q4_INTER * sizeof(float));
        PF_DALLOC(d_moe_aq8, c * Q4_K_USED * (Q4_INTER / 32) * sizeof(MoeQ81Block));
        // 2 pointer arrays, 3 task arrays, 2 pair arrays; 8 B padding each.
        const size_t up_bytes = 2 * Q4_N_EXPERTS * sizeof(uint8_t *) + max_tasks * 3 * sizeof(int)
                              + max_pairs * (sizeof(int) + sizeof(float)) + 7 * 8;
        PF_DALLOC(d_meta, up_bytes);
        if (measure) return true;

        PF_HALLOC(h_emb, c * Q4_N_EMBD * sizeof(float));
        PF_HALLOC(h_cur, c * Q4_N_EMBD * sizeof(float));
        PF_HALLOC(h_cur_q8k, c * (Q4_N_EMBD / 256) * sizeof(DenseQ8KBlock));
        PF_HALLOC(h_ple_emb, c * Q4_PLE_DIM * sizeof(float));
        PF_HALLOC(h_miss_out, c * Q4_N_EMBD * sizeof(float));
        PF_HALLOC(h_top_idx, c * Q4_K_USED * sizeof(int));
        PF_HALLOC(h_top_w, c * Q4_K_USED * sizeof(float));
        size_t meta_bytes = max_tasks * 3 * sizeof(int)
                          + max_pairs * sizeof(int) + max_pairs * sizeof(float)
                          + max_pairs * sizeof(int)
                          + 6 * Q4_N_EXPERTS * sizeof(int)
                          + 2 * Q4_N_EXPERTS * sizeof(uint8_t *)
                          + Q4_N_EXPERTS * sizeof(float)
                          + up_bytes + 16 * 16; // + carve rounding (16 segments * 16B)
        PF_HALLOC(h_meta, meta_bytes);
        if (ok && h_meta) {
            size_t off = 0;
            auto carve = [&](size_t bytes) -> void * {
                void *p = h_meta + off;
                off += (bytes + 15) & ~static_cast<size_t>(15);
                return p;
            };
            h_task_ex = reinterpret_cast<int *>(carve(max_tasks * sizeof(int)));
            h_task_off = reinterpret_cast<int *>(carve(max_tasks * sizeof(int)));
            h_task_nt = reinterpret_cast<int *>(carve(max_tasks * sizeof(int)));
            h_pair_tok = reinterpret_cast<int *>(carve(max_pairs * sizeof(int)));
            h_pair_w = reinterpret_cast<float *>(carve(max_pairs * sizeof(float)));
            h_pair_slot = reinterpret_cast<int *>(carve(max_pairs * sizeof(int)));
            h_hit_map = reinterpret_cast<int *>(carve(Q4_N_EXPERTS * sizeof(int)));
            h_hit_nt = reinterpret_cast<int *>(carve(Q4_N_EXPERTS * sizeof(int)));
            h_hit_off = reinterpret_cast<int *>(carve(Q4_N_EXPERTS * sizeof(int)));
            h_hit_fill = reinterpret_cast<int *>(carve(Q4_N_EXPERTS * sizeof(int)));
            h_uniq_ex = reinterpret_cast<int *>(carve(Q4_N_EXPERTS * sizeof(int)));
            h_uniq_seen = reinterpret_cast<int *>(carve(Q4_N_EXPERTS * sizeof(int)));
            h_uniq_w = reinterpret_cast<float *>(carve(Q4_N_EXPERTS * sizeof(float)));
            h_gu_ptrs = reinterpret_cast<const uint8_t **>(carve(Q4_N_EXPERTS * sizeof(uint8_t *)));
            h_dn_ptrs = reinterpret_cast<const uint8_t **>(carve(Q4_N_EXPERTS * sizeof(uint8_t *)));
            h_meta_up = reinterpret_cast<uint8_t *>(carve(up_bytes));
            if (off > meta_bytes) ok = false;
        }
        if (ok) ok = (cudaEventCreateWithFlags(&ev_router, cudaEventDisableTiming) == cudaSuccess);
#undef PF_DALLOC
#undef PF_HALLOC
        if (!ok) {
            (void)cudaGetLastError();
            free_all();
            return false;
        }
        cap = cap_tokens;
        return true;
    }

    void free_all() {
        cudaFree(d_res_hc); d_res_hc = nullptr;
        cudaFree(d_xn); d_xn = nullptr;
        cudaFree(d_hc_gate); d_hc_gate = nullptr;
        cudaFree(d_lo_inj); d_lo_inj = nullptr;
        cudaFree(d_lo_packed); d_lo_packed = nullptr;
        cudaFree(d_inject); d_inject = nullptr;
        cudaFree(d_cur); d_cur = nullptr;
        cudaFree(d_block_out); d_block_out = nullptr;
        cudaFree(d_miss_buf); d_miss_buf = nullptr;
        cudaFree(d_xq8); d_xq8 = nullptr;
        cudaFree(d_qfull); d_qfull = nullptr;
        cudaFree(d_kcur); d_kcur = nullptr;
        cudaFree(d_vcur); d_vcur = nullptr;
        cudaFree(d_q); d_q = nullptr;
        cudaFree(d_gate); d_gate = nullptr;
        cudaFree(d_attn_pre); d_attn_pre = nullptr;
        cudaFree(d_ix_q); d_ix_q = nullptr;
        cudaFree(d_ix_scores); d_ix_scores = nullptr;
        cudaFree(d_ix_ids); d_ix_ids = nullptr;
        cudaFree(d_qkvz); d_qkvz = nullptr;
        cudaFree(d_ba); d_ba = nullptr;
        cudaFree(d_qkv_conv); d_qkv_conv = nullptr;
        cudaFree(d_out_v); d_out_v = nullptr;
        cudaFree(d_cur_q8k); d_cur_q8k = nullptr;
        cudaFree(d_r_logits); d_r_logits = nullptr;
        cudaFree(d_top_idx); d_top_idx = nullptr;
        cudaFree(d_top_w); d_top_w = nullptr;
        cudaFree(d_sg); d_sg = nullptr;
        cudaFree(d_su); d_su = nullptr;
        cudaFree(d_sd); d_sd = nullptr;
        cudaFree(d_sdot); d_sdot = nullptr;
        cudaFree(d_mtp_eh_in); d_mtp_eh_in = nullptr;
        cudaFree(d_mtp_res_hc); d_mtp_res_hc = nullptr;
        cudaFree(d_mtp_xq8); d_mtp_xq8 = nullptr;
        cudaFree(d_moe_xq8); d_moe_xq8 = nullptr;
        cudaFree(d_moe_act); d_moe_act = nullptr;
        cudaFree(d_moe_aq8); d_moe_aq8 = nullptr;
        cudaFree(d_meta); d_meta = nullptr;
        auto hfree = [](auto *&p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        hfree(h_emb); hfree(h_cur); hfree(h_cur_q8k); hfree(h_ple_emb);
        hfree(h_miss_out); hfree(h_top_idx); hfree(h_top_w); hfree(h_meta);
        h_task_ex = nullptr; h_task_off = nullptr; h_task_nt = nullptr;
        h_pair_tok = nullptr; h_pair_w = nullptr; h_pair_slot = nullptr;
        h_hit_map = nullptr; h_hit_nt = nullptr; h_hit_off = nullptr; h_hit_fill = nullptr;
        h_gu_ptrs = nullptr; h_dn_ptrs = nullptr;
        h_uniq_ex = nullptr; h_uniq_seen = nullptr; h_uniq_w = nullptr;
        h_meta_up = nullptr;
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        cap = 0;
    }
    ~PfScratch() { free_all(); }
    PfScratch() = default;
    PfScratch(const PfScratch &) = delete;
    PfScratch &operator=(const PfScratch &) = delete;
};

struct LeanLabEngine::Impl : runtime::StreamContext {
    EngineConfig cfg{};
    DenseHeader dense_hdr{};
    ExpertsGPUHeader expg_hdr{};

    MmapFile f_dense, f_expg, f_shard1, f_ple;
    uint8_t *d_dense_slab = nullptr;
    size_t   dense_bytes  = 0;

    std::unordered_map<std::string, DevTensor> tensors;
    LayerWeights layers[Q4_TOTAL_LAYERS];
    DevTensor out_hc_norm{}, out_hc_down{}, out_hc_up{}, out_weight{};

    ExpertCache cache;
    CpuMissPool cpu_pool;

    // Whole-model verify CUDA Graph + mapped zero-copy doorbell mailbox (Phase 1.5 / 1.7)
    struct alignas(64) VerifyMailbox {
        volatile int   pos0;
        volatile int   abort_flag;
        volatile int   ready_layer;
        volatile int   hits_go;
        volatile int   miss_go;
        volatile int   done_flag;
        int            n_uniq;
        int            n_miss;
        int            n_pcie;
        volatile int   mtp_pos;
        int            mtp_tok;
        float          mtp_margin;
        float          mtp_emb[Q4_N_EMBD];
        float          emb[Q4_MAX_VERIFY_T * Q4_N_EMBD];
        float          ple_emb[Q4_MAX_VERIFY_T * Q4_PLE_DIM];
        int            top_idx[Q4_MAX_VERIFY_T * Q4_K_USED];
        float          top_w[Q4_MAX_VERIFY_T * Q4_K_USED];
        float          cur[Q4_MAX_VERIFY_T * Q4_N_EMBD];
        DenseQ8KBlock  cur_q8k[Q4_MAX_VERIFY_T * (Q4_N_EMBD / 256)];
        float          miss_out[Q4_MAX_VERIFY_T * Q4_N_EMBD];
        const uint8_t *gu_ptrs[Q4_MAX_VERIFY_T * Q4_K_USED];
        const uint8_t *dn_ptrs[Q4_MAX_VERIFY_T * Q4_K_USED];
        uint32_t       tok_mask[Q4_MAX_VERIFY_T * Q4_K_USED];
        float          tok_w[Q4_MAX_VERIFY_T * Q4_K_USED * Q4_MAX_VERIFY_T];
        const uint8_t *pcie_gu_ptrs[PCIE_SLOTS];
        const uint8_t *pcie_dn_ptrs[PCIE_SLOTS];
        uint32_t       pcie_tok_mask[PCIE_SLOTS];
        float          pcie_tok_w[PCIE_SLOTS * Q4_MAX_VERIFY_T];
        int            argmax[Q4_MAX_VERIFY_T];
    };
    VerifyMailbox  *h_mb = nullptr;
    VerifyMailbox  *d_mb = nullptr;
    // Two graph slots per T: head-in-graph (greedy argmax) and no-head (prefill chunks / sampled logits).
    runtime::GraphHandle g_verify_head[Q4_MAX_VERIFY_T + 1]{};
    runtime::GraphHandle g_verify_nohead[Q4_MAX_VERIFY_T + 1]{};
    bool            g_verify_head_warm[Q4_MAX_VERIFY_T + 1]{};
    bool            g_verify_nohead_warm[Q4_MAX_VERIFY_T + 1]{};
    bool            g_verify_head_fail[Q4_MAX_VERIFY_T + 1]{};
    bool            g_verify_nohead_fail[Q4_MAX_VERIFY_T + 1]{};
    bool            layer_needs_q80[Q4_N_LAYERS]{};

    // Graphed MTP blk.40 state (requires cache.mtp_pinned())
    runtime::GraphHandle g_mtp_draft{};
    bool            g_mtp_warm  = false;
    bool            g_mtp_fail  = false;
    int             g_mtp_vocab = -1;
    float          *d_mtp_in_res   = nullptr;
    const uint8_t **d_mtp_gu_ptrs  = nullptr;
    const uint8_t **d_mtp_dn_ptrs  = nullptr;
    uint32_t       *d_mtp_tok_mask = nullptr;
    int            *d_mtp_n_uniq   = nullptr;

    // Optional PCIe miss scratch slots (allocated only when cfg.pcie_miss_min > 0)
    static constexpr size_t PCIE_STAGE_BYTES = 2ULL << 20;
    uint8_t    *d_pcie_scratch[PCIE_SLOTS]{};
    uint8_t    *h_pcie_stage[PCIE_SLOTS]{};

    // DFlash-2 drafter (--draft-model), its committed-row taps of one verify window or prefill chunk
    std::unique_ptr<DFlash2Drafter> dflash;
    void *d_taps = nullptr;
    DFlash2Drafter::Taps verify_taps() const { return DFlash2Drafter::Taps::at(d_taps, Q4_MAX_VERIFY_T); }
    void tap(int il, const float *cur, int T, const DFlash2Drafter::Taps &out) {
        const int i = DFlash2Drafter::tap_index(il);
        if (dflash && out.q && i >= 0) DFlash2Drafter::tap(cur, i, T, out, stream);
    }

    // Suffix lookup + adaptive DraftPolicy
    SuffixDrafter suffix_drafter{3, 32, 1u << 17};
    DraftPolicy   policy{Q4_MAX_VERIFY_T, 0.02};
    bool          pending_is_lookup = false;
    int           pending_match_len = 0;
    float         pending_margins[Q4_MTP_MAX_T]{};
    double        pending_draft_ms = 0.0;
    bool          mtp_catchup_on = false; // TUFF_MTP_CATCHUP
    int           mtp_cells = 0;     // MTP K/V cells [0, mtp_cells) written from verified hidden states
    int           mtp_gap_cells = 0; // cells below a draft position left unwritten or drafted-state only (0 with catch-up)
    void note_mtp_write(int pos0, int n) {
        mtp_gap_cells += std::max(0, pos0 - mtp_cells);
        mtp_cells = pos0 + n;
    }
    bool          verify_failed = false; // sticky until reset()/prefill()
    bool          cache_touch = true;    // false while precapturing: keep LFRU counters untouched

    // Per-(il, T) CUDA graphs for GDN pre-router (!L.is_attn) and shared expert (all trunk layers)
    runtime::GraphHandle g_pre[Q4_N_LAYERS][Q4_MAX_VERIFY_T + 1]{};
    runtime::GraphHandle g_shexp[Q4_N_LAYERS][Q4_MAX_VERIFY_T + 1]{};
    bool            g_pre_warm[Q4_N_LAYERS][Q4_MAX_VERIFY_T + 1]{};
    bool            g_shexp_warm[Q4_N_LAYERS][Q4_MAX_VERIFY_T + 1]{};
    bool            g_pre_fail[Q4_N_LAYERS][Q4_MAX_VERIFY_T + 1]{};
    bool            g_shexp_fail[Q4_N_LAYERS][Q4_MAX_VERIFY_T + 1]{};

    template <typename Fn>
    void launch_or_capture(runtime::GraphHandle &exec, bool &warm, bool &fail, Fn &&fn) {
        runtime::GraphHandle::launch_or_capture(
            exec, warm, fail, stream, cfg.use_graph, std::forward<Fn>(fn));
    }

    // Persistent GDN state (30 layers — NEVER copied during verify!)
    static constexpr int N_GDN  = 30;
    static constexpr int N_ATTN = 11; // 10 trunk + MTP blk.40
    float *d_conv_states[N_GDN]{};
    float *d_ssm_states[N_GDN]{};
    float *d_tmp_conv = nullptr; // 1-layer reusable verify scratch (96 KiB)
    float *d_tmp_ssm  = nullptr; // 1-layer reusable verify scratch (2 MiB)

    // Tiny 0-copy GDN verify tape (~10 MiB total across 30 layers!)
    float *d_tape_qkvz[N_GDN]{};
    float *d_tape_qkv_conv[N_GDN]{};
    float *d_tape_ba[N_GDN]{};
    GdnCommitLayerDesc *d_gdn_commit_descs = nullptr;

    // PLE conv history + per-step verify checkpoints (exact rollback for partial accept!)
    float *d_ple_hist = nullptr;
    float *d_ple_ckpt = nullptr;
    float *d_ple_hist_step[Q4_MAX_VERIFY_T]{};
    int    last_verify_T = 0;
    float *d_ple_emb = nullptr, *d_ple_key = nullptr, *d_ple_val = nullptr;
    float *d_ple_gated = nullptr, *d_ple_norm_conv = nullptr;

    // Elastic VMM KV caches (10 trunk + MTP)
    VmmBuffer vmm_k[N_ATTN], vmm_v[N_ATTN];
    VmmBuffer vmm_ix_pooled[N_ATTN];
    float *ix_pooled_ptr(int i) const { return reinterpret_cast<float *>(vmm_ix_pooled[i].ptr()); }
    float *d_ix_raw_tail[N_ATTN]{};
    float *d_ix_q = nullptr, *d_ix_scores = nullptr;
    int   *d_ix_ids = nullptr;

    // Shared GPU scratch buffers sized for Q4_MAX_VERIFY_T = 4
    float *d_emb = nullptr;
    float *d_res_hc = nullptr;      // [T * 8192]
    float *d_mtp_res_hc = nullptr;  // [8192]
    float *d_mtp_eh_in = nullptr;   // [4 * 4096]
    // Dedicated batched MTP warm-up scratch (T <= Q4_MAX_VERIFY_T tokens)
    float *d_mtp_warm_eh_in = nullptr;  // [T, Q4_HC, 2 * Q4_N_EMBD]
    float *d_mtp_warm_res_hc = nullptr; // [T, Q4_HC_DIM]
    DenseQ81Block *d_mtp_warm_xq8 = nullptr; // [T * Q4_HC * (2 * Q4_N_EMBD / 32)]
    float *d_cur = nullptr;         // [T * 2048]
    float *d_block_out = nullptr;   // [T * 2048]
    float *d_xn = nullptr;          // [T * 8192]
    float *d_lo_inj = nullptr;      // [T * 512]
    float *d_lo_packed = nullptr;   // [T * 256]
    float *d_hc_gate = nullptr;     // [T * 8192]
    float *d_inject = nullptr;      // [T * 16]
    float *d_qfull = nullptr, *d_kcur = nullptr, *d_vcur = nullptr;
    float *d_q = nullptr, *d_gate = nullptr, *d_attn_pre = nullptr;
    float *d_qkvz = nullptr, *d_ba = nullptr, *d_qkv_conv = nullptr, *d_out_v = nullptr;
    float *d_r_logits = nullptr;
    int   *d_top_idx = nullptr;
    float *d_top_w = nullptr;
    float *d_sg = nullptr, *d_su = nullptr, *d_sd = nullptr, *d_sdot = nullptr;
    float *d_miss_buf = nullptr;
    float *d_logits = nullptr, *d_blk_val = nullptr, *d_blk_val2 = nullptr, *d_margin = nullptr;
    size_t d_logits_floats = 0;
    int   *d_blk_idx = nullptr, *d_best_tok = nullptr;
    float *h_margin = nullptr;

    DenseQ81Block *d_xq8 = nullptr;
    DenseQ8KBlock *d_cur_q8k = nullptr;
    MoeQ81Block   *d_moe_xq8 = nullptr;
    MoeQ81Block   *d_moe_aq8 = nullptr;
    float         *d_moe_act = nullptr;
    const uint8_t **d_gu_ptrs = nullptr;
    const uint8_t **d_dn_ptrs = nullptr;
    uint32_t      *d_tok_mask = nullptr;
    float         *d_tok_w = nullptr;

    // Pinned host buffers
    float   *h_emb = nullptr, *h_ple_emb = nullptr, *h_cur = nullptr, *h_miss_out = nullptr;
    static constexpr int MTP_WARM_SLOTS = 2;
    float   *h_mtp_stage[MTP_WARM_SLOTS]{};
    cudaEvent_t ev_mtp_stage[MTP_WARM_SLOTS]{};
    bool     mtp_stage_pending[MTP_WARM_SLOTS]{};
    int      mtp_stage_slot = 0;
    int     *h_top_idx = nullptr, *h_argmax = nullptr;
    float   *h_top_w = nullptr;
    const uint8_t **h_gu_ptrs = nullptr, **h_dn_ptrs = nullptr;
    uint32_t *h_tok_mask = nullptr;
    float    *h_tok_w = nullptr;
    int32_t *tok_hist = nullptr;

    // Per-phase profiler accumulators (active only when cfg.prof)
    double prof_ple_ms = 0, prof_rw_ms = 0, prof_cpu_ms = 0, prof_gpu_sub_ms = 0, prof_commit_ms = 0;
    double prof_gpu_pre_ms = 0, prof_gpu_moe_ms = 0, prof_gpu_head_ms = 0;
    cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr, ev_t2 = nullptr, ev_t3 = nullptr;
    int    prof_calls = 0;
    // Single packed H2D dispatch struct (cuts 4 H2D memcpy calls/layer -> 1!)
    struct HitDispatch {
        const uint8_t *gu_ptrs[Q4_MAX_VERIFY_T * Q4_K_USED];
        const uint8_t *dn_ptrs[Q4_MAX_VERIFY_T * Q4_K_USED];
        uint32_t       tok_mask[Q4_MAX_VERIFY_T * Q4_K_USED];
        float          tok_w[Q4_MAX_VERIFY_T * Q4_K_USED * Q4_MAX_VERIFY_T];
    };
    HitDispatch *h_disp = nullptr;
    uint8_t     *d_disp = nullptr;
    // Persistent pinned PLE background thread (core 15, zero interference with CpuMissPool!)
    std::thread             ple_thr;
    std::mutex              ple_mtx;
    std::condition_variable ple_cv, ple_done_cv;
    bool                    ple_quit = false, ple_busy = false;
    const int32_t          *ple_req_toks = nullptr;
    int                     ple_req_pos0 = 0, ple_req_T = 0;
    float                  *ple_req_out = nullptr;

    void start_ple_thread() {
        const bool opt4_aff = runtime::env_on(runtime::kEnvOpt4Aff, true);
        ple_thr = std::thread([this, opt4_aff]() {
            pin_current_thread_to_cpu(opt4_aff ? kOpt4PleCpu : kLegacyPleCpu);
            for (;;) {
                const int32_t *toks = nullptr; int p0 = 0, T = 0;
                {
                    std::unique_lock<std::mutex> lk(ple_mtx);
                    ple_cv.wait(lk, [&]{ return ple_quit || ple_busy; });
                    if (ple_quit) return;
                    toks = ple_req_toks; p0 = ple_req_pos0; T = ple_req_T;
                }
                float *out = ple_req_out ? ple_req_out : h_ple_emb;
                for (int t = 0; t < T; ++t) {
                    compute_ple_host(toks[t], p0 + t, out + t * Q4_PLE_DIM);
                }
                {
                    std::lock_guard<std::mutex> lk(ple_mtx);
                    ple_busy = false;
                }
                ple_done_cv.notify_one();
            }
        });
    }
    void stop_ple_thread() {
        if (!ple_thr.joinable()) return;
        { std::lock_guard<std::mutex> lk(ple_mtx); ple_quit = true; }
        ple_cv.notify_one();
        ple_thr.join();
    }
    void kick_ple(const int32_t *toks, int pos0, int T) {
        { std::lock_guard<std::mutex> lk(ple_mtx); ple_req_toks = toks; ple_req_pos0 = pos0; ple_req_T = T; ple_req_out = h_ple_emb; ple_busy = true; }
        ple_cv.notify_one();
    }
    void kick_ple_ex(const int32_t *toks, int pos0, int T, float *out) {
        { std::lock_guard<std::mutex> lk(ple_mtx); ple_req_toks = toks; ple_req_pos0 = pos0; ple_req_T = T; ple_req_out = out; ple_busy = true; }
        ple_cv.notify_one();
    }
    void wait_ple() {
        std::unique_lock<std::mutex> lk(ple_mtx);
        ple_done_cv.wait(lk, [&]{ return !ple_busy; });
    }

    cudaError_t last_cuda_err = cudaSuccess;
    void check_cuda(const char *where) {
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess && last_cuda_err == cudaSuccess) {
            last_cuda_err = err;
            fprintf(stderr, "[leanlab] FATAL CUDA error at %s: %s\n", where, cudaGetErrorString(err));
        }
    }

    int    pending_draft[Q4_MAX_VERIFY_T - 1]{};
    int    pending_n = 0;
    int    pending_pos = -1;

    DevTensor find_t(const char *name, bool required = true) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            if (required) fprintf(stderr, "[leanlab] MISSING tensor: %s\n", name);
            return DevTensor{};
        }
        return it->second;
    }

    bool ensure_kv_pos(int max_pos) {
        if (max_pos < 0) return true;
        if (max_pos > cfg.max_ctx) return false;
        const int rows = std::min(max_pos + 16, cfg.max_ctx); // 16 spare rows, within the reservation
        const size_t kv_k_row = q4_k_row_bytes(cfg.kv_mode);
        const size_t kv_v_row = q4_v_row_bytes(cfg.kv_mode);
        const size_t need_k = (size_t)rows * kv_k_row;
        const size_t need_v = (size_t)rows * kv_v_row;
        const size_t need_ix = q4_ix_pooled_bytes(max_pos + 16);

        // Fast path: check if all VMM arenas already cover need_k / need_v / need_ix (zero driver calls!).
        size_t missing_total = 0;
        for (int i = 0; i < N_ATTN; ++i) {
            auto check_one = [&](const VmmBuffer &buf, size_t need, const char *tag) -> bool {
                const size_t c = buf.granularity();
                if (c == 0) return false;
                if (need > buf.committed_bytes()) {
                    size_t tgt = ((need + c - 1) / c) * c;
                    if (tgt > buf.reserved_bytes()) {
                        fprintf(stderr, "[leanlab] %s[%d] request %zu exceeds reserved %zu (max_ctx=%d)\n",
                                tag, i, tgt, buf.reserved_bytes(), cfg.max_ctx);
                        last_cuda_err = cudaErrorMemoryAllocation;
                        return false;
                    }
                    missing_total += (tgt - buf.committed_bytes());
                }
                return true;
            };
            if (!check_one(vmm_k[i], need_k, "KV K") ||
                !check_one(vmm_v[i], need_v, "KV V") ||
                !check_one(vmm_ix_pooled[i], need_ix, "IX_POOLED")) {
                return false;
            }
        }
        if (missing_total == 0) return true;

        // Proactive elastic borrowing: if free VRAM cannot cover growth + 96 MiB safety floor,
        // yield cold tail 2 MiB slabs from the VMM-backed ExpertCache BEFORE calling cuMemCreate!
        const size_t safety_floor = 96ULL << 20;
        size_t free_b = vmm_query_free_vram();
        if (cache.total_slots() > 0 && free_b < missing_total + safety_floor) {
            const size_t deficit = (missing_total + safety_floor - free_b) + (4ULL << 20);
            cache.release_tail_bytes(deficit, stream, copy_stream);
        }

        auto commit_one = [&](VmmBuffer &buf, size_t need, const char *tag, int i, bool zero_new) -> bool {
            const size_t prev = buf.committed_bytes();
            if (!buf.ensure_committed(need)) {
                size_t retry = (buf.granularity() > 0 ? buf.granularity() : (2ULL << 20)) * 4;
                if (cache.release_tail_bytes(retry, stream, copy_stream) == 0 ||
                    !buf.ensure_committed(need)) {
                    fprintf(stderr, "[leanlab] FATAL %s[%d] OOM at pos=%d (max_ctx=%d)\n", tag, i, max_pos, cfg.max_ctx);
                    last_cuda_err = cudaErrorMemoryAllocation;
                    return false;
                }
            }
            if (zero_new && buf.committed_bytes() > prev) {
                cudaMemsetAsync(buf.ptr() + prev, 0, buf.committed_bytes() - prev, stream);
            }
            return true;
        };

        for (int i = 0; i < N_ATTN; ++i) {
            if (!commit_one(vmm_k[i], need_k, "KV K", i, false) ||
                !commit_one(vmm_v[i], need_v, "KV V", i, false) ||
                !commit_one(vmm_ix_pooled[i], need_ix, "IX_POOLED", i, true)) {
                return false;
            }
        }
        return true;
    }

    // Layer `il` up to the router: PLE (from h_ple), attention/GDN with its state update, FFN mix, top-k.
    void pf_mixer_router(int il, PfScratch &scr, const PfRows &r, const float *h_ple, int pos, int C) {
        const LayerWeights &L = layers[il];
        if (L.is_ple) {
            cudaMemcpyAsync(scr.d_cur, h_ple, (size_t)C * Q4_PLE_DIM * sizeof(float),
                            cudaMemcpyHostToDevice, stream);
            dense_quant_q8_1(scr.d_cur, scr.d_xq8, Q4_PLE_DIM, C, stream);
            // Aliases: qfull <- ple_key (C*8192), block_out <- ple_val (C*2048),
            //          xn <- ple_gated (C*8192), hc_gate <- ple_norm_conv (C*8192).
            dense_gemv_prefill(L.ple_key,   scr.d_cur, scr.d_xq8, scr.d_qfull, C, stream);
            dense_gemv_prefill(L.ple_value, scr.d_cur, scr.d_xq8, r.block_out, C, stream);
            dense_ple_norm_gate_conv(scr.d_qfull, r.block_out, r.res_hc,
                                     (const float *)L.ple_norm_k.dev,
                                     (const float *)L.ple_norm_q.dev,
                                     (const float *)L.ple_norm_c.dev,
                                     L.ple_conv1d.dev, L.ple_conv1d.qtype,
                                     scr.d_xn, scr.d_hc_gate,
                                     d_ple_hist, r.res_hc, C, stream);
        }

        const bool prenorm_attn = cfg.use_hc_fuse && (il >= 2);
        if (L.is_attn) {
            if (prenorm_attn) {
                dense_hc_mix_prenorm_prefill(r.res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                                             scr.d_xn, scr.d_lo_inj, scr.d_lo_packed, scr.d_hc_gate,
                                             scr.d_cur, r.inject, 1, C, stream, scr.d_xq8);
            } else {
                dense_hc_mix_prefill(r.res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                                     scr.d_xn, scr.d_lo_inj, scr.d_lo_packed, scr.d_hc_gate,
                                     scr.d_cur, r.inject, 1, C, stream, scr.d_xq8);
            }
            tap(il, scr.d_cur, C, r.taps);
            dense_quant_q8_1(scr.d_cur, scr.d_xq8, Q4_N_EMBD, C, stream);
            dense_gemv_prefill(L.attn_q, scr.d_cur, scr.d_xq8, scr.d_qfull, C, stream);
            dense_gemv_prefill(L.attn_k, scr.d_cur, scr.d_xq8, scr.d_kcur,  C, stream);
            dense_gemv_prefill(L.attn_v, scr.d_cur, scr.d_xq8, scr.d_vcur,  C, stream);
            attn_prep_rope_kv(scr.d_qfull, scr.d_kcur, scr.d_vcur,
                              (const float *)L.attn_q_norm.dev, (const float *)L.attn_k_norm.dev,
                              scr.d_q, scr.d_gate,
                              vmm_k[L.attn_idx].ptr(), vmm_v[L.attn_idx].ptr(),
                              cfg.kv_mode, pos, C, il, stream);
            qsa_indexer_and_attn(L.attn_idx, scr.d_cur, L.ix_q_proj, L.ix_k_proj,
                                 (const float *)L.ix_q_norm.dev, (const float *)L.ix_k_norm.dev,
                                 ix_pooled_ptr(L.attn_idx), d_ix_raw_tail[L.attn_idx],
                                 scr.d_ix_q, scr.d_ix_scores, scr.d_ix_ids,
                                 vmm_k[L.attn_idx].ptr(), vmm_v[L.attn_idx].ptr(),
                                 cfg.kv_mode, scr.d_q, scr.d_gate, scr.d_attn_pre,
                                 pos, C, cfg.max_ctx, il, stream);
            dense_quant_q8_1(scr.d_attn_pre, scr.d_xq8, Q4_N_HEADS * Q4_HEAD_DIM, C, stream);
            dense_gemv_prefill(L.attn_output, scr.d_attn_pre, scr.d_xq8, r.block_out, C, stream);
            if (cfg.use_hc_fuse) {
                dense_hc_combine_norm(r.res_hc, r.block_out, r.inject,
                                      L.hc_ffn_norm, scr.d_xn, C, stream);
            } else {
                dense_hc_combine(r.res_hc, r.block_out, r.inject, C, stream);
            }
        } else {
            if (prenorm_attn) {
                dense_hc_mix_prenorm_prefill(r.res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                                             scr.d_xn, scr.d_lo_inj, scr.d_lo_packed, scr.d_hc_gate,
                                             scr.d_cur, r.inject, 1, C, stream, scr.d_xq8);
            } else {
                dense_hc_mix_prefill(r.res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                                     scr.d_xn, scr.d_lo_inj, scr.d_lo_packed, scr.d_hc_gate,
                                     scr.d_cur, r.inject, 1, C, stream, scr.d_xq8);
            }
            tap(il, scr.d_cur, C, r.taps);
            dense_quant_q8_1(scr.d_cur, scr.d_xq8, Q4_N_EMBD, C, stream);
            dense_gemv_prefill(L.attn_qkv_gate,  scr.d_cur, scr.d_xq8, scr.d_qkvz, C, stream);
            dense_gemv_prefill(L.ssm_beta_alpha, scr.d_cur, scr.d_xq8, scr.d_ba,   C, stream);
            // All C tokens are accepted during prefill: update persistent GDN state
            // in place (tmp aliases live state; kernels read whole state before writing).
            gdn_prefill_forward(L.gdn_idx, scr.d_qkvz, scr.d_ba,
                                (const float *)L.ssm_conv1d.dev,
                                (const float *)L.ssm_a.dev,
                                (const float *)L.ssm_dt_bias.dev,
                                (const float *)L.ssm_norm.dev,
                                d_conv_states[L.gdn_idx],
                                d_ssm_states[L.gdn_idx],
                                scr.d_qkv_conv, scr.d_out_v, C, stream);
            dense_quant_q8_1(scr.d_out_v, scr.d_xq8, Q4_SSM_Z_DIM, C, stream);
            dense_gemv_prefill(L.ssm_out, scr.d_out_v, scr.d_xq8, r.block_out, C, stream);
            if (cfg.use_hc_fuse) {
                dense_hc_combine_norm(r.res_hc, r.block_out, r.inject,
                                      L.hc_ffn_norm, scr.d_xn, C, stream);
            } else {
                dense_hc_combine(r.res_hc, r.block_out, r.inject, C, stream);
            }
        }
        if (cfg.use_hc_fuse) {
            dense_hc_mix_prenorm_prefill(r.res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                                         scr.d_xn, scr.d_lo_inj, scr.d_lo_packed, scr.d_hc_gate,
                                         scr.d_cur, r.inject, 1, C, stream, scr.d_xq8);
        } else {
            dense_hc_mix_prefill(r.res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                                 scr.d_xn, scr.d_lo_inj, scr.d_lo_packed, scr.d_hc_gate,
                                 scr.d_cur, r.inject, 1, C, stream, scr.d_xq8);
        }
        dense_quant_q8_1(scr.d_cur, scr.d_xq8, Q4_N_EMBD, C, stream);
        dense_gemv_prefill(L.ffn_gate_inp, scr.d_cur, scr.d_xq8, scr.d_r_logits, C, stream);
        dense_router_topk(scr.d_r_logits, scr.d_top_idx, scr.d_top_w, C, stream);
    }

    void pf_shexp(int il, PfScratch &scr, const PfRows &r, int C) {
        const LayerWeights &L = layers[il];
        dense_gemv_prefill(L.ffn_gate_shexp, scr.d_cur, scr.d_xq8, scr.d_sg, C, stream);
        dense_gemv_prefill(L.ffn_up_shexp,   scr.d_cur, scr.d_xq8, scr.d_su, C, stream);
        dense_swiglu_shexp_set(scr.d_sg, scr.d_su, scr.d_sg, Q4_INTER, C, stream);
        dense_gemv_prefill(L.ffn_gate_inp_shexp, scr.d_cur, scr.d_xq8, scr.d_sdot, C, stream);
        dense_quant_q8_1(scr.d_sg, scr.d_xq8, Q4_INTER, C, stream);
        dense_gemv_prefill(L.ffn_down_shexp, scr.d_sg, scr.d_xq8, scr.d_sd, C, stream);
        dense_shexp_set_block_out(scr.d_sd, scr.d_sdot, r.block_out, C, stream);
        moe_launch_quant_q8_1(scr.d_cur, r.moe_xq8, Q4_N_EMBD, C, stream);
    }

    void pf_combine(int il, PfScratch &scr, const PfRows &r, int C) {
        if (cfg.use_hc_fuse && il != 0) {
            const DevTensor &next_wn = (il + 1 < Q4_N_LAYERS)
                ? layers[il + 1].hc_attn_norm : out_hc_norm;
            dense_hc_combine_norm(r.res_hc, r.block_out, r.inject,
                                  next_wn, scr.d_xn, C, stream);
        } else {
            dense_hc_combine(r.res_hc, r.block_out, r.inject, C, stream);
        }
    }

    // Greedy argmax of the last of C rows; must follow pf_combine of the last layer (reads d_xn).
    int32_t pf_head(PfScratch &scr, const PfRows &r, int C) {
        if (cfg.use_hc_fuse) {
            const float *xn_last = scr.d_xn + (size_t)(C - 1) * Q4_HC_DIM;
            dense_hc_mix_prenorm_prefill(r.res_hc, out_hc_norm, out_hc_down, out_hc_up,
                                         const_cast<float *>(xn_last), scr.d_lo_inj, scr.d_lo_packed,
                                         scr.d_hc_gate, scr.d_cur, r.inject,
                                         0, 1, stream, scr.d_xq8);
        } else {
            const float *rh_last = r.res_hc + (size_t)(C - 1) * Q4_HC_DIM;
            dense_hc_mix_prefill(rh_last, out_hc_norm, out_hc_down, out_hc_up,
                                 scr.d_xn, scr.d_lo_inj, scr.d_lo_packed, scr.d_hc_gate,
                                 scr.d_cur, r.inject, 0, 1, stream, scr.d_xq8);
        }
        dense_quant_q8_1(scr.d_cur, scr.d_xq8, Q4_N_EMBD, 1, stream);
        dense_gemv_prefill(out_weight, scr.d_cur, scr.d_xq8, d_logits, 1, stream);
        dense_argmax(d_logits, d_blk_val, d_blk_idx, d_best_tok, 1,
                     Q4_VOCAB, stream);
        cudaMemcpyAsync(h_argmax, d_best_tok, sizeof(int),
                        cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return h_argmax[0];
    }

    // MTP blk.40 K/V + indexer warm-up; toks[0..n_left) is the rest of the prompt from `pos`.
    void pf_mtp_warm(PfScratch &scr, const PfRows &r, const int32_t *toks, int n_left, int32_t last_am,
                     float *h_emb, int pos, int T_mtp) {
        const LayerWeights &ML = layers[Q4_MTP_LAYER];
        const int hnorm_full = (ML.nextn_hnorm.in_dim == Q4_HC_DIM) ? 1 : 0;
        note_mtp_write(pos, T_mtp);
        for (int t = 0; t < T_mtp; ++t) {
            const int32_t next_tok = (t + 1 < n_left) ? toks[t + 1] : last_am;
            host_dequant_row(f_shard1.ptr + dense_hdr.tok_embd_gguf_off,
                             dense_hdr.tok_embd_qtype, Q4_N_EMBD, next_tok,
                             h_emb + (size_t)t * Q4_N_EMBD);
        }
        cudaMemcpyAsync(scr.d_cur, h_emb, (size_t)T_mtp * Q4_N_EMBD * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
        dense_mtp_build_eh_batch(scr.d_cur, (const float *)ML.nextn_enorm.dev,
                                 r.res_hc,
                                 (const float *)ML.nextn_hnorm.dev, hnorm_full,
                                 scr.d_mtp_eh_in, T_mtp, stream);
        dense_quant_q8_1(scr.d_mtp_eh_in, scr.d_mtp_xq8, 2 * Q4_N_EMBD,
                         T_mtp * Q4_HC, stream);
        dense_gemv_prefill(ML.nextn_eh_proj, scr.d_mtp_eh_in, scr.d_mtp_xq8,
                           scr.d_mtp_res_hc, T_mtp * Q4_HC, stream);
        dense_hc_mix_prefill(scr.d_mtp_res_hc, ML.hc_attn_norm, ML.hc_attn_down, ML.hc_attn_up,
                             scr.d_xn, scr.d_lo_inj, scr.d_lo_packed, scr.d_hc_gate,
                             scr.d_cur, r.inject, 1, T_mtp, stream, scr.d_xq8);
        dense_quant_q8_1(scr.d_cur, scr.d_xq8, Q4_N_EMBD, T_mtp, stream);
        dense_gemv_prefill(ML.attn_k, scr.d_cur, scr.d_xq8, scr.d_kcur, T_mtp, stream);
        dense_gemv_prefill(ML.attn_v, scr.d_cur, scr.d_xq8, scr.d_vcur, T_mtp, stream);
        attn_prep_rope_kv_only(scr.d_kcur, scr.d_vcur,
                               (const float *)ML.attn_k_norm.dev,
                               vmm_k[ML.attn_idx].ptr(), vmm_v[ML.attn_idx].ptr(),
                               cfg.kv_mode, pos, T_mtp, Q4_MTP_LAYER, stream);
        qsa_indexer_append_only(scr.d_cur, ML.ix_k_proj,
                                (const float *)ML.ix_k_norm.dev,
                                ix_pooled_ptr(ML.attn_idx), d_ix_raw_tail[ML.attn_idx],
                                scr.d_ix_scores, pos, T_mtp, stream);
    }

    void compute_ple_host(int32_t tok, int pos, float *out_emb) {
        int64_t ctx[Q4_PLE_NGRAM];
        ctx[0] = tok;
        bool cut = false;
        for (int s = 1; s < Q4_PLE_NGRAM; ++s) {
            int p = pos - s;
            int32_t t = (cut || p < 0) ? -1 : tok_hist[p];
            if (t < 0 || t == Q4_PLE_EOS) { cut = true; t = Q4_PLE_EOS; }
            ctx[s] = t;
        }
        const uint8_t *ple_base = f_ple.ptr + dense_hdr.ple_embd_gguf_off;
        for (int n = 2; n <= Q4_PLE_NGRAM; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * dense_hdr.ple_multipliers[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * dense_hdr.ple_multipliers[j];
            int base_h = (n - 2) * (Q4_PLE_N_HEADS / 2);
            for (int g = 0; g < Q4_PLE_N_HEADS / 2; ++g) {
                int hi = base_h + g;
                uint64_t row = (mixed % dense_hdr.ple_head_vocab_sizes[hi]) + dense_hdr.ple_head_offsets[hi];
                host_dequant_row(ple_base, dense_hdr.ple_embd_qtype, Q4_PLE_HEAD_DIM, (int64_t)row,
                                 out_emb + hi * Q4_PLE_HEAD_DIM);
            }
        }
    }
};

LeanLabEngine::LeanLabEngine() : impl_(new Impl()) {}
LeanLabEngine::~LeanLabEngine() { shutdown(); delete impl_; }

bool LeanLabEngine::init(const EngineConfig &cfg) {
    const double t_init = now_ms();
    shutdown();
    impl_->cfg = cfg;
    Impl &d = *impl_;
    if (runtime::env_on(runtime::kEnvOpt4Aff, true)) {
        pin_current_thread_to_cpu(kOpt4MainCpu);
    }
    if (const char *e = std::getenv(runtime::kEnvDflash2)) {
        if (!strcmp(e, "0")) d.cfg.draft_model.clear();
        else if (d.cfg.draft_model.empty()) d.cfg.draft_model = e;
    }
    d.cfg.draft_depth = std::clamp(d.cfg.draft_depth, 0, DFlash2Drafter::kDrafts);
    d.cfg.draft_conf = std::isfinite(d.cfg.draft_conf) ? std::clamp(d.cfg.draft_conf, 0.0f, 1.0f) : EngineConfig{}.draft_conf;
    if (d.cfg.draft_depth == 0) d.cfg.draft_model.clear();
    const bool dflash = !d.cfg.draft_model.empty();
    if (dflash) {
        d.cfg.use_mtp = d.cfg.pin_mtp = false;
        d.cfg.reserve_mib += 32; // wider windows than MTP's: room for their graphs in sampled decoding
    }
    if (d.cfg.spec_depth > Q4_MTP_MAX_T - 1) d.cfg.spec_depth = Q4_MTP_MAX_T - 1;
    if (d.cfg.spec_depth < 0) d.cfg.spec_depth = 0;
    if (d.cfg.lookup_max_t > Q4_MAX_VERIFY_T) d.cfg.lookup_max_t = Q4_MAX_VERIFY_T;
    const int min_lookup_t = dflash ? std::max(4, d.cfg.draft_depth + 1) : d.cfg.spec_depth > 3 ? d.cfg.spec_depth + 1 : 4;
    if (d.cfg.lookup_max_t < min_lookup_t) d.cfg.lookup_max_t = min_lookup_t;
    if (d.cfg.pf_chunk < 1) d.cfg.pf_chunk = 1;
    if (d.cfg.pf_chunk > Q4_PF_MAX_CHUNK) d.cfg.pf_chunk = Q4_PF_MAX_CHUNK;
    d.last_cuda_err = cudaSuccess;
    d.policy.reset_stats();
    d.mtp_catchup_on = d.cfg.use_mtp && runtime::env_on(runtime::kEnvMtpCatchup, true);
    uint32_t sizes_mask = 0u;
    for (int sz : {1, 2, 3, 4, 6, 8, 12}) {
        if (sz <= d.cfg.lookup_max_t) sizes_mask |= (1u << sz);
    }
    if (d.cfg.spec_depth == 4 && !dflash) sizes_mask |= 1u << 5; // T=5 only for MTP --spec 4; spec <= 3 keeps its window set
    d.policy.set_sizes_mask(sizes_mask);
    if (dflash) { // no T=5 or 7: sampled decoding keeps a second graph set in the VRAM reserve. T=12 is lookup's alone.
        const int depth = d.policy.fit(d.cfg.draft_depth + 1) - 1;
        if (depth != d.cfg.draft_depth) fprintf(stderr, "[leanlab] DFlash-2: %d drafts rounded down to %d (verify windows 1,2,3,4,6,8)\n", d.cfg.draft_depth, depth);
        d.cfg.draft_depth = depth;
    }

    std::string p_dense = cfg.pack_dir + "/dense.q4p";
    std::string p_expg  = cfg.pack_dir + "/experts_gpu.q4p";
    std::string p_expc  = cfg.pack_dir + "/experts_cpu.q4p";

    if (!d.f_dense.open_ro(p_dense.c_str())) return false;
    if (!d.f_expg.open_ro(p_expg.c_str(), true, false)) return false;
    if (!d.f_shard1.open_ro(cfg.shard1_gguf.c_str())) return false;
    if (!d.f_ple.open_ro(cfg.ple_gguf.c_str(), cfg.ple_ram, cfg.ple_ram)) return false;

    memcpy(&d.dense_hdr, d.f_dense.ptr, sizeof(DenseHeader));
    if (d.dense_hdr.magic != Q4P_MAGIC_DENSE || d.dense_hdr.version != Q4P_VERSION) {
        fprintf(stderr, "[leanlab] Invalid dense.q4p magic/version\n");
        return false;
    }
    memcpy(&d.expg_hdr, d.f_expg.ptr, sizeof(ExpertsGPUHeader));
    if (d.expg_hdr.magic != Q4P_MAGIC_EXPG || d.expg_hdr.version != Q4P_VERSION) {
        fprintf(stderr, "[leanlab] Invalid experts_gpu.q4p magic/version\n");
        return false;
    }
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        const auto &ld = d.expg_hdr.layers[il];
        d.layer_needs_q80[il] = (ld.gate_qtype == QT_Q2_0 || ld.up_qtype == QT_Q2_0 || ld.down_qtype == QT_Q2_0);
    }

    if (!d.cpu_pool.init(p_expc.c_str(), cfg.n_threads)) {
        fprintf(stderr, "[leanlab] CpuMissPool init failed\n");
        return false;
    }
    if (runtime::env_on(runtime::kEnvPinnedArena, false)) (void)d.f_expg.pin_copy(p_expg.c_str(), d.cpu_pool);

    if (!d.initialize()) return false;
    cudaEventCreate(&d.ev_t0);
    cudaEventCreate(&d.ev_t1);
    cudaEventCreate(&d.ev_t2);
    cudaEventCreate(&d.ev_t3);
    cudaMallocHost(&d.h_disp, sizeof(Impl::HitDispatch));
    cudaMalloc(&d.d_disp, sizeof(Impl::HitDispatch));
    if (cudaHostAlloc(&d.h_mb, sizeof(Impl::VerifyMailbox), cudaHostAllocMapped) == cudaSuccess) {
        memset(d.h_mb, 0, sizeof(Impl::VerifyMailbox));
        cudaHostGetDevicePointer(&d.d_mb, d.h_mb, 0);
    } else {
        fprintf(stderr, "[leanlab] cudaHostAllocMapped failed; doorbell disabled\n");
        d.h_mb = nullptr; d.d_mb = nullptr;
    }

    // Upload entire dense.q4p payload in one contiguous VRAM slab (native Q8_0 HC, NO BF16 bloat!)
    d.dense_bytes = (size_t)(d.dense_hdr.total_bytes - d.dense_hdr.data_offset);
    const TensorDesc *td = (const TensorDesc *)(d.f_dense.ptr + sizeof(DenseHeader));
    // DFlash-2 replaces the MTP layer: leave its tensors [cut0, cut1) out if nothing else lies between them.
    size_t cut0 = 0, cut1 = 0;
    if (dflash) {
        const std::string mtp = "blk." + std::to_string(Q4_MTP_LAYER) + ".";
        auto is_mtp = [&](const TensorDesc &t) { return !strncmp(t.name, mtp.c_str(), mtp.size()); };
        cut0 = d.dense_bytes;
        for (uint32_t i = 0; i < d.dense_hdr.n_tensors; ++i) if (is_mtp(td[i])) cut0 = std::min(cut0, (size_t)td[i].offset);
        cut1 = d.dense_bytes;
        for (uint32_t i = 0; i < d.dense_hdr.n_tensors; ++i) if (!is_mtp(td[i]) && td[i].offset >= cut0) cut1 = std::min(cut1, (size_t)td[i].offset);
        bool split = false; // an MTP tensor reaches past the cut, or another tensor reaches into it
        for (uint32_t i = 0; i < d.dense_hdr.n_tensors; ++i) {
            const size_t end = (size_t)td[i].offset + (size_t)td[i].size_bytes;
            split |= is_mtp(td[i]) ? end > cut1 : td[i].offset < cut0 && end > cut0;
        }
        if (split) cut0 = cut1 = 0;
    }
    const size_t file_bytes = d.dense_bytes, cut = cut1 - cut0;
    d.dense_bytes -= cut;
    if (cudaMalloc(&d.d_dense_slab, d.dense_bytes) != cudaSuccess) {
        fprintf(stderr, "[leanlab] dense cudaMalloc(%zu MiB) failed\n", d.dense_bytes >> 20);
        return false;
    }
    const uint8_t *dense_src = d.f_dense.ptr + d.dense_hdr.data_offset;
    if ((cut0 > 0 && cudaMemcpy(d.d_dense_slab, dense_src, cut0, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (cut1 < file_bytes && cudaMemcpy(d.d_dense_slab + cut0, dense_src + cut1, file_bytes - cut1, cudaMemcpyHostToDevice) != cudaSuccess)) {
        fprintf(stderr, "[leanlab] dense.q4p upload failed\n");
        return false;
    }
    fprintf(stderr, "[leanlab] dense.q4p loaded: %.1f MiB VRAM (native Q8_0 HC, %u tensors)\n",
            (double)d.dense_bytes / (1024.0 * 1024.0), d.dense_hdr.n_tensors);

    for (uint32_t i = 0; i < d.dense_hdr.n_tensors; ++i) {
        DevTensor dt{};
        if (td[i].offset < cut0 || td[i].offset >= cut1) dt.dev = d.d_dense_slab + td[i].offset - (td[i].offset >= cut1 ? cut : 0);
        dt.qtype = td[i].qtype;
        dt.in_dim = (int)td[i].dims[0];
        dt.out_dim = (td[i].ndims > 1) ? (int)td[i].dims[1] : 1;
        d.tensors[td[i].name] = dt;
    }

    d.out_hc_norm = d.find_t("output_hc_norm.weight");
    d.out_hc_down = d.find_t("output_hc_down.weight");
    d.out_hc_up   = d.find_t("output_hc_up.weight");
    d.out_weight  = d.find_t("output.weight");

    int gdn_i = 0, attn_i = 0;
    char nm[128];
    for (int il = 0; il < Q4_TOTAL_LAYERS; ++il) {
        LayerWeights &L = d.layers[il];
        L.is_attn = q4_is_attn(il);
        L.is_ple  = (il == Q4_PLE_LAYER);
        auto T = [&](const char *suf, bool req = true) {
            snprintf(nm, sizeof(nm), "blk.%d.%s", il, suf);
            return d.find_t(nm, req);
        };
        L.hc_attn_norm = T("hc_attn_norm.weight");
        L.hc_attn_down = T("hc_attn_down_inject.weight");
        L.hc_attn_up   = T("hc_attn_up.weight");
        L.hc_ffn_norm  = T("hc_ffn_norm.weight");
        L.hc_ffn_down  = T("hc_ffn_down_inject.weight");
        L.hc_ffn_up    = T("hc_ffn_up.weight");
        if (L.is_ple) {
            L.ple_key    = T("ple_key.weight");
            L.ple_value  = T("ple_value.weight");
            L.ple_norm_k = T("ple_norm_key.weight");
            L.ple_norm_q = T("ple_norm_query.weight");
            L.ple_norm_c = T("ple_norm_conv.weight");
            L.ple_conv1d = T("ple_conv1d.weight");
        }
        if (L.is_attn) {
            L.attn_idx    = attn_i++;
            L.attn_q      = T("attn_q.weight");
            L.attn_k      = T("attn_k.weight");
            L.attn_v      = T("attn_v.weight");
            L.attn_output = T("attn_output.weight");
            L.attn_q_norm = T("attn_q_norm.weight");
            L.attn_k_norm = T("attn_k_norm.weight");
            L.ix_q_proj   = T("indexer.q_proj.weight", false);
            L.ix_k_proj   = T("indexer.k_proj.weight", false);
            L.ix_q_norm   = T("indexer.q_norm.weight", false);
            L.ix_k_norm   = T("indexer.k_norm.weight", false);
        } else {
            L.gdn_idx        = gdn_i++;
            L.attn_qkv_gate  = T("attn_qkv_gate.weight");
            L.ssm_beta_alpha = T("ssm_beta_alpha.weight");
            L.ssm_conv1d     = T("ssm_conv1d.weight");
            L.ssm_a          = T("ssm_a");
            L.ssm_dt_bias    = T("ssm_dt.bias");
            L.ssm_norm       = T("ssm_norm.weight");
            L.ssm_out        = T("ssm_out.weight");
        }
        L.ffn_gate_inp       = T("ffn_gate_inp.weight");
        L.ffn_gate_inp_shexp = T("ffn_gate_inp_shexp.weight");
        L.ffn_gate_shexp     = T("ffn_gate_shexp.weight");
        L.ffn_up_shexp       = T("ffn_up_shexp.weight");
        L.ffn_down_shexp     = T("ffn_down_shexp.weight");
        if (il == Q4_MTP_LAYER) {
            L.nextn_enorm        = T("nextn.enorm.weight");
            L.nextn_hnorm        = T("nextn.hnorm.weight");
            L.nextn_eh_proj      = T("nextn.eh_proj.weight");
            L.nextn_hc_head_norm = T("nextn.hc_head_norm.weight");
            L.nextn_hc_head_down = T("nextn.hc_head_down.weight");
            L.nextn_hc_head_up   = T("nextn.hc_head_up.weight");
        }
    }

    // Persistent GDN state + 0-copy verify scratch + tiny tape
    size_t conv_bytes = (size_t)(Q4_SSM_CONV_K - 1) * Q4_SSM_CONV_CH * sizeof(float);
    size_t ssm_bytes  = (size_t)Q4_SSM_NV * Q4_SSM_HD * Q4_SSM_HD * sizeof(float);
    GdnCommitLayerDesc h_descs[Impl::N_GDN]{};
    int gi_desc = 0;
    for (int i = 0; i < Impl::N_GDN; ++i) {
        cudaMalloc(&d.d_conv_states[i], conv_bytes);
        cudaMalloc(&d.d_ssm_states[i],  ssm_bytes);
        cudaMalloc(&d.d_tape_qkvz[i],     (size_t)Q4_MAX_VERIFY_T * 12288 * sizeof(float));
        cudaMalloc(&d.d_tape_qkv_conv[i], (size_t)Q4_MAX_VERIFY_T * Q4_SSM_CONV_CH * sizeof(float));
        cudaMalloc(&d.d_tape_ba[i],       (size_t)Q4_MAX_VERIFY_T * 64 * sizeof(float));
    }
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        const LayerWeights &L = d.layers[il];
        if (!L.is_attn) {
            int gi = L.gdn_idx;
            h_descs[gi_desc].d_qkv_raw      = d.d_tape_qkvz[gi];
            h_descs[gi_desc].d_qkv_conv     = d.d_tape_qkv_conv[gi];
            h_descs[gi_desc].d_ba           = d.d_tape_ba[gi];
            h_descs[gi_desc].d_a            = (const float *)L.ssm_a.dev;
            h_descs[gi_desc].d_dt_bias      = (const float *)L.ssm_dt_bias.dev;
            h_descs[gi_desc].d_conv_state   = d.d_conv_states[gi];
            h_descs[gi_desc].d_ssm_state    = d.d_ssm_states[gi];
            h_descs[gi_desc].qkv_raw_stride = 12288;
            gi_desc++;
        }
    }
    cudaMalloc(&d.d_gdn_commit_descs, (size_t)Impl::N_GDN * sizeof(GdnCommitLayerDesc));
    cudaMemcpy(d.d_gdn_commit_descs, h_descs, (size_t)Impl::N_GDN * sizeof(GdnCommitLayerDesc), cudaMemcpyHostToDevice);
    cudaMalloc(&d.d_tmp_conv, conv_bytes);
    cudaMalloc(&d.d_tmp_ssm,  ssm_bytes);

    // PLE buffers
    size_t ple_hist_bytes = (size_t)Q4_PLE_HIST * Q4_HC_DIM * sizeof(float);
    cudaMalloc(&d.d_ple_hist, ple_hist_bytes);
    cudaMalloc(&d.d_ple_ckpt, ple_hist_bytes);
    for (int t = 0; t < Q4_MAX_VERIFY_T; ++t) cudaMalloc(&d.d_ple_hist_step[t], ple_hist_bytes);
    cudaMalloc(&d.d_ple_emb,  (size_t)Q4_MAX_VERIFY_T * Q4_PLE_DIM * sizeof(float));
    cudaMalloc(&d.d_ple_key,  (size_t)Q4_MAX_VERIFY_T * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d.d_ple_val,  (size_t)Q4_MAX_VERIFY_T * Q4_N_EMBD * sizeof(float));
    cudaMalloc(&d.d_ple_gated, (size_t)Q4_MAX_VERIFY_T * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d.d_ple_norm_conv, (size_t)Q4_MAX_VERIFY_T * Q4_HC_DIM * sizeof(float));

    // Elastic VMM KV caches
    size_t kv_k_row = q4_k_row_bytes(cfg.kv_mode);
    size_t kv_v_row = q4_v_row_bytes(cfg.kv_mode);
    int max_blks = (cfg.max_ctx + Q4_IDX_BLOCK - 1) / Q4_IDX_BLOCK;
    for (int i = 0; i < Impl::N_ATTN; ++i) {
        d.vmm_k[i].reserve((size_t)cfg.max_ctx * kv_k_row);
        d.vmm_v[i].reserve((size_t)cfg.max_ctx * kv_v_row);
        d.vmm_ix_pooled[i].reserve(q4_ix_pooled_bytes(cfg.max_ctx + 16 * Q4_IDX_BLOCK));
        cudaMalloc(&d.d_ix_raw_tail[i], (size_t)Q4_IDX_TAIL_RING * Q4_IDX_DIM * sizeof(float));
    }
    const int init_pos = std::max(1, std::min(cfg.max_ctx, cfg.init_ctx > 0 ? cfg.init_ctx : 2048));
    if (!d.ensure_kv_pos(init_pos)) return false;
    size_t ix_scores_elems = std::max((size_t)Q4_MAX_VERIFY_T * max_blks, (size_t)Q4_MAX_VERIFY_T * Q4_IDX_DIM);
    cudaMalloc(&d.d_ix_q, (size_t)Q4_MAX_VERIFY_T * Q4_IDX_HEADS * Q4_IDX_DIM * sizeof(float));
    cudaMalloc(&d.d_ix_scores, ix_scores_elems * sizeof(float));
    cudaMalloc(&d.d_ix_ids, (size_t)Q4_MAX_VERIFY_T * Q4_QSA_ID_STRIDE * sizeof(int));

    // Shared scratch buffers for T <= 4
    const int T = Q4_MAX_VERIFY_T;
    cudaMalloc(&d.d_emb, (size_t)T * Q4_N_EMBD * sizeof(float));
    cudaMalloc(&d.d_res_hc, (size_t)T * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d.d_mtp_res_hc, (size_t)Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d.d_mtp_in_res, (size_t)Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d.d_mtp_eh_in, (size_t)Q4_HC * 2 * Q4_N_EMBD * sizeof(float));
    cudaMalloc(&d.d_mtp_warm_eh_in, (size_t)Q4_MAX_VERIFY_T * Q4_HC * 2 * Q4_N_EMBD * sizeof(float));
    cudaMalloc(&d.d_mtp_warm_res_hc, (size_t)Q4_MAX_VERIFY_T * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d.d_mtp_warm_xq8, (size_t)Q4_MAX_VERIFY_T * Q4_HC * (2 * Q4_N_EMBD / 32) * sizeof(DenseQ81Block));
    cudaMalloc(&d.d_mtp_gu_ptrs, (size_t)Q4_K_USED * sizeof(void *));
    cudaMalloc(&d.d_mtp_dn_ptrs, (size_t)Q4_K_USED * sizeof(void *));
    cudaMalloc(&d.d_mtp_tok_mask, (size_t)Q4_K_USED * sizeof(uint32_t));
    cudaMalloc(&d.d_mtp_n_uniq, sizeof(int));
    cudaMalloc(&d.d_cur, (size_t)T * Q4_N_EMBD * sizeof(float));
    cudaMalloc(&d.d_block_out, (size_t)T * Q4_N_EMBD * sizeof(float));
    cudaMalloc(&d.d_xn, (size_t)T * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d.d_lo_inj, (size_t)T * 512 * sizeof(float));
    cudaMalloc(&d.d_lo_packed, (size_t)T * Q4_HC_LOWRANK * sizeof(float));
    cudaMalloc(&d.d_hc_gate, (size_t)T * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d.d_inject, (size_t)T * 16 * sizeof(float));
    cudaMalloc(&d.d_qfull, (size_t)T * Q4_N_HEADS * Q4_HEAD_DIM * 2 * sizeof(float));
    cudaMalloc(&d.d_kcur, (size_t)T * Q4_KV_DIM * sizeof(float));
    cudaMalloc(&d.d_vcur, (size_t)T * Q4_KV_DIM * sizeof(float));
    cudaMalloc(&d.d_q, (size_t)T * Q4_N_HEADS * Q4_HEAD_DIM * sizeof(float));
    cudaMalloc(&d.d_gate, (size_t)T * Q4_N_HEADS * Q4_HEAD_DIM * sizeof(float));
    cudaMalloc(&d.d_attn_pre, (size_t)T * Q4_N_HEADS * Q4_HEAD_DIM * sizeof(float));
    cudaMalloc(&d.d_qkvz, (size_t)T * 12288 * sizeof(float));
    cudaMalloc(&d.d_ba, (size_t)T * 64 * sizeof(float));
    cudaMalloc(&d.d_qkv_conv, (size_t)T * Q4_SSM_CONV_CH * sizeof(float));
    cudaMalloc(&d.d_out_v, (size_t)T * Q4_SSM_Z_DIM * sizeof(float));
    cudaMalloc(&d.d_r_logits, (size_t)T * Q4_N_EXPERTS * sizeof(float));
    cudaMalloc(&d.d_top_idx, (size_t)T * Q4_K_USED * sizeof(int));
    cudaMalloc(&d.d_top_w, (size_t)T * Q4_K_USED * sizeof(float));
    cudaMalloc(&d.d_sg, (size_t)T * Q4_INTER * sizeof(float));
    cudaMalloc(&d.d_su, (size_t)T * Q4_INTER * sizeof(float));
    cudaMalloc(&d.d_sd, (size_t)T * Q4_N_EMBD * sizeof(float));
    cudaMalloc(&d.d_sdot, (size_t)T * 4 * sizeof(float));
    cudaMalloc(&d.d_miss_buf, (size_t)T * Q4_N_EMBD * sizeof(float));
    // Verify d_logits covers the full verify window (Q4_MAX_VERIFY_T rows); resize if smaller.
    {
        const size_t need_logits_floats = (size_t)Q4_MAX_VERIFY_T * Q4_VOCAB;
        if (d.d_logits && d.d_logits_floats < need_logits_floats) {
            cudaFree(d.d_logits);
            d.d_logits = nullptr;
            d.d_logits_floats = 0;
        }
        if (!d.d_logits) {
            cudaMalloc(&d.d_logits, need_logits_floats * sizeof(float));
            d.d_logits_floats = need_logits_floats;
        }
    }
    cudaMalloc(&d.d_blk_val, (size_t)T * 256 * sizeof(float));
    cudaMalloc(&d.d_blk_val2, (size_t)T * 256 * sizeof(float));
    cudaMalloc(&d.d_margin, (size_t)T * sizeof(float));
    cudaMalloc(&d.d_blk_idx, (size_t)T * 256 * sizeof(int));
    cudaMalloc(&d.d_best_tok, (size_t)T * sizeof(int));
    cudaMallocHost(&d.h_margin, (size_t)T * sizeof(float));

    cudaMalloc(&d.d_xq8, (size_t)T * (Q4_HC_DIM / 32) * sizeof(DenseQ81Block));
    cudaMalloc(&d.d_cur_q8k, (size_t)T * (Q4_N_EMBD / 256) * sizeof(DenseQ8KBlock));
    int max_uniq = T * Q4_K_USED;
    cudaMalloc(&d.d_moe_xq8, (size_t)T * (Q4_N_EMBD / 32) * sizeof(MoeQ81Block));
    cudaMalloc(&d.d_moe_act, (size_t)max_uniq * T * Q4_INTER * sizeof(float));
    cudaMalloc(&d.d_moe_aq8, (size_t)max_uniq * T * (Q4_INTER / 32) * sizeof(MoeQ81Block));
    cudaMalloc(&d.d_gu_ptrs, (size_t)max_uniq * sizeof(void *));
    cudaMalloc(&d.d_dn_ptrs, (size_t)max_uniq * sizeof(void *));
    cudaMalloc(&d.d_tok_mask, (size_t)max_uniq * sizeof(uint32_t));
    cudaMalloc(&d.d_tok_w, (size_t)max_uniq * T * sizeof(float));

    cudaMallocHost(&d.h_emb, (size_t)T * Q4_N_EMBD * sizeof(float));
    for (int i = 0; i < Impl::MTP_WARM_SLOTS; ++i) {
        cudaMallocHost(&d.h_mtp_stage[i], (size_t)T * Q4_N_EMBD * sizeof(float));
        cudaEventCreateWithFlags(&d.ev_mtp_stage[i], cudaEventDisableTiming);
        d.mtp_stage_pending[i] = false;
    }
    d.mtp_stage_slot = 0;
    cudaMallocHost(&d.h_ple_emb, (size_t)T * Q4_PLE_DIM * sizeof(float));
    cudaMallocHost(&d.h_cur, (size_t)T * Q4_N_EMBD * sizeof(float));
    cudaMallocHost(&d.h_miss_out, (size_t)T * Q4_N_EMBD * sizeof(float));
    cudaMallocHost(&d.h_top_idx, (size_t)T * Q4_K_USED * sizeof(int));
    cudaMallocHost(&d.h_top_w, (size_t)T * Q4_K_USED * sizeof(float));
    cudaMallocHost(&d.h_argmax, (size_t)T * sizeof(int));
    cudaMallocHost(&d.h_gu_ptrs, (size_t)max_uniq * sizeof(void *));
    cudaMallocHost(&d.h_dn_ptrs, (size_t)max_uniq * sizeof(void *));
    cudaMallocHost(&d.h_tok_mask, (size_t)max_uniq * sizeof(uint32_t));
    cudaMallocHost(&d.h_tok_w, (size_t)max_uniq * T * sizeof(float));
    d.tok_hist = (int32_t *)calloc((size_t)cfg.max_ctx, sizeof(int32_t));

    // Optional PCIe miss scratch slots (zero VRAM overhead when disabled)
    if (d.cfg.pcie_miss_min > 0) {
        for (int i = 0; i < Impl::PCIE_SLOTS; ++i) {
            cudaMalloc(&d.d_pcie_scratch[i], Impl::PCIE_STAGE_BYTES);
            cudaMallocHost(&d.h_pcie_stage[i], Impl::PCIE_STAGE_BYTES);
            (void)d.initialize_pcie_event(i);
        }
    }

    if (dflash) { // before the cache takes the rest of the VRAM
        std::vector<float> mask(Q4_N_EMBD);
        host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off, d.dense_hdr.tok_embd_qtype, Q4_N_EMBD,
                         DFlash2Drafter::kMaskToken, mask.data());
        const uint8_t *head_host = nullptr;
        for (uint32_t i = 0; i < d.dense_hdr.n_tensors; ++i) if (!strcmp(td[i].name, "output.weight")) head_host = dense_src + td[i].offset;
        d.dflash = std::make_unique<DFlash2Drafter>();
        if (cudaMalloc(&d.d_taps, DFlash2Drafter::tap_bytes(std::max(d.cfg.pf_chunk, Q4_MAX_VERIFY_T))) != cudaSuccess ||
            !d.dflash->init(d.cfg.draft_model.c_str(), d.out_weight, head_host, d.cfg.draft_vocab.c_str(), d.cfg.mtp_vocab,
                            mask.data(), d.d_logits, d.cfg.use_graph, d.stream)) {
            fprintf(stderr, "[leanlab] DFlash-2 drafter init failed\n");
            return false;
        }
    }

    // Carve remaining VRAM minus reserve_mib into open_sized expert cache!
    size_t free_b = vmm_query_free_vram();
    size_t res_b  = (size_t)d.cfg.reserve_mib << 20;
    size_t budget = (free_b > res_b) ? (free_b - res_b) : 0;
    fprintf(stderr, "[leanlab] VRAM free before cache: %.1f MiB (reserve %d MiB -> budget %.1f MiB)\n",
            (double)free_b / (1024.0 * 1024.0), d.cfg.reserve_mib, (double)budget / (1024.0 * 1024.0));
    if (!d.cache.init(d.expg_hdr, d.f_expg.ptr, budget,
                      cfg.profile_path.empty() ? nullptr : cfg.profile_path.c_str(),
                      d.copy_stream, d.cfg.pin_mtp && d.cfg.use_mtp, qwen4_cache_spec(), d.f_expg.pinned)) {
        return false;
    }

    reset();
    d.start_ple_thread();
    if (runtime::env_on(runtime::kEnvPrecapture, true) && !precapture_verify()) {
        fprintf(stderr, "[leanlab] Verify graph pre-capture failed\n");
        return false;
    }
    if (cfg.prof) fprintf(stderr, "[leanlab] Engine init: %.0f ms\n", now_ms() - t_init);
    return true;
}

// Capture every greedy verify width the drafters can request, so no request pays for it.
bool LeanLabEngine::precapture_verify() {
    Impl &d = *impl_;
    if (!d.cfg.use_graph || !d.cfg.use_doorbell) return true;
    const double t0 = now_ms();
    const size_t free0 = vmm_query_free_vram();
    const EngineConfig saved = d.cfg;
    d.cfg.record_profile = false;
    d.cfg.admit_max = 0;
    d.cache_touch = false;

    const int max_t = d.cfg.use_lookup ? d.cfg.lookup_max_t : (d.dflash ? d.cfg.draft_depth + 1 : d.cfg.use_mtp ? d.cfg.spec_depth + 1 : 1);
    int32_t toks[Q4_MAX_VERIFY_T], am[Q4_MAX_VERIFY_T];
    for (int t = 0; t < Q4_MAX_VERIFY_T; ++t) toks[t] = 1000 + t;
    int n_graphs = 0;
    bool ok = true;
    for (int T = 1; T <= max_t && ok; ++T) {
        if (!d.policy.allowed(T)) continue;
        // First pass runs eagerly (lazy kernel setup), second captures.
        for (int pass = 0; pass < 2 && ok; ++pass) ok = forward_verify(toks, T, 0, am, nullptr, nullptr);
        n_graphs += d.g_verify_head[T] ? 1 : 0;
    }
    if (ok && d.cfg.use_mtp) {
        int32_t draft[1];
        for (int pass = 0; pass < 2; ++pass) (void)mtp_draft(toks[1], 0, 0, draft, 1, nullptr);
        if (d.mtp_catchup_on) ok = mtp_catchup(0, toks + 1, 1);
    }
    d.cfg = saved;
    d.cache_touch = true;
    reset();
    reset_stats();
    d.check_cuda("precapture_verify");
    fprintf(stderr, "[leanlab] Pre-captured %d verify graphs in %.0f ms (%.1f MiB VRAM)\n", n_graphs, now_ms() - t0,
            ((double)free0 - (double)vmm_query_free_vram()) / (1024.0 * 1024.0));
    return ok && d.last_cuda_err == cudaSuccess;
}

void LeanLabEngine::shutdown() {
    if (!impl_) return;
    Impl &d = *impl_;
    d.stop_ple_thread();
    if (d.stream) { cudaStreamSynchronize(d.stream); }
    if (d.copy_stream) { cudaStreamSynchronize(d.copy_stream); } // may still read the pinned arena
    for (int i = 0; i < Impl::MTP_WARM_SLOTS; ++i) {
        if (d.ev_mtp_stage[i]) { cudaEventDestroy(d.ev_mtp_stage[i]); d.ev_mtp_stage[i] = nullptr; }
        if (d.h_mtp_stage[i]) { cudaFreeHost(d.h_mtp_stage[i]); d.h_mtp_stage[i] = nullptr; }
        d.mtp_stage_pending[i] = false;
    }
    d.mtp_stage_slot = 0;
    if (d.d_mtp_warm_eh_in) { cudaFree(d.d_mtp_warm_eh_in); d.d_mtp_warm_eh_in = nullptr; }
    if (d.d_mtp_warm_res_hc) { cudaFree(d.d_mtp_warm_res_hc); d.d_mtp_warm_res_hc = nullptr; }
    if (d.d_mtp_warm_xq8) { cudaFree(d.d_mtp_warm_xq8); d.d_mtp_warm_xq8 = nullptr; }
    if (d.g_mtp_draft) { d.g_mtp_draft.reset(); }
    d.g_mtp_warm = false;
    d.g_mtp_fail = false;
    d.g_mtp_vocab = -1;
    for (int i = 0; i < Impl::PCIE_SLOTS; ++i) {
        d.destroy_pcie_event(i);
        if (d.d_pcie_scratch[i]) { cudaFree(d.d_pcie_scratch[i]); d.d_pcie_scratch[i] = nullptr; }
        if (d.h_pcie_stage[i]) { cudaFreeHost(d.h_pcie_stage[i]); d.h_pcie_stage[i] = nullptr; }
    }
    for (int t = 1; t <= Q4_MAX_VERIFY_T; ++t) {
        if (d.g_verify_head[t])   { d.g_verify_head[t].reset(); }
        if (d.g_verify_nohead[t]) { d.g_verify_nohead[t].reset(); }
        d.g_verify_head_warm[t] = d.g_verify_nohead_warm[t] = false;
        d.g_verify_head_fail[t] = d.g_verify_nohead_fail[t] = false;
    }
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        for (int t = 0; t <= Q4_MAX_VERIFY_T; ++t) {
            if (d.g_pre[il][t])   { d.g_pre[il][t].reset(); }
            if (d.g_shexp[il][t]) { d.g_shexp[il][t].reset(); }
            d.g_pre_warm[il][t] = d.g_shexp_warm[il][t] = false;
            d.g_pre_fail[il][t] = d.g_shexp_fail[il][t] = false;
        }
    }
    d.dflash.reset();
    cudaFree(d.d_taps); d.d_taps = nullptr;
    d.destroy();
    if (d.ev_t0) { cudaEventDestroy(d.ev_t0); d.ev_t0 = nullptr; }
    if (d.ev_t1) { cudaEventDestroy(d.ev_t1); d.ev_t1 = nullptr; }
    if (d.ev_t2) { cudaEventDestroy(d.ev_t2); d.ev_t2 = nullptr; }
    if (d.ev_t3) { cudaEventDestroy(d.ev_t3); d.ev_t3 = nullptr; }
    if (d.h_disp) { cudaFreeHost(d.h_disp); d.h_disp = nullptr; }
    if (d.d_disp) { cudaFree(d.d_disp); d.d_disp = nullptr; }
    if (d.h_mb) { d.h_mb->abort_flag = 1; cudaFreeHost(d.h_mb); d.h_mb = nullptr; d.d_mb = nullptr; }
    d.cache.shutdown();
    d.cpu_pool.shutdown();
    if (d.d_dense_slab) { cudaFree(d.d_dense_slab); d.d_dense_slab = nullptr; }
    for (int i = 0; i < Impl::N_GDN; ++i) {
        cudaFree(d.d_conv_states[i]); d.d_conv_states[i] = nullptr;
        cudaFree(d.d_ssm_states[i]);  d.d_ssm_states[i] = nullptr;
        cudaFree(d.d_tape_qkvz[i]);   d.d_tape_qkvz[i] = nullptr;
        cudaFree(d.d_tape_qkv_conv[i]); d.d_tape_qkv_conv[i] = nullptr;
        cudaFree(d.d_tape_ba[i]);     d.d_tape_ba[i] = nullptr;
    }
    cudaFree(d.d_gdn_commit_descs); d.d_gdn_commit_descs = nullptr;
    cudaFree(d.d_tmp_conv); d.d_tmp_conv = nullptr;
    cudaFree(d.d_tmp_ssm);  d.d_tmp_ssm = nullptr;
    cudaFree(d.d_ple_hist); d.d_ple_hist = nullptr;
    cudaFree(d.d_ple_ckpt); d.d_ple_ckpt = nullptr;
    for (int t = 0; t < Q4_MAX_VERIFY_T; ++t) { cudaFree(d.d_ple_hist_step[t]); d.d_ple_hist_step[t] = nullptr; }
    cudaFree(d.d_ple_emb); cudaFree(d.d_ple_key); cudaFree(d.d_ple_val);
    cudaFree(d.d_ple_gated); cudaFree(d.d_ple_norm_conv);
    for (int i = 0; i < Impl::N_ATTN; ++i) {
        d.vmm_k[i].release(); d.vmm_v[i].release();
        d.vmm_ix_pooled[i].release();
        cudaFree(d.d_ix_raw_tail[i]); d.d_ix_raw_tail[i] = nullptr;
    }
    cudaFree(d.d_ix_q); cudaFree(d.d_ix_scores); cudaFree(d.d_ix_ids);
    cudaFree(d.d_emb); cudaFree(d.d_res_hc); cudaFree(d.d_mtp_res_hc); cudaFree(d.d_mtp_in_res); cudaFree(d.d_mtp_eh_in);
    cudaFree(d.d_mtp_gu_ptrs); cudaFree(d.d_mtp_dn_ptrs); cudaFree(d.d_mtp_tok_mask); cudaFree(d.d_mtp_n_uniq);
    cudaFree(d.d_cur); cudaFree(d.d_block_out); cudaFree(d.d_xn);
    cudaFree(d.d_lo_inj); cudaFree(d.d_lo_packed); cudaFree(d.d_hc_gate); cudaFree(d.d_inject);
    cudaFree(d.d_qfull); cudaFree(d.d_kcur); cudaFree(d.d_vcur);
    cudaFree(d.d_q); cudaFree(d.d_gate); cudaFree(d.d_attn_pre);
    cudaFree(d.d_qkvz); cudaFree(d.d_ba); cudaFree(d.d_qkv_conv); cudaFree(d.d_out_v);
    cudaFree(d.d_r_logits); cudaFree(d.d_top_idx); cudaFree(d.d_top_w);
    cudaFree(d.d_sg); cudaFree(d.d_su); cudaFree(d.d_sd); cudaFree(d.d_sdot);
    cudaFree(d.d_miss_buf); cudaFree(d.d_logits); d.d_logits = nullptr; d.d_logits_floats = 0;
    cudaFree(d.d_blk_val); cudaFree(d.d_blk_val2); cudaFree(d.d_margin); cudaFree(d.d_blk_idx); cudaFree(d.d_best_tok);
    if (d.h_margin) { cudaFreeHost(d.h_margin); d.h_margin = nullptr; }
    cudaFree(d.d_xq8); cudaFree(d.d_cur_q8k); cudaFree(d.d_moe_xq8); cudaFree(d.d_moe_act); cudaFree(d.d_moe_aq8);
    cudaFree(d.d_gu_ptrs); cudaFree(d.d_dn_ptrs); cudaFree(d.d_tok_mask); cudaFree(d.d_tok_w);
    cudaFreeHost(d.h_emb); cudaFreeHost(d.h_ple_emb); cudaFreeHost(d.h_cur); cudaFreeHost(d.h_miss_out);
    cudaFreeHost(d.h_top_idx); cudaFreeHost(d.h_top_w); cudaFreeHost(d.h_argmax);
    cudaFreeHost(d.h_gu_ptrs); cudaFreeHost(d.h_dn_ptrs); cudaFreeHost(d.h_tok_mask); cudaFreeHost(d.h_tok_w);
    free(d.tok_hist); d.tok_hist = nullptr;
    d.tensors.clear();
    d.f_dense.close(); d.f_expg.close(); d.f_shard1.close(); d.f_ple.close();
}

void LeanLabEngine::reset() {
    Impl &d = *impl_;
    size_t conv_bytes = (size_t)(Q4_SSM_CONV_K - 1) * Q4_SSM_CONV_CH * sizeof(float);
    size_t ssm_bytes  = (size_t)Q4_SSM_NV * Q4_SSM_HD * Q4_SSM_HD * sizeof(float);
    for (int i = 0; i < Impl::N_GDN; ++i) {
        cudaMemsetAsync(d.d_conv_states[i], 0, conv_bytes, d.stream);
        cudaMemsetAsync(d.d_ssm_states[i],  0, ssm_bytes,  d.stream);
    }
    cudaMemsetAsync(d.d_ple_hist, 0, (size_t)Q4_PLE_HIST * Q4_HC_DIM * sizeof(float), d.stream);
    for (int i = 0; i < Impl::N_ATTN; ++i) {
        if (d.vmm_ix_pooled[i].committed_bytes() > 0) {
            cudaMemsetAsync(d.vmm_ix_pooled[i].ptr(), 0, d.vmm_ix_pooled[i].committed_bytes(), d.stream);
        }
        cudaMemsetAsync(d.d_ix_raw_tail[i], 0, (size_t)Q4_IDX_TAIL_RING * Q4_IDX_DIM * sizeof(float), d.stream);
    }
    cudaStreamSynchronize(d.stream);
    // Elastic KV + indexer shrink on reset: release upper slabs and return VRAM back to ExpertCache!
    const int init_pos = std::max(1, std::min(d.cfg.max_ctx, d.cfg.init_ctx > 0 ? d.cfg.init_ctx : 2048));
    const size_t init_k = (size_t)(init_pos + 16) * q4_k_row_bytes(d.cfg.kv_mode);
    const size_t init_v = (size_t)(init_pos + 16) * q4_v_row_bytes(d.cfg.kv_mode);
    const size_t init_ix = q4_ix_pooled_bytes(init_pos + 16);
    bool shrank_kv = false;
    for (int i = 0; i < Impl::N_ATTN; ++i) {
        const size_t prev_k = d.vmm_k[i].committed_bytes();
        const size_t prev_v = d.vmm_v[i].committed_bytes();
        const size_t prev_ix = d.vmm_ix_pooled[i].committed_bytes();
        (void)d.vmm_k[i].shrink_to(init_k);
        (void)d.vmm_v[i].shrink_to(init_v);
        (void)d.vmm_ix_pooled[i].shrink_to(init_ix);
        if (d.vmm_k[i].committed_bytes() < prev_k || d.vmm_v[i].committed_bytes() < prev_v ||
            d.vmm_ix_pooled[i].committed_bytes() < prev_ix) {
            shrank_kv = true;
        }
    }
    if (shrank_kv) {
        d.cache.reclaim_tail_bytes(d.stream, d.copy_stream, (size_t)d.cfg.reserve_mib << 20);
    }
    if (d.tok_hist) memset(d.tok_hist, 0, (size_t)d.cfg.max_ctx * sizeof(int32_t));
    d.suffix_drafter.reset();
    d.policy.reset();
    if (d.dflash) d.dflash->reset();
    d.pending_n = 0;
    d.pending_pos = -1;
    d.pending_is_lookup = false;
    d.pending_match_len = 0;
    d.pending_draft_ms = 0.0;
    d.mtp_cells = 0;
    d.verify_failed = false;
}

void LeanLabEngine::clear_pending() {
    Impl &d = *impl_;
    d.pending_n = 0;
    d.pending_pos = -1;
    d.pending_is_lookup = false;
    d.pending_match_len = 0;
    d.pending_draft_ms = 0.0;
}

bool LeanLabEngine::forward_verify(const int32_t *tokens, int T, int pos0,
                                   int32_t *argmax_out, float *logits_out,
                                   const LayerHooks *hooks) {
    if (T < 1 || T > Q4_MAX_VERIFY_T || pos0 + T >= impl_->cfg.max_ctx) return false;
    Impl &d = *impl_;
    if (!d.ensure_kv_pos(pos0 + T)) return false;
    // Guarantee any async expert admissions queued in the previous tick are visible on d.stream
    if (d.cfg.admit_max > 0) d.cache.wait_admits(d.stream);

    // Head-in-graph slot is used for greedy decode and the final prefill chunk (argmax only).
    // Sampled/speculative paths (logits_out != nullptr) use the no-head slot + post-done head.
    const bool head_in_graph = (argmax_out != nullptr && logits_out == nullptr);
    const bool graph_fail = head_in_graph ? d.g_verify_head_fail[T] : d.g_verify_nohead_fail[T];

    // Phase 1.5: Whole-model verify CUDA Graph + mapped zero-copy doorbell
    if (d.cfg.use_graph && d.cfg.use_doorbell && d.h_mb && d.d_mb && !hooks && !graph_fail) {
        runtime::GraphHandle &gexec = head_in_graph ? d.g_verify_head[T] : d.g_verify_nohead[T];
        bool &gwarm = head_in_graph ? d.g_verify_head_warm[T] : d.g_verify_nohead_warm[T];
        bool &gfail = head_in_graph ? d.g_verify_head_fail[T] : d.g_verify_nohead_fail[T];
        if (!gwarm) {
            gwarm = true; // warm up lazy smem attrs / kernels eagerly once
        } else {
            if (!gexec) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    auto *dm = d.d_mb;
                    dense_hc_init(dm->emb, d.d_res_hc, T, d.stream);
                    dense_ple_save_ckpt(d.d_ple_hist, d.d_ple_ckpt, d.stream);
                    for (int il = 0; il < Q4_N_LAYERS; ++il) {
                        const LayerWeights &L = d.layers[il];
                        const int tag = il + 1;
                        if (L.is_ple) {
                            dense_quant_q8_1(dm->ple_emb, d.d_xq8, Q4_PLE_DIM, T, d.stream);
                            dense_gemv(L.ple_key,   dm->ple_emb, d.d_xq8, d.d_ple_key, T, d.stream);
                            dense_gemv(L.ple_value, dm->ple_emb, d.d_xq8, d.d_ple_val, T, d.stream);
                            if (T == 1) {
                                dense_ple_norm_gate_conv(d.d_ple_key, d.d_ple_val, d.d_res_hc,
                                                         (const float *)L.ple_norm_k.dev,
                                                         (const float *)L.ple_norm_q.dev,
                                                         (const float *)L.ple_norm_c.dev,
                                                         L.ple_conv1d.dev, L.ple_conv1d.qtype,
                                                         d.d_ple_gated, d.d_ple_norm_conv,
                                                         d.d_ple_hist, d.d_res_hc, 1, d.stream);
                            } else {
                                for (int t = 0; t < T; ++t) {
                                    dense_ple_norm_gate_conv(d.d_ple_key + (size_t)t * Q4_HC_DIM,
                                                             d.d_ple_val + (size_t)t * Q4_N_EMBD,
                                                             d.d_res_hc  + (size_t)t * Q4_HC_DIM,
                                                             (const float *)L.ple_norm_k.dev,
                                                             (const float *)L.ple_norm_q.dev,
                                                             (const float *)L.ple_norm_c.dev,
                                                             L.ple_conv1d.dev, L.ple_conv1d.qtype,
                                                             d.d_ple_gated     + (size_t)t * Q4_HC_DIM,
                                                             d.d_ple_norm_conv + (size_t)t * Q4_HC_DIM,
                                                             d.d_ple_hist,
                                                             d.d_res_hc        + (size_t)t * Q4_HC_DIM,
                                                             1, d.stream);
                                    dense_ple_save_ckpt(d.d_ple_hist, d.d_ple_hist_step[t], d.stream);
                                }
                            }
                        }
                        const bool prenorm_attn = d.cfg.use_hc_fuse && (il >= 2);
                        if (L.is_attn) {
                            if (prenorm_attn) {
                                dense_hc_mix_prenorm(d.d_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                                                     d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
                            } else {
                                dense_hc_mix(d.d_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                                             d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
                            }
                            d.tap(il, d.d_cur, T, d.verify_taps());
                            dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
                            dense_gemv(L.attn_q, d.d_cur, d.d_xq8, d.d_qfull, T, d.stream);
                            dense_gemv(L.attn_k, d.d_cur, d.d_xq8, d.d_kcur,  T, d.stream);
                            dense_gemv(L.attn_v, d.d_cur, d.d_xq8, d.d_vcur,  T, d.stream);
                            attn_prep_rope_kv_devpos(d.d_qfull, d.d_kcur, d.d_vcur,
                                                     (const float *)L.attn_q_norm.dev, (const float *)L.attn_k_norm.dev,
                                                     d.d_q, d.d_gate,
                                                     d.vmm_k[L.attn_idx].ptr(), d.vmm_v[L.attn_idx].ptr(),
                                                     d.cfg.kv_mode, (const int *)&dm->pos0, T, il, d.stream);
                            qsa_indexer_and_attn_devpos(L.attn_idx, d.d_cur, L.ix_q_proj, L.ix_k_proj,
                                                        (const float *)L.ix_q_norm.dev, (const float *)L.ix_k_norm.dev,
                                                        d.ix_pooled_ptr(L.attn_idx), d.d_ix_raw_tail[L.attn_idx],
                                                        d.d_ix_q, d.d_ix_scores, d.d_ix_ids,
                                                        d.vmm_k[L.attn_idx].ptr(), d.vmm_v[L.attn_idx].ptr(),
                                                        d.cfg.kv_mode, d.d_q, d.d_gate, d.d_attn_pre,
                                                        (const int *)&dm->pos0, T, d.cfg.max_ctx, il, d.stream);
                            dense_quant_q8_1(d.d_attn_pre, d.d_xq8, Q4_N_HEADS * Q4_HEAD_DIM, T, d.stream);
                            dense_gemv(L.attn_output, d.d_attn_pre, d.d_xq8, d.d_block_out, T, d.stream);
                            if (d.cfg.use_hc_fuse) {
                                dense_hc_combine_norm(d.d_res_hc, d.d_block_out, d.d_inject, L.hc_ffn_norm, d.d_xn, T, d.stream);
                            } else {
                                dense_hc_combine(d.d_res_hc, d.d_block_out, d.d_inject, T, d.stream);
                            }
                        } else {
                            if (prenorm_attn) {
                                dense_hc_mix_prenorm(d.d_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                                                     d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
                            } else {
                                dense_hc_mix(d.d_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                                             d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
                            }
                            d.tap(il, d.d_cur, T, d.verify_taps());
                            dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
                            // Write directly into GDN verify tape (eliminates 60 D2D memcpy/step!)
                            dense_gemv(L.attn_qkv_gate,  d.d_cur, d.d_xq8, d.d_tape_qkvz[L.gdn_idx], T, d.stream);
                            dense_gemv(L.ssm_beta_alpha, d.d_cur, d.d_xq8, d.d_tape_ba[L.gdn_idx],   T, d.stream);
                            // Pass nullptr for tmp_conv/tmp_ssm (eliminates 63 MiB/step of unused writes!)
                            gdn_verify_forward(L.gdn_idx, d.d_tape_qkvz[L.gdn_idx], d.d_tape_ba[L.gdn_idx],
                                               (const float *)L.ssm_conv1d.dev,
                                               (const float *)L.ssm_a.dev,
                                               (const float *)L.ssm_dt_bias.dev,
                                               (const float *)L.ssm_norm.dev,
                                               d.d_conv_states[L.gdn_idx],
                                               d.d_ssm_states[L.gdn_idx],
                                               nullptr, nullptr,
                                               d.d_tape_qkv_conv[L.gdn_idx],
                                               d.d_out_v, T, d.stream);
                            dense_quant_q8_1(d.d_out_v, d.d_xq8, Q4_SSM_Z_DIM, T, d.stream);
                            dense_gemv(L.ssm_out, d.d_out_v, d.d_xq8, d.d_block_out, T, d.stream);
                            if (d.cfg.use_hc_fuse) {
                                dense_hc_combine_norm(d.d_res_hc, d.d_block_out, d.d_inject, L.hc_ffn_norm, d.d_xn, T, d.stream);
                            } else {
                                dense_hc_combine(d.d_res_hc, d.d_block_out, d.d_inject, T, d.stream);
                            }
                        }
                        if (d.cfg.use_hc_fuse) {
                            dense_hc_mix_prenorm(d.d_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                                                 d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
                        } else {
                            dense_hc_mix(d.d_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                                         d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
                        }
                        dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
                        dense_gemv(L.ffn_gate_inp, d.d_cur, d.d_xq8, d.d_r_logits, T, d.stream);
                        dense_router_topk(d.d_r_logits, d.d_top_idx, d.d_top_w, T, d.stream);
                        cudaMemcpyAsync(dm->top_idx, d.d_top_idx, (size_t)T * Q4_K_USED * sizeof(int),   cudaMemcpyDeviceToHost, d.stream);
                        cudaMemcpyAsync(dm->top_w,   d.d_top_w,   (size_t)T * Q4_K_USED * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
                        if (d.cfg.q8k_d2h && !d.layer_needs_q80[il]) {
                            dense_quant_q8_K(d.d_cur, d.d_cur_q8k, Q4_N_EMBD, T, d.stream);
                            cudaMemcpyAsync(dm->cur_q8k, d.d_cur_q8k, (size_t)T * (Q4_N_EMBD / 256) * sizeof(DenseQ8KBlock), cudaMemcpyDeviceToHost, d.stream);
                        } else {
                            cudaMemcpyAsync(dm->cur, d.d_cur, (size_t)T * Q4_N_EMBD * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
                        }
                        dense_ring_doorbell(&dm->ready_layer, tag, d.stream);

                        if (!dense_shexp_fused(L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_gate_inp_shexp, L.ffn_down_shexp,
                                               d.d_cur, d.d_xq8, reinterpret_cast<DenseQ81Block *>(d.d_sg),
                                               d.d_sdot, d.d_block_out, T, d.stream)) {
                            dense_gemv(L.ffn_gate_shexp, d.d_cur, d.d_xq8, d.d_sg, T, d.stream);
                            dense_gemv(L.ffn_up_shexp,   d.d_cur, d.d_xq8, d.d_su, T, d.stream);
                            dense_swiglu_shexp_set(d.d_sg, d.d_su, d.d_sg, Q4_INTER, T, d.stream);
                            dense_gemv(L.ffn_gate_inp_shexp, d.d_cur, d.d_xq8, d.d_sdot, T, d.stream);
                            dense_quant_q8_1(d.d_sg, d.d_xq8, Q4_INTER, T, d.stream);
                            dense_gemv(L.ffn_down_shexp, d.d_sg, d.d_xq8, d.d_sd, T, d.stream);
                            dense_shexp_set_block_out(d.d_sd, d.d_sdot, d.d_block_out, T, d.stream);
                        }

                        dense_wait_doorbell(&dm->hits_go, tag, &dm->abort_flag, d.stream, d.cfg.doorbell_sleep_ns);
                        moe_launch_quant_q8_1(d.d_cur, d.d_moe_xq8, Q4_N_EMBD, T, d.stream);
                        moe_launch_grouped_hits_devn(d.expg_hdr.layers[il],
                                                     dm->gu_ptrs, dm->dn_ptrs, dm->tok_mask, dm->tok_w,
                                                     d.d_moe_xq8, d.d_cur, d.d_moe_act, d.d_moe_aq8,
                                                     d.d_block_out, &dm->n_uniq, T, d.stream, T * Q4_K_USED);
                        dense_wait_doorbell(&dm->miss_go, tag, &dm->abort_flag, d.stream, d.cfg.doorbell_sleep_ns);
                        if (d.cfg.pcie_miss_min > 0) {
                            moe_launch_grouped_hits_devn(d.expg_hdr.layers[il],
                                                         dm->pcie_gu_ptrs, dm->pcie_dn_ptrs, dm->pcie_tok_mask, dm->pcie_tok_w,
                                                         d.d_moe_xq8, d.d_cur, d.d_moe_act, d.d_moe_aq8,
                                                         d.d_block_out, &dm->n_pcie, T, d.stream, Impl::PCIE_SLOTS);
                        }
                        dense_add_vec_if(d.d_block_out, dm->miss_out, &dm->n_miss, Q4_N_EMBD, T, d.stream);
                        if (d.cfg.use_hc_fuse && il != 0) {
                            const DevTensor &next_wn = (il + 1 < Q4_N_LAYERS) ? d.layers[il + 1].hc_attn_norm : d.out_hc_norm;
                            dense_hc_combine_norm(d.d_res_hc, d.d_block_out, d.d_inject, next_wn, d.d_xn, T, d.stream);
                        } else {
                            dense_hc_combine(d.d_res_hc, d.d_block_out, d.d_inject, T, d.stream);
                        }
                    }
                    if (head_in_graph) {
                        if (d.cfg.use_hc_fuse) {
                            dense_hc_mix_prenorm(d.d_res_hc, d.out_hc_norm, d.out_hc_down, d.out_hc_up,
                                                 d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, T, d.stream, d.d_xq8);
                        } else {
                            dense_hc_mix(d.d_res_hc, d.out_hc_norm, d.out_hc_down, d.out_hc_up,
                                         d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, T, d.stream, d.d_xq8);
                        }
                        dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
                        dense_gemv(d.out_weight, d.d_cur, d.d_xq8, d.d_logits, T, d.stream);
                        dense_argmax(d.d_logits, d.d_blk_val, d.d_blk_idx, d.d_best_tok, T, Q4_VOCAB, d.stream);
                        cudaMemcpyAsync(dm->argmax, d.d_best_tok, (size_t)T * sizeof(int), cudaMemcpyDeviceToHost, d.stream);
                    }
                    dense_ring_doorbell(&dm->done_flag, 1, d.stream);

                    cudaError_t ee = cudaStreamEndCapture(d.stream, &graph);
                    if (ee == cudaSuccess && graph && gexec.instantiate(graph)) {
                        cudaGraphDestroy(graph);
                    } else {
                        if (graph) cudaGraphDestroy(graph);
                        (void)cudaGetLastError();
                        gexec.reset();
                        gfail = true;
                        fprintf(stderr, "[leanlab] g_verify_%s[%d] capture failed; using per-layer fallback\n",
                                head_in_graph ? "head" : "nohead", T);
                    }
                } else {
                    (void)cudaGetLastError();
                    gfail = true;
                }
            }

            if (gexec) {
                d.last_verify_T = T;
                for (int t = 0; t < T; ++t) {
                    d.tok_hist[pos0 + t] = tokens[t];
                    host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off,
                                     d.dense_hdr.tok_embd_qtype, Q4_N_EMBD, tokens[t],
                                     d.h_mb->emb + t * Q4_N_EMBD);
                }
                bool kicked_ple = (Q4_PLE_LAYER > 0 && d.layers[Q4_PLE_LAYER].is_ple);
                if (kicked_ple) d.kick_ple(tokens, pos0, T);
            d.h_mb->n_pcie = 0;
            d.h_mb->pos0        = pos0;
                d.h_mb->abort_flag  = 0;
                d.h_mb->ready_layer = 0;
                d.h_mb->hits_go     = 0;
                d.h_mb->miss_go     = 0;
                d.h_mb->done_flag   = 0;
                std::atomic_thread_fence(std::memory_order_release);
                if (d.cfg.prof) d.prof_calls++;

                (void)gexec.launch(d.stream);

                auto spin_wait = [&](volatile int *flag, int val) -> bool {
                    return runtime::DoorbellSpin::wait(flag, val, &d.h_mb->abort_flag);
                };

                for (int il = 0; il < Q4_N_LAYERS; ++il) {
                    const int tag = il + 1;
                    double tr0 = d.cfg.prof ? now_ms() : 0.0;
                    if (!spin_wait(&d.h_mb->ready_layer, tag)) { cudaStreamSynchronize(d.stream); return false; }
                    if (d.cfg.prof) d.prof_rw_ms += (now_ms() - tr0);

                    if (il == 0 && kicked_ple) {
                        double tp0 = d.cfg.prof ? now_ms() : 0.0;
                        d.wait_ple();
                        memcpy(d.h_mb->ple_emb, d.h_ple_emb, (size_t)T * Q4_PLE_DIM * sizeof(float));
                        if (d.cfg.prof) d.prof_ple_ms += (now_ms() - tp0);
                    }

                    if (d.cfg.record_profile) d.cache.record_routes(il, d.h_mb->top_idx, T * Q4_K_USED);
                    int n_uniq_hits = 0, n_miss_total = 0;
                    int miss_ids[Q4_MAX_VERIFY_T * Q4_K_USED];
                    float miss_w[Q4_MAX_VERIFY_T * Q4_K_USED];
                    int hit_exp_ids[Q4_MAX_VERIFY_T * Q4_K_USED];
                    for (int t = 0; t < T; ++t) {
                        for (int k = 0; k < Q4_K_USED; ++k) {
                            int ex = d.h_mb->top_idx[t * Q4_K_USED + k];
                            float w = d.h_mb->top_w[t * Q4_K_USED + k];
                            int si = d.cache.lookup_slot(il, ex, d.cache_touch);
                            if (si >= 0) {
                                int found = -1;
                                for (int u = 0; u < n_uniq_hits; ++u) {
                                    if (hit_exp_ids[u] == ex) { found = u; break; }
                                }
                                if (found < 0) {
                                    found = n_uniq_hits++;
                                    hit_exp_ids[found] = ex;
                                    d.h_mb->gu_ptrs[found] = d.cache.slot_gu(si);
                                    d.h_mb->dn_ptrs[found] = d.cache.slot_dn(si, il);
                                    d.h_mb->tok_mask[found] = 0;
                                    for (int tt = 0; tt < T; ++tt) d.h_mb->tok_w[found * T + tt] = 0.0f;
                                }
                                d.h_mb->tok_mask[found] |= (1u << t);
                                d.h_mb->tok_w[found * T + t] += w;
                                miss_ids[t * Q4_K_USED + k] = -1;
                                miss_w[t * Q4_K_USED + k] = 0.0f;
                            } else {
                                miss_ids[t * Q4_K_USED + k] = ex;
                                miss_w[t * Q4_K_USED + k] = w;
                                n_miss_total++;
                            }
                        }
                    }
                    d.h_mb->n_uniq = n_uniq_hits;
                    if (n_miss_total == 0) {
                        // Zero CPU/PCIe misses: publish miss completion before hits_go so the
                        // GPU's miss_go doorbell wait returns without polling/sleeping.
                        d.h_mb->n_pcie = 0;
                        d.h_mb->n_miss = 0;
                        d.h_mb->miss_go = tag;
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    d.h_mb->hits_go = tag;

                    int n_pcie_dispatched = 0;
                    int cpu_miss_total = n_miss_total;
                    const bool opt9_cache = runtime::env_on(runtime::kEnvOpt9Cache, true);
                    if (n_miss_total > 0) {
                        int uniq_miss_ex[Q4_MAX_VERIFY_T * Q4_K_USED];
                        float uniq_miss_w[Q4_MAX_VERIFY_T * Q4_K_USED];
                        uint32_t uniq_miss_mask[Q4_MAX_VERIFY_T * Q4_K_USED];
                        int n_um = 0;
                        for (int mk = 0; mk < T * Q4_K_USED; ++mk) {
                            int ex = miss_ids[mk];
                            if (ex < 0) continue;
                            int t_mk = mk / Q4_K_USED;
                            int f = -1;
                            for (int u = 0; u < n_um; ++u) if (uniq_miss_ex[u] == ex) { f = u; break; }
                            if (f < 0) {
                                uniq_miss_ex[n_um] = ex;
                                uniq_miss_w[n_um] = miss_w[mk];
                                uniq_miss_mask[n_um] = (1u << t_mk);
                                n_um++;
                            } else {
                                uniq_miss_w[f] += miss_w[mk];
                                uniq_miss_mask[f] |= (1u << t_mk);
                            }
                        }

                        // Optional PCIe miss split: DMA 1 heaviest unique miss while CPU computes the rest!
                        if (d.cfg.pcie_miss_min > 0 && n_um >= d.cfg.pcie_miss_min &&
                            d.expg_hdr.layers[il].slot_bytes <= Impl::PCIE_STAGE_BYTES) {
                            int bu = -1; float bw = -1.0f;
                            for (int u = 0; u < n_um; ++u) {
                                if (uniq_miss_w[u] > bw) { bw = uniq_miss_w[u]; bu = u; }
                            }
                            if (bu >= 0) {
                                const int ex_p = uniq_miss_ex[bu];
                                const auto &ld = d.expg_hdr.layers[il];
                                const uint8_t *src = d.f_expg.ptr + ld.file_offset + (size_t)ex_p * ld.slot_bytes;
                                if (!d.f_expg.pinned) {
                                    memcpy(d.h_pcie_stage[0], src, ld.slot_bytes);
                                    src = d.h_pcie_stage[0];
                                }
                                cudaMemcpyAsync(d.d_pcie_scratch[0], src, ld.slot_bytes,
                                                cudaMemcpyHostToDevice, d.copy_stream);
                                cudaEventRecord(d.ev_pcie[0], d.copy_stream);
                                d.h_mb->pcie_gu_ptrs[0] = d.d_pcie_scratch[0];
                                d.h_mb->pcie_dn_ptrs[0] = d.d_pcie_scratch[0] + ld.gu_slot_bytes;
                                d.h_mb->pcie_tok_mask[0] = uniq_miss_mask[bu];
                                for (int tt = 0; tt < T; ++tt) d.h_mb->pcie_tok_w[tt] = 0.0f;
                                for (int mk = 0; mk < T * Q4_K_USED; ++mk) {
                                    if (miss_ids[mk] == ex_p) {
                                        d.h_mb->pcie_tok_w[mk / Q4_K_USED] += miss_w[mk];
                                        miss_ids[mk] = -1;
                                        miss_w[mk] = 0.0f;
                                        cpu_miss_total--;
                                    }
                                }
                                n_pcie_dispatched = 1;
                            }
                        }

                        const bool admit_overlap = runtime::env_on(runtime::kEnvAdmitOverlap, false);
                        auto admit_top_misses = [&]() {
                            const int max_admit = (d.cfg.admit_max <= 0) ? 0 : ((T >= 2) ? d.cfg.admit_max : 1);
                            if (max_admit > 0) {
                                for (int a = 0; a < max_admit && a < n_um; ++a) {
                                    int bu = -1; float bw = -1.0f;
                                    for (int u = 0; u < n_um; ++u) if (uniq_miss_ex[u] >= 0 && uniq_miss_w[u] > bw) { bw = uniq_miss_w[u]; bu = u; }
                                    if (bu < 0) break;
                                    int ex = uniq_miss_ex[bu]; uniq_miss_ex[bu] = -1;
                                    if (!d.cache.admit_async(il, ex, d.copy_stream)) break;
                                }
                            }
                        };
                        if (admit_overlap && !opt9_cache) {
                            // Queue admission DMAs after ev_pcie[0] is recorded (so
                            // cudaEventSynchronize(ev_pcie[0]) waits only for the PCIe miss
                            // copy) but before CPU miss evaluation, overlapping admission
                            // DMA with CPU work. ExpertCache victim selection skips slots
                            // touched in the current/previous tick, and wait_admits() orders
                            // ev_admit_ before d.stream on the next tick.
                            admit_top_misses();
                        }
                        if (cpu_miss_total > 0) {
                            double tc0 = d.cfg.prof ? now_ms() : 0.0;
                            if (d.cfg.q8k_d2h && !d.layer_needs_q80[il]) {
                                d.cpu_pool.eval_misses_q8k(il, d.h_mb->cur_q8k, T, miss_ids, miss_w, d.h_mb->miss_out);
                            } else {
                                d.cpu_pool.eval_misses(il, d.h_mb->cur, T, miss_ids, miss_w, d.h_mb->miss_out);
                            }
                            if (d.cfg.prof) d.prof_cpu_ms += (now_ms() - tc0);
                        }
                        if (n_pcie_dispatched > 0) {
                            cudaEventSynchronize(d.ev_pcie[0]);
                        }
                        if (opt9_cache) {
                            // Opt 9: publish miss_go to the GPU BEFORE the host
                            // admission memcpy so admission latency is hidden.
                            d.h_mb->n_pcie = n_pcie_dispatched;
                            d.h_mb->n_miss = cpu_miss_total;
                            std::atomic_thread_fence(std::memory_order_release);
                            d.h_mb->miss_go = tag;
                            admit_top_misses();
                        } else if (!admit_overlap) {
                            admit_top_misses();
                        }
                    }
                    if (n_miss_total > 0 && !opt9_cache) {
                        d.h_mb->n_pcie = n_pcie_dispatched;
                        d.h_mb->n_miss = cpu_miss_total;
                        std::atomic_thread_fence(std::memory_order_release);
                        d.h_mb->miss_go = tag;
                    }
                }
                if (!spin_wait(&d.h_mb->done_flag, 1)) {
                    cudaStreamSynchronize(d.stream);
                    d.check_cuda("forward_verify_graph_done");
                    return false;
                }
                if (head_in_graph) {
                    // argmax was copied into dm->argmax inside the graph before the done doorbell.
                    if (argmax_out) {
                        for (int t = 0; t < T; ++t) argmax_out[t] = d.h_mb->argmax[t];
                    }
                } else if (argmax_out || logits_out) {
                    if (d.cfg.use_hc_fuse) {
                        dense_hc_mix_prenorm(d.d_res_hc, d.out_hc_norm, d.out_hc_down, d.out_hc_up,
                                             d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, T, d.stream, d.d_xq8);
                    } else {
                        dense_hc_mix(d.d_res_hc, d.out_hc_norm, d.out_hc_down, d.out_hc_up,
                                     d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, T, d.stream, d.d_xq8);
                    }
                    dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
                    dense_gemv(d.out_weight, d.d_cur, d.d_xq8, d.d_logits, T, d.stream);
                    if (logits_out) {
                        cudaMemcpyAsync(logits_out, d.d_logits, (size_t)T * Q4_VOCAB * sizeof(float),
                                        cudaMemcpyDeviceToHost, d.stream);
                    }
                    if (argmax_out) {
                        dense_argmax(d.d_logits, d.d_blk_val, d.d_blk_idx, d.d_best_tok, T, Q4_VOCAB, d.stream);
                        cudaMemcpyAsync(d.h_argmax, d.d_best_tok, (size_t)T * sizeof(int), cudaMemcpyDeviceToHost, d.stream);
                    }
                    cudaStreamSynchronize(d.stream);
                    if (argmax_out) {
                        for (int t = 0; t < T; ++t) argmax_out[t] = d.h_argmax[t];
                    }
                    d.check_cuda("forward_verify_graph_head");
                }
                d.check_cuda("forward_verify_graph");
                return d.last_cuda_err == cudaSuccess;
            }
        }
    }

    for (int t = 0; t < T; ++t) {
        d.tok_hist[pos0 + t] = tokens[t];
        host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off,
                         d.dense_hdr.tok_embd_qtype, Q4_N_EMBD, tokens[t],
                         d.h_emb + t * Q4_N_EMBD);
    }
    cudaMemcpyAsync(d.d_emb, d.h_emb, (size_t)T * Q4_N_EMBD * sizeof(float), cudaMemcpyHostToDevice, d.stream);
    dense_hc_init(d.d_emb, d.d_res_hc, T, d.stream);

    // Save tiny PLE conv history (~290 KiB) so verify can cleanly roll back if needed
    d.last_verify_T = T;
    dense_ple_save_ckpt(d.d_ple_hist, d.d_ple_ckpt, d.stream);

    // Overlap PLE n-gram host gather with Layer 0 GPU compute on persistent core-15 thread!
    bool kicked_ple = false;
    if (Q4_PLE_LAYER > 0 && d.layers[Q4_PLE_LAYER].is_ple) {
        d.kick_ple(tokens, pos0, T);
        kicked_ple = true;
    }

    if (d.cfg.prof) d.prof_calls++;
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        const LayerWeights &L = d.layers[il];

        if (L.is_ple) {
            double tp0 = d.cfg.prof ? now_ms() : 0.0;
            if (kicked_ple) {
                d.wait_ple();
            } else {
                for (int t = 0; t < T; ++t) {
                    d.compute_ple_host(tokens[t], pos0 + t, d.h_ple_emb + t * Q4_PLE_DIM);
                }
            }
            if (d.cfg.prof) d.prof_ple_ms += (now_ms() - tp0);
            cudaMemcpyAsync(d.d_ple_emb, d.h_ple_emb, (size_t)T * Q4_PLE_DIM * sizeof(float),
                            cudaMemcpyHostToDevice, d.stream);
            dense_quant_q8_1(d.d_ple_emb, d.d_xq8, Q4_PLE_DIM, T, d.stream);
            dense_gemv(L.ple_key,   d.d_ple_emb, d.d_xq8, d.d_ple_key, T, d.stream);
            dense_gemv(L.ple_value, d.d_ple_emb, d.d_xq8, d.d_ple_val, T, d.stream);
            if (T == 1) {
                dense_ple_norm_gate_conv(d.d_ple_key, d.d_ple_val, d.d_res_hc,
                                         (const float *)L.ple_norm_k.dev,
                                         (const float *)L.ple_norm_q.dev,
                                         (const float *)L.ple_norm_c.dev,
                                         L.ple_conv1d.dev, L.ple_conv1d.qtype,
                                         d.d_ple_gated, d.d_ple_norm_conv,
                                         d.d_ple_hist, d.d_res_hc, 1, d.stream);
            } else {
                for (int t = 0; t < T; ++t) {
                    dense_ple_norm_gate_conv(d.d_ple_key + (size_t)t * Q4_HC_DIM,
                                             d.d_ple_val + (size_t)t * Q4_N_EMBD,
                                             d.d_res_hc  + (size_t)t * Q4_HC_DIM,
                                             (const float *)L.ple_norm_k.dev,
                                             (const float *)L.ple_norm_q.dev,
                                             (const float *)L.ple_norm_c.dev,
                                             L.ple_conv1d.dev, L.ple_conv1d.qtype,
                                             d.d_ple_gated     + (size_t)t * Q4_HC_DIM,
                                             d.d_ple_norm_conv + (size_t)t * Q4_HC_DIM,
                                             d.d_ple_hist,
                                             d.d_res_hc        + (size_t)t * Q4_HC_DIM,
                                             1, d.stream);
                    dense_ple_save_ckpt(d.d_ple_hist, d.d_ple_hist_step[t], d.stream);
                }
            }
        }

        if (d.cfg.prof && il == 10) cudaEventRecord(d.ev_t0, d.stream);
        if (L.is_attn) {
            dense_hc_mix(d.d_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                         d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
            d.tap(il, d.d_cur, T, d.verify_taps());
            dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
            dense_gemv(L.attn_q, d.d_cur, d.d_xq8, d.d_qfull, T, d.stream);
            dense_gemv(L.attn_k, d.d_cur, d.d_xq8, d.d_kcur,  T, d.stream);
            dense_gemv(L.attn_v, d.d_cur, d.d_xq8, d.d_vcur,  T, d.stream);
            attn_prep_rope_kv(d.d_qfull, d.d_kcur, d.d_vcur,
                              (const float *)L.attn_q_norm.dev, (const float *)L.attn_k_norm.dev,
                              d.d_q, d.d_gate,
                              d.vmm_k[L.attn_idx].ptr(), d.vmm_v[L.attn_idx].ptr(),
                              d.cfg.kv_mode, pos0, T, il, d.stream);
            qsa_indexer_and_attn(L.attn_idx, d.d_cur, L.ix_q_proj, L.ix_k_proj,
                                 (const float *)L.ix_q_norm.dev, (const float *)L.ix_k_norm.dev,
                                 d.ix_pooled_ptr(L.attn_idx), d.d_ix_raw_tail[L.attn_idx],
                                 d.d_ix_q, d.d_ix_scores, d.d_ix_ids,
                                 d.vmm_k[L.attn_idx].ptr(), d.vmm_v[L.attn_idx].ptr(),
                                 d.cfg.kv_mode, d.d_q, d.d_gate, d.d_attn_pre,
                                 pos0, T, d.cfg.max_ctx, il, d.stream);
            dense_quant_q8_1(d.d_attn_pre, d.d_xq8, Q4_N_HEADS * Q4_HEAD_DIM, T, d.stream);
            dense_gemv(L.attn_output, d.d_attn_pre, d.d_xq8, d.d_block_out, T, d.stream);
            dense_hc_combine(d.d_res_hc, d.d_block_out, d.d_inject, T, d.stream);

            dense_hc_mix(d.d_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                         d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
            dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
            dense_gemv(L.ffn_gate_inp, d.d_cur, d.d_xq8, d.d_r_logits, T, d.stream);
            dense_router_topk(d.d_r_logits, d.d_top_idx, d.d_top_w, T, d.stream);
            cudaMemcpyAsync(d.h_top_idx, d.d_top_idx, (size_t)T * Q4_K_USED * sizeof(int),   cudaMemcpyDeviceToHost, d.stream);
            cudaMemcpyAsync(d.h_top_w,   d.d_top_w,   (size_t)T * Q4_K_USED * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
            cudaMemcpyAsync(d.h_cur,     d.d_cur,     (size_t)T * Q4_N_EMBD * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
        } else {
            auto run_pre_router = [&]() {
                dense_hc_mix(d.d_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                             d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
                d.tap(il, d.d_cur, T, d.verify_taps());
                dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
                dense_gemv(L.attn_qkv_gate,  d.d_cur, d.d_xq8, d.d_tape_qkvz[L.gdn_idx], T, d.stream);
                dense_gemv(L.ssm_beta_alpha, d.d_cur, d.d_xq8, d.d_tape_ba[L.gdn_idx],   T, d.stream);
                gdn_verify_forward(L.gdn_idx, d.d_tape_qkvz[L.gdn_idx], d.d_tape_ba[L.gdn_idx],
                                   (const float *)L.ssm_conv1d.dev,
                                   (const float *)L.ssm_a.dev,
                                   (const float *)L.ssm_dt_bias.dev,
                                   (const float *)L.ssm_norm.dev,
                                   d.d_conv_states[L.gdn_idx],
                                   d.d_ssm_states[L.gdn_idx],
                                   nullptr, nullptr,
                                   d.d_tape_qkv_conv[L.gdn_idx],
                                   d.d_out_v, T, d.stream);
                dense_quant_q8_1(d.d_out_v, d.d_xq8, Q4_SSM_Z_DIM, T, d.stream);
                dense_gemv(L.ssm_out, d.d_out_v, d.d_xq8, d.d_block_out, T, d.stream);
                dense_hc_combine(d.d_res_hc, d.d_block_out, d.d_inject, T, d.stream);
                dense_hc_mix(d.d_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                             d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, T, d.stream, d.d_xq8);
                dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
                dense_gemv(L.ffn_gate_inp, d.d_cur, d.d_xq8, d.d_r_logits, T, d.stream);
                dense_router_topk(d.d_r_logits, d.d_top_idx, d.d_top_w, T, d.stream);
                cudaMemcpyAsync(d.h_top_idx, d.d_top_idx, (size_t)T * Q4_K_USED * sizeof(int),   cudaMemcpyDeviceToHost, d.stream);
                cudaMemcpyAsync(d.h_top_w,   d.d_top_w,   (size_t)T * Q4_K_USED * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
                cudaMemcpyAsync(d.h_cur,     d.d_cur,     (size_t)T * Q4_N_EMBD * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
            };
            d.launch_or_capture(d.g_pre[il][T], d.g_pre_warm[il][T], d.g_pre_fail[il][T], run_pre_router);
        }
        cudaEventRecord(d.ev_router, d.stream);
        if (d.cfg.prof && il == 10) cudaEventRecord(d.ev_t1, d.stream);

        auto run_shexp = [&]() {
            if (!dense_shexp_fused(L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_gate_inp_shexp, L.ffn_down_shexp,
                                   d.d_cur, d.d_xq8, reinterpret_cast<DenseQ81Block *>(d.d_sg),
                                   d.d_sdot, d.d_block_out, T, d.stream)) {
                dense_gemv(L.ffn_gate_shexp, d.d_cur, d.d_xq8, d.d_sg, T, d.stream);
                dense_gemv(L.ffn_up_shexp,   d.d_cur, d.d_xq8, d.d_su, T, d.stream);
                dense_swiglu_shexp_set(d.d_sg, d.d_su, d.d_sg, Q4_INTER, T, d.stream);
                dense_gemv(L.ffn_gate_inp_shexp, d.d_cur, d.d_xq8, d.d_sdot, T, d.stream);
                dense_quant_q8_1(d.d_sg, d.d_xq8, Q4_INTER, T, d.stream);
                dense_gemv(L.ffn_down_shexp, d.d_sg, d.d_xq8, d.d_sd, T, d.stream);
                dense_shexp_set_block_out(d.d_sd, d.d_sdot, d.d_block_out, T, d.stream);
            }
        };
        d.launch_or_capture(d.g_shexp[il][T], d.g_shexp_warm[il][T], d.g_shexp_fail[il][T], run_shexp);

        double tr0 = d.cfg.prof ? now_ms() : 0.0;
        cudaEventSynchronize(d.ev_router);
        if (d.cfg.prof) d.prof_rw_ms += (now_ms() - tr0);

        if (d.cfg.record_profile) d.cache.record_routes(il, d.h_top_idx, T * Q4_K_USED);
        int n_uniq_hits = 0;
        int miss_ids[Q4_MAX_VERIFY_T * Q4_K_USED];
        float miss_w[Q4_MAX_VERIFY_T * Q4_K_USED];
        int n_miss_total = 0;
        int hit_exp_ids[Q4_MAX_VERIFY_T * Q4_K_USED];

        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < Q4_K_USED; ++k) {
                int ex = d.h_top_idx[t * Q4_K_USED + k];
                float w = d.h_top_w[t * Q4_K_USED + k];
                int si = d.cache.lookup_slot(il, ex, d.cache_touch);
                if (si >= 0) {
                    int found = -1;
                    for (int u = 0; u < n_uniq_hits; ++u) {
                        if (hit_exp_ids[u] == ex) { found = u; break; }
                    }
                    if (found < 0) {
                        found = n_uniq_hits++;
                        hit_exp_ids[found] = ex;
                        d.h_gu_ptrs[found] = d.cache.slot_gu(si);
                        d.h_dn_ptrs[found] = d.cache.slot_dn(si, il);
                        d.h_tok_mask[found] = 0;
                        for (int tt = 0; tt < T; ++tt) d.h_tok_w[found * T + tt] = 0.0f;
                    }
                    d.h_tok_mask[found] |= (1u << t);
                    d.h_tok_w[found * T + t] += w;
                    miss_ids[t * Q4_K_USED + k] = -1;
                    miss_w[t * Q4_K_USED + k] = 0.0f;
                } else {
                    miss_ids[t * Q4_K_USED + k] = ex;
                    miss_w[t * Q4_K_USED + k] = w;
                    n_miss_total++;
                }
            }
        }

        if (n_uniq_hits > 0) {
            double tg0 = d.cfg.prof ? now_ms() : 0.0;
            moe_launch_quant_q8_1(d.d_cur, d.d_moe_xq8, Q4_N_EMBD, T, d.stream);
            // Single packed H2D copy for ptrs + mask + weights (160 -> 40 calls/step!)
            constexpr size_t kMaxU = Q4_MAX_VERIFY_T * Q4_K_USED;
            memcpy(d.h_disp->gu_ptrs,  d.h_gu_ptrs,  (size_t)n_uniq_hits * sizeof(void *));
            memcpy(d.h_disp->dn_ptrs,  d.h_dn_ptrs,  (size_t)n_uniq_hits * sizeof(void *));
            memcpy(d.h_disp->tok_mask, d.h_tok_mask, (size_t)n_uniq_hits * sizeof(uint32_t));
            memcpy(d.h_disp->tok_w,    d.h_tok_w,    (size_t)n_uniq_hits * T * sizeof(float));
            size_t disp_bytes = offsetof(Impl::HitDispatch, tok_w) + (size_t)n_uniq_hits * T * sizeof(float);
            cudaMemcpyAsync(d.d_disp, d.h_disp, disp_bytes, cudaMemcpyHostToDevice, d.stream);
            auto *dp = reinterpret_cast<const Impl::HitDispatch *>(d.d_disp);
            (void)kMaxU;
            moe_launch_grouped_hits(d.expg_hdr.layers[il],
                                    dp->gu_ptrs, dp->dn_ptrs, dp->tok_mask, dp->tok_w,
                                    d.d_moe_xq8, d.d_cur, d.d_moe_act, d.d_moe_aq8,
                                    d.d_block_out, n_uniq_hits, T, d.stream);
            if (d.cfg.prof) d.prof_gpu_sub_ms += (now_ms() - tg0);
        }

        if (n_miss_total > 0) {
            double tc0 = d.cfg.prof ? now_ms() : 0.0;
            // Optional Watch Your Norms hook (zero cost when hooks == nullptr)
            d.cpu_pool.eval_misses(il, d.h_cur, T, miss_ids, miss_w, d.h_miss_out);
            if (d.cfg.prof) d.prof_cpu_ms += (now_ms() - tc0);
            cudaMemcpyAsync(d.d_miss_buf, d.h_miss_out, (size_t)T * Q4_N_EMBD * sizeof(float),
                            cudaMemcpyHostToDevice, d.stream);
            dense_add_vec(d.d_block_out, d.d_miss_buf, Q4_N_EMBD, T, d.stream);
            // Deduplicate misses per layer and admit up to 2 (T >= 2) or 1 (T == 1)
            // highest-weight unique misses asynchronously via copy_stream
            const int max_admit = (d.cfg.admit_max <= 0) ? 0 : ((T >= 2) ? d.cfg.admit_max : 1);
            int uniq_miss_ex[Q4_MAX_VERIFY_T * Q4_K_USED];
            float uniq_miss_w[Q4_MAX_VERIFY_T * Q4_K_USED];
            int n_uniq_miss = 0;
            for (int mk = 0; mk < T * Q4_K_USED; ++mk) {
                int ex = miss_ids[mk];
                if (ex < 0) continue;
                int found = -1;
                for (int u = 0; u < n_uniq_miss; ++u) {
                    if (uniq_miss_ex[u] == ex) { found = u; break; }
                }
                if (found < 0) {
                    uniq_miss_ex[n_uniq_miss] = ex;
                    uniq_miss_w[n_uniq_miss] = miss_w[mk];
                    n_uniq_miss++;
                } else {
                    uniq_miss_w[found] += miss_w[mk];
                }
            }
            for (int a = 0; a < max_admit && a < n_uniq_miss; ++a) {
                int best_u = -1;
                float best_w = -1.0f;
                for (int u = 0; u < n_uniq_miss; ++u) {
                    if (uniq_miss_ex[u] >= 0 && uniq_miss_w[u] > best_w) {
                        best_w = uniq_miss_w[u];
                        best_u = u;
                    }
                }
                if (best_u < 0) break;
                int ex = uniq_miss_ex[best_u];
                uniq_miss_ex[best_u] = -1;
                if (!d.cache.admit_async(il, ex, d.copy_stream)) break;
            }
        }

        dense_hc_combine(d.d_res_hc, d.d_block_out, d.d_inject, T, d.stream);
        if (d.cfg.prof && il == 10) cudaEventRecord(d.ev_t2, d.stream);
        if (hooks && hooks->on_post_layer) {
            hooks->on_post_layer(il, d.d_res_hc, T, d.stream, hooks->user_ctx);
        }
    }

    // Output HC mix + output.weight (Q6_K) + argmax
    if (d.cfg.prof) cudaEventRecord(d.ev_t3, d.stream);
    if (argmax_out || logits_out) {
        dense_hc_mix(d.d_res_hc, d.out_hc_norm, d.out_hc_down, d.out_hc_up,
                     d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, T, d.stream, d.d_xq8);
        dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
        dense_gemv(d.out_weight, d.d_cur, d.d_xq8, d.d_logits, T, d.stream);
        if (logits_out) {
            cudaMemcpyAsync(logits_out, d.d_logits, (size_t)T * Q4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
        }
        if (argmax_out) {
            dense_argmax(d.d_logits, d.d_blk_val, d.d_blk_idx, d.d_best_tok, T, Q4_VOCAB, d.stream);
            cudaMemcpyAsync(d.h_argmax, d.d_best_tok, (size_t)T * sizeof(int), cudaMemcpyDeviceToHost, d.stream);
        }
        cudaStreamSynchronize(d.stream);
        if (d.cfg.prof) {
            float ms1 = 0, ms2 = 0;
            cudaEventElapsedTime(&ms1, d.ev_t0, d.ev_t1);
            cudaEventElapsedTime(&ms2, d.ev_t1, d.ev_t2);
            d.prof_gpu_pre_ms += (double)ms1 * 40.0;
            d.prof_gpu_moe_ms += (double)ms2 * 40.0;
            if (d.ev_t3) {
                // reuse ev_t0? wait we'll skip head event overhead unless needed
            }
        }
        if (argmax_out) {
            for (int t = 0; t < T; ++t) argmax_out[t] = d.h_argmax[t];
        }
    } else {
        cudaStreamSynchronize(d.stream);
    }
    d.check_cuda("forward_verify");
    return d.last_cuda_err == cudaSuccess;
}

void LeanLabEngine::commit_verify(int n_accept, int pos0, const int32_t *tokens) {
    Impl &d = *impl_;
    if (n_accept <= 0) return;
    for (int t = 0; t < n_accept; ++t) d.tok_hist[pos0 + t] = tokens[t];
    if (d.cfg.use_lookup) d.suffix_drafter.append(tokens, (size_t)n_accept);
    // Single fused launch replays ONLY the n_accept tokens into ALL 30 persistent GDN states!
    gdn_commit_all(d.d_gdn_commit_descs, Impl::N_GDN, n_accept, d.stream);
    if (d.dflash) d.dflash->context(d.verify_taps(), n_accept, pos0, d.stream);
    // Exact PLE conv history rollback on partial speculative accept
    if (d.last_verify_T > 1 && n_accept < d.last_verify_T) {
        dense_ple_save_ckpt(d.d_ple_hist_step[n_accept - 1], d.d_ple_hist, d.stream);
    }
    d.cache.finish_tick(d.copy_stream);
    // Commit work is device-only and every consumer runs later on d.stream, so FIFO order suffices.
    static const bool nosync = runtime::env_on(runtime::kEnvIter1Nosync, true);
    if (!nosync) cudaStreamSynchronize(d.stream);
    d.check_cuda("commit_verify");
}

int LeanLabEngine::mtp_draft(int32_t last_token, int pos, int res_idx,
                             int32_t *draft_out, int max_depth, float *p1_out) {
    Impl &d = *impl_;
    if (!d.cfg.use_mtp || max_depth <= 0) return 0;
    const LayerWeights &L = d.layers[Q4_MTP_LAYER];
    int n_draft = 0;
    int32_t cur_tok = last_token;
    int cur_pos = pos;
    if (!d.ensure_kv_pos(cur_pos + max_depth + 2)) return 0;
    d.note_mtp_write(pos, 1);
    if (d.cfg.admit_max > 0) d.cache.wait_admits(d.stream);
    int hnorm_full = (L.nextn_hnorm.in_dim == Q4_HC_DIM) ? 1 : 0;

    DevTensor head_w = d.out_weight;
    int draft_vocab = (d.cfg.mtp_vocab > 0 && d.cfg.mtp_vocab < Q4_VOCAB) ? d.cfg.mtp_vocab : Q4_VOCAB;
    head_w.out_dim = draft_vocab;

    const float *prev_res_ptr = d.d_res_hc + (size_t)res_idx * Q4_HC_DIM;
    const bool use_mtp_graph = d.cache.mtp_pinned() && d.cfg.use_graph && d.h_mb && d.d_mb && !d.g_mtp_fail;

    // Fast path: 100% VRAM-pinned blk.40 single-graph draft step (ZERO host round-trips!)
    if (use_mtp_graph) {
        if (d.g_mtp_draft && d.g_mtp_vocab != draft_vocab) {
            d.g_mtp_draft.reset();
            d.g_mtp_warm = false;
        }
        auto emit_mtp_step_body = [&](auto *dm_ptr) {
            dense_mtp_build_eh(dm_ptr->mtp_emb, (const float *)L.nextn_enorm.dev,
                               d.d_mtp_in_res,
                               (const float *)L.nextn_hnorm.dev, hnorm_full, d.d_mtp_eh_in, d.stream);
            dense_quant_q8_1(d.d_mtp_eh_in, d.d_xq8, 2 * Q4_N_EMBD, Q4_HC, d.stream);
            dense_gemv(L.nextn_eh_proj, d.d_mtp_eh_in, d.d_xq8, d.d_mtp_res_hc, Q4_HC, d.stream);

            dense_hc_mix(d.d_mtp_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                         d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, 1, d.stream, d.d_xq8);
            dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, 1, d.stream);
            dense_gemv(L.attn_q, d.d_cur, d.d_xq8, d.d_qfull, 1, d.stream);
            dense_gemv(L.attn_k, d.d_cur, d.d_xq8, d.d_kcur,  1, d.stream);
            dense_gemv(L.attn_v, d.d_cur, d.d_xq8, d.d_vcur,  1, d.stream);
            attn_prep_rope_kv_devpos(d.d_qfull, d.d_kcur, d.d_vcur,
                                     (const float *)L.attn_q_norm.dev, (const float *)L.attn_k_norm.dev,
                                     d.d_q, d.d_gate,
                                     d.vmm_k[L.attn_idx].ptr(), d.vmm_v[L.attn_idx].ptr(),
                                     d.cfg.kv_mode, (const int *)&dm_ptr->mtp_pos, 1, Q4_MTP_LAYER, d.stream);
            qsa_indexer_and_attn_devpos(L.attn_idx, d.d_cur, L.ix_q_proj, L.ix_k_proj,
                                        (const float *)L.ix_q_norm.dev, (const float *)L.ix_k_norm.dev,
                                        d.ix_pooled_ptr(L.attn_idx), d.d_ix_raw_tail[L.attn_idx],
                                        d.d_ix_q, d.d_ix_scores, d.d_ix_ids,
                                        d.vmm_k[L.attn_idx].ptr(), d.vmm_v[L.attn_idx].ptr(),
                                        d.cfg.kv_mode, d.d_q, d.d_gate, d.d_attn_pre,
                                        (const int *)&dm_ptr->mtp_pos, 1, d.cfg.max_ctx, Q4_MTP_LAYER, d.stream);
            dense_quant_q8_1(d.d_attn_pre, d.d_xq8, Q4_N_HEADS * Q4_HEAD_DIM, 1, d.stream);
            dense_gemv(L.attn_output, d.d_attn_pre, d.d_xq8, d.d_block_out, 1, d.stream);

            if (d.cfg.use_hc_fuse) {
                dense_hc_combine_norm(d.d_mtp_res_hc, d.d_block_out, d.d_inject, L.hc_ffn_norm, d.d_xn, 1, d.stream);
                dense_hc_mix_prenorm(d.d_mtp_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                                     d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, 1, d.stream, d.d_xq8);
            } else {
                dense_hc_combine(d.d_mtp_res_hc, d.d_block_out, d.d_inject, 1, d.stream);
                dense_hc_mix(d.d_mtp_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                             d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, 1, d.stream, d.d_xq8);
            }
            dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, 1, d.stream);
            dense_gemv(L.ffn_gate_inp, d.d_cur, d.d_xq8, d.d_r_logits, 1, d.stream);
            dense_router_topk(d.d_r_logits, d.d_top_idx, d.d_top_w, 1, d.stream);
            dense_gather_mtp_ptrs(d.d_top_idx,
                                  d.cache.mtp_gu_table_dev(), d.cache.mtp_dn_table_dev(),
                                  d.d_mtp_gu_ptrs, d.d_mtp_dn_ptrs, d.d_mtp_tok_mask, d.d_mtp_n_uniq, d.stream);

            dense_gemv(L.ffn_gate_shexp, d.d_cur, d.d_xq8, d.d_sg, 1, d.stream);
            dense_gemv(L.ffn_up_shexp,   d.d_cur, d.d_xq8, d.d_su, 1, d.stream);
            dense_swiglu_shexp_set(d.d_sg, d.d_su, d.d_sg, Q4_INTER, 1, d.stream);
            dense_gemv(L.ffn_gate_inp_shexp, d.d_cur, d.d_xq8, d.d_sdot, 1, d.stream);
            dense_quant_q8_1(d.d_sg, d.d_xq8, Q4_INTER, 1, d.stream);
            dense_gemv(L.ffn_down_shexp, d.d_sg, d.d_xq8, d.d_sd, 1, d.stream);
            dense_shexp_set_block_out(d.d_sd, d.d_sdot, d.d_block_out, 1, d.stream);

            moe_launch_quant_q8_1(d.d_cur, d.d_moe_xq8, Q4_N_EMBD, 1, d.stream);
            moe_launch_grouped_hits_devn(d.expg_hdr.layers[Q4_MTP_LAYER],
                                         d.d_mtp_gu_ptrs, d.d_mtp_dn_ptrs, d.d_mtp_tok_mask, d.d_top_w,
                                         d.d_moe_xq8, d.d_cur, d.d_moe_act, d.d_moe_aq8,
                                         d.d_block_out, d.d_mtp_n_uniq, 1, d.stream, Q4_K_USED);
            if (d.cfg.use_hc_fuse) {
                dense_hc_combine_norm(d.d_mtp_res_hc, d.d_block_out, d.d_inject, L.nextn_hc_head_norm, d.d_xn, 1, d.stream);
                dense_hc_mix_prenorm(d.d_mtp_res_hc, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up,
                                     d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, 1, d.stream, d.d_xq8);
            } else {
                dense_hc_combine(d.d_mtp_res_hc, d.d_block_out, d.d_inject, 1, d.stream);
                dense_hc_mix(d.d_mtp_res_hc, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up,
                             d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, 1, d.stream, d.d_xq8);
            }
            dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, 1, d.stream);
            dense_gemv(head_w, d.d_cur, d.d_xq8, d.d_logits, 1, d.stream);
            dense_argmax_margin(d.d_logits, d.d_blk_val, d.d_blk_val2, d.d_blk_idx, d.d_best_tok, d.d_margin, 1, draft_vocab, d.stream);
            cudaMemcpyAsync(&dm_ptr->mtp_tok, d.d_best_tok, sizeof(int), cudaMemcpyDeviceToHost, d.stream);
            cudaMemcpyAsync(&dm_ptr->mtp_margin, d.d_margin, sizeof(float), cudaMemcpyDeviceToHost, d.stream);
            cudaMemcpyAsync(d.d_mtp_in_res, d.d_mtp_res_hc, (size_t)Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, d.stream);
        };

        cudaMemcpyAsync(d.d_mtp_in_res, prev_res_ptr, (size_t)Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, d.stream);
        DraftPolicy::MtpChainState cst{};
        for (int step = 0; step < max_depth; ++step) {
            host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off,
                             d.dense_hdr.tok_embd_qtype, Q4_N_EMBD, cur_tok, d.h_mb->mtp_emb);
            d.h_mb->mtp_pos = cur_pos;
            std::atomic_thread_fence(std::memory_order_release);

            if (!d.g_mtp_warm) {
                d.g_mtp_warm = true;
                emit_mtp_step_body(d.d_mb);
            } else {
                if (!d.g_mtp_draft) {
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        emit_mtp_step_body(d.d_mb);
                        cudaError_t ee = cudaStreamEndCapture(d.stream, &graph);
                        if (ee == cudaSuccess && graph && d.g_mtp_draft.instantiate(graph)) {
                            cudaGraphDestroy(graph);
                            d.g_mtp_vocab = draft_vocab;
                        } else {
                            if (graph) cudaGraphDestroy(graph);
                            (void)cudaGetLastError();
                            d.g_mtp_draft.reset();
                            d.g_mtp_fail = true;
                            fprintf(stderr, "[leanlab] g_mtp_draft capture failed; using eager fallback\n");
                        }
                    } else {
                        (void)cudaGetLastError();
                        d.g_mtp_fail = true;
                    }
                }
                if (d.g_mtp_draft) {
                    (void)d.g_mtp_draft.launch(d.stream);
                } else {
                    emit_mtp_step_body(d.d_mb);
                }
            }
            cudaStreamSynchronize(d.stream);
            cur_tok = d.h_mb->mtp_tok;
            float margin = d.h_mb->mtp_margin;
            draft_out[n_draft] = cur_tok;
            if (n_draft < Q4_MTP_MAX_T) d.pending_margins[n_draft] = margin;
            n_draft++;
            cur_pos++;

            if (d.cfg.mtp_margin_tau > 0.0f) {
                if (margin < d.cfg.mtp_margin_tau) break;
            } else {
                if (!d.policy.keep_mtp_draft(cst, step, margin, max_depth + 1)) {
                    n_draft = cst.kept;
                    break;
                }
            }
        }
        if (p1_out) *p1_out = 1.0f;
        return n_draft;
    }

    // Misses are admitted after the chain: a later step must not hit a slot whose copy is in flight.
    const bool admit_mtp = d.cfg.admit_max > 0 && ExpertCache::mtp_slot_quota() > 0;
    int   miss_ex[(Q4_MTP_MAX_T - 1) * Q4_K_USED];
    float miss_ex_w[(Q4_MTP_MAX_T - 1) * Q4_K_USED];
    int   n_miss_ex = 0;
    for (int step = 0; step < max_depth; ++step) {
        host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off,
                         d.dense_hdr.tok_embd_qtype, Q4_N_EMBD, cur_tok, d.h_emb);
        cudaMemcpyAsync(d.d_emb, d.h_emb, (size_t)Q4_N_EMBD * sizeof(float), cudaMemcpyHostToDevice, d.stream);
        dense_mtp_build_eh(d.d_emb, (const float *)L.nextn_enorm.dev,
                           prev_res_ptr,
                           (const float *)L.nextn_hnorm.dev, hnorm_full, d.d_mtp_eh_in, d.stream);
        dense_quant_q8_1(d.d_mtp_eh_in, d.d_xq8, 2 * Q4_N_EMBD, Q4_HC, d.stream);
        dense_gemv(L.nextn_eh_proj, d.d_mtp_eh_in, d.d_xq8, d.d_mtp_res_hc, Q4_HC, d.stream);

        dense_hc_mix(d.d_mtp_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
                     d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, 1, d.stream, d.d_xq8);
        dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, 1, d.stream);
        dense_gemv(L.attn_q, d.d_cur, d.d_xq8, d.d_qfull, 1, d.stream);
        dense_gemv(L.attn_k, d.d_cur, d.d_xq8, d.d_kcur,  1, d.stream);
        dense_gemv(L.attn_v, d.d_cur, d.d_xq8, d.d_vcur,  1, d.stream);
        attn_prep_rope_kv(d.d_qfull, d.d_kcur, d.d_vcur,
                          (const float *)L.attn_q_norm.dev, (const float *)L.attn_k_norm.dev,
                          d.d_q, d.d_gate,
                          d.vmm_k[L.attn_idx].ptr(), d.vmm_v[L.attn_idx].ptr(),
                          d.cfg.kv_mode, cur_pos, 1, Q4_MTP_LAYER, d.stream);
        qsa_indexer_and_attn(L.attn_idx, d.d_cur, L.ix_q_proj, L.ix_k_proj,
                             (const float *)L.ix_q_norm.dev, (const float *)L.ix_k_norm.dev,
                             d.ix_pooled_ptr(L.attn_idx), d.d_ix_raw_tail[L.attn_idx],
                             d.d_ix_q, d.d_ix_scores, d.d_ix_ids,
                             d.vmm_k[L.attn_idx].ptr(), d.vmm_v[L.attn_idx].ptr(),
                             d.cfg.kv_mode, d.d_q, d.d_gate, d.d_attn_pre,
                             cur_pos, 1, d.cfg.max_ctx, Q4_MTP_LAYER, d.stream);
        dense_quant_q8_1(d.d_attn_pre, d.d_xq8, Q4_N_HEADS * Q4_HEAD_DIM, 1, d.stream);
        dense_gemv(L.attn_output, d.d_attn_pre, d.d_xq8, d.d_block_out, 1, d.stream);
        if (d.cfg.use_hc_fuse) {
            dense_hc_combine_norm(d.d_mtp_res_hc, d.d_block_out, d.d_inject, L.hc_ffn_norm, d.d_xn, 1, d.stream);
            dense_hc_mix_prenorm(d.d_mtp_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                                 d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, 1, d.stream, d.d_xq8);
        } else {
            dense_hc_combine(d.d_mtp_res_hc, d.d_block_out, d.d_inject, 1, d.stream);
            dense_hc_mix(d.d_mtp_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up,
                         d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 1, 1, d.stream, d.d_xq8);
        }
        dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, 1, d.stream);
        dense_gemv(L.ffn_gate_inp, d.d_cur, d.d_xq8, d.d_r_logits, 1, d.stream);
        dense_router_topk(d.d_r_logits, d.d_top_idx, d.d_top_w, 1, d.stream);
        cudaMemcpyAsync(d.h_top_idx, d.d_top_idx, Q4_K_USED * sizeof(int), cudaMemcpyDeviceToHost, d.stream);
        cudaMemcpyAsync(d.h_top_w,   d.d_top_w,   Q4_K_USED * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
        cudaMemcpyAsync(d.h_cur,     d.d_cur,     Q4_N_EMBD * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
        cudaEventRecord(d.ev_router, d.stream);

        dense_gemv(L.ffn_gate_shexp, d.d_cur, d.d_xq8, d.d_sg, 1, d.stream);
        dense_gemv(L.ffn_up_shexp,   d.d_cur, d.d_xq8, d.d_su, 1, d.stream);
        dense_swiglu_shexp_set(d.d_sg, d.d_su, d.d_sg, Q4_INTER, 1, d.stream);
        dense_gemv(L.ffn_gate_inp_shexp, d.d_cur, d.d_xq8, d.d_sdot, 1, d.stream);
        dense_quant_q8_1(d.d_sg, d.d_xq8, Q4_INTER, 1, d.stream);
        dense_gemv(L.ffn_down_shexp, d.d_sg, d.d_xq8, d.d_sd, 1, d.stream);
        dense_shexp_set_block_out(d.d_sd, d.d_sdot, d.d_block_out, 1, d.stream);
        cudaEventSynchronize(d.ev_router);

        int miss_ids[Q4_K_USED]; float miss_w[Q4_K_USED]; int n_miss = 0, n_hits = 0;
        for (int k = 0; k < Q4_K_USED; ++k) {
            int ex = d.h_top_idx[k]; float w = d.h_top_w[k];
            int si = d.cache.lookup_slot(Q4_MTP_LAYER, ex, d.cache_touch);
            if (si >= 0) {
                d.h_gu_ptrs[n_hits] = d.cache.slot_gu(si);
                d.h_dn_ptrs[n_hits] = d.cache.slot_dn(si, Q4_MTP_LAYER);
                d.h_tok_mask[n_hits] = 1u;
                d.h_tok_w[n_hits] = w;
                n_hits++;
                miss_ids[k] = -1; miss_w[k] = 0.0f;
            } else {
                miss_ids[k] = ex; miss_w[k] = w; n_miss++;
                if (admit_mtp) {
                    const int u = (int)(std::find(miss_ex, miss_ex + n_miss_ex, ex) - miss_ex);
                    if (u == n_miss_ex) { miss_ex[n_miss_ex] = ex; miss_ex_w[n_miss_ex++] = 0.0f; }
                    miss_ex_w[u] += w;
                }
            }
        }
        if (n_hits > 0) {
            moe_launch_quant_q8_1(d.d_cur, d.d_moe_xq8, Q4_N_EMBD, 1, d.stream);
            memcpy(d.h_disp->gu_ptrs,  d.h_gu_ptrs,  (size_t)n_hits * sizeof(void *));
            memcpy(d.h_disp->dn_ptrs,  d.h_dn_ptrs,  (size_t)n_hits * sizeof(void *));
            memcpy(d.h_disp->tok_mask, d.h_tok_mask, (size_t)n_hits * sizeof(uint32_t));
            memcpy(d.h_disp->tok_w,    d.h_tok_w,    (size_t)n_hits * sizeof(float));
            size_t disp_bytes = offsetof(Impl::HitDispatch, tok_w) + (size_t)n_hits * sizeof(float);
            cudaMemcpyAsync(d.d_disp, d.h_disp, disp_bytes, cudaMemcpyHostToDevice, d.stream);
            auto *dp = reinterpret_cast<const Impl::HitDispatch *>(d.d_disp);
            moe_launch_grouped_hits(d.expg_hdr.layers[Q4_MTP_LAYER],
                                    dp->gu_ptrs, dp->dn_ptrs, dp->tok_mask, dp->tok_w,
                                    d.d_moe_xq8, d.d_cur, d.d_moe_act, d.d_moe_aq8,
                                    d.d_block_out, n_hits, 1, d.stream);
        }
        if (n_miss > 0) {
            d.cpu_pool.eval_misses(Q4_MTP_LAYER, d.h_cur, 1, miss_ids, miss_w, d.h_miss_out);
            cudaMemcpyAsync(d.d_miss_buf, d.h_miss_out, (size_t)Q4_N_EMBD * sizeof(float), cudaMemcpyHostToDevice, d.stream);
            dense_add_vec(d.d_block_out, d.d_miss_buf, Q4_N_EMBD, 1, d.stream);
        }
        if (d.cfg.use_hc_fuse) {
            dense_hc_combine_norm(d.d_mtp_res_hc, d.d_block_out, d.d_inject, L.nextn_hc_head_norm, d.d_xn, 1, d.stream);
            dense_hc_mix_prenorm(d.d_mtp_res_hc, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up,
                                 d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, 1, d.stream, d.d_xq8);
        } else {
            dense_hc_combine(d.d_mtp_res_hc, d.d_block_out, d.d_inject, 1, d.stream);
            dense_hc_mix(d.d_mtp_res_hc, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up,
                         d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject, 0, 1, d.stream, d.d_xq8);
        }
        dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, 1, d.stream);
        dense_gemv(head_w, d.d_cur, d.d_xq8, d.d_logits, 1, d.stream);
        float margin = 999.0f;
        if (d.cfg.mtp_margin_tau > 0.0f) {
            dense_argmax_margin(d.d_logits, d.d_blk_val, d.d_blk_val2, d.d_blk_idx, d.d_best_tok, d.d_margin, 1, draft_vocab, d.stream);
            cudaMemcpyAsync(d.h_margin, d.d_margin, sizeof(float), cudaMemcpyDeviceToHost, d.stream);
        } else {
            dense_argmax(d.d_logits, d.d_blk_val, d.d_blk_idx, d.d_best_tok, 1, draft_vocab, d.stream);
        }
        cudaMemcpyAsync(d.h_argmax, d.d_best_tok, sizeof(int), cudaMemcpyDeviceToHost, d.stream);
        cudaStreamSynchronize(d.stream);
        cur_tok = d.h_argmax[0];
        draft_out[n_draft++] = cur_tok;
        cur_pos++;
        prev_res_ptr = d.d_mtp_res_hc;
        if (d.cfg.mtp_margin_tau > 0.0f) margin = d.h_margin[0];
        d.pending_margins[n_draft - 1] = margin;
        if (d.cfg.mtp_margin_tau > 0.0f && margin < d.cfg.mtp_margin_tau) break;
    }
    for (int a = 0; a < d.cfg.admit_max && a < n_miss_ex; ++a) {
        const int u = (int)(std::max_element(miss_ex_w, miss_ex_w + n_miss_ex) - miss_ex_w);
        miss_ex_w[u] = -1.0f;
        (void)d.cache.admit_async(Q4_MTP_LAYER, miss_ex[u], d.copy_stream);
    }
    if (p1_out) *p1_out = 1.0f;
    d.check_cuda("mtp_draft");
    return n_draft;
}

// K/V-only MTP pass over cells pos0..pos0+T-1, from the verified hidden states in d_res_hc rows 0..T-1.
// next_tokens[t] is the token at pos0 + t + 1. Call after commit_verify, before drafting.
bool LeanLabEngine::mtp_catchup(int pos0, const int32_t *next_tokens, int T) {
    Impl &d = *impl_;
    if (T <= 0) return true;
    if (!d.ensure_kv_pos(pos0 + T)) return false;
    d.note_mtp_write(pos0, T);
    const LayerWeights &ML = d.layers[Q4_MTP_LAYER];
    const int hnorm_full = (ML.nextn_hnorm.in_dim == Q4_HC_DIM) ? 1 : 0;
    const int slot = d.mtp_stage_slot;
    d.mtp_stage_slot = (slot + 1) % Impl::MTP_WARM_SLOTS;
    if (d.mtp_stage_pending[slot]) {
        cudaEventSynchronize(d.ev_mtp_stage[slot]);
    }
    float *h_stage = d.h_mtp_stage[slot];
    for (int t = 0; t < T; ++t) {
        const int32_t next_tok = next_tokens[t];
        host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off,
                         d.dense_hdr.tok_embd_qtype, Q4_N_EMBD, next_tok,
                         h_stage + (size_t)t * Q4_N_EMBD);
    }
    cudaMemcpyAsync(d.d_emb, h_stage, (size_t)T * Q4_N_EMBD * sizeof(float),
                    cudaMemcpyHostToDevice, d.stream);
    cudaEventRecord(d.ev_mtp_stage[slot], d.stream);
    d.mtp_stage_pending[slot] = true;
    dense_mtp_build_eh_batch(d.d_emb, (const float *)ML.nextn_enorm.dev,
                             d.d_res_hc,
                             (const float *)ML.nextn_hnorm.dev, hnorm_full,
                             d.d_mtp_warm_eh_in, T, d.stream);
    dense_quant_q8_1(d.d_mtp_warm_eh_in, d.d_mtp_warm_xq8, 2 * Q4_N_EMBD, T * Q4_HC, d.stream);
    dense_gemv(ML.nextn_eh_proj, d.d_mtp_warm_eh_in, d.d_mtp_warm_xq8,
               d.d_mtp_warm_res_hc, T * Q4_HC, d.stream);
    dense_hc_mix(d.d_mtp_warm_res_hc, ML.hc_attn_norm, ML.hc_attn_down, ML.hc_attn_up,
                 d.d_xn, d.d_lo_inj, d.d_lo_packed, d.d_hc_gate, d.d_cur, d.d_inject,
                 1, T, d.stream, d.d_xq8);
    dense_quant_q8_1(d.d_cur, d.d_xq8, Q4_N_EMBD, T, d.stream);
    dense_gemv(ML.attn_k, d.d_cur, d.d_xq8, d.d_kcur, T, d.stream);
    dense_gemv(ML.attn_v, d.d_cur, d.d_xq8, d.d_vcur, T, d.stream);
    attn_prep_rope_kv_only(d.d_kcur, d.d_vcur,
                           (const float *)ML.attn_k_norm.dev,
                           d.vmm_k[ML.attn_idx].ptr(), d.vmm_v[ML.attn_idx].ptr(),
                           d.cfg.kv_mode, pos0, T, Q4_MTP_LAYER, d.stream);
    qsa_indexer_append_only(d.d_cur, ML.ix_k_proj,
                            (const float *)ML.ix_k_norm.dev,
                            d.ix_pooled_ptr(ML.attn_idx), d.d_ix_raw_tail[ML.attn_idx],
                            d.d_ix_scores, pos0, T, d.stream);
    return true;
}

void LeanLabEngine::choose_next_draft(int32_t next_tok, int ctx_pos, int res_idx, double &draft_ms_out) {
    Impl &d = *impl_;
    draft_ms_out = 0.0;
    d.pending_is_lookup = false;
    d.pending_match_len = 0;
    d.pending_n = 0;
    d.pending_pos = ctx_pos + 1;

    int32_t lk_buf[Q4_MAX_VERIFY_T];
    int lk_k = 0, lk_match = 0;
    if (d.cfg.use_lookup) {
        lk_k = d.suffix_drafter.propose_after(&next_tok, 1, d.cfg.lookup_max_t - 1, lk_buf, &lk_match);
        if (lk_k > 0) {
            auto lp = d.policy.pick_lookup(lk_k, lk_match, false, false, 0, d.policy.block_rate());
            if (lp.take && lp.k > 0) {
                for (int i = 0; i < lp.k; ++i) d.pending_draft[i] = lk_buf[i];
                d.pending_n = lp.k;
                d.pending_is_lookup = true;
                d.pending_match_len = lk_match;
                return;
            }
        }
    }

    if (d.dflash) {
        const double td0 = now_ms();
        float emb[Q4_N_EMBD], prob[DFlash2Drafter::kDrafts];
        int32_t tok[DFlash2Drafter::kDrafts];
        host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off, d.dense_hdr.tok_embd_qtype, Q4_N_EMBD, next_tok, emb);
        if (!d.dflash->draft(emb, next_tok, ctx_pos + 1, tok, prob, d.stream)) return d.check_cuda("dflash2_draft");
        draft_ms_out = now_ms() - td0;
        int n = 0;
        double p = 1.0, expect = 1.0;
        while (n < d.cfg.draft_depth && (p *= prob[n]) >= d.cfg.draft_conf) { expect += p; ++n; }
        n = d.policy.fit(1 + n) - 1;
        if (lk_k > 0 && tok[0] == lk_buf[0]) {
            auto lp = d.policy.pick_lookup(lk_k, lk_match, true, true, 1 + n, d.policy.paid_rate(expect, 1 + n));
            if (lp.take && lp.k > n) {
                for (int i = 0; i < lp.k; ++i) d.pending_draft[i] = lk_buf[i];
                d.pending_n = lp.k;
                d.pending_is_lookup = true;
                d.pending_match_len = lk_match;
                return;
            }
        }
        for (int i = 0; i < n; ++i) d.pending_draft[i] = tok[i];
        d.pending_n = n;
        return;
    }

    if (d.cfg.use_mtp) {
        double td0 = now_ms();
        int mn = mtp_draft(next_tok, ctx_pos, res_idx, d.pending_draft, d.cfg.spec_depth, nullptr);
        draft_ms_out = now_ms() - td0;
        if (d.cfg.use_lookup && lk_k > 0 && mn > 0 && d.pending_draft[0] == lk_buf[0]) {
            auto lp = d.policy.pick_lookup(lk_k, lk_match, true, true, 1 + mn);
            if (lp.take && lp.k > mn) {
                for (int i = 0; i < lp.k; ++i) d.pending_draft[i] = lk_buf[i];
                d.pending_n = lp.k;
                d.pending_is_lookup = true;
                d.pending_match_len = lk_match;
                return;
            }
        }
        d.pending_n = mn;
    }
}

int LeanLabEngine::spec_step(int32_t curr_token, int pos, int32_t *emitted_out, StepStats *st) {
    Impl &d = *impl_;

    if ((!d.cfg.use_mtp && !d.cfg.use_lookup && !d.dflash) || d.pending_n <= 0 || d.pending_pos != pos) {
        const double prev_ms = d.pending_pos == pos ? d.pending_draft_ms : 0.0;
        int32_t am[1] = {0};
        double t0 = now_ms();
        if (!forward_verify(&curr_token, 1, pos, am, nullptr, nullptr)) {
            d.check_cuda("spec_step_forward");
            clear_pending();
            d.verify_failed = true;
            return 0;
        }
        double t1 = now_ms();
        commit_verify(1, pos, &curr_token);
        double t2 = now_ms();
        emitted_out[0] = am[0];
        double draft_ms = 0.0;
        if (d.mtp_catchup_on) (void)mtp_catchup(pos, am, 1);
        choose_next_draft(am[0], pos, 0, draft_ms);
        // A T=1 round that paid for a rejected-by-confidence draft counts against the block drafter.
        if (d.dflash && prev_ms > 0.0) d.policy.observe_block(1, 0, t1 - t0, t2 - t1, prev_ms);
        else d.policy.observe_verify_cost(1, t1 - t0);
        d.pending_draft_ms = draft_ms;
        if (st) {
            st->rounds++;
            st->tokens_emitted = 1;
            st->ms_verify += (t1 - t0);
            st->ms_commit += (t2 - t1);
            st->ms_draft += draft_ms;
            if (d.pending_is_lookup) st->lookup_steps++;
            else if (d.pending_n > 0) st->mtp_steps++;
        }
        return 1;
    }

    int T = 1 + d.pending_n;
    int32_t toks[Q4_MAX_VERIFY_T];
    int32_t am[Q4_MAX_VERIFY_T];
    toks[0] = curr_token;
    for (int i = 0; i < d.pending_n; ++i) toks[i + 1] = d.pending_draft[i];

    const bool was_lookup = d.pending_is_lookup;
    const int was_match_len = d.pending_match_len;
    const int verified_drafted = d.pending_n;
    const double prev_draft_ms = d.pending_draft_ms;
    float used_margins[Q4_MTP_MAX_T]{};
    for (int i = 0; i < Q4_MTP_MAX_T; ++i) used_margins[i] = d.pending_margins[i];

    double t0 = now_ms();
    if (!forward_verify(toks, T, pos, am, nullptr, nullptr)) {
        d.check_cuda("spec_step_forward");
        clear_pending();
        d.verify_failed = true;
        return 0;
    }
    double t1 = now_ms();

    int acc = 0;
    while (acc < verified_drafted && am[acc] == d.pending_draft[acc]) acc++;
    if (d.cfg.use_lookup && was_lookup) d.suffix_drafter.observe(verified_drafted, acc);
    commit_verify(1 + acc, pos, toks);
    double t2 = now_ms();

    for (int i = 0; i <= acc; ++i) emitted_out[i] = am[i];
    double draft_ms = 0.0;
    if (d.mtp_catchup_on) (void)mtp_catchup(pos, am, 1 + acc);
    choose_next_draft(am[acc], pos + acc, acc, draft_ms);
    d.pending_draft_ms = draft_ms;

    const double vms = t1 - t0, cms = t2 - t1;
    if (was_lookup) {
        d.policy.observe_lookup(T, acc, was_match_len, vms, cms, vms + cms, d.dflash ? prev_draft_ms : 0.0);
    } else if (d.dflash) {
        d.policy.observe_block(T, acc, vms, cms, prev_draft_ms);
    } else {
        d.policy.observe_mtp(T, verified_drafted, acc, used_margins, vms, cms, prev_draft_ms, vms + cms + prev_draft_ms);
    }
    if (st) {
        st->rounds++;
        st->tokens_emitted = 1 + acc;
        st->drafted += verified_drafted;
        st->accepted += acc;
        if (was_lookup) {
            st->lookup_steps++;
            st->lookup_drafted += verified_drafted;
            st->lookup_accepted += acc;
        } else {
            st->mtp_steps++;
        }
        st->ms_verify += (t1 - t0);
        st->ms_commit += (t2 - t1);
        st->ms_draft += draft_ms;
        st->ms_router_wait = d.prof_rw_ms;
        st->ms_cpu_miss    = d.prof_cpu_ms;
        st->ms_ple_host    = d.prof_ple_ms;
        st->ms_gpu_hits    = d.prof_gpu_moe_ms;
        st->ms_attn_gdn    = d.prof_gpu_pre_ms;
    }
    return 1 + acc;
}

int LeanLabEngine::spec_step_sampled(int32_t curr_token, int pos, int32_t *emitted_out,
                                     float *logits_buf, const SpecSampleFn &sample_fn,
                                     StepStats *st) {
    Impl &d = *impl_;
    if (!logits_buf) return 0;

    if ((!d.cfg.use_mtp && !d.cfg.use_lookup && !d.dflash) || d.pending_n <= 0 || d.pending_pos != pos) {
        const double prev_ms = d.pending_pos == pos ? d.pending_draft_ms : 0.0;
        double t0 = now_ms();
        if (!forward_verify(&curr_token, 1, pos, nullptr, logits_buf, nullptr)) {
            d.check_cuda("spec_step_sampled_forward_t1");
            clear_pending();
            d.verify_failed = true;
            return 0;
        }
        double t1 = now_ms();
        int accepted_t1 = 0;
        int32_t chosen = sample_fn(0, logits_buf, -1, &accepted_t1);
        (void)accepted_t1;
        commit_verify(1, pos, &curr_token);
        double t2 = now_ms();
        emitted_out[0] = chosen;
        double draft_ms = 0.0;
        if (d.mtp_catchup_on) (void)mtp_catchup(pos, emitted_out, 1);
        choose_next_draft(emitted_out[0], pos, 0, draft_ms);
        // A T=1 round that paid for a rejected-by-confidence draft counts against the block drafter.
        if (d.dflash && prev_ms > 0.0) d.policy.observe_block(1, 0, t1 - t0, t2 - t1, prev_ms);
        else d.policy.observe_verify_cost(1, t1 - t0);
        d.pending_draft_ms = draft_ms;
        if (st) {
            st->rounds++;
            st->tokens_emitted = 1;
            st->ms_verify += (t1 - t0);
            st->ms_commit += (t2 - t1);
            st->ms_draft += draft_ms;
            if (d.pending_is_lookup) st->lookup_steps++;
            else if (d.pending_n > 0) st->mtp_steps++;
        }
        d.check_cuda("spec_step_sampled_t1");
        return 1;
    }

    int T = 1 + d.pending_n;
    int32_t toks[Q4_MAX_VERIFY_T];
    toks[0] = curr_token;
    for (int i = 0; i < d.pending_n; ++i) toks[i + 1] = d.pending_draft[i];

    const bool was_lookup = d.pending_is_lookup;
    const int was_match_len = d.pending_match_len;
    const int verified_drafted = d.pending_n;
    const double prev_draft_ms = d.pending_draft_ms;
    float used_margins[Q4_MTP_MAX_T]{};
    for (int i = 0; i < Q4_MTP_MAX_T; ++i) used_margins[i] = d.pending_margins[i];

    double t0 = now_ms();
    if (!forward_verify(toks, T, pos, nullptr, logits_buf, nullptr)) {
        d.check_cuda("spec_step_sampled_forward");
        clear_pending();
        d.verify_failed = true;
        return 0;
    }
    double t1 = now_ms();

    int32_t chosen[Q4_MAX_VERIFY_T];
    int acc = 0;
    for (int t = 0; t < T; ++t) {
        int32_t draft_tok = (t < verified_drafted) ? d.pending_draft[t] : -1;
        int accepted = 0;
        float *row = logits_buf + (size_t)t * Q4_VOCAB;
        int32_t tok = sample_fn(t, row, draft_tok, &accepted);
        chosen[t] = tok;
        if (draft_tok >= 0 && accepted != 0 && tok == draft_tok) {
            acc++;
            continue;
        }
        break;
    }

    if (d.cfg.use_lookup && was_lookup) d.suffix_drafter.observe(verified_drafted, acc);
    commit_verify(1 + acc, pos, toks);
    double t2 = now_ms();

    for (int i = 0; i <= acc; ++i) emitted_out[i] = chosen[i];
    double draft_ms = 0.0;
    if (d.mtp_catchup_on) (void)mtp_catchup(pos, emitted_out, 1 + acc);
    choose_next_draft(emitted_out[acc], pos + acc, acc, draft_ms);
    d.pending_draft_ms = draft_ms;

    const double vms = t1 - t0, cms = t2 - t1;
    if (was_lookup) {
        d.policy.observe_lookup(T, acc, was_match_len, vms, cms, vms + cms, d.dflash ? prev_draft_ms : 0.0);
    } else if (d.dflash) {
        d.policy.observe_block(T, acc, vms, cms, prev_draft_ms);
    } else {
        d.policy.observe_mtp(T, verified_drafted, acc, used_margins, vms, cms, prev_draft_ms, vms + cms + prev_draft_ms);
    }
    if (st) {
        st->rounds++;
        st->tokens_emitted = 1 + acc;
        st->drafted += verified_drafted;
        st->accepted += acc;
        if (was_lookup) {
            st->lookup_steps++;
            st->lookup_drafted += verified_drafted;
            st->lookup_accepted += acc;
        } else {
            st->mtp_steps++;
        }
        st->ms_verify += (t1 - t0);
        st->ms_commit += (t2 - t1);
        st->ms_draft += draft_ms;
        st->ms_router_wait = d.prof_rw_ms;
        st->ms_cpu_miss    = d.prof_cpu_ms;
        st->ms_ple_host    = d.prof_ple_ms;
        st->ms_gpu_hits    = d.prof_gpu_moe_ms;
        st->ms_attn_gdn    = d.prof_gpu_pre_ms;
    }
    d.check_cuda("spec_step_sampled");
    return 1 + acc;
}

// Layer-major prefill workspace: per-token state of one super-chunk plus the expert streaming ring.
struct LmScratch {
    static constexpr int GROUP = 8; // experts streamed and launched together
    static constexpr int MAX_TASKS_SLACK = Q4_N_EXPERTS;
    size_t stride = 0;
    int n_groups = 0; // device ring
    int n_stage = 0;  // pinned staging ring (none when the pack itself is pinned): kept short, pinning 96 experts would add about 80 ms to every prefill
    uint8_t *dev = nullptr, *host = nullptr;
    // Device (carved from dev)
    PfRows rows{};
    float *d_x_f32 = nullptr; // only for Q4_K/Q5_K gate/up
    int tap_rows = 0; // only with DFlash-2: taps of the prompt's last positions
    void *d_taps = nullptr;
    bool cpu_share = false;
    uint8_t *d_x_cpu = nullptr; // only with cpu_share: FFN input rows in the CPU kernels' format (Q8_K or FP32)
    uint8_t *d_meta = nullptr, *d_ring = nullptr;
    // Pinned host (carved from host)
    float *h_emb = nullptr, *h_ple = nullptr, *h_top_w = nullptr;
    int *h_top_idx = nullptr;
    uint8_t *h_meta = nullptr, *h_ring = nullptr;
    std::vector<cudaEvent_t> ev_dma, ev_done; // per ring group: upload finished / kernels finished reading
    std::vector<cudaEvent_t> ev_stage;        // per staging group: upload has left it
    std::vector<cudaEvent_t> ev_router;       // per Pass A sub-chunk: top-k is on the host

    static size_t max_tasks(int S) { return (size_t)S * Q4_K_USED / Q4_PF_MOE_TILE + MAX_TASKS_SLACK; }
    static size_t meta_bytes(int S) {
        return 2 * Q4_N_EXPERTS * sizeof(uint8_t *) + max_tasks(S) * 3 * sizeof(int) +
               (size_t)S * Q4_K_USED * (sizeof(int) + sizeof(float));
    }
    // With null bases this only measures; returns the bytes needed.
    size_t carve_dev(int S, bool need_f32) {
        size_t off = 0;
        auto carve = [&](size_t bytes) { uint8_t *p = dev + off; off += (bytes + 255) & ~(size_t)255; return p; };
        rows.res_hc    = reinterpret_cast<float *>(carve((size_t)S * Q4_HC_DIM * sizeof(float)));
        rows.block_out = reinterpret_cast<float *>(carve((size_t)S * Q4_N_EMBD * sizeof(float)));
        rows.inject    = reinterpret_cast<float *>(carve((size_t)S * 16 * sizeof(float)));
        rows.moe_xq8   = reinterpret_cast<MoeQ81Block *>(carve((size_t)S * (Q4_N_EMBD / 32) * sizeof(MoeQ81Block)));
        if (need_f32) d_x_f32 = reinterpret_cast<float *>(carve((size_t)S * Q4_N_EMBD * sizeof(float)));
        if (tap_rows > 0) d_taps = carve(DFlash2Drafter::tap_bytes(tap_rows));
        if (cpu_share) d_x_cpu = carve((size_t)S * Q4_N_EMBD * sizeof(float));
        d_meta = carve(meta_bytes(S));
        d_ring = carve((size_t)n_groups * GROUP * stride);
        return off;
    }
    size_t carve_host(int S) {
        size_t off = 0;
        auto carve = [&](size_t bytes) { uint8_t *p = host + off; off += (bytes + 255) & ~(size_t)255; return p; };
        h_emb     = reinterpret_cast<float *>(carve((size_t)S * Q4_N_EMBD * sizeof(float)));
        h_ple     = reinterpret_cast<float *>(carve((size_t)S * Q4_PLE_DIM * sizeof(float)));
        h_top_w   = reinterpret_cast<float *>(carve((size_t)S * Q4_K_USED * sizeof(float)));
        h_top_idx = reinterpret_cast<int *>(carve((size_t)S * Q4_K_USED * sizeof(int)));
        h_meta    = carve(meta_bytes(S));
        h_ring    = carve((size_t)n_stage * GROUP * stride);
        return off;
    }
    bool alloc(int S, int n_sub, bool need_f32) {
        bool ok = cudaMalloc(&dev, carve_dev(S, need_f32)) == cudaSuccess &&
                  cudaMallocHost(&host, carve_host(S)) == cudaSuccess;
        ev_dma.resize(n_groups, nullptr);
        ev_done.resize(n_groups, nullptr);
        for (int g = 0; ok && g < n_groups; ++g) {
            ok = cudaEventCreateWithFlags(&ev_dma[g], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&ev_done[g], cudaEventDisableTiming) == cudaSuccess;
        }
        ev_stage.resize(n_stage, nullptr);
        for (cudaEvent_t &e : ev_stage) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        ev_router.resize(n_sub, nullptr);
        for (cudaEvent_t &e : ev_router) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) { (void)cudaGetLastError(); return false; }
        (void)carve_dev(S, need_f32);
        (void)carve_host(S);
        return true;
    }
    LmScratch() = default;
    LmScratch(const LmScratch &) = delete;
    LmScratch &operator=(const LmScratch &) = delete;
    ~LmScratch() {
        for (cudaEvent_t e : ev_dma) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_done) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_stage) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_router) if (e) cudaEventDestroy(e);
        cudaFree(dev);
        if (host) cudaFreeHost(host);
    }
};

// GPU-timeline phase timer (--prof): the time between two marks is charged to the later mark's phase.
struct LmTimer {
    enum Phase { START, PASS_A, GROUP, HIT, DMA_WAIT, MISS_GPU, CPU_WAIT, HEAD, N_PHASES };
    bool on = false;
    double ms[N_PHASES]{};
    std::vector<cudaEvent_t> pool;
    std::vector<Phase> marks;
    void mark(Phase p, cudaStream_t st) {
        if (!on) return;
        if (marks.size() == pool.size()) {
            pool.push_back(nullptr);
            cudaEventCreate(&pool.back());
        }
        cudaEventRecord(pool[marks.size()], st);
        marks.push_back(p);
    }
    // Call once every mark has completed; the last one starts the next span.
    void collect() {
        if (marks.empty()) return;
        for (size_t i = 1; i < marks.size(); ++i) {
            float dt = 0.0f;
            cudaEventElapsedTime(&dt, pool[i - 1], pool[i]);
            ms[marks[i]] += dt;
        }
        std::swap(pool[0], pool[marks.size() - 1]);
        marks.assign(1, START);
    }
    ~LmTimer() { for (cudaEvent_t e : pool) cudaEventDestroy(e); }
};

bool LeanLabEngine::prefill_layer_major(const int32_t *tokens, int n, int pos0, int32_t *last_am) {
    Impl &d = *impl_;
    constexpr int GROUP = LmScratch::GROUP;
    const int cap = std::min(d.cfg.pf_chunk, Q4_PF_MAX_CHUNK);
    const int S_cfg = std::clamp(runtime::env_int(runtime::kEnvLmSuperChunk, 4096), 512, 8192);
    // Absorb a short tail: a small extra super-chunk would stream most experts again.
    auto chunk_at = [&](int off) { return (n - off <= S_cfg + S_cfg / 4) ? n - off : S_cfg; };
    int S_max = 0; // the joined tail can be longer than every chunk before it
    for (int off = 0; off < n; off += chunk_at(off)) S_max = std::max(S_max, chunk_at(off));

    LmTimer tm;
    tm.on = d.cfg.prof;
    std::vector<uint32_t> uses((size_t)Q4_TOTAL_LAYERS * Q4_N_EXPERTS, 0); // routed pairs per (layer, expert)
    const bool early = runtime::env_on(runtime::kEnvLmEarlyDma, true) && S_max > cap; // one sub-chunk: nothing to overlap
    // Missed experts serving at most cpu_lim tokens of a super-chunk run on the CPU: cheaper than their upload.
    const int cpu_lim = runtime::env_on(runtime::kEnvPfCpuShare, true) && n <= runtime::env_int(runtime::kEnvPfCpuMaxPrompt, 2048)
                            ? std::max(0, runtime::env_int(runtime::kEnvPfCpuMaxCnt, 12)) : 0;
    const bool pinned = d.f_expg.pinned;
    int n_chunks = 0, n_streamed = 0, n_early = 0, n_staged = 0, n_resident = 0, n_cpu = 0, ring_slots = 0;
    double cpu_ms = 0.0;
    const size_t free0 = vmm_query_free_vram();
    size_t released = 0;
    bool ok = false;
    // After the first chunk starts, model state has advanced: a failure is an error, not a fallback.
    auto cu = [&](cudaError_t e) {
        if (e == cudaSuccess) return true;
        d.check_cuda("prefill_layer_major");
        d.verify_failed = true;
        return false;
    };
    {
        PfScratch scr;
        LmScratch lm;
        bool need_f32 = false;
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            const LayerExpDescGPU &ld = d.expg_hdr.layers[il];
            lm.stride = std::max(lm.stride, (size_t)q4_align_up(ld.slot_bytes, 128));
            need_f32 |= ld.gate_qtype == QT_Q4_K || ld.gate_qtype == QT_Q5_K;
        }
        lm.cpu_share = cpu_lim > 0;
        if (d.dflash) lm.tap_rows = std::min(S_max, DFlash2Drafter::kWindow + cap);
        lm.n_groups = std::clamp(runtime::env_int(runtime::kEnvLmRingSlots, early ? 96 : 32), 2 * GROUP, 128) / GROUP;

        size_t need = lm.carve_dev(S_max, need_f32) + (64ULL << 20); // keep 64 MiB free for the driver
        (void)scr.alloc(cap, d.cfg.max_ctx, &need);
        if (free0 < need) released = d.cache.release_tail_bytes(need - free0, d.stream, d.copy_stream);
        // The cache is at its floor and VRAM is still short: a 32-slot ring is enough to run.
        for (const size_t avail = free0 + released; lm.n_groups > 32 / GROUP && avail < need; --lm.n_groups) need -= GROUP * lm.stride;
        ring_slots = lm.n_groups * GROUP;
        lm.n_stage = pinned ? 0 : std::min(lm.n_groups, 32 / GROUP);
        ok = scr.alloc(cap, d.cfg.max_ctx) && lm.alloc(S_max, (S_max + cap - 1) / cap, need_f32);

        const int max_batch_pairs = cap * Q4_K_USED; // PfScratch::d_moe_act rows
        struct Batch { int task0, n_tasks, pair0, n_pairs, u_end; };
        std::vector<Batch> batches;
        std::vector<int> cpu_ids((size_t)cap * Q4_K_USED);
        std::vector<float> cpu_w((size_t)cap * Q4_K_USED);

        for (int off = 0; ok && off < n; ++n_chunks) {
            const int S = chunk_at(off);
            if (S > S_max) {
                fprintf(stderr, "[leanlab] LM-Prefill: super-chunk of %d exceeds the workspace (%d)\n", S, S_max);
                d.verify_failed = true;
                break;
            }
            const int pos = pos0 + off;
            d.cache.wait_admits(d.stream);
            for (int t = 0; t < S; ++t) d.tok_hist[pos + t] = tokens[off + t];

            // First sub-chunk with a row the drafter can still see after this prompt.
            const int tap0 = std::max(0, n - DFlash2Drafter::kWindow - off) / cap * cap;
            auto rows_at = [&](int t0) {
                DFlash2Drafter::Taps taps{};
                if (d.dflash && t0 >= tap0) taps = DFlash2Drafter::Taps::at(lm.d_taps, lm.tap_rows).row(t0 - tap0);
                return PfRows{lm.rows.res_hc + (size_t)t0 * Q4_HC_DIM, lm.rows.block_out + (size_t)t0 * Q4_N_EMBD,
                              lm.rows.inject + (size_t)t0 * 16, lm.rows.moe_xq8 + (size_t)t0 * (Q4_N_EMBD / 32), taps};
            };
            tm.mark(LmTimer::START, d.stream);
            d.cpu_pool.parallel_for(S, [&](int t) {
                host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off, d.dense_hdr.tok_embd_qtype,
                                 Q4_N_EMBD, tokens[off + t], lm.h_emb + (size_t)t * Q4_N_EMBD);
            });
            for (int t0 = 0; t0 < S; t0 += cap) {
                const int C = std::min(cap, S - t0);
                if (!cu(cudaMemcpyAsync(scr.d_cur, lm.h_emb + (size_t)t0 * Q4_N_EMBD,
                                        (size_t)C * Q4_N_EMBD * sizeof(float), cudaMemcpyHostToDevice, d.stream))) break;
                dense_hc_init(scr.d_cur, rows_at(t0).res_hc, C, d.stream);
            }

            for (int il = 0; il < Q4_N_LAYERS && !d.verify_failed; ++il) {
                const LayerExpDescGPU &ld = d.expg_hdr.layers[il];
                const bool f32_gu = ld.gate_qtype == QT_Q4_K || ld.gate_qtype == QT_Q5_K;
                const bool cpu_f32 = d.layer_needs_q80[il]; // CPU kernels take FP32 rows here, Q8_K elsewhere
                const size_t cpu_row = cpu_f32 ? Q4_N_EMBD * sizeof(float) : (Q4_N_EMBD / 256) * sizeof(DenseQ8KBlock);

                // Pass A, sub-chunks in order so this layer's KV/GDN/QSA/PLE state advances as in the chunked path.
                for (int t0 = 0; t0 < S; t0 += cap) {
                    const int C = std::min(cap, S - t0);
                    const PfRows r = rows_at(t0);
                    // Deferred combine of the previous layer: leaves d_xn of these rows for the mixer.
                    if (il > 0) d.pf_combine(il - 1, scr, r, C);
                    d.pf_mixer_router(il, scr, r, lm.h_ple + (size_t)t0 * Q4_PLE_DIM, pos + t0, C);
                    if (!cu(cudaMemcpyAsync(lm.h_top_idx + (size_t)t0 * Q4_K_USED, scr.d_top_idx,
                                            (size_t)C * Q4_K_USED * sizeof(int), cudaMemcpyDeviceToHost, d.stream)) ||
                        !cu(cudaMemcpyAsync(lm.h_top_w + (size_t)t0 * Q4_K_USED, scr.d_top_w,
                                            (size_t)C * Q4_K_USED * sizeof(float), cudaMemcpyDeviceToHost, d.stream)) ||
                        (f32_gu &&
                         !cu(cudaMemcpyAsync(lm.d_x_f32 + (size_t)t0 * Q4_N_EMBD, scr.d_cur,
                                             (size_t)C * Q4_N_EMBD * sizeof(float), cudaMemcpyDeviceToDevice, d.stream))) ||
                        !cu(cudaEventRecord(lm.ev_router[t0 / cap], d.stream))) break;
                    if (cpu_lim > 0) {
                        uint8_t *x = lm.d_x_cpu + (size_t)t0 * cpu_row;
                        if (!cpu_f32) dense_quant_q8_K(scr.d_cur, reinterpret_cast<DenseQ8KBlock *>(x), Q4_N_EMBD, C, d.stream);
                        else if (!cu(cudaMemcpyAsync(x, scr.d_cur, (size_t)C * cpu_row, cudaMemcpyDeviceToDevice, d.stream))) break;
                    }
                    d.pf_shexp(il, scr, r, C);
                }
                if (d.verify_failed) break;
                if (il + 1 == Q4_PLE_LAYER) { // overlaps this layer's GPU work
                    d.cpu_pool.parallel_for(S, [&](int t) {
                        d.compute_ple_host(tokens[off + t], pos + t, lm.h_ple + (size_t)t * Q4_PLE_DIM);
                    });
                }
                // Experts to stream, in ring order. Group k (GROUP experts) goes to ring group k % n_groups.
                int miss[Q4_N_EXPERTS] = {}, n_miss = 0, n_up = 0; // the first n_up are uploaded during Pass A
                auto upload = [&](int k, int cnt_g) {
                    const int g = k % lm.n_groups;
                    uint8_t *d_grp = lm.d_ring + (size_t)(g * GROUP) * lm.stride;
                    // Ring slots: wait for their last kernels. Waiting on a never-recorded event is a no-op.
                    if (!cu(cudaStreamWaitEvent(d.copy_stream, lm.ev_done[g], 0))) return false;
                    if (pinned) {
                        for (int i = 0; i < cnt_g; ++i) {
                            if (!cu(cudaMemcpyAsync(d_grp + (size_t)i * lm.stride, d.cache.host_blob(il, miss[k * GROUP + i]), ld.slot_bytes,
                                                    cudaMemcpyHostToDevice, d.copy_stream))) return false;
                        }
                        return cu(cudaEventRecord(lm.ev_dma[g], d.copy_stream));
                    }
                    const int h = n_staged++ % lm.n_stage;
                    uint8_t *h_grp = lm.h_ring + (size_t)(h * GROUP) * lm.stride;
                    if (!cu(cudaEventSynchronize(lm.ev_stage[h]))) return false; // the last upload has left these slots
                    d.cpu_pool.parallel_for(cnt_g, [&](int i) {
                        memcpy(h_grp + (size_t)i * lm.stride, d.cache.host_blob(il, miss[k * GROUP + i]), ld.slot_bytes);
                    });
                    return cu(cudaMemcpyAsync(d_grp, h_grp, (size_t)(cnt_g - 1) * lm.stride + ld.slot_bytes,
                                              cudaMemcpyHostToDevice, d.copy_stream)) &&
                           cu(cudaEventRecord(lm.ev_stage[h], d.copy_stream)) &&
                           cu(cudaEventRecord(lm.ev_dma[g], d.copy_stream));
                };
                if (early) {
                    int seen[Q4_N_EXPERTS] = {};
                    for (int t0 = 0; t0 < S && !d.verify_failed; t0 += cap) {
                        if (!cu(cudaEventSynchronize(lm.ev_router[t0 / cap]))) break;
                        for (int i = t0 * Q4_K_USED; i < std::min(t0 + cap, S) * Q4_K_USED; ++i) {
                            const int ex = lm.h_top_idx[i];
                            if (ex < 0 || ex >= Q4_N_EXPERTS) { d.verify_failed = true; break; } // GPU work failed
                            // Past cpu_lim tokens the expert can no longer go to the CPU, so its upload is never wasted.
                            if (++seen[ex] == cpu_lim + 1 && !d.cache.resident(il, ex)) miss[n_miss++] = ex;
                        }
                        if (t0 + cap >= S) break; // Pass B can start: it issues the remaining uploads
                        while (!d.verify_failed && n_up + GROUP <= std::min(n_miss, ring_slots) && upload(n_up / GROUP, GROUP)) n_up += GROUP;
                    }
                    if (d.verify_failed) break;
                    n_early += n_up;
                }
                // Also proves that the previous layer's metadata upload and timer marks have completed.
                if (!cu(cudaEventSynchronize(lm.ev_router[(S - 1) / cap]))) break;
                tm.collect();
                tm.mark(LmTimer::PASS_A, d.stream);

                // Pass B: group all S*K pairs by expert.
                const int n_pairs = S * Q4_K_USED;
                if (d.cfg.record_profile) d.cache.record_routes(il, lm.h_top_idx, n_pairs);
                int cnt[Q4_N_EXPERTS] = {}, slot[Q4_N_EXPERTS], fill[Q4_N_EXPERTS];
                for (int i = 0; i < n_pairs; ++i) {
                    const int ex = lm.h_top_idx[i];
                    if (ex < 0 || ex >= Q4_N_EXPERTS) { d.verify_failed = true; break; } // GPU work failed
                    slot[ex] = d.cache.lookup_slot(il, ex, d.cache_touch);
                    cnt[ex]++;
                }
                if (d.verify_failed) break;
                for (int e = 0; e < Q4_N_EXPERTS; ++e) uses[(size_t)il * Q4_N_EXPERTS + e] += cnt[e];

                // CPU share, least used experts first. One batch per layer, at most `cap` pairs (rows of scr's host buffers).
                bool on_cpu[Q4_N_EXPERTS] = {};
                int low[Q4_N_EXPERTS], n_low = 0, cpu_pairs = 0, cpu_rows = 0;
                if (!early) for (int e = 0; e < Q4_N_EXPERTS; ++e) if (cnt[e] > cpu_lim && slot[e] < 0) miss[n_miss++] = e;
                for (int e = 0; e < Q4_N_EXPERTS; ++e) if (cnt[e] && cnt[e] <= cpu_lim && slot[e] < 0) low[n_low++] = e;
                std::stable_sort(low, low + n_low, [&](int a, int b) { return cnt[a] < cnt[b]; });
                for (int i = 0; i < n_low; ++i) {
                    const int e = low[i];
                    on_cpu[e] = cpu_pairs + cnt[e] <= cap;
                    if (on_cpu[e]) { cpu_pairs += cnt[e]; n_cpu++; }
                    else miss[n_miss++] = e;
                }
                int *h_rows = scr.h_pair_tok; // pinned, otherwise unused here
                for (int i = 0; cpu_pairs > 0 && i < n_pairs; ++i) {
                    if (!on_cpu[lm.h_top_idx[i]]) continue;
                    const int t = i / Q4_K_USED;
                    if (cpu_rows == 0 || h_rows[cpu_rows - 1] != t) {
                        std::fill_n(cpu_ids.begin() + (size_t)cpu_rows * Q4_K_USED, Q4_K_USED, -1);
                        h_rows[cpu_rows++] = t;
                    }
                    const size_t j = (size_t)(cpu_rows - 1) * Q4_K_USED + i % Q4_K_USED;
                    cpu_ids[j] = lm.h_top_idx[i];
                    cpu_w[j] = lm.h_top_w[i];
                }
                if (cpu_rows > 0) {
                    dense_gather_rows(cpu_f32 ? (void *)scr.h_cur : scr.h_cur_q8k, lm.d_x_cpu, h_rows, cpu_row, cpu_rows, d.stream);
                    if (!cu(cudaEventRecord(scr.ev_router, d.stream))) break;
                }
                bool cpu_done = cpu_rows == 0;
                auto run_cpu = [&]() {
                    if (cpu_done) return true;
                    cpu_done = true;
                    if (!cu(cudaEventSynchronize(scr.ev_router))) return false;
                    const double t0 = now_ms();
                    d.cpu_pool.eval_misses_batch(il, cpu_f32 ? scr.h_cur : nullptr, cpu_f32 ? nullptr : scr.h_cur_q8k, cpu_rows,
                                                 cpu_ids.data(), cpu_w.data(), scr.h_miss_out);
                    cpu_ms += now_ms() - t0;
                    return true;
                };

                // Streamed experts this prompt uses more than a resident one take over its slot (copied from
                // the ring, no extra PCIe), so decode starts with a cache warmed by the prompt.
                int victim_of[Q4_N_EXPERTS], victims[Q4_N_EXPERTS], cand[Q4_N_EXPERTS], n_vic = 0, n_cand = 0;
                bool evicted[Q4_N_EXPERTS] = {};
                std::fill_n(victim_of, Q4_N_EXPERTS, -1);
                if (d.cfg.admit_max > 0) {
                    for (int e = 0; e < Q4_N_EXPERTS; ++e) {
                        if (d.cache.resident(il, e)) victims[n_vic++] = e;
                        else if (cnt[e] && !on_cpu[e]) cand[n_cand++] = e;
                    }
                    std::stable_sort(victims, victims + n_vic, [&](int a, int b) { return cnt[a] < cnt[b]; });
                    std::stable_sort(cand, cand + n_cand, [&](int a, int b) { return cnt[a] > cnt[b]; });
                    for (int i = 0; i < std::min(n_vic, n_cand) && cnt[cand[i]] > cnt[victims[i]]; ++i) {
                        victim_of[cand[i]] = victims[i];
                        evicted[victims[i]] = true;
                    }
                }

                // Launch order: hits about to lose their slot, other hits (both by id), misses (in ring order).
                int order[Q4_N_EXPERTS], n_uniq = 0;
                for (int e = 0; e < Q4_N_EXPERTS; ++e) if (cnt[e] && slot[e] >= 0 && evicted[e]) order[n_uniq++] = e;
                const int n_evict = n_uniq;
                for (int e = 0; e < Q4_N_EXPERTS; ++e) if (cnt[e] && slot[e] >= 0 && !evicted[e]) order[n_uniq++] = e;
                const int n_hit = n_uniq;
                for (int i = 0; i < n_miss; ++i) order[n_uniq++] = miss[i];
                n_resident += n_hit;
                n_streamed += n_uniq - n_hit;

                const size_t max_tasks = LmScratch::max_tasks(S);
                const size_t o_dn = Q4_N_EXPERTS * sizeof(uint8_t *), o_ex = 2 * o_dn;
                const size_t o_toff = o_ex + max_tasks * sizeof(int), o_tnt = o_toff + max_tasks * sizeof(int);
                const size_t o_tok = o_tnt + max_tasks * sizeof(int), o_w = o_tok + (size_t)n_pairs * sizeof(int);
                auto *gu = reinterpret_cast<const uint8_t **>(lm.h_meta);
                auto *dn = reinterpret_cast<const uint8_t **>(lm.h_meta + o_dn);
                int *t_ex = reinterpret_cast<int *>(lm.h_meta + o_ex);
                int *t_off = reinterpret_cast<int *>(lm.h_meta + o_toff);
                int *t_nt = reinterpret_cast<int *>(lm.h_meta + o_tnt);
                int *p_tok = reinterpret_cast<int *>(lm.h_meta + o_tok);
                float *p_w = reinterpret_cast<float *>(lm.h_meta + o_w);

                // A batch ends at a part or ring-group boundary or when d_moe_act is full.
                batches.clear();
                const int tile = moe_prefill_tile(ld);
                const int step = std::min(tile, max_batch_pairs); // one task must fit a batch (pf_chunk < 4)
                int n_tasks = 0, np = 0;
                for (int u = 0; u < n_uniq; ++u) {
                    const int e = order[u];
                    gu[u] = (u < n_hit) ? d.cache.slot_gu(slot[e])
                                        : lm.d_ring + (size_t)((u - n_hit) % ring_slots) * lm.stride;
                    dn[u] = gu[u] + ld.gu_slot_bytes;
                    fill[e] = np;
                    if (u == 0 || u == n_evict || (u >= n_hit && (u - n_hit) % GROUP == 0)) batches.push_back({n_tasks, 0, np, 0, u});
                    for (int p0 = 0; p0 < cnt[e]; p0 += step) {
                        const int nt = std::min(step, cnt[e] - p0);
                        if (batches.back().n_pairs + nt > max_batch_pairs) batches.push_back({n_tasks, 0, np, 0, u});
                        Batch &b = batches.back();
                        t_ex[n_tasks] = u;
                        t_off[n_tasks] = np - b.pair0;
                        t_nt[n_tasks++] = nt;
                        np += nt;
                        b.n_tasks++;
                        b.n_pairs += nt;
                        b.u_end = u + 1;
                        if (b.n_pairs > max_batch_pairs) d.verify_failed = true;
                    }
                }
                if (d.verify_failed) { // launching would write past d_moe_act
                    fprintf(stderr, "[leanlab] LM-Prefill: MoE batch exceeds %d pairs\n", max_batch_pairs);
                    break;
                }
                for (int i = 0; i < n_pairs; ++i) {
                    if (on_cpu[lm.h_top_idx[i]]) continue;
                    const int j = fill[lm.h_top_idx[i]]++;
                    p_tok[j] = i / Q4_K_USED;
                    p_w[j] = lm.h_top_w[i];
                }
                dense_copy_pinned(lm.d_meta, lm.h_meta, o_w + (size_t)n_pairs * sizeof(float), d.stream);
                if (!cu(cudaGetLastError())) break;

                auto dev = [&](size_t o) { return lm.d_meta + o; };
                auto launch = [&](const Batch &b) {
                    moe_launch_prefill_hits(ld, reinterpret_cast<const uint8_t *const *>(dev(0)),
                                            reinterpret_cast<const uint8_t *const *>(dev(o_dn)),
                                            reinterpret_cast<const int *>(dev(o_ex)) + b.task0,
                                            reinterpret_cast<const int *>(dev(o_toff)) + b.task0,
                                            reinterpret_cast<const int *>(dev(o_tnt)) + b.task0,
                                            reinterpret_cast<const int *>(dev(o_tok)) + b.pair0,
                                            reinterpret_cast<const float *>(dev(o_w)) + b.pair0,
                                            lm.rows.moe_xq8, f32_gu ? lm.d_x_f32 : nullptr,
                                            scr.d_moe_act, scr.d_moe_aq8, lm.rows.block_out,
                                            n_uniq, b.n_tasks, b.n_pairs, S, tile, d.stream);
                };
                auto first_after = [&](int u) { // first batch past experts [0, u)
                    size_t b = 0;
                    while (b < batches.size() && batches[b].u_end <= u) ++b;
                    return b;
                };
                const size_t b_evict = first_after(n_evict), b_hit = first_after(n_hit);
                const int k_up = n_up / GROUP, n_late = (n_miss + GROUP - 1) / GROUP - k_up; // groups: uploaded, still to upload
                size_t hb = 0, mb = b_hit;
                tm.mark(LmTimer::GROUP, d.stream);
                while (hb < (n_late ? b_evict : b_hit)) launch(batches[hb++]);
                tm.mark(LmTimer::HIT, d.stream);

                for (int u0 = n_hit; u0 < n_uniq; u0 += GROUP) {
                    const int cnt_g = std::min(GROUP, n_uniq - u0), k = (u0 - n_hit) / GROUP, g = k % lm.n_groups;
                    if (k >= k_up) {
                        // Spread the remaining hit batches over the late groups so that uploads overlap them.
                        const size_t h_to = b_evict + ((b_hit - b_evict) * (k - k_up + 1) + n_late - 1) / n_late;
                        while (hb < h_to) launch(batches[hb++]);
                        tm.mark(LmTimer::HIT, d.stream);
                        // Rather than wait for a staging slot, do the CPU share now.
                        if (!pinned && cudaEventQuery(lm.ev_stage[n_staged % lm.n_stage]) == cudaErrorNotReady && !run_cpu()) break;
                        if (!upload(k, cnt_g)) break;
                    }
                    if (!cu(cudaStreamWaitEvent(d.stream, lm.ev_dma[g], 0))) break;
                    tm.mark(LmTimer::DMA_WAIT, d.stream);
                    while (mb < batches.size() && batches[mb].u_end <= u0 + cnt_g) launch(batches[mb++]);
                    for (int u = u0; u < u0 + cnt_g; ++u) {
                        const int e = order[u];
                        if (victim_of[e] < 0) continue;
                        uint8_t *dst = d.cache.replace(il, victim_of[e], e, cnt[e]);
                        if (!dst) continue; // refused: the victim stays resident
                        if (!cu(cudaMemcpyAsync(dst, gu[u], ld.slot_bytes, cudaMemcpyDeviceToDevice, d.stream))) {
                            (void)d.cache.replace(il, e, victim_of[e], cnt[victim_of[e]]); // slot still holds the victim
                            break;
                        }
                    }
                    if (d.verify_failed || !cu(cudaEventRecord(lm.ev_done[g], d.stream))) break;
                    tm.mark(LmTimer::MISS_GPU, d.stream);
                }
                if (d.verify_failed || !run_cpu()) break;
                if (cpu_rows > 0) { // always added last, so the sum does not depend on timing
                    tm.mark(LmTimer::CPU_WAIT, d.stream);
                    dense_scatter_add_rows(lm.rows.block_out, scr.h_miss_out, h_rows, Q4_N_EMBD, cpu_rows, d.stream);
                    if (!cu(cudaGetLastError())) break;
                }
            }

            if (d.verify_failed) {
                cudaStreamSynchronize(d.copy_stream);
                cudaStreamSynchronize(d.stream);
                break;
            }

            // Last combine, head and MTP warm-up need the whole super-chunk to have left the last layer.
            const bool is_last = off + S >= n;
            for (int t0 = 0; t0 < S; t0 += cap) {
                const int C = std::min(cap, S - t0);
                const bool last_sub = is_last && t0 + C >= S;
                const PfRows r = rows_at(t0);
                d.pf_combine(Q4_N_LAYERS - 1, scr, r, C);
                if (last_sub) *last_am = d.pf_head(scr, r, C);
                const int T_mtp = (last_sub && !d.mtp_catchup_on) ? C - 1 : C;
                if (d.cfg.use_mtp && T_mtp > 0) {
                    d.pf_mtp_warm(scr, r, tokens + off + t0, n - off - t0, *last_am,
                                  lm.h_emb + (size_t)t0 * Q4_N_EMBD, pos + t0, T_mtp);
                }
            }
            if (d.dflash && tap0 < S) d.dflash->context(DFlash2Drafter::Taps::at(lm.d_taps, lm.tap_rows), S - tap0, pos + tap0, d.stream);
            tm.mark(LmTimer::HEAD, d.stream);
            if (!cu(cudaStreamSynchronize(d.stream))) break;
            tm.collect();
            tm.marks.clear();

            if (d.cfg.use_lookup) d.suffix_drafter.append(tokens + off, (size_t)S);
            for (int k = 0; k < (S + Q4_MAX_VERIFY_T - 1) / Q4_MAX_VERIFY_T; ++k) d.cache.finish_tick(d.copy_stream);
            off += S;
        }
    }

    // Workspace is freed: give the borrowed tail back to the cache and refill its slots.
    const double t_reload = now_ms();
    if (released > 0) {
        d.cache.reclaim_tail_bytes(d.stream, d.copy_stream, free0);
        if (!d.cache.refill_empty_slots(d.copy_stream, uses.data())) {
            fprintf(stderr, "[leanlab] LM-Prefill: cache refill failed, its slots stay empty\n");
        }
    }
    if (!ok) {
        fprintf(stderr, "[leanlab] LM-Prefill: workspace does not fit, using chunked prefill\n");
        return false;
    }
    if (d.cfg.prof) {
        fprintf(stderr, "[leanlab] LM-Prefill: passA=%.1fms group=%.1fms hit=%.1fms dma_wait=%.1fms miss_gpu=%.1fms "
                        "cpu_wait=%.1fms head=%.1fms reload=%.1fms (S=%d chunks=%d streamed=%d early=%d res=%d ring=%d cpu=%d in %.1fms)\n",
                tm.ms[LmTimer::PASS_A], tm.ms[LmTimer::GROUP], tm.ms[LmTimer::HIT], tm.ms[LmTimer::DMA_WAIT],
                tm.ms[LmTimer::MISS_GPU], tm.ms[LmTimer::CPU_WAIT], tm.ms[LmTimer::HEAD], now_ms() - t_reload,
                S_max, n_chunks, n_streamed, n_early, n_resident, ring_slots, n_cpu, cpu_ms);
    }
    d.check_cuda("prefill_layer_major");
    return true;
}

int32_t LeanLabEngine::prefill(const int32_t *tokens, int n, int pos0) {
    Impl &d = *impl_;
    int32_t last_am = 0;
    if (n <= 0) return 0;
    d.verify_failed = false;

    // Legacy T<=12 forward_verify loop, used as a safe fallback if we cannot
    // allocate the chunked-prefill scratch inside the VRAM reserve region.
    auto legacy_prefill = [&]() -> int32_t {
        int off = 0;
        int32_t legacy_last = 0;
        while (off < n) {
            int T = std::min(Q4_MAX_VERIFY_T, n - off);
            int32_t am[Q4_MAX_VERIFY_T];
            int32_t *am_ptr = (off + T < n) ? nullptr : am;
            if (!forward_verify(tokens + off, T, pos0 + off, am_ptr, nullptr, nullptr)) {
                d.check_cuda("prefill_forward");
                d.verify_failed = true;
                return legacy_last;
            }
            commit_verify(T, pos0 + off, tokens + off);
            if (d.cfg.use_mtp) {
                // The last prompt cell pairs with the first generated token.
                const bool last = (off + T >= n);
                int32_t next[Q4_MAX_VERIFY_T];
                for (int t = 0; t < T; ++t) next[t] = (off + t + 1 < n) ? tokens[off + t + 1] : am[t];
                if (!mtp_catchup(pos0 + off, next, (last && !d.mtp_catchup_on) ? T - 1 : T)) {
                    d.check_cuda("prefill_kv_oom");
                    return legacy_last;
                }
            }
            if (am_ptr) legacy_last = am[T - 1];
            off += T;
        }
        d.check_cuda("prefill_legacy");
        return legacy_last;
    };

    // Ensure elastic KV/indexer physical growth happens BEFORE allocating scratch so the
    // VMM arbitration sees the full reserve and does not over-borrow from ExpertCache.
    if (!d.ensure_kv_pos(pos0 + n)) {
        d.check_cuda("prefill_kv_oom");
        return legacy_prefill();
    }

    // Below ~500 tokens most experts serve too few tokens to pay for their upload (measured break-even).
    if (runtime::env_on(runtime::kEnvLmPrefill, true) && n > std::max(d.cfg.pf_chunk, 512) &&
        prefill_layer_major(tokens, n, pos0, &last_am)) {
        return last_am;
    }

    PfScratch scr;
    int cap = std::min(d.cfg.pf_chunk, n);
    if (cap > Q4_PF_MAX_CHUNK) cap = Q4_PF_MAX_CHUNK;
    while (cap >= 1 && !scr.alloc(cap, d.cfg.max_ctx)) {
        if (cap <= 32) { cap = 0; break; }
        cap = std::max(32, cap / 2);
    }
    if (cap == 0) return legacy_prefill();

    const PfRows rows{scr.d_res_hc, scr.d_block_out, scr.d_inject, scr.d_moe_xq8,
                      d.dflash ? DFlash2Drafter::Taps::at(d.d_taps, cap) : DFlash2Drafter::Taps{}};
    std::vector<int>   miss_ids_buf(static_cast<size_t>(cap) * Q4_K_USED, -1);
    std::vector<float> miss_w_buf(static_cast<size_t>(cap) * Q4_K_USED, 0.0f);

    int off = 0;
    while (off < n) {
        const int C = std::min(cap, n - off);
        const bool is_last_chunk = (off + C >= n);
        if (d.cfg.admit_max > 0) d.cache.wait_admits(d.stream);

        for (int t = 0; t < C; ++t) d.tok_hist[pos0 + off + t] = tokens[off + t];

        bool ple_kicked = (Q4_PLE_LAYER > 0 && d.layers[Q4_PLE_LAYER].is_ple);
        if (ple_kicked) d.kick_ple_ex(tokens + off, pos0 + off, C, scr.h_ple_emb);

        for (int t = 0; t < C; ++t) {
            host_dequant_row(d.f_shard1.ptr + d.dense_hdr.tok_embd_gguf_off,
                             d.dense_hdr.tok_embd_qtype, Q4_N_EMBD, tokens[off + t],
                             scr.h_emb + (size_t)t * Q4_N_EMBD);
        }
        cudaMemcpyAsync(scr.d_cur, scr.h_emb, (size_t)C * Q4_N_EMBD * sizeof(float),
                        cudaMemcpyHostToDevice, d.stream);
        dense_hc_init(scr.d_cur, scr.d_res_hc, C, d.stream);

        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            const LayerWeights &L = d.layers[il];

            if (L.is_ple) {
                if (ple_kicked) {
                    d.wait_ple();
                    ple_kicked = false;
                } else {
                    for (int t = 0; t < C; ++t) {
                        d.compute_ple_host(tokens[off + t], pos0 + off + t,
                                           scr.h_ple_emb + (size_t)t * Q4_PLE_DIM);
                    }
                }
            }
            d.pf_mixer_router(il, scr, rows, scr.h_ple_emb, pos0 + off, C);
            cudaMemcpyAsync(scr.h_top_idx, scr.d_top_idx, (size_t)C * Q4_K_USED * sizeof(int),
                            cudaMemcpyDeviceToHost, d.stream);
            cudaMemcpyAsync(scr.h_top_w, scr.d_top_w, (size_t)C * Q4_K_USED * sizeof(float),
                            cudaMemcpyDeviceToHost, d.stream);
            const bool need_x_host = d.layer_needs_q80[il];
            if (d.cfg.q8k_d2h && !need_x_host) {
                dense_quant_q8_K(scr.d_cur, scr.d_cur_q8k, Q4_N_EMBD, C, d.stream);
                cudaMemcpyAsync(scr.h_cur_q8k, scr.d_cur_q8k,
                                (size_t)C * (Q4_N_EMBD / 256) * sizeof(DenseQ8KBlock),
                                cudaMemcpyDeviceToHost, d.stream);
            } else {
                cudaMemcpyAsync(scr.h_cur, scr.d_cur, (size_t)C * Q4_N_EMBD * sizeof(float),
                                cudaMemcpyDeviceToHost, d.stream);
            }
            cudaEventRecord(scr.ev_router, d.stream);

            // Shared expert + MoE activation quantization overlap host router wait.
            d.pf_shexp(il, scr, rows, C);

            cudaEventSynchronize(scr.ev_router);

            if (d.cfg.record_profile) d.cache.record_routes(il, scr.h_top_idx, C * Q4_K_USED);
            // Host grouped routing over all C tokens.
            for (int e = 0; e < Q4_N_EXPERTS; ++e) scr.h_hit_map[e] = -1;
            int n_hit_uniq = 0, n_hit_pairs = 0, n_miss_pairs = 0;
            for (int t = 0; t < C; ++t) {
                const int rb = t * Q4_K_USED;
                for (int k = 0; k < Q4_K_USED; ++k) {
                    const int ex = scr.h_top_idx[rb + k];
                    const float w = scr.h_top_w[rb + k];
                    const int si = d.cache.lookup_slot(il, ex, d.cache_touch);
                    if (si >= 0) {
                        int u = scr.h_hit_map[ex];
                        if (u < 0) {
                            u = n_hit_uniq++;
                            scr.h_hit_map[ex] = u;
                            scr.h_gu_ptrs[u] = d.cache.slot_gu(si);
                            scr.h_dn_ptrs[u] = d.cache.slot_dn(si, il);
                            scr.h_hit_nt[u] = 0;
                        }
                        scr.h_pair_slot[rb + k] = u;
                        scr.h_hit_nt[u]++;
                        n_hit_pairs++;
                        miss_ids_buf[rb + k] = -1;
                        miss_w_buf[rb + k] = 0.0f;
                    } else {
                        scr.h_pair_slot[rb + k] = -1;
                        miss_ids_buf[rb + k] = ex;
                        miss_w_buf[rb + k] = w;
                        n_miss_pairs++;
                    }
                }
            }

            if (n_hit_pairs > 0) {
                int hp = 0;
                for (int u = 0; u < n_hit_uniq; ++u) {
                    scr.h_hit_off[u] = hp;
                    scr.h_hit_fill[u] = 0;
                    hp += scr.h_hit_nt[u];
                }
                for (int t = 0; t < C; ++t) {
                    const int rb = t * Q4_K_USED;
                    for (int k = 0; k < Q4_K_USED; ++k) {
                        const int u = scr.h_pair_slot[rb + k];
                        if (u < 0) continue;
                        const int idx = scr.h_hit_off[u] + scr.h_hit_fill[u]++;
                        scr.h_pair_tok[idx] = t;
                        scr.h_pair_w[idx] = scr.h_top_w[rb + k];
                    }
                }
                const int tile = moe_prefill_tile(d.expg_hdr.layers[il]);
                int n_tasks = 0;
                for (int u = 0; u < n_hit_uniq; ++u) {
                    const int nt = scr.h_hit_nt[u];
                    for (int p0 = 0; p0 < nt; p0 += tile) {
                        scr.h_task_ex[n_tasks] = u;
                        scr.h_task_off[n_tasks] = scr.h_hit_off[u] + p0;
                        scr.h_task_nt[n_tasks] = std::min(tile, nt - p0);
                        n_tasks++;
                    }
                }
                // One H2D for all of this layer's metadata. h_meta_up is only rewritten after a later
                // ev_router sync (same stream) or the chunk-end sync, so this copy has completed by then.
                size_t mb = 0;
                auto pack = [&](const void *src, size_t bytes) -> const uint8_t * {
                    memcpy(scr.h_meta_up + mb, src, bytes);
                    const uint8_t *dev = scr.d_meta + mb;
                    mb += (bytes + 7) & ~static_cast<size_t>(7);
                    return dev;
                };
                auto gu = reinterpret_cast<const uint8_t *const *>(pack(scr.h_gu_ptrs, (size_t)n_hit_uniq * sizeof(uint8_t *)));
                auto dn = reinterpret_cast<const uint8_t *const *>(pack(scr.h_dn_ptrs, (size_t)n_hit_uniq * sizeof(uint8_t *)));
                auto task_ex = reinterpret_cast<const int *>(pack(scr.h_task_ex, (size_t)n_tasks * sizeof(int)));
                auto task_off = reinterpret_cast<const int *>(pack(scr.h_task_off, (size_t)n_tasks * sizeof(int)));
                auto task_nt = reinterpret_cast<const int *>(pack(scr.h_task_nt, (size_t)n_tasks * sizeof(int)));
                auto pair_tok = reinterpret_cast<const int *>(pack(scr.h_pair_tok, (size_t)n_hit_pairs * sizeof(int)));
                auto pair_w = reinterpret_cast<const float *>(pack(scr.h_pair_w, (size_t)n_hit_pairs * sizeof(float)));
                cudaMemcpyAsync(scr.d_meta, scr.h_meta_up, mb, cudaMemcpyHostToDevice, d.stream);
                moe_launch_prefill_hits(d.expg_hdr.layers[il],
                                        gu, dn, task_ex, task_off, task_nt, pair_tok, pair_w,
                                        scr.d_moe_xq8, scr.d_cur,
                                        scr.d_moe_act, scr.d_moe_aq8,
                                        scr.d_block_out,
                                        n_hit_uniq, n_tasks, n_hit_pairs, C, tile, d.stream);
                (void)n_hit_uniq;
                (void)n_hit_pairs;
            }

            if (n_miss_pairs > 0) {
                if (need_x_host) {
                    d.cpu_pool.eval_misses_batch(il, scr.h_cur, nullptr, C,
                                                 miss_ids_buf.data(), miss_w_buf.data(),
                                                 scr.h_miss_out);
                } else {
                    d.cpu_pool.eval_misses_batch(il, nullptr, scr.h_cur_q8k, C,
                                                 miss_ids_buf.data(), miss_w_buf.data(),
                                                 scr.h_miss_out);
                }
                cudaMemcpyAsync(scr.d_miss_buf, scr.h_miss_out,
                                (size_t)C * Q4_N_EMBD * sizeof(float),
                                cudaMemcpyHostToDevice, d.stream);
                dense_add_vec(scr.d_block_out, scr.d_miss_buf, Q4_N_EMBD, C, d.stream);

                if (d.cfg.admit_max > 0) {
                    int n_um = 0;
                    for (int e = 0; e < Q4_N_EXPERTS; ++e) scr.h_uniq_seen[e] = -1;
                    for (int idx = 0; idx < C * Q4_K_USED; ++idx) {
                        const int ex = miss_ids_buf[idx];
                        if (ex < 0) continue;
                        int u = scr.h_uniq_seen[ex];
                        if (u < 0) {
                            u = n_um++;
                            scr.h_uniq_seen[ex] = u;
                            scr.h_uniq_ex[u] = ex;
                            scr.h_uniq_w[u] = miss_w_buf[idx];
                        } else {
                            scr.h_uniq_w[u] += miss_w_buf[idx];
                        }
                    }
                    int budget = d.cfg.admit_max *
                        std::max(1, (C + Q4_MAX_VERIFY_T - 1) / Q4_MAX_VERIFY_T);
                    if (budget > 16) budget = 16;
                    for (int a = 0; a < budget && a < n_um; ++a) {
                        int bu = -1;
                        float bw = -1.0f;
                        for (int u = 0; u < n_um; ++u) {
                            if (scr.h_uniq_ex[u] >= 0 && scr.h_uniq_w[u] > bw) {
                                bw = scr.h_uniq_w[u];
                                bu = u;
                            }
                        }
                        if (bu < 0) break;
                        const int ex = scr.h_uniq_ex[bu];
                        scr.h_uniq_ex[bu] = -1;
                        (void)d.cache.admit_async(il, ex, d.copy_stream);
                    }
                }
            }

            d.pf_combine(il, scr, rows, C);
        }

        // Final token argmax head (only on the last chunk's last row).
        if (is_last_chunk) {
            last_am = d.pf_head(scr, rows, C);
        }

        // MTP blk.40 warm-up over prompt positions off..off+T_mtp-1.
        if (d.cfg.use_mtp) {
            // The last prompt cell pairs with the first generated token (last_am, known by now).
            const int T_mtp = (is_last_chunk && !d.mtp_catchup_on) ? (C - 1) : C;
            if (T_mtp > 0) {
                d.pf_mtp_warm(scr, rows, tokens + off, n - off, last_am, scr.h_emb, pos0 + off, T_mtp);
            }
        }

        if (d.dflash) d.dflash->context(rows.taps, C, pos0 + off, d.stream);
        if (d.cfg.use_lookup) d.suffix_drafter.append(tokens + off, (size_t)C);
        const int n_ticks = (C + Q4_MAX_VERIFY_T - 1) / Q4_MAX_VERIFY_T;
        for (int k = 0; k < n_ticks; ++k) d.cache.finish_tick(d.copy_stream);
        cudaStreamSynchronize(d.stream);
        off += C;
    }
    d.check_cuda("prefill");
    return last_am;
}

int LeanLabEngine::cache_slots() const { return impl_->cache.total_slots(); }
uint64_t LeanLabEngine::cache_hits() const { return impl_->cache.hits(); }
uint64_t LeanLabEngine::cache_misses() const { return impl_->cache.misses(); }
bool LeanLabEngine::mtp_pinned() const { return impl_->cache.mtp_pinned(); }
bool LeanLabEngine::dflash_active() const { return impl_->dflash != nullptr; }
std::string LeanLabEngine::policy_summary() const {
    return impl_->policy.summary() + " mtp_gap=" + std::to_string(impl_->mtp_gap_cells);
}
bool LeanLabEngine::verify_failed() const { return impl_->verify_failed; }
bool LeanLabEngine::has_cuda_error() const { return impl_->last_cuda_err != cudaSuccess; }
std::string LeanLabEngine::last_cuda_error() const {
    return impl_->last_cuda_err == cudaSuccess ? "" : cudaGetErrorString(impl_->last_cuda_err);
}
void LeanLabEngine::reset_stats() {
    impl_->cache.reset_stats();
    impl_->mtp_gap_cells = 0;
    impl_->prof_ple_ms = impl_->prof_rw_ms = impl_->prof_cpu_ms = impl_->prof_gpu_sub_ms = impl_->prof_commit_ms = 0.0;
    impl_->prof_gpu_pre_ms = impl_->prof_gpu_moe_ms = impl_->prof_gpu_head_ms = 0.0;
    impl_->prof_calls = 0;
}
bool LeanLabEngine::save_profile(const char *path) const { return impl_->cache.save_profile(path); }
double LeanLabEngine::cache_hit_rate() const {
    uint64_t h = impl_->cache.hits(), m = impl_->cache.misses();
    return (h + m) ? (100.0 * (double)h / (double)(h + m)) : 0.0;
}

} // namespace leanlab
