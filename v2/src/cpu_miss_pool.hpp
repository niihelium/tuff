#pragma once
#include "pack_format.h"
#include <cstdint>

namespace leanlab {

class CpuMissPool {
public:
    CpuMissPool();
    ~CpuMissPool();

    // Map/attach experts_cpu.q4p base pointer + header (madvise MADV_HUGEPAGE).
    bool init(const char *experts_cpu_path, int n_threads = 8);
    void shutdown();

    const uint8_t *expert_ptr(int layer, int expert_id) const;
    const LayerExpDescCPU &layer_desc(int layer) const { return hdr_.layers[layer]; }

    // Evaluate all CPU misses for one layer across verify window T (1..4).
    // Deduplicates unique missing experts automatically, evaluates each missing expert
    // ONCE across all tokens t in 0..T-1 that routed to it using 1xT=4 AVX2 (Q3_K, Q2_K, Q2_0, Q4_K, Q5_K),
    // and writes summed output into out_accum[T * Q4_N_EMBD] (zeroed internally).
    void eval_misses(
        int layer,
        const float   *x_host,      // [T * Q4_N_EMBD]
        int            T,           // 1..4
        const int     *miss_ids,    // [T * Q4_K_USED] (negative = hit/unused)
        const float   *miss_w,      // [T * Q4_K_USED]
        float         *out_accum    // [T * Q4_N_EMBD]
    );

private:
    ExpertsCPUHeader hdr_{};
    uint8_t         *base_ = nullptr;
    size_t           map_size_ = 0;
    // Persistent worker threads pinned to physical cores {0,2,4,6,8,10,12,14}
    struct Impl;
    Impl *impl_ = nullptr;
};

} // namespace leanlab
