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

    // Evaluate all CPU misses for one layer across verify window T (1..Q4_MAX_VERIFY_T).
    // Deduplicates unique missing experts automatically, evaluates each missing expert
    // ONCE across all tokens t in 0..T-1 that routed to it using 1xT<=4 AVX2 chunks (Q3_K, Q2_K, Q2_0, Q4_K, Q5_K),
    // and writes summed output into out_accum[T * Q4_N_EMBD] (zeroed internally).
    void eval_misses(
        int layer,
        const float   *x_host,      // [T * Q4_N_EMBD]
        int            T,           // 1..Q4_MAX_VERIFY_T
        const int     *miss_ids,    // [T * Q4_K_USED] (negative = hit/unused)
        const float   *miss_w,      // [T * Q4_K_USED]
        float         *out_accum    // [T * Q4_N_EMBD]
    );

    // Same as eval_misses, but takes pre-quantized Q8_K activations (DenseQ8KBlock, 292 B each)
    // directly and skips quantize_row_q8_K completely.
    // Note: if a layer requires Q80Act (i.e. QT_Q2_0 gate/up on L0/L1), callers must use
    // eval_misses() with FP32 x_host instead.
    void eval_misses_q8k(
        int layer,
        const void    *x_q8k_host,  // [T * (Q4_N_EMBD/256)] DenseQ8KBlock (292 B each)
        int            T,           // 1..Q4_MAX_VERIFY_T
        const int     *miss_ids,    // [T * Q4_K_USED] (negative = hit/unused)
        const float   *miss_w,      // [T * Q4_K_USED]
        float         *out_accum    // [T * Q4_N_EMBD]
    );

    // Chunked-prefill batch entry point (T up to Q4_PF_MAX_CHUNK). Reads each unique
    // missing expert ONCE from DDR4 and computes its dot products across all assigned
    // tokens (row held hot in registers/L1, tokens in groups of 4). Deterministic
    // accumulation into out_accum[T * Q4_N_EMBD] (zeroed internally).
    // Pass either x_q8k_host (pre-quantized Q8_K blocks from GPU, 292 B each) or
    // x_host FP32 (required for QT_Q2_0 layers).  Layer 37's down qt=Q2_0 is handled
    // internally from x_host; x_q8k_host may be null for any layer that needs Q80 acts.
    void eval_misses_batch(
        int layer,
        const float *x_host,
        const void  *x_q8k_host,
        int          T,
        const int   *miss_ids,   // [T * Q4_K_USED]
        const float *miss_w,     // [T * Q4_K_USED]
        float       *out_accum   // [T * Q4_N_EMBD]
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
