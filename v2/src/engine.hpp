#pragma once
#include "pack_format.h"
#include "hooks.h"
#include "kernels_gdn_qsa.cuh"
#include <cstdint>
#include <string>
#include <vector>

namespace leanlab {

struct EngineConfig {
    std::string pack_dir;           // /run/media/nii/pohjola/leanlab_qwen4_q3k
    std::string shard1_gguf;        // original shard 1 (for token_embd mmap read)
    std::string ple_gguf;           // original shard 2 ngram-Q8_0 (mmap read)
    std::string profile_path;       // optional expert-profile-real.bin
    int         max_ctx      = 8192;
    KvMode      kv_mode      = KV_INT8;
    int         reserve_mib  = 256;
    int         n_threads    = 8;
    bool        use_mtp      = true;
    int         spec_depth   = 3;   // up to Q4_MAX_VERIFY_T - 1 = 3 (verify T=4)
    int         mtp_vocab    = 96000; // draft head cap (0 = full 248320; lossless because verify uses full)
    float       mtp_tau      = 0.25f;
    float       mtp_margin_tau = 0.0f; // early-stop draft when top1-top2 logit margin < tau (0 = off)
    bool        use_graph    = true;
    bool        use_doorbell = true; // Phase 1.5 whole-model verify graph + mapped doorbell
    int         admit_max    = 1;
    bool        prof         = false;
    bool        ple_ram      = false;
};

struct StepStats {
    int    tokens_emitted = 0;
    int    drafted        = 0;
    int    accepted       = 0;
    double ms_verify      = 0.0;
    double ms_draft       = 0.0;
    double ms_commit      = 0.0;
    double ms_router_wait = 0.0;
    double ms_gpu_hits    = 0.0;
    double ms_cpu_miss    = 0.0;
    double ms_ple_host    = 0.0;
    double ms_attn_gdn    = 0.0;
    int    n_hit_pairs    = 0;
    int    n_miss_pairs   = 0;
};

class LeanLabEngine {
public:
    LeanLabEngine();
    ~LeanLabEngine();

    bool init(const EngineConfig &cfg);
    void shutdown();
    void reset();

    // Exact forward verify for T tokens (1..4) starting at pos0.
    // Does NOT mutate persistent GDN state! Call commit_verify(n_accept, pos0) right after.
    bool forward_verify(const int32_t *tokens, int T, int pos0,
                        int32_t *argmax_out, float *logits_out = nullptr,
                        const LayerHooks *hooks = nullptr);

    // Commits the first n_accept (1..T) tokens into persistent GDN state (1 launch!) & PLE history.
    void commit_verify(int n_accept, int pos0, const int32_t *tokens);

    // Draft up to depth tokens using blk.40 Dec7 MTP from target hidden state row `res_idx` at `pos`.
    int mtp_draft(int32_t last_token, int pos, int res_idx,
                  int32_t *draft_out, int max_depth, float *p1_out = nullptr);

    // Full decode step: uses MTP speculative verify (1..spec_depth+1 tokens emitted, 100% greedy lossless).
    int spec_step(int32_t curr_token, int pos, int32_t *emitted_out, StepStats *st = nullptr);

    // Prefill prompt tokens (simple sequential/T=4 batched MVP for Phase 1; Phase 2 adds chunk=8192+PHOTON).
    int32_t prefill(const int32_t *tokens, int n, int pos0);

    int cache_slots() const;
    double cache_hit_rate() const;
    void reset_stats();
    uint64_t cache_hits() const;
    uint64_t cache_misses() const;

private:
    struct Impl;
    Impl *impl_ = nullptr;
};

} // namespace leanlab
