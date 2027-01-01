#pragma once
#include "pack_format.h"
#include "dflash2_drafter.hpp"
#include "hooks.h"
#include "kernels_gdn_qsa.cuh"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace leanlab {

struct EngineConfig {
    std::string pack_dir;           // /run/media/nii/pohjola/leanlab_qwen4_q3k
    std::string shard1_gguf;        // original shard 1 (for token_embd mmap read)
    std::string ple_gguf;           // original shard 2 ngram-Q8_0 (mmap read)
    std::string profile_path;       // optional expert-profile-real.bin
    bool        record_profile = false; // count trunk routes for save_profile()
    int         max_ctx      = 8192;
    int         init_ctx     = 2048; // Initial physical VMM commit (elastic growth up to max_ctx)
    KvMode      kv_mode      = KV_INT8;
    int         reserve_mib  = 256;
    int         n_threads    = 8;
    bool        use_mtp      = true;
    bool        pin_mtp      = false; // opt-in (--pin-mtp): pinning 432 MiB blk.40 loses 296 trunk slots on 8 GB VRAM (-1.6 tok/s)
    bool        use_lookup   = true;  // Phase 1.7: O(1) 3/6-gram suffix lookup + adaptive DraftPolicy
    int         lookup_min_match = 3;
    int         lookup_max_t = Q4_MAX_VERIFY_T; // max verify window T for lookup (<= 12)
    int         spec_depth   = 3; // MTP draft depth (max Q4_MTP_MAX_T - 1; verify T = depth + 1)
    int         mtp_vocab    = 96000; // draft head cap (0 = full 248320; lossless because verify uses full)
    std::string draft_model;          // DFlash-2 pack (--draft-model or TUFF_DFLASH2): replaces the MTP drafter
    std::string draft_vocab;          // optional int32 ids the DFlash-2 head scores (default: the first mtp_vocab rows)
    float       draft_conf   = 0.35f; // draft while the product of selector probabilities stays at or above this
    int         draft_depth  = DFlash2Drafter::kDrafts; // --spec with a DFlash-2 pack (0 = no drafter; init rounds down to 1, 2, 3, 5 or 7)
    float       mtp_tau      = 0.25f;
    float       mtp_margin_tau = 2.5f; // Phase 1.5/1.7 proven sweet spot (pass 0 for pure adaptive DraftPolicy)
    bool        use_hc_fuse  = true;  // Phase 1.7: H9 fused hc_combine_norm + hc_mix_prenorm
    bool        q8k_d2h      = true;  // Phase 1.7: D2H block_q8_K (9.1 KiB vs 32 KiB FP32) on 38/40 layers (+5.1 tok/s!)
    int         doorbell_sleep_ns = 64; // Phase 1.7: __nanosleep(64) beats pure spin (+1.8 tok/s)
    int         pcie_miss_min = 0;    // opt-in (--pcie-miss N): refuted on Gen3 x8 + shared DDR4-3200 (-7.3 tok/s)
    bool        use_graph    = true;
    bool        use_doorbell = true; // Phase 1.5 whole-model verify graph + mapped doorbell
    int         admit_max    = 1;
    int         pf_chunk     = 256;   // Chunked prefill chunk size C (<= Q4_PF_MAX_CHUNK)
    bool        prof         = false;
    bool        ple_ram      = false;
};

// Without an explicit --profile, prefer the profile recorded for this pack.
inline void use_pack_profile(EngineConfig &cfg) {
    const std::string path = cfg.pack_dir + "/expert-profile.bin";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return;
    cfg.profile_path = path;
    fprintf(stderr, "[leanlab] Using pack profile %s\n", path.c_str());
}

// --spec N, limited to the MTP window (DFlash-2 has its own limit).
inline void set_spec_depth(EngineConfig &cfg, int depth) {
    cfg.spec_depth = depth < 0 ? 0 : (depth > Q4_MTP_MAX_T - 1 ? Q4_MTP_MAX_T - 1 : depth);
    cfg.draft_depth = depth < 0 ? 0 : (depth > DFlash2Drafter::kDrafts ? DFlash2Drafter::kDrafts : depth);
    if (cfg.spec_depth != depth && cfg.draft_model.empty()) fprintf(stderr, "[leanlab] --spec %d clamped to %d\n", depth, cfg.spec_depth);
    cfg.use_mtp = cfg.spec_depth > 0;
}

// A verify window (plus drafting slack) still fits below max_ctx at `pos`.
inline bool has_ctx_room(const EngineConfig &cfg, int pos) { return pos + Q4_MAX_VERIFY_T + 2 < cfg.max_ctx; }

struct StepStats {
    int    rounds         = 0; // verify passes
    int    tokens_emitted = 0;
    int    drafted        = 0;
    int    accepted       = 0;
    int    lookup_steps   = 0;
    int    lookup_drafted = 0;
    int    lookup_accepted = 0;
    int    mtp_steps      = 0;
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
    void clear_pending();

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
    // Returns 0 (nothing emitted, verify_failed() set) if the verify failed; reset() before decoding again.
    int spec_step(int32_t curr_token, int pos, int32_t *emitted_out, StepStats *st = nullptr);

    // Lossless speculative decoding with host sampling callback.  The callback receives
    // (step_idx, logits_row, draft_tok_or_neg1, accepted_out) and returns the chosen token.
    // `logits_buf` must hold at least Q4_MAX_VERIFY_T * Q4_VOCAB floats (host memory).
    using SpecSampleFn = std::function<int32_t(int, float *, int32_t, int *)>;
    int spec_step_sampled(int32_t curr_token, int pos, int32_t *emitted_out,
                          float *logits_buf, const SpecSampleFn &sample_fn,
                          StepStats *st = nullptr);

    // Prefill prompt tokens (simple sequential/T=4 batched MVP for Phase 1; Phase 2 adds chunk=8192+PHOTON).
    int32_t prefill(const int32_t *tokens, int n, int pos0);

    int cache_slots() const;
    double cache_hit_rate() const;
    void reset_stats();
    bool save_profile(const char *path) const; // STRP v1; needs cfg.record_profile
    uint64_t cache_hits() const;
    uint64_t cache_misses() const;
    bool mtp_pinned() const;
    bool dflash_active() const; // the DFlash-2 drafter is loaded (--draft-model or TUFF_DFLASH2)
    std::string policy_summary() const;
    bool has_cuda_error() const;
    bool verify_failed() const; // last prefill/spec_step could not run a verify; cleared by reset()/prefill()
    std::string last_cuda_error() const;

private:
    bool precapture_verify();
    // Layer-major prefill; false (nothing run) if its workspace does not fit.
    bool prefill_layer_major(const int32_t *tokens, int n, int pos0, int32_t *last_am);
    bool mtp_catchup(int pos0, const int32_t *next_tokens, int T);
    // Draft after next_tok (position ctx_pos + 1): suffix lookup first, else DFlash-2 or MTP.
    void choose_next_draft(int32_t next_tok, int ctx_pos, int res_idx, double &draft_ms_out);
    struct Impl;
    Impl *impl_ = nullptr;
};

} // namespace leanlab
