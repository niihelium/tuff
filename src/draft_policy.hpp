#pragma once

#include "pack_format.h"

#include <array>
#include <cstdint>
#include <string>

namespace leanlab {

// Online, zero-hardcode cost-benefit controller comparing expected committed
// tokens per millisecond (E / C) across verify window sizes T = 1..Q4_MAX_VERIFY_T.
class DraftPolicy {
public:
    static constexpr int kMaxT = Q4_MAX_VERIFY_T;
    static constexpr int kMtpMaxT = Q4_MTP_MAX_T;
    static constexpr int kLookupBuckets = 4;  // match len: 3-4, 5-7, 8-15, 16+
    static constexpr int kMarginBuckets = 8;  // top1-top2: <0.5,<1,<2,<3,<4.5,<6,<9,>=9

    explicit DraftPolicy(int max_t = Q4_MAX_VERIFY_T, double switch_margin = 0.02);

    // Resets per-prompt transient acceptance statistics while retaining learned
    // hardware timing costs (verify_cost_ms, commit_ms, draft_step_ms) across
    // prompts in a suite. Use reset_stats() to wipe everything including timings.
    void reset();

    // Clears all learned timing costs and acceptance statistics.
    void reset_stats();

    struct LookupPick {
        bool take = false;
        int k = 0;
        int T = 1;
        double score = 0.0;
    };

    // Decides whether to take a suffix-lookup window of size T = k + 1 over MTP.
    // - When `!mtp_checked && match_len >= 6`, may return take=true directly to
    //   skip blk.40 drafting whenever E_lookup / verify_cost beats MTP E / (verify + draft).
    // - When `match_len` is 3..5, requires `mtp_checked && mtp_agreed` so prose
    //   never suffers wasted long windows.
    LookupPick pick_lookup(int avail_k,
                           int match_len,
                           bool mtp_checked,
                           bool mtp_agreed,
                           int mtp_T = 0,
                           double draft_rate = 0.0) const;

    // Block drafter (DFlash-2): one flat draft cost per round, whatever the window.
    // Its measured tokens/ms, or the expected rate of a draft already paid for, is pick_lookup's `draft_rate`.
    void observe_block(int T, int accepted, double verify_ms, double commit_ms, double draft_ms);
    double block_rate() const { return block_ms_ > 0.0 ? block_tok_ / block_ms_ : 0.0; }
    double paid_rate(double tokens, int T) const { return tokens / round_cost_ms(T, 0); }

    struct MtpChainState {
        double q = 1.0;
        double e = 1.0;
        double best_val = 0.0;
        int best_rows = 1;
        int kept = 0;
    };

    // Dynamic per-step MTP drafting gate using learned a_mtp(margin) and measured
    // verify_cost_ms(T) + draft_step_ms(). Call starting with idx == 0.
    bool keep_mtp_draft(MtpChainState &st, int idx, float margin, int cap_T) const;

    void observe_lookup(int T,
                        int accepted,
                        int match_len,
                        double verify_ms,
                        double commit_ms,
                        double total_ms,
                        double block_draft_ms = 0.0); // > 0: lookup replaced a block draft that was already paid for

    void observe_mtp(int T,
                     int drafted,
                     int accepted,
                     const float *margins,
                     double verify_ms,
                     double commit_ms,
                     double draft_ms,
                     double total_ms);

    void observe_verify_cost(int T, double ms);

    double verify_cost_ms(int T) const;
    double draft_step_ms() const;
    double lookup_rate(int match_len) const;
    double mtp_margin_rate(float margin) const;

    void set_sizes_mask(uint32_t mask);
    bool allowed(int T) const;
    int fit(int T) const;
    int max_t() const { return max_t_; }

    std::string summary() const;

private:
    static int lookup_bucket(int match_len);
    static int margin_bucket(float margin);

    double mtp_expected_tokens(int T) const;
    double round_cost_ms(int T, int draft_steps) const;
    void observe_commit_cost(double ms);
    void observe_block_round(int accepted, double ms);

    int max_t_ = Q4_MAX_VERIFY_T;
    double switch_margin_ = 0.02;
    uint32_t sizes_mask_ = 0xFFFFFFFFu;

    std::array<double, kMaxT + 1> cost_ms_{};
    std::array<double, kMaxT + 1> cost_n_{};

    double commit_ms_ = 0.0;
    double commit_n_ = 0.0;

    double block_tok_ = 0.0, block_ms_ = 0.0; // EWMA per round that paid for a block draft, also if lookup replaced it

    double draft_step_ms_ = 0.0;
    double draft_step_n_ = 0.0;

    std::array<double, kMtpMaxT + 1> mtp_tok_{};
    std::array<double, kMtpMaxT + 1> mtp_n_{};

    std::array<double, kLookupBuckets> lk_ok_{};
    std::array<double, kLookupBuckets> lk_bad_{};

    std::array<double, kMarginBuckets> mg_ok_{};
    std::array<double, kMarginBuckets> mg_n_{};
};

} // namespace leanlab
