#include "draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace leanlab {

namespace {
// Dimensionless relative shape used ONLY to scale/interpolate unmeasured widths
// from measured ones (or before the very first timing arrives).
constexpr double kPriorShape[DraftPolicy::kMaxT + 1] = {
    0.00, 1.00, 1.35, 1.70, 2.05, 2.40, 2.75, 3.10, 3.45, 3.80, 4.15, 4.50, 4.85
};

constexpr double kCostAlpha = 0.10;
constexpr double kTokAlpha = 0.05;
constexpr double kLookupDecay = 0.97;
constexpr double kMarginDecay = 0.995;

// Weak Beta priors (longer verbatim matches survive longer; larger logit margin
// implies higher MTP agreement). Real observations quickly override them.
constexpr double kLookupPriorQ[DraftPolicy::kLookupBuckets] = {0.55, 0.72, 0.86, 0.94};
constexpr double kLookupPriorN = 4.0;

constexpr double kMarginPriorA[DraftPolicy::kMarginBuckets] = {
    0.42, 0.58, 0.72, 0.82, 0.89, 0.94, 0.97, 0.99
};
constexpr double kMarginPriorN = 4.0;

constexpr double kProbeMinCount = 2.0;
} // namespace

DraftPolicy::DraftPolicy(int max_t, double switch_margin)
    : max_t_(std::clamp(max_t, 1, kMaxT)),
      switch_margin_(std::max(0.0, switch_margin)) {}

void DraftPolicy::reset() {
    // Keep learned hardware costs (cost_ms_, commit_ms_, draft_step_ms_) across
    // prompts; reset per-prompt acceptance statistics so prose/code switches adapt cleanly.
    mtp_tok_.fill(0.0);
    mtp_n_.fill(0.0);
    block_tok_ = block_ms_ = 0.0;
    lk_ok_.fill(0.0);
    lk_bad_.fill(0.0);
    mg_ok_.fill(0.0);
    mg_n_.fill(0.0);
}

void DraftPolicy::reset_stats() {
    cost_ms_.fill(0.0);
    cost_n_.fill(0.0);
    commit_ms_ = 0.0;
    commit_n_ = 0.0;
    draft_step_ms_ = 0.0;
    draft_step_n_ = 0.0;
    reset();
}

void DraftPolicy::set_sizes_mask(uint32_t mask) {
    sizes_mask_ = mask | (1u << 1); // T=1 always allowed
}

bool DraftPolicy::allowed(int T) const {
    if (T < 1 || T > max_t_) return false;
    return ((sizes_mask_ >> T) & 1u) != 0u;
}

int DraftPolicy::fit(int T) const {
    for (int t = std::min(T, max_t_); t > 1; --t) {
        if (allowed(t)) return t;
    }
    return 1;
}

int DraftPolicy::lookup_bucket(int match_len) {
    if (match_len <= 4)  return 0; // 3-4
    if (match_len <= 7)  return 1; // 5-7
    if (match_len <= 15) return 2; // 8-15
    return 3;                      // 16+
}

int DraftPolicy::margin_bucket(float margin) {
    if (margin < 0.5f) return 0;
    if (margin < 1.0f) return 1;
    if (margin < 2.0f) return 2;
    if (margin < 3.0f) return 3;
    if (margin < 4.5f) return 4;
    if (margin < 6.0f) return 5;
    if (margin < 9.0f) return 6;
    return 7;
}

double DraftPolicy::lookup_rate(int match_len) const {
    const int b = lookup_bucket(match_len);
    return (lk_ok_[b] + kLookupPriorN * kLookupPriorQ[b]) /
           (lk_ok_[b] + lk_bad_[b] + kLookupPriorN);
}

double DraftPolicy::mtp_margin_rate(float margin) const {
    const int b = margin_bucket(margin);
    return (mg_ok_[b] + kMarginPriorN * kMarginPriorA[b]) /
           (mg_n_[b] + kMarginPriorN);
}

double DraftPolicy::draft_step_ms() const {
    return draft_step_n_ > 0.0 ? draft_step_ms_ : 0.0;
}

double DraftPolicy::verify_cost_ms(int T) const {
    T = std::clamp(T, 1, max_t_);
    if (cost_n_[T] > 0.0) return cost_ms_[T];

    // Linear interpolation / scaled prior from measured widths.
    int lo = 0;
    int hi = 0;
    int first = 0;
    int last = 0;
    int prev_last = 0;
    int count = 0;

    for (int u = 1; u <= max_t_; ++u) {
        if (cost_n_[u] <= 0.0) continue;
        if (first == 0) first = u;
        prev_last = last;
        last = u;
        ++count;
        if (u < T) lo = u;
        if (u > T && hi == 0) hi = u;
    }

    if (count == 0) return kPriorShape[T];
    if (lo > 0 && hi > 0) {
        const double frac = static_cast<double>(T - lo) / static_cast<double>(hi - lo);
        return cost_ms_[lo] + (cost_ms_[hi] - cost_ms_[lo]) * frac;
    }
    if (count == 1) {
        return cost_ms_[first] * (kPriorShape[T] / kPriorShape[first]);
    }
    if (hi > 0) {
        // Below smallest measured width: scale down with prior shape.
        return std::min(cost_ms_[hi], cost_ms_[hi] * (kPriorShape[T] / kPriorShape[hi]));
    }
    // Above largest measured width: extrapolate using steeper of last segment
    // and overall slope (never flatter than measured trend).
    const double slope_last = (cost_ms_[last] - cost_ms_[prev_last]) / static_cast<double>(last - prev_last);
    const double slope_all = (cost_ms_[last] - cost_ms_[first]) / static_cast<double>(last - first);
    const double slope = std::max({0.0, slope_last, slope_all});
    return cost_ms_[last] + slope * static_cast<double>(T - last);
}

double DraftPolicy::round_cost_ms(int T, int draft_steps) const {
    const double c = verify_cost_ms(T) + (commit_n_ > 0.0 ? commit_ms_ : 0.0) +
                     draft_step_ms() * static_cast<double>(std::max(0, draft_steps));
    return c > 0.0 ? c : 1e-6;
}

double DraftPolicy::mtp_expected_tokens(int T) const {
    T = std::clamp(T, 1, kMtpMaxT);
    if (mtp_n_[T] > 0.0) return mtp_tok_[T];
    return 1.0 + 0.7 * static_cast<double>(T - 1);
}

void DraftPolicy::observe_verify_cost(int T, double ms) {
    if (!(ms > 0.0) || !std::isfinite(ms)) return;
    T = std::clamp(T, 1, max_t_);

    bool any_measured = false;
    for (int u = 1; u <= max_t_; ++u) {
        if (cost_n_[u] > 0.0) { any_measured = true; break; }
    }

    double sample = ms;
    if (cost_n_[T] == 0.0) {
        if (any_measured) {
            const double prior = verify_cost_ms(T);
            sample = std::clamp(ms, 0.5 * prior, 1.5 * prior);
        }
        cost_ms_[T] = sample;
        cost_n_[T] = 1.0;
        return;
    }

    // Clamp extreme cold/capture/jitter spikes so one outlier cannot poison a width.
    sample = std::clamp(ms, 0.5 * cost_ms_[T], 1.8 * cost_ms_[T]);
    const double alpha = std::max(kCostAlpha, 1.0 / (cost_n_[T] + 1.0));
    cost_ms_[T] = (1.0 - alpha) * cost_ms_[T] + alpha * sample;
    cost_n_[T] += 1.0;
}

void DraftPolicy::observe_commit_cost(double commit_ms) {
    if (commit_ms > 0.0 && std::isfinite(commit_ms)) {
        const double cs = commit_n_ > 0.0 ? std::clamp(commit_ms, 0.4 * commit_ms_, 2.0 * commit_ms_) : commit_ms;
        const double alpha = std::max(kCostAlpha, 1.0 / (commit_n_ + 1.0));
        commit_ms_ = commit_n_ > 0.0 ? (1.0 - alpha) * commit_ms_ + alpha * cs : cs;
        commit_n_ += 1.0;
    }
}

void DraftPolicy::observe_block(int T, int accepted, double verify_ms, double commit_ms, double draft_ms) {
    observe_verify_cost(T, verify_ms);
    observe_commit_cost(commit_ms);
    observe_block_round(accepted, verify_ms + commit_ms + draft_ms);
}

void DraftPolicy::observe_block_round(int accepted, double ms) {
    if (!(ms > 0.0) || !std::isfinite(ms)) return;
    const double a = block_ms_ > 0.0 ? kTokAlpha : 1.0;
    block_tok_ += a * (accepted + 1 - block_tok_);
    block_ms_ += a * (ms - block_ms_);
}

void DraftPolicy::observe_lookup(int T,
                                 int accepted,
                                 int match_len,
                                 double verify_ms,
                                 double commit_ms,
                                 double total_ms,
                                 double block_draft_ms) {
    T = std::clamp(T, 1, max_t_);
    const double vms = verify_ms > 0.0 ? verify_ms : (total_ms > 0.0 ? total_ms : 0.0);
    if (vms > 0.0) observe_verify_cost(T, vms);

    observe_commit_cost(commit_ms);
    if (block_draft_ms > 0.0) observe_block_round(accepted, vms + commit_ms + block_draft_ms);

    if (T >= 2) {
        const int acc = std::clamp(accepted, 0, T - 1);
        const int b = lookup_bucket(match_len);
        lk_ok_[b] = kLookupDecay * lk_ok_[b] + static_cast<double>(acc);
        lk_bad_[b] = kLookupDecay * lk_bad_[b] + (acc < T - 1 ? 1.0 : 0.0);
    }
}

void DraftPolicy::observe_mtp(int T,
                              int drafted,
                              int accepted,
                              const float *margins,
                              double verify_ms,
                              double commit_ms,
                              double draft_ms,
                              double total_ms) {
    T = std::clamp(T, 1, max_t_);
    const double vms = verify_ms > 0.0 ? verify_ms : (total_ms > 0.0 ? total_ms : 0.0);
    if (vms > 0.0) observe_verify_cost(T, vms);

    observe_commit_cost(commit_ms);

    if (drafted > 0 && draft_ms > 0.0 && std::isfinite(draft_ms)) {
        const double step = draft_ms / static_cast<double>(drafted);
        const double ds = draft_step_n_ > 0.0 ? std::clamp(step, 0.3 * draft_step_ms_, 2.0 * draft_step_ms_) : step;
        const double alpha = std::max(kCostAlpha, 1.0 / (draft_step_n_ + 1.0));
        draft_step_ms_ = draft_step_n_ > 0.0 ? (1.0 - alpha) * draft_step_ms_ + alpha * ds : ds;
        draft_step_n_ += 1.0;
    }

    const int mtp_t = std::clamp(T, 1, kMtpMaxT);
    const int acc = std::clamp(accepted, 0, std::max(0, drafted));
    const double got = static_cast<double>(acc + 1);
    const double talpha = std::max(kTokAlpha, 1.0 / (mtp_n_[mtp_t] + 1.0));
    mtp_tok_[mtp_t] = mtp_n_[mtp_t] > 0.0 ? (1.0 - talpha) * mtp_tok_[mtp_t] + talpha * got : got;
    mtp_n_[mtp_t] += 1.0;

    if (margins != nullptr && drafted > 0) {
        // Draft j was reached iff all earlier drafts held (j <= acc); it held iff j < acc.
        for (int j = 0; j < drafted && j <= acc; ++j) {
            const int b = margin_bucket(margins[j]);
            mg_ok_[b] = kMarginDecay * mg_ok_[b] + (j < acc ? 1.0 : 0.0);
            mg_n_[b] = kMarginDecay * mg_n_[b] + 1.0;
        }
    }
}

DraftPolicy::LookupPick DraftPolicy::pick_lookup(int avail_k,
                                                 int match_len,
                                                 bool mtp_checked,
                                                 bool mtp_agreed,
                                                 int mtp_T,
                                                 double draft_rate) const {
    LookupPick out;
    if (avail_k <= 0 || match_len < 3) return out;

    // Short matches (3..5) must be confirmed by MTP agreement to avoid wasting
    // long verify windows on ordinary prose.
    if (match_len < 6 && (!mtp_checked || !mtp_agreed)) return out;

    // Compute baseline MTP E / C.
    // When skipping MTP (!mtp_checked), include est_drafts * draft_step_ms in MTP's cost
    // while lookup pays zero draft cost.
    const int mtp_cap = std::min(kMtpMaxT, max_t_);
    double base = 0.0;
    if (draft_rate > 0.0) {
        base = draft_rate;
    } else if (mtp_T >= 1) {
        const int t_ref = std::clamp(mtp_T, 1, mtp_cap);
        base = mtp_expected_tokens(t_ref) / round_cost_ms(t_ref, t_ref - 1);
    } else {
        for (int t = 1; t <= mtp_cap; ++t) {
            if (!allowed(t)) continue;
            const double r = mtp_expected_tokens(t) / round_cost_ms(t, t - 1);
            if (r > base) base = r;
        }
        if (base <= 0.0) {
            base = mtp_expected_tokens(1) / round_cost_ms(1, 0);
        }
    }

    const double q = lookup_rate(match_len);
    const int k_cap = std::min(avail_k, max_t_ - 1);
    double e = 1.0;
    double qi = 1.0;
    double best = 0.0;
    int best_t = 0;

    for (int k = 1; k <= k_cap; ++k) {
        qi *= q;
        e += qi;
        const int t = k + 1;
        if (!allowed(t)) continue;
        const double r = e / round_cost_ms(t, 0);
        if (r > best) {
            best = r;
            best_t = t;
        }
    }

    if (best_t <= 1) return out;

    const int t_full = fit(k_cap + 1);
    const bool can_probe = match_len >= 8 && (!mtp_checked || mtp_agreed) &&
                           q >= 0.85 && t_full > 1 && cost_n_[t_full] < kProbeMinCount;

    if (best > base * (1.0 + switch_margin_)) {
        out.take = true;
        out.T = (can_probe && best_t < t_full) ? t_full : best_t;
        out.k = out.T - 1;
        out.score = best;
        return out;
    }

    if (can_probe && t_full > std::max(1, mtp_T)) {
        out.take = true;
        out.T = t_full;
        out.k = out.T - 1;
        out.score = best;
        return out;
    }

    return out;
}

bool DraftPolicy::keep_mtp_draft(MtpChainState &st, int idx, float margin, int cap_T) const {
    const int cap = std::clamp(cap_T, 1, std::min(kMtpMaxT, max_t_));
    if (idx <= 0) {
        st = MtpChainState{};
        st.best_val = 1.0 / round_cost_ms(1, 0);
        st.best_rows = 1;
        st.kept = 0;
    }

    const double a = mtp_margin_rate(margin);
    st.q *= a;
    st.e += st.q;

    const int rows = idx + 2;
    const double step_margin = switch_margin_ * 0.35;

    if (rows <= cap && allowed(rows)) {
        const double v = st.e / round_cost_ms(rows, rows - 1);
        if (v > st.best_val * (1.0 + step_margin)) {
            st.best_val = v;
            st.best_rows = rows;
        }
        if (cost_n_[rows] < kProbeMinCount && st.q >= 0.25) {
            st.best_rows = rows;
        }
    }

    st.kept = st.best_rows - 1;
    if (rows + 1 > cap) return false;

    const double v1 = allowed(rows + 1)
        ? (st.e + st.q * a) / round_cost_ms(rows + 1, rows)
        : 0.0;
    const double v2 = (rows + 2 <= cap && allowed(rows + 2))
        ? (st.e + st.q * a + st.q * a * a) / round_cost_ms(rows + 2, rows + 1)
        : 0.0;
    const bool probe_next = allowed(rows + 1) && cost_n_[rows + 1] < kProbeMinCount && st.q * a >= 0.25;
    return std::max(v1, v2) > st.best_val * (1.0 + step_margin) || probe_next;
}

std::string DraftPolicy::summary() const {
    std::string s;
    char buf[128];
    s.reserve(256);

    s += "costs[";
    bool first = true;
    for (int t = 1; t <= max_t_; ++t) {
        if (cost_n_[t] <= 0.0) continue;
        std::snprintf(buf, sizeof(buf), "%sT%d=%.2f", first ? "" : " ", t, cost_ms_[t]);
        s += buf;
        first = false;
    }
    if (first) s += "unmeasured";
    std::snprintf(buf, sizeof(buf), "] draft_step=%.2fms", draft_step_ms());
    s += buf;

    std::snprintf(buf, sizeof(buf), " q_lk=[%.2f %.2f %.2f %.2f]",
                  lookup_rate(3), lookup_rate(6), lookup_rate(12), lookup_rate(20));
    s += buf;

    std::snprintf(buf, sizeof(buf), " a_mg=[%.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f]",
                  mtp_margin_rate(0.2f), mtp_margin_rate(0.7f), mtp_margin_rate(1.5f), mtp_margin_rate(2.5f),
                  mtp_margin_rate(3.5f), mtp_margin_rate(5.0f), mtp_margin_rate(7.5f), mtp_margin_rate(10.0f));
    s += buf;
    return s;
}

} // namespace leanlab
