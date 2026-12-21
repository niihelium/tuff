#include "suffix_drafter.hpp"

#include <algorithm>
#include <cstring>

namespace leanlab {

namespace {
constexpr size_t kMaxProbe = 16;
constexpr size_t kMaxCap3 = 1u << 16;  // 65,536 * 36B = 2.25 MiB
constexpr size_t kMaxCap6 = 1u << 17;  // 131,072 * 36B = 4.50 MiB
constexpr int kConfirmMinLen = 6;

size_t pow2_ceil(size_t x) {
    size_t p = 64;
    while (p < x) p <<= 1;
    return p;
}

uint32_t make_tag(uint64_t h) {
    const uint32_t t = static_cast<uint32_t>(h >> 32);
    return t == 0 ? 1u : t;
}
} // namespace

uint64_t SuffixDrafter::mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

uint64_t SuffixDrafter::hash3(int32_t a, int32_t b, int32_t c) {
    const uint64_t ua = static_cast<uint32_t>(a);
    const uint64_t ub = static_cast<uint32_t>(b);
    const uint64_t uc = static_cast<uint32_t>(c);
    return mix64((ua * 0x9E3779B97F4A7C15ULL) ^ mix64(ub + 0x632BE59BD9B4E019ULL) ^ (uc << 1));
}

uint64_t SuffixDrafter::hash6(int32_t t0, int32_t t1, int32_t t2,
                              int32_t t3, int32_t t4, int32_t t5) {
    uint64_t h = 0x517cc1b727220a95ULL;
    const uint32_t toks[6] = {
        static_cast<uint32_t>(t0), static_cast<uint32_t>(t1), static_cast<uint32_t>(t2),
        static_cast<uint32_t>(t3), static_cast<uint32_t>(t4), static_cast<uint32_t>(t5),
    };
    for (int i = 0; i < 6; ++i) {
        h = mix64(h ^ (static_cast<uint64_t>(toks[i]) + 0x9E3779B97F4A7C15ULL));
    }
    return h;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)),
      max_match_(std::max(min_match_, max_match)),
      capacity_tokens_(std::max<size_t>(64, capacity_tokens)) {
    const size_t cap3 = std::min(pow2_ceil(capacity_tokens_), kMaxCap3);
    const size_t cap6 = std::min(pow2_ceil(capacity_tokens_), kMaxCap6);
    table3_.assign(cap3, Slot{});
    table6_.assign(cap6, Slot{});
    mask3_ = cap3 - 1;
    mask6_ = cap6 - 1;
    hist_.reserve(capacity_tokens_);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table3_.begin(), table3_.end(), Slot{});
    std::fill(table6_.begin(), table6_.end(), Slot{});
    last_match_ = 0;
    last_hit_end_ = 0;
    last_hit_cur_ = 0;
    confirmed_end_ = 0;
    confirmed_cur_ = 0;
    has_cursor_ = false;
    cursor_confirmed_ = false;
}

void SuffixDrafter::insert_slot(std::vector<Slot> &tab, size_t mask, uint64_t h, uint32_t end_pos) {
    const uint32_t tag = make_tag(h);
    size_t idx = static_cast<size_t>(h) & mask;
    size_t victim = idx;
    uint32_t oldest_pos = tab[idx].pos[0];

    for (size_t p = 0; p < kMaxProbe; ++p) {
        Slot &s = tab[idx];
        if (s.key == tag) {
            for (int w = WAYS - 1; w > 0; --w) s.pos[w] = s.pos[w - 1];
            s.pos[0] = end_pos;
            return;
        }
        if (s.key == 0) {
            s.key = tag;
            s.pos[0] = end_pos;
            for (int w = 1; w < WAYS; ++w) s.pos[w] = 0;
            return;
        }
        if (s.pos[0] < oldest_pos) {
            oldest_pos = s.pos[0];
            victim = idx;
        }
        idx = (idx + 1) & mask;
    }

    // Bounded probe saturated: replace the least-recently-updated slot so
    // recent n-grams remain indexed under heavy capacity pressure.
    Slot &v = tab[victim];
    v.key = tag;
    v.pos[0] = end_pos;
    for (int w = 1; w < WAYS; ++w) v.pos[w] = 0;
}

const SuffixDrafter::Slot *SuffixDrafter::find_slot(const std::vector<Slot> &tab, size_t mask, uint64_t h) const {
    const uint32_t tag = make_tag(h);
    size_t idx = static_cast<size_t>(h) & mask;
    for (size_t p = 0; p < kMaxProbe; ++p) {
        const Slot &s = tab[idx];
        if (s.key == tag) return &s;
        if (s.key == 0) return nullptr;
        idx = (idx + 1) & mask;
    }
    return nullptr;
}

void SuffixDrafter::index_at(size_t end) {
    if (end >= 2) {
        const uint64_t h3 = hash3(hist_[end - 2], hist_[end - 1], hist_[end]);
        insert_slot(table3_, mask3_, h3, static_cast<uint32_t>(end));
    }
    if (end >= 5) {
        const uint64_t h6 = hash6(hist_[end - 5], hist_[end - 4], hist_[end - 3],
                                  hist_[end - 2], hist_[end - 1], hist_[end]);
        insert_slot(table6_, mask6_, h6, static_cast<uint32_t>(end));
    }
}

void SuffixDrafter::compact_half() {
    const size_t n = hist_.size();
    const size_t keep = capacity_tokens_ / 2;
    if (n <= keep) return;
    const size_t drop = n - keep;

    std::memmove(hist_.data(), hist_.data() + drop, keep * sizeof(int32_t));
    hist_.resize(keep);

    std::fill(table3_.begin(), table3_.end(), Slot{});
    std::fill(table6_.begin(), table6_.end(), Slot{});
    for (size_t end = 2; end < keep; ++end) {
        index_at(end);
    }

    if (has_cursor_) {
        if (last_hit_end_ >= drop && last_hit_cur_ >= drop) {
            last_hit_end_ -= drop;
            last_hit_cur_ -= drop;
        } else {
            has_cursor_ = false;
        }
    }
    if (cursor_confirmed_) {
        if (confirmed_end_ >= drop && confirmed_cur_ >= drop) {
            confirmed_end_ -= drop;
            confirmed_cur_ -= drop;
        } else {
            cursor_confirmed_ = false;
        }
    }
}

void SuffixDrafter::append(int32_t tok) {
    append(&tok, 1);
}

void SuffixDrafter::append(const int32_t *tokens, size_t n) {
    if (tokens == nullptr || n == 0) return;

    if (n >= capacity_tokens_) {
        reset();
        const size_t start = n - capacity_tokens_;
        for (size_t i = start; i < n; ++i) {
            hist_.push_back(tokens[i]);
            index_at(hist_.size() - 1);
        }
        return;
    }

    for (size_t i = 0; i < n; ++i) {
        if (hist_.size() >= capacity_tokens_) {
            compact_half();
        }
        hist_.push_back(tokens[i]);
        index_at(hist_.size() - 1);
    }
}

void SuffixDrafter::observe(int proposed, int accepted) {
    if (proposed <= 0 || !has_cursor_) return;
    if (accepted > 0) {
        const size_t adv = static_cast<size_t>(std::min(accepted, proposed));
        last_hit_end_ += adv;
        last_hit_cur_ += adv;
        confirmed_end_ = last_hit_end_;
        confirmed_cur_ = last_hit_cur_;
        cursor_confirmed_ = true;
    } else if (cursor_confirmed_) {
        last_hit_end_ = confirmed_end_;
        last_hit_cur_ = confirmed_cur_;
    } else {
        has_cursor_ = false;
    }
}

int SuffixDrafter::propose(int max_k, int32_t *out, int *match_len_out) {
    if (match_len_out != nullptr) *match_len_out = 0;
    last_match_ = 0;
    const size_t n = hist_.size();
    if (out == nullptr || max_k <= 0 || n < static_cast<size_t>(min_match_) + 1) {
        return 0;
    }

    const size_t cur = n - 1;
    const size_t anchor_end = cursor_confirmed_ ? confirmed_end_ : last_hit_end_;
    const bool prox_active = has_cursor_ && cursor_confirmed_ &&
                             cur > last_hit_cur_ && (cur - last_hit_cur_) <= kProxWindow &&
                             anchor_end + 1 < n;

    int best_len = 0;
    size_t best_end = 0;
    bool best_in_prox = false;
    size_t best_prox_dist = kProxWindow + 1;

    auto eval_cand = [&](size_t p) {
        if (p + 1 >= cur + 1 || p >= cur) return; // p + 1 must stay <= cur (< n)
        int len = 0;
        while (len < max_match_ && static_cast<size_t>(len) <= p &&
               hist_[p - static_cast<size_t>(len)] == hist_[cur - static_cast<size_t>(len)]) {
            ++len;
        }
        if (len < min_match_) return;

        const bool in_prox = prox_active && p >= anchor_end && (p - anchor_end) <= kProxWindow;
        const size_t pdist = in_prox ? (p - anchor_end) : (kProxWindow + 1);

        bool better = false;
        if (len > best_len) {
            better = true;
        } else if (len == best_len) {
            if (in_prox && !best_in_prox) {
                better = true;
            } else if (in_prox && best_in_prox && pdist != best_prox_dist) {
                better = (pdist < best_prox_dist);
            } else if (in_prox == best_in_prox && p > best_end) {
                better = true;
            }
        }
        if (better) {
            best_len = len;
            best_end = p;
            best_in_prox = in_prox;
            best_prox_dist = pdist;
        }
    };

    // 1) O(1) forward sequential cursor hint.
    if (has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        if (adv <= kProxWindow && last_hit_end_ + adv < cur) {
            eval_cand(last_hit_end_ + adv);
        }
    }

    const auto saturated = [&]() {
        return best_len >= max_match_ && (!prox_active || best_in_prox);
    };

    // 2) 6-gram index (immune to common code trigrams like braces/indentation).
    if (cur >= 5 && !saturated()) {
        const uint64_t h6 = hash6(hist_[cur - 5], hist_[cur - 4], hist_[cur - 3],
                                  hist_[cur - 2], hist_[cur - 1], hist_[cur]);
        if (const Slot *s6 = find_slot(table6_, mask6_, h6)) {
            for (int w = 0; w < WAYS && s6->pos[w] != 0; ++w) {
                eval_cand(s6->pos[w]);
            }
        }
    }

    // 3) 3-gram index fallback for 3..5-token matches.
    if (!saturated()) {
        const uint64_t h3 = hash3(hist_[cur - 2], hist_[cur - 1], hist_[cur]);
        if (const Slot *s3 = find_slot(table3_, mask3_, h3)) {
            for (int w = 0; w < WAYS && s3->pos[w] != 0; ++w) {
                eval_cand(s3->pos[w]);
            }
        }
    }

    // 4) Bounded forward-cursor re-lock scan in case an evicted common trigram
    //    resumes shortly after an edit hunk.
    if (prox_active && !(best_in_prox && best_len >= kConfirmMinLen)) {
        const size_t scan_lo = std::max<size_t>(2, anchor_end + 1);
        const size_t scan_hi = std::min(cur, anchor_end + kProxWindow + 1);
        const int32_t t0 = hist_[cur], t1 = hist_[cur - 1], t2 = hist_[cur - 2];
        for (size_t q = scan_lo; q < scan_hi; ++q) {
            if (hist_[q] == t0 && hist_[q - 1] == t1 && hist_[q - 2] == t2) {
                eval_cand(q);
                if (best_in_prox && best_len >= max_match_) break;
            }
        }
    }

    if (best_len < min_match_) return 0;

    last_match_ = best_len;
    if (match_len_out != nullptr) *match_len_out = best_len;

    last_hit_end_ = best_end;
    last_hit_cur_ = cur;
    has_cursor_ = true;
    if (best_len >= kConfirmMinLen) {
        confirmed_end_ = best_end;
        confirmed_cur_ = cur;
        cursor_confirmed_ = true;
    }

    int k = 0;
    for (size_t q = best_end + 1; q < n && k < max_k; ++q) {
        out[k++] = hist_[q];
    }
    return k;
}

int SuffixDrafter::propose_after(const int32_t *extra,
                                 int n_extra,
                                 int max_k,
                                 int32_t *out,
                                 int *match_len_out) {
    if (match_len_out != nullptr) *match_len_out = 0;
    if (out == nullptr || max_k <= 0) return 0;
    if (n_extra <= 0 || extra == nullptr) {
        const bool prev_has = has_cursor_;
        const bool prev_conf = cursor_confirmed_;
        const size_t prev_end = last_hit_end_;
        const size_t prev_cur = last_hit_cur_;
        const size_t prev_cend = confirmed_end_;
        const size_t prev_ccur = confirmed_cur_;
        const int prev_match = last_match_;
        const int k = propose(max_k, out, match_len_out);
        has_cursor_ = prev_has;
        cursor_confirmed_ = prev_conf;
        last_hit_end_ = prev_end;
        last_hit_cur_ = prev_cur;
        confirmed_end_ = prev_cend;
        confirmed_cur_ = prev_ccur;
        last_match_ = prev_match;
        return k;
    }

    const size_t n_hist = hist_.size();
    const size_t total = n_hist + static_cast<size_t>(n_extra);
    if (n_hist < 2 || total < static_cast<size_t>(min_match_)) return 0;

    const size_t cur = total - 1;
    auto tok_at = [&](size_t idx) -> int32_t {
        return idx < n_hist ? hist_[idx] : extra[idx - n_hist];
    };

    const size_t anchor_end = cursor_confirmed_ ? confirmed_end_ : last_hit_end_;
    const bool prox_active = has_cursor_ && cursor_confirmed_ &&
                             cur > last_hit_cur_ && (cur - last_hit_cur_) <= kProxWindow &&
                             anchor_end + 1 < n_hist;

    int best_len = 0;
    size_t best_end = 0;
    bool best_in_prox = false;
    size_t best_prox_dist = kProxWindow + 1;

    auto eval_cand = [&](size_t p) {
        // Match end and continuation must stay strictly within committed hist_.
        if (p + 1 >= n_hist) return;
        int len = 0;
        while (len < max_match_ && static_cast<size_t>(len) <= p &&
               hist_[p - static_cast<size_t>(len)] == tok_at(cur - static_cast<size_t>(len))) {
            ++len;
        }
        if (len < min_match_) return;

        const bool in_prox = prox_active && p >= anchor_end && (p - anchor_end) <= kProxWindow;
        const size_t pdist = in_prox ? (p - anchor_end) : (kProxWindow + 1);

        bool better = false;
        if (len > best_len) {
            better = true;
        } else if (len == best_len) {
            if (in_prox && !best_in_prox) {
                better = true;
            } else if (in_prox && best_in_prox && pdist != best_prox_dist) {
                better = (pdist < best_prox_dist);
            } else if (in_prox == best_in_prox && p > best_end) {
                better = true;
            }
        }
        if (better) {
            best_len = len;
            best_end = p;
            best_in_prox = in_prox;
            best_prox_dist = pdist;
        }
    };

    if (has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        if (adv <= kProxWindow && last_hit_end_ + adv + 1 < n_hist) {
            eval_cand(last_hit_end_ + adv);
        }
    }

    const auto saturated = [&]() {
        return best_len >= max_match_ && (!prox_active || best_in_prox);
    };

    if (cur >= 5 && !saturated()) {
        const uint64_t h6 = hash6(tok_at(cur - 5), tok_at(cur - 4), tok_at(cur - 3),
                                  tok_at(cur - 2), tok_at(cur - 1), tok_at(cur));
        if (const Slot *s6 = find_slot(table6_, mask6_, h6)) {
            for (int w = 0; w < WAYS && s6->pos[w] != 0; ++w) {
                eval_cand(s6->pos[w]);
            }
        }
    }

    if (!saturated()) {
        const uint64_t h3 = hash3(tok_at(cur - 2), tok_at(cur - 1), tok_at(cur));
        if (const Slot *s3 = find_slot(table3_, mask3_, h3)) {
            for (int w = 0; w < WAYS && s3->pos[w] != 0; ++w) {
                eval_cand(s3->pos[w]);
            }
        }
    }

    if (prox_active && !(best_in_prox && best_len >= kConfirmMinLen)) {
        const size_t scan_lo = std::max<size_t>(2, anchor_end + 1);
        const size_t scan_hi = std::min(n_hist - 1, anchor_end + kProxWindow + 1);
        const int32_t t0 = tok_at(cur), t1 = tok_at(cur - 1), t2 = tok_at(cur - 2);
        for (size_t q = scan_lo; q < scan_hi; ++q) {
            if (hist_[q] == t0 && hist_[q - 1] == t1 && hist_[q - 2] == t2) {
                eval_cand(q);
                if (best_in_prox && best_len >= max_match_) break;
            }
        }
    }

    if (best_len < min_match_) return 0;
    if (match_len_out != nullptr) *match_len_out = best_len;

    int k = 0;
    for (size_t q = best_end + 1; q < n_hist && k < max_k; ++q) {
        out[k++] = hist_[q];
    }
    return k;
}

} // namespace leanlab
