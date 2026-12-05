#include "inkling2_spec_policy.h"

#include <math.h>
#include <string.h>

static const float k_base_1ms = 21.0f;
static const float k_moe_b0 = 3.2f;
static const float k_t_alpha = 0.25f;
static const float k_acc_decay = 0.97f;
static const float k_suf_decay = 0.96f;
static const float k_conf_prior_w = 2.0f;
static const float k_pos_prior_w = 2.0f;
static const float k_suf_prior_w = 2.0f;

static const float k_conf_edges[INKLING2_SPEC_CONF_BINS - 1] = {
    0.20f, 0.40f, 0.55f, 0.70f, 0.80f, 0.88f, 0.93f, 0.96f, 0.985f
};
static const float k_conf_mids[INKLING2_SPEC_CONF_BINS] = {
    0.10f, 0.30f, 0.475f, 0.625f, 0.75f, 0.84f, 0.905f, 0.945f, 0.9725f, 0.9925f
};
static const float k_pos_priors[INKLING2_SPEC_MAX_K] = {
    0.75f, 0.65f, 0.55f, 0.48f, 0.42f, 0.37f, 0.32f
};
static const float k_suf_priors[INKLING2_SPEC_SUF_BUCKETS] = {
    0.60f, 0.78f, 0.88f, 0.93f, 0.96f
};

static inline float clampf(float x, float lo, float hi) {
    if (!(x >= lo)) return lo; // handles NaN -> lo
    if (x > hi) return hi;
    return x;
}

static float moe_prior_ratio(int m) {
    if (m <= 1) return 1.0f;
    const double num = 1.0 + (double)k_moe_b0 * (1.0 - pow(15.0 / 16.0, (double)m));
    const double den = 1.0 + (double)k_moe_b0 * (1.0 - 15.0 / 16.0);
    return (float)(num / den);
}

static int conf_bin_index(float conf) {
    const float c = clampf(conf, 0.0f, 1.0f);
    int b = 0;
    while (b < INKLING2_SPEC_CONF_BINS - 1 && c >= k_conf_edges[b]) {
        ++b;
    }
    return b;
}

static int suffix_bucket_index(int match_len) {
    if (match_len <= 2) return 0;
    if (match_len == 3) return 1;
    if (match_len <= 5) return 2;
    if (match_len <= 11) return 3;
    return 4;
}

static float best_conf_rate(const inkling2_spec_policy_t *p) {
    float hi = 0.0f;
    for (int b = 0; b < INKLING2_SPEC_CONF_BINS; ++b) {
        const float r = (p->conf_ok[b] + k_conf_prior_w * k_conf_mids[b]) /
                        (p->conf_n[b] + k_conf_prior_w);
        if (r > hi) hi = r;
    }
    return clampf(hi, 0.5f, 0.995f);
}

static int eff_max_k(const inkling2_spec_policy_t *p) {
    int mk = p->max_k;
    if (p->step_max_k > 0 && p->step_max_k < mk) mk = p->step_max_k;
    if (mk < 0) mk = 0;
    if (mk > INKLING2_SPEC_MAX_K) mk = INKLING2_SPEC_MAX_K;
    return mk;
}

void inkling2_spec_policy_reset(inkling2_spec_policy_t *p) {
    if (!p) return;
    const int mk = (p->max_k > 0 && p->max_k <= INKLING2_SPEC_MAX_K) ? p->max_k : INKLING2_SPEC_MAX_K;
    memset(p, 0, sizeof(*p));
    p->max_k = mk;
    p->step_max_k = mk;
    p->scale = 1.0f;
    for (int m = 1; m <= INKLING2_SPEC_MAX_BATCH; ++m) {
        p->base_ms[m] = k_base_1ms * moe_prior_ratio(m);
    }
    p->draft_ms = 0.12f;
}

void inkling2_spec_policy_init(inkling2_spec_policy_t *p, int max_k) {
    if (!p) return;
    if (max_k < 1) max_k = 1;
    if (max_k > INKLING2_SPEC_MAX_K) max_k = INKLING2_SPEC_MAX_K;
    p->max_k = max_k;
    inkling2_spec_policy_reset(p);
}

float inkling2_spec_policy_verify_ms(const inkling2_spec_policy_t *p, int m) {
    if (!p) return k_base_1ms;
    if (m < 1) m = 1;
    if (m > INKLING2_SPEC_MAX_BATCH) m = INKLING2_SPEC_MAX_BATCH;
    const float sc = (p->scale > 1e-4f) ? p->scale : 1.0f;
    const float v = sc * p->base_ms[m];
    return v > 0.01f ? v : 0.01f;
}

float inkling2_spec_policy_conf_rate(const inkling2_spec_policy_t *p, float conf) {
    if (!p) return clampf(conf, 0.0f, 1.0f);
    const int b = conf_bin_index(conf);
    const float r = (p->conf_ok[b] + k_conf_prior_w * k_conf_mids[b]) /
                    (p->conf_n[b] + k_conf_prior_w);
    return clampf(r, 0.0f, 1.0f);
}

float inkling2_spec_policy_pos_acc(const inkling2_spec_policy_t *p, int pos_idx) {
    if (!p || pos_idx < 0 || pos_idx >= INKLING2_SPEC_MAX_K) return 0.5f;
    const float r = (p->pos_ok[pos_idx] + k_pos_prior_w * k_pos_priors[pos_idx]) /
                    (p->pos_n[pos_idx] + k_pos_prior_w);
    return clampf(r, 0.0f, 1.0f);
}

float inkling2_spec_policy_suffix_rate(const inkling2_spec_policy_t *p, int match_len) {
    if (!p) return 0.7f;
    const int b = suffix_bucket_index(match_len);
    const float r = (p->suf_ok[b] + k_suf_prior_w * k_suf_priors[b]) /
                    (p->suf_n[b] + k_suf_prior_w);
    return clampf(r, 0.0f, 1.0f);
}

int inkling2_spec_policy_choose_k(
        inkling2_spec_policy_t *p,
        int has_suffix_match,
        int suffix_len,
        int *use_suffix) {
    if (use_suffix) *use_suffix = 0;
    if (!p) return 0;

    p->last_was_probe = 0;
    const int mk = eff_max_k(p);
    if (mk <= 0) return 0;

    // Periodically refresh T(1) so the plain-step cost anchor stays accurate.
    if (p->since_plain >= INKLING2_SPEC_REFRESH_PLAIN) {
        p->plain_skips++;
        return 0;
    }

    const float t1 = inkling2_spec_policy_verify_ms(p, 1);
    float best_rate = 1.0f / t1;
    int best_k = 0;
    int best_suf = 0;

    // 1. Evaluate DSpark candidates k = 1..mk using rolling per-position acceptance + draft cost.
    float e_ds = 1.0f;
    float prod_ds = 1.0f;
    for (int k = 1; k <= mk; ++k) {
        prod_ds *= inkling2_spec_policy_pos_acc(p, k - 1);
        e_ds += prod_ds;
        const float cost = inkling2_spec_policy_verify_ms(p, k + 1) + (float)k * p->draft_ms;
        const float rate = e_ds / cost;
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }

    // 2. Evaluate zero-cost suffix lookup candidates if a match >= 2 tokens exists.
    int suf_cap = 0;
    if (has_suffix_match && suffix_len > 0) {
        suf_cap = (suffix_len < mk) ? suffix_len : mk;
        const float q = inkling2_spec_policy_suffix_rate(p, p->suffix.last_match_len);
        float e_s = 1.0f;
        float prod_s = 1.0f;
        for (int k = 1; k <= suf_cap; ++k) {
            prod_s *= q;
            e_s += prod_s;
            const float cost = inkling2_spec_policy_verify_ms(p, k + 1); // zero DSpark latency
            const float rate = e_s / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
                best_suf = 1;
            }
        }
    }

    // 3. Periodic +1 probe (every 16 picks) so stopped/shrunk depths can recover when context shifts.
    p->choose_calls++;
    if ((p->choose_calls % INKLING2_SPEC_PROBE_EVERY) == 0) {
        if (best_suf) {
            if (best_k < suf_cap) {
                best_k++;
                p->probe_count++;
                p->last_was_probe = 1;
            }
        } else if (best_k < mk) {
            best_k++;
            p->probe_count++;
            p->last_was_probe = 1;
        }
    }

    if (best_k == 0) {
        p->plain_skips++;
        return 0;
    }
    if (best_suf && use_suffix) {
        *use_suffix = 1;
        p->suffix_chosen++;
    }
    return best_k;
}

int inkling2_spec_policy_should_continue(
        const inkling2_spec_policy_t *p,
        int depth,
        float prod_conf) {
    if (!p) return 1;
    const int mk = eff_max_k(p);
    if (depth < 1 || depth >= mk) return 0;

    const float t1 = inkling2_spec_policy_verify_ms(p, 1);
    const float floor_rate = 1.0f / t1;
    const float r_hi = best_conf_rate(p);
    const float pc = clampf(prod_conf, 0.0f, 1.0f);
    const float c_cur = inkling2_spec_policy_verify_ms(p, depth + 1) + (float)depth * p->draft_ms;

    // Necessary condition for some k in depth+1..mk to beat 1/T(1) (and current floor):
    // marginal expected tokens / marginal cost > floor_rate.
    float geom = 0.0f;
    float rw = 1.0f;
    for (int k = depth + 1; k <= mk; ++k) {
        rw *= r_hi;
        geom += rw;
        const float c_k = inkling2_spec_policy_verify_ms(p, k + 1) + (float)k * p->draft_ms;
        const float d_cost = c_k - c_cur;
        if (d_cost > 1e-4f) {
            if ((pc * geom) / d_cost > floor_rate) {
                return 1;
            }
        } else if (pc * geom > 0.0f) {
            return 1;
        }
    }
    return 0;
}

float inkling2_spec_policy_stop_threshold(const inkling2_spec_policy_t *p) {
    if (!p) return 0.0f;
    const int mk = eff_max_k(p);
    if (mk <= 1) return 0.0f;

    const float t1 = inkling2_spec_policy_verify_ms(p, 1);
    const float r_hi = best_conf_rate(p);
    float min_req = 1.0f;

    for (int d = 1; d < mk; ++d) {
        const float c_d = inkling2_spec_policy_verify_ms(p, d + 1) + (float)d * p->draft_ms;
        float geom = 0.0f;
        float rw = 1.0f;
        for (int k = d + 1; k <= mk; ++k) {
            rw *= r_hi;
            geom += rw;
            const float c_k = inkling2_spec_policy_verify_ms(p, k + 1) + (float)k * p->draft_ms;
            const float d_cost = c_k - c_d;
            if (d_cost > 1e-4f && geom > 1e-4f) {
                const float req = d_cost / (t1 * geom);
                if (req < min_req) min_req = req;
            }
        }
    }
    // 0.75 safety margin so borderline drafts are refined cleanly post-draft rather than aborted.
    return clampf(0.75f * min_req, 0.0f, 0.35f);
}

int inkling2_spec_policy_pick_verified_k(
        inkling2_spec_policy_t *p,
        const float *confs,
        int n_drafts) {
    if (!p || n_drafts <= 0) return 0;
    const int mk = eff_max_k(p);
    int cap = n_drafts < mk ? n_drafts : mk;
    if (cap <= 0) return 0;
    if (!confs) return cap;

    const float t1 = inkling2_spec_policy_verify_ms(p, 1);
    float best_rate = 1.0f / t1;
    int best_k = 0;

    float e = 1.0f;
    float prod = 1.0f;
    for (int k = 1; k <= cap; ++k) {
        prod *= inkling2_spec_policy_conf_rate(p, confs[k - 1]);
        e += prod;
        const float rate = e / inkling2_spec_policy_verify_ms(p, k + 1); // draft cost already spent
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }

    if (p->last_was_probe && best_k == 0) {
        best_k = 1;
    }
    if (best_k == 0) {
        p->plain_skips++;
    }
    return best_k;
}

void inkling2_spec_policy_observe(
        inkling2_spec_policy_t *p,
        int k_verified,
        int n_accepted,
        int used_suffix,
        int suffix_match_len,
        int draft_steps,
        float draft_ms,
        float verify_ms,
        const float *confs,
        int n_conf_valid) {
    if (!p) return;
    if (k_verified < 0) k_verified = 0;
    if (k_verified > INKLING2_SPEC_MAX_K) k_verified = INKLING2_SPEC_MAX_K;
    if (n_accepted < 0) n_accepted = 0;
    if (n_accepted > k_verified) n_accepted = k_verified;

    p->round++;
    const int m_rows = k_verified + 1;
    if (m_rows == 1) {
        p->since_plain = 0;
    } else {
        p->since_plain++;
    }

    // 1. Update verify latency curve T(m) and global scale EMA.
    if (verify_ms > 0.0f && verify_ms < 10000.0f) {
        const float ratio = verify_ms / p->base_ms[m_rows];
        if (p->obs_count[1] == 0 && p->round == 1) {
            p->scale = clampf(ratio, 0.05f, 20.0f);
        } else {
            p->scale = (1.0f - k_t_alpha) * p->scale + k_t_alpha * clampf(ratio, 0.05f, 20.0f);
        }
        const float norm_ms = verify_ms / ((p->scale > 1e-4f) ? p->scale : 1.0f);
        if (p->obs_count[m_rows] == 0) {
            p->base_ms[m_rows] = norm_ms;
        } else {
            const float inv_n = 1.0f / (float)(p->obs_count[m_rows] + 1);
            const float w = (inv_n > k_t_alpha) ? inv_n : k_t_alpha;
            p->base_ms[m_rows] = (1.0f - w) * p->base_ms[m_rows] + w * norm_ms;
        }
        p->obs_count[m_rows]++;
        p->obs_round[m_rows] = p->round;
    }

    // 2. Update DSpark per-step draft cost EMA.
    if (draft_steps > 0 && draft_ms > 0.0f && draft_ms < 5000.0f) {
        const float per_step = draft_ms / (float)draft_steps;
        if (p->draft_obs_count == 0) {
            p->draft_ms = per_step;
        } else {
            const float inv_n = 1.0f / (float)(p->draft_obs_count + 1);
            const float w = (inv_n > k_t_alpha) ? inv_n : k_t_alpha;
            p->draft_ms = (1.0f - w) * p->draft_ms + w * per_step;
        }
        p->draft_obs_count++;
    }

    // 3. Update acceptance statistics.
    if (k_verified > 0) {
        const int judged = (n_accepted < k_verified) ? (n_accepted + 1) : k_verified;
        if (used_suffix) {
            const int b = suffix_bucket_index(suffix_match_len);
            p->suf_ok[b] = k_suf_decay * p->suf_ok[b] + (float)n_accepted;
            p->suf_n[b]  = k_suf_decay * p->suf_n[b]  + (float)judged;
            p->suffix_drafted += (unsigned long long)k_verified;
            p->suffix_accepted += (unsigned long long)n_accepted;
        } else {
            const int limit = (n_conf_valid > 0 && n_conf_valid < judged) ? n_conf_valid : judged;
            for (int j = 0; j < limit; ++j) {
                const float hit = (j < n_accepted) ? 1.0f : 0.0f;
                p->pos_ok[j] = k_acc_decay * p->pos_ok[j] + hit;
                p->pos_n[j]  = k_acc_decay * p->pos_n[j]  + 1.0f;
                if (confs) {
                    const int b = conf_bin_index(confs[j]);
                    p->conf_ok[b] = k_acc_decay * p->conf_ok[b] + hit;
                    p->conf_n[b]  = k_acc_decay * p->conf_n[b]  + 1.0f;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// O(1) Two-Zone Suffix Lookup
// ---------------------------------------------------------------------------
static inline uint64_t suffix_mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

static inline uint64_t suffix_key2(int32_t a, int32_t b) {
    const uint64_t x = ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
    return suffix_mix64(x ^ 0x9E3779B97F4A7C15ULL) | 1ULL;
}

static inline uint64_t suffix_key3(int32_t a, int32_t b, int32_t c) {
    const uint64_t h = suffix_mix64((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL ^
                                    suffix_mix64((uint64_t)(uint32_t)b + 0x632BE59BD9B4E019ULL) ^
                                    ((uint64_t)(uint32_t)c << 1));
    return h | 1ULL;
}

static inkling2_suffix_slot_t *suffix_find_insert(
        inkling2_suffix_slot_t *table,
        uint32_t mask,
        uint64_t key) {
    const uint32_t h = (uint32_t)(key & (uint64_t)mask);
    int oldest_idx = (int)h;
    uint32_t oldest_pos = UINT32_MAX;

    for (int p = 0; p < INKLING2_SUFFIX_PROBES; ++p) {
        const uint32_t idx = (h + (uint32_t)p) & mask;
        if (table[idx].key == key) {
            return &table[idx];
        }
        if (table[idx].key == 0ULL) {
            table[idx].key = key;
            memset(table[idx].pos, 0, sizeof(table[idx].pos));
            return &table[idx];
        }
        if (table[idx].pos[0] < oldest_pos) {
            oldest_pos = table[idx].pos[0];
            oldest_idx = (int)idx;
        }
    }

    // Bounded probe window full: evict stalest slot in-place so probe chains stay intact.
    table[oldest_idx].key = key;
    memset(table[oldest_idx].pos, 0, sizeof(table[oldest_idx].pos));
    return &table[oldest_idx];
}

static const inkling2_suffix_slot_t *suffix_find_ro(
        const inkling2_suffix_slot_t *table,
        uint32_t mask,
        uint64_t key) {
    const uint32_t h = (uint32_t)(key & (uint64_t)mask);
    for (int p = 0; p < INKLING2_SUFFIX_PROBES; ++p) {
        const uint32_t idx = (h + (uint32_t)p) & mask;
        if (table[idx].key == key) return &table[idx];
        if (table[idx].key == 0ULL) return NULL;
    }
    return NULL;
}

static inline void suffix_slot_push(inkling2_suffix_slot_t *slot, uint32_t pos1) {
    for (int w = INKLING2_SUFFIX_WAYS - 1; w > 0; --w) {
        slot->pos[w] = slot->pos[w - 1];
    }
    slot->pos[0] = pos1;
}

void inkling2_suffix_observe(inkling2_spec_policy_t *policy, const int32_t *tokens, int n) {
    if (!policy || !tokens || n <= 0) return;
    inkling2_suffix_t *s = &policy->suffix;
    for (int i = 0; i < n; ++i) {
        const uint64_t pos0 = s->total_seen;
        s->hist[pos0 & INKLING2_SUFFIX_HIST_MASK] = tokens[i];
        s->total_seen = pos0 + 1ULL;

        if (pos0 >= 1ULL) {
            const int32_t t0 = s->hist[(pos0 - 1ULL) & INKLING2_SUFFIX_HIST_MASK];
            const int32_t t1 = tokens[i];
            const uint32_t pos1 = (uint32_t)(pos0 + 1ULL); // 1-based monotonic position
            suffix_slot_push(suffix_find_insert(s->zone2, INKLING2_SUFFIX_Z2_MASK, suffix_key2(t0, t1)), pos1);
            if (pos0 >= 2ULL) {
                const int32_t tm1 = s->hist[(pos0 - 2ULL) & INKLING2_SUFFIX_HIST_MASK];
                suffix_slot_push(suffix_find_insert(s->zone3, INKLING2_SUFFIX_Z3_MASK, suffix_key3(tm1, t0, t1)), pos1);
            }
        }
    }
}

static inline int suffix_hist_valid(const inkling2_suffix_t *s, uint64_t pos) {
    if (pos >= s->total_seen) return 0;
    return (s->total_seen - 1ULL - pos) < (uint64_t)INKLING2_SUFFIX_HIST_CAP;
}

int inkling2_suffix_propose(
        inkling2_spec_policy_t *policy,
        int32_t anchor_tok,
        const int32_t *ctx_tail,
        int tail_len,
        int32_t *out_tokens,
        int max_len) {
    if (!policy || !out_tokens || max_len <= 0) return 0;
    inkling2_suffix_t *s = &policy->suffix;
    s->last_match_len = 0;

    int cap = max_len < INKLING2_SPEC_MAX_K ? max_len : INKLING2_SPEC_MAX_K;
    if (cap <= 0 || s->total_seen < 2ULL) return 0;

    // Build reverse query sequence q_rev[0..q_len-1] where q_rev[0] == anchor_tok.
    int32_t q_rev[INKLING2_SUFFIX_MAX_MATCH];
    int q_len = 0;
    uint64_t cur_pos = 0;

    if (ctx_tail && tail_len > 0) {
        q_rev[q_len++] = anchor_tok;
        for (int i = tail_len - 1; i >= 0 && q_len < INKLING2_SUFFIX_MAX_MATCH; --i) {
            q_rev[q_len++] = ctx_tail[i];
        }
        cur_pos = s->total_seen;
    } else {
        const uint64_t last_pos = s->total_seen - 1ULL;
        if (s->hist[last_pos & INKLING2_SUFFIX_HIST_MASK] == anchor_tok) {
            cur_pos = last_pos;
            for (int k = 0; k < INKLING2_SUFFIX_MAX_MATCH && (uint64_t)k <= last_pos; ++k) {
                const uint64_t p = last_pos - (uint64_t)k;
                if (!suffix_hist_valid(s, p)) break;
                q_rev[q_len++] = s->hist[p & INKLING2_SUFFIX_HIST_MASK];
            }
        } else {
            cur_pos = s->total_seen;
            q_rev[q_len++] = anchor_tok;
            for (int k = 0; k < INKLING2_SUFFIX_MAX_MATCH - 1 && (uint64_t)k <= last_pos; ++k) {
                const uint64_t p = last_pos - (uint64_t)k;
                if (!suffix_hist_valid(s, p)) break;
                q_rev[q_len++] = s->hist[p & INKLING2_SUFFIX_HIST_MASK];
            }
        }
    }

    if (q_len < 2) return 0;

    const inkling2_suffix_slot_t *slots[2] = {
        (q_len >= 3) ? suffix_find_ro(s->zone3, INKLING2_SUFFIX_Z3_MASK, suffix_key3(q_rev[2], q_rev[1], q_rev[0])) : NULL,
        suffix_find_ro(s->zone2, INKLING2_SUFFIX_Z2_MASK, suffix_key2(q_rev[1], q_rev[0]))
    };

    int best_len = 0;
    uint64_t best_pos = 0;
    int found = 0;

    for (int z = 0; z < 2; ++z) {
        const inkling2_suffix_slot_t *slot = slots[z];
        if (!slot) continue;
        for (int w = 0; w < INKLING2_SUFFIX_WAYS; ++w) {
            const uint32_t pos1 = slot->pos[w];
            if (pos1 == 0u) break;
            const uint64_t p = (uint64_t)pos1 - 1ULL;
            if (p >= cur_pos || !suffix_hist_valid(s, p)) continue;

            int len = 0;
            while (len < q_len && (uint64_t)len <= p) {
                const uint64_t hp = p - (uint64_t)len;
                if (!suffix_hist_valid(s, hp)) break;
                if (s->hist[hp & INKLING2_SUFFIX_HIST_MASK] != q_rev[len]) break;
                ++len;
            }
            if (len >= 2 && (len > best_len || (len == best_len && p > best_pos))) {
                best_len = len;
                best_pos = p;
                found = 1;
            }
        }
    }

    if (!found || best_len < 2) return 0;

    // Require at least one available continuation token in history or valid periodic overlap.
    s->last_match_len = best_len;
    const uint64_t period = cur_pos - best_pos;
    int k = 0;
    for (int i = 0; i < cap; ++i) {
        const uint64_t src = best_pos + 1ULL + (uint64_t)i;
        if (suffix_hist_valid(s, src)) {
            out_tokens[k++] = s->hist[src & INKLING2_SUFFIX_HIST_MASK];
        } else if (period > 0ULL && (uint64_t)i >= period) {
            out_tokens[k++] = out_tokens[i - (int)period];
        } else {
            break;
        }
    }
    return k;
}
