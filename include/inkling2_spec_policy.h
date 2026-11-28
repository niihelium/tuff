#ifndef INKLING2_SPEC_POLICY_H
#define INKLING2_SPEC_POLICY_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INKLING2_SPEC_MAX_K         7
#define INKLING2_SPEC_MAX_BATCH     (INKLING2_SPEC_MAX_K + 1)
#define INKLING2_SPEC_CONF_BINS     10
#define INKLING2_SPEC_SUF_BUCKETS   5
#define INKLING2_SPEC_PROBE_EVERY   16
#define INKLING2_SPEC_REFRESH_PLAIN 64

// O(1) Two-Zone Suffix Lookup (~704 KiB host memory: 32K ring + 2-gram zone + 3-gram zone).
#define INKLING2_SUFFIX_HIST_CAP    32768u
#define INKLING2_SUFFIX_HIST_MASK   (INKLING2_SUFFIX_HIST_CAP - 1u)
#define INKLING2_SUFFIX_Z2_CAP      8192u
#define INKLING2_SUFFIX_Z2_MASK     (INKLING2_SUFFIX_Z2_CAP - 1u)
#define INKLING2_SUFFIX_Z3_CAP      16384u
#define INKLING2_SUFFIX_Z3_MASK     (INKLING2_SUFFIX_Z3_CAP - 1u)
#define INKLING2_SUFFIX_WAYS        4
#define INKLING2_SUFFIX_PROBES      8
#define INKLING2_SUFFIX_MAX_MATCH   32

typedef struct {
    uint64_t key;
    uint32_t pos[INKLING2_SUFFIX_WAYS]; // 1-based token positions (0 = empty)
} inkling2_suffix_slot_t;

typedef struct {
    int32_t  hist[INKLING2_SUFFIX_HIST_CAP];
    uint64_t total_seen;
    inkling2_suffix_slot_t zone2[INKLING2_SUFFIX_Z2_CAP];
    inkling2_suffix_slot_t zone3[INKLING2_SUFFIX_Z3_CAP];
    int      last_match_len;
} inkling2_suffix_t;

typedef struct {
    int   max_k;
    int   step_max_k;       // per-step cap <= max_k (0 uses max_k)

    // Online verify latency curve T(m) in ms for batch sizes m = 1..8 (index 1..8).
    float base_ms[INKLING2_SPEC_MAX_BATCH + 1];
    float scale;
    int   obs_count[INKLING2_SPEC_MAX_BATCH + 1];
    long  obs_round[INKLING2_SPEC_MAX_BATCH + 1];
    long  round;
    int   since_plain;

    // EMA of DSpark per-step Markov draft cost (ms).
    float draft_ms;
    int   draft_obs_count;

    // 10-bin calibrated acceptance estimator for DSpark conf in [0, 1] (decay 0.985).
    float conf_ok[INKLING2_SPEC_CONF_BINS];
    float conf_n[INKLING2_SPEC_CONF_BINS];

    // Rolling per-position fallback acceptance rates pos_acc[0..6] (decay 0.985).
    float pos_ok[INKLING2_SPEC_MAX_K];
    float pos_n[INKLING2_SPEC_MAX_K];

    // Suffix acceptance rates by match-length bucket (decay 0.97).
    float suf_ok[INKLING2_SPEC_SUF_BUCKETS];
    float suf_n[INKLING2_SPEC_SUF_BUCKETS];

    // Probing & diagnostic counters.
    unsigned long long choose_calls;
    unsigned long long probe_count;
    unsigned long long plain_skips;
    unsigned long long suffix_chosen;
    unsigned long long suffix_drafted;
    unsigned long long suffix_accepted;
    unsigned long long early_stops;
    int   last_was_probe;

    // Embedded O(1) two-zone suffix index.
    inkling2_suffix_t suffix;
} inkling2_spec_policy_t;

// Initialize / reset policy state.
void inkling2_spec_policy_init(inkling2_spec_policy_t *policy, int max_k);
void inkling2_spec_policy_reset(inkling2_spec_policy_t *policy);

// Predicted verify latency T(m) in ms for batch size m in 1..8.
float inkling2_spec_policy_verify_ms(const inkling2_spec_policy_t *policy, int m);

// Calibrated acceptance probability for DSpark confidence `conf` in [0, 1].
float inkling2_spec_policy_conf_rate(const inkling2_spec_policy_t *policy, float conf);

// Rolling per-position fallback acceptance rate for position `pos_idx` in 0..6.
float inkling2_spec_policy_pos_acc(const inkling2_spec_policy_t *policy, int pos_idx);

// Rolling suffix acceptance rate for match length `match_len`.
float inkling2_spec_policy_suffix_rate(const inkling2_spec_policy_t *policy, int match_len);

// Choose k* in 0..max_k maximizing E[accepted(k)] / (T(k+1) + draft_cost(k)).
// Sets *use_suffix = 1 if zero-cost suffix lookup beats DSpark and 1-token decode.
// Returns 0 when 1-token decode is optimal or T(1) needs periodic refresh.
int inkling2_spec_policy_choose_k(
    inkling2_spec_policy_t *policy,
    int has_suffix_match,
    int suffix_len,
    int *use_suffix);

// Mid-draft confidence early-stop: returns 0 if cumulative confidence `prod_conf`
// at `depth` (1 <= depth < max_k) is too low for depth+1..max_k to beat current best.
int inkling2_spec_policy_should_continue(
    const inkling2_spec_policy_t *policy,
    int depth,
    float prod_conf);

// Conservative cumulative-confidence threshold for inkling2_dspark_draft_ex early break.
float inkling2_spec_policy_stop_threshold(const inkling2_spec_policy_t *policy);

// Post-draft verify depth selection using per-token DSpark confidences `confs[0..n_drafts-1]`.
// Returns optimal k* in 0..n_drafts (draft cost already sunk).
int inkling2_spec_policy_pick_verified_k(
    inkling2_spec_policy_t *policy,
    const float *confs,
    int n_drafts);

// Update timing EMAs, T(m), and acceptance bins after a step.
// `n_conf_valid` may be <= k_verified when suffix extended past DSpark.
void inkling2_spec_policy_observe(
    inkling2_spec_policy_t *policy,
    int k_verified,
    int n_accepted,
    int used_suffix,
    int suffix_match_len,
    int draft_steps,
    float draft_ms,
    float verify_ms,
    const float *confs,
    int n_conf_valid);

// Incrementally observe committed tokens in O(1) per token into the two-zone suffix index.
void inkling2_suffix_observe(inkling2_spec_policy_t *policy, const int32_t *tokens, int n);

// O(1) suffix lookup: finds longest match (>= 2 tokens) ending at `anchor_tok`
// (preceded by optional `ctx_tail[0..tail_len-1]`, or pass NULL/0 to use observed ring).
// Writes up to min(max_len, 7) continuation tokens to `out_tokens` and returns count.
int inkling2_suffix_propose(
    inkling2_spec_policy_t *policy,
    int32_t anchor_tok,
    const int32_t *ctx_tail,
    int tail_len,
    int32_t *out_tokens,
    int max_len);

#ifdef __cplusplus
}
#endif

#endif // INKLING2_SPEC_POLICY_H
