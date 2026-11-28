#ifndef TUFF_MOE_DISPATCH_H
#define TUFF_MOE_DISPATCH_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define TUFF_MOE_MAX_NCOLS 8
#define TUFF_MOE_MAX_UNIQUE 64

typedef struct {
    int      expert_id;
    int      slot;                         // >= 0 for GPU hit, -1 for CPU miss
    uint32_t col_mask;                     // bit c set iff column c routed this expert
    float    col_w[TUFF_MOE_MAX_NCOLS];    // routing weight for column c (0 if unset)
} tuff_moe_unique_t;

typedef struct {
    int               n_hits;
    int               n_misses;
    tuff_moe_unique_t hits[TUFF_MOE_MAX_UNIQUE];
    tuff_moe_unique_t misses[TUFF_MOE_MAX_UNIQUE];
} tuff_moe_plan_t;

// Deduplicate routed experts across `ncols` (1..8) columns into unique GPU hits (slot >= 0)
// and unique CPU misses (slot < 0), preserving first-seen deterministic order.
// `ids`, `weights`, `slots` are laid out as [ncols * k_used].
void tuff_moe_plan_ncols(
    int              ncols,
    int              k_used,
    const int       *ids,
    const float     *weights,
    const int       *slots,
    tuff_moe_plan_t *plan);
#ifdef __cplusplus
}
#endif
#endif
