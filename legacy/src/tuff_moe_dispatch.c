#include "tuff_moe_dispatch.h"

static void plan_add_entry(
        tuff_moe_unique_t *arr,
        int               *count,
        int                eid,
        int                slot,
        int                col,
        float              w) {
    int u = -1;
    const int n = *count;
    for (int j = 0; j < n; ++j) {
        if (arr[j].expert_id == eid) {
            u = j;
            break;
        }
    }
    if (u < 0) {
        if (n >= TUFF_MOE_MAX_UNIQUE) return;
        u = n;
        *count = n + 1;
        arr[u].expert_id = eid;
        arr[u].slot      = slot;
        arr[u].col_mask  = 0u;
        for (int c = 0; c < TUFF_MOE_MAX_NCOLS; ++c) {
            arr[u].col_w[c] = 0.0f;
        }
    }
    arr[u].col_mask   |= (1u << col);
    arr[u].col_w[col] += w;
}

void tuff_moe_plan_ncols(
        int              ncols,
        int              k_used,
        const int       *ids,
        const float     *weights,
        const int       *slots,
        tuff_moe_plan_t *plan) {
    if (!plan) return;
    plan->n_hits   = 0;
    plan->n_misses = 0;
    if (!ids || !weights || !slots || ncols <= 0 || k_used <= 0) return;
    if (ncols > TUFF_MOE_MAX_NCOLS) ncols = TUFF_MOE_MAX_NCOLS;

    for (int c = 0; c < ncols; ++c) {
        for (int k = 0; k < k_used; ++k) {
            const int   idx  = c * k_used + k;
            const int   eid  = ids[idx];
            const float w    = weights[idx];
            const int   slot = slots[idx];
            if (slot >= 0) {
                plan_add_entry(plan->hits, &plan->n_hits, eid, slot, c, w);
            } else {
                plan_add_entry(plan->misses, &plan->n_misses, eid, -1, c, w);
            }
        }
    }
}
