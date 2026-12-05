#ifndef INKLING2_DOORBELL_H
#define INKLING2_DOORBELL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INKLING2_DB_MAX_SLOTS  64
#define INKLING2_DB_MAX_LAYERS 24
#define INKLING2_DB_MAX_BATCH  8
#define INKLING2_DB_MAX_TOPK   8
#define INKLING2_DB_MAX_PAIRS  (INKLING2_DB_MAX_BATCH * INKLING2_DB_MAX_TOPK)

typedef struct {
    int32_t phys_layer;
    int32_t n_ids;
    int32_t topk_ids[INKLING2_DB_MAX_PAIRS];
    int32_t slot_ids[INKLING2_DB_MAX_PAIRS];
} inkling2_db_visit_log_t;

typedef struct __attribute__((aligned(64))) {
    // Cache line 0: GPU -> CPU doorbell sequence
    uint32_t ring;
    uint32_t _pad0[15];

    // Cache line 1: CPU -> GPU ack sequence
    uint32_t ack;
    uint32_t _pad1[15];

    // Cache line 2: Bidirectional abort flag (0 = ok, 1 = abort/watchdog tripped)
    uint32_t abort;
    uint32_t _pad2[15];

    // Cache line 3: Request header written by GPU before ring
    int32_t  phys_layer;
    int32_t  ncols;
    int32_t  k_used;
    int32_t  exact_flag;
    int32_t  n_miss_total;
    int32_t  _pad3[11];

    // Request payload (up to INKLING2_DB_MAX_PAIRS pairs)
    int32_t  topk_ids[INKLING2_DB_MAX_PAIRS];
    float    topk_w[INKLING2_DB_MAX_PAIRS];
    int32_t  slot_ids[INKLING2_DB_MAX_PAIRS];

    // Per-visit routing & slot log for post-forward cache accounting + admission
    inkling2_db_visit_log_t visit_log[INKLING2_DB_MAX_SLOTS];
} inkling2_doorbell_t;

typedef struct {
    const char  *d_pool_gu;
    const char  *d_pool_down;
    size_t       gu_stride;
    size_t       down_stride;
    const float *d_scale_gu;
    const float *d_scale_down;
} inkling2_db_layer_pool_t;

typedef struct {
    uint32_t    req_seq;
    int32_t     has_cpu;
    int32_t     n_hits;
    int32_t     n_active_pairs;
    int32_t     exact_flag;
    int32_t     ncols;

    const void *hit_gu[INKLING2_DB_MAX_PAIRS];
    const void *hit_dn[INKLING2_DB_MAX_PAIRS];
    float       hit_s_gu[INKLING2_DB_MAX_PAIRS];
    float       hit_s_dn_w[INKLING2_DB_MAX_PAIRS];
    uint8_t     hit_col[INKLING2_DB_MAX_PAIRS];
    int32_t     col_hit_start[INKLING2_DB_MAX_BATCH];
    int32_t     col_hit_count[INKLING2_DB_MAX_BATCH];

    uint32_t    col_mask[INKLING2_DB_MAX_PAIRS];
    uint16_t    pair_base[INKLING2_DB_MAX_PAIRS];
    float       scale_down_w[INKLING2_DB_MAX_PAIRS][INKLING2_DB_MAX_BATCH];
} inkling2_db_plan_t;

#ifdef __cplusplus
}
#endif

#endif // INKLING2_DOORBELL_H
