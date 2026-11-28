#ifndef INKLING2_DSPARK_H
#define INKLING2_DSPARK_H

#include "inkling2_model.h"
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Initialize DSpark drafter from GGUF, sharing target->tok_embd and target->output LM head.
// Returns 0 on success, -1 on failure.
int inkling2_dspark_init(const char *gguf_path, const inkling2_model_t *target, int max_ctx, cudaStream_t stream);

void inkling2_dspark_free(void);
int  inkling2_dspark_active(void);
void inkling2_dspark_reset(void);

// Single-token tap capture & commit (tap_idx in 0..3 for visits 5, 23, 41, 48).
void inkling2_dspark_tap_single(int tap_idx, const float *d_vec, cudaStream_t stream);
void inkling2_dspark_commit_single(int pos, cudaStream_t stream);

// Batch staging & selective commit after speculative verification (col in 0..7, tap_idx in 0..3).
void inkling2_dspark_stage_tap(int col, int tap_idx, const float *d_vec, cudaStream_t stream);
void inkling2_dspark_commit_stage(int n_keep, int pos0, cudaStream_t stream);

// Draft up to `k_req` tokens (clamped to block_size - 1 = 7) given committed anchor `anchor_tok` at `pos`
// (where context positions 0..pos-1 have already been committed).
// Returns number of drafted tokens `k`, or 0 on error.
int inkling2_dspark_draft(int32_t anchor_tok, int pos, int k_req, int32_t *out_tokens);

// Extended draft with per-step top-1 softmax probability (`out_confs[0..k-1]`, may be NULL)
// and optional early-stop threshold on cumulative confidence (`min_cum_conf_stop`, may be NULL).
int inkling2_dspark_draft_ex(
    int32_t anchor_tok,
    int pos,
    int k_req,
    int32_t *out_tokens,
    float *out_confs,
    const float *min_cum_conf_stop);

#ifdef __cplusplus
}
#endif

#endif // INKLING2_DSPARK_H
