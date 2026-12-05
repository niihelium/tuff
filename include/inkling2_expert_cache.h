#ifndef INKLING2_EXPERT_CACHE_H
#define INKLING2_EXPERT_CACHE_H

#include "inkling2_model.h"
#include "inkling2_doorbell.h"
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inkling2_expert_cache inkling2_expert_cache_t;

// Create two-tier VRAM expert cache (Pool 0: NVFP4 layers 0..19, Pool 1: Q8_0 layers 20..23).
// Call AFTER all dense weights, KV caches, and scratch buffers are allocated.
inkling2_expert_cache_t* inkling2_expert_cache_create(const inkling2_model_t *model);
void inkling2_expert_cache_free(inkling2_expert_cache_t *c);

// Advance logical token step (lazy decay in moe_policy_t).
void inkling2_expert_cache_step(inkling2_expert_cache_t *c);

// Wait-free/lightweight token step advance for kept committed tokens only.
// When speculative decoding verifies N tokens and keeps n_kept, advance decay
// and rolling hit-rate stats without distorting decay on rejected branches.
void inkling2_expert_cache_step_kept(inkling2_expert_cache_t *c, int n_kept);

// Given per-expert routing hit counts from prefill for `phys_layer`, swap
// zero-hit VRAM residents (within that layer or pool, respecting protection/pending
// flags) for the prompt's hottest non-residents asynchronously on copy_stream.
void inkling2_expert_cache_prefill_replan(
    inkling2_expert_cache_t *c,
    int                      phys_layer,
    const int               *counts,
    int                      n_experts,
    int                      max_swaps);

// Hybrid CPU-miss lookup for physical layer `phys_layer` and `n_ids` selected experts.
// On hit: slots_out[i] >= 0, slot is protected for this layer's FFN, and `consumer` stream
// waits on any pending async upload event for that slot.
// On miss: slots_out[i] = -1, bit i of return mask is set.
unsigned inkling2_expert_cache_lookup_cpu(
    inkling2_expert_cache_t *c,
    int                      phys_layer,
    const int               *ids,
    int                      n_ids,
    int                     *slots_out,
    cudaStream_t             consumer);

// Asynchronously admit missed experts into VRAM on dedicated copy_stream (evicting via LES).
// Call after GPU hit kernels for `phys_layer` are enqueued so protected slots are safe.
// max_inflight bounds incomplete admission batches (0 disables admission).
void inkling2_expert_cache_admit(
    inkling2_expert_cache_t *c,
    int                      phys_layer,
    const int               *miss_ids,
    int                      n_miss,
    int                      max_inflight);

// Populate an unused decode cache slot via D2D copy from an already-staged device expert.
void inkling2_expert_cache_populate_from_dev(
    inkling2_expert_cache_t *c,
    int                      phys_layer,
    int                      exp_id,
    const void              *d_gu,
    const void              *d_down,
    cudaStream_t             stream);

// Query device pointers for a valid cache slot in `phys_layer`.
void inkling2_expert_cache_slot_ptrs(
    const inkling2_expert_cache_t *c,
    int                            phys_layer,
    int                            slot,
    void                         **d_gu_out,
    void                         **d_down_out);

// Query host pointer (pinned store or mmap) for (phys_layer, expert).
void inkling2_expert_cache_host_ptrs(
    const inkling2_expert_cache_t *c,
    int                            phys_layer,
    int                            expert,
    const void                   **h_gu_out,
    const void                   **h_down_out);

int inkling2_expert_cache_nvfp4_slots(const inkling2_expert_cache_t *c);
int inkling2_expert_cache_q8_slots(const inkling2_expert_cache_t *c);
void inkling2_expert_cache_print_stats(const inkling2_expert_cache_t *c);

// Elastic VMM pool tail release / regrow (lossless; preserves base VA pointers).
size_t inkling2_expert_cache_release_bytes(inkling2_expert_cache_t *c, size_t bytes);
void   inkling2_expert_cache_regrow(inkling2_expert_cache_t *c);

// Query immutable pool base pointers and strides for `phys_layer` (H73 device dispatch).
void inkling2_expert_cache_pool_info(
    const inkling2_expert_cache_t *c,
    int                            phys_layer,
    void                         **d_gu_base_out,
    void                         **d_down_base_out,
    size_t                        *gu_stride_out,
    size_t                        *down_stride_out);

// Drain pending bgfill submissions from previous forward pass, order `consumer`
// stream after `copy_stream`, and copy the coherent `slot_of` snapshot to device.
void inkling2_expert_cache_sync_snapshot(
    inkling2_expert_cache_t *c,
    int32_t                 *d_slot_of,
    cudaStream_t             consumer);

// Replay deterministic hit/miss accounting, moe_policy observations, and async
// admissions across all logged visits after the 48-visit CUDA graph completes.
void inkling2_expert_cache_post_forward_visits(
    inkling2_expert_cache_t       *c,
    const inkling2_db_visit_log_t *logs,
    int                            n_visits,
    int                            max_inflight);

#ifdef __cplusplus
}
#endif

#endif // INKLING2_EXPERT_CACHE_H
