#ifndef INKLING2_EXPERT_CACHE_H
#define INKLING2_EXPERT_CACHE_H

#include "inkling2_model.h"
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

#ifdef __cplusplus
}
#endif

#endif // INKLING2_EXPERT_CACHE_H
