#ifndef INKLING2_ENGINE_H
#define INKLING2_ENGINE_H

#include "inkling2_model.h"
#include "inkling2_expert_cache.h"
#include "inkling2_cpu_expert.h"
#include "inkling2_doorbell.h"
#include "sampler.h"
#include "tuff_vtable.h"
#include "tuff_vmm.h"
#include <cuda_runtime.h>
#include <pthread.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INKLING2_MAX_BLOCKS_HIST 16
#define INKLING2_MAX_BATCH       8
#define INKLING2_MAX_GLOBAL_PLANES 64

typedef struct {
    size_t offset;
    size_t head_region_bytes;
    size_t row_bytes;
} inkling2_kv_plane_t;

typedef struct {
    inkling2_model_t *model;
    int max_context_len; // global attention KV capacity

    // 48-slot F16 KV cache (40 SWA slots of len sliding_window + 8 global slots of len max_context_len)
    void *d_kv_pool;
    void *d_k_slots[INKLING2_MAX_SLOTS];
    void *d_v_slots[INKLING2_MAX_SLOTS];
    void *d_k_scale_slots[INKLING2_MAX_SLOTS];
    void *d_v_scale_slots[INKLING2_MAX_SLOTS];
    int   kv_cap[INKLING2_MAX_SLOTS];
    int   kv_type;

    // Phase 2: VMM elastic global KV backing
    int                 kv_elastic;
    int                 kv_cap_max;
    int                 kv_mapped_pos;
    tuff_vrange_t       kv_vrange;
    inkling2_kv_plane_t kv_planes[INKLING2_MAX_GLOBAL_PLANES];
    int                 n_kv_planes;

    // 48-slot F32 shortconv history: [n_slots, sconv_channels, n_conv - 1]
    float *d_conv_state;

    // Device activation & residual scratch
    float *d_cur;
    float *d_inpSA;
    float *d_ffn_inp;
    float *d_prelude;
    float *d_bank_out;
    float *d_blocks;       // [INKLING2_MAX_BLOCKS_HIST, n_embd]
    float *d_bank;         // [INKLING2_MAX_BLOCKS_HIST, n_embd]
    float *d_messages;     // [4, n_embd]
    float *d_mixed;        // [4, n_embd]
    float *d_inp[3];       // [3, n_embd]
    float *d_norm_x;       // [n_embd]
    float *d_q;            // [n_head * head_dim]
    float *d_k;            // [n_head_kv * head_dim]
    float *d_v;            // [n_head_kv * head_dim]
    float *d_r;            // [n_head * n_rel]
    float *d_k_dyn;        // [n_conv * n_head_kv]
    float *d_v_dyn;        // [n_conv * n_head_kv]
    float *d_sinks;        // [n_head]
    float *d_gate;         // [n_head * head_dim]
    float *d_attn_out;     // [n_head * head_dim]
    float *d_tmp;          // [n_embd]
    float *d_ctrl_scratch; // [2 * n_embd + gate_rank]
    float *d_mix_scratch;  // [32 + 4 * 32]

    // MoE device scratch
    int   *d_topk_ids;     // [expert_used_count]
    float *d_topk_w;       // [expert_used_count]
    float *d_moe_act;      // [expert_used_count * expert_ffn_length]
    void  *d_moe_act_q8;   // [max(8, expert_used_count) * (expert_ffn_length / 32) * 36]
    void  *d_xq8;          // [(max(n_embd, q_dim) / 32) * 36]
    float *d_moe_out;      // [n_embd]
    float *d_cpu_out;      // [n_embd]
    int   *d_has_cpu;      // [1] device flag: whether d_cpu_out holds valid miss output

    // Output logits & argmax scratch
    float *d_logits;       // [vocab_size_unpadded]
    float *d_block_max;    // [ceil(vocab_size_unpadded / 256)]
    int   *d_block_idx;    // [ceil(vocab_size_unpadded / 256)]
    int   *d_best_token;   // [1]

    // Device scalar params updated once per token (keeps CUDA graphs position/tau-invariant)
    int   *d_pos;
    float *d_tau;

    // Pinned host staging buffers
    int   *h_pos;
    float *h_tau;
    int   *h_one;          // [1] pinned constant 1 for async d_has_cpu updates
    int   *h_topk_ids;     // [expert_used_count]
    float *h_topk_w;       // [expert_used_count]
    int   *h_slots;        // [expert_used_count]
    float *h_embd;         // [n_embd]
    float *h_norm_x;       // [n_embd]
    float *h_cpu_out;      // [n_embd]
    float *h_logits;       // [vocab_size_unpadded]
    int   *h_best;         // [1]

    // Lockstep batch scratch buffers (up to INKLING2_MAX_BATCH columns, [ncols, dim] layout)
    float *d_b_cur;          // [INKLING2_MAX_BATCH * n_embd]
    float *d_b_inpSA;        // [INKLING2_MAX_BATCH * n_embd]
    float *d_b_ffn_inp;      // [INKLING2_MAX_BATCH * n_embd]
    float *d_b_prelude;      // [INKLING2_MAX_BATCH * n_embd]
    float *d_b_bank_out;     // [INKLING2_MAX_BATCH * n_embd]
    float *d_b_blocks;       // [INKLING2_MAX_BLOCKS_HIST * INKLING2_MAX_BATCH * n_embd]
    float *d_b_bank;         // [INKLING2_MAX_BLOCKS_HIST * INKLING2_MAX_BATCH * n_embd]
    float *d_b_messages;     // [4 * INKLING2_MAX_BATCH * n_embd]
    float *d_b_mixed;        // [4 * INKLING2_MAX_BATCH * n_embd]
    float *d_b_inp[3];       // [INKLING2_MAX_BATCH * n_embd] each
    float *d_b_norm_x;       // [INKLING2_MAX_BATCH * n_embd]
    float *d_b_q;            // [INKLING2_MAX_BATCH * n_head * head_dim]
    float *d_b_k;            // [INKLING2_MAX_BATCH * n_head_kv * head_dim]
    float *d_b_v;            // [INKLING2_MAX_BATCH * n_head_kv * head_dim]
    float *d_b_r;            // [INKLING2_MAX_BATCH * n_head * n_rel]
    float *d_b_k_dyn;        // [INKLING2_MAX_BATCH * n_conv * n_head_kv]
    float *d_b_v_dyn;        // [INKLING2_MAX_BATCH * n_conv * n_head_kv]
    float *d_b_sinks;        // [INKLING2_MAX_BATCH * n_head]
    float *d_b_gate;         // [INKLING2_MAX_BATCH * n_head * head_dim]
    float *d_b_attn_out;     // [INKLING2_MAX_BATCH * n_head * head_dim]
    float *d_b_tmp;          // [INKLING2_MAX_BATCH * n_embd]
    float *d_b_ctrl_scratch; // [INKLING2_MAX_BATCH * (2 * n_embd + gate_rank)]
    float *d_b_mix_scratch;  // [INKLING2_MAX_BATCH * (32 + 4 * 32)]
    float *d_b_tau;          // [INKLING2_MAX_BATCH]

    // Batch MoE device scratch
    int   *d_b_topk_ids;     // [INKLING2_MAX_BATCH * expert_used_count]
    float *d_b_topk_w;       // [INKLING2_MAX_BATCH * expert_used_count]
    float *d_b_moe_act;      // [INKLING2_MAX_BATCH * max_exp * expert_ffn_length]
    void  *d_b_moe_act_q8;   // [INKLING2_MAX_BATCH * max_exp * (expert_ffn_length / 32) * 36]
    void  *d_b_xq8;          // [INKLING2_MAX_BATCH * (max(n_embd, q_dim) / 32) * 36]
    float *d_b_moe_out;      // [INKLING2_MAX_BATCH * n_embd]
    float *d_b_cpu_out;      // [INKLING2_MAX_BATCH * n_embd]
    int   *d_b_has_cpu;      // [1] device flag: whether d_b_cpu_out holds valid miss output

    // Batch output logits & argmax scratch
    float *d_b_logits;       // [INKLING2_MAX_BATCH * vocab_size_unpadded]
    float *d_b_block_max;    // [INKLING2_MAX_BATCH * ceil(vocab_size_unpadded / 256)]
    int   *d_b_block_idx;    // [INKLING2_MAX_BATCH * ceil(vocab_size_unpadded / 256)]
    int   *d_b_best;         // [INKLING2_MAX_BATCH]

    // ShortConv per-column snapshot ring [INKLING2_MAX_BATCH, n_slots, sconv_channels, n_conv - 1]
    float *d_conv_snap;

    // Pinned host batch staging buffers
    float *h_b_embd;         // [INKLING2_MAX_BATCH * n_embd]
    float *h_b_tau;          // [INKLING2_MAX_BATCH]
    int   *h_b_topk_ids;     // [INKLING2_MAX_BATCH * expert_used_count]
    float *h_b_topk_w;       // [INKLING2_MAX_BATCH * expert_used_count]
    float *h_b_norm_x;       // [INKLING2_MAX_BATCH * n_embd]
    float *h_b_cpu_out;      // [INKLING2_MAX_BATCH * n_embd]
    int   *h_b_best;         // [INKLING2_MAX_BATCH]
    float *h_b_logits;       // [INKLING2_MAX_BATCH * vocab_size_unpadded]

    int    last_batch_n;
    int    d_has_cpu_val;
    int    d_b_has_cpu_val;

    cudaStream_t             stream;
    cudaGraphExec_t          pre_moe_graphs[INKLING2_MAX_SLOTS];
    cudaGraphExec_t          post_moe_graphs[INKLING2_MAX_SLOTS];
    uint8_t                  pre_moe_captured[INKLING2_MAX_SLOTS];
    uint8_t                  post_moe_captured[INKLING2_MAX_SLOTS];
    cudaGraphExec_t          batch_pre_moe_graphs[INKLING2_MAX_BATCH + 1][INKLING2_MAX_SLOTS];
    cudaGraphExec_t          batch_post_moe_graphs[INKLING2_MAX_BATCH + 1][INKLING2_MAX_SLOTS];
    uint8_t                  batch_pre_moe_captured[INKLING2_MAX_BATCH + 1][INKLING2_MAX_SLOTS];
    uint8_t                  batch_post_moe_captured[INKLING2_MAX_BATCH + 1][INKLING2_MAX_SLOTS];
    int                      use_graphs;
    int                      use_doorbell;
    inkling2_expert_cache_t *expert_cache;
    inkling2_cpu_expert_t   *cpu_expert;
    int                      cpu_admit;

    // H73: Continuous 48-visit CUDA graphs + mapped-memory CPU doorbell
    cudaGraphExec_t          doorbell_graphs[2];
    uint8_t                  doorbell_captured[2];
    cudaGraphExec_t          batch_doorbell_graphs[2][INKLING2_MAX_BATCH + 1];
    uint8_t                  batch_doorbell_captured[2][INKLING2_MAX_BATCH + 1];

    inkling2_doorbell_t     *h_bell;
    inkling2_doorbell_t     *d_bell;
    float                   *h_bell_x;
    float                   *d_bell_x;
    float                   *h_bell_out;
    float                   *d_bell_out;
    uint32_t                *d_seq_dev;
    inkling2_db_plan_t      *d_db_plan;
    inkling2_db_layer_pool_t *d_layer_pools;
    int32_t                 *d_slot_of;
    uint64_t                 db_watchdog_ns;

    pthread_t                db_thread;
    pthread_mutex_t          db_mu;
    pthread_cond_t           db_cv;
    int                      db_sync_init;
    int                      db_running;
    int                      db_stop;
    int                      db_armed;

    sampler_t        sampler;
    sampler_params_t sampler_params;
} inkling2_engine_t;

inkling2_engine_t* inkling2_engine_init(inkling2_model_t *model, int max_context_len);
void               inkling2_engine_free(inkling2_engine_t *eng);
int                inkling2_kv_ensure(inkling2_engine_t *eng, int need_pos);
void               inkling2_engine_set_sampler(inkling2_engine_t *eng, const sampler_params_t *params);
int32_t            inkling2_engine_forward_token(inkling2_engine_t *eng, int32_t token, int pos);
int32_t            inkling2_engine_prefill(inkling2_engine_t *eng, const int32_t *tokens, int n, int pos0);
int                inkling2_engine_forward_batch(inkling2_engine_t *eng, const int32_t *tokens, int n, int pos0,
                                                 int32_t *argmax_out, float *logits_out);
int                inkling2_engine_rollback(inkling2_engine_t *eng, int n_keep);
void               inkling2_engine_reset_context(inkling2_engine_t *eng);
void               inkling2_plato_set_capture(int active, float *dst_all_slots);
void               inkling2_plato_set_inject(int slot_0idx, const float *src_vec);

extern const engine_vtable_t inkling2_engine_vtable;

#ifdef __cplusplus
}
#endif

#endif // INKLING2_ENGINE_H
