#ifndef QWEN4_H
#define QWEN4_H

#include "gguf_parser.h"
#include "ggml_types.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    gguf_tensor_info_t info;
    const uint8_t     *data;
} q4_tensor_t;

typedef struct {
    bool is_attn;
    bool is_ple;

    // HyperConnections
    q4_tensor_t hc_attn_norm;
    q4_tensor_t hc_attn_down_inject;
    q4_tensor_t hc_attn_up;
    q4_tensor_t hc_ffn_norm;
    q4_tensor_t hc_ffn_down_inject;
    q4_tensor_t hc_ffn_up;

    // PLE (layer 1)
    q4_tensor_t ple_key;
    q4_tensor_t ple_value;
    q4_tensor_t ple_norm_key;
    q4_tensor_t ple_norm_query;
    q4_tensor_t ple_norm_conv;
    q4_tensor_t ple_conv1d;

    // Full attention (layers 3, 7, ..., 39)
    q4_tensor_t attn_q;
    q4_tensor_t attn_k;
    q4_tensor_t attn_v;
    q4_tensor_t attn_output;
    q4_tensor_t attn_q_norm;
    q4_tensor_t attn_k_norm;

    // QSA indexer (present on full-attention layers with compress_ratio > 0)
    q4_tensor_t ix_q_proj;
    q4_tensor_t ix_k_proj;
    q4_tensor_t ix_q_norm;
    q4_tensor_t ix_k_norm;
    uint32_t compress_ratio;
    bool is_qsa;

    // Gated DeltaNet (linear attention layers)
    q4_tensor_t attn_qkv_gate;
    q4_tensor_t ssm_beta_alpha;
    q4_tensor_t ssm_conv1d;
    q4_tensor_t ssm_a;
    q4_tensor_t ssm_dt_bias;
    q4_tensor_t ssm_norm;
    q4_tensor_t ssm_out;

    // MoE + Shared Expert
    q4_tensor_t ffn_gate_inp;
    q4_tensor_t ffn_gate_exps;
    q4_tensor_t ffn_up_exps;
    q4_tensor_t ffn_down_exps;
    q4_tensor_t ffn_gate_inp_shexp;
    q4_tensor_t ffn_gate_shexp;
    q4_tensor_t ffn_up_shexp;
    q4_tensor_t ffn_down_shexp;

    // NextN MTP (optional, blk.40)
    q4_tensor_t nextn_enorm;
    q4_tensor_t nextn_hnorm;
    q4_tensor_t nextn_eh_proj;
    q4_tensor_t nextn_hc_head_norm;
    q4_tensor_t nextn_hc_head_down;
    q4_tensor_t nextn_hc_head_up;
} q4_layer_t;

typedef struct {
    gguf_context_t *gguf;
    char     arch_prefix[32];
    uint32_t block_count;
    uint32_t n_embd;
    uint32_t context_length;
    uint32_t vocab_size;
    uint32_t head_count;
    uint32_t head_count_kv;
    uint32_t key_length;
    uint32_t value_length;
    uint32_t rope_dim_count;
    float    rope_freq_base;
    uint32_t rope_sections[4];
    float    rms_norm_eps;
    uint32_t hc_count;
    uint32_t hc_lowrank;

    uint32_t expert_count;
    uint32_t expert_used_count;
    uint32_t expert_ffn_len;

    uint32_t ssm_conv_kernel;
    uint32_t ssm_state_size;
    uint32_t ssm_group_count;
    uint32_t ssm_time_step_rank;
    uint32_t ssm_inner_size;

    // QSA / indexer metadata (qwen4exp)
    uint32_t idx_head_count;
    uint32_t idx_key_length;
    uint32_t idx_top_k;
    uint32_t idx_block;
    uint32_t qsa_layer_count;

    // PLE / Engram
    uint32_t ple_ngram_size;
    uint32_t ple_heads_per_ngram;
    uint32_t ple_n_heads;
    uint32_t ple_head_dim;
    uint32_t ple_conv_kernel;
    int32_t  ple_eos_token_id;
    uint64_t ple_multipliers[8];
    uint64_t ple_head_offsets[32];
    uint64_t ple_head_vocab_sizes[32];
    uint8_t  ple_layer_flags[64];

    q4_tensor_t token_embd;
    q4_tensor_t per_layer_token_embd;
    q4_tensor_t output_hc_norm;
    q4_tensor_t output_hc_down;
    q4_tensor_t output_hc_up;
    q4_tensor_t output_weight;

    q4_layer_t *layers;
    uint32_t    nextn_predict_layers;
    q4_layer_t  mtp_layer;
} qwen4_model_t;

typedef struct qwen4_engine qwen4_engine_t;

qwen4_model_t* qwen4_model_load(const char *gguf_path);
void           qwen4_model_free(qwen4_model_t *m);
void           qwen4_model_print_inspection(const qwen4_model_t *m);

qwen4_engine_t* qwen4_engine_init(const qwen4_model_t *m, int max_seq_len);
void            qwen4_engine_free(qwen4_engine_t *eng);
void            qwen4_engine_reset(qwen4_engine_t *eng);
int32_t         qwen4_engine_forward_token(qwen4_engine_t *eng, int32_t token, int pos, float *logits_out);
int             qwen4_engine_forward_batch(qwen4_engine_t *eng, const int32_t *tokens, int n, int pos0,
                                           int32_t *argmax_out, float *logits_out);
int32_t         qwen4_engine_prefill(qwen4_engine_t *eng, const int32_t *tokens, int n, int pos0);
int             qwen4_engine_rollback(qwen4_engine_t *eng, int n_keep);
int             qwen4_engine_spec_step(qwen4_engine_t *eng, int32_t curr_token, int pos,
                                       int32_t *emitted_out, int *drafted_inc, int *accepted_inc);
void            qwen4_engine_clear_draft(qwen4_engine_t *eng);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_H
