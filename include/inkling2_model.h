#ifndef INKLING2_MODEL_H
#define INKLING2_MODEL_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "gguf_parser.h"
#include "ggml_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define INKLING2_MAX_LAYERS     24
#define INKLING2_MAX_SLOTS      64
#define INKLING2_MAX_CORE       16
#define INKLING2_LOOP_CTRL_Q    0
#define INKLING2_LOOP_CTRL_K    1
#define INKLING2_LOOP_CTRL_V    2
#define INKLING2_LOOP_CTRL_FFN  3
#define INKLING2_LOOP_CTRL_COUNT 4

typedef struct {
    gguf_tensor_info_t info;
    const void        *data; // host mmap pointer
    void              *dev;  // device pointer (NULL if host-only, e.g. expert weights)
} inkling2_tensor_t;

typedef struct {
    bool is_swa;

    // Attention projections
    inkling2_tensor_t wq;              // [n_embd, n_head * head_dim]
    inkling2_tensor_t wk;              // [n_embd, n_head_kv * head_dim]
    inkling2_tensor_t wv;              // [n_embd, n_head_kv * head_dim]
    inkling2_tensor_t wo;              // [n_head * head_dim, n_embd]
    inkling2_tensor_t wqkv_gate;       // [n_embd, n_head * head_dim]

    inkling2_tensor_t attn_q_clip;     // [head_dim, n_head] F32
    inkling2_tensor_t attn_sink_proj;  // [n_embd, n_head] BF16

    // Relative-position bias
    inkling2_tensor_t attn_rel;        // [n_embd, n_rel * n_head]
    inkling2_tensor_t attn_rel_bias;   // [n_rel, n_extent] F32
    inkling2_tensor_t attn_rel_clip;   // [n_rel, n_head] F32

    // Short convolutions
    inkling2_tensor_t attn_k_conv;     // [n_conv, n_head_kv * head_dim] F32
    inkling2_tensor_t attn_v_conv;     // [n_conv, n_head_kv * head_dim] F32
    inkling2_tensor_t attn_post_conv;  // [n_conv, n_embd] F32
    inkling2_tensor_t ffn_post_conv;   // [n_conv, n_embd] F32

    // SWA vs Full-Attention input norms and dynamic conv taps
    inkling2_tensor_t attn_norm;        // [n_embd] F32 (SWA only)
    inkling2_tensor_t attn_q_inp_norm;  // [n_embd] F32 (global only)
    inkling2_tensor_t attn_k_inp_norm;  // [n_embd] F32 (global only)
    inkling2_tensor_t attn_v_inp_norm;  // [n_embd] F32 (global only)
    inkling2_tensor_t attn_k_conv_proj; // [n_embd, n_conv * n_head_kv] BF16 (global only)
    inkling2_tensor_t attn_v_conv_proj; // [n_embd, n_conv * n_head_kv] BF16 (global only)

    // Block attention residuals
    inkling2_tensor_t attn_res_query;   // [n_embd, is_swa ? 1 : 3] F32 (layer > 0)
    inkling2_tensor_t ffn_res_query;    // [n_embd] F32

    // MoE FFN
    inkling2_tensor_t ffn_norm;               // [n_embd] F32
    inkling2_tensor_t ffn_gate_inp;           // [n_embd, n_expert] F32
    inkling2_tensor_t ffn_exp_probs_b;        // [n_expert] F32 (optional)
    inkling2_tensor_t ffn_gate_up_exps;       // [n_embd, 2 * n_ff_exp, n_expert] NVFP4 or Q8_0 (host-resident)
    inkling2_tensor_t ffn_down_exps;          // [n_ff_exp, n_embd, n_expert] NVFP4 or Q8_0 (host-resident)
    inkling2_tensor_t ffn_gate_up_exps_scale; // [n_expert] F32 (NVFP4 layers only, optional)
    inkling2_tensor_t ffn_down_exps_scale;    // [n_expert] F32 (NVFP4 layers only, optional)
} inkling2_layer_t;

typedef struct {
    inkling2_tensor_t msg_query;                              // [n_embd, 4] F32
    inkling2_tensor_t ctrl_down[INKLING2_LOOP_CTRL_COUNT];    // [2 * n_embd, gate_rank] F32
    inkling2_tensor_t ctrl_gain[INKLING2_LOOP_CTRL_COUNT];    // [gate_rank, n_embd] F32
    inkling2_tensor_t ctrl_forget[INKLING2_LOOP_CTRL_COUNT];  // [gate_rank, n_embd] F32
} inkling2_loop_layer_t;

typedef struct {
    gguf_context_t *gguf;

    uint32_t block_count;          // 24 physical layers
    uint32_t embedding_length;     // 2304
    uint32_t context_length;       // 1048576
    uint32_t vocab_size;           // 201024 (padded)
    uint32_t vocab_size_unpadded;  // 200058 (real)

    uint32_t head_count;           // 24
    uint32_t head_count_kv;        // 8
    uint32_t head_dim;             // 128
    uint32_t sliding_window;       // 1024

    uint32_t relative_length;      // 16
    uint32_t relative_extent;      // 1024
    float    relative_clip;        // 8.0
    float    qk_clip;              // 22.627417
    uint32_t log_scale_floor;      // 8192
    float    log_scale_alpha;      // 0.1

    uint32_t attn_res_block_size;  // 6
    uint32_t shortconv_l_cache;    // 4
    uint32_t sconv_channels;       // 2 * head_count_kv * head_dim + 2 * embedding_length

    uint32_t expert_count;         // 128
    uint32_t expert_used_count;    // 8
    uint32_t expert_ffn_length;    // 1152
    float    expert_weights_scale; // 8.0
    float    situ_beta;            // 4.0
    float    situ_linear_beta;     // 25.0
    float    final_logit_softcapping; // 30.0
    float    rms_eps;              // 1e-6

    uint32_t loop_start;           // 6
    uint32_t loop_end;             // 18
    uint32_t loop_count;           // 3
    uint32_t loop_gate_rank;       // 64
    uint32_t n_slots;              // 24 + (3 - 1) * 12 = 48

    int32_t  bos_token_id;
    int32_t  eos_token_id;

    // Global tensors
    inkling2_tensor_t tok_embd;         // [n_embd, vocab_size] Q8_0
    inkling2_tensor_t tok_norm;         // [n_embd] F32
    inkling2_tensor_t output;           // [n_embd, vocab_size] Q8_0
    inkling2_tensor_t output_norm;      // [n_embd] F32
    inkling2_tensor_t output_res_query; // [n_embd] F32

    inkling2_layer_t      layers[INKLING2_MAX_LAYERS];
    inkling2_loop_layer_t loop_layers[INKLING2_MAX_CORE];

    int    gpu_prepared;
    size_t vram_dense_bytes;
} inkling2_model_t;

int  inkling2_model_is_arch(const char *gguf_filepath);
inkling2_model_t* inkling2_model_load(const char *gguf_filepath);
void inkling2_model_free(inkling2_model_t *model);
void inkling2_model_print_inspection(const inkling2_model_t *model);

int  inkling2_gpu_prepare(inkling2_model_t *model, int *max_context_len, int fill_ram);
void inkling2_gpu_shutdown(inkling2_model_t *model);

static inline int inkling2_layer_phys(const inkling2_model_t *m, int il) {
    if ((uint32_t)il < m->block_count) return il;
    uint32_t core_len = m->loop_end - m->loop_start;
    return (int)(m->loop_start + ((uint32_t)il - m->block_count) % core_len);
}

#ifdef __cplusplus
}
#endif

#endif // INKLING2_MODEL_H
