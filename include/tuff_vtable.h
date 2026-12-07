#ifndef TUFF_VTABLE_H
#define TUFF_VTABLE_H

#include <stdint.h>
#include <stdbool.h>
#include "sampler.h"
#include "gguf_parser.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TUFF_ARCH_UNKNOWN = 0,
    TUFF_ARCH_QWEN35MOE,   // Qwen3.6 / Qwen3.5 hybrid DeltaNet + MoE
    TUFF_ARCH_LFM2,        // Liquid AI LFM2 / LFM2.5 Dense (ShortConv + GQA)
    TUFF_ARCH_LFM2MOE,     // Liquid AI LFM2.5 MoE (ShortConv + GQA + Sparse MoE)
    TUFF_ARCH_QWEN35,      // Qwen3.5 dense hybrid DeltaNet + gated attention
    TUFF_ARCH_QWEN4_MOE,   // Qwen4 MoE (general.architecture == "qwen4_moe"): qwen35moe-family hybrid
    TUFF_ARCH_QWEN4EXP_MOE,// Qwen4-Exp MoE (general.architecture == "qwen4exp"): experimental Qwen4 variant
    TUFF_ARCH_INKLING2_LOOP // Thinking Machines Inkling 2 Mini (Looped Hybrid SWA+RelPos + ShortConv + MoE)
} tuff_arch_t;

// Architecture detection function (reads GGUF general.architecture once)
tuff_arch_t tuff_detect_arch(const char *gguf_filepath);
const char* tuff_arch_to_string(tuff_arch_t arch);

// Unified Engine Virtual Method Table
typedef struct engine_vtable {
    tuff_arch_t arch;
    const char *name;

    // Model lifecycle
    void*           (*model_load)(const char *path);
    void            (*model_free)(void *model);
    void            (*model_print_inspection)(const void *model);
    gguf_context_t* (*model_get_gguf)(void *model);
    int32_t         (*model_get_bos)(void *model);
    int32_t         (*model_get_eos)(void *model);
    uint32_t        (*model_get_vocab_size)(void *model);

    // GPU allocation and weight preparation
    int             (*gpu_prepare)(void *model, int *max_context_len, int fill_ram);
    void            (*gpu_shutdown)(void *model);

    // Engine lifecycle
    void*           (*engine_init)(void *model, int max_context_len);
    void            (*engine_free)(void *engine);
    void            (*engine_set_sampler)(void *engine, const sampler_params_t *params);
    // Forget the current sequence (KV / recurrent state) so the next token is fed at position 0.
    void            (*engine_reset)(void *engine);

    // Single-token greedy / sampled decode step (the inner loop call)
    int32_t         (*engine_forward_token)(void *engine, int32_t token, int pos);

    // Optional (NULL when unsupported, e.g. the Qwen engine): batched multi-token forward for speculative-decoding
    // verification, bit-identical to n consecutive forward_token calls; and rollback to the first n_keep tokens of
    // the last batch. Return 0 on success.
    int             (*engine_forward_batch)(void *engine, const int32_t *tokens, int n, int pos0,
                                            int32_t *argmax_out, float *logits_out /* nullable, [n*vocab] host */);
    int             (*engine_rollback)(void *engine, int n_keep);

    // Optional (NULL on architectures without a chunked prefill): high-throughput chunked prompt prefill.
    // Processes tokens[0..n) at positions pos0..pos0+n-1 and returns the sampled/greedy next token, or -1 on error.
    int32_t         (*engine_prefill)(void *eng, const int32_t *tokens, int n, int pos0);
} engine_vtable_t;

// VTable registry getters
const engine_vtable_t* tuff_get_vtable(tuff_arch_t arch);

#ifdef __cplusplus
}
#endif

#endif // TUFF_VTABLE_H
