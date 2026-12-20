#ifndef QWEN4_GPU_H
#define QWEN4_GPU_H

#include "qwen4.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qwen4_gpu_ctx qwen4_gpu_ctx_t;

// Allocates device trunk weights (~2.35 GiB), state/KV buffers, and LFRU expert cache in remaining VRAM.
// Returns NULL if CUDA/VRAM is insufficient (caller falls back to CPU path).
qwen4_gpu_ctx_t* qwen4_gpu_init(const qwen4_model_t *m, int max_seq_len);
void             qwen4_gpu_free(qwen4_gpu_ctx_t *ctx);
void             qwen4_gpu_reset(qwen4_gpu_ctx_t *ctx);

// Full single-token forward pass on GPU + hybrid LFRU/CPU-miss MoE.
// Returns greedy argmax token id, and writes logits to logits_out if non-NULL.
int32_t qwen4_gpu_forward_token(qwen4_gpu_ctx_t *ctx, int32_t token, int pos, float *logits_out);

// Batched multi-token forward (n <= Q4_MAX_BATCH, currently 1024) for prefill & speculative verification,
// plus rollback to first n_keep tokens.
int qwen4_gpu_forward_batch(qwen4_gpu_ctx_t *ctx, const int32_t *tokens, int n, int pos0,
                            int32_t *argmax_out, float *logits_out);
int qwen4_gpu_max_batch(const qwen4_gpu_ctx_t *ctx);
int qwen4_gpu_rollback(qwen4_gpu_ctx_t *ctx, int n_keep);
int32_t qwen4_gpu_mtp_draft(qwen4_gpu_ctx_t *ctx, int32_t token, int pos, int res_idx, float *out_p1);
int qwen4_gpu_has_mtp(const qwen4_gpu_ctx_t *ctx);

// Hybrid CPU-miss evaluator (AVX2 + tuff_cpool) called when LFRU cache misses occur.
void qwen4_cpu_eval_misses(
    const q4_layer_t *l,
    const float *cur_host,
    const int *miss_ids,
    const float *miss_weights,
    int n_miss,
    int n_embd,
    int inter,
    float *out_accum
);

// Batched CPU-miss evaluator (n_tok <= 512): deduplicates shared experts across tokens in the batch.
void qwen4_cpu_eval_misses_batch(
    const q4_layer_t *l,
    const float *cur_host_batch, // [n_tok * n_embd]
    int n_tok,
    const int *miss_ids,         // [n_tok * 16]
    const float *miss_weights,   // [n_tok * 16]
    const int *n_miss_per_tok,   // [n_tok]
    int n_embd,
    int inter,
    float *out_accum_batch       // [n_tok * n_embd]
);

void qwen4_cpu_pool_shutdown(void);

// Synthetic GPU parity self-test for the Q2_0 / Q2_K / Q3_K kernels added for
// GSQ-RCO Q3_K (row dot, grouped MoE, Tensor-Core prefill GEMM + MoE GEMM).
// Returns 0 on full pass, non-zero on any mismatch.
int qwen4_gpu_quant_selftest(void);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_GPU_H
