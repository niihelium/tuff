#ifndef TUFF_MOE_ROUTER_H
#define TUFF_MOE_ROUTER_H
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    TUFF_ROUTER_SOFTMAX_TOPK_RENORM = 0, // Qwen3.6 MoE: softmax over all experts -> top-k -> renorm
    TUFF_ROUTER_SIGMOID_BIAS_TOPK   = 1, // LFM2.5 MoE: sigmoid(logits) + bias for selection, raw sigmoid for weights -> renorm
    TUFF_ROUTER_BIAS_SOFTMAX_SCALE  = 2  // Inkling-2-Mini: softmax(logits + bias) -> top-k -> scale
} tuff_router_mode_t;

typedef struct {
    int                n_experts;
    int                top_k;
    tuff_router_mode_t mode;
    float              weight_scale; // 1.0f if unused
    int                renorm;       // 1 = normalize top-k weights to sum=1 (then multiply weight_scale)
} tuff_router_cfg_t;

// Bit-exact host Top-K router. `bias` may be NULL when unused.
void tuff_moe_router_topk(
    const tuff_router_cfg_t *cfg,
    const float             *logits,
    const float             *bias,
    int                     *out_ids,
    float                   *out_weights);
#ifdef __cplusplus
}
#endif
#endif
