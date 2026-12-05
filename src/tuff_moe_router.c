#include "tuff_moe_router.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define TUFF_ROUTER_STACK_EXPERTS 1024

// Bit-exact match to softmax() in src/cpu_ops.c.
static void softmax_inplace(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; ++i) {
        x[i] *= inv_sum;
    }
}

// Bit-exact match to host_topk_softmax() in src/engine.c: selects top-k by
// maintaining an unsorted k-element buffer and replacing the first minimum.
static void select_topk_minreplace(const float *scores, int n_experts, int k_used, int *ti, float *tv) {
    for (int k = 0; k < k_used; ++k) {
        ti[k] = k;
        tv[k] = scores[k];
    }
    for (int i = k_used; i < n_experts; ++i) {
        float val = scores[i];
        int min_pos = 0;
        float min_val = tv[0];
        for (int k = 1; k < k_used; ++k) {
            if (tv[k] < min_val) {
                min_val = tv[k];
                min_pos = k;
            }
        }
        if (val > min_val) {
            tv[min_pos] = val;
            ti[min_pos] = i;
        }
    }
}

// Deterministic greedy Top-K selection: descending score order, ties broken
// by smallest expert index (strict '>' when scanning e = 0..n_experts-1).
static void select_topk_ordered(
        const float *sel,
        const float *weights_src,
        int          n_experts,
        int          k_used,
        uint8_t     *used,
        int         *out_ids,
        float       *out_weights) {
    for (int e = 0; e < n_experts; ++e) {
        used[e] = 0;
    }
    for (int k = 0; k < k_used; ++k) {
        int best_e = -1;
        float best_sel = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            if (!used[e] && (best_e < 0 || sel[e] > best_sel)) {
                best_sel = sel[e];
                best_e = e;
            }
        }
        used[best_e] = 1;
        out_ids[k] = best_e;
        out_weights[k] = weights_src[best_e];
    }
}

static void renorm_and_scale(float *w, int k_used, int renorm, float weight_scale) {
    if (renorm) {
        float psum = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            psum += w[k];
        }
        const float inv_sum = 1.0f / (psum + 1e-20f);
        for (int k = 0; k < k_used; ++k) {
            w[k] *= inv_sum;
        }
    }
    if (weight_scale != 1.0f) {
        for (int k = 0; k < k_used; ++k) {
            w[k] *= weight_scale;
        }
    }
}

void tuff_moe_router_topk(
        const tuff_router_cfg_t *cfg,
        const float             *logits,
        const float             *bias,
        int                     *out_ids,
        float                   *out_weights) {
    if (!cfg || !logits || !out_ids || !out_weights) return;
    const int n_experts = cfg->n_experts;
    if (n_experts <= 0 || cfg->top_k <= 0) return;
    const int k_used = (cfg->top_k > n_experts) ? n_experts : cfg->top_k;

    if (cfg->mode == TUFF_ROUTER_SOFTMAX_TOPK_RENORM && cfg->renorm) {
        // Exact host_topk_softmax() sequence from src/engine.c.
        select_topk_minreplace(logits, n_experts, k_used, out_ids, out_weights);
        softmax_inplace(out_weights, k_used);
        if (cfg->weight_scale != 1.0f) {
            for (int k = 0; k < k_used; ++k) {
                out_weights[k] *= cfg->weight_scale;
            }
        }
        return;
    }

    float stack_prob[TUFF_ROUTER_STACK_EXPERTS];
    float stack_sel[TUFF_ROUTER_STACK_EXPERTS];
    uint8_t stack_used[TUFF_ROUTER_STACK_EXPERTS];

    float *prob = stack_prob;
    float *sel  = stack_sel;
    uint8_t *used = stack_used;
    float *heap_f = NULL;
    uint8_t *heap_u = NULL;

    if (n_experts > TUFF_ROUTER_STACK_EXPERTS) {
        heap_f = (float *)malloc((size_t)n_experts * 2u * sizeof(float));
        heap_u = (uint8_t *)malloc((size_t)n_experts * sizeof(uint8_t));
        if (!heap_f || !heap_u) {
            free(heap_f);
            free(heap_u);
            return;
        }
        prob = heap_f;
        sel  = heap_f + n_experts;
        used = heap_u;
    }

    if (cfg->mode == TUFF_ROUTER_SOFTMAX_TOPK_RENORM) {
        // renorm == 0: full softmax over all experts, then top-k without renorm.
        for (int e = 0; e < n_experts; ++e) {
            prob[e] = logits[e];
        }
        softmax_inplace(prob, n_experts);
        select_topk_minreplace(prob, n_experts, k_used, out_ids, out_weights);
        if (cfg->weight_scale != 1.0f) {
            for (int k = 0; k < k_used; ++k) {
                out_weights[k] *= cfg->weight_scale;
            }
        }
    } else if (cfg->mode == TUFF_ROUTER_SIGMOID_BIAS_TOPK) {
        for (int e = 0; e < n_experts; ++e) {
            const float p = 1.0f / (1.0f + expf(-logits[e]));
            prob[e] = p;
            sel[e]  = p + (bias ? bias[e] : 0.0f);
        }
        select_topk_ordered(sel, prob, n_experts, k_used, used, out_ids, out_weights);
        renorm_and_scale(out_weights, k_used, cfg->renorm, cfg->weight_scale);
    } else if (cfg->mode == TUFF_ROUTER_BIAS_SOFTMAX_SCALE) {
        for (int e = 0; e < n_experts; ++e) {
            prob[e] = logits[e] + (bias ? bias[e] : 0.0f);
        }
        softmax_inplace(prob, n_experts);
        select_topk_ordered(prob, prob, n_experts, k_used, used, out_ids, out_weights);
        renorm_and_scale(out_weights, k_used, cfg->renorm, cfg->weight_scale);
    }

    free(heap_f);
    free(heap_u);
}
