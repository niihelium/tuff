#include "tuff_vtable.h"
#include "model.h"
#include "gpu.h"
#include "engine.h"
#include "lfm25.h"
#include "qwen35.h"
#include "qwen4.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

extern const engine_vtable_t inkling2_engine_vtable;

// -----------------------------------------------------------------------------
// Qwen3.5 dense (qwen35) VTable Adapters
// -----------------------------------------------------------------------------
// main.c owns the logit-capture sink and is not linked into tuff-server, so resolve it
// weakly: the qwen35 engine works in both binaries, and --dump-logits only in tuff.
extern int  tuff_logit_capture_is_enabled(void) __attribute__((weak));
extern void tuff_logit_capture(const float *logits, uint32_t n) __attribute__((weak));

static void* q35_vt_load(const char *path) { return q35_model_load(path); }
static void q35_vt_free(void *m) { q35_model_free((q35_model*)m); }
static void q35_vt_inspect(const void *m) {
    fprintf(stderr, "[qwen35] dense hybrid DeltaNet + gated attention: vocab=%d\n",
            q35_model_vocab((const q35_model*)m));
}
static gguf_context_t* q35_vt_gguf(void *m) { return q35_model_gguf((q35_model*)m); }
static int32_t q35_vt_bos(void *m) { (void)m; return -1; }
static int32_t q35_vt_eos(void *m) { return q35_model_eos((const q35_model*)m); }
static uint32_t q35_vt_vocab(void *m) { return (uint32_t)q35_model_vocab((const q35_model*)m); }
static int q35_vt_prepare(void *m, int *ctx, int fill_ram) { (void)fill_ram; return q35_prepare((q35_model*)m, ctx); }
static void q35_vt_shutdown(void *m) { (void)m; }
static void* q35_vt_engine_init(void *m, int ctx) { return q35_engine_init((q35_model*)m, ctx, 1); }
static void q35_vt_engine_free(void *e) { q35_engine_free((q35_engine*)e); }
static void q35_vt_set_sampler(void *e, const sampler_params_t *p) { (void)e; (void)p; }
static void q35_vt_reset(void *e) { q35_engine_reset((q35_engine*)e, 0); }
static int32_t q35_vt_forward(void *e, int32_t token, int pos) {
    static float *logits = NULL;
    int32_t am = -1;
    if (tuff_logit_capture_is_enabled && tuff_logit_capture_is_enabled()) {
        if (!logits) logits = (float*)malloc(sizeof(float) * Q35_VOCAB);
        if (q35_engine_step((q35_engine*)e, 0, token, pos, &am, logits) != 0) return -1;
        if (tuff_logit_capture) tuff_logit_capture(logits, Q35_VOCAB);
    } else if (q35_engine_step((q35_engine*)e, 0, token, pos, &am, NULL) != 0) {
        return -1;
    }
    return am;
}
static int q35_vt_forward_batch(void *e, const int32_t *tokens, int n, int pos0,
                                int32_t *argmax_out, float *logits_out) {
    return q35_engine_steps((q35_engine*)e, 0, tokens, n, pos0, argmax_out, logits_out);
}

static const engine_vtable_t q35_engine_vtable = {
    .arch                   = TUFF_ARCH_QWEN35,
    .name                   = "qwen35",
    .model_load             = q35_vt_load,
    .model_free             = q35_vt_free,
    .model_print_inspection = q35_vt_inspect,
    .model_get_gguf         = q35_vt_gguf,
    .model_get_bos          = q35_vt_bos,
    .model_get_eos          = q35_vt_eos,
    .model_get_vocab_size   = q35_vt_vocab,
    .gpu_prepare            = q35_vt_prepare,
    .gpu_shutdown           = q35_vt_shutdown,
    .engine_init            = q35_vt_engine_init,
    .engine_free            = q35_vt_engine_free,
    .engine_set_sampler     = q35_vt_set_sampler,
    .engine_reset           = q35_vt_reset,
    .engine_forward_token   = q35_vt_forward,
    .engine_forward_batch   = q35_vt_forward_batch,
    .engine_rollback        = NULL,
    .engine_prefill         = NULL,
};

// -----------------------------------------------------------------------------
// Qwen3.6 / Qwen3.5 VTable Adapters
// -----------------------------------------------------------------------------

static void* vtable_qwen_model_load(const char *path) {
    return model_load(path);
}

static void vtable_qwen_model_free(void *model) {
    model_free((model_t*)model);
}

static void vtable_qwen_model_print_inspection(const void *model) {
    model_print_inspection((const model_t*)model);
}

static gguf_context_t* vtable_qwen_model_get_gguf(void *model) {
    return ((model_t*)model)->gguf;
}

// Qwen-family BOS/EOS are read from the GGUF tokenizer metadata when present, with the
// classic Qwen constants (151644 / 151645) as fallback for files that omit them.
static int32_t vtable_qwen_model_get_bos(void *model) {
    model_t *m = (model_t*)model;
    if (m && m->gguf) {
        const gguf_kv_t *kv = tuff_gguf_get_kv(m->gguf, "tokenizer.ggml.bos_token_id");
        if (kv) {
            if (kv->type == GGUF_TYPE_UINT32) return (int32_t)kv->val.u32;
            if (kv->type == GGUF_TYPE_INT32)  return kv->val.i32;
            if (kv->type == GGUF_TYPE_UINT64) return (int32_t)kv->val.u64;
            if (kv->type == GGUF_TYPE_INT64)  return (int32_t)kv->val.i64;
        }
    }
    return 151644; // Qwen <|im_start|>
}

static int32_t vtable_qwen_model_get_eos(void *model) {
    model_t *m = (model_t*)model;
    if (m && m->gguf) {
        const gguf_kv_t *kv = tuff_gguf_get_kv(m->gguf, "tokenizer.ggml.eos_token_id");
        if (kv) {
            if (kv->type == GGUF_TYPE_UINT32) return (int32_t)kv->val.u32;
            if (kv->type == GGUF_TYPE_INT32)  return kv->val.i32;
            if (kv->type == GGUF_TYPE_UINT64) return (int32_t)kv->val.u64;
            if (kv->type == GGUF_TYPE_INT64)  return (int32_t)kv->val.i64;
        }
    }
    return 151645; // Qwen <|im_end|>
}

static uint32_t vtable_qwen_model_get_vocab_size(void *model) {
    return ((model_t*)model)->vocab_size;
}

static int vtable_qwen_gpu_prepare(void *model, int *max_context_len, int fill_ram) {
    gpu_prepare_ex((model_t*)model, max_context_len, fill_ram);
    return 0;
}

static void vtable_qwen_gpu_shutdown(void *model) {
    gpu_shutdown((model_t*)model);
}

static void* vtable_qwen_engine_init(void *model, int max_context_len) {
    return engine_init((model_t*)model, max_context_len);
}

static void vtable_qwen_engine_free(void *engine) {
    engine_free((engine_t*)engine);
}

static void vtable_qwen_engine_set_sampler(void *engine, const sampler_params_t *params) {
    engine_set_sampler((engine_t*)engine, params);
}

static void vtable_qwen_engine_reset(void *engine) {
    engine_reset_context((engine_t*)engine);
}

static int32_t vtable_qwen_engine_forward_token(void *engine, int32_t token, int pos) {
    return engine_forward_token((engine_t*)engine, token, pos);
}

static int vtable_qwen_engine_forward_batch(void *engine, const int32_t *tokens, int n, int pos0,
                                            int32_t *argmax_out, float *logits_out) {
    return engine_forward_batch((engine_t*)engine, tokens, n, pos0, argmax_out, logits_out);
}

static int vtable_qwen_engine_rollback(void *engine, int n_keep) {
    return engine_rollback((engine_t*)engine, n_keep);
}

static int32_t vtable_qwen_engine_prefill(void *engine, const int32_t *tokens, int n, int pos0) {
    return engine_prefill((engine_t*)engine, tokens, n, pos0);
}

static const engine_vtable_t qwen_engine_vtable = {
    .arch                   = TUFF_ARCH_QWEN35MOE,
    .name                   = "qwen35moe",
    .model_load             = vtable_qwen_model_load,
    .model_free             = vtable_qwen_model_free,
    .model_print_inspection = vtable_qwen_model_print_inspection,
    .model_get_gguf         = vtable_qwen_model_get_gguf,
    .model_get_bos          = vtable_qwen_model_get_bos,
    .model_get_eos          = vtable_qwen_model_get_eos,
    .model_get_vocab_size   = vtable_qwen_model_get_vocab_size,
    .gpu_prepare            = vtable_qwen_gpu_prepare,
    .gpu_shutdown           = vtable_qwen_gpu_shutdown,
    .engine_init            = vtable_qwen_engine_init,
    .engine_free            = vtable_qwen_engine_free,
    .engine_set_sampler     = vtable_qwen_engine_set_sampler,
    .engine_reset           = vtable_qwen_engine_reset,
    .engine_forward_token   = vtable_qwen_engine_forward_token,
    .engine_forward_batch   = vtable_qwen_engine_forward_batch,
    .engine_rollback        = vtable_qwen_engine_rollback,
    .engine_prefill         = vtable_qwen_engine_prefill,
};

// -----------------------------------------------------------------------------
// Qwen4 / Qwen4-Exp VTable Adapters
// -----------------------------------------------------------------------------

static void* qwen4_vt_load(const char *path) { return qwen4_model_load(path); }
static void qwen4_vt_free(void *m) { qwen4_model_free((qwen4_model_t*)m); }
static void qwen4_vt_inspect(const void *m) { qwen4_model_print_inspection((const qwen4_model_t*)m); }
static gguf_context_t* qwen4_vt_gguf(void *m) { return ((qwen4_model_t*)m)->gguf; }

static int32_t qwen4_vt_bos(void *m) {
    qwen4_model_t *qm = (qwen4_model_t*)m;
    if (qm && qm->gguf) {
        const gguf_kv_t *kv = tuff_gguf_get_kv(qm->gguf, "tokenizer.ggml.bos_token_id");
        if (kv) {
            if (kv->type == GGUF_TYPE_UINT32) return (int32_t)kv->val.u32;
            if (kv->type == GGUF_TYPE_INT32)  return kv->val.i32;
            if (kv->type == GGUF_TYPE_UINT64) return (int32_t)kv->val.u64;
            if (kv->type == GGUF_TYPE_INT64)  return (int32_t)kv->val.i64;
        }
    }
    return 151644;
}

static int32_t qwen4_vt_eos(void *m) {
    qwen4_model_t *qm = (qwen4_model_t*)m;
    if (qm && qm->gguf) {
        const gguf_kv_t *kv = tuff_gguf_get_kv(qm->gguf, "tokenizer.ggml.eos_token_id");
        if (kv) {
            if (kv->type == GGUF_TYPE_UINT32) return (int32_t)kv->val.u32;
            if (kv->type == GGUF_TYPE_INT32)  return kv->val.i32;
            if (kv->type == GGUF_TYPE_UINT64) return (int32_t)kv->val.u64;
            if (kv->type == GGUF_TYPE_INT64)  return (int32_t)kv->val.i64;
        }
    }
    return 151645;
}

static uint32_t qwen4_vt_vocab(void *m) { return ((qwen4_model_t*)m)->vocab_size; }
static int qwen4_vt_prepare(void *m, int *ctx, int fill_ram) { (void)m; (void)ctx; (void)fill_ram; return 0; }
static void qwen4_vt_shutdown(void *m) { (void)m; }
static void* qwen4_vt_engine_init(void *m, int ctx) { return qwen4_engine_init((const qwen4_model_t*)m, ctx); }
static void qwen4_vt_engine_free(void *e) { qwen4_engine_free((qwen4_engine_t*)e); }
static void qwen4_vt_set_sampler(void *e, const sampler_params_t *p) { (void)e; (void)p; }
static void qwen4_vt_reset(void *e) { qwen4_engine_reset((qwen4_engine_t*)e); }

typedef struct {
    qwen4_engine_t *eng; // unused, we just use static logits buffer sized to max vocab
} qwen4_vt_unused_t;

static int32_t qwen4_vt_forward(void *e, int32_t token, int pos) {
    static float *logits = NULL;
    static uint32_t logits_cap = 0;
    if (tuff_logit_capture_is_enabled && tuff_logit_capture_is_enabled()) {
        uint32_t vs = 262144;
        if (!logits || logits_cap < vs) {
            free(logits);
            logits = (float*)malloc(sizeof(float) * vs);
            logits_cap = vs;
        }
        int32_t tok = qwen4_engine_forward_token((qwen4_engine_t*)e, token, pos, logits);
        if (tok >= 0 && tuff_logit_capture) tuff_logit_capture(logits, vs);
        return tok;
    }
    return qwen4_engine_forward_token((qwen4_engine_t*)e, token, pos, NULL);
}

static int qwen4_vt_forward_batch(void *e, const int32_t *tokens, int n, int pos0,
                                  int32_t *argmax_out, float *logits_out) {
    return qwen4_engine_forward_batch((qwen4_engine_t*)e, tokens, n, pos0, argmax_out, logits_out);
}

static int32_t qwen4_vt_prefill(void *e, const int32_t *tokens, int n, int pos0) {
    return qwen4_engine_prefill((qwen4_engine_t*)e, tokens, n, pos0);
}

static int qwen4_vt_rollback(void *e, int n_keep) {
    return qwen4_engine_rollback((qwen4_engine_t*)e, n_keep);
}

static const engine_vtable_t qwen4_engine_vtable = {
    .arch                   = TUFF_ARCH_QWEN4EXP_MOE,
    .name                   = "qwen4exp",
    .model_load             = qwen4_vt_load,
    .model_free             = qwen4_vt_free,
    .model_print_inspection = qwen4_vt_inspect,
    .model_get_gguf         = qwen4_vt_gguf,
    .model_get_bos          = qwen4_vt_bos,
    .model_get_eos          = qwen4_vt_eos,
    .model_get_vocab_size   = qwen4_vt_vocab,
    .gpu_prepare            = qwen4_vt_prepare,
    .gpu_shutdown           = qwen4_vt_shutdown,
    .engine_init            = qwen4_vt_engine_init,
    .engine_free            = qwen4_vt_engine_free,
    .engine_set_sampler     = qwen4_vt_set_sampler,
    .engine_reset           = qwen4_vt_reset,
    .engine_forward_token   = qwen4_vt_forward,
    .engine_forward_batch   = qwen4_vt_forward_batch,
    .engine_rollback        = qwen4_vt_rollback,
    .engine_prefill         = qwen4_vt_prefill,
};

const engine_vtable_t* tuff_get_vtable(tuff_arch_t arch) {
    switch (arch) {
        case TUFF_ARCH_QWEN35:
            return &q35_engine_vtable;
        case TUFF_ARCH_QWEN35MOE:
            return &qwen_engine_vtable;
        case TUFF_ARCH_QWEN4_MOE:
        case TUFF_ARCH_QWEN4EXP_MOE:
            return &qwen4_engine_vtable;
        case TUFF_ARCH_LFM2:
        case TUFF_ARCH_LFM2MOE:
            return &lfm25_engine_vtable;
        case TUFF_ARCH_INKLING2_LOOP:
            return &inkling2_engine_vtable;
        default:
            return NULL;
    }
}
