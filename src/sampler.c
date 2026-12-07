// Engine-facing sampler API. The sampling itself is the single llama.cpp-chain implementation in
// src/qwen35/q35_sample.c (shared with tuff-server); this file only adapts sampler_params_t and keeps
// the recent-token ring that the penalties read.
#include "sampler.h"
#include "q35_sample.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

sampler_params_t sampler_params_default(void) {
    sampler_params_t p;
    p.temp = 0.0f;           // Greedy by default
    p.top_p = 1.0f;          // Disabled
    p.top_k = 0;             // Disabled
    p.min_p = 0.0f;          // Disabled
    p.repeat_penalty = 1.0f; // Disabled
    p.repeat_last_n = 64;
    p.seed = 0;              // Auto
    return p;
}

static void init_rng(sampler_t *s, uint64_t seed) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    s->rng_state = q35_rng_seed(seed, 0, (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec);
}

void sampler_init(sampler_t *s, const sampler_params_t *params, int32_t vocab_size) {
    memset(s, 0, sizeof(*s));
    s->params = params ? *params : sampler_params_default();
    s->vocab_size = vocab_size;
    s->recent_cap = (s->params.repeat_last_n > 0) ? s->params.repeat_last_n : 64;
    if (s->recent_cap < 16) s->recent_cap = 16;
    s->recent_tokens = (int32_t*)calloc((size_t)s->recent_cap, sizeof(int32_t));
    s->work = (float*)malloc((size_t)vocab_size * sizeof(float));
    init_rng(s, s->params.seed);
}

void sampler_free(sampler_t *s) {
    free(s->recent_tokens);
    free(s->work);
    s->recent_tokens = NULL;
    s->work = NULL;
}

void sampler_reset(sampler_t *s) {
    s->recent_head = 0;
    s->recent_count = 0;
    if (s->recent_tokens) memset(s->recent_tokens, 0, (size_t)s->recent_cap * sizeof(int32_t));
    init_rng(s, s->params.seed);
}

void sampler_accept_token(sampler_t *s, int32_t token_id) {
    if (!s->recent_tokens || s->recent_cap <= 0) return;
    s->recent_tokens[s->recent_head] = token_id;
    s->recent_head = (s->recent_head + 1) % s->recent_cap;
    if (s->recent_count < s->recent_cap) s->recent_count++;
}

int32_t sampler_sample(sampler_t *s, const float *logits, int32_t vocab_size) {
    if (!logits || vocab_size <= 0) return 0;
    int32_t best = 0;
    if (s->params.temp <= 0.0f) {
        for (int32_t i = 1; i < vocab_size; ++i) if (logits[i] > logits[best]) best = i;
        sampler_accept_token(s, best);
        return best;
    }
    q35_sampling p;
    q35_sampling_defaults(&p);
    p.temp = s->params.temp;
    p.top_k = s->params.top_k > 0 ? s->params.top_k : 0;
    p.top_p = (s->params.top_p > 0.0f && s->params.top_p < 1.0f) ? s->params.top_p : 1.0f;
    p.min_p = s->params.min_p > 0.0f ? s->params.min_p : 0.0f;
    p.repeat_penalty = s->params.repeat_penalty;
    p.penalty_last_n = s->params.repeat_last_n > 0 ? s->params.repeat_last_n : 0;

    // oldest-first window for the penalties (the ring's oldest slot is head once it has wrapped)
    int32_t hist[4096];
    int n = s->recent_count < (int32_t)(sizeof(hist) / sizeof(hist[0])) ? s->recent_count : (int32_t)(sizeof(hist) / sizeof(hist[0]));
    for (int i = 0; i < n; ++i)
        hist[i] = s->recent_tokens[(s->recent_head - n + i + 2 * s->recent_cap) % s->recent_cap];

    memcpy(s->work, logits, (size_t)vocab_size * sizeof(float));
    best = q35_sampling_sample(s->work, vocab_size, &p, hist, n, &s->rng_state);
    sampler_accept_token(s, best);
    return best;
}
