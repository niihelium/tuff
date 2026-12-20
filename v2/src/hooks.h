#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace leanlab {

// Zero-overhead research plugin seam:
// Production path instantiates RunVerify<false>, compiling every hook away to 0 instructions.
struct RoutePolicy {
    int   r_max         = 8;     // adaptive top-k cap (lossy when < 8)
    float tail_miss_tau = 0.0f;  // drop cache-miss tail experts with weight < tau
    bool  token_alpha   = false; // Watch Your Norms per-token renormalization
};

struct LayerHooks {
    // Plato's Key / Model Hydra: hidden state intervention right after layer l
    void (*on_post_layer)(int layer, float *d_hidden, int T, cudaStream_t s, void *ctx) = nullptr;
    // Engramer / external memory injection hook
    void (*on_engram_inject)(int layer, const int32_t *toks, float *d_hc, int T, cudaStream_t s, void *ctx) = nullptr;
    RoutePolicy route{};
    void *user_ctx = nullptr;
};

} // namespace leanlab
