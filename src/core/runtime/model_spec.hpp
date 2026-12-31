#pragma once
#include "../../pack_format.h"
#include <cstdint>

namespace leanlab {

// Minimal POD runtime descriptors shared by model-agnostic core components.
// Callers that target Qwen4 use the default factories below; other models supply
// their own values without touching core runtime code.
struct CacheSpec {
    int n_total_layers;  // trunk + MTP/extra layers (all layer indices in the pack)
    int n_moe_layers;    // trunk layers allocated from the elastic cache
    int n_experts;       // experts per MoE layer
    int mtp_layer_idx;   // layer pinned as MTP (when pin_mtp_layer is requested)
    int align;           // byte alignment for cache slot strides
    int reserve_mib;     // minimum VRAM floor kept for KV/runtime (MiB)
};

struct MoESpec {
    int n_embd;          // model hidden size
    int inter;           // MoE expert intermediate size
    int n_experts;       // experts per layer
    int top_k;           // routed experts per token
    int max_verify_t;    // max speculative verify window
    int max_pf_chunk;    // max chunked-prefill chunk size
};

inline constexpr CacheSpec qwen4_cache_spec() {
    return CacheSpec{
        Q4_TOTAL_LAYERS,
        Q4_N_LAYERS,
        Q4_N_EXPERTS,
        Q4_MTP_LAYER,
        static_cast<int>(Q4P_ALIGN),
        256,
    };
}

inline constexpr MoESpec qwen4_moe_spec() {
    return MoESpec{
        Q4_N_EMBD,
        Q4_INTER,
        Q4_N_EXPERTS,
        Q4_K_USED,
        Q4_MAX_VERIFY_T,
        Q4_PF_MAX_CHUNK,
    };
}

} // namespace leanlab
