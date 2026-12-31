#pragma once
#include "../../core/runtime/model_spec.hpp"
#include "../../core/ops/gdn_delta.cuh"
#include "../../core/ops/attn_decode.cuh"

namespace leanlab {
namespace models {
namespace qwen4 {

// Thin Qwen4-35B-A3B descriptor. All geometry is owned by pack_format.h /
// core/runtime/model_spec.hpp; this header only aggregates the contracts
// consumed by core/ (CacheSpec, MoESpec, GDN, Split-K decode attention).
struct Config {
    static constexpr const char *name = "qwen4";

    static constexpr int n_layers = Q4_N_LAYERS;
    static constexpr int n_total_layers = Q4_TOTAL_LAYERS;
    static constexpr int mtp_layer = Q4_MTP_LAYER;
    static constexpr int n_embd = Q4_N_EMBD;
    static constexpr int n_heads = Q4_N_HEADS;
    static constexpr int n_kv_heads = Q4_N_KV_HEADS;
    static constexpr int head_dim = Q4_HEAD_DIM;
    static constexpr int kv_dim = Q4_KV_DIM;
    static constexpr int n_experts = Q4_N_EXPERTS;
    static constexpr int top_k = Q4_K_USED;
    static constexpr int inter = Q4_INTER;
    static constexpr int vocab = Q4_VOCAB;
    static constexpr int max_verify_t = Q4_MAX_VERIFY_T;
    static constexpr int pf_max_chunk = Q4_PF_MAX_CHUNK;
    static constexpr float rms_eps = Q4_RMS_EPS;
    static constexpr float rope_base = Q4_ROPE_BASE;

    using GdnDelta = ops::GdnDeltaConfig<
        Q4_SSM_NK, Q4_SSM_HD, Q4_SSM_NV, Q4_SSM_HD, Q4_SSM_CONV_K>;

    static constexpr CacheSpec cache_spec() { return qwen4_cache_spec(); }
    static constexpr MoESpec moe_spec() { return qwen4_moe_spec(); }

    static constexpr ops::AttnDecodeSpec attn_decode(
        ops::AttnKvMode kv_mode, int n_splits = 0
    ) {
        return ops::qwen4_attn_decode_spec(kv_mode, n_splits);
    }
};

using Qwen4Config = Config;
inline constexpr Config config{};

static_assert(Config::n_total_layers == Config::n_layers + 1, "Qwen4 MTP layer index");
static_assert(Config::n_heads % Config::n_kv_heads == 0, "Qwen4 GQA grouping");
static_assert(Config::GdnDelta::kConvCh == Q4_SSM_CONV_CH, "Qwen4 GDN conv layout");
static_assert(Config::GdnDelta::kValDim == Q4_SSM_Z_DIM, "Qwen4 GDN value layout");
static_assert(Config::GdnDelta::kStateElems == Q4_SSM_NV * Q4_SSM_HD * Q4_SSM_HD,
              "Qwen4 GDN state size");
static_assert(Config::cache_spec().n_total_layers == Config::n_total_layers,
              "Qwen4 CacheSpec mismatch");
static_assert(Config::moe_spec().n_experts == Config::n_experts,
              "Qwen4 MoESpec mismatch");

} // namespace qwen4
} // namespace models
} // namespace leanlab
