#pragma once
#include "../../core/runtime/model_spec.hpp"
#include "../../core/ops/gdn_delta.cuh"
#include "../../core/ops/attn_decode.cuh"
#include "../../dory2_format.h"

namespace leanlab {
namespace models {
namespace dory2 {

// Thin Dory 2.0-4B descriptor. Geometry stays in dory2_format.h; this header
// exposes the shared core/ contracts (CacheSpec, GDP GdnDeltaConfig,
// AttnDecodeSpec) for model-agnostic runtime/ops code.
struct Config {
    static constexpr const char *name = "dory2";

    static constexpr int n_layers = D2_N_LAYERS;
    static constexpr int n_input_layers = D2_N_INPUT;
    static constexpr int n_recurrent_layers = D2_N_RECURRENT;
    static constexpr int n_output_layers = D2_N_OUTPUT;
    static constexpr int n_embd = D2_HIDDEN;
    static constexpr int inter = D2_INTER;
    static constexpr int vocab = D2_VOCAB;
    static constexpr int n_heads = D2_N_HEADS;
    static constexpr int n_kv_heads = D2_N_KV_HEADS;
    static constexpr int head_dim = D2_HEAD_DIM;
    static constexpr int kv_dim = D2_N_KV_HEADS * D2_HEAD_DIM;
    static constexpr int max_loops = D2_MAX_LOOPS;
    static constexpr int gdp_m = D2_GDP_M;
    static constexpr int norm_groups = D2_NORM_GROUPS;
    static constexpr int cond_dim = D2_COND_DIM;
    static constexpr float rms_eps = D2_RMS_EPS;
    static constexpr float l2_eps = D2_L2_EPS;

    using GdnDelta = ops::GdnDeltaConfig<
        D2_GDP_HK, D2_GDP_DK, D2_GDP_HV, D2_GDP_DV, D2_CONV_K>;

    static constexpr CacheSpec cache_spec() {
        return CacheSpec{
            D2_N_LAYERS, 0, 0, -1, static_cast<int>(D2P_ALIGN), 256,
        };
    }

    static constexpr ops::AttnDecodeSpec attn_decode(
        ops::AttnKvMode kv_mode, int n_splits = 0
    ) {
        return ops::AttnDecodeSpec{
            D2_HEAD_DIM, D2_N_HEADS, D2_N_KV_HEADS, n_splits, kv_mode,
        };
    }

    static constexpr bool is_attention_layer(int il) { return d2_is_attn(il); }
    static constexpr bool is_linear_layer(int il) { return d2_is_linear(il); }
};

using Dory2Config = Config;
inline constexpr Config config{};

static_assert(Config::n_layers ==
              Config::n_input_layers + Config::n_recurrent_layers +
              Config::n_output_layers,
              "Dory2 layer partition");
static_assert(Config::n_heads % Config::n_kv_heads == 0, "Dory2 GQA grouping");
static_assert(Config::GdnDelta::kKeyDim == D2_CONV_KEY / D2_GDP_M, "Dory2 GDP key dim");
static_assert(Config::GdnDelta::kKeyDim == D2_CONV_Q, "Dory2 GDP query dim");
static_assert(Config::GdnDelta::kValDim == D2_CONV_V / D2_GDP_M, "Dory2 GDP value dim");
static_assert(Config::GdnDelta::kStateElems ==
              D2_GDP_HV * D2_GDP_DK * D2_GDP_DV, "Dory2 GDP state size");
static_assert(Config::cache_spec().n_total_layers == Config::n_layers,
              "Dory2 CacheSpec mismatch");

} // namespace dory2
} // namespace models
} // namespace leanlab
