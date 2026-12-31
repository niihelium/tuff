#pragma once
#include "../../core/runtime/model_spec.hpp"
#include "../../core/ops/attn_decode.cuh"

namespace leanlab {
namespace models {
namespace lfm3 {

// Planned LFM3 dense 1.7B architecture (docs/roadmap.md#planned-models):
// 24 blocks alternating ShortConv (l_cache=7) and gated GQA attention
// (16 Q / 4 KV heads, head_dim=128); some attention layers use sliding-window
// attention (window 256); post-attention and post-FFN norms; dual RoPE bases.
// This is a geometry-only descriptor: kernels come from core/ (dense_gemv,
// attn_decode, elementwise), never from model-local copies.
inline constexpr int kNBlocks = 24;
inline constexpr int kNShortConv = kNBlocks / 2;
inline constexpr int kNAttn = kNBlocks / 2;
inline constexpr int kShortConvLCache = 7;
inline constexpr int kShortConvHist = kShortConvLCache - 1;
inline constexpr int kQHeads = 16;
inline constexpr int kKvHeads = 4;
inline constexpr int kHeadDim = 128;
inline constexpr int kGqaGroup = kQHeads / kKvHeads;
inline constexpr int kQDim = kQHeads * kHeadDim;
inline constexpr int kKvDim = kKvHeads * kHeadDim;
inline constexpr int kSwaWindow = 256;
inline constexpr float kRopeBaseLocal = 10000.0f;
inline constexpr float kRopeBaseGlobal = 1000000.0f;
inline constexpr float kRopeBases[2] = {kRopeBaseLocal, kRopeBaseGlobal};

enum class LayerKind : int { ShortConv = 0, GatedGqa = 1 };

// Block 0 ShortConv, block 1 gated GQA, alternating through block 23.
inline constexpr bool is_attention_layer(int il) {
    return il >= 0 && il < kNBlocks && ((il & 1) == 1);
}
inline constexpr bool is_shortconv_layer(int il) {
    return il >= 0 && il < kNBlocks && ((il & 1) == 0);
}
inline constexpr LayerKind layer_kind(int il) {
    return is_attention_layer(il) ? LayerKind::GatedGqa : LayerKind::ShortConv;
}

// "Some attention layers sliding-window (256)": every other attention block
// (blocks 3, 7, 11, 15, 19, 23) is SWA, the rest are global.
inline constexpr bool is_swa_layer(int il) {
    return is_attention_layer(il) && ((il & 3) == 3);
}
inline constexpr int count_swa_layers() {
    int n = 0;
    for (int i = 0; i < kNBlocks; ++i) n += is_swa_layer(i) ? 1 : 0;
    return n;
}
inline constexpr int kNSwaLayers = count_swa_layers();

struct Config {
    static constexpr const char *name = "lfm3";
    static constexpr bool dense = true;
    static constexpr int n_blocks = kNBlocks;
    static constexpr int n_layers = kNBlocks;
    static constexpr int n_shortconv_layers = kNShortConv;
    static constexpr int n_attention_layers = kNAttn;
    static constexpr int n_swa_layers = kNSwaLayers;
    static constexpr int n_embd = 2048;
    static constexpr int inter = 8192;
    static constexpr int vocab = 128000;
    static constexpr int n_heads = kQHeads;
    static constexpr int n_kv_heads = kKvHeads;
    static constexpr int head_dim = kHeadDim;
    static constexpr int q_dim = kQDim;
    static constexpr int kv_dim = kKvDim;
    static constexpr int shortconv_l_cache = kShortConvLCache;
    static constexpr int shortconv_hist = kShortConvHist;
    static constexpr int swa_window = kSwaWindow;
    static constexpr bool post_attn_norm = true;
    static constexpr bool post_ffn_norm = true;
    static constexpr bool gated_gqa = true;
    static constexpr float rope_base_local = kRopeBaseLocal;
    static constexpr float rope_base_global = kRopeBaseGlobal;

    static constexpr CacheSpec cache_spec() {
        return CacheSpec{kNBlocks, 0, 0, -1, 128, 256};
    }
    static constexpr ops::AttnDecodeSpec attn_decode(
        ops::AttnKvMode kv_mode, int n_splits = 0
    ) {
        return ops::AttnDecodeSpec{
            kHeadDim, kQHeads, kKvHeads, n_splits, kv_mode,
        };
    }
    static constexpr LayerKind layer_kind(int il) { return lfm3::layer_kind(il); }
    static constexpr bool is_attention_layer(int il) {
        return lfm3::is_attention_layer(il);
    }
    static constexpr bool is_shortconv_layer(int il) {
        return lfm3::is_shortconv_layer(il);
    }
    static constexpr bool is_swa_layer(int il) { return lfm3::is_swa_layer(il); }
};

using Lfm3Config = Config;
inline constexpr Config config{};

static_assert(Config::n_blocks == 24 && Config::n_blocks % 2 == 0,
              "LFM3 must have 24 alternating blocks");
static_assert(Config::n_shortconv_layers == 12 && Config::n_attention_layers == 12,
              "LFM3 alternates 12 ShortConv and 12 gated GQA blocks");
static_assert(Config::shortconv_l_cache == 7 && Config::shortconv_hist == 6,
              "LFM3 ShortConv l_cache=7");
static_assert(Config::n_heads == 16 && Config::n_kv_heads == 4 &&
              Config::head_dim == 128, "LFM3 gated GQA 16/4 x 128");
static_assert(Config::n_heads % Config::n_kv_heads == 0, "LFM3 GQA grouping");
static_assert(Config::swa_window == 256, "LFM3 SWA window=256");
static_assert(Config::n_swa_layers > 0 &&
              Config::n_swa_layers < Config::n_attention_layers,
              "LFM3 has some SWA attention layers");
static_assert(Config::post_attn_norm && Config::post_ffn_norm,
              "LFM3 post-attention and post-FFN norms");
static_assert(Config::rope_base_local != Config::rope_base_global,
              "LFM3 dual RoPE bases");
static_assert(Config::cache_spec().n_total_layers == Config::n_blocks,
              "LFM3 CacheSpec mismatch");
static_assert(Config::attn_decode(ops::AttnKvMode::KV_INT8).head_dim == 128,
              "LFM3 AttnDecodeSpec mismatch");

} // namespace lfm3
} // namespace models
} // namespace leanlab
