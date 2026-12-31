// Compile-time sanity check that every model descriptor header stays
// self-contained and agrees with the shared core/ contracts.
#include "models/qwen4/config.hpp"
#include "models/dory2/config.hpp"
#include "models/lfm3/config.hpp"

namespace leanlab {
namespace {

using Qwen4Cfg = models::qwen4::Config;
using Dory2Cfg = models::dory2::Config;
using Lfm3Cfg = models::lfm3::Config;

static_assert(Qwen4Cfg::n_layers == Q4_N_LAYERS);
static_assert(Qwen4Cfg::n_experts == Q4_N_EXPERTS);
static_assert(Qwen4Cfg::GdnDelta::kConvCh == Q4_SSM_CONV_CH);
static_assert(Qwen4Cfg::attn_decode(ops::AttnKvMode::KV_K8V4).n_kv_heads ==
              Q4_N_KV_HEADS);

static_assert(Dory2Cfg::n_layers == D2_N_LAYERS);
static_assert(Dory2Cfg::GdnDelta::kValDim == D2_CONV_V / D2_GDP_M);
static_assert(Dory2Cfg::attn_decode(ops::AttnKvMode::KV_INT8).head_dim ==
              D2_HEAD_DIM);

static_assert(Lfm3Cfg::n_blocks == 24);
static_assert(Lfm3Cfg::n_shortconv_layers == 12);
static_assert(Lfm3Cfg::n_attention_layers == 12);
static_assert(Lfm3Cfg::shortconv_l_cache == 7);
static_assert(Lfm3Cfg::n_heads == 16);
static_assert(Lfm3Cfg::n_kv_heads == 4);
static_assert(Lfm3Cfg::head_dim == 128);
static_assert(Lfm3Cfg::swa_window == 256);
static_assert(Lfm3Cfg::rope_base_local != Lfm3Cfg::rope_base_global);
static_assert(models::lfm3::is_shortconv_layer(0));
static_assert(models::lfm3::is_attention_layer(1));
static_assert(models::lfm3::is_swa_layer(3));

} // namespace
} // namespace leanlab
