#pragma once
#include "pack_format.h" // QType, TensorDesc
#include <initializer_list>

namespace leanlab {

// Dory 2.0-4B geometry
constexpr int D2_VOCAB          = 131072;
constexpr int D2_HIDDEN         = 3072;
constexpr int D2_N_INPUT        = 14;
constexpr int D2_N_RECURRENT    = 24;
constexpr int D2_N_OUTPUT       = 14;
constexpr int D2_N_LAYERS       = D2_N_INPUT + D2_N_RECURRENT + D2_N_OUTPUT; // 52
constexpr int D2_MAX_LOOPS      = 4;
constexpr int D2_N_HEADS        = 24;
constexpr int D2_N_KV_HEADS     = 8;
constexpr int D2_HEAD_DIM       = 128;
constexpr int D2_INTER          = 12288;
constexpr int D2_GDP_M          = 3;
constexpr int D2_GDP_HK         = 8;
constexpr int D2_GDP_DK         = 64;
constexpr int D2_GDP_HV         = 96;
constexpr int D2_GDP_DV         = 32;
constexpr int D2_CONV_K         = 4;
// conv channel order: v[0,9216), k[9216,10752), q[10752,11264)
constexpr int D2_CONV_V         = D2_GDP_M * D2_GDP_HV * D2_GDP_DV;           // 9216
constexpr int D2_CONV_KEY       = D2_GDP_M * D2_GDP_HK * D2_GDP_DK;           // 1536
constexpr int D2_CONV_Q         = D2_GDP_HK * D2_GDP_DK;                      // 512
constexpr int D2_CONV_DIM       = D2_CONV_V + D2_CONV_KEY + D2_CONV_Q;        // 11264
constexpr int D2_NORM_GROUPS    = 8;
constexpr int D2_NORM_GROUP_DIM = D2_HIDDEN / D2_NORM_GROUPS;                 // 384
constexpr float D2_RMS_EPS      = 1e-5f;
constexpr float D2_L2_EPS       = 1e-6f;
constexpr int D2_COND_DIM       = 256;
constexpr int D2_BOS            = 1;
constexpr int D2_EOS            = 11;

// bit il set = layer il has that mixer; neither = mlp
constexpr uint64_t d2_mask(std::initializer_list<int> layers) {
    uint64_t m = 0;
    for (int il : layers) m |= 1ULL << il;
    return m;
}
constexpr uint64_t D2_ATTN_MASK   = d2_mask({5, 12, 19, 26, 33, 42});
constexpr uint64_t D2_LINEAR_MASK = d2_mask({0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28,
                                             30, 32, 35, 37, 39, 41, 44, 46, 48, 50});
constexpr bool d2_is_attn(int il)   { return (D2_ATTN_MASK >> il) & 1; }
constexpr bool d2_is_linear(int il) { return (D2_LINEAR_MASK >> il) & 1; }

// ----------------------------------------------------------------------------
// *.d2p: Dory2Header, TensorDesc[n_tensors], payload at data_offset.
// TensorDesc::offset is relative to data_offset. [data_offset, data_offset + gpu_bytes)
// is uploaded to VRAM; host-only tensors (CPU loop conditioning) follow it.
// ----------------------------------------------------------------------------
constexpr uint64_t D2P_MAGIC   = 0x50324459524F4454ULL;
constexpr uint32_t D2P_VERSION = 1;
constexpr uint64_t D2P_ALIGN   = 128;

struct Dory2Header {
    uint64_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint64_t data_offset;  // 128B aligned
    uint64_t total_bytes;  // file size
    uint64_t gpu_bytes;
    uint8_t  pad[88];
};
static_assert(sizeof(Dory2Header) == 128, "Dory2Header must be 128 bytes");
static_assert(sizeof(TensorDesc) == 104, "TensorDesc must be 104 bytes");

} // namespace leanlab
