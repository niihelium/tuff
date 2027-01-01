#pragma once
#include <cstdint>
#include <cstddef>

namespace leanlab {

// Fixed Qwen4-35B-A3B geometry (GSQ-RCO Q3_K + ngram-Q8_0)
constexpr int Q4_N_LAYERS     = 40;
constexpr int Q4_MTP_LAYER    = 40;
constexpr int Q4_TOTAL_LAYERS = 41; // 40 trunk + blk.40 Dec7 MTP
constexpr int Q4_N_EMBD       = 2048;
constexpr int Q4_HC           = 4;
constexpr int Q4_HC_DIM       = Q4_HC * Q4_N_EMBD; // 8192
constexpr int Q4_HC_LOWRANK   = 256;
constexpr int Q4_N_EXPERTS    = 256;
constexpr int Q4_K_USED       = 8;
constexpr int Q4_INTER        = 512;
constexpr int Q4_VOCAB        = 248320;
constexpr int Q4_N_HEADS      = 16;
constexpr int Q4_N_KV_HEADS   = 2;
constexpr int Q4_HEAD_DIM     = 256;
constexpr int Q4_ROPE_DIM     = 64;
constexpr int Q4_KV_DIM       = Q4_N_KV_HEADS * Q4_HEAD_DIM; // 512
constexpr int Q4_IDX_HEADS    = 4;
constexpr int Q4_IDX_DIM      = 128;
constexpr int Q4_IDX_BLOCK    = 4;
constexpr int Q4_IDX_TAIL_RING = 16; // position-keyed raw-key rows: rejected drafts must not evict the committed block tail
constexpr int Q4_IDX_TOPK     = 2048;
constexpr int Q4_SSM_NK       = 16;
constexpr int Q4_SSM_NV       = 32;
constexpr int Q4_SSM_HD       = 128;
constexpr int Q4_SSM_CONV_K   = 4;
constexpr int Q4_SSM_CONV_CH  = 2 * Q4_SSM_NK * Q4_SSM_HD + Q4_SSM_NV * Q4_SSM_HD; // 8192
constexpr int Q4_SSM_Z_DIM    = Q4_SSM_NV * Q4_SSM_HD; // 4096
constexpr int Q4_PLE_LAYER    = 1;
constexpr int Q4_PLE_N_HEADS  = 16;
constexpr int Q4_PLE_HEAD_DIM = 128;
constexpr int Q4_PLE_DIM      = Q4_PLE_N_HEADS * Q4_PLE_HEAD_DIM; // 2048
constexpr int Q4_PLE_NGRAM    = 3;
constexpr int Q4_PLE_CONV_K   = 4;
constexpr int Q4_PLE_HIST     = (Q4_PLE_CONV_K - 1) * Q4_PLE_NGRAM; // 9
constexpr int Q4_PLE_EOS      = 248044;
constexpr float Q4_RMS_EPS    = 1e-6f;
constexpr float Q4_ROPE_BASE  = 10000000.0f;
constexpr int Q4_MAX_VERIFY_T = 12; // Lookup windows up to 12 (adaptive via DraftPolicy)
constexpr int Q4_MTP_MAX_T    = 5;  // MTP window cap: pending token + up to 4 drafts (--spec 4)
constexpr int Q4_PF_MAX_CHUNK = 512; // Max chunked-prefill chunk size (C <= 512)
static_assert((Q4_IDX_TAIL_RING & (Q4_IDX_TAIL_RING - 1)) == 0 &&
              Q4_IDX_TAIL_RING >= Q4_MAX_VERIFY_T + Q4_IDX_BLOCK - 1, "indexer tail ring too small");

// Pooled indexer keys of positions [0, n_pos): one Q4_IDX_DIM row per block, shared by all Q4_IDX_HEADS query heads.
constexpr size_t q4_ix_pooled_bytes(int n_pos) {
    return ((size_t)n_pos + Q4_IDX_BLOCK - 1) / Q4_IDX_BLOCK * Q4_IDX_DIM * sizeof(float);
}
static_assert(q4_ix_pooled_bytes(32768) == (size_t)8192 * 512 && q4_ix_pooled_bytes(32769) == (size_t)8193 * 512);

static constexpr inline bool q4_is_attn(int il) {
    // Full attention + QSA on layers 3, 7, ..., 39 and MTP layer 40
    return (il == Q4_MTP_LAYER) || ((il & 3) == 3);
}

// GGML quant type codes matching GGUF v3
enum QType : uint32_t {
    QT_F32  = 0,
    QT_F16  = 1,
    QT_Q4_0 = 2,
    QT_Q8_0 = 8,
    QT_Q2_K = 10,
    QT_Q3_K = 11,
    QT_Q4_K = 12,
    QT_Q5_K = 13,
    QT_Q6_K = 14,
    QT_IQ4_NL = 20,
    QT_IQ3_S = 21,
    QT_IQ4_XS = 23,
    QT_BF16 = 30,
    QT_Q2_0 = 42,
};

// Binary magic identifiers (8 bytes each, little-endian)
constexpr uint64_t Q4P_MAGIC_DENSE = 0x503451534E444C4CULL; // "LLDNSQ4P"
constexpr uint64_t Q4P_MAGIC_EXPG  = 0x5034514750584C4CULL; // "LLXPGQ4P"
constexpr uint64_t Q4P_MAGIC_EXPC  = 0x5034514350584C4CULL; // "LLXPCQ4P"
constexpr uint32_t Q4P_VERSION     = 1;
constexpr uint64_t Q4P_ALIGN       = 128;

// ----------------------------------------------------------------------------
// dense.q4p ABI: flat 128B-aligned tensor table (trunk 0..39 + output + MTP 40)
// Keeps hc_* in native Q8_0 (NO BF16 bloat! saves 302 MiB VRAM & GDDR6/step).
// ----------------------------------------------------------------------------
struct TensorDesc {
    char     name[64];
    uint64_t offset;       // byte offset in dense.q4p payload (128B aligned)
    uint64_t size_bytes;
    uint32_t qtype;        // QType
    uint32_t ndims;
    uint32_t dims[4];      // dims[0] = in_dim (ne0), dims[1] = out_dim (ne1)
};

struct DenseHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint64_t data_offset;  // 128B aligned start of tensor bytes
    uint64_t total_bytes;
    // PLE metadata extracted from GGUF
    uint64_t ple_multipliers[8];
    uint64_t ple_head_offsets[16];
    uint64_t ple_head_vocab_sizes[16];
    // Original token_embd & per_layer_token_embd locations (read directly from GGUF, zero copy!)
    uint64_t tok_embd_gguf_off;
    uint32_t tok_embd_qtype;
    uint32_t tok_embd_reserved;
    uint64_t ple_embd_gguf_off;
    uint32_t ple_embd_qtype;
    uint32_t ple_embd_reserved;
    uint8_t  pad[64];
};

// ----------------------------------------------------------------------------
// experts_gpu.q4p ABI: per-layer planar 128B-aligned SoA blobs for sm_86.
// Each layer `il` (0..40) stores 256 experts sequentially; each expert has:
//   - Fused interleaved GU blob: size `gu_slot_bytes` (128B aligned)
//       for Q3_K (superblock = 256 elems, n_sb = in_dim / 256):
//         Stored per matrix in planar SoA (for EVERY row r=0..inter-1,
//         interleaved [gate_row_r, up_row_r] so one CTA reads gate+up sequentially):
//           qs:        [n_sb * 64] bytes (align 16)
//           hmask:     [n_sb * 32] bytes (align 16)
//           scales_i8: [n_sb * 16] int8  (align 16, pre-unpacked scale - 32!)
//           d:         [n_sb * 2]  fp16  (align 16, padded to 16B)
//         Wait — to match our Phase 0 proven 357.7 GB/s kernel (0 spills, 56 regs),
//         per-expert planar layout inside `gu_slot_bytes` (2*inter rows, 128B aligned) is:
//           uint8_t  qs    [2 * inter * n_sb_gu * 64]  (offset 0, 128B aligned)
//           uint8_t  hmask [2 * inter * n_sb_gu * 32]  (Q3_K only; align 128)
//           int8_t   sc    [2 * inter * n_sb_gu * 16]  (Q3_K/Q2_K; align 128)
//           uint16_t d     [2 * inter * n_sb_gu * (1 or 2)] (fp16 d / d+dmin; align 128)
//         With row index `2*r` = gate row r, `2*r+1` = up row r!
//         For Q2_0 (blk=64, n_blk = in_dim/64 = 32):
//           uint8_t  qs    [2 * inter * n_blk * 16]    (align 128)
//           uint16_t d     [2 * inter * n_blk]         (fp16, align 128)
//         For IQ3_S (superblock = 256 elems):
//           uint8_t  qs    [2 * inter * n_sb * 64]     (gu_qs_off)
//           uint8_t  qh    [2 * inter * n_sb * 8]      (gu_hm_off; 9th grid-index bit)
//           uint8_t  signs [2 * inter * n_sb * 32]     (no desc slot: q4_align_up(gu_hm_off + qh bytes))
//           int8_t   sc    [2 * inter * n_sb * 8]      (gu_sc_off; pre-expanded 1 + 2*nibble)
//           uint16_t d     [2 * inter * n_sb]          (gu_d_off)
//         For IQ4_XS: qs [.. * n_sb * 128], sc [.. * n_sb * 8] (ls - 32), d [.. * n_sb]; no hm.
//         For IQ4_NL (blk=32): qs [.. * n_blk * 16], d [.. * n_blk]; no hm/sc.
//         For Q4_K / Q5_K (raw aligned blocks per row, row stride padded to 128B):
//           row r_gu = 2*r (gate), 2*r+1 (up), raw GGML blocks padded to 16B.
//   - Down blob: size `dn_slot_bytes` (128B aligned), `n_embd` rows of length `inter`,
//     same exact planar SoA layout!
// ----------------------------------------------------------------------------
struct LayerExpDescGPU {
    uint32_t layer_id;
    uint32_t gate_qtype;
    uint32_t up_qtype;
    uint32_t down_qtype;
    uint64_t file_offset;       // offset of expert 0 in experts_gpu.q4p (128B aligned)
    uint64_t gu_slot_bytes;     // 128B aligned size of fused [gate, up] per expert
    uint64_t dn_slot_bytes;     // 128B aligned size of down per expert
    uint64_t slot_bytes;        // gu_slot_bytes + dn_slot_bytes (total VRAM per cached expert of this layer)
    // Offsets INSIDE gu_slot_bytes (all 128B aligned)
    uint32_t gu_qs_off;
    uint32_t gu_hm_off;         // Q3_K hmask (0 if unused)
    uint32_t gu_sc_off;         // Q3_K signed int8 scales OR Q2_K raw scales[16] (0 if unused)
    uint32_t gu_d_off;          // fp16 d (or {d, dmin} for Q2_K)
    // Offsets INSIDE dn_slot_bytes (all 128B aligned)
    uint32_t dn_qs_off;
    uint32_t dn_hm_off;
    uint32_t dn_sc_off;
    uint32_t dn_d_off;
};

struct ExpertsGPUHeader {
    uint64_t        magic;
    uint32_t        version;
    uint32_t        n_layers;   // 41 (0..39 trunk + 40 MTP)
    uint32_t        n_experts;  // 256
    uint32_t        reserved;
    LayerExpDescGPU layers[Q4_TOTAL_LAYERS];
};

// ----------------------------------------------------------------------------
// experts_cpu.q4p ABI: exact GGUF expert blocks padded to 64B per expert so
// 5900HX AVX2 pool can madvise(MADV_HUGEPAGE) and stream 1×T=4 cleanly with
// ZERO pointer chasing. Stored per layer: [expert 0..255] -> [gate | up | down].
// ----------------------------------------------------------------------------
struct LayerExpDescCPU {
    uint32_t layer_id;
    uint32_t gate_qtype;
    uint32_t up_qtype;
    uint32_t down_qtype;
    uint64_t file_offset;       // 64B aligned
    uint64_t gate_bytes;        // inter * row_bytes(gate_qtype, n_embd)
    uint64_t up_bytes;          // inter * row_bytes(up_qtype, n_embd)
    uint64_t down_bytes;        // n_embd * row_bytes(down_qtype, inter)
    uint64_t expert_stride;     // align64(gate_bytes + up_bytes + down_bytes)
};

struct ExpertsCPUHeader {
    uint64_t        magic;
    uint32_t        version;
    uint32_t        n_layers;   // 41
    uint32_t        n_experts;  // 256
    uint32_t        reserved;
    LayerExpDescCPU layers[Q4_TOTAL_LAYERS];
};

// Helper: exact byte size of one GGML row for our fixed quant types
static constexpr inline size_t q4_ggml_row_bytes(uint32_t qt, int n) {
    switch (qt) {
        case QT_F32:  return (size_t)n * 4;
        case QT_F16:
        case QT_BF16: return (size_t)n * 2;
        case QT_Q4_0: return (size_t)(n / 32) * 18;
        case QT_Q8_0: return (size_t)(n / 32) * 34;
        case QT_Q2_0: return (size_t)(n / 64) * 18;
        case QT_Q2_K: return (size_t)(n / 256) * 84;
        case QT_Q3_K: return (size_t)(n / 256) * 110;
        case QT_Q4_K: return (size_t)(n / 256) * 144;
        case QT_Q5_K: return (size_t)(n / 256) * 176;
        case QT_Q6_K: return (size_t)(n / 256) * 210;
        case QT_IQ4_NL: return (size_t)(n / 32) * 18;
        case QT_IQ3_S:  return (size_t)(n / 256) * 110;
        case QT_IQ4_XS: return (size_t)(n / 256) * 136;
        default:      return 0;
    }
}

static constexpr inline uint64_t q4_align_up(uint64_t x, uint64_t a = Q4P_ALIGN) {
    return (x + (a - 1)) & ~(a - 1);
}

} // namespace leanlab
