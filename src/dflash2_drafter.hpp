#pragma once
#include "core/runtime/graph_doorbell.cuh"
#include "kernels_sm86_dense.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace leanlab {

// DFlash-2 block drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2, DF2P v1 pack).
//   context: 5 target taps -> fc -> norm -> K/V of all layers -> ring of the last 2048 committed positions
//   block:   anchor + 7 masks through 5 layers -> target head top-16 per row -> selector walk -> 7 drafts
// The ring holds committed rows only and the block's own keys stay outside it: a rejected draft leaves nothing to undo.
struct Df2Mat; // tiled Q4_0 matrix on the device

class DFlash2Drafter {
public:
    static constexpr int kRows = 8, kDrafts = kRows - 1, kTaps = 5, kMaskToken = 248077, kWindow = 2048;
    static constexpr int kTapWidth = kTaps * Q4_N_EMBD; // int8 codes per tapped row; one float scale per 32

    // Slot of trunk layer `il` whose mixer input (after the HC mix) the pack reads, or -1. Pack taps 19,23,..,35 name the layer before.
    static constexpr int tap_index(int il) { return il >= 20 && il <= 36 && il % 4 == 0 ? (il - 20) / 4 : -1; }
    static constexpr size_t tap_bytes(int rows) { return (size_t)((rows + 7) & ~7) * (kTapWidth + kTapWidth / 32 * sizeof(float)); }

    // Tapped rows in the drafter's activation format. `base` holds tap_bytes(rows).
    struct Taps {
        int8_t *q = nullptr;
        float  *d = nullptr;
        static Taps at(void *base, int rows) {
            auto *q = static_cast<int8_t *>(base);
            return {q, reinterpret_cast<float *>(q + (size_t)((rows + 7) & ~7) * kTapWidth)};
        }
        Taps row(int r) const { return q ? Taps{q + (size_t)r * kTapWidth, d + (size_t)r * (kTapWidth / 32)} : Taps{}; }
    };

    DFlash2Drafter(); // out of line: Layer and Df2Mat are incomplete here
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter &) = delete;
    DFlash2Drafter &operator=(const DFlash2Drafter &) = delete;

    // `head`: the target's output.weight; `head_host`: the same rows in host memory (read only with `vocab_file`).
    // The draft head is the first `head_rows` rows of `head` in place, or a copy of the rows listed in `vocab_file` (int32 ids).
    // `d_logits` is scratch for kDrafts * head rows floats. Prints the reason and returns false on any mismatch.
    bool init(const char *pack, const DevTensor &head, const uint8_t *head_host, const char *vocab_file, int head_rows,
              const float *mask_emb, float *d_logits, bool use_graph, cudaStream_t s);

    void reset() { base_ = hi_ = 0; }
    // Queue one tap: quantizes d_cur [T, Q4_N_EMBD] into slot `tap` of T rows.
    static void tap(const float *d_cur, int tap, int T, Taps out, cudaStream_t s);
    // Queue n committed rows at positions pos0.. into the ring.
    void context(Taps taps, int n, int pos0, cudaStream_t s);
    // Draft after `anchor`, the token at position `pos` (rows below pos are in the ring). Waits for the result.
    bool draft(const float *anchor_emb, int32_t anchor, int pos, int32_t *tok, float *prob, cudaStream_t s);

    size_t vram_bytes() const { return vram_; }
    int head_rows() const { return head_.out_dim; }
    const float *final_rows() const { return d_fn_; } // tests: normalized block rows of the last draft [kRows][Q4_N_EMBD]

private:
    struct Layer;
    bool load_pack(const char *path);
    void record_block(cudaStream_t s);
    template <typename T> bool dev(T *&p, size_t n);

    std::vector<void *> allocs_, host_allocs_;
    std::vector<Layer> layers_;
    std::vector<Df2Mat> mats_; // fc, all layers' K/V, selector projection
    size_t vram_ = 0;
    DevTensor head_{};
    int32_t *d_vocab_ = nullptr;
    const float *d_hidden_norm_ = nullptr, *d_norm_ = nullptr;
    const uint8_t *d_pred_ = nullptr, *d_succ_ = nullptr;
    double *d_inv_ = nullptr;
    const float *const *d_knorms_ = nullptr;
    uint16_t *d_kring_ = nullptr, *d_vring_ = nullptr;
    // context scratch
    float *d_cfc_ = nullptr, *d_cxd_ = nullptr, *d_ckv_ = nullptr;
    int8_t *d_cxq_ = nullptr;
    // block scratch
    struct Meta { int32_t pos, lo, anchor, pad; };
    struct Out { int32_t tok[kDrafts]; float prob[kDrafts]; };
    Meta *h_meta_ = nullptr, *d_meta_ = nullptr;
    Out *h_out_ = nullptr, *d_out_ = nullptr;
    float *h_emb_ = nullptr, *d_mask_ = nullptr;
    float *d_h_ = nullptr, *d_xn_ = nullptr, *d_xd_ = nullptr, *d_dyn_ = nullptr, *d_qkv_ = nullptr;
    float *d_part_ = nullptr, *d_o_ = nullptr, *d_gu_ = nullptr, *d_fn_ = nullptr, *d_hsel_ = nullptr;
    int8_t *d_xq_ = nullptr;
    float *d_logits_ = nullptr, *d_cand_v_ = nullptr, *d_top_v_ = nullptr;
    int *d_cand_i_ = nullptr, *d_top_i_ = nullptr;
    DenseQ81Block *d_hq8_ = nullptr;
    runtime::GraphHandle graph_;
    bool warm_ = false, fail_ = false, use_graph_ = true;
    int base_ = 0, hi_ = 0; // the ring holds positions [max(base_, hi_ - window), hi_)
};

} // namespace leanlab
