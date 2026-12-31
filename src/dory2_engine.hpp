#pragma once
#include "dory2_kernels.cuh"
#include <memory>
#include <string>
#include <vector>

namespace leanlab {

// tag: "in_{i}", "h_in", "l{loop}_{i}", "s{loop}", "out_{i}"; loop/layer are -1 where the tag has none.
// d_h is the live [T, D2_HIDDEN] FP32 activation on `stream`; the callback may read or modify it in place.
using Dory2TagFn = void (*)(const char *tag, int loop, int layer, float *d_h, int T, cudaStream_t stream, void *ctx);

// per_loop: one cache per recurrent attention layer and loop. last_loop: one cache per layer that every loop
// overwrites before attending (vLLM's Dory2 semantics), so earlier forwards are seen through their last loop's K/V
// while the current chunk is seen through the running loop's: with K > 1 the result depends on the chunking.
enum class KvMode { PerLoop, LastLoop };

struct Dory2Hooks {
    Dory2TagFn on_virtual_tag = nullptr;
    void *ctx = nullptr;
};

class Dory2Engine {
public:
    static constexpr int kMaxChunk = 512;
    static constexpr int kMaxLogitRows = 32;
    static constexpr int kMaxContext = 262144;

    Dory2Engine();
    ~Dory2Engine();

    bool load(const std::string &path, int num_loops, KvQuant kvq = KvQuant::F16, KvMode mode = KvMode::PerLoop,
              int max_ctx = kMaxContext);
    void reset();   // forget all sequence state
    int past() const;
    // Remember the sequence state / return to it (one slot). Only forwards after save() may lie in between.
    bool save();
    bool rewind();
    size_t kv_bytes() const; // committed KV memory
    // Raw cache rows [0, past) of KV cache `slot` to host; false if slot is out of range.
    bool kv_read(int slot, std::vector<uint8_t> &k, std::vector<uint8_t> &v) const;

    // Append T in [1, kMaxChunk] tokens to the sequence.
    bool forward(const int32_t *tokens, int T);
    bool forward_hooked(const int32_t *tokens, int T, const Dory2Hooks &hooks);

    const float *hidden() const; // device [T, D2_HIDDEN] after norm_f, rows of the last forward
    // Device [n, D2_VOCAB] logits of rows [first, first + n) of the last forward, n <= kMaxLogitRows.
    const float *logits(int first, int n);
    int argmax_last();           // greedy token after the last forwarded one, -1 on error
    cudaStream_t stream() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace leanlab
