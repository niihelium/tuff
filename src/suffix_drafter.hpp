#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace leanlab {

// O(1) 3-gram + 6-gram open-addressing suffix-lookup drafter with sequential
// forward-cursor hint and zero per-query heap allocation (~7.25 MiB max at
// default capacity_tokens = 1 << 17).
class SuffixDrafter {
public:
    static constexpr int WAYS = 8;
    static constexpr size_t kProxWindow = 512;

    explicit SuffixDrafter(int min_match = 3,
                           int max_match = 32,
                           size_t capacity_tokens = 1u << 17);

    void reset();

    void append(const int32_t *tokens, size_t n);
    void append(int32_t tok);

    // Propose up to `max_k` continuation tokens following the best earlier match
    // of the current history suffix. Writes match length to `*match_len_out` if
    // non-null. Never allocates and never reads past the end of `hist_`.
    int propose(int max_k, int32_t *out, int *match_len_out = nullptr);

    // As propose(), matching the virtual suffix `hist_ || extra[0..n_extra-1]`
    // while restricting candidate match ends and continuations strictly to
    // `hist_`. Records the cursor like propose() (observe() needs it); history is untouched.
    int propose_after(const int32_t *extra,
                      int n_extra,
                      int max_k,
                      int32_t *out,
                      int *match_len_out = nullptr);

    // Update sequential cursor confirmation from the outcome of the last
    // propose()/propose_after() call. Safe to call either before or after append().
    void observe(int proposed, int accepted);

    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }

private:
    // Compact 36-byte slot (no padding): key == 0 marks empty slot,
    // pos[w] == 0 marks empty way (indexed end positions are always >= 2).
    struct Slot {
        uint32_t key = 0;          // upper hash tag | (tag == 0 ? 1 : 0)
        uint32_t pos[WAYS] = {};   // end positions in hist_, most recent first
    };
    static_assert(sizeof(Slot) == 36, "SuffixDrafter::Slot must stay compact");

    static uint64_t mix64(uint64_t x);
    static uint64_t hash3(int32_t a, int32_t b, int32_t c);
    static uint64_t hash6(int32_t t0, int32_t t1, int32_t t2,
                          int32_t t3, int32_t t4, int32_t t5);

    void insert_slot(std::vector<Slot> &tab, size_t mask, uint64_t h, uint32_t end_pos);
    const Slot *find_slot(const std::vector<Slot> &tab, size_t mask, uint64_t h) const;
    void index_at(size_t end);
    void compact_half();

    int min_match_ = 3;
    int max_match_ = 32;
    size_t capacity_tokens_ = 1u << 17;

    std::vector<int32_t> hist_;
    std::vector<Slot> table3_;
    std::vector<Slot> table6_;
    size_t mask3_ = 0;
    size_t mask6_ = 0;

    int last_match_ = 0;
    size_t last_hit_end_ = 0;
    size_t last_hit_cur_ = 0;
    size_t confirmed_end_ = 0;
    size_t confirmed_cur_ = 0;
    bool has_cursor_ = false;
    bool cursor_confirmed_ = false;
};

} // namespace leanlab
