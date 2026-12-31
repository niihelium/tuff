#pragma once
#include "dory2_format.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace leanlab {

// *.d2c: Dory2CartHeader, Dory2CartEntry[n]. An entry adds scale * delta to the hidden state at one tag and position.
constexpr uint64_t D2C_MAGIC = 0x54524143324F4454ULL; // "TDO2CART"
constexpr int D2C_KEY_DIM = 384;

struct Dory2CartHeader {
    uint64_t magic;
    uint32_t version; // 1
    uint32_t n_entries;
};
struct Dory2CartEntry {
    uint32_t entry_id;            // index in the file
    uint32_t target_tid;          // answer token this entry writes
    int32_t  chain_next_id;       // entry of the next answer token, -1 at the end
    uint16_t inject_tag;          // d2_tag_id
    uint16_t pad;
    float    default_scale;
    char     entity_utf8[64];     // NUL-terminated; empty = not routable (later tokens of a chain)
    uint16_t key_f16[D2C_KEY_DIM]; // normalized sentence embedding, all zero = none
    uint16_t delta_bf16[D2_HIDDEN];
};
static_assert(sizeof(Dory2CartHeader) == 16 && sizeof(Dory2CartEntry) == 6996, "d2c layout");

// "in_6" -> 6, "h_in" -> 100, "s1" -> 201, "l2_26" -> 1000 * (2 + 2) + 26, "out_42" -> 1042; -1 = not a tag.
int d2_tag_id(const std::string &tag);

class Dory2Cartridge {
public:
    bool load(const std::string &path);
    const std::vector<Dory2CartEntry> &entries() const { return entries_; }
    // Entry whose entity occurs in `text` at word boundaries (ASCII case-insensitive), or -1. With a query
    // embedding [D2C_KEY_DIM] the best cosine wins and must reach `threshold`; without one the longest entity wins.
    int route(const std::string &text, const float *query, float threshold) const;

private:
    std::vector<Dory2CartEntry> entries_;
    std::unordered_map<std::string, std::vector<int>> by_entity_; // words joined by one space
    size_t max_words_ = 0;
};

} // namespace leanlab
