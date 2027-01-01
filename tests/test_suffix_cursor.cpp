// propose_after() must record the cursor so observe() can follow a copy past evicted index entries.
// Build & run (from repo root):
//   g++ -std=gnu++20 -O2 -Isrc tests/test_suffix_cursor.cpp src/suffix_drafter.cpp -o /tmp/test_suffix_cursor && /tmp/test_suffix_cursor
#include "suffix_drafter.hpp"
#include <cstdio>

int main() {
    // src = unique head + block + 7. The block then repeats 12 times with other continuations, so the
    // n-gram index (8 ways) forgets the first copy; only the cursor can still predict 7.
    std::vector<int32_t> src, hist;
    for (int i = 0; i < 11; ++i) src.push_back(100 + i);
    for (int i = 0; i < 40; ++i) src.push_back(200 + i);
    hist = src;
    hist.push_back(7);
    for (int r = 0; r < 12; ++r) {
        hist.insert(hist.end(), src.begin() + 11, src.end());
        hist.push_back(1000 + r);
    }
    leanlab::SuffixDrafter d;
    d.append(hist.data(), hist.size());

    // Replay src the way the engine does: propose after `next`, verify, observe, then append.
    int32_t out = 0;
    // (odd length, so the last token arrives as `next` and not as an accepted draft)
    for (size_t i = 0; i < src.size();) {
        const int n = d.propose_after(&src[i], 1, 1, &out);
        if (i + 1 == src.size()) break;
        const int acc = n > 0 && out == src[i + 1];
        d.observe(n, acc);
        d.append(&src[i], (size_t)(1 + acc));
        i += (size_t)(1 + acc);
    }
    printf("%s: predicted %d (want 7)\n", out == 7 ? "OK" : "FAIL", out);
    return out == 7 ? 0 : 1;
}
