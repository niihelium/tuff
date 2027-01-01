// DraftPolicy accounting for DFlash-2 rounds.
// Build & run (from repo root): g++ -std=gnu++20 -O2 -Wall -Wextra -Isrc tests/test_draft_policy.cpp src/draft_policy.cpp -o /tmp/test_draft_policy && /tmp/test_draft_policy
#include "draft_policy.hpp"
#include <cmath>
#include <cstdio>

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; };

    leanlab::DraftPolicy p;
    p.observe_lookup(8, 7, 20, 30.0, 2.0, 32.0);
    check(p.block_rate() == 0.0, "a lookup round without a draft leaves the block rate alone");
    p.observe_lookup(8, 7, 20, 30.0, 2.0, 32.0, 8.0);
    check(std::fabs(p.block_rate() - 8.0 / 40.0) < 1e-12, "a draft that lookup replaced is charged to the block rate");

    leanlab::DraftPolicy q;
    q.observe_block(8, 7, 30.0, 2.0, 8.0);
    check(q.block_rate() == p.block_rate(), "same as a block round with the same tokens and times");

    q.set_sizes_mask(1u << 1 | 1u << 2 | 1u << 3 | 1u << 4 | 1u << 6 | 1u << 8 | 1u << 12);
    check(q.fit(5) == 4 && q.fit(7) == 6 && q.fit(8) == 8, "--spec 4/6/7 windows fit to 4, 6, 8");
    return bad != 0;
}
