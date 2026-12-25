// PERMALLOY_SHARE: how many distinct experts the rows of a decode forward pick in a layer, counted into
// counts[rows * 64 + distinct]. One thread: it runs once per layer, in benchmarks only. Macros: PICKS.
#include "model.h"

struct Pick {
    uint id;
    float weight;
};

kernel void moe_share(const device Pick *pick [[buffer(0)]], device atomic_uint *counts [[buffer(1)]],
                      const device Ctl *ctl [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    if (t != 0) return;
    const uint n = ctl->n;
    uint distinct = 0;
    for (uint i = 0; i < n * PICKS; i++) {
        bool seen = false;
        for (uint j = 0; j < i; j++) seen = seen || pick[j].id == pick[i].id;
        distinct += seen ? 0 : 1;
    }
    atomic_fetch_add_explicit(&counts[n * 64 + distinct], 1u, memory_order_relaxed);
}
