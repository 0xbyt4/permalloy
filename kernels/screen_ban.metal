// The ids a request bans, taken out of the coarse scores before kernels/screen_pick.metal reads them: the listed ids are
// then the best of the others, on a scale below the best of those. A ban after the list would leave few exact scores, or
// none, where the banned id had nearly all of the chance.
// banned: a count, then the ids. most[M, VOCAB / 32]: the largest score of every 32 ids. A thread a row, so that two bans
// in one span do not race.
// Macros: VOCAB.
#include "model.h"

#define SPAN 32
#define SPANS ((VOCAB + SPAN - 1) / SPAN)

kernel void screen_ban(device float *coarse [[buffer(0)]], device float *most [[buffer(1)]],
                       const device uint *banned [[buffer(2)]], uint m [[thread_position_in_grid]]) {
    device float *x = coarse + size_t(m) * VOCAB;
    device float *spans = most + size_t(m) * SPANS;
    for (uint k = 0; k < banned[0]; k++) x[banned[1 + k]] = -INFINITY;
    for (uint k = 0; k < banned[0]; k++) {
        const uint s = banned[1 + k] / SPAN;
        float best = -INFINITY;
        for (uint i = s * SPAN; i < min((s + 1) * SPAN, uint(VOCAB)); i++) best = max(best, x[i]);
        spans[s] = best;
    }
}
