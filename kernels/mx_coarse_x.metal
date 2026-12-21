// M rows of K activations as mx_coarse.h holds them, zeros past row M: a thread a step of a row.
// Macros: K, M.
#include "mx_coarse.h"

kernel void mx_coarse_x(const device float *x [[buffer(0)]], device char *out [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    const uint first = at.y * K + at.x * CS_K;
    const bool live = at.y < M;
    float most = 0, sum = 0;
    for (uint k = 0; k < CS_K; k++) {
        const float v = live ? x[first + k] : 0;
        most = max(most, abs(v));
        sum += v;
    }
    const float by = most > 0 ? 127 / most : 0;
    for (uint k = 0; k < CS_K; k++) out[first + k] = live ? char(rint(x[first + k] * by)) : 0;
    ((device float2 *)(out + 8 * K))[at.y * (K / CS_K) + at.x] = float2(most / 127, sum);
}
