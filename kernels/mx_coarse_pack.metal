// N rows of K floats as mx_coarse.h holds them, a lane a row. The scale and the integers that go with it are set in
// turns, from a scale of the row's size: the integers nearest under the scale, then the scale with the least square
// error for the integers.
// Macros: K, N.
#include "mx_coarse.h"

kernel void mx_coarse_pack(const device float *w [[buffer(0)]], device uchar *out [[buffer(1)]],
                           uint at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint g = at * sgs + sg;
    if (g * CS_ROWS >= N) return;
    const uint row = g * CS_ROWS + lane;
    for (uint s = 0; s < K / CS_K; s++) {
        float x[CS_K];
        float size = 0;
        for (uint k = 0; k < CS_K; k++) {
            x[k] = row < N ? w[size_t(row) * K + s * CS_K + k] : 0;
            size += x[k] * x[k];
        }
        float d = sqrt(size / CS_K);
        for (uint turn = 0; turn < 12 && d > 0; turn++) {
            float xq = 0, qq = 0;
            for (uint k = 0; k < CS_K; k++) {
                const float q = clamp(rint(x[k] / d + 1.5f), 0.0f, 3.0f) - 1.5f;
                xq += x[k] * q;
                qq += q * q;
            }
            d = xq / qq;
        }
        const half scale = half(d);
        device uchar *p = out + g * CS_GROUP + s * CS_STEP;
        ((device half *)p)[lane] = scale;
        const float by = scale > 0 ? 1 / float(scale) : 0;
        for (uint i = 0; i < CS_K / 16; i++) {
            uint v = 0;
            for (uint k = 0; k < 16; k++) v |= (uint(clamp(rint(x[16 * i + k] * by + 1.5f), 0.0f, 3.0f)) ^ 2) << (2 * k); // q - 2 in two bits
            ((device uint *)(p + CS_HEAD))[lane * CS_K / 16 + i] = v;
        }
    }
}
