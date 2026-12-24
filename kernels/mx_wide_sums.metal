// out[m][s] = the sum of x[m][32 s .. 32 s + 31], x halfs: what the minimums of a packed weight are multiplied by
// (mx_wide.h). A thread a sum. Macros: K, PER (rows a token).
#include "model.h"

kernel void mx_wide_sums(const device half4 *x [[buffer(0)]], device float *out [[buffer(1)]],
                         const device Ctl *ctl [[buffer(2)]], uint3 t [[thread_position_in_grid]]) {
    if (t.x >= K / 32 || t.y >= ctl->n * PER) return;
    const device half4 *p = x + size_t(t.y) * (K / 4) + t.x * 8;
    float4 v = 0;
#pragma unroll
    for (uint i = 0; i < 8; i++) v += float4(p[i]);
    out[size_t(t.y) * (K / 32) + t.x] = (v.x + v.y) + (v.z + v.w);
}
