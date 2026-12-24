// hc_tile.metal off a packed up projection (mx_wide.h): x[m][i] = the mean over the HC streams s of
// sigmoid(a[m] . up[s DIM + i]) * hn[m][s DIM + i], as floats and as halfs. A threadgroup is one simdgroup: TR rows by 32
// dims, the streams one after another. Macros: TY, K (the low rank), NT (32), TR, HC, DIM.
#include "mx_wide.h"
#include "quant.h"
#include "model.h"

kernel void mx_wide_hc(const device half *a [[buffer(0)]], const device uchar *up [[buffer(1)]],
                       const device half4 *hn [[buffer(2)]], device float4 *x [[buffer(3)]],
                       device half4 *xh [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
#if MX_MIN
                       const device float *sums [[buffer(6)]],
#endif
                       GG_ARGS) {
    const uint m0 = threadgroup_position_in_grid.x * TR;
    if (m0 >= ctl->n) return;
    MX_STAGE
    const uint g = threadgroup_position_in_grid.y;
    const uint live = min(uint(TR), ctl->n - m0);
#if MX_MIN
    const device float *sx = sums + size_t(m0) * (K / MX_KS);
#else
    const device float *sx = nullptr;
#endif
    float4 total[MX_SETS][MX_FOURS], v[MX_SETS][MX_FOURS];
#pragma unroll
    for (uint e = 0; e < MX_SETS * MX_FOURS; e++) total[e / MX_FOURS][e % MX_FOURS] = 0;
    MxPlaces at;
    for (uint s = 0; s < HC; s++) {
        at = mx_walk_wide(up + size_t(s * (DIM / 32) + g) * MX_GROUP, a + size_t(m0) * K, sx, (live + 15) / 16, 0, K / MX_KS, thread_index_in_simdgroup, v MX_LUT_PASS);
#pragma unroll
        for (uint e = 0; e < MX_SETS * MX_FOURS; e++) {
            const uint q = e / MX_FOURS, i = e % MX_FOURS, row = 16 * q + at.m[i];
            if (row < live) total[q][i] += sigmoid(v[q][i]) * float4(hn[(size_t(m0 + row) * HC + s) * (DIM / 4) + g * 8 + at.n[i] / 4]);
        }
    }
#pragma unroll
    for (uint e = 0; e < MX_SETS * MX_FOURS; e++) {
        const uint q = e / MX_FOURS, i = e % MX_FOURS, row = 16 * q + at.m[i];
        if (row >= live) continue;
        const size_t o = size_t(m0 + row) * (DIM / 4) + g * 8 + at.n[i] / 4;
        x[o] = total[q][i] / float(HC);
        xh[o] = half4(total[q][i] / float(HC));
    }
}
