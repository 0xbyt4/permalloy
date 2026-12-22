// hc_mix.metal on the matrix units (mx_walk.h): out[m][i] = mean over the HC streams s of sigmoid(a[m] . up[s * DIM + i])
// * hn[m][s * DIM + i], `up` packed. A threadgroup takes 32 outputs, a simdgroup a stream of them.
// Macros: TY, K (the low rank), M, XS, HC, DIM.
#include "mx_walk.h"
#include "quant.h"
#include "model.h"

#if M * 8 > HC * 32
#error a row's 32 outputs are 8 threads' in fours: M rows need as many threads
#endif

kernel void mx_hc(const device uchar *w [[buffer(0)]], const device float *a [[buffer(1)]],
                  const device float *hn [[buffer(2)]], device float *out [[buffer(3)]], GG_ARGS) {
    MX_STAGE
    const uint sg = simdgroup_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x;
    threadgroup float4 part[HC][M][8];
    const MxSums s = mx_walk(w + size_t(sg * (DIM / 32) + g) * MX_GROUP, a, XS, M, 0, K / MX_KS, thread_index_in_simdgroup MX_LUT_PASS);
    if (s.m < M) {
        const device float *h = hn + size_t(s.m * HC + sg) * DIM + g * 32 + s.n;
        part[sg][s.m][s.n / 4] = sigmoid(s.v[0]) * *(const device float4 *)h;
        part[sg][s.m][s.n / 4 + 4] = sigmoid(s.v[1]) * *(const device float4 *)(h + 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t = sg * 32 + thread_index_in_simdgroup;
    if (t >= M * 8) return;
    float4 v = 0;
    for (uint i = 0; i < HC; i++) v += part[i][t / 8][t % 8];
    *(device float4 *)(out + size_t(t / 8) * DIM + g * 32 + t % 8 * 4) = v / HC;
}
