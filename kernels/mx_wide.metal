// out[rows, N] = act(x[rows, K] w^T) off a packed weight (mx_wide.h), x halfs: what gemm.metal leaves of a weight decoded
// to halfs first, without that pass over the memory. A threadgroup takes a tile of TR rows and a group of NT weight rows,
// SPLIT simdgroups a part of K each, whose sums meet in threadgroup memory: a weight of few rows would otherwise make too
// few simdgroups for the GPU's cores. The grid's x counts the tiles, so that those of one group of weight rows are
// neighbours and can share its weights in the caches. x must have memory for whole sixteens of rows.
// Macros: TY, K, N, NT, TR, SPLIT, PER (rows a token), HOUT (out as halfs), ACT as gemm.metal's 0 to 2, HC, LOW.
#include "mx_wide.h"
#include "quant.h"
#include "model.h"

static_assert(N % 4 == 0, "an output run is four");

#if HOUT
typedef half4 OT4;
#else
typedef float4 OT4;
#endif

kernel void mx_wide(const device half *x [[buffer(0)]], const device uchar *w [[buffer(1)]], device OT4 *out [[buffer(2)]],
#if ACT == 2
                    const device float4 *aux [[buffer(3)]],
#endif
                    const device Ctl *ctl [[buffer(4)]],
#if MX_MIN
                    const device float *sums [[buffer(5)]],
#endif
                    GG_ARGS) {
    const uint rows = ctl->n * PER;
    const uint m0 = threadgroup_position_in_grid.x * TR;
    if (m0 >= rows) return;
    MX_STAGE
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint n0 = threadgroup_position_in_grid.y * NT;
    const uint live = min(uint(TR), rows - m0);
    constexpr uint steps = K / MX_KS / SPLIT;
    static_assert(steps % MX_BLOCK == 0, "a simdgroup walks whole blocks");
#if MX_MIN
    const device float *sx = sums + size_t(m0) * (K / MX_KS);
#else
    const device float *sx = nullptr;
#endif
    float4 v[MX_SETS][MX_FOURS];
    const MxPlaces at = mx_walk_wide(w + size_t(threadgroup_position_in_grid.y) * MX_GROUP, x + size_t(m0) * K, sx, (live + 15) / 16, sg * steps, steps, lane, v MX_LUT_PASS);
#if SPLIT > 1
    threadgroup float4 part[SPLIT][TR][NT / 4];
#pragma unroll
    for (uint q = 0; q < MX_SETS; q++) {
#pragma unroll
        for (uint i = 0; i < MX_FOURS; i++) part[sg][16 * q + at.m[i]][at.n[i] / 4] = v[q][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = sg * 32 + lane; e < TR * NT / 4; e += SPLIT * 32) {
        const uint row = e / (NT / 4), n = n0 + e % (NT / 4) * 4;
        float4 s = 0;
#pragma unroll
        for (uint i = 0; i < SPLIT; i++) s += part[i][row][e % (NT / 4)];
#else
#pragma unroll
    for (uint e = 0; e < MX_SETS * MX_FOURS; e++) {
        const uint row = 16 * (e / MX_FOURS) + at.m[e % MX_FOURS], n = n0 + at.n[e % MX_FOURS];
        float4 s = v[e / MX_FOURS][e % MX_FOURS];
#endif
        if (row >= live || n >= N) continue;
        const size_t o = size_t(m0 + row) * (N / 4) + n / 4;
#if ACT == 1
        const float4 scaled = s / float(HC);
        const float4 sig = sigmoid(scaled);
        s = select(2.0f * sig, scaled * sig, n + uint4(0, 1, 2, 3) < uint(LOW));
#elif ACT == 2
        s *= aux[o] * sigmoid(aux[o]);
#endif
        out[o] = OT4(s);
    }
}
