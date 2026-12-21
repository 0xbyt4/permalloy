// The streams between two blocks, one stream of one row per threadgroup. ADD: h += y * inj, the block's output
// into every stream by its injection weight (`low` rows hold them after the LOW low-rank values). NORM: hn = h
// RMS-normed over the stream, times w: as halfs under HALF, for the chunk family's matrix units.
// Vectorized in float4/half4, keeping each thread's updated stream elements in registers so `h` is never read twice.
// MOE (the row family's MoE block, PICKS experts a row): y is summed here as kernels/moe_sum.metal does, from the
// expert outputs at `y`, the shared expert's and its gate.
// Macros: DIM, HC, ADD, NORM, HALF, XS (the row stride of `low`), LOW, THREADS, MOE, PICKS. For tests of the model's
// sensitivity only: NUDGE (y larger by so many parts per million), ROUND (hn rounded to halfs, whatever its type).
#include "model.h"

#ifndef NUDGE
#define NUDGE 0
#endif
#ifndef ROUND
#define ROUND 0
#endif

#if HALF
typedef half4 HN4;
#else
typedef float4 HN4;
#endif

#define VECS (DIM / 4)
#define PER_THREAD ((VECS + THREADS - 1) / THREADS)

kernel void hc(device float *h [[buffer(0)]],
#if ADD
               const device float *y [[buffer(1)]], const device float *low [[buffer(2)]],
#endif
#if MOE
               const device float4 *shared [[buffer(5)]], const device float *shared_gate [[buffer(6)]],
#endif
#if NORM
               const device float *w [[buffer(3)]], device HN4 *hn [[buffer(4)]],
#endif
               uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
               uint sgs [[simdgroups_per_threadgroup]]) {
    const uint s = group.x;
    const uint m = group.y;
    device float4 *hs = (device float4 *)(h + (size_t(m) * HC + s) * DIM);
#if MOE
    const device float4 *ym = (const device float4 *)(y + size_t(m) * PICKS * DIM);
#elif ADD
    const device float4 *ym = (const device float4 *)(y + size_t(m) * DIM);
#endif
#if ADD
    const float inj = low[size_t(m) * XS + LOW + s];
#endif
    float4 reg[PER_THREAD];
    float sq = 0;
    for (uint k = 0; k < PER_THREAD; k++) {
        const uint i = k * THREADS + tid;
        if (i >= VECS) break;
        float4 v = hs[i];
#if MOE
        float4 yi = shared_gate[m] * shared[size_t(m) * VECS + i];
        for (uint e = 0; e < PICKS; e++) yi += ym[e * VECS + i];
        v += yi * inj;
        hs[i] = v;
#elif ADD
#if NUDGE
        v += ym[i] * (1 + NUDGE * 1e-6f) * inj;
#else
        v += ym[i] * inj;
#endif
        hs[i] = v;
#endif
#if NORM
        reg[k] = v;
        sq += dot(v, v);
#endif
    }
#if NORM
    threadgroup float part[32];
    sq = simd_sum(sq);
    if (lane == 0) part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint g = 0; g < sgs; g++) total += part[g];
    const float scale = rsqrt(total / DIM + EPS);
    const device float4 *ws = (const device float4 *)(w + s * DIM);
    device HN4 *hns = hn + (size_t(m) * HC + s) * VECS;
    for (uint k = 0; k < PER_THREAD; k++) {
        const uint i = k * THREADS + tid;
        if (i >= VECS) break;
#if ROUND
        hns[i] = HN4(half4(reg[k] * (scale * ws[i])));
#else
        hns[i] = HN4(reg[k] * (scale * ws[i]));
#endif
    }
#endif
}
