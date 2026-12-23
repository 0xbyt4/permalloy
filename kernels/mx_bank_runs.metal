// An MoE bank packed for the matrix units (mx_bank.h) over a chunk's (token, expert) pairs sorted by expert (moe_sort):
// moe_gather.metal's work on that layout. A simdgroup takes 32 weight rows and up to TR pairs of one expert. A lane looks
// its 32 weights of a step up in the codebook straight into the matrix units' registers, once for all the pairs, and
// multiplies them with 16 pairs at a time; no weight goes through threadgroup memory.
// Macros: TY, K, N, EXPERTS, TR (16, 32 or 64), GS (the simdgroups that share a codebook), PAIR: a gate bank and its `up`
// bank, the SwiGLU of both times the pair's routing weight as halfs in sorted order; else the sums as halfs at the pair's
// own row (`order`'s).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#define GG_NO_STAGE
#include "quant.h"
#include "mx_bank.h"
using namespace mpp::tensor_ops;
struct Pick { uint id; float weight; };
// What a block's half is of a magnitude's unit, the odd scale 1 + 2n apart.
#define PART (GRID8 ? 0.125f : TY == 18 ? 0.25f : 1.0f)
constexpr constant auto D = matmul2d_descriptor(16, 32, 32, false, true, false);
typedef matmul2d<D, execution_simdgroup> Op;
typedef tensor<device half, extents<int, 32, 16>, tensor_inline> L;
typedef tensor<device half, extents<int, 32, 32>, tensor_inline> Q;
template <typename C> inline uint2 at_(thread const C &c, uint e) { const auto a = c.get_multidimensional_index(uint16_t(e)); return uint2(uint(a[0]), uint(a[1])); }
#define RUNS 4

kernel void mx_bank_runs(const device half *x [[buffer(0)]], const device uchar *w [[buffer(1)]], device half *out [[buffer(2)]],
#if PAIR
                         const device uchar *up [[buffer(3)]],
#endif
                         const device Pick *pick [[buffer(4)]], const device uint *order [[buffer(5)]], const device int *runs [[buffer(6)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const int t = int(tg.y);
    const device int *tiles = runs + EXPERTS + 1;
    if (t >= tiles[EXPERTS]) return;
    int lo = 0, top = EXPERTS - 1;
    while (lo < top) {
        const int mid = (lo + top + 1) >> 1;
        if (tiles[mid] <= t) lo = mid; else top = mid - 1;
    }
    const int m0 = runs[lo] + (t - tiles[lo]) * TR, live = min(TR, runs[lo + 1] - m0);
#if GRID8
    threadgroup uint2 grid[GG_GRID_LEN][2];
    for (uint i = sg * 32 + lane; i < GG_GRID_LEN; i += sgs * 32) {
        const uint2 e = as_type<uint2>(GG_GRID[i]);
        grid[i][0] = as_type<uint2>(half4(as_type<uchar4>(e.x)));
        grid[i][1] = as_type<uint2>(half4(as_type<uchar4>(e.y)));
    }
#else
    threadgroup uint2 grid[GG_GRID_LEN];
    for (uint i = sg * 32 + lane; i < GG_GRID_LEN; i += sgs * 32) grid[i] = as_type<uint2>(half4(as_type<uchar4>(GG_GRID[i])));
#endif
    threadgroup uint2 sgn[16];
    if (sg == 0 && lane < 16) sgn[lane] = as_type<uint2>(select(ushort4(0), ushort4(0x8000), bool4(lane & 1, lane & 2, lane & 4, lane & 8)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Op op;
    auto r = op.get_destination_cooperative_tensor<L, Q, float>();
    auto a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto b = op.get_right_input_cooperative_tensor<half, half, float>();
    // Runs of 4: of the left operand and of the result, each in one of 16 pairs.
    uint am[RUNS], an[RUNS], rm[RUNS], rn[RUNS];
    for (uint i = 0; i < RUNS; i++) {
        const uint2 aat = at_(a, 4 * i), rat = at_(r, 4 * i);
        am[i] = aat.y; an[i] = aat.x; rm[i] = rat.y; rn[i] = rat.x / 4;
    }
#if SC16
    const uint r0 = at_(b, 0).y & 7;
#endif
    const uint sets = uint(live + 15) / 16, group = tg.x * GS + sg;
    float4 v[1 + PAIR][TR / 16][RUNS];
#pragma unroll
    for (uint h = 0; h < 1 + PAIR; h++) for (uint q = 0; q < TR / 16; q++) for (uint i = 0; i < RUNS; i++) v[h][q][i] = 0;
#pragma unroll
    for (uint bank = 0; bank < 1 + PAIR; bank++) {
#if PAIR
    const device uchar *p = (bank ? up : w) + (size_t(lo) * (N / 32) + group) * GROUP;
#else
    const device uchar *p = w + (size_t(lo) * (N / 32) + group) * GROUP;
#endif
    float4 d[RUNS];
    for (uint s = 0; s < K / 32; s++) {
        if (s % 8 == 0) { for (uint i = 0; i < RUNS; i++) d[i] = PART * float4(((const device half4 *)p)[rn[i]]); p += 64; }
#if GRID8
        const uint at8 = lane / 2;
#else
        const uint at8 = lane;
#endif
        const uchar4 q0 = ((const device uchar4 *)(p + SCALES))[at8 * 2], q1 = ((const device uchar4 *)(p + SCALES))[at8 * 2 + 1];
        const uint sb = ((const device uint *)(p + SCALES + LOWS))[lane];
#if HIGH == 2
        const uint h = ((const device ushort *)(p + SCALES + LOWS + 128))[at8];
#elif HIGH == 1
        const uint h = ((const device uchar *)(p + SCALES + LOWS + 128))[at8];
#else
        const uint h = 0;
#endif
#if SC16
        // the lane's runs 0-3 are weights 0-15 of rows 8 apart, runs 4-7 weights 16-31 of the same rows
        const uint two = ((const device uint *)p)[r0];
        const half4 by[2] = { half4(1 + 2 * ((uint4(two) >> uint4(0, 8, 16, 24)) & 15)), half4(1 + 2 * ((uint4(two) >> uint4(4, 12, 20, 28)) & 15)) };
#endif
#pragma unroll
        for (uint i = 0; i < 8; i++) {
            const uint at = uint(i < 4 ? q0[i] : q1[i - 4]) | (((h >> (HIGH * i)) & ((1 << HIGH) - 1)) << 8);
#if GRID8
            half4 c = as_type<half4>(grid[at][lane & 1] ^ sgn[extract_bits(sb, 4 * i, 4)]);
#else
            half4 c = as_type<half4>(grid[at] ^ sgn[extract_bits(sb, 4 * i, 4)]);
#endif
#if SC16
            c *= by[i / 4][i % 4];
#endif
#pragma unroll
            for (uint e = 0; e < 4; e++) b[4 * i + e] = c[e];
        }
#if !SC16
        float4 odd[RUNS];
#pragma unroll
        for (uint i = 0; i < RUNS; i++) odd[i] = d[i] * float4(1 + 2 * ((uint4(((const device ushort *)p)[rn[i]]) >> uint4(0, 4, 8, 12)) & 15));
#else
        thread float4 *odd = d;
#endif
        for (uint q = 0; q < sets; q++) {
#pragma unroll
            for (uint i = 0; i < RUNS; i++) {
                const int row = int(16 * q + am[i]);
                const half4 f = row < live ? *(const device half4 *)(x + size_t(m0 + row) * K + s * 32 + an[i]) : half4(0);
#pragma unroll
                for (uint e = 0; e < 4; e++) a[4 * i + e] = f[e];
            }
            op.run(a, b, r);
#pragma unroll
            for (uint i = 0; i < RUNS; i++) v[bank][q][i] += odd[i] * float4(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
        }
        p += STEP;
    }
    }
    for (uint q = 0; q < sets; q++) for (uint i = 0; i < RUNS; i++) {
        const int row = int(16 * q + rm[i]);
        if (row >= live) continue;
        const uint pair = order[m0 + row], col = group * 32 + rn[i] * 4;
#if PAIR
        const float4 g = v[0][q][i];
        *(device half4 *)(out + size_t(m0 + row) * N + col) = half4(v[1][q][i] * g / (1.0f + exp(-g)) * pick[pair].weight);
#else
        *(device half4 *)(out + size_t(pair) * N + col) = half4(v[0][q][i]);
#endif
    }
}
