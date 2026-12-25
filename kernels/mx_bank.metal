// An MoE bank of IQ experts on the matrix units, packed at load (mx_bank_pack.metal): the
// instance of an expert's first pick reads it once and multiplies it with the row of every token that picked it. A lane
// looks its 32 weights of a step up in the codebook as halfs, straight into the matrix units' registers; a row's scale
// is applied to the step's sums. So a token more costs the lanes nothing and reads only the experts nobody else picked.
//
// The left operand is mx_walk.h's: rows 0-7 the activations rounded to halfs, rows 8-15 what the rounding left out. The
// units multiply 16 rows whatever the forward has, so the second half costs them nothing, and an activation keeps about
// 22 bits. A row's sums do not depend on how many rows there are, nor on who else picked its experts.
//
// The packed layout: mx_bank.h.
// Macros: TY (iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s), K, N, M (at most 8), PICKS (8), PAIR (matvec.metal's), SPLIT (simdgroups that share K), XDIV (as matvec.metal's).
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
inline float silu_(float x) { return x / (1.0f + exp(-x)); }

kernel void mx_bank(const device uchar *w [[buffer(0)]], const device float *x [[buffer(1)]], device float *out [[buffer(2)]],
#if PAIR
                  const device uchar *up [[buffer(3)]],
#endif
                  const device Pick *pick [[buffer(4)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint z = tg.y, mine = pick[z].id, all = M * PICKS;
    // the pick of this expert in each row: a lane looks at two picks
    const uint p0 = lane < all ? lane : z, p1 = lane + 32 < all ? lane + 32 : z;
    const bool e0 = pick[p0].id == mine, e1 = pick[p1].id == mine;
    if (simd_min(min(e0 ? p0 : 255u, e1 ? p1 : 255u)) != z) return;
    const uint lo = uint(uint64_t(static_cast<simd_vote::vote_t>(simd_ballot(e0 && lane < all))));
    const uint hi = uint(uint64_t(static_cast<simd_vote::vote_t>(simd_ballot(e1 && lane + 32 < all))));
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
    // A lane holds a row's sums of its rounded activations and, 4 elements on, those of what the rounding left (mx_left):
    // of the group's rows rn[0] and rn[1], in fours, for token `tm`.
    const uint first = sg % SPLIT * (K / 32 / SPLIT);
    const uint2 rat = at_(r, 0);
    const uint tm = rat.y, rn[2] = { rat.x / 4, rat.x / 4 + 4 };
    const uint tbits = tm * 8 < 32 ? (lo >> (tm * 8)) & 255 : (hi >> (tm * 8 - 32)) & 255;
    const bool live = tm < M && tbits != 0;
    const device float *xm = x + size_t(XDIV == 1 ? tm * 8 + ctz(tbits | 256) : tm) * K + first * 32 + at_(a, 0).x;
#if PAIR
    const device uchar *bank = sg >= SPLIT ? up : w;
#else
    const device uchar *bank = w;
#endif
    const device uchar *p = bank + size_t(mine) * (N / 32) * GROUP + tg.x * GROUP + first / 8 * BLOCK;
    // a part may start inside a block: its scales are at the block's head
    const uint in = first % 8;
#if SC16
    const uint r0 = at_(b, 0).y & 7;
#endif
    float4 v[2] = { 0, 0 }, d[2];
    for (uint s = 0; s < K / 32 / SPLIT; s++) {
        if (s == 0 || (in + s) % 8 == 0) { for (uint i = 0; i < 2; i++) d[i] = PART * float4(((const device half4 *)p)[rn[i]]); p += 64 + (s == 0 ? in * STEP : 0); }
#pragma unroll
        for (uint i = 0; i < 2; i++) {
            const float4 f = live ? *(const device float4 *)(xm + s * 32 + 16 * i) : float4(0);
            const half4 h = half4(f), l = half4(f - float4(h));
#pragma unroll
            for (uint e = 0; e < 4; e++) {
                a[8 * i + e] = h[e];
                a[8 * i + 4 + e] = l[e];
            }
        }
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
        op.run(a, b, r);
#pragma unroll
        for (uint i = 0; i < 2; i++) {
            const uint e = 8 * i;
            const float4 got = float4(r[e], r[e + 1], r[e + 2], r[e + 3]) + float4(r[e + 4], r[e + 5], r[e + 6], r[e + 7]);
#if SC16
            v[i] += d[i] * got;
#else
            const uint nib = ((const device ushort *)p)[rn[i]];
            v[i] += d[i] * float4(1 + 2 * ((uint4(nib) >> uint4(0, 4, 8, 12)) & 15)) * got;
#endif
        }
        p += STEP;
    }
    threadgroup float part[SPLIT * (1 + PAIR)][M][32];
    if (tm < M) for (uint i = 0; i < 2; i++) *(threadgroup float4 *)&part[sg][tm][rn[i] * 4] = v[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const uint row = tg.x * 32 + lane;
    for (uint t = 0; t < M; t++) {
        const uint bits = t * 8 < 32 ? (lo >> (t * 8)) & 255 : (hi >> (t * 8 - 32)) & 255;
        if (bits == 0) continue;
        const uint to = t * 8 + ctz(bits);
        float v = 0;
        for (uint i = 0; i < SPLIT; i++) v += part[i][t][lane];
#if PAIR
        float u = 0;
        for (uint i = 0; i < SPLIT; i++) u += part[SPLIT + i][t][lane];
        v = silu_(v) * u;
#else
        v *= pick[to].weight;
#endif
        out[size_t(to) * N + row] = v;
    }
}
