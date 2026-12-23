// An MoE bank packed for the matrix units (mx_bank.h) in a forward of few tokens, where the matrix units multiply mostly
// empty rows: the lanes decode as mx_bank.metal's do and multiply by themselves. The instance of an expert's first pick
// reads it once for all tokens that picked it. The activations stay floats.
// Macros: mx_bank.metal's.
#include <metal_stdlib>
#define GG_NO_STAGE
#include "quant.h"
#include "mx_bank.h"
struct Pick { uint id; float weight; };
// What a block's half is of a magnitude's unit, the odd scale 1 + 2n apart.
#define PART (GRID8 ? 0.125f : TY == 18 ? 0.25f : 1.0f)
inline float silu_(float x) { return x / (1.0f + exp(-x)); }

kernel void mx_bank_rows(const device uchar *w [[buffer(0)]], const device float *x [[buffer(1)]], device float *out [[buffer(2)]],
#if PAIR
                  const device uchar *up [[buffer(3)]],
#else
#define up w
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
    const uint first = sg % SPLIT * (K / 32 / SPLIT);
    const device uchar *p = (PAIR && sg >= SPLIT ? up : w) + size_t(mine) * (N / 32) * GROUP + tg.x * GROUP + first / 8 * BLOCK;
    // The lane's 8 runs of 4 weights: rows res + 8 i, from weight 4 k0 and from weight 16 + 4 k0 of a step.
    const uint res = ((lane >> 1) & 3) + 4 * (lane >> 4), k0 = (lane & 1) + 2 * ((lane >> 3) & 1);
    const device float *xm[M]; bool live[M];
#pragma unroll
    for (uint t = 0; t < M; t++) {
        const uint bits = t * 8 < 32 ? (lo >> (t * 8)) & 255 : (hi >> (t * 8 - 32)) & 255;
        live[t] = bits != 0;
        xm[t] = x + size_t(XDIV == 1 ? t * 8 + ctz(bits | 256) : t) * K + first * 32 + 4 * k0;
    }
    // a part may start inside a block: its scales are at the block's head
    const uint in = first % 8, at8 = GRID8 ? lane / 2 : lane;
    float4 v[M], d = 0;
#pragma unroll
    for (uint t = 0; t < M; t++) v[t] = 0;
    for (uint s = 0; s < K / 32 / SPLIT; s++) {
        if (s == 0 || (in + s) % 8 == 0) {
            const device half *ds = (const device half *)p + res;
            d = PART * float4(ds[0], ds[8], ds[16], ds[24]);
            p += 64 + (s == 0 ? in * STEP : 0);
        }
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
        const uint two = ((const device uint *)p)[res];
        const float4 by0 = d * float4(1 + 2 * ((uint4(two) >> uint4(0, 8, 16, 24)) & 15)), by1 = d * float4(1 + 2 * ((uint4(two) >> uint4(4, 12, 20, 28)) & 15));
#else
        const uint4 nib = uint4(p[res / 2], p[res / 2 + 4], p[res / 2 + 8], p[res / 2 + 12]) >> (4 * (res & 1));
        const float4 by0 = d * float4(1 + 2 * (nib & 15));
#endif
        float4 c[8];
#pragma unroll
        for (uint i = 0; i < 8; i++) {
            const uint at = uint(i < 4 ? q0[i] : q1[i - 4]) | (((h >> (HIGH * i)) & ((1 << HIGH) - 1)) << 8);
#if GRID8
            c[i] = float4(as_type<half4>(grid[at][lane & 1] ^ sgn[extract_bits(sb, 4 * i, 4)]));
#else
            c[i] = float4(as_type<half4>(grid[at] ^ sgn[extract_bits(sb, 4 * i, 4)]));
#endif
        }
#pragma unroll
        for (uint t = 0; t < M; t++) {
            if (!live[t]) continue;
            const float4 a = *(const device float4 *)(xm[t] + s * 32), b = *(const device float4 *)(xm[t] + s * 32 + 16);
            const float4 one = float4(dot(c[0], a), dot(c[1], a), dot(c[2], a), dot(c[3], a));
            const float4 other = float4(dot(c[4], b), dot(c[5], b), dot(c[6], b), dot(c[7], b));
#if SC16
            v[t] += by0 * one + by1 * other;
#else
            v[t] += by0 * (one + other);
#endif
        }
        p += STEP;
    }
    threadgroup float part[SPLIT * (1 + PAIR)][M][32];
    for (uint t = 0; t < M; t++) {
        float4 sum = v[t] + simd_shuffle_xor(v[t], 1);
        sum += simd_shuffle_xor(sum, 8);
        if (k0 == 0) for (uint i = 0; i < 4; i++) part[sg][t][res + 8 * i] = sum[i];
    }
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
