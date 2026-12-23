// An MoE bank of IQ3_S experts on the matrix units, packed at load (mx_bank_pack.metal) in the file's own bits: the
// instance of an expert's first pick reads it once and multiplies it with the row of every token that picked it. A lane
// looks its 32 weights of a step up in the codebook as halfs, straight into the matrix units' registers; a row's scale
// is applied to the step's sums. So a token more costs the lanes nothing and reads only the experts nobody else picked.
//
// The packed layout: an expert is its groups of 32 weight rows, a group its blocks of 256 weights. A block is the rows'
// 32 halfs, then 8 steps of 32 weights: the rows' 4-bit scales (16 bytes), and lane after lane its 8 runs of 4 weights:
// the low bytes of their codebook indices, their signs, their indices' ninth bits.
// The activations go in as halfs: a product is within 3e-4 of matvec.metal's (relative).
// Macros: K, N, M (at most 8), PICKS (8), PAIR (matvec.metal's), SPLIT (simdgroups that share K), XDIV (as matvec.metal's).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define TY 21
#include <metal_stdlib>
#include "quant.h"
using namespace mpp::tensor_ops;
struct Pick { uint id; float weight; };
#define STEP 432
#define BLOCK (64 + 8 * STEP)
#define GROUP (size_t(K / 256) * BLOCK)
constexpr constant auto D = matmul2d_descriptor(16, 32, 32, false, true, false);
typedef matmul2d<D, execution_simdgroup> Op;
typedef tensor<device half, extents<int, 32, 16>, tensor_inline> L;
typedef tensor<device half, extents<int, 32, 32>, tensor_inline> Q;
template <typename C> inline uint2 at_(thread const C &c, uint e) { const auto a = c.get_multidimensional_index(uint16_t(e)); return uint2(uint(a[0]), uint(a[1])); }
inline float silu_(float x) { return x / (1.0f + exp(-x)); }

kernel void mx_bank(const device uchar *w [[buffer(0)]], const device float *x [[buffer(1)]], device float *out [[buffer(2)]],
                  const device uchar *up [[buffer(3)]], const device Pick *pick [[buffer(4)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint z = tg.y, mine = pick[z].id, all = M * PICKS;
    // the pick of this expert in each row: a lane looks at two picks
    const uint p0 = lane < all ? lane : z, p1 = lane + 32 < all ? lane + 32 : z;
    const bool e0 = pick[p0].id == mine, e1 = pick[p1].id == mine;
    if (simd_min(min(e0 ? p0 : 255u, e1 ? p1 : 255u)) != z) return;
    const uint lo = uint(uint64_t(static_cast<simd_vote::vote_t>(simd_ballot(e0 && lane < all))));
    const uint hi = uint(uint64_t(static_cast<simd_vote::vote_t>(simd_ballot(e1 && lane + 32 < all))));
    threadgroup uint2 grid[512];
    threadgroup uint2 sgn[16];
    for (uint i = sg * 32 + lane; i < 512; i += sgs * 32) grid[i] = as_type<uint2>(half4(as_type<uchar4>(iq3s_grid[i])));
    if (sg == 0 && lane < 16) sgn[lane] = as_type<uint2>(select(ushort4(0), ushort4(0x8000), bool4(lane & 1, lane & 2, lane & 4, lane & 8)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Op op;
    auto r = op.get_destination_cooperative_tensor<L, Q, float>();
    auto a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto b = op.get_right_input_cooperative_tensor<half, half, float>();
    // Runs of 4: of the left operand (4 of them) and of the result.
#define RUNS 4
    const uint first = sg % SPLIT * (K / 32 / SPLIT);
    const device float *xm[RUNS]; bool live[RUNS]; uint rn[RUNS], rm[RUNS];
    for (uint i = 0; i < RUNS; i++) {
        const uint2 aat = at_(a, 4 * i), rat = at_(r, 4 * i);
        const uint am = aat.y;
        const uint abits = am * 8 < 32 ? (lo >> (am * 8)) & 255 : (hi >> (am * 8 - 32)) & 255;
        live[i] = am < M && abits != 0;
        xm[i] = x + size_t(XDIV == 1 ? am * 8 + ctz(abits | 256) : am) * K + first * 32 + aat.x;
        rn[i] = rat.x / 4; rm[i] = rat.y;
    }
    const device uchar *p = (PAIR && sg >= SPLIT ? up : w) + size_t(mine) * (N / 32) * GROUP + tg.x * GROUP + first / 8 * BLOCK;
    // a part may start inside a block: its scales are at the block's head
    const uint in = first % 8;
    float4 v[RUNS], d[RUNS];
    for (uint i = 0; i < RUNS; i++) v[i] = 0;
    for (uint s = 0; s < K / 32 / SPLIT; s++) {
        if (s == 0 || (in + s) % 8 == 0) { for (uint i = 0; i < RUNS; i++) d[i] = float4(((const device half4 *)p)[rn[i]]); p += 64 + (s == 0 ? in * STEP : 0); }
#pragma unroll
        for (uint i = 0; i < RUNS; i++) {
            float4 f = live[i] ? *(const device float4 *)(xm[i] + s * 32) : float4(0);
            const half4 h = half4(f);
#pragma unroll
            for (uint e = 0; e < 4; e++) a[4 * i + e] = h[e];
        }
        const uchar4 q0 = ((const device uchar4 *)(p + 16))[lane * 2], q1 = ((const device uchar4 *)(p + 16))[lane * 2 + 1];
        const uint sb = ((const device uint *)(p + 272))[lane];
        const uint h = ((const device uchar *)(p + 400))[lane];
#pragma unroll
        for (uint i = 0; i < 8; i++) {
            const uint at = uint(i < 4 ? q0[i] : q1[i - 4]) | ((h << (8 - i)) & 256);
            const half4 c = as_type<half4>(grid[at] ^ sgn[extract_bits(sb, 4 * i, 4)]);
#pragma unroll
            for (uint e = 0; e < 4; e++) b[4 * i + e] = c[e];
        }
        op.run(a, b, r);
#pragma unroll
        for (uint i = 0; i < RUNS; i++) {
            const uint nib = ((const device ushort *)p)[rn[i]];
            v[i] += d[i] * float4(1 + 2 * ((uint4(nib) >> uint4(0, 4, 8, 12)) & 15)) * float4(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
        }
        p += STEP;
    }
    threadgroup float part[SPLIT * (1 + PAIR)][M][32];
    for (uint i = 0; i < RUNS; i++) if (rm[i] < M) *(threadgroup float4 *)&part[sg][rm[i]][rn[i] * 4] = v[i];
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
