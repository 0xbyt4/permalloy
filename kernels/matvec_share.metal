// An MoE bank over the row family's M tokens, as matvec.metal's PICKS, with an expert's weights read once for two
// tokens that picked it: the instances of an expert's 1st, 3rd ... pick (in pick order) take the next one's row too,
// and those of the others return at once. A dot product adds up as the bank's own does (the same lanes, the same
// units in the same order), so a token's output does not depend on who shares its experts.
// Two rows, read from memory as each weight needs them: on an M5 Pro a third and fourth row gained nothing more, and
// neither did rows held in registers. Who shares is worked out on two words of bits: arrays of picks indexed at run
// time cost as much as the sharing gains.
// Macros: TY, K, N, M, RPT, COLS, XS, OS, PICKS, XDIV, PAIR as matvec.metal's; ACT 0, or 3: times the pick's routing
// weight. M * PICKS is at most two picks a lane.
#define GG_HALF_IQ3 1
#include "quant.h"
#include "model.h"

struct Pick {
    uint id;
    float weight;
};

#ifndef OS
#define OS N
#endif
#ifndef XS
#define XS K
#endif
#if PAIR
#define MV_ROW(j) ((mv_first + (j)) / 2)
#define MV_WEIGHT(j) ((j) & 1 ? mv_up : mv_w)
#else
#define MV_ROW(j) (mv_first + (j))
#define MV_WEIGHT(j) mv_w
#endif
// One unit against two activation rows wherever they lie.
struct GgDotTwo {
    const device float *x0, *x1;
    float4 s0, s1;
    void emit(uint i, float4 v) {
        s0 += v * float4(*(const device float4 *)(x0 + 4 * i));
        s1 += v * float4(*(const device float4 *)(x1 + 4 * i));
    }
};

// What a pick's dot product (and, of a pair, its other half's) leaves in out.
#if PAIR
#define SHARE_OUT(v, other, p) (silu(v) * (other))
#elif ACT == 3
#define SHARE_OUT(v, other, p) ((v) * pick[p].weight)
#else
#define SHARE_OUT(v, other, p) (v)
#endif

// The walk of a lane over the expert's units, as matvec.h has a lone pick's: by columns where that one is (COLS 1),
// else striped (COLS 2, a row of 16 units, puts the same units on the same lanes).
#if COLS == 1
#define SHARE_WALK \
    for (uint u = lane; u < mv_units; u += threads_per_simdgroup) \
        for (uint r = 0; r < RPT; r++)
#else
#define SHARE_WALK \
    for (uint i = lane, r = i / mv_units, u = i % mv_units; i < RPT * mv_units; i += threads_per_simdgroup, r = i / mv_units, u = i % mv_units)
#endif

kernel void matvec_share(const device uint8_t *w [[buffer(0)]], const device float *x [[buffer(1)]],
                         device float *out [[buffer(2)]],
#if PAIR
                         const device uint8_t *up [[buffer(3)]],
#endif
                         const device Pick *pick [[buffer(4)]],
                         GG_ARGS) {
    const uint z = threadgroup_position_in_grid.z;
    const uint lane = thread_index_in_simdgroup;
    const uint mine = pick[z].id;
    // The picks of this expert, a bit each: two a lane.
    const uint last = M * PICKS - 1;
    const uint lo = uint(static_cast<simd_vote::vote_t>(simd_ballot(lane <= last && pick[min(lane, last)].id == mine)));
    const uint hi = uint(static_cast<simd_vote::vote_t>(simd_ballot(lane + 32 <= last && pick[min(lane + 32, last)].id == mine)));
    const uint before = z < 32 ? popcount(lo & ((1u << z) - 1)) : popcount(lo) + popcount(hi & ((1u << (z - 32)) - 1));
    if (before & 1) return;
    const uint lo_after = z < 32 ? lo & ~((2u << z) - 1) : 0;
    const uint hi_after = z < 32 ? hi : hi & ~((2u << (z - 32)) - 1);
    const bool alone = (lo_after | hi_after) == 0;
    const uint next = lo_after != 0 ? ctz(lo_after) : 32 + ctz(hi_after);

    GG_STAGE
    const device uint8_t *bank_w = w + size_t(mine) * N * ROWB;
#if PAIR
    const device uint8_t *mv_up = up + size_t(mine) * N * ROWB;
#endif
    if (alone) {
        // The bank's own walk.
#define MV_ROWS 1
#define MV_W bank_w
#define MV_X (x + size_t(z / XDIV) * XS)
#include "matvec.h"
        if (lid != 0) return;
        for (uint r = 0; r < RPT; r += 1 + PAIR) {
            const uint row = MV_ROW(r);
            if (row >= N) break;
            out[size_t(z) * OS + row] = SHARE_OUT(sum[r][0], sum[r + PAIR][0], z);
        }
        return;
    }
    const uint mv_first = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * RPT;
    const uint mv_units = K / UNIT;
    const device uint8_t *mv_w = bank_w;
    const device float *x0 = x + size_t(z / XDIV) * XS;
    const device float *x1 = x + size_t(next / XDIV) * XS;
    float2 sum[RPT];
#pragma unroll
    for (uint r = 0; r < RPT; r++) sum[r] = 0;
    SHARE_WALK {
        if (MV_ROW(r) >= N) break;
        GgDotTwo o = {x0 + u * UNIT, x1 + u * UNIT, 0, 0};
        DEQ_AT(MV_WEIGHT(r), MV_ROW(r), u / UPB, u % UPB, o);
        sum[r] += float2(o.s0.x + o.s0.y + o.s0.z + o.s0.w, o.s1.x + o.s1.y + o.s1.z + o.s1.w);
    }
#pragma unroll
    for (uint r = 0; r < RPT; r++) sum[r] = simd_sum(sum[r]);
    if (lane != 0) return;
    for (uint r = 0; r < RPT; r += 1 + PAIR) {
        const uint row = MV_ROW(r);
        if (row >= N) break;
        out[size_t(z) * OS + row] = SHARE_OUT(sum[r].x, sum[r + PAIR].x, z);
        out[size_t(next) * OS + row] = SHARE_OUT(sum[r].y, sum[r + PAIR].y, next);
    }
}
