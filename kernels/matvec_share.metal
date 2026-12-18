// An MoE bank over the row family's M tokens, as matvec.metal's PICKS, with an expert's weights read once for every
// token that picked it: the instance of an expert's first pick (in pick order) takes the other tokens' rows too,
// and theirs return at once. A dot product adds up as the bank's own does (the same lanes, the same units in the
// same order), so a token's output does not depend on who shares its experts.
// Macros: TY, K, N, M, RPT, COLS, XS, OS, PICKS, XDIV, PAIR as matvec.metal's; ACT 0, or 3: times the pick's routing
// weight. M * PICKS is at most two picks a lane.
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
#define NO_PICK 255u

// One unit against ROWS activation rows wherever they lie: `at` is each row's floats past `x`.
template <uint ROWS>
struct GgDotAt {
    const device float *x;
    uint at[ROWS];
    float4 acc[ROWS];
    void emit(uint i, float4 v) {
        for (uint m = 0; m < ROWS; m++) acc[m] += v * float4(*(const device float4 *)(x + at[m] + 4 * i));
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

// The expert's rows against the R tokens that picked it.
#define SHARE_ROWS(R) { \
    float sum[RPT][R] = {{0}}; \
    SHARE_WALK { \
        if (MV_ROW(r) >= N) break; \
        GgDotAt<R> o; \
        o.x = x + u * UNIT; \
        for (uint m = 0; m < R; m++) { \
            o.at[m] = (who[m] / XDIV) * XS; \
            o.acc[m] = 0; \
        } \
        DEQ_AT(MV_WEIGHT(r), MV_ROW(r), u / UPB, u % UPB, o); \
        for (uint m = 0; m < R; m++) sum[r][m] += o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w; \
    } \
    for (uint r = 0; r < RPT; r++) { \
        for (uint m = 0; m < R; m++) sum[r][m] = simd_sum(sum[r][m]); \
    } \
    if (lane != 0) return; \
    for (uint r = 0; r < RPT; r += 1 + PAIR) { \
        const uint row = MV_ROW(r); \
        if (row >= N) break; \
        for (uint m = 0; m < R; m++) out[size_t(who[m]) * OS + row] = SHARE_OUT(sum[r][m], sum[r + PAIR][m], who[m]); \
    } \
    return; \
}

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
    // Every pick of the forward, two a lane: where this expert's are. A lane past the last looks at z again.
    const uint p0 = lane < M * PICKS ? lane : z;
    const uint p1 = lane + 32 < M * PICKS ? lane + 32 : z;
    const uint h0 = pick[p0].id == mine ? p0 : NO_PICK;
    const uint h1 = pick[p1].id == mine ? p1 : NO_PICK;
    if (simd_min(min(h0, h1)) != z) return;
    // Its pick of each token, then the tokens that have one first.
    uint who[M];
    for (uint t = 0; t < M; t++) {
        const uint lo = t * PICKS;
        who[t] = simd_min(min(h0 - lo < PICKS ? h0 : NO_PICK, h1 - lo < PICKS ? h1 : NO_PICK));
    }
    for (uint i = 0; i + 1 < M; i++) {
        for (uint j = 0; j + 1 < M - i; j++) {
            const uint a = min(who[j], who[j + 1]);
            const uint b = max(who[j], who[j + 1]);
            who[j] = a;
            who[j + 1] = b;
        }
    }
    uint rows = 0;
    for (uint t = 0; t < M; t++) rows += who[t] != NO_PICK ? 1 : 0;

    GG_STAGE
    const device uint8_t *bank_w = w + size_t(mine) * N * ROWB;
#if PAIR
    const device uint8_t *mv_up = up + size_t(mine) * N * ROWB;
#endif
    if (rows == 1) {
        // Alone in its expert: the bank's own walk.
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
    if (rows == 2) SHARE_ROWS(2)
#if M >= 3
    if (rows == 3) SHARE_ROWS(3)
#endif
#if M >= 4
    if (rows == 4) SHARE_ROWS(4)
#endif
#if M >= 5
    if (rows == 5) SHARE_ROWS(5)
#endif
#if M >= 6
    if (rows == 6) SHARE_ROWS(6)
#endif
#if M >= 7
    if (rows == 7) SHARE_ROWS(7)
#endif
#if M >= 8
    if (rows == 8) SHARE_ROWS(8)
#endif
}
