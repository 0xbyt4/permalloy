// What the trunk's own kernels share: the per-step control block the host fills, and the activations.
#include <metal_stdlib>
using namespace metal;

#define MAX_ROWS 8192
#define ROPE_PAIRS 32
#define EPS 1e-6f

// One forward's inputs (src/model.zig `Ctl`): `n` of the program's rows are real tokens, the first of them at
// sequence position `pos`. Kernels that advance state (conv, recurrent, KV, n-gram history) stop at row n.
// MAX_ROWS is the chunk family's: the most tokens a forward takes.
struct Ctl {
    uint pos;
    uint n;
    // The chunk family also leaves the recurrent state as it stood ahead of row `keep` (a cache mark inside the
    // forward): n for nowhere.
    uint keep;
    // The slot of the recurrent state the forward starts from. A state has SLOTS of them, so a forward can be cut
    // back to its first rows: it leaves the state after row m in slot min(m, SLOTS - 1).
    uint cur;
    // PERMALLOY_GDN_LAZY (kernels/gdn_log.h): the slot of GatedDeltaNet's base state, the log's entries to do to it first,
    // and whether the base then takes them.
    uint base;
    uint log_at;
    uint log_n;
    uint log_flush;
    uint ids[MAX_ROWS];
    // Rope angles of each row's position, and of the first position of the QSA block a row completes.
    float cos[MAX_ROWS][ROPE_PAIRS];
    float sin[MAX_ROWS][ROPE_PAIRS];
    float block_cos[MAX_ROWS][ROPE_PAIRS];
    float block_sin[MAX_ROWS][ROPE_PAIRS];
};

#ifdef RUN
// A lane's elements of a cooperative tensor come in runs, consecutive columns of one row of the tile: RUN of them,
// 4 on the matrix units of an M5 and 2 where simdgroup matrices multiply (M1 to M4). FR and HR hold a run, GETR
// and SETR move run g of tensor T.
typedef vec<float, RUN> FR;
typedef vec<half, RUN> HR;
typedef vec<uint, RUN> UR;
#if RUN == 4
#define GETR(T, g) float4(T[4 * (g)], T[4 * (g) + 1], T[4 * (g) + 2], T[4 * (g) + 3])
#define RUN_IOTA uint4(0, 1, 2, 3)
#else
#define GETR(T, g) float2(T[2 * (g)], T[2 * (g) + 1])
#define RUN_IOTA uint2(0, 1)
#endif
#define SETR(T, g, v) { const FR v_ = (v); for (uint e_ = 0; e_ < RUN; e_++) T[RUN * (g) + e_] = v_[e_]; }
#endif

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float2 sigmoid(float2 x) { return 1.0f / (1.0f + exp(-x)); }
inline float4 sigmoid(float4 x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }

// The sum of `v` over the threadgroup, the same in every thread: `part` is a threadgroup float per simdgroup.
inline float group_sum(float v, threadgroup float *part, uint lane, uint sg, uint sgs) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint g = 0; g < sgs; g++) total += part[g];
    return total;
}

#ifdef ROPE
// Rope: dims (i, i + ROPE / 2) of a vector's first ROPE rotate by angle i. `v` is dim d, `other` its partner.
#define ROPE_PARTNER(d) ((d) >= ROPE / 2 ? (d) - ROPE / 2 : (d) + ROPE / 2)
inline float rope(float v, float other, uint d, const device float *c, const device float *s) {
    const uint i = d % (ROPE / 2);
    return d >= ROPE / 2 ? v * c[i] + other * s[i] : v * c[i] - other * s[i];
}
#endif

#ifdef BUDGET
// The keys a row attends, in the order the attention kernels walk them. A query sees every earlier token while they
// make up at most BUDGET / RATIO whole blocks of RATIO; past that, QSA's pick of that many blocks (`sel`, from
// qsa_select) and the tokens of the unfinished block.
struct Visible {
    uint blocks;
    uint picked;
    uint count;
    const device uint *sel;
    uint token(uint i) const {
        if (picked == blocks) return i;
        return i < picked * RATIO ? sel[i / RATIO] * RATIO + i % RATIO : blocks * RATIO + i - picked * RATIO;
    }
};

inline Visible visible(const device Ctl *ctl, uint m, const device uint *sel) {
    const uint seen = ctl->pos + m + 1;
    Visible v;
    v.blocks = seen / RATIO;
    v.picked = min(v.blocks, uint(BUDGET / RATIO));
    v.count = v.picked * RATIO + seen - v.blocks * RATIO;
    v.sel = sel + m * (BUDGET / RATIO);
    return v;
}
#endif
