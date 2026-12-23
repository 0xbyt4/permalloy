// A draft of the MTP head, drawn on the GPU from its shortlist's logits, so that the next pass can follow without the
// host: the best `Pick.keep` places, the sampler's stages over them (src/sample.zig `Sampler.cut` and `dist`), a draw
// from what they leave, which is reported whole (`Drawn`: speculative sampling is exact for any distribution, as
// long as the draft was drawn from the one it is checked against). Then the next pass's token row, and its
// dispatches' grids: those of `plan`, or none where the run of drafts ends here. One threadgroup.
// The best are found without a round for each: the places within a window below the maximum, the narrowest that holds
// `keep` of them, are gathered, and each counts those ahead of it. A window with over ROOM places (a flat row) gives
// way to a narrower one: then fewer than `keep` may be found, which is still a distribution to draw from. Equal logits
// stand by their ids, not by their places, which draft_screen fills in no order.
// Where the largest logit is not a finite number there is nothing to draw: `Drawn.n` is 0 and the run ends.
// KEEP (else 0): the logits are the exact ones of the places kernels/draft_screen.metal kept, at most KEEP.
// Macros: DIM (the embedding's halfwords a token), STEPS (a pass's dispatches), CANDS (`Drawn`'s room).
#include "model.h"

#define ROOM 1024
#define WINDOWS 12
constant float windows[WINDOWS] = {0.5f, 1, 2, 3, 4, 6, 8, 10, 13, 17, 25, 60};

struct Pick {
    // Logits to choose from: `below` ids from 0 on, `specials` from `special_from` on, then the listed ones (`far`).
    uint places;
    uint below;
    uint special_from;
    uint specials;
    uint keep;
    uint last;     // no pass follows
    uint stages;   // four of 4 bits, the first lowest: 0 none, 1 top_k, 2 top_p, 3 min_p, 4 temperature
    uint top_k;
    float top_p;
    float min_p;
    float temperature;
    float chain;   // the run ends once the product of its drafts' chances is under this
    float u;       // the draw, in [0, 1)
    float least;   // no row for a draft if the run's product times the best candidate's chance is under this
};

struct Drawn {
    uint id;
    uint n;
    uint more;     // a pass follows
    float run;     // the product of the drafts' chances so far
    uint kept;     // the draft goes into the forward
    uint wide;     // the candidates listed: the `n` it was drawn from, then those that the sampler cut off
    uint ids[CANDS];
    float p[CANDS]; // of the first `n` a share of 1, of the others on the same scale
};

#if KEEP
struct Kept {
    uint n;
    uint ids[KEEP];
    uint places[KEEP];
};
#define PLACES screened.n
#define ID(q) screened.ids[q]
#else
#define PLACES o.places
#define ID(q) ((q) < o.below ? (q) : (q) < o.below + o.specials ? o.special_from + (q) - o.below : far[(q) - o.below - o.specials])
#endif

kernel void draft_pick(const device float *logits [[buffer(0)]], const device uint *far [[buffer(1)]],
                       const device Pick &o [[buffer(2)]], device Drawn &out [[buffer(3)]],
                       const device Drawn &before [[buffer(4)]], const device ushort *embd [[buffer(5)]],
                       const device ushort *far_embd [[buffer(6)]], device ushort *row [[buffer(7)]],
                       const device uint *plan [[buffer(8)]], device uint *grids [[buffer(9)]],
#if KEEP
                       const device Kept &screened [[buffer(10)]],
#endif
                       uint tid [[thread_index_in_threadgroup]],
                       uint3 group_size [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint threads = group_size.x;
    const uint places = PLACES;
    threadgroup float part_v[32];
    threadgroup uint part_n[32 * WINDOWS];
    threadgroup float got_v[ROOM];
    threadgroup uint got_i[ROOM];
    threadgroup atomic_uint got;
    threadgroup float list[CANDS];
    threadgroup uint place[CANDS];
    threadgroup uint chosen;
    threadgroup uint more;
    float mine = -INFINITY;
    for (uint i = tid; i < places; i += threads) mine = max(mine, logits[i]);
    mine = simd_max(mine);
    if (tid == 0) atomic_store_explicit(&got, 0, memory_order_relaxed);
    if (lane == 0) part_v[sg] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float top = simd_max(lane < sgs ? part_v[lane] : -INFINITY);
    uint within[WINDOWS] = {};
    for (uint i = tid; i < places; i += threads)
        for (uint w = 0; w < WINDOWS; w++) within[w] += logits[i] >= top - windows[w];
    for (uint w = 0; w < WINDOWS; w++) {
        const uint c = simd_sum(within[w]);
        if (lane == 0) part_n[sg * WINDOWS + w] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint keep = isfinite(top) ? min(min(o.keep, uint(CANDS)), places) : 0;
    uint window = 0;
    for (uint w = 0; w < WINDOWS; w++) {
        const uint c = simd_sum(lane < sgs ? part_n[lane * WINDOWS + w] : 0);
        if (c > ROOM) break;
        window = w;
        if (c >= keep) break;
    }
    const float least = top - windows[window];
    for (uint i = tid; i < places; i += threads) {
        if (!(logits[i] >= least)) continue;
        const uint at = atomic_fetch_add_explicit(&got, 1, memory_order_relaxed);
        if (at < ROOM) { got_v[at] = logits[i]; got_i[at] = i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = min(atomic_load_explicit(&got, memory_order_relaxed), uint(ROOM));
    const uint n = min(count, keep);
    for (uint c = tid; c < count; c += threads) {
        // Best first, the lower id on a tie.
        uint ahead = 0;
        for (uint j = 0; j < count; j++) ahead += got_v[j] > got_v[c] || (got_v[j] == got_v[c] && ID(got_i[j]) < ID(got_i[c]));
        if (ahead < n) { list[ahead] = got_v[c]; place[ahead] = got_i[c]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && n == 0) {
        out.id = 0;
        out.n = 0;
        out.wide = 0;
        out.p[0] = 0;
        out.run = 0;
        out.kept = 0;
        out.more = more = 0;
        chosen = 0;
    } else if (tid == 0) {
        float t = 1;
        uint kept = n;
        for (uint s = 0; s < 4; s++) {
            const uint stage = (o.stages >> (4 * s)) & 15;
            if (stage == 1) {
                if (o.top_k > 0) kept = min(kept, o.top_k);
            } else if (stage == 2 && o.top_p < 1) {
                float total = 0, mass = 0;
                for (uint i = 0; i < kept; i++) total += exp((list[i] - list[0]) / t);
                uint k = 0;
                while (k < kept && mass < o.top_p * total) { mass += exp((list[k] - list[0]) / t); k++; }
                kept = max(k, 1u);
            } else if (stage == 3 && o.min_p > 0) {
                const float floor_ = list[0] / t + log(o.min_p);
                uint k = 1;
                while (k < kept && list[k] / t >= floor_) k++;
                kept = k;
            } else if (stage == 4) t = o.temperature;
        }
        float total = 0;
        for (uint i = 0; i < kept; i++) total += exp((list[i] - list[0]) / t);
        float left = o.u;
        uint won = 0;
        bool done = false;
        float chance = 0;
        for (uint i = 0; i < kept; i++) {
            const float p = exp((list[i] - list[0]) / t) / total;
            const uint q = place[i];
            out.ids[i] = ID(q);
            out.p[i] = p;
            if (done || p <= 0) continue;
            won = i;
            chance = p;
            left -= p;
            done = left < 0;
        }
        const float run = before.run * chance;
        for (uint i = kept; i < n; i++) {
            out.ids[i] = ID(place[i]);
            out.p[i] = exp((list[i] - list[0]) / t) / total;
        }
        out.n = kept;
        out.wide = n;
        out.id = out.ids[won];
        out.run = run;
        // By the distribution alone, not by the draft drawn from it: so the sampling stays exact.
        const bool worth = before.run * out.p[0] >= o.least;
        out.kept = worth;
        more = worth && !o.last && run >= o.chain;
        out.more = more;
#if KEEP
        chosen = screened.places[place[won]];
#else
        chosen = place[won];
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint own = o.below + o.specials;
    const device ushort *from = chosen < own ? embd + size_t(chosen) * DIM : far_embd + size_t(chosen - own) * DIM;
    for (uint i = tid; i < DIM; i += threads) row[i] = from[i];
    for (uint i = tid; i < 3 * STEPS; i += threads) grids[i] = more ? plan[i] : 0;
}
