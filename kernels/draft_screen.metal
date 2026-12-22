// The places of the MTP head's shortlist worth an exact score, from a coarse score of each (src/model.zig `HeadScreen`):
// the KEEP best or fewer, cut at a step of a scale of BINS steps of 1/8 below the maximum: the lowest step with at most
// KEEP places at or above it. Where the first step alone holds more, its first KEEP places: one thread takes them, so
// that the draft does not hang on which thread is first. None where the largest score is not a finite number. One
// threadgroup.
// The coarse scores: ids 0 to BELOW, then GROUP ids from START on, of which those from SPECIAL on count, then the SEEN
// ids of `far`, 0 where there is none. most: the largest score of every 32 of the first BELOW, by which most of those
// are passed over unread.
// LISTED: the first BELOW places stand for the ids of `own`, not for the ids 0 to BELOW.
// Macros: BELOW (a multiple of 32), START, SPECIAL, GROUP, SEEN, KEEP, LISTED (else 0).
#include "model.h"

#define BINS 96
#define OWN (BELOW + GROUP)
#define PLACES (OWN + SEEN)
#define SPANS (BELOW / 32)
#if LISTED
#define ID(i) own[i]
#else
#define ID(i) (i)
#endif

struct Kept {
    uint n;
    uint ids[KEEP];     // past `n`: the first again
    uint places[KEEP];  // in the shortlist: BELOW ids, the specials, `far`
};

kernel void draft_screen(const device float *coarse [[buffer(0)]], const device uint *far [[buffer(1)]],
                         device Kept &out [[buffer(2)]], const device float *most [[buffer(3)]],
#if LISTED
                         const device uint *own [[buffer(4)]],
#endif
                         uint tid [[thread_index_in_threadgroup]], uint3 group_size [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float part[32];
    threadgroup atomic_uint bins[BINS];
    threadgroup atomic_uint got;
    threadgroup uint least;
    threadgroup bool crowded;
    const uint threads = group_size.x;
    float best = -INFINITY;
    for (uint i = tid; i < SPANS; i += threads) best = max(best, most[i]);
    // This thread's places past the first BELOW, and whether a place stands for an id.
#define REST(i) for (uint i = BELOW + SPECIAL - START + tid; i < PLACES; i += threads) if (i < OWN || far[i - OWN] != 0)
    REST(i) best = max(best, coarse[i]);
    best = simd_max(best);
    if (lane == 0) part[sg] = best;
    for (uint b = tid; b < BINS; b += threads) atomic_store_explicit(&bins[b], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float top = simd_max(lane < sgs ? part[lane] : -INFINITY);
#define STEP(v) ((top - (v)) * 8)
    for (uint s = sg; s < SPANS; s += sgs) {
        if (STEP(most[s]) >= BINS) continue;
        const float below = STEP(coarse[s * 32 + lane]);
        if (below < BINS) atomic_fetch_add_explicit(&bins[uint(below)], 1, memory_order_relaxed);
    }
    REST(i) if (STEP(coarse[i]) < BINS) atomic_fetch_add_explicit(&bins[uint(STEP(coarse[i]))], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint held = 0, b = 0;
        for (; b < BINS; b++) {
            held += atomic_load_explicit(&bins[b], memory_order_relaxed);
            if (held > KEEP) break;
        }
        least = max(b, 1u);
        crowded = b == 0;
        atomic_store_explicit(&got, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define TAKE(i, id, place) if (STEP(coarse[i]) < least) { \
        const uint at = atomic_fetch_add_explicit(&got, 1, memory_order_relaxed); \
        if (at < KEEP) { out.ids[at] = id; out.places[at] = place; } \
    }
#define TAKE_REST(i) TAKE(i, i < OWN ? START + i - BELOW : far[i - OWN], i - (SPECIAL - START))
    if (crowded) {
        if (tid == 0) {
            uint held = 0;
            for (uint s = 0; s < SPANS && held < KEEP; s++) {
                if (STEP(most[s]) >= 1) continue;
                for (uint i = s * 32; i < s * 32 + 32; i++) TAKE(i, ID(i), i)
                held = atomic_load_explicit(&got, memory_order_relaxed);
            }
            for (uint i = BELOW + SPECIAL - START; i < PLACES; i++) if (i < OWN || far[i - OWN] != 0) TAKE_REST(i)
        }
    } else {
        for (uint s = sg; s < SPANS; s += sgs) {
            if (STEP(most[s]) >= least) continue;
            const uint i = s * 32 + lane;
            TAKE(i, ID(i), i)
        }
        REST(i) TAKE_REST(i)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint n = min(atomic_load_explicit(&got, memory_order_relaxed), uint(KEEP));
    if (tid == 0) out.n = n;
    const uint first = out.ids[0];
    for (uint i = n + tid; i < KEEP; i += threads) out.ids[i] = first;
}
