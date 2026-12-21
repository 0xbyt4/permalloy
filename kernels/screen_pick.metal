// The ids worth an exact score, from a coarse score of every id (src/model.zig `Screen`): for each row, the KEEP ids or
// fewer with the best coarse scores. They are cut at a step of a scale of BINS steps of 1/4 below the row's maximum: the
// lowest step with at most KEEP ids at or above it. Places left over repeat the first id. One threadgroup a row.
// Macros: VOCAB, KEEP.
#include "model.h"

#define BINS 96

kernel void screen_pick(const device float *coarse [[buffer(0)]], device uint *list [[buffer(1)]],
                        uint3 at [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint3 group_size [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float part[64];
    threadgroup atomic_uint bins[BINS];
    threadgroup atomic_uint got;
    threadgroup uint least;
    const uint threads = group_size.x;
    const device float *x = coarse + size_t(at.x) * VOCAB;
    device uint *ids = list + size_t(at.x) * KEEP;
    float best = -INFINITY;
    for (uint i = tid; i < VOCAB; i += threads) best = max(best, x[i]);
    best = simd_max(best);
    if (lane == 0) part[sg] = best;
    for (uint b = tid; b < BINS; b += threads) atomic_store_explicit(&bins[b], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = -INFINITY;
    for (uint i = lane; i < sgs; i += 32) top = max(top, part[i]);
    top = simd_max(top);
    for (uint i = tid; i < VOCAB; i += threads) {
        const float below = (top - x[i]) * 4;
        if (below < BINS) atomic_fetch_add_explicit(&bins[uint(below)], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint held = 0, b = 0;
        for (; b < BINS; b++) {
            held += atomic_load_explicit(&bins[b], memory_order_relaxed);
            if (held > KEEP) break;
        }
        least = b;
        atomic_store_explicit(&got, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < VOCAB; i += threads) {
        const float below = (top - x[i]) * 4;
        if (below < BINS && uint(below) < least) ids[atomic_fetch_add_explicit(&got, 1, memory_order_relaxed)] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint n = atomic_load_explicit(&got, memory_order_relaxed);
    const uint first = n > 0 ? ids[0] : 0;
    for (uint i = n + tid; i < KEEP; i += threads) ids[i] = first;
}
