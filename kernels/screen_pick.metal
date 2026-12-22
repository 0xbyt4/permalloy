// The ids worth an exact score, from a coarse score of every id (src/model.zig `Screen`): for each row, the KEEP ids or
// fewer with the best coarse scores. They are cut at a step of a scale of BINS steps of 1/4 below the row's maximum: the
// lowest step with at most KEEP ids at or above it; where the first step alone holds more, its first KEEP ids, which one
// thread takes. An id under the scale has a chance of under 1e-6 of the best one's.
// Places left over repeat the first id. most[M, VOCAB / 32]: the largest score of every 32 ids, by which most ids are
// passed over unread. One threadgroup a row.
// Macros: VOCAB, KEEP.
#include "model.h"

#define BINS 64
#define SPAN 32
#define SPANS ((VOCAB + SPAN - 1) / SPAN)

kernel void screen_pick(const device float *coarse [[buffer(0)]], device uint *list [[buffer(1)]], const device float *most [[buffer(2)]],
                        uint3 at [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint3 group_size [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float part[64];
    threadgroup atomic_uint bins[BINS];
    threadgroup atomic_uint got;
    threadgroup uint least;
    threadgroup bool crowded;
    const uint threads = group_size.x;
    const device float *x = coarse + size_t(at.x) * VOCAB;
    const device float *spans = most + size_t(at.x) * SPANS;
    device uint *ids = list + size_t(at.x) * KEEP;
    float best = -INFINITY;
    for (uint i = tid; i < SPANS; i += threads) best = max(best, spans[i]);
    best = simd_max(best);
    if (lane == 0) part[sg] = best;
    for (uint b = tid; b < BINS; b += threads) atomic_store_explicit(&bins[b], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = -INFINITY;
    for (uint i = lane; i < sgs; i += 32) top = max(top, part[i]);
    top = simd_max(top);
    for (uint s = sg; s < SPANS; s += sgs) {
        const uint i = s * SPAN + lane;
        if ((top - spans[s]) * 4 >= BINS || i >= VOCAB) continue;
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
        least = max(b, 1u);
        crowded = b == 0;
        atomic_store_explicit(&got, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float under = least;
    if (crowded) {
        if (tid == 0) {
            uint held = 0;
            for (uint s = 0; s < SPANS && held < KEEP; s++) {
                if ((top - spans[s]) * 4 >= under) continue;
                for (uint i = s * SPAN; i < min(s * SPAN + SPAN, uint(VOCAB)) && held < KEEP; i++)
                    if ((top - x[i]) * 4 < under) ids[held++] = i;
            }
            atomic_store_explicit(&got, held, memory_order_relaxed);
        }
    } else for (uint s = sg; s < SPANS; s += sgs) {
        const uint i = s * SPAN + lane;
        if ((top - spans[s]) * 4 >= under || i >= VOCAB) continue;
        if ((top - x[i]) * 4 < under) ids[atomic_fetch_add_explicit(&got, 1, memory_order_relaxed)] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint n = atomic_load_explicit(&got, memory_order_relaxed);
    const uint first = n > 0 ? ids[0] : 0;
    for (uint i = n + tid; i < KEEP; i += threads) ids[i] = first;
}
