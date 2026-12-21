// A layer's recurrent state as one whole: the base with the log's entries done to it (gdn_log.h), and the conv state of
// slot `cur`, into `out`, which may be a slot of the same buffer. One value head a threadgroup, the conv state the last.
// Macros: NK, NV, DK, LANES, LOG, SLOT, CONV (the conv state's floats).
#include <metal_stdlib>
using namespace metal;
#include "gdn_log.h"

#define VECS (DK / (4 * LANES))

struct Settle {
    uint base;
    uint cur;
    uint log_at;
    uint log_n;
};

kernel void gdn_settle(const device float *state [[buffer(0)]], const device float *updates [[buffer(1)]],
                       device float *out [[buffer(2)]], const device Settle *at [[buffer(3)]],
                       uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint t = group.x;
    if (t == NV) {
        const size_t conv = size_t(NV) * DK * DK;
        const device float4 *from = (const device float4 *)(state + size_t(at->cur) * SLOT + conv);
        device float4 *to = (device float4 *)(out + conv);
        for (uint i = tid; i < CONV / 4; i += DK * LANES) to[i] = from[i];
        return;
    }
    const uint j = tid / LANES;
    const uint p = tid % LANES;
    const size_t col = (size_t(t) * DK + j) * DK;
    const device float4 *from = (const device float4 *)(state + size_t(at->base) * SLOT + col);
    float4 sv[VECS];
    for (uint i = 0; i < VECS; i++) sv[i] = from[i * LANES + p];
    log_apply<VECS, LANES>(sv, updates, at->log_at, at->log_n, t, j, p);
    device float4 *to = (device float4 *)(out + col);
    for (uint i = 0; i < VECS; i++) to[i * LANES + p] = sv[i];
}
