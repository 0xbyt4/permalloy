// OPENMX_LAYERTAP (bench): the mean of STREAMS streams of DIM floats of the first ROWS rows of `from`, to float AT of
// `to`, a row behind the other. One float per thread.
#include <metal_stdlib>
using namespace metal;

kernel void tap_rows(const device float *from [[buffer(0)]], device float *to [[buffer(1)]],
                     uint3 t [[thread_position_in_grid]]) {
    if (t.x >= DIM || t.y >= ROWS) return;
    float v = 0;
    for (uint s = 0; s < STREAMS; s++) v += from[(size_t(t.y) * STREAMS + s) * DIM + t.x];
    to[AT + size_t(t.y) * DIM + t.x] = v / STREAMS;
}
