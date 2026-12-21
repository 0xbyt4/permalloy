// OPENMX_LAYERDUMP (bench): a layer's values of the first ROWS rows, XS floats a row of `from`, to float AT of `to` with
// STRIDE floats between rows. One float per thread.
#include <metal_stdlib>
using namespace metal;

kernel void keep_rows(const device float *from [[buffer(0)]], device float *to [[buffer(1)]],
                      uint3 t [[thread_position_in_grid]]) {
    if (t.x >= XS || t.y >= ROWS) return;
    to[AT + size_t(t.y) * STRIDE + t.x] = from[size_t(t.y) * XS + t.x];
}
