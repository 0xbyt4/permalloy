// A wide round's last rows of streams, for its readout (src/model.zig `Program.wide`): rows ctl->n - R to ctl->n - 1
// of h, R the readout control block's n, into `to`. One float per thread. Macro: XS (floats a row).
#include "model.h"

kernel void last_rows(const device float *h [[buffer(0)]], device float *to [[buffer(1)]],
                      const device Ctl *ctl [[buffer(2)]], const device Ctl *out [[buffer(3)]],
                      uint3 t [[thread_position_in_grid]]) {
    if (t.x >= XS || t.y >= out->n) return;
    to[size_t(t.y) * XS + t.x] = h[size_t(ctl->n - out->n + t.y) * XS + t.x];
}
