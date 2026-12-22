// The exact scores of a row's listed ids over their coarse ones (kernels/screen_pick.metal). A row's exact scores have
// a buffer of their own, so that the matvecs that make them run side by side.
// Macros: VOCAB, KEEP, M (rows, at most 8).
#include "model.h"

#define ROW(i) const device float *fine##i [[buffer(2 + i)]]

kernel void screen_put(device float *logits [[buffer(0)]], const device uint *list [[buffer(1)]], ROW(0),
#if M > 1
                       ROW(1),
#endif
#if M > 2
                       ROW(2),
#endif
#if M > 3
                       ROW(3),
#endif
#if M > 4
                       ROW(4),
#endif
#if M > 5
                       ROW(5),
#endif
#if M > 6
                       ROW(6),
#endif
#if M > 7
                       ROW(7),
#endif
                       uint2 at [[thread_position_in_grid]]) {
    const device float *fine[M] = {
        fine0,
#if M > 1
        fine1,
#endif
#if M > 2
        fine2,
#endif
#if M > 3
        fine3,
#endif
#if M > 4
        fine4,
#endif
#if M > 5
        fine5,
#endif
#if M > 6
        fine6,
#endif
#if M > 7
        fine7,
#endif
    };
    const uint m = at.y;
    logits[size_t(m) * VOCAB + list[size_t(m) * KEEP + at.x]] = fine[m][at.x];
}
