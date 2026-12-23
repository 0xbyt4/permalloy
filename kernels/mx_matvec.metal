// out[M, N] = act(x[M, K] w^T) on the matrix units (mx_walk.h), M at most 8: matvec.metal's outputs and buffers, off a
// packed weight. A threadgroup takes one group of NT weight rows, SPLIT simdgroups a part of K each: a weight of few
// long rows would otherwise make too few simdgroups for the GPU's cores. Their sums meet in threadgroup memory,
// where a lane of the first simdgroup finds every token of its output, as the activations below need.
// Macros: TY, K, NT, N, M, SPLIT, XS (floats between rows of x, default K), OS (of out, default N), and of matvec.metal
//   ACT    0 nothing, 1 the hyper-connection's low-rank output (HC, LOW), 8 GatedDeltaNet's conv (CH, TAPS, SLOTS, SLOT)
//   PAIR   w is a SwiGLU's gate and `up` its other half: out = silu(x w^T) * (x up^T)
#include "mx_walk.h"
#include "quant.h"
#include "model.h"

#ifndef XS
#define XS K
#endif
#ifndef OS
#define OS N
#endif

kernel void mx_matvec(const device uchar *w [[buffer(0)]], const device float *x [[buffer(1)]], device float *out [[buffer(2)]],
#if PAIR
                      const device uchar *up [[buffer(3)]],
#elif ACT == 8
                      const device float *cw [[buffer(3)]], device float *cs [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
#endif
                      GG_ARGS) {
    MX_STAGE
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x;
    constexpr uint steps = K / MX_KS / SPLIT;
    static_assert(steps % MX_AHEAD == 0, "a simdgroup walks whole runs of MX_AHEAD steps");
    const size_t off = size_t(g) * MX_GROUP;
#if PAIR
    const device uchar *wg = (sg < SPLIT ? w : up) + off;
#else
    const device uchar *wg = w + off;
#endif
    threadgroup float part[SPLIT * (1 + PAIR)][M][NT];
    const MxSums s = MX_WALK(wg, x, XS, M, sg % SPLIT * steps, steps, lane MX_LUT_PASS);
    if (s.m < M) {
        *(threadgroup float4 *)&part[sg][s.m][s.n] = s.v[0];
        if (NT == 32) *(threadgroup float4 *)&part[sg][s.m][s.n + 16] = s.v[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = g * NT + lane;
    if (sg != 0 || lane >= NT || row >= N) return;
#if ACT == 8
    float c[TAPS];
    if (row < CH) for (uint k = 0; k < TAPS - 1; k++) c[k] = cs[size_t(ctl->cur) * SLOT + row * (TAPS - 1) + k];
#endif
    for (uint m = 0; m < M; m++) {
        float v = 0;
        for (uint i = 0; i < SPLIT; i++) v += part[i][m][lane];
#if PAIR
        float u = 0;
        for (uint i = 0; i < SPLIT; i++) u += part[SPLIT + i][m][lane];
        v = silu(v) * u;
#elif ACT == 1
        v = row < LOW ? silu(v / HC) : 2.0f * sigmoid(v / HC);
#elif ACT == 8
        if (row < CH) {
            if (m >= ctl->n) break;
            c[TAPS - 1] = v;
            v = 0;
            for (uint k = 0; k < TAPS; k++) v += cw[row * TAPS + k] * c[k];
            v = silu(v);
            for (uint k = 0; k < TAPS - 1; k++) {
                c[k] = c[k + 1];
                cs[size_t(min(m, uint(SLOTS - 1))) * SLOT + row * (TAPS - 1) + k] = c[k];
            }
        }
#endif
        out[size_t(m) * OS + row] = v;
    }
}
