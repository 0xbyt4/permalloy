// A plain weight over a few rows on the matrix units: out[m] = x[m] w^T, x [TM, K] halfs of which M rows count. A
// simdgroup takes 32 weight rows: each K step its lanes decode UPS 32-weight units each into the simdgroup's tile of
// threadgroup memory, and one matmul2d multiplies the step's slice of every row of x by them. The weights are
// decoded once whatever M is, and the rows cost the matrix units' time, not the lanes'. A multiply has a latency of
// about a microsecond whatever its size, and a simdgroup's steps run one after another: few, long steps.
// A weight of few rows would leave most of the GPU idle behind a few long simdgroups: SPLIT gives a threadgroup one
// set of 32 weight rows and each of its SGS simdgroups a part of K, their sums added at the end.
// A half keeps 11 bits of an activation, which the output head's logits show (KL 0.004 from the reference): with LO
// the rows M .. 2M - 1 of x are what the halfs left out (kernels/to_half.metal), and a row's two sums are added.
// Macros: TY, K, N, M, LO, TM (the rows a multiply takes, M << LO at least), SGS (simdgroups a threadgroup), SPLIT,
// UPS (units a step), RP (the multiply at reduced precision), OS. DBG (measurements): 1 no multiply, 2 no decode.
#define UNIT32 1
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "quant.h"
#include "model.h"
using namespace mpp::tensor_ops;

#ifndef OS
#define OS N
#endif
// A row of a tile: a step's weights, then 8 halfs of padding that spread the rows over the banks.
#define KS (UNIT * UPS)
#define WS (KS + 8)
// The rows a multiply fills, and whether their sums meet in threadgroup memory before they are written.
#define MM (M << LO)
#define PART (SPLIT || LO)

kernel void dense_tile(const device half *x [[buffer(0)]], const device uint8_t *w [[buffer(1)]],
                       device float *out [[buffer(2)]], GG_ARGS) {
    GG_STAGE
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    threadgroup half tiles[SGS * 32 * WS];
    threadgroup half *wt = tiles + sgi * 32 * WS;
#if PART
    threadgroup float part[SGS * MM * 32];
#endif
#if SPLIT
    const uint n0 = threadgroup_position_in_grid.x * 32;
    const uint u0 = sgi * (K / UNIT / SGS), u1 = u0 + K / UNIT / SGS;
#else
    const uint n0 = (threadgroup_position_in_grid.x * SGS + sgi) * 32;
    const uint u0 = 0, u1 = K / UNIT;
    if (n0 >= N) return;
#endif
    const uint wr = n0 + lane;
    constexpr auto desc = matmul2d_descriptor(TM, 32, KS, false, true, RP != 0, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int, 2>, tensor_inline> A((device half *)x, dextents<int, 2>(K, TM));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> B(wt, dextents<int, 2>(KS, 32), array<int, 2>{1, WS});
    auto tb = B.slice<KS, 32>(0, 0);
    auto ta0 = A.slice<KS, TM>(0, 0);
    auto sums = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    for (uint16_t i = 0; i < sums.get_capacity(); i++) sums[i] = 0.0f;
    for (uint u = u0; u < u1; u += UPS) {
#if DBG != 2
        if (wr < N) {
            for (uint j = 0; j < UPS; j++) {
                GgRow<half> o = {wt + lane * WS + j * UNIT};
                DEQ_UNIT(w, wr, u + j, o);
            }
        }
#endif
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto ta = A.slice<KS, TM>(u * UNIT, 0);
#if DBG != 1
        op.run(ta, tb, sums);
#endif
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < sums.get_capacity(); i++) {
        if (!sums.is_valid_element(i)) continue;
        const auto at = sums.get_multidimensional_index(i);
        const uint n = n0 + uint(at[0]);
        const uint m = uint(at[1]);
#if PART
        if (m < MM) part[(sgi * MM + m) * 32 + uint(at[0])] = sums[i];
#else
        if (n < N && m < M) out[size_t(m) * OS + n] = sums[i];
#endif
    }
#if PART
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi != 0 || wr >= N) return;
    for (uint m = 0; m < M; m++) {
        float v = 0.0f;
        for (uint g = 0; g < SGS; g++) {
            v += part[(g * MM + m) * 32 + lane];
#if LO
            v += part[(g * MM + M + m) * 32 + lane];
#endif
        }
        out[size_t(m) * OS + wr] = v;
    }
#endif
}
