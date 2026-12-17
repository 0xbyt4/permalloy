// A plain weight over a few rows on the matrix units, the operands straight from the lanes' registers:
// out[m] = x[m] w^T, x [8, K] halfs of which M (8 at most) rows count. A simdgroup takes 32 weight rows. The units
// hold a 16 x 16 fragment as a lane's rows (fm, fm + 8) by columns (fn .. fn + 3) (kernels/attn_tile.metal), so of
// the right operand [K 32, N 32] a lane has 8 values of K for 4 weight rows, and of the left [M 16, K 32] the same 8
// values of K for the row fm of x. A lane decodes one 32-weight unit of each of its 4 weight rows, the unit u + fn / 4
// of a step of 4, and keeps them; the step's 4 multiplies each take 8 of their values, with K permuted the same
// way on both sides (a multiply's column block fn is K 32 (u + fn / 4) + 8 j). Nothing goes through threadgroup
// memory and nothing waits on a barrier.
// A weight of few rows: SPLIT gives a threadgroup one set of 32 weight rows and each of its SGS simdgroups a part
// of K, their sums added at the end.
// Macros: TY, K, N, M, SGS, SPLIT, RP (the multiplies at reduced precision), OS.
#define UNIT32 1
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "quant.h"
#include "model.h"

#ifndef OS
#define OS N
#endif
#define UNROLL _Pragma("clang loop unroll(full)")

kernel void dense_reg(const device half *x [[buffer(0)]], const device uint8_t *w [[buffer(1)]],
                      device float *out [[buffer(2)]], GG_ARGS) {
    GG_STAGE
    const ushort lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
    const uint win = fn / 4;
#if SPLIT
    threadgroup float part[SGS * M * 32];
    const uint n0 = threadgroup_position_in_grid.x * 32;
    const uint u0 = sgi * (K / UNIT / SGS), u1 = u0 + K / UNIT / SGS;
#else
    const uint n0 = (threadgroup_position_in_grid.x * SGS + sgi) * 32;
    const uint u0 = 0, u1 = K / UNIT;
    if (n0 >= N) return;
#endif
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, RP != 0, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto a_ct = op.get_left_input_cooperative_tensor<half, half, float>();
    auto b_ct = op.get_right_input_cooperative_tensor<half, half, float>();
    auto sums = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a_ct)>, remove_addrspace_t<decltype(b_ct)>, float>();
    UNROLL for (short i = 0; i < 16; i++) sums[i] = 0.0f;
    const bool live = fm < M;
    const device half *xr = x + size_t(live ? fm : 0) * K;
    const uint wr = n0 + fm;
    for (uint u = u0; u < u1; u += 4) {
        GgKeep k0, k1, k2, k3;
        DEQ_UNIT(w, wr, u + win, k0);
        DEQ_UNIT(w, wr + 8, u + win, k1);
        DEQ_UNIT(w, wr + 16, u + win, k2);
        DEQ_UNIT(w, wr + 24, u + win, k3);
        UNROLL for (short j = 0; j < 4; j++) {
            vec<half, 8> xa = *(const device vec<half, 8> *)(xr + (u + win) * UNIT + 8 * j);
            if (!live) xa = vec<half, 8>(0.0h);
            UNROLL for (short i = 0; i < 4; i++) {
                a_ct[i] = xa[i];
                a_ct[4 + i] = 0.0h;
                a_ct[8 + i] = xa[4 + i];
                a_ct[12 + i] = 0.0h;
                b_ct[i] = k0.v[2 * j][i];
                b_ct[4 + i] = k1.v[2 * j][i];
                b_ct[8 + i] = k2.v[2 * j][i];
                b_ct[12 + i] = k3.v[2 * j][i];
                b_ct[16 + i] = k0.v[2 * j + 1][i];
                b_ct[20 + i] = k1.v[2 * j + 1][i];
                b_ct[24 + i] = k2.v[2 * j + 1][i];
                b_ct[28 + i] = k3.v[2 * j + 1][i];
            }
            op.run(a_ct, b_ct, sums);
        }
    }
    // This lane's sums: the row fm of x by the weight rows fn .. fn + 3 of each half of the 32.
#if SPLIT
    if (live) {
        UNROLL for (short c = 0; c < 2; c++) {
            UNROLL for (short i = 0; i < 4; i++) part[(sgi * M + fm) * 32 + 16 * c + fn + i] = sums[8 * c + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi != 0) return;
    for (uint m = 0; m < M; m++) {
        float v = 0.0f;
        for (uint g = 0; g < SGS; g++) v += part[(g * M + m) * 32 + lane];
        out[size_t(m) * OS + n0 + lane] = v;
    }
#else
    if (live) {
        UNROLL for (short c = 0; c < 2; c++) {
            UNROLL for (short i = 0; i < 4; i++) out[size_t(fm) * OS + n0 + 16 * c + fn + i] = sums[8 * c + i];
        }
    }
#endif
}
