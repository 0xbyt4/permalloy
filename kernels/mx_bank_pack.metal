// IQ3_S rows as mx_bank.metal reads them: a simdgroup packs a group of 32 rows, in the order in which the matrix units'
// right operand lies in its lanes' registers. Macros: K, N (rows in all, a multiple of 32).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define TY 21
#include "quant.h"
using namespace mpp::tensor_ops;
constexpr constant auto D = matmul2d_descriptor(16, 32, 32, false, true, false);

kernel void mx_bank_pack(const device uchar *w [[buffer(0)]], device uchar *out [[buffer(1)]], GG_ARGS) {
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (g * 32 >= N) return;
    matmul2d<D, execution_simdgroup> op;
    auto b = op.get_right_input_cooperative_tensor<half, int8_t, float>();
    const device uchar *rows = w + size_t(g) * 32 * ROWB;
    device uchar *p = out + size_t(g) * 32 * ROWB;
    for (uint block = 0; block < K / 256; block++) {
        const device uchar *mine = rows + size_t(lane) * ROWB + block * BB;
        ((device ushort *)p)[lane] = *(const device ushort *)mine;
        p += 64;
        for (uint s = 0; s < 8; s++) {
            const uint nib = (mine[106 + s / 2] >> (4 * (s & 1))) & 15;
            const uint beside = simd_shuffle_xor(nib, 1);
            if ((lane & 1) == 0) p[lane / 2] = uchar(nib | (beside << 4));
            uint2 low = 0;
            uint signs = 0, ninth = 0;
            for (uint i = 0; i < 8; i++) {
                const auto at = b.get_multidimensional_index(uint16_t(4 * i));
                const uint k = uint(at[0]) / 4;
                const device uchar *r = rows + size_t(at[1]) * ROWB + block * BB;
                low[i / 4] |= uint(r[2 + 8 * s + k]) << (8 * (i % 4));
                signs |= ((uint(r[74 + 4 * s + k / 2]) >> (4 * (k & 1))) & 15) << (4 * i);
                ninth |= ((uint(r[66 + s]) >> k) & 1) << i;
            }
            ((device uint2 *)(p + 16))[lane] = low;
            ((device uint *)(p + 272))[lane] = signs;
            p[400 + lane] = uchar(ninth);
            p += 432;
        }
    }
}
