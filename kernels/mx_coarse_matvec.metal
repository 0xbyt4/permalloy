// out[M, N] = x[M, K] w^T for a weight at 2 bits (mx_coarse.h), M at most 8, off mx_coarse_x.metal's activations: a
// simdgroup a group of 32 rows. most[M, N / 32]: each group's largest result. To score a run of rows, bind w at the group it
// starts in.
// BIAS: a float a row of w, added to its results.
// Macros: K, N, M, OS (floats between rows of out), BIAS.
#include "mx_coarse.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

constexpr constant auto desc = matmul2d_descriptor(8, CS_ROWS, CS_K, false, true, false);
typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> Left;
typedef tensor<device int2b_format, dextents<int, 2>, tensor_inline> Right;

kernel void mx_coarse_matvec(const device uchar *w [[buffer(0)]], const device int8_t *x [[buffer(1)]], device float *out [[buffer(2)]],
                             device float *most [[buffer(3)]],
#if BIAS
                             const device float *bias [[buffer(4)]],
#endif
                             uint g [[threadgroup_position_in_grid]]) {
    matmul2d<desc, execution_simdgroup> op;
    typedef tensor<device int8_t, extents<int, CS_K, 8>, tensor_inline> L;
    typedef tensor<device int2b_format, extents<int, CS_K, CS_ROWS>, tensor_inline> R;
    auto r = op.get_destination_cooperative_tensor<L, R, int32_t>();
    // The lane's registers: rows n + 0..3 of the group (e 0 to 3) and n + 16..19 (e 8 to 11) by activation row m. The
    // others stand for no element.
    const auto cell = r.get_multidimensional_index(uint16_t(0));
    const uint n = cell[0], m = cell[1];
    const device float2 *scales = (const device float2 *)(x + 8 * K) + m * (K / CS_K);
    const device uchar *p = w + g * CS_GROUP;
    float4 v[2] = {0, 0};
    for (uint s = 0; s < K / CS_K; s++, p += CS_STEP) {
        Left a((device int8_t *)x + s * CS_K, dextents<int, 2>(CS_K, 8), array<int, 2>{1, K});
        Right b((typename Right::data_handle_type)(device uchar *)(p + CS_HEAD), dextents<int, 2>(CS_K, CS_ROWS));
        auto left = a.slice<CS_K, 8>(0, 0);
        auto right = b.slice<CS_K, CS_ROWS>(0, 0);
        op.run(left, right, r);
        const device half4 *scale = (const device half4 *)p + n / 4;
        const float2 by = scales[s];
        v[0] += float4(scale[0]) * (by.x * float4(int4(r[0], r[1], r[2], r[3])) + 0.5f * by.y);
        v[1] += float4(scale[4]) * (by.x * float4(int4(r[8], r[9], r[10], r[11])) + 0.5f * by.y);
    }
#if BIAS
    v[0] += *(const device packed_float4 *)(bias + g * CS_ROWS + n);
    v[1] += *(const device packed_float4 *)(bias + g * CS_ROWS + n + 16);
#endif
    float top = -INFINITY;
    for (uint j = 0; j < 2; j++) {
        const uint row = g * CS_ROWS + n + 16 * j;
#pragma unroll
        for (uint e = 0; e < 4; e++) {
            if (m >= M || row + e >= N) continue;
            out[size_t(m) * OS + row + e] = v[j][e];
            top = max(top, v[j][e]);
        }
    }
    // The four lanes of an activation row.
    top = max(top, simd_shuffle_xor(top, 1));
    top = max(top, simd_shuffle_xor(top, 8));
    if (m < M && n == 0) most[m * ((N + CS_ROWS - 1) / CS_ROWS) + g] = top;
}
