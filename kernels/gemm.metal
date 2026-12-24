// out[rows, N] = act(a[rows, K] b[N, K]^T) on the matrix units of an M5: the chunk family's linear. `a` holds the
// rows as halfs and `b` the weight as halfs (dequant); the sums are f32. A threadgroup of SGS simdgroups owns TM
// rows by TN outputs and applies the activation to its sums in registers. Macros: K, N, TM, TN, SGS, HC, LOW, ACT
// as matvec.metal's, HOUT: out as halfs, and PER: rows a token. ACT from 4 on is the vision tower's: the sums plus
// the bias `aux[n]`, as they are (4), through GELU in its tanh form (5) or its exact one (6), or added to what
// `out` holds (7). BLOCK: 0, or the row tiles that go over the whole weight together: the grid's threadgroups, in the
// order x fastest, then take the tiles of BLOCK rows of them one weight column after another, so the weight streams from
// memory once per BLOCK row tiles, not once per row tile. Metal promises no order of threadgroups: only the speed
// rests on it, each threadgroup has a tile of its own either way.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "model.h"
using namespace mpp::tensor_ops;

#ifndef SK
#define SK 1
#endif

#ifndef BLOCK
#define BLOCK 0
#endif

#if HOUT && SK == 1
#define OT half
#else
#define OT float
#endif

// erf to 1.5e-7 (Abramowitz and Stegun 7.1.26).
inline float erf_(float x) {
    const float t = 1.0f / (1.0f + 0.3275911f * abs(x));
    const float y = 1.0f - ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
    return x < 0 ? -y : y;
}

kernel void gemm(const device half *a [[buffer(0)]], const device half *b [[buffer(1)]],
                 device OT *out [[buffer(2)]],
#if SK == 1 && (ACT == 2 || ACT >= 4)
                 const device float *aux [[buffer(3)]],
#endif
                 const device Ctl *ctl [[buffer(4)]],
#if BLOCK
                 uint3 groups [[threadgroups_per_grid]], uint3 place [[threadgroup_position_in_grid]]) {
    const uint first = place.y / BLOCK * BLOCK;
    const uint high = min(uint(BLOCK), groups.y - first);
    const uint nth = (place.y - first) * groups.x + place.x;
    const uint3 group = uint3(nth / high, first + nth % high, 0);
#else
                 uint3 group [[threadgroup_position_in_grid]]) {
#endif
    const int rows = int(ctl->n) * PER;
#if SK > 1
    constexpr int KSLICE = K / SK;
    constexpr auto desc = matmul2d_descriptor(TM, TN, KSLICE, false, true, true);
    const int k0 = int(group.z) * KSLICE;
#else
    constexpr auto desc = matmul2d_descriptor(TM, TN, int(dynamic_extent), false, true, true);
    const int k0 = 0;
#endif
    matmul2d<desc, execution_simdgroups<SGS>> op;
    tensor<device half, dextents<int, 2>, tensor_inline> A((device half *)a, dextents<int, 2>(K, rows));
    tensor<device half, dextents<int, 2>, tensor_inline> B((device half *)b, dextents<int, 2>(K, N));
    auto ta = A.slice(k0, int(group.y) * TM);
    auto tb = B.slice(k0, int(group.x) * TN);
    auto sums = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    op.run(ta, tb, sums);
#if SK > 1
    device float *dst = out + size_t(group.z) * size_t(rows) * N;
#endif
#if defined(RUN) && (N % RUN == 0) && (ACT <= 2)
    typedef vec<OT, RUN> OTR;
    _Pragma("clang loop unroll(full)")
    for (uint16_t g = 0; g < sums.get_capacity() / RUN; g++) {
        if (!sums.is_valid_element(RUN * g)) continue;
        const auto at = sums.get_multidimensional_index(RUN * g);
        const uint n = group.x * TN + uint(at[0]);
        const uint m = group.y * TM + uint(at[1]);
        if (n >= N || m >= uint(rows)) continue;
        const size_t o = size_t(m) * N + n;
        FR v = GETR(sums, g);
#if SK > 1
        *(device FR *)(dst + o) = v;
#else
#if ACT == 1
        const UR ns = n + RUN_IOTA;
        const FR scaled = v / float(HC);
        const FR sig = sigmoid(scaled);
        v = select(2.0f * sig, scaled * sig, ns < uint(LOW));
#elif ACT == 2
        const FR ax = *(const device FR *)(aux + o);
        v *= ax * sigmoid(ax);
#endif
        *(device OTR *)(out + o) = OTR(v);
#endif
    }
#else
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < sums.get_capacity(); i++) {
        if (!sums.is_valid_element(i)) continue;
        const auto at = sums.get_multidimensional_index(i);
        const uint n = group.x * TN + uint(at[0]);
        const uint m = group.y * TM + uint(at[1]);
        if (n >= N || m >= uint(rows)) continue;
        const size_t o = size_t(m) * N + n;
        float v = sums[i];
#if SK > 1
        dst[o] = v;
#else
#if ACT == 1
        v = n < LOW ? silu(v / HC) : 2.0f * sigmoid(v / HC);
#elif ACT == 2
        v *= silu(aux[o]);
#elif ACT >= 4
        v += aux[n];
#endif
#if ACT == 5
        v *= 0.5f + 0.5f * tanh(clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f));
#elif ACT == 6
        v *= 0.5f + 0.5f * erf_(v * 0.7071067812f);
#elif ACT == 7
        v += out[o];
#endif
        out[o] = OT(v);
#endif
    }
#endif
}
