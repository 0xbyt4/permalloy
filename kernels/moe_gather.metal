// An MoE bank over a chunk on the matrix units: out[i] = act(x[i] w[expert of i]^T) for the (token, expert) pairs
// sorted by expert (moe_sort), x [pairs, K] halfs. An expert's run is cut into tiles of TR rows; threadgroup (g, t)
// is tile t times WR of the expert's weight rows. Each K step every thread decodes one 32-weight unit into `wt`,
// and each simdgroup multiplies its 32 rows of x by them, 32 weight rows at a time: the weights never leave
// threadgroup memory, and are decoded once per TR of an expert's rows. A tile's window of TR rows ends inside x
// (`a0`, the tile's rows from `shift` in it) where x has that many; rows outside the tile are not stored.
// Macros: TY, K, N, EXPERTS, TR (128), RUN (model.h), and ACT: 0 the sums as floats, in sorted order; 2 SwiGLU's second half
// times the pair's routing weight, silu(gate) * v * weight, as halfs in sorted order; 3 the sums as halfs at the
// pair's own row (`order`'s). PAIR: w is a gate bank and `up` its up bank, of one type, and a
// threadgroup's weight rows 32 outputs of each: ACT 2 without the gate rows ever leaving the registers.
// After mlx-serve's gather_nax kernels (src/sdk/quant/gguf/metal/kernels). Macro NK: no matrix units, simd_mm.h's
// tile instead. PACKED: the banks are as mx_bank_pack.metal leaves them, not the file's.
#define UNIT32 1
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "quant.h"
#if PACKED
#include "mx_bank.h"
#include "mx_bank_unit.h"
#endif
#include "model.h"
using namespace mpp::tensor_ops;

struct Pick {
    uint id;
    float weight;
};

// A K step, and a row of `wt`: the step's weights, then 8 halfs of padding that spread the rows over the banks.
#define KS (2 * UNIT)
#define WS (KS + 8)
// A threadgroup's weight rows, and the outputs of a bank they are.
#define WR 64
#define COLS (WR / (1 + PAIR))

kernel void moe_gather(const device half *x [[buffer(0)]], const device uint8_t *w [[buffer(1)]],
#if PAIR
                       device half *out [[buffer(2)]], const device uint8_t *up [[buffer(3)]],
#elif ACT == 2
                       device half *out [[buffer(2)]], const device float *gate [[buffer(3)]],
#elif ACT == 3
                       device half *out [[buffer(2)]],
#else
                       device float *out [[buffer(2)]],
#endif
                       const device Pick *pick [[buffer(4)]], const device uint *order [[buffer(5)]],
                       const device int *runs [[buffer(6)]], GG_ARGS) {
    GG_STAGE
    const uint tid = thread_index_in_threadgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int t = int(threadgroup_position_in_grid.y);
    const device int *offs = runs;
    const device int *tiles = runs + EXPERTS + 1;
    if (t >= tiles[EXPERTS]) return;
    int lo = 0, hi = EXPERTS - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tiles[mid] <= t) lo = mid; else hi = mid - 1;
    }
    const int m0 = offs[lo] + (t - tiles[lo]) * TR;
    const int live = min(TR, offs[lo + 1] - m0);
    const int a0 = max(0, min(m0, offs[EXPERTS] - TR));
    const int shift = m0 - a0;
    const uint n0 = threadgroup_position_in_grid.x * COLS;
#if PAIR
    const device uint8_t *we = (tid % WR < COLS ? w : up) + size_t(lo) * N * ROWB;
#else
    const device uint8_t *we = w + size_t(lo) * N * ROWB;
#endif
    // This thread's weight row and which unit of a step it decodes; its simdgroup's rows of the window.
    const uint wr = n0 + tid % COLS;
    const uint part = tid / WR;
#ifdef NK
#define MM_X(r) (x + size_t(m0 + (r)) * K)
#include "simd_mm.h"
    for (uint e = tid; e < uint(live) * COLS; e += 128) {
        const int r = int(e / COLS);
        const uint col = e % COLS;
        const float v = stg[r * WR + col];
        const uint pair = order[m0 + r];
        const size_t to = size_t(m0 + r) * N + n0 + col;
#if PAIR
        out[to] = half(stg[r * WR + COLS + col] * v * sigmoid(v) * pick[pair].weight);
#elif ACT == 2
        out[to] = half(v * silu(gate[to]) * pick[pair].weight);
#elif ACT == 3
        out[size_t(pair) * N + n0 + col] = half(v);
#else
        out[to] = v;
#endif
    }
#else
    constexpr int SG_ROWS = TR / 4;
    threadgroup half wt[WR * WS];
    const int r0 = max(SG_ROWS * sg, shift), r1 = min(SG_ROWS * sg + SG_ROWS, shift + live);
    constexpr auto desc = matmul2d_descriptor(SG_ROWS, 32, KS, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int, 2>, tensor_inline> A((device half *)x, dextents<int, 2>(K, max(TR, offs[EXPERTS])));
#define WEIGHTS(name, at) \
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> name##_(at, dextents<int, 2>(KS, 32), array<int, 2>{1, WS}); \
    auto name = name##_.slice<KS, 32>(0, 0);
    WEIGHTS(b00, wt) WEIGHTS(b01, wt + 32 * WS)
    auto ta0 = A.slice<KS, SG_ROWS>(0, a0);
    auto tb0 = b00;
    // The sums over the first 32 weight rows and over the others.
    auto c0 = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
    auto c1 = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
    for (uint16_t i = 0; i < c0.get_capacity(); i++) {
        c0[i] = 0.0f;
        c1[i] = 0.0f;
    }
    GgRow<half> o0 = {wt + (tid % WR) * WS + part * UNIT};
    for (uint u = 0; u < K / UNIT; u += 2) {
        DEQ_UNIT(we, wr, u + part, o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r0 < r1) {
            auto ta = A.slice<KS, SG_ROWS>(u * UNIT, a0 + SG_ROWS * sg);
            op.run(ta, b00, c0);
            op.run(ta, b01, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint g = 0; g < SG_ROWS / RUN; g++) {
        const auto at = c0.get_multidimensional_index(RUN * g);
        const int r = SG_ROWS * sg + int(at[1]);
        if (r < r0 || r >= r1) continue;
        const FR v0 = GETR(c0, g), v1 = GETR(c1, g);
        const uint pair = order[a0 + r];
        const size_t to = size_t(a0 + r) * N + n0 + uint(at[0]);
#if PAIR
        *(device HR *)(out + to) = HR(v1 * v0 * sigmoid(v0) * pick[pair].weight);
#elif ACT == 2
        const FR g0 = *(const device FR *)(gate + to), g1 = *(const device FR *)(gate + to + 32);
        *(device HR *)(out + to) = HR(v0 * g0 * sigmoid(g0) * pick[pair].weight);
        *(device HR *)(out + to + 32) = HR(v1 * g1 * sigmoid(g1) * pick[pair].weight);
#elif ACT == 3
        device HR *own = (device HR *)(out + size_t(pair) * N + n0 + uint(at[0]));
        own[0] = HR(v0);
        own[32 / RUN] = HR(v1);
#else
        *(device FR *)(out + to) = v0;
        *(device FR *)(out + to + 32) = v1;
#endif
    }
#endif
}
