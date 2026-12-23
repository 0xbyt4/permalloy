// An MoE bank's IQ rows (TY: iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s) as mx_bank.metal reads them: a simdgroup packs a group of 32 rows, in the order in which the matrix units'
// right operand lies in its lanes' registers. Macros: TY, K, N (rows in all, a multiple of 32).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define GG_NO_STAGE
#include "quant.h"
#include "mx_bank.h"
using namespace mpp::tensor_ops;
constexpr constant auto D = matmul2d_descriptor(16, 32, 32, false, true, false);

// The seven signs a block holds of 8 weights, and the eighth, which makes their number even.
inline uint evened(uint s) { return s | ((popcount(s) & 1) << 7); }
inline uint u16(const device uchar *b) { return uint(b[0]) | (uint(b[1]) << 8); }
inline uint u32(const device uchar *b) { return u16(b) | (u16(b + 2) << 16); }

// Run k (4 weights) of step s in the block at b: its codebook index, its 4 signs, its 4-bit scale.
struct Run { uint at, signs, nib; };
inline Run run_of(const device uchar *b, uint s, uint k) {
    const uint l = k / 2, half_ = 4 * (k & 1);
#if TY == 21
    return { b[2 + 8 * s + k] | (((uint(b[66 + s]) >> k) & 1) << 8), (uint(b[74 + 4 * s + l]) >> half_) & 15, (uint(b[106 + s / 2]) >> (4 * (s & 1))) & 15 };
#elif TY == 22
    return { b[2 + 4 * s + l] | (((uint(b[66 + s]) >> (2 * l)) & 3) << 8), (uint(b[34 + 4 * s + l]) >> half_) & 15, (uint(b[74 + s]) >> (4 * (l / 2))) & 15 };
#elif TY == 17
    const uint q = u16(b + 2 + 8 * s + 2 * l);
    return { q & 511, (evened(q >> 9) >> half_) & 15, (uint(b[66 + s]) >> (4 * (l / 2))) & 15 };
#elif TY == 16
    const uint aux = u32(b + 6 + 8 * s);
    return { b[2 + 8 * s + l], (evened((aux >> (7 * l)) & 127) >> half_) & 15, aux >> 28 };
#else
    const uint aux = u32(b + 66 + 4 * s);
    return { b[2 + 8 * s + k], (evened((aux >> (7 * l)) & 127) >> half_) & 15, aux >> 28 };
#endif
}

kernel void mx_bank_pack(const device uchar *w [[buffer(0)]], device uchar *out [[buffer(1)]], GG_ARGS) {
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (g * 32 >= N) return;
    matmul2d<D, execution_simdgroup> op;
    auto b = op.get_right_input_cooperative_tensor<half, int8_t, float>();
    const device uchar *rows = w + size_t(g) * 32 * ROWB;
    device uchar *p = out + size_t(g) * GROUP;
    for (uint block = 0; block < K / 256; block++) {
        const device uchar *mine = rows + size_t(lane) * ROWB + block * BB;
        ((device ushort *)p)[lane] = *(const device ushort *)mine;
        p += 64;
        for (uint s = 0; s < 8; s++) {
#if SC16
            // a word for the 4 rows 8 apart, a byte a row: weights 0-15's scale, then 16-31's
            const uint two = run_of(mine, s, 0).nib | (run_of(mine, s, 4).nib << 4);
            p[(lane & 7) * 4 + lane / 8] = uchar(two);
#else
            const uint nib = run_of(mine, s, 0).nib;
            const uint beside = simd_shuffle_xor(nib, 1);
            if ((lane & 1) == 0) p[lane / 2] = uchar(nib | (beside << 4));
#endif
            uint2 low = 0;
            uint signs = 0, high = 0;
            for (uint i = 0; i < 8; i++) {
                const auto at = b.get_multidimensional_index(uint16_t(4 * i));
                const Run r = run_of(rows + size_t(at[1]) * ROWB + block * BB, s, uint(at[0]) / 4);
                low[i / 4] |= (r.at & 255) << (8 * (i % 4));
                signs |= r.signs << (4 * i);
                high |= (r.at >> 8) << (HIGH * i);
            }
#if GRID8
            if ((lane & 1) == 0) {
                ((device uint2 *)(p + SCALES))[lane / 2] = low;
#if HIGH == 2
                ((device ushort *)(p + SCALES + LOWS + 128))[lane / 2] = ushort(high);
#elif HIGH == 1
                p[SCALES + LOWS + 128 + lane / 2] = uchar(high);
#endif
            }
#else
            ((device uint2 *)(p + SCALES))[lane] = low;
#if HIGH
            p[SCALES + LOWS + 128 + lane] = uchar(high);
#endif
#endif
            ((device uint *)(p + SCALES + LOWS))[lane] = signs;
            p += STEP;
        }
    }
}
