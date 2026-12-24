// mx_walk.h's packed weights over the many rows of a wide copy round or a short chunk: the rows come as halfs, 16 a
// multiply, which the matrix units read from memory themselves, and a step's weights (from memory, or once in the
// lanes' registers) meet all the rows of a tile before the next step's are read. Each step's sums take the weight rows'
// scales, and where the type has minimums, those times the sums of x over the step (kernels/mx_wide_sums.metal).
// The multiply is mx_walk.h's own (MxOp), as the packed order of the types that go through registers is its operand's.
// Macros: mx_walk.h's, and TR, the rows of a tile: 16 to 64 in steps of 16.
#include "mx_walk.h"

#define MX_SETS (TR / 16)
// A lane's sums of 16 rows: runs of four outputs of one row.
#define MX_FOURS (NT / 8)

typedef tensor<device half, dextents<int, 2>, tensor_inline> MxHalfs;

// Where a lane's runs are: row (of 16) and first output.
struct MxPlaces {
    uint m[MX_FOURS], n[MX_FOURS];
};

// v[q][i] = the sums of rows 16 q + at.m[i] by the outputs at.n[i] + 0..3 of the group at `w`, over `steps` steps from
// `first`. x: the tile's first row, K halfs a row; `sets`: the sixteens of rows to run, whose memory must be there to
// the last row. sx: the tile's first row of x's sums.
inline MxPlaces mx_walk_wide(const device uchar *w, const device half *x, const device float *sx, uint sets, uint first, uint steps, uint lane, thread float4 (&v)[MX_SETS][MX_FOURS] MX_LUT_ARG) {
    MxOp op;
    auto r = op.get_destination_cooperative_tensor<MxLeft, MxRight, float>();
#if !MX_NATIVE
    auto b = op.get_right_input_cooperative_tensor<half, MX_T, float>();
#endif
    MxHalfs rows((device half *)x, dextents<int, 2>(K, TR));
    MxPlaces at;
#pragma unroll
    for (uint i = 0; i < MX_FOURS; i++) {
        const uint2 e = mx_at(r, 4 * i);
        at.n[i] = e.x;
        at.m[i] = e.y;
    }
#pragma unroll
    for (uint q = 0; q < MX_SETS; q++) {
#pragma unroll
        for (uint i = 0; i < MX_FOURS; i++) v[q][i] = 0;
    }
#if MX_RAW
    const device uchar *p = w + first * 64;
#else
    const device uchar *p = w + size_t(first / MX_BLOCK) * (MX_GROUP / (K / MX_KS / MX_BLOCK));
#endif
#if MX_BLOCK > 1
    float4 bd[MX_FOURS];
#if MX_MIN
    float4 bm[MX_FOURS];
#endif
#endif
    for (uint s = 0; s < steps; s++) {
#if MX_BLOCK > 1
        if (s % MX_BLOCK == 0) {
            const device half4 *f = (const device half4 *)p;
#pragma unroll
            for (uint i = 0; i < MX_FOURS; i++) {
                bd[i] = float4(f[at.n[i] / 4]);
#if MX_MIN
                bm[i] = float4(f[NT / 4 + at.n[i] / 4]);
#endif
            }
            p += MX_FLOATS;
        }
#endif
        const device uchar *q8 = p + MX_HEAD;
#if MX_NATIVE
#if MX_RAW
        MxRows t((typename MxRows::data_handle_type)(device uchar *)q8, dextents<int, 2>(MX_KS, NT), array<int, 2>{1, K});
#else
        MxRows t((typename MxRows::data_handle_type)(device uchar *)q8, dextents<int, 2>(MX_KS, NT));
#endif
        auto b = t.slice<MX_KS, NT>(0, 0);
#elif TY == 13
        mx_put(b, ((const device uint4 *)q8)[lane], ((const device uint *)(q8 + 512))[lane]);
#elif TY == 14
        mx_put(b, ((const device uint2 *)q8)[lane], ((const device uint *)(q8 + 256))[lane]);
#else
        mx_put(b, ((const device uint4 *)q8)[lane], 0, lut);
#endif
        float4 d[MX_FOURS];
#if MX_MIN
        float4 mn[MX_FOURS];
#endif
#pragma unroll
        for (uint i = 0; i < MX_FOURS; i++) {
#if MX_RAW
            d[i] = 1;
#elif MX_PLAIN
            d[i] = bd[i];
#else
            d[i] = float4(((const device MX_S4 *)p)[at.n[i] / 4]);
#if MX_BLOCK > 1
            d[i] *= bd[i];
#endif
#endif
#if MX_MIN
            mn[i] = float4(((const device MX_S4 *)p)[NT / 4 + at.n[i] / 4]);
#if MX_BLOCK > 1
            mn[i] *= -bm[i];
#endif
#endif
        }
#pragma unroll
        for (uint q = 0; q < MX_SETS; q++) {
            if (q >= sets) continue;
            auto a = rows.slice<MX_KS, 16>(int((first + s) * MX_KS), int(16 * q));
            op.run(a, b, r);
#pragma unroll
            for (uint i = 0; i < MX_FOURS; i++) {
                v[q][i] += d[i] * float4(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
#if MX_MIN
                v[q][i] += mn[i] * sx[(16 * q + at.m[i]) * (K / MX_KS) + first + s];
#endif
            }
        }
        p = q8 + MX_PAY;
    }
    return at;
}
