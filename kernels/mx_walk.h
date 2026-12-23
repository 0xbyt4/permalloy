// The matrix units' matvec over a few rows of activations, for weights packed at load (mx_pack.metal) or stored as
// bf16: one simdgroup takes NT weight rows (a group), and each step multiplies MX_KS weights of each by up to 8 rows of
// activations. The weight's own integers are the right operand, as the matrix units read them from memory (MX_NATIVE)
// or in registers that the lanes fill from packed words; a row's scale (and minimum) is applied to the step's sums. So
// a weight costs the lanes nothing (MX_NATIVE) or about one integer operation, whatever the number of rows is.
// The left operand is 16 rows of halfs: rows 0-7 the activations rounded to halfs, rows 8-15 what the rounding left
// out. A lane holds both sums of its elements and adds them, so an activation keeps about 22 bits. A row's sums do not
// depend on how many rows there are.
//
// The packed layout: a group is its steps in order. A step is the rows' scales, their minimums where the type has them,
// then the integers. A K-quant's group has the rows' block floats (scale, then minimum) ahead of every MX_BLOCK steps.
// The integers and scales are the file's own, so the values are too.
//   MX_NATIVE (q8_0, q4_1, q4_k): row after row, low nibble first.
//   The others: lane after lane, a lane's weights in the order its registers hold the right operand (`mx_at`).
// Macros: TY, K, and NT, the rows of a group: 32, or 16 for the types of MX_NATIVE.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// MX_NATIVE; MX_KS weights a step; MX_BLOCK steps a block float (1: none); MX_MIN minimums; MX_BITS a weight.
#if TY == 8
#define MX_NATIVE 1
#define MX_KS 32
#define MX_BLOCK 1
#define MX_MIN 0
#define MX_BITS 8
typedef int8_t MX_T;
typedef half4 MX_S4;
#elif TY == 3
#define MX_NATIVE 1
#define MX_KS 32
#define MX_BLOCK 1
#define MX_MIN 1
#define MX_BITS 4
typedef uint4b_format MX_T;
typedef half4 MX_S4;
#elif TY == 12
#define MX_NATIVE 1
#define MX_KS 32
#define MX_BLOCK 8
#define MX_MIN 1
#define MX_BITS 4
typedef uint4b_format MX_T;
typedef uchar4 MX_S4;
#elif TY == 13
#define MX_NATIVE 0
#define MX_KS 32
#define MX_BLOCK 8
#define MX_MIN 1
#define MX_BITS 5
typedef uint8_t MX_T;
typedef uchar4 MX_S4;
#elif TY == 14
#define MX_NATIVE 0
#define MX_KS 16
#define MX_BLOCK 16
#define MX_MIN 0
#define MX_BITS 6
typedef int8_t MX_T;
typedef char4 MX_S4;
#elif TY == 23
#define MX_NATIVE 0
#define MX_KS 32
#define MX_BLOCK 8
#define MX_MIN 0
#define MX_BITS 4
typedef int8_t MX_T;
typedef char4 MX_S4;
#define MX_LUT 1
#elif TY == 40
// 4 bits from -8 up, one half scale for MX_BLOCK steps of a row and nothing else: the layout of `i4` (src/quants.zig).
#define MX_PLAIN 1
#define MX_NATIVE 1
// Few long loads in a row for a small weight (a lane waits for each step's): 64 weights a step, else 32.
#ifndef MX_KS
#define MX_KS 32
#endif
#define MX_BLOCK (128 / MX_KS)
#define MX_MIN 0
#define MX_BITS 4
typedef int4b_format MX_T;
typedef uchar4 MX_S4;
#elif TY == 42
// 4 bits from -8 up with an 8-bit scale a step and a half a block of 256: the layout of `i4s` (src/quants.zig).
#define MX_NATIVE 1
#define MX_KS 32
#define MX_BLOCK 8
#define MX_MIN 0
#define MX_BITS 4
typedef int4b_format MX_T;
typedef char4 MX_S4;
#elif TY == 30
// Straight off the file's rows: no scales, no packing.
#define MX_RAW 1
#define MX_NATIVE 1
#define MX_KS 32
#define MX_BLOCK 1
#define MX_MIN 0
#define MX_BITS 16
typedef bfloat MX_T;
#else
#error "mx_walk.h: no layout for this TY"
#endif
#ifndef MX_LUT
#define MX_LUT 0
#endif
#ifndef MX_RAW
#define MX_RAW 0
#endif
// Integers of 4 bits from -8 up, not from 0.
#define MX_SIGNED (TY == 40 || TY == 42)
#ifndef MX_PLAIN
#define MX_PLAIN 0
#endif

#if NT != 32 && !(NT == 16 && MX_NATIVE)
#error "mx_walk.h: no group of NT rows for this TY"
#endif
#if MX_RAW
#define MX_HEAD 0
#define MX_FLOATS 0
#define MX_PAY 64
#define MX_GROUP (size_t(K) * 2 * NT)
#else
#define MX_HEAD (MX_PLAIN ? 0 : NT * sizeof(MX_S4) / 4 * (1 + MX_MIN))
#define MX_FLOATS (MX_BLOCK > 1 ? 2 * NT * (1 + MX_MIN) : 0)
#define MX_PAY (NT * MX_BITS * MX_KS / 8)
// Bytes of a group.
#define MX_GROUP (size_t(K / MX_KS / MX_BLOCK) * (MX_FLOATS + MX_BLOCK * (MX_HEAD + MX_PAY)))
#endif

constexpr constant auto mx_desc = matmul2d_descriptor(16, NT, MX_KS, false, true, false);
typedef matmul2d<mx_desc, execution_simdgroup> MxOp;
typedef tensor<device half, extents<int, MX_KS, 16>, tensor_inline> MxLeft;
typedef tensor<device MX_T, extents<int, MX_KS, NT>, tensor_inline> MxRight;
typedef tensor<device MX_T, dextents<int, 2>, tensor_inline> MxRows;

// Where the elements of the lane's registers are: (weight, row).
template <typename C>
inline uint2 mx_at(thread const C &c, uint e) {
    const auto at = c.get_multidimensional_index(uint16_t(e));
    return uint2(uint(at[0]), uint(at[1]));
}

// The fours of activations a lane holds of a step, and the left operand's registers off them: the rounded and the rest.
#define MX_XN (MX_KS / 16)
template <typename A>
inline void mx_left(thread A &a, thread const float4 *x) {
#pragma unroll
    for (uint i = 0; i < MX_XN; i++) {
        const half4 h = half4(x[i]);
        const half4 l = half4(x[i] - float4(h));
#pragma unroll
        for (uint e = 0; e < 4; e++) {
            a[8 * i + e] = h[e];
            a[8 * i + 4 + e] = l[e];
        }
    }
}

#if MX_LUT
constant char mx_iq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// iq4's levels for a byte's two weights at once, in threadgroup memory; the kernel's threads fill it together.
#define MX_STAGE \
    threadgroup ushort mx_lut[256]; \
    for (uint i = simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup; i < 256; i += simdgroups_per_threadgroup * 32) mx_lut[i] = as_type<ushort>(char2(mx_iq4[i & 15], mx_iq4[i >> 4])); \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define MX_LUT_ARG , threadgroup const ushort *lut
#define MX_LUT_PASS , mx_lut
#define MX_LUT_USE , lut
#else
#define MX_STAGE
#define MX_LUT_ARG
#define MX_LUT_PASS
#define MX_LUT_USE
#endif

#if TY == 13
// 8 weights a word, the low nibbles of its 4 bytes and then the high ones. Their fifth bits: bits 2 i and 2 i + 1 of
// the 4 bytes of one word for the lane's 32, behind all lanes' nibbles.
template <typename B>
inline void mx_put(thread B &b, uint4 v, uint top) {
#pragma unroll
    for (uint i = 0; i < 4; i++) {
        const uchar4 a = as_type<uchar4>((v[i] & 0x0f0f0f0fu) | (((top >> (2 * i)) & 0x01010101u) << 4));
        const uchar4 c = as_type<uchar4>(((v[i] >> 4) & 0x0f0f0f0fu) | (((top >> (2 * i + 1)) & 0x01010101u) << 4));
#pragma unroll
        for (uint e = 0; e < 4; e++) {
            b[8 * i + e] = a[e];
            b[8 * i + 4 + e] = c[e];
        }
    }
}
#elif TY == 14
// As q5_k's: two words of nibbles, then a word of the weights' two top bits. The value is 32 less than the 6 bits.
template <typename B>
inline void mx_put(thread B &b, uint2 v, uint top) {
#pragma unroll
    for (uint i = 0; i < 2; i++) {
        const uint lo = (v[i] & 0x0f0f0f0fu) | (((top >> (4 * i)) & 0x03030303u) << 4);
        const uint hi = ((v[i] >> 4) & 0x0f0f0f0fu) | (((top >> (4 * i + 2)) & 0x03030303u) << 4);
        const char4 a = as_type<char4>(((lo | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const char4 c = as_type<char4>(((hi | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
#pragma unroll
        for (uint e = 0; e < 4; e++) {
            b[8 * i + e] = a[e];
            b[8 * i + 4 + e] = c[e];
        }
    }
}
#elif TY == 23
// Two weights a byte.
template <typename B>
inline void mx_put(thread B &b, uint4 v, uint, threadgroup const ushort *lut) {
#pragma unroll
    for (uint i = 0; i < 16; i++) {
        const char2 a = as_type<char2>(lut[(v[i / 4] >> (8 * (i % 4))) & 0xff]);
        b[2 * i] = a.x;
        b[2 * i + 1] = a.y;
    }
}
#endif

#if MX_BITS == 8
#define MX_Q char4
#else
#define MX_Q ushort
#endif

// The lane's 8 sums over `steps` steps from `first` of a group at `w`: those of activation row `m` (its result; 8 and
// up: none) by the group's rows n + 0..3 (v[0]) and, of 32, n + 16..19 (v[1]). x: rows XS floats apart, `rows` of them.
struct MxSums {
    float4 v[2];
    uint m, n;
};

inline MxSums mx_walk(const device uchar *w, const device float *x, uint xs, uint rows, uint first, uint steps, uint lane MX_LUT_ARG) {
    MxOp op;
    auto r = op.get_destination_cooperative_tensor<MxLeft, MxRight, float>();
    auto a = op.get_left_input_cooperative_tensor<half, MX_T, float>();
#if !MX_NATIVE
    auto b = op.get_right_input_cooperative_tensor<half, MX_T, float>();
#endif
    MxSums o;
    const uint2 at = mx_at(r, 0);
    o.n = at.x;
    o.m = at.y;
    o.v[0] = o.v[1] = 0;
    const uint n4 = o.n / 4;
    const device float *xm = x + size_t(o.m) * xs + first * MX_KS + mx_at(a, 0).x;
#if MX_RAW
    const device uchar *p = w + first * 64;
#else
    const device uchar *p = w + size_t(first / MX_BLOCK) * (MX_GROUP / (K / MX_KS / MX_BLOCK));
#endif
#if MX_BLOCK > 1
    float4 bd[2];
#if MX_MIN
    float4 bm[2];
#endif
#endif
    for (uint s = 0; s < steps; s++) {
#if MX_BLOCK > 1
        if (s % MX_BLOCK == 0) {
            const device half4 *f = (const device half4 *)p + n4;
            bd[0] = float4(f[0]);
            if (NT == 32) bd[1] = float4(f[4]);
#if MX_MIN
            bm[0] = float4(f[NT / 4]);
            if (NT == 32) bm[1] = float4(f[12]);
#endif
            p += MX_FLOATS;
        }
#endif
        float4 xs4[MX_XN];
#pragma unroll
        for (uint i = 0; i < MX_XN; i++) xs4[i] = o.m < rows ? *(const device float4 *)(xm + s * MX_KS + 16 * i) : 0.0f;
        mx_left(a, xs4);
        const device uchar *q = p + MX_HEAD;
#if MX_NATIVE
#if MX_RAW
        MxRows t((typename MxRows::data_handle_type)(device uchar *)q, dextents<int, 2>(MX_KS, NT), array<int, 2>{1, K});
#else
        MxRows t((typename MxRows::data_handle_type)(device uchar *)q, dextents<int, 2>(MX_KS, NT));
#endif
        auto b = t.slice<MX_KS, NT>(0, 0);
#else
#if TY == 13
        mx_put(b, ((const device uint4 *)q)[lane], ((const device uint *)(q + 512))[lane]);
#elif TY == 14
        mx_put(b, ((const device uint2 *)q)[lane], ((const device uint *)(q + 256))[lane]);
#else
        mx_put(b, ((const device uint4 *)q)[lane], 0, lut);
#endif
#endif
        op.run(a, b, r);
#if MX_MIN
        float4 x2 = xs4[0];
        if (MX_XN == 2) x2 += xs4[MX_XN - 1];
        float sx = (x2.x + x2.y) + (x2.z + x2.w);
        sx += simd_shuffle_xor(sx, 1);
        sx += simd_shuffle_xor(sx, 8);
#endif
#pragma unroll
        for (uint j = 0; j < NT / 16; j++) {
            const uint e = 8 * j;
            const float4 v = float4(r[e], r[e + 1], r[e + 2], r[e + 3]) + float4(r[e + 4], r[e + 5], r[e + 6], r[e + 7]);
#if MX_RAW
            o.v[j] += v;
#else
#if MX_PLAIN
            float4 d = bd[j];
#else
            float4 d = float4(((const device MX_S4 *)p)[n4 + 4 * j]);
#if MX_BLOCK > 1
            d *= bd[j];
#endif
#endif
            o.v[j] += d * v;
#if MX_MIN
            float4 mn = float4(((const device MX_S4 *)p)[n4 + 4 * j + NT / 4]);
#if MX_BLOCK > 1
            mn *= -bm[j];
#endif
            o.v[j] += mn * sx;
#endif
#endif
        }
        p = q + MX_PAY;
    }
    return o;
}

// MX_AHEAD (a power of two, at most MX_BLOCK where a type has block floats): the lanes load that many steps' weights,
// scales and activations in one go, then multiply them step by step. A lane waits for memory once per MX_AHEAD steps
// and not once a step; the sums and their order are the same. 1: step by step.
#ifndef MX_AHEAD
#define MX_AHEAD 1
#endif
// A lane's fours of weights a step.
#define MX_RUNS (NT * MX_KS / 128)
// Steps of 64 take the weights from memory alone (the matrix units allow no more than 32 of a register operand).
#if MX_AHEAD > 1 && !MX_RAW
struct MxStep {
    float4 x[MX_XN];
    MX_S4 d[NT / 16], mn[NT / 16];
#if MX_NATIVE && MX_BITS == 8
    char4 q[MX_RUNS];
#elif MX_NATIVE
    ushort q[MX_RUNS];
#elif TY == 14
    uint2 q;
    uint top;
#else
    uint4 q;
    uint top;
#endif
};

inline MxSums mx_walk_ahead(const device uchar *w, const device float *x, uint xs, uint rows, uint first, uint steps, uint lane MX_LUT_ARG) {
    MxOp op;
    // 4-bit weights sit in registers as bytes.
#if MX_NATIVE && MX_BITS == 4
    typedef metal::conditional_t<MX_SIGNED, int8_t, uint8_t> R;
#else
    typedef MX_T R;
#endif
    auto r = op.get_destination_cooperative_tensor<MxLeft, tensor<device R, extents<int, MX_KS, NT>, tensor_inline>, float>();
    auto a = op.get_left_input_cooperative_tensor<half, R, float>();
    auto b = op.get_right_input_cooperative_tensor<half, R, float>();
    MxSums o;
    const uint2 at = mx_at(r, 0);
    o.n = at.x;
    o.m = at.y;
    o.v[0] = o.v[1] = 0;
    const uint n4 = o.n / 4;
    const bool live = o.m < rows;
    const device float *xm = x + size_t(live ? o.m : 0) * xs + first * MX_KS + mx_at(a, 0).x;
    const device uchar *p = w + size_t(first / MX_BLOCK) * (MX_GROUP / (K / MX_KS / MX_BLOCK));
#if MX_NATIVE
    uint qat[MX_RUNS];
#pragma unroll
    for (uint g = 0; g < MX_RUNS; g++) {
        const uint2 e = mx_at(b, 4 * g);
        qat[g] = (e.y * MX_KS + e.x) * MX_BITS / 8;
    }
#endif
#if MX_BLOCK > 1
    float4 bd[2];
#if MX_MIN
    float4 bm[2];
#endif
#endif
    for (uint s = 0; s < steps; s += MX_AHEAD) {
#if MX_BLOCK > 1
        if (s % MX_BLOCK == 0) {
            const device half4 *f = (const device half4 *)p + n4;
            bd[0] = float4(f[0]);
            bd[1] = float4(f[4]);
#if MX_MIN
            bm[0] = float4(f[NT / 4]);
            bm[1] = float4(f[NT / 4 + 4]);
#endif
            p += MX_FLOATS;
        }
#endif
        MxStep t[MX_AHEAD];
#pragma unroll
        for (uint u = 0; u < MX_AHEAD; u++) {
            const device uchar *h = p + u * (MX_HEAD + MX_PAY);
            const device uchar *q = h + MX_HEAD;
#pragma unroll
            for (uint i = 0; i < MX_XN; i++) t[u].x[i] = *(const device float4 *)(xm + (s + u) * MX_KS + 16 * i);
#pragma unroll
            for (uint j = 0; j < NT / 16; j++) {
                if (!MX_PLAIN) t[u].d[j] = ((const device MX_S4 *)h)[n4 + 4 * j];
                if (MX_MIN) t[u].mn[j] = ((const device MX_S4 *)h)[n4 + 4 * j + NT / 4];
            }
#if MX_NATIVE
#pragma unroll
            for (uint g = 0; g < MX_RUNS; g++) t[u].q[g] = *(const device MX_Q *)(q + qat[g]);
#elif TY == 14
            t[u].q = ((const device uint2 *)q)[lane];
            t[u].top = ((const device uint *)(q + 256))[lane];
#else
            t[u].q = ((const device uint4 *)q)[lane];
            if (TY == 13) t[u].top = ((const device uint *)(q + 512))[lane];
#endif
        }
        p += MX_AHEAD * (MX_HEAD + MX_PAY);
#pragma unroll
        for (uint u = 0; u < MX_AHEAD; u++) {
#pragma unroll
            for (uint i = 0; i < MX_XN; i++) t[u].x[i] = live ? t[u].x[i] : 0.0f;
            mx_left(a, t[u].x);
#if MX_NATIVE && MX_BITS == 8
#pragma unroll
            for (uint e = 0; e < 4 * MX_RUNS; e++) b[e] = t[u].q[e / 4][e % 4];
#elif MX_NATIVE
#pragma unroll
            for (uint e = 0; e < 4 * MX_RUNS; e++) b[e] = R(MX_SIGNED ? int((t[u].q[e / 4] >> (4 * (e % 4))) & 15) << 28 >> 28 : int((t[u].q[e / 4] >> (4 * (e % 4))) & 15));
#else
            mx_put(b, t[u].q, t[u].top MX_LUT_USE);
#endif
            op.run(a, b, r);
#if MX_MIN
            float4 x2 = t[u].x[0];
            if (MX_XN == 2) x2 += t[u].x[MX_XN - 1];
            float sx = (x2.x + x2.y) + (x2.z + x2.w);
            sx += simd_shuffle_xor(sx, 1);
            sx += simd_shuffle_xor(sx, 8);
#endif
#pragma unroll
            for (uint j = 0; j < NT / 16; j++) {
                const uint e = 8 * j;
                const float4 v = float4(r[e], r[e + 1], r[e + 2], r[e + 3]) + float4(r[e + 4], r[e + 5], r[e + 6], r[e + 7]);
#if MX_PLAIN
                float4 d = bd[j];
#else
                float4 d = float4(t[u].d[j]);
#if MX_BLOCK > 1
                d *= bd[j];
#endif
#endif
                o.v[j] += d * v;
#if MX_MIN
                float4 mn = float4(t[u].mn[j]);
#if MX_BLOCK > 1
                mn *= -bm[j];
#endif
                o.v[j] += mn * sx;
#endif
            }
        }
    }
    return o;
}
#endif
#if MX_AHEAD > 1 && !MX_RAW
#define MX_WALK mx_walk_ahead
#else
#define MX_WALK mx_walk
#endif
