// A weight's rows as mx_walk.h reads them: a simdgroup packs the group of NT rows at its index. Rows past N are zeros.
// Macros: TY, K, NT, N.
#include "mx_walk.h"
#include "quant.h"

// The file's integer of weight k of a row at b, its unit's scale and minimum, and the block's two floats.
#if TY == 8
inline uint raw_q(const device uchar *b, uint k) { return b[k / 32 * 34 + 2 + k % 32]; }
#elif TY == 3
inline uint raw_q(const device uchar *b, uint k) { return (b[k / 32 * 20 + 4 + k % 16] >> (k % 32 / 16 * 4)) & 15; }
#elif TY == 40
inline uint raw_q(const device uchar *b, uint k) { return (b[k / 128 * BB + 2 + k % 128 / 2] >> (4 * (k % 2))) & 15; }
#elif TY == 42
inline uint raw_q(const device uchar *b, uint k) { return (b[k / 256 * BB + 10 + k % 256 / 2] >> (4 * (k % 2))) & 15; }
#elif TY == 12 || TY == 13
inline uint raw_q(const device uchar *b, uint k) {
    b += k / 256 * BB;
    const uint j = k % 256 / 64, hi = k % 64 / 32, l = k % 32;
#if TY == 12
    return (b[16 + 32 * j + l] >> (4 * hi)) & 15;
#else
    return ((b[48 + 32 * j + l] >> (4 * hi)) & 15) | (((b[16 + l] >> (2 * j + hi)) & 1) << 4);
#endif
}
#elif TY == 14
inline uint raw_q(const device uchar *b, uint k) {
    b += k / 256 * BB;
    const uint n = k % 256 / 128, j = k % 128 / 32, l = k % 32;
    return ((b[64 * n + 32 * (j & 1) + l] >> (4 * (j >> 1))) & 15) | (((b[128 + 32 * n + l] >> (2 * j)) & 3) << 4);
}
#elif TY == 23
inline uint raw_q(const device uchar *b, uint k) {
    b += k / 256 * BB + 8 + k % 256 / 32 * 16;
    return (b[k % 16] >> (k % 32 / 16 * 4)) & 15;
}
#endif

#if MX_PLAIN
inline half2 raw_floats(const device uchar *b, uint k) { return half2(*(const device half *)(b + k / 128 * BB), 0.0h); }
#elif MX_BLOCK == 1
inline half2 raw_scale(const device uchar *b, uint k) {
    const device half *h = (const device half *)(b + k / 32 * BB);
    return half2(h[0], MX_MIN ? h[1] : 0.0h);
}
#else
inline char2 raw_scale(const device uchar *b, uint k) {
    b += k / 256 * BB;
#if TY == 12 || TY == 13
    float s, m;
    gg_scale_min_k4(k % 256 / 32, b + 4, s, m);
    return char2(char(s), char(m));
#elif TY == 14
    return char2(char(b[192 + k % 256 / 16]), 0);
#elif TY == 42
    return char2(char(b[2 + k % 256 / 32]), 0);
#else
    const uint u = k % 256 / 32;
    return char2(char(int(((b[4 + u / 2] >> (4 * (u & 1))) & 15) | (((b[2 + u / 4] >> (2 * (u & 3))) & 3) << 4)) - 32), 0);
#endif
}
inline half2 raw_floats(const device uchar *b, uint k) {
    b += k / 256 * BB;
#if TY == 14
    return half2(*(const device half *)(b + 208), 0.0h);
#elif TY == 23 || TY == 42
    return half2(*(const device half *)b, 0.0h);
#else
    return *(const device half2 *)b;
#endif
}
#endif

kernel void mx_pack(const device uchar *w [[buffer(0)]], device uchar *out [[buffer(1)]], GG_ARGS) {
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (g * NT >= N) return;
    MxOp op;
#if !MX_NATIVE
    auto b = op.get_right_input_cooperative_tensor<half, MX_T, float>();
#endif
    device uchar *p = out + size_t(g) * MX_GROUP;
    const uint row = g * NT + lane;
    // Under NT 16 half the lanes have no row; they write nothing.
    const bool mine = lane < NT;
    const bool live = mine && row < N;
    const device uchar *wr = w + size_t(row) * ROWB;
    for (uint s = 0; s < K / MX_KS; s++) {
        const uint k0 = s * MX_KS;
#if MX_BLOCK > 1
        if (s % MX_BLOCK == 0) {
            const half2 f = live ? raw_floats(wr, k0) : half2(0);
            if (mine) ((device half *)p)[lane] = f.x;
            if (mine && MX_MIN) ((device half *)p)[NT + lane] = f.y;
            p += MX_FLOATS;
        }
#if !MX_PLAIN
        const char2 sc = live ? raw_scale(wr, k0) : char2(0);
        if (mine) ((device char *)p)[lane] = sc.x;
        if (mine && MX_MIN) ((device char *)p)[NT + lane] = sc.y;
#endif
#else
        const half2 sc = live ? raw_scale(wr, k0) : half2(0);
        if (mine) ((device half *)p)[lane] = sc.x;
        if (mine && MX_MIN) ((device half *)p)[NT + lane] = sc.y;
#endif
        p += MX_HEAD;
#if MX_NATIVE && MX_BITS == 8
        for (uint k = 0; mine && k < 32; k++) p[lane * 32 + k] = live ? uchar(raw_q(wr, k0 + k)) : 0;
#elif MX_NATIVE
        for (uint k = 0; mine && k < MX_KS / 2; k++) p[lane * (MX_KS / 2) + k] = live ? uchar(raw_q(wr, k0 + 2 * k) | (raw_q(wr, k0 + 2 * k + 1) << 4)) : 0;
#else
        uint q[MX_KS];
        for (uint e = 0; e < MX_KS; e++) {
            const uint2 at = mx_at(b, e);
            q[e] = g * NT + at.y < N ? raw_q(w + size_t(g * NT + at.y) * ROWB, k0 + at.x) : 0;
        }
#if MX_LUT
        for (uint i = 0; i < 4; i++) {
            uint v = 0;
            for (uint e = 0; e < 8; e++) v |= q[8 * i + e] << (4 * e);
            ((device uint *)p)[lane * 4 + i] = v;
        }
#else
        // 8 weights a word (mx_fill): the low nibbles of its bytes, then the high ones, and their bits above.
        uint top = 0;
        for (uint i = 0; i < MX_KS / 8; i++) {
            uint v = 0;
            for (uint e = 0; e < 4; e++) {
                v |= ((q[8 * i + e] & 15) | ((q[8 * i + 4 + e] & 15) << 4)) << (8 * e);
                top |= ((q[8 * i + e] >> 4) | ((q[8 * i + 4 + e] >> 4) << (MX_BITS - 4))) << (8 * e + 2 * (MX_BITS - 4) * i);
            }
            ((device uint *)p)[lane * (MX_KS / 8) + i] = v;
        }
        ((device uint *)(p + 16 * MX_KS))[lane] = top;
#endif
#endif
        p += MX_PAY;
    }
}
