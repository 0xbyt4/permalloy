// A unit (32 weights) of one row out of a bank packed for the matrix units (mx_bank.h), for a kernel that decodes rows on
// its own: DEQ_UNIT and ROWB of such a bank, in place of the file's. After quant.h and mx_bank.h.
// The packed order is the one in which the lanes of a simdgroup hold the matrix units' right operand: weights [4k, 4k+4)
// of row r of a group are run r / 8 + 4 (k / 4) of lane (k & 1) + 2 (r & 3) + 8 (k / 2 & 1) + 16 (r / 4 & 1).
#undef ROWB
#undef DEQ_UNIT
#define ROWB (GROUP / 32)

template <typename O, typename G>
inline void deq_packed(const device uint8_t *group, uint r, uint u, thread O &o, G grid) {
    const device uint8_t *b = group + u / 8 * BLOCK;
    const device uint8_t *q = b + 64 + u % 8 * STEP;
    const float d = float(((const device half *)b)[r]);
    const uint at = r / 8;
#if SC16
    const uint two = q[(r & 7) * 4 + at];
    const float db[2] = {d * (0.5f + float(two & 15)) * 0.25f, d * (0.5f + float(two >> 4)) * 0.25f};
#else
    const uint nib = (uint(q[r / 2]) >> (4 * (r & 1))) & 15;
#if TY == 21
    const float s = d * float(1 + 2 * nib);
#elif TY == 18
    const float s = d * (0.5f + float(nib)) * 0.5f;
#else
    const float s = d * (0.5f + float(nib)) * 0.25f;
#endif
    const float db[2] = {s, s};
#endif
    const device uint8_t *low = q + SCALES, *sign = low + LOWS;
#if HIGH
    const device uint8_t *high = sign + 128;
#endif
#pragma unroll
    for (uint j = 0; j < 4; j++) {
        const uint lane = (j & 1) + 2 * (r & 3) + 8 * (j / 2) + 16 * ((r / 4) & 1);
        const uint own = GRID8 ? lane / 2 : lane;
        const uint sb = ((const device uint *)sign)[lane];
#if HIGH == 2
        const uint h = ((const device ushort *)high)[own];
#elif HIGH == 1
        const uint h = high[own];
#else
        const uint h = 0;
#endif
#pragma unroll
        for (uint i = 0; i < 2; i++) {
            const uint run = at + 4 * i;
            const uint e = low[8 * own + run] | (((h >> (HIGH * run)) & ((1 << HIGH) - 1)) << 8);
#if GRID8
            const float4 v = float4(grid[2 * e + (j & 1)]);
#else
            const float4 v = gg_grid4(grid[e]);
#endif
            o.emit(j + 4 * i, db[i] * v * gg_signs((sb >> (4 * run)) & 15, false));
        }
    }
}
#define DEQ_UNIT(w, row, u, o) deq_packed((w) + (row) / 32 * GROUP, (row) % 32, u, o, gg_grid)
