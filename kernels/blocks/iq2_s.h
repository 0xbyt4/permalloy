// Block is 82 bytes (2-byte aligned): scale, grid bytes and sign bytes load as aligned ushorts.
template <typename O, typename G = constant uint64_t *>
inline void deq_iq2_s(const device uint8_t *b, uint ib, thread O &o, G grid_tab = iq2s_grid) {
    const device ushort *h = (const device ushort *)b;
    const float d = float(as_type<half>(h[0]));
    const uint qs = uint(h[1 + 2 * ib]) | (uint(h[2 + 2 * ib]) << 16);
    const uint sg = uint(h[17 + 2 * ib]) | (uint(h[18 + 2 * ib]) << 16);
    const uint qh = b[66 + ib];
    const uint8_t scales = b[74 + ib];
    const float db[2] = {
        d * (0.5f + float(scales & 0xF)) * 0.25f,
        d * (0.5f + float(scales >> 4)) * 0.25f,
    };
    for (uint l = 0; l < 4; l++) {
        const uint64_t grid = grid_tab[((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300)];
        const uint signs = (sg >> (8 * l)) & 0xFF;
        o.emit(2 * l, db[l / 2] * gg_grid4(uint32_t(grid)) * gg_signs(signs, false));
        o.emit(2 * l + 1, db[l / 2] * gg_grid4(uint32_t(grid >> 32)) * gg_signs(signs, true));
    }
}

// The same against the grid staged as two half4 an entry (kernels/quant.h): the magnitudes are small integers, exact
// as halfs, so every emitted value is the same float.
template <typename O>
inline void deq_iq2_s_h(const device uint8_t *b, uint ib, thread O &o, threadgroup const half4 *gh) {
    const device ushort *h = (const device ushort *)b;
    const float d = float(as_type<half>(h[0]));
    const uint qs = uint(h[1 + 2 * ib]) | (uint(h[2 + 2 * ib]) << 16);
    const uint sg = uint(h[17 + 2 * ib]) | (uint(h[18 + 2 * ib]) << 16);
    const uint qh = b[66 + ib];
    const uint8_t scales = b[74 + ib];
    const float db[2] = {
        d * (0.5f + float(scales & 0xF)) * 0.25f,
        d * (0.5f + float(scales >> 4)) * 0.25f,
    };
    for (uint l = 0; l < 4; l++) {
        const uint e = 2 * (((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300));
        const uint signs = (sg >> (8 * l)) & 0xFF;
        o.emit(2 * l, db[l / 2] * float4(gh[e]) * gg_signs(signs, false));
        o.emit(2 * l + 1, db[l / 2] * float4(gh[e + 1]) * gg_signs(signs, true));
    }
}
