// Block is 110 bytes (2-byte aligned): scale, qs, and signs load as ushorts.
template <typename O, typename G = constant uint32_t *>
inline void deq_iq3_s(const device uint8_t *b, uint ib, thread O &o, G grid_tab = iq3s_grid) {
    const device ushort *h = (const device ushort *)b;
    const uint qh = b[66 + ib];
    const uint8_t scales = b[106 + ib / 2];
    const uint nib = (ib & 1) ? (scales >> 4) : (scales & 0xF);
    const float db = float(as_type<half>(h[0])) * float(1 + 2 * nib);
    const device ushort *qsp = h + 1 + 4 * ib;
    const uint sg0 = h[37 + 2 * ib], sg1 = h[38 + 2 * ib];
    const uint sgn[4] = { sg0 & 0xFFu, sg0 >> 8, sg1 & 0xFFu, sg1 >> 8 };
    for (uint l = 0; l < 4; l++) {
        const uint q2 = qsp[l];
        o.emit(2 * l, db * gg_grid4(grid_tab[(q2 & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)]) * gg_signs(sgn[l], false));
        o.emit(2 * l + 1, db * gg_grid4(grid_tab[(q2 >> 8) | ((qh << (7 - 2 * l)) & 256u)]) * gg_signs(sgn[l], true));
    }
}

// The same against the grid staged as a half4 an entry: the magnitudes are small integers, exact as halfs, so every
// emitted value is the same float.
template <typename O>
inline void deq_iq3_s_h(const device uint8_t *b, uint ib, thread O &o, threadgroup const half4 *gh) {
    const device ushort *h = (const device ushort *)b;
    const uint qh = b[66 + ib];
    const uint8_t scales = b[106 + ib / 2];
    const uint nib = (ib & 1) ? (scales >> 4) : (scales & 0xF);
    const float db = float(as_type<half>(h[0])) * float(1 + 2 * nib);
    const device ushort *qsp = h + 1 + 4 * ib;
    const uint sg0 = h[37 + 2 * ib], sg1 = h[38 + 2 * ib];
    const uint sgn[4] = { sg0 & 0xFFu, sg0 >> 8, sg1 & 0xFFu, sg1 >> 8 };
    for (uint l = 0; l < 4; l++) {
        const uint q2 = qsp[l];
        o.emit(2 * l, db * float4(gh[(q2 & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)]) * gg_signs(sgn[l], false));
        o.emit(2 * l + 1, db * float4(gh[(q2 >> 8) | ((qh << (7 - 2 * l)) & 256u)]) * gg_signs(sgn[l], true));
    }
}
