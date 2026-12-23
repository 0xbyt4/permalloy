// The engine's own 4 bits (src/quants.zig `i4`): a half scale, then 128 integers from -8 up, two a byte, the first low.
template <typename O>
inline void deq_i4(const device uint8_t *b, uint u, thread O &o) {
    const float d = float(as_type<half>(*(const device ushort *)b));
    const device ushort *h = (const device ushort *)(b + 2) + 8 * u;
    for (uint i = 0; i < 8; i++) {
        const uint w = h[i];
        o.emit(i, d * float4((int4(w << 28, w << 24, w << 20, w << 16) >> 28)));
    }
}

// `i4s`: a half, a signed byte of scale for each of the 8 runs of 32, then the 256 integers as above.
template <typename O>
inline void deq_i4s(const device uint8_t *b, uint u, thread O &o) {
    const float d = float(as_type<half>(*(const device ushort *)b)) * float(((const device char *)(b + 2))[u]);
    const device ushort *h = (const device ushort *)(b + 10) + 8 * u;
    for (uint i = 0; i < 8; i++) {
        const uint w = h[i];
        o.emit(i, d * float4((int4(w << 28, w << 24, w << 20, w << 16) >> 28)));
    }
}
