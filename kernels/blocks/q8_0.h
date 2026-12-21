template <typename O>
inline void deq_q8_0_split(const device uint8_t *h, const device uint8_t *qs, uint, thread O &o) {
    const float d = gg_half(h, 0);
    const device char4 *w = (const device char4 *)qs;
    for (uint i = 0; i < 8; i++) o.emit(i, d * float4(int4(w[i])));
}

template <typename O>
inline void deq_q8_0(const device uint8_t *b, uint, thread O &o) {
    // Block is 34 bytes (2-byte aligned): branchless ushort loads halve load count without odd/even divergence.
    const device ushort *h = (const device ushort *)b;
    const float d = float(as_type<half>(h[0]));
    for (uint i = 0; i < 8; i++) {
        const uint w = uint(h[1 + 2 * i]) | (uint(h[2 + 2 * i]) << 16);
        o.emit(i, d * float4(as_type<char4>(w)));
    }
}

// A block of a word-aligned row of an even number of them (as the tile kernels lay them out), the odd ones 2 bytes
// past a word: whole words only. A load of 4 bytes across two words, what the block's own layout asks for, costs
// twice.
template <typename O>
inline void deq_q8_0_words(const device uint8_t *b, uint odd, thread O &o) {
    const device uint *p = (const device uint *)(b - 2 * odd);
    uint a = p[0];
    if (odd) {
        const float d = float(as_type<half>(ushort(a >> 16)));
        for (uint i = 0; i < 8; i++) o.emit(i, d * float4(as_type<char4>(p[1 + i])));
    } else {
        const float d = float(as_type<half>(ushort(a)));
        for (uint i = 0; i < 8; i++) {
            const uint next = p[1 + i];
            o.emit(i, d * float4(as_type<char4>((a >> 16) | (next << 16))));
            a = next;
        }
    }
}
