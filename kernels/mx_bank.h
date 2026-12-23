// The packed layout of an MoE bank's IQ experts (mx_bank_pack.metal writes it, mx_bank.metal reads it). An expert is its
// groups of 32 weight rows, a group its blocks of 256 weights. A block is the rows' 32 halfs, then 8 steps of 32 weights:
// the rows' 4-bit scales (SCALES bytes), and lane after lane the low bytes of its 8 runs' codebook indices (LOWS bytes in
// all; two lanes share an index of 8 weights, GRID8), the runs' signs, and what the indices have above 8 bits (HIGH bits).
#define SC16 (TY == 22 || TY == 17)
#define GRID8 (TY == 22 || TY == 17 || TY == 16)
#define SCALES (SC16 ? 32 : 16)
#define LOWS (GRID8 ? 128 : 256)
#if TY == 22
#define HIGH 2
#elif TY == 21 || TY == 17
#define HIGH 1
#else
#define HIGH 0
#endif
#define STEP (SCALES + LOWS + 128 + (GRID8 ? 16 : 32) * HIGH)
#define BLOCK (64 + 8 * STEP)
#define GROUP (size_t(K / 256) * BLOCK)
