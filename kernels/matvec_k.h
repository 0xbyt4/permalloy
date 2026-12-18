// Coalesced 16-lanes/block K-quant / IQ4_XS matvec body for M1/M2 GPUs (no Dynamic Caching): keeps x in a small set of
// float4 registers (16 floats/row) and reuses it across RPT weight rows with coalesced uint2/ushort loads (full FP32).
// Expects K % 256 == 0, TY in {12 (Q4_K), 13 (Q5_K), 14 (Q6_K), 23 (IQ4_XS)}, MV_ROWS <= 4.
#ifndef XS
#define XS K
#endif
#ifndef MV_ROW
#define MV_ROW(j) (mv_first + (j))
#endif
#ifndef MV_WEIGHT
#define MV_WEIGHT(j) mv_w
#endif
#ifndef MV_WROW
#define MV_WROW(j) MV_ROW(j)
#endif
const uint lid = thread_index_in_simdgroup;
const uint mv_first = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * RPT;
const device uint8_t *mv_w = MV_W;
const device float *mv_x = MV_X;
float sum[RPT][MV_ROWS] = {{0}};

const uint ix = lid >> 4;   // 0 or 1: two 256-weight blocks in parallel per simdgroup
const uint il = lid & 15;   // 0..15: 16 lanes per block

#if TY == 12 || TY == 13
{
    const uint j = il >> 2;  // 0..3: 64-weight group
    const uint c2 = il & 3;  // 0..3: 8 bytes of qs (8 low + 8 high weights)
    const uint j1 = j & 1;
    const uint jhi = j >> 1;
    for (uint blk = ix; blk < NB; blk += 2) {
        const uint xoff = blk * 256 + j * 64 + c2 * 8;
        float4 xl0[MV_ROWS], xl1[MV_ROWS], xh0[MV_ROWS], xh1[MV_ROWS];
        float sl[MV_ROWS], sh[MV_ROWS];
        for (uint m = 0; m < MV_ROWS; m++) {
            const device float *xm = mv_x + size_t(m) * XS + xoff;
            xl0[m] = *(const device float4 *)(xm);
            xl1[m] = *(const device float4 *)(xm + 4);
            xh0[m] = *(const device float4 *)(xm + 32);
            xh1[m] = *(const device float4 *)(xm + 36);
            const float4 s_l = xl0[m] + xl1[m];
            const float4 s_h = xh0[m] + xh1[m];
            sl[m] = (s_l.x + s_l.y) + (s_l.z + s_l.w);
            sh[m] = (s_h.x + s_h.y) + (s_h.z + s_h.w);
        }
        for (uint r = 0; r < RPT; r++) {
            const uint row = MV_ROW(r);
            if (row >= N) break;
            const device uint8_t *b = MV_WEIGHT(r) + (size_t(MV_WROW(r)) * NB + blk) * BB;
            const half2 dm = *(const device half2 *)b;
            const float d = float(dm.x), mn = float(dm.y);
            const device ushort *sc = (const device ushort *)(b + 4);
            const uint sa = sc[j1], sb = sc[j1 + 2], se = sc[j1 + 4];
            const float ds0 = d * float(jhi ? ((se & 15u) | ((sa >> 2) & 48u)) : (sa & 63u));
            const float ds1 = d * float(jhi ? (((se >> 8) & 15u) | ((sa >> 10) & 48u)) : ((sa >> 8) & 63u));
            const float mm0 = mn * float(jhi ? (((se >> 4) & 15u) | ((sb >> 2) & 48u)) : (sb & 63u));
            const float mm1 = mn * float(jhi ? (((se >> 12) & 15u) | ((sb >> 10) & 48u)) : ((sb >> 8) & 63u));
#if TY == 12
            const uint2 qs = *(const device uint2 *)(b + 16 + 32 * j + 8 * c2);
            const uchar4 q0 = as_type<uchar4>(qs.x), q1 = as_type<uchar4>(qs.y);
            const float4 wl0 = float4(q0 & 15), wl1 = float4(q1 & 15);
            const float4 wh0 = float4(q0 >> 4), wh1 = float4(q1 >> 4);
#else
            const uint2 qs = *(const device uint2 *)(b + 48 + 32 * j + 8 * c2);
            const uint2 qh = *(const device uint2 *)(b + 16 + 8 * c2);
            const uchar4 q0 = as_type<uchar4>(qs.x), q1 = as_type<uchar4>(qs.y);
            const uchar4 h0 = as_type<uchar4>(qh.x) >> (2 * j), h1 = as_type<uchar4>(qh.y) >> (2 * j);
            const float4 wl0 = float4((q0 & 15) | ((h0 & 1) << 4)), wl1 = float4((q1 & 15) | ((h1 & 1) << 4));
            const float4 wh0 = float4((q0 >> 4) | (((h0 >> 1) & 1) << 4)), wh1 = float4((q1 >> 4) | (((h1 >> 1) & 1) << 4));
#endif
            for (uint m = 0; m < MV_ROWS; m++) {
                const float4 pl = fma(wl0, xl0[m], wl1 * xl1[m]);
                const float4 ph = fma(wh0, xh0[m], wh1 * xh1[m]);
                const float al = (pl.x + pl.y) + (pl.z + pl.w);
                const float ah = (ph.x + ph.y) + (ph.z + ph.w);
                sum[r][m] += ds0 * al + ds1 * ah - (mm0 * sl[m] + mm1 * sh[m]);
            }
        }
    }
}
#elif TY == 14
{
    const uint n = il >> 3;
    const uint g = (il >> 2) & 1;
    const uint c = il & 3;
    const uint l = 16 * g + 4 * c;
    for (uint blk = ix; blk < NB; blk += 2) {
        const uint xbase = blk * 256 + 128 * n + l;
        float4 x0[MV_ROWS], x1[MV_ROWS], x2[MV_ROWS], x3[MV_ROWS];
        for (uint m = 0; m < MV_ROWS; m++) {
            const device float *xm = mv_x + size_t(m) * XS + xbase;
            x0[m] = *(const device float4 *)(xm);
            x1[m] = *(const device float4 *)(xm + 32);
            x2[m] = *(const device float4 *)(xm + 64);
            x3[m] = *(const device float4 *)(xm + 96);
        }
        for (uint r = 0; r < RPT; r++) {
            const uint row = MV_ROW(r);
            if (row >= N) break;
            const device uint8_t *b = MV_WEIGHT(r) + (size_t(MV_WROW(r)) * NB + blk) * BB;
            const device ushort *bh = (const device ushort *)b;
            const float d = float(as_type<half>(bh[104]));
            const device ushort *qlp = bh + 32 * n + 8 * g + 2 * c;
            const device ushort *qhp = bh + 64 + 16 * n + 8 * g + 2 * c;
            const uchar4 q0 = as_type<uchar4>(uint(qlp[0])  | (uint(qlp[1])  << 16));
            const uchar4 q1 = as_type<uchar4>(uint(qlp[16]) | (uint(qlp[17]) << 16));
            const uchar4 qh = as_type<uchar4>(uint(qhp[0])  | (uint(qhp[1])  << 16));
            const device int8_t *sc = (const device int8_t *)(b + 192 + 8 * n + g);
            const float4 w0 = float4(int4((q0 & 15) | ((qh & 3) << 4)) - 32);
            const float4 w1 = float4(int4((q1 & 15) | (((qh >> 2) & 3) << 4)) - 32);
            const float4 w2 = float4(int4((q0 >> 4) | (((qh >> 4) & 3) << 4)) - 32);
            const float4 w3 = float4(int4((q1 >> 4) | (((qh >> 6) & 3) << 4)) - 32);
            const float f0 = float(sc[0]), f1 = float(sc[2]), f2 = float(sc[4]), f3 = float(sc[6]);
            for (uint m = 0; m < MV_ROWS; m++) {
                sum[r][m] += d * (f0 * dot(w0, x0[m]) + f1 * dot(w1, x1[m]) + f2 * dot(w2, x2[m]) + f3 * dot(w3, x3[m]));
            }
        }
    }
}
#elif TY == 23
{
    const uint ib = il >> 1;  // 0..7: 32-weight unit
    const uint c = il & 1;    // 0..1: 8 bytes of nibbles (8 low + 8 high weights)
    for (uint blk = ix; blk < NB; blk += 2) {
        const uint xoff = blk * 256 + ib * 32 + c * 8;
        float4 xl0[MV_ROWS], xl1[MV_ROWS], xh0[MV_ROWS], xh1[MV_ROWS];
        for (uint m = 0; m < MV_ROWS; m++) {
            const device float *xm = mv_x + size_t(m) * XS + xoff;
            xl0[m] = *(const device float4 *)(xm);
            xl1[m] = *(const device float4 *)(xm + 4);
            xh0[m] = *(const device float4 *)(xm + 16);
            xh1[m] = *(const device float4 *)(xm + 20);
        }
        for (uint r = 0; r < RPT; r++) {
            const uint row = MV_ROW(r);
            if (row >= N) break;
            const device uint8_t *b = MV_WEIGHT(r) + (size_t(MV_WROW(r)) * NB + blk) * BB;
            const uint hdr0 = *(const device uint *)b;
            const uint scales_l = *(const device uint *)(b + 4);
            const float d = float(as_type<half>(ushort(hdr0)));
            const uint ls = ((scales_l >> (4 * ib)) & 0xFu) | ((((hdr0 >> 16) >> (2 * ib)) & 3u) << 4);
            const float dl = d * float(int(ls) - 32);
            const uint2 qs = *(const device uint2 *)(b + 8 + 16 * ib + 8 * c);
            const uchar4 q0 = as_type<uchar4>(qs.x), q1 = as_type<uchar4>(qs.y);
            const uchar4 l0 = q0 & 15, l1 = q1 & 15, h0 = q0 >> 4, h1 = q1 >> 4;
            const float4 wl0 = float4(kvalues_iq4nl[l0.x], kvalues_iq4nl[l0.y], kvalues_iq4nl[l0.z], kvalues_iq4nl[l0.w]);
            const float4 wl1 = float4(kvalues_iq4nl[l1.x], kvalues_iq4nl[l1.y], kvalues_iq4nl[l1.z], kvalues_iq4nl[l1.w]);
            const float4 wh0 = float4(kvalues_iq4nl[h0.x], kvalues_iq4nl[h0.y], kvalues_iq4nl[h0.z], kvalues_iq4nl[h0.w]);
            const float4 wh1 = float4(kvalues_iq4nl[h1.x], kvalues_iq4nl[h1.y], kvalues_iq4nl[h1.z], kvalues_iq4nl[h1.w]);
            for (uint m = 0; m < MV_ROWS; m++) {
                const float4 acc = fma(wl0, xl0[m], fma(wl1, xl1[m], fma(wh0, xh0[m], wh1 * xh1[m])));
                sum[r][m] += dl * ((acc.x + acc.y) + (acc.z + acc.w));
            }
        }
    }
}
#endif

for (uint r = 0; r < RPT; r++) {
    for (uint m = 0; m < MV_ROWS; m++) sum[r][m] = simd_sum(sum[r][m]);
}
