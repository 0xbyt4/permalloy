// gdn_step.metal's recurrence and output gate with the state left in two parts (gdn_log.h): S = d S0 + sum_e k_e c_e^T,
// S0 the base and e the log's entries, then this forward's own rows. A row needs of S only S^T k and S^T q, and those are
// d S0^T k + sum_e c_e (k_e . k) and the same of q: the dots between keys are a few numbers a head, so the entries are
// not added into S, but on ctl->log_flush. The rows then take two waits in all, not three each. The numbers add up in
// another order than gdn_step's. A value head per threadgroup of DK * 4 threads, 4 lanes a value dim.
// Macros: NK, NV, DK (a multiple of 128), XS, M (rows, at most 8), SLOT, LOG, KEYS (the most entries and rows, at most 16).
#include "model.h"
#include "gdn_log.h"

#define LANES 4
#define VECS (DK / (4 * LANES))
#define SGS (DK * LANES / 32)

kernel void gdn_rank(const device float *qkvz [[buffer(0)]], const device float *ba [[buffer(1)]],
                     const device float *a [[buffer(2)]], const device float *dt [[buffer(3)]],
                     const device float *w [[buffer(4)]], device float *state [[buffer(5)]],
                     device float *out [[buffer(6)]], const device Ctl *ctl [[buffer(7)]],
                     device float *updates [[buffer(8)]],
                     uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint t = group.x;
    const uint h = t % NK;
    const uint j = tid / LANES;
    const uint p = tid % LANES;
    const uint rows = min(ctl->n, uint(M));
    const uint at = ctl->log_at;
    const uint flush = ctl->log_flush;
    const uint first = at + ctl->log_n;
    const uint held = flush != 0 ? 0 : ctl->log_n;
    threadgroup float4 qsh[M][DK / 4];
    threadgroup float4 ksh[M][DK / 4];
    // Of row m: its key's and its query's dot with key e (the held entries, then the rows up to m), and |q|^2.
    threadgroup float2 dots[M][KEYS];
    threadgroup float qq[M];
    threadgroup float part[M][SGS];

    device float4 *col0 = (device float4 *)(state + size_t(ctl->base) * SLOT + (size_t(t) * DK + j) * DK);
    float4 sv[VECS];
    for (uint i = 0; i < VECS; i++) sv[i] = col0[i * LANES + p];
    // The steps of the held entries e with e % LANES == p, each times the decays after it.
    float4 c = 0;
    float d = 1;
    if (flush != 0) {
        log_apply<VECS, LANES>(sv, updates, at, ctl->log_n, t, j, p);
        for (uint i = 0; i < VECS; i++) col0[i * LANES + p] = sv[i];
    } else {
        for (uint e = 0; e < held; e++) {
            const uint from = (at + e) % LOG;
            const float decay = updates[LOG_DECAY(from, t)];
            d *= decay;
            c *= decay;
            if (e % LANES == p) c[e / LANES] = updates[LOG_STEP(from, t) + j];
        }
    }

    for (uint i = tid; i < rows * (DK / 4); i += DK * LANES) {
        const uint m = i / (DK / 4);
        const uint v = i % (DK / 4);
        const device float *row = qkvz + m * XS;
        const float4 k = *(const device float4 *)(row + (NK + h) * DK + 4 * v);
        qsh[m][v] = *(const device float4 *)(row + h * DK + 4 * v);
        ksh[m][v] = k;
        if (t < NK) *(device float4 *)(updates + LOG_KEY((first + m) % LOG, t) + 4 * v) = k;
    }
    uint pair = 0;
    for (uint m = 0; m < rows; m++) {
        const device float4 *q = (const device float4 *)(qkvz + m * XS + h * DK);
        const device float4 *k = (const device float4 *)(qkvz + m * XS + (NK + h) * DK);
        for (uint e = 0; e <= held + m; e++, pair++) {
            if (pair % SGS != sg) continue;
            const device float4 *ke = (const device float4 *)(e < held ? updates + LOG_KEY((at + e) % LOG, h) : qkvz + (e - held) * XS + (NK + h) * DK);
            float2 s = 0;
            for (uint i = lane; i < DK / 4; i += 32) s += float2(dot(ke[i], k[i]), dot(ke[i], q[i]));
            s = simd_sum(s);
            if (lane == 0) dots[m][e] = s;
        }
        if (m % SGS == SGS - 1 - sg) {
            float s = 0;
            for (uint i = lane; i < DK / 4; i += 32) s += dot(q[i], q[i]);
            s = simd_sum(s);
            if (lane == 0) qq[m] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float o[M];
    for (uint m = 0; m < rows; m++) {
        const uint mine = held + m;
        const float ks = rsqrt(dots[m][mine].x + 1e-6f);
        const float qs = rsqrt(qq[m] + 1e-6f) * rsqrt(float(DK));
        const float beta = sigmoid(ba[m * 2 * NV + t]);
        const float rate = ba[m * 2 * NV + NV + t] + dt[t];
        const float decay = exp(a[t] * (rate > 20.0f ? rate : log(1.0f + exp(rate))));
        float2 s = 0;
        for (uint i = 0; i < VECS; i++) s += float2(dot(sv[i], ksh[m][i * LANES + p]), dot(sv[i], qsh[m][i * LANES + p]));
        s *= d;
        for (uint e = p; e < mine; e += LANES) s += c[e / LANES] * dots[m][e];
        s += simd_shuffle_xor(s, ushort(1));
        s += simd_shuffle_xor(s, ushort(2));
        const float v = qkvz[m * XS + (2 * NK + t) * DK + j];
        const float kd = ks * ((v - decay * ks * s.x) * beta);
        d *= decay;
        c *= decay;
        if (mine % LANES == p) c[mine / LANES] = kd;
        const uint entry = (first + m) % LOG;
        if (tid == 0) updates[LOG_DECAY(entry, t)] = decay;
        if (p == 0) updates[LOG_STEP(entry, t) + j] = kd;
        o[m] = (decay * s.y + kd * dots[m][mine].y) * qs;
        const float oo = simd_sum(p == 0 ? o[m] * o[m] : 0.0f);
        if (lane == 0) part[m][sg] = oo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p != 0) return;
    for (uint m = 0; m < rows; m++) {
        float oo = 0;
        for (uint g = 0; g < SGS; g++) oo += part[m][g];
        const float z = qkvz[m * XS + (2 * NK + NV + t) * DK + j];
        out[(m * NV + t) * DK + j] = w[j] * o[m] * rsqrt(oo / DK + EPS) * sigmoid(z);
    }
}
