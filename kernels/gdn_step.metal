// GatedDeltaNet's recurrence and output gate, one value head per threadgroup of DK * LANES threads, in llama.cpp's
// tiled head order: value head t pairs with key head t % NK. Per token, with S the head's [key dim, value dim] state:
//   q, k l2-normed (q also / sqrt(DK));  S *= exp(a softplus(alpha + dt));  delta = (v - S^T k) sigmoid(beta)
//   S += k delta^T;  o = S^T q;  out = w o / rms(o) * sigmoid(z)
// LANES consecutive lanes own value dim j, holding its DK-wide column of S in registers across all ctl->n tokens so
// state is read from device memory only once (for m == 0) instead of twice per token. Macros: NK, NV, DK, XS,
// SLOTS, SLOT, LANES, and LAZY: 0 S after token m goes whole to slot min(m, SLOTS - 1); 1 S starts from the base and the
// log's updates (gdn_log.h, LOG), and a token leaves its update in the log, S going back to the base only on
// ctl->log_flush.
#include "model.h"
#if LAZY
#include "gdn_log.h"
#endif

#define VECS (DK / (4 * LANES))

kernel void gdn_step(const device float *qkvz [[buffer(0)]], const device float *ba [[buffer(1)]],
                     const device float *a [[buffer(2)]], const device float *dt [[buffer(3)]],
                     const device float *w [[buffer(4)]], device float *state [[buffer(5)]],
                     device float *out [[buffer(6)]], const device Ctl *ctl [[buffer(7)]],
#if LAZY
                     device float *updates [[buffer(8)]],
#endif
                     uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint t = group.x;
    const uint j = tid / LANES;
    const uint p = tid % LANES;
    constexpr uint SGS = (DK * LANES) / 32;
    threadgroup float part[3][SGS];
    threadgroup float4 qsh[DK / 4];
    threadgroup float4 ksh[DK / 4];
    device float *slot = state + (size_t(t) * DK + j) * DK;

    // Load this value dim's column of S once from the starting slot into registers.
#if LAZY
    device float4 *col0 = (device float4 *)(slot + size_t(ctl->base) * SLOT);
#else
    const device float4 *col0 = (const device float4 *)(slot + size_t(ctl->cur) * SLOT);
#endif
    float4 sv[VECS];
    for (uint i = 0; i < VECS; i++) sv[i] = col0[i * LANES + p];
#if LAZY
    log_apply<VECS, LANES>(sv, updates, ctl->log_at, ctl->log_n, t, j, p);
    if (ctl->log_flush != 0) {
        for (uint i = 0; i < VECS; i++) col0[i * LANES + p] = sv[i];
    }
#endif

    for (uint m = 0; m < ctl->n; m++) {
#if LAZY
        const uint entry = (ctl->log_at + ctl->log_n + m) % LOG;
#else
        device float4 *next = (device float4 *)(slot + size_t(min(m, uint(SLOTS - 1))) * SLOT);
#endif
        const device float *row = qkvz + m * XS;
        const device float *q = row + (t % NK) * DK;
        const device float *k = row + (NK + t % NK) * DK;
        if (tid < DK / 4) {
            qsh[tid] = *(const device float4 *)(q + 4 * tid);
            ksh[tid] = *(const device float4 *)(k + 4 * tid);
#if LAZY
            if (t < NK) *(device float4 *)(updates + LOG_KEY(entry, t) + 4 * tid) = *(const device float4 *)(k + 4 * tid);
#endif
        }
        const float qj = p == 0 ? q[j] : 0.0f;
        const float kj = p == 0 ? k[j] : 0.0f;
        float qq = simd_sum(qj * qj);
        float kk = simd_sum(kj * kj);
        if (lane == 0) {
            part[0][sg] = qq;
            part[1][sg] = kk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qq = 0;
        kk = 0;
        for (uint g = 0; g < SGS; g++) {
            qq += part[0][g];
            kk += part[1][g];
        }
        const float qs = rsqrt(qq + 1e-6f) * rsqrt(float(DK));
        const float ks = rsqrt(kk + 1e-6f);
        const float beta = sigmoid(ba[m * 2 * NV + t]);
        const float rate = ba[m * 2 * NV + NV + t] + dt[t];
        const float decay = exp(a[t] * (rate > 20.0f ? rate : log(1.0f + exp(rate))));

        float4 mem4 = 0;
        for (uint i = 0; i < VECS; i++) mem4 += sv[i] * ksh[i * LANES + p];
        float mem = mem4.x + mem4.y + mem4.z + mem4.w;
        for (uint off = 1; off < LANES; off <<= 1) mem += simd_shuffle_xor(mem, ushort(off));

        const float v = row[(2 * NK + t) * DK + j];
        const float delta = (v - decay * ks * mem) * beta;
        const float kd = ks * delta;
#if LAZY
        if (tid == 0) updates[LOG_DECAY(entry, t)] = decay;
        if (p == 0) updates[LOG_STEP(entry, t) + j] = kd;
#endif

        float4 o4 = 0;
        for (uint i = 0; i < VECS; i++) {
            const uint idx = i * LANES + p;
            const float4 s = sv[i] * decay + ksh[idx] * kd;
            sv[i] = s;
#if !LAZY
            next[idx] = s;
#endif
            o4 += s * qsh[idx];
        }
        float o = o4.x + o4.y + o4.z + o4.w;
        for (uint off = 1; off < LANES; off <<= 1) o += simd_shuffle_xor(o, ushort(off));
        o *= qs;

        float oo = simd_sum(p == 0 ? o * o : 0.0f);
        if (lane == 0) part[2][sg] = oo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p == 0) {
            oo = 0;
            for (uint g = 0; g < SGS; g++) oo += part[2][g];
            const float z = row[(2 * NK + NV + t) * DK + j];
            out[(m * NV + t) * DK + j] = w[j] * o * rsqrt(oo / DK + EPS) * sigmoid(z);
        }
        if (m + 1 < ctl->n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
