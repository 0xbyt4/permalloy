// An MoE block's routing, one row per threadgroup: the PICKS largest of the N router logits (the lower index on a
// tie, as torch.topk) with their softmax weights among themselves, which is the reference's top-k of the full
// softmax renormalized; and the shared expert's gate, sigmoid(x . wg).
// For N == 256 and PICKS <= 8 (PARTS == 1, 256 threads = 8 simdgroups): each simdgroup extracts its local top-PICKS
// in registers via simd_max, then after a single barrier simdgroup 0 merges the 64 candidates via simd_max/simd_min
// and computes the softmax in registers.
// Macros: N, PICKS, DIM, PARTS.
#include "model.h"

struct Pick {
    uint id;
    float weight;
};

kernel void moe_route(const device float *logits [[buffer(0)]], device Pick *pick [[buffer(1)]],
                      const device float *x [[buffer(2)]], const device float *wg [[buffer(3)]],
                      device float *shared_gate [[buffer(4)]],
                      uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m = group.x;
    const device float *l = logits + size_t(m) * N;
#if N == 256 && PICKS <= 8 && PARTS == 1
    threadgroup float sg_val[8 * PICKS];
    threadgroup uint sg_id[8 * PICKS];
    threadgroup float part[8];

    float v = l[tid];
    for (uint k = 0; k < PICKS; k++) {
        const float mx = simd_max(v);
        const uint win = simd_min(v == mx ? lane : 32u);
        if (lane == win) {
            sg_val[sg * PICKS + k] = mx;
            sg_id[sg * PICKS + k] = tid;
            v = -INFINITY;
        }
    }

    float dot_s = 0;
    const device float4 *x4 = (const device float4 *)(x + size_t(m) * DIM);
    const device float4 *w4 = (const device float4 *)wg;
    for (uint i = tid; i < DIM / 4; i += N) dot_s += dot(x4[i], w4[i]);
    dot_s = simd_sum(dot_s);
    if (lane == 0) part[sg] = dot_s;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;

    constexpr uint CANDS = 8 * PICKS;
    float v0 = lane < CANDS ? sg_val[lane] : -INFINITY;
    uint id0 = lane < CANDS ? sg_id[lane] : 0xFFFFFFFFu;
    float v1 = (lane + 32) < CANDS ? sg_val[lane + 32] : -INFINITY;
    uint id1 = (lane + 32) < CANDS ? sg_id[lane + 32] : 0xFFFFFFFFu;
    float my_top = -INFINITY;
    uint my_id = 0;
    for (uint k = 0; k < PICKS; k++) {
        const bool pick0 = (v0 > v1) || (v0 == v1 && id0 < id1);
        const float bv = pick0 ? v0 : v1;
        const uint bi = pick0 ? id0 : id1;
        const float mx = simd_max(bv);
        const uint win_id = simd_min(bv == mx ? bi : 0xFFFFFFFFu);
        if (lane == k) {
            my_top = mx;
            my_id = win_id;
        }
        if (v0 == mx && id0 == win_id) v0 = -INFINITY;
        else if (v1 == mx && id1 == win_id) v1 = -INFINITY;
    }
    const float top0 = simd_shuffle(my_top, 0);
    const float w = lane < PICKS ? exp(my_top - top0) : 0.0f;
    const float total = simd_sum(w);
    float share = w / total;
#if PICK_MIN
    // Lossy: a pick under PICK_MIN / 1024 of the weight is left out (its bank instances read nothing).
    share = share * 1024.0f >= float(PICK_MIN) ? share : 0.0f;
#if PICK_NORM
    share /= simd_sum(share);
#endif
#endif
    if (lane < PICKS) pick[size_t(m) * PICKS + lane] = Pick{my_id, share};
    if (lane == 0) {
        float d = 0;
        for (uint g = 0; g < 8; g++) d += part[g];
        shared_gate[m] = sigmoid(d);
    }
#else
    threadgroup float top[PICKS];
    threadgroup uint id[PICKS];
    threadgroup uint ahead[PARTS][N];
    threadgroup float part[N * PARTS / 32];
    const uint e = tid % N;
    const uint p = tid / N;
    const float mine = l[e];
    uint4 count = 0;
    for (uint j = p * (N / PARTS); j < (p + 1) * (N / PARTS); j += 4) {
        const float4 v = *(const device float4 *)(l + j);
        count += select(uint4(0), uint4(1), (v > mine) | ((v == mine) & (j + uint4(0, 1, 2, 3) < uint4(e))));
    }
    ahead[p][e] = count.x + count.y + count.z + count.w;
    float d = 0;
    for (uint i = tid; i < DIM; i += N * PARTS) d += x[size_t(m) * DIM + i] * wg[i];
    d = simd_sum(d);
    if (lane == 0) part[sg] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p == 0) {
        uint rank = 0;
        for (uint q = 0; q < PARTS; q++) rank += ahead[q][e];
        if (rank < PICKS) {
            top[rank] = mine;
            id[rank] = e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < PICKS) {
        float total = 0;
        for (uint k = 0; k < PICKS; k++) total += exp(top[k] - top[0]);
        pick[size_t(m) * PICKS + tid] = Pick{id[tid], exp(top[tid] - top[0]) / total};
    }
    if (tid == 0) {
        float s = 0;
        for (uint g = 0; g < N * PARTS / 32; g++) s += part[g];
        shared_gate[m] = sigmoid(s);
    }
#endif
}
