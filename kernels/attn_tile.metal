// SPDX-License-Identifier: Apache-2.0
// Attention over a chunk on the matrix units, one row's query heads of one key-value head per threadgroup:
//   out[h] = sigmoid(gate[h]) * sum over the keys the row attends (model.h `Visible`) of softmax(q[h] . k / sqrt(HD)) v
// 32 keys a step: their scores, the softmax carried along as they go by, and their values weighed into the output,
// so the weights never leave the registers (they meet the values as halfs: 11 bits, as the values' own). The two
// simdgroups take a half of the head's dims each and swap their parts of a step's scores. The lanes load the
// units' operands themselves, in the layout the units hold them: a lane has rows (fm, fm + 8) by columns
// (fn .. fn + 3) of each 16 x 16 fragment. Rows are query heads, the second eight zero, which costs nothing (two
// rows a tile over the union of their blocks was no faster); columns keys, or head dims permuted so that a lane's
// 8 contiguous dims feed two fragments.
// q and out are halfs [row][head][HD], the gate the second half of a head's `qg` row. Macros: HEADS, KV, HD, KVS, BUDGET, RATIO.
// Ported from mlx-serve (src/plugins/qwen4_exp/kernels/qsa_nax.metal), itself from oMLX (jundot/omlx)
// omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py @ d6b2b92 (Apache-2.0),
// after MLX's steel/attn/nax.h (MIT). Modified: rewritten for this engine's buffers and macros. See NOTICE.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "model.h"

#define UNROLL _Pragma("clang loop unroll(full)")
#define SHARE (HEADS / KV)
#define PICKS (BUDGET / RATIO)
// Blocks a step: 32 keys.
#define SB (32 / RATIO)

kernel void attn_tile(const device half *q [[buffer(0)]], const device half *kc [[buffer(1)]],
                      const device half *vc [[buffer(2)]], const device float *qg [[buffer(3)]],
                      device half *out [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
                      const device uint *sel [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
                      ushort dh [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(HD == 256 && SHARE == 8 && RATIO == 4, "the lanes' layout is for 8 heads of 256 dims and blocks of 4");
    threadgroup float xchg[2][8 * 32];
    const uint m = group.x;
    if (m >= ctl->n) return;
    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const short fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
    const int last = int(ctl->pos + m);
    const int complete = (last + 1) / RATIO;
    const int nsel = min(PICKS, complete);
    const int ntail = last + 1 - complete * RATIO;
    // The blocks to walk: the row's picks (every block while they fit the budget), then the unfinished one.
    const int walk = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (walk + SB - 1) / SB;
    const device uint *blk = sel + m * PICKS;
    const uint head = m * HEADS + group.y * SHARE + fm;
    const uint dim = dh * (HD / 2) + 2 * fn;
    const device half *kb = kc + group.y * HD + dim;
    const device half *vb = vc + group.y * HD + dim;
    const device half *qp = q + size_t(head) * HD + dim;
    // exp2 below: the scores in bits.
    const float scale = rsqrt(float(HD)) * 1.44269504089f;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> pv_op;
    // Element 8 c + i of a lane's part is element i of the c-th fragment: along K (left), (K, N) (right), N (sums).
    auto qa_ct = qk_op.get_left_input_cooperative_tensor<half, half, float>();
    auto kb_ct = qk_op.get_right_input_cooperative_tensor<half, half, float>();
    auto pa_ct = pv_op.get_left_input_cooperative_tensor<half, half, float>();
    auto vb_ct = pv_op.get_right_input_cooperative_tensor<half, half, float>();
    // The output over this half of the dims: o<j> holds dim fragments 2 j and 2 j + 1.
#define EACH_O(DO) DO(o0, 0) DO(o1, 1) DO(o2, 2) DO(o3, 3)
#define OPEN(o, jj) \
    auto o = pv_op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(pa_ct)>, remove_addrspace_t<decltype(vb_ct)>, float>(); \
    UNROLL for (short i = 0; i < 16; i++) o[i] = 0.0f;
    EACH_O(OPEN)
    float best = -FLT_MAX;
    float total = 0.0f;

    // A step's blocks, fetched a step ahead: of the four key rows this lane loads (key 8 r + fm of the 32), and the
    // visible tokens of the block its score columns are (block 4 f + fn / 4 of the 8).
    auto block = [&](int u) -> int { return u >= nsel ? complete : complete > PICKS ? int(blk[u]) : u; };
    int row_block[4];
    int col_seen[2];
    auto fetch = [&](int u0) {
        UNROLL for (short r = 0; r < 4; r++) {
            const int u = u0 + ((8 * r + fm) >> 2);
            row_block[r] = u < walk ? block(u) : 0;
        }
        UNROLL for (short f = 0; f < 2; f++) {
            const int u = u0 + 4 * f + (fn >> 2);
            col_seen[f] = u < nsel ? 4 : u < walk ? ntail : 0;
        }
    };
    fetch(0);

    for (int step = 0; step < nsteps; step++) {
        // Keys past the row's own are masked, but a weight of 0 must not meet a value never written.
        uint krow[4];
        UNROLL for (short r = 0; r < 4; r++) krow[r] = uint(min(row_block[r] * 4 + (fm & 3), last));
        const int seen[2] = {col_seen[0], col_seen[1]};
        if (step + 1 < nsteps) fetch((step + 1) * SB);

        // Scores over this half of the dims: 32 a multiply.
        auto s_ct = qk_op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(qa_ct)>, remove_addrspace_t<decltype(kb_ct)>, float>();
        UNROLL for (short i = 0; i < 16; i++) s_ct[i] = 0.0f;
        UNROLL for (short jj = 0; jj < 4; jj++) {
            const vec<half, 8> qa = *(const device vec<half, 8> *)(qp + 32 * jj);
            const vec<half, 8> a0 = *(const device vec<half, 8> *)(kb + (size_t(krow[0]) * KVS + 32 * jj));
            const vec<half, 8> a1 = *(const device vec<half, 8> *)(kb + (size_t(krow[1]) * KVS + 32 * jj));
            const vec<half, 8> a2 = *(const device vec<half, 8> *)(kb + (size_t(krow[2]) * KVS + 32 * jj));
            const vec<half, 8> a3 = *(const device vec<half, 8> *)(kb + (size_t(krow[3]) * KVS + 32 * jj));
            UNROLL for (short j = 0; j < 4; j++) {
                qa_ct[j] = qa[j];
                qa_ct[4 + j] = 0.0h;
                qa_ct[8 + j] = qa[4 + j];
                qa_ct[12 + j] = 0.0h;
                kb_ct[j] = a0[j];
                kb_ct[4 + j] = a1[j];
                kb_ct[8 + j] = a2[j];
                kb_ct[12 + j] = a3[j];
                kb_ct[16 + j] = a0[4 + j];
                kb_ct[20 + j] = a1[4 + j];
                kb_ct[24 + j] = a2[4 + j];
                kb_ct[28 + j] = a3[4 + j];
            }
            qk_op.run(qa_ct, kb_ct, s_ct);
        }
        // This lane's four keys of each fragment, with the other half of the dims' part.
        float4 s[2];
        UNROLL for (short f = 0; f < 2; f++) {
            UNROLL for (short j = 0; j < 4; j++) {
                s[f][j] = s_ct[8 * f + j];
                xchg[dh][lane * 8 + 4 * f + j] = s[f][j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short f = 0; f < 2; f++) {
            UNROLL for (short j = 0; j < 4; j++) {
                s[f][j] += xchg[1 - dh][lane * 8 + 4 * f + j];
                s[f][j] = j < seen[f] ? s[f][j] * scale : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Softmax as the keys go by: the lanes of a head differ in fn, bits 0 and 3.
        float top = max(max(max(s[0][0], s[0][1]), max(s[0][2], s[0][3])), max(max(s[1][0], s[1][1]), max(s[1][2], s[1][3])));
        top = max(top, simd_shuffle_xor(top, ushort(1)));
        top = max(top, simd_shuffle_xor(top, ushort(8)));
        const float now = max(best, top);
        s[0] = fast::exp2(s[0] - now);
        s[1] = fast::exp2(s[1] - now);
        float sum = s[0][0] + s[0][1] + s[0][2] + s[0][3] + s[1][0] + s[1][1] + s[1][2] + s[1][3];
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        const float factor = fast::exp2(best - now);
        best = now;
        total = total * factor + sum;
        if (simd_any(factor != 1.0f)) {
#define FADE(o, jj) \
    UNROLL for (short i = 0; i < 4; i++) { \
        o[i] *= factor; \
        o[8 + i] *= factor; \
    }
            EACH_O(FADE)
        }
        // The output gains the weights times the values, 32 keys by 32 dims a multiply.
        UNROLL for (short f = 0; f < 2; f++) {
            const half4 p = half4(s[f]);
            UNROLL for (short j = 0; j < 4; j++) {
                pa_ct[8 * f + j] = p[j];
                pa_ct[8 * f + 4 + j] = 0.0h;
            }
        }
        UNROLL for (short jj = 0; jj < 4; jj++) {
            const vec<half, 8> r0 = *(const device vec<half, 8> *)(vb + (size_t(krow[0]) * KVS + 32 * jj));
            const vec<half, 8> r1 = *(const device vec<half, 8> *)(vb + (size_t(krow[1]) * KVS + 32 * jj));
            const vec<half, 8> r2 = *(const device vec<half, 8> *)(vb + (size_t(krow[2]) * KVS + 32 * jj));
            const vec<half, 8> r3 = *(const device vec<half, 8> *)(vb + (size_t(krow[3]) * KVS + 32 * jj));
            UNROLL for (short j = 0; j < 4; j++) {
                vb_ct[j] = r0[j];
                vb_ct[4 + j] = r1[j];
                vb_ct[8 + j] = r0[4 + j];
                vb_ct[12 + j] = r1[4 + j];
                vb_ct[16 + j] = r2[j];
                vb_ct[20 + j] = r3[j];
                vb_ct[24 + j] = r2[4 + j];
                vb_ct[28 + j] = r3[4 + j];
            }
#define GAIN(o, at) if (jj == at) pv_op.run(pa_ct, vb_ct, o);
            EACH_O(GAIN)
        }
    }

    const device float *gate = qg + size_t(head) * 2 * HD + HD + dim;
    device half *to = out + size_t(head) * HD + dim;
#define STORE(o, jj) \
    UNROLL for (short f = 0; f < 2; f++) { \
        const float4 sum = float4(o[8 * f], o[8 * f + 1], o[8 * f + 2], o[8 * f + 3]); \
        *(device half4 *)(to + 32 * jj + 4 * f) = half4(sum / total * sigmoid(*(const device float4 *)(gate + 32 * jj + 4 * f))); \
    }
    EACH_O(STORE)
}
