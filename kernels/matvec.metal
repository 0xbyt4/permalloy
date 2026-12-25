// out[M, N] = act(x[M, K] w^T) straight off the blocks: the row family's linear. Macros: TY, K, N, M, RPT, COLS
// (matvec.h), XS, and
//   OS     floats between rows of out (default N: they may sit in wider rows)
//   ACT    0 nothing; 1 the hyper-connection's low-rank output: silu(v / HC) on rows below LOW, the stream
//          injection weights 2 sigmoid(v / HC) on the rest; 2 SwiGLU's second half: silu(gate) * v with `gate` the
//          same rows of another projection; 3 (picks only) times the pick's routing weight; 8 GatedDeltaNet's
//          causal conv (kernels/gdn_conv.metal) on the CH rows below the gate's, over the ctl->n tokens: a lane holds
//          a channel's every token, so it carries the channel's conv state, `cs` (TAPS - 1 inputs a channel, a slot
//          SLOT floats after another), on its own. Not with SPLIT_M.
//   PICKS  0: one weight, M activation rows through one decode of it. Else the bank of an MoE: instance z is pick
//          z % PICKS of token z / PICKS, its weight rows start at expert pick[z].id; XDIV says how many picks share
//          an activation row (PICKS: the token's row; 1: a row per pick).
//   PAIR   w is a SwiGLU's gate and `up` its other half, of one type and shape: out = silu(x w^T) * (x up^T), a
//          simdgroup's rows the two's by turns. ACT 0.
//   LIST   output row j is over row list[j] of w, N the rows listed. Not with PICKS or PAIR.
#define GG_HALF_IQ3
#include "quant.h"
#include "model.h"

struct Pick {
    uint id;
    float weight;
};

#ifndef OS
#define OS N
#endif

#if PICKS
#define MV_ROWS 1
#define MV_BANK (size_t(pick[z].id) * N * ROWB)
#define MV_X (x + size_t(z / XDIV) * XS)
#elif SPLIT_M
#define MV_ROWS 1
#define MV_BANK 0
#define MV_X (x + size_t(z) * XS)
#else
#define MV_ROWS M
#define MV_BANK 0
#define MV_X x
#endif
#define MV_W (w + MV_BANK)
#if LIST
#define MV_WROW(j) list[MV_ROW(j)]
#endif
#if PAIR
#define MV_ROW(j) ((mv_first + (j)) / 2)
#define MV_WEIGHT(j) ((j) & 1 ? mv_up : mv_w)
#endif

kernel void matvec(const device uint8_t *w [[buffer(0)]], const device float *x [[buffer(1)]],
                   device float *out [[buffer(2)]],
#if PAIR
                   const device uint8_t *up [[buffer(3)]],
#elif ACT == 2
                   const device float *gate [[buffer(3)]],
#elif ACT == 8
                   const device float *cw [[buffer(3)]], device float *cs [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
#endif
#if PICKS
                   const device Pick *pick [[buffer(4)]],
#endif
#if LIST
                   const device uint *list [[buffer(6)]],
#endif
                   GG_ARGS) {
    GG_STAGE
    const uint z = threadgroup_position_in_grid.z;
#if PICKS && defined(PICK_SKIP)
    // A pick the router left out (PERMALLOY_PICK_MIN): no weights read, zeros where the block's sum takes its output.
    if (pick[z].weight == 0.0f) {
#if ACT == 3
        const uint skip_first = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * RPT;
        if (thread_index_in_simdgroup < RPT && skip_first + thread_index_in_simdgroup < N) out[size_t(z) * OS + skip_first + thread_index_in_simdgroup] = 0.0f;
#endif
        return;
    }
#endif
#if PAIR
    const device uint8_t *mv_up = up + MV_BANK;
#endif
#if COAL_K
#include "matvec_k.h"
#else
#include "matvec.h"
#endif
    if (lid != 0) return;
    for (uint r = 0; r < RPT; r += 1 + PAIR) {
        const uint row = MV_ROW(r);
        if (row >= N) break;
#if ACT == 8
        if (row < CH) {
            float s[TAPS];
            for (uint k = 0; k < TAPS - 1; k++) s[k] = cs[size_t(ctl->cur) * SLOT + row * (TAPS - 1) + k];
            for (uint m = 0; m < MV_ROWS; m++) {
                if (m >= ctl->n) break;
                s[TAPS - 1] = sum[r][m];
                float v = 0;
                for (uint k = 0; k < TAPS; k++) v += cw[row * TAPS + k] * s[k];
                out[size_t(m) * OS + row] = silu(v);
                for (uint k = 0; k < TAPS - 1; k++) {
                    s[k] = s[k + 1];
                    cs[size_t(min(m, uint(SLOTS - 1))) * SLOT + row * (TAPS - 1) + k] = s[k];
                }
            }
            continue;
        }
#endif
        for (uint m = 0; m < MV_ROWS; m++) {
            const size_t at = size_t(z * MV_ROWS + m) * OS + row;
            float v = sum[r][m];
#if PAIR
            v = silu(v) * sum[r + 1][m];
#elif ACT == 1
            v = row < LOW ? silu(v / HC) : 2.0f * sigmoid(v / HC);
#elif ACT == 2
            v *= silu(gate[at]);
#elif ACT == 3
            v *= pick[z].weight;
#endif
            out[at] = v;
        }
    }
}
