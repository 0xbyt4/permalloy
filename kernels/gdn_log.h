// GatedDeltaNet's updates kept apart from its state (PERMALLOY_GDN_LAZY). A forward over several rows would else write the
// whole state after each row, megabytes a layer, for a cut back to it that rarely comes. Here the state after a row is
// the base, the state in one slot, with the updates of the log's `log_n` entries from `log_at` on done to it in turn.
// An entry is a row's: each value head's decay, each key head's raw keys, then each value dim's step along them. LOG
// entries go round. A head's lie together, not a row's: its threadgroup goes to few places in memory for all of them.
// Macros: NK, NV, DK, LOG.
#define LOG_DECAY(e, t) ((t) * LOG + (e))
#define LOG_KEY(e, h) (NV * LOG + ((h) * LOG + (e)) * DK)
#define LOG_STEP(e, t) ((NV + NK * DK) * LOG + ((t) * LOG + (e)) * DK)

// The VECS vectors at lane p of a value dim's column of S after `n` entries from `at` on.
template <uint COUNT, uint STEP>
inline void log_apply(thread float4 *sv, const device float *updates, uint at, uint n, uint t, uint j, uint p) {
    for (uint i = 0; i < n; i++) {
        const uint e = (at + i) % LOG;
        const float decay = updates[LOG_DECAY(e, t)];
        const float kd = updates[LOG_STEP(e, t) + j];
        const device float4 *k = (const device float4 *)(updates + LOG_KEY(e, t % NK));
        for (uint c = 0; c < COUNT; c++) sv[c] = sv[c] * decay + k[c * STEP + p] * kd;
    }
}
