// GatedDeltaNet's updates kept apart from its state (OPENMX_GDN_LAZY). A forward over several rows would else write the
// whole state after each row, megabytes a layer, for a cut back to it that rarely comes. Here the state after a row is
// the base, the state in one slot, with the updates of the log's `log_n` entries from `log_at` on done to it in turn.
// An entry is a row's: each value head's decay, each key head's raw keys, then each value dim's step along them.
// LOG entries go round. Macros: NK, NV, DK, LOG.
#define LOG_K NV
#define LOG_KD (NV + NK * DK)
#define LOG_ENTRY (NV + NK * DK + NV * DK)

// The VECS vectors at lane p of a value dim's column of S after `n` entries from `at` on.
template <uint COUNT, uint STEP>
inline void log_apply(thread float4 *sv, const device float *updates, uint at, uint n, uint t, uint j, uint p) {
    for (uint e = 0; e < n; e++) {
        const device float *entry = updates + ((at + e) % LOG) * LOG_ENTRY;
        const float decay = entry[t];
        const float kd = entry[LOG_KD + t * DK + j];
        const device float4 *k = (const device float4 *)(entry + LOG_K + (t % NK) * DK);
        for (uint i = 0; i < COUNT; i++) sv[i] = sv[i] * decay + k[i * STEP + p] * kd;
    }
}
