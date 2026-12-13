//! Sampling, on the CPU over the best candidates of the GPU's logits: temperature, top-k, top-p, min-p, seed.
const std = @import("std");
const Cand = @import("model.zig").Cand;

/// Candidates read back per token: the widest top-k there is.
pub const max_cands = 64;

/// A step of the sampler chain, as llama.cpp's `samplers` names them.
pub const Stage = enum { top_k, top_p, min_p, temperature };

/// Mote's own order: top-k, then the temperature, then top-p over what top-k kept.
pub const mote_order = [_]Stage{ .top_k, .temperature, .top_p };

pub const Sampler = struct {
    temperature: f32,
    /// 0: every candidate.
    top_k: usize,
    top_p: f32,
    /// 0: off.
    min_p: f32 = 0,
    rng: std.Random.DefaultPrng,
    order: []const Stage = &mote_order,

    /// Which of `cands` (best first) to emit. `lse`: the log of the sum of every token's exponential at temperature
    /// 1, given when the candidates stand for the whole vocabulary: a top-p before any cut then takes its share of
    /// that mass, as llama.cpp's top-p over the full vocabulary does. Null: shares are of the candidates.
    pub fn pick(self: *Sampler, cands: []const Cand, lse: ?f32) usize {
        if (self.temperature <= 0) return 0;
        var n = cands.len;
        var temp: f32 = 1;
        var whole = lse != null;
        var weight: [max_cands]f32 = undefined;
        for (self.order) |stage| switch (stage) {
            .top_k => if (self.top_k > 0 and self.top_k < n) {
                n = self.top_k;
                whole = false;
            },
            .temperature => temp = self.temperature,
            // p >= min_p * p_max, in logits at the temperature so far.
            .min_p => if (self.min_p > 0) {
                const floor = cands[0].logit / temp + @log(self.min_p);
                var keep: usize = 1;
                while (keep < n and cands[keep].logit / temp >= floor) keep += 1;
                n = keep;
                whole = false;
            },
            // The fewest candidates holding that share of the mass.
            .top_p => if (self.top_p < 1) {
                var total: f32 = 0;
                for (cands[0..n], weight[0..n]) |c, *w| {
                    w.* = @exp((c.logit - cands[0].logit) / temp);
                    total += w.*;
                }
                if (whole and temp == 1) total = @exp(lse.? - cands[0].logit);
                var keep: usize = 0;
                var mass: f32 = 0;
                while (keep < n and mass < self.top_p * total) : (keep += 1) mass += weight[keep];
                n = @max(keep, 1);
                whole = false;
            },
        };
        var total: f32 = 0;
        for (cands[0..n], weight[0..n]) |c, *w| {
            w.* = @exp((c.logit - cands[0].logit) / temp);
            total += w.*;
        }
        var left = self.rng.random().float(f32) * total;
        for (weight[0..n], 0..) |w, i| {
            left -= w;
            if (left < 0) return i;
        }
        return n - 1;
    }
};
