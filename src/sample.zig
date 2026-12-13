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
        const kept = self.cut(cands, lse);
        var weight: [max_cands]f32 = undefined;
        var total: f32 = 0;
        for (cands[0..kept.n], weight[0..kept.n]) |c, *w| {
            w.* = @exp((c.logit - cands[0].logit) / kept.temp);
            total += w.*;
        }
        var left = self.rng.random().float(f32) * total;
        for (weight[0..kept.n], 0..) |w, i| {
            left -= w;
            if (left < 0) return i;
        }
        return kept.n - 1;
    }

    /// The candidates the stages keep (the first `n`) and the temperature they are drawn at.
    fn cut(self: *const Sampler, cands: []const Cand, lse: ?f32) struct { n: usize, temp: f32 } {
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
        return .{ .n = n, .temp = temp };
    }
};

fn testCands(comptime n: usize, step: f32) [n]Cand {
    var out: [n]Cand = undefined;
    for (&out, 0..) |*c, i| c.* = .{ .id = @intCast(i), .logit = -step * @as(f32, @floatFromInt(i)) };
    return out;
}

test "top-p first takes its share of the whole vocabulary's mass, as llama.cpp's" {
    // 64 candidates a logit apart hold almost all of their own mass; the vocabulary holds as much again.
    const cands = testCands(64, 1);
    var mass: f64 = 0;
    for (cands) |c| mass += @exp(@as(f64, c.logit));
    const lse: f32 = @floatCast(@log(2 * mass));
    var s = Sampler{ .temperature = 1, .top_k = 20, .top_p = 0.95, .rng = .init(1), .order = &.{ .top_p, .top_k, .temperature } };
    // 0.95 of twice the candidates' mass is out of the candidates' reach: every one of top-k's 20 stays.
    try std.testing.expectEqual(@as(usize, 20), s.cut(&cands, lse).n);
    // Of the candidates' own mass (no lse), three tokens a logit apart hold 0.95 of it.
    try std.testing.expectEqual(@as(usize, 3), s.cut(&cands, null).n);
}

test "Mote's order: top-k, the temperature, then top-p over what top-k kept" {
    const cands = testCands(64, 1);
    var s = Sampler{ .temperature = 0.5, .top_k = 20, .top_p = 0.95, .rng = .init(1) };
    // At temperature 0.5 the steps are two logits apart: two tokens hold 0.95 of the 20's mass.
    const kept = s.cut(&cands, 0);
    try std.testing.expectEqual(@as(usize, 2), kept.n);
    try std.testing.expectEqual(@as(f32, 0.5), kept.temp);
}

test "top-p before the temperature takes shares at temperature 1" {
    const cands = testCands(64, 1);
    var s = Sampler{ .temperature = 0.5, .top_k = 20, .top_p = 0.95, .rng = .init(1), .order = &.{ .top_p, .top_k, .temperature } };
    try std.testing.expectEqual(@as(usize, 3), s.cut(&cands, null).n);
}

test "min-p keeps the tokens at least that share of the best" {
    const cands = testCands(64, 1);
    var s = Sampler{ .temperature = 1, .top_k = 0, .top_p = 1, .min_p = 0.1, .rng = .init(1), .order = &.{ .min_p, .temperature } };
    // e^-2 = 0.135 >= 0.1 > e^-3.
    try std.testing.expectEqual(@as(usize, 3), s.cut(&cands, null).n);
}

test "temperature 0 is greedy" {
    const cands = testCands(8, 0.1);
    var s = Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(1) };
    try std.testing.expectEqual(@as(usize, 0), s.pick(&cands, null));
}
