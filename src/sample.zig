//! Sampling, on the CPU over the best candidates of the GPU's logits: temperature, top-k, top-p, min-p, seed.
const std = @import("std");
const Cand = @import("model.zig").Cand;
const Pick = @import("model.zig").Pick;
const isImage = @import("model.zig").isImage;
const knob = @import("model.zig").knob;
const fast = @import("model.zig").fast;
const model = @import("model.zig");
const speed_repeat_run = @import("model.zig").speed_profile.repeat_run;

/// The bench build's PERMALLOY_LENIENT, PERMALLOY_LENIENT_REPEAT and PERMALLOY_LENIENT_TV, read once: null where the knob is
/// not set.
var lenient_knob: ?f32 = null;
var repeat_run_knob: ?usize = null;
var lenient_tv_knob: ?f32 = null;
var bend_knob: ?f32 = null;
var keep_repeats_knob: usize = 2;
var bend_below_knob: ?f32 = null;
var knobs_read = false;

fn readKnobs() void {
    if (knobs_read) return;
    knobs_read = true;
    if (knob("PERMALLOY_LENIENT")) |t| lenient_knob = std.fmt.parseFloat(f32, std.mem.span(t)) catch 1;
    if (knob("PERMALLOY_LENIENT_REPEAT")) |t| repeat_run_knob = std.fmt.parseInt(usize, std.mem.span(t), 10) catch 0;
    if (knob("PERMALLOY_KEEP_REPEATS")) |t| keep_repeats_knob = std.fmt.parseInt(usize, std.mem.span(t), 10) catch 2;
    if (knob("PERMALLOY_BEND_BELOW")) |t| bend_below_knob = std.fmt.parseFloat(f32, std.mem.span(t)) catch 1;
    if (knob("PERMALLOY_BEND")) |t| bend_knob = std.fmt.parseFloat(f32, std.mem.span(t)) catch 0;
    if (knob("PERMALLOY_LENIENT_TV")) |t| {
        // A cap below 0 would let drafts stand less often than the exact rule: the draw would again not be p.
        const v = std.fmt.parseFloat(f32, std.mem.span(t)) catch -1;
        lenient_tv_knob = if (v >= 0) v else null;
    }
}

/// PERMALLOY_LENIENT_TV (bench): the most a lenient row's draw may differ from the row's own distribution, as a total
/// variation distance; null: no bound. A lenient rule moves exactly as much mass as it adds to the chance that the
/// draft stands (`speculateAt`), so the bound caps that added chance at this value.
fn lenientTv() ?f32 {
    readKnobs();
    return lenient_tv_knob;
}

/// PERMALLOY_LENIENT_REPEAT (bench): the shortest repeat (in tokens, the draft included) whose next token, as a draft, is
/// held to all of q whatever `lenient` says; 0: none is. The `fast` profile's is `model.speed_profile.repeat_run`.
/// A knob that is set wins over the profile, as in `model.Tuning`.
fn repeatRun() usize {
    readKnobs();
    return repeat_run_knob orelse if (fast()) speed_repeat_run else 0;
}

/// The share of q a draft is held to in `speculateAt`: `lenient`, but 1 (exact) for a draft that goes on with a
/// repeat of the text of `run` tokens or more (`state.Slot.repeats`: 0 for a draft that repeats nothing) once
/// `repeatRun` is set. A lenient rule lets a draft stand more often than the model gives it; where the draft
/// repeats the text, that feeds a loop.
pub fn share(run: usize) f32 {
    const least = repeatRun();
    if (least != 0 and run >= least) return 1;
    return lenient();
}

/// How far a row is bent towards the draft's distribution, 0: not at all. PERMALLOY_BEND (bench) wins over `--bend`.
fn bendBy() f32 {
    readKnobs();
    return bend_knob orelse model.bend_by;
}

/// The best candidate's chance from which a row keeps its own distribution: PERMALLOY_BEND_BELOW (bench), else `--bend`'s
/// limit, and every row (1) under PERMALLOY_BEND.
fn bendBelow() f32 {
    readKnobs();
    return bend_below_knob orelse if (bend_knob == null) model.bend_below else 1;
}

/// Whether a row's distribution is bent towards the draft's (`--bend`, PERMALLOY_BEND): not where the draft goes on with a repeat of
/// the text of `run` tokens or more, as there it would feed a loop.
pub fn bendsAt(run: usize) bool {
    const least = repeatRun();
    return least == 0 or run < least;
}

/// The share of q a draft is held to in `speculate`, 1 where it is exact: `model.accept`, or PERMALLOY_LENIENT (bench) where
/// that is set.
fn lenient() f32 {
    readKnobs();
    return lenient_knob orelse model.accept;
}

/// Candidates read back per token: the widest top-k there is.
pub const max_cands = 64;

/// A step of the sampler chain, as llama.cpp's `samplers` names them.
pub const Stage = enum { top_k, top_p, min_p, temperature };

/// permalloy's own order: top-k, then the temperature, then top-p over what top-k kept.
pub const default_order = [_]Stage{ .top_k, .temperature, .top_p };

pub const Sampler = struct {
    temperature: f32,
    /// 0: every candidate.
    top_k: usize,
    top_p: f32,
    /// 0: off.
    min_p: f32 = 0,
    rng: std.Random.DefaultPrng,
    order: []const Stage = &default_order,
    /// The text up to the row, its own token included, for `repeating`: read only where `bends` is on.
    said: []const u32 = &.{},
    /// Whether `--bend` applies to the row (`bendsAt`).
    bends: bool = false,
    /// The request's logit bias and penalties. `pick` and `speculate` get candidates these were applied to already
    /// (`api.Adjusting`); `proposeFor` applies them to the MTP head's candidates, so a banned token is not drafted.
    bias: []const Bias = &.{},
    penalty: Penalty = .{},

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
        return drawn(weight[0..kept.n], self.rng.random().float(f32) * total);
    }

    /// The distribution the chain leaves over `cands` (best first): `p[i]` for the first `n`, the rest 0. At
    /// temperature 0, all of it on the first.
    pub fn dist(self: *const Sampler, cands: []const Cand, lse: ?f32, p: *[max_cands]f32) usize {
        if (self.temperature <= 0) {
            p[0] = 1;
            return 1;
        }
        const kept = self.cut(cands, lse);
        var total: f32 = 0;
        for (cands[0..kept.n], p[0..kept.n]) |c, *w| {
            w.* = @exp((c.logit - cands[0].logit) / kept.temp);
            total += w.*;
        }
        for (p[0..kept.n]) |*w| w.* /= total;
        return kept.n;
    }

    /// A draft from the head's candidates `cands` (best first): drawn from the chain's distribution over them, which
    /// goes into `q` (the drafted token's share first is not promised; `q` lists every token it could have been).
    /// At temperature 0, the best: `q` all on it.
    pub fn draft(self: *Sampler, cands: []const Cand, q: *Proposal) u32 {
        self.propose(cands, q);
        return self.drawFrom(q);
    }

    /// The chain's distribution over the head's candidates `cands` (best first), into `q`, nothing drawn yet: a
    /// caller may decide on `q` whether to draw a draft at all (`drawFrom`), as that does not depend on the draft.
    pub fn propose(self: *const Sampler, cands: []const Cand, q: *Proposal) void {
        self.proposeFor(cands, .{}, q);
    }

    /// As `propose`, after the request's penalties (over `history`, the tokens before the draft) and logit bias: a
    /// banned candidate (bias -inf) is left out. q is still exactly the distribution `drawFrom` draws from.
    pub fn proposeFor(self: *const Sampler, raw: []const Cand, history: History, q: *Proposal) void {
        var buf: [max_cands]Cand = undefined;
        const cands = self.adjusted(raw, history, &buf);
        if (cands.len == 0) {
            q.n = 0;
            return;
        }
        var p: [max_cands]f32 = undefined;
        const n = self.dist(cands, null, &p);
        q.n = n;
        for (cands[0..n], p[0..n], q.ids[0..n], q.p[0..n]) |c, w, *id, *qp| {
            id.* = c.id;
            qp.* = w;
        }
    }

    /// A draft drawn from `q` (as `propose` filled it).
    pub fn drawFrom(self: *Sampler, q: *const Proposal) u32 {
        if (q.n == 1) return q.ids[0];
        return q.ids[drawn(q.p[0..q.n], self.rng.random().float(f32))];
    }

    /// The place in `weights` where a draw of `u` in [0, their sum) falls. Where rounding leaves it past them all, the
    /// last one above 0: never one without a chance.
    fn drawn(weights: []const f32, u: f32) usize {
        var left = u;
        var last: usize = 0;
        for (weights, 0..) |w, i| {
            if (w <= 0) continue;
            last = i;
            left -= w;
            if (left < 0) return i;
        }
        return last;
    }

    /// The chain as kernels/draft_pick.metal takes it, null where the draw is none (temperature 0) or the chain is longer
    /// than its four stages. Bans and a slight penalty are not in it: the drafts are drawn as if there were none, which
    /// `speculate` allows for (q is what they were drawn from, and a banned draft has no chance under p), and which costs
    /// the few drafts that fall for it. Any other bias or penalty is left to the CPU.
    pub fn forGpu(self: *const Sampler) ?Pick {
        if (self.temperature <= 0 or self.order.len > 4) return null;
        for (self.bias) |b| if (!std.math.isNegativeInf(b.by)) return null;
        if (self.penalty.active() and !self.penalty.slight()) return null;
        var stages: u32 = 0;
        for (self.order, 0..) |stage, i| stages |= @as(u32, switch (stage) {
            .top_k => 1,
            .top_p => 2,
            .min_p => 3,
            .temperature => 4,
        }) << @intCast(4 * i);
        return .{ .stages = stages, .top_k = @intCast(@min(self.top_k, max_cands)), .top_p = self.top_p, .min_p = self.min_p, .temperature = self.temperature };
    }

    /// `raw` (best first) after the penalties and the bias, best first again, banned ones left out, into `buf`.
    fn adjusted(self: *const Sampler, raw: []const Cand, history: History, buf: *[max_cands]Cand) []Cand {
        const p = self.penalty;
        const penalised = p.active();
        if (self.bias.len == 0 and !penalised) {
            @memcpy(buf[0..raw.len], raw);
            return buf[0..raw.len];
        }
        const window = if (penalised) history.window(p.last_n) else History{};
        var n: usize = 0;
        for (raw) |c| {
            var v = c.logit;
            if (penalised) {
                const seen = window.count(c.id);
                if (seen > 0) v = p.on(v, seen);
            }
            for (self.bias) |b| if (b.id == c.id) {
                v += b.by;
            };
            if (std.math.isNegativeInf(v) or std.math.isNan(v)) continue;
            buf[n] = .{ .id = c.id, .logit = v };
            n += 1;
        }
        std.mem.sort(Cand, buf[0..n], {}, struct {
            fn better(_: void, a: Cand, b: Cand) bool {
                return a.logit > b.logit or (a.logit == b.logit and a.id < b.id);
            }
        }.better);
        return buf[0..n];
    }

    /// The token of a row that has a draft behind it: speculative sampling. The row's own distribution p is the
    /// chain's over `cands` (as `pick` would draw from); the draft came from `q`. The draft stands with chance
    /// min(1, p(draft) / q(draft)); else the token is drawn from max(0, p - q), normed. That gives every token
    /// exactly its chance under p: p(x) = q(x) min(1, p(x)/q(x)) + (1 - sum_y min(p(y), q(y))) max(0, p(x) - q(x)) /
    /// sum_y max(0, p(y) - q(y)) = min(p(x), q(x)) + max(0, p(x) - q(x)), since sum_y max(0, p - q) = 1 - sum_y min(p,
    /// q). Any q will do: one that is 0 outside a shortlist, or all on one token (a draft copied from the text, or a
    /// greedy one), where the rule is "the draft stands when a draw from p gives it". At temperature 0, p is all on
    /// the best and q all on the draft: the draft stands exactly when it is the best. Returns an index into `cands`.
    pub fn speculate(self: *Sampler, cands: []const Cand, lse: ?f32, draft_id: u32, q: *const Proposal) usize {
        return self.speculateAt(cands, lse, draft_id, q, lenient());
    }

    /// `speculate` with the share of q the draft is held to given (`share`): 1 is the exact rule.
    pub fn speculateAt(self: *Sampler, cands: []const Cand, lse: ?f32, draft_id: u32, q: *const Proposal, held: f32) usize {
        var p: [max_cands]f32 = undefined;
        const n = self.dist(cands, lse, &p);
        const at = for (cands[0..n], 0..) |c, i| {
            if (c.id == draft_id) break i;
        } else null;
        const q_draft = q.of(draft_id);
        // A draft q gave no chance was not drawn from q: the row draws from p alone, as without it.
        if (q_draft <= 0) return self.pick(cands, lse);
        // Not where the draft is the text's own (q all on one token), nor at temperature 0.
        // As lenient acceptance, not where the draft goes on with a repeat of the text (`share` is 1 there).
        const by = bendBy();
        if (by > 1 and q.n > 1 and n > 1 and self.bends and unsure(p[0..n], bendBelow())) {
            bend(cands[0..n], p[0..n], q, by, repeating(self.said, cands[0..n], keep_repeats_knob));
        }
        if (at) |i| {
            // `held` < 1 (lossy): the draft stands with chance min(1, p / (held q)), so more often than p asks.
            const bar = q_draft * held;
            if (held < 1) if (lenientTv()) |most| {
                if (self.rng.random().float(f32) < boundedStand(cands[0..n], p[0..n], q, i, held, most)) return i;
                return self.rejected(cands[0..n], p[0..n], q, at);
            };
            if (p[i] >= bar) return i;
            if (self.rng.random().float(f32) * bar < p[i]) return i;
        }
        return self.rejected(cands[0..n], p[0..n], q, at);
    }

    /// `speculateAt` after the draft fell: a token from what p has beyond q.
    fn rejected(self: *Sampler, cands: []const Cand, p: []const f32, q: *const Proposal, at: ?usize) usize {
        const n = cands.len;
        var rest: [max_cands]f32 = undefined;
        var total: f32 = 0;
        for (cands[0..n], p[0..n], rest[0..n]) |c, w, *r| {
            r.* = @max(0, w - q.of(c.id));
            total += r.*;
        }
        if (total <= 0) return at orelse 0;
        return drawn(rest[0..n], self.rng.random().float(f32) * total);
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

/// A logit change of `/completion`'s logit_bias (-inf: a ban).
pub const Bias = struct { id: u32, by: f32 };

/// llama.cpp's penalties sampler: over the last `last_n` tokens, each one's logit is divided by `repeat` (multiplied
/// where not positive), less `frequency` per time it occurs and `presence` once.
pub const Penalty = struct {
    last_n: usize = 0,
    repeat: f32 = 1,
    frequency: f32 = 0,
    presence: f32 = 0,

    pub fn active(p: Penalty) bool {
        return p.last_n > 0 and (p.repeat != 1 or p.frequency != 0 or p.presence != 0);
    }

    /// The logit `v` of an id that the window holds `seen` times.
    pub fn on(p: Penalty, v: f32, seen: usize) f32 {
        return (if (v <= 0) v * p.repeat else v / p.repeat) - (@as(f32, @floatFromInt(seen)) * p.frequency + p.presence);
    }

    /// Whether the best of a row are still among the ids the two-stage head lists (`model.Model.screen`) once the
    /// penalty has run. It only lowers scores, of 1024 ids at the most, each by 2 at the most. The list reaches 16
    /// below the row's best, so it still reaches 14 below the best that is left, however much of the mass the lowered
    /// ids held; and where it ends at its 2048 ids, over 1000 of them are not lowered. A repeat penalty takes a share
    /// of the score, which has no such bound.
    pub fn slight(p: Penalty) bool {
        return p.repeat == 1 and p.frequency >= 0 and p.presence >= 0 and p.last_n <= 1024 and
            p.presence + p.frequency * @as(f32, @floatFromInt(p.last_n)) <= 2;
    }
};

/// llama.cpp's DRY rule, kept to a thought's own text: the token that would go on with a repeat of `allowed` tokens
/// or more loses `multiplier * base^(run - allowed)` of its logit, `run` being the longest earlier run of tokens
/// that ends as the text ends now. The text the rule reads is what follows the last `open` token (a thought's
/// start), and only while no `close` token (the thought's end) follows it: outside a thought nothing is penalised,
/// so a tool call or an answer may repeat any text, and a thought may quote the prompt at any length. Without
/// `open`, the last `window` tokens. `multiplier` 0: off.
pub const Dry = struct {
    multiplier: f32 = 0,
    base: f32 = 1.75,
    allowed: usize = 2,
    open: ?u32 = null,
    close: ?u32 = null,

    /// The most tokens back the rule reads, and how far past `allowed` a run is still measured (the penalty is
    /// past any logit by then).
    pub const window = 16384;
    pub const far = 64;

    pub const Hit = struct { id: u32, by: f32 };

    /// The tokens that go on with a repeat after `ids`, each with what its logit loses (the most, when several
    /// earlier runs give it), into `out`: how many.
    pub fn hits(d: Dry, ids: []const u32, out: []Hit) usize {
        if (d.multiplier <= 0 or ids.len == 0) return 0;
        const stop = ids.len -| window;
        var start = stop;
        if (d.open != null or d.close != null) {
            var found = d.open == null;
            var i = ids.len;
            while (i > stop) {
                i -= 1;
                if (d.close) |c| if (ids[i] == c) return 0;
                if (d.open) |o| if (ids[i] == o) {
                    start = i + 1;
                    found = true;
                    break;
                };
            }
            if (!found) return 0;
        }
        const text = ids[start..];
        const n = text.len;
        if (n < d.allowed +| 1) return 0;
        const last = text[n - 1];
        const most = d.allowed +| far;
        var count: usize = 0;
        var j = n - 1;
        while (j > 0) {
            j -= 1;
            if (text[j] != last) continue;
            var run: usize = 1;
            while (run < most and j >= run and text[j - run] == text[n - 1 - run]) run += 1;
            if (run < d.allowed) continue;
            const id = text[j + 1];
            // A picture's row is no token, and its id no place in a row of logits.
            if (isImage(id)) continue;
            const by = d.multiplier * std.math.pow(f32, d.base, @floatFromInt(run - d.allowed));
            const seen = for (out[0..count]) |*h| {
                if (h.id == id) break h;
            } else null;
            if (seen) |h| {
                h.by = @max(h.by, by);
            } else if (count < out.len) {
                out[count] = .{ .id = id, .by = by };
                count += 1;
            }
        }
        return count;
    }
};

/// The tokens before a draft: the state's (`a`), then the forward's own token and the drafts before this one (`b`).
/// The forward's token is not in the state yet when the head drafts, but p's penalties see it: it must be in `b`.
pub const History = struct {
    a: []const u32 = &.{},
    b: []const u32 = &.{},

    /// The part of it that holds its last `last_n` text tokens (`textTail`): picture ids take no part.
    fn window(h: History, last_n: usize) History {
        const b = textTail(h.b, last_n);
        return .{ .a = h.a[textTail(h.a, last_n - b.n).at..], .b = h.b[b.at..] };
    }

    /// How often `id`, a token, is in it: a picture id never equals one.
    fn count(h: History, id: u32) usize {
        return std.mem.count(u32, h.a, &.{id}) + std.mem.count(u32, h.b, &.{id});
    }
};

/// Where the last `last_n` text tokens of `ids` begin, and how many there are (fewer if `ids` holds fewer). A
/// picture's ids (bit 31) are no token: the penalties' window is of text tokens alone, as llama-server's sampler is
/// fed the prompt's text tokens and not its pictures. Its ids index no logit row.
pub fn textTail(ids: []const u32, last_n: usize) struct { at: usize, n: usize } {
    var at = ids.len;
    var n: usize = 0;
    while (at > 0 and n < last_n) : (at -= 1) n += @intFromBool(!isImage(ids[at - 1]));
    return .{ .at = at, .n = n };
}

/// The chance of the first of `cands`, the best, among them at temperature 1.
pub fn bestChance(cands: []const Cand) f32 {
    var sum: f32 = 0;
    for (cands) |c| sum += @exp(c.logit - cands[0].logit);
    return 1 / sum;
}

/// The chance that the draft at `at` stands under PERMALLOY_LENIENT_TV (`speculateAt`): the exact rule's min(1, p / q),
/// moved towards the lenient rule's min(1, p / (held q)) as far as the bound `most` allows. Over a draw of the
/// draft from q the lenient rule adds sum min(q, p / held) - sum min(p, q) to the chance that a draft stands, and
/// its draw differs from p by exactly that much (total variation): the tokens it favours are those with p < q,
/// which the rest after a fall never gives. Taking the same share t of the gain on every draft makes the gain, and
/// so the distance, t times as large: t = most / gain where the gain is larger.
fn boundedStand(cands: []const Cand, p: []const f32, q: *const Proposal, at: usize, held: f32, most: f32) f32 {
    var exact: f32 = 0;
    var loose: f32 = 0;
    for (cands, p) |c, w| {
        const qc = q.of(c.id);
        exact += @min(w, qc);
        loose += @min(qc, w / held);
    }
    const gain = loose - exact;
    const t: f32 = if (gain > most) most / gain else 1;
    const q_at = q.of(cands[at].id);
    const s_exact = @min(1, p[at] / q_at);
    const s_loose = @min(1, p[at] / (q_at * held));
    return s_exact + t * (s_loose - s_exact);
}

/// The distribution a draft was drawn from: the tokens it could have been and their chances.
pub const Proposal = struct {
    n: usize = 0,
    ids: [max_cands]u32 = undefined,
    p: [max_cands]f32 = undefined,

    /// All of it on one token: a draft copied from the text, or a greedy one.
    pub fn one(id: u32) Proposal {
        var q = Proposal{ .n = 1 };
        q.ids[0] = id;
        q.p[0] = 1;
        return q;
    }

    pub fn of(q: *const Proposal, id: u32) f32 {
        for (q.ids[0..q.n], q.p[0..q.n]) |i, w| if (i == id) return w;
        return 0;
    }
};

/// Whether no candidate has a chance of `below` or more. Where one has, the others are mostly wrong (a digit, a copied
/// letter), and lending the draft's distribution weight turns its errors into the reply's.
fn unsure(p: []const f32, below: f32) bool {
    return below >= 1 or std.mem.max(f32, p) < below;
}

const Repeats = std.StaticBitSet(max_cands);

/// The candidates that went on from the last `n` tokens of `said` where they stood before. The draft head likes a repeat
/// more than the model does, so a rule that lends the draft's distribution weight feeds loops: these keep the chance
/// that the model gives them. 0: none.
fn repeating(said: []const u32, cands: []const Cand, n: usize) Repeats {
    var out: Repeats = .empty;
    if (n == 0 or said.len <= n) return out;
    const tail = said[said.len - n ..];
    var from: usize = 0;
    while (std.mem.indexOfScalarPos(u32, said[0 .. said.len - 1], from, tail[n - 1])) |at| : (from = at + 1) {
        if (at + 1 < n or !std.mem.eql(u32, said[at + 1 - n .. at + 1], tail)) continue;
        for (cands, 0..) |c, i| if (c.id == said[at + 1]) out.set(i);
    }
    return out;
}

/// PERMALLOY_BEND=k (bench, lossy): p becomes q held between c p and c k p, with the c in [1/k, 1] that makes it sum to 1.
/// Of all distributions this one gives the draft the most chance to stand, sum min(p', q), for its distance KL(p' || p):
/// where p' < q a token's gain is the same per unit, so p' / p is one constant there (c k), and another where p' > q (c).
/// No token gets more than k times its chance under p, and one that p gives nothing stays at nothing. The draft is then
/// held to p' by the exact rule.
fn bend(cands: []const Cand, p: []f32, q: *const Proposal, k: f32, kept: Repeats) void {
    var qs: [max_cands]f32 = undefined;
    var ps: [max_cands]f32 = undefined;
    // The kept candidates are out of it, and the others share what p gives them.
    var mass: f32 = 0;
    for (cands, p, qs[0..cands.len], ps[0..cands.len], 0..) |c, w, *d, *o, i| {
        d.* = if (kept.isSet(i)) 0 else q.of(c.id);
        o.* = if (kept.isSet(i)) 0 else w;
        mass += o.*;
    }
    if (mass <= 0) return;
    var lo = 1 / k;
    var hi: f32 = 1;
    for (0..24) |_| {
        const c = (lo + hi) / 2;
        var sum: f32 = 0;
        for (ps[0..p.len], qs[0..p.len]) |w, d| sum += @min(@max(d, c * w), c * k * w);
        if (sum > mass) hi = c else lo = c;
    }
    var sum: f32 = 0;
    for (ps[0..p.len], qs[0..p.len]) |*w, d| {
        w.* = @min(@max(d, lo * w.*), lo * k * w.*);
        sum += w.*;
    }
    for (p, ps[0..p.len], 0..) |*w, o, i| if (!kept.isSet(i)) {
        w.* = o * mass / sum;
    };
}

fn testCands(comptime n: usize, step: f32) [n]Cand {
    var out: [n]Cand = undefined;
    for (&out, 0..) |*c, i| c.* = .{ .id = @intCast(i), .logit = -step * @as(f32, @floatFromInt(i)) };
    return out;
}

test "a bend leaves a row alone whose best candidate reaches the limit" {
    try std.testing.expect(!unsure(&.{ 0.7, 0.3 }, 0.7));
    try std.testing.expect(!unsure(&.{ 0.1, 0.9 }, 0.7));
    try std.testing.expect(unsure(&.{ 0.6, 0.4 }, 0.7));
    try std.testing.expect(unsure(&.{ 0.9, 0.1 }, 1));
}

test "no bend unless asked for; --bend leaves the rows that are sure alone, a bend knob wins over it" {
    const before = .{ bend_knob, bend_below_knob, knobs_read, model.bend_by };
    defer {
        bend_knob = before[0];
        bend_below_knob = before[1];
        knobs_read = before[2];
        model.bend_by = before[3];
    }
    knobs_read = true;
    bend_knob = null;
    bend_below_knob = null;
    try std.testing.expectEqual(@as(f32, 0), bendBy());
    model.bend_by = model.parseBend("4").?;
    try std.testing.expectEqual(@as(f32, 4), bendBy());
    try std.testing.expectEqual(model.bend_below, bendBelow());
    bend_knob = 0;
    try std.testing.expectEqual(@as(f32, 0), bendBy());
    bend_knob = 2;
    try std.testing.expectEqual(@as(f32, 2), bendBy());
    try std.testing.expectEqual(@as(f32, 1), bendBelow());
    for ([_][]const u8{ "1", "0", "-4", "nan", "inf", "", "x" }) |bad| try std.testing.expectEqual(null, model.parseBend(bad));
}

test "--bend moves the draw of an unsure row towards the draft's, and of a sure one not at all" {
    const before = .{ bend_knob, bend_below_knob, knobs_read, model.bend_by };
    defer {
        bend_knob = before[0];
        bend_below_knob = before[1];
        knobs_read = before[2];
        model.bend_by = before[3];
    }
    knobs_read = true;
    bend_knob = null;
    bend_below_knob = null;
    // The draft head gives token 2 all but a little; the row gives it 0.4 or 0.1.
    var q = Proposal{};
    q.n = 2;
    q.ids[0..2].* = .{ 2, 1 };
    q.p[0..2].* = .{ 0.95, 0.05 };
    for ([_]f32{ 0.4, 0.1 }, [_]bool{ true, false }) |chance, moves| {
        const cands = [_]Cand{ .{ .id = 1, .logit = @log(1 - chance) }, .{ .id = 2, .logit = @log(chance) } };
        var came: [2]usize = .{ 0, 0 };
        for ([_]f32{ 0, 4 }, &came) |by, *n| {
            model.bend_by = by;
            var s = Sampler{ .temperature = 1, .top_k = 0, .top_p = 1, .rng = .init(7), .bends = true };
            for (0..20000) |_| {
                const draft = s.drawFrom(&q);
                if (cands[s.speculate(&cands, null, draft, &q)].id == 2) n.* += 1;
            }
        }
        const own: f32 = @floatFromInt(came[0]);
        const bent: f32 = @floatFromInt(came[1]);
        try std.testing.expectApproxEqAbs(chance, own / 20000, 0.02);
        if (moves) try std.testing.expect(bent > own + 2000) else try std.testing.expectApproxEqAbs(chance, bent / 20000, 0.02);
    }
}

test "the candidates that repeat the text keep the model's chance under a bend" {
    const cands = testCands(4, 1);
    // "7 8" stood before 0 and before 2, and 8 behind another token before 3.
    const said = [_]u32{ 7, 8, 0, 7, 8, 2, 5, 8, 3, 7, 8 };
    const kept = repeating(&said, &cands, 2);
    for ([_]bool{ true, false, true, false }, 0..) |want, i| try std.testing.expectEqual(want, kept.isSet(i));
    try std.testing.expectEqual(@as(usize, 0), repeating(&said, &cands, 0).count());
    try std.testing.expectEqual(@as(usize, 0), repeating(said[0..2], &cands, 2).count());
    try std.testing.expectEqual(@as(usize, 3), repeating(&said, &cands, 1).count());
    var q = Proposal{ .n = 3 };
    q.ids[0..3].* = .{ 0, 1, 9 };
    q.p[0..3].* = .{ 0.5, 0.4, 0.1 };
    const was = [_]f32{ 0.4, 0.2, 0.1, 0.3 };
    var p = was;
    bend(&cands, &p, &q, 1.5, kept);
    try std.testing.expectEqual(was[0], p[0]);
    try std.testing.expectEqual(was[2], p[2]);
    try std.testing.expectApproxEqAbs(0.5, p[1] + p[3], 1e-5);
    try std.testing.expect(p[1] > 0.22 and p[3] < 0.28);
}

test "a bent row sums to 1, gives no token over k times its chance, and lets the draft stand more often" {
    const cands = testCands(4, 1);
    var q = Proposal{ .n = 4 };
    q.ids[0..4].* = .{ 1, 2, 3, 9 };
    q.p[0..4].* = .{ 0.7, 0.1, 0.1, 0.1 };
    const was = [_]f32{ 0.6, 0.3, 0.1, 0 };
    var p = was;
    bend(&cands, &p, &q, 1.5, .empty);
    var sum: f32 = 0;
    var exact: f32 = 0;
    var bent: f32 = 0;
    for (cands, was, p) |c, a, b| {
        sum += b;
        exact += @min(a, q.of(c.id));
        bent += @min(b, q.of(c.id));
        try std.testing.expect(b <= 1.5 * a + 1e-6);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1), sum, 1e-6);
    try std.testing.expect(bent > exact + 0.05);
    // The best such row: with one c, the tokens q asks more of are at k times c their chance, those it asks less of
    // at c times, and the others at q's own.
    const low = p[0] / was[0];
    try std.testing.expect(low < 1 and low >= 0.666);
    for (cands, was, p) |c, a, b| try std.testing.expectApproxEqAbs(std.math.clamp(q.of(c.id), low * a, low * 1.5 * a), b, 1e-5);
    // Where p and q agree nothing moves.
    var same = [_]f32{ 0, 0.7, 0.1, 0.1 };
    for (&same) |*w| w.* /= 0.9;
    q.p[3] = 0;
    for (q.p[0..3]) |*w| w.* /= 0.9;
    const before = same;
    bend(&cands, &same, &q, 2, .empty);
    for (before, same) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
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

test "permalloy's order: top-k, the temperature, then top-p over what top-k kept" {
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

test "top-p behind min-p takes its share of what min-p kept, not of the whole row" {
    const cands = testCands(64, 1);
    var s = Sampler{ .temperature = 1, .top_k = 0, .top_p = 0.9, .min_p = 0.1, .rng = .init(1), .order = &.{ .min_p, .top_p, .temperature } };
    // Min-p leaves 1, 0.37 and 0.14: the first two hold 0.91 of that. Of a row with twice their mass no two hold 0.9.
    try std.testing.expectEqual(@as(usize, 2), s.cut(&cands, @log(3.0)).n);
}

test "the GPU draws a draft only from a chain it holds, and the CPU any other" {
    var s = Sampler{ .temperature = 0.6, .top_k = 20, .top_p = 0.95, .min_p = 0.05, .rng = .init(1) };
    const pick = s.forGpu().?;
    // Top-k, the temperature, top-p: four bits a stage, the first lowest.
    try std.testing.expectEqual(@as(u32, 1 | 4 << 4 | 2 << 8), pick.stages);
    try std.testing.expectEqual(@as(f32, 0.6), pick.temperature);
    // A ban and a slight penalty leave it there.
    s.bias = &.{.{ .id = 1, .by = -std.math.inf(f32) }};
    s.penalty = .{ .last_n = 64, .presence = 1.5 };
    try std.testing.expect(s.forGpu() != null);
    s.bias = &.{.{ .id = 1, .by = -1 }};
    try std.testing.expect(s.forGpu() == null);
    s.bias = &.{};
    s.penalty = .{ .last_n = 64, .repeat = 1.1 };
    try std.testing.expect(s.forGpu() == null);
    s.penalty = .{};
    s.order = &.{ .top_k, .temperature, .top_p, .min_p, .top_p };
    try std.testing.expect(s.forGpu() == null);
    s.order = &default_order;
    s.temperature = 0;
    try std.testing.expect(s.forGpu() == null);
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

/// A made-up model for the speculative-sampling tests: over `test_vocab` tokens, the logits after `last` (the target's,
/// or with `head` a different, worse one's), best first as `top` gives them.
const test_vocab = 5;
fn testRow(last: u32, head: bool) [test_vocab]Cand {
    var out: [test_vocab]Cand = undefined;
    for (&out, 0..) |*c, i| {
        const k: u32 = @intCast(i);
        const raw: f32 = @floatFromInt((last * 5 + k * 3 + @as(u32, if (head) 2 else 0)) % 7);
        c.* = .{ .id = k, .logit = raw * 0.6 };
    }
    std.mem.sort(Cand, &out, {}, struct {
        fn better(_: void, a: Cand, b: Cand) bool {
            return a.logit > b.logit or (a.logit == b.logit and a.id < b.id);
        }
    }.better);
    return out;
}

test "speculative sampling of one row keeps the row's distribution, with a shortlist q and with top-k and top-p" {
    var s = Sampler{ .temperature = 0.8, .top_k = 4, .top_p = 0.9, .rng = .init(7) };
    const trials = 200_000;
    for (0..test_vocab) |last| {
        const row = testRow(@intCast(last), false);
        var p: [max_cands]f32 = undefined;
        const n = s.dist(&row, null, &p);
        var want: [test_vocab]f64 = @splat(0);
        for (row[0..n], p[0..n]) |c, w| want[c.id] = w;
        // q: the head's chain over its own logits, cut to a shortlist of 3 tokens (0 outside it).
        const head = testRow(@intCast(last), true);
        var got: [test_vocab]f64 = @splat(0);
        for (0..trials) |_| {
            var q: Proposal = .{};
            const d = s.draft(head[0..3], &q);
            got[row[s.speculate(&row, null, d, &q)].id] += 1;
        }
        var chi: f64 = 0;
        var cells: usize = 0;
        for (want, got) |w, g| {
            if (w == 0) {
                try std.testing.expectEqual(@as(f64, 0), g);
                continue;
            }
            const e = w * trials;
            chi += (g - e) * (g - e) / e;
            cells += 1;
        }
        // At most 4 cells, 3 degrees of freedom: chi-square's 0.999 point is 16.3.
        try std.testing.expect(chi < 16.3);
    }
}

test "speculative sampling over chains of 1 to 3 drafts, stopped on their chances, keeps the sequences' chances" {
    // Three tokens after token 0, with and without drafts: the 125 sequences' counts against each other.
    const len = 3;
    const trials = 300_000;
    var plain: [test_vocab * test_vocab * test_vocab]f64 = @splat(0);
    var spec: [test_vocab * test_vocab * test_vocab]f64 = @splat(0);
    var s = Sampler{ .temperature = 1, .top_k = 4, .top_p = 0.95, .rng = .init(11) };
    var guess = std.Random.DefaultPrng.init(12);
    for (0..trials) |_| {
        var seq: [len]u32 = undefined;
        var last: u32 = 0;
        for (&seq) |*t| {
            const row = testRow(last, false);
            t.* = row[s.pick(&row, null)].id;
            last = t.*;
        }
        plain[(seq[0] * test_vocab + seq[1]) * test_vocab + seq[2]] += 1;
    }
    var stood: usize = 0;
    for (0..trials) |_| {
        var seq: [len]u32 = undefined;
        var n: usize = 0;
        var last: u32 = 0;
        while (n < len) {
            // A forward: the last token and k drafts, each from the head after the one before.
            // Up to 1-3 drafts, and the chain stops early after a draft the head gives under 0.4: a stop that
            // depends on the drafts drawn, as `state.Slot.draftStepwise` makes. Every draft drawn is verified.
            const cap = 1 + guess.random().uintLessThan(usize, 3);
            var drafts: [3]u32 = undefined;
            var qs: [3]Proposal = undefined;
            var k: usize = 0;
            // Before a later draw, the chain may also stop on q alone (its best chance under 0.6), as
            // `draftStepwise` does with the chance q predicts.
            while (k < cap) {
                const head = testRow(if (k == 0) last else drafts[k - 1], true);
                s.propose(head[0 .. 2 + k], &qs[k]);
                if (k > 0 and qs[k].p[0] < 0.6) break;
                drafts[k] = s.drawFrom(&qs[k]);
                k += 1;
                if (qs[k - 1].of(drafts[k - 1]) < 0.4) break;
            }
            var j: usize = 0;
            while (n < len) : (j += 1) {
                const row = testRow(if (j == 0) last else drafts[j - 1], false);
                const t = if (j < k) row[s.speculate(&row, null, drafts[j], &qs[j])].id else row[s.pick(&row, null)].id;
                seq[n] = t;
                n += 1;
                last = t;
                if (j == k or t != drafts[j]) break;
                stood += 1;
            }
        }
        spec[(seq[0] * test_vocab + seq[1]) * test_vocab + seq[2]] += 1;
    }
    // Two-sample chi-square over the sequences either run saw (at most 64: top-k 4 three times).
    var chi: f64 = 0;
    var cells: usize = 0;
    for (plain, spec) |a, b| {
        if (a + b == 0) continue;
        chi += (a - b) * (a - b) / (a + b);
        cells += 1;
    }
    try std.testing.expect(cells <= 64);
    // 63 degrees of freedom: chi-square's 0.999 point is 103.4.
    try std.testing.expect(chi < 103.4);
    try std.testing.expect(stood > trials / 2);
}

test "a draft held to all of q comes as often as the row gives it, and held to half of q up to twice as often" {
    var s = Sampler{ .temperature = 1, .top_k = 4, .top_p = 1, .rng = .init(11) };
    const row = testRow(2, false);
    var p: [max_cands]f32 = undefined;
    _ = s.dist(&row, null, &p);
    try std.testing.expect(p[0] > 0.05 and p[0] < 0.95);
    // The draft: the row's best token, copied from the text (q all on it).
    const q = Proposal.one(row[0].id);
    const trials = 200_000;
    var exact: f64 = 0;
    var loose: f64 = 0;
    for (0..trials) |_| {
        exact += @floatFromInt(@intFromBool(s.speculateAt(&row, null, row[0].id, &q, 1) == 0));
        loose += @floatFromInt(@intFromBool(s.speculateAt(&row, null, row[0].id, &q, 0.5) == 0));
    }
    try std.testing.expectApproxEqAbs(@as(f64, p[0]), exact / trials, 0.005);
    try std.testing.expectApproxEqAbs(@as(f64, @min(1, 2 * p[0])), loose / trials, 0.005);
}

test "the share of q: lenient for a draft that repeats nothing or little, all of q from the repeat run set" {
    const before = .{ lenient_knob, repeat_run_knob, knobs_read };
    defer {
        lenient_knob = before[0];
        repeat_run_knob = before[1];
        knobs_read = before[2];
    }
    knobs_read = true;
    lenient_knob = 0.5;
    repeat_run_knob = 0;
    try std.testing.expectEqual(@as(f32, 0.5), share(0));
    try std.testing.expectEqual(@as(f32, 0.5), share(32));
    repeat_run_knob = 4;
    try std.testing.expectEqual(@as(f32, 0.5), share(0));
    try std.testing.expectEqual(@as(f32, 0.5), share(3));
    try std.testing.expectEqual(@as(f32, 1), share(4));
    try std.testing.expectEqual(@as(f32, 1), share(33));
}

test "both profiles hold a draft to all of q; with --accept fast to that share, and to all of q once it goes on with a repeat of 16 tokens" {
    const before = .{ model.profile, lenient_knob, repeat_run_knob, knobs_read, model.accept };
    defer {
        model.profile = before[0];
        lenient_knob = before[1];
        repeat_run_knob = before[2];
        knobs_read = before[3];
        model.accept = before[4];
    }
    knobs_read = true;
    lenient_knob = null;
    repeat_run_knob = null;
    for ([_]model.Profile{ .exact, .fast }) |p| {
        model.profile = p;
        try std.testing.expectEqual(@as(f32, 1), share(0));
    }
    model.accept = 0.7;
    try std.testing.expectEqual(@as(f32, 0.7), share(0));
    try std.testing.expectEqual(@as(f32, 0.7), share(15));
    try std.testing.expectEqual(@as(f32, 1), share(16));
}

test "a lenient knob that is set wins over --accept, and a repeat knob over the fast profile" {
    const before = .{ model.profile, lenient_knob, repeat_run_knob, knobs_read, model.accept };
    defer {
        model.profile = before[0];
        lenient_knob = before[1];
        repeat_run_knob = before[2];
        knobs_read = before[3];
        model.accept = before[4];
    }
    knobs_read = true;
    model.profile = .fast;
    model.accept = 0.5;
    lenient_knob = 1;
    repeat_run_knob = null;
    try std.testing.expectEqual(@as(f32, 1), share(0));
    lenient_knob = null;
    repeat_run_knob = 4;
    try std.testing.expectEqual(@as(f32, 1), share(4));
    try std.testing.expectEqual(@as(f32, 0.5), share(3));
}

test "the DRY rule penalises the token that goes on with a long repeat of the thought's own text, and nothing outside a thought" {
    const open = 900;
    const close = 901;
    // A prompt that holds the phrase 1 2 3 4 5 6, then a thought that wrote 1 2 3 4 5 6 7 and now 1 2 3 4 5 6 again.
    const prompt = [_]u32{ 50, 1, 2, 3, 4, 5, 6, 60, open };
    const thought = [_]u32{ 70, 1, 2, 3, 4, 5, 6, 7, 71, 72, 1, 2, 3, 4, 5, 6 };
    const ids = prompt ++ thought;
    const d = Dry{ .multiplier = 1, .base = 2, .allowed = 4, .open = open, .close = close };
    var out: [8]Dry.Hit = undefined;
    // The run that ends as the text ends is 6 tokens long in the thought (7 followed it): 1 * 2^(6 - 4). The
    // prompt's copy (60 followed it) is not read.
    try std.testing.expectEqual(@as(usize, 1), d.hits(&ids, &out));
    try std.testing.expectEqual(@as(u32, 7), out[0].id);
    try std.testing.expectEqual(@as(f32, 4), out[0].by);
    // A shorter repeat than `allowed` is free.
    try std.testing.expectEqual(@as(usize, 0), d.hits(ids[0 .. ids.len - 3], &out));
    // After the thought's end nothing is penalised, whatever is repeated.
    const closed = ids ++ [_]u32{ close, 1, 2, 3, 4, 5, 6 };
    try std.testing.expectEqual(@as(usize, 0), d.hits(&closed, &out));
    // No thought open in the text: nothing.
    try std.testing.expectEqual(@as(usize, 0), d.hits(&thought, &out));
    // Without `open` the rule reads the whole text: the prompt's copy counts too (60), the same run of 6.
    const all = Dry{ .multiplier = 1, .base = 2, .allowed = 4 };
    try std.testing.expectEqual(@as(usize, 2), all.hits(&ids, &out));
    // Two earlier runs before the same token: the longer one's penalty, wherever it stands.
    for ([_][15]u32{ .{ 1, 2, 3, 4, 5, 6, 7, 80, 3, 4, 5, 6, 7, 81, 82 }, .{ 3, 4, 5, 6, 7, 80, 1, 2, 3, 4, 5, 6, 7, 81, 82 } }) |past| {
        try std.testing.expectEqual(@as(usize, 1), all.hits(&(past ++ [_]u32{ 1, 2, 3, 4, 5, 6 }), &out));
        try std.testing.expectEqual(@as(f32, 4), out[0].by);
    }
    // Only `open` given: from the last one on.
    const since = Dry{ .multiplier = 1, .base = 2, .allowed = 4, .open = open };
    try std.testing.expectEqual(@as(usize, 1), since.hits(&ids, &out));
    try std.testing.expectEqual(@as(usize, 0), since.hits(&thought, &out));
    // Only `close` given: the whole text, until a `close` stands in it.
    const until = Dry{ .multiplier = 1, .base = 2, .allowed = 4, .close = close };
    try std.testing.expectEqual(@as(usize, 2), until.hits(&ids, &out));
    try std.testing.expectEqual(@as(usize, 0), until.hits(&closed, &out));
    // Off.
    try std.testing.expectEqual(@as(usize, 0), (Dry{}).hits(&ids, &out));
    // An `allowed` as large as a usize holds is a repeat no text reaches, not an overflow.
    const huge = Dry{ .multiplier = 1, .base = 2, .allowed = std.math.maxInt(usize) };
    try std.testing.expectEqual(@as(usize, 0), huge.hits(&ids, &out));
}

test "speculative sampling at temperature 0 takes the draft exactly when it is the best" {
    var s = Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(3) };
    const row = testRow(1, false);
    var q: Proposal = .{};
    const head = testRow(1, true);
    const d = s.draft(&head, &q);
    try std.testing.expectEqual(head[0].id, d);
    const got = row[s.speculate(&row, null, d, &q)].id;
    try std.testing.expectEqual(row[0].id, got);
    const q1 = Proposal.one(row[0].id);
    try std.testing.expectEqual(@as(usize, 0), s.speculate(&row, null, row[0].id, &q1));
    const q2 = Proposal.one(row[1].id);
    try std.testing.expectEqual(@as(usize, 0), s.speculate(&row, null, row[1].id, &q2));
}

test "leaving a drawn draft out by its chance biases the tokens" {
    // One row after token 0: the draft is drawn from the head's 3 best, and the row speculates on it.
    const trials = 300_000;
    const row = testRow(0, false);
    const head = testRow(0, true);
    var s = Sampler{ .temperature = 1, .top_k = 4, .top_p = 1, .rng = .init(21) };
    var p: [max_cands]f32 = undefined;
    const n = s.dist(&row, null, &p);
    var want: [test_vocab]f64 = @splat(0);
    for (row[0..n], p[0..n]) |c, w| want[c.id] = w;
    // `drop`: a draft the head gives under 0.3 is left out, and the row draws from p alone.
    for ([_]bool{ false, true }) |drop| {
        var got: [test_vocab]f64 = @splat(0);
        for (0..trials) |_| {
            var q: Proposal = .{};
            const d = s.draft(head[0..3], &q);
            const t = if (drop and q.of(d) < 0.3) row[s.pick(&row, null)].id else row[s.speculate(&row, null, d, &q)].id;
            got[t] += 1;
        }
        var chi: f64 = 0;
        for (want, got) |w, g| {
            if (w == 0) continue;
            chi += (g - w * trials) * (g - w * trials) / (w * trials);
        }
        // At most 4 cells: chi-square's 0.999 point at 3 degrees of freedom is 16.3.
        if (drop) try std.testing.expect(chi > 16.3) else try std.testing.expect(chi < 16.3);
    }
}

test "a draw that rounding leaves past the weights falls on the last with a chance" {
    // At a low temperature the far candidates' weights are 0: `pick`'s draw must not end on them.
    const cands = testCands(8, 10);
    const s = Sampler{ .temperature = 0.1, .top_k = 0, .top_p = 1, .rng = .init(1) };
    var p: [max_cands]f32 = undefined;
    const n = s.dist(&cands, null, &p);
    try std.testing.expectEqual(@as(usize, 8), n);
    try std.testing.expectEqual(@as(f32, 0), p[7]);
    try std.testing.expect(p[Sampler.drawn(p[0..n], 1)] > 0);
}

test "a draw never gives a candidate q gives no chance, and a draft q gave none leaves the row to p" {
    var s = Sampler{ .temperature = 1, .top_k = 0, .top_p = 1, .rng = .init(31) };
    // Weights that sum short of 1, as rounding can leave them: the draw often runs past them all.
    var q = Proposal{ .n = 3 };
    q.ids[0..3].* = .{ 0, 1, 2 };
    q.p[0..3].* = .{ 0.3, 0.3, 0 };
    for (0..10_000) |_| try std.testing.expect(s.drawFrom(&q) != 2);
    // A draft with q 0 on it: the row's token must have p's distribution, not be the draft every time.
    const row = testRow(2, false);
    var p: [max_cands]f32 = undefined;
    const n = s.dist(&row, null, &p);
    var want: [test_vocab]f64 = @splat(0);
    for (row[0..n], p[0..n]) |c, w| want[c.id] = w;
    var zero = Proposal{ .n = 1 };
    zero.ids[0] = row[1].id;
    zero.p[0] = 0;
    const trials = 100_000;
    var got: [test_vocab]f64 = @splat(0);
    for (0..trials) |_| got[row[s.speculate(&row, null, row[0].id, &zero)].id] += 1;
    var chi: f64 = 0;
    for (want, got) |w, g| if (w > 0) {
        chi += (g - w * trials) * (g - w * trials) / (w * trials);
    };
    // 5 cells, 4 degrees of freedom: chi-square's 0.999 point is 18.5.
    try std.testing.expect(chi < 18.5);
}

test "the head's candidates take the request's bans and penalties before a draft is drawn" {
    const head = testRow(1, true);
    const banned = head[0].id;
    var s = Sampler{ .temperature = 1, .top_k = 0, .top_p = 1, .rng = .init(41) };
    s.bias = &.{.{ .id = banned, .by = -std.math.inf(f32) }};
    var q: Proposal = .{};
    s.proposeFor(&head, .{}, &q);
    try std.testing.expectEqual(@as(f32, 0), q.of(banned));
    for (0..1000) |_| try std.testing.expect(s.drawFrom(&q) != banned);
    // A presence penalty on the token seen in the history (here among the drafts before) lowers its chance.
    s.bias = &.{};
    var plain: Proposal = .{};
    s.proposeFor(&head, .{}, &plain);
    s.penalty = .{ .last_n = 4, .presence = 1.5 };
    var after: Proposal = .{};
    s.proposeFor(&head, .{ .a = &.{ 7, 7 }, .b = &.{head[1].id} }, &after);
    try std.testing.expect(after.of(head[1].id) < plain.of(head[1].id));
    // Every candidate banned: nothing to draw.
    var all: [test_vocab]Bias = undefined;
    for (&all, head) |*b, c| b.* = .{ .id = c.id, .by = -std.math.inf(f32) };
    s.bias = &all;
    s.penalty = .{};
    var none: Proposal = .{};
    s.proposeFor(&head, .{}, &none);
    try std.testing.expectEqual(@as(usize, 0), none.n);
}

test "the head's penalties read the text tokens alone, past any picture, as p's do" {
    const head = testRow(1, true);
    var s = Sampler{ .temperature = 1, .top_k = 0, .top_p = 1, .rng = .init(43) };
    s.penalty = .{ .last_n = 3, .repeat = 1.2, .frequency = 0.5, .presence = 1.5 };
    const pic: u32 = 1 << 31 | 99;
    const t = [_]u32{ head[1].id, head[2].id, head[3].id, head[4].id };
    // The history with a picture's rows between and after its text, and the same without them: the same q. The
    // last 3 text tokens are t[1], t[2] (from `a`, past the rows) and t[3] (`b`); t[0] is older.
    var with: Proposal = .{};
    s.proposeFor(&head, .{ .a = &.{ t[0], t[1], pic, pic, t[2], pic, pic, pic }, .b = &.{t[3]} }, &with);
    var without: Proposal = .{};
    s.proposeFor(&head, .{ .a = &.{ t[0], t[1], t[2] }, .b = &.{t[3]} }, &without);
    try std.testing.expectEqual(without.n, with.n);
    try std.testing.expectEqualSlices(u32, without.ids[0..without.n], with.ids[0..with.n]);
    try std.testing.expectEqualSlices(f32, without.p[0..without.n], with.p[0..with.n]);
    // t[0] is out of the window, t[1] in it.
    var plain: Proposal = .{};
    var none = s;
    none.penalty = .{};
    none.proposeFor(&head, .{}, &plain);
    try std.testing.expect(with.of(t[1]) < plain.of(t[1]) * 0.5);
    try std.testing.expect(with.of(t[0]) > plain.of(t[0]));
    // The window's own walk: 2 and 3 text tokens back, past the rows.
    const ids = [_]u32{ 5, 6, pic, pic, 7, pic };
    try std.testing.expectEqual(@as(usize, 1), textTail(&ids, 2).at);
    try std.testing.expectEqual(@as(usize, 2), textTail(&ids, 2).n);
    try std.testing.expectEqual(@as(usize, 0), textTail(&ids, 3).at);
    try std.testing.expectEqual(@as(usize, 3), textTail(&ids, 3).n);
    try std.testing.expectEqual(@as(usize, 0), textTail(&ids, 9).at);
    try std.testing.expectEqual(@as(usize, 3), textTail(&ids, 9).n);
    try std.testing.expectEqual(@as(usize, 6), textTail(&ids, 0).at);
}

test "PERMALLOY_LENIENT_TV bounds how far a lenient row's draw is from the row's own distribution" {
    const before = .{ lenient_tv_knob, knobs_read };
    defer {
        lenient_tv_knob = before[0];
        knobs_read = before[1];
    }
    knobs_read = true;
    var s = Sampler{ .temperature = 1, .top_k = 0, .top_p = 1, .rng = .init(5) };
    const row = testRow(3, false);
    var p: [max_cands]f32 = undefined;
    const n = s.dist(&row, null, &p);
    // A head's proposal that likes the row's weaker tokens: lenient rows then favour them.
    var q = Proposal{ .n = 4 };
    const q_chances = [4]f32{ 0.4, 0.3, 0.2, 0.1 };
    for (0..4) |k| {
        q.ids[k] = row[n - 1 - k].id;
        q.p[k] = q_chances[k];
    }
    var exact: f32 = 0;
    var loose: f32 = 0;
    for (row[0..n], p[0..n]) |c, w| {
        exact += @min(w, q.of(c.id));
        loose += @min(q.of(c.id), w / 0.5);
    }
    const gain = loose - exact;
    try std.testing.expect(gain > 0.1);
    var draw = std.Random.DefaultPrng.init(9);
    const trials = 400_000;
    for ([_]?f32{ null, gain / 2, 0.02 }) |bound| {
        lenient_tv_knob = bound;
        var seen: [max_cands]f64 = @splat(0);
        for (0..trials) |_| {
            var u = draw.random().float(f32);
            var d: u32 = q.ids[q.n - 1];
            for (q.ids[0..q.n], q.p[0..q.n]) |id, w| {
                if (u < w) {
                    d = id;
                    break;
                }
                u -= w;
            }
            seen[s.speculateAt(&row, null, d, &q, 0.5)] += 1;
        }
        var distance: f64 = 0;
        for (seen[0..n], p[0..n]) |c, w| distance += @abs(c / trials - w);
        distance /= 2;
        try std.testing.expectApproxEqAbs(@as(f64, if (bound) |b| @min(b, gain) else gain), distance, 0.006);
    }
}
