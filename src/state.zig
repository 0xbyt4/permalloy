//! Conversation slots and the prefix cache. A request runs in the slot that already holds the longest stretch of its
//! prompt. The per-token histories (attention keys and values, QSA keys) are append-only, so cutting them back is
//! free; the recurrent state (GatedDeltaNet, the n-gram conv's window) is not, so a slot keeps marks of it (copies
//! the GPU makes: tens of megabytes each): one
//! every `interval` tokens, and two near the end of its last prompt. One sits a token before the end, where the
//! next turn of the same conversation (or a retry) picks up: the rendered history of a turn never matches the
//! tokens it was generated as. The other sits `tail` tokens earlier, for the same context under another question.
//! A forward ends where a mark goes, but for one a chunk forward keeps a copy of as it passes: the tail's (up to a
//! block of tokens earlier, and not within its first block), or else the one a token before the end, the chunk
//! then taking the last token too.
const std = @import("std");
const model = @import("model.zig");
const sample = @import("sample.zig");

const gpa = std.heap.page_allocator;

/// How far before a prompt's end its second mark goes: room for a closing question.
const tail = 256;
/// Over a prompt's first `early_span` tokens a periodic mark goes every `early_interval`: a prompt that is cut in its
/// middle, or whose system prompt changes near its end, still shares its start (on the recorded agent chats such a
/// prompt first differed at 6,600 to 7,500 tokens, under the first mark of 8,192, and was read from its start).
const early_span = 8192;
const early_interval = 2048;
/// Tokens of a reply between two of its marks, of which a slot keeps the last two: a follow-up that drops or changes
/// the reply's last tokens picks up from the nearest rather than reading the whole reply again.
const reply_interval = 1024;
/// What a draft costs, in forwards of one token: its pass of the MTP head and its row of the forward.
const draft_cost = 0.4;
/// What a draft copied from the text costs where there are matrix units: only its row of the forward. The other
/// machines keep the cost they were measured with for a draft.
const copy_cost = 0.3;
/// The shortest run of tokens that must repeat for the tokens after its earlier occurrence to be drafted, and how far
/// back the search looks.
const copy_match = 3;
const copy_window = 8192;
/// How far back a run is followed, and the lengths its chances are told apart by: of 3 or 4 tokens, 5 to 7, 8 to 15, more.
const copy_far = 32;
const copy_buckets = 4;
/// A decode forward's time by its rows (1 to `model.slots`), against one row's, as measured on an M5 Pro at 7K tokens:
/// 11.3, 15.4, 19.3 and 23.8 ms, then 0.38 more a row. Only for row counts not timed yet: the slot times what it runs.
const row_ratio = [model.slots]f32{ 1, 1.363, 1.708, 2.106, 2.49, 2.87 };
/// Until it is timed: one row's forward, and a pass of the MTP head against it.
const forward_prior_ms = 11.3;
const draft_ratio = 0.11;

const Mark = struct {
    /// Tokens the state had seen.
    pos: usize,
    periodic: bool,
    /// Made while a reply was decoded (`reply_interval`).
    reply: bool = false,
    state: model.Recurrent,
};

pub const Slot = struct {
    st: model.State,
    /// By position, ascending.
    marks: std.ArrayList(Mark) = .empty,
    /// When a request last ran here.
    used: u64 = 0,
    /// Where the reply's last mark went, or its prompt ended.
    reply_mark: usize = 0,
    /// Decoding: the tokens the MTP head drafted behind the last one taken, which the last forward ran too, and how
    /// many of them have come since. Row `row` of that forward holds the next token's logits.
    drafts: [model.slots - 1]u32 = undefined,
    /// What each draft was drawn from, for speculative sampling (`sample.Sampler.speculate`).
    proposals: [model.slots - 1]sample.Proposal = undefined,
    /// How long a repeat of the text each draft goes on with, in tokens with the draft (0: none): the draft is the
    /// token that followed the longest earlier run of the tokens before it (`copied`), and so were the drafts before
    /// it. `sample.share` holds such a draft to all of q.
    repeats: [model.slots - 1]usize = @splat(0),
    /// The request's sampler while it decodes here: above temperature 0 the head's drafts are drawn by it, not
    /// taken greedily.
    sampler: ?*sample.Sampler = null,
    drafted: usize = 0,
    row: usize = 0,
    /// How often a draft has come when those before it did, by its place in a run: a moving average, of the MTP
    /// head's drafts and of those copied from the text. `copying`: the drafts of the last forward were copied.
    comes: [model.slots - 1]f32 = @splat(0.8),
    copy_comes: [copy_buckets][model.slots - 1]f32 = .{ @splat(0.3), @splat(0.5), @splat(0.75), @splat(0.9) },
    copying: bool = false,
    bucket: usize = 0,
    /// The text's own next tokens behind the last forward's token where its drafts were the head's (`shadow_n` of
    /// them; `shadow_live` until one has not come): each row the head's drafts reach says whether the copy would
    /// have come there too, so `copy_comes` follows the text while the head drafts (`Model.copy_rows`).
    shadow: [model.slots - 1]u32 = undefined,
    shadow_n: usize = 0,
    shadow_live: bool = false,
    /// How often the head's drafts have come where the text had drafts of its own to give, by the repeat's bucket:
    /// the head against the copy on the same ground (over all text, `comes` puts the head too low there). And the
    /// forwards whose drafts were the text's since the head last drafted in their place.
    head_comes: [copy_buckets][model.slots - 1]f32 = @splat(@splat(0.9)),
    copy_runs: usize = 0,
    /// Moving averages of the slot's decode forwards' times by rows (0: not timed yet) and of a pass of the MTP head,
    /// in ms; the draft count is the one that makes the most tokens a millisecond by them (`fastest`).
    forward_ms: [model.slots]f32 = @splat(0),
    draft_ms: f32 = 0,
    /// How often a head draft comes by its chance under the head (tenths): a moving average, from the rates measured
    /// on prose (`draftStepwise`). And the expected rate of the first draft of a run, as those predict it, over the
    /// runs that made one.
    by_chance: [10]f32 = .{ 0.3, 0.45, 0.5, 0.55, 0.57, 0.58, 0.6, 0.65, 0.7, 0.9 },
    first_comes: f32 = 0.8,
    /// Each draft's chance under the head that drew it and the head's best chance, for MOTE_DRAFTLOG.
    chance: [model.slots - 1]f32 = undefined,
    top_chance: [model.slots - 1]f32 = undefined,
    /// MOTE_TWIN (bench, `twin`): a spare copy of the recurrent state, and the 1-row forwards' logits rows.
    twin_save: ?model.Recurrent = null,
    twin_rows: []f32 = &.{},
    /// Runs of drafts, drafts made and drafts that came, over the slot's life.
    runs: usize = 0,
    made: usize = 0,
    came: usize = 0,

    /// Runs the next tokens of `prompt` the slot does not hold yet, one forward's worth: false once it holds them
    /// all, the last forward's logits (its last row's) the first new token's.
    pub fn prefill(self: *Slot, md: *model.Model, prompt: []const u32, interval: usize) !bool {
        const at = self.st.ids.items.len;
        if (at == prompt.len) {
            self.reply_mark = at;
            return false;
        }
        self.drafted = 0;
        self.row = 0;
        // A forward ends where a mark goes: the next multiple of `interval`, a token before the end, and `tail`
        // before that unless it is a chunk forward, which keeps the state at its last block boundary up to there
        // (none: no mark, the forward's start being that close). A chunk forward to the end with no tail's mark in
        // it keeps the state a token before the end, and takes the last token too.
        const every = if (at < early_span and early_interval < interval) early_interval else interval;
        var end = @min(at + md.chunk_rows, (at / every + 1) * every, prompt.len);
        const last = prompt.len - 1;
        const stop = last -| tail;
        const fold = end == prompt.len and last - at > model.max_rows and stop <= at;
        if (at < last and !fold) end = @min(end, last);
        var keep: usize = if (fold) last - at else 0;
        if (at < stop and stop < end) {
            if (end - at > model.max_rows) keep = (stop - at) / model.gdn_block * model.gdn_block else end = stop;
        }
        try md.forward(&self.st, prompt[at..end], keep, end == prompt.len);
        if (keep != 0) try self.mark(md, false, at + keep, md.kept());
        if (end == last or end == stop or end % every == 0) {
            try self.mark(md, end % every == 0 and end != last and end != stop, end, self.st.recurrent(md, self.st.cur));
        }
        return true;
    }

    /// Takes `token`, the next of the reply: row `row` of the model's logits is then the token's after it. With an
    /// MTP head, the head drafts the tokens to follow and one forward runs the token and its drafts; a token that
    /// then comes as drafted has been run, the state after it in the slot after.
    /// `md` is a `*model.Model`, or a stand-in with the same fields and functions (the tests' fake model).
    pub fn next(self: *Slot, md: anytype, token: u32) !void {
        const st = &self.st;
        if (comptime @TypeOf(md) == *model.Model) {
            if (st.ids.items.len >= self.reply_mark + reply_interval) try self.markReply(md);
        }
        if (self.row < self.drafted) {
            const came = stands(self.drafts[self.row], token);
            if (md.draft_log and !self.copying) {
                std.debug.print("draftlog {d} {d:.4} {d:.4} {d}\n", .{ self.row + 1, self.chance[self.row], self.top_chance[self.row], @intFromBool(came) });
            }
            const rate = if (self.copying) &self.copy_comes[self.bucket][self.row] else &self.comes[self.row];
            rate.* += (@as(f32, @floatFromInt(@intFromBool(came))) - rate.*) / 16;
            if (self.row < self.shadow_n) {
                const head_rate = &self.head_comes[self.bucket][self.row];
                head_rate.* += (@as(f32, @floatFromInt(@intFromBool(came))) - head_rate.*) / 16;
                if (self.shadow_live) {
                    const hit = self.shadow[self.row] == token;
                    const copy_rate = &self.copy_comes[self.bucket][self.row];
                    copy_rate.* += (@as(f32, @floatFromInt(@intFromBool(hit))) - copy_rate.*) / 16;
                    self.shadow_live = hit;
                }
            }
            if (!self.copying) {
                const bin = &self.by_chance[chanceBin(self.chance[self.row])];
                bin.* += (@as(f32, @floatFromInt(@intFromBool(came))) - bin.*) / 32;
            }
            if (came and !self.copying and model.clock.on) {
                model.clock.came += 1;
                if (model.bench) {
                    for (model.shortlists, &model.clock.short_came) |l, *c| {
                        c.* += @intFromBool(!model.inShortlist(l, token, st.ids.items, &.{}));
                    }
                }
            }
            if (came) {
                self.row += 1;
                self.came += 1;
                st.cur += 1;
                return st.ids.append(md.gpa, token);
            }
        }
        var ids: [model.slots]u32 = undefined;
        ids[0] = token;
        // The drafts come from the MTP head, or from the text where it repeats (an edit, a quote, a list): from
        // whichever makes more tokens a forward's time, the copy having no pass of the head to pay for.
        var copy: [model.slots - 1]u32 = undefined;
        const match = copied(st.ids.items, token, &copy, if (md.copy_rows) md.copy_window else copy_window);
        const found = match.n;
        self.bucket = match.bucket;
        const room = @min(if (md.max_rows != 0) md.max_rows else md.slots, md.slots, md.ctx - st.ids.items.len);
        const no_copy = !md.copy_drafts;
        var n: usize = 1;
        self.runs += 1;
        if (!model.bench or md.policy == .fixed) {
            // The product's policy: a forward of `draft_rows` rows (2: the token and one draft) whenever there is
            // room. The draft is copied from the text where a copy makes more tokens a millisecond than the head's
            // draft (no pass of the head to pay for), else it is the head's. Without the head, a copy or none.
            const limit = @min(room, md.draft_rows);
            const by_head = if (!md.hp.mtp or limit < 2) Plan{ .n = 1, .rate = 1 } else self.fastest(&self.comes, self.draftMs(), limit);
            const by_copy = if (no_copy or limit < 2) Plan{ .n = 1, .rate = 0 } else self.fastest(&self.copy_comes[self.bucket], 0, @min(limit, 1 + found));
            self.copying = by_copy.n > 1 and by_copy.rate > by_head.rate;
            n = if (self.copying) by_copy.n else if (md.hp.mtp) limit else 1;
        } else {
            const dyn = md.dev.dynamicCaching();
            const old = md.policy == .old;
            const by_head = if (!md.hp.mtp) Plan{ .n = 1, .rate = 1 } else if (old) plan(&self.comes, if (dyn) draft_cost else 0.52, room) else self.fastest(&self.comes, self.draftMs(), room);
            const by_copy = if (no_copy) Plan{ .n = 1, .rate = 0 } else if (old) plan(&self.copy_comes[self.bucket], if (dyn) copy_cost else 0.52, @min(room, 1 + found)) else self.fastest(&self.copy_comes[self.bucket], 0, @min(room, 1 + found));
            self.copying = by_copy.rate > by_head.rate;
            n = if (self.copying) by_copy.n else by_head.n;
            // Every so often one more is made all the same: its chance is only known from trying.
            if (self.runs % 16 == 0 and n < (if (self.copying) @min(room, 1 + found) else if (md.hp.mtp) room else 1)) n += 1;
        }
        const forced = md.forcedRows();
        if (forced != 0 and md.hp.mtp) {
            n = @max(1, @min(forced, room));
            self.copying = false;
            if (md.copy_rows and !no_copy and found != 0) {
                // The rows are set; whose drafts fill them is not. The text's are free where it repeats (no pass of
                // the head), and may go on to every row the forward has.
                const by_head = self.fastest(&self.head_comes[self.bucket], self.draftMs(), n);
                const by_copy = self.fastest(&self.copy_comes[self.bucket], 0, @min(room, 1 + found));
                self.copying = by_copy.n > 1 and by_copy.rate > by_head.rate;
                // Every eighth such forward the head drafts all the same: its rate there is only known from trying.
                if (self.copying) {
                    self.copy_runs += 1;
                    if (self.copy_runs % 8 == 0) self.copying = false;
                }
                if (self.copying) n = by_copy.n;
            }
        }
        const drawn = if (self.sampler) |sp| md.speculative and sp.temperature > 0 else false;
        const stepwise = model.bench and md.policy == .stepwise and md.hp.mtp and !self.copying and forced == 0;
        // MOTE_CHAIN (bench) or the speed build's profile: the chance that the drafts made so far all come, by the head's chances for them.
        var chain: f32 = 1;
        if (self.copying) {
            @memcpy(ids[1..n], copy[0 .. n - 1]);
            for (1..n) |i| self.proposals[i - 1] = .one(ids[i]);
        } else if (stepwise) {
            n = try self.draftStepwise(md, &ids, room, drawn);
        } else for (1..n) |i| {
            const t0 = @TypeOf(md.*).nowMs();
            if (drawn) {
                var cands: [sample.max_cands]model.Cand = undefined;
                const got = try md.draftCands(st, ids[i - 1], i - 1, &cands);
                self.sampler.?.proposeFor(cands[0..got], .{ .a = st.ids.items, .b = ids[0..i] }, &self.proposals[i - 1]);
                if (self.proposals[i - 1].n == 0) {
                    n = i;
                    break;
                }
                ids[i] = self.sampler.?.drawFrom(&self.proposals[i - 1]);
            } else {
                ids[i] = try md.draft(st, ids[i - 1], i - 1);
                self.proposals[i - 1] = .one(ids[i]);
            }
            average(&self.draft_ms, @floatCast(@TypeOf(md.*).nowMs() - t0));
            self.chance[i - 1] = self.proposals[i - 1].of(ids[i]);
            self.top_chance[i - 1] = self.proposals[i - 1].p[0];
            if (model.clock.on) {
                model.clock.made += 1;
                if (model.bench) {
                    for (model.shortlists, &model.clock.short_made) |l, *c| {
                        c.* += @intFromBool(!model.inShortlist(l, ids[i], st.ids.items, ids[0..i]));
                    }
                }
            }
            // No more drafts behind a run that is unlikely to come. Whether one more is made depends on the drafts
            // before it only, and every draft made is verified: the sampling stays exact.
            if (md.chain > 0) {
                chain *= self.chance[i - 1];
                if (chain < md.chain and i + 1 < n) {
                    n = i + 1;
                    break;
                }
            }
        }
        // While the head drafts, the text's tokens behind this one are scored against the tokens that come.
        self.shadow_n = if (md.copy_rows and !self.copying and !no_copy) @min(found, n - 1) else 0;
        @memcpy(self.shadow[0..self.shadow_n], copy[0..self.shadow_n]);
        self.shadow_live = self.shadow_n != 0;
        // The drafts that go on with the text's repeat (the head's too, not only the copied ones), and how long it is.
        var run = match.run;
        for (1..n) |i| {
            run = if (run != 0 and i - 1 < found and ids[i] == copy[i - 1]) run + 1 else 0;
            self.repeats[i - 1] = run;
        }
        const twin = if (comptime @TypeOf(md) == *model.Model) model.bench and md.twin and n == 2 else false;
        if (twin) try self.twinRows(md, ids[0..2]);
        const t0 = @TypeOf(md.*).nowMs();
        try md.forward(st, ids[0..n], 0, true);
        average(&self.forward_ms[n - 1], @floatCast(@TypeOf(md.*).nowMs() - t0));
        if (twin) self.twinCompare(md, st.ids.items.len - 2);
        // The drafts stand once they come.
        st.ids.shrinkRetainingCapacity(st.ids.items.len - (n - 1));
        st.cur = 0;
        @memcpy(self.drafts[0 .. n - 1], ids[1..n]);
        self.drafted = n - 1;
        self.made += n - 1;
        self.row = 0;
    }

    const Plan = struct { n: usize, rate: f32 };

    /// MOTE_TWIN (bench): runs `ids` (the token and its draft) as two forwards of one row from the slot's state, keeps
    /// each one's logits, and puts the state back as it was: the 2-row forward that follows starts from the same
    /// state, so its rows can be compared with these (`twinCompare`). The 2-row forward overwrites the keys, values
    /// and head history the 1-row forwards wrote.
    fn twinRows(self: *Slot, md: *model.Model, ids: []const u32) !void {
        const st = &self.st;
        const vocab = md.hp.vocab;
        if (self.twin_save == null) {
            self.twin_save = .{ .gdn = try md.dev.buffer(md.hp.gdnState()), .hist = try md.dev.buffer(md.hp.histBytes()) };
            self.twin_rows = try gpa.alloc(f32, 2 * vocab);
        }
        const pos = st.ids.items.len;
        const cur = st.cur;
        md.copyRecurrent(self.twin_save.?, st.recurrent(md, cur));
        for (ids, 0..) |id, m| {
            try md.forward(st, &.{id}, 0, true);
            @memcpy(self.twin_rows[m * vocab ..][0..vocab], md.logitsRow(0));
        }
        st.ids.shrinkRetainingCapacity(pos);
        md.copyRecurrent(st.recurrent(md, cur), self.twin_save.?);
        st.cur = cur;
    }

    /// MOTE_TWIN: each row of the 2-row forward just run against the 1-row forward of the same token on the same
    /// state. A line a row: `twin <position> <row> <logits whose bits differ> <max |diff|> <argmax 1-row> <argmax
    /// 2-row> <1-row gap between its best two logits>`.
    fn twinCompare(self: *Slot, md: *model.Model, pos: usize) void {
        const vocab = md.hp.vocab;
        for (0..2) |m| {
            const one = self.twin_rows[m * vocab ..][0..vocab];
            const two = md.logitsRow(m);
            var differ: usize = 0;
            var worst: f32 = 0;
            var a1: usize = 0;
            var a2: usize = 0;
            var second: f32 = -std.math.inf(f32);
            for (one, two, 0..) |x, y, i| {
                if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
                    differ += 1;
                    worst = @max(worst, @abs(x - y));
                }
                if (x > one[a1]) {
                    second = one[a1];
                    a1 = i;
                } else if (i != a1 and x > second) second = x;
                if (y > two[a2]) a2 = i;
            }
            std.debug.print("twin {d} {d} {d} {e} {d} {d} {d:.5}\n", .{ pos + m, m, differ, worst, a1, a2, one[a1] - second });
        }
    }

    /// The draft count (as a run's tokens, 1 to `limit`) that makes the most tokens a millisecond: a run of n has 1 +
    /// sum over k < n of the chance that the first k drafts all come, and costs the forward of n rows and n - 1
    /// drafts of `draft` ms each. The rate is in tokens a forward of one row's time, as `plan`'s.
    fn fastest(self: *const Slot, comes: []const f32, draft: f32, limit: usize) Plan {
        const one = self.forwardMs(1);
        var chance: f32 = 1;
        var tokens: f32 = 1;
        var out = Plan{ .n = 1, .rate = 1 };
        var n: usize = 2;
        while (n <= limit) : (n += 1) {
            chance *= comes[n - 2];
            tokens += chance;
            const rate = tokens * one / (self.forwardMs(n) + @as(f32, @floatFromInt(n - 1)) * draft);
            if (rate > out.rate) out = .{ .n = n, .rate = rate };
        }
        return out;
    }

    /// The head's drafts behind `ids[0]`, one at a time, into `ids[1..]`: the run's rows. A draft's chance under the
    /// head says how likely it is to come (`by_chance`, measured as the slot goes) far better than its place in the run:
    /// on prose, a draft the head gives 0.9 or more comes 0.92 of the time, one under 0.1 comes 0.39. So the run
    /// goes on while one more draft, at the chance the run's drafts have come at that place (`comes`) times the chance
    /// that all those before it come, adds tokens faster than the run makes them. Greedy drafts are then cut to the
    /// prefix that makes the most tokens a millisecond, the time of the drafts made counted either way; drawn drafts
    /// all stay (see the end). A first draft is
    /// made only while the first drafts made lately were worth it (`first_comes`), and every 16th run all the same.
    fn draftStepwise(self: *Slot, md: anytype, ids: *[model.slots]u32, room: usize, drawn: bool) !usize {
        const st = &self.st;
        const draft = self.draftMs();
        const one = self.forwardMs(1);
        // A first draft pays when it comes more often than its row and its pass cost against a forward of one row.
        if (room < 2) return 1;
        if (self.first_comes * one < self.forwardMs(2) - one + draft and self.runs % 16 != 0) return 1;
        var tokens: [model.slots]f32 = undefined;
        tokens[0] = 1;
        var chance: f32 = 1;
        var k: usize = 0;
        while (k + 1 < room) {
            // One more: worth it while what it adds beats the run's rate so far.
            if (k > 0) {
                const gain = chance * self.comes[k];
                const time = self.forwardMs(k + 1) + @as(f32, @floatFromInt(k)) * draft;
                if (gain * time < tokens[k] * (self.forwardMs(k + 2) - self.forwardMs(k + 1) + draft)) break;
            }
            const t0 = @TypeOf(md.*).nowMs();
            const i = k + 1;
            if (drawn) {
                var cands: [sample.max_cands]model.Cand = undefined;
                const got = try md.draftCands(st, ids[i - 1], i - 1, &cands);
                const q = &self.proposals[i - 1];
                self.sampler.?.proposeFor(cands[0..got], .{ .a = st.ids.items, .b = ids[0..i] }, q);
                average(&self.draft_ms, @floatCast(@TypeOf(md.*).nowMs() - t0));
                // Before the draw: the chance this draft comes as q predicts it (each token's chance under q, through
                // `by_chance`, weighted by q). The draft goes into the forward only if that pays its row, the head's
                // pass being spent either way. This looks at q, not at the draft, so it keeps the sampling exact.
                var expected: f32 = 0;
                for (q.p[0..q.n]) |w| expected += w * self.by_chance[chanceBin(w)];
                // Every candidate banned: nothing to draw.
                if (q.n == 0) break;
                if (i == 1) self.first_comes += (expected - self.first_comes) / 16;
                const time = self.forwardMs(i) + @as(f32, @floatFromInt(i)) * draft;
                if (chance * expected * time < tokens[k] * (self.forwardMs(i + 1) - self.forwardMs(i))) break;
                ids[i] = self.sampler.?.drawFrom(q);
            } else {
                ids[i] = try md.draft(st, ids[i - 1], i - 1);
                self.proposals[i - 1] = .one(ids[i]);
            }
            if (!drawn) average(&self.draft_ms, @floatCast(@TypeOf(md.*).nowMs() - t0));
            self.chance[i - 1] = self.proposals[i - 1].of(ids[i]);
            self.top_chance[i - 1] = self.proposals[i - 1].p[0];
            if (model.clock.on) {
                model.clock.made += 1;
                if (model.bench) {
                    for (model.shortlists, &model.clock.short_made) |l, *c| {
                        c.* += @intFromBool(!model.inShortlist(l, ids[i], st.ids.items, ids[0..i]));
                    }
                }
            }
            // After the draw, the drawn draft's own chance conditions only the choice of the next draw.
            const comes = self.by_chance[chanceBin(self.chance[i - 1])];
            if (i == 1 and !drawn) self.first_comes += (comes - self.first_comes) / 16;
            chance *= comes;
            tokens[i] = tokens[i - 1] + chance;
            k = i;
        }
        // Drafts drawn for speculative sampling all go into the forward. A draft left out for its value (its chance
        // under the head, or the drafts after it) would bias the tokens: the acceptance rule is exact only for a draft
        // that is verified whatever it is. Whether to draw one more may depend on the drafts before; leaving one out
        // may not. Greedy drafts, and drafts that stand only when the row's own draw gives them, may be left out.
        if (drawn) return k + 1;
        // The prefix of the drafts made that makes the most tokens a millisecond.
        const made: f32 = @floatFromInt(k);
        var keep: usize = 0;
        var best_rate: f32 = 0;
        for (0..k + 1) |m| {
            const rate = tokens[m] / (self.forwardMs(m + 1) + made * draft);
            if (rate > best_rate) {
                best_rate = rate;
                keep = m;
            }
        }
        return keep + 1;
    }

    fn chanceBin(chance: f32) usize {
        return @min(9, @as(usize, @intFromFloat(@max(0, chance) * 10)));
    }

    /// A forward of `rows` rows, in ms: as timed, else from the nearest row count timed (or the prior) by `row_ratio`.
    fn forwardMs(self: *const Slot, rows: usize) f32 {
        if (self.forward_ms[rows - 1] != 0) return self.forward_ms[rows - 1];
        var near: ?usize = null;
        for (self.forward_ms, 1..) |ms, r| {
            if (ms == 0) continue;
            if (near == null or @abs(@as(isize, @intCast(r)) - @as(isize, @intCast(rows))) < @abs(@as(isize, @intCast(near.?)) - @as(isize, @intCast(rows)))) near = r;
        }
        const r = near orelse return forward_prior_ms * row_ratio[rows - 1];
        return self.forward_ms[r - 1] * row_ratio[rows - 1] / row_ratio[r - 1];
    }

    fn draftMs(self: *const Slot) f32 {
        return if (self.draft_ms != 0) self.draft_ms else draft_ratio * self.forwardMs(1);
    }

    /// A moving average over about the last 8 values; the first value starts it.
    fn average(avg: *f32, value: f32) void {
        avg.* = if (avg.* == 0) value else avg.* + (value - avg.*) / 8;
    }

    /// How many tokens a run has with a source of drafts that come as often as `comes` says (those before one too),
    /// each costing `cost` forwards of one token, at most `limit` tokens: one more draft is worth its cost while the
    /// chance that it comes beats the tokens a forward's time the run makes without it. And the tokens a forward's time
    /// that makes.
    fn plan(comes: []const f32, cost: f32, limit: usize) Plan {
        var chance: f32 = 1;
        var tokens: f32 = 1;
        var time: f32 = 1;
        var n: usize = 1;
        while (n < limit) : (n += 1) {
            chance *= comes[n - 1];
            if (chance * time < cost * tokens) break;
            tokens += chance;
            time += cost;
        }
        return .{ .n = n, .rate = tokens / time };
    }

    /// The tokens that followed the longest earlier run of the text's last tokens (those of `ids` and `token`), the
    /// latest of the longest, up to `out.len` of them, into `out`: how many, and how long the run is (`run`, in tokens,
    /// at most `copy_far`), also as the bucket its chance of coming is kept in: a repeat of a few tokens is a phrase
    /// that happens, one of many is a quote.
    fn copied(ids: []const u32, token: u32, out: []u32, window: usize) struct { n: usize, bucket: usize, run: usize = 0 } {
        var best: usize = 0;
        var from: usize = 0;
        // The latest token has nothing after it yet: the earlier runs end before it.
        var at = ids.len -| 2;
        const stop = ids.len -| window;
        // `ids[at]` would be the run's last token; the run goes back from it as far as the text before does.
        while (at > stop and best < copy_far) : (at -= 1) {
            if (ids[at - 1] != ids[ids.len - 1] or ids[at] != token) continue;
            var len: usize = 2;
            while (len < copy_far and at >= len and ids[at - len] == ids[ids.len - len]) len += 1;
            if (len > best) {
                best = len;
                from = at + 1;
            }
        }
        if (best < copy_match) return .{ .n = 0, .bucket = 0 };
        // Text only: a picture's id is no token a reply can have, and it would run as a draft it is not.
        var n: usize = 0;
        while (n < @min(ids.len - from, out.len) and !model.isImage(ids[from + n])) n += 1;
        if (n == 0) return .{ .n = 0, .bucket = 0 };
        @memcpy(out[0..n], ids[from..][0..n]);
        return .{ .n = n, .bucket = if (best < 5) 0 else if (best < 8) 1 else if (best < 16) 2 else 3, .run = best };
    }

    /// Keeps `state`, the recurrent state after `pos` tokens.
    fn mark(self: *Slot, md: *model.Model, periodic: bool, pos: usize, state: model.Recurrent) !void {
        if (self.marks.items.len > 0 and self.marks.getLast().pos == pos) return;
        // The marks near the end of the prompt before have served: the older one's memory goes to this one.
        var near: usize = 0;
        for (self.marks.items) |old| near += @intFromBool(!old.periodic);
        const reused = if (!periodic and near >= 2) for (self.marks.items, 0..) |old, i| {
            if (!old.periodic) break self.marks.orderedRemove(i).state;
        } else null else null;
        const m = Mark{ .pos = pos, .periodic = periodic, .state = reused orelse .{
            .gdn = try md.dev.buffer(md.hp.gdnState()),
            .hist = try md.dev.buffer(md.hp.histBytes()),
        } };
        md.copyRecurrent(m.state, state);
        try self.marks.append(gpa, m);
    }

    /// Keeps the recurrent state after the tokens the slot holds, a reply's: the oldest of two such marks gives its
    /// memory to this one.
    fn markReply(self: *Slot, md: *model.Model) !void {
        const pos = self.st.ids.items.len;
        var replies: usize = 0;
        for (self.marks.items) |m| replies += @intFromBool(m.reply);
        const reused = if (replies >= 2) for (self.marks.items, 0..) |m, i| {
            if (m.reply) break self.marks.orderedRemove(i).state;
        } else null else null;
        // Periodic: the prompt-end marks' reuse in `mark` leaves it be.
        const m = Mark{ .pos = pos, .periodic = true, .reply = true, .state = reused orelse .{
            .gdn = try md.dev.buffer(md.hp.gdnState()),
            .hist = try md.dev.buffer(md.hp.histBytes()),
        } };
        md.copyRecurrent(m.state, self.st.recurrent(md, self.st.cur));
        try self.marks.append(gpa, m);
        self.reply_mark = pos;
    }

    /// Cuts the slot back to its last state at or before `keep` tokens, unless it holds no more than that.
    fn rewind(self: *Slot, md: *model.Model, keep: usize) void {
        while (self.marks.items.len > 0 and self.marks.getLast().pos > keep) {
            const m = self.marks.pop().?;
            m.state.gdn.deinit();
            m.state.hist.deinit();
        }
        if (self.st.ids.items.len <= keep) return;
        const m = self.marks.getLastOrNull();
        self.st.restore(md, if (m) |x| x.state else null, if (m) |x| x.pos else 0);
    }
};

pub const max_slots = 4;

pub const Cache = struct {
    md: *model.Model,
    slots: [max_slots]?Slot = @splat(null),
    /// The slots in use, the first `count` (`--slots`).
    count: usize = max_slots,
    clock: u64 = 0,
    /// Tokens between periodic marks: 8,192, more where the context would take over 16 of them.
    interval: usize,

    pub fn init(md: *model.Model) Cache {
        return .{ .md = md, .interval = @max(8192, md.ctx / 16) };
    }

    /// Runs the first `count` slots once, the first over a full forward: a slot's buffers, its marks' and the
    /// weights are slow the first time the GPU takes them, which is now rather than in a request. A slot left out
    /// takes its memory when a conversation first needs it.
    pub fn warm(self: *Cache, count: usize) !void {
        const ids = try gpa.alloc(u32, @min(self.md.chunk_rows + 1, self.md.ctx));
        defer gpa.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(1000 + 7 * i);
        for (self.slots[0..count], 0..) |*s, i| {
            s.* = .{ .st = try model.State.init(self.md) };
            while (try s.*.?.prefill(self.md, if (i == 0) ids else ids[0..2], self.interval)) {}
            s.*.?.rewind(self.md, 0);
        }
    }

    /// Cuts every slot back to before its first token of id `id`: an image whose rows the model no longer keeps. A
    /// later prompt that holds another picture under the same id then cannot resume from this one's rows.
    pub fn forget(self: *Cache, id: u32) void {
        for (&self.slots) |*s| if (s.*) |*slot| {
            if (std.mem.indexOfScalar(u32, slot.st.ids.items, id)) |at| slot.rewind(self.md, at);
        };
    }

    /// The slot to run `prompt` in, cut back to the longest stretch of the prompt it can resume from: the one
    /// sharing the longest prefix when that is over half the prompt, else the one unused longest (a side request
    /// does not evict the conversation it interrupts). `want` (a request's `id_slot`) names the slot instead, if
    /// there is such a one: a side request that shares most of its prompt with the conversation (a review of it)
    /// would otherwise take the conversation's slot and cut it back.
    pub fn acquire(self: *Cache, prompt: []const u32, want: ?usize) !*Slot {
        var shared: [4]usize = undefined;
        var best: usize = 0;
        var oldest: usize = 0;
        for (self.slots[0..self.count], 0..) |*s, i| {
            shared[i] = if (s.*) |x| std.mem.indexOfDiff(u32, x.st.ids.items, prompt) orelse prompt.len else 0;
            if (shared[i] > shared[best]) best = i;
            if ((if (s.*) |x| x.used else 0) < (if (self.slots[oldest]) |x| x.used else 0)) oldest = i;
        }
        const at = if (want != null and want.? < self.count) want.? else if (2 * shared[best] > prompt.len) best else oldest;
        if (self.slots[at] == null) self.slots[at] = .{ .st = try model.State.init(self.md) };
        const slot = &self.slots[at].?;
        self.clock += 1;
        slot.used = self.clock;
        // A token is always left to run: its logits are the reply's first.
        slot.rewind(self.md, @min(shared[at], prompt.len - 1));
        return slot;
    }
};

/// The accept rule of a verify forward: a draft stands when the token sampled from the forward's row for its place
/// is the draft itself. That row is the model's distribution after the tokens that stood before it, and the token is
/// drawn from it as it would be without drafts (the same sampler, one random draw a token), so drafting changes
/// which tokens a forward runs, never which tokens come: at temperature 0 and at any other.
pub fn stands(draft: u32, sampled: u32) bool {
    return draft == sampled;
}

test "drafts never change the tokens that come" {
    const vocab = 6;
    // A made-up model: the distribution of the next token depends on the last one.
    const Target = struct {
        fn sample(last: u32, u: f32) u32 {
            var w: [vocab]f32 = undefined;
            var total: f32 = 0;
            for (&w, 0..) |*x, i| {
                x.* = @floatFromInt(1 + (last * 7 + @as(u32, @intCast(i)) * 3) % 5);
                total += x.*;
            }
            var acc: f32 = 0;
            for (w, 0..) |x, i| {
                acc += x / total;
                if (u < acc) return @intCast(i);
            }
            return vocab - 1;
        }
    };
    const len = 64;
    var stood: usize = 0;
    for (0..300) |trial| {
        // Without drafts: one draw a token.
        var plain_rng = std.Random.DefaultPrng.init(trial);
        var plain: [len]u32 = undefined;
        var last: u32 = 0;
        for (&plain) |*t| {
            t.* = Target.sample(last, plain_rng.random().float(f32));
            last = t.*;
        }
        // With drafts from an unrelated guesser: a forward runs the last token and up to 3 drafts; row j samples
        // from the distribution after draft j - 1 (the last token for j = 0), and a row counts only while every
        // draft before it stood.
        var rng = std.Random.DefaultPrng.init(trial);
        var guess = std.Random.DefaultPrng.init(trial + 1000);
        var out: [len]u32 = undefined;
        var n: usize = 0;
        last = 0;
        while (n < len) {
            var drafts: [3]u32 = undefined;
            const k = guess.random().uintAtMost(usize, 3);
            for (drafts[0..k], 0..) |*d, j| d.* = if (guess.random().boolean()) Target.sample(if (j == 0) last else drafts[j - 1], 0.5) else guess.random().uintLessThan(u32, vocab);
            var j: usize = 0;
            while (n < len) : (j += 1) {
                const before = if (j == 0) last else drafts[j - 1];
                const t = Target.sample(before, rng.random().float(f32));
                out[n] = t;
                n += 1;
                last = t;
                if (j == k or !stands(drafts[j], t)) break;
                stood += 1;
            }
        }
        try std.testing.expectEqualSlices(u32, &plain, &out);
    }
    // The drafts did stand, often: the test ran forwards of several tokens.
    try std.testing.expect(stood > 1000);
}

test "the draft count makes the most tokens a millisecond, and none when drafts rarely come" {
    var slot: Slot = .{ .st = undefined };
    // The times measured at 7K: 11.3, 15.4, 19.3 and 23.8 ms for 1 to 4 rows; a draft 1.25 ms.
    slot.forward_ms = .{ 11.3, 15.4, 19.3, 23.8, 0, 0 };
    // 0.7 a draft: 2 rows make 1.7 tokens in 16.65 ms (0.102 a ms), 3 rows 2.19 in 21.8 (0.100).
    try std.testing.expectEqual(@as(usize, 2), slot.fastest(&@as([model.slots - 1]f32, @splat(0.7)), 1.25, 4).n);
    // 0.78: 3 rows make 2.39 tokens in 21.8 ms (0.110 a ms), more than 2 rows (0.107) or 4 (0.104).
    try std.testing.expectEqual(@as(usize, 3), slot.fastest(&@as([model.slots - 1]f32, @splat(0.78)), 1.25, 4).n);
    // 0.3: a draft is not worth its time (1.3 tokens in 16.65 ms against 1 in 11.3).
    try std.testing.expectEqual(@as(usize, 1), slot.fastest(&@as([model.slots - 1]f32, @splat(0.3)), 1.25, 4).n);
    // A row count not timed yet comes from the nearest timed one by the ratios measured: 5 rows from 4.
    try std.testing.expectApproxEqAbs(@as(f32, 23.8 * 2.49 / 2.106), slot.forwardMs(5), 1e-3);
}

// The slot loop over a fake model: the real `Slot.next` and `draftStepwise`, with `api.Run.next`'s row logic.
const RH = struct {
    const V = 5;
    const prompt = [_]u32{ 0, 1, 2, 3, 0, 1 };
    const L = 4;
    const cells = V * V * V * V;
    const presence: f32 = 0.7;
    const last_n = 3;

    fn better(_: void, a: model.Cand, b: model.Cand) bool {
        return a.logit > b.logit or (a.logit == b.logit and a.id < b.id);
    }
    /// The target's row after (prev, cur), with a presence penalty over `window`, best first.
    fn target(prev: u32, cur: u32, win: []const u32) [V]model.Cand {
        var out: [V]model.Cand = undefined;
        for (&out, 0..) |*c, i| {
            const k: u32 = @intCast(i);
            const raw: f32 = @floatFromInt((prev * 3 + cur * 5 + k * 7 + prev * k) % 9);
            var l = raw * 0.45;
            if (std.mem.indexOfScalar(u32, win, k) != null) l -= presence;
            c.* = .{ .id = k, .logit = l };
        }
        std.mem.sort(model.Cand, &out, {}, better);
        return out;
    }
    /// The head: sees only the last token (and its place in the chain), no penalty.
    fn head(prev: u32, token: u32, ahead: usize) [V]model.Cand {
        var out: [V]model.Cand = undefined;
        for (&out, 0..) |*c, i| {
            const k: u32 = @intCast(i);
            const raw: f32 = @floatFromInt((prev * 3 + token * 5 + k * 7 + prev * k) % 9);
            const noise: f32 = @floatFromInt((token * 2 + k * 3 + @as(u32, @intCast(ahead))) % 3);
            c.* = .{ .id = k, .logit = raw * 0.5 + noise * 0.3 };
        }
        std.mem.sort(model.Cand, &out, {}, better);
        return out;
    }
    fn window(ids: []const u32) []const u32 {
        return ids[ids.len - @min(ids.len, last_n) ..];
    }

    const Fake = struct {
        pub const Dev = struct {
            pub fn dynamicCaching(_: Dev) bool {
                return true;
            }
        };
        hp: struct { mtp: bool = true } = .{},
        dev: Dev = .{},
        slots: usize = 4,
        ctx: usize = 1 << 20,
        copy_drafts: bool = true,
        policy: model.Policy = .fixed,
        draft_rows: usize = model.default_draft_rows,
        max_rows: usize = 0,
        chain: f32 = 0,
        copy_rows: bool = false,
        copy_window: usize = copy_window,
        /// The rows every forward is set to (0: the policy's), and the passes of the head made.
        forced: usize = 0,
        passes: usize = 0,
        speculative: bool = true,
        draft_log: bool = false,
        gpa: std.mem.Allocator = std.heap.page_allocator,
        rows: [model.slots][2]u32 = undefined,
        short: usize = 4,
        /// The head's candidates are the target's own logits before the penalties (`target` over no window).
        same_head: bool = false,
        prev: u32 = 0,
        /// Rows sampled with a draft behind them, and those whose token was the draft (`step`).
        verified: usize = 0,
        accepted: usize = 0,
        var now: f64 = 0;
        pub fn nowMs() f64 {
            return now;
        }
        pub fn forcedRows(self: *Fake) usize {
            return self.forced;
        }
        pub fn forward(self: *Fake, st: *model.State, ids: []const u32, keep: usize, logits: bool) !void {
            _ = keep;
            _ = logits;
            for (ids, 0..) |id, m| self.rows[m] = .{ if (m == 0) st.ids.items[st.ids.items.len - 1] else ids[m - 1], id };
            try st.ids.appendSlice(self.gpa, ids);
            st.cur = @intCast(ids.len - 1);
            now += 11.3 * row_ratio[ids.len - 1];
        }
        pub fn draftCands(self: *Fake, st: *const model.State, token: u32, ahead: usize, out: []model.Cand) !usize {
            now += 1.25;
            self.passes += 1;
            const before = if (ahead == 0) st.ids.items[st.ids.items.len - 1] else self.prev;
            self.prev = token;
            const c = if (self.same_head) target(before, token, &.{}) else head(before, token, ahead);
            @memcpy(out[0..self.short], c[0..self.short]);
            return self.short;
        }
        pub fn draft(self: *Fake, st: *const model.State, token: u32, ahead: usize) !u32 {
            now += 1.25;
            self.passes += 1;
            const before = if (ahead == 0) st.ids.items[st.ids.items.len - 1] else self.prev;
            self.prev = token;
            return head(before, token, ahead)[0].id;
        }
    };

    /// api.Run.next's part: feed the last token to the slot, then the row's token by speculate or pick.
    fn step(slot: *Slot, fm: *Fake, s: *sample.Sampler, last: ?u32) !u32 {
        slot.sampler = s;
        if (last) |t| try slot.next(fm, t);
        const row = slot.row;
        const ids = slot.st.ids.items;
        // The row read must follow the tokens the slot holds.
        try std.testing.expectEqual(ids[ids.len - 1], fm.rows[row][1]);
        try std.testing.expectEqual(ids[ids.len - 2], fm.rows[row][0]);
        const cands = target(fm.rows[row][0], fm.rows[row][1], window(ids));
        const pick = if (row < slot.drafted and fm.speculative) s.speculate(&cands, null, slot.drafts[row], &slot.proposals[row]) else s.pick(&cands, null);
        if (row < slot.drafted) {
            fm.verified += 1;
            fm.accepted += @intFromBool(cands[pick].id == slot.drafts[row]);
        }
        return cands[pick].id;
    }

    fn expected(s: *const sample.Sampler) [cells]f64 {
        var out: [cells]f64 = undefined;
        for (&out, 0..) |*e, idx| {
            var ctx: [prompt.len + L]u32 = undefined;
            @memcpy(ctx[0..prompt.len], &prompt);
            var x = idx;
            for (0..L) |i| {
                ctx[prompt.len + L - 1 - i] = @intCast(x % V);
                x /= V;
            }
            var prob: f64 = 1;
            for (0..L) |i| {
                const at = prompt.len + i;
                const c = target(ctx[at - 2], ctx[at - 1], window(ctx[0..at]));
                var p: [sample.max_cands]f32 = undefined;
                const n = s.dist(&c, null, &p);
                const w = for (c[0..n], p[0..n]) |cc, pp| {
                    if (cc.id == ctx[at]) break pp;
                } else 0;
                prob *= w;
            }
            e.* = prob;
        }
        return out;
    }

    const Config = struct { name: []const u8, temperature: f32, top_k: usize, top_p: f32, min_p: f32 = 0, slots: usize, copy: bool, spec: bool = true, policy: model.Policy = .fixed, draft_rows: usize = model.default_draft_rows, short: usize = 4, same_head: bool = false };

    fn run(cfg: Config, trials: usize, seed: u64) !struct { chi: f64, crit: f64, df: usize, stood: usize, made: usize, runs: usize, deep: [model.slots]usize, verified: usize, accepted: usize } {
        var fm = Fake{ .slots = cfg.slots, .copy_drafts = cfg.copy, .speculative = cfg.spec, .policy = cfg.policy, .draft_rows = cfg.draft_rows, .short = cfg.short, .same_head = cfg.same_head };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = cfg.temperature, .top_k = cfg.top_k, .top_p = cfg.top_p, .min_p = cfg.min_p, .rng = .init(seed) };
        // With the head equal to the target, q takes the request's penalty as p does (api.Run.adjust's over the
        // slot's tokens, the target's presence over `window`): then q = p on every row.
        if (cfg.same_head) s.penalty = .{ .last_n = last_n, .presence = presence };
        const want = expected(&s);
        var got: [cells]f64 = @splat(0);
        var deep: [model.slots]usize = @splat(0);
        for (0..trials) |_| {
            slot.st.ids.clearRetainingCapacity();
            try slot.st.ids.appendSlice(fm.gpa, &prompt);
            slot.drafted = 0;
            slot.row = 0;
            fm.rows[0] = .{ prompt[prompt.len - 2], prompt[prompt.len - 1] };
            var last: ?u32 = null;
            var idx: usize = 0;
            for (0..L) |_| {
                const t = try step(&slot, &fm, &s, last);
                if (slot.row < model.slots) deep[slot.row] += 1;
                idx = idx * V + t;
                last = t;
            }
            got[idx] += 1;
        }
        var chi: f64 = 0;
        var df: usize = 0;
        var pool_e: f64 = 0;
        var pool_g: f64 = 0;
        const nt: f64 = @floatFromInt(trials);
        for (want, got) |w, g| {
            const e = w * nt;
            if (w == 0) {
                if (g != 0) return error.ImpossibleSequence;
                continue;
            }
            if (e < 5) {
                pool_e += e;
                pool_g += g;
                continue;
            }
            chi += (g - e) * (g - e) / e;
            df += 1;
        }
        if (pool_e > 0) {
            chi += (pool_g - pool_e) * (pool_g - pool_e) / pool_e;
            df += 1;
        }
        df -= 1;
        const d: f64 = @floatFromInt(df);
        const z = 3.09; // 0.999
        const a = 2.0 / (9.0 * d);
        const crit = d * std.math.pow(f64, 1 - a + z * @sqrt(a), 3);
        return .{ .chi = chi, .crit = crit, .df = df, .stood = slot.came, .made = slot.made, .runs = slot.runs, .deep = deep, .verified = fm.verified, .accepted = fm.accepted };
    }
};

test "the real slot loop with speculative sampling keeps the sequences' distribution" {
    const configs = [_]RH.Config{
        // The product's fixed policy: one draft a step, from the head or copied.
        .{ .name = "fixed T0.9 top_p0.95 slots4 copy", .temperature = 0.9, .top_k = 0, .top_p = 0.95, .slots = 4, .copy = true },
        .{ .name = "fixed T1.0 top_k4 slots6 nocopy", .temperature = 1.0, .top_k = 4, .top_p = 1, .slots = 6, .copy = false },
        .{ .name = "fixed T0.7 min_p0.1 slots4 nocopy short3", .temperature = 0.7, .top_k = 0, .top_p = 1, .min_p = 0.1, .slots = 4, .copy = false, .short = 3 },
        .{ .name = "fixed T0.9 spec=0 slots4 copy", .temperature = 0.9, .top_k = 0, .top_p = 0.95, .slots = 4, .copy = true, .spec = false },
        .{ .name = "fixed draft_rows1 T0.9 slots4 copy", .temperature = 0.9, .top_k = 0, .top_p = 0.95, .slots = 4, .copy = true, .draft_rows = 1 },
        // The bench build's other policies.
        .{ .name = "stepwise T0.9 top_p0.95 slots4 copy", .temperature = 0.9, .top_k = 0, .top_p = 0.95, .slots = 4, .copy = true, .policy = .stepwise },
        .{ .name = "stepwise T1.0 top_k4 slots6 nocopy", .temperature = 1.0, .top_k = 4, .top_p = 1, .slots = 6, .copy = false, .policy = .stepwise },
        .{ .name = "old T0.9 slots4 nocopy", .temperature = 0.9, .top_k = 0, .top_p = 0.95, .slots = 4, .copy = false, .policy = .old },
    };
    const trials = 400_000;
    var failed = false;
    for (configs, 0..) |cfg, i| {
        const r = try RH.run(cfg, trials, 1000 + i);
        std.debug.print("review harness [{s}]: chi {d:.1} df {d} crit(0.999) {d:.1}; drafts made {d} came {d}; tokens read at row 0..5: {any}\n", .{ cfg.name, r.chi, r.df, r.crit, r.made, r.stood, r.deep });
        if (r.chi > r.crit) failed = true;
        // The fixed policy runs exactly one draft a step (none with one row): a forward is always 2 rows here.
        if (cfg.policy == .fixed) try std.testing.expectEqual(if (cfg.draft_rows == 1) 0 else r.runs, r.made);
    }
    try std.testing.expect(!failed);
}

test "a draft's q takes the penalties over the forward's own token, as p does" {
    // The head is the target before the penalties and the request has a presence penalty over the last 3 tokens: q
    // must equal p on every row, so every drawn draft stands. A q whose penalty window leaves out the forward's own
    // token (it is not in the slot's tokens yet when the head drafts) differs from p and loses drafts.
    const cfg = RH.Config{ .name = "same head, presence", .temperature = 0.9, .top_k = 0, .top_p = 0.95, .slots = 4, .copy = false, .short = RH.V, .same_head = true };
    const r = try RH.run(cfg, 100_000, 77);
    std.debug.print("same head with presence: chi {d:.1} crit {d:.1}; rows verified {d}, drafts stood {d}\n", .{ r.chi, r.crit, r.verified, r.accepted });
    try std.testing.expect(r.verified > 50_000);
    try std.testing.expectEqual(r.verified, r.accepted);
    try std.testing.expect(r.chi <= r.crit);
}

test "the real slot loop at temperature 0 gives the greedy tokens" {
    for ([_]model.Policy{ .fixed, .stepwise, .old }) |policy| for ([_]usize{ 4, 6 }) |slots| for ([_]bool{ false, true }) |copy| {
        var fm = RH.Fake{ .slots = slots, .copy_drafts = copy, .policy = policy };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(5) };
        slot.st.ids.clearRetainingCapacity();
        try slot.st.ids.appendSlice(fm.gpa, &RH.prompt);
        fm.rows[0] = .{ RH.prompt[RH.prompt.len - 2], RH.prompt[RH.prompt.len - 1] };
        var ctx: std.ArrayList(u32) = .empty;
        try ctx.appendSlice(fm.gpa, &RH.prompt);
        var last: ?u32 = null;
        for (0..400) |_| {
            const t = try RH.step(&slot, &fm, &s, last);
            const c = RH.target(ctx.items[ctx.items.len - 2], ctx.items[ctx.items.len - 1], RH.window(ctx.items));
            try std.testing.expectEqual(c[0].id, t);
            try ctx.append(fm.gpa, t);
            last = t;
        }
        if (policy == .fixed) try std.testing.expectEqual(slot.runs, slot.made);
        std.debug.print("review greedy {s} slots {d} copy {}: drafts made {d} came {d}\n", .{ @tagName(policy), slots, copy, slot.made, slot.came });
    };
}

test "set rows take the text's drafts where it repeats: the same tokens, fewer passes of the head" {
    var passes: [2]usize = undefined;
    var came: [2]usize = undefined;
    for ([_]bool{ false, true }, &passes, &came) |copy_rows, *made, *stood| {
        var fm = RH.Fake{ .slots = model.slots, .forced = 5, .copy_rows = copy_rows };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(5) };
        try slot.st.ids.appendSlice(fm.gpa, &RH.prompt);
        fm.rows[0] = .{ RH.prompt[RH.prompt.len - 2], RH.prompt[RH.prompt.len - 1] };
        var ctx: std.ArrayList(u32) = .empty;
        try ctx.appendSlice(fm.gpa, &RH.prompt);
        var last: ?u32 = null;
        for (0..600) |_| {
            const t = try RH.step(&slot, &fm, &s, last);
            const c = RH.target(ctx.items[ctx.items.len - 2], ctx.items[ctx.items.len - 1], RH.window(ctx.items));
            try std.testing.expectEqual(c[0].id, t);
            try ctx.append(fm.gpa, t);
            last = t;
        }
        made.* = fm.passes;
        stood.* = slot.came;
        std.debug.print("set rows, copy {}: passes of the head {d}, drafts made {d} came {d}\n", .{ copy_rows, fm.passes, slot.made, slot.came });
    }
    // The greedy text settles into a cycle: once it repeats, the text's drafts fill the rows and the head rests.
    try std.testing.expect(passes[1] * 2 < passes[0]);
    try std.testing.expect(came[1] >= came[0]);
}

/// A model with only what `Cache.forget` reaches: a Metal device and a tiny recurrent state (40 bytes of GDN state,
/// 16 of n-gram window).
fn forgetModel() !model.Model {
    var hp: model.Hparams = undefined;
    hp.layers = 2;
    hp.interval = 2;
    hp.nk = 1;
    hp.nv = 1;
    hp.dk = 2;
    hp.taps = 2;
    hp.ple_taps = 2;
    hp.ngram = 1;
    hp.hc = 1;
    hp.dim = 2;
    var md: model.Model = undefined;
    md.hp = hp;
    md.ctx = 64;
    md.dev = try @import("gpu.zig").Device.init();
    return md;
}

/// A slot holding `ids`, with marks at `marks` and its own recurrent state, each filled with a byte of its own:
/// a mark's its position, the slot's 0xff.
fn forgetSlot(md: *model.Model, ids: []const u32, marks: []const usize) !Slot {
    const hp = md.hp;
    var slot: Slot = .{ .st = .{ .gdn = try md.dev.buffer(hp.gdnState()), .hist = try md.dev.buffer(hp.histBytes()), .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
    try slot.st.ids.appendSlice(gpa, ids);
    const fill = try md.dev.buffer(hp.gdnState() + hp.histBytes());
    defer fill.deinit();
    const from: model.Recurrent = .{ .gdn = fill, .hist = fill, .hist_at = hp.gdnState() };
    for (marks) |pos| {
        @memset(fill.bytes(), @intCast(pos));
        // Periodic: `mark` gives a prompt-end mark's memory to the next, and these stay.
        try slot.mark(md, true, pos, from);
    }
    @memset(slot.st.gdn.bytes(), 0xff);
    @memset(slot.st.hist.bytes(), 0xff);
    return slot;
}

fn expectRecurrent(st: *const model.State, md: *const model.Model, gdn: u8, hist: u8) !void {
    for (st.gdn.bytes()[0..md.hp.gdnState()]) |b| try std.testing.expectEqual(gdn, b);
    for (st.hist.bytes()[0..md.hp.histBytes()]) |b| try std.testing.expectEqual(hist, b);
}

fn expectMarks(slot: *const Slot, pos: []const usize) !void {
    try std.testing.expectEqual(pos.len, slot.marks.items.len);
    for (slot.marks.items, pos) |m, p| {
        try std.testing.expectEqual(p, m.pos);
        for (m.state.gdn.bytes()) |b| try std.testing.expectEqual(@as(u8, @intCast(p)), b);
    }
}

test "forget cuts each slot holding an image id back to its last mark before the image, and leaves the others" {
    var md = try forgetModel();
    try std.testing.expectEqual(@as(usize, 40), md.hp.gdnState());
    try std.testing.expectEqual(@as(usize, 16), md.hp.histBytes());
    const x: u32 = 1 << 31 | 77;
    const y: u32 = 1 << 31 | 99;
    var cache: Cache = .{ .md = &md, .interval = 8192 };
    defer for (&cache.slots) |*s| if (s.*) |*slot| {
        for (slot.marks.items) |m| {
            m.state.gdn.deinit();
            m.state.hist.deinit();
        }
        slot.marks.deinit(gpa);
        slot.st.ids.deinit(gpa);
        slot.st.gdn.deinit();
        slot.st.hist.deinit();
    };
    // Text, the picture's 6 rows at 10 to 15, text; marks in the text before it, in its rows, and after it.
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, x, x, x, x, x, x, 11, 12, 13, 14 };
    cache.slots[0] = try forgetSlot(&md, &a, &.{ 4, 8, 12, 19 });
    // Text and another picture: no `x`.
    const b = [_]u32{ 1, 2, 3, 4, 5, y, y, y, y, 6, 7 };
    cache.slots[1] = try forgetSlot(&md, &b, &.{7});
    // The picture first.
    const c = [_]u32{ x, x, x, x, x, x, 1, 2, 3, 4 };
    cache.slots[2] = try forgetSlot(&md, &c, &.{ 3, 9 });
    // A mark just before the picture's first row, and one after its first row.
    cache.slots[3] = try forgetSlot(&md, &a, &.{ 10, 11, 14 });

    cache.forget(x);
    const s = &cache.slots;
    try std.testing.expectEqualSlices(u32, a[0..8], s[0].?.st.ids.items);
    try expectMarks(&s[0].?, &.{ 4, 8 });
    try expectRecurrent(&s[0].?.st, &md, 8, 8);
    // Untouched: its tokens, its marks and its state.
    try std.testing.expectEqualSlices(u32, &b, s[1].?.st.ids.items);
    try expectMarks(&s[1].?, &.{7});
    try expectRecurrent(&s[1].?.st, &md, 0xff, 0xff);
    // No mark before position 0: no tokens, and the GDN state zeroed (the n-gram window is never read before the
    // first token).
    try std.testing.expectEqual(@as(usize, 0), s[2].?.st.ids.items.len);
    try expectMarks(&s[2].?, &.{});
    try expectRecurrent(&s[2].?.st, &md, 0, 0xff);
    try std.testing.expectEqualSlices(u32, a[0..10], s[3].?.st.ids.items);
    try expectMarks(&s[3].?, &.{10});
    try expectRecurrent(&s[3].?.st, &md, 10, 10);
    for (s) |slot| try std.testing.expect(std.mem.indexOfScalar(u32, slot.?.st.ids.items, x) == null);

    // The other picture, behind text with no mark before it: back to no tokens; the others hold no `y` and stay.
    cache.forget(y);
    try std.testing.expectEqual(@as(usize, 0), s[1].?.st.ids.items.len);
    try expectMarks(&s[1].?, &.{});
    try expectRecurrent(&s[1].?.st, &md, 0, 0xff);
    try std.testing.expectEqualSlices(u32, a[0..8], s[0].?.st.ids.items);
    try expectRecurrent(&s[0].?.st, &md, 8, 8);
    try std.testing.expectEqualSlices(u32, a[0..10], s[3].?.st.ids.items);
}

test "a request that names its slot runs there: a side request that shares most of its prompt leaves the conversation whole" {
    var md = try forgetModel();
    var cache: Cache = .{ .md = &md, .interval = 8192, .count = 2 };
    defer for (&cache.slots) |*s| if (s.*) |*slot| {
        for (slot.marks.items) |m| {
            m.state.gdn.deinit();
            m.state.hist.deinit();
        }
        slot.marks.deinit(gpa);
        slot.st.ids.deinit(gpa);
        slot.st.gdn.deinit();
        slot.st.hist.deinit();
    };
    const talk = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    const other = [_]u32{ 40, 41, 42 };
    // A review of the conversation: its first 12 tokens, then 4 of the review's own. Over half is the conversation's.
    const side = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 30, 31, 32, 33 };
    cache.slots[0] = try forgetSlot(&md, &talk, &.{ 4, 8, 16 });
    cache.slots[1] = try forgetSlot(&md, &other, &.{});
    const s = &cache.slots;

    // Named: the review runs in slot 1, and the conversation keeps its tokens, its marks and its state.
    try std.testing.expectEqual(&s[1].?, try cache.acquire(&side, 1));
    try std.testing.expectEqual(@as(usize, 0), s[1].?.st.ids.items.len);
    try std.testing.expectEqualSlices(u32, &talk, s[0].?.st.ids.items);
    try expectMarks(&s[0].?, &.{ 4, 8, 16 });
    try expectRecurrent(&s[0].?.st, &md, 0xff, 0xff);

    // A slot there is none of: the server picks, as for a request that names none. It takes the slot that shares
    // the most, the conversation's, and cuts it back to its mark at 8: what naming the slot is for.
    try std.testing.expectEqual(&s[0].?, try cache.acquire(&side, 2));
    try std.testing.expectEqualSlices(u32, talk[0..8], s[0].?.st.ids.items);
    try expectMarks(&s[0].?, &.{ 4, 8 });
    try expectRecurrent(&s[0].?.st, &md, 8, 8);
}

test "a copied draft stops at a picture: its ids are no token a reply can have" {
    const pic: u32 = 1 << 31 | 5;
    var out: [model.slots - 1]u32 = undefined;
    // The reply repeats "10 11 12", which a picture's rows followed: nothing to copy.
    const right_after = [_]u32{ 10, 11, 12, pic, pic, 20, 10, 11 };
    try std.testing.expectEqual(@as(usize, 0), Slot.copied(&right_after, 12, &out, copy_window).n);
    // One token then the rows: that token alone.
    const one_before = [_]u32{ 10, 11, 12, 13, pic, pic, 20, 10, 11 };
    const m = Slot.copied(&one_before, 12, &out, copy_window);
    try std.testing.expectEqual(@as(usize, 1), m.n);
    try std.testing.expectEqual(@as(u32, 13), out[0]);
    // Text all the way: as many as fit, as before.
    const text = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 20, 10, 11 };
    try std.testing.expectEqual(@min(out.len, 5), Slot.copied(&text, 12, &out, copy_window).n);
}
