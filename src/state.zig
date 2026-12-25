//! Conversation slots and the prefix cache. A request runs in the slot that already holds the longest stretch of its
//! prompt, or in another with that stretch copied (`Cache.place`). The per-token histories (attention keys and values,
//! QSA keys) are append-only, so cutting them back is free; the recurrent state (GatedDeltaNet, the n-gram conv's
//! window) is not, so a slot keeps marks of it (copies the GPU makes: tens of megabytes each): one about every
//! `interval` tokens (`marks_most` at most), one near the end of its first prompt (`Mark.opening`), and two near the end
//! of its last. One of these sits a token before the end, where a retry
//! picks up, or a next turn whose client changed the reply it sends back (dropped or edited the thought). A client
//! that sends the reply back as it came, thought included, needs no mark there: through the chat endpoint the
//! rendered turn matched the tokens it was generated as, and the next turn read none of the reply again. The other
//! sits `tail` tokens earlier, for the same context under another question.
//! A forward ends where a mark goes, but for one a chunk forward keeps a copy of as it passes: the tail's (up to a
//! block of tokens earlier, and not within its first block), or else the one a token before the end, the chunk
//! then taking the last token too.
const std = @import("std");
pub const model = @import("model.zig");
const copying = @import("copy.zig");
const disk = @import("disk.zig");
const os = @import("os.zig");
pub const sample = @import("sample.zig");

const gpa = std.heap.page_allocator;

/// How far before a prompt's end its second mark goes: room for a closing question.
const tail = 256;
/// Tokens of a reply between two of its marks, of which a slot keeps the last two: a follow-up that drops or changes
/// the reply's last tokens picks up from the nearest rather than reading the whole reply again.
const reply_interval = 1024;
/// The most marks a slot keeps along its conversation (`Slot.lasting`), beside the opening's, two near the prompt's end
/// and the reply's two.
const marks_most = 16;
/// The shortest run of tokens that must repeat for the tokens after its earlier occurrence to be drafted, and how far
/// back the search looks.
const copy_match = 3;
const copy_window = model.default_copy_window;
/// How far back a run is followed, and the lengths its chances are told apart by: of 3 or 4 tokens, 5 to 7, 8 to 15, more.
const copy_far = 32;
const copy_buckets = copying.buckets;
/// A decode forward's time by its rows (1 to `model.slots`), against one row's, as measured on an M5 Pro at 7K tokens:
/// 11.3, 15.4, 19.3 and 23.8 ms, then 0.38 more a row. Only for row counts not timed yet: the slot times what it runs.
const row_ratio = [model.slots]f32{ 1, 1.363, 1.708, 2.106, 2.49, 2.87, 3.25, 3.63 };
/// Until it is timed: one row's forward, and a pass of the MTP head against it.
const forward_prior_ms = 11.3;
/// A head draft's rate of coming at each place of a run, until measured (`Slot.comes`).
const comes_prior = 0.8;
const draft_ratio = 0.11;
/// A wide round's time until it is timed (`Slot.wideMs`): a chunk forward's fixed part and its part a row (prefill's
/// chunks on an M5 Pro: 12 rows 69 ms, 23 rows 77 ms), and the readout's part a row read out (an estimate). The rounds
/// of up to `wide_split` rows and the longer ones are timed apart.
const wide_prior_ms = 60;
const wide_row_ms = 0.7;
const wide_out_ms = 0.1;
const wide_split = 48;
/// How far a wide round's time, once above what this Mac's narrow forwards make of the prior, goes back towards it with
/// each round that is not wide (`Slot.relaxWide`).
const wide_relax = 1.0 / 64.0;
/// How often a copied draft comes until any is verified, by the repeat's bucket, and how many drafts that counts for.
const wide_comes_prior = copying.prior;
const wide_prior_rows = 2;
/// The same for a narrow round's drafts, by their place too: behind a change that is not over (`copying.Track`), the
/// first of them says most.
const copy_comes_prior = blk: {
    var out: [copy_buckets][model.slots - 1]f32 = undefined;
    for (&out, copying.prior, 0..) |*o, p, b| {
        o.* = @splat(if (b < copying.guessed) p else 0.9);
        o[0] = p;
    }
    break :blk out;
};
/// What a verified draft's count keeps with each one after it.
const wide_forget: f32 = 1 - 1.0 / 2000.0;
/// The same where a copy is followed through its changes, the buckets there telling far breaks from near ones.
const follow_forget: f32 = 1 - 1.0 / 500.0;

const Mark = struct {
    /// Tokens the state had seen.
    pos: usize,
    periodic: bool,
    /// Made while a reply was decoded (`reply_interval`).
    reply: bool = false,
    /// The first mark near a prompt's end since the slot was empty: `tail` tokens before the end of a conversation's
    /// first prompt, or its last token. It stays: what later requests share with the conversation when they change all
    /// that came after (a client that shortens a long chat, a new chat under the same system prompt and tools).
    opening: bool = false,
    state: model.Recurrent,

    /// One of those along the conversation, not near an end.
    fn lasting(m: Mark) bool {
        return m.periodic and !m.reply;
    }
};

pub const Slot = struct {
    st: model.State,
    /// By position, ascending.
    marks: std.ArrayList(Mark) = .empty,
    /// A request ended in an error here: what the slot holds may be wrong, and the next request clears it first.
    spoiled: bool = false,
    /// When a request last ran here.
    used: u64 = 0,
    /// `used` and the tokens held when the slot was last written to disk or came from there (`Cache.save`).
    kept: ?[2]u64 = null,
    /// Tokens between the marks along the conversation, as the last prompt was read with (`Cache.interval`).
    interval: usize = std.math.maxInt(usize),
    /// Where the reply's last mark went, or its prompt ended.
    reply_mark: usize = 0,
    /// Decoding: the tokens the MTP head drafted behind the last one taken, which the last forward ran too, and how
    /// many of them have come since. Row `first_row + row` of that forward holds the next token's logits (`at`).
    drafts: [model.max_wide - 1]u32 = undefined,
    /// What each draft was drawn from, for speculative sampling (`sample.Sampler.speculate`).
    proposals: [model.max_wide - 1]sample.Proposal = undefined,
    /// How long a repeat of the text each draft goes on with, in tokens with the draft (0: none): the draft is the
    /// token that followed the longest earlier run of the tokens before it (`copied`), and so were the drafts before
    /// it. `sample.share` holds such a draft to all of q.
    repeats: [model.max_wide - 1]usize = @splat(0),
    /// The logits row of the last forward that `row` 0 reads: the rows ahead of it ran the tokens a wide round left
    /// behind its saved state (`wide_from`) again.
    first_row: usize = 0,
    /// The last forward was a wide copy round (`model.Model.forwardWide`, `Model.wide`): its rows have no slots of the
    /// recurrent state of their own. The state it saved is that after its token (`wide_save`, after `wide_from`
    /// tokens); the drafts that come are run again ahead of the next forward's own tokens, from it, unless all of
    /// them come (the forward's own state, after its last row, is then the slot's).
    chunked: bool = false,
    wide_from: ?usize = null,
    wide_save: ?model.Recurrent = null,
    /// How often a copied draft comes when the one before it did, by the repeat's bucket, over the copied drafts of
    /// every round, narrow and wide (`copyCame`). A wide round's rows are weighed by it (`wideOut`).
    wide_comes: [copy_buckets]f32 = wide_comes_prior,
    /// The copied drafts verified and those of them that did not come, by bucket, the older counting less
    /// (`wide_forget`): what `wide_comes` is taken from.
    wide_seen: [copy_buckets]f32 = @splat(0),
    wide_broke: [copy_buckets]f32 = @splat(0),
    /// Moving averages of the wide forwards' times, in ms, and of their rows: of up to `wide_split` rows, and longer.
    wide_ms: [2]f32 = @splat(0),
    wide_rows: [2]f32 = @splat(0),
    /// The rows the last wide round read out.
    wide_out: usize = 0,
    /// Tests: a round that can be wide is, with this many rows read out at most (0: as `wideOut` weighs it).
    force_wide: usize = 0,
    /// PERMALLOY_WIDE_TWIN (bench): the row family's logits rows of the last wide round's read-out rows (`wideTwin`).
    wide_twin_rows: []f32 = &.{},
    /// The request's sampler while it decodes here: above temperature 0 the head's drafts are drawn by it, not
    /// taken greedily.
    sampler: ?*sample.Sampler = null,
    /// The request may read any logit, not the best alone (`Model.whole_head`).
    whole_head: bool = true,
    drafted: usize = 0,
    row: usize = 0,
    /// How often a draft has come when those before it did, by its place in a run: a moving average, of the MTP
    /// head's drafts and of those copied from the text. `copying`: the drafts of the last forward were copied.
    comes: [model.slots - 1]f32 = @splat(comes_prior),
    copy_comes: [copy_buckets][model.slots - 1]f32 = copy_comes_prior,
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
    /// PERMALLOY_COPY_RESUME (`Model.copy_resume`): the copy followed through its changes; and whether the last round's
    /// drafts are told apart by their own place in the repeat, `copy_since` tokens long since its last change (`draftBucket`).
    track: copying.Track = .{},
    staged: bool = false,
    copy_since: usize = 0,
    /// Moving averages of the slot's decode forwards' times by rows (0: not timed yet) and of a pass of the MTP head,
    /// in ms; the draft count is the one that makes the most tokens a millisecond by them (`fastest`).
    forward_ms: [model.slots]f32 = @splat(0),
    draft_ms: f32 = 0,
    /// How often a head draft comes by its chance under the head (tenths): a moving average, from the rates measured
    /// on prose (`draftStepwise`). And the expected rate of the first draft of a run, as those predict it, over the
    /// runs that made one.
    by_chance: [10]f32 = .{ 0.3, 0.45, 0.5, 0.55, 0.57, 0.58, 0.6, 0.65, 0.7, 0.9 },
    first_comes: f32 = 0.8,
    /// Each draft's chance under the head that drew it and the head's best chance, for PERMALLOY_DRAFTLOG.
    chance: [model.slots - 1]f32 = undefined,
    top_chance: [model.slots - 1]f32 = undefined,
    /// PERMALLOY_TWIN (bench, `twin`): a spare copy of the recurrent state, and the 1-row forwards' logits rows.
    twin_save: ?model.Recurrent = null,
    twin_rows: []f32 = &.{},
    /// Runs of drafts, drafts made and drafts that came, over the slot's life.
    runs: usize = 0,
    made: usize = 0,
    came: usize = 0,

    /// Runs the next tokens of `prompt` the slot does not hold yet, one forward's worth: false once it holds them
    /// all, the last forward's logits (its last row's) the first new token's.
    pub fn prefill(self: *Slot, md: anytype, prompt: []const u32, interval: usize) !bool {
        const at = self.st.ids.items.len;
        self.interval = interval;
        // The tokens the slot holds may be another conversation's by now.
        self.track = .{};
        if (at == prompt.len) {
            self.reply_mark = at;
            return false;
        }
        self.dropPending(md);
        self.drafted = 0;
        self.row = 0;
        self.first_row = 0;
        self.chunked = false;
        if (prompt.len - at <= md.read_rows) {
            try self.prefillRows(md, prompt, interval);
            return true;
        }
        // A forward ends where a mark goes: the next multiple of `interval`, a token before the end, and `tail`
        // before that unless it is a chunk forward, which keeps the state at its last block boundary up to there
        // (none: no mark, the forward's start being that close). A chunk forward to the end with no tail's mark in
        // it keeps the state a token before the end, and takes the last token too.
        var end = @min(at + md.chunk_rows, (at / interval + 1) * interval, prompt.len);
        const last = prompt.len - 1;
        const stop = last -| tail;
        const fold = end == prompt.len and last - at > model.max_rows and stop <= at;
        if (at < last and !fold) end = @min(end, last);
        var keep: usize = if (fold) last - at else 0;
        if (at < stop and stop < end) {
            if (end - at > model.max_rows) keep = (stop - at) / model.gdn_block * model.gdn_block else end = stop;
        }
        // Not the last reply's: which logits this one reads is not known here.
        if (comptime @TypeOf(md) == *model.Model) md.whole_head = true;
        md.to_come = .{ .past = prompt[0..end], .ids = prompt[end..@min(end + md.chunk_rows, prompt.len)] };
        defer md.to_come = .{};
        try md.forward(&self.st, prompt[at..end], keep, end == prompt.len);
        if (keep != 0) try self.mark(md, false, at + keep, md.kept());
        if (end == last or end == stop or end % interval == 0) {
            try self.mark(md, end % interval == 0 and end != last and end != stop, end, null);
        }
        return true;
    }

    /// `prefill` of the prompt's last few tokens, by one decode forward. It keeps the state after each of its rows, so the
    /// mark a token before the prompt's end is the state after the row before the last.
    fn prefillRows(self: *Slot, md: anytype, prompt: []const u32, interval: usize) !void {
        const at = self.st.ids.items.len;
        const end = @min(at + md.slots, (at / interval + 1) * interval, prompt.len);
        md.whole_head = true;
        try md.forward(&self.st, prompt[at..end], 0, end == prompt.len);
        // The logits after the last token are its row's.
        self.first_row = end - at - 1;
        const last = prompt.len - 1;
        if (end == prompt.len and at < last) {
            self.st.cur -= 1;
            defer self.st.cur += 1;
            try self.mark(md, false, last, null);
        }
        if (end == last or end % interval == 0) try self.mark(md, end != last, end, null);
    }

    /// Takes `token`, the next of the reply: row `row` of the model's logits is then the token's after it. With an
    /// MTP head, the head drafts the tokens to follow and one forward runs the token and its drafts; a token that
    /// then comes as drafted has been run, the state after it in the slot after.
    /// `md` is a `*model.Model`, or a stand-in with the same fields and functions (the tests' fake model).
    pub fn next(self: *Slot, md: anytype, token: u32) !void {
        const st = &self.st;
        if (comptime @TypeOf(md) == *model.Model) {
            md.whole_head = self.whole_head;
            // Not while the state stands behind the tokens: a mark is the state after them.
            if (self.wide_from == null and st.ids.items.len >= self.reply_mark + reply_interval) try self.markReply(md);
        }
        if (self.row < self.drafted and self.chunked) {
            const came = stands(self.drafts[self.row], token);
            self.wideVerified(came);
            if (came) {
                self.row += 1;
                self.came += 1;
                try st.ids.append(md.gpa, token);
                // Every draft came: the wide forward's own state, after its last row, is the slot's.
                if (self.row == self.drafted) self.wide_from = null;
                return;
            }
        } else if (self.row < self.drafted) {
            const came = stands(self.drafts[self.row], token);
            if (self.copying) {
                self.copyCame(came);
            }
            if (md.draft_log and !self.copying) {
                const q = &self.proposals[self.row];
                std.debug.print("draftlog {d} {d:.4} {d:.4} {d} {d} {d:.4}\n", .{ self.row + 1, self.chance[self.row], self.top_chance[self.row], @intFromBool(came), rankIn(q, token), q.of(token) });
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
        if (md.draft_log and !self.copying and !self.chunked and self.drafted > 0) {
            // The whole run, for a rule that would have stopped it elsewhere: how many came, then each draft's chance
            // under the head and the head's best.
            var line: [256]u8 = undefined;
            var w: std.Io.Writer = .fixed(&line);
            for (self.chance[0..self.drafted], self.top_chance[0..self.drafted]) |c, t| w.print(" {d:.3} {d:.3}", .{ c, t }) catch break;
            std.debug.print("draftrun {d}{s}\n", .{ self.row, w.buffered() });
        }
        if (md.draft_log and self.copying and !self.chunked and self.drafted > 0) std.debug.print("copyrun {d} {d}\n", .{ self.row, self.drafted });
        // The tokens a wide round left behind the state it saved: none, and its state is the slot's again; else they
        // run again ahead of this one.
        var again: usize = 0;
        if (self.wide_from) |from| {
            again = st.ids.items.len - from;
            if (again == 0) self.dropPending(md);
        }
        var ids: [model.slots]u32 = undefined;
        ids[0] = token;
        // The drafts come from the MTP head, or from the text where it repeats (an edit, a quote, a list): from
        // whichever makes more tokens a forward's time, the copy having no pass of the head to pay for.
        var copy: [model.max_wide - 1]u32 = undefined;
        const most_copied = if (md.wide != 0) md.wide - 1 else model.slots - 1;
        var match = copied(st.ids.items, token, copy[0..most_copied], md.copy_window);
        self.staged = md.copy_resume != 0;
        if (self.staged) match = self.track.next(st.ids.items, token, copy[0..most_copied], match, &md.turn_ends, md.copy_resume);
        const found = match.n;
        self.bucket = match.bucket;
        self.copy_since = match.since;
        const room = @min(if (md.max_rows != 0) md.max_rows else md.slots, md.slots, st.end(md) - st.ids.items.len);
        if (again != 0) return self.runAgain(md, token, again, copy[0..found], match.run, room);
        if (self.wideOut(md, found, 0)) |out| return self.wideRound(md, token, 0, copy[0 .. out - 1], match.run);
        const no_copy = !md.copy_drafts;
        var n: usize = 1;
        self.runs += 1;
        if (!model.bench or md.policy == .fixed) {
            // The product's policy: a forward of `draft_rows` rows (2: the token and one draft) whenever there is
            // room. The draft is copied from the text where a copy makes more tokens a millisecond than the head's
            // draft (no pass of the head to pay for), else it is the head's. Without the head, a copy or none.
            const limit = @min(room, md.draft_rows);
            // `Model.copy_max` (the exact profile's, or PERMALLOY_COPY_MAX): the copy may fill more rows than the head's
            // drafts do (no pass of the head).
            const copy_limit = if (md.copy_max != 0 and limit >= 2) @min(room, md.copy_max) else limit;
            const by_head = if (!md.hp.mtp or limit < 2) Plan{ .n = 1, .rate = 1 } else self.fastest(&self.comes, self.draftMs(), limit);
            const by_copy = if (no_copy or limit < 2) Plan{ .n = 1, .rate = 0 } else self.fastest(&self.copy_comes[self.bucket], 0, @min(copy_limit, 1 + found));
            self.copying = by_copy.n > 1 and by_copy.rate > by_head.rate;
            n = if (self.copying) by_copy.n else if (md.hp.mtp) limit else 1;
        } else {
            const by_head = if (!md.hp.mtp) Plan{ .n = 1, .rate = 1 } else self.fastest(&self.comes, self.draftMs(), room);
            const by_copy = if (no_copy) Plan{ .n = 1, .rate = 0 } else self.fastest(&self.copy_comes[self.bucket], 0, @min(room, 1 + found));
            self.copying = by_copy.rate > by_head.rate;
            n = if (self.copying) by_copy.n else by_head.n;
            // Every so often one more is made all the same: its chance is only known from trying.
            if (self.runs % 16 == 0 and n < (if (self.copying) @min(room, 1 + found) else if (md.hp.mtp) room else 1)) n += 1;
        }
        const drawn = if (self.sampler) |sp| md.speculative and sp.temperature > 0 else false;
        const forced = md.forcedRows();
        if (forced != 0 and md.hp.mtp) {
            n = @max(1, @min(forced, room));
            // PERMALLOY_ROWS_ADAPT (bench): the set rows are the most a forward takes, not the count. The head's drafts
            // fill as many rows as make the most tokens a millisecond by the slot's own rates and times (`fastest`):
            // all of them while the drafts come, two or one while they do not. Not where the text repeats: the copy
            // weighs its rows itself below. `greedy`: only while the drafts are not drawn, as above temperature 0 the
            // chain's cut already shortens the runs. Every draft is still verified.
            const adapt = switch (md.rows_adapt) {
                .off => false,
                .always => true,
                .greedy => !drawn,
            };
            if (adapt and !(md.copy_rows and !no_copy and found != 0)) {
                const most = n;
                n = self.fastest(&self.comes, self.draftMs(), most).n;
                // A row's rate is measured only when the row runs: the rows past `n` go back toward the prior, so
                // that the plan climbs back once the drafts come again. And every sixteenth run takes one row more.
                for (self.comes[n - 1 .. most - 1]) |*c| c.* += (comes_prior - c.*) / 16;
                if (self.runs % 16 == 0 and n < most) n += 1;
            }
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
        const stepwise = model.bench and md.policy == .stepwise and md.hp.mtp and !self.copying and forced == 0;
        // PERMALLOY_CHAIN (bench) or the `fast` profile: the chance that the drafts made so far all come, by the head's chances for them.
        var chain: f32 = 1;
        if (self.copying) {
            @memcpy(ids[1..n], copy[0 .. n - 1]);
            for (1..n) |i| self.proposals[i - 1] = .one(ids[i]);
        } else if (stepwise) {
            n = try self.draftStepwise(md, &ids, room, drawn);
        } else if (if (drawn and n > 1) try self.draftOnGpu(md, &ids, n) else null) |made| {
            n = 1 + made;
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
                // A draft unlikely to come gets no row. The distribution decides, before the draw: the sampling stays exact.
                if (chain * self.proposals[i - 1].p[0] < md.least) {
                    n = i;
                    break;
                }
                ids[i] = self.sampler.?.drawFrom(&self.proposals[i - 1]);
                self.chance[i - 1] = self.proposals[i - 1].of(ids[i]);
                self.top_chance[i - 1] = self.proposals[i - 1].p[0];
            } else if (md.chain > 0 or md.least > 0) {
                // A greedy draft is the head's best, whatever its chance: the run is cut by the chance the head gives it. The
                // draft is known by then, which a greedy one may be: the reply is the trunk's best tokens either way.
                var cands: [sample.max_cands]model.Cand = undefined;
                const got = try md.draftCands(st, ids[i - 1], i - 1, &cands);
                const best = sample.bestChance(cands[0..got]);
                if (chain * best < md.least) {
                    n = i;
                    break;
                }
                ids[i] = cands[0].id;
                self.proposals[i - 1] = .one(ids[i]);
                self.chance[i - 1] = best;
                self.top_chance[i - 1] = best;
            } else {
                ids[i] = try md.draft(st, ids[i - 1], i - 1);
                self.proposals[i - 1] = .one(ids[i]);
                self.chance[i - 1] = 1;
                self.top_chance[i - 1] = 1;
            }
            timed(&self.draft_ms, @floatCast(@TypeOf(md.*).nowMs() - t0), self.draftMs());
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
            chain *= self.chance[i - 1];
            if (md.chain > 0) {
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
        timed(&self.forward_ms[n - 1], @floatCast(@TypeOf(md.*).nowMs() - t0), self.forwardMs(n));
        if (twin) self.twinCompare(md, st.ids.items.len - 2);
        // The drafts stand once they come.
        st.ids.shrinkRetainingCapacity(st.ids.items.len - (n - 1));
        st.cur = 0;
        @memcpy(self.drafts[0 .. n - 1], ids[1..n]);
        self.drafted = n - 1;
        self.made += n - 1;
        self.row = 0;
        self.first_row = 0;
        self.chunked = false;
    }

    /// The row of the last forward's logits the next token is sampled from.
    pub fn logitRow(self: *const Slot) usize {
        return self.first_row + self.row;
    }

    /// The readout rows of a wide round (`token` and its drafts) over the `found` drafts the text has, behind
    /// `again` tokens run again: the count that makes the most tokens a millisecond by the copy's chance of going
    /// on (`wide_comes`) and the wide forwards' times (`wideMs`), if that beats the narrow rounds' (`narrowRate`);
    /// null if none does, or the forward would be too short for the chunk family (`model.max_rows` rows at most).
    /// Whether the round is wide and how wide hangs on what is known before its tokens are sampled: the drafts
    /// copied are each verified whatever they are, so the sampling stays exact.
    fn wideOut(self: *Slot, md: anytype, found: usize, again: usize) ?usize {
        if (md.wide == 0 or !md.copy_drafts) return null;
        const most = @min(found + 1, md.wide, self.st.end(md) - self.st.ids.items.len, md.chunk_rows -| again);
        if (again + most <= model.max_rows) return null;
        if (self.force_wide != 0) {
            const out = @min(most, self.force_wide);
            return if (again + out > model.max_rows) out else null;
        }
        const narrow = self.narrowRate(md, found);
        // The tokens run again fit no narrow forward: a chunk forward runs them with `token` whatever is drafted, and a
        // draft costs its row alone. It pays where it brings more tokens than narrow rounds do in the row's time.
        const bound = self.staged and again + 1 > @min(if (md.max_rows != 0) md.max_rows else md.slots, md.slots) and again + 1 > model.max_rows;
        var best: ?usize = null;
        var best_rate = if (bound) -std.math.inf(f32) else narrow;
        var tokens: f32 = 0;
        var chance: f32 = 1;
        var reruns: f32 = 0;
        // Where a copy is followed (`staged`): the chance that the round breaks with more drafts to run again than a
        // narrow forward holds, and that a narrow round's worth of drafts all come.
        var again_wide: f32 = 0;
        var holds: f32 = 1;
        for (1..most + 1) |out| {
            // The round's drafts before one that falls run again with the next round: `out` - 1 of them stand ahead of this
            // row, and it falls with chance (1 - a).
            if (out > 1) {
                const a = self.wide_comes[self.draftBucket(out - 2)];
                reruns += chance * (1 - a) * @as(f32, @floatFromInt(out - 2));
                if (out - 2 >= md.slots) again_wide += chance * (1 - a);
                chance *= a;
            }
            tokens += chance;
            if (out <= md.slots) holds = chance;
            if (again + out <= model.max_rows) continue;
            var ms = self.wideMs(again + out, out) + reruns * wide_row_ms;
            // A narrow round first says whether the copy goes on: a wide one waits for it if it would more likely be lost.
            if (self.staged and !bound and (1 - holds) * ms > self.forwardMs(md.slots)) break;
            if (self.staged) ms += again_wide * wide_prior_ms;
            const rate = if (bound) tokens - narrow * ms else tokens / ms;
            if (rate > best_rate) {
                best_rate = rate;
                best = out;
            }
        }
        if (best == null) self.relaxWide();
        return best;
    }

    /// A wide forward of `rows` rows, `out` of them read out, took `took` ms.
    fn wideTimed(self: *Slot, rows: usize, out: usize, took: f32) void {
        const k: usize = @intFromBool(rows > wide_split);
        timed(&self.wide_ms[k], took, widePrior(@floatFromInt(rows), @floatFromInt(out)));
        average(&self.wide_rows[k], @floatFromInt(rows));
    }

    /// No wide round was worth its time. That time is measured only when one runs, so times taken while the Mac was
    /// short of memory would keep the slot from wide rounds for good: they go back towards the prior, at the speed of the
    /// slot's own narrow forwards, and a round is tried again.
    fn relaxWide(self: *Slot) void {
        const speed = @max(1, self.forwardMs(1) / forward_prior_ms);
        for (&self.wide_ms, self.wide_rows) |*ms, rows| {
            const usual = widePrior(rows, rows) * speed;
            if (ms.* > usual) ms.* += (usual - ms.*) * wide_relax;
        }
    }

    fn widePrior(rows: f32, out: f32) f32 {
        return wide_prior_ms + wide_row_ms * rows + wide_out_ms * out;
    }

    /// The bucket draft `i` of the last round's copy counts in: the round's; or, where a copy is followed through its
    /// changes, that of the repeat as long as it is there.
    fn draftBucket(self: *const Slot, i: usize) usize {
        return if (self.staged) copying.stage(self.bucket, self.copy_since, i) else self.bucket;
    }

    /// Tokens a millisecond of the narrow rounds, as the slot's own plans make them: the head's drafts or the copy's.
    fn narrowRate(self: *const Slot, md: anytype, found: usize) f32 {
        const limit = @min(if (md.max_rows != 0) md.max_rows else md.slots, md.slots);
        const by_copy = self.fastest(&self.copy_comes[self.bucket], 0, @min(limit, 1 + found));
        const by_head = if (md.hp.mtp) self.fastest(&self.comes, self.draftMs(), limit) else Plan{ .n = 1, .rate = 1 };
        return @max(by_copy.rate, by_head.rate) / self.forwardMs(1);
    }

    /// A wide forward of `rows` rows, `out` of them read out, in ms: through the two kinds timed, from the one timed
    /// at the prior's part a row, or the prior.
    fn wideMs(self: *const Slot, rows: usize, out: usize) f32 {
        const r: f32 = @floatFromInt(rows);
        const lo = self.wide_ms[0] != 0;
        const hi = self.wide_ms[1] != 0;
        if (lo and hi and self.wide_rows[1] > self.wide_rows[0] + 8) {
            const slope = (self.wide_ms[1] - self.wide_ms[0]) / (self.wide_rows[1] - self.wide_rows[0]);
            return @max(1, self.wide_ms[0] + @max(slope, 0) * (r - self.wide_rows[0]));
        }
        const k: usize = if (hi) 1 else if (lo) 0 else return widePrior(r, @floatFromInt(out));
        return @max(1, self.wide_ms[k] + (wide_row_ms + wide_out_ms) * (r - self.wide_rows[k]));
    }

    /// A wide copy round: the `again` tokens behind the saved state (from it), `token` and `drafts` (copied from the
    /// text, a repeat `run` tokens long behind them) in one forward of the chunk family, the last `1 + drafts.len`
    /// rows read out; the state after `token` saved. No drafts: the tokens run again and `token` only, the state
    /// after them the slot's (what ends a stretch of wide rounds behind a long run of tokens that came).
    fn wideRound(self: *Slot, md: anytype, token: u32, again: usize, drafts: []const u32, run: usize) !void {
        const st = &self.st;
        const base = st.ids.items.len - again;
        var ids: [2 * model.max_wide]u32 = undefined;
        @memcpy(ids[0..again], st.ids.items[base..]);
        ids[again] = token;
        @memcpy(ids[again + 1 ..][0..drafts.len], drafts);
        const n = again + 1 + drafts.len;
        const out = 1 + drafts.len;
        if (again != 0) self.loadPending(md);
        const twin = if (comptime @TypeOf(md) == *model.Model) model.bench and md.wide_twin and drafts.len > 0 else false;
        if (twin) try self.wideTwin(md, ids[0..n], out);
        const t0 = @TypeOf(md.*).nowMs();
        try md.forwardWide(st, ids[0..n], if (drafts.len > 0) again + 1 else 0, out);
        const took: f32 = @floatCast(@TypeOf(md.*).nowMs() - t0);
        self.wideTimed(n, out, took);
        if (twin) self.wideCompare(md, base + again, out);
        st.ids.shrinkRetainingCapacity(base + again + 1);
        if (drafts.len > 0) {
            try md.saveWide(&self.wide_save);
            self.wide_from = base + again + 1;
        } else {
            self.wide_from = null;
            if (model.clock.on) {
                model.clock.wide_exits += 1;
                model.clock.wide_exit_rows += n;
                model.clock.wide_exit_ns += @intFromFloat(took * 1e6);
            }
        }
        @memcpy(self.drafts[0..drafts.len], drafts);
        var go = run;
        for (drafts, 0..) |d, i| {
            self.proposals[i] = .one(d);
            go = if (go != 0) go + 1 else 0;
            self.repeats[i] = go;
        }
        self.runs += 1;
        self.drafted = drafts.len;
        self.made += drafts.len;
        self.row = 0;
        self.first_row = 0;
        self.chunked = drafts.len > 0;
        self.copying = drafts.len > 0;
        self.shadow_n = 0;
        self.shadow_live = false;
        self.wide_out = out;
    }

    /// The next forward behind a wide round whose drafts did not all come: `again` of them came, run again ahead of
    /// `token` from the saved state. In a wide round if the copy (`copy`, a repeat `run` tokens long) pays; else in the
    /// row family where they fit (`room` rows with `token`'s: the forwards before it run the first of them), with the
    /// copy's drafts if those pay (not the head's: it reads the streams of the token before, which the saved state
    /// does not hold); else in a chunk forward of them and `token` alone.
    fn runAgain(self: *Slot, md: anytype, token: u32, again: usize, copy: []const u32, run: usize, room: usize) !void {
        const st = &self.st;
        if (self.wideOut(md, copy.len, again)) |out| return self.wideRound(md, token, again, copy[0 .. out - 1], run);
        if (again + 1 > room and again + 1 > model.max_rows) return self.wideRound(md, token, again, &.{}, run);
        const base = st.ids.items.len - again;
        var ids: [2 * model.max_wide]u32 = undefined;
        @memcpy(ids[0..again], st.ids.items[base..]);
        self.loadPending(md);
        // The first tokens alone while the rest, `token` and a draft would not fit.
        var at: usize = 0;
        while (again - at + 1 > room) {
            const k = @min(room, again - at);
            try md.forward(st, ids[at..][0..k], 0, false);
            at += k;
        }
        const ahead = again - at;
        ids[again] = token;
        const by_copy = if (!md.copy_drafts) Plan{ .n = 1, .rate = 0 } else self.fastest(&self.copy_comes[self.bucket], 0, @min(room - ahead, 1 + copy.len));
        const d = by_copy.n - 1;
        @memcpy(ids[again + 1 ..][0..d], copy[0..d]);
        try md.forward(st, ids[at .. again + 1 + d], 0, true);
        st.ids.shrinkRetainingCapacity(base + again + 1);
        st.cur = @intCast(ahead);
        if (model.clock.on) {
            model.clock.wide_settles += 1;
            model.clock.wide_settle_rows += again;
        }
        @memcpy(self.drafts[0..d], copy[0..d]);
        var go = run;
        for (copy[0..d], 0..) |c, i| {
            self.proposals[i] = .one(c);
            go = if (go != 0) go + 1 else 0;
            self.repeats[i] = go;
        }
        self.runs += 1;
        self.drafted = d;
        self.made += d;
        self.row = 0;
        self.first_row = ahead;
        self.chunked = false;
        self.copying = d > 0;
        self.shadow_n = 0;
        self.shadow_live = false;
    }

    /// A copied draft, verified. The chance is 1 less the breaks a token: how far apart the breaks lie is what a round's
    /// width hangs on, and an average over the last few dozen drafts forgets that before the next break.
    fn copyCame(self: *Slot, came: bool) void {
        const b = self.draftBucket(self.row);
        const keep = if (self.staged) follow_forget else wide_forget;
        self.wide_seen[b] = self.wide_seen[b] * keep + 1;
        self.wide_broke[b] = self.wide_broke[b] * keep + @as(f32, @floatFromInt(@intFromBool(!came)));
        const broke = self.wide_broke[b] + wide_prior_rows * (1 - wide_comes_prior[b]);
        self.wide_comes[b] = 1 - broke / (self.wide_seen[b] + wide_prior_rows);
    }

    /// A wide round's draft at `row`, verified: the copy's chance of going on, and PERMALLOY_TIMING's counts.
    fn wideVerified(self: *Slot, came: bool) void {
        self.copyCame(came);
        if (!model.clock.on) return;
        const w = &model.clock.wide[model.WideStats.bucket(self.wide_out)];
        if (came) {
            w.stood += 1;
        } else {
            w.breaks += 1;
            w.lost += self.drafted - self.row - 1;
            w.again += self.row;
        }
    }

    /// Back on the state a wide round saved, to run the tokens past it again: the slot holds them still.
    fn loadPending(self: *Slot, md: anytype) void {
        const from = self.wide_from.?;
        md.loadWide(&self.st, self.wide_save.?);
        self.st.ids.shrinkRetainingCapacity(from);
        self.wide_from = null;
    }

    /// Back on the state a wide round saved, the tokens past it let go: what the slot holds is then what its state
    /// has seen, for a request to resume from (or a forward to follow, if none are past it).
    fn dropPending(self: *Slot, md: anytype) void {
        const from = self.wide_from orelse return;
        const st = &self.st;
        // Other tokens may follow: `seen` reads the conversation again.
        if (st.far_upto > from) st.far_upto = std.math.maxInt(usize);
        self.loadPending(md);
        self.drafted = 0;
        self.row = 0;
        self.first_row = 0;
        self.chunked = false;
    }

    /// PERMALLOY_WIDE_TWIN (bench): runs `ids` (a wide round's, from the state it starts from) on the row family, in
    /// forwards of up to 5 rows (the narrow rounds' widest in the speed profile), keeps the logits of its last `out`
    /// rows, and puts the state back as it was. The wide forward that follows overwrites the keys, values and head
    /// history these wrote.
    fn wideTwin(self: *Slot, md: *model.Model, ids: []const u32, out: usize) !void {
        const st = &self.st;
        const vocab = md.hp.vocab;
        if (self.twin_save == null) self.twin_save = .{ .gdn = try md.dev.buffer(md.hp.gdnState()), .hist = try md.dev.buffer(md.hp.histBytes()) };
        if (self.wide_twin_rows.len == 0) self.wide_twin_rows = try gpa.alloc(f32, model.max_wide * vocab);
        const pos = st.ids.items.len;
        const cur = st.cur;
        try md.copyState(self.twin_save.?, st);
        const piece = @min(5, md.slots);
        const first = ids.len - out;
        var at: usize = 0;
        while (at < ids.len) {
            const n = @min(piece, ids.len - at);
            try md.forward(st, ids[at..][0..n], 0, true);
            for (0..n) |m| if (at + m >= first) @memcpy(self.wide_twin_rows[(at + m - first) * vocab ..][0..vocab], md.logitsRow(m));
            at += n;
        }
        st.ids.shrinkRetainingCapacity(pos);
        md.putState(st, cur, self.twin_save.?);
    }

    /// PERMALLOY_WIDE_TWIN: each read-out row of the wide round just run against the row family's (`wideTwin`). A line a
    /// row: `widetwin <position of its token> <row> <best ids the same 0/1> <largest |logit difference| among either
    /// path's best 64> <KL(row family || wide) over the whole vocabulary, nats> <best id, row family> <best id, wide>
    /// <the row family's gap between its best two logits>`.
    fn wideCompare(self: *Slot, md: *model.Model, pos: usize, out: usize) void {
        const vocab = md.hp.vocab;
        for (0..out) |m| {
            const one = self.wide_twin_rows[m * vocab ..][0..vocab];
            const wide = md.logitsRow(m);
            var cands: [sample.max_cands]model.Cand = undefined;
            const lse_wide = md.top(m, &cands);
            var mine: [sample.max_cands]model.Cand = undefined;
            const gap = topOf(one, &mine);
            var worst: f32 = 0;
            for (cands) |c| worst = @max(worst, @abs(one[c.id] - wide[c.id]));
            for (mine) |c| worst = @max(worst, @abs(one[c.id] - wide[c.id]));
            var big: f64 = -std.math.inf(f64);
            for (one) |v| big = @max(big, v);
            var total: f64 = 0;
            for (one) |v| total += @exp(@as(f64, v) - big);
            const lse_one = big + @log(total);
            var kl: f64 = 0;
            for (one, wide) |a, b| {
                const la = @as(f64, a) - lse_one;
                kl += @exp(la) * (la - (@as(f64, b) - lse_wide));
            }
            std.debug.print("widetwin {d} {d} {d} {e} {e} {d} {d} {d:.5}\n", .{ pos + m, m, @intFromBool(mine[0].id == cands[0].id), worst, kl, mine[0].id, cands[0].id, gap });
        }
    }

    /// The best `out.len` of `row`, best first (the lower id on a tie); the gap between the best two.
    fn topOf(row: []const f32, out: []model.Cand) f32 {
        var n: usize = 0;
        for (row, 0..) |v, i| {
            if (n == out.len and v <= out[n - 1].logit) continue;
            var k = if (n < out.len) n else n - 1;
            while (k > 0 and out[k - 1].logit < v) : (k -= 1) out[k] = out[k - 1];
            out[k] = .{ .id = @intCast(i), .logit = v };
            if (n < out.len) n += 1;
        }
        return out[0].logit - out[1].logit;
    }

    const Plan = struct { n: usize, rate: f32 };

    /// PERMALLOY_TWIN (bench): runs `ids` (the token and its draft) as two forwards of one row from the slot's state, keeps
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
        try md.copyState(self.twin_save.?, st);
        for (ids, 0..) |id, m| {
            try md.forward(st, &.{id}, 0, true);
            @memcpy(self.twin_rows[m * vocab ..][0..vocab], md.logitsRow(0));
        }
        st.ids.shrinkRetainingCapacity(pos);
        md.putState(st, cur, self.twin_save.?);
    }

    /// PERMALLOY_TWIN: each row of the 2-row forward just run against the 1-row forward of the same token on the same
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

    /// PERMALLOY_GPU_CHAIN: up to `n - 1` drafts behind `ids[0]` drawn on the GPU, one pass of the head behind another
    /// (`model.Model.draftChain`), into `ids[1..]`: how many. Null where it cannot: the sampler's chain does
    /// not run there (`Sampler.forGpu`), or the head drafts over every id here.
    fn draftOnGpu(self: *Slot, md: anytype, ids: *[model.slots]u32, n: usize) !?usize {
        if (comptime @TypeOf(md) != *model.Model) return null;
        if (md.links == null) return null;
        const sp = self.sampler.?;
        const like = sp.forGpu() orelse return null;
        if (!md.canChain(&self.st)) return null;
        const t0 = model.Model.nowMs();
        var picks: [model.slots - 1]model.Pick = undefined;
        for (picks[0 .. n - 1]) |*p| {
            p.* = like;
            p.chain = md.chain;
            p.least = md.least;
            p.u = sp.rng.random().float(f32);
        }
        var out: [model.slots - 1]*const model.Drawn = undefined;
        const made = try md.draftChain(&self.st, ids[0], picks[0 .. n - 1], &out);
        for (out[0..made], 1..) |d, i| {
            ids[i] = d.id;
            const q = &self.proposals[i - 1];
            // The GPU wrote it: a kernel of another build's layout must not run the copy out of bounds.
            if (d.n > sample.max_cands) return error.BadDraft;
            q.n = d.n;
            @memcpy(q.ids[0..d.n], d.ids[0..d.n]);
            @memcpy(q.p[0..d.n], d.p[0..d.n]);
            self.chance[i - 1] = q.of(d.id);
            self.top_chance[i - 1] = q.p[0];
            if (model.clock.on) model.clock.made += 1;
        }
        timed(&self.draft_ms, @floatCast((model.Model.nowMs() - t0) / @as(f64, @floatFromInt(made))), self.draftMs());
        return if (out[made - 1].kept != 0) made else made - 1;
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
                timed(&self.draft_ms, @floatCast(@TypeOf(md.*).nowMs() - t0), self.draftMs());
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
            if (!drawn) timed(&self.draft_ms, @floatCast(@TypeOf(md.*).nowMs() - t0), self.draftMs());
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

    /// The place of `token` among the head's candidates by their chance (0: its best; -1: not among them), for
    /// PERMALLOY_DRAFTLOG: how often the token that came was the head's second or third pick says what drafting more
    /// than one candidate at a place could gain.
    fn rankIn(q: *const sample.Proposal, token: u32) i32 {
        const w = for (q.ids[0..q.n], q.p[0..q.n]) |id, p| {
            if (id == token) break p;
        } else return -1;
        var above: i32 = 0;
        for (q.p[0..q.n]) |p| above += @intFromBool(p > w);
        return above;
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

    /// `average` of a time that `prior` stands for until one is taken. A forward now and then waits for memory, or for
    /// another program on the GPU, for seconds: one value counts as twice the average at most, the first as four times the
    /// prior, so that one stall does not decide the plans of the many forwards after it.
    fn timed(avg: *f32, value: f32, prior: f32) void {
        average(avg, @min(value, if (avg.* == 0) 4 * prior else 2 * avg.*));
    }

    /// A moving average over about the last 8 values; the first value starts it.
    fn average(avg: *f32, value: f32) void {
        avg.* = if (avg.* == 0) value else avg.* + (value - avg.*) / 8;
    }

    const Match = copying.Match;

    /// The tokens that followed the longest earlier run of the text's last tokens (those of `ids` and `token`), the
    /// latest of the longest, up to `out.len` of them, into `out`: how many, and how long the run is (`run`, in tokens,
    /// at most `copy_far`), also as the bucket its chance of coming is kept in: a repeat of a few tokens is a phrase
    /// that happens, one of many is a quote.
    fn copied(ids: []const u32, token: u32, out: []u32, window: usize) Match {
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
        return .{ .n = n, .bucket = copying.bucketOf(best), .run = best, .from = from };
    }

    /// Keeps `state`, the recurrent state after `pos` tokens (null: the slot's own).
    pub fn mark(self: *Slot, md: anytype, periodic: bool, pos: usize, state: ?model.Recurrent) !void {
        if (self.marks.items.len > 0 and self.marks.getLast().pos == pos) return;
        // The marks near the end of the prompt before have served: the older one's memory goes to this one.
        var near: usize = 0;
        var oldest: usize = 0;
        var opened = false;
        for (self.marks.items, 0..) |old, i| {
            opened = opened or old.opening;
            if (old.periodic or old.opening) continue;
            if (near == 0) oldest = i;
            near += 1;
        }
        const reused = if (periodic) self.thin(pos, marks_most - 1) else if (near >= 2) self.retire(oldest, pos) else null;
        // Without memory for one more, the conversation goes on without this mark: it only saves reading later.
        const kept = reused orelse (model.Recurrent.init(md) catch return);
        const m = Mark{ .pos = pos, .periodic = periodic, .opening = !periodic and !opened and near == 0, .state = kept };
        errdefer m.state.deinit();
        if (state) |from| md.copyRecurrent(m.state, from) else try md.copyState(m.state, &self.st);
        try self.marks.append(gpa, m);
    }

    /// Keeps the recurrent state after the tokens the slot holds, a reply's: the oldest of two such marks gives its
    /// memory to this one.
    pub fn markReply(self: *Slot, md: anytype) !void {
        const pos = self.st.ids.items.len;
        var replies: usize = 0;
        var oldest: usize = 0;
        for (self.marks.items, 0..) |m, i| {
            if (!m.reply) continue;
            if (replies == 0) oldest = i;
            replies += 1;
        }
        const reused = if (replies >= 2) self.retire(oldest, pos) else null;
        // The next one is a `reply_interval` on, also where there was no memory for this one (`mark`).
        self.reply_mark = pos;
        const kept = reused orelse (model.Recurrent.init(md) catch return);
        // Periodic: the prompt-end marks' reuse in `mark` leaves it be.
        const m = Mark{ .pos = pos, .periodic = true, .reply = true, .state = kept };
        errdefer m.state.deinit();
        try md.copyState(m.state, &self.st);
        try self.marks.append(gpa, m);
    }

    /// Mark `i` has served near an end, a new one at `pos` taking its place: its memory, for the new one. Where the
    /// marks along the conversation left a gap of `interval` before it (tokens that a reply brought, which no prompt
    /// forward ends in), it stays as one of them instead.
    fn retire(self: *Slot, i: usize, pos: usize) ?model.Recurrent {
        const m = &self.marks.items[i];
        var before: usize = 0;
        for (self.marks.items[0..i]) |old| if (old.lasting() or old.opening) {
            before = old.pos;
        };
        if (m.pos - before < self.interval) return self.marks.orderedRemove(i).state;
        m.periodic = true;
        m.reply = false;
        return self.thin(pos, marks_most);
    }

    /// With more than `most` marks along the conversation, takes out the one whose neighbours lie closest together
    /// (`pos`: the mark to come), for its memory.
    fn thin(self: *Slot, pos: usize, most: usize) ?model.Recurrent {
        const marks = self.marks.items;
        var count: usize = 0;
        var least: usize = std.math.maxInt(usize);
        var at: usize = 0;
        for (marks, 0..) |m, i| {
            if (!m.lasting()) continue;
            count += 1;
            const gap = (if (i + 1 < marks.len) marks[i + 1].pos else pos) - (if (i > 0) marks[i - 1].pos else 0);
            if (gap < least) {
                least = gap;
                at = i;
            }
        }
        return if (count > most) self.marks.orderedRemove(at).state else null;
    }

    /// The last mark at or before `keep` tokens, for a copy of the slot to start from: 0 without one. Tokens past a wide
    /// round's saved state are not settled yet.
    fn markBefore(self: *const Slot, keep: usize) usize {
        const limit = @min(keep, self.wide_from orelse keep);
        var pos: usize = 0;
        for (self.marks.items) |m| {
            if (m.pos > limit) break;
            pos = m.pos;
        }
        return pos;
    }

    /// Where `rewind` to `keep` tokens leaves the slot.
    fn standsAt(self: *const Slot, keep: usize) usize {
        const held = self.wide_from orelse self.st.ids.items.len;
        return if (held <= keep) held else self.markBefore(keep);
    }

    /// This slot as `from` stood at its last mark at or before `keep` tokens (none: no tokens), `from` left whole: the
    /// marks up to there, the tokens' histories and the recurrent state, copied on the GPU. What the slot held before
    /// is let go.
    fn forkFrom(self: *Slot, md: *model.Model, from: *const Slot, keep: usize) !void {
        self.rewind(md, 0);
        for (self.marks.items) |m| {
            m.state.deinit();
        }
        self.marks.clearRetainingCapacity();
        const limit = from.markBefore(keep);
        var last: ?Mark = null;
        for (from.marks.items) |m| {
            if (m.pos > limit) break;
            const copy = Mark{ .pos = m.pos, .periodic = m.periodic, .reply = m.reply, .opening = m.opening, .state = try .init(md) };
            errdefer copy.state.deinit();
            md.copyRecurrent(copy.state, m.state);
            try self.marks.append(gpa, copy);
            last = copy;
        }
        const pos = if (last) |m| m.pos else 0;
        try self.st.copyPrefix(gpa, md, &from.st, pos);
        self.st.restore(md, if (last) |m| m.state else null, pos);
        self.reply_mark = pos;
    }

    /// Back to no tokens and no marks, whatever the slot held.
    fn clear(self: *Slot, md: *model.Model) !void {
        for (self.marks.items) |m| {
            m.state.deinit();
        }
        self.marks.clearRetainingCapacity();
        self.wide_from = null;
        self.drafted = 0;
        self.row = 0;
        self.first_row = 0;
        self.chunked = false;
        self.reply_mark = 0;
        self.kept = null;
        self.st.restore(md, null, 0);
        self.st.far_upto = std.math.maxInt(usize);
        self.spoiled = md.dev.copyFailed();
        if (self.spoiled) return error.GpuCommandFailed;
    }

    /// Cuts the slot back to its last state at or before `keep` tokens, unless it holds no more than that.
    pub fn rewind(self: *Slot, md: *model.Model, keep: usize) void {
        self.dropPending(md);
        while (self.marks.items.len > 0 and self.marks.getLast().pos > keep) {
            const m = self.marks.pop().?;
            m.state.deinit();
        }
        if (self.st.ids.items.len <= keep) return;
        const m = self.marks.getLastOrNull();
        self.st.restore(md, if (m) |x| x.state else null, if (m) |x| x.pos else 0);
        if (md.dev.copyFailed()) self.spoiled = true;
    }
};

pub const max_slots = 4;

/// What a slot has learned from its decode forwards, which decides how many rows the next ones run: the fields of `Slot`.
const learned = .{ "wide_comes", "wide_seen", "wide_broke", "wide_ms", "wide_rows", "comes", "copy_comes", "head_comes", "forward_ms", "draft_ms", "by_chance", "first_comes" };

/// A slot on disk (`Cache.save`): this, then its lists, `KeptImage`s, `KeptMark`s and ids. The buffers are the file's parts
/// (`Cache.partsOf`). Where each token is follows from the ids.
const Kept = extern struct {
    tokens: u32,
    marks: u32,
    images: u32,
    /// `model.State`'s own, of the slots of its recurrent state and the log.
    cur: u32,
    base: u32,
    log_at: u32,
    log_n: u32,
    last_n: u32,
    /// `Slot`'s own.
    used: u64,
    reply_mark: u64,
    runs: u64,
    copy_runs: u64,
    rates: [rates_n]f32,

    const rates_n = blk: {
        var n: usize = 0;
        for (learned) |field| n += @sizeOf(@FieldType(Slot, field)) / 4;
        break :blk n;
    };
    /// Past any count of requests or tokens a server comes to.
    const most_count = 1 << 40;
    /// Past any rate, and any time in ms.
    const most_rate = 1e6;

    /// The longest `meta` of a slot of `ctx` tokens.
    fn most(ctx: usize) usize {
        return @sizeOf(Kept) + most_images * @sizeOf(KeptImage) + most_marks * @sizeOf(KeptMark) + ctx * 4;
    }

    /// Whether updates of the log stand between slot `base` and the state (`model.State.log`).
    fn waits(k: *const Kept) bool {
        return k.last_n != 0;
    }

    /// Whether the numbers are ones that a slot of `md` can have.
    fn sane(k: *const Kept, md: *const model.Model) bool {
        for ([_]u64{ k.used, k.reply_mark, k.runs, k.copy_runs }) |n| if (n > most_count) return false;
        for (k.rates) |r| if (!(r >= 0 and r <= most_rate)) return false;
        return k.tokens > 0 and k.tokens <= md.ctx and k.marks <= most_marks and k.images <= most_images and k.cur < md.slots and k.base < md.slots and
            k.log_at < model.gdn_log and k.log_n < model.gdn_log_flush and k.last_n <= md.slots and (md.gdn_lazy or !k.waits());
    }
};
const KeptMark = extern struct { pos: u32, periodic: u8, reply: u8, opening: u8, zero: u8 = 0 };
const KeptImage = extern struct { id: u32, gh: u32, gw: u32, zero: u32 = 0, len: u64, digest: [32]u8 };
/// Those along a conversation, the opening's, two near the prompt's end and the reply's two (`marks_most`), and as many again.
const most_marks = 2 * (marks_most + 5);
/// `api.images_kept`.
const most_images = 32;

/// `model.Model.loadWide` without the GPU, for `Cache.save`.
const ByCpu = struct {
    md: *const model.Model,

    fn loadWide(self: ByCpu, st: *model.State, from: model.Recurrent) void {
        const to = st.recurrent(self.md, 0);
        const gdn = self.md.hp.gdnState();
        const hist = self.md.hp.histBytes();
        @memcpy(to.gdn.bytes()[to.gdn_at..][0..gdn], from.gdn.bytes()[from.gdn_at..][0..gdn]);
        @memcpy(to.hist.bytes()[to.hist_at..][0..hist], from.hist.bytes()[from.hist_at..][0..hist]);
        st.stands(0);
    }
};

pub const Cache = struct {
    md: *model.Model,
    slots: [max_slots]?Slot = @splat(null),
    /// The slots in use, the first `count` (`--slots`).
    count: usize = max_slots,
    clock: u64 = 0,
    /// Tokens between periodic marks: 8,192, more where the context would take over 16 of them. A request that
    /// changes the conversation before its end (an edited or trimmed message) reads again from the last mark before
    /// the change: up to `interval` - 1 tokens more than the change itself needs.
    interval: usize,

    pub fn init(md: *model.Model) Cache {
        return .{ .md = md, .interval = markInterval(md.ctx) };
    }

    /// PERMALLOY_MARK_INTERVAL (bench): the tokens between periodic marks, 512 at least. A mark holds the recurrent
    /// state (`Hparams.gdnState` + `histBytes`: about 66 MB for Qwen4-35B-A3B), and a prompt forward ends at each,
    /// so a short interval costs memory and splits the prompt's chunks.
    fn markInterval(ctx: usize) usize {
        const default = @max(8192, ctx / 16);
        const v = model.knob("PERMALLOY_MARK_INTERVAL") orelse return default;
        const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return default;
        return if (n == 0) default else @max(512, n);
    }

    /// Runs the first `count` slots once, the first over a full forward: a slot's buffers, its marks' and the
    /// weights are slow the first time the GPU takes them, which is now rather than in a request. A slot left out
    /// takes its memory when a conversation first needs it.
    pub fn warm(self: *Cache, count: usize) !void {
        // PERMALLOY_WARM_ROWS (bench): a shorter forward than the longest, which takes seconds of the load.
        const rows = if (model.knob("PERMALLOY_WARM_ROWS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch self.md.chunk_rows else self.md.chunk_rows;
        const ids = try gpa.alloc(u32, @min(@max(1, @min(rows, self.md.chunk_rows)) + 1, self.md.ctx));
        defer gpa.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(1000 + 7 * i);
        for (self.slots[0..count], 0..) |*s, i| {
            s.* = .{ .st = try model.State.init(self.md, if (i == 0) ids.len else 2) };
            while (try s.*.?.prefill(self.md, if (i == 0) ids else ids[0..2], self.interval)) {}
            s.*.?.rewind(self.md, 0);
        }
    }

    /// Clears the slots a request ended in an error in (`Slot.spoiled`). Nothing of that request may still run.
    pub fn mend(self: *Cache) !void {
        for (&self.slots) |*s| if (s.*) |*slot| if (slot.spoiled) try slot.clear(self.md);
    }

    /// Lets go of what slot `at` holds and of the memory it took for it.
    pub fn erase(self: *Cache, at: usize) !void {
        if (at >= self.count) return;
        const slot = if (self.slots[at]) |*s| s else return;
        errdefer slot.spoiled = true;
        try slot.clear(self.md);
        slot.used = 0;
        try slot.st.setRoom(self.md, 0);
    }

    /// Cuts every slot back to before its first token of id `id`: an image whose rows the model no longer keeps. A
    /// later prompt that holds another picture under the same id then cannot resume from this one's rows.
    pub fn forget(self: *Cache, id: u32) void {
        for (&self.slots) |*s| if (s.*) |*slot| {
            if (std.mem.indexOfScalar(u32, slot.st.ids.items, id)) |at| slot.rewind(self.md, at);
        };
    }

    /// Writes what slot `at` holds to `folder`: the bytes of the file. 0: there is nothing to write. Its file is there already,
    /// no request having run in the slot since; or the slot is empty, and a file under its name stays: it may be one that was
    /// not taken up, or the last good one of a slot that a failed request emptied. What the slot holds stays as it is, whatever
    /// comes of it. Nothing may run on the GPU in the slot, and the GPU is not used: it may be failing.
    pub fn save(self: *Cache, at: usize, folder: *disk.Folder) !u64 {
        const md = self.md;
        const slot = if (self.slots[at]) |*s| s else return 0;
        if (slot.spoiled) return 0;
        // As the next request would: the tokens past a wide round's saved state have none of their own.
        slot.dropPending(ByCpu{ .md = md });
        const st = &slot.st;
        const ids = st.ids.items;
        if (ids.len == 0) return 0;
        const now = [2]u64{ slot.used, ids.len };
        if (slot.kept) |then| if (std.mem.eql(u64, &then, &now) and try folder.has(at)) return 0;

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var images: std.ArrayList(KeptImage) = .empty;
        var rows: std.ArrayList([]u8) = .empty;
        var before: ?u32 = null;
        for (ids) |id| {
            defer before = id;
            if (!model.isImage(id) or id == before) continue;
            for (images.items) |i| {
                if (i.id == id) break;
            } else {
                const i = for (md.images.items) |i| {
                    if (i.id == id) break i;
                } else return error.UnknownImage;
                try images.append(a, .{ .id = id, .gh = i.gh, .gw = i.gw, .len = i.len, .digest = i.digest });
                try rows.append(a, @constCast(std.mem.sliceAsBytes(i.rows)));
            }
        }
        var kept = std.mem.zeroes(Kept);
        inline for (.{ "cur", "base", "log_at", "log_n", "last_n" }) |field| @field(kept, field) = @field(st, field);
        inline for (.{ "used", "reply_mark", "runs", "copy_runs" }) |field| @field(kept, field) = @field(slot, field);
        kept.tokens = @intCast(ids.len);
        kept.marks = @intCast(slot.marks.items.len);
        kept.images = @intCast(images.items.len);
        var n: usize = 0;
        inline for (learned) |field| {
            const bytes = std.mem.asBytes(&@field(slot, field));
            @memcpy(std.mem.sliceAsBytes(&kept.rates)[n..][0..bytes.len], bytes);
            n += bytes.len;
        }
        // What `restore` would not take is not written.
        if (!kept.sane(md)) return error.NotKept;
        var meta: std.ArrayList(u8) = .empty;
        try meta.appendSlice(a, std.mem.asBytes(&kept));
        try meta.appendSlice(a, std.mem.sliceAsBytes(images.items));
        for (slot.marks.items) |m| {
            try meta.appendSlice(a, std.mem.asBytes(&KeptMark{ .pos = @intCast(m.pos), .periodic = @intFromBool(m.periodic), .reply = @intFromBool(m.reply), .opening = @intFromBool(m.opening) }));
        }
        try meta.appendSlice(a, std.mem.sliceAsBytes(ids));
        const bytes = try folder.write(at, meta.items, try partsOf(a, md, &kept, st, slot.marks.items, rows.items));
        slot.kept = now;
        return bytes;
    }

    /// The bytes of a slot's buffers that count, in the order of its file: the tokens' histories, the recurrent state (the
    /// updates that wait for it as they are, so that the next forward adds up the same numbers in the same order), the marks'
    /// and the images' rows.
    fn partsOf(a: std.mem.Allocator, md: *const model.Model, k: *const Kept, st: *const model.State, marks: []const Mark, images: []const []u8) ![]const []u8 {
        const hp = md.hp;
        const gdn = hp.gdnState();
        var parts: std.ArrayList([]u8) = .empty;
        try parts.append(a, st.kv_k.bytes()[0 .. k.tokens * hp.kvStride() * 2]);
        try parts.append(a, st.kv_v.bytes()[0 .. k.tokens * hp.kvStride() * 2]);
        try parts.append(a, st.idx_k.bytes()[0 .. k.tokens * hp.idxStride() * 2]);
        try parts.append(a, st.idx_b.bytes()[0 .. k.tokens / hp.compress * hp.idxStride() * 2]);
        // Of the slot the state stands in the conv's inputs count; its matrices are the base's with the updates done.
        try parts.append(a, st.gdn.bytes()[k.cur * gdn ..][0..gdn]);
        if (k.waits()) {
            if (k.base != k.cur) try parts.append(a, st.gdn.bytes()[k.base * gdn ..][0..gdn]);
            try parts.append(a, st.log.bytes()[0..model.State.logBytes(md)]);
        }
        try parts.append(a, st.hist.bytes()[k.cur * hp.histBytes() ..][0..hp.histBytes()]);
        for (marks) |m| {
            try parts.append(a, m.state.gdn.bytes()[m.state.gdn_at..][0..gdn]);
            try parts.append(a, m.state.hist.bytes()[m.state.hist_at..][0..hp.histBytes()]);
        }
        try parts.appendSlice(a, images);
        return parts.items;
    }

    /// The lengths of `partsOf`, from the file's word for them alone.
    fn lengthsOf(a: std.mem.Allocator, md: *const model.Model, k: *const Kept, images: []const KeptImage) ![]const u64 {
        const hp = md.hp;
        const gdn = hp.gdnState();
        var all: std.ArrayList(u64) = .empty;
        try all.appendSlice(a, &.{ k.tokens * hp.kvStride() * 2, k.tokens * hp.kvStride() * 2, k.tokens * hp.idxStride() * 2, k.tokens / hp.compress * hp.idxStride() * 2, gdn });
        if (k.waits()) {
            if (k.base != k.cur) try all.append(a, gdn);
            try all.append(a, model.State.logBytes(md));
        }
        try all.append(a, hp.histBytes());
        for (0..k.marks) |_| try all.appendSlice(a, &.{ gdn, hp.histBytes() });
        for (images) |i| try all.append(a, @as(u64, i.gh) * i.gw * hp.dim * 4);
        return all.items;
    }

    /// Slot `at`, which must be empty, as its file in `folder` says it was: how many tokens it holds then, 0 without a file.
    /// `sees`: the server has a vision tower, without which no picture is taken. On an error the slot is empty: nothing of
    /// the file is taken up before all of it was looked at.
    pub fn restore(self: *Cache, at: usize, folder: *const disk.Folder, sees: bool) !usize {
        const md = self.md;
        const file = try folder.read(at, Kept.most(md.ctx)) orelse return 0;
        defer file.close();
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        if (file.meta.len < @sizeOf(Kept)) return error.Damaged;
        const k: *const Kept = @ptrCast(file.meta.ptr);
        if (!k.sane(md)) return error.Damaged;
        const rest = file.meta[@sizeOf(Kept)..];
        const images_len = k.images * @sizeOf(KeptImage);
        const marks_len = k.marks * @sizeOf(KeptMark);
        if (rest.len != images_len + marks_len + @as(usize, k.tokens) * 4) return error.Damaged;
        const images: []const KeptImage = @alignCast(std.mem.bytesAsSlice(KeptImage, rest[0..images_len]));
        const marks: []const KeptMark = @alignCast(std.mem.bytesAsSlice(KeptMark, rest[images_len..][0..marks_len]));
        const ids: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, rest[images_len + marks_len ..]));
        if (images.len > 0 and !sees) return error.NoVisionTower;
        // A conversation held each of its pictures whole once.
        var shown: u64 = 0;
        for (images, 0..) |i, n| {
            shown += std.math.mul(u64, i.gh, i.gw) catch return error.Damaged;
            if (!model.isImage(i.id) or i.gh == 0 or i.gw == 0 or shown > md.ctx) return error.Damaged;
            for (images[0..n]) |other| if (other.id == i.id) return error.Damaged;
        }
        for (ids) |id| if (model.isImage(id)) {
            for (images) |i| {
                if (i.id == id) break;
            } else return error.Damaged;
        } else if (id >= md.hp.vocab) return error.Damaged;
        var last: u32 = 0;
        for (marks) |m| {
            if (m.pos <= last or m.pos > k.tokens or m.periodic > 1 or m.reply > 1 or m.opening > 1) return error.Damaged;
            last = m.pos;
        }
        if (!file.holds(try lengthsOf(a, md, k, images))) return error.Damaged;
        // Another conversation's picture under the same id: one of the two would be taken for the other.
        var known: usize = md.images.items.len;
        for (images) |i| for (md.images.items) |have| if (have.id == i.id) {
            if (have.len != i.len or !std.mem.eql(u8, &have.digest, &i.digest) or have.gh != i.gh or have.gw != i.gw) return error.OtherImage;
            known -= 1;
        };
        if (known + images.len > most_images) return error.TooManyImages;

        if (self.slots[at] == null) self.slots[at] = .{ .st = try .init(md, k.tokens) };
        const slot = &self.slots[at].?;
        const st = &slot.st;
        std.debug.assert(st.ids.items.len == 0 and slot.marks.items.len == 0);
        // Its buffers may hold a part of the file by then. A slot that cannot be cleared stays `spoiled`.
        errdefer self.erase(at) catch {};
        try st.setRoom(md, k.tokens);
        try slot.marks.ensureTotalCapacity(gpa, marks.len);
        for (marks) |m| {
            slot.marks.appendAssumeCapacity(.{ .pos = m.pos, .periodic = m.periodic == 1, .reply = m.reply == 1, .opening = m.opening == 1, .state = try .init(md) });
        }
        // The images' rows, until the model has them.
        const heap = std.heap.c_allocator;
        const rows = try a.alloc([]f32, images.len);
        var made: usize = 0;
        errdefer for (rows[0..made]) |r| heap.free(r);
        for (images, rows) |i, *r| {
            r.* = try heap.alloc(f32, @as(usize, i.gh) * i.gw * md.hp.dim);
            made += 1;
        }
        const bytes = try a.alloc([]u8, rows.len);
        for (rows, bytes) |r, *b| b.* = std.mem.sliceAsBytes(r);
        try file.fill(try partsOf(a, md, k, st, slot.marks.items, bytes));

        try md.images.ensureUnusedCapacity(md.gpa, images.len);
        made = 0;
        for (images, rows) |i, r| {
            for (md.images.items) |have| {
                if (have.id == i.id) break;
            } else {
                md.images.appendAssumeCapacity(.{ .id = i.id, .digest = i.digest, .len = @intCast(i.len), .gh = i.gh, .gw = i.gw, .rows = r, .used = 0 });
                continue;
            }
            heap.free(r);
        }
        try st.setIds(md, ids);
        inline for (.{ "cur", "base", "log_at", "log_n", "last_n" }) |field| @field(st, field) = @field(k, field);
        inline for (.{ "used", "reply_mark", "runs", "copy_runs" }) |field| @field(slot, field) = @intCast(@field(k, field));
        var n: usize = 0;
        inline for (learned) |field| {
            const to = std.mem.asBytes(&@field(slot, field));
            @memcpy(to, std.mem.sliceAsBytes(&k.rates)[n..][0..to.len]);
            n += to.len;
        }
        slot.interval = self.interval;
        slot.kept = .{ slot.used, ids.len };
        self.clock = @max(self.clock, slot.used);
        return ids.len;
    }

    /// What a slot has for a prompt.
    const Offer = struct {
        /// The tokens it holds, and those of them that the prompt starts with.
        held: usize = 0,
        shared: usize = 0,
        /// Where the prompt's reading would go on in the slot itself, and in a copy of it.
        here: usize = 0,
        copied: usize = 0,
        used: u64 = 0,

        /// What taking the slot for other tokens costs (`place`).
        fn loss(o: Offer, clock: u64) f64 {
            return @as(f64, @floatFromInt(o.held - @min(o.here, o.held))) / @as(f64, @floatFromInt(clock - o.used + 1));
        }
    };

    /// The slot to read the prompt in, and the one whose start to copy there first.
    const Place = struct { at: usize, from: ?usize = null };

    /// Where a prompt goes. `want` names the slot. Else the slot that saves the most reading takes it, unless that would
    /// cut away over half of what it holds (a side request, a new chat under the same system prompt). Then the slot
    /// goes that costs the least to lose: the tokens that would have to be read again, over how many requests ago it was
    /// used, so that neither a short side request pushes out the long conversation it interrupts, nor a chat long left the
    /// one in use. In both cases the start is copied from the slot that has the most of it, where that saves reading.
    fn place(offers: []const Offer, want: ?usize, clock: u64) Place {
        var best: usize = 0;
        var source: usize = 0;
        for (offers, 0..) |o, i| {
            if (o.here > offers[best].here) best = i;
            if (o.copied > offers[source].copied) source = i;
        }
        const at = want orelse at: {
            if (offers[best].here > 0 and 2 * offers[best].shared >= offers[best].held) return .{ .at = best };
            var least: usize = 0;
            for (offers, 0..) |o, i| {
                if (o.loss(clock) < offers[least].loss(clock)) least = i;
            }
            break :at least;
        };
        // A copy moves every token it saves, at a small part of what reading them costs: not for a few tokens more.
        const gain = offers[source].copied -| offers[at].here;
        return .{ .at = at, .from = if (source != at and gain > offers[source].copied / 64) source else null };
    }

    /// The slot to run `prompt` in (`place`; `want`: a request's `id_slot`), holding the longest start of the prompt
    /// that a slot had a state for: cut back to it, or copied from another slot, which stays whole.
    /// The slot gets room for the prompt and a reply of `reply` tokens before any of it runs, so nothing grows, stalls
    /// or runs out of memory in the middle of a reply. Without that memory: error.NoRoomInMemory, and the slot keeps
    /// what the prompt shares with it, or nothing where another slot's start was to be copied.
    pub fn acquire(self: *Cache, prompt: []const u32, want: ?usize, reply: usize) !*Slot {
        // A token is always left to run: its logits are the reply's first.
        const most = prompt.len - 1;
        var offers: [max_slots]Offer = @splat(.{});
        for (self.slots[0..self.count], offers[0..self.count]) |*s, *o| if (s.*) |*x| {
            const ids = x.st.ids.items;
            const shared = std.mem.indexOfDiff(u32, ids, prompt) orelse prompt.len;
            const keep = @min(shared, most);
            o.* = .{ .held = ids.len, .shared = shared, .here = x.standsAt(keep), .copied = x.markBefore(keep), .used = x.used };
        };
        const named = if (want) |w| (if (w < self.count) w else null) else null;
        const to = place(offers[0..self.count], named, self.clock);
        const at = to.at;
        const keep = @min(offers[at].shared, most);
        // A round may run past the reply's last token: a wide one's rows, and the forward sent ahead of it.
        const need = prompt.len +| reply +| 4 * model.max_wide;
        if (self.slots[at] == null) self.slots[at] = .{ .st = model.State.init(self.md, need) catch return error.NoRoomInMemory };
        const slot = &self.slots[at].?;
        {
            errdefer slot.spoiled = true;
            slot.rewind(self.md, if (to.from != null) 0 else keep);
            if (slot.spoiled or self.md.dev.copyFailed()) return error.GpuCommandFailed;
        }
        const clock = os.nowNs();
        const had = slot.st.room;
        slot.st.setRoom(self.md, need) catch |e| return if (e == error.OutOfMemory) error.NoRoomInMemory else e;
        if (slot.st.room != had) std.debug.print("conversation {d}: room for {d} tokens, before {d} ({d} held, {d:.0} ms)\n", .{ at, slot.st.room.?, had.?, slot.st.ids.items.len, os.msSince(clock) });
        errdefer slot.spoiled = true;
        if (to.from) |i| slot.forkFrom(self.md, &self.slots[i].?, @min(offers[i].shared, most)) catch |e| return if (e == error.OutOfMemory) error.NoRoomInMemory else e;
        self.clock += 1;
        slot.used = self.clock;
        if (slot.spoiled or self.md.dev.copyFailed()) return error.GpuCommandFailed;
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

test "a slot's times: the first starts the average, later ones move it an eighth, and a row count never timed goes by the nearest" {
    var sl: Slot = .{ .st = undefined };
    try std.testing.expectEqual(@as(f32, forward_prior_ms) * row_ratio[2], sl.forwardMs(3));
    try std.testing.expectApproxEqAbs(@as(f32, draft_ratio) * sl.forwardMs(1), sl.draftMs(), 1e-6);
    Slot.average(&sl.draft_ms, 2);
    try std.testing.expectEqual(@as(f32, 2), sl.draftMs());
    Slot.average(&sl.draft_ms, 10);
    try std.testing.expectEqual(@as(f32, 3), sl.draftMs());
    Slot.average(&sl.draft_ms, 3 - 1.6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.8), sl.draftMs(), 1e-6);
    sl.forward_ms[0] = 10;
    sl.forward_ms[4] = 40;
    try std.testing.expectEqual(@as(f32, 40), sl.forwardMs(5));
    try std.testing.expectApproxEqAbs(@as(f32, 10) * row_ratio[1] / row_ratio[0], sl.forwardMs(2), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 40) * row_ratio[3] / row_ratio[4], sl.forwardMs(4), 1e-4);
}

test "the draft count makes the most tokens a millisecond, and none when drafts rarely come" {
    var slot: Slot = .{ .st = undefined };
    // The times measured at 7K: 11.3, 15.4, 19.3 and 23.8 ms for 1 to 4 rows; a draft 1.25 ms.
    slot.forward_ms = .{ 11.3, 15.4, 19.3, 23.8, 0, 0, 0, 0 };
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

    /// The copy toy's target (`Fake.toy`): after `cur`, the next token of a cycle of V is likely, but at the places
    /// `edited` names the one after it is likelier (greedy: it is picked), as an edit of a quoted text. `at` is the
    /// place of the token to come. Nothing else matters: no penalties.
    fn copyTarget(cur: u32, at: usize) [V]model.Cand {
        var out: [V]model.Cand = undefined;
        for (&out, 0..) |*c, i| c.* = .{ .id = @intCast(i), .logit = 0 };
        out[(cur + 1) % V].logit = 2.2;
        if (edited(at)) out[(cur + 2) % V].logit = 2.6;
        std.mem.sort(model.Cand, &out, {}, better);
        return out;
    }

    /// About 7 places in 100, at gaps of every length (a mixed hash: a linear one leaves few gap lengths).
    fn edited(at: usize) bool {
        var x: u64 = at *% 0x9e3779b97f4a7c15;
        x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
        x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
        return (x ^ (x >> 31)) % 1000 < 70;
    }

    /// The state the fake keeps for the tokens it has taken: a hash of them.
    fn mix(h: u64, id: u32) u64 {
        return (h ^ id) *% 0x100000001b3;
    }

    fn hashOf(ids: []const u32) u64 {
        var h: u64 = 0xcbf29ce484222325;
        for (ids) |id| h = mix(h, id);
        return h;
    }

    const Fake = struct {
        pub const Dev = struct {
            pub fn dynamicCaching(_: Dev) bool {
                return true;
            }
            pub fn buffer(_: Dev, _: usize) !@FieldType(model.Recurrent, "gdn") {
                return .{ .id = null };
            }
        };
        hp: struct {
            mtp: bool = true,
            pub fn gdnState(_: @This()) usize {
                return 0;
            }
            pub fn histBytes(_: @This()) usize {
                return 0;
            }
        } = .{},
        whole_head: bool = false,
        /// The states `copyState` took, in turn, and the forwards that were asked for their logits.
        copies: std.ArrayList(u64) = .empty,
        read_out: usize = 0,
        dev: Dev = .{},
        slots: usize = 4,
        ctx: usize = 1 << 20,
        copy_drafts: bool = true,
        policy: model.Policy = .fixed,
        draft_rows: usize = model.default_draft_rows,
        max_rows: usize = 0,
        chain: f32 = 0,
        least: f32 = 0,
        rows_adapt: model.RowsAdapt = .off,
        copy_max: usize = 0,
        copy_resume: u8 = 0,
        turn_ends: [2]u32 = @splat(std.math.maxInt(u32)),
        chunk_rows: usize = 1024,
        copy_rows: bool = false,
        copy_window: usize = copy_window,
        /// The rows every forward is set to (0: the policy's), and the passes of the head made.
        forced: usize = 0,
        passes: usize = 0,
        speculative: bool = true,
        draft_log: bool = false,
        gpa: std.mem.Allocator = std.heap.page_allocator,
        /// Row m of the last forward's logits: the token before and the token (`rows`), and the token's place.
        rows: [2 * model.max_wide][2]u32 = undefined,
        row_at: [2 * model.max_wide]usize = undefined,
        /// The target: `RH.target`'s, or the copy toy's (`copyTarget`).
        toy: enum { review, copy } = .review,
        /// `Model.wide`, and the wide forwards run and their rows.
        wide: usize = 0,
        wide_forwards: usize = 0,
        wide_rows: usize = 0,
        narrow_forwards: usize = 0,
        narrow_rows: usize = 0,
        /// The recurrent state, as the tokens it has taken (`hashOf`): in each slot, the one kept for a forward's
        /// `keep` row, and the one `saveWide` saved. A forward must start from the state of the tokens the slot holds.
        hashes: [model.slots]u64 = @splat(0),
        kept: ?u64 = null,
        saved: ?u64 = null,
        short: usize = 4,
        /// The head's candidates are the target's own logits before the penalties (`target` over no window).
        same_head: bool = false,
        /// The head's greedy draft is the target's greedy token, penalties and all (`draft`), and the run it is in.
        greedy_head: bool = false,
        run: [2 * model.max_wide]u32 = undefined,
        run_n: usize = 0,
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
        /// The slot's tokens, as the state they put the fake in: what a request starts from.
        pub fn begin(self: *Fake, slot: *Slot) void {
            self.hashes[0] = hashOf(slot.st.ids.items);
            slot.st.cur = 0;
            slot.wide_from = null;
            slot.chunked = false;
            slot.first_row = 0;
            self.row_at[0] = slot.st.ids.items.len - 1;
        }
        /// The row family: every row's logits, the state after row m in slot m.
        pub fn forward(self: *Fake, st: *model.State, ids: []const u32, keep: usize, logits: bool) !void {
            _ = keep;
            self.read_out += @intFromBool(logits);
            if (ids.len > self.slots) return error.TooManyRows;
            if (st.ids.items.len + ids.len > self.ctx) return error.ContextFull;
            if (self.hashes[st.cur] != hashOf(st.ids.items)) return error.StateNotTheTokens;
            var h = self.hashes[st.cur];
            for (ids, 0..) |id, m| {
                self.rows[m] = .{ if (m == 0) st.ids.items[st.ids.items.len - 1] else ids[m - 1], id };
                self.row_at[m] = st.ids.items.len + m;
                h = mix(h, id);
                self.hashes[m] = h;
            }
            try st.ids.appendSlice(self.gpa, ids);
            st.cur = @intCast(ids.len - 1);
            self.narrow_forwards += 1;
            self.narrow_rows += ids.len;
            now += 11.3 * row_ratio[ids.len - 1];
        }
        /// The chunk family's wide round: the last `out` rows' logits, the state after every row in slot 0 and the
        /// one after row `keep - 1` kept.
        pub fn forwardWide(self: *Fake, st: *model.State, ids: []const u32, keep: usize, out: usize) !void {
            if (ids.len <= model.max_rows or out == 0 or out > ids.len or out > self.wide or keep >= ids.len) return error.BadWide;
            if (st.ids.items.len + ids.len > self.ctx) return error.ContextFull;
            if (self.hashes[st.cur] != hashOf(st.ids.items)) return error.StateNotTheTokens;
            var h = self.hashes[st.cur];
            self.kept = null;
            const first = ids.len - out;
            for (ids, 0..) |id, m| {
                h = mix(h, id);
                if (keep != 0 and m + 1 == keep) self.kept = h;
                if (m < first) continue;
                self.rows[m - first] = .{ if (m == 0) st.ids.items[st.ids.items.len - 1] else ids[m - 1], id };
                self.row_at[m - first] = st.ids.items.len + m;
            }
            self.hashes[0] = h;
            try st.ids.appendSlice(self.gpa, ids);
            st.cur = 0;
            self.wide_forwards += 1;
            self.wide_rows += ids.len;
            now += wide_prior_ms + wide_row_ms * @as(f64, @floatFromInt(ids.len));
        }
        pub fn copyState(self: *Fake, _: model.Recurrent, st: *const model.State) !void {
            try self.copies.append(self.gpa, self.hashes[st.cur]);
        }
        pub fn copyRecurrent(_: *Fake, _: model.Recurrent, _: model.Recurrent) void {}
        pub fn saveWide(self: *Fake, to: *?model.Recurrent) !void {
            self.saved = self.kept orelse return error.NothingKept;
            to.* = .{ .gdn = undefined, .hist = undefined };
        }
        pub fn loadWide(self: *Fake, st: *model.State, from: model.Recurrent) void {
            _ = from;
            self.hashes[0] = self.saved.?;
            st.cur = 0;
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
            if (self.greedy_head) {
                // The target's own greedy token behind the slot's tokens and the run so far.
                if (ahead == 0) self.run_n = 0;
                self.run[self.run_n] = token;
                self.run_n += 1;
                var ctx: [last_n + 2 * model.max_wide]u32 = undefined;
                const held = st.ids.items[st.ids.items.len - @min(st.ids.items.len, last_n) ..];
                @memcpy(ctx[0..held.len], held);
                @memcpy(ctx[held.len..][0..self.run_n], self.run[0..self.run_n]);
                const all = ctx[0 .. held.len + self.run_n];
                return target(before, token, window(all))[0].id;
            }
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
        try std.testing.expectEqual(ids[ids.len - 1], fm.rows[slot.logitRow()][1]);
        try std.testing.expectEqual(ids[ids.len - 2], fm.rows[slot.logitRow()][0]);
        try std.testing.expectEqual(ids.len - 1, fm.row_at[slot.logitRow()]);
        const cands = switch (fm.toy) {
            .review => target(fm.rows[slot.logitRow()][0], fm.rows[slot.logitRow()][1], window(ids)),
            .copy => copyTarget(fm.rows[slot.logitRow()][1], ids.len),
        };
        // A new forward's drafts, and how long a repeat of the text each goes on with (`Sampler` holds some to less of
        // q by it): the text's own next tokens lengthen the run behind the token, any other draft ends it. A copy followed
        // past a change (PERMALLOY_COPY_RESUME) goes on where this search finds none.
        if (s.temperature == 0 and row == 0 and slot.drafted != 0 and fm.copy_resume == 0) {
            var next_ones: [model.max_wide - 1]u32 = undefined;
            const m = Slot.copied(ids[0 .. ids.len - 1], ids[ids.len - 1], &next_ones, fm.copy_window);
            var long = m.run;
            for (slot.drafts[0..slot.drafted], slot.repeats[0..slot.drafted], 0..) |d, got, i| {
                long = if (long != 0 and i < m.n and d == next_ones[i]) long + 1 else 0;
                try std.testing.expectEqual(long, got);
            }
        }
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

    const Config = struct { name: []const u8, temperature: f32, top_k: usize, top_p: f32, min_p: f32 = 0, slots: usize, copy: bool, spec: bool = true, policy: model.Policy = .fixed, draft_rows: usize = model.default_draft_rows, short: usize = 4, same_head: bool = false, forced: usize = 0, rows_adapt: model.RowsAdapt = .off, chain: f32 = 0, least: f32 = 0 };

    fn run(cfg: Config, trials: usize, seed: u64) !struct { chi: f64, crit: f64, df: usize, stood: usize, made: usize, runs: usize, deep: [model.slots]usize, verified: usize, accepted: usize } {
        var fm = Fake{ .slots = cfg.slots, .copy_drafts = cfg.copy, .speculative = cfg.spec, .policy = cfg.policy, .draft_rows = cfg.draft_rows, .short = cfg.short, .same_head = cfg.same_head, .forced = cfg.forced, .rows_adapt = cfg.rows_adapt, .chain = cfg.chain, .least = cfg.least };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = cfg.temperature, .top_k = cfg.top_k, .top_p = cfg.top_p, .min_p = cfg.min_p, .rng = .init(seed) };
        // With the head equal to the target, q takes the request's penalty as p does (api.Adjusting's over the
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
            fm.begin(&slot);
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
        .{ .name = "rows 5 chain and least T1.0 slots6 nocopy", .temperature = 1.0, .top_k = 0, .top_p = 1, .slots = 6, .copy = false, .forced = 5, .chain = 0.12, .least = 0.2 },
        .{ .name = "stepwise T0.9 top_p0.95 slots4 copy", .temperature = 0.9, .top_k = 0, .top_p = 0.95, .slots = 4, .copy = true, .policy = .stepwise },
        .{ .name = "stepwise T1.0 top_k4 slots6 nocopy", .temperature = 1.0, .top_k = 4, .top_p = 1, .slots = 6, .copy = false, .policy = .stepwise },
        // Set rows as the most a forward takes (PERMALLOY_ROWS_ADAPT).
        .{ .name = "rows 5 adapt T0.9 top_p0.95 slots6 copy", .temperature = 0.9, .top_k = 0, .top_p = 0.95, .slots = 6, .copy = true, .forced = 5, .rows_adapt = .always },
    };
    const trials = 400_000;
    var failed = false;
    for (configs, 0..) |cfg, i| {
        const r = try RH.run(cfg, trials, 1000 + i);
        std.debug.print("review harness [{s}]: chi {d:.1} df {d} crit(0.999) {d:.1}; drafts made {d} came {d}; tokens read at row 0..5: {any}\n", .{ cfg.name, r.chi, r.df, r.crit, r.made, r.stood, r.deep });
        if (r.chi > r.crit) failed = true;
        // The fixed policy runs exactly one draft a step (none with one row): a forward is always 2 rows here.
        if (cfg.policy == .fixed and cfg.forced == 0) try std.testing.expectEqual(if (cfg.draft_rows == 1) 0 else r.runs, r.made);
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
    for ([_]model.Policy{ .fixed, .stepwise }) |policy| for ([_]usize{ 4, 6 }) |slots| for ([_]bool{ false, true }) |copy| {
        var fm = RH.Fake{ .slots = slots, .copy_drafts = copy, .policy = policy };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(5) };
        slot.st.ids.clearRetainingCapacity();
        try slot.st.ids.appendSlice(fm.gpa, &RH.prompt);
        fm.rows[0] = .{ RH.prompt[RH.prompt.len - 2], RH.prompt[RH.prompt.len - 1] };
        fm.begin(&slot);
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
        // Most of this head's drafts are the target's tokens: either policy goes on making them.
        try std.testing.expect(slot.came > 150);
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
        fm.begin(&slot);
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

test "adapted rows give the same greedy tokens with fewer rows where the drafts do not come" {
    // The toy's head often misses (`RH.head`): set at 5 rows, most of a forward's rows are lost there.
    var rows: [2]usize = undefined;
    var forwards: [2]usize = undefined;
    var ms_a_token: [2]f64 = undefined;
    var tokens: [2][600]u32 = undefined;
    for ([_]bool{ false, true }, 0..) |adapt, k| {
        var fm = RH.Fake{ .slots = model.slots, .forced = 5, .rows_adapt = if (adapt) .always else .off, .copy_drafts = false };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(5) };
        try slot.st.ids.appendSlice(fm.gpa, &RH.prompt);
        fm.rows[0] = .{ RH.prompt[RH.prompt.len - 2], RH.prompt[RH.prompt.len - 1] };
        fm.begin(&slot);
        var last: ?u32 = null;
        const t0 = RH.Fake.now;
        for (&tokens[k]) |*t| {
            t.* = try RH.step(&slot, &fm, &s, last);
            last = t.*;
        }
        ms_a_token[k] = (RH.Fake.now - t0) / 600;
        forwards[k] = fm.narrow_forwards;
        rows[k] = slot.made + slot.runs;
        std.debug.print("rows 5, adapt {}: forwards {d}, rows {d}, drafts made {d} came {d}, {d:.2} fake ms a token\n", .{ adapt, fm.narrow_forwards, rows[k], slot.made, slot.came, ms_a_token[k] });
    }
    try std.testing.expectEqualSlices(u32, &tokens[0], &tokens[1]);
    // Fewer rows a forward, and less time a token by the fake's costs.
    try std.testing.expect(rows[1] * forwards[0] < rows[0] * forwards[1]);
    try std.testing.expect(ms_a_token[1] < ms_a_token[0]);
}

test "adapted rows take all set rows while the drafts come, and two or one while they do not" {
    // The plan the adapted rows take (`fastest` up to the set rows) by the forward times row_ratio gives on the
    // prior and a pass of the head at its prior share.
    var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
    slot.comes = @splat(0.98);
    try std.testing.expectEqual(@as(usize, 5), slot.fastest(&slot.comes, slot.draftMs(), 5).n);
    slot.comes = @splat(0.4);
    try std.testing.expect(slot.fastest(&slot.comes, slot.draftMs(), 5).n <= 2);
    slot.comes = @splat(0.05);
    try std.testing.expectEqual(@as(usize, 1), slot.fastest(&slot.comes, slot.draftMs(), 5).n);
}

test "greedy adapted rows leave drawn drafts as the set rows run them" {
    // PERMALLOY_ROWS_ADAPT=greedy at temperature 1: the same plan as without it, so the same tokens from the same draws.
    var tokens: [2][600]u32 = undefined;
    var forwards: [2]usize = undefined;
    for ([_]model.RowsAdapt{ .off, .greedy }, 0..) |mode, k| {
        var fm = RH.Fake{ .slots = model.slots, .forced = 5, .rows_adapt = mode, .chain = 0.65 };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = 1.0, .top_k = 0, .top_p = 1, .rng = .init(9) };
        try slot.st.ids.appendSlice(fm.gpa, &RH.prompt);
        fm.rows[0] = .{ RH.prompt[RH.prompt.len - 2], RH.prompt[RH.prompt.len - 1] };
        fm.begin(&slot);
        var last: ?u32 = null;
        for (&tokens[k]) |*t| {
            t.* = try RH.step(&slot, &fm, &s, last);
            last = t.*;
        }
        forwards[k] = fm.narrow_forwards;
    }
    try std.testing.expectEqualSlices(u32, &tokens[0], &tokens[1]);
    try std.testing.expectEqual(forwards[0], forwards[1]);
}

test "adapted rows keep the set rows where the text repeats" {
    // The copy toy with copy rows: on a stream that mostly repeats, the rows a forward takes stay as without adapting.
    // At temperature 0 adapting always; above it in the `greedy` mode, which leaves drawn drafts alone.
    for ([_]f32{ 0, 1.0 }, [_]model.RowsAdapt{ .always, .greedy }) |temperature, on| {
        var per_forward: [2]f64 = undefined;
        for ([_]model.RowsAdapt{ .off, on }, &per_forward) |mode, *rows| {
            var fm = RH.Fake{ .slots = model.slots, .toy = .copy, .copy_rows = true, .forced = 5, .rows_adapt = mode };
            var sl = WT.slot();
            var s = sample.Sampler{ .temperature = temperature, .top_k = 0, .top_p = 1, .rng = .init(11) };
            try WT.start(&sl, &fm);
            var last: ?u32 = null;
            for (0..600) |_| last = try RH.step(&sl, &fm, &s, last);
            rows.* = @as(f64, @floatFromInt(fm.narrow_rows)) / @as(f64, @floatFromInt(fm.narrow_forwards));
            std.debug.print("copy toy T{d:.1}, adapt {s}: forwards {d}, {d:.2} rows each\n", .{ temperature, @tagName(mode), fm.narrow_forwards, rows.* });
        }
        try std.testing.expect(per_forward[1] >= 0.9 * per_forward[0]);
    }
}

test "adapted rows climb back once the drafts come again" {
    // The head misses for a while (the toy's head), then gives the target's greedy tokens (`greedy_head`): the plan
    // must go back to the set rows.
    var fm = RH.Fake{ .slots = model.slots, .forced = 5, .rows_adapt = .always, .copy_drafts = false };
    var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
    var s = sample.Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(5) };
    try slot.st.ids.appendSlice(fm.gpa, &RH.prompt);
    fm.rows[0] = .{ RH.prompt[RH.prompt.len - 2], RH.prompt[RH.prompt.len - 1] };
    fm.begin(&slot);
    var last: ?u32 = null;
    for (0..600) |_| last = try RH.step(&slot, &fm, &s, last);
    const low = @as(f64, @floatFromInt(fm.narrow_rows)) / @as(f64, @floatFromInt(fm.narrow_forwards));
    fm.greedy_head = true;
    const rows0 = fm.narrow_rows;
    const forwards0 = fm.narrow_forwards;
    for (0..200) |_| last = try RH.step(&slot, &fm, &s, last);
    const high = @as(f64, @floatFromInt(fm.narrow_rows - rows0)) / @as(f64, @floatFromInt(fm.narrow_forwards - forwards0));
    std.debug.print("adapt: {d:.2} rows a forward while the head misses, {d:.2} over the first 200 tokens once its drafts come again\n", .{ low, high });
    try std.testing.expect(low < 3);
    try std.testing.expect(high > 3);
}

test "copied drafts past the draft rows give the same greedy tokens in fewer forwards" {
    var forwards: [2]usize = undefined;
    var most: [2]usize = undefined;
    var tokens: [2][600]u32 = undefined;
    for ([_]usize{ 0, model.slots }, 0..) |copy_max, k| {
        var fm = RH.Fake{ .slots = model.slots, .copy_max = copy_max };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(5) };
        try slot.st.ids.appendSlice(fm.gpa, &RH.prompt);
        fm.rows[0] = .{ RH.prompt[RH.prompt.len - 2], RH.prompt[RH.prompt.len - 1] };
        fm.begin(&slot);
        var last: ?u32 = null;
        most[k] = 0;
        for (&tokens[k]) |*t| {
            t.* = try RH.step(&slot, &fm, &s, last);
            most[k] = @max(most[k], slot.drafted);
            last = t.*;
        }
        forwards[k] = fm.narrow_forwards;
        std.debug.print("fixed, copy_max {d}: forwards {d}, most drafts a forward {d}, drafts made {d} came {d}\n", .{ copy_max, fm.narrow_forwards, most[k], slot.made, slot.came });
    }
    try std.testing.expectEqualSlices(u32, &tokens[0], &tokens[1]);
    // Off, a forward has one draft at most; on, the greedy text's repeat fills more rows and takes fewer forwards.
    try std.testing.expectEqual(@as(usize, 1), most[0]);
    try std.testing.expect(most[1] > 1);
    try std.testing.expect(forwards[1] < forwards[0]);
}

test "the product and the bench build decode the same tokens in the same forwards, under both profiles" {
    // Run in both builds (`./build.sh test` runs this file under each): the digests are constants, so a build whose
    // decode differs fails here. Greedy and drawn, the exact rule and a lenient one, copied drafts on.
    const before = .{ model.profile, model.accept };
    defer model.profile, model.accept = before;
    var digest = std.hash.Wyhash.init(0);
    for ([_]model.Profile{ .exact, .fast }) |p| for ([_]f32{ 0, 1 }) |temperature| {
        model.profile = p;
        model.accept = if (p == .fast) 0.5 else 1;
        var fm = RH.Fake{ .slots = model.slots, .copy_max = model.slots };
        var slot: Slot = .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        var s = sample.Sampler{ .temperature = temperature, .top_k = 0, .top_p = 1, .rng = .init(5) };
        try slot.st.ids.appendSlice(fm.gpa, &RH.prompt);
        fm.rows[0] = .{ RH.prompt[RH.prompt.len - 2], RH.prompt[RH.prompt.len - 1] };
        fm.begin(&slot);
        var last: ?u32 = null;
        var tokens: [400]u32 = undefined;
        for (&tokens) |*t| {
            t.* = try RH.step(&slot, &fm, &s, last);
            last = t.*;
        }
        const counts = [_]usize{ fm.narrow_forwards, slot.made, slot.came };
        std.debug.print("parity {s} T{d}: forwards {d}, drafts made {d} came {d}\n", .{ @tagName(p), temperature, counts[0], counts[1], counts[2] });
        digest.update(std.mem.sliceAsBytes(&tokens));
        digest.update(std.mem.sliceAsBytes(&counts));
    };
    try std.testing.expectEqual(@as(u64, 3443076790325981860), digest.final());
}

test "a token's place among the head's candidates" {
    var q = sample.Proposal{ .n = 3 };
    q.ids[0..3].* = .{ 7, 4, 9 };
    q.p[0..3].* = .{ 0.2, 0.5, 0.3 };
    try std.testing.expectEqual(@as(i32, 0), Slot.rankIn(&q, 4));
    try std.testing.expectEqual(@as(i32, 1), Slot.rankIn(&q, 9));
    try std.testing.expectEqual(@as(i32, 2), Slot.rankIn(&q, 7));
    try std.testing.expectEqual(@as(i32, -1), Slot.rankIn(&q, 5));
}

/// Wide copy rounds over the copy toy (`RH.copyTarget`): a prompt of the toy's cycle with two of its edits, then a
/// reply. `wide`: `Model.wide` (0: no wide rounds); `force`: `Slot.force_wide`.
const WT = struct {
    const prompt = blk: {
        var p: [40]u32 = undefined;
        var t: u32 = 0;
        for (&p, 0..) |*x, i| {
            x.* = t;
            t = if (i == 12 or i == 27) (t + 2) % RH.V else (t + 1) % RH.V;
        }
        break :blk p;
    };

    fn fake(wide: usize, slots: usize) RH.Fake {
        return .{ .slots = slots, .toy = .copy, .wide = wide, .copy_rows = true };
    }

    fn slot() Slot {
        return .{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
    }

    /// A request's start: the prompt run, its last row's logits the reply's first token's.
    fn start(sl: *Slot, fm: *RH.Fake) !void {
        sl.st.ids.clearRetainingCapacity();
        try sl.st.ids.appendSlice(fm.gpa, &prompt);
        sl.drafted = 0;
        sl.row = 0;
        fm.rows[0] = .{ prompt[prompt.len - 2], prompt[prompt.len - 1] };
        fm.begin(sl);
    }

    /// The greedy reply of the toy, `len` tokens behind the prompt.
    fn greedy(out: []u32) void {
        var cur = prompt[prompt.len - 1];
        for (out, 0..) |*t, i| {
            t.* = RH.copyTarget(cur, prompt.len + i)[0].id;
            cur = t.*;
        }
    }

    /// The chance of each sequence of `L` tokens behind the prompt under `s`, as `RH.expected`.
    const L = 5;
    const cells = RH.V * RH.V * RH.V * RH.V * RH.V;
    fn expected(s: *const sample.Sampler) [cells]f64 {
        var out: [cells]f64 = undefined;
        for (&out, 0..) |*e, idx| {
            var seq: [L]u32 = undefined;
            var x = idx;
            for (0..L) |i| {
                seq[L - 1 - i] = @intCast(x % RH.V);
                x /= RH.V;
            }
            var prob: f64 = 1;
            var cur = prompt[prompt.len - 1];
            for (seq, 0..) |t, i| {
                const c = RH.copyTarget(cur, prompt.len + i);
                var p: [sample.max_cands]f32 = undefined;
                const n = s.dist(&c, null, &p);
                const w = for (c[0..n], p[0..n]) |cc, pp| {
                    if (cc.id == t) break pp;
                } else 0;
                prob *= w;
                cur = t;
            }
            e.* = prob;
        }
        return out;
    }
};

test "wide copy rounds keep the sequences' distribution: breaks, the drafts that came run again, replies that end inside a round" {
    const saved_clock = model.clock;
    defer model.clock = saved_clock;
    const Case = struct { name: []const u8, wide: usize, force: usize, slots: usize, temperature: f32, top_k: usize, top_p: f32, follow: u8 = 0 };
    const cases = [_]Case{
        .{ .name = "wide 16 slots 4 T1.0", .wide = 16, .force = 16, .slots = 4, .temperature = 1.0, .top_k = 0, .top_p = 1 },
        .{ .name = "wide 12 slots 6 T0.8 top_p0.9", .wide = 12, .force = 12, .slots = 6, .temperature = 0.8, .top_k = 0, .top_p = 0.9 },
        .{ .name = "wide 24 by the slot's own weighing, slots 6 T1.0 top_k3", .wide = 24, .force = 0, .slots = 6, .temperature = 1.0, .top_k = 3, .top_p = 1 },
        .{ .name = "wide 16 slots 4 T1.0, the copy followed through its changes", .wide = 16, .force = 16, .slots = 4, .temperature = 1.0, .top_k = 0, .top_p = 1, .follow = 1 },
        .{ .name = "wide 24 by the slot's own weighing, slots 6 T1.0, the changes made drafted", .wide = 24, .force = 0, .slots = 6, .temperature = 1.0, .top_k = 0, .top_p = 1, .follow = 2 },
    };
    const trials = 300_000;
    for (cases, 0..) |c, ci| {
        model.clock = .{ .on = true };
        var fm = WT.fake(c.wide, c.slots);
        fm.copy_resume = c.follow;
        var sl = WT.slot();
        sl.force_wide = c.force;
        var s = sample.Sampler{ .temperature = c.temperature, .top_k = c.top_k, .top_p = c.top_p, .rng = .init(500 + ci) };
        const want = WT.expected(&s);
        var got: [WT.cells]f64 = @splat(0);
        var ended_inside: usize = 0;
        for (0..trials) |_| {
            // The slot's own weighing: every reply starts with a copy that comes as often as a long quote's, so that it
            // goes wide. The toy's breaks soon turn that off.
            if (c.force == 0) sl.wide_comes = @splat(0.995);
            try WT.start(&sl, &fm);
            var last: ?u32 = null;
            var idx: usize = 0;
            sl.track = .{};
            for (0..WT.L) |_| {
                const t = try RH.step(&sl, &fm, &s, last);
                idx = idx * RH.V + t;
                last = t;
            }
            // The reply ends here, inside a round or not: the slot must stand on the state of what it holds once a
            // request picks it up again (`rewind`).
            if (sl.wide_from != null) ended_inside += 1;
            sl.dropPending(&fm);
            if (fm.hashes[sl.st.cur] != RH.hashOf(sl.st.ids.items)) return error.StateNotTheTokens;
            got[idx] += 1;
        }
        var chi: f64 = 0;
        var df: usize = 0;
        var pool_e: f64 = 0;
        var pool_g: f64 = 0;
        for (want, got) |w, g| {
            const e = w * @as(f64, @floatFromInt(trials));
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
        const a = 2.0 / (9.0 * d);
        const crit = d * std.math.pow(f64, 1 - a + 3.09 * @sqrt(a), 3);
        var w: model.WideStats = .{};
        for (model.clock.wide) |b| {
            w.stood += b.stood;
            w.breaks += b.breaks;
            w.again += b.again;
        }
        std.debug.print("wide [{s}]: chi {d:.1} df {d} crit(0.999) {d:.1}; wide forwards {d} ({d:.1} rows each), narrow {d}; drafts stood {d}, breaks {d} ({d} drafts run again), row-family forwards that ran them {d}; replies ended inside a round {d}\n", .{
            c.name, chi, df, crit, fm.wide_forwards, @as(f64, @floatFromInt(fm.wide_rows)) / @as(f64, @floatFromInt(@max(fm.wide_forwards, 1))), fm.narrow_forwards, w.stood, w.breaks, w.again, model.clock.wide_settles, ended_inside,
        });
        try std.testing.expect(chi <= crit);
        try std.testing.expect(fm.wide_forwards > trials / 2 and fm.wide_rows > fm.wide_forwards * (model.max_rows + 1));
        // The forced cases run every path: wide rounds from the slot's own state and behind drafts that came, breaks,
        // replies ended inside a round, and the row family running the drafts that came.
        if (c.force == 0) continue;
        try std.testing.expect(fm.wide_forwards > trials / 2 and w.breaks > trials / 10 and w.again > trials / 10 and ended_inside > trials / 10);
        // A copy that goes on through its changes seldom leaves them to the row family.
        if (c.follow == 0) try std.testing.expect(model.clock.wide_settles > trials / 50);
    }
}

test "copied drafts past the draft rows keep the sequences' distribution" {
    // The copy toy under the fixed policy (no set rows, no wide rounds) with PERMALLOY_COPY_MAX: the copy's rates start
    // high every reply, so forwards of 3 and more rows run and their later drafts are verified.
    const Case = struct { name: []const u8, temperature: f32, top_k: usize, top_p: f32 };
    const cases = [_]Case{
        .{ .name = "copy_max 6 T1.0", .temperature = 1.0, .top_k = 0, .top_p = 1 },
        .{ .name = "copy_max 6 T0.8 top_p0.9", .temperature = 0.8, .top_k = 0, .top_p = 0.9 },
    };
    const trials = 200_000;
    for (cases, 0..) |c, ci| {
        var fm = RH.Fake{ .slots = model.slots, .toy = .copy, .copy_max = model.slots };
        var sl = WT.slot();
        var s = sample.Sampler{ .temperature = c.temperature, .top_k = c.top_k, .top_p = c.top_p, .rng = .init(700 + ci) };
        const want = WT.expected(&s);
        var got: [WT.cells]f64 = @splat(0);
        var deep: [model.slots]usize = @splat(0);
        for (0..trials) |_| {
            sl.copy_comes = @splat(@splat(0.95));
            try WT.start(&sl, &fm);
            var last: ?u32 = null;
            var idx: usize = 0;
            for (0..WT.L) |_| {
                const t = try RH.step(&sl, &fm, &s, last);
                deep[sl.row] += 1;
                idx = idx * RH.V + t;
                last = t;
            }
            got[idx] += 1;
        }
        var chi: f64 = 0;
        var df: usize = 0;
        var pool_e: f64 = 0;
        var pool_g: f64 = 0;
        for (want, got) |w, g| {
            const e = w * @as(f64, @floatFromInt(trials));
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
        const a = 2.0 / (9.0 * d);
        const crit = d * std.math.pow(f64, 1 - a + 3.09 * @sqrt(a), 3);
        std.debug.print("copy rows [{s}]: chi {d:.1} df {d} crit(0.999) {d:.1}; tokens read at row 0..5: {any}; forwards {d}\n", .{ c.name, chi, df, crit, deep, fm.narrow_forwards });
        try std.testing.expect(chi <= crit);
        // Tokens read at rows 2 and 3, behind 2 and 3 drafts that stood: forwards of 3 and 4 rows ran.
        try std.testing.expect(deep[2] > trials / 50 and deep[3] > trials / 100);
    }
}

/// Greedy decoding of the copy toy over `len` tokens, checked token by token against `WT.greedy`. `breaks[r]`: a wide
/// round's draft at row r did not come. `flip` (0: none): every `flip` tokens wide rounds are forced, or left to the
/// slot's weighing, in turn.
fn wideGreedy(fm: *RH.Fake, sl: *Slot, want: []const u32, breaks: []bool, flip: usize) !void {
    var s = sample.Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(5) };
    try WT.start(sl, fm);
    const force = sl.force_wide;
    var last: ?u32 = null;
    for (want, 0..) |w, i| {
        if (flip != 0) sl.force_wide = if (i / flip % 2 == 0) force else 0;
        const t = try RH.step(sl, fm, &s, last);
        try std.testing.expectEqual(w, t);
        if (sl.chunked and sl.row < sl.drafted and t != sl.drafts[sl.row]) breaks[sl.row] = true;
        last = t;
    }
}

test "wide copy rounds at temperature 0 give the greedy tokens, with a break at every row, each forward on its tokens' own state" {
    const saved_clock = model.clock;
    defer model.clock = saved_clock;
    model.clock = .{ .on = true };
    var want: [8000]u32 = undefined;
    WT.greedy(&want);
    var forwards: [5]usize = undefined;
    for ([_]usize{ 0, 16, 16, 16, 16 }, [_]usize{ 0, 0, 7, 7, 7 }, [_]u8{ 0, 0, 0, 1, 2 }, &forwards) |wide, flip, follow, *count| {
        model.clock = .{ .on = true };
        var fm = WT.fake(wide, 6);
        fm.copy_resume = follow;
        var sl = WT.slot();
        sl.force_wide = wide;
        var breaks: [model.max_wide]bool = @splat(false);
        try wideGreedy(&fm, &sl, &want, &breaks, flip);
        count.* = fm.wide_forwards + fm.narrow_forwards;
        std.debug.print("wide greedy, wide {d} flip {d}: forwards {d} (wide {d}, {d} rows each), drafts made {d} came {d}; chunk forwards that ended a stretch {d}, row-family forwards that ran drafts again {d}\n", .{
            wide, flip, count.*, fm.wide_forwards, fm.wide_rows / @max(fm.wide_forwards, 1), sl.made, sl.came, model.clock.wide_exits, model.clock.wide_settles,
        });
        if (wide == 0) continue;
        // Turned off behind drafts that came: a chunk forward of them and the token alone, or the row family's.
        // (Not alone where the copy is followed through its changes: its drafts ride along.)
        if (flip != 0) {
            try std.testing.expect(model.clock.wide_settles > 0 and (follow != 0 or model.clock.wide_exits > 0));
            continue;
        }
        // A break at every draft row of a 24-row round.
        for (breaks[0 .. wide - 1], 0..) |b, r| if (!b) {
            std.debug.print("no break at row {d}\n", .{r});
            return error.TestUnexpectedResult;
        };
        try std.testing.expect(model.clock.wide_settles > 0);
    }
    try std.testing.expect(forwards[1] * 2 < forwards[0]);
}

test "a reply that ends inside a wide round leaves the slot on the state of what it holds; a full context ends a round as it ends a narrow one" {
    var want: [400]u32 = undefined;
    WT.greedy(&want);
    var inside: usize = 0;
    var settled: usize = 0;
    // Replies of every length up to 120 tokens: each ends inside a round, or where every draft of the last one came.
    for (1..120) |len| {
        var fm = WT.fake(16, 6);
        var sl = WT.slot();
        sl.force_wide = 16;
        var breaks: [model.max_wide]bool = @splat(false);
        try wideGreedy(&fm, &sl, want[0..len], &breaks, 0);
        // `api.Run.next` has taken the last token: the slot has run what came before it.
        if (sl.wide_from != null) inside += 1 else settled += 1;
        if (sl.wide_from == null and !sl.chunked and fm.hashes[sl.st.cur] != RH.hashOf(sl.st.ids.items)) return error.StateNotTheTokens;
        sl.dropPending(&fm);
        if (fm.hashes[sl.st.cur] != RH.hashOf(sl.st.ids.items)) return error.StateNotTheTokens;
        try std.testing.expectEqualSlices(u32, &WT.prompt, sl.st.ids.items[0..WT.prompt.len]);
        try std.testing.expectEqualSlices(u32, want[0 .. sl.st.ids.items.len - WT.prompt.len], sl.st.ids.items[WT.prompt.len..]);
    }
    try std.testing.expect(inside > 20 and settled > 20);

    // The context ends inside the rounds: the tokens up to it are the greedy ones, no forward runs past it.
    for ([_]usize{ 0, 16 }) |wide| for (0..40) |extra| {
        var fm = WT.fake(wide, 6);
        fm.ctx = WT.prompt.len + 30 + extra;
        var sl = WT.slot();
        sl.force_wide = wide;
        var s = sample.Sampler{ .temperature = 0, .top_k = 0, .top_p = 1, .rng = .init(5) };
        try WT.start(&sl, &fm);
        var last: ?u32 = null;
        var made: usize = 0;
        while (true) {
            // `api.Run.next`: the last token to the slot, then none once the context is full.
            sl.sampler = &s;
            if (last) |t| try sl.next(&fm, t);
            if (sl.st.ids.items.len >= fm.ctx) break;
            const t = try RH.step(&sl, &fm, &s, null);
            try std.testing.expectEqual(want[made], t);
            made += 1;
            last = t;
        }
        try std.testing.expectEqual(fm.ctx - WT.prompt.len, made);
    };
}

test "a wide round is weighed by the copy's chance and the forwards' times" {
    var sl = WT.slot();
    var fm = WT.fake(128, 6);
    sl.forward_ms = .{ 11.3, 15.4, 19.3, 23.8, 24.5, 0, 0, 0 };
    sl.bucket = 3;
    // A long quote's copy, nearly every draft coming: wide, and wider than a chunk forward's least.
    sl.wide_comes[3] = 0.995;
    const out = sl.wideOut(&fm, 127, 0) orelse return error.TestUnexpectedResult;
    try std.testing.expect(out >= 64);
    // Few drafts to copy: no round of more rows than a narrow one takes.
    try std.testing.expectEqual(@as(?usize, null), sl.wideOut(&fm, 6, 0));
    // A copy that breaks often: the narrow rounds make more tokens a millisecond.
    sl.wide_comes[3] = 0.8;
    try std.testing.expectEqual(@as(?usize, null), sl.wideOut(&fm, 127, 0));
    // Breaks far apart are remembered past the next one; close ones keep the round short.
    for (0..2) |_| {
        for (0..400) |_| sl.copyCame(true);
        sl.copyCame(false);
    }
    try std.testing.expect(sl.wide_comes[3] > 0.99);
    for (0..40) |_| {
        for (0..9) |_| sl.copyCame(true);
        sl.copyCame(false);
    }
    try std.testing.expect(sl.wide_comes[3] < 0.96);
    // Timed: through the two kinds, from the one timed, else the prior.
    try std.testing.expectApproxEqAbs(@as(f32, wide_prior_ms + wide_row_ms * 40 + wide_out_ms * 30), sl.wideMs(40, 30), 1e-3);
    sl.wide_ms = .{ 30, 0 };
    sl.wide_rows = .{ 20, 0 };
    try std.testing.expectApproxEqAbs(@as(f32, 30 + (wide_row_ms + wide_out_ms) * 10), sl.wideMs(30, 20), 1e-3);
    sl.wide_ms = .{ 30, 50 };
    sl.wide_rows = .{ 20, 100 };
    try std.testing.expectApproxEqAbs(@as(f32, 40), sl.wideMs(60, 50), 1e-3);
}

test "one stalled forward does not end the wide rounds, and slow times are not kept for good" {
    var sl = WT.slot();
    var fm = WT.fake(128, 6);
    sl.forward_ms = .{ 11.3, 15.4, 19.3, 23.8, 24.5, 0, 0, 0 };
    sl.bucket = 3;
    sl.wide_comes[3] = 0.995;
    for (0..8) |_| {
        sl.wideTimed(40, 40, 80);
        sl.wideTimed(128, 128, 120);
    }
    // Four seconds for one round, as seen when the system had let go of the weights' memory.
    sl.wideTimed(128, 128, 4000);
    try std.testing.expect(sl.wideOut(&fm, 127, 0) != null);
    // The same for the first round of a slot.
    var fresh = WT.slot();
    fresh.forward_ms = sl.forward_ms;
    fresh.bucket = 3;
    fresh.wide_comes[3] = 0.995;
    fresh.wideTimed(128, 128, 4000);
    for (0..200) |_| _ = fresh.wideOut(&fm, 127, 0);
    try std.testing.expect(fresh.wideOut(&fm, 127, 0) != null);
    // Every round slow for a while: none is worth it then, and one is tried again later.
    for (0..40) |_| {
        sl.wideTimed(40, 40, 4000);
        sl.wideTimed(128, 128, 4000);
    }
    try std.testing.expectEqual(@as(?usize, null), sl.wideOut(&fm, 127, 0));
    var waited: usize = 0;
    while (sl.wideOut(&fm, 127, 0) == null) waited += 1;
    std.debug.print("wide rounds: tried again after {d} narrow ones\n", .{waited});
    try std.testing.expect(waited < 400);
    // On a slower Mac whose wide rounds are as slow as its narrow ones, the times stay as measured.
    sl.forward_ms = .{ 45, 61, 77, 95, 98, 0, 0, 0 };
    sl.wide_ms = .{ 300, 450 };
    sl.wide_rows = .{ 40, 100 };
    sl.wide_comes[3] = 0.5;
    try std.testing.expectEqual(@as(?usize, null), sl.wideOut(&fm, 127, 0));
    try std.testing.expectEqual([2]f32{ 300, 450 }, sl.wide_ms);
}

test "a copy followed through its changes: drafts ride on a forward that must run, and a doubtful copy is tried narrow first" {
    var fm = WT.fake(128, 8);
    var sl = WT.slot();
    sl.staged = true;
    sl.forward_ms = .{ 11.4, 12.9, 14.2, 15.7, 16.5, 17.9, 19.2, 19.9 };
    sl.wide_comes = @splat(0.999);
    // Drafts of a wide round to run again, 40 of them: the forward is a chunk's whatever is drafted behind them.
    sl.bucket = 8;
    sl.wide_comes[8] = 0.3;
    try std.testing.expect(sl.wideOut(&fm, 127, 40).? > 8);
    // Drafts that hardly ever come take no row there.
    sl.wide_comes[8] = 0.001;
    try std.testing.expectEqual(@as(?usize, 1), sl.wideOut(&fm, 127, 40));
    // From the slot's own state: a copy that has gone on for long goes wide, one just as likely to end at once does not.
    sl.bucket = 7;
    sl.copy_since = 400;
    try std.testing.expect(sl.wideOut(&fm, 127, 0).? > 64);
    sl.bucket = 8;
    sl.copy_since = 0;
    sl.wide_comes[8] = 0.5;
    try std.testing.expectEqual(@as(?usize, null), sl.wideOut(&fm, 127, 0));
}

/// A model with only what `Cache.forget` reaches: buffers and a tiny recurrent state (40 bytes of GDN state,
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

test "a mark whose state cannot be copied leaves nothing behind: its memory is let go and the slot has no such mark" {
    const Failing = struct {
        dev: @import("gpu.zig").Device,
        hp: struct {
            pub fn gdnState(_: @This()) usize {
                return 32 << 20;
            }
            pub fn histBytes(_: @This()) usize {
                return 32 << 20;
            }
        } = .{},
        pub fn copyState(_: *@This(), _: model.Recurrent, _: *const model.State) !void {
            return error.GpuCommandFailed;
        }
        pub fn copyRecurrent(_: *@This(), _: model.Recurrent, _: model.Recurrent) void {}
    };
    var md = Failing{ .dev = try @import("gpu.zig").Device.init() };
    var slot = Slot{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
    defer slot.marks.deinit(gpa);
    const before = md.dev.currentAllocatedSize();
    for (0..8) |i| {
        try std.testing.expectError(error.GpuCommandFailed, slot.mark(&md, true, 100 + i, null));
        try std.testing.expectError(error.GpuCommandFailed, slot.markReply(&md));
    }
    try std.testing.expectEqual(@as(usize, 0), slot.marks.items.len);
    // One pair of buffers may still be on its way out, not sixteen.
    try std.testing.expect(md.dev.currentAllocatedSize() < before + (128 << 20));
}

test "without memory for one more mark a conversation goes on without it" {
    const Full = struct {
        dev: @import("gpu.zig").Device,
        hp: struct {
            pub fn gdnState(_: @This()) usize {
                return 1 << 60;
            }
            pub fn histBytes(_: @This()) usize {
                return 16;
            }
        } = .{},
        pub fn copyState(_: *@This(), _: model.Recurrent, _: *const model.State) !void {}
        pub fn copyRecurrent(_: *@This(), _: model.Recurrent, _: model.Recurrent) void {}
    };
    var md = Full{ .dev = try @import("gpu.zig").Device.init() };
    var slot = Slot{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
    defer slot.marks.deinit(gpa);
    defer slot.st.ids.deinit(gpa);
    try slot.st.ids.appendSlice(gpa, &.{ 1, 2, 3 });
    try slot.mark(&md, false, 2, null);
    try slot.mark(&md, true, 3, null);
    try slot.markReply(&md);
    try std.testing.expectEqual(@as(usize, 0), slot.marks.items.len);
    // Not tried again at every token.
    try std.testing.expectEqual(@as(usize, 3), slot.reply_mark);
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
            m.state.deinit();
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

test "a slot grows and shrinks with its conversation and keeps its bytes, also when it cannot grow" {
    var md = try forgetModel();
    md.hp.mtp = false;
    md.hp.kv = 1;
    md.hp.hd = 2;
    md.hp.idx_dim = 2;
    md.hp.compress = 4;
    md.room_step = 16;
    md.room_slack = 32;
    var st: model.State = .{ .gdn = undefined, .hist = undefined, .far = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .room = 16 };
    // 4 bytes a token, or a block of 4, each byte its token's or block's place.
    inline for (.{ &st.kv_k, &st.kv_v, &st.idx_k, &st.idx_b }, .{ 16, 16, 16, 4 }) |b, n| {
        b.* = try md.dev.buffer(n * 4);
        for (b.bytes(), 0..) |*x, i| x.* = @intCast(i / 4);
    }
    defer {
        inline for (.{ st.kv_k, st.kv_v, st.idx_k, st.idx_b }) |b| b.deinit();
        st.ids.deinit(gpa);
    }
    for (0..10) |i| try st.ids.append(gpa, @intCast(i));
    const holds = struct {
        fn check(x: *const model.State, room: usize) !void {
            try std.testing.expectEqual(@as(?usize, room), x.room);
            inline for (.{ x.kv_k, x.kv_v, x.idx_k, x.idx_b }, .{ 10, 10, 10, 2 }) |b, n| {
                for (b.bytes()[0 .. n * 4], 0..) |got, i| try std.testing.expectEqual(@as(u8, @intCast(i / 4)), got);
            }
        }
    }.check;
    try st.setRoom(&md, 16);
    try holds(&st, 16);
    // Whole steps, and at most the context (64).
    try st.setRoom(&md, 17);
    try holds(&st, 32);
    try st.setRoom(&md, std.math.maxInt(usize));
    try holds(&st, 64);
    try std.testing.expectEqual(@as(usize, 64 * 4), st.kv_k.bytes().len);
    // Less room is kept until it is worth giving back, and never less than what the slot holds.
    try st.setRoom(&md, 40);
    try holds(&st, 64);
    try st.setRoom(&md, 0);
    try holds(&st, 16);
    try std.testing.expectEqual(@as(usize, 16 * 4), st.kv_k.bytes().len);
    try std.testing.expectEqual(@as(usize, 4 * 4), st.idx_b.bytes().len);
    // A size no device gives: the state stays as it was, and can grow later.
    md.ctx = 1 << 50;
    try std.testing.expectError(error.OutOfMemory, st.setRoom(&md, 1 << 49));
    try holds(&st, 16);
    try st.setRoom(&md, 33);
    try holds(&st, 48);
    // An empty slot (`Cache.erase`) keeps one step.
    st.ids.clearRetainingCapacity();
    try st.setRoom(&md, 0);
    try std.testing.expectEqual(@as(?usize, 16), st.room);
    try std.testing.expectEqual(@as(usize, 16 * 4), st.kv_k.bytes().len);
}

test "PERMALLOY_MARK_INTERVAL sets the tokens between periodic marks, 512 at least; unset, 0 or unreadable keeps the default" {
    const c = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    defer _ = c.unsetenv("PERMALLOY_MARK_INTERVAL");
    _ = c.unsetenv("PERMALLOY_MARK_INTERVAL");
    try std.testing.expectEqual(@as(usize, 8192), Cache.markInterval(32768));
    try std.testing.expectEqual(@as(usize, 8192), Cache.markInterval(131072));
    try std.testing.expectEqual(@as(usize, 16384), Cache.markInterval(262144));
    _ = c.setenv("PERMALLOY_MARK_INTERVAL", "2048", 1);
    if (!model.bench) {
        // The product build does not read the variable.
        try std.testing.expectEqual(@as(usize, 8192), Cache.markInterval(131072));
        return;
    }
    try std.testing.expectEqual(@as(usize, 2048), Cache.markInterval(131072));
    _ = c.setenv("PERMALLOY_MARK_INTERVAL", "100", 1);
    try std.testing.expectEqual(@as(usize, 512), Cache.markInterval(131072));
    _ = c.setenv("PERMALLOY_MARK_INTERVAL", "0", 1);
    try std.testing.expectEqual(@as(usize, 8192), Cache.markInterval(131072));
    _ = c.setenv("PERMALLOY_MARK_INTERVAL", "x", 1);
    try std.testing.expectEqual(@as(usize, 8192), Cache.markInterval(131072));
}

/// Two slots, the first holding `talk` with marks at `marks`, the second other tokens. Their per-token histories (4
/// bytes a token or block) hold each token's or block's place in the first, 0xee in the second.
fn twoSlots(md: *model.Model, talk: []const u32, marks: []const usize) !Cache {
    md.hp.mtp = false;
    md.hp.kv = 1;
    md.hp.hd = 2;
    md.hp.idx_dim = 2;
    md.hp.compress = 4;
    var cache: Cache = .{ .md = md, .interval = 8192, .count = 2 };
    cache.slots[0] = try forgetSlot(md, talk, marks);
    cache.slots[1] = try forgetSlot(md, &.{ 90, 91, 92 }, &.{});
    for (&cache.slots, 0..) |*s, k| if (s.*) |*slot| {
        slot.st.kv_k = try md.dev.buffer(md.ctx * 4);
        slot.st.kv_v = try md.dev.buffer(md.ctx * 4);
        slot.st.idx_k = try md.dev.buffer(md.ctx * 4);
        slot.st.idx_b = try md.dev.buffer(md.ctx / md.hp.compress * 4);
        inline for (.{ slot.st.kv_k, slot.st.kv_v, slot.st.idx_k, slot.st.idx_b }) |b| {
            for (b.bytes(), 0..) |*x, i| x.* = if (k == 0) @intCast(i / 4) else 0xee;
        }
    };
    return cache;
}

fn freeSlots(cache: *Cache) void {
    for (&cache.slots) |*s| if (s.*) |*slot| {
        for (slot.marks.items) |m| m.state.deinit();
        slot.marks.deinit(gpa);
        slot.st.ids.deinit(gpa);
        slot.st.where.deinit(gpa);
        inline for (.{ slot.st.gdn, slot.st.hist, slot.st.kv_k, slot.st.kv_v, slot.st.idx_k, slot.st.idx_b }) |b| b.deinit();
    };
}

/// Slot 1 holds the first slot's 8 first tokens, copied: its marks at 4 and 8, the state at 8, their histories.
fn expectCopied(slot: *const Slot, md: *const model.Model, talk: []const u32) !void {
    try std.testing.expectEqualSlices(u32, talk[0..8], slot.st.ids.items);
    try expectMarks(slot, &.{ 4, 8 });
    try expectRecurrent(&slot.st, md, 8, 8);
    // Two whole blocks of 4 tokens' pooled keys.
    inline for (.{ slot.st.kv_k, slot.st.kv_v, slot.st.idx_k, slot.st.idx_b }, .{ 8, 8, 8, 2 }) |b, n| {
        for (b.bytes()[0 .. n * 4], 0..) |x, i| try std.testing.expectEqual(@as(u8, @intCast(i / 4)), x);
    }
}

test "a request that names its slot runs there, with what another slot holds of its prompt copied" {
    var md = try forgetModel();
    const talk = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    var cache = try twoSlots(&md, &talk, &.{ 4, 8, 16 });
    defer freeSlots(&cache);
    const s = &cache.slots;
    // A review of the conversation: its first 12 tokens, then 4 of the review's own.
    const side = talk[0..12].* ++ [_]u32{ 30, 31, 32, 33 };
    try std.testing.expectEqual(&s[1].?, try cache.acquire(&side, 1, 0));
    try expectCopied(&s[1].?, &md, &talk);
    // The conversation keeps its tokens, its marks and its state.
    try std.testing.expectEqualSlices(u32, &talk, s[0].?.st.ids.items);
    try expectMarks(&s[0].?, &.{ 4, 8, 16 });
    try expectRecurrent(&s[0].?.st, &md, 0xff, 0xff);
    // Its next step, there again: from what the slot holds itself.
    @memset(s[1].?.st.gdn.bytes(), 0x77);
    try std.testing.expectEqual(&s[1].?, try cache.acquire(&side, 1, 0));
    try std.testing.expectEqualSlices(u32, talk[0..8], s[1].?.st.ids.items);
    for (s[1].?.st.gdn.bytes()[0..md.hp.gdnState()]) |x| try std.testing.expectEqual(@as(u8, 0x77), x);
}

test "without memory for another slot's start the request ends as one without room, and that slot stays whole" {
    var md = try forgetModel();
    const talk = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var cache = try twoSlots(&md, &talk, &.{ 4, 8 });
    defer freeSlots(&cache);
    const s = &cache.slots;
    s[1].?.st.ids.clearRetainingCapacity();
    // A recurrent state of a size no device gives.
    const nv = md.hp.nv;
    md.hp.nv = 1 << 50;
    try std.testing.expectError(error.NoRoomInMemory, cache.acquire(&talk, 1, 0));
    md.hp.nv = nv;
    try std.testing.expect(s[1].?.spoiled and !s[0].?.spoiled);
    try std.testing.expectEqualSlices(u32, &talk, s[0].?.st.ids.items);
    try expectMarks(&s[0].?, &.{ 4, 8 });
    // The next request clears the slot, and copies there where there is memory again.
    try cache.mend();
    try std.testing.expectEqual(&s[1].?, try cache.acquire(&talk, 1, 0));
    try expectCopied(&s[1].?, &md, &talk);
}

test "a side request under a conversation's opening runs in another slot with that opening copied, and the conversation stays whole" {
    var md = try forgetModel();
    var talk: [40]u32 = undefined;
    for (&talk, 0..) |*t, i| t.* = @intCast(1 + i);
    var cache = try twoSlots(&md, &talk, &.{ 4, 8, 16, 32 });
    defer freeSlots(&cache);
    const s = &cache.slots;
    // A subagent under the conversation's system prompt: its first 12 tokens, then 4 of its own. Cutting the
    // conversation there would lose 28 of its 40 tokens. A slot there is none of is as none named.
    const side = talk[0..12].* ++ [_]u32{ 70, 71, 72, 73 };
    try std.testing.expectEqual(&s[1].?, try cache.acquire(&side, 2, 0));
    try std.testing.expectEqualSlices(u32, &talk, s[0].?.st.ids.items);
    try expectMarks(&s[0].?, &.{ 4, 8, 16, 32 });
    try expectRecurrent(&s[0].?.st, &md, 0xff, 0xff);
    try expectCopied(&s[1].?, &md, &talk);

    // The conversation's next turn resumes from all it held, however much it adds.
    const next = talk ++ @as([50]u32, @splat(41));
    try std.testing.expectEqual(&s[0].?, try cache.acquire(&next, null, 0));
    try std.testing.expectEqualSlices(u32, &talk, s[0].?.st.ids.items);
    try expectMarks(&s[0].?, &.{ 4, 8, 16, 32 });

    // A request that cuts away less than half of a slot still resumes there (a retry, an edited last turn).
    const retry = talk[0..30].* ++ [_]u32{ 80, 81 };
    try std.testing.expectEqual(&s[0].?, try cache.acquire(&retry, null, 0));
    try std.testing.expectEqualSlices(u32, talk[0..16], s[0].?.st.ids.items);
}

test "where a prompt goes: the slot that saves the most reading, else the one that costs the least to lose, with the longest start copied" {
    const O = Cache.Offer;
    const expect = struct {
        fn expect(at: usize, from: ?usize, offers: []const O, want: ?usize, clock: u64) !void {
            try std.testing.expectEqual(Cache.Place{ .at = at, .from = from }, Cache.place(offers, want, clock));
        }
    }.expect;
    const chat = O{ .held = 100_000, .shared = 9000, .here = 8800, .copied = 8800, .used = 9 };
    // Nothing held: the first slot.
    try expect(0, null, &.{ .{}, .{} }, null, 0);
    // A tool's long result behind a short conversation: all of what is held serves, though it is under half the prompt.
    try expect(1, null, &.{ .{ .held = 20_000, .used = 8 }, .{ .held = 10_000, .shared = 10_000, .here = 10_000, .copied = 9999, .used = 9 } }, null, 9);
    // A new chat under the system prompt of two: the one left 40 requests ago goes, whichever slot it is in.
    const left = O{ .held = 60_000, .shared = 9000, .here = 8800, .copied = 8800, .used = 1 };
    const busy = O{ .held = 40_000, .shared = 9000, .here = 8800, .copied = 8800, .used = 41 };
    try expect(0, null, &.{ left, busy }, null, 41);
    try expect(1, null, &.{ busy, left }, null, 41);
    // A second side request takes the first one's place, not the long conversation's, though that is unused longer.
    const title = O{ .held = 1200, .used = 10 };
    try expect(1, 0, &.{ chat, title }, null, 10);
    try expect(0, 1, &.{ title, chat }, null, 10);
    // Nothing shared: the same.
    try expect(0, null, &.{ title, .{ .held = 100_000, .used = 9 } }, null, 10);
    // One slot: what it shares serves, however little of it that is.
    try expect(0, null, &.{chat}, null, 9);
    // Named: there, with another slot's longer start copied, but not for a few tokens more.
    try expect(1, 0, &.{ chat, title }, 1, 10);
    try expect(0, null, &.{ chat, title }, 0, 10);
    try expect(1, null, &.{ chat, .{ .held = 9000, .shared = 8750, .here = 8750, .copied = 8750 } }, 1, 10);
}

/// A model for the marks that `prefill` and `next` make, without a state: what a forward adds are its tokens.
const Reader = struct {
    hp: @FieldType(RH.Fake, "hp") = .{},
    dev: RH.Fake.Dev = .{},
    read_rows: usize = 24,
    chunk_rows: usize = 8192,
    slots: usize = model.slots,
    whole_head: bool = false,
    to_come: @FieldType(model.Model, "to_come") = .{},
    pub fn forward(_: *Reader, st: *model.State, ids: []const u32, _: usize, _: bool) !void {
        try st.ids.appendSlice(gpa, ids);
        st.cur = @intCast(@min(ids.len, model.slots) - 1);
    }
    pub fn kept(_: *Reader) model.Recurrent {
        return .{ .gdn = .{ .id = null }, .hist = .{ .id = null } };
    }
    pub fn copyState(_: *Reader, _: model.Recurrent, _: *const model.State) !void {}
    pub fn copyRecurrent(_: *Reader, _: model.Recurrent, _: model.Recurrent) void {}
    pub fn loadWide(_: *Reader, _: *model.State, _: model.Recurrent) void {}

    /// Reads a prompt of `n` tokens, then a reply of `reply` tokens, with the marks each makes.
    fn turn(md: *Reader, slot: *Slot, n: usize, reply: usize, interval: usize) !void {
        const prompt = try gpa.alloc(u32, n);
        defer gpa.free(prompt);
        @memset(prompt, 1);
        while (try slot.prefill(md, prompt, interval)) {}
        for (0..reply) |_| {
            if (slot.st.ids.items.len >= slot.reply_mark + reply_interval) try slot.markReply(md);
            try slot.st.ids.append(gpa, 1);
        }
    }
};

test "a long conversation keeps the mark at its opening, and no gap much over the interval where replies went past it" {
    var md: Reader = .{};
    for ([_][2]usize{ .{ 600, 900 }, .{ 3000, 200 }, .{ 100, 30 }, .{ 20_000, 100 }, .{ 40, 6000 } }) |step| {
        const reply, const result = step;
        var slot = Slot{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        defer slot.marks.deinit(gpa);
        defer slot.st.ids.deinit(gpa);
        const first = 11_000;
        try md.turn(&slot, first, reply, 8192);
        // The first prompt's: whatever comes later, a request that shares it all but its last `tail` tokens has it.
        const opening = slot.markBefore(first - tail);
        try std.testing.expect(opening > first - tail - model.gdn_block);
        while (slot.st.ids.items.len + result + reply <= model.default_ctx) {
            try md.turn(&slot, slot.st.ids.items.len + result, reply, 8192);
            try std.testing.expectEqual(opening, slot.markBefore(first - tail));
            var before: usize = 0;
            for (slot.marks.items) |m| {
                try std.testing.expect(m.pos > before);
                // A reply keeps a mark each `reply_interval`; what has no mark is less than two of these more.
                try std.testing.expect(m.pos - before <= 8192 + @max(result, 2 * reply_interval) + reply_interval);
                before = m.pos;
            }
            try std.testing.expect(slot.marks.items.len <= marks_most + 5);
        }
    }
}

test "marks along a conversation stop at marks_most, spread over it, and those near its ends stay" {
    var md: Reader = .{};
    var slot = Slot{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
    defer slot.marks.deinit(gpa);
    defer slot.st.ids.deinit(gpa);
    try md.turn(&slot, 700, 10, 512);
    while (slot.st.ids.items.len < 100_000) {
        try md.turn(&slot, slot.st.ids.items.len + 700, 10, 512);
        const all = slot.st.ids.items.len;
        var count: usize = 0;
        var before: usize = 0;
        for (slot.marks.items) |m| {
            count += @intFromBool(m.lasting());
            try std.testing.expect(m.pos - before <= @max(2048, all / 3));
            before = m.pos;
        }
        try std.testing.expect(count <= marks_most);
        // The last prompt's end.
        try std.testing.expect(all - before <= 11);
    }
}

test "a prompt's last tokens read by decode forwards: the logits once, a mark a token before the end and at the interval, each the state of the tokens ahead of it" {
    const interval = 32;
    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(i * 7 % 61);
    // Every start and length up to 24 tokens, with an interval's end before, at and behind the prompt's.
    for (1..40) |at| for (1..25) |n| {
        var fm = RH.Fake{ .slots = model.slots };
        defer fm.copies.deinit(fm.gpa);
        var slot = Slot{ .st = .{ .gdn = undefined, .hist = undefined, .kv_k = undefined, .kv_v = undefined, .idx_k = undefined, .idx_b = undefined, .far = undefined } };
        defer slot.marks.deinit(gpa);
        defer slot.st.ids.deinit(fm.gpa);
        const whole = prompt[0 .. at + n];
        try slot.st.ids.appendSlice(fm.gpa, prompt[0..at]);
        fm.hashes[0] = RH.hashOf(prompt[0..at]);
        while (slot.st.ids.items.len < whole.len) try slot.prefillRows(&fm, whole, interval);
        try std.testing.expectEqualSlices(u32, whole, slot.st.ids.items);
        try std.testing.expectEqual(1, fm.read_out);
        try std.testing.expectEqual(RH.hashOf(whole), fm.hashes[slot.st.cur]);
        try std.testing.expectEqual(whole.len - 1, fm.row_at[slot.first_row + slot.row]);
        try std.testing.expectEqual(slot.marks.items.len, fm.copies.items.len);
        var before = at;
        for (slot.marks.items, fm.copies.items) |m, state| {
            try std.testing.expect(m.pos > before);
            before = m.pos;
            try std.testing.expectEqual(RH.hashOf(prompt[0..m.pos]), state);
            try std.testing.expectEqual(m.pos != whole.len - 1, m.periodic);
            try std.testing.expect(m.pos == whole.len - 1 or m.pos % interval == 0);
        }
        // A token before the end unless the slot was there already.
        const near = for (slot.marks.items) |m| {
            if (m.pos == whole.len - 1) break true;
        } else false;
        try std.testing.expectEqual(n > 1, near);
    };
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
    // Text all the way: the seven tokens behind the match, or as many as fit.
    const text = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 20, 10, 11 };
    try std.testing.expectEqual(@min(out.len, 7), Slot.copied(&text, 12, &out, copy_window).n);
}

test "a copied draft takes the longest earlier run, the latest of equal ones, and none shorter than copy_match" {
    var out: [4]u32 = undefined;
    // The text ends "1 2 3 4" and the next token is 9. "4 9" came twice before: "1 2 3 4 9" (5 tokens) at the
    // start and "3 4 9" (3 tokens) later. The longer run wins, though it is older.
    const ids = [_]u32{ 1, 2, 3, 4, 9, 50, 7, 3, 4, 9, 60, 61, 1, 2, 3, 4 };
    const long = Slot.copied(&ids, 9, &out, copy_window);
    try std.testing.expectEqual(@as(usize, 5), long.run);
    try std.testing.expectEqual(@as(usize, 1), long.bucket);
    try std.testing.expectEqual(@as(usize, 4), long.n);
    try std.testing.expectEqualSlices(u32, &.{ 50, 7, 3, 4 }, &out);
    // Two runs of the same length: the latest one.
    const ties = [_]u32{ 3, 4, 9, 70, 3, 4, 9, 80, 3, 4 };
    const tie = Slot.copied(&ties, 9, &out, copy_window);
    try std.testing.expectEqual(@as(usize, 3), tie.run);
    try std.testing.expectEqual(@as(usize, 0), tie.bucket);
    try std.testing.expectEqual(@as(u32, 80), out[0]);
    // A run of 2 tokens is under copy_match: no draft.
    const short = [_]u32{ 4, 9, 5, 6, 4 };
    try std.testing.expectEqual(@as(usize, 0), Slot.copied(&short, 9, &out, copy_window).n);
}

test "a copied draft looks back only as far as the window" {
    var out: [4]u32 = undefined;
    const ids = [_]u32{ 1, 2, 3, 4, 9, 50, 7, 3, 4, 9, 60, 61, 1, 2, 3, 4 };
    // The 5-token run ends at index 4. A window of 13 reaches it (index 4 > 16 - 13).
    const far = Slot.copied(&ids, 9, &out, 13);
    try std.testing.expectEqual(@as(usize, 5), far.run);
    try std.testing.expectEqual(@as(u32, 50), out[0]);
    // A window of 12 stops at index 4: only the later 3-token run is left.
    const near = Slot.copied(&ids, 9, &out, 12);
    try std.testing.expectEqual(@as(usize, 3), near.run);
    try std.testing.expectEqualSlices(u32, &.{ 60, 61, 1, 2 }, &out);
    // A window that holds only the text's own end: nothing to copy.
    try std.testing.expectEqual(@as(usize, 0), Slot.copied(&ids, 9, &out, 2).n);
}

/// A model with what `Cache.save` and `restore` reach, in plain memory: 40 bytes of recurrent state, 16 of the n-gram conv's, a
/// block of 4 tokens, an 8-slot state whose updates wait in the log.
pub fn diskModel() !model.Model {
    var md = try forgetModel();
    md.staging = .{};
    md.behind = .{};
    md.faults = .{};
    md.gpa = std.testing.allocator;
    md.ctx = 64;
    md.slots = 8;
    md.gdn_lazy = true;
    md.draft_seen = 0;
    md.gpu_chain = false;
    md.room_step = 16;
    md.room_slack = 32;
    md.images = .empty;
    md.hp.vocab = 100;
    md.hp.mtp = false;
    md.hp.kv = 1;
    md.hp.hd = 2;
    md.hp.idx_dim = 2;
    md.hp.compress = 4;
    return md;
}

pub fn freeDisk(md: *model.Model, cache: *Cache) void {
    for (&cache.slots) |*s| if (s.*) |*slot| {
        for (slot.marks.items) |m| m.state.deinit();
        slot.marks.deinit(gpa);
        slot.st.deinit(md.gpa);
        s.* = null;
    };
    for (md.images.items) |i| std.heap.c_allocator.free(i.rows);
    md.images.deinit(md.gpa);
}

const disk_x: u32 = 1 << 31 | 77;
/// Text, a picture of 2 x 3, text.
pub const disk_talk = [_]u32{ 1, 2, 3, 4, 5, disk_x, disk_x, disk_x, disk_x, disk_x, disk_x, 6, 7, 8, 9, 10, 11, 12, 13 };

/// Slot 1 of `cache` with `ids`, every byte of its buffers its own, marks of every kind, and updates that wait.
pub fn diskSlot(md: *model.Model, cache: *Cache, ids: []const u32) !*Slot {
    if (std.mem.indexOfScalar(u32, ids, disk_x) != null and md.images.items.len == 0) {
        const rows = try std.heap.c_allocator.alloc(f32, 6 * md.hp.dim);
        for (rows, 0..) |*r, i| r.* = @floatFromInt(i);
        try md.images.append(md.gpa, .{ .id = disk_x, .digest = @splat(9), .len = 1234, .gh = 2, .gw = 3, .rows = rows, .used = 5 });
    }
    cache.slots[1] = .{ .st = try .init(md, ids.len) };
    const slot = &cache.slots[1].?;
    const st = &slot.st;
    var prng = std.Random.DefaultPrng.init(11);
    for ([_]@TypeOf(st.gdn){ st.gdn, st.log, st.hist, st.kv_k, st.kv_v, st.idx_k, st.idx_b }) |b| prng.random().bytes(b.bytes());
    try st.setIds(md, ids);
    for ([_]Mark{
        .{ .pos = 2, .periodic = false, .opening = true, .state = undefined },
        .{ .pos = 8, .periodic = true, .state = undefined },
        .{ .pos = 17, .periodic = true, .reply = true, .state = undefined },
    }) |like| {
        if (like.pos > ids.len) continue;
        var m = like;
        m.state = try .init(md);
        prng.random().bytes(m.state.gdn.bytes());
        prng.random().bytes(m.state.hist.bytes());
        try slot.marks.append(gpa, m);
    }
    st.cur = 2;
    st.base = 5;
    st.log_at = 23;
    st.log_n = 7;
    st.last_n = 4;
    slot.used = 41;
    slot.reply_mark = 12;
    slot.runs = 1003;
    slot.copy_runs = 7;
    slot.comes[3] = 0.25;
    slot.wide_ms = .{ 61.5, 0 };
    slot.first_comes = 0.5;
    return slot;
}

fn expectSameSlot(md: *const model.Model, want: *const Slot, got: *const Slot) !void {
    try std.testing.expectEqualSlices(u32, want.st.ids.items, got.st.ids.items);
    try std.testing.expectEqualSlices(model.Pos, want.st.where.items[0..want.st.ids.items.len], got.st.where.items[0..want.st.ids.items.len]);
    inline for (.{ "cur", "base", "log_at", "log_n", "last_n" }) |f| try std.testing.expectEqual(@field(want.st, f), @field(got.st, f));
    inline for (.{ "used", "reply_mark", "runs", "copy_runs", "kept" } ++ learned) |f| try std.testing.expectEqual(@field(want, f), @field(got, f));
    try std.testing.expectEqual(want.marks.items.len, got.marks.items.len);
    for (want.marks.items, got.marks.items) |w, g| {
        inline for (.{ "pos", "periodic", "reply", "opening" }) |f| try std.testing.expectEqual(@field(w, f), @field(g, f));
        try std.testing.expectEqualSlices(u8, w.state.gdn.bytes(), g.state.gdn.bytes());
        try std.testing.expectEqualSlices(u8, w.state.hist.bytes(), g.state.hist.bytes());
    }
    const n = want.st.ids.items.len;
    const hp = md.hp;
    for ([_]@TypeOf(want.st.gdn){ want.st.kv_k, want.st.kv_v, want.st.idx_k, want.st.idx_b }, [_]@TypeOf(want.st.gdn){ got.st.kv_k, got.st.kv_v, got.st.idx_k, got.st.idx_b }, [_]usize{ n * hp.kvStride(), n * hp.kvStride(), n * hp.idxStride(), n / hp.compress * hp.idxStride() }) |w, g, halfs| {
        try std.testing.expectEqualSlices(u8, w.bytes()[0 .. 2 * halfs], g.bytes()[0 .. 2 * halfs]);
    }
    for ([_]usize{ want.st.cur, want.st.base }) |s| try std.testing.expectEqualSlices(u8, want.st.gdn.bytes()[s * hp.gdnState() ..][0..hp.gdnState()], got.st.gdn.bytes()[s * hp.gdnState() ..][0..hp.gdnState()]);
    try std.testing.expectEqualSlices(u8, want.st.hist.bytes()[want.st.cur * hp.histBytes() ..][0..hp.histBytes()], got.st.hist.bytes()[want.st.cur * hp.histBytes() ..][0..hp.histBytes()]);
    if (want.st.last_n != 0) try std.testing.expectEqualSlices(u8, want.st.log.bytes(), got.st.log.bytes());
}

/// The folder `sub` of a test's own.
pub fn diskFolder(dir: *const std.testing.TmpDir) !disk.Folder {
    var buf: [128]u8 = undefined;
    var f = try disk.Folder.open(try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}/kept", .{dir.sub_path}));
    f.spare = 0;
    return f;
}

test "a slot comes back from disk as it was: tokens, picture, marks, histories, waiting updates and what it learned" {
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var folder = try diskFolder(&dir);
    defer folder.close();
    var md = try diskModel();
    var cache: Cache = .{ .md = &md, .interval = 8192 };
    defer freeDisk(&md, &cache);
    var again = try diskModel();
    var other: Cache = .{ .md = &again, .interval = 8192 };
    defer freeDisk(&again, &other);

    const slot = try diskSlot(&md, &cache, &disk_talk);
    try std.testing.expect(try cache.save(1, &folder) > 0);
    try std.testing.expectEqual(0, try cache.save(1, &folder));
    // The file gone, it is written again.
    try std.testing.expect(try folder.remove(1));
    try std.testing.expect(try cache.save(1, &folder) > 0);
    try std.testing.expectEqual(0, try other.restore(0, &folder, true));
    // Without a vision tower the picture's slot is not taken, and leaves nothing behind.
    try std.testing.expectError(error.NoVisionTower, other.restore(1, &folder, false));
    try std.testing.expectEqual(0, again.images.items.len);
    try std.testing.expectEqual(disk_talk.len, try other.restore(1, &folder, true));
    const back = &other.slots[1].?;
    try expectSameSlot(&md, slot, back);
    try std.testing.expectEqual(41, other.clock);
    try std.testing.expectEqual(1, again.images.items.len);
    try std.testing.expectEqualSlices(f32, md.images.items[0].rows, again.images.items[0].rows);
    try std.testing.expectEqual(md.images.items[0].digest, again.images.items[0].digest);
    // The file is still the slot's: nothing to write.
    try std.testing.expectEqual(0, try other.save(1, &folder));

    // A prompt that branches off goes on from the same mark in both.
    slot.rewind(&md, 10);
    back.rewind(&again, 10);
    try std.testing.expectEqual(8, back.st.ids.items.len);
    try std.testing.expectEqual(0, back.st.cur);
    try expectSameSlot(&md, slot, back);
    // Cut since the save, it is written again; with no updates waiting, and the slot the state stands in is the base.
    try std.testing.expect(try other.save(1, &folder) > 0);
    try other.erase(1);
    try std.testing.expectEqual(8, try other.restore(1, &folder, true));
    slot.kept = back.kept;
    try expectSameSlot(&md, slot, back);

    // Its picture's rows gone, the slot holds none of it. An empty slot leaves the file that is there.
    again.images.items.len = 0;
    std.heap.c_allocator.free(again.images.items.ptr[0].rows);
    other.forget(disk_x);
    try std.testing.expect(try other.save(1, &folder) > 0);
    try other.erase(1);
    try std.testing.expectEqual(2, try other.restore(1, &folder, false));
    try other.erase(1);
    try std.testing.expectEqual(0, try other.save(1, &folder));
    back.spoiled = true;
    try std.testing.expectEqual(0, try other.save(1, &folder));
    try other.mend();
    try std.testing.expectEqual(2, try other.restore(1, &folder, true));
}

test "a picture on disk under the id of another one the model has is refused, and one it has already is not kept twice" {
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var folder = try diskFolder(&dir);
    defer folder.close();
    var md = try diskModel();
    var cache: Cache = .{ .md = &md, .interval = 8192 };
    defer freeDisk(&md, &cache);
    const slot = try diskSlot(&md, &cache, &disk_talk);
    _ = try cache.save(1, &folder);
    try slot.clear(&md);
    try std.testing.expectEqual(disk_talk.len, try cache.restore(1, &folder, true));
    try std.testing.expectEqual(1, md.images.items.len);
    try slot.clear(&md);
    md.images.items[0].digest[0] ^= 1;
    try std.testing.expectError(error.OtherImage, cache.restore(1, &folder, true));
    try std.testing.expectEqual(0, slot.st.ids.items.len);
}

test "a slot's file that lies about its counts, places or numbers is refused, its sums right, and the slot goes on empty" {
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var folder = try diskFolder(&dir);
    defer folder.close();
    var md = try diskModel();
    var cache: Cache = .{ .md = &md, .interval = 8192 };
    defer freeDisk(&md, &cache);
    const slot = try diskSlot(&md, &cache, &disk_talk);
    _ = try cache.save(1, &folder);
    const file = (try folder.read(1, Kept.most(md.ctx))).?;
    defer file.close();
    const meta = try std.testing.allocator.alignedAlloc(u8, .@"8", file.meta.len);
    defer std.testing.allocator.free(meta);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    @memcpy(meta, file.meta);
    const k: *Kept = @ptrCast(meta.ptr);
    const lengths = try lengthsForTest(a, &md, k, meta);
    const parts = try a.alloc([]u8, lengths.len);
    for (parts, lengths) |*p, n| p.* = try a.alloc(u8, @intCast(n));
    try file.fill(parts);
    try slot.clear(&md);

    const Lie = struct { at: usize, bytes: []const u8 };
    const word = struct {
        fn f(comptime v: u32) []const u8 {
            return std.mem.asBytes(&@as(u32, v));
        }
        fn long(comptime v: u64) []const u8 {
            return std.mem.asBytes(&@as(u64, v));
        }
        fn rate(comptime v: f32) []const u8 {
            return std.mem.asBytes(&@as(f32, v));
        }
    };
    const images_at = @sizeOf(Kept);
    const marks_at = images_at + @sizeOf(KeptImage);
    const ids_at = marks_at + 3 * @sizeOf(KeptMark);
    for ([_]Lie{
        .{ .at = @offsetOf(Kept, "tokens"), .bytes = word.f(0) },
        .{ .at = @offsetOf(Kept, "tokens"), .bytes = word.f(disk_talk.len - 1) },
        .{ .at = @offsetOf(Kept, "tokens"), .bytes = word.f(65) },
        .{ .at = @offsetOf(Kept, "tokens"), .bytes = word.f(0xffffffff) },
        .{ .at = @offsetOf(Kept, "marks"), .bytes = word.f(2) },
        .{ .at = @offsetOf(Kept, "marks"), .bytes = word.f(0xffffffff) },
        .{ .at = @offsetOf(Kept, "images"), .bytes = word.f(0) },
        .{ .at = @offsetOf(Kept, "images"), .bytes = word.f(0xffffffff) },
        .{ .at = @offsetOf(Kept, "cur"), .bytes = word.f(8) },
        .{ .at = @offsetOf(Kept, "base"), .bytes = word.f(0xffffffff) },
        .{ .at = @offsetOf(Kept, "log_at"), .bytes = word.f(24) },
        .{ .at = @offsetOf(Kept, "log_n"), .bytes = word.f(8) },
        .{ .at = @offsetOf(Kept, "last_n"), .bytes = word.f(9) },
        // No updates waiting: the file is too long then.
        .{ .at = @offsetOf(Kept, "last_n"), .bytes = word.f(0) },
        .{ .at = @offsetOf(Kept, "used"), .bytes = word.long(std.math.maxInt(u64)) },
        .{ .at = @offsetOf(Kept, "reply_mark"), .bytes = word.long(std.math.maxInt(u64)) },
        .{ .at = @offsetOf(Kept, "runs"), .bytes = word.long(1 << 63) },
        .{ .at = @offsetOf(Kept, "rates"), .bytes = word.rate(std.math.nan(f32)) },
        .{ .at = @offsetOf(Kept, "rates") + 4, .bytes = word.rate(-1) },
        .{ .at = @offsetOf(Kept, "rates") + 8, .bytes = word.rate(std.math.inf(f32)) },
        .{ .at = images_at, .bytes = word.f(77) },
        .{ .at = images_at, .bytes = word.f(1 << 31 | 78) },
        .{ .at = images_at + @offsetOf(KeptImage, "gh"), .bytes = word.f(0) },
        .{ .at = images_at + @offsetOf(KeptImage, "gh"), .bytes = word.f(3) },
        .{ .at = images_at + @offsetOf(KeptImage, "gw"), .bytes = word.f(0xffffffff) },
        .{ .at = marks_at, .bytes = word.f(0) },
        .{ .at = marks_at, .bytes = word.f(8) },
        .{ .at = marks_at + 2 * @sizeOf(KeptMark), .bytes = word.f(disk_talk.len + 1) },
        .{ .at = marks_at + @offsetOf(KeptMark, "periodic"), .bytes = "\x02" },
        .{ .at = ids_at, .bytes = word.f(100) },
        .{ .at = ids_at, .bytes = word.f(1 << 31 | 78) },
    }) |lie| {
        @memcpy(meta, file.meta);
        @memcpy(meta[lie.at..][0..lie.bytes.len], lie.bytes);
        _ = try folder.write(1, meta, parts);
        errdefer std.debug.print("taken up with {any} at {d}\n", .{ lie.bytes, lie.at });
        try std.testing.expectError(error.Damaged, cache.restore(1, &folder, true));
        try std.testing.expectEqual(0, slot.st.ids.items.len);
        try std.testing.expectEqual(0, slot.marks.items.len);
    }
    // A meta cut anywhere.
    for ([_]usize{ 0, 8, @sizeOf(Kept) - 1, @sizeOf(Kept), file.meta.len - 1 }) |n| {
        _ = try folder.write(1, file.meta[0..n], parts);
        try std.testing.expectError(error.Damaged, cache.restore(1, &folder, true));
    }
    // Parts missing.
    _ = try folder.write(1, file.meta, parts[0 .. parts.len - 1]);
    try std.testing.expectError(error.Damaged, cache.restore(1, &folder, true));
    // Random words in a good meta: refused, or taken up as a slot that a request can be placed in.
    var prng = std.Random.DefaultPrng.init(5);
    for (0..300) |_| {
        @memcpy(meta, file.meta);
        for (0..prng.random().intRangeAtMost(usize, 1, 3)) |_| meta[prng.random().uintLessThan(usize, meta.len)] = prng.random().int(u8);
        _ = try folder.write(1, meta, parts);
        const held = cache.restore(1, &folder, true) catch continue;
        try std.testing.expectEqual(held, slot.st.ids.items.len);
        slot.rewind(&md, 9);
        try slot.clear(&md);
    }
    // The good one still is.
    _ = try folder.write(1, file.meta, parts);
    try std.testing.expectEqual(disk_talk.len, try cache.restore(1, &folder, true));
}

fn lengthsForTest(a: std.mem.Allocator, md: *const model.Model, k: *const Kept, meta: []align(8) const u8) ![]const u64 {
    return Cache.lengthsOf(a, md, k, @alignCast(std.mem.bytesAsSlice(KeptImage, meta[@sizeOf(Kept)..][0 .. k.images * @sizeOf(KeptImage)])));
}
