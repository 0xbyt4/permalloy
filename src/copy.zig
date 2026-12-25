//! Following a copy through its changes (PERMALLOY_COPY_RESUME). A reply that gives a text back changed goes on with it
//! behind each change, mostly within a few tokens of where it left off. `state.Slot.copied` finds the source again
//! only once three tokens repeat, and then as a repeat of three tokens, which says little about the next draft. `Track`
//! keeps the place in the source: it bridges what was changed, put in or left out, and the copy counts as long as
//! before it. From level 2 on it also keeps the changes made, and drafts them where the source has the same tokens
//! again (a name that is changed everywhere).
//! It reads only tokens that have come, so what it drafts is verified as any draft is, and the sampling stays exact.
const std = @import("std");
const model = @import("model.zig");

/// The buckets a copied draft's chance is kept in: by the length of the repeat (3 or 4 tokens, 5 to 7, 8 to 15, more).
/// Where a copy is followed, a long one's by the tokens since its last change instead, as the longer there was none the
/// further off is the next: 1 or 2, up to 15, up to 63 (the bucket of any long repeat), up to 255, more. And the first
/// draft behind a change that is not over: guessed, right behind it or later; or behind one token found in the source
/// again, soon or late, or two.
pub const buckets = 13;
const long = 3;
const fresh = 4;
const settled = 5;
const far = 6;
const farther = 7;
pub const guessed = 8;
const guessed_on = 9;
const one = 10;
const one_late = 11;
const two = 12;
/// How often a draft comes until any has, by bucket.
pub const prior = [buckets]f32{ 0.3, 0.5, 0.75, 0.9, 0.85, 0.95, 0.99, 0.995, 0.5, 0.2, 0.5, 0.2, 0.7 };

pub fn bucketOf(run: usize) usize {
    return if (run < 5) 0 else if (run < 8) 1 else if (run < 16) 2 else long;
}

fn bucketSince(since: usize) usize {
    return if (since < 3) fresh else if (since < 16) settled else if (since < 64) long else if (since < 256) far else farther;
}

/// The bucket of draft `i` of a run, the drafts before it having come: `since` tokens behind the last change at its start.
pub fn stage(bucket: usize, since: usize, i: usize) usize {
    if (i == 0) return bucket;
    return if (bucket < long and since + i < 16) bucketOf(since + i) else bucketSince(since + i);
}

/// The drafts found: how many, their bucket, the length of the repeat behind them, where in the text they stand, and how
/// long the repeat is since its last change.
pub const Match = struct { n: usize, bucket: usize, run: usize = 0, from: usize = 0, since: usize = 0 };

/// How far past a change the source is searched for the tokens that came, and after how many tokens it is given up.
const window = 64;
/// Tokens behind a change that must stand in the source in a row for the change to be over.
const sure = 3;
/// With none of them found, the source is guessed to go on as far behind the change as the reply is: for this long.
const guess_span = 4;

/// A change made: the source's tokens `old`, given back as `new` (none: left out).
const Change = struct {
    old: [8]u32 = undefined,
    old_n: usize = 0,
    new: [16]u32 = undefined,
    new_n: usize = 0,
    /// How often `old` was given back as `new`, and as it stood.
    made: usize = 0,
    kept: usize = 0,

    fn holds(c: *const Change) bool {
        return c.made > c.kept;
    }
};

/// The text: the tokens the slot holds, and the one it takes now.
const Text = struct {
    ids: []const u32,
    token: u32,

    fn at(t: Text, i: usize) u32 {
        return if (i < t.ids.len) t.ids[i] else t.token;
    }
    fn len(t: Text) usize {
        return t.ids.len + 1;
    }
    fn has(t: Text, from: usize, what: []const u32) bool {
        if (from + what.len > t.len()) return false;
        for (what, from..) |w, i| if (t.at(i) != w) return false;
        return true;
    }
};

pub const Track = struct {
    /// The source's token to come next (0: no copy is followed), and how long the copy is, its changes bridged.
    from: usize = 0,
    run: usize = 0,
    /// Tokens since the last change.
    since: usize = 0,
    /// Tokens of the text followed so far.
    upto: usize = 0,
    /// Behind a change that is not over: where it began in the reply (`from` is where in the source).
    broke: ?usize = null,
    /// There: the source's place behind the last `back` tokens that came.
    back: usize = 0,
    behind: usize = 0,
    changes: [8]Change = @splat(.{}),
    /// The change under way (`changes`), and how many of its new tokens have come.
    open: ?usize = null,
    open_n: usize = 0,

    /// The drafts behind `token`, the text's next. `found`: what `state.Slot.copied` found, already in `out`; followed
    /// from here on if it is longer than the copy followed, or that one has not gone on.
    pub fn next(self: *Track, ids: []const u32, token: u32, out: []u32, found: Match, ends: []const u32, level: u8) Match {
        const t = Text{ .ids = ids, .token = token };
        if (self.upto > t.len()) self.* = .{};
        for (self.upto..t.len()) |i| self.take(t, i, level);
        self.upto = t.len();
        if (found.n != 0 and (self.from == 0 or self.broke != null or found.run > self.run)) {
            self.from = found.from;
            self.run = found.run;
            self.since = found.run;
            self.broke = null;
            self.open = null;
        }
        if (self.from == 0) return .{ .n = 0, .bucket = 0 };
        var from = self.from;
        var bucket = if (self.run < 16) bucketOf(self.run) else bucketSince(self.since);
        if (self.broke) |b| {
            const since = t.len() - b;
            if (self.back == 0 and since > guess_span) return .{ .n = 0, .bucket = 0 };
            from = if (self.back != 0) self.behind else self.from + since;
            bucket = switch (self.back) {
                0 => if (since == 1) guessed else guessed_on,
                1 => if (since <= 8) one else one_late,
                else => two,
            };
        }
        const n = self.draft(t, from, out, ends);
        return if (n == 0) .{ .n = 0, .bucket = 0 } else .{ .n = n, .bucket = bucket, .run = self.run, .from = from, .since = if (self.broke == null) self.since else 0 };
    }

    /// The source from `from` on, with the changes that hold made in it.
    fn draft(self: *const Track, t: Text, from: usize, out: []u32, ends: []const u32) usize {
        var n: usize = 0;
        var s = from;
        if (self.open) |o| {
            const c = &self.changes[o];
            for (c.new[self.open_n..c.new_n]) |id| {
                if (n == out.len) return n;
                out[n] = id;
                n += 1;
            }
            s += c.old_n;
        }
        while (n < out.len and s < t.ids.len) {
            if (self.changeAt(t, s)) |c| {
                for (c.new[0..c.new_n]) |id| {
                    if (n == out.len) return n;
                    out[n] = id;
                    n += 1;
                }
                s += c.old_n;
                continue;
            }
            // A picture's id is no token a reply can have, and behind the end of a turn no draft can come.
            const id = t.ids[s];
            if (model.isImage(id) or std.mem.indexOfScalar(u32, ends, id) != null) break;
            out[n] = id;
            n += 1;
            s += 1;
        }
        return n;
    }

    fn changeAt(self: *const Track, t: Text, s: usize) ?*const Change {
        for (&self.changes) |*c| if (c.old_n != 0 and c.holds() and t.has(s, c.old[0..c.old_n])) return c;
        return null;
    }

    /// The text's token `i`: the source's next, the next of a change known, or a change.
    fn take(self: *Track, t: Text, i: usize, level: u8) void {
        if (self.from == 0) return;
        if (self.broke != null) return self.bridge(t, i, level);
        const id = t.at(i);
        if (self.open) |o| {
            const c = &self.changes[o];
            if (id == c.new[self.open_n]) {
                self.open_n += 1;
                if (self.open_n == c.new_n) self.close(o);
                return;
            }
            // Not that change after all.
            self.open = null;
            self.broke = i - self.open_n;
            return self.bridge(t, i, level);
        }
        const as_is = id == t.at(self.from);
        for (&self.changes, 0..) |*c, k| {
            if (c.old_n == 0 or !t.has(self.from, c.old[0..c.old_n])) continue;
            if (as_is) {
                c.kept += 1;
            } else if (c.new_n != 0 and id == c.new[0]) {
                self.open = k;
                self.open_n = 1;
                if (c.new_n == 1) self.close(k);
                return;
            } else if (c.new_n == 0 and self.from + c.old_n < i and id == t.at(self.from + c.old_n)) {
                self.close(k);
                self.from += 1;
                return;
            }
        }
        if (as_is) {
            self.from += 1;
            self.run += 1;
            self.since += 1;
            return;
        }
        // A copy that was changed again at once counts from the last change only.
        if (self.since < 2 * sure) self.run = self.since;
        self.broke = i;
        self.bridge(t, i, level);
    }

    /// The change `k` has come whole: the source goes on behind its old tokens.
    fn close(self: *Track, k: usize) void {
        const c = &self.changes[k];
        c.made += 1;
        self.from += c.old_n;
        self.run += 1;
        self.since += 1;
        self.open = null;
    }

    /// Behind a change: the most tokens in a row, up to token `i`, that stand in the source behind it; of equal ones
    /// those nearest to as far behind the change as the reply is.
    fn bridge(self: *Track, t: Text, i: usize, level: u8) void {
        const began = self.broke.?;
        const since = i + 1 - began;
        if (since > window) {
            self.from = 0;
            return;
        }
        const even = self.from + since - 1;
        self.back = 0;
        for (self.from..@min(self.from + window, began)) |q| {
            var n: usize = 0;
            while (n < since and q - n >= self.from and t.at(q - n) == t.at(i - n)) n += 1;
            if (n == 0 or n < self.back) continue;
            if (n > self.back or apart(q, even) < apart(self.behind - 1, even)) {
                self.back = n;
                self.behind = q + 1;
            }
        }
        if (self.back < sure) return;
        if (level >= 2) self.keep(t, self.behind - self.back - self.from, began, i + 1 - self.back - began);
        self.from = self.behind;
        self.run += self.back;
        self.since = self.back;
        self.broke = null;
    }

    /// Keeps the change of the source's `old_n` tokens at `from` to the reply's `new_n` at `began`, in place of the one
    /// made least often. Where the old tokens were given back as they stood before, the change holds only once it has
    /// been made more often than that.
    fn keep(self: *Track, t: Text, old_n: usize, began: usize, new_n: usize) void {
        var to = &self.changes[0];
        if (old_n == 0 or old_n > to.old.len or new_n > to.new.len) return;
        var c = Change{ .old_n = old_n, .new_n = new_n, .made = 1 };
        for (c.old[0..old_n], 0..) |*o, k| o.* = t.at(self.from + k);
        for (c.new[0..new_n], 0..) |*o, k| o.* = t.at(began + k);
        for (began -| self.run..began) |s| c.kept += @intFromBool(s + old_n <= began and t.has(s, c.old[0..old_n]));
        for (&self.changes) |*have| {
            if (std.mem.eql(u32, have.old[0..have.old_n], c.old[0..old_n])) {
                to = have;
                break;
            }
            if (have.made < to.made) to = have;
        }
        to.* = c;
    }

    fn apart(a: usize, b: usize) usize {
        return if (a > b) a - b else b - a;
    }
};

/// A reply taken token by token, as `state.Slot.next` calls the track where every token needs a forward: the match after
/// the last one.
const Taken = struct {
    ids: std.ArrayList(u32) = .empty,
    track: Track = .{},
    out: [12]u32 = undefined,
    last: Match = .{ .n = 0, .bucket = 0 },

    fn init(source: []const u32) !Taken {
        var t: Taken = .{};
        try t.ids.appendSlice(std.testing.allocator, source);
        return t;
    }
    fn deinit(t: *Taken) void {
        t.ids.deinit(std.testing.allocator);
    }
    /// `found`: what the search for a repeat finds at the last of `tokens`.
    fn take(t: *Taken, tokens: []const u32, found: Match, level: u8) !void {
        for (tokens, 1..) |id, n| {
            t.last = t.track.next(t.ids.items, id, &t.out, if (n == tokens.len) found else .{ .n = 0, .bucket = 0 }, &.{99}, level);
            try t.ids.append(std.testing.allocator, id);
        }
    }
    fn expectDrafts(t: *const Taken, want: []const u32) !void {
        try std.testing.expectEqualSlices(u32, want, t.out[0..@min(t.last.n, want.len)]);
    }
};

const none = Match{ .n = 0, .bucket = 0 };

fn counting(comptime n: usize) [n]u32 {
    var out: [n]u32 = undefined;
    for (&out, 100..) |*t, i| t.* = @intCast(i);
    return out;
}

test "a copy goes on past tokens the reply changed, put in or left out, and counts as long as before" {
    const source = counting(60);
    const Case = struct { name: []const u8, change: []const u32, next: u32 };
    // The reply copies 100 to 119. Then, in place of 120:
    const cases = [_]Case{
        .{ .name = "one token changed", .change = &.{7}, .next = 121 },
        .{ .name = "one token as two", .change = &.{ 7, 8, 121 }, .next = 122 },
        .{ .name = "one put in", .change = &.{ 7, 120 }, .next = 121 },
        .{ .name = "one left out", .change = &.{121}, .next = 122 },
        .{ .name = "thirty left out", .change = &.{150}, .next = 151 },
        .{ .name = "a sentence put in", .change = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 120 }, .next = 121 },
    };
    for (cases) |c| {
        errdefer std.debug.print("{s}\n", .{c.name});
        var t = try Taken.init(&source);
        defer t.deinit();
        try t.take(source[0..20], .{ .n = 12, .bucket = 3, .run = 20, .from = 20 }, 1);
        try t.expectDrafts(&.{ 120, 121, 122 });
        try t.take(c.change, none, 1);
        try t.expectDrafts(&.{ c.next, c.next + 1, c.next + 2 });
        try std.testing.expect(t.last.bucket >= guessed);
        // Three tokens on, the change is over: a long copy again.
        try t.take(&.{ c.next, c.next + 1, c.next + 2 }, none, 1);
        try std.testing.expectEqual(@as(usize, settled), t.last.bucket);
        try std.testing.expect(t.last.run > 20);
        try t.expectDrafts(&.{c.next + 3});
    }
    // New text for longer than a change: no drafts out of nothing.
    var t = try Taken.init(&source);
    defer t.deinit();
    try t.take(source[0..20], .{ .n = 12, .bucket = 3, .run = 20, .from = 20 }, 1);
    try t.take(&.{ 1, 2, 3, 4, 5, 6 }, none, 1);
    try std.testing.expectEqual(@as(usize, 0), t.last.n);
}

test "a change made before is drafted where the source has the same tokens again, until they are kept as often" {
    // 50 is given back as 60 61, but for the third time.
    const source = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 50, 9, 10, 11, 12, 50, 13, 14, 15, 50, 16, 17, 18, 50, 19, 20, 21, 22, 23 };
    for ([_]u8{ 1, 2 }) |level| {
        var t = try Taken.init(&source);
        defer t.deinit();
        try t.take(source[0..8], .{ .n = 12, .bucket = 2, .run = 8, .from = 8 }, level);
        try t.take(&.{ 60, 61, 9, 10, 11 }, none, level);
        if (level == 1) {
            try t.expectDrafts(&.{ 12, 50, 13 });
            continue;
        }
        try t.expectDrafts(&.{ 12, 60, 61, 13, 14, 15, 60, 61, 16 });
        // In the middle of the change, the rest of it and then the source.
        try t.take(&.{ 12, 60 }, none, level);
        try t.expectDrafts(&.{ 61, 13, 14, 15, 60 });
        try t.take(&.{ 61, 13, 14, 15 }, none, level);
        try std.testing.expectEqual(@as(usize, 2), t.track.changes[0].made);
        // Kept as it stood, twice: no longer drafted.
        try t.take(&.{ 50, 16, 17, 18 }, none, level);
        try t.expectDrafts(&.{ 60, 61, 19 });
        try t.take(&.{50}, none, level);
        try std.testing.expect(!t.track.changes[0].holds());
        try t.expectDrafts(&.{ 19, 20, 21 });
    }
}

test "a token given back as it stood many times before it changed once is not drafted changed" {
    const source = [_]u32{ 1, 50, 2, 50, 3, 50, 4, 50, 5, 6, 7, 50, 8, 9 };
    var t = try Taken.init(&source);
    defer t.deinit();
    try t.take(source[0..3], .{ .n = 11, .bucket = 0, .run = 3, .from = 3 }, 2);
    try t.take(source[3..7], none, 2);
    try t.take(&.{ 60, 5, 6, 7 }, none, 2);
    try t.expectDrafts(&.{ 50, 8, 9 });
}

test "a copy stops ahead of a turn's end and of a picture" {
    for ([_]u32{ 99, 1 << 31 | 5 }) |stop| {
        const source = [_]u32{ 1, 2, 3, 4, 5, 6, stop, 7, 8 };
        var t = try Taken.init(&source);
        defer t.deinit();
        try t.take(source[0..4], .{ .n = 5, .bucket = 0, .run = 4, .from = 4 }, 1);
        try std.testing.expectEqual(@as(usize, 2), t.last.n);
        try t.expectDrafts(&.{ 5, 6 });
    }
}
