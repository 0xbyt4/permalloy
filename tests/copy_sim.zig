//! What the copy rules of src/state.zig do with a known reply, with no model and no GPU: the slot's own loop
//! (`Slot.next`) decides every forward over texts of tokens, and the forwards cost what an M5 Pro took for them. It
//! counts rounds, rows and time by kind of edit. Its tokens a second compare rules; they are not a speed of the engine.
//!
//!     python3 -I -B tests/copy_texts.py > texts.txt
//!     zig build-exe --dep permalloy -Mroot=tests/copy_sim.zig -Mpermalloy=src/state.zig -O ReleaseSafe $FW --name copy_sim
//!     ./copy_sim texts.txt [resume level] [wide rows] [a kind of edit: one line for each of its texts]
//!
//! ($FW: the frameworks build.sh links.) The head's drafts come as often as they did on real replies: 0.96 where the
//! text repeats, 0.75 elsewhere.
const std = @import("std");
const state = @import("permalloy");
const model = state.model;
const sample = state.sample;
const Slot = state.Slot;

const gpa = std.heap.page_allocator;

/// A decode forward's ms by its rows, with the host's part (bench logs of a file given back, M5 Pro, 2026-12-23).
const narrow_ms = [model.slots]f64{ 11.4, 12.9, 14.2, 15.7, 16.5, 17.9, 19.2, 19.9 };
/// A pass of the draft head.
const head_ms = 0.46;
/// A wide forward's ms without its readout, by its rows, and the readout's by each 64 rows read out.
const trunk_ms = [_][2]f64{ .{ 9, 62 }, .{ 15, 65 }, .{ 45, 81 }, .{ 59, 90 }, .{ 79, 100 }, .{ 115, 119 }, .{ 155, 132 }, .{ 207, 152 }, .{ 256, 171 }, .{ 512, 262 }, .{ 1024, 450 } };
const readout_ms = 4.0;

fn wideMs(rows: usize, out: usize) f64 {
    const r: f64 = @floatFromInt(rows);
    const trunk = for (trunk_ms[0 .. trunk_ms.len - 1], trunk_ms[1..]) |a, b| {
        if (r <= b[0]) break a[1] + (r - a[0]) * (b[1] - a[1]) / (b[0] - a[0]);
    } else trunk_ms[trunk_ms.len - 1][1];
    return trunk + readout_ms * @as(f64, @floatFromInt((out + 63) / 64));
}

/// Stands in for `model.Model`: it keeps no state, only the time and the counts.
const Fake = struct {
    hp: struct { mtp: bool = true } = .{},
    gpa: std.mem.Allocator = gpa,
    slots: usize = model.slots,
    ctx: usize = 1 << 20,
    chunk_rows: usize = 8192,
    whole_head: bool = false,
    copy_drafts: bool = true,
    policy: model.Policy = .fixed,
    draft_rows: usize = model.default_draft_rows,
    max_rows: usize = 0,
    chain: f32 = model.speed_profile.chain,
    least: f32 = model.speed_profile.least,
    rows_adapt: model.RowsAdapt = .off,
    copy_max: usize = 0,
    copy_resume: u8 = 0,
    turn_ends: [2]u32 = .{ 248046, 248044 },
    copy_rows: bool = model.speed_profile.copy_rows,
    copy_window: usize = model.speed_profile.copy_window,
    speculative: bool = true,
    draft_log: bool = false,
    wide: usize = model.speed_profile.wide,
    /// The conversation as it will be, prompt and reply.
    text: []const u32,
    /// How likely the head's draft for each place is to come (`headChances`).
    head: []const f32,
    count: Count = .{},

    var now: f64 = 0;
    pub fn nowMs() f64 {
        return now;
    }
    pub fn forcedRows(_: *Fake) usize {
        return model.speed_profile.rows;
    }
    pub fn forward(self: *Fake, st: *model.State, ids: []const u32, _: usize, _: bool) !void {
        now += narrow_ms[ids.len - 1];
        self.count.narrow += 1;
        self.count.narrow_rows += ids.len;
        try st.ids.appendSlice(gpa, ids);
    }
    pub fn forwardWide(self: *Fake, st: *model.State, ids: []const u32, _: usize, out: usize) !void {
        if (ids.len <= model.max_rows) return error.BadWide;
        now += wideMs(ids.len, out);
        self.count.wide += 1;
        self.count.wide_rows += ids.len;
        self.count.wide_out += out;
        self.count.exits += @intFromBool(out == 1);
        try st.ids.appendSlice(gpa, ids);
    }
    pub fn saveWide(_: *Fake, to: *?model.Recurrent) !void {
        to.* = .{ .gdn = undefined, .hist = undefined };
    }
    pub fn loadWide(_: *Fake, _: *model.State, _: model.Recurrent) void {}
    /// The head knows the next token with the place's chance, and is as sure as it is right.
    pub fn draftCands(self: *Fake, st: *const model.State, _: u32, ahead: usize, out: []model.Cand) !usize {
        now += head_ms;
        self.count.passes += 1;
        const at = st.ids.items.len + ahead + 1;
        const right = if (at < self.text.len) self.text[at] else 0;
        const p = if (at < self.head.len) self.head[at] else 0.5;
        const a = model.Cand{ .id = right, .logit = @log(p) };
        const b = model.Cand{ .id = 1, .logit = @log(1 - p) };
        out[0], out[1] = if (p >= 0.5) .{ a, b } else .{ b, a };
        return 2;
    }
    pub fn draft(_: *Fake, _: *const model.State, _: u32, _: usize) !u32 {
        return error.NotGreedy;
    }
};

const Count = struct {
    tokens: usize = 0,
    ms: f64 = 0,
    narrow: usize = 0,
    narrow_rows: usize = 0,
    wide: usize = 0,
    wide_rows: usize = 0,
    wide_out: usize = 0,
    exits: usize = 0,
    passes: usize = 0,
    copied: usize = 0,
    came: usize = 0,

    fn add(a: *Count, b: Count) void {
        inline for (comptime std.meta.fieldNames(Count)) |f| @field(a, f) += @field(b, f);
    }
    fn print(c: Count, name: []const u8) void {
        const f = struct {
            fn f(x: usize) f64 {
                return @floatFromInt(x);
            }
        }.f;
        std.debug.print("{s:<16}{d:>7} tokens {d:>8.0} ms {d:>7.1} tok/s | narrow {d:>5} ({d:.1} rows) | wide {d:>4} ({d:>5.1} rows, {d:>5.1} read) exits {d:>3} | head {d:>5} | copied {d:>6}, came {d:.3}\n", .{
            name,                             c.tokens,                            c.ms,
            f(c.tokens) * 1000 / c.ms,        c.narrow,                            f(c.narrow_rows) / f(@max(1, c.narrow)),
            c.wide,                           f(c.wide_rows) / f(@max(1, c.wide)), f(c.wide_out) / f(@max(1, c.wide)),
            c.exits,                          c.passes,                            c.copied,
            f(c.came) / f(@max(1, c.copied)),
        });
    }
};

/// By place: 0.96 on average where the token and the three before it stand earlier in the text, else 0.75.
fn headChances(text: []const u32) ![]f32 {
    var seen: std.AutoHashMapUnmanaged([4]u32, void) = .empty;
    defer seen.deinit(gpa);
    const out = try gpa.alloc(f32, text.len);
    var rng = std.Random.DefaultPrng.init(1);
    for (out, 0..) |*c, i| {
        const u = rng.random().float(f32);
        const known = i >= 4 and (try seen.getOrPut(gpa, text[i - 3 ..][0..4].*)).found_existing;
        c.* = if (known)
            (if (u < 0.9) 0.99 else 0.7)
        else
            (if (u < 0.55) 0.98 else if (u < 0.7) 0.8 else if (u < 0.85) 0.5 else 0.2);
    }
    return out;
}

/// One reply, as `api.Run.next` takes it: each token from the row the slot says, by the exact rule.
fn reply(sl: *Slot, fm: *Fake, prompt: usize, seed: u64) !Count {
    var sampler = sample.Sampler{ .temperature = 1, .top_p = 0.95, .top_k = 20, .rng = .init(seed) };
    sl.sampler = &sampler;
    sl.st.ids.clearRetainingCapacity();
    try sl.st.ids.appendSlice(gpa, fm.text[0..prompt]);
    sl.st.cur = 0;
    sl.drafted = 0;
    sl.row = 0;
    sl.chunked = false;
    sl.wide_from = null;
    sl.track = .{};
    fm.count = .{};
    const from = Fake.now;
    for (fm.text[prompt..], prompt..) |token, at| {
        // The prompt's own logits give the first.
        if (at > prompt) try sl.next(fm, fm.text[at - 1]);
        if (sl.st.ids.items.len != at) return error.OutOfStep;
        if (sl.row >= sl.drafted) continue;
        const one = [_]model.Cand{.{ .id = token, .logit = 0 }};
        _ = sampler.speculateAt(&one, null, sl.drafts[sl.row], &sl.proposals[sl.row], 1);
        if (!sl.copying) continue;
        fm.count.copied += 1;
        fm.count.came += @intFromBool(sl.drafts[sl.row] == token);
    }
    fm.count.tokens = fm.text.len - prompt;
    fm.count.ms = Fake.now - from;
    return fm.count;
}

pub fn main(init: std.process.Init) !void {
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    _ = args.skip();
    const path = args.next() orelse return error.NoTexts;
    const level = try std.fmt.parseInt(u8, args.next() orelse "0", 10);
    const wide = try std.fmt.parseInt(usize, args.next() orelse "256", 10);
    const only = args.next();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, gpa, .limited(1 << 28));

    var kinds: std.array_hash_map.String(Count) = .empty;
    var all: Count = .{};
    // One slot for all replies, as a server's: what it has learned of the times and the copies stays.
    var sl: Slot = .{ .st = undefined };
    sl.st.ids = .empty;
    sl.st.room = null;
    sl.st.where = .empty;
    var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
    var seed: u64 = 1;
    while (lines.next()) |head| : (seed += 1) {
        var words = std.mem.tokenizeScalar(u8, head, ' ');
        const name = words.next().?;
        const prompt = try std.fmt.parseInt(usize, words.next().?, 10);
        const text = try gpa.alloc(u32, try std.fmt.parseInt(usize, words.next().?, 10));
        var ids = std.mem.tokenizeScalar(u8, lines.next().?, ' ');
        for (text) |*t| t.* = try std.fmt.parseInt(u32, ids.next().?, 10);
        if (only) |o| if (!std.mem.eql(u8, o, name)) continue;
        var fm = Fake{ .text = text, .head = try headChances(text), .copy_resume = level, .wide = wide };
        const c = try reply(&sl, &fm, prompt, seed);
        if (only != null) c.print(name);
        const kind = try kinds.getOrPutValue(gpa, name, .{});
        kind.value_ptr.add(c);
        all.add(c);
    }
    if (only == null) for (kinds.keys(), kinds.values()) |k, c| c.print(k);
    all.print("all");
}
