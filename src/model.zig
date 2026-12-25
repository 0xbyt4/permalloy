//! The Qwen4 trunk. Weights stay where the GGUF has them (the mapped shards wrapped as Metal buffers, tensors bound
//! by offset, blocks decoded inside the kernels) and in llama.cpp's layout: fused projections, tiled GatedDeltaNet
//! value heads, folded norms. A forward is data: per row count, a flat list of dispatches built once, encoded anew
//! for each forward into a few command buffers (`Model.run`). Math: transformers' modeling_qwen4_exp.py.
const std = @import("std");
const gguf = @import("gguf.zig");
const quants = @import("quants.zig");
const repack = @import("repack.zig");
const shapes = @import("shapes.zig");
const sample = @import("sample.zig");
const metal = @import("gpu.zig");
const kernels = @import("kernels.zig");
const os = @import("os.zig");
const Behind = @import("behind.zig").Behind;
const disk = @import("disk.zig");
const units = @import("units.zig");
const root = @import("root");

/// The bench build (src/bench.zig; tests too): the PERMALLOY_* knobs that measure or change how permalloy runs are read, and
/// PERMALLOY_TIMING adds its reference pass and the shortlist counts. The product build (src/main.zig) reads none of them.
pub const bench = if (@hasDecl(root, "bench_build")) root.bench_build else true;

/// A run profile, chosen at start (`--profile`). `exact`: no lossy shortcut, the output distribution is the model's.
/// `fast`: `speed_profile` applied at load, which is lossy. Neither changes the rule by which drafts stand (`accept`).
pub const Profile = enum {
    exact,
    fast,

    /// The profile a `--profile` value names, null for any other text.
    pub fn parse(text: []const u8) ?Profile {
        return std.meta.stringToEnum(Profile, text);
    }
};

/// The profile of the product build when `--profile` is not given.
pub const default_profile: Profile = .fast;

/// The run profile, set once before `Model.load` and read only after: `main` sets it in both builds (the product
/// build to `default_profile`, the bench build to `exact`, so that its PERMALLOY_* knobs alone decide how it runs; with
/// `--profile fast` there a knob that is set still wins, `Tuning`). Until then, and in the unit tests of both builds,
/// it is `exact`.
pub var profile: Profile = .exact;

/// Whether the `fast` profile runs.
pub fn fast() bool {
    return profile == .fast;
}

/// The share of the head's chance that a draft is held to when it is checked (`sample.share`): 1 is the exact rule, by
/// which the tokens keep their distribution, a lower one lets more drafts stand and is lossy. `--accept` sets it for
/// the `fast` profile, before `Model.load`. Exact unless asked for: at 0.5 a reply is about a tenth faster, and was not
/// shown harmless (docs/TUNING.md).
pub var accept: f32 = 1;

/// The share an `--accept` value gives, above 0 and at most 1; null for any other text.
pub fn parseAccept(text: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, text) catch return null;
    return if (v > 0 and v <= 1) v else null;
}

/// How far a row that has a draft may be bent towards the draft's distribution (`sample.bend`): no candidate gets more than
/// this many times, or less than one part in as many of, its chance. 0: not at all. `--bend` sets it for the `fast` profile,
/// before `Model.load`; lossy, so off unless asked for.
pub var bend_by: f32 = 0;

/// `--bend` acts only on rows whose best candidate has less than this chance: digits and copied text keep the model's own
/// distribution.
pub const bend_below: f32 = 0.7;

/// The bound a `--bend` value gives, above 1; null for any other text.
pub fn parseBend(text: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, text) catch return null;
    return if (v > 1 and std.math.isFinite(v)) v else null;
}

/// The file of weights that replace the pack's (`Model.otherWeights`, docs/DENSE_WEIGHTS.md). `--weights` sets it for the
/// `fast` profile, before `Model.load`; lossy, so none unless asked for.
pub var weights_file: ?[]const u8 = null;

/// The `fast` profile's settings, the bench knobs of the fastest configuration measured on an M5 Pro:
/// PERMALLOY_TILE=attn_qkv_gate,attn_q.,output.weight PERMALLOY_TILE_MIN=3
/// PERMALLOY_MX=auto PERMALLOY_ROWS=8 PERMALLOY_CHAIN=0.65 PERMALLOY_LEAST=0.3 PERMALLOY_GPU_CHAIN=1 PERMALLOY_SCREEN=2048
/// PERMALLOY_HEAD_SCREEN=32.
pub const speed_profile = struct {
    pub const tile = "attn_qkv_gate,attn_q.,output.weight";
    pub const tile_min: usize = 3;
    /// Weights packed at load for the matrix units (`Model.mxTakes`): ahead of `tile`, which stays for the wide rounds
    /// and for a system whose Metal does not read them.
    pub const mx = "auto";
    /// On an M5 Pro the seventh and eighth row, by a replay of logged runs of drafts under this stop rule: about 4% more
    /// tokens a second in tool conversations, 2% in code; prose seldom gets that far.
    pub const rows: u8 = 8;
    pub const chain: f32 = 0.65;
    /// A drawn draft gets no row in the forward when the chance that the drafts before it come, times the head's best
    /// chance for it, is under this (`Pick.least`).
    pub const least: f32 = 0.3;
    /// Drawn drafts are drawn on the GPU, the head's passes behind one another with no wait of the host between
    /// (`Model.draftChain`). The draws follow the same distribution; a seed gives other tokens than the host's draws.
    pub const gpu_chain = true;
    /// The output head in two stages (`Screen`): every id at 2 bits, then this many again off the file's own rows. 0.45 to
    /// 0.49 ms a forward less than the head at q4_1, and nearer to the file's: over 700 rows of a story the mean KL from
    /// the file's head was 2.4e-4 and no best token changed; the head at q4_1 stood 5.9e-3 and 20 best tokens off.
    pub const screen: usize = 2048;
    /// The MTP head's shortlist off the same copy, then this many places again (`HeadScreen`): 0.05 ms a pass less, and
    /// the draw reads these alone. A draft stands as often: on held-out drafts 24 to 256 places all gave what the
    /// whole shortlist does, 0.668 at lenient checking.
    pub const head_keep: usize = 32;
    /// With `accept` under 1, lenient acceptance stops at a repeat this long (`sample.share`); 0: it never stops. A draft that goes on with
    /// a repeat of the text of this many tokens or more is held to all of q, so the repeat comes as often as the
    /// model itself gives it and no more. Held to half of q, a thought that had begun to repeat itself went on to
    /// the next copy about twice as often (measured on a prompt whose thoughts tend to repeat).
    pub const repeat_run: usize = 16;
    /// Drafts from the text where it repeats, in place of the head's (`Model.copy_rows`).
    pub const copy_rows = true;
    /// How far back such a draft's source may lie, in tokens: the whole conversation (an edit quotes a file read
    /// long before). Outside `fast`: `default_copy_window`.
    pub const copy_window: usize = 1 << 20;
    /// The MTP head's shortlist: the ids below `draft_below` and the conversation's own beyond (`Model.draft_seen`).
    pub const draft_below: usize = 32768;
    pub const draft_seen: usize = 2048;
    /// The head drafts over every id after more than this many ids new to the conversation in 64 tokens
    /// (`Model.seen_far`). With 2, the bar of the shortlist without the conversation's ids, 8-14% of the head's
    /// passes in three long tool-calling conversations and 30-52% in short new ones ran over every id, at 3 to 4
    /// times the time of a pass over the shortlist; with 8, 0-2% in the short new ones. The shortlist alone misses
    /// 1-3% of the head's drafts there and under 0.5% in the long conversations (PERMALLOY_TIMING shortlists).
    pub const seen_far: usize = 8;
    /// The most rows of a wide copy round (`Model.wide`): 0, none. How wide a round is comes from how far apart the
    /// copy's breaks lie (`Slot.wideOut`). Files given back with one name changed (120 to 150 lines, 6 of them, sampled
    /// at temperature 1) ran at 561 tokens a second with 256 against 465 with 64; a file with a change every ten lines
    /// or so at 366 against 346, and with 512 no faster. 256 rows of logits take 243 MB, 64 take 61.
    pub const wide: usize = 256;
    /// Wide rounds (1), and short chunks too (2), multiply the dense weights as `mx` packed them, with no pass that
    /// decodes them to memory first (`Builder.wideOf`). 0, not at all: it was never timed.
    pub const wide_packed: u8 = 0;
    /// The MTP head trained for this pack, where its file stands beside the pack (`Model.trainedHead`).
    pub const head_file = true;
    /// The trunk's expert banks laid out for the matrix units in place of the file's (`Model.packBanks`), the values as they
    /// are.
    pub const bank_one = true;
};

/// `Model.room_step`: 8,192 tokens are 0.25 GB of Qwen4 35B-A3B's histories.
pub const default_room_step: usize = 8192;

/// How far back, in tokens, the source of a copied draft may lie, outside the `fast` profile (PERMALLOY_COPY_WINDOW).
pub const default_copy_window: usize = 8192;

/// Both profiles: the end of a forward is polled (`Model.wake`), and the GPU kept busy until the next command buffer
/// comes (`Model.awake`, in rounds of kernels/keep_awake.metal): 0.09 and 0.10 ms a step less on an M5 Pro, of 14.1.
/// The latter only where it was timed (matrix units and 20 cores), or with PERMALLOY_AWAKE set: the rounds' time is the
/// GPU's own. No output effect.
const wake_default = true;
const awake_default: u32 = 30_000;

/// The `exact` profile's settings. Every weight keeps the file's precision, no activation of a reply's forwards goes in as a
/// single half, every draft is held to the exact rule: what is left is the order in which floats are added. A row's sums
/// do not depend on the rows beside it, so a greedy reply is the same with drafts and without.
pub const exact_profile = struct {
    /// The weights packed for the matrix units, in forwards of every row count: one that ran packed from 2 rows on alone
    /// (`speed_profile.mx`) would give a row other last bits with a draft than without.
    pub const mx = "attn_qkv_gate,shexp,ssm_out,attn_q.,attn_output,output.weight,hc_,eh_proj";
    /// As `speed_profile.bank_one`; the matrix units multiply in forwards of every row count (`Kernels.mxBank`).
    pub const bank_one = true;
    /// The copy of the output head at 2 bits serves the drafts alone (`speed_profile.head_keep`); the reply's logits are all the
    /// file's head's.
    pub const head_keep: usize = speed_profile.head_keep;
    pub const rows: u8 = 8;
    /// Where the banks run packed a row more is cheap (about 1 ms of 11), and runs of drafts are cut as in `fast`.
    pub const chain: f32 = 0.65;
    pub const least: f32 = 0.3;
    /// Where they do not (M1 to M4, macOS 26, a pack of other types) a row more takes 4 ms or was never timed: one draft of the
    /// head a forward, or this many rows of copied ones (`Model.copy_max`).
    pub const copy_max: usize = 6;
};

/// PERMALLOY_ROWS_ADAPT (`Model.rows_adapt`).
pub const RowsAdapt = enum { off, always, greedy };

/// An PERMALLOY_* knob of the bench build (`os.setting`); null in the product build.
pub fn knob(comptime name: [:0]const u8) ?[*:0]const u8 {
    if (!bench) return null;
    if (Trial.active) |set| for (set) |s| if (std.mem.eql(u8, s.name, name)) return s.value.ptr;
    return os.setting(name);
}

/// The settings that `--profile` and the bench build's knobs decide at load. The profile's values come first; in the
/// bench build a knob that is set replaces the profile's value, so `--profile fast` with a knob measures the profile
/// with that one setting changed. PERMALLOY_ROWS replaces the whole list of row counts. PERMALLOY_COPY can only turn
/// copied drafts on. The product build reads no knob: the profile alone decides.
pub const Tuning = struct {
    /// Null: the model's default shortlist (`draft_below_default`).
    draft_below: ?usize = null,
    draft_seen: usize = 0,
    seen_far: usize = short_far,
    chain: f32 = 0,
    least: f32 = 0,
    gpu_chain: bool = false,
    copy_rows: bool = false,
    copy_window: usize = default_copy_window,
    force_rows: [8]u8 = @splat(0),
    force_count: usize = 0,
    tile: ?[]const u8 = null,
    tile_min: usize = 1,
    mx: ?[]const u8 = null,
    wide: usize = 0,
    repack: ?[]const u8 = null,
    screen: usize = 0,
    /// The two stages are for the draft head alone, with no `screen`.
    screen_drafts: bool = false,
    wake: bool = wake_default,
    awake: u32 = awake_default,
    head_keep: usize = 0,
    copy_max: usize = 0,
    head_file: bool = false,
    bank_one: bool = false,

    /// `banks`: the expert banks run packed, as far as is known.
    pub fn resolve(banks: bool) Tuning {
        var t: Tuning = .{};
        if (!fast()) {
            t.mx = exact_profile.mx;
            t.bank_one = exact_profile.bank_one;
            if (!banks) t.copy_max = exact_profile.copy_max else {
                t.force_rows[0] = exact_profile.rows;
                t.force_count = 1;
                t.chain = exact_profile.chain;
                t.least = exact_profile.least;
                t.gpu_chain = speed_profile.gpu_chain;
                t.head_keep = exact_profile.head_keep;
                t.screen_drafts = true;
                t.draft_below = speed_profile.draft_below;
                t.draft_seen = speed_profile.draft_seen;
                t.seen_far = speed_profile.seen_far;
                t.copy_rows = speed_profile.copy_rows;
                t.copy_window = speed_profile.copy_window;
            }
        }
        if (fast()) {
            t.draft_below = speed_profile.draft_below;
            t.draft_seen = speed_profile.draft_seen;
            t.seen_far = speed_profile.seen_far;
            t.chain = speed_profile.chain;
            t.least = speed_profile.least;
            t.gpu_chain = speed_profile.gpu_chain;
            t.screen = speed_profile.screen;
            t.head_keep = speed_profile.head_keep;
            t.copy_rows = speed_profile.copy_rows;
            t.copy_window = speed_profile.copy_window;
            t.force_rows[0] = speed_profile.rows;
            t.force_count = 1;
            t.tile = speed_profile.tile;
            t.tile_min = speed_profile.tile_min;
            t.mx = speed_profile.mx;
            t.wide = speed_profile.wide;
            t.head_file = speed_profile.head_file;
            t.bank_one = speed_profile.bank_one;
        }
        if (knob("PERMALLOY_DRAFT_SHORT")) |v| t.draft_below = std.fmt.parseInt(usize, std.mem.span(v), 10) catch null;
        if (knob("PERMALLOY_DRAFT_SEEN")) |v| t.draft_seen = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        if (knob("PERMALLOY_SEEN_FAR")) |v| t.seen_far = std.fmt.parseInt(usize, std.mem.span(v), 10) catch short_far;
        if (knob("PERMALLOY_CHAIN")) |v| t.chain = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0;
        if (knob("PERMALLOY_LEAST")) |v| t.least = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0;
        if (knob("PERMALLOY_GPU_CHAIN")) |v| t.gpu_chain = v[0] != '0';
        if (knob("PERMALLOY_COPY") != null) t.copy_rows = true;
        if (knob("PERMALLOY_COPY_WINDOW")) |v| t.copy_window = std.fmt.parseInt(usize, std.mem.span(v), 10) catch t.copy_window;
        if (knob("PERMALLOY_ROWS")) |v| {
            t.force_rows = @splat(0);
            t.force_count = 0;
            var it = std.mem.tokenizeScalar(u8, std.mem.span(v), ',');
            while (it.next()) |r| {
                if (t.force_count == t.force_rows.len) break;
                t.force_rows[t.force_count] = std.fmt.parseInt(u8, r, 10) catch 1;
                t.force_count += 1;
            }
        }
        if (knob("PERMALLOY_TILE")) |v| t.tile = std.mem.span(v);
        if (knob("PERMALLOY_TILE_MIN")) |v| t.tile_min = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1;
        if (knob("PERMALLOY_MX")) |v| t.mx = std.mem.span(v);
        if (knob("PERMALLOY_WIDE")) |v| t.wide = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        if (knob("PERMALLOY_REPACK")) |v| t.repack = std.mem.span(v);
        if (knob("PERMALLOY_BANK_ONE")) |v| t.bank_one = v[0] != '0';
        if (knob("PERMALLOY_WAKE")) |v| t.wake = v[0] != '0';
        if (knob("PERMALLOY_AWAKE")) |v| t.awake = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0;
        if (knob("PERMALLOY_SCREEN")) |v| t.screen = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        if (knob("PERMALLOY_HEAD_SCREEN")) |v| t.head_keep = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        if (knob("PERMALLOY_COPY_MAX")) |v| t.copy_max = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        return t;
    }
};

/// PERMALLOY_AB_ROWS (bench): a row of logits further than this from the plain forward's, as KL, gets a line of its own. The mean
/// over some thousand rows is mostly that of a few, in which one or the other forward's sums picked another expert.
const ab_far = 1e-6;

/// PERMALLOY_AB (bench): each decode forward also runs under other settings, from the same state on the same tokens, before
/// it runs for real: "PERMALLOY_A=1 PERMALLOY_B=x;PERMALLOY_C=2" is two variants, of two settings and of one. A variant's
/// settings are the knobs its programs are built and run under; those only read at load stay as loaded. The report has
/// each variant's GPU time against the plain forward's by rows, over pairs of the same forward, and how many rows of
/// logits differ from the plain ones in any bit. PERMALLOY_AB_CHUNK=1: a prompt's chunk forwards too, compared by their
/// last row's logits and reported by size, each power of two and the sizes from the one before it together.
pub const Trial = struct {
    pub const Setting = struct { name: []const u8, value: [:0]const u8 };
    /// The settings of the variant being built or run, ahead of the environment's (`knob`).
    var active: ?[]const Setting = null;
    const Sample = struct { rows: usize, variant: usize, base: f64, ms: f64, base_wall: f64, wall: f64 };

    variants: []const []const Setting,
    programs: [][Program.count]?[]const Step,
    /// The recurrent state the forward started from.
    from: ?Recurrent = null,
    from_base: ?Recurrent = null,
    from_log: ?Buf = null,
    from_whole: ?Recurrent = null,
    plain: []f32 = &.{},
    /// The variants' logits, `max_rows` rows each: compared once all have run, for the GPU not to idle ahead of one.
    got: []f32 = &.{},
    samples: std.ArrayList(Sample) = .empty,
    /// Pairs left out: a buffer of one of the two forwards had no GPU stamps.
    lost: usize = 0,
    /// Rows of logits compared, and those not the same bits; the widest gap; the sum of the rows' KL from the plain
    /// forward's distribution, and the rows whose best token is another one.
    compared: []u64,
    differ: []u64,
    gap: []f32,
    kl: []f64,
    flips: []u64,
    /// For each of `chains`: the rows whose candidates after the sampler's stages are not the plain forward's, and the
    /// sum of the total variation distance between what is then drawn from.
    sets: [][chains.len]u64,
    apart: [][chains.len]f64,
    turn: usize = 0,
    /// The running reply's sampler: rows are compared as its bans and its presence and frequency penalties leave them.
    like: ?*const sample.Sampler = null,

    /// `row`, the one behind the tokens `before` and then `ids`, as the reply's sampler reads it.
    fn adjusted(t: *const Trial, row: []f32, before: []const u32, ids: []const u32) void {
        const s = t.like orelse return;
        const p = s.penalty;
        const own = sample.textTail(ids, p.last_n);
        const older = sample.textTail(before, p.last_n - own.n);
        const parts = [_][]const u32{ before[older.at..], ids[own.at..] };
        for (parts, 0..) |part, k| for (part, 0..) |id, i| if (!isImage(id)) {
            const again = std.mem.findScalar(u32, part[0..i], id) != null or (k == 1 and std.mem.findScalar(u32, parts[0], id) != null);
            row[id] -= p.frequency + if (again) 0 else p.presence;
        };
        for (s.bias) |b| row[b.id] += b.by;
    }

    /// The sampler of the measurements, in the order its clients send and in permalloy's own.
    const chains = [_][]const sample.Stage{ &.{ .top_p, .top_k, .temperature }, &sample.default_order };

    /// Whether both rows keep the same tokens under `order`, and how far apart the distributions over them are.
    fn drawn(a: []const f32, b: []const f32, order: []const sample.Stage) struct { same: bool, apart: f64 } {
        const s = sample.Sampler{ .temperature = 1, .top_k = 20, .top_p = 0.95, .rng = .init(0), .order = order };
        var cands: [2][sample.max_cands]Cand = undefined;
        var p: [2][sample.max_cands]f32 = undefined;
        var n: [2]usize = undefined;
        for ([_][]const f32{ a, b }, &cands, &p, &n) |row, *c, *w, *k| {
            var held: usize = 0;
            var mass: f64 = 0;
            const best = row[std.mem.findMax(f32, row)];
            for (row, 0..) |v, id| {
                mass += @exp(@as(f64, v) - best);
                if (held == c.len and v <= c[held - 1].logit) continue;
                if (held < c.len) held += 1;
                var at = held - 1;
                while (at > 0 and c[at - 1].logit < v) : (at -= 1) c[at] = c[at - 1];
                c[at] = .{ .id = @intCast(id), .logit = v };
            }
            k.* = s.dist(c[0..held], best + @as(f32, @floatCast(@log(mass))), w);
        }
        var common: f64 = 0;
        var both: usize = 0;
        for (cands[0][0..n[0]], p[0][0..n[0]]) |x, px| for (cands[1][0..n[1]], p[1][0..n[1]]) |y, py| if (x.id == y.id) {
            both += 1;
            common += @min(px, py);
        };
        return .{ .same = both == n[0] and both == n[1], .apart = @max(0, 1 - common) };
    }

    /// The variants of `text`; an empty part is a variant without settings, the plain forward against itself.
    pub fn parse(gpa: std.mem.Allocator, text: []const u8) ![]const []const Setting {
        var variants: std.ArrayList([]const Setting) = .empty;
        var parts = std.mem.splitScalar(u8, text, ';');
        while (parts.next()) |part| {
            var set: std.ArrayList(Setting) = .empty;
            var words = std.mem.tokenizeScalar(u8, part, ' ');
            while (words.next()) |word| {
                const eq = std.mem.indexOfScalar(u8, word, '=') orelse return error.BadSetting;
                try set.append(gpa, .{ .name = try gpa.dupe(u8, word[0..eq]), .value = try gpa.dupeSentinel(u8, word[eq + 1 ..], 0) });
            }
            try variants.append(gpa, try set.toOwnedSlice(gpa));
        }
        return variants.toOwnedSlice(gpa);
    }

    fn init(gpa: std.mem.Allocator, text: []const u8) !Trial {
        const variants = try parse(gpa, text);
        const t = Trial{
            .variants = variants,
            .programs = try gpa.alloc([Program.count]?[]const Step, variants.len),
            .compared = try gpa.alloc(u64, variants.len),
            .differ = try gpa.alloc(u64, variants.len),
            .gap = try gpa.alloc(f32, variants.len),
            .kl = try gpa.alloc(f64, variants.len),
            .flips = try gpa.alloc(u64, variants.len),
            .sets = try gpa.alloc([chains.len]u64, variants.len),
            .apart = try gpa.alloc([chains.len]f64, variants.len),
        };
        @memset(t.programs, @splat(null));
        @memset(t.compared, 0);
        @memset(t.differ, 0);
        @memset(t.gap, 0);
        @memset(t.kl, 0);
        @memset(t.flips, 0);
        @memset(t.sets, @splat(0));
        @memset(t.apart, @splat(0));
        return t;
    }

    /// The KL of softmax(b) from softmax(a), in nats, and whether their best tokens are the same.
    fn divergence(a: []const f32, b: []const f32) struct { kl: f64, same_best: bool } {
        const ia = std.mem.findMax(f32, a);
        const ib = std.mem.findMax(f32, b);
        var za: f64 = 0;
        var zb: f64 = 0;
        for (a, b) |x, y| {
            za += @exp(@as(f64, x) - a[ia]);
            zb += @exp(@as(f64, y) - b[ib]);
        }
        const shift = (@as(f64, b[ib]) + @log(zb)) - (@as(f64, a[ia]) + @log(za));
        var kl: f64 = 0;
        // A banned id is out of both.
        for (a, b) |x, y| if (!std.math.isNegativeInf(x)) {
            kl += @exp(@as(f64, x) - a[ia]) / za * (@as(f64, x) - y + shift);
        };
        return .{ .kl = kl, .same_best = ia == ib };
    }

    /// Adds a pass of `ms` GPU time, or counts it as lost where its buffers had no stamps.
    fn keep(samples: anytype, gpa: std.mem.Allocator, lost: *usize, ms: ?f64, blank: anytype) !void {
        var s = blank;
        s.ms = ms orelse {
            lost.* += 1;
            return;
        };
        try samples.append(gpa, s);
    }

    /// The plain pass's time for the samples from `from` on, which are lost with it where it had none.
    fn pair(samples: anytype, from: usize, lost: *usize, base: ?f64) void {
        if (base) |ms| {
            for (samples.items[from..]) |*s| s.base = ms;
        } else {
            lost.* += samples.items.len - from;
            samples.shrinkRetainingCapacity(from);
        }
    }

    /// The mean of the middle 80% of `x` (sorted in place) and its standard error.
    fn middle(x: []f64) [2]f64 {
        std.mem.sort(f64, x, {}, std.sort.asc(f64));
        const cut = x.len / 10;
        const mid = x[cut .. x.len - cut];
        var sum: f64 = 0;
        for (mid) |v| sum += v;
        const n: f64 = @floatFromInt(mid.len);
        const mean = sum / n;
        var sq: f64 = 0;
        for (mid) |v| sq += (v - mean) * (v - mean);
        return .{ mean, @sqrt(sq / n / n) };
    }

    /// Every forward since the load, by variant and rows.
    fn report(t: *Trial, gpa: std.mem.Allocator) !void {
        if (t.lost > 0) std.debug.print("ab: {d} pairs left out, without GPU stamps\n", .{t.lost});
        for (t.variants, 0..) |set, v| {
            std.debug.print("ab {d}:", .{v + 1});
            for (set) |s| std.debug.print(" {s}={s}", .{ s.name, s.value });
            std.debug.print(" | logits rows {d}, not the same {d}, gap {d:.5}, mean KL {e:.2}, other best {d}\n", .{ t.compared[v], t.differ[v], t.gap[v], t.kl[v] / @as(f64, @floatFromInt(@max(1, t.compared[v]))), t.flips[v] });
            for (chains, t.sets[v], t.apart[v]) |order, sets, apart| {
                std.debug.print("ab {d}: at top_p 0.95, top_k 20, temperature 1, in the order", .{v + 1});
                for (order) |stage| std.debug.print(" {s}", .{@tagName(stage)});
                std.debug.print(": rows with other candidates {d}, mean distance of the draws {e:.2}\n", .{ sets, apart / @as(f64, @floatFromInt(@max(1, t.compared[v]))) });
            }
            var rows: usize = 0;
            while (rows < max_chunk_rows) {
                rows = if (rows < slots) rows + 1 else rows * 2;
                const above = if (rows <= slots) rows - 1 else rows / 2;
                var base: std.ArrayList(f64) = .empty;
                defer base.deinit(gpa);
                var diff: std.ArrayList(f64) = .empty;
                defer diff.deinit(gpa);
                var wall: std.ArrayList(f64) = .empty;
                defer wall.deinit(gpa);
                for (t.samples.items) |s| if (s.variant == v and s.rows > above and s.rows <= rows) {
                    try base.append(gpa, s.base);
                    try diff.append(gpa, s.ms - s.base);
                    try wall.append(gpa, s.wall - s.base_wall);
                };
                if (base.items.len < @as(usize, if (rows > slots) 3 else 5)) continue;
                const b = middle(base.items);
                const d = middle(diff.items);
                const w = middle(wall.items);
                std.debug.print("ab {d}: rows {d} n {d}: gpu ms {d:.3} -> {d:.3}: {d:.3} (se {d:.3}, {d:.2}%) wall {d:.3} (se {d:.3})\n", .{ v + 1, rows, base.items.len, b[0], b[0] + d[0], d[0], d[1], 100 * d[0] / b[0], w[0], w[1] });
            }
        }
    }
};

/// PERMALLOY_STEP_AB (bench): the settings of a reply change every `block` steps, at random among none and the variants (as
/// PERMALLOY_AB's), and the steps' whole times are compared by rows: from the end of a decode forward to the end of the
/// next, with the sampling, the drafts and every wait between. For settings read while a forward runs; the programs
/// stay. It shows what PERMALLOY_AB, which times forwards alone, cannot: the time between them.
pub const StepTrial = struct {
    const block = 8;
    const Sample = struct { variant: usize, rows: usize, ms: f64 };

    variants: []const []const Trial.Setting,
    samples: std.ArrayList(Sample) = .empty,
    prng: std.Random.DefaultPrng = .init(5),
    /// What the steps run under now (0: no setting), and how many have.
    now: usize = 0,
    steps: usize = 0,
    last: f64 = 0,

    /// The end of a decode forward of `rows` rows, at `at` ms; 0 rows: of another forward.
    fn mark(t: *StepTrial, gpa: std.mem.Allocator, rows: usize, at: f64) !void {
        // The first step of a block began under the settings before; a long one has a request's end in it.
        if (rows != 0 and t.steps > 0 and at - t.last < 40) try t.samples.append(gpa, .{ .variant = t.now, .rows = rows, .ms = at - t.last });
        t.last = at;
        t.steps += 1;
        if (t.steps <= block) return;
        t.steps = 0;
        t.now = t.prng.random().uintLessThan(usize, t.variants.len + 1);
        Trial.active = if (t.now == 0) null else t.variants[t.now - 1];
    }

    /// The difference from the steps without a setting, over the row counts that have both, each by its steps.
    fn report(t: *StepTrial, gpa: std.mem.Allocator) !void {
        for (t.variants, 1..) |set, v| {
            var diff: f64 = 0;
            var square: f64 = 0;
            var weight: f64 = 0;
            var base: f64 = 0;
            for (1..slots + 1) |rows| {
                var lists: [2]std.ArrayList(f64) = @splat(.empty);
                defer for (&lists) |*l| l.deinit(gpa);
                for (t.samples.items) |s| if (s.rows == rows and (s.variant == 0 or s.variant == v)) try lists[@intFromBool(s.variant != 0)].append(gpa, s.ms);
                if (lists[0].items.len < 5 or lists[1].items.len < 5) continue;
                const a = Trial.middle(lists[0].items);
                const b = Trial.middle(lists[1].items);
                const w: f64 = @floatFromInt(lists[1].items.len);
                diff += w * (b[0] - a[0]);
                base += w * a[0];
                square += w * w * (a[1] * a[1] + b[1] * b[1]);
                weight += w;
            }
            std.debug.print("step ab {d}:", .{v});
            for (set) |s| std.debug.print(" {s}={s}", .{ s.name, s.value });
            if (weight == 0) std.debug.print(" | too few steps\n", .{}) else std.debug.print(" | {d:.0} steps, ms a step {d:.3}: {d:.3} (se {d:.3})\n", .{ weight, base / weight, diff / weight, @sqrt(square) / weight });
        }
    }
};

/// PERMALLOY_HEAD_AB (bench): the first pass of each run of drafts (`Model.draftChain`) also runs plain and under other
/// settings (as PERMALLOY_AB's), in a random order, once the run is made. The trunk's next forward then says what each
/// pass's draft was worth: the chance that a draft drawn from its distribution stands. Both sides are cut as a request
/// with top_p 0.95, top_k 20 and temperature 1 cuts them.
pub const HeadTrial = struct {
    const top_k = 20;
    const top_p = 0.95;
    /// What a sampler leaves of a row, best first.
    const Dist = struct {
        n: usize = 0,
        ids: [top_k]u32 = undefined,
        p: [top_k]f64 = undefined,

        /// The chance that a draft drawn from `q` stands against `p`: held to `share` of q (1: exact sampling).
        fn stands(q: *const Dist, p: *const Dist, share: f64) f64 {
            var sum: f64 = 0;
            for (q.ids[0..q.n], q.p[0..q.n]) |id, qi| for (p.ids[0..p.n], p.p[0..p.n]) |other, pi| {
                if (id == other) sum += @min(qi, pi / share);
            };
            return sum;
        }
    };
    const Sample = struct { variant: usize, base: f64, ms: f64 };

    variants: []const []const Trial.Setting,
    programs: [][Program.count]?[]const Step,
    samples: std.ArrayList(Sample) = .empty,
    /// As `Trial.lost`.
    lost: usize = 0,
    /// The passes just run, the plain one first; `waits`: the trunk has not run since.
    dists: []Dist,
    waits: bool = false,
    turn: usize = 0,
    /// Of each pass against the trunk: the chance that its draft stands under exact and under lenient (0.5) checking, and
    /// that less the plain pass's.
    stood: [2][]std.ArrayList(f64),

    fn init(gpa: std.mem.Allocator, text: []const u8) !HeadTrial {
        const variants = try Trial.parse(gpa, text);
        const t = HeadTrial{
            .variants = variants,
            .programs = try gpa.alloc([Program.count]?[]const Step, variants.len),
            .dists = try gpa.alloc(Dist, variants.len + 1),
            .stood = .{ try gpa.alloc(std.ArrayList(f64), variants.len + 1), try gpa.alloc(std.ArrayList(f64), variants.len + 1) },
        };
        @memset(t.programs, @splat(null));
        for (t.stood) |lists| @memset(lists, .empty);
        return t;
    }

    /// What top_p, top_k and temperature 1 leave of `row`; `id(context, place)` names a place. `whole`: top_p takes its
    /// share of the row's mass, as the trunk's sampler does, else of the `top_k` best's, as `draft_pick` does.
    fn cut(row: []const f32, context: anytype, comptime id: anytype, whole: bool) Dist {
        var places: [top_k]usize = undefined;
        var n: usize = 0;
        for (row, 0..) |v, i| {
            if (n == top_k and !(v > row[places[n - 1]])) continue;
            var at = if (n < top_k) n else n - 1;
            while (at > 0 and row[places[at - 1]] < v) : (at -= 1) places[at] = places[at - 1];
            places[at] = i;
            if (n < top_k) n += 1;
        }
        const top: f64 = row[places[0]];
        var total: f64 = 0;
        if (whole) {
            for (row) |v| total += @exp(v - top);
        } else for (places[0..n]) |i| {
            total += @exp(row[i] - top);
        }
        var d = Dist{};
        var mass: f64 = 0;
        while (d.n < n and mass < top_p * total) : (d.n += 1) {
            d.ids[d.n] = id(context, places[d.n]);
            d.p[d.n] = @exp(row[places[d.n]] - top);
            mass += d.p[d.n];
        }
        for (d.p[0..d.n]) |*v| v.* /= mass;
        return d;
    }

    fn sameId(_: void, i: usize) u32 {
        return @intCast(i);
    }

    /// The trunk's row for the token the passes ran behind.
    fn settle(t: *HeadTrial, gpa: std.mem.Allocator, row: []const f32) !void {
        t.waits = false;
        const p = cut(row, {}, sameId, true);
        for (t.stood, [_]f64{ 1, 0.5 }) |lists, share| {
            const plain = t.dists[0].stands(&p, share);
            for (lists, t.dists, 0..) |*list, *q, v| try list.append(gpa, q.stands(&p, share) - if (v == 0) 0 else plain);
        }
    }

    fn mean(x: []const f64) [2]f64 {
        const n: f64 = @floatFromInt(x.len);
        var sum: f64 = 0;
        for (x) |v| sum += v;
        var sq: f64 = 0;
        for (x) |v| sq += (v - sum / n) * (v - sum / n);
        return .{ sum / n, @sqrt(sq) / n };
    }

    /// Every pass since the load, by variant.
    fn report(t: *HeadTrial, gpa: std.mem.Allocator) !void {
        const n = t.stood[0][0].items.len;
        if (n < 5) return;
        if (t.lost > 0) std.debug.print("headab: {d} pairs left out, without GPU stamps\n", .{t.lost});
        std.debug.print("headab 0: {d} passes, a draft stands {d:.4} exact, {d:.4} lenient\n", .{ n, mean(t.stood[0][0].items)[0], mean(t.stood[1][0].items)[0] });
        for (t.variants, 0..) |set, v| {
            var base: std.ArrayList(f64) = .empty;
            defer base.deinit(gpa);
            var diff: std.ArrayList(f64) = .empty;
            defer diff.deinit(gpa);
            for (t.samples.items) |s| if (s.variant == v) {
                try base.append(gpa, s.base);
                try diff.append(gpa, s.ms - s.base);
            };
            const b = Trial.middle(base.items);
            const d = Trial.middle(diff.items);
            const e = mean(t.stood[0][v + 1].items);
            const l = mean(t.stood[1][v + 1].items);
            std.debug.print("headab {d}:", .{v + 1});
            for (set) |s| std.debug.print(" {s}={s}", .{ s.name, s.value });
            std.debug.print(" | gpu ms {d:.4} {d:.4} (se {d:.4}) | stands exact {d:.4} (se {d:.4}) lenient {d:.4} (se {d:.4})\n", .{ b[0], d[0], d[1], e[0], e[1], l[0], l[1] });
        }
    }
};

const Buf = metal.Buffer;
/// The most candidates a draft reads (sample.max_cands, which imports this file).
const sample_cands = 64;
const Macro = kernels.Macro;

/// Tokens one forward takes: of the row family (a matvec's rows), and of the chunk family.
pub const max_rows = kernels.MATVEC_MAX_ROWS;
/// Tokens the chunk family's GatedDeltaNet recurrence takes at a time (kernels/gdn_scan.metal): where it can leave
/// its state.
pub const gdn_block = 64;
/// PERMALLOY_GDN_LAZY: the rows of GatedDeltaNet updates a state's log holds, and from how many waiting ones a forward puts
/// them into the base: up to `gdn_log_flush` - 1 and a forward's rows wait, and the next forward's rows join them.
pub const gdn_log = 24;
pub const gdn_log_flush = 8;
comptime {
    std.debug.assert(gdn_log >= gdn_log_flush - 1 + 2 * max_rows);
}
/// Most rows a chunk forward can take: kernels/model.h's MAX_ROWS, which sizes `Ctl`. A Mac with little memory runs
/// shorter chunks (`Model.chunk_rows`).
pub const max_chunk_rows = 8192;
/// Shortest chunk worth running, and the step the length is rounded down by.
const min_chunk_rows = 512;
/// Chunks up to this long run `chunk_small` (qgemm without matrix units; split-K NAX GEMM on matrix units).
const small_chunk_rows = 256;
/// The rest of a prompt that forwards of up to `slots` rows read sooner than a chunk forward does on matrix units, whose
/// time hardly depends on its rows while they are few: on an M5 Pro 32 rows take 82 ms so and 79 in a chunk, fewer are
/// faster so (docs/TUNING.md, PERMALLOY_READ_ROWS).
const short_read = 24;
const nax_small_chunk_rows = 768;
const chunk_step = 256;
/// Bytes of scratch a chunk row takes at the longest default context (`Model.scratchBytes`, which a test holds this to),
/// and the share of the GPU's working set the load aims to stay under: past it the machine swaps.
const scratch_row_bytes = 682 << 10;
/// What the fit reserves for a chunk row unless PERMALLOY_FIT_WHOLE is set: too little, but with the whole scratch counted a
/// chunk gets fewer rows, and what that does to the reading of a prompt is not measured.
const fit_row_bytes = 585 << 10;
pub const working_set_share = 0.8;
/// The context when none is asked for, at most: less where the memory left holds less (`Fit`).
pub const default_ctx = 131072;
/// Chunk rows a context chosen for the memory leaves room for, and the shortest such context.
pub const fit_chunk_rows = 1024;
const min_ctx = 4096;
/// The longest context that can be asked for: a bound on the arithmetic, far past what the model was made for.
pub const most_ctx = 1 << 20;

/// What else holds GPU memory once a model has loaded: the conversations its caller keeps (a `State` each) and the
/// caller's own buffers (the vision tower's). The context, when none is asked for, and the chunk are fitted to it.
/// `warm_table`: sweep the n-gram table into the file cache after the load, where it fits (`Model.tableFits`); else, and
/// under `--no-warm`, it is read as rows are needed.
pub const Fit = struct { conversations: usize = 1, extra: usize = 0, warm_table: bool = true };
/// The most copies of the recurrent state a conversation holds (kernels/model.h `cur`): a forward of up to this many
/// rows can be cut back to any of them, which is how drafted tokens are checked. A machine holds as many as `Model.slots`
/// says: the copies are tens of megabytes each, a conversation's, so a small machine holds fewer.
pub const slots = 8;
/// The most rows a wide copy round reads out, its token and its drafts (`Model.wide`): what `state.Slot` holds room for.
pub const max_wide = 512;
/// The rows of a decode forward under `Policy.fixed`: the token and one draft. At 7K, 23K and 52K tokens this was at
/// or above no drafting on every kind measured (prose, a tool call, non-English text with and without thinking), where the
/// stepwise rule fell below the best fixed count or below no drafting on some.
pub const default_draft_rows = 2;

/// How a decode step chooses its draft count.
pub const Policy = enum {
    /// Always `Model.draft_rows` rows: one draft a step (with 2), from the MTP head, or copied from the text where
    /// that makes more tokens a millisecond. The product build's only policy.
    fixed,
    /// Bench only: drafts one at a time while one more pays, by measured times and calibrated chances
    /// (`state.Slot.draftStepwise`).
    stepwise,
};
/// The rows of activations a `dense_tile` multiply takes (kernels/dense_tile.metal).
const tile_rows = 8;
/// The copies a machine holds when its memory is small.
const few_slots = 4;
/// The most threadgroups sharing a KV head's keys in `attn_decode`.
const attn_splits_max = 64;
/// `qsa_score`: simdgroups of a threadgroup, and blocks a simdgroup scores in turn (a threadgroup takes 32 of them).
const qsa_score_sgs = 8;
const qsa_score_blocks = 4;
/// The memory a machine needs to hold all `slots`: its GPU working set.
const slots_memory = 20 << 30;
const rope_pairs = 32;
/// Logits per `logit_stats` chunk.
const chunk = 512;
/// Logits `top` compares to the list's floor at once.
const scan_lanes = 16;
/// The most n-gram hash heads a model may have.
const max_heads = 64;
/// Threads of the kernels that reduce a whole vector in one threadgroup.
const wide = 1024;
/// Steps of a forward committed on their own, first: the GPU runs them while the CPU encodes the rest, which takes
/// about as long (32 to 48 measured best on an M5 Ultra, 0.25 ms a decode step less). PERMALLOY_EARLY (bench) sets it.
const default_early_steps = 32;
/// PERMALLOY_MIDDLE: the steps after those that go to the GPU as a third command buffer, 0: none. Without it the GPU runs out
/// of work: the steps ahead of the n-gram rows' take it some 0.3 ms, and the rest is one buffer that takes as long to encode.
/// The runs with PERMALLOY_TIMING on an M5 Pro show it idle there for 0.07 to 0.19 ms a forward (`between`). Not measured yet.
const default_middle_steps = 0;
/// PERMALLOY_ASIDE: the order of a decode forward's last steps. Not measured yet.
const aside_default = false;
/// The last steps of a forward whose end is polled (`Model.wakes`), in a command buffer of their own: about a
/// millisecond.
const polled_steps = 48;

/// Where a token is for rope, on the three axes its frequencies take by turns: time, height, width. A text token is
/// at one place on all three, one past everything before it; an image's tokens share a time and spread over the
/// image's grid from there.
pub const Pos = [3]u32;

/// PERMALLOY_TIMING: where the time of a request goes, by kind of forward (0 decode trunk, 1 prefill chunk, 2 MTP head),
/// and per reply token (`Run.next`). Printed and reset after each request.
pub const Clock = struct {
    /// The kinds of forward the counters are kept by (`kind`).
    const names = [_][]const u8{ "decode", "prefill", "mtp-head", "wide" };
    on: bool = false,
    forwards: [4]u64 = @splat(0),
    /// Forwards in none of the numbers by kind but the time ahead of the encoding: a buffer had no GPU stamps.
    unstamped: [4]u64 = @splat(0),
    rows: [4]u64 = @splat(0),
    prep_ns: [4]u64 = @splat(0),
    ngrams_ns: [4]u64 = @splat(0),
    embd_ns: [4]u64 = @splat(0),
    encode_ns: [4]u64 = @splat(0),
    wait_ns: [4]u64 = @splat(0),
    gpu_ns: [4]u64 = @splat(0),
    run_ns: [4]u64 = @splat(0),
    cmdbufs: [4]u64 = @splat(0),
    dispatches: [4]u64 = @splat(0),
    /// Barriers: dispatches that wait for all before them in their command buffer.
    barriers: [4]u64 = @splat(0),
    blits: u64 = 0,
    top_ns: u64 = 0,
    tops: u64 = 0,
    draft_ns: u64 = 0,
    drafts: u64 = 0,
    step_ns: u64 = 0,
    pick_ns: u64 = 0,
    next_ns: u64 = 0,
    tokens: u64 = 0,
    /// Head drafts, made and come, whose token a candidate shortlist of the head's output would miss (`shortlists`).
    short_made: [shortlists.len]u64 = @splat(0),
    short_came: [shortlists.len]u64 = @splat(0),
    made: u64 = 0,
    came: u64 = 0,
    short_drafts: u64 = 0,
    /// The passes of runs of drafts the GPU makes (`Model.draftChain`) and their GPU time, by the pass's place.
    links: [slots - 1]u64 = @splat(0),
    link_ns: [slots - 1]u64 = @splat(0),
    /// Where a forward's wait goes, by kind: from the first buffer's commit to the GPU starting it (`sched`), the
    /// driver's part of that (kernelStartTime to GPUStartTime, `driver`), the GPU idle between the two buffers
    /// (`between`), and from the GPU's end to this thread running again (`wake`). Forwards whose wait beat their
    /// GPU time by over 1 ms, and the most it did.
    sched_ns: [4]u64 = @splat(0),
    driver_ns: [4]u64 = @splat(0),
    between_ns: [4]u64 = @splat(0),
    wake_ns: [4]u64 = @splat(0),
    slow: [4]u64 = @splat(0),
    worst_ns: [4]u64 = @splat(0),
    /// Decode forwards by their rows (index: rows - 1): how many, their GPU time and their wait.
    by_rows: [slots]u64 = @splat(0),
    by_rows_gpu_ns: [slots]u64 = @splat(0),
    by_rows_wait_ns: [slots]u64 = @splat(0),
    /// Wide copy rounds (`Model.wide`) by their readout rows (`WideStats.bucket`).
    wide: [WideStats.buckets.len]WideStats = @splat(.{}),
    /// Forwards that ran the tokens a wide round left behind its saved state and no drafts: what ends a stretch of
    /// wide rounds where the copy has stopped coming (`state.Slot.next`).
    wide_exits: u64 = 0,
    wide_exit_rows: u64 = 0,
    wide_exit_ns: u64 = 0,
    /// Row-family forwards that ran such tokens ahead of their own (the prefix was short enough).
    wide_settles: u64 = 0,
    wide_settle_rows: u64 = 0,

    fn kind(which: Program) usize {
        return switch (which) {
            .chunk, .chunk_small => 1,
            .wide => 3,
            .draft, .chain, .draft_short, .chain_short => 2,
            else => 0,
        };
    }
};
pub var clock: Clock = .{};

/// PERMALLOY_TIMING: wide copy rounds of a readout width. `rows`: every row the forwards ran (the tokens re-run ahead of
/// the round's own included), `out`: rows read out (the token and its drafts), `stood`: drafts that came, `breaks`:
/// rounds where a draft did not come, `lost`: the rows behind such a draft, read out for nothing, and `again`: the
/// drafts that came before it, which the next forward runs again from the saved state.
pub const WideStats = struct {
    /// Upper bounds of the readout widths a bucket takes.
    pub const buckets = [_]usize{ 16, 32, 48, 64, 96, 128, 256, 384, 512 };
    rounds: u64 = 0,
    rows: u64 = 0,
    out: u64 = 0,
    stood: u64 = 0,
    breaks: u64 = 0,
    lost: u64 = 0,
    again: u64 = 0,
    run_ns: u64 = 0,
    gpu_ns: u64 = 0,
    readout_ns: u64 = 0,
    top_ns: u64 = 0,
    tops: u64 = 0,

    pub fn bucket(out: usize) usize {
        for (buckets, 0..) |b, i| if (out <= b) return i;
        return buckets.len - 1;
    }
};

/// The QoS class a thread asks for with PERMALLOY_QOS=ui (sys/qos.h), once per thread.
const qos_user_interactive: c_uint = 0x21;
threadlocal var qos_set = false;
/// PERMALLOY_STALLS: the system's page-ins, swap-ins and decompressions (host_statistics64, HOST_VM_INFO64) and this
/// process's major faults (getrusage), to tell a stall that waited on memory from one that waited on the GPU.
const Paging = struct {
    pageins: u64 = 0,
    swapins: u64 = 0,
    decompressions: u64 = 0,
    majflt: u64 = 0,

    /// mach/vm_statistics.h `vm_statistics64`, in its order.
    const VmStats = extern struct {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    };
    const host_vm_info64: c_int = 4;
    extern "c" fn mach_host_self() c_uint;
    extern "c" fn host_statistics64(host: c_uint, flavor: c_int, info: *VmStats, count: *c_uint) c_int;

    fn now() Paging {
        var out = Paging{};
        var vm: VmStats = undefined;
        var count: c_uint = @sizeOf(VmStats) / @sizeOf(c_int);
        if (host_statistics64(mach_host_self(), host_vm_info64, &vm, &count) == 0) {
            out.pageins = vm.pageins;
            out.swapins = vm.swapins;
            out.decompressions = vm.decompressions;
        }
        const ru = std.posix.getrusage(std.posix.rusage.SELF);
        out.majflt = @intCast(ru.majflt);
        return out;
    }

    fn since(a: Paging, b: Paging) Paging {
        return .{ .pageins = a.pageins -| b.pageins, .swapins = a.swapins -| b.swapins, .decompressions = a.decompressions -| b.decompressions, .majflt = a.majflt -| b.majflt };
    }
};

extern "c" fn pthread_set_qos_class_self_np(class: c_uint, relative: c_int) c_int;
extern "c" fn pthread_get_qos_class_np(thread: std.c.pthread_t, class: *c_uint, relative: *c_int) c_int;

/// The first special token's id (<|endoftext|>): the specials and the padding rows after it are few.
const special_from = 248044;
/// The MTP head's shortlist by default: ids below this, which hold nearly every draft that comes in English prose,
/// code and tool calls (PERMALLOY_TIMING shortlists: in one measured run, 2 of 430 drafts that came fell outside), plus
/// the specials.
const draft_below_default = 98304;
/// A conversation whose last `short_window` tokens hold more than `short_far` ids between the shortlist and the
/// specials drafts over every id: words of some languages, for one, sit all over the vocabulary's last block (a non-English reply:
/// 15-20% of its tokens; English prose and code: about 1%, which a longer window or a lower bar would trip on).
/// With `Model.draft_seen` the shortlist holds the conversation's own such ids, and the count is of the ones that
/// were new to it.
const short_window = 64;
const short_far = 2;
/// The places `State.far_new` keeps: one more than the most `Model.seen_far` is worth setting to.
const far_news = 17;

/// PERMALLOY_TIMING: shortlists of the MTP head's output measured against the full head: the ids below `below`, the
/// specials, and with `seen` every token of the conversation so far.
pub const Shortlist = struct { below: u32, seen: bool };
pub const shortlists = [_]Shortlist{ .{ .below = 32768, .seen = false }, .{ .below = 65536, .seen = false }, .{ .below = 98304, .seen = false }, .{ .below = 16384, .seen = true }, .{ .below = 32768, .seen = true }, .{ .below = 65536, .seen = true } };

/// Whether shortlist `l` holds `id` when the conversation is `past` then `more`. Specials (ids from 248044) are in
/// every one.
pub fn inShortlist(l: Shortlist, id: u32, past: []const u32, more: []const u32) bool {
    if (id < l.below or id >= 248044) return true;
    if (!l.seen) return false;
    return std.mem.indexOfScalar(u32, past, id) != null or std.mem.indexOfScalar(u32, more, id) != null;
}

/// An image as a prompt holds it: `gh * gw` tokens of id `id`, row by row of its grid, each embedded as its row
/// of `rows` (src/vision.zig makes them).
pub const Image = struct {
    /// The high bit, which no token has, then 31 bits of the SHA-256 of the image's bytes: a prompt with another image
    /// in the same place is another prompt to the prefix cache.
    id: u32,
    /// The whole SHA-256 and the byte count: two pictures whose ids alone agree are not taken for one.
    digest: [32]u8,
    len: usize,
    gh: u32,
    gw: u32,
    rows: []const f32,
    /// The request that last held it.
    used: u64,
};

pub fn isImage(id: u32) bool {
    return id >> 31 != 0;
}

/// A forward's inputs, as kernels/model.h declares them.
pub const Ctl = extern struct {
    pos: u32,
    n: u32,
    keep: u32,
    cur: u32,
    base: u32,
    log_at: u32,
    log_n: u32,
    log_flush: u32,
    ids: [max_chunk_rows]u32,
    cos: [max_chunk_rows][rope_pairs]f32,
    sin: [max_chunk_rows][rope_pairs]f32,
    block_cos: [max_chunk_rows][rope_pairs]f32,
    block_sin: [max_chunk_rows][rope_pairs]f32,
};

/// Refuses, before any GPU work and with a line that says why, a file this engine cannot run: another architecture,
/// a tensor type the kernels do not decode, metadata missing or out of the kernels' range, another tokenizer, or
/// no n-gram table. Gives the model's shape.
pub fn check(file: *const gguf.File) !Hparams {
    const arch = file.getString("general.architecture") orelse "";
    if (!std.mem.eql(u8, arch, "qwen4exp")) {
        std.debug.print("unsupported model: architecture '{f}'; this engine runs Qwen4-35B-A3B ('qwen4exp')\n", .{os.plain(arch)});
        return error.UnsupportedModel;
    }
    if (file.firstUnsupportedTensor()) |name| {
        std.debug.print("unsupported tensor type {d} in {f}\n", .{ @backingInt(file.tensors.get(name).?.ty), os.plain(name) });
        return error.UnsupportedModel;
    }
    const hp = try Hparams.read(file);
    const tok = file.getString("tokenizer.ggml.model") orelse "";
    const pre = file.getString("tokenizer.ggml.pre") orelse "";
    if (!std.mem.eql(u8, tok, "gpt2") or !std.mem.eql(u8, pre, "qwen4")) {
        std.debug.print("unsupported tokenizer '{f}' (pre '{f}'); this engine reads 'gpt2' with pre 'qwen4'\n", .{ os.plain(tok), os.plain(pre) });
        return error.UnsupportedTokenizer;
    }
    for ([_][]const u8{ "token_embd.weight", "per_layer_token_embd.weight" }) |name| {
        if (file.tensors.get(name) == null) {
            std.debug.print("missing tensor {s}{s}\n", .{ name, if (std.mem.startsWith(u8, name, "per_layer")) ": the n-gram table; name it with --ple" else "" });
            return error.MissingTensor;
        }
    }
    const table = file.tensors.get("per_layer_token_embd.weight").?;
    if (table.dims[0] != hp.ple_row or table.ty.blockElems() > hp.ple_row) {
        std.debug.print("unsupported model: the n-gram table's rows are {d} wide, the model reads {d}\n", .{ table.dims[0], hp.ple_row });
        return error.UnsupportedModel;
    }
    // `ngramRows` picks rows offset + hash % size of each head from the table.
    const rows = table.elems() / table.dims[0];
    for (0..hp.ple_heads) |h| {
        const end = std.math.add(i64, hp.offsets.int(h).?, hp.sizes.int(h).?) catch std.math.maxInt(i64);
        if (@as(u64, @intCast(end)) > rows) {
            std.debug.print("unsupported model: the n-gram table has {d} rows, the model reads up to {d}: it is another model's\n", .{ rows, end });
            return error.UnsupportedModel;
        }
    }
    return hp;
}

pub const Hparams = struct {
    layers: usize,
    dim: usize,
    vocab: usize,
    /// Hyper-connection streams and the rank of their mixing projections.
    hc: usize,
    low: usize,
    /// GatedDeltaNet: key heads, value heads, head dim, conv taps.
    nk: usize,
    nv: usize,
    dk: usize,
    taps: usize,
    /// Attention, on every `interval`-th layer.
    interval: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    rope: usize,
    theta: f64,
    /// QSA: the indexer's heads and dim, tokens it keeps, tokens per block.
    idx_heads: usize,
    idx_dim: usize,
    budget: usize,
    compress: usize,
    experts: usize,
    picks: usize,
    ffn: usize,
    shared_ffn: usize,
    /// The n-gram embedding: its layer, n, hash heads per order, a head's row width, conv taps, and the hash.
    ple_layer: usize,
    ngram: usize,
    ple_heads: usize,
    ple_row: usize,
    ple_taps: usize,
    eos: u32,
    /// The MTP head is in use: one more block (blk.<layers>, an attention's, with a history of its own), which
    /// guesses the token after the next from the trunk's streams.
    mtp: bool,
    sizes: gguf.Array,
    offsets: gguf.Array,
    mults: gguf.Array,

    pub fn read(f: *const gguf.File) !Hparams {
        const p = "qwen4exp.";
        try shapes.metadata(f);
        // A pack without an MTP head does not name it.
        const heads = std.math.cast(usize, f.getInt(p ++ "nextn_predict_layers") orelse 0) orelse 0;
        const hp = Hparams{
            .layers = try int(f, p ++ "block_count") - heads,
            .dim = try int(f, p ++ "embedding_length"),
            .vocab = (f.getArray("tokenizer.ggml.tokens") orelse return missing("tokenizer.ggml.tokens")).len,
            .hc = try int(f, p ++ "hyper_connection.count"),
            .low = try int(f, p ++ "hyper_connection.low_rank"),
            .nk = try int(f, p ++ "ssm.group_count"),
            .nv = try int(f, p ++ "ssm.time_step_rank"),
            .dk = try int(f, p ++ "ssm.state_size"),
            .taps = try int(f, p ++ "ssm.conv_kernel"),
            .interval = try int(f, p ++ "full_attention_interval"),
            .heads = try int(f, p ++ "attention.head_count"),
            .kv = try int(f, p ++ "attention.head_count_kv"),
            .hd = try int(f, p ++ "attention.key_length"),
            .rope = try int(f, p ++ "rope.dimension_count"),
            .theta = f.getFloat(p ++ "rope.freq_base") orelse return missing(p ++ "rope.freq_base"),
            .idx_heads = try int(f, p ++ "attention.indexer.head_count"),
            .idx_dim = try int(f, p ++ "attention.indexer.key_length"),
            .budget = try int(f, p ++ "attention.indexer.top_k"),
            .compress = try compressRatio(f.getArray(p ++ "attention.compress_ratios") orelse return missing(p ++ "attention.compress_ratios")),
            .experts = try int(f, p ++ "expert_count"),
            .picks = try int(f, p ++ "expert_used_count"),
            .ffn = try int(f, p ++ "expert_feed_forward_length"),
            .shared_ffn = try int(f, p ++ "expert_shared_feed_forward_length"),
            .ple_layer = std.math.cast(usize, (f.getArray(p ++ "ple.layers") orelse return missing(p ++ "ple.layers")).int(0) orelse return bad(p ++ "ple.layers")) orelse return bad(p ++ "ple.layers"),
            .ngram = try int(f, p ++ "ple.ngram_size"),
            .ple_heads = (try int(f, p ++ "ple.ngram_size") - 1) * try int(f, p ++ "ple.heads_per_ngram"),
            .ple_row = try int(f, p ++ "embedding_length_per_layer_input"),
            .ple_taps = try int(f, p ++ "ple.conv_kernel"),
            .eos = @intCast(try int(f, p ++ "ple.eos_token_id")),
            .mtp = heads == 1,
            .sizes = f.getArray(p ++ "ple.head_vocab_sizes") orelse return missing(p ++ "ple.head_vocab_sizes"),
            .offsets = f.getArray(p ++ "ple.head_offsets") orelse return missing(p ++ "ple.head_offsets"),
            .mults = f.getArray(p ++ "ple.layer_multipliers") orelse return missing(p ++ "ple.layer_multipliers"),
        };
        // What the kernels assume beyond their macros.
        if (hp.heads % hp.kv != 0 or hp.heads / hp.kv > 8 or hp.hd % 128 != 0 or hp.hd % 8 != 0 or hp.rope != 2 * rope_pairs or hp.rope > hp.idx_dim or hp.idx_dim % 32 != 0 or hp.budget % hp.compress != 0 or hp.nv % hp.nk != 0 or hp.ngram < 2 or hp.ngram > 8 or !std.math.isPowerOfTwo(hp.dk) or hp.dk < 32 or hp.dk > 512 or
            hp.ple_heads > max_heads or hp.sizes.len != hp.ple_heads or hp.offsets.len != hp.ple_heads or hp.mults.len != hp.ngram)
        {
            std.debug.print("unsupported model: its attention, state or n-gram sizes are outside what the kernels run\n", .{});
            return error.UnsupportedModel;
        }
        // `ngramRows` reads these as unsigned, divides by the sizes, and `check` compares the rows they reach.
        for (0..hp.ngram) |i| if ((hp.mults.int(i) orelse -1) < 0) return bad(p ++ "ple.layer_multipliers");
        for (0..hp.ple_heads) |h| {
            if ((hp.sizes.int(h) orelse 0) <= 0) return bad(p ++ "ple.head_vocab_sizes");
            if ((hp.offsets.int(h) orelse -1) < 0) return bad(p ++ "ple.head_offsets");
        }
        return hp;
    }

    /// Tokens per QSA block: the one non-zero ratio the attention layers carry.
    fn compressRatio(ratios: gguf.Array) !usize {
        var ratio: i64 = 0;
        for (0..ratios.len) |i| {
            const r = ratios.int(i) orelse break;
            if (r != 0 and ratio != 0 and r != ratio) break;
            if (r != 0) ratio = r;
        } else if (ratio > 0) return @intCast(ratio);
        std.debug.print("unsupported model: the attention layers need one compress ratio above 0\n", .{});
        return error.UnsupportedModel;
    }

    fn int(f: *const gguf.File, key: []const u8) !usize {
        return std.math.cast(usize, f.getInt(key) orelse return missing(key)) orelse bad(key);
    }

    fn bad(key: []const u8) error{BadMetadata} {
        std.debug.print("bad model metadata: {s} has a value this engine cannot use\n", .{key});
        return error.BadMetadata;
    }

    fn missing(key: []const u8) error{MissingMetadata} {
        std.debug.print("missing model metadata: {s}\n", .{key});
        return error.MissingMetadata;
    }

    fn isAttention(self: Hparams, layer: usize) bool {
        return (layer + 1) % self.interval == 0;
    }

    /// Bytes of one GatedDeltaNet layer's state: the recurrent matrices, then the conv's last inputs.
    pub fn gdnBytes(self: Hparams) usize {
        return 4 * (self.nv * self.dk * self.dk + (2 * self.nk + self.nv) * self.dk * (self.taps - 1));
    }

    /// Bytes of every GatedDeltaNet layer's state.
    pub fn gdnState(self: Hparams) usize {
        return (self.layers - self.layers / self.interval) * self.gdnBytes();
    }

    /// Bytes of a layer's log of updates (kernels/gdn_log.h): a row's decays, keys and steps, `gdn_log` rows.
    pub fn gdnLogBytes(self: Hparams) usize {
        return gdn_log * 4 * (self.nv + self.nk * self.dk + self.nv * self.dk);
    }

    /// Bytes of the n-gram conv's window, a token's streams after it (`State.hist`).
    pub fn histBytes(self: Hparams) usize {
        return (self.reach() + 1) * self.hc * self.dim * 4;
    }

    /// Attention layers: the trunk's, then the MTP head's.
    fn attentions(self: Hparams) usize {
        return self.layers / self.interval + @intFromBool(self.mtp);
    }

    /// Halfs of one token's keys (or values) over every attention layer.
    pub fn kvStride(self: Hparams) usize {
        return self.attentions() * self.kv * self.hd;
    }

    /// Halfs of one token's (or block's) indexer key over every attention layer.
    pub fn idxStride(self: Hparams) usize {
        return self.attentions() * self.idx_dim;
    }

    /// Tokens back the n-gram conv reads.
    fn reach(self: Hparams) usize {
        return (self.ple_taps - 1) * self.ngram;
    }
};

/// A conversation's state: everything a forward appends to or advances. The per-token histories are token-major,
/// a row holding every attention layer's part, so a layer binds at a fixed offset whatever the length.
pub const State = struct {
    ids: std.ArrayList(u32) = .empty,
    /// Where each token is. It may run past `ids`: the places of drafts a forward ran, theirs once they come.
    where: std.ArrayList(Pos) = .empty,
    /// The recurrent state, `slots` copies of each buffer, `cur` the one that stands. GatedDeltaNet's recurrent
    /// and conv state, a layer after another.
    gdn: Buf,
    /// The n-gram conv's inputs of the last `reach` tokens, then the last token's streams as the trunk left them.
    hist: Buf,
    cur: u32 = 0,
    /// PERMALLOY_GDN_LAZY (`Model.gdn_lazy`): GatedDeltaNet's matrices are those of slot `base` with updates of the log to
    /// do to them: `log_n` from `log_at` on, then the last forward's `last_n` rows', of which `cur` + 1 count
    /// (`waiting`). None waiting: slot `cur` is whole, and is the base.
    log: Buf = .{ .id = null },
    base: u32 = 0,
    log_at: u32 = 0,
    log_n: u32 = 0,
    last_n: u32 = 0,
    /// Attention keys (normed, rope applied) and values.
    kv_k: Buf,
    kv_v: Buf,
    /// QSA: every token's raw indexer key, and every whole block's pooled key.
    idx_k: Buf,
    idx_b: Buf,
    /// The ids of the conversation from `Model.draft_below` up to the specials, each once: rows the MTP head's
    /// shortlist reads beside its own (`Model.draft_seen` of them, id 0 where none is yet; the newest take the
    /// oldest's places once full). `far_n` are set, from the first `far_upto` tokens (`seen`).
    far: Buf,
    far_n: usize = 0,
    far_next: usize = 0,
    far_upto: usize = 0,
    /// The token embedding's rows of `far`'s ids, for the drafts the GPU draws itself (`Model.gpu_chain`).
    far_embd: ?Buf = null,
    /// The tokens the per-token histories (`kv_k`, `kv_v`, `idx_k`, `idx_b`) have room for; null: `Model.ctx`.
    room: ?usize = null,
    /// One past the places in the conversation of the last ids that joined `far` (0: none).
    far_new: [far_news]usize = @splat(0),

    /// What `init` allocates, and `setRoom` once the conversation fills the context.
    pub fn bytes(md: *const Model) usize {
        const hp = md.hp;
        return md.slots * (hp.gdnState() + hp.histBytes()) + logBytes(md) + md.ctx * (2 * hp.kvStride() + hp.idxStride()) * 2 + md.ctx / hp.compress * hp.idxStride() * 2 + @max(md.draft_seen, 1) * (4 + farRow(md));
    }

    /// The bytes `far_embd` keeps an id: none without a draft chain on the GPU.
    fn farRow(md: *const Model) usize {
        return if (md.gpu_chain) kernels.rowBytes(md.embd.ty, md.hp.dim) else 0;
    }

    /// Bytes of `log`.
    pub fn logBytes(md: *const Model) usize {
        return if (md.gdn_lazy) md.hp.gdnState() / md.hp.gdnBytes() * md.hp.gdnLogBytes() else 0;
    }

    /// The updates that stand between the base and the state after slot `cur`'s row.
    fn waiting(self: *const State, live: usize) u32 {
        if (self.last_n == 0) return 0;
        return self.log_n + if (self.cur + 1 == live) self.last_n else self.cur + 1;
    }

    /// What a lazy forward's `gdn_step` reads of the log, into its control block.
    pub fn logCtl(self: *const State, live: usize, ctl: *Ctl) void {
        const due = self.waiting(live);
        ctl.base = self.base;
        ctl.log_at = self.log_at;
        ctl.log_n = due;
        ctl.log_flush = @intFromBool(due >= gdn_log_flush);
    }

    /// The lazy forward under `ctl` left the updates of its `n` rows.
    pub fn logged(self: *State, ctl: *const Ctl, n: u32) void {
        self.log_n = ctl.log_n;
        self.last_n = n;
        if (ctl.log_flush == 0) return;
        self.log_at = (self.log_at + ctl.log_n) % gdn_log;
        self.log_n = 0;
    }

    /// Slot `slot` was written whole, and is the state now.
    pub fn stands(self: *State, slot: u32) void {
        self.cur = slot;
        self.base = slot;
        self.log_n = 0;
        self.last_n = 0;
    }

    /// The per-token histories start with room for `tokens` tokens (`setRoom`), or for the context where a slot is
    /// not to grow (`Model.room_step` 0).
    pub fn init(md: *const Model, tokens: usize) !State {
        const hp = md.hp;
        const n = roomFor(md, tokens);
        return .{
            .room = if (md.room_step == 0) null else n,
            .log = if (md.gdn_lazy) try md.dev.buffer(logBytes(md)) else .{ .id = null },
            .gdn = try md.dev.buffer(md.slots * hp.gdnState()),
            .hist = try md.dev.buffer(md.slots * hp.histBytes()),
            .kv_k = try md.dev.buffer(n * hp.kvStride() * 2),
            .kv_v = try md.dev.buffer(n * hp.kvStride() * 2),
            .idx_k = try md.dev.buffer(n * hp.idxStride() * 2),
            .idx_b = try md.dev.buffer(n / hp.compress * hp.idxStride() * 2),
            .far = far: {
                const list = try md.dev.buffer(@max(md.draft_seen, 1) * 4);
                md.dev.zero(list, @max(md.draft_seen, 1) * 4);
                break :far list;
            },
            .far_embd = if (md.gpu_chain) try md.dev.buffer(@max(md.draft_seen, 1) * farRow(md)) else null,
        };
    }

    /// The room a slot takes for `tokens` tokens: whole steps of `Model.room_step`, one at least, at most the context.
    fn roomFor(md: *const Model, tokens: usize) usize {
        if (md.room_step == 0 or tokens >= md.ctx) return md.ctx;
        return @min(md.ctx, std.mem.alignForward(usize, @max(tokens, 1), md.room_step));
    }

    /// The tokens the state may hold: no forward goes past them.
    pub fn end(self: *const State, md: anytype) usize {
        return self.room orelse md.ctx;
    }

    /// Makes room for `tokens` tokens, and gives back what is `Model.room_slack` or more over it. The histories lie a
    /// token after another, so a longer or shorter buffer begins with the same bytes: what the state holds is copied
    /// on the GPU, a buffer at a time, each old one let go before the next is made. No forward may run on this state.
    /// On an error the state holds what it held, in the room it had.
    pub fn setRoom(self: *State, md: *const Model, tokens: usize) !void {
        const had = self.room orelse return;
        const want = roomFor(md, @max(tokens, self.ids.items.len));
        if (want == had or (want < had and had - want < md.room_slack)) return;
        // The smaller of the two holds while some buffers are of the one and some of the other.
        if (want < had) self.room = want;
        const hp = md.hp;
        const held = self.ids.items.len;
        const each = [_]struct { buf: *Buf, unit: usize, per: usize }{
            .{ .buf = &self.kv_k, .unit = hp.kvStride() * 2, .per = 1 },
            .{ .buf = &self.kv_v, .unit = hp.kvStride() * 2, .per = 1 },
            .{ .buf = &self.idx_k, .unit = hp.idxStride() * 2, .per = 1 },
            .{ .buf = &self.idx_b, .unit = hp.idxStride() * 2, .per = hp.compress },
        };
        for (each, 0..) |b, i| {
            // PERMALLOY_ROOM_MOST (bench): no memory for more room than that, found out with half of the buffers grown.
            if (knob("PERMALLOY_ROOM_MOST")) |v| if (i == 2 and want > (std.fmt.parseInt(usize, std.mem.span(v), 10) catch want)) return error.OutOfMemory;
            const new = try md.dev.buffer(want / b.per * b.unit);
            const len = held / b.per * b.unit;
            if (len > 0) {
                md.dev.copy(new, 0, b.buf.*, 0, len);
                if (md.dev.copyFailed()) {
                    new.deinit();
                    return error.GpuCommandFailed;
                }
            }
            b.buf.deinit();
            b.buf.* = new;
        }
        self.room = want;
    }

    /// Brings `far` up to the conversation as it stands. A conversation cut back since is read from its start: an
    /// id may have gone with the tokens cut.
    pub fn seen(self: *State, md: *const Model) void {
        const cap = md.draft_seen;
        const ids = self.ids.items;
        const row = kernels.rowBytes(md.embd.ty, md.hp.dim);
        if (cap == 0 or ids.len == self.far_upto) return;
        const list = self.far.as(u32)[0..cap];
        if (ids.len < self.far_upto) {
            @memset(list, 0);
            self.far_n = 0;
            self.far_next = 0;
            self.far_upto = 0;
            self.far_new = @splat(0);
        }
        var joined = false;
        for (ids[self.far_upto..], self.far_upto..) |id, at| {
            if (md.lists(id) or id >= special_from) continue;
            if (std.mem.indexOfScalar(u32, list[0..self.far_n], id) != null) continue;
            list[self.far_next] = id;
            if (self.far_embd) |b| @memcpy(b.bytes()[self.far_next * row ..][0..row], md.embd.data[id * row ..][0..row]);
            self.far_next = (self.far_next + 1) % cap;
            self.far_n = @min(self.far_n + 1, cap);
            std.mem.copyForwards(usize, self.far_new[0 .. far_news - 1], self.far_new[1..]);
            self.far_new[far_news - 1] = at + 1;
            joined = true;
        }
        self.far_upto = ids.len;
        if (joined) md.dev.publish(self.far, 0, cap * 4);
    }

    /// The recurrent state in `slot`.
    pub fn recurrent(self: *const State, md: *const Model, slot: usize) Recurrent {
        return .{ .gdn = self.gdn, .hist = self.hist, .gdn_at = slot * md.hp.gdnState(), .hist_at = slot * md.hp.histBytes() };
    }

    /// The first `n` tokens of `from` as this state's: their ids, their places and their per-token histories (keys,
    /// values, indexer keys and the pooled keys of the whole blocks among them), copied on the GPU. The recurrent state
    /// is the caller's to set (`restore` from a mark after `n` tokens).
    pub fn copyPrefix(self: *State, gpa: std.mem.Allocator, md: *const Model, from: *const State, n: usize) !void {
        const hp = md.hp;
        self.ids.clearRetainingCapacity();
        try self.ids.appendSlice(gpa, from.ids.items[0..n]);
        self.where.clearRetainingCapacity();
        try self.where.appendSlice(gpa, from.where.items[0..@min(n, from.where.items.len)]);
        if (n > 0) {
            md.dev.copy(self.kv_k, 0, from.kv_k, 0, n * hp.kvStride() * 2);
            md.dev.copy(self.kv_v, 0, from.kv_v, 0, n * hp.kvStride() * 2);
            md.dev.copy(self.idx_k, 0, from.idx_k, 0, n * hp.idxStride() * 2);
        }
        if (n / hp.compress > 0) md.dev.copy(self.idx_b, 0, from.idx_b, 0, n / hp.compress * hp.idxStride() * 2);
        // Other tokens than this state's own: `seen` reads the conversation again.
        self.far_upto = std.math.maxInt(usize);
    }

    /// Tokens `ids` as those the histories hold, each where a forward would have put it. The images among them must be in
    /// `Model.images`.
    pub fn setIds(self: *State, md: *const Model, ids: []const u32) !void {
        self.ids.clearRetainingCapacity();
        self.where.clearRetainingCapacity();
        try self.where.ensureTotalCapacity(md.gpa, ids.len);
        for (ids, 0..) |id, i| self.where.appendAssumeCapacity(try md.place(if (i > 0) ids[i - 1] else null, self.where.getLastOrNull(), id));
        try self.ids.appendSlice(md.gpa, ids);
        // `seen` reads the conversation again.
        self.far_upto = std.math.maxInt(usize);
    }

    /// PERMALLOY_FAIL: numbers no forward made, in the recurrent state and in the keys of every token so far.
    fn spoil(self: *const State, md: *const Model) void {
        for ([_]Buf{ self.gdn, self.hist, self.log }) |b| @memset(b.bytes(), 0x3f);
        @memset(self.kv_k.bytes()[0 .. self.ids.items.len * md.hp.kvStride() * 2], 0x3f);
    }

    /// Back to `pos` tokens, where the recurrent state was `from` (null: none, no tokens).
    pub fn restore(self: *State, md: *const Model, from: ?Recurrent, pos: usize) void {
        // The n-gram window needs no clearing: the conv never reads before the first token.
        if (from) |r| md.copyRecurrent(self.recurrent(md, 0), r) else md.dev.zero(self.gdn, md.hp.gdnState());
        self.stands(0);
        // Tokens may follow that are not the ones cut: `seen` reads the conversation again.
        if (pos < self.ids.items.len) self.far_upto = std.math.maxInt(usize);
        self.ids.shrinkRetainingCapacity(pos);
    }

    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        self.ids.deinit(gpa);
        self.where.deinit(gpa);
        inline for (@typeInfo(Slot).@"enum".field_names) |f| if (@field(self, f).id != null) @field(self, f).deinit();
        if (self.far_embd) |b| b.deinit();
    }

    fn buf(self: *const State, which: Slot) Buf {
        return switch (which) {
            inline else => |w| @field(self, @tagName(w)),
        };
    }
};

/// The state's buffers, by field name.
const Slot = enum { gdn, log, kv_k, kv_v, idx_k, idx_b, hist, far };

/// One copy of the recurrent state: `Hparams.gdnState` and `histBytes` bytes from the offsets.
pub const Recurrent = struct {
    gdn: Buf,
    hist: Buf,
    gdn_at: usize = 0,
    hist_at: usize = 0,

    /// Room for a state; its buffers are the caller's. `md` is a `*Model`, or a stand-in (src/state.zig's tests).
    pub fn init(md: anytype) !Recurrent {
        const gdn = try md.dev.buffer(md.hp.gdnState());
        errdefer gdn.deinit();
        return .{ .gdn = gdn, .hist = try md.dev.buffer(md.hp.histBytes()) };
    }

    pub fn deinit(self: Recurrent) void {
        self.gdn.deinit();
        self.hist.deinit();
    }
};

/// A dispatch's buffer at an argument index: a fixed one, or the running conversation's.
const Bind = struct {
    index: u8,
    src: union(enum) { fixed: Buf, slot: Slot },
    off: usize = 0,
};

const Step = struct {
    name: []const u8,
    launch: kernels.Launch,
    binds: []const Bind,
    /// `sparse`: only once the context outgrows QSA's budget. `per_block`: so, and over the whole blocks so far
    /// rather than `launch.groups[0]`. `logits`: a chunk's readout, only in a forward that asks for its logits.
    /// `whole`, `screened`: the output head over every id, or in two stages (`Model.screen`); `banned`: of the two
    /// stages, for a request that bans ids (`Model.ban`).
    when: enum { always, sparse, per_block, logits, whole, screened, banned } = .always,
    /// The grid axis that counts the forward's rows, `per` of them a threadgroup: fewer rows dispatch fewer groups.
    /// `mul` grid rows a row (an MoE's pairs), and `plus` groups beyond those.
    rows: ?struct { axis: u8, per: usize, mul: usize = 1, plus: usize = 0 } = null,
    /// It waits for the steps before it (`markWaits`); the others run alongside those since the last that waited.
    wait: bool = false,
    /// A wide round's readout (`Program.wide`): `rows` counts the rows read out, not the forward's, and the step
    /// runs only when they are more than `past` (a tile of the output head over rows from `past` on).
    out_rows: bool = false,
    past: usize = 0,
    /// It reads the n-gram rows the host stages (`Model.startNgrams`).
    staged: bool = false,
    /// The output head of a forward of a few rows: left out when the forward is not asked for its logits.
    head: bool = false,
    /// It writes other bytes than the steps it stands with do, where they write the same buffer.
    apart: bool = false,

    /// Whether its kernel may write the buffer of `bind`: its pipeline's reflection has the buffer not `const`.
    fn writes(step: *const Step, bind: Bind) bool {
        return step.launch.pipeline.writes >> @intCast(bind.index) & 1 != 0;
    }
};

/// What a bind names for the waits: a buffer whatever the offset, a slot of the state for the running conversation's.
fn bindKey(bind: Bind) usize {
    return switch (bind.src) {
        .fixed => |b| b.key(),
        .slot => |s| @as(usize, @backingInt(s)) + 1,
    };
}

/// Whether step `b` touches a buffer that step `a` before it writes, or writes one it touches: they then keep their
/// order. Two writes are no reason where `b` writes apart.
fn conflict(a: *const Step, b: *const Step) bool {
    for (a.binds) |x| for (b.binds) |y| {
        const writes = [2]bool{ a.writes(x), b.writes(y) };
        if (bindKey(x) == bindKey(y) and (writes[0] or writes[1]) and !(b.apart and writes[0] and writes[1])) return true;
    };
    return false;
}

/// Moves each step from `from` on up behind the last step it conflicts with, to wait with the steps there, not
/// after them: the MTP head's first steps then run beside the readout's matvec.
fn hoist(steps: []Step, from: usize) void {
    for (from..steps.len) |i| moveUp(steps, i);
}

fn moveUp(steps: []Step, i: usize) void {
    var at = i;
    while (at > 0 and !conflict(&steps[at - 1], &steps[i])) at -= 1;
    std.mem.rotate(Step, steps[at .. i + 1], i - at);
}

/// Moves the steps `name` up as `hoist` does, and leaves the others in their order.
fn hoistNamed(steps: []Step, name: []const u8) void {
    for (0..steps.len) |i| if (std.mem.eql(u8, steps[i].name, name)) moveUp(steps, i);
}

/// Puts each step into the first group it can stand in, behind the groups of all the steps before it that it conflicts
/// with: `markWaits` then finds as few waits as the longest chain of conflicts has. In a group the steps keep their order.
fn inGroups(gpa: std.mem.Allocator, steps: []Step) !void {
    const group = try gpa.alloc(usize, steps.len);
    defer gpa.free(group);
    for (steps, group, 0..) |*step, *g, i| {
        g.* = 0;
        for (steps[0..i], group[0..i]) |*before, at| {
            if (conflict(before, step)) g.* = @max(g.*, at + 1);
        }
    }
    for (1..steps.len) |i| {
        var at = i;
        while (at > 0 and group[at - 1] > group[at]) : (at -= 1) {
            std.mem.swap(usize, &group[at - 1], &group[at]);
            std.mem.swap(Step, &steps[at - 1], &steps[at]);
        }
    }
}

/// Sets `wait` on each step that reads a buffer a step since the last waiting one wrote, or writes one such a step
/// read or wrote: a buffer whatever the offset, and a slot of the state for the running conversation's.
fn markWaits(steps: []Step) void {
    var seen: [64]struct { buf: usize, wrote: bool } = undefined;
    var n: usize = 0;
    for (steps) |*step| {
        step.wait = n + step.binds.len > seen.len;
        for (step.binds) |bind| {
            for (seen[0..n]) |s| {
                const writes = step.writes(bind);
                step.wait = step.wait or (s.buf == bindKey(bind) and (s.wrote or writes) and !(step.apart and s.wrote and writes));
            }
        }
        if (step.wait) n = 0;
        for (step.binds) |bind| {
            seen[n] = .{ .buf = bindKey(bind), .wrote = step.writes(bind) };
            n += 1;
        }
    }
}

/// PERMALLOY_DROP: whether the list ("a3,m17") leaves out layer `layer`'s attention ('a') or MoE block ('m').
fn dropped(kind: u8, layer: usize) bool {
    var it = std.mem.tokenizeScalar(u8, std.mem.span(knob("PERMALLOY_DROP") orelse return false), ',');
    while (it.next()) |p| if (p[0] == kind and (std.fmt.parseInt(usize, p[1..], 10) catch continue) == layer) return true;
    return false;
}

/// The experts a row runs in layer `layer`: `most`, or what PERMALLOY_LAYER_PICKS ("17:4,*:6", the first that fits) says.
fn layerPicks(layer: usize, most: usize) usize {
    var it = std.mem.tokenizeScalar(u8, std.mem.span(knob("PERMALLOY_LAYER_PICKS") orelse return most), ',');
    while (it.next()) |p| {
        const colon = std.mem.indexOfScalar(u8, p, ':') orelse continue;
        if (p[0] != '*' and (std.fmt.parseInt(usize, p[0..colon], 10) catch continue) != layer) continue;
        return std.math.clamp(std.fmt.parseInt(usize, p[colon + 1 ..], 10) catch continue, 1, most);
    }
    return most;
}

/// PERMALLOY_CHUNK_OVERLAP.
fn overlaps() bool {
    return knob("PERMALLOY_CHUNK_OVERLAP") != null and !turnedOff("PERMALLOY_CHUNK_OVERLAP");
}

/// Whether a knob is set to 0.
fn turnedOff(comptime name: [:0]const u8) bool {
    return if (knob(name)) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
}

/// PERMALLOY_DIAG_SKIP: whether `list` (parts of names, by commas) has a part of `name`, "=a" the whole of it; "+a,b" is
/// all but those.
fn skipped(list: []const u8, name: []const u8) bool {
    const only = list.len > 0 and list[0] == '+';
    var it = std.mem.tokenizeScalar(u8, if (only) list[1..] else list, ',');
    while (it.next()) |p| if (if (p[0] == '=') std.mem.eql(u8, name, p[1..]) else std.mem.indexOf(u8, name, p) != null) return !only;
    return only;
}

/// Bytes [start, end) of a shard, and where they are held.
const Window = struct { shard: u32, start: usize, end: usize, buf: Buf };
const Span = struct {
    start: usize,
    end: usize,
    fn before(_: void, a: Span, b: Span) bool {
        return a.start < b.start;
    }
};

const Repacked = struct { buf: Buf, off: usize, ty: quants.GgmlType };

/// `count` weights of `t` from its `from`-th on, to blocks of `ty` at byte `at` of the copies.
const RepackJob = struct { name: []const u8, t: gguf.Tensor, ty: quants.GgmlType, from: usize, count: usize, at: usize };

/// The file of an MTP head trained for a pack (`Model.trainedHead`), little-endian: u32 magic, the `fingerprint` of the
/// pack's own head, u32 count; per tensor u32 length of its name past the head's block, the name, u32 type, u32 elements,
/// then the elements in blocks of that type. tools/draft_head.py writes it.
const TrainedHead = struct {
    /// The pack's own names of the tensors.
    names: []const []const u8,
    /// The file's tensors: the pack's shapes, the data in `bytes`. Of both the first `n` count.
    tensors: []const gguf.Tensor,
    n: usize,
    bytes: []const u8,
    /// The ids the head drafts over (`Model.draft_ids`), rising; none: those below `Model.draft_below`.
    ids: []const u32 = &.{},

    const magic: u32 = 0x32545048; // "HPT2"
    /// The ids stand in the file as a tensor of this name and type (GGML's i32).
    const ids_name = "draft_ids";
    const ids_type = 26;

    /// What a trained head is held to: every tensor of the pack's own head by name, type and shape, and its data, of the
    /// experts' the first 64 KB each (450 MB would take a noticeable part of the load).
    fn fingerprint(known: anytype, prefix: []const u8) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        for (known.keys(), known.values()) |name, t| {
            if (!std.mem.startsWith(u8, name, prefix)) continue;
            h.update(name[prefix.len..]);
            h.update(std.mem.asBytes(&[_]u32{ @intCast(@backingInt(t.ty)), t.n_dims }));
            h.update(std.mem.sliceAsBytes(t.dims[0..t.n_dims]));
            h.update(if (std.mem.endsWith(u8, name, "_exps.weight")) t.data[0..@min(t.data.len, 1 << 16)] else t.data);
        }
        return h.finalResult();
    }

    /// The trained head in `bytes`, which must outlive it. error.OtherPack: trained for another pack's head.
    fn parse(gpa: std.mem.Allocator, bytes: []const u8, known: anytype, prefix: []const u8) !TrainedHead {
        var at: usize = 0;
        const take = struct {
            fn f(b: []const u8, pos: *usize, n: usize) ![]const u8 {
                if (n > b.len - pos.*) return error.BadHead;
                defer pos.* += n;
                return b[pos.*..][0..n];
            }
            fn int(b: []const u8, pos: *usize) !u32 {
                return std.mem.readInt(u32, (try f(b, pos, 4))[0..4], .little);
            }
        };
        if (try take.int(bytes, &at) != magic) return error.BadHead;
        const own = fingerprint(known, prefix);
        if (!std.mem.eql(u8, try take.f(bytes, &at, 32), &own)) return error.OtherPack;
        const count = try take.int(bytes, &at);
        if (count > 64) return error.BadHead;
        const names = try gpa.alloc([]const u8, count);
        errdefer gpa.free(names);
        const tensors = try gpa.alloc(gguf.Tensor, count);
        errdefer gpa.free(tensors);
        var made: usize = 0;
        var ids: []u32 = &.{};
        errdefer gpa.free(ids);
        for (0..count) |_| {
            var buf: [96]u8 = undefined;
            const leaf = try take.f(bytes, &at, try take.int(bytes, &at));
            if (std.mem.eql(u8, leaf, ids_name)) {
                if (ids.len != 0 or try take.int(bytes, &at) != ids_type) return error.BadHead;
                const n = try take.int(bytes, &at);
                // The coarse table's groups of 32; each id once, the specials apart.
                if (n == 0 or n % 32 != 0 or n > special_from) return error.BadHead;
                const raw = try take.f(bytes, &at, n * 4);
                ids = try gpa.alloc(u32, n);
                for (ids, 0..) |*id, i| {
                    id.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                    if (id.* >= special_from or (i != 0 and id.* <= ids[i - 1])) return error.BadHead;
                }
                continue;
            }
            const name = &names[made];
            const t = &tensors[made];
            made += 1;
            const full = std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, leaf }) catch return error.BadHead;
            const e = known.getEntry(full) orelse return error.BadHead;
            name.* = e.key_ptr.*;
            t.* = e.value_ptr.*;
            const raw = try take.int(bytes, &at);
            t.ty = std.enums.fromInt(quants.GgmlType, raw) orelse return error.BadHead;
            const n = try take.int(bytes, &at);
            if (n != t.elems() or !repack.makes(t.ty) or t.dims[0] % t.ty.blockElems() != 0) return error.BadHead;
            t.data = try take.f(bytes, &at, n / t.ty.blockElems() * t.ty.blockBytes());
        }
        if (at != bytes.len) return error.BadHead;
        return .{ .names = names, .tensors = tensors, .bytes = bytes, .ids = ids, .n = made };
    }

    fn deinit(p: TrainedHead, gpa: std.mem.Allocator) void {
        gpa.free(p.bytes);
        gpa.free(p.tensors);
        gpa.free(p.names);
        gpa.free(p.ids);
    }
};

const RepackCtx = struct {
    jobs: []const RepackJob,
    dst: []u8,

    fn work(ctx: ?*anyopaque, i: usize) callconv(.c) void {
        const self: *RepackCtx = @ptrCast(@alignCast(ctx.?));
        const j = self.jobs[i];
        const x = std.heap.page_allocator.alloc(f32, j.count) catch @panic("repack: out of memory");
        defer std.heap.page_allocator.free(x);
        const be = j.t.ty.blockElems();
        const bb = j.t.ty.blockBytes();
        quants.dequantize(j.t.ty, j.t.data[j.from / be * bb ..][0 .. j.count / be * bb], x) catch @panic("repack: bad tensor");
        repack.quantize(j.ty, x, self.dst[j.at..][0 .. j.count / j.ty.blockElems() * j.ty.blockBytes()]);
    }
};

/// The output head in two stages (PERMALLOY_SCREEN): every id scored off a copy of the head at 2 bits
/// (kernels/mx_coarse.h), then the `keep` best ids again off the file's own rows, over their coarse scores in the
/// logits. An id the coarse stage puts too low keeps its coarse score.
const Screen = struct {
    keep: usize,
    /// output.weight at 2 bits.
    coarse: Buf,
    /// A forward's activations as the coarse stage reads them, its rows' listed ids, and each row's exact scores of those.
    x: Buf,
    /// The largest coarse score of every 32 ids.
    most: Buf,
    list: Buf,
    fine: [max_rows]Buf,
    /// The ids the request bans, a count ahead of them (`Model.ban`).
    banned: Buf,
    /// The coarse stage in fewer dims (PERMALLOY_SCREEN_FILE).
    low: ?LowScreen = null,
};

/// The coarse stage over a projection of the activations: a score is `coarse` (its rows `dims` values at 2 bits) times
/// `down` x, plus the id's own `bias`. tools/screen_file.py makes the three from the pack's output head and activations.
const LowScreen = struct {
    dims: usize,
    /// [dims, dim] at bf16; a float an id; the head's rows as kernels/mx_coarse.h has them.
    down: Buf,
    bias: Buf,
    coarse: Buf,
    /// The projected activations, `max_rows` of them.
    x: Buf,

    const magic = 0x53584d4f; // "OMXS"

    /// The dims of the file `bytes`, if it is whole and made for an output head of `vocab` rows of `dim` that starts with
    /// `own`.
    fn dimsOf(bytes: []const u8, dim: usize, vocab: usize, own: []const u8) !usize {
        if (bytes.len < 16 or std.mem.readInt(u32, bytes[0..4], .little) != magic) return error.BadScreenFile;
        // The pack before the sizes: those of another model's file differ too.
        if (std.mem.readInt(u32, bytes[8..12], .little) != std.hash.Crc32.hash(own)) return error.ScreenFileOfAnotherPack;
        const dims: usize = std.mem.readInt(u32, bytes[4..8], .little);
        if (dims == 0 or dims % 64 != 0 or dims > dim) return error.BadScreenFile;
        const all = sizesOf(dims, dim, vocab);
        if (bytes.len != 16 + all[0] + all[1] + all[2]) return error.BadScreenFile;
        return dims;
    }

    /// The bytes of `down`, `bias` and `coarse`, as they follow each other in the file.
    fn sizesOf(dims: usize, dim: usize, vocab: usize) [3]usize {
        return .{ dims * dim * 2, vocab * 4, kernels.Kernels.coarseBytes(dims, vocab) };
    }

    /// The file `named` (PERMALLOY_SCREEN_FILE) or `screen.proj`, in the kernels' folder. Without the setting, null where that
    /// is missing, damaged or made for another pack, the last two with a line: the first stage then reads every dim.
    fn find(md: *const Model, named: ?[]const u8) !?LowScreen {
        return read(md, named orelse "screen.proj") catch |e| {
            if (named != null or e == error.OutOfMemory) return e;
            if (e != error.FileNotFound) std.debug.print("{s}/screen.proj {s}: not used, a reply is a little slower (tools/screen_file.py makes one)\n", .{ md.ker.dir, if (e == error.ScreenFileOfAnotherPack) "was made for another pack" else "is damaged or cannot be read" });
            return null;
        };
    }

    fn read(md: *const Model, name: []const u8) !LowScreen {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const bytes = try os.readFile(md.gpa, try std.fmt.bufPrint(&buf, "{s}/{s}", .{ md.ker.dir, name }));
        defer md.gpa.free(bytes);
        const hp = md.hp;
        // The output head it was made for, by the start of its weight.
        const own = try md.fileWeight("output.weight");
        const start = own.buf.bytes()[own.off..][0..@min(1 << 20, kernels.rowBytes(own.ty, own.k) * own.rows)];
        const dims = try dimsOf(bytes, hp.dim, hp.vocab, start);
        var bufs: [3]Buf = undefined;
        var at: usize = 16;
        for (&bufs, sizesOf(dims, hp.dim, hp.vocab)) |*b, n| {
            b.* = try md.dev.hostBuffer(n);
            @memcpy(b.bytes()[0..n], bytes[at..][0..n]);
            md.dev.publish(b.*, 0, n);
            at += n;
        }
        return .{ .dims = dims, .down = bufs[0], .bias = bufs[1], .coarse = bufs[2], .x = try md.dev.buffer(max_rows * dims * 4) };
    }
};

/// The most ids a request may ban with the output head in two stages.
pub const max_banned = 64;

/// A weight's place, what `Model.dense_halfs` is keyed by: its buffer and offset.
const HalfKey = struct { buf: usize, off: usize };
/// A dense weight decoded to halfs once (PERMALLOY_DENSE_HALF), `buf` from `Model.keepDenseHalfs` on.
const DenseHalf = struct { wt: Weight, buf: ?Buf = null };

/// A weight as the kernels bind it.
const Weight = struct {
    /// The tensor's name past its block: what a profile lists its matvec as.
    leaf: []const u8,
    buf: Buf,
    off: usize,
    ty: quants.GgmlType,
    /// Weights per row, and rows over every further dim.
    k: usize,
    rows: usize,
    /// An MoE bank that is held only as kernels/mx_bank.metal reads it (`Model.packBanks`).
    banked: bool = false,
};

pub const Cand = struct {
    id: u32,
    logit: f32,

    /// Puts `c` where it belongs among the `n` best so far, best first, the lower id on a tie, if it is one of them.
    fn keep(best: []Cand, n: *usize, c: Cand) void {
        const before = struct {
            fn f(a: Cand, b: Cand) bool {
                return a.logit > b.logit or (a.logit == b.logit and a.id < b.id);
            }
        }.f;
        if (n.* == best.len and !before(c, best[n.* - 1])) return;
        if (n.* < best.len) n.* += 1;
        var at = n.* - 1;
        while (at > 0 and before(c, best[at - 1])) : (at -= 1) best[at] = best[at - 1];
        best[at] = c;
    }
};

const Timing = struct { seconds: f64 = 0, calls: usize = 0 };

/// A list of dispatches. The trunk's forwards by their rows: up to `slots` (a token and its drafts) each on a
/// program of just that many, up to `max_rows` on the row family's matvecs, or a chunk of a prompt on the
/// matrix-multiply kernels, which leaves no logits. Then the MTP head's over one token: the first of a run of
/// drafts, which reads the trunk's streams, and the ones after it, which read the head's own.
const Program = enum(usize) {
    few = slots,
    chunk,
    draft,
    chain,
    /// A chunk of at most `small_chunk_rows`: the same forward, its expert banks in tiles of fewer rows and its
    /// linears straight off the weights' blocks.
    chunk_small,
    /// `draft` and `chain` with the head's output over the shortlist only (`Model.draft_below`).
    draft_short,
    chain_short,
    /// A wide copy round (`Model.forwardWide`): `chunk_small`'s trunk, then a readout of its last rows, as many as
    /// the readout's control block says, each to logits.
    wide,
    /// Below `slots`: the trunk's forward of one row more than that.
    _,

    const count = slots + 8;

    fn drafting(p: Program) bool {
        return p == .draft or p == .chain or p == .draft_short or p == .chain_short;
    }

    fn of(n: usize, live: usize) Program {
        return if (n <= live) @fromBackingInt(@intCast(n - 1)) else if (n <= max_rows) .few else .chunk;
    }

    fn rows(p: Program, chunk_rows: usize) usize {
        return switch (p) {
            .draft, .chain, .draft_short, .chain_short => 1,
            .few => max_rows,
            .chunk, .chunk_small, .wide => chunk_rows,
            _ => @backingInt(p) + 1,
        };
    }

    /// Slots of the recurrent state its kernels leave: the chunk family knows the first only.
    fn states(p: Program, live: usize) usize {
        return if (p.chunked()) 1 else live;
    }

    /// The chunk family's: the matrix-multiply kernels over the rows, the recurrent state in the first slot only.
    fn chunked(p: Program) bool {
        return p == .chunk or p == .chunk_small or p == .wide;
    }
};

/// What kernels/draft_pick.metal reads and writes for a draft the GPU draws itself: `Pick` and `Drawn` there.
pub const Pick = extern struct {
    places: u32 = 0,
    below: u32 = 0,
    special_from: u32 = 0,
    specials: u32 = 0,
    keep: u32 = 0,
    last: u32 = 0,
    stages: u32 = 0,
    top_k: u32 = 0,
    top_p: f32 = 1,
    min_p: f32 = 0,
    temperature: f32 = 1,
    chain: f32 = 0,
    u: f32 = 0,
    least: f32 = 0,

    /// The chain's top-k, null without one.
    fn cutsTo(p: Pick) ?u32 {
        if (p.top_k == 0) return null;
        for (0..4) |s| if (p.stages >> @intCast(4 * s) & 15 == 1) return p.top_k;
        return null;
    }
};
pub const Drawn = extern struct {
    id: u32,
    n: u32,
    more: u32,
    run: f32,
    kept: u32,
    ids: [sample_cands]u32,
    p: [sample_cands]f32,
};
/// The most dispatches a pass of the head over its shortlist and its `draft_pick` take.
const link_steps = 48;
/// What an encoder has bound: a dispatch sends only what it changes. Most of a forward's encode time is these calls.
const Binder = struct {
    pipeline: metal.Id = null,
    bufs: [31]metal.Id = @splat(null),
    offs: [31]usize = undefined,

    fn pipe(b: *Binder, cmds: metal.Commands, p: metal.Pipeline) void {
        if (b.pipeline == p.id) return;
        b.pipeline = p.id;
        cmds.setPipeline(p);
    }

    fn set(b: *Binder, cmds: metal.Commands, buf: Buf, off: usize, index: usize) void {
        if (b.bufs[index] == buf.id) {
            if (b.offs[index] == off) return;
            cmds.setOffset(off, index);
        } else cmds.setBuffer(buf, off, index);
        b.bufs[index] = buf.id;
        b.offs[index] = off;
    }
};

/// Rows `from` to `n` of a forward, whose n-gram rows another thread copies (`Model.startNgrams`).
const StageJob = struct { md: *Model, from: usize, n: usize };
/// The first group of 32 rows of a copy at 2 bits that holds specials.
const special_group = special_from / 32 * 32;

/// The readout of the head's shortlist in two stages (PERMALLOY_HEAD_SCREEN): its ids scored off `Screen.coarse`, then the
/// `Model.head_keep` best or fewer off the file's own rows. A draft is drawn from those alone.
const HeadScreen = struct {
    const most_kept = 256;
    /// The activations as the coarse stage reads them; the shortlist's coarse scores, as kernels/draft_screen.metal takes
    /// them, and the largest of every 32; what it keeps (its `Kept`); the exact scores of those.
    x: Buf,
    scores: Buf,
    most: Buf,
    kept: Buf,
    fine: Buf,
    /// `Model.draft_ids`, and their rows of the output head at 2 bits; null: the first rows of `Screen.coarse`.
    list: ?struct { ids: Buf, coarse: Buf } = null,
};

/// Whom `Model.settled` tells.
pub const Settled = struct { ctx: *anyopaque, tell: *const fn (*anyopaque) void };

/// How long, in seconds, a command buffer may take before the request ends in an error.
const gpu_limit = metal.patience;
/// How long a request waits for what one before it, which ended in an error, left running: that had its time.
const drain_limit = 10;

/// PERMALLOY_FAIL (bench): `<request>:<forward>` pairs, comma-separated: that forward of that request's reply (0 the
/// first) counts as failed, as a command buffer whose status is an error does. `hang` for the forward's end never
/// coming at the reply's sixth, `end` for the reply's last.
const Faults = struct {
    request: usize = 0,
    forward: usize = 0,
    const Kind = enum { none, fail, hang };

    /// A request starts; its reply does.
    pub fn begin(f: *Faults) void {
        f.request += 1;
        f.forward = 0;
    }

    /// What the reply's next forward is to do; `end`: none comes.
    fn next(f: *Faults, end: bool) Kind {
        const list = knob("PERMALLOY_FAIL") orelse return .none;
        defer f.forward += 1;
        return of(std.mem.span(list), f.request, f.forward, end);
    }

    fn of(list: []const u8, request: usize, forward: usize, end: bool) Kind {
        var pairs = std.mem.tokenizeScalar(u8, list, ',');
        while (pairs.next()) |pair| {
            var parts = std.mem.splitScalar(u8, pair, ':');
            if ((std.fmt.parseInt(usize, parts.first(), 10) catch continue) != request) continue;
            const at = parts.rest();
            if (std.mem.eql(u8, at, "end")) return if (end) .fail else .none;
            if (end) continue;
            if (std.mem.eql(u8, at, "hang")) return if (forward == 5) .hang else .none;
            if ((std.fmt.parseInt(usize, at, 10) catch continue) == forward) return .fail;
        }
        return .none;
    }
};

/// kernels/keep_awake.metal, and the buffers that put it behind a forward: `marks[turn]` is the running one's.
const Awake = struct {
    pipeline: metal.Pipeline,
    marks: [2]Buf,
    to: Buf,
    turn: u1 = 0,
    /// The last command buffer behind each mark, until its status is read.
    last: [2]?metal.Commands = @splat(null),
    /// How many in a row have failed.
    failed: u8 = 0,
    /// A reset of the GPU, which another program may cause, fails what runs behind both marks and no more.
    const most_failed = 8;

    /// One is over, well or not: whether to go on with them.
    fn ended(a: *Awake, well: bool) bool {
        a.failed = if (well) 0 else a.failed + 1;
        return a.failed < most_failed;
    }
};

/// A run of drafts the GPU makes without the host between its passes (`Model.draftChain`), a place for each pass.
const Links = struct {
    /// The passes' control blocks.
    ctl: [slots - 1]Buf,
    picks: Buf,
    /// `Drawn` of the run's start (a chance of 1), then each pass's.
    drawn: Buf,
    /// The grids each pass would have, set by the host, and those it runs with, set by the pass before it.
    plan: Buf,
    grids: Buf,
    /// The token embedding's rows of the shortlist's own ids: those below `Model.draft_below`, then the specials.
    embd: Buf,
    pick: metal.Pipeline,
};

/// Activations of one forward, `Model.chunk_rows` rows each (the logits: `max_rows`).
const Scratch = struct {
    h: Buf,
    hn: Buf,
    x: Buf,
    y: Buf,
    low: Buf,
    qkvz: Buf,
    ba: Buf,
    gdn_out: Buf,
    qg: Buf,
    k_raw: Buf,
    v_raw: Buf,
    q: Buf,
    attn_out: Buf,
    /// Each query head's partial softmaxes, of `attn_splits_max` splits at most.
    attn_part: Buf,
    iq: Buf,
    ik: Buf,
    idx_q: Buf,
    scores: Buf,
    sel: Buf,
    route: Buf,
    pick: Buf,
    shared_gate: Buf,
    sh_gate: Buf,
    sh_hidden: Buf,
    sh_out: Buf,
    ex_gate: Buf,
    ex_hidden: Buf,
    ex_out: Buf,
    ngrams: Buf,
    /// The token embedding's rows of a forward's ids, then of the MTP head's (`stageEmbd`).
    embd_rows: Buf,
    emb: Buf,
    ple_key: Buf,
    ple_value: Buf,
    gv: Buf,
    gn: Buf,
    logits: Buf,
    stats: Buf,
    /// The MTP head's input rows (kernels/mtp_in.metal): floats in the row family, halfs in a chunk.
    eh: Buf,
    /// The chunk family's: x and one other input as halfs, the weight being multiplied as halfs, and a
    /// hyper-connection's weighted streams.
    xh: Buf,
    ah: Buf,
    wh: Buf,
    /// The sums over every 32 values of the rows a packed weight with minimums multiplies (kernels/mx_wide_sums.metal).
    x_sums: Buf,
    /// An MoE's (token, expert) pairs sorted by expert, where each expert's run starts, and the pairs' rows of x.
    order: Buf,
    runs: Buf,
    xg: Buf,
    /// What GatedDeltaNet's recurrence reads: q, k and v after the conv as halfs, and each value head's log decay
    /// and strength. `gdn_work` is what it works in.
    gin: Buf,
    gb: Buf,
    gdn_work: Buf,
    /// A state's `gdn` and `hist` as a chunk forward passed them at its `keep` row.
    kept_gdn: Buf,
    kept_hist: Buf,

    /// The same buffers but for those of a hyper-connection's read, which are of `max_rows` rows: for a block that runs
    /// beside another (`Model.aside`).
    fn beside(s: Scratch, dev: metal.Device, hp: Hparams) !Scratch {
        var own = s;
        own.x = try dev.buffer(max_rows * hp.dim * 4);
        own.hn = try dev.buffer(max_rows * hp.hc * hp.dim * 4);
        own.low = try dev.buffer(max_rows * (hp.low + hp.hc) * 4);
        return own;
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    file: gguf.File,
    hp: Hparams,
    /// Tokens a conversation may hold.
    ctx: usize,
    /// Tokens a chunk forward takes: as many as the memory leaves room for, at most `max_chunk_rows`.
    chunk_rows: usize = max_chunk_rows,
    dev: metal.Device,
    ker: kernels.Kernels,
    /// The mapped shards as buffers, in windows: Metal caps a buffer's length, and a shard may be longer.
    windows: []Window,
    /// PERMALLOY_REPACK (lossy): the weights quantized again at load (repack.zig), by name, in place of the pack's.
    repacked: std.StringHashMapUnmanaged(Repacked) = .empty,
    /// The weights that run packed (`mxTakes`); null: none.
    mx: ?[]const u8 = null,
    /// The weights packed for the matrix units (`mxOf`), by where the file's stand, and their bytes
    /// and the time it took, the kernels' compiling included.
    mx_packed: std.AutoHashMapUnmanaged(PackedKey, Buf) = .empty,
    mx_bytes: usize = 0,
    /// `speed_profile.bank_one`, PERMALLOY_BANK_ONE (bench).
    bank_one: bool,
    /// With `bank_one`: the MoE banks that every forward reads packed (`bankOf`), by name; the GPU does not hold
    /// the file's.
    banked: std.StringHashMapUnmanaged(Repacked) = .empty,
    mx_seconds: f64 = 0,
    /// PERMALLOY_PICK_MIN (lossy): an expert whose routing weight is under this many 1024ths is left out, and with
    /// PERMALLOY_PICK_NORM the rest weigh 1 in all again.
    pick_min: usize = 0,
    pick_norm: bool = false,
    /// PERMALLOY_TILE, PERMALLOY_TILE_MIN (bench): the leaves whose matvec runs as `dense_tile`, and from how many rows
    /// (`tiles`).
    tile: ?[]const u8 = null,
    tile_min: usize = 1,
    /// PERMALLOY_TILE_TM: the rows a tile's multiply takes (8).
    tile_tm: usize = tile_rows,
    /// PERMALLOY_TILE_LO: a tile's rows twice, the halfs and what they left out.
    tile_lo: bool = false,
    /// PERMALLOY_TWICE (bench evidence): leaves (parts of their names, by commas) whose row-family matvec or tile is
    /// dispatched a second time, the same inputs to the same output. The output does not change; the extra GPU time
    /// of a forward is what the leaf costs inside the forward (`twice`).
    twice: ?[]const u8 = null,
    /// A decode forward leaves each row's update of GatedDeltaNet's state, not the state after each row (`State.log`).
    /// The outputs are the same bits. PERMALLOY_GDN_LAZY=0 (bench) turns it off; in a variant of PERMALLOY_AB, for its forward. `settle` puts a state together (`copyState`).
    gdn_lazy: bool = false,
    settle: ?kernels.Launch = null,
    settle_ctl: ?Buf = null,
    /// PERMALLOY_ATTN_SPLITS (bench): the threadgroups a (KV head, row) of the decode attention splits its keys among,
    /// 2 to `attn_splits_max`, in place of the count chosen from the GPU's cores (0: that count).
    attn_splits: usize = 0,
    /// Every 1-D tensor and conv kernel as f32, and where each starts.
    params: Buf,
    param_at: std.StringHashMapUnmanaged(usize) = .empty,
    /// The n-gram table and the token embedding, read a row at a time.
    table: gguf.Tensor,
    /// The table's file, open for `copyNgrams` to read rows from (negative: only the mapping), its readers, and the pages
    /// they have read.
    table_fd: std.c.fd_t = -1,
    readers: usize = os.max_readers,
    table_seen: []u32 = &.{},
    /// The most tokens a prompt may be short of its end to be read by forwards of up to `slots` rows and not by a
    /// chunk (`state.Slot.prefill`).
    read_rows: usize = 0,
    embd: gguf.Tensor,
    scratch: Scratch,
    /// What the MTP head's rows of a decode forward work in when they run beside the output's readout (PERMALLOY_ASIDE).
    aside: ?Scratch = null,
    /// PERMALLOY_CHUNK_OVERLAP (bench): a second buffer beside `Scratch.wh`, for a chunk's next weight to be decoded while
    /// the one before it is multiplied (`Builder.halfsOf`). Made with the first program that asks for it.
    wh_other: ?Buf = null,
    /// The control blocks: a forward's, and the MTP head's, whose rows sit a token back in its history.
    ctl: Buf,
    head_ctl: Buf,
    inv_freq: [rope_pairs]f32,
    /// The images prompts may hold, and `<|image_pad|>`: what each of their tokens is to the n-gram hash and to
    /// the MTP head.
    images: std.ArrayList(Image) = .empty,
    image_pad: u32 = 0,
    programs: [Program.count]?[]const Step = @splat(null),
    /// The GPU has matrix units (an M5 or later): the chunk family's attention is the kernel that feeds them.
    nax: bool,
    /// The GPU's cores (0: unknown).
    cores: usize,
    /// Copies of the recurrent state a conversation holds on this machine, at most `slots`.
    slots: usize,
    /// Where `ngramRows` puts the table rows it chose.
    ngram_rows: []u64,
    /// The copies of a forward's n-gram rows, under way on other threads while the forward is encoded and its first
    /// steps run (`run` waits for them before it commits the step that reads them, `Step.staged`), and how many rows.
    /// PERMALLOY_STAGE_SERIAL (bench): copied before the forward is encoded.
    staging: os.Group = .{},
    stage_jobs: [2 * slots]StageJob = undefined,
    stage_count: usize = 0,
    /// The tokens after `ahead_of`'s own whose n-gram rows are staged, or being, before the forward that takes them:
    /// the step's token and its drafts, each once it is known (`draftChain`).
    ahead_of: ?*const State = null,
    ahead: [slots]u32 = undefined,
    ahead_n: usize = 0,
    stage_serial: bool = false,
    /// The tokens a prompt goes on with behind the chunk forward to come: the pages of their n-gram rows are read from
    /// the disk while the GPU runs that chunk (`readAhead`), not once it is done. PERMALLOY_NGRAM_AHEAD=0 (bench): not.
    to_come: struct { past: []const u32 = &.{}, ids: []const u32 = &.{} } = .{},
    reading: os.Group = .{},
    /// Its rows' places in the table, made with the first prompt of more than one chunk.
    ahead_rows: []u64 = &.{},
    ahead_count: usize = 0,
    /// PERMALLOY_PROFILE: GPU time by kernel for each program, from running every dispatch as a command
    /// buffer of its own, and the forwards counted.
    profile: ?[Program.count]std.StringArrayHashMapUnmanaged(Timing) = null,
    /// Drafts copied from the text where it repeats (`--no-copy`: none; with `--no-mtp`, no drafting at all).
    copy_drafts: bool = true,
    forwards: [Program.count]usize = @splat(0),
    /// The MTP head drafts over the output's ids below this and the specials only (0: over every id): the output
    /// projection is most of a draft's time. PERMALLOY_DRAFT_SHORT=<n> sets it, 0 turns it off.
    draft_below: usize = 0,
    /// The shortlist's ids where the trained head's file names them, by how often texts use them: `draft_below` of
    /// them, rising. An id says how early the tokenizer made a token, not how common it is: of the chance this model
    /// gives its next token in a chat that is not in English a fifth can lie on ids from 32,768 up. Empty: the ids below `draft_below`.
    draft_ids: []const u32 = &.{},
    draft_listed: std.DynamicBitSetUnmanaged = .{},
    /// The shortlist also holds the ids at or above `draft_below` that the conversation has (`State.far`), up to
    /// this many (0: none): a reply's rare tokens are mostly ones its conversation has already (a name, a path),
    /// so `draft_below` can be lower for the same drafts. PERMALLOY_DRAFT_SEEN=<n> sets it.
    draft_seen: usize = 0,
    /// The steps in tokens in which a conversation's per-token histories grow (`State.setRoom`; 0: every slot has the
    /// whole context's from the load on), and the room over the need that a slot keeps rather than give back.
    /// PERMALLOY_ROOM_STEP (bench).
    room_step: usize = default_room_step,
    room_slack: usize = 4 * default_room_step,
    /// With `draft_seen`: the head drafts over every id once more than this many ids were new to the conversation
    /// in its last `short_window` tokens (`far_news` or more: never). PERMALLOY_SEEN_FAR=<n> sets it.
    seen_far: usize = short_far,
    /// PERMALLOY_QOS=ui: the thread that runs forwards asks for the user-interactive QoS class (else it keeps its own).
    qos: bool = false,
    /// PERMALLOY_SPIN: wait for a trunk forward by polling too (see `metal.Commands.spin`); a draft always is.
    done: metal.Event,
    /// The end of a decode forward and of a draft is polled on `done`, not slept for or read off the status: by 0.06 ms
    /// sooner. PERMALLOY_WAKE.
    wake: bool = false,
    /// What keeps the GPU busy between two forwards (`commitAwake`). PERMALLOY_AWAKE.
    awake: ?Awake = null,
    /// The forwards' and drafts' command buffers whose status is not read yet (`confirm`).
    behind: Behind(metal.Commands, metal.hostSeconds) = .{},
    /// Told while a forward runs that all before it went well: the tokens picked from them may go out.
    settled: ?Settled = null,
    /// PERMALLOY_FAIL (bench).
    faults: Faults = .{},
    /// The conversation of the last forward, for a fault at the reply's end.
    last_state: ?*const State = null,
    spin: bool = false,
    /// PERMALLOY_STALLS=<ms> (bench, with PERMALLOY_TIMING): a `stall` line for each forward that waits that many ms or more
    /// past its GPU time, with the page-ins and swap-ins of the system and the major faults of this process while
    /// it waited (0: off).
    stall_ms: u64 = 0,
    /// PERMALLOY_GPU_CHAIN (bench): a step's drawn drafts are drawn on the GPU, its head passes behind each other with no
    /// wait of the host between them (`draftChain`); null: off, or no shortlist.
    links: ?Links = null,
    links_kept: ?Links = null,
    /// PERMALLOY_SCREEN=<n>: the trunk's output head in two stages, in forwards that do not ask for every logit
    /// (`whole_head`).
    screen: ?Screen = null,
    /// `screen` serves the draft head's shortlist alone (`exact_profile.head_keep`): the trunk's logits are the whole head's.
    screen_drafts: bool = false,
    /// The next forwards' logits are all exact: a request that reads more than the best of them (`api.Run.readsAll`).
    whole_head: bool = true,
    /// `links` were made: a state keeps the embedding's rows of its own ids for them (`State.far_embd`).
    gpu_chain: bool = false,
    /// PERMALLOY_EARLY (bench): the steps of a forward committed on their own, first (`default_early_steps`); 0: none.
    early_steps: usize = default_early_steps,
    /// PERMALLOY_DENSE_HALF (bench): the dense weights that chunk and wide forwards decode to halfs each time are decoded
    /// once in `warm`, by the same kernel, and kept (`dense_halfs`), if they fit the working set.
    dense_half: bool = false,
    /// While `warm` builds the forwards: `collect` lists the weights a forward would decode (`halfOf`), `use` binds
    /// their kept halfs in place of the decode.
    halfs_mode: enum { off, collect, use } = .off,
    dense_halfs: std.AutoArrayHashMapUnmanaged(HalfKey, DenseHalf) = .empty,
    /// What the load was fitted to: the room the conversations' states will take once they are made.
    fit: Fit = .{},
    /// How a decode step chooses its draft count (`Policy`). The product build always runs `.fixed`; the bench
    /// build's PERMALLOY_POLICY=stepwise selects the other. PERMALLOY_DRAFTLOG: a line per verified draft of the head
    /// (its place, its chance under the head, the head's best chance, whether it came), for the calibration of those
    /// chances.
    policy: Policy = .fixed,
    /// `.fixed`: the rows of a decode forward, its token and its drafts (`--draft-rows`): 2, one draft a step.
    draft_rows: usize = default_draft_rows,
    /// PERMALLOY_MAX_ROWS (bench): the most rows a decode forward runs, its token and drafts; 0: `slots`.
    max_rows: usize = 0,
    /// PERMALLOY_COPY (bench) or the `fast` profile: a forward whose rows are set (PERMALLOY_ROWS, the profile's `rows`)
    /// takes its drafts from the text where it repeats and a copy makes more tokens a millisecond than the head's
    /// drafts, as the `.fixed` policy does. Off, such a forward's drafts are all the head's, a pass of it each.
    copy_rows: bool = false,
    /// PERMALLOY_COPY_WINDOW (bench) or the profile's: how far back a copied draft's source may lie, in tokens.
    copy_window: usize = default_copy_window,
    /// PERMALLOY_CHAIN (bench): a step makes no more drafts once the chance that those it has all come, by the head's own
    /// chances for them, is under this (0: off). With PERMALLOY_ROWS as the most rows.
    chain: f32 = 0,
    /// PERMALLOY_LEAST (bench): `Pick.least`.
    least: f32 = 0,
    /// PERMALLOY_ROWS_ADAPT (bench): the set rows (PERMALLOY_ROWS or the profile's) are the most a decode forward takes;
    /// the slot fills only as many with the head's drafts as its measured rates and times pay for
    /// (`state.Slot.next`). Off: every such forward takes the set rows. PERMALLOY_ROWS_ADAPT=greedy: only while the
    /// drafts are not drawn (temperature 0, or PERMALLOY_SPEC=0); any other value: always.
    rows_adapt: RowsAdapt = .off,
    /// With no set rows (the `exact` profile without packed banks: `exact_profile.copy_max`; PERMALLOY_COPY_MAX in the bench build), the most
    /// rows of a forward whose drafts are copied from the text (0: `draft_rows`, as the head's drafts). A copied draft
    /// needs no pass of the head, and every draft is verified.
    copy_max: usize = 0,
    /// PERMALLOY_COPY_RESUME (bench): 1, a copy goes on from its source past what the reply changed, put in or left out
    /// (`copy.Track`); 2, the changes made are drafted too where the source has the same tokens again. 0: neither.
    copy_resume: u8 = 0,
    /// The tokens that end a turn: the server's, none until it says (`copy.Track`).
    turn_ends: [2]u32 = @splat(std.math.maxInt(u32)),
    draft_log: bool = false,
    /// Bench evidence dumps, to stderr. PERMALLOY_TWIN: before each 2-row decode forward, the same token and draft run as
    /// two 1-row forwards from the same state, and each row's logits are compared bit for bit (`state.Slot.twin`).
    /// PERMALLOY_PQLOG: a line per verified draft with p(draft), q(draft), sum min(p, q) and whether it stood
    /// (`api.Run.next`). PERMALLOY_SHORTCHECK: each shortlist draft pass is run again over the full head, and the
    /// shortlist's logits and candidates are compared with the full head's at the shortlist's ids (`shortCheck`).
    twin: bool = false,
    /// PERMALLOY_AB (`Trial`), and the last forward's GPU time and its time from the first encode to the wake, in ms.
    trial: ?Trial = null,
    /// PERMALLOY_HEAD_SCREEN=<n>: at most `head_keep` places of the shortlist have an exact score; 0: all of them.
    head_screen: ?HeadScreen = null,
    head_keep: usize = 0,
    step_trial: ?StepTrial = null,
    /// PERMALLOY_HEAD_AB (`HeadTrial`).
    head_trial: ?HeadTrial = null,
    last_gpu: ?f64 = null,
    last_run: f64 = 0,
    pq_log: bool = false,
    short_check: bool = false,
    /// PERMALLOY_CANDLOG (bench): a line per token picked with the candidates it was picked from (`api.Run.candLog`).
    cand_log: bool = false,
    /// PERMALLOY_STREAMDUMP=<fd> (bench; turns the MTP head off): the trunk's streams of every prompt chunk, written to that
    /// open file descriptor (`dumpStreams`), for training a head offline. -1: off.
    stream_dump: c_int = -1,
    /// PERMALLOY_INPUTDUMP=<fd> (bench): every fourth input of a prompt chunk's dense weights, written to that open file
    /// descriptor (`dumpInput`), for rounding those weights offline (tools/dense_weights.py). -1: off.
    input_dump: c_int = -1,
    /// Speculative sampling above temperature 0 (`sample.Sampler.speculate`): PERMALLOY_SPEC=0 keeps greedy drafts that
    /// stand only when the row's own draw gives them.
    speculative: bool = true,
    /// PERMALLOY_TIMING's reference: the output projection alone, one row, the weight read once (`reference`).
    reference_steps: ?[]const Step = null,
    /// PERMALLOY_ROWS (benchmarks only): a comma-separated list of row counts the decode forwards run in turn, the token
    /// and the head's drafts (empty: the slot's own plan).
    force_rows: [8]u8 = @splat(0),
    force_count: usize = 0,
    force_at: usize = 0,
    /// PERMALLOY_SHARE: per layer and decode forward of m rows, how many distinct experts the rows pick, counted on the GPU:
    /// share_counts[m * 64 + distinct].
    share: ?Buf = null,
    /// PERMALLOY_WIDE (bench) or the speed profile's `wide`: the most rows a wide copy round reads out, the token and the
    /// drafts copied from the text where it repeats (0: no wide rounds). Such a round runs on the chunk family's
    /// kernels (`Program.wide`), each of its last rows read out to logits (`forwardWide`); `state.Slot.next` decides
    /// when. Only where there are matrix units: the output head over the rows is `dense_tile`.
    wide: usize = 0,
    /// PERMALLOY_WIDE_TM: the rows of a tile of the output head in a wide readout (64): the head's weight is read once a
    /// tile. A row's logits are the same whatever the tile (tests/quants.zig).
    wide_tm: usize = 64,
    /// PERMALLOY_MOE_SMALL_TILE (bench): the rows of an expert's tile in a short chunk or a wide round, where an expert
    /// gets few of the rows: 8, 16, 32 or 64. 0: as `program` picks it (64 with matrix units, else 8).
    moe_small_tile: usize = 0,
    /// PERMALLOY_WIDE_TWIN (bench evidence): before each wide round, its read-out rows run on the row family from the same
    /// state too, and each row's logits are compared with the wide round's (`state.Slot.wideTwin`).
    wide_twin: bool = false,
    /// A wide readout's control block: its `n` is the rows read out. And where `Program.wide`'s readout starts.
    wide_ctl: Buf,
    wide_readout_at: usize = 0,
    /// Rows of logits the scratch holds: `max_rows`, or a wide readout's tiles.
    logit_rows: usize = max_rows,

    /// `ctx`: the longest conversation to make room for, in tokens. `mtp`: use the MTP head if the pack has one.
    /// `ple`: optional n-gram table GGUF overriding shard 2 (otherwise auto-resolved).
    /// `ctx`: tokens a conversation may hold, null for as many as `fit` leaves room for (`default_ctx` at most).
    pub fn load(gpa: std.mem.Allocator, path: []const u8, ctx: ?usize, mtp: bool, ple: ?[]const u8, fit: Fit) !*Model {
        var phase = os.nowNs();
        var file = try gguf.File.openWithPle(gpa, path, ple);
        errdefer file.deinit();
        var hp = try check(&file);
        // PERMALLOY_STREAMDUMP: the head's block would write over the streams it dumps (`Builder.head`).
        hp.mtp = hp.mtp and mtp and knob("PERMALLOY_STREAMDUMP") == null;
        // PERMALLOY_PICKS (lossy): the experts a token takes, fewer than the model was trained with.
        if (knob("PERMALLOY_PICKS")) |v| hp.picks = @min(hp.picks, std.fmt.parseInt(usize, std.mem.span(v), 10) catch hp.picks);
        try shapes.tensors(&file, hp);
        const dev = try metal.Device.init();
        const table = file.tensors.get("per_layer_token_embd.weight").?;
        const embd = file.tensors.get("token_embd.weight").?;
        if (ctx) |n| if (n == 0 or n > most_ctx) {
            std.debug.print("a context of {d} tokens: --ctx takes 1 to {d}\n", .{ n, most_ctx });
            return error.BadContext;
        };
        var tuning = Tuning.resolve(true);
        loadPhase("open the file and the GPU", &phase);

        const md = try gpa.create(Model);
        md.* = .{
            .gpa = gpa,
            .file = file,
            .hp = hp,
            .ctx = ((ctx orelse default_ctx) + hp.compress - 1) / hp.compress * hp.compress,
            .dev = dev,
            .ker = try kernels.Kernels.init(gpa, dev),
            .windows = &.{},
            .done = try dev.event(),
            .params = undefined,
            .table = table,
            .embd = embd,
            .scratch = undefined,
            .ctl = try dev.hostBuffer(@sizeOf(Ctl)),
            .head_ctl = try dev.hostBuffer(@sizeOf(Ctl)),
            .wide_ctl = try dev.hostBuffer(@offsetOf(Ctl, "ids")),
            .inv_freq = undefined,
            .nax = undefined,
            .cores = dev.cores(),
            .bank_one = tuning.bank_one,
            .slots = if (dev.recommendedMaxWorkingSetSize() >= slots_memory) slots else few_slots,
            .ngram_rows = try gpa.alloc(u64, max_chunk_rows * hp.ple_heads),
            .profile = if (os.setting("PERMALLOY_PROFILE") != null) @splat(.empty) else null,
            .share = if (knob("PERMALLOY_SHARE") != null) try dev.hostBuffer((slots + 1) * 64 * 4) else null,
        };
        if (md.share) |b| @memset(b.bytes(), 0);
        {
            // The trial waits for Metal's compiler, and this for the disk: side by side.
            var trial: ?std.Thread = std.Thread.spawn(.{}, tryUnits, .{ md, tuning }) catch null;
            defer if (trial) |t| t.join();
            if (trial == null) md.tryUnits(tuning);
            // Whether the GPU holds the file's expert banks hangs on the trial.
            if (tuning.bank_one) if (trial) |t| {
                t.join();
                trial = null;
            };
            try md.wrapShards();
            loadPhase("map and touch the weights", &phase);
        }
        md.nax = dev.matrixUnits();
        try md.packBanks();
        tuning = Tuning.resolve(md.banked.count() != 0);
        loadPhase("wait for the trial of the matrix units", &phase);
        // Only where the specials start at `special_from`, as in this tokenizer.
        if (hp.mtp and hp.vocab > special_from and hp.vocab - special_from <= 512) {
            md.draft_below = tuning.draft_below orelse draft_below_default;
            md.draft_seen = tuning.draft_seen;
            md.seen_far = tuning.seen_far;
            if (md.draft_below >= special_from) md.draft_below = 0;
            if (md.draft_below == 0) md.draft_seen = 0;
        }
        if (knob("PERMALLOY_ROOM_STEP")) |v| {
            const step = std.fmt.parseInt(usize, std.mem.span(v), 10) catch default_room_step;
            md.room_step = std.mem.alignForward(usize, step, hp.compress);
            md.room_slack = 4 * md.room_step;
        }
        md.qos = if (knob("PERMALLOY_QOS")) |v| std.mem.eql(u8, std.mem.span(v), "ui") else false;
        md.spin = knob("PERMALLOY_SPIN") != null;
        if (knob("PERMALLOY_STALLS")) |v| md.stall_ms = std.fmt.parseInt(u64, std.mem.span(v), 10) catch 0;
        md.dense_half = knob("PERMALLOY_DENSE_HALF") != null;
        md.stage_serial = knob("PERMALLOY_STAGE_SERIAL") != null;
        if (knob("PERMALLOY_EARLY")) |v| md.early_steps = std.fmt.parseInt(usize, std.mem.span(v), 10) catch default_early_steps;
        if (knob("PERMALLOY_MAX_ROWS")) |v| md.max_rows = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        if (knob("PERMALLOY_ROWS_ADAPT")) |v| md.rows_adapt = if (std.mem.eql(u8, std.mem.span(v), "greedy")) .greedy else .always;
        if (knob("PERMALLOY_COPY_RESUME")) |v| md.copy_resume = std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0;
        if (knob("PERMALLOY_POLICY")) |v| md.policy = std.meta.stringToEnum(Policy, std.mem.span(v)) orelse .fixed;
        md.draft_log = knob("PERMALLOY_DRAFTLOG") != null;
        md.twin = knob("PERMALLOY_TWIN") != null;
        md.table_fd = std.c.open(md.file.paths[table.shard], .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        md.read_rows = @max(md.slots, if (knob("PERMALLOY_READ_ROWS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else if (md.nax) @as(usize, short_read) else 0);
        md.table_seen = try gpa.alloc(u32, os.seenWords(table.data.len));
        @memset(md.table_seen, 0);
        if (knob("PERMALLOY_NGRAM_READERS")) |v| md.readers = std.fmt.parseInt(usize, std.mem.span(v), 10) catch os.max_readers;
        if (knob("PERMALLOY_AB")) |v| md.trial = try Trial.init(gpa, std.mem.span(v));
        if (knob("PERMALLOY_STEP_AB")) |v| md.step_trial = .{ .variants = try Trial.parse(gpa, std.mem.span(v)) };
        if (knob("PERMALLOY_HEAD_AB")) |v| md.head_trial = try HeadTrial.init(gpa, std.mem.span(v));
        md.pq_log = knob("PERMALLOY_PQLOG") != null;
        md.short_check = knob("PERMALLOY_SHORTCHECK") != null;
        md.cand_log = knob("PERMALLOY_CANDLOG") != null;
        if (knob("PERMALLOY_INPUTDUMP")) |v| md.input_dump = std.fmt.parseInt(c_int, std.mem.span(v), 10) catch -1;
        if (knob("PERMALLOY_STREAMDUMP")) |v| md.stream_dump = std.fmt.parseInt(c_int, std.mem.span(v), 10) catch -1;
        if (knob("PERMALLOY_SPEC")) |v| md.speculative = !std.mem.eql(u8, std.mem.span(v), "0");
        md.chain = tuning.chain;
        md.least = tuning.least;
        md.copy_rows = tuning.copy_rows;
        md.copy_window = tuning.copy_window;
        md.copy_max = tuning.copy_max;
        md.force_rows = tuning.force_rows;
        md.force_count = tuning.force_count;
        md.tile = tuning.tile;
        md.tile_min = tuning.tile_min;
        md.mx = tuning.mx;
        md.wide = tuning.wide;
        if (knob("PERMALLOY_WIDE_TM")) |v| md.wide_tm = std.fmt.parseInt(usize, std.mem.span(v), 10) catch md.wide_tm;
        if (knob("PERMALLOY_MOE_SMALL_TILE")) |v| {
            const want = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
            md.moe_small_tile = switch (want) {
                8, 16, 32, 64 => want,
                else => 0,
            };
        }
        md.wide_twin = knob("PERMALLOY_WIDE_TWIN") != null;
        // A tile of 8 to 64 rows, in eights; a round of more rows than a slot drafts, at most `max_wide`.
        md.wide_tm = std.math.clamp(md.wide_tm / 8 * 8, 8, 64);
        if (md.wide != 0) md.wide = std.math.clamp(md.wide, slots + 1, max_wide);
        if (md.wide != 0 and !md.nax) {
            std.debug.print("wide rounds need matrix units: off\n", .{});
            md.wide = 0;
        }
        if (md.wide != 0) md.logit_rows = @max(max_rows, (md.wide + md.wide_tm - 1) / md.wide_tm * md.wide_tm);
        clock.on = os.setting("PERMALLOY_TIMING") != null;
        for (&md.inv_freq, 0..) |*f, i| {
            f.* = 1.0 / std.math.pow(f32, @floatCast(hp.theta), @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(hp.rope)));
        }
        if (knob("PERMALLOY_PICK_MIN")) |v| md.pick_min = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        md.pick_norm = knob("PERMALLOY_PICK_NORM") != null;
        if (knob("PERMALLOY_TILE_TM")) |v| md.tile_tm = std.fmt.parseInt(usize, std.mem.span(v), 10) catch tile_rows;
        md.tile_lo = knob("PERMALLOY_TILE_LO") != null;
        md.gdn_lazy = !turnedOff("PERMALLOY_GDN_LAZY");
        if (knob("PERMALLOY_ATTN_SPLITS")) |v| md.attn_splits = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        if (knob("PERMALLOY_TWICE")) |v| md.twice = std.mem.span(v);
        loadPhase("the settings", &phase);
        const patch: ?TrainedHead = if (tuning.head_file and md.hp.mtp) try md.trainedHead(path) else null;
        md.screen_drafts = tuning.screen == 0 and tuning.screen_drafts and tuning.head_keep != 0 and md.draft_below != 0;
        if (tuning.screen != 0 or md.screen_drafts) try md.makeScreen(if (md.screen_drafts) speed_profile.screen else tuning.screen);
        // The file's ids need the two stages, and a shortlist that no setting asks for by its size.
        if (patch) |p| if (md.draft_below != 0 and md.screen != null and tuning.head_keep != 0 and knob("PERMALLOY_DRAFT_SHORT") == null) try md.listDrafts(p.ids);
        try md.makeHeadScreen(tuning.head_keep);
        loadPhase("the output head at 2 bits", &phase);
        try md.repackWeights(tuning.repack orelse "");
        loadPhase("repack", &phase);
        if (patch) |p| try md.trainedMatrices(p);
        if (knob("PERMALLOY_WEIGHTS")) |v| {
            var files = std.mem.tokenizeScalar(u8, std.mem.span(v), ',');
            while (files.next()) |other| try md.otherWeights(other);
        } else if (weights_file) |other| try md.otherWeights(other);
        try md.loadParams();
        if (patch) |p| try md.trainedNorms(p);
        loadPhase("params", &phase);
        // Before the context is fitted: what it takes is not free.
        md.wake = tuning.wake;
        if (tuning.awake != 0 and ((md.nax and md.cores == 20) or knob("PERMALLOY_AWAKE") != null)) {
            const p = try md.ker.get("keep_awake", &.{.{ .name = "ROUNDS", .value = tuning.awake }});
            try p.check(metal.Arg.mask(2), .{ 1, 1, 1 });
            md.awake = .{ .pipeline = p, .marks = .{ try md.dev.buffer(16), try md.dev.buffer(16) }, .to = try md.dev.buffer(16) };
        }
        if (tuning.gpu_chain) try md.makeLinks();
        loadPhase("the draft chain's buffers", &phase);
        try md.packWeights();
        loadPhase("pack for the matrix units", &phase);
        // PERMALLOY_DENSE_HALF: the context and the chunk leave room for the kept halfs.
        var fitted = fit;
        if (md.dense_half) fitted.extra += md.denseHalfBound();
        const outside = fitted.extra;
        // What the scratch takes beside its rows, the logits of a wide round above all.
        if (fitsWhole()) fitted.extra += try md.scratchBytes(0);
        if (ctx == null) md.fitCtx(fitted);
        try md.fitChunkRows(fitted);
        md.fit = fit;
        try md.allocScratch();
        loadPhase("scratch", &phase);
        const swept = table.data.len + embd.data.len;
        const held = dev.currentAllocatedSize() + outside + fit.conversations * State.bytes(md);
        if (held > dev.recommendedMaxWorkingSetSize()) std.debug.print("memory: the model takes up to {d:.1} GB and this Mac's GPU holds {d:.1} GB: it may run very slowly; {s}\n", .{
            @as(f64, @floatFromInt(held)) / 1e9,                                                                                                                              @as(f64, @floatFromInt(dev.recommendedMaxWorkingSetSize())) / 1e9,
            if (ctx != null and ctx.? > min_ctx) @as([]const u8, "a smaller --ctx or fewer --slots take less") else "fewer --slots, --no-vision or a smaller pack take less",
        });
        const sweep = fit.warm_table and tableFits(dev.recommendedMaxWorkingSetSize(), held, swept);
        std.debug.print("n-gram table: {s}\n", .{if (sweep) "read into the file cache in the background" else if (fit.warm_table) "read from disk as needed, the memory does not hold it beside the model" else "read from disk as needed (--no-warm)"});
        if (sweep) {
            // Its rows are copies from memory then.
            if (knob("PERMALLOY_NGRAM_READERS") == null) md.readers = 0;
            (try std.Thread.spawn(.{}, warmTable, .{md})).detach();
        }
        return md;
    }

    const RepackClass = struct {
        name: []const u8,
        leaves: []const []const u8,

        fn has(c: RepackClass, leaf: []const u8) bool {
            for (c.leaves) |l| if (std.mem.eql(u8, l, leaf)) return true;
            return false;
        }
    };
    const repack_classes = [_]RepackClass{
        .{ .name = "hcup", .leaves = &.{ "hc_attn_up.weight", "hc_ffn_up.weight" } },
        .{ .name = "hcdown", .leaves = &.{ "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight" } },
        .{ .name = "shexp", .leaves = &.{ "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" } },
        .{ .name = "router", .leaves = &.{"ffn_gate_inp.weight"} },
        .{ .name = "kv", .leaves = &.{ "attn_k.weight", "attn_v.weight" } },
        .{ .name = "idx", .leaves = &.{ "indexer.k_proj.weight", "indexer.q_proj.weight" } },
        .{ .name = "out", .leaves = &.{"output.weight"} },
        .{ .name = "qkv", .leaves = &.{"attn_qkv_gate.weight"} },
        .{ .name = "q", .leaves = &.{"attn_q.weight"} },
        .{ .name = "ssm", .leaves = &.{"ssm_out.weight"} },
        .{ .name = "attnout", .leaves = &.{"attn_output.weight"} },
    };

    /// The types the weight `leaf` may run as: the file's, bf16 for a router of floats, what `spec` makes of it
    /// (`repackWeights`), and where a head of its own may stand in for it (`trained`, `trainedHead`), those that run
    /// packed of the types such a head may have. `other`: a file of weights may replace it (`otherWeights`), at 4 or 8 bits.
    fn typesOf(leaf: []const u8, own: quants.GgmlType, spec: []const u8, trained: bool, other: bool, out: *[7]quants.GgmlType) []const quants.GgmlType {
        out[0] = own;
        var n: usize = 1;
        if (own == .f32 and std.mem.eql(u8, leaf, "ffn_gate_inp.weight")) {
            out[n] = .bf16;
            n += 1;
        }
        var pairs = std.mem.tokenizeScalar(u8, spec, ',');
        while (pairs.next()) |pair| {
            const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
            const ty = std.meta.stringToEnum(quants.GgmlType, pair[eq + 1 ..]) orelse continue;
            for (repack_classes) |c| if (repack.makes(ty) and std.mem.eql(u8, c.name, pair[0..eq]) and c.has(leaf)) {
                // The last of a list that names a class more than once.
                out[@min(n, 2)] = ty;
                n = @min(n + 1, 3);
            };
        }
        if (trained) for ([_]quants.GgmlType{ .q8_0, .q4_1, .bf16 }) |ty| if (std.mem.indexOfScalar(quants.GgmlType, out[0..n], ty) == null) {
            out[n] = ty;
            n += 1;
        };
        if (other) for ([_]quants.GgmlType{ .i4s, .q8_0 }) |ty| if (std.mem.indexOfScalar(quants.GgmlType, out[0..n], ty) == null) {
            out[n] = ty;
            n += 1;
        };
        return out[0..n];
    }

    /// Runs each form the matrix units are to take here once against the plain kernels (src/units.zig). A form that gives
    /// other numbers or does not run turns the units off to the end of the process, but for the packed expert banks: where
    /// all else passes without them, only they are left, and the GPU holds the file's banks (`bank_one`). PERMALLOY_NO_UNITS
    /// (bench): leaves the units.
    fn tryUnits(md: *Model, tuning: Tuning) void {
        if (!md.dev.matrixUnits()) return;
        const from = os.nowNs();
        const Forms = struct {
            md: *Model,
            tuning: Tuning,
            pub fn differ(f: @This(), banks: bool) !?[]const u8 {
                return f.md.unitsDiffer(f.tuning, banks);
            }
        };
        const fault: UnitsFault = if (knob("PERMALLOY_NO_UNITS") != null) .{ .units = "PERMALLOY_NO_UNITS" } else unitsFault(Forms{ .md = md, .tuning = tuning }, md.banksOne());
        if (os.setting("PERMALLOY_TIMING") != null) std.debug.print("timing load: the trial of the matrix units, beside the weights: {d} ms\n", .{(os.nowNs() - from) / std.time.ns_per_ms});
        if (fault.units) |what| {
            std.debug.print("matrix units: a trial against the plain kernels failed ({s}): not used, a prompt is read slower\n", .{what});
            md.dev.leaveUnits();
        } else if (fault.banks) |what| {
            std.debug.print("matrix units: a trial of the packed expert banks failed ({s}): the file's banks are used in their place, a reply is slower\n", .{what});
            md.bank_one = false;
        }
    }

    /// What of the matrix units' forms failed its trial: the packed expert banks alone, or something else.
    const UnitsFault = struct { banks: ?[]const u8 = null, units: ?[]const u8 = null };

    /// Tries `forms.differ`, with the banks' forms where they are to run (`banks`), and after a failure without them.
    fn unitsFault(forms: anytype, banks: bool) UnitsFault {
        const first = (forms.differ(banks) catch |e| @as(?[]const u8, @errorName(e))) orelse return .{};
        if (!banks) return .{ .units = first };
        const rest = forms.differ(false) catch |e| @as(?[]const u8, @errorName(e));
        return if (rest) |what| .{ .units = what } else .{ .banks = first };
    }

    /// `units.differs` for the packed forms of the weights as they will run, those of the expert banks `with_banks`.
    fn unitsDiffer(md: *Model, tuning: Tuning, with_banks: bool) !?[]const u8 {
        const gpa = md.gpa;
        const ker = &md.ker;
        const hp = md.hp;
        var head: [16]u8 = undefined;
        const mtp = try std.fmt.bufPrint(&head, "blk.{d}.", .{hp.layers});
        var forms: std.ArrayList(units.Weight) = .empty;
        defer forms.deinit(gpa);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        if (tuning.mx) |list| for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (t.n_dims != 2 or isParam(name, t)) continue;
            const leaf = if (std.mem.startsWith(u8, name, "blk.")) name[std.mem.indexOfScalarPos(u8, name, 4, '.').? + 1 ..] else name;
            if (!mxTakes(list, leaf, max_rows)) continue;
            var types: [7]quants.GgmlType = undefined;
            const own_head = std.mem.startsWith(u8, name, mtp);
            const other = !own_head and (weights_file != null or knob("PERMALLOY_WEIGHTS") != null);
            for (typesOf(leaf, t.ty, tuning.repack orelse "", tuning.head_file and hp.mtp and own_head, other, &types)) |ty| {
                var w = units.Weight{ .ty = ty, .k = @intCast(t.dims[0]), .rows = @intCast(t.elems() / t.dims[0]), .data = t.data, .hc = std.mem.startsWith(u8, leaf, "hc_") and std.mem.endsWith(u8, leaf, "_up.weight") };
                if (!ker.packs(ty, w.k)) continue;
                const group = kernels.Kernels.mxGroup(ty, w.rows);
                for (forms.items) |f| {
                    if (f.ty == ty and f.hc == w.hc and kernels.Kernels.mxGroup(f.ty, f.rows) == group) break;
                } else {
                    if (ty != t.ty) {
                        const n = units.taken(w) * (if (w.hc) hp.hc else 1) * w.k;
                        const floats = try arena.allocator().alloc(f32, n);
                        try quants.dequantize(t.ty, t.data[0 .. n / t.ty.blockElems() * t.ty.blockBytes()], floats);
                        const made = try arena.allocator().alloc(u8, n / ty.blockElems() * ty.blockBytes());
                        repack.quantize(ty, floats, made);
                        w.data = made;
                    }
                    try forms.append(gpa, w);
                }
            }
        };
        var banks: std.ArrayList(units.Bank) = .empty;
        defer banks.deinit(gpa);
        if (with_banks) for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (!md.banksOnly(name, t) or std.mem.endsWith(u8, name, "ffn_up_exps.weight")) continue;
            var other: [64]u8 = undefined;
            const cut = std.mem.lastIndexOf(u8, name, "ffn_").?;
            const up = if (std.mem.endsWith(u8, name, "ffn_gate_exps.weight")) md.file.tensors.get(try std.fmt.bufPrint(&other, "{s}ffn_up_exps.weight", .{name[0..cut]})).?.data else null;
            for (banks.items) |b| {
                if (b.ty == t.ty and (b.up == null) == (up == null)) break;
            } else try banks.append(gpa, .{ .ty = t.ty, .k = @intCast(t.dims[0]), .data = t.data, .up = up });
        };
        return units.differs(gpa, ker, forms.items, banks.items, hp.hc, hp.dim, (tuning.screen != 0 or tuning.screen_drafts) and ker.coarsens(hp.dim));
    }

    /// Whether `table` bytes stay in the file cache of a machine whose GPU may hold `working_set` bytes, beside the
    /// `held` bytes of the weights, the buffers and the conversations. A sweep of a table that does not fit would push
    /// other programs' pages out, and its own.
    fn tableFits(working_set: u64, held: u64, table: u64) bool {
        return held +| table <= working_set;
    }

    /// Every shard a kernel reads from as no-copy buffers over its mapping, its pages touched once here so the
    /// first forward does not pay for them. A window ends between two tensors, so none is split.
    /// The n-gram table's rows and the token embedding's are copied from the mapping (the embedding stays if it is
    /// the output head too), and an MTP head left off is not wrapped: the GPU holds what it reads, and no more.
    fn wrapShards(md: *Model) !void {
        var head: [16]u8 = undefined;
        const mtp = try std.fmt.bufPrint(&head, "blk.{d}.", .{md.hp.layers});
        const tied = !md.file.tensors.contains("output.weight");
        const page = std.heap.pageSize();
        const cap = md.dev.maxBufferLength() / page * page;
        var spans: std.ArrayList(Span) = .empty;
        defer spans.deinit(md.gpa);
        var windows: std.ArrayList(Window) = .empty;
        var touched: u64 = 0;
        for (md.file.maps, 0..) |map, shard| {
            spans.clearRetainingCapacity();
            for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
                if (t.shard != shard or std.mem.eql(u8, name, "per_layer_token_embd.weight")) continue;
                if ((!tied and std.mem.eql(u8, name, "token_embd.weight")) or (!md.hp.mtp and std.mem.startsWith(u8, name, mtp))) continue;
                if (md.banksOnly(name, t)) continue;
                try spans.append(md.gpa, .{ .start = @intCast(t.offset), .end = @intCast(t.offset + t.data.len) });
            }
            std.mem.sort(Span, spans.items, {}, Span.before);
            var i: usize = 0;
            while (i < spans.items.len) {
                // The mapping covers whole pages: its last one reads as zeros past the file's end.
                const start = spans.items[i].start / page * page;
                var end = (spans.items[i].end + page - 1) / page * page;
                i += 1;
                while (i < spans.items.len and (!md.banksOne() or spans.items[i].start < end + page) and (spans.items[i].end + page - 1) / page * page - start <= cap) : (i += 1) end = @max(end, (spans.items[i].end + page - 1) / page * page);
                try windows.append(md.gpa, .{ .shard = @intCast(shard), .start = start, .end = end, .buf = try md.dev.bufferNoCopy(@alignCast(map.ptr[start..end])) });
                var at = start;
                while (at < map.len and at < end) : (at += page) touched += map[at];
            }
        }
        md.windows = try windows.toOwnedSlice(md.gpa);
        std.mem.doNotOptimizeAway(touched);
    }

    /// `spec`: class=type pairs by commas, as "hcup=q5_1,shexp=q4_1,router=q8_0". The classes: hcup and hcdown (a
    /// hyper-connection's two projections), shexp (the shared expert), router, kv (full attention's keys and
    /// values), idx (the indexer's projections), out (the output head, the MTP head's shortlist with it), qkv and ssm (linear
    /// attention's two large ones), q and attnout (full attention's query and output). A router the
    /// spec does not name and that the pack holds as f32 becomes bf16 where that keeps every value (`repack.fitsBf16`):
    /// half the bytes for the same outputs. PERMALLOY_ROUTER_BF16=0 (bench) leaves it.
    fn repackWeights(md: *Model, spec: []const u8) !void {
        var head: [16]u8 = undefined;
        const mtp = try std.fmt.bufPrint(&head, "blk.{d}.", .{md.hp.layers});
        var jobs: std.ArrayList(RepackJob) = .empty;
        defer jobs.deinit(md.gpa);
        const Start = struct { name: []const u8, at: usize, ty: quants.GgmlType };
        var starts: std.ArrayList(Start) = .empty;
        defer starts.deinit(md.gpa);
        var total: usize = 0;
        var before: usize = 0;
        var pairs = std.mem.tokenizeScalar(u8, spec, ',');
        while (pairs.next()) |pair| {
            const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return error.BadRepack;
            const ty = std.meta.stringToEnum(quants.GgmlType, pair[eq + 1 ..]) orelse return error.BadRepack;
            if (!repack.makes(ty)) return error.BadRepack;
            const class = for (repack_classes) |c| {
                if (std.mem.eql(u8, c.name, pair[0..eq])) break c;
            } else return error.BadRepack;
            for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
                if (!md.hp.mtp and std.mem.startsWith(u8, name, mtp)) continue;
                const leaf = if (std.mem.startsWith(u8, name, "blk.")) name[std.mem.indexOfScalarPos(u8, name, 4, '.').? + 1 ..] else name;
                const n: usize = @intCast(t.elems());
                if (!class.has(leaf) or t.ty == ty or t.dims[0] % ty.blockElems() != 0 or t.dims[0] % t.ty.blockElems() != 0) continue;
                // A large tensor in pieces of whole blocks of both types, so that the cores share it.
                const piece: usize = 1 << 20;
                var from: usize = 0;
                while (from < n) : (from += piece) {
                    const count = @min(piece, n - from);
                    try jobs.append(md.gpa, .{ .name = name, .t = t, .ty = ty, .from = from, .count = count, .at = total + from / ty.blockElems() * ty.blockBytes() });
                }
                try starts.append(md.gpa, .{ .name = name, .at = total, .ty = ty });
                total += (n / ty.blockElems() * ty.blockBytes() + 63) / 64 * 64;
                before += t.data.len;
            }
        }
        var exact: usize = 0;
        if (!turnedOff("PERMALLOY_ROUTER_BF16")) for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (!std.mem.startsWith(u8, name, "blk.") or !std.mem.endsWith(u8, name, ".ffn_gate_inp.weight") or t.ty != .f32) continue;
            if (!md.hp.mtp and std.mem.startsWith(u8, name, mtp)) continue;
            const named = for (starts.items) |s| {
                if (std.mem.eql(u8, s.name, name)) break true;
            } else false;
            if (named or !repack.fitsBf16(t.data)) continue;
            const n: usize = @intCast(t.elems());
            try jobs.append(md.gpa, .{ .name = name, .t = t, .ty = .bf16, .from = 0, .count = n, .at = total });
            try starts.append(md.gpa, .{ .name = name, .at = total, .ty = .bf16 });
            total += (2 * n + 63) / 64 * 64;
            before += t.data.len;
            exact += 1;
        };
        if (jobs.items.len == 0) return;
        const t0 = os.nowNs();
        const buf = try md.dev.hostBuffer(total);
        var ctx = RepackCtx{ .jobs = jobs.items, .dst = buf.bytes() };
        os.parallelFor(jobs.items.len, &ctx, RepackCtx.work);
        md.dev.publish(buf, 0, total);
        for (starts.items) |j| try md.repacked.put(md.gpa, j.name, .{ .buf = buf, .off = j.at, .ty = j.ty });
        std.debug.print("repack {s}: {d} tensors ({d} routers as bf16, their values the same), {d:.1} MB -> {d:.1} MB, {d:.2} s\n", .{
            if (spec.len != 0) spec else "-", starts.items.len, exact, @as(f64, @floatFromInt(before)) / 1e6, @as(f64, @floatFromInt(total)) / 1e6, @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e9,
        });
    }

    /// The MTP head trained for the pack at `path`: the file of the pack's name and `.head` beside it. Its matrices stand
    /// in for the pack's from here on, its norms from `trainedNorms` on. Null, with a line that says why, where the file is
    /// missing, damaged or made for another pack: the pack's own head runs. PERMALLOY_HEAD_FILE (bench): another file, or 0
    /// for the pack's own head.
    fn trainedHead(md: *const Model, path: []const u8) !?TrainedHead {
        var buf_name: [16]u8 = undefined;
        const mtp = try std.fmt.bufPrint(&buf_name, "blk.{d}.", .{md.hp.layers});
        var buf_path: [std.fs.max_path_bytes]u8 = undefined;
        const file = if (knob("PERMALLOY_HEAD_FILE")) |v| std.mem.span(v) else try headPath(&buf_path, path);
        if (std.mem.eql(u8, file, "0")) return null;
        const patch = openHead(md.gpa, file, &md.file.tensors, mtp) catch |e| {
            if (e == error.OutOfMemory) return e;
            std.debug.print("draft head: the pack's own ({s})\n", .{whyNoHead(e)});
            return null;
        };
        return patch;
    }

    fn whyNoHead(e: anyerror) []const u8 {
        return switch (e) {
            // A sandbox may answer for a file that is not there as for one it does not let be read.
            error.FileNotFound, error.AccessDenied => "no trained head that can be opened beside the pack",
            error.OtherPack => "the trained head beside it was made for another pack",
            else => "the trained head beside it cannot be read",
        };
    }

    /// The trained head's matrices over the pack's.
    fn trainedMatrices(md: *Model, patch: TrainedHead) !void {
        var total: usize = 0;
        for (patch.names[0..patch.n], patch.tensors[0..patch.n]) |name, t| {
            if (!isParam(name, t)) total += (t.data.len + 63) / 64 * 64;
        }
        const buf = try md.dev.hostBuffer(@max(64, total));
        var at: usize = 0;
        for (patch.names[0..patch.n], patch.tensors[0..patch.n]) |name, t| {
            if (isParam(name, t)) continue;
            @memcpy(buf.bytes()[at..][0..t.data.len], t.data);
            try md.repacked.put(md.gpa, name, .{ .buf = buf, .off = at, .ty = t.ty });
            at += (t.data.len + 63) / 64 * 64;
        }
        md.dev.publish(buf, 0, total);
        std.debug.print("draft head: the one trained for this pack, {d:.0} MB\n", .{@as(f64, @floatFromInt(total)) / 1e6});
    }

    /// PERMALLOY_WEIGHTS (bench): files, separated by commas, whose tensors stand in for the pack's: u32 magic ("OWT1"), u32
    /// count, then a tensor each: u32 bytes of the name, u32 type, u64 bytes of data, the name, the data.
    fn otherWeights(md: *Model, path: []const u8) !void {
        md.putWeights(path) catch |e| {
            std.debug.print("weights file {s}: {s}\n", .{ path, @errorName(e) });
            return e;
        };
    }

    fn putWeights(md: *Model, path: []const u8) !void {
        const bytes = try os.readFile(md.gpa, path);
        defer md.gpa.free(bytes);
        if (bytes.len < 8 or std.mem.readInt(u32, bytes[0..4], .little) != 0x3154574f) return error.BadWeights;
        const count: usize = std.mem.readInt(u32, bytes[4..8], .little);
        if (count > md.file.tensors.count()) return error.BadWeights;
        const buf = try md.dev.hostBuffer(bytes.len + 64 * count);
        var from: usize = 8;
        var at: usize = 0;
        var was: usize = 0;
        for (0..count) |_| {
            const w = try nextWeight(bytes, &from, &md.file.tensors);
            if (!standsIn(w.name, md.file.tensors.get(w.name).?, md.banked.contains(w.name))) {
                std.debug.print("weights file: {f} is read from the pack alone, the file's would never run\n", .{os.plain(w.name)});
                return error.BadWeights;
            }
            @memcpy(buf.bytes()[at..][0..w.data.len], w.data);
            try md.repacked.put(md.gpa, w.name, .{ .buf = buf, .off = at, .ty = w.ty });
            was += w.was;
            at += (w.data.len + 63) / 64 * 64;
        }
        if (from != bytes.len) return error.BadWeights;
        md.dev.publish(buf, 0, at);
        std.debug.print("weights of {s}: {d:.1} MB for {d:.1} MB\n", .{ std.fs.path.basename(path), @as(f64, @floatFromInt(at)) / 1e6, @as(f64, @floatFromInt(was)) / 1e6 });
    }

    /// Whether the forward reads a weights file's copy of this tensor. Not of those `loadParams` takes from the pack, of the
    /// two tables whose rows the CPU copies from it, nor of a bank packed from it (`banked`).
    fn standsIn(name: []const u8, t: gguf.Tensor, banked: bool) bool {
        return !banked and !isParam(name, t) and !std.mem.eql(u8, name, "token_embd.weight") and !std.mem.eql(u8, name, "per_layer_token_embd.weight");
    }

    /// The weight at `from` of a weights file, which then stands at the next one; `name` is the pack's own copy of it.
    fn nextWeight(bytes: []const u8, from: *usize, known: anytype) !struct { name: []const u8, ty: quants.GgmlType, data: []const u8, was: usize } {
        if (bytes.len - from.* < 16) return error.BadWeights;
        const head = bytes[from.*..][0..16];
        const n: usize = std.mem.readInt(u32, head[0..4], .little);
        const ty = std.enums.fromInt(quants.GgmlType, std.mem.readInt(u32, head[4..8], .little)) orelse return error.BadWeights;
        const len = std.mem.readInt(u64, head[8..16], .little);
        const rest = bytes[from.* + 16 ..];
        if (n > rest.len or len > rest.len - n) return error.BadWeights;
        const own = known.getEntry(rest[0..n]) orelse return error.BadWeights;
        const t = own.value_ptr;
        if (!repack.makes(ty) or t.dims[0] % ty.blockElems() != 0 or len != t.elems() / ty.blockElems() * ty.blockBytes()) return error.BadWeights;
        from.* += 16 + n + @as(usize, @intCast(len));
        return .{ .name = own.key_ptr.*, .ty = ty, .data = rest[n..][0..@intCast(len)], .was = t.data.len };
    }

    fn headPath(buf: []u8, path: []const u8) ![]const u8 {
        var stem = if (std.mem.endsWith(u8, path, ".gguf")) path[0 .. path.len - 5] else path;
        if (std.mem.indexOf(u8, std.fs.path.basename(stem), "-00001-of-")) |i| stem = stem[0 .. stem.len - std.fs.path.basename(stem).len + i];
        return std.fmt.bufPrint(buf, "{s}.head", .{stem});
    }

    /// Everything that decides the numbers this model makes, for the conversations kept on disk (src/disk.zig): the program
    /// and the system it runs on, the files, the settings, and what the load fitted to the memory. Asked once all is loaded.
    pub fn identify(md: *const Model, id: *disk.Identity) !void {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const binary = try os.readFile(md.gpa, try os.exePath(&buf));
        defer md.gpa.free(binary);
        var sum: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(binary, &sum, .{});
        id.add("program", &sum);
        id.add("system", try os.systemBuild(&buf));
        id.add("gpu", md.dev.architecture());
        id.add("cores", std.mem.asBytes(&@as(u64, md.cores)));
        for (md.file.paths) |path| id.file("model", path);
        id.file("head", try headPath(&buf, md.file.paths[0]));
        id.file("screen", try std.fmt.bufPrint(&buf, "{s}/screen.proj", .{md.ker.dir}));
        if (weights_file) |path| id.file("weights", path);
        inline for (.{ "ctx", "chunk_rows", "slots", "draft_rows", "copy_drafts", "nax", "bank_one", "wide", "gdn_lazy" }) |field| {
            const v = @field(md, field);
            id.add(field, std.mem.asBytes(&@as(u64, if (@TypeOf(v) == bool) @intFromBool(v) else v)));
        }
        id.add("mtp", &.{@intFromBool(md.hp.mtp)});
        id.add("profile", @tagName(profile));
        id.add("accept", std.mem.asBytes(&accept));
        id.add("bend", std.mem.asBytes(&bend_by));
        if (!bench) return;
        // The bench build's knobs, and its kernels: it runs those of another build too.
        var at: usize = 0;
        while (std.c.environ[at]) |entry| : (at += 1) {
            if (std.mem.startsWith(u8, std.mem.span(entry), "PERMALLOY_")) id.add("knob", std.mem.span(entry));
        }
        var kernel_sum: u64 = 0;
        var sources = md.ker.sources.valueIterator();
        while (sources.next()) |text| kernel_sum +%= std.hash.XxHash3.hash(0, text.*);
        id.add("kernels", std.mem.asBytes(&kernel_sum));
    }

    fn openHead(gpa: std.mem.Allocator, path: []const u8, known: anytype, prefix: []const u8) !TrainedHead {
        const bytes = try os.readFile(gpa, path);
        errdefer gpa.free(bytes);
        return TrainedHead.parse(gpa, bytes, known, prefix);
    }

    /// The trained head's norms over the pack's, then the head's file is freed.
    fn trainedNorms(md: *Model, patch: TrainedHead) !void {
        defer patch.deinit(md.gpa);
        for (patch.names[0..patch.n], patch.tensors[0..patch.n]) |name, t| {
            if (!isParam(name, t)) continue;
            const n: usize = @intCast(t.elems());
            const at = md.param_at.get(name) orelse return error.BadHead;
            try quants.dequantize(t.ty, t.data, md.params.as(f32)[at / 4 ..][0..n]);
            md.dev.publish(md.params, at, n * 4);
        }
    }

    fn loadParams(md: *Model) !void {
        var total: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (isParam(name, t)) total += @intCast(t.elems());
        }
        md.params = try md.dev.hostBuffer(total * 4);
        const dst = md.params.as(f32);
        var at: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (!isParam(name, t)) continue;
            const n: usize = @intCast(t.elems());
            try quants.dequantize(t.ty, t.data, dst[at..][0..n]);
            try md.param_at.put(md.gpa, name, at * 4);
            at += n;
        }
        md.dev.publish(md.params, 0, total * 4);
    }

    /// The tensors kernels read as plain floats: norms, biases, per-head vectors and the conv kernels.
    fn isParam(name: []const u8, t: gguf.Tensor) bool {
        return t.n_dims == 1 or std.mem.endsWith(u8, name, "conv1d.weight");
    }

    /// The share of the GPU's working set the load aims to stay under, less what is allocated and `fit.extra`.
    fn free(md: *const Model, fit: Fit) usize {
        const budget: usize = @intFromFloat(@as(f64, @floatFromInt(md.dev.recommendedMaxWorkingSetSize())) * working_set_share);
        return budget -| md.dev.currentAllocatedSize() -| fit.extra;
    }

    /// PERMALLOY_FIT_WHOLE (bench): the context and the chunk are fitted to all that the scratch takes.
    fn fitsWhole() bool {
        return knob("PERMALLOY_FIT_WHOLE") != null;
    }

    fn fitRowBytes() usize {
        return if (fitsWhole()) scratch_row_bytes else fit_row_bytes;
    }

    /// Sets `ctx` to the longest that `fit.conversations` states of hold beside a chunk of `fit_chunk_rows`, in
    /// steps of 1024 tokens from `min_ctx` to `default_ctx`.
    fn fitCtx(md: *Model, fit: Fit) void {
        md.ctx = 0;
        const fixed = State.bytes(md);
        md.ctx = 1024;
        const per_k = State.bytes(md) - fixed;
        const each = (md.free(fit) -| fit_chunk_rows * fitRowBytes()) / fit.conversations;
        md.ctx = std.math.clamp((each -| fixed) / per_k * 1024, min_ctx, default_ctx);
    }

    /// Sets `chunk_rows` to what is left of the working set after the conversations' states.
    fn fitChunkRows(md: *Model, fit: Fit) !void {
        // A context past `default_ctx` has more scores a row than `scratch_row_bytes` counts.
        const row = if (fitsWhole()) try md.scratchBytes(1) - try md.scratchBytes(0) else fitRowBytes();
        const rows = (md.free(fit) -| fit.conversations * State.bytes(md)) / row;
        md.chunk_rows = std.math.clamp(rows / chunk_step * chunk_step, min_chunk_rows, max_chunk_rows);
    }

    fn allocScratch(md: *Model) !void {
        md.scratch = try md.scratchOf(md.chunk_rows, md.dev);
        if (md.hp.mtp) md.aside = try md.scratch.beside(md.dev, md.hp);
        if (bench) md.printScratch();
    }

    /// Bytes of the scratch for chunks of `rows` rows (`md.ctx` set).
    fn scratchBytes(md: *const Model, rows: usize) !usize {
        const Count = struct {
            sum: *usize,
            pub fn buffer(count: @This(), len: usize) !Buf {
                count.sum.* += len;
                return .{ .id = null };
            }
            pub const hostBuffer = buffer;
        };
        var sum: usize = 0;
        _ = try md.scratchOf(rows, Count{ .sum = &sum });
        return sum;
    }

    /// The scratch for chunks of `r` rows, of the buffers `d` gives.
    fn scratchOf(md: *const Model, r: usize, d: anytype) !Scratch {
        const hp = md.hp;
        const streams = hp.hc * hp.dim;
        // The largest weight a chunk forward multiplies whole: the token embedding and the output head stay out.
        var widest: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (t.n_dims == 2 and std.mem.startsWith(u8, name, "blk.")) widest = @max(widest, @as(usize, @intCast(t.elems())));
        }
        const f = struct {
            fn f(from: anytype, floats: usize) !Buf {
                return from.buffer(floats * 4);
            }
        }.f;
        return .{
            .h = try f(d, r * streams),
            .hn = try f(d, r * streams),
            .x = try f(d, r * hp.dim),
            .y = try f(d, r * hp.dim),
            .low = try f(d, r * (hp.low + hp.hc)),
            .qkvz = try f(d, r * 2 * (hp.nk + hp.nv) * hp.dk),
            .ba = try f(d, r * 2 * hp.nv),
            .gdn_out = try f(d, r * hp.nv * hp.dk),
            .qg = try f(d, r * hp.heads * 2 * hp.hd),
            .k_raw = try f(d, r * hp.kv * hp.hd),
            .v_raw = try f(d, r * hp.kv * hp.hd),
            .q = try f(d, r * hp.heads * hp.hd),
            .attn_out = try f(d, r * hp.heads * hp.hd),
            .attn_part = try f(d, max_rows * hp.heads * attn_splits_max * (hp.hd + 4)),
            .iq = try f(d, r * hp.idx_heads * hp.idx_dim),
            .ik = try f(d, r * hp.idx_dim),
            .idx_q = try f(d, r * hp.idx_heads * hp.idx_dim),
            .scores = try f(d, r * (md.ctx / hp.compress)),
            .sel = try f(d, r * (hp.budget / hp.compress)),
            .route = try f(d, r * hp.experts),
            .pick = try f(d, r * hp.picks * 2),
            .shared_gate = try f(d, r),
            .sh_gate = try f(d, r * hp.shared_ffn),
            .sh_hidden = try f(d, r * hp.shared_ffn),
            .sh_out = try f(d, r * hp.dim),
            .ex_gate = try f(d, r * hp.picks * hp.ffn),
            .ex_hidden = try f(d, r * hp.picks * hp.ffn),
            .ex_out = try f(d, r * hp.picks * hp.dim),
            .ngrams = try d.hostBuffer(r * hp.ple_heads * kernels.rowBytes(md.table.ty, hp.ple_row)),
            .embd_rows = try d.hostBuffer(2 * r * kernels.rowBytes(md.embd.ty, hp.dim)),
            .emb = try f(d, r * hp.ple_heads * hp.ple_row),
            .ple_key = try f(d, r * streams),
            .ple_value = try f(d, r * hp.dim),
            .gv = try f(d, r * streams),
            .gn = try f(d, r * streams),
            .logits = try d.hostBuffer(md.logit_rows * hp.vocab * 4),
            .stats = try d.hostBuffer(md.logit_rows * 2 * ((hp.vocab + chunk - 1) / chunk) * 4),
            .eh = try d.buffer(if (hp.mtp) r * hp.hc * 2 * hp.dim * 2 else 16),
            .xh = try d.buffer(r * hp.dim * 2),
            .ah = try d.buffer(r * streams * 2),
            .wh = try d.buffer(widest * 2),
            // The MTP head's input has the longest rows a token; a wide round runs up to `max_wide` tokens again ahead of its own.
            .x_sums = try f(d, if (bench or speed_profile.wide_packed != 0) @max(nax_small_chunk_rows, 2 * max_wide) * streams * 2 / 32 else 4),
            .order = try f(d, r * hp.picks),
            .runs = try f(d, 2 * (hp.experts + 1)),
            .xg = try d.buffer(r * hp.picks * hp.dim * 2),
            .gin = try d.buffer(r * (2 * hp.nk + hp.nv) * hp.dk * 2),
            .gb = try f(d, r * 2 * hp.nv),
            .gdn_work = try d.buffer(hp.nv * hp.dk * (2 * hp.dk + 8 * gdn_block)),
            .kept_gdn = try d.buffer(hp.gdnState()),
            .kept_hist = try d.buffer(hp.histBytes()),
        };
    }

    /// The scratch buffers whose size does not grow with `chunk_rows`.
    const scratch_fixed = [_][]const u8{ "attn_part", "logits", "stats", "wh", "x_sums", "runs", "gdn_work", "kept_gdn", "kept_hist" };

    /// Bench: the bytes the scratch took, a chunk row's and the fixed part, beside what the fit reserves a row
    /// (`fitRowBytes`). A row's bytes include the scores of the context (`scores`), so they grow with `ctx`.
    fn printScratch(md: *const Model) void {
        comptime for (scratch_fixed) |name| {
            if (!@hasField(Scratch, name)) @compileError("not a scratch buffer: " ++ name);
        };
        var fixed: usize = 0;
        var rows: usize = 0;
        inline for (@typeInfo(Scratch).@"struct".field_names) |field| {
            const n = @field(md.scratch, field).len();
            const is_fixed = comptime for (scratch_fixed) |name| {
                if (std.mem.eql(u8, name, field)) break true;
            } else false;
            if (is_fixed) fixed += n else rows += n;
        }
        const r = md.chunk_rows;
        std.debug.print("scratch: {d} chunk rows, {d} MB: {d} KB a row ({d} KB of it scores at ctx {d}), {d} MB fixed; the fit reserves {d} KB a row\n", .{
            r, (fixed + rows) >> 20, rows / r >> 10, md.scratch.scores.len() / r >> 10, md.ctx, fixed >> 20, fitRowBytes() >> 10,
        });
    }

    /// PERMALLOY_TILE: leaves (parts of their names, by commas) whose matvec over `m` rows runs as `dense_tile`, from
    /// PERMALLOY_TILE_MIN rows (1) up.
    fn tiles(md: *const Model, leaf: []const u8, m: usize) bool {
        // An PERMALLOY_AB variant's own list holds for its programs.
        const list = (if (Trial.active != null) if (knob("PERMALLOY_TILE")) |v| std.mem.span(v) else md.tile else md.tile) orelse return false;
        if (!md.nax or m < md.tile_min or m << @intFromBool(md.tile_lo) > md.tile_tm) return false;
        var it = std.mem.tokenizeScalar(u8, list, ',');
        while (it.next()) |part| if (std.mem.indexOf(u8, leaf, part) != null) return true;
        return false;
    }

    /// The fewest rows of a forward in which a packed weight took less time than the file's (PERMALLOY_AB in the running
    /// model, on 20 cores with matrix units), by parts of leaves; the others stay as they are.
    const mx_from = [_]struct { part: []const u8, rows: usize }{
        .{ .part = "attn_qkv_gate", .rows = 2 }, .{ .part = "shexp", .rows = 2 },
        .{ .part = "ssm_out", .rows = 2 },       .{ .part = "attn_q.", .rows = 2 },
        .{ .part = "attn_output", .rows = 2 },   .{ .part = "output.weight", .rows = 2 },
        .{ .part = "hc_", .rows = 2 },           .{ .part = "eh_proj", .rows = 1 },
    };

    /// PERMALLOY_MX: whether the weight `leaf` runs packed in a forward of `m` rows. "all": every weight; else parts of
    /// leaves, separated by commas, where the part "auto" is `mx_from`.
    fn mxTakes(list: []const u8, leaf: []const u8, m: usize) bool {
        if (std.mem.eql(u8, list, "all")) return true;
        var it = std.mem.tokenizeScalar(u8, list, ',');
        while (it.next()) |part| {
            if (std.mem.eql(u8, part, "auto")) {
                for (mx_from) |f| if (std.mem.indexOf(u8, leaf, f.part) != null) {
                    if (m >= f.rows) return true;
                    break;
                };
            } else if (std.mem.indexOf(u8, leaf, part) != null) return true;
        }
        return false;
    }

    /// Packs at load every weight that a forward of some rows runs packed, so that no request waits for it and the
    /// context is fitted to the memory left.
    fn packWeights(md: *Model) !void {
        const list = md.mx orelse return;
        var weights: std.ArrayList(Weight) = .empty;
        defer weights.deinit(md.gpa);
        try md.mxWeights(list, &weights);
        // The kernels first, side by side: one after another they take most of this phase.
        const start = metal.hostSeconds();
        md.ker.list();
        const listed: anyerror!void = for (weights.items) |wt| {
            if (md.packs(wt, max_rows) and kernels.Kernels.packedBytes(wt.ty, wt.k, wt.rows) != 0) _ = md.ker.mxPack(wt.ty, wt.k, wt.rows) catch |e| break e;
        } else {};
        try md.ker.compileListed();
        try listed;
        md.mx_seconds += metal.hostSeconds() - start;
        for (weights.items) |wt| _ = try md.mxOf(wt, max_rows);
        md.packReport(0);
    }

    /// The weights `list` names (`mxTakes`), of those the GPU holds: a token embedding of its own and the n-gram table are
    /// read row by row from the mapping (`wrapShards`), whatever the list says.
    fn mxWeights(md: *const Model, list: []const u8, out: *std.ArrayList(Weight)) !void {
        var head: [16]u8 = undefined;
        const mtp = try std.fmt.bufPrint(&head, "blk.{d}.", .{md.hp.layers});
        const tied = !md.file.tensors.contains("output.weight");
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (t.n_dims != 2 or isParam(name, t) or (!md.hp.mtp and std.mem.startsWith(u8, name, mtp))) continue;
            if (std.mem.eql(u8, name, "per_layer_token_embd.weight") or (!tied and std.mem.eql(u8, name, "token_embd.weight"))) continue;
            const leaf = if (std.mem.startsWith(u8, name, "blk.")) name[std.mem.indexOfScalarPos(u8, name, 4, '.').? + 1 ..] else name;
            if (mxTakes(list, leaf, max_rows)) try out.append(md.gpa, try md.weight(name));
        }
    }

    fn packReport(md: *const Model, before: usize) void {
        if (md.mx_bytes == before) return;
        std.debug.print("packed {d} weights for the matrix units: {d:.0} MB beside the model's, {d:.2} s\n", .{ md.mx_packed.count(), @as(f64, @floatFromInt(md.mx_bytes)) / 1e6, md.mx_seconds });
    }

    /// Where a packed weight comes from, and the rows its layout groups.
    const PackedKey = struct { buf: usize, off: usize, group: usize };

    /// Whether a forward of `m` rows runs `wt` packed.
    fn packs(md: *const Model, wt: Weight, m: usize) bool {
        // An PERMALLOY_AB variant's own list holds for its programs.
        const list = (if (Trial.active != null) if (knob("PERMALLOY_MX")) |v| std.mem.span(v) else md.mx else md.mx) orelse return false;
        // Under `screen` no forward of some rows reads the output head whole, but for the rare request (`whole_head`).
        if (md.screen != null and !md.screen_drafts and std.mem.eql(u8, wt.leaf, "output.weight")) return false;
        return m <= max_rows and mxTakes(list, wt.leaf, m) and md.ker.packs(wt.ty, wt.k);
    }

    /// `wt` as the matrix units read it (kernels/mx_walk.h), packed at load or the first time a program asks, or null where
    /// a forward of `m` rows runs it as `matvec` does (`mxTakes`). The packed copy stands beside the file's weight,
    /// which the chunk forwards read.
    fn mxOf(md: *Model, wt: Weight, m: usize) !?Weight {
        if (!md.packs(wt, m)) return null;
        const size = kernels.Kernels.packedBytes(wt.ty, wt.k, wt.rows);
        if (size == 0) return if (wt.rows % 32 == 0) wt else null; // the file's rows, read by whole groups
        const key: PackedKey = .{ .buf = wt.buf.key(), .off = wt.off, .group = kernels.Kernels.mxGroup(wt.ty, wt.rows) };
        // A build that only lists its kernels packs nothing.
        if (md.ker.listing and !md.mx_packed.contains(key)) return wt;
        const gop = try md.mx_packed.getOrPut(md.gpa, key);
        if (!gop.found_existing) {
            const start = metal.hostSeconds();
            const buf = try md.dev.buffer(size);
            const pool = metal.Pool.open();
            defer pool.close();
            const cmds = md.dev.commands();
            const encoded = cmds.launch(try md.ker.mxPack(wt.ty, wt.k, wt.rows), &.{ .{ .buf = .{ wt.buf, wt.off } }, .of(buf) });
            cmds.commit();
            try encoded;
            try cmds.wait();
            gop.value_ptr.* = buf;
            md.mx_bytes += size;
            md.mx_seconds += metal.hostSeconds() - start;
        }
        var out = wt;
        out.buf = gop.value_ptr.*;
        out.off = 0;
        return out;
    }

    fn banksOne(md: *const Model) bool {
        return md.bank_one and md.ker.dev.matrixUnits();
    }

    /// Whether `packBanks` takes this tensor: a trunk block's bank of a type that packs, its gate and up banks of one type.
    fn banksOnly(md: *const Model, name: []const u8, t: gguf.Tensor) bool {
        if (!md.banksOne() or !std.mem.startsWith(u8, name, "blk.") or !std.mem.endsWith(u8, name, "_exps.weight")) return false;
        const dot = std.mem.indexOfScalarPos(u8, name, 4, '.').?;
        if ((std.fmt.parseInt(usize, name[4..dot], 10) catch return false) >= md.hp.layers) return false;
        if (!md.ker.banks(t.ty, @intCast(t.dims[0]), @intCast(t.dims[1]), md.hp.picks)) return false;
        if (std.mem.endsWith(u8, name, "ffn_down_exps.weight")) return true;
        var buf: [64]u8 = undefined;
        for ([_][]const u8{ "gate", "up" }) |half| {
            const other = md.file.tensors.get(std.fmt.bufPrint(&buf, "{s}ffn_{s}_exps.weight", .{ name[0 .. dot + 1], half }) catch return false) orelse return false;
            if (other.ty != t.ty) return false;
        }
        return true;
    }

    /// Packs every bank of `banksOnly` from the file: the next one is read while the GPU packs the one before. By pread,
    /// not from the mapping: threads that fault pages of one mapping in wait for each other (`os.readRows`).
    fn packBanks(md: *Model) !void {
        const start = metal.hostSeconds();
        var largest: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (md.banksOnly(name, t)) largest = @max(largest, t.data.len);
        }
        if (largest == 0) return;
        const pool = metal.Pool.open();
        defer pool.close();
        const from = [2]Buf{ try md.dev.buffer(largest), try md.dev.buffer(largest) };
        var running: ?metal.Commands = null;
        defer {
            if (running) |c| c.wait() catch {};
            for (from) |f| f.deinit();
        }
        var bytes: usize = 0;
        var turn: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (!md.banksOnly(name, t)) continue;
            const file = from[turn % 2];
            turn += 1;
            try os.readSpan(md.file.paths[t.shard], t.offset, file.bytes()[0..t.data.len], 4);
            const k: usize = @intCast(t.dims[0]);
            const rows: usize = @intCast(t.elems() / t.dims[0]);
            const size = kernels.Kernels.bankBytes(t.ty, k, rows).?;
            const pack = try md.ker.mxBankPack(t.ty, k, rows);
            const buf = try md.dev.buffer(size);
            try md.banked.put(md.gpa, name, .{ .buf = buf, .off = 0, .ty = t.ty });
            // The other half is free once its bank is packed.
            if (running) |c| {
                running = null;
                try c.wait();
            }
            const cmds = md.dev.commands();
            const encoded = cmds.launch(pack, &.{ .of(file), .of(buf) });
            cmds.commit();
            running = cmds;
            try encoded;
            bytes += size;
        }
        if (running) |c| {
            running = null;
            try c.wait();
        }
        std.debug.print("packed {d} expert banks in place of the file's: {d:.0} MB, {d:.2} s\n", .{ md.banked.count(), @as(f64, @floatFromInt(bytes)) / 1e6, metal.hostSeconds() - start });
    }

    /// PERMALLOY_BANK (bench): the MoE bank `wt` as kernels/mx_bank.metal reads it in forwards of that many rows and more
    /// (PERMALLOY_BANK_IQ2: an IQ2 bank), packed at load beside the file's, or null.
    fn bankOf(md: *Model, wt: Weight, m: usize) !?Weight {
        if (wt.banked) return wt;
        const all = knob("PERMALLOY_BANK") orelse return null;
        const own = switch (wt.ty) {
            .iq2_xxs, .iq2_xs, .iq2_s => knob("PERMALLOY_BANK_IQ2"),
            else => null,
        };
        const from = std.fmt.parseInt(usize, std.mem.span(own orelse all), 10) catch 1;
        if (from == 0 or m > max_rows or m < from or !md.ker.banks(wt.ty, wt.k, wt.rows / md.hp.experts, md.hp.picks)) return null;
        const key: PackedKey = .{ .buf = wt.buf.key(), .off = wt.off, .group = 0 };
        if (md.ker.listing and !md.mx_packed.contains(key)) return wt;
        const gop = try md.mx_packed.getOrPut(md.gpa, key);
        if (!gop.found_existing) {
            const start = metal.hostSeconds();
            const size = kernels.Kernels.bankBytes(wt.ty, wt.k, wt.rows).?;
            const buf = try md.dev.buffer(size);
            const pool = metal.Pool.open();
            defer pool.close();
            const cmds = md.dev.commands();
            const encoded = cmds.launch(try md.ker.mxBankPack(wt.ty, wt.k, wt.rows), &.{ .{ .buf = .{ wt.buf, wt.off } }, .of(buf) });
            cmds.commit();
            try encoded;
            try cmds.wait();
            gop.value_ptr.* = buf;
            md.mx_bytes += size;
            md.mx_seconds += metal.hostSeconds() - start;
        }
        var out = wt;
        out.buf = gop.value_ptr.*;
        out.off = 0;
        return out;
    }

    /// PERMALLOY_TWICE: whether the weight `prefix` `leaf` ("blk.3." "ssm_out.weight") is one to dispatch twice. A part
    /// that starts with the block names that block's only: "blk.3.ssm_out" one layer's, "ssm_out" every layer's.
    fn twiceOf(md: *const Model, prefix: []const u8, leaf: []const u8) bool {
        const list = md.twice orelse return false;
        var it = std.mem.tokenizeScalar(u8, list, ',');
        while (it.next()) |part| {
            const rest = if (std.mem.startsWith(u8, part, "blk.")) (if (prefix.len > 0 and std.mem.startsWith(u8, part, prefix)) part[prefix.len..] else continue) else part;
            if (std.mem.indexOf(u8, leaf, rest) != null) return true;
        }
        return false;
    }

    /// PERMALLOY_PACK_OWN: whether `leaf` is the file's own tensor though the load repacked it: "1" for all, else parts of
    /// leaves by commas.
    fn ownWeight(list: ?[*:0]const u8, leaf: []const u8) bool {
        const text = std.mem.span(list orelse return false);
        return std.mem.eql(u8, text, "1") or mxTakes(text, leaf, 1);
    }

    /// `screen` for `keep` ids a row. The copy at 2 bits is made of the file's rows, a share of them at a time.
    fn makeScreen(md: *Model, keep: usize) !void {
        const wt = md.fileWeight("output.weight") catch return;
        if (!md.ker.coarsens(wt.k) or keep >= wt.rows) return;
        const start = metal.hostSeconds();
        const d = md.dev;
        var s = Screen{
            .keep = keep,
            .coarse = try d.buffer(kernels.Kernels.coarseBytes(wt.k, wt.rows)),
            .x = try d.buffer(kernels.Kernels.coarseXBytes(wt.k)),
            .most = try d.buffer(max_rows * ((wt.rows + 31) / 32) * 4),
            .list = try d.buffer(max_rows * keep * 4),
            .fine = undefined,
            .banned = try d.hostBuffer((1 + max_banned) * 4),
        };
        s.banned.as(u32)[0] = 0;
        for (&s.fine) |*b| b.* = try d.buffer(keep * 4);
        const share = 8192;
        const floats = try d.buffer(share * wt.k * 4);
        defer floats.deinit();
        var row: usize = 0;
        while (row < wt.rows) : (row += share) {
            const n = @min(share, wt.rows - row);
            const pool = metal.Pool.open();
            defer pool.close();
            const cmds = d.commands();
            const floated = cmds.launch(try md.ker.dequant(wt.ty, n * wt.k), &.{ .{ .buf = .{ wt.buf, wt.off + row * kernels.rowBytes(wt.ty, wt.k) } }, .of(floats) });
            cmds.barrier();
            const coarsened = cmds.launch(try md.ker.coarsePack(wt.k, n), &.{ .of(floats), .{ .buf = .{ s.coarse, kernels.Kernels.coarseBytes(wt.k, row) } } });
            cmds.commit();
            try floated;
            try coarsened;
            try cmds.wait();
        }
        s.low = try LowScreen.find(md, if (knob("PERMALLOY_SCREEN_FILE")) |n| std.mem.span(n) else null);
        md.screen = s;
        if (s.low) |l| std.debug.print("coarse stage in {d} dims: {d:.0} MB\n", .{ l.dims, @as(f64, @floatFromInt(l.coarse.len())) / 1e6 });
        std.debug.print("output head in two stages: {d:.0} MB for the copy at 2 bits, {d} ids a row scored again, {d:.2} s\n", .{ @as(f64, @floatFromInt(s.coarse.len())) / 1e6, keep, metal.hostSeconds() - start });
    }

    /// The output head. Where the trunk's few-row forwards run it in two stages, its other forwards read the file's own
    /// rows too: the repacked copy is then for the MTP head's drafts alone (`drafts`).
    fn headWeight(md: *const Model, drafts: bool) !Weight {
        if (md.screen != null and !drafts) return md.fileWeight("output.weight");
        return md.weight("output.weight") catch md.weight("token_embd.weight");
    }

    /// The weight `name` as the file has it, whatever PERMALLOY_REPACK made of it.
    fn fileWeight(md: *const Model, name: []const u8) !Weight {
        const t = md.file.tensors.get(name) orelse return error.MissingTensor;
        return md.windowed(name, t);
    }

    fn weight(md: *const Model, name: []const u8) !Weight {
        const e = md.file.tensors.getEntry(name) orelse {
            std.debug.print("missing tensor {s}\n", .{name});
            return error.MissingTensor;
        };
        const t = e.value_ptr.*;
        const key = e.key_ptr.*;
        const leaf = if (std.mem.startsWith(u8, key, "blk.")) key[std.mem.indexOfScalarPos(u8, key, 4, '.').? + 1 ..] else key;
        if (md.banked.get(key)) |r| return .{ .leaf = leaf, .buf = r.buf, .off = r.off, .ty = r.ty, .k = @intCast(t.dims[0]), .rows = @intCast(t.elems() / t.dims[0]), .banked = true };
        if (md.repacked.get(key)) |r| if (!ownWeight(knob("PERMALLOY_PACK_OWN"), leaf)) return .{ .leaf = leaf, .buf = r.buf, .off = r.off, .ty = r.ty, .k = @intCast(t.dims[0]), .rows = @intCast(t.elems() / t.dims[0]) };
        return md.windowed(leaf, t);
    }

    fn windowed(md: *const Model, leaf: []const u8, t: gguf.Tensor) !Weight {
        const win = for (md.windows) |w| {
            if (w.shard == t.shard and t.offset >= w.start and t.offset + t.data.len <= w.end) break w;
        } else return error.MissingTensor;
        return .{ .leaf = leaf, .buf = win.buf, .off = @intCast(t.offset - win.start), .ty = t.ty, .k = @intCast(t.dims[0]), .rows = @intCast(t.elems() / t.dims[0]) };
    }

    // ---- the forward as a list of dispatches ----

    const Builder = struct {
        md: *Model,
        /// Rows (tokens) the program takes, and the slots of the recurrent state it leaves.
        m: usize,
        slots: usize,
        /// The control block its kernels read.
        ctl: Buf,
        /// Rows of an expert's tokens a tile of the MoE banks takes.
        tile: usize = kernels.MOE_TILE_ROWS,
        /// A short chunk's forward, where there are no matrix units: its linears run straight off the weights' blocks.
        small: bool = false,
        /// A chunk or wide round that multiplies the dense weights as they are packed (`wideOf`).
        off_packed: bool = false,
        /// The streams a hyper-connection reads, if not the scratch's `h`.
        h: ?Buf = null,
        /// The last block was a row family's MoE, whose output the next `streams` sums from its parts.
        moe_y: bool = false,
        steps: std.ArrayList(Step) = .empty,
        /// PERMALLOY_TILE: the rows (their buffer's key plus their length) `ah` holds as halfs since the last step.
        halved: ?usize = null,
        /// The buffer the next weight is decoded into (`halfsOf`), by turns `Scratch.wh` and `Model.wh_other`.
        other_turn: bool = false,
        /// "blk.<layer>." while a block is being built.
        prefix: []const u8 = "",
        /// Experts a row's block runs, the best by the router (PERMALLOY_HEAD_PICKS; else all it picks).
        picks: usize,
        /// A draft's readout over the output's first `short` rows and the specials only (0: every row).
        short: usize = 0,
        /// What a hyper-connection's read and the attention work in, if not the model's scratch (`Model.aside`).
        own: ?*const Scratch = null,

        fn buffers(b: *const Builder) *const Scratch {
            return b.own orelse &b.md.scratch;
        }

        /// Every step comes through here: an error if its kernel declares a buffer that `binds` leaves out.
        fn add(b: *Builder, name: []const u8, launch: kernels.Launch, binds: []const Bind) !void {
            var bound: u32 = 0;
            for (binds) |bind| bound |= @as(u32, 1) << @intCast(bind.index);
            launch.pipeline.check(bound, launch.group) catch |e| {
                std.debug.print("in the step {s}{s} of a forward of {d} rows\n", .{ b.prefix, name, b.m });
                return e;
            };
            try b.steps.append(b.md.gpa, .{ .name = name, .launch = launch, .binds = try b.md.gpa.dupe(Bind, binds) });
            b.halved = null;
        }

        /// The step just added.
        fn last(b: *Builder) *Step {
            return &b.steps.items[b.steps.items.len - 1];
        }

        /// A kernel that is not a matvec: `groups` threadgroups of `group` threads, a 0 in `groups` standing for one
        /// per row.
        fn kernel(b: *Builder, comptime file: []const u8, macros: []const Macro, groups: [3]usize, group: [3]usize, binds: []const Bind) !void {
            const p = try b.md.ker.get(file, macros);
            const axis = std.mem.indexOfScalar(usize, &groups, 0);
            var g = groups;
            if (axis) |a| g[a] = b.m;
            try b.add(file, .{ .pipeline = p, .groups = g, .group = group }, binds);
            if (axis) |a| b.last().rows = .{ .axis = @intCast(a), .per = 1 };
        }

        /// The block's tensor `leaf`.
        fn w(b: *Builder, leaf: []const u8) !Weight {
            var buf: [96]u8 = undefined;
            return b.md.weight(try std.fmt.bufPrint(&buf, "{s}{s}", .{ b.prefix, leaf }));
        }

        /// The block's f32 parameter `leaf` at argument `index`.
        fn param(b: *Builder, index: u8, leaf: []const u8) !Bind {
            var buf: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ b.prefix, leaf });
            const at = b.md.param_at.get(name) orelse {
                std.debug.print("missing tensor {s}\n", .{name});
                return error.MissingTensor;
            };
            return .{ .index = index, .src = .{ .fixed = b.md.params }, .off = at };
        }

        /// out = act(x wt^T): `o` carries what the kernel needs beyond the weight's own shape. `per`: rows a token,
        /// side by side in x and in out.
        fn linear(b: *Builder, wt: Weight, x: Buf, out: Buf, o: struct { act: kernels.Act = .none, gate: ?Buf = null, pair: ?Weight = null, picks: bool = false, own_rows: bool = false, halfs: bool = false, half_out: bool = false, per: usize = 1, out_off: usize = 0, list: bool = false }) !void {
            const hp = b.md.hp;
            if (b.m > max_rows and !o.picks) return b.gemm(wt, x, o, out);
            if (!o.picks and !o.list and !o.half_out and o.gate == null and (o.act == .none or o.act == .hc)) {
                const other = if (o.pair) |u| try b.md.mxOf(u, b.m) else null;
                if (o.pair == null or other != null) if (try b.md.mxOf(wt, b.m)) |mx| {
                    // Rows a token, side by side in x and in out: as many of them at once as a matvec takes.
                    var at: usize = 0;
                    while (at < b.m * o.per) : (at += max_rows) {
                        const launch = try b.md.ker.mxMatvec(.{ .ty = mx.ty, .k = mx.k, .n = mx.rows, .m = @min(max_rows, b.m * o.per - at), .act = o.act, .hc = hp.hc, .low = hp.low, .pair = other != null });
                        var binds = [_]Bind{
                            .{ .index = 0, .src = .{ .fixed = mx.buf }, .off = mx.off },
                            .{ .index = 1, .src = .{ .fixed = x }, .off = at * mx.k * 4 },
                            .{ .index = 2, .src = .{ .fixed = out }, .off = o.out_off + at * mx.rows * 4 },
                            undefined,
                        };
                        if (other) |u| binds[3] = .{ .index = 3, .src = .{ .fixed = u.buf }, .off = u.off };
                        try b.add(wt.leaf, launch, binds[0..if (other != null) 4 else 3]);
                        b.last().apart = b.own != null and at != 0;
                    }
                    return;
                };
            }
            if (b.md.tiles(wt.leaf, b.m) and !o.list and !o.picks and o.act == .none and o.gate == null and o.pair == null and o.per == 1 and !o.halfs and o.out_off == 0 and wt.k % 64 == 0) {
                // PERMALLOY_TILE: the weight decoded once into a tile, the rows multiplied by the matrix units. The rows
                // as halfs are made once for the tiles that follow one another on the same rows.
                const s = &b.md.scratch;
                const same = if (b.halved) |h| h == x.key() + wt.k else false;
                if (!same) try b.kernel("to_half", &.{ mac("K", wt.k), mac("XS", wt.k), mac("LO", if (b.md.tile_lo) b.m else 0) }, .{ (wt.k / 4 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, x), fx(1, s.ah), fx(2, b.ctl) });
                try b.add(wt.leaf, try b.md.ker.denseTile(wt.ty, wt.k, wt.rows, b.m, b.md.tile_tm, b.md.tile_lo), &.{ fx(0, s.ah), .{ .index = 1, .src = .{ .fixed = wt.buf }, .off = wt.off }, fx(2, out) });
                try b.again(wt.leaf, out, x);
                b.halved = x.key() + wt.k;
                return;
            }
            if (o.picks and b.picks == hp.picks and o.gate == null and o.per == 1 and (if (o.pair != null) o.act == .none else o.act == .weigh)) {
                const other = if (o.pair) |u| try b.md.bankOf(u, b.m) else null;
                if (o.pair == null or other != null) if (try b.md.bankOf(wt, b.m)) |mx| {
                    var binds = [_]Bind{ .{ .index = 0, .src = .{ .fixed = mx.buf }, .off = mx.off }, fx(1, x), .{ .index = 2, .src = .{ .fixed = out }, .off = o.out_off }, fx(4, b.md.scratch.pick), undefined };
                    if (other) |u| binds[4] = .{ .index = 3, .src = .{ .fixed = u.buf }, .off = u.off };
                    try b.add(wt.leaf, try b.md.ker.mxBank(.{ .ty = mx.ty, .k = mx.k, .n = mx.rows / hp.experts, .m = b.m, .act = o.act, .picks = b.picks, .own_rows = o.own_rows, .pair = other != null }), binds[0..if (other != null) 5 else 4]);
                    return;
                };
            }
            if (wt.banked) return error.BankPacked;
            const n = if (o.picks) wt.rows / hp.experts else wt.rows;
            // The rows of all the tokens, which lie behind one another, go through the weight as many at a time as a
            // matvec takes: it is read once for them, not once for each of a token's rows (PERMALLOY_PER_ONCE=0).
            if (o.per > 1 and b.m <= slots and (if (knob("PERMALLOY_PER_ONCE")) |v| v[0] != '0' else true)) {
                const all = b.m * o.per;
                var at: usize = 0;
                while (at < all) : (at += max_rows) try b.add(wt.leaf, try b.md.ker.matvec(.{ .ty = wt.ty, .k = wt.k, .n = n, .m = @min(max_rows, all - at) }), &.{
                    .{ .index = 0, .src = .{ .fixed = wt.buf }, .off = wt.off },
                    .{ .index = 1, .src = .{ .fixed = x }, .off = at * wt.k * 4 },
                    .{ .index = 2, .src = .{ .fixed = out }, .off = at * n * 4 },
                });
                return;
            }
            // A matvec takes a token's rows one at a time: `max_rows` is all it has.
            for (1..o.per) |i| try b.add(wt.leaf, try b.md.ker.matvec(.{ .ty = wt.ty, .k = wt.k, .n = n, .m = b.m, .xs = o.per * wt.k, .os = o.per * n }), &.{
                .{ .index = 0, .src = .{ .fixed = wt.buf }, .off = wt.off },
                .{ .index = 1, .src = .{ .fixed = x }, .off = i * wt.k * 4 },
                .{ .index = 2, .src = .{ .fixed = out }, .off = i * n * 4 },
            });
            var mat = kernels.Mat{
                .ty = wt.ty,
                .k = wt.k,
                .n = n,
                .xs = if (o.per > 1) o.per * wt.k else 0,
                .os = if (o.per > 1) o.per * n else 0,
                .act = o.act,
                .hc = hp.hc,
                .low = hp.low,
                .picks = if (o.picks) b.picks else 0,
                .own_rows = o.own_rows,
                .pair = o.pair != null,
                .list = o.list,
                .share = o.picks and (o.act == .none or o.act == .weigh) and b.md.ker.sharesBank(wt.ty, o.pair != null, b.m, b.picks),
            };
            // Rows too long to stay in a core's cache together go in parts, one after the other (both write `out`, so
            // `markWaits` has the next one wait): side by side they would be in the cache together again.
            const part = if (o.picks or o.per > 1 or o.gate != null) b.m else b.md.ker.rowsAtOnce(wt.k, b.m);
            var row: usize = 0;
            while (row < b.m) : (row += part) {
                mat.m = @min(part, b.m - row);
                var binds: [6]Bind = undefined;
                var nb: usize = 3;
                binds[0] = .{ .index = 0, .src = .{ .fixed = wt.buf }, .off = wt.off };
                binds[1] = .{ .index = 1, .src = .{ .fixed = x }, .off = row * wt.k * 4 };
                binds[2] = .{ .index = 2, .src = .{ .fixed = out }, .off = o.out_off + row * n * 4 };
                if (o.gate) |g| {
                    binds[nb] = fx(3, g);
                    nb += 1;
                } else if (o.pair) |up| {
                    binds[nb] = .{ .index = 3, .src = .{ .fixed = up.buf }, .off = up.off };
                    nb += 1;
                }
                if (o.picks) {
                    binds[nb] = fx(4, b.md.scratch.pick);
                    nb += 1;
                }
                if (o.list) {
                    binds[nb] = sl(6, .far, 0);
                    nb += 1;
                }
                try b.add(wt.leaf, try b.md.ker.matvec(mat), binds[0..nb]);
                try b.again(wt.leaf, out, x);
            }
        }

        /// PERMALLOY_TWICE: the step just added once more, when `leaf` is listed. Only for a step that writes `out` from
        /// inputs it does not write: a matvec's or a tile's output is a plain store (kernels/matvec.metal), so the
        /// second dispatch leaves the same bytes. The conv's matvec, which moves the conv state, is not built here.
        fn again(b: *Builder, leaf: []const u8, out: Buf, x: Buf) !void {
            if (!b.md.twiceOf(b.prefix, leaf) or out.key() == x.key()) return;
            var step = b.last().*;
            step.binds = try b.md.gpa.dupe(Bind, step.binds);
            try b.steps.append(b.md.gpa, step);
        }

        /// out = silu(x gate^T) * (x up^T), a SwiGLU's first half: one kernel over a few rows where the two weights are
        /// of one type, else two with the gate rows in `mid`.
        fn swiglu(b: *Builder, gate: Weight, up: Weight, x: Buf, mid: Buf, out: Buf, picks: bool) !void {
            if (b.m <= max_rows and gate.ty == up.ty) return b.linear(gate, x, out, .{ .pair = up, .picks = picks });
            try b.linear(gate, x, mid, .{ .picks = picks });
            try b.linear(up, x, out, .{ .act = .swiglu, .gate = mid, .picks = picks });
        }

        /// Decodes `wt` to halfs, for the next step to multiply, and says where.
        fn halfsOf(b: *Builder, wt: Weight) !Buf {
            const md = b.md;
            const to = if (b.other_turn) md.wh_other.? else md.scratch.wh;
            if (md.wh_other != null and overlaps()) b.other_turn = !b.other_turn;
            try b.add("dequant", try md.ker.dequantHalf(wt.ty, wt.k * wt.rows), &.{ .{ .index = 0, .src = .{ .fixed = wt.buf }, .off = wt.off }, fx(1, to) });
            return to;
        }

        /// `wt` as kernels/mx_wide.metal reads it: packed at load for the row family, or the file's own bf16 rows. Null
        /// where this program decodes it to halfs instead.
        fn wideOf(b: *Builder, wt: Weight) !?Weight {
            if (!b.off_packed or !b.md.ker.widens(wt.ty, wt.k, wt.rows)) return null;
            return if (wt.ty == .bf16) wt else b.md.mxOf(wt, max_rows);
        }

        /// The sums of `a`'s rows of `k` halfs that a packed weight of `ty` needs beside them.
        fn sumsOf(b: *Builder, ty: quants.GgmlType, a: Buf, k: usize, times: usize) !void {
            if (!kernels.Kernels.sumsX(ty)) return;
            try b.add("mx_wide_sums", try b.md.ker.mxWideSums(k, times), &.{ fx(0, a), fx(1, b.md.scratch.x_sums), fx(2, b.ctl) });
            b.last().rows = .{ .axis = 1, .per = 1, .mul = times };
        }

        /// `linear` over a chunk: the weight decoded to halfs once, then the matrix units over the rows as halfs,
        /// which `x` holds if `o.halfs`; `out` gets halfs if `o.half_out`. A short chunk without matrix units runs
        /// `qgemm` straight off the weight's blocks instead: its multiply is slower, but it skips the dequant pass.
        fn gemm(b: *Builder, wt: Weight, x: Buf, o: anytype, out: Buf) !void {
            const md = b.md;
            const s = &md.scratch;
            const direct = b.small and !md.nax and wt.k % 64 == 0;
            const wide_wt = if (direct or @backingInt(o.act) > @backingInt(kernels.Act.swiglu)) null else try b.wideOf(wt);
            const wh = if (direct or wide_wt != null) s.wh else try md.halfOf(wt) orelse try b.halfsOf(wt);
            // x and the normed streams come as halfs from the kernels that made them.
            const a = if (o.halfs) x else if (x.id == s.x.id) s.xh else if (x.id == s.hn.id) s.hn else s.ah;
            if (!o.halfs and a.id == s.ah.id) try b.kernel("to_half", &.{ mac("K", wt.k), mac("XS", wt.k) }, .{ (wt.k / 4 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, x), fx(1, a), fx(2, b.ctl) });
            var binds: [5]Bind = undefined;
            var nb: usize = 3;
            binds[0] = fx(0, a);
            binds[1] = if (direct) .{ .index = 1, .src = .{ .fixed = wt.buf }, .off = wt.off } else fx(1, wh);
            binds[2] = fx(2, out);
            if (o.gate) |g| {
                binds[nb] = fx(3, g);
                nb += 1;
            }
            binds[nb] = fx(4, b.ctl);
            if (wide_wt) |mx| {
                try b.sumsOf(mx.ty, a, mx.k, o.per);
                binds[1] = .{ .index = 1, .src = .{ .fixed = mx.buf }, .off = mx.off };
                var all: [6]Bind = undefined;
                @memcpy(all[0 .. nb + 1], binds[0 .. nb + 1]);
                all[nb + 1] = fx(5, s.x_sums);
                const sums = kernels.Kernels.sumsX(mx.ty);
                try b.add(wt.leaf, try md.ker.mxWide(mx.ty, mx.k, mx.rows, o.act, md.hp.hc, md.hp.low, o.half_out, o.per), all[0 .. nb + 1 + @as(usize, @intFromBool(sums))]);
                b.last().rows = .{ .axis = 0, .per = kernels.Kernels.wideShape(mx.ty, mx.k, mx.rows).tile, .mul = o.per };
                return;
            }
            if (direct) {
                // Fewer than 512 outputs make few threadgroups of QGEMM_ROWS rows: half as many rows, twice the threadgroups.
                const tr: usize = if (wt.rows < 512) kernels.QGEMM_ROWS / 2 else kernels.QGEMM_ROWS;
                try b.add(wt.leaf, try md.ker.qgemm(wt.ty, wt.k, wt.rows, o.act, md.hp.hc, md.hp.low, o.half_out, o.per, tr), binds[0 .. nb + 1]);
                b.last().rows = .{ .axis = 1, .per = tr, .mul = o.per };
                return;
            }
            // On short NAX chunks, small-N / large-K projections leave most GPU cores idle: split K into s.ex_out.
            if (b.small and md.nax and o.per == 1 and @backingInt(o.act) <= @backingInt(kernels.Act.swiglu) and wt.rows % 4 == 0) {
                const cfg: ?struct { sk: usize, tm: usize, tn: usize, sgs: usize } =
                    if (wt.k >= 8192 and wt.rows <= 512) .{ .sk = 8, .tm = 32, .tn = 32, .sgs = 2 } else if (wt.k >= 2048 and wt.rows <= 256) .{ .sk = 8, .tm = 32, .tn = 32, .sgs = 1 } else if (wt.k >= 2048 and wt.rows <= 512) .{ .sk = 4, .tm = 32, .tn = 32, .sgs = 2 } else if (wt.k >= 4096 and wt.rows <= 2048) .{ .sk = 4, .tm = 32, .tn = 64, .sgs = 2 } else null;
                if (cfg) |c| if (wt.k % (c.sk * 64) == 0 and c.sk * nax_small_chunk_rows * wt.rows * 4 <= s.ex_out.len()) {
                    try b.add(wt.leaf, try md.ker.gemmSplitK(wt.k, wt.rows, c.tm, c.tn, c.sgs, c.sk, o.per), &.{ fx(0, a), fx(1, wh), fx(2, s.ex_out), fx(4, b.ctl) });
                    b.last().rows = .{ .axis = 1, .per = c.tm, .mul = o.per };
                    var rbinds: [4]Bind = undefined;
                    var rnb: usize = 2;
                    rbinds[0] = fx(0, s.ex_out);
                    rbinds[1] = fx(1, out);
                    if (o.gate) |g| {
                        rbinds[rnb] = fx(2, g);
                        rnb += 1;
                    }
                    rbinds[rnb] = fx(3, b.ctl);
                    try b.add("gemm_reduce", try md.ker.gemmReduce(wt.rows, c.sk, o.act, md.hp.hc, md.hp.low, o.half_out, o.per), rbinds[0 .. rnb + 1]);
                    b.last().rows = .{ .axis = 1, .per = 1, .mul = o.per };
                    return;
                };
            }
            try b.add(wt.leaf, try md.ker.gemm(wt.k, wt.rows, o.act, md.hp.hc, md.hp.low, o.half_out, o.per, if (b.small) 0 else kernels.gemmBlock(wt.k)), binds[0 .. nb + 1]);
            b.last().rows = .{ .axis = 1, .per = kernels.gemmRows(wt.k), .mul = o.per };
        }

        /// A hyper-connection's read, x = the streams mixed down to one: after `add`ing the previous block's output
        /// y into them by its injection weights. The low-rank projection also yields this read's injection weights.
        fn hcRead(b: *Builder, norm: []const u8, down: []const u8, up: []const u8, add_y: bool) !void {
            const md = b.md;
            const hp = md.hp;
            const s = b.buffers();
            try b.streams(add_y, try b.param(3, norm));
            const dn = try b.w(down);
            try b.linear(dn, s.hn, s.low, .{ .act = .hc });
            const u = try b.w(up);
            if (b.m > max_rows) {
                const packed_up = try b.wideOf(u);
                const wh = if (packed_up != null) s.wh else try md.halfOf(u) orelse try b.halfsOf(u);
                try b.kernel("to_half", &.{ mac("K", hp.low), mac("XS", dn.rows) }, .{ (hp.low / 4 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.low), fx(1, s.ah), fx(2, b.ctl) });
                if (packed_up) |mx| {
                    try b.sumsOf(mx.ty, s.ah, mx.k, 1);
                    const binds = [_]Bind{ fx(0, s.ah), .{ .index = 1, .src = .{ .fixed = mx.buf }, .off = mx.off }, fx(2, s.hn), fx(3, s.x), fx(4, s.xh), fx(5, b.ctl), fx(6, s.x_sums) };
                    try b.add("hc_tile", try md.ker.mxWideHc(mx.ty, hp.low, hp.dim, hp.hc), binds[0..if (kernels.Kernels.sumsX(mx.ty)) 7 else 6]);
                    b.last().rows = .{ .axis = 0, .per = kernels.Kernels.WIDE_HC_ROWS };
                    return;
                }
                try b.kernel("hc_tile", &.{ mac("DIM", hp.dim), mac("HC", hp.hc), mac("LOW", hp.low), md.ker.run() }, .{ hp.dim / 64, 0, 1 }, .{ 128, 1, 1 }, &.{
                    fx(0, s.ah), fx(1, wh), fx(2, s.hn), fx(3, s.x), fx(4, s.xh), fx(5, b.ctl),
                });
                b.last().rows.?.per = 64;
                return;
            }
            if (try md.mxOf(u, b.m)) |mx| return b.add("hc_mix", try md.ker.mxHc(mx.ty, hp.low, hp.dim, hp.hc, b.m, dn.rows), &.{
                .{ .index = 0, .src = .{ .fixed = mx.buf }, .off = mx.off }, fx(1, s.low), fx(2, s.hn), fx(3, s.x),
            });
            try b.add("hc_mix", try md.ker.hcMix(u.ty, hp.low, hp.dim, hp.hc, b.m, dn.rows), &.{
                .{ .index = 0, .src = .{ .fixed = u.buf }, .off = u.off }, fx(1, s.low), fx(2, s.hn), fx(3, s.x),
            });
        }

        /// kernels/hc.metal: h += y by the injection weights, and / or hn = h normed.
        fn streams(b: *Builder, add_y: bool, norm: ?Bind) !void {
            const hp = b.md.hp;
            const s = b.buffers();
            const moe_y = b.moe_y;
            std.debug.assert(add_y or !moe_y);
            b.moe_y = false;
            var binds: [7]Bind = undefined;
            var nb: usize = 1;
            binds[0] = fx(0, b.h orelse s.h);
            if (add_y) {
                binds[1] = fx(1, if (moe_y) s.ex_out else s.y);
                binds[2] = fx(2, s.low);
                nb = 3;
            }
            if (moe_y) {
                binds[nb] = fx(5, s.sh_out);
                binds[nb + 1] = fx(6, s.shared_gate);
                nb += 2;
            }
            if (norm) |nw| {
                binds[nb] = nw;
                binds[nb + 1] = fx(4, s.hn);
                nb += 2;
            }
            const threads: usize = if (b.m > max_rows) 128 else @min(wide, hp.dim / 4);
            try b.kernel("hc", &.{
                mac("DIM", hp.dim),              mac("HC", hp.hc),      mac("ADD", @intFromBool(add_y)),           mac("NORM", @intFromBool(norm != null)),
                mac("XS", hp.low + hp.hc),       mac("LOW", hp.low),    mac("HALF", @intFromBool(b.m > max_rows)), mac("THREADS", threads),
                mac("MOE", @intFromBool(moe_y)), mac("PICKS", b.picks),
            }, .{ hp.hc, 0, 1 }, .{ threads, 1, 1 }, binds[0..nb]);
        }

        fn gdn(b: *Builder, index: usize) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            const state = index * hp.gdnBytes();
            const conv_state = state + 4 * hp.nv * hp.dk * hp.dk;
            const ch = (2 * hp.nk + hp.nv) * hp.dk;
            const qkvz = try b.w("attn_qkv_gate.weight");
            const slot = [_]Macro{ mac("SLOTS", b.slots), mac("SLOT", hp.gdnState() / 4) };
            // The row family's conv is its projection's last step, a dispatch less, where a matvec instance holds
            // every token of a row: not on M1 / M2, whose matvecs split the tokens.
            const packed_qkvz = try md.mxOf(qkvz, b.m);
            const conv_in_matvec = b.m <= max_rows and md.dev.dynamicCaching() and (packed_qkvz != null or !md.tiles(qkvz.leaf, b.m));
            if (conv_in_matvec) {
                const mat = kernels.Mat{ .ty = qkvz.ty, .k = qkvz.k, .n = qkvz.rows, .m = b.m, .act = .conv, .conv = .{ .ch = ch, .taps = hp.taps, .slots = b.slots, .slot = hp.gdnState() / 4 } };
                const x_bind = fx(1, s.x);
                const from = packed_qkvz orelse qkvz;
                try b.add(qkvz.leaf, if (packed_qkvz != null) try md.ker.mxMatvec(mat) else try md.ker.matvec(mat), &.{
                    .{ .index = 0, .src = .{ .fixed = from.buf }, .off = from.off }, x_bind, fx(2, s.qkvz), try b.param(3, "ssm_conv1d.weight"), sl(4, .gdn, conv_state), fx(5, b.ctl),
                });
            } else try b.linear(qkvz, s.x, s.qkvz, .{ .half_out = true });
            try b.linear(try b.w("ssm_beta_alpha.weight"), s.x, s.ba, .{});
            if (b.m > max_rows) {
                // Rows in parallel up to the recurrence, which takes them `gdn_block` at a time.
                const macros = [_]Macro{ mac("NK", hp.nk), mac("NV", hp.nv), mac("DK", hp.dk), mac("CH", ch), mac("TAPS", hp.taps), mac("XS", qkvz.rows) };
                try b.kernel("gdn_prep", &macros, .{ 2 * hp.nk + hp.nv, 0, 1 }, .{ hp.dk, 1, 1 }, &.{
                    fx(0, s.qkvz),                 try b.param(1, "ssm_conv1d.weight"), sl(2, .gdn, conv_state), fx(3, s.ba),  try b.param(4, "ssm_a"),
                    try b.param(5, "ssm_dt.bias"), fx(6, s.gin),                        fx(7, s.gb),             fx(8, b.ctl),
                });
                try b.kernel("gdn_keep", &macros, .{ (ch + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.qkvz), sl(1, .gdn, conv_state), fx(2, b.ctl), .{ .index = 3, .src = .{ .fixed = s.kept_gdn }, .off = conv_state } });
                try b.kernel("gdn_scan", &(macros ++ .{md.ker.run()}), .{ hp.dk / 32, hp.nv, 1 }, .{ 256, 1, 1 }, &.{ fx(0, s.gin), fx(1, s.gb), sl(2, .gdn, state), fx(3, s.gdn_out), fx(4, b.ctl), .{ .index = 5, .src = .{ .fixed = s.kept_gdn }, .off = state }, fx(6, s.gdn_work) });
                try b.kernel("gdn_gate", &macros, .{ hp.nv, 0, 1 }, .{ hp.dk, 1, 1 }, &.{ fx(0, s.gdn_out), fx(1, s.qkvz), try b.param(2, "ssm_norm.weight"), fx(3, b.ctl), fx(4, s.ah) });
                return b.linear(try b.w("ssm_out.weight"), s.ah, s.y, .{ .halfs = true });
            }
            if (!conv_in_matvec) try b.kernel("gdn_conv", &([_]Macro{ mac("CH", ch), mac("TAPS", hp.taps), mac("XS", qkvz.rows) } ++ slot), .{ (ch + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{
                fx(0, s.qkvz), try b.param(1, "ssm_conv1d.weight"), sl(2, .gdn, conv_state), fx(3, b.ctl),
            });
            const gdn_lanes = gdnLanes(hp);
            const lazy = md.gdn_lazy and !turnedOff("PERMALLOY_GDN_LAZY");
            const step_binds = [_]Bind{
                fx(0, s.qkvz),                         fx(1, s.ba),        try b.param(2, "ssm_a"), try b.param(3, "ssm_dt.bias"),
                try b.param(4, "ssm_norm.weight"),     sl(5, .gdn, state), fx(6, s.gdn_out),        fx(7, b.ctl),
                sl(8, .log, index * hp.gdnLogBytes()),
            };
            // The base and the log apart (kernels/gdn_rank.metal): 0.05 ms a forward less at 2 rows, 0.14 at 6, nothing at
            // one. The sums go in another order, so not in the exact profile. Nor where the GPU does not hold its threadgroup.
            const rank = lazy and b.m >= 2 and hp.dk % 128 == 0 and (if (knob("PERMALLOY_GDN_RANK")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else fast());
            const ranked: ?kernels.Launch = if (rank) try md.ker.gdnRank(hp.nk, hp.nv, hp.dk, qkvz.rows, b.m, hp.gdnState() / 4) else null;
            if (ranked != null and (ranked.?.pipeline.id == null or ranked.?.pipeline.holds(ranked.?.group))) try b.add("gdn_step", ranked.?, &step_binds) else try b.kernel("gdn_step", &([_]Macro{ mac("NK", hp.nk), mac("NV", hp.nv), mac("DK", hp.dk), mac("XS", qkvz.rows), mac("LANES", gdn_lanes), mac("LAZY", @intFromBool(lazy)), mac("LOG", gdn_log) } ++ slot), .{ hp.nv, 1, 1 }, .{ hp.dk * gdn_lanes, 1, 1 }, step_binds[0..if (lazy) 9 else 8]);
            try b.linear(try b.w("ssm_out.weight"), s.gdn_out, s.y, .{});
        }

        /// `keys`: only what the layer's history gets of these rows, nothing querying it yet.
        fn attention(b: *Builder, index: usize, keys: bool) !void {
            const md = b.md;
            const hp = md.hp;
            const s = b.buffers();
            // This layer's part of a token's (or block's) row in the histories, in bytes.
            const cache = index * hp.kv * hp.hd * 2;
            const idx = index * hp.idx_dim * 2;
            const macros = [_]Macro{
                mac("HEADS", hp.heads),          mac("KV", hp.kv),         mac("HD", hp.hd),          mac("ROPE", hp.rope),
                mac("KVS", hp.kvStride()),       mac("BUDGET", hp.budget), mac("RATIO", hp.compress), mac("HALF", @intFromBool(b.m > max_rows)),
                mac("KEYS", @intFromBool(keys)),
            };
            const qsa = [_]Macro{
                mac("IH", hp.idx_heads),           mac("ID", hp.idx_dim),    mac("ROPE", hp.rope),      mac("IKS", hp.idxStride()),
                mac("SCAP", md.ctx / hp.compress), mac("BUDGET", hp.budget), mac("RATIO", hp.compress), mac("KEYS", @intFromBool(keys)),
            };
            // QSA: every token's indexer key joins the history; past the budget, each row picks the blocks it attends.
            // The projections first, then their norms and rope, so that each of the two runs side by side.
            try b.linear(try b.w("indexer.k_proj.weight"), s.x, s.ik, .{});
            if (!keys) {
                const from = b.steps.items.len;
                try b.linear(try b.w("indexer.q_proj.weight"), s.x, s.iq, .{});
                for (b.steps.items[from..]) |*step| step.when = .sparse;
                try b.linear(try b.w("attn_q.weight"), s.x, s.qg, .{});
            }
            try b.linear(try b.w("attn_k.weight"), s.x, s.k_raw, .{});
            try b.linear(try b.w("attn_v.weight"), s.x, s.v_raw, .{});
            try b.kernel("qsa_prep", &qsa, .{ if (keys) 1 else hp.idx_heads + 1, 0, 1 }, .{ hp.idx_dim, 1, 1 }, &.{
                fx(0, s.iq),    fx(1, s.ik),        try b.param(2, "indexer.q_norm.weight"), try b.param(3, "indexer.k_norm.weight"),
                fx(4, s.idx_q), sl(5, .idx_k, idx), sl(6, .idx_b, idx),                      fx(7, b.ctl),
            });
            try b.kernel("attn_prep", &macros, .{ if (keys) 2 * hp.kv else hp.heads + 2 * hp.kv, 0, 1 }, .{ hp.hd, 1, 1 }, &.{
                fx(0, s.qg),                          fx(1, s.k_raw),                           fx(2, s.v_raw),      try b.param(3, "attn_q_norm.weight"),
                try b.param(4, "attn_k_norm.weight"), fx(5, if (b.m > max_rows) s.ah else s.q), sl(6, .kv_k, cache), sl(7, .kv_v, cache),
                fx(8, b.ctl),
            });
            if (keys) return;
            try b.kernel("qsa_score", &(qsa ++ .{ mac("SGS", qsa_score_sgs), mac("BPS", qsa_score_blocks) }), .{ 1, 0, 1 }, .{ 32, qsa_score_sgs, 1 }, &.{ fx(0, s.idx_q), sl(1, .idx_b, idx), fx(2, s.scores), fx(3, b.ctl) });
            b.last().when = .per_block;
            try b.kernel("qsa_select", &qsa, .{ 0, 1, 1 }, .{ 256, 1, 1 }, &.{ fx(0, s.scores), fx(1, s.sel), fx(2, b.ctl) });
            b.last().when = .sparse;
            if (b.m > max_rows) {
                // Scores, softmax and output in one pass: queries in and output out as halfs.
                const binds = [_]Bind{ fx(0, s.ah), sl(1, .kv_k, cache), sl(2, .kv_v, cache), fx(3, s.qg), fx(4, s.attn_out), fx(5, b.ctl), fx(6, s.sel) };
                if (md.nax) try b.kernel("attn_tile", &macros, .{ 0, hp.kv, 1 }, .{ 32, 2, 1 }, &binds) else try b.kernel("attn_walk", &macros, .{ 0, hp.kv, 1 }, .{ 32, 2, 1 }, &binds);
                return b.linear(try b.w("attn_output.weight"), s.attn_out, s.y, .{ .halfs = true });
            }
            // A KV head's keys are read once for all its query heads, a simdgroup of a threadgroup each; `splits`
            // threadgroups a (KV head, row) share its keys, and a combine merges their partial softmaxes.
            const by_cores = std.math.floorPowerOfTwo(usize, @max(md.cores / hp.kv, 1));
            const splits = std.math.clamp(if (md.attn_splits != 0) md.attn_splits else by_cores, 2, attn_splits_max);
            const part = [_]Macro{mac("SPLITS", splits)};
            try b.kernel("attn_decode", &(macros ++ part), .{ hp.kv, 0, splits }, .{ 32, hp.heads / hp.kv, 1 }, &.{
                fx(0, s.q), sl(1, .kv_k, cache), sl(2, .kv_v, cache), fx(3, s.attn_part), fx(4, b.ctl), fx(5, s.sel),
            });
            try b.kernel("attn_combine", &(macros ++ part), .{ hp.heads, 0, 1 }, .{ hp.hd / 4, 1, 1 }, &.{ fx(0, s.attn_part), fx(1, s.qg), fx(2, s.attn_out), fx(3, b.ctl) });
            try b.linear(try b.w("attn_output.weight"), s.attn_out, s.y, .{});
        }

        fn moe(b: *Builder) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            try b.linear(try b.w("ffn_gate_inp.weight"), s.x, s.route, .{});
            // The shared expert waits for nothing but x, and only the next `streams` waits for it: its first half runs
            // beside the router, its second beside the banks' gate and up (0.03 to 0.04 ms less a forward of 1 to 4 rows
            // than beside the picks; none of the other places did better at 2 rows and more).
            try b.swiglu(try b.w("ffn_gate_shexp.weight"), try b.w("ffn_up_shexp.weight"), s.x, s.sh_gate, s.sh_hidden, false);
            const parts: usize = if (hp.experts == 256 and b.picks <= 8) 1 else wide / hp.experts;
            try b.kernel("moe_route", &.{ mac("N", hp.experts), mac("PICKS", b.picks), mac("DIM", hp.dim), mac("PARTS", parts), mac("PICK_MIN", md.pick_min), mac("PICK_NORM", @intFromBool(md.pick_norm)) }, .{ 0, 1, 1 }, .{ hp.experts * parts, 1, 1 }, &.{
                fx(0, s.route), fx(1, s.pick), fx(2, s.x), try b.param(3, "ffn_gate_inp_shexp.weight"), fx(4, s.shared_gate),
            });
            if (md.share) |counts| if (b.m >= 2 and b.m <= slots) {
                try b.kernel("moe_share", &.{mac("PICKS", hp.picks)}, .{ 1, 1, 1 }, .{ 1, 1, 1 }, &.{ fx(0, s.pick), fx(1, counts), fx(2, b.ctl) });
            };
            const down_shexp = try b.w("ffn_down_shexp.weight");
            if (b.m > max_rows) {
                try b.linear(down_shexp, s.sh_hidden, s.sh_out, .{});
                const gate = try b.w("ffn_gate_exps.weight");
                const up = try b.w("ffn_up_exps.weight");
                const down = try b.w("ffn_down_exps.weight");
                // The pairs sorted by expert: a bank's weights are then decoded once per tile of an expert's rows.
                const whole = b.tile;
                defer b.tile = whole;
                if (b.small and b.byRuns(gate) and gate.ty == up.ty and b.byRuns(down)) b.tile = bankTile();
                try b.kernel("moe_sort", &.{ mac("EXPERTS", hp.experts), mac("PICKS", hp.picks), mac("TR", b.tile) }, .{ 1, 1, 1 }, .{ wide, 1, 1 }, &.{ fx(0, s.pick), fx(1, s.order), fx(2, s.runs), fx(3, b.ctl) });
                try b.kernel("moe_rows", &.{ mac("DIM", hp.dim), mac("PICKS", hp.picks) }, .{ (hp.dim / 8 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.xh), fx(1, s.order), fx(2, s.xg), fx(3, b.ctl) });
                b.last().rows.?.mul = hp.picks;
                if (gate.ty == up.ty) {
                    try b.gather(gate, up, s.xg, s.ex_hidden, .swiglu, null);
                } else {
                    try b.gather(gate, null, s.xg, s.ex_gate, .none, null);
                    try b.gather(up, null, s.xg, s.ex_hidden, .swiglu, s.ex_gate);
                }
                try b.gather(down, null, s.ex_hidden, s.ex_out, .weigh, null);
            } else {
                try b.swiglu(try b.w("ffn_gate_exps.weight"), try b.w("ffn_up_exps.weight"), s.x, s.ex_gate, s.ex_hidden, true);
                try b.linear(down_shexp, s.sh_hidden, s.sh_out, .{});
                try b.linear(try b.w("ffn_down_exps.weight"), s.ex_hidden, s.ex_out, .{ .picks = true, .own_rows = true, .act = .weigh });
            }
            // The row family's sum is the next `streams`'s, as it adds it into the streams: a dispatch less.
            if (b.m <= max_rows) {
                b.moe_y = true;
                return;
            }
            try b.kernel("moe_sum", &.{ mac("DIM", hp.dim), mac("PICKS", hp.picks) }, .{ (hp.dim / 4 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{
                fx(0, s.ex_out), fx(1, s.sh_out), fx(2, s.shared_gate), fx(3, s.y),
            });
        }

        /// Whether a chunk's pairs go through the packed bank `wt` by kernels/mx_bank_runs.metal: in the programs of short
        /// chunks and wide rounds. PERMALLOY_BANK_RUNS (bench): 0, none does; 2, in long chunks too.
        fn byRuns(b: *const Builder, wt: Weight) bool {
            const v = if (knob("PERMALLOY_BANK_RUNS")) |v| v[0] else '1';
            return wt.banked and v != '0' and (b.small or v == '2');
        }

        /// The rows of an expert that a `byRuns` tile takes. PERMALLOY_BANK_TILE (bench): 32 or 64, which decode an expert
        /// of many rows once for more of them.
        fn bankTile() usize {
            const v = knob("PERMALLOY_BANK_TILE") orelse return kernels.MOE_BANK_TILE_ROWS;
            const tile = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return kernels.MOE_BANK_TILE_ROWS;
            return if (tile == 32 or tile == 64) tile else kernels.MOE_BANK_TILE_ROWS;
        }

        /// An MoE bank over a chunk's sorted pairs (kernels/moe_gather.metal): `.swiglu` leaves the hidden rows as
        /// halfs, already times their routing weights, from the gate rows or, wt a gate bank, from it and its `up`
        /// bank at once; `.weigh` puts each pair's output at its own row.
        fn gather(b: *Builder, wt: Weight, up: ?Weight, x: Buf, out: Buf, act: kernels.Act, gate: ?Buf) !void {
            const hp = b.md.hp;
            const s = &b.md.scratch;
            var binds: [7]Bind = undefined;
            var nb: usize = 3;
            binds[0] = fx(0, x);
            binds[1] = .{ .index = 1, .src = .{ .fixed = wt.buf }, .off = wt.off };
            binds[2] = fx(2, out);
            if (up) |u| {
                binds[nb] = .{ .index = 3, .src = .{ .fixed = u.buf }, .off = u.off };
                nb += 1;
            } else if (gate) |g| {
                binds[nb] = fx(3, g);
                nb += 1;
            }
            binds[nb] = fx(4, s.pick);
            binds[nb + 1] = fx(5, s.order);
            binds[nb + 2] = fx(6, s.runs);
            const runs = b.byRuns(wt) and (up != null or act == .weigh);
            try b.add(wt.leaf, if (runs) try b.md.ker.mxBankRuns(wt.ty, wt.k, wt.rows / hp.experts, hp.experts, up != null, b.tile) else try b.md.ker.moeGather(wt.ty, wt.k, wt.rows / hp.experts, hp.experts, act, up != null, b.tile, wt.banked), binds[0 .. nb + 3]);
            // An expert's last tile may be short: at most one more tile an expert than the pairs fill.
            b.last().rows = .{ .axis = 1, .mul = hp.picks, .per = b.tile, .plus = hp.experts };
        }

        /// The n-gram embedding into the streams, from the rows `copyNgrams` read.
        fn ple(b: *Builder) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            const width = hp.ple_heads * hp.ple_row;
            const macros = [_]Macro{ mac("DIM", hp.dim), mac("HC", hp.hc), mac("TAPS", hp.ple_taps), mac("DIL", hp.ngram) };
            const keep = macros ++ [_]Macro{mac("SLOTS", b.slots)};
            try b.rows(md.table.ty, width, 1, false, .{ .index = 0, .src = .{ .fixed = s.ngrams } }, s.emb);
            try b.linear(try b.w("ple_key.weight"), s.emb, s.ple_key, .{});
            try b.linear(try b.w("ple_value.weight"), s.emb, s.ple_value, .{});
            try b.kernel("ple_gate", &macros, .{ hp.hc, 0, 1 }, .{ wide, 1, 1 }, &.{
                fx(0, s.ple_key),                        fx(1, s.ple_value),                     fx(2, s.h),  try b.param(3, "ple_norm_key.weight"),
                try b.param(4, "ple_norm_query.weight"), try b.param(5, "ple_norm_conv.weight"), fx(6, s.gv), fx(7, s.gn),
                fx(8, b.ctl),
            });
            try b.kernel("ple_conv", &macros, .{ (hp.hc * hp.dim + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{
                fx(0, s.h), fx(1, s.gv), fx(2, s.gn), sl(3, .hist, 0), try b.param(4, "ple_conv1d.weight"), fx(5, b.ctl),
            });
            try b.kernel("ple_keep", &keep, .{ (hp.hc * hp.dim + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.gn), sl(1, .hist, 0), fx(2, b.ctl), fx(3, s.kept_hist) });
        }

        /// The streams read out through a hyper-connection into logits, and their statistics for `top`.
        fn readout(b: *Builder, norm: []const u8, down: []const u8, up: []const u8, add_y: bool) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            try b.hcRead(norm, down, up, add_y);
            const out = try md.headWeight(b.prefix.len != 0);
            if (b.short != 0 and md.head_keep != 0) return b.screenShort(out);
            if (b.short != 0) {
                // The shortlist: the first `short` rows, then the specials' rows behind them in the logits.
                var first = out;
                first.rows = b.short;
                try b.linear(first, s.x, s.logits, .{});
                var tail = out;
                tail.off += special_from * kernels.rowBytes(out.ty, out.k);
                tail.rows = out.rows - special_from;
                try b.linear(tail, s.x, s.logits, .{ .out_off = b.short * 4 });
                b.last().apart = true;
                if (md.draft_seen != 0) {
                    // Then the conversation's own ids beyond the shortlist, by its list.
                    var seen = out;
                    seen.rows = md.draft_seen;
                    try b.linear(seen, s.x, s.logits, .{ .out_off = (b.short + tail.rows) * 4, .list = true });
                    b.last().apart = true;
                }
                return;
            }
            const from = b.steps.items.len;
            try b.linear(out, s.x, s.logits, .{});
            // The trunk's own forwards of a few rows: `add_y` is off in a chunk's, which reads out one row a prompt.
            if (add_y and b.prefix.len == 0 and !md.screen_drafts) if (md.screen) |sc| {
                for (b.steps.items[from..]) |*step| step.when = .whole;
                const rest = b.steps.items.len;
                try b.screened(sc);
                for (b.steps.items[rest..]) |*step| step.when = if (std.mem.eql(u8, step.name, "screen_ban")) .banned else .screened;
            };
            try b.kernel("logit_stats", &.{ mac("VOCAB", hp.vocab), mac("CHUNK", chunk) }, .{ ((hp.vocab + chunk - 1) / chunk + 1) / 2, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.logits), fx(1, s.stats) });
            if (add_y and b.prefix.len == 0) for (b.steps.items[from..]) |*step| {
                step.head = true;
            };
        }

        /// The logits off the hidden states in the scratch's `x`, in two stages (`Screen`).
        fn screened(b: *Builder, sc: Screen) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            std.debug.assert(b.m <= max_rows);
            // PERMALLOY_SCREEN_FULL: every dim though there is a file, to compare the two in one load (PERMALLOY_AB).
            if (if (knob("PERMALLOY_SCREEN_FULL") == null) sc.low else null) |l| {
                try b.add("screen_down", try md.ker.mxMatvec(.{ .ty = .bf16, .k = hp.dim, .n = l.dims, .m = b.m }), &.{ fx(0, l.down), fx(1, s.x), fx(2, l.x) });
                try b.add("screen_x", try md.ker.coarseX(l.dims, b.m), &.{ fx(0, l.x), fx(1, sc.x) });
                try b.add("screen_coarse", try md.ker.coarseMatvec(l.dims, hp.vocab, b.m, hp.vocab, true), &.{ fx(0, l.coarse), fx(1, sc.x), fx(2, s.logits), fx(3, sc.most), fx(4, l.bias) });
            } else {
                try b.add("screen_x", try md.ker.coarseX(hp.dim, b.m), &.{ fx(0, s.x), fx(1, sc.x) });
                try b.add("screen_coarse", try md.ker.coarseMatvec(hp.dim, hp.vocab, b.m, hp.vocab, false), &.{ fx(0, sc.coarse), fx(1, sc.x), fx(2, s.logits), fx(3, sc.most) });
            }
            try b.kernel("screen_ban", &.{mac("VOCAB", hp.vocab)}, .{ 1, 1, 1 }, .{ b.m, 1, 1 }, &.{ fx(0, s.logits), fx(1, sc.most), fx(2, sc.banned) });
            const macros = [_]Macro{ mac("VOCAB", hp.vocab), mac("KEEP", sc.keep), mac("M", b.m) };
            try b.kernel("screen_pick", macros[0..2], .{ 0, 1, 1 }, .{ wide, 1, 1 }, &.{ fx(0, s.logits), fx(1, sc.list), fx(2, sc.most) });
            const own = try md.fileWeight("output.weight");
            const fine = try md.ker.matvec(.{ .ty = own.ty, .k = own.k, .n = sc.keep, .list = true });
            var binds: [2 + max_rows]Bind = undefined;
            binds[0] = fx(0, s.logits);
            binds[1] = fx(1, sc.list);
            for (0..b.m) |m| {
                try b.add("screen_fine", fine, &.{
                    .{ .index = 0, .src = .{ .fixed = own.buf }, .off = own.off },
                    .{ .index = 1, .src = .{ .fixed = s.x }, .off = m * hp.dim * 4 },
                    fx(2, sc.fine[m]),
                    .{ .index = 6, .src = .{ .fixed = sc.list }, .off = m * sc.keep * 4 },
                });
                binds[2 + m] = fx(@intCast(2 + m), sc.fine[m]);
            }
            try b.kernel("screen_put", &macros, .{ (sc.keep + 63) / 64, b.m, 1 }, .{ 64, 1, 1 }, binds[0 .. 2 + b.m]);
        }

        /// A wide round's readout (`Program.wide`): the streams of the forward's last rows (in `gv`: `last_rows`), as
        /// many as `Model.wide_ctl` says, each read out to logits as `readout` reads one, on the chunk family's kernels
        /// and the output head by tiles of `Model.wide_tm` rows (`dense_tile`, which gives a row the logits it gives
        /// it alone). The rows' statistics for `top`.
        fn readoutRows(b: *Builder) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            b.ctl = md.wide_ctl;
            b.h = s.gv;
            // The output head's names, not the MTP head's layer's.
            b.prefix = "";
            try b.hcRead("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false);
            const out = try md.headWeight(false);
            var at: usize = 0;
            while (at < md.wide) : (at += md.wide_tm) {
                try b.add(out.leaf, try md.ker.denseTile(out.ty, out.k, out.rows, md.wide_tm, md.wide_tm, false), &.{
                    .{ .index = 0, .src = .{ .fixed = s.xh }, .off = at * hp.dim * 2 },
                    .{ .index = 1, .src = .{ .fixed = out.buf }, .off = out.off },
                    .{ .index = 2, .src = .{ .fixed = s.logits }, .off = at * hp.vocab * 4 },
                });
                b.last().past = at;
            }
            try b.kernel("logit_stats", &.{ mac("VOCAB", hp.vocab), mac("CHUNK", chunk) }, .{ ((hp.vocab + chunk - 1) / chunk + 1) / 2, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.logits), fx(1, s.stats) });
            b.ctl = md.ctl;
            b.h = null;
        }

        /// `readout` over the shortlist in two stages (`HeadScreen`), `out` the output head.
        fn screenShort(b: *Builder, out: Weight) !void {
            const md = b.md;
            const s = &md.scratch;
            const hs = &md.head_screen.?;
            const copy = md.screen.?.coarse;
            const tail = out.rows - special_group;
            try b.add("screen_x", try md.ker.coarseX(out.k, 1), &.{ fx(0, s.x), fx(1, hs.x) });
            try b.add("screen_coarse", try md.ker.coarseMatvec(out.k, tail, 1, tail, false), &.{
                .{ .index = 0, .src = .{ .fixed = copy }, .off = kernels.Kernels.coarseBytes(out.k, special_group) },
                fx(1, hs.x),
                .{ .index = 2, .src = .{ .fixed = hs.scores }, .off = b.short * 4 },
                .{ .index = 3, .src = .{ .fixed = hs.most }, .off = b.short / 32 * 4 },
            });
            b.last().apart = true;
            try b.add("screen_coarse", try md.ker.coarseMatvec(out.k, b.short, 1, b.short, false), &.{ fx(0, if (hs.list) |l| l.coarse else copy), fx(1, hs.x), fx(2, hs.scores), fx(3, hs.most) });
            b.last().apart = true;
            if (md.draft_seen != 0) {
                // The conversation's own ids stand apart in the weight: their scores are the exact ones.
                var seen = out;
                seen.rows = md.draft_seen;
                try b.linear(seen, s.x, hs.scores, .{ .out_off = (b.short + tail) * 4, .list = true });
                b.last().apart = true;
            }
            const binds = [_]Bind{ fx(0, hs.scores), sl(1, .far, 0), fx(2, hs.kept), fx(3, hs.most), if (hs.list) |l| fx(4, l.ids) else undefined };
            try b.kernel("draft_screen", &.{
                mac("BELOW", b.short),      mac("START", special_group), mac("SPECIAL", special_from),                 mac("GROUP", tail),
                mac("SEEN", md.draft_seen), mac("KEEP", md.head_keep),   mac("LISTED", @intFromBool(hs.list != null)),
            }, .{ 1, 1, 1 }, .{ wide, 1, 1 }, binds[0..if (hs.list != null) 5 else 4]);
            const own = try md.fileWeight("output.weight");
            try b.add("screen_fine", try md.ker.matvec(.{ .ty = own.ty, .k = own.k, .n = md.head_keep, .list = true }), &.{
                .{ .index = 0, .src = .{ .fixed = own.buf }, .off = own.off },
                fx(1, s.x),
                fx(2, hs.fine),
                .{ .index = 6, .src = .{ .fixed = hs.kept }, .off = 4 },
            });
        }

        /// The MTP head (its block is the prefix, its control block the builder's). A row is the token at a
        /// position with the streams the token before it left: h = nextn.eh_proj [embedding | streams], both
        /// normed (kernels/mtp_in.metal), then the block. Behind a forward of the trunk (not `drafting`) the rows
        /// are that forward's tokens and only the block's history takes them: the streams of the token before a
        /// forward's first are in the state, where the last token's then go. A draft is one row and runs the
        /// whole block to logits, off the streams at `before`.
        fn head(b: *Builder, drafting: bool, before: Bind) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            // Where a slot of the state keeps the last token's streams.
            const tail = hp.reach() * hp.hc * hp.dim * 4;
            const slot = mac("SLOT", hp.histBytes() / 4);
            // The embeddings go where a block's output does: none is waiting there.
            try b.rows(md.embd.ty, hp.dim, 1, true, .{ .index = 0, .src = .{ .fixed = s.embd_rows }, .off = md.chunk_rows * kernels.rowBytes(md.embd.ty, hp.dim) }, s.y);
            try b.kernel("mtp_in", &.{ mac("DIM", hp.dim), mac("HC", hp.hc), mac("HALF", @intFromBool(b.m > max_rows)), mac("DRAFT", @intFromBool(drafting)), slot }, .{ 1, 0, 1 }, .{ wide, 1, 1 }, &.{
                fx(0, s.y), fx(1, s.h), before, try b.param(3, "nextn.enorm.weight"), try b.param(4, "nextn.hnorm.weight"), fx(5, s.eh), fx(6, if (drafting) b.ctl else md.ctl),
            });
            if (!drafting) try b.kernel("mtp_keep", &.{ mac("DIM", hp.dim), mac("HC", hp.hc), mac("SLOTS", b.slots), slot }, .{ (hp.hc * hp.dim + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{
                fx(0, s.h), sl(1, .hist, tail), fx(2, md.ctl), .{ .index = 3, .src = .{ .fixed = s.kept_hist }, .off = tail },
            });
            try b.linear(try b.w("nextn.eh_proj.weight"), s.eh, s.h, .{ .halfs = true, .per = hp.hc });
            try b.hcRead("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", false);
            try b.attention(hp.layers / hp.interval, !drafting);
            if (!drafting) return;
            try b.hcRead("hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", true);
            try b.moe();
            try b.readout("nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight", true);
        }

        /// kernels/rows.metal: rows of `k` weights as f32, `copies` times side by side. `ids`: the rows are the
        /// control block's ids', none for an image's token.
        fn rows(b: *Builder, ty: quants.GgmlType, k: usize, copies: usize, ids: bool, src: Bind, out: Buf) !void {
            const unit: usize = if (ty.isQuantized()) ty.unitElems() else 4;
            try b.kernel("rows", &.{ mac("TY", @backingInt(ty)), mac("K", k), mac("COPIES", copies), mac("IDS", @intFromBool(ids)) }, .{ (k / unit + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{
                src, fx(1, out), fx(2, b.ctl),
            });
        }
    };

    /// Lanes a value dim of `gdn_step`.
    fn gdnLanes(hp: Hparams) usize {
        return @min(4, wide / hp.dk);
    }

    fn fx(index: u8, buf: Buf) Bind {
        return .{ .index = index, .src = .{ .fixed = buf } };
    }

    fn sl(index: u8, slot: Slot, off: usize) Bind {
        return .{ .index = index, .src = .{ .slot = slot }, .off = off };
    }

    fn mac(name: []const u8, value: usize) Macro {
        return .{ .name = name, .value = @intCast(value) };
    }

    /// PERMALLOY_PROFILE: prints where the GPU time of the forwards since the last report went, slowest kernel first.
    /// PERMALLOY_STEP_AB: its report (not `timingReport`'s: the timing itself waits for the status of a polled buffer).
    pub fn report(md: *Model) void {
        if (md.step_trial) |*trial| trial.report(md.gpa) catch {};
        const tables = &(md.profile orelse return);
        for (tables, &md.forwards, 0..) |*table, *count, i| {
            if (count.* == 0) continue;
            const forwards: f64 = @floatFromInt(count.*);
            count.* = 0;
            const Order = struct {
                values: []const Timing,
                pub fn lessThan(o: @This(), a: usize, b: usize) bool {
                    return o.values[a].seconds > o.values[b].seconds;
                }
            };
            table.sort(Order{ .values = table.values() });
            var total: f64 = 0;
            for (table.values()) |t| total += t.seconds;
            const p: Program = @fromBackingInt(@intCast(i));
            std.debug.print("forwards ({s} {d}): {d:.0}, {d:.3} ms of GPU each\n", .{ std.enums.tagName(Program, p) orelse "rows", p.rows(md.chunk_rows), forwards, total * 1000 / forwards });
            for (table.keys(), table.values()) |name, t| {
                std.debug.print("  {s:<28} {d:>5.1} calls {d:>7.3} ms {d:>5.1}%\n", .{ name, @as(f64, @floatFromInt(t.calls)) / forwards, t.seconds * 1000 / forwards, t.seconds * 100 / total });
            }
            table.clearRetainingCapacity();
        }
    }

    /// PERMALLOY_TIMING: the request's time by part, then reset.
    pub fn timingReport(md: *Model) void {
        if (!clock.on) return;
        const t = &clock;
        // The bench build's check of the GPU's speed (a slow period shows apart from code changes).
        if (bench) md.reference() catch {};
        if (md.trial) |*trial| trial.report(md.gpa) catch {};
        if (md.head_trial) |*trial| trial.report(md.gpa) catch {};
        const names = Clock.names;
        for (names, 0..) |name, k| {
            const n = t.forwards[k];
            if (t.unstamped[k] > 0) std.debug.print("timing {s}: {d} forwards left out, without GPU stamps\n", .{ name, t.unstamped[k] });
            if (n == 0) continue;
            std.debug.print("timing {s}: {d} forwards, {d:.2} rows each, ms each: prep {d:.3} ngrams {d:.3} embd {d:.3} encode {d:.3} wait {d:.3} run {d:.3} gpu {d:.3}; {d:.1} command buffers, {d:.0} dispatches each, {d:.0} of them behind a barrier\n", .{
                name,                n,                  per(t.rows[k], n),  ms(t.prep_ns[k], n),  ms(t.ngrams_ns[k], n),   ms(t.embd_ns[k], n),   ms(t.encode_ns[k], n),
                ms(t.wait_ns[k], n), ms(t.run_ns[k], n), ms(t.gpu_ns[k], n), per(t.cmdbufs[k], n), per(t.dispatches[k], n), per(t.barriers[k], n),
            });
            std.debug.print("timing {s} gaps: ms each: sched {d:.3} (driver {d:.3}) between {d:.3} wake {d:.3}; {d} forwards waited over 1 ms past their GPU time, the most {d:.3} ms\n", .{
                name, ms(t.sched_ns[k], n), ms(t.driver_ns[k], n), ms(t.between_ns[k], n), ms(t.wake_ns[k], n), t.slow[k], ms(t.worst_ns[k], 1),
            });
        }
        for (t.by_rows, 0..) |n, i| {
            if (n == 0) continue;
            std.debug.print("timing decode rows {d}: {d} forwards, ms each: gpu {d:.3} wait {d:.3}\n", .{ i + 1, n, ms(t.by_rows_gpu_ns[i], n), ms(t.by_rows_wait_ns[i], n) });
        }
        for (t.wide, WideStats.buckets, 0..) |w, upto, i| {
            if (w.rounds == 0) continue;
            const from = if (i == 0) 1 else WideStats.buckets[i - 1] + 1;
            std.debug.print("timing wide out {d}-{d}: {d} rounds, rows run {d:.1} each, read out {d:.1}, drafts stood {d:.1}; ms each: run {d:.3} gpu {d:.3} readout gpu {d:.3}; top {d:.4} ms a row; {d} breaks, rows lost behind them {d:.1} a break, drafts run again {d:.1} a break\n", .{
                from,                       upto,                 w.rounds, per(w.rows, w.rounds), per(w.out, w.rounds),   per(w.stood, w.rounds), ms(w.run_ns, w.rounds), ms(w.gpu_ns, w.rounds),
                ms(w.readout_ns, w.rounds), ms(w.top_ns, w.tops), w.breaks, per(w.lost, w.breaks), per(w.again, w.breaks),
            });
        }
        if (t.wide_exits + t.wide_settles > 0) {
            std.debug.print("timing wide exits: {d} chunk forwards of {d:.1} rows each, {d:.3} ms each; {d} row-family forwards ran {d:.1} rows again each\n", .{
                t.wide_exits, per(t.wide_exit_rows, t.wide_exits), ms(t.wide_exit_ns, t.wide_exits), t.wide_settles, per(t.wide_settle_rows, t.wide_settles),
            });
        }
        if (md.share) |b| {
            const counts = b.as(u32);
            for (2..slots + 1) |m| {
                var layers: u64 = 0;
                var sum: u64 = 0;
                for (0..64) |u| {
                    layers += counts[m * 64 + u];
                    sum += @as(u64, counts[m * 64 + u]) * u;
                }
                if (layers == 0) continue;
                // f: the share of picks that go to an expert an earlier row of the same forward picked.
                const f = 1 - per(sum, layers) / @as(f64, @floatFromInt(m * md.hp.picks));
                std.debug.print("timing share rows {d}: {d} layer-forwards, {d:.2} distinct experts of {d} picks, f {d:.3}; histogram", .{ m, layers, per(sum, layers), m * md.hp.picks, f });
                for (0..64) |u| if (counts[m * 64 + u] != 0) std.debug.print(" {d}:{d}", .{ u, counts[m * 64 + u] });
                std.debug.print("\n", .{});
            }
            @memset(b.bytes(), 0);
        }
        std.debug.print("timing tokens: {d}, ms per token: next {d:.3} (slot step {d:.3}, top {d:.3}, pick {d:.4}); top {d:.3} ms a call; drafts {d}, {d:.3} ms each (head run + top); state copies {d}\n", .{
            t.tokens,             ms(t.next_ns, t.tokens), ms(t.step_ns, t.tokens),  ms(t.top_ns, t.tokens), ms(t.pick_ns, t.tokens),
            ms(t.top_ns, t.tops), t.drafts,                ms(t.draft_ns, t.drafts), t.blits,
        });
        if (t.made > 0) {
            if (t.links[0] != 0) {
                std.debug.print("timing links: gpu ms by a pass's place in the run:", .{});
                for (t.links, t.link_ns) |n, ns| if (n != 0) std.debug.print(" {d:.3} ({d})", .{ ms(ns, n), n });
                std.debug.print("\n", .{});
            }
            std.debug.print("timing shortlists: head drafts {d} made, {d} came, {d} over the shortlist; missed made/came:", .{ t.made, t.came, t.short_drafts });
            for (shortlists, t.short_made, t.short_came) |l, m, c| std.debug.print(" <{d}{s} {d}/{d}", .{ l.below / 1024, if (l.seen) "K+seen" else "K", m, c });
            std.debug.print("\n", .{});
        }
        t.* = .{ .on = true };
    }

    fn ms(ns: u64, n: u64) f64 {
        return @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(@max(n, 1)));
    }

    fn per(x: u64, n: u64) f64 {
        return @as(f64, @floatFromInt(x)) / @as(f64, @floatFromInt(@max(n, 1)));
    }

    /// PERMALLOY_TIMING: one line a phase of the load, its wall time since `at` (then moved to now).
    pub fn loadPhase(comptime what: []const u8, at: *u64) void {
        if (os.setting("PERMALLOY_TIMING") == null) return;
        std.debug.print("timing load: " ++ what ++ " {d:.0} ms\n", .{os.msSince(at.*)});
        at.* = os.nowNs();
    }

    /// Builds the forwards now rather than in the first request.
    pub fn warm(md: *Model) !void {
        if (md.dense_half) md.halfs_mode = .collect;
        try md.buildAll();
        if (md.halfs_mode == .collect) try md.keepDenseHalfs();
        // A pass and its draw have `link_steps` places for their grids.
        if (md.links != null and (try md.program(.chain_short)).len >= link_steps) md.links = null;
    }

    /// PERMALLOY_TURNS (bench): the settings a reply runs under, by turns, a letter each: `s` rows staged before the
    /// forward is encoded, `a` beside it, `g` drafts drawn on the GPU too, `w` with the trunk
    /// waited for by polling too, `r` as `g` under PERMALLOY_CHAIN=0.65 and PERMALLOY_LEAST=0.3,
    /// a digit as `g` under that many tenths of PERMALLOY_CHAIN. Replies of one load compare better than two loads.
    pub fn takeTurn(md: *Model, reply: usize) void {
        const list = std.mem.span(knob("PERMALLOY_TURNS") orelse return);
        if (list.len == 0) return;
        const c = list[reply % list.len];
        const cut: ?f32 = if (std.ascii.isDigit(c)) @as(f32, @floatFromInt(c - '0')) / 10 else null;
        const level = if (cut != null) 2 else std.mem.indexOfScalar(u8, "sagwr", c) orelse return;
        md.staging.wait();
        md.ahead_of = null;
        if (md.links != null) md.links_kept = md.links;
        md.links = if (level >= 2) md.links_kept else null;
        md.stage_serial = level == 0;
        md.spin = level == 3;
        const tuning = Tuning.resolve(md.banked.count() != 0);
        md.chain = cut orelse if (level == 4) 0.65 else tuning.chain;
        md.least = if (level == 4) 0.3 else tuning.least;
        std.debug.print("turn {c}\n", .{c});
    }

    /// PERMALLOY_GPU_CHAIN: what `draftChain` works in.
    pub fn makeLinks(md: *Model) !void {
        if (!md.hp.mtp or md.draft_below == 0) return;
        const row = kernels.rowBytes(md.embd.ty, md.hp.dim);
        const specials = md.hp.vocab - special_from;
        var l: Links = undefined;
        l.pick = try md.ker.get("draft_pick", &.{ mac("DIM", row / 2), mac("STEPS", link_steps), mac("CANDS", sample_cands), mac("KEEP", md.head_keep) });
        if (!l.pick.holds(.{ wide, 1, 1 })) return;
        try l.pick.check(metal.Arg.mask(md.pickArgs()), .{ wide, 1, 1 });
        for (&l.ctl) |*c| c.* = try md.dev.hostBuffer(@sizeOf(Ctl));
        l.picks = try md.dev.hostBuffer(l.ctl.len * @sizeOf(Pick));
        l.drawn = try md.dev.hostBuffer((l.ctl.len + 1) * @sizeOf(Drawn));
        l.plan = try md.dev.hostBuffer(l.ctl.len * link_steps * 12);
        l.grids = try md.dev.hostBuffer(l.ctl.len * link_steps * 12);
        l.embd = try md.dev.hostBuffer((md.draft_below + specials) * row);
        if (md.draft_ids.len == 0) @memcpy(l.embd.bytes()[0 .. md.draft_below * row], md.embd.data[0 .. md.draft_below * row]);
        for (md.draft_ids, 0..) |id, i| @memcpy(l.embd.bytes()[i * row ..][0..row], md.embd.data[id * row ..][0..row]);
        @memcpy(l.embd.bytes()[md.draft_below * row ..][0 .. specials * row], md.embd.data[special_from * row ..][0 .. specials * row]);
        md.links = l;
        md.gpu_chain = true;
    }

    /// The buffers kernels/draft_pick.metal takes: the places a screen kept are the last.
    fn pickArgs(md: *const Model) usize {
        return if (md.head_keep != 0) 11 else 10;
    }

    /// The head's shortlist is `ids` from here on, in place of those below `draft_below` (none: it stays).
    fn listDrafts(md: *Model, ids: []const u32) !void {
        if (ids.len == 0) return;
        md.draft_ids = try md.gpa.dupe(u32, ids);
        md.draft_below = ids.len;
        md.draft_listed = try .initEmpty(md.gpa, special_from);
        for (ids) |id| md.draft_listed.set(id);
    }

    /// Whether the head's shortlist holds `id`, the specials and the conversation's own ids aside.
    fn lists(md: *const Model, id: u32) bool {
        if (md.draft_ids.len == 0) return id < md.draft_below;
        return id < special_from and md.draft_listed.isSet(id);
    }

    /// The output head's rows of `draft_ids` at 2 bits, side by side, for the first stage to read them in one go.
    fn coarseList(md: *Model) !Buf {
        const wt = try md.fileWeight("output.weight");
        const src = md.file.tensors.get("output.weight").?.data;
        const row = kernels.rowBytes(wt.ty, wt.k);
        const share = 8192;
        const d = md.dev;
        const to = try d.buffer(kernels.Kernels.coarseBytes(wt.k, md.draft_ids.len));
        const rows = try d.hostBuffer(share * row);
        defer rows.deinit();
        const floats = try d.buffer(share * wt.k * 4);
        defer floats.deinit();
        var at: usize = 0;
        while (at < md.draft_ids.len) : (at += share) {
            const ids = md.draft_ids[at..@min(at + share, md.draft_ids.len)];
            for (ids, 0..) |id, i| @memcpy(rows.bytes()[i * row ..][0..row], src[id * row ..][0..row]);
            d.publish(rows, 0, ids.len * row);
            const pool = metal.Pool.open();
            defer pool.close();
            const cmds = d.commands();
            const floated = cmds.launch(try md.ker.dequant(wt.ty, ids.len * wt.k), &.{ .of(rows), .of(floats) });
            cmds.barrier();
            const coarsened = cmds.launch(try md.ker.coarsePack(wt.k, ids.len), &.{ .of(floats), .{ .buf = .{ to, kernels.Kernels.coarseBytes(wt.k, at) } } });
            cmds.commit();
            try floated;
            try coarsened;
            try cmds.wait();
        }
        return to;
    }

    /// `head_screen` for `keep` places, off `screen`'s copy.
    fn makeHeadScreen(md: *Model, keep: usize) !void {
        if (keep == 0 or md.screen == null or md.draft_below == 0 or md.draft_below % 32 != 0) return;
        md.head_keep = @min(keep, HeadScreen.most_kept);
        const d = md.dev;
        const places = md.draft_below + md.hp.vocab - special_group + md.draft_seen;
        md.head_screen = .{
            .x = try d.buffer(kernels.Kernels.coarseXBytes(md.hp.dim)),
            .scores = try d.buffer(places * 4),
            .most = try d.buffer((places + 31) / 32 * 4),
            .kept = try d.hostBuffer((1 + 2 * HeadScreen.most_kept) * 4),
            .fine = try d.hostBuffer(HeadScreen.most_kept * 4),
        };
        if (md.draft_ids.len == 0) return;
        const ids = try d.hostBuffer(md.draft_ids.len * 4);
        @memcpy(ids.as(u32)[0..md.draft_ids.len], md.draft_ids);
        d.publish(ids, 0, md.draft_ids.len * 4);
        md.head_screen.?.list = .{ .ids = ids, .coarse = try md.coarseList() };
    }

    /// Whether `draftChain` can make the drafts behind the state in `st`.
    pub fn canChain(md: *const Model, st: *State) bool {
        if (md.links == null or st.far_embd == null or (md.short_check and md.head_keep == 0) or md.profile != null) return false;
        st.seen(md);
        return md.shortFits(st);
    }

    /// The threadgroups of a head pass's step over one row, with `blocks` whole QSA blocks before its end.
    fn headGrid(step: Step, blocks: usize, sparse: bool) [3]usize {
        if (step.when != .always and !sparse) return @splat(0);
        var groups = step.launch.groups;
        if (step.when == .per_block) groups[0] = (blocks + qsa_score_sgs * qsa_score_blocks - 1) / (qsa_score_sgs * qsa_score_blocks);
        if (step.rows) |r| groups[r.axis] = (r.mul + r.per - 1) / r.per + r.plus;
        return groups;
    }

    /// Up to `picks.len` drafts behind `token`, drawn on the GPU by `picks` (its sampler fields, `chain` and `u` set;
    /// the rest is set here): how many were made, each in `out`. As as many `draftCands`, each with its draw.
    pub fn draftChain(md: *Model, st: *State, token: u32, picks: []Pick, out: []*const Drawn) !usize {
        const t_draft = os.nowNs();
        const l = &md.links.?;
        const hp = md.hp;
        const c = hp.compress;
        const n = st.ids.items.len;
        st.seen(md);
        const specials = hp.vocab - special_from;
        const next = (try md.place(null, st.where.items[n - 1], token))[0];
        const drawn = l.drawn.as(Drawn);
        drawn[0].run = 1;
        const plan = l.plan.as([3]u32);
        const grids = l.grids.as([3]u32);
        @memset(grids, @splat(0));
        const row = kernels.rowBytes(md.embd.ty, hp.dim);
        const row_at = md.chunk_rows * row;
        const pool = metal.Pool.open();
        defer pool.close();
        var passes: [slots - 1]metal.Commands = undefined;
        const polled = md.wakes();
        var counts: [slots - 1]u64 = undefined;
        var committed: f64 = 0;
        for (picks, 0..) |*p, k| {
            const at = n - 1 + k;
            const ctl = &l.ctl[k].as(Ctl)[0];
            ctl.pos = @intCast(at);
            ctl.n = 1;
            ctl.cur = if (k == 0) st.cur else 0;
            ctl.ids[0] = if (k == 0) token else 0;
            if (k == 0) {
                md.head_ctl.as(Ctl)[0].ids[0] = token;
                md.stageEmbd(ctl.ids[0..1], true);
            }
            md.angles(&ctl.cos[0], &ctl.sin[0], @splat(@intCast(next + k)));
            if (at % c == c - 1) {
                const first = at + 2 - c;
                md.angles(&ctl.block_cos[0], &ctl.block_sin[0], if (first < n) st.where.items[first] else @splat(@intCast(next + first - n)));
            }
            p.places = @intCast(md.draft_below + specials + @min(st.far_n, md.draft_seen));
            p.below = @intCast(md.draft_below);
            p.special_from = special_from;
            p.specials = @intCast(specials);
            // Where the chain has a top-k, no more are looked for: a top-p ahead of it takes its share of those.
            p.keep = if (p.cutsTo()) |most| @min(most, sample_cands) else sample_cands;
            p.last = @intFromBool(k + 1 == picks.len);
            l.picks.as(Pick)[k] = p.*;
        }
        // The grids of every pass before the first is committed: it writes the second's.
        const chain_steps = try md.program(.chain_short);
        for (1..picks.len) |k| {
            const blocks = (n + k) / c;
            for (chain_steps, 0..) |step, i| {
                for (&plan[(k - 1) * link_steps + i], headGrid(step, blocks, blocks > hp.budget / c)) |*to, g| to.* = @intCast(g);
            }
            plan[k * link_steps - 1] = .{ 1, 1, 1 };
        }
        for (0..picks.len) |k| {
            const steps = if (k == 0) try md.program(.draft_short) else chain_steps;
            const blocks = (n + k) / c;
            const sparse = blocks > hp.budget / c;
            var cmds = md.dev.concurrent();
            var wait = false;
            for (steps, 0..) |step, i| {
                wait = wait or step.wait;
                if (step.when != .always and !sparse) continue;
                cmds.setPipeline(step.launch.pipeline);
                for (step.binds) |bind| cmds.setBuffer(switch (bind.src) {
                    .fixed => |buf| if (buf.key() == md.head_ctl.key()) l.ctl[k] else buf,
                    .slot => |field| st.buf(field),
                }, bind.off, bind.index);
                if (wait) cmds.barrier();
                wait = false;
                if (k == 0) cmds.dispatch(headGrid(step, blocks, sparse), step.launch.group) else cmds.dispatchFrom(l.grids, ((k - 1) * link_steps + i) * 12, step.launch.group);
            }
            cmds.setPipeline(l.pick);
            const to = k * link_steps * 12;
            const args = [_]metal.Arg{
                .of(if (md.head_keep != 0) md.head_screen.?.fine else md.scratch.logits), .of(st.far),
                .{ .buf = .{ l.picks, k * @sizeOf(Pick) } },                              .{ .buf = .{ l.drawn, (k + 1) * @sizeOf(Drawn) } },
                .{ .buf = .{ l.drawn, k * @sizeOf(Drawn) } },                             .of(l.embd),
                .of(st.far_embd.?),                                                       .{ .buf = .{ md.scratch.embd_rows, row_at } },
                .{ .buf = .{ l.plan, to } },                                              .{ .buf = .{ l.grids, to } },
                if (md.head_keep != 0) .of(md.head_screen.?.kept) else .none,
            };
            cmds.setArgs(args[0..md.pickArgs()]);
            cmds.barrier();
            if (k == 0) cmds.dispatch(.{ 1, 1, 1 }, .{ wide, 1, 1 }) else cmds.dispatchFrom(l.grids, (k * link_steps - 1) * 12, .{ wide, 1, 1 });
            if (k == 0) committed = metal.hostSeconds();
            if (k + 1 == picks.len) {
                if (md.commitAwake(cmds, polled)) |at| counts[k] = at;
            } else if (polled) counts[k] = cmds.commitCounted(&md.done) else cmds.commit();
            passes[k] = cmds;
            try md.behind.add(cmds, false, gpu_limit);
        }
        const t_commit = os.nowNs();
        md.ahead_of = null;
        md.stageAhead(st, token);
        var made: usize = 0;
        for (passes[0..picks.len], 1..) |p, k| {
            if (polled) {
                try p.poll(md.done, counts[k - 1], gpu_limit);
            } else try p.spin();
            out[k - 1] = &drawn[k];
            made = k;
            if (drawn[k].kept == 0) break;
            md.stageAhead(st, drawn[k].id);
            if (drawn[k].more == 0) break;
        }
        if (clock.on) timing: {
            const t_end = os.nowNs();
            const woke = metal.hostSeconds();
            if (polled) for (passes[0..made]) |p| try p.spin();
            const kind = Clock.kind(.chain_short);
            var stamps: [slots - 1]metal.Times = undefined;
            var gpu: f64 = 0;
            for (passes[0..made], stamps[0..made]) |p, *t| {
                t.* = p.times() orelse {
                    clock.unstamped[kind] += made;
                    break :timing;
                };
                gpu += t.gpu();
            }
            clock.forwards[kind] += made;
            clock.rows[kind] += made;
            clock.encode_ns[kind] += t_commit - t_draft;
            clock.wait_ns[kind] += t_end - t_commit;
            clock.run_ns[kind] += t_end - t_draft;
            clock.cmdbufs[kind] += picks.len;
            clock.gpu_ns[kind] += @intFromFloat(gpu * 1e9);
            for (stamps[0..made], clock.link_ns[0..made], clock.links[0..made]) |t, *ns, *count| {
                ns.* += @intFromFloat(t.gpu() * 1e9);
                count.* += 1;
            }
            const first = stamps[0];
            clock.sched_ns[kind] += @intFromFloat(@max(0, first.gpu_start - committed) * 1e9);
            clock.driver_ns[kind] += @intFromFloat(@max(0, first.gpu_start - first.kernel_start) * 1e9);
            clock.wake_ns[kind] += @intFromFloat(@max(0, woke - stamps[made - 1].gpu_end) * 1e9);
            for (1..made) |k| clock.between_ns[kind] += @intFromFloat(@max(0, stamps[k].gpu_start - stamps[k - 1].gpu_end) * 1e9);
            const extra = (t_end - t_commit) -| @as(u64, @intFromFloat(gpu * 1e9));
            if (extra > 1_000_000) clock.slow[kind] += 1;
            clock.worst_ns[kind] = @max(clock.worst_ns[kind], extra);
            if (md.stall_ms != 0 and extra >= md.stall_ms * 1_000_000) std.debug.print("stall at {d:.3} {s}: a run of {d}, waited {d:.1} ms past its {d:.3} ms of GPU\n", .{ committed, Clock.names[kind], made, @as(f64, @floatFromInt(extra)) / 1e6, gpu * 1e3 });
            clock.draft_ns += t_end - t_draft;
            clock.drafts += made;
            clock.short_drafts += made;
        }
        if (md.head_trial != null) try md.runHeadTrial(st, token);
        if (bench and md.short_check) try md.chainCheck(st, token, l.picks.as(Pick)[0], &drawn[1]);
        return made;
    }

    /// PERMALLOY_SHORTCHECK (bench) where the drafts are drawn on the GPU: what the first pass of a run left (`d`, by `o`)
    /// against the full head's pass on the same state. Prints `chaincheck <candidates> <1 if they are the full head's best
    /// of the shortlist's ids, best first, the lower id on a tie> <the widest gap of a chance's logarithm> <the largest
    /// chance of one that is missing>`.
    fn chainCheck(md: *Model, st: *State, token: u32, o: Pick, d: *const Drawn) !void {
        const below = md.draft_below;
        md.draft_below = 0;
        defer md.draft_below = below;
        if (try md.runDraft(st, token, 0)) return error.ShortlistStillOn;
        md.draft_below = below;
        const full = md.scratch.logits.as(f32)[0..md.hp.vocab];
        const far = st.far.as(u32)[0..@min(st.far_n, md.draft_seen)];
        var best: [sample_cands]Cand = undefined;
        var n: usize = 0;
        for (full, 0..) |v, i| {
            const id: u32 = @intCast(i);
            if (md.lists(id) or id >= special_from or std.mem.indexOfScalar(u32, far, id) != null) Cand.keep(&best, &n, .{ .id = id, .logit = v });
        }
        var same = true;
        var worst: f64 = 0;
        var missing: f64 = 0;
        for (d.ids[0..d.n], d.p[0..d.n], best[0..d.n]) |id, p, want| {
            same = same and id == want.id;
            if (std.mem.indexOfScalar(u32, d.ids[0..d.n], want.id) == null) missing = @max(missing, d.p[0] * @exp((want.logit - full[d.ids[0]]) / o.temperature));
            const gap = @log(@as(f64, p) / d.p[0]) - (@as(f64, full[id]) - full[d.ids[0]]) / o.temperature;
            worst = @max(worst, @abs(gap));
        }
        std.debug.print("chaincheck {d} {d} {e:.2} {e:.2}\n", .{ d.n, @intFromBool(same), worst, missing });
    }

    /// PERMALLOY_HEAD_AB: the head's first pass behind `token`, plain and under each variant.
    fn runHeadTrial(md: *Model, st: *State, token: u32) !void {
        const t = &md.head_trial.?;
        const timed = clock.on;
        clock.on = false;
        defer clock.on = timed;
        const order = try md.gpa.alloc(usize, t.variants.len + 1);
        defer md.gpa.free(order);
        for (order, 0..) |*o, i| o.* = i;
        var prng = std.Random.DefaultPrng.init(t.turn);
        prng.random().shuffle(usize, order);
        t.turn += 1;
        const below = md.draft_below;
        const keep = md.head_keep;
        const from = t.samples.items.len;
        errdefer t.samples.shrinkRetainingCapacity(from);
        var base: ?f64 = null;
        // A pass ahead of the timed ones, for the first of them to follow one as the others do.
        for (0..order.len + 1) |i| {
            const v = if (i == 0) 0 else order[i - 1];
            if (v != 0) {
                Trial.active = t.variants[v - 1];
                std.mem.swap([Program.count]?[]const Step, &md.programs, &t.programs[v - 1]);
                if (knob("PERMALLOY_DRAFT_SHORT")) |text| md.draft_below = @min(below, std.fmt.parseInt(usize, std.mem.span(text), 10) catch below);
                if (keep != 0) if (knob("PERMALLOY_HEAD_SCREEN")) |text| {
                    md.head_keep = @min(HeadScreen.most_kept, std.fmt.parseInt(usize, std.mem.span(text), 10) catch keep);
                };
            }
            defer if (v != 0) {
                md.draft_below = below;
                md.head_keep = keep;
                std.mem.swap([Program.count]?[]const Step, &md.programs, &t.programs[v - 1]);
                Trial.active = null;
            };
            if (!try md.runDraft(st, token, 0)) return error.ShortlistOff;
            if (i == 0) continue;
            const Place = struct {
                md: *const Model,
                st: *const State,
                fn id(p: @This(), at: usize) u32 {
                    return p.md.shortId(p.st, at);
                }
            };
            t.dists[v] = HeadTrial.cut(md.shortRow(st), Place{ .md = md, .st = st }, Place.id, false);
            if (v == 0) base = md.last_gpu else try Trial.keep(&t.samples, md.gpa, &t.lost, md.last_gpu, HeadTrial.Sample{ .variant = v - 1, .base = 0, .ms = 0 });
        }
        Trial.pair(&t.samples, from, &t.lost, base);
        t.waits = true;
    }

    /// Every program, built twice: once to list the kernels, which are then compiled side by side, and once with them.
    fn buildAll(md: *Model) !void {
        md.ker.list();
        md.buildEach() catch |e| {
            md.ker.compileListed() catch {};
            return e;
        };
        try md.ker.compileListed();
        md.dropPrograms();
        try md.buildEach();
    }

    fn buildEach(md: *Model) !void {
        try md.makeSettle();
        for (0..Program.count) |i| {
            const p: Program = @fromBackingInt(@intCast(i));
            if (p.drafting() and !md.hp.mtp) continue;
            if ((p == .draft_short or p == .chain_short) and md.draft_below == 0) continue;
            if (p == .wide and md.wide == 0) continue;
            _ = try md.program(p);
        }
    }

    fn dropPrograms(md: *Model) void {
        for (&md.programs) |*slot| if (slot.*) |steps| {
            for (steps) |step| md.gpa.free(step.binds);
            md.gpa.free(steps);
            slot.* = null;
        };
    }

    /// PERMALLOY_DENSE_HALF: the weights `buildAll` listed, decoded to halfs now by the kernel the forwards ran
    /// (`dequantHalf`, so the halfs are the same bits), then the forwards built again to read them. If they do not
    /// fit the working set, the forwards stay as built and decode as before.
    fn keepDenseHalfs(md: *Model) !void {
        md.halfs_mode = .off;
        var bytes: usize = 0;
        for (md.dense_halfs.values()) |h| bytes += h.wt.k * h.wt.rows * 2;
        const mb = bytes >> 20;
        // The conversations' states are made after `warm`: their room stays theirs. `md.fit` is without the
        // reserve `load` made for these halfs (`denseHalfBound`), so that reserve counts as free here.
        const room = md.free(md.fit) -| md.fit.conversations * State.bytes(md);
        if (bytes > room) {
            std.debug.print("dense halfs: {d} weights, {d} MB, do not fit ({d} MB free): off\n", .{ md.dense_halfs.count(), mb, room >> 20 });
            md.dense_halfs.clearAndFree(md.gpa);
            return;
        }
        const pool = metal.Pool.open();
        defer pool.close();
        var cmds = md.dev.concurrent();
        for (md.dense_halfs.values()) |*h| {
            h.buf = try md.dev.buffer(h.wt.k * h.wt.rows * 2);
            const l = try md.ker.dequantHalf(h.wt.ty, h.wt.k * h.wt.rows);
            // An encoder must end, whatever became of its dispatches.
            cmds.launch(l, &.{ .{ .buf = .{ h.wt.buf, h.wt.off } }, .of(h.buf.?) }) catch |e| {
                cmds.commit();
                return e;
            };
        }
        cmds.commit();
        try cmds.wait();
        md.dropPrograms();
        md.halfs_mode = .use;
        try md.buildAll();
        md.halfs_mode = .off;
        std.debug.print("dense halfs: {d} weights, {d} MB, decoded once\n", .{ md.dense_halfs.count(), mb });
    }

    /// What the kept halfs can take at most: every dense weight of a block (not an expert bank, not a conv kernel) as
    /// halfs. The forwards decode a subset of these, so the load reserves this much and `keepDenseHalfs` checks
    /// the real sum.
    fn denseHalfBound(md: *const Model) usize {
        var bytes: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (t.n_dims != 2 or !std.mem.startsWith(u8, name, "blk.") or isParam(name, t)) continue;
            if (std.mem.indexOf(u8, name, "_exps") != null) continue;
            bytes += @as(usize, @intCast(t.elems())) * 2;
        }
        return bytes;
    }

    /// The kept halfs of `wt` for a chunk or wide forward's matrix units (PERMALLOY_DENSE_HALF), else null: the
    /// forward decodes it into the scratch each time. While collecting, it lists `wt` and gives null.
    fn halfOf(md: *Model, wt: Weight) !?Buf {
        switch (md.halfs_mode) {
            .off => return null,
            .collect => {
                const gop = try md.dense_halfs.getOrPut(md.gpa, .{ .buf = wt.buf.key(), .off = wt.off });
                if (!gop.found_existing) gop.value_ptr.* = .{ .wt = wt };
                return null;
            },
            .use => return (md.dense_halfs.get(.{ .buf = wt.buf.key(), .off = wt.off }) orelse return null).buf,
        }
    }

    /// The dispatches of `which`, built (and its kernels compiled) on first use.
    fn program(md: *Model, which: Program) ![]const Step {
        if (md.programs[@backingInt(which)]) |p| return p;
        const hp = md.hp;
        const s = &md.scratch;
        const small = which == .chunk_small or which == .wide;
        const tile: usize = if (small and md.moe_small_tile != 0) md.moe_small_tile else if (md.nax) (if (small) kernels.MOE_TILE_ROWS else kernels.moeLongRows()) else if (small) kernels.MOE_SMALL_TILE_ROWS else kernels.MOE_SIMD_TILE_ROWS;
        const off_packed = if (knob("PERMALLOY_WIDE_PACKED")) |v| v[0] -| '0' else if (fast()) speed_profile.wide_packed else 0;
        const packed_before = md.mx_bytes;
        defer md.packReport(packed_before);
        if (which.chunked() and overlaps() and md.wh_other == null) md.wh_other = try md.dev.buffer(s.wh.len());
        var b = Builder{ .md = md, .picks = md.hp.picks, .m = which.rows(md.chunk_rows), .slots = which.states(md.slots), .ctl = md.ctl, .tile = tile, .small = small, .off_packed = md.nax and (if (which == .wide) off_packed >= 1 else which == .chunk_small and off_packed >= 2) };
        var prefix: [16]u8 = undefined;
        // Where a slot of the state keeps the last token's streams.
        const last = hp.reach() * hp.hc * hp.dim * 4;
        if (which.drafting()) {
            b.ctl = md.head_ctl;
            b.prefix = try std.fmt.bufPrint(&prefix, "blk.{d}.", .{hp.layers});
            if (which == .draft_short or which == .chain_short) b.short = md.draft_below;
            if (knob("PERMALLOY_HEAD_PICKS")) |v| b.picks = std.math.clamp(std.fmt.parseInt(usize, std.mem.span(v), 10) catch hp.picks, 1, hp.picks);
            try b.head(true, if (which == .draft or which == .draft_short) sl(2, .hist, last) else fx(2, s.h));
            markWaits(b.steps.items);
            md.programs[@backingInt(which)] = try b.steps.toOwnedSlice(md.gpa);
            return md.programs[@backingInt(which)].?;
        }
        try b.rows(md.embd.ty, hp.dim, hp.hc, true, fx(0, s.embd_rows), s.h);
        var pending = false;
        for (0..hp.layers) |layer| {
            b.prefix = try std.fmt.bufPrint(&prefix, "blk.{d}.", .{layer});
            if (layer == hp.ple_layer) {
                if (pending) try b.streams(true, null);
                pending = false;
                try b.ple();
            }
            if (!dropped('a', layer)) {
                try b.hcRead("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", pending);
                if (hp.isAttention(layer)) try b.attention(layer / hp.interval, false) else try b.gdn(layer - layer / hp.interval);
                pending = true;
            }
            if (!dropped('m', layer)) {
                try b.hcRead("hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", pending);
                // Behind `hcRead`, which adds the block before this one with the picks that one had.
                b.picks = layerPicks(layer, hp.picks);
                try b.moe();
                pending = true;
            }
        }
        b.prefix = "";
        const readout_from = b.steps.items.len;
        if (which == .wide) {
            // The rows to read out, last of the forward, where the MTP head's block leaves them be.
            try b.streams(true, null);
            try b.kernel("last_rows", &.{mac("XS", hp.hc * hp.dim)}, .{ (hp.hc * hp.dim + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.h), fx(1, s.gv), fx(2, md.ctl), fx(3, md.wide_ctl) });
            b.last().out_rows = true;
        } else if (which != .chunk and which != .chunk_small) {
            try b.readout("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", true);
        } else {
            // A chunk's logits are its last row's, read out as a forward of one row. Its streams go where a block's
            // output does: none is waiting there.
            try b.streams(true, null);
            // Nothing but the readout needs them without the MTP head (or PERMALLOY_STREAMDUMP, which writes them out).
            if (!hp.mtp and md.stream_dump < 0) b.last().when = .logits;
            const from = b.steps.items.len;
            try b.kernel("last_row", &.{mac("XS", hp.hc * hp.dim)}, .{ (hp.hc * hp.dim + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.h), fx(1, s.y), fx(2, b.ctl) });
            b.m = 1;
            b.h = s.y;
            try b.readout("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false);
            for (b.steps.items[from..]) |*step| {
                step.when = .logits;
                step.rows = null;
            }
            b.m = which.rows(md.chunk_rows);
            b.h = null;
        }
        if (hp.mtp) {
            b.ctl = md.head_ctl;
            b.prefix = try std.fmt.bufPrint(&prefix, "blk.{d}.", .{hp.layers});
            const head_from = b.steps.items.len;
            // PERMALLOY_ASIDE: beside the whole readout, none of which then waits for a step of the head's.
            const aside = !which.chunked() and md.aside != null and (if (knob("PERMALLOY_ASIDE")) |v| v[0] != '0' else aside_default);
            if (aside) b.own = &md.aside.?;
            try b.head(false, sl(2, .hist, last));
            b.own = null;
            if (aside) try inGroups(md.gpa, b.steps.items[readout_from..]) else hoist(b.steps.items, head_from);
        }
        if (which.chunked() and overlaps()) hoistNamed(b.steps.items, "dequant");
        if (which == .wide) {
            const from = b.steps.items.len;
            md.wide_readout_at = from;
            try b.readoutRows();
            for (b.steps.items[from..]) |*step| step.out_rows = true;
        }
        markWaits(b.steps.items);
        for (b.steps.items) |*step| for (step.binds) |bind| switch (bind.src) {
            .fixed => |buf| step.staged = step.staged or buf.key() == s.ngrams.key(),
            .slot => {},
        };
        md.programs[@backingInt(which)] = try b.steps.toOwnedSlice(md.gpa);
        return md.programs[@backingInt(which)].?;
    }

    /// Runs `ids` (at most `md.chunk_rows`) through the trunk on top of `st`, appending them to it. With `logits`,
    /// of up to `max_rows` ids row i's logits are then readable through `top`; of more, the last row's as row 0. A forward
    /// of more can leave the recurrent state as it stood ahead of row `keep` in the scratch's `kept_gdn` and
    /// `kept_hist` (0: no): within a block of `gdn_block` rows, at the cost of a block more of the recurrence.
    pub fn forward(md: *Model, st: *State, ids: []const u32, keep: usize, logits: bool) !void {
        std.debug.assert(keep == 0 or ids.len > max_rows);
        return md.forwardAs(st, ids, keep, logits, 0);
    }

    /// A wide copy round (`Program.wide`): `ids` on top of `st` as `forward` runs a chunk, its last `out` rows read out
    /// (row i of the logits, through `top`, the one of `ids[ids.len - out + i]`), and the recurrent state as it stood
    /// ahead of row `keep` (0: no) kept in the scratch (`kept`).
    pub fn forwardWide(md: *Model, st: *State, ids: []const u32, keep: usize, out: usize) !void {
        std.debug.assert(md.wide != 0 and out >= 1 and out <= md.wide and out <= ids.len and ids.len > max_rows);
        return md.forwardAs(st, ids, keep, true, out);
    }

    /// `forward`, or with `out` rows read out (not 0) `forwardWide`.
    fn forwardAs(md: *Model, st: *State, ids: []const u32, keep: usize, logits: bool, out: usize) !void {
        const hp = md.hp;
        const pos = st.ids.items.len;
        std.debug.assert(ids.len >= 1 and ids.len <= md.chunk_rows and keep < ids.len);
        if (pos + ids.len > st.end(md)) return error.ContextFull;
        const t_fwd = os.nowNs();
        var which = Program.of(ids.len, md.slots);
        const small_cap: usize = if (md.nax) nax_small_chunk_rows else small_chunk_rows;
        if (which == .chunk and ids.len <= small_cap) which = .chunk_small;
        if (out != 0) which = .wide;
        // A chunk starts from the first slot.
        if (which.chunked()) try md.toFirst(st);

        const c = hp.compress;
        const ctl = &md.ctl.as(Ctl)[0];
        ctl.pos = @intCast(pos);
        ctl.n = @intCast(ids.len);
        ctl.keep = @intCast(if (keep == 0) ids.len else keep);
        ctl.cur = st.cur;
        st.logCtl(md.slots, ctl);
        @memcpy(ctl.ids[0..ids.len], ids);
        st.where.shrinkRetainingCapacity(pos);
        for (ids, 0..) |id, m| {
            const before: ?u32 = if (m > 0) ids[m - 1] else st.ids.getLastOrNull();
            const at = try md.place(before, st.where.getLastOrNull(), id);
            try st.where.append(md.gpa, at);
            md.angles(&ctl.cos[m], &ctl.sin[m], at);
            // A row that completes a QSA block also needs the angles of the block's first token.
            if ((pos + m) % c == c - 1) md.angles(&ctl.block_cos[m], &ctl.block_sin[m], st.where.items[pos + m + 1 - c]);
            if (!isImage(id)) continue;
            // An image's token: its row of the image in every stream, where `rows` leaves the row alone.
            const img = try md.image(id);
            const row = img.rows[((at[1] - at[0]) * img.gw + at[2] - at[0]) * hp.dim ..][0..hp.dim];
            for (0..hp.hc) |s| @memcpy(md.scratch.h.as(f32)[(m * hp.hc + s) * hp.dim ..][0..hp.dim], row);
        }
        if (hp.mtp) {
            // The head's row of a token is the place of the token before it in the head's history, at the
            // token's own position: the first token of all has none.
            const first = @intFromBool(pos == 0);
            const rows = ids.len - first;
            const head = &md.head_ctl.as(Ctl)[0];
            head.pos = @intCast(pos + first - 1);
            head.n = @intCast(rows);
            for (head.ids[0..rows], ids[first..]) |*to, id| to.* = md.plain(id);
            md.stageEmbd(head.ids[0..rows], true);
            @memcpy(head.cos[0..rows], ctl.cos[first..ids.len]);
            @memcpy(head.sin[0..rows], ctl.sin[first..ids.len]);
            for (0..rows) |r| {
                const at = head.pos + r;
                if (at % c == c - 1) md.angles(&head.block_cos[r], &head.block_sin[r], st.where.items[at + 2 - c]);
            }
        }
        const t_ng = os.nowNs();
        const ready = if (md.ahead_of == st and md.ahead_n <= ids.len and std.mem.eql(u32, md.ahead[0..md.ahead_n], ids[0..md.ahead_n])) md.ahead_n else 0;
        md.ahead_of = null;
        // Copies of rows this forward does not have must not land on top of its own.
        if (ready == 0) md.staging.wait();
        md.ngramRows(st.ids.items, ids, ready, md.ngram_rows);
        if (md.stage_serial) md.copyNgrams(ready, ids.len) else if (ready < ids.len) md.startNgrams(ready, ids.len);
        const t_em = os.nowNs();
        md.stageEmbd(ids, false);
        if (clock.on) {
            const k = Clock.kind(which);
            clock.prep_ns[k] += t_ng - t_fwd;
            clock.ngrams_ns[k] += t_em - t_ng;
            clock.embd_ns[k] += os.nowNs() - t_em;
        }
        md.publishCtl(md.ctl, ids.len);
        if (hp.mtp) md.publishCtl(md.head_ctl, ids.len - @intFromBool(pos == 0));
        if (out != 0) {
            md.wide_ctl.as(u32)[1] = @intCast(out);
            md.dev.publish(md.wide_ctl, 0, @offsetOf(Ctl, "ids"));
        }
        if (md.trial != null and (ids.len <= md.slots or (out == 0 and knob("PERMALLOY_AB_CHUNK") != null))) try md.runTrial(which, st, pos, ids);
        // A dumped chunk is read out too: its last row's candidates go with it, so a reader can check the streams.
        const dumped = bench and md.stream_dump >= 0 and which.chunked() and out == 0;
        try md.run(which, st, pos, ids.len, logits or dumped, out);
        if (md.step_trial) |*t| try t.mark(md.gpa, if (which.chunked()) 0 else ids.len, nowMs());
        if (md.head_trial) |*t| if (t.waits) {
            if (ids.len <= md.slots and logits) try t.settle(md.gpa, md.scratch.logits.as(f32)[0..hp.vocab]) else t.waits = false;
        };
        if (dumped) try md.dumpStreams(pos, ids);
        try st.ids.appendSlice(md.gpa, ids);
        st.cur = @intCast(@min(ids.len, which.states(md.slots)) - 1);
        if (!md.gdn_lazy) return;
        if (which.chunked()) st.stands(0) else st.logged(ctl, @intCast(ids.len));
    }

    /// PERMALLOY_STREAMDUMP (bench): a record of the chunk just run over `ids` at place `pos`: u32 magic ("SDP1"), u32 n,
    /// u32 pos, u32 ids[n], then the streams the last block left, f16 [n][hc * dim], before the output's own read, then
    /// the last row as the engine read it out: f32 log-sum-exp and `sample_cands` pairs (u32 id, f32 logit), best first.
    /// The readout of the last dumped streams must give these logits.
    fn dumpStreams(md: *Model, pos: usize, ids: []const u32) !void {
        const width = md.hp.hc * md.hp.dim;
        os.writeAll(md.stream_dump, std.mem.asBytes(&[3]u32{ 0x31504453, @intCast(ids.len), @intCast(pos) }));
        os.writeAll(md.stream_dump, std.mem.sliceAsBytes(ids));
        const h = md.scratch.h.as(f32)[0 .. ids.len * width];
        const half = try md.gpa.alloc(f16, width * 64);
        defer md.gpa.free(half);
        var at: usize = 0;
        while (at < h.len) : (at += half.len) {
            const part = h[at..@min(at + half.len, h.len)];
            for (half[0..part.len], part) |*d, v| d.* = @floatCast(v);
            os.writeAll(md.stream_dump, std.mem.sliceAsBytes(half[0..part.len]));
        }
        var cands: [sample_cands]Cand = undefined;
        const lse: f32 = md.top(0, &cands);
        os.writeAll(md.stream_dump, std.mem.asBytes(&lse));
        os.writeAll(md.stream_dump, std.mem.sliceAsBytes(&cands));
    }

    /// What a dense weight's step read: its rows, their width, and whether they are halfs.
    const Input = struct { buf: Buf, width: usize, half: bool };

    /// PERMALLOY_INPUTDUMP (bench): the input of the chunk step `name` that is written out once the step is done, or null.
    fn inputOf(md: *const Model, name: []const u8) ?Input {
        const hp = md.hp;
        const s = &md.scratch;
        const has = struct {
            fn f(a: []const u8, b: []const u8) bool {
                return std.mem.find(u8, a, b) != null;
            }
        }.f;
        if (has(name, "hc_") and has(name, "down")) return .{ .buf = s.hn, .width = hp.hc * hp.dim, .half = true };
        if (std.mem.eql(u8, name, "hc_tile")) return .{ .buf = s.low, .width = hp.low + hp.hc, .half = false };
        if (has(name, "attn_qkv_gate") or has(name, "attn_q.") or has(name, "ffn_gate_inp.")) return .{ .buf = s.xh, .width = hp.dim, .half = true };
        if (has(name, "ssm_out")) return .{ .buf = s.ah, .width = hp.nv * hp.dk, .half = true };
        if (has(name, "attn_output.")) return .{ .buf = s.attn_out, .width = hp.heads * hp.hd, .half = true };
        if (has(name, "ffn_down_shexp")) return .{ .buf = s.sh_hidden, .width = 512, .half = false };
        return null;
    }

    /// Every fourth of the n rows. A record: u32 magic ("INP1"), u32 rows, u32 width, u32 bytes of the name, the name, then f16 [rows][width].
    fn dumpInput(md: *Model, name: []const u8, in: Input, n: usize) !void {
        const every = 4;
        const rows = (n + every - 1) / every;
        os.writeAll(md.input_dump, std.mem.asBytes(&[4]u32{ 0x31504e49, @intCast(rows), @intCast(in.width), @intCast(name.len) }));
        os.writeAll(md.input_dump, name);
        const half = try md.gpa.alloc(f16, in.width);
        defer md.gpa.free(half);
        var at: usize = 0;
        while (at < n) : (at += every) {
            if (in.half) {
                os.writeAll(md.input_dump, std.mem.sliceAsBytes(in.buf.as(f16)[at * in.width ..][0..in.width]));
                continue;
            }
            for (half, in.buf.as(f32)[at * in.width ..][0..in.width]) |*d, v| d.* = @floatCast(v);
            os.writeAll(md.input_dump, std.mem.sliceAsBytes(half));
        }
    }

    /// PERMALLOY_AB: a forward plain and under each variant, in a random order, each from the same state. It
    /// leaves the state as it found it for the forward that counts.
    fn runTrial(md: *Model, which: Program, st: *const State, pos: usize, ids: []const u32) !void {
        const n = ids.len;
        const t = &md.trial.?;
        if (t.from == null) t.from = .{ .gdn = try md.dev.buffer(md.hp.gdnState()), .hist = try md.dev.buffer(md.hp.histBytes()) };
        const cur = st.recurrent(md, st.cur);
        const timed = clock.on;
        clock.on = false;
        defer clock.on = timed;
        md.copyRecurrent(t.from.?, cur);
        // With updates waiting, the base and the log too: a forward may put some into the other.
        const waits = st.last_n != 0;
        if (waits) {
            if (t.from_base == null) t.from_base = .{ .gdn = try md.dev.buffer(md.hp.gdnState()), .hist = try md.dev.buffer(md.hp.histBytes()) };
            if (t.from_log == null) t.from_log = try md.dev.buffer(st.log.len());
            md.copyRecurrent(t.from_base.?, st.recurrent(md, st.base));
            md.dev.copy(t.from_log.?, 0, st.log, 0, st.log.len());
            if (t.from_whole == null) t.from_whole = .{ .gdn = try md.dev.buffer(md.hp.gdnState()), .hist = try md.dev.buffer(md.hp.histBytes()) };
            try md.copyState(t.from_whole.?, st);
        }
        // A chunk's logits are its last row's.
        const read = if (which.chunked()) 1 else n;
        const size = read * md.hp.vocab;
        if (t.plain.len < size) t.plain = try md.gpa.realloc(t.plain, max_rows * md.hp.vocab);
        const most = max_rows * md.hp.vocab;
        if (t.got.len == 0) t.got = try md.gpa.alloc(f32, t.variants.len * most);
        const total = t.variants.len + 1;
        const base = t.samples.items.len;
        var gpu: ?f64 = null;
        var wall: f64 = 0;
        // The plain forward first, for its logits, then all of them for their times. In an order drawn anew: a forward's
        // time depends on the one before it, by up to 0.3 ms.
        const order = try md.gpa.alloc(usize, total);
        defer md.gpa.free(order);
        for (order, 0..) |*o, i| o.* = i;
        var prng = std.Random.DefaultPrng.init(t.turn);
        prng.random().shuffle(usize, order);
        for (0..total + 1) |i| {
            const v = if (i == 0) 0 else order[i - 1];
            if (v != 0) {
                Trial.active = t.variants[v - 1];
                std.mem.swap([Program.count]?[]const Step, &md.programs, &t.programs[v - 1]);
            }
            defer if (v != 0) {
                std.mem.swap([Program.count]?[]const Step, &md.programs, &t.programs[v - 1]);
                Trial.active = null;
            };
            // A variant without the log starts from the state put together.
            if (waits and turnedOff("PERMALLOY_GDN_LAZY")) md.copyRecurrent(cur, t.from_whole.?);
            try md.run(which, st, pos, n, true, 0);
            if (waits) {
                md.copyRecurrent(st.recurrent(md, st.base), t.from_base.?);
                md.dev.copy(st.log, 0, t.from_log.?, 0, st.log.len());
            }
            md.copyRecurrent(cur, t.from.?);
            const got = md.scratch.logits.as(f32)[0..size];
            if (i == 0) {
                @memcpy(t.plain[0..size], got);
            } else if (v == 0) {
                gpu = md.last_gpu;
                wall = md.last_run;
            } else {
                @memcpy(t.got[(v - 1) * most ..][0..size], got);
                try Trial.keep(&t.samples, md.gpa, &t.lost, md.last_gpu, Trial.Sample{ .rows = n, .variant = v - 1, .base = 0, .ms = 0, .base_wall = 0, .wall = md.last_run });
            }
        }
        for (t.samples.items[base..]) |*s| s.base_wall = wall;
        Trial.pair(&t.samples, base, &t.lost, gpu);
        for (0..t.variants.len) |v| for (0..read) |r| {
            const a = t.plain[r * md.hp.vocab ..][0..md.hp.vocab];
            const b = t.got[v * most + r * md.hp.vocab ..][0..md.hp.vocab];
            // A prompt's logits are whole under every variant, and the reply's sampler may not be there yet.
            if (!md.whole_head) {
                if (v == 0) t.adjusted(a, st.ids.items[0..pos], ids[0 .. r + 1]);
                t.adjusted(b, st.ids.items[0..pos], ids[0 .. r + 1]);
            }
            t.compared[v] += 1;
            if (std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b))) continue;
            t.differ[v] += 1;
            for (a, b) |x, y| if (x != y) {
                t.gap[v] = @max(t.gap[v], @abs(x - y));
            };
            const far = Trial.divergence(a, b);
            t.kl[v] += far.kl;
            if (knob("PERMALLOY_AB_ROWS") != null and far.kl > ab_far) std.debug.print("ab {d}: row {d} of {d} at {d}: KL {e:.2}\n", .{ v + 1, r + 1, read, pos + r, far.kl });
            t.flips[v] += @intFromBool(!far.same_best);
            for (Trial.chains, &t.sets[v], &t.apart[v]) |stages, *sets, *apart| {
                const d = Trial.drawn(a, b, stages);
                sets.* += @intFromBool(!d.same);
                apart.* += d.apart;
            }
        };
        t.turn += 1;
    }

    /// The MTP head's candidates for the token after `token` (as `draft`), best first, into `out`: how many. Over
    /// the shortlist where `draft` would use it (no log-sum-exp then: a draft's chances are among its candidates).
    pub fn draftCands(md: *Model, st: *State, token: u32, ahead: usize, out: []Cand) !usize {
        const short = try md.runDraft(st, token, ahead);
        if (!short) {
            _ = md.top(0, out);
            return out.len;
        }
        // The shortlist's best `out.len`, best first, the lower id on a tie: kept sorted as the row is scanned (the
        // conversation's own ids come last in it, in no order of id).
        const row = md.shortRow(st);
        var n: usize = 0;
        for (row, 0..) |v, i| {
            const id = md.shortId(st, i);
            if (n == out.len and (v < out[n - 1].logit or (v == out[n - 1].logit and id > out[n - 1].id))) continue;
            var at = if (n < out.len) n else n - 1;
            while (at > 0 and (out[at - 1].logit < v or (out[at - 1].logit == v and out[at - 1].id > id))) : (at -= 1) out[at] = out[at - 1];
            out[at] = .{ .id = id, .logit = v };
            if (n < out.len) n += 1;
        }
        if (bench and md.short_check and md.head_keep == 0) try md.shortCheck(st, token, ahead, out[0..n]);
        return n;
    }

    /// PERMALLOY_SHORTCHECK (bench): the shortlist pass just run for `token` against the full head's pass on the same
    /// state. Prints `shortcheck <ahead> <candidates same: 0/1> <shortlist ids whose logit differs> <max |diff|>`:
    /// the shortlist's logits must be the full head's logits at the shortlist's ids, and `cands` (the shortlist's best)
    /// the full head's best among those ids, best first, the lower id on a tie.
    fn shortCheck(md: *Model, st: *State, token: u32, ahead: usize, cands: []const Cand) !void {
        const below = md.draft_below;
        const short = try md.gpa.dupe(f32, md.shortRow(st));
        defer md.gpa.free(short);
        const short_ids = try md.gpa.alloc(u32, short.len);
        defer md.gpa.free(short_ids);
        for (short_ids, 0..) |*id, i| id.* = md.shortId(st, i);
        md.draft_below = 0;
        defer md.draft_below = below;
        if (try md.runDraft(st, token, ahead)) return error.ShortlistStillOn;
        const full = md.scratch.logits.as(f32)[0..md.hp.vocab];
        var differ: usize = 0;
        var worst: f32 = 0;
        var best: [sample_cands]Cand = undefined;
        var n: usize = 0;
        for (short, short_ids) |v, id| {
            const w = full[id];
            if (@as(u32, @bitCast(v)) != @as(u32, @bitCast(w))) {
                differ += 1;
                worst = @max(worst, @abs(v - w));
            }
            if (n == cands.len and (w < best[n - 1].logit or (w == best[n - 1].logit and id > best[n - 1].id))) continue;
            var at = if (n < cands.len) n else n - 1;
            while (at > 0 and (best[at - 1].logit < w or (best[at - 1].logit == w and best[at - 1].id > id))) : (at -= 1) best[at] = best[at - 1];
            best[at] = .{ .id = id, .logit = w };
            if (n < cands.len) n += 1;
        }
        var same = n == cands.len;
        if (same) for (cands, best[0..n]) |a, b| {
            if (a.id != b.id or @as(u32, @bitCast(a.logit)) != @as(u32, @bitCast(b.logit))) same = false;
        };
        std.debug.print("shortcheck {d} {d} {d} {e}\n", .{ ahead, @intFromBool(same), differ, worst });
    }

    /// The MTP head's pick of the token after `token`, which follows the state's tokens and the `ahead` the head
    /// has drafted since the last forward (it has run each of those, in order).
    pub fn draft(md: *Model, st: *State, token: u32, ahead: usize) !u32 {
        if (try md.runDraft(st, token, ahead)) {
            // The shortlist's best, the lower id on a tie, as `top`: the ids rise up to the conversation's own.
            const row = md.shortRow(st);
            // The places in the order of their ids: of those a screen kept, the first alone. It keeps none of logits
            // that are not numbers: then an id of a pass before, for the trunk to turn down.
            const sorted = if (md.head_keep != 0) @min(row.len, 1) else md.draft_below + md.hp.vocab - special_from;
            var best: usize = 0;
            for (row[0..sorted], 0..) |v, i| if (v > row[best]) {
                best = i;
            };
            var id = md.shortId(st, best);
            for (row[sorted..], sorted..) |v, i| if (v > row[best] or (v == row[best] and md.shortId(st, i) < id)) {
                best = i;
                id = md.shortId(st, i);
            };
            return id;
        }
        var best: [1]Cand = undefined;
        _ = md.top(0, &best);
        return best[0].id;
    }

    /// The shortlist's logits as a draft's pass left them: the ids below `draft_below`, the specials, then the
    /// conversation's own beyond (`State.far`).
    fn shortRow(md: *const Model, st: *const State) []const f32 {
        if (md.head_keep != 0) return md.head_screen.?.fine.as(f32)[0..md.head_screen.?.kept.as(u32)[0]];
        return md.scratch.logits.as(f32)[0 .. md.draft_below + md.hp.vocab - special_from + @min(st.far_n, md.draft_seen)];
    }

    /// The id of place `i` of `shortRow`.
    fn shortId(md: *const Model, st: *const State, i: usize) u32 {
        if (md.head_keep != 0) return md.head_screen.?.kept.as(u32)[1 + i];
        const specials = md.hp.vocab - special_from;
        if (i < md.draft_below) return @intCast(i);
        if (i < md.draft_below + specials) return @intCast(special_from + i - md.draft_below);
        return st.far.as(u32)[i - md.draft_below - specials];
    }

    /// Runs the MTP head over `token` (see `draft`): whether its logits are the shortlist's.
    fn runDraft(md: *Model, st: *State, token: u32, ahead: usize) !bool {
        const t_draft = os.nowNs();
        defer if (clock.on) {
            clock.draft_ns += os.nowNs() - t_draft;
            clock.drafts += 1;
        };
        const c = md.hp.compress;
        // The place in the head's history of the token before `token`.
        const at = st.ids.items.len - 1 + ahead;
        const ctl = &md.head_ctl.as(Ctl)[0];
        ctl.pos = @intCast(at);
        ctl.n = 1;
        // The streams before: the trunk's, in the state's slot, then the head's own, where it left them.
        ctl.cur = if (ahead == 0) st.cur else 0;
        ctl.ids[0] = token;
        md.stageEmbd(ctl.ids[0..1], true);
        // A reply is text: `token` is one place past the state's last, and past each draft before it.
        const n = st.ids.items.len;
        const next = (try md.place(null, st.where.items[n - 1], token))[0];
        md.angles(&ctl.cos[0], &ctl.sin[0], @splat(@intCast(next + ahead)));
        if (at % c == c - 1) {
            const first = at + 2 - c;
            md.angles(&ctl.block_cos[0], &ctl.block_sin[0], if (first < n) st.where.items[first] else @splat(@intCast(next + first - n)));
        }
        md.publishCtl(md.head_ctl, 1);
        st.seen(md);
        if (md.draft_below != 0 and md.shortFits(st)) {
            try md.run(if (ahead == 0) .draft_short else .chain_short, st, at, 1, false, 0);
            if (clock.on) clock.short_drafts += 1;
            return true;
        }
        try md.run(if (ahead == 0) .draft else .chain, st, at, 1, false, 0);
        return false;
    }

    /// Whether the shortlist serves the conversation in `st`: few of its last tokens fall outside it.
    fn shortFits(md: *const Model, st: *const State) bool {
        const ids = st.ids.items;
        var far: usize = 0;
        if (md.draft_seen != 0) {
            // With the conversation's own ids in the shortlist, the ones outside it were those new to it.
            for (st.far_new) |after| far += @intFromBool(after != 0 and after + short_window > ids.len);
            return far <= md.seen_far;
        }
        for (ids[ids.len -| short_window..]) |id| far += @intFromBool(id < special_from and !md.lists(id));
        return far <= short_far;
    }

    /// Sends the first `n` rows of control block `ctl` to the GPU (a no-op where the CPU and GPU share memory).
    fn publishCtl(md: *const Model, ctl: Buf, n: usize) void {
        md.dev.publish(ctl, 0, @offsetOf(Ctl, "ids") + n * 4);
        inline for (.{ "cos", "sin", "block_cos", "block_sin" }) |field| md.dev.publish(ctl, @offsetOf(Ctl, field), n * rope_pairs * 4);
    }

    /// Rope's cos and sin of a token at `at`, frequency i turning by the place on axis i % 3. As the reference: the
    /// angle and its cos / sin in f32.
    fn angles(md: *const Model, cos: *[rope_pairs]f32, sin: *[rope_pairs]f32, at: Pos) void {
        for (md.inv_freq, cos, sin, 0..) |f, *co, *si, i| {
            const a: f32 = @floatFromInt(at[i % 3]);
            co.* = @cos(a * f);
            si.* = @sin(a * f);
        }
    }

    /// Where token `id` goes behind token `before` at `last` (null: it is the first). The next token of an image
    /// is the next of its grid, row by row; anything else, the first token of an image too, is one place past
    /// the furthest reach of the token before on any axis: an image takes as many places as its longer side.
    fn place(md: *const Model, before: ?u32, last: ?Pos, id: u32) !Pos {
        const l = last orelse return @splat(0);
        if (isImage(id) and before == id) {
            const img = try md.image(id);
            const n = (l[1] - l[0]) * img.gw + l[2] - l[0] + 1;
            if (n < img.gh * img.gw) return .{ l[0], l[0] + n / img.gw, l[0] + n % img.gw };
        }
        return @splat(@max(l[0], l[1], l[2]) + 1);
    }

    fn image(md: *const Model, id: u32) !*const Image {
        for (md.images.items) |*i| if (i.id == id) return i;
        return error.UnknownImage;
    }

    /// The token `id` is to what reads token ids alone.
    fn plain(md: *const Model, id: u32) u32 {
        return if (isImage(id)) md.image_pad else id;
    }

    /// Whether the end of a forward is polled (`wake`).
    fn wakes(md: *const Model) bool {
        return if (knob("PERMALLOY_WAKE")) |v| v[0] != '0' else md.wake;
    }

    /// Behind `cmds`, the last of a decode forward or a chain of drafts, about to be committed: some 0.4 ms of one
    /// thread's work, so that the next command buffer finds the GPU awake. It starts after `cmds` by a buffer the two
    /// share; the next forward takes the other buffer, and so never waits for this work.
    fn commitAwake(md: *Model, cmds: metal.Commands, counted: bool) ?u64 {
        const a = if (md.awakeNow()) &md.awake.? else {
            if (counted) return cmds.commitCounted(&md.done);
            cmds.commit();
            return null;
        };
        cmds.marks(a.marks[a.turn]);
        const at: ?u64 = if (counted) cmds.commitCounted(&md.done) else null;
        if (!counted) cmds.commit();
        const idle = md.dev.commands();
        idle.setPipeline(a.pipeline);
        idle.setArgs(&.{ .of(a.marks[a.turn]), .of(a.to) });
        idle.dispatch(.{ 1, 1, 1 }, .{ 1, 1, 1 });
        idle.commitIdle();
        idle.keep();
        a.last[a.turn] = idle;
        a.turn +%= 1;
        return at;
    }

    /// Whether the GPU is to be kept busy behind the next command buffer. Not where the work of two before, behind the
    /// same mark, still runs: the command buffer would wait for it. If that work keeps failing (`Awake.ended`), never again.
    fn awakeNow(md: *Model) bool {
        const a = if (md.awake) |*a| a else return false;
        if (turnedOff("PERMALLOY_AWAKE")) return false;
        const last = a.last[a.turn] orelse return true;
        if (!last.over()) return false;
        a.last[a.turn] = null;
        const well = if (last.close()) |_| true else |_| false;
        if (a.ended(well)) return true;
        std.debug.print("the work that keeps the GPU awake failed {d} times in a row: off\n", .{Awake.most_failed});
        md.awake = null;
        return false;
    }

    /// Every command buffer so far is over and went well, or the error: the end of a reply. Then what was picked from
    /// the last forward may go out.
    pub fn confirm(md: *Model) !void {
        const fault = md.faults.next(true);
        try md.settleOld(md.behind.n, gpu_limit);
        if (fault == .fail) {
            if (md.last_state) |st| st.spoil(md);
            return error.GpuCommandFailed;
        }
    }

    /// The oldest `count` command buffers are over and went well, and so did every copy; else the error.
    fn settleOld(md: *Model, count: usize, limit: f64) !void {
        const copies = md.dev.copyFailed();
        try md.behind.settle(@min(count, md.behind.n), limit);
        if (copies) return error.GpuCommandFailed;
    }

    /// Before a request: nothing of one that ended in an error is still running. Those errors were its own.
    pub fn drain(md: *Model) !void {
        md.staging.wait();
        md.ahead_of = null;
        const from = metal.hostSeconds();
        md.settleOld(md.behind.n, drain_limit) catch |e| if (md.behind.n != 0) return e;
        while (md.dev.stillRunning()) {
            if (metal.hostSeconds() - from > drain_limit) return error.GpuTimeout;
            _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 1_000_000 }, null);
        }
    }

    /// Runs program `which` over `n` rows on top of `st`, the first at place `pos` of the histories, a chunk's
    /// readout too if `logits`; `Program.wide`'s readout over `out` rows.
    fn run(md: *Model, which: Program, st: *const State, pos: usize, n: usize, logits: bool, out: usize) !void {
        const hp = md.hp;
        const steps = try md.program(which);
        const blocks = (pos + n) / hp.compress;
        const sparse = blocks > hp.budget / hp.compress;

        const pool = metal.Pool.open();
        defer pool.close();
        if (md.qos and !qos_set) {
            qos_set = true;
            _ = pthread_set_qos_class_self_np(qos_user_interactive, 0);
        }
        const t0 = os.nowNs();
        var commit_first: f64 = 0;
        const before = md.behind.n;
        const fault: Faults.Kind = if (bench and logits and !which.drafting() and md.settled != null) md.faults.next(false) else .none;
        if (fault != .none) std.debug.print("fault: request {d} at {d} tokens\n", .{ md.faults.request, pos });
        var dispatched: u64 = 0;
        var barriers: u64 = 0;
        var cmds = md.dev.concurrent();
        // A step skipped is a dispatch less, not a barrier less: the next one waits in its place.
        var wait = false;
        // Bench ablations, which break the output: PERMALLOY_DIAG_SKIP leaves out trunk steps by name (`skipped`),
        // PERMALLOY_DIAG_NOWAIT the trunk's barriers ("1"), or those ahead of the steps so named.
        const skip: ?[]const u8 = if (knob("PERMALLOY_DIAG_SKIP")) |v| std.mem.span(v) else null;
        // PERMALLOY_WHOLE_HEAD (bench): the head over every id where PERMALLOY_SCREEN would run its two stages.
        const whole_head = md.screen == null or md.screen_drafts or md.whole_head or knob("PERMALLOY_WHOLE_HEAD") != null;
        const bans = !whole_head and md.screen.?.banned.as(u32)[0] != 0;
        const nowait: ?[]const u8 = if (knob("PERMALLOY_DIAG_NOWAIT")) |v| std.mem.span(v) else null;
        var first: ?metal.Commands = null;
        var first_at: usize = 0;
        var middle: ?metal.Commands = null;
        const middle_steps: usize = if (knob("PERMALLOY_MIDDLE")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch default_middle_steps else default_middle_steps;
        // Where the end is polled, all but the last steps: this thread sleeps until those begin.
        var most: ?metal.Commands = null;
        const polled = n <= slots and !which.chunked() and md.profile == null and md.wakes();
        // PERMALLOY_TIMING: a wide round's readout in a command buffer of its own, for its GPU time.
        var trunk: ?metal.Commands = null;
        var bound: Binder = .{};
        // The steps ahead of the first that reads the n-gram rows go first, while the rows are still being copied.
        for (steps, 0..) |step, i| {
            if (which == .wide and clock.on and md.profile == null and i == md.wide_readout_at) {
                md.waitNgrams(which);
                cmds.commit();
                try md.behind.add(cmds, false, gpu_limit);
                trunk = cmds;
                cmds = md.dev.concurrent();
                bound = .{};
            }
            // A draft's few dispatches go in one command buffer: a second one only adds its commit and wait.
            if (first == null and md.early_steps != 0 and (i == md.early_steps or (step.staged and md.staging.pending)) and md.profile == null and !which.drafting()) {
                commit_first = metal.hostSeconds();
                cmds.commit();
                try md.behind.add(cmds, false, gpu_limit);
                first = cmds;
                first_at = i;
                cmds = md.dev.concurrent();
                bound = .{};
            }
            if (middle_steps != 0 and polled and first != null and i == first_at + middle_steps and i + polled_steps < steps.len) {
                md.waitNgrams(which);
                cmds.commit();
                try md.behind.add(cmds, false, gpu_limit);
                middle = cmds;
                cmds = md.dev.concurrent();
                bound = .{};
            }
            if (polled and !which.drafting() and i + polled_steps == steps.len) {
                md.waitNgrams(which);
                cmds.commit();
                try md.behind.add(cmds, false, gpu_limit);
                most = cmds;
                cmds = md.dev.concurrent();
                bound = .{};
            }
            wait = wait or step.wait;
            if (skip) |list| if ((!which.drafting() or Trial.active != null) and skipped(list, step.name)) continue;
            if (nowait) |list| if ((!which.drafting() or Trial.active != null) and (std.mem.eql(u8, list, "1") or skipped(list, step.name))) {
                wait = false;
            };
            var groups = step.launch.groups;
            if (step.head and !logits) continue;
            if (step.when == .logits) {
                if (!logits) continue;
            } else if (step.when == .whole or step.when == .screened) {
                if ((step.when == .whole) != whole_head) continue;
            } else if (step.when == .banned) {
                if (!bans) continue;
            } else if (step.when != .always and !sparse) continue;
            if (step.out_rows and step.past != 0 and out <= step.past) continue;
            if (step.when == .per_block) groups[0] = (blocks + qsa_score_sgs * qsa_score_blocks - 1) / (qsa_score_sgs * qsa_score_blocks);
            const rows = if (step.out_rows) out else n;
            if (step.rows) |r| groups[r.axis] = (rows * r.mul + r.per - 1) / r.per + r.plus;
            bound.pipe(cmds, step.launch.pipeline);
            for (step.binds) |bind| bound.set(cmds, switch (bind.src) {
                .fixed => |buf| buf,
                .slot => |field| st.buf(field),
            }, bind.off, bind.index);
            if (wait) {
                cmds.barrier();
                barriers += 1;
            }
            wait = false;
            cmds.dispatch(groups, step.launch.group);
            dispatched += 1;
            if (bench and md.input_dump >= 0 and which.chunked()) if (md.inputOf(step.name)) |in| {
                md.waitNgrams(which);
                cmds.commit();
                try cmds.wait();
                try md.dumpInput(step.name, in, n);
                cmds = md.dev.concurrent();
                bound = .{};
            };
            if (md.profile) |*tables| {
                md.waitNgrams(which);
                cmds.commit();
                try cmds.wait();
                const timing = try tables[@backingInt(which)].getOrPutValue(md.gpa, step.name, .{});
                if (cmds.gpuSeconds()) |sec| {
                    timing.value_ptr.seconds += sec;
                    timing.value_ptr.calls += 1;
                }
                cmds = md.dev.concurrent();
                bound = .{};
            }
        }
        // The logits' rows, for `top`: a chunk's readout is one row, and none unless it was asked for.
        const out_rows: usize = if (!logits) 0 else if (which == .wide) out else if (which.chunked()) 1 else n;
        md.dev.fetch(md.scratch.stats, 0, out_rows * 2 * ((hp.vocab + chunk - 1) / chunk) * 4);
        md.dev.fetch(md.scratch.logits, 0, out_rows * hp.vocab * 4);
        md.waitNgrams(which);
        const commit_last = metal.hostSeconds();
        const counted: ?u64 = if (n <= slots and !which.chunked()) md.commitAwake(cmds, polled) else blk: {
            cmds.commit();
            break :blk null;
        };
        try md.behind.add(cmds, fault == .fail, gpu_limit);
        const t_commit = os.nowNs();
        if (which.chunked()) try md.readAhead();
        // While the GPU works: how the forwards before this one went, whose status came after their results.
        if (!which.drafting()) {
            try md.settleOld(before, gpu_limit);
            if (md.settled) |s| s.tell(s.ctx);
        }
        md.last_state = st;
        if (fault == .hang) {
            st.spoil(md);
            return error.GpuTimeout;
        }
        const paged = if (clock.on and md.stall_ms != 0) Paging.now() else Paging{};
        // A draft is waited for by polling: its 1-2 ms of GPU time end sooner than a sleeping thread wakes (M5
        // Pro, PERMALLOY_TIMING, wait less GPU time a draft: 0.19-1.47 ms asleep, 0.16 ms polling). A trunk forward's
        // wait sleeps unless PERMALLOY_SPIN: polling saves it 0.03 ms of 15.
        if (counted) |at| {
            // Asleep until the last but one buffer is done, then polling: a core for a millisecond, not for the whole
            // forward. (A nap by the clock overslept by more than that.)
            if (most) |f| try f.sleep(gpu_limit);
            try cmds.poll(md.done, at, gpu_limit);
        } else if (md.spin or which.drafting()) {
            if (first) |f| try f.spin();
            if (trunk) |f| try f.spin();
            try cmds.spin();
        } else {
            if (first) |f| try f.wait();
            if (trunk) |f| try f.wait();
            try cmds.wait();
        }
        // What a real failure may leave: the token of this forward, and all after it, come from this.
        if (fault == .fail) st.spoil(md);
        const woke = metal.hostSeconds();
        const t_end = os.nowNs();
        md.last_run = @as(f64, @floatFromInt(t_end - t0)) / 1e6;
        // In the order of their commits; the times are read behind the status, which a poll does not wait for.
        const parts = [_]?metal.Commands{ first, middle, most, trunk, cmds };
        var stamps: [parts.len]?metal.Times = @splat(null);
        md.last_gpu = null;
        if (clock.on or md.trial != null or md.head_trial != null) {
            for (parts) |part| if (part) |p| try p.spin();
            md.last_gpu = for (parts, &stamps) |part, *t| {
                const p = part orelse continue;
                t.* = p.times() orelse break null;
            } else blk: {
                var sum: f64 = 0;
                for (stamps) |t| if (t) |x| {
                    sum += x.gpu() * 1e3;
                };
                break :blk sum;
            };
        }
        if (clock.on) timing: {
            const k = Clock.kind(which);
            const gpu = (md.last_gpu orelse {
                clock.unstamped[k] += 1;
                break :timing;
            }) / 1e3;
            clock.forwards[k] += 1;
            clock.rows[k] += n;
            clock.encode_ns[k] += t_commit - t0;
            clock.wait_ns[k] += t_end - t_commit;
            clock.run_ns[k] += t_end - t0;
            for (parts) |part| clock.cmdbufs[k] += @intFromBool(part != null);
            clock.dispatches[k] += dispatched;
            clock.barriers[k] += barriers;
            clock.gpu_ns[k] += @intFromFloat(gpu * 1e9);
            if (which == .wide) {
                const w = &clock.wide[WideStats.bucket(out)];
                w.rounds += 1;
                w.rows += n;
                w.out += out;
                w.run_ns += t_end - t0;
                w.gpu_ns += @intFromFloat(gpu * 1e9);
                if (trunk != null) w.readout_ns += @intFromFloat(stamps[4].?.gpu() * 1e9);
            }
            const last = stamps[4].?;
            const head = stamps[0] orelse last;
            const ns = struct {
                fn of(sec: f64) u64 {
                    return if (sec > 0) @intFromFloat(sec * 1e9) else 0;
                }
            }.of;
            clock.sched_ns[k] += ns(head.gpu_start - (if (first != null) commit_first else commit_last));
            clock.driver_ns[k] += ns(head.gpu_start - head.kernel_start);
            if (first != null) {
                var end = head.gpu_end;
                for (stamps[1..3]) |stamp| if (stamp) |t| {
                    clock.between_ns[k] += ns(t.gpu_start - end);
                    end = t.gpu_end;
                };
                clock.between_ns[k] += ns(last.gpu_start - end);
            }
            clock.wake_ns[k] += ns(woke - last.gpu_end);
            const extra = (t_end - t_commit) -| @as(u64, @intFromFloat(gpu * 1e9));
            if (extra > 1_000_000) clock.slow[k] += 1;
            if (md.stall_ms != 0 and extra >= md.stall_ms * 1_000_000) {
                const d = Paging.now().since(paged);
                std.debug.print("stall at {d:.3} {s}: {d} rows, waited {d:.1} ms past its {d:.3} ms of GPU (sched {d:.1}, driver {d:.1}); while waiting: system page-ins {d}, swap-ins {d}, decompressions {d}; this process's major faults {d}\n", .{
                    commit_last, Clock.names[k], n, @as(f64, @floatFromInt(extra)) / 1e6, gpu * 1e3, (head.gpu_start - (if (first != null) commit_first else commit_last)) * 1e3, (head.gpu_start - head.kernel_start) * 1e3, d.pageins, d.swapins, d.decompressions, d.majflt,
                });
            }
            clock.worst_ns[k] = @max(clock.worst_ns[k], extra);
            if (k == 0 and n <= slots) {
                clock.by_rows[n - 1] += 1;
                clock.by_rows_gpu_ns[n - 1] += @intFromFloat(gpu * 1e9);
                clock.by_rows_wait_ns[n - 1] += t_end - t_commit;
            }
        }
        md.forwards[@backingInt(which)] += 1;
    }

    /// PERMALLOY_TIMING: a reference for the GPU's state between requests: the output projection of one row (417 MB read
    /// once, memory bound, as a decode forward is), five times, its GPU time each and the median, and this thread's
    /// QoS class. A slow period (clocks, heat, another GPU client) shows here, apart from any change to the code.
    fn reference(md: *Model) !void {
        const steps = md.reference_steps orelse blk: {
            var b = Builder{ .md = md, .picks = md.hp.picks, .m = 1, .slots = 1, .ctl = md.ctl };
            try b.linear(md.weight("output.weight") catch try md.weight("token_embd.weight"), md.scratch.x, md.scratch.logits, .{});
            md.reference_steps = try b.steps.toOwnedSlice(md.gpa);
            break :blk md.reference_steps.?;
        };
        const pool = metal.Pool.open();
        defer pool.close();
        var times: [5]f64 = undefined;
        for (&times) |*t| {
            var cmds = md.dev.concurrent();
            for (steps) |step| {
                cmds.setPipeline(step.launch.pipeline);
                for (step.binds) |bind| cmds.setBuffer(bind.src.fixed, bind.off, bind.index);
                cmds.dispatch(step.launch.groups, step.launch.group);
            }
            cmds.commit();
            try cmds.wait();
            t.* = (cmds.gpuSeconds() orelse return std.debug.print("timing reference: left out, without GPU stamps\n", .{})) * 1e3;
        }
        var sorted = times;
        std.mem.sort(f64, &sorted, {}, std.sort.asc(f64));
        var qos: c_uint = 0;
        var rel: c_int = 0;
        _ = pthread_get_qos_class_np(std.c.pthread_self(), &qos, &rel);
        std.debug.print("timing reference: output projection, 1 row, ms: {d:.3} {d:.3} {d:.3} {d:.3} {d:.3} median {d:.3}; thread qos 0x{x}\n", .{ times[0], times[1], times[2], times[3], times[4], sorted[2], qos });
    }

    /// The host's clock, in milliseconds.
    pub fn nowMs() f64 {
        return metal.hostSeconds() * 1000;
    }

    /// PERMALLOY_ROWS: the rows of the next decode forward, 0 for the slot's own plan.
    pub fn forcedRows(md: *Model) usize {
        if (md.force_count == 0) return 0;
        defer md.force_at += 1;
        return md.force_rows[md.force_at % md.force_count];
    }

    /// to = from, on the GPU.
    pub fn copyRecurrent(md: *const Model, to: Recurrent, from: Recurrent) void {
        if (clock.on) clock.blits += 2;
        md.dev.copy(to.gdn, to.gdn_at, from.gdn, from.gdn_at, md.hp.gdnState());
        md.dev.copy(to.hist, to.hist_at, from.hist, from.hist_at, md.hp.histBytes());
    }

    /// to = the recurrent state `st` stands on, put together where updates wait for it. `st` stays as it is.
    pub fn copyState(md: *Model, to: Recurrent, st: *const State) !void {
        if (st.last_n == 0) return md.copyRecurrent(to, st.recurrent(md, st.cur));
        if (clock.on) clock.blits += 2;
        try md.settleTo(st, to.gdn, to.gdn_at);
        md.dev.copy(to.hist, to.hist_at, st.hist, st.cur * md.hp.histBytes(), md.hp.histBytes());
    }

    /// The state `st` stands on whole in its first slot, where a chunk forward starts.
    pub fn toFirst(md: *Model, st: *State) !void {
        if (st.last_n != 0) {
            // The base may be that slot: it is made whole in its place.
            try md.settleTo(st, st.gdn, 0);
            if (st.cur != 0) md.dev.copy(st.hist, 0, st.hist, st.cur * md.hp.histBytes(), md.hp.histBytes());
        } else if (st.cur != 0) md.copyRecurrent(st.recurrent(md, 0), st.recurrent(md, st.cur));
        st.stands(0);
    }

    /// `st` stands on `from` in its slot `slot` (what `copyState` kept).
    pub fn putState(md: *const Model, st: *State, slot: u32, from: Recurrent) void {
        md.copyRecurrent(st.recurrent(md, slot), from);
        st.stands(slot);
    }

    /// Every GatedDeltaNet layer's state of `st`, its updates done, into `out` from byte `at` on (kernels/gdn_settle.metal).
    fn settleTo(md: *Model, st: *const State, out: Buf, at: usize) !void {
        const hp = md.hp;
        const pool = metal.Pool.open();
        defer pool.close();
        if (md.settle == null) try md.makeSettle();
        if (md.settle_ctl == null) md.settle_ctl = try md.dev.hostBuffer(16);
        md.settle_ctl.?.as(u32)[0..4].* = .{ st.base, st.cur, st.log_at, st.waiting(md.slots) };
        md.dev.publish(md.settle_ctl.?, 0, 16);
        var cmds = md.dev.concurrent();
        const l = md.settle.?;
        cmds.setPipeline(l.pipeline);
        for (0..hp.gdnState() / hp.gdnBytes()) |i| {
            const args = [settle_args]metal.Arg{ .{ .buf = .{ st.gdn, i * hp.gdnBytes() } }, .{ .buf = .{ st.log, i * hp.gdnLogBytes() } }, .{ .buf = .{ out, at + i * hp.gdnBytes() } }, .of(md.settle_ctl.?) };
            cmds.setArgs(&args);
            cmds.dispatch(l.groups, l.group);
        }
        cmds.commit();
        try cmds.wait();
    }

    const settle_args = 4;

    fn makeSettle(md: *Model) !void {
        const hp = md.hp;
        const lanes = gdnLanes(hp);
        const p = try md.ker.get("gdn_settle", &.{
            mac("NK", hp.nk), mac("NV", hp.nv), mac("DK", hp.dk), mac("LANES", lanes), mac("LOG", gdn_log), mac("SLOT", hp.gdnState() / 4), mac("CONV", hp.gdnBytes() / 4 - hp.nv * hp.dk * hp.dk),
        });
        const group = [3]usize{ hp.dk * lanes, 1, 1 };
        try p.check(metal.Arg.mask(settle_args), group);
        md.settle = .{ .pipeline = p, .groups = .{ hp.nv + 1, 1, 1 }, .group = group };
    }

    /// The recurrent state a chunk forward left for its `keep` row.
    pub fn kept(md: *const Model) Recurrent {
        return .{ .gdn = md.scratch.kept_gdn, .hist = md.scratch.kept_hist };
    }

    /// Keeps the state a `forwardWide` left for its `keep` row in `to` (`state.Slot.wide_save`), made on first use.
    pub fn saveWide(md: *const Model, to: *?Recurrent) !void {
        if (to.* == null) to.* = try .init(md);
        md.copyRecurrent(to.*.?, md.kept());
    }

    /// Puts the state `saveWide` kept back as the one `st` stands on: its first slot.
    pub fn loadWide(md: *const Model, st: *State, from: Recurrent) void {
        md.putState(st, 0, from);
    }

    /// The n-gram table rows of `ids` (which follow `past`) from its `from`-th on, a row per hash head, into `to`: head h of order n
    /// hashes the token with its n - 1 predecessors. Predecessors stop at the sequence start and behind an
    /// end-of-text, reading as end-of-text from there back. `copyNgrams` or `startNgrams` then stages them.
    fn ngramRows(md: *const Model, past: []const u32, ids: []const u32, from: usize, to: []u64) void {
        const hp = md.hp;
        const per_order = hp.ple_heads / (hp.ngram - 1);
        for (ids[from..], from..) |id, m| {
            var mixed: u64 = @as(u64, md.plain(id)) *% @as(u64, @intCast(hp.mults.int(0).?));
            var cut = false;
            for (1..hp.ngram) |back| {
                const at = past.len + m;
                var prev: u32 = hp.eos;
                if (!cut and at >= back) prev = md.plain(if (at - back < past.len) past[at - back] else ids[at - back - past.len]);
                cut = cut or prev == hp.eos;
                mixed ^= @as(u64, prev) *% @as(u64, @intCast(hp.mults.int(back).?));
                for ((back - 1) * per_order..back * per_order) |head| {
                    to[m * hp.ple_heads + head] = mixed % @as(u64, @intCast(hp.sizes.int(head).?)) + @as(u64, @intCast(hp.offsets.int(head).?));
                }
            }
        }
    }

    /// The table rows `ngramRows` chose for tokens `from` to `n`, copied from the table into the staging buffer, in parallel:
    /// each is a random page of the table's file, and one `warmTable` has not reached yet is a disk round trip. A few
    /// rows (a decode forward's) come from the mapping, a prompt's from the file (`os.readRows`).
    fn copyNgrams(md: *const Model, from: usize, n: usize) void {
        const hp = md.hp;
        const Ctx = struct {
            dst: [*]u8,
            src: [*]const u8,
            rows: []const u64,
            row: usize,
            heads: usize,
        };
        var ctx = Ctx{
            .dst = md.scratch.ngrams.bytes()[from * hp.ple_heads * kernels.rowBytes(md.table.ty, hp.ple_row) ..].ptr,
            .src = md.table.data.ptr,
            .rows = md.ngram_rows[from * hp.ple_heads ..],
            .row = kernels.rowBytes(md.table.ty, hp.ple_row),
            .heads = hp.ple_heads,
        };
        const count = n - from;
        if (count <= 8) {
            const row = struct {
                fn work(p: ?*anyopaque, i: usize) callconv(.c) void {
                    const c: *const Ctx = @ptrCast(@alignCast(p));
                    @memcpy(c.dst[i * c.row ..][0..c.row], c.src[c.rows[i] * c.row ..][0..c.row]);
                }
            }.work;
            // In parallel even for a decode step's 16 rows: a row is a random page of a table far larger than the
            // file cache, mostly a disk read (some 70 us), and reads issued together overlap; a queue's workers wake
            // in a few microseconds (PERMALLOY_TIMING: 1.15 ms a decode step one row after another).
            os.parallelFor(count * hp.ple_heads, &ctx, row);
        } else if (md.table_fd >= 0 and md.readers != 0) {
            const heads = count * hp.ple_heads;
            os.readRows(md.table_fd, md.table.offset, md.table.data, ctx.dst[0 .. heads * ctx.row], ctx.rows[0..heads], ctx.row, md.readers, md.table_seen);
        } else {
            // Chunk by token so a parallel loop avoids tens of thousands of tiny callbacks.
            os.parallelFor(count, &ctx, struct {
                fn work(p: ?*anyopaque, m: usize) callconv(.c) void {
                    const c: *const Ctx = @ptrCast(@alignCast(p));
                    const base = m * c.heads;
                    for (0..c.heads) |h| {
                        const i = base + h;
                        @memcpy(c.dst[i * c.row ..][0..c.row], c.src[c.rows[i] * c.row ..][0..c.row]);
                    }
                }
            }.work);
        }
        md.dev.publish(md.scratch.ngrams, from * hp.ple_heads * ctx.row, count * hp.ple_heads * ctx.row);
    }

    /// `copyNgrams` on other threads: `run` waits for it (`waitNgrams`) before it commits the first step that reads
    /// the rows. The forward's first steps are encoded, and run, meanwhile.
    fn startNgrams(md: *Model, from: usize, n: usize) void {
        if (!md.staging.pending) md.stage_count = 0;
        const job = &md.stage_jobs[md.stage_count];
        md.stage_count += 1;
        job.* = .{ .md = md, .from = from, .n = n };
        md.staging.start(job, struct {
            fn work(p: ?*anyopaque) callconv(.c) void {
                const j: *const StageJob = @ptrCast(@alignCast(p));
                j.md.copyNgrams(j.from, j.n);
            }
        }.work);
    }

    /// Starts to read the pages of the n-gram rows of `to_come`, which the file cache then has when their forward copies
    /// them. Rows that were not in it kept the GPU idle for 180 to 220 ms a chunk of 4100 to 6100 tokens on an M5 Pro.
    fn readAhead(md: *Model) !void {
        const ids = md.to_come.ids;
        if (ids.len == 0 or md.table_fd < 0 or md.readers == 0 or md.stage_serial or turnedOff("PERMALLOY_NGRAM_AHEAD")) return;
        // The last one's rows are read by now, as a rule: they were the rows of the chunk that runs.
        md.reading.wait();
        const heads = md.hp.ple_heads;
        if (md.ahead_rows.len == 0) md.ahead_rows = try md.gpa.alloc(u64, md.chunk_rows * heads);
        md.ngramRows(md.to_come.past, ids, 0, md.ahead_rows);
        md.ahead_count = ids.len * heads;
        md.reading.start(md, struct {
            fn work(p: ?*anyopaque) callconv(.c) void {
                const m: *const Model = @ptrCast(@alignCast(p));
                os.readPages(m.table_fd, m.table.offset, m.ahead_rows[0..m.ahead_count], kernels.rowBytes(m.table.ty, m.hp.ple_row), m.readers, m.table_seen);
            }
        }.work);
    }

    /// `token`, the next of the forward to come on `st`: its n-gram rows are copied from now on.
    fn stageAhead(md: *Model, st: *const State, token: u32) void {
        if (md.stage_serial) return;
        if (md.ahead_of != st) {
            md.staging.wait();
            md.ahead_of = st;
            md.ahead_n = 0;
        }
        const m = md.ahead_n;
        md.ahead[m] = token;
        md.ahead_n += 1;
        md.ngramRows(st.ids.items, md.ahead[0..md.ahead_n], m, md.ngram_rows);
        md.startNgrams(m, md.ahead_n);
    }

    /// Waits for `startNgrams`'s copies, the time on the clock's n-gram line of program `which`.
    fn waitNgrams(md: *Model, which: Program) void {
        if (!md.staging.pending) return;
        const t0 = os.nowNs();
        md.staging.wait();
        if (clock.on) clock.ngrams_ns[Clock.kind(which)] += os.nowNs() - t0;
    }

    /// The token embedding's rows of `ids` into the staging buffer, the MTP head's half of it if `head`: an image's
    /// token has none (`rows` leaves its row alone). Copied in parallel, as `copyNgrams` does.
    fn stageEmbd(md: *Model, ids: []const u32, head: bool) void {
        const Job = struct {
            md: *Model,
            ids: []const u32,
            to: []u8,
            fn copy(ctx: ?*anyopaque, i: usize) callconv(.c) void {
                const j: *const @This() = @ptrCast(@alignCast(ctx));
                const row = kernels.rowBytes(j.md.embd.ty, j.md.hp.dim);
                if (j.ids[i] >> 31 != 0) return;
                @memcpy(j.to[i * row ..][0..row], j.md.embd.data[j.ids[i] * row ..][0..row]);
            }
        };
        const row = kernels.rowBytes(md.embd.ty, md.hp.dim);
        var job = Job{ .md = md, .ids = ids, .to = md.scratch.embd_rows.bytes()[@intFromBool(head) * md.chunk_rows * row ..] };
        if (ids.len <= 4) {
            for (0..ids.len) |i| Job.copy(&job, i);
        } else os.parallelFor(ids.len, &job, Job.copy);
        md.dev.publish(md.scratch.embd_rows, @intFromBool(head) * md.chunk_rows * row, ids.len * row);
    }

    /// Touches every page of the n-gram table and the token embedding, so that a row is a copy from memory: on its
    /// own thread, as a table not in the file cache yet is tens of gigabytes to read.
    fn warmTable(md: *const Model) void {
        var touched: u64 = 0;
        for ([_][]const u8{ md.embd.data, md.table.data }) |data| {
            var at: usize = 0;
            while (at < data.len) : (at += std.heap.pageSize()) touched += data[at];
        }
        std.mem.doNotOptimizeAway(touched);
    }

    /// The ids the next forwards' two-stage output head leaves out, at most `max_banned`. Between two replies, while no
    /// forward runs.
    pub fn ban(md: *Model, ids: anytype) void {
        const to = (md.screen orelse return).banned.as(u32);
        var n: u32 = 0;
        for (ids[0..@min(ids.len, max_banned)]) |b| {
            if (!std.math.isNegativeInf(b.by)) continue;
            n += 1;
            to[n] = b.id;
        }
        to[0] = n;
    }

    /// The log-sum-exp of row `m` of the last forward's logits as they stand now, added up anew.
    pub fn mass(md: *const Model, m: usize) f32 {
        const x = md.logitsRow(m);
        const best = std.mem.max(f32, x);
        var total: f64 = 0;
        for (x) |v| total += @exp(v - best);
        return best + @as(f32, @floatCast(@log(total)));
    }

    /// Row `m` of the last forward's logits, in memory the CPU and GPU share: a logit lowered here before `top`
    /// reads the row is the one it sees (the row's chunk maxima stay as the GPU wrote them, at least as high). One that
    /// was raised needs `raised` too.
    pub fn logitsRow(md: *const Model, m: usize) []f32 {
        return md.scratch.logits.as(f32)[m * md.hp.vocab ..][0..md.hp.vocab];
    }

    /// Tells `top` that row `m`'s logit of `id` was raised.
    pub fn raised(md: *const Model, m: usize, id: u32) void {
        raise(md.logitsRow(m), md.statsRow(m), id);
    }

    fn statsRow(md: *const Model, m: usize) [][2]f32 {
        const chunks = (md.hp.vocab + chunk - 1) / chunk;
        return md.scratch.stats.as([2]f32)[m * chunks ..][0..chunks];
    }

    /// The `out.len` largest logits of row `m` of the last forward, best first (the lower id on a tie), and the
    /// row's log-sum-exp: a candidate's log-probability is its logit minus that.
    pub fn top(md: *const Model, m: usize, out: []Cand) f32 {
        return bestOf(md.logitsRow(m), md.statsRow(m), out);
    }
};

/// Lifts the maximum of the chunk of `id` to its logit, so that `bestOf` does not pass the chunk over. The chunk's mass
/// stays what the GPU added up: `api.rescaled` takes the changes into account.
fn raise(logits: []const f32, stats: [][2]f32, id: u32) void {
    const s = &stats[id / chunk];
    const v = logits[id];
    if (v <= s[0]) return;
    s[1] *= @exp(s[0] - v);
    s[0] = v;
}

/// `Model.top` over a row and its chunks' maxima and sums (kernels/logit_stats.metal).
fn bestOf(logits: []const f32, stats: []const [2]f32, out: []Cand) f32 {
    var most = -std.math.inf(f32);
    for (stats) |s| most = @max(most, s[0]);
    var total: f64 = 0;
    for (stats) |s| total += @exp(@as(f64, s[0] - most)) * s[1];
    var n: usize = 0;
    for (stats, 0..) |s, c| {
        // A chunk whose maximum would not make the list holds nothing that would.
        if (n == out.len and s[0] <= out[n - 1].logit) continue;
        const end = @min((c + 1) * chunk, logits.len);
        var first = c * chunk;
        while (first < end) {
            // A full block with nothing above the list's floor holds nothing for it (a NaN is not below it).
            if (n == out.len and first + scan_lanes <= end) {
                const v: @Vector(scan_lanes, f32) = logits[first..][0..scan_lanes].*;
                if (@reduce(.And, v <= @as(@Vector(scan_lanes, f32), @splat(out[n - 1].logit)))) {
                    first += scan_lanes;
                    continue;
                }
            }
            const upto = @min(first + scan_lanes, end);
            for (logits[first..upto], first..) |v, id| {
                if (n == out.len and v <= out[n - 1].logit) continue;
                if (n < out.len) n += 1;
                var at = n - 1;
                while (at > 0 and out[at - 1].logit < v) : (at -= 1) out[at] = out[at - 1];
                out[at] = .{ .id = @intCast(id), .logit = v };
            }
            first = upto;
        }
    }
    return most + @as(f32, @floatCast(@log(total)));
}

test "a raised logit is found though its chunk held nothing for the list, and the row's mass stays" {
    var logits: [4 * chunk]f32 = undefined;
    for (&logits, 0..) |*v, i| v.* = if (i < chunk) @as(f32, @floatFromInt(i % 97)) / 97 else -20;
    var stats: [4][2]f32 = undefined;
    for (&stats, 0..) |*s, c| {
        const row = logits[c * chunk ..][0..chunk];
        s.* = .{ std.mem.max(f32, row), 0 };
        for (row) |v| s[1] += @exp(v - s[0]);
    }
    var out: [8]Cand = undefined;
    const lse = bestOf(&logits, &stats, &out);
    const id = 3 * chunk + 7;
    logits[id] += 30;
    raise(&logits, &stats, id);
    try std.testing.expectApproxEqAbs(lse, bestOf(&logits, &stats, &out), 1e-4);
    try std.testing.expectEqual(@as(u32, id), out[0].id);
    try std.testing.expectEqual(@as(f32, 10), out[0].logit);
    // A NaN anywhere shows in the mass.
    stats[2][1] = std.math.nan(f32);
    try std.testing.expect(std.math.isNan(bestOf(&logits, &stats, &out)));
}

test "the n-gram table is swept into the file cache only where it fits beside the model" {
    const gb = 1 << 30;
    // The BF16 table and what a load holds, on a 48 GB machine and on a 96 GB one.
    try std.testing.expect(!Model.tableFits(38 * gb, 26 * gb, 41 * gb));
    try std.testing.expect(Model.tableFits(76 * gb, 30 * gb, 41 * gb));
    try std.testing.expect(!Model.tableFits(76 * gb, 36 * gb, 41 * gb));
    try std.testing.expect(!Model.tableFits(76 * gb, std.math.maxInt(u64), 41 * gb));
}

test "a run profile is named exactly: exact or fast, nothing else" {
    try std.testing.expectEqual(Profile.exact, Profile.parse("exact").?);
    try std.testing.expectEqual(Profile.fast, Profile.parse("fast").?);
    try std.testing.expectEqual(@as(?Profile, null), Profile.parse(""));
    try std.testing.expectEqual(@as(?Profile, null), Profile.parse("Fast"));
    try std.testing.expectEqual(@as(?Profile, null), Profile.parse("speed"));
    try std.testing.expectEqual(@as(?Profile, null), Profile.parse("fast "));
}

test "a share of --accept is above 0 and at most 1; drafts are held to all of the head's chance unless it is given" {
    try std.testing.expectEqual(@as(f32, 1), accept);
    for ([_][]const u8{ "1", "1.0", "0.7", "0.5", "0.01" }, [_]f32{ 1, 1, 0.7, 0.5, 0.01 }) |text, v| try std.testing.expectEqual(v, parseAccept(text).?);
    for ([_][]const u8{ "", "0", "0.0", "-0.5", "1.01", "2", "nan", "inf", "-inf", "1e-60", "0,7", "70%", "exact" }) |text| try std.testing.expectEqual(@as(?f32, null), parseAccept(text));
}

test "the profile is exact until main sets it, in both builds; the product build's default is fast" {
    try std.testing.expectEqual(Profile.exact, profile);
    try std.testing.expect(!fast());
    try std.testing.expectEqual(Profile.fast, default_profile);
}

test "a server's identity changes with every setting and file that decides the model's numbers" {
    const gpa = std.testing.allocator;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const io = std.testing.io;
    const files = [_][]const u8{ "m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "m.head", "screen.proj", "other.owt" };
    for (files) |file| try dir.dir.writeFile(io, .{ .sub_path = file, .data = "as it was" });
    var folder_buf: [64]u8 = undefined;
    const folder = try std.fmt.bufPrint(&folder_buf, ".zig-cache/tmp/{s}", .{dir.sub_path});
    var paths: [2][:0]const u8 = undefined;
    for (&paths, files[0..2]) |*path, file| path.* = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ folder, file }, 0);
    defer for (paths) |path| gpa.free(path);
    const weights = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ folder, files[4] });
    defer gpa.free(weights);

    // What `identify` reads of a model, and no more.
    var md: Model = undefined;
    md.gpa = gpa;
    md.dev = try metal.Device.init();
    md.cores = 20;
    md.file.paths = &paths;
    md.ker.dir = folder;
    md.ker.sources = .empty;
    md.hp.mtp = true;
    inline for (.{ "ctx", "chunk_rows", "slots", "draft_rows", "wide" }) |field| @field(md, field) = 8;
    inline for (.{ "copy_drafts", "nax", "bank_one", "gdn_lazy" }) |field| @field(md, field) = true;
    const before = .{ profile, accept, bend_by, weights_file };
    defer {
        profile = before[0];
        accept = before[1];
        bend_by = before[2];
        weights_file = before[3];
    }
    weights_file = weights;

    var seen: std.ArrayList([32]u8) = .empty;
    defer seen.deinit(gpa);
    const Of = struct {
        /// `md`'s identity, which must be one not met yet.
        fn new(m: *const Model, met: *std.ArrayList([32]u8), what: []const u8) !void {
            const now = try id(m);
            errdefer std.debug.print("the same with another {s}\n", .{what});
            for (met.items) |other| try std.testing.expect(!std.mem.eql(u8, &now, &other));
            try met.append(std.testing.allocator, now);
        }
        fn id(m: *const Model) ![32]u8 {
            var i: disk.Identity = .{};
            try m.identify(&i);
            return i.final();
        }
    };
    try Of.new(&md, &seen, "nothing");
    try std.testing.expectEqual(seen.items[0], try Of.id(&md));
    inline for (.{ "cores", "ctx", "chunk_rows", "slots", "draft_rows", "wide" }) |field| {
        @field(md, field) += 1;
        try Of.new(&md, &seen, field);
    }
    inline for (.{ "copy_drafts", "nax", "bank_one", "gdn_lazy" }) |field| {
        @field(md, field) = false;
        try Of.new(&md, &seen, field);
    }
    md.hp.mtp = false;
    try Of.new(&md, &seen, "mtp");
    profile = if (profile == .fast) .exact else .fast;
    try Of.new(&md, &seen, "profile");
    accept = 0.5;
    try Of.new(&md, &seen, "accept");
    bend_by = 4;
    try Of.new(&md, &seen, "bend");
    for (files) |file| {
        try dir.dir.writeFile(io, .{ .sub_path = file, .data = "as it is now" });
        try Of.new(&md, &seen, file);
    }
}

test "in the bench build a knob that is set wins over the fast profile, and PERMALLOY_ROWS replaces the profile's rows; the product build reads none" {
    const c = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const names = [_][*:0]const u8{ "PERMALLOY_ROWS", "PERMALLOY_TILE", "PERMALLOY_REPACK", "PERMALLOY_CHAIN", "PERMALLOY_DRAFT_SHORT", "PERMALLOY_WIDE", "PERMALLOY_COPY_MAX", "PERMALLOY_LEAST", "PERMALLOY_GPU_CHAIN", "PERMALLOY_SCREEN", "PERMALLOY_HEAD_SCREEN" };
    for (names) |n| _ = c.unsetenv(n);
    defer for (names) |n| {
        _ = c.unsetenv(n);
    };
    const before = profile;
    defer profile = before;

    profile = .fast;
    const plain = Tuning.resolve(true);
    try std.testing.expectEqual(@as(usize, 1), plain.force_count);
    try std.testing.expectEqual(speed_profile.rows, plain.force_rows[0]);
    try std.testing.expect(plain.repack == null);
    try std.testing.expectEqual(speed_profile.chain, plain.chain);
    try std.testing.expectEqual(speed_profile.least, plain.least);
    try std.testing.expect(plain.gpu_chain);
    try std.testing.expectEqual(speed_profile.screen, plain.screen);
    try std.testing.expectEqual(speed_profile.head_keep, plain.head_keep);
    try std.testing.expectEqual(@as(?usize, speed_profile.draft_below), plain.draft_below);
    try std.testing.expectEqual(speed_profile.bank_one, plain.bank_one);
    try std.testing.expectEqual(speed_profile.wide, plain.wide);
    try std.testing.expectEqualStrings(speed_profile.mx, plain.mx.?);
    // Copied drafts past the draft rows are the exact profile's; fast sets its own rows.
    try std.testing.expectEqual(@as(usize, 0), plain.copy_max);

    _ = c.setenv("PERMALLOY_ROWS", "2,3", 1);
    _ = c.setenv("PERMALLOY_TILE", "ffn_down", 1);
    _ = c.setenv("PERMALLOY_REPACK", "out=q8_0", 1);
    _ = c.setenv("PERMALLOY_CHAIN", "0", 1);
    _ = c.setenv("PERMALLOY_LEAST", "0", 1);
    _ = c.setenv("PERMALLOY_GPU_CHAIN", "0", 1);
    _ = c.setenv("PERMALLOY_SCREEN", "0", 1);
    _ = c.setenv("PERMALLOY_HEAD_SCREEN", "64", 1);
    _ = c.setenv("PERMALLOY_DRAFT_SHORT", "0", 1);
    _ = c.setenv("PERMALLOY_WIDE", "0", 1);
    const set = Tuning.resolve(true);
    if (!bench) {
        // The product build: the same settings as with no knob set.
        try std.testing.expectEqualDeep(plain, set);
        try std.testing.expect(knob("PERMALLOY_ROWS") == null);
        return;
    }
    try std.testing.expectEqual(@as(usize, 2), set.force_count);
    try std.testing.expectEqualSlices(u8, &.{ 2, 3, 0 }, set.force_rows[0..3]);
    try std.testing.expectEqualStrings("ffn_down", set.tile.?);
    try std.testing.expectEqualStrings("out=q8_0", set.repack.?);
    try std.testing.expectEqual(@as(usize, 0), set.screen);
    try std.testing.expectEqual(@as(usize, 64), set.head_keep);
    try std.testing.expectEqual(@as(f32, 0), set.chain);
    try std.testing.expectEqual(@as(?usize, 0), set.draft_below);
    try std.testing.expectEqual(@as(usize, 0), set.wide);
    // Knobs the profile does not override keep the profile's values.
    try std.testing.expectEqual(speed_profile.copy_window, set.copy_window);
    try std.testing.expectEqual(speed_profile.tile_min, set.tile_min);

    profile = .exact;
    for (names) |n| _ = c.unsetenv(n);
    const exact = Tuning.resolve(true);
    // Nothing that rounds or leaves out: no dense tiles, no wide rounds, no head in two stages, no weights made again.
    try std.testing.expect(exact.repack == null and exact.tile == null);
    try std.testing.expectEqual(@as(usize, 0), exact.screen);
    try std.testing.expect(exact.screen_drafts and !plain.screen_drafts);
    try std.testing.expectEqual(@as(usize, 0), exact.wide);
    // A weight that runs packed does so in every forward: a row's bits do not hang on its draft.
    for ([_][]const u8{ "attn_qkv_gate.weight", "ffn_up_shexp.weight", "ssm_out.weight", "attn_q.weight", "attn_output.weight", "output.weight", "hc_ffn_up.weight", "nextn.eh_proj.weight", "ffn_gate_inp.weight" }) |leaf| {
        for (2..max_rows + 1) |m| try std.testing.expectEqual(Model.mxTakes(exact.mx.?, leaf, 1), Model.mxTakes(exact.mx.?, leaf, m));
    }
    try std.testing.expectEqual(exact_profile.rows, exact.force_rows[0]);
    try std.testing.expectEqual(@as(usize, 0), exact.copy_max);
    // Where the banks do not run packed: one draft of the head a forward, and more of the text's.
    const slow = Tuning.resolve(false);
    try std.testing.expectEqual(@as(usize, 0), slow.force_count);
    try std.testing.expect(slow.draft_below == null and !slow.gpu_chain and !slow.copy_rows);
    try std.testing.expectEqual(exact_profile.copy_max, slow.copy_max);
    // No bit of the output hangs on these: on in both.
    try std.testing.expect(exact.wake and plain.wake);
    try std.testing.expectEqual(plain.awake, exact.awake);
    _ = c.setenv("PERMALLOY_COPY_MAX", "0", 1);
    try std.testing.expectEqual(@as(usize, 0), Tuning.resolve(false).copy_max);
}

test "PERMALLOY_FAIL names a reply's forward, its sixth to hang, or its end" {
    const list = "2:3,4:end,5:hang";
    try std.testing.expectEqual(Faults.Kind.fail, Faults.of(list, 2, 3, false));
    try std.testing.expectEqual(Faults.Kind.none, Faults.of(list, 2, 4, false));
    try std.testing.expectEqual(Faults.Kind.none, Faults.of(list, 2, 3, true));
    try std.testing.expectEqual(Faults.Kind.none, Faults.of(list, 1, 3, false));
    try std.testing.expectEqual(Faults.Kind.none, Faults.of(list, 4, 3, false));
    try std.testing.expectEqual(Faults.Kind.fail, Faults.of(list, 4, 9, true));
    try std.testing.expectEqual(Faults.Kind.hang, Faults.of(list, 5, 5, false));
}

test "PERMALLOY_TWICE names leaves by parts of their names, and one layer's when the part starts with its block" {
    var md: Model = undefined;
    md.twice = null;
    try std.testing.expect(!md.twiceOf("", "output.weight"));
    md.twice = "ssm_out,output.weight";
    try std.testing.expect(md.twiceOf("blk.7.", "ssm_out.weight"));
    try std.testing.expect(md.twiceOf("", "output.weight"));
    try std.testing.expect(!md.twiceOf("blk.7.", "attn_qkv_gate.weight"));
    md.twice = "blk.3.ffn_gate_exps";
    try std.testing.expect(md.twiceOf("blk.3.", "ffn_gate_exps.weight"));
    try std.testing.expect(!md.twiceOf("blk.30.", "ffn_gate_exps.weight"));
    try std.testing.expect(!md.twiceOf("blk.4.", "ffn_gate_exps.weight"));
    try std.testing.expect(!md.twiceOf("", "ffn_gate_exps.weight"));
}

test "a trained head: read where it fits the pack, else an error that leaves the pack's own" {
    const gpa = std.testing.allocator;
    var known: std.StringArrayHashMapUnmanaged(gguf.Tensor) = .empty;
    defer known.deinit(gpa);
    var own: [8]f16 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var t: gguf.Tensor = .{ .dims = .{ 4, 2, 1, 1 }, .n_dims = 2, .ty = .f16, .data = std.mem.sliceAsBytes(&own) };
    try known.put(gpa, "blk.40.attn_q.weight", t);
    try known.put(gpa, "blk.3.attn_q.weight", t);
    const print = TrainedHead.fingerprint(&known, "blk.40.");
    // Another layer's data does not count; the head's own data, type and shape do.
    var other = own;
    other[7] = 9;
    t.data = std.mem.sliceAsBytes(&other);
    try known.put(gpa, "blk.3.attn_q.weight", t);
    try std.testing.expectEqualSlices(u8, &print, &TrainedHead.fingerprint(&known, "blk.40."));
    var moved = known.get("blk.40.attn_q.weight").?;
    moved.dims = .{ 2, 4, 1, 1 };
    for ([_]gguf.Tensor{ t, moved }) |changed| {
        var k: std.StringArrayHashMapUnmanaged(gguf.Tensor) = .empty;
        defer k.deinit(gpa);
        try k.put(gpa, "blk.40.attn_q.weight", changed);
        try std.testing.expect(!std.mem.eql(u8, &print, &TrainedHead.fingerprint(&k, "blk.40.")));
    }

    const Case = struct { magic: u32 = TrainedHead.magic, print: ?[32]u8 = null, name: []const u8 = "attn_q.weight", ty: u32 = 1, n: u32 = 8, cut: usize = 0, more: usize = 0, want: ?anyerror = null };
    var wrong = print;
    wrong[31] ^= 1;
    for ([_]Case{
        .{},
        .{ .magic = 0x31545048, .want = error.BadHead },
        .{ .print = wrong, .want = error.OtherPack },
        .{ .name = "attn_x.weight", .want = error.BadHead },
        .{ .name = &@as([100]u8, @splat(97)), .want = error.BadHead },
        .{ .ty = 12, .want = error.BadHead }, // q4_k: no kernel is held to it here
        .{ .ty = 3, .want = error.BadHead }, // q4_1: rows of 4 are no whole blocks
        .{ .ty = 999, .want = error.BadHead },
        .{ .n = 7, .want = error.BadHead },
        .{ .cut = 1, .want = error.BadHead },
        .{ .cut = 75, .want = error.BadHead },
        .{ .more = 1, .want = error.BadHead },
    }) |c| {
        var file: std.ArrayList(u8) = .empty;
        defer file.deinit(gpa);
        try file.appendSlice(gpa, std.mem.asBytes(&c.magic));
        try file.appendSlice(gpa, &(c.print orelse print));
        try file.appendSlice(gpa, std.mem.asBytes(&[2]u32{ 1, @intCast(c.name.len) }));
        try file.appendSlice(gpa, c.name);
        try file.appendSlice(gpa, std.mem.asBytes(&[2]u32{ c.ty, c.n }));
        try file.appendSlice(gpa, std.mem.sliceAsBytes(&other));
        try file.appendNTimes(gpa, 0, c.more);
        const bytes = try gpa.dupe(u8, file.items[0 .. file.items.len - c.cut]);
        if (c.want) |e| {
            defer gpa.free(bytes);
            try std.testing.expectError(e, TrainedHead.parse(gpa, bytes, &known, "blk.40."));
            continue;
        }
        const patch = try TrainedHead.parse(gpa, bytes, &known, "blk.40.");
        defer patch.deinit(gpa);
        try std.testing.expectEqualStrings("blk.40.attn_q.weight", patch.names[0]);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&other), patch.tensors[0].data);
    }
}

test "a trained head's file may name the ids of its shortlist: whole groups of 32, rising, no specials, once" {
    const gpa = std.testing.allocator;
    var known: std.StringArrayHashMapUnmanaged(gguf.Tensor) = .empty;
    defer known.deinit(gpa);
    const print = TrainedHead.fingerprint(&known, "blk.40.");
    var good: [64]u32 = undefined;
    for (&good, 0..) |*id, i| id.* = @intCast(3 * i * i + 5);
    const Case = struct { n: u32 = 64, at: usize = 0, id: ?u32 = null, ty: u32 = 26, times: u32 = 1, cut: usize = 0, ok: bool = false };
    for ([_]Case{
        .{ .ok = true },
        .{ .n = 32, .ok = true },
        .{ .at = 63, .id = special_from - 1, .ok = true },
        .{ .n = 0 },
        .{ .n = 63 },
        .{ .at = 63, .id = special_from },
        .{ .at = 9, .id = good[8] },
        .{ .at = 9, .id = good[8] - 1 },
        .{ .ty = 24 },
        .{ .times = 2 },
        .{ .cut = 1 },
    }) |c| {
        var ids = good;
        if (c.id) |id| ids[c.at] = id;
        var file: std.ArrayList(u8) = .empty;
        defer file.deinit(gpa);
        try file.appendSlice(gpa, std.mem.asBytes(&TrainedHead.magic));
        try file.appendSlice(gpa, &print);
        try file.appendSlice(gpa, std.mem.asBytes(&c.times));
        for (0..c.times) |_| {
            try file.appendSlice(gpa, std.mem.asBytes(&@as(u32, 9)));
            try file.appendSlice(gpa, "draft_ids");
            try file.appendSlice(gpa, std.mem.asBytes(&[2]u32{ c.ty, c.n }));
            try file.appendSlice(gpa, std.mem.sliceAsBytes(ids[0..c.n]));
        }
        const bytes = try gpa.dupe(u8, file.items[0 .. file.items.len - c.cut]);
        if (!c.ok) {
            defer gpa.free(bytes);
            try std.testing.expectError(error.BadHead, TrainedHead.parse(gpa, bytes, &known, "blk.40."));
            continue;
        }
        const head = try TrainedHead.parse(gpa, bytes, &known, "blk.40.");
        defer head.deinit(gpa);
        try std.testing.expectEqual(0, head.n);
        try std.testing.expectEqualSlices(u32, ids[0..c.n], head.ids);
    }
}

test "changed and cut files of a trained head and of weights are read or refused, whatever their lengths say" {
    const gpa = std.testing.allocator;
    var known: std.StringArrayHashMapUnmanaged(gguf.Tensor) = .empty;
    defer known.deinit(gpa);
    const own: [512]u8 = @splat(1);
    const names = [_][]const u8{ "blk.40.attn_q.weight", "blk.40.nextn.enorm.weight" };
    try known.put(gpa, names[0], .{ .dims = .{ 128, 2, 1, 1 }, .n_dims = 2, .ty = .f16, .data = &own });
    try known.put(gpa, names[1], .{ .dims = .{ 32, 1, 1, 1 }, .n_dims = 1, .ty = .f32, .data = own[0..128] });
    var head: std.ArrayList(u8) = .empty;
    defer head.deinit(gpa);
    var weights: std.ArrayList(u8) = .empty;
    defer weights.deinit(gpa);
    try head.appendSlice(gpa, std.mem.asBytes(&TrainedHead.magic));
    try head.appendSlice(gpa, &TrainedHead.fingerprint(&known, "blk.40."));
    try head.appendSlice(gpa, std.mem.asBytes(&@as(u32, 3)));
    for (names, [_]u32{ 256, 32 }) |name, n| {
        const leaf = name["blk.40.".len..];
        const len = n / 32 * 34;
        try head.appendSlice(gpa, std.mem.asBytes(&@as(u32, @intCast(leaf.len))));
        try head.appendSlice(gpa, leaf);
        try head.appendSlice(gpa, std.mem.asBytes(&[2]u32{ @backingInt(quants.GgmlType.q8_0), n }));
        try head.appendNTimes(gpa, 3, len);
        try weights.appendSlice(gpa, std.mem.asBytes(&[4]u32{ @intCast(name.len), @backingInt(quants.GgmlType.q8_0), len, 0 }));
        try weights.appendSlice(gpa, name);
        try weights.appendNTimes(gpa, 3, len);
    }
    try head.appendSlice(gpa, std.mem.asBytes(&@as(u32, TrainedHead.ids_name.len)));
    try head.appendSlice(gpa, TrainedHead.ids_name);
    try head.appendSlice(gpa, std.mem.asBytes(&[2]u32{ TrainedHead.ids_type, 32 }));
    for (0..32) |i| try head.appendSlice(gpa, std.mem.asBytes(&@as(u32, @intCast(5 * i))));

    var prng = std.Random.DefaultPrng.init(0x4ead);
    const rng = prng.random();
    var read = [2]usize{ 0, 0 };
    for (0..20000) |round| for ([_][]const u8{ head.items, weights.items }, 0..) |whole, kind| {
        const bytes = try gpa.dupe(u8, whole);
        defer gpa.free(bytes);
        // The first round is the file as it was made.
        for (0..if (round == 0) 0 else rng.uintLessThan(usize, 4)) |_| {
            const at = rng.uintLessThan(usize, bytes.len);
            // A length or a type is four bytes: often all of them.
            if (rng.boolean() and at + 4 <= bytes.len) {
                std.mem.writeInt(u32, bytes[at..][0..4], switch (rng.uintLessThan(u8, 3)) {
                    0 => std.math.maxInt(u32),
                    1 => rng.uintLessThan(u32, 1024),
                    else => rng.int(u32),
                }, .little);
            } else bytes[at] = rng.int(u8);
        }
        const cut = bytes[0..if (round % 4 == 1) rng.uintAtMost(usize, bytes.len) else bytes.len];
        if (kind == 0) {
            var patch = TrainedHead.parse(gpa, cut, &known, "blk.40.") catch continue;
            for (patch.names[0..patch.n], patch.tensors[0..patch.n]) |name, t| {
                const pack = known.get(name).?;
                try std.testing.expectEqualSlices(u64, &pack.dims, &t.dims);
                var y: [256]f32 = undefined;
                try quants.dequantize(t.ty, t.data, y[0..@intCast(pack.elems())]);
            }
            patch.bytes = &.{};
            patch.deinit(gpa);
        } else {
            var from: usize = 0;
            while (from != cut.len) {
                const w = Model.nextWeight(cut, &from, &known) catch break;
                var y: [256]f32 = undefined;
                try quants.dequantize(w.ty, w.data, y[0..@intCast(known.get(w.name).?.elems())]);
            } else read[kind] += 1;
            continue;
        }
        read[kind] += 1;
    };
    // Many stay whole: the data is most of a file.
    try std.testing.expect(read[0] > 1000 and read[1] > 1000);
}

test "the shortlist holds the ids its file names, else those below its size" {
    const gpa = std.testing.allocator;
    var md: Model = undefined;
    md.gpa = gpa;
    md.draft_ids = &.{};
    md.draft_below = 100;
    try md.listDrafts(&.{});
    try std.testing.expect(md.lists(0) and md.lists(99) and !md.lists(100) and !md.lists(special_from));
    try md.listDrafts(&.{ 7, 99, 200_000 });
    defer gpa.free(md.draft_ids);
    defer md.draft_listed.deinit(gpa);
    try std.testing.expectEqual(3, md.draft_below);
    for ([_]u32{ 7, 99, 200_000 }) |id| try std.testing.expect(md.lists(id));
    for ([_]u32{ 0, 8, 100, 200_001, special_from, special_from + 5 }) |id| try std.testing.expect(!md.lists(id));
}

test "a trained head's file stands beside the pack, under the pack's name" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("/m/a-IQ3.head", try Model.headPath(&buf, "/m/a-IQ3-00001-of-00002.gguf"));
    try std.testing.expectEqualStrings("/m-00001-of-1/a.head", try Model.headPath(&buf, "/m-00001-of-1/a.gguf"));
    var known: std.StringArrayHashMapUnmanaged(gguf.Tensor) = .empty;
    try std.testing.expectError(error.FileNotFound, Model.openHead(std.testing.allocator, "/nonexistent/a.head", &known, "blk.40."));
    // Where a sandbox keeps the path shut, no one can tell whether there is a head: it is not called damaged.
    try std.testing.expectEqualStrings(Model.whyNoHead(error.FileNotFound), Model.whyNoHead(error.AccessDenied));
}

test "every slot of the state has a key of its own for the waits, none of them 0" {
    for (std.enums.values(Slot), 1..) |slot, key| try std.testing.expectEqual(key, bindKey(.{ .index = 0, .src = .{ .slot = slot } }));
}

test "the work that keeps the GPU awake goes on after a reset of the GPU, and ends when it fails every time" {
    var a = Awake{ .pipeline = .{ .id = null }, .marks = undefined, .to = undefined };
    for ([_]bool{ false, false, true }) |well| try std.testing.expect(a.ended(well));
    for (1..Awake.most_failed) |_| try std.testing.expect(a.ended(false));
    try std.testing.expect(!a.ended(false));
}

test "steps that write other parts of one buffer run side by side, and what reads it waits for them all" {
    const buf = struct {
        fn at(comptime n: usize) Buf {
            return .{ .id = @ptrFromInt(n * 4096) };
        }
    }.at;
    const step = struct {
        fn of(comptime reads: Buf, comptime to: Buf, apart: bool) Step {
            const binds = [_]Bind{ .{ .index = 0, .src = .{ .fixed = reads } }, .{ .index = 1, .src = .{ .fixed = to } } };
            return .{ .name = "", .launch = .{ .pipeline = .{ .id = null, .writes = 2 }, .groups = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } }, .binds = &binds, .apart = apart };
        }
    }.of;
    var steps = [_]Step{
        step(buf(1), buf(2), false), step(buf(1), buf(2), true), step(buf(1), buf(2), false),
        step(buf(1), buf(2), true),  step(buf(2), buf(3), true), step(buf(1), buf(3), true),
    };
    markWaits(&steps);
    for (steps, [_]bool{ false, false, true, false, true, false }) |s, waits| try std.testing.expectEqual(waits, s.wait);
}

test "steps in groups: as many waits as the longest chain of them has, and every step behind those it conflicts with" {
    // Each step reads one buffer and writes another, as two chains that share none but their first, and one write apart.
    const chain = [_][3]u8{ .{ 1, 2, 0 }, .{ 2, 3, 0 }, .{ 3, 4, 0 }, .{ 4, 5, 0 }, .{ 1, 6, 0 }, .{ 6, 7, 0 }, .{ 6, 7, 1 }, .{ 7, 8, 0 } };
    var binds: [chain.len][2]Bind = undefined;
    var steps: [chain.len]Step = undefined;
    for (chain, &binds, &steps) |c, *b, *step| {
        for (b, c[0..2], 0..) |*bind, n, index| bind.* = .{ .index = @intCast(index), .src = .{ .fixed = .{ .id = @ptrFromInt(@as(usize, n) * 4096) } } };
        step.* = .{ .name = "", .launch = .{ .pipeline = .{ .id = null, .writes = 2 }, .groups = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } }, .binds = b, .apart = c[2] != 0 };
    }
    try inGroups(std.testing.allocator, &steps);
    markWaits(&steps);
    var waits: usize = 0;
    var group: [chain.len]usize = undefined;
    for (steps) |step| {
        waits += @intFromBool(step.wait);
        for (&binds, &group) |*b, *g| {
            if (b == step.binds.ptr[0..2]) g.* = waits;
        }
    }
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3, 0, 1, 1, 2 }, &group);
}

test "a chunk's dequants that take turns in two buffers run beside the product before them, and each product after its own" {
    const Case = struct {
        /// Three weights, each decoded to halfs, then multiplied by what the product before it left.
        fn steps(binds: *[6][3]Bind, two: bool) [6]Step {
            var out: [6]Step = undefined;
            for (0..3) |i| {
                const halfs: usize = if (two) 10 + i % 2 else 10;
                binds[2 * i] = .{ at(0, 1 + i), at(1, halfs), at(1, halfs) };
                binds[2 * i + 1] = .{ at(0, 20 + i), at(2, halfs), at(1, 21 + i) };
                out[2 * i] = .{ .name = "dequant", .launch = launch, .binds = binds[2 * i][0..2] };
                out[2 * i + 1] = .{ .name = "gemm", .launch = launch, .binds = &binds[2 * i + 1] };
            }
            return out;
        }
        const launch = kernels.Launch{ .pipeline = .{ .id = null, .writes = 2 }, .groups = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } };
        fn at(index: u8, n: usize) Bind {
            return .{ .index = index, .src = .{ .fixed = .{ .id = @ptrFromInt(n * 4096) } } };
        }
        fn waits(list: []const Step) usize {
            var n: usize = 0;
            for (list) |s| n += @intFromBool(s.wait);
            return n;
        }
    };
    var binds: [6][3]Bind = undefined;
    var one = Case.steps(&binds, false);
    hoistNamed(&one, "dequant");
    markWaits(&one);
    try std.testing.expectEqual(5, Case.waits(&one));
    var two = Case.steps(&binds, true);
    hoistNamed(&two, "dequant");
    markWaits(&two);
    // Both first dequants together, then a product, then the third weight, whose buffer that product read, beside the
    // second product, then the third.
    for (two, [_][]const u8{ "dequant", "dequant", "gemm", "dequant", "gemm", "gemm" }) |s, name| try std.testing.expectEqualStrings(name, s.name);
    for (two, [_]bool{ false, false, true, true, false, true }) |s, wait| try std.testing.expectEqual(wait, s.wait);
}

test "PERMALLOY_MX: which weights run packed, by leaf and rows" {
    try std.testing.expect(Model.mxTakes("auto", "attn_qkv_gate.weight", 2));
    try std.testing.expect(!Model.mxTakes("auto", "hc_ffn_up.weight", 1));
    try std.testing.expect(Model.mxTakes("auto", "nextn.eh_proj.weight", 1));
    try std.testing.expect(Model.mxTakes("auto", "hc_ffn_up.weight", 2));
    try std.testing.expect(!Model.mxTakes("auto", "ffn_gate_exps.weight", 8));
    try std.testing.expect(Model.mxTakes("all", "ple_key.weight", 1));
    try std.testing.expect(Model.mxTakes("hc_,shexp", "ffn_up_shexp.weight", 1));
    try std.testing.expect(!Model.mxTakes("hc_,shexp", "ssm_out.weight", 1));
    try std.testing.expect(Model.mxTakes("auto,hc_ffn", "hc_ffn_up.weight", 1));
    try std.testing.expect(!Model.mxTakes("auto,hc_ffn", "hc_attn_up.weight", 1));
    try std.testing.expect(Model.mxTakes("auto,hc_ffn", "hc_attn_up.weight", 2));
}

test "a weights file gives the pack's own names and sizes, and a damaged one an error" {
    const gpa = std.testing.allocator;
    var known: std.StringArrayHashMapUnmanaged(gguf.Tensor) = .empty;
    defer known.deinit(gpa);
    var own = std.mem.zeroes(gguf.Tensor);
    own.ty = .q6_k;
    own.n_dims = 2;
    own.dims = .{ 256, 2, 1, 1 };
    try known.put(gpa, "blk.0.attn_q.weight", own);
    const name = "blk.0.attn_q.weight";
    const data: [2 * 138]u8 = @splat(7);
    var bytes: [16 + name.len + data.len]u8 = undefined;
    std.mem.writeInt(u32, bytes[0..4], name.len, .little);
    std.mem.writeInt(u32, bytes[4..8], @backingInt(quants.GgmlType.i4s), .little);
    std.mem.writeInt(u64, bytes[8..16], data.len, .little);
    bytes[16..].* = (name ++ data).*;
    var from: usize = 0;
    const w = try Model.nextWeight(&bytes, &from, &known);
    try std.testing.expectEqualStrings(name, w.name);
    try std.testing.expectEqual(quants.GgmlType.i4s, w.ty);
    try std.testing.expectEqualSlices(u8, &data, w.data);
    try std.testing.expectEqual(bytes.len, from);
    // Those the pack's copy of is read whatever the file says would be left out in silence.
    try std.testing.expect(Model.standsIn(name, own, false) and !Model.standsIn(name, own, true));
    try std.testing.expect(!Model.standsIn("token_embd.weight", own, false) and !Model.standsIn("blk.0.ssm_conv1d.weight", own, false));
    var norm = own;
    norm.n_dims = 1;
    try std.testing.expect(!Model.standsIn("blk.0.attn_q_norm.weight", norm, false));
    // Cut short, a type it cannot be, a length that is not the weight's, a weight the pack does not have.
    for ([_]usize{ 0, 15, 20, bytes.len - 1 }) |n| {
        from = 0;
        try std.testing.expectError(error.BadWeights, Model.nextWeight(bytes[0..n], &from, &known));
    }
    for ([_]usize{ 4, 8, 15, 20 }) |at| {
        var bad = bytes;
        bad[at] ^= 0x55;
        from = 0;
        try std.testing.expectError(error.BadWeights, Model.nextWeight(&bad, &from, &known));
    }
}

test "the types a weight may run as: the file's, a router of floats as bf16, what a list makes of it, and those of a trained head" {
    var types: [7]quants.GgmlType = undefined;
    try std.testing.expectEqualSlices(quants.GgmlType, &.{ .f32, .bf16 }, Model.typesOf("ffn_gate_inp.weight", .f32, "out=q4_1", false, false, &types));
    try std.testing.expectEqualSlices(quants.GgmlType, &.{ .q6_k, .q4_1 }, Model.typesOf("output.weight", .q6_k, "out=q4_1,router=q8_0", false, false, &types));
    try std.testing.expectEqualSlices(quants.GgmlType, &.{ .f32, .bf16, .q8_0 }, Model.typesOf("ffn_gate_inp.weight", .f32, "out=q4_1,router=q8_0", false, false, &types));
    try std.testing.expectEqualSlices(quants.GgmlType, &.{.q8_0}, Model.typesOf("attn_q.weight", .q8_0, "out=q4_1", false, false, &types));
    try std.testing.expectEqualSlices(quants.GgmlType, &.{ .q6_k, .q8_0, .q4_1, .bf16 }, Model.typesOf("attn_q.weight", .q6_k, "out=q4_1", true, false, &types));
    try std.testing.expectEqualSlices(quants.GgmlType, &.{ .f32, .bf16, .q8_0, .q4_1 }, Model.typesOf("ffn_gate_inp.weight", .f32, "router=q8_0", true, false, &types));
    try std.testing.expectEqualSlices(quants.GgmlType, &.{ .q6_k, .i4s, .q8_0 }, Model.typesOf("attn_q.weight", .q6_k, "out=q4_1", false, true, &types));
}

test "PERMALLOY_PACK_OWN: every repacked weight's own tensor, or those named" {
    try std.testing.expect(!Model.ownWeight(null, "output.weight"));
    try std.testing.expect(Model.ownWeight("1", "output.weight"));
    try std.testing.expect(Model.ownWeight("hc_,shexp", "hc_ffn_up.weight"));
    try std.testing.expect(!Model.ownWeight("hc_,shexp", "output.weight"));
}

test "the best of a row's tokens: best first, the lower id on a tie, fewer than asked for where the row is short" {
    var best: [3]Cand = undefined;
    var n: usize = 0;
    for ([_]f32{ 1, 5, 5, 2, 7, 5 }, 0..) |v, id| Cand.keep(&best, &n, .{ .id = @intCast(id), .logit = v });
    try std.testing.expectEqualSlices(Cand, &.{ .{ .id = 4, .logit = 7 }, .{ .id = 1, .logit = 5 }, .{ .id = 2, .logit = 5 } }, &best);
    n = 0;
    Cand.keep(&best, &n, .{ .id = 9, .logit = -1 });
    try std.testing.expectEqual(@as(usize, 1), n);
}

test "a trial leaves out the pairs of which either forward had no GPU stamps, and counts them" {
    const gpa = std.testing.allocator;
    var samples: std.ArrayList(HeadTrial.Sample) = .empty;
    defer samples.deinit(gpa);
    var lost: usize = 0;
    const blank = HeadTrial.Sample{ .variant = 0, .base = 0, .ms = 0 };
    // A variant without stamps: the other one's pair stays.
    try Trial.keep(&samples, gpa, &lost, 1.5, blank);
    try Trial.keep(&samples, gpa, &lost, null, blank);
    Trial.pair(&samples, 0, &lost, 1.25);
    // The plain pass without them: both pairs go, the ones before stay.
    try Trial.keep(&samples, gpa, &lost, 1.5, blank);
    try Trial.keep(&samples, gpa, &lost, 1.5, blank);
    Trial.pair(&samples, 1, &lost, null);
    try std.testing.expectEqual(3, lost);
    try std.testing.expectEqualSlices(HeadTrial.Sample, &.{.{ .variant = 0, .base = 1.25, .ms = 1.5 }}, samples.items);
}

test "PERMALLOY_AB's divergence: none for a shifted row, the closed form for two tokens" {
    const same = Trial.divergence(&.{ 1, 2, 3 }, &.{ 11, 12, 13 });
    try std.testing.expectApproxEqAbs(@as(f64, 0), same.kl, 1e-12);
    try std.testing.expect(same.same_best);
    // p = (1/2, 1/2), q = (3/4, 1/4).
    const far = Trial.divergence(&.{ 0, 0 }, &.{ @log(3.0), 0 });
    try std.testing.expectApproxEqAbs(0.5 * @log(4.0 / 3.0), far.kl, 1e-6);
}

test "PERMALLOY_HEAD_AB's price of a draft: what top_p and top_k leave of a row, and the chance that a draw from one row stands against another" {
    // Shares 0.6, 0.3 and 0.1 (e^-20 beside them): the third is past the 0.95.
    const row = [_]f32{ @log(3.0), -20, @log(6.0), 0 };
    const p = HeadTrial.cut(&row, {}, HeadTrial.sameId, true);
    try std.testing.expectEqual(@as(usize, 3), p.n);
    try std.testing.expectEqualSlices(u32, &.{ 2, 0, 3 }, p.ids[0..3]);
    try std.testing.expectApproxEqAbs(0.6, p.p[0], 1e-6);
    try std.testing.expectApproxEqAbs(1.0, p.stands(&p, 1), 1e-9);
    const sure = HeadTrial.cut(&.{ 0, 30, 0, 0 }, {}, HeadTrial.sameId, false);
    try std.testing.expectEqual(@as(usize, 1), sure.n);
    try std.testing.expectEqual(@as(f64, 0), sure.stands(&p, 1));
    // All on id 3, which p gives 0.1: it stands 0.1 of the time, and twice that when held to half of q.
    const third = HeadTrial.cut(&.{ 0, 0, 0, 30 }, {}, HeadTrial.sameId, false);
    try std.testing.expectApproxEqAbs(0.1, third.stands(&p, 1), 1e-6);
    try std.testing.expectApproxEqAbs(0.2, third.stands(&p, 0.5), 1e-6);
}

test "PERMALLOY_AB's variants, and their settings ahead of the environment's while one is active" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const v = try Trial.parse(arena.allocator(), "PERMALLOY_A=1 PERMALLOY_B=x,y;;PERMALLOY_A=");
    try std.testing.expectEqual(@as(usize, 3), v.len);
    try std.testing.expectEqual(@as(usize, 2), v[0].len);
    try std.testing.expectEqualStrings("PERMALLOY_B", v[0][1].name);
    try std.testing.expectEqualStrings("x,y", v[0][1].value);
    try std.testing.expectEqual(@as(usize, 0), v[1].len);
    try std.testing.expectEqualStrings("", v[2][0].value);
    try std.testing.expectError(error.BadSetting, Trial.parse(arena.allocator(), "PERMALLOY_A"));
    if (!bench) return;
    Trial.active = v[0];
    defer Trial.active = null;
    try std.testing.expectEqualStrings("1", std.mem.span(knob("PERMALLOY_A").?));
    try std.testing.expect(knob("PERMALLOY_AB_NOT_SET") == null);
}

test "PERMALLOY_DIAG_SKIP names steps by parts, or with a plus the only ones to keep" {
    try std.testing.expect(skipped("_exps,hc_mix", "ffn_down_exps.weight"));
    try std.testing.expect(!skipped("_exps,hc_mix", "hc"));
    try std.testing.expect(skipped("=hc", "hc"));
    try std.testing.expect(!skipped("=hc", "hc_mix"));
    try std.testing.expect(skipped("+_exps", "hc"));
    try std.testing.expect(!skipped("+_exps", "ffn_down_exps.weight"));
}

test "compress ratios that are not integers are refused, not read" {
    const ints = "\x00\x00\x00\x00\x04\x00\x00\x00";
    try std.testing.expectEqual(@as(usize, 4), try Hparams.compressRatio(.{ .elem_type = .i32, .len = 2, .bytes = ints }));
    try std.testing.expectError(error.UnsupportedModel, Hparams.compressRatio(.{ .elem_type = .f32, .len = 2, .bytes = ints }));
    try std.testing.expectError(error.UnsupportedModel, Hparams.compressRatio(.{ .elem_type = .string, .len = 0, .bytes = "" }));
}

test "the paging counters read the system's vm statistics in their layout" {
    const a = Paging.now();
    var vm: Paging.VmStats = undefined;
    var count: c_uint = @sizeOf(Paging.VmStats) / @sizeOf(c_int);
    try std.testing.expectEqual(@as(c_int, 0), Paging.host_statistics64(Paging.mach_host_self(), Paging.host_vm_info64, &vm, &count));
    // The kernel fills the whole struct (HOST_VM_INFO64_COUNT), and its page counts fit in physical memory.
    try std.testing.expectEqual(@as(c_uint, @sizeOf(Paging.VmStats) / @sizeOf(c_int)), count);
    const pages = @as(u64, vm.free_count) + vm.active_count + vm.inactive_count + vm.wire_count;
    try std.testing.expect(pages > 0 and pages * std.heap.pageSize() <= try std.process.totalSystemMemory());
    const b = Paging.now();
    try std.testing.expect(b.pageins >= a.pageins and b.majflt >= a.majflt);
}

test "steps are timed under the settings their block began with, and a block's first step is left out" {
    const gpa = std.testing.allocator;
    defer Trial.active = null;
    const set = [_]Trial.Setting{.{ .name = "PERMALLOY_A", .value = "1" }};
    var t = StepTrial{ .variants = &.{&set} };
    defer t.samples.deinit(gpa);
    var at: f64 = 100;
    for (0..400) |i| {
        // A step under the setting takes 10 ms, one without 12, one after a chunk forward or a pause none.
        const ms: f64 = if (Trial.active != null) 10 else 12;
        at += if (i == 100) 5000 else ms;
        try t.mark(gpa, if (i == 200) 0 else 2, at);
    }
    try std.testing.expect(t.samples.items.len > 330);
    for (t.samples.items) |s| try std.testing.expectEqual(@as(f64, if (s.variant == 0) 12 else 10), s.ms);
}

/// A GGUF made in memory for `check`'s tests: Qwen4-35B-A3B's metadata with `change` applied (a key's value
/// replaced, or the key left out when the value is null), the two embedding tables in f32, and `extra` tensors.
const TestValue = union(enum) { int: u32, float: f32, string: []const u8, ints: []const u64 };
const TestTensor = struct { name: []const u8, dims: []const u64, ty: quants.GgmlType = .f32 };

fn testModelFile(change: []const struct { []const u8, ?TestValue }, extra: []const TestTensor) !gguf.File {
    const gpa = std.testing.allocator;
    const p = "qwen4exp.";
    var ratios: [41]u64 = @splat(0);
    for (0..10) |i| ratios[4 * i + 3] = 4;
    ratios[40] = 4;
    const offsets: [16]u64 = @splat(0);
    const sizes: [16]u64 = @splat(1);
    const base = [_]struct { []const u8, TestValue }{
        .{ "general.architecture", .{ .string = "qwen4exp" } },
        .{ "tokenizer.ggml.model", .{ .string = "gpt2" } },
        .{ "tokenizer.ggml.pre", .{ .string = "qwen4" } },
        .{ "tokenizer.ggml.tokens", .{ .ints = &.{ 1, 2, 3 } } },
        .{ p ++ "block_count", .{ .int = 41 } },
        .{ p ++ "nextn_predict_layers", .{ .int = 1 } },
        .{ p ++ "embedding_length", .{ .int = 2048 } },
        .{ p ++ "hyper_connection.count", .{ .int = 4 } },
        .{ p ++ "hyper_connection.low_rank", .{ .int = 256 } },
        .{ p ++ "ssm.group_count", .{ .int = 16 } },
        .{ p ++ "ssm.time_step_rank", .{ .int = 32 } },
        .{ p ++ "ssm.state_size", .{ .int = 128 } },
        .{ p ++ "ssm.conv_kernel", .{ .int = 4 } },
        .{ p ++ "full_attention_interval", .{ .int = 4 } },
        .{ p ++ "attention.head_count", .{ .int = 16 } },
        .{ p ++ "attention.head_count_kv", .{ .int = 2 } },
        .{ p ++ "attention.key_length", .{ .int = 256 } },
        .{ p ++ "rope.dimension_count", .{ .int = 64 } },
        .{ p ++ "rope.freq_base", .{ .float = 1e7 } },
        .{ p ++ "attention.indexer.head_count", .{ .int = 4 } },
        .{ p ++ "attention.indexer.key_length", .{ .int = 128 } },
        .{ p ++ "attention.indexer.top_k", .{ .int = 2048 } },
        .{ p ++ "attention.compress_ratios", .{ .ints = &ratios } },
        .{ p ++ "expert_count", .{ .int = 256 } },
        .{ p ++ "expert_used_count", .{ .int = 8 } },
        .{ p ++ "expert_feed_forward_length", .{ .int = 512 } },
        .{ p ++ "expert_shared_feed_forward_length", .{ .int = 512 } },
        .{ p ++ "ple.layers", .{ .ints = &.{1} } },
        .{ p ++ "ple.ngram_size", .{ .int = 3 } },
        .{ p ++ "ple.heads_per_ngram", .{ .int = 8 } },
        .{ p ++ "embedding_length_per_layer_input", .{ .int = 128 } },
        .{ p ++ "ple.conv_kernel", .{ .int = 4 } },
        .{ p ++ "ple.eos_token_id", .{ .int = 248044 } },
        .{ p ++ "ple.head_vocab_sizes", .{ .ints = &sizes } },
        .{ p ++ "ple.head_offsets", .{ .ints = &offsets } },
        .{ p ++ "ple.layer_multipliers", .{ .ints = &.{ 23703573157769, 20109073645365, 8052911324071 } } },
    };
    var kv: std.ArrayList(struct { []const u8, TestValue }) = .empty;
    defer kv.deinit(gpa);
    for (base) |e| {
        const v = for (change) |c| {
            if (std.mem.eql(u8, c[0], e[0])) break c[1];
        } else e[1];
        if (v) |x| try kv.append(gpa, .{ e[0], x });
    }
    const tables = [_]TestTensor{ .{ .name = "token_embd.weight", .dims = &.{32} }, .{ .name = "per_layer_token_embd.weight", .dims = &.{128} } };
    var tensors: std.ArrayList(TestTensor) = .empty;
    defer tensors.deinit(gpa);
    for (tables) |t| if (for (change) |c| {
        if (std.mem.eql(u8, c[0], t.name)) break false;
    } else true) try tensors.append(gpa, t);
    try tensors.appendSlice(gpa, extra);

    var b: std.ArrayList(u8) = .empty;
    defer b.deinit(gpa);
    const W = struct {
        fn int(list: *std.ArrayList(u8), comptime T: type, v: T) !void {
            var x: [@sizeOf(T)]u8 = undefined;
            std.mem.writeInt(T, &x, v, .little);
            try list.appendSlice(std.testing.allocator, &x);
        }
        fn str(list: *std.ArrayList(u8), s: []const u8) !void {
            try int(list, u64, s.len);
            try list.appendSlice(std.testing.allocator, s);
        }
    };
    try b.appendSlice(gpa, "GGUF");
    try W.int(&b, u32, 3);
    try W.int(&b, u64, tensors.items.len);
    try W.int(&b, u64, kv.items.len);
    // GGUF value types: 4 u32, 6 f32, 8 string, 9 array, 10 u64.
    for (kv.items) |e| {
        try W.str(&b, e[0]);
        switch (e[1]) {
            .int => |v| {
                try W.int(&b, u32, 4);
                try W.int(&b, u32, v);
            },
            .float => |v| {
                try W.int(&b, u32, 6);
                try W.int(&b, u32, @bitCast(v));
            },
            .string => |v| {
                try W.int(&b, u32, 8);
                try W.str(&b, v);
            },
            .ints => |v| {
                try W.int(&b, u32, 9);
                try W.int(&b, u32, 10);
                try W.int(&b, u64, v.len);
                for (v) |x| try W.int(&b, u64, x);
            },
        }
    }
    var at: u64 = 0;
    for (tensors.items) |t| {
        try W.str(&b, t.name);
        try W.int(&b, u32, @intCast(t.dims.len));
        for (t.dims) |d| try W.int(&b, u64, d);
        try W.int(&b, u32, @backingInt(t.ty));
        try W.int(&b, u64, at);
        if (t.ty == .f32) at += 4 * t.dims[0];
    }
    while (b.items.len % 32 != 0) try b.append(gpa, 0);
    try b.appendNTimes(gpa, 0, @intCast(at));

    var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(gpa) };
    errdefer f.deinit();
    // The file reads its bytes in place: keep them in its arena.
    try f.parse(try f.arena.allocator().dupe(u8, b.items), 0);
    return f;
}

fn expectCheck(want: anyerror!void, change: []const struct { []const u8, ?TestValue }, extra: []const TestTensor) !void {
    var f = try testModelFile(change, extra);
    defer f.deinit();
    if (want) |_| {
        _ = try check(&f);
    } else |e| try std.testing.expectError(e, check(&f));
}

test "a file this engine cannot run is refused before any GPU work, and one it can run passes" {
    try expectCheck({}, &.{}, &.{});
    try expectCheck(error.UnsupportedModel, &.{.{ "general.architecture", .{ .string = "qwen3moe" } }}, &.{});
    try expectCheck(error.UnsupportedModel, &.{.{ "general.architecture", null }}, &.{});
    // A type the kernels do not decode (39: MXFP4 in ggml).
    try expectCheck(error.UnsupportedModel, &.{}, &.{.{ .name = "blk.0.ffn_down_exps.weight", .dims = &.{ 512, 2048 }, .ty = @fromBackingInt(@intCast(39)) }});
    try expectCheck(error.MissingMetadata, &.{.{ "qwen4exp.expert_count", null }}, &.{});
    try expectCheck(error.MissingMetadata, &.{.{ "qwen4exp.ple.head_offsets", null }}, &.{});
    try expectCheck(error.UnsupportedModel, &.{.{ "qwen4exp.attention.key_length", .{ .int = 200 } }}, &.{});
    try expectCheck(error.UnsupportedModel, &.{.{ "qwen4exp.attention.compress_ratios", .{ .ints = &.{ 0, 4, 8 } } }}, &.{});
    try expectCheck(error.UnsupportedTokenizer, &.{.{ "tokenizer.ggml.model", .{ .string = "llama" } }}, &.{});
    try expectCheck(error.UnsupportedTokenizer, &.{.{ "tokenizer.ggml.pre", .{ .string = "qwen2" } }}, &.{});
    try expectCheck(error.MissingTensor, &.{.{ "per_layer_token_embd.weight", null }}, &.{});
    // The test's table has one row.
    try expectCheck(error.UnsupportedModel, &.{.{ "qwen4exp.ple.head_vocab_sizes", .{ .ints = &(@as([16]u64, @splat(2))) } }}, &.{});
    try expectCheck(error.UnsupportedModel, &.{.{ "qwen4exp.ple.head_offsets", .{ .ints = &(@as([16]u64, @splat(std.math.maxInt(i64)))) } }}, &.{});
    try expectCheck(error.BadMetadata, &.{.{ "qwen4exp.ple.head_vocab_sizes", .{ .ints = &(@as([16]u64, @splat(0))) } }}, &.{});
    // A pack without an MTP head is one this engine runs.
    try expectCheck({}, &.{ .{ "qwen4exp.nextn_predict_layers", null }, .{ "qwen4exp.block_count", .{ .int = 40 } } }, &.{});
    try expectCheck(error.UnsupportedModel, &.{.{ "qwen4exp.embedding_length_per_layer_input", .{ .int = 256 } }}, &.{});
}

test "a fault in the packed banks' trial leaves the banks, any other fault the matrix units" {
    const Fake = struct {
        banks: anyerror!?[]const u8 = null,
        rest: anyerror!?[]const u8 = null,
        runs: *usize,
        pub fn differ(f: @This(), banks: bool) !?[]const u8 {
            f.runs.* += 1;
            if (try f.rest) |what| return what;
            return if (banks) f.banks else null;
        }
    };
    var runs: usize = 0;
    const none = Model.unitsFault(Fake{ .runs = &runs }, true);
    try std.testing.expect(none.banks == null and none.units == null and runs == 1);
    const bank = Model.unitsFault(Fake{ .banks = "a packed down bank", .runs = &runs }, true);
    try std.testing.expectEqualStrings("a packed down bank", bank.banks.?);
    try std.testing.expect(bank.units == null);
    // A bank's kernel that does not compile or run is a fault of the banks too.
    const broken = Model.unitsFault(Fake{ .banks = error.KernelCompileFailed, .runs = &runs }, true);
    try std.testing.expectEqualStrings("KernelCompileFailed", broken.banks.?);
    try std.testing.expect(broken.units == null);
    for ([_]bool{ true, false }) |banks| {
        const units_off = Model.unitsFault(Fake{ .banks = "a packed down bank", .rest = "q8_0", .runs = &runs }, banks);
        try std.testing.expectEqualStrings("q8_0", units_off.units.?);
    }
    // Banks that do not run packed are not tried.
    const unpacked = Model.unitsFault(Fake{ .banks = "a packed down bank", .runs = &runs }, false);
    try std.testing.expect(unpacked.banks == null and unpacked.units == null);
}

test "a projection for the output head's first stage is taken whole and for its own pack, else refused" {
    const gpa = std.testing.allocator;
    const dim = 128;
    const vocab = 96;
    const own = "the start of the output head";
    const sizes = LowScreen.sizesOf(64, dim, vocab);
    const bytes = try gpa.alloc(u8, 16 + sizes[0] + sizes[1] + sizes[2]);
    defer gpa.free(bytes);
    @memset(bytes, 0);
    std.mem.writeInt(u32, bytes[0..4], LowScreen.magic, .little);
    std.mem.writeInt(u32, bytes[4..8], 64, .little);
    std.mem.writeInt(u32, bytes[8..12], std.hash.Crc32.hash(own), .little);
    try std.testing.expectEqual(@as(usize, 64), try LowScreen.dimsOf(bytes, dim, vocab, own));
    try std.testing.expectError(error.ScreenFileOfAnotherPack, LowScreen.dimsOf(bytes, dim, vocab, "another head"));
    for ([_]usize{ 0, 15, 16, bytes.len - 1 }) |n| try std.testing.expectError(error.BadScreenFile, LowScreen.dimsOf(bytes[0..n], dim, vocab, own));
    for ([_]u32{ 0, 63, 192, std.math.maxInt(u32) }) |dims| {
        std.mem.writeInt(u32, bytes[4..8], dims, .little);
        try std.testing.expectError(error.BadScreenFile, LowScreen.dimsOf(bytes, dim, vocab, own));
    }
    bytes[0] = 0;
    try std.testing.expectError(error.BadScreenFile, LowScreen.dimsOf(bytes, dim, vocab, own));
}

test "the whole memory fit reserves a chunk row what the scratch takes for it, and it is off unless asked for" {
    var f = try testModelFile(&.{}, &.{});
    defer f.deinit();
    var md: Model = undefined;
    md.hp = try check(&f);
    md.hp.vocab = 248320;
    md.file = f;
    md.ctx = default_ctx;
    md.table = f.tensors.get("per_layer_token_embd.weight").?;
    md.table.ty = .q8_0;
    md.embd = f.tensors.get("token_embd.weight").?;
    md.embd.ty = .q8_0;
    md.logit_rows = 256;
    const fixed = try md.scratchBytes(0);
    // The logits alone: 256 rows of a float an id.
    try std.testing.expect(fixed > 256 * 248320 * 4);
    const row = try md.scratchBytes(1) - fixed;
    try std.testing.expectEqual(fixed + 8192 * row, try md.scratchBytes(8192));
    try std.testing.expect(row <= scratch_row_bytes and row > scratch_row_bytes * 95 / 100);
    try std.testing.expectEqual(@as(usize, 585 << 10), Model.fitRowBytes());
}

test "the whole memory fit counts a longer context's scores: the scratch stays inside what is left" {
    if (!bench) return;
    var f = try testModelFile(&.{}, &.{});
    defer f.deinit();
    var md: Model = undefined;
    md.dev = .{};
    md.hp = try check(&f);
    md.hp.vocab = 248320;
    md.file = f;
    md.ctx = 8 * default_ctx;
    md.table = f.tensors.get("per_layer_token_embd.weight").?;
    md.embd = f.tensors.get("token_embd.weight").?;
    md.logit_rows = 256;
    md.slots = slots;
    md.gdn_lazy = true;
    md.gpu_chain = false;
    md.draft_seen = 0;
    const set = [_]Trial.Setting{.{ .name = "PERMALLOY_FIT_WHOLE", .value = "1" }};
    Trial.active = &set;
    defer Trial.active = null;
    // 4 GB for the rows, beside a conversation and what the scratch takes whatever its rows.
    const left = 4 << 30;
    const kept = State.bytes(&md) + try md.scratchBytes(0);
    try md.fitChunkRows(.{ .extra = md.free(.{}) - kept - left + try md.scratchBytes(0) });
    try std.testing.expect(md.chunk_rows > min_chunk_rows and md.chunk_rows < max_chunk_rows);
    try std.testing.expect(try md.scratchBytes(md.chunk_rows) - try md.scratchBytes(0) <= left);
}

test "PERMALLOY_MX=all packs the weights the GPU holds, not the tables read from the mapping" {
    const names = [_][]const u8{ "output.weight", "blk.0.attn_q.weight", "blk.40.attn_q.weight" };
    var f = try testModelFile(&.{ .{ "token_embd.weight", null }, .{ "per_layer_token_embd.weight", null } }, &.{
        .{ .name = "token_embd.weight", .dims = &.{ 32, 1 } },
        .{ .name = "per_layer_token_embd.weight", .dims = &.{ 128, 1 } },
        .{ .name = names[0], .dims = &.{ 32, 1 } },
        .{ .name = names[1], .dims = &.{ 32, 1 } },
        .{ .name = names[2], .dims = &.{ 32, 1 } },
    });
    defer f.deinit();
    var md: Model = undefined;
    md.gpa = std.testing.allocator;
    md.hp = try check(&f);
    md.file = f;
    md.banked = .empty;
    md.repacked = .empty;
    var windows: [names.len]Window = undefined;
    for (&windows, names) |*w, name| {
        const t = f.tensors.get(name).?;
        w.* = .{ .shard = t.shard, .start = @intCast(t.offset), .end = @intCast(t.offset + t.data.len), .buf = .{ .id = null } };
    }
    md.windows = &windows;
    var out: std.ArrayList(Weight) = .empty;
    defer out.deinit(md.gpa);
    try md.mxWeights("all", &out);
    try std.testing.expectEqual(names.len, out.items.len);
}
