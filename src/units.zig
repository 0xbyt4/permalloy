//! A trial of the matrix units before anything runs on them: one small product of each form in use against the plain
//! kernel's. How a simdgroup's lanes hold a matrix multiply's result is the hardware's affair, and the kernels are
//! written for the GPUs they were timed on. Another one could give wrong numbers without any error: then the process
//! goes on without the matrix units (`model.Model.load`).
const std = @import("std");
const kernels = @import("kernels.zig");
const metal = @import("gpu.zig");
const model = @import("model.zig");

const Arg = metal.Arg;
const Buf = metal.Buffer;

/// A weight of the file that runs packed: its first rows stand for it. `hc`: a hyper-connection's up projection
/// (kernels/mx_hc.metal), of `streams` streams.
pub const Weight = struct { ty: @import("quants.zig").GgmlType, k: usize, rows: usize, data: []const u8, hc: bool = false };

/// An MoE bank that runs packed (kernels/mx_bank.metal), of rows of `k` weights: the first rows of the gate and up banks,
/// or of the down bank alone, stand for its experts.
pub const Bank = struct { ty: @import("quants.zig").GgmlType, k: usize, data: []const u8, up: ?[]const u8 = null };
/// The experts of a bank's trial, the least that lets a token's 8 picks differ and tokens share some, and their rows.
const bank_experts = 11;
const bank_rows = 32;
const bank_picks = 8;

/// Activation rows: as many as a kernel takes at once.
const rows = kernels.MATVEC_MAX_ROWS;
/// The rows of the made weight, and those a chunk's kernel takes.
const made_rows = 64;
const hc_dim = 96;

/// Two runs of one product: `got_rows` rows of `n` outputs off the matrix units, `want_rows` of them off the plain one.
const Pair = struct { name: []const u8, got: Buf, want: Buf, got_rows: usize = rows, want_rows: usize = rows, n: usize };

const Trial = struct {
    gpa: std.mem.Allocator,
    dev: metal.Device,
    bufs: std.ArrayList(Buf) = .empty,
    pairs: std.ArrayList(Pair) = .empty,

    fn buffer(t: *Trial, len: usize) !Buf {
        const b = try t.dev.buffer(len);
        errdefer b.deinit();
        try t.bufs.append(t.gpa, b);
        return b;
    }

    fn deinit(t: *Trial) void {
        for (t.bufs.items) |b| b.deinit();
        t.bufs.deinit(t.gpa);
        t.pairs.deinit(t.gpa);
    }
};

/// The rows of `w` its trial takes: of the same layout as the whole weight's (`Kernels.mxGroup`).
pub fn taken(w: Weight) usize {
    if (w.hc) return hc_dim;
    return @min(w.rows, if (kernels.Kernels.mxGroup(w.ty, w.rows) == 32) @as(usize, 320) else 48);
}

/// The form whose numbers differ, or null. `coarse`: the output head's at 2 bits too. `k`: the trunk's width, that of
/// the weight made here for it and for the chunk family's kernel.
pub fn differs(gpa: std.mem.Allocator, ker: *kernels.Kernels, weights: []const Weight, banks: []const Bank, streams: usize, k: usize, coarse: bool) !?[]const u8 {
    var t = Trial{ .gpa = gpa, .dev = ker.dev };
    defer t.deinit();
    const pool = metal.Pool.open();
    defer pool.close();

    // Whole 128ths, the largest in every 64: 8 bits hold them, so the form at 2 bits has them exactly.
    var width = rows * @max(k, streams * hc_dim);
    for (weights) |w| width = @max(width, rows * w.k);
    for (banks) |b| width = @max(width, rows * (if (b.up == null) @as(usize, bank_picks) else 1) * b.k);
    const x = try t.buffer(width * 4);
    var seed = std.Random.DefaultPrng.init(17);
    const rng = seed.random();
    for (x.as(f32), 0..) |*v, i| v.* = @as(f32, @floatFromInt(if (i % 64 == 0) 127 else rng.intRangeAtMost(i32, -127, 127))) / 128;
    const halfs = try t.buffer(2 * made_rows * k * 2);
    for (halfs.as(f16), 0..) |*v, i| v.* = @floatCast(x.as(f32)[i % (rows * k)]);
    // Of the values that 2 bits have.
    const made = try t.buffer(made_rows * k * 4);
    const made_halfs = try t.buffer(made_rows * k * 2);
    for (made.as(f32), made_halfs.as(f16)) |*v, *h| {
        v.* = (@as(f32, @floatFromInt(rng.uintLessThan(u32, 4))) - 1.5) / 16;
        h.* = @floatCast(v.*);
    }
    const files = try gpa.alloc(Buf, weights.len);
    defer gpa.free(files);
    for (files, weights) |*b, w| {
        const from = w.data[0 .. taken(w) * (if (w.hc) streams else 1) * kernels.rowBytes(w.ty, w.k)];
        b.* = try t.buffer(from.len);
        @memcpy(b.bytes()[0..from.len], from);
    }

    const bank_files = try gpa.alloc([2]Buf, banks.len);
    defer gpa.free(bank_files);
    for (bank_files, banks) |*pair, b| {
        const len = bank_experts * bank_rows * kernels.rowBytes(b.ty, b.k);
        for (pair, [_][]const u8{ b.data, b.up orelse b.data }) |*to, from| {
            to.* = try t.buffer(len);
            @memcpy(to.bytes()[0..len], from[0..len]);
        }
    }
    const pick = try t.buffer(rows * bank_picks * 8);
    for (0..rows) |r| for (0..bank_picks) |i| {
        pick.as(u32)[2 * (r * bank_picks + i)] = @intCast((3 * r + i) % bank_experts);
        pick.as(f32)[2 * (r * bank_picks + i) + 1] = @as(f32, @floatFromInt(i + 1)) / 8;
    };

    // Once for the kernels, which then compile side by side, and once to run.
    ker.list();
    build(&t, ker, null, weights, files, banks, bank_files, pick, streams, k, coarse, x, halfs, made, made_halfs) catch |e| {
        ker.compileListed() catch {};
        return e;
    };
    try ker.compileListed();
    t.pairs.clearRetainingCapacity();
    const cmds = t.dev.commands();
    const built = build(&t, ker, cmds, weights, files, banks, bank_files, pick, streams, k, coarse, x, halfs, made, made_halfs);
    cmds.commit();
    try built;
    try cmds.wait();
    for (t.pairs.items) |p| if (!near(p.got.as(f32)[0 .. p.got_rows * p.n], p.want.as(f32)[0 .. p.want_rows * p.n])) return p.name;
    return null;
}

fn build(t: *Trial, ker: *kernels.Kernels, cmds: ?metal.Commands, weights: []const Weight, files: []const Buf, banks: []const Bank, bank_files: []const [2]Buf, pick: Buf, streams: usize, k: usize, coarse: bool, x: Buf, halfs: Buf, made: Buf, made_halfs: Buf) !void {
    const run = struct {
        fn one(c: ?metal.Commands, l: kernels.Launch, args: []const Arg) !void {
            if (c) |to| try to.launch(l, args);
        }
    }.one;
    for (weights, files) |w, file| {
        const n = taken(w);
        const packed_rows = if (w.hc) n * streams else n;
        const size = kernels.Kernels.packedBytes(w.ty, w.k, packed_rows);
        // The file's own rows where the layout is theirs: whole groups of them.
        const by_group = if (size == 0) n / 32 * 32 else n;
        if (by_group == 0) continue;
        const own = if (size == 0) file else try t.buffer(size);
        if (size != 0) try run(cmds, try ker.mxPack(w.ty, w.k, packed_rows), &.{ .of(file), .of(own) });
        const got = try t.buffer(rows * by_group * 4);
        const want = try t.buffer(rows * by_group * 4);
        if (w.hc) {
            try run(cmds, try ker.mxHc(w.ty, w.k, n, streams, rows, w.k), &.{ .of(own), .of(x), .of(x), .of(got) });
            try run(cmds, try ker.hcMix(w.ty, w.k, n, streams, rows, w.k), &.{ .of(file), .of(x), .of(x), .of(want) });
        } else {
            const mat = kernels.Mat{ .ty = w.ty, .k = w.k, .n = by_group, .m = rows };
            try run(cmds, try ker.mxMatvec(mat), &.{ .of(own), .of(x), .of(got) });
            try run(cmds, try ker.matvec(mat), &.{ .of(file), .of(x), .of(want) });
        }
        try t.pairs.append(t.gpa, .{ .name = @tagName(w.ty), .got = got, .want = want, .n = by_group });
    }

    for (banks, bank_files) |b, file| {
        const pair = b.up != null;
        const n = bank_experts * bank_rows;
        var own: [2]Buf = undefined;
        for (own[0 .. 1 + @as(usize, @intFromBool(pair))], file[0 .. 1 + @as(usize, @intFromBool(pair))]) |*to, from| {
            to.* = try t.buffer(kernels.Kernels.bankBytes(b.ty, b.k, n).?);
            try run(cmds, try ker.mxBankPack(b.ty, b.k, n), &.{ .of(from), .of(to.*) });
        }
        const mat = kernels.Mat{ .ty = b.ty, .k = b.k, .n = bank_rows, .m = rows, .picks = bank_picks, .own_rows = !pair, .pair = pair, .act = if (pair) .none else .weigh };
        const outs = rows * bank_picks;
        const got = try t.buffer(outs * bank_rows * 4);
        const want = try t.buffer(outs * bank_rows * 4);
        try run(cmds, try ker.mxBank(mat), &.{ .of(own[0]), .of(x), .of(got), if (pair) .of(own[1]) else .none, .of(pick) });
        try run(cmds, try ker.matvec(mat), &.{ .of(file[0]), .of(x), .of(want), if (pair) .of(file[1]) else .none, .of(pick) });
        try t.pairs.append(t.gpa, .{ .name = if (pair) "a packed gate and up bank" else "a packed down bank", .got = got, .want = want, .got_rows = outs, .want_rows = outs, .n = bank_rows });
    }

    const want = try t.buffer(rows * made_rows * 4);
    try run(cmds, try ker.matvec(.{ .ty = .f32, .k = k, .n = made_rows, .m = rows }), &.{ .of(made), .of(x), .of(want) });
    const ctl = try t.buffer(@sizeOf(model.Ctl));
    ctl.as(model.Ctl)[0].n = made_rows;
    const chunk = try t.buffer(2 * made_rows * made_rows * 4);
    var gemm = try ker.gemm(k, made_rows, .none, 1, 0, false, 1, 0);
    gemm.groups[1] = 1;
    try run(cmds, gemm, &.{ .of(halfs), .of(made_halfs), .of(chunk), .none, .of(ctl) });
    try t.pairs.append(t.gpa, .{ .name = "a chunk's product", .got = chunk, .want = want, .got_rows = made_rows, .n = made_rows });
    if (!coarse) return;
    const bits = try t.buffer(kernels.Kernels.coarseBytes(k, made_rows));
    const ints = try t.buffer(kernels.Kernels.coarseXBytes(k));
    const got = try t.buffer(rows * made_rows * 4);
    const most = try t.buffer(rows * made_rows / 32 * 4);
    try run(cmds, try ker.coarsePack(k, made_rows), &.{ .of(made), .of(bits) });
    try run(cmds, try ker.coarseX(k, rows), &.{ .of(x), .of(ints) });
    try run(cmds, try ker.coarseMatvec(k, made_rows, rows, made_rows, false), &.{ .of(bits), .of(ints), .of(got), .of(most) });
    try t.pairs.append(t.gpa, .{ .name = "2 bits", .got = got, .want = want, .n = made_rows });
}

/// Whether `got`, rows that repeat those of `want`, is `want` but for the rounding of another order of sums.
fn near(got: []const f32, want: []const f32) bool {
    var largest: f32 = 0;
    for (want) |v| largest = @max(largest, @abs(v));
    if (!(largest > 0) or !std.math.isFinite(largest)) return false;
    for (got, 0..) |v, i| if (!(@abs(v - want[i % want.len]) <= largest * 1e-3)) return false;
    return true;
}

test "a product is near another but for rounding: not with two outputs changed over, a value that is not a number, or nothing at all" {
    const want = [_]f32{ 1, -2, 3, 0.5 };
    try std.testing.expect(near(&.{ 1.001, -2, 3, 0.5, 1, -2.001, 3, 0.5 }, &want));
    try std.testing.expect(!near(&.{ -2, 1, 3, 0.5 }, &want));
    try std.testing.expect(!near(&.{ 1, -2, 3, std.math.nan(f32) }, &want));
    try std.testing.expect(!near(&.{ 0, 0, 0, 0 }, &.{ 0, 0, 0, 0 }));
}
