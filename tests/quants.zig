//! Every ggml type through every shape kernel against the CPU reference, on the ggml-checked fixtures
//! and (PERMALLOY_TEST_GGUF=<first shard>) on rows sampled from a real pack through the no-copy mapping.
//! Run with `./build.sh kernels`.
const std = @import("std");
const permalloy = @import("permalloy");
const quants = permalloy.quants;
const metal = permalloy.metal;
const kernels = permalloy.kernels;
const GgmlType = quants.GgmlType;
const gpa = std.testing.allocator;

const quantized = [_]GgmlType{ .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs, .iq1_s, .iq1_m };
const floats = [_]GgmlType{ .f32, .f16, .bf16 };
/// The engine's own type: no ggml output to hold it to, any bytes with a scale of a fair size are a block of it.
const own_types = [_]GgmlType{ .i4, .i4s };
const all_types = quantized ++ floats ++ own_types;

/// A fixture is N raw blocks followed by ggml's own f32 dequant of them.
fn fixture(comptime ty: GgmlType) struct { blocks: []const u8, want: []const u8 } {
    const data = @embedFile("fixtures/" ++ @tagName(ty) ++ ".bin");
    const n = data.len / (ty.blockBytes() + 4 * ty.blockElems());
    return .{ .blocks = data[0 .. n * ty.blockBytes()], .want = data[n * ty.blockBytes() ..] };
}

test "CPU reference matches ggml for every quantized type" {
    inline for (quantized) |ty| {
        const fx = fixture(ty);
        const got = try gpa.alloc(f32, fx.want.len / 4);
        defer gpa.free(got);
        try quants.dequantize(ty, fx.blocks, got);
        for (got, 0..) |g, i| {
            const w: f32 = @bitCast(std.mem.readInt(u32, fx.want[4 * i ..][0..4], .little));
            try std.testing.expectApproxEqRel(w, g, 1e-5); // ggml's C build may fuse a*b-c
        }
    }
}

const Gpu = struct {
    arena: std.heap.ArenaAllocator,
    dev: metal.Device,
    ks: kernels.Kernels,

    fn init() !*Gpu {
        const g = try gpa.create(Gpu);
        g.arena = std.heap.ArenaAllocator.init(gpa);
        g.dev = try metal.Device.init();
        g.ks = try kernels.Kernels.init(g.arena.allocator(), g.dev);
        return g;
    }

    fn deinit(g: *Gpu) void {
        g.arena.deinit();
        gpa.destroy(g);
    }

    /// Runs one launch over `bufs` (bound in order, at `offsets`) and waits.
    fn run(g: *Gpu, l: kernels.Launch, bufs: []const metal.Buffer, offsets: []const usize) !void {
        const c = g.dev.commands();
        var args: [31]metal.Arg = undefined;
        for (bufs, offsets, args[0..bufs.len]) |b, off, *arg| arg.* = .{ .buf = .{ b, off } };
        const encoded = c.launch(l, args[0..bufs.len]);
        c.commit();
        try encoded;
        try c.wait();
    }
};

/// `rows` rows of `k` weights of `ty`: the fixture's blocks cycled from a per-row phase (floats: random values).
/// `ref` receives the CPU reference.
fn makeWeight(comptime ty: GgmlType, rng: std.Random, k: usize, rows: usize, bytes: []u8, ref: []f32) !void {
    const bb = ty.blockBytes();
    if (ty == .i4 or ty == .i4s) {
        const blocks = rows * k / ty.blockElems();
        rng.bytes(bytes[0 .. blocks * bb]);
        for (0..blocks) |b| std.mem.writeInt(u16, bytes[b * bb ..][0..2], @bitCast(@as(f16, @floatCast(rng.float(f32) - 0.5))), .little);
    } else if (comptime ty.isQuantized()) {
        const fx = fixture(ty);
        const n_fx = fx.blocks.len / bb;
        for (0..rows * k / ty.blockElems()) |b| {
            const src = rng.uintLessThan(usize, n_fx);
            @memcpy(bytes[b * bb ..][0..bb], fx.blocks[src * bb ..][0..bb]);
        }
    } else for (0..rows * k) |i| {
        const v = rng.float(f32) - 0.5;
        switch (ty) {
            .f32 => std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(v), .little),
            .f16 => std.mem.writeInt(u16, bytes[2 * i ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
            .bf16 => std.mem.writeInt(u16, bytes[2 * i ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little),
            else => unreachable,
        }
    }
    try quants.dequantize(ty, bytes[0 .. rows * k / ty.blockElems() * bb], ref);
}

test "GPU dequant equals the CPU reference for every type" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(3);
    inline for (all_types) |ty| {
        const n = 4096;
        const w = try g.dev.buffer(n / ty.blockElems() * ty.blockBytes());
        defer w.deinit();
        const ref = try gpa.alloc(f32, n);
        defer gpa.free(ref);
        try makeWeight(ty, prng.random(), n, 1, w.bytes(), ref);
        const o = try g.dev.buffer(n * 4);
        defer o.deinit();
        try g.run(try g.ks.dequant(ty, n), &.{ w, o }, &.{ 0, 0 });
        for (o.as(f32)[0..n], ref, 0..) |got, want, i| {
            if (!std.math.approxEqRel(f32, want, got, 1e-5)) {
                std.debug.print("{s}[{d}]: gpu {d} cpu {d}\n", .{ @tagName(ty), i, got, want });
                return error.TestUnexpectedResult;
            }
        }
    }
}

/// Makes the scale of a block of `ty`, and its minimum where it has one, a subnormal half of the same sign: the exponent
/// goes, and the top bit of the fraction is set, so it is 3.1e-5 to 6.1e-5.
fn shrinkScale(ty: GgmlType, block: []u8) void {
    // iq1_m has the four digits of its scale at the top of four words: the exponent is in the last two.
    if (ty == .iq1_m) {
        block[53] = block[53] & 0x3f | 0x20;
        block[55] &= 0x8f;
        return;
    }
    const at: usize = switch (ty) {
        .q2_k => 80,
        .q3_k => 108,
        .q6_k => 208,
        else => 0,
    };
    const halfs: usize = switch (ty) {
        .q4_1, .q5_1, .q2_k, .q4_k, .q5_k => 2,
        else => 1,
    };
    for (0..halfs) |i| {
        const h = block[at + 2 * i ..][0..2];
        std.mem.writeInt(u16, h, std.mem.readInt(u16, h, .little) & 0x83ff | 0x200, .little);
    }
}

test "scales that are subnormal halfs keep their value: dequant, dequant to halfs and the matvec of every quantized type" {
    // Nearly every Q6_K and IQ4_XS block of the measured pack has such a scale, no fixture has. A GPU that takes them for
    // zeros would pass the tests above and give wrong logits.
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(29);
    const k = 2048;
    const n = 64;
    inline for (quantized) |ty| {
        const bb = comptime ty.blockBytes();
        const blocks = n * k / ty.blockElems();
        const w = try g.dev.buffer(blocks * bb);
        defer w.deinit();
        const ref = try gpa.alloc(f32, n * k);
        defer gpa.free(ref);
        try makeWeight(ty, prng.random(), k, n, w.bytes(), ref);
        for (0..blocks) |b| shrinkScale(ty, w.bytes()[b * bb ..][0..bb]);
        try quants.dequantize(ty, w.bytes()[0 .. blocks * bb], ref);
        var most: f32 = 0;
        for (ref) |v| most = @max(most, @abs(v));
        // Large enough for a scale read as zero to show, small enough for no block to have kept its own.
        try std.testing.expect(most > 2e-4 and most < 0.3);
        const o = try g.dev.buffer(n * k * 4);
        defer o.deinit();
        try g.run(try g.ks.dequant(ty, n * k), &.{ w, o }, &.{ 0, 0 });
        for (o.as(f32)[0 .. n * k], ref) |got, want| if (@abs(want - got) > 1e-5 * most) {
            std.debug.print("{s}: gpu {d} cpu {d}\n", .{ @tagName(ty), got, want });
            return error.TestUnexpectedResult;
        };
        // The output's own subnormal halfs are not what is tested: they may come as zeros.
        try g.run(try g.ks.dequantHalf(ty, n * k), &.{ w, o }, &.{ 0, 0 });
        for (o.as(f16)[0 .. n * k], ref) |got, want| if (@abs(want - got) > 1e-3 * @abs(want) + 6.2e-5) {
            std.debug.print("{s} as halfs: gpu {d} cpu {d}\n", .{ @tagName(ty), got, want });
            return error.TestUnexpectedResult;
        };
        for ([_]usize{ 1, 2, 5, 8 }) |m| try checkMatvec(g, ty, k, n, m, w, 0, ref, prng.random());
    }
}

test "halfs decoded once into their own buffer equal a forward's decode into the shared scratch, bit for bit: every type, a weight at an offset" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    inline for (all_types) |ty| {
        const n = 4096;
        const bytes = n / ty.blockElems() * ty.blockBytes();
        // The weight sits past another tensor in its shard, as the model's do.
        const off = 2 * ty.blockBytes() * 64;
        const w = try g.dev.buffer(off + bytes);
        defer w.deinit();
        const ref = try gpa.alloc(f32, n);
        defer gpa.free(ref);
        try makeWeight(ty, prng.random(), n, 1, w.bytes()[off..], ref);
        // The scratch is the widest weight's size and holds the last weight decoded into it.
        const scratch = try g.dev.buffer(4 * n * 2);
        defer scratch.deinit();
        for (scratch.as(u16)) |*v| v.* = 0x7bff;
        const own = try g.dev.buffer(n * 2);
        defer own.deinit();
        const l = try g.ks.dequantHalf(ty, n);
        try g.run(l, &.{ w, scratch }, &.{ off, 0 });
        try g.run(l, &.{ w, own }, &.{ off, 0 });
        try std.testing.expectEqualSlices(u16, scratch.as(u16)[0..n], own.as(u16)[0..n]);
    }
}

/// out = x w^T on the GPU against a CPU dot product over `ref`, to 1e-5 of the sum of magnitudes.
fn checkMatvec(g: *Gpu, ty: GgmlType, k: usize, n: usize, m: usize, w: metal.Buffer, w_off: usize, ref: []const f32, rng: std.Random) !void {
    const x = try g.dev.buffer(m * k * 4);
    defer x.deinit();
    const xv = x.as(f32)[0 .. m * k];
    for (xv) |*v| v.* = rng.float(f32) - 0.5;
    const o = try g.dev.buffer(m * n * 4);
    defer o.deinit();
    try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m }), &.{ w, x, o }, &.{ w_off, 0, 0 });
    const got = o.as(f32);
    for (0..m) |mi| for (0..n) |r| {
        var want: f64 = 0;
        var scale: f64 = 0;
        for (xv[mi * k ..][0..k], ref[r * k ..][0..k]) |a, b| {
            want += @as(f64, a) * b;
            scale += @abs(@as(f64, a) * b);
        }
        if (@abs(want - got[mi * n + r]) > 1e-5 * scale + 1e-30) {
            std.debug.print("{s} k={d} n={d} m={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), k, n, m, mi, r, got[mi * n + r], want });
            return error.TestUnexpectedResult;
        }
    };
}

/// out = silu(x w[0]^T) * (x w[1]^T), a SwiGLU's two weights in one matvec, against the CPU's: each factor to 1e-5
/// of its sum of magnitudes.
fn checkPair(g: *Gpu, ty: GgmlType, k: usize, n: usize, m: usize, w: [2]metal.Buffer, ref: [2][]const f32, rng: std.Random) !void {
    const x = try g.dev.buffer(m * k * 4);
    defer x.deinit();
    const xv = x.as(f32)[0 .. m * k];
    for (xv) |*v| v.* = rng.float(f32) - 0.5;
    const o = try g.dev.buffer(m * n * 4);
    defer o.deinit();
    try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m, .pair = true }), &.{ w[0], x, o, w[1] }, &.{ 0, 0, 0, 0 });
    const got = o.as(f32);
    for (0..m) |mi| for (0..n) |r| {
        var sum = [2]f64{ 0, 0 };
        var scale = [2]f64{ 0, 0 };
        for (0..2) |half| for (xv[mi * k ..][0..k], ref[half][r * k ..][0..k]) |a, b| {
            sum[half] += @as(f64, a) * b;
            scale[half] += @abs(@as(f64, a) * b);
        };
        const want = silu(sum[0]) * sum[1];
        // silu's slope stays under 1.1.
        if (@abs(want - got[mi * n + r]) > 1e-5 * (1.1 * scale[0] * @abs(sum[1]) + scale[1] * @abs(silu(sum[0]))) + 1e-30) {
            std.debug.print("{s} pair k={d} n={d} m={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), k, n, m, mi, r, got[mi * n + r], want });
            return error.TestUnexpectedResult;
        }
    };
}

test "matvec equals a CPU dot product: every type, 1-8 activation rows, striped and column-major, ragged row counts, a SwiGLU's pair" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    // [k, n]: 4100 rows keeps 8 weight rows a simdgroup at one activation row and is ragged against every packing;
    // 2048 weights is 64 units of 32 (the column-major walk at 1-2 rows), 1280 a ragged 40.
    const shapes = [_][2]usize{ .{ 512, 4100 }, .{ 2048, 37 }, .{ 1280, 600 } };
    inline for (all_types) |ty| {
        for (shapes) |shape| {
            const k = shape[0];
            const n = shape[1];
            const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| try checkMatvec(g, ty, k, n, m, w, 0, ref, rng);
            const up = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer up.deinit();
            const up_ref = try gpa.alloc(f32, k * n);
            defer gpa.free(up_ref);
            try makeWeight(ty, rng, k, n, up.bytes(), up_ref);
            for ([_]usize{ 1, 3, 8 }) |m| try checkPair(g, ty, k, n, m, .{ w, up }, .{ ref, up_ref }, rng);
        }
    }
}

test "matvec reads the staged IQ grids as halfs without changing a weight: every entry of each grid equals the dequant kernel's, bit for bit" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(29);
    const rng = prng.random();
    const k = 512;
    const n = 64;
    const m = 8;
    // Random blocks, 8192 lookups at 4 weights an entry (4096 at 8): several of each entry of the largest grid.
    inline for ([_]GgmlType{ .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s }) |ty| {
        const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
        defer w.deinit();
        const bytes = w.bytes()[0 .. kernels.rowBytes(ty, k) * n];
        rng.bytes(bytes);
        var at: usize = 0;
        while (at < bytes.len) : (at += ty.blockBytes()) std.mem.writeInt(u16, bytes[at..][0..2], @bitCast(@as(f16, 0.0371)), .little);
        const want = try g.dev.buffer(k * n * 4);
        defer want.deinit();
        try g.run(try g.ks.dequant(ty, k * n), &.{ w, want }, &.{ 0, 0 });
        const x = try g.dev.buffer(m * k * 4);
        defer x.deinit();
        const o = try g.dev.buffer(m * n * 4);
        defer o.deinit();
        // An activation row of one 1 among zeros leaves that weight of each row.
        var first: usize = 0;
        while (first < k) : (first += m) {
            const xv = x.as(f32)[0 .. m * k];
            @memset(xv, 0);
            for (0..m) |mi| xv[mi * k + first + mi] = 1;
            try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m }), &.{ w, x, o }, &.{ 0, 0, 0 });
            for (0..m) |mi| for (0..n) |r| {
                const got = o.as(f32)[mi * n + r];
                const ref = want.as(f32)[r * k + first + mi];
                if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(ref))) {
                    std.debug.print("{s} row {d} weight {d}: matvec {d} dequant {d}\n", .{ @tagName(ty), r, first + mi, got, ref });
                    return error.TestUnexpectedResult;
                }
            };
        }
    }
}

test "qgemm equals a CPU dot product: every type, ragged rows and outputs, each activation" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    // [k, n, rows]: outputs ragged against the tile's 64 (the hyper-connections' 260), rows against its 32.
    const shapes = [_][3]usize{ .{ 512, 260, 45 }, .{ 2048, 128, 7 }, .{ 256, 64, 64 } };
    inline for (all_types) |ty| {
        for (shapes) |shape| {
            const k = shape[0];
            const n = shape[1];
            const rows = shape[2];
            const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            const a = try g.dev.buffer(rows * k * 2);
            defer a.deinit();
            const av = a.as(f16)[0 .. rows * k];
            for (av) |*v| v.* = @floatCast((rng.float(f32) - 0.5) / 4);
            const aux = try g.dev.buffer(rows * n * 4);
            defer aux.deinit();
            for (aux.as(f32)[0 .. rows * n]) |*v| v.* = rng.float(f32) * 4 - 2;
            const ctl = try g.dev.buffer(16);
            defer ctl.deinit();
            ctl.as(u32)[1] = @intCast(rows);
            const o = try g.dev.buffer(rows * n * 4);
            defer o.deinit();
            const hc = 4;
            const low = n / 2;
            for ([_]kernels.Act{ .none, .hc, .swiglu }, [_]usize{ kernels.QGEMM_ROWS, kernels.QGEMM_ROWS / 2, kernels.QGEMM_ROWS }) |act, tr| {
                var l = try g.ks.qgemm(ty, k, n, act, hc, low, false, 1, tr);
                l.groups[1] = (rows + tr - 1) / tr;
                try g.run(l, &.{ a, w, o, aux, ctl }, &.{ 0, 0, 0, 0, 0 });
                const got = o.as(f32);
                for (0..rows) |m| for (0..n) |r| {
                    var sum: f64 = 0;
                    var scale: f64 = 0;
                    for (av[m * k ..][0..k], ref[r * k ..][0..k]) |x, y| {
                        sum += @as(f64, x) * y;
                        scale += @abs(@as(f64, x) * y);
                    }
                    const gate: f64 = aux.as(f32)[m * n + r];
                    // The weights pass through halfs: 11 bits.
                    const tol = 1e-3 * scale + 1e-6;
                    const want, const slack = switch (act) {
                        .hc => if (r < low) .{ silu(sum / hc), tol / hc * 1.1 } else .{ 2 / (1 + @exp(-sum / hc)), tol / hc / 2 },
                        .swiglu => .{ sum * silu(gate), tol * @abs(silu(gate)) },
                        else => .{ sum, tol },
                    };
                    if (@abs(want - got[m * n + r]) > slack) {
                        std.debug.print("{s} qgemm {s} k={d} n={d} rows={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), @tagName(act), k, n, rows, m, r, got[m * n + r], want });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    }
}

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

test "the expert gather equals a CPU dot product: every type, ragged runs, each output" {
    try expertGather(kernels.MOE_TILE_ROWS);
    try expertGather(kernels.MOE_SIMD_TILE_ROWS);
    try expertGather(kernels.MOE_SMALL_TILE_ROWS);
    // PERMALLOY_MOE_SMALL_TILE's other value.
    try expertGather(16);
    // PERMALLOY_MOE_LONG_TILE's.
    try expertGather(2 * kernels.MOE_TILE_ROWS);
}

fn expertGather(comptime tr: usize) !void {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(13);
    const rng = prng.random();
    const experts = 5;
    const k = 256;
    const n = 128;
    // Pairs of each expert: none, a few, tiles and a rest, a whole tile; and fewer than a tile in all.
    const cases = [_][experts]usize{ .{ 0, 3, 2 * tr + 5, tr, 37 }, .{ 5, 0, 9, 0, 1 } };
    inline for (all_types) |ty| {
        const bank = kernels.rowBytes(ty, k) * n * experts;
        const banks = [2]metal.Buffer{ try g.dev.buffer(bank), try g.dev.buffer(bank) };
        defer for (banks) |b| b.deinit();
        var refs: [2][]f32 = undefined;
        for (&refs, banks) |*ref, b| {
            ref.* = try gpa.alloc(f32, experts * n * k);
            try makeWeight(ty, rng, k, experts * n, b.bytes(), ref.*);
        }
        defer for (refs) |ref| gpa.free(ref);
        // The same banks as the matrix units' kernel of the row family leaves them.
        const packs = g.ks.banks(ty, k, n, 8);
        const mx = if (packs) [2]metal.Buffer{ try g.dev.buffer(kernels.Kernels.bankBytes(ty, k, n * experts).?), try g.dev.buffer(kernels.Kernels.bankBytes(ty, k, n * experts).?) } else banks;
        defer if (packs) for (mx) |b| b.deinit();
        if (packs) for (banks, mx) |b, to| try g.run(try g.ks.mxBankPack(ty, k, n * experts), &.{ b, to }, &.{ 0, 0 });
        for (cases) |counts| {
            var total: usize = 0;
            for (counts) |c| total += c;
            const x = try g.dev.buffer(@max(total, tr) * k * 2);
            defer x.deinit();
            const xv = x.as(f16)[0 .. total * k];
            // Small: the paired output, a product of two sums, has to fit a half.
            for (xv) |*v| v.* = @floatCast((rng.float(f32) - 0.5) / 16);
            // Sorted place i holds pair order[i]; the picks are by pair.
            const order = try g.dev.buffer(total * 4);
            defer order.deinit();
            const pick = try g.dev.buffer(total * 8);
            defer pick.deinit();
            const runs = try g.dev.buffer(2 * (experts + 1) * 4);
            defer runs.deinit();
            const ord = order.as(u32)[0..total];
            for (ord, 0..) |*o, i| o.* = @intCast(i);
            rng.shuffle(u32, ord);
            const expert_of = try gpa.alloc(usize, total);
            defer gpa.free(expert_of);
            const weights = try gpa.alloc(f32, total);
            defer gpa.free(weights);
            var place: usize = 0;
            var tile: usize = 0;
            for (counts, 0..) |c, e| {
                runs.as(i32)[e] = @intCast(place);
                runs.as(i32)[experts + 1 + e] = @intCast(tile);
                for (place..place + c) |i| {
                    expert_of[i] = e;
                    weights[i] = rng.float(f32) + 0.5;
                    pick.as(u32)[2 * ord[i]] = @intCast(e);
                    pick.as(f32)[2 * ord[i] + 1] = weights[i];
                }
                place += c;
                tile += (c + tr - 1) / tr;
            }
            runs.as(i32)[experts] = @intCast(total);
            runs.as(i32)[2 * experts + 1] = @intCast(tile);
            const out = try g.dev.buffer(total * n * 4);
            defer out.deinit();
            // The dots of place i with both banks, and the sums of their magnitudes: halfs carry 11 bits.
            const dots = try gpa.alloc([2][2]f64, total * n);
            defer gpa.free(dots);
            for (0..total) |i| for (0..n) |r| for (refs, 0..) |ref, b| {
                var sum: f64 = 0;
                var scale: f64 = 0;
                for (xv[i * k ..][0..k], ref[(expert_of[i] * n + r) * k ..][0..k]) |a, w| {
                    sum += @as(f64, a) * w;
                    scale += @abs(@as(f64, a) * w);
                }
                dots[i * n + r][b] = .{ sum, scale };
            };
            const Mode = enum { sums, own, paired };
            const By = enum { file, packed_bank, packed_runs };
            for ([_]By{ .file, .packed_bank, .packed_runs }) |by| for ([_]Mode{ .sums, .own, .paired }) |mode| {
                if (by != .file and !packs) continue;
                if (by == .packed_runs and (mode == .sums or tr % 16 != 0 or tr > kernels.MOE_TILE_ROWS)) continue;
                const from = if (by == .file) banks else mx;
                @memset(out.bytes(), 0xFF);
                var l = if (by == .packed_runs) try g.ks.mxBankRuns(ty, k, n, experts, mode == .paired, tr) else try g.ks.moeGather(ty, k, n, experts, switch (mode) {
                    .sums => .none,
                    .own => .weigh,
                    .paired => .swiglu,
                }, mode == .paired, tr, by == .packed_bank);
                // A tile past the last returns.
                l.groups[1] = tile + 1;
                try g.run(l, &.{ x, from[0], out, from[1], pick, order, runs }, &.{ 0, 0, 0, 0, 0, 0, 0 });
                for (0..total) |i| for (0..n) |r| {
                    const d = dots[i * n + r];
                    const got: f64, const want: f64, const tol: f64 = switch (mode) {
                        .sums => .{ out.as(f32)[i * n + r], d[0][0], 1e-3 * d[0][1] },
                        .own => .{ out.as(f16)[ord[i] * n + r], d[0][0], 1e-3 * (d[0][1] + @abs(d[0][0])) },
                        .paired => .{ out.as(f16)[i * n + r], silu(d[0][0]) * d[1][0] * weights[i], 4e-3 * (d[0][1] + 1) * (d[1][1] + 1) },
                    };
                    if (!(@abs(want - got) <= tol + 1e-6)) {
                        std.debug.print("{s} {s} {s} runs {any}: place {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), @tagName(by), @tagName(mode), counts, i, r, got, want });
                        return error.TestUnexpectedResult;
                    }
                };
            };
        }
    }
}

test "a bank that reads an expert once for the tokens that picked it leaves the bank's own outputs, bit for bit: every type, 2-8 tokens, shared and lone picks, the SwiGLU's pair and the weighted down" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    const picks = 8;
    if (!g.ks.shares(2, picks)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(17);
    const rng = prng.random();
    // The pair over a token's row (64 units: the column-major walk where a pick is alone), the weighted down over
    // a pick's own row (16 units, two rows a simdgroup's half), and a ragged 40 units. Few experts: the tokens share
    // them; more: some picks are alone. Rows ragged against a simdgroup's.
    const Case = struct { k: usize, n: usize, experts: usize, pair: bool, own: bool };
    const cases = [_]Case{
        .{ .k = 2048, .n = 70, .experts = 11, .pair = true, .own = false },
        .{ .k = 512, .n = 133, .experts = 30, .pair = false, .own = true },
        .{ .k = 1280, .n = 37, .experts = 16, .pair = false, .own = false },
    };
    inline for (all_types) |ty| {
        for (cases) |c| {
            const bank = kernels.rowBytes(ty, c.k) * c.n * c.experts;
            const banks = [2]metal.Buffer{ try g.dev.buffer(bank), try g.dev.buffer(bank) };
            defer for (banks) |b| b.deinit();
            var refs: [2][]f32 = undefined;
            for (&refs, banks) |*ref, b| {
                ref.* = try gpa.alloc(f32, c.experts * c.n * c.k);
                try makeWeight(ty, rng, c.k, c.experts * c.n, b.bytes(), ref.*);
            }
            defer for (refs) |ref| gpa.free(ref);
            for ([_]usize{ 2, 5, 8 }) |m| {
                const per: usize = if (c.own) picks else 1;
                const x = try g.dev.buffer(m * per * c.k * 4);
                defer x.deinit();
                const xv = x.as(f32)[0 .. m * per * c.k];
                for (xv) |*v| v.* = rng.float(f32) - 0.5;
                const pick = try g.dev.buffer(m * picks * 8);
                defer pick.deinit();
                var ids: [32]u32 = undefined;
                for (0..m) |t| {
                    for (ids[0..c.experts], 0..) |*e, i| e.* = @intCast(i);
                    rng.shuffle(u32, ids[0..c.experts]);
                    for (0..picks) |i| {
                        pick.as(u32)[2 * (t * picks + i)] = ids[i];
                        pick.as(f32)[2 * (t * picks + i) + 1] = rng.float(f32) + 0.5;
                    }
                }
                const outs = [2]metal.Buffer{ try g.dev.buffer(m * picks * c.n * 4), try g.dev.buffer(m * picks * c.n * 4) };
                defer for (outs) |o| o.deinit();
                for (outs, [_]bool{ false, true }) |o, share| {
                    @memset(o.bytes(), 0xFF);
                    const mat = kernels.Mat{ .ty = ty, .k = c.k, .n = c.n, .m = m, .picks = picks, .own_rows = c.own, .pair = c.pair, .act = if (c.own) .weigh else .none, .share = share };
                    // Buffer 3 is the pair's other half; alone, a bank does not read it.
                    try g.run(try g.ks.matvec(mat), &.{ banks[0], x, o, banks[1], pick }, &.{ 0, 0, 0, 0, 0 });
                }
                const each = outs[0].as(u32)[0 .. m * picks * c.n];
                const once = outs[1].as(u32)[0 .. m * picks * c.n];
                for (each, once, 0..) |a, b, i| if (a != b) {
                    std.debug.print("{s} k={d} n={d} m={d}: pick {d} out {d}: each {d} once {d}\n", .{ @tagName(ty), c.k, c.n, m, i / c.n, i % c.n, @as(f32, @bitCast(a)), @as(f32, @bitCast(b)) });
                    return error.TestUnexpectedResult;
                };
                // And the CPU's, as `checkPair` bounds it.
                for (0..m * picks) |z| for (0..c.n) |r| {
                    const e = pick.as(u32)[2 * z];
                    var sum = [2]f64{ 0, 0 };
                    var scale = [2]f64{ 0, 0 };
                    for (0..2) |half| for (xv[(if (c.own) z else z / picks) * c.k ..][0..c.k], refs[half][(e * c.n + r) * c.k ..][0..c.k]) |a, b| {
                        sum[half] += @as(f64, a) * b;
                        scale[half] += @abs(@as(f64, a) * b);
                    };
                    const weight: f64 = pick.as(f32)[2 * z + 1];
                    const want = if (c.pair) silu(sum[0]) * sum[1] else if (c.own) sum[0] * weight else sum[0];
                    const tol = if (c.pair) 1.1 * scale[0] * @abs(sum[1]) + scale[1] * @abs(silu(sum[0])) else if (c.own) scale[0] * weight else scale[0];
                    const got: f32 = @bitCast(once[z * c.n + r]);
                    if (!(@abs(want - got) <= 1e-5 * tol + 1e-30)) {
                        std.debug.print("{s} k={d} n={d} m={d}: pick {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), c.k, c.n, m, z, r, got, want });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    }
}

test "a packed bank equals the CPU's products: every packed type, 1-8 tokens, shared and lone picks, the SwiGLU's pair and the weighted down, by the matrix units and by the lanes" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    const picks = 8;
    if (!g.ks.banks(.iq3_s, 512, 32, picks)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(29);
    const rng = prng.random();
    const Case = struct { k: usize, n: usize, experts: usize, pair: bool };
    const cases = [_]Case{ .{ .k = 2048, .n = 64, .experts = 11, .pair = true }, .{ .k = 512, .n = 160, .experts = 30, .pair = false } };
    inline for (.{ GgmlType.iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s }) |ty| for (cases) |c| {
        const size = kernels.rowBytes(ty, c.k) * c.n * c.experts;
        var mx: [2]metal.Buffer = undefined;
        var refs: [2][]f32 = undefined;
        for (&mx, &refs) |*b, *ref| {
            const file = try g.dev.buffer(size);
            defer file.deinit();
            ref.* = try gpa.alloc(f32, c.experts * c.n * c.k);
            try makeWeight(ty, rng, c.k, c.experts * c.n, file.bytes(), ref.*);
            b.* = try g.dev.buffer(kernels.Kernels.bankBytes(ty, c.k, c.experts * c.n).?);
            try g.run(try g.ks.mxBankPack(ty, c.k, c.experts * c.n), &.{ file, b.* }, &.{ 0, 0 });
        }
        defer for (mx, refs) |b, ref| {
            b.deinit();
            gpa.free(ref);
        };
        for ([_]usize{ 1, 2, 5, 8 }) |m| {
            const rows = if (c.pair) m else m * picks;
            const x = try g.dev.buffer(rows * c.k * 4);
            defer x.deinit();
            const xv = x.as(f32)[0 .. rows * c.k];
            for (xv) |*v| v.* = rng.float(f32) - 0.5;
            const pick = try g.dev.buffer(m * picks * 8);
            defer pick.deinit();
            var ids: [32]u32 = undefined;
            for (0..m) |t| {
                for (ids[0..c.experts], 0..) |*e, i| e.* = @intCast(i);
                rng.shuffle(u32, ids[0..c.experts]);
                for (0..picks) |i| {
                    pick.as(u32)[2 * (t * picks + i)] = ids[i];
                    pick.as(f32)[2 * (t * picks + i) + 1] = rng.float(f32) + 0.5;
                }
            }
            const out = try g.dev.buffer(m * picks * c.n * 4);
            defer out.deinit();
            for ([_]kernels.Kernels.BankBy{ .matrix, .lanes }) |by| {
                @memset(out.bytes(), 0xFF);
                try g.run(try g.ks.mxBankBy(.{ .ty = ty, .k = c.k, .n = c.n, .m = m, .picks = picks, .own_rows = !c.pair, .pair = c.pair, .act = if (c.pair) .none else .weigh }, by), &.{ mx[0], x, out, mx[1], pick }, &.{ 0, 0, 0, 0, 0 });
                for (0..m * picks) |z| for (0..c.n) |r| {
                    const e = pick.as(u32)[2 * z];
                    var sum = [2]f64{ 0, 0 };
                    var scale = [2]f64{ 0, 0 };
                    for (0..2) |half| for (xv[(if (c.pair) z / picks else z) * c.k ..][0..c.k], refs[half][(e * c.n + r) * c.k ..][0..c.k]) |a, b| {
                        sum[half] += @as(f64, a) * b;
                        scale[half] += @abs(@as(f64, a) * b);
                    };
                    const weight: f64 = pick.as(f32)[2 * z + 1];
                    const want = if (c.pair) silu(sum[0]) * sum[1] else sum[0] * weight;
                    const tol = if (c.pair) 1.1 * scale[0] * @abs(sum[1]) + scale[1] * @abs(silu(sum[0])) else scale[0] * weight;
                    const got = out.as(f32)[z * c.n + r];
                    // The matrix units take an activation as two halfs: 2^-22 of it at most is lost, less than the sums' rounding.
                    if (!(@abs(want - got) <= 2e-6 * tol + 1e-30)) {
                        std.debug.print("{s} k={d} n={d} m={d}: pick {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), c.k, c.n, m, z, r, got, want });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    };
}

test "a packed bank gives a row the same bits in a forward of 1 to 8 rows, as the exact profile runs it" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    const picks = 8;
    if (!g.ks.banks(.iq3_s, 512, 32, picks)) return error.SkipZigTest;
    try std.testing.expect(!permalloy.model.fast());
    var prng = std.Random.DefaultPrng.init(31);
    const rng = prng.random();
    const experts = 13;
    const Case = struct { k: usize, n: usize, pair: bool };
    const cases = [_]Case{ .{ .k = 2048, .n = 64, .pair = true }, .{ .k = 512, .n = 160, .pair = false } };
    inline for (.{ GgmlType.iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s }) |ty| for (cases) |c| {
        var mx: [2]metal.Buffer = undefined;
        for (&mx) |*b| {
            const file = try g.dev.buffer(kernels.rowBytes(ty, c.k) * c.n * experts);
            defer file.deinit();
            const ref = try gpa.alloc(f32, experts * c.n * c.k);
            defer gpa.free(ref);
            try makeWeight(ty, rng, c.k, experts * c.n, file.bytes(), ref);
            b.* = try g.dev.buffer(kernels.Kernels.bankBytes(ty, c.k, experts * c.n).?);
            try g.run(try g.ks.mxBankPack(ty, c.k, experts * c.n), &.{ file, b.* }, &.{ 0, 0 });
        }
        defer for (mx) |b| b.deinit();
        const x = try g.dev.buffer(8 * picks * c.k * 4);
        defer x.deinit();
        for (x.as(f32)) |*v| v.* = rng.floatNorm(f32);
        const pick = try g.dev.buffer(8 * picks * 8);
        defer pick.deinit();
        for (0..8) |t| for (0..picks) |i| {
            pick.as(u32)[2 * (t * picks + i)] = @intCast((5 * t + i) % experts);
            pick.as(f32)[2 * (t * picks + i) + 1] = rng.float(f32) + 0.5;
        };
        const size = picks * c.n * 4;
        const out = try g.dev.buffer(8 * size);
        defer out.deinit();
        const whole = try gpa.alloc(u8, 8 * size);
        defer gpa.free(whole);
        const row_x = (if (c.pair) @as(usize, 1) else picks) * c.k * 4;
        // All 8 rows first, then the same rows some at a time.
        for ([_]usize{ 8, 1, 2, 3, 5, 7 }) |m| {
            var at: usize = 0;
            while (at + m <= 8) : (at += m) {
                @memset(out.bytes(), 0xFF);
                try g.run(try g.ks.mxBank(.{ .ty = ty, .k = c.k, .n = c.n, .m = m, .picks = picks, .own_rows = !c.pair, .pair = c.pair, .act = if (c.pair) .none else .weigh }), &.{ mx[0], x, out, mx[1], pick }, &.{ 0, at * row_x, 0, 0, at * picks * 8 });
                if (m == 8) @memcpy(whole, out.bytes()[0..whole.len]) else try std.testing.expectEqualSlices(u8, whole[at * size ..][0 .. m * size], out.bytes()[0 .. m * size]);
            }
        }
    };
}

test "a bank's weight rows a simdgroup leave its outputs, bit for bit: every type, 1-8 tokens, the weighted down and the SwiGLU's pair" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(23);
    const rng = prng.random();
    const picks = 8;
    const experts = 12;
    // The down bank's shape (16 units a row: two rows a simdgroup's half) and the pair's (64 units), rows ragged.
    const Case = struct { k: usize, n: usize, pair: bool };
    const cases = [_]Case{ .{ .k = 512, .n = 133, .pair = false }, .{ .k = 2048, .n = 70, .pair = true } };
    inline for (all_types) |ty| {
        for (cases) |c| {
            const bank = kernels.rowBytes(ty, c.k) * c.n * experts;
            const banks = [2]metal.Buffer{ try g.dev.buffer(bank), try g.dev.buffer(bank) };
            defer for (banks) |b| b.deinit();
            const ref = try gpa.alloc(f32, experts * c.n * c.k);
            defer gpa.free(ref);
            for (banks) |b| try makeWeight(ty, rng, c.k, experts * c.n, b.bytes(), ref);
            for ([_]usize{ 1, 2, 5, 8 }) |m| {
                const rows = if (c.pair) m else m * picks;
                const x = try g.dev.buffer(rows * c.k * 4);
                defer x.deinit();
                for (x.as(f32)[0 .. rows * c.k]) |*v| v.* = rng.float(f32) - 0.5;
                const pick = try g.dev.buffer(m * picks * 8);
                defer pick.deinit();
                for (0..m * picks) |z| {
                    pick.as(u32)[2 * z] = rng.uintLessThan(u32, experts);
                    pick.as(f32)[2 * z + 1] = rng.float(f32) + 0.5;
                }
                const len = m * picks * c.n;
                var first: ?[]u32 = null;
                defer if (first) |f| gpa.free(f);
                for ([_]usize{ 2, 4, 8 }) |rpt| {
                    const o = try g.dev.buffer(len * 4);
                    defer o.deinit();
                    @memset(o.bytes(), 0xFF);
                    const mat = kernels.Mat{ .ty = ty, .k = c.k, .n = c.n, .m = m, .picks = picks, .own_rows = !c.pair, .pair = c.pair, .act = if (c.pair) .none else .weigh, .rpt = rpt };
                    try g.run(try g.ks.matvec(mat), &.{ banks[0], x, o, banks[1], pick }, &.{ 0, 0, 0, 0, 0 });
                    const got = o.as(u32)[0..len];
                    if (first) |f| {
                        for (f, got, 0..) |a, b, i| if (a != b) {
                            std.debug.print("{s} k={d} n={d} m={d} rpt {d}: pick {d} out {d}: {d} against {d}\n", .{ @tagName(ty), c.k, c.n, m, rpt, i / c.n, i % c.n, @as(f32, @bitCast(b)), @as(f32, @bitCast(a)) });
                            return error.TestUnexpectedResult;
                        };
                    } else first = try gpa.dupe(u32, got);
                }
            }
        }
    }
}

test "a matvec over listed rows leaves the plain matvec's outputs for those rows, bit for bit: every type, 1 and 3 activation rows" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(19);
    const rng = prng.random();
    // Both row counts past where a row's weights split over simdgroups, as the head's shortlist and the output are.
    const n = 2500;
    const listed = 1100;
    inline for (all_types) |ty| {
        for ([_]usize{ 2048, 512 }) |k| {
            const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            const list = try g.dev.buffer(listed * 4);
            defer list.deinit();
            for (list.as(u32)[0..listed]) |*row| row.* = rng.uintLessThan(u32, n);
            for ([_]usize{ 1, 3 }) |m| {
                const x = try g.dev.buffer(m * k * 4);
                defer x.deinit();
                for (x.as(f32)[0 .. m * k]) |*v| v.* = rng.float(f32) - 0.5;
                const plain = try g.dev.buffer(m * n * 4);
                defer plain.deinit();
                const some = try g.dev.buffer(m * listed * 4);
                defer some.deinit();
                try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m }), &.{ w, x, plain }, &.{ 0, 0, 0 });
                // Buffers 3 to 5 are other kernels' of the family; the list is the sixth.
                try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = listed, .m = m, .list = true }), &.{ w, x, some, x, x, x, list }, &.{ 0, 0, 0, 0, 0, 0, 0 });
                for (0..m) |mi| for (list.as(u32)[0..listed], 0..) |row, j| {
                    const want = plain.as(u32)[mi * n + row];
                    const got = some.as(u32)[mi * listed + j];
                    if (want != got) {
                        std.debug.print("{s} k={d} m={d}: row {d} listed {d} (weight row {d}): plain {d} listed {d}\n", .{ @tagName(ty), k, m, mi, j, row, @as(f32, @bitCast(want)), @as(f32, @bitCast(got)) });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    }
}

test "a matvec over a short list, whose rows split their weights over simdgroups, equals the plain matvec's outputs for those rows: every type" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(23);
    const rng = prng.random();
    const n = 2500;
    const k = 2048;
    inline for (all_types) |ty| {
        const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
        defer w.deinit();
        const ref = try gpa.alloc(f32, k * n);
        defer gpa.free(ref);
        try makeWeight(ty, rng, k, n, w.bytes(), ref);
        const x = try g.dev.buffer(k * 4);
        defer x.deinit();
        for (x.as(f32)[0..k]) |*v| v.* = rng.float(f32) - 0.5;
        const plain = try g.dev.buffer(n * 4);
        defer plain.deinit();
        try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n }), &.{ w, x, plain }, &.{ 0, 0, 0 });
        for ([_]usize{ 24, 64, 256 }) |listed| {
            // A count ahead of the ids, as kernels/draft_screen.metal leaves them.
            const list = try g.dev.buffer((1 + listed) * 4);
            defer list.deinit();
            for (list.as(u32)[1..][0..listed]) |*row| row.* = rng.uintLessThan(u32, n);
            const some = try g.dev.buffer(listed * 4);
            defer some.deinit();
            try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = listed, .list = true }), &.{ w, x, some, x, x, x, list }, &.{ 0, 0, 0, 0, 0, 0, 4 });
            for (list.as(u32)[1..][0..listed], some.as(f32)[0..listed], 0..) |row, got, j| {
                const want = plain.as(f32)[row];
                if (@abs(want - got) > 1e-3 * @max(1, @abs(want))) {
                    std.debug.print("{s} {d} listed: place {d} (row {d}): plain {d} listed {d}\n", .{ @tagName(ty), listed, j, row, want, got });
                    return error.TestUnexpectedResult;
                }
            }
        }
    }
}

test "gemm and its split-K equal a CPU dot product of the same halfs: ragged rows and outputs, float and half outputs, the SwiGLU's second half" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    if (!g.dev.matrixUnits()) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(29);
    const rng = prng.random();
    const ctl = try g.dev.buffer(@sizeOf(permalloy.model.Ctl));
    defer ctl.deinit();
    // More rows than the tile of either K takes (`kernels.gemmRows`).
    const most = 135;
    for ([_]usize{ 2048, 4096 }) |k| {
        const a = try g.dev.buffer(most * k * 2);
        defer a.deinit();
        const av = a.as(f16)[0 .. most * k];
        for (av) |*v| v.* = @floatCast(rng.float(f32) - 0.5);
        // The hyper-connections' 260 outputs (a half-wide tile) and a weight's 512; split-K's shapes as a short chunk
        // takes them (model.zig: K 2048, at most 512 outputs, four slices).
        for ([_]usize{ 260, 512 }) |n| {
            const b = try g.dev.buffer(n * k * 2);
            defer b.deinit();
            const bv = b.as(f16)[0 .. n * k];
            for (bv) |*v| v.* = @floatCast(rng.float(f32) - 0.5);
            const gate = try g.dev.buffer(most * n * 4);
            defer gate.deinit();
            for (gate.as(f32)[0 .. most * n]) |*v| v.* = (rng.float(f32) - 0.5) * 4;
            const out = try g.dev.buffer(most * n * 4);
            defer out.deinit();
            const part = try g.dev.buffer(4 * most * n * 4);
            defer part.deinit();
            for ([_]usize{ 1, 7, 64, 70, most }) |rows| {
                ctl.as(permalloy.model.Ctl)[0].n = @intCast(rows);
                const Way = struct { act: kernels.Act, half: bool, split: bool, block: usize = 0 };
                const ways = [_]Way{ .{ .act = .none, .half = false, .split = false, .block = 2 }, .{ .act = .swiglu, .half = true, .split = false, .block = 8 }, .{ .act = .none, .half = false, .split = false }, .{ .act = .none, .half = true, .split = false }, .{ .act = .swiglu, .half = false, .split = false }, .{ .act = .none, .half = false, .split = true }, .{ .act = .swiglu, .half = true, .split = true } };
                for (ways) |way| {
                    if (way.split and n % 4 != 0) continue;
                    @memset(out.bytes()[0 .. most * n * 4], 0xff);
                    if (way.split) {
                        var l = try g.ks.gemmSplitK(k, n, 32, 32, 2, 4, 1);
                        l.groups[1] = (rows + 31) / 32;
                        try g.run(l, &.{ a, b, part, part, ctl }, &.{ 0, 0, 0, 0, 0 });
                        var r = try g.ks.gemmReduce(n, 4, way.act, 0, 0, way.half, 1);
                        r.groups[1] = rows;
                        try g.run(r, &.{ part, out, gate, ctl }, &.{ 0, 0, 0, 0 });
                    } else {
                        var l = try g.ks.gemm(k, n, way.act, 0, 0, way.half, 1, way.block);
                        l.groups[1] = (rows + kernels.gemmRows(k) - 1) / kernels.gemmRows(k);
                        try g.run(l, &.{ a, b, out, gate, ctl }, &.{ 0, 0, 0, 0, 0 });
                    }
                    for (0..rows) |m| for (0..n) |c| {
                        var sum: f64 = 0;
                        var scale: f64 = 0;
                        for (av[m * k ..][0..k], bv[c * k ..][0..k]) |x, w| {
                            sum += @as(f64, x) * @as(f64, w);
                            scale += @abs(@as(f64, x) * @as(f64, w));
                        }
                        var want = sum;
                        var tol = 1e-5 * scale;
                        if (way.act == .swiglu) {
                            const gv: f64 = gate.as(f32)[m * n + c];
                            want *= silu(gv);
                            tol *= @abs(silu(gv));
                        }
                        const got: f64 = if (way.half) out.as(f16)[m * n + c] else out.as(f32)[m * n + c];
                        // A half's rounding: relative, and below 6e-5, where halfs are 2^-24 apart, half of that.
                        if (way.half) tol += @abs(want) * 1e-3 + 0x1p-25;
                        if (!(@abs(want - got) <= tol + 1e-30)) {
                            std.debug.print("gemm n={d} rows={d} {s} half={} split={} block={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ n, rows, @tagName(way.act), way.half, way.split, way.block, m, c, got, want });
                            return error.TestUnexpectedResult;
                        }
                    };
                }
            }
        }
    }
}

test "hc_mix equals the CPU's mean over the streams of sigmoid(a . up) times the normed stream: every type, 1-8 rows" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(31);
    const rng = prng.random();
    // The model's low rank and stream count; a narrower DIM keeps it short. The low-rank rows sit XS apart, as the
    // down projection's 260 outputs leave them.
    const low = 256;
    const hc = 4;
    const dim = 512;
    const xs = 260;
    inline for (all_types) |ty| {
        const w = try g.dev.buffer(kernels.rowBytes(ty, low) * hc * dim);
        defer w.deinit();
        const ref = try gpa.alloc(f32, low * hc * dim);
        defer gpa.free(ref);
        try makeWeight(ty, rng, low, hc * dim, w.bytes(), ref);
        const has_mx = g.ks.packs(ty, low);
        const pw = if (has_mx) try mxPacked(g, ty, low, hc * dim, w) else w;
        defer if (pw.key() != w.key()) pw.deinit();
        for ([_]usize{ 1, 2, 3, 5, 8 }) |m| for ([_]bool{ false, true }) |mx| {
            if (mx and !has_mx) continue;
            const a = try g.dev.buffer(m * xs * 4);
            defer a.deinit();
            for (a.as(f32)[0 .. m * xs]) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
            const hn = try g.dev.buffer(m * hc * dim * 4);
            defer hn.deinit();
            for (hn.as(f32)[0 .. m * hc * dim]) |*v| v.* = rng.float(f32) - 0.5;
            const out = try g.dev.buffer(m * dim * 4);
            defer out.deinit();
            @memset(out.bytes()[0 .. m * dim * 4], 0xff);
            if (mx) try g.run(try g.ks.mxHc(ty, low, dim, hc, m, xs), &.{ pw, a, hn, out }, &.{ 0, 0, 0, 0 }) else try g.run(try g.ks.hcMix(ty, low, dim, hc, m, xs), &.{ w, a, hn, out }, &.{ 0, 0, 0, 0 });
            for (0..m) |mi| for (0..dim) |i| {
                var want: f64 = 0;
                var tol: f64 = 0;
                for (0..hc) |st| {
                    var dot: f64 = 0;
                    var scale: f64 = 0;
                    for (a.as(f32)[mi * xs ..][0..low], ref[(st * dim + i) * low ..][0..low]) |x, wv| {
                        dot += @as(f64, x) * wv;
                        scale += @abs(@as(f64, x) * wv);
                    }
                    const h: f64 = hn.as(f32)[mi * hc * dim + st * dim + i];
                    const sig = 1 / (1 + @exp(-dot));
                    want += sig * h / hc;
                    // sigmoid's slope is at most 1/4.
                    tol += (1e-5 * scale / 4 + 1e-6) * @abs(h) / hc;
                }
                const got: f64 = out.as(f32)[mi * dim + i];
                if (!(@abs(want - got) <= tol)) {
                    std.debug.print("hc_mix {s} m={d} mx {}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), m, mx, mi, i, got, want });
                    return error.TestUnexpectedResult;
                }
            };
        };
    }
}

/// A forward's control block with `n` rows from position `pos`.
fn control(g: *Gpu, pos: u32, n: u32) !metal.Buffer {
    const ctl = try g.dev.buffer(@sizeOf(permalloy.model.Ctl));
    const c = &ctl.as(permalloy.model.Ctl)[0];
    c.pos = pos;
    c.n = n;
    return ctl;
}

test "attn_decode and attn_combine equal the CPU's gated softmax attention: dense and QSA-picked keys, ragged key counts, 2-8 splits" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(37);
    const rng = prng.random();
    // The model's heads; a small BUDGET so that a short history already goes past it and attends picked blocks.
    const heads = 16;
    const kv = 2;
    const hd = 256;
    const ratio = 4;
    const budget = 64;
    const picks = budget / ratio;
    const kvs = kv * hd;
    const most_keys = 300;
    const rows = 3;
    const kc = try g.dev.buffer(most_keys * kvs * 2);
    defer kc.deinit();
    const vc = try g.dev.buffer(most_keys * kvs * 2);
    defer vc.deinit();
    for (kc.as(f16)[0 .. most_keys * kvs], vc.as(f16)[0 .. most_keys * kvs]) |*k, *v| {
        k.* = @floatCast(rng.float(f32) * 2 - 1);
        v.* = @floatCast(rng.float(f32) * 2 - 1);
    }
    const q = try g.dev.buffer(rows * heads * hd * 4);
    defer q.deinit();
    for (q.as(f32)[0 .. rows * heads * hd]) |*v| v.* = (rng.float(f32) - 0.5) * 4;
    const qg = try g.dev.buffer(rows * heads * 2 * hd * 4);
    defer qg.deinit();
    for (qg.as(f32)[0 .. rows * heads * 2 * hd]) |*v| v.* = rng.float(f32) * 4 - 2;
    const sel = try g.dev.buffer(rows * picks * 4);
    defer sel.deinit();
    const out = try g.dev.buffer(rows * heads * hd * 4);
    defer out.deinit();
    const weights = try gpa.alloc(f64, most_keys);
    defer gpa.free(weights);
    // Positions: a few keys (fewer than a split's step), around the budget's edge, and past it.
    for ([_]u32{ 0, 5, 61, 62, 63, 64, 200, 290 }) |pos| for ([_]usize{ 2, 8 }) |splits| {
        const ctl = try control(g, pos, rows);
        defer ctl.deinit();
        // Each row's picked blocks: distinct, in any order, of the whole blocks it sees.
        for (0..rows) |m| {
            const blocks = (pos + m + 1) / ratio;
            var ids: [most_keys / ratio]u32 = undefined;
            for (ids[0..blocks], 0..) |*b, i| b.* = @intCast(i);
            rng.shuffle(u32, ids[0..blocks]);
            for (0..picks) |i| sel.as(u32)[m * picks + i] = if (i < blocks) ids[i] else 0;
        }
        const macros = [_]kernels.Macro{
            .{ .name = "HEADS", .value = heads },   .{ .name = "KV", .value = kv },         .{ .name = "HD", .value = hd },
            .{ .name = "KVS", .value = kvs },       .{ .name = "BUDGET", .value = budget }, .{ .name = "RATIO", .value = ratio },
            .{ .name = "SPLITS", .value = @intCast(splits) },
        };
        const part = try g.dev.buffer(rows * heads * splits * (hd + 4) * 4);
        defer part.deinit();
        @memset(out.bytes()[0 .. rows * heads * hd * 4], 0xff);
        const dec = kernels.Launch{ .pipeline = try g.ks.get("attn_decode", &macros), .groups = .{ kv, rows, splits }, .group = .{ 32, heads / kv, 1 } };
        try g.run(dec, &.{ q, kc, vc, part, ctl, sel }, &.{ 0, 0, 0, 0, 0, 0 });
        const comb = kernels.Launch{ .pipeline = try g.ks.get("attn_combine", &macros), .groups = .{ heads, rows, 1 }, .group = .{ hd / 4, 1, 1 } };
        try g.run(comb, &.{ part, qg, out, ctl }, &.{ 0, 0, 0, 0 });
        for (0..rows) |m| for (0..heads) |h| {
            // The keys row m sees, as model.h's `visible` lists them.
            const seen: usize = pos + m + 1;
            const blocks = seen / ratio;
            const picked: usize = @min(blocks, picks);
            const count = picked * ratio + seen - blocks * ratio;
            const kvh = h / (heads / kv);
            var top: f64 = -std.math.inf(f64);
            for (0..count) |i| {
                const t = if (picked == blocks) i else if (i < picked * ratio) sel.as(u32)[m * picks + i / ratio] * ratio + i % ratio else blocks * ratio + i - picked * ratio;
                var d: f64 = 0;
                for (0..hd) |j| d += @as(f64, q.as(f32)[(m * heads + h) * hd + j]) * @as(f64, kc.as(f16)[t * kvs + kvh * hd + j]);
                weights[i] = d / @sqrt(@as(f64, hd));
                top = @max(top, weights[i]);
            }
            var total: f64 = 0;
            for (weights[0..count]) |*w| {
                w.* = @exp(w.* - top);
                total += w.*;
            }
            for (0..hd) |j| {
                var v: f64 = 0;
                for (0..count) |i| {
                    const t = if (picked == blocks) i else if (i < picked * ratio) sel.as(u32)[m * picks + i / ratio] * ratio + i % ratio else blocks * ratio + i - picked * ratio;
                    v += weights[i] / total * @as(f64, vc.as(f16)[t * kvs + kvh * hd + j]);
                }
                const gate: f64 = qg.as(f32)[((m * heads + h) * 2 + 1) * hd + j];
                const want = v / (1 + @exp(-gate));
                const got: f64 = out.as(f32)[(m * heads + h) * hd + j];
                if (!(@abs(want - got) <= 2e-5)) {
                    std.debug.print("attention pos={d} splits={d}: row {d} head {d} dim {d}: gpu {d} cpu {d}\n", .{ pos, splits, m, h, j, got, want });
                    return error.TestUnexpectedResult;
                }
            }
        };
    };
}

test "moe_route picks the largest logits, the lower index on a tie, with their softmax among themselves and the shared gate: both kernels' paths" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(41);
    const rng = prng.random();
    const dim = 2048;
    const rows = 5;
    // The model's 256 experts and 8 picks (the simdgroup path), and the general one's ranks over parts.
    const Case = struct { n: usize, picks: usize, parts: usize };
    for ([_]Case{ .{ .n = 256, .picks = 8, .parts = 1 }, .{ .n = 128, .picks = 4, .parts = 2 }, .{ .n = 256, .picks = 10, .parts = 1 } }) |c| {
        const logits = try g.dev.buffer(rows * c.n * 4);
        defer logits.deinit();
        const lv = logits.as(f32)[0 .. rows * c.n];
        // Few distinct values, so that ties fall inside the picks and on their edge.
        for (lv, 0..) |*v, i| v.* = if (i / c.n < 2) @floatFromInt(rng.uintLessThan(u32, 12)) else rng.float(f32) * 8 - 4;
        const x = try g.dev.buffer(rows * dim * 4);
        defer x.deinit();
        for (x.as(f32)[0 .. rows * dim]) |*v| v.* = rng.float(f32) - 0.5;
        const wg = try g.dev.buffer(dim * 4);
        defer wg.deinit();
        for (wg.as(f32)[0..dim]) |*v| v.* = (rng.float(f32) - 0.5) * 0.1;
        const pick = try g.dev.buffer(rows * c.picks * 8);
        defer pick.deinit();
        const gate = try g.dev.buffer(rows * 4);
        defer gate.deinit();
        const macros = [_]kernels.Macro{
            .{ .name = "N", .value = @intCast(c.n) },       .{ .name = "PICKS", .value = @intCast(c.picks) }, .{ .name = "DIM", .value = dim },
            .{ .name = "PARTS", .value = @intCast(c.parts) }, .{ .name = "PICK_MIN", .value = 0 },            .{ .name = "PICK_NORM", .value = 0 },
        };
        const l = kernels.Launch{ .pipeline = try g.ks.get("moe_route", &macros), .groups = .{ rows, 1, 1 }, .group = .{ c.n * c.parts, 1, 1 } };
        try g.run(l, &.{ logits, pick, x, wg, gate }, &.{ 0, 0, 0, 0, 0 });
        for (0..rows) |m| {
            const row = lv[m * c.n ..][0..c.n];
            var order: [256]u32 = undefined;
            for (order[0..c.n], 0..) |*o, i| o.* = @intCast(i);
            std.mem.sort(u32, order[0..c.n], row, struct {
                fn before(r: []const f32, a: u32, b: u32) bool {
                    return r[a] > r[b] or (r[a] == r[b] and a < b);
                }
            }.before);
            var total: f64 = 0;
            for (order[0..c.picks]) |e| total += @exp(@as(f64, row[e]) - row[order[0]]);
            for (order[0..c.picks], 0..) |e, i| {
                const got_id = pick.as(u32)[2 * (m * c.picks + i)];
                const got_w: f64 = pick.as(f32)[2 * (m * c.picks + i) + 1];
                const want_w = @exp(@as(f64, row[e]) - row[order[0]]) / total;
                if (got_id != e or !(@abs(got_w - want_w) <= 1e-6)) {
                    std.debug.print("moe_route n={d} picks={d} parts={d}: row {d} pick {d}: gpu {d} {d} cpu {d} {d}\n", .{ c.n, c.picks, c.parts, m, i, got_id, got_w, e, want_w });
                    return error.TestUnexpectedResult;
                }
            }
            var d: f64 = 0;
            var scale: f64 = 0;
            for (x.as(f32)[m * dim ..][0..dim], wg.as(f32)[0..dim]) |a, b| {
                d += @as(f64, a) * b;
                scale += @abs(@as(f64, a) * b);
            }
            const want_g = 1 / (1 + @exp(-d));
            if (!(@abs(want_g - gate.as(f32)[m]) <= 1e-5 * scale + 1e-6)) {
                std.debug.print("moe_route shared gate row {d}: gpu {d} cpu {d}\n", .{ m, gate.as(f32)[m], want_g });
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "hc adds a block's output into every stream by its injection weight and RMS-norms the streams, as the CPU does: the MoE sum, float and half norms" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(43);
    const rng = prng.random();
    const dim = 2048;
    const hc = 4;
    const low = 256;
    const xs = low + hc;
    const picks = 8;
    const rows = 3;
    const h0 = try gpa.alloc(f32, rows * hc * dim);
    defer gpa.free(h0);
    for (h0) |*v| v.* = rng.float(f32) * 2 - 1;
    const h = try g.dev.buffer(rows * hc * dim * 4);
    defer h.deinit();
    const y = try g.dev.buffer(rows * picks * dim * 4);
    defer y.deinit();
    const yv = y.as(f32)[0 .. rows * picks * dim];
    for (yv) |*v| v.* = rng.float(f32) - 0.5;
    const lowb = try g.dev.buffer(rows * xs * 4);
    defer lowb.deinit();
    for (lowb.as(f32)[0 .. rows * xs]) |*v| v.* = rng.float(f32) * 2 - 1;
    const w = try g.dev.buffer(hc * dim * 4);
    defer w.deinit();
    for (w.as(f32)[0 .. hc * dim]) |*v| v.* = rng.float(f32) + 0.5;
    const hn = try g.dev.buffer(rows * hc * dim * 4);
    defer hn.deinit();
    const shared = try g.dev.buffer(rows * dim * 4);
    defer shared.deinit();
    for (shared.as(f32)[0 .. rows * dim]) |*v| v.* = rng.float(f32) - 0.5;
    const sgate = try g.dev.buffer(rows * 4);
    defer sgate.deinit();
    for (sgate.as(f32)[0..rows]) |*v| v.* = rng.float(f32);
    const Way = struct { add: bool, norm: bool, moe: bool, half: bool, threads: usize };
    const ways = [_]Way{
        .{ .add = true, .norm = false, .moe = false, .half = false, .threads = 512 },
        .{ .add = false, .norm = true, .moe = false, .half = false, .threads = 512 },
        .{ .add = true, .norm = true, .moe = false, .half = false, .threads = 512 },
        .{ .add = true, .norm = true, .moe = true, .half = false, .threads = 512 },
        .{ .add = true, .norm = true, .moe = false, .half = true, .threads = 128 },
    };
    const want_h = try gpa.alloc(f64, dim);
    defer gpa.free(want_h);
    for (ways) |way| {
        @memcpy(h.as(f32)[0 .. rows * hc * dim], h0);
        @memset(hn.bytes()[0 .. rows * hc * dim * 4], 0xff);
        const macros = [_]kernels.Macro{
            .{ .name = "DIM", .value = dim },                     .{ .name = "HC", .value = hc },                       .{ .name = "ADD", .value = @intFromBool(way.add) },
            .{ .name = "NORM", .value = @intFromBool(way.norm) }, .{ .name = "XS", .value = xs },                       .{ .name = "LOW", .value = low },
            .{ .name = "HALF", .value = @intFromBool(way.half) }, .{ .name = "THREADS", .value = @intCast(way.threads) }, .{ .name = "MOE", .value = @intFromBool(way.moe) },
            .{ .name = "PICKS", .value = picks },
        };
        const l = kernels.Launch{ .pipeline = try g.ks.get("hc", &macros), .groups = .{ hc, rows, 1 }, .group = .{ way.threads, 1, 1 } };
        try g.run(l, &.{ h, y, lowb, w, hn, shared, sgate }, &.{ 0, 0, 0, 0, 0, 0, 0 });
        for (0..rows) |m| for (0..hc) |st| {
            const inj: f64 = lowb.as(f32)[m * xs + low + st];
            var sq: f64 = 0;
            for (0..dim, want_h) |i, *wh| {
                var add: f64 = 0;
                if (way.moe) {
                    add = @as(f64, sgate.as(f32)[m]) * shared.as(f32)[m * dim + i];
                    for (0..picks) |e| add += yv[(m * picks + e) * dim + i];
                } else if (way.add) add = yv[m * dim + i];
                wh.* = @as(f64, h0[(m * hc + st) * dim + i]) + (if (way.add) add * inj else 0);
                sq += wh.* * wh.*;
                const got: f64 = h.as(f32)[(m * hc + st) * dim + i];
                if (!(@abs(got - wh.*) <= 1e-6 * (1 + @abs(wh.*)))) {
                    std.debug.print("hc {}: row {d} stream {d} at {d}: h gpu {d} cpu {d}\n", .{ way, m, st, i, got, wh.* });
                    return error.TestUnexpectedResult;
                }
            }
            if (!way.norm) continue;
            const scale = 1 / @sqrt(sq / dim + 1e-6);
            for (0..dim, want_h) |i, wh| {
                const want = wh * scale * w.as(f32)[st * dim + i];
                const at = (m * hc + st) * dim + i;
                const got: f64 = if (way.half) hn.as(f16)[at] else hn.as(f32)[at];
                const tol: f64 = if (way.half) 1e-3 * @abs(want) + 1e-6 else 1e-5 * (1 + @abs(want));
                if (!(@abs(got - want) <= tol)) {
                    std.debug.print("hc {}: row {d} stream {d} at {d}: hn gpu {d} cpu {d}\n", .{ way, m, st, i, got, want });
                    return error.TestUnexpectedResult;
                }
            }
        };
    }
}

test "gdn_step runs GatedDeltaNet's recurrence and output gate as the CPU does: 1-5 tokens, the state's slots, 1-4 lanes a value dim" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(47);
    const rng = prng.random();
    // The model's key dim; fewer heads. Value head t pairs with key head t % NK.
    const nk = 2;
    const nv = 4;
    const dk = 128;
    const xs = (2 * nk + 2 * nv) * dk + 64;
    const slots = 3;
    const slot = nv * dk * dk;
    const most = 5;
    const qkvz = try g.dev.buffer(most * xs * 4);
    defer qkvz.deinit();
    for (qkvz.as(f32)[0 .. most * xs]) |*v| v.* = rng.float(f32) * 2 - 1;
    const ba = try g.dev.buffer(most * 2 * nv * 4);
    defer ba.deinit();
    for (ba.as(f32)[0 .. most * 2 * nv]) |*v| v.* = rng.float(f32) * 4 - 2;
    const a = try g.dev.buffer(nv * 4);
    defer a.deinit();
    for (a.as(f32)[0..nv]) |*v| v.* = -(rng.float(f32) * 0.9 + 0.1);
    const dt = try g.dev.buffer(nv * 4);
    defer dt.deinit();
    for (dt.as(f32)[0..nv]) |*v| v.* = rng.float(f32) - 0.5;
    const w = try g.dev.buffer(dk * 4);
    defer w.deinit();
    for (w.as(f32)[0..dk]) |*v| v.* = rng.float(f32) + 0.5;
    const state = try g.dev.buffer(slots * slot * 4);
    defer state.deinit();
    const s0 = try gpa.alloc(f32, slots * slot);
    defer gpa.free(s0);
    for (s0) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    const out = try g.dev.buffer(most * nv * dk * 4);
    defer out.deinit();
    // The CPU's state of one value head: [value dim][key dim], as the kernel's columns.
    const st = try gpa.alloc(f64, dk * dk);
    defer gpa.free(st);
    const o = try gpa.alloc(f64, dk);
    defer gpa.free(o);
    for ([_]usize{ 1, 2, 4 }) |lanes| for ([_]u32{ 1, 3, 5 }) |n| {
        const cur: u32 = 1;
        const ctl = try control(g, 0, n);
        defer ctl.deinit();
        ctl.as(permalloy.model.Ctl)[0].cur = cur;
        @memcpy(state.as(f32)[0 .. slots * slot], s0);
        @memset(out.bytes()[0 .. most * nv * dk * 4], 0xff);
        const macros = [_]kernels.Macro{
            .{ .name = "NK", .value = nk },       .{ .name = "NV", .value = nv },     .{ .name = "DK", .value = dk },
            .{ .name = "XS", .value = xs },       .{ .name = "LANES", .value = @intCast(lanes) },
            .{ .name = "SLOTS", .value = slots }, .{ .name = "SLOT", .value = slot },
        };
        const l = kernels.Launch{ .pipeline = try g.ks.get("gdn_step", &macros), .groups = .{ nv, 1, 1 }, .group = .{ dk * lanes, 1, 1 } };
        try g.run(l, &.{ qkvz, ba, a, dt, w, state, out, ctl }, &.{ 0, 0, 0, 0, 0, 0, 0, 0 });
        for (0..nv) |t| {
            for (st, 0..) |*v, i| v.* = s0[cur * slot + t * dk * dk + i];
            for (0..n) |m| {
                const row = qkvz.as(f32)[m * xs ..][0..xs];
                const q = row[(t % nk) * dk ..][0..dk];
                const k = row[(nk + t % nk) * dk ..][0..dk];
                var qq: f64 = 0;
                var kk: f64 = 0;
                for (q, k) |qi, ki| {
                    qq += @as(f64, qi) * qi;
                    kk += @as(f64, ki) * ki;
                }
                const qs = 1 / @sqrt(qq + 1e-6) / @sqrt(@as(f64, dk));
                const ks = 1 / @sqrt(kk + 1e-6);
                const bav = ba.as(f32)[m * 2 * nv ..][0 .. 2 * nv];
                const beta = 1 / (1 + @exp(-@as(f64, bav[t])));
                const rate = @as(f64, bav[nv + t]) + dt.as(f32)[t];
                const decay = @exp(@as(f64, a.as(f32)[t]) * (if (rate > 20) rate else @log(1 + @exp(rate))));
                var oo: f64 = 0;
                for (0..dk) |j| {
                    const col = st[j * dk ..][0..dk];
                    var mem: f64 = 0;
                    for (col, k) |sv, ki| mem += sv * ki;
                    const delta = (@as(f64, row[(2 * nk + t) * dk + j]) - decay * ks * mem) * beta;
                    var oj: f64 = 0;
                    for (col, k, q) |*sv, ki, qi| {
                        sv.* = sv.* * decay + ki * ks * delta;
                        oj += sv.* * qi;
                    }
                    o[j] = oj * qs;
                    oo += o[j] * o[j];
                }
                const scale = 1 / @sqrt(oo / dk + 1e-6);
                for (0..dk) |j| {
                    const z: f64 = row[(2 * nk + nv + t) * dk + j];
                    const want = w.as(f32)[j] * o[j] * scale / (1 + @exp(-z));
                    const got: f64 = out.as(f32)[(m * nv + t) * dk + j];
                    if (!(@abs(got - want) <= 1e-4 * (1 + @abs(want)))) {
                        std.debug.print("gdn_step lanes={d} n={d}: token {d} head {d} dim {d}: gpu {d} cpu {d}\n", .{ lanes, n, m, t, j, got, want });
                        return error.TestUnexpectedResult;
                    }
                }
                // The state after token m sits in slot min(m, SLOTS - 1), where a later token does not overwrite it.
                if (!(m < slots - 1 or m + 1 == n)) continue;
                const at = @as(usize, @min(m, slots - 1)) * slot + t * dk * dk;
                for (st, state.as(f32)[at..][0 .. dk * dk], 0..) |want, got, i| if (!(@abs(got - want) <= 1e-5 * (1 + @abs(want)))) {
                    std.debug.print("gdn_step lanes={d} n={d}: token {d} head {d} state {d}: gpu {d} cpu {d}\n", .{ lanes, n, m, t, i, got, want });
                    return error.TestUnexpectedResult;
                };
            }
        }
    };
}

/// Two conversations of the same tokens over two GatedDeltaNet layers (the model's key dim, fewer heads): `full` writes
/// the state after every row, `lazy` logs the updates (`State.log`). Every forward's outputs must be the same bits.
const LazyRig = struct {
    const nk = 2;
    const nv = 4;
    const dk = 128;
    const xs = (2 * nk + 2 * nv) * dk;
    const layers = 2;
    const most = 8;
    const State = permalloy.model.State;

    /// The recurrent state's slots, one a row of a forward that may be cut (`Model.slots`).
    live: usize = 3,
    g: *Gpu,
    md: permalloy.model.Model,
    prng: std.Random.DefaultPrng,
    full: State,
    lazy: State,
    qkvz: metal.Buffer,
    ba: metal.Buffer,
    heads: metal.Buffer,
    w: metal.Buffer,
    out: [2]metal.Buffer,
    ctl: metal.Buffer,
    flushed: usize = 0,
    wrapped: usize = 0,
    /// `lazy` runs gdn_rank, whose sums go in another order: near the full conversation's, not the same bits.
    rank: bool = false,

    fn init(r: *LazyRig, seed: u64, live: usize) !void {
        r.live = live;
        r.g = try Gpu.init();
        const g = r.g;
        r.prng = .init(seed);
        r.flushed = 0;
        r.wrapped = 0;
        r.rank = false;
        const rng = r.prng.random();
        r.md = undefined;
        const hp = &r.md.hp;
        hp.layers = layers;
        hp.interval = 4;
        hp.nk = nk;
        hp.nv = nv;
        hp.dk = dk;
        hp.taps = 4;
        hp.ple_taps = 2;
        hp.ngram = 1;
        hp.hc = 1;
        hp.dim = 2;
        r.md.dev = g.dev;
        r.md.ker = g.ks;
        r.md.slots = live;
        r.md.gdn_lazy = true;
        r.md.settle = null;
        r.md.settle_ctl = null;
        r.qkvz = try g.dev.buffer(most * xs * 4);
        r.ba = try g.dev.buffer(most * 2 * nv * 4);
        r.heads = try g.dev.buffer(nv * 4);
        r.w = try g.dev.buffer(dk * 4);
        for (&r.out) |*b| b.* = try g.dev.buffer(most * nv * dk * 4);
        r.ctl = try control(g, 0, 1);
        for (r.heads.as(f32)[0..nv]) |*v| v.* = -(rng.float(f32) * 0.1 + 0.01);
        for (r.w.as(f32)[0..dk]) |*v| v.* = rng.float(f32) + 0.5;
        r.full = try r.state();
        r.lazy = try r.state();
        for (r.full.gdn.as(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
        for (r.full.hist.as(f32)) |*v| v.* = rng.float(f32);
        @memcpy(r.lazy.gdn.bytes(), r.full.gdn.bytes());
        @memcpy(r.lazy.hist.bytes(), r.full.hist.bytes());
    }

    fn state(r: *LazyRig) !State {
        const st: State = .{
            .gdn = try r.md.dev.buffer(r.live * r.md.hp.gdnState()),
            .hist = try r.md.dev.buffer(r.live * r.md.hp.histBytes()),
            .log = try r.md.dev.buffer(layers * r.md.hp.gdnLogBytes()),
            .kv_k = undefined,
            .kv_v = undefined,
            .idx_k = undefined,
            .idx_b = undefined,
            .far = undefined,
        };
        @memset(st.log.bytes(), 0xff);
        return st;
    }

    fn deinit(r: *LazyRig) void {
        for ([_]*State{ &r.full, &r.lazy }) |st| freeState(st);
        for ([_]metal.Buffer{ r.qkvz, r.ba, r.heads, r.w, r.out[0], r.out[1], r.ctl }) |b| b.deinit();
        if (r.md.settle_ctl) |b| b.deinit();
        r.g.deinit();
    }

    fn freeState(st: *State) void {
        st.gdn.deinit();
        st.hist.deinit();
        st.log.deinit();
        st.ids.deinit(gpa);
        st.where.deinit(gpa);
    }

    fn recurrent(r: *LazyRig) !permalloy.model.Recurrent {
        return .{ .gdn = try r.md.dev.buffer(r.md.hp.gdnState()), .hist = try r.md.dev.buffer(r.md.hp.histBytes()) };
    }

    fn same(a: []const u8, b: []const u8, what: []const u8) !void {
        if (std.mem.eql(u8, a, b)) return;
        std.debug.print("lazy gdn: {s} not the same\n", .{what});
        return error.TestUnexpectedResult;
    }

    fn near(a: []align(4) const u8, b: []align(4) const u8, what: []const u8) !void {
        for (std.mem.bytesAsSlice(f32, a), std.mem.bytesAsSlice(f32, b), 0..) |x, y, i| if (!(@abs(x - y) <= 2e-5 * (1 + @abs(x)))) {
            std.debug.print("gdn_rank: {s} {d}: {d}, gdn_step {d}\n", .{ what, i, y, x });
            return error.TestUnexpectedResult;
        };
    }

    /// `state` holds what the full conversation stands on.
    fn expect(r: *LazyRig, got: permalloy.model.Recurrent, what: []const u8) !void {
        const want = r.full.recurrent(&r.md, r.full.cur);
        const s = r.md.hp.gdnState();
        const h = r.md.hp.histBytes();
        if (r.rank) {
            try near(@alignCast(want.gdn.bytes()[want.gdn_at..][0..s]), @alignCast(got.gdn.bytes()[got.gdn_at..][0..s]), what);
        } else try same(want.gdn.bytes()[want.gdn_at..][0..s], got.gdn.bytes()[got.gdn_at..][0..s], what);
        try same(want.hist.bytes()[want.hist_at..][0..h], got.hist.bytes()[got.hist_at..][0..h], what);
    }

    /// A row-family forward of the tokens `ids` in both; all of its rows stand until `cut`.
    fn forward(r: *LazyRig, ids: []const u32) !void {
        const n: u32 = @intCast(ids.len);
        const g = r.g;
        const rng = r.prng.random();
        const md = &r.md;
        const whole = md.hp.gdnState();
        const layer = md.hp.gdnBytes();
        for (r.qkvz.as(f32)[0 .. n * xs]) |*v| v.* = rng.float(f32) * 2 - 1;
        for (r.ba.as(f32)[0 .. n * 2 * nv]) |*v| v.* = rng.float(f32) * 4 - 2;
        const c = &r.ctl.as(permalloy.model.Ctl)[0];
        try std.testing.expectEqual(r.full.cur, r.lazy.cur);
        c.n = n;
        c.cur = r.lazy.cur;
        r.lazy.logCtl(r.live, c);
        if (c.log_flush != 0) r.flushed += 1;
        if (c.log_at + c.log_n + n > permalloy.model.gdn_log) r.wrapped += 1;
        for (0..layers) |i| for ([_]*State{ &r.full, &r.lazy }, 0..) |st, mode| {
            const l = if (r.rank and mode == 1) try g.ks.gdnRank(nk, nv, dk, xs, n, whole / 4) else kernels.Launch{ .pipeline = try g.ks.get("gdn_step", &.{
                .{ .name = "NK", .value = nk },                     .{ .name = "NV", .value = nv },      .{ .name = "DK", .value = dk },
                .{ .name = "XS", .value = xs },                     .{ .name = "LANES", .value = 4 },    .{ .name = "LAZY", .value = @intCast(mode) },
                .{ .name = "LOG", .value = permalloy.model.gdn_log },  .{ .name = "SLOTS", .value = @intCast(r.live) }, .{ .name = "SLOT", .value = @intCast(whole / 4) },
            }), .groups = .{ nv, 1, 1 }, .group = .{ dk * 4, 1, 1 } };
            const binds = [_]metal.Buffer{ r.qkvz, r.ba, r.heads, r.heads, r.w, st.gdn, r.out[mode], r.ctl, st.log };
            const offs = [_]usize{ 0, 0, 0, 0, 0, i * layer, 0, 0, i * md.hp.gdnLogBytes() };
            try g.run(l, binds[0 .. 8 + mode], offs[0 .. 8 + mode]);
            if (mode == 1) {
                const size = n * nv * dk * 4;
                if (r.rank) try near(@alignCast(r.out[0].bytes()[0..size]), @alignCast(r.out[1].bytes()[0..size]), "output") else try same(r.out[0].bytes()[0..size], r.out[1].bytes()[0..size], "outputs");
            }
        };
        r.lazy.logged(c, n);
        // The matvec's conv and the n-gram history go to every slot in both.
        for (0..@min(n, r.live)) |m| {
            for (0..layers) |i| for (nv * dk * dk..layer / 4) |f| {
                const v = rng.float(f32);
                for ([_]*State{ &r.full, &r.lazy }) |st| st.gdn.as(f32)[(m * whole + i * layer) / 4 + f] = v;
            };
            for (0..md.hp.histBytes() / 4) |f| {
                const v = rng.float(f32);
                for ([_]*State{ &r.full, &r.lazy }) |st| st.hist.as(f32)[m * md.hp.histBytes() / 4 + f] = v;
            }
        }
        for ([_]*State{ &r.full, &r.lazy }) |st| {
            try st.ids.appendSlice(gpa, ids);
            st.cur = @intCast(@min(n, r.live) - 1);
        }
    }

    /// `drafts` rows of the last forward did not come.
    fn cut(r: *LazyRig, drafts: u32) void {
        for ([_]*State{ &r.full, &r.lazy }) |st| {
            st.cur -= drafts;
            st.ids.shrinkRetainingCapacity(st.ids.items.len - drafts);
        }
    }
};

test "a lazy GatedDeltaNet state: drafts rejected after every row, for longer than the log is, change no output and no state" {
    for ([_]usize{ 3, 8 }) |live| try lazyCuts(live);
}

fn lazyCuts(live: usize) !void {
    const pool = metal.Pool.open();
    defer pool.close();
    var r: LazyRig = undefined;
    try r.init(48, live);
    defer r.deinit();
    const kept = try r.recurrent();
    defer kept.gdn.deinit();
    defer kept.hist.deinit();
    for (0..60) |i| {
        const n = 1 + i % live;
        try r.forward((&[_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 })[0..n]);
        r.cut(r.prng.random().uintLessThan(u32, @intCast(n)));
        try r.md.copyState(kept, &r.lazy);
        try r.expect(kept, "the state after a cut");
    }
    // Forwards of more rows than there are slots, whose rows all stand.
    for (live + 1..LazyRig.most + 1) |n| {
        try r.forward((&[_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 })[0..n]);
        try r.md.copyState(kept, &r.lazy);
        try r.expect(kept, "the state after a long forward");
    }
    try std.testing.expect(r.flushed > 5 and r.wrapped > 2);
}

test "gdn_rank gives gdn_step's outputs and state off the base and the log: 1-8 rows, drafts rejected after every one" {
    for ([_]usize{ 3, 8 }) |live| try rankCuts(live);
}

fn rankCuts(live: usize) !void {
    const pool = metal.Pool.open();
    defer pool.close();
    var r: LazyRig = undefined;
    try r.init(51, live);
    defer r.deinit();
    r.rank = true;
    const kept = try r.recurrent();
    defer kept.gdn.deinit();
    defer kept.hist.deinit();
    for (0..60) |i| {
        const n = 1 + i % LazyRig.most;
        try r.forward((&[_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 })[0..n]);
        if (n <= live) r.cut(r.prng.random().uintLessThan(u32, @intCast(n)));
        try r.md.copyState(kept, &r.lazy);
        try r.expect(kept, "state");
    }
    try std.testing.expect(r.flushed > 5 and r.wrapped > 2);
}

test "a lazy GatedDeltaNet state: prompt and reply marks hold it whole, and a slot goes on from a mark of its own or of another" {
    const pool = metal.Pool.open();
    defer pool.close();
    var r: LazyRig = undefined;
    try r.init(49, 3);
    defer r.deinit();
    var slot: permalloy.state.Slot = .{ .st = undefined };
    defer {
        for (slot.marks.items) |m| {
            m.state.gdn.deinit();
            m.state.hist.deinit();
        }
        slot.marks.deinit(std.heap.page_allocator);
    }
    const wants = [2]permalloy.model.Recurrent{ try r.recurrent(), try r.recurrent() };
    defer for (wants) |x| {
        x.gdn.deinit();
        x.hist.deinit();
    };
    for (0..2) |i| {
        try r.forward(&.{ 1, 2, 3 });
        r.cut(1);
        try r.forward(&.{ 4, 5 });
        r.md.copyRecurrent(wants[i], r.full.recurrent(&r.md, r.full.cur));
        slot.st = r.lazy;
        if (i == 0) try slot.mark(&r.md, true, r.lazy.ids.items.len, null) else try slot.markReply(&r.md);
        try r.expect(slot.marks.items[i].state, "a mark");
    }
    try r.forward(&.{ 6, 7 });
    // The slot's own mark: `rewind` lets the reply's mark go and stands on the prompt's.
    slot.st = r.lazy;
    slot.rewind(&r.md, 5);
    r.lazy = slot.st;
    r.full.restore(&r.md, wants[0], 4);
    try std.testing.expectEqual(@as(usize, 4), r.lazy.ids.items.len);
    try r.forward(&.{ 8, 9, 10 });
    r.cut(2);
    // Another slot, with updates of its own waiting, takes that mark: the first keeps its state.
    var other = try r.state();
    defer LazyRig.freeState(&other);
    std.mem.swap(LazyRig.State, &other, &r.lazy);
    const first = r.full.recurrent(&r.md, r.full.cur);
    r.md.copyRecurrent(wants[1], first);
    r.lazy.restore(&r.md, slot.marks.items[0].state, 0);
    r.full.restore(&r.md, wants[0], 0);
    try r.forward(&.{ 11, 12 });
    try r.md.copyState(wants[0], &r.lazy);
    try r.expect(wants[0], "the other slot's state");
    try r.md.copyState(wants[0], &other);
    try LazyRig.same(wants[1].gdn.bytes(), wants[0].gdn.bytes(), "the first slot's state");
    try LazyRig.same(wants[1].hist.bytes(), wants[0].hist.bytes(), "the first slot's history");
}

test "a lazy GatedDeltaNet state: a wide copy round starts from it whole, and rows run again from the state the round saved" {
    const pool = metal.Pool.open();
    defer pool.close();
    var r: LazyRig = undefined;
    try r.init(50, 3);
    defer r.deinit();
    const saved = try r.recurrent();
    defer saved.gdn.deinit();
    defer saved.hist.deinit();
    for (0..6) |i| {
        try r.forward(&.{ 1, 2, 3 });
        r.cut(@intCast(i % 3));
        // The round's forward, a chunk program, reads and leaves the first slot (`toFirst`, `stands`).
        for ([_]*LazyRig.State{ &r.full, &r.lazy }) |st| try r.md.toFirst(st);
        try std.testing.expectEqual(@as(u32, 0), r.lazy.last_n);
        try r.expect(r.lazy.recurrent(&r.md, 0), "the round's start");
        r.md.copyRecurrent(saved, r.full.recurrent(&r.md, 0));
        // What the round left past the saved state is let go; some of its rows run again.
        for ([_]*LazyRig.State{ &r.full, &r.lazy }) |st| {
            @memset(st.gdn.bytes()[0..r.md.hp.gdnState()], @intCast(i + 1));
            r.md.loadWide(st, saved);
        }
        try r.expect(r.lazy.recurrent(&r.md, 0), "the state the round saved");
        try r.forward(&.{ 4, 5 });
        r.cut(1);
    }
}

test "a lazy GatedDeltaNet state: a prompt chunk after decoding runs from it whole, and decoding goes on from the chunk's" {
    const pool = metal.Pool.open();
    defer pool.close();
    var r: LazyRig = undefined;
    try r.init(51, 3);
    defer r.deinit();
    for (0..5) |i| {
        for (0..i + 1) |_| {
            try r.forward(&.{ 1, 2, 3 });
            r.cut(@intCast(i % 3));
        }
        for ([_]*LazyRig.State{ &r.full, &r.lazy }) |st| try r.md.toFirst(st);
        try r.expect(r.lazy.recurrent(&r.md, 0), "the chunk's start");
        // The chunk's kernels write the first slot, the same in both.
        const rng = r.prng.random();
        for (0..r.md.hp.gdnState() / 4) |f| {
            const v = rng.float(f32) * 0.1;
            for ([_]*LazyRig.State{ &r.full, &r.lazy }) |st| st.gdn.as(f32)[f] = v;
        }
        for ([_]*LazyRig.State{ &r.full, &r.lazy }) |st| st.stands(0);
        try r.forward(&.{ 4, 5 });
    }
}

test "a lazy GatedDeltaNet state: rows of a picture run as text's do, and forgetting the picture puts the mark before it back" {
    const pool = metal.Pool.open();
    defer pool.close();
    var r: LazyRig = undefined;
    try r.init(52, 3);
    defer r.deinit();
    const x: u32 = 1 << 31 | 77;
    const kept = try r.recurrent();
    defer kept.gdn.deinit();
    defer kept.hist.deinit();
    var cache: permalloy.state.Cache = .{ .md = &r.md, .interval = 8192 };
    try r.forward(&.{ 1, 2, 3 });
    r.md.copyRecurrent(kept, r.full.recurrent(&r.md, r.full.cur));
    cache.slots[0] = .{ .st = r.lazy };
    const slot = &cache.slots[0].?;
    defer {
        for (slot.marks.items) |m| {
            m.state.gdn.deinit();
            m.state.hist.deinit();
        }
        slot.marks.deinit(std.heap.page_allocator);
    }
    try slot.mark(&r.md, false, 3, null);
    // The picture's rows at the end of the prompt and text behind them, decoded rows after that.
    try r.forward(&.{ x, x, x, x, 4 });
    try r.forward(&.{ 5, 6 });
    r.cut(1);
    slot.st = r.lazy;
    try slot.markReply(&r.md);
    try r.expect(slot.marks.items[1].state, "the mark behind the picture");
    cache.forget(x);
    r.lazy = slot.st;
    try std.testing.expectEqual(@as(usize, 1), slot.marks.items.len);
    try std.testing.expectEqual(@as(usize, 3), r.lazy.ids.items.len);
    r.full.restore(&r.md, kept, 3);
    try r.expect(r.lazy.recurrent(&r.md, r.lazy.cur), "the state before the picture");
    try r.forward(&.{ 7, 8 });
}

test "gdn_scan runs GatedDeltaNet's recurrence over a forward's rows as the CPU's token by token: ragged blocks, a keep inside a block, the kept state" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    if (!g.dev.matrixUnits()) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(53);
    const rng = prng.random();
    const nk = 2;
    const nv = 4;
    const dk = 128;
    const ch = (2 * nk + nv) * dk;
    const c = 64;
    const most = 192;
    const gin = try g.dev.buffer(most * ch * 2);
    defer gin.deinit();
    const gv = gin.as(f16)[0 .. most * ch];
    // q and k l2-normed (q also / sqrt(DK)), as gdn_prep leaves them; v as it comes.
    for (0..most) |m| for (0..2 * nk + nv) |h| {
        const head = gv[m * ch + h * dk ..][0..dk];
        var sq: f32 = 0;
        var raw: [dk]f32 = undefined;
        for (&raw) |*v| {
            v.* = rng.float(f32) * 2 - 1;
            sq += v.* * v.*;
        }
        const scale: f32 = if (h < nk) 1 / @sqrt(sq) / @sqrt(@as(f32, dk)) else if (h < 2 * nk) 1 / @sqrt(sq) else 1;
        for (head, raw) |*to, v| to.* = @floatCast(v * scale);
    };
    const gb = try g.dev.buffer(most * 2 * nv * 4);
    defer gb.deinit();
    for (0..most) |m| for (0..nv) |t| {
        gb.as(f32)[m * 2 * nv + t] = -rng.float(f32) * 0.5;
        gb.as(f32)[m * 2 * nv + nv + t] = rng.float(f32);
    };
    const state = try g.dev.buffer(nv * dk * dk * 4);
    defer state.deinit();
    const kept = try g.dev.buffer(nv * dk * dk * 4);
    defer kept.deinit();
    const s0 = try gpa.alloc(f32, nv * dk * dk);
    defer gpa.free(s0);
    for (s0) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    const out = try g.dev.buffer(most * nv * dk * 4);
    defer out.deinit();
    const work = try g.dev.buffer(nv * (dk + 2 * c) * dk * 2 + nv * 4 * c * 32 * 4);
    defer work.deinit();
    const st = try gpa.alloc(f64, dk * dk);
    defer gpa.free(st);
    const macros = [_]kernels.Macro{ .{ .name = "NK", .value = nk }, .{ .name = "NV", .value = nv }, .{ .name = "DK", .value = dk }, .{ .name = "CH", .value = ch }, g.ks.run() };
    const l = kernels.Launch{ .pipeline = try g.ks.get("gdn_scan", &macros), .groups = .{ dk / 32, nv, 1 }, .group = .{ 256, 1, 1 } };
    // The outputs are about 0.03 at most and come within 1e-5 of the CPU's (the state goes through halfs); 1e-4
    // still catches a strength 1% off.
    // [rows, keep]: one row, part of a block, a whole one, blocks and a rest; a keep inside a block and on its edge.
    for ([_][2]u32{ .{ 1, 1 }, .{ 37, 37 }, .{ 64, 64 }, .{ 150, 150 }, .{ 150, 37 }, .{ 150, 64 }, .{ 100, 99 } }) |nk_| {
        const n = nk_[0];
        const keep = nk_[1];
        const ctl = try control(g, 0, n);
        defer ctl.deinit();
        ctl.as(permalloy.model.Ctl)[0].keep = keep;
        @memcpy(state.as(f32)[0 .. nv * dk * dk], s0);
        @memset(kept.bytes()[0 .. nv * dk * dk * 4], 0xff);
        @memset(out.bytes()[0 .. most * nv * dk * 4], 0xff);
        try g.run(l, &.{ gin, gb, state, out, ctl, kept, work }, &.{ 0, 0, 0, 0, 0, 0, 0 });
        for (0..nv) |t| {
            for (st, 0..) |*v, i| v.* = s0[t * dk * dk + i];
            for (0..n) |m| {
                if (m == keep) for (st, kept.as(f32)[t * dk * dk ..][0 .. dk * dk], 0..) |want, got, i| if (!(@abs(got - want) <= 1e-3)) {
                    std.debug.print("gdn_scan n={d} keep={d}: head {d} kept {d}: gpu {d} cpu {d}\n", .{ n, keep, t, i, got, want });
                    return error.TestUnexpectedResult;
                };
                const q = gv[m * ch + (t % nk) * dk ..][0..dk];
                const k = gv[m * ch + (nk + t % nk) * dk ..][0..dk];
                const decay = @exp(@as(f64, gb.as(f32)[m * 2 * nv + t]));
                const b: f64 = gb.as(f32)[m * 2 * nv + nv + t];
                for (0..dk) |j| {
                    const row = st[j * dk ..][0..dk];
                    var sk: f64 = 0;
                    for (row, k) |*sv, ki| {
                        sv.* *= decay;
                        sk += sv.* * @as(f64, ki);
                    }
                    const u = b * (@as(f64, gv[m * ch + (2 * nk + t) * dk + j]) - sk);
                    var o: f64 = 0;
                    for (row, k, q) |*sv, ki, qi| {
                        sv.* += u * @as(f64, ki);
                        o += sv.* * @as(f64, qi);
                    }
                    const got: f64 = out.as(f32)[(m * nv + t) * dk + j];
                    if (!(@abs(got - o) <= 1e-4)) {
                        std.debug.print("gdn_scan n={d} keep={d}: row {d} head {d} dim {d}: gpu {d} cpu {d}\n", .{ n, keep, m, t, j, got, o });
                        return error.TestUnexpectedResult;
                    }
                }
            }
            for (st, state.as(f32)[t * dk * dk ..][0 .. dk * dk], 0..) |want, got, i| if (!(@abs(got - want) <= 1e-3)) {
                std.debug.print("gdn_scan n={d} keep={d}: head {d} state {d}: gpu {d} cpu {d}\n", .{ n, keep, t, i, got, want });
                return error.TestUnexpectedResult;
            };
        }
    }
}

test "attn_tile and attn_walk equal the CPU's gated softmax attention over a chunk: dense and QSA-picked keys, rows across a block's edge" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(59);
    const rng = prng.random();
    // The kernels' fixed layout (8 query heads of 256 dims a key-value head, blocks of 4); a small BUDGET.
    const heads = 16;
    const kv = 2;
    const hd = 256;
    const ratio = 4;
    const budget = 64;
    const picks = budget / ratio;
    const kvs = kv * hd;
    const most_keys = 320;
    const rows = 9;
    const kc = try g.dev.buffer(most_keys * kvs * 2);
    defer kc.deinit();
    const vc = try g.dev.buffer(most_keys * kvs * 2);
    defer vc.deinit();
    for (kc.as(f16)[0 .. most_keys * kvs], vc.as(f16)[0 .. most_keys * kvs]) |*k, *v| {
        k.* = @floatCast(rng.float(f32) * 2 - 1);
        v.* = @floatCast(rng.float(f32) * 2 - 1);
    }
    const q = try g.dev.buffer(rows * heads * hd * 2);
    defer q.deinit();
    for (q.as(f16)[0 .. rows * heads * hd]) |*v| v.* = @floatCast((rng.float(f32) - 0.5) * 4);
    const qg = try g.dev.buffer(rows * heads * 2 * hd * 4);
    defer qg.deinit();
    for (qg.as(f32)[0 .. rows * heads * 2 * hd]) |*v| v.* = rng.float(f32) * 4 - 2;
    const sel = try g.dev.buffer(rows * picks * 4);
    defer sel.deinit();
    const out = try g.dev.buffer(rows * heads * hd * 2);
    defer out.deinit();
    const weights = try gpa.alloc(f64, most_keys);
    defer gpa.free(weights);
    const macros = [_]kernels.Macro{
        .{ .name = "HEADS", .value = heads }, .{ .name = "KV", .value = kv },         .{ .name = "HD", .value = hd },
        .{ .name = "KVS", .value = kvs },     .{ .name = "BUDGET", .value = budget }, .{ .name = "RATIO", .value = ratio },
    };
    for ([_][]const u8{ "tile", "walk" }) |which| {
        if (which[0] == 't' and !g.dev.matrixUnits()) continue;
        const pipeline = if (which[0] == 't') try g.ks.get("attn_tile", &macros) else try g.ks.get("attn_walk", &macros);
        for ([_]u32{ 0, 3, 55, 60, 200, 300 }) |pos| {
            const ctl = try control(g, pos, rows);
            defer ctl.deinit();
            for (0..rows) |m| {
                const blocks = (pos + m + 1) / ratio;
                var ids: [most_keys / ratio]u32 = undefined;
                for (ids[0..blocks], 0..) |*b, i| b.* = @intCast(i);
                rng.shuffle(u32, ids[0..blocks]);
                for (0..picks) |i| sel.as(u32)[m * picks + i] = if (i < blocks) ids[i] else 0;
            }
            @memset(out.bytes()[0 .. rows * heads * hd * 2], 0xff);
            try g.run(.{ .pipeline = pipeline, .groups = .{ rows, kv, 1 }, .group = .{ 32, 2, 1 } }, &.{ q, kc, vc, qg, out, ctl, sel }, &.{ 0, 0, 0, 0, 0, 0, 0 });
            for (0..rows) |m| for (0..heads) |h| {
                const seen: usize = pos + m + 1;
                const blocks = seen / ratio;
                const picked: usize = @min(blocks, picks);
                const count = picked * ratio + seen - blocks * ratio;
                const kvh = h / (heads / kv);
                var top: f64 = -std.math.inf(f64);
                for (0..count) |i| {
                    const t = if (picked == blocks) i else if (i < picked * ratio) sel.as(u32)[m * picks + i / ratio] * ratio + i % ratio else blocks * ratio + i - picked * ratio;
                    var d: f64 = 0;
                    for (0..hd) |j| d += @as(f64, q.as(f16)[(m * heads + h) * hd + j]) * @as(f64, kc.as(f16)[t * kvs + kvh * hd + j]);
                    weights[i] = d / @sqrt(@as(f64, hd));
                    top = @max(top, weights[i]);
                }
                var total: f64 = 0;
                for (weights[0..count]) |*w| {
                    w.* = @exp(w.* - top);
                    total += w.*;
                }
                for (0..hd) |j| {
                    var v: f64 = 0;
                    for (0..count) |i| {
                        const t = if (picked == blocks) i else if (i < picked * ratio) sel.as(u32)[m * picks + i / ratio] * ratio + i % ratio else blocks * ratio + i - picked * ratio;
                        v += weights[i] / total * @as(f64, vc.as(f16)[t * kvs + kvh * hd + j]);
                    }
                    const gate: f64 = qg.as(f32)[((m * heads + h) * 2 + 1) * hd + j];
                    const want = v / (1 + @exp(-gate));
                    const got: f64 = out.as(f16)[(m * heads + h) * hd + j];
                    // The weights meet the values as halfs, and the output is one.
                    if (!(@abs(want - got) <= 2e-3)) {
                        std.debug.print("attn_{s} pos={d}: row {d} head {d} dim {d}: gpu {d} cpu {d}\n", .{ which, pos, m, h, j, got, want });
                        return error.TestUnexpectedResult;
                    }
                }
            };
        }
    }
}

fn sigmoid(v: f64) f64 {
    return 1 / (1 + @exp(-v));
}

test "GatedDeltaNet's chunk kernels (gdn_prep, gdn_keep, gdn_gate) and the row family's gdn_conv equal the CPU's: the conv across the history, norms, decays, the kept history" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(61);
    const rng = prng.random();
    const nk = 2;
    const nv = 4;
    const dk = 128;
    const taps = 4;
    const ch = (2 * nk + nv) * dk;
    const xs = ch + nv * dk + 16;
    const hist = taps - 1;
    const most = 7;
    const qkvz = try g.dev.buffer(most * xs * 2);
    defer qkvz.deinit();
    const xv = qkvz.as(f16)[0 .. most * xs];
    for (xv) |*v| v.* = @floatCast(rng.float(f32) * 2 - 1);
    const w = try g.dev.buffer(ch * taps * 4);
    defer w.deinit();
    for (w.as(f32)[0 .. ch * taps]) |*v| v.* = rng.float(f32) - 0.5;
    const state = try g.dev.buffer(3 * ch * hist * 4);
    defer state.deinit();
    const s0 = try gpa.alloc(f32, 3 * ch * hist);
    defer gpa.free(s0);
    for (s0) |*v| v.* = rng.float(f32) * 2 - 1;
    const ba = try g.dev.buffer(most * 2 * nv * 4);
    defer ba.deinit();
    for (ba.as(f32)[0 .. most * 2 * nv]) |*v| v.* = rng.float(f32) * 4 - 2;
    const a = try g.dev.buffer(nv * 4);
    defer a.deinit();
    for (a.as(f32)[0..nv]) |*v| v.* = -(rng.float(f32) + 0.1);
    const dt = try g.dev.buffer(nv * 4);
    defer dt.deinit();
    for (dt.as(f32)[0..nv]) |*v| v.* = rng.float(f32) - 0.5;
    const gin = try g.dev.buffer(most * ch * 2);
    defer gin.deinit();
    const gb = try g.dev.buffer(most * 2 * nv * 4);
    defer gb.deinit();
    const kept = try g.dev.buffer(ch * hist * 4);
    defer kept.deinit();
    const conv = try gpa.alloc(f64, ch);
    defer gpa.free(conv);
    const chunk = [_]kernels.Macro{ .{ .name = "NK", .value = nk }, .{ .name = "NV", .value = nv }, .{ .name = "DK", .value = dk }, .{ .name = "CH", .value = ch }, .{ .name = "TAPS", .value = taps }, .{ .name = "XS", .value = xs } };
    // Channel c's input `back` rows before row m: a row of the forward, or the history.
    const Input = struct {
        fn at(x: []const f16, st: []const f32, c: usize, m: usize, back: usize) f64 {
            return if (back <= m) x[(m - back) * xs + c] else st[c * hist + hist + m - back];
        }
    };
    for ([_][2]u32{ .{ 1, 1 }, .{ 2, 2 }, .{ 7, 7 }, .{ 7, 1 }, .{ 7, 5 } }) |nkp| {
        const n = nkp[0];
        const keep = nkp[1];
        const ctl = try control(g, 0, n);
        defer ctl.deinit();
        ctl.as(permalloy.model.Ctl)[0].keep = keep;
        @memcpy(state.as(f32)[0 .. ch * hist], s0[0 .. ch * hist]);
        @memset(gin.bytes()[0 .. most * ch * 2], 0xff);
        @memset(kept.bytes()[0 .. ch * hist * 4], 0xff);
        try g.run(.{ .pipeline = try g.ks.get("gdn_prep", &chunk), .groups = .{ 2 * nk + nv, n, 1 }, .group = .{ dk, 1, 1 } }, &.{ qkvz, w, state, ba, a, dt, gin, gb, ctl }, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0 });
        for (0..n) |m| {
            for (conv, 0..) |*v, c| {
                var sum: f64 = 0;
                for (0..taps) |k| sum += @as(f64, w.as(f32)[c * taps + k]) * Input.at(xv, s0, c, m, taps - 1 - k);
                v.* = sum * sigmoid(sum);
            }
            for (0..2 * nk + nv) |h| {
                const head = conv[h * dk ..][0..dk];
                var scale: f64 = 1;
                if (h < 2 * nk) {
                    var sq: f64 = 0;
                    for (head) |v| sq += v * v;
                    scale = 1 / @sqrt(sq + 1e-6);
                    if (h < nk) scale /= @sqrt(@as(f64, dk));
                }
                for (head, 0..) |v, j| {
                    const got: f64 = gin.as(f16)[m * ch + h * dk + j];
                    if (!(@abs(got - v * scale) <= 1e-3 * @abs(v * scale) + 1e-4)) {
                        std.debug.print("gdn_prep n={d}: row {d} head {d} dim {d}: gpu {d} cpu {d}\n", .{ n, m, h, j, got, v * scale });
                        return error.TestUnexpectedResult;
                    }
                }
            }
            for (0..nv) |t| {
                const bav = ba.as(f32)[m * 2 * nv ..][0 .. 2 * nv];
                const rate = @as(f64, bav[nv + t]) + dt.as(f32)[t];
                const want = [2]f64{ @as(f64, a.as(f32)[t]) * (if (rate > 20) rate else @log(1 + @exp(rate))), sigmoid(bav[t]) };
                for (want, 0..) |v, i| {
                    const got: f64 = gb.as(f32)[m * 2 * nv + i * nv + t];
                    if (!(@abs(got - v) <= 1e-5 * (1 + @abs(v)))) {
                        std.debug.print("gdn_prep n={d}: row {d} head {d} gb {d}: gpu {d} cpu {d}\n", .{ n, m, t, i, got, v });
                        return error.TestUnexpectedResult;
                    }
                }
            }
        }
        // The history after the forward, and ahead of row `keep` when it is inside it.
        try g.run(.{ .pipeline = try g.ks.get("gdn_keep", &chunk), .groups = .{ (ch + 63) / 64, 1, 1 }, .group = .{ 64, 1, 1 } }, &.{ qkvz, state, ctl, kept }, &.{ 0, 0, 0, 0 });
        for (0..ch) |c| for (0..hist) |k| {
            const want: f64 = if (k + n < hist) s0[c * hist + k + n] else xv[(k + n - hist) * xs + c];
            if (state.as(f32)[c * hist + k] != @as(f32, @floatCast(want))) {
                std.debug.print("gdn_keep n={d}: channel {d} tap {d}: gpu {d} cpu {d}\n", .{ n, c, k, state.as(f32)[c * hist + k], want });
                return error.TestUnexpectedResult;
            }
            if (keep < n) {
                const want_k: f64 = if (k + keep < hist) s0[c * hist + k + keep] else xv[(k + keep - hist) * xs + c];
                if (kept.as(f32)[c * hist + k] != @as(f32, @floatCast(want_k))) {
                    std.debug.print("gdn_keep n={d} keep={d}: channel {d} tap {d}: gpu {d} cpu {d}\n", .{ n, keep, c, k, kept.as(f32)[c * hist + k], want_k });
                    return error.TestUnexpectedResult;
                }
            }
        };
    }

    // gdn_gate: w o / rms(o) * sigmoid(z), as halfs.
    const o = try g.dev.buffer(most * nv * dk * 4);
    defer o.deinit();
    for (o.as(f32)[0 .. most * nv * dk]) |*v| v.* = rng.float(f32) - 0.5;
    const nw = try g.dev.buffer(dk * 4);
    defer nw.deinit();
    for (nw.as(f32)[0..dk]) |*v| v.* = rng.float(f32) + 0.5;
    const gated = try g.dev.buffer(most * nv * dk * 2);
    defer gated.deinit();
    {
        const ctl = try control(g, 0, most);
        defer ctl.deinit();
        @memset(gated.bytes()[0 .. most * nv * dk * 2], 0xff);
        try g.run(.{ .pipeline = try g.ks.get("gdn_gate", &chunk), .groups = .{ nv, most, 1 }, .group = .{ dk, 1, 1 } }, &.{ o, qkvz, nw, ctl, gated }, &.{ 0, 0, 0, 0, 0 });
        for (0..most) |m| for (0..nv) |t| {
            const ov = o.as(f32)[(m * nv + t) * dk ..][0..dk];
            var sq: f64 = 0;
            for (ov) |v| sq += @as(f64, v) * v;
            const scale = 1 / @sqrt(sq / dk + 1e-6);
            for (ov, 0..) |v, j| {
                const z: f64 = xv[m * xs + (2 * nk + nv + t) * dk + j];
                const want = @as(f64, nw.as(f32)[j]) * v * scale * sigmoid(z);
                const got: f64 = gated.as(f16)[(m * nv + t) * dk + j];
                if (!(@abs(got - want) <= 1e-3 * @abs(want) + 1e-4)) {
                    std.debug.print("gdn_gate: row {d} head {d} dim {d}: gpu {d} cpu {d}\n", .{ m, t, j, got, want });
                    return error.TestUnexpectedResult;
                }
            }
        };
    }

    // gdn_conv: the row family's conv in place over float rows, from slot 1 of the history, into slots 0..2.
    const slots = 3;
    const slot = ch * hist;
    const rowsf = try g.dev.buffer(most * xs * 4);
    defer rowsf.deinit();
    const conv_macros = [_]kernels.Macro{ .{ .name = "CH", .value = ch }, .{ .name = "TAPS", .value = taps }, .{ .name = "XS", .value = xs }, .{ .name = "SLOTS", .value = slots }, .{ .name = "SLOT", .value = slot } };
    for ([_]u32{ 1, 2, 5 }) |n| {
        const ctl = try control(g, 0, n);
        defer ctl.deinit();
        ctl.as(permalloy.model.Ctl)[0].cur = 1;
        for (rowsf.as(f32)[0 .. most * xs], xv) |*to, v| to.* = v;
        @memcpy(state.as(f32)[0 .. slots * slot], s0);
        try g.run(.{ .pipeline = try g.ks.get("gdn_conv", &conv_macros), .groups = .{ (ch + 63) / 64, 1, 1 }, .group = .{ 64, 1, 1 } }, &.{ rowsf, w, state, ctl }, &.{ 0, 0, 0, 0 });
        const from = s0[slot..][0..slot];
        for (0..n) |m| for (0..ch) |c| {
            var sum: f64 = 0;
            for (0..taps) |k| sum += @as(f64, w.as(f32)[c * taps + k]) * Input.at(xv, from, c, m, taps - 1 - k);
            const want = sum * sigmoid(sum);
            const got: f64 = rowsf.as(f32)[m * xs + c];
            if (!(@abs(got - want) <= 1e-5 * (1 + @abs(want)))) {
                std.debug.print("gdn_conv n={d}: row {d} channel {d}: gpu {d} cpu {d}\n", .{ n, m, c, got, want });
                return error.TestUnexpectedResult;
            }
            // The history after row m in slot min(m, SLOTS - 1), where a later row does not overwrite it.
            if (!(m < slots - 1 or m + 1 == n)) continue;
            for (0..hist) |k| {
                const want_h = Input.at(xv, from, c, m, hist - 1 - k);
                const got_h = state.as(f32)[@as(usize, @min(m, slots - 1)) * slot + c * hist + k];
                if (got_h != @as(f32, @floatCast(want_h))) {
                    std.debug.print("gdn_conv n={d}: row {d} channel {d} history {d}: gpu {d} cpu {d}\n", .{ n, m, c, k, got_h, want_h });
                    return error.TestUnexpectedResult;
                }
            }
        };
    }
}

/// `dense_tile` over `m` rows of `x` (halfs, `tm` rows of room, `k` a row) into `o` (`n` a row); its matrix units
/// need a device with them.
fn denseTile(g: *Gpu, ty: GgmlType, k: usize, n: usize, m: usize, tm: usize, w: metal.Buffer, x: metal.Buffer, x_off: usize, o: metal.Buffer) !void {
    try g.run(try g.ks.denseTile(ty, k, n, m, tm, false), &.{ x, w, o }, &.{ x_off, 0, 0 });
}

test "dense_tile over a wide round's rows leaves each row's outputs as one row's tile does, bit for bit: types of the output head and the trunk, 9 to 128 rows" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    if (!g.dev.matrixUnits()) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(23);
    const rng = prng.random();
    // The output head's types (q4_1 repacked, q6_k as packed) and a few of the trunk's, with the codebook types whose
    // grid the kernel stages in threadgroup memory beside its tiles; outputs ragged against a
    // simdgroup's 32, and enough of them that K is not split (the head's 248,320), or few (a few hundred), and a
    // multiple of 32, which splits K among a threadgroup's simdgroups.
    const k = 2048;
    const most = 128;
    inline for (.{ GgmlType.q4_1, GgmlType.q6_k, GgmlType.q8_0, GgmlType.iq4_xs, GgmlType.bf16, GgmlType.iq2_s, GgmlType.iq2_xs, GgmlType.iq3_s }) |ty| {
        for ([_]usize{ 40_000 + 13, 300, 256 }) |n| {
            const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            // Room past the last row for a short last tile's whole `tm`.
            const x = try g.dev.buffer((most + 64) * k * 2);
            defer x.deinit();
            const xv = x.as(f16)[0 .. (most + 64) * k];
            for (xv) |*v| v.* = @floatCast((rng.float(f32) - 0.5) * 2);
            // One row's tile, as a forward of one row would run it (8 rows of room, the first counting).
            const one = try g.dev.buffer(8 * k * 2);
            defer one.deinit();
            const single = try g.dev.buffer(most * n * 4);
            defer single.deinit();
            const row_out = try g.dev.buffer(n * 4);
            defer row_out.deinit();
            for (0..most) |m| {
                @memcpy(one.as(f16)[0..k], xv[m * k ..][0..k]);
                try denseTile(g, ty, k, n, 1, 8, w, one, 0, row_out);
                @memcpy(single.as(u32)[m * n ..][0..n], row_out.as(u32)[0..n]);
            }
            // The CPU's sum, to state how far a row is from it.
            for (0..4) |m| for (0..n) |r| {
                var sum: f64 = 0;
                var scale: f64 = 0;
                for (xv[m * k ..][0..k], ref[r * k ..][0..k]) |a, b| {
                    sum += @as(f64, a) * b;
                    scale += @abs(@as(f64, a) * b);
                }
                const got: f32 = @bitCast(single.as(u32)[m * n + r]);
                if (@abs(sum - got) > 1e-3 * scale + 1e-6) {
                    std.debug.print("{s} n={d}: row {d} out {d}: tile {d} cpu {d}\n", .{ @tagName(ty), n, m, r, got, sum });
                    return error.TestUnexpectedResult;
                }
            };
            const o = try g.dev.buffer(most * n * 4);
            defer o.deinit();
            // A wide round's readout: tiles of `tm` rows, the last one short.
            for ([_]usize{ 16, 32, 64 }) |tm| for ([_]usize{ 9, 37, 64, 104, 128 }) |rows| {
                // A weight that splits K splits it by the room `tm` leaves in threadgroup memory: one row's tile with
                // the same room is the one to match.
                if (n % 32 == 0 and rows == 9) {
                    const room = try g.dev.buffer(tm * k * 2);
                    defer room.deinit();
                    for (0..most) |m| {
                        @memcpy(room.as(f16)[0..k], xv[m * k ..][0..k]);
                        try denseTile(g, ty, k, n, 1, tm, w, room, 0, row_out);
                        @memcpy(single.as(u32)[m * n ..][0..n], row_out.as(u32)[0..n]);
                    }
                }
                @memset(o.as(u32)[0 .. most * n], 0xffffffff);
                var at: usize = 0;
                while (at < rows) : (at += tm) {
                    try g.run(try g.ks.denseTile(ty, k, n, @min(tm, rows - at), tm, false), &.{ x, w, o }, &.{ at * k * 2, 0, at * n * 4 });
                }
                for (0..rows) |m| for (0..n) |r| {
                    const want = single.as(u32)[m * n + r];
                    const got = o.as(u32)[m * n + r];
                    if (want != got) {
                        std.debug.print("{s} n={d} tm={d} rows={d}: row {d} out {d}: wide {d} one row {d}\n", .{ @tagName(ty), n, tm, rows, m, r, @as(f32, @bitCast(got)), @as(f32, @bitCast(want)) });
                        return error.TestUnexpectedResult;
                    }
                };
            };
        }
    }
}

/// `w` (n rows of k) packed for the matrix units, or itself where the kernels read the file's rows.
fn mxPacked(g: *Gpu, ty: GgmlType, k: usize, n: usize, w: metal.Buffer) !metal.Buffer {
    const size = kernels.Kernels.packedBytes(ty, k, n);
    if (size == 0) return w;
    const out = try g.dev.buffer(size);
    @memset(out.bytes(), 0xff);
    try g.run(try g.ks.mxPack(ty, k, n), &.{ w, out }, &.{ 0, 0 });
    return out;
}

const packed_types = [_]GgmlType{ .q8_0, .q4_1, .q4_k, .q5_k, .q6_k, .iq4_xs, .bf16, .i4, .i4s };

test "mx_matvec off a packed weight equals a CPU dot product and gives a row the same bits whatever the rows beside it: every packed type, 1-8 rows, ragged outputs, a SwiGLU's pair" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    if (!g.ks.packs(.q8_0, 256)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(77);
    const rng = prng.random();
    inline for (packed_types) |ty| {
        for ([_][2]usize{ .{ 2048, 4100 }, .{ 8192, 260 }, .{ 512, 2048 }, .{ 256, 37 } }) |shape| {
            const k = shape[0];
            // The file's own rows are read by whole groups.
            const n = if (ty == .bf16) std.mem.alignBackward(usize, shape[1], 32) else shape[1];
            var w: [2]metal.Buffer = undefined;
            var pw: [2]metal.Buffer = undefined;
            var ref: [2][]f32 = undefined;
            for (0..2) |i| {
                w[i] = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
                ref[i] = try gpa.alloc(f32, k * n);
                try makeWeight(ty, rng, k, n, w[i].bytes(), ref[i]);
                pw[i] = try mxPacked(g, ty, k, n, w[i]);
            }
            defer for (0..2) |i| {
                gpa.free(ref[i]);
                if (pw[i].key() != w[i].key()) pw[i].deinit();
                w[i].deinit();
            };
            const x = try g.dev.buffer(8 * k * 4);
            defer x.deinit();
            const xv = x.as(f32);
            for (xv[0 .. 8 * k]) |*v| v.* = rng.floatNorm(f32);
            const first = try gpa.alloc(f32, 8 * n);
            defer gpa.free(first);
            const o = try g.dev.buffer(8 * n * 4);
            defer o.deinit();
            for ([_]bool{ false, true }) |pair| for ([_]usize{ 8, 1, 2, 3, 5 }) |m| {
                @memset(o.bytes(), 0xff);
                const l = try g.ks.mxMatvec(.{ .ty = ty, .k = k, .n = n, .m = m, .pair = pair });
                try g.run(l, &.{ pw[0], x, o, pw[1] }, &.{ 0, 0, 0, 0 });
                const got = o.as(f32)[0 .. m * n];
                if (m == 8) @memcpy(first, got) else {
                    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(first[0 .. m * n]), std.mem.sliceAsBytes(got));
                    continue;
                }
                for (0..m) |mi| for (0..n) |r| {
                    var sum = [2]f64{ 0, 0 };
                    var scale = [2]f64{ 0, 0 };
                    for (0..2) |half| for (xv[mi * k ..][0..k], ref[half][r * k ..][0..k]) |a, b| {
                        sum[half] += @as(f64, a) * b;
                        scale[half] += @abs(@as(f64, a) * b);
                    };
                    const want = if (pair) silu(sum[0]) * sum[1] else sum[0];
                    const tol = 1e-5 * (if (pair) 1.1 * scale[0] * @abs(sum[1]) + scale[1] * @abs(silu(sum[0])) else scale[0]) + 1e-30;
                    if (!(@abs(want - got[mi * n + r]) <= tol)) {
                        std.debug.print("mx {s} k={d} n={d} pair {}: row {d} out {d}: gpu {d} cpu {d} tol {d}\n", .{ @tagName(ty), k, n, pair, mi, r, got[mi * n + r], want, tol });
                        return error.TestUnexpectedResult;
                    }
                };
            };
        }
    }
}

test "mx_wide off a packed weight equals a CPU dot product of the same halfs: every packed type, ragged rows and outputs, each activation, two rows a token; a row's bits do not hang on the rows beside it" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    if (!g.ks.packs(.q8_0, 256)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(141);
    const rng = prng.random();
    const ctl = try g.dev.buffer(@sizeOf(permalloy.model.Ctl));
    defer ctl.deinit();
    const most = 134;
    const room = std.mem.alignForward(usize, most, 16);
    const Way = struct { act: kernels.Act = .none, half: bool = false, per: usize = 1 };
    const ways = [_]Way{ .{}, .{ .half = true }, .{ .act = .hc }, .{ .act = .swiglu }, .{ .per = 2 } };
    inline for (packed_types) |ty| {
        // A split K with a ragged end, a split K, and a weight of enough groups to go unsplit in tiles of 64 rows.
        for ([_][2]usize{ .{ 8192, 260 }, .{ 2048, 512 }, .{ 256, 8192 } }) |shape| {
            const k = shape[0];
            const n = if (ty == .bf16) std.mem.alignBackward(usize, shape[1], 32) else shape[1];
            const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            const pw = try mxPacked(g, ty, k, n, w);
            defer if (pw.key() != w.key()) pw.deinit();
            const x = try g.dev.buffer(room * k * 2);
            defer x.deinit();
            const xv = x.as(f16)[0 .. room * k];
            for (xv, 0..) |*v, i| v.* = if (i < most * k) @floatCast(rng.floatNorm(f32) * 0.1) else std.math.nan(f16);
            const gate = try g.dev.buffer(most * n * 4);
            defer gate.deinit();
            for (gate.as(f32)[0 .. most * n]) |*v| v.* = (rng.float(f32) - 0.5) * 4;
            const sums = try g.dev.buffer(room * k / 32 * 4);
            defer sums.deinit();
            const out = try g.dev.buffer(most * n * 4);
            defer out.deinit();
            // The products once: every row by some outputs, the last ones too.
            const step = @max(1, n / 97);
            const cols = (n + step - 1) / step + 1;
            const want = try gpa.alloc([2]f64, most * cols);
            defer gpa.free(want);
            for (0..most) |m| for (0..cols) |ci| {
                const c = @min(ci * step, n - 1);
                var sum: f64 = 0;
                var scale: f64 = 0;
                for (xv[m * k ..][0..k], ref[c * k ..][0..k]) |a, b| {
                    sum += @as(f64, a) * b;
                    scale += @abs(@as(f64, a) * b);
                }
                want[m * cols + ci] = .{ sum, scale };
            };
            const first = try gpa.alloc(f32, most * n);
            defer gpa.free(first);
            for (ways) |way| for ([_]usize{ most, 2, 10, 64, 70 }) |rows| {
                if (way.act == .hc and k != 8192) continue;
                ctl.as(permalloy.model.Ctl)[0].n = @intCast(rows / way.per);
                @memset(out.bytes()[0 .. most * n * 4], 0xff);
                @memset(sums.bytes(), 0xff);
                var ls = try g.ks.mxWideSums(k, way.per);
                ls.groups[1] = rows;
                try g.run(ls, &.{ x, sums, ctl }, &.{ 0, 0, 0 });
                var l = try g.ks.mxWide(ty, k, n, way.act, 4, 256, way.half, way.per);
                const tile = kernels.Kernels.wideShape(ty, k, n).tile;
                l.groups[0] = (rows + tile - 1) / tile;
                try g.run(l, &.{ x, pw, out, gate, ctl, sums }, &.{ 0, 0, 0, 0, 0, 0 });
                if (!way.half) {
                    const got = out.as(f32)[0 .. rows * n];
                    if (rows == most) @memcpy(first, got) else try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(first[0 .. rows * n]), std.mem.sliceAsBytes(got));
                    // Nothing behind the last row.
                    if (rows < most) try std.testing.expectEqual(@as(u32, 0xffffffff), out.as(u32)[rows * n]);
                }
                for (0..rows) |m| for (0..cols) |ci| {
                    const c = @min(ci * step, n - 1);
                    var value = want[m * cols + ci][0];
                    var tol = 1e-5 * want[m * cols + ci][1] + 1e-30;
                    switch (way.act) {
                        .hc => {
                            value = if (c < 256) silu(value / 4) else 2 / (1 + @exp(-value / 4));
                            tol += 1e-6 * @abs(value) + 1e-6;
                        },
                        .swiglu => {
                            const s: f64 = silu(@as(f64, gate.as(f32)[m * n + c]));
                            value *= s;
                            tol = tol * @abs(s) + 1e-6 * @abs(value);
                        },
                        else => {},
                    }
                    const got: f64 = if (way.half) out.as(f16)[m * n + c] else out.as(f32)[m * n + c];
                    if (way.half) tol += @abs(value) * 1e-3 + 0x1p-25;
                    if (!(@abs(value - got) <= tol)) {
                        std.debug.print("mx_wide {s} k={d} n={d} rows={d} {}: row {d} out {d}: gpu {d} cpu {d} tol {d}\n", .{ @tagName(ty), k, n, rows, way, m, c, got, value, tol });
                        return error.TestUnexpectedResult;
                    }
                };
            };
        }
    }
}

test "mx_wide_hc equals the CPU's mean over the streams of sigmoid(a . up) times the normed stream: every packed type, ragged rows, floats and halfs" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    if (!g.ks.packs(.q8_0, 256)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(142);
    const rng = prng.random();
    const ctl = try g.dev.buffer(@sizeOf(permalloy.model.Ctl));
    defer ctl.deinit();
    const low = 256;
    const hc = 4;
    const dim = 512;
    const most = 70;
    const room = std.mem.alignForward(usize, most, 16);
    inline for (packed_types) |ty| {
        const w = try g.dev.buffer(kernels.rowBytes(ty, low) * hc * dim);
        defer w.deinit();
        const ref = try gpa.alloc(f32, low * hc * dim);
        defer gpa.free(ref);
        try makeWeight(ty, rng, low, hc * dim, w.bytes(), ref);
        const pw = try mxPacked(g, ty, low, hc * dim, w);
        defer if (pw.key() != w.key()) pw.deinit();
        const a = try g.dev.buffer(room * low * 2);
        defer a.deinit();
        for (a.as(f16)[0 .. room * low]) |*v| v.* = @floatCast((rng.float(f32) - 0.5) * 0.2);
        const hn = try g.dev.buffer(most * hc * dim * 2);
        defer hn.deinit();
        for (hn.as(f16)[0 .. most * hc * dim]) |*v| v.* = @floatCast(rng.float(f32) - 0.5);
        const sums = try g.dev.buffer(room * low / 32 * 4);
        defer sums.deinit();
        const out = try g.dev.buffer(most * dim * 4);
        defer out.deinit();
        const half = try g.dev.buffer(most * dim * 2);
        defer half.deinit();
        for ([_]usize{ 1, 9, 32, most }) |rows| {
            ctl.as(permalloy.model.Ctl)[0].n = @intCast(rows);
            @memset(out.bytes(), 0xff);
            var ls = try g.ks.mxWideSums(low, 1);
            ls.groups[1] = rows;
            try g.run(ls, &.{ a, sums, ctl }, &.{ 0, 0, 0 });
            var l = try g.ks.mxWideHc(ty, low, dim, hc);
            l.groups[0] = (rows + kernels.Kernels.WIDE_HC_ROWS - 1) / kernels.Kernels.WIDE_HC_ROWS;
            try g.run(l, &.{ a, pw, hn, out, half, ctl, sums }, &.{ 0, 0, 0, 0, 0, 0, 0 });
            for (0..rows) |m| for (0..dim) |i| {
                var want: f64 = 0;
                var tol: f64 = 1e-7;
                for (0..hc) |s| {
                    var sum: f64 = 0;
                    var scale: f64 = 0;
                    for (a.as(f16)[m * low ..][0..low], ref[(s * dim + i) * low ..][0..low]) |x, v| {
                        sum += @as(f64, x) * v;
                        scale += @abs(@as(f64, x) * v);
                    }
                    const h: f64 = hn.as(f16)[(m * hc + s) * dim + i];
                    want += h / (1 + @exp(-sum)) / hc;
                    tol += @abs(h) * (1e-5 * scale + 1e-6) / hc;
                }
                const got: f64 = out.as(f32)[m * dim + i];
                if (!(@abs(want - got) <= tol)) {
                    std.debug.print("mx_wide_hc {s} rows={d}: row {d} dim {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), rows, m, i, got, want });
                    return error.TestUnexpectedResult;
                }
                try std.testing.expectApproxEqAbs(want, @as(f64, half.as(f16)[m * dim + i]), tol + @abs(want) * 1e-3 + 0x1p-25);
            };
            if (rows < most) try std.testing.expectEqual(@as(u32, 0xffffffff), out.as(u32)[rows * dim]);
        }
    }
}

test "mx_matvec's own outputs equal the CPU's: GatedDeltaNet's conv with its state, fewer tokens than rows, and the hyper-connection's low rank and injection" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    if (!g.ks.packs(.q8_0, 256)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(78);
    const rng = prng.random();
    // Channels of the conv end inside a group of 32 rows; outputs past them are plain.
    const k = 2048;
    const n = 300;
    const ch = 200;
    const taps = 4;
    const state_slots = 3;
    const slot = ch * (taps - 1) + 8;
    const cur = 1;
    const cw = try g.dev.buffer(ch * taps * 4);
    defer cw.deinit();
    for (cw.as(f32)[0 .. ch * taps]) |*v| v.* = rng.float(f32) - 0.5;
    const cs = try g.dev.buffer(state_slots * slot * 4);
    defer cs.deinit();
    const x = try g.dev.buffer(5 * k * 4);
    defer x.deinit();
    for (x.as(f32)[0 .. 5 * k]) |*v| v.* = (rng.float(f32) - 0.5) * 0.1;
    const o = try g.dev.buffer(5 * n * 4);
    defer o.deinit();
    inline for (packed_types) |ty| if (ty != .bf16) {
        const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
        defer w.deinit();
        const ref = try gpa.alloc(f32, k * n);
        defer gpa.free(ref);
        try makeWeight(ty, rng, k, n, w.bytes(), ref);
        const pw = try mxPacked(g, ty, k, n, w);
        defer pw.deinit();
        for ([_][2]usize{ .{ 1, 1 }, .{ 2, 2 }, .{ 5, 5 }, .{ 5, 2 } }) |rows| {
            const m = rows[0];
            const ctl = try control(g, 0, @intCast(rows[1]));
            defer ctl.deinit();
            ctl.as(permalloy.model.Ctl)[0].cur = cur;
            const before = try gpa.alloc(f32, state_slots * slot);
            defer gpa.free(before);
            for (before) |*v| v.* = rng.float(f32) - 0.5;
            @memcpy(cs.as(f32)[0..before.len], before);
            try g.run(try g.ks.mxMatvec(.{ .ty = ty, .k = k, .n = n, .m = m, .act = .conv, .conv = .{ .ch = ch, .taps = taps, .slots = state_slots, .slot = slot } }), &.{ pw, x, o, cw, cs, ctl }, &.{ 0, 0, 0, 0, 0, 0 });
            for (0..n) |r| {
                // The taps' window: the state's inputs, then the tokens'; an input's error follows its sum's magnitudes.
                var window: [taps - 1 + 5]f64 = undefined;
                var err: [taps - 1 + 5]f64 = @splat(0);
                if (r < ch) for (0..taps - 1) |t| {
                    window[t] = before[cur * slot + r * (taps - 1) + t];
                };
                for (0..rows[1]) |mi| {
                    var sum: f64 = 0;
                    var scale: f64 = 0;
                    for (x.as(f32)[mi * k ..][0..k], ref[r * k ..][0..k]) |a, b| {
                        sum += @as(f64, a) * b;
                        scale += @abs(@as(f64, a) * b);
                    }
                    window[taps - 1 + mi] = sum;
                    err[taps - 1 + mi] = 1e-5 * scale + 1e-30;
                    var want = sum;
                    var tol = err[taps - 1 + mi];
                    if (r < ch) {
                        want = 0;
                        tol = 1e-6;
                        for (0..taps) |t| {
                            const c: f64 = cw.as(f32)[r * taps + t];
                            want += c * window[mi + t];
                            tol += 1.1 * @abs(c) * (err[mi + t] + 1e-6 * @abs(window[mi + t]));
                        }
                        want = silu(want);
                    }
                    try std.testing.expectApproxEqAbs(want, @as(f64, o.as(f32)[mi * n + r]), tol);
                    // A token leaves its window in its slot, the last slot taking every later one.
                    if (r < ch and (mi < state_slots - 1 or mi + 1 == rows[1])) for (0..taps - 1) |t| {
                        const kept: f64 = cs.as(f32)[@as(usize, @min(mi, state_slots - 1)) * slot + r * (taps - 1) + t];
                        try std.testing.expectApproxEqAbs(window[mi + 1 + t], kept, err[mi + 1 + t] + 1e-6 * @abs(kept));
                    };
                }
            }
        }
        const low = 260;
        const hc = 4;
        try g.run(try g.ks.mxMatvec(.{ .ty = ty, .k = k, .n = n, .m = 3, .act = .hc, .hc = hc, .low = low }), &.{ pw, x, o }, &.{ 0, 0, 0 });
        for (0..3) |mi| for (0..n) |r| {
            var sum: f64 = 0;
            var scale: f64 = 0;
            for (x.as(f32)[mi * k ..][0..k], ref[r * k ..][0..k]) |a, b| {
                sum += @as(f64, a) * b;
                scale += @abs(@as(f64, a) * b);
            }
            const want = if (r < low) silu(sum / hc) else 2 / (1 + @exp(-sum / hc));
            try std.testing.expectApproxEqAbs(want, @as(f64, o.as(f32)[mi * n + r]), 1e-5 * scale + 1e-6 * @abs(want) + 1e-6);
        };
    };
}

test "real tensors: one of each type in the pack, rows sampled through the no-copy mapping" {
    const path = std.mem.span(permalloy.os.setting("PERMALLOY_TEST_GGUF") orelse return error.SkipZigTest);
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var f = try permalloy.gguf.File.open(gpa, path);
    defer f.deinit();
    const page = std.heap.pageSize();
    const shard = try g.dev.bufferNoCopy(f.maps[0][0 .. f.maps[0].len / page * page]);
    defer shard.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    var seen: [64]bool = @splat(false);
    for (f.tensors.keys(), f.tensors.values()) |name, t| {
        if (t.shard != 0 or t.n_dims < 2 or seen[@backingInt(t.ty)] or t.dims[0] % 32 != 0) continue;
        seen[@backingInt(t.ty)] = true;
        const k: usize = @intCast(t.dims[0]);
        const rows: usize = @intCast(t.elems() / k);
        const n = @min(rows, 512);
        const row0 = prng.random().uintLessThan(usize, rows - n + 1);
        const rb = kernels.rowBytes(t.ty, k);
        const ref = try gpa.alloc(f32, k * n);
        defer gpa.free(ref);
        try quants.dequantize(t.ty, t.data[row0 * rb ..][0 .. n * rb], ref);
        std.debug.print("  {s} {s} rows {d}..{d} of {d}x{d}\n", .{ @tagName(t.ty), name, row0, row0 + n, rows, k });
        for ([_]usize{ 1, 8 }) |m| try checkMatvec(g, t.ty, k, n, m, shard, @intCast(t.offset + row0 * rb), ref, prng.random());
    }
}

/// The distinct experts among the first `n * picks` picks, as `kernels/moe_share.metal` counts them.
fn distinctPicks(ids: []const u32) usize {
    var distinct: usize = 0;
    for (ids, 0..) |id, i| {
        if (std.mem.indexOfScalar(u32, ids[0..i], id) == null) distinct += 1;
    }
    return distinct;
}

test "PERMALLOY_SHARE's count of distinct experts in a forward equals the CPU's: 1-6 rows, no, some and full sharing" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    const picks = 8;
    const rows = permalloy.model.slots;
    const p = try g.ks.get("moe_share", &.{.{ .name = "PICKS", .value = picks }});
    const pick = try g.dev.buffer(rows * picks * 8);
    defer pick.deinit();
    const counts = try g.dev.buffer((rows + 1) * 64 * 4);
    defer counts.deinit();
    const ctl = try g.dev.buffer(@sizeOf(permalloy.model.Ctl));
    defer ctl.deinit();
    var prng = std.Random.DefaultPrng.init(29);
    const rng = prng.random();
    var want: [(rows + 1) * 64]u32 = @splat(0);
    @memset(counts.bytes(), 0);
    // Each row picks 8 different experts out of a pool: a pool of 8 makes every row pick the same ones, 256 makes
    // shared picks rare.
    for ([_]u32{ 8, 12, 24, 64, 256 }) |pool_size| for (1..rows + 1) |n| for (0..3) |_| {
        var ids: [rows * picks]u32 = undefined;
        var all: [256]u32 = undefined;
        for (0..n) |t| {
            for (all[0..pool_size], 0..) |*e, i| e.* = @intCast(i);
            rng.shuffle(u32, all[0..pool_size]);
            for (0..picks) |i| {
                ids[t * picks + i] = all[i];
                pick.as(u32)[2 * (t * picks + i)] = all[i];
                pick.as(f32)[2 * (t * picks + i) + 1] = rng.float(f32);
            }
        }
        // Picks past row n are not the forward's: they must not count.
        for (n * picks..rows * picks) |z| pick.as(u32)[2 * z] = 1000 + @as(u32, @intCast(z));
        ctl.as(u32)[1] = @intCast(n);
        want[n * 64 + distinctPicks(ids[0 .. n * picks])] += 1;
        try g.run(.{ .pipeline = p, .groups = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } }, &.{ pick, counts, ctl }, &.{ 0, 0, 0 });
    };
    try std.testing.expectEqualSlices(u32, &want, counts.as(u32)[0..want.len]);
    // The pool of 8 made full sharing happen for every row count: 8 distinct experts, 3 times each at least.
    for (1..rows + 1) |n| try std.testing.expect(want[n * 64 + picks] >= 3);
}

test "draft_screen keeps the best places of the head's shortlist down to a step of its scale, at most KEEP, with their ids or those of a list, and passes over ids that are not the shortlist's" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(37);
    const rng = prng.random();
    const below = 3200;
    const start = 9024;
    const special = 9036;
    const group = 50;
    const seen = 70;
    const keep = 64;
    const places = below + group + seen;
    // The first places stand for the ids 0 to `below`, or for those of a list.
    var pipes: [2]metal.Pipeline = undefined;
    for (&pipes, 0..) |*p, listed| p.* = try g.ks.get("draft_screen", &.{
        .{ .name = "BELOW", .value = below }, .{ .name = "START", .value = start }, .{ .name = "SPECIAL", .value = special },
        .{ .name = "GROUP", .value = group }, .{ .name = "SEEN", .value = seen },   .{ .name = "KEEP", .value = keep },
        .{ .name = "LISTED", .value = @intCast(listed) },
    });
    const own = try g.dev.buffer(below * 4);
    defer own.deinit();
    for (own.as(u32), 0..) |*id, i| id.* = @intCast(2 * i + 1);
    const scores = try g.dev.buffer(places * 4);
    defer scores.deinit();
    const far = try g.dev.buffer(seen * 4);
    defer far.deinit();
    const kept = try g.dev.buffer((1 + 2 * keep) * 4);
    defer kept.deinit();
    const most = try g.dev.buffer(below / 32 * 4);
    defer most.deinit();
    // Every third of the conversation's places is empty.
    for (far.as(u32), 0..) |*id, i| id.* = if (i % 3 == 2) 0 else @intCast(4000 + 7 * i);
    for (0..80) |trial| {
        const listed = trial >= 40;
        const x = scores.as(f32);
        // A usual spread, or more than KEEP places in the first step.
        for (x) |*v| v.* = if (trial % 10 == 9) 5 else rng.floatNorm(f32) * 3;
        // Better scores where no id stands, which must not count; and a winner in each part.
        for (x[below..][0 .. special - start]) |*v| v.* = 50;
        for (x[below + group ..], far.as(u32)) |*v, id| if (id == 0) {
            v.* = 60;
        };
        if (trial % 10 != 9) x[switch (trial % 4) {
            0 => rng.uintLessThan(usize, below),
            1 => below + special - start + rng.uintLessThan(usize, group - (special - start)),
            2 => below + group + 3 * rng.uintLessThan(usize, seen / 3),
            else => 0,
        }] = 20;
        for (most.as(f32), 0..) |*v, i| v.* = std.mem.max(f32, x[i * 32 ..][0..32]);
        const args = [_]metal.Buffer{ scores, far, kept, most, own };
        const offs: [args.len]usize = @splat(0);
        const n_args: usize = if (listed) 5 else 4;
        try g.run(.{ .pipeline = pipes[@intFromBool(listed)], .groups = .{ 1, 1, 1 }, .group = .{ 1024, 1, 1 } }, args[0..n_args], offs[0..n_args]);
        const counts = struct {
            fn at(i: usize, ids: []const u32) bool {
                return i < below or (i < below + group and i >= below + special - start) or (i >= below + group and ids[i - below - group] != 0);
            }
        }.at;
        var top: f32 = -std.math.inf(f32);
        for (x, 0..) |v, i| if (counts(i, far.as(u32))) {
            top = @max(top, v);
        };
        var bins: [96]usize = @splat(0);
        for (x, 0..) |v, i| if (counts(i, far.as(u32)) and (top - v) * 8 < 96) {
            bins[@intFromFloat((top - v) * 8)] += 1;
        };
        var held: usize = 0;
        const least = for (bins, 0..) |n, b| {
            if (held + n > keep) break b;
            held += n;
        } else 96;
        const n = kept.as(u32)[0];
        const ids = kept.as(u32)[1..][0..keep];
        const at = kept.as(u32)[1 + keep ..][0..keep];
        try std.testing.expectEqual(if (held == 0) keep else held, n);
        if (held == 0) {
            // The first KEEP places, in order.
            var i: usize = 0;
            for (at[0..n]) |place| {
                while (!counts(i, far.as(u32)) or (top - x[i]) * 8 >= 1) i += 1;
                try std.testing.expectEqual(if (i < below) i else i - (special - start), place);
                i += 1;
            }
        }
        for (ids[n..]) |id| try std.testing.expectEqual(ids[0], id);
        for (ids[0..n], at[0..n], 0..) |id, place, j| {
            // The shortlist has the specials and the conversation's ids right behind the first ones.
            const i = if (place < below) place else place + special - start;
            try std.testing.expect(counts(i, far.as(u32)));
            try std.testing.expectEqual(if (i < below) (if (listed) own.as(u32)[i] else i) else if (i < below + group) start + i - below else far.as(u32)[i - below - group], id);
            try std.testing.expect(@as(usize, @intFromFloat((top - x[i]) * 8)) < @max(least, 1));
            try std.testing.expect(std.mem.indexOfScalar(u32, at[0..j], place) == null);
        }
    }
}

test "draft_pick draws from the distribution the sampler's chain leaves over the shortlist's best, or over those draft_screen kept, as the CPU does, and hands the next pass its token row and its grids or none" {
    const model = permalloy.model;
    const sample = permalloy.sample;
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(71);
    const rng = prng.random();
    const below = 3000;
    const specials = 20;
    const special_from = 9000;
    const far_n = 37;
    const places = below + specials + far_n;
    const dim = 8;
    const steps = 5;
    const pipe = try g.ks.get("draft_pick", &.{ .{ .name = "DIM", .value = dim }, .{ .name = "STEPS", .value = steps }, .{ .name = "CANDS", .value = sample.max_cands } });
    const keep = 40;
    const screened = try g.ks.get("draft_pick", &.{ .{ .name = "DIM", .value = dim }, .{ .name = "STEPS", .value = steps }, .{ .name = "CANDS", .value = sample.max_cands }, .{ .name = "KEEP", .value = keep } });
    // draft_screen's: a count, ids, places.
    const kept = try g.dev.buffer((1 + 2 * keep) * 4);
    defer kept.deinit();
    const fine = try g.dev.buffer(keep * 4);
    defer fine.deinit();
    const logits = try g.dev.buffer(places * 4);
    const far = try g.dev.buffer(far_n * 4);
    const pick = try g.dev.buffer(@sizeOf(model.Pick));
    const drawn = try g.dev.buffer(2 * @sizeOf(model.Drawn));
    const embd = try g.dev.buffer((below + specials) * dim * 2);
    const far_embd = try g.dev.buffer(far_n * dim * 2);
    const row = try g.dev.buffer(dim * 2);
    const plan = try g.dev.buffer(steps * 12);
    const grids = try g.dev.buffer(steps * 12);
    const bufs = [_]metal.Buffer{ logits, far, pick, drawn, drawn, embd, far_embd, row, plan, grids };
    defer for (bufs, 0..) |b, i| if (i != 4) b.deinit();
    for (far.as(u32), 0..) |*id, i| id.* = @intCast(4000 + 7 * i);
    for (embd.as(u16), 0..) |*v, i| v.* = @truncate(i *% 31);
    for (far_embd.as(u16), 0..) |*v, i| v.* = @truncate(i *% 57 + 5);
    for (plan.as(u32), 0..) |*v, i| v.* = @intCast(i + 1);
    const orders = [_][]const sample.Stage{ &.{ .top_p, .top_k, .temperature }, &.{ .top_k, .temperature, .top_p }, &.{ .min_p, .temperature }, &.{ .top_k, .top_p, .min_p, .temperature } };
    for (0..60) |trial| {
        // Whole and half steps, so that ties are common.
        for (logits.as(f32)) |*v| v.* = @round(rng.floatNorm(f32) * 4) / 2;
        // A clear winner now and then, in each part of the list.
        if (trial % 4 == 1) logits.as(f32)[rng.uintLessThan(usize, below)] = 30;
        if (trial % 4 == 2) logits.as(f32)[below + rng.uintLessThan(usize, specials)] = 30;
        if (trial % 4 == 3) logits.as(f32)[below + specials + rng.uintLessThan(usize, far_n)] = 30;
        const sp = sample.Sampler{ .temperature = 0.7 + 0.1 * @as(f32, @floatFromInt(trial % 5)), .top_k = if (trial % 3 == 0) 0 else 20, .top_p = 0.9, .min_p = 0.05, .rng = .init(1), .order = orders[trial % orders.len] };
        const o = &pick.as(model.Pick)[0];
        o.* = sp.forGpu().?;
        o.places = places;
        o.below = below;
        o.special_from = special_from;
        o.specials = specials;
        o.keep = sample.max_cands;
        o.chain = 0.4;
        o.least = if (trial % 2 == 0) 0 else 0.35;
        o.u = rng.float(f32);
        o.last = @intFromBool(trial % 7 == 6);
        drawn.as(model.Drawn)[0].run = 0.9;
        @memset(grids.as(u32), 99);
        try g.run(.{ .pipeline = pipe, .groups = .{ 1, 1, 1 }, .group = .{ 1024, 1, 1 } }, &bufs, &.{ 0, 0, 0, @sizeOf(model.Drawn), 0, 0, 0, 0, 0, 0 });

        // The CPU's: the places sorted best first, the lower id on a tie, then the sampler's own `propose`.
        var order: [places]u32 = undefined;
        for (&order, 0..) |*p, i| p.* = @intCast(i);
        const ids = struct {
            logits: []const f32,
            far: []const u32,
            fn of(s: @This(), p: u32) u32 {
                return if (p < below) p else if (p < below + specials) special_from + p - below else s.far[p - below - specials];
            }
            fn better(s: @This(), a: u32, b: u32) bool {
                return s.logits[a] > s.logits[b] or (s.logits[a] == s.logits[b] and s.of(a) < s.of(b));
            }
        }{ .logits = logits.as(f32), .far = far.as(u32) };
        std.mem.sort(u32, &order, ids, @TypeOf(ids).better);
        var cands: [sample.max_cands]model.Cand = undefined;
        for (&cands, order[0..sample.max_cands]) |*c, p| c.* = .{ .id = ids.of(p), .logit = logits.as(f32)[p] };
        var q: sample.Proposal = .{};
        sp.propose(&cands, &q);
        const d = &drawn.as(model.Drawn)[1];
        try std.testing.expectEqual(q.n, d.n);
        try std.testing.expectEqualSlices(u32, q.ids[0..q.n], d.ids[0..q.n]);
        for (q.p[0..q.n], d.p[0..q.n]) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
        // The draw: the first candidate the chances up to it exceed `u`.
        var sum: f64 = 0;
        const at = for (d.p[0..q.n], 0..) |p, i| {
            sum += p;
            if (sum > o.u + 1e-6) break i;
        } else q.n - 1;
        if (@abs(sum - o.u) > 1e-5 and @abs(sum - d.p[at] - o.u) > 1e-5) try std.testing.expectEqual(d.ids[at], d.id);
        const own = std.mem.indexOfScalar(u32, d.ids[0..q.n], d.id).?;
        try std.testing.expectApproxEqAbs(0.9 * d.p[own], d.run, 1e-5);
        const worth = 0.9 * d.p[0] >= o.least;
        try std.testing.expectEqual(@as(u32, @intFromBool(worth)), d.kept);
        const more = worth and o.last == 0 and d.run >= o.chain;
        try std.testing.expectEqual(@as(u32, @intFromBool(more)), d.more);
        for (grids.as(u32), plan.as(u32)) |a, b| try std.testing.expectEqual(if (more) b else 0, a);
        const p = order[own];
        const want = if (p < below + specials) embd.as(u16)[p * dim ..][0..dim] else far_embd.as(u16)[(p - below - specials) * dim ..][0..dim];
        try std.testing.expectEqualSlices(u16, want, row.as(u16)[0..dim]);

        // The best places alone, in any order, as draft_screen leaves them, with their scores in a buffer of their own.
        const n = keep - trial % 7;
        var best: [keep]u32 = undefined;
        @memcpy(best[0..n], order[0..n]);
        rng.shuffle(u32, best[0..n]);
        kept.as(u32)[0] = @intCast(n);
        for (best[0..n], 0..) |place, i| {
            kept.as(u32)[1 + i] = ids.of(place);
            kept.as(u32)[1 + keep + i] = place;
            fine.as(f32)[i] = logits.as(f32)[place];
        }
        sp.propose(cands[0..n], &q);
        try g.run(.{ .pipeline = screened, .groups = .{ 1, 1, 1 }, .group = .{ 1024, 1, 1 } }, &([_]metal.Buffer{fine} ++ bufs[1..].* ++ [_]metal.Buffer{kept}), &.{ 0, 0, 0, @sizeOf(model.Drawn), 0, 0, 0, 0, 0, 0, 0 });
        try std.testing.expectEqual(q.n, d.n);
        try std.testing.expectEqualSlices(u32, q.ids[0..q.n], d.ids[0..q.n]);
        for (q.p[0..q.n], d.p[0..q.n]) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
        const drew = order[std.mem.indexOfScalar(u32, d.ids[0..q.n], d.id).?];
        const its = if (drew < below + specials) embd.as(u16)[drew * dim ..][0..dim] else far_embd.as(u16)[(drew - below - specials) * dim ..][0..dim];
        try std.testing.expectEqualSlices(u16, its, row.as(u16)[0..dim]);
    }
}

test "a token's rows through one matvec (PERMALLOY_PER_ONCE) leave the outputs of a matvec a row, bit for bit: every type, 4 and 8 rows" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(83);
    const rng = prng.random();
    const k = 4096;
    const n = 64;
    inline for (all_types) |ty| {
        const ref = try gpa.alloc(f32, k * n);
        defer gpa.free(ref);
        const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
        defer w.deinit();
        try makeWeight(ty, rng, k, n, w.bytes(), ref);
        for ([_]usize{ 4, 8 }) |m| {
            const x = try g.dev.buffer(m * k * 4);
            defer x.deinit();
            for (x.as(f32)) |*v| v.* = rng.floatNorm(f32);
            const together = try g.dev.buffer(m * n * 4);
            defer together.deinit();
            const apart = try g.dev.buffer(m * n * 4);
            defer apart.deinit();
            try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m }), &.{ w, x, together }, &.{ 0, 0, 0 });
            for (0..m) |i| try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n }), &.{ w, x, apart }, &.{ 0, i * k * 4, i * n * 4 });
            try std.testing.expectEqualSlices(u32, apart.as(u32), together.as(u32));
        }
    }
}

test "a forward's rows in parts (Kernels.rowsAtOnce) leave the outputs of one matvec, bit for bit: every type, the hyper-connections' product at 6 to 8 rows" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(89);
    const rng = prng.random();
    const k = 8192;
    const n = 260;
    inline for (all_types) |ty| {
        const ref = try gpa.alloc(f32, k * n);
        defer gpa.free(ref);
        const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
        defer w.deinit();
        try makeWeight(ty, rng, k, n, w.bytes(), ref);
        const x = try g.dev.buffer(8 * k * 4);
        defer x.deinit();
        for (x.as(f32)) |*v| v.* = rng.floatNorm(f32);
        for ([_]usize{ 6, 7, 8 }) |m| {
            const together = try g.dev.buffer(m * n * 4);
            defer together.deinit();
            const parts = try g.dev.buffer(m * n * 4);
            defer parts.deinit();
            var mat = kernels.Mat{ .ty = ty, .k = k, .n = n, .m = m, .act = .hc, .hc = 4, .low = 256 };
            try g.run(try g.ks.matvec(mat), &.{ w, x, together }, &.{ 0, 0, 0 });
            const part = g.ks.rowsAtOnce(k, m);
            // Without Dynamic Caching a row is a threadgroup as it is.
            try std.testing.expectEqual(if (g.dev.dynamicCaching()) (m + 1) / 2 else m, part);
            var row: usize = 0;
            while (row < m) : (row += part) {
                mat.m = @min(part, m - row);
                try g.run(try g.ks.matvec(mat), &.{ w, x, parts }, &.{ 0, row * k * 4, row * n * 4 });
            }
            try std.testing.expectEqualSlices(u32, together.as(u32), parts.as(u32));
        }
    }
}

test "screen_pick lists the best ids of a row down to a step of its scale, at most KEEP; screen_put writes their scores over the coarse ones" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(91);
    const rng = prng.random();
    const vocab = 50_000;
    const keep = 256;
    const m = 3;
    const pick = try g.ks.get("screen_pick", &.{ .{ .name = "VOCAB", .value = vocab }, .{ .name = "KEEP", .value = keep } });
    const put = try g.ks.get("screen_put", &.{ .{ .name = "VOCAB", .value = vocab }, .{ .name = "KEEP", .value = keep }, .{ .name = "M", .value = m } });
    const logits = try g.dev.buffer(m * vocab * 4);
    defer logits.deinit();
    const list = try g.dev.buffer(m * keep * 4);
    defer list.deinit();
    var fine: [m]metal.Buffer = undefined;
    for (&fine) |*b| b.* = try g.dev.buffer(keep * 4);
    defer for (fine) |b| b.deinit();
    const before = try gpa.alloc(f32, m * vocab);
    defer gpa.free(before);
    // Rows of a usual spread, of few ids near the maximum, and with more than KEEP ids in the first step (its first ones listed).
    for (before, 0..) |*v, i| v.* = switch (i / vocab) {
        0 => rng.floatNorm(f32) * 3,
        1 => if (i % 1000 == 7) 40 + rng.float(f32) * 8 else -100,
        else => if (i % 10 == 0) 5 else -5,
    };
    @memcpy(logits.as(f32), before);
    const spans = (vocab + 31) / 32;
    const most = try g.dev.buffer(m * spans * 4);
    defer most.deinit();
    for (0..m) |r| for (0..spans) |s| {
        most.as(f32)[r * spans + s] = std.mem.max(f32, before[r * vocab ..][s * 32 .. @min((s + 1) * 32, vocab)]);
    };
    try g.run(.{ .pipeline = pick, .groups = .{ m, 1, 1 }, .group = .{ 1024, 1, 1 } }, &.{ logits, list, most }, &.{ 0, 0, 0 });
    var listed = try gpa.alloc(bool, m * vocab);
    defer gpa.free(listed);
    @memset(listed, false);
    for (0..m) |r| {
        const x = before[r * vocab ..][0..vocab];
        const ids = list.as(u32)[r * keep ..][0..keep];
        for (ids) |id| listed[r * vocab + id] = true;
        const top = std.mem.max(f32, x);
        var bins: [64]usize = @splat(0);
        for (x) |v| {
            const below = (top - v) * 4;
            if (below < 64) bins[@intFromFloat(below)] += 1;
        }
        var held: usize = 0;
        const least = for (bins, 0..) |n, b| {
            if (held + n > keep) break b;
            held += n;
        } else 64;
        var first: usize = 0;
        for (x, 0..) |v, id| {
            const below = (top - v) * 4;
            var in = below < 64 and @as(usize, @intFromFloat(below)) < @max(least, 1);
            if (least == 0 and in) {
                first += 1;
                in = first <= keep;
            }
            try std.testing.expectEqual(in, listed[r * vocab + id]);
        }
    }
    for (fine, 0..) |b, r| for (b.as(f32), list.as(u32)[r * keep ..][0..keep]) |*v, id| {
        v.* = @floatFromInt(1000 * r + id);
    };
    try g.run(.{ .pipeline = put, .groups = .{ keep / 64, m, 1 }, .group = .{ 64, 1, 1 } }, &.{ logits, list, fine[0], fine[1], fine[2] }, &.{ 0, 0, 0, 0, 0 });
    for (logits.as(f32), before, listed, 0..) |now, was, in, i| try std.testing.expectEqual(if (in) @as(f32, @floatFromInt(1000 * (i / vocab) + i % vocab)) else was, now);
}

test "screen_ban takes a request's banned ids out of every row and off their spans' maxima, so that screen_pick lists the best of the others" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(93);
    const rng = prng.random();
    const vocab = 50_010;
    const keep = 256;
    const m = 3;
    const spans = (vocab + 31) / 32;
    const ban = try g.ks.get("screen_ban", &.{.{ .name = "VOCAB", .value = vocab }});
    const pick = try g.ks.get("screen_pick", &.{ .{ .name = "VOCAB", .value = vocab }, .{ .name = "KEEP", .value = keep } });
    const logits = try g.dev.buffer(m * vocab * 4);
    defer logits.deinit();
    const most = try g.dev.buffer(m * spans * 4);
    defer most.deinit();
    const list = try g.dev.buffer(m * keep * 4);
    defer list.deinit();
    const banned = try g.dev.buffer(65 * 4);
    defer banned.deinit();
    // Two in one span, the last id (its span is a short one), and one that is not among the best anyway.
    const ids = [_]u32{ 31_000, 31_007, vocab - 1, 12 };
    banned.as(u32)[0] = ids.len;
    @memcpy(banned.as(u32)[1..][0..ids.len], &ids);
    const x = logits.as(f32);
    for (x) |*v| v.* = rng.floatNorm(f32) * 3;
    // The first banned id has all of the chance: every other id is off the scale below it.
    for (0..m) |r| {
        x[r * vocab + ids[0]] = 60;
        x[r * vocab + ids[1]] = 58;
        x[r * vocab + ids[2]] = 57;
        x[r * vocab + 777] = 14;
        for (0..spans) |s| most.as(f32)[r * spans + s] = std.mem.max(f32, x[r * vocab ..][s * 32 .. @min((s + 1) * 32, vocab)]);
    }
    const before = try gpa.dupe(f32, x);
    defer gpa.free(before);
    try g.run(.{ .pipeline = ban, .groups = .{ 1, 1, 1 }, .group = .{ m, 1, 1 } }, &.{ logits, most, banned }, &.{ 0, 0, 0 });
    try g.run(.{ .pipeline = pick, .groups = .{ m, 1, 1 }, .group = .{ 1024, 1, 1 } }, &.{ logits, list, most }, &.{ 0, 0, 0 });
    for (0..m) |r| {
        const row = x[r * vocab ..][0..vocab];
        for (row, before[r * vocab ..][0..vocab], 0..) |now, was, id| {
            const out = std.mem.findScalar(u32, &ids, @intCast(id)) != null;
            try std.testing.expectEqual(if (out) -std.math.inf(f32) else was, now);
        }
        for (0..spans) |s| try std.testing.expectEqual(std.mem.max(f32, row[s * 32 .. @min((s + 1) * 32, vocab)]), most.as(f32)[r * spans + s]);
        // The scale starts at the best of the others now: it is listed, and so is every id within 4 of it.
        const listed = list.as(u32)[r * keep ..][0..keep];
        for (ids) |id| try std.testing.expect(std.mem.findScalar(u32, listed, id) == null);
        for (row, 0..) |v, id| if (v > 10) try std.testing.expect(std.mem.findScalar(u32, listed, @intCast(id)) != null);
    }
}

test "logits that are not finite numbers: draft_screen keeps no place, draft_pick makes no draft and ends the run, screen_pick lists the first id; some among finite ones are passed over" {
    const model = permalloy.model;
    const cands = permalloy.sample.max_cands;
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const below = 3200;
    const group = 32;
    const keep = 32;
    const screen = try g.ks.get("draft_screen", &.{
        .{ .name = "BELOW", .value = below }, .{ .name = "START", .value = 9024 }, .{ .name = "SPECIAL", .value = 9024 },
        .{ .name = "GROUP", .value = group }, .{ .name = "SEEN", .value = 4 },     .{ .name = "KEEP", .value = keep },
    });
    const listing = try g.ks.get("screen_pick", &.{ .{ .name = "VOCAB", .value = below + group }, .{ .name = "KEEP", .value = keep } });
    const dim = 8;
    const steps = 5;
    var picks: [2]metal.Pipeline = undefined;
    for (&picks, [_]usize{ 0, keep }) |*p, n| p.* = try g.ks.get("draft_pick", &.{ .{ .name = "DIM", .value = dim }, .{ .name = "STEPS", .value = steps }, .{ .name = "CANDS", .value = cands }, .{ .name = "KEEP", .value = @intCast(n) } });
    const Bufs = struct { scores: metal.Buffer, far: metal.Buffer, kept: metal.Buffer, most: metal.Buffer, list: metal.Buffer, fine: metal.Buffer, pick: metal.Buffer, drawn: metal.Buffer, embd: metal.Buffer, far_embd: metal.Buffer, row: metal.Buffer, plan: metal.Buffer, grids: metal.Buffer };
    const sizes = [_]usize{ (below + group + 4) * 4, 16, (1 + 2 * keep) * 4, (below / 32 + 1) * 4, keep * 4, keep * 4, @sizeOf(model.Pick), 2 * @sizeOf(model.Drawn), (below + group) * dim * 2, 4 * dim * 2, dim * 2, steps * 12, steps * 12 };
    var bufs: [sizes.len]metal.Buffer = undefined;
    for (&bufs, sizes) |*b, n| b.* = try g.dev.buffer(n);
    defer for (bufs) |b| b.deinit();
    const b: Bufs = .{ .scores = bufs[0], .far = bufs[1], .kept = bufs[2], .most = bufs[3], .list = bufs[4], .fine = bufs[5], .pick = bufs[6], .drawn = bufs[7], .embd = bufs[8], .far_embd = bufs[9], .row = bufs[10], .plan = bufs[11], .grids = bufs[12] };
    @memset(b.plan.as(u32), 3);
    const o = &b.pick.as(model.Pick)[0];
    o.* = .{ .places = below + group, .below = below, .special_from = 9024, .specials = group, .keep = cands, .stages = 4, .u = 0.5 };
    // Every one the same; or a few of them, `at` the best of the others.
    const at = 77;
    for ([_]struct { all: ?f32, few: f32 }{ .{ .all = nan, .few = nan }, .{ .all = -inf, .few = -inf }, .{ .all = inf, .few = inf }, .{ .all = null, .few = inf }, .{ .all = null, .few = nan }, .{ .all = null, .few = -inf } }) |c| {
        const x = b.scores.as(f32);
        for (x, 0..) |*v, i| v.* = c.all orelse if (i % 50 == 3) c.few else if (i == at) 9 else @as(f32, @floatFromInt(i % 7)) * 0.1;
        for (b.most.as(f32), 0..) |*v, s| {
            v.* = -inf;
            for (x[s * 32 ..][0..32]) |e| v.* = @max(v.*, e);
        }
        const some = c.all == null and c.few != inf;
        // What a pass before left.
        @memset(b.kept.as(u32), 5);
        try g.run(.{ .pipeline = screen, .groups = .{ 1, 1, 1 }, .group = .{ 1024, 1, 1 } }, &.{ b.scores, b.far, b.kept, b.most }, &.{ 0, 0, 0, 0 });
        const n = b.kept.as(u32)[0];
        try std.testing.expectEqual(some, n != 0);
        if (some) try std.testing.expect(std.mem.indexOfScalar(u32, b.kept.as(u32)[1..][0..n], at) != null);
        for (b.kept.as(u32)[1..][0..n]) |id| try std.testing.expect(std.math.isFinite(x[id]));

        try g.run(.{ .pipeline = listing, .groups = .{ 1, 1, 1 }, .group = .{ 1024, 1, 1 } }, &.{ b.scores, b.list, b.most }, &.{ 0, 0, 0 });
        for (b.list.as(u32)) |id| try std.testing.expect(if (some) std.math.isFinite(x[id]) else id == 0);
        if (some) try std.testing.expect(std.mem.indexOfScalar(u32, b.list.as(u32), at) != null);

        for (b.fine.as(f32), b.kept.as(u32)[1..][0..keep]) |*v, id| v.* = x[id];
        for (picks, [_]metal.Buffer{ b.scores, b.fine }, [_]usize{ 10, 11 }) |p, logits, args| {
            const d = b.drawn.as(model.Drawn);
            // The run so far, and what a run before left.
            d[0].run = 1;
            d[1] = .{ .id = 4_000_000_000, .n = 7, .more = 1, .run = 1, .kept = 1, .ids = @splat(4_000_000_000), .p = @splat(1) };
            @memset(b.grids.as(u32), 99);
            const own = [_]metal.Buffer{ logits, b.far, b.pick, b.drawn, b.drawn, b.embd, b.far_embd, b.row, b.plan, b.grids, b.kept };
            const offs = [_]usize{ 0, 0, 0, @sizeOf(model.Drawn), 0, 0, 0, 0, 0, 0, 0 };
            try g.run(.{ .pipeline = p, .groups = .{ 1, 1, 1 }, .group = .{ 1024, 1, 1 } }, own[0..args], offs[0..args]);
            if (some) {
                try std.testing.expectEqual(@as(u32, at), d[1].ids[0]);
                for (d[1].p[0..d[1].n]) |chance| try std.testing.expect(chance > 0 and chance <= 1);
                continue;
            }
            try std.testing.expectEqual(@as(u32, 0), d[1].n);
            try std.testing.expectEqual(@as(u32, 0), d[1].id);
            try std.testing.expectEqual(@as(u32, 0), d[1].kept);
            try std.testing.expectEqual(@as(u32, 0), d[1].more);
            for (b.grids.as(u32)) |v| try std.testing.expectEqual(@as(u32, 0), v);
        }
    }
}

test "a dispatch that leaves out a buffer its kernel declares, or whose threadgroup the pipeline does not hold, is an error, not a run" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    const b = try g.dev.buffer(4096);
    defer b.deinit();
    const p = try g.ks.get("keep_awake", &.{.{ .name = "ROUNDS", .value = 1 }});
    try std.testing.expectEqual(@as(u32, 3), p.buffers);
    try std.testing.expectEqual(@as(u32, 2), p.writes);
    const one = kernels.Launch{ .pipeline = p, .groups = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } };
    try g.run(one, &.{ b, b }, &.{ 0, 16 });
    try std.testing.expectError(error.KernelBufferUnbound, g.run(one, &.{b}, &.{0}));
    const c = g.dev.commands();
    const encoded = c.launch(one, &.{ .none, .of(b) });
    c.commit();
    try std.testing.expectError(error.KernelBufferUnbound, encoded);
    try std.testing.expectError(error.KernelTooLarge, g.run(.{ .pipeline = p, .groups = .{ 1, 1, 1 }, .group = .{ 1 << 20, 1, 1 } }, &.{ b, b }, &.{ 0, 16 }));
}

test "the trial of the matrix units: every packed type agrees with the plain kernel, and a kernel that holds its results otherwise is found" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    if (!g.ks.packs(.q8_0, 256)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(23);
    const k = 1024;
    var weights: std.ArrayList(permalloy.units.Weight) = .empty;
    defer weights.deinit(gpa);
    defer for (weights.items) |w| gpa.free(w.data);
    inline for (packed_types) |ty| for ([_]usize{ 260, 512 }) |rows| for ([_]bool{ false, true }) |hc| {
        if (hc and rows != 512) continue;
        const bytes = try gpa.alloc(u8, kernels.rowBytes(ty, k) * rows);
        const ref = try gpa.alloc(f32, k * rows);
        defer gpa.free(ref);
        try makeWeight(ty, prng.random(), k, rows, bytes, ref);
        // A hyper-connection's rank is 256: the first of the same bytes.
        try weights.append(gpa, .{ .ty = ty, .k = if (hc) 256 else k, .rows = rows, .data = bytes, .hc = hc });
    };
    var banks: std.ArrayList(permalloy.units.Bank) = .empty;
    defer banks.deinit(gpa);
    defer for (banks.items) |b| {
        gpa.free(b.data);
        if (b.up) |u| gpa.free(u);
    };
    inline for (.{ GgmlType.iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s }) |ty| for ([_]bool{ true, false }) |pair| {
        const bk: usize = if (pair) 2048 else 512;
        const rows = 11 * 32;
        const ref = try gpa.alloc(f32, bk * rows);
        defer gpa.free(ref);
        var halves: [2][]u8 = undefined;
        for (halves[0 .. 1 + @as(usize, @intFromBool(pair))]) |*h| {
            h.* = try gpa.alloc(u8, kernels.rowBytes(ty, bk) * rows);
            try makeWeight(ty, prng.random(), bk, rows, h.*, ref);
        }
        try banks.append(gpa, .{ .ty = ty, .k = bk, .data = halves[0], .up = if (pair) halves[1] else null });
    };
    try std.testing.expectEqual(@as(?[]const u8, null), try permalloy.units.differs(gpa, &g.ks, weights.items, banks.items, 4, k, true));

    // Each kernel with the elements of its result read in another order: the sources are the engine's but for that.
    for ([_]struct { file: []const u8, from: []const u8, to: []const u8, name: []const u8 }{
        .{ .file = "mx_coarse_matvec.metal", .from = "n + 16 * j", .to = "n + 16 * (1 - j)", .name = "2 bits" },
        .{ .file = "gemm.metal", .from = "uint(at[0])", .to = "(uint(at[0]) ^ 4)", .name = "a chunk's product" },
        .{ .file = "mx_matvec.metal", .from = "[s.m][s.n] =", .to = "[s.m][s.n ^ 4] =", .name = "q8_0" },
        .{ .file = "mx_hc.metal", .from = "part[sg][s.m][s.n / 4] =", .to = "part[sg][s.m][(s.n / 4) ^ 1] =", .name = "q8_0" },
        .{ .file = "mx_bank.metal", .from = "[tm][rn[i] * 4] =", .to = "[tm][(rn[i] ^ 1) * 4] =", .name = "a packed gate and up bank" },
    }) |swap| {
        const other = try Gpu.init();
        defer other.deinit();
        const src = try other.ks.source(swap.file);
        try std.testing.expect(std.mem.indexOf(u8, src, swap.from) != null);
        try other.ks.sources.put(other.arena.allocator(), swap.file, try std.mem.replaceOwned(u8, other.arena.allocator(), src, swap.from, swap.to));
        const found = try permalloy.units.differs(gpa, &other.ks, weights.items, banks.items, 4, k, true);
        try std.testing.expectEqualStrings(swap.name, found orelse "none");
    }
}

test "a weight at 2 bits: the packed values are near the rows, and the matvec multiplies the packed values, for a run of rows too" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    const k = 256;
    const n = 300;
    if (!g.ks.coarsens(k)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(92);
    const rng = prng.random();
    const w = try g.dev.buffer(n * k * 4);
    defer w.deinit();
    // Rows of different sizes, one of zeros.
    for (w.as(f32), 0..) |*v, i| v.* = if (i / k == 5) 0 else rng.floatNorm(f32) * 0.01 * @as(f32, @floatFromInt(1 + i / k % 7));
    const coarse = try g.dev.buffer(kernels.Kernels.coarseBytes(k, n));
    defer coarse.deinit();
    try g.run(try g.ks.coarsePack(k, n), &.{ w, coarse }, &.{ 0, 0 });

    // The values the bytes stand for, as kernels/mx_coarse.h describes them.
    const values = try gpa.alloc(f32, n * k);
    defer gpa.free(values);
    const step = 64 + 512;
    var wrong: f64 = 0;
    var size: f64 = 0;
    for (values, w.as(f32)[0 .. n * k], 0..) |*v, own, i| {
        const row = i / k;
        const at = row / 32 * (k / 64) * step + i % k / 64 * step;
        const scale: f16 = @bitCast(std.mem.readInt(u16, coarse.bytes()[at + row % 32 * 2 ..][0..2], .little));
        const q = coarse.bytes()[at + 64 + row % 32 * 16 + i % 64 / 4] >> @intCast(i % 4 * 2) & 3;
        v.* = scale * (@as(f32, @floatFromInt(q ^ 2)) - 1.5);
        wrong += (v.* - own) * (v.* - own);
        size += own * own;
    }
    // A normal value in four even steps leaves 0.119 of its square.
    try std.testing.expect(wrong / size < 0.13);
    for (values[5 * k ..][0..k]) |v| try std.testing.expectEqual(0, v);

    for ([_]usize{ 1, 3, 8 }) |m| for ([_][2]usize{ .{ 0, n }, .{ 64, 70 } }) |run| {
        const x = try g.dev.buffer(m * k * 4);
        defer x.deinit();
        for (x.as(f32)) |*v| v.* = rng.floatNorm(f32) * 2 + 0.5;
        const ints = try g.dev.buffer(kernels.Kernels.coarseXBytes(k));
        defer ints.deinit();
        const os = run[1] + 3;
        const out = try g.dev.buffer(m * os * 4);
        defer out.deinit();
        @memset(out.as(f32), -7);
        const groups = (run[1] + 31) / 32;
        const most = try g.dev.buffer(m * groups * 4);
        defer most.deinit();
        try g.run(try g.ks.coarseX(k, m), &.{ x, ints }, &.{ 0, 0 });
        try g.run(try g.ks.coarseMatvec(k, run[1], m, os, false), &.{ coarse, ints, out, most }, &.{ run[0] / 32 * (k / 64) * step, 0, 0, 0 });
        for (0..m) |r| for (0..groups) |s| {
            try std.testing.expectEqual(std.mem.max(f32, out.as(f32)[r * os ..][s * 32 .. @min((s + 1) * 32, run[1])]), most.as(f32)[r * groups + s]);
        };
        for (0..m) |r| for (0..os) |i| {
            const got = out.as(f32)[r * os + i];
            if (i >= run[1]) {
                try std.testing.expectEqual(-7, got);
                continue;
            }
            var want: f64 = 0;
            // An activation is off by half a step of its 64 at most: 1/254 of their largest, times at most 1.5 scales.
            var off: f64 = 0;
            for (values[(run[0] + i) * k ..][0..k], x.as(f32)[r * k ..][0..k], 0..) |a, b, c| {
                want += a * b;
                var largest: f32 = 0;
                for (x.as(f32)[r * k + c / 64 * 64 ..][0..64]) |v| largest = @max(largest, @abs(v));
                off += @abs(a) * largest / 254;
            }
            try std.testing.expectApproxEqAbs(want, got, off + 1e-4);
        };
    };
}

test "a polled command buffer's results are there at the event, and keep_awake starts behind the buffer it shares a mark with" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var done = try g.dev.event();
    defer done.deinit();
    const p = try g.ks.get("keep_awake", &.{.{ .name = "ROUNDS", .value = 40_000 }});
    const mark = try g.dev.buffer(16);
    defer mark.deinit();
    const from = try g.dev.buffer(16);
    defer from.deinit();
    const out = try g.dev.buffer(16);
    defer out.deinit();
    const idle = try g.dev.buffer(16);
    defer idle.deinit();
    var want: f32 = 0;
    for (0..20) |i| {
        from.as(f32)[0] = @floatFromInt(i + 1);
        out.as(f32)[0] = 0;
        const work = g.dev.concurrent();
        work.setPipeline(p);
        work.setBuffer(from, 0, 0);
        work.setBuffer(out, 0, 1);
        work.dispatch(.{ 1, 1, 1 }, .{ 1, 1, 1 });
        work.marks(mark);
        const at = work.commitCounted(&done);
        const behind = g.dev.commands();
        behind.setPipeline(p);
        behind.setBuffer(mark, 0, 0);
        behind.setBuffer(idle, 0, 1);
        behind.dispatch(.{ 1, 1, 1 }, .{ 1, 1, 1 });
        behind.commit();
        try work.poll(done, at, 10);
        const got = out.as(f32)[0];
        try std.testing.expect(got > want);
        want = got;
        try behind.wait();
        work.keep();
        while (!work.over()) std.atomic.spinLoopHint();
        try std.testing.expect(behind.times().?.gpu_start >= work.times().?.gpu_end);
        try work.close();
    }
}

test "polling for an event that never comes ends in an error at the limit, and a buffer that is over ends the poll without it" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var done = try g.dev.event();
    defer done.deinit();
    // Never committed: neither the event nor a status comes.
    const never = g.dev.commands();
    const from = metal.hostSeconds();
    try std.testing.expectError(error.GpuTimeout, never.poll(done, 1, 0.05));
    try std.testing.expectError(error.GpuTimeout, never.waitFor(0.05));
    try std.testing.expectError(error.GpuTimeout, never.sleep(0.05));
    try std.testing.expect(metal.hostSeconds() - from < 5);
    // Each wait that ran out keeps the buffer until it is over.
    try std.testing.expect(g.dev.stillRunning());
    never.commit();
    try never.wait();
    try std.testing.expect(!g.dev.stillRunning());
    // Over without the count it is polled for.
    const work = g.dev.commands();
    const at = work.commitCounted(&done);
    try work.poll(done, at + 100, 10);
}
