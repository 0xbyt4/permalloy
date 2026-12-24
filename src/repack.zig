//! Weights quantized again at load, to fewer bits than the pack keeps them at. A pack's types are chosen for the
//! file's size, where an MoE bank weighs 256 experts and a dense tensor one; a token's time is the bytes it reads,
//! 8 experts of a bank and every dense tensor whole. So the dense tensors a pack keeps at 8 bits or as floats
//! (hyper-connections, the shared expert, the router) are a third of a token's bytes for a few percent of the file.
//! Lossy: a repacked weight is not the file's weight, so measure what a choice costs before you use it.
const std = @import("std");
const quants = @import("quants.zig");
const GgmlType = quants.GgmlType;

/// Bits a weight of `ty`.
pub fn bits(ty: GgmlType) f32 {
    return @as(f32, @floatFromInt(ty.blockBytes() * 8)) / @as(f32, @floatFromInt(ty.blockElems()));
}

/// Whether `quantize` makes blocks of `ty`.
pub fn makes(ty: GgmlType) bool {
    return switch (ty) {
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .f16, .bf16, .i4, .i4s => true,
        else => false,
    };
}

/// The bf16 nearest to `v`, the even one of two as near: `v` itself where its low 16 bits are zeros.
fn bf16Bits(v: f32) u16 {
    const b: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @intCast((b >> 16) | 1);
    return @intCast((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}

/// Whether every f32 of `data` (little-endian) is the same bits after a bf16.
pub fn fitsBf16(data: []const u8) bool {
    var i: usize = 0;
    while (i + 4 <= data.len) : (i += 4) {
        const b = std.mem.readInt(u32, data[i..][0..4], .little);
        if (@as(u32, bf16Bits(@bitCast(b))) << 16 != b) return false;
    }
    return true;
}

/// `src` (whole blocks of weights) as blocks of `ty` in `dst`.
pub fn quantize(ty: GgmlType, src: []const f32, dst: []u8) void {
    const be = ty.blockElems();
    const bb = ty.blockBytes();
    std.debug.assert(makes(ty) and src.len % be == 0 and dst.len == src.len / be * bb);
    if (ty == .f16) {
        for (src, 0..) |v, i| std.mem.writeInt(u16, dst[2 * i ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
        return;
    }
    if (ty == .bf16) {
        for (src, 0..) |v, i| std.mem.writeInt(u16, dst[2 * i ..][0..2], bf16Bits(v), .little);
        return;
    }
    if (ty == .i4) {
        for (0..src.len / 128) |b| {
            const out = dst[b * bb ..][0..bb];
            const q = levels(128, src[b * 128 ..][0..128], 8);
            std.mem.writeInt(u16, out[0..2], @bitCast(q.d), .little);
            for (out[2..66], 0..) |*o, j| o.* = @as(u4, @bitCast(@as(i4, @intCast(q.q[2 * j])))) | @as(u8, @as(u4, @bitCast(@as(i4, @intCast(q.q[2 * j + 1]))))) << 4;
        }
        return;
    }
    if (ty == .i4s) {
        for (0..src.len / 256) |b| {
            const out = dst[b * bb ..][0..bb];
            var max: f32 = 0;
            var ds: [8]f32 = undefined;
            for (&ds, 0..) |*d, u| {
                d.* = levels(32, src[b * 256 + 32 * u ..][0..32], 8).d;
                max = @max(max, @abs(d.*));
            }
            const step: f16 = @floatCast(max / 127);
            std.mem.writeInt(u16, out[0..2], @bitCast(step), .little);
            for (ds, 0..) |d, u| {
                const s: i8 = if (step != 0) @intFromFloat(std.math.clamp(@round(d / @as(f32, step)), -127, 127)) else 0;
                out[2 + u] = @bitCast(s);
                const by = @as(f32, step) * @as(f32, @floatFromInt(s));
                for (out[10 + 16 * u ..][0..16], 0..) |*o, j| {
                    var two: [2]u4 = undefined;
                    for (&two, src[b * 256 + 32 * u + 2 * j ..][0..2]) |*q, v| q.* = @bitCast(@as(i4, if (by != 0) @intFromFloat(std.math.clamp(@round(v / by), -8, 7)) else 0));
                    o.* = two[0] | @as(u8, two[1]) << 4;
                }
            }
        }
        return;
    }
    var i: usize = 0;
    while (i < src.len / 32) : (i += 1) {
        const x = src[i * 32 ..][0..32];
        const out = dst[i * bb ..][0..bb];
        switch (ty) {
            .q4_0 => {
                const q = levels(32, x, 8);
                std.mem.writeInt(u16, out[0..2], @bitCast(q.d), .little);
                for (out[2..18], 0..) |*b, j| b.* = @as(u8, @intCast(q.q[j] + 8)) | (@as(u8, @intCast(q.q[j + 16] + 8)) << 4);
            },
            .q5_0 => {
                const q = levels(32, x, 16);
                std.mem.writeInt(u16, out[0..2], @bitCast(q.d), .little);
                var qh: u32 = 0;
                for (out[6..22], 0..) |*b, j| {
                    const lo: u8 = @intCast(q.q[j] + 16);
                    const hi: u8 = @intCast(q.q[j + 16] + 16);
                    b.* = (lo & 0xF) | ((hi & 0xF) << 4);
                    qh |= @as(u32, lo >> 4) << @intCast(j);
                    qh |= @as(u32, hi >> 4) << @intCast(j + 16);
                }
                std.mem.writeInt(u32, out[2..6], qh, .little);
            },
            .q4_1 => {
                const a = affine(x, 16);
                std.mem.writeInt(u16, out[0..2], @bitCast(a.d), .little);
                std.mem.writeInt(u16, out[2..4], @bitCast(a.m), .little);
                for (out[4..20], 0..) |*b, j| b.* = a.q[j] | (a.q[j + 16] << 4);
            },
            .q5_1 => {
                const a = affine(x, 32);
                std.mem.writeInt(u16, out[0..2], @bitCast(a.d), .little);
                std.mem.writeInt(u16, out[2..4], @bitCast(a.m), .little);
                var qh: u32 = 0;
                for (out[8..24], 0..) |*b, j| {
                    b.* = (a.q[j] & 0xF) | ((a.q[j + 16] & 0xF) << 4);
                    qh |= @as(u32, a.q[j] >> 4) << @intCast(j);
                    qh |= @as(u32, a.q[j + 16] >> 4) << @intCast(j + 16);
                }
                std.mem.writeInt(u32, out[4..8], qh, .little);
            },
            .q8_0 => {
                var amax: f32 = 0;
                for (x) |v| amax = @max(amax, @abs(v));
                const d: f16 = @floatCast(amax / 127);
                const inv: f32 = if (d != 0) 1 / @as(f32, d) else 0;
                std.mem.writeInt(u16, out[0..2], @bitCast(d), .little);
                for (out[2..34], x) |*b, v| b.* = @bitCast(@as(i8, @intFromFloat(std.math.clamp(@round(v * inv), -127, 127))));
            },
            else => unreachable,
        }
    }
}

fn Levels(comptime n: usize) type {
    return struct { d: f16, q: [n]i8 };
}

/// `n` weights as d * q, q in [-half, half): the scale of least squared error among those that put the weight
/// largest in magnitude between 0.8 and 1.2 of the range's end, each refitted to its own levels.
fn levels(comptime n: usize, x: *const [n]f32, half: f32) Levels(n) {
    var amax: f32 = 0;
    var max: f32 = 0;
    for (x) |v| if (@abs(v) > amax) {
        amax = @abs(v);
        max = v;
    };
    var out = Levels(n){ .d = 0, .q = @splat(0) };
    if (amax == 0) return out;
    var best = std.math.inf(f32);
    // 128 weights have a larger largest one: more of the best scales cut it.
    var step: i32 = if (n > 32) -2 else -4;
    while (step <= @as(i32, if (n > 32) 14 else 4)) : (step += 1) {
        // The largest weight at the range's wider end, -half, or as far past or short of it as `step` says.
        const inv = -half * (1 + 0.05 * @as(f32, @floatFromInt(step))) / max;
        var q: [n]i8 = undefined;
        var xq: f32 = 0;
        var qq: f32 = 0;
        for (x, &q) |v, *l| {
            const r = std.math.clamp(@round(v * inv), -half, half - 1);
            l.* = @intFromFloat(r);
            xq += v * r;
            qq += r * r;
        }
        if (qq == 0) continue;
        const d: f16 = @floatCast(xq / qq);
        const df: f32 = d;
        var err: f32 = 0;
        for (x, q) |v, l| {
            const e = v - df * @as(f32, @floatFromInt(l));
            err += e * e;
        }
        if (err < best) {
            best = err;
            out = .{ .d = d, .q = q };
        }
    }
    return out;
}

const Affine = struct { d: f16, m: f16, q: [32]u8 };

/// 32 weights as d * q + m, q in [0, n): from the weights' range, whole or cut a little, d and m fitted to the
/// levels by least squares and the levels to them by turns; the cut of least squared error.
fn affine(x: *const [32]f32, n: f32) Affine {
    var lo = x[0];
    var hi = x[0];
    var sx: f32 = 0;
    for (x) |v| {
        lo = @min(lo, v);
        hi = @max(hi, v);
        sx += v;
    }
    var out = Affine{ .d = 0, .m = @floatCast(lo), .q = @splat(0) };
    if (hi == lo) return out;
    var best = std.math.inf(f32);
    for ([_]f32{ 1.0, 0.94, 0.88, 0.8 }) |cut| {
        const half = (hi - lo) / 2 * cut;
        var d = 2 * half / (n - 1);
        var m = (hi + lo) / 2 - half;
        for (0..3) |_| {
            var sq: f32 = 0;
            var sqq: f32 = 0;
            var sxq: f32 = 0;
            for (x) |v| {
                const r = std.math.clamp(@round((v - m) / d), 0, n - 1);
                sq += r;
                sqq += r * r;
                sxq += v * r;
            }
            const den = 32 * sqq - sq * sq;
            if (den <= 0) break;
            const fit = (32 * sxq - sx * sq) / den;
            if (!(fit > 0)) break;
            d = fit;
            m = (sx - d * sq) / 32;
        }
        const dh: f16 = @floatCast(d);
        const mh: f16 = @floatCast(m);
        const df: f32 = dh;
        const mf: f32 = mh;
        if (!(df > 0)) continue;
        var q: [32]u8 = undefined;
        var err: f32 = 0;
        for (x, &q) |v, *l| {
            const r = std.math.clamp(@round((v - mf) / df), 0, n - 1);
            l.* = @intFromFloat(r);
            const e = v - (df * r + mf);
            err += e * e;
        }
        if (err < best) {
            best = err;
            out = .{ .d = dh, .m = mh, .q = q };
        }
    }
    return out;
}

test "a repacked block decodes to its weights within the type's step" {
    var rng = std.Random.DefaultPrng.init(5);
    var x: [32 * 64]f32 = undefined;
    for (&x) |*v| v.* = rng.random().floatNorm(f32) * 0.02;
    inline for (.{ GgmlType.q4_0, GgmlType.q4_1, GgmlType.q5_0, GgmlType.q5_1, GgmlType.q8_0, GgmlType.f16, GgmlType.i4, GgmlType.i4s }, .{ 0.084, 0.071, 0.042, 0.036, 0.0056, 0.0003, 0.103, 0.084 }) |ty, bound| {
        var packed_: [x.len * 2]u8 = undefined;
        const n = x.len / ty.blockElems() * ty.blockBytes();
        quantize(ty, &x, packed_[0..n]);
        var y: [x.len]f32 = undefined;
        try quants.dequantize(ty, packed_[0..n], &y);
        var err: f64 = 0;
        var norm: f64 = 0;
        for (x, y) |a, b| {
            err += (a - b) * (a - b);
            norm += a * a;
        }
        // The bounds are 1 to 2% over what the fits reach: one that no longer finds its best scale goes past them.
        std.debug.print("repack {s}: relative rms error {d:.4}\n", .{ @tagName(ty), @sqrt(err / norm) });
        try std.testing.expect(@sqrt(err / norm) < bound);
    }
}

test "a weight fits bf16 only if each of its values comes back the same bits" {
    const f = struct {
        fn bytes(x: []const u32) []const u8 {
            return std.mem.sliceAsBytes(x);
        }
    }.bytes;
    // 1, -0, infinity, a subnormal bf16.
    try std.testing.expect(fitsBf16(f(&.{ 0x3F800000, 0x80000000, 0x7F800000, 0x00010000 })));
    try std.testing.expect(!fitsBf16(f(&.{ 0x3F800000, 0x3F800001 })));
    // A NaN whose bits `bf16Bits` would change.
    try std.testing.expect(!fitsBf16(f(&.{0x7FC00000})));
}

test "bf16 keeps the values it can hold and rounds the others to the nearest" {
    var dst: [10]u8 = undefined;
    quantize(.bf16, &.{ 1.0, -0.0116577148, 3.140625, 1.00390625, 1.01171875 }, &dst);
    var y: [5]f32 = undefined;
    try quants.dequantize(.bf16, &dst, &y);
    // The last two lie halfway between 1 and 1.0078125 and between that and 1.015625: to the even one.
    try std.testing.expectEqualSlices(f32, &.{ 1.0, -0.0116577148, 3.140625, 1.0, 1.015625 }, &y);
}

test "weights that are not finite, or too large or small for a half, make whole blocks" {
    var prng = std.Random.DefaultPrng.init(0xbad);
    const rng = prng.random();
    const odd = [_]f32{ 0, -0.0, std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), std.math.floatMax(f32), -std.math.floatMax(f32), std.math.floatTrueMin(f32), 1e-9, 1e9, 1 };
    for (std.enums.values(GgmlType)) |ty| if (makes(ty)) for (0..500) |round| {
        var x: [256]f32 = undefined;
        for (&x) |*v| v.* = switch (round % 3) {
            0 => @bitCast(rng.int(u32)),
            1 => odd[rng.uintLessThan(usize, odd.len)],
            else => if (rng.uintLessThan(u8, 64) == 0) odd[rng.uintLessThan(usize, odd.len)] else rng.floatNorm(f32),
        };
        var out: [1024]u8 = undefined;
        const n = x.len / ty.blockElems() * ty.blockBytes();
        quantize(ty, &x, out[0..n]);
        var y: [256]f32 = undefined;
        try quants.dequantize(ty, out[0..n], &y);
    };
}
