//! Kernel sources from `kernels/` beside the executable and the pipelines compiled from them. A pipeline is one
//! `.metal` file specialised by integer macros (TY, K, N, M, ...): constant loop bounds, no per-dispatch shape
//! buffers. Pipelines are cached by (file, macros).
const std = @import("std");
const model = @import("model.zig");
const metal = @import("gpu.zig");
const os = @import("os.zig");

const GgmlType = @import("quants.zig").GgmlType;

pub const Macro = metal.Macro;

/// Up to this many activation rows go through the matvec (decode, MTP verify): one kernel instance decodes each
/// weight once for all of them. The constants below are mlx-serve's, swept in situ there (sdk/quant/gguf/kernels.zig).
pub const MATVEC_MAX_ROWS = 8;
/// The most bytes of activations that one launch of a plain matvec reads (`Kernels.rowsAtOnce`). A product of 8192 x 260
/// took 4 us a row on an M5 Pro up to 5 rows (160 KB), 48 us at 6 (192 KB) and 140 at 8; as two launches, 24 and 31.
pub const X_BYTES = 160 << 10;
const SIMD_WIDTH = 32;
const SIMDGROUPS = 2;
/// Simdgroups a matvec should put in flight before it starts packing rows.
const MIN_SIMDGROUPS = 512;

/// Simdgroups a packed weight's matvec should make (`mxSplit`), or PERMALLOY_MX_SGS (bench).
const MX_SIMDGROUPS = 256;
/// `mxGroup`'s weight of few rows, at most.
const MX_FEW_ROWS = 300;

/// An MoE bank's picked experts: weight rows a simdgroup owns and simdgroups a threadgroup (mlx-serve's gather), the
/// latter 2 without matrix units (M4: 2.5% more tokens a second decoding than 8).
const GATHER_RPT = 4;
const GATHER_SIMDGROUPS = 8;
const GATHER_SIMDGROUPS_SIMD = 2;

/// A bank's weight rows a simdgroup on GPUs with Dynamic Caching, `m` tokens a forward. 8 for a bank without a pair
/// (the down bank) from 2 tokens on where that was measured (`timed`: matrix units and 20 cores): 0.04 to 0.25 ms less
/// a forward of 2 to 6 rows in the running model, and no less at 1. The pair's stay 4, which timed best.
/// PERMALLOY_BANK_RPT (bench): the rows of a bank without a pair, whatever the GPU and the tokens.
fn bankRpt(pair: bool, m: usize, timed: bool) usize {
    if (pair) return GATHER_RPT;
    const own: usize = if (timed and m >= 2) 8 else GATHER_RPT;
    const v = model.knob("PERMALLOY_BANK_RPT") orelse return own;
    const r = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return own;
    return if (r == 1 or r == 2 or r == 4 or r == 8) r else own;
}

test "an expert read once for two tokens: the down bank's timed types, from 3 tokens on" {
    const gains = Kernels.shareGains;
    try std.testing.expect(gains(.iq3_s, false, 3) and gains(.iq2_s, false, 6));
    try std.testing.expect(!gains(.iq3_s, false, 2) and !gains(.iq3_s, true, 5) and !gains(.iq3_xxs, false, 5));
}

test "a down bank's rows a simdgroup: 8 where they were timed, from 2 tokens on, 4 elsewhere" {
    try std.testing.expectEqual(@as(usize, 8), bankRpt(false, 2, true));
    try std.testing.expectEqual(@as(usize, 4), bankRpt(false, 1, true));
    try std.testing.expectEqual(@as(usize, 4), bankRpt(false, 5, false));
    try std.testing.expectEqual(@as(usize, 4), bankRpt(true, 5, true));
}

/// What a matvec does to a dot product before storing it (kernels/matvec.metal ACT). `bias` to `bias_add`: the
/// vision tower's, which only `gemm` knows. `conv`: GatedDeltaNet's conv (`Mat.conv`), which only the matvec does.
pub const Act = enum(u8) { none, hc, swiglu, weigh, bias, gelu, gelu_erf, bias_add, conv };

/// GatedDeltaNet's causal conv at the end of its projection's matvec: the channels it takes (the first rows), its
/// taps, and the state's slots and floats a slot.
pub const Conv = struct { ch: usize, taps: usize, slots: usize, slot: usize };

/// The chunk family's tile (kernels/gemm.metal): rows by outputs a threadgroup of the matrix units takes, and its
/// simdgroups. 64 x 64 over 4 measured best on an M5 Ultra (58 T multiply-adds a second; 32 x 32 over 1: 50 T).
pub const GEMM_ROWS = 64;
/// The rows a `gemm` tile takes of a weight of `k` values a row: twice as many where the weight's own rows are long. A
/// tile reads its 64 weight rows whole, and those of 4096 values and more no longer stay in the caches between a large
/// chunk's tiles: 4096 rows by 4096 x 2048 take 2.37 ms so and 2.87 by 64, by 8192 x 260 0.80 and 1.15 ms, on an M5 Pro.
/// The sums are the same. PERMALLOY_GEMM_LONG (bench): the values from which on it is 128, 0: 64 for all.
pub fn gemmRows(k: usize) usize {
    const long = if (model.knob("PERMALLOY_GEMM_LONG")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4096 else 4096;
    return if (long != 0 and k >= long) 2 * GEMM_ROWS else GEMM_ROWS;
}

/// PERMALLOY_GEMM_BLOCK (bench): the rows of a long chunk that go over a weight of `k` values a row together, in tiles
/// (kernels/gemm.metal BLOCK). 0, the default: the grid's own order, in which every tile's rows read the whole weight
/// anew: 50 MB of halfs 128 times for 8192 rows by 2048 x 12288.
pub fn gemmBlock(k: usize) usize {
    const rows = if (model.knob("PERMALLOY_GEMM_BLOCK")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else 0;
    return rows / gemmRows(k);
}

/// The tile (output column, row tile) that threadgroup (x, y) of a `gx` by `gy` grid takes under BLOCK, as
/// kernels/gemm.metal has it.
fn blockTile(x: usize, y: usize, gx: usize, gy: usize, block: usize) [2]usize {
    const first = y / block * block;
    const high = @min(block, gy - first);
    const nth = (y - first) * gx + x;
    return .{ nth / high, first + nth % high };
}

test "a gemm's threadgroups take every tile once under any block, and a column's tiles of a block one after another" {
    var seen: [40 * 130]bool = undefined;
    for ([_]usize{ 1, 5, 40 }) |gx| for ([_]usize{ 1, 2, 7, 8, 9, 128, 130 }) |gy| for ([_]usize{ 1, 2, 8, 16, 200 }) |block| {
        @memset(&seen, false);
        // The weight's columns read, a column read for the tile before not counted again.
        var reads: usize = 0;
        var before: ?usize = null;
        for (0..gy) |y| for (0..gx) |x| {
            const at = blockTile(x, y, gx, gy, block);
            try std.testing.expect(at[0] < gx and at[1] < gy and !seen[at[1] * gx + at[0]]);
            seen[at[1] * gx + at[0]] = true;
            if (before != at[0]) reads += 1;
            before = at[0];
        };
        const blocks = std.math.divCeil(usize, gy, block) catch unreachable;
        // A weight of one column is read once in all.
        try std.testing.expectEqual(if (gx == 1) 1 else blocks * gx, reads);
    };
}
/// Rows of an expert a `moeGather` threadgroup takes: its weights are decoded once per that many. On the matrix units:
pub const MOE_TILE_ROWS = 64;
/// A long chunk's: PERMALLOY_MOE_LONG_TILE=128 (bench) decodes the weights of an expert with more than 64 rows half as often.
pub fn moeLongRows() usize {
    const v = model.knob("PERMALLOY_MOE_LONG_TILE") orelse return MOE_TILE_ROWS;
    return if (std.mem.eql(u8, std.mem.span(v), "128")) 2 * MOE_TILE_ROWS else MOE_TILE_ROWS;
}
/// Without them, on 8x8 simdgroup matrices (kernels/moe_gather.metal NK): a chunk's tile, and a short chunk's, where an
/// expert has a few rows. A step decodes MOE_SIMD_STEP weights of each weight row.
pub const MOE_SIMD_TILE_ROWS = 32;
pub const MOE_SMALL_TILE_ROWS = 8;
/// `mxBankRuns`' in a chunk of few rows, where most experts have fewer.
pub const MOE_BANK_TILE_ROWS = 16;
const MOE_SIMD_STEP = 32;
/// Rows a `qgemm` threadgroup takes: the weight rows are decoded once per that many.
pub const QGEMM_ROWS = 32;
/// Outputs and simdgroups of a `gemm` threadgroup.
const GEMM_COLS = 64;
const GEMM_SIMDGROUPS = 4;

pub const Mat = struct {
    ty: GgmlType,
    k: usize,
    n: usize,
    /// Activation rows (tokens).
    m: usize = 1,
    /// Floats between activation rows when they sit in wider rows (0: k), and between rows of out (0: n).
    xs: usize = 0,
    os: usize = 0,
    act: Act = .none,
    /// `.hc`: the stream count and the low rank.
    hc: usize = 0,
    low: usize = 0,
    /// An MoE bank: experts picked per token (n rows each), and whether every pick has its own activation row.
    picks: usize = 0,
    own_rows: bool = false,
    /// A bank whose expert is read once for all the tokens that picked it (`Kernels.shares`).
    share: bool = false,
    /// An MoE bank's weight rows a simdgroup owns; 0: the library's choice (`GATHER_RPT`, or PERMALLOY_BANK_RPT for a
    /// bank without a pair). The outputs do not depend on it: a row's dot product adds up the same lanes either way.
    rpt: usize = 0,
    /// Output row j is over the weight's row `list[j]` (buffer 6, u32), `n` the rows listed.
    list: bool = false,
    /// A SwiGLU's gate with its other half, a second weight of the same type and shape.
    pair: bool = false,
    /// `.conv`: its shape. Buffers 3 the conv's weights, 4 its state, 5 the control block.
    conv: ?Conv = null,
};

/// Whether a K-quant's units, wider than 32 weights, would leave lanes of a simdgroup idle on rows this short:
/// the kernel then decodes their 32-weight slices. Not by how many rows a simdgroup takes: the slices add up in
/// another order, and a token's logits must not depend on how many tokens its forward has.
fn wantsSlices(unit: usize, k: usize) bool {
    return unit > 32 and k / unit < SIMD_WIDTH;
}

/// A pipeline and its grid, ready to dispatch.
pub const Launch = struct { pipeline: metal.Pipeline, groups: [3]usize, group: [3]usize };

/// Weights per decode unit as the matvecs see `ty` (floats come in units of 32).
pub fn unitElems(ty: GgmlType) usize {
    return if (ty.isQuantized()) ty.unitElems() else 32;
}

/// Bytes per row of `k` weights.
pub fn rowBytes(ty: GgmlType, k: usize) usize {
    return k / ty.blockElems() * ty.blockBytes();
}

/// The most rows in which the lanes multiply a packed expert bank by themselves (kernels/mx_bank_rows.metal): 0.36,
/// 0.33 and 0.20 ms less a forward of 1, 2 and 3 rows than by the matrix units, 0.29 more of 4 (20 cores).
const BANK_LANES: usize = 3;

/// `shasum -a 256` of every kernel source, by its path in the kernels folder: build.sh writes it before each build.
const built_with = @embedFile("kernel_sums.txt");

/// Whether `list` has `file` with the sum of `raw`. A program and the kernels of another build disagree on buffers, which
/// crashes or gives wrong numbers with no message.
fn sameSource(list: []const u8, file: []const u8, raw: []const u8) bool {
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw, &sum, .{});
    const hex = std.fmt.bytesToHex(sum, .lower);
    var lines = std.mem.tokenizeScalar(u8, list, '\n');
    while (lines.next()) |line| if (line.len > 66 and std.mem.eql(u8, line[66..], file)) return std.mem.eql(u8, line[0..64], &hex);
    return false;
}

test "a matvec's rows in one launch: all of them where they fit the core's cache, else even parts that do" {
    const fit = Kernels.fitRows;
    // The hyper-connections' 8192 values a row: 5 rows fit.
    for ([_]usize{ 1, 2, 3, 4, 5, 3, 4, 4 }, 1..) |want, m| try std.testing.expectEqual(want, fit(8192, m, X_BYTES));
    for (1..MATVEC_MAX_ROWS + 1) |m| {
        try std.testing.expectEqual(m, fit(4096, m, X_BYTES));
        try std.testing.expectEqual(m, fit(8192, m, 0));
        try std.testing.expectEqual(@as(usize, 1), fit(8192, m, 1));
    }
}

test "a kernel source passes only with the sum it was built with" {
    // printf abc | shasum -a 256
    const list = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  tables/a.h\n";
    try std.testing.expect(sameSource(list, "tables/a.h", "abc"));
    try std.testing.expect(!sameSource(list, "tables/a.h", "abd"));
    try std.testing.expect(!sameSource(list, "a.h", "abc"));
}

test "a wide weight's shape: tiles of 64 rows where its groups fill the cores, else K split in whole blocks within the threadgroup's memory" {
    const shape = Kernels.wideShape;
    try std.testing.expectEqual(shape(.q4_k, 2048, 12288), shape(.iq4_xs, 2048, 8192));
    try std.testing.expect(shape(.q4_k, 2048, 12288).split == 1 and shape(.q4_k, 2048, 12288).tile == 64);
    for ([_]GgmlType{ .q8_0, .q4_1, .q4_k, .q5_k, .q6_k, .iq4_xs, .i4, .i4s, .bf16 }) |ty| {
        const block: usize = if (ty == .q8_0 or ty == .q4_1 or ty == .bf16) 32 else 256;
        for ([_][2]usize{ .{ 8192, 260 }, .{ 2048, 512 }, .{ 512, 2048 }, .{ 4096, 2048 }, .{ 2048, 64 } }) |w| {
            const s = shape(ty, w[0], w[1]);
            try std.testing.expect(s.tile == 32 and w[0] % (s.split * block) == 0);
            try std.testing.expect(s.split * s.tile * Kernels.mxGroup(ty, w[1]) * 4 <= 16 << 10);
        }
    }
    try std.testing.expectEqual(@as(usize, 8), shape(.q8_0, 8192, 260).split);
    try std.testing.expectEqual(@as(usize, 2), shape(.q6_k, 4096, 2048).split);
}

pub const Kernels = struct {
    gpa: std.mem.Allocator,
    dev: metal.Device,
    dir: []const u8,
    /// The GPU's cores (0: unknown).
    cores: usize = 0,
    /// File name -> source with its `#include "..."` lines resolved.
    sources: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// "file|NAME=v|..." -> pipeline.
    pipelines: std.StringHashMapUnmanaged(metal.Pipeline) = .empty,
    lock: os.Mutex = .{},
    /// The kernels asked for since `list`, by the key of their pipeline.
    listing: bool = false,
    listed: std.StringArrayHashMapUnmanaged(struct { file: []const u8, macros: []const Macro }) = .empty,
    /// Pipelines compiled and the time spent compiling them (summed over threads), for PERMALLOY_TIMING's load line.
    compiled: usize = 0,
    compile_ns: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, dev: metal.Device) !Kernels {
        // PERMALLOY_KERNELS overrides the directory beside the executable (the test binary lives in zig's cache).
        if (model.knob("PERMALLOY_KERNELS")) |d| return .{ .gpa = gpa, .dev = dev, .dir = std.mem.span(d), .cores = dev.cores() };
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = try std.fmt.allocPrint(gpa, "{s}/kernels", .{try os.exeDir(&buf)});
        return .{ .gpa = gpa, .dev = dev, .dir = dir, .cores = dev.cores() };
    }

    /// `file` with every `#include "x"` replaced by x's text (once per file, like `#pragma once`).
    pub fn source(self: *Kernels, file: []const u8) ![]const u8 {
        if (self.sources.get(file)) |s| return s;
        var text: std.ArrayList(u8) = .empty;
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(self.gpa);
        try self.inline_(&text, &seen, file);
        const s = try text.toOwnedSlice(self.gpa);
        try self.sources.put(self.gpa, try self.gpa.dupe(u8, file), s);
        return s;
    }

    fn inline_(self: *Kernels, text: *std.ArrayList(u8), seen: *std.StringHashMapUnmanaged(void), file: []const u8) !void {
        if ((try seen.getOrPut(self.gpa, file)).found_existing) return;
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const raw = os.readFile(self.gpa, try std.fmt.bufPrint(&pbuf, "{s}/{s}", .{ self.dir, file })) catch |e| {
            std.debug.print("kernel source {s}/{s}: {s}\n", .{ self.dir, file, @errorName(e) });
            return e;
        };
        if (!sameSource(built_with, file, raw)) {
            std.debug.print("kernel source {s}/{s} is not the one that this program was built with: put the kernels folder of the same build beside it\n", .{ self.dir, file });
            // The bench build runs on: a kernel may be under work.
            if (!model.bench) return error.OtherKernels;
        }
        // `raw` stays allocated: `seen` keys and nested include names point into it.
        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            const t = std.mem.trim(u8, line, " \t");
            if (std.mem.startsWith(u8, t, "#include \"")) {
                const name = t[10 .. std.mem.lastIndexOfScalar(u8, t, '"') orelse return error.BadInclude];
                try self.inline_(text, seen, name);
            } else {
                try text.appendSlice(self.gpa, line);
                try text.append(self.gpa, '\n');
            }
        }
    }

    /// Whether a bank over `m` tokens of `picks` experts each can read an expert once for all the tokens that picked
    /// it (kernels/matvec_share.metal): a simdgroup's lanes look at every pick of the forward, two a lane.
    pub fn shares(self: *Kernels, m: usize, picks: usize) bool {
        return self.dev.dynamicCaching() and m >= 2 and m * picks <= 2 * SIMD_WIDTH and model.knob("PERMALLOY_PICK_MIN") == null;
    }

    /// Whether the engine reads a bank of `ty` that way: where it was timed (matrix units and 20 cores) and gained.
    pub fn sharesBank(self: *Kernels, ty: GgmlType, pair: bool, m: usize, picks: usize) bool {
        return self.dev.matrixUnits() and self.cores == 20 and shareGains(ty, pair, m) and self.shares(m, picks);
    }

    /// A bank without a pair (the down bank) of two types, from 3 tokens on: 0.03 to 0.2 ms less a forward of 3 to 6
    /// rows in the running model, 0.01 more at 2. A pair of banks lost 0.4 ms by it.
    fn shareGains(ty: GgmlType, pair: bool, m: usize) bool {
        return !pair and m >= 3 and (ty == .iq3_s or ty == .iq2_s);
    }

    /// The rows of `m` that a plain matvec of `k` weights a row should take in one launch (PERMALLOY_X_KB). Every
    /// threadgroup reads the launch's whole x: past `X_BYTES` of it a core reads x from memory again for each of the weight's
    /// rows. Without Dynamic Caching so many rows are a threadgroup each as it is (`matvec`).
    pub fn rowsAtOnce(self: *Kernels, k: usize, m: usize) usize {
        if (!self.dev.dynamicCaching()) return m;
        const kb = if (model.knob("PERMALLOY_X_KB")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else X_BYTES >> 10;
        return fitRows(k, m, kb << 10);
    }

    /// `m` rows of `k` floats in as few even parts as keep a part within `most` bytes (0: whatever its size).
    fn fitRows(k: usize, m: usize, most: usize) usize {
        if (most == 0) return m;
        const parts = @min(m, (m * k * 4 + most - 1) / most);
        return (m + parts - 1) / parts;
    }

    /// out[m, n] = act(x[m, k] w^T), or an MoE bank's picked experts (kernels/matvec.metal; `share`:
    /// kernels/matvec_share.metal, the same grid). Buffers: 0 w, 1 x, 2 out, 3 the gate rows (`.swiglu`) or the other
    /// weight (`pair`), 4 the picks.
    pub fn matvec(self: *Kernels, o: Mat) !Launch {
        std.debug.assert(o.m >= 1 and (o.picks > 0 or o.m <= MATVEC_MAX_ROWS) and o.k % unitElems(o.ty) == 0);
        // M1/M2 (no Dynamic Caching) thrash L1 on stride-256B x reads and spill on multi-row plain matvecs: use
        // coalesced 16-lanes/block K-quant matvec (kernels/matvec_k.h) and split M across grid.z for wide batches.
        const dyn = self.dev.dynamicCaching();
        const unit = unitElems(o.ty);
        const coal_k = !dyn and o.picks == 0 and (o.ty == .q4_k or o.ty == .q5_k or o.ty == .q6_k or o.ty == .iq4_xs) and o.k % 256 == 0;
        const split_m = !dyn and o.picks == 0 and (if (coal_k) o.m > 4 else if (unit == 32) o.m > 2 else o.m > 1);
        // Activation rows one instance multiplies at once: every token's for a plain weight, one pick's for a bank.
        const rows: usize = if (o.picks > 0 or split_m) 1 else o.m;
        // The column-major walk: 32-weight units, few activation rows, loading activations into registers once for
        // RPT >= 2 rows (1: >= 32 units/row, 2: 16 units/row with 2 rows in parallel per simdgroup, e.g. ffn_down_exps).
        // The most activation rows the column-major walk takes. On an M5 a verify forward's 2 rows run faster striped
        // (PERMALLOY_TIMING: 14.80 ms against 15.38 for the whole forward): the column-major walk's registers for two
        // rows of activations cost simdgroups in flight.
        const cols_rows: usize = if (self.dev.matrixUnits()) 1 else 2;
        const cols_want: usize = if (!coal_k and unit == 32 and rows <= cols_rows and o.k / 32 >= SIMD_WIDTH) 1 else if (!coal_k and unit == 32 and rows == 1 and o.k / 32 == 16) 2 else 0;
        const nax = self.dev.matrixUnits();
        // On wide NAX GPUs, low-N high-K projections (hc_*_down_inject [8192, 260], ffn_gate_inp [2048, 256],
        // ssm_beta_alpha [2048, 64]) starve cores with 1 simdgroup/row: split K across KSG simdgroups in a threadgroup.
        const n = o.n << @intFromBool(o.pair);
        const units = o.k / unit;
        var ksg: usize = 1;
        if (nax and o.picks == 0 and !o.pair and n < 1024 and units >= 2 * SIMD_WIDTH) {
            while (ksg < 8 and n * ksg < 2048 and units >= 2 * ksg * SIMD_WIDTH) ksg *= 2;
        }
        // Weight rows per simdgroup: a thread keeps rows x per running sums, held to ~16 floats so they stay in
        // registers; small weights are latency bound, so fewer rows a simdgroup put more of them in flight. On M5
        // (80 cores), keeping RPT = 1 on striped matvecs maximizes simdgroups in flight and avoids register pressure.
        var rpt: usize = if (ksg > 1) 1 else if (o.picks > 0) (if (o.rpt != 0) o.rpt else if (!dyn) 8 else bankRpt(o.pair, o.m, nax and self.cores == 20)) else if (coal_k) (if (rows == 1) 4 else 2) else if (cols_want == 1) 2 else if (nax) 1 else if (rows <= 2) 8 else if (rows <= 4) 4 else if (rows <= 5) 2 else 1;
        // Weight rows in all: a pair's are the two weights' by turns, so no less than two a simdgroup.
        const least: usize = if (o.pair) 2 else 1;
        while (ksg == 1 and o.picks == 0 and rpt > least and n / rpt < MIN_SIMDGROUPS) rpt /= 2;
        rpt = @max(rpt, least);
        const cols: usize = if (ksg == 1 and (cols_want == 1 or rpt >= 2)) cols_want else 0;
        const sgs: usize = if (ksg > 1) ksg else if (o.picks > 0) (if (nax) GATHER_SIMDGROUPS else GATHER_SIMDGROUPS_SIMD) else if (coal_k) (if (rows <= 2) 4 else 2) else SIMDGROUPS;
        var macros: std.ArrayList(Macro) = .empty;
        defer macros.deinit(self.gpa);
        try macros.appendSlice(self.gpa, &.{
            .{ .name = "TY", .value = @backingInt(o.ty) },                      .{ .name = "K", .value = @intCast(o.k) },
            .{ .name = "N", .value = @intCast(o.n) },                           .{ .name = "M", .value = @intCast(o.m) },
            .{ .name = "RPT", .value = @intCast(rpt) },                         .{ .name = "COLS", .value = @intCast(cols) },
            .{ .name = "XS", .value = @intCast(if (o.xs == 0) o.k else o.xs) }, .{ .name = "ACT", .value = @backingInt(o.act) },
            .{ .name = "HC", .value = @intCast(o.hc) },                         .{ .name = "LOW", .value = @intCast(o.low) },
            .{ .name = "PICKS", .value = @intCast(o.picks) },                   .{ .name = "XDIV", .value = @intCast(if (o.own_rows) 1 else @max(o.picks, 1)) },
            .{ .name = "PAIR", .value = @intFromBool(o.pair) },                 .{ .name = "LIST", .value = @intFromBool(o.list) },
            .{ .name = "SPLIT_M", .value = @intFromBool(split_m) },             .{ .name = "COAL_K", .value = @intFromBool(coal_k) },
        });
        if (ksg > 1) try macros.append(self.gpa, .{ .name = "KSG", .value = @intCast(ksg) });
        // PERMALLOY_PICK_MIN: a bank's instance whose pick the router left out reads no weights.
        if (o.picks > 0 and model.knob("PERMALLOY_PICK_MIN") != null) try macros.append(self.gpa, .{ .name = "PICK_SKIP", .value = 1 });
        if (o.conv) |c| {
            // A lane must hold every token of a channel.
            std.debug.assert(o.act == .conv and !split_m and !coal_k);
            try macros.appendSlice(self.gpa, &.{
                .{ .name = "CH", .value = @intCast(c.ch) },       .{ .name = "TAPS", .value = @intCast(c.taps) },
                .{ .name = "SLOTS", .value = @intCast(c.slots) }, .{ .name = "SLOT", .value = @intCast(c.slot) },
            });
        }
        if (o.os != 0) try macros.append(self.gpa, .{ .name = "OS", .value = @intCast(o.os) });
        if (!coal_k and wantsSlices(unit, o.k)) try macros.append(self.gpa, .{ .name = "UNIT32", .value = 1 });
        std.debug.assert(!o.share or (self.shares(o.m, o.picks) and (o.act == .none or o.act == .weigh)));
        std.debug.assert(!o.list or (o.picks == 0 and !o.pair));
        const p = if (o.share) try self.get("matvec_share", macros.items) else try self.get("matvec", macros.items);
        const gy: usize = if (ksg > 1) n else (n + rpt * sgs - 1) / (rpt * sgs);
        return .{ .pipeline = p, .groups = .{ 1, gy, if (o.picks > 0) o.m * o.picks else if (split_m) o.m else 1 }, .group = .{ SIMD_WIDTH, sgs, 1 } };
    }

    /// Whether an MoE bank of `ty` runs packed on the matrix units (kernels/mx_bank.metal), an expert read once for all
    /// the tokens that picked it.
    pub fn banks(self: *const Kernels, ty: GgmlType, k: usize, n: usize, picks: usize) bool {
        return bankBytes(ty, k, n) != null and k % 256 == 0 and n % 32 == 0 and picks == 8 and self.dev.matrixUnits() and self.dev.metal41() and model.knob("PERMALLOY_PICK_MIN") == null;
    }

    /// The bytes of `rows` rows of `k` weights as kernels/mx_bank.h lays them out, or null for a type it has no layout for.
    pub fn bankBytes(ty: GgmlType, k: usize, rows: usize) ?usize {
        const step: usize = switch (ty) {
            .iq3_s => 432,
            .iq3_xxs => 400,
            .iq2_s => 320,
            .iq2_xs => 304,
            .iq2_xxs => 272,
            else => return null,
        };
        return rows / 32 * (k / 256) * (64 + 8 * step);
    }

    /// The file's bank packed: buffers w, out (`bankBytes`).
    pub fn mxBankPack(self: *Kernels, ty: GgmlType, k: usize, n: usize) !Launch {
        const p = try self.get("mx_bank_pack", &.{ .{ .name = "TY", .value = @intFromEnum(ty) }, .{ .name = "K", .value = @intCast(k) }, .{ .name = "N", .value = @intCast(n) } });
        return .{ .pipeline = p, .groups = .{ (n + 127) / 128, 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    /// `matvec` of a packed bank: the same buffers.
    pub fn mxBank(self: *Kernels, o: Mat) !Launch {
        const upto = if (model.knob("PERMALLOY_BANK_LANES")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch BANK_LANES else if (model.fast()) BANK_LANES else 0;
        return self.mxBankBy(o, if (o.m <= upto) .lanes else .matrix);
    }

    /// Who multiplies: the matrix units take 16 rows whatever the forward has, so in few rows the lanes do it themselves.
    pub const BankBy = enum { matrix, lanes };

    pub fn mxBankBy(self: *Kernels, o: Mat, by: BankBy) !Launch {
        std.debug.assert(o.m >= 1 and o.m <= MATVEC_MAX_ROWS and o.picks == 8 and o.act == (if (o.pair) Act.none else Act.weigh));
        const num = struct {
            fn of(comptime name: [:0]const u8, default: usize) usize {
                return if (model.knob(name)) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch default else default;
            }
        }.of;
        // The largest codebook leaves threadgroup memory for the sums of half as many simdgroups at 8 rows. The `exact` profile
        // splits K alike in every forward: a row's sums must not depend on how many rows it has.
        const split: usize = if (o.pair) num("PERMALLOY_BANK_SPLIT_PAIR", if (o.ty == .iq2_s and (o.m == 8 or !model.fast())) 4 else 8) else num("PERMALLOY_BANK_SPLIT", 4);
        const macros = [_]Macro{
            .{ .name = "TY", .value = @intFromEnum(o.ty) },
            .{ .name = "K", .value = @intCast(o.k) },                    .{ .name = "N", .value = @intCast(o.n) },
            .{ .name = "M", .value = @intCast(o.m) },                    .{ .name = "PICKS", .value = @intCast(o.picks) },
            .{ .name = "PAIR", .value = @intFromBool(o.pair) },          .{ .name = "SPLIT", .value = @intCast(split) },
            .{ .name = "XDIV", .value = @intCast(if (o.own_rows) 1 else o.picks) },
        };
        const p = switch (by) {
            .matrix => try self.get("mx_bank", &macros),
            .lanes => try self.get("mx_bank_rows", &macros),
        };
        return .{ .pipeline = p, .groups = .{ o.n / 32, o.m * o.picks, 1 }, .group = .{ SIMD_WIDTH * split * (@as(usize, 1) + @intFromBool(o.pair)), 1, 1 } };
    }

    /// Whether the matrix units take a weight of `ty` in rows of `k` as kernels/mx_walk.h lays it out.
    pub fn packs(self: *const Kernels, ty: GgmlType, k: usize) bool {
        const unit: usize = switch (ty) {
            .q8_0, .q4_1, .bf16 => 32,
            .i4 => 128,
            .i4s, .q4_k, .q5_k, .q6_k, .iq4_xs => 256,
            else => return false,
        };
        return k % unit == 0 and self.dev.matrixUnits() and self.dev.metal41();
    }

    /// Bytes of `n` rows of `k` weights packed (kernels/mx_walk.h MX_GROUP); 0: the file's rows as they are.
    pub fn packedBytes(ty: GgmlType, k: usize, n: usize) usize {
        // Per 256 weights of a row: the integers, the scales and minimums, the block floats.
        const per: usize = switch (ty) {
            .q8_0 => 256 + 16,
            .q4_1 => 128 + 32,
            .q4_k => 128 + 16 + 4,
            .q5_k => 160 + 16 + 4,
            .q6_k => 192 + 16 + 2,
            .iq4_xs => 128 + 8 + 2,
            .i4 => 128 + 4,
            .i4s => 128 + 8 + 2,
            else => return 0,
        };
        const nt = mxGroup(ty, n);
        return (n + nt - 1) / nt * nt * k / 32 * per / 8;
    }

    /// Rows of a packed weight that a simdgroup takes (kernels/mx_walk.h NT). A threadgroup runs on one core: a weight
    /// of few rows goes 16 at a time where the kernel can, for twice the threadgroups (hc down: 0.12 to
    /// 0.14 ms a forward at 3 to 5 rows; weights of 512 rows and more gained nothing).
    pub fn mxGroup(ty: GgmlType, n: usize) usize {
        return switch (ty) {
            .q8_0, .q4_1, .q4_k, .i4, .i4s => if (n <= MX_FEW_ROWS) 16 else 32,
            else => 32,
        };
    }

    /// The file's weight packed: buffers w, out.
    pub fn mxPack(self: *Kernels, ty: GgmlType, k: usize, n: usize) !Launch {
        const nt = mxGroup(ty, n);
        const p = try self.get("mx_pack", &.{ .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(k) }, .{ .name = "NT", .value = @intCast(nt) }, .{ .name = "N", .value = @intCast(n) } });
        return .{ .pipeline = p, .groups = .{ (n + 4 * nt - 1) / (4 * nt), 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    /// Simdgroups that split the K of a packed weight: enough that the weight makes MX_SIMDGROUPS in all, while each
    /// keeps a whole number of block floats. By the weight's shape alone: a row's sums must not depend on how many rows
    /// a forward has.
    /// Nor does the threadgroup memory of MATVEC_MAX_ROWS rows' sums allow more than 16 simdgroups a threadgroup.
    fn mxSplit(ty: GgmlType, k: usize, groups: usize, halves: usize) usize {
        const want = if (model.knob("PERMALLOY_MX_SGS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch MX_SIMDGROUPS else MX_SIMDGROUPS;
        const least: usize = switch (ty) {
            .i4 => 128,
            .i4s, .q4_k, .q5_k, .q6_k, .iq4_xs => 256,
            else => 32,
        };
        var split: usize = 1;
        while (split * halves < 16 and groups * halves * split < want and k % (2 * split * least) == 0) split *= 2;
        return split;
    }

    /// Steps a packed weight's lanes load in one go (kernels/mx_walk.h MX_AHEAD): a lane then waits for memory half as
    /// often, but keeps twice the weights in registers. Where that was faster on an M5 Pro, over cold weights: 6 bits
    /// (4096 x 2048: 35 to 28 us), iq4 up to 8192 rows (8192 x 2048: 50 to 40 us) and the hyper-connections' few long
    /// rows (11.2 to 10.4 us). Others lost, up to twice the time. Four steps lost everywhere but for i4. The sums are the same. A simdgroup of a split K has at least as many steps.
    /// PERMALLOY_MX_AHEAD=1 (bench): one step for all.
    fn mxAhead(ty: GgmlType, n: usize) usize {
        if (model.knob("PERMALLOY_MX_AHEAD")) |v| if (v[0] == '1') return 1;
        return switch (ty) {
            .q6_k => 2,
            .iq4_xs => if (n <= 8192) 2 else 1,
            .q8_0 => if (n <= MX_FEW_ROWS) 2 else 1,
            .i4 => if (n <= MX_FEW_ROWS) 4 else 1,
            .i4s => if (n <= MX_FEW_ROWS) 2 else 1,
            else => 1,
        };
    }

    /// `matvec` of a packed weight (kernels/mx_matvec.metal): the same buffers, acts none, `.hc` and `.conv`, or a pair.
    pub fn mxMatvec(self: *Kernels, o: Mat) !Launch {
        std.debug.assert(o.m >= 1 and o.m <= MATVEC_MAX_ROWS and o.picks == 0 and !o.list and (o.act == .none or o.act == .hc or o.act == .conv));
        const nt = mxGroup(o.ty, o.n);
        const groups = (o.n + nt - 1) / nt;
        const halves = @as(usize, 1) + @intFromBool(o.pair);
        const split = mxSplit(o.ty, o.k, groups, halves);
        var macros: std.ArrayList(Macro) = .empty;
        defer macros.deinit(self.gpa);
        try macros.appendSlice(self.gpa, &.{
            .{ .name = "TY", .value = @backingInt(o.ty) },                      .{ .name = "K", .value = @intCast(o.k) },
            .{ .name = "N", .value = @intCast(o.n) },                           .{ .name = "M", .value = @intCast(o.m) },
            .{ .name = "XS", .value = @intCast(if (o.xs == 0) o.k else o.xs) }, .{ .name = "OS", .value = @intCast(if (o.os == 0) o.n else o.os) },
            .{ .name = "ACT", .value = @backingInt(o.act) },                    .{ .name = "PAIR", .value = @intFromBool(o.pair) },
            .{ .name = "HC", .value = @intCast(o.hc) },                         .{ .name = "LOW", .value = @intCast(o.low) },
            .{ .name = "SPLIT", .value = @intCast(split) },                     .{ .name = "NT", .value = @intCast(nt) },
            .{ .name = "MX_AHEAD", .value = @intCast(@min(mxAhead(o.ty, o.n), o.k / 32 / split)) },
        });
        if (o.conv) |c| try macros.appendSlice(self.gpa, &.{
            .{ .name = "CH", .value = @intCast(c.ch) },       .{ .name = "TAPS", .value = @intCast(c.taps) },
            .{ .name = "SLOTS", .value = @intCast(c.slots) }, .{ .name = "SLOT", .value = @intCast(c.slot) },
        });
        return .{ .pipeline = try self.get("mx_matvec", macros.items), .groups = .{ groups, 1, 1 }, .group = .{ SIMD_WIDTH * split * halves, 1, 1 } };
    }

    /// The most threadgroup memory `mxWide` gives its partial sums.
    const WIDE_SUMS = 16 << 10;

    /// Whether `mxWide` takes a weight of `n` rows of a type that `packs`: the file's own bf16 rows go by whole groups.
    pub fn widens(self: *const Kernels, ty: GgmlType, k: usize, n: usize) bool {
        return self.packs(ty, k) and n % 4 == 0 and (ty != .bf16 or n % 32 == 0);
    }

    /// Whether a packed weight's kernels read the sums of x that `mxWideSums` leaves: a type with minimums.
    pub fn sumsX(ty: GgmlType) bool {
        return ty == .q4_1 or ty == .q4_k or ty == .q5_k;
    }

    /// The simdgroups that split the K of `mxWide`'s weight, and the rows of a tile: 64 rows where the weight's groups
    /// alone keep the cores busy, so that they are read half as often; else 32, and K split while a round of 64 rows
    /// makes fewer than MX_SIMDGROUPS simdgroups. By the weight alone, so a row's sums do not depend on the forward.
    pub fn wideShape(ty: GgmlType, k: usize, n: usize) struct { split: usize, tile: usize } {
        const nt = mxGroup(ty, n);
        const groups = (n + nt - 1) / nt;
        if (groups >= MX_SIMDGROUPS) return .{ .split = 1, .tile = 64 };
        const least: usize = switch (ty) {
            .i4 => 128,
            .i4s, .q4_k, .q5_k, .q6_k, .iq4_xs => 256,
            else => 32,
        };
        var split: usize = 1;
        while (2 * groups * split < MX_SIMDGROUPS and k % (2 * split * least) == 0 and 2 * split * 32 * nt * 4 <= WIDE_SUMS) split *= 2;
        return .{ .split = split, .tile = 32 };
    }

    /// `gemm` off a packed weight or the file's bf16 rows (kernels/mx_wide.metal): no pass that decodes it to memory.
    /// Buffers: 0 a (halfs, memory for whole sixteens of rows), 1 the weight, 2 out, 3 the gate rows (`.swiglu`), 4 the
    /// control block, 5 `mxWideSums`' output (`sumsX`). The grid's x counts tiles of `wideShape` rows.
    pub fn mxWide(self: *Kernels, ty: GgmlType, k: usize, n: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize) !Launch {
        std.debug.assert(self.widens(ty, k, n) and @backingInt(act) <= @backingInt(Act.swiglu));
        const nt = mxGroup(ty, n);
        const shape = wideShape(ty, k, n);
        const p = try self.get("mx_wide", &.{
            .{ .name = "TY", .value = @backingInt(ty) },          .{ .name = "K", .value = @intCast(k) },
            .{ .name = "N", .value = @intCast(n) },               .{ .name = "NT", .value = @intCast(nt) },
            .{ .name = "TR", .value = @intCast(shape.tile) },     .{ .name = "SPLIT", .value = @intCast(shape.split) },
            .{ .name = "ACT", .value = @backingInt(act) },        .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "LOW", .value = @intCast(low) },           .{ .name = "PER", .value = @intCast(per) },
            .{ .name = "HOUT", .value = @intFromBool(half_out) },
        });
        return .{ .pipeline = p, .groups = .{ 1, (n + nt - 1) / nt, 1 }, .group = .{ SIMD_WIDTH * shape.split, 1, 1 } };
    }

    /// What the minimums of a packed weight are multiplied by: buffers 0 a (halfs), 1 out, 2 the control block. The
    /// grid's y counts rows.
    pub fn mxWideSums(self: *Kernels, k: usize, per: usize) !Launch {
        const p = try self.get("mx_wide_sums", &.{ .{ .name = "K", .value = @intCast(k) }, .{ .name = "PER", .value = @intCast(per) } });
        return .{ .pipeline = p, .groups = .{ (k / 32 + 63) / 64, 1, 1 }, .group = .{ 64, 1, 1 } };
    }

    /// The rows of a `mxWideHc` tile.
    pub const WIDE_HC_ROWS = 32;

    /// hc_tile.metal off a packed up projection (kernels/mx_wide_hc.metal): buffers 0 the low-rank rows as halfs, 1 the
    /// weight, 2 the normed streams, 3 out, 4 out as halfs, 5 the control block, 6 `mxWideSums`' output (`sumsX`). The
    /// grid's x counts tiles of WIDE_HC_ROWS rows.
    pub fn mxWideHc(self: *Kernels, ty: GgmlType, low: usize, dim: usize, hc: usize) !Launch {
        std.debug.assert(dim % 32 == 0 and mxGroup(ty, dim * hc) == 32 and self.widens(ty, low, dim * hc));
        const p = try self.get("mx_wide_hc", &.{
            .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(low) },
            .{ .name = "NT", .value = 32 },              .{ .name = "TR", .value = WIDE_HC_ROWS },
            .{ .name = "HC", .value = @intCast(hc) },    .{ .name = "DIM", .value = @intCast(dim) },
        });
        return .{ .pipeline = p, .groups = .{ 1, dim / 32, 1 }, .group = .{ SIMD_WIDTH, 1, 1 } };
    }

    /// Whether a weight of `k` values a row can be scored at 2 bits (kernels/mx_coarse.h).
    pub fn coarsens(self: *const Kernels, k: usize) bool {
        return k % 64 == 0 and self.dev.matrixUnits() and self.dev.metal41();
    }

    /// Bytes of `n` rows of `k` values at 2 bits (kernels/mx_coarse.h CS_GROUP): `n` rows from a multiple of 32 on are
    /// a run of these bytes.
    pub fn coarseBytes(k: usize, n: usize) usize {
        return (n + 31) / 32 * (k / 64) * (64 + 512);
    }

    /// `n` rows of `k` floats at 2 bits: buffers w, out.
    pub fn coarsePack(self: *Kernels, k: usize, n: usize) !Launch {
        const p = try self.get("mx_coarse_pack", &.{ .{ .name = "K", .value = @intCast(k) }, .{ .name = "N", .value = @intCast(n) } });
        return .{ .pipeline = p, .groups = .{ (n + 127) / 128, 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    /// Bytes of `coarseX`'s output: 8 rows of integers, and of a scale and a sum for 64 of them.
    pub fn coarseXBytes(k: usize) usize {
        return 8 * (k + k / 64 * 8);
    }

    /// `m` rows of `k` activations as `coarseMatvec` reads them: buffers x, out.
    pub fn coarseX(self: *Kernels, k: usize, m: usize) !Launch {
        std.debug.assert(m >= 1 and m <= 8);
        const p = try self.get("mx_coarse_x", &.{ .{ .name = "K", .value = @intCast(k) }, .{ .name = "M", .value = @intCast(m) } });
        return .{ .pipeline = p, .groups = .{ 1, 1, 1 }, .group = .{ k / 64, 8, 1 } };
    }

    /// `m` rows of activations times a weight of `n` rows at 2 bits: buffers w, `coarseX`'s output, out ([m, os]), the
    /// largest result of every 32 rows ([m, n / 32]). `bias`: and a float a row that its results have added, buffer 4.
    pub fn coarseMatvec(self: *Kernels, k: usize, n: usize, m: usize, os_: usize, bias: bool) !Launch {
        std.debug.assert(m >= 1 and m <= 8 and os_ >= n);
        const p = try self.get("mx_coarse_matvec", &.{ .{ .name = "K", .value = @intCast(k) }, .{ .name = "N", .value = @intCast(n) }, .{ .name = "M", .value = @intCast(m) }, .{ .name = "OS", .value = @intCast(os_) }, .{ .name = "BIAS", .value = @intFromBool(bias) } });
        return .{ .pipeline = p, .groups = .{ (n + 31) / 32, 1, 1 }, .group = .{ SIMD_WIDTH, 1, 1 } };
    }

    /// GatedDeltaNet's step off the base and the log (kernels/gdn_rank.metal), for `m` rows of `xs` floats and a state of
    /// `slot` floats: gdn_step's buffers. It takes key dims in whole simdgroups of vectors, and a simdgroup a key held.
    pub fn gdnRank(self: *Kernels, nk: usize, nv: usize, dk: usize, xs: usize, m: usize, slot: usize) !Launch {
        std.debug.assert(dk % 128 == 0);
        const p = try self.get("gdn_rank", &.{
            .{ .name = "NK", .value = @intCast(nk) },   .{ .name = "NV", .value = @intCast(nv) },                                .{ .name = "DK", .value = @intCast(dk) },
            .{ .name = "XS", .value = @intCast(xs) },   .{ .name = "M", .value = @intCast(m) },                                  .{ .name = "SLOT", .value = @intCast(slot) },
            .{ .name = "LOG", .value = model.gdn_log }, .{ .name = "KEYS", .value = model.gdn_log_flush - 1 + MATVEC_MAX_ROWS },
        });
        return .{ .pipeline = p, .groups = .{ nv, 1, 1 }, .group = .{ dk * 4, 1, 1 } };
    }

    /// `hcMix` of a packed up projection (kernels/mx_hc.metal): the same buffers.
    pub fn mxHc(self: *Kernels, ty: GgmlType, low: usize, dim: usize, hc: usize, m: usize, xs: usize) !Launch {
        std.debug.assert(dim % 32 == 0);
        std.debug.assert(mxGroup(ty, dim * hc) == 32);
        const p = try self.get("mx_hc", &.{
            .{ .name = "NT", .value = 32 },
            .{ .name = "TY", .value = @backingInt(ty) },
            .{ .name = "K", .value = @intCast(low) },
            .{ .name = "M", .value = @intCast(m) },
            .{ .name = "XS", .value = @intCast(xs) },
            .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "DIM", .value = @intCast(dim) },
        });
        return .{ .pipeline = p, .groups = .{ dim / 32, 1, 1 }, .group = .{ SIMD_WIDTH * hc, 1, 1 } };
    }

    /// A hyper-connection's read (kernels/hc_mix.metal): buffers 0 the up projection, 1 the low-rank rows, 2 the
    /// normed streams, 3 out [m, dim].
    pub fn hcMix(self: *Kernels, ty: GgmlType, low: usize, dim: usize, hc: usize, m: usize, xs: usize) !Launch {
        const raw_unit = unitElems(ty);
        const want_slices = wantsSlices(raw_unit, low);
        // On GPUs with Dynamic Caching (M3+), packing wide-unit K-quants (e.g. Q4_K UNIT=64 -> 2 outputs/simdgroup)
        // skips UNIT32 slicing and cuts loads in half; on M1/M2 keep UNIT32 to avoid register spilling on multi-row.
        const use_wide = self.dev.dynamicCaching() and (low % raw_unit == 0) and (hc * (low / raw_unit) <= SIMD_WIDTH) and (SIMD_WIDTH % (hc * (low / raw_unit)) == 0);
        const unit = if (!use_wide and want_slices) 32 else raw_unit;
        const mv_units = low / unit;
        const packed_lanes = hc * mv_units;
        const use_packed = (low % unit == 0) and packed_lanes <= SIMD_WIDTH and (SIMD_WIDTH % packed_lanes == 0) and (mv_units > 0 and (mv_units & (mv_units - 1)) == 0) and (hc > 0 and (hc & (hc - 1)) == 0);
        const per_sg: usize = if (use_packed) SIMD_WIDTH / packed_lanes else 1;
        const stage = use_packed and m >= 3 and low % 4 == 0;
        const hc_r: usize = if (stage) 2 else 1;
        var macros: std.ArrayList(Macro) = .empty;
        defer macros.deinit(self.gpa);
        try macros.appendSlice(self.gpa, &.{
            .{ .name = "TY", .value = @backingInt(ty) },           .{ .name = "K", .value = @intCast(low) },
            .{ .name = "N", .value = @intCast(hc * dim) },         .{ .name = "M", .value = @intCast(m) },
            .{ .name = "XS", .value = @intCast(xs) },              .{ .name = "COLS", .value = 0 },
            .{ .name = "HC", .value = @intCast(hc) },              .{ .name = "DIM", .value = @intCast(dim) },
            .{ .name = "HC_STAGE", .value = @intFromBool(stage) }, .{ .name = "HC_R", .value = @intCast(hc_r) },
        });
        if (!use_wide and want_slices) try macros.append(self.gpa, .{ .name = "UNIT32", .value = 1 });
        const p = try self.get("hc_mix", macros.items);
        const per_tg = SIMDGROUPS * per_sg * hc_r;
        return .{ .pipeline = p, .groups = .{ 1, (dim + per_tg - 1) / per_tg, 1 }, .group = .{ SIMD_WIDTH, SIMDGROUPS, 1 } };
    }

    /// out[rows, n] = act(a[rows, k] b[n, k]^T) on the matrix units, a and b halfs, out floats or, `half_out`, halfs
    /// (kernels/gemm.metal), `per` rows a token. Buffers:
    /// 0 a, 1 b, 2 out, 3 what the activation reads, 4 the control block. The grid's y counts `gemmRows(k)` rows.
    /// `block`: row tiles that go over the weight together (`gemmBlock`; 0: none).
    pub fn gemm(self: *Kernels, k: usize, n: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize, block: usize) !Launch {
        // Half as wide a tile where that leaves fewer idle columns: the hyper-connections' 260 outputs.
        const cols: usize = if ((n - 1) % GEMM_COLS < GEMM_COLS / 2) GEMM_COLS / 2 else GEMM_COLS;
        const simdgroups = GEMM_SIMDGROUPS * cols / GEMM_COLS;
        const p = try self.get("gemm", &.{
            .{ .name = "K", .value = @intCast(k) },         .{ .name = "N", .value = @intCast(n) },
            .{ .name = "ACT", .value = @backingInt(act) }, .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "LOW", .value = @intCast(low) },     .{ .name = "TM", .value = @intCast(gemmRows(k)) },
            .{ .name = "TN", .value = @intCast(cols) },     .{ .name = "SGS", .value = @intCast(simdgroups) },
            .{ .name = "HOUT", .value = @intFromBool(half_out) }, .{ .name = "PER", .value = @intCast(per) },
            self.run(),                                      .{ .name = "BLOCK", .value = @intCast(block) },
        });
        return .{ .pipeline = p, .groups = .{ (n + cols - 1) / cols, 1, 1 }, .group = .{ SIMD_WIDTH * simdgroups, 1, 1 } };
    }

    /// `gemm` split across `sk` K-slices on the matrix units for short chunks where small N starves wide GPUs:
    /// writes `sk` partial float tiles into buffer 2, reduced by `gemmReduce`.
    pub fn gemmSplitK(self: *Kernels, k: usize, n: usize, tm: usize, tn: usize, sgs: usize, sk: usize, per: usize) !Launch {
        const p = try self.get("gemm", &.{
            .{ .name = "K", .value = @intCast(k) },   .{ .name = "N", .value = @intCast(n) },
            .{ .name = "ACT", .value = 0 },           .{ .name = "HC", .value = 0 },
            .{ .name = "LOW", .value = 0 },           .{ .name = "TM", .value = @intCast(tm) },
            .{ .name = "TN", .value = @intCast(tn) }, .{ .name = "SGS", .value = @intCast(sgs) },
            .{ .name = "HOUT", .value = 0 },          .{ .name = "PER", .value = @intCast(per) },
            .{ .name = "SK", .value = @intCast(sk) }, self.run(),
        });
        return .{ .pipeline = p, .groups = .{ (n + tn - 1) / tn, 1, sk }, .group = .{ SIMD_WIDTH * sgs, 1, 1 } };
    }

    /// Reduces `sk` split-K partial float tiles (kernels/gemm_reduce.metal). Buffers: 0 part, 1 out, 2 aux (`.swiglu`),
    /// 3 the control block.
    pub fn gemmReduce(self: *Kernels, n: usize, sk: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize) !Launch {
        const p = try self.get("gemm_reduce", &.{
            .{ .name = "N", .value = @intCast(n) },        .{ .name = "SK", .value = @intCast(sk) },
            .{ .name = "ACT", .value = @backingInt(act) }, .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "LOW", .value = @intCast(low) },    .{ .name = "HOUT", .value = @intFromBool(half_out) },
            .{ .name = "PER", .value = @intCast(per) },
        });
        return .{ .pipeline = p, .groups = .{ (n / 4 + 63) / 64, 1, 1 }, .group = .{ 64, 1, 1 } };
    }

    /// `gemm` straight off a weight of `ty` where there are no matrix units (kernels/qgemm.metal): no dequant pass.
    /// Buffers: 0 a, 1 the weight, 2 out, 3 the gate rows (`.swiglu`), 4 the control block. The grid's y counts
    /// `tr` rows (QGEMM_ROWS or half).
    pub fn qgemm(self: *Kernels, ty: GgmlType, k: usize, n: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize, tr: usize) !Launch {
        std.debug.assert(k % 64 == 0 and @backingInt(act) <= @backingInt(Act.swiglu));
        const p = try self.get("qgemm", &.{
            .{ .name = "TY", .value = @backingInt(ty) },          .{ .name = "K", .value = @intCast(k) },
            .{ .name = "N", .value = @intCast(n) },               .{ .name = "TR", .value = @intCast(tr) },
            .{ .name = "NK", .value = MOE_SIMD_STEP },            .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "LOW", .value = @intCast(low) },           .{ .name = "ACT", .value = @backingInt(act) },
            .{ .name = "HOUT", .value = @intFromBool(half_out) }, .{ .name = "PER", .value = @intCast(per) },
        });
        return .{ .pipeline = p, .groups = .{ (n + 63) / 64, 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    /// How a lane holds its elements of a matrix multiply's result (kernels/model.h `RUN`): in fours on the matrix
    /// units of an M5, in twos where simdgroup matrices multiply.
    pub fn run(self: *const Kernels) Macro {
        return .{ .name = "RUN", .value = if (self.dev.matrixUnits()) 4 else 2 };
    }

    /// An MoE bank over a chunk's pairs sorted by expert (kernels/moe_gather.metal): `n` outputs
    /// an expert, `packed_bank`: of a bank as `mxBankPack` leaves it. Buffers: 0 x, 1 the bank, 2 out, 3 the gate rows (`.swiglu`) or, `pair`, the up bank, 4 the picks,
    /// 5 the order, 6 the runs. The grid's y counts tiles of `tile` rows (one of the MOE_*_TILE_ROWS).
    pub fn moeGather(self: *Kernels, ty: GgmlType, k: usize, n: usize, experts: usize, act: Act, pair: bool, tile: usize, packed_bank: bool) !Launch {
        std.debug.assert(k % 64 == 0 and n % 64 == 0);
        const cols: usize = if (pair) 32 else 64;
        const shape: Macro = if (tile <= MOE_SIMD_TILE_ROWS) .{ .name = "NK", .value = MOE_SIMD_STEP } else self.run();
        const p = try self.get("moe_gather", &.{
            .{ .name = "TY", .value = @backingInt(ty) },   .{ .name = "K", .value = @intCast(k) },
            .{ .name = "N", .value = @intCast(n) },        .{ .name = "EXPERTS", .value = @intCast(experts) },
            .{ .name = "ACT", .value = @backingInt(act) }, .{ .name = "PAIR", .value = @intFromBool(pair) },
            .{ .name = "TR", .value = @intCast(tile) },    shape,
            .{ .name = "PACKED", .value = @intFromBool(packed_bank) },
        });
        return .{ .pipeline = p, .groups = .{ n / cols, 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    /// `moeGather` of a packed bank (kernels/mx_bank_runs.metal), at tiles of 16 to 64 rows in steps of 16: the same
    /// buffers. `pair`: `.swiglu` of a gate and an up bank; else `.weigh`.
    pub fn mxBankRuns(self: *Kernels, ty: GgmlType, k: usize, n: usize, experts: usize, pair: bool, tile: usize) !Launch {
        std.debug.assert(tile % 16 == 0 and tile >= 16 and tile <= 64);
        // The simdgroups that share a codebook, 32 outputs each.
        const sgs = 4;
        const p = try self.get("mx_bank_runs", &.{
            .{ .name = "TY", .value = @backingInt(ty) },       .{ .name = "K", .value = @intCast(k) },
            .{ .name = "N", .value = @intCast(n) },            .{ .name = "EXPERTS", .value = @intCast(experts) },
            .{ .name = "TR", .value = @intCast(tile) },        .{ .name = "GS", .value = sgs },
            .{ .name = "PAIR", .value = @intFromBool(pair) },
        });
        return .{ .pipeline = p, .groups = .{ n / 32 / sgs, 1, 1 }, .group = .{ SIMD_WIDTH * sgs, 1, 1 } };
    }

    fn dequantThreads(ty: GgmlType, n: usize) usize {
        return switch (ty) {
            .q8_0 => n / 4,
            .q4_k, .q5_k, .q6_k, .iq4_xs => n / 8,
            else => n / (if (ty.isQuantized()) ty.unitElems() else 4),
        };
    }

    /// A plain weight over `m` rows on the matrix units (kernels/dense_tile.metal): buffers 0 x as halfs [tm, k],
    /// 1 w, 2 out [m, n]. `lo`: x has m more rows, what the halfs left out.
    pub fn denseTile(self: *Kernels, ty: GgmlType, k: usize, n: usize, m: usize, tm: usize, lo: bool) !Launch {
        const mm = m << @intFromBool(lo);
        std.debug.assert(k % 64 == 0 and mm <= tm);
        const num = struct {
            fn of(comptime name: [:0]const u8, default: usize) usize {
                return if (model.knob(name)) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch default else default;
            }
        }.of;
        // A weight of few rows: K split among a threadgroup's simdgroups, up to PERMALLOY_TILE_SPLIT (8) of them, while
        // the weight makes no more than PERMALLOY_TILE_WIDE (1024) simdgroups in all, and while each simdgroup's tile at
        // one unit a step and its partial sums over the `tm` rows of room fit the threadgroup's memory. By the room,
        // not by `m`: a row's sums must not depend on how many rows the forward has.
        // What the threadgroup's memory leaves the tiles and sums: 30 KB of the 32 less the codebook grid the kernel
        // stages beside them (`GG_STAGE`).
        const room = (30 << 10) - stagedGridBytes(ty);
        var split: usize = 1;
        const units = k / 32;
        if (n % 32 == 0) {
            const per_sg = 32 * (32 + 8) * 2 + tm * 32 * 4;
            while (split * 2 <= num("PERMALLOY_TILE_SPLIT", 8) and (n / 32) * split * 2 <= num("PERMALLOY_TILE_WIDE", 1024) and units % (split * 2) == 0 and split * 2 * per_sg <= room) split *= 2;
        }
        // Units a step: PERMALLOY_TILE_UPS (2), while they divide a simdgroup's part of the row and the tiles and the
        // parts' sums fit the threadgroup's memory.
        var ups: usize = num("PERMALLOY_TILE_UPS", 2);
        const sums = if (split > 1 or lo) split * mm * 32 * 4 else 0;
        while (ups > 1 and ((units / split) % ups != 0 or split * 32 * (32 * ups + 8) * 2 + sums > room)) ups /= 2;
        std.debug.assert(split * 32 * (32 * ups + 8) * 2 + sums + stagedGridBytes(ty) <= 32 << 10);
        const p = try self.get("dense_tile", &.{
            .{ .name = "TY", .value = @backingInt(ty) },            .{ .name = "K", .value = @intCast(k) },
            .{ .name = "N", .value = @intCast(n) },                 .{ .name = "M", .value = @intCast(m) },
            .{ .name = "TM", .value = @intCast(tm) },               .{ .name = "SGS", .value = @intCast(split) },
            .{ .name = "SPLIT", .value = @intFromBool(split > 1) }, .{ .name = "LO", .value = @intFromBool(lo) },
            .{ .name = "UPS", .value = @intCast(ups) },             self.run(),
        });
        return .{ .pipeline = p, .groups = .{ (n + 31) / 32, 1, 1 }, .group = .{ 32 * split, 1, 1 } };
    }

    /// The threadgroup memory a kernel's `GG_STAGE` takes for `ty`'s codebook grid (kernels/quant_types.h, quant.h):
    /// the IQ2 grids staged as two half4 an entry (`GG_DEQ_H`), the IQ3 grids as their own entries; none for a type
    /// without a staged grid.
    fn stagedGridBytes(ty: GgmlType) usize {
        return switch (ty) {
            .iq2_xxs => 256 * 2 * 8,
            .iq2_xs => 512 * 2 * 8,
            .iq2_s => 1024 * 2 * 8,
            .iq3_xxs => 256 * 4,
            .iq3_s => 512 * 4,
            else => 0,
        };
    }

    /// The `n` weights at w as halfs, for `gemm`: buffers w, out.
    pub fn dequantHalf(self: *Kernels, ty: GgmlType, n: usize) !Launch {
        const unit: usize = if (ty.isQuantized()) ty.unitElems() else 4;
        std.debug.assert(n % unit == 0);
        const threads = dequantThreads(ty, n);
        const coal = ty == .q8_0 or ty == .q4_k or ty == .q5_k or ty == .q6_k or ty == .iq4_xs;
        const tg: usize = if (coal or self.dev.matrixUnits() or !self.dev.dynamicCaching()) 256 else 1024;
        const p = try self.get("dequant", &.{ .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(n) }, .{ .name = "HALF", .value = 1 }, .{ .name = "STAGE", .value = 1 } });
        return .{ .pipeline = p, .groups = .{ (threads + tg - 1) / tg, 1, 1 }, .group = .{ tg, 1, 1 } };
    }

    /// The `n` weights at w as f32: buffers w, out.
    pub fn dequant(self: *Kernels, ty: GgmlType, n: usize) !Launch {
        const unit: usize = if (ty.isQuantized()) ty.unitElems() else 4;
        std.debug.assert(n % unit == 0);
        const threads = dequantThreads(ty, n);
        const p = try self.get("dequant", &.{ .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(n) } });
        return .{ .pipeline = p, .groups = .{ (threads + 63) / 64, 1, 1 }, .group = .{ 64, 1, 1 } };
    }

    /// The pipeline of function `file`'s stem in `file`.metal under `macros`, compiled on first use. Thread-safe.
    /// Between `list` and `compileListed` a kernel not compiled yet is only listed, and the pipeline is empty.
    pub fn get(self: *Kernels, comptime file: []const u8, macros: []const Macro) !metal.Pipeline {
        var kbuf: [512]u8 = undefined;
        const key = try keyOf(&kbuf, file, macros);
        {
            self.lock.lock();
            defer self.lock.unlock();
            if (self.pipelines.get(key)) |p| return p;
            if (self.listing) {
                const gop = try self.listed.getOrPut(self.gpa, key);
                if (!gop.found_existing) {
                    gop.key_ptr.* = try self.gpa.dupe(u8, key);
                    gop.value_ptr.* = .{ .file = file, .macros = try self.gpa.dupe(Macro, macros) };
                }
                return .{ .id = null };
            }
        }
        return self.compile(file, macros);
    }

    fn keyOf(buf: []u8, file: []const u8, macros: []const Macro) ![]const u8 {
        var w: std.Io.Writer = .fixed(buf);
        try w.writeAll(file);
        for (macros) |m| try w.print("|{s}={d}", .{ m.name, m.value });
        return w.buffered();
    }

    fn compile(self: *Kernels, file: []const u8, macros: []const Macro) !metal.Pipeline {
        var kbuf: [512]u8 = undefined;
        const key = try keyOf(&kbuf, file, macros);
        var nbuf: [64]u8 = undefined;
        self.lock.lock();
        const src = self.source(std.fmt.bufPrint(&nbuf, "{s}.metal", .{file}) catch unreachable) catch |e| {
            self.lock.unlock();
            return e;
        };
        self.lock.unlock();

        const pool = metal.Pool.open();
        defer pool.close();
        const t0 = os.nowNs();
        var diag: []const u8 = "";
        // The kernels of packed weights read them as 4-bit tensors (`packs`).
        const minor: usize = if (std.mem.startsWith(u8, file, "mx_")) 1 else 0;
        const lib = self.dev.library(src, macros, minor, &diag) catch |e| {
            std.debug.print("kernel {s}: {s}\n", .{ key, diag });
            return e;
        };
        defer metal.release(lib);
        const p = try self.dev.pipeline(lib, file);

        self.lock.lock();
        defer self.lock.unlock();
        self.compiled += 1;
        self.compile_ns += os.nowNs() - t0;
        const gop = try self.pipelines.getOrPut(self.gpa, key);
        if (!gop.found_existing) {
            gop.key_ptr.* = try self.gpa.dupe(u8, key);
            gop.value_ptr.* = p;
        }
        return gop.value_ptr.*;
    }

    /// From here to `compileListed`, `get` lists the kernels asked for instead of compiling them one by one.
    pub fn list(self: *Kernels) void {
        self.listing = true;
    }

    /// Compiles the listed kernels, many at a time: Metal's compiler runs in processes of its own, and one kernel
    /// after another keeps a single core busy for most of the load.
    pub fn compileListed(self: *Kernels) !void {
        self.listing = false;
        defer {
            for (self.listed.keys(), self.listed.values()) |key, k| {
                self.gpa.free(key);
                self.gpa.free(k.macros);
            }
            self.listed.clearAndFree(self.gpa);
        }
        const Work = struct {
            ker: *Kernels,
            failed: std.atomic.Value(bool) = .init(false),

            fn one(ctx: ?*anyopaque, i: usize) callconv(.c) void {
                const w: *@This() = @ptrCast(@alignCast(ctx));
                const k = w.ker.listed.values()[i];
                _ = w.ker.compile(k.file, k.macros) catch w.failed.store(true, .monotonic);
            }
        };
        var work = Work{ .ker = self };
        self.dev.compileWide(true);
        defer self.dev.compileWide(false);
        os.parallelFor(self.listed.count(), &work, Work.one);
        // `compile` has said which and why.
        if (work.failed.load(.monotonic)) return error.KernelCompileFailed;
    }
};
