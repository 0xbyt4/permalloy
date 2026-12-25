//! Images. A picture's bytes become the rows the trunk takes in place of token embeddings: ImageIO decodes it, it is
//! resized as the release's processor does (to whole 2 x 2 blocks of patches within the pixel bounds, by Pillow's
//! bicubic), cut into patches and run through the mmproj's tower on the GPU: the patch embedding, the tower's
//! blocks, and the merger that makes one row of the trunk's width out of each block of patches. Math: transformers'
//! modeling_qwen4_exp.py (`Qwen4ExpVisionModel`).
const std = @import("std");
const gguf = @import("gguf.zig");
const quants = @import("quants.zig");
const metal = @import("gpu.zig");
const kernels = @import("kernels.zig");
const model = @import("model.zig");
const os = @import("os.zig");

const Buf = metal.Buffer;
/// What an image takes on its way to rows is freed with it: a tower's own allocator may never free.
const scratch = std.heap.c_allocator;

/// The pixels an image is brought within. The least is the release's (preprocessor_config.json); its most is 16.7
/// million, which the tower would take minutes over, every patch attending every patch: 1536 x 1536, 2,304 tokens,
/// as mlx-serve caps it.
const min_pixels = 256 * 256;
const max_pixels = 1536 * 1536;
/// The most a picture's file may declare, checked before anything is decoded: a side, and the pixels in all (8192 x
/// 8192, 256 MiB at four bytes a pixel, the bitmap it is drawn into). Real photos fit; the tower takes at most 1536 x
/// 1536 of any of them. With both sides at most 16,384 their product and its four bytes a pixel stay far within a usize.
pub const max_side = 16384;
pub const max_decoded = 8192 * 8192;
/// The most one side may be times the other (the processor's limit).
pub const max_ratio = 200;

extern "c" fn CFDataCreate(allocator: ?*anyopaque, bytes: [*]const u8, len: isize) ?*anyopaque;
extern "c" fn CFRelease(object: ?*anyopaque) void;
extern "c" fn CGImageSourceCreateWithData(data: ?*anyopaque, options: ?*anyopaque) ?*anyopaque;
extern "c" fn CGImageSourceGetType(source: ?*anyopaque) ?*anyopaque;
extern "c" fn CFStringGetCString(string: ?*anyopaque, buf: [*]u8, len: isize, encoding: u32) bool;
/// CFStringEncoding kCFStringEncodingUTF8.
const cf_utf8 = 0x08000100;
extern "c" fn CGImageSourceCreateImageAtIndex(source: ?*anyopaque, index: usize, options: ?*anyopaque) ?*anyopaque;
extern "c" fn CGImageSourceCopyPropertiesAtIndex(source: ?*anyopaque, index: usize, options: ?*anyopaque) ?*anyopaque;
extern "c" fn CFDictionaryGetValue(dict: ?*anyopaque, key: ?*const anyopaque) ?*anyopaque;
extern "c" fn CFNumberGetValue(number: ?*anyopaque, kind: isize, out: *i64) bool;
extern "c" const kCGImagePropertyPixelWidth: ?*const anyopaque;
extern "c" const kCGImagePropertyPixelHeight: ?*const anyopaque;
extern "c" const kCGImagePropertyOrientation: ?*const anyopaque;
extern "c" fn CGImageSourceGetStatusAtIndex(source: ?*anyopaque, index: usize) i32;
extern "c" fn CGImageGetDataProvider(image: ?*anyopaque) ?*anyopaque;
extern "c" fn CGDataProviderCopyData(provider: ?*anyopaque) ?*anyopaque;
/// CGImageSourceStatus kCGImageStatusComplete.
const image_complete = 0;
/// CFNumberType kCFNumberSInt64Type.
const cf_sint64 = 4;
extern "c" fn CGImageGetWidth(image: ?*anyopaque) usize;
extern "c" fn CGImageGetHeight(image: ?*anyopaque) usize;
extern "c" fn CGColorSpaceCreateDeviceRGB() ?*anyopaque;
extern "c" fn CGBitmapContextCreate(data: [*]u8, w: usize, h: usize, bits: usize, row_bytes: usize, space: ?*anyopaque, info: u32) ?*anyopaque;
extern "c" fn CGContextSetRGBFillColor(ctx: ?*anyopaque, r: f64, g: f64, b: f64, a: f64) void;
extern "c" fn CGContextFillRect(ctx: ?*anyopaque, rect: Rect) void;
extern "c" fn CGContextDrawImage(ctx: ?*anyopaque, rect: Rect, image: ?*anyopaque) void;
const Rect = extern struct { x: f64 = 0, y: f64 = 0, w: f64, h: f64 };

/// Pixels of four bytes, red, green, blue and one unused, row by row from the top. `turn`: the way they lie, as
/// EXIF's orientation counts it (1: upright); a camera stores a picture as its sensor was held.
const Pixels = struct { px: []u8, w: usize, h: usize, turn: u8 = 1 };

/// kernels/vision.h `Grid`.
const Grid = extern struct { rows: u32, gw: u32 };

/// A weight as `gemm` binds it: `n` rows of `k` halfs.
const Weight = struct { buf: Buf, off: usize, k: usize, n: usize };

/// An image on its way through the tower: the streams, a row a patch (the trunk's rows at the end); a block's
/// normed input, then its attention's output; its queries, keys and values, a patch's in a row, and as a matrix a
/// head; its MLP's hidden rows.
const Work = struct { x: Buf, h: Buf, qkv: Buf, heads: Buf, hidden: Buf, grid: Grid };

/// The attention's tile (kernels/vis_attn.metal): queries by keys, and the simdgroups on it. The best of sixteen
/// shapes on an M5 Ultra and within 3% of it on an M4 Max, where the linears take most of an image's time.
const attn_rows = 16;
const attn_keys = 64;
const attn_simdgroups = 2;

/// An image's rows for the trunk, `gh * gw` of them, row by row of the grid.
pub const Rows = struct { gh: u32, gw: u32, rows: []f32 };

pub const Tower = struct {
    gpa: std.mem.Allocator,
    dev: metal.Device,
    ker: *kernels.Kernels,
    file: gguf.File,
    /// The 2-D weights as halfs: bound where the file has them when it has them so, else decoded once.
    weights: std.StringHashMapUnmanaged(Weight) = .empty,
    /// Every 1-D tensor as f32, and where each starts.
    params: Buf,
    param_at: std.StringHashMapUnmanaged(usize) = .empty,
    /// The learned positions, a row per cell of a `side` x `side` grid.
    table: []f32,
    side: usize,
    /// `gemm` reads its row count from a forward's control block: the tower's own.
    ctl: Buf,
    blocks: usize,
    dim: usize,
    heads: usize,
    patch: usize,
    /// The trunk's width.
    out: usize,

    /// The tower of the mmproj at `path`, for a trunk `width` wide.
    pub fn load(gpa: std.mem.Allocator, dev: metal.Device, ker: *kernels.Kernels, path: []const u8, width: usize) !*Tower {
        var file = try gguf.File.open(gpa, path);
        errdefer file.deinit();
        const shape = try shapeOf(&file, width);
        const t = try gpa.create(Tower);
        t.* = .{
            .gpa = gpa,
            .dev = dev,
            .ker = ker,
            .file = file,
            .params = undefined,
            .table = undefined,
            .side = shape.side,
            .ctl = try dev.buffer(@sizeOf(model.Ctl)),
            .blocks = shape.blocks,
            .dim = shape.dim,
            .heads = shape.heads,
            .patch = shape.patch,
            .out = width,
        };
        try t.wrap();
        try t.compile();
        // A first image now rather than in a request.
        const gray = try fit(64, 64, 2 * t.patch);
        const px = try scratch.alloc(u8, gray[0] * gray[1] * 4);
        defer scratch.free(px);
        @memset(px, 128);
        scratch.free((try t.run(scratch, .{ .px = px, .w = gray[1], .h = gray[0] })).rows);
        return t;
    }

    /// Compiles the kernels of an image, side by side.
    fn compile(t: *Tower) !void {
        const none = Work{ .x = t.ctl, .h = t.ctl, .qkv = t.ctl, .heads = t.ctl, .hidden = t.ctl, .grid = .{ .rows = 4, .gw = 2 } };
        t.ker.list();
        // The blocks are alike: the patch embedding, one of them and the merger ask for every kernel.
        for ([_]usize{ 0, 1, t.blocks + 1 }) |stage| t.encode(null, stage, none) catch |e| {
            t.ker.compileListed() catch {};
            return e;
        };
        try t.ker.compileListed();
    }

    /// The file's tensors as the kernels take them.
    fn wrap(t: *Tower) !void {
        const gpa = t.gpa;
        const tensors = &t.file.tensors;
        const page = std.heap.pageSize();
        const mapped = t.file.maps[0];
        const map = try t.dev.bufferNoCopy(mapped.ptr[0 .. (mapped.len + page - 1) / page * page]);
        var floats: usize = 0;
        for (tensors.values()) |ten| floats += if (ten.n_dims == 1) @as(usize, @intCast(ten.elems())) else 0;
        t.params = try t.dev.buffer(floats * 4);
        const params = t.params.as(f32);
        var at: usize = 0;
        // A still image is both frames of the patch embedding's two-frame convolution: its two kernels add up to
        // one weight, a row an output, a patch's pixels by colour, row and column.
        const stem = "v.patch_embd.weight";
        const k = 3 * t.patch * t.patch;
        const kernel = try gpa.alloc(f32, 2 * t.dim * k);
        defer gpa.free(kernel);
        for (tensors.keys(), tensors.values()) |name, ten| {
            const n: usize = @intCast(ten.elems());
            if (ten.n_dims == 1) {
                try quants.dequantize(ten.ty, ten.data, params[at..][0..n]);
                try t.param_at.put(gpa, name, at * 4);
                at += n;
            } else if (std.mem.eql(u8, name, "v.position_embd.weight")) {
                t.table = try gpa.alloc(f32, n);
                try quants.dequantize(ten.ty, ten.data, t.table);
            } else if (std.mem.startsWith(u8, name, stem)) {
                if (n != t.dim * k) return error.UnsupportedTower;
                try quants.dequantize(ten.ty, ten.data, kernel[@intFromBool(name.len > stem.len) * n ..][0..n]);
            } else if (ten.ty == .f16) {
                try t.weights.put(gpa, name, .{ .buf = map, .off = @intCast(ten.offset), .k = @intCast(ten.dims[0]), .n = n / @as(usize, @intCast(ten.dims[0])) });
            } else {
                const halfs = try t.dev.buffer(n * 2);
                const cmds = t.dev.commands();
                const encoded = cmds.launch(try t.ker.dequantHalf(ten.ty, n), &.{ .{ .buf = .{ map, @intCast(ten.offset) } }, .of(halfs) });
                cmds.commit();
                try encoded;
                try cmds.wait();
                try t.weights.put(gpa, name, .{ .buf = halfs, .off = 0, .k = @intCast(ten.dims[0]), .n = n / @as(usize, @intCast(ten.dims[0])) });
            }
        }
        const sum = try t.dev.buffer(t.dim * k * 2);
        for (sum.as(f16), kernel[0 .. t.dim * k], kernel[t.dim * k ..]) |*to, a, b| to.* = @floatCast(a + b);
        try t.weights.put(gpa, stem, .{ .buf = sum, .off = 0, .k = k, .n = t.dim });
    }

    /// The fewest rows a picture becomes in this tower.
    pub fn leastRows(t: *const Tower) usize {
        return minRows(t.patch);
    }

    /// The rows `embed` makes of the picture in `bytes`, from the size its file declares: nothing is decoded.
    pub fn rowsOf(t: *const Tower, bytes: []const u8) !usize {
        return declaredRows(bytes, t.patch);
    }

    /// The image in `bytes`, of any format ImageIO reads, as the trunk's rows, which are `a`'s.
    pub fn embed(t: *Tower, a: std.mem.Allocator, bytes: []const u8) !Rows {
        const clock = os.nowNs();
        const image = try decode(bytes);
        // The file's pixels, up to 256 MiB, go before the GPU starts.
        const sized = fitted(image, 2 * t.patch);
        scratch.free(image.px);
        const shown = try upright(try sized);
        defer scratch.free(shown.px);
        const rows = try t.run(a, shown);
        std.debug.print("image: {d} x {d}, {d} tokens in {d:.0} ms\n", .{ image.w, image.h, rows.gh * rows.gw, os.msSince(clock) });
        return rows;
    }

    /// `image`, upright and of a size `fit` gives.
    fn run(t: *Tower, a: std.mem.Allocator, image: Pixels) !Rows {
        // The grid in patches.
        const gh = image.h / t.patch;
        const gw = image.w / t.patch;
        const n = gh * gw;
        const x = try t.dev.buffer(n * t.dim * 4);
        defer x.deinit();
        const h = try t.dev.buffer(n * t.dim * 2);
        defer h.deinit();
        const qkv = try t.dev.buffer(n * 3 * t.dim * 2);
        defer qkv.deinit();
        const heads = try t.dev.buffer((n * 3 * t.dim + attn_keys * t.dim / t.heads) * 2);
        defer heads.deinit();
        const hidden = try t.dev.buffer(n * @max((try t.weight("v.blk.0.", "ffn_up")).n, t.dim) * 2);
        defer hidden.deinit();

        var prep = Prep{ .image = image, .gw = gw, .gh = gh, .patch = t.patch, .dim = t.dim, .table = t.table, .side = t.side, .patches = h.as(f16), .positions = x.as(f32) };
        os.parallelFor(gh / 2, &prep, Prep.blocks);

        const pool = metal.Pool.open();
        defer pool.close();
        t.ctl.as(model.Ctl)[0].n = @intCast(n / 4);
        const work = Work{ .x = x, .h = h, .qkv = qkv, .heads = heads, .hidden = hidden, .grid = .{ .rows = @intCast(n), .gw = @intCast(gw) } };
        // The patch embedding, each block and the merger are a command buffer each: a large image's attention
        // takes its time. An encoder must end, whatever became of its dispatches.
        for (0..t.blocks + 2) |stage| {
            const cmds = t.dev.commands();
            const encoded = t.encode(cmds, stage, work);
            cmds.commit();
            try encoded;
            try cmds.wait();
        }
        return .{ .gh = @intCast(gh / 2), .gw = @intCast(gw / 2), .rows = try a.dupe(f32, x.as(f32)[0 .. n / 4 * t.out]) };
    }

    /// Stage 0: the patch embedding, onto the positions. The last: the merger. Between them, the blocks. No `cmds`:
    /// the stage only asks for its kernels.
    fn encode(t: *const Tower, cmds: ?metal.Commands, stage: usize, w: Work) !void {
        if (stage == 0) return t.linear(cmds, "v.", "patch_embd", w.h, w.x, .bias_add, false, 4);
        if (stage > t.blocks) {
            // Four patches' rows in a line are one row of four times the width.
            try t.norm(cmds, "v.", "post_ln", w);
            try t.linear(cmds, "", "mm.0", w.h, w.hidden, .gelu_erf, true, 1);
            return t.linear(cmds, "", "mm.2", w.hidden, w.x, .bias, false, 1);
        }
        var name: [16]u8 = undefined;
        const block = try std.fmt.bufPrint(&name, "v.blk.{d}.", .{stage - 1});
        const head = [_]kernels.Macro{ .{ .name = "HEADS", .value = @intCast(t.heads) }, .{ .name = "HD", .value = @intCast(t.dim / t.heads) } };
        try t.norm(cmds, block, "ln1", w);
        try t.linear(cmds, block, "attn_qkv", w.h, w.qkv, .bias, true, 4);
        const grid: metal.Arg = .{ .bytes = std.mem.asBytes(&w.grid) };
        const rope = try t.ker.get("vis_rope", &head);
        if (cmds) |c| try c.launch(kernels.Launch{ .pipeline = rope, .groups = .{ (3 * t.dim / 2 + 63) / 64, w.grid.rows, 1 }, .group = .{ 64, 1, 1 } }, &.{ .of(w.qkv), .of(w.heads), grid });
        const attn = try t.ker.get("vis_attn", &(head ++ [_]kernels.Macro{ .{ .name = "TM", .value = attn_rows }, .{ .name = "TN", .value = attn_keys }, .{ .name = "SGS", .value = attn_simdgroups } }));
        if (cmds) |c| try c.launch(kernels.Launch{ .pipeline = attn, .groups = .{ t.heads, (w.grid.rows + attn_rows - 1) / attn_rows, 1 }, .group = .{ 32 * attn_simdgroups, 1, 1 } }, &.{ .of(w.heads), .of(w.h), grid });
        try t.linear(cmds, block, "attn_out", w.h, w.x, .bias_add, false, 4);
        try t.norm(cmds, block, "ln2", w);
        try t.linear(cmds, block, "ffn_up", w.h, w.hidden, .gelu, true, 4);
        try t.linear(cmds, block, "ffn_down", w.hidden, w.x, .bias_add, false, 4);
    }

    fn weight(t: *const Tower, block: []const u8, leaf: []const u8) !Weight {
        var buf: [48]u8 = undefined;
        return t.weights.get(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ block, leaf })) orelse error.MissingTensor;
    }

    /// The 1-D tensor `block``leaf`.
    fn param(t: *const Tower, block: []const u8, leaf: []const u8) !metal.Arg {
        var buf: [48]u8 = undefined;
        return .{ .buf = .{ t.params, t.param_at.get(try std.fmt.bufPrint(&buf, "{s}{s}", .{ block, leaf })) orelse return error.MissingTensor } };
    }

    /// out = act(in w^T + b) for the linear `block``leaf`, `per` rows a token (kernels/gemm.metal).
    fn linear(t: *const Tower, cmds: ?metal.Commands, block: []const u8, comptime leaf: []const u8, in: Buf, out: Buf, act: kernels.Act, half_out: bool, per: usize) !void {
        const w = try t.weight(block, leaf);
        var l = try t.ker.gemm(w.k, w.n, act, 1, 0, half_out, per, 0);
        l.groups[1] = std.math.divCeil(usize, t.ctl.as(model.Ctl)[0].n * per, kernels.gemmRows(w.k)) catch unreachable;
        if (cmds) |c| try c.launch(l, &.{ .of(in), .{ .buf = .{ w.buf, w.off } }, .of(out), try t.param(block, leaf ++ ".bias"), .of(t.ctl) });
    }

    /// h = the layer norm `block``leaf` of the streams, as halfs (kernels/vis_norm.metal).
    fn norm(t: *const Tower, cmds: ?metal.Commands, block: []const u8, comptime leaf: []const u8, w: Work) !void {
        const p = try t.ker.get("vis_norm", &.{.{ .name = "DIM", .value = @intCast(t.dim) }});
        if (cmds) |c| try c.launch(kernels.Launch{ .pipeline = p, .groups = .{ w.grid.rows, 1, 1 }, .group = .{ t.dim / 4, 1, 1 } }, &.{ .of(w.x), try t.param(block, leaf ++ ".weight"), try t.param(block, leaf ++ ".bias"), .of(w.h) });
    }
};

/// Qwen4-35B-A3B's tower: its width, heads, a patch's side in pixels, its MLPs' hidden rows, and the side of its grid of
/// learned positions.
const tower_dim = 1152;
const tower_heads = 16;
const tower_patch = 16;
const tower_hidden = 4304;
const tower_side = 48;
comptime {
    // `Tower.run`'s buffers are made by the width: a patch's pixels go into a row of it, and the attention's multiply
    // (kernels/vis_attn.metal) makes columns in eights.
    if (3 * tower_patch * tower_patch > tower_dim or tower_dim % tower_heads != 0 or tower_dim / tower_heads % 8 != 0) @compileError("the tower's buffers do not hold its patches");
}

const Shape = struct { blocks: usize, dim: usize, heads: usize, patch: usize, side: usize };

/// The tower in `file`, for a trunk `width` wide, where it is one that this code runs. Qwen's other models have
/// mmproj files much like it: Qwen3-VL's tower feeds the trunk's first layers too (`deepstack`), which would be left out.
fn shapeOf(file: *const gguf.File, width: usize) !Shape {
    const p = "clip.vision.";
    const mean = file.getArray(p ++ "image_mean") orelse return error.UnsupportedTower;
    const scale = file.getArray(p ++ "image_std") orelse return error.UnsupportedTower;
    // What the tower's code assumes: Qwen's merger over 2 x 2 patches, and pixels scaled to -1..1.
    if (!std.mem.eql(u8, file.getString("clip.projector_type") orelse "", "qwen3vl_merger") or file.getInt(p ++ "spatial_merge_size") != 2 or
        file.getInt(p ++ "projection_dim") != @as(i64, @intCast(width)) or file.firstUnsupportedTensor() != null) return error.UnsupportedTower;
    for (0..3) |c| if (mean.float(c) != 0.5 or scale.float(c) != 0.5) return error.UnsupportedTower;
    for (file.tensors.keys()) |name| if (std.mem.startsWith(u8, name, "v.deepstack.")) return error.UnsupportedTower;
    var s: Shape = undefined;
    inline for (.{ "blocks", "dim", "heads", "patch" }, .{ "block_count", "embedding_length", "attention.head_count", "patch_size" }) |to, key| {
        const n = file.getInt(p ++ key) orelse return error.UnsupportedTower;
        if (n <= 0 or n > 1 << 16) return error.UnsupportedTower;
        @field(s, to) = @intCast(n);
    }
    // Every other size of a tower reaches a buffer's length or a kernel, and none of them checks its own.
    if (s.dim != tower_dim or s.heads != tower_heads or s.patch != tower_patch) return error.UnsupportedTower;
    // The merger's rows for the trunk, one of four patches, lie where the blocks' do.
    if (width > 4 * s.dim) return error.UnsupportedTower;
    const table = file.tensors.get("v.position_embd.weight") orelse return error.MissingTensor;
    if (table.n_dims != 2 or table.dims[0] != s.dim or table.dims[1] != tower_side * tower_side) return error.UnsupportedTower;
    s.side = tower_side;
    // `wrap` binds the one file; the kernels take a weight's shape from here and read past one that is smaller.
    if (file.maps.len > 1) return error.UnsupportedTower;
    const stem = 3 * s.patch * s.patch;
    for ([_][]const u8{ "v.patch_embd.weight", "v.patch_embd.weight.1" }) |name| {
        const w = file.tensors.get(name) orelse return error.MissingTensor;
        // `wrap` takes one of a single dimension for a bias.
        if (w.n_dims == 1 or w.elems() != stem * s.dim) return error.UnsupportedTower;
    }
    try vector(file, "v.patch_embd.bias", s.dim);
    var buf: [48]u8 = undefined;
    for (0..s.blocks) |b| {
        for ([_][]const u8{ "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias" }) |leaf| try vector(file, try std.fmt.bufPrint(&buf, "v.blk.{d}.{s}", .{ b, leaf }), s.dim);
        for ([_][]const u8{ "attn_qkv", "attn_out", "ffn_up", "ffn_down" }, [_][2]usize{ .{ s.dim, 3 * s.dim }, .{ s.dim, s.dim }, .{ s.dim, tower_hidden }, .{ tower_hidden, s.dim } }) |leaf, want| {
            try linearShape(file, try std.fmt.bufPrint(&buf, "v.blk.{d}.{s}", .{ b, leaf }), want[0], want[1]);
        }
    }
    for ([_][]const u8{ "v.post_ln.weight", "v.post_ln.bias" }) |name| try vector(file, name, s.dim);
    try linearShape(file, "mm.0", 4 * s.dim, 4 * s.dim);
    try linearShape(file, "mm.2", 4 * s.dim, width);
    return s;
}

/// Holds the linear `name` to a weight of `n` rows, `k` wide, and as many biases.
fn linearShape(file: *const gguf.File, name: []const u8, k: usize, n: usize) !void {
    var buf: [64]u8 = undefined;
    const w = file.tensors.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{name})) orelse return error.MissingTensor;
    if (w.n_dims != 2 or w.dims[0] != k or w.dims[1] != n) return error.UnsupportedTower;
    try vector(file, try std.fmt.bufPrint(&buf, "{s}.bias", .{name}), n);
}

fn vector(file: *const gguf.File, name: []const u8, n: usize) !void {
    const v = file.tensors.get(name) orelse return error.MissingTensor;
    if (v.n_dims != 1 or v.dims[0] != n) return error.UnsupportedTower;
}

/// What the tower's first stage reads of an image: its patches' pixels, scaled to -1..1, and their learned positions.
const Prep = struct {
    image: Pixels,
    /// The grid in patches, which lie in merge order.
    gh: usize,
    gw: usize,
    patch: usize,
    dim: usize,
    table: []const f32,
    side: usize,
    patches: []f16,
    positions: []f32,

    /// A pixel's byte as the tower takes it.
    const scaled = scaled: {
        var all: [256]f16 = undefined;
        for (&all, 0..) |*to, v| to.* = @floatCast(@as(f32, @floatFromInt(v)) / 127.5 - 1);
        break :scaled all;
    };

    /// The patches of row `b` of the 2 x 2 blocks.
    fn blocks(ctx: ?*anyopaque, b: usize) callconv(.c) void {
        const p: *const Prep = @ptrCast(@alignCast(ctx));
        const k = 3 * p.patch * p.patch;
        for (2 * b * p.gw..2 * (b + 1) * p.gw) |m| {
            const row = 2 * b + m % 4 / 2;
            const col = m / 4 % (p.gw / 2) * 2 + m % 2;
            const patch = p.patches[m * k ..][0..k];
            for (0..p.patch) |y| {
                const line = std.mem.bytesAsSlice([4]u8, p.image.px)[(row * p.patch + y) * p.image.w + col * p.patch ..][0..p.patch];
                for (0..3) |c| for (patch[(c * p.patch + y) * p.patch ..][0..p.patch], line) |*to, px| {
                    to.* = scaled[px[c]];
                };
            }
            // The patch's learned position: the table's grid stretched over the image's, corner on corner.
            const top, const down = along(row, p.gh, p.side);
            const left, const right = along(col, p.gw, p.side);
            const cell = p.positions[m * p.dim ..][0..p.dim];
            @memset(cell, 0);
            for ([_]usize{ top, @min(top + 1, p.side - 1) }, [_]f32{ 1 - down, down }) |ty, wy| {
                for ([_]usize{ left, @min(left + 1, p.side - 1) }, [_]f32{ 1 - right, right }) |tx, wx| {
                    for (cell, p.table[(ty * p.side + tx) * p.dim ..][0..p.dim]) |*to, from| to.* += wy * wx * from;
                }
            }
        }
    }
};

/// Where cell `i` of `n` falls in a table `side` long whose ends meet the cells' ends: the table cell before it, and
/// how far it is on the way to the next.
fn along(i: usize, n: usize, side: usize) struct { usize, f32 } {
    if (n == 1) return .{ 0, 0 };
    const at = @as(f32, @floatFromInt(i * (side - 1))) / @as(f32, @floatFromInt(n - 1));
    return .{ @intFromFloat(at), at - @floor(at) };
}

fn declaredRows(bytes: []const u8, patch: usize) !usize {
    const source = try sourceOf(bytes);
    defer CFRelease(source);
    const size = try declaredSize(source);
    const to = try fit(size[1], size[0], 2 * patch);
    return to[0] * to[1] / (4 * patch * patch);
}

/// `image` at the size `fit` gives it.
fn fitted(image: Pixels, unit: usize) !Pixels {
    const size = try fit(image.h, image.w, unit);
    return .{ .px = try resize(image, size[1], size[0]), .w = size[1], .h = size[0], .turn = image.turn };
}

/// `image` turned upright; its pixels, `scratch`'s, are freed or given back.
fn upright(image: Pixels) !Pixels {
    if (image.turn == 1) return image;
    defer scratch.free(image.px);
    const from = std.mem.bytesAsSlice([4]u8, image.px);
    const px = try scratch.alloc(u8, image.px.len);
    const right = image.w - 1;
    const low = image.h - 1;
    // From 5 on the picture lies on its side.
    const w, const h = if (image.turn >= 5) .{ image.h, image.w } else .{ image.w, image.h };
    for (std.mem.bytesAsSlice([4]u8, px), 0..) |*to, i| {
        const x = i % w;
        const y = i / w;
        const at: [2]usize = switch (image.turn) {
            2 => .{ right - x, y },
            3 => .{ right - x, low - y },
            4 => .{ x, low - y },
            5 => .{ y, x },
            6 => .{ y, low - x },
            7 => .{ right - y, low - x },
            8 => .{ right - y, x },
            else => unreachable,
        };
        to.* = from[at[1] * image.w + at[0]];
    }
    return .{ .px = px, .w = w, .h = h };
}

/// The image over white, as wide and tall as its file has it, not turned yet. A file that is damaged or cut short is
/// refused: ImageIO draws what it can of one, and the model would take the gray, black or white rest for the picture.
fn decode(bytes: []const u8) !Pixels {
    const source = try sourceOf(bytes);
    defer CFRelease(source);
    const image = try firstImage(source);
    defer CFRelease(image);
    if (!whole(bytes)) return error.DamagedImage;
    // The image's own size too: it sets the bitmap's.
    const w, const h = try imageSize(image);
    const px = try scratch.alloc(u8, w * h * 4);
    errdefer scratch.free(px);
    const space = CGColorSpaceCreateDeviceRGB();
    defer CFRelease(space);
    // kCGImageAlphaNoneSkipLast: red, green, blue, and a byte nothing reads.
    const ctx = CGBitmapContextCreate(px.ptr, w, h, 8, w * 4, space, 5) orelse return error.UnreadableImage;
    defer CFRelease(ctx);
    const all = Rect{ .w = @floatFromInt(w), .h = @floatFromInt(h) };
    CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
    CGContextFillRect(ctx, all);
    CGContextDrawImage(ctx, all, image);
    // Known once the pixels are decoded, for a JPEG.
    if (CGImageSourceGetStatusAtIndex(source, 0) != image_complete) return error.DamagedImage;
    // Nothing is drawn of a damaged HEIC: an all-white picture is asked for its pixels, and a damaged one has none.
    if (std.mem.allEqual(u32, @alignCast(std.mem.bytesAsSlice(u32, px)), std.mem.bytesToValue(u32, px[0..4])))
        CFRelease(CGDataProviderCopyData(CGImageGetDataProvider(image)) orelse return error.DamagedImage);
    return .{ .px = px, .w = w, .h = h, .turn = orientation(source) };
}

/// The way the first image of `source` lies (`Pixels.turn`); upright where its file does not say or says nonsense.
fn orientation(source: ?*anyopaque) u8 {
    const props = CGImageSourceCopyPropertiesAtIndex(source, 0, null) orelse return 1;
    defer CFRelease(props);
    var n: i64 = 1;
    const v = CFDictionaryGetValue(props, kCGImagePropertyOrientation) orelse return 1;
    return if (CFNumberGetValue(v, cf_sint64, &n) and n >= 1 and n <= 8) @intCast(n) else 1;
}

/// PNG's checksum by the processor's own instructions (every Apple Silicon Mac's): `std.hash.Crc32` took 70 ms over a
/// screenshot of 12 MB, as long as the decoding.
fn crc32(bytes: []const u8) u32 {
    var c: u32 = 0xFFFFFFFF;
    var rest = bytes;
    while (rest.len >= 8) : (rest = rest[8..]) {
        c = asm ("crc32x %[out:w], %[in:w], %[data]"
            : [out] "=r" (-> u32),
            : [in] "r" (c),
              [data] "r" (std.mem.readInt(u64, rest[0..8], .little)),
        );
    }
    for (rest) |b| c = asm ("crc32b %[out:w], %[in:w], %[data:w]"
        : [out] "=r" (-> u32),
        : [in] "r" (c),
          [data] "r" (@as(u32, b)),
    );
    return ~c;
}

test "crc32 is PNG's" {
    var bytes: [100]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(2);
    prng.random().bytes(&bytes);
    for (0..bytes.len + 1) |n| try std.testing.expectEqual(std.hash.Crc32.hash(bytes[0..n]), crc32(bytes[0..n]));
}

/// Whether the PNG or BMP `bytes` hold all their picture, which ImageIO does not tell: every critical chunk of a PNG up
/// to its end chunk whole and with the right sum, every row of an uncompressed BMP there. True of the other formats.
fn whole(bytes: []const u8) bool {
    if (std.mem.startsWith(u8, bytes, "\x89PNG\r\n\x1a\n")) {
        var rest = bytes[8..];
        while (rest.len >= 8) {
            const len = std.mem.readInt(u32, rest[0..4], .big);
            if (std.mem.eql(u8, rest[4..8], "IEND")) return true;
            if (rest.len < @as(usize, len) + 12) return false;
            const sum = std.mem.readInt(u32, rest[8 + len ..][0..4], .big);
            // A lower-case first letter: a chunk that a reader may leave out.
            if (rest[4] & 0x20 == 0 and crc32(rest[4 .. 8 + len]) != sum) return false;
            rest = rest[12 + len ..];
        }
        return false;
    }
    if (std.mem.startsWith(u8, bytes, "BM") and bytes.len >= 34 and std.mem.readInt(u32, bytes[14..18], .little) >= 40) {
        const bits = std.mem.readInt(u16, bytes[28..30], .little);
        const packing = std.mem.readInt(u32, bytes[30..34], .little);
        // 0: none; 3: colour masks, the pixels as they are.
        if (packing != 0 and packing != 3) return true;
        const w: u64 = @abs(std.mem.readInt(i32, bytes[18..22], .little));
        const h: u64 = @abs(std.mem.readInt(i32, bytes[22..26], .little));
        const row = (w * bits + 31) / 32 * 4;
        return bytes.len >= std.mem.readInt(u32, bytes[10..14], .little) + @as(u128, row) * h;
    }
    return true;
}

/// An image source of the file `bytes`.
fn sourceOf(bytes: []const u8) !?*anyopaque {
    const data = CFDataCreate(null, bytes.ptr, @intCast(bytes.len)) orelse return error.UnreadableImage;
    defer CFRelease(data);
    return CGImageSourceCreateWithData(data, null) orelse error.UnreadableImage;
}

/// The formats a picture may come in, as ImageIO names them: the common photo and screenshot formats. ImageIO reads
/// many more (TGA, PNM, Radiance HDR, camera RAW and others); their decoders are refused before any of them reads a
/// request's bytes past its type.
const formats = [_][]const u8{ "public.png", "public.jpeg", "org.webmproject.webp", "com.compuserve.gif", "public.heic", "public.heif", "com.microsoft.bmp" };

/// Refuses `source` (a `CGImageSource`) unless it holds one of `formats`: bytes of no format ImageIO knows are
/// unreadable, those of another format unsupported.
fn checkFormat(source: ?*anyopaque) !void {
    var buf: [64]u8 = undefined;
    const kind = CGImageSourceGetType(source) orelse return error.UnreadableImage;
    if (!CFStringGetCString(kind, &buf, buf.len, cf_utf8)) return error.UnsupportedImageFormat;
    const name = std.mem.sliceTo(&buf, 0);
    for (formats) |f| if (std.mem.eql(u8, f, name)) return;
    return error.UnsupportedImageFormat;
}

/// The first image of `source` (a `CGImageSource`), the caller's to release. Its format is checked first, then the
/// size its file declares in its header, before ImageIO makes an image of it or anything is allocated.
fn firstImage(source: ?*anyopaque) !?*anyopaque {
    _ = try declaredSize(source);
    return CGImageSourceCreateImageAtIndex(source, 0, null) orelse error.UnreadableImage;
}

/// The width and height the file of `source` declares, within `checkSize`'s limits, once its format is checked.
fn declaredSize(source: ?*anyopaque) ![2]usize {
    try checkFormat(source);
    const props = CGImageSourceCopyPropertiesAtIndex(source, 0, null) orelse return error.UnreadableImage;
    defer CFRelease(props);
    const size = [2]usize{ try dimension(props, kCGImagePropertyPixelWidth), try dimension(props, kCGImagePropertyPixelHeight) };
    try checkSize(size[0], size[1]);
    return size;
}

/// The width and height of `image` (a `CGImage`), within `checkSize`'s limits.
fn imageSize(image: ?*anyopaque) ![2]usize {
    const size = [2]usize{ CGImageGetWidth(image), CGImageGetHeight(image) };
    try checkSize(size[0], size[1]);
    return size;
}

/// One side of the image the header properties `props` describe; none, or not a positive whole number: unreadable.
fn dimension(props: ?*anyopaque, key: ?*const anyopaque) !usize {
    var n: i64 = 0;
    const v = CFDictionaryGetValue(props, key) orelse return error.UnreadableImage;
    if (!CFNumberGetValue(v, cf_sint64, &n) or n <= 0) return error.UnreadableImage;
    return @intCast(n);
}

/// A `w` x `h` picture is decoded only within `max_side` and `max_decoded`.
fn checkSize(w: usize, h: usize) !void {
    if (w == 0 or h == 0) return error.UnreadableImage;
    if (w > max_side or h > max_side or w * h > max_decoded) return error.ImageTooLarge;
}

/// The fewest rows any picture becomes for a tower of `patch`-pixel patches: `fit` brings it to at least
/// `min_pixels`, and each row is a 2 x 2 block of patches.
pub fn minRows(patch: usize) usize {
    return min_pixels / (4 * patch * patch);
}

/// The height and width an `h` x `w` image is resized to: multiples of `unit` near its own, scaled together to
/// within the pixel bounds (the processor's `smart_resize`).
fn fit(h: usize, w: usize, unit: usize) ![2]usize {
    if (@max(h, w) > max_ratio * @min(h, w)) return error.ImageTooThin;
    const u: f64 = @floatFromInt(unit);
    const fh: f64 = @floatFromInt(h);
    const fw: f64 = @floatFromInt(w);
    var th = @max(u, nearest(fh / u) * u);
    var tw = @max(u, nearest(fw / u) * u);
    if (th * tw > max_pixels) {
        const beta = @sqrt(fh * fw / max_pixels);
        th = @max(u, @floor(fh / beta / u) * u);
        tw = @max(u, @floor(fw / beta / u) * u);
    } else if (th * tw < min_pixels) {
        const beta = @sqrt(min_pixels / (fh * fw));
        th = @ceil(fh * beta / u) * u;
        tw = @ceil(fw * beta / u) * u;
    }
    return .{ @intFromFloat(th), @intFromFloat(tw) };
}

/// Python's `round`: a half goes to the even neighbour.
fn nearest(x: f64) f64 {
    const down = @floor(x);
    return if (x - down == 0.5) down + @mod(down, 2) else @round(x);
}

/// One axis of Pillow's resize: each output pixel's first input pixel and its taps' weights in 22-bit fixed point,
/// `per` to a pixel (those past the input's end are 0). Shrinking, the bicubic kernel widens with the scale.
const Taps = struct {
    first: []usize,
    weights: []i32,
    per: usize,

    fn init(in: usize, out: usize) !Taps {
        const scale = @as(f64, @floatFromInt(in)) / @as(f64, @floatFromInt(out));
        const wide = @max(scale, 1);
        const reach = 2 * wide;
        const per: usize = @intFromFloat(@ceil(reach) * 2 + 1);
        const first = try scratch.alloc(usize, out);
        const weights = try scratch.alloc(i32, out * per);
        const taps = try scratch.alloc(f64, per);
        defer scratch.free(taps);
        @memset(weights, 0);
        for (first, 0..) |*f, o| {
            const center = (@as(f64, @floatFromInt(o)) + 0.5) * scale;
            const lo: usize = @intFromFloat(@max(0, center - reach + 0.5));
            const hi = @min(in, @as(usize, @intFromFloat(center + reach + 0.5)));
            var total: f64 = 0;
            for (taps[0 .. hi - lo], lo..) |*tap, i| {
                const d = @abs((@as(f64, @floatFromInt(i)) + 0.5 - center) / wide);
                tap.* = if (d < 1) (1.5 * d - 2.5) * d * d + 1 else if (d < 2) ((-0.5 * d + 2.5) * d - 4) * d + 2 else 0;
                total += tap.*;
            }
            for (weights[o * per ..][0 .. hi - lo], taps[0 .. hi - lo]) |*w, tap| w.* = @intFromFloat(@round(tap / total * (1 << 22)));
            f.* = lo;
        }
        return .{ .first = first, .weights = weights, .per = per };
    }

    fn deinit(t: Taps) void {
        scratch.free(t.first);
        scratch.free(t.weights);
    }
};

/// Whether `image` as it lies takes its passes down, then across. Pillow does since 13.0 where the height loses more
/// than twice the pixels the width does; before, it always went across first. Each pass rounds, so the other order
/// gives other bytes, and a few of the tower's rows then point elsewhere. The processor resizes a picture turned
/// upright: the sides of one that lies on its side trade places here.
fn downFirst(image: Pixels, w: usize, h: usize) bool {
    const side = image.turn >= 5;
    const less_w = @as(i64, @intCast(image.w)) - @as(i64, @intCast(w));
    const less_h = @as(i64, @intCast(image.h)) - @as(i64, @intCast(h));
    const high, const wide = if (side) .{ less_w, less_h } else .{ less_h, less_w };
    return (high > 0 and high > 2 * wide) != side;
}

/// `image` at `w` x `h` as Pillow's bicubic `resize` makes it: a pass a side, in its order (`downFirst`), each rounded
/// to bytes. The rows of a pass are made side by side.
fn resize(image: Pixels, w: usize, h: usize) ![]u8 {
    const across = try Taps.init(image.w, w);
    defer across.deinit();
    const down = try Taps.init(image.h, h);
    defer down.deinit();
    // A side that keeps its length is left as it is.
    if (w == image.w and h == image.h) return scratch.dupe(u8, image.px);
    const out = try scratch.alloc(u8, h * w * 4);
    errdefer scratch.free(out);
    if (h == image.h) {
        Pass.run(across, image.px, out, image.w, w, h, Pass.wide);
    } else if (w == image.w) {
        Pass.run(down, image.px, out, image.h, w, h, Pass.high);
    } else if (downFirst(image, w, h)) {
        const mid = try scratch.alloc(u8, h * image.w * 4);
        defer scratch.free(mid);
        Pass.run(down, image.px, mid, image.h, image.w, h, Pass.high);
        Pass.run(across, mid, out, image.w, w, h, Pass.wide);
    } else {
        const mid = try scratch.alloc(u8, image.h * w * 4);
        defer scratch.free(mid);
        Pass.run(across, image.px, mid, image.w, w, image.h, Pass.wide);
        Pass.run(down, mid, out, image.h, w, h, Pass.high);
    }
    return out;
}

/// One pass of `resize` over `rows` rows of `w` pixels each: `in` is the length of the side that changes, before.
const Pass = struct {
    taps: Taps,
    from: []const u8,
    to: []u8,
    in: usize,
    w: usize,

    fn run(taps: Taps, from: []const u8, to: []u8, in: usize, w: usize, rows: usize, row: *const fn (?*anyopaque, usize) callconv(.c) void) void {
        var pass = Pass{ .taps = taps, .from = from, .to = to, .in = in, .w = w };
        os.parallelFor(rows, &pass, row);
    }

    /// Row `y` across: a pixel is its taps' sum over the pixels of its own row. A sum holds in 32 bits, as in Pillow:
    /// the weights add up to 1 << 22, their sizes to less than twice that.
    fn wide(ctx: ?*anyopaque, y: usize) callconv(.c) void {
        const p: *const Pass = @ptrCast(@alignCast(ctx));
        const from = std.mem.bytesAsSlice([4]u8, p.from)[y * p.in ..][0..p.in];
        for (std.mem.bytesAsSlice([4]u8, p.to)[y * p.w ..][0..p.w], p.taps.first, 0..) |*to, first, x| {
            var sum: @Vector(4, i32) = @splat(1 << 21);
            const n = @min(p.taps.per, p.in - first);
            for (from[first..][0..n], p.taps.weights[x * p.taps.per ..][0..n]) |px, weight| sum += @as(@Vector(4, i32), @as(@Vector(4, u8), px)) * @as(@Vector(4, i32), @splat(weight));
            to.* = @as(@Vector(4, u8), @intCast(std.math.clamp(sum >> @splat(22), @as(@Vector(4, i32), @splat(0)), @as(@Vector(4, i32), @splat(255)))));
        }
    }

    /// Row `y` down: the taps' sum over whole rows, some bytes of them at a time.
    fn high(ctx: ?*anyopaque, y: usize) callconv(.c) void {
        const p: *const Pass = @ptrCast(@alignCast(ctx));
        const row = p.w * 4;
        const first = p.taps.first[y];
        const n = @min(p.taps.per, p.in - first);
        var at: usize = 0;
        while (at < row) {
            var sums: [256]i32 = @splat(1 << 21);
            const some = @min(sums.len, row - at);
            for (p.taps.weights[y * p.taps.per ..][0..n], first..) |weight, i| {
                for (sums[0..some], p.from[i * row + at ..][0..some]) |*sum, b| sum.* += @as(i32, b) * weight;
            }
            for (p.to[y * row + at ..][0..some], sums[0..some]) |*to, sum| to.* = @intCast(std.math.clamp(sum >> 22, 0, 255));
            at += some;
        }
    }
};

/// A PNG of `w` x `h` gray pixels of `depth` bits whose zlib stream is `z`.
fn testPng(a: std.mem.Allocator, w: u32, h: u32, depth: u8, z: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    ihdr[8..13].* = .{ depth, 0, 0, 0, 0 };
    for ([_]struct { []const u8, []const u8 }{ .{ "IHDR", &ihdr }, .{ "IDAT", z }, .{ "IEND", "" } }) |c| try out.appendSlice(a, try pngChunk(a, c[0], c[1]));
    return out.items;
}

fn pngChunk(a: std.mem.Allocator, kind: []const u8, data: []const u8) ![]u8 {
    var n: [4]u8 = undefined;
    std.mem.writeInt(u32, &n, @intCast(data.len), .big);
    var crc = std.hash.Crc32.init();
    crc.update(kind);
    crc.update(data);
    var sum: [4]u8 = undefined;
    std.mem.writeInt(u32, &sum, crc.final(), .big);
    return std.mem.concat(a, u8, &.{ &n, kind, data, &sum });
}

/// `raw` as a zlib stream of one stored block.
fn zlibStored(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    var z: std.ArrayList(u8) = .empty;
    try z.appendSlice(a, &.{ 0x78, 0x01, 0x01 });
    var len: [4]u8 = undefined;
    std.mem.writeInt(u16, len[0..2], @intCast(raw.len), .little);
    std.mem.writeInt(u16, len[2..4], ~@as(u16, @intCast(raw.len)), .little);
    try z.appendSlice(a, &len);
    try z.appendSlice(a, raw);
    var adler: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler, std.hash.Adler32.hash(raw), .big);
    try z.appendSlice(a, &adler);
    return z.items;
}

/// `n` zero bytes as a zlib stream: one fixed-Huffman block, a literal 0 then copies of 258 bytes a distance of 1
/// back (13 bits each), about 160 times smaller than the data.
fn zlibZeros(a: std.mem.Allocator, n: usize) ![]u8 {
    const Bits = struct {
        out: std.ArrayList(u8) = .empty,
        acc: u64 = 0,
        held: u6 = 0,
        fn put(b: *@This(), al: std.mem.Allocator, value: u64, count: u6) !void {
            b.acc |= value << b.held;
            b.held += count;
            while (b.held >= 8) {
                try b.out.append(al, @truncate(b.acc));
                b.acc >>= 8;
                b.held -= 8;
            }
        }
        /// A Huffman code goes most significant bit first.
        fn code(b: *@This(), al: std.mem.Allocator, value: u64, count: u6) !void {
            var r: u64 = 0;
            for (0..count) |i| r |= (value >> @intCast(i) & 1) << @intCast(count - 1 - i);
            try b.put(al, r, count);
        }
    };
    var b = Bits{};
    try b.out.appendSlice(a, &.{ 0x78, 0x01 });
    try b.put(a, 0b011, 3); // the last block, fixed Huffman
    try b.code(a, 0x30, 8); // literal 0
    var left = n - 1;
    while (left >= 258) : (left -= 258) {
        try b.code(a, 0xC5, 8); // length 258 (symbol 285)
        try b.code(a, 0, 5); // distance 1
    }
    for (0..left) |_| try b.code(a, 0x30, 8);
    try b.code(a, 0, 7); // end of block
    try b.put(a, 0, 7); // to a byte's end
    var adler: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler, @intCast((n % 65521) << 16 | 1), .big);
    try b.out.appendSlice(a, &adler);
    return b.out.items;
}

test "a picture is turned upright as its file says" {
    // 3 wide, 2 high, a pixel's red its number:  0 1 2 / 3 4 5
    const want = [_]struct { w: usize, px: [6]u8 }{
        .{ .w = 3, .px = .{ 0, 1, 2, 3, 4, 5 } }, .{ .w = 3, .px = .{ 2, 1, 0, 5, 4, 3 } },
        .{ .w = 3, .px = .{ 5, 4, 3, 2, 1, 0 } }, .{ .w = 3, .px = .{ 3, 4, 5, 0, 1, 2 } },
        .{ .w = 2, .px = .{ 0, 3, 1, 4, 2, 5 } }, .{ .w = 2, .px = .{ 3, 0, 4, 1, 5, 2 } },
        .{ .w = 2, .px = .{ 5, 2, 4, 1, 3, 0 } }, .{ .w = 2, .px = .{ 2, 5, 1, 4, 0, 3 } },
    };
    for (want, 1..) |w, turn| {
        const px = try scratch.alloc(u8, 24);
        for (0..6) |i| px[i * 4 ..][0..4].* = .{ @intCast(i), 0, 0, 0 };
        const got = try upright(.{ .px = px, .w = 3, .h = 2, .turn = @intCast(turn) });
        defer scratch.free(got.px);
        try std.testing.expectEqual(w.w, got.w);
        try std.testing.expectEqual(6 / w.w, got.h);
        for (w.px, 0..) |red, i| try std.testing.expectEqual(red, got.px[i * 4]);
    }
    // The file's word for it: a PNG's eXIf chunk, a big-endian TIFF header and one entry, 0x0112, a short.
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const png = try testPng(a, 2, 1, 8, try zlibStored(a, &.{ 0, 10, 200 }));
    for ([_]u8{ 1, 6, 8, 9 }) |turn| {
        const exif = [_]u8{ 'M', 'M', 0, 42, 0, 0, 0, 8, 0, 1, 1, 0x12, 0, 3, 0, 0, 0, 1, 0, turn, 0, 0, 0, 0, 0, 0 };
        const head = 8 + 25;
        const file = try std.mem.concat(a, u8, &.{ png[0..head], try pngChunk(a, "eXIf", &exif), png[head..] });
        const got = try decode(file);
        defer scratch.free(got.px);
        try std.testing.expectEqual(if (turn == 9) 1 else turn, got.turn);
    }
}

test "a picture that is damaged or cut short is refused, not shown in part" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var raw: [64 * 65]u8 = undefined;
    for (&raw, 0..) |*b, i| b.* = if (i % 65 == 0) 0 else @truncate(i * 31);
    const png = try testPng(a, 64, 64, 8, try zlibStored(a, &raw));
    scratch.free((try decode(png)).px);
    // Cut in its pixels, before its end chunk, and one byte of the pixels another.
    for ([_]usize{ png.len / 2, png.len - 12 }) |n| try std.testing.expectError(error.DamagedImage, decode(png[0..n]));
    // Without the end chunk's sum it is all there.
    scratch.free((try decode(png[0 .. png.len - 4])).px);
    const bad = try a.dupe(u8, png);
    bad[png.len / 2] ^= 1;
    try std.testing.expectError(error.DamagedImage, decode(bad));
    // The files ImageIO writes of the same pixels, and those cut.
    const source = try sourceOf(png);
    defer CFRelease(source);
    const image = try firstImage(source);
    defer CFRelease(image);
    for ([_][*:0]const u8{ "public.jpeg", "com.compuserve.gif", "com.microsoft.bmp", "public.heic" }) |kind| {
        const file = try testFile(a, image, kind) orelse continue;
        scratch.free((try decode(file)).px);
        for ([_]usize{ file.len * 6 / 10, file.len * 9 / 10 }) |n| {
            if (decode(file[0..n])) |shown| {
                scratch.free(shown.px);
                std.debug.print("{s} cut to {d} of {d} bytes was taken\n", .{ kind, n, file.len });
                return error.TestUnexpectedResult;
            } else |e| try std.testing.expect(e == error.DamagedImage or e == error.UnreadableImage);
        }
    }
    // White pictures, which a damaged HEIC looks like once drawn, are taken.
    const white = try testPng(a, 64, 64, 8, try zlibStored(a, &@as([64 * 65]u8, white: {
        @setEvalBranchQuota(10_000);
        var px: [64 * 65]u8 = @splat(255);
        for (0..64) |y| px[y * 65] = 0;
        break :white px;
    })));
    scratch.free((try decode(white)).px);
}

/// `image` as a file of the type `kind`; null: this system writes none.
fn testFile(a: std.mem.Allocator, image: ?*anyopaque, kind: [*:0]const u8) !?[]u8 {
    const c = struct {
        extern "c" fn CFStringCreateWithCString(allocator: ?*anyopaque, text: [*:0]const u8, encoding: u32) ?*anyopaque;
        extern "c" fn CFDataCreateMutable(allocator: ?*anyopaque, capacity: isize) ?*anyopaque;
        extern "c" fn CFDataGetBytePtr(data: ?*anyopaque) [*]const u8;
        extern "c" fn CFDataGetLength(data: ?*anyopaque) isize;
        extern "c" fn CGImageDestinationCreateWithData(data: ?*anyopaque, kind: ?*anyopaque, count: usize, options: ?*anyopaque) ?*anyopaque;
        extern "c" fn CGImageDestinationAddImage(to: ?*anyopaque, image: ?*anyopaque, props: ?*anyopaque) void;
        extern "c" fn CGImageDestinationFinalize(to: ?*anyopaque) bool;
    };
    const name = c.CFStringCreateWithCString(null, kind, cf_utf8);
    defer CFRelease(name);
    const data = c.CFDataCreateMutable(null, 0);
    defer CFRelease(data);
    const to = c.CGImageDestinationCreateWithData(data, name, 1, null) orelse return null;
    defer CFRelease(to);
    c.CGImageDestinationAddImage(to, image, null);
    if (!c.CGImageDestinationFinalize(to)) return null;
    return try a.dupe(u8, c.CFDataGetBytePtr(data)[0..@intCast(c.CFDataGetLength(data))]);
}

test "a picture is decoded only within the declared-size limits, and a small one still is" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // A 2 x 2 picture decodes; so does one of zeros through the copy stream.
    const small = try decode(try testPng(a, 2, 2, 8, try zlibStored(a, &.{ 0, 10, 20, 0, 30, 40 })));
    defer scratch.free(small.px);
    try std.testing.expectEqual(@as(usize, 2), small.w);
    try std.testing.expectEqual(@as(usize, 20), small.px[4]);
    const zeros = try decode(try testPng(a, 300, 200, 8, try zlibZeros(a, 200 * 301)));
    defer scratch.free(zeros.px);
    try std.testing.expectEqual(@as(usize, 0), zeros.px[4 * 301]);
    // About 8 MB that are a whole valid 100,000 x 100,000 picture (1 bit a pixel; 40 GB as the bitmap decode draws
    // into): refused from the header, before ImageIO makes an image or anything is allocated for it.
    const bomb = try testPng(a, 100_000, 100_000, 1, try zlibZeros(a, 100_000 * 12_501));
    const clock = os.nowNs();
    try std.testing.expectError(error.ImageTooLarge, decode(bomb));
    try std.testing.expect(os.msSince(clock) < 100);
    // Past one side, and past the pixels in all.
    const wide = try testPng(a, 16_385, 1, 8, try zlibZeros(a, 16_386));
    const many = try testPng(a, 8192, 8193, 1, try zlibZeros(a, 8193 * 1025));
    try std.testing.expectError(error.ImageTooLarge, decode(wide));
    try std.testing.expectError(error.ImageTooLarge, decode(many));
    // Each check on its own, so that either one refuses these without the other: no image is made of a file whose
    // header declares too many pixels, and an image of too many is refused by its own size.
    for ([_][]const u8{ bomb, wide, many }) |png| {
        const source = try sourceOf(png);
        defer CFRelease(source);
        try std.testing.expectError(error.ImageTooLarge, firstImage(source));
    }
    for ([_][]const u8{ wide, many }) |png| {
        const source = try sourceOf(png);
        defer CFRelease(source);
        const image = CGImageSourceCreateImageAtIndex(source, 0, null) orelse return error.UnreadableImage;
        defer CFRelease(image);
        try std.testing.expectError(error.ImageTooLarge, imageSize(image));
    }
    const fine = try sourceOf(try testPng(a, 8192, 8192, 1, try zlibZeros(a, 8192 * 1025)));
    defer CFRelease(fine);
    const fine_image = try firstImage(fine);
    defer CFRelease(fine_image);
    try std.testing.expectEqual([2]usize{ 8192, 8192 }, try imageSize(fine_image));
    // The limits themselves.
    try checkSize(max_side, max_decoded / max_side);
    try checkSize(8192, 8192);
    try std.testing.expectError(error.ImageTooLarge, checkSize(max_side + 1, 1));
    try std.testing.expectError(error.ImageTooLarge, checkSize(1, max_side + 1));
    try std.testing.expectError(error.ImageTooLarge, checkSize(8193, 8192));
    try std.testing.expectError(error.UnreadableImage, checkSize(0, 5));
}

test "a picture's format is one of the common ones, checked before its header is read" {
    // ImageIO reads all of these; only the BMP is let through. Each is a whole 2 x 2 picture (the Radiance one 1 x 1).
    var bmp: [54 + 16]u8 = @splat(0);
    bmp[0..2].* = "BM".*;
    std.mem.writeInt(u32, bmp[2..6], bmp.len, .little);
    std.mem.writeInt(u32, bmp[10..14], 54, .little);
    std.mem.writeInt(u32, bmp[14..18], 40, .little);
    std.mem.writeInt(i32, bmp[18..22], 2, .little);
    std.mem.writeInt(i32, bmp[22..26], 2, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little);
    std.mem.writeInt(u16, bmp[28..30], 24, .little);
    bmp[54] = 200;
    const shown = try decode(&bmp);
    defer scratch.free(shown.px);
    try std.testing.expectEqual(@as(usize, 2), shown.w);
    var tga: [18 + 12]u8 = @splat(0x20);
    tga[0..18].* = .{ 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 24, 0 };
    const pnm = "P6\n2 2\n255\n" ++ @as([12]u8, @splat(0x10));
    const hdr = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x80";
    for ([_][]const u8{ &tga, pnm, hdr }) |bytes| try std.testing.expectError(error.UnsupportedImageFormat, decode(bytes));
    // Bytes of no format at all, and none.
    try std.testing.expectError(error.UnreadableImage, decode("not a picture"));
    try std.testing.expectError(error.UnreadableImage, decode(""));
}

test "resize makes Pillow's bytes at every size: larger, smaller, one side, neither" {
    // The sums one at a time, in 64 bits.
    const slow = struct {
        /// Output pixel `o`'s channel: the taps' sum over the bytes `step` apart from `from`, which is input pixel 0's.
        fn at(t: Taps, o: usize, from: [*]const u8, step: usize, in: usize) u8 {
            var sum: i64 = 1 << 21;
            const first = t.first[o];
            for (t.weights[o * t.per ..][0..@min(t.per, in - first)], 0..) |w, j| sum += @as(i64, from[(first + j) * step]) * w;
            return @intCast(std.math.clamp(sum >> 22, 0, 255));
        }
    };
    var prng = std.Random.DefaultPrng.init(5);
    const sizes = [_][4]usize{ .{ 61, 47, 100, 80 }, .{ 200, 150, 64, 32 }, .{ 97, 40, 97, 64 }, .{ 40, 97, 64, 97 }, .{ 33, 20, 33, 20 }, .{ 1, 300, 32, 64 }, .{ 700, 3, 96, 32 } };
    for (sizes) |s| {
        const px = try scratch.alloc(u8, s[0] * s[1] * 4);
        defer scratch.free(px);
        // Black and white alone overshoot the most.
        for (px) |*b| b.* = if (prng.random().boolean()) 255 else 0;
        const got = try resize(.{ .px = px, .w = s[0], .h = s[1] }, s[2], s[3]);
        defer scratch.free(got);
        const across = try Taps.init(s[0], s[2]);
        defer across.deinit();
        const down = try Taps.init(s[1], s[3]);
        defer down.deinit();
        const mid = try scratch.alloc(u8, s[2] * s[1] * 4);
        defer scratch.free(mid);
        for (0..s[1]) |y| for (0..s[2]) |x| for (0..4) |c| {
            mid[(y * s[2] + x) * 4 + c] = if (s[0] == s[2]) px[(y * s[0] + x) * 4 + c] else slow.at(across, x, px.ptr + y * s[0] * 4 + c, 4, s[0]);
        };
        for (0..s[3]) |y| for (0..s[2]) |x| for (0..4) |c| {
            const want = if (s[1] == s[3]) mid[(y * s[2] + x) * 4 + c] else slow.at(down, y, mid.ptr + x * 4 + c, s[2] * 4, s[1]);
            try std.testing.expectEqual(want, got[(y * s[2] + x) * 4 + c]);
        };
    }
}

test "resize takes its passes in Pillow's order, that of the picture turned upright" {
    // The CRC-32 of what Pillow 13.0.0 makes: Image.frombytes("RGBX", (w, h), bytes), turned upright by `transpose`,
    // .resize(upright size, Image.BICUBIC).
    const cases = [_]struct { [4]usize, u8, u32 }{
        // Across first, for all that the last one's height loses exactly twice what its width does.
        .{ .{ 61, 47, 100, 80 }, 1, 0x86416AFF },
        .{ .{ 300, 40, 240, 32 }, 1, 0xEA3D740E },
        .{ .{ 170, 110, 164, 98 }, 1, 0xF9C0F9E4 },
        // Down first: more than twice; and a width that grows.
        .{ .{ 170, 110, 166, 98 }, 1, 0xC4ECFCF3 },
        .{ .{ 40, 300, 32, 240 }, 1, 0x69BD2AB7 },
        .{ .{ 40, 30, 64, 24 }, 1, 0x05C317A6 },
        // Upside down, and on its side: across is then down of the picture as it lies, but for the last one.
        .{ .{ 170, 110, 166, 98 }, 3, 0x4C739A67 },
        .{ .{ 120, 90, 64, 48 }, 3, 0x0526BF8D },
        .{ .{ 120, 90, 64, 48 }, 5, 0xB82CBC7B },
        .{ .{ 120, 90, 64, 48 }, 6, 0x6B69B40A },
        .{ .{ 120, 90, 64, 48 }, 7, 0xDC643B3D },
        .{ .{ 120, 90, 64, 48 }, 8, 0x44B66E9E },
        .{ .{ 100, 60, 96, 64 }, 6, 0x25A65779 },
    };
    for (cases) |case| {
        const s = case[0];
        const px = try scratch.alloc(u8, s[0] * s[1] * 4);
        defer scratch.free(px);
        var x: u32 = 1;
        for (px) |*b| {
            x = x *% 1664525 +% 1013904223;
            b.* = @truncate(x >> 24);
        }
        const got = try upright(.{ .px = try resize(.{ .px = px, .w = s[0], .h = s[1], .turn = case[1] }, s[2], s[3]), .w = s[2], .h = s[3], .turn = case[1] });
        defer scratch.free(got.px);
        try std.testing.expectEqual(case[2], crc32(got.px));
    }
}

test "a picture whose long side is past max_ratio times its short one is refused" {
    try std.testing.expectError(error.ImageTooThin, fit(1, max_ratio + 1, 32));
    try std.testing.expectError(error.ImageTooThin, fit(10 * max_ratio + 1, 10, 32));
    _ = try fit(1, max_ratio, 32);
}

test "a picture's rows are known from its header, as many as its pixels then make" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][2]u32{ .{ 640, 480 }, .{ 90, 61 }, .{ 2000, 1500 }, .{ 3000, 40 } }) |size| {
        const png = try testPng(a, size[0], size[1], 8, try zlibZeros(a, size[1] * (size[0] + 1)));
        const image = try decode(png);
        defer scratch.free(image.px);
        const shown = try fitted(image, 32);
        defer scratch.free(shown.px);
        try std.testing.expectEqual(shown.w * shown.h / 1024, try declaredRows(png, 16));
    }
    try std.testing.expectError(error.ImageTooThin, declaredRows(try testPng(a, 1000, 1, 8, try zlibZeros(a, 1001)), 16));
}

test "the kernels of an image compile side by side, all of them before the first image" {
    // The tower of the model, its weights by shape alone: nothing runs.
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dev = try metal.Device.init();
    var ker = kernels.Kernels{ .gpa = a, .dev = dev, .dir = "kernels" };
    const some = try dev.buffer(@sizeOf(model.Ctl));
    defer some.deinit();
    const dim = 1152;
    var t = Tower{ .gpa = a, .dev = dev, .ker = &ker, .file = undefined, .params = some, .table = undefined, .side = 48, .ctl = some, .blocks = 27, .dim = dim, .heads = 16, .patch = 16, .out = 2048 };
    for ([_]struct { []const u8, usize, usize }{
        .{ "v.patch_embd", 768, dim },      .{ "v.blk.0.attn_qkv", dim, 3 * dim }, .{ "v.blk.0.attn_out", dim, dim }, .{ "v.blk.0.ffn_up", dim, 4304 },
        .{ "v.blk.0.ffn_down", 4304, dim }, .{ "mm.0", 4 * dim, 4 * dim },         .{ "mm.2", 4 * dim, 2048 },
    }) |w| {
        try t.weights.put(a, try std.fmt.allocPrint(a, "{s}.weight", .{w[0]}), .{ .buf = some, .off = 0, .k = w[1], .n = w[2] });
        try t.param_at.put(a, try std.fmt.allocPrint(a, "{s}.bias", .{w[0]}), 0);
    }
    for ([_][]const u8{ "v.blk.0.ln1", "v.blk.0.ln2", "v.post_ln" }) |n| for ([_][]const u8{ "weight", "bias" }) |part| try t.param_at.put(a, try std.fmt.allocPrint(a, "{s}.{s}", .{ n, part }), 0);
    some.as(model.Ctl)[0].n = 64;
    try t.compile();
    // Seven linears, the norm, the rope and the attention.
    try std.testing.expectEqual(@as(usize, 10), ker.compiled);
    const none = Work{ .x = some, .h = some, .qkv = some, .heads = some, .hidden = some, .grid = .{ .rows = 256, .gw = 16 } };
    ker.list();
    for ([_]usize{ 0, 1, t.blocks + 1 }) |stage| try t.encode(null, stage, none);
    try std.testing.expectEqual(@as(usize, 0), ker.listed.count());
}

/// The directory and metadata of a tower of these sizes, every tensor as they make it, with no data.
const TestTower = struct { dim: u64 = 1152, heads: u64 = 16, patch: u64 = 16, hidden: u64 = 4304, merged: u64 = 4608, side: u64 = 48, width: u64 = 2048 };

fn testTower(of: TestTower) !gguf.File {
    var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(std.testing.allocator) };
    errdefer f.deinit();
    const m = f.arena.allocator();
    const half = try m.dupe(u8, std.mem.asBytes(&[3]f32{ 0.5, 0.5, 0.5 }));
    try f.kv.put(m, "clip.projector_type", .{ .string = "qwen3vl_merger" });
    for ([_][]const u8{ "clip.vision.image_mean", "clip.vision.image_std" }) |key| try f.kv.put(m, key, .{ .array = .{ .elem_type = .f32, .len = 3, .bytes = half } });
    const numbers = [_]struct { []const u8, u64 }{
        .{ "clip.vision.spatial_merge_size", 2 },    .{ "clip.vision.projection_dim", of.width },       .{ "clip.vision.block_count", 2 },
        .{ "clip.vision.embedding_length", of.dim }, .{ "clip.vision.attention.head_count", of.heads }, .{ "clip.vision.patch_size", of.patch },
    };
    for (numbers) |n| try f.kv.put(m, n[0], .{ .uint = n[1] });
    try f.tensors.put(m, "v.position_embd.weight", .{ .dims = .{ of.dim, of.side * of.side, 1, 1 }, .n_dims = 2, .ty = .f32, .data = &.{} });
    const linears = [_]struct { []const u8, u64, u64 }{
        .{ "v.blk.0.attn_qkv", of.dim, 3 * of.dim }, .{ "v.blk.0.attn_out", of.dim, of.dim }, .{ "v.blk.0.ffn_up", of.dim, of.hidden }, .{ "v.blk.0.ffn_down", of.hidden, of.dim },
        .{ "v.blk.1.attn_qkv", of.dim, 3 * of.dim }, .{ "v.blk.1.attn_out", of.dim, of.dim }, .{ "v.blk.1.ffn_up", of.dim, of.hidden }, .{ "v.blk.1.ffn_down", of.hidden, of.dim },
        .{ "mm.0", 4 * of.dim, of.merged },          .{ "mm.2", of.merged, of.width },
    };
    for (linears) |l| {
        try f.tensors.put(m, try std.fmt.allocPrint(m, "{s}.weight", .{l[0]}), .{ .dims = .{ l[1], l[2], 1, 1 }, .n_dims = 2, .ty = .f16, .data = &.{} });
        try f.tensors.put(m, try std.fmt.allocPrint(m, "{s}.bias", .{l[0]}), .{ .dims = .{ l[2], 1, 1, 1 }, .n_dims = 1, .ty = .f32, .data = &.{} });
    }
    for ([_][]const u8{ "v.blk.0.ln1", "v.blk.0.ln2", "v.blk.1.ln1", "v.blk.1.ln2", "v.post_ln" }) |n| for ([_][]const u8{ "weight", "bias" }) |part| {
        try f.tensors.put(m, try std.fmt.allocPrint(m, "{s}.{s}", .{ n, part }), .{ .dims = .{ of.dim, 1, 1, 1 }, .n_dims = 1, .ty = .f32, .data = &.{} });
    };
    for ([_][]const u8{ "v.patch_embd.weight", "v.patch_embd.weight.1" }) |n| try f.tensors.put(m, n, .{ .dims = .{ of.patch, of.patch, 3, of.dim }, .n_dims = 4, .ty = .f16, .data = &.{} });
    try f.tensors.put(m, "v.patch_embd.bias", .{ .dims = .{ of.dim, 1, 1, 1 }, .n_dims = 1, .ty = .f32, .data = &.{} });
    return f;
}

test "a tower of other sizes is refused, its tensors of those sizes too" {
    for ([_]TestTower{
        // Patches of more pixels than a row of the stream holds.
        .{ .dim = 64, .heads = 8, .patch = 128, .width = 256 },
        .{ .patch = 32 },
        // Rows for the trunk longer than four of the stream.
        .{ .dim = 256, .heads = 16, .patch = 8 },
        .{ .width = 8192 },
        // Sizes that no kernel was run at.
        .{ .heads = 8 },
        .{ .patch = 15 },
        .{ .hidden = 4303 },
        .{ .merged = 4607 },
        .{ .side = 1 },
    }) |of| {
        var f = try testTower(of);
        defer f.deinit();
        try std.testing.expectError(error.UnsupportedTower, shapeOf(&f, of.width));
    }
}

test "a table of positions, or a patch's weights, of one dimension is refused: the load would file it with the biases" {
    for ([_][]const u8{ "v.position_embd.weight", "v.patch_embd.weight" }) |name| {
        var f = try testTower(.{});
        defer f.deinit();
        const t = f.tensors.getPtr(name).?;
        t.dims = .{ t.elems(), 1, 1, 1 };
        t.n_dims = 1;
        try std.testing.expectError(error.UnsupportedTower, shapeOf(&f, 2048));
    }
}

test "a tower is taken only when it is one this code runs" {
    var f = try testTower(.{});
    defer f.deinit();
    const m = f.arena.allocator();
    const table = "v.position_embd.weight";
    const ten = f.tensors.get(table).?;
    try std.testing.expectEqual(Shape{ .blocks = 2, .dim = 1152, .heads = 16, .patch = 16, .side = 48 }, try shapeOf(&f, 2048));
    // Each tensor is needed, and at its size.
    for (try m.dupe([]const u8, f.tensors.keys())) |name| {
        const was = f.tensors.get(name).?;
        _ = f.tensors.orderedRemove(name);
        try std.testing.expectError(error.MissingTensor, shapeOf(&f, 2048));
        var less = was;
        less.dims[was.n_dims - 1] -= 1;
        try f.tensors.put(m, name, less);
        try std.testing.expectError(error.UnsupportedTower, shapeOf(&f, 2048));
        try f.tensors.put(m, name, was);
    }
    // Another trunk's; no blocks, no heads, no patch; heads that do not divide the width; a table that is no square.
    try std.testing.expectError(error.UnsupportedTower, shapeOf(&f, 4096));
    for ([_]struct { []const u8, u64 }{ .{ "block_count", 0 }, .{ "attention.head_count", 0 }, .{ "attention.head_count", 7 }, .{ "patch_size", 0 }, .{ "embedding_length", 1151 } }) |bad| {
        const key = try std.fmt.allocPrint(m, "clip.vision.{s}", .{bad[0]});
        const was = f.kv.get(key).?;
        try f.kv.put(m, key, .{ .uint = bad[1] });
        try std.testing.expectError(error.UnsupportedTower, shapeOf(&f, 2048));
        try f.kv.put(m, key, was);
    }
    var odd = ten;
    odd.dims[1] = 48 * 47;
    try f.tensors.put(m, table, odd);
    try std.testing.expectError(error.UnsupportedTower, shapeOf(&f, 2048));
    try f.tensors.put(m, table, ten);
    _ = try shapeOf(&f, 2048);
    try f.tensors.put(m, "v.deepstack.8.fc1.weight", ten);
    try std.testing.expectError(error.UnsupportedTower, shapeOf(&f, 2048));
}

test "the first stage's patches and positions are each patch's own, in merge order" {
    const patch = 2;
    const dim = 3;
    const side = 5;
    const gh = 6;
    const gw = 4;
    var prng = std.Random.DefaultPrng.init(9);
    var px: [gh * patch * gw * patch * 4]u8 = undefined;
    prng.random().bytes(&px);
    var table: [side * side * dim]f32 = undefined;
    for (&table) |*v| v.* = prng.random().float(f32);
    var patches: [gh * gw * 3 * patch * patch]f16 = undefined;
    var positions: [gh * gw * dim]f32 = undefined;
    var prep = Prep{ .image = .{ .px = &px, .w = gw * patch, .h = gh * patch }, .gh = gh, .gw = gw, .patch = patch, .dim = dim, .table = &table, .side = side, .patches = &patches, .positions = &positions };
    os.parallelFor(gh / 2, &prep, Prep.blocks);
    var m: usize = 0;
    for (0..gh / 2) |br| for (0..gw / 2) |bc| for (0..2) |r| for (0..2) |c| {
        const row = 2 * br + r;
        const col = 2 * bc + c;
        for (0..3) |colour| for (0..patch) |y| for (0..patch) |x| {
            const v: f32 = @floatFromInt(px[((row * patch + y) * gw * patch + col * patch + x) * 4 + colour]);
            try std.testing.expectEqual(@as(f16, @floatCast(v / 127.5 - 1)), patches[(m * 3 * patch + colour * patch + y) * patch + x]);
        };
        // Bilinear between the four cells around, the corners on the corners.
        const at = [2]f32{ @as(f32, @floatFromInt(row * (side - 1))) / (gh - 1), @as(f32, @floatFromInt(col * (side - 1))) / (gw - 1) };
        for (0..dim) |d| {
            var want: f32 = 0;
            for (0..side) |ty| for (0..side) |tx| {
                const near = @max(0, 1 - @abs(at[0] - @as(f32, @floatFromInt(ty)))) * @max(0, 1 - @abs(at[1] - @as(f32, @floatFromInt(tx))));
                want += near * table[(ty * side + tx) * dim + d];
            };
            try std.testing.expectApproxEqAbs(want, positions[m * dim + d], 1e-5);
        }
        m += 1;
    };
}

test "every picture becomes at least minRows rows" {
    try std.testing.expectEqual(@as(usize, 64), minRows(16));
    // Sizes around each branch of fit: tiny, thin (up to the 200:1 the tower takes), at the lower bound, large.
    const sides = [_]usize{ 1, 2, 7, 31, 32, 100, 255, 256, 257, 300, 1000, 1536, 2000, 8192, 16384 };
    for (sides) |h| for (sides) |w| {
        const size = fit(h, w, 32) catch continue;
        try std.testing.expect(size[0] * size[1] / 1024 >= minRows(16));
        try std.testing.expect(size[0] * size[1] <= max_pixels);
    };
}
