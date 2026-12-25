//! The bounds a model file is held to before anything of it reaches the GPU. A kernel reads and writes as far as the
//! metadata says, with no check of its own, and the shipped build divides and casts unchecked: so the metadata must be
//! in range, and every tensor the forward reads must have the shape the metadata gives it.
const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const model = @import("model.zig");

const Range = struct { key: []const u8, least: i64, most: i64 };

/// What `Hparams.read` multiplies, divides by and casts. The upper ends keep every product far inside 64 bits,
/// and the experts within the threads of a routing threadgroup.
const ranges = [_]Range{
    .{ .key = "block_count", .least = 1, .most = 1024 },
    .{ .key = "nextn_predict_layers", .least = 0, .most = 1023 },
    .{ .key = "embedding_length", .least = 1, .most = 1 << 16 },
    .{ .key = "hyper_connection.count", .least = 1, .most = 64 },
    .{ .key = "hyper_connection.low_rank", .least = 1, .most = 1 << 16 },
    .{ .key = "ssm.group_count", .least = 1, .most = 1 << 10 },
    .{ .key = "ssm.time_step_rank", .least = 1, .most = 1 << 10 },
    .{ .key = "ssm.state_size", .least = 1, .most = 1 << 10 },
    .{ .key = "ssm.conv_kernel", .least = 2, .most = 64 },
    .{ .key = "full_attention_interval", .least = 1, .most = 1024 },
    .{ .key = "attention.head_count", .least = 1, .most = 1 << 10 },
    .{ .key = "attention.head_count_kv", .least = 1, .most = 1 << 10 },
    .{ .key = "attention.key_length", .least = 1, .most = 1 << 14 },
    .{ .key = "attention.indexer.head_count", .least = 1, .most = 1 << 10 },
    .{ .key = "attention.indexer.key_length", .least = 1, .most = 1 << 14 },
    .{ .key = "attention.indexer.top_k", .least = 1, .most = 1 << 20 },
    .{ .key = "expert_count", .least = 1, .most = 1024 },
    .{ .key = "expert_used_count", .least = 1, .most = 1024 },
    .{ .key = "expert_feed_forward_length", .least = 1, .most = 1 << 16 },
    .{ .key = "expert_shared_feed_forward_length", .least = 1, .most = 1 << 16 },
    .{ .key = "ple.ngram_size", .least = 2, .most = 8 },
    .{ .key = "ple.heads_per_ngram", .least = 1, .most = 64 },
    .{ .key = "embedding_length_per_layer_input", .least = 1, .most = 1 << 16 },
    .{ .key = "ple.conv_kernel", .least = 1, .most = 64 },
    .{ .key = "ple.eos_token_id", .least = 0, .most = std.math.maxInt(u32) },
};

/// The fewest tokens a vocabulary may have: past every id that `state.Cache.warm` runs at the longest chunk.
const least_vocab = 1 << 16;
comptime {
    if (1000 + 7 * model.max_chunk_rows >= least_vocab) @compileError("the first forwards run ids past the smallest vocabulary");
}

/// Refuses metadata out of range, with a line that names the key. A key the file does not have is `Hparams.read`'s to name.
pub fn metadata(f: *const gguf.File) !void {
    const p = "qwen4exp.";
    inline for (ranges) |r| if (f.kv.get(p ++ r.key)) |v| {
        const n = v.asInt() orelse return bad(p ++ r.key);
        if (n < r.least or n > r.most) return bad(p ++ r.key);
    };
    if ((f.getInt(p ++ "nextn_predict_layers") orelse 0) >= f.getInt(p ++ "block_count") orelse std.math.maxInt(i64)) return bad(p ++ "nextn_predict_layers");
    if ((f.getInt(p ++ "expert_used_count") orelse 1) > f.getInt(p ++ "expert_count") orelse std.math.maxInt(i64)) return bad(p ++ "expert_used_count");
    if (f.getFloat(p ++ "rope.freq_base")) |theta| if (!(theta > 0 and std.math.isFinite(theta))) return bad(p ++ "rope.freq_base");
}

/// The tests refuse hundreds of files: not a line each.
fn say(comptime text: []const u8, args: anytype) void {
    if (!builtin.is_test) std.debug.print(text, args);
}

fn bad(key: []const u8) error{BadMetadata} {
    say("bad model metadata: {s} is out of range\n", .{key});
    return error.BadMetadata;
}

/// The shape of a tensor: its row length, then its rows, then the experts. Zeros past its own dimensions.
const Shape = [3]u64;
const Want = struct { leaf: []const u8, dims: Shape };

/// Refuses a file that lacks a tensor of the forward, or has one of another shape than the metadata gives it. The
/// n-gram table is not among them: `Model.load` holds it to the rows its hashes reach.
pub fn tensors(f: *const gguf.File, hp: model.Hparams) !void {
    if (hp.ple_layer >= hp.layers) return bad("qwen4exp.ple.layers");
    // The first forwards run ids of their own (`state.Cache.warm`), and an id's top bit marks a picture.
    if (hp.vocab < least_vocab or hp.vocab > 1 << 24) return bad("tokenizer.ggml.tokens");
    const streams = hp.hc * hp.dim;
    try expect(f, "", &.{
        .{ .leaf = "token_embd.weight", .dims = .{ hp.dim, hp.vocab, 0 } },
        .{ .leaf = "output_hc_norm.weight", .dims = .{ streams, 0, 0 } },
        .{ .leaf = "output_hc_down.weight", .dims = .{ streams, hp.low, 0 } },
        .{ .leaf = "output_hc_up.weight", .dims = .{ hp.low, streams, 0 } },
    });
    // Without one the token embedding is the output head.
    if (f.tensors.contains("output.weight")) try expect(f, "", &.{.{ .leaf = "output.weight", .dims = .{ hp.dim, hp.vocab, 0 } }});
    for (0..hp.layers + @intFromBool(hp.mtp)) |layer| {
        var buf: [32]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&buf, "blk.{d}.", .{layer});
        try expect(f, prefix, &.{
            .{ .leaf = "hc_attn_norm.weight", .dims = .{ streams, 0, 0 } },
            .{ .leaf = "hc_attn_down_inject.weight", .dims = .{ streams, hp.low + hp.hc, 0 } },
            .{ .leaf = "hc_attn_up.weight", .dims = .{ hp.low, streams, 0 } },
            .{ .leaf = "hc_ffn_norm.weight", .dims = .{ streams, 0, 0 } },
            .{ .leaf = "hc_ffn_down_inject.weight", .dims = .{ streams, hp.low + hp.hc, 0 } },
            .{ .leaf = "hc_ffn_up.weight", .dims = .{ hp.low, streams, 0 } },
            .{ .leaf = "ffn_gate_inp.weight", .dims = .{ hp.dim, hp.experts, 0 } },
            .{ .leaf = "ffn_gate_inp_shexp.weight", .dims = .{ hp.dim, 0, 0 } },
            .{ .leaf = "ffn_gate_shexp.weight", .dims = .{ hp.dim, hp.shared_ffn, 0 } },
            .{ .leaf = "ffn_up_shexp.weight", .dims = .{ hp.dim, hp.shared_ffn, 0 } },
            .{ .leaf = "ffn_down_shexp.weight", .dims = .{ hp.shared_ffn, hp.dim, 0 } },
            .{ .leaf = "ffn_gate_exps.weight", .dims = .{ hp.dim, hp.ffn, hp.experts } },
            .{ .leaf = "ffn_up_exps.weight", .dims = .{ hp.dim, hp.ffn, hp.experts } },
            .{ .leaf = "ffn_down_exps.weight", .dims = .{ hp.ffn, hp.dim, hp.experts } },
        });
        // The MTP head's block is an attention's.
        if (layer == hp.layers or (layer + 1) % hp.interval == 0) try expect(f, prefix, &.{
            .{ .leaf = "attn_q.weight", .dims = .{ hp.dim, hp.heads * 2 * hp.hd, 0 } },
            .{ .leaf = "attn_k.weight", .dims = .{ hp.dim, hp.kv * hp.hd, 0 } },
            .{ .leaf = "attn_v.weight", .dims = .{ hp.dim, hp.kv * hp.hd, 0 } },
            .{ .leaf = "attn_q_norm.weight", .dims = .{ hp.hd, 0, 0 } },
            .{ .leaf = "attn_k_norm.weight", .dims = .{ hp.hd, 0, 0 } },
            .{ .leaf = "attn_output.weight", .dims = .{ hp.heads * hp.hd, hp.dim, 0 } },
            .{ .leaf = "indexer.q_proj.weight", .dims = .{ hp.dim, hp.idx_heads * hp.idx_dim, 0 } },
            .{ .leaf = "indexer.k_proj.weight", .dims = .{ hp.dim, hp.idx_dim, 0 } },
            .{ .leaf = "indexer.q_norm.weight", .dims = .{ hp.idx_dim, 0, 0 } },
            .{ .leaf = "indexer.k_norm.weight", .dims = .{ hp.idx_dim, 0, 0 } },
        }) else try expect(f, prefix, &.{
            .{ .leaf = "attn_qkv_gate.weight", .dims = .{ hp.dim, 2 * (hp.nk + hp.nv) * hp.dk, 0 } },
            .{ .leaf = "ssm_beta_alpha.weight", .dims = .{ hp.dim, 2 * hp.nv, 0 } },
            .{ .leaf = "ssm_conv1d.weight", .dims = .{ hp.taps, (2 * hp.nk + hp.nv) * hp.dk, 0 } },
            .{ .leaf = "ssm_a", .dims = .{ hp.nv, 0, 0 } },
            .{ .leaf = "ssm_dt.bias", .dims = .{ hp.nv, 0, 0 } },
            .{ .leaf = "ssm_norm.weight", .dims = .{ hp.dk, 0, 0 } },
            .{ .leaf = "ssm_out.weight", .dims = .{ hp.nv * hp.dk, hp.dim, 0 } },
        });
        if (layer == hp.ple_layer) try expect(f, prefix, &.{
            .{ .leaf = "ple_key.weight", .dims = .{ hp.ple_heads * hp.ple_row, streams, 0 } },
            .{ .leaf = "ple_value.weight", .dims = .{ hp.ple_heads * hp.ple_row, hp.dim, 0 } },
            .{ .leaf = "ple_norm_key.weight", .dims = .{ streams, 0, 0 } },
            .{ .leaf = "ple_norm_query.weight", .dims = .{ streams, 0, 0 } },
            .{ .leaf = "ple_norm_conv.weight", .dims = .{ streams, 0, 0 } },
            .{ .leaf = "ple_conv1d.weight", .dims = .{ hp.ple_taps, streams, 0 } },
        });
        if (layer == hp.layers) try expect(f, prefix, &.{
            .{ .leaf = "nextn.enorm.weight", .dims = .{ hp.dim, 0, 0 } },
            .{ .leaf = "nextn.hnorm.weight", .dims = .{ streams, 0, 0 } },
            .{ .leaf = "nextn.eh_proj.weight", .dims = .{ 2 * hp.dim, hp.dim, 0 } },
            .{ .leaf = "nextn.hc_head_norm.weight", .dims = .{ streams, 0, 0 } },
            .{ .leaf = "nextn.hc_head_down.weight", .dims = .{ streams, hp.low, 0 } },
            .{ .leaf = "nextn.hc_head_up.weight", .dims = .{ hp.low, streams, 0 } },
        });
    }
    // The load takes a block's tensor by what follows "blk.<n>.", and a bank by its three names.
    for (f.tensors.keys()) |name| {
        if (!std.mem.startsWith(u8, name, "blk.")) continue;
        const dot = std.mem.indexOfScalarPos(u8, name, 4, '.') orelse return refuse(name, "is not a block's tensor");
        const leaf = name[dot + 1 ..];
        if (std.mem.endsWith(u8, leaf, "_exps.weight") and for ([_][]const u8{ "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" }) |known| {
            if (std.mem.eql(u8, leaf, known)) break false;
        } else true) return refuse(name, "is no bank this engine knows");
    }
}

fn refuse(name: []const u8, why: []const u8) error{UnsupportedModel} {
    say("unsupported model: tensor {s} {s}\n", .{ name, why });
    return error.UnsupportedModel;
}

fn expect(f: *const gguf.File, prefix: []const u8, wants: []const Want) !void {
    for (wants) |want| {
        var buf: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, want.leaf });
        const t = f.tensors.get(name) orelse {
            say("missing tensor {s}\n", .{name});
            return error.MissingTensor;
        };
        const n = std.mem.indexOfScalar(u64, &want.dims, 0) orelse want.dims.len;
        if (t.n_dims == n and std.mem.eql(u64, t.dims[0..n], want.dims[0..n])) continue;
        // `loadParams` copies a conv's kernel as plain floats, taps first: [taps, 1, channels] is the same to it.
        if (std.mem.endsWith(u8, name, "conv1d.weight") and t.n_dims == 3 and t.dims[1] == 1 and t.dims[0] == want.dims[0] and t.dims[2] == want.dims[1]) continue;
        say("unsupported model: tensor {s} is {any}, its metadata makes it {any}\n", .{ name, t.dims[0..t.n_dims], want.dims[0..n] });
        return error.UnsupportedModel;
    }
}

// ---- tests ----

/// The metadata of Qwen4-35B-A3B's pack that `ranges` and `Hparams.read` ask for.
const pack_ints = [_]struct { []const u8, u64 }{
    .{ "block_count", 41 },                   .{ "nextn_predict_layers", 1 },         .{ "embedding_length", 2048 },
    .{ "hyper_connection.count", 4 },         .{ "hyper_connection.low_rank", 256 },  .{ "ssm.group_count", 16 },
    .{ "ssm.time_step_rank", 32 },            .{ "ssm.state_size", 128 },             .{ "ssm.conv_kernel", 4 },
    .{ "full_attention_interval", 4 },        .{ "attention.head_count", 16 },        .{ "attention.head_count_kv", 2 },
    .{ "attention.key_length", 256 },         .{ "rope.dimension_count", 64 },        .{ "attention.indexer.head_count", 4 },
    .{ "attention.indexer.key_length", 128 }, .{ "attention.indexer.top_k", 2048 },   .{ "expert_count", 256 },
    .{ "expert_used_count", 8 },              .{ "expert_feed_forward_length", 512 }, .{ "expert_shared_feed_forward_length", 512 },
    .{ "ple.ngram_size", 3 },                 .{ "ple.heads_per_ngram", 8 },          .{ "embedding_length_per_layer_input", 128 },
    .{ "ple.conv_kernel", 4 },                .{ "ple.eos_token_id", 248044 },
};

/// Its tensors, as its directory lists them (not as this file would have them): of every block, of an attention's, of a
/// linear attention's, of the block with the n-gram table, of the MTP head's, and outside the blocks.
const Listed = struct { []const u8, []const u64 };
const every = [_]Listed{
    .{ "ffn_down_exps.weight", &.{ 512, 2048, 256 } }, .{ "ffn_down_shexp.weight", &.{ 512, 2048 } }, .{ "ffn_gate_exps.weight", &.{ 2048, 512, 256 } },
    .{ "ffn_gate_inp.weight", &.{ 2048, 256 } },       .{ "ffn_gate_inp_shexp.weight", &.{2048} },    .{ "ffn_gate_shexp.weight", &.{ 2048, 512 } },
    .{ "ffn_up_exps.weight", &.{ 2048, 512, 256 } },   .{ "ffn_up_shexp.weight", &.{ 2048, 512 } },   .{ "hc_attn_down_inject.weight", &.{ 8192, 260 } },
    .{ "hc_attn_norm.weight", &.{8192} },              .{ "hc_attn_up.weight", &.{ 256, 8192 } },     .{ "hc_ffn_down_inject.weight", &.{ 8192, 260 } },
    .{ "hc_ffn_norm.weight", &.{8192} },               .{ "hc_ffn_up.weight", &.{ 256, 8192 } },
};
const attention = [_]Listed{
    .{ "attn_k.weight", &.{ 2048, 512 } },         .{ "attn_k_norm.weight", &.{256} },            .{ "attn_output.weight", &.{ 4096, 2048 } },
    .{ "attn_q.weight", &.{ 2048, 8192 } },        .{ "attn_q_norm.weight", &.{256} },            .{ "attn_v.weight", &.{ 2048, 512 } },
    .{ "indexer.k_norm.weight", &.{128} },         .{ "indexer.k_proj.weight", &.{ 2048, 128 } }, .{ "indexer.q_norm.weight", &.{128} },
    .{ "indexer.q_proj.weight", &.{ 2048, 512 } },
};
const linear = [_]Listed{
    .{ "attn_qkv_gate.weight", &.{ 2048, 12288 } }, .{ "ssm_a", &.{32} },            .{ "ssm_beta_alpha.weight", &.{ 2048, 64 } }, .{ "ssm_conv1d.weight", &.{ 4, 8192 } },
    .{ "ssm_dt.bias", &.{32} },                     .{ "ssm_norm.weight", &.{128} }, .{ "ssm_out.weight", &.{ 4096, 2048 } },
};
const ngrams = [_]Listed{
    .{ "ple_conv1d.weight", &.{ 4, 8192 } }, .{ "ple_key.weight", &.{ 2048, 8192 } }, .{ "ple_norm_conv.weight", &.{8192} },
    .{ "ple_norm_key.weight", &.{8192} },    .{ "ple_norm_query.weight", &.{8192} },  .{ "ple_value.weight", &.{ 2048, 2048 } },
};
const mtp = [_]Listed{
    .{ "nextn.eh_proj.weight", &.{ 4096, 2048 } }, .{ "nextn.enorm.weight", &.{2048} },             .{ "nextn.hc_head_down.weight", &.{ 8192, 256 } },
    .{ "nextn.hc_head_norm.weight", &.{8192} },    .{ "nextn.hc_head_up.weight", &.{ 256, 8192 } }, .{ "nextn.hnorm.weight", &.{8192} },
};
const outside = [_]Listed{
    .{ "output.weight", &.{ 2048, 248320 } },    .{ "output_hc_down.weight", &.{ 8192, 256 } }, .{ "output_hc_norm.weight", &.{8192} },
    .{ "output_hc_up.weight", &.{ 256, 8192 } }, .{ "token_embd.weight", &.{ 2048, 248320 } },
};

/// That pack's directory and metadata, with no data.
fn testPack() !gguf.File {
    var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(std.testing.allocator) };
    errdefer f.deinit();
    const a = f.arena.allocator();
    const p = "qwen4exp.";
    for (pack_ints) |e| try f.kv.put(a, try std.fmt.allocPrint(a, p ++ "{s}", .{e[0]}), .{ .uint = e[1] });
    try f.kv.put(a, p ++ "rope.freq_base", .{ .float = 1e7 });
    var ratios: [41]u32 = @splat(0);
    for (0..10) |i| ratios[4 * i + 3] = 4;
    ratios[40] = 4;
    const sizes: [16]u64 = @splat(10000019);
    try f.kv.put(a, p ++ "attention.compress_ratios", try ints(a, u32, .u32, &ratios));
    try f.kv.put(a, p ++ "ple.layers", try ints(a, u32, .u32, &.{1}));
    try f.kv.put(a, p ++ "ple.head_vocab_sizes", try ints(a, u64, .u64, &sizes));
    try f.kv.put(a, p ++ "ple.head_offsets", try ints(a, u64, .u64, &@as([16]u64, @splat(0))));
    try f.kv.put(a, p ++ "ple.layer_multipliers", try ints(a, u64, .u64, &.{ 23703573157769, 20109073645365, 8052911324071 }));
    try f.kv.put(a, "tokenizer.ggml.tokens", .{ .array = .{ .elem_type = .string, .len = 248320, .bytes = &.{} } });
    try list(&f, "", &outside);
    for (0..41) |layer| {
        const prefix = try std.fmt.allocPrint(a, "blk.{d}.", .{layer});
        try list(&f, prefix, &every);
        try list(&f, prefix, if (layer == 40 or layer % 4 == 3) &attention else &linear);
        if (layer == 1) try list(&f, prefix, &ngrams);
        if (layer == 40) try list(&f, prefix, &mtp);
    }
    return f;
}

fn ints(a: std.mem.Allocator, comptime T: type, ty: @FieldType(gguf.Array, "elem_type"), values: []const T) !gguf.Value {
    return .{ .array = .{ .elem_type = ty, .len = values.len, .bytes = std.mem.sliceAsBytes(try a.dupe(T, values)) } };
}

fn list(f: *gguf.File, prefix: []const u8, listed: []const Listed) !void {
    const a = f.arena.allocator();
    for (listed) |l| {
        var t = gguf.Tensor{ .dims = @splat(1), .n_dims = @intCast(l[1].len), .ty = .f32, .data = &.{} };
        @memcpy(t.dims[0..l[1].len], l[1]);
        try f.tensors.put(a, try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, l[0] }), t);
    }
}

test "the pack's own shapes pass, with and without its MTP head and with the embedding as the output head" {
    var f = try testPack();
    defer f.deinit();
    var hp = try model.Hparams.read(&f);
    try std.testing.expect(hp.mtp and hp.layers == 40);
    try tensors(&f, hp);
    // Some converters keep a conv's middle dimension.
    const conv = f.tensors.getPtr("blk.0.ssm_conv1d.weight").?;
    conv.dims = .{ 4, 1, 8192, 1 };
    conv.n_dims = 3;
    try tensors(&f, hp);
    // Left off, the head's block is not looked at.
    try std.testing.expect(f.tensors.orderedRemove("blk.40.nextn.eh_proj.weight"));
    try std.testing.expectError(error.MissingTensor, tensors(&f, hp));
    hp.mtp = false;
    try std.testing.expect(f.tensors.orderedRemove("output.weight"));
    try tensors(&f, hp);
}

test "a tensor missing, or of any other shape, is refused: each of the forward's" {
    var f = try testPack();
    defer f.deinit();
    const hp = try model.Hparams.read(&f);
    for (f.tensors.keys(), f.tensors.values()) |name, *t| {
        // One block of each kind.
        if (std.mem.startsWith(u8, name, "blk.") and for ([_][]const u8{ "blk.0.", "blk.1.", "blk.3.", "blk.40." }) |b| {
            if (std.mem.startsWith(u8, name, b)) break false;
        } else true) continue;
        const own = t.*;
        for (0..own.n_dims) |d| {
            t.dims[d] = own.dims[d] / 2;
            try std.testing.expectError(error.UnsupportedModel, tensors(&f, hp));
            t.* = own;
        }
        // As many weights, laid out as another number of dimensions.
        t.n_dims += 1;
        try std.testing.expectError(error.UnsupportedModel, tensors(&f, hp));
        t.* = own;
    }
    try tensors(&f, hp);
}

test "a vocabulary smaller than the ids of the first forwards is refused, its tensors of its size too" {
    var f = try testPack();
    defer f.deinit();
    for ([_]u64{ 1, 1000, least_vocab - 1, (1 << 24) + 1 }) |n| {
        f.kv.getPtr("tokenizer.ggml.tokens").?.array.len = @intCast(n);
        for ([_][]const u8{ "token_embd.weight", "output.weight" }) |name| f.tensors.getPtr(name).?.dims[1] = n;
        try std.testing.expectError(error.BadMetadata, tensors(&f, try model.Hparams.read(&f)));
    }
}

test "a block's tensor without a name, or a bank of another name, is refused" {
    for ([_][]const u8{ "blk.7", "blk.0.other_exps.weight" }) |name| {
        var f = try testPack();
        defer f.deinit();
        try f.tensors.put(f.arena.allocator(), name, f.tensors.get("blk.0.ssm_a").?);
        try std.testing.expectError(error.UnsupportedModel, tensors(&f, try model.Hparams.read(&f)));
    }
}

test "metadata that would divide by zero, wrap or be cast away is refused, whatever its value" {
    const odd = [_]gguf.Value{ .{ .uint = 0 }, .{ .int = -1 }, .{ .uint = std.math.maxInt(u64) }, .{ .uint = std.math.maxInt(i64) }, .{ .uint = 1 << 32 }, .{ .int = std.math.minInt(i64) }, .{ .float = 4 }, .{ .bool = true }, .{ .string = "4" } };
    var f = try testPack();
    defer f.deinit();
    for (pack_ints) |e| {
        var buf: [96]u8 = undefined;
        const slot = f.kv.getPtr(try std.fmt.bufPrint(&buf, "qwen4exp.{s}", .{e[0]})).?;
        const own = slot.*;
        defer slot.* = own;
        for (odd) |v| {
            slot.* = v;
            // No head is a count of heads, 0 an id; every other one fails, here or on a tensor's shape.
            const hp = model.Hparams.read(&f) catch continue;
            if (tensors(&f, hp)) |_| try std.testing.expect(v == .uint and v.uint == 0) else |_| {}
        }
    }
    // More heads than blocks, more picks than experts, a scale of rotations that is no number, a block that is not there.
    for ([_]struct { []const u8, gguf.Value }{
        .{ "qwen4exp.nextn_predict_layers", .{ .uint = 41 } },
        .{ "qwen4exp.expert_used_count", .{ .uint = 257 } },
        .{ "qwen4exp.rope.freq_base", .{ .float = std.math.nan(f64) } },
        .{ "qwen4exp.rope.freq_base", .{ .float = 0 } },
        .{ "qwen4exp.ple.layers", try ints(f.arena.allocator(), u32, .u32, &.{40}) },
    }) |c| {
        const slot = f.kv.getPtr(c[0]).?;
        const own = slot.*;
        defer slot.* = own;
        slot.* = c[1];
        const hp = model.Hparams.read(&f) catch |e| {
            try std.testing.expectEqual(error.BadMetadata, e);
            continue;
        };
        try std.testing.expectError(error.BadMetadata, tensors(&f, hp));
    }
}
