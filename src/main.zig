//! openmx: Qwen4-35B-A3B (GGUF arch `qwen4exp`) behind an OpenAI chat-completions endpoint on 127.0.0.1.
const std = @import("std");
/// The product build (this file as the root): `model.bench` is false, so the knobs that measure or change how openmx
/// runs (OPENMX_ROWS, OPENMX_SHARE, OPENMX_KERNELS, the matvec layouts, ...) are not read. src/bench.zig is
/// the bench build's root.
pub const bench_build = false;
pub const gguf = @import("gguf.zig");
pub const quants = @import("quants.zig");
pub const metal = @import("gpu.zig");
pub const kernels = @import("kernels.zig");
pub const os = @import("os.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const chat = @import("chat.zig");
pub const behind = @import("behind.zig");
pub const http = @import("http.zig");
pub const api = @import("api.zig");
pub const model = @import("model.zig");
pub const state = @import("state.zig");
pub const sample = @import("sample.zig");
pub const vision = @import("vision.zig");
pub const units = @import("units.zig");
const models = @import("models.zig");
const out = os.out;

const usage =
    \\usage: openmx [model.gguf | pack] [--ctx N] [--no-mtp] [--no-vision] [--mmproj <mmproj.gguf>] [--ple <ngram.gguf>] [--no-warm] [--no-copy] [--draft-rows N] [--profile exact|fast] [--accept S] [--bend K] [--weights <file.owt>] [--port N] [--slots N]
    \\         the OpenAI chat completions API on 127.0.0.1 (this Mac only), port 8080 unless --port says otherwise
    \\         --slots: conversations the API keeps, each with the memory its length needs: 1 to 4, 4 unless given
    \\         --no-warm: no sweep of the n-gram table into the file cache after the load, which a machine with room for it does (or OPENMX_NO_WARM set)
    \\         --no-copy: no drafts copied from the text; with --no-mtp no drafting at all (or OPENMX_NO_COPY set)
    \\         --draft-rows: the rows of a decode forward, its token and its drafts: 2 (one draft a step) unless given;
    \\                       under exact, drafts copied from the text may fill up to 6 rows; 1: no drafting, as --no-mtp
    \\                       --no-copy; the fast profile sets its own rows, so there only 1 has an effect
    \\         --profile: fast unless given: the fastest settings measured; three of them change the output distribution
    \\                    a little (the output head requantized to q4_1 at load, half activations on dense tiles on M5,
    \\                    wide copy rounds); exact: none of the fast settings, the model's own distribution
    \\         --accept: the share of the draft head's chance that a draft is held to, above 0 and at most 1: 1, the exact
    \\                   rule, unless given; lower: more drafts stand, so replies are faster, and the output distribution
    \\                   changes (not shown harmless); under --profile exact only 1
    \\         --bend: where the model is unsure, move a token's chances towards the draft's, to at most K times and at least
    \\                 1/K of the model's own: more drafts stand, and the output distribution changes (4 is measured);
    \\                 not at all unless given, nor under --profile exact
    \\         --weights: weights made for this model that replace its own (docs/DENSE_WEIGHTS.md): faster, and the output
    \\                    changes; not under --profile exact
    \\         without a model: the best pack found on this Mac, or one of unsloth's or ISTA-DASLab's GSQ-RCO, downloaded
    \\         a pack by name (UD-IQ2_XXS, GSQ-RCO-IQ3_S, ...): the one on this Mac, or downloaded
    \\         --ctx: as many tokens as the memory holds unless given, 131072 at most
    \\         images need the model's vision tower: --mmproj, or an mmproj*.gguf beside the model or a directory up
    \\         --ple: optional override for a separate n-gram table (auto-resolved from ngram/Qwen4-35B-A3B-ngram-*.gguf)
    \\       openmx models                     the packs: which this Mac has, which it can hold; download one
    \\       openmx dump <model.gguf>          list metadata and tensors
    \\       openmx selftest <model.gguf> <oracle.json>   tokenizer and chat rendering against the reference ids
    \\       openmx weights <model.gguf>       serve dequantized rows on stdin/stdout (tests/vision.py)
    \\       openmx logits <model.gguf> <ids file> [rows]   top 5 log-probabilities after every token, `rows` a forward
    \\       openmx drafts <model.gguf> <ids file> [rows]   the MTP head's top 5 for the token after the next, after every forward
    \\       openmx tower <mmproj.gguf> <image> <out file> [width]   the vision tower's rows of an image: u32 grid height and width, then f32 rows
    \\
;

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator(); // everything lives as long as the process
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    var args: std.ArrayList([]const u8) = .empty;
    _ = it.next();
    while (it.next()) |a| try args.append(gpa, a);

    const cmd = if (args.items.len > 0) args.items[0] else "";
    // The tools below read the model as it is: no lossy shortcut.
    model.profile = .exact;
    if (std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "help")) return out("{s}", .{usage});
    if (std.mem.eql(u8, cmd, "models") and args.items.len == 1) return models.list(gpa);
    if (std.mem.eql(u8, cmd, "dump") and args.items.len == 2) return dump(gpa, args.items[1]);
    if (std.mem.eql(u8, cmd, "selftest") and args.items.len == 3) return selftest(gpa, args.items[1], args.items[2]);
    if (std.mem.eql(u8, cmd, "weights") and args.items.len == 2) return weights(gpa, args.items[1]);
    if (std.mem.eql(u8, cmd, "tower") and args.items.len >= 4) {
        return tower(gpa, args.items[1], args.items[2], args.items[3], if (args.items.len > 4) std.fmt.parseInt(usize, args.items[4], 10) catch badUsage() else 2048);
    }
    const drafts = std.mem.eql(u8, cmd, "drafts");
    if ((drafts or std.mem.eql(u8, cmd, "logits")) and args.items.len >= 3) {
        return logits(gpa, args.items[1], args.items[2], if (args.items.len > 3) std.fmt.parseInt(usize, args.items[3], 10) catch badUsage() else 1, drafts);
    }

    var path: ?[]const u8 = null;
    var ctx: ?usize = null;
    var mtp = true;
    var vision_on = true;
    var port: u16 = 8080;
    var mmproj: ?[]const u8 = null;
    var ple: ?[]const u8 = null;
    var slots: usize = state.max_slots;
    var warm_table = os.setting("OPENMX_NO_WARM") == null;
    var copy_drafts = os.setting("OPENMX_NO_COPY") == null;
    var draft_rows: usize = model.default_draft_rows;
    var profile: model.Profile = if (model.bench) .exact else model.default_profile;
    var accept: f32 = 1;
    var bend: f32 = 0;
    var weights_file: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.items.len) : (i += 1) {
        const arg = args.items[i];
        if (path == null and arg.len > 0 and arg[0] != '-') {
            path = arg;
        } else if (std.mem.eql(u8, arg, "--no-mtp")) {
            mtp = false;
        } else if (std.mem.eql(u8, arg, "--no-vision")) {
            vision_on = false;
        } else if (std.mem.eql(u8, arg, "--no-warm")) {
            warm_table = false;
        } else if (std.mem.eql(u8, arg, "--no-copy")) {
            copy_drafts = false;
        } else {
            i += 1;
            if (i == args.items.len) badUsage();
            if (std.mem.eql(u8, arg, "--port")) {
                port = std.fmt.parseInt(u16, args.items[i], 10) catch badUsage();
            } else if (std.mem.eql(u8, arg, "--ctx")) {
                ctx = std.fmt.parseInt(usize, args.items[i], 10) catch badUsage();
            } else if (std.mem.eql(u8, arg, "--mmproj")) {
                mmproj = args.items[i];
            } else if (std.mem.eql(u8, arg, "--ple")) {
                ple = args.items[i];
            } else if (std.mem.eql(u8, arg, "--draft-rows")) {
                draft_rows = std.fmt.parseInt(usize, args.items[i], 10) catch badUsage();
                if (draft_rows < 1 or draft_rows > 2) badUsage();
            } else if (std.mem.eql(u8, arg, "--profile")) {
                profile = model.Profile.parse(args.items[i]) orelse badUsage();
            } else if (std.mem.eql(u8, arg, "--accept")) {
                accept = model.parseAccept(args.items[i]) orelse badUsage();
            } else if (std.mem.eql(u8, arg, "--bend")) {
                bend = model.parseBend(args.items[i]) orelse badUsage();
            } else if (std.mem.eql(u8, arg, "--weights")) {
                weights_file = args.items[i];
            } else if (std.mem.eql(u8, arg, "--slots")) {
                slots = std.fmt.parseInt(usize, args.items[i], 10) catch badUsage();
                if (slots < 1 or slots > state.max_slots) badUsage();
            } else badUsage();
        }
    }
    if (profile == .exact and (accept != 1 or bend != 0 or weights_file != null)) badUsage();
    model.profile = profile;
    model.accept = accept;
    model.bend_by = bend;
    model.weights_file = weights_file;
    // One row a forward is no drafting: no MTP head (its pass would run in every forward for nothing), no copies.
    if (draft_rows == 1) {
        mtp = false;
        copy_drafts = false;
    }
    return serve(gpa, path, port, ctx, mtp, vision_on, mmproj, ple, .{ .slots = slots, .warm_table = warm_table, .copy_drafts = copy_drafts, .draft_rows = draft_rows });
}

/// A command line that cannot be read: the usage on stderr, and exit status 2, so a script sees the mistake.
fn badUsage() noreturn {
    std.debug.print("{s}", .{usage});
    std.process.exit(2);
}

/// The model at `named`, or the one models.zig picks, behind the API on `port`. `mmproj`: its
/// vision tower, else one found near it serves. `ple`: optional n-gram table GGUF override.
/// `ctx` null: as long a context as the memory holds.
fn serve(gpa: std.mem.Allocator, named: ?[]const u8, port: u16, ctx: ?usize, mtp: bool, vision_on: bool, mmproj: ?[]const u8, ple: ?[]const u8, opts: Opts) !void {
    // A name that is not a .gguf file names a pack.
    const path = if (named != null and std.mem.endsWith(u8, named.?, ".gguf")) named.? else try models.pick(gpa, named);
    // The pack's name: its first file's, less the shard count and the extension.
    var pack = std.fs.path.stem(path);
    if (std.mem.indexOf(u8, pack, "-00001-of-")) |at| pack = pack[0..at];
    // The weights, the kernels and the first forward take seconds and print nothing else.
    out("loading {s}\n", .{pack});
    const t0 = os.nowNs();
    // The API answers from the start, 503 until the model has loaded, as llama-server does: a client polls /health.
    var gate: Gate = .{};
    const acceptor = try std.Thread.spawn(.{}, http.accept, .{ try http.listen(port), &gate, Gate.handle });
    // The tower and the conversations kept (one a slot) take memory the context and the chunk are fitted around.
    const tower_file = if (vision_on) mmproj orelse try findTower(gpa, path) else null;
    const md = try model.Model.load(gpa, path, ctx, mtp, ple, .{
        .conversations = opts.slots,
        .extra = if (tower_file) |file| os.fileSize(file) else 0,
        .warm_table = opts.warm_table,
    });
    md.copy_drafts = opts.copy_drafts;
    md.draft_rows = opts.draft_rows;
    var phase = os.nowNs();
    try md.warm();
    if (os.setting("OPENMX_TIMING") != null) std.debug.print("timing load: build the forwards {d:.0} ms ({d} kernels compiled, {d:.0} ms compiling)\n", .{ os.msSince(phase), md.ker.compiled, @as(f64, @floatFromInt(md.ker.compile_ns)) / std.time.ns_per_ms });
    phase = os.nowNs();
    const f = &md.file;
    const tok = try tokenizer.Tokenizer.init(gpa, f);
    var server = api.Server{
        .tok = &tok,
        .md = md,
        .cache = .init(md),
        .model_name = f.getString("general.name") orelse pack,
        .temperature = @floatCast(f.getFloat("general.sampling.temp") orelse 1.0),
        .top_k = @intCast(f.getInt("general.sampling.top_k") orelse 0),
        .top_p = @floatCast(f.getFloat("general.sampling.top_p") orelse 1.0),
        .eos = .{ try tok.special("<|im_end|>"), try tok.special("<|endoftext|>") },
        .marks = .{ try tok.special("<think>"), try tok.special("</think>"), try tok.special("<tool_call>"), try tok.special("</tool_call>") },
    };
    if (model.knob("OPENMX_REPLIES") != null) server.replies = .{ .gpa = std.heap.c_allocator };
    model.Model.loadPhase("tokenizer", &phase);
    server.cache.count = opts.slots;
    try server.cache.warm(opts.slots);
    model.Model.loadPhase("first forwards of the conversations", &phase);
    if (tower_file) |file| {
        if (vision.Tower.load(gpa, md.dev, &md.ker, file, md.hp.dim)) |t| {
            server.tower = t;
            md.image_pad = try tok.special("<|image_pad|>");
        } else |e| {
            // One that only lay near the model may be another model's.
            if (mmproj != null) return e;
            std.debug.print("{s}: not this model's vision tower ({s})\n", .{ file, @errorName(e) });
        }
    }
    model.Model.loadPhase("vision tower", &phase);
    // The rule in force: OPENMX_LENIENT (bench) wins over --accept.
    const held = sample.share(0);
    var rule_buf: [128]u8 = undefined;
    const rule = if (held == 1) "exact draft acceptance" else try std.fmt.bufPrint(&rule_buf, "lenient draft acceptance {d} (lossy)", .{held});
    if (model.fast()) {
        std.debug.print("profile fast (lossy): {s}, output head {s}, dense tiles from {d} rows for the weights not packed, {d} rows a forward, draft runs cut under {d}, wide copy rounds of {d} rows (--profile exact turns these off)\n", .{
            rule, if (md.screen != null) @as([]const u8, "at 2 bits, the best ids again off the file's") else "q4_1", model.speed_profile.tile_min, model.speed_profile.rows, model.speed_profile.chain, model.speed_profile.wide,
        });
        if (model.bend_by != 0) std.debug.print("bent towards the drafts by up to {d} times where the best token has less than {d} (lossy, --bend)\n", .{ model.bend_by, model.bend_below });
    } else std.debug.print("profile exact: {s}\n", .{rule});
    out("openmx: {s} on http://127.0.0.1:{d}/v1 ({d} token context, {s}, loaded in {d:.1} s)\n", .{
        server.model_name, port, md.ctx, if (server.tower == null) "text only" else "text and images", os.msSince(t0) / 1000,
    });
    gate.server.store(&server, .release);
    acceptor.join();
}

/// `serve`'s switches: the API's slots, the n-gram table's sweep, drafts copied from the text, a decode forward's rows.
const Opts = struct { slots: usize, warm_table: bool, copy_drafts: bool, draft_rows: usize };

/// The API's connections: the server's once it has loaded, llama-server's 503 before.
const Gate = struct {
    server: std.atomic.Value(?*api.Server) = .init(null),

    fn handle(gate: *Gate, conn: *http.Conn) void {
        if (gate.server.load(.acquire)) |server| return server.handle(conn);
        // The request is read first: a socket closed with bytes unread is reset, and the client loses the answer.
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        _ = conn.read(arena.allocator()) catch return;
        conn.respond(503, "application/json", "{\"error\":{\"code\":503,\"message\":\"Loading model\",\"type\":\"unavailable_error\"}}");
    }
};

/// The `mmproj*.gguf` in the model's directory or, as a repo ships it beside its quant folders, the one above.
/// Several in the same directory: error.SeveralFiles, and the user names one with --mmproj.
fn findTower(gpa: std.mem.Allocator, path: []const u8) !?[]const u8 {
    var dir = std.fs.path.dirname(path) orelse ".";
    for (0..2) |_| {
        if (try os.onlyFile(gpa, dir, isTower, "--mmproj")) |found| return found;
        dir = std.fs.path.dirname(dir) orelse return null;
    }
    return null;
}

fn isTower(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "mmproj") and std.mem.endsWith(u8, name, ".gguf");
}

/// The rows the tower of the mmproj at `path` makes of the image file `image`, for a trunk `width` wide, into
/// `to`: the grid's height and width as u32, then the rows as f32 (tests/vision.py).
fn tower(gpa: std.mem.Allocator, path: []const u8, image: []const u8, to: []const u8, width: usize) !void {
    const dev = try metal.Device.init();
    var ker = try kernels.Kernels.init(gpa, dev);
    const t = try vision.Tower.load(gpa, dev, &ker, path, width);
    const rows = try t.embed(gpa, try os.readFile(gpa, image));
    const fd = std.c.open(try gpa.dupeSentinel(u8, to, 0), .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.CannotWrite;
    defer _ = std.c.close(fd);
    os.writeAll(fd, std.mem.asBytes(&[2]u32{ rows.gh, rows.gw }));
    os.writeAll(fd, std.mem.sliceAsBytes(rows.rows));
}

fn dump(gpa: std.mem.Allocator, path: []const u8) !void {
    var f = try gguf.File.open(gpa, path);
    defer f.deinit();
    var keys: std.ArrayList([]const u8) = .empty;
    defer keys.deinit(gpa);
    var kit = f.kv.keyIterator();
    while (kit.next()) |k| try keys.append(gpa, k.*);
    std.mem.sort([]const u8, keys.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    for (keys.items) |k| switch (f.kv.get(k).?) {
        .uint => |v| out("{s} = {d}\n", .{ k, v }),
        .int => |v| out("{s} = {d}\n", .{ k, v }),
        .float => |v| out("{s} = {d}\n", .{ k, v }),
        .bool => |v| out("{s} = {}\n", .{ k, v }),
        .string => |v| out("{s} = \"{s}\"{s}\n", .{ k, v[0..@min(v.len, 100)], if (v.len > 100) "..." else "" }),
        .array => |v| {
            out("{s} = [{d} x {s}]", .{ k, v.len, @tagName(v.elem_type) });
            if (v.elem_type != .string and v.elem_type != .bool and v.len <= 64) {
                for (0..v.len) |i| {
                    if (v.float(i)) |x| out(" {d}", .{x}) else if (v.int(i)) |x| out(" {d}", .{x}) else out(" ?", .{});
                }
            }
            out("\n", .{});
        },
    };
    for (f.tensors.keys(), f.tensors.values()) |name, t| {
        out("{s} [", .{name});
        for (t.dims[0..t.n_dims], 0..) |d, i| out("{s}{d}", .{ if (i > 0) ", " else "", d });
        out("] {s} shard {d} @{d} {d} bytes\n", .{ std.enums.tagName(quants.GgmlType, t.ty) orelse "?", t.shard, t.offset, t.data.len });
    }
}

/// Replays tests/fixtures/oracle.json (tests/gen_oracle.py): every text and conversation must tokenize to the ids
/// the release's own tokenizer and chat encoder produce.
fn selftest(gpa: std.mem.Allocator, path: []const u8, oracle_path: []const u8) !void {
    var f = try gguf.File.open(gpa, path);
    const tok = try tokenizer.Tokenizer.init(gpa, &f);
    const oracle = try std.json.parseFromSliceLeaky(std.json.Value, gpa, try os.readFile(gpa, oracle_path), .{});
    var failed: usize = 0;
    var ids: std.ArrayList(u32) = .empty;

    const texts = oracle.object.get("texts").?.array.items;
    for (texts, 0..) |t, i| for ([_][]const u8{ "ids", "ids_special" }, [_]bool{ false, true }) |key, special| {
        ids.clearRetainingCapacity();
        try tok.encode(gpa, t.object.get("text").?.string, special, &ids);
        if (!sameIds(ids.items, t.object.get(key).?.array.items)) {
            failed += 1;
            out("FAIL text {d} ({s}): {s}\n", .{ i, key, t.object.get("text").?.string[0..@min(60, t.object.get("text").?.string.len)] });
            printDiff(&tok, ids.items, t.object.get(key).?.array.items);
        }
    };

    const cases = oracle.object.get("cases").?.array.items;
    for (cases) |c| {
        ids.clearRetainingCapacity();
        const r = chat.Renderer{ .gpa = gpa, .tok = &tok, .out = &ids };
        const effort = std.meta.stringToEnum(chat.Effort, c.object.get("effort").?.string).?;
        r.render(c.object.get("messages").?.array.items, c.object.get("tools").?.array.items, effort) catch |e| {
            failed += 1;
            out("FAIL case {s}: {s}\n", .{ c.object.get("id").?.string, @errorName(e) });
            continue;
        };
        if (!sameIds(ids.items, c.object.get("ids").?.array.items)) {
            failed += 1;
            out("FAIL case {s}\n", .{c.object.get("id").?.string});
            printDiff(&tok, ids.items, c.object.get("ids").?.array.items);
        }
    }
    out("selftest: {d} texts, {d} chat cases, {d} failed\n", .{ texts.len, cases.len, failed });
    if (failed != 0) std.process.exit(1);
}

fn sameIds(got: []const u32, want: []const std.json.Value) bool {
    if (got.len != want.len) return false;
    for (got, want) |g, w| if (g != w.integer) return false;
    return true;
}

/// The first few tokens from where the two sequences part.
fn printDiff(tok: *const tokenizer.Tokenizer, got: []const u32, want: []const std.json.Value) void {
    var i: usize = 0;
    while (i < got.len and i < want.len and got[i] == want[i].integer) i += 1;
    out("  at token {d} (got {d} tokens, want {d})\n  got: ", .{ i, got.len, want.len });
    for (got[i..@min(got.len, i + 8)]) |id| out(" {d}'{s}'", .{ id, tok.tokens[id] });
    out("\n  want:", .{});
    for (want[i..@min(want.len, i + 8)]) |w| out(" {d}'{s}'", .{ w.integer, tok.tokens[@intCast(w.integer)] });
    out("\n", .{});
}

/// The CPU reference decoder as a service, for tests/ref.py: each stdin line `<tensor> <first row> <rows>` answers
/// with u32 rows, u32 row length, then the rows as f32. A row is `dims[0]` weights; later dims count rows.
fn weights(gpa: std.mem.Allocator, path: []const u8) !void {
    var f = try gguf.File.open(gpa, path);
    var line: std.ArrayList(u8) = .empty;
    var vals: std.ArrayList(f32) = .empty;
    while (true) {
        line.clearRetainingCapacity();
        while (true) {
            var ch: [1]u8 = undefined;
            if (std.c.read(0, &ch, 1) != 1) return;
            if (ch[0] == '\n') break;
            try line.append(gpa, ch[0]);
        }
        var parts = std.mem.tokenizeScalar(u8, line.items, ' ');
        const t = f.tensors.get(parts.next() orelse return error.BadRequest) orelse return error.UnknownTensor;
        const first = try std.fmt.parseInt(usize, parts.next() orelse return error.BadRequest, 10);
        const rows = try std.fmt.parseInt(usize, parts.next() orelse return error.BadRequest, 10);
        const k: usize = @intCast(t.dims[0]);
        const row_bytes = kernels.rowBytes(t.ty, k);
        try vals.resize(gpa, rows * k);
        try quants.dequantize(t.ty, t.data[first * row_bytes ..][0 .. rows * row_bytes], vals.items);
        os.writeAll(1, std.mem.asBytes(&[2]u32{ @intCast(rows), @intCast(k) }));
        os.writeAll(1, std.mem.sliceAsBytes(vals.items));
    }
}

/// Teacher-forces the ids in `ids_path` (whitespace or comma separated) through the trunk, `rows` tokens a forward,
/// printing each position as tests/ref.py does: position, token, then the top 5 `id:logprob`. A forward of more
/// than `max_rows` leaves no logits: the ids then run as chunks up to the last 32, which run and print one by one.
/// `drafts`: the top 5 are the MTP head's for the token after the next, given the next, and only a forward's last
/// token has a line.
fn logits(gpa: std.mem.Allocator, path: []const u8, ids_path: []const u8, rows: usize, drafts: bool) !void {
    var ids: std.ArrayList(u32) = .empty;
    var words = std.mem.tokenizeAny(u8, try os.readFile(gpa, ids_path), " ,\n\t");
    while (words.next()) |w| try ids.append(gpa, try std.fmt.parseInt(u32, w, 10));
    var t0 = os.nowNs();
    const md = try model.Model.load(gpa, path, ids.items.len, drafts, null, .{});
    var st = try model.State.init(md, md.ctx);
    std.debug.print("load {d:.0} ms\n", .{os.msSince(t0)});
    const chunks = rows > model.max_rows;
    const printed = if (chunks) @min(32, ids.items.len) else ids.items.len;
    var at: usize = 0;
    while (at < ids.items.len) {
        const left = ids.items.len - at;
        const n = if (left > printed) @min(rows, md.chunk_rows, left - printed) else if (chunks) 1 else @min(rows, left);
        t0 = os.nowNs();
        try md.forward(&st, ids.items[at..][0..n], 0, left <= printed);
        std.debug.print("forward {d} rows: {d:.1} ms\n", .{ n, os.msSince(t0) });
        if (left <= printed) for (0..n) |m| {
            if (drafts) {
                if (m != n - 1 or left == n) continue;
                _ = try md.draft(&st, ids.items[at + n], 0);
            }
            var cands: [5]model.Cand = undefined;
            const lse = md.top(if (drafts) 0 else m, &cands);
            out("{d} {d}", .{ at + m, ids.items[at + m] });
            for (cands) |c| out(" {d}:{d:.4}", .{ c.id, c.logit - lse });
            out("\n", .{});
        };
        at += n;
    }
    md.report();
}
