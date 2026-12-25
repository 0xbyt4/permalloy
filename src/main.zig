//! permalloy: Qwen4-35B-A3B (GGUF arch `qwen4exp`) behind an OpenAI chat-completions endpoint on 127.0.0.1.
const std = @import("std");
/// The product build (this file as the root): `model.bench` is false, so the knobs that measure or change how permalloy
/// runs (PERMALLOY_ROWS, PERMALLOY_SHARE, PERMALLOY_KERNELS, the matvec layouts, ...) are not read. src/bench.zig is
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
const disk = @import("disk.zig");
const models = @import("models.zig");
const out = os.out;

const usage =
    \\usage: permalloy [model.gguf | pack] [options]
    \\       serves the OpenAI chat completions API on 127.0.0.1 (this Mac only)
    \\
    \\The model: the .gguf file, the first one where there are several (-00001-of-0000N), or a pack by name (UD-IQ2_XXS,
    \\GSQ-RCO-IQ3_S, ...): the one on this Mac, or downloaded once you say yes. Without one: the best pack found on this Mac,
    \\else a choice of packs to download.
    \\
    \\Options:
    \\  --port N             the port, 8080 unless given
    \\  --ctx N              the longest conversation in tokens; unless given as many as the memory holds, up to 131072
    \\  --slots N            conversations kept in memory at once, 1 to 4; 4 unless given
    \\  --conversations DIR  keep them across restarts: saved to this folder when the server is told to end (Ctrl-C, SIGTERM),
    \\                       taken up at the next start with the same options. The files hold the conversations' text and take
    \\                       gigabytes. Nothing is written unless given
    \\  --mmproj FILE        the vision tower, which images need; unless given an mmproj*.gguf beside the model or a folder up
    \\  --no-vision          no vision tower: text only
    \\  --ple FILE           the n-gram table, where it is not beside the model or in an ngram folder there
    \\  --no-warm            do not read the n-gram table into the file cache after the load (or PERMALLOY_NO_WARM set)
    \\
    \\Speed against exactness:
    \\  --profile fast|exact fast unless given: the fastest settings measured, some of which change the output a little;
    \\                       exact: none of them, the model's own output
    \\  --accept S           above 0, at most 1: the share of the draft head's chance that a draft is held to. 1, the exact
    \\                       rule, unless given; lower is faster, and the output changes (not shown harmless)
    \\  --bend K             above 1: where the model is unsure, move a token's chances towards the draft's by at most K times.
    \\                       Faster, and the output changes (4 is measured); not at all unless given
    \\  --weights FILE       weights made for this model that replace its own (docs/DENSE_WEIGHTS.md). Faster, and the output
    \\                       changes
    \\                       (--accept below 1, --bend and --weights are not for --profile exact)
    \\  --no-mtp             no drafts from the model's draft head
    \\  --no-copy            no drafts copied from the text (or PERMALLOY_NO_COPY set)
    \\  --draft-rows 1|2     1: no drafts at all; 2, unless given: one draft a step under --profile exact, where drafts copied
    \\                       from the text may fill up to 6 rows (the fast profile sets its own rows)
    \\
    \\Other commands:
    \\  permalloy models                               the packs: which this Mac has, which it can hold; download one
    \\  permalloy dump MODEL.gguf                      list metadata and tensors
    \\  permalloy selftest MODEL.gguf ORACLE.json      tokenizer and chat rendering against the reference ids
    \\  permalloy weights MODEL.gguf                   serve dequantized rows on stdin and stdout (tests/vision.py)
    \\  permalloy logits MODEL.gguf IDS [ROWS]         top 5 log-probabilities after every token, ROWS a forward
    \\  permalloy drafts MODEL.gguf IDS [ROWS]         the draft head's top 5 for the token after the next, after every forward
    \\  permalloy tower MMPROJ.gguf IMAGE OUT [WIDTH]  the vision tower's rows of an image: u32 grid height and width, then f32
    \\
    \\Exit status: 1 when it cannot start (the last lines say why), 2 for a command line it does not take, 75 when the GPU
    \\failed in 5 requests in a row; with --conversations, 0 when it was told to end.
    \\
;

/// The commands beside the server: how many arguments each takes, at least and at most, and which.
const commands = [_]struct { name: []const u8, least: usize, most: usize, takes: []const u8 }{
    .{ .name = "help", .least = 0, .most = 0, .takes = "no arguments" },
    .{ .name = "models", .least = 0, .most = 0, .takes = "no arguments" },
    .{ .name = "dump", .least = 1, .most = 1, .takes = "MODEL.gguf" },
    .{ .name = "selftest", .least = 2, .most = 2, .takes = "MODEL.gguf ORACLE.json" },
    .{ .name = "weights", .least = 1, .most = 1, .takes = "MODEL.gguf" },
    .{ .name = "logits", .least = 2, .most = 3, .takes = "MODEL.gguf IDS [ROWS]" },
    .{ .name = "drafts", .least = 2, .most = 3, .takes = "MODEL.gguf IDS [ROWS]" },
    .{ .name = "tower", .least = 3, .most = 4, .takes = "MMPROJ.gguf IMAGE OUT [WIDTH]" },
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator(); // everything lives as long as the process
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    var args: std.ArrayList([]const u8) = .empty;
    _ = it.next();
    while (it.next()) |a| try args.append(gpa, a);

    const cmd = if (args.items.len > 0) args.items[0] else "";
    // The tools below read the model as it is: no lossy shortcut.
    model.profile = .exact;
    for (args.items) |arg| if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) return os.writeAll(1, usage);
    const rest = args.items[@min(1, args.items.len)..];
    for (commands) |known| if (std.mem.eql(u8, cmd, known.name) and (rest.len < known.least or rest.len > known.most)) {
        badUsage("`permalloy {s}` takes {s}", .{ cmd, known.takes });
    };
    if (std.mem.eql(u8, cmd, "help")) return os.writeAll(1, usage);
    if (std.mem.eql(u8, cmd, "models")) return models.list(gpa);
    if (std.mem.eql(u8, cmd, "dump")) return dump(gpa, rest[0]);
    if (std.mem.eql(u8, cmd, "selftest")) return selftest(gpa, rest[0], rest[1]);
    if (std.mem.eql(u8, cmd, "weights")) return weights(gpa, rest[0]);
    if (std.mem.eql(u8, cmd, "tower")) return tower(gpa, rest[0], rest[1], rest[2], if (rest.len > 3) whole("WIDTH", rest[3], 1, 1 << 20) else 2048);
    const drafts = std.mem.eql(u8, cmd, "drafts");
    if (drafts or std.mem.eql(u8, cmd, "logits")) return logits(gpa, rest[0], rest[1], if (rest.len > 2) whole("ROWS", rest[2], 1, 1 << 20) else 1, drafts);

    var path: ?[]const u8 = null;
    var ctx: ?usize = null;
    var mtp = true;
    var vision_on = true;
    var port: u16 = 8080;
    var mmproj: ?[]const u8 = null;
    var ple: ?[]const u8 = null;
    var slots: usize = state.max_slots;
    var warm_table = os.setting("PERMALLOY_NO_WARM") == null;
    var copy_drafts = os.setting("PERMALLOY_NO_COPY") == null;
    var draft_rows: usize = model.default_draft_rows;
    var profile: model.Profile = if (model.bench) .exact else model.default_profile;
    var accept: f32 = 1;
    var bend: f32 = 0;
    var weights_file: ?[]const u8 = null;
    var conversations: ?[]const u8 = null;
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
            for ([_][]const u8{ "--port", "--ctx", "--mmproj", "--ple", "--draft-rows", "--profile", "--accept", "--bend", "--weights", "--slots", "--conversations" }) |known| {
                if (std.mem.eql(u8, arg, known)) break;
            } else {
                if (arg.len == 0 or arg[0] != '-') badUsage("one model at a time: `{s}` is given beside `{s}`", .{ arg, path.? });
                badUsage("there is no option `{s}`{s}", .{ arg, if (std.mem.indexOfScalar(u8, arg, '=') != null) " (a value goes after a space, not after `=`)" else "" });
            }
            i += 1;
            if (i == args.items.len) badUsage("`{s}` needs a value", .{arg});
            const value = args.items[i];
            if (std.mem.eql(u8, arg, "--port")) {
                port = whole(arg, value, 1, std.math.maxInt(u16));
            } else if (std.mem.eql(u8, arg, "--ctx")) {
                ctx = whole(arg, value, 1, model.most_ctx);
            } else if (std.mem.eql(u8, arg, "--mmproj")) {
                mmproj = value;
            } else if (std.mem.eql(u8, arg, "--ple")) {
                ple = value;
            } else if (std.mem.eql(u8, arg, "--draft-rows")) {
                draft_rows = whole(arg, value, 1, 2);
            } else if (std.mem.eql(u8, arg, "--profile")) {
                profile = model.Profile.parse(value) orelse badUsage("`--profile` is `fast` or `exact`, not `{s}`", .{value});
            } else if (std.mem.eql(u8, arg, "--accept")) {
                accept = model.parseAccept(value) orelse badUsage("`--accept` takes a number above 0 and at most 1, not `{s}`", .{value});
            } else if (std.mem.eql(u8, arg, "--bend")) {
                bend = model.parseBend(value) orelse badUsage("`--bend` takes a number above 1, not `{s}`", .{value});
            } else if (std.mem.eql(u8, arg, "--weights")) {
                weights_file = value;
            } else if (std.mem.eql(u8, arg, "--conversations")) {
                if (value.len == 0) badUsage("`--conversations` takes a folder", .{});
                conversations = value;
            } else {
                slots = whole(arg, value, 1, state.max_slots);
            }
        }
    }
    if (profile == .exact) {
        const lossy: ?[]const u8 = if (accept != 1) "--accept below 1" else if (bend != 0) "--bend" else if (weights_file != null) "--weights" else null;
        if (lossy) |option| badUsage("{s} changes the model's output, so it needs `--profile fast`", .{option});
    }
    model.profile = profile;
    model.accept = accept;
    model.bend_by = bend;
    model.weights_file = weights_file;
    // One row a forward is no drafting: no MTP head (its pass would run in every forward for nothing), no copies.
    if (draft_rows == 1) {
        mtp = false;
        copy_drafts = false;
    }
    return serve(gpa, path, port, ctx, mtp, vision_on, mmproj, ple, .{ .slots = slots, .warm_table = warm_table, .copy_drafts = copy_drafts, .draft_rows = draft_rows, .conversations = conversations });
}

/// A command line that cannot be read: what is wrong with it on stderr, and exit status 2, so a script sees the mistake.
fn badUsage(comptime what: []const u8, args: anytype) noreturn {
    std.debug.print("permalloy: " ++ what ++ "\n`permalloy --help` lists the options.\n", args);
    std.process.exit(2);
}

/// The whole number `text` that `option` was given, from `least` to `most`.
fn whole(option: []const u8, text: []const u8, least: usize, comptime most: usize) std.math.IntFittingRange(0, most) {
    const n = std.fmt.parseInt(usize, text, 10) catch most + 1;
    if (n < least or n > most) badUsage("`{s}` takes a whole number from {d} to {d}, not `{s}`", .{ option, least, most, text });
    return @intCast(n);
}

/// A file that an option names must be there before the load, which takes seconds, not after it.
fn mustOpen(option: []const u8, path: []const u8) !void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = std.fmt.bufPrintSentinel(&buf, "{s}", .{path}, 0) catch return error.NameTooLong;
    if (os.statSize(z) != null) return;
    std.debug.print("{s}: cannot open {s}\n", .{ option, path });
    return error.FileNotFound;
}

/// Why `path` is no model to load, where its form alone tells; null: a .gguf file, or a pack's name to look for.
fn notModel(path: []const u8) ?[]const u8 {
    // The file's own name: a folder may be called after a part.
    const named = std.fs.path.basename(path);
    if (!std.mem.endsWith(u8, path, ".gguf")) {
        return if (std.mem.indexOfScalar(u8, path, '/') != null) "is a path, but not of a .gguf file: give the model's first .gguf file" else null;
    }
    const at = std.mem.lastIndexOf(u8, named, "-of-") orelse return null;
    const part = named[0..at];
    if (part.len < 6 or part[part.len - 6] != '-') return null;
    const n = std.fmt.parseInt(u32, part[part.len - 5 ..], 10) catch return null;
    return if (n == 1) null else "is not the first file of its model: give the one with -00001-of-, and the others are found beside it";
}

/// The product build reads few settings of the environment: one it passes over would leave its user measuring nothing.
fn warnOfSettings() void {
    if (model.bench) return;
    var at: usize = 0;
    while (std.c.environ[at]) |entry| : (at += 1) {
        const name = std.mem.sliceTo(std.mem.span(entry), '=');
        if (!std.mem.startsWith(u8, name, "PERMALLOY_")) continue;
        for ([_][]const u8{ "PERMALLOY_NO_WARM", "PERMALLOY_NO_COPY", "PERMALLOY_TIMING", "PERMALLOY_PROFILE" }) |read| {
            if (std.mem.eql(u8, name, read)) break;
        } else std.debug.print("{s} is set, but only the bench build reads it (docs/TUNING.md): no effect\n", .{name});
    }
}

/// The model at `named`, or the one models.zig picks, behind the API on `port`. `mmproj`: its
/// vision tower, else one found near it serves. `ple`: optional n-gram table GGUF override.
/// `ctx` null: as long a context as the memory holds.
fn serve(gpa: std.mem.Allocator, named: ?[]const u8, port: u16, ctx: ?usize, mtp: bool, vision_on: bool, mmproj: ?[]const u8, ple: ?[]const u8, opts: Opts) !void {
    if (named) |name| if (notModel(name)) |why| badUsage("{s} {s}", .{ name, why });
    warnOfSettings();
    if (vision_on) if (mmproj) |file| try mustOpen("--mmproj", file);
    if (model.weights_file) |file| try mustOpen("--weights", file);
    var folder: ?disk.Folder = if (opts.conversations) |dir| disk.Folder.open(dir) catch |e| {
        std.debug.print("--conversations: {f} {s}\n", .{ os.plain(dir), switch (e) {
            error.InUse => "is in use by another permalloy: each server needs a folder of its own",
            error.NotPrivate => "must be a folder of yours that no other account may write to (chmod 700)",
            else => "cannot be made or opened as a folder",
        } });
        return e;
    } else null;
    // A name that is not a .gguf file names a pack.
    const path = if (named != null and std.mem.endsWith(u8, named.?, ".gguf")) named.? else try models.pick(gpa, named);
    // The pack's name: its first file's, less the shard count and the extension.
    var pack = std.fs.path.stem(path);
    if (std.mem.indexOf(u8, pack, "-00001-of-")) |at| pack = pack[0..at];
    // Before the wait: the weights, the kernels and the first forward take seconds.
    const listener = http.listen(port) catch |e| {
        switch (e) {
            error.AddressInUse => std.debug.print("port {d} is taken by another program (or another permalloy): name a free one with --port\n", .{port}),
            error.PortNotAllowed => std.debug.print("port {d} is not allowed to this user: name one from 1024 up with --port\n", .{port}),
            else => {},
        }
        return e;
    };
    out("loading {s}\n", .{pack});
    var gate: Gate = .{};
    const t0 = os.nowNs();
    // Before any other thread: they inherit what this one blocks.
    if (folder != null) _ = try std.Thread.spawn(.{}, awaitEnd, .{ &gate, blockEnds() });
    // The API answers from the start, 503 until the model has loaded, as llama-server does: a client polls /health.
    const acceptor = try std.Thread.spawn(.{}, http.accept, .{ listener, &gate, Gate.handle });
    // The tower and the conversations kept (one a slot) take memory the context and the chunk are fitted around.
    const tower_file = if (vision_on) mmproj orelse try findTower(gpa, path) else null;
    const md = model.Model.load(gpa, path, ctx, mtp, ple, .{
        .conversations = opts.slots,
        .extra = if (tower_file) |file| os.fileSize(file) else 0,
        .warm_table = opts.warm_table,
    }) catch |e| {
        if (e == error.OutOfMemory) std.debug.print("not enough memory for this model with these options: a smaller --ctx, fewer --slots, --no-vision or a smaller pack (`permalloy models`) takes less\n", .{});
        return e;
    };
    if (md.chunk_rows < model.fit_chunk_rows) std.debug.print("little memory is left beside the model and its conversations, so a prompt is read only {d} tokens at a time: a smaller --ctx or fewer --slots leave more\n", .{md.chunk_rows});
    md.copy_drafts = opts.copy_drafts;
    md.draft_rows = opts.draft_rows;
    var phase = os.nowNs();
    try md.warm();
    if (os.setting("PERMALLOY_TIMING") != null) std.debug.print("timing load: build the forwards {d:.0} ms ({d} kernels compiled, {d:.0} ms compiling)\n", .{ os.msSince(phase), md.ker.compiled, @as(f64, @floatFromInt(md.ker.compile_ns)) / std.time.ns_per_ms });
    phase = os.nowNs();
    const f = &md.file;
    const tok = try tokenizer.Tokenizer.init(gpa, f);
    var server = api.Server{
        .tok = &tok,
        .md = md,
        .cache = .init(md),
        .model_name = f.getString("general.name") orelse pack,
        .temperature = @floatCast(f.getFloat("general.sampling.temp") orelse 1.0),
        // Some files say -1 for no top-k; 0 is that here.
        .top_k = @intCast(@max(0, f.getInt("general.sampling.top_k") orelse 0)),
        .top_p = @floatCast(f.getFloat("general.sampling.top_p") orelse 1.0),
        .eos = .{ try tok.special("<|im_end|>"), try tok.special("<|endoftext|>") },
        .marks = .{ try tok.special("<think>"), try tok.special("</think>"), try tok.special("<tool_call>"), try tok.special("</tool_call>") },
    };
    if (model.knob("PERMALLOY_REPLIES") != null) server.replies = .{ .gpa = std.heap.c_allocator };
    model.Model.loadPhase("tokenizer", &phase);
    md.turn_ends = server.eos;
    server.cache.count = opts.slots;
    try server.cache.warm(opts.slots);
    model.Model.loadPhase("first forwards of the conversations", &phase);
    if (tower_file) |file| {
        if (vision.Tower.load(gpa, md.dev, &md.ker, file, md.hp.dim)) |t| {
            server.tower = t;
            md.image_pad = try tok.special("<|image_pad|>");
        } else |e| {
            // One that only lay near the model may be another model's.
            if (mmproj != null) {
                std.debug.print("--mmproj: {s} does not load as this model's vision tower (--no-vision runs without one)\n", .{file});
                return e;
            }
            std.debug.print("{s}: not this model's vision tower ({s})\n", .{ file, @errorName(e) });
        }
    } else if (vision_on) std.debug.print("no images: there is no mmproj*.gguf beside the model or a folder up (--mmproj names one)\n", .{});
    model.Model.loadPhase("vision tower", &phase);
    if (folder) |*kept| {
        var id: disk.Identity = .{};
        try md.identify(&id);
        if (tower_file) |file| id.file("mmproj", file);
        kept.identity = id.final();
        server.restore(kept);
        server.folder = kept;
        model.Model.loadPhase("conversations from disk", &phase);
    }
    // The rule in force: PERMALLOY_LENIENT (bench) wins over --accept.
    const held = sample.share(0);
    var rule_buf: [128]u8 = undefined;
    const rule = if (held == 1) "exact draft acceptance" else try std.fmt.bufPrint(&rule_buf, "lenient draft acceptance {d} (lossy)", .{held});
    if (model.fast()) {
        std.debug.print("profile fast (lossy): {s}, output head {s}, dense tiles from {d} rows for the weights not packed, {d} rows a forward, draft runs cut under {d}, wide copy rounds of {d} rows (--profile exact turns these off)\n", .{
            rule, if (md.screen != null) @as([]const u8, "at 2 bits, the best ids again off the file's") else "q4_1", model.speed_profile.tile_min, model.speed_profile.rows, model.speed_profile.chain, model.speed_profile.wide,
        });
        if (model.bend_by != 0) std.debug.print("bent towards the drafts by up to {d} times where the best token has less than {d} (lossy, --bend)\n", .{ model.bend_by, model.bend_below });
    } else std.debug.print("profile exact: {s}\n", .{rule});
    out("permalloy: {f} on http://127.0.0.1:{d}/v1 ({d} token context, {s}, loaded in {d:.1} s)\n", .{
        os.plain(server.model_name), port, md.ctx, if (server.tower == null) "text only" else "text and images", os.msSince(t0) / 1000,
    });
    gate.server.store(&server, .release);
    acceptor.join();
}

/// `serve`'s switches: the API's slots, the n-gram table's sweep, drafts copied from the text, a decode forward's rows.
/// `conversations`: the folder they are kept in.
const Opts = struct { slots: usize, warm_table: bool, copy_drafts: bool, draft_rows: usize, conversations: ?[]const u8 };

/// The signals that tell a program to end, blocked for this thread and those it starts from here on: `awaitEnd` waits for them.
fn blockEnds() std.c.sigset_t {
    var set = std.posix.sigemptyset();
    for ([_]std.c.SIG{ .INT, .TERM, .HUP }) |sig| std.posix.sigaddset(&set, sig);
    std.posix.sigprocmask(std.c.SIG.BLOCK, &set, null);
    return set;
}

/// Waits to be told to end, and ends the server with its conversations saved. Told once more, it ends at once: a save cut
/// short leaves the file before it.
fn awaitEnd(gate: *Gate, signals: std.c.sigset_t) void {
    var set = signals;
    var sig: c_int = 0;
    _ = std.c.sigwait(&set, &sig);
    // Still loading: it has nothing that is not on disk.
    const server = gate.server.load(.acquire) orelse std.c._exit(0);
    std.debug.print("the server ends and saves its conversations; once more ends it at once\n", .{});
    const saves = std.Thread.spawn(.{}, struct {
        fn run(s: *api.Server) void {
            s.end(s.folder.?);
            // Not `exit`: what that runs may wait for the GPU.
            std.c._exit(0);
        }
    }.run, .{server}) catch std.c._exit(1);
    saves.detach();
    _ = std.c.sigwait(&set, &sig);
    std.c._exit(@intCast(128 + sig));
}

/// The API's connections: the server's once it has loaded, llama-server's 503 before.
const Gate = struct {
    server: std.atomic.Value(?*api.Server) = .init(null),

    fn handle(gate: *Gate, conn: *http.Conn) void {
        if (gate.server.load(.acquire)) |server| return server.handle(conn);
        // The request is read first: a socket closed with bytes unread is reset, and the client loses the answer.
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        _ = conn.read(arena.allocator()) catch |e| return api.unread(conn, arena.allocator(), e);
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
        .uint => |v| out("{f} = {d}\n", .{ os.plain(k), v }),
        .int => |v| out("{f} = {d}\n", .{ os.plain(k), v }),
        .float => |v| out("{f} = {d}\n", .{ os.plain(k), v }),
        .bool => |v| out("{f} = {}\n", .{ os.plain(k), v }),
        .string => |v| out("{f} = \"{f}\"{s}\n", .{ os.plain(k), os.plain(v[0..@min(v.len, 100)]), if (v.len > 100) "..." else "" }),
        .array => |v| {
            out("{f} = [{d} x {s}]", .{ os.plain(k), v.len, @tagName(v.elem_type) });
            if (v.elem_type != .string and v.elem_type != .bool and v.len <= 64) {
                for (0..v.len) |i| {
                    if (v.float(i)) |x| out(" {d}", .{x}) else if (v.int(i)) |x| out(" {d}", .{x}) else out(" ?", .{});
                }
            }
            out("\n", .{});
        },
    };
    for (f.tensors.keys(), f.tensors.values()) |name, t| {
        out("{f} [", .{os.plain(name)});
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

/// The CPU reference decoder as a service, for tests/vision.py: each stdin line `<tensor> <first row> <rows>` answers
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
/// printing a line for each position, which tests/model.py reads: position, token, then the top 5 `id:logprob`. A forward of more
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
