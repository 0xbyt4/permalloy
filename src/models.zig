//! The model to run when none is named: the best pack already on this Mac, else one of unsloth's or ISTA-DASLab's
//! GSQ-RCO packs, downloaded. A pack named (`permalloy UD-IQ2_XXS`) is the one on this Mac, or downloaded; `permalloy models`
//! lists them all.
const std = @import("std");
const gguf = @import("gguf.zig");
const metal = @import("gpu.zig");
const model = @import("model.zig");
const os = @import("os.zig");
const c = std.c;

const Source = struct {
    repo: []const u8,
    /// The revision the sizes below are of.
    revision: []const u8,
    tower: []const u8,
    tower_bytes: u64,
    /// When set, every pack from this source shares one PLE n-gram table at this repo-relative path and stores its
    /// first shard at the repo root instead of under `<name>/`.
    shared_ple: ?[]const u8 = null,
};

const unsloth = Source{
    .repo = "unsloth/Qwen4-35B-A3B-GGUF",
    .revision = "85a51187d937d87d799be9a10fa30732ee31432c",
    .tower = "mmproj-F16.gguf",
    .tower_bytes = 899283200,
};

const gsq_rco = Source{
    .repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    .revision = "38e9fe264223145a2c0b52e77d569da0a1161e9f",
    .tower = "mmproj-Qwen4-35B-A3B-BF16.gguf",
    .tower_bytes = 902822048,
    .shared_ple = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
};

/// What the GPU holds besides a pack's weights: the vision tower, and a conversation and a prefill chunk at the
/// least (the context is fitted to the memory left, model.zig `Fit`).
const reserve: u64 = @max(unsloth.tower_bytes, gsq_rco.tower_bytes) + (@as(u64, 1) << 30);
/// The pack the downloader suggests where the GPU holds it: the one this engine was measured with.
const measured = "GSQ-RCO-IQ3_XXS";

/// A pack and its shards' bytes, the last of them the n-gram table: that one is read from disk as it is needed,
/// the others the GPU holds.
const Pack = struct {
    source: *const Source = &unsloth,
    name: []const u8,
    shards: []const u64,

    fn weights(p: Pack) u64 {
        var sum: u64 = 0;
        for (p.shards[0 .. p.shards.len - 1]) |bytes| sum += bytes;
        return sum;
    }

    /// Bytes to download: the shards and the vision tower.
    fn total(p: Pack) u64 {
        var sum: u64 = p.source.tower_bytes;
        for (p.shards) |shard| sum += shard;
        return sum;
    }
};

/// `bytes` in GB of 10^9 bytes, as model pages and disks count them, to the nearest.
fn gb(bytes: u64) u64 {
    return (bytes + 500_000_000) / 1_000_000_000;
}

/// The same, but no more than there is: for memory and free space.
fn gbHeld(bytes: u64) u64 {
    return bytes / 1_000_000_000;
}

const packs = [_]Pack{
    .{ .name = "UD-IQ1_S", .shards = &.{ 9752076384, 11520258240 } },
    .{ .name = "UD-IQ1_M", .shards = &.{ 10825818208, 11520258240 } },
    .{ .name = "UD-IQ2_XXS", .shards = &.{ 11876524128, 11520258240 } },
    .{ .name = "UD-IQ2_XS", .shards = &.{ 12954108000, 11520258240 } },
    .{ .name = "UD-IQ2_S", .shards = &.{ 14020075616, 11520258240 } },
    .{ .name = "UD-IQ2_M", .shards = &.{ 15092736096, 11520258240 } },
    .{ .name = "UD-Q2_K_XL", .shards = &.{ 16161538144, 11520258240 } },
    .{ .name = "UD-IQ3_XXS", .shards = &.{ 17214963808, 11520258240 } },
    .{ .name = "UD-IQ3_S", .shards = &.{ 18288935008, 11520258240 } },
    .{ .name = "UD-Q3_K_XL", .shards = &.{ 19360743520, 11520258240 } },
    .{ .name = "UD-IQ4_XS", .shards = &.{ 20516282464, 11520258240 } },
    .{ .name = "UD-IQ4_NL", .shards = &.{ 21581766752, 11520258240 } },
    .{ .name = "UD-Q4_K_S", .shards = &.{ 22655508576, 11520258240 } },
    .{ .name = "UD-Q4_K_M", .shards = &.{ 23664328800, 11520258240 } },
    .{ .name = "UD-Q4_K_XL", .shards = &.{ 24719106144, 11520258240 } },
    .{ .name = "UD-Q5_K_S", .shards = &.{ 25898205792, 15360344256 } },
    .{ .name = "UD-Q5_K_M", .shards = &.{ 27017822816, 15360344256 } },
    .{ .name = "UD-Q5_K_XL", .shards = &.{ 27838636640, 15360344256 } },
    .{ .name = "UD-Q6_K", .shards = &.{ 29186981984, 21760487616 } },
    .{ .name = "UD-Q6_K_XL", .shards = &.{ 30450999392, 21760487616 } },
    .{ .name = "Q8_0", .shards = &.{ 38232743776, 21760487616 } },
    .{ .name = "UD-Q8_K_XL", .shards = &.{ 40530169952, 21760487616 } },
    .{ .name = "BF16", .shards = &.{ 36113704416, 35736365888, 40960917696 } },
    .{ .source = &gsq_rco, .name = "GSQ-RCO-IQ2_S", .shards = &.{ 13386391840, 21760487616 } },
    .{ .source = &gsq_rco, .name = "GSQ-RCO-Q2_K_XL", .shards = &.{ 14462927136, 21760487616 } },
    .{ .source = &gsq_rco, .name = "GSQ-RCO-IQ3_XXS", .shards = &.{ 15537914144, 21760487616 } },
    .{ .source = &gsq_rco, .name = "GSQ-RCO-IQ3_S", .shards = &.{ 16613949728, 21760487616 } },
};

/// Where packs are kept, under the home directory: permalloy's own, mlx-serve's, Hugging Face's
/// cache, and LM Studio's.
/// Not `~/Library`, `~/models`, or other volumes: opening those asks for permission.
const places = [_][]const u8{ ".permalloy/models", ".mlx-serve/models", ".cache/huggingface/hub", ".lmstudio/models", ".cache/lm-studio/models" };
/// Directories under a place a pack may lie: Hugging Face's cache has a file four down.
const depth = 4;

/// The first shard of the pack to run: pack `name`'s (one of `packs`, any case) if given, else the best on this
/// Mac; either downloaded now if this Mac has none.
pub fn pick(gpa: std.mem.Allocator, name: ?[]const u8) ![]const u8 {
    const scan = try look(gpa);
    const want = name orelse return scan.path orelse download(gpa, &scan);
    const pack = for (&packs) |*p| {
        if (std.ascii.eqlIgnoreCase(p.name, want)) break p;
    } else {
        os.out("No pack is named {s}: `permalloy models` lists them.\n", .{want});
        std.process.exit(1);
    };
    if (scan.has(pack.*)) |path| return path;
    os.out("{s} is not on this Mac: {d} GB to download.\n", .{ pack.name, gb(pack.total()) });
    if (!ask("Download it? [Y/n] ", "y")) std.process.exit(1);
    return fetch(gpa, scan.home, pack.*);
}

/// `permalloy models`: every pack, which this Mac has and which it can hold, and on a terminal one to download.
pub fn list(gpa: std.mem.Allocator) !void {
    const scan = try look(gpa);
    os.out("Packs of Qwen4-35B-A3B from huggingface.co/{s} and huggingface.co/{s};\nthis Mac's GPU can hold {d} GB.\n\n", .{ unsloth.repo, gsq_rco.repo, gbHeld(scan.budget) });
    show(&scan);
    if (c.isatty(0) == 0) return;
    if (choose(null)) |pack| _ = try fetch(gpa, scan.home, pack);
}

/// The packs under the places, a terminal told which directory is being walked.
fn look(gpa: std.mem.Allocator) !Scan {
    const home = std.mem.span(c.getenv("HOME") orelse return error.NoHome);
    const working_set: f64 = @floatFromInt((try metal.Device.init()).recommendedMaxWorkingSetSize());
    var scan = Scan{ .gpa = gpa, .home = home, .budget = @intFromFloat(working_set * model.working_set_share) };
    const tty = c.isatty(1) != 0;
    errdefer if (tty) os.out("\r\x1b[K", .{});
    for (places) |place| {
        const dir = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ home, place }, 0);
        looking(dir);
        try scan.walk(dir, depth);
    }
    if (tty) os.out("\r\x1b[K", .{});
    return scan;
}

/// On a terminal, the directory about to be walked, when it exists.
fn looking(dir: [:0]const u8) void {
    if (c.isatty(1) == 0) return;
    const d = c.opendir(dir) orelse return;
    _ = c.closedir(d);
    os.out("\rlooking in {s}\x1b[K", .{dir});
}

/// The packs of this model under the places walked, the best of them so far: the largest the GPU can hold, else
/// the smallest.
const Scan = struct {
    gpa: std.mem.Allocator,
    home: []const u8,
    budget: u64,
    path: ?[]const u8 = null,
    weights: u64 = 0,
    /// Every pack found.
    found: std.ArrayList([]const u8) = .empty,

    /// Where pack `p` is on this Mac, if it is: a first shard of its name.
    fn has(s: *const Scan, p: Pack) ?[]const u8 {
        var buf: [64]u8 = undefined;
        const mark = std.fmt.bufPrint(&buf, "-{s}-00001-of-", .{p.name}) catch return null;
        for (s.found.items) |path| {
            if (std.mem.indexOf(u8, std.fs.path.basename(path), mark) != null) return path;
        }
        return null;
    }

    fn walk(s: *Scan, dir: [:0]const u8, deeper: usize) !void {
        const d = c.opendir(dir) orelse return;
        defer _ = c.closedir(d);
        while (c.readdir(d)) |entry| {
            const name = std.mem.sliceTo(&entry.name, 0);
            // A file is a pack's first shard, or all of it; a folder (or a link to one) may hold some.
            const pack = std.mem.endsWith(u8, name, ".gguf") and !std.mem.startsWith(u8, name, "mmproj") and
                std.mem.indexOf(u8, name, "-ngram-") == null and
                (std.mem.indexOf(u8, name, "-of-") == null or std.mem.indexOf(u8, name, "-00001-of-") != null);
            const folder = !std.mem.endsWith(u8, name, ".gguf") and deeper > 0 and (entry.type == c.DT.DIR or entry.type == c.DT.LNK);
            if (name[0] == '.' or !(pack or folder)) continue;
            const path = try std.fmt.allocPrintSentinel(s.gpa, "{s}/{s}", .{ dir, name }, 0);
            if (pack) try s.offer(path) else try s.walk(path, deeper - 1);
        }
    }

    /// Takes the pack whose first shard is at `path` if it is this model's, whole, of tensor types the kernels
    /// decode, and better than the one held.
    fn offer(s: *Scan, path: [:0]const u8) !void {
        var buf: [128]u8 = undefined;
        if (!std.mem.eql(u8, gguf.architecture(path, &buf) orelse return, "qwen4exp")) return;
        var file = gguf.File.probe(s.gpa, path) catch return;
        defer file.deinit();
        if (file.firstUnsupportedTensor() != null) return;
        const table = file.tensors.get("per_layer_token_embd.weight") orelse return;
        try s.found.append(s.gpa, path);
        var weights: u64 = 0;
        for (file.maps, 0..) |map, shard| {
            if (shard != table.shard) weights += map.len;
        }
        const fits = weights + reserve <= s.budget;
        const held = s.path != null and s.weights + reserve <= s.budget;
        if (s.path == null or (fits and !held) or (fits == held and (weights > s.weights) == fits)) {
            s.path = path;
            s.weights = weights;
        }
    }
};

/// Lists unsloth's and ISTA-DASLab's GSQ-RCO packs against what the GPU can hold, and fetches the one chosen.
fn download(gpa: std.mem.Allocator, scan: *const Scan) ![]const u8 {
    os.out("No Qwen4-35B-A3B pack on this Mac. Available packs from huggingface.co/{s}\nand huggingface.co/{s}; this Mac's GPU can hold {d} GB.\n\n", .{ unsloth.repo, gsq_rco.repo, gbHeld(scan.budget) });
    show(scan);
    if (c.isatty(0) == 0) {
        os.out("\nName a model, or run permalloy in a terminal to download one.\n", .{});
        std.process.exit(1);
    }
    return fetch(gpa, scan.home, choose(suggest(scan.budget)) orelse std.process.exit(1));
}

/// The number of the pack to suggest to a GPU that can hold `budget` bytes: the measured one where it fits, else the
/// largest that does.
fn suggest(budget: u64) ?usize {
    var suggested: ?usize = null;
    for (packs, 1..) |pack, number| {
        if (pack.weights() + reserve > budget) continue;
        if (std.mem.eql(u8, pack.name, measured)) return number;
        if (suggested == null or pack.weights() > packs[suggested.? - 1].weights()) suggested = number;
    }
    return suggested;
}

/// Prints the packs, numbered, against what the GPU can hold and what this Mac has.
fn show(scan: *const Scan) void {
    for (packs, 1..) |pack, number| {
        const w = pack.weights();
        const fits = w + reserve <= scan.budget;
        os.out("  {d:>2}  {s:<16} {d:>3} GB disk ({d:>2} GB GPU)   {s:<13}{s}\n", .{
            number, pack.name, gb(pack.total()), gb(w), if (fits) "fits" else "does not fit", if (scan.has(pack) != null) "on this Mac" else "",
        });
    }
}

/// The pack whose number is typed, `suggested` on Enter alone; null at the input's end, or on Enter alone with
/// none suggested.
fn choose(suggested: ?usize) ?Pack {
    while (true) {
        if (suggested) |number| os.out("\nDownload which? [{d}, {s}] ", .{ number, packs[number - 1].name }) else os.out("\nDownload which? (Enter: none) ", .{});
        var line: [16]u8 = undefined;
        const n = c.read(0, &line, line.len);
        if (n <= 0) return null;
        const answer = std.mem.trim(u8, line[0..@intCast(n)], " \t\r\n");
        const number = if (answer.len == 0) suggested orelse return null else std.fmt.parseInt(usize, answer, 10) catch continue;
        if (number >= 1 and number <= packs.len) return packs[number - 1];
    }
}

/// Yes, from a terminal: Enter alone is `default`'s answer. No without a terminal.
fn ask(question: []const u8, default: []const u8) bool {
    if (c.isatty(0) == 0) return false;
    os.out("{s}", .{question});
    var line: [16]u8 = undefined;
    const n = c.read(0, &line, line.len);
    if (n <= 0) return false;
    const answer = std.mem.trim(u8, line[0..@intCast(n)], " \t\r\n");
    return std.ascii.startsWithIgnoreCase(if (answer.len == 0) default else answer, "y");
}

/// Fetches `pack` into ~/.permalloy/models: its vision tower, its shards and its n-gram table, a part file going on
/// where it stopped. The first shard's path.
fn fetch(gpa: std.mem.Allocator, home: []const u8, pack: Pack) ![]const u8 {
    const src = pack.source;
    const dir = try std.fmt.allocPrintSentinel(gpa, "{s}/.permalloy/models/{s}", .{ home, src.repo }, 0);
    // The tower first, the PLE n-gram table last: the pack is found on the next start once its last shard is here.
    var files: std.ArrayList(File) = .empty;
    try files.append(gpa, .{ .name = src.tower, .bytes = src.tower_bytes });
    for (pack.shards, 1..) |bytes, shard| {
        const name = if (src.shared_ple) |ple_name|
            if (shard == pack.shards.len) ple_name else try std.fmt.allocPrint(gpa, "Qwen4-35B-A3B-{s}-{d:0>5}-of-{d:0>5}.gguf", .{ pack.name, shard, pack.shards.len })
        else
            try std.fmt.allocPrint(gpa, "{s}/Qwen4-35B-A3B-{s}-{d:0>5}-of-{d:0>5}.gguf", .{ pack.name, pack.name, shard, pack.shards.len });
        try files.append(gpa, .{ .name = name, .bytes = bytes });
    }
    var missing: u64 = 0;
    for (files.items) |*file| {
        file.path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, file.name }, 0);
        file.part = try std.fmt.allocPrintSentinel(gpa, "{s}.part", .{file.path}, 0);
        if (size(file.path) != file.bytes) missing += file.bytes - @min(file.bytes, size(file.part) orelse 0);
    }
    for (files.items) |file| os.makeDirs(file.path);
    var disk: Statfs = undefined;
    if (statfs(dir, &disk) == 0 and disk.free() < missing) {
        os.out("{s} has {d} GB free and the pack needs {d} GB: make room, or make ~/.permalloy/models a link to a larger disk.\n", .{ dir, gbHeld(disk.free()), gb(missing) });
        std.process.exit(1);
    }
    for (files.items) |file| {
        if (size(file.path) == file.bytes) continue;
        os.out("\n{s}, {d:.1} GB\n", .{ file.name, @as(f64, @floatFromInt(file.bytes)) / 1e9 });
        if ((size(file.part) orelse 0) > file.bytes) _ = c.unlink(file.part);
        if (size(file.part) != file.bytes) {
            const url = try std.fmt.allocPrintSentinel(gpa, "https://huggingface.co/{s}/resolve/{s}/{s}", .{ src.repo, src.revision, file.name }, 0);
            // curl goes on where a part ends, and shows how far it is and how long it has to go.
            // https alone, redirects too: curl follows one to http otherwise, and no sum of the file is checked.
            const argv = [_:null]?[*:0]const u8{ "curl", "--proto", "=https", "--fail", "--location", "--continue-at", "-", "--output", file.part, url };
            const pid = c.fork();
            if (pid == 0) {
                _ = c.execve("/usr/bin/curl", &argv, c.environ);
                c._exit(127);
            }
            var status: c_int = 1;
            if (pid > 0) _ = c.waitpid(pid, &status, 0);
        }
        if (size(file.part) != file.bytes or c.rename(file.part, file.path) != 0) {
            os.out("{s} did not arrive whole: run permalloy again to go on with it.\n", .{file.name});
            std.process.exit(1);
        }
    }
    os.out("\n", .{});
    return files.items[1].path;
}

/// A file of the repo: where it goes, and where it is while it arrives.
const File = struct { name: []const u8, bytes: u64, path: [:0]u8 = undefined, part: [:0]u8 = undefined };

fn size(path: [*:0]const u8) ?u64 {
    return os.statSize(path);
}

/// The file system's free space: macOS's `struct statfs`, as far as the space; the rest is its names.
const Statfs = extern struct {
    bsize: u32,
    iosize: i32,
    blocks: u64,
    bfree: u64,
    bavail: u64,
    rest: [2136]u8,
    fn free(self: Statfs) u64 {
        return self.bavail * self.bsize;
    }
};
extern "c" fn statfs(path: [*:0]const u8, buf: *Statfs) c_int;

test "the downloader suggests the measured pack where it fits, else the largest that does" {
    const Case = struct { budget: u64, want: ?[]const u8 };
    const need = 15537914144 + reserve;
    for ([_]Case{
        .{ .budget = 0, .want = null },
        .{ .budget = 9752076384 + reserve - 1, .want = null },
        .{ .budget = 9752076384 + reserve, .want = "UD-IQ1_S" },
        // UD-IQ2_M, which comes before it in the list, fits too.
        .{ .budget = need, .want = measured },
        .{ .budget = need - 1, .want = "UD-IQ2_M" },
        // What a Mac with 48 GB gives, and one that holds every pack.
        .{ .budget = 30 << 30, .want = measured },
        .{ .budget = 400 << 30, .want = measured },
    }) |case| {
        const number = suggest(case.budget);
        if (case.want) |name| try std.testing.expectEqualStrings(name, packs[number.? - 1].name) else try std.testing.expectEqual(@as(?usize, null), number);
    }
}

test "sizes are in GB of 10^9 bytes, and what a Mac holds is not rounded up" {
    try std.testing.expectEqual(@as(u64, 38), gb(38201223808));
    try std.testing.expectEqual(@as(u64, 16), gb(15537914144));
    try std.testing.expectEqual(@as(u64, 15), gbHeld(15999999999));
}
