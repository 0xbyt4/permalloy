//! Zero-copy GGUF reader: every shard is mmapped; metadata strings, arrays and tensor data are slices into the maps.
//! Lifted from mlx-serve (src/sdk/quant/gguf/gguf.zig) and trimmed.
const std = @import("std");
const quants = @import("quants.zig");
const os = @import("os.zig");
const GgmlType = quants.GgmlType;

pub const Error = error{ BadMagic, UnsupportedVersion, Truncated, BadValueType, BadTensor, DuplicateKey } || std.mem.Allocator.Error;

const ValueType = enum(u32) { u8, i8, u16, i16, u32, i32, f32, bool, string, array, u64, i64, f64, _ };

fn scalarSize(t: ValueType) ?usize {
    return switch (t) {
        .u8, .i8, .bool => 1,
        .u16, .i16 => 2,
        .u32, .i32, .f32 => 4,
        .u64, .i64, .f64 => 8,
        else => null,
    };
}

pub const Array = struct {
    elem_type: ValueType,
    len: usize,
    /// Raw payload. Strings are (u64 len, bytes) back to back, walk them with `strings()`.
    bytes: []const u8,

    /// The strings, or null if the array holds another type: a file's array may hold anything.
    pub fn strings(self: Array) ?StringIterator {
        if (self.elem_type != .string) return null;
        return .{ .r = .{ .buf = self.bytes }, .left = self.len };
    }

    /// Element `i` of an array of floats; null past the end or for another type.
    pub fn float(self: Array, i: usize) ?f64 {
        return switch (self.at(i) orelse return null) {
            .float => |v| v,
            else => null,
        };
    }

    /// Element `i` of an array of integers (token types, eos id lists, ...); null past the end, for another type,
    /// or for a u64 past the i64 range.
    pub fn int(self: Array, i: usize) ?i64 {
        return (self.at(i) orelse return null).asInt();
    }

    fn at(self: Array, i: usize) ?Value {
        const sz = scalarSize(self.elem_type) orelse return null;
        if (i >= self.len) return null;
        var r = Reader{ .buf = self.bytes[i * sz ..] };
        return r.scalar(self.elem_type) catch unreachable; // the parse checked len * sz bytes
    }
};

pub const StringIterator = struct {
    r: Reader,
    left: usize,

    pub fn next(self: *StringIterator) ?[]const u8 {
        if (self.left == 0) return null;
        self.left -= 1;
        return self.r.string() catch unreachable; // validated at parse
    }
};

pub const Value = union(enum) {
    uint: u64,
    int: i64,
    float: f64,
    bool: bool,
    string: []const u8,
    array: Array,

    pub fn asInt(self: Value) ?i64 {
        return switch (self) {
            .uint => |v| std.math.cast(i64, v),
            .int => |v| v,
            else => null,
        };
    }
};

pub const Tensor = struct {
    /// ggml order: dims[0] is the row length (in_features for a linear).
    dims: [4]u64,
    n_dims: u32,
    ty: GgmlType,
    data: []const u8,
    /// The shard holding `data` and its byte offset there.
    shard: u32 = 0,
    offset: u64 = 0,

    pub fn elems(self: Tensor) u64 {
        var n: u64 = 1;
        for (self.dims[0..self.n_dims]) |d| n *= d;
        return n;
    }
};

const Reader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn take(self: *Reader, n: u64) Error![]const u8 {
        if (n > self.buf.len - self.pos) return error.Truncated;
        const s = self.buf[self.pos..][0..@intCast(n)];
        self.pos += s.len;
        return s;
    }

    fn num(self: *Reader, comptime T: type) Error!T {
        const bytes = try self.take(@sizeOf(T));
        return @bitCast(std.mem.readInt(@Int(.unsigned, @bitSizeOf(T)), bytes[0..@sizeOf(T)], .little));
    }

    fn string(self: *Reader) Error![]const u8 {
        return self.take(try self.num(u64));
    }

    fn scalar(self: *Reader, t: ValueType) Error!Value {
        return switch (t) {
            .u8 => .{ .uint = try self.num(u8) },
            .u16 => .{ .uint = try self.num(u16) },
            .u32 => .{ .uint = try self.num(u32) },
            .u64 => .{ .uint = try self.num(u64) },
            .i8 => .{ .int = try self.num(i8) },
            .i16 => .{ .int = try self.num(i16) },
            .i32 => .{ .int = try self.num(i32) },
            .i64 => .{ .int = try self.num(i64) },
            .f32 => .{ .float = try self.num(f32) },
            .f64 => .{ .float = try self.num(f64) },
            .bool => .{ .bool = (try self.num(u8)) != 0 },
            else => error.BadValueType,
        };
    }

    fn value(self: *Reader) Error!Value {
        const t: ValueType = @fromBackingInt(@intCast(try self.num(u32)));
        switch (t) {
            .string => return .{ .string = try self.string() },
            .array => {
                const et: ValueType = @fromBackingInt(@intCast(try self.num(u32)));
                const len = std.math.cast(usize, try self.num(u64)) orelse return error.Truncated;
                const start = self.pos;
                if (et == .string) {
                    for (0..len) |_| _ = try self.string();
                } else {
                    const sz = scalarSize(et) orelse return error.BadValueType;
                    _ = try self.take(std.math.mul(u64, sz, len) catch return error.Truncated);
                }
                return .{ .array = .{ .elem_type = et, .len = len, .bytes = self.buf[start..self.pos] } };
            },
            else => return self.scalar(t),
        }
    }
};

/// `general.architecture` of the GGUF at `path`, where the file opens with it as llama.cpp's do: all that a scan
/// of many files reads of each. `buf` holds the answer.
pub fn architecture(path: [*:0]const u8, buf: *[128]u8) ?[]const u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, buf, buf.len);
    if (n <= 0) return null;
    var r = Reader{ .buf = buf[0..@intCast(n)] };
    if (!std.mem.eql(u8, r.take(4) catch return null, "GGUF")) return null;
    _ = r.take(20) catch return null; // the version and the two counts
    if (!std.mem.eql(u8, r.string() catch return null, "general.architecture")) return null;
    const v = r.value() catch return null;
    return if (v == .string) v.string else null;
}

pub const Map = []align(std.heap.page_size_min) const u8;

pub const File = struct {
    arena: std.heap.ArenaAllocator,
    kv: std.StringHashMapUnmanaged(Value) = .empty,
    tensors: std.StringArrayHashMapUnmanaged(Tensor) = .empty,
    /// Every shard's mapping and path, the opened file first.
    maps: []Map = &.{},
    paths: []const [:0]const u8 = &.{},

    /// A split set's first shard (`<stem>-00001-of-0000N.gguf`) opens the whole set.
    pub fn open(allocator: std.mem.Allocator, path: []const u8) !File {
        return openWithPle(allocator, path, null);
    }

    /// Opens `path` and its remaining shards. When `ple` is given it replaces the last shard (or appends to a
    /// single-file GGUF); otherwise a missing final shard falls back to a shared `ngram/Qwen4-35B-A3B-ngram-*.gguf`
    /// beside the model or one directory up (as GSQ-RCO repos ship it).
    pub fn openWithPle(allocator: std.mem.Allocator, path: []const u8, ple: ?[]const u8) !File {
        return openSet(allocator, path, ple, true);
    }

    /// `open` for a search among many files: without a line about one that does not open.
    pub fn probe(allocator: std.mem.Allocator, path: []const u8) !File {
        return openSet(allocator, path, null, false);
    }

    fn openSet(allocator: std.mem.Allocator, path: []const u8, ple: ?[]const u8, say: bool) !File {
        var f = File{ .arena = std.heap.ArenaAllocator.init(allocator) };
        errdefer f.deinit();
        const a = f.arena.allocator();
        const first = mapFile(a, path) catch |e| return cannotOpen(say, e, path, "");
        // Before the parse can fail, so that `deinit` unmaps it.
        f.maps = try a.dupe(Map, &.{first.map});
        f.parse(first.map, 0) catch |e| return cannotRead(say, e, path);
        const count = std.math.cast(u32, f.getInt("split.count") orelse 1) orelse return cannotRead(say, error.BadSplit, path);
        // The count is the file's word: it must be the name's too before anything is made of it.
        var suffix_buf: [32]u8 = undefined;
        const suffix = std.fmt.bufPrint(&suffix_buf, "-00001-of-{d:0>5}.gguf", .{count}) catch return error.BadSplit;
        if (count > 1 and !std.mem.endsWith(u8, path, suffix)) {
            if (say) std.debug.print("{s} belongs to a pack of {d} files: name the first of them, under its own name, which ends in {s}\n", .{ path, count, suffix });
            return error.BadSplit;
        }
        const extra: usize = if (count <= 1 and ple != null) 1 else 0;
        const total = @max(count, 1) + extra;
        const maps = try a.alloc(Map, total);
        const paths = try a.alloc([:0]const u8, total);
        maps[0] = first.map;
        paths[0] = first.path;
        f.maps = maps[0..1];
        f.paths = paths[0..1];
        if (count <= 1) {
            if (ple) |ple_path| {
                const m = mapFile(a, ple_path) catch |e| return cannotOpen(say, e, ple_path, "");
                maps[1] = m.map;
                paths[1] = m.path;
                f.maps = maps[0..2];
                f.paths = paths[0..2];
                f.mergeShard(allocator, m.map, 1) catch |e| return cannotRead(say, e, ple_path);
            }
            return f;
        }
        const stem = path[0 .. path.len - suffix.len];
        for (1..count) |i| {
            const last = i + 1 == count;
            const m = if (last and ple != null)
                mapFile(a, ple.?) catch |e| return cannotOpen(say, e, ple.?, "")
            else blk: {
                const shard_path = try std.fmt.allocPrint(a, "{s}-{d:0>5}-of-{d:0>5}.gguf", .{ stem, i + 1, count });
                break :blk mapFile(a, shard_path) catch |e| {
                    // A sandbox may answer for a file that is not there as for one it does not let be read.
                    if ((e != error.FileNotFound and e != error.AccessDenied) or !last) return cannotOpen(say, e, shard_path, "");
                    const shared = try findPle(a, path) orelse
                        return cannotOpen(say, e, shard_path, ", and no n-gram table (ngram/*.gguf) beside it or one directory up; name the table with --ple");
                    break :blk mapFile(a, shared) catch |e2| return cannotOpen(say, e2, shared, "");
                };
            };
            maps[i] = m.map;
            paths[i] = m.path;
            f.maps = maps[0 .. i + 1];
            f.paths = paths[0 .. i + 1];
            f.mergeShard(allocator, m.map, @intCast(i)) catch |e| return cannotRead(say, e, m.path);
        }
        return f;
    }

    fn mergeShard(f: *File, allocator: std.mem.Allocator, map: Map, shard: u32) !void {
        const a = f.arena.allocator();
        var part = File{ .arena = std.heap.ArenaAllocator.init(allocator) };
        defer part.arena.deinit();
        try part.parse(map, shard);
        for (part.tensors.keys(), part.tensors.values()) |name, t| {
            const gop = try f.tensors.getOrPut(a, name);
            if (gop.found_existing) return error.DuplicateKey;
            gop.value_ptr.* = t;
        }
    }

    /// Searches for a shared PLE n-gram table beside `path` or one directory up (preferring Q8_0, then BF16).
    fn findPle(a: std.mem.Allocator, path: []const u8) !?[]const u8 {
        const candidates = [_][]const u8{
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
            "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
            "Qwen4-35B-A3B-ngram-Q8_0.gguf",
            "Qwen4-35B-A3B-ngram-BF16.gguf",
        };
        var dir = std.fs.path.dirname(path) orelse ".";
        for (0..2) |_| {
            for (candidates) |rel| {
                const full = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, rel }, 0);
                if (os.statSize(full) != null) return full;
            }
            const ngram_dir = try std.fmt.allocPrint(a, "{s}/ngram", .{dir});
            if (try os.onlyFile(a, ngram_dir, isTable, "--ple")) |found| return found;
            dir = std.fs.path.dirname(dir) orelse return null;
        }
        return null;
    }

    fn isTable(name: []const u8) bool {
        return std.mem.endsWith(u8, name, ".gguf") and std.mem.indexOf(u8, name, "ngram") != null;
    }

    /// Says which file did not open, and returns its error.
    fn cannotOpen(say: bool, e: anytype, path: []const u8, why: []const u8) @TypeOf(e) {
        if (say) std.debug.print("cannot open {s} ({s}){s}\n", .{ path, @errorName(e), why });
        return e;
    }

    /// Says which file is not what its place asks for, and returns the error.
    fn cannotRead(say: bool, e: anytype, path: []const u8) @TypeOf(e) {
        if (say) std.debug.print("cannot read {s} ({s}): {s}\n", .{ path, @errorName(e), switch (@as(anyerror, e)) {
            error.BadMagic => "not a GGUF file",
            error.UnsupportedVersion => "GGUF of a version this engine does not read",
            error.DuplicateKey => "a tensor or a setting is there twice; is it a part of another model?",
            error.OutOfMemory => "no memory left",
            else => "the file is damaged or did not arrive whole; download it again",
        } });
        return e;
    }

    fn mapFile(a: std.mem.Allocator, path: []const u8) !struct { map: Map, path: [:0]const u8 } {
        const z = try a.dupeSentinel(u8, path, 0);
        const fd = std.c.open(z, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        // A file that is there but may not be read (its mode, a sandbox) is not one that is missing.
        if (fd < 0) return switch (std.c.errno(fd)) {
            .ACCES, .PERM => error.AccessDenied,
            else => error.FileNotFound,
        };
        defer _ = std.c.close(fd); // the mapping outlives the fd
        const size = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (size < 0) return error.StatFailed;
        // std's mmap takes a length of nothing for a mistake of the program's: undefined in a build without checks.
        if (size == 0) return error.Truncated;
        return .{ .map = try std.posix.mmap(null, @intCast(size), .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0), .path = z };
    }

    /// Reads `bytes` (which must outlive the File) as shard `shard`, adding its metadata and tensors.
    pub fn parse(f: *File, bytes: []const u8, shard: u32) Error!void {
        const a = f.arena.allocator();
        var r = Reader{ .buf = bytes };
        if (!std.mem.eql(u8, try r.take(4), "GGUF")) return error.BadMagic;
        const version = try r.num(u32);
        if (version < 2 or version > 3) return error.UnsupportedVersion;
        const n_tensors = try r.num(u64);
        const n_kv = try r.num(u64);

        for (0..n_kv) |_| {
            const key = try r.string();
            const gop = try f.kv.getOrPut(a, key);
            if (gop.found_existing) return error.DuplicateKey;
            gop.value_ptr.* = try r.value();
        }

        const Pending = struct { name: []const u8, t: Tensor };
        // A tensor's entry takes at least its name's length, its dimension count, its type and its offset.
        const least_entry = 8 + 4 + 4 + 8;
        if (n_tensors > (bytes.len - r.pos) / least_entry) return error.Truncated;
        const pending = try a.alloc(Pending, @intCast(n_tensors));
        for (pending) |*p| {
            p.name = try r.string();
            p.t = .{ .dims = @splat(1), .n_dims = try r.num(u32), .ty = undefined, .data = &.{}, .shard = shard };
            if (p.t.n_dims > 4) return error.BadTensor;
            for (p.t.dims[0..p.t.n_dims]) |*d| d.* = try r.num(u64);
            p.t.ty = @fromBackingInt(@intCast(try r.num(u32)));
            p.t.offset = try r.num(u64);
            // `elems` and the loader's `elems / dims[0]` must hold for every tensor kept: no empty dimension, and a
            // count that fits in 64 bits.
            var count: u64 = 1;
            for (p.t.dims[0..p.t.n_dims]) |d| {
                if (d == 0) return error.BadTensor;
                count = std.math.mul(u64, count, d) catch return error.BadTensor;
            }
        }

        const alignment: u64 = if (f.kv.get("general.alignment")) |v| blk: {
            const given = v.asInt() orelse break :blk 32;
            // The format's own rule, and the kernels': they read a weight's blocks 8 bytes at a time.
            if (given <= 0 or @rem(given, 8) != 0) return error.BadTensor;
            break :blk @intCast(given);
        } else 32;
        const data_start = std.math.add(u64, r.pos, alignment - 1) catch return error.BadTensor;
        const data_at = data_start / alignment * alignment;

        for (pending) |p| {
            var t = p.t;
            if (t.offset % alignment != 0) return error.BadTensor;
            t.offset = std.math.add(u64, data_at, t.offset) catch return error.BadTensor;
            // A type we have no decoder for stays in the directory with no data, so the loader can name it.
            if (t.ty.inFile()) {
                if (t.dims[0] % t.ty.blockElems() != 0) return error.BadTensor;
                const size = std.math.mul(u64, t.elems() / t.ty.blockElems(), t.ty.blockBytes()) catch return error.Truncated;
                if (t.offset > bytes.len or size > bytes.len - t.offset) return error.Truncated;
                t.data = bytes[@intCast(t.offset)..][0..@intCast(size)];
            }
            const gop = try f.tensors.getOrPut(a, p.name);
            if (gop.found_existing) return error.DuplicateKey;
            gop.value_ptr.* = t;
        }
    }

    pub fn deinit(self: *File) void {
        for (self.maps) |m| std.posix.munmap(m);
        self.arena.deinit();
    }

    pub fn getString(self: *const File, key: []const u8) ?[]const u8 {
        const v = self.kv.get(key) orelse return null;
        return if (v == .string) v.string else null;
    }

    pub fn getInt(self: *const File, key: []const u8) ?i64 {
        return (self.kv.get(key) orelse return null).asInt();
    }

    pub fn getFloat(self: *const File, key: []const u8) ?f64 {
        const v = self.kv.get(key) orelse return null;
        return if (v == .float) v.float else null;
    }

    pub fn getArray(self: *const File, key: []const u8) ?Array {
        const v = self.kv.get(key) orelse return null;
        return if (v == .array) v.array else null;
    }

    /// First tensor whose type we have no decoder for, null when all are servable.
    pub fn firstUnsupportedTensor(self: *const File) ?[]const u8 {
        var it = self.tensors.iterator();
        while (it.next()) |e| if (!e.value_ptr.ty.inFile()) return e.key_ptr.*;
        return null;
    }
};

/// A GGUF made in memory for the tests: `kv` (key, i32 value) pairs, then f32 tensors by name, dims and data offset.
const TestTensor = struct { name: []const u8, dims: []const u64, offset: u64 = 0 };

fn testFile(kv: []const struct { []const u8, i32 }, tensors: []const TestTensor, n_tensors: ?u64, data: usize) ![]u8 {
    const gpa = std.testing.allocator;
    var b: std.ArrayList(u8) = .empty;
    errdefer b.deinit(gpa);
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
    try W.int(&b, u64, n_tensors orelse tensors.len);
    try W.int(&b, u64, kv.len);
    for (kv) |e| {
        try W.str(&b, e[0]);
        try W.int(&b, u32, @backingInt(ValueType.i32));
        try W.int(&b, i32, e[1]);
    }
    for (tensors) |t| {
        try W.str(&b, t.name);
        try W.int(&b, u32, @intCast(t.dims.len));
        for (t.dims) |d| try W.int(&b, u64, d);
        try W.int(&b, u32, @backingInt(GgmlType.f32));
        try W.int(&b, u64, t.offset);
    }
    while (b.items.len % 32 != 0) try b.append(gpa, 0);
    try b.appendNTimes(gpa, 0, data);
    return b.toOwnedSlice(gpa);
}

fn testParse(bytes: []const u8) Error!File {
    var f = File{ .arena = std.heap.ArenaAllocator.init(std.testing.allocator) };
    errdefer f.arena.deinit();
    try f.parse(bytes, 0);
    return f;
}

test "a pack's parts open as one; a missing, cut or wrongly named part ends the open with its error" {
    const gpa = std.testing.allocator;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const io = std.testing.io;
    const one = try testFile(&.{.{ "split.count", 2 }}, &.{.{ .name = "a", .dims = &.{4} }}, null, 16);
    defer gpa.free(one);
    const two = try testFile(&.{.{ "split.count", 2 }}, &.{.{ .name = "b", .dims = &.{4} }}, null, 16);
    defer gpa.free(two);
    var buf: [2][128]u8 = undefined;
    const first = try std.fmt.bufPrint(&buf[0], ".zig-cache/tmp/{s}/m-00001-of-00002.gguf", .{dir.sub_path});
    const second = try std.fmt.bufPrint(&buf[1], ".zig-cache/tmp/{s}/m-00002-of-00002.gguf", .{dir.sub_path});
    try dir.dir.writeFile(io, .{ .sub_path = "m-00001-of-00002.gguf", .data = one });
    try std.testing.expectError(error.FileNotFound, File.open(gpa, first));
    try dir.dir.writeFile(io, .{ .sub_path = "m-00002-of-00002.gguf", .data = two[0 .. two.len - 16] });
    try std.testing.expectError(error.Truncated, File.open(gpa, first));
    try std.testing.expectError(error.Truncated, File.probe(gpa, first));
    try dir.dir.writeFile(io, .{ .sub_path = "m-00002-of-00002.gguf", .data = one });
    try std.testing.expectError(error.DuplicateKey, File.open(gpa, first));
    try dir.dir.writeFile(io, .{ .sub_path = "m-00002-of-00002.gguf", .data = two });
    try std.testing.expectError(error.BadSplit, File.open(gpa, second));
    var f = try File.open(gpa, first);
    defer f.deinit();
    try std.testing.expectEqual(@as(usize, 2), f.tensors.count());
    try std.testing.expectEqual(@as(u32, 1), f.tensors.get("b").?.shard);
}

test "a well-formed tensor directory gives each tensor its bytes" {
    const bytes = try testFile(&.{}, &.{ .{ .name = "a", .dims = &.{ 4, 2 } }, .{ .name = "b", .dims = &.{4}, .offset = 32 } }, null, 48);
    defer std.testing.allocator.free(bytes);
    var f = try testParse(bytes);
    defer f.arena.deinit();
    try std.testing.expectEqual(@as(usize, 32), f.tensors.get("a").?.data.len);
    try std.testing.expectEqual(@as(usize, 16), f.tensors.get("b").?.data.len);
    try std.testing.expectEqual(@as(u64, 8), f.tensors.get("a").?.elems());
}

test "dimensions whose product overflows, or an empty dimension, are refused" {
    const wrap = try testFile(&.{}, &.{.{ .name = "w", .dims = &.{ 1 << 32, 1 << 32 } }}, null, 0);
    defer std.testing.allocator.free(wrap);
    try std.testing.expectError(error.BadTensor, testParse(wrap));
    const empty = try testFile(&.{}, &.{.{ .name = "w", .dims = &.{ 0, 4 } }}, null, 0);
    defer std.testing.allocator.free(empty);
    try std.testing.expectError(error.BadTensor, testParse(empty));
}

test "data past the end, a bad alignment, a repeated name and an impossible tensor count are refused" {
    const short = try testFile(&.{}, &.{.{ .name = "a", .dims = &.{8} }}, null, 16);
    defer std.testing.allocator.free(short);
    try std.testing.expectError(error.Truncated, testParse(short));
    const negative = try testFile(&.{.{ "general.alignment", -1 }}, &.{.{ .name = "a", .dims = &.{1} }}, null, 32);
    defer std.testing.allocator.free(negative);
    try std.testing.expectError(error.BadTensor, testParse(negative));
    const twice = try testFile(&.{}, &.{ .{ .name = "a", .dims = &.{1} }, .{ .name = "a", .dims = &.{1} } }, null, 32);
    defer std.testing.allocator.free(twice);
    try std.testing.expectError(error.DuplicateKey, testParse(twice));
    const many = try testFile(&.{}, &.{}, 1 << 60, 0);
    defer std.testing.allocator.free(many);
    try std.testing.expectError(error.Truncated, testParse(many));
}

test "a tensor off the file's alignment, an alignment that is no multiple of 8, and a type number of the engine's own are refused" {
    const gpa = std.testing.allocator;
    const off = try testFile(&.{}, &.{.{ .name = "a", .dims = &.{4}, .offset = 4 }}, null, 32);
    defer gpa.free(off);
    try std.testing.expectError(error.BadTensor, testParse(off));
    const one = try testFile(&.{.{ "general.alignment", 1 }}, &.{.{ .name = "a", .dims = &.{4} }}, null, 32);
    defer gpa.free(one);
    try std.testing.expectError(error.BadTensor, testParse(one));
    const eight = try testFile(&.{.{ "general.alignment", 8 }}, &.{.{ .name = "a", .dims = &.{4}, .offset = 8 }}, null, 32);
    defer gpa.free(eight);
    var f = try testParse(eight);
    defer f.arena.deinit();
    try std.testing.expectEqual(@as(usize, 16), f.tensors.get("a").?.data.len);
    // ggml's numbers go on past the types we decode: 40 and 42 in a file are ggml's, not `i4` and `i4s`.
    for ([_]GgmlType{ .i4, .i4s }) |ty| {
        const bytes = try testFile(&.{}, &.{.{ .name = "a", .dims = &.{256} }}, null, 1024);
        defer gpa.free(bytes);
        const at = std.mem.indexOf(u8, bytes, &.{ 'a', 1, 0, 0, 0 }).? + 5 + 8;
        std.mem.writeInt(u32, bytes[at..][0..4], @backingInt(ty), .little);
        var g = try testParse(bytes);
        defer g.arena.deinit();
        try std.testing.expectEqualStrings("a", g.firstUnsupportedTensor().?);
    }
}

test "an empty, an unreadable and a missing file are told apart, and one that does not parse leaves no mapping behind" {
    const gpa = std.testing.allocator;
    var name = "/tmp/permalloy-gguf-XXXXXX".*;
    const fd = struct {
        extern "c" fn mkstemp(template: [*:0]u8) c_int;
    }.mkstemp(&name);
    try std.testing.expect(fd >= 0);
    defer _ = std.c.unlink(&name);
    defer _ = std.c.close(fd);
    try std.testing.expectError(error.Truncated, File.open(gpa, &name));
    // Zeros without a block on the disk: 4096 mappings of 64 GB are twice the addresses that a process has.
    try std.testing.expectEqual(0, std.c.ftruncate(fd, 64 << 30));
    for (0..4096) |_| try std.testing.expectError(error.BadMagic, File.open(gpa, &name));
    try std.testing.expectEqual(0, std.c.fchmod(fd, 0));
    try std.testing.expectError(error.AccessDenied, File.open(gpa, &name));
    try std.testing.expectError(error.FileNotFound, File.open(gpa, "/tmp/permalloy-gguf-none"));
}

test "mutated and cut files parse or fail with an error, and their arrays read or give null" {
    const gpa = std.testing.allocator;
    // A seed with every kind of value: a string, arrays of integers, floats and strings, a u64 past i64, tensors.
    var seed: std.ArrayList(u8) = .empty;
    defer seed.deinit(gpa);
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
        fn key(list: *std.ArrayList(u8), k: []const u8, t: ValueType) !void {
            try str(list, k);
            try int(list, u32, @backingInt(t));
        }
    };
    try seed.appendSlice(gpa, "GGUF");
    try W.int(&seed, u32, 3);
    try W.int(&seed, u64, 2);
    try W.int(&seed, u64, 6);
    try W.key(&seed, "name", .string);
    try W.str(&seed, "seed");
    try W.key(&seed, "big", .u64);
    try W.int(&seed, u64, std.math.maxInt(u64));
    try W.key(&seed, "ints", .array);
    try W.int(&seed, u32, @backingInt(ValueType.i32));
    try W.int(&seed, u64, 3);
    for ([_]i32{ 4, -1, 7 }) |v| try W.int(&seed, i32, v);
    try W.key(&seed, "floats", .array);
    try W.int(&seed, u32, @backingInt(ValueType.f32));
    try W.int(&seed, u64, 2);
    for ([_]f32{ 0.5, 2 }) |v| try W.int(&seed, u32, @bitCast(v));
    try W.key(&seed, "words", .array);
    try W.int(&seed, u32, @backingInt(ValueType.string));
    try W.int(&seed, u64, 2);
    try W.str(&seed, "<a>");
    try W.str(&seed, "b");
    try W.key(&seed, "general.alignment", .u32);
    try W.int(&seed, u32, 32);
    for ([_][]const u8{ "t0", "t1" }, 0..) |name, i| {
        try W.str(&seed, name);
        try W.int(&seed, u32, 2);
        try W.int(&seed, u64, 32);
        try W.int(&seed, u64, 2);
        try W.int(&seed, u32, @backingInt(GgmlType.q8_0));
        try W.int(&seed, u64, i * 96);
    }
    while (seed.items.len % 32 != 0) try seed.append(gpa, 0);
    try seed.appendNTimes(gpa, 0, 96 + 68);
    {
        var f = try testParse(seed.items);
        defer f.arena.deinit();
        const ints = f.getArray("ints").?;
        try std.testing.expectEqual(@as(?i64, -1), ints.int(1));
        try std.testing.expectEqual(@as(?i64, null), ints.int(3));
        try std.testing.expectEqual(@as(?f64, null), ints.float(0));
        try std.testing.expectEqual(@as(?f64, 0.5), f.getArray("floats").?.float(0));
        try std.testing.expectEqual(@as(?i64, null), f.getArray("floats").?.int(0));
        try std.testing.expect(f.getArray("words").?.int(0) == null and f.getArray("ints").?.strings() == null);
        try std.testing.expectEqual(@as(?i64, null), f.getInt("big"));
        try std.testing.expectEqual(@as(usize, 68), f.tensors.get("t1").?.data.len);
    }

    var prng = std.Random.DefaultPrng.init(0x6767);
    const rng = prng.random();
    const buf = try gpa.alloc(u8, seed.items.len);
    defer gpa.free(buf);
    var parsed: usize = 0;
    for (0..20000) |round| {
        @memcpy(buf, seed.items);
        // Flip a few bytes (often in the header and directory, where the lengths and counts are), or write a large
        // length; then cut the file at a random point or keep it whole.
        for (0..rng.intRangeAtMost(usize, 1, 4)) |_| {
            const at = if (rng.boolean()) rng.uintLessThan(usize, 200) else rng.uintLessThan(usize, buf.len);
            buf[at] = switch (rng.uintLessThan(u8, 4)) {
                0 => rng.int(u8),
                1 => 0xff,
                2 => 0,
                else => buf[at] ^ (@as(u8, 1) << rng.int(u3)),
            };
        }
        const len = if (round % 3 == 0) rng.uintAtMost(usize, buf.len) else buf.len;
        var f = File{ .arena = std.heap.ArenaAllocator.init(gpa) };
        defer f.arena.deinit();
        f.parse(buf[0..len], 0) catch continue;
        parsed += 1;
        // What a reader of the file may then do: walk every array as each type, and every tensor's bytes.
        var it = f.kv.iterator();
        while (it.next()) |e| switch (e.value_ptr.*) {
            .array => |arr| {
                for (0..@min(arr.len + 1, 8)) |i| {
                    _ = arr.int(i);
                    _ = arr.float(i);
                }
                if (arr.strings()) |s| {
                    var words = s;
                    while (words.next()) |w| std.mem.doNotOptimizeAway(w.len);
                }
            },
            else => {},
        };
        var t = f.tensors.iterator();
        while (t.next()) |e| {
            const data = e.value_ptr.data;
            if (data.len > 0) std.mem.doNotOptimizeAway(data[0] +% data[data.len - 1]);
        }
    }
    // The mutations leave many files whole: the test reads arrays, not only refusals.
    try std.testing.expect(parsed > 1000);
}

test "a pack's n-gram table is the one named, else the one beside the model or a directory up; a table that repeats a tensor, and a choice of two, are refused" {
    const a = std.testing.allocator;
    const c = struct {
        extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
        extern "c" fn rmdir(path: [*:0]const u8) c_int;
    };
    var template = "/tmp/permalloy-pack-XXXXXX".*;
    const root = std.mem.span(c.mkdtemp(&template) orelse return error.SkipZigTest);
    defer _ = c.rmdir(root.ptr);
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const dir = try std.fmt.allocPrintSentinel(arena, "{s}/model", .{root}, 0);
    try std.testing.expectEqual(0, std.c.mkdir(dir, 0o755));
    defer _ = c.rmdir(dir);
    const Files = struct {
        fn put(path: [:0]const u8, kv: anytype, name: []const u8) !void {
            const bytes = try testFile(kv, &.{.{ .name = name, .dims = &.{4} }}, null, 16);
            defer std.testing.allocator.free(bytes);
            const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0o644));
            try std.testing.expect(fd >= 0);
            defer _ = std.c.close(fd);
            try std.testing.expectEqual(@as(isize, @intCast(bytes.len)), std.c.write(fd, bytes.ptr, bytes.len));
        }
        fn opens(path: []const u8, ple: ?[]const u8, name: []const u8) !void {
            var f = try File.openWithPle(std.testing.allocator, path, ple);
            defer f.deinit();
            try std.testing.expect(f.tensors.contains("trunk") and f.tensors.contains(name));
            try std.testing.expectEqual(2, f.maps.len);
            try std.testing.expectEqual(1, f.tensors.get(name).?.shard);
        }
    };
    const paths = [_][:0]const u8{
        try std.fmt.allocPrintSentinel(arena, "{s}/m-00001-of-00002.gguf", .{dir}, 0),
        try std.fmt.allocPrintSentinel(arena, "{s}/alone.gguf", .{dir}, 0),
        try std.fmt.allocPrintSentinel(arena, "{s}/named.gguf", .{root}, 0),
        try std.fmt.allocPrintSentinel(arena, "{s}/again.gguf", .{root}, 0),
        try std.fmt.allocPrintSentinel(arena, "{s}/Qwen4-35B-A3B-ngram-BF16.gguf", .{root}, 0),
        try std.fmt.allocPrintSentinel(arena, "{s}/Qwen4-35B-A3B-ngram-Q8_0.gguf", .{dir}, 0),
        try std.fmt.allocPrintSentinel(arena, "{s}/m-00002-of-00002.gguf", .{dir}, 0),
    };
    const split, const alone, const named, const again, const up, const beside, const own = paths;
    defer for (paths) |p| {
        _ = std.c.unlink(p);
    };
    try Files.put(split, &.{.{ "split.count", 2 }}, "trunk");
    try Files.put(alone, &.{}, "trunk");
    try Files.put(named, &.{}, "named");
    try Files.put(again, &.{}, "trunk");
    // One file: a table joins it only where one is named.
    var f = try File.openWithPle(a, alone, null);
    try std.testing.expectEqual(1, f.maps.len);
    f.deinit();
    try Files.opens(alone, named, "named");
    try std.testing.expectError(error.DuplicateKey, File.openWithPle(a, alone, again));
    // A split pack without its last part.
    try std.testing.expectError(error.FileNotFound, File.openWithPle(a, split, null));
    try Files.opens(split, named, "named");
    try Files.put(up, &.{}, "up");
    try Files.opens(split, null, "up");
    try Files.put(beside, &.{}, "beside");
    try Files.opens(split, null, "beside");
    try Files.put(own, &.{}, "own");
    try Files.opens(split, null, "own");
    try Files.opens(split, named, "named");
    // Not under a name of its own, but the only one that says ngram in the folder for them; then one of two.
    _ = std.c.unlink(own);
    _ = std.c.unlink(beside);
    _ = std.c.unlink(up);
    const folder = try std.fmt.allocPrintSentinel(arena, "{s}/ngram", .{dir}, 0);
    try std.testing.expectEqual(0, std.c.mkdir(folder, 0o755));
    const mine = try std.fmt.allocPrintSentinel(arena, "{s}/my-ngram.gguf", .{folder}, 0);
    const notes = try std.fmt.allocPrintSentinel(arena, "{s}/ngram.txt", .{folder}, 0);
    const other = try std.fmt.allocPrintSentinel(arena, "{s}/other-ngram.gguf", .{folder}, 0);
    defer {
        _ = std.c.unlink(mine);
        _ = std.c.unlink(other);
        _ = std.c.unlink(notes);
        _ = c.rmdir(folder);
    }
    try Files.put(mine, &.{}, "mine");
    try Files.put(notes, &.{}, "notes");
    try Files.opens(split, null, "mine");
    try Files.put(other, &.{}, "other");
    try std.testing.expectError(error.SeveralFiles, File.openWithPle(a, split, null));
}

test "the architecture is read off a file's first key, where that is what it holds" {
    var template = "/tmp/permalloy-arch-XXXXXX".*;
    const c = struct {
        extern "c" fn mkstemp(template: [*:0]u8) c_int;
    };
    const fd = c.mkstemp(&template);
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    defer _ = std.c.unlink(&template);
    const key = "general.architecture";
    const head = "GGUF\x03\x00\x00\x00" ++ @as([16]u8, @splat(0)) ++ "\x14" ++ @as([7]u8, @splat(0)) ++ key ++ "\x08\x00\x00\x00\x05" ++ @as([7]u8, @splat(0)) ++ "qwen4";
    var buf: [128]u8 = undefined;
    for ([_]struct { bytes: []const u8, want: ?[]const u8 }{
        .{ .bytes = head, .want = "qwen4" },
        .{ .bytes = head[0 .. head.len - 1], .want = null },
        .{ .bytes = "GGUX" ++ head[4..], .want = null },
        .{ .bytes = head[0..32] ++ "general.architecturx" ++ head[52..], .want = null },
        .{ .bytes = "", .want = null },
    }) |case| {
        try std.testing.expectEqual(0, std.c.ftruncate(fd, 0));
        try std.testing.expectEqual(@as(isize, @intCast(case.bytes.len)), std.c.pwrite(fd, case.bytes.ptr, case.bytes.len, 0));
        const got = architecture(&template, &buf);
        if (case.want) |w| try std.testing.expectEqualStrings(w, got.?) else try std.testing.expectEqual(null, got);
    }
}
