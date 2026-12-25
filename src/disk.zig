//! Conversations on disk (`--conversations DIR`): a folder with one file a slot, which outlives the server. What a slot's
//! file holds is the caller's (`state.Cache.save`): a short `meta` and the long `parts`, the slot's own buffers, written from
//! where they lie and read back into place, so that no second copy of them is made.
//!
//! A file: `Head`, the meta, the sum of every piece of the parts, zeros up to a whole `page`, then the parts, each from a
//! whole page on. The parts' lengths are not in the file: the reader works them out from the meta, and the file must be
//! as long as they make it. The sums find a file that was cut or changed by accident. They keep nobody out who may write to
//! the folder: that is what its owner and its rights are looked at for (`Folder.open`), and the caller checks what the meta says.
//!
//! A file is written under another name and gets its own once it is whole and on the disk, so a save that ends early, also in
//! a power cut, leaves the file before it, or none.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const c = std.c;
const Sum = std.hash.XxHash3;

/// macOS's page: a part that starts at one, in the file and in memory, goes past the file cache (`uncached`).
const page = 16 << 10;
/// What one thread writes or reads and sums at a time.
const piece = 8 << 20;
/// Whose files are looked for (`state.max_slots`).
pub const files = 4;
/// Bytes that a save leaves free on the disk.
pub const default_spare: u64 = 5_000_000_000;

const Head = extern struct {
    magic: [8]u8 = magic_now,
    /// What wrote it (`Identity`).
    identity: [32]u8,
    /// Bytes of the meta, and the pieces of the parts.
    meta: u64,
    pieces: u64,
    /// Of this head with 0 here, the meta and the pieces' sums.
    sum: u64 = 0,

    const magic_now = "PMLYCNV1".*;
};

pub const Folder = struct {
    /// Open, and locked for this process alone.
    fd: c.fd_t,
    /// What this server is: a file of another is refused. Set before the first `write` or `read`.
    identity: [32]u8 = @splat(0),
    spare: u64 = default_spare,
    /// Where it is, for `stay`.
    path: [std.fs.max_path_bytes:0]u8,

    /// The folder at `path`, made for its owner alone where there is none. error.NotPrivate: it is another account's, or others
    /// may write to it, or an access control list gives somebody a right to it. error.InUse: another server has it.
    pub fn open(path: []const u8) !Folder {
        var f = Folder{ .fd = -1, .path = undefined };
        const z = std.fmt.bufPrintSentinel(&f.path, "{s}", .{path}, 0) catch return error.NameTooLong;
        os.makeDirs(z);
        _ = c.mkdir(z, 0o700);
        const fd = c.open(z, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(c.mode_t, 0));
        if (fd < 0) return error.CannotOpen;
        errdefer _ = c.close(fd);
        _ = try private(fd);
        if (c.flock(fd, c.LOCK.EX | c.LOCK.NB) != 0) return if (c.errno(-1) == .AGAIN) error.InUse else error.CannotLock;
        f.fd = fd;
        // What a save left that did not come to its end.
        for (0..files) |slot| _ = c.unlinkat(fd, &name(slot, ".part"), 0);
        return f;
    }

    pub fn close(f: Folder) void {
        _ = c.close(f.fd);
    }

    /// Makes the folder again where it is gone from its path: macOS may empty a caches folder, and what is written to a folder
    /// that was removed is lost.
    fn stay(f: *Folder) !void {
        const path = std.mem.sliceTo(&f.path, 0);
        var there: c.Stat = undefined;
        var ours: c.Stat = undefined;
        if (c.fstatat(c.AT.FDCWD, path, &there, 0) == 0 and c.fstat(f.fd, &ours) == 0 and there.dev == ours.dev and there.ino == ours.ino) return;
        const new = try open(path);
        f.close();
        f.fd = new.fd;
    }

    /// Whether slot `slot` has a file.
    pub fn has(f: *Folder, slot: usize) !bool {
        try f.stay();
        var st: c.Stat = undefined;
        return c.fstatat(f.fd, &name(slot, ""), &st, c.AT.SYMLINK_NOFOLLOW) == 0;
    }

    /// Writes slot `slot`'s file in the place of the one before, and gives its bytes. On an error that one stays as it is.
    pub fn write(f: *Folder, slot: usize, meta: []const u8, parts: []const []const u8) !u64 {
        try f.stay();
        const gpa = std.heap.c_allocator;
        const sums = try gpa.alloc(u64, piecesOf(parts));
        defer gpa.free(sums);
        const from = std.mem.alignForward(u64, @sizeOf(Head) + meta.len + sums.len * 8, page);
        const total = lengthOf(from, parts);
        if (try freeOn(f.fd) < total +| f.spare) return error.NoSpaceLeft;
        const part = name(slot, ".part");
        _ = c.unlinkat(f.fd, &part, 0);
        const fd = c.openat(f.fd, &part, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0o600));
        if (fd < 0) return failure();
        errdefer _ = c.unlinkat(f.fd, &part, 0);
        {
            defer _ = c.close(fd);
            uncached(fd);
            try run(.write, fd, from, parts, sums);
            var head = Head{ .identity = f.identity, .meta = meta.len, .pieces = sums.len };
            head.sum = sumOf(head, meta, sums);
            try writeAt(fd, 0, std.mem.asBytes(&head));
            try writeAt(fd, @sizeOf(Head), meta);
            try writeAt(fd, @sizeOf(Head) + meta.len, std.mem.sliceAsBytes(sums));
            // The last part may end short of where the pages before it do, or be empty.
            if (c.ftruncate(fd, @intCast(total)) != 0) return failure();
            // Before the rename: after a power cut the name must not stand for bytes that never came to the disk.
            try settle(fd);
        }
        if (c.renameat(f.fd, &part, f.fd, &name(slot, "")) != 0) return failure();
        // The new name. Should it not come to the disk, the file before it is there whole.
        settle(f.fd) catch {};
        return total;
    }

    /// Slot `slot`'s file, its meta read and whole; null: there is none. error.OtherServer: another build, model, context or
    /// set of options wrote it (`identity`). error.Damaged: it is cut, changed or no such file. `most`: a longer meta is
    /// none.
    pub fn read(f: *const Folder, slot: usize, most: usize) !?File {
        const gpa = std.heap.c_allocator;
        const fd = c.openat(f.fd, &name(slot, ""), .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true }, @as(c.mode_t, 0));
        if (fd < 0) return if (c.errno(-1) == .NOENT) null else error.CannotOpen;
        errdefer _ = c.close(fd);
        const st = try private(fd);
        if (st.mode & c.S.IFMT != c.S.IFREG) return error.Damaged;
        const size: u64 = @intCast(st.size);
        var head: Head = undefined;
        if (size < @sizeOf(Head) or !os.readAt(fd, 0, std.mem.asBytes(&head))) return error.Damaged;
        if (!std.mem.eql(u8, &head.magic, &Head.magic_now)) return error.Damaged;
        if (!std.mem.eql(u8, &head.identity, &f.identity)) return error.OtherServer;
        if (head.meta > most or head.meta > size or head.pieces > size / 8 or @sizeOf(Head) + head.meta + head.pieces * 8 > size) return error.Damaged;
        // Its fields are read in place: a whole number of 8 bytes, at an address of such.
        const meta = try gpa.alignedAlloc(u8, .@"8", @intCast(head.meta));
        errdefer gpa.free(meta);
        const sums = try gpa.alloc(u64, @intCast(head.pieces));
        errdefer gpa.free(sums);
        if (!os.readAt(fd, @sizeOf(Head), meta) or !os.readAt(fd, @sizeOf(Head) + head.meta, std.mem.sliceAsBytes(sums))) return error.Damaged;
        if (sumOf(head, meta, sums) != head.sum) return error.Damaged;
        uncached(fd);
        return .{ .fd = fd, .size = size, .meta = meta, .sums = sums };
    }

    /// Slot `slot`'s file is gone after this, whoever wrote it, or it is an error. False: there was none.
    pub fn remove(f: *const Folder, slot: usize) !bool {
        if (c.unlinkat(f.fd, &name(slot, ""), 0) != 0) return if (c.errno(-1) == .NOENT) false else error.CannotRemove;
        settle(f.fd) catch {};
        return true;
    }
};

/// A file `Folder.read` opened.
pub const File = struct {
    fd: c.fd_t,
    size: u64,
    meta: []align(8) const u8,
    sums: []u64,

    /// Whether the file is as long as `parts` of these lengths make it: before memory is taken for them.
    pub fn holds(f: File, lengths: []const u64) bool {
        var at = f.start();
        var pieces: u64 = 0;
        for (lengths) |len| {
            // No sum below runs over: each length is under the file's.
            if (len > f.size) return false;
            pieces += std.math.divCeil(u64, len, piece) catch unreachable;
            if (len == 0) continue;
            at = std.mem.alignForward(u64, at, page) + len;
            if (at > f.size) return false;
        }
        return at == f.size and pieces == f.sums.len;
    }

    /// Fills `parts`, whose lengths `holds` was asked about. On an error they hold anything.
    pub fn fill(f: File, parts: []const []u8) !void {
        if (piecesOf(parts) != f.sums.len) return error.Damaged;
        try run(.read, f.fd, f.start(), parts, f.sums);
    }

    fn start(f: File) u64 {
        return std.mem.alignForward(u64, @sizeOf(Head) + f.meta.len + f.sums.len * 8, page);
    }

    pub fn close(f: File) void {
        std.heap.c_allocator.free(f.meta);
        std.heap.c_allocator.free(f.sums);
        _ = c.close(f.fd);
    }
};

/// What a server is, for `Folder.identity`: all that decides the numbers its model makes, a named value after another.
pub const Identity = struct {
    h: std.crypto.hash.sha2.Sha256 = .init(.{}),

    pub fn add(id: *Identity, what: []const u8, bytes: []const u8) void {
        for ([_][]const u8{ what, bytes }) |b| {
            id.h.update(std.mem.asBytes(&@as(u64, b.len)));
            id.h.update(b);
        }
    }

    /// The file at `path` by its length, when it was last written, and `samples` of its bytes from end to end: to read all of
    /// a model's would take longer than the prompt that a file saves. None there counts too.
    pub fn file(id: *Identity, what: []const u8, path: []const u8) void {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const z = std.fmt.bufPrintSentinel(&buf, "{s}", .{path}, 0) catch return id.add(what, "none");
        const fd = c.open(z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(c.mode_t, 0));
        if (fd < 0) return id.add(what, "none");
        defer _ = c.close(fd);
        var st: c.Stat = undefined;
        if (c.fstat(fd, &st) != 0) return id.add(what, "none");
        const size: u64 = @intCast(st.size);
        id.add(what, std.mem.asBytes(&[_]i64{ st.size, st.mtimespec.sec, st.mtimespec.nsec }));
        for (0..samples) |i| {
            var block: [4096]u8 = undefined;
            const len: usize = @intCast(@min(size, block.len));
            // A sample that cannot be read is one of zeros: the load has read the file, or will say why not.
            if (!os.readAt(fd, (size - len) * i / (samples - 1), block[0..len])) @memset(&block, 0);
            id.add("sample", block[0..len]);
        }
    }

    const samples = 64;

    pub fn final(id: *Identity) [32]u8 {
        return id.h.finalResult();
    }
};

fn name(slot: usize, comptime end: []const u8) [("conversation-0" ++ end).len:0]u8 {
    var n = ("conversation-0" ++ end).*;
    n[n.len - end.len - 1] += @intCast(slot);
    return n;
}

/// The file or folder open as `fd`, which must be this user's, with no right for others to write to it and no access control
/// list that allows anybody anything: a file made in a folder can take over its list. An entry that denies, as macOS puts on
/// a home's own folders, takes no right away from this check.
fn private(fd: c.fd_t) !c.Stat {
    var st: c.Stat = undefined;
    if (c.fstat(fd, &st) != 0) return error.CannotOpen;
    if (st.uid != c.getuid() or st.mode & 0o022 != 0 or try allows(fd)) return error.NotPrivate;
    return st;
}

/// Whether the access control list of `fd` has an entry that allows something.
fn allows(fd: c.fd_t) !bool {
    // <sys/acl.h>
    const lib = struct {
        extern "c" fn acl_get_fd_np(fd: c.fd_t, kind: c_int) ?*anyopaque;
        extern "c" fn acl_get_entry(acl: *anyopaque, which: c_int, entry: *?*anyopaque) c_int;
        extern "c" fn acl_get_tag_type(entry: ?*anyopaque, tag: *c_int) c_int;
        extern "c" fn acl_free(acl: *anyopaque) c_int;
        const extended = 0x100;
        const first = 0;
        const next = -1;
        const deny = 2;
    };
    // None, or a disk that knows none.
    const acl = lib.acl_get_fd_np(fd, lib.extended) orelse return switch (c.errno(-1)) {
        .NOENT, .OPNOTSUPP => false,
        else => error.CannotOpen,
    };
    defer _ = lib.acl_free(acl);
    var entry: ?*anyopaque = null;
    var which: c_int = lib.first;
    while (lib.acl_get_entry(acl, which, &entry) == 0) : (which = lib.next) {
        var tag: c_int = 0;
        if (lib.acl_get_tag_type(entry, &tag) != 0 or tag != lib.deny) return true;
    }
    return false;
}

/// Returns once what was written to `fd` is on the disk itself, and not only in its cache, where the disk can say so.
fn settle(fd: c.fd_t) !void {
    if (builtin.is_test and test_unsettled) return error.WriteFailed;
    if (c.fcntl(fd, c.F.FULLFSYNC, @as(c_int, 0)) != 0 and c.fsync(fd) != 0) return failure();
}
/// A test's disk that fails as it is told to keep what it has.
var test_unsettled = false;

/// What goes to the disk or comes from it does not push the model's n-gram table out of the file cache.
fn uncached(fd: c.fd_t) void {
    _ = c.fcntl(fd, c.F.NOCACHE, @as(c_int, 1));
}

/// The bytes that this user may still write on the disk of `fd`.
fn freeOn(fd: c.fd_t) !u64 {
    // <sys/statvfs.h>
    const Statvfs = extern struct { bsize: c_ulong, frsize: c_ulong, blocks: u32, bfree: u32, bavail: u32, files: u32, ffree: u32, favail: u32, fsid: c_ulong, flag: c_ulong, namemax: c_ulong };
    const lib = struct {
        extern "c" fn fstatvfs(fd: c.fd_t, to: *Statvfs) c_int;
    };
    var st: Statvfs = undefined;
    if (lib.fstatvfs(fd, &st) != 0) return failure();
    return @as(u64, st.bavail) * st.frsize;
}

fn failure() error{ NoSpaceLeft, AccessDenied, WriteFailed } {
    return switch (c.errno(-1)) {
        .NOSPC, .DQUOT => error.NoSpaceLeft,
        .ACCES, .PERM, .ROFS => error.AccessDenied,
        else => error.WriteFailed,
    };
}

fn writeAt(fd: c.fd_t, at: u64, bytes: []const u8) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = c.pwrite(fd, bytes.ptr + done, bytes.len - done, @intCast(at + done));
        if (n < 0 and c.errno(n) == .INTR) continue;
        if (n <= 0) return failure();
        done += @intCast(n);
    }
}

fn sumOf(head: Head, meta: []const u8, sums: []const u64) u64 {
    var h = Sum.init(0);
    var own = head;
    own.sum = 0;
    h.update(std.mem.asBytes(&own));
    h.update(meta);
    h.update(std.mem.sliceAsBytes(sums));
    return h.final();
}

fn piecesOf(parts: anytype) usize {
    var n: usize = 0;
    for (parts) |p| n += std.math.divCeil(usize, p.len, piece) catch unreachable;
    return n;
}

fn lengthOf(from: u64, parts: []const []const u8) u64 {
    var at = from;
    for (parts) |p| if (p.len > 0) {
        at = std.mem.alignForward(u64, at, page) + p.len;
    };
    return at;
}

const Way = enum { write, read };

/// Every piece of `parts` between memory and the file open as `fd`, from byte `from` on, over all the CPUs. Writing sets the
/// pieces' `sums`, reading holds them to these.
fn run(comptime way: Way, fd: c.fd_t, from: u64, parts: if (way == .write) []const []const u8 else []const []u8, sums: []u64) !void {
    const Bytes = if (way == .write) []const u8 else []u8;
    const Piece = struct { bytes: Bytes, at: u64 };
    const Job = struct {
        fd: c.fd_t,
        pieces: []const Piece,
        sums: []u64,
        failed: os.Mutex = .{},
        why: ?anyerror = null,

        fn one(ctx: ?*anyopaque, i: usize) callconv(.c) void {
            const j: *@This() = @ptrCast(@alignCast(ctx));
            j.move(i) catch |e| {
                j.failed.lock();
                defer j.failed.unlock();
                j.why = e;
            };
        }

        fn move(j: *@This(), i: usize) !void {
            const p = j.pieces[i];
            if (way == .write) {
                j.sums[i] = Sum.hash(0, p.bytes);
                return writeAt(j.fd, p.at, p.bytes);
            }
            if (!os.readAt(j.fd, p.at, p.bytes) or Sum.hash(0, p.bytes) != j.sums[i]) return error.Damaged;
        }
    };
    const gpa = std.heap.c_allocator;
    const pieces = try gpa.alloc(Piece, sums.len);
    defer gpa.free(pieces);
    var n: usize = 0;
    var at = from;
    for (parts) |p| {
        if (p.len == 0) continue;
        at = std.mem.alignForward(u64, at, page);
        var done: usize = 0;
        while (done < p.len) : (done += piece) {
            pieces[n] = .{ .bytes = p[done..@min(done + piece, p.len)], .at = at + done };
            n += 1;
        }
        at += p.len;
    }
    var job = Job{ .fd = fd, .pieces = pieces, .sums = sums };
    os.parallelFor(pieces.len, &job, Job.one);
    if (job.why) |e| return e;
}

const testing = std.testing;

/// A folder of a test's own, at `path` from here.
const TestFolder = struct {
    dir: testing.TmpDir,
    buf: [128]u8 = undefined,

    fn path(t: *TestFolder, end: []const u8) [:0]const u8 {
        return std.fmt.bufPrintSentinel(&t.buf, ".zig-cache/tmp/{s}/{s}", .{ t.dir.sub_path, end }, 0) catch unreachable;
    }

    fn there(t: *TestFolder, end: []const u8) bool {
        return c.access(t.path(end), 0) == 0;
    }
};

const test_file = "kept/conversation-1";

fn testFill(bytes: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(bytes);
}

test "a file gives back its meta and every byte of its parts, and stands in the place of the one before" {
    const a = testing.allocator;
    var t = TestFolder{ .dir = testing.tmpDir(.{}) };
    defer t.dir.cleanup();
    var f = try Folder.open(t.path("kept"));
    defer f.close();
    f.spare = 0;
    f.identity = @splat(7);
    try testing.expectEqual(null, try f.read(1, 100));
    // None, one byte, whole pages, a piece and a bit.
    const lengths = [_]usize{ 1, 0, page, piece + 5, 0, 3 * page + 1, 0 };
    var parts: [lengths.len][]u8 = undefined;
    var back: [lengths.len][]u8 = undefined;
    for (&parts, &back, lengths) |*p, *b, n| {
        p.* = try a.alloc(u8, n);
        b.* = try a.alloc(u8, n);
    }
    defer for (parts, back) |p, b| {
        a.free(p);
        a.free(b);
    };
    for ([_][]const u8{ "sixteen bytes it", "" }, 0..) |meta, seed| {
        for (parts, 0..) |p, i| testFill(p, seed * 100 + i);
        const bytes = try f.write(1, meta, &parts);
        try testing.expectEqual(bytes, os.fileSize(t.path(test_file)));
        try testing.expect(!t.there("kept/conversation-1.part"));
        const got = (try f.read(1, 100)).?;
        defer got.close();
        try testing.expectEqualStrings(meta, got.meta);
        var sizes: [lengths.len]u64 = undefined;
        for (&sizes, lengths) |*s, n| s.* = n;
        try testing.expect(got.holds(&sizes));
        try got.fill(&back);
        for (parts, back) |p, b| try testing.expectEqualSlices(u8, p, b);
        // Lengths that are not the file's, also ones whose sum runs over.
        sizes[3] += page;
        try testing.expect(!got.holds(&sizes));
        sizes[3] = std.math.maxInt(u64);
        try testing.expect(!got.holds(&sizes));
        try testing.expect(!got.holds(&.{}));
        try testing.expectError(error.Damaged, got.fill(back[0..2]));
    }
    // The user's alone, whatever the shell's umask.
    var st: c.Stat = undefined;
    try testing.expectEqual(0, c.fstatat(f.fd, "conversation-1", &st, 0));
    try testing.expectEqual(0o600, st.mode & 0o777);
    try testing.expectEqual(0, c.fstat(f.fd, &st));
    try testing.expectEqual(0o700, st.mode & 0o777);
    try testing.expect(try f.has(1));
    try testing.expect(try f.remove(1));
    try testing.expect(!t.there(test_file));
    try testing.expect(!try f.has(1));
    try testing.expect(!try f.remove(1));
}

test "a folder that is gone from its path is made again, private and locked, for the next file" {
    var t = TestFolder{ .dir = testing.tmpDir(.{}) };
    defer t.dir.cleanup();
    var f = try Folder.open(t.path("kept"));
    defer f.close();
    f.spare = 0;
    f.identity = @splat(7);
    _ = try f.write(1, "the first", &.{"part"});
    // Emptied, folder and all.
    _ = try f.remove(1);
    try testing.expectEqual(0, c.rmdir(t.path("kept")));
    try testing.expect(!try f.has(1));
    try testing.expectError(error.InUse, Folder.open(t.path("kept")));
    try testing.expectEqual(0, c.rmdir(t.path("kept")));
    _ = try f.write(1, "the second", &.{"part"});
    var st: c.Stat = undefined;
    try testing.expectEqual(0, c.fstatat(c.AT.FDCWD, t.path("kept"), &st, 0));
    try testing.expectEqual(0o700, st.mode & 0o777);
    const got = (try f.read(1, 100)).?;
    defer got.close();
    try testing.expectEqualStrings("the second", got.meta);
}

test "a file of another server, one cut or longer, and one with any byte changed are refused" {
    const a = testing.allocator;
    var t = TestFolder{ .dir = testing.tmpDir(.{}) };
    defer t.dir.cleanup();
    var f = try Folder.open(t.path("kept"));
    defer f.close();
    f.spare = 0;
    var part: [page + 100]u8 = undefined;
    testFill(&part, 1);
    const meta = "a meta of 24 bytes in all";
    _ = try f.write(1, meta, &.{&part});
    const whole = try os.readFile(a, t.path(test_file));
    defer a.free(whole);

    f.identity[31] = 1;
    try testing.expectError(error.OtherServer, f.read(1, 100));
    f.identity[31] = 0;
    // A longer meta than the caller can use.
    try testing.expectError(error.Damaged, f.read(1, meta.len - 1));

    const Try = struct {
        /// Reads a file of these bytes.
        fn of(folder: *Folder, to: [:0]const u8, bytes: []const u8) !void {
            const fd = c.open(to, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o600));
            try testing.expect(fd >= 0);
            os.writeAll(fd, bytes);
            _ = c.close(fd);
            const file = try folder.read(1, 100) orelse return error.FileNotFound;
            defer file.close();
            if (!file.holds(&.{part_len})) return error.Damaged;
            var got: [part_len]u8 = undefined;
            try file.fill(&.{&got});
        }
        const part_len = page + 100;
    };
    try Try.of(&f, t.path(test_file), whole);
    for ([_]usize{ 0, 1, @sizeOf(Head) - 1, @sizeOf(Head), @sizeOf(Head) + 5, page - 1, page, whole.len - 1 }) |n| {
        try testing.expectError(error.Damaged, Try.of(&f, t.path(test_file), whole[0..n]));
    }
    const longer = try std.mem.concat(a, u8, &.{ whole, "x" });
    defer a.free(longer);
    try testing.expectError(error.Damaged, Try.of(&f, t.path(test_file), longer));
    // Every byte that says something, a bit each: the head, the meta, the piece's sum, then some of the part.
    const said = @sizeOf(Head) + meta.len + 8;
    var at: usize = 0;
    while (at < whole.len) : (at += if (at < said) 1 else if (at < page) page - at else 997) {
        whole[at] ^= @as(u8, 1) << @intCast(at % 8);
        defer whole[at] ^= @as(u8, 1) << @intCast(at % 8);
        if (at >= said and at < page) continue; // Zeros that nobody reads.
        const got = Try.of(&f, t.path(test_file), whole);
        const identity = @offsetOf(Head, "identity");
        try testing.expectError(if (at >= identity and at < identity + 32) error.OtherServer else error.Damaged, got);
    }
    // Counts past any file, under a sum that agrees with them.
    for ([_][2]u64{ .{ std.math.maxInt(u64), 1 }, .{ 24, std.math.maxInt(u64) }, .{ 24, 1 << 61 }, .{ whole.len, 1 }, .{ 0, whole.len / 8 } }) |counts| {
        var head = std.mem.bytesToValue(Head, whole[0..@sizeOf(Head)]);
        head.meta = counts[0];
        head.pieces = counts[1];
        head.sum = sumOf(head, "", &.{});
        const bad = try std.mem.concat(a, u8, &.{ std.mem.asBytes(&head), whole[@sizeOf(Head)..] });
        defer a.free(bad);
        try testing.expectError(error.Damaged, Try.of(&f, t.path(test_file), bad));
    }
}

test "a save that fails leaves the file before it whole and nothing beside it" {
    if (c.getuid() == 0) return error.SkipZigTest;
    const lib = struct {
        extern "c" fn signal(sig: c_int, to: ?*const anyopaque) ?*const anyopaque;
    };
    var t = TestFolder{ .dir = testing.tmpDir(.{}) };
    defer t.dir.cleanup();
    var f = try Folder.open(t.path("kept"));
    defer f.close();
    f.spare = 0;
    _ = try f.write(1, "the first", &.{"its part"});
    const more: [3 * page]u8 = @splat('m');

    // More than the disk has beside what stays free.
    f.spare = std.math.maxInt(u64);
    try testing.expectError(error.NoSpaceLeft, f.write(1, "the second", &.{&more}));
    f.spare = 0;
    // The system stops the writing half way.
    const had = try std.posix.getrlimit(.FSIZE);
    const xfsz = lib.signal(@backingInt(c.SIG.XFSZ), @ptrFromInt(1));
    try std.posix.setrlimit(.FSIZE, .{ .cur = 2 * page, .max = had.max });
    const stopped = f.write(1, "the second", &.{&more});
    try std.posix.setrlimit(.FSIZE, had);
    _ = lib.signal(@backingInt(c.SIG.XFSZ), xfsz);
    try testing.expectError(error.WriteFailed, stopped);
    try testing.expect(!t.there("kept/conversation-1.part"));
    // The disk fails to keep what it was given: the name stays with the file before.
    test_unsettled = true;
    const unsettled = f.write(1, "the second", &.{&more});
    test_unsettled = false;
    try testing.expectError(error.WriteFailed, unsettled);
    try testing.expect(!t.there("kept/conversation-1.part"));
    // No right to write to the folder any more.
    try testing.expectEqual(0, c.fchmod(f.fd, 0o500));
    try testing.expectError(error.AccessDenied, f.write(1, "the second", &.{&more}));
    try testing.expectEqual(0, c.fchmod(f.fd, 0o700));

    const got = (try f.read(1, 100)).?;
    defer got.close();
    try testing.expectEqualStrings("the first", got.meta);
    var part: [8]u8 = undefined;
    try got.fill(&.{&part});
    try testing.expectEqualStrings("its part", &part);
}

test "a folder is one server's, its owner's alone, and loses what a save cut short left; no link or pipe is followed" {
    if (c.getuid() == 0) return error.SkipZigTest;
    const lib = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: c.mode_t) c_int;
    };
    var t = TestFolder{ .dir = testing.tmpDir(.{}) };
    defer t.dir.cleanup();
    {
        // Made with the folders above it.
        const f = try Folder.open(t.path("up/kept"));
        defer f.close();
        try testing.expectError(error.InUse, Folder.open(t.path("up/kept")));
        const fd = c.open(t.path("up/kept/conversation-2.part"), .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        _ = c.close(fd);
    }
    var f = try Folder.open(t.path("up/kept"));
    f.spare = 0;
    try testing.expect(!try f.has(0));
    try testing.expect(!t.there("up/kept/conversation-2.part"));
    _ = try f.write(0, "meta", &.{"part"});
    // Under a slot's name: a link to a good file, a pipe that nobody writes to, a folder, a file that others may write to.
    try testing.expectEqual(0, c.symlinkat("conversation-0", f.fd, "conversation-1"));
    try testing.expectError(error.CannotOpen, f.read(1, 100));
    try testing.expectEqual(0, lib.mkfifo(t.path("up/kept/conversation-2"), 0o600));
    try testing.expectError(error.Damaged, f.read(2, 100));
    try testing.expectEqual(0, c.mkdirat(f.fd, "conversation-3", 0o700));
    try testing.expectError(error.Damaged, f.read(3, 100));
    try testing.expectEqual(0, c.fchmodat(f.fd, "conversation-0", 0o622, 0));
    try testing.expectError(error.NotPrivate, f.read(0, 100));
    // A save takes the link's place, and leaves what it led to.
    _ = try f.write(1, "own", &.{});
    try testing.expectEqual(0, c.fchmodat(f.fd, "conversation-0", 0o600, 0));
    const got = (try f.read(0, 100)).?;
    try testing.expectEqualStrings("meta", got.meta);
    got.close();
    f.close();

    try testing.expectEqual(0, c.chmod(t.path("up/kept"), 0o770));
    try testing.expectError(error.NotPrivate, Folder.open(t.path("up/kept")));
    try testing.expectError(error.CannotOpen, Folder.open(t.path("up/kept/conversation-0")));
    try testing.expectError(error.NotPrivate, Folder.open("/usr"));
}

test "a folder or file that an access control list opens to anybody is refused, one whose list only denies is not" {
    const lib = struct {
        extern "c" fn acl_from_text(text: [*:0]const u8) ?*anyopaque;
        extern "c" fn acl_set_fd_np(fd: c.fd_t, acl: *anyopaque, kind: c_int) c_int;
        extern "c" fn acl_free(acl: *anyopaque) c_int;

        /// The one entry of `fd`'s list, for the group everyone.
        fn list(fd: c.fd_t, comptime entry: []const u8) !void {
            const acl = acl_from_text("!#acl 1\ngroup:ABCDEFAB-CDEF-ABCD-EFAB-CDEF0000000C:everyone:12:" ++ entry ++ "\n") orelse return error.BadList;
            defer _ = acl_free(acl);
            if (acl_set_fd_np(fd, acl, 0x100) != 0) return error.ListNotSet;
        }
    };
    var t = TestFolder{ .dir = testing.tmpDir(.{}) };
    defer t.dir.cleanup();
    {
        var f = try Folder.open(t.path("kept"));
        defer f.close();
        f.spare = 0;
        _ = try f.write(1, "meta", &.{"part"});
        const fd = c.openat(f.fd, "conversation-1", .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
        defer _ = c.close(fd);
        try lib.list(fd, "deny:delete");
        (try f.read(1, 100)).?.close();
        try lib.list(fd, "allow:write");
        try testing.expectError(error.NotPrivate, f.read(1, 100));
        try lib.list(f.fd, "deny:delete");
    }
    const f = try Folder.open(t.path("kept"));
    try lib.list(f.fd, "allow:write,delete_child");
    f.close();
    try testing.expectError(error.NotPrivate, Folder.open(t.path("kept")));
}

test "a server's identity changes with a value, its name, and a file's bytes, length or time" {
    var t = TestFolder{ .dir = testing.tmpDir(.{}) };
    defer t.dir.cleanup();
    const Of = struct {
        fn values(list: []const [2][]const u8) [32]u8 {
            var id: Identity = .{};
            for (list) |v| id.add(v[0], v[1]);
            return id.final();
        }
        fn file(path: []const u8) [32]u8 {
            var id: Identity = .{};
            id.file("model", path);
            return id.final();
        }
        fn put(path: [:0]const u8, at: u64, bytes: []const u8) !void {
            const fd = c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(c.mode_t, 0o600));
            try testing.expect(fd >= 0);
            defer _ = c.close(fd);
            try writeAt(fd, at, bytes);
            // The same time whatever is written.
            const lib = struct {
                extern "c" fn futimens(fd: c.fd_t, times: *const [2]c.timespec) c_int;
            };
            try testing.expectEqual(0, lib.futimens(fd, &@splat(.{ .sec = 1_700_000_000, .nsec = 5 })));
        }
    };
    const one = Of.values(&.{.{ "ctx", "ab" }});
    try testing.expectEqual(one, Of.values(&.{.{ "ctx", "ab" }}));
    for ([_][32]u8{ Of.values(&.{.{ "ctx", "ac" }}), Of.values(&.{.{ "ctxa", "b" }}), Of.values(&.{ .{ "ctx", "a" }, .{ "b", "" } }), Of.values(&.{}) }) |other| {
        try testing.expect(!std.mem.eql(u8, &one, &other));
    }
    const none = Of.file(t.path("model"));
    const zeros: [10 << 10]u8 = @splat(0);
    try Of.put(t.path("model"), 0, &zeros);
    const first = Of.file(t.path("model"));
    try testing.expect(!std.mem.eql(u8, &none, &first));
    try Of.put(t.path("model"), 0, &zeros);
    try testing.expectEqual(first, Of.file(t.path("model")));
    try Of.put(t.path("model"), 10 << 10, "x");
    const longer = Of.file(t.path("model"));
    try testing.expect(!std.mem.eql(u8, &first, &longer));
    // The last byte, at the same length and time.
    try Of.put(t.path("model"), 10 << 10, "y");
    try testing.expect(!std.mem.eql(u8, &longer, &Of.file(t.path("model"))));
    // An empty one, and one too short for a sample.
    try Of.put(t.path("empty"), 0, "");
    try Of.put(t.path("short"), 0, "s");
    try testing.expect(!std.mem.eql(u8, &Of.file(t.path("empty")), &Of.file(t.path("short"))));
}
