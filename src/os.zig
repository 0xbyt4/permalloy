//! The few OS services permalloy needs, straight from libc: stdout, a monotonic clock, whole-file reads, directories.
const std = @import("std");

/// An environment setting: `name`, which starts with PERMALLOY_.
pub fn setting(comptime name: [:0]const u8) ?[*:0]const u8 {
    comptime if (!std.mem.startsWith(u8, name, "PERMALLOY_")) @compileError("a setting's name starts with PERMALLOY_: " ++ name);
    return std.c.getenv(name);
}

/// Formatted write to stdout.
pub fn out(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeAll(1, s);
}

/// Text from a file, for a line on the terminal (`{f}`): a control character, which could move the cursor or change what the
/// terminal does, is a `?`.
pub fn plain(text: []const u8) Plain {
    return .{ .text = text };
}

pub const Plain = struct {
    text: []const u8,

    pub fn format(p: Plain, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var i: usize = 0;
        while (i < p.text.len) : (i += 1) {
            const b = p.text[i];
            // U+0080 to U+009F, the C1 controls: 0xC2, then the character's own number.
            const c1 = b == 0xC2 and i + 1 < p.text.len and p.text[i + 1] >= 0x80 and p.text[i + 1] < 0xA0;
            if (c1) i += 1;
            try w.writeByte(if (c1 or b < 0x20 or b == 0x7F) '?' else b);
        }
    }
};

/// The bytes of one read or write at most: macOS refuses a call for 2 GiB or more with EINVAL.
const max_call = 1 << 30;

pub fn writeAll(fd: c_int, bytes: []const u8) void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.write(fd, bytes.ptr + done, @min(bytes.len - done, max_call));
        if (n <= 0) return;
        done += @intCast(n);
    }
}

/// A clock that stands still while the Mac sleeps, as `metal.hostSeconds`: a reply the Mac slept through is not slower
/// for it, and no time limit runs out in the sleep.
pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.UPTIME_RAW, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Seconds since the Unix epoch.
pub fn unixTime() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.REALTIME, &ts);
    return ts.sec;
}

pub fn msSince(t0: u64) f64 {
    return @as(f64, @floatFromInt(nowNs() - t0)) / std.time.ns_per_ms;
}

/// Bytes of the file at `path`, null if there is none.
pub fn statSize(path: [*:0]const u8) ?u64 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    return if (end < 0) null else @intCast(end);
}

/// Bytes of the file at `path`, 0 if there is none.
pub fn fileSize(path: []const u8) usize {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const z = std.fmt.bufPrintSentinel(&pbuf, "{s}", .{path}, 0) catch return 0;
    return @intCast(statSize(z) orelse 0);
}

/// The path of the one file in the directory `dir` whose name `match` takes. Null: no such file, or no such
/// directory. When several files match, a directory listing gives no order to choose by: they are printed to
/// stderr with `flag`, the option that names the right one, and the result is error.SeveralFiles.
pub fn onlyFile(a: std.mem.Allocator, dir: []const u8, comptime match: fn ([]const u8) bool, flag: []const u8) !?[]const u8 {
    const z = try a.dupeSentinel(u8, dir, 0);
    defer a.free(z);
    const d = std.c.opendir(z) orelse return null;
    defer _ = std.c.closedir(d);
    var names: std.ArrayList([]const u8) = .empty;
    defer {
        for (names.items) |name| a.free(name);
        names.deinit(a);
    }
    while (std.c.readdir(d)) |entry| {
        const name = std.mem.sliceTo(&entry.name, 0);
        if (match(name)) try names.append(a, try a.dupe(u8, name));
    }
    if (names.items.len == 0) return null;
    if (names.items.len > 1) {
        std.mem.sort([]const u8, names.items, {}, struct {
            fn less(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.order(u8, x, y) == .lt;
            }
        }.less);
        std.debug.print("{d} files in {s} could be the one to load; name it with {s}:\n", .{ names.items.len, dir, flag });
        for (names.items) |name| std.debug.print("  {s}/{s}\n", .{ dir, name });
        return error.SeveralFiles;
    }
    return try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, names.items[0] });
}

/// The whole file at `path`, caller frees.
pub fn readFile(gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const z = try std.fmt.bufPrintSentinel(&pbuf, "{s}", .{path}, 0);
    const fd = std.c.open(z, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return switch (std.c.errno(fd)) {
        .NOENT, .NOTDIR => error.FileNotFound,
        // By the file's permissions, or by the sandbox.
        .ACCES, .PERM => error.AccessDenied,
        else => error.OpenFailed,
    };
    defer _ = std.c.close(fd);
    const size = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (size < 0) return error.StatFailed;
    const buf = try gpa.alloc(u8, @intCast(size));
    errdefer gpa.free(buf);
    if (!readAt(fd, 0, buf)) return error.ReadFailed;
    return buf;
}

/// Fills `to` with the file's bytes from `at` on; false: they could not all be read.
pub fn readAt(fd: std.c.fd_t, at: u64, to: []u8) bool {
    var done: usize = 0;
    while (done < to.len) {
        const n = std.c.pread(fd, to.ptr + done, @min(to.len - done, max_call), @intCast(at + done));
        if (n < 0 and std.c.errno(n) == .INTR) continue;
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

/// Makes the directories above the file at `path`.
pub fn makeDirs(path: [:0]u8) void {
    var at: usize = 1;
    while (std.mem.indexOfScalarPos(u8, path, at, '/')) |slash| : (at = slash + 1) {
        path[slash] = 0;
        _ = std.c.mkdir(path, 0o755);
        path[slash] = '/';
    }
}

/// The directory holding the running executable (no trailing slash), symlinks resolved: a package manager
/// puts `bin/permalloy` beside `libexec/permalloy`, and `kernels/` is beside the binary, not the link.
pub fn exeDir(buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    return dirname(try exePath(buf));
}

/// The running executable, symlinks resolved.
pub fn exePath(buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    var n: u32 = buf.len;
    if (_NSGetExecutablePath(buf, &n) != 0) return error.NameTooLong;
    return resolve(buf);
}

/// The executable path as the system gave it, followed through symlinks when it is one. A path realpath cannot
/// follow is used as it is.
fn resolve(buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    var zbuf: [std.fs.max_path_bytes]u8 = undefined;
    const z = try std.fmt.bufPrintSentinel(&zbuf, "{s}", .{std.mem.sliceTo(buf, 0)}, 0);
    if (std.c.realpath(z, buf)) |resolved| return std.mem.sliceTo(resolved, 0);
    return std.mem.sliceTo(buf, 0);
}

/// The build of the running macOS, for example 25A354.
pub fn systemBuild(buf: []u8) ![]const u8 {
    var len: usize = buf.len;
    if (std.c.sysctlbyname("kern.osversion", buf.ptr, &len, null, 0) != 0) return error.NoSystemBuild;
    return std.mem.sliceTo(buf[0..len], 0);
}

fn dirname(path: []const u8) ![]const u8 {
    return path[0 .. std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.BadPath];
}

extern "c" fn _NSGetExecutablePath(buf: [*]u8, size: *u32) c_int;

pub const Mutex = struct {
    m: std.c.pthread_mutex_t = .{},

    pub fn lock(self: *Mutex) void {
        _ = std.c.pthread_mutex_lock(&self.m);
    }

    pub fn unlock(self: *Mutex) void {
        _ = std.c.pthread_mutex_unlock(&self.m);
    }
};

/// Runs `work(ctx, i)` for every i below `count`, over all the CPUs, and returns when the last is done: GCD's
/// dispatch_apply.
pub fn parallelFor(count: usize, ctx: ?*anyopaque, work: *const fn (?*anyopaque, usize) callconv(.c) void) void {
    dispatch_apply_f(count, null, ctx, work);
}

/// Reads `dst.len` bytes of the file at `path` from `offset`, on up to `max_span_readers` threads.
pub fn readSpan(path: [:0]const u8, offset: u64, dst: []u8, readers: usize) !void {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.ReadFailed;
    defer _ = std.c.close(fd);
    const part = struct {
        fn run(f: std.c.fd_t, at: u64, to: []u8, ok: *bool) void {
            ok.* = readAt(f, at, to);
        }
    }.run;
    const count = std.math.clamp(readers, 1, max_span_readers);
    const each = dst.len / count + 1;
    var threads: [max_span_readers]?std.Thread = @splat(null);
    var ok: [max_span_readers]bool = @splat(false);
    for (1..count) |i| {
        const from = @min(i * each, dst.len);
        const to = dst[from..@min(from + each, dst.len)];
        threads[i] = std.Thread.spawn(.{}, part, .{ fd, offset + from, to, &ok[i] }) catch blk: {
            part(fd, offset + from, to, &ok[i]);
            break :blk null;
        };
    }
    part(fd, offset, dst[0..@min(each, dst.len)], &ok[0]);
    for (threads) |t| if (t) |x| x.join();
    for (ok[0..count]) |o| if (!o) return error.ReadFailed;
}
const max_span_readers = 8;

/// Rows `picks` of `row` bytes each of the table at byte `base` of the file open as `fd`, one after another into `dst`,
/// by up to `readers` threads. `seen` has a bit for each page of the file that the table is on (`seenWords`): what was
/// read before is likely still in the file cache and comes from `map`, the table's mapping; the rest is read with pread.
/// The system lets go of cached pages as it needs the memory: where many of the rows taken from the mapping had to come
/// from the disk again, `seen` is cleared, or in a server that runs for days every page would count as cached for good.
/// The faults are the whole process's: too few rows from the mapping (`least_mapped`) say nothing about the table's pages.
/// Threads that fault pages of one mapping in from the disk wait for each other in the kernel, but a pread costs its call
/// (1 us, one at a time) for a cached row too. On an M5 Pro, 65536 random rows of a 40 GB table: from the disk 156-195
/// ms by pread and 524-760 by faults, from the cache 70 ms by pread and 1-14 from the mapping.
pub fn readRows(fd: std.c.fd_t, base: u64, map: []const u8, dst: []u8, picks: []const u64, row: usize, readers: usize, seen: []u32) void {
    runReaders(fd, base, map, dst, picks, row, readers, seen);
}

/// Reads the pages of `readRows`'s rows that `seen` lacks into the file cache, and marks them there: `readRows` then
/// copies the rows from the mapping.
pub fn readPages(fd: std.c.fd_t, base: u64, picks: []const u64, row: usize, readers: usize, seen: []u32) void {
    runReaders(fd, base, &.{}, null, picks, row, readers, seen);
}

fn runReaders(fd: std.c.fd_t, base: u64, map: []const u8, dst: ?[]u8, picks: []const u64, row: usize, readers: usize, seen: []u32) void {
    const Job = struct {
        fd: std.c.fd_t,
        base: u64,
        map: []const u8,
        /// Null: only the pages are wanted.
        dst: ?[]u8,
        picks: []const u64,
        row: usize,
        seen: []u32,
        next: std.atomic.Value(usize) = .init(0),
        /// Rows taken from the mapping.
        mapped: std.atomic.Value(usize) = .init(0),

        /// The rows a reader takes at a time.
        const share = 16;

        fn run(j: *@This()) void {
            _ = pthread_set_qos_class_self_np(qos_user_interactive, 0);
            while (true) {
                const first = j.next.fetchAdd(share, .monotonic);
                if (first >= j.picks.len) return;
                for (j.picks[first..@min(first + share, j.picks.len)], first..) |pick, i| {
                    const from: usize = @intCast(pick * j.row);
                    // Of the file's pages: the table may start inside one.
                    const page = (@as(usize, @intCast(j.base % seen_page)) + from) / seen_page;
                    const bit = @as(u32, 1) << @intCast(page % 32);
                    const before = @atomicLoad(u32, &j.seen[page / 32], .monotonic) & bit != 0;
                    const to = if (j.dst) |d| d[i * j.row ..][0..j.row] else {
                        // A byte brings its page in; a row's last may be on the next one.
                        var byte: [1]u8 = undefined;
                        if (before) continue;
                        const ends = [_]usize{ from, from + j.row - 1 };
                        const read = for (ends) |at| {
                            if (std.c.pread(j.fd, &byte, 1, @intCast(j.base + at)) != 1) break false;
                        } else true;
                        if (read) _ = @atomicRmw(u32, &j.seen[page / 32], .Or, bit, .monotonic);
                        continue;
                    };
                    if (!before) {
                        const n = std.c.pread(j.fd, to.ptr, to.len, @intCast(j.base + from));
                        _ = @atomicRmw(u32, &j.seen[page / 32], .Or, bit, .monotonic);
                        if (n == to.len) continue;
                    }
                    @memcpy(to, j.map[from..][0..j.row]);
                    _ = j.mapped.fetchAdd(1, .monotonic);
                }
            }
        }
    };
    var job = Job{ .fd = fd, .base = base, .map = map, .dst = dst, .picks = picks, .row = row, .seen = seen };
    const faults = diskFaults();
    var threads: [max_readers]std.Thread = undefined;
    const want = @min(readers, max_readers, (picks.len + Job.share - 1) / Job.share);
    var n: usize = 0;
    // This thread reads too. A thread that does not start leaves its rows to the others.
    while (n + 1 < want) : (n += 1) threads[n] = std.Thread.spawn(.{ .stack_size = 256 << 10 }, Job.run, .{&job}) catch break;
    job.run();
    for (threads[0..n]) |t| t.join();
    // A fault costs some 8 us, a pread of a cached row 1: past one in eight, the preads are the faster.
    const mapped = job.mapped.load(.monotonic);
    if (mapped >= least_mapped and 8 * (diskFaults() - faults) > mapped) {
        // The readers of `readPages` may be marking pages.
        for (seen) |*word| @atomicStore(u32, word, 0, .monotonic);
    }
}

/// Rows from the mapping in one `readRows` from which on its faults are judged: fewer cost under 10 ms if all fault.
const least_mapped = 1024;

/// The page faults of this process so far that went to the disk.
fn diskFaults() usize {
    return @intCast(std.posix.getrusage(std.posix.rusage.SELF).majflt);
}

pub const max_readers = 64;
const seen_page = 16 << 10;

/// The words of `readRows`'s `seen` for a table of `bytes`.
pub fn seenWords(bytes: usize) usize {
    return (bytes / seen_page + 1) / 32 + 1;
}

/// Work started on GCD's shared queue and waited for later: `start` it, `wait` before reading what it wrote.
pub const Group = struct {
    g: ?*anyopaque = null,
    pending: bool = false,

    pub fn start(self: *Group, ctx: ?*anyopaque, work: *const fn (?*anyopaque) callconv(.c) void) void {
        if (self.g == null) self.g = dispatch_group_create();
        dispatch_group_async_f(self.g, dispatch_get_global_queue(qos_user_interactive, 0), ctx, work);
        self.pending = true;
    }

    /// Waits for every piece started since the last wait; nothing to wait for is a no-op.
    pub fn wait(self: *Group) void {
        if (!self.pending) return;
        _ = dispatch_group_wait(self.g, std.math.maxInt(u64));
        self.pending = false;
    }
};

/// The signals that tell a program to end: Ctrl-C, `kill` and a logout, and the loss of its terminal.
pub const Ends = struct {
    set: std.c.sigset_t,

    /// Keeps them from ending the program, in this thread and those it starts from here on: they are for `first` and `insist`.
    pub fn block() Ends {
        var set = std.posix.sigemptyset();
        for ([_]std.c.SIG{ .INT, .TERM, .HUP }) |sig| std.posix.sigaddset(&set, sig);
        std.posix.sigprocmask(std.c.SIG.BLOCK, &set, null);
        return .{ .set = set };
    }

    /// Waits for the first of them.
    pub fn first(e: Ends) void {
        _ = e.next();
    }

    /// Waits, after `first`, for a user who does not want to wait: a Ctrl-C more than `grace` ns from here. No other counts. One
    /// end can bring several signals: a terminal window that closes sends SIGHUP from its shell and from the system, and a
    /// program that passes a Ctrl-C on to one that its terminal has told already sends a second.
    pub fn insist(e: Ends, grace: u64) void {
        const from = nowNs();
        while (e.next() != @backingInt(std.c.SIG.INT) or nowNs() - from < grace) {}
    }

    fn next(e: Ends) c_int {
        var set = e.set;
        var sig: c_int = 0;
        _ = std.c.sigwait(&set, &sig);
        return sig;
    }
};

const qos_user_interactive = 0x21;
extern "c" fn pthread_set_qos_class_self_np(class: c_uint, relative: c_int) c_int;
extern "c" fn dispatch_group_create() ?*anyopaque;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;
extern "c" fn dispatch_group_async_f(group: ?*anyopaque, queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque) callconv(.c) void) void;
extern "c" fn dispatch_group_wait(group: ?*anyopaque, timeout: u64) isize;
extern "c" fn dispatch_apply_f(iterations: usize, queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque, usize) callconv(.c) void) void;

test "readRows gives each picked row, and the mapping's where the file ends before it" {
    const row = 256;
    const rows = 300;
    const in_file = 290;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var map: [rows * row]u8 = undefined;
    for (&map, 0..) |*b, i| b.* = @truncate(i / row * 7 + i % row);
    const io = std.testing.io;
    const base = 96;
    const file = try dir.dir.createFile(io, "table", .{ .read = true });
    defer file.close(io);
    const head: [base]u8 = @splat(0xEE);
    try file.writePositionalAll(io, &head, 0);
    try file.writePositionalAll(io, map[0 .. in_file * row], base);
    var prng = std.Random.DefaultPrng.init(3);
    // Fewer rows than a reader's share, a whole number of shares, and more than the readers there may be.
    for ([_]usize{ 1, 16, 145, 2000 }) |n| for ([_]usize{ 0, 1, 7, 1000 }) |readers| {
        const picks = try std.testing.allocator.alloc(u64, n);
        defer std.testing.allocator.free(picks);
        for (picks) |*p| p.* = prng.random().uintLessThan(u64, rows);
        picks[n - 1] = rows - 1;
        const got = try std.testing.allocator.alloc(u8, n * row);
        defer std.testing.allocator.free(got);
        var seen: [seenWords(map.len)]u32 = @splat(0);
        // From the file, then from the mapping where the pages were read before.
        for (0..2) |_| {
            @memset(got, 0xAA);
            readRows(file.handle, base, &map, got, picks, row, readers, &seen);
            for (picks, 0..) |p, i| try std.testing.expectEqualSlices(u8, map[@intCast(p * row)..][0..row], got[i * row ..][0..row]);
        }
        for (picks) |p| try std.testing.expect(seen[@intCast(p * row / seen_page / 32)] >> @intCast(p * row / seen_page % 32) & 1 == 1);
    };
}

test "a group's wait ends after all the work started since the last one" {
    const Work = struct {
        done: std.atomic.Value(usize) = .init(0),
        fn run(ctx: ?*anyopaque) callconv(.c) void {
            const w: *@This() = @ptrCast(@alignCast(ctx));
            _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 20_000_000 }, null);
            _ = w.done.fetchAdd(1, .release);
        }
    };
    var work = Work{};
    var group = Group{};
    group.wait();
    var started: usize = 0;
    for ([_]usize{ 2, 1 }) |more| {
        for (0..more) |_| group.start(&work, Work.run);
        group.wait();
        started += more;
        try std.testing.expectEqual(started, work.done.load(.acquire));
    }
}

test "told to end several times at once, or by anything but a later Ctrl-C, a program is told once" {
    const Waiter = struct {
        at: std.atomic.Value(u32) = .init(0),
        const grace = 300 * std.time.ns_per_ms;

        fn run(w: *@This()) void {
            const ends = Ends.block();
            w.at.store(1, .release);
            ends.first();
            w.at.store(2, .release);
            ends.insist(grace);
            w.at.store(3, .release);
        }

        fn wait(w: *@This(), for_at: u32) !void {
            const from = nowNs();
            while (w.at.load(.acquire) != for_at) {
                if (nowNs() - from > 10 * std.time.ns_per_s) return error.TooLate;
                sleep(1);
            }
        }

        fn sleep(ms: isize) void {
            _ = std.c.nanosleep(&.{ .sec = 0, .nsec = ms * std.time.ns_per_ms }, null);
        }
    };
    const c = struct {
        extern "c" fn pthread_kill(thread: std.c.pthread_t, sig: c_int) c_int;
        fn tell(t: std.Thread, sig: std.c.SIG) !void {
            try std.testing.expectEqual(0, pthread_kill(t.getHandle(), @intCast(@backingInt(sig))));
        }
    };
    // A shell starts a job in the background with SIGINT ignored, and nohup one with SIGHUP: such a signal never comes.
    const told = [_]std.c.SIG{ .INT, .TERM, .HUP };
    var before: [told.len]std.posix.Sigaction = undefined;
    for (told, &before) |sig, *b| std.posix.sigaction(sig, &.{ .handler = .{ .handler = std.c.SIG.DFL }, .mask = std.posix.sigemptyset(), .flags = 0 }, b);
    defer for (told, &before) |sig, *b| std.posix.sigaction(sig, b, null);
    var w = Waiter{};
    const t = try std.Thread.spawn(.{}, Waiter.run, .{&w});
    try w.wait(1);
    try c.tell(t, .HUP);
    try w.wait(2);
    // The same end once more, and a Ctrl-C passed on.
    try c.tell(t, .HUP);
    try c.tell(t, .INT);
    Waiter.sleep(500);
    try c.tell(t, .HUP);
    try c.tell(t, .TERM);
    Waiter.sleep(100);
    try std.testing.expectEqual(2, w.at.load(.acquire));
    try c.tell(t, .INT);
    try w.wait(3);
    t.join();
}

test "pages the system let go of are read with pread again" {
    const c = struct {
        extern "c" fn mincore(addr: *const anyopaque, len: usize, vec: [*]u8) c_int;
    };
    const pages = 2 * least_mapped;
    const size = pages * seen_page;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const io = std.testing.io;
    const file = try dir.dir.createFile(io, "table", .{ .read = true });
    defer file.close(io);
    // Written past the file cache: none of its pages is in memory.
    _ = std.c.fcntl(file.handle, std.c.F.NOCACHE, @as(c_int, 1));
    const data = try std.testing.allocator.alloc(u8, size);
    defer std.testing.allocator.free(data);
    for (data, 0..) |*b, i| b.* = @truncate(i / seen_page * 7 + i % 251);
    try file.writePositionalAll(io, data, 0);
    _ = std.c.fcntl(file.handle, std.c.F.NOCACHE, @as(c_int, 0));
    const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
    defer std.posix.munmap(map);
    var there: [pages]u8 = undefined;
    if (c.mincore(map.ptr, size, &there) != 0) return error.SkipZigTest;
    for (there) |t| if (t & 1 != 0) return error.SkipZigTest;
    const row = 256;
    var picks: [pages]u64 = undefined;
    for (&picks, 0..) |*p, i| p.* = i * 101 % pages * (seen_page / row);
    var got: [pages * row]u8 = undefined;
    var seen: [seenWords(size)]u32 = @splat(std.math.maxInt(u32));
    // A few rows from the disk do not make the marks of all pages worthless.
    readRows(file.handle, 0, map, &got, picks[0..64], row, 4, &seen);
    for (seen) |w| try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), w);
    readRows(file.handle, 0, map, &got, &picks, row, 4, &seen);
    for (seen) |w| try std.testing.expectEqual(@as(u32, 0), w);
    // Read once more: all of them count as cached, and are.
    for (0..2) |_| readRows(file.handle, 0, map, &got, &picks, row, 4, &seen);
    for (picks, 0..) |p, i| {
        const at: usize = @intCast(p * row);
        try std.testing.expectEqualSlices(u8, data[at..][0..row], got[i * row ..][0..row]);
        try std.testing.expect(seen[at / seen_page / 32] >> @intCast(at / seen_page % 32) & 1 == 1);
    }
}

test "readPages marks the pages of rows the file has, for readRows to take them from the mapping" {
    const row = 256;
    const rows = 300;
    const in_file = 290;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const io = std.testing.io;
    const file = try dir.dir.createFile(io, "table", .{ .read = true });
    defer file.close(io);
    const text: [in_file * row]u8 = @splat(0x11);
    // The table starts in the middle of a page.
    const base = seen_page / 2;
    try file.writePositionalAll(io, &text, base);
    // Another text than the file's, to tell where a row came from.
    const map: [rows * row]u8 = @splat(0x22);
    var seen: [seenWords(map.len)]u32 = @splat(0);
    const picks = [_]u64{ 0, 1, 40, in_file + 5 };
    readPages(file.handle, base, &picks, row, 4, &seen);
    // 64 rows a page, 32 on the first: pages 0 and 1, and not that of the row behind the file's end.
    try std.testing.expectEqual(0b11, seen[0]);
    var got: [2 * row]u8 = undefined;
    readRows(file.handle, base, &map, &got, &.{ 90, 200 }, row, 1, &seen);
    try std.testing.expect(std.mem.allEqual(u8, got[0..row], 0x22));
    try std.testing.expect(std.mem.allEqual(u8, got[row..], 0x11));
}

test "onlyFile takes the one match, none, or refuses to choose among several" {
    const a = std.testing.allocator;
    const c = struct {
        extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
        extern "c" fn rmdir(path: [*:0]const u8) c_int;
    };
    const isTower = struct {
        fn f(name: []const u8) bool {
            return std.mem.startsWith(u8, name, "mmproj") and std.mem.endsWith(u8, name, ".gguf");
        }
    }.f;
    var template = "/tmp/permalloy-onlyfile-XXXXXX".*;
    const dir = std.mem.span(c.mkdtemp(&template) orelse return error.SkipZigTest);
    defer _ = c.rmdir(dir.ptr);
    try std.testing.expect(try onlyFile(a, "/nonexistent-permalloy-dir", isTower, "--mmproj") == null);
    try std.testing.expect(try onlyFile(a, dir, isTower, "--mmproj") == null);
    var paths: [3][std.fs.max_path_bytes]u8 = undefined;
    const names = [_][]const u8{ "notes.txt", "mmproj-b.gguf", "mmproj-a.gguf" };
    var made: [3][:0]const u8 = undefined;
    for (names, &paths, &made) |name, *buf, *path| {
        path.* = try std.fmt.bufPrintSentinel(buf, "{s}/{s}", .{ dir, name }, 0);
    }
    defer for (made) |path| {
        _ = std.c.unlink(path);
    };
    for (made[0..2]) |path| {
        const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(fd >= 0);
        _ = std.c.close(fd);
    }
    const one = (try onlyFile(a, dir, isTower, "--mmproj")).?;
    defer a.free(one);
    try std.testing.expectEqualStrings(made[1], one);
    const fd = std.c.open(made[2], .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0o644));
    try std.testing.expect(fd >= 0);
    _ = std.c.close(fd);
    try std.testing.expectError(error.SeveralFiles, onlyFile(a, dir, isTower, "--mmproj"));
}

test "text of a file is printed without its control characters, and the rest of it as it is" {
    var buf: [64]u8 = undefined;
    for ([_][2][]const u8{
        .{ "Qwen4 35B A3B", "Qwen4 35B A3B" },
        .{ "a\x1b[2Jb\r\n\x00\x7f", "a?[2Jb????" },
        .{ "\u{9b}2J\u{85}", "?2J?" },
        // Not controls, though a byte of them looks like one: a no-break space, e acute, a Chinese character.
        .{ "\u{a0}\u{e9}\u{4f60}", "\u{a0}\u{e9}\u{4f60}" },
        .{ "cut \xc2", "cut \xc2" },
    }) |c| try std.testing.expectEqualStrings(c[1], try std.fmt.bufPrint(&buf, "{f}", .{plain(c[0])}));
}

test "a setting is read under its PERMALLOY_ name" {
    const c = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    _ = c.unsetenv("PERMALLOY_SETTING_TEST");
    try std.testing.expect(setting("PERMALLOY_SETTING_TEST") == null);
    _ = c.setenv("PERMALLOY_SETTING_TEST", "set", 1);
    try std.testing.expectEqualStrings("set", std.mem.span(setting("PERMALLOY_SETTING_TEST").?));
    _ = c.unsetenv("PERMALLOY_SETTING_TEST");
}

test "a span of a file reads whole on several threads, and one past its end does not" {
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var path_buf: [128]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, ".zig-cache/tmp/{s}/span", .{dir.sub_path}, 0);
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0o600));
    try std.testing.expect(fd >= 0);
    var data: [1000]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i * 7);
    const wrote = std.c.write(fd, &data, data.len);
    _ = std.c.close(fd);
    try std.testing.expectEqual(data.len, @as(usize, @intCast(wrote)));
    var got: [993]u8 = undefined;
    for ([_]usize{ 1, 4, 8 }) |readers| {
        @memset(&got, 0);
        try readSpan(path, 7, &got, readers);
        try std.testing.expectEqualSlices(u8, data[7..], &got);
    }
    try std.testing.expectError(error.ReadFailed, readSpan(path, 8, &got, 4));
}

test "a file that may not be read is not called missing" {
    if (std.c.getuid() == 0) return error.SkipZigTest;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var path_buf: [128]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, ".zig-cache/tmp/{s}/shut", .{dir.sub_path}, 0);
    try std.testing.expectError(error.FileNotFound, readFile(std.testing.allocator, path));
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0));
    try std.testing.expect(fd >= 0);
    _ = std.c.close(fd);
    try std.testing.expectError(error.AccessDenied, readFile(std.testing.allocator, path));
}

test "a read of more than the 2 GiB that macOS takes in one call" {
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const io = std.testing.io;
    const file = try dir.dir.createFile(io, "short", .{ .read = true });
    defer file.close(io);
    try file.writePositionalAll(io, "some", 0);
    // The file ends long before the room does: only its few bytes touch the memory.
    const to = try std.heap.page_allocator.alloc(u8, 3 << 30);
    defer std.heap.page_allocator.free(to);
    try std.testing.expect(!readAt(file.handle, 0, to));
    try std.testing.expectEqualStrings("some", to[0..4]);
}
