//! What the test binaries' roots (`tests/bench_runner.zig`, `tests/product_runner.zig`) share: it runs the tests whose
//! names hold one of the program's arguments (all without arguments), and says at the end which failed and which took
//! longest. A name that no test holds is an error. A test that does not end within `limit` is named, and ends the run.
const std = @import("std");
const builtin = @import("builtin");

/// Seconds. The longest test takes 5 s optimised and 40 s in a Debug build on a quiet M5 Pro.
const limit = 600;

/// The test that runs, and since when, for `watch`.
var current: std.atomic.Value(usize) = .init(0);
var since: std.atomic.Value(u64) = .init(0);

fn watch() void {
    while (true) {
        _ = std.c.nanosleep(&.{ .sec = 1, .nsec = 0 }, null);
        if (now() -| since.load(.acquire) < limit * std.time.ns_per_s) continue;
        std.debug.print("{s}...did not end within {d} s\n", .{ builtin.test_functions[current.load(.monotonic)].name, limit });
        std.process.exit(1);
    }
}

const Timed = struct { ns: u64 = 0, name: []const u8 = "" };

fn now() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.UPTIME_RAW, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// On a thread of its own: a Debug build keeps every copy of a slot on the stack, more than the main thread's 8 MB holds.
pub fn run(build: []const u8, init: std.process.Init.Minimal) void {
    const thread = std.Thread.spawn(.{ .stack_size = 256 << 20 }, tests, .{ build, init }) catch @panic("no thread for the tests");
    thread.join();
}

fn tests(build: []const u8, init: std.process.Init.Minimal) void {
    const all = builtin.test_functions;
    const args = init.args.toSlice(std.heap.page_allocator) catch @panic("no memory for the arguments");
    for (args[1..]) |want| {
        for (all) |t| {
            if (std.mem.indexOf(u8, t.name, want) != null) break;
        } else {
            std.debug.print("no test's name holds \"{s}\"\n", .{want});
            std.process.exit(2);
        }
    }
    var passed: usize = 0;
    var skipped: usize = 0;
    const failed = std.heap.page_allocator.alloc([]const u8, all.len) catch @panic("no memory for the names");
    var failures: usize = 0;
    var slow: [3]Timed = @splat(.{});
    const start = now();
    since.store(start, .release);
    (std.Thread.spawn(.{}, watch, .{}) catch @panic("no thread to watch the tests")).detach();
    for (all, 0..) |t, i| {
        if (args.len > 1) for (args[1..]) |want| {
            if (std.mem.indexOf(u8, t.name, want) != null) break;
        } else continue;
        std.testing.allocator_instance = .init(std.heap.page_allocator, .{ .canary = 0xc3a701ba, .check_write_after_free = true });
        std.testing.io_instance = .init(std.testing.allocator, .{ .argv0 = .init(init.args), .environ = init.environ });
        std.testing.environ = init.environ;
        const from = now();
        current.store(i, .monotonic);
        since.store(from, .release);
        const result = t.func();
        var took: Timed = .{ .ns = now() - from, .name = t.name };
        for (&slow) |*s| if (took.ns > s.ns) std.mem.swap(Timed, s, &took);
        std.testing.io_instance.deinit();
        const leaked = std.testing.allocator_instance.deinit() != 0;
        if (result) |_| {
            if (!leaked) {
                passed += 1;
                if (args.len > 1) std.debug.print("{s}...OK\n", .{t.name});
                continue;
            }
            std.debug.print("{s}...LEAK\n", .{t.name});
        } else |err| {
            if (err == error.SkipZigTest) {
                std.debug.print("{s}...SKIP\n", .{t.name});
                skipped += 1;
                continue;
            }
            std.debug.print("{s}...FAIL ({t})\n", .{ t.name, err });
            if (@errorReturnTrace()) |trace| std.debug.dumpErrorReturnTrace(trace);
        }
        failed[failures] = t.name;
        failures += 1;
    }
    for (slow) |s| if (s.ns > std.time.ns_per_s) std.debug.print("{s} build: {d:.1} s in {s}\n", .{ build, @as(f64, @floatFromInt(s.ns)) / 1e9, s.name });
    for (failed[0..failures]) |name| std.debug.print("{s} build: FAILED {s}\n", .{ build, name });
    std.debug.print("{s} build: {d} passed; {d} skipped; {d} failed, in {d:.1} s.\n", .{ build, passed, skipped, failures, @as(f64, @floatFromInt(now() - start)) / 1e9 });
    if (failures != 0) std.process.exit(1);
}
