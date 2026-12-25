//! The command buffers whose results are taken before their status is there (`model.Model.wake`): each is kept until
//! its status is read, and what came of it stays with the server until then (`model.Model.confirm`).
const std = @import("std");

/// `Cmds` is `metal.Commands`, or a stand-in with the same `keep`, `over` and `close`; `seconds` the clock limits are
/// taken on.
pub fn Behind(comptime Cmds: type, comptime seconds: fn () f64) type {
    return struct {
        const Self = @This();
        /// More than the buffers of a step: its forward's five, and one for each draft.
        const room = 32;
        const Kept = struct { cmds: Cmds, fault: bool };

        kept: [room]Kept = undefined,
        n: usize = 0,

        /// Keeps `cmds`, just committed. `fault`: it counts as failed, whatever its status (PERMALLOY_FAIL).
        pub fn add(self: *Self, cmds: Cmds, fault: bool, limit: f64) !void {
            const full = if (self.n == room) self.settle(room, limit) else {};
            // In any case kept: a buffer nobody waits for could still write when the next request runs.
            if (self.n < room) {
                cmds.keep();
                self.kept[self.n] = .{ .cmds = cmds, .fault = fault };
                self.n += 1;
            }
            return full;
        }

        /// Waits for the oldest `count` buffers and lets go of them. The error of any that failed is raised once all
        /// are over; error.GpuTimeout: `limit` seconds passed first, and those not over are kept.
        pub fn settle(self: *Self, count: usize, limit: f64) !void {
            var bad = false;
            var done: usize = 0;
            defer {
                std.mem.copyForwards(Kept, self.kept[0 .. self.n - done], self.kept[done..self.n]);
                self.n -= done;
            }
            const from = seconds();
            while (done < count) : (done += 1) {
                const k = self.kept[done];
                while (!k.cmds.over()) {
                    if (seconds() - from > limit) return error.GpuTimeout;
                    std.atomic.spinLoopHint();
                }
                k.cmds.close() catch {
                    bad = true;
                };
                bad = bad or k.fault;
            }
            if (bad) return error.GpuCommandFailed;
        }
    };
}

/// A command buffer of the tests: over once its status is set.
const Fake = struct {
    const Status = enum { running, completed, failed };
    status: *Status,
    kept: *isize,

    fn keep(f: Fake) void {
        f.kept.* += 1;
    }
    fn over(f: Fake) bool {
        return f.status.* != .running;
    }
    fn close(f: Fake) !void {
        f.kept.* -= 1;
        if (f.status.* == .failed) return error.GpuCommandFailed;
    }
};

var fake_now: f64 = 0;
fn fakeSeconds() f64 {
    fake_now += 0.001;
    return fake_now;
}

test "a failed buffer is raised once all before the mark are over, and none of it is left for the next settle" {
    var b: Behind(Fake, fakeSeconds) = .{};
    var status = [_]Fake.Status{ .completed, .failed, .completed, .running };
    var kept: isize = 0;
    for (&status) |*s| try b.add(.{ .status = s, .kept = &kept }, false, 1);
    try std.testing.expectError(error.GpuCommandFailed, b.settle(3, 1));
    // The one past the mark is still kept.
    try std.testing.expectEqual(@as(usize, 1), b.n);
    try std.testing.expectEqual(@as(isize, 1), kept);
    status[3] = .completed;
    try b.settle(b.n, 1);
    try std.testing.expectEqual(@as(isize, 0), kept);
    try b.settle(b.n, 1);
}

test "a buffer that is never over ends in an error after the limit, and stays kept" {
    var b: Behind(Fake, fakeSeconds) = .{};
    var status = [_]Fake.Status{ .completed, .running };
    var kept: isize = 0;
    for (&status) |*s| try b.add(.{ .status = s, .kept = &kept }, false, 1);
    try std.testing.expectError(error.GpuTimeout, b.settle(b.n, 0.5));
    try std.testing.expectEqual(@as(usize, 1), b.n);
    status[1] = .failed;
    try std.testing.expectError(error.GpuCommandFailed, b.settle(b.n, 0.5));
    try std.testing.expectEqual(@as(isize, 0), kept);
}

test "a full list settles before it takes one more, and an injected fault counts as a failure" {
    var b: Behind(Fake, fakeSeconds) = .{};
    var ok: Fake.Status = .completed;
    var kept: isize = 0;
    const cmds = Fake{ .status = &ok, .kept = &kept };
    for (0..33) |_| try b.add(cmds, false, 1);
    try std.testing.expectEqual(@as(usize, 1), b.n);
    try b.add(cmds, true, 1);
    try std.testing.expectError(error.GpuCommandFailed, b.settle(b.n, 1));
    try std.testing.expectEqual(@as(isize, 0), kept);
}
