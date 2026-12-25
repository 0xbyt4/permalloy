//! Buffers in plain memory in place of Metal's (src/gpu.zig), for the unit tests: they need no GPU, and leave a busy one
//! alone. The engine's kernel code compiles against it. A kernel asked for is an empty pipeline, never compiled, and a
//! test that comes to run one ends in a panic.
const std = @import("std");
const metal = @import("metal.zig");

pub const Id = metal.Id;
pub const Macro = metal.Macro;
pub const Times = metal.Times;
pub const Pool = metal.Pool;
pub const patience = metal.patience;
pub const release = metal.release;

/// Set by a test: the GPU fails every copy (`Device.copyFailed`).
pub var fails = false;
/// Set by a test: the GPU never ends what it was given (`Device.stillRunning`).
pub var hangs = false;
/// Whether a copy failed since `copyFailed` was last asked.
var copy_failed = false;
/// Seconds that waits for a GPU that `hangs` took on the clock alone.
var skipped: f64 = 0;

pub fn hostSeconds() f64 {
    return metal.hostSeconds() + skipped;
}

/// The bytes of every buffer that is not let go yet.
var allocated: std.atomic.Value(usize) = .init(0);

pub const Device = struct {
    pub fn init() !Device {
        return .{};
    }

    /// Zero-filled, as Metal's.
    pub fn buffer(_: Device, len: usize) !Buffer {
        const memory = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), len);
        errdefer std.heap.page_allocator.free(memory);
        @memset(memory, 0);
        const held = try std.heap.page_allocator.create(Buffer.Held);
        held.* = .{ .memory = memory };
        _ = allocated.fetchAdd(len, .monotonic);
        return .{ .id = @ptrCast(held) };
    }

    pub fn hostBuffer(self: Device, len: usize) !Buffer {
        return self.buffer(len);
    }

    pub fn publish(_: Device, _: Buffer, _: usize, _: usize) void {}

    pub fn fetch(_: Device, _: Buffer, _: usize, _: usize) void {}

    pub fn copy(_: Device, to: Buffer, to_at: usize, from: Buffer, from_at: usize, len: usize) void {
        if (fails) copy_failed = true;
        if (copy_failed) return;
        @memcpy(to.bytes()[to_at..][0..len], from.bytes()[from_at..][0..len]);
    }

    pub fn zero(_: Device, b: Buffer, len: usize) void {
        if (fails) copy_failed = true;
        if (copy_failed) return;
        @memset(b.bytes()[0..len], 0);
    }

    pub fn copyFailed(_: Device) bool {
        defer copy_failed = false;
        return copy_failed;
    }

    pub fn stillRunning(_: Device) bool {
        if (hangs) skipped += 1;
        return hangs;
    }

    /// No Apple GPU: every choice of kernels falls to the plain ones.
    pub fn gpuGen(_: Device) usize {
        return 0;
    }

    pub fn cores(_: Device) usize {
        return 0;
    }

    pub fn dynamicCaching(_: Device) bool {
        return false;
    }

    pub fn matrixUnits(_: Device) bool {
        return false;
    }

    pub fn leaveUnits(_: Device) void {}

    pub fn metal41(_: Device) bool {
        return false;
    }

    pub fn name(_: Device) []const u8 {
        return "plain memory";
    }

    pub fn architecture(_: Device) []const u8 {
        return "none";
    }

    pub fn maxBufferLength(_: Device) usize {
        return std.math.maxInt(usize);
    }

    pub fn recommendedMaxWorkingSetSize(_: Device) u64 {
        return std.math.maxInt(u64);
    }

    pub fn bufferNoCopy(_: Device, _: []align(std.heap.page_size_min) const u8) !Buffer {
        return error.NoGpu;
    }

    pub fn library(_: Device, _: []const u8, _: []const Macro, _: usize, _: ?*[]const u8) !Id {
        return null;
    }

    pub fn compileWide(_: Device, _: bool) void {}

    pub fn pipeline(_: Device, _: Id, function: []const u8) !Pipeline {
        return .{ .id = null, .name = function };
    }

    pub fn event(_: Device) !Event {
        return error.NoGpu;
    }

    pub fn commands(_: Device) Commands {
        noGpu();
    }

    pub fn concurrent(_: Device) Commands {
        noGpu();
    }

    pub fn currentAllocatedSize(_: Device) usize {
        return allocated.load(.monotonic);
    }
};

pub const Buffer = struct {
    /// Its `Held`.
    id: Id,

    const Held = struct { memory: []align(std.heap.page_size_min) u8 };

    fn at(id: *const anyopaque) *const Held {
        return @ptrCast(@alignCast(id));
    }

    pub fn len(self: Buffer) usize {
        return self.bytes().len;
    }

    pub fn bytes(self: Buffer) []u8 {
        return at(self.id.?).memory;
    }

    pub fn as(self: Buffer, comptime T: type) []T {
        const b = at(self.id.?).memory;
        return @as([*]T, @ptrCast(b.ptr))[0 .. b.len / @sizeOf(T)];
    }

    pub fn key(self: Buffer) usize {
        return @intFromPtr(self.id);
    }

    pub fn deinit(self: Buffer) void {
        const held = at(self.id orelse return);
        _ = allocated.fetchSub(held.memory.len, .monotonic);
        std.heap.page_allocator.free(held.memory);
        std.heap.page_allocator.destroy(held);
    }
};

/// As Metal's, over this file's buffers.
pub const Arg = union(enum) {
    buf: struct { Buffer, usize },
    bytes: []const u8,
    none,

    pub fn of(b: Buffer) Arg {
        return .{ .buf = .{ b, 0 } };
    }

    pub const mask = metal.Arg.mask;
};

pub const Pipeline = metal.Pipeline;

pub const Event = struct {
    id: Id,
    last: u64 = 0,

    pub fn deinit(_: Event) void {}
};

fn noGpu() noreturn {
    @panic("a unit test came to a command buffer: there is no GPU here (src/host.zig)");
}

/// Never made (`Device.commands`): its functions are there for the engine to compile.
pub const Commands = struct {
    cb: Id,
    enc: Id,
    at: u64,

    pub fn setPipeline(_: Commands, _: Pipeline) void {
        noGpu();
    }
    pub fn setBuffer(_: Commands, _: Buffer, _: usize, _: usize) void {
        noGpu();
    }
    pub fn setOffset(_: Commands, _: usize, _: usize) void {
        noGpu();
    }
    pub fn setBytes(_: Commands, _: []const u8, _: usize) void {
        noGpu();
    }
    pub fn dispatch(_: Commands, _: [3]usize, _: [3]usize) void {
        noGpu();
    }
    pub fn dispatchFrom(_: Commands, _: Buffer, _: usize, _: [3]usize) void {
        noGpu();
    }
    pub fn barrier(_: Commands) void {
        noGpu();
    }
    pub fn launch(_: Commands, _: anytype, _: []const Arg) !void {
        noGpu();
    }
    pub fn setArgs(_: Commands, _: []const Arg) void {
        noGpu();
    }
    pub fn commit(_: Commands) void {
        noGpu();
    }
    pub fn commitIdle(_: Commands) void {
        noGpu();
    }
    pub fn commitCounted(_: Commands, _: *Event) u64 {
        noGpu();
    }
    pub fn poll(_: Commands, _: Event, _: u64, _: f64) !void {
        noGpu();
    }
    pub fn marks(_: Commands, _: Buffer) void {
        noGpu();
    }
    pub fn keep(_: Commands) void {
        noGpu();
    }
    pub fn over(_: Commands) bool {
        noGpu();
    }
    pub fn close(_: Commands) !void {
        noGpu();
    }
    pub fn wait(_: Commands) !void {
        noGpu();
    }
    pub fn waitFor(_: Commands, _: f64) !void {
        noGpu();
    }
    pub fn sleep(_: Commands, _: f64) !void {
        noGpu();
    }
    pub fn spin(_: Commands) !void {
        noGpu();
    }
    pub fn times(_: Commands) ?Times {
        noGpu();
    }
    pub fn gpuSeconds(_: Commands) ?f64 {
        noGpu();
    }
};
