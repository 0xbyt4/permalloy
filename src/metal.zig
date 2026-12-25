//! Metal through `objc_msgSend`: device, buffers, runtime-compiled kernels, compute dispatch. Nothing else of Metal
//! is wrapped. Objects are retained `id`s; transient ones live in an autorelease pool the caller opens (`Pool`).
const std = @import("std");
const os = @import("os.zig");

pub const Id = ?*opaque {};
const Sel = ?*opaque {};

extern "objc" fn objc_getClass(name: [*:0]const u8) Id;
extern "objc" fn sel_registerName(name: [*:0]const u8) Sel;
extern "objc" fn objc_msgSend() void;
extern "objc" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "objc" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;
extern "Metal" fn MTLCreateSystemDefaultDevice() Id;
extern "IOKit" fn IOServiceMatching(name: [*:0]const u8) ?*anyopaque;
extern "IOKit" fn IOServiceGetMatchingService(main_port: u32, matching: ?*anyopaque) u32;
extern "IOKit" fn IORegistryEntryCreateCFProperty(entry: u32, key: Id, allocator: ?*anyopaque, options: u32) Id;
extern "IOKit" fn IOObjectRelease(obj: u32) c_int;

/// Now on the clock of a command buffer's `GPUStartTime` (mach_absolute_time, in seconds).
pub fn hostSeconds() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.UPTIME_RAW, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) / 1e9;
}

/// `[target sel:args...]` returning `R`. The selector is looked up once: a forward sends thousands.
pub fn msg(comptime R: type, target: Id, comptime sel: [:0]const u8, args: anytype) R {
    // A type per selector: it captures `sel`, so Zig does not share it between them.
    const S = struct {
        const name = sel;
        var id: Sel = null;
    };
    if (S.id == null) S.id = sel_registerName(S.name);
    const A = @TypeOf(args);
    const t = @typeInfo(A).@"struct".field_types;
    const F = switch (t.len) {
        0 => *const fn (Id, Sel) callconv(.c) R,
        1 => *const fn (Id, Sel, t[0]) callconv(.c) R,
        2 => *const fn (Id, Sel, t[0], t[1]) callconv(.c) R,
        3 => *const fn (Id, Sel, t[0], t[1], t[2]) callconv(.c) R,
        4 => *const fn (Id, Sel, t[0], t[1], t[2], t[3]) callconv(.c) R,
        5 => *const fn (Id, Sel, t[0], t[1], t[2], t[3], t[4]) callconv(.c) R,
        else => @compileError("msg: too many arguments"),
    };
    const fp: F = @ptrCast(&objc_msgSend);
    return @call(.auto, fp, .{ target, S.id } ++ args);
}

pub fn retain(o: Id) Id {
    return msg(Id, o, "retain", .{});
}

pub fn release(o: Id) void {
    msg(void, o, "release", .{});
}

pub const Pool = struct {
    p: ?*anyopaque,
    pub fn open() Pool {
        return .{ .p = objc_autoreleasePoolPush() };
    }
    pub fn close(self: Pool) void {
        objc_autoreleasePoolPop(self.p);
    }
};

/// An autoreleased NSString copy of `s`.
pub fn nsString(s: []const u8) Id {
    const alloc = msg(Id, objc_getClass("NSString"), "alloc", .{});
    const str = msg(Id, alloc, "initWithBytes:length:encoding:", .{ s.ptr, s.len, @as(usize, 4) });
    return msg(Id, str, "autorelease", .{});
}

pub fn utf8(ns: Id) []const u8 {
    if (ns == null) return "";
    return std.mem.span(msg([*:0]const u8, ns, "UTF8String", .{}));
}

fn nsNumber(v: i64) Id {
    return msg(Id, objc_getClass("NSNumber"), "numberWithLongLong:", .{v});
}

pub const Size = extern struct { w: usize, h: usize, d: usize };

pub const Macro = struct { name: []const u8, value: i64 };

/// `Device.leaveUnits`.
var units_left = false;

/// Every buffer of the process, kept resident (macOS 15 on, else null). The system otherwise lets go of a buffer's
/// memory a second or two after its last use, and the next forward waits a third of a second to get the weights'
/// back. It lets go after GPU idle despite the standing request, so a thread asks again every second, as MLX's
/// does (mlx/backend/metal/resident.cpp). The set is asked for but is not the command queue's (`addResidencySet:`):
/// a queue's set must be resident whole before any of its command buffers starts, and while a reply was decoded the
/// next one then waited 5 to 370 ms (seen up to 4 s) at a tick of a driver timer of one second, from some four seconds
/// after the last prefill on; a buffer of a queue with no set ran at once meanwhile. Metal makes the buffers a command
/// buffer binds resident by itself. PERMALLOY_SET_ON_QUEUE (bench): the set is the queue's.
var resident: Id = null;
var resident_lock: os.Mutex = .{};

fn stayResident() void {
    while (true) {
        _ = std.c.nanosleep(&.{ .sec = 1, .nsec = 0 }, null);
        resident_lock.lock();
        defer resident_lock.unlock();
        msg(void, resident, "requestResidency", .{});
    }
}

pub const Device = struct {
    dev: Id,
    queue: Id,

    pub fn init() !Device {
        const dev = MTLCreateSystemDefaultDevice() orelse return error.NoMetalDevice;
        const queue = msg(Id, dev, "newCommandQueue", .{}) orelse return error.NoMetalDevice;
        if (ends == null) ends = msg(Id, dev, "newSharedEvent", .{}) orelse return error.OutOfMemory;
        if (resident == null) if (objc_getClass("MTLResidencySetDescriptor")) |class| {
            const desc = msg(Id, msg(Id, class, "alloc", .{}), "init", .{});
            defer release(desc);
            var err: Id = null;
            resident = msg(Id, dev, "newResidencySetWithDescriptor:error:", .{ desc, &err });
            if (resident != null) {
                msg(void, resident, "requestResidency", .{});
                if (@import("model.zig").knob("PERMALLOY_SET_ON_QUEUE") != null) msg(void, queue, "addResidencySet:", .{resident});
                if (@import("model.zig").knob("PERMALLOY_ASK_ONCE") == null) (try std.Thread.spawn(.{}, stayResident, .{})).detach();
            }
        };
        return .{ .dev = dev, .queue = queue };
    }

    pub fn name(self: Device) []const u8 {
        return utf8(msg(Id, self.dev, "name", .{}));
    }

    /// The GPU family, `applegpu_g17s` on an M5 Ultra.
    pub fn architecture(self: Device) []const u8 {
        return utf8(msg(Id, msg(Id, self.dev, "architecture", .{}), "name", .{}));
    }

    /// The Apple GPU architecture generation number (13 = M1, 14 = M2, 15 = M3, 16 = M4, 17 = M5).
    /// PERMALLOY_GPU_GEN (bench): an older one, whose paths this GPU then takes. That checks their results, not their speed.
    pub fn gpuGen(self: Device) usize {
        const own = self.ownGen();
        const v = @import("model.zig").knob("PERMALLOY_GPU_GEN") orelse return own;
        return @min(own, std.fmt.parseInt(usize, std.mem.span(v), 10) catch own);
    }

    fn ownGen(self: Device) usize {
        const arch = self.architecture();
        const at = (std.mem.indexOf(u8, arch, "gpu_g") orelse return 0) + 5;
        var end = at;
        while (end < arch.len and std.ascii.isDigit(arch[end])) end += 1;
        return std.fmt.parseInt(usize, arch[at..end], 10) catch 0;
    }

    /// GPU cores, as the registry's accelerator has them (0 if it does not say).
    pub fn cores(_: Device) usize {
        const pool = Pool.open();
        defer pool.close();
        const service = IOServiceGetMatchingService(0, IOServiceMatching("AGXAccelerator"));
        if (service == 0) return 0;
        defer _ = IOObjectRelease(service);
        const count = IORegistryEntryCreateCFProperty(service, nsString("gpu-core-count"), null, 0) orelse return 0;
        defer release(count);
        return msg(usize, count, "unsignedLongValue", .{});
    }

    /// Whether the GPU has Dynamic Caching (M3 / generation 15 on): M1/M2 have smaller static threadgroup limits.
    pub fn dynamicCaching(self: Device) bool {
        return self.gpuGen() >= 15;
    }

    /// Whether the kernels of the matrix units run: generation 17 (M5) on, until `leaveUnits`.
    pub fn matrixUnits(self: Device) bool {
        return self.gpuGen() >= 17 and !units_left;
    }

    /// No matrix units from here on, in this process (src/units.zig).
    pub fn leaveUnits(_: Device) void {
        units_left = true;
    }

    pub fn maxBufferLength(self: Device) usize {
        return msg(usize, self.dev, "maxBufferLength", .{});
    }

    pub fn recommendedMaxWorkingSetSize(self: Device) u64 {
        return msg(u64, self.dev, "recommendedMaxWorkingSetSize", .{});
    }

    pub fn currentAllocatedSize(self: Device) usize {
        return msg(usize, self.dev, "currentAllocatedSize", .{});
    }

    /// Zero-filled shared-storage buffer.
    pub fn buffer(self: Device, len: usize) !Buffer {
        const b = msg(Id, self.dev, "newBufferWithLength:options:", .{ len, @as(usize, 0) }) orelse return error.OutOfMemory;
        return keep(b);
    }

    /// A buffer the host reads and writes: on Metal every buffer is, and `publish` / `fetch` have nothing to move.
    pub fn hostBuffer(self: Device, len: usize) !Buffer {
        return self.buffer(len);
    }

    pub fn publish(_: Device, _: Buffer, _: usize, _: usize) void {}

    pub fn fetch(_: Device, _: Buffer, _: usize, _: usize) void {}

    /// A buffer over caller memory (page-aligned address and length), which must outlive it.
    pub fn bufferNoCopy(self: Device, bytes: []align(std.heap.page_size_min) const u8) !Buffer {
        const b = msg(Id, self.dev, "newBufferWithBytesNoCopy:length:options:deallocator:", .{ bytes.ptr, bytes.len, @as(usize, 0), @as(Id, null) }) orelse return error.NoCopyBufferFailed;
        return keep(b);
    }

    fn keep(b: Id) Buffer {
        if (resident) |set| {
            resident_lock.lock();
            defer resident_lock.unlock();
            msg(void, set, "addAllocation:", .{b});
            msg(void, set, "commit", .{});
        }
        return .{ .id = b };
    }

    /// Whether the system's Metal is 4.1 (macOS 27 on), whose tensor operations read weights of 4 bits.
    pub fn metal41(_: Device) bool {
        const Version = extern struct { major: isize, minor: isize, patch: isize };
        const info = msg(Id, objc_getClass("NSProcessInfo"), "processInfo", .{});
        return msg(Version, info, "operatingSystemVersion", .{}).major >= 27;
    }

    /// Compiles `source` with integer preprocessor macros, as Metal 4.`minor`. `diag` receives the compiler's message on
    /// failure.
    pub fn library(self: Device, source: []const u8, macros: []const Macro, minor: usize, diag: ?*[]const u8) !Id {
        const opts = msg(Id, msg(Id, objc_getClass("MTLCompileOptions"), "alloc", .{}), "init", .{});
        defer release(opts);
        const dict = msg(Id, objc_getClass("NSMutableDictionary"), "dictionary", .{});
        for (macros) |m| msg(void, dict, "setObject:forKey:", .{ nsNumber(m.value), nsString(m.name) });
        msg(void, opts, "setPreprocessorMacros:", .{dict});
        msg(void, opts, "setLanguageVersion:", .{(4 << 16) + minor}); // MTLLanguageVersion4_0 on: tensor ops
        msg(void, opts, "setMathMode:", .{@as(isize, 0)}); // MTLMathModeSafe: no reassociation, NaN/inf honoured
        var err: Id = null;
        const lib = msg(Id, self.dev, "newLibraryWithSource:options:error:", .{ nsString(source), opts, &err });
        if (lib == null) {
            if (diag) |d| d.* = utf8(msg(Id, err, "localizedDescription", .{}));
            return error.KernelCompileFailed;
        }
        return lib;
    }

    /// Whether Metal compiles on as many CPU threads as the machine allows (macOS 13.3 on), not on its few by default.
    pub fn compileWide(self: Device, on: bool) void {
        msg(void, self.dev, "setShouldMaximizeConcurrentCompilation:", .{on});
    }

    pub fn pipeline(self: Device, lib: Id, function: []const u8) !Pipeline {
        const func = msg(Id, lib, "newFunctionWithName:", .{nsString(function)}) orelse return error.KernelFunctionMissing;
        defer release(func);
        var err: Id = null;
        var info: Id = null;
        // MTLPipelineOptionBindingInfo: the reflection says which buffers the function may write.
        const p = msg(Id, self.dev, "newComputePipelineStateWithFunction:options:reflection:error:", .{ func, @as(usize, 1), &info, &err }) orelse {
            std.debug.print("pipeline {s}: {s}\n", .{ function, utf8(msg(Id, err, "localizedDescription", .{})) });
            return error.PipelineFailed;
        };
        var out = Pipeline{ .id = p, .name = function };
        const bindings = msg(Id, info, "bindings", .{});
        for (0..msg(usize, bindings, "count", .{})) |i| {
            const b = msg(Id, bindings, "objectAtIndex:", .{i});
            // MTLBindingTypeBuffer, and an access other than MTLBindingAccessReadOnly: a `device` (not `const`) buffer.
            if (msg(isize, b, "type", .{}) != 0) continue;
            const bit = @as(u32, 1) << @intCast(msg(usize, b, "index", .{}));
            out.buffers |= bit;
            if (msg(isize, b, "access", .{}) != 0) out.writes |= bit;
        }
        out.fits = msg(usize, p, "staticThreadgroupMemoryLength", .{}) <= msg(usize, self.dev, "maxThreadgroupMemoryLength", .{});
        return out;
    }

    /// `len` bytes of `to` at `to_at` = those of `from` at `from_at` (elsewhere, if in one buffer), on the GPU: tens
    /// of megabytes that never pass through the CPU.
    pub fn copy(self: Device, to: Buffer, to_at: usize, from: Buffer, from_at: usize, len: usize) void {
        self.blit("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", .{ from.id, from_at, to.id, to_at, len });
    }

    /// The first `len` bytes of b = 0, on the GPU.
    pub fn zero(self: Device, b: Buffer, len: usize) void {
        self.blit("fillBuffer:range:value:", .{ b.id, @as(usize, 0), len, @as(u8, 0) });
    }

    /// One blit, waited for. None after one that failed, until `copyFailed` is asked: the caller throws all of them
    /// away, and a GPU that does not answer would take `patience` over each of a conversation's marks.
    fn blit(self: Device, comptime sel: [:0]const u8, args: anytype) void {
        if (blit_failed.load(.acquire)) return;
        const pool = Pool.open();
        defer pool.close();
        const cb = msg(Id, self.queue, "commandBuffer", .{});
        const enc = msg(Id, cb, "blitCommandEncoder", .{});
        msg(void, enc, sel, args);
        const cmds = Commands{ .cb = cb, .enc = enc, .at = nextEnd() };
        cmds.commit();
        cmds.wait() catch blit_failed.store(true, .release);
    }

    /// Whether a `copy` or a `zero` failed since this was last asked: neither raises it itself.
    pub fn copyFailed(_: Device) bool {
        return blit_failed.swap(false, .acq_rel);
    }

    /// Whether a command buffer whose wait ran out of time is still not over.
    pub fn stillRunning(_: Device) bool {
        var running = false;
        for (&outlasted) |*o| if (o.* != null) {
            if (msg(usize, o.*, "status", .{}) >= 4) {
                release(o.*);
                o.* = null;
            } else running = true;
        };
        return running;
    }

    pub fn event(self: Device) !Event {
        return .{ .id = msg(Id, self.dev, "newSharedEvent", .{}) orelse return error.OutOfMemory };
    }

    pub fn commands(self: Device) Commands {
        const cb = msg(Id, self.queue, "commandBuffer", .{});
        return .{ .cb = cb, .enc = msg(Id, cb, "computeCommandEncoder", .{}), .at = nextEnd() };
    }

    /// `commands` whose dispatches may run alongside each other: those that must wait call `barrier` first.
    pub fn concurrent(self: Device) Commands {
        const cb = msg(Id, self.queue, "commandBuffer", .{});
        return .{ .cb = cb, .enc = msg(Id, cb, "computeCommandEncoderWithDispatchType:", .{@as(usize, 1)}), .at = nextEnd() };
    }
};

pub const Buffer = struct {
    id: Id,

    pub fn len(self: Buffer) usize {
        return msg(usize, self.id, "length", .{});
    }

    pub fn bytes(self: Buffer) []u8 {
        return msg([*]u8, self.id, "contents", .{})[0..self.len()];
    }

    pub fn as(self: Buffer, comptime T: type) []T {
        const b = self.bytes();
        return @as([*]T, @ptrCast(@alignCast(b.ptr)))[0 .. b.len / @sizeOf(T)];
    }

    /// What `==` on two buffers asks: the same object.
    pub fn key(self: Buffer) usize {
        return @intFromPtr(self.id);
    }

    pub fn deinit(self: Buffer) void {
        if (resident) |set| {
            resident_lock.lock();
            defer resident_lock.unlock();
            msg(void, set, "removeAllocation:", .{self.id});
            msg(void, set, "commit", .{});
        }
        release(self.id);
    }
};

pub const Pipeline = struct {
    id: Id,
    /// Its function.
    name: []const u8 = "",
    /// The buffer indices its function declares, a bit each, and those it may write.
    buffers: u32 = 0,
    writes: u32 = 0,
    /// Whether its threadgroup memory is within the GPU's.
    fits: bool = true,

    /// Whether this GPU runs it in threadgroups of `group` threads: the limit falls with the registers it takes, and
    /// differs between GPUs.
    pub fn holds(self: Pipeline, group: [3]usize) bool {
        return self.fits and group[0] * group[1] * group[2] <= msg(usize, self.id, "maxTotalThreadsPerThreadgroup", .{});
    }

    /// An error unless `bound` (a bit an index) has every buffer the function declares, and this GPU holds its
    /// threadgroups of `group` threads. An index left out is no error to Metal: the dispatch takes the buffer that an
    /// earlier one left there, and writes it if it is one the function writes. A pipeline only listed
    /// (`kernels.Kernels.list`) passes.
    pub fn check(self: Pipeline, bound: u32, group: [3]usize) !void {
        if (self.id == null) return;
        const left = self.buffers & ~bound;
        if (left != 0) {
            std.debug.print("kernel {s}: no buffer is bound at index {d}\n", .{ self.name, @ctz(left) });
            return error.KernelBufferUnbound;
        }
        if (!self.holds(group)) {
            std.debug.print("kernel {s}: this GPU does not hold its threadgroups of {d} x {d} x {d}\n", .{ self.name, group[0], group[1], group[2] });
            return error.KernelTooLarge;
        }
    }
};

/// What a dispatch binds at an index: a buffer from an offset on, or bytes copied into the command buffer.
pub const Arg = union(enum) {
    buf: struct { Buffer, usize },
    bytes: []const u8,
    /// Nothing: the kernel has no buffer there.
    none,

    pub fn of(b: Buffer) Arg {
        return .{ .buf = .{ b, 0 } };
    }

    /// The indices that `n` arguments take from 0 on, a bit each.
    pub fn mask(n: usize) u32 {
        return @intCast((@as(u64, 1) << @intCast(n)) - 1);
    }
};

/// A count the GPU raises at the end of a command buffer, which the CPU can poll. It is there 0.02 ms after the GPU's
/// end; the buffer's status says so after 0.06 ms, and a thread asleep in `Commands.wait` runs again after 0.08 ms
/// (M5 Pro, medians of 300).
pub const Event = struct {
    id: Id,
    /// The count the last buffer committed with it raises it to.
    last: u64 = 0,

    fn reached(self: Event, at: u64) bool {
        return msg(u64, self.id, "signaledValue", .{}) >= at;
    }

    pub fn deinit(self: Event) void {
        release(self.id);
    }
};

/// `Device.copyFailed`.
var blit_failed: std.atomic.Value(bool) = .init(false);

/// How long, in seconds, the GPU may take over one command buffer before its wait ends in error.GpuTimeout: many times
/// the longest chunk forward's, also beside other programs on the GPU and with weights still to come from the disk.
pub const patience = 120;

/// The count the GPU raises at the end of every command buffer in turn, for `Commands.wait` to sleep on: a wait for a
/// status alone (`waitUntilCompleted`) has no limit. The buffers are committed in the order they are made in.
var ends: Id = null;
var ends_made: std.atomic.Value(u64) = .init(0);

fn nextEnd() u64 {
    return ends_made.fetchAdd(1, .monotonic) + 1;
}

/// The command buffers whose wait ran out of time, kept until they are over (`Device.stillRunning`).
var outlasted: [8]Id = @splat(null);

/// One command buffer with one compute encoder: encode dispatches, then `commit` (and `wait`).
pub const Commands = struct {
    cb: Id,
    enc: Id,
    /// Its count on `ends`.
    at: u64,

    pub fn setPipeline(self: Commands, p: Pipeline) void {
        msg(void, self.enc, "setComputePipelineState:", .{p.id});
    }

    pub fn setBuffer(self: Commands, b: Buffer, offset: usize, index: usize) void {
        msg(void, self.enc, "setBuffer:offset:atIndex:", .{ b.id, offset, index });
    }

    /// The buffer already at `index`, from another offset.
    pub fn setOffset(self: Commands, offset: usize, index: usize) void {
        msg(void, self.enc, "setBufferOffset:atIndex:", .{ offset, index });
    }

    pub fn setBytes(self: Commands, bytes: []const u8, index: usize) void {
        msg(void, self.enc, "setBytes:length:atIndex:", .{ bytes.ptr, bytes.len, index });
    }

    /// `groups` threadgroups of `group` threads each, per axis.
    pub fn dispatch(self: Commands, groups: [3]usize, group: [3]usize) void {
        msg(void, self.enc, "dispatchThreadgroups:threadsPerThreadgroup:", .{
            Size{ .w = groups[0], .h = groups[1], .d = groups[2] },
            Size{ .w = group[0], .h = group[1], .d = group[2] },
        });
    }

    /// `dispatch` with the threadgroups the GPU finds in `b` at `offset` (three u32) once it gets there.
    pub fn dispatchFrom(self: Commands, b: Buffer, offset: usize, group: [3]usize) void {
        msg(void, self.enc, "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:", .{ b.id, offset, Size{ .w = group[0], .h = group[1], .d = group[2] } });
    }

    /// In a `concurrent` encoder: the dispatches after this one wait for those before it and see their writes.
    pub fn barrier(self: Commands) void {
        msg(void, self.enc, "memoryBarrierWithScope:", .{@as(usize, 1)}); // MTLBarrierScopeBuffers
    }

    /// `args` at the indices from 0 on, and `l` (`kernels.Launch`) over them, checked (`Pipeline.check`).
    pub fn launch(self: Commands, l: anytype, args: []const Arg) !void {
        var bound: u32 = 0;
        for (args, 0..) |arg, i| if (arg != .none) {
            bound |= @as(u32, 1) << @intCast(i);
        };
        try l.pipeline.check(bound, l.group);
        self.setPipeline(l.pipeline);
        self.setArgs(args);
        self.dispatch(l.groups, l.group);
    }

    pub fn setArgs(self: Commands, args: []const Arg) void {
        for (args, 0..) |arg, i| switch (arg) {
            .buf => |b| self.setBuffer(b[0], b[1], i),
            .bytes => |b| self.setBytes(b, i),
            .none => {},
        };
    }

    pub fn commit(self: Commands) void {
        msg(void, self.enc, "endEncoding", .{});
        msg(void, self.cb, "encodeSignalEvent:value:", .{ ends, self.at });
        msg(void, self.cb, "commit", .{});
    }

    /// `commit` of a buffer nobody waits for, which may end after one committed later.
    pub fn commitIdle(self: Commands) void {
        msg(void, self.enc, "endEncoding", .{});
        msg(void, self.cb, "commit", .{});
    }

    /// `commit`, and `e` counts one up once the GPU is done with the buffer: that count, for `poll`.
    pub fn commitCounted(self: Commands, e: *Event) u64 {
        e.last += 1;
        msg(void, self.enc, "endEncoding", .{});
        msg(void, self.cb, "encodeSignalEvent:value:", .{ e.id, e.last });
        msg(void, self.cb, "encodeSignalEvent:value:", .{ ends, self.at });
        msg(void, self.cb, "commit", .{});
        return e.last;
    }

    /// Polls `e` until it is at the count `commitCounted` gave: what the buffer wrote is then there to read. Its
    /// status and its times may come later (`over`). error.GpuTimeout: neither came within `limit` seconds.
    pub fn poll(self: Commands, e: Event, at: u64, limit: f64) !void {
        const from = hostSeconds();
        while (true) {
            for (0..256) |_| {
                if (e.reached(at)) return;
                std.atomic.spinLoopHint();
            }
            // A buffer that failed may never count.
            if (self.over()) return self.wait();
            if (hostSeconds() - from > limit) return self.outlast();
        }
    }

    /// Counts as a write to `b`: a command buffer that reads it waits for this one.
    pub fn marks(self: Commands, b: Buffer) void {
        msg(void, self.enc, "useResource:usage:", .{ b.id, @as(usize, 3) }); // MTLResourceUsageRead | Write
    }

    /// Keeps the buffer past the pool it was made in, until `close`.
    pub fn keep(self: Commands) void {
        _ = msg(Id, self.cb, "retain", .{});
    }

    /// Whether the GPU is done with it, well or not.
    pub fn over(self: Commands) bool {
        return msg(usize, self.cb, "status", .{}) >= 4; // MTLCommandBufferStatusCompleted, and past it Error
    }

    /// Lets go of a buffer kept, once it is `over`. An error it ended with is raised.
    pub fn close(self: Commands) !void {
        defer release(self.cb);
        try self.wait();
    }

    /// Sleeps until the buffer is over; the error it ended with is raised. error.GpuTimeout: `patience` ran out.
    pub fn wait(self: Commands) !void {
        return self.waitFor(patience);
    }

    pub fn waitFor(self: Commands, limit: f64) !void {
        const from = hostSeconds();
        try self.sleep(limit);
        // The status comes some 0.05 ms after the count.
        try self.spinFrom(from, limit);
    }

    /// Sleeps until the GPU is done with the buffer: its status may come later. A buffer that fails may raise no count,
    /// so the status is looked at ten times a second.
    pub fn sleep(self: Commands, limit: f64) !void {
        const from = hostSeconds();
        while (!self.over()) {
            if (msg(bool, ends, "waitUntilSignaledValue:timeoutMS:", .{ self.at, @as(u64, @intFromFloat(@min(100, limit * 1e3))) })) return;
            if (hostSeconds() - from > limit) return self.outlast();
        }
    }

    /// PERMALLOY_SPIN: `wait` by polling the status, not by sleeping.
    pub fn spin(self: Commands) !void {
        return self.spinFrom(hostSeconds(), patience);
    }

    fn spinFrom(self: Commands, from: f64, limit: f64) !void {
        while (!self.over()) {
            for (0..64) |_| std.atomic.spinLoopHint();
            if (hostSeconds() - from > limit) return self.outlast();
        }
        if (msg(usize, self.cb, "status", .{}) != 4) { // MTLCommandBufferStatusCompleted
            std.debug.print("command buffer: {s}\n", .{utf8(msg(Id, msg(Id, self.cb, "error", .{}), "localizedDescription", .{}))});
            return error.GpuCommandFailed;
        }
    }

    /// The buffer is still running: kept, for the next request to know (`Device.stillRunning`).
    fn outlast(self: Commands) error{GpuTimeout} {
        for (&outlasted) |*o| if (o.* == null) {
            o.* = msg(Id, self.cb, "retain", .{});
            break;
        };
        return error.GpuTimeout;
    }

    /// When the driver took this command buffer and the GPU ran it; null where a stamp is missing. Valid after a wait for
    /// the status (`wait`, `spin`): `poll` ends before the stamps are there.
    pub fn times(self: Commands) ?Times {
        return .of(msg(f64, self.cb, "kernelStartTime", .{}), msg(f64, self.cb, "GPUStartTime", .{}), msg(f64, self.cb, "GPUEndTime", .{}));
    }

    /// Seconds the GPU spent on this command buffer, as `times`.
    pub fn gpuSeconds(self: Commands) ?f64 {
        return if (self.times()) |t| t.gpu() else null;
    }
};

/// A command buffer's stamps, in seconds on the host's clock.
pub const Times = struct {
    kernel_start: f64,
    gpu_start: f64,
    gpu_end: f64,

    /// Null where Metal has not filled in all three: one still at 0 makes a duration of the machine's uptime.
    pub fn of(kernel_start: f64, gpu_start: f64, gpu_end: f64) ?Times {
        if (kernel_start == 0 or gpu_start == 0 or gpu_end == 0) return null;
        return .{ .kernel_start = kernel_start, .gpu_start = gpu_start, .gpu_end = gpu_end };
    }

    pub fn gpu(t: Times) f64 {
        return t.gpu_end - t.gpu_start;
    }
};

test "a command buffer with a stamp still at zero has no times" {
    const t = Times.of(393535.0, 393535.1, 393535.4).?;
    try std.testing.expectApproxEqAbs(0.3, t.gpu(), 1e-6);
    try std.testing.expectEqual(null, Times.of(393535.0, 0, 393535.4));
    try std.testing.expectEqual(null, Times.of(393535.0, 393535.1, 0));
    try std.testing.expectEqual(null, Times.of(0, 393535.1, 393535.4));
}

test "a copy after one that failed is not begun, and still counts as failed" {
    // No device and no queue: a command buffer of theirs would be waited for until `patience` ran out.
    const dev = Device{ .dev = null, .queue = null };
    const none = Buffer{ .id = null };
    blit_failed.store(true, .release);
    const from = hostSeconds();
    dev.copy(none, 0, none, 0, 16);
    dev.zero(none, 16);
    try std.testing.expect(hostSeconds() - from < 1);
    try std.testing.expect(dev.copyFailed());
    try std.testing.expect(!dev.copyFailed());
}
