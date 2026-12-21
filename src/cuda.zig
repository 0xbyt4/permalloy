//! CUDA through the driver API and NVRTC, both opened with dlopen when the first device is asked for: nothing to
//! link, and a machine without them gets a message instead of a loader error. The surface is metal.zig's: a
//! device, buffers, kernels compiled at run time from source specialised by integer macros, and a command stream
//! that launches them. Where Metal's memory is shared, a CUDA buffer is the GPU's alone: one the host reads or
//! writes is a `hostBuffer` (pinned memory beside the device copy), and `publish` / `fetch` move the part of it
//! that changed, in order with the launches (on Metal they do nothing).
//!
//! Compiled kernels are kept as cubins in ~/.cache/openmx, named by a hash of their source, macros and the compiler.
const std = @import("std");
const os = @import("os.zig");

extern "c" fn dlopen(path: [*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, name: [*:0]const u8) ?*anyopaque;
const RTLD_NOW = 2;

pub const Id = ?*anyopaque;
const Ptr = ?*anyopaque;
pub const Dptr = u64;
const Result = c_int;

pub const Macro = struct { name: []const u8, value: i64 };

/// What the driver API gives, by exported name.
const Driver = struct {
    cuInit: *const fn (c_uint) callconv(.c) Result,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) Result,
    cuDeviceGetName: *const fn ([*]u8, c_int, c_int) callconv(.c) Result,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) Result,
    cuDeviceTotalMem_v2: *const fn (*usize, c_int) callconv(.c) Result,
    cuDevicePrimaryCtxRetain: *const fn (*Ptr, c_int) callconv(.c) Result,
    cuCtxSetCurrent: *const fn (Ptr) callconv(.c) Result,
    cuMemAlloc_v2: *const fn (*Dptr, usize) callconv(.c) Result,
    cuMemFree_v2: *const fn (Dptr) callconv(.c) Result,
    cuMemGetInfo_v2: *const fn (*usize, *usize) callconv(.c) Result,
    cuMemHostAlloc: *const fn (*Ptr, usize, c_uint) callconv(.c) Result,
    cuMemFreeHost: *const fn (Ptr) callconv(.c) Result,
    cuMemsetD8Async: *const fn (Dptr, u8, usize, Ptr) callconv(.c) Result,
    cuMemcpyHtoDAsync_v2: *const fn (Dptr, ?*const anyopaque, usize, Ptr) callconv(.c) Result,
    cuMemcpyDtoHAsync_v2: *const fn (?*anyopaque, Dptr, usize, Ptr) callconv(.c) Result,
    cuMemcpyDtoDAsync_v2: *const fn (Dptr, Dptr, usize, Ptr) callconv(.c) Result,
    cuModuleLoadData: *const fn (*Ptr, ?*const anyopaque) callconv(.c) Result,
    cuModuleGetFunction: *const fn (*Ptr, Ptr, [*:0]const u8) callconv(.c) Result,
    cuFuncGetAttribute: *const fn (*c_int, c_int, Ptr) callconv(.c) Result,
    cuFuncSetAttribute: *const fn (Ptr, c_int, c_int) callconv(.c) Result,
    cuLaunchKernel: *const fn (Ptr, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Ptr, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) Result,
    cuStreamCreate: *const fn (*Ptr, c_uint) callconv(.c) Result,
    cuStreamSynchronize: *const fn (Ptr) callconv(.c) Result,
    cuStreamWaitEvent: *const fn (Ptr, Ptr, c_uint) callconv(.c) Result,
    cuStreamBeginCapture_v2: *const fn (Ptr, c_int) callconv(.c) Result,
    cuStreamEndCapture: *const fn (Ptr, *Ptr) callconv(.c) Result,
    cuGraphInstantiateWithFlags: *const fn (*Ptr, Ptr, c_ulonglong) callconv(.c) Result,
    cuGraphLaunch: *const fn (Ptr, Ptr) callconv(.c) Result,
    cuGraphExecDestroy: *const fn (Ptr) callconv(.c) Result,
    cuGraphDestroy: *const fn (Ptr) callconv(.c) Result,
    cuEventCreate: *const fn (*Ptr, c_uint) callconv(.c) Result,
    cuEventRecord: *const fn (Ptr, Ptr) callconv(.c) Result,
    cuEventSynchronize: *const fn (Ptr) callconv(.c) Result,
    cuEventElapsedTime: *const fn (*f32, Ptr, Ptr) callconv(.c) Result,
    cuGetErrorString: *const fn (Result, *?[*:0]const u8) callconv(.c) Result,
};

const Nvrtc = struct {
    nvrtcVersion: *const fn (*c_int, *c_int) callconv(.c) c_int,
    nvrtcCreateProgram: *const fn (*Ptr, [*:0]const u8, [*:0]const u8, c_int, ?[*]const [*:0]const u8, ?[*]const [*:0]const u8) callconv(.c) c_int,
    nvrtcCompileProgram: *const fn (Ptr, c_int, [*]const [*:0]const u8) callconv(.c) c_int,
    nvrtcGetProgramLogSize: *const fn (Ptr, *usize) callconv(.c) c_int,
    nvrtcGetProgramLog: *const fn (Ptr, [*]u8) callconv(.c) c_int,
    nvrtcGetCUBINSize: *const fn (Ptr, *usize) callconv(.c) c_int,
    nvrtcGetCUBIN: *const fn (Ptr, [*]u8) callconv(.c) c_int,
    nvrtcDestroyProgram: *const fn (*Ptr) callconv(.c) c_int,
};

var driver: Driver = undefined;
var nvrtc: Nvrtc = undefined;
var device: ?Device = null;
/// OPENMX_PROFILE: the events that time a command buffer's launches.
var timing: ?[2]Ptr = null;
var init_lock: os.Mutex = .{};
/// Bytes of device memory held through `buffer` and friends.
var allocated = std.atomic.Value(usize).init(0);
/// Memory kept back from the card for what the driver and the kernels' modules take: the working set is the rest.
const reserve_bytes: usize = 768 << 20;

fn openLibrary(comptime T: type, names: []const [:0]const u8, comptime what: []const u8) !T {
    var out: T = undefined;
    const handle = for (names) |n| {
        if (dlopen(n, RTLD_NOW)) |h| break h;
    } else {
        std.debug.print("{s}: not found (looked for {s}); is the NVIDIA driver installed?\n", .{ what, names[0] });
        return error.NoCudaDevice;
    };
    inline for (@typeInfo(T).@"struct".field_names) |name| {
        const sym = dlsym(handle, name) orelse {
            std.debug.print("{s}: no symbol {s}\n", .{ what, name });
            return error.NoCudaDevice;
        };
        @field(out, name) = @ptrCast(sym);
    }
    return out;
}

fn fail(what: []const u8, r: Result) error{CudaFailed} {
    var msg: ?[*:0]const u8 = null;
    _ = driver.cuGetErrorString(r, &msg);
    std.debug.print("cuda {s}: {s} ({d})\n", .{ what, if (msg) |m| std.mem.span(m) else "?", r });
    return error.CudaFailed;
}

fn check(what: []const u8, r: Result) !void {
    if (r != 0) return fail(what, r);
}

/// The CUDA toolkit's include directory (for cuda_fp16.h), as NVRTC takes it: found once.
var include_flag: [std.fs.max_path_bytes:0]u8 = undefined;
var arch_flag: [32:0]u8 = undefined;
var cache_dir: ?[]const u8 = null;
var nvrtc_version: [2]c_int = .{ 0, 0 };

pub const Device = struct {
    ctx: Ptr,
    stream: Ptr,
    name_buf: [128]u8,
    sms: usize,
    major: c_int,
    minor: c_int,
    total: usize,
    shared_optin: usize,

    pub fn init() !Device {
        init_lock.lock();
        defer init_lock.unlock();
        if (device) |d| return d;
        driver = try openLibrary(Driver, &.{ "libcuda.so.1", "libcuda.so" }, "libcuda");
        nvrtc = try openLibrary(Nvrtc, &.{ "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "/opt/cuda/lib64/libnvrtc.so", "/usr/local/cuda/lib64/libnvrtc.so" }, "libnvrtc (the CUDA toolkit)");
        try check("init", driver.cuInit(0));
        var dev: c_int = 0;
        try check("device", driver.cuDeviceGet(&dev, 0));
        var d: Device = undefined;
        d.name_buf = @splat(0);
        try check("name", driver.cuDeviceGetName(&d.name_buf, d.name_buf.len, dev));
        try check("context", driver.cuDevicePrimaryCtxRetain(&d.ctx, dev));
        try check("context", driver.cuCtxSetCurrent(d.ctx));
        try check("stream", driver.cuStreamCreate(&d.stream, 1));
        var v: c_int = 0;
        try check("sms", driver.cuDeviceGetAttribute(&v, 16, dev)); // MULTIPROCESSOR_COUNT
        d.sms = @intCast(v);
        try check("major", driver.cuDeviceGetAttribute(&d.major, 75, dev));
        try check("minor", driver.cuDeviceGetAttribute(&d.minor, 76, dev));
        try check("shared", driver.cuDeviceGetAttribute(&v, 97, dev)); // MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        d.shared_optin = @intCast(v);
        try check("memory", driver.cuDeviceTotalMem_v2(&d.total, dev));
        _ = nvrtc.nvrtcVersion(&nvrtc_version[0], &nvrtc_version[1]);
        _ = std.fmt.bufPrintSentinel(&arch_flag, "--gpu-architecture=sm_{d}{d}", .{ d.major, d.minor }, 0) catch unreachable;
        findInclude();
        if (os.setting("OPENMX_PROFILE") != null) {
            var ev: [2]Ptr = undefined;
            for (&ev) |*e| try check("event", driver.cuEventCreate(e, 0));
            timing = ev;
        }
        device = d;
        return d;
    }

    /// Makes this device's context current on the calling thread: a thread other than the one that made the
    /// device has none.
    pub fn bind(self: Device) void {
        _ = driver.cuCtxSetCurrent(self.ctx);
    }

    pub fn name(self: *const Device) []const u8 {
        return std.mem.sliceTo(&self.name_buf, 0);
    }

    /// Streaming multiprocessors, what Metal calls cores.
    pub fn cores(self: Device) usize {
        return self.sms;
    }

    /// CUDA has the tensor cores the chunk family's kernels run on from Turing on; the row family is the same on all.
    pub fn matrixUnits(self: Device) bool {
        return self.major >= 8;
    }

    /// There is no Apple GPU generation: a GPU with caching of its own, which is every one CUDA runs on.
    pub fn dynamicCaching(_: Device) bool {
        return true;
    }

    pub fn maxBufferLength(self: Device) usize {
        return self.total;
    }

    /// The card's memory less what the driver keeps: what a model may take.
    pub fn recommendedMaxWorkingSetSize(self: Device) u64 {
        return self.total - reserve_bytes;
    }

    pub fn currentAllocatedSize(_: Device) usize {
        return allocated.load(.monotonic);
    }

    /// Bytes of the card's memory not yet taken by anything.
    pub fn freeMemory(self: Device) usize {
        self.bind();
        var free: usize = 0;
        var total: usize = 0;
        _ = driver.cuMemGetInfo_v2(&free, &total);
        return free;
    }

    /// Zero-filled device memory.
    pub fn buffer(self: Device, len: usize) !Buffer {
        const b = try self.raw(len);
        try check("memset", driver.cuMemsetD8Async(b.id, 0, b.len_, self.stream));
        try check("memset", driver.cuStreamSynchronize(self.stream));
        return b;
    }

    fn raw(self: Device, len: usize) !Buffer {
        self.bind();
        var p: Dptr = 0;
        const r = driver.cuMemAlloc_v2(&p, @max(len, 16));
        if (r != 0) {
            if (r == 2) return error.OutOfMemory; // CUDA_ERROR_OUT_OF_MEMORY
            return fail("alloc", r);
        }
        _ = allocated.fetchAdd(@max(len, 16), .monotonic);
        return .{ .id = p, .len_ = @max(len, 16) };
    }

    /// A zeroed device buffer with a pinned copy beside it, which the host reads and writes (`bytes`, `as`):
    /// `publish` sends what it wrote and `fetch` brings back what a kernel did.
    pub fn hostBuffer(self: Device, len: usize) !Buffer {
        var b = try self.buffer(len);
        var h: Ptr = null;
        try check("host alloc", driver.cuMemHostAlloc(&h, b.len_, 0));
        b.host = @ptrCast(h);
        @memset(b.host.?[0..b.len_], 0);
        return b;
    }

    /// A device buffer holding `bytes` (metal.zig wraps them where they are; the card has memory of its own): copied
    /// through pinned staging buffers, a chunk transferring while the next is copied in.
    pub fn bufferNoCopy(self: Device, bytes: []const u8) !Buffer {
        const b = try self.raw(bytes.len);
        errdefer b.deinit();
        const chunk = 32 << 20;
        var stage: [2]Ptr = .{ null, null };
        var done: [2]Ptr = .{ null, null };
        for (0..2) |i| {
            try check("stage", driver.cuMemHostAlloc(&stage[i], chunk, 0));
            try check("event", driver.cuEventCreate(&done[i], 2)); // DISABLE_TIMING
        }
        defer for (stage) |s| {
            _ = driver.cuMemFreeHost(s);
        };
        var at: usize = 0;
        var i: usize = 0;
        while (at < bytes.len) : (i += 1) {
            const n = @min(chunk, bytes.len - at);
            const s = i % 2;
            if (i >= 2) try check("event", driver.cuEventSynchronize(done[s]));
            @memcpy(@as([*]u8, @ptrCast(stage[s]))[0..n], bytes[at..][0..n]);
            try check("copy", driver.cuMemcpyHtoDAsync_v2(b.id + at, stage[s], n, self.stream));
            try check("event", driver.cuEventRecord(done[s], self.stream));
            at += n;
        }
        try check("copy", driver.cuStreamSynchronize(self.stream));
        return b;
    }

    /// Bytes [off, off + len) of the host copy of `b` to the device, in order with the launches.
    pub fn publish(self: Device, b: Buffer, off: usize, len: usize) void {
        if (len == 0) return;
        _ = driver.cuMemcpyHtoDAsync_v2(b.id + off, b.host.? + off, len, self.stream);
    }

    /// Bytes [off, off + len) of the device copy of `b` to the host, in order with the launches: valid once `wait` returns.
    pub fn fetch(self: Device, b: Buffer, off: usize, len: usize) void {
        if (len == 0) return;
        _ = driver.cuMemcpyDtoHAsync_v2(b.host.? + off, b.id + off, len, self.stream);
    }

    /// Compiles `source` with integer preprocessor macros. `diag` receives the compiler's message on failure.
    pub fn library(self: Device, source: []const u8, macros: []const Macro, diag: ?*[]const u8) !Id {
        const gpa = std.heap.c_allocator;
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(gpa);
        for (macros) |m| try text.print(gpa, "#define {s} {d}\n", .{ m.name, m.value });
        try text.appendSlice(gpa, source);
        try text.append(gpa, 0);
        const code = text.items[0 .. text.items.len - 1];

        // The cache key: the source, the target and the compiler.
        var h = std.hash.Wyhash.init(0x6d6f7465);
        h.update(code);
        h.update(std.mem.sliceTo(&arch_flag, 0));
        h.update(std.mem.asBytes(&nvrtc_version));
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = if (cacheDir()) |dir| std.fmt.bufPrint(&path_buf, "{s}/{x:0>16}.cubin", .{ dir, h.final() }) catch null else null;
        var image: []u8 = &.{};
        defer if (image.len > 0) gpa.free(image);
        if (path) |p| image = os.readFile(gpa, p) catch &.{};
        if (image.len == 0) {
            image = try compile(gpa, @ptrCast(text.items.ptr), diag);
            if (path) |p| os.writeFileAtomic(p, image);
        }
        self.bind();
        var module: Ptr = null;
        try check("module", driver.cuModuleLoadData(&module, image.ptr));
        return module;
    }

    /// The function `function` of a library, with what a launch needs to know of it.
    pub fn pipeline(self: Device, lib: Id, function: []const u8) !Pipeline {
        self.bind();
        var name_buf: [64:0]u8 = undefined;
        const z = try std.fmt.bufPrintSentinel(&name_buf, "{s}", .{function}, 0);
        var f: Ptr = null;
        if (driver.cuModuleGetFunction(&f, lib, z) != 0) return error.KernelFunctionMissing;
        var max_threads: c_int = 0;
        try check("attribute", driver.cuFuncGetAttribute(&max_threads, 0, f)); // MAX_THREADS_PER_BLOCK
        // Every buffer may be written: nothing tells the host which, and a launch is ordered after the one before.
        return .{ .id = f, .writes = std.math.maxInt(u32), .max_threads = @intCast(max_threads) };
    }

    /// `len` bytes of `to` at `to_at` = those of `from` at `from_at`, on the GPU.
    pub fn copy(self: Device, to: Buffer, to_at: usize, from: Buffer, from_at: usize, len: usize) void {
        self.bind();
        _ = driver.cuMemcpyDtoDAsync_v2(to.id + to_at, from.id + from_at, len, self.stream);
        _ = driver.cuStreamSynchronize(self.stream);
    }

    /// The first `len` bytes of b = 0, on the GPU.
    pub fn zero(self: Device, b: Buffer, len: usize) void {
        self.bind();
        _ = driver.cuMemsetD8Async(b.id, 0, len, self.stream);
        _ = driver.cuStreamSynchronize(self.stream);
    }

    pub fn commands(self: Device) Commands {
        self.bind();
        return .{ .stream = self.stream };
    }

    /// `commands` whose launches may run alongside each other: the stream runs them in order, which is one way of
    /// obeying every `barrier`.
    pub fn concurrent(self: Device) Commands {
        return self.commands();
    }
};

fn cacheDir() ?[]const u8 {
    if (cache_dir) |d| return if (d.len == 0) null else d;
    const gpa = std.heap.c_allocator;
    const home = std.c.getenv("HOME") orelse {
        cache_dir = "";
        return null;
    };
    const dir = std.fmt.allocPrintSentinel(gpa, "{s}/.cache/openmx", .{std.mem.span(home)}, 0) catch return null;
    os.makeDirs(@constCast(dir));
    _ = std.c.mkdir(dir, 0o755);
    cache_dir = dir;
    return dir;
}

fn findInclude() void {
    const candidates = [_][]const u8{ "/opt/cuda/include", "/usr/local/cuda/include", "/usr/include", "/usr/lib/cuda/include" };
    var env_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (std.c.getenv("CUDA_PATH") orelse std.c.getenv("CUDA_HOME")) |root| {
        if (std.fmt.bufPrint(&env_buf, "{s}/include/cuda_fp16.h", .{std.mem.span(root)})) |p| {
            if (os.fileSize(p) > 0) {
                _ = std.fmt.bufPrintSentinel(&include_flag, "-I{s}/include", .{std.mem.span(root)}, 0) catch {};
                return;
            }
        } else |_| {}
    }
    for (candidates) |dir| {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const p = std.fmt.bufPrint(&buf, "{s}/cuda_fp16.h", .{dir}) catch continue;
        if (os.fileSize(p) > 0) {
            _ = std.fmt.bufPrintSentinel(&include_flag, "-I{s}", .{dir}, 0) catch {};
            return;
        }
    }
    _ = std.fmt.bufPrintSentinel(&include_flag, "-I/opt/cuda/include", .{}, 0) catch {};
}

/// The cubin of `source` (NUL-terminated at its end), allocated with `gpa`.
fn compile(gpa: std.mem.Allocator, source: [*:0]const u8, diag: ?*[]const u8) ![]u8 {
    var prog: Ptr = null;
    if (nvrtc.nvrtcCreateProgram(&prog, source, "kernel.cu", 0, null, null) != 0) return error.KernelCompileFailed;
    defer _ = nvrtc.nvrtcDestroyProgram(&prog);
    const options = [_][*:0]const u8{ &arch_flag, "--std=c++17", &include_flag, "-default-device", "--fmad=true" };
    const r = nvrtc.nvrtcCompileProgram(prog, options.len, &options);
    if (r != 0) {
        var n: usize = 0;
        _ = nvrtc.nvrtcGetProgramLogSize(prog, &n);
        const log = try gpa.alloc(u8, n + 1);
        _ = nvrtc.nvrtcGetProgramLog(prog, log.ptr);
        if (diag) |d| d.* = log[0..n];
        return error.KernelCompileFailed;
    }
    var size: usize = 0;
    if (nvrtc.nvrtcGetCUBINSize(prog, &size) != 0 or size == 0) return error.KernelCompileFailed;
    const image = try gpa.alloc(u8, size);
    _ = nvrtc.nvrtcGetCUBIN(prog, image.ptr);
    return image;
}

/// A buffer is released with `deinit`, when its last launch has finished.
pub const Buffer = struct {
    id: Dptr,
    len_: usize,
    host: ?[*]u8 = null,

    pub fn len(self: Buffer) usize {
        return self.len_;
    }

    /// The host copy of a `hostBuffer`.
    pub fn bytes(self: Buffer) []u8 {
        return self.host.?[0..self.len_];
    }

    pub fn as(self: Buffer, comptime T: type) []T {
        const b = self.bytes();
        return @as([*]T, @ptrCast(@alignCast(b.ptr)))[0 .. b.len / @sizeOf(T)];
    }

    /// What `==` on two buffers asks: the same device memory.
    pub fn key(self: Buffer) usize {
        return @intCast(self.id);
    }

    pub fn deinit(self: Buffer) void {
        if (self.host) |h| _ = driver.cuMemFreeHost(h);
        _ = driver.cuMemFree_v2(self.id);
        _ = allocated.fetchSub(self.len_, .monotonic);
    }
};

pub const Pipeline = struct {
    id: Ptr,
    /// The buffer indices its function may write, a bit each.
    writes: u32 = 0,
    max_threads: u32 = 0,

    pub fn maxThreads(self: Pipeline) usize {
        return self.max_threads;
    }
};

/// A launch's arguments are the device addresses of the buffers set, in the order of their indices.
const max_args = 16;

/// Launches on a stream, in order.
pub const Commands = struct {
    stream: Ptr,
    func: Ptr = null,
    addr: [max_args]Dptr = undefined,
    set: u32 = 0,
    started: bool = false,

    pub fn setPipeline(self: *Commands, p: Pipeline) void {
        self.func = p.id;
        self.set = 0;
    }

    pub fn setBuffer(self: *Commands, b: Buffer, offset: usize, index: usize) void {
        self.addr[index] = b.id + offset;
        self.set |= @as(u32, 1) << @intCast(index);
    }

    /// `groups` blocks of `group` threads each, per axis.
    pub fn dispatch(self: *Commands, groups: [3]usize, group: [3]usize) void {
        if (timing) |ev| if (!self.started) {
            self.started = true;
            _ = driver.cuEventRecord(ev[0], self.stream);
        };
        var args: [max_args]Dptr = undefined;
        var ptrs: [max_args]?*anyopaque = undefined;
        var n: usize = 0;
        var bits = self.set;
        while (bits != 0) : (bits &= bits - 1) {
            args[n] = self.addr[@ctz(bits)];
            ptrs[n] = &args[n];
            n += 1;
        }
        const r = driver.cuLaunchKernel(self.func, @intCast(groups[0]), @intCast(groups[1]), @intCast(groups[2]), @intCast(group[0]), @intCast(group[1]), @intCast(group[2]), 0, self.stream, &ptrs, null);
        if (r != 0) {
            _ = fail("launch", r) catch {};
            failed = true;
        }
    }

    /// The launches after this one wait for those before it: the stream's order already says so.
    pub fn barrier(_: *Commands) void {}

    pub fn launch(self: *Commands, l: anytype) void {
        self.setPipeline(l.pipeline);
        self.dispatch(l.groups, l.group);
    }

    /// The launches so far are all there is to run.
    pub fn commit(self: *Commands) void {
        if (timing) |ev| _ = driver.cuEventRecord(ev[1], self.stream);
    }

    /// The seconds the GPU took over the launches (OPENMX_PROFILE), once `wait` has returned.
    pub fn gpuSeconds(_: Commands) f64 {
        const ev = timing orelse return 0;
        var ms: f32 = 0;
        _ = driver.cuEventElapsedTime(&ms, ev[0], ev[1]);
        return ms / 1000.0;
    }

    pub fn wait(self: Commands) !void {
        try check("stream", driver.cuStreamSynchronize(self.stream));
        if (failed) {
            failed = false;
            return error.GpuCommandFailed;
        }
    }
};

/// A launch was refused since the last `wait`.
var failed = false;

/// Nothing to drain: Metal's autorelease pool.
pub const Pool = struct {
    pub fn open() Pool {
        return .{};
    }
    pub fn close(_: Pool) void {}
};

/// A compiled library lives as long as the process.
pub fn release(_: Id) void {}
