//! Images on a system without the macOS image decoder: the vision tower is not loaded, and a request with a picture
//! is told so. The same names as vision.zig.
const std = @import("std");
const gpu = @import("gpu.zig");
const kernels = @import("kernels.zig");

/// What vision.zig's `embed` can fail with that the callers tell apart.
const Error = error{ NoVisionTower, OutOfMemory, GpuCommandFailed };

pub const Rows = struct { gh: u32, gw: u32, rows: []f32 };

/// vision.zig's limits on a picture's declared size (no picture gets that far here).
pub const max_side = 16384;
pub const max_decoded = 8192 * 8192;

pub const Tower = struct {
    pub fn load(_: std.mem.Allocator, _: gpu.Device, _: *kernels.Kernels, _: []const u8, _: usize) Error!*Tower {
        return error.NoVisionTower;
    }

    pub fn embed(_: *Tower, _: std.mem.Allocator, _: []const u8) Error!Rows {
        return error.NoVisionTower;
    }

    pub fn leastRows(_: *const Tower) usize {
        return 1;
    }
};
