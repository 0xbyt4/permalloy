//! The unit tests' root in the bench build: `model.bench` is true, and buffers are plain memory (src/host.zig).
const std = @import("std");

pub const bench_build = true;
pub const host_memory = true;

pub fn main(init: std.process.Init.Minimal) void {
    @import("runner.zig").run("bench", init);
}
