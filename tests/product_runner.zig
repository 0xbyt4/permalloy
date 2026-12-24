//! The unit tests' root in the product build: `model.bench` is false, as with src/main.zig as the root, and buffers are
//! plain memory (src/host.zig).
const std = @import("std");

pub const bench_build = false;
pub const host_memory = true;

pub fn main(init: std.process.Init.Minimal) void {
    @import("runner.zig").run("product", init);
}
