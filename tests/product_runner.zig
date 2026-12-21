//! A test runner that builds the unit tests as the product build. The runner is the test binary's root, so
//! `model.bench` reads `bench_build` here: false, as with `src/main.zig` as the root.
//!
//!     zig test src/product_tests.zig --test-runner tests/product_runner.zig <frameworks> -O ReleaseSafe
const std = @import("std");
const builtin = @import("builtin");

pub const bench_build = false;

pub fn main(init: std.process.Init.Minimal) void {
    var passed: usize = 0;
    var skipped: usize = 0;
    var failed: usize = 0;
    for (builtin.test_functions) |t| {
        std.testing.allocator_instance = .init(std.heap.page_allocator, .{ .canary = 0xc3a701ba, .check_write_after_free = true });
        std.testing.io_instance = .init(std.testing.allocator, .{ .argv0 = .init(init.args), .environ = init.environ });
        std.testing.environ = init.environ;
        const result = t.func();
        std.testing.io_instance.deinit();
        const leaked = std.testing.allocator_instance.deinit() != 0;
        if (result) |_| {
            if (leaked) {
                std.debug.print("{s}...LEAK\n", .{t.name});
                failed += 1;
            } else passed += 1;
        } else |err| switch (err) {
            error.SkipZigTest => skipped += 1,
            else => {
                std.debug.print("{s}...FAIL ({t})\n", .{ t.name, err });
                failed += 1;
            },
        }
    }
    std.debug.print("product build: {d} passed; {d} skipped; {d} failed.\n", .{ passed, skipped, failed });
    if (failed != 0) std.process.exit(1);
}
