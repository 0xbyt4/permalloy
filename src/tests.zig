//! The unit tests: every source file that has tests (`./build.sh test` refuses one left out). The roots of the two test
//! binaries are `tests/bench_runner.zig` and `tests/product_runner.zig`: the same tests, as each build compiles them.
test {
    _ = @import("api.zig");
    _ = @import("behind.zig");
    _ = @import("chat.zig");
    _ = @import("copy.zig");
    _ = @import("disk.zig");
    _ = @import("gguf.zig");
    _ = @import("http.zig");
    _ = @import("kernels.zig");
    _ = @import("metal.zig");
    _ = @import("model.zig");
    _ = @import("models.zig");
    _ = @import("os.zig");
    _ = @import("quants.zig");
    _ = @import("repack.zig");
    _ = @import("sample.zig");
    _ = @import("shapes.zig");
    _ = @import("state.zig");
    _ = @import("tokenizer.zig");
    _ = @import("units.zig");
    _ = @import("vision.zig");
}
