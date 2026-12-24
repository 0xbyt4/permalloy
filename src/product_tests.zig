//! The unit tests, built as the product build (`model.bench` false): run with `tests/product_runner.zig` as the
//! test runner (`./build.sh test`).
test {
    _ = @import("api.zig");
    _ = @import("state.zig");
    _ = @import("sample.zig");
    _ = @import("model.zig");
    _ = @import("behind.zig");
    _ = @import("http.zig");
    _ = @import("vision.zig");
    _ = @import("units.zig");
    _ = @import("repack.zig");
    _ = @import("shapes.zig");
}
