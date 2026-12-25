//! The bench build's root: permalloy with its measuring knobs (`model.bench`). Build it with `zig build-exe src/bench.zig`;
//! the product build is `zig build-exe src/main.zig`, from the same commit.
const main_zig = @import("main.zig");

pub const bench_build = true;
pub const main = main_zig.main;
