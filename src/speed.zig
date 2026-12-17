//! The speed build's root: the product build (no MOTE_* knobs) with the fastest decode measured on an M5 Pro baked in
//! (`model.speed`, `model.speed_profile`): the output head requantized to q4_1 at load, lenient draft acceptance at
//! 0.5, the large dense weights of forwards of 3 rows or more on `dense_tile`, up to 5 rows a forward, and a draft
//! run ended once its chance falls under 0.65. It is lossy: next-token top-1 0.970 and KL 0.0086 against the product
//! build, plus the sampling that lenient acceptance changes (results/speed2-table.md). Build it with
//! `zig build-exe src/speed.zig`; selecting this binary selects the profile, no flag needed.
const main_zig = @import("main.zig");

pub const mote_bench = false;
pub const mote_speed = true;
pub const main = main_zig.main;
