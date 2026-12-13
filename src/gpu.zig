//! The GPU API of this OS: Metal on macOS, CUDA on Linux. Both have the same surface (see cuda.zig), so the engine
//! names it once.
const builtin = @import("builtin");

pub const is_cuda = builtin.os.tag != .macos;
const backend = if (is_cuda) @import("cuda.zig") else @import("metal.zig");

pub const Id = backend.Id;
pub const Macro = backend.Macro;
pub const Device = backend.Device;
pub const Buffer = backend.Buffer;
pub const Pipeline = backend.Pipeline;
pub const Commands = backend.Commands;
pub const Pool = backend.Pool;
pub const release = backend.release;
pub const hostSeconds = backend.hostSeconds;
