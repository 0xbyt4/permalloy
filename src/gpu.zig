//! The GPU API: Metal. The engine names it through this file once. The unit tests' roots ask for plain memory instead
//! (`host_memory`, src/host.zig), so that they need no GPU.
const root = @import("root");
const backend = if (@hasDecl(root, "host_memory") and root.host_memory) @import("host.zig") else @import("metal.zig");

pub const Id = backend.Id;
pub const Macro = backend.Macro;
pub const Device = backend.Device;
pub const Buffer = backend.Buffer;
pub const Arg = backend.Arg;
pub const Pipeline = backend.Pipeline;
pub const Commands = backend.Commands;
pub const Times = backend.Times;
pub const Event = backend.Event;
pub const patience = backend.patience;
pub const Pool = backend.Pool;
pub const release = backend.release;
pub const hostSeconds = backend.hostSeconds;
