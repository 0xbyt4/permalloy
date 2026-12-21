//! Blocking HTTP/1.1 over libc sockets: one thread a connection, one request a connection (`Connection: close`),
//! plain responses and server-sent events. Zig 0.17 has no `std.net`; its replacement wants the Io runtime, and a
//! local single-model server needs nothing beyond accept / recv / send / poll.
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;

pub const Request = struct {
    method: []const u8,
    path: []const u8,
    body: []const u8,
};

pub const Conn = struct {
    fd: c.fd_t,
    /// Set once a send fails: the client is gone.
    dead: bool = false,
    /// An event stream is open: the response's status has gone out.
    streaming: bool = false,

    /// Reads one request; `gpa` owns its bytes.
    pub fn read(self: *Conn, gpa: std.mem.Allocator) !Request {
        var buf: std.ArrayList(u8) = .empty;
        var head_end: usize = 0;
        while (true) {
            if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |i| {
                head_end = i + 4;
                break;
            }
            if (buf.items.len > 64 << 10) return error.HeaderTooLarge;
            try self.recvInto(gpa, &buf, 4096);
        }
        const head = buf.items[0..head_end];
        var lines = std.mem.splitSequence(u8, head, "\r\n");
        var parts = std.mem.splitScalar(u8, lines.first(), ' ');
        const method = parts.first();
        const target = parts.next() orelse return error.BadRequest;
        var content_length: usize = 0;
        var expect_continue = false;
        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const name = line[0..colon];
            const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(name, "content-length")) content_length = std.fmt.parseInt(usize, value, 10) catch return error.BadRequest;
            if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) return error.LengthRequired;
            if (std.ascii.eqlIgnoreCase(name, "expect") and std.ascii.eqlIgnoreCase(value, "100-continue")) expect_continue = true;
        }
        if (content_length > 512 << 20) return error.BodyTooLarge;
        if (expect_continue) self.send("HTTP/1.1 100 Continue\r\n\r\n"); // curl waits a second for this before a large body
        // `method` and `target` are offsets into `buf`, which the body reads below may move.
        const method_len = method.len;
        const target_at = method.len + 1;
        const target_len = (std.mem.indexOfScalar(u8, target, '?') orelse target.len);
        while (buf.items.len < head_end + content_length) try self.recvInto(gpa, &buf, head_end + content_length - buf.items.len);
        return .{ .method = buf.items[0..method_len], .path = buf.items[target_at..][0..target_len], .body = buf.items[head_end..][0..content_length] };
    }

    fn recvInto(self: *Conn, gpa: std.mem.Allocator, buf: *std.ArrayList(u8), want: usize) !void {
        try buf.ensureUnusedCapacity(gpa, want);
        const n = c.recv(self.fd, buf.items.ptr + buf.items.len, want, 0);
        if (n <= 0) return error.ConnectionClosed;
        buf.items.len += @intCast(n);
    }

    pub fn send(self: *Conn, bytes: []const u8) void {
        var done: usize = 0;
        while (!self.dead and done < bytes.len) {
            const n = c.send(self.fd, bytes.ptr + done, bytes.len - done, if (builtin.os.tag == .macos) 0 else c.MSG.NOSIGNAL);
            if (n <= 0) {
                self.dead = true;
                return;
            }
            done += @intCast(n);
        }
    }

    /// A complete response.
    pub fn respond(self: *Conn, status: u16, content_type: []const u8, body: []const u8) void {
        var head: [256]u8 = undefined;
        self.send(std.fmt.bufPrint(&head, "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, reason(status), content_type, body.len }) catch unreachable);
        self.send(body);
    }

    /// Opens an event stream; follow with `event` calls. The stream ends when the connection closes.
    pub fn sseStart(self: *Conn) void {
        self.streaming = true;
        self.send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    }

    pub fn event(self: *Conn, data: []const u8) void {
        self.send("data: ");
        self.send(data);
        self.send("\n\n");
    }

    /// Whether the client hung up (it sends nothing after its request, so readable means closed or reset).
    pub fn gone(self: *Conn) bool {
        if (self.dead) return true;
        var fds = [1]c.pollfd{.{ .fd = self.fd, .events = c.POLL.IN, .revents = 0 }};
        if (c.poll(&fds, 1, 0) <= 0) return false;
        var byte: u8 = 0;
        if (c.recv(self.fd, &byte, 1, c.MSG.PEEK | c.MSG.DONTWAIT) <= 0) self.dead = true;
        return self.dead;
    }
};

fn reason(status: u16) []const u8 {
    return switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
}

/// Listens on 127.0.0.1:`port` and runs `handler(ctx, conn)` on a thread per connection. Never returns.
pub fn serve(port: u16, ctx: anytype, comptime handler: fn (@TypeOf(ctx), *Conn) void) !void {
    return accept(try listen(port), ctx, handler);
}

/// A socket listening on 127.0.0.1:`port`, for `accept`.
pub fn listen(port: u16) !c.fd_t {
    const fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    const one: c_int = 1;
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.REUSEADDR, &one, @sizeOf(c_int));
    const addr = c.sockaddr.in{ .port = std.mem.nativeToBig(u16, port), .addr = std.mem.nativeToBig(u32, 0x7F000001) };
    if (c.bind(fd, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) != 0) return error.AddressInUse;
    if (c.listen(fd, 64) != 0) return error.ListenFailed;
    return fd;
}

/// Runs `handler(ctx, conn)` on a thread per connection `fd` takes. Never returns.
pub fn accept(fd: c.fd_t, ctx: anytype, comptime handler: fn (@TypeOf(ctx), *Conn) void) noreturn {
    const one: c_int = 1;
    const Worker = struct {
        fn run(cx: @TypeOf(ctx), client: c.fd_t) void {
            var conn = Conn{ .fd = client };
            handler(cx, &conn);
            _ = c.close(client);
        }
    };
    while (true) {
        const client = c.accept(fd, null, null);
        if (client < 0) continue;
        if (builtin.os.tag == .macos) _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
        // A client that stops reading without hanging up must not hold the engine: its send fails instead.
        const patience = c.timeval{ .sec = 30, .usec = 0 };
        _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.SNDTIMEO, &patience, @sizeOf(c.timeval));
        const t = std.Thread.spawn(.{}, Worker.run, .{ ctx, client }) catch {
            _ = c.close(client);
            continue;
        };
        t.detach();
    }
}

/// `s` as a JSON string literal, quotes included. Bytes that are not valid UTF-8 become U+FFFD.
pub fn jsonString(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    var i: usize = 0;
    while (i < s.len) {
        const ch = s[i];
        if (ch < 0x80) {
            switch (ch) {
                '"' => try out.appendSlice(gpa, "\\\""),
                '\\' => try out.appendSlice(gpa, "\\\\"),
                '\n' => try out.appendSlice(gpa, "\\n"),
                '\r' => try out.appendSlice(gpa, "\\r"),
                '\t' => try out.appendSlice(gpa, "\\t"),
                else => if (ch < 0x20 or ch == 0x7F) try out.print(gpa, "\\u{x:0>4}", .{ch}) else try out.append(gpa, ch),
            }
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(ch) catch 0;
        if (n != 0 and i + n <= s.len and std.unicode.utf8ValidateSlice(s[i..][0..n])) {
            try out.appendSlice(gpa, s[i..][0..n]);
            i += n;
        } else {
            try out.appendSlice(gpa, "\u{FFFD}");
            i += 1;
        }
    }
    try out.append(gpa, '"');
}

test "listen binds to the loopback address only" {
    const fd = try listen(0);
    defer _ = c.close(fd);
    var addr: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), c.getsockname(fd, @ptrCast(&addr), &len));
    try std.testing.expectEqual(@as(u32, 0x7F000001), std.mem.bigToNative(u32, addr.addr));
}
