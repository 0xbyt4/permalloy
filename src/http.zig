//! Blocking HTTP/1.1 over libc sockets: one thread a connection, one request a connection (`Connection: close`),
//! plain responses and server-sent events. Zig 0.17 has no `std.net`; its replacement wants the Io runtime, and a
//! local single-model server needs nothing beyond accept / recv / send / poll.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const c = std.c;

/// The largest body one request may declare.
pub const max_body = 512 << 20;
/// The body bytes that all requests being read and handled may declare together: a client past it gets a 503, so
/// parallel large requests cannot take the memory the model needs.
pub const body_budget = 1 << 30;
/// The connections served at once; one past it gets a 503 at accept and is closed.
pub const max_connections = 64;
/// A request's head and body must arrive within this time.
const read_deadline_ns = 60 * std.time.ns_per_s;
/// One receive waits at most this long for bytes.
const recv_timeout = c.timeval{ .sec = 10, .usec = 0 };
/// A body is received in steps of at most this many bytes, so memory follows the bytes that came, not the length
/// a client declares.
const recv_step = 1 << 20;

/// The declared body bytes of the requests in flight (`body_budget`).
var bodies_in_flight: std.atomic.Value(usize) = .init(0);
/// The connections in flight (`max_connections`).
var connections: std.atomic.Value(usize) = .init(0);

/// Takes `n` bytes of `body_budget`; false when they do not fit.
fn reserveBody(n: usize) bool {
    var now = bodies_in_flight.load(.monotonic);
    while (true) {
        if (n > body_budget - now) return false;
        now = bodies_in_flight.cmpxchgWeak(now, now + n, .monotonic, .monotonic) orelse return true;
    }
}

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
    /// The bytes of `body_budget` this connection's request holds, given back by `release`.
    reserved: usize = 0,

    /// Gives back the body budget the request took.
    pub fn release(self: *Conn) void {
        _ = bodies_in_flight.fetchSub(self.reserved, .monotonic);
        self.reserved = 0;
    }

    /// Reads one request; `gpa` owns its bytes.
    /// error.Busy: the body does not fit `body_budget` now; error.Timeout: the request did not arrive in time.
    pub fn read(self: *Conn, gpa: std.mem.Allocator) !Request {
        const t0 = os.nowNs();
        var buf: std.ArrayList(u8) = .empty;
        var head_end: usize = 0;
        while (true) {
            if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |i| {
                head_end = i + 4;
                break;
            }
            if (buf.items.len > 64 << 10) return error.HeaderTooLarge;
            if (os.nowNs() - t0 > read_deadline_ns) return error.Timeout;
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
        if (content_length > max_body) return error.BodyTooLarge;
        if (!reserveBody(content_length)) return error.Busy;
        self.reserved += content_length;
        if (expect_continue) self.send("HTTP/1.1 100 Continue\r\n\r\n"); // curl waits a second for this before a large body
        // `method` and `target` are offsets into `buf`, which the body reads below may move.
        const method_len = method.len;
        const target_at = method.len + 1;
        const target_len = (std.mem.indexOfScalar(u8, target, '?') orelse target.len);
        while (buf.items.len < head_end + content_length) {
            if (os.nowNs() - t0 > read_deadline_ns) return error.Timeout;
            try self.recvInto(gpa, &buf, @min(recv_step, head_end + content_length - buf.items.len));
        }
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
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
}

/// The 503 of a request past `max_connections` or `body_budget`.
pub const busy = "{\"error\":{\"message\":\"server busy: too many requests at once\",\"type\":\"server_error\",\"code\":null}}";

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
            conn.release();
            _ = c.close(client);
            _ = connections.fetchSub(1, .monotonic);
        }
    };
    while (true) {
        const client = c.accept(fd, null, null);
        if (client < 0) continue;
        if (builtin.os.tag == .macos) _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
        // A client that stops reading without hanging up must not hold the engine: its send fails instead.
        const patience = c.timeval{ .sec = 30, .usec = 0 };
        _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.SNDTIMEO, &patience, @sizeOf(c.timeval));
        // A client that stops sending must not hold a thread: its receive fails instead.
        _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.RCVTIMEO, &recv_timeout, @sizeOf(c.timeval));
        if (connections.fetchAdd(1, .monotonic) >= max_connections) {
            var conn = Conn{ .fd = client };
            conn.respond(503, "application/json", busy);
            _ = c.close(client);
            _ = connections.fetchSub(1, .monotonic);
            continue;
        }
        const t = std.Thread.spawn(.{}, Worker.run, .{ ctx, client }) catch {
            _ = c.close(client);
            _ = connections.fetchSub(1, .monotonic);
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

/// A connected pair of sockets: the server's end as a `Conn`, and the client's fd.
fn testPair() !struct { conn: Conn, client: c.fd_t } {
    var fds: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &fds) != 0) return error.SocketFailed;
    return .{ .conn = .{ .fd = fds[0] }, .client = fds[1] };
}

fn testSend(fd: c.fd_t, bytes: []const u8) void {
    _ = c.send(fd, bytes.ptr, bytes.len, 0);
}

test "a request reads, and gives its body budget back" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    testSend(p.client, "POST /v1/chat/completions?x=1 HTTP/1.1\r\nContent-Length: 4\r\n\r\nabcd");
    const req = try p.conn.read(arena.allocator());
    try std.testing.expectEqualStrings("POST", req.method);
    try std.testing.expectEqualStrings("/v1/chat/completions", req.path);
    try std.testing.expectEqualStrings("abcd", req.body);
    try std.testing.expectEqual(4, bodies_in_flight.load(.monotonic));
    p.conn.release();
    try std.testing.expectEqual(0, bodies_in_flight.load(.monotonic));
}

test "a body past what the budget has left is refused as busy, not read" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expect(reserveBody(body_budget - max_body + 1));
    defer _ = bodies_in_flight.fetchSub(body_budget - max_body + 1, .monotonic);
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    testSend(p.client, std.fmt.comptimePrint("POST /completion HTTP/1.1\r\nContent-Length: {d}\r\n\r\n", .{max_body}));
    try std.testing.expectError(error.Busy, p.conn.read(arena.allocator()));
    try std.testing.expectEqual(0, p.conn.reserved);
    try std.testing.expectEqual(body_budget - max_body + 1, bodies_in_flight.load(.monotonic));
}

test "a declared body past the limit is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    testSend(p.client, std.fmt.comptimePrint("POST /completion HTTP/1.1\r\nContent-Length: {d}\r\n\r\n", .{max_body + 1}));
    try std.testing.expectError(error.BodyTooLarge, p.conn.read(arena.allocator()));
}

test "memory follows the body bytes that came, not the declared length" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    defer p.conn.release();
    // A short receive wait stands in for the server's, so that the stalled body ends the read.
    const wait = c.timeval{ .sec = 0, .usec = 200_000 };
    _ = c.setsockopt(p.conn.fd, c.SOL.SOCKET, c.SO.RCVTIMEO, &wait, @sizeOf(c.timeval));
    testSend(p.client, std.fmt.comptimePrint("POST /completion HTTP/1.1\r\nContent-Length: {d}\r\n\r\nab", .{max_body}));
    var counting = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer counting.deinit();
    try std.testing.expectError(error.ConnectionClosed, p.conn.read(counting.allocator()));
    try std.testing.expect(counting.queryCapacity() < 8 * recv_step);
}

test "a connection past the limit gets a 503 and the others go on" {
    const Hold = struct {
        open: std.atomic.Value(bool) = .init(false),
        fn handle(h: *@This(), _: *Conn) void {
            while (!h.open.load(.acquire)) _ = c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
        }
    };
    var hold: Hold = .{};
    const fd = try listen(0);
    var addr: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    _ = c.getsockname(fd, @ptrCast(&addr), &len);
    (try std.Thread.spawn(.{}, accept, .{ fd, &hold, Hold.handle })).detach();
    var clients: [max_connections + 1]c.fd_t = undefined;
    for (&clients) |*client| {
        client.* = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
        try std.testing.expectEqual(0, c.connect(client.*, @ptrCast(&addr), @sizeOf(c.sockaddr.in)));
    }
    defer for (clients) |client| {
        _ = c.close(client);
    };
    // The held ones get nothing; the last one gets the 503 at once.
    var reply: [512]u8 = undefined;
    const n = c.recv(clients[max_connections], &reply, reply.len, 0);
    try std.testing.expect(n > 0);
    try std.testing.expect(std.mem.startsWith(u8, reply[0..@intCast(n)], "HTTP/1.1 503 "));
    hold.open.store(true, .release);
    while (connections.load(.monotonic) > 0) _ = c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
}
