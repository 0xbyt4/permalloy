//! Blocking HTTP/1.1 over libc sockets: one thread a connection, one request a connection (`Connection: close`),
//! plain responses and server-sent events. Zig 0.17 has no `std.net`; its replacement wants the Io runtime, and a
//! local single-model server needs nothing beyond accept / recv / send / poll.
const std = @import("std");
const os = @import("os.zig");
const c = std.c;

/// The largest body one request may declare.
pub const max_body = 512 << 20;
/// The body bytes that all requests being read and handled may declare together: a client past it gets a 503, so
/// parallel large requests cannot take the memory the model needs.
pub const body_budget = 1 << 30;
/// The connections served at once; one past it gets a 503 and is closed.
pub const max_connections = 64;
/// The connections past `max_connections` that are being told so at once, each on a thread of its own. One past these
/// too is closed without a word.
const max_refused = 64;
/// A request's head and body must arrive within this time.
const read_deadline_ns = 60 * std.time.ns_per_s;
/// One receive waits at most this long for bytes.
const recv_timeout = c.timeval{ .sec = 10, .usec = 0 };
/// A body is received in steps of at most this many bytes, so memory follows the bytes that came, not the length
/// a client declares.
const recv_step = 1 << 20;
/// A client that takes no byte of its reply for this long counts as gone: one that stops reading without hanging up must
/// not hold the engine for good.
const send_patience_ns = 30 * std.time.ns_per_s;
/// The same once the server ends, from when it does; and how long a client may keep the end waiting in all, however
/// steadily it reads.
const end_patience_ns = 1 * std.time.ns_per_s;
const end_limit_ns = 5 * std.time.ns_per_s;
/// One send waits at most this long for room, then looks at the times above. (macOS heeds no MSG_DONTWAIT in a send.)
const send_look = c.timeval{ .sec = 0, .usec = 100_000 };
/// A send of more bytes than this goes out in steps: one alone could follow a slow reader through a whole reply.
const send_step = 16 << 10;
/// How long the client of a refused request may pause before its connection is closed (`Conn.settle`).
const settle_wait = c.timeval{ .sec = 2, .usec = 0 };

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
    /// What an event stream sends waits here for `flush` once `hold` was called: none of it is out while the forward it
    /// came from may still turn out to have failed.
    held: ?struct { gpa: std.mem.Allocator, bytes: std.ArrayList(u8) = .empty } = null,
    /// The bytes of `body_budget` this connection's request holds, given back by `release`.
    reserved: usize = 0,
    /// The client may still be sending a request that nobody will read (`settle`).
    unread: bool = false,
    /// `send_patience_ns`; the tests take less.
    patience_ns: u64 = send_patience_ns,
    /// When a send first saw that the server ends.
    end_seen: ?u64 = null,

    /// Gives back the body budget the request took.
    pub fn release(self: *Conn) void {
        _ = bodies_in_flight.fetchSub(self.reserved, .monotonic);
        self.reserved = 0;
    }

    /// Reads one request; `gpa` owns its bytes.
    /// error.Busy: the body does not fit `body_budget` now; error.Timeout: the request did not arrive in time.
    pub fn read(self: *Conn, gpa: std.mem.Allocator) !Request {
        const t0 = os.nowNs();
        self.unread = true;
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
        var host: ?[]const u8 = null;
        var origin: ?[]const u8 = null;
        var content_type: ?[]const u8 = null;
        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const name = line[0..colon];
            const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(name, "content-length")) content_length = std.fmt.parseInt(usize, value, 10) catch return error.BadRequest;
            if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) return error.LengthRequired;
            if (std.ascii.eqlIgnoreCase(name, "expect") and std.ascii.eqlIgnoreCase(value, "100-continue")) expect_continue = true;
            // A header sent twice is refused: which copy a proxy or browser meant cannot be known.
            if (std.ascii.eqlIgnoreCase(name, "host")) host = if (host == null) value else return error.BadRequest;
            if (std.ascii.eqlIgnoreCase(name, "origin")) origin = if (origin == null) value else return error.ForbiddenOrigin;
            if (std.ascii.eqlIgnoreCase(name, "content-type")) content_type = if (content_type == null) value else return error.UnsupportedMediaType;
        }
        if (content_length > max_body) return error.BodyTooLarge;
        // Before the body gets memory or budget: a web page must not take either from the user's own requests.
        self.unread = buf.items.len < head_end + content_length;
        try admit(method, host, origin, content_type, self.localPort() orelse return error.BadRequest);
        if (!reserveBody(content_length)) {
            // `settle` drops the body, if the client sends it.
            return error.Busy;
        }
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
        self.unread = false;
        return .{ .method = buf.items[0..method_len], .path = buf.items[target_at..][0..target_len], .body = buf.items[head_end..][0..content_length] };
    }

    /// The port this connection came in on: the server's own.
    fn localPort(self: *const Conn) ?u16 {
        var addr: c.sockaddr.in = undefined;
        var len: c.socklen_t = @sizeOf(c.sockaddr.in);
        if (c.getsockname(self.fd, @ptrCast(&addr), &len) != 0 or addr.family != c.AF.INET) return null;
        return std.mem.bigToNative(u16, addr.port);
    }

    /// Before the close of a refused request's connection: the reply ends here, and what the client still sends is read
    /// and dropped until it closes, pauses for `settle_wait` or `read_deadline_ns` has passed. A socket closed with bytes
    /// unread is reset, and most clients then report a broken connection instead of the refusal.
    fn settle(self: *Conn) void {
        if (!self.unread or self.dead) return;
        _ = c.shutdown(self.fd, c.SHUT.WR);
        _ = c.setsockopt(self.fd, c.SOL.SOCKET, c.SO.RCVTIMEO, &settle_wait, @sizeOf(c.timeval));
        const t0 = os.nowNs();
        var sink: [64 << 10]u8 = undefined;
        while (os.nowNs() - t0 < read_deadline_ns) if (c.recv(self.fd, &sink, sink.len, 0) <= 0) return;
    }

    fn recvInto(self: *Conn, gpa: std.mem.Allocator, buf: *std.ArrayList(u8), want: usize) !void {
        try buf.ensureUnusedCapacity(gpa, want);
        const n = c.recv(self.fd, buf.items.ptr + buf.items.len, want, 0);
        if (n <= 0) {
            self.unread = false;
            return error.ConnectionClosed;
        }
        buf.items.len += @intCast(n);
    }

    pub fn send(self: *Conn, bytes: []const u8) void {
        var done: usize = 0;
        // Since when the client has taken nothing.
        var since: ?u64 = null;
        while (!self.dead and done < bytes.len) {
            const from = os.nowNs();
            const n = c.send(self.fd, bytes.ptr + done, @min(send_step, bytes.len - done), 0);
            if (n > 0) {
                done += @intCast(n);
                since = null;
                // However steadily it reads, `end_limit_ns` holds.
                if (ends() and self.late(from)) self.dead = true;
                continue;
            }
            if (since == null) since = from;
            if (n == 0 or c.errno(n) != .AGAIN or self.late(since.?)) self.dead = true;
        }
    }

    /// Whether a client that has taken nothing since `since` has had its time.
    fn late(self: *Conn, since: u64) bool {
        const now = os.nowNs();
        if (!ends()) return now - since >= self.patience_ns;
        const seen = self.end_seen orelse now;
        self.end_seen = seen;
        return now - @max(since, seen) >= end_patience_ns or now - seen >= end_limit_ns;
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
        if (self.held) |*h| {
            // Out of memory: a stream with an event missing would be a wrong one.
            h.bytes.print(h.gpa, "data: {s}\n\n", .{data}) catch {
                self.dead = true;
            };
            return;
        }
        self.send("data: ");
        self.send(data);
        self.send("\n\n");
    }

    /// From here on events wait for `flush`.
    pub fn hold(self: *Conn, gpa: std.mem.Allocator) void {
        self.held = .{ .gpa = gpa };
    }

    /// Sends the events held.
    pub fn flush(self: *Conn) void {
        const h = if (self.held) |*h| h else return;
        if (h.bytes.items.len == 0) return;
        self.send(h.bytes.items);
        h.bytes.clearRetainingCapacity();
    }

    /// Drops the events held; those that follow go out at once.
    pub fn discard(self: *Conn) void {
        self.held = null;
    }

    /// Whether the client hung up: it closed, shut its sending side or reset. Bytes past its request do not hide that. All
    /// have once the server ends (`Line.close`).
    pub fn gone(self: *Conn) bool {
        if (self.dead or ends()) return true;
        var fds = [1]c.pollfd{.{ .fd = self.fd, .events = c.POLL.IN, .revents = 0 }};
        if (c.poll(&fds, 1, 0) <= 0) return false;
        // The end of what the client sends, also while bytes before it wait unread: the peek below sees only those.
        if (fds[0].revents & (c.POLL.HUP | c.POLL.ERR) != 0) self.dead = true;
        if (self.dead) return true;
        var byte: u8 = 0;
        if (c.recv(self.fd, &byte, 1, c.MSG.PEEK | c.MSG.DONTWAIT) <= 0) self.dead = true;
        return self.dead;
    }
};

/// The server ends: every client counts as gone, so the reply that runs stops at its next token.
pub var ending: std.atomic.Value(bool) = .init(false);

pub fn ends() bool {
    return ending.load(.acquire);
}

/// Who is gone where `Conn.gone` says so, for the log.
pub fn leaver() []const u8 {
    return if (ends()) "the server ended" else "the client hung up";
}

/// The requests that wait for the engine, which runs one at a time: first come, first served. A client that hangs up
/// leaves the line, so requests given up on do not hold their connections, and with them the server's limits, until
/// the reply ahead of them is done.
pub const Line = struct {
    m: c.pthread_mutex_t = .{},
    moved: c.pthread_cond_t = .{},
    /// Someone has the engine.
    taken: bool = false,
    waiting: std.DoublyLinkedList = .{},

    /// How often a waiting request looks whether its client is still there.
    const look_ns = 500 * std.time.ns_per_ms;

    /// Waits for the engine; true: it is this request's until `leave`. False: `conn`'s client hung up.
    pub fn enter(self: *Line, conn: *Conn) bool {
        _ = c.pthread_mutex_lock(&self.m);
        defer _ = c.pthread_mutex_unlock(&self.m);
        var me: std.DoublyLinkedList.Node = .{};
        self.waiting.append(&me);
        // Whoever goes from the front, with the engine or without it, makes another the first.
        defer _ = c.pthread_cond_broadcast(&self.moved);
        defer self.waiting.remove(&me);
        while (true) {
            if (conn.gone()) return false;
            if (!self.taken and self.waiting.first == &me) {
                self.taken = true;
                return true;
            }
            var until: c.timespec = undefined;
            _ = c.clock_gettime(.REALTIME, &until);
            until.nsec += look_ns;
            if (until.nsec >= std.time.ns_per_s) {
                until.nsec -= std.time.ns_per_s;
                until.sec += 1;
            }
            _ = c.pthread_cond_timedwait(&self.moved, &self.m, &until);
        }
    }

    pub fn leave(self: *Line) void {
        _ = c.pthread_mutex_lock(&self.m);
        defer _ = c.pthread_mutex_unlock(&self.m);
        self.taken = false;
        _ = c.pthread_cond_broadcast(&self.moved);
    }

    /// The engine, for good, ahead of all who wait: the server ends. The reply that runs is cut short first (`ending`).
    pub fn close(self: *Line) void {
        ending.store(true, .release);
        _ = c.pthread_mutex_lock(&self.m);
        defer _ = c.pthread_mutex_unlock(&self.m);
        _ = c.pthread_cond_broadcast(&self.moved);
        while (self.taken) _ = c.pthread_cond_wait(&self.moved, &self.m);
        self.taken = true;
    }
};

/// Whether a request may reach the server on `port`, from its headers. The server listens on 127.0.0.1 only, but a
/// web page in a browser on this Mac can still send requests to it: through a name of its own that resolves to
/// 127.0.0.1 (DNS rebinding), or as a cross-site form or `fetch` with a body the server would take as JSON.
/// - Host must be a loopback name with the server's port: a rebound name is refused (error.ForbiddenHost).
///   No Host at all is malformed (error.BadRequest), as HTTP/1.1 requires one.
/// - Origin, when a browser sends one, must be a loopback origin (error.ForbiddenOrigin).
/// - A POST must say its body is `application/json` (error.UnsupportedMediaType). A browser sends that type
///   cross-site only after a CORS preflight, which fails, as the server sends no CORS headers.
pub fn admit(method: []const u8, host: ?[]const u8, origin: ?[]const u8, content_type: ?[]const u8, port: u16) !void {
    const h = host orelse return error.BadRequest;
    if (!loopbackAuthority(h, port)) return error.ForbiddenHost;
    if (origin) |o| {
        const rest = if (std.ascii.startsWithIgnoreCase(o, "http://"))
            o["http://".len..]
        else if (std.ascii.startsWithIgnoreCase(o, "https://"))
            o["https://".len..]
        else
            return error.ForbiddenOrigin;
        if (!loopbackAuthority(rest, null)) return error.ForbiddenOrigin;
    }
    if (std.mem.eql(u8, method, "POST")) {
        const t = content_type orelse return error.UnsupportedMediaType;
        const media = std.mem.trim(u8, t[0 .. std.mem.indexOfScalar(u8, t, ';') orelse t.len], " \t");
        if (!std.ascii.eqlIgnoreCase(media, "application/json")) return error.UnsupportedMediaType;
    }
}

/// `authority` is `127.0.0.1`, `localhost` or `[::1]`, followed by `:port` (any port when `port` is null). Without
/// a port it stands for port 80.
fn loopbackAuthority(authority: []const u8, port: ?u16) bool {
    for ([_][]const u8{ "127.0.0.1", "localhost", "[::1]" }) |name| {
        if (authority.len < name.len or !std.ascii.eqlIgnoreCase(authority[0..name.len], name)) continue;
        const rest = authority[name.len..];
        if (rest.len == 0) return port == null or port.? == 80;
        if (rest[0] != ':') continue;
        const given = std.fmt.parseInt(u16, rest[1..], 10) catch return false;
        return port == null or given == port.?;
    }
    return false;
}

fn reason(status: u16) []const u8 {
    return switch (status) {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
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
    if (c.bind(fd, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) != 0) return if (c.errno(-1) == .ACCES) error.PortNotAllowed else error.AddressInUse;
    if (c.listen(fd, 64) != 0) return error.ListenFailed;
    return fd;
}

/// Runs `handler(ctx, conn)` on a thread per connection `fd` takes. Never returns.
pub fn accept(fd: c.fd_t, ctx: anytype, comptime handler: fn (@TypeOf(ctx), *Conn) void) noreturn {
    const one: c_int = 1;
    const Worker = struct {
        fn run(cx: @TypeOf(ctx), client: c.fd_t, full: bool) void {
            var conn = Conn{ .fd = client };
            if (full) {
                conn.unread = true;
                conn.respond(503, "application/json", busy);
            } else handler(cx, &conn);
            conn.release();
            conn.settle();
            _ = c.close(client);
            _ = connections.fetchSub(1, .monotonic);
        }
    };
    while (true) {
        const client = c.accept(fd, null, null);
        if (client < 0) continue;
        _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
        // A client that stops reading must not hold a send for good (`Conn.send`).
        _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.SNDTIMEO, &send_look, @sizeOf(c.timeval));
        // A client that stops sending must not hold a thread: its receive fails instead.
        _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.RCVTIMEO, &recv_timeout, @sizeOf(c.timeval));
        const open = connections.fetchAdd(1, .monotonic);
        const t = (if (open < max_connections + max_refused)
            std.Thread.spawn(.{}, Worker.run, .{ ctx, client, open >= max_connections })
        else
            error.SystemResources) catch {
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

test "listen binds to the loopback address only" {
    const fd = try listen(0);
    defer _ = c.close(fd);
    var addr: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), c.getsockname(fd, @ptrCast(&addr), &len));
    try std.testing.expectEqual(@as(u32, 0x7F000001), std.mem.bigToNative(u32, addr.addr));
}

test "Host must name a loopback address with the server's port" {
    const ok = [_][]const u8{ "127.0.0.1:8080", "localhost:8080", "LocalHost:8080", "[::1]:8080" };
    for (ok) |h| try admit("GET", h, null, null, 8080);
    const rebound = [_][]const u8{ "evil.example:8080", "127.0.0.1.evil.example:8080", "localhost.evil.example", "127.0.0.1:8081", "localhost:80800", "localhost:", "127.0.0.1", "0.0.0.0:8080", "127.0.0.2:8080", "" };
    for (rebound) |h| try std.testing.expectError(error.ForbiddenHost, admit("GET", h, null, null, 8080));
    try std.testing.expectError(error.BadRequest, admit("GET", null, null, null, 8080));
    // Without a port a Host means port 80.
    try admit("GET", "localhost", null, null, 80);
}

test "an Origin a browser sends must be a loopback origin, on any port" {
    for ([_][]const u8{ "http://127.0.0.1:8080", "http://localhost:3000", "https://localhost", "http://[::1]:5173" }) |o|
        try admit("GET", "127.0.0.1:8080", o, null, 8080);
    for ([_][]const u8{ "null", "http://evil.example", "http://localhost.evil.example", "https://127.0.0.1.evil.example:8080", "file://", "localhost:8080", "" }) |o|
        try std.testing.expectError(error.ForbiddenOrigin, admit("GET", "127.0.0.1:8080", o, null, 8080));
}

test "a POST must carry application/json; other methods need no type" {
    for ([_][]const u8{ "application/json", "Application/JSON", "application/json; charset=utf-8", " application/json ;charset=utf-8" }) |t|
        try admit("POST", "127.0.0.1:8080", null, t, 8080);
    for ([_][]const u8{ "text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "application/jsonp", "" }) |t|
        try std.testing.expectError(error.UnsupportedMediaType, admit("POST", "127.0.0.1:8080", null, t, 8080));
    try std.testing.expectError(error.UnsupportedMediaType, admit("POST", "127.0.0.1:8080", null, null, 8080));
    try admit("GET", "127.0.0.1:8080", null, null, 8080);
}

test "read refuses a rebound Host, a foreign Origin and a POST without JSON on a real socket" {
    const gpa = std.testing.allocator;
    const server = try listen(0);
    defer _ = c.close(server);
    var addr: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), c.getsockname(server, @ptrCast(&addr), &len));
    const port = std.mem.bigToNative(u16, addr.port);
    const Case = struct { head: []const u8, body: []const u8 = "", want: anyerror!void };
    const cases = [_]Case{
        .{ .head = "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n", .want = {} },
        .{ .head = "GET /health HTTP/1.1\r\nHost: rebound.example:{d}\r\n", .want = error.ForbiddenHost },
        .{ .head = "GET /health HTTP/1.1\r\n", .want = error.BadRequest },
        .{ .head = "GET /health HTTP/1.1\r\nHost: localhost:{d}\r\nOrigin: http://evil.example\r\n", .want = error.ForbiddenOrigin },
        .{ .head = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:{d}\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n", .body = "{}", .want = error.UnsupportedMediaType },
        .{ .head = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:{d}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n", .body = "{}", .want = {} },
    };
    for (cases) |case| {
        const client = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
        defer _ = c.close(client);
        const to = c.sockaddr.in{ .port = std.mem.nativeToBig(u16, port), .addr = std.mem.nativeToBig(u32, 0x7F000001) };
        try std.testing.expectEqual(@as(c_int, 0), c.connect(client, @ptrCast(&to), @sizeOf(c.sockaddr.in)));
        var buf: [512]u8 = undefined;
        // Every case's head has at most one `{d}`; the ones without take no argument.
        const head = if (std.mem.indexOf(u8, case.head, "{d}")) |at|
            try std.fmt.bufPrint(&buf, "{s}{d}{s}\r\n{s}", .{ case.head[0..at], port, case.head[at + 3 ..], case.body })
        else
            try std.fmt.bufPrint(&buf, "{s}\r\n{s}", .{ case.head, case.body });
        try std.testing.expectEqual(@as(isize, @intCast(head.len)), c.send(client, head.ptr, head.len, 0));
        const accepted = c.accept(server, null, null);
        defer _ = c.close(accepted);
        var conn = Conn{ .fd = accepted };
        defer conn.release();
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        if (case.want) |_| {
            const req = try conn.read(arena.allocator());
            try std.testing.expectEqualStrings(case.body, req.body);
        } else |e| try std.testing.expectError(e, conn.read(arena.allocator()));
    }
}

/// A connected loopback pair: the server's end as a `Conn`, the client's fd, and the port (for the Host header).
pub fn testPair() !struct { conn: Conn, client: c.fd_t, port: u16 } {
    const server = try listen(0);
    defer _ = c.close(server);
    var addr: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    if (c.getsockname(server, @ptrCast(&addr), &len) != 0) return error.SocketFailed;
    const client = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    if (c.connect(client, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) != 0) return error.SocketFailed;
    const accepted = c.accept(server, null, null);
    if (accepted < 0) return error.SocketFailed;
    return .{ .conn = .{ .fd = accepted }, .client = client, .port = std.mem.bigToNative(u16, addr.port) };
}

/// Sends a POST of `body` (`declared` bytes in its Content-Length) to `path` from `client`, with a valid Host.
pub fn testPost(client: c.fd_t, port: u16, path: []const u8, declared: usize, body: []const u8) !void {
    var head: [256]u8 = undefined;
    const text = try std.fmt.bufPrint(&head, "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n", .{ path, port, declared });
    _ = c.send(client, text.ptr, text.len, 0);
    _ = c.send(client, body.ptr, body.len, 0);
}

test "events held go out on a flush, whole and in order, and never once they are discarded" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try testPair();
    defer _ = c.close(p.client);
    p.conn.event("0");
    p.conn.hold(arena.allocator());
    p.conn.event("1");
    p.conn.event("2");
    var got: [256]u8 = undefined;
    // Held: only the first is there.
    try std.testing.expectEqualStrings("data: 0\n\n", got[0..@intCast(c.recv(p.client, &got, "data: 0\n\n".len, c.MSG.WAITALL))]);
    try std.testing.expect(c.recv(p.client, &got, got.len, c.MSG.DONTWAIT) < 0);
    p.conn.flush();
    p.conn.event("3");
    p.conn.discard();
    p.conn.flush();
    p.conn.event("4");
    _ = c.close(p.conn.fd);
    var all: std.ArrayList(u8) = .empty;
    while (true) {
        const n = c.recv(p.client, &got, got.len, 0);
        if (n <= 0) break;
        try all.appendSlice(arena.allocator(), got[0..@intCast(n)]);
    }
    try std.testing.expectEqualStrings("data: 1\n\ndata: 2\n\ndata: 4\n\n", all.items);
}

test "a request reads, and gives its body budget back" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    const before = bodies_in_flight.load(.monotonic);
    try testPost(p.client, p.port, "/v1/chat/completions?x=1", 4, "abcd");
    const req = try p.conn.read(arena.allocator());
    try std.testing.expectEqualStrings("POST", req.method);
    try std.testing.expectEqualStrings("/v1/chat/completions", req.path);
    try std.testing.expectEqualStrings("abcd", req.body);
    try std.testing.expectEqual(before + 4, bodies_in_flight.load(.monotonic));
    p.conn.release();
    try std.testing.expectEqual(before, bodies_in_flight.load(.monotonic));
}

test "a body past what the budget has left is refused as busy, and dropped before the close" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // Leave 3 bytes of the budget.
    const taken = body_budget - 3 - bodies_in_flight.load(.monotonic);
    try std.testing.expect(reserveBody(taken));
    defer _ = bodies_in_flight.fetchSub(taken, .monotonic);
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    try testPost(p.client, p.port, "/completion", 4, "abcd");
    try std.testing.expectError(error.Busy, p.conn.read(arena.allocator()));
    try std.testing.expectEqual(0, p.conn.reserved);
    try std.testing.expectEqual(body_budget - 3, bodies_in_flight.load(.monotonic));
    // The body is gone from the socket: nothing is left to reset the connection on close.
    _ = c.shutdown(p.client, c.SHUT.WR);
    p.conn.settle();
    // Until the client's end of stream is here: `settle` waits for nothing where the whole body came with the head.
    var readable = [1]c.pollfd{.{ .fd = p.conn.fd, .events = c.POLL.IN, .revents = 0 }};
    try std.testing.expectEqual(1, c.poll(&readable, 1, 5000));
    var byte: u8 = 0;
    try std.testing.expectEqual(0, c.recv(p.conn.fd, &byte, 1, c.MSG.DONTWAIT));
}

/// Sends a POST with 4 MB of body, `declared` in its Content-Length, to the server at `addr`. Every byte must go out, and
/// then the reply must come whole, up to the end of the stream: how a client that sends first and reads later sees it.
fn testRefused(addr: *const c.sockaddr.in, declared: usize, status: []const u8) !void {
    const client = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    defer _ = c.close(client);
    const one: c_int = 1;
    _ = c.setsockopt(client, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
    try std.testing.expectEqual(0, c.connect(client, @ptrCast(addr), @sizeOf(c.sockaddr.in)));
    try testPost(client, std.mem.bigToNative(u16, addr.port), "/completion", declared, "");
    const block: [64 << 10]u8 = @splat('a');
    for (0..64) |_| try std.testing.expectEqual(@as(isize, block.len), c.send(client, &block, block.len, 0));
    var reply: [1024]u8 = undefined;
    var len: usize = 0;
    while (true) {
        const n = c.recv(client, reply[len..].ptr, reply.len - len, 0);
        try std.testing.expect(n >= 0);
        if (n == 0) break;
        len += @intCast(n);
    }
    try std.testing.expect(std.mem.startsWith(u8, reply[0..len], "HTTP/1.1 "));
    try std.testing.expectEqualStrings(status, reply["HTTP/1.1 ".len..][0..3]);
}

test "a refusal reaches a client that is still sending its body" {
    const Refuse = struct {
        fn handle(_: *const u8, conn: *Conn) void {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            if (conn.read(arena.allocator())) |_| conn.respond(200, "text/plain", "") else |_| conn.respond(413, "text/plain", "too large");
        }
    };
    const none: u8 = 0;
    const fd = try listen(0);
    var addr: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    _ = c.getsockname(fd, @ptrCast(&addr), &len);
    (try std.Thread.spawn(.{}, accept, .{ fd, &none, Refuse.handle })).detach();
    for (0..5) |_| try testRefused(&addr, max_body + 1, "413");
    while (connections.load(.monotonic) > 0) _ = c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
}

test "requests take the engine in the order they came, and one whose client left lets go of its place" {
    const Asker = struct {
        line: *Line,
        conn: *Conn,
        order: *[4]u8,
        served: *std.atomic.Value(usize),
        name: u8,
        got: std.atomic.Value(u8) = .init(0),

        fn run(self: *@This()) void {
            const mine = self.line.enter(self.conn);
            self.got.store(if (mine) 'y' else 'n', .release);
            if (!mine) return;
            self.order[self.served.fetchAdd(1, .monotonic)] = self.name;
            self.line.leave();
        }

        fn waiting(line: *Line) usize {
            _ = c.pthread_mutex_lock(&line.m);
            defer _ = c.pthread_mutex_unlock(&line.m);
            return line.waiting.len();
        }
    };
    var line: Line = .{};
    var order: [4]u8 = @splat(' ');
    var served: std.atomic.Value(usize) = .init(0);
    var first = try testPair();
    defer _ = c.close(first.client);
    defer _ = c.close(first.conn.fd);
    try std.testing.expect(line.enter(&first.conn));
    var pairs: [4]@TypeOf(first) = undefined;
    var askers: [4]Asker = undefined;
    var threads: [4]std.Thread = undefined;
    for (&pairs, &askers, &threads, "abcd", 1..) |*p, *asker, *t, name, n| {
        p.* = try testPair();
        asker.* = .{ .line = &line, .conn = &p.conn, .order = &order, .served = &served, .name = name };
        t.* = try std.Thread.spawn(.{}, Asker.run, .{asker});
        while (Asker.waiting(&line) < n) _ = c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
    }
    // The second one's client goes: it leaves the line while the engine is still taken.
    _ = c.close(pairs[1].client);
    threads[1].join();
    try std.testing.expectEqual('n', askers[1].got.load(.acquire));
    try std.testing.expectEqual(3, Asker.waiting(&line));
    line.leave();
    for ([_]usize{ 0, 2, 3 }) |i| threads[i].join();
    try std.testing.expectEqualStrings("acd ", &order);
    try std.testing.expect(!line.taken);
    for (pairs, 0..) |p, i| {
        if (i != 1) _ = c.close(p.client);
        _ = c.close(p.conn.fd);
    }
}

test "a server that ends gets the engine ahead of all who wait, once the request that has it sees its client as gone" {
    var line: Line = .{};
    var p = try testPair();
    defer _ = c.close(p.client);
    defer _ = c.close(p.conn.fd);
    try std.testing.expect(line.enter(&p.conn));
    try std.testing.expectEqualStrings("the client hung up", leaver());
    const Waiter = struct {
        line: *Line,
        conn: *Conn,
        got: ?bool = null,

        fn run(self: *@This()) void {
            self.got = self.line.enter(self.conn);
        }
    };
    var other = try testPair();
    defer _ = c.close(other.client);
    defer _ = c.close(other.conn.fd);
    var waiter = Waiter{ .line = &line, .conn = &other.conn };
    const waits = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
    const closer = try std.Thread.spawn(.{}, Line.close, .{&line});
    defer ending.store(false, .release);
    while (!p.conn.gone()) _ = c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
    try std.testing.expectEqualStrings("the server ended", leaver());
    try std.testing.expect(line.taken);
    line.leave();
    closer.join();
    waits.join();
    try std.testing.expectEqual(false, waiter.got);
    try std.testing.expect(line.taken);
}

test "a head past 64 KiB is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    // A send buffer that holds the whole head, so the sends return before the read starts.
    const room: c_int = 256 << 10;
    try std.testing.expectEqual(0, c.setsockopt(p.client, c.SOL.SOCKET, c.SO.SNDBUF, &room, @sizeOf(c_int)));
    const start = "GET /health HTTP/1.1\r\nX-Long: ";
    const long: [80 << 10]u8 = @splat('a');
    try std.testing.expectEqual(@as(isize, start.len), c.send(p.client, start, start.len, 0));
    try std.testing.expectEqual(@as(isize, long.len), c.send(p.client, &long, long.len, 0));
    try std.testing.expectError(error.HeaderTooLarge, p.conn.read(arena.allocator()));
}

test "a request from a web page takes no body budget and no memory for its body" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    const before = bodies_in_flight.load(.monotonic);
    var head: [256]u8 = undefined;
    const text = try std.fmt.bufPrint(&head, "POST /completion HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: http://evil.example\r\nContent-Length: {d}\r\n\r\n", .{ p.port, max_body });
    _ = c.send(p.client, text.ptr, text.len, 0);
    // None of the body has come, and the answer stands already.
    try std.testing.expectError(error.ForbiddenOrigin, p.conn.read(arena.allocator()));
    try std.testing.expectEqual(before, bodies_in_flight.load(.monotonic));
    try std.testing.expect(p.conn.unread);
}

test "a declared body past the limit is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = try testPair();
    defer _ = c.close(p.conn.fd);
    defer _ = c.close(p.client);
    try testPost(p.client, p.port, "/completion", max_body + 1, "");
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
    try testPost(p.client, p.port, "/completion", max_body, "ab");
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
    // One more, with a body on its way, gets its 503 too.
    try testRefused(&addr, 4 << 20, "503");
    // The held ones get nothing; the last one gets the 503 at once.
    var reply: [512]u8 = undefined;
    const n = c.recv(clients[max_connections], &reply, reply.len, 0);
    try std.testing.expect(n > 0);
    try std.testing.expect(std.mem.startsWith(u8, reply[0..@intCast(n)], "HTTP/1.1 503 "));
    hold.open.store(true, .release);
    while (connections.load(.monotonic) > 0) _ = c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
}

test "gone: an open client is not gone, even with more bytes waiting; a close or a reset is" {
    {
        var p = try testPair();
        defer _ = c.close(p.client);
        defer _ = c.close(p.conn.fd);
        try std.testing.expect(!p.conn.gone());
        // Bytes past the request (a pipelined second request) are no hang-up.
        _ = c.send(p.client, "GET / HTTP/1.1\r\n", 16, 0);
        _ = c.nanosleep(&.{ .sec = 0, .nsec = 20 * std.time.ns_per_ms }, null);
        try std.testing.expect(!p.conn.gone());
        // Nor do they hide one.
        _ = c.shutdown(p.client, c.SHUT.WR);
        _ = c.nanosleep(&.{ .sec = 0, .nsec = 20 * std.time.ns_per_ms }, null);
        try std.testing.expect(p.conn.gone());
    }
    {
        var p = try testPair();
        defer _ = c.close(p.conn.fd);
        _ = c.close(p.client);
        _ = c.nanosleep(&.{ .sec = 0, .nsec = 20 * std.time.ns_per_ms }, null);
        try std.testing.expect(p.conn.gone());
    }
    {
        var p = try testPair();
        defer _ = c.close(p.conn.fd);
        // A close with a zero linger sends a reset, as a killed client's kernel does.
        const hard = c.linger{ .onoff = 1, .linger = 0 };
        _ = c.setsockopt(p.client, c.SOL.SOCKET, c.SO.LINGER, &hard, @sizeOf(c.linger));
        _ = c.close(p.client);
        _ = c.nanosleep(&.{ .sec = 0, .nsec = 20 * std.time.ns_per_ms }, null);
        try std.testing.expect(p.conn.gone());
    }
}

test "gone: a client that shuts its sending side counts as gone, so generation stops for it" {
    // HTTP clients do not half-close after a request; one that does is taken for one that hung up.
    var p = try testPair();
    defer _ = c.close(p.client);
    defer _ = c.close(p.conn.fd);
    _ = c.shutdown(p.client, c.SHUT.WR);
    _ = c.nanosleep(&.{ .sec = 0, .nsec = 20 * std.time.ns_per_ms }, null);
    try std.testing.expect(p.conn.gone());
}

test "a send to a client that hung up, or that stops reading past the send timeout, marks the connection dead" {
    const one: c_int = 1;
    {
        var p = try testPair();
        defer _ = c.close(p.conn.fd);
        _ = c.setsockopt(p.conn.fd, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
        _ = c.close(p.client);
        _ = c.nanosleep(&.{ .sec = 0, .nsec = 20 * std.time.ns_per_ms }, null);
        // The first send may still fit the socket's buffer; the reset it draws fails a later one.
        for (0..50) |_| {
            p.conn.event("{}");
            if (p.conn.dead) break;
            _ = c.nanosleep(&.{ .sec = 0, .nsec = 5 * std.time.ns_per_ms }, null);
        }
        try std.testing.expect(p.conn.dead);
        try std.testing.expect(p.conn.gone());
    }
    {
        var p = try testPair();
        defer _ = c.close(p.client);
        defer _ = c.close(p.conn.fd);
        _ = c.setsockopt(p.conn.fd, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
        // The server's own patience is 30 s; a short one here.
        p.conn.patience_ns = 200 * std.time.ns_per_ms;
        _ = c.setsockopt(p.conn.fd, c.SOL.SOCKET, c.SO.SNDTIMEO, &send_look, @sizeOf(c.timeval));
        var block: [64 << 10]u8 = undefined;
        @memset(&block, 'x');
        const t0 = os.nowNs();
        // The client reads nothing: the buffers fill, then a send waits out the timeout and fails.
        while (!p.conn.dead and os.nowNs() - t0 < 10 * std.time.ns_per_s) p.conn.event(&block);
        try std.testing.expect(p.conn.dead);
        try std.testing.expect(os.nowNs() - t0 < 5 * std.time.ns_per_s);
    }
}

/// A server whose one request holds the engine while its client gets more bytes than a connection holds unread.
const TestSender = struct {
    line: Line = .{},

    const size = 16 << 20;

    fn handle(s: *TestSender, conn: *Conn) void {
        const body = std.heap.page_allocator.alloc(u8, size) catch return;
        defer std.heap.page_allocator.free(body);
        @memset(body, 'x');
        if (!s.line.enter(conn)) return;
        defer s.line.leave();
        conn.respond(200, "text/plain", body);
    }

    /// Starts it, and gives a client's connection to it, once a send waits for the client.
    fn start(s: *TestSender) !c.fd_t {
        const fd = try listen(0);
        var addr: c.sockaddr.in = undefined;
        var len: c.socklen_t = @sizeOf(c.sockaddr.in);
        _ = c.getsockname(fd, @ptrCast(&addr), &len);
        (try std.Thread.spawn(.{}, accept, .{ fd, s, handle })).detach();
        const client = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
        try std.testing.expectEqual(0, c.connect(client, @ptrCast(&addr), @sizeOf(c.sockaddr.in)));
        sleep(500);
        try std.testing.expect(s.line.taken);
        return client;
    }

    fn sleep(ms: isize) void {
        _ = c.nanosleep(&.{ .sec = @divTrunc(ms, 1000), .nsec = @rem(ms, 1000) * std.time.ns_per_ms }, null);
    }
};

test "a client that stopped reading, or that takes a reply in sips, does not hold up a server that ends" {
    for ([_]bool{ false, true }) |sips| {
        var s: TestSender = .{};
        const client = try s.start();
        // As long as the server goes on, a pause is no reason to cut the reply.
        TestSender.sleep(1500);
        try std.testing.expect(s.line.taken);
        const Sipper = struct {
            fn run(fd: c.fd_t, over: *std.atomic.Value(bool)) void {
                var some: [32 << 10]u8 = undefined;
                while (!over.load(.acquire)) {
                    if (c.recv(fd, &some, some.len, 0) <= 0) return;
                    TestSender.sleep(50);
                }
            }
        };
        var over: std.atomic.Value(bool) = .init(false);
        const sipper = if (sips) try std.Thread.spawn(.{}, Sipper.run, .{ client, &over }) else null;
        const from = os.nowNs();
        s.line.close();
        const took = os.nowNs() - from;
        ending.store(false, .release);
        over.store(true, .release);
        if (sipper) |t| t.join();
        _ = c.close(client);
        while (connections.load(.monotonic) > 0) TestSender.sleep(1);
        errdefer std.debug.print("the end waited {d} ms\n", .{took / std.time.ns_per_ms});
        try std.testing.expect(took < 8 * std.time.ns_per_s);
    }
}

test "a client that reads gets its reply whole from a server that ends, also after a pause" {
    var s: TestSender = .{};
    const client = try s.start();
    defer _ = c.close(client);
    const closer = try std.Thread.spawn(.{}, Line.close, .{&s.line});
    defer ending.store(false, .release);
    const some = try std.testing.allocator.alloc(u8, 1 << 20);
    defer std.testing.allocator.free(some);
    var got: usize = 0;
    var pauses: usize = 0;
    while (true) {
        if (got >= pauses * (5 << 20)) {
            TestSender.sleep(500);
            pauses += 1;
        }
        const n = c.recv(client, some.ptr, some.len, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    closer.join();
    try std.testing.expect(got > TestSender.size);
    while (connections.load(.monotonic) > 0) TestSender.sleep(1);
}

test "cut and mutated requests read as a request or an error, and give their body budget back" {
    var prng = std.Random.DefaultPrng.init(0x4854);
    const rng = prng.random();
    const before = bodies_in_flight.load(.monotonic);
    const pieces = [_][]const u8{
        "POST /v1/chat/completions?x=1 HTTP/1.1\r\n", "GET /health HTTP/1.1\r\n",       "Host: 127.0.0.1:{d}\r\n",                  "Host: localhost:{d}\r\n",
        "Content-Type: application/json\r\n",         "Content-Length: 7\r\n",          "Content-Length: 99999999999999999999\r\n", "Content-Length: -1\r\n",
        "Content-Length: 600000000\r\n",              "Transfer-Encoding: chunked\r\n", "Expect: 100-continue\r\n",                 "Origin: http://127.0.0.1:1\r\n",
        "Origin: null\r\n",                           "Host: [::1]\r\n",                ":\r\n",                                    "\r\n",
        "{\"a\":1}",                                  " ",                              "\x00\xff",
    };
    for (0..400) |_| {
        var p = try testPair();
        defer _ = c.close(p.client);
        var req: [1024]u8 = undefined;
        var len: usize = 0;
        for (0..rng.intRangeAtMost(usize, 0, 8)) |_| {
            const piece = pieces[rng.uintLessThan(usize, pieces.len)];
            const text = if (std.mem.indexOf(u8, piece, "{d}")) |at|
                try std.fmt.bufPrint(req[len..], "{s}{d}{s}", .{ piece[0..at], p.port, piece[at + 3 ..] })
            else
                try std.fmt.bufPrint(req[len..], "{s}", .{piece});
            len += text.len;
        }
        // A byte changed, then the request cut; the client sends no more, so every read ends.
        if (len > 0 and rng.boolean()) req[rng.uintLessThan(usize, len)] = rng.int(u8);
        const sent = rng.uintAtMost(usize, len);
        if (sent > 0) _ = c.send(p.client, &req, sent, 0);
        _ = c.shutdown(p.client, c.SHUT.WR);
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        if (p.conn.read(arena.allocator())) |r| {
            try std.testing.expect(r.body.len <= sent);
        } else |_| {}
        p.conn.release();
        _ = c.close(p.conn.fd);
    }
    try std.testing.expectEqual(before, bodies_in_flight.load(.monotonic));
}
