//! The OpenAI-compatible surface: `POST /v1/chat/completions` (stream and non-stream), `GET /v1/models`,
//! `GET /health`; and llama-server's token-id surface: `POST /completion`, `POST /tokenize`. One generation runs at
//! a time; other requests wait in line (`http.Line`).
const std = @import("std");
const http = @import("http.zig");
const disk = @import("disk.zig");
const os = @import("os.zig");
const chat = @import("chat.zig");
const model = @import("model.zig");
const state = @import("state.zig");
const sample = @import("sample.zig");
const vision = @import("vision.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Value = std.json.Value;

/// `top_logprobs` at most (OpenAI's own limit).
const max_top_logprobs = 20;
/// Images whose rows stay at hand (one more drops the one unused longest), and the most one request may hold, so
/// that a request never needs more of them at once than are kept.
const images_kept = 32;
/// The 400s of a request with images, the same on both endpoints.
const no_tower = "images need the model's vision tower: start permalloy with --mmproj";
const bad_image = "an image must be a base64 `data:` URL of a picture ImageIO reads";
const too_many = std.fmt.comptimePrint("a request may hold at most {d} pictures", .{images_kept});
const collision = "two pictures of this request share an image id: send them in separate requests";
const too_large = std.fmt.comptimePrint("a picture may be at most {d} pixels on a side and {d} pixels in all", .{ vision.max_side, vision.max_decoded });
const damaged = "a picture's file is damaged or cut short";
const bad_format = "a picture must be PNG, JPEG, WebP, GIF, HEIC or BMP";
const too_thin = std.fmt.comptimePrint("a picture's long side may be at most {d} times its short side", .{vision.max_ratio});

/// The 404: a client set up with the wrong base URL is the usual reason.
const no_endpoint = "no such endpoint: there are GET /health, GET /v1/models, POST /v1/chat/completions, POST /completion, " ++
    "POST /tokenize, POST /detokenize, POST /slots/N/erase and POST /slots/N/save (the base URL of an OpenAI client ends in /v1)";

/// The 500 of a request whose slot could not grow (`state.Cache.acquire`): what the slots hold stays.
const no_room = "not enough memory for this conversation's length; the server keeps what it holds";

/// The 400 for a request whose pictures `look` or `see` refused with `e`; null: `e` is the server's (the GPU's, a
/// kernel's, memory's), not the request's.
fn refusal(e: anyerror) ?[]const u8 {
    return switch (e) {
        error.NoVisionTower => no_tower,
        error.ImageTooLarge => too_large,
        error.UnsupportedImageFormat => bad_format,
        error.DamagedImage => damaged,
        error.ImageTooThin => too_thin,
        error.TooManyImages => too_many,
        error.ImageIdCollision => collision,
        error.PromptTooLong => "the prompt with its pictures is longer than the context (--ctx)",
        error.BadImage, error.UnreadableImage, error.InvalidCharacter, error.InvalidPadding, error.NoSpaceLeft => bad_image,
        else => null,
    };
}

/// The 500 of a conversation that could not be written to disk; the server keeps it.
const no_disk = "not enough free disk space to save this conversation; the server still holds it";

/// The slot of a path `/slots/<n>/<action>`; null: another path.
fn slotIn(path: []const u8, comptime action: []const u8) ?usize {
    const head = "/slots/";
    const tail = "/" ++ action;
    if (path.len < head.len + tail.len or !std.mem.startsWith(u8, path, head) or !std.mem.endsWith(u8, path, tail)) return null;
    return std.fmt.parseInt(usize, path[head.len .. path.len - tail.len], 10) catch null;
}

test "the paths that erase and save a slot" {
    try std.testing.expectEqual(@as(?usize, 1), slotIn("/slots/1/erase", "erase"));
    try std.testing.expectEqual(@as(?usize, 3), slotIn("/slots/3/save", "save"));
    for ([_][]const u8{ "/slots/1", "/slots//erase", "/slots/a/erase", "/slots/1/save", "/slots/erase" }) |p| {
        try std.testing.expectEqual(@as(?usize, null), slotIn(p, "erase"));
    }
}

/// `GET /health` once the model has loaded: `images` is whether requests may hold pictures (a vision tower loaded).
fn health(images: bool) []const u8 {
    return if (images) "{\"status\":\"ok\",\"images\":true}" else "{\"status\":\"ok\",\"images\":false}";
}

/// What a request's pictures are checked against, where the server has a vision tower: the pad's id, the fewest rows
/// a picture becomes, and the context.
const Sight = struct { image_pad: u32, least_rows: usize, ctx: usize };

/// The fewest tokens a prompt of `len` ids comes to once each of its `pads` pictures is its rows.
fn leastTokens(len: usize, pads: usize, least_rows: usize) usize {
    return len - pads + least_rows * pads;
}

/// A `/completion` request's pictures, or why they are refused: `too_long` is the fewest tokens the prompt would
/// take, at or past the context.
const Pictures = union(enum) { ok: []const Value, bad: []const u8, too_long: usize };

/// The pictures of the `/completion` request `root`: its `multimodal_data`, a list of base64 `data:` URLs, one an
/// `<|image_pad|>` id of the prompt `ids`, in prompt order, `images_kept` at most. No field, null or an empty list:
/// none, and the prompt is ids alone (a pad id in it stays a token, as before the field). `sight`: null without a
/// vision tower. A prompt that cannot fit the context even with the smallest pictures is refused before any is
/// decoded.
fn picturesOf(a: std.mem.Allocator, root: Value, sight: ?Sight, ids: []const u32) !Pictures {
    const list: []const Value = switch (field(root, "multimodal_data") orelse .null) {
        .null => &.{},
        .array => |many| many.items,
        else => return .{ .bad = "`multimodal_data` must be a list of base64 `data:` URLs" },
    };
    if (list.len == 0) return .{ .ok = &.{} };
    const s = sight orelse return .{ .bad = no_tower };
    if (list.len > images_kept) return .{ .bad = too_many };
    var pads: usize = 0;
    for (ids) |id| pads += @intFromBool(id == s.image_pad);
    if (pads != list.len) return .{ .bad = try std.fmt.allocPrint(a, "`multimodal_data` holds {d} images and the prompt {d} `<|image_pad|>` tokens: one image a pad, in prompt order", .{ list.len, pads }) };
    const least = leastTokens(ids.len, pads, s.least_rows);
    if (least >= s.ctx) return .{ .too_long = least };
    return .{ .ok = list };
}

/// The id of the picture whose bytes have SHA-256 `digest`: the high bit, which no token has, then 31 bits of it.
fn imageId(digest: *const [32]u8) u32 {
    return 1 << 31 | std.mem.readInt(u32, digest[0..4], .little) >> 1;
}

/// What the kept images make of a picture of `len` bytes, SHA-256 `digest` and id `id` in request `now`: the same
/// picture kept (`reuse`), a kept one of another picture under the same id that this request uses too (`collide`),
/// or that it does not (`replace`), or none (`new`).
const Admit = union(enum) { reuse: usize, collide, replace: usize, new };

fn admit(kept: []const model.Image, id: u32, digest: *const [32]u8, len: usize, now: u64) Admit {
    for (kept, 0..) |image, i| if (image.id == id) {
        if (image.len == len and std.mem.eql(u8, &image.digest, digest)) return .{ .reuse = i };
        return if (image.used == now) .collide else .{ .replace = i };
    };
    return .new;
}

/// Frees kept image `i`, and cuts every slot of `slots` (a `state.Cache`) back to before its id. A slot's prefix is
/// matched on ids alone, so no slot may hold an id whose rows are gone: another picture could come under it.
fn drop(kept: *std.ArrayList(model.Image), i: usize, slots: anytype) void {
    const image = kept.swapRemove(i);
    std.heap.c_allocator.free(image.rows);
    slots.forget(image.id);
}

/// Drops the kept images unused longest until `kept` holds at most `most`. One that request `now` uses stays: a
/// request's own images are never freed under it.
fn evictTo(kept: *std.ArrayList(model.Image), most: usize, now: u64, slots: anytype) void {
    while (kept.items.len > most) {
        var oldest: usize = 0;
        for (kept.items, 0..) |image, i| if (image.used < kept.items[oldest].used) {
            oldest = i;
        };
        if (kept.items[oldest].used == now) return;
        drop(kept, oldest, slots);
    }
}

/// A request's picture: its bytes, their SHA-256 and the image id from it.
const Picture = struct { bytes: []const u8, digest: [32]u8, id: u32 };

/// A request's pictures and the rows they come to.
const Shown = struct { pictures: []const Picture, rows: usize };

/// The picture of a message part: a `data:` URL, or an object with one as `url`.
fn picture(a: std.mem.Allocator, part: Value) !Picture {
    const url = string(part) orelse string(field(part, "url")) orelse return error.BadImage;
    const marker = ";base64,";
    if (!std.mem.startsWith(u8, url, "data:")) return error.BadImage;
    const text = url[(std.mem.indexOf(u8, url, marker) orelse return error.BadImage) + marker.len ..];
    const bytes = try a.alloc(u8, try std.base64.standard.Decoder.calcSizeForSlice(text));
    try std.base64.standard.Decoder.decode(bytes, text);
    var p: Picture = .{ .bytes = bytes, .digest = undefined, .id = undefined };
    std.crypto.hash.sha2.Sha256.hash(bytes, &p.digest, .{});
    p.id = imageId(&p.digest);
    return p;
}

/// Gives each of `pictures`, request `now`'s, its kept image in `kept` (allocated with `gpa`), `tower` embedding
/// the new ones, and writes its row count to `rows`. `tower` is a `vision.Tower` or a stand-in with its `embed`;
/// `slots` as `drop` takes. The kept images go back to `images_kept` after. error.ClientGone: `client` (an
/// `http.Conn`) left before all were embedded; those that were stay kept.
fn place(gpa: std.mem.Allocator, kept: *std.ArrayList(model.Image), pictures: []const Picture, rows: []usize, now: u64, tower: anytype, slots: anytype, client: anytype) !void {
    // Back to `images_kept` whatever came of the request.
    defer evictTo(kept, images_kept, now, slots);
    // The request's kept pictures are its own before any is evicted: a new picture at an earlier pad must not
    // evict one that a later pad uses.
    for (pictures) |p| switch (admit(kept.items, p.id, &p.digest, p.bytes.len, now)) {
        .reuse => |i| kept.items[i].used = now,
        .collide, .replace, .new => {},
    };
    for (pictures, rows) |p, *n| {
        // Another picture under the same id (2^-31 a pair): it goes, and the slots with it, unless this request
        // holds it too.
        const found = admit(kept.items, p.id, &p.digest, p.bytes.len, now);
        switch (found) {
            .collide => return error.ImageIdCollision,
            .replace => |i| drop(kept, i, slots),
            .reuse, .new => {},
        }
        const image = if (found == .reuse) &kept.items[found.reuse] else new: {
            if (client.gone()) return error.ClientGone;
            const made = try tower.embed(std.heap.c_allocator, p.bytes);
            errdefer std.heap.c_allocator.free(made.rows);
            evictTo(kept, images_kept - 1, now, slots);
            try kept.append(gpa, .{ .id = p.id, .digest = p.digest, .len = p.bytes.len, .gh = made.gh, .gw = made.gw, .rows = made.rows, .used = 0 });
            break :new &kept.items[kept.items.len - 1];
        };
        image.used = now;
        n.* = image.gh * image.gw;
    }
}

/// Answers a request that `http.Conn.read` did not take, for its error `e`.
pub fn unread(conn: *http.Conn, a: std.mem.Allocator, e: anyerror) void {
    switch (e) {
        error.ConnectionClosed => {},
        error.LengthRequired => fail(conn, a, 411, null, "a Content-Length is required"),
        error.BodyTooLarge => fail(conn, a, 413, null, "request body too large"),
        error.HeaderTooLarge => fail(conn, a, 431, null, "request head too large"),
        error.Busy => conn.respond(503, "application/json", http.busy),
        error.Timeout => fail(conn, a, 408, null, "the request did not arrive in time"),
        error.ForbiddenHost => fail(conn, a, 403, null, "the Host header must be 127.0.0.1, localhost or [::1] with this server's port"),
        error.ForbiddenOrigin => fail(conn, a, 403, null, "requests from web pages are only taken from a loopback origin"),
        error.UnsupportedMediaType => fail(conn, a, 415, null, "a POST body must be sent as Content-Type: application/json"),
        else => fail(conn, a, 400, null, "malformed request"),
    }
}

pub const Server = struct {
    tok: *const Tokenizer,
    md: *model.Model,
    /// What makes an image the trunk's rows, where the server has the model's vision tower.
    tower: ?*vision.Tower = null,
    cache: state.Cache,
    /// Where conversations outlive the server (`--conversations`); null: nowhere, nothing is written.
    folder: ?*disk.Folder = null,
    /// The slots whose file in `folder` this server found and did not take up. It stays until the slot has a conversation of
    /// its own to save.
    left: [state.max_slots]bool = @splat(false),
    model_name: []const u8,
    /// Sampling where a request does not say: the model's own (GGUF `general.sampling.*`).
    temperature: f32,
    top_k: usize,
    top_p: f32,
    /// The tokens that end a reply.
    eos: [2]u32,
    /// `<think>`, `</think>`, `<tool_call>` and `</tool_call>`: where a reply's thought, text and tool calls start
    /// and end, for PERMALLOY_TIMING's draft counts by phase (`Run.phaseOf`). None: no such tokens.
    marks: [4]u32 = @splat(std.math.maxInt(u32)),
    line: http.Line = .{},
    requests: u64 = 0,
    gpu_failures: GpuFailures = .{},
    /// PERMALLOY_REPLIES (bench): past replies go into a chat's prompt by the tokens they were made of (`chat.Replies`).
    replies: ?chat.Replies = null,

    /// What pictures are checked against; null: no vision tower.
    fn sight(self: *const Server) ?Sight {
        const tower = self.tower orelse return null;
        return .{ .image_pad = self.md.image_pad, .least_rows = tower.leastRows(), .ctx = self.md.ctx };
    }

    pub fn handle(self: *Server, conn: *http.Conn) void {
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const req = conn.read(a) catch |e| return unread(conn, a, e);
        const get = std.mem.eql(u8, req.method, "GET");
        // A known path with the wrong method is a 405, as on the POST endpoints below, not a 404.
        if (!get and (std.mem.eql(u8, req.path, "/health") or std.mem.eql(u8, req.path, "/v1/models"))) return fail(conn, a, 405, null, "use GET");
        if (std.mem.eql(u8, req.path, "/health")) return conn.respond(200, "application/json", health(self.tower != null));
        if (std.mem.eql(u8, req.path, "/v1/models")) {
            var body: std.ArrayList(u8) = .empty;
            body.appendSlice(a, "{\"object\":\"list\",\"data\":[{\"id\":") catch return;
            http.jsonString(a, &body, self.model_name) catch return;
            // `created` as llama-server gives it, the time of the request: OpenAI's model object has one.
            body.print(a, ",\"object\":\"model\",\"created\":{d},\"owned_by\":\"permalloy\"}}]}}", .{os.unixTime()}) catch return;
            return conn.respond(200, "application/json", body.items);
        }
        if (chat.unfit(req.body, chat.max_nesting, chat.max_values)) |why| return fail(conn, a, 400, null, switch (why) {
            .deep => std.fmt.comptimePrint("request body nests deeper than {d} levels", .{chat.max_nesting}),
            .many => std.fmt.comptimePrint("request body holds more than {d} values", .{chat.max_values}),
        });
        if (std.mem.eql(u8, req.path, "/v1/chat/completions")) {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            return self.chatCompletions(conn, a, req.body) catch |e| self.failed(conn, a, e);
        }
        if (std.mem.eql(u8, req.path, "/completion") or std.mem.eql(u8, req.path, "/completions")) {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            return self.completion(conn, a, req.body) catch |e| self.failed(conn, a, e);
        }
        if (std.mem.eql(u8, req.path, "/tokenize")) {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            return self.tokenize(conn, a, req.body) catch |e| fail(conn, a, 500, null, @errorName(e));
        }
        if (std.mem.eql(u8, req.path, "/detokenize")) {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            return self.detokenize(conn, a, req.body) catch |e| fail(conn, a, 500, null, @errorName(e));
        }
        if (slotIn(req.path, "erase")) |at| {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            if (at >= self.cache.count) return fail(conn, a, 400, null, "no such slot");
            return self.erase(conn, at) catch |e| self.failed(conn, a, e);
        }
        if (slotIn(req.path, "save")) |at| {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            const folder = self.folder orelse return fail(conn, a, 400, null, "no folder to save to: start permalloy with --conversations");
            if (at >= self.cache.count) return fail(conn, a, 400, null, "no such slot");
            return self.save(conn, a, folder, at) catch |e| self.failed(conn, a, e);
        }
        fail(conn, a, 404, null, no_endpoint);
    }

    /// Writes a slot's conversation to disk now.
    fn save(self: *Server, conn: *http.Conn, a: std.mem.Allocator, folder: *disk.Folder, at: usize) !void {
        if (!self.line.enter(conn)) return;
        defer self.line.leave();
        self.md.faults.begin();
        try self.md.drain();
        try self.cache.mend();
        const clock = os.nowNs();
        const written = self.keep(folder, at) catch |e| return if (e == error.NoSpaceLeft) error.NoDiskSpace else e;
        const held = if (self.cache.slots[at]) |s| s.st.ids.items.len else 0;
        const ms = os.msSince(clock);
        conn.respond(200, "application/json", try std.fmt.allocPrint(a, "{{\"saved\":true,\"tokens\":{d},\"bytes_written\":{d},\"ms\":{d:.3}}}", .{ held, written, ms }));
    }

    /// `state.Cache.save`, with a line in the log for a file it wrote.
    fn keep(self: *Server, folder: *disk.Folder, at: usize) !u64 {
        const clock = os.nowNs();
        const written = try self.cache.save(at, folder);
        if (written == 0) return 0;
        const held = self.cache.slots[at].?.st.ids.items.len;
        const gb = @as(f64, @floatFromInt(written)) / 1e9;
        const over = if (self.left[at]) ", in the place of the file that was not taken up" else "";
        std.debug.print("conversation {d}: {d} tokens saved, {d:.2} GB written in {d:.0} ms{s}\n", .{ at, held, gb, os.msSince(clock), over });
        self.left[at] = false;
        return written;
    }

    /// Takes up the conversations in the folder, at the start: nobody else has the engine yet. A file that is not taken up stays.
    pub fn restore(self: *Server, folder: *disk.Folder) void {
        for (self.cache.count..disk.files) |at| {
            if (folder.has(at) catch false) std.debug.print("conversation {d}: its file stays on disk, this server keeps {d} (--slots)\n", .{ at, self.cache.count });
        }
        for (0..self.cache.count) |at| {
            const clock = os.nowNs();
            const held = self.cache.restore(at, folder, self.tower != null) catch |e| {
                self.left[at] = true;
                std.debug.print("conversation {d}: not taken up from disk, {s}; the file stays until this slot has a conversation to save\n", .{ at, switch (e) {
                    error.OtherServer => "another build, model file, context or set of options saved it",
                    error.Damaged => "its file is damaged",
                    error.NotPrivate => "its file is another account's, or others have rights to it",
                    error.NoVisionTower => "it has a picture and this server no vision tower",
                    error.OutOfMemory => "there is not enough memory",
                    else => @errorName(e),
                } });
                continue;
            };
            if (held > 0) std.debug.print("conversation {d}: {d} tokens taken up from disk in {d:.0} ms\n", .{ at, held, os.msSince(clock) });
        }
    }

    /// The server ends: cuts the reply that runs, takes the engine for good, and writes what the slots hold to the folder, the
    /// one used last first. The file of an empty slot stays, and that of a slot a request failed in: what it holds may be wrong.
    /// None of it needs a GPU that works: a failing one is no reason to lose the other slots.
    pub fn end(self: *Server, folder: *disk.Folder) void {
        self.line.close();
        // What a failed request left running writes to that request's slot only.
        self.md.drain() catch |e| std.debug.print("the GPU does not end what a failed request left: {s}\n", .{@errorName(e)});
        var order: [state.max_slots]usize = undefined;
        for (&order, 0..) |*o, i| o.* = i;
        std.mem.sort(usize, &order, &self.cache, struct {
            fn used(cache: *const state.Cache, at: usize) u64 {
                return if (cache.slots[at]) |s| s.used else 0;
            }
            fn before(cache: *const state.Cache, x: usize, y: usize) bool {
                return used(cache, x) > used(cache, y);
            }
        }.before);
        for (order) |at| {
            if (self.cache.slots[at]) |s| if (s.spoiled) {
                const stays = if (folder.has(at) catch false) "; its file from before stays" else "";
                std.debug.print("conversation {d}: not saved, a request failed in it{s}\n", .{ at, stays });
                continue;
            };
            _ = self.keep(folder, at) catch |e| {
                std.debug.print("conversation {d}: not saved, {s}\n", .{ at, if (e == error.NoSpaceLeft) "not enough free disk space" else @errorName(e) });
            };
        }
    }

    /// Lets go of a slot's conversation, of the memory it took and of its file.
    fn erase(self: *Server, conn: *http.Conn, at: usize) !void {
        if (!self.line.enter(conn)) return;
        defer self.line.leave();
        self.md.faults.begin();
        try self.md.drain();
        try self.cache.mend();
        if (self.folder) |folder| {
            if (try folder.remove(at)) std.debug.print("conversation {d}: erased, its file deleted\n", .{at});
            self.left[at] = false;
        }
        try self.cache.erase(at);
        conn.respond(200, "application/json", "{\"erased\":true}");
    }

    /// Ends a request in the error `e`, and the server with it where the GPU has failed too often. Not one that ends already:
    /// it may be saving its conversations.
    fn failed(self: *Server, conn: *http.Conn, a: std.mem.Allocator, e: anyerror) void {
        fail(conn, a, 500, null, switch (e) {
            error.NoRoomInMemory => no_room,
            error.NoDiskSpace => no_disk,
            else => @errorName(e),
        });
        if (!self.gpu_failures.count(e) or http.ends()) return;
        std.debug.print("the GPU failed in {d} requests in a row: the server ends (exit status {d})\n", .{ GpuFailures.most, GpuFailures.status });
        _ = std.c.close(conn.fd);
        // At once: what a normal exit runs may wait for the GPU.
        std.c._exit(GpuFailures.status);
    }

    /// Takes the engine for a request, once those before it are done, and gives it its number; false: its client hung
    /// up while it waited. Only a caller that was told true gives the engine back (`line.leave`).
    fn wait(self: *Server, conn: *http.Conn) bool {
        const from = os.nowNs();
        const mine = self.line.enter(conn);
        const waited = os.msSince(from) / 1000;
        if (!mine) {
            if (!http.ends()) std.debug.print("a request's client hung up while it waited, after {d:.1} s\n", .{waited});
            return false;
        }
        self.requests += 1;
        if (waited >= 1) std.debug.print("request {d}: waited {d:.1} s for the requests before it\n", .{ self.requests, waited });
        // The bench sends a short request ahead of each reply: a turn takes both.
        self.md.takeTurn(self.requests / 2);
        return true;
    }

    fn chatCompletions(self: *Server, conn: *http.Conn, a: std.mem.Allocator, body: []const u8) !void {
        const root = switch (try parseBody(a, body)) {
            .ok => |object| object,
            .bad => |text| return fail(conn, a, 400, null, text),
        };
        if (try mistyped(a, root, &chat_fields)) |text| return fail(conn, a, 400, null, text);
        const messages = field(root, "messages") orelse return fail(conn, a, 400, null, "`messages` is required");
        // What permalloy does not do is refused, not ignored: several choices, and output constrained to JSON.
        if ((number(field(root, "n")) orelse 1) != 1) return fail(conn, a, 400, null, "`n` must be 1: a request gets one reply");
        if (field(root, "response_format")) |format| {
            if (!std.mem.eql(u8, string(field(format, "type")) orelse "", "text")) return fail(conn, a, 400, null, "`response_format` may only be {\"type\":\"text\"}: there is no JSON mode and no JSON schema");
        }
        if (messages.array.items.len == 0) return fail(conn, a, 400, null, "`messages` must hold at least one message");
        const no_tools = std.mem.eql(u8, string(field(root, "tool_choice")) orelse "", "none");
        const one_call = !(boolean(field(root, "parallel_tool_calls")) orelse true);
        const listed: []const Value = if (field(root, "tools")) |t| t.array.items else &.{};
        for (listed, 0..) |tool, i| {
            const name = string(field(field(tool, "function") orelse tool, "name")) orelse "";
            if (name.len == 0) return fail(conn, a, 400, null, try std.fmt.allocPrint(a, "`tools[{d}]` must be a function tool with a name: {{\"type\":\"function\",\"function\":{{\"name\":...}}}}", .{i}));
        }
        const tools: []const Value = if (no_tools) &.{} else listed;
        const stream = boolean(field(root, "stream")) orelse false;
        const include_usage = boolean(field(field(root, "stream_options") orelse .null, "include_usage")) orelse false;
        const effort = effortOf(root);
        const limit = limitOf(number(field(root, "max_completion_tokens")) orelse number(field(root, "max_tokens")));
        const top_logprobs: ?usize = if (boolean(field(root, "logprobs")) orelse false)
            @intFromFloat(std.math.clamp(number(field(root, "top_logprobs")) orelse 0, 0, max_top_logprobs))
        else
            null;
        // `samplers` (llama-server's, not OpenAI's): /completion's sampler rules instead of permalloy's own.
        const chain = switch (try chainOf(a, root)) {
            .ok => |named| named,
            .bad => |text| return fail(conn, a, 400, null, text),
        };
        if (chain) |named| if (penaltyFault(root, named.penalties)) |text| return fail(conn, a, 400, null, text);
        var stops: std.ArrayList([]const u8) = .empty;
        if (field(root, "stop")) |s| switch (s) {
            .string => |one| try stops.append(a, one),
            .array => |many| for (many.items, 0..) |one, i| try stops.append(a, string(one) orelse
                return fail(conn, a, 400, null, try std.fmt.allocPrint(a, "`stop[{d}]` must be a string, not {s}", .{ i, typeOf(one) }))),
            else => unreachable, // `chat_fields`
        };

        var ids: std.ArrayList(u32) = .empty;
        var images: std.ArrayList(Value) = .empty;
        const renderer = chat.Renderer{ .gpa = a, .tok = self.tok, .out = &ids, .images = &images, .replies = if (self.replies) |*kept| kept else null };
        renderer.render(messages.array.items, tools, effort) catch |e| return switch (e) {
            error.BadMessage, error.UnsupportedContent, error.BadToolArguments => fail(conn, a, 400, null, try messageFault(a, self.tok, messages.array.items, e)),
            else => e,
        };
        // The reply's turn, for `replies`: from the `<think>` that ends the prompt on, with the `</think>` of level off.
        var before: chat.Prefix = .{};
        const opened: usize = if (effort == .off) 2 else 1;
        var made: std.ArrayList(u32) = .empty;
        const asked = if (self.replies != null) before.upTo(ids.items[0 .. ids.items.len - opened]) else 0;
        if (self.replies != null) try made.appendSlice(a, ids.items[ids.items.len - opened ..]);
        // Pictures as /completion takes them: at most `images_kept`, and a prompt that fits with the smallest.
        if (images.items.len > 0) {
            const s = self.sight() orelse return fail(conn, a, 400, null, no_tower);
            if (images.items.len > images_kept) return fail(conn, a, 400, null, too_many);
            const least = leastTokens(ids.items.len, images.items.len, s.least_rows);
            if (least >= s.ctx) return fail(conn, a, 400, "context_length_exceeded", try std.fmt.allocPrint(a, "the prompt is at least {d} tokens with its pictures, the context {d} (--ctx)", .{ least, s.ctx }));
        }

        // Before the wait for the engine: a prompt that has no room, pictures and all, is refused at once.
        const shown = self.look(a, images.items) catch |e| return if (refusal(e)) |text| fail(conn, a, 400, null, text) else e;
        const length = leastTokens(ids.items.len, shown.pictures.len, 0) + shown.rows;
        if (length >= self.md.ctx) {
            const text = try std.fmt.allocPrint(a, "the prompt is {d} tokens, the context {d} (--ctx)", .{ length, self.md.ctx });
            return fail(conn, a, 400, "context_length_exceeded", text);
        }

        if (!self.wait(conn)) return;
        defer self.line.leave();
        self.see(a, &ids, shown, conn) catch |e| return if (e == error.ClientGone) {} else if (refusal(e)) |text| fail(conn, a, 400, null, text) else e;
        var head: std.ArrayList(u8) = .empty;
        const created = os.unixTime();
        const id = replyId(created, self.requests);
        try head.print(a, "\"id\":\"chatcmpl-{x:0>8}\",\"created\":{d},\"model\":", .{ id, created });
        try http.jsonString(a, &head, self.model_name);
        var reply = Reply{ .a = a, .conn = if (stream) conn else null, .head = head.items, .call_id = id };
        if (stream) {
            conn.sseStart();
            try reply.chunk("\"role\":\"assistant\",\"content\":\"\"", null);
        }

        var run = try self.start(a, ids.items, .{
            .temperature = @floatCast(number(field(root, "temperature")) orelse self.temperature),
            .top_k = whole(number(field(root, "top_k")) orelse @as(f64, @floatFromInt(self.top_k)), std.math.maxInt(usize)),
            .top_p = @floatCast(number(field(root, "top_p")) orelse self.top_p),
            .min_p = if (chain != null) @floatCast(number(field(root, "min_p")) orelse 0) else 0,
            .order = if (chain) |named| named.order else &sample.default_order,
            .rng = .init(seedOf(root) orelse os.nowNs() % (1 << 52)),
        }, conn, slotOf(root), limit) orelse return;
        defer self.md.settled = null;
        errdefer run.slot.spoiled = true;
        if (chain) |named| {
            run.whole = true;
            run.penalty = penaltyOf(root, named.penalties, self.md.ctx);
            run.a = a;
        }
        run.logprobs = top_logprobs != null;
        var parser = try chat.Parser.init(a, self.tok, tools, stops.items, effort != .off);
        while (run.made < limit) {
            const token = try run.next() orelse break;
            try parser.feed(token);
            if (self.replies != null) try made.append(a, token);
            if (top_logprobs) |n| try self.logprob(a, &reply.logprobs, &run.cands, run.lse, run.pick, n);
            try reply.send(&parser);
            if (parser.stopped or (one_call and parser.calls.items.len > 0)) {
                run.ended = true;
                break;
            }
            if (conn.gone()) {
                try run.close();
                return run.log(http.leaver());
            }
        }
        try run.close();
        conn.flush();
        conn.discard();
        try parser.finish(run.ended);
        if (self.replies) |*kept| if (run.ended) try kept.keep(a, &parser, asked, made.items);
        const finish = if (!run.ended) "length" else if (parser.calls.items.len > 0) "tool_calls" else "stop";
        run.log(finish);

        const usage = try usageOf(a, ids.items.len, &run, parser.thought);
        var timings: std.ArrayList(u8) = .empty;
        try timingsOf(a, &timings, &run, os.msSince(run.clock));
        try reply.end(&parser, finish, usage, timings.items, include_usage);
        if (!stream) conn.respond(200, "application/json", reply.buf.items);
    }

    /// llama-server's `POST /completion` over token ids, as its clients drive it: `prompt` a list of ids, the reply
    /// one id a chunk (`"tokens":[id]`, `"content":""`), and a last chunk with `stop_type` and `timings`. A reply that
    /// ends on a stop token sends that token in a chunk of its own first, as llama-server does.
    fn completion(self: *Server, conn: *http.Conn, a: std.mem.Allocator, body: []const u8) !void {
        const root = switch (try parseBody(a, body)) {
            .ok => |object| object,
            .bad => |text| return fail(conn, a, 400, null, text),
        };
        if (try mistyped(a, root, &completion_fields)) |text| return fail(conn, a, 400, null, text);
        const vocab = self.md.hp.vocab;
        const listed = field(root, "prompt") orelse return fail(conn, a, 400, null, "`prompt` is required");
        if (listed != .array or listed.array.items.len == 0) return fail(conn, a, 400, null, "`prompt` must be a non-empty list of token ids: POST /tokenize gives a text's");
        const ids = try a.alloc(u32, listed.array.items.len);
        // An id at or past the vocabulary would read past the embedding; bit 31 marks an image's rows.
        for (listed.array.items, ids, 0..) |v, *id, i| {
            if (v != .integer or v.integer < 0 or v.integer >= vocab) {
                return fail(conn, a, 400, null, try std.fmt.allocPrint(a, "`prompt[{d}]` is not a token id below {d}", .{ i, vocab }));
            }
            id.* = @intCast(v.integer);
        }
        // What permalloy does not do is refused, not ignored.
        if (field(root, "json_schema") != null or nonEmpty(field(root, "grammar"))) return fail(conn, a, 400, null, "`json_schema` and `grammar` are not supported");
        if (nonEmpty(field(root, "stop"))) return fail(conn, a, 400, null, "`stop` words are not supported");
        if ((number(field(root, "n_probs")) orelse 0) > 0) return fail(conn, a, 400, null, "`n_probs` is not supported");
        const pictures = switch (try picturesOf(a, root, self.sight(), ids)) {
            .ok => |list| list,
            .bad => |text| return fail(conn, a, 400, null, text),
            .too_long => |least| return fail(conn, a, 400, "exceed_context_size_error", try std.fmt.allocPrint(a, "request (at least {d} tokens with its pictures) exceeds the available context size ({d} tokens), try increasing it", .{ least, self.md.ctx })),
        };
        const stream = boolean(field(root, "stream")) orelse false;
        const limit = limitOf(number(field(root, "n_predict")));

        // The sampler chain. Without `samplers`, llama-server's default one less what permalloy has not.
        const chain = switch (try chainOf(a, root)) {
            .ok => |named| named orelse Chain{ .order = &.{ .top_k, .top_p, .min_p, .temperature }, .penalties = true },
            .bad => |text| return fail(conn, a, 400, null, text),
        };
        var bias: std.ArrayList(Bias) = .empty;
        if (field(root, "logit_bias")) |list| {
            const bad = "`logit_bias` must be a list of [token id, bias or false]";
            if (list != .array) return fail(conn, a, 400, null, bad);
            for (list.array.items) |pair| {
                if (pair != .array or pair.array.items.len != 2) return fail(conn, a, 400, null, bad);
                const id_v = pair.array.items[0];
                if (id_v != .integer or id_v.integer < 0 or id_v.integer >= vocab) return fail(conn, a, 400, null, bad);
                const by: f32 = switch (pair.array.items[1]) {
                    .bool => |b| if (b) return fail(conn, a, 400, null, bad) else -std.math.inf(f32),
                    .integer => |x| @floatFromInt(x),
                    .float => |x| @floatCast(x),
                    else => return fail(conn, a, 400, null, bad),
                };
                // Past what a logit holds: below, it is a ban; above, no chance could be worked out.
                if (std.math.isPositiveInf(by)) return fail(conn, a, 400, null, bad);
                try bias.append(a, .{ .id = @intCast(id_v.integer), .by = by });
            }
        }
        if (penaltyFault(root, chain.penalties)) |text| return fail(conn, a, 400, null, text);
        const penalty = penaltyOf(root, chain.penalties, self.md.ctx);

        // The DRY rule (llama.cpp's `dry_multiplier`, `dry_base`, `dry_allowed_length`), read over a thought's own
        // text when `dry_open` and `dry_close` name the tokens that start and end one (`sample.Dry`).
        var dry = sample.Dry{
            .multiplier = @floatCast(number(field(root, "dry_multiplier")) orelse 0),
            .base = @floatCast(number(field(root, "dry_base")) orelse 1.75),
            .allowed = @max(1, whole(number(field(root, "dry_allowed_length")) orelse 2, self.md.ctx)),
        };
        inline for (.{ "dry_open", "dry_close" }, .{ &dry.open, &dry.close }) |name, to| if (field(root, name)) |v| {
            if (v != .integer or v.integer < 0 or v.integer >= vocab) return fail(conn, a, 400, null, "`" ++ name ++ "` must be a token id");
            to.* = @intCast(v.integer);
        };
        // PERMALLOY_DRY (bench): multiplier,base,allowed,open,close for the requests that set no `dry_multiplier`.
        if (field(root, "dry_multiplier") == null) if (model.knob("PERMALLOY_DRY")) |text| {
            var it = std.mem.splitScalar(u8, std.mem.span(text), ',');
            dry.multiplier = std.fmt.parseFloat(f32, it.next() orelse "0") catch 0;
            dry.base = std.fmt.parseFloat(f32, it.next() orelse "1.75") catch 1.75;
            dry.allowed = std.fmt.parseInt(usize, it.next() orelse "2", 10) catch 2;
            dry.open = std.fmt.parseInt(u32, it.next() orelse "", 10) catch null;
            dry.close = std.fmt.parseInt(u32, it.next() orelse "", 10) catch null;
        };

        // As in /v1/chat/completions: before the wait for the engine.
        const shown = self.look(a, pictures) catch |e| return if (refusal(e)) |text| fail(conn, a, 400, null, text) else e;
        const length = leastTokens(ids.len, shown.pictures.len, 0) + shown.rows;
        if (length >= self.md.ctx) {
            const text = try std.fmt.allocPrint(a, "request ({d} tokens) exceeds the available context size ({d} tokens), try increasing it", .{ length, self.md.ctx });
            return fail(conn, a, 400, "exceed_context_size_error", text);
        }

        if (!self.wait(conn)) return;
        defer self.line.leave();
        // Each picture's `<|image_pad|>` becomes its rows, as in /v1/chat/completions: the prompt's length, cached
        // part and `tokens_evaluated` count them.
        var prompt: []const u32 = ids;
        if (pictures.len > 0) {
            var seen: std.ArrayList(u32) = .fromOwnedSlice(ids);
            self.see(a, &seen, shown, conn) catch |e| return if (e == error.ClientGone) {} else if (refusal(e)) |text| fail(conn, a, 400, null, text) else e;
            prompt = seen.items;
        }
        if (stream) conn.sseStart();
        var run = try self.start(a, prompt, .{
            .temperature = @floatCast(number(field(root, "temperature")) orelse self.temperature),
            .top_k = whole(number(field(root, "top_k")) orelse @as(f64, @floatFromInt(self.top_k)), std.math.maxInt(usize)),
            .top_p = @floatCast(number(field(root, "top_p")) orelse self.top_p),
            .min_p = @floatCast(number(field(root, "min_p")) orelse 0),
            .order = chain.order,
            .rng = .init(seedOf(root) orelse os.nowNs() % (1 << 52)),
        }, conn, slotOf(root), limit) orelse return;
        defer self.md.settled = null;
        errdefer run.slot.spoiled = true;
        run.whole = true;
        run.bias = bias.items;
        run.penalty = penalty;
        run.dry = dry;
        run.a = a;
        if (model.bench) if (field(root, "force_tokens")) |list| if (list == .array) {
            const forced = try a.alloc(u32, list.array.items.len);
            for (list.array.items, forced) |v, *id| id.* = if (v == .integer and v.integer >= 0 and v.integer < vocab) @intCast(v.integer) else 0;
            run.forced = forced;
        };

        var made: std.ArrayList(u32) = .empty;
        var buf: std.ArrayList(u8) = .empty;
        while (run.made < limit) {
            const token = try run.next() orelse break;
            if (stream) {
                buf.clearRetainingCapacity();
                try buf.print(a, "{{\"tokens\":[{d}],\"content\":\"\",\"stop\":false}}", .{token});
                conn.event(buf.items);
            } else try made.append(a, token);
            if (conn.gone()) {
                try run.close();
                return run.log(http.leaver());
            }
        }
        try run.close();
        conn.flush();
        conn.discard();
        // The stop token goes out as llama-server sends it: a chunk of its own, then the last one.
        if (run.stop_token) |token| {
            if (stream) {
                buf.clearRetainingCapacity();
                try buf.print(a, "{{\"tokens\":[{d}],\"content\":\"\",\"stop\":false}}", .{token});
                conn.event(buf.items);
            } else try made.append(a, token);
        }
        run.log(if (run.stop_token != null) "stop" else "length");

        buf.clearRetainingCapacity();
        try buf.appendSlice(a, "{\"tokens\":[");
        for (made.items, 0..) |t, i| try buf.print(a, "{s}{d}", .{ if (i > 0) "," else "", t });
        try buf.print(a, "],\"content\":\"\",\"stop\":true,\"stop_type\":\"{s}\",\"tokens_evaluated\":{d},", .{
            if (run.stop_token != null) "eos" else "limit", prompt.len,
        });
        try timingsOf(a, &buf, &run, os.msSince(run.clock));
        try buf.append(a, '}');
        if (stream) conn.event(buf.items) else conn.respond(200, "application/json", buf.items);
    }

    /// llama-server's `POST /tokenize`: `content` as ids, control-token strings in it as their ids unless
    /// `parse_special` is false. Qwen4 adds no BOS, so `add_special` changes nothing.
    fn tokenize(self: *Server, conn: *http.Conn, a: std.mem.Allocator, body: []const u8) !void {
        const root = switch (try parseBody(a, body)) {
            .ok => |object| object,
            .bad => |text| return fail(conn, a, 400, null, text),
        };
        const content = string(field(root, "content")) orelse return fail(conn, a, 400, null, "`content` must be a string");
        if (try mistyped(a, root, &.{.{ "parse_special", .boolean }})) |text| return fail(conn, a, 400, null, text);
        var ids: std.ArrayList(u32) = .empty;
        try self.tok.encode(a, content, boolean(field(root, "parse_special")) orelse true, &ids);
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "{\"tokens\":[");
        for (ids.items, 0..) |t, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", t });
        try out.appendSlice(a, "]}");
        conn.respond(200, "application/json", out.items);
    }

    /// llama-server's `POST /detokenize`: `tokens`, a list of ids, as their text, control tokens written out. A client
    /// of `/completion`, which streams ids only, reads its reply with it.
    fn detokenize(self: *Server, conn: *http.Conn, a: std.mem.Allocator, body: []const u8) !void {
        const root = switch (try parseBody(a, body)) {
            .ok => |object| object,
            .bad => |text| return fail(conn, a, 400, null, text),
        };
        switch (try detokenized(a, root, self.tok.tokens)) {
            .ok => |out| conn.respond(200, "application/json", out),
            .bad => |text| fail(conn, a, 400, null, text),
        }
    }

    /// The pictures `images` are, in prompt order, as their message parts give them (a `data:` URL, or an object with
    /// one as `url`), and the rows they come to, from the sizes their files declare. No GPU and no engine lock: a
    /// request that cannot be served is refused before any of its pictures is embedded.
    fn look(self: *Server, a: std.mem.Allocator, images: []const Value) !Shown {
        if (images.len == 0) return .{ .pictures = &.{}, .rows = 0 };
        const tower = self.tower orelse return error.NoVisionTower;
        // The callers refuse more first; a request never needs more images at once than are kept.
        if (images.len > images_kept) return error.TooManyImages;
        const pictures = try a.alloc(Picture, images.len);
        var rows: usize = 0;
        for (images, pictures) |image, *p| {
            p.* = try picture(a, image);
            rows += try tower.rowsOf(p.bytes);
        }
        return .{ .pictures = pictures, .rows = rows };
    }

    /// Puts each picture's tokens where `ids` has its `<|image_pad|>`. A picture's rows are the tower's work once,
    /// while the model keeps them. error.ClientGone as `place` says.
    fn see(self: *Server, a: std.mem.Allocator, ids: *std.ArrayList(u32), shown: Shown, conn: *http.Conn) !void {
        const pictures = shown.pictures;
        if (pictures.len == 0) return;
        const tower = self.tower orelse return error.NoVisionTower;
        if (std.mem.countScalar(u32, ids.items, self.md.image_pad) != pictures.len) return error.BadImage;
        const rows = try a.alloc(usize, pictures.len);
        place(self.md.gpa, &self.md.images, pictures, rows, self.requests, tower, &self.cache, conn) catch |e| {
            if (e == error.ClientGone) std.debug.print("request {d}: {s} before its pictures were encoded\n", .{ self.requests, http.leaver() });
            return e;
        };
        const prompt = try a.dupe(u32, ids.items);
        ids.clearRetainingCapacity();
        var next: usize = 0;
        for (prompt) |id| {
            if (id != self.md.image_pad) {
                try ids.append(a, id);
                continue;
            }
            try ids.appendNTimes(a, pictures[next].id, rows[next]);
            next += 1;
        }
        // `look`'s callers have refused what does not fit, by the sizes the files declare; the pixels have the last word.
        if (ids.items.len >= self.md.ctx) return error.PromptTooLong;
    }

    /// Runs the prompt `ids` in the slot that holds the most of it, for a reply `sampler` picks the tokens of.
    /// Null: `conn`'s client left meanwhile.
    /// `want`: the slot the request names (`id_slot`), whatever it holds. `limit`: the reply's tokens at most.
    /// From here on `conn`'s events are held (in `a`) until the forward they came from is known to have gone well: the
    /// caller ends the reply with `Run.close`, then `conn.discard`.
    pub fn start(self: *Server, a: std.mem.Allocator, ids: []const u32, sampler: sample.Sampler, conn: ?*http.Conn, want: ?usize, limit: usize) !?Run {
        const clock = os.nowNs();
        self.md.faults.begin();
        try self.md.drain();
        try self.cache.mend();
        const slot = try self.cache.acquire(ids, want, limit);
        errdefer slot.spoiled = true;
        const cached = slot.st.ids.items.len;
        while (try slot.prefill(self.md, ids, self.cache.interval)) if (conn) |c| if (c.gone()) {
            try self.md.confirm();
            std.debug.print("request {d}: {s} while its prompt was read, {d} of {d} tokens in\n", .{ self.requests, http.leaver(), slot.st.ids.items.len, ids.len });
            return null;
        };
        if (conn) |c| {
            if (c.streaming) c.hold(a);
            self.md.settled = .{ .ctx = c, .tell = struct {
                fn flush(ctx: *anyopaque) void {
                    @as(*http.Conn, @ptrCast(@alignCast(ctx))).flush();
                }
            }.flush };
        }
        return .{
            .server = self,
            .slot = slot,
            .sampler = sampler,
            .prompt = ids.len,
            .cached = cached,
            .prefill_rate = rate(ids.len - cached, clock),
            .prompt_ms = os.msSince(clock),
            .clock = os.nowNs(),
        };
    }

    /// One token's entry of `logprobs.content`, comma-separated onto `out`: the pick, then the `n` likeliest.
    fn logprob(self: *Server, a: std.mem.Allocator, out: *std.ArrayList(u8), cands: []const model.Cand, lse: f32, pick: usize, n: usize) !void {
        if (out.items.len > 0) try out.append(a, ',');
        try out.append(a, '{');
        try self.tokenLogprob(a, out, cands[pick], lse);
        try out.appendSlice(a, ",\"top_logprobs\":[");
        for (cands[0..n], 0..) |c, i| {
            try out.appendSlice(a, if (i > 0) ",{" else "{");
            try self.tokenLogprob(a, out, c, lse);
            try out.append(a, '}');
        }
        try out.appendSlice(a, "]}");
    }

    fn tokenLogprob(self: *Server, a: std.mem.Allocator, out: *std.ArrayList(u8), c: model.Cand, lse: f32) !void {
        const text = self.tok.tokens[c.id];
        try out.appendSlice(a, "\"token\":");
        try http.jsonString(a, out, text);
        try out.print(a, ",\"logprob\":{d:.6},\"bytes\":[", .{c.logit - lse});
        for (text, 0..) |b, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", b });
        try out.append(a, ']');
    }
};

/// Requests that ended in an error of the GPU with none between them that went well. A GPU that fails again and again
/// does not come back within one process: whatever started the server can start it anew.
pub const GpuFailures = struct {
    in_a_row: std.atomic.Value(usize) = .init(0),

    pub const most = 5;
    /// EX_TEMPFAIL of sysexits.h; 1 and 2 are a failed start's and a wrong command line's.
    pub const status = 75;

    /// Whether the request that ended in `e` is one too many.
    fn count(f: *GpuFailures, e: anyerror) bool {
        if (e != error.GpuCommandFailed and e != error.GpuTimeout) return false;
        return f.in_a_row.fetchAdd(1, .monotonic) + 1 >= most;
    }

    fn wentWell(f: *GpuFailures) void {
        f.in_a_row.store(0, .monotonic);
    }
};

test "five requests in a row that the GPU failed end the server; one that went well, or another error, does not count" {
    var f: GpuFailures = .{};
    for (0..GpuFailures.most - 1) |_| try std.testing.expect(!f.count(error.GpuCommandFailed));
    try std.testing.expect(!f.count(error.OutOfMemory));
    f.wentWell();
    for (0..GpuFailures.most - 1) |i| try std.testing.expect(!f.count(if (i % 2 == 0) error.GpuTimeout else error.GpuCommandFailed));
    try std.testing.expect(!f.count(error.OutOfMemory));
    try std.testing.expect(f.count(error.GpuTimeout));
}

/// A reply in the making: its prompt has run, and `next` gives its tokens.
pub const Run = struct {
    server: *Server,
    slot: *state.Slot,
    sampler: sample.Sampler,
    /// The prompt's tokens, how many of them the slot already held, and the rate the others ran at.
    prompt: usize,
    cached: usize,
    prefill_rate: f64,
    prompt_ms: f64,
    /// When the prompt had run.
    clock: u64,
    /// Draft rows this reply verified (a token sampled at a row with a draft behind it), and of those, the ones whose
    /// token was the draft (a stop token included): `timings.draft_n` and `draft_n_accepted`.
    verified: usize = 0,
    accepted: usize = 0,
    /// Of the verified rows, those whose draft went on with a repeat of the text (`state.Slot.repeats`), and of
    /// those, the ones whose token was the draft: `timings.draft_repeat_n` and `draft_repeat_n_accepted`.
    repeats: usize = 0,
    repeats_came: usize = 0,
    /// PERMALLOY_TIMING: the verified draft rows and those that came, by the phase of the reply the token was in: the
    /// thought, the text, a tool call (`Phase`). The phase the next token is in, once the prompt was read for it.
    by_phase: [3][2]usize = @splat(@splat(0)),
    phase: ?Phase = null,
    /// The reply's tokens so far; the last of them is run when the one after it is asked for.
    made: usize = 0,
    last: ?u32 = null,
    /// What the last token was picked from, which of them it is, and the log of the sum of every token's exponential.
    cands: [sample.max_cands]model.Cand = undefined,
    pick: usize = 0,
    lse: f32 = 0,
    /// The model ended the reply (or its caller did), and the stop token it ended it with.
    ended: bool = false,
    stop_token: ?u32 = null,
    /// `/completion`'s logit changes before the candidates are read (`Adjusting`), and whether a top-p before any cut
    /// takes its share of the whole vocabulary's mass (llama.cpp's), not of the candidates'.
    bias: []const Bias = &.{},
    penalty: Penalty = .{},
    /// The reply reports log-probabilities.
    logprobs: bool = false,
    /// `/completion`'s DRY rule (`dry_multiplier` and the fields with it): off unless the request sets it.
    dry: sample.Dry = .{},
    adjusting: Adjusting = .{},
    whole: bool = false,
    a: ?std.mem.Allocator = null,
    /// Bench (`force_tokens` of a /completion body): the reply's tokens, taken in place of the sampler's picks, so that
    /// two builds can be compared on the same text. Past its end the sampler picks again.
    forced: ?[]const u32 = null,

    /// Whether the reply reads logits beyond the best ones: to report log-probabilities, because its sampler has no top-k,
    /// or to adjust them. Bans are no such adjustment: the two-stage head leaves them out before it lists the best
    /// (`model.Model.ban`). Nor is a slight penalty (`sample.Penalty.slight`).
    fn readsAll(r: *const Run) bool {
        if (r.logprobs or r.dry.multiplier > 0 or r.bias.len > model.max_banned) return true;
        for (r.bias) |b| if (!std.math.isNegativeInf(b.by)) return true;
        if (r.penalty.active() and !r.penalty.slight()) return true;
        if (r.sampler.temperature <= 0) return false;
        // A top-k that no stage applies cuts nothing. One behind a top-p still leaves its tokens at most.
        return std.mem.findScalar(sample.Stage, r.sampler.order, .top_k) == null or r.sampler.top_k == 0 or r.sampler.top_k > sample.max_cands;
    }

    /// The reply's next token: null once the model ends it (`ended`) or the context is full.
    pub fn next(r: *Run) !?u32 {
        const md = r.server.md;
        const tm = &model.clock;
        const t0 = os.nowNs();
        // The slot draws its drafts with this request's sampler, its bias and penalties included.
        r.sampler.bias = r.bias;
        r.sampler.penalty = r.penalty;
        r.slot.sampler = &r.sampler;
        r.slot.whole_head = r.readsAll();
        if (model.bench) if (md.trial) |*t| {
            t.like = &r.sampler;
        };
        // No forward runs now: the prompt's is over, and the reply's first is yet to come.
        if (r.made == 0) md.ban(r.bias);
        if (r.last) |token| try r.slot.next(md, token);
        const t1 = os.nowNs();
        r.last = null;
        if (r.slot.st.ids.items.len >= md.ctx) return null;
        const changes = try r.adjusting.run(r.a, md.logitsRow(r.slot.logitRow()), r.slot.st.ids.items, r.penalty, r.bias, r.dry);
        for (changes) |c| if (c.new > c.old) md.raised(r.slot.logitRow(), c.id);
        r.lse = md.top(r.slot.logitRow(), &r.cands);
        // `top` takes the row's mass from the GPU's chunk sums: with what the changes took off or put on.
        // What little a ban of nearly all of it leaves is lost in the rounding of the sum, as is all of it under a
        // logit raised far above it: added up anew.
        if (changes.len > 0) {
            const left = 1 + rescaled(changes, r.lse);
            r.lse = if (left > 0.01 and left < 100) r.lse + @as(f32, @floatCast(@log(left))) else md.mass(r.slot.logitRow());
        }
        // A NaN in the row: any token drawn from it would be noise, and so would every one after it.
        if (!std.math.isFinite(r.lse)) return error.LogitsNotFinite;
        const t2 = os.nowNs();
        if (tm.on and r.slot.chunked) {
            const w = &tm.wide[model.WideStats.bucket(r.slot.wide_out)];
            w.top_ns += t2 - t1;
            w.tops += 1;
        }
        // A row with a draft behind it: speculative sampling (the draft's chances against the row's).
        r.sampler.bends = r.slot.row < r.slot.drafted and !(r.slot.copying and md.copy_rows) and sample.bendsAt(r.slot.repeats[r.slot.row]);
        r.sampler.said = r.slot.st.ids.items;
        r.pick = if (r.slot.row < r.slot.drafted and md.speculative)
            r.sampler.speculateAt(&r.cands, if (r.whole) r.lse else null, r.slot.drafts[r.slot.row], &r.slot.proposals[r.slot.row], if (r.slot.copying and md.copy_rows) 1 else sample.share(r.slot.repeats[r.slot.row]))
        else
            r.sampler.pick(&r.cands, if (r.whole) r.lse else null);
        if (tm.on) {
            const t3 = os.nowNs();
            tm.step_ns += t1 - t0;
            tm.top_ns += t2 - t1;
            tm.tops += 1;
            tm.pick_ns += t3 - t2;
            tm.next_ns += t3 - t0;
            tm.tokens += 1;
        }
        if (model.bench) {
            if (r.forced) |f| if (r.made < f.len) {
                // The forced token: among the candidates, or in the last one's place with its own logit.
                const want = f[r.made];
                r.pick = for (r.cands, 0..) |c, i| {
                    if (c.id == want) break i;
                } else last: {
                    r.cands[r.cands.len - 1] = .{ .id = want, .logit = md.logitsRow(r.slot.logitRow())[want] };
                    break :last r.cands.len - 1;
                };
            };
            if (md.cand_log) r.candLog();
        }
        const token = r.cands[r.pick].id;
        if (tm.on) {
            // The first time, the prompt says: one that ends in an open thought starts the reply in it.
            const phase = r.phase orelse phaseOf(r.slot.st.ids.items, r.server.marks) orelse .text;
            if (r.slot.row < r.slot.drafted) {
                r.by_phase[@backingInt(phase)][0] += 1;
                r.by_phase[@backingInt(phase)][1] += @intFromBool(token == r.slot.drafts[r.slot.row]);
            }
            r.phase = phaseOf(&.{token}, r.server.marks) orelse phase;
        }
        if (r.slot.row < r.slot.drafted) {
            r.verified += 1;
            r.accepted += @intFromBool(token == r.slot.drafts[r.slot.row]);
            if (r.slot.repeats[r.slot.row] != 0) {
                r.repeats += 1;
                r.repeats_came += @intFromBool(token == r.slot.drafts[r.slot.row]);
            }
        }
        if (model.bench and md.pq_log and r.slot.row < r.slot.drafted and md.speculative) r.pqLog(token);
        r.ended = token == r.server.eos[0] or token == r.server.eos[1];
        if (r.ended) {
            r.stop_token = token;
            return null;
        }
        r.last = token;
        r.made += 1;
        return token;
    }

    /// The reply is over: waits until every forward it ran is known to have gone well, or raises the error. Only then
    /// may the tokens still held go out, and the next request run on this slot.
    pub fn close(r: *Run) !void {
        try r.server.md.confirm();
        r.server.gpu_failures.wentWell();
    }

    /// PERMALLOY_CANDLOG (bench): the token just picked, a line: `cand <request> <place in the reply> <row> <draft behind it
    /// 0/1> <picked id> <log-sum-exp> <id:logit of the 32 best, best first>`, the logits as the sampler saw them.
    fn candLog(r: *Run) void {
        var buf: [1024]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        for (r.cands[0..32]) |c| w.print(" {d}:{d:.4}", .{ c.id, c.logit }) catch break;
        std.debug.print("cand {d} {d} {d} {d} {d} {d:.4}{s}\n", .{
            r.server.requests, r.made, r.slot.row, @intFromBool(r.slot.row < r.slot.drafted), r.cands[r.pick].id, r.lse, w.buffered(),
        });
    }

    /// PERMALLOY_PQLOG (bench): the row just verified, a line: `pq <copied 0/1> <p(draft)> <q(draft)> <sum min(p, q)>
    /// <stood 0/1> <the repeat the draft goes on with, in tokens>`, p the row's distribution as `speculate` used it, q
    /// the draft's. Over many rows the share that stood must match the mean of sum min(p, q) under the exact rule.
    fn pqLog(r: *Run, token: u32) void {
        const row = r.slot.row;
        const draft = r.slot.drafts[row];
        const q = &r.slot.proposals[row];
        var p: [sample.max_cands]f32 = undefined;
        const n = r.sampler.dist(&r.cands, if (r.whole) r.lse else null, &p);
        var px: f32 = 0;
        var overlap: f64 = 0;
        for (r.cands[0..n], p[0..n]) |c, w| {
            if (c.id == draft) px = w;
            overlap += @min(w, q.of(c.id));
        }
        std.debug.print("pq {d} {e} {e} {e} {d} {d}\n", .{ @intFromBool(r.slot.copying), px, q.of(draft), overlap, @intFromBool(token == draft), r.slot.repeats[row] });
        // Both distributions whole, for what another acceptance rule would do: `pqd <row> <draft> p <id:chance ...> q <id:chance ...>`.
        var buf: [4096]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        w.print("pqd {d} {d} p", .{ row, draft }) catch {};
        for (r.cands[0..n], p[0..n]) |c, v| w.print(" {d}:{d:.5}", .{ c.id, v }) catch break;
        w.writeAll(" q") catch {};
        for (q.ids[0..q.n], q.p[0..q.n]) |id, v| w.print(" {d}:{d:.5}", .{ id, v }) catch break;
        std.debug.print("{s}\n", .{w.buffered()});
    }

    /// Tokens a second the reply has come at.
    pub fn speed(r: *const Run) f64 {
        return rate(r.made, r.clock);
    }

    /// A line to stderr: what ran, and how fast.
    /// The request's line in the log; `end`: what ended the reply.
    pub fn log(r: *const Run, end: []const u8) void {
        std.debug.print("request {d}: {d} prompt tokens ({d} cached) at {d:.0} tok/s, {d} generated at {d:.1} tok/s, {d} of {d} drafts came ({d} of {d} that repeat the text), {d:.1} s in all, ended by: {s}\n", .{
            r.server.requests, r.prompt, r.cached, r.prefill_rate, r.made, r.speed(), r.accepted, r.verified, r.repeats_came, r.repeats, (r.prompt_ms + os.msSince(r.clock)) / 1000, end,
        });
        if (model.clock.on) {
            const b = r.by_phase;
            std.debug.print("timing drafts by phase: thought {d} of {d}, text {d} of {d}, tool call {d} of {d}\n", .{ b[0][1], b[0][0], b[1][1], b[1][0], b[2][1], b[2][0] });
        }
        r.server.md.report();
        r.server.md.timingReport();
    }
};

/// The phase of a reply (`Run.by_phase`).
pub const Phase = enum(u2) { thought, text, call };

/// The phase after `ids` by the last of `marks` (`Server.marks`: `<think>`, `</think>`, `<tool_call>`,
/// `</tool_call>`) among them; null: none of them.
fn phaseOf(ids: []const u32, marks: [4]u32) ?Phase {
    var i = ids.len;
    while (i > 0) {
        i -= 1;
        const t = ids[i];
        if (t == marks[0]) return .thought;
        if (t == marks[1] or t == marks[3]) return .text;
        if (t == marks[2]) return .call;
    }
    return null;
}

test "a reply reads every logit for a bias that is no ban, penalties, log-probabilities or a sampler without top-k" {
    var r: Run = undefined;
    r.logprobs = false;
    r.bias = &.{};
    r.penalty = .{};
    r.dry = .{};
    r.sampler = .{ .temperature = 1, .top_k = 20, .top_p = 0.95, .rng = .init(0), .order = &sample.default_order };
    try std.testing.expect(!r.readsAll());
    // Penalties over no tokens do nothing.
    r.penalty.repeat = 1.1;
    try std.testing.expect(!r.readsAll());
    r.penalty.last_n = 64;
    try std.testing.expect(r.readsAll());
    // A slight penalty leaves the best ones among the listed; one that lifts a score, takes a share of it, takes more
    // than 2 or looks back over more ids may not.
    r.penalty = .{ .last_n = 20, .presence = 1.5 };
    try std.testing.expect(!r.readsAll());
    r.penalty = .{ .last_n = 1024, .presence = 1, .frequency = 1.0 / 1024.0 };
    try std.testing.expect(!r.readsAll());
    for ([_]Penalty{
        .{ .last_n = 20, .presence = 2.5 },
        .{ .last_n = 20, .presence = 1.5, .frequency = 0.1 },
        .{ .last_n = 20, .presence = -0.5 },
        .{ .last_n = 20, .frequency = -0.01 },
        .{ .last_n = 20, .repeat = 0.9 },
        .{ .last_n = 20, .repeat = 1.1, .presence = 1 },
        .{ .last_n = 1025, .presence = 1 },
    }) |p| {
        r.penalty = p;
        try std.testing.expect(r.readsAll());
        r.sampler.penalty = p;
        try std.testing.expect(r.sampler.forGpu() == null);
    }
    r.penalty = .{};
    // Bans are left out before the list is made; another bias may bring up an id that is not listed.
    r.bias = &.{ .{ .id = 3, .by = -std.math.inf(f32) }, .{ .id = 9, .by = -std.math.inf(f32) } };
    try std.testing.expect(!r.readsAll());
    r.bias = &.{ .{ .id = 3, .by = -std.math.inf(f32) }, .{ .id = 9, .by = 1 } };
    try std.testing.expect(r.readsAll());
    r.bias = &@as([model.max_banned + 1]Bias, @splat(.{ .id = 3, .by = -std.math.inf(f32) }));
    try std.testing.expect(r.readsAll());
    r.bias = &.{};
    r.dry.multiplier = 0.5;
    try std.testing.expect(r.readsAll());
    r.dry = .{};
    r.logprobs = true;
    try std.testing.expect(r.readsAll());
    r.logprobs = false;
    r.sampler.top_k = 0;
    try std.testing.expect(r.readsAll());
    // The value alone does not cut: a chain has to have the stage, at any place.
    r.sampler.top_k = 20;
    r.sampler.order = &.{ .top_p, .temperature };
    try std.testing.expect(r.readsAll());
    r.sampler.order = &.{ .top_p, .top_k, .temperature };
    try std.testing.expect(!r.readsAll());
    // The best token alone.
    r.sampler.temperature = 0;
    try std.testing.expect(!r.readsAll());
}

test "a reply's phase is the last thought or tool-call mark's" {
    const marks = [4]u32{ 10, 11, 12, 13 };
    try std.testing.expectEqual(@as(?Phase, null), phaseOf(&.{ 1, 2, 3 }, marks));
    try std.testing.expectEqual(@as(?Phase, .thought), phaseOf(&.{ 1, 10, 3 }, marks));
    try std.testing.expectEqual(@as(?Phase, .text), phaseOf(&.{ 10, 3, 11, 4 }, marks));
    try std.testing.expectEqual(@as(?Phase, .call), phaseOf(&.{ 10, 11, 12, 5, 6 }, marks));
    try std.testing.expectEqual(@as(?Phase, .text), phaseOf(&.{ 12, 5, 13 }, marks));
}

/// A logit `/completion` adds to (false in a request: never sampled).
pub const Bias = sample.Bias;

pub const Penalty = sample.Penalty;

const Change = struct { id: u32, old: f32, new: f32 };

/// The logit biases, llama.cpp's penalties and the DRY rule, applied to one row after another of a reply. What it needs
/// for that is kept from row to row: a request's memory is freed at its end only.
const Adjusting = struct {
    changes: std.ArrayList(Change) = .empty,
    /// How often the penalties' window holds each id: all 0 between two rows. Empty until a penalty runs.
    counts: []u32 = &.{},

    /// Applies them to the next token's `logits` after `ids`, a slot's tokens (the prompt's included, as llama-server
    /// feeds its sampler the prompt's text) with any pictures' ids among them: the DRY rule, the penalties over the last
    /// `p.last_n` text tokens (a picture's ids are no token and index no logit), then `bias`. The changes, in memory of
    /// `a_` that the next call takes again.
    fn run(self: *Adjusting, a_: ?std.mem.Allocator, logits: []f32, ids: []const u32, p: Penalty, bias: []const Bias, dry: sample.Dry) ![]const Change {
        self.changes.clearRetainingCapacity();
        if (bias.len == 0 and !p.active() and dry.multiplier <= 0) return &.{};
        const a = a_.?;
        // The DRY rule (`sample.Dry`): the tokens that go on with a long repeat of the thought's own text.
        var hits: [64]sample.Dry.Hit = undefined;
        for (hits[0..dry.hits(ids, &hits)]) |h| {
            const old = logits[h.id];
            logits[h.id] = old - h.by;
            try self.changes.append(a, .{ .id = h.id, .old = old, .new = logits[h.id] });
        }
        if (p.active()) {
            if (self.counts.len == 0) {
                self.counts = try a.alloc(u32, logits.len);
                @memset(self.counts, 0);
            }
            const from = self.changes.items.len;
            for (ids[sample.textTail(ids, p.last_n).at..]) |id| {
                if (model.isImage(id)) continue;
                if (self.counts[id] == 0) try self.changes.append(a, .{ .id = id, .old = logits[id], .new = undefined });
                self.counts[id] += 1;
            }
            for (self.changes.items[from..]) |*c| {
                c.new = p.on(c.old, self.counts[c.id]);
                logits[c.id] = c.new;
                self.counts[c.id] = 0;
            }
        }
        for (bias) |b| {
            const old = logits[b.id];
            logits[b.id] = old + b.by;
            try self.changes.append(a, .{ .id = b.id, .old = old, .new = logits[b.id] });
        }
        return self.changes.items;
    }
};

/// The share of a row's mass that `changes` add (negative: take off), for a row whose log-sum-exp was `lse`.
fn rescaled(changes: []const Change, lse: f32) f64 {
    var d: f64 = 0;
    for (changes) |c| d += @exp(@as(f64, c.new - lse)) - @exp(@as(f64, c.old - lse));
    return d;
}

/// What the ids of a reply and of its calls are made of: no two replies share it, also not across a restart of the
/// server, which starts `request` again. A client may keep one conversation's calls by their ids over both.
fn replyId(created: i64, request: u64) u64 {
    return @as(u64, @intCast(created)) << 20 | request % (1 << 20);
}

test "a reply's id is another one for the next request, and for the same request after a restart" {
    const id = replyId(1_766_000_000, 3);
    try std.testing.expect(id != replyId(1_766_000_000, 4));
    try std.testing.expect(id != replyId(1_766_000_009, 3));
}

/// The `"usage":{...}` member of a chat reply whose prompt was `prompt` tokens and whose thought took `thought` of the
/// reply's. The draft counters of `/completion`'s `timings` (`draft_n`, `draft_n_accepted`, `draft_repeat_n`,
/// `draft_repeat_n_accepted`) come too, as `usage` members, when the reply verified a draft.
fn usageOf(a: std.mem.Allocator, prompt: usize, run: *const Run, thought: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}", .{
        prompt, run.made, prompt + run.made, run.cached, thought,
    });
    if (run.verified > 0) try out.print(a, ",\"draft_n\":{d},\"draft_n_accepted\":{d},\"draft_repeat_n\":{d},\"draft_repeat_n_accepted\":{d}", .{ run.verified, run.accepted, run.repeats, run.repeats_came });
    try out.append(a, '}');
    return out.items;
}

/// llama-server's `"timings":{...}` member of a reply, `predicted_ms` after its prompt had run: the same on
/// `/completion` and `/v1/chat/completions`. `predicted_n` counts the stop token that ended the reply, if one did.
/// draft_n: draft rows this reply verified (a token was sampled at a row with a draft behind it);
/// draft_n_accepted: those whose token was the draft, a stop token included. Rows drafted but never reached
/// (after a rejection, or when the reply ended) count in neither.
fn timingsOf(a: std.mem.Allocator, out: *std.ArrayList(u8), run: *const Run, predicted_ms: f64) !void {
    const predicted = run.made + @intFromBool(run.stop_token != null);
    try out.print(a, "\"timings\":{{\"cache_n\":{d},\"prompt_n\":{d},\"prompt_ms\":{d:.3},\"prompt_per_second\":{d:.3},\"predicted_n\":{d},\"predicted_ms\":{d:.3},\"predicted_per_second\":{d:.3}", .{
        run.cached,                                                           run.prompt - run.cached, run.prompt_ms,
        run.prefill_rate,                                                     predicted,               predicted_ms,
        @as(f64, @floatFromInt(predicted)) * 1000 / @max(predicted_ms, 1e-3),
    });
    if (run.verified > 0) try out.print(a, ",\"draft_n\":{d},\"draft_n_accepted\":{d},\"draft_repeat_n\":{d},\"draft_repeat_n_accepted\":{d}", .{ run.verified, run.accepted, run.repeats, run.repeats_came });
    try out.append(a, '}');
}

/// A sampler chain that a request names in `samplers`: its stages in order, and whether `penalties` came first.
const Chain = struct { order: []const sample.Stage, penalties: bool };

/// The request's `samplers` as llama-server reads them: null when it sends none. Penalties change logits before
/// any cut and any temperature only when they come first, so `penalties` is taken only there.
fn chainOf(a: std.mem.Allocator, root: Value) !union(enum) { ok: ?Chain, bad: []const u8 } {
    const names = field(root, "samplers") orelse return .{ .ok = null };
    const bad = "`samplers` must be a list of names";
    if (names != .array) return .{ .bad = bad };
    var order: std.ArrayList(sample.Stage) = .empty;
    var penalties = false;
    for (names.array.items, 0..) |name_v, i| {
        const name = string(name_v) orelse return .{ .bad = bad };
        if (std.mem.eql(u8, name, "penalties") and i == 0) {
            penalties = true;
            continue;
        }
        const stage = std.meta.stringToEnum(sample.Stage, name) orelse
            return .{ .bad = try std.fmt.allocPrint(a, "`samplers[{d}]` is not supported here (supported: penalties first, then top_k, top_p, min_p, temperature)", .{i}) };
        try order.append(a, stage);
    }
    return .{ .ok = .{ .order = order.items, .penalties = penalties } };
}

/// llama-server's repetition penalties from the request, none unless `on` (`penalties` in the chain).
fn penaltyOf(root: Value, on: bool, ctx: usize) Penalty {
    const last_n = number(field(root, "repeat_last_n")) orelse 64;
    return .{
        .last_n = if (!on) 0 else if (last_n < 0) ctx else whole(last_n, ctx),
        .repeat = @floatCast(number(field(root, "repeat_penalty")) orelse 1),
        .frequency = @floatCast(number(field(root, "frequency_penalty")) orelse 0),
        .presence = @floatCast(number(field(root, "presence_penalty")) orelse 0),
    };
}

/// Why the penalties a request asks for, where its chain runs them (`on`), cannot be: a repeat penalty divides.
fn penaltyFault(root: Value, on: bool) ?[]const u8 {
    return if (on and (number(field(root, "repeat_penalty")) orelse 1) <= 0) "`repeat_penalty` must be above 0 (1: no penalty)" else null;
}

/// What a field of a request must be.
const Kind = enum { boolean, number, whole, string, list, object, stop, choice };
const Typed = struct { []const u8, Kind };

/// The fields the endpoints read, `/v1/chat/completions` and `/completion`, but for the ones whose own check says more.
const chat_fields = [_]Typed{
    .{ "messages", .list },               .{ "stream", .boolean },          .{ "stream_options", .object },
    .{ "max_completion_tokens", .whole }, .{ "max_tokens", .whole },        .{ "stop", .stop },
    .{ "tools", .list },                  .{ "tool_choice", .choice },      .{ "parallel_tool_calls", .boolean },
    .{ "reasoning_effort", .string },     .{ "enable_thinking", .boolean }, .{ "chat_template_kwargs", .object },
    .{ "logprobs", .boolean },            .{ "top_logprobs", .whole },      .{ "n", .whole },
    .{ "response_format", .object },
} ++ sampling_fields;
const completion_fields = [_]Typed{
    .{ "stream", .boolean },        .{ "n_predict", .whole }, .{ "n_probs", .whole },
    .{ "dry_multiplier", .number }, .{ "dry_base", .number }, .{ "dry_allowed_length", .whole },
} ++ sampling_fields;
const sampling_fields = [_]Typed{
    .{ "temperature", .number },      .{ "top_k", .whole },           .{ "top_p", .number },
    .{ "min_p", .number },            .{ "seed", .whole },            .{ "id_slot", .whole },
    .{ "repeat_last_n", .whole },     .{ "repeat_penalty", .number }, .{ "frequency_penalty", .number },
    .{ "presence_penalty", .number },
};

/// Why a field of `root` cannot be read, null when all can: a value of another type is refused, as passing over a
/// `"max_tokens":"100"` would run a reply without a limit. The two fields inside another object that are read are
/// checked with it.
fn mistyped(a: std.mem.Allocator, root: Value, fields: []const Typed) !?[]const u8 {
    for (fields) |f| {
        const v = field(root, f[0]) orelse continue;
        const fits, const wants = switch (f[1]) {
            .boolean => .{ v == .bool, "true or false" },
            .number => .{ number(v) != null, "a number" },
            .whole => .{ if (number(v)) |x| x == @trunc(x) else false, "a whole number" },
            .string => .{ v == .string, "a string" },
            .list => .{ v == .array, "a list" },
            .object => .{ v == .object, "an object" },
            .stop => .{ v == .string or v == .array, "a string or a list of strings" },
            .choice => .{ v == .string or v == .object, "a string or an object" },
        };
        if (!fits) return try std.fmt.allocPrint(a, "`{s}` must be {s}, not {s}", .{ f[0], wants, typeOf(v) });
        if (f[1] == .number and @abs(number(v).?) > std.math.floatMax(f32)) return try std.fmt.allocPrint(a, "`{s}` is too large a number", .{f[0]});
        for ([_][2][]const u8{ .{ "stream_options", "include_usage" }, .{ "chat_template_kwargs", "enable_thinking" } }) |in| {
            if (!std.mem.eql(u8, f[0], in[0])) continue;
            const inner = field(v, in[1]) orelse continue;
            if (inner != .bool) return try std.fmt.allocPrint(a, "`{s}.{s}` must be true or false, not {s}", .{ in[0], in[1], typeOf(inner) });
        }
    }
    return null;
}

/// What a JSON value is, for an error's text.
fn typeOf(v: Value) []const u8 {
    return switch (v) {
        .null => "null",
        .bool => "a boolean",
        .integer, .number_string => "a number",
        .float => |x| if (x == @trunc(x)) "a number" else "a fraction",
        .string => "a string",
        .array => "a list",
        .object => "an object",
    };
}

/// The text for the error `e` that the messages could not be rendered for: it names the message, found by rendering
/// each alone.
fn messageFault(a: std.mem.Allocator, tok: *const Tokenizer, messages: []const Value, e: anyerror) ![]const u8 {
    var ids: std.ArrayList(u32) = .empty;
    var images: std.ArrayList(Value) = .empty;
    const alone = chat.Renderer{ .gpa = a, .tok = tok, .out = &ids, .images = &images };
    const at = for (messages, 0..) |_, i| {
        ids.clearRetainingCapacity();
        alone.render(messages[i..][0..1], &.{}, .high) catch |own| {
            if (own == e) break try std.fmt.allocPrint(a, "messages[{d}]", .{i});
        };
    } else "messages";
    return switch (e) {
        error.BadMessage => std.fmt.allocPrint(a, "`{s}.role` must be `system`, `developer`, `user`, `assistant` or `tool`", .{at}),
        error.UnsupportedContent => std.fmt.allocPrint(a, "`{s}.content` must be a string, null or a list of `text`, `image_url` or `image` parts, each with the member its type names", .{at}),
        else => std.fmt.allocPrint(a, "`{s}.tool_calls`: a call's `arguments` must be a JSON object, or a string that holds one, nested at most {d} levels deep", .{ at, chat.max_nesting }),
    };
}

/// A JSON value that asks for something: not absent, not an empty string or list.
fn nonEmpty(v: ?Value) bool {
    return switch (v orelse return false) {
        .string => |s| s.len > 0,
        .array => |x| x.items.len > 0,
        .object => |o| o.count() > 0,
        else => true,
    };
}

/// A reply on its way out: as chunks while it is generated (`conn` set), or as one body at the end.
const Reply = struct {
    a: std.mem.Allocator,
    conn: ?*http.Conn,
    /// `"id":..,"created":..,"model":..`: what every chunk and the body start with.
    head: []const u8,
    call_id: u64,
    /// `logprobs.content` entries not sent yet (all of them, without a stream).
    logprobs: std.ArrayList(u8) = .empty,
    /// How much of the parser's output is sent.
    reasoning: usize = 0,
    content: usize = 0,
    calls: usize = 0,
    buf: std.ArrayList(u8) = .empty,

    /// A chunk whose delta object holds `delta`, with the pending logprobs. `finish`: the choice's last.
    fn chunk(r: *Reply, delta: []const u8, finish: ?[]const u8) !void {
        return r.chunkWith(delta, finish, null);
    }

    /// `chunk`, with `extra` (`"name":value` members) after the choices: the last chunk's `timings`.
    fn chunkWith(r: *Reply, delta: []const u8, finish: ?[]const u8, extra: ?[]const u8) !void {
        r.buf.clearRetainingCapacity();
        try r.buf.print(r.a, "{{{s},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{{s}}}", .{ r.head, delta });
        if (r.logprobs.items.len > 0) try r.buf.print(r.a, ",\"logprobs\":{{\"content\":[{s}]}}", .{r.logprobs.items});
        r.logprobs.clearRetainingCapacity();
        if (finish) |f| try r.buf.print(r.a, ",\"finish_reason\":\"{s}\"}}]", .{f}) else try r.buf.appendSlice(r.a, ",\"finish_reason\":null}]");
        if (extra) |e| try r.buf.print(r.a, ",{s}", .{e});
        try r.buf.append(r.a, '}');
        r.conn.?.event(r.buf.items);
    }

    /// Streams what the parser has that is new.
    fn send(r: *Reply, p: *const chat.Parser) !void {
        if (r.conn == null) return;
        var delta: std.ArrayList(u8) = .empty;
        if (p.reasoning.items.len > r.reasoning) {
            try delta.appendSlice(r.a, "\"reasoning_content\":");
            try http.jsonString(r.a, &delta, p.reasoning.items[r.reasoning..]);
            r.reasoning = p.reasoning.items.len;
            try r.chunk(delta.items, null);
        }
        if (p.content.items.len > r.content) {
            delta.clearRetainingCapacity();
            try delta.appendSlice(r.a, "\"content\":");
            try http.jsonString(r.a, &delta, p.content.items[r.content..]);
            r.content = p.content.items.len;
            try r.chunk(delta.items, null);
        }
        while (r.calls < p.calls.items.len) : (r.calls += 1) {
            delta.clearRetainingCapacity();
            try delta.appendSlice(r.a, "\"tool_calls\":[");
            try r.call(&delta, p.calls.items[r.calls], r.calls, true);
            try delta.append(r.a, ']');
            try r.chunk(delta.items, null);
        }
    }

    fn call(r: *Reply, out: *std.ArrayList(u8), c: chat.Call, index: usize, indexed: bool) !void {
        try out.append(r.a, '{');
        if (indexed) try out.print(r.a, "\"index\":{d},", .{index});
        try out.print(r.a, "\"id\":\"call_{x:0>8}{d}\",\"type\":\"function\",\"function\":{{\"name\":", .{ r.call_id, index });
        try http.jsonString(r.a, out, c.name);
        try out.appendSlice(r.a, ",\"arguments\":");
        try http.jsonString(r.a, out, c.arguments);
        try out.appendSlice(r.a, "}}");
    }

    /// The reply's end: the last chunks of a stream, or the whole body into `buf`.
    fn end(r: *Reply, p: *const chat.Parser, finish: []const u8, usage: []const u8, timings: []const u8, include_usage: bool) !void {
        if (r.conn) |conn| {
            try r.send(p);
            try r.chunkWith("", finish, timings);
            if (include_usage) {
                r.buf.clearRetainingCapacity();
                try r.buf.print(r.a, "{{{s},\"object\":\"chat.completion.chunk\",\"choices\":[],{s}}}", .{ r.head, usage });
                conn.event(r.buf.items);
            }
            return conn.event("[DONE]");
        }
        const out = &r.buf;
        try out.print(r.a, "{{{s},\"object\":\"chat.completion\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":", .{r.head});
        // As OpenAI: no content beside tool calls is null.
        if (p.content.items.len == 0 and p.calls.items.len > 0) try out.appendSlice(r.a, "null") else try http.jsonString(r.a, out, p.content.items);
        if (p.reasoning.items.len > 0) {
            try out.appendSlice(r.a, ",\"reasoning_content\":");
            try http.jsonString(r.a, out, p.reasoning.items);
        }
        if (p.calls.items.len > 0) {
            try out.appendSlice(r.a, ",\"tool_calls\":[");
            for (p.calls.items, 0..) |c, i| {
                if (i > 0) try out.append(r.a, ',');
                try r.call(out, c, i, false);
            }
            try out.append(r.a, ']');
        }
        try out.append(r.a, '}');
        if (r.logprobs.items.len > 0) try out.print(r.a, ",\"logprobs\":{{\"content\":[{s}]}}", .{r.logprobs.items});
        try out.print(r.a, ",\"finish_reason\":\"{s}\"}}],{s},{s}}}", .{ finish, usage, timings });
    }
};

/// OpenAI's `reasoning_effort` words (and the `enable_thinking` switch Qwen clients send) as Qwen4's four levels.
fn effortOf(root: Value) chat.Effort {
    const kwargs = field(root, "chat_template_kwargs") orelse .null;
    if (!(boolean(field(root, "enable_thinking")) orelse boolean(field(kwargs, "enable_thinking")) orelse true)) return .off;
    const word = string(field(root, "reasoning_effort")) orelse return .high;
    const levels = [_]struct { []const u8, chat.Effort }{
        .{ "off", .off },     .{ "none", .off },  .{ "minimal", .low }, .{ "low", .low },
        .{ "xhigh", .xhigh }, .{ "max", .xhigh },
    };
    for (levels) |l| if (std.mem.eql(u8, word, l[0])) return l[1];
    return .high;
}

/// A request's `id_slot` (llama-server's name for it): the slot to run in, 0 the first. None, or below 0: the
/// server picks (`Cache.acquire`).
fn slotOf(root: Value) ?usize {
    const n = number(field(root, "id_slot")) orelse return null;
    return if (n >= 0 and n < state.max_slots) @intFromFloat(n) else null;
}

/// A request's body as a JSON object, or why it is none, with the place. A key that comes twice counts as its last,
/// as in Python and JavaScript.
fn parseBody(a: std.mem.Allocator, body: []const u8) !union(enum) { ok: Value, bad: []const u8 } {
    if (std.mem.trim(u8, body, " \t\r\n").len == 0) return .{ .bad = "the request body is empty: send a JSON object" };
    var at: Place = .{};
    const root = parseJson(a, body, &at) catch |e| again: {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        if (try chat.mendSurrogates(a, body)) |mended| {
            if (parseJson(a, mended, &at)) |v| break :again v else |e2| if (e2 == error.OutOfMemory) return error.OutOfMemory;
        }
        return .{ .bad = try std.fmt.allocPrint(a, "request body is not valid JSON: line {d}, column {d} of its {d} bytes", .{ at.line, at.column, body.len }) };
    };
    return if (root == .object) .{ .ok = root } else .{ .bad = "request body must be a JSON object" };
}

fn parseJson(a: std.mem.Allocator, body: []const u8, at: *Place) !Value {
    var scanner = std.json.Scanner.initCompleteInput(a, body);
    var d: std.json.Diagnostics = .{};
    scanner.enableDiagnostics(&d);
    errdefer at.* = .{ .line = d.getLine(), .column = d.getColumn() };
    return std.json.parseFromTokenSourceLeaky(Value, a, &scanner, .{ .duplicate_field_behavior = .use_last });
}

/// Where a body stops being JSON, both from 1.
const Place = struct { line: u64 = 1, column: u64 = 1 };

test "a text cut inside an emoji is read with U+FFFD in place of the half, whole pairs untouched" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "\\ud83d\\ude00 ok \\ud83d", "\u{1F600} ok \u{FFFD}" }, // a high half at the end
        .{ "\\ude00 \\uDC80x", "\u{FFFD} \u{FFFD}x" }, // low halves alone, as Python writes a byte of a file name
        .{ "\\ud83d\\ud83d\\ude00", "\u{FFFD}\u{1F600}" }, // a half before a whole pair
        .{ "\\\\ud83d \\ud83d\\n", "\\ud83d \u{FFFD}\n" }, // an escaped backslash before a u is text
    };
    for (cases) |case| {
        const root = (try parseBody(a, try std.fmt.allocPrint(a, "{{\"t\":\"{s}\"}}", .{case[0]}))).ok;
        try std.testing.expectEqualStrings(case[1], string(field(root, "t")).?);
    }
    try std.testing.expect(try chat.mendSurrogates(a, "{\"t\":\"\\ud83d\\ude00 \\\\ud83d\"}") == null);
}

test "a body that is no JSON object is refused with the place; a key that comes twice counts as its last" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("request body is not valid JSON: line 2, column 7 of its 10 bytes", (try parseBody(a, "{\n \"a\": x}")).bad);
    try std.testing.expectEqualStrings("the request body is empty: send a JSON object", (try parseBody(a, " \r\n")).bad);
    for ([_][]const u8{ "{", "{\"a\":1}}", "{\"a\":NaN}", "{\"a\":\"\xff\"}", "{\"a\":\"\\ud83d\",}", "{\"a\":\"\\u12\"}" }) |body|
        try std.testing.expect(std.mem.startsWith(u8, (try parseBody(a, body)).bad, "request body is not valid JSON: line 1, column "));
    try std.testing.expectEqual(@as(f64, 2), number(field((try parseBody(a, "{\"n\":1,\"n\":2}")).ok, "n")).?);
}

pub fn field(v: Value, key: []const u8) ?Value {
    const x = if (v == .object) v.object.get(key) orelse return null else return null;
    return if (x == .null) null else x;
}

pub fn string(v: ?Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn boolean(v: ?Value) ?bool {
    const x = v orelse return null;
    return if (x == .bool) x.bool else null;
}

/// The most tokens a reply may have. None asked for, or below 0 as llama-server's clients say it: no limit.
fn limitOf(asked: ?f64) usize {
    const n = asked orelse return std.math.maxInt(usize);
    return if (n < 0) std.math.maxInt(usize) else whole(n, std.math.maxInt(usize));
}

/// The request's seed, its absolute value; null for none, or for -1, which asks llama-server for a random one.
fn seedOf(root: Value) ?u64 {
    return switch (field(root, "seed") orelse return null) {
        .integer => |i| if (i == -1) null else @abs(i),
        // Past 2^63: as it stands where it fits, a double would round it.
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch whole(@abs(number(field(root, "seed")).?), std.math.maxInt(u64)),
        else => |v| if (number(v).? == -1) null else whole(@abs(number(v).?), std.math.maxInt(u64)),
    };
}

/// A request's count as a whole number from 0 to `most`: a negative count is 0, a larger one `most`, a fraction
/// its whole part. A JSON number may be any double (1e300), and converting one out of range is illegal behaviour.
fn whole(x: f64, most: usize) usize {
    if (!(x > 0)) return 0;
    if (x >= @as(f64, @floatFromInt(most))) return most;
    return @intFromFloat(x);
}

pub fn number(v: ?Value) ?f64 {
    return switch (v orelse return null) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        // An integer past 64 bits.
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

/// Tokens a second since `t0`.
fn rate(tokens: usize, t0: u64) f64 {
    return @as(f64, @floatFromInt(tokens)) * 1000 / @max(os.msSince(t0), 1e-3);
}

/// An OpenAI-shaped error: the response, or an event when the reply is already streaming. `message` goes to the log
/// too, so it holds nothing that the request said.
fn fail(conn: *http.Conn, a: std.mem.Allocator, status: u16, code: ?[]const u8, message: []const u8) void {
    var body: std.ArrayList(u8) = .empty;
    body.appendSlice(a, "{\"error\":{\"message\":") catch return;
    http.jsonString(a, &body, message) catch return;
    body.print(a, ",\"type\":\"{s}\",\"code\":", .{if (status < 500) "invalid_request_error" else "server_error"}) catch return;
    if (code) |c| http.jsonString(a, &body, c) catch return else body.appendSlice(a, "null") catch return;
    body.appendSlice(a, "}}") catch return;
    // Events still held came from forwards that may have failed.
    conn.discard();
    std.debug.print("a request {s} ({d}): {s}\n", .{ if (status < 500) @as([]const u8, "was refused") else "failed", status, message });
    if (conn.streaming) conn.event(body.items) else conn.respond(status, "application/json", body.items);
}

/// The `/detokenize` reply for `root`: `{"content":...}`, the text of `tokens` (`vocab` holds each id's bytes).
fn detokenized(a: std.mem.Allocator, root: Value, vocab: []const []const u8) !union(enum) { ok: []const u8, bad: []const u8 } {
    const list = field(root, "tokens") orelse return .{ .bad = "`tokens` is required" };
    if (list != .array) return .{ .bad = "`tokens` must be a list of token ids" };
    var text: std.ArrayList(u8) = .empty;
    for (list.array.items, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer >= vocab.len) {
            return .{ .bad = try std.fmt.allocPrint(a, "`tokens[{d}]` is not a token id below {d}", .{ i, vocab.len }) };
        }
        try text.appendSlice(a, vocab[@intCast(v.integer)]);
    }
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"content\":");
    try http.jsonString(a, &out, text.items);
    try out.append(a, '}');
    return .{ .ok = out.items };
}

test "/detokenize writes the ids' text out whole, and refuses what is not an id" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const vocab = [_][]const u8{ "Hel", "lo", "<|im_end|>", "\n", "\xc3", "\xa9" };
    const parse = struct {
        fn f(al: std.mem.Allocator, text: []const u8) !Value {
            return std.json.parseFromSliceLeaky(Value, al, text, .{});
        }
    }.f;
    // A character split over two ids comes out whole once both are in.
    const ok = try detokenized(a, try parse(a, "{\"tokens\":[0,1,2,3,4,5]}"), &vocab);
    try std.testing.expectEqualStrings("{\"content\":\"Hello<|im_end|>\\n\u{e9}\"}", ok.ok);
    try std.testing.expectEqualStrings("{\"content\":\"\"}", (try detokenized(a, try parse(a, "{\"tokens\":[]}"), &vocab)).ok);
    for ([_][]const u8{ "{}", "{\"tokens\":3}", "{\"tokens\":[6]}", "{\"tokens\":[-1]}", "{\"tokens\":[\"a\"]}", "[]" }) |body|
        try std.testing.expect((try detokenized(a, try parse(a, body), &vocab)) == .bad);
}

/// A `/completion` body with `n` pictures.
fn testBody(a: std.mem.Allocator, n: usize) ![]u8 {
    var body: std.ArrayList(u8) = .empty;
    try body.appendSlice(a, "{\"multimodal_data\":[");
    for (0..n) |i| try body.appendSlice(a, if (i > 0) ",\"data:image/png;base64,AA==\"" else "\"data:image/png;base64,AA==\"");
    try body.appendSlice(a, "]}");
    return body.items;
}

fn testPictures(a: std.mem.Allocator, body: []const u8, tower: bool, ids: []const u32) !Pictures {
    const sight: ?Sight = if (tower) .{ .image_pad = 7, .least_rows = 64, .ctx = 4096 } else null;
    return picturesOf(a, try std.json.parseFromSliceLeaky(Value, a, body, .{}), sight, ids);
}

test {
    _ = http;
}

test "/completion takes no pictures without `multimodal_data`, null or an empty list, a pad id staying a token" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "{\"prompt\":[1,7,2]}", "{\"multimodal_data\":null}", "{\"multimodal_data\":[]}" }) |body| {
        for ([_]bool{ false, true }) |tower| {
            const got = try testPictures(a, body, tower, &.{ 1, 7, 2 });
            try std.testing.expectEqual(@as(usize, 0), got.ok.len);
        }
    }
}

test "/completion takes one picture a `<|image_pad|>` of the prompt, in order" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try testPictures(a, "{\"multimodal_data\":[\"data:image/png;base64,AA==\",\"data:image/png;base64,AQ==\"]}", true, &.{ 1, 7, 2, 7 });
    try std.testing.expectEqual(@as(usize, 2), got.ok.len);
    try std.testing.expectEqualStrings("data:image/png;base64,AQ==", string(got.ok[1]).?);
}

test "/completion refuses pictures that are not a list, without a tower, or not one a pad" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const one = "{\"multimodal_data\":[\"data:image/png;base64,AA==\"]}";
    try std.testing.expectEqualStrings("`multimodal_data` must be a list of base64 `data:` URLs", (try testPictures(a, "{\"multimodal_data\":\"data:image/png;base64,AA==\"}", true, &.{7})).bad);
    try std.testing.expectEqualStrings(no_tower, (try testPictures(a, one, false, &.{7})).bad);
    try std.testing.expectEqualStrings(
        "`multimodal_data` holds 1 images and the prompt 2 `<|image_pad|>` tokens: one image a pad, in prompt order",
        (try testPictures(a, one, true, &.{ 7, 1, 7 })).bad,
    );
    try std.testing.expectEqualStrings(
        "`multimodal_data` holds 1 images and the prompt 0 `<|image_pad|>` tokens: one image a pad, in prompt order",
        (try testPictures(a, one, true, &.{ 1, 2 })).bad,
    );
}

test "/health says whether requests may hold pictures, and keeps its status" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |images| {
        const got = try std.json.parseFromSliceLeaky(Value, a, health(images), .{});
        try std.testing.expectEqualStrings("ok", string(field(got, "status")).?);
        try std.testing.expectEqual(images, boolean(field(got, "images")).?);
        try std.testing.expectEqual(@as(usize, 2), got.object.count());
    }
}

test "a GET path asked with another method is a 405, as the POST paths are" {
    // /health and /v1/models read only these two fields.
    var server: Server = undefined;
    server.tower = null;
    server.model_name = "m";
    const cases = [_]struct { head: []const u8, status: []const u8 }{
        .{ .head = "POST /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n", .status = "HTTP/1.1 405 " },
        .{ .head = "POST /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n", .status = "HTTP/1.1 405 " },
        .{ .head = "GET /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .status = "HTTP/1.1 405 " },
        .{ .head = "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .status = "HTTP/1.1 200 " },
        .{ .head = "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .status = "HTTP/1.1 200 " },
        .{ .head = "GET /nothing HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .status = "HTTP/1.1 404 " },
    };
    for (cases) |case| {
        var p = try http.testPair();
        defer _ = std.c.close(p.conn.fd);
        defer _ = std.c.close(p.client);
        var buf: [512]u8 = undefined;
        const at = std.mem.indexOf(u8, case.head, "{d}").?;
        const head = try std.fmt.bufPrint(&buf, "{s}{d}{s}", .{ case.head[0..at], p.port, case.head[at + 3 ..] });
        _ = std.c.send(p.client, head.ptr, head.len, 0);
        server.handle(&p.conn);
        p.conn.release();
        var reply: [512]u8 = undefined;
        const n = std.c.recv(p.client, &reply, reply.len, 0);
        try std.testing.expect(n > 0);
        try std.testing.expectStringStartsWith(reply[0..@intCast(n)], case.status);
    }
}

test "a picture refused for its size, or as unreadable, is a 400; the server's own failures are not" {
    try std.testing.expectEqualStrings(too_large, refusal(error.ImageTooLarge).?);
    try std.testing.expectEqualStrings("a picture may be at most 16384 pixels on a side and 67108864 pixels in all", too_large);
    try std.testing.expectEqualStrings(bad_image, refusal(error.UnreadableImage).?);
    try std.testing.expectEqualStrings(bad_format, refusal(error.UnsupportedImageFormat).?);
    try std.testing.expectEqualStrings(damaged, refusal(error.DamagedImage).?);
    try std.testing.expectEqualStrings(too_thin, refusal(error.ImageTooThin).?);
    try std.testing.expectEqualStrings(no_tower, refusal(error.NoVisionTower).?);
    try std.testing.expect(refusal(error.OutOfMemory) == null);
    try std.testing.expectEqualStrings(bad_image, refusal(error.InvalidPadding).?);
    for ([_]anyerror{ error.OutOfMemory, error.GpuCommandFailed, error.GpuTimeout, error.KernelCompileFailed }) |e| try std.testing.expect(refusal(e) == null);
}

test "/completion takes at most images_kept pictures, and refuses a prompt the smallest pictures could not fit" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ids: std.ArrayList(u32) = .empty;
    for (0..images_kept + 1) |_| try ids.appendSlice(a, &.{ 1, 7 });
    // 33 pictures and 33 pads: refused for the count, before any picture is looked at.
    try std.testing.expectEqualStrings(too_many, (try testPictures(a, try testBody(a, images_kept + 1), true, ids.items)).bad);
    // 32 are taken: 32 x 2 ids, 32 x 64 rows at the fewest, within 4,096.
    try std.testing.expectEqual(@as(usize, images_kept), (try testPictures(a, try testBody(a, images_kept), true, ids.items[0 .. 2 * images_kept])).ok.len);
    // The context: 4,000 text ids and one picture are at least 3,999 + 64 = 4,063 tokens, which fit 4,096; 4,040
    // text ids are at least 4,103, which do not.
    const one = "{\"multimodal_data\":[\"data:image/png;base64,AA==\"]}";
    var long: std.ArrayList(u32) = .empty;
    try long.appendNTimes(a, 1, 4040);
    long.items[0] = 7;
    try std.testing.expectEqual(@as(usize, 4103), (try testPictures(a, one, true, long.items)).too_long);
    try std.testing.expectEqual(@as(usize, 1), (try testPictures(a, one, true, long.items[0..4000])).ok.len);
    try std.testing.expectEqual(@as(usize, 4095), leastTokens(4032, 1, 64));
    try std.testing.expectEqual(@as(usize, 4096), (try testPictures(a, one, true, long.items[0..4033])).too_long);
}

fn testImage(id: u32, used: u64) !model.Image {
    return .{ .id = id, .digest = @splat(@truncate(id)), .len = 4, .gh = 1, .gw = 1, .rows = try std.heap.c_allocator.alloc(f32, 4), .used = used };
}

/// A stand-in for the slots: the ids they were told to forget.
const TestSlots = struct {
    ids: std.ArrayList(u32) = .empty,
    fn forget(t: *TestSlots, id: u32) void {
        t.ids.append(std.testing.allocator, id) catch unreachable;
    }
};

test "the kept images go back to images_kept after a request, and a request's own stay" {
    var kept: std.ArrayList(model.Image) = .empty;
    var slots: TestSlots = .{};
    defer slots.ids.deinit(std.testing.allocator);
    defer {
        for (kept.items) |image| std.heap.c_allocator.free(image.rows);
        kept.deinit(std.testing.allocator);
    }
    // Requests 1 to 40 each bring one new picture, as see() admits it: room first, then the picture.
    for (1..41) |now| {
        evictTo(&kept, images_kept - 1, now, &slots);
        try kept.append(std.testing.allocator, try testImage(@intCast(1000 + now), now));
        evictTo(&kept, images_kept, now, &slots);
        try std.testing.expect(kept.items.len <= images_kept);
    }
    try std.testing.expectEqual(@as(usize, images_kept), kept.items.len);
    // The 32 kept are the last 32 requests' pictures.
    for (kept.items) |image| try std.testing.expect(image.used >= 9);
    // A request that uses 32 new pictures: each comes in place of one of the old ones, never of its own.
    for (0..images_kept) |i| {
        evictTo(&kept, images_kept - 1, 41, &slots);
        try kept.append(std.testing.allocator, try testImage(@intCast(5000 + i), 41));
    }
    evictTo(&kept, images_kept, 41, &slots);
    try std.testing.expectEqual(@as(usize, images_kept), kept.items.len);
    for (kept.items) |image| try std.testing.expectEqual(@as(u64, 41), image.used);
    // A store left above 32 (as before the limit) goes back to 32 after the next request, which keeps its own.
    for (0..5) |i| try kept.append(std.testing.allocator, try testImage(@intCast(9000 + i), 42));
    evictTo(&kept, images_kept, 42, &slots);
    try std.testing.expectEqual(@as(usize, images_kept), kept.items.len);
    var own: usize = 0;
    for (kept.items) |image| own += @intFromBool(image.used == 42);
    try std.testing.expectEqual(@as(usize, 5), own);
}

test "a picture under a kept picture's id is not taken for it: the old one goes with the slots' copies, or the request is refused" {
    var kept: std.ArrayList(model.Image) = .empty;
    var slots: TestSlots = .{};
    defer slots.ids.deinit(std.testing.allocator);
    defer {
        for (kept.items) |image| std.heap.c_allocator.free(image.rows);
        kept.deinit(std.testing.allocator);
    }
    var first: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("picture one", &first, .{});
    var other: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("picture two", &other, .{});
    // The id is the digest's first 31 bits, under the high bit.
    try std.testing.expectEqual(@as(u32, 1 << 31 | std.mem.readInt(u32, first[0..4], .little) >> 1), imageId(&first));
    // Force the other picture under the first one's id.
    const id = imageId(&first);
    var image = try testImage(id, 5);
    image.digest = first;
    image.len = 11;
    try kept.append(std.testing.allocator, image);
    try std.testing.expectEqual(Admit{ .reuse = 0 }, admit(kept.items, id, &first, 11, 6));
    // The same digest with another length is another picture too.
    try std.testing.expectEqual(Admit{ .replace = 0 }, admit(kept.items, id, &first, 12, 6));
    try std.testing.expectEqual(Admit{ .replace = 0 }, admit(kept.items, id, &other, 11, 6));
    // This request holds the first picture already: refused.
    try std.testing.expectEqual(Admit.collide, admit(kept.items, id, &other, 11, 5));
    try std.testing.expectEqual(Admit.new, admit(kept.items, id ^ 1, &other, 11, 6));
    try std.testing.expectEqualStrings(collision, refusal(error.ImageIdCollision).?);
    // Replaced: the old rows go, and every slot is cut back before the id.
    drop(&kept, 0, &slots);
    try std.testing.expectEqual(@as(usize, 0), kept.items.len);
    try std.testing.expectEqualSlices(u32, &.{id}, slots.ids.items);
    // Every image eviction frees the slots' copies too.
    for (1..images_kept + 3) |now| {
        evictTo(&kept, images_kept - 1, now, &slots);
        try kept.append(std.testing.allocator, try testImage(@intCast(2000 + now), now));
    }
    try std.testing.expectEqualSlices(u32, &.{ id, 2001, 2002 }, slots.ids.items);
}

/// A stand-in for the tower: counts its runs, each a picture of one row.
const TestTower = struct {
    runs: usize = 0,
    fn embed(t: *TestTower, a: std.mem.Allocator, _: []const u8) !vision.Rows {
        t.runs += 1;
        return .{ .gh = 1, .gw = 1, .rows = try a.alloc(f32, 4) };
    }
};

/// A stand-in for the connection: its client is there the first `stays` times it is asked.
const TestClient = struct {
    stays: usize = 1000,
    asked: usize = 0,
    fn gone(c: *TestClient) bool {
        c.asked += 1;
        return c.asked > c.stays;
    }
};

fn testPicture(name: []const u8) Picture {
    var p: Picture = .{ .bytes = name, .digest = undefined, .id = undefined };
    std.crypto.hash.sha2.Sha256.hash(name, &p.digest, .{});
    p.id = imageId(&p.digest);
    return p;
}

test "a request's kept picture at a later pad is not evicted for a new picture at an earlier one" {
    var kept: std.ArrayList(model.Image) = .empty;
    var slots: TestSlots = .{};
    defer slots.ids.deinit(std.testing.allocator);
    defer {
        for (kept.items) |image| std.heap.c_allocator.free(image.rows);
        kept.deinit(std.testing.allocator);
    }
    // A full store: picture i last used by request i + 1, picture 0 unused longest.
    var names: [images_kept][8]u8 = undefined;
    for (&names, 0..) |*name, i| {
        _ = try std.fmt.bufPrint(name, "kept {d:0>3}", .{i});
        const p = testPicture(name);
        try kept.append(std.testing.allocator, .{ .id = p.id, .digest = p.digest, .len = p.bytes.len, .gh = 1, .gw = 2, .rows = try std.heap.c_allocator.alloc(f32, 4), .used = i + 1 });
    }
    const old = testPicture(&names[0]);
    // Request 33: a new picture first, then the kept picture unused longest.
    const pictures = [_]Picture{ testPicture("new picture"), old };
    var rows: [2]usize = undefined;
    var tower: TestTower = .{};
    var client: TestClient = .{};
    try place(std.testing.allocator, &kept, &pictures, &rows, images_kept + 1, &tower, &slots, &client);
    try std.testing.expectEqual(@as(usize, 1), tower.runs);
    try std.testing.expectEqualSlices(usize, &.{ 1, 2 }, &rows);
    try std.testing.expectEqual(@as(usize, images_kept), kept.items.len);
    // The kept one stays, its slots untouched; the next unused longest went for the new one.
    try std.testing.expectEqual(Admit{ .reuse = 0 }, admit(kept.items, old.id, &old.digest, old.bytes.len, 0));
    try std.testing.expectEqualSlices(u32, &.{testPicture(&names[1]).id}, slots.ids.items);
    for (kept.items) |image| if (image.id == old.id or image.id == pictures[0].id) try std.testing.expectEqual(@as(u64, images_kept + 1), image.used);
    // The same request again: nothing is embedded or evicted.
    try place(std.testing.allocator, &kept, &pictures, &rows, images_kept + 2, &tower, &slots, &client);
    try std.testing.expectEqual(@as(usize, 1), tower.runs);
    try std.testing.expectEqual(@as(usize, 1), slots.ids.items.len);
    // A client that leaves after the first of two new pictures: the second is not embedded, the first stays kept.
    const more = [_]Picture{ testPicture("third"), testPicture("fourth") };
    client.asked = 0;
    client.stays = 1;
    try std.testing.expectError(error.ClientGone, place(std.testing.allocator, &kept, &more, &rows, images_kept + 3, &tower, &slots, &client));
    try std.testing.expectEqual(@as(usize, 2), tower.runs);
    try std.testing.expect(admit(kept.items, more[0].id, &more[0].digest, more[0].bytes.len, 0) == .reuse);
    try std.testing.expect(admit(kept.items, more[1].id, &more[1].digest, more[1].bytes.len, 0) == .new);
}

test "the penalties of a prompt with pictures read its text tokens alone, as the same prompt without them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pic: u32 = 1 << 31 | 12345;
    const other: u32 = 1 << 31 | 777;
    const p = Penalty{ .last_n = 6, .repeat = 1.3, .frequency = 0.5, .presence = 1.5 };
    const bias = [_]Bias{ .{ .id = 3, .by = -2 }, .{ .id = 9, .by = -std.math.inf(f32) } };
    // Text, a picture's rows, text, another picture's rows at the very end (a prompt that ends on a picture). The
    // last 6 text tokens reach back past both pictures.
    const with = [_]u32{ 1, 2, 2, 5, pic, pic, pic, pic, 3, 4, 4, other, other, other };
    const without = [_]u32{ 1, 2, 2, 5, 3, 4, 4 };
    for ([_]Penalty{ p, .{ .last_n = 64, .presence = 1.5 }, .{ .last_n = 1, .repeat = 1.1 } }) |pen| {
        var l1: [16]f32 = undefined;
        for (&l1, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) - 6;
        var l2 = l1;
        var one: Adjusting = .{};
        var two: Adjusting = .{};
        const c1 = try one.run(a, &l1, &with, pen, &bias, .{});
        const c2 = try two.run(a, &l2, &without, pen, &bias, .{});
        try std.testing.expectEqualSlices(f32, &l2, &l1);
        try std.testing.expectEqual(c2.len, c1.len);
        for (c1, c2) |x, y| try std.testing.expect(std.meta.eql(x, y));
    }
    // The window of the first: 2, 2, 5, 3, 4, 4. Token 1 is older than it; 4 twice.
    var l: [16]f32 = @splat(2);
    var on: Adjusting = .{};
    _ = try on.run(a, &l, &with, p, &.{}, .{});
    try std.testing.expectEqual(@as(f32, 2), l[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0 / 1.3 - 2 * 0.5 - 1.5), l[4], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0 / 1.3 - 0.5 - 1.5), l[5], 1e-6);
    // Only pictures in reach: nothing to penalise, the bias still applies.
    var lp: [16]f32 = @splat(0);
    const only = try on.run(a, &lp, &[_]u32{ pic, pic, pic }, p, &bias, .{});
    try std.testing.expectEqual(@as(usize, 2), only.len);
    try std.testing.expectEqual(@as(f32, -2), lp[3]);
    // No penalty and no bias: nothing to do.
    try std.testing.expectEqual(@as(usize, 0), (try on.run(null, &lp, &with, .{ .last_n = 6 }, &.{}, .{})).len);
}

test "a reply's penalties take no more memory row after row, and each row counts its own window" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = Penalty{ .last_n = 1 << 20, .frequency = 0.5, .presence = 1 };
    var ids: [4096]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i % 1000);
    var logits: [1024]f32 = undefined;
    var on: Adjusting = .{};
    var held: usize = 0;
    for (0..200) |row| {
        @memset(&logits, 0);
        const changes = try on.run(a, &logits, ids[0 .. 3000 + row], p, &.{ .{ .id = 5, .by = 3 }, .{ .id = 1001, .by = 1 } }, .{});
        try std.testing.expectEqual(@as(usize, 1002), changes.len);
        // Three or four times each, the first `row` ids of the thousand one more.
        try std.testing.expectEqual(@as(f32, if (row > 700) -3 else -2.5), logits[700]);
        try std.testing.expectEqual(@as(f32, if (row > 5) 0 else 0.5), logits[5]);
        try std.testing.expectEqual(@as(f32, 1), logits[1001]);
        if (row == 0) held = arena.queryCapacity() else try std.testing.expectEqual(held, arena.queryCapacity());
    }
}

test "the DRY rule takes nothing off for a picture that would go on with a repeat: its id is no token" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const pic: u32 = 1 << 31 | 12345;
    // "1 2 3", a picture, "1 2 3" again, then "1 2 3 4" and "1 2 3": the picture and 4 both followed the run.
    const ids = [_]u32{ 1, 2, 3, pic, pic, 1, 2, 3, 4, 1, 2, 3 };
    var logits: [16]f32 = @splat(1);
    var on: Adjusting = .{};
    const changes = try on.run(arena.allocator(), &logits, &ids, .{}, &.{}, .{ .multiplier = 1, .base = 2, .allowed = 2 });
    try std.testing.expectEqual(@as(usize, 1), changes.len);
    try std.testing.expectEqual(@as(u32, 4), changes[0].id);
    try std.testing.expect(logits[4] < 1);
}

test "a request's counts come out whole and in range, however large or negative the JSON number" {
    const most = std.math.maxInt(usize);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const root = try std.json.parseFromSliceLeaky(Value, arena.allocator(), "{\"max_tokens\":1e300,\"seed\":-1e300,\"top_k\":-5}", .{});
    try std.testing.expectEqual(@as(usize, most), whole(number(field(root, "max_tokens")).?, most));
    try std.testing.expectEqual(@as(usize, most), whole(@abs(number(field(root, "seed")).?), most));
    try std.testing.expectEqual(@as(usize, 0), whole(number(field(root, "top_k")).?, most));
    try std.testing.expectEqual(@as(usize, 4096), whole(1e300, 4096));
    try std.testing.expectEqual(@as(usize, 0), whole(-1e300, 4096));
    try std.testing.expectEqual(@as(usize, 0), whole(-1, 4096));
    try std.testing.expectEqual(@as(usize, 0), whole(0.5, 4096));
    try std.testing.expectEqual(@as(usize, 3), whole(3.7, 4096));
    try std.testing.expectEqual(@as(usize, 4095), whole(4095, 4096));
    try std.testing.expectEqual(@as(usize, 4096), whole(4096, 4096));
    // The largest double under 2^64 still converts; 2^64 itself is `most`.
    try std.testing.expectEqual(@as(usize, most - 2047), whole(18446744073709549568.0, most));
    try std.testing.expectEqual(@as(usize, most), whole(18446744073709551616.0, most));
}

test "a limit below 0 is none, and a seed of -1 is no seed" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const most = std.math.maxInt(usize);
    for ([_]struct { ?f64, usize }{ .{ null, most }, .{ -1, most }, .{ -2, most }, .{ 0, 0 }, .{ 7, 7 }, .{ 1e30, most } }) |c|
        try std.testing.expectEqual(c[1], limitOf(c[0]));
    const cases = [_]struct { []const u8, ?u64 }{
        .{ "{}", null },
        .{ "{\"seed\":-1}", null },
        .{ "{\"seed\":-1.0}", null },
        .{ "{\"seed\":7}", 7 },
        .{ "{\"seed\":7.0}", 7 },
        .{ "{\"seed\":-7}", 7 },
        // Neighbours past 2^53 stay apart, up to the last 64-bit one.
        .{ "{\"seed\":9007199254740993}", 9007199254740993 },
        .{ "{\"seed\":18446744073709551615}", most },
        .{ "{\"seed\":18446744073709551614}", most - 1 },
        .{ "{\"seed\":99999999999999999999}", most },
    };
    for (cases) |c| try std.testing.expectEqual(c[1], seedOf((try parseBody(a, c[0])).ok));
}

test "chat usage carries the draft counters only when the reply verified a draft" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var run: Run = undefined;
    run.made = 7;
    run.cached = 3;
    run.verified = 0;
    run.accepted = 0;
    run.repeats = 0;
    run.repeats_came = 0;
    const plain = try std.json.parseFromSliceLeaky(Value, a, try std.fmt.allocPrint(a, "{{{s}}}", .{try usageOf(a, 10, &run, 4)}), .{});
    const u = field(plain, "usage").?;
    try std.testing.expectEqual(@as(f64, 10), number(field(u, "prompt_tokens")).?);
    try std.testing.expectEqual(@as(f64, 17), number(field(u, "total_tokens")).?);
    try std.testing.expectEqual(@as(f64, 3), number(field(field(u, "prompt_tokens_details").?, "cached_tokens")).?);
    try std.testing.expectEqual(@as(f64, 4), number(field(field(u, "completion_tokens_details").?, "reasoning_tokens")).?);
    try std.testing.expect(field(u, "draft_n") == null);
    run.verified = 5;
    run.accepted = 4;
    run.repeats = 2;
    run.repeats_came = 1;
    const drafted = try std.json.parseFromSliceLeaky(Value, a, try std.fmt.allocPrint(a, "{{{s}}}", .{try usageOf(a, 10, &run, 4)}), .{});
    const d = field(drafted, "usage").?;
    try std.testing.expectEqual(@as(f64, 5), number(field(d, "draft_n")).?);
    try std.testing.expectEqual(@as(f64, 4), number(field(d, "draft_n_accepted")).?);
    try std.testing.expectEqual(@as(f64, 2), number(field(d, "draft_repeat_n")).?);
    try std.testing.expectEqual(@as(f64, 1), number(field(d, "draft_repeat_n_accepted")).?);
    try std.testing.expectEqual(@as(f64, 7), number(field(d, "completion_tokens")).?);
}

test "the timings member: /completion's fields, a stop token counted, drafts only when verified" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var run: Run = undefined;
    run.made = 9;
    run.stop_token = 7;
    run.prompt = 120;
    run.cached = 20;
    run.prompt_ms = 50;
    run.prefill_rate = 2000;
    run.verified = 0;
    run.accepted = 0;
    run.repeats = 0;
    run.repeats_came = 0;
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, '{');
    try timingsOf(a, &out, &run, 100);
    try out.append(a, '}');
    const t = field(try std.json.parseFromSliceLeaky(Value, a, out.items, .{}), "timings").?;
    try std.testing.expectEqual(@as(f64, 20), number(field(t, "cache_n")).?);
    try std.testing.expectEqual(@as(f64, 100), number(field(t, "prompt_n")).?);
    try std.testing.expectEqual(@as(f64, 10), number(field(t, "predicted_n")).?);
    try std.testing.expectEqual(@as(f64, 100), number(field(t, "predicted_ms")).?);
    try std.testing.expectEqual(@as(f64, 100), number(field(t, "predicted_per_second")).?);
    try std.testing.expectEqual(@as(f64, 2000), number(field(t, "prompt_per_second")).?);
    try std.testing.expect(field(t, "draft_n") == null);
    run.stop_token = null;
    run.verified = 6;
    run.accepted = 5;
    out.clearRetainingCapacity();
    try out.append(a, '{');
    try timingsOf(a, &out, &run, 90);
    try out.append(a, '}');
    const d = field(try std.json.parseFromSliceLeaky(Value, a, out.items, .{}), "timings").?;
    try std.testing.expectEqual(@as(f64, 9), number(field(d, "predicted_n")).?);
    try std.testing.expectEqual(@as(f64, 6), number(field(d, "draft_n")).?);
    try std.testing.expectEqual(@as(f64, 5), number(field(d, "draft_n_accepted")).?);
}

test "a stream's last chunk carries the timings after its choices, and every chunk stays one JSON object" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    defer _ = std.c.close(fds[0]);
    defer _ = std.c.close(fds[1]);
    var conn = http.Conn{ .fd = fds[0] };
    var reply = Reply{ .a = a, .conn = &conn, .head = "\"id\":\"chatcmpl-1\",\"created\":1,\"model\":\"m\"", .call_id = 1 };
    try reply.chunk("\"content\":\"hi\"", null);
    try reply.chunkWith("", "stop", "\"timings\":{\"predicted_n\":3}");
    var got: [1024]u8 = undefined;
    const n = std.c.recv(fds[1], &got, got.len, 0);
    try std.testing.expect(n > 0);
    var events = std.mem.splitSequence(u8, got[0..@intCast(n)], "\n\n");
    const first = try std.json.parseFromSliceLeaky(Value, a, events.next().?["data: ".len..], .{});
    try std.testing.expect(field(first, "timings") == null);
    const last = try std.json.parseFromSliceLeaky(Value, a, events.next().?["data: ".len..], .{});
    try std.testing.expectEqualStrings("stop", string(field(field(last, "choices").?.array.items[0], "finish_reason")).?);
    try std.testing.expectEqual(@as(f64, 3), number(field(field(last, "timings").?, "predicted_n")).?);
}

test "samplers: none is null, penalties count only first, an unknown stage is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parse = struct {
        fn f(al: std.mem.Allocator, body: []const u8) !@typeInfo(@typeInfo(@TypeOf(chainOf)).@"fn".return_type.?).error_union.payload {
            return chainOf(al, try std.json.parseFromSliceLeaky(Value, al, body, .{}));
        }
    }.f;
    try std.testing.expect((try parse(a, "{}")).ok == null);
    const app = (try parse(a, "{\"samplers\":[\"top_p\",\"top_k\",\"temperature\"]}")).ok.?;
    try std.testing.expectEqualSlices(sample.Stage, &.{ .top_p, .top_k, .temperature }, app.order);
    try std.testing.expect(!app.penalties);
    const first = (try parse(a, "{\"samplers\":[\"penalties\",\"top_k\"]}")).ok.?;
    try std.testing.expect(first.penalties);
    try std.testing.expectEqualSlices(sample.Stage, &.{.top_k}, first.order);
    try std.testing.expect((try parse(a, "{\"samplers\":[\"top_k\",\"penalties\"]}")) == .bad);
    try std.testing.expect((try parse(a, "{\"samplers\":\"top_k\"}")) == .bad);
    // Named by its place: a refusal goes to the log, which holds nothing a request said.
    try std.testing.expect(std.mem.startsWith(u8, (try parse(a, "{\"samplers\":[\"top_k\",\"xtc\"]}")).bad, "`samplers[1]` is not supported"));
    const off = penaltyOf(try std.json.parseFromSliceLeaky(Value, a, "{\"presence_penalty\":1.5}", .{}), false, 4096);
    try std.testing.expectEqual(@as(usize, 0), off.last_n);
    const on = penaltyOf(try std.json.parseFromSliceLeaky(Value, a, "{\"presence_penalty\":1.5,\"repeat_last_n\":-1}", .{}), true, 4096);
    try std.testing.expectEqual(@as(usize, 4096), on.last_n);
    try std.testing.expectEqual(@as(f32, 1.5), on.presence);
}

test "a request takes its turn and number, and one whose client hung up while it waited takes neither" {
    var md: model.Model = undefined;
    var server: Server = undefined;
    server.md = &md;
    server.line = .{};
    server.requests = 0;
    var here = try http.testPair();
    defer _ = std.c.close(here.conn.fd);
    defer _ = std.c.close(here.client);
    try std.testing.expect(server.wait(&here.conn));
    server.line.leave();
    try std.testing.expectEqual(@as(u64, 1), server.requests);
    var left = try http.testPair();
    defer _ = std.c.close(left.conn.fd);
    _ = std.c.close(left.client);
    // Until the close is here.
    var readable = [1]std.c.pollfd{.{ .fd = left.conn.fd, .events = std.c.POLL.IN, .revents = 0 }};
    try std.testing.expectEqual(1, std.c.poll(&readable, 1, 5000));
    try std.testing.expect(!server.wait(&left.conn));
    // The engine is free for the next.
    try std.testing.expect(!server.line.taken);
    try std.testing.expectEqual(@as(u64, 1), server.requests);
}

test "requests the server refuses get their status and message, before any model work" {
    const c = std.c;
    // Only the refusals below run: none reaches a forward, and of the model they read the vocabulary's size and the
    // context alone.
    var md: model.Model = undefined;
    md.hp.vocab = 1000;
    md.ctx = 200;
    var words = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer words.deinit();
    const tok = try Tokenizer.forTests(words.allocator(), &.{}, &.{ "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>" });
    var server: Server = undefined;
    server.tok = &tok;
    server.md = &md;
    server.line = .{ .taken = true };
    server.tower = null;
    server.folder = null;
    const Case = struct { method: []const u8 = "POST", path: []const u8, body: []const u8 = "", status: []const u8, message: []const u8 };
    const cases = [_]Case{
        .{ .method = "GET", .path = "/nowhere", .status = "404", .message = no_endpoint },
        .{ .method = "GET", .path = "/v1/chat/completions", .status = "405", .message = "use POST" },
        .{ .method = "GET", .path = "/completion", .status = "405", .message = "use POST" },
        .{ .method = "GET", .path = "/tokenize", .status = "405", .message = "use POST" },
        .{ .method = "GET", .path = "/slots/0/save", .status = "405", .message = "use POST" },
        .{ .path = "/slots/0/save", .body = "{}", .status = "400", .message = "no folder to save to: start permalloy with --conversations" },
        .{ .path = "/v1/chat/completions", .body = "{", .status = "400", .message = "request body is not valid JSON: line 1, column 2 of its 1 bytes" },
        .{ .path = "/tokenize", .status = "400", .message = "the request body is empty: send a JSON object" },
        .{ .path = "/v1/chat/completions", .body = "[]", .status = "400", .message = "request body must be a JSON object" },
        .{ .path = "/v1/chat/completions", .body = "{}", .status = "400", .message = "`messages` is required" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":{}}", .status = "400", .message = "`messages` must be a list, not an object" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[],\"n\":2}", .status = "400", .message = "`n` must be 1: a request gets one reply" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[],\"response_format\":{\"type\":\"json_object\"}}", .status = "400", .message = "`response_format` may only be {\"type\":\"text\"}: there is no JSON mode and no JSON schema" },
        .{ .path = "/completion", .body = "{\"n_predict\":1}", .status = "400", .message = "`prompt` is required" },
        .{ .path = "/completion", .body = "{\"prompt\":[]}", .status = "400", .message = "`prompt` must be a non-empty list of token ids: POST /tokenize gives a text's" },
        .{ .path = "/completion", .body = "{\"prompt\":\"text\"}", .status = "400", .message = "`prompt` must be a non-empty list of token ids: POST /tokenize gives a text's" },
        .{ .path = "/completion", .body = "{\"prompt\":[1,1000]}", .status = "400", .message = "`prompt[1]` is not a token id below 1000" },
        .{ .path = "/completion", .body = "{\"prompt\":[1],\"grammar\":\"root ::= x\"}", .status = "400", .message = "`json_schema` and `grammar` are not supported" },
        .{ .path = "/completion", .body = "{\"prompt\":[1],\"json_schema\":{}}", .status = "400", .message = "`json_schema` and `grammar` are not supported" },
        .{ .path = "/completion", .body = "{\"prompt\":[1],\"stop\":[\"x\"]}", .status = "400", .message = "`stop` words are not supported" },
        .{ .path = "/completion", .body = "{\"prompt\":[1],\"n_probs\":3}", .status = "400", .message = "`n_probs` is not supported" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":\"100\"}", .status = "400", .message = "`max_tokens` must be a whole number, not a string" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":0.5}", .status = "400", .message = "`max_tokens` must be a whole number, not a fraction" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":\"true\"}", .status = "400", .message = "`stream` must be true or false, not a string" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":\"0\"}", .status = "400", .message = "`temperature` must be a number, not a string" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":1e39}", .status = "400", .message = "`temperature` is too large a number" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":1e999}", .status = "400", .message = "`temperature` is too large a number" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream_options\":{\"include_usage\":1}}", .status = "400", .message = "`stream_options.include_usage` must be true or false, not a number" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"enable_thinking\":\"false\"}}", .status = "400", .message = "`chat_template_kwargs.enable_thinking` must be true or false, not a string" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":false}", .status = "400", .message = "`reasoning_effort` must be a string, not a boolean" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_format\":\"json_object\"}", .status = "400", .message = "`response_format` must be an object, not a string" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stop\":5}", .status = "400", .message = "`stop` must be a string or a list of strings, not a number" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stop\":[\"a\",null]}", .status = "400", .message = "`stop[1]` must be a string, not null" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":{}}", .status = "400", .message = "`tools` must be a list, not an object" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"web_search\"}]}", .status = "400", .message = "`tools[0]` must be a function tool with a name: {\"type\":\"function\",\"function\":{\"name\":...}}" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"samplers\":[\"penalties\"],\"repeat_penalty\":0}", .status = "400", .message = "`repeat_penalty` must be above 0 (1: no penalty)" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[]}", .status = "400", .message = "`messages` must hold at least one message" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\"},{\"role\":\"robot\"}]}", .status = "400", .message = "`messages[1].role` must be `system`, `developer`, `user`, `assistant` or `tool`" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[\"hi\"]}", .status = "400", .message = "`messages[0].role` must be `system`, `developer`, `user`, `assistant` or `tool`" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"audio\"}]}]}", .status = "400", .message = "`messages[0].content` must be a string, null or a list of `text`, `image_url` or `image` parts, each with the member its type names" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"}]}]}", .status = "400", .message = "`messages[0].content` must be a string, null or a list of `text`, `image_url` or `image` parts, each with the member its type names" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\"},{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":\"{\"}}]}]}", .status = "400", .message = "`messages[1].tool_calls`: a call's `arguments` must be a JSON object, or a string that holds one, nested at most 512 levels deep" },
        .{ .path = "/completion", .body = "{\"prompt\":[1],\"n_predict\":\"9\"}", .status = "400", .message = "`n_predict` must be a whole number, not a string" },
        .{ .path = "/completion", .body = "{\"prompt\":[1],\"repeat_penalty\":0}", .status = "400", .message = "`repeat_penalty` must be above 0 (1: no penalty)" },
        .{ .path = "/completion", .body = "{\"prompt\":[1],\"dry_base\":[]}", .status = "400", .message = "`dry_base` must be a number, not a list" },
        .{ .path = "/completion", .body = "{\"prompt\":[1],\"logit_bias\":[[5,1e39]]}", .status = "400", .message = "`logit_bias` must be a list of [token id, bias or false]" },
        .{ .path = "/tokenize", .body = "{\"content\":\"a\",\"parse_special\":0}", .status = "400", .message = "`parse_special` must be true or false, not a number" },
        // Past the context: refused without a wait for the engine (another request has this server's engine).
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"" ++ @as([200]u8, @splat('a')) ++ "\"}]}", .status = "400", .message = "the prompt is 262 tokens, the context 200 (--ctx)" },
        .{ .path = "/completion", .body = "{\"prompt\":[1" ++ @as(*const [400]u8, @ptrCast(&@as([200][2]u8, @splat(",1".*)))) ++ "]}", .status = "400", .message = "request (201 tokens) exceeds the available context size (200 tokens), try increasing it" },
        .{ .path = "/tokenize", .body = "{\"content\":7}", .status = "400", .message = "`content` must be a string" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[],\"tools\":" ++ testNest(600) ++ "}", .status = "400", .message = "request body nests deeper than 512 levels" },
    };
    for (cases) |case| {
        var p = try http.testPair();
        defer _ = c.close(p.client);
        var head: [2048]u8 = undefined;
        const text = try std.fmt.bufPrint(&head, "{s} {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{
            case.method, case.path, p.port, case.body.len, case.body,
        });
        _ = c.send(p.client, text.ptr, text.len, 0);
        server.handle(&p.conn);
        p.conn.release();
        _ = c.close(p.conn.fd);
        var reply: [2048]u8 = undefined;
        var got: usize = 0;
        while (got < reply.len) {
            const n = c.recv(p.client, reply[got..].ptr, reply.len - got, 0);
            if (n <= 0) break;
            got += @intCast(n);
        }
        const all = reply[0..got];
        errdefer std.debug.print("{s} {s}: {s}\n", .{ case.method, case.path, all });
        try std.testing.expect(std.mem.startsWith(u8, all, "HTTP/1.1 "));
        try std.testing.expectEqualStrings(case.status, all[9..12]);
        const body = all[(std.mem.indexOf(u8, all, "\r\n\r\n") orelse return error.NoBody) + 4 ..];
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const parsed = try std.json.parseFromSliceLeaky(Value, arena.allocator(), body, .{});
        const err = field(parsed, "error").?;
        try std.testing.expectEqualStrings(case.message, string(field(err, "message")).?);
        try std.testing.expectEqualStrings("invalid_request_error", string(field(err, "type")).?);
    }
}

/// The status line and the body of the server's answer to a POST of `{}` to `path`.
fn testAsk(server: *Server, path: []const u8, to: []u8) ![]const u8 {
    const c = std.c;
    var p = try http.testPair();
    defer _ = c.close(p.client);
    try http.testPost(p.client, p.port, path, 2, "{}");
    server.handle(&p.conn);
    p.conn.release();
    _ = c.close(p.conn.fd);
    var got: usize = 0;
    while (got < to.len) {
        const n = c.recv(p.client, to[got..].ptr, to.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    return to[0..got];
}

/// A server on a folder of conversations, over a small model in memory.
const TestLife = struct {
    md: model.Model,
    server: Server,

    /// A server on `folder` with `count` slots, as its start leaves it.
    fn start(r: *@This(), in: *disk.Folder, count: usize) !void {
        r.md = try state.diskModel();
        r.server = .{ .tok = undefined, .md = &r.md, .cache = .{ .md = &r.md, .interval = 8192, .count = count }, .folder = in, .model_name = "", .temperature = 0, .top_k = 0, .top_p = 1, .eos = undefined };
        // A picture is taken up only where there is a tower; nothing here looks into it.
        r.server.tower = @ptrFromInt(@alignOf(vision.Tower));
        r.server.restore(in);
    }

    fn stop(r: *@This()) void {
        r.server.end(r.server.folder.?);
        http.ending.store(false, .release);
        r.free();
    }

    fn free(r: *@This()) void {
        state.freeDisk(&r.md, &r.server.cache);
    }

    fn held(r: *@This()) usize {
        return if (r.server.cache.slots[1]) |s| s.st.ids.items.len else 0;
    }
};

test "conversations on disk: saved on request and at the end, erased on request, and no file lost that was not taken up" {
    const t = std.testing;
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    var folder = try state.diskFolder(&dir);
    defer folder.close();
    var buf: [2048]u8 = undefined;
    const talk = state.disk_talk.len;
    var r: TestLife = undefined;

    // Saved by request, once; then again, as the file went away.
    try r.start(&folder, 4);
    _ = try state.diskSlot(&r.md, &r.server.cache, &state.disk_talk);
    for ([_]bool{ true, false, true }) |writes| {
        const answer = try testAsk(&r.server, "/slots/1/save", &buf);
        try t.expect(std.mem.startsWith(u8, answer, "HTTP/1.1 200"));
        try t.expect(std.mem.indexOf(u8, answer, "{\"saved\":true,\"tokens\":19,") != null);
        try t.expectEqual(!writes, std.mem.indexOf(u8, answer, "\"bytes_written\":0,") != null);
        try t.expect(try folder.has(1));
        if (!writes) _ = try folder.remove(1);
    }
    // At the end too, and there for the next start.
    _ = try folder.remove(1);
    r.stop();
    try r.start(&folder, 4);
    try t.expectEqual(talk, r.held());

    // The GPU failed in a request and the slot is emptied: the last good file stays.
    r.server.cache.slots[1].?.spoiled = true;
    r.stop();
    try t.expect(try folder.has(1));

    // A server of other options, and one of fewer slots, that end with nothing of their own.
    folder.identity[0] ^= 1;
    try r.start(&folder, 4);
    try t.expectEqual(0, r.held());
    r.stop();
    folder.identity[0] ^= 1;
    try r.start(&folder, 1);
    r.stop();
    try r.start(&folder, 4);
    try t.expectEqual(talk, r.held());
    r.stop();

    // Another server's own conversation takes the slot's file.
    folder.identity[0] ^= 1;
    try r.start(&folder, 4);
    try t.expect(r.server.left[1]);
    _ = try state.diskSlot(&r.md, &r.server.cache, &.{ 1, 2, 3 });
    r.stop();
    try r.start(&folder, 4);
    try t.expect(!r.server.left[1]);
    try t.expectEqual(3, r.held());

    // Erased, it is gone from the disk, and stays gone; so is a file that was not taken up.
    for (0..2) |_| {
        try t.expect(try folder.has(1));
        const answer = try testAsk(&r.server, "/slots/1/erase", &buf);
        try t.expect(std.mem.endsWith(u8, answer, "{\"erased\":true}"));
        try t.expectEqual(0, r.held());
        try t.expect(!try folder.has(1));
        r.stop();
        try t.expect(!try folder.has(1));
        try r.start(&folder, 4);
        _ = try state.diskSlot(&r.md, &r.server.cache, &.{ 1, 2, 3 });
        r.stop();
        folder.identity[0] ^= 1;
        try r.start(&folder, 4);
        try t.expectEqual(0, r.held());
    }
    r.free();
}

test "a server that ends saves its sound conversations, also with a GPU that fails and a slot that cannot be mended" {
    const t = std.testing;
    const host = @import("host.zig");
    for ([_]bool{ false, true }) |hangs| {
        var dir = t.tmpDir(.{});
        defer dir.cleanup();
        var folder = try state.diskFolder(&dir);
        defer folder.close();
        var buf: [2048]u8 = undefined;
        const talk = &state.disk_talk;
        var r: TestLife = undefined;
        try r.start(&folder, 4);
        const slots = &r.server.cache.slots;
        // Slot 0: a conversation. Slot 2: one whose reply was cut in a wide round, behind the state after 18 of its tokens.
        for ([_]usize{ 0, 2 }) |at| {
            _ = try state.diskSlot(&r.md, &r.server.cache, talk);
            slots[at] = slots[1];
            slots[1] = null;
        }
        const saved = try model.Recurrent.init(&r.md);
        defer saved.gdn.deinit();
        defer saved.hist.deinit();
        @memset(saved.gdn.bytes(), 0x21);
        @memset(saved.hist.bytes(), 0x43);
        slots[2].?.wide_from = 18;
        slots[2].?.wide_save = saved;
        // Slot 1: on disk with 3 tokens; it went on, and a request in it failed.
        _ = try state.diskSlot(&r.md, &r.server.cache, talk[0..3]);
        try t.expectStringStartsWith(try testAsk(&r.server, "/slots/1/save", &buf), "HTTP/1.1 200");
        slots[1].?.used += 1;
        slots[1].?.spoiled = true;

        host.fails = true;
        host.hangs = hangs;
        r.stop();
        host.fails = false;
        host.hangs = false;

        try r.start(&folder, 4);
        defer r.free();
        try t.expectEqualSlices(u32, talk, (slots[0] orelse return error.NotSaved).st.ids.items);
        try t.expectEqualSlices(u32, talk[0..3], slots[1].?.st.ids.items);
        const back = &(slots[2] orelse return error.NotSaved).st;
        try t.expectEqualSlices(u32, talk[0..18], back.ids.items);
        try t.expectEqual(0, back.cur);
        try t.expectEqualSlices(u8, saved.gdn.bytes(), back.gdn.bytes()[0..saved.gdn.len()]);
        try t.expectEqualSlices(u8, saved.hist.bytes(), back.hist.bytes()[0..saved.hist.len()]);
        try t.expect(slots[3] == null);
    }
}

test "a server that ends does not cut its save short for one GPU failure too many" {
    // Of the server nothing but the count runs. A process that ended here would fail the tests with status 75.
    var server: Server = undefined;
    server.gpu_failures = .{};
    http.ending.store(true, .release);
    defer http.ending.store(false, .release);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for (0..GpuFailures.most) |_| {
        var p = try http.testPair();
        defer _ = std.c.close(p.client);
        defer _ = std.c.close(p.conn.fd);
        server.failed(&p.conn, arena.allocator(), error.GpuCommandFailed);
    }
}

/// `n` arrays, one inside the next.
fn testNest(comptime n: usize) *const [2 * n]u8 {
    const nest = comptime blk: {
        var s: [2 * n]u8 = undefined;
        @memset(s[0..n], '[');
        @memset(s[n..], ']');
        break :blk s;
    };
    return &nest;
}

test "nesting and values are counted over arrays and objects, not over what strings hold" {
    const all = std.math.maxInt(usize);
    try std.testing.expectEqual(null, chat.unfit("{\"a\":[[1],{\"b\":[]}]}", 4, all));
    try std.testing.expectEqual(.deep, chat.unfit("{\"a\":[[1],{\"b\":[]}]}", 3, all));
    try std.testing.expectEqual(null, chat.unfit("[\"[[[[\\\"[[[[\"]", 1, all));
    try std.testing.expectEqual(.deep, chat.unfit("[\"\\\\\",[[]]]", 2, all));
    try std.testing.expectEqual(null, chat.unfit("]]]][[", 2, all));
    try std.testing.expectEqual(null, chat.unfit("{\"a\":[1,2,3],\"b\":\",,[[\\\",,\"}", 2, 5));
    try std.testing.expectEqual(.many, chat.unfit("{\"a\":[1,2,3],\"b\":0}", 2, 4));
}

test "a body of more values than a context has ids is refused before it is parsed" {
    // Of the server nothing but the refusal runs.
    var server: Server = undefined;
    var p = try http.testPair();
    defer _ = std.c.close(p.client);
    const zeros = try std.testing.allocator.alloc(u8, 2 * chat.max_values);
    defer std.testing.allocator.free(zeros);
    for (zeros, 0..) |*b, i| b.* = if (i % 2 == 0) '0' else ',';
    const body = try std.mem.concat(std.testing.allocator, u8, &.{ "{\"content\":[", zeros, "0]}" });
    defer std.testing.allocator.free(body);
    // More than the socket holds: sent beside the read.
    const sender = try std.Thread.spawn(.{}, struct {
        fn send(client: std.c.fd_t, port: u16, text: []const u8) void {
            http.testPost(client, port, "/tokenize", text.len, text) catch {};
        }
    }.send, .{ p.client, p.port, body });
    server.handle(&p.conn);
    p.conn.release();
    sender.join();
    _ = std.c.close(p.conn.fd);
    var reply: [512]u8 = undefined;
    const n = std.c.recv(p.client, &reply, reply.len, 0);
    try std.testing.expect(n > 0);
    try std.testing.expectStringStartsWith(reply[0..@intCast(n)], "HTTP/1.1 400 ");
    _ = std.mem.indexOf(u8, reply[0..@intCast(n)], "request body holds more than 2097152 values") orelse {
        const more = std.c.recv(p.client, &reply, reply.len, 0);
        try std.testing.expect(more > 0 and std.mem.indexOf(u8, reply[0..@intCast(more)], "request body holds more than 2097152 values") != null);
    };
}

test "a body at the nesting limit is written back as JSON on a server thread's stack" {
    const Deep = struct {
        fn dump(ok: *bool) void {
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const body = testNest(chat.max_nesting);
            const v = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return;
            var out: std.ArrayList(u8) = .empty;
            chat.pyDumps(a, &out, v) catch return;
            ok.* = std.mem.eql(u8, out.items, body);
        }
    };
    var ok = false;
    // The http server's threads take std.Thread's default stack, as this one does.
    const t = try std.Thread.spawn(.{}, Deep.dump, .{&ok});
    t.join();
    try std.testing.expect(ok);
}

/// A parser holding a finished reply's parts, as `Reply` reads them (no tokenizer: `Reply` never feeds it).
/// `field` takes a JSON null for a missing member, so the tests below read nulls with `object.get`.
fn testParsed(a: std.mem.Allocator, reasoning: []const u8, content: []const u8, calls: []const chat.Call) !chat.Parser {
    var p: chat.Parser = .{ .gpa = a, .tok = undefined, .tools = &.{}, .stops = &.{}, .mode = .content, .think = 0, .think_end = 0, .call = 0, .call_end = 0 };
    try p.reasoning.appendSlice(a, reasoning);
    try p.content.appendSlice(a, content);
    try p.calls.appendSlice(a, calls);
    return p;
}

const test_head = "\"id\":\"chatcmpl-0000002a\",\"created\":1,\"model\":\"m\"";
const test_calls = [_]chat.Call{ .{ .name = "read_file", .arguments = "{\"path\":\"a.txt\"}" }, .{ .name = "run", .arguments = "{\"cmd\":[\"ls\",\"-l\"]}" } };

test "a stream, as docs/API.md lists it: role, thought, answer, one whole call a chunk, the finish with timings, usage, [DONE]" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    defer _ = std.c.close(fds[1]);
    var conn = http.Conn{ .fd = fds[0] };
    var reply = Reply{ .a = a, .conn = &conn, .head = test_head, .call_id = 0x2a };
    try reply.chunk("\"role\":\"assistant\",\"content\":\"\"", null);
    const p = try testParsed(a, "Look first.", "Reading it.", &test_calls);
    try reply.send(&p);
    try reply.end(&p, "tool_calls", "\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":9,\"total_tokens\":14}", "\"timings\":{\"predicted_n\":10}", true);
    _ = std.c.close(fds[0]);

    var all: std.ArrayList(u8) = .empty;
    var got: [4096]u8 = undefined;
    while (true) {
        const n = std.c.recv(fds[1], &got, got.len, 0);
        if (n <= 0) break;
        try all.appendSlice(a, got[0..@intCast(n)]);
    }
    var chunks: std.ArrayList(Value) = .empty;
    var events = std.mem.splitSequence(u8, all.items, "\n\n");
    var done = false;
    while (events.next()) |e| {
        if (e.len == 0) continue;
        try std.testing.expect(std.mem.startsWith(u8, e, "data: "));
        try std.testing.expect(!done);
        if (std.mem.eql(u8, e, "data: [DONE]")) {
            done = true;
            continue;
        }
        try std.testing.expect(std.mem.indexOfScalar(u8, e, '\n') == null);
        const v = try std.json.parseFromSliceLeaky(Value, a, e["data: ".len..], .{});
        try std.testing.expectEqualStrings("chatcmpl-0000002a", string(field(v, "id")).?);
        try std.testing.expectEqualStrings("m", string(field(v, "model")).?);
        try std.testing.expectEqualStrings("chat.completion.chunk", string(field(v, "object")).?);
        try std.testing.expect(field(v, "created") != null);
        try chunks.append(a, v);
    }
    try std.testing.expect(done);
    // role, thought, answer, two calls, the finish, usage.
    try std.testing.expectEqual(@as(usize, 7), chunks.items.len);
    const delta = struct {
        fn of(v: Value) Value {
            return field(field(v, "choices").?.array.items[0], "delta").?;
        }
        fn finish(v: Value) Value {
            return field(v, "choices").?.array.items[0].object.get("finish_reason").?;
        }
    };
    try std.testing.expectEqualStrings("assistant", string(field(delta.of(chunks.items[0]), "role")).?);
    try std.testing.expectEqualStrings("Look first.", string(field(delta.of(chunks.items[1]), "reasoning_content")).?);
    try std.testing.expectEqualStrings("Reading it.", string(field(delta.of(chunks.items[2]), "content")).?);
    var ids: [2][]const u8 = undefined;
    for (chunks.items[3..5], 0..) |v, i| {
        const calls = field(delta.of(v), "tool_calls").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqual(@as(i64, @intCast(i)), calls[0].object.get("index").?.integer);
        try std.testing.expectEqualStrings("function", string(field(calls[0], "type")).?);
        ids[i] = string(field(calls[0], "id")).?;
        try std.testing.expect(std.mem.startsWith(u8, ids[i], "call_"));
        const function = field(calls[0], "function").?;
        try std.testing.expectEqualStrings(test_calls[i].name, string(field(function, "name")).?);
        // The arguments are a JSON string that holds the whole object.
        const args = string(field(function, "arguments")).?;
        try std.testing.expectEqualStrings(test_calls[i].arguments, args);
        _ = try std.json.parseFromSliceLeaky(Value, a, args, .{});
    }
    try std.testing.expect(!std.mem.eql(u8, ids[0], ids[1]));
    for (chunks.items[0..5]) |v| try std.testing.expect(delta.finish(v) == .null);
    const last = chunks.items[5];
    try std.testing.expectEqual(@as(usize, 0), delta.of(last).object.count());
    try std.testing.expectEqualStrings("tool_calls", delta.finish(last).string);
    try std.testing.expect(field(last, "timings") != null);
    try std.testing.expect(field(last, "usage") == null);
    const usage = chunks.items[6];
    try std.testing.expectEqual(@as(usize, 0), field(usage, "choices").?.array.items.len);
    try std.testing.expectEqual(@as(f64, 14), number(field(field(usage, "usage").?, "total_tokens")).?);
}

test "a body without a stream, as docs/API.md shows it: null content beside calls, calls without index, usage and timings" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const usage = "\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":9,\"total_tokens\":14}";
    const timings = "\"timings\":{\"predicted_n\":10}";
    {
        var reply = Reply{ .a = a, .conn = null, .head = test_head, .call_id = 0x2a };
        const p = try testParsed(a, "Look first.", "", &test_calls);
        try reply.end(&p, "tool_calls", usage, timings, false);
        const v = try std.json.parseFromSliceLeaky(Value, a, reply.buf.items, .{});
        try std.testing.expectEqualStrings("chat.completion", string(field(v, "object")).?);
        try std.testing.expectEqualStrings("chatcmpl-0000002a", string(field(v, "id")).?);
        const choice = field(v, "choices").?.array.items[0];
        try std.testing.expectEqual(@as(i64, 0), choice.object.get("index").?.integer);
        try std.testing.expectEqualStrings("tool_calls", string(field(choice, "finish_reason")).?);
        const message = field(choice, "message").?;
        try std.testing.expectEqualStrings("assistant", string(field(message, "role")).?);
        try std.testing.expect(message.object.get("content").? == .null);
        try std.testing.expectEqualStrings("Look first.", string(field(message, "reasoning_content")).?);
        const calls = field(message, "tool_calls").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), calls.len);
        for (calls, test_calls) |c, want| {
            try std.testing.expect(c.object.get("index") == null);
            try std.testing.expectEqualStrings("function", string(field(c, "type")).?);
            try std.testing.expectEqualStrings(want.arguments, string(field(field(c, "function").?, "arguments")).?);
        }
        try std.testing.expect(field(v, "usage") != null);
        try std.testing.expect(field(v, "timings") != null);
    }
    {
        // Text only: content is the text, no reasoning_content and no tool_calls member.
        var reply = Reply{ .a = a, .conn = null, .head = test_head, .call_id = 0x2b };
        const p = try testParsed(a, "", "2, 3 and 5.", &.{});
        try reply.end(&p, "stop", usage, timings, false);
        const v = try std.json.parseFromSliceLeaky(Value, a, reply.buf.items, .{});
        const message = field(field(v, "choices").?.array.items[0], "message").?;
        try std.testing.expectEqualStrings("2, 3 and 5.", string(field(message, "content")).?);
        try std.testing.expect(field(message, "reasoning_content") == null);
        try std.testing.expect(field(message, "tool_calls") == null);
    }
}

test "errors, as docs/API.md shows them: the OpenAI shape with its status, or one event once a stream has started" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |streaming| {
        var fds: [2]std.c.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
        defer _ = std.c.close(fds[1]);
        var conn = http.Conn{ .fd = fds[0] };
        if (streaming) conn.sseStart();
        fail(&conn, a, 400, "context_length_exceeded", "the prompt is \"long\"");
        fail(&conn, a, 500, null, "OutOfMemory");
        _ = std.c.close(fds[0]);
        var all: std.ArrayList(u8) = .empty;
        var got: [4096]u8 = undefined;
        while (true) {
            const n = std.c.recv(fds[1], &got, got.len, 0);
            if (n <= 0) break;
            try all.appendSlice(a, got[0..@intCast(n)]);
        }
        const text = all.items;
        // Two bodies, each `{"error":{message,type,code}}`.
        var bodies: [2][]const u8 = undefined;
        if (streaming) {
            try std.testing.expect(std.mem.startsWith(u8, text, "HTTP/1.1 200 OK\r\n"));
            var events = std.mem.splitSequence(u8, text[std.mem.indexOf(u8, text, "\r\n\r\n").? + 4 ..], "\n\n");
            for (&bodies) |*b| b.* = events.next().?["data: ".len..];
        } else {
            try std.testing.expect(std.mem.startsWith(u8, text, "HTTP/1.1 400 "));
            try std.testing.expect(std.mem.indexOf(u8, text, "HTTP/1.1 500 ") != null);
            var at: usize = 0;
            for (&bodies) |*b| {
                const start = std.mem.indexOfPos(u8, text, at, "\r\n\r\n").? + 4;
                const end = std.mem.indexOfPos(u8, text, start, "HTTP/1.1 ") orelse text.len;
                b.* = text[start..end];
                at = end;
            }
        }
        const wants = [_]struct { message: []const u8, type: []const u8, code: ?[]const u8 }{
            .{ .message = "the prompt is \"long\"", .type = "invalid_request_error", .code = "context_length_exceeded" },
            .{ .message = "OutOfMemory", .type = "server_error", .code = null },
        };
        for (bodies, wants) |b, want| {
            const e = field(try std.json.parseFromSliceLeaky(Value, a, b, .{}), "error").?;
            try std.testing.expectEqualStrings(want.message, string(field(e, "message")).?);
            try std.testing.expectEqualStrings(want.type, string(field(e, "type")).?);
            if (want.code) |code| try std.testing.expectEqualStrings(code, string(field(e, "code")).?) else try std.testing.expect(e.object.get("code").? == .null);
        }
    }
}

test "GET /v1/models and /health answer with the shapes docs/API.md shows" {
    const c = std.c;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var server: Server = undefined;
    server.tower = null;
    server.model_name = "Qwen \"4\"";
    for ([_][]const u8{ "/v1/models", "/health" }) |path| {
        var p = try http.testPair();
        defer _ = c.close(p.client);
        var head: [256]u8 = undefined;
        const text = try std.fmt.bufPrint(&head, "GET {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{ path, p.port });
        _ = c.send(p.client, text.ptr, text.len, 0);
        server.handle(&p.conn);
        p.conn.release();
        _ = c.close(p.conn.fd);
        var reply: [2048]u8 = undefined;
        var got: usize = 0;
        while (got < reply.len) {
            const n = c.recv(p.client, reply[got..].ptr, reply.len - got, 0);
            if (n <= 0) break;
            got += @intCast(n);
        }
        const all = reply[0..got];
        try std.testing.expect(std.mem.startsWith(u8, all, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, all, "Content-Type: application/json\r\n") != null);
        const v = try std.json.parseFromSliceLeaky(Value, a, all[std.mem.indexOf(u8, all, "\r\n\r\n").? + 4 ..], .{});
        if (std.mem.eql(u8, path, "/health")) {
            try std.testing.expectEqualStrings("ok", string(field(v, "status")).?);
            try std.testing.expect(v.object.get("images").? == .bool and !v.object.get("images").?.bool);
            continue;
        }
        try std.testing.expectEqualStrings("list", string(field(v, "object")).?);
        const m = field(v, "data").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), m.len);
        try std.testing.expectEqualStrings("Qwen \"4\"", string(field(m[0], "id")).?);
        try std.testing.expectEqualStrings("model", string(field(m[0], "object")).?);
        try std.testing.expectEqualStrings("permalloy", string(field(m[0], "owned_by")).?);
        try std.testing.expect(m[0].object.get("created").? == .integer);
    }
}
