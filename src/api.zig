//! The OpenAI-compatible surface: `POST /v1/chat/completions` (stream and non-stream), `GET /v1/models`,
//! `GET /health`; and llama-server's token-id surface: `POST /completion`, `POST /tokenize`. One generation runs at
//! a time; other requests wait on the engine lock.
const std = @import("std");
const http = @import("http.zig");
const os = @import("os.zig");
const chat = @import("chat.zig");
const model = @import("model.zig");
const state = @import("state.zig");
const sample = @import("sample.zig");
const vision = if (@import("gpu.zig").is_cuda) @import("vision_none.zig") else @import("vision.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Value = std.json.Value;

/// `top_logprobs` at most (OpenAI's own limit).
const max_top_logprobs = 20;
/// Images whose rows stay at hand: one more drops the one unused longest.
const images_kept = 32;
/// The 400s of a request with images, the same on both endpoints.
const no_tower = "images need the model's vision tower: start mote with --mmproj";
const bad_image = "an image must be a base64 `data:` URL of a picture ImageIO reads";
const too_large = std.fmt.comptimePrint("a picture may be at most {d} pixels on a side and {d} pixels in all", .{ vision.max_side, vision.max_decoded });

/// The 400 for a request whose pictures `see` refused with `e`; null: `e` is the server's, not the request's.
fn refusal(e: anyerror) ?[]const u8 {
    return switch (e) {
        error.OutOfMemory, error.GpuCommandFailed => null,
        error.NoVisionTower => no_tower,
        error.ImageTooLarge => too_large,
        else => bad_image,
    };
}

/// `GET /health` once the model has loaded: `images` is whether requests may hold pictures (a vision tower loaded).
fn health(images: bool) []const u8 {
    return if (images) "{\"status\":\"ok\",\"images\":true}" else "{\"status\":\"ok\",\"images\":false}";
}

/// A `/completion` request's pictures, or why they are refused.
const Pictures = union(enum) { ok: []const Value, bad: []const u8 };

/// The pictures of the `/completion` request `root`: its `multimodal_data`, a list of base64 `data:` URLs, one an
/// `<|image_pad|>` id of the prompt `ids`, in prompt order. No field, null or an empty list: none, and the prompt
/// is ids alone (a pad id in it stays a token, as before the field). `tower`: the server has a vision tower;
/// `image_pad` is the pad's id then.
fn picturesOf(a: std.mem.Allocator, root: Value, tower: bool, image_pad: u32, ids: []const u32) !Pictures {
    const list: []const Value = switch (field(root, "multimodal_data") orelse .null) {
        .null => &.{},
        .array => |many| many.items,
        else => return .{ .bad = "`multimodal_data` must be a list of base64 `data:` URLs" },
    };
    if (list.len == 0) return .{ .ok = &.{} };
    if (!tower) return .{ .bad = no_tower };
    var pads: usize = 0;
    for (ids) |id| pads += @intFromBool(id == image_pad);
    if (pads != list.len) return .{ .bad = try std.fmt.allocPrint(a, "`multimodal_data` holds {d} images and the prompt {d} `<|image_pad|>` tokens: one image a pad, in prompt order", .{ list.len, pads }) };
    return .{ .ok = list };
}

pub const Server = struct {
    tok: *const Tokenizer,
    md: *model.Model,
    /// What makes an image the trunk's rows, where the server has the model's vision tower.
    tower: ?*vision.Tower = null,
    cache: state.Cache,
    model_name: []const u8,
    /// Sampling where a request does not say: the model's own (GGUF `general.sampling.*`).
    temperature: f32,
    top_k: usize,
    top_p: f32,
    /// The tokens that end a reply.
    eos: [2]u32,
    lock: os.Mutex = .{},
    requests: u64 = 0,

    pub fn handle(self: *Server, conn: *http.Conn) void {
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const req = conn.read(a) catch |e| return switch (e) {
            error.ConnectionClosed => {},
            error.LengthRequired => fail(conn, a, 411, null, "a Content-Length is required"),
            error.BodyTooLarge => fail(conn, a, 413, null, "request body too large"),
            else => fail(conn, a, 400, null, "malformed request"),
        };
        const get = std.mem.eql(u8, req.method, "GET");
        if (get and std.mem.eql(u8, req.path, "/health")) return conn.respond(200, "application/json", health(self.tower != null));
        if (get and std.mem.eql(u8, req.path, "/v1/models")) {
            var body: std.ArrayList(u8) = .empty;
            body.appendSlice(a, "{\"object\":\"list\",\"data\":[{\"id\":") catch return;
            http.jsonString(a, &body, self.model_name) catch return;
            body.appendSlice(a, ",\"object\":\"model\",\"owned_by\":\"mote\"}]}") catch return;
            return conn.respond(200, "application/json", body.items);
        }
        if (std.mem.eql(u8, req.path, "/v1/chat/completions")) {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            return self.chatCompletions(conn, a, req.body) catch |e| fail(conn, a, 500, null, @errorName(e));
        }
        if (std.mem.eql(u8, req.path, "/completion") or std.mem.eql(u8, req.path, "/completions")) {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            return self.completion(conn, a, req.body) catch |e| fail(conn, a, 500, null, @errorName(e));
        }
        if (std.mem.eql(u8, req.path, "/tokenize")) {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            return self.tokenize(conn, a, req.body) catch |e| fail(conn, a, 500, null, @errorName(e));
        }
        fail(conn, a, 404, null, "no such endpoint");
    }

    fn chatCompletions(self: *Server, conn: *http.Conn, a: std.mem.Allocator, body: []const u8) !void {
        const root = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return fail(conn, a, 400, null, "request body is not valid JSON");
        if (root != .object) return fail(conn, a, 400, null, "request body must be a JSON object");
        const messages = field(root, "messages") orelse return fail(conn, a, 400, null, "`messages` is required");
        if (messages != .array) return fail(conn, a, 400, null, "`messages` must be an array");
        // What Mote does not do is refused, not ignored: several choices, and output constrained to JSON.
        if ((number(field(root, "n")) orelse 1) != 1) return fail(conn, a, 400, null, "`n` must be 1");
        if (string(field(field(root, "response_format") orelse .null, "type"))) |format| {
            if (!std.mem.eql(u8, format, "text")) return fail(conn, a, 400, null, "`response_format` is not supported");
        }
        const no_tools = std.mem.eql(u8, string(field(root, "tool_choice")) orelse "", "none");
        const one_call = !(boolean(field(root, "parallel_tool_calls")) orelse true);
        const tools: []const Value = if (field(root, "tools")) |t| (if (t == .array and !no_tools) t.array.items else &.{}) else &.{};
        const stream = boolean(field(root, "stream")) orelse false;
        const include_usage = boolean(field(field(root, "stream_options") orelse .null, "include_usage")) orelse false;
        const effort = effortOf(root);
        const limit: usize = if (number(field(root, "max_completion_tokens")) orelse number(field(root, "max_tokens"))) |n| @intFromFloat(@max(0, n)) else std.math.maxInt(usize);
        const top_logprobs: ?usize = if (boolean(field(root, "logprobs")) orelse false)
            @intFromFloat(std.math.clamp(number(field(root, "top_logprobs")) orelse 0, 0, max_top_logprobs))
        else
            null;
        var stops: std.ArrayList([]const u8) = .empty;
        if (field(root, "stop")) |s| switch (s) {
            .string => |one| try stops.append(a, one),
            .array => |many| for (many.items) |one| try stops.append(a, string(one) orelse continue),
            else => {},
        };

        var ids: std.ArrayList(u32) = .empty;
        var images: std.ArrayList(Value) = .empty;
        const renderer = chat.Renderer{ .gpa = a, .tok = self.tok, .out = &ids, .images = &images };
        renderer.render(messages.array.items, tools, effort) catch |e| return switch (e) {
            error.OutOfMemory => e,
            else => fail(conn, a, 400, null, @errorName(e)),
        };

        self.lock.lock();
        defer self.lock.unlock();
        if (conn.gone()) return;
        self.requests += 1;
        if (images.items.len > 0) self.see(a, &ids, images.items) catch |e| return if (refusal(e)) |text| fail(conn, a, 400, null, text) else e;
        if (ids.items.len >= self.md.ctx) {
            const text = try std.fmt.allocPrint(a, "the prompt is {d} tokens, the context {d} (--ctx)", .{ ids.items.len, self.md.ctx });
            return fail(conn, a, 400, "context_length_exceeded", text);
        }
        var head: std.ArrayList(u8) = .empty;
        try head.print(a, "\"id\":\"chatcmpl-{x:0>8}\",\"created\":{d},\"model\":", .{ self.requests, os.unixTime() });
        try http.jsonString(a, &head, self.model_name);
        var reply = Reply{ .a = a, .conn = if (stream) conn else null, .head = head.items, .call_id = self.requests };
        if (stream) {
            conn.sseStart();
            try reply.chunk("\"role\":\"assistant\",\"content\":\"\"", null);
        }

        var run = try self.start(ids.items, .{
            .temperature = @floatCast(number(field(root, "temperature")) orelse self.temperature),
            .top_k = @intFromFloat(@max(0, number(field(root, "top_k")) orelse @as(f64, @floatFromInt(self.top_k)))),
            .top_p = @floatCast(number(field(root, "top_p")) orelse self.top_p),
            .rng = .init(@intFromFloat(@abs(number(field(root, "seed")) orelse @as(f64, @floatFromInt(os.nowNs() % (1 << 52)))))),
        }, conn) orelse return;
        var parser = try chat.Parser.init(a, self.tok, tools, stops.items, effort != .off);
        while (run.made < limit) {
            const token = try run.next() orelse break;
            try parser.feed(token);
            if (top_logprobs) |n| try self.logprob(a, &reply.logprobs, &run.cands, run.lse, run.pick, n);
            try reply.send(&parser);
            if (parser.stopped or (one_call and parser.calls.items.len > 0)) {
                run.ended = true;
                break;
            }
            if (conn.gone()) return;
        }
        try parser.finish();
        const finish = if (!run.ended) "length" else if (parser.calls.items.len > 0) "tool_calls" else "stop";
        std.debug.print("request {d}: ", .{self.requests});
        run.log();

        const usage = try std.fmt.allocPrint(a, "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}", .{
            ids.items.len, run.made, ids.items.len + run.made, run.cached,
        });
        try reply.end(&parser, finish, usage, include_usage);
        if (!stream) conn.respond(200, "application/json", reply.buf.items);
    }

    /// llama-server's `POST /completion` over token ids, as its clients drive it: `prompt` a list of ids, the reply
    /// one id a chunk (`"tokens":[id]`, `"content":""`), and a last chunk with `stop_type` and `timings`. A reply that
    /// ends on a stop token sends that token in a chunk of its own first, as llama-server does.
    fn completion(self: *Server, conn: *http.Conn, a: std.mem.Allocator, body: []const u8) !void {
        const root = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return fail(conn, a, 400, null, "request body is not valid JSON");
        if (root != .object) return fail(conn, a, 400, null, "request body must be a JSON object");
        const vocab = self.md.hp.vocab;
        const listed = field(root, "prompt") orelse return fail(conn, a, 400, null, "`prompt` is required");
        if (listed != .array or listed.array.items.len == 0) return fail(conn, a, 400, null, "`prompt` must be a non-empty list of token ids");
        const ids = try a.alloc(u32, listed.array.items.len);
        // An id at or past the vocabulary would read past the embedding; bit 31 marks an image's rows.
        for (listed.array.items, ids, 0..) |v, *id, i| {
            if (v != .integer or v.integer < 0 or v.integer >= vocab) {
                return fail(conn, a, 400, null, try std.fmt.allocPrint(a, "`prompt[{d}]` is not a token id below {d}", .{ i, vocab }));
            }
            id.* = @intCast(v.integer);
        }
        // What Mote does not do is refused, not ignored.
        if (field(root, "json_schema") != null or nonEmpty(field(root, "grammar"))) return fail(conn, a, 400, null, "`json_schema` and `grammar` are not supported");
        if (nonEmpty(field(root, "stop"))) return fail(conn, a, 400, null, "`stop` words are not supported");
        if ((number(field(root, "n_probs")) orelse 0) > 0) return fail(conn, a, 400, null, "`n_probs` is not supported");
        const pictures = switch (try picturesOf(a, root, self.tower != null, self.md.image_pad, ids)) {
            .ok => |list| list,
            .bad => |text| return fail(conn, a, 400, null, text),
        };
        const stream = boolean(field(root, "stream")) orelse false;
        const n_predict = number(field(root, "n_predict")) orelse -1;
        const limit: usize = if (n_predict < 0) std.math.maxInt(usize) else @intFromFloat(n_predict);

        // The sampler chain. Without `samplers`, llama-server's default one less what Mote has not.
        var order: std.ArrayList(sample.Stage) = .empty;
        var penalties = field(root, "samplers") == null;
        if (field(root, "samplers")) |names| {
            if (names != .array) return fail(conn, a, 400, null, "`samplers` must be a list of names");
            for (names.array.items, 0..) |name_v, i| {
                const name = string(name_v) orelse return fail(conn, a, 400, null, "`samplers` must be a list of names");
                // Penalties change logits before any cut and any temperature only when they come first.
                if (std.mem.eql(u8, name, "penalties") and i == 0) {
                    penalties = true;
                    continue;
                }
                const stage = std.meta.stringToEnum(sample.Stage, name) orelse
                    return fail(conn, a, 400, null, try std.fmt.allocPrint(a, "sampler `{s}` is not supported here (supported: penalties first, then top_k, top_p, min_p, temperature)", .{name}));
                try order.append(a, stage);
            }
        } else try order.appendSlice(a, &.{ .top_k, .top_p, .min_p, .temperature });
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
                try bias.append(a, .{ .id = @intCast(id_v.integer), .by = by });
            }
        }
        const last_n = number(field(root, "repeat_last_n")) orelse 64;
        const penalty = Penalty{
            .last_n = if (!penalties) 0 else if (last_n < 0) self.md.ctx else @intFromFloat(last_n),
            .repeat = @floatCast(number(field(root, "repeat_penalty")) orelse 1),
            .frequency = @floatCast(number(field(root, "frequency_penalty")) orelse 0),
            .presence = @floatCast(number(field(root, "presence_penalty")) orelse 0),
        };

        self.lock.lock();
        defer self.lock.unlock();
        if (conn.gone()) return;
        self.requests += 1;
        // Each picture's `<|image_pad|>` becomes its rows, as in /v1/chat/completions: the prompt's length, cached
        // part and `tokens_evaluated` count them.
        var prompt: []const u32 = ids;
        if (pictures.len > 0) {
            var seen: std.ArrayList(u32) = .fromOwnedSlice(ids);
            self.see(a, &seen, pictures) catch |e| return if (refusal(e)) |text| fail(conn, a, 400, null, text) else e;
            prompt = seen.items;
        }
        if (prompt.len >= self.md.ctx) {
            const text = try std.fmt.allocPrint(a, "request ({d} tokens) exceeds the available context size ({d} tokens), try increasing it", .{ prompt.len, self.md.ctx });
            return fail(conn, a, 400, "exceed_context_size_error", text);
        }
        if (stream) conn.sseStart();
        var run = try self.start(prompt, .{
            .temperature = @floatCast(number(field(root, "temperature")) orelse self.temperature),
            .top_k = @intFromFloat(@max(0, number(field(root, "top_k")) orelse @as(f64, @floatFromInt(self.top_k)))),
            .top_p = @floatCast(number(field(root, "top_p")) orelse self.top_p),
            .min_p = @floatCast(number(field(root, "min_p")) orelse 0),
            .order = order.items,
            .rng = .init(@intFromFloat(@abs(number(field(root, "seed")) orelse @as(f64, @floatFromInt(os.nowNs() % (1 << 52)))))),
        }, conn) orelse return;
        run.whole = true;
        run.bias = bias.items;
        run.penalty = penalty;
        run.a = a;

        var made: std.ArrayList(u32) = .empty;
        var buf: std.ArrayList(u8) = .empty;
        while (run.made < limit) {
            const token = try run.next() orelse break;
            if (stream) {
                buf.clearRetainingCapacity();
                try buf.print(a, "{{\"tokens\":[{d}],\"content\":\"\",\"stop\":false}}", .{token});
                conn.event(buf.items);
            } else try made.append(a, token);
            if (conn.gone()) return;
        }
        // The stop token goes out as llama-server sends it: a chunk of its own, then the last one.
        if (run.stop_token) |token| {
            if (stream) {
                buf.clearRetainingCapacity();
                try buf.print(a, "{{\"tokens\":[{d}],\"content\":\"\",\"stop\":false}}", .{token});
                conn.event(buf.items);
            } else try made.append(a, token);
        }
        std.debug.print("request {d}: ", .{self.requests});
        run.log();

        buf.clearRetainingCapacity();
        try buf.appendSlice(a, "{\"tokens\":[");
        for (made.items, 0..) |t, i| try buf.print(a, "{s}{d}", .{ if (i > 0) "," else "", t });
        const predicted = run.made + @intFromBool(run.stop_token != null);
        const predicted_ms = os.msSince(run.clock);
        try buf.print(a, "],\"content\":\"\",\"stop\":true,\"stop_type\":\"{s}\",\"tokens_evaluated\":{d},\"timings\":{{\"cache_n\":{d},\"prompt_n\":{d},\"prompt_ms\":{d:.3},\"prompt_per_second\":{d:.3},\"predicted_n\":{d},\"predicted_ms\":{d:.3},\"predicted_per_second\":{d:.3}", .{
            if (run.stop_token != null) "eos" else "limit", prompt.len,                run.cached,
            run.prompt - run.cached,                       run.prompt_ms,               run.prefill_rate,
            predicted,                                     predicted_ms,                @as(f64, @floatFromInt(predicted)) * 1000 / @max(predicted_ms, 1e-3),
        });
        // draft_n: draft rows this reply verified (a token was sampled at a row with a draft behind it);
        // draft_n_accepted: those whose token was the draft, a stop token included. Rows drafted but never reached
        // (after a rejection, or when the reply ended) count in neither.
        if (run.verified > 0) try buf.print(a, ",\"draft_n\":{d},\"draft_n_accepted\":{d}", .{ run.verified, run.accepted });
        try buf.appendSlice(a, "}}");
        if (stream) conn.event(buf.items) else conn.respond(200, "application/json", buf.items);
    }

    /// llama-server's `POST /tokenize`: `content` as ids, control-token strings in it as their ids unless
    /// `parse_special` is false. Qwen4 adds no BOS, so `add_special` changes nothing.
    fn tokenize(self: *Server, conn: *http.Conn, a: std.mem.Allocator, body: []const u8) !void {
        const root = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return fail(conn, a, 400, null, "request body is not valid JSON");
        const content = string(field(root, "content")) orelse return fail(conn, a, 400, null, "`content` must be a string");
        var ids: std.ArrayList(u32) = .empty;
        try self.tok.encode(a, content, boolean(field(root, "parse_special")) orelse true, &ids);
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "{\"tokens\":[");
        for (ids.items, 0..) |t, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", t });
        try out.appendSlice(a, "]}");
        conn.respond(200, "application/json", out.items);
    }

    /// Puts each image's tokens where `ids` has its `<|image_pad|>`: `images` are the prompt's, in order, as their
    /// message parts give them (a `data:` URL, or an object with one as `url`). An image's rows are the tower's
    /// work once, while the model keeps them.
    fn see(self: *Server, a: std.mem.Allocator, ids: *std.ArrayList(u32), images: []const Value) !void {
        const tower = self.tower orelse return error.NoVisionTower;
        const kept = &self.md.images;
        const prompt = try a.dupe(u32, ids.items);
        ids.clearRetainingCapacity();
        var next: usize = 0;
        for (prompt) |id| {
            if (id != self.md.image_pad) {
                try ids.append(a, id);
                continue;
            }
            if (next == images.len) return error.BadImage;
            const url = string(images[next]) orelse string(field(images[next], "url")) orelse return error.BadImage;
            next += 1;
            const marker = ";base64,";
            if (!std.mem.startsWith(u8, url, "data:")) return error.BadImage;
            const text = url[(std.mem.indexOf(u8, url, marker) orelse return error.BadImage) + marker.len ..];
            const bytes = try a.alloc(u8, try std.base64.standard.Decoder.calcSizeForSlice(text));
            try std.base64.standard.Decoder.decode(bytes, text);
            const key = 1 << 31 | @as(u32, @truncate(std.hash.Wyhash.hash(0, bytes)));
            const image = for (kept.items) |*image| {
                if (image.id == key) break image;
            } else new: {
                const rows = try tower.embed(std.heap.c_allocator, bytes);
                // Room for it: the image unused longest goes, unless this prompt holds that one too.
                var oldest: usize = 0;
                for (kept.items, 0..) |image, i| if (image.used < kept.items[oldest].used) {
                    oldest = i;
                };
                if (kept.items.len >= images_kept and kept.items[oldest].used != self.requests) std.heap.c_allocator.free(kept.swapRemove(oldest).rows);
                try kept.append(self.md.gpa, .{ .id = key, .gh = rows.gh, .gw = rows.gw, .rows = rows.rows, .used = 0 });
                break :new &kept.items[kept.items.len - 1];
            };
            image.used = self.requests;
            try ids.appendNTimes(a, key, image.gh * image.gw);
        }
    }

    /// Runs the prompt `ids` in the slot that holds the most of it, for a reply `sampler` picks the tokens of.
    /// Null: `conn`'s client left meanwhile.
    pub fn start(self: *Server, ids: []const u32, sampler: sample.Sampler, conn: ?*http.Conn) !?Run {
        const clock = os.nowNs();
        const slot = try self.cache.acquire(ids);
        const cached = slot.st.ids.items.len;
        while (try slot.prefill(self.md, ids, self.cache.interval)) if (conn) |c| if (c.gone()) return null;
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
    /// `/completion`'s logit changes before the candidates are read (`adjust`), and whether a top-p before any cut
    /// takes its share of the whole vocabulary's mass (llama.cpp's), not of the candidates'.
    bias: []const Bias = &.{},
    penalty: Penalty = .{},
    whole: bool = false,
    a: ?std.mem.Allocator = null,

    /// The reply's next token: null once the model ends it (`ended`) or the context is full.
    pub fn next(r: *Run) !?u32 {
        const md = r.server.md;
        const tm = &model.clock;
        const t0 = os.nowNs();
        // The slot draws its drafts with this request's sampler, its bias and penalties included.
        r.sampler.bias = r.bias;
        r.sampler.penalty = r.penalty;
        r.slot.sampler = &r.sampler;
        if (r.last) |token| try r.slot.next(md, token);
        const t1 = os.nowNs();
        r.last = null;
        if (r.slot.st.ids.items.len >= md.ctx) return null;
        const lowered = try r.adjust(md.logitsRow(r.slot.row));
        r.lse = md.top(r.slot.row, &r.cands);
        // `top` takes the row's mass from the GPU's chunk sums: less what `adjust` took off.
        if (lowered) |changes| r.lse += @floatCast(@log(@max(1e-30, 1 + rescaled(changes, r.lse))));
        const t2 = os.nowNs();
        // A row with a draft behind it: speculative sampling (the draft's chances against the row's).
        r.pick = if (r.slot.row < r.slot.drafted and md.speculative)
            r.sampler.speculate(&r.cands, if (r.whole) r.lse else null, r.slot.drafts[r.slot.row], &r.slot.proposals[r.slot.row])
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
        const token = r.cands[r.pick].id;
        if (r.slot.row < r.slot.drafted) {
            r.verified += 1;
            r.accepted += @intFromBool(token == r.slot.drafts[r.slot.row]);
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

    /// MOTE_PQLOG (bench): the row just verified, a line: `pq <copied 0/1> <p(draft)> <q(draft)> <sum min(p, q)>
    /// <stood 0/1>`, p the row's distribution as `speculate` used it, q the draft's. Over many rows the share that
    /// stood must match the mean of sum min(p, q).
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
        std.debug.print("pq {d} {e} {e} {e} {d}\n", .{ @intFromBool(r.slot.copying), px, q.of(draft), overlap, @intFromBool(token == draft) });
    }

    /// Applies the logit biases and llama.cpp's penalties (over the last `last_n` tokens the slot holds, prompt
    /// included, as llama-server feeds its sampler the prompt) to `logits` in place. The changes, or null if none.
    fn adjust(r: *Run, logits: []f32) !?[]const Change {
        const p = r.penalty;
        const penalised = p.last_n > 0 and (p.repeat != 1 or p.frequency != 0 or p.presence != 0);
        if (r.bias.len == 0 and !penalised) return null;
        const a = r.a.?;
        var changes: std.ArrayList(Change) = .empty;
        if (penalised) {
            const ids = r.slot.st.ids.items;
            const window = try a.dupe(u32, ids[ids.len - @min(ids.len, p.last_n) ..]);
            std.mem.sortUnstable(u32, window, {}, std.sort.asc(u32));
            var i: usize = 0;
            while (i < window.len) {
                var j = i + 1;
                while (j < window.len and window[j] == window[i]) j += 1;
                const id = window[i];
                const old = logits[id];
                var v = if (old <= 0) old * p.repeat else old / p.repeat;
                v -= @as(f32, @floatFromInt(j - i)) * p.frequency + p.presence;
                try changes.append(a, .{ .old = old, .new = v });
                logits[id] = v;
                i = j;
            }
        }
        for (r.bias) |b| {
            const old = logits[b.id];
            logits[b.id] = old + b.by;
            try changes.append(a, .{ .old = old, .new = logits[b.id] });
        }
        return changes.items;
    }

    /// A line to stderr: what ran, and how fast.
    /// Tokens a second the reply has come at.
    pub fn speed(r: *const Run) f64 {
        return rate(r.made, r.clock);
    }

    pub fn log(r: *const Run) void {
        std.debug.print("{d} prompt tokens ({d} cached) at {d:.0} tok/s, {d} generated at {d:.1} tok/s, {d} of {d} drafts came\n", .{
            r.prompt, r.cached, r.prefill_rate, r.made, r.speed(), r.accepted, r.verified,
        });
        r.server.md.report();
        r.server.md.timingReport();
    }
};

/// A logit `/completion` adds to (false in a request: never sampled).
pub const Bias = sample.Bias;

pub const Penalty = sample.Penalty;

const Change = struct { old: f32, new: f32 };

/// The share of a row's mass that `changes` add (negative: take off), for a row whose log-sum-exp was `lse`.
fn rescaled(changes: []const Change, lse: f32) f64 {
    var d: f64 = 0;
    for (changes) |c| d += @exp(@as(f64, c.new - lse)) - @exp(@as(f64, c.old - lse));
    return d;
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
        r.buf.clearRetainingCapacity();
        try r.buf.print(r.a, "{{{s},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{{s}}}", .{ r.head, delta });
        if (r.logprobs.items.len > 0) try r.buf.print(r.a, ",\"logprobs\":{{\"content\":[{s}]}}", .{r.logprobs.items});
        r.logprobs.clearRetainingCapacity();
        if (finish) |f| try r.buf.print(r.a, ",\"finish_reason\":\"{s}\"}}]}}", .{f}) else try r.buf.appendSlice(r.a, ",\"finish_reason\":null}]}");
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
    fn end(r: *Reply, p: *const chat.Parser, finish: []const u8, usage: []const u8, include_usage: bool) !void {
        if (r.conn) |conn| {
            try r.send(p);
            try r.chunk("", finish);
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
        try out.print(r.a, ",\"finish_reason\":\"{s}\"}}],{s}}}", .{ finish, usage });
    }
};

/// OpenAI's `reasoning_effort` words (and the `enable_thinking` switch Qwen clients send) as Qwen4's four levels.
fn effortOf(root: Value) chat.Effort {
    const kwargs = field(root, "chat_template_kwargs") orelse .null;
    if (!(boolean(field(root, "enable_thinking")) orelse boolean(field(kwargs, "enable_thinking")) orelse true)) return .off;
    const word = string(field(root, "reasoning_effort")) orelse return .high;
    const levels = [_]struct { []const u8, chat.Effort }{
        .{ "off", .off },   .{ "none", .off },   .{ "minimal", .low }, .{ "low", .low },
        .{ "xhigh", .xhigh }, .{ "max", .xhigh },
    };
    for (levels) |l| if (std.mem.eql(u8, word, l[0])) return l[1];
    return .high;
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

pub fn number(v: ?Value) ?f64 {
    return switch (v orelse return null) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

/// Tokens a second since `t0`.
fn rate(tokens: usize, t0: u64) f64 {
    return @as(f64, @floatFromInt(tokens)) * 1000 / @max(os.msSince(t0), 1e-3);
}

/// An OpenAI-shaped error: the response, or an event when the reply is already streaming.
fn fail(conn: *http.Conn, a: std.mem.Allocator, status: u16, code: ?[]const u8, message: []const u8) void {
    var body: std.ArrayList(u8) = .empty;
    body.appendSlice(a, "{\"error\":{\"message\":") catch return;
    http.jsonString(a, &body, message) catch return;
    body.print(a, ",\"type\":\"{s}\",\"code\":", .{if (status < 500) "invalid_request_error" else "server_error"}) catch return;
    if (code) |c| http.jsonString(a, &body, c) catch return else body.appendSlice(a, "null") catch return;
    body.appendSlice(a, "}}") catch return;
    if (conn.streaming) conn.event(body.items) else conn.respond(status, "application/json", body.items);
}

fn testPictures(a: std.mem.Allocator, body: []const u8, tower: bool, ids: []const u32) !Pictures {
    return picturesOf(a, try std.json.parseFromSliceLeaky(Value, a, body, .{}), tower, 7, ids);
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

test "a picture refused for its size, or as unreadable, is a 400; the server's own failures are not" {
    try std.testing.expectEqualStrings(too_large, refusal(error.ImageTooLarge).?);
    try std.testing.expectEqualStrings("a picture may be at most 16384 pixels on a side and 67108864 pixels in all", too_large);
    try std.testing.expectEqualStrings(bad_image, refusal(error.UnreadableImage).?);
    try std.testing.expectEqualStrings(no_tower, refusal(error.NoVisionTower).?);
    try std.testing.expect(refusal(error.OutOfMemory) == null);
    try std.testing.expect(refusal(error.GpuCommandFailed) == null);
}
