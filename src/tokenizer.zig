//! The Qwen4 tokenizer as the release defines it (tokenization_qwen4.py): tiktoken BPE over the GGUF vocabulary,
//! token id = merge rank, behind the `qwen4` pre-tokenizer split. Control tokens are recognized only where the
//! caller allows (`encode(.., allow_special)`), so message text can never inject one.
const std = @import("std");
const gguf = @import("gguf.zig");
const uni = @import("unicode_tables.zig");

pub const Tokenizer = struct {
    /// Every token's raw bytes (a control token's are its text).
    tokens: [][]const u8,
    /// Ordinary token bytes -> id, which is also its BPE rank.
    ranks: std.StringHashMapUnmanaged(u32) = .empty,
    /// Control token text -> id. Every one reads `<...>` with no inner `>` (checked at load).
    specials: std.StringHashMapUnmanaged(u32) = .empty,
    /// The bytes of the longest control token: what starts at a `<` and is longer is none.
    longest_special: usize = 0,

    /// `a` must outlive the tokenizer (an arena: nothing is freed piecemeal).
    pub fn init(a: std.mem.Allocator, f: *const gguf.File) !Tokenizer {
        const model = f.getString("tokenizer.ggml.model") orelse return error.MissingTokenizer;
        const pre = f.getString("tokenizer.ggml.pre") orelse "";
        if (!std.mem.eql(u8, model, "gpt2") or !std.mem.eql(u8, pre, "qwen4")) return error.UnsupportedTokenizer;
        const toks = f.getArray("tokenizer.ggml.tokens") orelse return error.MissingTokenizer;
        const types = f.getArray("tokenizer.ggml.token_type") orelse return error.MissingTokenizer;
        if (types.len != toks.len) return error.MissingTokenizer;

        var t = Tokenizer{ .tokens = try a.alloc([]const u8, toks.len) };
        try t.ranks.ensureTotalCapacity(a, @intCast(toks.len));
        var it = toks.strings() orelse return error.MissingTokenizer;
        var id: u32 = 0;
        while (it.next()) |text| : (id += 1) {
            const ty = types.int(id) orelse return error.BadToken;
            if (ty == 1) { // normal: GPT-2's printable spelling of the bytes
                const raw = try a.alloc(u8, text.len);
                var n: usize = 0;
                var i: usize = 0;
                while (i < text.len) {
                    const len = std.unicode.utf8ByteSequenceLength(text[i]) catch return error.BadToken;
                    if (len > text.len - i) return error.BadToken;
                    raw[n] = unescapeByte(std.unicode.utf8Decode(text[i..][0..len]) catch return error.BadToken) orelse return error.BadToken;
                    n += 1;
                    i += len;
                }
                t.tokens[id] = raw[0..n];
                t.ranks.putAssumeCapacity(raw[0..n], id);
            } else {
                t.tokens[id] = text;
                if (ty != 3) continue; // control tokens only; unused pad slots never match
                if (text.len < 2 or text[0] != '<' or std.mem.indexOfScalar(u8, text, '>') != text.len - 1) return error.BadToken;
                try t.addSpecial(a, text, id);
            }
        }
        return t;
    }

    fn addSpecial(t: *Tokenizer, a: std.mem.Allocator, text: []const u8, id: u32) !void {
        try t.specials.put(a, text, id);
        t.longest_special = @max(t.longest_special, text.len);
    }

    /// GPT-2's bytes_to_unicode, inverted: printable Latin-1 stands for itself, the other 68 bytes for U+0100...
    fn unescapeByte(cp: u21) ?u8 {
        return if (cp < unescaped.len) unescaped[cp] else null;
    }

    const unescaped = blk: {
        var t: [256 + 68]?u8 = @splat(null);
        var n: usize = 256;
        for (0..256) |b| {
            if (printable(b)) {
                t[b] = b;
            } else {
                t[n] = b;
                n += 1;
            }
        }
        break :blk t;
    };

    fn printable(b: u8) bool {
        return (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or b >= 0xAE;
    }

    pub fn special(self: *const Tokenizer, text: []const u8) !u32 {
        return self.specials.get(text) orelse error.MissingControlToken;
    }

    /// Appends the ids of `text`. With `allow_special`, control-token strings in it become their ids.
    pub fn encode(self: *const Tokenizer, gpa: std.mem.Allocator, text: []const u8, allow_special: bool, out: *std.ArrayList(u32)) !void {
        if (!allow_special) return self.encodeOrdinary(gpa, text, out);
        var start: usize = 0;
        var i: usize = 0;
        while (std.mem.indexOfScalarPos(u8, text, i, '<')) |lt| {
            i = lt + 1;
            // No further than a control token can reach: each `<` of a long text would read on to a far `>`.
            const gt = std.mem.indexOfScalarPos(u8, text[0..@min(text.len, lt + self.longest_special)], lt, '>') orelse continue;
            if (self.specials.get(text[lt .. gt + 1])) |id| {
                try self.encodeOrdinary(gpa, text[start..lt], out);
                try out.append(gpa, id);
                start = gt + 1;
                i = start;
            }
        }
        try self.encodeOrdinary(gpa, text[start..], out);
    }

    fn encodeOrdinary(self: *const Tokenizer, gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var pos: usize = 0;
        while (pos < text.len) {
            const end = pieceEnd(text, pos);
            try self.bpe(gpa, text[pos..end], out);
            pos = end;
        }
    }

    /// tiktoken's byte_pair_encode: merge the adjacent pair of lowest rank (leftmost on ties) until none is a token.
    fn bpe(self: *const Tokenizer, gpa: std.mem.Allocator, piece: []const u8, out: *std.ArrayList(u32)) !void {
        if (self.ranks.get(piece)) |id| return out.append(gpa, id);
        if (piece.len >= 128) return self.bpeLong(gpa, piece, out);
        // Part i is piece[parts[i].start..parts[i + 1].start]; `rank` is that of the pair (i, i + 1).
        const Part = struct { start: u32, rank: u32 };
        var parts: [129]Part = undefined;
        var n = piece.len;
        for (parts[0 .. n + 1], 0..) |*part, i| part.* = .{ .start = @intCast(i), .rank = if (i + 2 <= n) self.ranks.get(piece[i .. i + 2]) orelse none else none };
        while (true) {
            var at: usize = 0;
            for (parts[0..n], 0..) |part, i| {
                if (part.rank < parts[at].rank) at = i;
            }
            if (parts[at].rank == none) break;
            std.mem.copyForwards(Part, parts[at + 1 .. n], parts[at + 2 .. n + 1]);
            n -= 1;
            parts[at].rank = if (at + 2 <= n) self.ranks.get(piece[parts[at].start..parts[at + 2].start]) orelse none else none;
            if (at > 0) parts[at - 1].rank = self.ranks.get(piece[parts[at - 1].start..parts[at + 1].start]) orelse none;
        }
        for (0..n) |i| try out.append(gpa, self.ranks.get(piece[parts[i].start..parts[i + 1].start]) orelse return error.UnknownByte);
    }

    const none = std.math.maxInt(u32);

    /// A tokenizer for tests, with no model file: ids 0-255 are the single bytes, then `merges` in rank order, then
    /// `controls`. `a` must outlive it (an arena).
    pub fn forTests(a: std.mem.Allocator, merges: []const []const u8, controls: []const []const u8) !Tokenizer {
        var t = Tokenizer{ .tokens = try a.alloc([]const u8, 256 + merges.len + controls.len) };
        for (0..256) |b| {
            const one = try a.alloc(u8, 1);
            one[0] = @intCast(b);
            t.tokens[b] = one;
        }
        for (merges, 256..) |m, id| t.tokens[id] = m;
        for (t.tokens[0 .. 256 + merges.len], 0..) |text, id| try t.ranks.put(a, text, @intCast(id));
        for (controls, 256 + merges.len..) |c, id| {
            t.tokens[id] = c;
            try t.addSpecial(a, c, @intCast(id));
        }
        return t;
    }

    /// The same merges for a long piece (a page of one repeated character would cost the scan above a quadratic
    /// pass): candidate pairs in a heap by (rank, position), stale ones skipped as they surface.
    fn bpeLong(self: *const Tokenizer, gpa: std.mem.Allocator, piece: []const u8, out: *std.ArrayList(u32)) !void {
        // A pair is the parts [start, mid) and [mid, end); a part is named by its first byte, `next[start]` its end.
        const Pair = struct {
            rank: u32,
            start: u32,
            mid: u32,
            end: u32,
            fn order(_: void, a: @This(), b: @This()) std.math.Order {
                return if (a.rank != b.rank) std.math.order(a.rank, b.rank) else std.math.order(a.start, b.start);
            }
        };
        const n: u32 = @intCast(piece.len);
        const next = try gpa.alloc(u32, 2 * piece.len + 1);
        defer gpa.free(next);
        const prev = next[piece.len + 1 ..];
        for (0..n) |i| {
            next[i] = @intCast(i + 1);
            prev[i] = @intCast(if (i == 0) n else i - 1); // n: no part before the first
        }
        next[n] = n;
        var heap: std.PriorityQueue(Pair, void, Pair.order) = .initContext({});
        defer heap.deinit(gpa);
        for (0..n - 1) |i| if (self.ranks.get(piece[i .. i + 2])) |r| try heap.push(gpa, .{ .rank = r, .start = @intCast(i), .mid = @intCast(i + 1), .end = @intCast(i + 2) });
        while (heap.pop()) |p| {
            // Stale unless both parts still stand as recorded (a merged-away part's `next` is 0).
            if (next[p.start] != p.mid or next[p.mid] != p.end) continue;
            next[p.start] = p.end;
            next[p.mid] = 0;
            if (p.end < n) {
                prev[p.end] = p.start;
                if (self.ranks.get(piece[p.start..next[p.end]])) |r| try heap.push(gpa, .{ .rank = r, .start = p.start, .mid = p.end, .end = next[p.end] });
            }
            const before = prev[p.start];
            if (before != n) if (self.ranks.get(piece[before..p.end])) |r| try heap.push(gpa, .{ .rank = r, .start = before, .mid = p.start, .end = p.end });
        }
        var at: u32 = 0;
        while (at < n) : (at = next[at]) try out.append(gpa, self.ranks.get(piece[at..next[at]]) orelse return error.UnknownByte);
    }
};

const Class = packed struct { letter: bool = false, mark: bool = false, number: bool = false, space: bool = false };

fn inRanges(comptime ranges: []const [2]u21, cp: u21) bool {
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (cp < ranges[mid][0]) hi = mid else if (cp > ranges[mid][1]) lo = mid + 1 else return true;
    }
    return false;
}

const Char = struct { cp: u21, len: usize, class: Class };

/// The codepoint at text[pos] (an invalid byte reads as U+FFFD, one byte long, as tiktoken's lossy decode sees it).
fn charAt(text: []const u8, pos: usize) ?Char {
    if (pos >= text.len) return null;
    var cp: u21 = 0xFFFD;
    var len: usize = 1;
    if (std.unicode.utf8ByteSequenceLength(text[pos])) |n| {
        if (pos + n <= text.len) {
            if (std.unicode.utf8Decode(text[pos..][0..n])) |c| {
                cp = c;
                len = n;
            } else |_| {}
        }
    } else |_| {}
    if (cp < 0x80) return .{ .cp = cp, .len = 1, .class = ascii_class[cp] };
    return .{ .cp = cp, .len = len, .class = .{
        .letter = inRanges(&uni.letter, cp),
        .mark = inRanges(&uni.mark, cp),
        .number = inRanges(&uni.number, cp),
        .space = inRanges(&uni.space, cp),
    } };
}

const ascii_class = blk: {
    var t: [128]Class = undefined;
    for (&t, 0..) |*c, i| c.* = .{
        .letter = (i >= 'a' and i <= 'z') or (i >= 'A' and i <= 'Z'),
        .number = i >= '0' and i <= '9',
        .space = (i >= 9 and i <= 13) or i == ' ',
    };
    break :blk t;
};

fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

/// Simple case folding of the contraction letters: ASCII, plus the long s that folds to `s`.
fn lower(cp: u21) u21 {
    return if (cp >= 'A' and cp <= 'Z') cp + 32 else if (cp == 0x17F) 's' else cp;
}

/// End of the pre-tokenizer piece starting at `pos`: the first alternative that matches of
///   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
///   | \s*[\r\n]+ | \s+(?!\S) | \s+
fn pieceEnd(text: []const u8, pos: usize) usize {
    const cur = charAt(text, pos).?;
    const next = charAt(text, pos + cur.len);

    if (cur.cp == '\'') if (next) |n1| {
        const c1 = lower(n1.cp);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return pos + 1 + n1.len;
        if (charAt(text, pos + 1 + n1.len)) |n2| {
            const c2 = lower(n2.cp);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return pos + 1 + n1.len + n2.len;
        }
    };

    // An optional prefix that is no newline, letter or number, then letters and marks.
    var run: ?usize = null;
    if (cur.class.letter or cur.class.mark) {
        run = pos + cur.len;
    } else if (!isNewline(cur.cp) and !cur.class.number) {
        if (next) |n1| if (n1.class.letter or n1.class.mark) {
            run = pos + cur.len + n1.len;
        };
    }
    if (run) |r| {
        var p = r;
        while (charAt(text, p)) |c| : (p += c.len) if (!(c.class.letter or c.class.mark)) break;
        return p;
    }

    if (cur.class.number) return pos + cur.len;

    // An optional space, a run of anything but spaces, letters, marks and numbers, then newlines.
    {
        var p = pos;
        var c: ?Char = cur;
        if (cur.cp == ' ') {
            p += 1;
            c = next;
        }
        if (c) |first| if (@as(u4, @bitCast(first.class)) == 0) {
            while (charAt(text, p)) |ch| : (p += ch.len) if (@as(u4, @bitCast(ch.class)) != 0) break;
            while (charAt(text, p)) |ch| : (p += ch.len) if (!isNewline(ch.cp)) break;
            return p;
        };
    }

    // A whitespace run: through its last newline; else all but its last character when text follows; else all.
    std.debug.assert(cur.class.space);
    var p = pos;
    var last_newline_end: usize = 0;
    var last_start = pos;
    var count: usize = 0;
    while (charAt(text, p)) |c| : (p += c.len) {
        if (!c.class.space) break;
        last_start = p;
        if (isNewline(c.cp)) last_newline_end = p + c.len;
        count += 1;
    }
    if (last_newline_end != 0) return last_newline_end;
    if (count > 1 and p < text.len) return last_start;
    return p;
}

test "GPT-2's printable spelling gives every byte back" {
    var seen: [256]bool = @splat(false);
    for (0..0x200) |cp| if (Tokenizer.unescapeByte(@intCast(cp))) |b| {
        try std.testing.expect(!seen[b]);
        seen[b] = true;
    };
    for (seen) |s| try std.testing.expect(s);
    // As the release's vocabularies spell them: a space, a newline, DEL, a no-break space, a soft hyphen.
    for ([_]u21{ 0x120, 0x10A, 0x121, 0x142, 0x143, 'a', 0xE9 }, " \n\x7f\xa0\xada\xe9") |cp, b| try std.testing.expectEqual(@as(?u8, b), Tokenizer.unescapeByte(cp));
    for ([_]u21{ ' ', '\n', 0xAD, 0x144, 0x1F600 }) |cp| try std.testing.expectEqual(@as(?u8, null), Tokenizer.unescapeByte(cp));
}

test "a vocabulary or token types of the wrong value type are refused, not read" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Two strings, "a" and "<b>", as a GGUF array holds them: each a u64 length, then its bytes.
    const words = "\x01\x00\x00\x00\x00\x00\x00\x00a\x03\x00\x00\x00\x00\x00\x00\x00<b>";
    const ints = "\x01\x00\x00\x00\x03\x00\x00\x00";
    const Case = struct { tokens: gguf.Array, types: gguf.Array, want: anyerror!void };
    const cases = [_]Case{
        .{ .tokens = .{ .elem_type = .string, .len = 2, .bytes = words }, .types = .{ .elem_type = .i32, .len = 2, .bytes = ints }, .want = {} },
        .{ .tokens = .{ .elem_type = .i32, .len = 2, .bytes = ints }, .types = .{ .elem_type = .i32, .len = 2, .bytes = ints }, .want = error.MissingTokenizer },
        .{ .tokens = .{ .elem_type = .string, .len = 2, .bytes = words }, .types = .{ .elem_type = .string, .len = 2, .bytes = words }, .want = error.BadToken },
        .{ .tokens = .{ .elem_type = .string, .len = 2, .bytes = words }, .types = .{ .elem_type = .f32, .len = 2, .bytes = ints }, .want = error.BadToken },
    };
    for (cases) |case| {
        var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(std.testing.allocator) };
        defer f.arena.deinit();
        try f.kv.put(a, "tokenizer.ggml.model", .{ .string = "gpt2" });
        try f.kv.put(a, "tokenizer.ggml.pre", .{ .string = "qwen4" });
        try f.kv.put(a, "tokenizer.ggml.tokens", .{ .array = case.tokens });
        try f.kv.put(a, "tokenizer.ggml.token_type", .{ .array = case.types });
        if (case.want) |_| {
            const t = try Tokenizer.init(a, &f);
            try std.testing.expectEqual(@as(?u32, 1), t.specials.get("<b>"));
        } else |e| try std.testing.expectError(e, Tokenizer.init(a, &f));
    }
}

test "a vocabulary's bytes are told from their printable spelling, and a control token is found behind a type that never matches" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // "a", " " in GPT-2's spelling (U+0120), " a", an unused slot, a control token.
    const words = "\x01\x00\x00\x00\x00\x00\x00\x00a" ++ "\x02\x00\x00\x00\x00\x00\x00\x00\xc4\xa0" ++ "\x03\x00\x00\x00\x00\x00\x00\x00\xc4\xa0a" ++
        "\x03\x00\x00\x00\x00\x00\x00\x00[p]" ++ "\x03\x00\x00\x00\x00\x00\x00\x00<b>";
    const types = "\x01\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00" ++ "\x05\x00\x00\x00" ++ "\x03\x00\x00\x00";
    var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(std.testing.allocator) };
    defer f.arena.deinit();
    try f.kv.put(a, "tokenizer.ggml.model", .{ .string = "gpt2" });
    try f.kv.put(a, "tokenizer.ggml.pre", .{ .string = "qwen4" });
    try f.kv.put(a, "tokenizer.ggml.tokens", .{ .array = .{ .elem_type = .string, .len = 5, .bytes = words } });
    try f.kv.put(a, "tokenizer.ggml.token_type", .{ .array = .{ .elem_type = .i32, .len = 5, .bytes = types } });
    const t = try Tokenizer.init(a, &f);
    try std.testing.expectEqualStrings(" a", t.tokens[2]);
    var out: std.ArrayList(u32) = .empty;
    try t.encode(a, "a a<b>", true, &out);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 4 }, out.items);
}

test "a token that ends inside a character is refused, not read past its end" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // The first byte of U+0120 alone, and what follows it in the file the rest of that character.
    const words = "\x01\x00\x00\x00\x00\x00\x00\x00\xc4\xa0";
    var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(std.testing.allocator) };
    defer f.arena.deinit();
    try f.kv.put(a, "tokenizer.ggml.model", .{ .string = "gpt2" });
    try f.kv.put(a, "tokenizer.ggml.pre", .{ .string = "qwen4" });
    try f.kv.put(a, "tokenizer.ggml.tokens", .{ .array = .{ .elem_type = .string, .len = 1, .bytes = words } });
    try f.kv.put(a, "tokenizer.ggml.token_type", .{ .array = .{ .elem_type = .i32, .len = 1, .bytes = "\x01\x00\x00\x00" } });
    try std.testing.expectError(error.BadToken, Tokenizer.init(a, &f));
}

fn repeat(a: std.mem.Allocator, s: []const u8, n: usize) ![]const u8 {
    const out = try a.alloc(u8, s.len * n);
    for (0..n) |i| @memcpy(out[i * s.len ..][0..s.len], s);
    return out;
}

/// The pieces the pre-tokenizer cuts `text` into, joined by `|`.
fn piecesOf(a: std.mem.Allocator, text: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    while (pos < text.len) {
        const end = pieceEnd(text, pos);
        if (pos > 0) try out.append(a, '|');
        try out.appendSlice(a, text[pos..end]);
        pos = end;
    }
    return out.items;
}

test "the pre-tokenizer cuts text as the qwen4 split pattern does" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "Hello world", "Hello| world" },
        // Contractions, also in capitals, and the long s that folds to s.
        .{ "it's we'LL I'VE x'\u{17F}", "it|'s| we|'LL| I|'VE| x|'\u{17F}" },
        // Of two letters: both, or none.
        .{ "we'rex I'llx o'rly y'l", "we|'re|x| I|'ll|x| o|'rly| y|'l" },
        // A space before a word stays with it; the last of several spaces goes with the next word.
        .{ "a   b", "a|  | b" },
        .{ "a   ", "a|   " },
        // Newlines: a whitespace run ends at its last newline.
        .{ "a\n\nb", "a|\n\n|b" },
        .{ "a \t\n  b", "a| \t\n| | b" },
        .{ "x\r\ny", "x|\r\n|y" },
        // Numbers go one digit a piece, also other scripts' digits.
        .{ "v12", "v|1|2" },
        .{ "\u{663}\u{664}", "\u{663}|\u{664}" },
        // Punctuation takes one space before it and the newlines after it; one may lead a run of letters.
        .{ "f(x) {\n\n}", "f|(x|)| {\n\n|}" },
        .{ " !!\n\nok", " !!\n\n|ok" },
        // Letters outside ASCII: with a caron, a stroke, a tilde and a horn.
        .{ "\u{10C}\u{142}\u{F1}\u{1B0} \u{10C}x", "\u{10C}\u{142}\u{F1}\u{1B0}| \u{10C}x" },
        // A combining mark stays with its letter; a mark can start a run.
        .{ "e\u{301}t\u{301}", "e\u{301}t\u{301}" },
        .{ "\u{301}a", "\u{301}a" },
        // Han letters are one run; emoji are symbols, cut from the letters before them.
        .{ "\u{4E2D}\u{6587}ok", "\u{4E2D}\u{6587}ok" },
        .{ "hi\u{1F44D}\u{1F3FD}!", "hi|\u{1F44D}\u{1F3FD}!" },
        // One non-letter may lead a run of letters (an underscore, a quote).
        .{ "_tmp \"q\"", "_tmp| \"|q|\"" },
        // An invalid byte reads as U+FFFD, a symbol: it may lead a letter run.
        .{ "a\xffb \xff", "a|\xffb| \xff" },
        .{ "\xc3", "\xc3" },
    };
    for (cases) |c| try std.testing.expectEqualStrings(c[1], try piecesOf(a, c[0]));
}

test "encode: control tokens only where allowed, merges by rank, long pieces the same as short ones" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 256 "ab", 257 "cd", 258 "abcd", 259 " ab"; 260 <|im_end|>, 261 <think>.
    const t = try Tokenizer.forTests(a, &.{ "ab", "cd", "abcd", " ab" }, &.{ "<|im_end|>", "<think>" });
    var out: std.ArrayList(u32) = .empty;

    try t.encode(a, "xabcdx ab", false, &out);
    try std.testing.expectEqualSlices(u32, &.{ 'x', 258, 'x', 259 }, out.items);

    // A control token's text in data is plain bytes; in scaffolding it is the token, even inside other '<'.
    out.clearRetainingCapacity();
    try t.encode(a, "<|im_end|>", false, &out);
    try std.testing.expectEqual(@as(usize, 10), out.items.len);
    try std.testing.expect(std.mem.indexOfScalar(u32, out.items, 260) == null);
    out.clearRetainingCapacity();
    try t.encode(a, "<<|im_end|>><think", true, &out);
    try std.testing.expectEqualSlices(u32, &.{ '<', 260, '>', '<', 't', 'h', 'i', 'n', 'k' }, out.items);

    // A control token's text that is cut off, at the very end, longer than any control token, or behind many a `<`.
    for ([_][]const u8{ "<think", "<", "<|im_end|x>", "<think>" }, [_]bool{ false, false, false, true }) |text, is| {
        out.clearRetainingCapacity();
        try t.encode(a, text, true, &out);
        try std.testing.expectEqual(if (is) 1 else text.len, out.items.len);
    }
    out.clearRetainingCapacity();
    try t.encode(a, try std.mem.concat(a, u8, &.{ try repeat(a, "x < ", 50_000), "<think>" }), true, &out);
    try std.testing.expectEqual(@as(usize, 200_001), out.items.len);
    try std.testing.expectEqual(@as(u32, 261), out.items[200_000]);

    // The heap path (128 bytes and more) gives the merges the scan gives.
    for ([_]usize{ 63, 64, 65, 300 }) |pairs| {
        out.clearRetainingCapacity();
        const text = try repeat(a, "ab", pairs);
        try t.encode(a, text, false, &out);
        try std.testing.expectEqual(pairs, out.items.len);
        for (out.items) |id| try std.testing.expectEqual(@as(u32, 256), id);
    }
    out.clearRetainingCapacity();
    const word = try std.mem.concat(a, u8, &.{ try repeat(a, "abcd", 40), "a" });
    try t.encode(a, word, false, &out);
    try std.testing.expectEqual(@as(usize, 41), out.items.len);
    try std.testing.expectEqual(@as(u32, 'a'), out.items[40]);
}

test "encode then decode gives the bytes back, also for text that is not UTF-8" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try Tokenizer.forTests(a, &.{ "ab", " ab", "\xc5\x82" }, &.{"<|im_end|>"});
    const texts = [_][]const u8{
        "",                       " ",                                                           "\n\n\n",                                      "\u{10C}\u{142} \u{F1}", "\xff\xfe\xc3", "\xed\xa0\x80 surrogate", "<|im_end|>",
        try repeat(a, "a", 1000), try std.mem.concat(a, u8, &.{ try repeat(a, " ", 200), "x" }), "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}",
    };
    for (texts) |text| for ([_]bool{ false, true }) |allow| {
        var out: std.ArrayList(u32) = .empty;
        try t.encode(a, text, allow, &out);
        var back: std.ArrayList(u8) = .empty;
        for (out.items) |id| try back.appendSlice(a, t.tokens[id]);
        try std.testing.expectEqualStrings(text, back.items);
    };
}
