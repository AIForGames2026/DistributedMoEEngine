//! The generation loop behind `tfswarm serve` (TASK-30): prefills a prompt
//! (reusing what the cache already holds of it), then samples tokens one at a
//! time and hands their text to a sink as it becomes final. Kept apart from
//! sockets and the model, so it is tested with a fake engine.
//!
//! Text handling: stop tokens end the reply unprinted; special tokens print
//! nothing; for Qwen3, text between <think> and </think> goes to the reasoning
//! channel, and for gpt-oss a message on its analysis channel does (TASK-39);
//! text that could still become a stop string is held back until it cannot,
//! and a stop string ends the reply before it.
const std = @import("std");
const olmoe = @import("olmoe.zig");
const tokenizer = @import("tokenizer.zig");
const openai = @import("openai.zig");
const toolcall = @import("toolcall.zig");
const vision = @import("vision.zig");

/// The model, behind its KV cache.
pub const Engine = struct {
    ctx: *anyopaque,
    vocab: usize,
    /// Positions the cache can hold.
    cap: usize,
    /// Drops cached positions from `len` on and returns how many it kept (a hybrid model may keep none).
    truncate: *const fn (ctx: *anyopaque, len: usize) usize,
    /// Runs `tokens` after the cached positions, adding them; `logits` gets the last one's row.
    step: *const fn (ctx: *anyopaque, tokens: []const u32, logits: []f32) anyerror!void,
    /// For a model with a vision encoder (TASK-75).
    eyes: ?Eyes = null,
};

/// How a model sees images.
pub const Eyes = struct {
    /// The token that stands for each of an image's embeddings.
    token: u32,
    /// Encodes a PNG or JPEG file. The embeddings stay valid for `openai.max_images` more calls.
    look: *const fn (ctx: *anyopaque, file: []const u8) anyerror!vision.Encoded,
    /// Sets the images the next steps see, or none.
    show: *const fn (ctx: *anyopaque, scene: ?*const vision.Scene) void,
};

pub const Sink = struct {
    ctx: *anyopaque,
    /// Takes a piece of reply text; an error (the client went away) stops generation.
    emit: *const fn (ctx: *anyopaque, channel: openai.Channel, text: []const u8) anyerror!void,
    /// Hears how much of the prompt has run while more is left; an error stops too.
    read: ?*const fn (ctx: *anyopaque, done: usize, total: usize) anyerror!void = null,
    /// Hears a tool call's text as it is written, before `emit` gets the whole; an error stops too.
    draft: ?*const fn (ctx: *anyopaque, first: bool, text: []const u8) anyerror!void = null,
};

pub const Params = struct {
    max_tokens: ?usize = null,
    sampler: olmoe.Sampler = .{},
    stop: []const []const u8 = &.{},
    stop_ids: []const u32 = &.{},
    /// Qwen3's reasoning markers, which switch the channel and print nothing.
    think: ?struct { open: u32, close: u32 } = null,
    /// The prompt opened the reasoning itself (Qwen3.8), so the reply starts on that channel.
    reasoning_first: bool = false,
    /// gpt-oss's message markers (TASK-39), which pick the channel and print nothing.
    harmony: ?Harmony = null,
    /// Prefill this many positions per engine call.
    chunk: usize = 2048,
    /// The request offers tools, so tool calls in the reply are taken out of its text (TASK-75).
    tools: bool = false,
    /// What to compare with the cache's tokens instead of the prompt's ids: image tokens all have
    /// one id, so theirs are made from the picture.
    keys: ?[]const u32 = null,
    /// Start from the longest prefix the cache shares with the prompt.
    reuse: bool = true,
    /// Monotonic nanoseconds, for the timings.
    clock: *const fn () u64,
};

/// gpt-oss's harmony format: a role follows `start`, a channel name follows `channel` up to
/// `message`, and `end` closes a message. The analysis channel is reasoning, the others content.
pub const Harmony = struct {
    start: u32,
    channel: u32,
    message: u32,
    end: u32,
};

/// The tokenizer's harmony markers, if it has all four.
pub fn harmonyOf(tok: *const tokenizer.Tokenizer) ?Harmony
{
    return .{
        .start = tok.addedId("<|start|>") orelse return null,
        .channel = tok.addedId("<|channel|>") orelse return null,
        .message = tok.addedId("<|message|>") orelse return null,
        .end = tok.addedId("<|end|>") orelse return null,
    };
}

/// What the engine's cache holds, so the next request can reuse a shared prefix.
pub const Session = struct {
    tokens: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *Session, gpa: std.mem.Allocator) void {
        self.tokens.deinit(gpa);
    }
};

pub const Result = struct {
    finish: openai.Finish,
    stats: openai.Stats,
};

/// Generates a reply to `prompt`, appending its token ids to `completion`.
pub fn run(gpa: std.mem.Allocator, engine: Engine, session: *Session, tok: *const tokenizer.Tokenizer, prompt: []const u32, p: Params, sink: Sink, completion: *std.ArrayList(u32)) !Result {
    if (prompt.len == 0 or prompt.len >= engine.cap)
    {
        return error.PromptTooLong;
    }
    const t0 = p.clock();
    const row = try gpa.alloc(f32, 2 * engine.vocab);
    defer gpa.free(row);
    const logits = row[0..engine.vocab];

    const keys = p.keys orelse prompt;
    var common: usize = 0;
    if (p.reuse)
    {
        const held = session.tokens.items;
        while (common < held.len and common < prompt.len and held[common] == keys[common])
        {
            common += 1;
        }
        // The last prompt position must run again to give its logits.
        common = @min(common, prompt.len - 1);
    }
    common = engine.truncate(engine.ctx, common);
    session.tokens.shrinkRetainingCapacity(common);
    var pos = common;
    while (pos < prompt.len)
    {
        const e = @min(pos + p.chunk, prompt.len);
        try engine.step(engine.ctx, prompt[pos..e], logits);
        try session.tokens.appendSlice(gpa, keys[pos..e]);
        pos = e;
        if (sink.read) |read|
        {
            if (pos < prompt.len)
            {
                try read(sink.ctx, pos, prompt.len);
            }
        }
    }

    var stats: openai.Stats = .{ .prompt_tokens = prompt.len, .cached_tokens = common, .ttft_ns = p.clock() - t0 };
    var text: Text = .{ .sink = sink, .stop = p.stop, .channel = if (p.reasoning_first and p.think != null) .reasoning else .content, .trim = p.reasoning_first and p.think != null, .tools = p.tools };
    defer text.pending.deinit(gpa);
    defer text.name.deinit(gpa);
    defer text.target.deinit(gpa);
    var sampler = p.sampler;
    const budget = @min(p.max_tokens orelse std.math.maxInt(usize), engine.cap - prompt.len);
    var finish: openai.Finish = .length;
    var decode_ns: u64 = 0;
    while (true)
    {
        const id = sampler.pick(logits, row[engine.vocab..]);
        try completion.append(gpa, id);
        if (std.mem.indexOfScalar(u32, p.stop_ids, id) != null)
        {
            finish = .stop;
            break;
        }
        if (try text.take(gpa, tok, id, p.think, p.harmony))
        {
            finish = .stop;
            break;
        }
        if (completion.items.len >= budget)
        {
            break;
        }
        const s0 = p.clock();
        try engine.step(engine.ctx, &.{id}, logits);
        decode_ns += p.clock() - s0;
        stats.decode_steps += 1;
        try session.tokens.append(gpa, id);
    }
    if (!text.stopped)
    {
        try text.flush(gpa);
    }
    stats.completion_tokens = completion.items.len;
    stats.decode_ns = decode_ns;
    return .{ .finish = finish, .stats = stats };
}

/// Turns token ids into reply text on the right channel, holding back what a stop string may still claim.
const Text = struct {
    sink: Sink,
    stop: []const []const u8,
    stream: tokenizer.Stream = .{},
    channel: openai.Channel = .content,
    pending: std.ArrayList(u8) = .empty,
    /// Drop the line breaks that follow a reasoning marker.
    trim: bool = false,
    stopped: bool = false,
    /// A harmony header being read, and its text so far.
    header: enum { none, role, channel } = .none,
    name: std.ArrayList(u8) = .empty,
    /// Take tool calls out of the text.
    tools: bool = false,
    /// Inside a tool call: its closing marker.
    call: ?[]const u8 = null,
    /// The tool a harmony header names.
    target: std.ArrayList(u8) = .empty,
    /// How much of the held tool call the sink has seen as a draft.
    drafted: usize = 0,

    /// Adds token `id`; true if a stop string ended the reply.
    fn take(self: *Text, gpa: std.mem.Allocator, tok: *const tokenizer.Tokenizer, id: u32, think: anytype, harmony: ?Harmony) !bool {
        if (harmony) |hm|
        {
            if (id == hm.start or id == hm.channel or id == hm.message or id == hm.end)
            {
                try self.flush(gpa);
                if (id == hm.start)
                {
                    self.target.clearRetainingCapacity();
                }
                if (self.header != .none and self.tools)
                {
                    const mark = "to=functions.";
                    if (std.mem.indexOf(u8, self.name.items, mark)) |at|
                    {
                        const rest = self.name.items[at + mark.len ..];
                        try self.target.appendSlice(gpa, rest[0 .. std.mem.indexOfAny(u8, rest, " <") orelse rest.len]);
                    }
                }
                if (id == hm.message and self.header == .channel)
                {
                    self.channel = if (self.target.items.len > 0) .tool else if (std.mem.startsWith(u8, self.name.items, "analysis")) .reasoning else .content;
                }
                self.header = if (id == hm.start) .role else if (id == hm.channel) .channel else .none;
                self.name.clearRetainingCapacity();
                return false;
            }
            if (self.header != .none)
            {
                try tokenizer.decode(gpa, tok, &.{id}, &self.name);
                return false;
            }
        }
        if (think) |t|
        {
            if (id == t.open or id == t.close)
            {
                try self.flush(gpa);
                self.channel = if (id == t.open) .reasoning else .content;
                self.trim = true;
                return false;
            }
        }
        const marker = self.tools and toolcall.isMarker(tok.piece(id));
        if (tok.isSpecial(id) and !marker)
        {
            return false;
        }
        const start = self.pending.items.len;
        if (marker)
        {
            // Some tokenizers make these special tokens.
            try self.stream.finish(gpa, &self.pending);
            try self.pending.appendSlice(gpa, tok.piece(id));
        }
        else
        {
            try self.stream.push(gpa, tok, id, &self.pending);
        }
        if (self.trim)
        {
            var i = start;
            while (i < self.pending.items.len and self.pending.items[i] == '\n')
            {
                i += 1;
            }
            try self.pending.replaceRange(gpa, start, i - start, "");
            self.trim = self.pending.items.len == start;
        }
        if (self.channel == .tool)
        {
            try self.draft(gpa);
            return false;
        }
        var hold: usize = 0;
        if (self.tools and self.channel == .content)
        {
            hold = try self.takeCalls(gpa) orelse
            {
                try self.draft(gpa);
                return false;
            };
        }
        const buf = self.pending.items;
        var first: ?usize = null;
        for (self.stop) |s|
        {
            if (std.mem.indexOf(u8, buf, s)) |at|
            {
                first = if (first) |f| @min(f, at) else at;
            }
        }
        if (first) |at|
        {
            try self.send(gpa, at);
            self.stopped = true;
            return true;
        }
        for (self.stop) |s|
        {
            var n = @min(s.len - 1, buf.len);
            while (n > hold)
            {
                if (std.mem.endsWith(u8, buf, s[0..n]))
                {
                    hold = n;
                    break;
                }
                n -= 1;
            }
        }
        try self.send(gpa, buf.len - hold);
        return false;
    }

    /// Sends the finished tool calls in the held text. Null inside an unfinished one, else how many
    /// bytes at the end may start another.
    fn takeCalls(self: *Text, gpa: std.mem.Allocator) !?usize {
        while (true)
        {
            if (self.call) |close|
            {
                const end = std.mem.indexOf(u8, self.pending.items, close) orelse return null;
                try self.sink.emit(self.sink.ctx, .tool, self.pending.items[0..end]);
                try self.pending.replaceRange(gpa, 0, end + close.len, "");
                self.call = null;
                self.drafted = 0;
                // Line breaks between calls are not part of the reply.
                var i: usize = 0;
                while (i < self.pending.items.len and self.pending.items[i] == '\n')
                {
                    i += 1;
                }
                try self.pending.replaceRange(gpa, 0, i, "");
                self.trim = self.pending.items.len == 0;
            }
            const buf = self.pending.items;
            var hold: usize = 0;
            for (toolcall.markers) |m|
            {
                if (std.mem.indexOf(u8, buf, m.open)) |at|
                {
                    try self.send(gpa, std.mem.trimEnd(u8, buf[0..at], " \r\n").len);
                    const skip = std.mem.indexOf(u8, self.pending.items, m.open).? + m.open.len;
                    try self.pending.replaceRange(gpa, 0, skip, "");
                    self.call = m.close;
                    break;
                }
                for (1..@min(m.open.len, buf.len + 1)) |n|
                {
                    if (std.mem.endsWith(u8, buf, m.open[0..n]))
                    {
                        hold = @max(hold, n);
                    }
                }
            }
            if (self.call == null)
            {
                // Spaces before a call are dropped with it, so they wait too.
                const rest = buf[0 .. buf.len - hold];
                return buf.len - std.mem.trimEnd(u8, rest, " \r\n").len;
            }
        }
    }

    /// Shows the sink what is new in an unfinished tool call.
    fn draft(self: *Text, gpa: std.mem.Allocator) !void {
        const show = self.sink.draft orelse return;
        const text = self.pending.items[self.drafted..];
        if (text.len == 0)
        {
            return;
        }
        var first = self.drafted == 0;
        if (first and self.channel == .tool)
        {
            var head: std.ArrayList(u8) = .empty;
            defer head.deinit(gpa);
            try self.callHead(gpa, &head);
            try show(self.sink.ctx, true, head.items);
            first = false;
        }
        try show(self.sink.ctx, first, text);
        self.drafted = self.pending.items.len;
    }

    /// What goes before a harmony call's arguments to make it like Hermes's.
    fn callHead(self: *Text, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        try out.appendSlice(gpa, "{\"name\":");
        try openai.writeString(gpa, out, self.target.items);
        try out.appendSlice(gpa, ",\"arguments\":");
    }

    /// Sends everything still held, including an unfinished character.
    fn flush(self: *Text, gpa: std.mem.Allocator) !void {
        self.drafted = 0;
        try self.stream.finish(gpa, &self.pending);
        if (self.channel == .tool)
        {
            var whole: std.ArrayList(u8) = .empty;
            defer whole.deinit(gpa);
            try self.callHead(gpa, &whole);
            try whole.print(gpa, "{s}}}", .{self.pending.items});
            self.pending.clearRetainingCapacity();
            self.channel = .content;
            self.target.clearRetainingCapacity();
            return self.sink.emit(self.sink.ctx, .tool, whole.items);
        }
        if (self.call != null)
        {
            // The reply ended inside a call.
            self.call = null;
            try self.sink.emit(self.sink.ctx, .tool, self.pending.items);
            self.pending.clearRetainingCapacity();
            return;
        }
        try self.send(gpa, self.pending.items.len);
    }

    fn send(self: *Text, gpa: std.mem.Allocator, n: usize) !void {
        if (n > 0)
        {
            try self.sink.emit(self.sink.ctx, self.channel, self.pending.items[0..n]);
        }
        try self.pending.replaceRange(gpa, 0, n, "");
    }
};

const Fake = struct {
    /// What the model "says" once it holds `base` positions (the prompt), one token per position after.
    script: []const u32,
    base: usize,
    len: usize = 0,
    steps: usize = 0,

    fn truncate(ctx: *anyopaque, len: usize) usize {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.len = len;
        return len;
    }

    fn step(ctx: *anyopaque, tokens: []const u32, logits: []f32) anyerror!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.len += tokens.len;
        self.steps += 1;
        @memset(logits, 0);
        const i = self.len -% self.base;
        logits[if (self.len >= self.base and i < self.script.len) self.script[i] else 'z'] = 1;
    }

    fn engine(self: *Fake) Engine {
        return .{ .ctx = self, .vocab = 300, .cap = 64, .truncate = truncate, .step = step };
    }
};

const Collect = struct {
    gpa: std.mem.Allocator,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    tool: std.ArrayList(u8) = .empty,
    drafts: std.ArrayList(u8) = .empty,
    pieces: usize = 0,

    fn emit(ctx: *anyopaque, channel: openai.Channel, text: []const u8) anyerror!void {
        const self: *Collect = @ptrCast(@alignCast(ctx));
        self.pieces += 1;
        const to = switch (channel) {
            .content => &self.content,
            .reasoning => &self.reasoning,
            .tool => &self.tool,
        };
        try to.appendSlice(self.gpa, text);
        if (channel == .tool)
        {
            try to.append(self.gpa, '|');
        }
    }

    fn draft(ctx: *anyopaque, first: bool, text: []const u8) anyerror!void {
        const self: *Collect = @ptrCast(@alignCast(ctx));
        try self.drafts.appendSlice(self.gpa, if (first) "|" else "");
        try self.drafts.appendSlice(self.gpa, text);
    }

    fn sink(self: *Collect) Sink {
        return .{ .ctx = self, .emit = emit, .draft = draft };
    }

    fn deinit(self: *Collect) void {
        self.content.deinit(self.gpa);
        self.reasoning.deinit(self.gpa);
        self.tool.deinit(self.gpa);
        self.drafts.deinit(self.gpa);
    }
};

var fake_now: u64 = 0;
fn fakeClock() u64 {
    fake_now += 10;
    return fake_now;
}

/// A byte-level tokenizer whose ids are the byte values, plus three added tokens.
fn testTokenizer(gpa: std.mem.Allocator) !tokenizer.Tokenizer {
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(gpa);
    try json.appendSlice(gpa,
        \\{"pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
        \\ "added_tokens": [{"id": 256, "content": "<think>", "special": false},
        \\                  {"id": 257, "content": "</think>", "special": false},
        \\                  {"id": 258, "content": "<|end|>", "special": true},
        \\                  {"id": 259, "content": "<|other|>", "special": true}],
        \\ "model": {"type": "BPE", "merges": [], "vocab": {"<placeholder>": 299
    );
    for (0..256) |b|
    {
        // Rebuild GPT-2's alphabet: printable bytes are themselves, the rest count up from 256.
        var cp: u21 = @intCast(b);
        if (!((b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF)))
        {
            var n: u21 = 0;
            for (0..b) |x|
            {
                if (!((x >= '!' and x <= '~') or (x >= 0xA1 and x <= 0xAC) or (x >= 0xAE and x <= 0xFF)))
                {
                    n += 1;
                }
            }
            cp = 256 + n;
        }
        var enc: [4]u8 = undefined;
        const len = try std.unicode.utf8Encode(cp, &enc);
        const esc = if (cp == '"' or cp == '\\') "\\" else "";
        const line = try std.fmt.allocPrint(gpa, ", \"{s}{s}\": {d}", .{ esc, enc[0..len], b });
        defer gpa.free(line);
        try json.appendSlice(gpa, line);
    }
    try json.appendSlice(gpa, "}}}");
    return tokenizer.Tokenizer.fromJson(gpa, json.items);
}

fn expectRun(script: []const u32, p: Params, want_content: []const u8, want_reasoning: []const u8, want_finish: openai.Finish, want_tokens: usize) !void {
    const gpa = std.testing.allocator;
    var tok = try testTokenizer(gpa);
    defer tok.deinit();
    const prompt = [_]u32{ 'h', 'i' };
    var fake: Fake = .{ .script = script, .base = prompt.len };
    var session: Session = .{};
    defer session.deinit(gpa);
    var got: Collect = .{ .gpa = gpa };
    defer got.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    const r = try run(gpa, fake.engine(), &session, &tok, &prompt, p, got.sink(), &ids);
    try std.testing.expectEqualStrings(want_content, got.content.items);
    try std.testing.expectEqualStrings(want_reasoning, got.reasoning.items);
    try std.testing.expectEqual(want_finish, r.finish);
    try std.testing.expectEqual(want_tokens, r.stats.completion_tokens);
}

test "splits reasoning from content and stops on a stop token" {
    const script = [_]u32{ 256, '\n', 'h', 'm', 257, '\n', '\n', 'H', 259, 'i', 258, 'x' };
    try expectRun(&script, .{ .stop_ids = &.{258}, .think = .{ .open = 256, .close = 257 }, .clock = fakeClock }, "Hi", "hm", .stop, 11);
}

test "a prompt that opened the reasoning starts the reply on that channel" {
    const script = [_]u32{ '\n', 'h', 'm', 257, '\n', '\n', 'H', 'i', 258 };
    try expectRun(&script, .{ .stop_ids = &.{258}, .think = .{ .open = 256, .close = 257 }, .reasoning_first = true, .clock = fakeClock }, "Hi", "hm", .stop, 9);
}

test "gpt-oss's analysis channel is reasoning and its final channel content" {
    // <|channel|>analysis<|message|>hm<|end|><|start|>assistant<|channel|>final<|message|>Hi, with the test tokenizer's ids.
    const hm: Harmony = .{ .start = 259, .channel = 256, .message = 257, .end = 258 };
    const script = [_]u32{ 256, 'a', 'n', 'a', 'l', 'y', 's', 'i', 's', 257, 'h', 'm', 258, 259, 'a', 's', 's', 'i', 's', 't', 'a', 'n', 't', 256, 'f', 'i', 'n', 'a', 'l', 257, 'H', 'i', 'Z' };
    try expectRun(&script, .{ .stop_ids = &.{'Z'}, .harmony = hm, .clock = fakeClock }, "Hi", "hm", .stop, script.len);
}

test "stop strings end the reply before them, and a partial one is sent at the end" {
    const script = [_]u32{ 'a', 'b', 'S', 'T', 'O', 'P', 'c' };
    try expectRun(&script, .{ .stop = &.{"STOP"}, .clock = fakeClock }, "ab", "", .stop, 6);
    try expectRun(&script, .{ .stop = &.{"STOP"}, .max_tokens = 3, .clock = fakeClock }, "abS", "", .length, 3);
}

fn expectTools(text: []const u8, p: Params, want_content: []const u8, want_tools: []const u8) !void {
    const gpa = std.testing.allocator;
    var tok = try testTokenizer(gpa);
    defer tok.deinit();
    var script: std.ArrayList(u32) = .empty;
    defer script.deinit(gpa);
    for (text) |ch|
    {
        // The test tokenizer's added tokens, as single characters.
        try script.append(gpa, if (ch >= '\x01' and ch <= '\x04') 255 + @as(u32, ch) else ch);
    }
    var fake: Fake = .{ .script = script.items, .base = 1 };
    var session: Session = .{};
    defer session.deinit(gpa);
    var got: Collect = .{ .gpa = gpa };
    defer got.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var engine = fake.engine();
    engine.cap = 256;
    _ = try run(gpa, engine, &session, &tok, &.{'h'}, p, got.sink(), &ids);
    try std.testing.expectEqualStrings(want_content, got.content.items);
    try std.testing.expectEqualStrings(want_tools, got.tool.items);
    // Every byte of a call was drafted, though a draft may also show part of a closing marker.
    var calls = std.mem.splitScalar(u8, want_tools, '|');
    var drafts = std.mem.splitScalar(u8, got.drafts.items, '|');
    _ = drafts.next();
    while (calls.next()) |c|
    {
        const whole = if (p.harmony != null and c.len > 0) c[0 .. c.len - 1] else c;
        if (whole.len > 0)
        {
            try std.testing.expect(std.mem.startsWith(u8, drafts.next().?, whole));
        }
    }
    try std.testing.expectEqual(null, drafts.next());
}

test "tool calls come out of the text whole" {
    const p: Params = .{ .stop_ids = &.{'Z'}, .tools = true, .clock = fakeClock };
    try expectTools("Hi\n\n<tool_call>{a}</tool_call>\n<tool_call>{b}</tool_call>Z", p, "Hi", "{a}|{b}|");
    try expectTools("a <tool_cat> b <Z", p, "a <tool_cat> b <", "");
    try expectTools("x<tool_call>{aZ", p, "x", "{a|");
    var off = p;
    off.tools = false;
    try expectTools("<tool_call>{a}</tool_call>Z", off, "<tool_call>{a}</tool_call>", "");
    // gpt-oss: <|channel|>commentary to=functions.f <|message|>{"x":1}, then the stop token.
    var harmony = p;
    harmony.harmony = .{ .start = 259, .channel = 256, .message = 257, .end = 258 };
    try expectTools("\x01commentary to=functions.f json\x02{\"x\":1}Z", harmony, "", "{\"name\":\"f\",\"arguments\":{\"x\":1}}|");
}

test "a second request reuses the shared prefix" {
    const gpa = std.testing.allocator;
    var tok = try testTokenizer(gpa);
    defer tok.deinit();
    const script = [_]u32{ 'o', 'k', 258 };
    var fake: Fake = .{ .script = &script, .base = 4 };
    var session: Session = .{};
    defer session.deinit(gpa);
    var got: Collect = .{ .gpa = gpa };
    defer got.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    const p: Params = .{ .stop_ids = &.{258}, .chunk = 2, .clock = fakeClock };
    const first = try run(gpa, fake.engine(), &session, &tok, &.{ 'a', 'b', 'c', 'd' }, p, got.sink(), &ids);
    try std.testing.expectEqual(@as(usize, 0), first.stats.cached_tokens);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 'b', 'c', 'd', 'o', 'k' }, session.tokens.items);
    // The next turn repeats the conversation so far and adds to it.
    ids.clearRetainingCapacity();
    fake.base = 8;
    const second = try run(gpa, fake.engine(), &session, &tok, &.{ 'a', 'b', 'c', 'd', 'o', 'k', 258, 'e' }, p, got.sink(), &ids);
    try std.testing.expectEqual(@as(usize, 6), second.stats.cached_tokens);
    try std.testing.expectEqualStrings("okok", got.content.items);
    var cold: Session = .{};
    defer cold.deinit(gpa);
    const p_cold: Params = .{ .stop_ids = &.{258}, .reuse = false, .clock = fakeClock };
    ids.clearRetainingCapacity();
    const third = try run(gpa, fake.engine(), &session, &tok, &.{ 'a', 'b', 'c', 'd', 'o', 'k', 258, 'e' }, p_cold, got.sink(), &ids);
    try std.testing.expectEqual(@as(usize, 0), third.stats.cached_tokens);
}
