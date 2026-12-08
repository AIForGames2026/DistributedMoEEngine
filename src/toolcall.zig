//! Tool calls in a reply (TASK-75). Models write them in a few formats between markers:
//!
//!   Hermes, Qwen3:   <tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>
//!   Qwen3.5 on:      <tool_call><function=f><parameter=x>1</parameter></function></tool_call>
//!   GLM:             <tool_call>f<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>
//!   MiniMax:         <minimax:tool_call><invoke name="f"><parameter name="x">1</parameter></invoke></minimax:tool_call>
//!
//! gpt-oss's come through its channels (`completion.zig`), which hands them on as Hermes's.
const std = @import("std");
const openai = @import("openai.zig");

pub const Call = struct {
    name: []const u8,
    /// A JSON object.
    arguments: []const u8,
};

pub const Marker = struct { open: []const u8, close: []const u8 };

pub const markers = [_]Marker{
    .{ .open = "<tool_call>", .close = "</tool_call>" },
    .{ .open = "<minimax:tool_call>", .close = "</minimax:tool_call>" },
};

pub fn isMarker(text: []const u8) bool
{
    for (markers) |m|
    {
        if (std.mem.eql(u8, text, m.open) or std.mem.eql(u8, text, m.close))
        {
            return true;
        }
    }
    return false;
}

/// The calls in the text between a pair of markers, or none if it makes no sense. `tools` is the
/// request's list, whose schemas say which arguments are strings. Memory comes from `a`, an arena.
pub fn parse(a: std.mem.Allocator, text: []const u8, tools: ?std.json.Value) error{OutOfMemory}![]const Call
{
    const t = std.mem.trim(u8, text, " \t\r\n");
    if (std.mem.startsWith(u8, t, "{"))
    {
        return parseJson(a, t);
    }
    var calls: std.ArrayList(Call) = .empty;
    if (std.mem.startsWith(u8, t, "<function=") or std.mem.startsWith(u8, t, "<invoke name="))
    {
        const coder = std.mem.startsWith(u8, t, "<function=");
        var rest = t;
        while (std.mem.indexOf(u8, rest, if (coder) "<function=" else "<invoke name=")) |at|
        {
            rest = rest[at + (if (coder) "<function=".len else "<invoke name=".len) ..];
            const name_end = std.mem.indexOfScalar(u8, rest, '>') orelse break;
            const name = unquote(rest[0..name_end]);
            rest = rest[name_end + 1 ..];
            const close: []const u8 = if (coder) "</function>" else "</invoke>";
            const end = std.mem.indexOf(u8, rest, close) orelse rest.len;
            try calls.append(a, .{ .name = name, .arguments = try parameters(a, rest[0..end], if (coder) "<parameter=" else "<parameter name=", name, tools) });
            rest = rest[end..];
        }
        return calls.items;
    }
    const name_end = std.mem.indexOfAny(u8, t, "\n<") orelse t.len;
    const name = std.mem.trim(u8, t[0..name_end], " \t\r\n");
    if (!goodName(name))
    {
        return &.{};
    }
    var args: Args = try .init(a, name, tools);
    var rest = t[name_end..];
    while (between(rest, "<arg_key>", "</arg_key>")) |k|
    {
        const v = between(k.rest, "<arg_value>", "</arg_value>") orelse break;
        try args.add(std.mem.trim(u8, k.inner, " \t\r\n"), v.inner);
        rest = v.rest;
    }
    try calls.append(a, .{ .name = name, .arguments = try args.finish() });
    return calls.items;
}

fn goodName(name: []const u8) bool
{
    if (name.len == 0 or name.len > 128)
    {
        return false;
    }
    for (name) |ch|
    {
        if (!std.ascii.isAlphanumeric(ch) and ch != '_' and ch != '-' and ch != '.')
        {
            return false;
        }
    }
    return true;
}

fn unquote(s: []const u8) []const u8
{
    return std.mem.trim(u8, s, " \t\r\n\"'");
}

fn between(s: []const u8, open: []const u8, close: []const u8) ?struct { inner: []const u8, rest: []const u8 }
{
    const at = (std.mem.indexOf(u8, s, open) orelse return null) + open.len;
    const end = std.mem.indexOfPos(u8, s, at, close) orelse return null;
    return .{ .inner = s[at..end], .rest = s[end + close.len ..] };
}

fn parseJson(a: std.mem.Allocator, t: []const u8) error{OutOfMemory}![]const Call
{
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, t, .{}) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else &.{};
    const name = (if (v == .object) v.object.get("name") else null) orelse return &.{};
    if (name != .string)
    {
        return &.{};
    }
    const args = v.object.get("arguments") orelse v.object.get("parameters");
    const text = if (args) |x| switch (x) {
        .object => try std.json.Stringify.valueAlloc(a, x, .{}),
        .string => |s| s,
        else => "{}",
    } else "{}";
    const out = try a.alloc(Call, 1);
    out[0] = .{ .name = name.string, .arguments = text };
    return out;
}

fn parameters(a: std.mem.Allocator, body: []const u8, open: []const u8, name: []const u8, tools: ?std.json.Value) error{OutOfMemory}![]const u8
{
    var args: Args = try .init(a, name, tools);
    var rest = body;
    while (std.mem.indexOf(u8, rest, open)) |at|
    {
        rest = rest[at + open.len ..];
        const key_end = std.mem.indexOfScalar(u8, rest, '>') orelse break;
        const key = unquote(rest[0..key_end]);
        rest = rest[key_end + 1 ..];
        // A value may hold the closing tag's text, so the last one before the next parameter ends it.
        const next = std.mem.indexOf(u8, rest, open) orelse rest.len;
        const end = std.mem.lastIndexOf(u8, rest[0..next], "</parameter>") orelse next;
        var value = rest[0..end];
        if (std.mem.startsWith(u8, value, "\n"))
        {
            value = value[1..];
        }
        if (std.mem.endsWith(u8, value, "\n"))
        {
            value = value[0 .. value.len - 1];
        }
        try args.add(key, value);
        rest = rest[end..];
    }
    return args.finish();
}

/// Builds a call's JSON arguments from plain text values.
const Args = struct {
    a: std.mem.Allocator,
    schema: ?std.json.ObjectMap,
    out: std.ArrayList(u8) = .empty,

    fn init(a: std.mem.Allocator, name: []const u8, tools: ?std.json.Value) error{OutOfMemory}!Args
    {
        var self: Args = .{ .a = a, .schema = propertiesOf(name, tools) };
        try self.out.append(a, '{');
        return self;
    }

    fn add(self: *Args, key: []const u8, value: []const u8) error{OutOfMemory}!void
    {
        if (self.out.items.len > 1)
        {
            try self.out.append(self.a, ',');
        }
        try openai.writeString(self.a, &self.out, key);
        try self.out.append(self.a, ':');
        const kind: ?[]const u8 = if (self.schema) |s| typeOf(s, key) else null;
        const is_string = if (kind) |k| std.mem.eql(u8, k, "string") else false;
        if (!is_string)
        {
            const trimmed = std.mem.trim(u8, value, " \t\r\n");
            if (std.json.validate(self.a, trimmed) catch false)
            {
                return self.out.appendSlice(self.a, trimmed);
            }
        }
        try openai.writeString(self.a, &self.out, value);
    }

    fn finish(self: *Args) error{OutOfMemory}![]const u8
    {
        try self.out.append(self.a, '}');
        return self.out.items;
    }
};

fn propertiesOf(name: []const u8, tools: ?std.json.Value) ?std.json.ObjectMap
{
    const list = tools orelse return null;
    if (list != .array)
    {
        return null;
    }
    for (list.array.items) |t|
    {
        const f = if (t == .object) t.object.get("function") orelse continue else continue;
        if (f != .object)
        {
            continue;
        }
        const n = f.object.get("name") orelse continue;
        if (n != .string or !std.mem.eql(u8, n.string, name))
        {
            continue;
        }
        const p = f.object.get("parameters") orelse return null;
        const props = if (p == .object) p.object.get("properties") orelse return null else return null;
        return if (props == .object) props.object else null;
    }
    return null;
}

fn typeOf(schema: std.json.ObjectMap, key: []const u8) ?[]const u8
{
    const p = schema.get(key) orelse return null;
    const t = if (p == .object) p.object.get("type") orelse return null else return null;
    return if (t == .string) t.string else null;
}

fn expectCall(text: []const u8, name: []const u8, arguments: []const u8) !void
{
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\[{"type":"function","function":{"name":"grep","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"limit":{"type":"integer"}}}}}]
    , .{});
    const calls = try parse(a, text, tools);
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    try std.testing.expectEqualStrings(name, calls[0].name);
    try std.testing.expectEqualStrings(arguments, calls[0].arguments);
}

test "reads each format's tool calls"
{
    const want = "{\"pattern\":\"12\",\"limit\":5}";
    try expectCall("\n{\"name\": \"grep\", \"arguments\": {\"pattern\": \"12\", \"limit\": 5}}\n", "grep", want);
    try expectCall("\n<function=grep>\n<parameter=pattern>\n12\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n", "grep", want);
    try expectCall("grep\n<arg_key>pattern</arg_key>\n<arg_value>12</arg_value>\n<arg_key>limit</arg_key>\n<arg_value>5</arg_value>\n", "grep", want);
    try expectCall("\n<invoke name=\"grep\">\n<parameter name=\"pattern\">12</parameter>\n<parameter name=\"limit\">5</parameter>\n</invoke>\n", "grep", want);
    try expectCall("<function=grep>\n<parameter=pattern>\na\"b\n\nc\n</parameter>\n</function>", "grep", "{\"pattern\":\"a\\\"b\\n\\nc\"}");
    try expectCall("list_files", "list_files", "{}");
}

test "text that is no call gives none"
{
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "", "{", "{\"a\":1}", "not a call at all", "<function=" }) |t|
    {
        try std.testing.expectEqual(@as(usize, 0), (try parse(arena.allocator(), t, null)).len);
    }
}
