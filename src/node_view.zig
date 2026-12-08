//! A node's own page, served on loopback (port 47330 by default): the operator's page, restricted
//! to what a node may do.
//!
//!   GET  /                    the page, or the operator's if this machine runs the operator
//!   GET  /api/state           this node, its link, and the cluster as the operator last sent it
//!   POST /api/nodes/logs      {"file", "bytes"}: this node's log folder and that log's tail
//!   POST /api/sandbox         {"code", "files"}: runs Python in the sandbox, on this machine
//!   GET  /v1/models           passed on to the operator's API, with its API key if it has one
//!   POST /v1/chat/completions likewise
//!
//! It answers only requests addressed to 127.0.0.1 or localhost on its own port, so a web
//! page elsewhere cannot read it through a renamed address, and POSTs must come from the page.
const std = @import("std");
const http = @import("http.zig");
const sock = @import("sock.zig");
const plat = @import("plat.zig");
const proc = @import("proc.zig");
const sandbox = @import("sandbox.zig");
const tcp = @import("transport/tcp.zig");

const pages = [_]struct { path: []const u8, content_type: []const u8, text: []const u8 }{
    .{ .path = "/dashboard.js", .content_type = "text/javascript; charset=utf-8", .text = @embedFile("dashboard.js") },
    .{ .path = "/chat.js", .content_type = "text/javascript; charset=utf-8", .text = @embedFile("chat.js") },
    .{ .path = "/search.js", .content_type = "text/javascript; charset=utf-8", .text = @embedFile("search.js") },
    .{ .path = "/filework.js", .content_type = "text/javascript; charset=utf-8", .text = @embedFile("filework.js") },
    .{ .path = "/dashboard.css", .content_type = "text/css; charset=utf-8", .text = @embedFile("dashboard.css") },
};

pub const default_port: u16 = 47330;
const max_head = 16 << 10;
/// The same as the operator's, so a chat with images fits.
const max_body = 8 << 20;
const max_conns = 16;

var mutex: plat.Mutex = .{};
/// The cluster as the operator last sent it (JSON), owned.
var cluster: ?[]u8 = null;
var linked = false;
var me: Info = .{};
var engine: []const u8 = "";
var port: u16 = 0;
/// Where the operator's API is reached and its key, from the last view.
var api_host: []const u8 = "";
var api_port: u16 = 0;
/// Whether the operator's API takes requests from this machine.
var api_open = false;
var api_key: ?[]u8 = null;
var open_conns: std.atomic.Value(u32) = .init(0);

/// What the page shows about this node.
pub const Info = struct {
    name: []const u8 = "",
    version: []const u8 = "",
    models: []const u8 = "",
    log_dir: []const u8 = "",
    settings_file: ?[]const u8 = null,
    peer_port: u16 = 0,
    keep_vram_mb: u64 = 0,
    keep_ram_mb: u64 = 0,
    keep_disk_mb: u64 = 0,
    no_hdd: bool = false,
    no_stream: bool = false,
};

/// Starts serving on 127.0.0.1:`p`; false if the port is taken.
pub fn start(info: Info, engine_path: []const u8, p: u16) bool
{
    const lfd = sock.listenTcp(@bitCast([4]u8{ 127, 0, 0, 1 }), p, 16) catch return false;
    me = info;
    engine = engine_path;
    port = p;
    const t = std.Thread.spawn(.{}, acceptMain, .{lfd}) catch return false;
    t.detach();
    return true;
}

/// The operator page's port while this machine runs the operator, after a handoff; else 0.
var operator_port: u16 = 0;

pub fn setOperator(p: u16) void
{
    mutex.acquire();
    defer mutex.release();
    operator_port = p;
}

/// Whether the agent is linked to the operator now.
pub fn setLinked(yes: bool) void
{
    mutex.acquire();
    defer mutex.release();
    linked = yes;
    if (!yes)
    {
        if (cluster) |old|
        {
            std.heap.smp_allocator.free(old);
        }
        cluster = null;
    }
}

/// The operator page's port once it answers; 0 if this machine does not run the operator.
fn operatorReady() u16
{
    mutex.acquire();
    const p = operator_port;
    mutex.release();
    if (p == 0)
    {
        return 0;
    }
    const fd = tcp.connect("127.0.0.1", p, 1) catch return 0;
    tcp.closeSocket(fd);
    return p;
}

/// Takes the operator's latest view: `{"api":{"port","open","key"},"state":{...}}`.
pub fn setView(host: []const u8, json: []const u8) void
{
    const gpa = std.heap.smp_allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const Api = struct { port: u16 = 0, open: bool = false, key: ?[]const u8 = null };
    const V = struct { api: Api = .{}, state: std.json.Value = .null };
    const v = std.json.parseFromSliceLeaky(V, arena.allocator(), json, .{ .ignore_unknown_fields = true }) catch return;
    // Only the state goes to the page, never the API key sent beside it.
    const copy = std.json.Stringify.valueAlloc(gpa, v.state, .{}) catch return;
    mutex.acquire();
    defer mutex.release();
    if (cluster) |old|
    {
        gpa.free(old);
    }
    cluster = copy;
    if (!std.mem.eql(u8, api_host, host))
    {
        // Requests under way may still read the old one, so it is kept.
        api_host = gpa.dupe(u8, host) catch api_host;
    }
    api_port = v.api.port;
    api_open = v.api.open or std.mem.startsWith(u8, host, "127.");
    if (api_key) |k|
    {
        std.crypto.secureZero(u8, k);
        gpa.free(k);
    }
    api_key = if (v.api.key) |k| gpa.dupe(u8, k) catch null else null;
}

fn acceptMain(lfd: sock.Fd) void
{
    while (true)
    {
        const fd = sock.accept(lfd) orelse continue;
        if (open_conns.fetchAdd(1, .acq_rel) >= max_conns)
        {
            _ = open_conns.fetchSub(1, .acq_rel);
            sock.close(fd);
            continue;
        }
        const t = std.Thread.spawn(.{}, connMain, .{fd}) catch {
            _ = open_conns.fetchSub(1, .acq_rel);
            sock.close(fd);
            continue;
        };
        t.detach();
    }
}

fn connMain(fd: sock.Fd) void
{
    defer _ = open_conns.fetchSub(1, .acq_rel);
    defer sock.close(fd);
    sock.setTimeouts(fd, 10, 30);
    var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena.deinit();
    handle(arena.allocator(), fd) catch {};
}

/// True for a Host header naming this server on loopback.
fn localHost(host: ?[]const u8) bool
{
    const h = host orelse return false;
    var buf: [32]u8 = undefined;
    for ([_][]const u8{ "127.0.0.1", "localhost" }) |n|
    {
        const want = std.fmt.bufPrint(&buf, "{s}:{d}", .{ n, port }) catch return false;
        if (std.ascii.eqlIgnoreCase(h, want))
        {
            return true;
        }
    }
    return false;
}

fn handle(a: std.mem.Allocator, fd: sock.Fd) !void
{
    var buf: std.ArrayList(u8) = .empty;
    var head: http.Head = undefined;
    while (true)
    {
        if (http.parseHead(buf.items, max_head)) |h|
        {
            head = h;
            if (h.content_length > max_body)
            {
                return sendError(a, fd, 413, "The request body is too large.");
            }
            if (buf.items.len >= h.len + h.content_length)
            {
                break;
            }
        }
        else |err| switch (err)
        {
            error.Incomplete => {},
            else => return sendError(a, fd, 400, "Malformed HTTP request."),
        }
        try buf.ensureUnusedCapacity(a, 64 << 10);
        const n = sock.recv(fd, buf.unusedCapacitySlice());
        if (n <= 0)
        {
            return;
        }
        buf.items.len += @intCast(n);
    }
    const body = buf.items[head.len..][0..head.content_length];
    if (!localHost(head.host))
    {
        return sendError(a, fd, 421, "Open this page at 127.0.0.1 or localhost.");
    }
    const get = std.mem.eql(u8, head.method, "GET");
    if (get and std.mem.eql(u8, head.path, "/"))
    {
        const op = operatorReady();
        if (op != 0)
        {
            return send(fd, 303, "text/plain", "", try std.fmt.allocPrint(a, "Location: http://127.0.0.1:{d}/\r\n", .{op}));
        }
        return send(fd, 200, "text/html; charset=utf-8", @embedFile("dashboard.html"), @import("dashboard.zig").page_headers);
    }
    if (get)
    {
        for (pages) |p|
        {
            if (std.mem.eql(u8, head.path, p.path))
            {
                return send(fd, 200, p.content_type, p.text, "");
            }
        }
    }
    if (get and std.mem.eql(u8, head.path, "/api/state"))
    {
        return send(fd, 200, "application/json", try stateJson(a), "");
    }
    if (get and std.mem.eql(u8, head.path, "/v1/models"))
    {
        if (!http.sameOrigin(head))
        {
            return sendError(a, fd, 403, "Requests must come from this node's own page.");
        }
        return passOn(a, fd, "GET", "/v1/models", "");
    }
    if (!std.mem.eql(u8, head.method, "POST"))
    {
        return sendError(a, fd, 405, "Only the operator can do that.");
    }
    if (!http.sameOrigin(head))
    {
        return sendError(a, fd, 403, "Requests must come from this node's own page.");
    }
    if (std.mem.eql(u8, head.path, "/api/nodes/logs"))
    {
        const text = @import("node_agent.zig").logsJson(a, me.log_dir, @import("node_agent.zig").homeDir(me.settings_file), body) catch return sendError(a, fd, 500, "Could not read the logs.");
        return send(fd, 200, "application/json", text, "");
    }
    if (std.mem.eql(u8, head.path, "/api/sandbox"))
    {
        const out = sandbox.run(a, body, engine, me.log_dir) catch |err|
        {
            if (err == error.Busy)
            {
                return sendError(a, fd, 409, sandbox.busy_message);
            }
            std.debug.print("node: sandbox: {t}\n", .{err});
            return sendError(a, fd, 500, sandbox.failed_message);
        };
        return send(fd, 200, "application/json", try std.json.Stringify.valueAlloc(a, .{ .output = out }, .{}), "");
    }
    if (std.mem.eql(u8, head.path, "/v1/chat/completions"))
    {
        return passOn(a, fd, "POST", "/v1/chat/completions", body);
    }
    return sendError(a, fd, 404, "Only the operator can do that.");
}

fn stateJson(a: std.mem.Allocator) ![]const u8
{
    const op = operatorReady();
    mutex.acquire();
    defer mutex.release();
    var out: std.ArrayList(u8) = .empty;
    const node = .{ .name = me.name, .linked = linked, .chat = api_port != 0 and api_open, .operator_host = api_host, .operator_port = op, .info = me };
    try out.print(a, "{{\"node\":{s},\"cluster\":", .{try std.json.Stringify.valueAlloc(a, node, .{})});
    try out.appendSlice(a, cluster orelse "null");
    try out.append(a, '}');
    return out.items;
}

/// Passes a request on to the operator's API and streams its answer back.
fn passOn(a: std.mem.Allocator, fd: sock.Fd, method: []const u8, path: []const u8, body: []const u8) !void
{
    mutex.acquire();
    const host = api_host;
    const p = api_port;
    const key = if (api_key) |k| try a.dupe(u8, k) else null;
    mutex.release();
    if (p == 0 or host.len == 0)
    {
        return sendError(a, fd, 503, "This node has not heard from the operator yet.");
    }
    const up = tcp.connect(host, p, 1) catch {
        return sendError(a, fd, 502, "The operator's API did not answer; it may listen only on its own machine (turn on \"Let other machines open this page\" in its Settings).");
    };
    defer tcp.closeSocket(up);
    var req: std.ArrayList(u8) = .empty;
    try req.print(a, "{s} {s} HTTP/1.1\r\nHost: {s}:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n", .{ method, path, host, p, body.len });
    if (key) |k|
    {
        try req.print(a, "Authorization: Bearer {s}\r\n", .{k});
    }
    try req.appendSlice(a, "\r\n");
    try req.appendSlice(a, body);
    try sock.sendAll(up, req.items);
    sock.setTimeouts(fd, 0, 30);
    var chunk: [64 << 10]u8 = undefined;
    while (true)
    {
        const n = sock.recv(up, &chunk);
        if (n <= 0)
        {
            return;
        }
        sock.sendAll(fd, chunk[0..@intCast(n)]) catch return;
    }
}

fn send(fd: sock.Fd, status: u16, content_type: []const u8, body: []const u8, extra: []const u8) !void
{
    var head: [1024]u8 = undefined;
    const h = try std.fmt.bufPrint(&head, "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n{s}Connection: close\r\n\r\n", .{ status, http.reason(status), content_type, body.len, extra });
    try sock.sendAll(fd, h);
    try sock.sendAll(fd, body);
}

fn sendError(a: std.mem.Allocator, fd: sock.Fd, status: u16, message: []const u8) !void
{
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"error\":{\"message\":");
    try proc.jsonString(a, &out, message);
    try out.appendSlice(a, "}}");
    return send(fd, status, "application/json", out.items, "");
}

