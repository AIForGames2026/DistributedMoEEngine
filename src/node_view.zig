//! A node's own read-only view of the cluster, served on loopback (port 47330 by default).
//!
//!   GET  /                    the page
//!   GET  /api/view            this node, its link, and the cluster as the operator last sent it
//!   POST /api/logs            {"file", "bytes"}: this node's log folder and that log's tail
//!   POST /v1/chat/completions passed on to the operator's API, with its API key if it has one
//!
//! It answers only requests addressed to 127.0.0.1 or localhost on its own port, so a web
//! page elsewhere cannot read it through a renamed address, and POSTs must come from the page.
const std = @import("std");
const http = @import("http.zig");
const sock = @import("sock.zig");
const plat = @import("plat.zig");
const proc = @import("proc.zig");
const tcp = @import("transport/tcp.zig");

const page_html = @embedFile("node.html");
const page_js = @embedFile("node.js");

pub const default_port: u16 = 47330;
const max_head = 16 << 10;
const max_body = 1 << 20;
const max_conns = 16;

var mutex: plat.Mutex = .{};
/// The cluster as the operator last sent it (JSON), owned.
var cluster: ?[]u8 = null;
var cluster_ns: u64 = 0;
var linked = false;
var name: []const u8 = "";
var log_dir: []const u8 = "";
var port: u16 = 0;
/// Where the operator's API is reached and its key, from the last view.
var api_host: []const u8 = "";
var api_port: u16 = 0;
var api_key: ?[]u8 = null;
var open_conns: std.atomic.Value(u32) = .init(0);

/// Starts serving on 127.0.0.1:`p`; false if the port is taken.
pub fn start(node_name: []const u8, logs: []const u8, p: u16) bool
{
    const lfd = sock.listenTcp(@bitCast([4]u8{ 127, 0, 0, 1 }), p, 16) catch return false;
    name = node_name;
    log_dir = logs;
    port = p;
    const t = std.Thread.spawn(.{}, acceptMain, .{lfd}) catch return false;
    t.detach();
    return true;
}

/// The operator page's port when this machine runs the operator, after a handoff.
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
}

/// Takes the operator's latest view: `{"api":{"host","port","key"},"state":{...}}`.
pub fn setView(host: []const u8, json: []const u8) void
{
    const gpa = std.heap.smp_allocator;
    const copy = gpa.dupe(u8, json) catch return;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const Api = struct { port: u16 = 0, key: ?[]const u8 = null };
    const V = struct { api: Api = .{} };
    const v = std.json.parseFromSliceLeaky(V, arena.allocator(), json, .{ .ignore_unknown_fields = true }) catch V{};
    mutex.acquire();
    defer mutex.release();
    if (cluster) |old|
    {
        gpa.free(old);
    }
    cluster = copy;
    cluster_ns = proc.monoNs();
    if (!std.mem.eql(u8, api_host, host))
    {
        // Requests under way may still read the old one, so it is kept.
        api_host = gpa.dupe(u8, host) catch api_host;
    }
    api_port = v.api.port;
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
        return send(fd, 200, "text/html; charset=utf-8", page_html, "Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'\r\nX-Frame-Options: DENY\r\n");
    }
    if (get and std.mem.eql(u8, head.path, "/node.js"))
    {
        return send(fd, 200, "text/javascript; charset=utf-8", page_js, "");
    }
    if (get and std.mem.eql(u8, head.path, "/api/view"))
    {
        return send(fd, 200, "application/json", try viewJson(a), "");
    }
    if (!std.mem.eql(u8, head.method, "POST"))
    {
        return sendError(a, fd, 405, "Use GET for the page and the view, POST for the rest.");
    }
    if (!http.sameOrigin(head))
    {
        return sendError(a, fd, 403, "Requests must come from this node's own page.");
    }
    if (std.mem.eql(u8, head.path, "/api/logs"))
    {
        const text = @import("node_agent.zig").logsJson(a, log_dir, null, body) catch return sendError(a, fd, 500, "Could not read the logs.");
        return send(fd, 200, "application/json", text, "");
    }
    if (std.mem.eql(u8, head.path, "/v1/chat/completions"))
    {
        return chat(a, fd, body);
    }
    return sendError(a, fd, 404, "Not found.");
}

fn viewJson(a: std.mem.Allocator) ![]const u8
{
    mutex.acquire();
    defer mutex.release();
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"name\":");
    try proc.jsonString(a, &out, name);
    const age: f64 = if (cluster_ns == 0) -1 else @as(f64, @floatFromInt(proc.monoNs() - cluster_ns)) / 1e9;
    try out.print(a, ",\"linked\":{},\"age_s\":{d:.1},\"chat\":{},\"operator_port\":{d},\"cluster\":", .{ linked, age, api_port != 0, operator_port });
    try out.appendSlice(a, cluster orelse "null");
    try out.append(a, '}');
    return out.items;
}

/// Passes a chat request on to the operator's API and streams its answer back.
fn chat(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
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
        return sendError(a, fd, 502, "The operator's API did not answer; it may listen only on its own machine (turn on Open to the network in its Settings).");
    };
    defer tcp.closeSocket(up);
    var req: std.ArrayList(u8) = .empty;
    try req.print(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n", .{ host, p, body.len });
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
    try out.appendSlice(a, "{\"error\":");
    try proc.jsonString(a, &out, message);
    try out.append(a, '}');
    return send(fd, status, "application/json", out.items, "");
}

