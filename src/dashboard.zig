//! The operator dashboard behind `tfswarm dashboard` (TASK-25). Linux and Windows (TASK-43).
//!
//!   tfswarm dashboard --models DIR [--listen [IP:]PORT] [--node-port P]
//!                   [--token-file F] [--node-secret-file F] [--api-key-file F]
//!                   [--nodes-file F] [--engine PATH] [--router-port P]
//!                   [--expert-port P] [--log-dir DIR]
//!   tfswarm dashboard --settings FILE [options]
//!
//! With `--settings` (TASK-44, as the Windows tray launcher starts it) the
//! options come from that file, the secrets, nodes and logs sit beside it, and
//! the page's Settings panel edits it; options after it still override.
//!
//! A supervisor on the machine that runs rank 0. It serves a page where an
//! operator signs in with the admin token, approves node agents (`tfswarm node`)
//! as they link, loads a model across the chosen nodes, and chats with it. It
//! starts the router (rank 0, with `--serve` on a local port) as its own child,
//! tells each node's agent to start one expert rank, and stops them all again.
//! Adding a node takes effect on the next load. The OpenAI-compatible API that
//! harnesses call is the dashboard's own `/v1`, passed through to the router.
//!
//!   GET  /                       the dashboard page
//!   POST /api/login, /api/logout
//!   GET  /api/state              nodes, models and the run       (signed in)
//!   POST /api/nodes/approve      {"name"}                        (signed in)
//!   POST /api/nodes/forget       {"name"}                        (signed in)
//!   POST /api/load               {"model", "nodes", ...}         (signed in)
//!   POST /api/stop                                               (signed in)
//!   POST /api/shares             {"repo", "revision", "file", "nodes", "source"}  (signed in, TASK-55)
//!   POST /api/shares/verify      runs the share's relay again    (signed in)
//!   GET  /live, /telemetry       the router's live diagram       (signed in)
//!   GET  /api/settings, POST /api/settings, POST /api/restart  (signed in, TASK-44)
//!   POST /api/login-link         a one-time sign-in link        (admin token, not from a page)
//!   GET  /signin/CODE            signs in once with that link, then goes to /
//!   /v1/...                      the router's API (the API key, if set, or signed in)
//!
//! Every control action needs a session cookie from the login or the admin
//! token as a Bearer header, and POSTs from pages served elsewhere are refused.
//! It binds to 127.0.0.1 unless told otherwise; it speaks plain HTTP, so put a
//! TLS proxy in front of it anywhere but a private network.
const std = @import("std");
const c = std.c;
const http = @import("http.zig");
const sock = @import("sock.zig");
const plat = @import("plat.zig");
const openai = @import("openai.zig");
const auth = @import("auth.zig");
const proc = @import("proc.zig");
const tcp = @import("transport/tcp.zig");
const node_agent = @import("node_agent.zig");
const indexer = @import("indexer.zig");
const settings_file = @import("settings.zig");
const share = @import("share.zig");
const share_node = @import("share_node.zig");
const fetch = @import("fetch.zig");
const mf = @import("model_file.zig");
const loader = @import("loader.zig");
const placement = @import("placement.zig");
const build_options = @import("build_options");

const page_html = @embedFile("dashboard.html");
const page_js = @embedFile("dashboard.js");

const max_nodes = 32;
const max_conns = 64;
const max_head = 16 << 10;
const max_body = 8 << 20;
/// A node that has sent nothing for this long is dropped.
const node_timeout_ns = 8 * std.time.ns_per_s;
const cookie_name = "tf_session";

const Options = struct {
    addr: u32 = @bitCast([4]u8{ 127, 0, 0, 1 }),
    port: u16 = 8080,
    node_port: u16 = node_agent.default_port,
    token_file: []const u8 = "dashboard.token",
    secret_file: []const u8 = "node.secret",
    api_key_file: ?[]const u8 = null,
    nodes_file: []const u8 = "dashboard.nodes",
    models: []const u8 = "",
    engine: []const u8 = "/proc/self/exe",
    router_port: u16 = 18080,
    expert_port: u16 = 47401,
    log_dir: []const u8 = "dashboard-logs",
    settings_path: ?[]const u8 = null,
    /// Whether the Load form starts with the GPU ticked; null follows the engine build.
    gpu: ?bool = null,
    placement: settings_file.Placement = .{},
};

const loopback: u32 = @bitCast([4]u8{ 127, 0, 0, 1 });

const restart_code = settings_file.restart_code;

/// A node agent as the dashboard knows it.
const Node = struct {
    name_buf: [64]u8 = undefined,
    name_len: usize = 0,
    approved: bool = false,
    /// The live link, while the agent is connected.
    conn: ?*Conn = null,
    addr: u32 = 0,
    /// Its latest report (JSON), owned.
    report: ?[]u8 = null,
    /// Its latest answer to a share command (JSON), owned, until taken.
    answer: ?[]u8 = null,
    seen_ns: u64 = 0,
    /// The kernel's round trip on its link, for the placement planner.
    rtt_us: u32 = 0,

    fn name(self: *const Node) []const u8
    {
        return self.name_buf[0..self.name_len];
    }
};

/// One agent's link; sends are serialized by `mutex`.
const Conn = struct {
    link: auth.Link,
    mutex: plat.Mutex = .{},

    fn send(self: *Conn, kind: auth.Kind, body: []const u8) !void
    {
        self.mutex.acquire();
        defer self.mutex.release();
        try self.link.send(kind, body);
    }
};

const RunState = enum { idle, starting, running, stopping, failed };

/// Everything one load needs, built when the request is checked.
const Plan = struct {
    arena: std.heap.ArenaAllocator,
    model: []const u8,
    /// Node names, rank 1 first.
    nodes: []const []const u8,
    /// The start command for each node.
    starts: []const []const u8,
    router_argv: []const []const u8,
    /// The settings as JSON, for the page.
    settings: []const u8,
    /// Each rank's share by tier as JSON, for the page; empty without a plan.
    placed: []const u8 = "",
    /// No use counts yet: send a few prompts once it runs, so the next load has some.
    calibrate: bool = false,
};

const State = struct {
    mutex: plat.Mutex = .{},
    nodes: [max_nodes]Node = @splat(.{}),
    run: RunState = .idle,
    message: std.ArrayList(u8) = .empty,
    since_ns: u64 = 0,
    plan: ?*Plan = null,
    /// What the supervisor should do next.
    pending: ?*Plan = null,
    stop_requested: bool = false,
    restart_requested: bool = false,
    router_pid: ?i32 = null,

    fn lock(self: *State) void
    {
        self.mutex.acquire();
    }

    fn unlock(self: *State) void
    {
        self.mutex.release();
    }

    fn find(self: *State, name: []const u8) ?*Node
    {
        for (&self.nodes) |*n|
        {
            if (n.name_len > 0 and std.mem.eql(u8, n.name(), name))
            {
                return n;
            }
        }
        return null;
    }

    fn add(self: *State, name: []const u8) ?*Node
    {
        if (self.find(name)) |n|
        {
            return n;
        }
        for (&self.nodes) |*n|
        {
            if (n.name_len == 0)
            {
                n.* = .{ .name_len = name.len };
                @memcpy(n.name_buf[0..name.len], name);
                return n;
            }
        }
        return null;
    }

    /// Sets the run's status line; call with the lock held.
    fn say(self: *State, comptime fmt: []const u8, args: anytype) void
    {
        self.message.clearRetainingCapacity();
        self.message.print(gpa_global, fmt, args) catch {};
        var t: [16]u8 = undefined;
        std.debug.print("{s} dashboard: {s}\n", .{ stamp(&t), self.message.items });
    }
};

var state: State = .{};
var sessions: auth.Sessions = .{};
var opts_global: Options = .{};
var gpa_global: std.mem.Allocator = undefined;
var admin_token: []const u8 = "";
var node_secret: []const u8 = "";
var api_key: ?[]const u8 = null;
var engine_path: []const u8 = "";
var login_mutex: plat.Mutex = .{};
var open_conns: std.atomic.Value(usize) = .init(0);
/// The options it started with; the live ones in `opts_global` change with the Settings panel.
var started_opts: Options = .{};

/// One-time sign-in links handed to the tray launcher.
const LoginCode = struct {
    hex: [32]u8 = undefined,
    expires_ns: u64 = 0,
};
var login_codes: [8]LoginCode = @splat(.{});
var codes_mutex: plat.Mutex = .{};
const code_ttl_ns = 60 * std.time.ns_per_s;

const usage =
    \\usage: tfswarm dashboard --models DIR [--listen [IP:]PORT] [--node-port P] [--token-file F]
    \\                       [--node-secret-file F] [--api-key-file F] [--nodes-file F] [--engine PATH]
    \\                       [--router-port P] [--expert-port P] [--log-dir DIR]
    \\       tfswarm dashboard --settings FILE [options]
    \\
;

pub fn main(gpa: std.mem.Allocator, args: []const []const u8) !void
{
    gpa_global = gpa;
    var opts: Options = .{};
    for (args, 0..) |arg, j|
    {
        if (std.mem.eql(u8, arg, "--settings") and j + 1 < args.len)
        {
            try applySettings(gpa, &opts, args[j + 1]);
        }
    }
    var i: usize = 0;
    while (i < args.len) : (i += 2)
    {
        if (i + 1 >= args.len)
        {
            std.debug.print(usage, .{});
            std.process.exit(2);
        }
        const k = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, k, "--listen"))
        {
            if (std.mem.indexOfScalar(u8, v, ':')) |colon|
            {
                opts.addr = try tcp.parseIp4(v[0..colon]);
                opts.port = try std.fmt.parseInt(u16, v[colon + 1 ..], 10);
            }
            else
            {
                opts.port = try std.fmt.parseInt(u16, v, 10);
            }
        }
        else if (std.mem.eql(u8, k, "--node-port"))
        {
            opts.node_port = try std.fmt.parseInt(u16, v, 10);
        }
        else if (std.mem.eql(u8, k, "--token-file"))
        {
            opts.token_file = v;
        }
        else if (std.mem.eql(u8, k, "--node-secret-file"))
        {
            opts.secret_file = v;
        }
        else if (std.mem.eql(u8, k, "--api-key-file"))
        {
            opts.api_key_file = v;
        }
        else if (std.mem.eql(u8, k, "--nodes-file"))
        {
            opts.nodes_file = v;
        }
        else if (std.mem.eql(u8, k, "--models"))
        {
            opts.models = v;
        }
        else if (std.mem.eql(u8, k, "--engine"))
        {
            opts.engine = v;
        }
        else if (std.mem.eql(u8, k, "--router-port"))
        {
            opts.router_port = try std.fmt.parseInt(u16, v, 10);
        }
        else if (std.mem.eql(u8, k, "--expert-port"))
        {
            opts.expert_port = try std.fmt.parseInt(u16, v, 10);
        }
        else if (std.mem.eql(u8, k, "--log-dir"))
        {
            opts.log_dir = v;
        }
        else if (std.mem.eql(u8, k, "--settings"))
        {
            // Already read, before the other options.
        }
        else
        {
            std.debug.print("dashboard: unknown option {s}\n" ++ usage, .{k});
            std.process.exit(2);
        }
    }
    // With a settings file, the models folder can still be chosen on the Settings panel.
    if (opts.models.len == 0 and opts.settings_path == null)
    {
        std.debug.print(usage, .{});
        std.process.exit(2);
    }
    opts_global = opts;
    started_opts = opts;
    admin_token = try auth.loadSecret(gpa, opts.token_file, "admin token");
    node_secret = try auth.loadSecret(gpa, opts.secret_file, "node secret");
    if (opts.api_key_file) |f|
    {
        api_key = try auth.loadSecret(gpa, f, "API key");
    }
    var engine_buf: [4096]u8 = undefined;
    const engine_z = try gpa.dupeSentinel(u8, opts.engine, 0);
    defer gpa.free(engine_z);
    engine_path = try gpa.dupe(u8, plat.selfExe(engine_z, &engine_buf) orelse {
        std.debug.print("dashboard: cannot find the engine at {s}\n", .{opts.engine});
        std.process.exit(2);
    });
    const log_z = try gpa.dupeSentinel(u8, opts.log_dir, 0);
    defer gpa.free(log_z);
    plat.makeDir(log_z);
    loadApproved(gpa);
    // A Hugging Face token for gated models stays here; the nodes never see it.
    const token_path = if (opts.settings_path) |sp| try settings_file.beside(gpa, sp, "hf.token") else "hf.token";
    if (proc.readSmall(gpa, token_path)) |t|
    {
        const trimmed = std.mem.trim(u8, t, " \r\n\t");
        if (trimmed.len > 0)
        {
            hf_token = trimmed;
            std.debug.print("dashboard: a Hugging Face token from {s} is used for gated models\n", .{token_path});
        }
    }
    try indexer.start(opts.models);

    const web_fd = try listenOn(opts.addr, opts.port);
    const node_fd = try listenOn(0, opts.node_port);
    _ = try std.Thread.spawn(.{}, nodeAccept, .{node_fd});
    _ = try std.Thread.spawn(.{}, webAccept, .{web_fd});
    var ip: [16]u8 = undefined;
    std.debug.print("dashboard: http://{s}:{d}/ (sign in with the token in {s}); node agents link on port {d} with the secret in {s}; engine {s}\n", .{
        proc.formatIp4(opts.addr, &ip), opts.port, opts.token_file, opts.node_port, opts.secret_file, engine_path,
    });
    std.debug.print("dashboard: the OpenAI-compatible API is at http://{s}:{d}/v1 once a model is loaded{s}\n", .{ proc.formatIp4(opts.addr, &ip), opts.port, if (api_key != null) " (with the API key)" else "" });
    const b: [4]u8 = @bitCast(opts.addr);
    if (b[0] != 127)
    {
        std.debug.print("dashboard: listening beyond this machine over plain HTTP; use it only on a private network or behind a TLS proxy\n", .{});
    }
    if (opts.settings_path) |p|
    {
        std.debug.print("dashboard: settings from {s}{s}\n", .{ p, if (opts.models.len == 0) "; no models folder is set yet" else "" });
    }
    // The supervisor runs on this thread, which lives as long as the router it starts.
    supervise();
}

/// Takes the options, and the paths of the secrets, nodes and logs, from a settings file.
fn applySettings(gpa: std.mem.Allocator, opts: *Options, path: []const u8) !void
{
    const s = settings_file.load(gpa, path) orelse {
        std.debug.print("dashboard: cannot read the settings in {s}\n", .{path});
        std.process.exit(2);
    };
    const d = s.dashboard;
    opts.settings_path = path;
    opts.models = d.models;
    opts.addr = if (d.open_to_network) 0 else loopback;
    opts.port = d.port;
    opts.node_port = d.node_port;
    opts.router_port = d.router_port;
    opts.expert_port = d.expert_port;
    opts.token_file = try settings_file.beside(gpa, path, "dashboard.token");
    opts.secret_file = try settings_file.beside(gpa, path, "node.secret");
    opts.nodes_file = try settings_file.beside(gpa, path, "dashboard.nodes");
    opts.log_dir = try settings_file.beside(gpa, path, "dashboard-logs");
    opts.api_key_file = if (d.api_key) try settings_file.beside(gpa, path, "api.key") else null;
    opts.gpu = d.gpu;
    opts.placement = d.placement;
}

fn listenOn(addr: u32, port: u16) !sock.Fd
{
    return sock.listenTcp(addr, port, 64) catch |err|
    {
        if (err == error.AddressInUse)
        {
            std.debug.print("dashboard: port {d} is in use\n", .{port});
        }
        return err;
    };
}

fn stamp(buf: *[16]u8) []const u8
{
    const ms = plat.unixMs();
    const day = ms % (24 * 3600 * 1000);
    return std.fmt.bufPrint(buf, "{d:0>2}:{d:0>2}:{d:0>2}.{d:0>3}", .{ day / 3600000, day / 60000 % 60, day / 1000 % 60, day % 1000 }) catch unreachable;
}

/// Reads the approved node names, one per line.
fn loadApproved(gpa: std.mem.Allocator) void
{
    const text = proc.readSmall(gpa, opts_global.nodes_file) orelse return;
    defer gpa.free(text);
    var it = std.mem.tokenizeAny(u8, text, " \r\n");
    var count: usize = 0;
    while (it.next()) |name|
    {
        if (auth.validName(name))
        {
            if (state.add(name)) |n|
            {
                n.approved = true;
                count += 1;
            }
        }
    }
    std.debug.print("dashboard: {d} approved node{s} from {s}\n", .{ count, if (count == 1) "" else "s", opts_global.nodes_file });
}

/// Writes the approved node names; call with the lock held.
fn saveApproved() void
{
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa_global);
    for (&state.nodes) |*n|
    {
        if (n.name_len > 0 and n.approved)
        {
            out.print(gpa_global, "{s}\n", .{n.name()}) catch return;
        }
    }
    const tmp = std.fmt.allocPrintSentinel(gpa_global, "{s}.tmp", .{opts_global.nodes_file}, 0) catch return;
    defer gpa_global.free(tmp);
    const dst = gpa_global.dupeSentinel(u8, opts_global.nodes_file, 0) catch return;
    defer gpa_global.free(dst);
    _ = plat.replaceFile(tmp, dst, out.items);
}

fn nodeAccept(lfd: sock.Fd) void
{
    while (true)
    {
        const got = sock.acceptFrom(lfd) orelse continue;
        const fd = got.fd;
        if (open_conns.fetchAdd(1, .acq_rel) >= max_conns)
        {
            _ = open_conns.fetchSub(1, .acq_rel);
            sock.close(fd);
            continue;
        }
        const t = std.Thread.spawn(.{}, nodeConn, .{ fd, got.addr }) catch {
            _ = open_conns.fetchSub(1, .acq_rel);
            sock.close(fd);
            continue;
        };
        t.detach();
    }
}

/// One agent's link: the handshake, then its reports until it goes quiet or away.
fn nodeConn(fd: sock.Fd, addr: u32) void
{
    defer _ = open_conns.fetchSub(1, .acq_rel);
    defer sock.close(fd);
    const gpa = gpa_global;
    const conn = gpa.create(Conn) catch return;
    defer gpa.destroy(conn);
    conn.* = .{ .link = auth.Link.init(gpa, fd, false) catch return };
    defer conn.link.deinit(gpa);
    var ip: [16]u8 = undefined;
    var name_buf: [64]u8 = undefined;
    const got = auth.handshakeDashboard(&conn.link, node_secret, &name_buf) catch |err| {
        std.debug.print("dashboard: refused a node link from {s}: {t}\n", .{ proc.formatIp4(addr, &ip), err });
        return;
    };
    var name_copy: [64]u8 = undefined;
    @memcpy(name_copy[0..got.len], got);
    const name = name_copy[0..got.len];
    {
        state.lock();
        defer state.unlock();
        const n = state.add(name) orelse {
            conn.send(.refuse, "The dashboard has no room for more nodes.") catch {};
            return;
        };
        if (n.conn != null)
        {
            conn.send(.refuse, "A node with this name is already linked.") catch {};
            std.debug.print("dashboard: refused a second link for node {s} from {s}\n", .{ name, proc.formatIp4(addr, &ip) });
            return;
        }
        n.conn = conn;
        n.addr = addr;
        n.seen_ns = proc.monoNs();
        std.debug.print("dashboard: node {s} linked from {s}{s}\n", .{ name, proc.formatIp4(addr, &ip), if (n.approved) "" else ", waiting for approval" });
    }
    var why: []const u8 = "link closed";
    while (true)
    {
        const f = conn.link.recv(1000) catch |err| {
            why = @errorName(err);
            break;
        };
        state.lock();
        const n = state.find(name).?;
        if (f == null)
        {
            const quiet = proc.monoNs() - n.seen_ns > node_timeout_ns;
            state.unlock();
            if (quiet)
            {
                why = "no report for 8 s";
                break;
            }
            continue;
        }
        n.seen_ns = proc.monoNs();
        if (f.?.kind == .answer and validJson(f.?.body))
        {
            if (gpa.dupe(u8, f.?.body) catch null) |cp|
            {
                if (n.answer) |old|
                {
                    gpa.free(old);
                }
                n.answer = cp;
            }
            state.unlock();
            continue;
        }
        if (f.?.kind != .report or !validJson(f.?.body))
        {
            state.unlock();
            std.debug.print("dashboard: node {s} sent a kind {d} frame of {d} bytes that is not valid here\n", .{ name, @intFromEnum(f.?.kind), f.?.body.len });
            why = "sent a frame it should not";
            break;
        }
        const copy = gpa.dupe(u8, f.?.body) catch null;
        if (copy) |cp|
        {
            if (n.report) |old|
            {
                gpa.free(old);
            }
            n.report = cp;
        }
        n.rtt_us = sock.rttUs(fd) orelse n.rtt_us;
        state.unlock();
    }
    state.lock();
    const n = state.find(name).?;
    n.conn = null;
    state.unlock();
    std.debug.print("dashboard: node {s} went offline ({s})\n", .{ name, why });
}

fn validJson(body: []const u8) bool
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{}) catch return false;
    return v == .object;
}

/// The parts of a node's report the dashboard acts on.
const Report = struct {
    advertise: ?[]const u8 = null,
    models: []const struct { name: []const u8, bytes: u64 } = &.{},
    rdma: []const struct { dev: []const u8, ips: []const []const u8 } = &.{},
    shares: []const struct { model: []const u8, rank: u16, ranks: u16, state: []const u8 } = &.{},
    rank: ?struct { rank: u16, state: []const u8, exit: ?u8 = null } = null,
    mem_available_mb: u64 = 0,
    gpu: ?[]const u8 = null,
    tiers: proc.Tiers = .{},
    limits: node_agent.Limits = .{},
};

fn parseReport(a: std.mem.Allocator, body: []const u8) ?Report
{
    return std.json.parseFromSliceLeaky(Report, a, body, .{ .ignore_unknown_fields = true }) catch null;
}

fn webAccept(lfd: sock.Fd) void
{
    while (true)
    {
        const fd = sock.accept(lfd) orelse continue;
        if (open_conns.fetchAdd(1, .acq_rel) >= max_conns)
        {
            _ = open_conns.fetchSub(1, .acq_rel);
            sendSimple(fd, 503, "application/json", "{\"error\":\"The dashboard is busy.\"}", "") catch {};
            sock.close(fd);
            continue;
        }
        const t = std.Thread.spawn(.{}, webConn, .{fd}) catch {
            _ = open_conns.fetchSub(1, .acq_rel);
            sock.close(fd);
            continue;
        };
        t.detach();
    }
}

fn webConn(fd: sock.Fd) void
{
    defer _ = open_conns.fetchSub(1, .acq_rel);
    defer sock.close(fd);
    sock.setTimeouts(fd, 10, 30);
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    handle(arena.allocator(), fd) catch {};
}

/// Reads one request and answers it.
fn handle(a: std.mem.Allocator, fd: sock.Fd) !void
{
    var buf: std.ArrayList(u8) = .empty;
    var head: http.Head = undefined;
    var continued = false;
    while (true)
    {
        if (http.parseHead(buf.items, max_head)) |h|
        {
            head = h;
            if (h.content_length > max_body)
            {
                return apiError(fd, 413, "The request body is too large.");
            }
            if (buf.items.len >= h.len + h.content_length)
            {
                break;
            }
            if (h.expect_continue and !continued)
            {
                try sendAll(fd, "HTTP/1.1 100 Continue\r\n\r\n");
                continued = true;
            }
        }
        else |err| switch (err)
        {
            error.Incomplete => {},
            error.LengthRequired => return apiError(fd, 411, "Send the body with a Content-Length."),
            error.TooLarge => return apiError(fd, 413, "The request head is too large."),
            error.BadRequest => return apiError(fd, 400, "Malformed HTTP request."),
        }
        try buf.ensureUnusedCapacity(a, 64 << 10);
        const n = sock.recv(fd, buf.unusedCapacitySlice());
        if (n <= 0)
        {
            return;
        }
        buf.items.len += @intCast(n);
    }
    const raw = buf.items[0 .. head.len + head.content_length];
    const body = raw[head.len..];
    const path = head.path;
    const get = std.mem.eql(u8, head.method, "GET");
    const post = std.mem.eql(u8, head.method, "POST");

    if (std.mem.eql(u8, path, "/") and get)
    {
        return sendSimple(fd, 200, "text/html; charset=utf-8", page_html, page_headers);
    }
    if (std.mem.eql(u8, path, "/dashboard.js") and get)
    {
        return sendSimple(fd, 200, "text/javascript; charset=utf-8", page_js, "");
    }
    if (std.mem.eql(u8, path, "/health"))
    {
        return sendSimple(fd, 200, "application/json", "{\"status\":\"ok\"}", "");
    }
    if (std.mem.startsWith(u8, path, "/v1/"))
    {
        if (currentApiKey()) |key|
        {
            const ok_key = if (head.authorization) |h| (if (auth.bearer(h)) |t| auth.secretEql(t, key) else false) else false;
            if (!ok_key and !signedIn(head))
            {
                return sendOpenAiError(fd, 401, "This endpoint needs the API key as a Bearer token.", "authentication_error");
            }
        }
        if (!routerUp())
        {
            return sendOpenAiError(fd, 503, "No model is loaded; load one from the dashboard first.", "server_error");
        }
        return proxy(a, fd, raw, null);
    }
    if (std.mem.eql(u8, path, "/api/login"))
    {
        if (!post)
        {
            return apiError(fd, 405, "Use POST.");
        }
        if (!http.sameOrigin(head))
        {
            return apiError(fd, 403, "Sign in from the dashboard's own page.");
        }
        return login(a, fd, body);
    }
    if (std.mem.startsWith(u8, path, "/signin/") and get)
    {
        return signinLink(a, fd, path["/signin/".len..]);
    }
    if (std.mem.eql(u8, path, "/api/login-link"))
    {
        if (!post)
        {
            return apiError(fd, 405, "Use POST.");
        }
        // Only a program holding the admin token may ask, never a page in a browser.
        const t = if (head.authorization) |h| auth.bearer(h) else null;
        if (head.origin != null or t == null or !auth.secretEql(t.?, admin_token))
        {
            return apiError(fd, 401, "This needs the admin token as a Bearer header.");
        }
        var code: [32]u8 = undefined;
        makeCode(&code);
        const out = try std.fmt.allocPrint(a, "{{\"path\":\"/signin/{s}\",\"expires_s\":{d}}}", .{ code, code_ttl_ns / std.time.ns_per_s });
        return sendSimple(fd, 200, "application/json", out, "");
    }
    // Everything below needs a signed-in operator.
    if (std.mem.startsWith(u8, path, "/api/") or std.mem.eql(u8, path, "/live") or std.mem.eql(u8, path, "/telemetry"))
    {
        if (!signedIn(head))
        {
            return apiError(fd, 401, "Sign in first.");
        }
    }
    else
    {
        return apiError(fd, 404, "Not found.");
    }
    if (std.mem.eql(u8, path, "/live") or std.mem.eql(u8, path, "/telemetry"))
    {
        if (!routerUp())
        {
            return apiError(fd, 503, "No model is loaded.");
        }
        return proxy(a, fd, raw, if (std.mem.eql(u8, path, "/live")) "/" else null);
    }
    if (std.mem.eql(u8, path, "/api/state"))
    {
        if (!get)
        {
            return apiError(fd, 405, "Use GET.");
        }
        return sendSimple(fd, 200, "application/json", try stateJson(a), "");
    }
    if (std.mem.eql(u8, path, "/api/settings") and get)
    {
        return sendSimple(fd, 200, "application/json", try settingsJson(a), "");
    }
    if (!post)
    {
        return apiError(fd, 405, "Use POST.");
    }
    if (!http.sameOrigin(head))
    {
        return apiError(fd, 403, "Control requests must come from the dashboard's own page.");
    }
    if (std.mem.eql(u8, path, "/api/logout"))
    {
        if (head.cookie) |ck|
        {
            if (auth.cookieValue(ck, cookie_name)) |id|
            {
                sessions.revoke(id, proc.monoNs());
            }
        }
        return sendSimple(fd, 200, "application/json", "{\"ok\":true}", "Set-Cookie: " ++ cookie_name ++ "=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0\r\n");
    }
    if (std.mem.eql(u8, path, "/api/nodes/approve") or std.mem.eql(u8, path, "/api/nodes/forget"))
    {
        return approve(a, fd, body, std.mem.endsWith(u8, path, "approve"));
    }
    if (std.mem.eql(u8, path, "/api/load"))
    {
        return load(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/stop"))
    {
        state.lock();
        defer state.unlock();
        if (state.run == .idle or state.run == .failed)
        {
            return apiError(fd, 409, "Nothing is running.");
        }
        state.stop_requested = true;
        return sendSimple(fd, 202, "application/json", "{\"ok\":true}", "");
    }
    if (std.mem.eql(u8, path, "/api/settings"))
    {
        return saveSettings(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/shares"))
    {
        return startShare(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/shares/verify"))
    {
        return verifyShare(fd);
    }
    if (std.mem.eql(u8, path, "/api/restart"))
    {
        if (opts_global.settings_path == null)
        {
            return apiError(fd, 409, "Only a dashboard started with --settings, as the tray launcher starts it, restarts itself.");
        }
        state.lock();
        state.restart_requested = true;
        state.unlock();
        std.debug.print("dashboard: restarting at the operator's request\n", .{});
        return sendSimple(fd, 202, "application/json", "{\"ok\":true}", "");
    }
    return apiError(fd, 404, "Not found.");
}

/// The API key `/v1` needs right now, if any.
fn currentApiKey() ?[]const u8
{
    state.lock();
    defer state.unlock();
    return api_key;
}

/// Makes a one-time sign-in code, in place of an expired one or else the oldest.
fn makeCode(out: *[32]u8) void
{
    var raw: [16]u8 = undefined;
    auth.randomBytes(&raw);
    out.* = std.fmt.bytesToHex(raw, .lower);
    codes_mutex.acquire();
    defer codes_mutex.release();
    var slot = &login_codes[0];
    for (&login_codes) |*c_|
    {
        if (c_.expires_ns < slot.expires_ns)
        {
            slot = c_;
        }
    }
    slot.* = .{ .hex = out.*, .expires_ns = proc.monoNs() + code_ttl_ns };
}

/// True, once, for a code that has not expired.
fn takeCode(code: []const u8) bool
{
    if (code.len != 32)
    {
        return false;
    }
    codes_mutex.acquire();
    defer codes_mutex.release();
    const now = proc.monoNs();
    for (&login_codes) |*c_|
    {
        if (c_.expires_ns > now and auth.secretEql(&c_.hex, code))
        {
            c_.expires_ns = 0;
            return true;
        }
    }
    return false;
}

/// `rest` is CODE, or CODE/settings to land on the Settings view.
fn signinLink(a: std.mem.Allocator, fd: sock.Fd, rest: []const u8) !void
{
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    const code = rest[0..slash];
    const to: []const u8 = if (std.mem.eql(u8, rest[slash..], "/settings")) "/#settings" else "/";
    if (!takeCode(code))
    {
        std.debug.print("dashboard: refused a used or expired sign-in link\n", .{});
        return sendSimple(fd, 303, "text/plain", "", "Location: /#link-expired\r\n");
    }
    var id: [auth.id_len]u8 = undefined;
    sessions.create(proc.monoNs(), &id);
    const extra = try std.fmt.allocPrint(a, "Set-Cookie: {s}={s}; HttpOnly; SameSite=Strict; Path=/; Max-Age={d}\r\nLocation: {s}\r\n", .{ cookie_name, id, auth.session_ttl_ns / std.time.ns_per_s, to });
    std.debug.print("dashboard: an operator signed in with a one-time link\n", .{});
    return sendSimple(fd, 303, "text/plain", "", extra);
}

/// The Settings panel's view: the saved settings, whether they wait for a restart, and the secrets to copy.
fn settingsJson(a: std.mem.Allocator) ![]const u8
{
    state.lock();
    const live = opts_global;
    const key = api_key;
    state.unlock();
    var d: settings_file.Dashboard = .{
        .models = live.models,
        .open_to_network = live.addr != loopback,
        .port = live.port,
        .node_port = live.node_port,
        .router_port = live.router_port,
        .expert_port = live.expert_port,
        .api_key = key != null,
        .gpu = live.gpu,
        .placement = live.placement,
    };
    if (live.settings_path) |p|
    {
        if (settings_file.load(a, p)) |s|
        {
            d = s.dashboard;
        }
    }
    const was = started_opts;
    const restart = (if (d.open_to_network) @as(u32, 0) else loopback) != was.addr or d.port != was.port or d.node_port != was.node_port or
        d.router_port != was.router_port or d.expert_port != was.expert_port;
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"file\":");
    if (live.settings_path) |p|
    {
        try proc.jsonString(a, &out, p);
    }
    else
    {
        try out.appendSlice(a, "null");
    }
    try out.print(a, ",\"restart_needed\":{},\"gpu_build\":{},\"dashboard\":{f},\"admin_token\":", .{ restart, build_options.gpu, std.json.fmt(d, .{}) });
    try proc.jsonString(a, &out, admin_token);
    try out.appendSlice(a, ",\"node_secret\":");
    try proc.jsonString(a, &out, node_secret);
    try out.appendSlice(a, ",\"api_key\":");
    if (key) |k|
    {
        try proc.jsonString(a, &out, k);
    }
    else
    {
        try out.appendSlice(a, "null");
    }
    try out.append(a, '}');
    return out.items;
}

/// Saves the Settings panel. The models folder and the API key apply at once, the ports after a restart.
fn saveSettings(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const path = opts_global.settings_path orelse {
        return apiError(fd, 409, "This dashboard was started without --settings, so its options come from the command line.");
    };
    const d = std.json.parseFromSliceLeaky(settings_file.Dashboard, a, body, .{ .ignore_unknown_fields = true }) catch {
        return apiError(fd, 400, "The settings are malformed.");
    };
    if (d.models.len > 0)
    {
        var buf: [4096]u8 = undefined;
        if (plat.realPath(try a.dupeSentinel(u8, d.models, 0), &buf) == null)
        {
            return apiError(fd, 400, "That models folder does not exist.");
        }
    }
    if (std.meta.stringToEnum(placement.Policy, d.placement.policy) == null)
    {
        return apiError(fd, 400, "The placement policy is tiered, equal or equal_by_tier.");
    }
    if (!(d.placement.latency_weight >= 0 and d.placement.latency_weight <= 1000) or d.placement.cache_slots < 4 or d.placement.cache_slots > 65536)
    {
        return apiError(fd, 400, "The latency weight is 0 to 1000 and the cache 4 to 65,536 slots.");
    }
    const ports = [_]u16{ d.port, d.node_port, d.router_port, d.expert_port };
    for (ports, 0..) |p, j|
    {
        if (p < 1024)
        {
            return apiError(fd, 400, "Ports must be 1024 or higher.");
        }
        for (ports[j + 1 ..]) |q|
        {
            if (p == q)
            {
                return apiError(fd, 400, "Each port must be different.");
            }
        }
    }
    var s = settings_file.load(a, path) orelse settings_file.Settings{ .role = "dashboard" };
    s.dashboard = d;
    settings_file.save(a, path, s) catch {
        return apiError(fd, 500, "Could not write the settings file.");
    };
    // Earlier copies may still be in use, so the old strings are kept, not freed.
    const models = try gpa_global.dupe(u8, d.models);
    const kept = std.json.parseFromSliceLeaky(settings_file.Dashboard, gpa_global, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch d;
    var key: ?[]const u8 = null;
    if (d.api_key)
    {
        const key_file = try settings_file.beside(gpa_global, path, "api.key");
        key = auth.loadSecret(gpa_global, key_file, "API key") catch {
            return apiError(fd, 500, "Could not create the API key file.");
        };
    }
    state.lock();
    opts_global.models = models;
    opts_global.gpu = d.gpu;
    opts_global.placement = kept.placement;
    api_key = key;
    state.unlock();
    indexer.setDir(models);
    std.debug.print("dashboard: settings saved to {s}\n", .{path});
    return sendSimple(fd, 200, "application/json", try settingsJson(a), "");
}

const page_headers = "Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'self'; base-uri 'none'; form-action 'none'\r\nX-Frame-Options: SAMEORIGIN\r\n";

fn signedIn(head: http.Head) bool
{
    if (head.cookie) |ck|
    {
        if (auth.cookieValue(ck, cookie_name)) |id|
        {
            if (sessions.valid(id, proc.monoNs()))
            {
                return true;
            }
        }
    }
    if (head.authorization) |h|
    {
        if (auth.bearer(h)) |t|
        {
            return auth.secretEql(t, admin_token);
        }
    }
    return false;
}

fn login(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const req = std.json.parseFromSliceLeaky(struct { token: []const u8 }, a, body, .{ .ignore_unknown_fields = true }) catch {
        return apiError(fd, 400, "Send {\"token\": \"...\"}.");
    };
    // One attempt at a time, and a wrong one costs a second, so guessing is slow.
    login_mutex.acquire();
    const ok = auth.secretEql(std.mem.trim(u8, req.token, " \t\r\n"), admin_token);
    if (!ok)
    {
        proc.sleepMs(1000);
    }
    login_mutex.release();
    if (!ok)
    {
        std.debug.print("dashboard: a sign-in with a wrong token was refused\n", .{});
        return apiError(fd, 401, "That is not the admin token.");
    }
    var id: [auth.id_len]u8 = undefined;
    sessions.create(proc.monoNs(), &id);
    const cookie = try std.fmt.allocPrint(a, "Set-Cookie: {s}={s}; HttpOnly; SameSite=Strict; Path=/; Max-Age={d}\r\n", .{ cookie_name, id, auth.session_ttl_ns / std.time.ns_per_s });
    std.debug.print("dashboard: an operator signed in\n", .{});
    return sendSimple(fd, 200, "application/json", "{\"ok\":true}", cookie);
}

fn approve(a: std.mem.Allocator, fd: sock.Fd, body: []const u8, yes: bool) !void
{
    const req = std.json.parseFromSliceLeaky(struct { name: []const u8 }, a, body, .{ .ignore_unknown_fields = true }) catch {
        return apiError(fd, 400, "Send {\"name\": \"...\"}.");
    };
    state.lock();
    defer state.unlock();
    const n = state.find(req.name) orelse return apiError(fd, 404, "No node by that name.");
    if (!yes and state.plan != null and state.run != .idle and state.run != .failed)
    {
        for (state.plan.?.nodes) |used|
        {
            if (std.mem.eql(u8, used, req.name))
            {
                return apiError(fd, 409, "That node is part of the loaded model; stop it first.");
            }
        }
    }
    n.approved = yes;
    if (!yes and n.conn == null)
    {
        if (n.report) |r|
        {
            gpa_global.free(r);
        }
        n.* = .{};
    }
    saveApproved();
    std.debug.print("dashboard: node {s} {s} by the operator\n", .{ req.name, if (yes) "approved" else "forgotten" });
    return sendSimple(fd, 200, "application/json", "{\"ok\":true}", "");
}

const LoadRequest = struct {
    model: []const u8,
    nodes: []const []const u8 = &.{},
    transport: []const u8 = "tcp",
    gpu: bool = false,
    ctx: u32 = 4096,
    payload: []const u8 = "fp8",
    kv_format: []const u8 = "f32",
    reuse: bool = true,
    max_step: ?u32 = null,
    cache: u32 = 0,
};

fn load(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const req = std.json.parseFromSliceLeaky(LoadRequest, a, body, .{ .ignore_unknown_fields = true }) catch {
        return apiError(fd, 400, "The load request is malformed.");
    };
    const plan = gpa_global.create(Plan) catch return apiError(fd, 500, "Out of memory.");
    plan.* = .{ .arena = .init(gpa_global), .model = "", .nodes = &.{}, .starts = &.{}, .router_argv = &.{}, .settings = "" };
    var handed = false;
    defer if (!handed)
    {
        plan.arena.deinit();
        gpa_global.destroy(plan);
    };
    var why: std.ArrayList(u8) = .empty;
    state.lock();
    defer state.unlock();
    if (state.run == .starting or state.run == .stopping or state.pending != null)
    {
        return apiError(fd, 409, "A load or stop is already under way.");
    }
    buildPlan(plan, req, &why) catch |err| {
        if (err == error.Refused)
        {
            return apiError(fd, 400, why.items);
        }
        return apiError(fd, 500, "Could not build the plan.");
    };
    state.pending = plan;
    handed = true;
    state.run = .starting;
    state.since_ns = proc.monoNs();
    state.say("loading {s} on {d} process{s}", .{ plan.model, plan.nodes.len + 1, if (plan.nodes.len == 0) "" else "es" });
    return sendSimple(fd, 202, "application/json", "{\"ok\":true}", "");
}

fn refuse(why: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) error{Refused}
{
    why.clearRetainingCapacity();
    why.print(gpa_global, fmt, args) catch {};
    return error.Refused;
}

/// Checks a load request against what the nodes reported and builds its
/// commands; call with the lock held.
fn buildPlan(plan: *Plan, req: LoadRequest, why: *std.ArrayList(u8)) !void
{
    const a = plan.arena.allocator();
    const opts = opts_global;
    const size = proc.modelSize(a, opts.models, req.model) orelse return refuse(why, "{s} is not a model in {s} (a .gguf or Hugging Face folder with its .tfsum index).", .{ req.model, opts.models });
    const rdma = std.mem.eql(u8, req.transport, "rdma");
    if (!rdma and !std.mem.eql(u8, req.transport, "tcp"))
    {
        return refuse(why, "The transport is tcp or rdma.", .{});
    }
    const payloads = [_][]const u8{ "fp8", "bf16", "f32" };
    const kv_formats = [_][]const u8{ "f32", "bf16", "fp8", "bf16_fp8" };
    if (!oneOf(req.payload, &payloads))
    {
        return refuse(why, "The payload is fp8, bf16 or f32.", .{});
    }
    if (!oneOf(req.kv_format, &kv_formats))
    {
        return refuse(why, "The KV format is f32, bf16, fp8 or bf16_fp8.", .{});
    }
    if (req.ctx < 256 or req.ctx > 1 << 20)
    {
        return refuse(why, "The context must be 256 to 1,048,576 tokens.", .{});
    }
    if (req.nodes.len + 1 > 64)
    {
        return refuse(why, "At most 63 nodes.", .{});
    }
    var shared = false;
    var rec_owners: []const u8 = "";
    if (share_node.readRecord(a, opts.models, req.model)) |rec|
    {
        if (rec.state != .verified or rec.rank != 0 or rec.ranks != req.nodes.len + 1)
        {
            return refuse(why, "This machine holds rank {d} of {d}'s share of {s}{s}; load it with the nodes it was shared with, in order.", .{ rec.rank, rec.ranks, req.model, if (rec.state != .verified) ", not yet verified" else "" });
        }
        shared = true;
        rec_owners = rec.owners;
    }
    var machines: std.ArrayList(Machine) = .empty;
    try machines.append(a, try localMachine(a, opts.models));
    const local_rdma = if (rdma) try proc.rdmaDevices(a) else &.{};
    var starts: std.ArrayList([]const u8) = .empty;
    var names: std.ArrayList([]const u8) = .empty;
    var peers: std.ArrayList([]const u8) = .empty;
    const ranks = req.nodes.len + 1;
    for (req.nodes, 1..) |name, rank|
    {
        for (names.items) |seen|
        {
            if (std.mem.eql(u8, seen, name))
            {
                return refuse(why, "Node {s} is listed twice.", .{name});
            }
        }
        const n = state.find(name) orelse return refuse(why, "No node is named {s}.", .{name});
        if (!n.approved)
        {
            return refuse(why, "Node {s} has not been approved.", .{name});
        }
        if (n.conn == null or n.report == null)
        {
            return refuse(why, "Node {s} is offline.", .{name});
        }
        const r = parseReport(a, n.report.?) orelse return refuse(why, "Node {s} sent a report the dashboard cannot read.", .{name});
        var has = false;
        for (r.models) |m|
        {
            has = has or (std.mem.eql(u8, m.name, req.model) and m.bytes == size);
        }
        if (!has)
        {
            return refuse(why, "Node {s} does not have {s} (the same file, {d} bytes) in its models directory.", .{ name, req.model, size });
        }
        for (r.shares) |sh|
        {
            if (!std.mem.eql(u8, sh.model, req.model))
            {
                continue;
            }
            if (!std.mem.eql(u8, sh.state, "verified"))
            {
                return refuse(why, "Node {s}'s share of {s} is not verified yet.", .{ name, req.model });
            }
            if (sh.rank != rank or sh.ranks != ranks)
            {
                return refuse(why, "Node {s} holds the share of {s} for rank {d} of {d}; load it with the nodes in the order it was shared.", .{ name, req.model, sh.rank, sh.ranks });
            }
        }
        const port = opts.expert_port + @as(u16, @intCast(rank - 1));
        var host: []const u8 = undefined;
        var node_dev: ?[]const u8 = null;
        var local_dev: []const u8 = "";
        if (rdma)
        {
            var best: u6 = 0;
            for (local_rdma) |l|
            {
                for (l.ips) |lip|
                {
                    for (r.rdma) |nd|
                    {
                        for (nd.ips) |text|
                        {
                            const nip = tcp.parseIp4(text) catch continue;
                            const p = proc.commonPrefix(lip, nip);
                            if (p > best and lip != nip)
                            {
                                best = p;
                                host = text;
                                node_dev = nd.dev;
                                local_dev = l.dev;
                            }
                        }
                    }
                }
            }
            if (best < 24)
            {
                return refuse(why, "No RDMA device here shares a subnet with one on node {s}.", .{name});
            }
            try peers.append(a, try std.fmt.allocPrint(a, "rdma:{s}:{d}@{s}", .{ host, port, local_dev }));
        }
        else
        {
            var ib: [16]u8 = undefined;
            // A node behind NAT or a tunnel says where to reach it.
            host = proc.formatIp4(n.addr, &ib);
            if (r.advertise) |ip|
            {
                if (tcp.parseIp4(ip)) |_|
                {
                    host = ip;
                }
                else |_|
                {
                    return refuse(why, "Node {s} advertises an address that is not IPv4.", .{name});
                }
            }
            host = try a.dupe(u8, host);
            try peers.append(a, try std.fmt.allocPrint(a, "tcp:{s}:{d}", .{ host, port }));
        }
        var s: std.ArrayList(u8) = .empty;
        try s.print(a, "{{\"rank\":{d},\"ranks\":{d},\"model\":", .{ rank, ranks });
        try proc.jsonString(a, &s, req.model);
        try s.print(a, ",\"transport\":\"{s}\",\"port\":{d},\"gpu\":{}", .{ if (rdma) "rdma" else "tcp", port, req.gpu });
        if (node_dev) |d|
        {
            try s.print(a, ",\"dev\":\"{s}\"", .{d});
        }
        if (req.max_step) |m|
        {
            try s.print(a, ",\"max_step\":{d}", .{m});
        }
        try starts.append(a, s.items);
        try names.append(a, try a.dupe(u8, name));
        try machines.append(a, .{
            .name = names.items[names.items.len - 1],
            .mem_available_mb = r.mem_available_mb,
            .gpu = r.gpu != null,
            .tiers = r.tiers,
            .limits = r.limits,
            .rtt_ms = @as(f64, @floatFromInt(n.rtt_us)) / 1000,
        });
        shared = shared or for (r.shares) |sh|
        {
            if (std.mem.eql(u8, sh.model, req.model))
            {
                break true;
            }
        } else false;
    }
    const model_path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ opts.models, req.model }, 0);
    var placed: ?Placed = null;
    if (req.cache == 0)
    {
        const owners = if (shared) try sharedOwners(a, opts.models, req.model, rec_owners, ranks) else null;
        placed = try placeExperts(a, opts, req.model, model_path, size, machines.items, req.gpu, owners, why);
    }
    for (starts.items, 1..) |*s, rank|
    {
        var full: std.ArrayList(u8) = .fromOwnedSlice(@constCast(s.*));
        const streams = if (placed) |p| p.streams[rank] else false;
        try full.print(a, ",\"cache\":{d}", .{if (streams) opts.placement.cache_slots else req.cache});
        if (placed) |p|
        {
            if (p.text.len > 0)
            {
                try full.appendSlice(a, ",\"placement\":");
                try proc.jsonString(a, &full, p.text);
            }
        }
        try full.append(a, '}');
        s.* = full.items;
    }
    var argv: std.ArrayList([]const u8) = .empty;
    const mode: []const u8 = if (names.items.len == 0) "local" else if (rdma) "rdma-router" else "router";
    try argv.appendSlice(a, &.{ engine_path, mode, model_path });
    for (peers.items) |p|
    {
        try argv.appendSlice(a, &.{ "--peer", p });
    }
    try argv.appendSlice(a, &.{ "--serve", try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{opts.router_port}), "--ctx", try std.fmt.allocPrint(a, "{d}", .{req.ctx}) });
    // The request's strings go away with it, so the plan keeps its own copies.
    if (names.items.len > 0)
    {
        try argv.appendSlice(a, &.{ "--payload", try a.dupe(u8, req.payload) });
    }
    if (!std.mem.eql(u8, req.kv_format, "f32"))
    {
        try argv.appendSlice(a, &.{ "--kv-format", try a.dupe(u8, req.kv_format) });
    }
    if (req.gpu)
    {
        try argv.append(a, "--gpu");
    }
    if (!req.reuse)
    {
        try argv.append(a, "--no-reuse");
    }
    if (req.max_step) |m|
    {
        try argv.appendSlice(a, &.{ "--max-step", try std.fmt.allocPrint(a, "{d}", .{m}) });
    }
    if (req.cache > 0)
    {
        try argv.appendSlice(a, &.{ "--cache", try std.fmt.allocPrint(a, "{d}", .{req.cache}) });
    }
    if (placed) |p|
    {
        if (p.text.len > 0)
        {
            plat.makeDir(try a.dupeSentinel(u8, opts.log_dir, 0));
            const path = try std.fmt.allocPrintSentinel(a, "{s}/placement.txt", .{opts.log_dir}, 0);
            if (!plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{path}, 0), path, p.text))
            {
                return refuse(why, "Could not write the placement to {s}.", .{path});
            }
            try argv.appendSlice(a, &.{ "--placement", path });
        }
        if (p.streams[0])
        {
            try argv.appendSlice(a, &.{ "--cache", try std.fmt.allocPrint(a, "{d}", .{opts.placement.cache_slots}) });
        }
        plan.placed = p.json;
        plan.calibrate = p.calibrate;
    }
    try argv.appendSlice(a, &.{ "--use-file", try std.fmt.allocPrint(a, "{s}.use", .{model_path}) });
    var settings: std.ArrayList(u8) = .empty;
    try settings.print(a, "{{\"transport\":\"{s}\",\"gpu\":{},\"ctx\":{d},\"payload\":\"{s}\",\"kv_format\":\"{s}\",\"reuse\":{},\"cache\":{d}}}", .{ if (rdma) "rdma" else "tcp", req.gpu, req.ctx, req.payload, req.kv_format, req.reuse, req.cache });
    plan.model = try a.dupe(u8, req.model);
    plan.nodes = names.items;
    plan.starts = starts.items;
    plan.router_argv = argv.items;
    plan.settings = settings.items;
}

/// One rank's machine as the planner sees it.
const Machine = struct {
    /// Empty for the dashboard's own machine.
    name: []const u8 = "",
    mem_available_mb: u64 = 0,
    gpu: bool = false,
    tiers: proc.Tiers = .{},
    limits: node_agent.Limits = .{},
    rtt_ms: f64 = 0,
};

fn localMachine(a: std.mem.Allocator, models: []const u8) !Machine
{
    return .{ .mem_available_mb = proc.memory(a).available_mb, .gpu = proc.gpuName(a) != null, .tiers = proc.tiers(a, models) };
}

fn capOf(p: settings_file.Placement, name: []const u8) settings_file.Cap
{
    for (p.caps) |cp|
    {
        if (std.mem.eql(u8, cp.node, name))
        {
            return cp;
        }
    }
    return .{};
}

/// What a machine can give the experts: its free memory less the runtime's reserve, its own limits and the operator's caps.
fn roomOf(m: Machine, p: settings_file.Placement, gpu_run: bool, base: u64) placement.Room
{
    const mb: u64 = 1 << 20;
    const cap = capOf(p, m.name);
    const gpu = gpu_run and m.gpu;
    const unified = gpu and m.tiers.unified;
    // Rank 0 keeps a host copy of the other weights, and a discrete GPU a device copy too.
    var ram = ((m.mem_available_mb -| (p.reserve_mb + m.limits.keep_ram_mb)) * mb) -| base;
    var vram: u64 = 0;
    if (gpu and !unified)
    {
        vram = ((m.tiers.vram_free_mb -| (p.reserve_mb + m.limits.keep_vram_mb)) * mb) -| base;
    }
    if (cap.ram_mb) |v|
    {
        ram = @min(ram, v * mb);
    }
    if (unified)
    {
        vram = ram;
        ram = 0;
    }
    if (cap.vram_mb) |v|
    {
        vram = @min(vram, v * mb);
    }
    const stream = !m.limits.no_stream and !(m.limits.no_hdd and m.tiers.hdd);
    return .{
        .vram = vram,
        .ram = ram,
        .disk = if (cap.disk_mb) |v| v * mb else std.math.maxInt(u64),
        .disk_kind = if (m.tiers.hdd) .hdd else .nvme,
        .rtt_ms = m.rtt_ms,
        .gpu = gpu,
        .unified = unified,
        .stream = stream,
    };
}

/// Bytes per (layer, expert), and the leading layers without experts.
fn plannerModel(a: std.mem.Allocator, m: loader.Model) !placement.Model
{
    const bytes = try a.alloc(u64, @as(usize, m.layers) * m.experts);
    @memset(bytes, 0);
    for (m.weights) |w|
    {
        for (w.parts) |part|
        {
            bytes[@as(usize, w.layer) * m.experts + w.expert] += part.len;
        }
    }
    var dense: usize = 0;
    while (dense < m.layers and std.mem.allEqual(u64, bytes[dense * m.experts ..][0..m.experts], 0))
    {
        dense += 1;
    }
    return .{ .layers = m.layers, .experts = m.experts, .dense_layers = dense, .bytes = bytes };
}

/// The owners a share was made for: its record's, the `.owners` file the dashboard keeps, or the even split older shares used.
fn sharedOwners(a: std.mem.Allocator, models: []const u8, model: []const u8, rec_owners: []const u8, ranks: usize) ![]const u8
{
    const text = if (rec_owners.len > 0) rec_owners else proc.readSmall(a, try std.fmt.allocPrint(a, "{s}/{s}.owners", .{ models, model })) orelse "";
    const trimmed = std.mem.trim(u8, text, " \r\n\t");
    if (trimmed.len > 0)
    {
        return placement.decodeOwners(a, trimmed, ranks) catch return error.BadOwners;
    }
    return "";
}

const Placed = struct {
    /// `tfplace 1`; empty when it is what the engine does without one.
    text: []const u8,
    /// Whether each rank streams some experts through its cache.
    streams: []const bool,
    json: []const u8,
    calibrate: bool,
    owner: []const u8,
};

/// Plans where each (layer, expert) goes (TASK-56); `owners` keeps a share's owners and chooses only tiers.
fn placeExperts(a: std.mem.Allocator, opts: Options, model: []const u8, model_path: [:0]const u8, size: u64, machines: []const Machine, gpu_run: bool, owners: ?[]const u8, why: *std.ArrayList(u8)) !Placed
{
    const file = mf.File.open(model_path) catch return refuse(why, "The dashboard cannot open {s}.", .{model});
    defer file.close();
    var st = mf.openModel(a, model_path, file, null) catch |err| return refuse(why, "The dashboard cannot read {s}: {t}", .{ model, err });
    defer st.deinit(a);
    const m = try plannerModel(a, st.model);
    var expert_bytes: u64 = 0;
    for (m.bytes) |b|
    {
        expert_bytes += b;
    }
    const base = size -| expert_bytes;
    const rooms = try a.alloc(placement.Room, machines.len);
    for (rooms, machines, 0..) |*r, mc, i|
    {
        r.* = roomOf(mc, opts.placement, gpu_run, if (i == 0) base else 0);
    }
    const use_text = proc.readSmall(a, try std.fmt.allocPrint(a, "{s}.use", .{model_path}));
    const use: ?[]const u64 = if (use_text) |t| placement.parseUse(a, t, m.layers, m.experts) catch null else null;
    const policy = std.meta.stringToEnum(placement.Policy, opts.placement.policy) orelse .tiered;
    const keep: ?[]const u8 = if (owners) |o| (if (o.len > 0) o else (try placement.Placement.even(a, machines.len, m.layers, m.experts)).owner) else null;
    const p = placement.plan(a, m, rooms, .{ .policy = policy, .latency_weight = opts.placement.latency_weight, .cache_slots = opts.placement.cache_slots, .use = use, .owners = keep }) catch |err|
    {
        if (err == error.NoRoom)
        {
            return refuse(why, "{s} does not fit: after the reserve, the nodes' limits and the caps, their memory and storage hold less than its experts.", .{model});
        }
        return err;
    };
    const streams = try a.alloc(bool, machines.len);
    @memset(streams, false);
    const by = try a.alloc([placement.tiers.len]u64, machines.len);
    const counts = try a.alloc([placement.tiers.len]usize, machines.len);
    for (by, counts) |*b, *cn|
    {
        b.* = @splat(0);
        cn.* = @splat(0);
    }
    // The engine's default: the even owners, every expert in memory, on the GPU where there is one.
    var default = true;
    const even = try placement.Placement.even(a, machines.len, m.layers, m.experts);
    for (p.owner, p.tier, m.bytes, 0..) |o, t, b, k|
    {
        if (k < m.dense_layers * m.experts)
        {
            continue;
        }
        by[o][@intFromEnum(t)] += b;
        counts[o][@intFromEnum(t)] += 1;
        streams[o] = streams[o] or t.streamed();
        default = default and o == even.owner[k] and !t.streamed() and !(t == .ram and rooms[o].gpu and !rooms[o].unified);
    }
    var json: std.ArrayList(u8) = .empty;
    try json.print(a, "{{\"policy\":\"{t}\",\"use\":{},\"ranks\":[", .{ policy, use != null });
    for (machines, 0..) |mc, r|
    {
        try json.appendSlice(a, if (r == 0) "{\"name\":" else ",{\"name\":");
        try proc.jsonString(a, &json, mc.name);
        try json.print(a, ",\"room_mb\":[{d},{d}],\"rtt_ms\":{d:.3}", .{ rooms[r].vram >> 20, rooms[r].ram >> 20, rooms[r].rtt_ms });
        for (placement.tiers) |t|
        {
            try json.print(a, ",\"{s}\":[{d},{d}]", .{ @tagName(t), counts[r][@intFromEnum(t)], by[r][@intFromEnum(t)] >> 20 });
        }
        try json.append(a, '}');
    }
    try json.appendSlice(a, "]}");
    return .{
        .text = if (default) "" else try p.toText(a, m.dense_layers),
        .streams = streams,
        .json = json.items,
        .calibrate = use == null and policy == .tiered and owners == null,
        .owner = p.owner,
    };
}

const calibration_prompts = [_][]const u8{
    "Explain how a hash table handles collisions, with a short example in C.",
    "Write a haiku about autumn rain, then translate it into French and Spanish.",
    "What were the main causes of the French Revolution? Answer in three paragraphs.",
    "Solve step by step: a train leaves at 3:15 pm at 80 km/h; when has it gone 260 km?",
    "Summarize the plot of a heist story you invent, in the style of a news report.",
    "List five Python list methods and show one line of code for each.",
};

/// A short calibration run (TASK-56): a few varied prompts through the router, so its use counts start.
fn calibrate(port: u16) void
{
    var buf: [2048]u8 = undefined;
    for (calibration_prompts) |prompt|
    {
        const body = std.fmt.bufPrint(buf[1024..], "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}],\"max_tokens\":48,\"temperature\":0}}", .{prompt}) catch continue;
        const req = std.fmt.bufPrint(buf[0..1024], "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
        postAndDrain(port, req, body);
    }
    // The router saves its counts at most every 30 s, on a step; one more short request makes that step.
    proc.sleepMs(31_000);
    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":1}";
    const req = std.fmt.bufPrint(buf[0..1024], "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch return;
    postAndDrain(port, req, body);
    std.debug.print("dashboard: calibration run done; the next load places experts by their use\n", .{});
}

fn postAndDrain(port: u16, head: []const u8, body: []const u8) void
{
    const fd = tcp.connect("127.0.0.1", port, 2) catch return;
    defer tcp.closeSocket(fd);
    sendAll(fd, head) catch return;
    sendAll(fd, body) catch return;
    var sink: [4096]u8 = undefined;
    while (tcp.waitReadable(fd, 300_000) catch false)
    {
        if (sock.recv(fd, &sink) <= 0)
        {
            break;
        }
    }
}

fn oneOf(s: []const u8, set: []const []const u8) bool
{
    for (set) |x|
    {
        if (std.mem.eql(u8, s, x))
        {
            return true;
        }
    }
    return false;
}

fn routerUp() bool
{
    state.lock();
    defer state.unlock();
    return state.run == .running;
}

/// The page's view of everything.
fn stateJson(a: std.mem.Allocator) ![]const u8
{
    var out: std.ArrayList(u8) = .empty;
    var host_buf: [64]u8 = undefined;
    const mem = proc.memory(a);
    state.lock();
    const models_dir = opts_global.models;
    const keyed = api_key != null;
    const gpu_default = build_options.gpu and (opts_global.gpu orelse true);
    state.unlock();
    try out.appendSlice(a, "{\"local\":{\"name\":");
    try proc.jsonString(a, &out, proc.hostName(&host_buf));
    try out.print(a, ",\"mem_total_mb\":{d},\"mem_available_mb\":{d},\"gpu\":", .{ mem.total_mb, mem.available_mb });
    if (proc.gpuName(a)) |g|
    {
        try proc.jsonString(a, &out, g);
    }
    else
    {
        try out.appendSlice(a, "null");
    }
    try out.appendSlice(a, ",\"models\":[");
    const models = if (models_dir.len == 0) &.{} else proc.listModels(a, models_dir) catch &.{};
    for (models, 0..) |m, i|
    {
        try out.appendSlice(a, if (i == 0) "{\"name\":" else ",{\"name\":");
        try proc.jsonString(a, &out, m.name);
        try out.print(a, ",\"bytes\":{d}}}", .{m.bytes});
    }
    try out.appendSlice(a, "],\"indexing\":");
    try indexer.writeJson(a, &out);
    try out.appendSlice(a, ",\"rdma\":[");
    for (try proc.rdmaDevices(a), 0..) |r, i|
    {
        try out.appendSlice(a, if (i == 0) "\"" else ",\"");
        try out.appendSlice(a, r.dev);
        try out.append(a, '"');
    }
    try out.appendSlice(a, "],\"models_dir\":");
    try proc.jsonString(a, &out, models_dir);
    try node_agent.writeTiers(a, &out, models_dir, .{});
    try out.print(a, "}},\"managed\":{},\"api_key\":{},\"gpu_build\":{},\"gpu_default\":{},\"node_port\":{d},\"nodes\":[", .{ opts_global.settings_path != null, keyed, build_options.gpu, gpu_default, opts_global.node_port });
    const router_log = try std.fmt.allocPrint(a, "{s}/router.log", .{opts_global.log_dir});
    state.lock();
    {
        defer state.unlock();
        const now = proc.monoNs();
        var first = true;
        for (&state.nodes) |*n|
        {
            if (n.name_len == 0)
            {
                continue;
            }
            try out.appendSlice(a, if (first) "{\"name\":" else ",{\"name\":");
            first = false;
            var ib: [16]u8 = undefined;
            try proc.jsonString(a, &out, n.name());
            try out.print(a, ",\"approved\":{},\"online\":{},\"addr\":\"{s}\",\"seen_s\":{d:.1},\"report\":{s}}}", .{
                n.approved,
                n.conn != null,
                proc.formatIp4(n.addr, &ib),
                if (n.seen_ns == 0) -1.0 else @as(f64, @floatFromInt(now - n.seen_ns)) / 1e9,
                if (n.report) |r| r else "null",
            });
        }
        try out.appendSlice(a, "],\"share\":");
        try shareJson(a, &out);
        try out.print(a, ",\"run\":{{\"state\":\"{t}\",\"since_s\":{d:.1},\"message\":", .{ state.run, if (state.since_ns == 0) 0 else @as(f64, @floatFromInt(now - state.since_ns)) / 1e9 });
        try proc.jsonString(a, &out, state.message.items);
        const shown = state.pending orelse state.plan;
        if (shown) |p|
        {
            try out.appendSlice(a, ",\"model\":");
            try proc.jsonString(a, &out, p.model);
            try out.appendSlice(a, ",\"nodes\":[");
            for (p.nodes, 0..) |nm, i|
            {
                if (i > 0)
                {
                    try out.append(a, ',');
                }
                try proc.jsonString(a, &out, nm);
            }
            try out.print(a, "],\"settings\":{s},\"placed\":{s},\"command\":", .{ p.settings, if (p.placed.len > 0) p.placed else "null" });
            const cmd = try std.mem.join(a, " ", p.router_argv);
            try proc.jsonString(a, &out, cmd);
        }
    }
    try out.appendSlice(a, ",\"router_log\":");
    try proc.jsonString(a, &out, try proc.tail(a, router_log, 8 << 10));
    try out.appendSlice(a, "}}");
    return out.items;
}

/// Runs loads and stops one at a time, and watches the running model.
fn supervise() noreturn
{
    const gpa = gpa_global;
    var router: ?proc.Child = null;
    while (true)
    {
        proc.sleepMs(200);
        state.lock();
        const next = state.pending;
        const stop = state.stop_requested;
        const restart = state.restart_requested;
        state.pending = null;
        state.stop_requested = false;
        state.unlock();
        if (restart)
        {
            stopAll(gpa, &router, "restarting the dashboard");
            std.debug.print("dashboard: exiting with {d} so the launcher starts it again\n", .{restart_code});
            std.process.exit(restart_code);
        }
        if (next != null or stop)
        {
            stopAll(gpa, &router, if (next != null) "replacing the loaded model" else "stopped by the operator");
            if (next) |p|
            {
                state.lock();
                state.plan = p;
                state.run = .starting;
                state.unlock();
                startAll(gpa, p, &router) catch |err| {
                    if (err == error.Cancelled)
                    {
                        stopAll(gpa, &router, "");
                        continue;
                    }
                    state.lock();
                    const msg = gpa.dupe(u8, state.message.items) catch "";
                    state.unlock();
                    stopAll(gpa, &router, "");
                    state.lock();
                    state.run = .failed;
                    state.say("load failed ({t}): {s}", .{ err, msg });
                    state.unlock();
                    gpa.free(msg);
                };
                state.lock();
                const up = state.run == .running;
                state.unlock();
                if (up and p.calibrate)
                {
                    std.debug.print("dashboard: no use counts for {s} yet; sending a short calibration run\n", .{p.model});
                    if (std.Thread.spawn(.{}, calibrate, .{opts_global.router_port})) |t|
                    {
                        t.detach();
                    }
                    else |_|
                    {
                    }
                }
            }
            else
            {
                state.lock();
                state.run = .idle;
                state.say("stopped", .{});
                state.unlock();
            }
            continue;
        }
        state.lock();
        const running = state.run == .running;
        state.unlock();
        if (!running)
        {
            continue;
        }
        if (router) |*r|
        {
            if (!r.alive())
            {
                const code = r.exit.?;
                stopAll(gpa, &router, "");
                state.lock();
                state.run = .failed;
                state.say("the router exited with {d}; see its log", .{code});
                state.unlock();
                continue;
            }
        }
        if (brokenNode()) |why|
        {
            stopAll(gpa, &router, "");
            state.lock();
            state.run = .failed;
            state.say("{s}", .{why});
            state.unlock();
        }
    }
}

var broken_buf: [256]u8 = undefined;

/// Why the running model lost a node, if it did.
fn brokenNode() ?[]const u8
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    state.lock();
    defer state.unlock();
    const p = state.plan orelse return null;
    for (p.nodes) |name|
    {
        const n = state.find(name) orelse return "a node of the loaded model was forgotten";
        if (n.conn == null)
        {
            return std.fmt.bufPrint(&broken_buf, "node {s} went offline, so its rank is gone", .{name}) catch "a node went offline";
        }
        const r = parseReport(arena.allocator(), n.report orelse continue) orelse continue;
        if (r.rank == null)
        {
            return std.fmt.bufPrint(&broken_buf, "the rank on node {s} is gone", .{name}) catch "a rank is gone";
        }
        if (r.rank.?.exit) |code|
        {
            return std.fmt.bufPrint(&broken_buf, "the rank on node {s} exited with {d}; its log is rank{d}.log in that agent's log directory", .{ name, code, r.rank.?.rank }) catch "a rank exited";
        }
    }
    return null;
}

/// Stops the router and every node rank of the current plan.
fn stopAll(gpa: std.mem.Allocator, router: *?proc.Child, why: []const u8) void
{
    state.lock();
    const p = state.plan;
    if (p != null or router.* != null)
    {
        state.run = .stopping;
        if (why.len > 0)
        {
            state.say("stopping: {s}", .{why});
        }
    }
    state.unlock();
    if (router.*) |*r|
    {
        r.stop(10_000);
        r.deinit(gpa);
        router.* = null;
    }
    state.lock();
    state.router_pid = null;
    if (p) |plan|
    {
        for (plan.nodes) |name|
        {
            if (state.find(name)) |n|
            {
                if (n.conn) |cn|
                {
                    cn.send(.stop, "") catch {};
                }
            }
        }
    }
    state.unlock();
    // Waits for the agents to report their ranks gone, so ports are free for the next load.
    var waited: u32 = 0;
    while (p != null and waited < 15_000) : (waited += 200)
    {
        if (!anyRank(p.?))
        {
            break;
        }
        proc.sleepMs(200);
    }
    state.lock();
    if (state.plan == p)
    {
        state.plan = null;
    }
    state.unlock();
    if (p) |plan|
    {
        plan.arena.deinit();
        gpa.destroy(plan);
    }
}

fn anyRank(p: *Plan) bool
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    state.lock();
    defer state.unlock();
    for (p.nodes) |name|
    {
        const n = state.find(name) orelse continue;
        if (n.conn == null)
        {
            continue;
        }
        const r = parseReport(arena.allocator(), n.report orelse continue) orelse continue;
        if (r.rank != null and r.rank.?.exit == null)
        {
            return true;
        }
    }
    return false;
}

/// Starts each node's rank, waits for it to listen, then starts the router and
/// waits for its API to answer.
fn startAll(gpa: std.mem.Allocator, p: *Plan, router: *?proc.Child) !void
{
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    for (p.nodes, p.starts, 1..) |name, body, rank|
    {
        state.lock();
        state.say("starting rank {d} on node {s}", .{ rank, name });
        const n = state.find(name);
        const ok = if (n != null and n.?.conn != null) blk: {
            n.?.conn.?.send(.start, body) catch break :blk false;
            break :blk true;
        } else false;
        state.unlock();
        if (!ok)
        {
            return error.NodeOffline;
        }
    }
    // Each rank listens before it loads its share, so this is quick.
    var waited: u32 = 0;
    while (true) : (waited += 200)
    {
        proc.sleepMs(200);
        _ = arena.reset(.retain_capacity);
        var ready: usize = 0;
        state.lock();
        for (p.nodes, 1..) |name, rank|
        {
            const n = state.find(name) orelse {
                state.unlock();
                return error.NodeForgotten;
            };
            if (n.conn == null)
            {
                state.say("node {s} went offline while starting rank {d}", .{ name, rank });
                state.unlock();
                return error.NodeOffline;
            }
            const r = parseReport(arena.allocator(), n.report orelse "{}") orelse continue;
            const rk = r.rank orelse continue;
            if (rk.rank != rank)
            {
                continue;
            }
            if (rk.exit) |code|
            {
                state.say("the rank on node {s} exited with {d} while starting; see its log", .{ name, code });
                state.unlock();
                return error.RankExited;
            }
            if (std.mem.eql(u8, rk.state, "listening"))
            {
                ready += 1;
            }
        }
        const pending = state.pending != null or state.stop_requested;
        state.unlock();
        if (pending)
        {
            return error.Cancelled;
        }
        if (ready == p.nodes.len)
        {
            break;
        }
        if (waited > 60_000)
        {
            state.lock();
            state.say("the node ranks did not start listening within 60 s", .{});
            state.unlock();
            return error.Timeout;
        }
    }
    const log_path = try std.fmt.allocPrint(arena.allocator(), "{s}/router.log", .{opts_global.log_dir});
    router.* = try proc.Child.spawn(gpa, p.router_argv, log_path);
    state.lock();
    state.router_pid = router.*.?.pid;
    state.say("the router (pid {d}) is loading {s}; its log is below", .{ router.*.?.pid, p.model });
    state.unlock();
    while (true)
    {
        proc.sleepMs(500);
        if (!router.*.?.alive())
        {
            state.lock();
            state.say("the router exited with {d} while loading; see its log", .{router.*.?.exit.?});
            state.unlock();
            return error.RouterExited;
        }
        state.lock();
        const pending = state.pending != null or state.stop_requested;
        state.unlock();
        if (pending)
        {
            return error.Cancelled;
        }
        if (brokenNode()) |why|
        {
            state.lock();
            state.say("{s}", .{why});
            state.unlock();
            return error.NodeLost;
        }
        if (routerHealthy())
        {
            break;
        }
    }
    state.lock();
    state.run = .running;
    state.since_ns = proc.monoNs();
    state.say("{s} is loaded on {d} process{s}", .{ p.model, p.nodes.len + 1, if (p.nodes.len == 0) "" else "es" });
    state.unlock();
}

/// True once the router's server answers /health.
fn routerHealthy() bool
{
    const fd = tcp.connect("127.0.0.1", opts_global.router_port, 1) catch return false;
    defer tcp.closeSocket(fd);
    sendAll(fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n") catch return false;
    var buf: [64]u8 = undefined;
    if (!(tcp.waitReadable(fd, 2000) catch false))
    {
        return false;
    }
    const n = sock.recv(fd, &buf);
    return n >= 12 and std.mem.startsWith(u8, buf[0..@intCast(n)], "HTTP/1.1 200");
}

/// Passes the request to the router and its answer back, both ways until
/// either side closes (so a WebSocket works too). `path` replaces the request's path.
fn proxy(a: std.mem.Allocator, fd: sock.Fd, raw: []const u8, path: ?[]const u8) !void
{
    const up = tcp.connect("127.0.0.1", opts_global.router_port, 1) catch {
        return apiError(fd, 502, "The router did not answer.");
    };
    defer tcp.closeSocket(up);
    if (path) |p|
    {
        const line_end = std.mem.indexOf(u8, raw, "\r\n") orelse return;
        const first = raw[0..line_end];
        const sp1 = std.mem.indexOfScalar(u8, first, ' ') orelse return;
        const sp2 = std.mem.lastIndexOfScalar(u8, first, ' ') orelse return;
        const rewritten = try std.fmt.allocPrint(a, "{s} {s}{s}{s}", .{ first[0..sp1], p, first[sp2..], raw[line_end..] });
        try sendAll(up, rewritten);
    }
    else
    {
        try sendAll(up, raw);
    }
    // Reads may now wait as long as the stream lasts.
    sock.setTimeouts(fd, 0, 30);
    var buf: [64 << 10]u8 = undefined;
    var pfds: [2]sock.PollFd = .{
        .{ .fd = fd, .events = sock.POLL_IN, .revents = 0 },
        .{ .fd = up, .events = sock.POLL_IN, .revents = 0 },
    };
    while (true)
    {
        if (sock.poll(&pfds, -1) == 0)
        {
            continue;
        }
        for (pfds, 0..) |p, i|
        {
            if (p.revents == 0)
            {
                continue;
            }
            const from = if (i == 0) fd else up;
            const to = if (i == 0) up else fd;
            const n = sock.recv(from, &buf);
            if (n <= 0)
            {
                return;
            }
            sendAll(to, buf[0..@intCast(n)]) catch return;
        }
    }
}

fn sendAll(fd: sock.Fd, bytes: []const u8) !void
{
    return sock.sendAll(fd, bytes);
}

/// A whole response; `extra` is more header lines, each ending in CRLF.
fn sendSimple(fd: sock.Fd, status: u16, content_type: []const u8, body: []const u8, extra: []const u8) !void
{
    var head: [1024]u8 = undefined;
    const h = try std.fmt.bufPrint(&head, "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n{s}Connection: close\r\n\r\n", .{ status, http.reason(status), content_type, body.len, extra });
    try sendAll(fd, h);
    try sendAll(fd, body);
}

fn apiError(fd: sock.Fd, status: u16, message: []const u8) !void
{
    const gpa = gpa_global;
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    try body.appendSlice(gpa, "{\"error\":");
    try openai.writeString(gpa, &body, message);
    try body.append(gpa, '}');
    try sendSimple(fd, status, "application/json", body.items, "");
}

fn sendOpenAiError(fd: sock.Fd, status: u16, message: []const u8, kind: []const u8) !void
{
    const gpa = gpa_global;
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    try openai.writeError(gpa, &body, message, kind, null);
    try sendSimple(fd, status, "application/json", body.items, "");
}

/// What `POST /api/shares` asks for: a model from Hugging Face, split among the dashboard (rank 0) and these nodes.
const ShareRequest = struct {
    repo: []const u8,
    revision: []const u8 = "main",
    /// A .gguf (the first part, if split), or empty for a safetensors checkpoint folder.
    file: []const u8 = "",
    nodes: []const []const u8 = &.{},
    /// "hf": every node fetches its own pieces; "dashboard": the dashboard sends them from its whole copy.
    source: []const u8 = "hf",
};

/// The model share being made or checked (TASK-55), and what is kept to check it again.
const ShareRun = struct {
    arena: std.heap.ArenaAllocator,
    model: []const u8 = "",
    repo: []const u8 = "",
    commit: []const u8 = "",
    folder: bool = false,
    /// Node names, rank 1 first.
    nodes: []const []const u8 = &.{},
    source: []const u8 = "hf",
    /// The pieces come through the dashboard from Hugging Face, with its token (a gated model).
    proxy: bool = false,
    files: []share_node.PlanFile = &.{},
    entries: []share.FileEntry = &.{},
    repo_paths: [][]const u8 = &.{},
    plan: ?share_node.Plan = null,
    /// Rank 0's share; null when the dashboard holds the whole model.
    local: ?*share_node.Job = null,
    /// Each (layer, expert)'s rank, one digit each, from the placement planner (TASK-56).
    owners: []const u8 = "",
    busy: bool = true,
    failed: bool = false,
    message: std.ArrayList(u8) = .empty,

    fn say(self: *ShareRun, comptime fmt: []const u8, args: anytype) void
    {
        state.lock();
        defer state.unlock();
        self.message.clearRetainingCapacity();
        self.message.print(gpa_global, fmt, args) catch {};
        var t: [16]u8 = undefined;
        std.debug.print("{s} dashboard: share: {s}\n", .{ stamp(&t), self.message.items });
    }
};

var share_run: ?*ShareRun = null;
var hf_token: ?[]const u8 = null;

fn startShare(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const req = std.json.parseFromSliceLeaky(ShareRequest, a, body, .{ .ignore_unknown_fields = true }) catch {
        return apiError(fd, 400, "The share request is malformed.");
    };
    if (!fetch.validRepo(req.repo))
    {
        return apiError(fd, 400, "The repository is OWNER/NAME.");
    }
    if (req.file.len > 0 and (!fetch.validRepoFile(req.file) or !std.mem.endsWith(u8, req.file, ".gguf")))
    {
        return apiError(fd, 400, "The file is a .gguf in the repository, or empty for a safetensors checkpoint.");
    }
    if (!std.mem.eql(u8, req.source, "hf") and !std.mem.eql(u8, req.source, "dashboard"))
    {
        return apiError(fd, 400, "The source is hf or dashboard.");
    }
    if (req.nodes.len == 0 or req.nodes.len > 63)
    {
        return apiError(fd, 400, "Choose 1 to 63 nodes to share the model with.");
    }
    state.lock();
    defer state.unlock();
    if (share_run) |r|
    {
        if (r.busy)
        {
            return apiError(fd, 409, "A share is already being made or checked.");
        }
    }
    if (opts_global.models.len == 0)
    {
        return apiError(fd, 409, "Set the models folder first.");
    }
    for (req.nodes, 0..) |name, i|
    {
        for (req.nodes[0..i]) |seen|
        {
            if (std.mem.eql(u8, seen, name))
            {
                return apiError(fd, 400, "A node is listed twice.");
            }
        }
        const n = state.find(name) orelse return apiError(fd, 400, "No node has that name.");
        if (!n.approved or n.conn == null)
        {
            return apiError(fd, 400, "Every node must be approved and online.");
        }
    }
    const run = gpa_global.create(ShareRun) catch return apiError(fd, 500, "Out of memory.");
    run.* = .{ .arena = .init(gpa_global) };
    const ra = run.arena.allocator();
    run.repo = try ra.dupe(u8, req.repo);
    run.source = try ra.dupe(u8, req.source);
    const names = try ra.alloc([]const u8, req.nodes.len);
    for (names, req.nodes) |*d, s|
    {
        d.* = try ra.dupe(u8, s);
    }
    run.nodes = names;
    const old = share_run;
    share_run = run;
    const t = std.Thread.spawn(.{}, shareMain, .{ run, try ra.dupe(u8, req.revision), try ra.dupe(u8, req.file), old }) catch {
        share_run = old;
        run.arena.deinit();
        gpa_global.destroy(run);
        return apiError(fd, 500, "Could not start the share.");
    };
    t.detach();
    return sendSimple(fd, 202, "application/json", "{\"ok\":true}", "");
}

fn verifyShare(fd: sock.Fd) !void
{
    state.lock();
    defer state.unlock();
    const run = share_run orelse return apiError(fd, 409, "No share was made since the dashboard started.");
    if (run.busy or run.plan == null)
    {
        return apiError(fd, 409, "The share is still being made, or never got that far.");
    }
    run.busy = true;
    run.failed = false;
    const t = std.Thread.spawn(.{}, verifyMain, .{run}) catch {
        run.busy = false;
        return apiError(fd, 500, "Could not start the check.");
    };
    t.detach();
    return sendSimple(fd, 202, "application/json", "{\"ok\":true}", "");
}

fn shareMain(run: *ShareRun, revision: []const u8, file: []const u8, old: ?*ShareRun) void
{
    if (old) |o|
    {
        if (o.local) |j|
        {
            j.deinit(gpa_global);
        }
        o.arena.deinit();
        gpa_global.destroy(o);
    }
    shareSteps(run, revision, file) catch |err| shareFailed(run, err);
    state.lock();
    run.busy = false;
    state.unlock();
}

fn verifyMain(run: *ShareRun) void
{
    checkAndSeal(run) catch |err| shareFailed(run, err);
    state.lock();
    run.busy = false;
    state.unlock();
}

fn shareFailed(run: *ShareRun, err: anyerror) void
{
    var buf: [300]u8 = undefined;
    state.lock();
    run.failed = true;
    const n = @min(buf.len, run.message.items.len);
    @memcpy(buf[0..n], run.message.items[0..n]);
    state.unlock();
    run.say("failed ({t}): {s}", .{ err, buf[0..n] });
}

/// A whole small file, fetched and checked against its published hash.
fn fetchSmall(a: std.mem.Allocator, run: *ShareRun, path: []const u8, e: share.FileEntry) ![]u8
{
    const url = try fetch.resolveUrl(a, run.repo, run.commit, path);
    const bytes = try fetch.getAll(a, url, hf_token, 64 << 20);
    if (bytes.len != e.bytes or !e.hash.matches(bytes))
    {
        run.say("{s} does not match the size and hash Hugging Face publishes", .{path});
        return error.HashMismatch;
    }
    return bytes;
}

fn repoFile(info: fetch.RepoInfo, name: []const u8) ?fetch.RepoFile
{
    for (info.files) |f|
    {
        if (std.mem.eql(u8, f.name, name))
        {
            return f;
        }
    }
    return null;
}

/// The shards a folder's index names, in name order, as the loader opens them.
fn shardNames(a: std.mem.Allocator, index: ?[]const u8) ![][]const u8
{
    var names: std.ArrayList([]const u8) = .empty;
    const text = index orelse
    {
        try names.append(a, "model.safetensors");
        return names.items;
    };
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return error.BadIndexJson;
    const map = if (v == .object) v.object.get("weight_map") else null;
    if (map == null or map.? != .object)
    {
        return error.BadIndexJson;
    }
    var it = map.?.object.iterator();
    while (it.next()) |kv|
    {
        if (kv.value_ptr.* != .string)
        {
            return error.BadIndexJson;
        }
        for (names.items) |s|
        {
            if (std.mem.eql(u8, s, kv.value_ptr.string))
            {
                break;
            }
        }
        else
        {
            try names.append(a, kv.value_ptr.string);
        }
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool
        {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.lt);
    return names.items;
}

/// Picks the model's files from the repository, fetches what rank 0 needs to read
/// its header, plans every rank's pieces, and runs the share to the end.
fn shareSteps(run: *ShareRun, revision: []const u8, file: []const u8) !void
{
    const a = run.arena.allocator();
    const models = opts_global.models;
    run.say("reading {s} at {s} from Hugging Face", .{ run.repo, revision });
    const info = try fetch.repoInfo(a, run.repo, revision, hf_token);
    run.commit = info.commit;
    run.proxy = info.gated;
    if (info.gated and hf_token == null)
    {
        run.say("{s} is gated; put a Hugging Face token in hf.token beside the dashboard's settings", .{run.repo});
        return error.Gated;
    }
    // The small files every rank holds whole, then the files in the offset space.
    var small: std.ArrayList([]const u8) = .empty;
    var big: std.ArrayList([]const u8) = .empty;
    if (file.len > 0)
    {
        run.folder = false;
        const n = mf.splitCount(file) orelse 1;
        for (1..n + 1) |part|
        {
            try big.append(a, if (n == 1) file else try mf.splitPart(a, file, @intCast(part)));
        }
        run.model = std.fs.path.basename(big.items[0]);
    }
    else
    {
        run.folder = true;
        run.model = run.repo[std.mem.indexOfScalar(u8, run.repo, '/').? + 1 ..];
        const keep = [_][]const u8{ ".json", ".jinja", ".model", ".txt" };
        for (info.files) |f|
        {
            if (std.mem.indexOfScalar(u8, f.name, '/') != null or f.bytes > 64 << 20)
            {
                continue;
            }
            for (keep) |k|
            {
                if (std.mem.endsWith(u8, f.name, k))
                {
                    try small.append(a, f.name);
                }
            }
        }
    }
    if (!proc.validModelName(run.model))
    {
        run.say("{s} is not a name the models folder can hold", .{run.model});
        return error.BadName;
    }
    const local_whole = proc.modelSize(a, models, run.model) != null and !proc.hasShare(a, models, run.model);
    if (std.mem.eql(u8, run.source, "dashboard") and !local_whole)
    {
        run.say("the dashboard has no whole, indexed copy of {s} to send from", .{run.model});
        return error.NoLocalCopy;
    }
    if (std.mem.eql(u8, run.source, "hf") and local_whole)
    {
        run.say("the dashboard already holds all of {s}; send it from the dashboard's copy instead", .{run.model});
        return error.AlreadyHeld;
    }
    const model_path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, run.model }, 0);
    if (!local_whole)
    {
        // A record first, so the indexer leaves the files alone while they fill.
        const rec_path = try std.fmt.allocPrintSentinel(a, "{s}.share", .{model_path}, 0);
        const rec_tmp = try std.fmt.allocPrintSentinel(a, "{s}.share.tmp", .{model_path}, 0);
        _ = plat.replaceFile(rec_tmp, rec_path, try std.fmt.allocPrint(a, "tfshare 1\nmodel {s}\nstate fetching\n", .{run.model}));
        if (run.folder)
        {
            plat.makeDir(model_path);
        }
    }
    var entries: std.ArrayList(share.FileEntry) = .empty;
    var plan_files: std.ArrayList(share_node.PlanFile) = .empty;
    var repo_paths: std.ArrayList([]const u8) = .empty;
    var index_text: ?[]const u8 = null;
    for (small.items) |p|
    {
        const f = repoFile(info, p).?;
        const hash: share.Hash = if (f.sha256) |h| .{ .sha256 = h } else if (f.git) |g| .{ .git = g } else return error.NoHash;
        const e: share.FileEntry = .{ .name = p, .bytes = f.bytes, .hash = hash };
        const bytes = try fetchSmall(a, run, p, e);
        if (std.mem.eql(u8, p, "model.safetensors.index.json"))
        {
            index_text = bytes;
        }
        if (!local_whole)
        {
            const out = try share.SparseFile.open(try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ model_path, p }, 0), e.bytes);
            defer out.close();
            try out.writeAt(0, bytes);
        }
        try entries.append(a, e);
        try repo_paths.append(a, p);
        try plan_files.append(a, .{ .base = null, .bytes = e.bytes, .header = 0, .relay = false });
    }
    if (run.folder)
    {
        for (try shardNames(a, index_text)) |s|
        {
            try big.append(a, s);
        }
    }
    for (big.items, 0..) |p, i|
    {
        const f = repoFile(info, p) orelse
        {
            run.say("{s} has no file {s}", .{ run.repo, p });
            return error.MissingFile;
        };
        const e: share.FileEntry = .{ .name = std.fs.path.basename(p), .bytes = f.bytes, .hash = .{ .sha256 = f.sha256 orelse return error.NoHash } };
        const base: u64 = if (big.items.len == 1 and !run.folder) 0 else mf.shardBase(i);
        const local_path = if (run.folder) try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ model_path, e.name }, 0) else try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, e.name }, 0);
        const header = if (local_whole) try localHeader(a, local_path) else try fetchHeader(a, run, p, e, local_path);
        try entries.append(a, e);
        try repo_paths.append(a, p);
        try plan_files.append(a, .{ .base = base, .bytes = e.bytes, .header = header, .relay = true });
    }
    run.entries = entries.items;
    run.files = plan_files.items;
    run.repo_paths = repo_paths.items;
    const file_h = try mf.File.open(model_path);
    defer file_h.close();
    var st = mf.openModel(gpa_global, model_path, file_h, null) catch |err|
    {
        run.say("the engine cannot read {s}: {t}", .{ run.model, err });
        return err;
    };
    defer st.deinit(gpa_global);
    const ranks: u16 = @intCast(run.nodes.len + 1);
    const owner = try shareOwners(a, run, st.model, local_whole);
    run.owners = try placement.encodeOwners(a, owner);
    const owners_path = try std.fmt.allocPrintSentinel(a, "{s}.owners", .{model_path}, 0);
    _ = plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{owners_path}, 0), owners_path, run.owners);
    const p = share_node.plan(a, run.files, st.model, ranks, owner) catch |err|
    {
        if (err == error.ConvertedExperts)
        {
            run.say("{s}'s experts are converted as they are read (FP8, NVFP4 or MXFP4), which shares do not cover yet", .{run.model});
        }
        return err;
    };
    run.plan = p;
    // Rank 0's own share, unless the dashboard holds the whole model.
    if (!local_whole)
    {
        const cmd = try commandJson(a, run, 0, "hf");
        const j = share_node.Job.begin(gpa_global, models, cmd) catch |err|
        {
            run.say("cannot make rank 0's share files: {t}", .{err});
            return err;
        };
        j.token = hf_token;
        state.lock();
        run.local = j;
        state.unlock();
        const t = try std.Thread.spawn(.{}, share_node.Job.fetchHf, .{j});
        t.detach();
    }
    const via_dashboard = std.mem.eql(u8, run.source, "dashboard") or run.proxy;
    for (run.nodes, 1..) |name, r|
    {
        const cmd = try commandJson(a, run, @intCast(r), if (via_dashboard) "dashboard" else "hf");
        if (cmd.len > auth.max_body)
        {
            run.say("rank {d}'s piece list is too long to send", .{r});
            return error.PlanTooLarge;
        }
        try sendTo(name, .share, cmd);
    }
    run.say("{s}: rank 0 here and {d} node{s}; {d:.2} GB for rank 1", .{ run.model, run.nodes.len, if (run.nodes.len == 1) "" else "s", @as(f64, @floatFromInt(piecesBytes(p.pieces[1]))) / 1e9 });
    try waitStarted(run);
    if (via_dashboard)
    {
        for (run.nodes, 1..) |name, r|
        {
            try pushPieces(run, name, p.pieces[r], local_whole);
        }
    }
    try waitPhase(run, .fetched, "fetching");
    try checkAndSeal(run);
}

/// Which rank owns each (layer, expert) in a new share: the planner's choice for the machines' memory and free space.
fn shareOwners(a: std.mem.Allocator, run: *ShareRun, m: loader.Model, local_whole: bool) ![]const u8
{
    const pm = try plannerModel(a, m);
    var size: u64 = 0;
    for (run.entries) |e|
    {
        size += e.bytes;
    }
    var expert_bytes: u64 = 0;
    for (pm.bytes) |b|
    {
        expert_bytes += b;
    }
    state.lock();
    const opts = opts_global;
    const gpu_run = build_options.gpu and (opts.gpu orelse true);
    state.unlock();
    var machines: std.ArrayList(Machine) = .empty;
    try machines.append(a, try localMachine(a, opts.models));
    for (run.nodes) |name|
    {
        state.lock();
        defer state.unlock();
        const n = state.find(name) orelse return error.NodeForgotten;
        const r = parseReport(a, n.report orelse return error.NodeOffline) orelse return error.NodeOffline;
        try machines.append(a, .{ .name = name, .mem_available_mb = r.mem_available_mb, .gpu = r.gpu != null, .tiers = r.tiers, .limits = r.limits, .rtt_ms = @as(f64, @floatFromInt(n.rtt_us)) / 1000 });
    }
    const rooms = try a.alloc(placement.Room, machines.items.len);
    for (rooms, machines.items, 0..) |*r, mc, i|
    {
        r.* = roomOf(mc, opts.placement, gpu_run, if (i == 0) size -| expert_bytes else 0);
        // Each rank stores what it owns, within its free space less what it keeps.
        if (i > 0 or !local_whole)
        {
            r.disk = @min(r.disk, (mc.tiers.disk_free_mb -| mc.limits.keep_disk_mb) << 20);
        }
    }
    const use_text = proc.readSmall(a, try std.fmt.allocPrint(a, "{s}/{s}.use", .{ opts.models, run.model }));
    const use: ?[]const u64 = if (use_text) |t| placement.parseUse(a, t, pm.layers, pm.experts) catch null else null;
    const policy = std.meta.stringToEnum(placement.Policy, opts.placement.policy) orelse .tiered;
    const p = placement.plan(a, pm, rooms, .{ .policy = policy, .latency_weight = opts.placement.latency_weight, .cache_slots = opts.placement.cache_slots, .use = use }) catch |err|
    {
        if (err == error.NoRoom)
        {
            run.say("{s} does not fit on these machines: after their limits and the caps, their free space and memory hold less than its experts", .{run.model});
        }
        return err;
    };
    return p.owner;
}

/// A whole local file's header size.
fn localHeader(a: std.mem.Allocator, path: [:0]const u8) !u64
{
    const f = try mf.File.openSingle(path);
    defer f.close();
    var want: u64 = 1 << 20;
    while (true) : (want *= 4)
    {
        const pre = try a.alloc(u8, @intCast(@min(want, f.bytes)));
        try f.readAt(0, pre);
        if (try share_node.headerBytes(a, pre, f.bytes)) |h|
        {
            return h;
        }
        if (want >= 256 << 20 or pre.len == f.bytes)
        {
            return error.HeaderTooLarge;
        }
    }
}

/// Fetches a file's header from Hugging Face into rank 0's sparse copy, and returns its size.
fn fetchHeader(a: std.mem.Allocator, run: *ShareRun, path: []const u8, e: share.FileEntry, local_path: [:0]const u8) !u64
{
    run.say("reading the header of {s}", .{e.name});
    const url = try fetch.resolveUrl(a, run.repo, run.commit, path);
    const out = try share.SparseFile.open(local_path, e.bytes);
    defer out.close();
    var want: u64 = 1 << 20;
    while (true) : (want *= 4)
    {
        const len = @min(want, e.bytes);
        const pre = try a.alloc(u8, @intCast(len));
        var fill: Fill = .{ .buf = pre };
        _ = try fetch.get(a, url, .{ .offset = 0, .len = len }, hf_token, .{ .ctx = &fill, .write = Fill.write });
        if (try share_node.headerBytes(a, pre, e.bytes)) |h|
        {
            try out.writeAt(0, pre[0..@intCast(@min(h, len))]);
            return h;
        }
        if (want >= 256 << 20 or len == e.bytes)
        {
            return error.HeaderTooLarge;
        }
    }
}

const Fill = struct {
    buf: []u8,
    at: usize = 0,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
    {
        const self: *Fill = @ptrCast(@alignCast(ctx));
        if (self.at + bytes.len > self.buf.len)
        {
            return error.TooLarge;
        }
        @memcpy(self.buf[self.at..][0..bytes.len], bytes);
        self.at += bytes.len;
    }
};

fn piecesBytes(pieces: []const share.Piece) u64
{
    var n: u64 = 0;
    for (pieces) |pc|
    {
        n += pc.len;
    }
    return n;
}

/// The share command for rank `r`.
fn commandJson(a: std.mem.Allocator, run: *ShareRun, r: u16, source: []const u8) ![]const u8
{
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"model\":");
    try proc.jsonString(a, &out, run.model);
    try out.print(a, ",\"folder\":{},\"repo\":\"{s}\",\"revision\":\"{s}\",\"rank\":{d},\"ranks\":{d},\"source\":\"{s}\",\"files\":[", .{ run.folder, run.repo, run.commit, r, run.nodes.len + 1, source });
    for (run.entries, run.repo_paths, 0..) |e, p, i|
    {
        try out.appendSlice(a, if (i == 0) "{\"name\":" else ",{\"name\":");
        try proc.jsonString(a, &out, e.name);
        try out.appendSlice(a, ",\"path\":");
        try proc.jsonString(a, &out, p);
        try out.print(a, ",\"bytes\":{d},\"hash\":\"{f}\"}}", .{ e.bytes, e.hash });
    }
    try out.print(a, "],\"owners\":\"{s}\",\"pieces\":[", .{run.owners});
    for (run.plan.?.pieces[r], 0..) |pc, i|
    {
        try out.print(a, "{s}[{d},{d},{d}]", .{ if (i == 0) "" else ",", pc.file, pc.offset, pc.len });
    }
    try out.appendSlice(a, "]}");
    return out.items;
}

fn sendTo(name: []const u8, kind: auth.Kind, body: []const u8) !void
{
    state.lock();
    const n = state.find(name);
    const cn = if (n) |x| x.conn else null;
    if (n != null and kind != .piece)
    {
        if (n.?.answer) |old|
        {
            gpa_global.free(old);
        }
        n.?.answer = null;
    }
    state.unlock();
    // Sent outside the state lock, since a piece frame can wait on the network.
    const cnx = cn orelse return error.NodeOffline;
    cnx.send(kind, body) catch return error.NodeOffline;
}

/// The share job a node reports.
const JobReport = struct {
    model: []const u8 = "",
    rank: u16 = 0,
    phase: []const u8 = "",
    done: u64 = 0,
    total: u64 = 0,
    replaced: u64 = 0,
    message: []const u8 = "",
};

fn nodeJob(a: std.mem.Allocator, name: []const u8) !?JobReport
{
    state.lock();
    defer state.unlock();
    const n = state.find(name) orelse return error.NodeForgotten;
    if (n.conn == null)
    {
        return error.NodeOffline;
    }
    const R = struct { share_job: ?JobReport = null };
    const text = try a.dupe(u8, n.report orelse return null);
    const r = std.json.parseFromSliceLeaky(R, a, text, .{ .ignore_unknown_fields = true }) catch return null;
    return r.share_job;
}

fn waitStarted(run: *ShareRun) !void
{
    var waited: u32 = 0;
    while (waited < 30_000) : (waited += 200)
    {
        proc.sleepMs(200);
        var arena: std.heap.ArenaAllocator = .init(gpa_global);
        defer arena.deinit();
        var ready: usize = 0;
        for (run.nodes, 1..) |name, r|
        {
            const j = try nodeJob(arena.allocator(), name) orelse continue;
            if (std.mem.eql(u8, j.model, run.model) and j.rank == r)
            {
                if (std.mem.eql(u8, j.phase, "failed"))
                {
                    run.say("node {s}: {s}", .{ name, j.message });
                    return error.NodeFailed;
                }
                ready += 1;
            }
        }
        if (ready == run.nodes.len)
        {
            return;
        }
    }
    run.say("the nodes did not take the share command within 30 s", .{});
    return error.Timeout;
}

/// Waits for rank 0 and every node to reach `want`, showing progress.
fn waitPhase(run: *ShareRun, want: share_node.Phase, doing: []const u8) !void
{
    var shown: u64 = 0;
    while (true)
    {
        proc.sleepMs(500);
        var arena: std.heap.ArenaAllocator = .init(gpa_global);
        defer arena.deinit();
        var done: u64 = 0;
        var total: u64 = 0;
        var ready: usize = 0;
        if (run.local) |j|
        {
            const ph = j.getPhase();
            if (ph == .failed)
            {
                var buf: [240]u8 = undefined;
                j.mutex.acquire();
                const n = j.message_len;
                @memcpy(buf[0..n], j.message_buf[0..n]);
                j.mutex.release();
                run.say("rank 0: {s}", .{buf[0..n]});
                return error.LocalFailed;
            }
            ready += @intFromBool(ph == want);
            done += j.done.load(.monotonic);
            total += j.total;
        }
        else
        {
            ready += 1;
        }
        for (run.nodes) |name|
        {
            const j = try nodeJob(arena.allocator(), name) orelse continue;
            if (!std.mem.eql(u8, j.model, run.model))
            {
                continue;
            }
            if (std.mem.eql(u8, j.phase, "failed"))
            {
                run.say("node {s}: {s}", .{ name, j.message });
                return error.NodeFailed;
            }
            ready += @intFromBool(std.mem.eql(u8, j.phase, @tagName(want)));
            done += j.done;
            total += j.total;
        }
        if (ready == run.nodes.len + 1)
        {
            return;
        }
        if (done != shown)
        {
            shown = done;
            run.say("{s} {s}: {d:.2} of {d:.2} GB", .{ doing, run.model, @as(f64, @floatFromInt(done)) / 1e9, @as(f64, @floatFromInt(total)) / 1e9 });
        }
    }
}

/// Sends a node its pieces: from the dashboard's whole copy, or fetched from Hugging Face with the token.
fn pushPieces(run: *ShareRun, name: []const u8, pieces: []const share.Piece, local_whole: bool) !void
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const a = arena.allocator();
    const chunk = 192 << 10;
    const frame = try a.alloc(u8, 12 + chunk);
    var sent: u64 = 0;
    const total = piecesBytes(pieces);
    var opened: ?mf.File = null;
    var opened_file: u32 = std.math.maxInt(u32);
    defer if (opened) |f|
    {
        f.close();
    };
    for (pieces) |pc|
    {
        if (local_whole)
        {
            if (opened_file != pc.file)
            {
                if (opened) |f|
                {
                    f.close();
                }
                opened = null;
                opened = try mf.File.openSingle(try localPath(a, run, pc.file));
                opened_file = pc.file;
            }
            var at = pc.offset;
            while (at < pc.offset + pc.len)
            {
                const n: usize = @intCast(@min(chunk, pc.offset + pc.len - at));
                std.mem.writeInt(u32, frame[0..4], pc.file, .little);
                std.mem.writeInt(u64, frame[4..12], at, .little);
                try opened.?.readAt(at, frame[12..][0..n]);
                try sendTo(name, .piece, frame[0 .. 12 + n]);
                at += n;
                sent += n;
            }
        }
        else
        {
            var fw: Forward = .{ .name = name, .file = pc.file, .at = pc.offset, .frame = frame };
            const url = try fetch.resolveUrl(a, run.repo, run.commit, run.repo_paths[pc.file]);
            _ = try fetch.get(a, url, .{ .offset = pc.offset, .len = pc.len }, hf_token, .{ .ctx = &fw, .write = Forward.write });
            try fw.flush();
            sent += pc.len;
        }
        run.say("sending {s} its pieces: {d:.2} of {d:.2} GB", .{ name, @as(f64, @floatFromInt(sent)) / 1e9, @as(f64, @floatFromInt(total)) / 1e9 });
    }
}

/// Passes fetched bytes on to a node in piece frames.
const Forward = struct {
    name: []const u8,
    file: u32,
    at: u64,
    frame: []u8,
    fill: usize = 0,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
    {
        const self: *Forward = @ptrCast(@alignCast(ctx));
        var rest = bytes;
        while (rest.len > 0)
        {
            const room = self.frame.len - 12 - self.fill;
            const n = @min(room, rest.len);
            @memcpy(self.frame[12 + self.fill ..][0..n], rest[0..n]);
            self.fill += n;
            rest = rest[n..];
            if (self.fill == self.frame.len - 12)
            {
                try self.flush();
            }
        }
    }

    fn flush(self: *Forward) !void
    {
        if (self.fill == 0)
        {
            return;
        }
        std.mem.writeInt(u32, self.frame[0..4], self.file, .little);
        std.mem.writeInt(u64, self.frame[4..12], self.at, .little);
        try sendTo(self.name, .piece, self.frame[0 .. 12 + self.fill]);
        self.at += self.fill;
        self.fill = 0;
    }
};

fn localPath(a: std.mem.Allocator, run: *ShareRun, file: u32) ![:0]u8
{
    const models = opts_global.models;
    if (run.folder)
    {
        return std.fmt.allocPrintSentinel(a, "{s}/{s}/{s}", .{ models, run.model, run.entries[file].name }, 0);
    }
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, run.entries[file].name }, 0);
}

/// Waits for a node's answer to a hash or seal.
fn waitAnswer(a: std.mem.Allocator, name: []const u8, timeout_ms: u32) ![]const u8
{
    var waited: u32 = 0;
    while (waited < timeout_ms) : (waited += 20)
    {
        state.lock();
        const n = state.find(name) orelse
        {
            state.unlock();
            return error.NodeForgotten;
        };
        if (n.answer) |got|
        {
            const copy = a.dupe(u8, got) catch |err|
            {
                state.unlock();
                return err;
            };
            gpa_global.free(got);
            n.answer = null;
            state.unlock();
            return copy;
        }
        const online = n.conn != null;
        state.unlock();
        if (!online)
        {
            return error.NodeOffline;
        }
        proc.sleepMs(20);
    }
    return error.Timeout;
}

/// Runs the relay over every relayed file; returns how many files did not match.
fn relay(run: *ShareRun) !usize
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const a = arena.allocator();
    const p = run.plan.?;
    var bad: usize = 0;
    for (run.files, run.entries, p.relay, 0..) |f, e, segs, fi|
    {
        if (!f.relay or segs.len == 0)
        {
            continue;
        }
        var text: [share.state_text_max]u8 = undefined;
        var st: []const u8 = try a.dupe(u8, share.encodeState(share.Sha256.init(.{}), &text));
        var i: usize = 0;
        var hops: usize = 0;
        while (i < segs.len)
        {
            const rank = segs[i].rank;
            var end = i;
            while (end < segs.len and segs[end].rank == rank and end - i < 64)
            {
                end += 1;
            }
            const ranges = try a.alloc([2]u64, end - i);
            for (segs[i..end], ranges) |s, *r|
            {
                r.* = .{ s.offset, s.len };
            }
            if (rank == 0)
            {
                if (run.local) |j|
                {
                    st = try a.dupe(u8, try j.hashRanges(@intCast(fi), st, ranges, &text));
                }
                else
                {
                    var h = try share.decodeState(st);
                    const lf = try share.SparseFile.open(try localPath(a, run, @intCast(fi)), f.bytes);
                    defer lf.close();
                    try share_node.hashFile(&h, lf, ranges);
                    st = try a.dupe(u8, share.encodeState(h, &text));
                }
            }
            else
            {
                const name = run.nodes[rank - 1];
                var body: std.ArrayList(u8) = .empty;
                try body.print(a, "{{\"model\":\"{s}\",\"file\":{d},\"state\":\"{s}\",\"ranges\":[", .{ run.model, fi, st });
                for (ranges, 0..) |r, k|
                {
                    try body.print(a, "{s}[{d},{d}]", .{ if (k == 0) "" else ",", r[0], r[1] });
                }
                try body.appendSlice(a, "]}");
                try sendTo(name, .hash, body.items);
                const ans = try waitAnswer(a, name, 30 * 60 * 1000);
                const A = struct { state: ?[]const u8 = null, @"error": ?[]const u8 = null };
                const got = std.json.parseFromSliceLeaky(A, a, ans, .{ .ignore_unknown_fields = true }) catch return error.BadAnswer;
                if (got.@"error") |why|
                {
                    run.say("node {s} could not hash its bytes of {s}: {s}", .{ name, e.name, why });
                    return error.NodeFailed;
                }
                st = got.state orelse return error.BadAnswer;
            }
            hops += 1;
            i = end;
        }
        var h = try share.decodeState(st);
        var digest: [32]u8 = undefined;
        h.final(&digest);
        const ok = std.mem.eql(u8, &digest, &e.hash.sha256);
        var t: [16]u8 = undefined;
        std.debug.print("{s} dashboard: share: relay over {s} in {d} hops: {x}, {s}\n", .{ stamp(&t), e.name, hops, &digest, if (ok) "matches Hugging Face" else "does NOT match Hugging Face" });
        if (!ok)
        {
            bad += 1;
        }
    }
    return bad;
}

/// Runs the relay; on a mismatch checks every piece against a second source and runs it again; then seals.
fn checkAndSeal(run: *ShareRun) !void
{
    run.say("running the SHA-256 relay over {s}", .{run.model});
    var bad = try relay(run);
    if (bad > 0)
    {
        // The second source: Hugging Face, or for a gated model Hugging Face through the dashboard.
        run.say("{d} file{s} did not match Hugging Face's SHA-256; every share is checked against a second source", .{ bad, if (bad == 1) "" else "s" });
        const node_source: []const u8 = if (run.proxy) "dashboard" else "hf";
        for (run.nodes) |name|
        {
            var buf: [300]u8 = undefined;
            try sendTo(name, .recheck, try std.fmt.bufPrint(&buf, "{{\"model\":\"{s}\",\"source\":\"{s}\"}}", .{ run.model, node_source }));
        }
        if (run.local) |j|
        {
            try j.startCheck();
            const t = try std.Thread.spawn(.{}, share_node.Job.checkHf, .{j});
            t.detach();
        }
        if (run.proxy)
        {
            for (run.nodes, 1..) |name, r|
            {
                try pushPieces(run, name, run.plan.?.pieces[r], false);
            }
        }
        try waitPhase(run, .checked, "checking");
        var replaced: u64 = 0;
        var arena: std.heap.ArenaAllocator = .init(gpa_global);
        defer arena.deinit();
        var t: [16]u8 = undefined;
        for (run.nodes) |name|
        {
            if (try nodeJob(arena.allocator(), name)) |j|
            {
                std.debug.print("{s} dashboard: share: node {s} replaced {d} bytes that differed\n", .{ stamp(&t), name, j.replaced });
                replaced += j.replaced;
            }
        }
        if (run.local) |j|
        {
            replaced += j.replaced.load(.monotonic);
        }
        run.say("{d} bytes differed from the second source and were replaced; running the relay again", .{replaced});
        bad = try relay(run);
        if (bad > 0)
        {
            run.say("{d} file{s} still did not match Hugging Face's SHA-256 after the check", .{ bad, if (bad == 1) "" else "s" });
            return error.RelayMismatch;
        }
    }
    run.say("the relay matches Hugging Face; sealing every share", .{});
    for (run.nodes) |name|
    {
        try sendTo(name, .seal, "{}");
    }
    if (run.local) |j|
    {
        j.seal() catch |err|
        {
            run.say("rank 0 could not seal its share: {t}", .{err});
            return err;
        };
    }
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try std.fmt.allocPrintSentinel(a, "{s}/shares", .{opts_global.log_dir}, 0);
    plat.makeDir(dir);
    for (run.nodes) |name|
    {
        const ans = try waitAnswer(a, name, 60 * 60 * 1000);
        const A = struct { record: ?[]const u8 = null, @"error": ?[]const u8 = null };
        const got = std.json.parseFromSliceLeaky(A, a, ans, .{ .ignore_unknown_fields = true }) catch return error.BadAnswer;
        if (got.@"error") |why|
        {
            run.say("node {s} could not seal its share: {s}", .{ name, why });
            return error.NodeFailed;
        }
        // The dashboard keeps each node's piece hashes for later transfers.
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}.{s}.share", .{ dir, run.model, name }, 0);
        plat.writeFile(path, got.record orelse "") catch {};
    }
    run.say("{s} is shared and verified on this machine and {d} node{s}; load it with the same nodes in the same order", .{ run.model, run.nodes.len, if (run.nodes.len == 1) "" else "s" });
}

/// The share run as JSON, for the page; call with the lock held.
fn shareJson(a: std.mem.Allocator, out: *std.ArrayList(u8)) !void
{
    const run = share_run orelse return out.appendSlice(a, "null");
    try out.appendSlice(a, "{\"model\":");
    try proc.jsonString(a, out, run.model);
    try out.print(a, ",\"busy\":{},\"failed\":{},\"source\":\"{s}\",\"message\":", .{ run.busy, run.failed, run.source });
    try proc.jsonString(a, out, run.message.items);
    try out.appendSlice(a, ",\"nodes\":[");
    for (run.nodes, 0..) |n, i|
    {
        if (i > 0)
        {
            try out.append(a, ',');
        }
        try proc.jsonString(a, out, n);
    }
    try out.appendSlice(a, "]}");
}
