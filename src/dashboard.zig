//! The operator dashboard behind `tfswarm dashboard` (TASK-25). Linux and Windows (TASK-43).
//!
//!   tfswarm dashboard --models DIR [--listen [IP:]PORT] [--node-port P]
//!                   [--token-file F] [--node-secret-file F] [--api-key-file F]
//!                   [--nodes-file F] [--engine PATH] [--router-port P]
//!                   [--expert-port P] [--log-dir DIR] [--passphrase-file F]
//!                   [--hf-token-file F] [--reload FILE]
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
//!   POST /api/shares/rebalance   {"model", "nodes", "dry"}       (signed in, TASK-57)
//!   POST /api/peers/refresh      every node forgets its peer ways (signed in, TASK-59)
//!   POST /api/nodes/logs         {"node", "file", "bytes"}: a node's log folder and that log's tail (signed in)
//!   POST /api/nodes/trust        {"name", "trusted"}: a trusted node skips slow checks (signed in)
//!   POST /api/nodes/update       {"name"}: sends this dashboard's own build to the node, which restarts on it (signed in)
//!   POST /api/passphrase         {"passphrase"}: the cluster passphrase new nodes may link with (signed in)
//!   POST /api/sandbox            {"code", "files"}: runs Python in the sandbox (signed in)
//!   POST /api/handoff            {"node"}: that node becomes the operator, and this machine one of its nodes (signed in)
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
const tables = @import("tables.zig");
const fetch = @import("fetch.zig");
const hub = @import("hub.zig");
const sandbox = @import("sandbox.zig");
const mf = @import("model_file.zig");
const loader = @import("loader.zig");
const placement = @import("placement.zig");
const placing = @import("placing.zig");
const Machine = placing.Machine;
const Base = placing.Base;
const roomOf = placing.roomOf;
const move = @import("move.zig");
const rebalance = @import("rebalance.zig");
const udp = @import("udp.zig");
const netaddr = @import("netaddr.zig");
const build_options = @import("build_options");
const selfbuild = @import("selfbuild.zig");

const page_html = @embedFile("dashboard.html");
const page_js = @embedFile("dashboard.js");
const page_css = @embedFile("dashboard.css");
const chat_js = @embedFile("chat.js");
const search_js = @embedFile("search.js");
const filework_js = @embedFile("filework.js");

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
    /// Where nodes on this machine's network link to have the dashboard fetch for them; null is the node port plus one, 0 is off.
    peer_port: ?u16 = null,
    token_file: []const u8 = "dashboard.token",
    secret_file: []const u8 = "node.secret",
    api_key_file: ?[]const u8 = null,
    nodes_file: []const u8 = "dashboard.nodes",
    models: []const u8 = "",
    engine: []const u8 = "/proc/self/exe",
    router_port: u16 = 18080,
    expert_port: u16 = 47401,
    log_dir: []const u8 = "dashboard-logs",
    /// The cluster passphrase nodes may link with instead of the node secret; none while the file is missing.
    passphrase_file: []const u8 = "cluster.passphrase",
    /// Set by a handoff: the load to run again once its nodes link (none if the file holds none), and waiting for the old operator's ports.
    reload_file: ?[]const u8 = null,
    takeover: bool = false,
    hf_token_file: ?[]const u8 = null,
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
    /// Trusted by the operator: its pieces skip their hash, a share held only by trusted nodes skips the relay,
    /// and its rank skips the CRC pass at load.
    trusted: bool = false,
    /// The live link proved the cluster passphrase, so the agent has no node secret until one is sent.
    by_passphrase: bool = false,
    secret_sent: bool = false,
    /// The live link, while the agent is connected.
    conn: ?*Conn = null,
    addr: u32 = 0,
    /// Its latest report (JSON), owned.
    report: ?[]u8 = null,
    /// Its latest answer to a share command (JSON), owned, until taken.
    answer: ?[]u8 = null,
    /// Its latest reply to a logs request (JSON), owned, until taken.
    logs: ?[]u8 = null,
    /// Its latest reply to an owners request (JSON), owned, until taken.
    owners: ?[]u8 = null,
    seen_ns: u64 = 0,
    /// The kernel's round trip on its link, for the placement planner.
    rtt_us: u32 = 0,
    /// Units it sent with its last seal answer (TASK-57), packed.
    units: std.ArrayList(u8) = .empty,
    /// Where its UDP packets reach the dashboard from (TASK-59), 0 until it asks.
    udp_ip: u32 = 0,
    udp_port: u16 = 0,
    /// Sending it this dashboard's build, and how that went.
    updating: bool = false,
    update_buf: [160]u8 = undefined,
    update_len: usize = 0,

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
    /// This load's number, which the start commands carry.
    seq: u32 = 0,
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
    /// A rebalance is switching placements: `/v1` requests wait instead of failing (TASK-57).
    switching: bool = false,
    /// `/v1` requests under way, which a switch lets finish before it stops the ranks.
    in_flight: u32 = 0,
    /// The last load's request, to load again on the new placement after a rebalance.
    last_load: ?[]u8 = null,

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
/// The cluster passphrase, or null when nodes need the node secret; read and set with the lock held.
var passphrase: ?[]u8 = null;
var pass_limit: auth.PassLimit = .{};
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
    \\usage: tfswarm dashboard --models DIR [--listen [IP:]PORT] [--node-port P] [--peer-port P] [--token-file F]
    \\                       [--node-secret-file F] [--api-key-file F] [--nodes-file F] [--engine PATH]
    \\                       [--router-port P] [--expert-port P] [--log-dir DIR] [--passphrase-file F]
    \\       tfswarm dashboard --settings FILE [options]
    \\
;

pub fn main(gpa: std.mem.Allocator, args: []const []const u8) !void
{
    gpa_global = gpa;
    selfbuild.init(gpa);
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
        else if (std.mem.eql(u8, k, "--peer-port"))
        {
            opts.peer_port = try std.fmt.parseInt(u16, v, 10);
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
        else if (std.mem.eql(u8, k, "--passphrase-file"))
        {
            opts.passphrase_file = v;
        }
        else if (std.mem.eql(u8, k, "--reload"))
        {
            // Only a handoff passes it, so the old operator's ports are waited for.
            opts.reload_file = v;
            opts.takeover = true;
        }
        else if (std.mem.eql(u8, k, "--hf-token-file"))
        {
            opts.hf_token_file = v;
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
    passphrase = auth.loadPassphrase(gpa, opts.passphrase_file) catch |err| blk: {
        std.debug.print("dashboard: the cluster passphrase in {s} is not used: {t}\n", .{ opts.passphrase_file, err });
        break :blk null;
    };
    if (passphrase != null)
    {
        std.debug.print("dashboard: nodes may also link with the cluster passphrase in {s}\n", .{opts.passphrase_file});
    }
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
    // Its own output also goes to dashboard.log, so the page can show it beside the nodes' logs.
    if (!plat.teeStderr(try std.fmt.allocPrintSentinel(gpa, "{s}/dashboard.log", .{opts.log_dir}, 0)))
    {
        std.debug.print("dashboard: cannot copy its output to {s}/dashboard.log\n", .{opts.log_dir});
    }
    @import("peerlink.zig").memory_path = try std.fmt.allocPrint(gpa, "{s}/peer-paths", .{opts.log_dir});
    loadApproved(gpa);
    // A Hugging Face token for gated models stays here; the nodes never see it.
    const token_path = opts.hf_token_file orelse if (opts.settings_path) |sp| try settings_file.beside(gpa, sp, "hf.token") else "hf.token";
    if (proc.readSmall(gpa, token_path)) |t|
    {
        const trimmed = std.mem.trim(u8, t, " \r\n\t");
        if (trimmed.len > 0)
        {
            hf_token = trimmed;
            hf_token_path = token_path;
            std.debug.print("dashboard: a Hugging Face token from {s} is used for gated models\n", .{token_path});
        }
    }
    try indexer.start(opts.models);

    const web_fd = try listenOn(opts.addr, opts.port);
    const node_fd = try listenOn(0, opts.node_port);
    _ = try std.Thread.spawn(.{}, nodeAccept, .{node_fd});
    // Nodes ask on the same port number over UDP where their packets come from (TASK-59).
    if (udp.Endpoint.open(opts.node_port, node_secret)) |ep|
    {
        ep.on_where = onWhere;
        try ep.start();
        // The dashboard's own moves dial peers over it too.
        @import("peerlink.zig").endpoint = ep;
    }
    else |err|
    {
        std.debug.print("dashboard: no UDP on port {d} ({t}); nodes behind NAT cannot be punched through over UDP\n", .{ opts.node_port, err });
    }
    // A peer server, so the dashboard can fetch from Hugging Face for nodes on its network.
    const pp = opts.peer_port orelse opts.node_port +% 1;
    if (pp != 0)
    {
        if (sock.listenTcpShared(0, pp, 16, true)) |lfd|
        {
            const t = try std.Thread.spawn(.{}, move.servePeers, .{ lfd, opts.models, node_secret });
            t.detach();
            dash_peer_port = pp;
            std.debug.print("dashboard: helping nodes on this network fetch from Hugging Face on port {d}\n", .{pp});
        }
        else |err|
        {
            std.debug.print("dashboard: cannot listen for peers on port {d} ({t}); the dashboard will not help nodes fetch\n", .{ pp, err });
        }
    }
    _ = try std.Thread.spawn(.{}, webAccept, .{web_fd});
    _ = try std.Thread.spawn(.{}, viewMain, .{});
    if (opts.reload_file) |f|
    {
        const t = try std.Thread.spawn(.{}, reloadMain, .{f});
        t.detach();
    }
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
    opts.passphrase_file = try settings_file.beside(gpa, path, "cluster.passphrase");
    opts.api_key_file = if (d.api_key) try settings_file.beside(gpa, path, "api.key") else null;
    opts.gpu = d.gpu;
    opts.placement = d.placement;
}

fn listenOn(addr: u32, port: u16) !sock.Fd
{
    var tries: u32 = 0;
    while (true) : (tries += 1)
    {
        return sock.listenTcp(addr, port, 64) catch |err|
        {
            // After a handoff on one machine, the old operator lets go of its ports in a moment.
            if (err == error.AddressInUse and opts_global.takeover and tries < 60)
            {
                proc.sleepMs(500);
                continue;
            }
            if (err == error.AddressInUse)
            {
                std.debug.print("dashboard: port {d} is in use\n", .{port});
            }
            return err;
        };
    }
}

fn stamp(buf: *[16]u8) []const u8
{
    const ms = plat.unixMs();
    const day = ms % (24 * 3600 * 1000);
    return std.fmt.bufPrint(buf, "{d:0>2}:{d:0>2}:{d:0>2}.{d:0>3}", .{ day / 3600000, day / 60000 % 60, day / 1000 % 60, day % 1000 }) catch unreachable;
}

/// Reads the approved nodes, one per line: the name, then `trusted` for a trusted one.
fn loadApproved(gpa: std.mem.Allocator) void
{
    const text = proc.readSmall(gpa, opts_global.nodes_file) orelse return;
    defer gpa.free(text);
    var lines = std.mem.tokenizeAny(u8, text, "\r\n");
    var count: usize = 0;
    while (lines.next()) |line|
    {
        var words = std.mem.tokenizeScalar(u8, line, ' ');
        const name = words.next() orelse continue;
        if (auth.validName(name))
        {
            if (state.add(name)) |n|
            {
                n.approved = true;
                n.trusted = std.mem.eql(u8, words.next() orelse "", "trusted");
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
            out.print(gpa_global, "{s}{s}\n", .{ n.name(), if (n.trusted) " trusted" else "" }) catch return;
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
    state.lock();
    const pass = passphrase;
    state.unlock();
    const gate: ?auth.PassGate = if (pass) |p| .{ .passphrase = p, .limit = &pass_limit } else null;
    const got = auth.handshakeDashboard(&conn.link, node_secret, gate, &name_buf) catch |err| {
        std.debug.print("dashboard: refused a node link from {s}: {t}\n", .{ proc.formatIp4(addr, &ip), err });
        return;
    };
    var name_copy: [64]u8 = undefined;
    @memcpy(name_copy[0..got.name.len], got.name);
    const name = name_copy[0..got.name.len];
    if (handed_off.load(.acquire))
    {
        conn.send(.refuse, "This operator handed off to another machine; link there.") catch {};
        return;
    }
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
        n.by_passphrase = got.by_passphrase;
        n.secret_sent = false;
        std.debug.print("dashboard: node {s} linked from {s}{s}{s}\n", .{ name, proc.formatIp4(addr, &ip), if (got.by_passphrase) " with the cluster passphrase" else "", if (n.approved) "" else ", waiting for approval" });
        if (n.approved)
        {
            sendSecret(n);
        }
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
        if (f.?.kind == .units)
        {
            n.units.appendSlice(gpa, f.?.body) catch {};
            state.unlock();
            continue;
        }
        if (f.?.kind == .meet)
        {
            state.unlock();
            forwardMeet(name, f.?.body);
            continue;
        }
        if (f.?.kind == .want and validJson(f.?.body))
        {
            state.unlock();
            const who = gpa.dupe(u8, name) catch continue;
            const body = gpa.dupe(u8, f.?.body) catch
            {
                gpa.free(who);
                continue;
            };
            const t = std.Thread.spawn(.{}, wantMain, .{ who, body }) catch
            {
                gpa.free(who);
                gpa.free(body);
                continue;
            };
            t.detach();
            continue;
        }
        if (f.?.kind == .logs and validJson(f.?.body))
        {
            if (gpa.dupe(u8, f.?.body) catch null) |cp|
            {
                if (n.logs) |old|
                {
                    gpa.free(old);
                }
                n.logs = cp;
            }
            state.unlock();
            continue;
        }
        if (f.?.kind == .owners and validJson(f.?.body))
        {
            if (gpa.dupe(u8, f.?.body) catch null) |cp|
            {
                if (n.owners) |old|
                {
                    gpa.free(old);
                }
                n.owners = cp;
            }
            state.unlock();
            continue;
        }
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

fn onWhere(name: []const u8, from: udp.Addr) void
{
    if (!auth.validName(name))
    {
        return;
    }
    state.lock();
    defer state.unlock();
    const n = state.find(name) orelse return;
    if (n.conn == null)
    {
        return;
    }
    n.udp_ip = from.ip;
    n.udp_port = from.port;
}

/// A node asks for help reaching a peer (TASK-59): the peer is told who, where, and how.
fn forwardMeet(from: []const u8, body: []const u8) void
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const a = arena.allocator();
    const M = struct { peer: []const u8, mode: []const u8 };
    const m = std.json.parseFromSliceLeaky(M, a, body, .{ .ignore_unknown_fields = true }) catch return;
    const modes = [_][]const u8{ "udp", "reverse", "punch" };
    var known = false;
    for (modes) |x|
    {
        known = known or std.mem.eql(u8, x, m.mode);
    }
    if (!known or !auth.validName(m.peer) or std.mem.eql(u8, m.peer, from))
    {
        return;
    }
    var out: std.ArrayList(u8) = .empty;
    {
        state.lock();
        defer state.unlock();
        const n = state.find(from) orelse return;
        const r = reportOf(a, from) orelse return;
        if (!n.approved or r.peer_port == 0)
        {
            return;
        }
        var ib: [16]u8 = undefined;
        out.appendSlice(a, "{\"name\":") catch return;
        proc.jsonString(a, &out, from) catch return;
        out.print(a, ",\"mode\":\"{s}\",\"port\":{d},\"public\":\"{s}\"", .{ m.mode, r.peer_port, proc.formatIp4(n.addr, &ib) }) catch return;
        writeAddrs(a, &out, n, r) catch return;
        out.append(a, '}') catch return;
    }
    sendTo(m.peer, .meet, out.items) catch {};
}

/// A node's own addresses, its UDP address and its Tailscale address, for peers (TASK-59).
fn writeAddrs(a: std.mem.Allocator, out: *std.ArrayList(u8), n: *const Node, r: Report) !void
{
    try out.appendSlice(a, ",\"addrs\":[");
    var ts: []const u8 = "";
    var k: usize = 0;
    for (r.addrs) |t|
    {
        const ip = tcp.parseIp4(t) catch continue;
        if (netaddr.isTailscale(ip))
        {
            ts = t;
        }
        try out.print(a, "{s}\"{s}\"", .{ if (k == 0) "" else ",", t });
        k += 1;
    }
    try out.append(a, ']');
    if (ts.len == 0)
    {
        if (r.advertise) |adv|
        {
            const ip = tcp.parseIp4(adv) catch 0;
            if (netaddr.isTailscale(ip))
            {
                ts = adv;
            }
        }
    }
    try out.print(a, ",\"ts\":\"{s}\"", .{ts});
    if (n.udp_ip != 0)
    {
        var ib: [16]u8 = undefined;
        try out.print(a, ",\"udp\":\"{s}:{d}\"", .{ proc.formatIp4(n.udp_ip, &ib), n.udp_port });
    }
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
    shares: []const struct { model: []const u8, rank: u16, ranks: u16, state: []const u8, tables: []const [2]u64 = &.{} } = &.{},
    /// It can send n-gram table rows.
    table_rows: bool = false,
    rank: ?struct { rank: u16, state: []const u8, exit: ?u8 = null } = null,
    /// The last start command it refused, and why.
    refused: ?struct { seq: u32 = 0, @"error": []const u8 = "" } = null,
    mem_available_mb: u64 = 0,
    gpu: ?[]const u8 = null,
    tiers: proc.Tiers = .{},
    limits: node_agent.Limits = .{},
    peer_port: u16 = 0,
    addrs: []const []const u8 = &.{},
    nets: []const []const u8 = &.{},
    gateway: []const u8 = "",
    move_job: ?MoveReport = null,
    /// Its build; null from a build that predates updates from the operator.
    build: ?NodeBuild = null,
};

const NodeBuild = struct {
    version: []const u8 = "",
    os: []const u8 = "",
    arch: []const u8 = "",
    gpu: bool = false,
    sha256: []const u8 = "",
    /// It accepts a build from the operator.
    takes: bool = false,
};

/// A node's part in a rebalance, as it reports it (TASK-57).
const MoveReport = struct {
    model: []const u8 = "",
    step: u32 = 0,
    rank: u16 = 0,
    ranks: u16 = 0,
    phase: []const u8 = "",
    done: u64 = 0,
    total: u64 = 0,
    peer: u64 = 0,
    dashboard: u64 = 0,
    hf: u64 = 0,
    bad: u32 = 0,
    @"unreachable": u32 = 0,
    message: []const u8 = "",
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
    if (std.mem.eql(u8, path, "/dashboard.css") and get)
    {
        return sendSimple(fd, 200, "text/css; charset=utf-8", page_css, "");
    }
    if (std.mem.eql(u8, path, "/chat.js") and get)
    {
        return sendSimple(fd, 200, "text/javascript; charset=utf-8", chat_js, "");
    }
    if (std.mem.eql(u8, path, "/filework.js") and get)
    {
        return sendSimple(fd, 200, "text/javascript; charset=utf-8", filework_js, "");
    }
    if (std.mem.eql(u8, path, "/search.js") and get)
    {
        return sendSimple(fd, 200, "text/javascript; charset=utf-8", search_js, "");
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
        enterV1();
        defer leaveV1();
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
    if (std.mem.eql(u8, path, "/api/sandbox"))
    {
        return sandboxRequest(a, fd, body);
    }
    if (std.mem.startsWith(u8, path, "/api/hub/"))
    {
        return hubRequest(a, fd, path["/api/hub/".len..], body);
    }
    if (std.mem.eql(u8, path, "/api/shares"))
    {
        return startShare(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/shares/verify"))
    {
        return verifyShare(fd);
    }
    if (std.mem.eql(u8, path, "/api/shares/rebalance"))
    {
        return startRebalance(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/peers/refresh"))
    {
        return refreshPaths(a, fd);
    }
    if (std.mem.eql(u8, path, "/api/nodes/logs"))
    {
        return nodeLogs(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/nodes/trust"))
    {
        return trustNode(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/nodes/update"))
    {
        return updateNode(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/passphrase"))
    {
        return setPassphrase(a, fd, body);
    }
    if (std.mem.eql(u8, path, "/api/handoff"))
    {
        return startHandoff(a, fd, body);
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

/// Runs a program for the chat page (TASK-75).
fn sandboxRequest(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const out = sandbox.run(a, body, engine_path, opts_global.log_dir) catch |err|
    {
        if (err == error.Busy)
        {
            return apiError(fd, 409, sandbox.busy_message);
        }
        std.debug.print("dashboard: sandbox: {t}\n", .{err});
        return apiError(fd, 500, sandbox.failed_message);
    };
    return sendSimple(fd, 200, "application/json", try std.json.Stringify.valueAlloc(a, .{ .output = out }, .{}), "");
}

/// Model Search's requests (TASK-79).
fn hubRequest(a: std.mem.Allocator, fd: sock.Fd, what: []const u8, body: []const u8) !void
{
    state.lock();
    const models = opts_global.models;
    state.unlock();
    const answer = if (std.mem.eql(u8, what, "search"))
        hub.search(a, body, hf_token)
    else if (std.mem.eql(u8, what, "probe"))
        hub.probe(a, body, hf_token)
    else if (std.mem.eql(u8, what, "model"))
        hub.model(a, body, hf_token)
    else if (std.mem.eql(u8, what, "check"))
        hub.check(a, body, engine_path, opts_global.log_dir, if (hf_token != null) hf_token_path else null)
    else if (std.mem.eql(u8, what, "download"))
        hub.download(a, body, models, hf_token)
    else if (std.mem.eql(u8, what, "control"))
        hub.control(a, body)
    else
        return apiError(fd, 404, "Not found.");
    const r = answer catch |err|
    {
        std.debug.print("dashboard: model search: {t}\n", .{err});
        return apiError(fd, 500, "Model search failed.");
    };
    return sendSimple(fd, r.status, "application/json", r.body, "");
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
    state.lock();
    const pass = passphrase;
    state.unlock();
    try out.appendSlice(a, ",\"passphrase\":");
    if (pass) |p|
    {
        try proc.jsonString(a, &out, p);
    }
    else
    {
        try out.appendSlice(a, "null");
    }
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

pub const page_headers = "Content-Security-Policy: default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'self'; base-uri 'none'; form-action 'none'\r\nX-Frame-Options: SAMEORIGIN\r\n";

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
    if (yes and n.by_passphrase)
    {
        n.trusted = true;
    }
    if (yes)
    {
        sendSecret(n);
    }
    if (!yes)
    {
        n.trusted = false;
    }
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

/// A handoff of the operator role: under way, failed, or done (this process then becomes a node).
var handoff_busy = false;
var handoff_failed = false;
var handoff_message: std.ArrayList(u8) = .empty;
var handoff_url: []const u8 = "";
/// Set once another node is the operator: links are refused until this process ends.
var handed_off: std.atomic.Value(bool) = .init(false);

fn handoffSay(comptime fmt: []const u8, args: anytype) void
{
    state.lock();
    defer state.unlock();
    handoff_message.clearRetainingCapacity();
    handoff_message.print(gpa_global, fmt, args) catch {};
    var t: [16]u8 = undefined;
    std.debug.print("{s} dashboard: handoff: {s}\n", .{ stamp(&t), handoff_message.items });
}

/// Starts handing the operator role to an approved, online node.
fn startHandoff(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const req = std.json.parseFromSliceLeaky(struct { node: []const u8 }, a, body, .{ .ignore_unknown_fields = true }) catch {
        return apiError(fd, 400, "Send {\"node\": \"...\"}.");
    };
    state.lock();
    defer state.unlock();
    if (handoff_busy)
    {
        return apiError(fd, 409, "A handoff is already under way.");
    }
    if ((share_run != null and share_run.?.busy) or (rebalance_run != null and rebalance_run.?.busy))
    {
        return apiError(fd, 409, "A share or rebalance is under way; hand off once it is done.");
    }
    const n = state.find(req.node) orelse return apiError(fd, 404, "No node by that name.");
    if (!n.approved or n.conn == null)
    {
        return apiError(fd, 409, "Only an approved node that is online can become the operator.");
    }
    if (n.by_passphrase and !n.secret_sent)
    {
        return apiError(fd, 409, "That node has not received the node secret yet.");
    }
    const name = try gpa_global.dupe(u8, n.name());
    const t = std.Thread.spawn(.{}, handoffMain, .{name}) catch
    {
        gpa_global.free(name);
        return apiError(fd, 500, "Could not start the handoff.");
    };
    t.detach();
    handoff_busy = true;
    handoff_failed = false;
    handoff_url = "";
    return sendSimple(fd, 202, "application/json", "{\"ok\":true}", "");
}

fn handoffMain(name: []const u8) void
{
    handoffSteps(name) catch |err|
    {
        state.lock();
        const last = gpa_global.dupe(u8, handoff_message.items) catch "";
        state.unlock();
        handoffSay("{s}; the handoff to {s} stopped ({t}) and this machine stays the operator", .{ last, name, err });
        state.lock();
        handoff_failed = true;
        handoff_busy = false;
        state.unlock();
    };
}

/// What a handoff chunk carries: a share record's bytes, or the bundle that ends it.
pub const handoff_file: u8 = 'f';
pub const handoff_bundle: u8 = 'b';

/// What the new operator needs, besides the share records sent before it.
pub const Bundle = struct {
    token: []const u8,
    secret: []const u8,
    api_key: ?[]const u8 = null,
    passphrase: ?[]const u8 = null,
    hf_token: ?[]const u8 = null,
    /// The approved nodes file, with the old operator's machine added.
    nodes: []const u8,
    settings: settings_file.Dashboard,
    /// The load to run again once its nodes are back; null if nothing was loaded.
    reload: ?[]const u8 = null,
    /// The name the old operator's machine links back with.
    old_name: []const u8,
};

fn handoffSteps(name: []const u8) !void
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const a = arena.allocator();
    state.lock();
    const loaded = state.run == .running or state.run == .starting;
    const again: ?[]const u8 = if (loaded and state.last_load != null) try a.dupe(u8, state.last_load.?) else null;
    if (state.run != .idle and state.run != .failed)
    {
        state.stop_requested = true;
    }
    state.unlock();
    if (loaded)
    {
        handoffSay("stopping the model, so {s} can load it again", .{name});
    }
    var waited: u32 = 0;
    while (true) : (waited += 1)
    {
        state.lock();
        const done = (state.run == .idle or state.run == .failed) and state.pending == null;
        state.unlock();
        if (done)
        {
            break;
        }
        if (waited > 240)
        {
            return error.StopTimedOut;
        }
        proc.sleepMs(500);
    }
    handoffSay("sending the settings, secrets, approvals and share records to {s}", .{name});
    var host_buf: [64]u8 = undefined;
    const old_name = proc.hostName(&host_buf);
    // Share records first, in pieces that fit a frame.
    const dir = try std.fmt.allocPrint(a, "{s}/shares", .{opts_global.log_dir});
    for (proc.fileNames(a, dir) catch &.{}) |file|
    {
        if (!std.mem.endsWith(u8, file, ".map") or file.len > 200)
        {
            continue;
        }
        const text = proc.readUpTo(a, try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, file }, 0), 256 << 20) orelse continue;
        var off: usize = 0;
        while (true)
        {
            const n = @min(text.len - off, 160 << 10);
            var chunk: std.ArrayList(u8) = .empty;
            try chunk.append(a, handoff_file);
            try chunk.append(a, @intCast(file.len));
            try chunk.appendSlice(a, file);
            var ob: [8]u8 = undefined;
            std.mem.writeInt(u64, &ob, off, .little);
            try chunk.appendSlice(a, &ob);
            try chunk.appendSlice(a, text[off..][0..n]);
            try sendSealed(a, name, .handoff, chunk.items);
            off += n;
            if (off >= text.len)
            {
                break;
            }
        }
    }
    var nodes: std.ArrayList(u8) = .empty;
    state.lock();
    for (&state.nodes) |*n|
    {
        if (n.name_len > 0 and n.approved and !std.mem.eql(u8, n.name(), old_name))
        {
            try nodes.print(a, "{s}{s}\n", .{ n.name(), if (n.trusted) " trusted" else "" });
        }
    }
    const key = api_key;
    const pass = passphrase;
    const live = opts_global;
    state.unlock();
    try nodes.print(a, "{s} trusted\n", .{old_name});
    var d: settings_file.Dashboard = .{ .models = "", .open_to_network = live.addr != loopback, .port = live.port, .node_port = live.node_port, .router_port = live.router_port, .expert_port = live.expert_port, .api_key = key != null, .gpu = live.gpu, .placement = live.placement };
    if (live.settings_path) |sp|
    {
        if (settings_file.load(a, sp)) |sf|
        {
            d = sf.dashboard;
        }
    }
    const b: Bundle = .{ .token = admin_token, .secret = node_secret, .api_key = key, .passphrase = pass, .hf_token = hf_token, .nodes = nodes.items, .settings = d, .reload = again, .old_name = old_name };
    var body: std.ArrayList(u8) = .empty;
    try body.append(a, handoff_bundle);
    try body.appendSlice(a, try std.json.Stringify.valueAlloc(a, b, .{}));
    clearAnswer(name);
    try sendSealed(a, name, .handoff, body.items);
    const ans = try waitAnswer(a, name, 60_000);
    const Ans = struct { ok: bool = false, @"error": []const u8 = "" };
    const got = std.json.parseFromSliceLeaky(Ans, a, ans, .{ .ignore_unknown_fields = true }) catch Ans{};
    if (!got.ok)
    {
        handoffSay("{s} could not become the operator: {s}", .{ name, got.@"error" });
        return error.Refused;
    }
    // The others link to the new operator at the address this one sees it from.
    state.lock();
    const to = state.find(name) orelse
    {
        state.unlock();
        return error.NodeOffline;
    };
    var ib: [16]u8 = undefined;
    const host = try a.dupe(u8, proc.formatIp4(to.addr, &ib));
    var others: std.ArrayList([]const u8) = .empty;
    for (&state.nodes) |*n|
    {
        if (n.name_len > 0 and n.approved and n.conn != null and !std.mem.eql(u8, n.name(), name))
        {
            try others.append(a, try a.dupe(u8, n.name()));
        }
    }
    handoff_url = try std.fmt.allocPrint(gpa_global, "http://{s}:{d}/", .{ if (d.open_to_network) host else "127.0.0.1", d.port });
    state.unlock();
    handed_off.store(true, .release);
    const moved = try std.fmt.allocPrint(a, "{{\"host\":\"{s}\",\"port\":{d}}}", .{ host, live.node_port });
    for (others.items) |nm|
    {
        sendTo(nm, .moved, moved) catch {};
    }
    handoffSay("{s} is the operator now; open {s}{s}. This machine joins it as node {s}", .{ name, handoff_url, if (d.open_to_network) "" else " on that machine", old_name });
    // Long enough for the page to show where the operator went.
    proc.sleepMs(4000);
    becomeNode(a, host, live);
}

fn clearAnswer(name: []const u8) void
{
    state.lock();
    defer state.unlock();
    const n = state.find(name) orelse return;
    if (n.answer) |old|
    {
        gpa_global.free(old);
    }
    n.answer = null;
}

/// Ends this dashboard and starts a node agent that links to the new operator.
fn becomeNode(a: std.mem.Allocator, host: []const u8, live: Options) noreturn
{
    const target = std.fmt.allocPrint(a, "{s}:{d}", .{ host, live.node_port }) catch std.process.exit(1);
    if (live.settings_path) |sp|
    {
        // The tray launcher starts what the settings say once this exits with the restart code.
        var sf = settings_file.load(a, sp) orelse settings_file.Settings{};
        sf.role = "node";
        sf.node.dashboard = target;
        if (sf.node.models.len == 0)
        {
            sf.node.models = live.models;
        }
        settings_file.save(a, sp, sf) catch
        {
            std.debug.print("dashboard: could not switch the settings to a node; start it as one by hand\n", .{});
            std.process.exit(1);
        };
        std.debug.print("dashboard: the settings now say node, linking to {s}; restarting as one\n", .{target});
        std.process.exit(restart_code);
    }
    const log_dir = std.fmt.allocPrint(a, "{s}/node-logs", .{live.log_dir}) catch std.process.exit(1);
    const argv = [_][]const u8{ engine_path, "node", "--dashboard", target, "--secret-file", live.secret_file, "--models", live.models, "--log-dir", log_dir };
    if (!proc.spawnDetached(a, &argv))
    {
        std.debug.print("dashboard: could not start a node agent; run: tfswarm node --dashboard {s} --secret-file {s} --models {s}\n", .{ target, live.secret_file, live.models });
        std.process.exit(1);
    }
    std.debug.print("dashboard: started a node agent linking to {s} (logs in {s}); this dashboard ends\n", .{ target, log_dir });
    std.process.exit(0);
}

/// Sends each approved node what its own view shows, every few seconds.
fn viewMain() void
{
    while (true)
    {
        proc.sleepMs(3000);
        var arena: std.heap.ArenaAllocator = .init(gpa_global);
        defer arena.deinit();
        pushViews(arena.allocator()) catch {};
    }
}

/// The page's state, and where and how the node's chat reaches this dashboard's API; sealed, since it carries the key.
fn pushViews(a: std.mem.Allocator) !void
{
    const st = try stateJson(a);
    var names: std.ArrayList([]const u8) = .empty;
    var body: std.ArrayList(u8) = .empty;
    state.lock();
    {
        defer state.unlock();
        try body.print(a, "{{\"api\":{{\"port\":{d},\"open\":{},\"key\":", .{ opts_global.port, opts_global.addr != loopback });
        if (api_key) |k|
        {
            try proc.jsonString(a, &body, k);
        }
        else
        {
            try body.appendSlice(a, "null");
        }
        for (&state.nodes) |*n|
        {
            if (n.name_len > 0 and n.approved and n.conn != null)
            {
                try names.append(a, try a.dupe(u8, n.name()));
            }
        }
    }
    try body.appendSlice(a, "},\"state\":");
    try body.appendSlice(a, st);
    try body.append(a, '}');
    if (body.items.len + 64 > auth.max_body)
    {
        return;
    }
    for (names.items) |nm|
    {
        sendSealed(a, nm, .view, body.items) catch {};
    }
}

/// Sends `plain` to a node sealed under its link's key.
fn sendSealed(a: std.mem.Allocator, name: []const u8, kind: auth.Kind, plain: []const u8) !void
{
    state.lock();
    const n = state.find(name);
    const cn = if (n) |x| x.conn else null;
    state.unlock();
    const cnx = cn orelse return error.NodeOffline;
    const sealed = try cnx.link.seal(a, kind, plain);
    cnx.send(kind, sealed) catch return error.NodeOffline;
}

/// Gives a passphrase node the node secret, which its peer links need; call with the lock held, once approved.
fn sendSecret(n: *Node) void
{
    const conn = n.conn orelse return;
    if (!n.by_passphrase or n.secret_sent)
    {
        return;
    }
    const sealed = conn.link.seal(gpa_global, .secret, node_secret) catch return;
    defer gpa_global.free(sealed);
    conn.send(.secret, sealed) catch return;
    n.secret_sent = true;
}

/// Marks an approved node trusted or not.
fn trustNode(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const req = std.json.parseFromSliceLeaky(struct { name: []const u8, trusted: bool }, a, body, .{ .ignore_unknown_fields = true }) catch {
        return apiError(fd, 400, "Send {\"name\": \"...\", \"trusted\": true|false}.");
    };
    state.lock();
    defer state.unlock();
    const n = state.find(req.name) orelse return apiError(fd, 404, "No node by that name.");
    if (!n.approved)
    {
        return apiError(fd, 409, "Approve the node first.");
    }
    n.trusted = req.trusted;
    saveApproved();
    std.debug.print("dashboard: node {s} {s} by the operator\n", .{ req.name, if (req.trusted) "trusted" else "no longer trusted" });
    return sendSimple(fd, 200, "application/json", "{\"ok\":true}", "");
}

/// Sets the cluster passphrase, or clears it with an empty one; it applies to the next links.
fn setPassphrase(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const req = std.json.parseFromSliceLeaky(struct { passphrase: []const u8 }, a, body, .{ .ignore_unknown_fields = true }) catch {
        return apiError(fd, 400, "Send {\"passphrase\": \"...\"} (empty to turn it off).");
    };
    const text = std.mem.trim(u8, req.passphrase, " \t\r\n");
    auth.savePassphrase(gpa_global, opts_global.passphrase_file, text) catch |err| switch (err)
    {
        error.SecretTooShort => return apiError(fd, 400, "A passphrase is 8 to 256 characters."),
        error.SecretMalformed => return apiError(fd, 400, "A passphrase is printable ASCII on one line."),
        error.SecretExposed => return apiError(fd, 500, "The passphrase file must be inside your user profile folder."),
        else => return apiError(fd, 500, "Could not write the passphrase file."),
    };
    // Links under way may still use the old text, so it is kept, not freed.
    const kept: ?[]u8 = if (text.len == 0) null else try gpa_global.dupe(u8, text);
    state.lock();
    passphrase = kept;
    state.unlock();
    std.debug.print("dashboard: the cluster passphrase was {s} by the operator\n", .{if (kept == null) "turned off" else "set"});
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
    /// False: this machine only routes. Null: whatever the model's share says.
    experts_here: ?bool = null,
};

fn load(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    var why: std.ArrayList(u8) = .empty;
    queueLoad(a, body, false, &why) catch |err| switch (err)
    {
        error.Malformed => return apiError(fd, 400, "The load request is malformed."),
        error.Busy => return apiError(fd, 409, "A load or stop is already under way."),
        error.Refused => return apiError(fd, 400, why.items),
        error.Unbalanced =>
        {
            // The page offers to rebalance when it sees this code.
            var out: std.ArrayList(u8) = .empty;
            try out.appendSlice(a, "{\"code\":\"rebalance\",\"error\":");
            try openai.writeString(a, &out, why.items);
            try out.append(a, '}');
            return sendSimple(fd, 409, "application/json", out.items, "");
        },
        else => return apiError(fd, 500, "Could not build the plan."),
    };
    return sendSimple(fd, 202, "application/json", "{\"ok\":true}", "");
}

/// Checks a load request and hands its plan to the supervisor; `why` says why it was refused.
/// `moved` drops the choice of experts here, which was made for another machine.
fn queueLoad(a: std.mem.Allocator, body: []const u8, moved: bool, why: *std.ArrayList(u8)) !void
{
    var req = std.json.parseFromSliceLeaky(LoadRequest, a, body, .{ .ignore_unknown_fields = true }) catch return error.Malformed;
    if (moved)
    {
        req.experts_here = null;
    }
    try fetchOwners(a, req.model, req.nodes, why);
    const plan = try gpa_global.create(Plan);
    plan.* = .{ .arena = .init(gpa_global), .model = "", .nodes = &.{}, .starts = &.{}, .router_argv = &.{}, .settings = "" };
    var handed = false;
    defer if (!handed)
    {
        plan.arena.deinit();
        gpa_global.destroy(plan);
    };
    state.lock();
    defer state.unlock();
    if (state.run == .starting or state.run == .stopping or state.pending != null)
    {
        return error.Busy;
    }
    try buildPlan(plan, req, why);
    state.pending = plan;
    handed = true;
    state.run = .starting;
    state.since_ns = proc.monoNs();
    if (state.last_load) |old|
    {
        gpa_global.free(old);
    }
    state.last_load = gpa_global.dupe(u8, body) catch null;
    state.say("loading {s} on {d} process{s}", .{ plan.model, plan.nodes.len + 1, if (plan.nodes.len == 0) "" else "es" });
}

/// After a handoff: loads what the old operator ran, once its nodes have linked here.
fn reloadMain(path: []const u8) void
{
    const gpa = gpa_global;
    const body = proc.readSmall(gpa, path) orelse return;
    defer gpa.free(body);
    // Read once: a restart later does not load it again.
    plat.deleteFile(gpa.dupeSentinel(u8, path, 0) catch return);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const req = std.json.parseFromSliceLeaky(LoadRequest, a, body, .{ .ignore_unknown_fields = true }) catch return;
    var waited: u32 = 0;
    while (waited < 600) : (waited += 1)
    {
        proc.sleepMs(1000);
        state.lock();
        var ready = true;
        for (req.nodes) |nm|
        {
            const n = state.find(nm) orelse
            {
                ready = false;
                break;
            };
            ready = ready and n.approved and n.conn != null and n.report != null;
        }
        state.unlock();
        if (ready)
        {
            break;
        }
    }
    var why: std.ArrayList(u8) = .empty;
    queueLoad(a, body, true, &why) catch |err|
    {
        state.lock();
        defer state.unlock();
        state.say("the handoff's reload of {s} did not start: {s}", .{ req.model, if (err == error.Refused or err == error.Unbalanced) why.items else @errorName(err) });
        return;
    };
    std.debug.print("dashboard: reloading {s} on the nodes the last operator used\n", .{req.model});
}

fn refuse(why: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) error{Refused}
{
    why.clearRetainingCapacity();
    why.print(gpa_global, fmt, args) catch {};
    return error.Refused;
}

/// Refuses a load on other nodes than a model's share was made for.
fn unbalanced(why: *std.ArrayList(u8), model: []const u8) error{Unbalanced}
{
    why.clearRetainingCapacity();
    why.print(gpa_global, "{s} is split across other machines than these; rebalance it to load it on them.", .{model}) catch {};
    return error.Unbalanced;
}

/// True if node `n` is this machine's own agent, whose models folder is the dashboard's.
fn isSelf(n: *Node) bool
{
    var ib: [16]u8 = undefined;
    var hb: [64]u8 = undefined;
    return std.mem.startsWith(u8, proc.formatIp4(n.addr, &ib), "127.") and std.mem.eql(u8, n.name(), proc.hostName(&hb));
}

/// Checks a load request against what the nodes reported and builds its
/// commands; call with the lock held.
fn buildPlan(plan: *Plan, req: LoadRequest, why: *std.ArrayList(u8)) !void
{
    const a = plan.arena.allocator();
    const opts = opts_global;
    plan.seq = load_seq.fetchAdd(1, .monotonic);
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
    const routes = !(req.experts_here orelse true);
    if (routes and req.nodes.len == 0)
    {
        return refuse(why, "Tick at least one machine to load {s} on.", .{req.model});
    }
    if (routes and req.cache > 0)
    {
        return refuse(why, "Set the expert cache slots to 0, or tick this machine.", .{});
    }
    var shared = false;
    var rec_owners: []const u8 = "";
    if (share_node.readRecord(a, opts.models, req.model)) |rec|
    {
        if (rec.state == .verified and rec.rank == 0 and rec.ranks != req.nodes.len + 1)
        {
            return unbalanced(why, req.model);
        }
        if (rec.state != .verified or rec.rank != 0)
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
                return unbalanced(why, req.model);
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
        try s.print(a, "{{\"rank\":{d},\"ranks\":{d},\"seq\":{d},\"model\":", .{ rank, ranks, plan.seq });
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
        if (n.trusted)
        {
            try s.appendSlice(a, ",\"verify\":false");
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
            .table_rows = r.table_rows,
            .tables = tablesOf(r, req.model),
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
    var argv: std.ArrayList([]const u8) = .empty;
    const mode: []const u8 = if (names.items.len == 0) "local" else if (rdma) "rdma-router" else "router";
    try argv.appendSlice(a, &.{ engine_path, mode, model_path });
    if (req.cache == 0)
    {
        const owners = if (shared) try sharedOwners(a, opts.models, req.model, rec_owners, ranks) else null;
        // A share's owners are fixed, so moving experts off or onto this machine takes a rebalance.
        machines.items[0].routes = routes and !shared;
        placed = try placeExperts(a, opts, req.model, model_path, size, machines.items, req.gpu, owners, why);
        if (shared and ((routes and placed.?.here) or (req.experts_here == true and routesOnly(req.model))))
        {
            return unbalanced(why, req.model);
        }
    }
    else if (try tablesOnDisk(a, opts, model_path, size, machines.items[0], req.gpu))
    {
        try argv.appendSlice(a, &.{ "--tables", "disk" });
    }
    const here = if (placed) |p| p.here else true;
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
            var first = true;
            for (p.parts) |t|
            {
                if (t.rank == rank)
                {
                    try full.print(a, "{s}[{d},{d}]", .{ if (first) ",\"tables\":[" else ",", t.offset, t.len });
                    first = false;
                }
            }
            if (!first)
            {
                try full.print(a, "],\"tables_disk\":{}", .{p.tables_disk[rank]});
            }
        }
        try full.append(a, '}');
        s.* = full.items;
    }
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
        if (p.home != .ram)
        {
            try argv.appendSlice(a, &.{ "--tables", @tagName(p.home) });
        }
        for (p.parts) |t|
        {
            try argv.appendSlice(a, &.{ "--table-part", try std.fmt.allocPrint(a, "{d}:{d}:{d}", .{ t.rank, t.offset, t.len }) });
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
    try settings.print(a, "{{\"transport\":\"{s}\",\"gpu\":{},\"ctx\":{d},\"payload\":\"{s}\",\"kv_format\":\"{s}\",\"reuse\":{},\"cache\":{d},\"experts_here\":{}}}", .{ if (rdma) "rdma" else "tcp", req.gpu, req.ctx, req.payload, req.kv_format, req.reuse, req.cache, req.experts_here orelse here });
    plan.model = try a.dupe(u8, req.model);
    plan.nodes = names.items;
    plan.starts = starts.items;
    plan.router_argv = argv.items;
    plan.settings = settings.items;
}

fn tablesOf(r: Report, model: []const u8) []const [2]u64
{
    for (r.shares) |sh|
    {
        if (std.mem.eql(u8, sh.model, model))
        {
            return sh.tables;
        }
    }
    return &.{};
}

/// Whether rank 0 reads its n-gram tables from disk, when nothing plans the load.
fn tablesOnDisk(a: std.mem.Allocator, opts: Options, model_path: [:0]const u8, size: u64, here: Machine, gpu_run: bool) !bool
{
    const file = mf.File.open(model_path) catch return false;
    defer file.close();
    var st = mf.openModel(a, model_path, file, null) catch return false;
    defer st.deinit(a);
    var base: Base = .{ .bytes = size };
    for ((try plannerModel(a, st.model)).bytes) |b|
    {
        base.bytes -|= b;
    }
    base.tables = if (st.gguf_header) |h| tables.total(try tables.find(a, h)) else 0;
    return !base.fits(here, opts.placement, gpu_run);
}

fn localMachine(a: std.mem.Allocator, models: []const u8) !Machine
{
    return .{ .mem_available_mb = proc.memory(a).available_mb, .gpu = proc.gpuName(a) != null, .tiers = proc.tiers(a, models) };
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
    /// Whether this machine holds any experts.
    here: bool,
    /// Where rank 0 reads n-gram tables, which ranks hold them, and which of those read their disk.
    home: tables.Home,
    parts: []const tables.Part,
    tables_disk: []const bool,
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
    const list: []const tables.Table = if (st.gguf_header) |h| try tables.find(a, h) else &.{};
    const base: Base = .{ .bytes = size -| expert_bytes, .tables = tables.total(list) };
    const use_text = proc.readSmall(a, try std.fmt.allocPrint(a, "{s}.use", .{model_path}));
    const use: ?[]const u64 = if (use_text) |t| placement.parseUse(a, t, m.layers, m.experts) catch null else null;
    const policy = std.meta.stringToEnum(placement.Policy, opts.placement.policy) orelse .tiered;
    const keep: ?[]const u8 = if (owners) |o| (if (o.len > 0) o else (try placement.Placement.even(a, machines.len, m.layers, m.experts, try placement.sizesOf(a, m))).owner) else null;
    const planner: placing.Placing = .{ .a = a, .model = m, .machines = machines, .base = base, .settings = opts.placement, .gpu_run = gpu_run, .options = .{ .policy = policy, .latency_weight = opts.placement.latency_weight, .cache_slots = opts.placement.cache_slots, .use = use, .owners = keep } };
    const chosen = planner.best(list, owners != null) catch |err|
    {
        if (err == error.NoRoom)
        {
            return refuse(why, "{s} does not fit: after the reserve, the nodes' limits and the caps, their memory and storage hold less than its experts.", .{model});
        }
        return err;
    };
    const p = chosen.p;
    const rooms = chosen.rooms;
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
    const even = try placement.Placement.even(a, machines.len, m.layers, m.experts, try placement.sizesOf(a, m));
    for (p.owner, p.tier, m.bytes, 0..) |o, t, b, k|
    {
        // Dense and hybrid layers, and Bolt's missing experts (TASK-50), hold no expert weights.
        if (b == 0)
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
    try json.append(a, ']');
    if (list.len > 0)
    {
        try json.print(a, ",\"tables\":{{\"home\":\"{t}\",\"mb\":{d},\"hdd\":{},\"parts\":[", .{ chosen.home, base.tables >> 20, machines[0].tiers.hdd });
        var first = true;
        for (machines, 0..) |_, r|
        {
            var held: u64 = 0;
            for (chosen.parts) |t|
            {
                held += if (t.rank == r) t.len else 0;
            }
            if (held > 0)
            {
                try json.print(a, "{s}{{\"rank\":{d},\"mb\":{d},\"disk\":{}}}", .{ if (first) "" else ",", r, held >> 20, chosen.disk[r] });
                first = false;
            }
        }
        try json.appendSlice(a, "]}");
    }
    try json.append(a, '}');
    return .{
        .home = chosen.home,
        .parts = chosen.parts,
        .tables_disk = chosen.disk,
        .text = if (default) "" else try p.toText(a, m.dense_layers),
        .streams = streams,
        .json = json.items,
        .calibrate = use == null and policy == .tiered and owners == null,
        .owner = p.owner,
        .here = std.mem.max(usize, &counts[0]) > 0,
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

/// Counts a `/v1` request in, first waiting while a rebalance switches placements, up to three minutes.
fn enterV1() void
{
    var waited: u32 = 0;
    while (true) : (waited += 100)
    {
        state.lock();
        if (!state.switching or waited >= 180_000)
        {
            state.in_flight += 1;
            state.unlock();
            return;
        }
        state.unlock();
        proc.sleepMs(100);
    }
}

fn leaveV1() void
{
    state.lock();
    defer state.unlock();
    state.in_flight -= 1;
}

/// Lets the `/v1` requests already under way finish, up to two minutes.
fn drainV1() void
{
    var waited: u32 = 0;
    while (waited < 120_000) : (waited += 100)
    {
        state.lock();
        const n = state.in_flight;
        state.unlock();
        if (n == 0)
        {
            return;
        }
        proc.sleepMs(100);
    }
}

/// The router's log without its `load: N%` lines, and the last such N.
fn splitLog(a: std.mem.Allocator, raw: []const u8) !struct { text: []const u8, percent: ?u8 }
{
    var text: std.ArrayList(u8) = .empty;
    var percent: ?u8 = null;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |full|
    {
        const line = std.mem.trimEnd(u8, full, "\r");
        if (std.mem.startsWith(u8, line, mf.load_prefix) and std.mem.endsWith(u8, line, "%"))
        {
            if (std.fmt.parseInt(u8, line[mf.load_prefix.len .. line.len - 1], 10)) |n|
            {
                percent = n;
                continue;
            }
            else |_|
            {
            }
        }
        try text.appendSlice(a, full);
        if (lines.peek() != null)
        {
            try text.append(a, '\n');
        }
    }
    return .{ .text = text.items, .percent = percent };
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
    const has_pass = passphrase != null;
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
        try out.print(a, ",\"bytes\":{d},\"routes\":{}}}", .{ m.bytes, routesOnly(m.name) });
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
    try out.append(a, '}');
    try selfbuild.writeJson(a, &out, false);
    try out.appendSlice(a, ",\"downloads\":");
    try hub.writeJson(a, &out);
    try out.print(a, ",\"managed\":{},\"api_key\":{},\"gpu_build\":{},\"gpu_default\":{},\"node_port\":{d},\"passphrase_set\":{},\"nodes\":[", .{ opts_global.settings_path != null, keyed, build_options.gpu, gpu_default, opts_global.node_port, has_pass });
    const router_log = try std.fmt.allocPrint(a, "{s}/router.log", .{opts_global.log_dir});
    const log = try splitLog(a, try proc.tail(a, router_log, 8 << 10));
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
            try out.print(a, ",\"updating\":{},\"update\":", .{n.updating});
            try proc.jsonString(a, &out, n.update_buf[0..n.update_len]);
            try out.print(a, ",\"approved\":{},\"trusted\":{},\"passphrase\":{},\"online\":{},\"addr\":\"{s}\",\"seen_s\":{d:.1},\"report\":{s}}}", .{
                n.approved,
                n.trusted,
                n.conn != null and n.by_passphrase,
                n.conn != null,
                proc.formatIp4(n.addr, &ib),
                if (n.seen_ns == 0) -1.0 else @as(f64, @floatFromInt(now - n.seen_ns)) / 1e9,
                if (n.report) |r| r else "null",
            });
        }
        try out.appendSlice(a, "],\"share\":");
        try shareJson(a, &out);
        try out.appendSlice(a, ",\"rebalance\":");
        try rebalanceJson(a, &out);
        try out.appendSlice(a, ",\"handoff\":");
        if (handoff_message.items.len > 0)
        {
            try out.print(a, "{{\"busy\":{},\"failed\":{},\"url\":", .{ handoff_busy, handoff_failed });
            try proc.jsonString(a, &out, handoff_url);
            try out.appendSlice(a, ",\"message\":");
            try proc.jsonString(a, &out, handoff_message.items);
            try out.append(a, '}');
        }
        else
        {
            try out.appendSlice(a, "null");
        }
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
        // Only the new router's log counts, not the last one's.
        if (state.run == .starting and state.router_pid != null and log.percent != null)
        {
            try out.print(a, ",\"load\":{d}", .{log.percent.?});
        }
    }
    try out.appendSlice(a, ",\"router_log\":");
    try proc.jsonString(a, &out, log.text);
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

var load_seq = std.atomic.Value(u32).init(1);

/// Why a node refused a start, in the page's words.
fn refusalText(err: []const u8) []const u8
{
    if (std.mem.eql(u8, err, "PlacementOutsideShare"))
    {
        return "the plan gave it experts its share does not hold (see its agent log)";
    }
    if (std.mem.eql(u8, err, "WrongShareRank"))
    {
        return "its share of this model is for another rank; load with the nodes in the order it was shared";
    }
    if (std.mem.eql(u8, err, "NoSuchModel"))
    {
        return "it does not have this model";
    }
    return err;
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
            if (r.refused) |rf|
            {
                if (rf.seq == p.seq)
                {
                    state.say("node {s} refused rank {d}: {s}", .{ name, rank, refusalText(rf.@"error") });
                    state.unlock();
                    return error.RankRefused;
                }
            }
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
            const log = proc.readSmall(arena.allocator(), log_path) orelse "";
            if (std.mem.indexOf(u8, log, "error: OutOfMemory") != null)
            {
                state.say("this machine ran out of memory loading {s}; add nodes, or close other programs", .{p.model});
            }
            else
            {
                state.say("the router exited with {d} while loading; see its log", .{router.*.?.exit.?});
            }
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
    try openai.writeError(gpa, &body, message, kind, null, null);
    try sendSimple(fd, status, "application/json", body.items, "");
}

/// What `POST /api/shares` asks for: a model from Hugging Face, split among the dashboard (rank 0) and these nodes.
const ShareRequest = struct {
    repo: []const u8,
    revision: []const u8 = "main",
    /// A .gguf (the first part, if split), or empty for a safetensors checkpoint folder.
    file: []const u8 = "",
    nodes: []const []const u8 = &.{},
    /// "hf": every node fetches its own pieces; "dashboard": the dashboard sends them from its whole copy;
    /// "auto": the dashboard's copy if it has one.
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
    /// The same, one rank per entry, and every unit of the model with its ranges (TASK-57).
    owner: []const u8 = &.{},
    /// Copies of n-gram table bytes that nodes hold.
    parts: []const tables.Part = &.{},
    units: []share.Unit = &.{},
    busy: bool = true,
    failed: bool = false,
    /// Bytes every machine has so far, and will need.
    done: std.atomic.Value(u64) = .init(0),
    total: std.atomic.Value(u64) = .init(0),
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
var hf_token_path: []const u8 = "";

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
    if (!std.mem.eql(u8, req.source, "hf") and !std.mem.eql(u8, req.source, "dashboard") and !std.mem.eql(u8, req.source, "auto"))
    {
        return apiError(fd, 400, "The source is hf, dashboard or auto.");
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
    if (std.mem.eql(u8, run.source, "auto"))
    {
        state.lock();
        run.source = if (local_whole) "dashboard" else "hf";
        state.unlock();
    }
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
    const owner = try shareOwners(a, run, st, local_whole);
    run.owners = try placement.encodeOwners(a, owner);
    run.owner = owner;
    const owners_path = try std.fmt.allocPrintSentinel(a, "{s}.owners", .{model_path}, 0);
    _ = plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{owners_path}, 0), owners_path, run.owners);
    const p = share_node.plan(a, run.files, st.model, ranks, owner, run.parts) catch |err|
    {
        if (err == error.ConvertedExperts)
        {
            run.say("{s}'s experts are converted as they are read (FP8, NVFP4 or MXFP4), which shares do not cover yet", .{run.model});
        }
        return err;
    };
    run.plan = p;
    run.units = try share_node.units(a, run.files, st.model);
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
        j.secret = node_secret;
        j.name = "dashboard";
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
        try pushAll(run, p.pieces, local_whole);
    }
    try waitPhase(run, .fetched, "fetching");
    try checkAndSeal(run);
}

/// Which rank owns each (layer, expert) in a new share: the planner's choice for the machines' memory and free space.
/// Also chooses the nodes that hold its n-gram tables, when this machine would read them from a hard drive.
fn shareOwners(a: std.mem.Allocator, run: *ShareRun, st: mf.ModelState, local_whole: bool) ![]const u8
{
    const pm = try plannerModel(a, st.model);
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
        try machines.append(a, .{ .name = name, .mem_available_mb = r.mem_available_mb, .gpu = r.gpu != null, .tiers = r.tiers, .limits = r.limits, .rtt_ms = @as(f64, @floatFromInt(n.rtt_us)) / 1000, .table_rows = r.table_rows });
    }
    const list: []const tables.Table = if (st.gguf_header) |h| try tables.find(a, h) else &.{};
    const base: Base = .{ .bytes = size -| expert_bytes, .tables = tables.total(list) };
    const here = machines.items[0];
    const in_ram = base.fits(here, opts.placement, gpu_run);
    const rooms = try a.alloc(placement.Room, machines.items.len);
    for (rooms, machines.items, 0..) |*r, mc, i|
    {
        r.* = if (i == 0) base.room(mc, opts.placement, gpu_run, in_ram) else roomOf(mc, opts.placement, gpu_run, 0, 0);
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
    if (!in_ram and here.tiers.hdd)
    {
        const free = try placing.leftOver(a, rooms, p, pm.bytes, machines.items);
        const store = try a.alloc(u64, rooms.len);
        for (store, rooms) |*s, r|
        {
            s.* = r.disk;
        }
        for (p.owner, pm.bytes) |o, b|
        {
            store[o] -|= b;
        }
        for (free, store) |*f, s|
        {
            f.* = @min(f.*, s);
        }
        run.parts = try tables.choose(a, list, free, try placing.rttsOf(a, machines.items));
        for (run.parts) |t|
        {
            // A table made as the model is read has no bytes of its own to send.
            _ = share_node.fileOf(run.files, t.offset, t.len) catch
            {
                run.parts = &.{};
                break;
            };
        }
    }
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
    try out.appendSlice(a, "],\"tables\":[");
    var first = true;
    for (run.parts) |t|
    {
        if (t.rank == r)
        {
            try out.print(a, "{s}[{d},{d}]", .{ if (first) "" else ",", t.offset, t.len });
            first = false;
        }
    }
    try out.append(a, ']');
    if (std.mem.eql(u8, source, "hf"))
    {
        try out.print(a, ",\"helpers\":{s}", .{try helpersJson(a, run, r)});
    }
    try out.append(a, '}');
    return out.items;
}

fn sendTo(name: []const u8, kind: auth.Kind, body: []const u8) !void
{
    state.lock();
    const n = state.find(name);
    const cn = if (n) |x| x.conn else null;
    if (n != null and kind != .piece and kind != .units and kind != .answer and kind != .logs and kind != .owners and kind != .view and kind != .secret and kind != .moved and kind != .build_part)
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
            run.done.store(done, .monotonic);
            run.total.store(total, .monotonic);
            run.say("{s} {s}: {d:.2} of {d:.2} GB", .{ doing, run.model, @as(f64, @floatFromInt(done)) / 1e9, @as(f64, @floatFromInt(total)) / 1e9 });
        }
    }
}

/// Sends a node its pieces: from the dashboard's whole copy, or fetched from Hugging Face with the token.
/// Pushes every node its pieces at once, so a node on a fast path does not wait behind a slow one (TASK-59).
fn pushAll(run: *ShareRun, pieces: []const []const share.Piece, local_whole: bool) !void
{
    const gpa = gpa_global;
    const threads = try gpa.alloc(?std.Thread, run.nodes.len);
    defer gpa.free(threads);
    const results = try gpa.alloc(anyerror!void, run.nodes.len);
    defer gpa.free(results);
    for (run.nodes, 1.., threads, results) |name, r, *t, *res|
    {
        res.* = {};
        t.* = std.Thread.spawn(.{}, pushOne, .{ run, name, pieces[r], local_whole, res }) catch |err| blk: {
            res.* = err;
            break :blk null;
        };
    }
    for (threads) |t|
    {
        if (t) |th|
        {
            th.join();
        }
    }
    for (results) |res|
    {
        try res;
    }
}

fn pushOne(run: *ShareRun, name: []const u8, pieces: []const share.Piece, local_whole: bool, result: *anyerror!void) void
{
    result.* = pushPieces(run, name, pieces, local_whole);
}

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
                st = try a.dupe(u8, try hashHere(a, run, @intCast(fi), st, ranges, &text));
            }
            else
            {
                st = try hashThere(a, run, run.nodes[rank - 1], @intCast(fi), st, ranges);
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
    // Rank 0's copy of the tables has now been checked, so the nodes' copies are compared with it.
    for (run.parts) |part|
    {
        const at = try share_node.fileOf(run.files, part.offset, part.len);
        var text: [share.state_text_max]u8 = undefined;
        const start = try a.dupe(u8, share.encodeState(share.Sha256.init(.{}), &text));
        const ranges = [1][2]u64{.{ at.offset, part.len }};
        const mine = try a.dupe(u8, try hashHere(a, run, at.file, start, &ranges, &text));
        const theirs = try hashThere(a, run, run.nodes[part.rank - 1], at.file, start, &ranges);
        if (!std.mem.eql(u8, mine, theirs))
        {
            std.debug.print("dashboard: share: node {s}'s copy of the n-gram tables does NOT match this machine's\n", .{run.nodes[part.rank - 1]});
            bad += 1;
        }
    }
    return bad;
}

/// Carries a SHA-256 over ranges of this machine's copy of a file.
fn hashHere(a: std.mem.Allocator, run: *ShareRun, file: u32, start: []const u8, ranges: []const [2]u64, text: *[share.state_text_max]u8) ![]const u8
{
    if (run.local) |j|
    {
        return j.hashRanges(file, start, ranges, text);
    }
    var h = try share.decodeState(start);
    const lf = try share.SparseFile.open(try localPath(a, run, file), run.files[file].bytes);
    defer lf.close();
    try share_node.hashFile(&h, lf, ranges);
    return share.encodeState(h, text);
}

/// The same over a node's copy.
fn hashThere(a: std.mem.Allocator, run: *ShareRun, name: []const u8, file: u32, start: []const u8, ranges: []const [2]u64) ![]const u8
{
    var body: std.ArrayList(u8) = .empty;
    try body.print(a, "{{\"model\":\"{s}\",\"file\":{d},\"state\":\"{s}\",\"ranges\":[", .{ run.model, file, start });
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
        run.say("node {s} could not hash its bytes of {s}: {s}", .{ name, run.entries[file].name, why });
        return error.NodeFailed;
    }
    return got.state orelse error.BadAnswer;
}

/// Runs the relay; on a mismatch checks every piece against a second source and runs it again; then seals.
fn checkAndSeal(run: *ShareRun) !void
{
    if (allTrusted(run.nodes))
    {
        run.say("every holder of {s} is trusted, so the SHA-256 relay is skipped; sealing every share", .{run.model});
        return seal(run);
    }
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
            try pushAll(run, run.plan.?.pieces, false);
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
    return seal(run);
}

/// Whether every named node is trusted.
fn allTrusted(names: []const []const u8) bool
{
    state.lock();
    defer state.unlock();
    for (names) |nm|
    {
        const n = state.find(nm) orelse return false;
        if (!n.trusted)
        {
            return false;
        }
    }
    return true;
}

/// Has every holder hash its pieces and units and index its share.
fn seal(run: *ShareRun) !void
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const a = arena.allocator();
    // Each node also hashes the (layer, expert)s it owns, for later transfers (TASK-57).
    for (run.nodes, 1..) |name, r|
    {
        state.lock();
        if (state.find(name)) |n|
        {
            n.units.clearRetainingCapacity();
        }
        state.unlock();
        for (try share.encodeUnits(a, try ownedUnits(a, run, @intCast(r)), auth.max_body)) |f|
        {
            try sendTo(name, .units, f);
        }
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
    // Rank 0 hashes its own (layer, expert)s, and every header and small file.
    var hashes: std.ArrayList(share.UnitHash) = .empty;
    try hashes.appendSlice(a, try hashLocal(a, run, try ownedUnits(a, run, 0)));
    const dir = try std.fmt.allocPrintSentinel(a, "{s}/shares", .{opts_global.log_dir}, 0);
    plat.makeDir(dir);
    for (run.nodes, 1..) |name, r|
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
        if (got.record) |rec|
        {
            plat.writeFile(path, rec) catch {};
        }
        state.lock();
        const packed_units = if (state.find(name)) |n| a.dupe(u8, n.units.items) catch null else null;
        state.unlock();
        const units = try share.decodeUnits(a, packed_units orelse return error.OutOfMemory);
        const asked = try ownedUnits(a, run, @intCast(r));
        if (units.len != asked.len)
        {
            run.say("node {s} hashed {d} of its {d} units", .{ name, units.len, asked.len });
            return error.NodeFailed;
        }
        for (units, asked) |u, w|
        {
            if (u.kind != .hashed or u.key != w.key)
            {
                return error.BadAnswer;
            }
            try hashes.append(a, .{ .key = u.key, .sha256 = u.sha256 });
        }
    }
    try writeMap(a, run, hashes.items);
    run.say("{s} is shared and verified on this machine and {d} node{s}; load it with the same nodes in the same order", .{ run.model, run.nodes.len, if (run.nodes.len == 1) "" else "s" });
}

/// The share run as JSON, for the page; call with the lock held.
fn shareJson(a: std.mem.Allocator, out: *std.ArrayList(u8)) !void
{
    const run = share_run orelse return out.appendSlice(a, "null");
    try out.appendSlice(a, "{\"model\":");
    try proc.jsonString(a, out, run.model);
    try out.print(a, ",\"busy\":{},\"failed\":{},\"source\":\"{s}\",\"done\":{d},\"total\":{d},\"repo\":", .{ run.busy, run.failed, run.source, run.done.load(.monotonic), run.total.load(.monotonic) });
    try proc.jsonString(a, out, run.repo);
    try out.appendSlice(a, ",\"message\":");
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

/// The units rank `r` holds in a new share, to hash at the seal: its (layer, expert)s, and for rank 0 every header and small file.
fn ownedUnits(a: std.mem.Allocator, run: *ShareRun, r: u16) ![]share.Unit
{
    var out: std.ArrayList(share.Unit) = .empty;
    for (run.units) |u|
    {
        const mine = if (u.key & share.file_unit != 0) r == 0 else run.owner[u.key] == r;
        if (mine)
        {
            var cu = u;
            cu.kind = .hash;
            try out.append(a, cu);
        }
    }
    return out.items;
}

/// Hashes units from rank 0's files: its share, or the whole model.
fn hashLocal(a: std.mem.Allocator, run: *ShareRun, units: []const share.Unit) ![]share.UnitHash
{
    const files = try a.alloc(?mf.File, run.entries.len);
    @memset(files, null);
    defer for (files) |f|
    {
        if (f) |x|
        {
            x.close();
        }
    };
    const buf = try a.alloc(u8, 4 << 20);
    const out = try a.alloc(share.UnitHash, units.len);
    for (units, out) |u, *o|
    {
        var h = share.Sha256.init(.{});
        for (u.ranges) |r|
        {
            if (files[r.file] == null)
            {
                files[r.file] = try mf.File.openSingle(try localPath(a, run, r.file));
            }
            var at = r.offset;
            while (at < r.offset + r.len)
            {
                const n: usize = @intCast(@min(buf.len, r.offset + r.len - at));
                try files[r.file].?.readAt(at, buf[0..n]);
                h.update(buf[0..n]);
                at += n;
            }
        }
        o.* = .{ .key = u.key, .sha256 = undefined };
        h.final(&o.sha256);
    }
    return out;
}

fn mapPath(a: std.mem.Allocator, model: []const u8) ![:0]u8
{
    return std.fmt.allocPrintSentinel(a, "{s}/shares/{s}.map", .{ opts_global.log_dir, model }, 0);
}

fn saveMap(a: std.mem.Allocator, m: share.Map) !void
{
    var w: std.Io.Writer.Allocating = .init(a);
    try m.write(&w.writer);
    const path = try mapPath(a, m.model);
    if (!plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{path}, 0), path, w.written()))
    {
        return error.CannotWriteMap;
    }
    rememberRoutes(m.model, m.routes);
}

/// Whether each model's share leaves this machine only routing, so the maps are read once.
var routes_cache: std.StringHashMapUnmanaged(bool) = .empty;
var routes_mutex: plat.Mutex = .{};

fn rememberRoutes(model: []const u8, routes: bool) void
{
    routes_mutex.acquire();
    defer routes_mutex.release();
    if (routes_cache.getPtr(model)) |v|
    {
        v.* = routes;
        return;
    }
    const key = gpa_global.dupe(u8, model) catch return;
    routes_cache.put(gpa_global, key, routes) catch gpa_global.free(key);
}

fn routesOnly(model: []const u8) bool
{
    {
        routes_mutex.acquire();
        defer routes_mutex.release();
        if (routes_cache.get(model)) |v|
        {
            return v;
        }
    }
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const routes = if (readMap(arena.allocator(), model)) |m| m.routes else false;
    rememberRoutes(model, routes);
    return routes;
}

/// Keeps the share's map: its files, nodes and every unit's hash, which later transfers are checked against.
fn writeMap(a: std.mem.Allocator, run: *ShareRun, hashes: []share.UnitHash) !void
{
    const files = try a.alloc(share.MapFile, run.entries.len);
    for (files, run.entries, run.files, run.repo_paths) |*f, e, pf, rp|
    {
        f.* = .{ .entry = e, .base = pf.base, .header = pf.header, .path = rp };
    }
    std.mem.sort(share.UnitHash, hashes, {}, struct {
        fn lt(_: void, x: share.UnitHash, y: share.UnitHash) bool
        {
            return x.key < y.key;
        }
    }.lt);
    try saveMap(a, .{ .model = run.model, .repo = run.repo, .revision = run.commit, .folder = run.folder, .nodes = run.nodes, .files = files, .units = hashes });
}

fn readMap(a: std.mem.Allocator, model: []const u8) ?share.Map
{
    const text = proc.readUpTo(a, mapPath(a, model) catch return null, 256 << 20) orelse return null;
    return share.Map.parse(a, text) catch null;
}

/// A file of a share on this machine, as the engine opens it.
fn localFile(a: std.mem.Allocator, m: share.Map, file: u32) ![:0]u8
{
    if (m.folder)
    {
        return std.fmt.allocPrintSentinel(a, "{s}/{s}/{s}", .{ opts_global.models, m.model, m.files[file].entry.name }, 0);
    }
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ opts_global.models, m.files[file].entry.name }, 0);
}

fn sendPiece(name: []const u8, bytes: []const u8) anyerror!void
{
    try sendTo(name, .piece, bytes);
}

/// A node's `want` (TASK-57): bytes of a share from this machine's copy, or through it from Hugging Face.
fn wantMain(name: []u8, body: []u8) void
{
    defer gpa_global.free(name);
    defer gpa_global.free(body);
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const a = arena.allocator();
    // A node keeps several `want`s in flight, and the id says which one an answer ends.
    const Id = struct { id: u16 = 0 };
    const id = (std.json.parseFromSliceLeaky(Id, a, body, .{ .ignore_unknown_fields = true }) catch Id{}).id;
    var buf: [128]u8 = undefined;
    serveWant(a, name, body) catch |err|
    {
        sendTo(name, .answer, std.fmt.bufPrint(&buf, "{{\"kind\":\"want\",\"id\":{d},\"error\":\"{t}\"}}", .{ id, err }) catch "{}") catch {};
        return;
    };
    sendTo(name, .answer, std.fmt.bufPrint(&buf, "{{\"kind\":\"want\",\"id\":{d},\"ok\":true}}", .{id}) catch "{}") catch {};
}

fn serveWant(a: std.mem.Allocator, name: []const u8, body: []const u8) !void
{
    const w = try std.json.parseFromSliceLeaky(move.Want, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    if (!proc.validModelName(w.model))
    {
        return error.BadModel;
    }
    const m = readMap(a, w.model) orelse return error.NoMap;
    if (w.file >= m.files.len or w.len == 0 or w.offset > m.files[w.file].entry.bytes or w.len > m.files[w.file].entry.bytes - w.offset)
    {
        return error.BadRange;
    }
    const frame = try a.alloc(u8, 12 + (192 << 10));
    if (!w.hf)
    {
        // Only verified bytes: rank 0's share, or the whole model this dashboard indexed.
        if (share_node.readRecord(a, opts_global.models, w.model)) |rec|
        {
            if (rec.state != .verified or !rec.covers(w.file, w.offset, w.len))
            {
                return error.NotHeld;
            }
        }
        else if (proc.modelSize(a, opts_global.models, w.model) == null)
        {
            return error.NotHeld;
        }
        const f = try mf.File.openSingle(try localFile(a, m, w.file));
        defer f.close();
        try move.sendRange(f, w.file, w.offset, w.len, frame, name, sendPiece);
        return;
    }
    const url = try fetch.resolveUrl(a, m.repo, m.revision, m.files[w.file].path);
    var fw: Forward = .{ .name = name, .file = w.file, .at = w.offset, .frame = frame };
    _ = try fetch.get(a, url, .{ .offset = w.offset, .len = w.len }, hf_token, .{ .ctx = &fw, .write = Forward.write });
    try fw.flush();
}

var logs_seq = std.atomic.Value(u32).init(1);
var build_seq = std.atomic.Value(u32).init(1);

/// Sends this dashboard's own build to a node, which checks it, puts it in place and restarts on it.
fn updateNode(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const Ask = struct { name: []const u8 = "" };
    const q = std.json.parseFromSliceLeaky(Ask, a, body, .{ .ignore_unknown_fields = true }) catch return apiError(fd, 400, "Send {\"name\"}.");
    const own = selfbuild.sha256() orelse return apiError(fd, 500, "This dashboard could not read its own build.");
    state.lock();
    defer state.unlock();
    const n = state.find(q.name) orelse return apiError(fd, 404, "No such node.");
    if (!n.approved or n.conn == null)
    {
        return apiError(fd, 409, "That node is offline or not approved.");
    }
    if (n.updating)
    {
        return apiError(fd, 409, "That node is being updated.");
    }
    const r = parseReport(a, try a.dupe(u8, n.report orelse return apiError(fd, 409, "That node has not reported yet."))) orelse return apiError(fd, 409, "That node's report cannot be read.");
    const b = r.build orelse return apiError(fd, 409, "That node runs a build from before updates from the operator; update it by hand once.");
    if (!b.takes)
    {
        return apiError(fd, 409, "That node does not take builds from the operator.");
    }
    if (!std.mem.eql(u8, b.os, selfbuild.os) or !std.mem.eql(u8, b.arch, selfbuild.arch) or b.gpu != selfbuild.gpu)
    {
        return apiError(fd, 409, try std.fmt.allocPrint(a, "That node runs a {s} {s} {s} build, and this dashboard can only send its own ({s} {s} {s}).", .{ b.os, b.arch, if (b.gpu) "CUDA" else "CPU", selfbuild.os, selfbuild.arch, if (selfbuild.gpu) "CUDA" else "CPU" }));
    }
    if (std.mem.eql(u8, b.sha256, own))
    {
        return apiError(fd, 409, "That node already runs this dashboard's build.");
    }
    if (r.rank != null)
    {
        return apiError(fd, 409, "That node runs a rank; stop the model first.");
    }
    const name = try gpa_global.dupe(u8, n.name());
    n.updating = true;
    setUpdate(n, "sending the build", .{});
    const t = std.Thread.spawn(.{}, updateMain, .{name}) catch
    {
        gpa_global.free(name);
        n.updating = false;
        return apiError(fd, 500, "Could not start the update.");
    };
    t.detach();
    return sendSimple(fd, 202, "application/json", "{\"ok\":true}", "");
}

/// Call with the lock held.
fn setUpdate(n: *Node, comptime fmt: []const u8, args: anytype) void
{
    n.update_len = (std.fmt.bufPrint(&n.update_buf, fmt, args) catch @as([]u8, n.update_buf[0..0])).len;
}

fn updateMain(name: []const u8) void
{
    defer gpa_global.free(name);
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    const a = arena.allocator();
    var t: [16]u8 = undefined;
    const why: ?[]const u8 = sendBuild(a, name) catch |err| @errorName(err);
    state.lock();
    defer state.unlock();
    const n = state.find(name) orelse return;
    n.updating = false;
    if (why) |w|
    {
        setUpdate(n, "update failed: {s}", .{w});
        std.debug.print("{s} dashboard: updating {s} failed: {s}\n", .{ stamp(&t), name, w });
        return;
    }
    setUpdate(n, "restarting on build {s}", .{selfbuild.version});
    std.debug.print("{s} dashboard: sent build {s} to {s}, which restarts on it\n", .{ stamp(&t), selfbuild.version, name });
}

/// Null once the node took the build; the node's reason when it refused.
fn sendBuild(a: std.mem.Allocator, name: []const u8) !?[]const u8
{
    const bytes = proc.readUpTo(a, selfbuild.exePath(), selfbuild.max_bytes) orelse return error.CannotReadOwnBuild;
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &sum, .{});
    const id = build_seq.fetchAdd(1, .monotonic);
    try sendTo(name, .build, try std.fmt.allocPrint(a, "{{\"id\":{d},\"size\":{d},\"sha256\":\"{s}\"}}", .{ id, bytes.len, std.fmt.bytesToHex(sum, .lower) }));
    const chunk = auth.max_body - 8;
    const frame = try a.alloc(u8, auth.max_body);
    var off: usize = 0;
    var shown: usize = 0;
    while (off < bytes.len)
    {
        const len: usize = @min(chunk, bytes.len - off);
        std.mem.writeInt(u64, frame[0..8], off, .little);
        @memcpy(frame[8..][0..len], bytes[off..][0..len]);
        try sendTo(name, .build_part, frame[0 .. 8 + len]);
        off += len;
        const pct = off * 100 / bytes.len;
        if (pct >= shown + 10)
        {
            shown = pct;
            state.lock();
            if (state.find(name)) |n|
            {
                setUpdate(n, "sending the build, {d}%", .{pct});
            }
            state.unlock();
        }
    }
    const Answer = struct { kind: []const u8 = "", id: u32 = 0, ok: bool = false, @"error": ?[]const u8 = null };
    var waited: u32 = 0;
    while (waited < 120)
    {
        const text = waitAnswer(a, name, 1000) catch |err|
        {
            if (err == error.Timeout)
            {
                waited += 1;
                continue;
            }
            // A node can restart before its answer is read; then its next report shows whether it took the build.
            if (err == error.NodeOffline)
            {
                return if (try cameBackOn(name, &std.fmt.bytesToHex(sum, .lower))) null else error.NodeOffline;
            }
            return err;
        };
        const got = std.json.parseFromSliceLeaky(Answer, a, text, .{ .ignore_unknown_fields = true }) catch continue;
        if (!std.mem.eql(u8, got.kind, "build") or got.id != id)
        {
            continue;
        }
        return if (got.ok) null else (got.@"error" orelse "refused");
    }
    return error.NoAnswerIn2Minutes;
}

/// Waits up to a minute for the node to link again, and says whether it now runs the build with `sha_hex`.
fn cameBackOn(name: []const u8, sha_hex: []const u8) !bool
{
    var arena: std.heap.ArenaAllocator = .init(gpa_global);
    defer arena.deinit();
    for (0..120) |_|
    {
        proc.sleepMs(500);
        state.lock();
        defer state.unlock();
        const n = state.find(name) orelse return error.NodeForgotten;
        if (n.conn == null)
        {
            continue;
        }
        const r = parseReport(arena.allocator(), try arena.allocator().dupe(u8, n.report orelse continue)) orelse continue;
        const b = r.build orelse continue;
        if (std.mem.eql(u8, b.sha256, sha_hex))
        {
            return true;
        }
    }
    return false;
}

/// Asks a node for a log and waits up to 5 s for its reply; with no node named, this dashboard's own logs.
fn nodeLogs(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const Ask = struct { node: []const u8 = "", file: []const u8 = "", bytes: usize = 64 << 10 };
    const q = std.json.parseFromSliceLeaky(Ask, a, body, .{ .ignore_unknown_fields = true }) catch return apiError(fd, 400, "Send {\"node\", \"file\"}.");
    if (q.node.len == 0)
    {
        var own: std.ArrayList(u8) = .empty;
        try own.print(a, "{{\"bytes\":{d},\"file\":", .{q.bytes});
        try proc.jsonString(a, &own, if (q.file.len > 0) q.file else "dashboard.log");
        try own.append(a, '}');
        return sendSimple(fd, 200, "application/json", try @import("node_agent.zig").logsJson(a, opts_global.log_dir, @import("node_agent.zig").homeDir(opts_global.settings_path), own.items), "");
    }
    if (!auth.validName(q.node))
    {
        return apiError(fd, 400, "No such node.");
    }
    const id = logs_seq.fetchAdd(1, .monotonic);
    var ask: std.ArrayList(u8) = .empty;
    try ask.print(a, "{{\"id\":{d},\"bytes\":{d},\"file\":", .{ id, q.bytes });
    try proc.jsonString(a, &ask, if (q.file.len > 0) q.file else "agent.log");
    try ask.append(a, '}');
    sendTo(q.node, .logs, ask.items) catch return apiError(fd, 409, "That node is offline.");
    var waited: u32 = 0;
    while (waited < 5000) : (waited += 50)
    {
        proc.sleepMs(50);
        state.lock();
        const n = state.find(q.node) orelse
        {
            state.unlock();
            return apiError(fd, 409, "That node is offline.");
        };
        if (n.logs) |got|
        {
            n.logs = null;
            state.unlock();
            defer gpa_global.free(got);
            const R = struct { id: u32 = 0 };
            const r = std.json.parseFromSliceLeaky(R, a, got, .{ .ignore_unknown_fields = true }) catch R{};
            if (r.id != id)
            {
                continue;
            }
            return sendSimple(fd, 200, "application/json", try a.dupe(u8, got), "");
        }
        state.unlock();
    }
    return apiError(fd, 504, "The node did not answer in 5 s; it may run an older build.");
}

var owners_seq = std.atomic.Value(u32).init(1);

const OwnersReply = struct {
    id: u32 = 0,
    rank: u16 = 0,
    ranks: u16 = 0,
    verified: bool = false,
    owners: []const u8 = "",
    @"error": ?[]const u8 = null,
};

/// When this machine keeps no share record of the model (the operator moved since it was shared),
/// asks the nodes that hold its share which rank holds each expert, and keeps their answer as its `.owners`.
fn fetchOwners(a: std.mem.Allocator, model: []const u8, nodes: []const []const u8, why: *std.ArrayList(u8)) !void
{
    const models = opts_global.models;
    if (!proc.validModelName(model) or proc.modelSize(a, models, model) == null or share_node.readRecord(a, models, model) != null)
    {
        return;
    }
    var holders: std.ArrayList(struct { name: []const u8, rank: usize }) = .empty;
    state.lock();
    for (nodes, 1..) |name, rank|
    {
        const n = state.find(name) orelse continue;
        const r = parseReport(a, n.report orelse continue) orelse continue;
        for (r.shares) |sh|
        {
            if (std.mem.eql(u8, sh.model, model))
            {
                holders.append(a, .{ .name = a.dupe(u8, name) catch continue, .rank = rank }) catch {};
                break;
            }
        }
    }
    state.unlock();
    var agreed: ?[]const u8 = null;
    var first: []const u8 = "";
    for (holders.items) |h|
    {
        const got = askOwners(a, h.name, model) orelse continue;
        if (got.@"error" != null or !got.verified or got.rank != h.rank or got.ranks != nodes.len + 1)
        {
            continue; // The plan explains a share that is not verified or not in this order
        }
        if (agreed) |o|
        {
            if (!std.mem.eql(u8, o, got.owners))
            {
                return refuse(why, "Nodes {s} and {s} disagree on which rank holds each expert of {s}; share it again.", .{ first, h.name, model });
            }
        }
        else
        {
            agreed = got.owners;
            first = h.name;
        }
    }
    const owners = agreed orelse return;
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}.owners", .{ models, model }, 0);
    if (proc.readSmall(a, path)) |current|
    {
        if (std.mem.eql(u8, std.mem.trim(u8, current, " \r\n\t"), owners))
        {
            return;
        }
    }
    if (!plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{path}, 0), path, owners))
    {
        return refuse(why, "Could not write {s}, which the plan needs to know which rank holds each expert.", .{path});
    }
    std.debug.print("dashboard: took the owners of {s}'s share from node {s}, since this machine keeps no record of it\n", .{ model, first });
}

/// Asks one node for its share record's owners and waits up to 5 s; null if it does not answer.
fn askOwners(a: std.mem.Allocator, name: []const u8, model: []const u8) ?OwnersReply
{
    const id = owners_seq.fetchAdd(1, .monotonic);
    var ask: std.ArrayList(u8) = .empty;
    ask.print(a, "{{\"id\":{d},\"model\":", .{id}) catch return null;
    proc.jsonString(a, &ask, model) catch return null;
    ask.append(a, '}') catch return null;
    sendTo(name, .owners, ask.items) catch return null;
    var waited: u32 = 0;
    while (waited < 5000) : (waited += 50)
    {
        proc.sleepMs(50);
        state.lock();
        const n = state.find(name) orelse
        {
            state.unlock();
            return null;
        };
        const got = n.owners;
        n.owners = null;
        state.unlock();
        if (got) |text|
        {
            defer gpa_global.free(text);
            const r = std.json.parseFromSliceLeaky(OwnersReply, a, text, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch continue;
            if (r.id == id)
            {
                return r;
            }
        }
    }
    return null;
}

/// Has this dashboard and every online node forget its peers' remembered ways, so the next moves try every way.
fn refreshPaths(a: std.mem.Allocator, fd: sock.Fd) !void
{
    @import("peerlink.zig").forgetAll();
    var names: std.ArrayList([]const u8) = .empty;
    state.lock();
    for (&state.nodes) |*n|
    {
        if (n.name_len > 0 and n.approved and n.conn != null)
        {
            names.append(a, a.dupe(u8, n.name()) catch continue) catch continue;
        }
    }
    state.unlock();
    var sent: usize = 0;
    for (names.items) |name|
    {
        sendTo(name, .paths, "{}") catch continue;
        sent += 1;
    }
    var t: [16]u8 = undefined;
    std.debug.print("{s} dashboard: told {d} node{s} to forget their peers' remembered ways\n", .{ stamp(&t), sent, if (sent == 1) "" else "s" });
    var buf: [64]u8 = undefined;
    return sendSimple(fd, 200, "application/json", std.fmt.bufPrint(&buf, "{{\"ok\":true,\"nodes\":{d}}}", .{sent}) catch "{}", "");
}

/// What `POST /api/shares/rebalance` asks for: the shared model, and its nodes after (default the same).
const RebalanceRequest = struct {
    model: []const u8,
    nodes: ?[]const []const u8 = null,
    /// Only plan it, and say what it would move.
    dry: bool = false,
    /// False: this machine gives up its experts and only routes.
    experts_here: bool = true,
};

/// A rebalance being planned or run (TASK-57).
const Rebalance = struct {
    arena: std.heap.ArenaAllocator,
    model: []const u8 = "",
    map: share.Map = undefined,
    /// Holder names: rank 0 ("") first, then the share's nodes in rank order, then joining ones.
    holders: [][]const u8 = &.{},
    /// The holders that are nodes after the rebalance, in rank order.
    keep: []u8 = &.{},
    /// Each (layer, expert)'s holder now and after.
    old: []u8 = &.{},
    new: []u8 = &.{},
    items: []rebalance.Item = &.{},
    steps: [][]rebalance.Item = &.{},
    units: []share.Unit = &.{},
    /// Each (layer, expert)'s index in `units`.
    unit_of: []u32 = &.{},
    /// Rank 0 holds the whole model, so it needs nothing and gives anything.
    whole: bool = false,
    /// Rank 0 is to hold no experts.
    routes: bool = false,
    /// Bytes each holder takes in before anything, as a joining node's headers do.
    first: []u64 = &.{},
    cost_now: f64 = -1,
    cost_new: f64 = 0,
    bytes: u64 = 0,
    step: usize = 0,
    busy: bool = true,
    failed: bool = false,
    message: std.ArrayList(u8) = .empty,
    /// Bytes from each source over every step, for the page and the write-up.
    from_peer: u64 = 0,
    from_dashboard: u64 = 0,
    from_hf: u64 = 0,
    bad: u64 = 0,
    /// The map named other nodes than hold the share now, as after a rebalance that was cut off.
    healed: bool = false,
    stage: Stage = .copying,
    start_ns: u64 = 0,
    stage_ns: u64 = 0,
    end_ns: u64 = 0,
    /// This step's bytes copied so far and in all.
    done: u64 = 0,
    total: u64 = 0,
    /// The holders the stage takes part in, and those it still waits on.
    part: [64]bool = @splat(false),
    waiting: [64]bool = @splat(false),
    committed: [64]bool = @splat(false),
    /// The model was loaded at the start, so it loads again at the end.
    reloads: bool = false,

    const Stage = enum { copying, checking, stopping, switching, loading };

    fn setStage(self: *Rebalance, stage: Stage) void
    {
        state.lock();
        defer state.unlock();
        if (self.stage != stage)
        {
            self.stage = stage;
            self.stage_ns = proc.monoNs();
        }
    }

    fn say(self: *Rebalance, comptime fmt: []const u8, args: anytype) void
    {
        state.lock();
        defer state.unlock();
        self.message.clearRetainingCapacity();
        self.message.print(gpa_global, fmt, args) catch {};
        var t: [16]u8 = undefined;
        std.debug.print("{s} dashboard: rebalance: {s}\n", .{ stamp(&t), self.message.items });
    }

    fn holderOf(self: *Rebalance, name: []const u8) ?u8
    {
        for (self.holders, 0..) |h, i|
        {
            if (std.mem.eql(u8, h, name))
            {
                return @intCast(i);
            }
        }
        return null;
    }
};

var rebalance_run: ?*Rebalance = null;

fn startRebalance(a: std.mem.Allocator, fd: sock.Fd, body: []const u8) !void
{
    const req = std.json.parseFromSliceLeaky(RebalanceRequest, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch {
        return apiError(fd, 400, "The rebalance request is malformed.");
    };
    const rb = gpa_global.create(Rebalance) catch return apiError(fd, 500, "Out of memory.");
    rb.* = .{ .arena = .init(gpa_global) };
    var handed = false;
    defer if (!handed)
    {
        rb.arena.deinit();
        gpa_global.destroy(rb);
    };
    var why: std.ArrayList(u8) = .empty;
    // The old owners, from the share's holders when this machine keeps no record of them.
    if (readMap(a, req.model)) |m|
    {
        state.lock();
        const held_by = shareNodes(a, m) catch m.nodes;
        state.unlock();
        fetchOwners(a, req.model, held_by, &why) catch |err|
        {
            return apiError(fd, if (err == error.Refused) 400 else 500, if (err == error.Refused) why.items else "Could not read the share's owners.");
        };
    }
    state.lock();
    defer state.unlock();
    if (rebalance_run) |r|
    {
        if (r.busy)
        {
            return apiError(fd, 409, "A rebalance is already under way.");
        }
    }
    if (share_run) |r|
    {
        if (r.busy)
        {
            return apiError(fd, 409, "A share is being made or checked.");
        }
    }
    if (state.run == .starting or state.run == .stopping or state.pending != null)
    {
        return apiError(fd, 409, "A load or stop is under way.");
    }
    planRebalance(rb, req, &why) catch |err|
    {
        if (err == error.Refused)
        {
            return apiError(fd, 400, why.items);
        }
        var t: [16]u8 = undefined;
        std.debug.print("{s} dashboard: rebalance: planning failed: {t}\n", .{ stamp(&t), err });
        return apiError(fd, 500, "Could not plan the rebalance.");
    };
    var out: std.ArrayList(u8) = .empty;
    try planJson(a, rb, &out);
    if (req.dry)
    {
        return sendSimple(fd, 200, "application/json", out.items, "");
    }
    if (rb.items.len == 0 and sameNodes(rb))
    {
        if (rb.map.routes != rb.routes or rb.healed)
        {
            // Nothing has to move for this to hold, so it is only written down.
            rb.map.routes = rb.routes;
            try saveMap(a, rb.map);
        }
        return apiError(fd, 409, "The placement already matches the use counts and nodes; nothing would move.");
    }
    if (rebalance_run) |old|
    {
        old.arena.deinit();
        old.message.deinit(gpa_global);
        gpa_global.destroy(old);
    }
    rb.start_ns = proc.monoNs();
    rb.stage_ns = rb.start_ns;
    rb.reloads = state.run == .running;
    rebalance_run = rb;
    handed = true;
    const t = std.Thread.spawn(.{}, rebalanceMain, .{rb}) catch {
        rb.busy = false;
        rb.failed = true;
        return apiError(fd, 500, "Could not start the rebalance.");
    };
    t.detach();
    return sendSimple(fd, 202, "application/json", out.items, "");
}

/// The nodes that hold a share, in rank order: the map's, unless one other full set of nodes does.
/// Call with the lock held.
fn shareNodes(a: std.mem.Allocator, m: share.Map) ![]const []const u8
{
    const Held = struct { name: []const u8, rank: usize, ranks: usize };
    var held: std.ArrayList(Held) = .empty;
    for (&state.nodes) |*n|
    {
        if (n.name_len == 0 or !n.approved or n.conn == null or isSelf(n))
        {
            continue;
        }
        const r = reportOf(a, n.name()) orelse continue;
        for (r.shares) |sh|
        {
            if (std.mem.eql(u8, sh.model, m.model) and sh.rank > 0 and std.mem.eql(u8, sh.state, "verified"))
            {
                try held.append(a, .{ .name = try a.dupe(u8, n.name()), .rank = sh.rank, .ranks = sh.ranks });
            }
        }
    }
    var full: ?[]const []const u8 = null;
    for (2..65) |ranks|
    {
        const set = try a.alloc([]const u8, ranks - 1);
        var count: usize = 0;
        var seen: [64]bool = @splat(false);
        for (held.items) |h|
        {
            if (h.ranks == ranks and h.rank < ranks)
            {
                set[h.rank - 1] = h.name;
                seen[h.rank] = true;
                count += 1;
            }
        }
        if (count != ranks - 1 or std.mem.indexOfScalar(bool, seen[1..ranks], false) != null)
        {
            continue;
        }
        if (full != null)
        {
            return m.nodes;
        }
        full = set;
    }
    return full orelse m.nodes;
}

fn sameNames(x: []const []const u8, y: []const []const u8) bool
{
    if (x.len != y.len)
    {
        return false;
    }
    for (x, y) |p, q|
    {
        if (!std.mem.eql(u8, p, q))
        {
            return false;
        }
    }
    return true;
}

/// True if the nodes after are the share's nodes, in the same order.
fn sameNodes(rb: *Rebalance) bool
{
    if (rb.keep.len != rb.map.nodes.len)
    {
        return false;
    }
    for (rb.keep, 1..) |h, r|
    {
        if (h != r)
        {
            return false;
        }
    }
    return true;
}

/// The node `name`'s report, parsed; call with the lock held.
fn reportOf(a: std.mem.Allocator, name: []const u8) ?Report
{
    const n = state.find(name) orelse return null;
    if (n.conn == null)
    {
        return null;
    }
    const text = a.dupe(u8, n.report orelse return null) catch return null;
    return parseReport(a, text);
}

/// Plans a rebalance of a shared model onto `req.nodes`; call with the lock held.
fn planRebalance(rb: *Rebalance, req: RebalanceRequest, why: *std.ArrayList(u8)) !void
{
    const a = rb.arena.allocator();
    const opts = opts_global;
    if (!proc.validModelName(req.model))
    {
        return refuse(why, "That is not a model name.", .{});
    }
    rb.model = try a.dupe(u8, req.model);
    rb.routes = !req.experts_here;
    rb.map = readMap(a, rb.model) orelse return refuse(why, "No map of {s}'s share is kept here. Shares made before TASK-57, or by another dashboard, have none; share it again to rebalance it.", .{rb.model});
    const held_by = try shareNodes(a, rb.map);
    rb.healed = !sameNames(held_by, rb.map.nodes);
    rb.map.nodes = held_by;
    const old_nodes = rb.map.nodes;
    const new_nodes = req.nodes orelse old_nodes;
    if (new_nodes.len == 0 or new_nodes.len > 63)
    {
        return refuse(why, "Choose 1 to 63 nodes.", .{});
    }
    var holders: std.ArrayList([]const u8) = .empty;
    try holders.append(a, "");
    try holders.appendSlice(a, old_nodes);
    for (new_nodes, 0..) |name, i|
    {
        for (new_nodes[0..i]) |seen|
        {
            if (std.mem.eql(u8, seen, name))
            {
                return refuse(why, "Node {s} is listed twice.", .{name});
            }
        }
        const n = state.find(name) orelse return refuse(why, "No node is named {s}.", .{name});
        if (!n.approved or n.conn == null or n.report == null)
        {
            return refuse(why, "Node {s} must be approved and online.", .{name});
        }
        if (isSelf(n))
        {
            return refuse(why, "{s} is this machine, which always takes part; leave it out.", .{name});
        }
        var known = false;
        for (holders.items) |h|
        {
            known = known or std.mem.eql(u8, h, name);
        }
        if (!known)
        {
            try holders.append(a, try a.dupe(u8, name));
        }
    }
    rb.holders = holders.items;
    rb.keep = try a.alloc(u8, new_nodes.len);
    for (new_nodes, rb.keep) |name, *k|
    {
        k.* = rb.holderOf(name).?;
    }
    // The nodes that stay must still hold the share the map says they do.
    for (old_nodes, 1..) |name, r|
    {
        if (std.mem.indexOfScalar(u8, rb.keep, @intCast(r)) == null)
        {
            continue;
        }
        const rep_ = reportOf(a, name) orelse return refuse(why, "Node {s} is offline.", .{name});
        var ok = false;
        for (rep_.shares) |sh|
        {
            ok = ok or (std.mem.eql(u8, sh.model, rb.model) and sh.rank == r and sh.ranks == old_nodes.len + 1 and std.mem.eql(u8, sh.state, "verified"));
        }
        if (!ok)
        {
            return refuse(why, "Node {s} does not hold a verified share of {s} for rank {d} of {d}, as the map says.", .{ name, rb.model, r, old_nodes.len + 1 });
        }
    }
    if (share_node.readRecord(a, opts.models, rb.model)) |rec|
    {
        if (rec.state != .verified or rec.rank != 0 or rec.ranks != old_nodes.len + 1)
        {
            return refuse(why, "This machine's share of {s} is not rank 0 of {d}, verified.", .{ rb.model, old_nodes.len + 1 });
        }
    }
    else
    {
        rb.whole = true;
    }
    const model_path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ opts.models, rb.model }, 0);
    const files = try a.alloc(share_node.PlanFile, rb.map.files.len);
    var size: u64 = 0;
    for (files, rb.map.files) |*f, mfile|
    {
        f.* = .{ .base = mfile.base, .bytes = mfile.entry.bytes, .header = mfile.header, .relay = mfile.base != null };
        size += mfile.entry.bytes;
    }
    var pm: placement.Model = undefined;
    var table_bytes: u64 = 0;
    {
        const file_h = mf.File.open(model_path) catch return refuse(why, "The engine cannot open {s}.", .{rb.model});
        defer file_h.close();
        var st = mf.openModel(gpa_global, model_path, file_h, null) catch return refuse(why, "The engine cannot read {s}.", .{rb.model});
        defer st.deinit(gpa_global);
        rb.units = try share_node.units(a, files, st.model);
        pm = try plannerModel(a, st.model);
        table_bytes = if (st.gguf_header) |h| tables.total(try tables.find(a, h)) else 0;
    }
    const keys = pm.layers * pm.experts;
    rb.unit_of = try a.alloc(u32, keys);
    @memset(rb.unit_of, std.math.maxInt(u32));
    for (rb.units, 0..) |u, i|
    {
        if (u.key & share.file_unit == 0)
        {
            rb.unit_of[u.key] = @intCast(i);
        }
    }
    for (rb.units) |u|
    {
        if (rb.map.hashOf(u.key) == null)
        {
            return refuse(why, "The map of {s} has no hash for unit {d}; share it again.", .{ rb.model, u.key });
        }
    }
    // Holder per key now: the map's ranks are holders 0 to N in order.
    const old_ranks = old_nodes.len + 1;
    const owners_text = proc.readSmall(a, try std.fmt.allocPrint(a, "{s}/{s}.owners", .{ opts.models, rb.model })) orelse "";
    const trimmed = std.mem.trim(u8, owners_text, " \r\n\t");
    rb.old = if (trimmed.len > 0) placement.decodeOwners(a, trimmed, old_ranks) catch return refuse(why, "{s}.owners does not match the share.", .{rb.model}) else try a.alloc(u8, keys);
    if (trimmed.len == 0)
    {
        for (rb.old, 0..) |*o, k|
        {
            o.* = @intCast(share_node.ownerOf(k % pm.experts, pm.experts, old_ranks));
        }
    }
    if (rb.old.len != keys)
    {
        return refuse(why, "{s}.owners does not match the model.", .{rb.model});
    }
    var expert_bytes: u64 = 0;
    for (pm.bytes) |b|
    {
        expert_bytes += b;
    }
    const base: Base = .{ .bytes = size -| expert_bytes, .tables = table_bytes };
    var tables_out = false;
    const gpu_run = build_options.gpu and (opts.gpu orelse true);
    // The machines after, rank 0 first, and what each can give.
    const ranks_after = try a.alloc(u8, new_nodes.len + 1);
    ranks_after[0] = 0;
    @memcpy(ranks_after[1..], rb.keep);
    const rooms = try a.alloc(placement.Room, ranks_after.len);
    for (ranks_after, rooms, 0..) |h, *room, r|
    {
        var mc: Machine = undefined;
        if (r == 0)
        {
            mc = try localMachine(a, opts.models);
            mc.routes = rb.routes;
        }
        else
        {
            const name = rb.holders[h];
            const rep_ = reportOf(a, name).?;
            const n = state.find(name).?;
            mc = .{ .name = name, .mem_available_mb = rep_.mem_available_mb, .gpu = rep_.gpu != null, .tiers = rep_.tiers, .limits = rep_.limits, .rtt_ms = @as(f64, @floatFromInt(n.rtt_us)) / 1000, .tables = tablesOf(rep_, rb.model) };
        }
        if (r == 0)
        {
            const in_ram = base.fits(mc, opts.placement, gpu_run);
            tables_out = !in_ram and mc.tiers.hdd;
            room.* = base.room(mc, opts.placement, gpu_run, in_ram);
        }
        else
        {
            room.* = roomOf(mc, opts.placement, gpu_run, 0, 0);
            for (mc.tables) |t|
            {
                if (tables_out)
                {
                    placing.lessRoom(room, t[1]);
                }
            }
        }
        if (r > 0 or !rb.whole)
        {
            var held: u64 = 0;
            for (rb.old, pm.bytes) |o, b|
            {
                held += if (o == h) b else 0;
            }
            room.disk = @min(room.disk, ((mc.tiers.disk_free_mb -| mc.limits.keep_disk_mb) << 20) + held);
        }
    }
    const current = try a.alloc(u8, keys);
    for (rb.old, current) |h, *cur|
    {
        cur.* = if (std.mem.indexOfScalar(u8, ranks_after, h)) |r| @intCast(r) else std.math.maxInt(u8);
    }
    const use_text = proc.readSmall(a, try std.fmt.allocPrint(a, "{s}/{s}.use", .{ opts.models, rb.model }));
    const use: ?[]const u64 = if (use_text) |t| placement.parseUse(a, t, pm.layers, pm.experts) catch null else null;
    const policy = std.meta.stringToEnum(placement.Policy, opts.placement.policy) orelse .tiered;
    const po: placement.Options = .{ .policy = policy, .latency_weight = opts.placement.latency_weight, .cache_slots = opts.placement.cache_slots, .use = use, .current = current };
    const p = placement.plan(a, pm, rooms, po) catch |err|
    {
        if (err == error.NoRoom)
        {
            return refuse(why, "{s} does not fit on these machines after their limits and the caps.", .{rb.model});
        }
        return err;
    };
    rb.new = try a.alloc(u8, keys);
    for (rb.new, p.owner) |*n, r|
    {
        n.* = ranks_after[r];
    }
    rb.cost_new = placement.expectedCost(pm, rooms, po, p);
    // Today's cost, with today's owners on today's machines, if they are all online.
    now: {
        const now_rooms = try a.alloc(placement.Room, old_ranks);
        for (now_rooms, 0..) |*room, r|
        {
            if (std.mem.indexOfScalar(u8, ranks_after, @intCast(r))) |i|
            {
                room.* = rooms[i];
                room.disk = std.math.maxInt(u64);
                room.routes = false;
                continue;
            }
            const name = rb.holders[r];
            const rep_ = reportOf(a, name) orelse break :now;
            const n = state.find(name).?;
            room.* = roomOf(.{ .name = name, .mem_available_mb = rep_.mem_available_mb, .gpu = rep_.gpu != null, .tiers = rep_.tiers, .limits = rep_.limits, .rtt_ms = @as(f64, @floatFromInt(n.rtt_us)) / 1000 }, opts.placement, gpu_run, 0, 0);
            room.disk = std.math.maxInt(u64);
        }
        const q = placement.plan(a, pm, now_rooms, .{ .policy = policy, .latency_weight = po.latency_weight, .cache_slots = po.cache_slots, .use = use, .owners = rb.old }) catch break :now;
        rb.cost_now = placement.expectedCost(pm, now_rooms, po, q);
    }
    rb.items = try rebalance.diff(a, rb.old, rb.new, pm.bytes);
    // Each holder's free disk, and what a joining node needs first: every header and small file.
    const free = try a.alloc(u64, rb.holders.len);
    rb.first = try a.alloc(u64, rb.holders.len);
    @memset(rb.first, 0);
    var file_bytes: u64 = 0;
    for (rb.units) |u|
    {
        if (u.key & share.file_unit != 0)
        {
            file_bytes += u.bytes();
        }
    }
    for (rb.holders, free, rb.first, 0..) |name, *f, *first, h|
    {
        if (h == 0)
        {
            const t = proc.tiers(a, opts.models);
            f.* = if (rb.whole) rebalance.unlimited else t.disk_free_mb << 20;
            continue;
        }
        const rep_ = reportOf(a, name) orelse
        {
            f.* = 0;
            continue;
        };
        f.* = (rep_.tiers.disk_free_mb -| rep_.limits.keep_disk_mb) << 20;
        if (h > old_nodes.len)
        {
            first.* = file_bytes;
        }
    }
    rb.steps = rebalance.steps(a, rb.items, free, rb.first) catch |err|
    {
        if (err == error.NoRoom)
        {
            return refuse(why, "A node is short of disk even for one unit at a time, after what it keeps free; free some space or raise its limit.", .{});
        }
        return err;
    };
    if (rb.steps.len == 0 and !sameNodes(rb))
    {
        // No expert moves, but the nodes' ranks do, which takes a step.
        rb.steps = try a.alloc([]rebalance.Item, 1);
        rb.steps[0] = &.{};
    }
    rb.bytes = 0;
    for (rb.items) |it|
    {
        rb.bytes += it.bytes;
    }
    for (rb.first) |x|
    {
        rb.bytes += x;
    }
}

/// What a rebalance would do, for the page.
fn planJson(a: std.mem.Allocator, rb: *Rebalance, out: *std.ArrayList(u8)) !void
{
    try out.appendSlice(a, "{\"model\":");
    try proc.jsonString(a, out, rb.model);
    try out.print(a, ",\"units\":{d},\"bytes\":{d},\"steps\":{d},\"cost_now\":{d:.3},\"cost_new\":{d:.3},\"nodes\":[", .{ rb.items.len, rb.bytes, rb.steps.len, rb.cost_now, rb.cost_new });
    for (rb.holders, 0..) |name, h|
    {
        var in: u64 = rb.first[h];
        var gone: u64 = 0;
        for (rb.items) |it|
        {
            in += if (it.to == h) it.bytes else 0;
            gone += if (it.from == h) it.bytes else 0;
        }
        try out.appendSlice(a, if (h == 0) "{\"name\":" else ",{\"name\":");
        try proc.jsonString(a, out, if (h == 0) "this machine" else name);
        try out.print(a, ",\"in\":{d},\"out\":{d},\"after\":{}}}", .{ in, gone, h == 0 or std.mem.indexOfScalar(u8, rb.keep, @intCast(h)) != null });
    }
    try out.appendSlice(a, "]}");
}

/// The rebalance as JSON, for the page; call with the lock held.
fn rebalanceJson(a: std.mem.Allocator, out: *std.ArrayList(u8)) !void
{
    const rb = rebalance_run orelse return out.appendSlice(a, "null");
    try out.appendSlice(a, "{\"model\":");
    try proc.jsonString(a, out, rb.model);
    try out.print(a, ",\"busy\":{},\"failed\":{},\"step\":{d},\"steps\":{d},\"bytes\":{d},\"peer\":{d},\"dashboard\":{d},\"hf\":{d},\"bad\":{d},\"message\":", .{ rb.busy, rb.failed, rb.step, rb.steps.len, rb.bytes, rb.from_peer, rb.from_dashboard, rb.from_hf, rb.bad });
    try proc.jsonString(a, out, rb.message.items);
    const now = if (rb.end_ns > 0) rb.end_ns else proc.monoNs();
    try out.print(a, ",\"stage\":\"{t}\",\"stage_s\":{d},\"took_s\":{d},\"ended_s\":{d},\"done\":{d},\"total\":{d},\"reloads\":{},\"machines\":[", .{
        rb.stage, (now - rb.stage_ns) / std.time.ns_per_s, (now - rb.start_ns) / std.time.ns_per_s, (proc.monoNs() - now) / std.time.ns_per_s, rb.done, rb.total, rb.reloads,
    });
    var first = true;
    for (rb.holders, 0..) |name, h|
    {
        if (h >= rb.part.len or !rb.part[h])
        {
            continue;
        }
        try out.appendSlice(a, if (first) "{\"name\":" else ",{\"name\":");
        first = false;
        try proc.jsonString(a, out, if (h == 0) "this machine" else name);
        try out.print(a, ",\"waiting\":{}}}", .{rb.waiting[h]});
    }
    try out.appendSlice(a, "]}");
}

fn rebalanceMain(rb: *Rebalance) void
{
    rebalanceSteps(rb) catch |err|
    {
        state.lock();
        const last = gpa_global.dupe(u8, rb.message.items) catch "";
        state.unlock();
        defer gpa_global.free(last);
        rb.say("{s}; the rebalance stopped ({t}) and the share is as the last committed step left it", .{ last, err });
        state.lock();
        rb.failed = true;
        state.unlock();
    };
    state.lock();
    state.switching = false;
    rb.busy = false;
    rb.end_ns = proc.monoNs();
    state.unlock();
}

/// A peer source for the ladder (TASK-59): every way to reach node `name`, or false if it serves no peers; call with the lock held.
fn writeSource(a: std.mem.Allocator, out: *std.ArrayList(u8), name: []const u8, first: bool) !bool
{
    const addr = peerAddr(a, name) orelse return false;
    const n = state.find(name) orelse return false;
    try out.appendSlice(a, if (first) "{\"name\":" else ",{\"name\":");
    try proc.jsonString(a, out, name);
    var ib: [16]u8 = undefined;
    try out.print(a, ",\"host\":\"{s}\",\"port\":{d},\"public\":\"{s}\",\"trusted\":{}", .{ addr.host, addr.port, proc.formatIp4(n.addr, &ib), n.trusted });
    if (reportOf(a, name)) |r|
    {
        try writeAddrs(a, out, n, r);
    }
    try out.append(a, '}');
    return true;
}

/// The port the dashboard's peer server listens on, or 0 when it has none.
var dash_peer_port: u16 = 0;

/// The dashboard's address that a node on network `m` reaches it at, or null if none is on it.
fn selfAddrFor(self: netaddr.Net, m: netaddr.Net) ?u32
{
    for (self.ifs) |i|
    {
        if (i.ip == m.gw)
        {
            return i.ip;
        }
    }
    for (self.ifs) |i|
    {
        for (m.ifs) |j|
        {
            if (j.mask != 0 and i.ip & j.mask == j.ip & j.mask and !netaddr.isLoopback(i.ip))
            {
                return i.ip;
            }
        }
    }
    return null;
}

/// A node's network as it reports it, for grouping nodes on one network (TASK-59).
fn netOf(a: std.mem.Allocator, n: *const Node, r: Report) !netaddr.Net
{
    var ifs: std.ArrayList(netaddr.Iface) = .empty;
    for (r.nets) |t|
    {
        if (netaddr.parseNet(t)) |i|
        {
            try ifs.append(a, i);
        }
    }
    // A node seen from loopback is on the dashboard's machine (or behind a local relay), so its address says nothing.
    return .{ .gw = tcp.parseIp4(r.gateway) catch 0, .ifs = ifs.items, .seen = if (netaddr.isLoopback(n.addr)) 0 else n.addr };
}

/// The dashboard machine's own network; it sees itself from its address on the gateway's subnet.
fn selfNet(a: std.mem.Allocator) !netaddr.Net
{
    const ifs = try netaddr.list(a);
    const gw = netaddr.gateway(a);
    var seen: u32 = 0;
    for (ifs) |i|
    {
        if (i.mask != 0 and i.ip & i.mask == gw & i.mask)
        {
            seen = i.ip;
        }
    }
    return .{ .gw = gw, .ifs = ifs, .seen = seen };
}

/// Nodes on rank `r`'s network that serve peers, to fetch from Hugging Face for it (TASK-59).
fn helpersJson(a: std.mem.Allocator, run: *ShareRun, r: u16) ![]const u8
{
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, '[');
    // A gated model needs the dashboard's token, which helpers do not have.
    if (!run.proxy)
    {
        state.lock();
        defer state.unlock();
        const own: []const u8 = if (r == 0) "" else run.nodes[r - 1];
        const mine: ?netaddr.Net = if (r == 0) try selfNet(a) else blk: {
            const n = state.find(own) orelse break :blk null;
            const rep_ = reportOf(a, own) orelse break :blk null;
            break :blk try netOf(a, n, rep_);
        };
        if (mine) |m|
        {
            var k: usize = 0;
            // The dashboard helps too when it serves peers and shares the rank's network.
            const me = try selfNet(a);
            if (r != 0 and dash_peer_port != 0 and netaddr.sameNetwork(me, m))
            {
                if (selfAddrFor(me, m)) |ip|
                {
                    var ib: [16]u8 = undefined;
                    try out.print(a, "{{\"name\":\"dashboard\",\"host\":\"{s}\",\"port\":{d},\"trusted\":true}}", .{ proc.formatIp4(ip, &ib), dash_peer_port });
                    k += 1;
                }
            }
            for (&state.nodes) |*n|
            {
                if (n.name_len == 0 or !n.approved or n.conn == null or std.mem.eql(u8, n.name(), own))
                {
                    continue;
                }
                const rep_ = reportOf(a, n.name()) orelse continue;
                if (!netaddr.sameNetwork(m, try netOf(a, n, rep_)))
                {
                    continue;
                }
                if (try writeSource(a, &out, n.name(), k == 0))
                {
                    k += 1;
                }
            }
        }
    }
    try out.append(a, ']');
    return out.items;
}

/// Where a node's peer server is reached, if it serves; call with the lock held.
fn peerAddr(a: std.mem.Allocator, name: []const u8) ?struct { host: []const u8, port: u16 }
{
    const n = state.find(name) orelse return null;
    const r = reportOf(a, name) orelse return null;
    if (r.peer_port == 0)
    {
        return null;
    }
    var ib: [16]u8 = undefined;
    const host = if (r.advertise) |ip| ip else proc.formatIp4(n.addr, &ib);
    _ = tcp.parseIp4(host) catch return null;
    return .{ .host = a.dupe(u8, host) catch return null, .port = r.peer_port };
}

fn rebalanceSteps(rb: *Rebalance) !void
{
    const holders = try rb.arena.allocator().dupe(u8, rb.old);
    const models = opts_global.models;
    const old_count = rb.map.nodes.len;
    for (rb.steps, 0..) |step, si|
    {
        var arena: std.heap.ArenaAllocator = .init(gpa_global);
        defer arena.deinit();
        const a = arena.allocator();
        state.lock();
        rb.step = si + 1;
        rb.done = 0;
        rb.total = 0;
        rb.part = @splat(false);
        rb.waiting = @splat(false);
        rb.committed = @splat(false);
        state.unlock();
        rb.setStage(.copying);
        var step_bytes: u64 = 0;
        for (step) |it|
        {
            step_bytes += it.bytes;
        }
        rb.say("step {d} of {d}: moving {d} units, {d:.2} GB, while the model keeps serving", .{ si + 1, rb.steps.len, step.len, @as(f64, @floatFromInt(step_bytes)) / 1e9 });
        rebalance.apply(holders, step);
        const ranks = try rebalance.ranksAfter(a, holders, rb.keep);
        const owner = try rebalance.ownersFor(a, holders, ranks);
        const owners_text = try placement.encodeOwners(a, owner);
        // Peers: every node that held units before this step and serves its share.
        var sources: std.ArrayList(u8) = .empty;
        const src_of = try a.alloc(u16, rb.holders.len);
        @memset(src_of, share.no_source);
        var src_json: std.ArrayList(u8) = .empty;
        try src_json.append(a, '[');
        state.lock();
        for (rb.holders, 0..) |name, h|
        {
            // Joining nodes hold nothing until the first step's commit.
            const held_before = si > 0 or h <= old_count;
            if (h == 0 or !held_before)
            {
                continue;
            }
            if (!try writeSource(a, &src_json, name, sources.items.len == 0))
            {
                continue;
            }
            src_of[h] = @intCast(sources.items.len);
            try sources.append(a, @intCast(h));
        }
        state.unlock();
        try src_json.append(a, ']');
        // Commands for every node that is a rank after this step.
        var waiting: std.ArrayList(u8) = .empty;
        for (ranks[1..], 1..) |h, r|
        {
            const name = rb.holders[h];
            const join = si == 0 and h > old_count;
            const units = try stepUnits(a, rb, step, @intCast(h), join, src_of, sources.items);
            for (try share.encodeUnits(a, units, auth.max_body)) |f|
            {
                try sendTo(name, .units, f);
            }
            try sendTo(name, .move, try moveJson(a, rb, @intCast(r), ranks.len, owners_text, si + 1, src_json.items, join));
            try waiting.append(a, @intCast(h));
        }
        var local: ?*move.Move = null;
        defer if (local) |m|
        {
            m.deinit(gpa_global);
        };
        if (!rb.whole)
        {
            const units = try stepUnits(a, rb, step, 0, false, src_of, sources.items);
            const packed_units = try share.encodeUnits(a, units, std.math.maxInt(usize));
            const t = proc.tiers(a, models);
            local = try move.Move.begin(gpa_global, models, node_secret, "dashboard", try moveJson(a, rb, 0, ranks.len, owners_text, si + 1, src_json.items, false), if (packed_units.len > 0) packed_units[0] else "", t.disk_free_mb << 20);
            local.?.token = hf_token;
            const th = try std.Thread.spawn(.{}, move.Move.run, .{local.?});
            th.detach();
        }
        try waitPrepared(rb, waiting.items, ranks.len, si + 1, local);
        try switchStep(rb, a, ranks, owners_text, local);
    }
    rb.say("done: {d} units, {d:.2} GB moved in {d} step{s}: {d:.2} GB from peers, {d:.2} GB from the dashboard, {d:.2} GB from Hugging Face; {d} failed a check and came from another source", .{
        rb.items.len, @as(f64, @floatFromInt(rb.bytes)) / 1e9, rb.steps.len, if (rb.steps.len == 1) "" else "s",
        @as(f64, @floatFromInt(rb.from_peer)) / 1e9, @as(f64, @floatFromInt(rb.from_dashboard)) / 1e9, @as(f64, @floatFromInt(rb.from_hf)) / 1e9, rb.bad,
    });
}

/// The units holder `h` fetches and drops in a step, each fetched one with its hash and first source.
fn stepUnits(a: std.mem.Allocator, rb: *Rebalance, step: []const rebalance.Item, h: u8, join: bool, src_of: []const u16, sources: []const u8) ![]share.Unit
{
    var out: std.ArrayList(share.Unit) = .empty;
    if (join)
    {
        // Headers and small files: every holder has them, so any peer will do.
        const from: u16 = if (sources.len > 0) 0 else share.no_source;
        for (rb.units) |u|
        {
            if (u.key & share.file_unit != 0)
            {
                var cu = u;
                cu.kind = .fetch;
                cu.from = from;
                cu.sha256 = rb.map.hashOf(u.key).?;
                try out.append(a, cu);
            }
        }
    }
    for (step) |it|
    {
        const u = rb.units[rb.unit_of[it.key]];
        if (it.to == h)
        {
            var cu = u;
            cu.kind = .fetch;
            cu.from = src_of[it.from];
            cu.sha256 = rb.map.hashOf(u.key).?;
            try out.append(a, cu);
        }
        else if (it.from == h)
        {
            var cu = u;
            cu.kind = .drop;
            try out.append(a, cu);
        }
    }
    return out.items;
}

fn moveJson(a: std.mem.Allocator, rb: *Rebalance, rank: u16, ranks: usize, owners: []const u8, step: usize, sources: []const u8, join: bool) ![]const u8
{
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"model\":");
    try proc.jsonString(a, &out, rb.model);
    try out.print(a, ",\"rank\":{d},\"ranks\":{d},\"step\":{d},\"owners\":\"{s}\",\"sources\":{s},\"gated\":{},\"join\":{},\"repo\":\"{s}\",\"revision\":\"{s}\",\"paths\":[", .{ rank, ranks, step, owners, sources, hf_token != null, join, rb.map.repo, rb.map.revision });
    for (rb.map.files, 0..) |f, i|
    {
        if (i > 0)
        {
            try out.append(a, ',');
        }
        try proc.jsonString(a, &out, f.path);
    }
    try out.appendSlice(a, "],\"files\":[");
    for (rb.map.files, 0..) |f, i|
    {
        try out.appendSlice(a, if (i == 0) "{\"name\":" else ",{\"name\":");
        try proc.jsonString(a, &out, f.entry.name);
        try out.print(a, ",\"bytes\":{d},\"hash\":\"{f}\"}}", .{ f.entry.bytes, f.entry.hash });
    }
    try out.appendSlice(a, "]}");
    return out.items;
}

/// Waits for every rank of a step to fetch and prepare its share, showing progress.
fn waitPrepared(rb: *Rebalance, waiting: []const u8, ranks: usize, step: usize, local: ?*move.Move) !void
{
    var shown: u64 = std.math.maxInt(u64);
    while (true)
    {
        proc.sleepMs(500);
        var arena: std.heap.ArenaAllocator = .init(gpa_global);
        defer arena.deinit();
        const a = arena.allocator();
        var ready: usize = 0;
        var done: u64 = 0;
        var total: u64 = 0;
        var peer: u64 = 0;
        var dash: u64 = 0;
        var hf: u64 = 0;
        var bad: u64 = 0;
        var part: [64]bool = @splat(false);
        var busy: [64]bool = @splat(false);
        if (local) |m|
        {
            part[0] = true;
            busy[0] = m.getPhase() != .prepared;
            switch (m.getPhase())
            {
                .failed =>
                {
                    rb.say("rank 0's move stopped: {s}", .{m.message_buf[0..m.message_len]});
                    return error.LocalFailed;
                },
                .prepared => ready += 1,
                else => {},
            }
            done += m.done.load(.monotonic);
            total += m.total;
            peer += m.from_peer.load(.monotonic);
            dash += m.from_dashboard.load(.monotonic);
            hf += m.from_hf.load(.monotonic);
            bad += m.bad.load(.monotonic);
        }
        // Every machine must have reported before the bytes add up.
        var known: usize = 0;
        for (waiting) |h|
        {
            const name = rb.holders[h];
            part[h] = true;
            busy[h] = true;
            state.lock();
            const r = reportOf(a, name);
            state.unlock();
            const rep_ = r orelse
            {
                rb.say("node {s} went offline during the move", .{name});
                return error.NodeOffline;
            };
            const j = rep_.move_job orelse continue;
            if (!std.mem.eql(u8, j.model, rb.model) or j.step != step or j.ranks != ranks)
            {
                continue;
            }
            if (std.mem.eql(u8, j.phase, "failed"))
            {
                rb.say("node {s}'s move stopped: {s}", .{ name, j.message });
                return error.NodeFailed;
            }
            busy[h] = !std.mem.eql(u8, j.phase, "prepared");
            known += 1;
            ready += @intFromBool(!busy[h]);
            done += j.done;
            total += j.total;
            peer += j.peer;
            dash += j.dashboard;
            hf += j.hf;
            bad += j.bad;
        }
        state.lock();
        rb.done = done;
        rb.total = if (known == waiting.len) total else 0;
        rb.part = part;
        rb.waiting = busy;
        state.unlock();
        rb.setStage(if (known == waiting.len and done >= total) .checking else .copying);
        if (ready == waiting.len + @intFromBool(local != null))
        {
            state.lock();
            rb.from_peer += peer;
            rb.from_dashboard += dash;
            rb.from_hf += hf;
            rb.bad += bad;
            state.unlock();
            return;
        }
        if (done != shown)
        {
            shown = done;
            rb.say("step {d} of {d}: {d:.2} of {d:.2} GB checked; {d:.2} GB from peers, {d:.2} GB from the dashboard, {d:.2} GB from Hugging Face; {d} failed a check", .{
                step, rb.steps.len, @as(f64, @floatFromInt(done)) / 1e9, @as(f64, @floatFromInt(total)) / 1e9,
                @as(f64, @floatFromInt(peer)) / 1e9, @as(f64, @floatFromInt(dash)) / 1e9, @as(f64, @floatFromInt(hf)) / 1e9, bad,
            });
        }
    }
}

/// Stops the model, commits every rank's new share, and loads the model again on it.
fn switchStep(rb: *Rebalance, a: std.mem.Allocator, ranks: []const u8, owners_text: []const u8, local: ?*move.Move) !void
{
    state.lock();
    const was_running = state.run == .running;
    const last = if (state.last_load) |l| try a.dupe(u8, l) else null;
    state.switching = true;
    state.unlock();
    // Requests stop waiting whether the switch works or fails.
    defer
    {
        state.lock();
        state.switching = false;
        state.unlock();
    }
    rb.say("every machine has its experts; switching to the new split", .{});
    if (was_running)
    {
        rb.setStage(.stopping);
        drainV1();
        state.lock();
        state.stop_requested = state.run == .running;
        state.unlock();
        var waited: u32 = 0;
        while (waited < 120_000) : (waited += 100)
        {
            proc.sleepMs(100);
            state.lock();
            const stopped = state.plan == null and state.run != .stopping and !state.stop_requested;
            state.unlock();
            if (stopped)
            {
                break;
            }
        }
    }
    const dir = try std.fmt.allocPrintSentinel(a, "{s}/shares", .{opts_global.log_dir}, 0);
    plat.makeDir(dir);
    const names = try a.alloc([]const u8, ranks.len - 1);
    for (ranks[1..], names) |h, *n|
    {
        n.* = rb.holders[h];
        try sendTo(n.*, .commit, "{}");
    }
    if (local) |m|
    {
        m.commit() catch |err|
        {
            rb.say("rank 0 could not commit its share: {t}", .{err});
            return err;
        };
    }
    try waitCommitted(rb, dir, ranks[1..], ranks.len);
    const kept = try rb.arena.allocator().alloc([]const u8, names.len);
    for (kept, names) |*k, n|
    {
        k.* = try rb.arena.allocator().dupe(u8, n);
    }
    rb.map.nodes = kept;
    rb.map.routes = rb.routes and rb.step == rb.steps.len;
    try saveMap(a, rb.map);
    const owners_path = try std.fmt.allocPrintSentinel(a, "{s}/{s}.owners", .{ opts_global.models, rb.model }, 0);
    _ = plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{owners_path}, 0), owners_path, owners_text);
    if (was_running and last != null)
    {
        try reload(rb, a, last.?, names);
    }
}

/// Waits for every node to put its new share in place: it answers, or its report says so.
fn waitCommitted(rb: *Rebalance, dir: []const u8, nodes: []const u8, ranks: usize) !void
{
    rb.setStage(.switching);
    const start = proc.monoNs();
    while (true)
    {
        var arena: std.heap.ArenaAllocator = .init(gpa_global);
        defer arena.deinit();
        const a = arena.allocator();
        var left: std.ArrayList(u8) = .empty;
        for (nodes) |h|
        {
            const name = rb.holders[h];
            state.lock();
            var ans: ?[]const u8 = null;
            var committed = rb.committed[h];
            const n = state.find(name) orelse
            {
                state.unlock();
                return error.NodeForgotten;
            };
            if (n.answer) |got|
            {
                ans = a.dupe(u8, got) catch null;
                gpa_global.free(got);
                n.answer = null;
            }
            // An answer can be lost with its link, but the report is sent again.
            if (reportOf(a, name)) |r|
            {
                if (r.move_job) |j|
                {
                    committed = committed or (std.mem.eql(u8, j.model, rb.model) and j.step == rb.step and j.ranks == ranks and std.mem.eql(u8, j.phase, "committed"));
                }
            }
            state.unlock();
            if (ans) |text|
            {
                const A = struct { kind: []const u8 = "", record: ?[]const u8 = null, @"error": ?[]const u8 = null };
                const got = std.json.parseFromSliceLeaky(A, a, text, .{ .ignore_unknown_fields = true }) catch return error.BadAnswer;
                if (got.@"error") |why|
                {
                    rb.say("{s} could not switch to its new share: {s}", .{ name, why });
                    return error.NodeFailed;
                }
                committed = committed or std.mem.eql(u8, got.kind, "commit");
                if (got.record) |rec|
                {
                    plat.writeFile(try std.fmt.allocPrintSentinel(a, "{s}/{s}.{s}.share", .{ dir, rb.model, name }, 0), rec) catch {};
                }
            }
            state.lock();
            rb.part[h] = true;
            rb.committed[h] = committed;
            rb.waiting[h] = !committed;
            state.unlock();
            if (!committed)
            {
                try left.print(a, "{s}{s}", .{ if (left.items.len > 0) ", " else "", name });
            }
        }
        if (left.items.len == 0)
        {
            return;
        }
        if (proc.monoNs() - start > 10 * 60 * std.time.ns_per_s)
        {
            rb.say("no answer from {s} after 10 minutes", .{left.items});
            return error.Timeout;
        }
        proc.sleepMs(200);
    }
}

/// Loads the model again with the last load's settings, on the nodes after the step.
fn reload(rb: *Rebalance, a: std.mem.Allocator, last: []const u8, names: []const []const u8) !void
{
    var req = try std.json.parseFromSliceLeaky(LoadRequest, a, last, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    if (!std.mem.eql(u8, req.model, rb.model))
    {
        return;
    }
    req.nodes = names;
    req.experts_here = null;
    const plan = try gpa_global.create(Plan);
    plan.* = .{ .arena = .init(gpa_global), .model = "", .nodes = &.{}, .starts = &.{}, .router_argv = &.{}, .settings = "" };
    var why: std.ArrayList(u8) = .empty;
    // The nodes report their new shares within a few seconds of the commit.
    var tries: usize = 0;
    while (true) : (tries += 1)
    {
        state.lock();
        defer state.unlock();
        if (buildPlan(plan, req, &why))
        {
            state.pending = plan;
            state.run = .starting;
            state.since_ns = proc.monoNs();
            state.say("loading {s} again on the rebalanced share", .{plan.model});
            break;
        }
        else |err|
        {
            if ((err != error.Refused and err != error.Unbalanced) or tries >= 40)
            {
                plan.arena.deinit();
                gpa_global.destroy(plan);
                rb.say("the new placement could not be loaded: {s}", .{if (err == error.Refused or err == error.Unbalanced) why.items else @errorName(err)});
                return error.ReloadFailed;
            }
            _ = plan.arena.reset(.free_all);
        }
        state.unlock();
        proc.sleepMs(500);
        state.lock();
    }
    rb.say("loading {s} again on the new split", .{rb.model});
    rb.setStage(.loading);
    var waited: u32 = 0;
    while (waited < 30 * 60 * 1000) : (waited += 200)
    {
        proc.sleepMs(200);
        state.lock();
        const run = state.run;
        const pending = state.pending != null;
        state.unlock();
        if (!pending and run == .running)
        {
            return;
        }
        if (!pending and run == .failed)
        {
            rb.say("the model did not load on the new placement; see the run panel", .{});
            return error.ReloadFailed;
        }
    }
    return error.Timeout;
}
