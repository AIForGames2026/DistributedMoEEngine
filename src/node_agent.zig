//! The node agent behind `tfswarm node` (TASK-25). Linux and Windows (TASK-43).
//!
//!   tfswarm node --dashboard IP[:PORT] (--secret-file F | --passphrase-file F) --models DIR
//!              [--engine PATH] [--name NAME] [--log-dir DIR] [--advertise IP]
//!              [--keep-vram MB] [--keep-ram MB] [--keep-disk MB] [--no-hdd] [--no-stream] [--peer-port P]
//!              [--view-port P]
//!   tfswarm node --settings FILE [options]
//!
//! With `--passphrase-file` the node links with the cluster passphrase and gets the node
//! secret from the dashboard once approved; such nodes are trusted.
//!
//! It serves a read only view of the cluster, its logs and chat on 127.0.0.1 (47330 by
//! default). When the operator hands it the operator role, it runs the dashboard itself.
//!
//! The `--keep` options and `--no-hdd`/`--no-stream` are the node's own limits on what the
//! dashboard's planner may give its experts (TASK-56).
//!
//! Other nodes fetch pieces of this node's verified shares on the peer port (47320 by
//! default), over a link signed with the node secret (TASK-57).
//!
//! With `--settings` (TASK-44, as the Windows tray launcher starts it) the
//! options come from that file's "node" part, and the secret and logs sit beside it.
//!
//! Runs on each machine that may hold experts. It links to the operator
//! dashboard (port 47310 by default), proves it holds the shared node secret and
//! checks that the dashboard does too, then reports what the machine has: its
//! memory, GPU, RDMA devices, and the models in DIR. The dashboard lists it as
//! pending until an operator approves it. On the dashboard's command it starts
//! one expert rank of the engine (`expert` or `rdma-expert`) and stops it again.
//! Commands name a model file and a few numbers, never a path or a command line,
//! and the agent builds the engine's arguments itself. If the link drops, the
//! rank is stopped, since the router it served belongs to the dashboard.
const std = @import("std");
const c = std.c;
const auth = @import("auth.zig");
const proc = @import("proc.zig");
const tcp = @import("transport/tcp.zig");
const indexer = @import("indexer.zig");
const share_node = @import("share_node.zig");
const tables = @import("tables.zig");
const plat = @import("plat.zig");
const placement = @import("placement.zig");
const move = @import("move.zig");
const share = @import("share.zig");
const mf = @import("model_file.zig");
const sock = @import("sock.zig");
const udp = @import("udp.zig");
const peerlink = @import("peerlink.zig");
const netaddr = @import("netaddr.zig");
const node_view = @import("node_view.zig");
const selfbuild = @import("selfbuild.zig");

pub const default_port: u16 = 47310;

const Options = struct {
    host: []const u8 = "",
    port: u16 = default_port,
    secret_file: []const u8 = "node.secret",
    /// Link with the cluster passphrase instead; the node secret then arrives once an operator approves.
    passphrase_file: ?[]const u8 = null,
    settings_path: ?[]const u8 = null,
    models: []const u8 = "",
    engine: []const u8 = "/proc/self/exe",
    name: ?[]const u8 = null,
    log_dir: []const u8 = "node-logs",
    /// The address the router dials for this node's rank over TCP; default the one the dashboard sees.
    advertise: ?[]const u8 = null,
    limits: Limits = .{},
    /// Where other nodes fetch pieces of this node's shares (TASK-57); 0 serves none.
    peer_port: u16 = move.default_peer_port,
    /// This node's own view of the cluster, on loopback; 0 serves none.
    view_port: u16 = node_view.default_port,
    /// Test options (TASK-59): rungs of the peer ladder to skip, and received UDP packets to drop.
    blocked: u8 = 0,
    udp_drop_ppm: u32 = 0,
};

/// What a node keeps for itself (TASK-56): memory and disk the planner leaves free, and storage it may not stream from.
pub const Limits = struct {
    keep_vram_mb: u64 = 0,
    keep_ram_mb: u64 = 0,
    keep_disk_mb: u64 = 0,
    no_hdd: bool = false,
    no_stream: bool = false,
};

/// What the dashboard asks a node to run.
pub const Start = struct {
    rank: u16,
    ranks: u16,
    model: []const u8,
    transport: []const u8 = "tcp",
    port: u16,
    dev: ?[]const u8 = null,
    gpu: bool = false,
    max_step: ?u32 = null,
    slots: ?u16 = null,
    cache: ?u32 = null,
    /// The dashboard's plan, `tfplace 1` (TASK-56): which experts this rank holds, and in which tier.
    placement: ?[]const u8 = null,
    /// Parts of the n-gram tables this rank sends rows of, from its disk if `tables_disk`.
    tables: []const [2]u64 = &.{},
    tables_disk: bool = false,
    /// False on a trusted node: the rank skips the CRC pass over what it loads.
    verify: bool = true,
    /// Which load this start belongs to, so a refusal is told apart from an older one.
    seq: u32 = 0,
};

/// The last start command refused, for the report: its load's number and why.
var refused_seq: u32 = 0;
var refused_why: []const u8 = "";

const Rank = struct {
    start: Start,
    child: proc.Child,
    listening: bool = false,
};

/// The link's sending side, shared with the threads that answer share commands.
const Out = struct {
    link: *auth.Link,
    mutex: plat.Mutex = .{},

    fn send(self: *Out, kind: auth.Kind, body: []const u8) !void
    {
        self.mutex.acquire();
        defer self.mutex.release();
        try self.link.send(kind, body);
    }
};

/// The model share this node is fetching, checking or sealing (TASK-55); it outlives a link.
var job: ?*share_node.Job = null;
/// Set while a thread works on the job, which must not be replaced meanwhile.
var job_busy: std.atomic.Value(bool) = .init(false);
var out_global: ?*Out = null;
var out_mutex: plat.Mutex = .{};
/// The rebalance this node is part of (TASK-57); it outlives a link, like the share job.
var move_job: ?*move.Move = null;
var move_busy: std.atomic.Value(bool) = .init(false);
/// Units the dashboard sent ahead of a seal or a move.
var units_in: std.ArrayList(u8) = .empty;
/// The agent's arguments, to start it again on a new build.
var agent_args: []const []const u8 = &.{};
/// A build the dashboard is sending, until its last bytes arrive.
var incoming: ?struct { id: u32, size: usize, sha: [32]u8, bytes: std.ArrayList(u8) } = null;

const usage =
    \\usage: tfswarm node --dashboard IP[:PORT] --models DIR [--secret-file F | --passphrase-file F] [--engine PATH] [--name NAME] [--log-dir DIR] [--advertise IP]
    \\                    [--keep-vram MB] [--keep-ram MB] [--keep-disk MB] [--no-hdd] [--no-stream] [--peer-port P] [--view-port P]
    \\                    [--block-rungs udp,tcp,reverse,punch,tailscale] [--udp-drop PPM] [--helper-corrupt] [--peers-only]
    \\       tfswarm node --settings FILE [options]
    \\
;

pub fn main(gpa: std.mem.Allocator, args: []const []const u8) !void
{
    var opts: Options = .{};
    agent_args = try std.mem.concat(gpa, []const u8, &.{ &.{"node"}, args });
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
        // Flags without a value.
        if (std.mem.eql(u8, args[i], "--helper-corrupt"))
        {
            move.helper_corrupt = true;
            i -= 1;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--peers-only"))
        {
            move.peers_only = true;
            i -= 1;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--no-hdd") or std.mem.eql(u8, args[i], "--no-stream"))
        {
            if (args[i][5] == 'h')
            {
                opts.limits.no_hdd = true;
            }
            else
            {
                opts.limits.no_stream = true;
            }
            i -= 1;
            continue;
        }
        if (i + 1 >= args.len)
        {
            std.debug.print(usage, .{});
            std.process.exit(2);
        }
        const v = args[i + 1];
        if (std.mem.eql(u8, args[i], "--dashboard"))
        {
            if (std.mem.indexOfScalar(u8, v, ':')) |colon|
            {
                opts.host = v[0..colon];
                opts.port = try std.fmt.parseInt(u16, v[colon + 1 ..], 10);
            }
            else
            {
                opts.host = v;
            }
        }
        else if (std.mem.eql(u8, args[i], "--secret-file"))
        {
            opts.secret_file = v;
        }
        else if (std.mem.eql(u8, args[i], "--passphrase-file"))
        {
            opts.passphrase_file = v;
        }
        else if (std.mem.eql(u8, args[i], "--view-port"))
        {
            opts.view_port = std.fmt.parseInt(u16, v, 10) catch {
                std.debug.print("node: --view-port takes a port number, or 0 for none\n", .{});
                std.process.exit(2);
            };
        }
        else if (std.mem.eql(u8, args[i], "--models"))
        {
            opts.models = v;
        }
        else if (std.mem.eql(u8, args[i], "--engine"))
        {
            opts.engine = v;
        }
        else if (std.mem.eql(u8, args[i], "--name"))
        {
            opts.name = v;
        }
        else if (std.mem.eql(u8, args[i], "--log-dir"))
        {
            opts.log_dir = v;
        }
        else if (std.mem.eql(u8, args[i], "--advertise"))
        {
            _ = tcp.parseIp4(v) catch {
                std.debug.print("node: --advertise takes an IPv4 address\n", .{});
                std.process.exit(2);
            };
            opts.advertise = v;
        }
        else if (std.mem.eql(u8, args[i], "--keep-vram") or std.mem.eql(u8, args[i], "--keep-ram") or std.mem.eql(u8, args[i], "--keep-disk"))
        {
            const mb = std.fmt.parseInt(u64, v, 10) catch {
                std.debug.print("node: {s} takes megabytes\n", .{args[i]});
                std.process.exit(2);
            };
            const which = args[i]["--keep-".len..];
            if (std.mem.eql(u8, which, "vram"))
            {
                opts.limits.keep_vram_mb = mb;
            }
            else if (std.mem.eql(u8, which, "ram"))
            {
                opts.limits.keep_ram_mb = mb;
            }
            else
            {
                opts.limits.keep_disk_mb = mb;
            }
        }
        else if (std.mem.eql(u8, args[i], "--peer-port"))
        {
            opts.peer_port = std.fmt.parseInt(u16, v, 10) catch {
                std.debug.print("node: --peer-port takes a port number, or 0 for none\n", .{});
                std.process.exit(2);
            };
        }
        else if (std.mem.eql(u8, args[i], "--block-rungs"))
        {
            opts.blocked = peerlink.parseBlocked(v) catch {
                std.debug.print("node: --block-rungs takes a list of udp, tcp, reverse, punch, tailscale\n", .{});
                std.process.exit(2);
            };
        }
        else if (std.mem.eql(u8, args[i], "--udp-drop"))
        {
            opts.udp_drop_ppm = std.fmt.parseInt(u32, v, 10) catch {
                std.debug.print("node: --udp-drop takes parts per million\n", .{});
                std.process.exit(2);
            };
        }
        else if (std.mem.eql(u8, args[i], "--settings"))
        {
            // Already read, before the other options.
        }
        else
        {
            std.debug.print("node: unknown option {s}\n" ++ usage, .{args[i]});
            std.process.exit(2);
        }
    }
    if (opts.host.len == 0 or opts.models.len == 0)
    {
        std.debug.print(usage, .{});
        std.process.exit(2);
    }
    var host_buf: [64]u8 = undefined;
    const name = opts.name orelse proc.hostName(&host_buf);
    if (!auth.validName(name))
    {
        std.debug.print("node: '{s}' is not a usable name (letters, digits, '.', '-', '_'); give --name\n", .{name});
        std.process.exit(2);
    }
    // With a passphrase the node secret comes from the dashboard and is kept in memory only.
    const pass: ?[]u8 = if (opts.passphrase_file) |f| (try auth.loadPassphrase(gpa, f)) orelse {
        std.debug.print("node: there is no passphrase in {s}\n", .{f});
        std.process.exit(2);
    } else null;
    const secret: []const u8 = if (pass == null) try auth.loadSecret(gpa, opts.secret_file, "node secret") else "";
    // The engine path is resolved once, so the agent keeps starting the same binary.
    var engine_buf: [4096]u8 = undefined;
    const engine_z = try gpa.dupeSentinel(u8, opts.engine, 0);
    defer gpa.free(engine_z);
    const engine = @import("plat.zig").selfExe(engine_z, &engine_buf) orelse {
        std.debug.print("node: cannot find the engine at {s}\n", .{opts.engine});
        std.process.exit(2);
    };
    const log_z = try gpa.dupeSentinel(u8, opts.log_dir, 0);
    defer gpa.free(log_z);
    @import("plat.zig").makeDir(log_z);
    // The agent's own output also goes to agent.log, which the dashboard and this node's view can show.
    const agent_log = try std.fmt.allocPrintSentinel(gpa, "{s}/agent.log", .{opts.log_dir}, 0);
    if (!plat.teeStderr(agent_log))
    {
        std.debug.print("node: cannot copy this agent's output to {s}\n", .{agent_log});
    }
    selfbuild.init(gpa);
    std.debug.print("node: {s}, build {s}, engine {s}, models in {s}, dashboard {s}:{d}\n", .{ name, selfbuild.version, engine, opts.models, opts.host, opts.port });
    if (opts.view_port != 0)
    {
        if (node_view.start(.{
            .name = name,
            .version = selfbuild.version,
            .models = opts.models,
            .log_dir = opts.log_dir,
            .settings_file = opts.settings_path,
            .peer_port = opts.peer_port,
            .keep_vram_mb = opts.limits.keep_vram_mb,
            .keep_ram_mb = opts.limits.keep_ram_mb,
            .keep_disk_mb = opts.limits.keep_disk_mb,
            .no_hdd = opts.limits.no_hdd,
            .no_stream = opts.limits.no_stream,
        }, engine, opts.view_port))
        {
            std.debug.print("node: this node's page is at http://127.0.0.1:{d}/\n", .{opts.view_port});
        }
        else
        {
            std.debug.print("node: cannot serve this node's page on port {d}; it may be in use\n", .{opts.view_port});
        }
    }
    try indexer.start(opts.models);
    peerlink.my_name = name;
    peerlink.my_port = opts.peer_port;
    // Each peer's best way and speed, so the next move starts there.
    peerlink.memory_path = try std.fmt.allocPrint(gpa, "{s}/peer-paths", .{opts.log_dir});
    peerlink.blocked = opts.blocked;
    peerlink.meet = sendMeet;
    peerlink.serve_fd = move.serveFd;
    if (pass == null)
    {
        try startPeers(opts, secret);
    }
    else
    {
        std.debug.print("node: linking with the cluster passphrase; peers are served once the dashboard sends the node secret\n", .{});
    }

    dash_host = opts.host;
    dash_port = opts.port;
    // A handoff may have moved the operator since this agent was started with its address.
    const moved_path = try std.fmt.allocPrint(gpa, "{s}/operator.moved", .{opts.log_dir});
    if (opts.settings_path == null)
    {
        if (proc.readSmall(gpa, moved_path)) |text|
        {
            if (@import("settings.zig").hostPort(std.mem.trim(u8, text, " \r\n"), default_port)) |hp|
            {
                dash_host = hp.host;
                dash_port = hp.port;
                std.debug.print("node: the operator moved to {s}:{d} at a handoff (from {s})\n", .{ dash_host, dash_port, moved_path });
            }
        }
    }
    op_dir = try operatorDir(gpa, opts, name);
    var rank: ?Rank = null;
    while (true)
    {
        superviseOperator(gpa, opts, engine);
        session(gpa, opts, name, pass, engine, &rank) catch |err| {
            if (err == error.Moved)
            {
                saveMoved(gpa, opts, moved_path);
            }
            std.debug.print("node: link to the dashboard ended: {t}\n", .{err});
        };
        if (rank) |r|
        {
            std.debug.print("node: stopping rank {d}, since its dashboard is gone\n", .{r.start.rank});
            dropRank(gpa, &rank);
        }
        proc.sleepMs(2000);
    }
}

/// Serves this node's share pieces to peers, over links signed with the node secret.
fn startPeers(opts: Options, secret: []const u8) !void
{
    peerlink.my_secret = secret;
    if (opts.peer_port != 0)
    {
        // UDP on the same port number as the TCP peer server, the ladder's first rung (TASK-59).
        if (udp.Endpoint.open(opts.peer_port, secret)) |ep|
        {
            ep.accept = move.acceptUdp;
            ep.drop_ppm = opts.udp_drop_ppm;
            try ep.start();
            peerlink.endpoint = ep;
        }
        else |err|
        {
            std.debug.print("node: no UDP on port {d} ({t}); peers link over TCP\n", .{ opts.peer_port, err });
        }
        if (sock.listenTcpShared(0, opts.peer_port, 16, true)) |lfd|
        {
            const t = try std.Thread.spawn(.{}, move.servePeers, .{ lfd, opts.models, secret });
            t.detach();
            std.debug.print("node: serving share pieces to peers on port {d}\n", .{opts.peer_port});
        }
        else |err|
        {
            std.debug.print("node: cannot listen for peers on port {d} ({t}); other nodes fetch this node's pieces elsewhere\n", .{ opts.peer_port, err });
        }
    }
}

/// The dashboard this agent links to; a handoff moves it.
var dash_host: []const u8 = "";
var dash_port: u16 = default_port;
/// Where this node keeps the operator's files if it becomes the operator; `settings.json` there says it is.
var op_dir: []const u8 = "";
var op_child: ?proc.Child = null;
/// Share records a handoff sends before its bundle, by file name.
var handoff_files: std.StringArrayHashMapUnmanaged(std.ArrayList(u8)) = .empty;

fn operatorDir(gpa: std.mem.Allocator, opts: Options, name: []const u8) ![]const u8
{
    if (opts.settings_path) |sp|
    {
        return @import("settings.zig").beside(gpa, sp, "operator");
    }
    // Beside the node secret or passphrase, which on Windows is inside the profile, as the operator's secrets must be.
    // Named for the node, since agents on one machine may share a secret file.
    const anchor = opts.passphrase_file orelse opts.secret_file;
    return std.fmt.allocPrint(gpa, "{s}{c}operator-{s}", .{ std.fs.path.dirname(anchor) orelse ".", std.fs.path.sep, name });
}

/// Starts this node's operator dashboard if a handoff made it the operator, and again if it ended.
fn superviseOperator(gpa: std.mem.Allocator, opts: Options, engine: []const u8) void
{
    if (op_child) |*ch|
    {
        if (ch.alive())
        {
            return;
        }
        std.debug.print("node: the operator dashboard on this machine exited with {d}\n", .{ch.exit orelse 0});
        ch.deinit(gpa);
        op_child = null;
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const settings_path = std.fmt.allocPrint(a, "{s}{c}settings.json", .{ op_dir, std.fs.path.sep }) catch return;
    const s = @import("settings.zig").load(a, settings_path) orelse return;
    // A dashboard that handed the operator role on leaves these saying node.
    if (!std.mem.eql(u8, s.role, "dashboard"))
    {
        node_view.setOperator(0);
        return;
    }
    var argv: std.ArrayList([]const u8) = .empty;
    argv.appendSlice(a, &.{ engine, "dashboard", "--settings", settings_path, "--engine", engine }) catch return;
    const reload = std.fmt.allocPrint(a, "{s}{c}reload.json", .{ op_dir, std.fs.path.sep }) catch return;
    if (plat.regularFileBytes(reload) != null)
    {
        argv.appendSlice(a, &.{ "--reload", reload }) catch return;
    }
    const log = std.fmt.allocPrint(a, "{s}{c}dashboard.out", .{ op_dir, std.fs.path.sep }) catch return;
    op_child = proc.Child.spawn(gpa, argv.items, log) catch |err|
    {
        std.debug.print("node: could not start the operator dashboard: {t}\n", .{err});
        return;
    };
    node_view.setOperator(s.dashboard.port);
    std.debug.print("node: this machine is the operator: dashboard pid {d}, page on port {d}, nodes link on port {d}\n", .{ op_child.?.pid, s.dashboard.port, s.dashboard.node_port });
    _ = opts;
}

/// Remembers the operator's new address, in the settings or beside the logs.
fn saveMoved(gpa: std.mem.Allocator, opts: Options, moved_path: []const u8) void
{
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const target = std.fmt.allocPrint(a, "{s}:{d}", .{ dash_host, dash_port }) catch return;
    if (opts.settings_path) |sp|
    {
        const settings = @import("settings.zig");
        var sf = settings.load(a, sp) orelse return;
        sf.node.dashboard = target;
        settings.save(a, sp, sf) catch {};
        return;
    }
    const tmp = std.fmt.allocPrintSentinel(a, "{s}.tmp", .{moved_path}, 0) catch return;
    const dst = a.dupeSentinel(u8, moved_path, 0) catch return;
    _ = plat.replaceFile(tmp, dst, target);
}

/// One chunk of a handoff: a share record's bytes, or the bundle, after which this node becomes the operator.
fn onHandoff(gpa: std.mem.Allocator, opts: Options, out: *Out, plain: []const u8) !void
{
    const dashboard = @import("dashboard.zig");
    if (plain.len > 10 and plain[0] == dashboard.handoff_file)
    {
        const n = plain[1];
        if (plain.len < 2 + n + 8)
        {
            return error.BadHandoff;
        }
        const file = plain[2..][0..n];
        if (!std.mem.endsWith(u8, file, ".map") or std.mem.indexOfAny(u8, file, "/\\:") != null or std.mem.startsWith(u8, file, "."))
        {
            return error.BadHandoff;
        }
        const off = std.mem.readInt(u64, plain[2 + n ..][0..8], .little);
        const gop = try handoff_files.getOrPut(gpa, file);
        if (!gop.found_existing)
        {
            gop.key_ptr.* = try gpa.dupe(u8, file);
            gop.value_ptr.* = .empty;
        }
        if (off != gop.value_ptr.items.len)
        {
            return error.BadHandoff;
        }
        try gop.value_ptr.appendSlice(gpa, plain[2 + n + 8 ..]);
        return;
    }
    if (plain.len < 2 or plain[0] != dashboard.handoff_bundle)
    {
        return error.BadHandoff;
    }
    becomeOperator(gpa, opts, plain[1..]) catch |err|
    {
        var buf: [200]u8 = undefined;
        try out.send(.answer, std.fmt.bufPrint(&buf, "{{\"ok\":false,\"error\":\"{t}\"}}", .{err}) catch "{}");
        return err;
    };
    try out.send(.answer, "{\"ok\":true}");
}

fn becomeOperator(gpa: std.mem.Allocator, opts: Options, json: []const u8) !void
{
    const dashboard = @import("dashboard.zig");
    const settings = @import("settings.zig");
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const b = try std.json.parseFromSliceLeaky(dashboard.Bundle, a, json, .{ .ignore_unknown_fields = true });
    plat.makeDir(try a.dupeSentinel(u8, op_dir, 0));
    const sp = try std.fmt.allocPrint(a, "{s}{c}settings.json", .{ op_dir, std.fs.path.sep });
    try auth.saveSecret(a, try settings.beside(a, sp, "dashboard.token"), b.token);
    try auth.saveSecret(a, try settings.beside(a, sp, "node.secret"), b.secret);
    if (b.api_key) |k|
    {
        try auth.saveSecret(a, try settings.beside(a, sp, "api.key"), k);
    }
    if (b.passphrase) |p|
    {
        try auth.savePassphrase(a, try settings.beside(a, sp, "cluster.passphrase"), p);
    }
    if (b.hf_token) |t|
    {
        auth.saveSecret(a, try settings.beside(a, sp, "hf.token"), t) catch {};
    }
    const nodes = try a.dupeSentinel(u8, try settings.beside(a, sp, "dashboard.nodes"), 0);
    if (!plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{nodes}, 0), nodes, b.nodes))
    {
        return error.WriteFailed;
    }
    const logs = try settings.beside(a, sp, "dashboard-logs");
    plat.makeDir(try a.dupeSentinel(u8, logs, 0));
    const shares = try std.fmt.allocPrint(a, "{s}{c}shares", .{ logs, std.fs.path.sep });
    plat.makeDir(try a.dupeSentinel(u8, shares, 0));
    for (handoff_files.keys(), handoff_files.values()) |file, *text|
    {
        const dst = try std.fmt.allocPrintSentinel(a, "{s}{c}{s}", .{ shares, std.fs.path.sep, file }, 0);
        if (!plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{dst}, 0), dst, text.items))
        {
            return error.WriteFailed;
        }
        text.deinit(gpa);
        gpa.free(file);
    }
    handoff_files.clearRetainingCapacity();
    const reload = try std.fmt.allocPrintSentinel(a, "{s}{c}reload.json", .{ op_dir, std.fs.path.sep }, 0);
    _ = plat.replaceFile(try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{reload}, 0), reload, b.reload orelse "{}");
    // The operator serves this node's models, with the old operator's settings.
    var d = b.settings;
    d.models = opts.models;
    try settings.save(a, sp, .{ .role = "dashboard", .dashboard = d });
    std.debug.print("node: this node is the operator now; its files are in {s}\n", .{op_dir});
    dash_host = "127.0.0.1";
    dash_port = d.node_port;
}
fn applySettings(gpa: std.mem.Allocator, opts: *Options, path: []const u8) !void
{
    const settings = @import("settings.zig");
    const s = settings.load(gpa, path) orelse {
        std.debug.print("node: cannot read the settings in {s}\n", .{path});
        std.process.exit(2);
    };
    const n = s.node;
    opts.settings_path = path;
    if (settings.hostPort(n.dashboard, default_port)) |hp|
    {
        opts.host = hp.host;
        opts.port = hp.port;
    }
    opts.models = n.models;
    opts.name = if (n.name.len > 0) n.name else null;
    opts.advertise = if (n.advertise.len > 0) n.advertise else null;
    opts.limits = .{ .keep_vram_mb = n.keep_vram_mb, .keep_ram_mb = n.keep_ram_mb, .keep_disk_mb = n.keep_disk_mb, .no_hdd = n.no_hdd, .no_stream = n.no_stream };
    opts.peer_port = n.peer_port;
    opts.view_port = n.view_port;
    opts.secret_file = try settings.beside(gpa, path, "node.secret");
    opts.log_dir = try settings.beside(gpa, path, "node-logs");
    // Without a node secret beside the settings, a cluster passphrase there links the node instead.
    const pass_file = try settings.beside(gpa, path, "cluster.passphrase");
    if (plat.regularFileBytes(opts.secret_file) == null and plat.regularFileBytes(pass_file) != null)
    {
        opts.passphrase_file = pass_file;
    }
}

/// One link to the dashboard, until it fails.
fn session(gpa: std.mem.Allocator, opts: Options, name: []const u8, pass: ?[]const u8, engine: []const u8, rank: *?Rank) !void
{
    const fd = tcp.connect(dash_host, dash_port, 1) catch return error.DashboardUnreachable;
    defer tcp.closeSocket(fd);
    var link = try auth.Link.init(gpa, fd, true);
    defer link.deinit(gpa);
    const shaken = if (pass) |p| auth.handshakeNodePassphrase(&link, p, name) else auth.handshakeNode(&link, peerlink.my_secret, name);
    shaken catch |err| {
        if (err == error.DashboardNotTrusted)
        {
            std.debug.print("node: the dashboard at {s}:{d} could not prove it holds the {s}; not linking\n", .{ dash_host, dash_port, if (pass == null) "node secret" else "same passphrase" });
            proc.sleepMs(3000);
        }
        return err;
    };
    std.debug.print("node: linked to the dashboard as {s}\n", .{name});
    node_view.setLinked(true);
    defer node_view.setLinked(false);
    var out: Out = .{ .link = &link };
    out_mutex.acquire();
    out_global = &out;
    out_mutex.release();
    defer
    {
        out_mutex.acquire();
        out_global = null;
        out_mutex.release();
    }
    var last_report: u64 = 0;
    var changed = true;
    while (true)
    {
        if (rank.*) |*r|
        {
            if (!r.listening and r.child.logHas(gpa, "listening on port"))
            {
                r.listening = true;
                changed = true;
            }
            const was = r.child.exit;
            if (!r.child.alive() and was == null)
            {
                std.debug.print("node: rank {d} exited with {d}\n", .{ r.start.rank, r.child.exit.? });
                changed = true;
            }
        }
        const now = proc.monoNs();
        if (changed or now - last_report > 2 * std.time.ns_per_s)
        {
            // Tells the dashboard where this node's UDP packets come from, and keeps a NAT's mapping open.
            if (peerlink.endpoint) |ep|
            {
                const ip = tcp.parseIp4(dash_host) catch 0;
                if (ip != 0)
                {
                    ep.askWhere(.{ .ip = ip, .port = dash_port }, name);
                }
            }
            try sendReport(gpa, &out, opts, name, engine, rank.*);
            last_report = now;
            changed = false;
        }
        const busy = (job != null and job.?.getPhase() != .verified) or move_busy.load(.acquire);
        const f = (try link.recv(if (busy) 50 else 250)) orelse continue;
        switch (f.kind)
        {
            .start =>
            {
                var arena: std.heap.ArenaAllocator = .init(gpa);
                defer arena.deinit();
                refused_seq = 0;
                startRank(gpa, arena.allocator(), opts, engine, f.body, rank) catch |err| {
                    std.debug.print("node: refused a start command: {t}\n", .{err});
                    const Seq = struct { seq: u32 = 0 };
                    refused_seq = (std.json.parseFromSliceLeaky(Seq, arena.allocator(), f.body, .{ .ignore_unknown_fields = true }) catch Seq{}).seq;
                    refused_why = @errorName(err);
                };
                changed = true;
            },
            .stop =>
            {
                if (rank.*) |r|
                {
                    std.debug.print("node: stopping rank {d}\n", .{r.start.rank});
                    dropRank(gpa, rank);
                }
                changed = true;
            },
            .refuse =>
            {
                std.debug.print("node: the dashboard closed the link: {s}\n", .{f.body[0..@min(f.body.len, 200)]});
                return error.Refused;
            },
            .piece, .answer =>
            {
                // Bytes the dashboard sends for a move's `want`, or a share's pieces.
                if (move_job != null and move_busy.load(.acquire))
                {
                    if (f.kind == .answer)
                    {
                        move_job.?.wantDone(f.body);
                    }
                    else
                    {
                        move_job.?.putWanted(f.body) catch |err|
                        {
                            std.debug.print("node: a piece for the move did not fit what was asked: {t}\n", .{err});
                        };
                    }
                    continue;
                }
                if (f.kind == .answer)
                {
                    continue;
                }
                onShare(gpa, opts, &out, f.kind, f.body) catch |err|
                {
                    std.debug.print("node: share command failed: {t}\n", .{err});
                };
            },
            .units =>
            {
                try units_in.appendSlice(gpa, f.body);
            },
            .paths =>
            {
                peerlink.forgetAll();
                std.debug.print("node: forgot every peer's remembered way; the next moves try every way\n", .{});
            },
            .meet =>
            {
                peerlink.onMeet(f.body);
            },
            .handoff =>
            {
                const plain = link.open(gpa, .handoff, f.body) catch return error.BadHandoff;
                defer gpa.free(plain);
                const last = plain.len > 0 and plain[0] == @import("dashboard.zig").handoff_bundle;
                onHandoff(gpa, opts, &out, plain) catch |err|
                {
                    std.debug.print("node: the handoff failed: {t}\n", .{err});
                    continue;
                };
                if (last)
                {
                    // The old operator ends soon; the next link goes to the dashboard this machine now runs.
                    return error.Moved;
                }
            },
            .moved =>
            {
                const M = struct { host: []const u8, port: u16 };
                var arena: std.heap.ArenaAllocator = .init(gpa);
                defer arena.deinit();
                const m = std.json.parseFromSliceLeaky(M, arena.allocator(), f.body, .{ .ignore_unknown_fields = true }) catch continue;
                _ = tcp.parseIp4(m.host) catch continue;
                // Kept for the rest of the run, since other threads may hold the old one.
                dash_host = try gpa.dupe(u8, m.host);
                dash_port = m.port;
                node_view.setOperator(0);
                std.debug.print("node: the operator moved to {s}:{d}; linking there\n", .{ dash_host, dash_port });
                return error.Moved;
            },
            .view =>
            {
                const plain = link.open(gpa, .view, f.body) catch continue;
                defer gpa.free(plain);
                node_view.setView(dash_host, plain);
            },
            .secret =>
            {
                const got = link.open(gpa, .secret, f.body) catch return error.BadSecret;
                if (peerlink.my_secret.len == 0)
                {
                    std.debug.print("node: approved; the dashboard sent the node secret (kept in memory)\n", .{});
                    try startPeers(opts, got);
                }
                else
                {
                    gpa.free(got);
                }
            },
            .logs =>
            {
                var arena: std.heap.ArenaAllocator = .init(gpa);
                defer arena.deinit();
                const reply = logsJson(arena.allocator(), opts.log_dir, homeDir(opts.settings_path), f.body) catch "{\"error\":\"could not read the logs\"}";
                try out.send(.logs, reply);
            },
            .owners =>
            {
                var arena: std.heap.ArenaAllocator = .init(gpa);
                defer arena.deinit();
                const reply = ownersJson(arena.allocator(), opts.models, f.body) catch "{\"error\":\"could not read the share record\"}";
                try out.send(.owners, reply);
            },
            .build, .build_part =>
            {
                const busy_why: ?[]const u8 = if (rank.* != null) "StopTheModelFirst" else if ((job != null and job.?.getPhase() != .verified) or move_busy.load(.acquire)) "ShareOrMoveUnderWay" else null;
                if (try onBuild(gpa, &out, f.kind, f.body, busy_why))
                {
                    std.debug.print("node: the dashboard sent a new build; starting again on it\n", .{});
                    selfbuild.restart(gpa, agent_args);
                }
            },
            .move, .commit =>
            {
                onMove(gpa, opts, name, peerlink.my_secret, f.kind, f.body) catch |err|
                {
                    std.debug.print("node: move command failed: {t}\n", .{err});
                    var buf: [160]u8 = undefined;
                    out.send(.answer, std.fmt.bufPrint(&buf, "{{\"kind\":\"{t}\",\"error\":\"{t}\"}}", .{ f.kind, err }) catch "{}") catch {};
                };
                changed = true;
            },
            .share, .hash, .recheck, .seal =>
            {
                onShare(gpa, opts, &out, f.kind, f.body) catch |err|
                {
                    std.debug.print("node: share command failed: {t}\n", .{err});
                    var buf: [160]u8 = undefined;
                    out.send(.answer, std.fmt.bufPrint(&buf, "{{\"error\":\"{t}\"}}", .{err}) catch "{}") catch {};
                };
                changed = changed or f.kind != .piece;
            },
            else => return error.UnexpectedFrame,
        }
    }
}

/// A build's header or bytes; true once a whole build checked out and is in place of this program's file.
fn onBuild(gpa: std.mem.Allocator, out: *Out, kind: auth.Kind, body: []const u8, busy_why: ?[]const u8) !bool
{
    if (kind == .build)
    {
        const H = struct { id: u32 = 0, size: usize = 0, sha256: []const u8 = "" };
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const h = std.json.parseFromSliceLeaky(H, arena.allocator(), body, .{ .ignore_unknown_fields = true }) catch H{};
        if (incoming) |*old|
        {
            old.bytes.deinit(gpa);
            incoming = null;
        }
        var sha: [32]u8 = undefined;
        const why: ?[]const u8 = busy_why orelse if (h.size == 0 or h.size > selfbuild.max_bytes) "BadSize" else if (h.sha256.len != 64) "BadDigest" else null;
        if (why == null)
        {
            _ = std.fmt.hexToBytes(&sha, h.sha256) catch return answerBuild(out, h.id, "BadDigest");
        }
        if (why) |w|
        {
            std.debug.print("node: refused a new build: {s}\n", .{w});
            return answerBuild(out, h.id, w);
        }
        var bytes: std.ArrayList(u8) = .empty;
        try bytes.ensureTotalCapacity(gpa, h.size);
        incoming = .{ .id = h.id, .size = h.size, .sha = sha, .bytes = bytes };
        std.debug.print("node: receiving a new build, {d} bytes\n", .{h.size});
        return false;
    }
    if (incoming == null)
    {
        return false;
    }
    const in = &incoming.?;
    if (body.len < 8 or std.mem.readInt(u64, body[0..8], .little) != in.bytes.items.len or in.bytes.items.len + body.len - 8 > in.size)
    {
        const id = in.id;
        in.bytes.deinit(gpa);
        incoming = null;
        return answerBuild(out, id, "BytesOutOfOrder");
    }
    in.bytes.appendSliceAssumeCapacity(body[8..]);
    if (in.bytes.items.len < in.size)
    {
        return false;
    }
    const got = incoming.?;
    incoming = null;
    var bytes = got.bytes;
    defer bytes.deinit(gpa);
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes.items, &sum, .{});
    if (!std.mem.eql(u8, &sum, &got.sha))
    {
        return answerBuild(out, got.id, "DigestMismatch");
    }
    if (busy_why) |w|
    {
        return answerBuild(out, got.id, w);
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    selfbuild.install(arena.allocator(), bytes.items) catch |err|
    {
        std.debug.print("node: could not put the new build in place: {t}\n", .{err});
        return answerBuild(out, got.id, @errorName(err));
    };
    _ = try answerBuild(out, got.id, null);
    return true;
}

fn answerBuild(out: *Out, id: u32, why: ?[]const u8) !bool
{
    var buf: [160]u8 = undefined;
    const text = if (why) |w| std.fmt.bufPrint(&buf, "{{\"kind\":\"build\",\"id\":{d},\"error\":\"{s}\"}}", .{ id, w }) catch "{}" else std.fmt.bufPrint(&buf, "{{\"kind\":\"build\",\"id\":{d},\"ok\":true}}", .{id}) catch "{}";
    try out.send(.answer, text);
    return false;
}

/// The most of one log a reply carries, so it fits in one frame with the file list.
pub const log_tail_max: usize = 192 << 10;

/// The log folder's files and the tail of the one asked for, as JSON (`{"file":NAME,"bytes":N}` asks).
/// The tray launcher's and the service's logs, which sit in the settings folder rather than the log folder.
pub const home_logs = [_][]const u8{ "service.log", "launcher.log", "setup.log" };

/// The settings folder, where `home_logs` are; null without a settings file.
pub fn homeDir(settings_path: ?[]const u8) ?[]const u8
{
    return std.fs.path.dirname(settings_path orelse return null);
}

pub fn logsJson(a: std.mem.Allocator, dir: []const u8, home: ?[]const u8, ask: []const u8) ![]const u8
{
    const Ask = struct { id: u32 = 0, file: []const u8 = "agent.log", bytes: usize = 64 << 10 };
    const q = std.json.parseFromSliceLeaky(Ask, a, ask, .{ .ignore_unknown_fields = true }) catch Ask{};
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "{{\"id\":{d},\"files\":[", .{q.id});
    var found: ?[]const u8 = null;
    var first = true;
    var names: std.ArrayList(struct { name: []const u8, path: []const u8 }) = .empty;
    for (try proc.fileNames(a, dir)) |n|
    {
        if (std.mem.endsWith(u8, n, ".log") or std.mem.endsWith(u8, n, ".txt"))
        {
            try names.append(a, .{ .name = n, .path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, n }) });
        }
    }
    if (home) |h|
    {
        for (home_logs) |n|
        {
            try names.append(a, .{ .name = n, .path = try std.fmt.allocPrint(a, "{s}/{s}", .{ h, n }) });
        }
    }
    for (names.items) |f|
    {
        const size = plat.regularFileBytes(f.path) orelse continue;
        try out.appendSlice(a, if (first) "{\"name\":" else ",{\"name\":");
        try proc.jsonString(a, &out, f.name);
        try out.print(a, ",\"bytes\":{d}}}", .{size});
        first = false;
        if (found == null and std.mem.eql(u8, f.name, q.file))
        {
            found = f.path;
        }
    }
    try out.appendSlice(a, "],\"file\":");
    try proc.jsonString(a, &out, q.file);
    // Only a file the listing shows is read, so a request cannot reach outside the log folder.
    const text = if (found) |path| try proc.tail(a, path, @min(q.bytes, log_tail_max)) else "";
    try out.appendSlice(a, ",\"text\":");
    try proc.jsonString(a, &out, text);
    try out.append(a, '}');
    return out.items;
}

/// Checks a start command and starts the rank, replacing any running one.
fn startRank(gpa: std.mem.Allocator, a: std.mem.Allocator, opts: Options, engine: []const u8, body: []const u8, rank: *?Rank) !void
{
    const s = try std.json.parseFromSliceLeaky(Start, a, body, .{});
    const rdma = std.mem.eql(u8, s.transport, "rdma");
    if (!rdma and !std.mem.eql(u8, s.transport, "tcp"))
    {
        return error.BadTransport;
    }
    if (s.ranks < 2 or s.ranks > 64 or s.rank < 1 or s.rank >= s.ranks or s.port < 1024)
    {
        return error.BadRank;
    }
    if (proc.modelSize(a, opts.models, s.model) == null)
    {
        return error.NoSuchModel;
    }
    if (s.dev) |d|
    {
        if (!proc.validDevice(d))
        {
            return error.BadDevice;
        }
    }
    if (s.max_step) |m|
    {
        if (m == 0 or m > 65536)
        {
            return error.BadMaxStep;
        }
    }
    try checkShare(a, opts.models, s.model, s.rank, s.ranks, s.placement);
    if (share_node.readRecord(a, opts.models, s.model)) |rec|
    {
        for (s.tables) |t|
        {
            if (!tables.holds(rec.tables, t))
            {
                return error.TablesOutsideShare;
            }
        }
    }
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ engine, if (rdma) "rdma-expert" else "expert", try std.fmt.allocPrint(a, "{s}/{s}", .{ opts.models, s.model }) });
    try argv.appendSlice(a, &.{ "--port", try std.fmt.allocPrint(a, "{d}", .{s.port}), "--rank", try std.fmt.allocPrint(a, "{d}", .{s.rank}), "--ranks", try std.fmt.allocPrint(a, "{d}", .{s.ranks}) });
    if (s.dev) |d|
    {
        try argv.appendSlice(a, &.{ "--dev", d });
    }
    if (s.gpu)
    {
        try argv.append(a, "--gpu");
    }
    if (!s.verify)
    {
        try argv.append(a, "--no-verify");
    }
    if (s.max_step) |m|
    {
        try argv.appendSlice(a, &.{ "--max-step", try std.fmt.allocPrint(a, "{d}", .{m}) });
    }
    if (s.slots) |n|
    {
        try argv.appendSlice(a, &.{ "--slots", try std.fmt.allocPrint(a, "{d}", .{n}) });
    }
    if (s.cache) |n|
    {
        if (n > 0)
        {
            try argv.appendSlice(a, &.{ "--cache", try std.fmt.allocPrint(a, "{d}", .{n}) });
        }
    }
    for (s.tables) |t|
    {
        try argv.appendSlice(a, &.{ "--table-part", try std.fmt.allocPrint(a, "{d}:{d}:{d}", .{ s.rank, t[0], t[1] }) });
    }
    if (s.tables_disk)
    {
        try argv.appendSlice(a, &.{ "--tables", "disk" });
    }
    if (s.placement) |text|
    {
        const ranks = placement.Placement.ranksOf(text) catch return error.BadPlacement;
        if (ranks != s.ranks)
        {
            return error.BadPlacement;
        }
        plat.makeDir(try a.dupeSentinel(u8, opts.log_dir, 0));
        const path = try std.fmt.allocPrintSentinel(a, "{s}/placement-rank{d}.txt", .{ opts.log_dir, s.rank }, 0);
        const tmp = try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{path}, 0);
        if (!plat.replaceFile(tmp, path, text))
        {
            return error.WriteFailed;
        }
        try argv.appendSlice(a, &.{ "--placement", path });
    }
    dropRank(gpa, rank);
    const log_path = try std.fmt.allocPrint(a, "{s}/rank{d}.log", .{ opts.log_dir, s.rank });
    var child = try proc.Child.spawn(gpa, argv.items, log_path);
    errdefer child.deinit(gpa);
    // The command's strings live in the arena, so keep copies for the report.
    var kept = s;
    kept.model = try gpa.dupe(u8, s.model);
    kept.transport = if (rdma) "rdma" else "tcp";
    kept.dev = null;
    kept.placement = null;
    kept.tables = &.{};
    rank.* = .{ .start = kept, .child = child };
    std.debug.print("node: started rank {d} of {d} ({s} over {s}, port {d}) as pid {d}, log {s}\n", .{ s.rank, s.ranks, s.model, kept.transport, s.port, child.pid, log_path });
}

/// The owners in this node's share record of a model, for the dashboard to plan with.
fn ownersJson(a: std.mem.Allocator, models: []const u8, body: []const u8) ![]const u8
{
    const Ask = struct { id: u32 = 0, model: []const u8 = "" };
    const q = try std.json.parseFromSliceLeaky(Ask, a, body, .{ .ignore_unknown_fields = true });
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "{{\"id\":{d}", .{q.id});
    const rec = if (proc.validModelName(q.model)) share_node.readRecord(a, models, q.model) else null;
    if (rec) |r|
    {
        try out.print(a, ",\"rank\":{d},\"ranks\":{d},\"verified\":{},\"owners\":", .{ r.rank, r.ranks, r.state == .verified });
        try proc.jsonString(a, &out, r.owners);
    }
    else
    {
        try out.appendSlice(a, ",\"error\":\"no share of that model here\"");
    }
    try out.append(a, '}');
    return out.items;
}

/// Refuses a placement that gives this rank experts its share of the model does not hold.
fn checkShare(a: std.mem.Allocator, models: []const u8, model: []const u8, rank: u16, ranks: u16, text: ?[]const u8) !void
{
    const rec = share_node.readRecord(a, models, model) orelse return;
    if (rec.rank != rank or rec.ranks != ranks)
    {
        std.debug.print("node: this node holds rank {d} of {d}'s share of {s}, not rank {d} of {d}\n", .{ rec.rank, rec.ranks, model, rank, ranks });
        return error.WrongShareRank;
    }
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, model }, 0);
    const file = mf.File.open(path) catch return;
    defer file.close();
    var st = mf.openModel(a, path, file, null) catch return;
    defer st.deinit(a);
    const layers = st.model.layers;
    const experts = st.model.experts;
    const owners = if (rec.owners.len > 0) placement.decodeOwners(a, rec.owners, ranks) catch return else blk: {
        const even = try a.alloc(u8, layers * experts);
        for (even, 0..) |*o, k|
        {
            o.* = @intCast(share_node.ownerOf(k % experts, experts, ranks));
        }
        break :blk even;
    };
    if (owners.len != layers * experts)
    {
        return;
    }
    // Without a placement the engine splits each layer's experts evenly.
    const placed = if (text) |t| (placement.Placement.parse(a, t, layers, experts, ranks) catch return error.BadPlacement).owner else (try placement.Placement.even(a, ranks, layers, experts, try st.model.sizes(a))).owner;
    // Dense layers have no experts, so only keys with expert weights count.
    const has = try a.alloc(bool, layers * experts);
    @memset(has, false);
    for (st.model.weights) |w|
    {
        has[w.layer * experts + w.expert] = true;
    }
    var missing: usize = 0;
    for (placed, owners, has) |p, held, real|
    {
        if (real and p == rank and held != rank)
        {
            missing += 1;
        }
    }
    if (missing > 0)
    {
        std.debug.print("node: the dashboard placed {d} experts of {s} on this rank that its share does not hold; the dashboard needs this share's owners\n", .{ missing, model });
        return error.PlacementOutsideShare;
    }
}

fn dropRank(gpa: std.mem.Allocator, rank: *?Rank) void
{
    if (rank.*) |*r|
    {
        r.child.stop(5000);
        r.child.deinit(gpa);
        gpa.free(r.start.model);
        rank.* = null;
    }
}

/// One share command; slow work runs on its own thread, which answers when done.
fn onShare(gpa: std.mem.Allocator, opts: Options, out: *Out, kind: auth.Kind, body: []const u8) !void
{
    _ = out;
    if (kind == .share)
    {
        if (job_busy.load(.acquire))
        {
            return error.ShareBusy;
        }
        if (job) |old|
        {
            old.deinit(gpa);
            job = null;
        }
        const j = try share_node.Job.begin(gpa, opts.models, body);
        j.secret = peerlink.my_secret;
        j.name = peerlink.my_name;
        job = j;
        j.say("rank {d} of {d}, {d:.2} GB to fetch from {s}", .{ j.rec.rank, j.rec.ranks, @as(f64, @floatFromInt(j.total)) / 1e9, if (std.mem.eql(u8, j.source, "hf")) "Hugging Face" else "the dashboard" });
        if (std.mem.eql(u8, j.source, "hf"))
        {
            try runThread(fetchThread, .{j});
        }
        return;
    }
    const j = job orelse return error.NoShare;
    switch (kind)
    {
        .piece => try j.putPiece(body),
        .hash =>
        {
            const copy = try std.heap.smp_allocator.dupe(u8, body);
            errdefer std.heap.smp_allocator.free(copy);
            try runThread(hashThread, .{ j, copy });
        },
        .recheck =>
        {
            if (job_busy.load(.acquire))
            {
                return error.ShareBusy;
            }
            const R = struct { source: []const u8 };
            var arena: std.heap.ArenaAllocator = .init(gpa);
            defer arena.deinit();
            const r = try std.json.parseFromSliceLeaky(R, arena.allocator(), body, .{ .ignore_unknown_fields = true });
            try j.startCheck();
            if (std.mem.eql(u8, r.source, "hf"))
            {
                try runThread(checkThread, .{j});
            }
            else
            {
                j.say("checking every piece against the dashboard's copy", .{});
            }
        },
        .seal =>
        {
            const asked = try std.heap.smp_allocator.dupe(u8, units_in.items);
            units_in.clearRetainingCapacity();
            errdefer std.heap.smp_allocator.free(asked);
            try runThread(sealThread, .{ j, asked });
        },
        else => return error.UnexpectedFrame,
    }
}

/// A move or its commit (TASK-57); the work runs on its own thread, which answers when done.
fn onMove(gpa: std.mem.Allocator, opts: Options, name: []const u8, secret: []const u8, kind: auth.Kind, body: []const u8) !void
{
    if (move_busy.load(.acquire))
    {
        return error.MoveBusy;
    }
    if (kind == .move)
    {
        defer units_in.clearRetainingCapacity();
        if (job_busy.load(.acquire))
        {
            return error.ShareBusy;
        }
        if (move_job) |old|
        {
            old.deinit(gpa);
            move_job = null;
        }
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const t = proc.tiers(arena.allocator(), opts.models);
        const room = (t.disk_free_mb -| opts.limits.keep_disk_mb) << 20;
        const m = try move.Move.begin(gpa, opts.models, secret, name, body, units_in.items, room);
        m.want = sendWant;
        move_job = m;
        // A share job held for this model would read the old record; the move replaces it.
        if (job) |j|
        {
            if (std.mem.eql(u8, j.rec.model, m.rec.model))
            {
                j.deinit(gpa);
                job = null;
            }
        }
        move_busy.store(true, .release);
        const th = std.Thread.spawn(.{}, moveThread, .{m}) catch |err|
        {
            move_busy.store(false, .release);
            return err;
        };
        th.detach();
        return;
    }
    const m = move_job orelse return error.NoMove;
    move_busy.store(true, .release);
    const th = std.Thread.spawn(.{}, commitThread, .{m}) catch |err|
    {
        move_busy.store(false, .release);
        return err;
    };
    th.detach();
}

fn sendWant(body: []const u8) anyerror!void
{
    out_mutex.acquire();
    defer out_mutex.release();
    const o = out_global orelse return error.NoLink;
    try o.send(.want, body);
}

fn sendMeet(body: []const u8) anyerror!void
{
    out_mutex.acquire();
    defer out_mutex.release();
    const o = out_global orelse return error.NoLink;
    try o.send(.meet, body);
}

fn moveThread(m: *move.Move) void
{
    defer move_busy.store(false, .release);
    m.run();
}

fn commitThread(m: *move.Move) void
{
    defer move_busy.store(false, .release);
    var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    m.commit() catch |err|
    {
        m.say("the commit failed: {t}", .{err});
        return answer(std.fmt.allocPrint(a, "{{\"kind\":\"commit\",\"error\":\"{t}\"}}", .{err}) catch "{}");
    };
    answerRecord(a, "commit", m.rec);
}

/// Answers that a share is in place, with its record when that fits a frame.
fn answerRecord(a: std.mem.Allocator, kind: []const u8, rec: share.Record) void
{
    answer(recordJson(a, kind, rec) catch "{}");
}

fn recordJson(a: std.mem.Allocator, kind: []const u8, rec: share.Record) ![]const u8
{
    var w: std.Io.Writer.Allocating = .init(a);
    try rec.write(&w.writer);
    var o: std.ArrayList(u8) = .empty;
    try o.print(a, "{{\"kind\":\"{s}\",\"record\":", .{kind});
    try proc.jsonString(a, &o, w.written());
    try o.append(a, '}');
    if (o.items.len > auth.max_body)
    {
        return std.fmt.allocPrint(a, "{{\"kind\":\"{s}\"}}", .{kind});
    }
    return o.items;
}

test "a share's answer always fits a frame" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var files = [_]share.FileEntry{.{ .name = "x.gguf", .bytes = 1 << 40, .hash = .{ .sha256 = @splat(0) } }};
    const pieces = try a.alloc(share.Piece, 5000);
    for (pieces, 0..) |*p, i|
    {
        p.* = .{ .file = 0, .offset = i * 1000, .len = 10, .sha256 = @splat(1) };
    }
    var rec: share.Record = .{ .model = "x.gguf", .repo = "a/b", .revision = "c", .rank = 1, .ranks = 2, .files = &files, .pieces = pieces, .state = .verified };
    try std.testing.expectEqualStrings("{\"kind\":\"commit\"}", try recordJson(a, "commit", rec));
    rec.pieces = pieces[0..10];
    try std.testing.expect(std.mem.indexOf(u8, try recordJson(a, "commit", rec), "tfshare 1") != null);
}

fn runThread(comptime f: anytype, args: anytype) !void
{
    if (job_busy.swap(true, .acq_rel))
    {
        return error.ShareBusy;
    }
    errdefer job_busy.store(false, .release);
    const t = try std.Thread.spawn(.{}, f, args);
    t.detach();
}

fn sendUnits(body: []const u8) void
{
    out_mutex.acquire();
    defer out_mutex.release();
    if (out_global) |o|
    {
        o.send(.units, body) catch {};
    }
}

fn answer(body: []const u8) void
{
    out_mutex.acquire();
    defer out_mutex.release();
    if (out_global) |o|
    {
        o.send(.answer, body) catch |err|
        {
            std.debug.print("node: an answer to the dashboard was not sent: {t}\n", .{err});
        };
    }
}

fn fetchThread(j: *share_node.Job) void
{
    defer job_busy.store(false, .release);
    j.fetchHf();
}

fn checkThread(j: *share_node.Job) void
{
    defer job_busy.store(false, .release);
    j.checkHf();
}

fn hashThread(j: *share_node.Job, body: []u8) void
{
    defer job_busy.store(false, .release);
    defer std.heap.smp_allocator.free(body);
    var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const H = struct { file: u32, state: []const u8, ranges: []const [2]u64 };
    var text: [@import("share.zig").state_text_max]u8 = undefined;
    const h = std.json.parseFromSliceLeaky(H, a, body, .{ .ignore_unknown_fields = true }) catch return answer("{\"error\":\"BadHash\"}");
    const got = j.hashRanges(h.file, h.state, h.ranges, &text) catch |err|
    {
        return answer(std.fmt.allocPrint(a, "{{\"error\":\"{t}\"}}", .{err}) catch "{}");
    };
    answer(std.fmt.allocPrint(a, "{{\"kind\":\"hash\",\"file\":{d},\"state\":\"{s}\"}}", .{ h.file, got }) catch "{}");
}

fn sealThread(j: *share_node.Job, asked_bytes: []u8) void
{
    defer job_busy.store(false, .release);
    defer std.heap.smp_allocator.free(asked_bytes);
    var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    j.seal() catch |err|
    {
        j.fail("sealing failed: {t}", .{err});
        return answer(std.fmt.allocPrint(a, "{{\"error\":\"{t}\"}}", .{err}) catch "{}");
    };
    // The hash of each (layer, expert) this rank owns, for the dashboard's map (TASK-57).
    const hashed = hashed: {
        const asked = share.decodeUnits(a, asked_bytes) catch |err| break :hashed err;
        break :hashed j.hashUnits(a, asked);
    };
    const frames = if (hashed) |h| share.encodeUnits(a, h, auth.max_body) else |err| err;
    const list = frames catch |err|
    {
        j.fail("hashing the units failed: {t}", .{err});
        return answer(std.fmt.allocPrint(a, "{{\"error\":\"{t}\"}}", .{err}) catch "{}");
    };
    for (list) |f|
    {
        sendUnits(f);
    }
    answerRecord(a, "seal", j.rec);
}

/// The report's `tiers` and `limits` (TASK-56); the dashboard writes its own machine's the same way.
pub fn writeTiers(a: std.mem.Allocator, out: *std.ArrayList(u8), models: []const u8, l: Limits) !void
{
    const t = proc.tiers(a, models);
    try out.appendSlice(a, ",\"table_rows\":true");
    try out.print(a, ",\"tiers\":{{\"vram_total_mb\":{d},\"vram_free_mb\":{d},\"unified\":{},\"commit_free_mb\":{d},\"disk_free_mb\":{d},\"hdd\":{}}}", .{ t.vram_total_mb, t.vram_free_mb, t.unified, t.commit_free_mb, t.disk_free_mb, t.hdd });
    try out.print(a, ",\"limits\":{{\"keep_vram_mb\":{d},\"keep_ram_mb\":{d},\"keep_disk_mb\":{d},\"no_hdd\":{},\"no_stream\":{}}}", .{ l.keep_vram_mb, l.keep_ram_mb, l.keep_disk_mb, l.no_hdd, l.no_stream });
}

fn sendReport(gpa: std.mem.Allocator, link: *Out, opts: Options, name: []const u8, engine: []const u8, rank: ?Rank) !void
{
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.ArrayList(u8) = .empty;
    var host_buf: [64]u8 = undefined;
    const mem = proc.memory(a);
    try out.appendSlice(a, "{\"name\":");
    try proc.jsonString(a, &out, name);
    try out.appendSlice(a, ",\"host\":");
    try proc.jsonString(a, &out, proc.hostName(&host_buf));
    try out.appendSlice(a, ",\"engine\":");
    try proc.jsonString(a, &out, engine);
    try selfbuild.writeJson(a, &out, true);
    try out.print(a, ",\"mem_total_mb\":{d},\"mem_available_mb\":{d},\"gpu\":", .{ mem.total_mb, mem.available_mb });
    if (proc.gpuName(a)) |g|
    {
        try proc.jsonString(a, &out, g);
    }
    else
    {
        try out.appendSlice(a, "null");
    }
    if (opts.advertise) |ip|
    {
        try out.print(a, ",\"advertise\":\"{s}\"", .{ip});
    }
    try writeTiers(a, &out, opts.models, opts.limits);
    try out.appendSlice(a, ",\"models\":[");
    for (try proc.listModels(a, opts.models), 0..) |m, i|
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
        try out.appendSlice(a, if (i == 0) "{\"dev\":" else ",{\"dev\":");
        try proc.jsonString(a, &out, r.dev);
        try out.appendSlice(a, ",\"ips\":[");
        for (r.ips, 0..) |ip, j|
        {
            var ib: [16]u8 = undefined;
            try out.print(a, "{s}\"{s}\"", .{ if (j == 0) "" else ",", proc.formatIp4(ip, &ib) });
        }
        try out.appendSlice(a, "]}");
    }
    try out.appendSlice(a, "],\"shares\":");
    try share_node.writeSharesJson(a, opts.models, &out);
    try out.appendSlice(a, ",\"share_job\":");
    if (job) |j|
    {
        try j.writeJson(a, &out);
    }
    else
    {
        try out.appendSlice(a, "null");
    }
    try out.appendSlice(a, ",\"move_job\":");
    if (move_job) |m|
    {
        try m.writeJson(a, &out);
    }
    else
    {
        try out.appendSlice(a, "null");
    }
    try out.print(a, ",\"peer_port\":{d},\"peer_served\":{d},\"udp\":{}", .{ opts.peer_port, move.served.load(.monotonic), peerlink.endpoint != null });
    // Every address this node has, so peers can try each (TASK-59).
    try out.appendSlice(a, ",\"addrs\":[");
    const ifs = try netaddr.list(a);
    for (ifs, 0..) |ifc, k|
    {
        var ib: [16]u8 = undefined;
        try out.print(a, "{s}\"{s}\"", .{ if (k == 0) "" else ",", proc.formatIp4(ifc.ip, &ib) });
    }
    // Subnets and gateway, so the dashboard can group nodes on one network.
    try out.appendSlice(a, "],\"nets\":[");
    for (ifs, 0..) |ifc, k|
    {
        var ib: [16]u8 = undefined;
        try out.print(a, "{s}\"{s}/{d}\"", .{ if (k == 0) "" else ",", proc.formatIp4(ifc.ip, &ib), netaddr.maskBits(ifc.mask) });
    }
    var gb: [16]u8 = undefined;
    try out.print(a, "],\"gateway\":\"{s}\"", .{proc.formatIp4(netaddr.gateway(a), &gb)});
    if (refused_seq != 0)
    {
        try out.print(a, ",\"refused\":{{\"seq\":{d},\"error\":\"{s}\"}}", .{ refused_seq, refused_why });
    }
    try out.appendSlice(a, ",\"rank\":");
    if (rank) |r|
    {
        const state = if (r.child.exit != null) "exited" else if (r.listening) "listening" else "starting";
        try out.print(a, "{{\"rank\":{d},\"ranks\":{d},\"port\":{d},\"pid\":{d},\"state\":\"{s}\",\"exit\":", .{ r.start.rank, r.start.ranks, r.start.port, r.child.pid, state });
        if (r.child.exit) |e|
        {
            try out.print(a, "{d}", .{e});
        }
        else
        {
            try out.appendSlice(a, "null");
        }
        try out.appendSlice(a, ",\"model\":");
        try proc.jsonString(a, &out, r.start.model);
        try out.appendSlice(a, ",\"log\":");
        try proc.jsonString(a, &out, proc.tail(a, r.child.log_path, 6 << 10) catch "");
        try out.append(a, '}');
    }
    else
    {
        try out.appendSlice(a, "null");
    }
    try out.append(a, '}');
    try link.send(.report, out.items);
}
