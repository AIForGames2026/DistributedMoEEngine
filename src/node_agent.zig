//! The node agent behind `tfswarm node` (TASK-25). Linux and Windows (TASK-43).
//!
//!   tfswarm node --dashboard IP[:PORT] --secret-file F --models DIR
//!              [--engine PATH] [--name NAME] [--log-dir DIR] [--advertise IP]
//!              [--keep-vram MB] [--keep-ram MB] [--keep-disk MB] [--no-hdd] [--no-stream] [--peer-port P]
//!   tfswarm node --settings FILE [options]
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
const plat = @import("plat.zig");
const placement = @import("placement.zig");
const move = @import("move.zig");
const share = @import("share.zig");
const sock = @import("sock.zig");
const udp = @import("udp.zig");
const peerlink = @import("peerlink.zig");
const netaddr = @import("netaddr.zig");

pub const default_port: u16 = 47310;

const Options = struct {
    host: []const u8 = "",
    port: u16 = default_port,
    secret_file: []const u8 = "node.secret",
    models: []const u8 = "",
    engine: []const u8 = "/proc/self/exe",
    name: ?[]const u8 = null,
    log_dir: []const u8 = "node-logs",
    /// The address the router dials for this node's rank over TCP; default the one the dashboard sees.
    advertise: ?[]const u8 = null,
    limits: Limits = .{},
    /// Where other nodes fetch pieces of this node's shares (TASK-57); 0 serves none.
    peer_port: u16 = move.default_peer_port,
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
};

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

const usage =
    \\usage: tfswarm node --dashboard IP[:PORT] --models DIR [--secret-file F] [--engine PATH] [--name NAME] [--log-dir DIR] [--advertise IP]
    \\                    [--keep-vram MB] [--keep-ram MB] [--keep-disk MB] [--no-hdd] [--no-stream] [--peer-port P]
    \\                    [--block-rungs udp,tcp,reverse,punch,tailscale] [--udp-drop PPM] [--helper-corrupt] [--peers-only]
    \\       tfswarm node --settings FILE [options]
    \\
;

pub fn main(gpa: std.mem.Allocator, args: []const []const u8) !void
{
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
    const secret = try auth.loadSecret(gpa, opts.secret_file, "node secret");
    defer gpa.free(secret);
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
    std.debug.print("node: {s}, engine {s}, models in {s}, dashboard {s}:{d}\n", .{ name, engine, opts.models, opts.host, opts.port });
    try indexer.start(opts.models);
    peerlink.my_name = name;
    peerlink.my_secret = secret;
    peerlink.my_port = opts.peer_port;
    // Each peer's best way and speed, so the next move starts there.
    peerlink.memory_path = try std.fmt.allocPrint(gpa, "{s}/peer-paths", .{opts.log_dir});
    peerlink.blocked = opts.blocked;
    peerlink.meet = sendMeet;
    peerlink.serve_fd = move.serveFd;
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

    var rank: ?Rank = null;
    while (true)
    {
        session(gpa, opts, name, secret, engine, &rank) catch |err| {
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

/// Takes the options, and the paths of the secret and logs, from a settings file.
fn applySettings(gpa: std.mem.Allocator, opts: *Options, path: []const u8) !void
{
    const settings = @import("settings.zig");
    const s = settings.load(gpa, path) orelse {
        std.debug.print("node: cannot read the settings in {s}\n", .{path});
        std.process.exit(2);
    };
    const n = s.node;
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
    opts.secret_file = try settings.beside(gpa, path, "node.secret");
    opts.log_dir = try settings.beside(gpa, path, "node-logs");
}

/// One link to the dashboard, until it fails.
fn session(gpa: std.mem.Allocator, opts: Options, name: []const u8, secret: []const u8, engine: []const u8, rank: *?Rank) !void
{
    const fd = tcp.connect(opts.host, opts.port, 1) catch return error.DashboardUnreachable;
    defer tcp.closeSocket(fd);
    var link = try auth.Link.init(gpa, fd, true);
    defer link.deinit(gpa);
    auth.handshakeNode(&link, secret, name) catch |err| {
        if (err == error.DashboardNotTrusted)
        {
            std.debug.print("node: the dashboard at {s}:{d} could not prove it holds the node secret; not linking\n", .{ opts.host, opts.port });
            proc.sleepMs(3000);
        }
        return err;
    };
    std.debug.print("node: linked to the dashboard as {s}\n", .{name});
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
                const ip = tcp.parseIp4(opts.host) catch 0;
                if (ip != 0)
                {
                    ep.askWhere(.{ .ip = ip, .port = opts.port }, name);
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
                startRank(gpa, arena.allocator(), opts, engine, f.body, rank) catch |err| {
                    std.debug.print("node: refused a start command: {t}\n", .{err});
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
            .move, .commit =>
            {
                onMove(gpa, opts, name, secret, f.kind, f.body) catch |err|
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
    rank.* = .{ .start = kept, .child = child };
    std.debug.print("node: started rank {d} of {d} ({s} over {s}, port {d}) as pid {d}, log {s}\n", .{ s.rank, s.ranks, s.model, kept.transport, s.port, child.pid, log_path });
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
    var w: std.Io.Writer.Allocating = .init(a);
    m.rec.write(&w.writer) catch {};
    var o: std.ArrayList(u8) = .empty;
    o.appendSlice(a, "{\"kind\":\"commit\",\"record\":") catch {};
    proc.jsonString(a, &o, w.written()) catch {};
    o.append(a, '}') catch {};
    answer(o.items);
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
        o.send(.answer, body) catch {};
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
    var w: std.Io.Writer.Allocating = .init(a);
    j.rec.write(&w.writer) catch {};
    var o: std.ArrayList(u8) = .empty;
    o.appendSlice(a, "{\"kind\":\"seal\",\"record\":") catch {};
    proc.jsonString(a, &o, w.written()) catch {};
    o.append(a, '}') catch {};
    answer(o.items);
}

/// The report's `tiers` and `limits` (TASK-56); the dashboard writes its own machine's the same way.
pub fn writeTiers(a: std.mem.Allocator, out: *std.ArrayList(u8), models: []const u8, l: Limits) !void
{
    const t = proc.tiers(a, models);
    try out.print(a, ",\"tiers\":{{\"vram_total_mb\":{d},\"vram_free_mb\":{d},\"unified\":{},\"disk_free_mb\":{d},\"hdd\":{}}}", .{ t.vram_total_mb, t.vram_free_mb, t.unified, t.disk_free_mb, t.hdd });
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
