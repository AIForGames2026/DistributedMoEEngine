//! One node's part in a rebalance (TASK-57). The node fetches the units it gains, from
//! a peer first, then the dashboard, then Hugging Face, and checks each against the hash
//! the dashboard keeps. It then prepares its new share beside the old one, which keeps
//! serving until the commit puts the new one in place and frees what moved away.
//!
//! Also the peer link: a node serves bytes of its verified share to other nodes that
//! prove they hold the node secret. A node no peer can reach still gets every unit
//! from the next source.
const std = @import("std");
const share = @import("share.zig");
const share_node = @import("share_node.zig");
const auth = @import("auth.zig");
const sock = @import("sock.zig");
const tcp = @import("transport/tcp.zig");
const fetch = @import("fetch.zig");
const mf = @import("model_file.zig");
const proc = @import("proc.zig");
const plat = @import("plat.zig");
const placement = @import("placement.zig");
const swarm = @import("swarm.zig");
const peerlink = @import("peerlink.zig");
const udp = @import("udp.zig");

pub const default_peer_port: u16 = 47320;
/// Links each peer serves a move at once, and Hugging Face requests in flight (TASK-59).
const peer_workers = 4;
const hf_workers = 8;
const chunk = 192 << 10;

/// What the dashboard sends with `move`; the units come before it in `units` frames.
pub const Command = struct {
    model: []const u8,
    rank: u16,
    ranks: u16,
    owners: []const u8,
    /// Which step of the rebalance this is, so a report is not taken for an earlier one.
    step: u32 = 0,
    /// Where each unit's `from` is reached.
    sources: []const peerlink.Source = &.{},
    /// Each file's path in the repository, for Hugging Face.
    paths: []const []const u8 = &.{},
    /// Hugging Face is reached through the dashboard, which holds the token.
    gated: bool = false,
    /// A node new to this share: it starts an empty one from these files.
    join: bool = false,
    repo: []const u8 = "",
    revision: []const u8 = "",
    files: []const struct { name: []const u8, bytes: u64, hash: []const u8 } = &.{},
};

pub const Phase = enum(u8) { moving, prepared, committed, failed };

/// What a peer is asked for over its link. With `hf`, the peer fetches the bytes from Hugging
/// Face for the asker and answers with their SHA-256, for a node on its network (TASK-59).
pub const Get = struct { model: []const u8, file: u32, offset: u64, len: u64, hf: ?HfAsk = null };
pub const HfAsk = struct { repo: []const u8, revision: []const u8, path: []const u8 };
/// The most a helper fetches for one `get`.
const max_hf_get: u64 = 64 << 20;
/// Test option: as a helper, change one byte of each fetch and hash the changed bytes.
pub var helper_corrupt = false;
/// Test option: a move fetches only from peers, never the dashboard or Hugging Face.
pub var peers_only = false;

/// What a node asks the dashboard for over its link.
pub const Want = struct { model: []const u8, file: u32, offset: u64, len: u64, hf: bool = false, id: u16 = 0 };
/// `want`s a move keeps in flight to the dashboard at once.
const want_workers = 4;
const WantSlot = struct {
    /// 0 idle, 1 waiting for the dashboard's pieces, 2 done, 3 refused.
    state: std.atomic.Value(u8) = .init(0),
    range: share.Range = .{ .file = 0, .offset = 0, .len = 0 },
    buf: []u8 = &.{},
};

const Peer = peerlink.Peer;

/// How fast each way of reaching one peer turned out (TASK-59). The first links try the
/// ladder's first rung and the best TCP rung side by side; every link then uses the faster.
const Trial = struct {
    chosen: peerlink.Rung = .none,
    /// Where the TCP side of the trial starts, raised as those rungs fail.
    alt_floor: u8 = @intFromEnum(peerlink.Rung.tcp),
    /// Rungs that links have landed on, one bit each.
    landed: u8 = 0,
    bytes: [5]u64 = @splat(0),
    ns: [5]u64 = @splat(0),
    items: [5]u32 = @splat(0),
    first_ns: u64 = 0,
    /// Set while the way remembered from last time is timed against its old speed.
    checking: bool = false,
    remembered_rate: f64 = 0,
    /// Raised at a full start, so the first links re-climb the ladder.
    gen: u32 = 0,
};
const trial_items = 3;
/// A remembered way slower than this share of its old speed gets a full start.
const full_start_below = 0.5;

pub const Move = struct {
    arena: std.heap.ArenaAllocator,
    models: []const u8,
    secret: []const u8,
    name: []const u8,
    folder: bool,
    rec: share.Record,
    paths: [][:0]u8,
    out: []share.SparseFile,
    files_open: bool = true,
    cmd: Command,
    incoming: []share.Unit,
    drops: []share.Range,
    /// The new share's record, written once prepared and put in place at the commit.
    next: ?share.Record = null,
    phase: std.atomic.Value(u8) = .init(@intFromEnum(Phase.moving)),
    done: std.atomic.Value(u64) = .init(0),
    total: u64 = 0,
    from_peer: std.atomic.Value(u64) = .init(0),
    from_dashboard: std.atomic.Value(u64) = .init(0),
    from_hf: std.atomic.Value(u64) = .init(0),
    /// Units that arrived but failed their check.
    bad: std.atomic.Value(u32) = .init(0),
    /// Sources that could not be reached, for the report.
    unreachable_peers: std.atomic.Value(u32) = .init(0),
    mutex: plat.Mutex = .{},
    message_buf: [240]u8 = undefined,
    message_len: usize = 0,
    /// Sends a `want` to the dashboard; null on the dashboard's own machine.
    want: ?*const fn ([]const u8) anyerror!void = null,
    wants: [want_workers]WantSlot = @splat(.{}),
    /// One open Hugging Face client per worker.
    hf_clients: []?fetch.Client = &.{},
    /// The dashboard's Hugging Face token, on its own machine.
    token: ?[]const u8 = null,
    peers: []?*Peer,
    dead: []bool,
    /// The rung each peer's next link starts at, raised when a link stalls (TASK-59).
    floor: []u8,
    ladder: []plat.Mutex,
    /// One worker at a time climbs each peer's ladder, without holding `ladder` while it dials.
    climb: []plat.Mutex,
    trials: []Trial,
    /// The trial generation each peer link was made in.
    gens: []u32,

    pub fn getPhase(self: *Move) Phase
    {
        return @enumFromInt(self.phase.load(.acquire));
    }

    fn setPhase(self: *Move, p: Phase) void
    {
        self.phase.store(@intFromEnum(p), .release);
    }

    pub fn say(self: *Move, comptime fmt: []const u8, args: anytype) void
    {
        self.mutex.acquire();
        defer self.mutex.release();
        const t = std.fmt.bufPrint(&self.message_buf, fmt, args) catch self.message_buf[0..];
        self.message_len = t.len;
        std.debug.print("move {s}: {s}\n", .{ self.rec.model, t });
    }

    pub fn fail(self: *Move, comptime fmt: []const u8, args: anytype) void
    {
        self.say(fmt, args);
        self.setPhase(.failed);
    }

    /// Checks a move command and its units against this node's verified share, and that the
    /// units it gains fit in `room` bytes of disk.
    pub fn begin(gpa: std.mem.Allocator, models: []const u8, secret: []const u8, name: []const u8, body: []const u8, unit_bytes: []const u8, room: u64) !*Move
    {
        const self = try gpa.create(Move);
        errdefer gpa.destroy(self);
        self.* = .{ .arena = .init(gpa), .models = "", .secret = "", .name = "", .folder = false, .rec = undefined, .paths = &.{}, .out = &.{}, .cmd = undefined, .incoming = &.{}, .drops = &.{}, .peers = &.{}, .dead = &.{}, .floor = &.{}, .ladder = &.{}, .climb = &.{}, .trials = &.{}, .gens = &.{} };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.cmd = try std.json.parseFromSliceLeaky(Command, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
        const cmd = self.cmd;
        if (!proc.validModelName(cmd.model) or cmd.ranks < 2 or cmd.ranks > 64 or cmd.rank >= cmd.ranks)
        {
            return error.BadCommand;
        }
        for (cmd.owners) |ch|
        {
            if (ch < '0' or ch - '0' >= cmd.ranks)
            {
                return error.BadCommand;
            }
        }
        for (cmd.sources) |s|
        {
            _ = tcp.parseIp4(s.host) catch return error.BadCommand;
            if (!auth.validName(s.name))
            {
                return error.BadCommand;
            }
        }
        self.models = try a.dupe(u8, models);
        self.secret = try a.dupe(u8, secret);
        self.name = try a.dupe(u8, name);
        self.folder = !std.mem.endsWith(u8, cmd.model, ".gguf");
        if (cmd.join)
        {
            self.rec = try joinRecord(a, models, cmd, self.folder);
        }
        else
        {
            self.rec = share_node.readRecord(a, models, cmd.model) orelse return error.NoShare;
            if (self.rec.state != .verified)
            {
                return error.ShareNotVerified;
            }
        }
        if (cmd.paths.len != self.rec.files.len)
        {
            return error.BadCommand;
        }
        for (cmd.paths, self.rec.files) |p, f|
        {
            if (!fetch.validRepoFile(p) or !std.mem.eql(u8, std.fs.path.basename(p), f.name))
            {
                return error.BadCommand;
            }
        }
        const all = try share.decodeUnits(a, unit_bytes);
        var incoming: std.ArrayList(share.Unit) = .empty;
        var drops: std.ArrayList(share.Range) = .empty;
        for (all) |u|
        {
            for (u.ranges) |r|
            {
                if (r.file >= self.rec.files.len or r.offset > self.rec.files[r.file].bytes or r.len > self.rec.files[r.file].bytes - r.offset or r.len == 0)
                {
                    return error.BadCommand;
                }
            }
            switch (u.kind)
            {
                .fetch =>
                {
                    if (u.from != share.no_source and u.from >= cmd.sources.len)
                    {
                        return error.BadCommand;
                    }
                    try incoming.append(a, u);
                    self.total += u.bytes();
                },
                .drop => try drops.appendSlice(a, u.ranges),
                else => return error.BadCommand,
            }
        }
        if (self.total > room)
        {
            return error.NoDiskRoom;
        }
        self.incoming = incoming.items;
        self.drops = drops.items;
        if (cmd.join)
        {
            // The record comes first, so the indexer leaves the files alone while they fill.
            try writeRecordAs(self.rec, models, ".share");
            if (self.folder)
            {
                plat.makeDir(try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, cmd.model }, 0));
            }
        }
        self.paths = try a.alloc([:0]u8, self.rec.files.len);
        for (self.paths, self.rec.files) |*p, f|
        {
            p.* = if (self.folder) try std.fmt.allocPrintSentinel(a, "{s}/{s}/{s}", .{ models, cmd.model, f.name }, 0) else try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, f.name }, 0);
        }
        self.out = try a.alloc(share.SparseFile, self.rec.files.len);
        var opened: usize = 0;
        errdefer for (self.out[0..opened]) |f|
        {
            f.close();
        };
        for (self.rec.files, self.paths, self.out) |f, p, *o|
        {
            o.* = try share.SparseFile.open(p, f.bytes);
            opened += 1;
        }
        self.peers = try a.alloc(?*Peer, cmd.sources.len * peer_workers);
        @memset(self.peers, null);
        self.hf_clients = try a.alloc(?fetch.Client, hf_workers);
        @memset(self.hf_clients, null);
        self.dead = try a.alloc(bool, cmd.sources.len);
        @memset(self.dead, false);
        self.floor = try a.alloc(u8, cmd.sources.len);
        @memset(self.floor, 0);
        self.ladder = try a.alloc(plat.Mutex, cmd.sources.len);
        @memset(self.ladder, .{});
        self.climb = try a.alloc(plat.Mutex, cmd.sources.len);
        @memset(self.climb, .{});
        self.trials = try a.alloc(Trial, cmd.sources.len);
        @memset(self.trials, .{});
        self.gens = try a.alloc(u32, cmd.sources.len * peer_workers);
        @memset(self.gens, 0);
        // A peer's way from last time is tried first, skipping the rungs that failed then.
        for (cmd.sources, self.trials, self.floor) |s, *t, *fl|
        {
            if (peerlink.recall(s.name)) |p|
            {
                // Once a day the whole trial runs again, in case a better way has appeared.
                if (plat.unixNow() - p.at >= peerlink.path_max_age_s)
                {
                    std.debug.print("move {s}: peer {s}: the remembered {t} way is over a day old; trying every way\n", .{ cmd.model, s.name, p.rung });
                    continue;
                }
                t.chosen = p.rung;
                t.checking = true;
                t.remembered_rate = p.rate;
                fl.* = @intFromEnum(p.rung);
            }
        }
        return self;
    }

    pub fn deinit(self: *Move, gpa: std.mem.Allocator) void
    {
        self.closeFiles();
        // Peers are made with their own allocator, so dropPeer frees them.
        for (0..self.cmd.sources.len) |i|
        {
            for (0..peer_workers) |w|
            {
                self.dropPeer(@intCast(i), @intCast(w));
            }
        }
        self.arena.deinit();
        gpa.destroy(self);
    }

    fn closeFiles(self: *Move) void
    {
        if (!self.files_open)
        {
            return;
        }
        for (self.out) |f|
        {
            f.close();
        }
        self.files_open = false;
    }

    fn openFiles(self: *Move) !void
    {
        if (self.files_open)
        {
            return;
        }
        for (self.rec.files, self.paths, self.out) |f, p, *o|
        {
            o.* = try share.SparseFile.open(p, f.bytes);
        }
        self.files_open = true;
    }

    /// Fetches and checks every unit, then prepares the new share; run on its own thread.
    pub fn run(self: *Move) void
    {
        self.say("fetching {d} units, {d:.2} GB, from {d} peer{s}, the dashboard or Hugging Face", .{ self.incoming.len, @as(f64, @floatFromInt(self.total)) / 1e9, self.cmd.sources.len, if (self.cmd.sources.len == 1) "" else "s" });
        self.fetchAll() catch |err|
        {
            return self.fail("no source gave every unit so that it passes its check ({t})", .{err});
        };
        const buf = std.heap.smp_allocator.alloc(u8, 4 << 20) catch return self.fail("out of memory", .{});
        defer std.heap.smp_allocator.free(buf);
        self.prepare(buf) catch |err|
        {
            return self.fail("preparing the new share failed: {t}", .{err});
        };
        self.say("prepared: {d:.2} GB from peers, {d:.2} GB from the dashboard, {d:.2} GB from Hugging Face, {d} unit{s} failed a check", .{
            gb(self.from_peer.load(.monotonic)), gb(self.from_dashboard.load(.monotonic)), gb(self.from_hf.load(.monotonic)), self.bad.load(.monotonic), if (self.bad.load(.monotonic) == 1) "" else "s",
        });
        self.setPhase(.prepared);
    }

    const SourceKind = enum { peer, dashboard, hf };

    /// One source of the swarm, as its fetch sees it.
    const Src = struct {
        move: *Move,
        kind: SourceKind,
        peer: u16 = 0,
    };

    /// Fetches every incoming unit from all sources at once (TASK-59).
    fn fetchAll(self: *Move) !void
    {
        if (self.incoming.len == 0)
        {
            return;
        }
        const gpa = std.heap.smp_allocator;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const items = try a.alloc(swarm.Item, self.incoming.len);
        for (self.incoming, items) |u, *it|
        {
            it.* = .{ .ranges = u.ranges, .bytes = u.bytes(), .sha256 = u.sha256 };
        }
        var srcs: std.ArrayList(Src) = .empty;
        var sources: std.ArrayList(swarm.Source) = .empty;
        for (self.cmd.sources, 0..) |s, i|
        {
            const holds = try a.alloc(bool, items.len);
            var any = false;
            for (self.incoming, holds) |u, *h|
            {
                h.* = u.from == i;
                any = any or h.*;
            }
            if (!any)
            {
                continue;
            }
            try srcs.append(a, .{ .move = self, .kind = .peer, .peer = @intCast(i) });
            try sources.append(a, .{ .name = s.name, .workers = peer_workers, .trusted = s.trusted, .holds = holds, .ctx = undefined, .fetch = fetchFrom, .done = workerDone });
        }
        if (self.want != null and !peers_only)
        {
            try srcs.append(a, .{ .move = self, .kind = .dashboard });
            try sources.append(a, .{ .name = "the dashboard", .workers = want_workers, .ctx = undefined, .fetch = fetchFrom, .done = workerDone });
        }
        if (!self.cmd.gated and !peers_only)
        {
            try srcs.append(a, .{ .move = self, .kind = .hf });
            try sources.append(a, .{ .name = "Hugging Face", .workers = hf_workers, .ctx = undefined, .fetch = fetchFrom, .done = workerDone });
        }
        for (sources.items, srcs.items) |*s, *c|
        {
            s.ctx = c;
        }
        var sw = try swarm.Swarm.init(gpa, items, sources.items, .{ .ctx = self, .write = writeItem });
        defer sw.deinit();
        const result = sw.run();
        for (srcs.items, 0..) |c, k|
        {
            const st = sw.statOf(k);
            const counter = switch (c.kind)
            {
                .peer => &self.from_peer,
                .dashboard => &self.from_dashboard,
                .hf => &self.from_hf,
            };
            _ = counter.fetchAdd(st.bytes, .monotonic);
            _ = self.bad.fetchAdd(st.bad, .monotonic);
        }
        try result;
    }

    fn writeItem(ctx: *anyopaque, item: *const swarm.Item, data: []const u8, source: usize) anyerror!void
    {
        _ = source;
        const self: *Move = @ptrCast(@alignCast(ctx));
        var at: usize = 0;
        for (item.ranges) |r|
        {
            try self.out[r.file].writeAt(r.offset, data[at..][0..@intCast(r.len)]);
            at += @intCast(r.len);
        }
        _ = self.done.fetchAdd(data.len, .monotonic);
    }

    fn fetchFrom(ctx: *anyopaque, worker: u16, item: *const swarm.Item, out: []u8, cancel: swarm.Cancel) anyerror!void
    {
        const c: *Src = @ptrCast(@alignCast(ctx));
        switch (c.kind)
        {
            .peer => try c.move.peerGet(c.peer, worker, item, out, cancel),
            .dashboard =>
            {
                c.move.dashboardGet(worker, item, out, false) catch |err|
                {
                    if (!c.move.cmd.gated)
                    {
                        return err;
                    }
                    try c.move.dashboardGet(worker, item, out, true);
                };
            },
            .hf => try c.move.hfGet(worker, item, out, cancel),
        }
    }

    fn workerDone(ctx: *anyopaque, worker: u16) void
    {
        const c: *Src = @ptrCast(@alignCast(ctx));
        switch (c.kind)
        {
            .peer => c.move.dropPeer(c.peer, worker),
            .hf =>
            {
                if (c.move.hf_clients[worker]) |*cl|
                {
                    cl.deinit();
                }
                c.move.hf_clients[worker] = null;
            },
            .dashboard => {},
        }
    }

    fn peerFor(self: *Move, i: u16, worker: u16) !*Peer
    {
        const slot = @as(usize, i) * peer_workers + worker;
        if (self.peers[slot]) |p|
        {
            return p;
        }
        // One worker at a time climbs the ladder; links already up keep recording while it dials.
        self.climb[i].acquire();
        defer self.climb[i].release();
        const s = self.cmd.sources[i];
        var notes: peerlink.Notes = .{};
        const t = &self.trials[i];
        self.ladder[i].acquire();
        if (self.dead[i])
        {
            self.ladder[i].release();
            return error.PeerUnreachable;
        }
        const tcp_side = t.chosen == .none and worker % 2 == 1;
        const start = if (t.chosen != .none) @max(self.floor[i], @intFromEnum(t.chosen)) else if (tcp_side) @max(self.floor[i], t.alt_floor) else self.floor[i];
        const was_checking = t.checking;
        self.ladder[i].release();
        const from: peerlink.Rung = @enumFromInt(start);
        const p = peerlink.connect(std.heap.smp_allocator, s, self.secret, self.name, from, &notes) catch |err| retry: {
            if (was_checking and start > 0)
            {
                // Nothing at or after the remembered way worked; the rungs before it get a try.
                self.ladder[i].acquire();
                if (t.checking)
                {
                    self.fullStart(i, "did not link", false);
                }
                self.ladder[i].release();
                var again: peerlink.Notes = .{};
                if (peerlink.connect(std.heap.smp_allocator, s, self.secret, self.name, .udp, &again)) |q|
                {
                    notes = again;
                    break :retry q;
                }
                else |_|
                {}
            }
            self.ladder[i].acquire();
            defer self.ladder[i].release();
            self.dead[i] = true;
            _ = self.unreachable_peers.fetchAdd(1, .monotonic);
            self.say("peer {s}: no link ({s}); its units come from the next source", .{ s.name, notes.text() });
            return err;
        };
        self.ladder[i].acquire();
        defer self.ladder[i].release();
        const landed = @intFromEnum(p.rung);
        if (worker <= 1 or landed != start)
        {
            self.say("peer {s}: {s}", .{ s.name, notes.text() });
        }
        if (t.checking and landed != start)
        {
            self.fullStart(i, "did not link", false);
        }
        else if (landed > start)
        {
            // The rungs it climbed past failed, so later links skip them.
            if (tcp_side)
            {
                t.alt_floor = landed;
            }
            else
            {
                self.floor[i] = landed;
            }
            if (t.chosen != .none)
            {
                t.chosen = p.rung;
            }
        }
        if (t.chosen == .none)
        {
            t.landed |= @as(u8, 1) << @intCast(landed);
        }
        self.gens[slot] = t.gen;
        self.peers[slot] = p;
        return p;
    }

    /// Drops the remembered way and runs the whole trial again, from the ladder's top; call with the ladder held.
    fn fullStart(self: *Move, i: u16, why: []const u8, keep_old: bool) void
    {
        const t = &self.trials[i];
        const old = t.chosen;
        t.* = .{ .gen = t.gen + 1 };
        // Links still on a slow but working way stay in the trial.
        if (keep_old and old != .none)
        {
            t.landed = @as(u8, 1) << @intCast(@intFromEnum(old));
        }
        self.floor[i] = 0;
        peerlink.forget(self.cmd.sources[i].name);
        self.say("peer {s}: the remembered {t} way {s}; trying every way again", .{ self.cmd.sources[i].name, old, why });
    }

    /// Times one item fetched over a link; once each rung tried has a few, picks the fastest.
    fn record(self: *Move, i: u16, rung: peerlink.Rung, bytes: u64, ns: u64) void
    {
        self.ladder[i].acquire();
        defer self.ladder[i].release();
        const t = &self.trials[i];
        const r = @intFromEnum(rung);
        if (t.checking and rung == t.chosen)
        {
            self.checkRemembered(i, r, bytes, ns);
            return;
        }
        if (t.chosen != .none)
        {
            return;
        }
        t.bytes[r] += bytes;
        t.ns[r] += @max(ns, 1);
        t.items[r] += 1;
        const now = plat.monoNs();
        if (t.first_ns == 0)
        {
            t.first_ns = now;
        }
        var ready = true;
        var best: ?u8 = null;
        var best_rate: f64 = 0;
        var line: [200]u8 = undefined;
        var w: std.Io.Writer = .fixed(&line);
        for (0..5) |k|
        {
            if (t.landed & (@as(u8, 1) << @intCast(k)) == 0)
            {
                continue;
            }
            if (t.items[k] < trial_items)
            {
                ready = false;
            }
            // After the deadline, a rung with even one item is compared, so the first to finish three does not win alone.
            if (t.items[k] == 0)
            {
                continue;
            }
            const rate = @as(f64, @floatFromInt(t.bytes[k])) * 1e9 / @as(f64, @floatFromInt(t.ns[k]));
            w.print("{t} {d:.0} MB/s, ", .{ @as(peerlink.Rung, @enumFromInt(k)), rate / 1e6 }) catch {};
            if (best == null or rate > best_rate)
            {
                best = @intCast(k);
                best_rate = rate;
            }
        }
        // A rung that gives nothing for a few seconds loses to one that does.
        if (best == null or (!ready and now - t.first_ns < 3 * std.time.ns_per_s))
        {
            return;
        }
        t.chosen = @enumFromInt(best.?);
        self.say("peer {s}: measured {s}every link now uses {t}", .{ self.cmd.sources[i].name, w.buffered(), t.chosen });
        peerlink.remember(self.cmd.sources[i].name, t.chosen, best_rate, true);
    }

    /// Times the remembered way; one much slower than last time gets a full start, in case another is now better.
    fn checkRemembered(self: *Move, i: u16, r: u8, bytes: u64, ns: u64) void
    {
        const t = &self.trials[i];
        t.bytes[r] += bytes;
        t.ns[r] += @max(ns, 1);
        t.items[r] += 1;
        const now = plat.monoNs();
        if (t.first_ns == 0)
        {
            t.first_ns = now;
        }
        if (t.items[r] < trial_items and now - t.first_ns < 3 * std.time.ns_per_s)
        {
            return;
        }
        const rate = @as(f64, @floatFromInt(t.bytes[r])) * 1e9 / @as(f64, @floatFromInt(t.ns[r]));
        const name = self.cmd.sources[i].name;
        if (rate < t.remembered_rate * full_start_below)
        {
            var why: [96]u8 = undefined;
            const text = std.fmt.bufPrint(&why, "runs at {d:.0} MB/s against {d:.0} MB/s last time", .{ rate / 1e6, t.remembered_rate / 1e6 }) catch "is slower than last time";
            self.fullStart(i, text, true);
            return;
        }
        t.checking = false;
        self.say("peer {s}: the remembered {t} way runs at {d:.0} MB/s ({d:.0} MB/s last time)", .{ name, t.chosen, rate / 1e6, t.remembered_rate / 1e6 });
        peerlink.remember(name, t.chosen, rate, false);
    }

    fn genOf(self: *Move, i: u16) u32
    {
        self.ladder[i].acquire();
        defer self.ladder[i].release();
        return self.trials[i].gen;
    }

    fn chosenRung(self: *Move, i: u16) peerlink.Rung
    {
        self.ladder[i].acquire();
        defer self.ladder[i].release();
        return self.trials[i].chosen;
    }

    /// A link that stalled or broke mid-transfer: later links to that peer start one rung lower.
    fn demote(self: *Move, i: u16, rung: peerlink.Rung, err: anyerror) void
    {
        self.ladder[i].acquire();
        defer self.ladder[i].release();
        const next = @intFromEnum(rung) + 1;
        if (self.floor[i] >= next)
        {
            return;
        }
        self.floor[i] = next;
        // A failed rung leaves the trial; if it was the choice, the trial starts again.
        const t = &self.trials[i];
        t.landed &= ~(@as(u8, 1) << @intCast(@intFromEnum(rung)));
        t.alt_floor = @max(t.alt_floor, next);
        if (t.chosen == rung)
        {
            if (t.checking)
            {
                peerlink.forget(self.cmd.sources[i].name);
            }
            t.* = .{ .alt_floor = t.alt_floor, .gen = t.gen };
        }
        self.say("peer {s}: the {t} link failed mid-transfer ({t}); trying the next way", .{ self.cmd.sources[i].name, rung, err });
        if (next >= @intFromEnum(peerlink.Rung.none))
        {
            self.dead[i] = true;
        }
    }

    fn dropPeer(self: *Move, i: u16, worker: u16) void
    {
        const slot = @as(usize, i) * peer_workers + worker;
        if (self.peers[slot]) |p|
        {
            p.close(std.heap.smp_allocator);
        }
        self.peers[slot] = null;
    }

    fn peerGet(self: *Move, i: u16, worker: u16, item: *const swarm.Item, out: []u8, cancel: swarm.Cancel) !void
    {
        const p = try self.peerFor(i, worker);
        const t0 = plat.monoNs();
        self.getOver(p, item, out, cancel) catch |err|
        {
            const rung = p.rung;
            self.dropPeer(i, worker);
            if (err != error.NotHeld and err != error.Cancelled)
            {
                self.demote(i, rung, err);
            }
            return err;
        };
        self.record(i, p.rung, item.bytes, plat.monoNs() - t0);
        // A link on the slower way is let go; the next item links on the faster.
        const chosen = self.chosenRung(i);
        if (chosen != .none and chosen != p.rung)
        {
            self.dropPeer(i, worker);
        }
        else if (worker <= 1 and self.genOf(i) != self.gens[@as(usize, i) * peer_workers + worker])
        {
            self.dropPeer(i, worker);
        }
    }

    fn getOver(self: *Move, p: *Peer, item: *const swarm.Item, out: []u8, cancel: swarm.Cancel) !void
    {
        var body: [400]u8 = undefined;
        var at: usize = 0;
        for (item.ranges) |r|
        {
            var w: std.Io.Writer = .fixed(&body);
            try w.writeAll("{\"model\":");
            try std.json.Stringify.value(self.rec.model, .{}, &w);
            try w.print(",\"file\":{d},\"offset\":{d},\"len\":{d}}}", .{ r.file, r.offset, r.len });
            try p.link.send(.get, w.buffered());
            const dst = out[at..][0..@intCast(r.len)];
            var got: u64 = 0;
            while (true)
            {
                // A few seconds with nothing from the peer is a stalled link.
                const f = (try p.link.recv(8_000)) orelse return error.PeerTimeout;
                switch (f.kind)
                {
                    .piece =>
                    {
                        got += try copyPiece(f.body, r, dst);
                        if (cancel.cancelled())
                        {
                            // The rest of this answer is still on its way, so the link is dropped.
                            return error.Cancelled;
                        }
                    },
                    .answer =>
                    {
                        if (std.mem.indexOf(u8, f.body, "\"ok\":true") == null or got != r.len)
                        {
                            return error.NotHeld;
                        }
                        break;
                    },
                    else => return error.BadFrame,
                }
            }
            at += @intCast(r.len);
        }
    }

    fn dashboardGet(self: *Move, worker: u16, item: *const swarm.Item, out: []u8, hf: bool) !void
    {
        const send = self.want orelse return error.NoDashboard;
        const slot = &self.wants[worker];
        var body: [400]u8 = undefined;
        var at: usize = 0;
        for (item.ranges) |r|
        {
            slot.range = r;
            slot.buf = out[at..][0..@intCast(r.len)];
            slot.state.store(1, .release);
            var w: std.Io.Writer = .fixed(&body);
            try w.writeAll("{\"model\":");
            try std.json.Stringify.value(self.rec.model, .{}, &w);
            try w.print(",\"file\":{d},\"offset\":{d},\"len\":{d},\"hf\":{},\"id\":{d}}}", .{ r.file, r.offset, r.len, hf, worker });
            send(w.buffered()) catch |err|
            {
                slot.state.store(0, .release);
                return err;
            };
            var waited: u32 = 0;
            while (slot.state.load(.acquire) == 1)
            {
                if (waited > 30 * 60 * 1000)
                {
                    slot.state.store(0, .release);
                    return error.DashboardTimeout;
                }
                plat.sleepMs(2);
                waited += 2;
            }
            if (slot.state.swap(0, .acq_rel) != 2)
            {
                return error.NotHeld;
            }
            at += @intCast(r.len);
        }
    }

    /// A piece the dashboard sent for one of the `want`s in flight, found by its range.
    pub fn putWanted(self: *Move, body: []const u8) !void
    {
        if (body.len < 12)
        {
            return error.BadPiece;
        }
        const file = std.mem.readInt(u32, body[0..4], .little);
        const offset = std.mem.readInt(u64, body[4..12], .little);
        const len: u64 = body.len - 12;
        for (&self.wants) |*s|
        {
            if (s.state.load(.acquire) != 1)
            {
                continue;
            }
            const r = s.range;
            if (r.file == file and offset >= r.offset and offset - r.offset <= r.len and len <= r.len - (offset - r.offset))
            {
                _ = try copyPiece(body, r, s.buf);
                return;
            }
        }
        return error.NotExpecting;
    }

    /// The dashboard's answer that ends the `want` with its id.
    pub fn wantDone(self: *Move, body: []const u8) void
    {
        const Answer = struct { id: u16 = want_workers, ok: bool = false };
        var buf: [4096]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&buf);
        const ans = std.json.parseFromSliceLeaky(Answer, fba.allocator(), body, .{ .ignore_unknown_fields = true }) catch return;
        if (ans.id >= want_workers)
        {
            return;
        }
        const s = &self.wants[ans.id];
        if (s.state.load(.acquire) == 1)
        {
            s.state.store(if (ans.ok) 2 else 3, .release);
        }
    }

    fn hfGet(self: *Move, worker: u16, item: *const swarm.Item, out: []u8, cancel: swarm.Cancel) !void
    {
        if (self.hf_clients[worker] == null)
        {
            self.hf_clients[worker] = try fetch.Client.init();
        }
        const client = &self.hf_clients[worker].?;
        var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var at: usize = 0;
        for (item.ranges) |r|
        {
            const url = try fetch.resolveUrl(a, self.rec.repo, self.rec.revision, self.cmd.paths[r.file]);
            var w: BufSink = .{ .buf = out[at..][0..@intCast(r.len)], .cancel = cancel };
            _ = try client.get(a, url, .{ .offset = r.offset, .len = r.len }, self.token, .{ .ctx = &w, .write = BufSink.write });
            at += @intCast(r.len);
        }
    }

    /// Hashes the new share's pieces and writes its record and index beside the old ones.
    fn prepare(self: *Move, buf: []u8) !void
    {
        const a = self.arena.allocator();
        const gpa = std.heap.smp_allocator;
        var add: std.ArrayList(share.Range) = .empty;
        for (self.incoming) |u|
        {
            try add.appendSlice(a, u.ranges);
        }
        for (self.out) |f|
        {
            f.sync();
        }
        const pieces = try share_node.pieceUnion(a, self.rec.pieces, add.items, self.drops, self.rec.files.len);
        self.say("hashing the new share's {d} pieces", .{pieces.len});
        for (pieces) |*p|
        {
            var h = share.Sha256.init(.{});
            var at = p.offset;
            while (at < p.offset + p.len)
            {
                const n: usize = @intCast(@min(buf.len, p.offset + p.len - at));
                try self.out[p.file].readAt(at, buf[0..n]);
                h.update(buf[0..n]);
                at += n;
            }
            var d: [32]u8 = undefined;
            h.final(&d);
            p.sha256 = d;
        }
        var next = self.rec;
        next.rank = self.cmd.rank;
        next.ranks = self.cmd.ranks;
        next.owners = self.cmd.owners;
        next.pieces = pieces;
        next.state = .verified;
        try writeRecordAs(next, self.models, ".share.next");
        // The loader opens the files alone on Windows.
        self.closeFiles();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ self.models, self.rec.model }, 0);
        const file = try mf.File.open(path);
        defer file.close();
        var st = try mf.openModel(gpa, path, file, null);
        defer st.deinit(gpa);
        const owner = try placement.decodeOwners(a, self.cmd.owners, self.cmd.ranks);
        if (owner.len != st.model.layers * st.model.experts)
        {
            return error.BadOwners;
        }
        _ = try mf.writeIndex(gpa, path, file, st.model, null, .{ .owner = owner, .rank = @intCast(self.cmd.rank), .next = true });
        self.next = next;
    }

    /// Puts the prepared share in place and frees the bytes that moved away; the ranks must be stopped.
    pub fn commit(self: *Move) !void
    {
        if (self.getPhase() != .prepared)
        {
            return error.NotPrepared;
        }
        const a = self.arena.allocator();
        const next = self.next.?;
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ self.models, self.rec.model }, 0);
        if (!plat.renameFile(try std.fmt.allocPrintSentinel(a, "{s}.tfsum.next", .{path}, 0), try std.fmt.allocPrintSentinel(a, "{s}.tfsum", .{path}, 0)))
        {
            return error.CannotPlaceIndex;
        }
        try writeRecordAs(next, self.models, ".share");
        plat.deleteFile(try std.fmt.allocPrintSentinel(a, "{s}.share.next", .{path}, 0));
        try self.openFiles();
        // Every byte outside the new pieces is freed: what moved away, and anything stale.
        var freed: u64 = 0;
        for (self.rec.files, 0..) |f, fi|
        {
            var at: u64 = 0;
            for (next.pieces) |pc|
            {
                if (pc.file != fi)
                {
                    continue;
                }
                try self.out[fi].punch(at, pc.offset - at);
                at = pc.offset + pc.len;
            }
            try self.out[fi].punch(at, f.bytes - at);
        }
        for (self.drops) |r|
        {
            freed += r.len;
        }
        for (self.out) |f|
        {
            f.sync();
        }
        self.closeFiles();
        self.rec = next;
        self.say("committed: rank {d} of {d}, {d:.2} GB held, {d:.2} GB freed", .{ next.rank, next.ranks, gb(next.heldBytes()), gb(freed) });
        self.setPhase(.committed);
    }

    /// The move as JSON, for a report.
    pub fn writeJson(self: *Move, a: std.mem.Allocator, out: *std.ArrayList(u8)) !void
    {
        try out.appendSlice(a, "{\"model\":");
        try proc.jsonString(a, out, self.rec.model);
        try out.print(a, ",\"step\":{d},\"rank\":{d},\"ranks\":{d},\"phase\":\"{t}\",\"done\":{d},\"total\":{d},\"peer\":{d},\"dashboard\":{d},\"hf\":{d},\"bad\":{d},\"unreachable\":{d},\"message\":", .{
            self.cmd.step, self.cmd.rank, self.cmd.ranks, self.getPhase(), self.done.load(.monotonic), self.total, self.from_peer.load(.monotonic), self.from_dashboard.load(.monotonic), self.from_hf.load(.monotonic), self.bad.load(.monotonic), self.unreachable_peers.load(.monotonic),
        });
        self.mutex.acquire();
        const msg = try a.dupe(u8, self.message_buf[0..self.message_len]);
        self.mutex.release();
        try proc.jsonString(a, out, msg);
        try out.append(a, '}');
    }
};

fn gb(n: u64) f64
{
    return @as(f64, @floatFromInt(n)) / 1e9;
}

/// Takes a download's bytes into a buffer, stopping once another source has the item.
const BufSink = struct {
    buf: []u8,
    at: usize = 0,
    cancel: swarm.Cancel,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
    {
        const self: *BufSink = @ptrCast(@alignCast(ctx));
        if (bytes.len > self.buf.len - self.at)
        {
            return error.TooLong;
        }
        @memcpy(self.buf[self.at..][0..bytes.len], bytes);
        self.at += bytes.len;
        if (self.cancel.cancelled())
        {
            return error.Cancelled;
        }
    }
};

/// Copies a piece frame (file, offset, data), which must fall inside range `r`, into `dst` (r's bytes).
pub fn copyPiece(body: []const u8, r: share.Range, dst: []u8) !u64
{
    if (body.len < 12)
    {
        return error.BadPiece;
    }
    const f = std.mem.readInt(u32, body[0..4], .little);
    const at = std.mem.readInt(u64, body[4..12], .little);
    const data = body[12..];
    if (f != r.file or at < r.offset or at + data.len > r.offset + r.len)
    {
        return error.BadPiece;
    }
    @memcpy(dst[@intCast(at - r.offset)..][0..data.len], data);
    return data.len;
}

/// An empty share for a node joining one (TASK-57), checked as a share command is.
fn joinRecord(a: std.mem.Allocator, models: []const u8, cmd: Command, folder: bool) !share.Record
{
    _ = models;
    if (!fetch.validRepo(cmd.repo) or !fetch.validCommit(cmd.revision) or cmd.files.len == 0 or cmd.files.len > mf.max_shards + 64)
    {
        return error.BadCommand;
    }
    const files = try a.alloc(share.FileEntry, cmd.files.len);
    for (cmd.files, files) |f, *e|
    {
        if (!proc.validModelName(f.name) or (!folder and !std.mem.endsWith(u8, f.name, ".gguf")))
        {
            return error.BadCommand;
        }
        e.* = .{ .name = f.name, .bytes = f.bytes, .hash = try share.Hash.parse(f.hash) };
    }
    if (!folder and !std.mem.eql(u8, files[0].name, cmd.model))
    {
        return error.BadCommand;
    }
    return .{ .model = cmd.model, .repo = cmd.repo, .revision = cmd.revision, .rank = cmd.rank, .ranks = cmd.ranks, .files = files, .pieces = &.{}, .state = .fetching, .owners = cmd.owners };
}

/// Writes a record as `{models}/{model}{ext}`.
fn writeRecordAs(r: share.Record, models: []const u8, ext: []const u8) !void
{
    const gpa = std.heap.smp_allocator;
    var w: std.Io.Writer.Allocating = .init(gpa);
    defer w.deinit();
    try r.write(&w.writer);
    const dst = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}{s}", .{ models, r.model, ext }, 0);
    defer gpa.free(dst);
    const tmp = try std.fmt.allocPrintSentinel(gpa, "{s}.{d}.tmp", .{ dst, plat.pid() }, 0);
    defer gpa.free(tmp);
    if (!plat.replaceFile(tmp, dst, w.written()))
    {
        return error.CannotWriteRecord;
    }
}

/// The path of file `file` of a share, as the engine opens it.
pub fn sharePath(a: std.mem.Allocator, models: []const u8, rec: share.Record, file: u32) ![:0]u8
{
    if (std.mem.endsWith(u8, rec.model, ".gguf"))
    {
        return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, rec.files[file].name }, 0);
    }
    return std.fmt.allocPrintSentinel(a, "{s}/{s}/{s}", .{ models, rec.model, rec.files[file].name }, 0);
}

/// Sends `len` bytes at `offset` of an open file as piece frames through `send`.
pub fn sendRange(f: mf.File, file: u32, offset: u64, len: u64, frame: []u8, ctx: anytype, comptime send: fn (@TypeOf(ctx), []const u8) anyerror!void) !void
{
    var at = offset;
    while (at < offset + len)
    {
        const n: usize = @intCast(@min(frame.len - 12, offset + len - at));
        std.mem.writeInt(u32, frame[0..4], file, .little);
        std.mem.writeInt(u64, frame[4..12], at, .little);
        try f.readAt(at, frame[12..][0..n]);
        try send(ctx, frame[0 .. 12 + n]);
        at += n;
    }
}

/// Bytes this node's peer server has sent, for its report.
pub var served: std.atomic.Value(u64) = .init(0);

var serve_models: []const u8 = "";
var serve_secret: []const u8 = "";

/// Serves peers on `lfd` until the process ends; each link on its own thread.
pub fn servePeers(lfd: sock.Fd, models: []const u8, secret: []const u8) void
{
    serve_models = models;
    serve_secret = secret;
    while (true)
    {
        const got = sock.acceptFrom(lfd) orelse continue;
        const t = std.Thread.spawn(.{}, acceptedPeer, .{ got.fd, got.addr }) catch
        {
            sock.close(got.fd);
            continue;
        };
        t.detach();
    }
}

fn linkSend(link: *auth.Link, bytes: []const u8) anyerror!void
{
    try link.send(.piece, bytes);
}

/// A connection to the peer port: a peer asking for pieces, or one this node asked to dial back (TASK-59).
fn acceptedPeer(fd: sock.Fd, addr: u32) void
{
    var ip: [16]u8 = undefined;
    const from = proc.formatIp4(addr, &ip);
    var head: [6]u8 = undefined;
    if (!peerlink.readExact(fd, &head, 10_000))
    {
        sock.close(fd);
        return;
    }
    if (peerlink.isPrefaceStart(&head))
    {
        const pre = peerlink.prefaceAfter(fd, head, 3000) orelse
        {
            sock.close(fd);
            return;
        };
        return peerlink.onPreface(fd, pre);
    }
    defer sock.close(fd);
    const gpa = std.heap.smp_allocator;
    var link = auth.Link.init(gpa, fd, false) catch return;
    defer link.deinit(gpa);
    @memcpy(link.buf[0..head.len], &head);
    link.len = head.len;
    serveLink(&link, from);
}

/// Serves a peer on a connection this node dialed, after naming itself (reversal or punching).
pub fn serveFd(fd: sock.Fd) void
{
    defer sock.close(fd);
    const gpa = std.heap.smp_allocator;
    var link = auth.Link.init(gpa, fd, false) catch return;
    defer link.deinit(gpa);
    serveLink(&link, "a connection this node dialed");
}

/// The UDP endpoint's new streams; each is served on its own thread.
pub fn acceptUdp(ctx: ?*anyopaque, conn: *udp.Conn) void
{
    _ = ctx;
    const t = std.Thread.spawn(.{}, udpPeer, .{conn}) catch
    {
        conn.close();
        return;
    };
    t.detach();
}

fn udpPeer(conn: *udp.Conn) void
{
    defer conn.close();
    const gpa = std.heap.smp_allocator;
    var link = auth.Link.init(gpa, sock.invalid, false) catch return;
    defer link.deinit(gpa);
    link.pipe = conn.pipe();
    var ip: [16]u8 = undefined;
    var buf: [40]u8 = undefined;
    serveLink(&link, std.fmt.bufPrint(&buf, "{s}:{d} over UDP", .{ proc.formatIp4(conn.peer.ip, &ip), conn.peer.port }) catch "UDP");
}

fn serveLink(link: *auth.Link, from: []const u8) void
{
    const gpa = std.heap.smp_allocator;
    var name_buf: [64]u8 = undefined;
    const name = auth.handshakePeerServer(link, serve_secret, &name_buf) catch |err|
    {
        std.debug.print("node: refused a peer link from {s}: {t}\n", .{ from, err });
        return;
    };
    std.debug.print("node: peer {s} linked from {s}\n", .{ name, from });
    const frame = gpa.alloc(u8, 12 + chunk) catch return;
    defer gpa.free(frame);
    var client: ?fetch.Client = null;
    defer if (client) |*c|
    {
        c.deinit();
    };
    while (true)
    {
        const f = (link.recv(120_000) catch return) orelse return;
        if (f.kind != .get)
        {
            return;
        }
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const answer = servePiece(arena.allocator(), link, serve_models, f.body, frame, &client) catch |err|
        {
            var buf: [96]u8 = undefined;
            link.send(.answer, std.fmt.bufPrint(&buf, "{{\"error\":\"{t}\"}}", .{err}) catch "{}") catch return;
            continue;
        };
        link.send(.answer, answer) catch return;
    }
}

/// Streams what Hugging Face sends as piece frames, hashing it on the way.
const HfFrames = struct {
    link: *auth.Link,
    frame: []u8,
    file: u32,
    at: u64,
    fill: usize = 0,
    h: share.Sha256 = .init(.{}),
    corrupt: bool = false,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
    {
        const self: *HfFrames = @ptrCast(@alignCast(ctx));
        var i: usize = 0;
        while (i < bytes.len)
        {
            const n = @min(bytes.len - i, self.frame.len - 12 - self.fill);
            const dst = self.frame[12 + self.fill ..][0..n];
            @memcpy(dst, bytes[i..][0..n]);
            if (self.corrupt)
            {
                dst[0] ^= 0xff;
                self.corrupt = false;
            }
            self.h.update(dst);
            self.fill += n;
            i += n;
            if (self.fill == self.frame.len - 12)
            {
                try self.flush();
            }
        }
    }

    fn flush(self: *HfFrames) !void
    {
        if (self.fill == 0)
        {
            return;
        }
        std.mem.writeInt(u32, self.frame[0..4], self.file, .little);
        std.mem.writeInt(u64, self.frame[4..12], self.at, .little);
        try self.link.send(.piece, self.frame[0 .. 12 + self.fill]);
        self.at += self.fill;
        self.fill = 0;
    }
};

/// Fetches a public file's range from Hugging Face for a peer and sends it on (TASK-59).
fn serveHf(a: std.mem.Allocator, link: *auth.Link, g: Get, ask: HfAsk, frame: []u8, client: *?fetch.Client) ![]const u8
{
    if (!fetch.validRepo(ask.repo) or !fetch.validCommit(ask.revision) or !fetch.validRepoFile(ask.path))
    {
        return error.BadAsk;
    }
    if (g.len == 0 or g.len > max_hf_get)
    {
        return error.BadAsk;
    }
    if (client.* == null)
    {
        client.* = try fetch.Client.init();
    }
    const u = try fetch.resolveUrl(a, ask.repo, ask.revision, ask.path);
    var w: HfFrames = .{ .link = link, .frame = frame, .file = g.file, .at = g.offset, .corrupt = helper_corrupt };
    _ = client.*.?.get(a, u, .{ .offset = g.offset, .len = g.len }, null, .{ .ctx = &w, .write = HfFrames.write }) catch |err|
    {
        // A failed request can leave the connection mid-answer.
        client.*.?.deinit();
        client.* = null;
        return err;
    };
    try w.flush();
    _ = served.fetchAdd(g.len, .monotonic);
    var d: [32]u8 = undefined;
    w.h.final(&d);
    return std.fmt.allocPrint(a, "{{\"ok\":true,\"sha256\":\"{s}\"}}", .{std.fmt.bytesToHex(d, .lower)});
}

/// Sends the asked bytes if they are in this node's verified share, or fetches them for the peer; returns the answer.
fn servePiece(a: std.mem.Allocator, link: *auth.Link, models: []const u8, body: []const u8, frame: []u8, client: *?fetch.Client) ![]const u8
{
    const g = try std.json.parseFromSliceLeaky(Get, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    if (!proc.validModelName(g.model))
    {
        return error.BadModel;
    }
    if (g.hf) |ask|
    {
        return serveHf(a, link, g, ask, frame, client);
    }
    const rec = share_node.readRecord(a, models, g.model) orelse return error.NoShare;
    if (rec.state != .verified)
    {
        return error.NotVerified;
    }
    if (g.file >= rec.files.len or g.len == 0 or !rec.covers(g.file, g.offset, g.len))
    {
        return error.NotHeld;
    }
    const f = try mf.File.openSingle(try sharePath(a, models, rec, g.file));
    defer f.close();
    try sendRange(f, g.file, g.offset, g.len, frame, link, linkSend);
    _ = served.fetchAdd(g.len, .monotonic);
    return "{\"ok\":true}";
}

test "a moved share keeps what it held, gains what arrived, and loses what moved away" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const have = [_]share.Piece{ .{ .file = 0, .offset = 0, .len = 100 }, .{ .file = 0, .offset = 300, .len = 100 }, .{ .file = 1, .offset = 0, .len = 10 } };
    const add = [_]share.Range{ .{ .file = 0, .offset = 100, .len = 50 }, .{ .file = 0, .offset = 500, .len = 20 } };
    const drop = [_]share.Range{ .{ .file = 0, .offset = 320, .len = 30 }, .{ .file = 0, .offset = 390, .len = 10 } };
    const got = try share_node.pieceUnion(a, &have, &add, &drop, 2);
    const want = [_][3]u64{ .{ 0, 0, 150 }, .{ 0, 300, 20 }, .{ 0, 350, 40 }, .{ 0, 500, 20 }, .{ 1, 0, 10 } };
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g|
    {
        try std.testing.expectEqual(w[0], g.file);
        try std.testing.expectEqual(w[1], g.offset);
        try std.testing.expectEqual(w[2], g.len);
    }
}
