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

pub const default_peer_port: u16 = 47320;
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
    sources: []const struct { name: []const u8, host: []const u8, port: u16 } = &.{},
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

/// What a peer is asked for over its link.
pub const Get = struct { model: []const u8, file: u32, offset: u64, len: u64 };

/// What a node asks the dashboard for over its link.
pub const Want = struct { model: []const u8, file: u32, offset: u64, len: u64, hf: bool = false };

const Peer = struct {
    fd: sock.Fd,
    link: auth.Link,
};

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
    /// 0 idle, 1 waiting for the dashboard's pieces, 2 done, 3 refused.
    want_state: std.atomic.Value(u8) = .init(0),
    want_file: u32 = 0,
    want_lo: u64 = 0,
    want_hi: u64 = 0,
    /// The dashboard's Hugging Face token, on its own machine.
    token: ?[]const u8 = null,
    peers: []?*Peer,
    dead: []bool,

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
        self.* = .{ .arena = .init(gpa), .models = "", .secret = "", .name = "", .folder = false, .rec = undefined, .paths = &.{}, .out = &.{}, .cmd = undefined, .incoming = &.{}, .drops = &.{}, .peers = &.{}, .dead = &.{} };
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
        self.peers = try a.alloc(?*Peer, cmd.sources.len);
        @memset(self.peers, null);
        self.dead = try a.alloc(bool, cmd.sources.len);
        @memset(self.dead, false);
        return self;
    }

    pub fn deinit(self: *Move, gpa: std.mem.Allocator) void
    {
        self.closeFiles();
        // Peers are made with their own allocator, so dropPeer frees them.
        for (0..self.peers.len) |i|
        {
            self.dropPeer(@intCast(i));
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
        const buf = std.heap.smp_allocator.alloc(u8, 4 << 20) catch return self.fail("out of memory", .{});
        defer std.heap.smp_allocator.free(buf);
        for (self.incoming) |u|
        {
            self.fetchUnit(u, buf) catch |err|
            {
                return self.fail("no source gave a unit that passes its check ({t})", .{err});
            };
        }
        self.prepare(buf) catch |err|
        {
            return self.fail("preparing the new share failed: {t}", .{err});
        };
        self.say("prepared: {d:.2} GB from peers, {d:.2} GB from the dashboard, {d:.2} GB from Hugging Face, {d} unit{s} failed a check", .{
            gb(self.from_peer.load(.monotonic)), gb(self.from_dashboard.load(.monotonic)), gb(self.from_hf.load(.monotonic)), self.bad.load(.monotonic), if (self.bad.load(.monotonic) == 1) "" else "s",
        });
        self.setPhase(.prepared);
    }

    /// Tries each source in turn until the unit's bytes on disk match its hash.
    fn fetchUnit(self: *Move, u: share.Unit, buf: []u8) !void
    {
        const n = u.bytes();
        if (u.from != share.no_source and !self.dead[u.from])
        {
            if (self.peerGet(u.from, u)) |_|
            {
                if (try self.check(u, buf))
                {
                    _ = self.from_peer.fetchAdd(n, .monotonic);
                    _ = self.done.fetchAdd(n, .monotonic);
                    return;
                }
            }
            else |err|
            {
                std.debug.print("move {s}: peer {s} did not give unit {d}: {t}\n", .{ self.rec.model, self.cmd.sources[u.from].name, u.key, err });
            }
        }
        if (self.want != null)
        {
            if (self.dashboardGet(u, false)) |_|
            {
                if (try self.check(u, buf))
                {
                    _ = self.from_dashboard.fetchAdd(n, .monotonic);
                    _ = self.done.fetchAdd(n, .monotonic);
                    return;
                }
            }
            else |_|
            {
            }
        }
        const got = if (self.cmd.gated) self.dashboardGet(u, true) else self.hfGet(u);
        if (got) |_|
        {
            if (try self.check(u, buf))
            {
                _ = self.from_hf.fetchAdd(n, .monotonic);
                _ = self.done.fetchAdd(n, .monotonic);
                return;
            }
            return error.HuggingFaceMismatch;
        }
        else |err|
        {
            return err;
        }
    }

    /// True if the unit's bytes on disk have its hash; counts it as bad otherwise.
    fn check(self: *Move, u: share.Unit, buf: []u8) !bool
    {
        const got = try share.hashUnit(self.out, u, buf);
        if (std.mem.eql(u8, &got, &u.sha256))
        {
            return true;
        }
        _ = self.bad.fetchAdd(1, .monotonic);
        std.debug.print("move {s}: unit {d} failed its check; trying the next source\n", .{ self.rec.model, u.key });
        return false;
    }

    fn peerFor(self: *Move, i: u16) !*Peer
    {
        if (self.peers[i]) |p|
        {
            return p;
        }
        const gpa = std.heap.smp_allocator;
        const s = self.cmd.sources[i];
        const fd = sock.connectWithin(try tcp.parseIp4(s.host), s.port, 3000) catch |err|
        {
            self.dead[i] = true;
            _ = self.unreachable_peers.fetchAdd(1, .monotonic);
            self.say("peer {s} at {s}:{d} cannot be reached ({t}); its units come from the next source", .{ s.name, s.host, s.port, err });
            return err;
        };
        errdefer sock.close(fd);
        const p = try gpa.create(Peer);
        errdefer gpa.destroy(p);
        p.* = .{ .fd = fd, .link = try auth.Link.init(gpa, fd, true) };
        errdefer p.link.deinit(gpa);
        auth.handshakePeerClient(&p.link, self.secret, self.name) catch |err|
        {
            self.dead[i] = true;
            _ = self.unreachable_peers.fetchAdd(1, .monotonic);
            self.say("peer {s} refused the link ({t}); its units come from the next source", .{ s.name, err });
            return err;
        };
        self.peers[i] = p;
        return p;
    }

    fn dropPeer(self: *Move, i: u16) void
    {
        const gpa = std.heap.smp_allocator;
        if (self.peers[i]) |p|
        {
            p.link.deinit(gpa);
            sock.close(p.fd);
            gpa.destroy(p);
        }
        self.peers[i] = null;
    }

    fn peerGet(self: *Move, i: u16, u: share.Unit) !void
    {
        const p = try self.peerFor(i);
        errdefer self.dropPeer(i);
        var body: [400]u8 = undefined;
        for (u.ranges) |r|
        {
            var w: std.Io.Writer = .fixed(&body);
            try w.writeAll("{\"model\":");
            try std.json.Stringify.value(self.rec.model, .{}, &w);
            try w.print(",\"file\":{d},\"offset\":{d},\"len\":{d}}}", .{ r.file, r.offset, r.len });
            try p.link.send(.get, w.buffered());
            var got: u64 = 0;
            while (true)
            {
                const f = (try p.link.recv(60_000)) orelse return error.PeerTimeout;
                switch (f.kind)
                {
                    .piece => got += try self.writePiece(f.body, r.file, r.offset, r.offset + r.len),
                    .answer =>
                    {
                        if (std.mem.indexOf(u8, f.body, "\"ok\":true") == null or got != r.len)
                        {
                            return error.PeerRefused;
                        }
                        break;
                    },
                    else => return error.BadFrame,
                }
            }
        }
    }

    /// Writes a piece frame (file, offset, data) that must fall in [lo, hi) of `file`; returns its length.
    fn writePiece(self: *Move, body: []const u8, file: u32, lo: u64, hi: u64) !u64
    {
        if (body.len < 12)
        {
            return error.BadPiece;
        }
        const f = std.mem.readInt(u32, body[0..4], .little);
        const at = std.mem.readInt(u64, body[4..12], .little);
        const data = body[12..];
        if (f != file or at < lo or at + data.len > hi)
        {
            return error.BadPiece;
        }
        try self.out[f].writeAt(at, data);
        return data.len;
    }

    fn dashboardGet(self: *Move, u: share.Unit, hf: bool) !void
    {
        const send = self.want orelse return error.NoDashboard;
        var body: [400]u8 = undefined;
        for (u.ranges) |r|
        {
            self.want_file = r.file;
            self.want_lo = r.offset;
            self.want_hi = r.offset + r.len;
            self.want_state.store(1, .release);
            var w: std.Io.Writer = .fixed(&body);
            try w.writeAll("{\"model\":");
            try std.json.Stringify.value(self.rec.model, .{}, &w);
            try w.print(",\"file\":{d},\"offset\":{d},\"len\":{d},\"hf\":{}}}", .{ r.file, r.offset, r.len, hf });
            try send(w.buffered());
            var waited: u32 = 0;
            while (self.want_state.load(.acquire) == 1)
            {
                if (waited > 30 * 60 * 1000)
                {
                    self.want_state.store(0, .release);
                    return error.DashboardTimeout;
                }
                plat.sleepMs(2);
                waited += 2;
            }
            if (self.want_state.swap(0, .acq_rel) != 2)
            {
                return error.DashboardRefused;
            }
        }
    }

    /// A piece the dashboard sent for the current `want`.
    pub fn putWanted(self: *Move, body: []const u8) !void
    {
        if (self.want_state.load(.acquire) != 1)
        {
            return error.NotExpecting;
        }
        _ = try self.writePiece(body, self.want_file, self.want_lo, self.want_hi);
    }

    /// The dashboard's answer that ends the current `want`.
    pub fn wantDone(self: *Move, body: []const u8) void
    {
        if (self.want_state.load(.acquire) == 1)
        {
            self.want_state.store(if (std.mem.indexOf(u8, body, "\"ok\":true") != null) 2 else 3, .release);
        }
    }

    fn hfGet(self: *Move, u: share.Unit) !void
    {
        var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for (u.ranges) |r|
        {
            const url = try fetch.resolveUrl(a, self.rec.repo, self.rec.revision, self.cmd.paths[r.file]);
            var w: FileSink = .{ .file = self.out[r.file], .at = r.offset };
            _ = try fetch.get(a, url, .{ .offset = r.offset, .len = r.len }, self.token, .{ .ctx = &w, .write = FileSink.write });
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

const FileSink = struct {
    file: share.SparseFile,
    at: u64,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
    {
        const self: *FileSink = @ptrCast(@alignCast(ctx));
        try self.file.writeAt(self.at, bytes);
        self.at += bytes.len;
    }
};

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

/// Serves peers on `lfd` until the process ends; each link on its own thread.
pub fn servePeers(lfd: sock.Fd, models: []const u8, secret: []const u8) void
{
    while (true)
    {
        const got = sock.acceptFrom(lfd) orelse continue;
        const t = std.Thread.spawn(.{}, servePeer, .{ got.fd, got.addr, models, secret }) catch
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

fn servePeer(fd: sock.Fd, addr: u32, models: []const u8, secret: []const u8) void
{
    defer sock.close(fd);
    const gpa = std.heap.smp_allocator;
    var link = auth.Link.init(gpa, fd, false) catch return;
    defer link.deinit(gpa);
    var name_buf: [64]u8 = undefined;
    var ip: [16]u8 = undefined;
    const name = auth.handshakePeerServer(&link, secret, &name_buf) catch |err|
    {
        std.debug.print("node: refused a peer link from {s}: {t}\n", .{ proc.formatIp4(addr, &ip), err });
        return;
    };
    std.debug.print("node: peer {s} linked from {s}\n", .{ name, proc.formatIp4(addr, &ip) });
    const frame = gpa.alloc(u8, 12 + chunk) catch return;
    defer gpa.free(frame);
    while (true)
    {
        const f = (link.recv(120_000) catch return) orelse return;
        if (f.kind != .get)
        {
            return;
        }
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        servePiece(arena.allocator(), &link, models, f.body, frame) catch |err|
        {
            var buf: [96]u8 = undefined;
            link.send(.answer, std.fmt.bufPrint(&buf, "{{\"error\":\"{t}\"}}", .{err}) catch "{}") catch return;
            continue;
        };
        link.send(.answer, "{\"ok\":true}") catch return;
    }
}

/// Sends the asked bytes if they are in this node's verified share.
fn servePiece(a: std.mem.Allocator, link: *auth.Link, models: []const u8, body: []const u8, frame: []u8) !void
{
    const g = try std.json.parseFromSliceLeaky(Get, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    if (!proc.validModelName(g.model))
    {
        return error.BadModel;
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
