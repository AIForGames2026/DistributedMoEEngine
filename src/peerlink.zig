//! How a node reaches a peer (TASK-59): it tries each way in turn and keeps the first that
//! carries data; the mover then times the ways that work and uses the fastest. UDP first, then direct TCP, then the peer dialing back (connection
//! reversal), then both dialing at once (TCP hole punching), then Tailscale. The dashboard
//! is the meeting point: a `meet` frame through it tells the peer to punch, dial or wait.
//! The dashboard's copy and Hugging Face stay as the swarm's other sources.
const std = @import("std");
const auth = @import("auth.zig");
const sock = @import("sock.zig");
const plat = @import("plat.zig");
const udp = @import("udp.zig");
const netaddr = @import("netaddr.zig");
const tcp = @import("transport/tcp.zig");
const proc = @import("proc.zig");

pub const Rung = enum(u8) { udp = 0, tcp = 1, reverse = 2, punch = 3, tailscale = 4, none = 5 };

/// Where a peer is reached, as the dashboard sends it in a move.
pub const Source = struct {
    name: []const u8,
    host: []const u8,
    port: u16,
    /// The peer's own addresses, the address the dashboard sees its link from, the one
    /// its UDP packets come from (ip:port), and its Tailscale address.
    addrs: []const []const u8 = &.{},
    public: []const u8 = "",
    udp: []const u8 = "",
    ts: []const u8 = "",
    /// The operator trusts this peer, so what it sends skips its hash check.
    trusted: bool = false,
};

/// The node's UDP endpoint, on the same port number as its TCP peer server.
pub var endpoint: ?*udp.Endpoint = null;
pub var my_port: u16 = 0;
pub var my_name: []const u8 = "";
/// The node secret, for links this node opens outside a move (helpers, TASK-59).
pub var my_secret: []const u8 = "";
/// Rungs a test option turned off, one bit each.
pub var blocked: u8 = 0;
/// Sends a `meet` frame to the dashboard; null where there is no dashboard link.
pub var meet: ?*const fn (body: []const u8) anyerror!void = null;
/// Serves a peer on a TCP connection this node dialed (reversal or punching).
pub var serve_fd: ?*const fn (fd: sock.Fd) void = null;

/// Where this node keeps each peer's best way and speed between runs; empty keeps them in memory only.
pub var memory_path: []const u8 = "";
/// `at` is when the whole trial last ran for that peer, in Unix seconds.
pub const Path = struct { rung: Rung, rate: f64, at: i64 = 0 };
/// A remembered way older than this gets a full start, in case a better one has appeared.
pub const path_max_age_s: i64 = 24 * 60 * 60;
var mem_mutex: plat.Mutex = .{};
var mem_loaded = false;
var mem: std.StringHashMapUnmanaged(Path) = .empty;

/// The way that measured fastest to `name` last time, and its speed in bytes a second.
pub fn recall(name: []const u8) ?Path
{
    mem_mutex.acquire();
    defer mem_mutex.release();
    loadMemory();
    return mem.get(name);
}

/// Keeps the way that measured fastest to `name`, for the next link to start there. `trial` says
/// the whole trial picked it; a check of the remembered way keeps the old trial's time.
pub fn remember(name: []const u8, rung: Rung, rate: f64, trial: bool) void
{
    const gpa = std.heap.smp_allocator;
    mem_mutex.acquire();
    defer mem_mutex.release();
    loadMemory();
    const now = plat.unixNow();
    if (mem.getPtr(name)) |p|
    {
        p.* = .{ .rung = rung, .rate = rate, .at = if (trial) now else p.at };
    }
    else
    {
        const key = gpa.dupe(u8, name) catch return;
        mem.put(gpa, key, .{ .rung = rung, .rate = rate, .at = if (trial) now else 0 }) catch return;
    }
    saveMemory();
}

/// Forgets every peer's way, so the next links run the whole trial (the dashboard's refresh).
pub fn forgetAll() void
{
    const gpa = std.heap.smp_allocator;
    mem_mutex.acquire();
    defer mem_mutex.release();
    loadMemory();
    var it = mem.keyIterator();
    while (it.next()) |k|
    {
        gpa.free(k.*);
    }
    mem.clearRetainingCapacity();
    saveMemory();
}

/// Forgets `name`'s way, after it stopped working.
pub fn forget(name: []const u8) void
{
    mem_mutex.acquire();
    defer mem_mutex.release();
    loadMemory();
    if (mem.remove(name))
    {
        saveMemory();
    }
}

fn loadMemory() void
{
    if (mem_loaded)
    {
        return;
    }
    mem_loaded = true;
    if (memory_path.len == 0)
    {
        return;
    }
    const gpa = std.heap.smp_allocator;
    const text = proc.readSmall(gpa, memory_path) orelse return;
    defer gpa.free(text);
    var lines = std.mem.tokenizeAny(u8, text, "\r\n");
    while (lines.next()) |line|
    {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const name = f.next() orelse continue;
        const rung = std.meta.stringToEnum(Rung, f.next() orelse continue) orelse continue;
        const rate = std.fmt.parseFloat(f64, f.next() orelse continue) catch continue;
        // A line without a time is from before the daily full start, so it counts as old.
        const at = std.fmt.parseInt(i64, f.next() orelse "0", 10) catch 0;
        if (!auth.validName(name) or rung == .none or !(rate >= 0))
        {
            continue;
        }
        const key = gpa.dupe(u8, name) catch return;
        mem.put(gpa, key, .{ .rung = rung, .rate = rate, .at = at }) catch return;
    }
}

fn saveMemory() void
{
    if (memory_path.len == 0)
    {
        return;
    }
    const gpa = std.heap.smp_allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    var it = mem.iterator();
    while (it.next()) |e|
    {
        out.print(gpa, "{s} {t} {d:.0} {d}\n", .{ e.key_ptr.*, e.value_ptr.rung, e.value_ptr.rate, e.value_ptr.at }) catch return;
    }
    const tmp = std.fmt.allocPrintSentinel(gpa, "{s}.tmp", .{memory_path}, 0) catch return;
    defer gpa.free(tmp);
    const dst = gpa.dupeSentinel(u8, memory_path, 0) catch return;
    defer gpa.free(dst);
    _ = plat.replaceFile(tmp, dst, out.items);
}

pub const preface_reverse = "TFREV";
pub const preface_punch = "TFPUN";

/// Parses a `--block-rungs` list such as "udp,tcp".
pub fn parseBlocked(text: []const u8) !u8
{
    var mask: u8 = 0;
    var it = std.mem.tokenizeScalar(u8, text, ',');
    while (it.next()) |w|
    {
        const r = std.meta.stringToEnum(Rung, w) orelse return error.UnknownRung;
        mask |= @as(u8, 1) << @intCast(@intFromEnum(r));
    }
    return mask;
}

pub const Peer = struct {
    link: auth.Link,
    fd: sock.Fd = sock.invalid,
    conn: ?*udp.Conn = null,
    rung: Rung,
    /// The address it was reached on, for the log.
    via: [24]u8 = @splat(0),
    via_len: usize = 0,

    pub fn close(self: *Peer, gpa: std.mem.Allocator) void
    {
        self.link.deinit(gpa);
        if (self.fd != sock.invalid)
        {
            sock.close(self.fd);
        }
        if (self.conn) |c|
        {
            c.close();
        }
        gpa.destroy(self);
    }

    pub fn viaText(self: *const Peer) []const u8
    {
        return self.via[0..self.via_len];
    }
};

/// What each rung tried, for the log line once a link is made or every rung failed.
pub const Notes = struct {
    buf: [400]u8 = undefined,
    len: usize = 0,

    fn add(self: *Notes, comptime fmt: []const u8, args: anytype) void
    {
        const t = std.fmt.bufPrint(self.buf[self.len..], fmt, args) catch return;
        self.len += t.len;
    }

    pub fn text(self: *const Notes) []const u8
    {
        return self.buf[0..self.len];
    }
};

/// Links to `src`, trying rungs from `from` on; each failure is noted.
pub fn connect(gpa: std.mem.Allocator, src: Source, secret: []const u8, name: []const u8, from: Rung, notes: *Notes) !*Peer
{
    var r = @intFromEnum(from);
    while (r < @intFromEnum(Rung.none)) : (r += 1)
    {
        const rung: Rung = @enumFromInt(r);
        if (blocked & (@as(u8, 1) << @intCast(r)) != 0)
        {
            notes.add("{t} blocked; ", .{rung});
            continue;
        }
        const p = gpa.create(Peer) catch return error.OutOfMemory;
        p.* = .{ .link = undefined, .rung = rung };
        tryRung(gpa, p, src) catch |err|
        {
            notes.add("{t} failed ({t}); ", .{ rung, err });
            gpa.destroy(p);
            continue;
        };
        auth.handshakePeerClient(&p.link, secret, name) catch |err|
        {
            notes.add("{t} via {s} refused the handshake ({t}); ", .{ rung, p.viaText(), err });
            p.close(gpa);
            continue;
        };
        notes.add("{t} via {s}", .{ rung, p.viaText() });
        return p;
    }
    return error.PeerUnreachable;
}

fn setText(p: *Peer, t: []const u8) void
{
    const n = @min(t.len, p.via.len);
    @memcpy(p.via[0..n], t[0..n]);
    p.via_len = n;
}

fn setVia(p: *Peer, ip: u32, port: u16) void
{
    var ib: [16]u8 = undefined;
    const t = std.fmt.bufPrint(&p.via, "{s}:{d}", .{ proc.formatIp4(ip, &ib), port }) catch "";
    p.via_len = t.len;
}

fn useFd(gpa: std.mem.Allocator, p: *Peer, fd: sock.Fd) !void
{
    p.fd = fd;
    p.link = auth.Link.init(gpa, fd, true) catch |err|
    {
        sock.close(fd);
        p.fd = sock.invalid;
        return err;
    };
}

/// The peer's addresses for a rung: its own (without Tailscale's), its host and its public one.
fn directHosts(a: std.mem.Allocator, src: Source) ![]u32
{
    var out: std.ArrayList(u32) = .empty;
    const all = [_][]const []const u8{ src.addrs, &.{ src.host, src.public } };
    for (all) |list|
    {
        for (list) |t|
        {
            const ip = tcp.parseIp4(t) catch continue;
            if (ip == 0 or netaddr.isTailscale(ip) or std.mem.indexOfScalar(u32, out.items, ip) != null)
            {
                continue;
            }
            try out.append(a, ip);
        }
    }
    return out.items;
}

fn parseHostPort(t: []const u8) ?udp.Addr
{
    const colon = std.mem.lastIndexOfScalar(u8, t, ':') orelse return null;
    const ip = tcp.parseIp4(t[0..colon]) catch return null;
    const port = std.fmt.parseInt(u16, t[colon + 1 ..], 10) catch return null;
    return .{ .ip = ip, .port = port };
}

fn askMeet(peer: []const u8, mode: []const u8) !void
{
    const send = meet orelse return error.NoDashboard;
    var buf: [160]u8 = undefined;
    try send(try std.fmt.bufPrint(&buf, "{{\"peer\":\"{s}\",\"mode\":\"{s}\"}}", .{ peer, mode }));
}

fn tryRung(gpa: std.mem.Allocator, p: *Peer, src: Source) !void
{
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    switch (p.rung)
    {
        .udp =>
        {
            const ep = endpoint orelse return error.NoUdp;
            var addrs: std.ArrayList(udp.Addr) = .empty;
            for (try directHosts(a, src)) |ip|
            {
                try addrs.append(a, .{ .ip = ip, .port = src.port });
            }
            if (parseHostPort(src.udp)) |u|
            {
                try addrs.append(a, u);
            }
            // The peer punches toward this node meanwhile, so a NAT in front of it lets the syn in.
            askMeet(src.name, "udp") catch {};
            const c = try ep.dial(addrs.items, 2500);
            p.conn = c;
            p.link = auth.Link.init(gpa, sock.invalid, true) catch |err|
            {
                c.close();
                p.conn = null;
                return err;
            };
            p.link.pipe = c.pipe();
            setVia(p, c.peer.ip, c.peer.port);
        },
        .tcp =>
        {
            var last: anyerror = error.NoAddress;
            for (try directHosts(a, src)) |ip|
            {
                const fd = sock.connectWithin(ip, src.port, 1500) catch |err|
                {
                    last = err;
                    continue;
                };
                setVia(p, ip, src.port);
                return useFd(gpa, p, fd);
            }
            return last;
        },
        .reverse =>
        {
            const slot = try listen(src.name);
            defer unlisten(slot);
            try askMeet(src.name, "reverse");
            const fd = waitFor(slot, 4000) orelse return error.NoDialBack;
            setText(p, "dialed back");
            return useFd(gpa, p, fd);
        },
        .punch =>
        {
            const ip = tcp.parseIp4(src.public) catch return error.NoPublicAddress;
            const slot = try listen(src.name);
            defer unlisten(slot);
            try askMeet(src.name, "punch");
            const until = plat.monoNs() + 4 * std.time.ns_per_s;
            var last: anyerror = error.PunchFailed;
            while (plat.monoNs() < until)
            {
                if (waitFor(slot, 1)) |fd|
                {
                    setText(p, "punched, dialed back");
                    return useFd(gpa, p, fd);
                }
                const fd = sock.connectFrom(my_port, ip, src.port, 500) catch |err|
                {
                    last = err;
                    plat.sleepMs(100);
                    continue;
                };
                last = error.NoPreface;
                // Both ends name themselves on a punched connection, then the peer serves.
                writePreface(fd, preface_punch) catch
                {
                    sock.close(fd);
                    continue;
                };
                if (readPreface(fd, 1500)) |pre|
                {
                    if (std.mem.eql(u8, pre.kind, preface_punch) and std.mem.eql(u8, pre.name(), src.name))
                    {
                        setVia(p, ip, src.port);
                        return useFd(gpa, p, fd);
                    }
                }
                sock.close(fd);
            }
            return last;
        },
        .tailscale =>
        {
            var ips: std.ArrayList(u32) = .empty;
            for ([_][]const []const u8{ &.{src.ts}, src.addrs, &.{src.host} }) |list|
            {
                for (list) |t|
                {
                    const ip = tcp.parseIp4(t) catch continue;
                    if (netaddr.isTailscale(ip) and std.mem.indexOfScalar(u32, ips.items, ip) == null)
                    {
                        try ips.append(a, ip);
                    }
                }
            }
            var last: anyerror = error.NoTailscaleAddress;
            for (ips.items) |ip|
            {
                const fd = sock.connectWithin(ip, src.port, 3000) catch |err|
                {
                    last = err;
                    continue;
                };
                setVia(p, ip, src.port);
                return useFd(gpa, p, fd);
            }
            return last;
        },
        .none => return error.NoRung,
    }
}

pub const Preface = struct {
    kind: []const u8,
    name_buf: [64]u8,
    name_len: usize,

    pub fn name(self: *const Preface) []const u8
    {
        return self.name_buf[0..self.name_len];
    }
};

pub fn readExact(fd: sock.Fd, out: []u8, timeout_ms: c_int) bool
{
    var at: usize = 0;
    while (at < out.len)
    {
        const ready = sock.waitReadable(fd, timeout_ms) orelse return false;
        if (!ready)
        {
            return false;
        }
        const n = sock.recv(fd, out[at..]);
        if (n <= 0)
        {
            return false;
        }
        at += @intCast(n);
    }
    return true;
}

/// Reads a reversal or punching preface: the kind, then the dialer's name.
pub fn readPreface(fd: sock.Fd, timeout_ms: c_int) ?Preface
{
    var head: [6]u8 = undefined;
    if (!readExact(fd, &head, timeout_ms))
    {
        return null;
    }
    return prefaceAfter(fd, head, timeout_ms);
}

/// The rest of a preface whose first six bytes were read already; null if they are not one.
pub fn prefaceAfter(fd: sock.Fd, head: [6]u8, timeout_ms: c_int) ?Preface
{
    const kind: []const u8 = if (std.mem.eql(u8, head[0..5], preface_reverse)) preface_reverse else if (std.mem.eql(u8, head[0..5], preface_punch)) preface_punch else return null;
    var p: Preface = .{ .kind = kind, .name_buf = undefined, .name_len = head[5] };
    if (p.name_len == 0 or p.name_len > 63 or !readExact(fd, p.name_buf[0..p.name_len], timeout_ms) or !auth.validName(p.name()))
    {
        return null;
    }
    return p;
}

pub fn isPrefaceStart(head: []const u8) bool
{
    return head.len >= 5 and (std.mem.eql(u8, head[0..5], preface_reverse) or std.mem.eql(u8, head[0..5], preface_punch));
}

fn writePreface(fd: sock.Fd, kind: []const u8) !void
{
    var buf: [70]u8 = undefined;
    @memcpy(buf[0..5], kind);
    buf[5] = @intCast(my_name.len);
    @memcpy(buf[6..][0..my_name.len], my_name);
    try sock.sendAll(fd, buf[0 .. 6 + my_name.len]);
}

/// Connections a peer dials back, matched to the link waiting for that peer.
const Slot = struct {
    used: bool = false,
    name_buf: [64]u8 = undefined,
    name_len: usize = 0,
    fd: sock.Fd = sock.invalid,
};
var slots: [32]Slot = @splat(.{});
var slots_mutex: plat.Mutex = .{};
var slots_cond: plat.Cond = .{};

fn listen(name: []const u8) !usize
{
    slots_mutex.acquire();
    defer slots_mutex.release();
    for (&slots, 0..) |*s, i|
    {
        if (!s.used)
        {
            s.* = .{ .used = true, .name_len = name.len };
            @memcpy(s.name_buf[0..name.len], name);
            return i;
        }
    }
    return error.TooManyWaiting;
}

fn unlisten(i: usize) void
{
    slots_mutex.acquire();
    defer slots_mutex.release();
    if (slots[i].fd != sock.invalid)
    {
        sock.close(slots[i].fd);
    }
    slots[i] = .{};
}

fn waitFor(i: usize, timeout_ms: u32) ?sock.Fd
{
    slots_mutex.acquire();
    defer slots_mutex.release();
    const until = plat.monoNs() + @as(u64, timeout_ms) * std.time.ns_per_ms;
    while (slots[i].fd == sock.invalid)
    {
        const now = plat.monoNs();
        if (now >= until)
        {
            return null;
        }
        slots_cond.wait(&slots_mutex, @intCast(@min(100, (until - now) / std.time.ns_per_ms + 1)));
    }
    const fd = slots[i].fd;
    slots[i].fd = sock.invalid;
    return fd;
}

/// A connection to the peer port that began with a preface. A dial-back goes to the link
/// waiting for it; a punched one is answered, and served unless this node is the one asking.
pub fn onPreface(fd: sock.Fd, pre: Preface) void
{
    const punched = std.mem.eql(u8, pre.kind, preface_punch);
    if (punched)
    {
        writePreface(fd, preface_punch) catch
        {
            sock.close(fd);
            return;
        };
    }
    if (offer(pre.name(), fd))
    {
        return;
    }
    if (punched)
    {
        if (serve_fd) |f|
        {
            std.debug.print("node: punched through to peer {s}, on its connection\n", .{pre.name()});
            return f(fd);
        }
    }
    sock.close(fd);
}

/// Hands a connection a peer dialed back to the link waiting for it; false if none waits.
pub fn offer(name: []const u8, fd: sock.Fd) bool
{
    slots_mutex.acquire();
    defer slots_mutex.release();
    for (&slots) |*s|
    {
        if (s.used and s.fd == sock.invalid and std.mem.eql(u8, s.name_buf[0..s.name_len], name))
        {
            s.fd = fd;
            slots_cond.wakeAll();
            return true;
        }
    }
    return false;
}

/// What the dashboard forwards: the node that wants a link, and how to help it.
pub const Meet = struct {
    name: []const u8,
    mode: []const u8,
    port: u16,
    addrs: []const []const u8 = &.{},
    public: []const u8 = "",
    udp: []const u8 = "",
};

/// Acts on a `meet` from the dashboard on its own thread: punch, dial back, or punch over TCP.
pub fn onMeet(body: []const u8) void
{
    const copy = std.heap.smp_allocator.dupe(u8, body) catch return;
    const t = std.Thread.spawn(.{}, meetThread, .{copy}) catch
    {
        std.heap.smp_allocator.free(copy);
        return;
    };
    t.detach();
}

fn meetThread(body: []u8) void
{
    defer std.heap.smp_allocator.free(body);
    var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = std.json.parseFromSliceLeaky(Meet, a, body, .{ .ignore_unknown_fields = true }) catch return;
    if (!auth.validName(m.name))
    {
        return;
    }
    const src: Source = .{ .name = m.name, .host = "", .port = m.port, .addrs = m.addrs, .public = m.public };
    const hosts = directHosts(a, src) catch return;
    if (std.mem.eql(u8, m.mode, "udp"))
    {
        const ep = endpoint orelse return;
        var addrs: std.ArrayList(udp.Addr) = .empty;
        for (hosts) |ip|
        {
            addrs.append(a, .{ .ip = ip, .port = m.port }) catch return;
        }
        if (parseHostPort(m.udp)) |u|
        {
            addrs.append(a, u) catch return;
        }
        for (0..20) |_|
        {
            ep.punch(addrs.items, my_name);
            plat.sleepMs(150);
        }
    }
    else if (std.mem.eql(u8, m.mode, "reverse"))
    {
        for (hosts) |ip|
        {
            const fd = sock.connectWithin(ip, m.port, 2000) catch continue;
            writePreface(fd, preface_reverse) catch
            {
                sock.close(fd);
                continue;
            };
            var ib: [16]u8 = undefined;
            std.debug.print("node: dialed back to peer {s} at {s}\n", .{ m.name, proc.formatIp4(ip, &ib) });
            if (serve_fd) |f|
            {
                f(fd);
            }
            else
            {
                sock.close(fd);
            }
            return;
        }
        std.debug.print("node: could not dial back to peer {s}\n", .{m.name});
    }
    else if (std.mem.eql(u8, m.mode, "punch"))
    {
        const ip = tcp.parseIp4(m.public) catch return;
        const until = plat.monoNs() + 4 * std.time.ns_per_s;
        var last: anyerror = error.PunchFailed;
        while (plat.monoNs() < until)
        {
            const fd = sock.connectFrom(my_port, ip, m.port, 500) catch |err|
            {
                last = err;
                plat.sleepMs(100);
                continue;
            };
            writePreface(fd, preface_punch) catch
            {
                sock.close(fd);
                continue;
            };
            const pre = readPreface(fd, 1500);
            if (pre == null or !std.mem.eql(u8, pre.?.kind, preface_punch) or !std.mem.eql(u8, pre.?.name(), m.name))
            {
                last = error.NoPreface;
                sock.close(fd);
                continue;
            }
            std.debug.print("node: punched through to peer {s}\n", .{m.name});
            if (serve_fd) |f|
            {
                f(fd);
            }
            else
            {
                sock.close(fd);
            }
            return;
        }
        std.debug.print("node: could not punch through to peer {s} ({t})\n", .{ m.name, last });
    }
}

test "rungs parse from a list, and a dialed-back connection reaches the link waiting for it" {
    try std.testing.expectEqual(@as(u8, 0b101), try parseBlocked("udp,reverse"));
    try std.testing.expectError(error.UnknownRung, parseBlocked("carrier-pigeon"));
    const pair = try sock.socketPair();
    defer sock.close(pair[1]);
    const slot = try listen("n2");
    try std.testing.expect(!offer("n3", pair[0]));
    try std.testing.expect(offer("n2", pair[0]));
    const fd = waitFor(slot, 100) orelse return error.NotOffered;
    try std.testing.expectEqual(pair[0], fd);
    unlisten(slot);
    sock.close(fd);
}

test "a peer's best way is remembered, replaced and forgotten" {
    try std.testing.expect(recall("t-peer") == null);
    remember("t-peer", .reverse, 94e6, true);
    try std.testing.expectEqual(Rung.reverse, recall("t-peer").?.rung);
    const at = recall("t-peer").?.at;
    try std.testing.expect(at > 0);
    // A check keeps the trial's time, so the daily full start still comes.
    remember("t-peer", .reverse, 80e6, false);
    try std.testing.expectEqual(at, recall("t-peer").?.at);
    remember("t-peer", .tcp, 107e6, true);
    try std.testing.expectEqual(@as(f64, 107e6), recall("t-peer").?.rate);
    forget("t-peer");
    try std.testing.expect(recall("t-peer") == null);
    remember("t-peer", .udp, 1e6, true);
    forgetAll();
    try std.testing.expect(recall("t-peer") == null);
}
