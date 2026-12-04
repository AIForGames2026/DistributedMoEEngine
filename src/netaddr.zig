//! The machine's own IPv4 addresses and default gateway (TASK-59), which a node reports so
//! peers can try each way of reaching it, and the dashboard can see which nodes share a network.
const std = @import("std");
const c = std.c;
const is_windows = @import("builtin").os.tag == .windows;
const proc = @import("proc.zig");
const tcp = @import("transport/tcp.zig");

pub const Iface = struct {
    /// Network byte order, as sockets use.
    ip: u32,
    mask: u32,
};

/// Tailscale gives addresses in 100.64.0.0/10.
pub fn isTailscale(ip: u32) bool
{
    const b: [4]u8 = @bitCast(ip);
    return b[0] == 100 and b[1] & 0xC0 == 64;
}

pub fn isLoopback(ip: u32) bool
{
    const b: [4]u8 = @bitCast(ip);
    return b[0] == 127;
}

const Ifaddrs = extern struct {
    next: ?*Ifaddrs,
    name: [*:0]const u8,
    flags: c_uint,
    addr: ?*const c.sockaddr,
    netmask: ?*const c.sockaddr,
    ifu: ?*anyopaque,
    data: ?*anyopaque,
};
extern "c" fn getifaddrs(out: *?*Ifaddrs) c_int;
extern "c" fn freeifaddrs(list: ?*Ifaddrs) void;

const IpAddrRow = extern struct {
    addr: u32,
    index: u32,
    mask: u32,
    bcast: u32,
    reasm: u32,
    unused1: u16,
    kind: u16,
};
extern "iphlpapi" fn GetIpAddrTable(table: ?*anyopaque, size: *u32, order: i32) callconv(.winapi) u32;
const ForwardRow = extern struct {
    dest: u32,
    mask: u32,
    policy: u32,
    next_hop: u32,
    if_index: u32,
    kind: u32,
    proto: u32,
    age: u32,
    next_hop_as: u32,
    metric: [5]u32,
};
extern "iphlpapi" fn GetBestRoute(dest: u32, src: u32, row: *ForwardRow) callconv(.winapi) u32;

/// Every IPv4 address on the machine except loopback.
pub fn list(a: std.mem.Allocator) ![]Iface
{
    var out: std.ArrayList(Iface) = .empty;
    if (is_windows)
    {
        var size: u32 = 0;
        _ = GetIpAddrTable(null, &size, 0);
        if (size == 0)
        {
            return out.items;
        }
        const buf = try a.alignedAlloc(u8, .of(u32), size);
        if (GetIpAddrTable(buf.ptr, &size, 0) != 0)
        {
            return out.items;
        }
        const n = std.mem.readInt(u32, buf[0..4], .little);
        const rows: [*]const IpAddrRow = @ptrCast(@alignCast(buf[4..].ptr));
        for (rows[0..n]) |r|
        {
            if (r.addr != 0 and !isLoopback(r.addr))
            {
                try out.append(a, .{ .ip = r.addr, .mask = r.mask });
            }
        }
        return out.items;
    }
    var head: ?*Ifaddrs = null;
    if (getifaddrs(&head) != 0)
    {
        return out.items;
    }
    defer freeifaddrs(head);
    var it = head;
    while (it) |e| : (it = e.next)
    {
        const sa = e.addr orelse continue;
        if (sa.family != c.AF.INET or e.flags & 1 == 0)
        {
            continue;
        }
        const in: *const c.sockaddr.in = @ptrCast(@alignCast(sa));
        const mask: u32 = if (e.netmask) |m| @as(*const c.sockaddr.in, @ptrCast(@alignCast(m))).addr else 0;
        if (!isLoopback(in.addr))
        {
            try out.append(a, .{ .ip = in.addr, .mask = mask });
        }
    }
    return out.items;
}

/// The default gateway, 0 if there is none or it cannot be read.
pub fn gateway(a: std.mem.Allocator) u32
{
    if (is_windows)
    {
        var row: ForwardRow = undefined;
        const dest: u32 = @bitCast([4]u8{ 8, 8, 8, 8 });
        return if (GetBestRoute(dest, 0, &row) == 0) row.next_hop else 0;
    }
    const text = proc.readSmall(a, "/proc/net/route") orelse return 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    _ = lines.next();
    while (lines.next()) |line|
    {
        var f = std.mem.tokenizeAny(u8, line, " \t");
        _ = f.next() orelse continue;
        const dest = f.next() orelse continue;
        const gw = f.next() orelse continue;
        if (std.mem.eql(u8, dest, "00000000"))
        {
            // The kernel writes the address as a host-order hex word, which is the socket order here.
            return std.fmt.parseInt(u32, gw, 16) catch 0;
        }
    }
    return 0;
}

/// A machine's addresses and default gateway, as a node reports them.
pub const Net = struct {
    gw: u32 = 0,
    ifs: []const Iface = &.{},
    /// The address the dashboard sees the machine's link from; 0 if unknown.
    seen: u32 = 0,
};

/// Parses "a.b.c.d/bits".
pub fn parseNet(text: []const u8) ?Iface
{
    const slash = std.mem.indexOfScalar(u8, text, '/') orelse return null;
    const ip = tcp.parseIp4(text[0..slash]) catch return null;
    const bits = std.fmt.parseInt(u6, text[slash + 1 ..], 10) catch return null;
    if (bits > 32)
    {
        return null;
    }
    const host_order: u32 = if (bits == 0) 0 else ~@as(u32, 0) << @intCast(32 - @as(u32, bits));
    return .{ .ip = ip, .mask = std.mem.nativeToBig(u32, host_order) };
}

pub fn maskBits(mask: u32) u6
{
    return @intCast(@popCount(mask));
}

fn holds(ifc: Iface, ip: u32) bool
{
    return ifc.mask != 0 and ifc.ip & ifc.mask == ip & ifc.mask;
}

/// Whether two machines share a local network (TASK-59): the same gateway on the same subnet,
/// or one routes through the other (WSL2 behind its Windows host).
pub fn sameNetwork(x: Net, y: Net) bool
{
    for (x.ifs) |i|
    {
        if (y.gw == i.ip)
        {
            return true;
        }
    }
    for (y.ifs) |j|
    {
        if (x.gw == j.ip)
        {
            return true;
        }
    }
    if (x.gw == 0 or x.gw != y.gw)
    {
        return false;
    }
    // Only the subnet the gateway is on counts, so two machines' container bridges do not.
    for (x.ifs) |i|
    {
        if (!holds(i, x.gw))
        {
            continue;
        }
        for (y.ifs) |j|
        {
            if (i.mask != j.mask or !holds(j, x.gw))
            {
                continue;
            }
            // Many homes use the same gateway address, so the dashboard must see both behind one NAT or on that subnet.
            if (x.seen == 0 or y.seen == 0 or x.seen == y.seen or (holds(i, x.seen) and holds(j, y.seen)))
            {
                return true;
            }
        }
    }
    return false;
}

test "machines behind one gateway, or one behind another, share a network" {
    const n = struct
    {
        fn of(text: []const u8) Iface
        {
            return parseNet(text).?;
        }
        fn ip(text: []const u8) u32
        {
            return tcp.parseIp4(text) catch unreachable;
        }
    };
    const lan_gw = n.ip("192.168.1.1");
    const a: Net = .{ .gw = lan_gw, .ifs = &.{ n.of("192.168.1.20/24"), n.of("172.17.0.1/16"), n.of("172.28.64.1/20") } };
    const b: Net = .{ .gw = lan_gw, .ifs = &.{ n.of("192.168.1.30/24"), n.of("172.17.0.1/16") } };
    const wsl: Net = .{ .gw = n.ip("172.28.64.1"), .ifs = &.{n.of("172.28.70.5/20")} };
    const far: Net = .{ .gw = n.ip("10.0.0.1"), .ifs = &.{ n.of("10.0.0.7/24"), n.of("172.17.0.1/16") } };
    const other_lan: Net = .{ .gw = lan_gw, .ifs = &.{n.of("192.168.9.30/24")} };
    try std.testing.expect(sameNetwork(a, b));
    try std.testing.expect(sameNetwork(wsl, a));
    try std.testing.expect(sameNetwork(a, wsl));
    try std.testing.expect(!sameNetwork(a, far));
    try std.testing.expect(!sameNetwork(wsl, b));
    try std.testing.expect(!sameNetwork(a, other_lan));
    var home1 = a;
    var home2 = b;
    home1.seen = n.ip("203.0.113.5");
    home2.seen = n.ip("198.51.100.9");
    try std.testing.expect(!sameNetwork(home1, home2));
    home2.seen = home1.seen;
    try std.testing.expect(sameNetwork(home1, home2));
    home1.seen = n.ip("192.168.1.20");
    home2.seen = n.ip("192.168.1.30");
    try std.testing.expect(sameNetwork(home1, home2));
    try std.testing.expectEqual(@as(u6, 20), maskBits(n.of("1.2.3.4/20").mask));
}

test "the machine has an address list and sorts Tailscale's apart" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try list(arena.allocator());
    for (got) |i|
    {
        try std.testing.expect(!isLoopback(i.ip));
    }
    try std.testing.expect(isTailscale(@bitCast([4]u8{ 100, 122, 124, 37 })));
    try std.testing.expect(!isTailscale(@bitCast([4]u8{ 100, 200, 1, 1 })));
    _ = gateway(arena.allocator());
}
