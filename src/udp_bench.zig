//! `tfswarm udp-bench` (TASK-59): raw speed of the peer link's UDP streams against plain
//! TCP between two machines, with no disk or hashing in the way.
//!
//!   tfswarm udp-bench serve PORT SECRET_FILE
//!   tfswarm udp-bench get udp|tcp HOST PORT MB STREAMS SECRET_FILE [DROP_PPM]
const std = @import("std");
const udp = @import("udp.zig");
const sock = @import("sock.zig");
const plat = @import("plat.zig");
const auth = @import("auth.zig");
const tcp = @import("transport/tcp.zig");

const usage =
    \\usage: tfswarm udp-bench serve PORT SECRET_FILE
    \\       tfswarm udp-bench get udp|tcp HOST PORT MB STREAMS SECRET_FILE [DROP_PPM]
    \\
;

pub fn main(gpa: std.mem.Allocator, args: []const []const u8) !void
{
    if (args.len < 3)
    {
        std.debug.print(usage, .{});
        std.process.exit(2);
    }
    if (std.mem.eql(u8, args[0], "serve") and args.len == 3)
    {
        const port = try std.fmt.parseInt(u16, args[1], 10);
        const secret = try auth.loadSecret(gpa, args[2], "node secret");
        const ep = try udp.Endpoint.open(port, secret);
        ep.accept = acceptUdp;
        try ep.start();
        const lfd = try sock.listenTcp(0, port, 64);
        std.debug.print("udp-bench: serving on UDP and TCP port {d}\n", .{port});
        while (true)
        {
            const fd = sock.accept(lfd) orelse continue;
            const t = std.Thread.spawn(.{}, serveTcp, .{fd}) catch
            {
                sock.close(fd);
                continue;
            };
            t.detach();
        }
    }
    if (std.mem.eql(u8, args[0], "get") and args.len >= 7)
    {
        const use_udp = std.mem.eql(u8, args[1], "udp");
        const ip = try tcp.parseIp4(args[2]);
        const port = try std.fmt.parseInt(u16, args[3], 10);
        const mb = try std.fmt.parseInt(u64, args[4], 10);
        const streams = try std.fmt.parseInt(usize, args[5], 10);
        const secret = try auth.loadSecret(gpa, args[6], "node secret");
        const drop = if (args.len > 7) try std.fmt.parseInt(u32, args[7], 10) else 0;
        var ep: ?*udp.Endpoint = null;
        if (use_udp)
        {
            ep = try udp.Endpoint.open(0, secret);
            ep.?.drop_ppm = drop;
            try ep.?.start();
        }
        const each = (mb << 20) / streams;
        const threads = try gpa.alloc(std.Thread, streams);
        const results = try gpa.alloc(anyerror!void, streams);
        const t0 = plat.monoNs();
        for (threads, results) |*t, *r|
        {
            t.* = try std.Thread.spawn(.{}, getOne, .{ ep, ip, port, each, r });
        }
        for (threads) |t|
        {
            t.join();
        }
        const secs = @as(f64, @floatFromInt(plat.monoNs() - t0)) / 1e9;
        for (results) |r|
        {
            r catch |err|
            {
                std.debug.print("udp-bench: a stream failed: {t}\n", .{err});
                std.process.exit(1);
            };
        }
        const total = each * streams;
        std.debug.print("udp-bench: {s}, {d} stream{s}, {d} MB in {d:.2} s: {d:.0} MB/s\n", .{ args[1], streams, if (streams == 1) "" else "s", total >> 20, secs, @as(f64, @floatFromInt(total)) / 1e6 / secs });
        return;
    }
    std.debug.print(usage, .{});
    std.process.exit(2);
}

fn getOne(ep: ?*udp.Endpoint, ip: u32, port: u16, bytes: u64, result: *anyerror!void) void
{
    result.* = getOneInner(ep, ip, port, bytes);
}

fn getOneInner(ep: ?*udp.Endpoint, ip: u32, port: u16, bytes: u64) !void
{
    var req: [8]u8 = undefined;
    std.mem.writeInt(u64, &req, bytes, .little);
    var buf: [256 << 10]u8 = undefined;
    var got: u64 = 0;
    if (ep) |e|
    {
        const c = e.dial(&.{.{ .ip = ip, .port = port }}, 3000) catch |err|
        {
            std.debug.print("udp-bench: dial failed ({t})\n", .{err});
            return err;
        };
        defer c.close();
        try c.write(&req);
        while (got < bytes)
        {
            const n = (try c.read(&buf, 10_000)) orelse return error.Stalled;
            if (n == 0)
            {
                return error.Closed;
            }
            got += n;
        }
        var sb: [200]u8 = undefined;
        std.debug.print("udp-bench: client end: {s}\n", .{c.stats(&sb)});
        return;
    }
    const fd = try sock.connectWithin(ip, port, 3000);
    defer sock.close(fd);
    try sock.sendAll(fd, &req);
    while (got < bytes)
    {
        const n = sock.recv(fd, &buf);
        if (n <= 0)
        {
            return error.Closed;
        }
        got += @intCast(n);
    }
}

fn acceptUdp(ctx: ?*anyopaque, c: *udp.Conn) void
{
    _ = ctx;
    const t = std.Thread.spawn(.{}, serveUdp, .{c}) catch
    {
        c.close();
        return;
    };
    t.detach();
}

fn serveUdp(c: *udp.Conn) void
{
    defer c.close();
    var req: [8]u8 = undefined;
    var at: usize = 0;
    while (at < req.len)
    {
        const n = (c.read(req[at..], 10_000) catch return) orelse return;
        if (n == 0)
        {
            return;
        }
        at += n;
    }
    var left = std.mem.readInt(u64, &req, .little);
    var buf: [256 << 10]u8 = @splat(0x5A);
    while (left > 0)
    {
        const n: usize = @intCast(@min(left, buf.len));
        c.write(buf[0..n]) catch return;
        left -= n;
    }
    // Lets the last bytes reach the reader before the stream closes.
    var tail: [16]u8 = undefined;
    _ = c.read(&tail, 10_000) catch {};
    var sb: [200]u8 = undefined;
    std.debug.print("udp-bench: sender end: {s}\n", .{c.stats(&sb)});
}

fn serveTcp(fd: sock.Fd) void
{
    defer sock.close(fd);
    var req: [8]u8 = undefined;
    var at: usize = 0;
    while (at < req.len)
    {
        const n = sock.recv(fd, req[at..]);
        if (n <= 0)
        {
            return;
        }
        at += @intCast(n);
    }
    var left = std.mem.readInt(u64, &req, .little);
    var buf: [256 << 10]u8 = @splat(0x5A);
    while (left > 0)
    {
        const n: usize = @intCast(@min(left, buf.len));
        sock.sendAll(fd, buf[0..n]) catch return;
        left -= n;
    }
}
