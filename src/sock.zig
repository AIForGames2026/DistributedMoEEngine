//! Sockets for the server (`serve.zig`) and its live feed (`telemetry.zig`):
//! BSD sockets on Linux, Winsock on Windows (TASK-40). On Windows a loopback
//! socket pair stands in for the pipe between threads, since WSAPoll waits on sockets only.
const std = @import("std");
const c = std.c;
const is_windows = @import("builtin").os.tag == .windows;
const win32 = @import("win32.zig");
const ws = std.os.windows.ws2_32;

pub const Fd = if (is_windows) win32.SOCKET else c.fd_t;
pub const invalid: Fd = if (is_windows) win32.INVALID_SOCKET else -1;

pub const PollFd = if (is_windows) win32.WSAPOLLFD else c.pollfd;
pub const POLL_IN: i16 = if (is_windows) win32.POLLIN else c.POLL.IN;
pub const POLL_OUT: i16 = if (is_windows) 0x0010 else c.POLL.OUT;
pub const POLL_HUP: i16 = if (is_windows) 0x0002 else c.POLL.HUP;
pub const POLL_ERR: i16 = if (is_windows) 0x0001 else c.POLL.ERR;

extern "ws2_32" fn ioctlsocket(s: win32.SOCKET, cmd: c_long, arg: *c_ulong) callconv(.winapi) c_int;
const FIONBIO: c_long = @bitCast(@as(c_ulong, 0x8004667E));
const WSAEWOULDBLOCK = 10035;

/// 0 not started, 1 starting, 2 ready; threads that race the first wait for it.
var started = std.atomic.Value(u8).init(0);

fn startup() !void
{
    if (!is_windows)
    {
        return;
    }
    if (started.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null)
    {
        win32.startWinsock() catch |err|
        {
            started.store(0, .release);
            return err;
        };
        started.store(2, .release);
        return;
    }
    while (started.load(.acquire) != 2)
    {
        std.atomic.spinLoopHint();
    }
}

pub fn close(fd: Fd) void
{
    if (is_windows)
    {
        _ = win32.closesocket(fd);
        return;
    }
    _ = c.close(fd);
}

/// A listening TCP socket on `addr` (network byte order) and `port`.
pub fn listenTcp(addr: u32, port: u16, backlog: c_int) !Fd
{
    return listenTcpShared(addr, port, backlog, false);
}

/// As `listenTcp`; `shared` lets `connectFrom` dial out from the same port on Linux (TASK-59).
pub fn listenTcpShared(addr: u32, port: u16, backlog: c_int, shared: bool) !Fd
{
    try startup();
    if (is_windows)
    {
        const fd = win32.socket(ws.AF.INET, ws.SOCK.STREAM, ws.IPPROTO.TCP);
        if (fd == win32.INVALID_SOCKET)
        {
            return error.SystemResources;
        }
        errdefer close(fd);
        // No SO_REUSEADDR: on Windows it lets another socket take over a bound port.
        const sa: ws.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = addr };
        if (win32.bind(fd, &sa, @sizeOf(ws.sockaddr.in)) != 0)
        {
            return error.AddressInUse;
        }
        if (win32.listen(fd, backlog) != 0)
        {
            return error.SystemResources;
        }
        return fd;
    }
    const fd = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.CLOEXEC, 0);
    if (fd < 0)
    {
        return error.SystemResources;
    }
    errdefer _ = c.close(fd);
    const one: c_int = 1;
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.REUSEADDR, &one, @sizeOf(c_int));
    if (shared)
    {
        _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.REUSEPORT, &one, @sizeOf(c_int));
    }
    var sa: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = addr };
    if (c.bind(fd, @ptrCast(&sa), @sizeOf(c.sockaddr.in)) != 0)
    {
        return error.AddressInUse;
    }
    if (c.listen(fd, @intCast(backlog)) != 0)
    {
        return error.SystemResources;
    }
    return fd;
}

extern "ws2_32" fn getsockopt(s: win32.SOCKET, level: c_int, name: c_int, value: *anyopaque, len: *c_int) callconv(.winapi) c_int;

/// Connects to `addr` (network byte order) and `port`, giving up after `timeout_ms`, as for a peer
/// behind NAT whose packets go nowhere (TASK-57). The socket blocks again once connected.
pub fn connectWithin(addr: u32, port: u16, timeout_ms: c_int) !Fd
{
    try startup();
    if (is_windows)
    {
        const fd = win32.socket(ws.AF.INET, ws.SOCK.STREAM, ws.IPPROTO.TCP);
        if (fd == win32.INVALID_SOCKET)
        {
            return error.SystemResources;
        }
        errdefer close(fd);
        var one: c_ulong = 1;
        _ = ioctlsocket(fd, FIONBIO, &one);
        const sa: ws.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = addr };
        if (win32.connect(fd, &sa, @sizeOf(ws.sockaddr.in)) != 0 and win32.WSAGetLastError() != WSAEWOULDBLOCK)
        {
            return error.ConnectionRefused;
        }
        var pfd = [1]PollFd{.{ .fd = fd, .events = POLL_OUT, .revents = 0 }};
        if (win32.WSAPoll(&pfd, 1, timeout_ms) <= 0 or pfd[0].revents & POLL_OUT == 0)
        {
            return error.ConnectTimeout;
        }
        var soerr: c_int = 0;
        var len: c_int = @sizeOf(c_int);
        if (getsockopt(fd, ws.SOL.SOCKET, ws.SO.ERROR, &soerr, &len) != 0 or soerr != 0)
        {
            return error.ConnectionRefused;
        }
        var zero: c_ulong = 0;
        _ = ioctlsocket(fd, FIONBIO, &zero);
        const nd: c_int = 1;
        _ = win32.setsockopt(fd, ws.IPPROTO.TCP, ws.TCP.NODELAY, &nd, @sizeOf(c_int));
        return fd;
    }
    const fd = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.CLOEXEC | c.SOCK.NONBLOCK, 0);
    if (fd < 0)
    {
        return error.SystemResources;
    }
    errdefer _ = c.close(fd);
    var sa: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = addr };
    if (c.connect(fd, @ptrCast(&sa), @sizeOf(c.sockaddr.in)) != 0 and c._errno().* != @intFromEnum(c.E.INPROGRESS))
    {
        return error.ConnectionRefused;
    }
    var pfd = [1]PollFd{.{ .fd = fd, .events = POLL_OUT, .revents = 0 }};
    if (c.poll(&pfd, 1, timeout_ms) <= 0)
    {
        return error.ConnectTimeout;
    }
    var soerr: c_int = 0;
    var len: c.socklen_t = @sizeOf(c_int);
    if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, @ptrCast(&soerr), &len) != 0 or soerr != 0)
    {
        return error.ConnectionRefused;
    }
    const flags = c.fcntl(fd, c.F.GETFL);
    _ = c.fcntl(fd, c.F.SETFL, flags & ~@as(c_int, @bitCast(c.O{ .NONBLOCK = true })));
    const nd: c_int = 1;
    _ = c.setsockopt(fd, c.IPPROTO.TCP, c.TCP.NODELAY, &nd, @sizeOf(c_int));
    return fd;
}

/// The port a socket is bound to, as for one listening on port 0.
pub fn localPort(fd: Fd) ?u16
{
    if (is_windows)
    {
        var sa: ws.sockaddr.in = undefined;
        var len: c_int = @sizeOf(ws.sockaddr.in);
        if (win32.getsockname(fd, &sa, &len) != 0)
        {
            return null;
        }
        return std.mem.bigToNative(u16, sa.port);
    }
    var sa: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    if (c.getsockname(fd, @ptrCast(&sa), &len) != 0)
    {
        return null;
    }
    return std.mem.bigToNative(u16, sa.port);
}

pub fn accept(lfd: Fd) ?Fd
{
    if (is_windows)
    {
        const fd = win32.accept(lfd, null, null);
        return if (fd == win32.INVALID_SOCKET) null else fd;
    }
    const fd = c.accept(lfd, null, null);
    return if (fd < 0) null else fd;
}

/// Receive and send timeouts, in seconds.
pub fn setTimeouts(fd: Fd, recv_s: u32, send_s: u32) void
{
    if (is_windows)
    {
        const rcv: u32 = recv_s * 1000;
        const snd: u32 = send_s * 1000;
        _ = win32.setsockopt(fd, ws.SOL.SOCKET, ws.SO.RCVTIMEO, &rcv, @sizeOf(u32));
        _ = win32.setsockopt(fd, ws.SOL.SOCKET, ws.SO.SNDTIMEO, &snd, @sizeOf(u32));
        return;
    }
    const rcv: c.timeval = .{ .sec = @intCast(recv_s), .usec = 0 };
    const snd: c.timeval = .{ .sec = @intCast(send_s), .usec = 0 };
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.RCVTIMEO, std.mem.asBytes(&rcv), @sizeOf(c.timeval));
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.SNDTIMEO, std.mem.asBytes(&snd), @sizeOf(c.timeval));
}

pub fn setSendBuffer(fd: Fd, bytes: c_int) void
{
    if (is_windows)
    {
        _ = win32.setsockopt(fd, ws.SOL.SOCKET, ws.SO.SNDBUF, &bytes, @sizeOf(c_int));
        return;
    }
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.SNDBUF, std.mem.asBytes(&bytes), @sizeOf(c_int));
}

/// Makes `sendNow` and `recvNow` return at once on Windows; Linux asks per call.
pub fn setNonBlocking(fd: Fd) void
{
    if (is_windows)
    {
        var one: c_ulong = 1;
        _ = ioctlsocket(fd, FIONBIO, &one);
    }
}

/// Stops both directions, waking a thread blocked on the socket.
pub fn shutdownBoth(fd: Fd) void
{
    if (is_windows)
    {
        _ = win32.shutdown(fd, 2);
        return;
    }
    _ = c.shutdown(fd, 2);
}

/// Sends every byte, blocking; error.ClientGone if the peer went away.
pub fn sendAll(fd: Fd, bytes: []const u8) !void
{
    var off: usize = 0;
    while (off < bytes.len)
    {
        const n: isize = if (is_windows)
            win32.send(fd, bytes[off..].ptr, @intCast(@min(bytes.len - off, 1 << 30)), 0)
        else
            c.send(fd, bytes[off..].ptr, bytes.len - off, c.MSG.NOSIGNAL);
        if (n <= 0)
        {
            return error.ClientGone;
        }
        off += @intCast(n);
    }
}

/// A blocking receive: the byte count, 0 when the peer closed, negative on an error or timeout.
pub fn recv(fd: Fd, buf: []u8) isize
{
    if (is_windows)
    {
        return win32.recv(fd, buf.ptr, @intCast(@min(buf.len, 1 << 30)), 0);
    }
    return c.recv(fd, buf.ptr, buf.len, 0);
}

pub const Now = union(enum) {
    done: usize,
    would_block,
    failed,
};

/// Sends what fits without waiting.
pub fn sendNow(fd: Fd, bytes: []const u8) Now
{
    if (is_windows)
    {
        const n = win32.send(fd, bytes.ptr, @intCast(@min(bytes.len, 1 << 30)), 0);
        if (n > 0)
        {
            return .{ .done = @intCast(n) };
        }
        return if (n < 0 and win32.WSAGetLastError() == WSAEWOULDBLOCK) .would_block else .failed;
    }
    const n = c.send(fd, bytes.ptr, bytes.len, c.MSG.DONTWAIT | c.MSG.NOSIGNAL);
    if (n > 0)
    {
        return .{ .done = @intCast(n) };
    }
    return if (n < 0 and c._errno().* == @intFromEnum(c.E.AGAIN)) .would_block else .failed;
}

/// Receives what is there without waiting; `.done = 0` means the peer closed.
pub fn recvNow(fd: Fd, buf: []u8) Now
{
    if (is_windows)
    {
        const n = win32.recv(fd, buf.ptr, @intCast(@min(buf.len, 1 << 30)), 0);
        if (n >= 0)
        {
            return .{ .done = @intCast(n) };
        }
        return if (win32.WSAGetLastError() == WSAEWOULDBLOCK) .would_block else .failed;
    }
    const n = c.recv(fd, buf.ptr, buf.len, c.MSG.DONTWAIT);
    if (n >= 0)
    {
        return .{ .done = @intCast(n) };
    }
    return if (c._errno().* == @intFromEnum(c.E.AGAIN)) .would_block else .failed;
}

/// Waits up to `timeout_ms` for any of `fds`; returns how many are ready.
pub fn poll(fds: []PollFd, timeout_ms: c_int) usize
{
    const n = if (is_windows) win32.WSAPoll(fds.ptr, @intCast(fds.len), timeout_ms) else c.poll(fds.ptr, @intCast(fds.len), timeout_ms);
    return if (n > 0) @intCast(n) else 0;
}

/// Two connected sockets, each able to send and receive: a Unix socket pair,
/// or on Windows a loopback TCP pair.
pub fn socketPair() ![2]Fd
{
    if (!is_windows)
    {
        var fds: [2]c.fd_t = undefined;
        if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM | c.SOCK.CLOEXEC, 0, &fds) != 0)
        {
            return error.SystemResources;
        }
        return fds;
    }
    const loopback: u32 = @bitCast([4]u8{ 127, 0, 0, 1 });
    const l = try listenTcp(loopback, 0, 1);
    defer close(l);
    var sa: ws.sockaddr.in = undefined;
    var len: c_int = @sizeOf(ws.sockaddr.in);
    if (win32.getsockname(l, &sa, &len) != 0)
    {
        return error.SystemResources;
    }
    const w = win32.socket(ws.AF.INET, ws.SOCK.STREAM, ws.IPPROTO.TCP);
    if (w == win32.INVALID_SOCKET)
    {
        return error.SystemResources;
    }
    errdefer close(w);
    if (win32.connect(w, &sa, @sizeOf(ws.sockaddr.in)) != 0)
    {
        return error.SystemResources;
    }
    const r = accept(l) orelse return error.SystemResources;
    const one: c_int = 1;
    _ = win32.setsockopt(w, ws.IPPROTO.TCP, ws.TCP.NODELAY, &one, @sizeOf(c_int));
    _ = win32.setsockopt(r, ws.IPPROTO.TCP, ws.TCP.NODELAY, &one, @sizeOf(c_int));
    return .{ r, w };
}

/// Accepts a connection and gives the peer's IPv4 address (network byte order).
pub fn acceptFrom(lfd: Fd) ?struct { fd: Fd, addr: u32 }
{
    if (is_windows)
    {
        var sa: ws.sockaddr.in = undefined;
        var len: c_int = @sizeOf(ws.sockaddr.in);
        const fd = win32.accept(lfd, &sa, &len);
        return if (fd == win32.INVALID_SOCKET) null else .{ .fd = fd, .addr = sa.addr };
    }
    var sa: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    const fd = c.accept(lfd, @ptrCast(&sa), &len);
    return if (fd < 0) null else .{ .fd = fd, .addr = sa.addr };
}

/// Waits up to `timeout_ms` for `fd` to have bytes (or a close) to read; null on an error.
pub fn waitReadable(fd: Fd, timeout_ms: c_int) ?bool
{
    var pfd = [1]PollFd{.{ .fd = fd, .events = POLL_IN, .revents = 0 }};
    const n = if (is_windows) win32.WSAPoll(&pfd, 1, timeout_ms) else c.poll(&pfd, 1, timeout_ms);
    if (n < 0)
    {
        return null;
    }
    return n > 0;
}

extern "ws2_32" fn sendto(s: win32.SOCKET, buf: [*]const u8, len: c_int, flags: c_int, to: *const anyopaque, to_len: c_int) callconv(.winapi) c_int;
extern "ws2_32" fn recvfrom(s: win32.SOCKET, buf: [*]u8, len: c_int, flags: c_int, from: *anyopaque, from_len: *c_int) callconv(.winapi) c_int;

/// A non-blocking UDP socket bound to `port` on every address (0 picks one), with large buffers (TASK-59).
pub fn openUdp(port: u16) !Fd
{
    try startup();
    const big: c_int = 8 << 20;
    if (is_windows)
    {
        const fd = win32.socket(ws.AF.INET, ws.SOCK.DGRAM, ws.IPPROTO.UDP);
        if (fd == win32.INVALID_SOCKET)
        {
            return error.SystemResources;
        }
        errdefer close(fd);
        const sa: ws.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = 0 };
        if (win32.bind(fd, &sa, @sizeOf(ws.sockaddr.in)) != 0)
        {
            return error.AddressInUse;
        }
        _ = win32.setsockopt(fd, ws.SOL.SOCKET, ws.SO.RCVBUF, &big, @sizeOf(c_int));
        _ = win32.setsockopt(fd, ws.SOL.SOCKET, ws.SO.SNDBUF, &big, @sizeOf(c_int));
        // SIO_UDP_CONNRESET off, so an unreachable peer's ICMP reply does not fail later receives.
        const off: u32 = 0;
        var got: u32 = 0;
        _ = WSAIoctl(fd, 0x9800000C, &off, @sizeOf(u32), null, 0, &got, null, null);
        setNonBlocking(fd);
        return fd;
    }
    const fd = c.socket(c.AF.INET, c.SOCK.DGRAM | c.SOCK.CLOEXEC | c.SOCK.NONBLOCK, 0);
    if (fd < 0)
    {
        return error.SystemResources;
    }
    errdefer _ = c.close(fd);
    var sa: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = 0 };
    if (c.bind(fd, @ptrCast(&sa), @sizeOf(c.sockaddr.in)) != 0)
    {
        return error.AddressInUse;
    }
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.RCVBUF, std.mem.asBytes(&big), @sizeOf(c_int));
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.SNDBUF, std.mem.asBytes(&big), @sizeOf(c_int));
    return fd;
}

/// Sends one datagram to `addr` (network byte order) and `port`; false if it was not sent.
pub fn sendTo(fd: Fd, bytes: []const u8, addr: u32, port: u16) bool
{
    if (is_windows)
    {
        const sa: ws.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = addr };
        return sendto(fd, bytes.ptr, @intCast(bytes.len), 0, &sa, @sizeOf(ws.sockaddr.in)) == @as(c_int, @intCast(bytes.len));
    }
    var sa: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = addr };
    return c.sendto(fd, bytes.ptr, bytes.len, c.MSG.NOSIGNAL, @ptrCast(&sa), @sizeOf(c.sockaddr.in)) == @as(isize, @intCast(bytes.len));
}

/// One waiting datagram and where it came from, without blocking; null if none.
pub fn recvFrom(fd: Fd, buf: []u8) ?struct { n: usize, addr: u32, port: u16 }
{
    if (is_windows)
    {
        var sa: ws.sockaddr.in = undefined;
        var len: c_int = @sizeOf(ws.sockaddr.in);
        const n = recvfrom(fd, buf.ptr, @intCast(buf.len), 0, &sa, &len);
        return if (n < 0) null else .{ .n = @intCast(n), .addr = sa.addr, .port = std.mem.bigToNative(u16, sa.port) };
    }
    var sa: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    const n = c.recvfrom(fd, buf.ptr, buf.len, c.MSG.DONTWAIT, @ptrCast(&sa), &len);
    return if (n < 0) null else .{ .n = @intCast(n), .addr = sa.addr, .port = std.mem.bigToNative(u16, sa.port) };
}

/// Dials from local port `from_port`, which a listener may also hold, for TCP hole punching (TASK-59).
pub fn connectFrom(from_port: u16, addr: u32, port: u16, timeout_ms: c_int) !Fd
{
    try startup();
    const one: c_int = 1;
    if (is_windows)
    {
        const fd = win32.socket(ws.AF.INET, ws.SOCK.STREAM, ws.IPPROTO.TCP);
        if (fd == win32.INVALID_SOCKET)
        {
            return error.SystemResources;
        }
        errdefer close(fd);
        _ = win32.setsockopt(fd, ws.SOL.SOCKET, ws.SO.REUSEADDR, &one, @sizeOf(c_int));
        const local: ws.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, from_port), .addr = 0 };
        if (win32.bind(fd, &local, @sizeOf(ws.sockaddr.in)) != 0)
        {
            return error.AddressInUse;
        }
        var nb: c_ulong = 1;
        _ = ioctlsocket(fd, FIONBIO, &nb);
        const sa: ws.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = addr };
        if (win32.connect(fd, &sa, @sizeOf(ws.sockaddr.in)) != 0 and win32.WSAGetLastError() != WSAEWOULDBLOCK)
        {
            return error.ConnectionRefused;
        }
        var pfd = [1]PollFd{.{ .fd = fd, .events = POLL_OUT, .revents = 0 }};
        if (win32.WSAPoll(&pfd, 1, timeout_ms) <= 0 or pfd[0].revents & POLL_OUT == 0)
        {
            return error.ConnectTimeout;
        }
        var soerr: c_int = 0;
        var len: c_int = @sizeOf(c_int);
        if (getsockopt(fd, ws.SOL.SOCKET, ws.SO.ERROR, &soerr, &len) != 0 or soerr != 0)
        {
            return error.ConnectionRefused;
        }
        var zero: c_ulong = 0;
        _ = ioctlsocket(fd, FIONBIO, &zero);
        _ = win32.setsockopt(fd, ws.IPPROTO.TCP, ws.TCP.NODELAY, &one, @sizeOf(c_int));
        return fd;
    }
    const fd = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.CLOEXEC | c.SOCK.NONBLOCK, 0);
    if (fd < 0)
    {
        return error.SystemResources;
    }
    errdefer _ = c.close(fd);
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.REUSEADDR, std.mem.asBytes(&one), @sizeOf(c_int));
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.REUSEPORT, std.mem.asBytes(&one), @sizeOf(c_int));
    var local: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, from_port), .addr = 0 };
    if (c.bind(fd, @ptrCast(&local), @sizeOf(c.sockaddr.in)) != 0)
    {
        return error.AddressInUse;
    }
    var sa: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = addr };
    if (c.connect(fd, @ptrCast(&sa), @sizeOf(c.sockaddr.in)) != 0 and c._errno().* != @intFromEnum(c.E.INPROGRESS))
    {
        return error.ConnectionRefused;
    }
    var pfd = [1]PollFd{.{ .fd = fd, .events = POLL_OUT, .revents = 0 }};
    if (c.poll(&pfd, 1, timeout_ms) <= 0)
    {
        return error.ConnectTimeout;
    }
    var soerr: c_int = 0;
    var len: c.socklen_t = @sizeOf(c_int);
    if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, @ptrCast(&soerr), &len) != 0 or soerr != 0)
    {
        return error.ConnectionRefused;
    }
    const flags = c.fcntl(fd, c.F.GETFL);
    _ = c.fcntl(fd, c.F.SETFL, flags & ~@as(c_int, @bitCast(c.O{ .NONBLOCK = true })));
    _ = c.setsockopt(fd, c.IPPROTO.TCP, c.TCP.NODELAY, std.mem.asBytes(&one), @sizeOf(c_int));
    return fd;
}

/// One-way channel between threads of this process: a pipe, or on Windows a loopback socket pair.
pub const Pipe = struct {
    read_end: Fd,
    write_end: Fd,

    pub fn open() !Pipe
    {
        if (!is_windows)
        {
            var fds: [2]c.fd_t = undefined;
            if (c.pipe(&fds) != 0)
            {
                return error.SystemResources;
            }
            return .{ .read_end = fds[0], .write_end = fds[1] };
        }
        const pair = try socketPair();
        return .{ .read_end = pair[0], .write_end = pair[1] };
    }

    /// Writes all of `bytes` (small values, a pointer or a socket); false if it could not.
    pub fn put(self: Pipe, bytes: []const u8) bool
    {
        if (is_windows)
        {
            sendAll(self.write_end, bytes) catch return false;
            return true;
        }
        return c.write(self.write_end, bytes.ptr, bytes.len) == @as(isize, @intCast(bytes.len));
    }

    /// Reads exactly `out.len` bytes, blocking; false if the writer is gone.
    pub fn take(self: Pipe, out: []u8) bool
    {
        if (is_windows)
        {
            var off: usize = 0;
            while (off < out.len)
            {
                const n = recv(self.read_end, out[off..]);
                if (n <= 0)
                {
                    return false;
                }
                off += @intCast(n);
            }
            return true;
        }
        return c.read(self.read_end, out.ptr, out.len) == @as(isize, @intCast(out.len));
    }
};

test "the pipe carries values between threads, and non-blocking calls do not wait" {
    const p = try Pipe.open();
    defer close(p.read_end);
    defer close(p.write_end);
    const sent: usize = 0x1234_5678;
    try std.testing.expect(p.put(std.mem.asBytes(&sent)));
    var got: usize = 0;
    try std.testing.expect(p.take(std.mem.asBytes(&got)));
    try std.testing.expectEqual(sent, got);

    // Nothing waiting: a non-blocking read returns at once.
    setNonBlocking(p.read_end);
    var buf: [8]u8 = undefined;
    if (!is_windows)
    {
        // A pipe is not a socket on Linux; recvNow is for the viewers' sockets.
        return;
    }
    try std.testing.expect(recvNow(p.read_end, &buf) == .would_block);
    try std.testing.expect(sendNow(p.write_end, "hi") == .done);
    var fds = [1]PollFd{.{ .fd = p.read_end, .events = POLL_IN, .revents = 0 }};
    try std.testing.expectEqual(@as(usize, 1), poll(&fds, 1000));
    try std.testing.expectEqual(Now{ .done = 2 }, recvNow(p.read_end, &buf));
}

extern "ws2_32" fn WSAIoctl(s: win32.SOCKET, code: u32, in: ?*const anyopaque, in_len: u32, out: ?*anyopaque, out_len: u32, got: *u32, overlapped: ?*anyopaque, routine: ?*anyopaque) callconv(.winapi) c_int;

/// The kernel's lowest round trip seen on a connected TCP socket, in microseconds; null if it does not say.
/// The smoothed one counts delayed acknowledgements on a link that mostly sends one way.
pub fn rttUs(fd: Fd) ?u32
{
    var buf: [256]u8 align(8) = @splat(0);
    if (is_windows)
    {
        // SIO_TCP_INFO, version 0; MinRttUs follows RttUs.
        const version: u32 = 0;
        var got: u32 = 0;
        if (WSAIoctl(fd, 0xD8000027, &version, @sizeOf(u32), &buf, buf.len, &got, null, null) != 0 or got < 28)
        {
            return null;
        }
        return std.mem.readInt(u32, buf[24..28], .little);
    }
    // TCP_INFO: tcpi_min_rtt, or tcpi_rtt from kernels before it.
    var len: c.socklen_t = buf.len;
    if (c.getsockopt(fd, 6, 11, &buf, &len) != 0 or len < 72)
    {
        return null;
    }
    const at: usize = if (len >= 152) 148 else 68;
    return std.mem.readInt(u32, buf[at..][0..4], @import("builtin").cpu.arch.endian());
}

test "a connected socket reports its round trip" {
    const pair = try socketPair();
    defer close(pair[0]);
    defer close(pair[1]);
    if (rttUs(pair[0])) |us|
    {
        try std.testing.expect(us < 1_000_000);
    }
}
