//! Reliable byte streams over UDP between nodes (TASK-59). Every packet is signed with a
//! key drawn from the node secret. One `Endpoint` owns the socket, and its thread receives,
//! acknowledges and resends; each `Conn` is one stream, used by one thread at a time.
//!
//! The sender keeps a window that grows while acknowledgements come back and shrinks on
//! loss or a rising round trip. A new link proves it carries a burst of packets before it is
//! used, since some networks pass a UDP flow's first few packets and then drop the rest.
const std = @import("std");
const sock = @import("sock.zig");
const plat = @import("plat.zig");
const auth = @import("auth.zig");

const Hmac = std.crypto.auth.hmac.sha2.HmacSha256;
const Gcm = std.crypto.aead.aes_gcm.Aes128Gcm;
const packet_magic: u32 = 0x31554654; // "TFU1"
const tag_len = 16;
const nonce_len = 32;
const ring_bytes = 8 << 20;
const max_ranges = 32;
const max_conns = 256;
/// Datagram sizes a link tries, largest first; the smallest fits any path.
const sizes = [_]usize{ 60000, 16000, 8900, 1472, 1200 };
const max_dgram = sizes[0];

pub const Kind = enum(u8) { syn = 1, syn_ack = 2, data = 3, ack = 4, fin = 5, probe = 6, probe_ack = 7, punch = 8, where = 9, here = 10, _ };

const Head = extern struct {
    magic: u32 = packet_magic,
    kind: Kind,
    flags: u8 = 0,
    _pad: u16 = 0,
    /// The receiver's id for this connection, 0 in a syn.
    to: u32 = 0,
    /// The sender's id, also part of each signature's nonce.
    from: u32 = 0,
    /// The sender's packet number, never reused under one key.
    pn: u64 = 0,
    /// Data: the stream offset. Ack: bytes received in order.
    off: u64 = 0,
    /// Ack: the stream offset the receiver can take up to. Probe: its size.
    win: u64 = 0,
    len: u32 = 0,
    /// The sender's clock in microseconds, and the newest such value it received.
    ts: u32 = 0,
    echo: u32 = 0,
    _pad2: u32 = 0,
};
const head_len = @sizeOf(Head);

pub const Addr = struct {
    ip: u32,
    port: u16,

    pub fn eql(a: Addr, b: Addr) bool
    {
        return a.ip == b.ip and a.port == b.port;
    }
};

fn nowNs() u64
{
    return plat.monoNs();
}

fn nowUs32() u32
{
    return @truncate(nowNs() / 1000);
}

const State = enum { syn_sent, half_open, open, closed };

const Seg = struct {
    off: u64,
    len: u32,
    sent_ns: u64,
    retx: u16 = 0,
    sacked: bool = false,
    lost: bool = false,
};

/// One reliable stream to a peer.
pub const Conn = struct {
    ep: *Endpoint,
    id: u32,
    peer_id: u32 = 0,
    peer: Addr = .{ .ip = 0, .port = 0 },
    key: [16]u8 = @splat(0),
    state: State,
    /// Set once the thread using it lets go; the endpoint then frees it.
    released: bool = false,
    mutex: plat.Mutex = .{},
    cond: plat.Cond = .{},
    cn: [nonce_len]u8 = @splat(0),
    sn: [nonce_len]u8 = @splat(0),
    created_ns: u64,
    heard_ns: u64,
    sent_ns: u64 = 0,
    tx_pn: u64 = 0,
    dgram: usize = sizes[sizes.len - 1],
    probe_got: [sizes.len]u8 = @splat(0),

    sbuf: []u8,
    s_una: u64 = 0,
    s_nxt: u64 = 0,
    s_end: u64 = 0,
    segs: []Seg,
    seg_head: usize = 0,
    seg_count: usize = 0,
    inflight: u64 = 0,
    sacked: [max_ranges][2]u64 = undefined,
    sacked_n: usize = 0,
    high_sacked: u64 = 0,
    scan_off: u64 = 0,
    peer_win: u64 = ring_bytes,
    cwnd: u64 = 0,
    ssthresh: u64 = std.math.maxInt(u64),
    recover_until: u64 = 0,
    srtt_us: u32 = 0,
    rttvar_us: u32 = 0,
    min_rtt_us: u32 = std.math.maxInt(u32),
    rto_backoff: u5 = 0,
    delay_cut_until: u64 = 0,
    /// Segments marked lost and not yet resent.
    lost_n: usize = 0,
    /// The pacer: bytes it may send now, and when it last added to them.
    pace_tokens: u64 = 0,
    pace_ns: u64 = 0,
    fin_sent: bool = false,

    rbuf: []u8,
    r_read: u64 = 0,
    r_have: u64 = 0,
    ranges: [max_ranges][2]u64 = undefined,
    ranges_n: usize = 0,
    ack_pending: u32 = 0,
    echo_ts: u32 = 0,
    advertised: u64 = 0,
    peer_fin: ?u64 = null,

    /// Bytes resent and packets that went missing, for the log.
    resent: u64 = 0,

    fn create(ep: *Endpoint, state: State) !*Conn
    {
        const gpa = std.heap.page_allocator;
        const self = try gpa.create(Conn);
        errdefer gpa.destroy(self);
        const sbuf = try gpa.alloc(u8, ring_bytes);
        errdefer gpa.free(sbuf);
        const rbuf = try gpa.alloc(u8, ring_bytes);
        errdefer gpa.free(rbuf);
        const segs = try gpa.alloc(Seg, ring_bytes / 512 + 64);
        const now = nowNs();
        self.* = .{ .ep = ep, .id = 0, .state = state, .created_ns = now, .heard_ns = now, .sbuf = sbuf, .rbuf = rbuf, .segs = segs };
        self.cwnd = 32 * self.mss();
        return self;
    }

    fn destroy(self: *Conn) void
    {
        const gpa = std.heap.page_allocator;
        gpa.free(self.sbuf);
        gpa.free(self.rbuf);
        gpa.free(self.segs);
        gpa.destroy(self);
    }

    fn mss(self: *const Conn) u64
    {
        return self.dgram - head_len - tag_len;
    }

    /// Writes all of `parts`, blocking while the send ring is full.
    pub fn writeParts(self: *Conn, parts: []const []const u8) !void
    {
        self.mutex.acquire();
        defer self.mutex.release();
        for (parts) |part|
        {
            var at: usize = 0;
            while (at < part.len)
            {
                if (self.state != .open or self.fin_sent)
                {
                    return error.LinkClosed;
                }
                const room = ring_bytes - (self.s_end - self.s_una);
                if (room == 0)
                {
                    self.pump();
                    self.cond.wait(&self.mutex, 20);
                    continue;
                }
                const n: usize = @intCast(@min(room, part.len - at));
                self.ringPut(self.sbuf, self.s_end, part[at..][0..n]);
                self.s_end += n;
                at += n;
            }
        }
        self.pump();
    }

    pub fn write(self: *Conn, bytes: []const u8) !void
    {
        return self.writeParts(&.{bytes});
    }

    /// Reads what has arrived, waiting up to `timeout_ms`: null on a timeout, 0 once the peer closed.
    pub fn read(self: *Conn, out: []u8, timeout_ms: u32) !?usize
    {
        self.mutex.acquire();
        defer self.mutex.release();
        const until = nowNs() + @as(u64, timeout_ms) * std.time.ns_per_ms;
        while (self.r_have == self.r_read)
        {
            if (self.peer_fin) |f|
            {
                if (self.r_read >= f)
                {
                    return 0;
                }
            }
            if (self.state == .closed)
            {
                return error.LinkClosed;
            }
            const now = nowNs();
            if (now >= until)
            {
                return null;
            }
            self.cond.wait(&self.mutex, @intCast(@min(100, (until - now) / std.time.ns_per_ms + 1)));
        }
        const n: usize = @intCast(@min(out.len, self.r_have - self.r_read));
        ringGet(self.rbuf, self.r_read, out[0..n]);
        self.r_read += n;
        // Tells the sender the window opened once a quarter of the ring is free again.
        if (self.r_read + ring_bytes - self.advertised >= ring_bytes / 4 and self.advertised < self.r_read + ring_bytes)
        {
            self.sendAck();
        }
        return n;
    }

    /// The datagram size, round trips, window and bytes resent, for logs and benches.
    pub fn stats(self: *Conn, buf: []u8) []const u8
    {
        self.mutex.acquire();
        defer self.mutex.release();
        const probes = self.probe_got;
        return std.fmt.bufPrint(buf, "datagrams of {d} bytes, round trip {d} us (lowest {d}), window {d} KB, {d:.1} MB resent, probes {any}", .{
            self.dgram, self.srtt_us, if (self.min_rtt_us == std.math.maxInt(u32)) 0 else self.min_rtt_us, self.cwnd >> 10, @as(f64, @floatFromInt(self.resent)) / 1e6, probes,
        }) catch "";
    }

    /// This stream as a pipe for `auth.Link`.
    pub fn pipe(self: *Conn) auth.Pipe
    {
        return .{ .ctx = self, .write = pipeWrite, .read = pipeRead };
    }

    fn pipeWrite(ctx: *anyopaque, parts: []const []const u8) anyerror!void
    {
        const self: *Conn = @ptrCast(@alignCast(ctx));
        return self.writeParts(parts);
    }

    fn pipeRead(ctx: *anyopaque, out: []u8, timeout_ms: u32) anyerror!?usize
    {
        const self: *Conn = @ptrCast(@alignCast(ctx));
        return self.read(out, timeout_ms);
    }

    /// Ends the stream and hands it back to the endpoint, which frees it.
    pub fn close(self: *Conn) void
    {
        self.mutex.acquire();
        if (self.state == .open and !self.fin_sent)
        {
            self.fin_sent = true;
            var h: Head = .{ .kind = .fin, .off = self.s_end };
            for (0..3) |_|
            {
                self.sendPacket(&h, "");
            }
        }
        self.state = .closed;
        self.released = true;
        self.mutex.release();
    }

    fn ringPut(self: *Conn, ring: []u8, off: u64, bytes: []const u8) void
    {
        _ = self;
        const at: usize = @intCast(off % ring.len);
        const first = @min(bytes.len, ring.len - at);
        @memcpy(ring[at..][0..first], bytes[0..first]);
        @memcpy(ring[0 .. bytes.len - first], bytes[first..]);
    }

    fn ringGet(ring: []const u8, off: u64, out: []u8) void
    {
        const at: usize = @intCast(off % ring.len);
        const first = @min(out.len, ring.len - at);
        @memcpy(out[0..first], ring[at..][0..first]);
        @memcpy(out[first..], ring[0 .. out.len - first]);
    }

    /// Signs and sends one packet to the peer; call with the mutex held.
    fn sendPacket(self: *Conn, h: *Head, payload: []const u8) void
    {
        var buf: [max_dgram]u8 = undefined;
        self.tx_pn += 1;
        h.to = self.peer_id;
        h.from = self.id;
        h.pn = self.tx_pn;
        h.len = @intCast(payload.len);
        h.ts = nowUs32();
        h.echo = self.echo_ts;
        @memcpy(buf[0..head_len], std.mem.asBytes(h));
        @memcpy(buf[head_len..][0..payload.len], payload);
        const n = head_len + payload.len;
        sealGcm(self.key, self.id, h.pn, buf[0..n], buf[n..][0..tag_len]);
        _ = sock.sendTo(self.ep.fd, buf[0 .. n + tag_len], self.peer.ip, self.peer.port);
        self.sent_ns = nowNs();
    }

    /// Sends one data segment from the send ring.
    fn sendSeg(self: *Conn, s: *Seg) void
    {
        var buf: [max_dgram]u8 = undefined;
        ringGet(self.sbuf, s.off, buf[0..s.len]);
        var h: Head = .{ .kind = .data, .off = s.off };
        if (self.fin_sent and s.off + s.len == self.s_end)
        {
            h.flags = 1;
        }
        self.sendPacket(&h, buf[0..s.len]);
        s.sent_ns = nowNs();
    }

    fn segAt(self: *Conn, i: usize) *Seg
    {
        return &self.segs[(self.seg_head + i) % self.segs.len];
    }

    /// Resends lost segments, then sends new ones while the windows allow.
    fn pump(self: *Conn) void
    {
        if (self.state != .open)
        {
            return;
        }
        var i: usize = 0;
        while (self.lost_n > 0 and i < self.seg_count) : (i += 1)
        {
            const s = self.segAt(i);
            if (!s.lost or s.sacked)
            {
                continue;
            }
            if (self.inflight + s.len > self.cwnd or !self.paced(s.len))
            {
                return;
            }
            s.lost = false;
            self.lost_n -= 1;
            s.retx += 1;
            self.inflight += s.len;
            self.resent += s.len;
            self.sendSeg(s);
        }
        while (self.s_nxt < self.s_end and self.seg_count < self.segs.len)
        {
            const len: u32 = @intCast(@min(self.mss(), self.s_end - self.s_nxt));
            if (self.inflight + len > self.cwnd or self.s_nxt + len > self.peer_win or !self.paced(len))
            {
                return;
            }
            const s = self.segAt(self.seg_count);
            s.* = .{ .off = self.s_nxt, .len = len, .sent_ns = 0 };
            self.seg_count += 1;
            self.s_nxt += len;
            self.inflight += len;
            self.sendSeg(s);
        }
    }

    /// Spreads sends over the round trip, so a window does not leave as one burst that a
    /// switch's queue drops.
    fn paced(self: *Conn, len: u64) bool
    {
        if (self.srtt_us == 0)
        {
            return true;
        }
        const now = nowNs();
        const rate = self.cwnd * 5 / 4 * std.time.us_per_s / self.srtt_us;
        const dt = @min(now -| self.pace_ns, 100 * std.time.ns_per_ms);
        self.pace_ns = now;
        const cap = @max(rate * 2 / 1000, 4 * self.dgram);
        self.pace_tokens = @min(self.pace_tokens + rate * dt / std.time.ns_per_s, cap);
        if (self.pace_tokens < len)
        {
            return false;
        }
        self.pace_tokens -= len;
        return true;
    }

    fn sendAck(self: *Conn) void
    {
        var payload: [max_ranges * 16]u8 = undefined;
        // The newest holes first would need ordering; up to 16 ranges from the lowest is enough here.
        const n: usize = @min(self.ranges_n, 16);
        for (self.ranges[0..n], 0..) |r, i|
        {
            std.mem.writeInt(u64, payload[i * 16 ..][0..8], r[0], .little);
            std.mem.writeInt(u64, payload[i * 16 + 8 ..][0..8], r[1], .little);
        }
        self.advertised = self.r_read + ring_bytes;
        var h: Head = .{ .kind = .ack, .off = self.r_have, .win = self.advertised };
        self.sendPacket(&h, payload[0 .. n * 16]);
        self.ack_pending = 0;
        // A later ack with nothing new to time must not give a stale round trip.
        self.echo_ts = 0;
    }

    /// A data packet from the peer: places its bytes and notes what is still missing.
    fn onData(self: *Conn, h: *const Head, payload: []const u8) void
    {
        self.echo_ts = h.ts;
        const off = h.off;
        const end = off + payload.len;
        if (h.flags & 1 != 0)
        {
            self.peer_fin = end;
        }
        if (end <= self.r_have or end > self.r_read + ring_bytes)
        {
            self.sendAck();
            return;
        }
        if (off > self.r_have and !self.addRange(off, end))
        {
            return;
        }
        self.ringPut(self.rbuf, off, payload);
        if (off <= self.r_have)
        {
            self.r_have = end;
            // Ranges that now join the in-order bytes.
            var k: usize = 0;
            while (k < self.ranges_n and self.ranges[k][0] <= self.r_have)
            {
                self.r_have = @max(self.r_have, self.ranges[k][1]);
                k += 1;
            }
            if (k > 0)
            {
                std.mem.copyForwards([2]u64, self.ranges[0 .. self.ranges_n - k], self.ranges[k..self.ranges_n]);
                self.ranges_n -= k;
            }
            self.cond.wakeAll();
        }
        self.ack_pending += 1;
        if (self.ranges_n > 0 or self.ack_pending >= 2)
        {
            self.sendAck();
        }
    }

    /// Adds an out-of-order range, merging neighbours; false if there are too many holes.
    fn addRange(self: *Conn, s: u64, e: u64) bool
    {
        var i: usize = 0;
        while (i < self.ranges_n and self.ranges[i][1] < s)
        {
            i += 1;
        }
        if (i < self.ranges_n and self.ranges[i][0] <= e)
        {
            self.ranges[i][0] = @min(self.ranges[i][0], s);
            self.ranges[i][1] = @max(self.ranges[i][1], e);
            while (i + 1 < self.ranges_n and self.ranges[i + 1][0] <= self.ranges[i][1])
            {
                self.ranges[i][1] = @max(self.ranges[i][1], self.ranges[i + 1][1]);
                std.mem.copyForwards([2]u64, self.ranges[i + 1 .. self.ranges_n - 1], self.ranges[i + 2 .. self.ranges_n]);
                self.ranges_n -= 1;
            }
            return true;
        }
        if (self.ranges_n == max_ranges)
        {
            return false;
        }
        std.mem.copyBackwards([2]u64, self.ranges[i + 1 .. self.ranges_n + 1], self.ranges[i..self.ranges_n]);
        self.ranges[i] = .{ s, e };
        self.ranges_n += 1;
        return true;
    }

    /// An acknowledgement: frees what arrived, marks what the peer holds out of order, finds losses.
    fn onAck(self: *Conn, h: *const Head, payload: []const u8) void
    {
        if (h.echo != 0)
        {
            self.rttSample(nowUs32() -% h.echo);
        }
        self.peer_win = @max(self.peer_win, h.win);
        var acked: u64 = 0;
        if (h.off > self.s_una and h.off <= self.s_nxt)
        {
            while (self.seg_count > 0)
            {
                const s = self.segAt(0);
                if (s.off + s.len > h.off)
                {
                    break;
                }
                if (!s.sacked)
                {
                    acked += s.len;
                    if (!s.lost)
                    {
                        self.inflight -= s.len;
                    }
                    else
                    {
                        self.lost_n -= 1;
                    }
                }
                self.seg_head = (self.seg_head + 1) % self.segs.len;
                self.seg_count -= 1;
            }
            self.s_una = h.off;
            self.rto_backoff = 0;
            self.cond.wakeAll();
        }
        var k: usize = 0;
        while (k + 16 <= payload.len) : (k += 16)
        {
            const s = std.mem.readInt(u64, payload[k..][0..8], .little);
            const e = std.mem.readInt(u64, payload[k + 8 ..][0..8], .little);
            acked += self.markSacked(@max(s, self.s_una), @min(e, self.s_nxt));
        }
        self.findLosses();
        if (acked > 0)
        {
            self.grow(acked);
        }
        self.pump();
    }

    /// Marks segments inside [s, e) as held by the peer; returns the bytes newly marked.
    fn markSacked(self: *Conn, s: u64, e: u64) u64
    {
        if (s >= e)
        {
            return 0;
        }
        for (self.sacked[0..self.sacked_n]) |r|
        {
            if (r[0] <= s and e <= r[1])
            {
                return 0;
            }
        }
        if (self.sacked_n < max_ranges)
        {
            self.sacked[self.sacked_n] = .{ s, e };
            self.sacked_n += 1;
        }
        else
        {
            self.sacked[max_ranges - 1] = .{ s, e };
        }
        var got: u64 = 0;
        var i = self.firstEndingAfter(s);
        while (i < self.seg_count)
        {
            const g = self.segAt(i);
            if (g.off >= e)
            {
                break;
            }
            if (!g.sacked and g.off >= s and g.off + g.len <= e)
            {
                g.sacked = true;
                got += g.len;
                if (!g.lost)
                {
                    self.inflight -= g.len;
                }
                else
                {
                    self.lost_n -= 1;
                }
                g.lost = false;
                self.high_sacked = @max(self.high_sacked, g.off + g.len);
            }
            i += 1;
        }
        // Old ranges below the acknowledged point are no longer needed.
        var w: usize = 0;
        for (self.sacked[0..self.sacked_n]) |r|
        {
            if (r[1] > self.s_una)
            {
                self.sacked[w] = r;
                w += 1;
            }
        }
        self.sacked_n = w;
        return got;
    }

    /// The index of the first segment in flight that ends past `off`.
    fn firstEndingAfter(self: *Conn, off: u64) usize
    {
        var lo: usize = 0;
        var hi: usize = self.seg_count;
        while (lo < hi)
        {
            const mid = (lo + hi) / 2;
            const m = self.segAt(mid);
            if (m.off + m.len <= off)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        return lo;
    }

    /// A segment is lost once the peer holds bytes three segments past it.
    fn findLosses(self: *Conn) void
    {
        const limit = self.high_sacked -| 3 * self.mss();
        if (limit <= self.scan_off)
        {
            return;
        }
        var lost_any = false;
        var lowest: u64 = std.math.maxInt(u64);
        var i = self.firstEndingAfter(self.scan_off);
        while (i < self.seg_count) : (i += 1)
        {
            const s = self.segAt(i);
            if (s.off + s.len > limit)
            {
                break;
            }
            if (s.sacked or s.lost)
            {
                continue;
            }
            s.lost = true;
            self.lost_n += 1;
            self.inflight -= s.len;
            lost_any = true;
            lowest = @min(lowest, s.off);
        }
        self.scan_off = limit;
        if (lost_any)
        {
            self.onLoss(lowest);
        }
    }

    fn onLoss(self: *Conn, off: u64) void
    {
        if (off < self.recover_until)
        {
            return;
        }
        self.recover_until = self.s_nxt;
        self.ssthresh = @max(self.cwnd * 7 / 10, 4 * self.mss());
        self.cwnd = self.ssthresh;
    }

    fn grow(self: *Conn, acked: u64) void
    {
        if (self.cwnd < self.ssthresh)
        {
            self.cwnd += acked;
        }
        else
        {
            const per_rtt = @max(2 * self.mss(), self.cwnd / 16);
            self.cwnd += @max(1, acked * per_rtt / self.cwnd);
        }
        self.cwnd = @min(self.cwnd, ring_bytes);
    }

    fn rttSample(self: *Conn, us: u32) void
    {
        if (us > 10_000_000)
        {
            return;
        }
        const sample = @max(us, 1);
        self.min_rtt_us = @min(self.min_rtt_us, sample);
        if (self.srtt_us == 0)
        {
            self.srtt_us = sample;
            self.rttvar_us = sample / 2;
        }
        else
        {
            const diff = if (sample > self.srtt_us) sample - self.srtt_us else self.srtt_us - sample;
            self.rttvar_us = (3 * self.rttvar_us + diff) / 4;
            self.srtt_us = (7 * self.srtt_us + sample) / 8;
        }
        // A round trip well above the lowest seen means a queue is building.
        const queued = sample > self.min_rtt_us + @max(4000, self.min_rtt_us);
        if (queued and self.cwnd < self.ssthresh)
        {
            self.ssthresh = self.cwnd;
        }
        else if (queued and self.s_una >= self.delay_cut_until)
        {
            self.delay_cut_until = self.s_nxt;
            self.cwnd = @max(self.cwnd * 85 / 100, 4 * self.mss());
        }
    }

    fn rtoNs(self: *const Conn) u64
    {
        const base: u64 = if (self.srtt_us == 0) 300_000 else @as(u64, self.srtt_us) + 4 * @as(u64, self.rttvar_us);
        return @max(base, 100_000) * std.time.ns_per_us << self.rto_backoff;
    }

    /// The endpoint's timer: resends after a timeout, sends a pending ack, keeps the path open.
    fn tick(self: *Conn, now: u64) void
    {
        if (self.state != .open)
        {
            return;
        }
        if (self.ack_pending > 0)
        {
            self.sendAck();
        }
        var first: usize = 0;
        while (first < self.seg_count and self.segAt(first).sacked)
        {
            first += 1;
        }
        if (first < self.seg_count)
        {
            const s = self.segAt(first);
            if (now -| s.sent_ns > self.rtoNs())
            {
                // Everything still out is presumed lost, and the window starts small again.
                var i: usize = 0;
                while (i < self.seg_count) : (i += 1)
                {
                    const g = self.segAt(i);
                    if (!g.sacked and !g.lost)
                    {
                        g.lost = true;
                        self.lost_n += 1;
                        self.inflight -= g.len;
                    }
                }
                self.ssthresh = @max(self.cwnd / 2, 4 * self.mss());
                self.cwnd = 4 * self.mss();
                self.recover_until = self.s_nxt;
                if (self.rto_backoff < 6)
                {
                    self.rto_backoff += 1;
                }
            }
        }
        self.pump();
        if (now -| self.sent_ns > std.time.ns_per_s)
        {
            self.sendAck();
        }
        if (now -| self.heard_ns > 10 * std.time.ns_per_s)
        {
            self.state = .closed;
            self.cond.wakeAll();
        }
    }
};

fn sealGcm(key: [16]u8, from: u32, pn: u64, ad: []const u8, tag: *[tag_len]u8) void
{
    var nonce: [12]u8 = undefined;
    std.mem.writeInt(u32, nonce[0..4], from, .little);
    std.mem.writeInt(u64, nonce[4..12], pn, .little);
    Gcm.encrypt(&.{}, tag, &.{}, ad, nonce, key);
}

fn openGcm(key: [16]u8, from: u32, pn: u64, ad: []const u8, tag: [tag_len]u8) bool
{
    var nonce: [12]u8 = undefined;
    std.mem.writeInt(u32, nonce[0..4], from, .little);
    std.mem.writeInt(u64, nonce[4..12], pn, .little);
    Gcm.decrypt(&.{}, &.{}, tag, ad, nonce, key) catch return false;
    return true;
}

fn hmacTag(key: []const u8, bytes: []const u8) [tag_len]u8
{
    var full: [Hmac.mac_length]u8 = undefined;
    Hmac.create(&full, bytes, key);
    return full[0..tag_len].*;
}

fn connKey(secret: []const u8, cn: *const [nonce_len]u8, sn: *const [nonce_len]u8) [16]u8
{
    var h = Hmac.init(secret);
    h.update("tf-udp-conn");
    h.update(cn);
    h.update(sn);
    var full: [Hmac.mac_length]u8 = undefined;
    h.final(&full);
    return full[0..16].*;
}

/// The process's UDP socket and the thread that serves every stream on it.
pub const Endpoint = struct {
    fd: sock.Fd,
    port: u16,
    secret: []const u8,
    hello_key: [Hmac.mac_length]u8,
    mutex: plat.Mutex = .{},
    conns: std.AutoHashMapUnmanaged(u32, *Conn) = .empty,
    /// Called on the endpoint's thread with each new incoming stream, which it then owns.
    accept: ?*const fn (ctx: ?*anyopaque, conn: *Conn) void = null,
    accept_ctx: ?*anyopaque = null,
    /// On the dashboard: a node told it where its packets come from.
    on_where: ?*const fn (name: []const u8, addr: Addr) void = null,
    /// The address the dashboard sees this endpoint's packets come from, 0 until it says.
    public: std.atomic.Value(u64) = .init(0),
    where_from: ?Addr = null,
    /// A test option: the share of received packets dropped, in parts per million.
    drop_ppm: u32 = 0,
    rng: u64 = 0x9E3779B97F4A7C15,
    running: std.atomic.Value(bool) = .init(true),
    thread: ?std.Thread = null,

    pub fn open(port: u16, secret: []const u8) !*Endpoint
    {
        const gpa = std.heap.page_allocator;
        const fd = try sock.openUdp(port);
        errdefer sock.close(fd);
        const self = try gpa.create(Endpoint);
        self.* = .{ .fd = fd, .port = port, .secret = secret, .hello_key = undefined };
        if (port == 0)
        {
            self.port = sock.localPort(fd) orelse 0;
        }
        var h = Hmac.init(secret);
        h.update("tf-udp-hello");
        h.final(&self.hello_key);
        plat.randomBytes(std.mem.asBytes(&self.rng));
        self.rng |= 1;
        return self;
    }

    pub fn start(self: *Endpoint) !void
    {
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    /// Stops the thread and frees every stream; only for tests, since nodes keep theirs.
    pub fn stop(self: *Endpoint) void
    {
        self.running.store(false, .release);
        if (self.thread) |t|
        {
            t.join();
        }
        var it = self.conns.valueIterator();
        while (it.next()) |c|
        {
            c.*.destroy();
        }
        self.conns.deinit(std.heap.page_allocator);
        sock.close(self.fd);
        std.heap.page_allocator.destroy(self);
    }

    fn newId(self: *Endpoint) u32
    {
        while (true)
        {
            var id: u32 = 0;
            plat.randomBytes(std.mem.asBytes(&id));
            if (id != 0 and !self.conns.contains(id))
            {
                return id;
            }
        }
    }

    fn sendHello(self: *Endpoint, h: *Head, payload: []const u8, to: Addr) void
    {
        var buf: [512]u8 = undefined;
        h.len = @intCast(payload.len);
        @memcpy(buf[0..head_len], std.mem.asBytes(h));
        @memcpy(buf[head_len..][0..payload.len], payload);
        const n = head_len + payload.len;
        buf[n..][0..tag_len].* = hmacTag(&self.hello_key, buf[0..n]);
        _ = sock.sendTo(self.fd, buf[0 .. n + tag_len], to.ip, to.port);
    }

    /// Opens a stream to the first of `addrs` that answers, then checks it carries a burst
    /// of packets. error.UdpCut if the handshake passed but the burst did not.
    pub fn dial(self: *Endpoint, addrs: []const Addr, timeout_ms: u32) !*Conn
    {
        const c = try Conn.create(self, .syn_sent);
        plat.randomBytes(&c.cn);
        {
            self.mutex.acquire();
            defer self.mutex.release();
            if (self.conns.count() >= max_conns)
            {
                c.destroy();
                return error.TooManyLinks;
            }
            c.id = self.newId();
            self.conns.put(std.heap.page_allocator, c.id, c) catch |err|
            {
                c.destroy();
                return err;
            };
        }
        errdefer c.close();
        const until = nowNs() + @as(u64, timeout_ms) * std.time.ns_per_ms;
        c.mutex.acquire();
        var next_syn: u64 = 0;
        while (c.state == .syn_sent)
        {
            const now = nowNs();
            if (now >= until)
            {
                c.mutex.release();
                return error.UdpNoAnswer;
            }
            if (now >= next_syn)
            {
                var h: Head = .{ .kind = .syn, .from = c.id };
                for (addrs) |a|
                {
                    self.sendHello(&h, &c.cn, a);
                }
                next_syn = now + 200 * std.time.ns_per_ms;
            }
            c.cond.wait(&c.mutex, 50);
        }
        if (c.state != .open)
        {
            c.mutex.release();
            return error.UdpNoAnswer;
        }
        // The burst: each size twice. Off loopback the largest is left out, since a lost
        // fragment of it loses the whole datagram.
        const first: usize = if (std.mem.asBytes(&c.peer.ip)[0] == 127) 0 else 1;
        var pad: [max_dgram]u8 = @splat(0);
        for (0..2) |_|
        {
            for (sizes[first..]) |sz|
            {
                var h: Head = .{ .kind = .probe, .win = sz };
                c.sendPacket(&h, pad[0 .. sz - head_len - tag_len]);
            }
        }
        const burst_until = nowNs() + 600 * std.time.ns_per_ms;
        while (nowNs() < burst_until)
        {
            var all = true;
            for (c.probe_got[first..]) |g|
            {
                all = all and g >= 2;
            }
            if (all)
            {
                break;
            }
            c.cond.wait(&c.mutex, 20);
        }
        // The largest size that came back twice, else once; a cut path returns almost none.
        var total: usize = 0;
        var best: ?usize = null;
        var once: ?usize = null;
        for (c.probe_got[first..], first..) |g, i|
        {
            total += g;
            if (best == null and g >= 2)
            {
                best = i;
            }
            if (once == null and g >= 1)
            {
                once = i;
            }
        }
        best = best orelse once;
        if (total < 4 or best == null)
        {
            std.debug.print("udp: the burst to {d} did not come back (answers per size, largest first: {any})\n", .{ c.peer.port, c.probe_got });
            c.mutex.release();
            return error.UdpCut;
        }
        c.dgram = sizes[best.?];
        for (0..3) |_|
        {
            var h: Head = .{ .kind = .probe, .flags = 1, .win = c.dgram };
            c.sendPacket(&h, "");
        }
        c.cwnd = 32 * c.mss();
        c.mutex.release();
        return c;
    }

    /// Sends a few packets toward `addrs` so a NAT in front of this node lets their answers in.
    pub fn punch(self: *Endpoint, addrs: []const Addr, name: []const u8) void
    {
        var h: Head = .{ .kind = .punch };
        for (addrs) |a|
        {
            self.sendHello(&h, name[0..@min(name.len, 64)], a);
        }
    }

    /// Asks the dashboard's endpoint where this one's packets come from; the answer lands in `public`.
    pub fn askWhere(self: *Endpoint, dashboard: Addr, name: []const u8) void
    {
        self.where_from = dashboard;
        var h: Head = .{ .kind = .where };
        self.sendHello(&h, name[0..@min(name.len, 64)], dashboard);
    }

    pub fn publicAddr(self: *Endpoint) ?Addr
    {
        const v = self.public.load(.acquire);
        return if (v == 0) null else .{ .ip = @truncate(v >> 16), .port = @truncate(v) };
    }

    fn run(self: *Endpoint) void
    {
        var buf: [max_dgram + 64]u8 = undefined;
        var last_tick: u64 = 0;
        while (self.running.load(.acquire))
        {
            _ = sock.waitReadable(self.fd, 5);
            var drained: usize = 0;
            while (drained < 1024) : (drained += 1)
            {
                const got = sock.recvFrom(self.fd, &buf) orelse break;
                self.handle(buf[0..got.n], .{ .ip = got.addr, .port = got.port });
            }
            // Acks owed for what just arrived go out once the queue is empty.
            self.mutex.acquire();
            const now = nowNs();
            const do_tick = now -| last_tick > 5 * std.time.ns_per_ms;
            if (do_tick)
            {
                last_tick = now;
            }
            var it = self.conns.iterator();
            var gone: [16]u32 = undefined;
            var gone_n: usize = 0;
            while (it.next()) |e|
            {
                const c = e.value_ptr.*;
                c.mutex.acquire();
                if (do_tick)
                {
                    c.tick(now);
                }
                else if (c.ack_pending > 0 and c.state == .open)
                {
                    c.sendAck();
                }
                const stale = (c.state == .half_open or c.state == .syn_sent) and now -| c.created_ns > 30 * std.time.ns_per_s and !c.released;
                const drop = (c.released and c.state == .closed) or (stale and c.state == .half_open);
                c.mutex.release();
                if (drop and gone_n < gone.len)
                {
                    gone[gone_n] = e.key_ptr.*;
                    gone_n += 1;
                }
            }
            for (gone[0..gone_n]) |id|
            {
                if (self.conns.fetchRemove(id)) |kv|
                {
                    kv.value.destroy();
                }
            }
            self.mutex.release();
        }
    }

    fn handle(self: *Endpoint, pkt: []const u8, from: Addr) void
    {
        if (pkt.len < head_len + tag_len)
        {
            return;
        }
        const h = std.mem.bytesToValue(Head, pkt[0..head_len]);
        if (h.magic != packet_magic or head_len + @as(usize, h.len) + tag_len != pkt.len)
        {
            return;
        }
        const body = pkt[head_len..][0..h.len];
        const signed = pkt[0 .. head_len + h.len];
        const tag = pkt[head_len + h.len ..][0..tag_len].*;
        switch (h.kind)
        {
            .syn, .punch, .where, .here =>
            {
                const want = hmacTag(&self.hello_key, signed);
                if (!std.crypto.timing_safe.eql([tag_len]u8, want, tag))
                {
                    return;
                }
                switch (h.kind)
                {
                    .syn => self.onSyn(&h, body, from),
                    .where =>
                    {
                        if (self.on_where) |f|
                        {
                            f(body, from);
                        }
                        var reply: Head = .{ .kind = .here };
                        var p: [6]u8 = undefined;
                        std.mem.writeInt(u32, p[0..4], from.ip, .little);
                        std.mem.writeInt(u16, p[4..6], from.port, .little);
                        self.sendHello(&reply, &p, from);
                    },
                    .here =>
                    {
                        const d = self.where_from orelse return;
                        if (!d.eql(from) or body.len != 6)
                        {
                            return;
                        }
                        const ip = std.mem.readInt(u32, body[0..4], .little);
                        const port = std.mem.readInt(u16, body[4..6], .little);
                        self.public.store(@as(u64, ip) << 16 | port, .release);
                    },
                    else => {},
                }
            },
            else =>
            {
                self.mutex.acquire();
                const c = self.conns.get(h.to) orelse
                {
                    self.mutex.release();
                    return;
                };
                c.mutex.acquire();
                self.mutex.release();
                defer c.mutex.release();
                self.onConnPacket(c, &h, body, signed, tag, from);
            },
        }
    }

    fn onSyn(self: *Endpoint, h: *const Head, body: []const u8, from: Addr) void
    {
        if (body.len != nonce_len or h.from == 0)
        {
            return;
        }
        self.mutex.acquire();
        defer self.mutex.release();
        // A repeated syn, perhaps through another address: answer it again.
        var it = self.conns.valueIterator();
        while (it.next()) |cp|
        {
            const c = cp.*;
            if (c.state == .half_open and c.peer_id == h.from and std.mem.eql(u8, &c.cn, body))
            {
                c.mutex.acquire();
                c.peer = from;
                self.sendSynAck(c);
                c.mutex.release();
                return;
            }
        }
        var half: usize = 0;
        var it2 = self.conns.valueIterator();
        while (it2.next()) |cp|
        {
            half += @intFromBool(cp.*.state == .half_open);
        }
        if (self.conns.count() >= max_conns or half >= 64)
        {
            return;
        }
        const c = Conn.create(self, .half_open) catch return;
        c.id = self.newId();
        while (c.id == h.from)
        {
            c.id = self.newId();
        }
        c.peer_id = h.from;
        c.peer = from;
        @memcpy(&c.cn, body);
        plat.randomBytes(&c.sn);
        c.key = connKey(self.secret, &c.cn, &c.sn);
        self.conns.put(std.heap.page_allocator, c.id, c) catch
        {
            c.destroy();
            return;
        };
        c.mutex.acquire();
        self.sendSynAck(c);
        c.mutex.release();
    }

    fn sendSynAck(self: *Endpoint, c: *Conn) void
    {
        _ = self;
        var h: Head = .{ .kind = .syn_ack };
        c.sendPacket(&h, &c.sn);
    }

    fn onConnPacket(self: *Endpoint, c: *Conn, h: *const Head, body: []const u8, signed: []const u8, tag: [tag_len]u8, from: Addr) void
    {
        if (c.state == .syn_sent)
        {
            if (h.kind != .syn_ack or body.len != nonce_len)
            {
                return;
            }
            const key = connKey(self.secret, &c.cn, body[0..nonce_len]);
            if (!openGcm(key, h.from, h.pn, signed, tag))
            {
                return;
            }
            c.key = key;
            @memcpy(&c.sn, body);
            c.peer_id = h.from;
            c.peer = from;
            c.state = .open;
            c.heard_ns = nowNs();
            // Proves this side holds the secret too.
            c.sendAck();
            c.cond.wakeAll();
            return;
        }
        if (c.state == .closed or h.from != c.peer_id or !openGcm(c.key, h.from, h.pn, signed, tag))
        {
            return;
        }
        if (self.drop_ppm > 0 and c.state == .open and (h.kind == .data or h.kind == .ack))
        {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            if (self.rng % 1_000_000 < self.drop_ppm)
            {
                return;
            }
        }
        c.heard_ns = nowNs();
        // The peer may have moved behind its NAT; answers follow its newest address.
        c.peer = from;
        if (c.state == .half_open)
        {
            c.state = .open;
            if (self.accept) |f|
            {
                // The new stream's thread starts once this packet is handled; the mutex is held.
                f(self.accept_ctx, c);
            }
            else
            {
                c.state = .closed;
                c.released = true;
                return;
            }
        }
        switch (h.kind)
        {
            .data => c.onData(h, body),
            .ack => c.onAck(h, body),
            .probe =>
            {
                if (h.flags & 1 != 0)
                {
                    if (std.mem.indexOfScalar(usize, &sizes, @intCast(h.win)) != null)
                    {
                        c.dgram = @intCast(h.win);
                        c.cwnd = @max(c.cwnd, 32 * c.mss());
                    }
                    return;
                }
                var pad: [max_dgram]u8 = @splat(0);
                var reply: Head = .{ .kind = .probe_ack, .win = h.win };
                c.sendPacket(&reply, pad[0..body.len]);
            },
            .probe_ack =>
            {
                if (std.mem.indexOfScalar(usize, &sizes, @intCast(h.win))) |i|
                {
                    c.probe_got[i] +|= 1;
                    c.cond.wakeAll();
                }
            },
            .fin =>
            {
                c.peer_fin = h.off;
                c.cond.wakeAll();
            },
            .syn_ack =>
            {
                // A repeat of the answer to our syn; the ack that opened the stream was lost.
                c.sendAck();
            },
            else => {},
        }
    }
};

const testing = std.testing;

const Echo = struct {
    got: std.atomic.Value(?*Conn) = .init(null),

    fn accept(ctx: ?*anyopaque, c: *Conn) void
    {
        const self: *Echo = @ptrCast(@alignCast(ctx.?));
        self.got.store(c, .release);
    }
};

fn loopback(port: u16) Addr
{
    return .{ .ip = @bitCast([4]u8{ 127, 0, 0, 1 }), .port = port };
}

fn sendPattern(c: *Conn, total: usize) void
{
    var buf: [100_000]u8 = undefined;
    var at: usize = 0;
    while (at < total)
    {
        const n = @min(buf.len, total - at);
        for (buf[0..n], 0..) |*b, i|
        {
            b.* = @truncate((at + i) *% 2654435761 >> 13);
        }
        c.write(buf[0..n]) catch return;
        at += n;
    }
}

fn transfer(drop_ppm: u32, total: usize) !f64
{
    const secret = "a test secret for the udp links, long enough";
    const server = try Endpoint.open(0, secret);
    defer server.stop();
    const client = try Endpoint.open(0, secret);
    defer client.stop();
    var echo: Echo = .{};
    server.accept = Echo.accept;
    server.accept_ctx = &echo;
    server.drop_ppm = drop_ppm;
    client.drop_ppm = drop_ppm;
    try server.start();
    try client.start();
    const c = try client.dial(&.{loopback(server.port)}, 3000);
    defer c.close();
    // The server learns of the stream from the client's first packet.
    try c.write("hi");
    const t0 = nowNs();
    var s: *Conn = undefined;
    while (true)
    {
        if (echo.got.load(.acquire)) |g|
        {
            s = g;
            break;
        }
        if (nowNs() - t0 > 3 * std.time.ns_per_s)
        {
            return error.NoAccept;
        }
        plat.sleepMs(1);
    }
    defer s.close();
    var two: [2]u8 = undefined;
    var got2: usize = 0;
    while (got2 < 2)
    {
        got2 += (try s.read(two[got2..], 2000)) orelse return error.Timeout;
    }
    try testing.expectEqualStrings("hi", &two);
    const sender = try std.Thread.spawn(.{}, sendPattern, .{ s, total });
    defer sender.join();
    var buf: [65536]u8 = undefined;
    var at: usize = 0;
    const start = nowNs();
    while (at < total)
    {
        const n = (try c.read(&buf, 5000)) orelse return error.Stalled;
        for (buf[0..n], 0..) |b, i|
        {
            const want: u8 = @truncate((at + i) *% 2654435761 >> 13);
            if (b != want)
            {
                return error.WrongByte;
            }
        }
        at += n;
    }
    return @as(f64, @floatFromInt(total)) / (@as(f64, @floatFromInt(nowNs() - start)) / 1e9);
}

test "a udp stream carries every byte in order on loopback" {
    const rate = try transfer(0, 64 << 20);
    std.debug.print("udp loopback: {d:.0} MB/s\n", .{rate / 1e6});
}

test "a udp stream carries every byte with 2% of packets dropped" {
    const rate = try transfer(20_000, 16 << 20);
    std.debug.print("udp loopback, 2% dropped: {d:.0} MB/s\n", .{rate / 1e6});
}

test "a udp stream is refused without the secret" {
    const server = try Endpoint.open(0, "the right secret for this test, long enough");
    defer server.stop();
    const client = try Endpoint.open(0, "a wrong secret for this test, also long enough");
    defer client.stop();
    var echo: Echo = .{};
    server.accept = Echo.accept;
    server.accept_ctx = &echo;
    try server.start();
    try client.start();
    try testing.expectError(error.UdpNoAnswer, client.dial(&.{loopback(server.port)}, 600));
    try testing.expect(echo.got.load(.acquire) == null);
}

test "an endpoint learns where its packets come from" {
    const secret = "a test secret for the udp links, long enough";
    const dash = try Endpoint.open(0, secret);
    defer dash.stop();
    const node = try Endpoint.open(0, secret);
    defer node.stop();
    try dash.start();
    try node.start();
    node.askWhere(loopback(dash.port), "n1");
    const t0 = nowNs();
    while (node.publicAddr() == null and nowNs() - t0 < 2 * std.time.ns_per_s)
    {
        plat.sleepMs(5);
    }
    const p = node.publicAddr() orelse return error.NoAnswer;
    try testing.expectEqual(node.port, p.port);
}

fn serveOne(c: *Conn, secret: []const u8) void
{
    defer c.close();
    const gpa = std.testing.allocator;
    var link = auth.Link.init(gpa, sock.invalid, false) catch return;
    defer link.deinit(gpa);
    link.pipe = c.pipe();
    var name: [64]u8 = undefined;
    _ = auth.handshakePeerServer(&link, secret, &name) catch return;
    const f = (link.recv(3000) catch return) orelse return;
    link.send(.answer, f.body) catch return;
}

test "a signed peer link runs over a udp stream" {
    const secret = "a test secret for the udp links, long enough";
    const server = try Endpoint.open(0, secret);
    defer server.stop();
    const client = try Endpoint.open(0, secret);
    defer client.stop();
    var echo: Echo = .{};
    server.accept = Echo.accept;
    server.accept_ctx = &echo;
    try server.start();
    try client.start();
    const c = try client.dial(&.{loopback(server.port)}, 3000);
    defer c.close();
    const gpa = std.testing.allocator;
    var link = try auth.Link.init(gpa, sock.invalid, true);
    defer link.deinit(gpa);
    link.pipe = c.pipe();
    var t: ?std.Thread = null;
    defer if (t) |th| th.join();
    // The hello opens the stream on the server's side, which then answers it.
    const hs = try std.Thread.spawn(.{}, auth.handshakePeerClient, .{ &link, secret, "n1" });
    const t0 = nowNs();
    while (echo.got.load(.acquire) == null and nowNs() - t0 < 3 * std.time.ns_per_s)
    {
        plat.sleepMs(1);
    }
    const s = echo.got.load(.acquire) orelse return error.NoAccept;
    t = try std.Thread.spawn(.{}, serveOne, .{ s, secret });
    hs.join();
    try link.send(.get, "{\"x\":1}");
    const f = (try link.recv(3000)) orelse return error.Timeout;
    try testing.expectEqual(auth.Kind.answer, f.kind);
    try testing.expectEqualStrings("{\"x\":1}", f.body);
}
