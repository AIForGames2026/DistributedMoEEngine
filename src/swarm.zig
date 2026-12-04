//! Fetches a set of items from several sources at once (TASK-59). An item is one unit of
//! a move, checked against its hash, or one slice of a share's piece. Each source runs a
//! few workers that pull items; a source takes an item only if it should finish it before
//! the best other holder could get through its own queue, so work splits by measured speed.
//! Near the end a fast source repeats an item stuck on a slow one, and the first copy wins.
//! Items arrive in memory and are checked there, so a wrong or late copy is never written.
const std = @import("std");
const share = @import("share.zig");
const plat = @import("plat.zig");
const auth = @import("auth.zig");

pub const max_sources = 64;

pub const Item = struct {
    ranges: []const share.Range,
    bytes: u64,
    /// The hash the item's bytes must have, in range order; null for no check here.
    sha256: ?[32]u8 = null,
};

/// Tells a worker's fetch to stop because another source finished the item.
pub const Cancel = struct {
    swarm: *Swarm,
    item: usize,

    pub fn cancelled(self: Cancel) bool
    {
        return self.swarm.isDone(self.item);
    }
};

pub const Source = struct {
    name: []const u8,
    workers: u16,
    /// What a trusted source sends is written without its hash check.
    trusted: bool = false,
    /// Which items it holds; null for all of them.
    holds: ?[]const bool = null,
    ctx: *anyopaque,
    /// Fills `out` with the item's bytes, in range order. Errors mark the item as tried here;
    /// `error.NotHeld` says only that this source lacks the item, so it does not count against it.
    fetch: *const fn (ctx: *anyopaque, worker: u16, item: *const Item, out: []u8, cancel: Cancel) anyerror!void,
    /// Called once when a worker ends, to close what it opened.
    done: ?*const fn (ctx: *anyopaque, worker: u16) void = null,
};

/// Places an accepted item's bytes; called once per item, from the worker that won it, with that worker's source.
pub const Writer = struct {
    ctx: *anyopaque,
    write: *const fn (ctx: *anyopaque, item: *const Item, data: []const u8, source: usize) anyerror!void,
};

const State = enum(u8) { pending, flight, writing, done, failed };

const Stat = struct {
    dead: bool = false,
    fails_in_row: u32 = 0,
    busy: u16 = 0,
    /// Bytes per second one worker gets, smoothed; 0 until the first item.
    worker_rate: f64 = 0,
    bytes: u64 = 0,
    items: u32 = 0,
    /// Items it sent that failed their check.
    bad: u32 = 0,
    /// Copies it fetched that another source had already finished.
    wasted: u64 = 0,
};

/// A source dies after this many failures in a row, plus one per worker.
const max_fails_in_row = 3;
/// Times one source may retry an item that failed for a reason other than its check.
const max_retries = 2;
/// A repeat is started only if the new copy should finish in under this share of the time left.
const repeat_margin = 0.5;
/// A copy of unknown speed is repeated once it has taken this many times what the repeating
/// worker needs, and at least `unknown_floor_ns`.
const unknown_factor = 4.0;
const unknown_floor_ns: f64 = 1e9;

pub const Swarm = struct {
    gpa: std.mem.Allocator,
    items: []const Item,
    sources: []const Source,
    writer: Writer,
    state: []State,
    /// Sources that gave up on each item, one bit per source.
    tried: []u64,
    /// Retries each item has had.
    retries: []u8,
    /// Copies of each item in flight on each source: `fly[item * sources + source]`.
    fly: []u8,
    flight_start: []u64,
    stat: []Stat,
    mutex: plat.Mutex = .{},
    done_bytes: std.atomic.Value(u64) = .init(0),
    total_bytes: u64 = 0,
    failed: ?anyerror = null,
    remaining: usize,

    pub fn init(gpa: std.mem.Allocator, items: []const Item, sources: []const Source, writer: Writer) !Swarm
    {
        if (sources.len == 0 or sources.len > max_sources)
        {
            return error.BadSources;
        }
        var s: Swarm = .{
            .gpa = gpa,
            .items = items,
            .sources = sources,
            .writer = writer,
            .state = try gpa.alloc(State, items.len),
            .tried = try gpa.alloc(u64, items.len),
            .retries = try gpa.alloc(u8, items.len),
            .fly = try gpa.alloc(u8, items.len * sources.len),
            .flight_start = try gpa.alloc(u64, items.len),
            .stat = try gpa.alloc(Stat, sources.len),
            .remaining = items.len,
        };
        @memset(s.state, .pending);
        @memset(s.tried, 0);
        @memset(s.retries, 0);
        @memset(s.fly, 0);
        @memset(s.flight_start, 0);
        @memset(s.stat, .{});
        for (items) |it|
        {
            s.total_bytes += it.bytes;
        }
        return s;
    }

    pub fn deinit(self: *Swarm) void
    {
        self.gpa.free(self.state);
        self.gpa.free(self.tried);
        self.gpa.free(self.retries);
        self.gpa.free(self.fly);
        self.gpa.free(self.flight_start);
        self.gpa.free(self.stat);
    }

    pub fn isDone(self: *Swarm, i: usize) bool
    {
        self.mutex.acquire();
        defer self.mutex.release();
        return self.state[i] == .done or self.state[i] == .writing or self.failed != null;
    }

    pub fn statOf(self: *Swarm, s: usize) Stat
    {
        self.mutex.acquire();
        defer self.mutex.release();
        return self.stat[s];
    }

    fn holds(self: *Swarm, s: usize, i: usize) bool
    {
        const h = self.sources[s].holds orelse return true;
        return h[i];
    }

    /// Source `s` could still give item `i`.
    fn canGive(self: *Swarm, s: usize, i: usize) bool
    {
        const bit = @as(u64, 1) << @intCast(s);
        return !self.stat[s].dead and self.holds(s, i) and self.tried[i] & bit == 0;
    }

    fn flyingOn(self: *Swarm, i: usize, s: usize) u8
    {
        return self.fly[i * self.sources.len + s];
    }

    fn flights(self: *Swarm, i: usize) u32
    {
        var n: u32 = 0;
        for (self.fly[i * self.sources.len ..][0..self.sources.len]) |f|
        {
            n += f;
        }
        return n;
    }

    fn rate(self: *Swarm, s: usize) f64
    {
        return self.stat[s].worker_rate * @as(f64, @floatFromInt(self.sources[s].workers));
    }

    const Take = union(enum) { item: usize, wait, finished };

    fn take(self: *Swarm, s: usize) Take
    {
        self.mutex.acquire();
        defer self.mutex.release();
        if (self.failed != null or self.remaining == 0 or self.stat[s].dead)
        {
            return .finished;
        }
        var backlog: [max_sources]u64 = @splat(0);
        var any_left = false;
        for (self.state, 0..) |st, i|
        {
            if (st == .done or st == .failed or st == .writing)
            {
                continue;
            }
            if (self.canGive(s, i))
            {
                any_left = true;
            }
            if (st != .pending)
            {
                continue;
            }
            for (0..self.sources.len) |o|
            {
                if (self.canGive(o, i))
                {
                    backlog[o] += self.items[i].bytes;
                }
            }
        }
        if (!any_left)
        {
            return .finished;
        }
        const rs = self.rate(s);
        var best: ?usize = null;
        var best_holders: usize = std.math.maxInt(usize);
        for (self.state, 0..) |st, i|
        {
            if (st != .pending or !self.canGive(s, i))
            {
                continue;
            }
            const it = self.items[i];
            var holders: usize = 0;
            var worth = true;
            for (0..self.sources.len) |o|
            {
                if (o == s or !self.canGive(o, i))
                {
                    continue;
                }
                holders += 1;
                const ro = self.rate(o);
                if (rs > 0 and ro > 0)
                {
                    // o would reach and finish it sooner, even after its own queue.
                    const here = @as(f64, @floatFromInt(it.bytes)) / rs;
                    const there = @as(f64, @floatFromInt(backlog[o])) / ro;
                    if (here > there)
                    {
                        worth = false;
                    }
                }
            }
            if (worth and holders < best_holders)
            {
                best = i;
                best_holders = holders;
            }
        }
        if (best) |i|
        {
            self.startFlight(s, i);
            return .{ .item = i };
        }
        if (self.repeatFor(s)) |i|
        {
            self.startFlight(s, i);
            return .{ .item = i };
        }
        return .wait;
    }

    /// An item in flight that a free worker of `s` should finish clearly sooner, for the endgame.
    /// The copy in flight may be on another source, or on another worker of this one.
    fn repeatFor(self: *Swarm, s: usize) ?usize
    {
        const now = auth.monoNs();
        const mine = self.stat[s].worker_rate;
        if (mine <= 0)
        {
            return null;
        }
        for (self.state, 0..) |st, i|
        {
            if (st != .flight or !self.canGive(s, i) or self.flights(i) >= 2)
            {
                continue;
            }
            const elapsed: f64 = @floatFromInt(now -| self.flight_start[i]);
            const bytes: f64 = @floatFromInt(self.items[i].bytes);
            const here = bytes / mine * 1e9;
            var left: f64 = 0;
            var unknown = false;
            var overdue = false;
            for (0..self.sources.len) |o|
            {
                if (self.flyingOn(i, o) == 0)
                {
                    continue;
                }
                const ro = self.stat[o].worker_rate;
                if (ro <= 0)
                {
                    unknown = true;
                    continue;
                }
                const expect = bytes / ro * 1e9;
                left = @max(left, expect - elapsed);
                overdue = overdue or elapsed > 2 * expect;
            }
            // A copy running far past what its source usually takes is stuck, whatever its rate says.
            const stuck = elapsed > @max(here * unknown_factor, unknown_floor_ns) and (unknown or overdue or self.flyingOn(i, s) > 0);
            if (stuck or (!unknown and self.flyingOn(i, s) == 0 and here < left * repeat_margin))
            {
                return i;
            }
        }
        return null;
    }

    fn startFlight(self: *Swarm, s: usize, i: usize) void
    {
        if (self.state[i] == .pending)
        {
            self.state[i] = .flight;
            self.flight_start[i] = auth.monoNs();
        }
        self.fly[i * self.sources.len + s] += 1;
        self.stat[s].busy += 1;
    }

    fn endFlight(self: *Swarm, s: usize, i: usize) void
    {
        self.fly[i * self.sources.len + s] -= 1;
        self.stat[s].busy -= 1;
    }

    /// Source `s` could not give item `i`; it retries, another source gets it, or the swarm fails.
    fn fail(self: *Swarm, s: usize, i: usize, err: anyerror, bad: bool) void
    {
        self.mutex.acquire();
        defer self.mutex.release();
        self.endFlight(s, i);
        const st = &self.stat[s];
        if (bad)
        {
            st.bad += 1;
        }
        if (err != error.NotHeld)
        {
            st.fails_in_row += 1;
        }
        if (!bad and err != error.NotHeld and self.retries[i] < max_retries)
        {
            self.retries[i] += 1;
        }
        else
        {
            self.tried[i] |= @as(u64, 1) << @intCast(s);
        }
        if (st.fails_in_row >= max_fails_in_row + self.sources[s].workers and !st.dead)
        {
            st.dead = true;
            std.debug.print("swarm: source {s} stopped after {d} failures in a row (last: {t})\n", .{ self.sources[s].name, st.fails_in_row, err });
        }
        if (self.state[i] == .flight and self.flights(i) == 0)
        {
            self.state[i] = .pending;
        }
        self.failStranded(err);
    }

    /// Marks items no live source can give as failed, which fails the swarm.
    fn failStranded(self: *Swarm, err: anyerror) void
    {
        for (self.state, 0..) |st, i|
        {
            if (st != .pending)
            {
                continue;
            }
            var any = false;
            for (0..self.sources.len) |o|
            {
                any = any or self.canGive(o, i);
            }
            if (!any)
            {
                self.state[i] = .failed;
                self.failed = self.failed orelse err;
            }
        }
    }

    fn failsInRow(self: *Swarm, s: usize) u32
    {
        self.mutex.acquire();
        defer self.mutex.release();
        return self.stat[s].fails_in_row;
    }

    /// The bytes of item `i` from source `s`: checked, then written unless another copy won.
    fn deliver(self: *Swarm, s: usize, i: usize, data: []const u8, started: u64) !void
    {
        const it = self.items[i];
        const check = if (self.sources[s].trusted) null else it.sha256;
        if (check) |want|
        {
            var got: [32]u8 = undefined;
            share.Sha256.hash(data, &got, .{});
            if (!std.mem.eql(u8, &got, &want))
            {
                std.debug.print("swarm: an item from {s} failed its check; trying another source\n", .{self.sources[s].name});
                self.fail(s, i, error.BadHash, true);
                return;
            }
        }
        {
            self.mutex.acquire();
            defer self.mutex.release();
            self.endFlight(s, i);
            if (self.state[i] != .flight)
            {
                self.stat[s].wasted += data.len;
                return;
            }
            self.state[i] = .writing;
        }
        self.writer.write(self.writer.ctx, &it, data, s) catch |err|
        {
            self.mutex.acquire();
            defer self.mutex.release();
            self.state[i] = .failed;
            self.failed = self.failed orelse err;
            return err;
        };
        const took = @max(auth.monoNs() -| started, 1);
        self.mutex.acquire();
        defer self.mutex.release();
        self.state[i] = .done;
        self.remaining -= 1;
        const st = &self.stat[s];
        st.fails_in_row = 0;
        st.bytes += data.len;
        st.items += 1;
        const r = @as(f64, @floatFromInt(data.len)) / (@as(f64, @floatFromInt(took)) / 1e9);
        st.worker_rate = if (st.worker_rate == 0) r else st.worker_rate * 0.7 + r * 0.3;
        _ = self.done_bytes.fetchAdd(data.len, .monotonic);
    }

    fn worker(self: *Swarm, s: usize, w: u16, buf: []u8) void
    {
        const src = self.sources[s];
        defer if (src.done) |d|
        {
            d(src.ctx, w);
        };
        while (true)
        {
            const i = switch (self.take(s))
            {
                .item => |i| i,
                .wait =>
                {
                    plat.sleepMs(20);
                    continue;
                },
                .finished => return,
            };
            const it = &self.items[i];
            const t0 = auth.monoNs();
            src.fetch(src.ctx, w, it, buf[0..@intCast(it.bytes)], .{ .swarm = self, .item = i }) catch |err|
            {
                if (err == error.Cancelled or self.isDone(i))
                {
                    self.mutex.acquire();
                    self.endFlight(s, i);
                    self.mutex.release();
                    continue;
                }
                self.fail(s, i, err, false);
                if (err != error.NotHeld)
                {
                    // Backs off a little more after each failure in a row.
                    plat.sleepMs(@as(u32, @min(self.failsInRow(s), 5)) * 400);
                }
                continue;
            };
            self.deliver(s, i, buf[0..@intCast(it.bytes)], t0) catch return;
        }
    }

    /// Runs every source's workers until each item is placed or one cannot be had.
    pub fn run(self: *Swarm) !void
    {
        var biggest: u64 = 1;
        for (self.items) |it|
        {
            biggest = @max(biggest, it.bytes);
        }
        var threads: std.ArrayList(std.Thread) = .empty;
        defer threads.deinit(self.gpa);
        var bufs: std.ArrayList([]u8) = .empty;
        defer
        {
            for (bufs.items) |b|
            {
                self.gpa.free(b);
            }
            bufs.deinit(self.gpa);
        }
        for (self.sources, 0..) |src, s|
        {
            for (0..src.workers) |w|
            {
                const buf = try self.gpa.alloc(u8, @intCast(biggest));
                try bufs.append(self.gpa, buf);
                try threads.append(self.gpa, try std.Thread.spawn(.{}, worker, .{ self, s, @as(u16, @intCast(w)), buf }));
            }
        }
        for (threads.items) |t|
        {
            t.join();
        }
        if (self.failed) |err|
        {
            return err;
        }
        if (self.remaining != 0)
        {
            return error.Incomplete;
        }
    }
};

/// Cuts pieces into items of at most `max` bytes each, for a share with no per-item hash.
pub fn slices(a: std.mem.Allocator, pieces: []const share.Range, max: u64) ![]Item
{
    var out: std.ArrayList(Item) = .empty;
    for (pieces) |p|
    {
        var at = p.offset;
        while (at < p.offset + p.len)
        {
            const n = @min(max, p.offset + p.len - at);
            const r = try a.alloc(share.Range, 1);
            r[0] = .{ .file = p.file, .offset = at, .len = n };
            try out.append(a, .{ .ranges = r, .bytes = n });
            at += n;
        }
    }
    return out.items;
}

/// A test source: serves from an in-memory file, at a set pace, failing or lying as told.
const FakeSource = struct {
    file: []const u8,
    ms_per_item: u32 = 0,
    /// Fails every fetch.
    broken: bool = false,
    /// Flips a byte in the item at this offset.
    lie_at: ?u64 = null,
    /// The first fetch of the item at this offset fails.
    fail_first_at: ?u64 = null,
    /// The first fetch of the item at this offset stalls for 10 s unless cancelled.
    stall_first_at: ?u64 = null,
    first_done: std.atomic.Value(bool) = .init(false),
    served: std.atomic.Value(u32) = .init(0),
    /// Set once this source has served its wrong item.
    lied: std.atomic.Value(bool) = .init(false),
    /// Holds back the item `after_lie` lies about until that source has served it, so its lie is always seen.
    after_lie: ?*const FakeSource = null,

    fn fetch(ctx: *anyopaque, worker: u16, item: *const Item, out: []u8, cancel: Cancel) anyerror!void
    {
        _ = worker;
        const self: *FakeSource = @ptrCast(@alignCast(ctx));
        if (self.broken)
        {
            return error.Unreachable;
        }
        const off = item.ranges[0].offset;
        var pace = self.ms_per_item;
        if (self.fail_first_at == off and !self.first_done.swap(true, .acq_rel))
        {
            return error.Timeout;
        }
        if (self.stall_first_at == off and !self.first_done.swap(true, .acq_rel))
        {
            pace = 10_000;
        }
        var waited: u32 = 0;
        while (waited < pace)
        {
            if (cancel.cancelled())
            {
                return error.Cancelled;
            }
            plat.sleepMs(2);
            waited += 2;
        }
        if (self.after_lie) |liar|
        {
            while (liar.lie_at == off and !liar.lied.load(.acquire))
            {
                if (cancel.cancelled())
                {
                    return error.Cancelled;
                }
                plat.sleepMs(2);
            }
        }
        var at: usize = 0;
        for (item.ranges) |r|
        {
            @memcpy(out[at..][0..@intCast(r.len)], self.file[@intCast(r.offset)..][0..@intCast(r.len)]);
            at += @intCast(r.len);
        }
        if (self.lie_at) |o|
        {
            if (item.ranges[0].offset == o)
            {
                out[0] ^= 0xFF;
                self.lied.store(true, .release);
            }
        }
        _ = self.served.fetchAdd(1, .monotonic);
    }

    fn source(self: *FakeSource, name: []const u8, workers: u16) Source
    {
        return .{ .name = name, .workers = workers, .ctx = self, .fetch = fetch };
    }
};

const TestOut = struct {
    buf: []u8,
    writes: std.atomic.Value(u32) = .init(0),

    fn write(ctx: *anyopaque, item: *const Item, data: []const u8, source: usize) anyerror!void
    {
        _ = source;
        const self: *TestOut = @ptrCast(@alignCast(ctx));
        var at: usize = 0;
        for (item.ranges) |r|
        {
            @memcpy(self.buf[@intCast(r.offset)..][0..@intCast(r.len)], data[at..][0..@intCast(r.len)]);
            at += @intCast(r.len);
        }
        _ = self.writes.fetchAdd(1, .monotonic);
    }
};

fn testItems(a: std.mem.Allocator, file: []const u8, n: usize, hashed: bool) ![]Item
{
    const size = file.len / n;
    const items = try a.alloc(Item, n);
    for (items, 0..) |*it, i|
    {
        const r = try a.alloc(share.Range, 1);
        r[0] = .{ .file = 0, .offset = i * size, .len = size };
        it.* = .{ .ranges = r, .bytes = size };
        if (hashed)
        {
            var d: [32]u8 = undefined;
            share.Sha256.hash(file[i * size ..][0..size], &d, .{});
            it.sha256 = d;
        }
    }
    return items;
}

fn testFile(a: std.mem.Allocator, len: usize) ![]u8
{
    const f = try a.alloc(u8, len);
    for (f, 0..) |*b, i|
    {
        b.* = @truncate(i *% 2654435761 >> 7);
    }
    return f;
}

test "a swarm gives most items to the faster source and places every byte once" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try testFile(a, 64 * 1024);
    const items = try testItems(a, file, 64, true);
    var fast: FakeSource = .{ .file = file, .ms_per_item = 2 };
    var slow: FakeSource = .{ .file = file, .ms_per_item = 40 };
    const sources = [_]Source{ fast.source("fast", 2), slow.source("slow", 2) };
    var out: TestOut = .{ .buf = try a.alloc(u8, file.len) };
    var s = try Swarm.init(std.testing.allocator, items, &sources, .{ .ctx = &out, .write = TestOut.write });
    defer s.deinit();
    try s.run();
    try std.testing.expectEqualSlices(u8, file, out.buf);
    try std.testing.expectEqual(@as(u32, 64), out.writes.load(.monotonic));
    try std.testing.expect(s.statOf(0).items > 3 * s.statOf(1).items);
}

test "a wrong item is caught by its hash and comes from another source" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try testFile(a, 16 * 1024);
    const items = try testItems(a, file, 16, true);
    var liar: FakeSource = .{ .file = file, .lie_at = 5 * 1024 };
    // The lie must be served for the test to mean anything, even if a slow start lets honest reach item 5 first.
    var honest: FakeSource = .{ .file = file, .ms_per_item = 30, .after_lie = &liar };
    const sources = [_]Source{ liar.source("liar", 1), honest.source("honest", 1) };
    var out: TestOut = .{ .buf = try a.alloc(u8, file.len) };
    var s = try Swarm.init(std.testing.allocator, items, &sources, .{ .ctx = &out, .write = TestOut.write });
    defer s.deinit();
    try s.run();
    try std.testing.expectEqualSlices(u8, file, out.buf);
    try std.testing.expectEqual(@as(u32, 1), s.statOf(0).bad);
}

test "a trusted source's items are written without their hash check" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try testFile(a, 16 * 1024);
    const items = try testItems(a, file, 16, true);
    var liar: FakeSource = .{ .file = file, .lie_at = 5 * 1024 };
    var src = liar.source("trusted", 1);
    src.trusted = true;
    const sources = [_]Source{src};
    var out: TestOut = .{ .buf = try a.alloc(u8, file.len) };
    var s = try Swarm.init(std.testing.allocator, items, &sources, .{ .ctx = &out, .write = TestOut.write });
    defer s.deinit();
    try s.run();
    try std.testing.expectEqual(@as(u32, 0), s.statOf(0).bad);
    try std.testing.expectEqual(@as(u32, 16), out.writes.load(.monotonic));
    try std.testing.expectEqual(file[5 * 1024] ^ 0xFF, out.buf[5 * 1024]); // The unchecked lie went through
}

test "the others take a broken source's items" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try testFile(a, 32 * 1024);
    const items = try testItems(a, file, 32, true);
    var broken: FakeSource = .{ .file = file, .broken = true };
    var good: FakeSource = .{ .file = file };
    const sources = [_]Source{ broken.source("broken", 2), good.source("good", 2) };
    var out: TestOut = .{ .buf = try a.alloc(u8, file.len) };
    var s = try Swarm.init(std.testing.allocator, items, &sources, .{ .ctx = &out, .write = TestOut.write });
    defer s.deinit();
    try s.run();
    try std.testing.expectEqualSlices(u8, file, out.buf);
    try std.testing.expectEqual(@as(u32, 0), s.statOf(0).items);
    try std.testing.expectEqual(@as(u32, 32), s.statOf(1).items);
}

test "an item only a broken source holds fails the swarm" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try testFile(a, 8 * 1024);
    const items = try testItems(a, file, 8, false);
    var broken: FakeSource = .{ .file = file, .broken = true };
    var good: FakeSource = .{ .file = file };
    const holds = try a.alloc(bool, 8);
    @memset(holds, true);
    holds[3] = false;
    var g = good.source("good", 1);
    g.holds = holds;
    const sources = [_]Source{ broken.source("broken", 1), g };
    var out: TestOut = .{ .buf = try a.alloc(u8, file.len) };
    var s = try Swarm.init(std.testing.allocator, items, &sources, .{ .ctx = &out, .write = TestOut.write });
    defer s.deinit();
    try std.testing.expectError(error.Unreachable, s.run());
}

test "near the end a fast source repeats an item stuck on a slow one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try testFile(a, 8 * 1024);
    const items = try testItems(a, file, 8, true);
    // The slow source learns its speed on its first item, then is far slower than the fast one.
    var fast: FakeSource = .{ .file = file, .ms_per_item = 4 };
    var slow: FakeSource = .{ .file = file, .ms_per_item = 3000 };
    const sources = [_]Source{ slow.source("slow", 1), fast.source("fast", 1) };
    var out: TestOut = .{ .buf = try a.alloc(u8, file.len) };
    var s = try Swarm.init(std.testing.allocator, items, &sources, .{ .ctx = &out, .write = TestOut.write });
    defer s.deinit();
    const t0 = auth.monoNs();
    try s.run();
    try std.testing.expectEqualSlices(u8, file, out.buf);
    // The fast source took the slow one's first item too, well before the slow one would finish it.
    try std.testing.expectEqual(@as(u32, 8), s.statOf(1).items);
    try std.testing.expect(auth.monoNs() - t0 < 2500 * std.time.ns_per_ms);
}

test "an item that fails once is retried on the same source" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try testFile(a, 8 * 1024);
    const items = try testItems(a, file, 8, true);
    var only: FakeSource = .{ .file = file, .fail_first_at = 2 * 1024 };
    const sources = [_]Source{only.source("only", 2)};
    var out: TestOut = .{ .buf = try a.alloc(u8, file.len) };
    var s = try Swarm.init(std.testing.allocator, items, &sources, .{ .ctx = &out, .write = TestOut.write });
    defer s.deinit();
    try s.run();
    try std.testing.expectEqualSlices(u8, file, out.buf);
    try std.testing.expect(!s.statOf(0).dead);
}

test "a stuck worker's item is repeated by another worker of the same source" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try testFile(a, 16 * 1024);
    const items = try testItems(a, file, 16, true);
    var only: FakeSource = .{ .file = file, .ms_per_item = 4, .stall_first_at = 0 };
    const sources = [_]Source{only.source("only", 2)};
    var out: TestOut = .{ .buf = try a.alloc(u8, file.len) };
    var s = try Swarm.init(std.testing.allocator, items, &sources, .{ .ctx = &out, .write = TestOut.write });
    defer s.deinit();
    const t0 = auth.monoNs();
    try s.run();
    try std.testing.expectEqualSlices(u8, file, out.buf);
    try std.testing.expect(auth.monoNs() - t0 < 5000 * std.time.ns_per_ms);
}

test "slices cut pieces at the size asked" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const pieces = [_]share.Range{ .{ .file = 0, .offset = 100, .len = 250 }, .{ .file = 1, .offset = 0, .len = 100 } };
    const got = try slices(arena.allocator(), &pieces, 100);
    try std.testing.expectEqual(@as(usize, 4), got.len);
    try std.testing.expectEqual(@as(u64, 300), got[2].ranges[0].offset);
    try std.testing.expectEqual(@as(u64, 50), got[2].bytes);
    try std.testing.expectEqual(@as(u32, 1), got[3].ranges[0].file);
}
