//! Expert placement (TASK-56): which rank holds each (layer, expert), and in which
//! tier of that rank's memory or storage. Written by the dashboard's planner and
//! read by every rank (`--placement FILE`):
//!
//!   tfplace 1
//!   ranks R layers L experts E
//!   LAYER TOKEN...        (one line per layer with experts, one token per expert)
//!
//! Each token is a tier letter and a rank: `v0` (rank 0, device memory), `r1`
//! (rank 1, host memory), `n2` (rank 2, streamed from NVMe), `h1` (from a hard
//! disk). On a rank without a GPU, `v` means host memory too; on one whose GPU
//! shares host memory (GB10), `v` and `r` are the same. The older manifest, one
//! `RANK FIRST-LAST` range per line for every layer, is still read, with every
//! expert held in memory.
const std = @import("std");

pub const max_ranks = 64;

pub const Tier = enum(u8)
{
    vram,
    ram,
    nvme,
    hdd,

    pub fn letter(self: Tier) u8
    {
        return "vrnh"[@intFromEnum(self)];
    }

    pub fn fromLetter(c: u8) ?Tier
    {
        return switch (c)
        {
            'v' => .vram,
            'r' => .ram,
            'n' => .nvme,
            'h' => .hdd,
            else => null,
        };
    }

    /// Streamed from storage through the expert cache, rather than held in memory.
    pub fn streamed(self: Tier) bool
    {
        return self == .nvme or self == .hdd;
    }

    pub fn name(self: Tier) []const u8
    {
        return switch (self)
        {
            .vram => "VRAM",
            .ram => "RAM",
            .nvme => "NVMe",
            .hdd => "HDD",
        };
    }
};

pub const tiers = [_]Tier{ .vram, .ram, .nvme, .hdd };

pub const Placement = struct {
    ranks: u32,
    layers: u32,
    experts: u32,
    /// Per (layer, expert), `layer * experts + expert`.
    owner: []u8,
    tier: []Tier,

    pub fn alloc(a: std.mem.Allocator, ranks: usize, layers: usize, experts: usize) !Placement
    {
        if (ranks == 0 or ranks > max_ranks or layers == 0 or experts == 0)
        {
            return error.BadPlacement;
        }
        const owner = try a.alloc(u8, layers * experts);
        errdefer a.free(owner);
        const tier = try a.alloc(Tier, layers * experts);
        @memset(owner, 0);
        @memset(tier, .vram);
        return .{ .ranks = @intCast(ranks), .layers = @intCast(layers), .experts = @intCast(experts), .owner = owner, .tier = tier };
    }

    pub fn deinit(self: *Placement, a: std.mem.Allocator) void
    {
        a.free(self.owner);
        a.free(self.tier);
        self.* = undefined;
    }

    pub fn clone(self: Placement, a: std.mem.Allocator) !Placement
    {
        const p = try alloc(a, self.ranks, self.layers, self.experts);
        @memcpy(p.owner, self.owner);
        @memcpy(p.tier, self.tier);
        return p;
    }

    /// Today's split for `ranks` processes: equal contiguous ranges of expert
    /// indexes, the same in every layer, all held in memory. `sizes` gives each layer's
    /// expert count where layers differ (Bolt, TASK-50).
    pub fn even(a: std.mem.Allocator, ranks: usize, layers: usize, experts: usize, sizes: ?[]const u32) !Placement
    {
        const p = try alloc(a, ranks, layers, experts);
        for (p.owner, 0..) |*o, k|
        {
            o.* = evenOwner(k % experts, if (sizes) |s| s[k / experts] else experts, experts, ranks);
        }
        return p;
    }

    /// The owners of one layer's experts.
    pub fn row(self: Placement, layer: usize) []const u8
    {
        return self.owner[layer * self.experts ..][0..self.experts];
    }

    pub fn ownerOf(self: Placement, layer: usize, expert: usize) u8
    {
        return self.owner[layer * self.experts + expert];
    }

    /// Marks the keys `rank` holds in any of `which` tiers (all tiers if null).
    pub fn mask(self: Placement, out: []bool, rank: usize, which: ?[]const Tier) void
    {
        for (out, self.owner, self.tier) |*m, o, t|
        {
            m.* = o == rank and (which == null or std.mem.indexOfScalar(Tier, which.?, t) != null);
        }
    }

    /// Keys `rank` holds in `tier`, skipping the first `dense` layers.
    pub fn count(self: Placement, rank: usize, tier: ?Tier, dense: usize) usize
    {
        var n: usize = 0;
        for (self.owner[dense * self.experts ..], self.tier[dense * self.experts ..]) |o, t|
        {
            n += @intFromBool(o == rank and (tier == null or t == tier.?));
        }
        return n;
    }

    /// The same owner for each expert index in every layer, as the tracker announces them.
    pub fn uniformOwners(self: Placement) bool
    {
        const last = self.row(self.layers - 1);
        for (self.owner, 0..) |o, k|
        {
            if (o != last[k % self.experts])
            {
                return false;
            }
        }
        return true;
    }

    pub fn sameOwners(self: Placement, other: Placement) bool
    {
        return self.layers == other.layers and self.experts == other.experts and std.mem.eql(u8, self.owner, other.owner);
    }

    /// Every layer the same and every expert in memory: the older manifest's shape.
    pub fn uniform(self: Placement) bool
    {
        for (self.owner, self.tier, 0..) |o, t, k|
        {
            if (t != .vram or o != self.owner[k % self.experts])
            {
                return false;
            }
        }
        return true;
    }

    /// Reads either format. `layers` and `experts` come from the model, and the
    /// older manifest needs `ranks` (0 takes the highest rank it names).
    pub fn parse(a: std.mem.Allocator, text: []const u8, layers: usize, experts: usize, ranks: usize) !Placement
    {
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        const first = std.mem.trim(u8, lines.peek() orelse return error.BadPlacement, " \r\t");
        if (!std.mem.eql(u8, first, "tfplace 1"))
        {
            return parseRanges(a, text, layers, experts, ranks);
        }
        _ = lines.next();
        var head = std.mem.tokenizeAny(u8, lines.next() orelse return error.BadPlacement, " \r\t");
        const r = try field(&head, "ranks");
        const l = try field(&head, "layers");
        const e = try field(&head, "experts");
        if (l != layers or e != experts or (ranks != 0 and r != ranks))
        {
            return error.PlacementMismatch;
        }
        var p = try alloc(a, r, l, e);
        errdefer p.deinit(a);
        const seen = try a.alloc(bool, l);
        defer a.free(seen);
        @memset(seen, false);
        while (lines.next()) |raw|
        {
            const line = std.mem.trim(u8, raw, " \r\t");
            if (line.len == 0 or line[0] == '#')
            {
                continue;
            }
            var f = std.mem.tokenizeAny(u8, line, " \t");
            const layer = std.fmt.parseInt(usize, f.next().?, 10) catch return error.BadPlacement;
            if (layer >= l or seen[layer])
            {
                return error.BadPlacement;
            }
            seen[layer] = true;
            for (0..e) |x|
            {
                const tok = f.next() orelse return error.BadPlacement;
                if (tok.len < 2)
                {
                    return error.BadPlacement;
                }
                const t = Tier.fromLetter(tok[0]) orelse return error.BadPlacement;
                const o = std.fmt.parseInt(u8, tok[1..], 10) catch return error.BadPlacement;
                if (o >= r)
                {
                    return error.BadPlacement;
                }
                p.owner[layer * e + x] = o;
                p.tier[layer * e + x] = t;
            }
            if (f.next() != null)
            {
                return error.BadPlacement;
            }
        }
        // Layers left out (dense ones) stay with rank 0.
        return p;
    }

    fn field(it: *std.mem.TokenIterator(u8, .any), comptime label: []const u8) !usize
    {
        const k = it.next() orelse return error.BadPlacement;
        if (!std.mem.eql(u8, k, label))
        {
            return error.BadPlacement;
        }
        return std.fmt.parseInt(usize, it.next() orelse return error.BadPlacement, 10) catch error.BadPlacement;
    }

    fn parseRanges(a: std.mem.Allocator, text: []const u8, layers: usize, experts: usize, ranks_in: usize) !Placement
    {
        const ranks = if (ranks_in != 0) ranks_in else try rangeRanks(text);
        const row_owner = try a.alloc(u8, experts);
        defer a.free(row_owner);
        @memset(row_owner, 0xFF);
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |line|
        {
            const l = std.mem.trim(u8, line, " \r\t");
            if (l.len == 0 or l[0] == '#')
            {
                continue;
            }
            var f = std.mem.tokenizeAny(u8, l, " \t");
            const rank = std.fmt.parseInt(u8, f.next().?, 10) catch return error.BadPlacement;
            var r = std.mem.splitScalar(u8, f.next() orelse return error.BadPlacement, '-');
            const lo = std.fmt.parseInt(usize, r.next().?, 10) catch return error.BadPlacement;
            const hi = std.fmt.parseInt(usize, r.next() orelse return error.BadPlacement, 10) catch return error.BadPlacement;
            if (rank >= ranks or hi < lo or hi >= experts)
            {
                return error.BadPlacement;
            }
            @memset(row_owner[lo .. hi + 1], rank);
        }
        if (std.mem.indexOfScalar(u8, row_owner, 0xFF) != null)
        {
            return error.BadPlacement;
        }
        const p = try alloc(a, ranks, layers, experts);
        for (0..layers) |layer|
        {
            @memcpy(p.owner[layer * experts ..][0..experts], row_owner);
        }
        return p;
    }

    /// The highest rank an older manifest names, plus one.
    pub fn rangeRanks(text: []const u8) !usize
    {
        var most: usize = 0;
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |line|
        {
            const l = std.mem.trim(u8, line, " \r\t");
            if (l.len == 0 or l[0] == '#')
            {
                continue;
            }
            var f = std.mem.tokenizeAny(u8, l, " \t");
            most = @max(most, @as(usize, std.fmt.parseInt(u8, f.next().?, 10) catch return error.BadPlacement) + 1);
        }
        return most;
    }

    /// Ranks a placement file names, without the model (0 if it does not say).
    pub fn ranksOf(text: []const u8) !usize
    {
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        const first = std.mem.trim(u8, lines.next() orelse return error.BadPlacement, " \r\t");
        if (!std.mem.eql(u8, first, "tfplace 1"))
        {
            return rangeRanks(text);
        }
        var head = std.mem.tokenizeAny(u8, lines.next() orelse return error.BadPlacement, " \r\t");
        return field(&head, "ranks");
    }

    /// Writes the `tfplace 1` form, skipping the first `dense` layers.
    pub fn write(self: Placement, w: *std.Io.Writer, dense: usize) !void
    {
        try w.print("tfplace 1\nranks {d} layers {d} experts {d}\n", .{ self.ranks, self.layers, self.experts });
        for (dense..self.layers) |layer|
        {
            try w.print("{d}", .{layer});
            for (0..self.experts) |e|
            {
                const k = layer * self.experts + e;
                try w.print(" {c}{d}", .{ self.tier[k].letter(), self.owner[k] });
            }
            try w.writeByte('\n');
        }
    }

    pub fn toText(self: Placement, a: std.mem.Allocator, dense: usize) ![]u8
    {
        var out: std.Io.Writer.Allocating = .init(a);
        errdefer out.deinit();
        try self.write(&out.writer, dense);
        return out.toOwnedSlice();
    }
};

/// Owners as text, one character per (layer, expert): '0' plus the rank. Share records and commands carry them.
/// The even split's owner of `expert` in a layer of `size` experts; experts past it, or in a layer with none, by `experts`.
fn evenOwner(expert: usize, size: usize, experts: usize, ranks: usize) u8
{
    const of = if (expert < size) size else experts;
    return @intCast(expert * ranks / of);
}

/// Each layer's expert count from the bytes of its experts: those holding any.
pub fn sizesOf(a: std.mem.Allocator, m: Model) ![]u32
{
    const out = try a.alloc(u32, m.layers);
    for (out, 0..) |*s, l|
    {
        s.* = 0;
        for (m.bytes[l * m.experts ..][0..m.experts]) |b|
        {
            s.* += @intFromBool(b > 0);
        }
    }
    return out;
}

pub fn encodeOwners(a: std.mem.Allocator, owner: []const u8) ![]u8
{
    const out = try a.alloc(u8, owner.len);
    for (out, owner) |*c, o|
    {
        c.* = '0' + o;
    }
    return out;
}

pub fn decodeOwners(a: std.mem.Allocator, text: []const u8, ranks: usize) ![]u8
{
    const out = try a.alloc(u8, text.len);
    errdefer a.free(out);
    for (out, text) |*o, c|
    {
        if (c < '0' or c - '0' >= ranks)
        {
            return error.BadOwners;
        }
        o.* = c - '0';
    }
    return out;
}

pub const Policy = enum
{
    /// The hottest experts on the fastest, closest tiers.
    tiered,
    /// Today's owners (equal ranges of expert indexes), each rank filling its tiers in layer order.
    equal,
    /// An equal share of what fits in VRAM, then of RAM, then of storage, without use counts.
    equal_by_tier,
};

/// What one rank may give, after its own limits and the operator's caps.
pub const Room = struct {
    vram: u64 = 0,
    ram: u64 = 0,
    /// Storage for the experts it owns; maxInt when it already holds them.
    disk: u64 = 0,
    /// The kind of drive its models folder is on: `.nvme` or `.hdd`.
    disk_kind: Tier = .nvme,
    /// Round trip to rank 0, in milliseconds (0 for rank 0).
    rtt_ms: f64 = 0,
    /// Runs experts on a GPU; without one, host memory runs them on the CPU.
    gpu: bool = false,
    /// The GPU reads host memory in place (GB10): VRAM and RAM are one tier, given as `vram`.
    unified: bool = false,
    /// Whether streaming from storage is allowed at all.
    stream: bool = true,
    /// Rank 0 only routes: it takes no experts, whatever its other fields say.
    routes: bool = false,
};

pub const Model = struct {
    layers: usize,
    experts: usize,
    dense_layers: usize = 0,
    /// Bytes of each (layer, expert)'s weights.
    bytes: []const u64,
};

pub const Options = struct {
    policy: Policy = .tiered,
    /// Cost of each millisecond of a rank's round trip, against the tiers' costs.
    latency_weight: f64 = 1.0,
    /// Expert-cache slots a rank that streams experts needs in memory.
    cache_slots: usize = 64,
    /// Expert calls per (layer, expert); ignored by the equal policies.
    use: ?[]const u64 = null,
    /// Owners to keep (a share already made for them): only tiers are chosen.
    owners: ?[]const u8 = null,
    /// Where each (layer, expert) is held now (TASK-57): it stays there unless another rank is
    /// clearly cheaper, so a rebalance moves only what pays; maxInt for a unit no rank keeps.
    current: ?[]const u8 = null,
};

/// How much cheaper another rank must be before a held unit moves to it.
pub const stay_band: f64 = 0.5;

/// Relative cost of one expert call from each tier, before latency.
pub fn tierCost(r: Room, t: Tier) f64
{
    return switch (t)
    {
        .vram => 1,
        .ram => if (r.gpu) 2 else 8,
        .nvme => 20,
        .hdd => 200,
    };
}

/// Bytes `r` may give in tier `t`, for experts held in memory or streamed.
fn tierRoom(r: Room, t: Tier) u64
{
    if (r.routes)
    {
        return 0;
    }
    return switch (t)
    {
        .vram => if (r.gpu or r.unified) r.vram else 0,
        .ram => if (r.unified) 0 else r.ram,
        .nvme => if (r.stream and r.disk_kind == .nvme) r.disk else 0,
        .hdd => if (r.stream and r.disk_kind == .hdd) r.disk else 0,
    };
}

/// The tier a rank's expert-cache slots live in: host memory, or the shared memory on GB10.
fn slotTier(r: Room) Tier
{
    return if (r.unified or (!r.gpu and r.ram == 0)) .vram else .ram;
}

const Left = struct {
    tier: [4]u64,
    disk: u64,
};

/// Makes a placement for `rooms.len` ranks (rank 0 first).
pub fn plan(a: std.mem.Allocator, m: Model, rooms: []const Room, o: Options) !Placement
{
    if (rooms.len == 0 or rooms.len > max_ranks or m.bytes.len != m.layers * m.experts)
    {
        return error.BadPlacement;
    }
    var p = try Placement.alloc(a, rooms.len, m.layers, m.experts);
    errdefer p.deinit(a);
    const reserve = try a.alloc(bool, rooms.len);
    defer a.free(reserve);
    @memset(reserve, false);
    // A rank that ends up streaming needs room for its cache slots; plan again with it set aside.
    var tries: usize = 0;
    while (tries <= rooms.len) : (tries += 1)
    {
        try planOnce(a, m, rooms, o, reserve, &p);
        var changed = false;
        for (reserve, 0..) |*res, r|
        {
            const streams = p.count(r, .nvme, m.dense_layers) + p.count(r, .hdd, m.dense_layers) > 0;
            if (streams and !res.*)
            {
                res.* = true;
                changed = true;
            }
        }
        if (!changed)
        {
            return p;
        }
    }
    return p;
}

fn biggest(m: Model) u64
{
    var b: u64 = 0;
    for (m.bytes) |x|
    {
        b = @max(b, x);
    }
    return b;
}

fn planOnce(a: std.mem.Allocator, m: Model, rooms: []const Room, o: Options, reserve: []const bool, p: *Placement) !void
{
    const left = try a.alloc(Left, rooms.len);
    defer a.free(left);
    const slot_bytes = biggest(m) * o.cache_slots;
    for (left, rooms, reserve) |*l, r, res|
    {
        for (tiers, 0..) |t, i|
        {
            l.tier[i] = tierRoom(r, t);
        }
        l.disk = r.disk;
        if (res)
        {
            const st = @intFromEnum(slotTier(r));
            l.tier[st] -|= slot_bytes;
        }
    }
    const keys = try a.alloc(u32, (m.layers - m.dense_layers) * m.experts);
    defer a.free(keys);
    for (keys, 0..) |*k, i|
    {
        k.* = @intCast(m.dense_layers * m.experts + i);
    }
    const use = if (o.policy == .tiered) o.use else null;
    if (use) |u|
    {
        // Hottest first; equal counts keep key order.
        std.mem.sort(u32, keys, u, struct {
            fn lt(c: []const u64, x: u32, y: u32) bool
            {
                return c[x] > c[y] or (c[x] == c[y] and x < y);
            }
        }.lt);
    }
    // Dense layers have no experts; rank 0 keeps their entries.
    for (0..m.dense_layers * m.experts) |k|
    {
        p.owner[k] = 0;
        p.tier[k] = .vram;
    }
    const owners: ?[]const u8 = if (o.owners) |w| w else if (o.policy == .equal) blk: {
        const sizes = try sizesOf(a, m);
        defer a.free(sizes);
        for (keys) |k|
        {
            const first: u8 = @intFromBool(rooms[0].routes and rooms.len > 1);
            p.owner[k] = first + evenOwner(k % m.experts, sizes[k / m.experts], m.experts, rooms.len - first);
        }
        break :blk p.owner;
    } else null;
    if (owners) |w|
    {
        for (keys) |k|
        {
            const r = w[k];
            if (r >= rooms.len)
            {
                return error.BadPlacement;
            }
            p.owner[k] = r;
            p.tier[k] = try takeOwn(rooms[r], &left[r], m.bytes[k]);
        }
        return;
    }
    switch (o.policy)
    {
        .tiered => try fillTiered(a, m, rooms, o, left, keys, p),
        .equal_by_tier => try fillEqualByTier(a, m, rooms, left, keys, p),
        .equal => unreachable,
    }
}

/// The fastest tier of rank `r` with room for `bytes` (its owners are fixed).
fn takeOwn(r: Room, l: *Left, bytes: u64) !Tier
{
    var best: ?usize = null;
    for (tiers, 0..) |t, i|
    {
        if (l.tier[i] >= bytes and (best == null or tierCost(r, t) < tierCost(r, tiers[best.?])))
        {
            best = i;
        }
    }
    const i = best orelse return error.NoRoom;
    l.tier[i] -= bytes;
    return tiers[i];
}

const Slot = struct {
    rank: u8,
    tier: Tier,
    cost: f64,
};

fn fillTiered(a: std.mem.Allocator, m: Model, rooms: []const Room, o: Options, left: []Left, keys: []const u32, p: *Placement) !void
{
    var slots: std.ArrayList(Slot) = .empty;
    defer slots.deinit(a);
    for (rooms, 0..) |r, i|
    {
        for (tiers) |t|
        {
            if (tierRoom(r, t) > 0)
            {
                try slots.append(a, .{ .rank = @intCast(i), .tier = t, .cost = tierCost(r, t) + o.latency_weight * r.rtt_ms });
            }
        }
    }
    std.mem.sort(Slot, slots.items, {}, struct {
        fn lt(_: void, x: Slot, y: Slot) bool
        {
            return x.cost < y.cost or (x.cost == y.cost and (x.rank < y.rank or (x.rank == y.rank and @intFromEnum(x.tier) < @intFromEnum(y.tier))));
        }
    }.lt);
    // Calls streamed on each rank so far: storage within one unit of cost is shared, so each cache loads its part.
    const streamed = try a.alloc(u64, rooms.len);
    defer a.free(streamed);
    @memset(streamed, 0);
    for (keys) |k|
    {
        const b = m.bytes[k];
        var s = for (slots.items) |x|
        {
            const l = &left[x.rank];
            if (l.tier[@intFromEnum(x.tier)] >= b and l.disk >= b)
            {
                break x;
            }
        } else return error.NoRoom;
        var stayed = false;
        if (o.current) |cur|
        {
            for (slots.items) |c|
            {
                const lc = &left[c.rank];
                if (c.rank == cur[k] and c.cost <= s.cost + stay_band and lc.tier[@intFromEnum(c.tier)] >= b and lc.disk >= b)
                {
                    s = c;
                    stayed = true;
                    break;
                }
            }
        }
        if (s.tier.streamed() and !stayed)
        {
            for (slots.items) |c|
            {
                const lc = &left[c.rank];
                if (c.tier.streamed() and c.cost <= s.cost + 1.0 and streamed[c.rank] < streamed[s.rank] and lc.tier[@intFromEnum(c.tier)] >= b and lc.disk >= b)
                {
                    s = c;
                }
            }
        }
        if (s.tier.streamed())
        {
            streamed[s.rank] += if (o.use) |u| u[k] + 1 else 1;
        }
        const l = &left[s.rank];
        l.tier[@intFromEnum(s.tier)] -= b;
        l.disk -|= b;
        p.owner[k] = s.rank;
        p.tier[k] = s.tier;
    }
}

fn fillEqualByTier(a: std.mem.Allocator, m: Model, rooms: []const Room, left: []Left, keys: []const u32, p: *Placement) !void
{
    const done = try a.alloc(bool, keys.len);
    defer a.free(done);
    @memset(done, false);
    var remaining = keys.len;
    const quota = try a.alloc(u64, rooms.len);
    defer a.free(quota);
    for (tiers) |t|
    {
        const ti = @intFromEnum(t);
        // Equal shares of the remaining bytes, each capped by what the rank can give.
        var want: u64 = 0;
        for (keys, done) |k, d|
        {
            if (!d)
            {
                want += m.bytes[k];
            }
        }
        for (quota, left) |*q, l|
        {
            q.* = @min(l.tier[ti], l.disk);
        }
        waterFill(quota, want);
        var r: usize = 0;
        for (keys, done) |k, *d|
        {
            if (d.*)
            {
                continue;
            }
            const b = m.bytes[k];
            var tried: usize = 0;
            while (tried < rooms.len and quota[r] < b)
            {
                r = (r + 1) % rooms.len;
                tried += 1;
            }
            if (tried == rooms.len)
            {
                break;
            }
            quota[r] -= b;
            left[r].tier[ti] -= b;
            left[r].disk -|= b;
            p.owner[k] = @intCast(r);
            p.tier[k] = t;
            d.* = true;
            remaining -= 1;
            r = (r + 1) % rooms.len;
        }
    }
    if (remaining > 0)
    {
        return error.NoRoom;
    }
}

/// What a placement costs per call on average, weighting each (layer, expert) by its use (TASK-57).
pub fn expectedCost(m: Model, rooms: []const Room, o: Options, p: Placement) f64
{
    var sum: f64 = 0;
    var calls: f64 = 0;
    for (m.dense_layers * m.experts..m.layers * m.experts) |k|
    {
        const w: f64 = @floatFromInt(if (o.use) |u| u[k] + 1 else 1);
        const r = rooms[p.owner[k]];
        sum += w * (tierCost(r, p.tier[k]) + o.latency_weight * r.rtt_ms);
        calls += w;
    }
    return if (calls > 0) sum / calls else 0;
}

/// Lowers `cap` to equal shares of `total` where it can: a rank that cannot take
/// a full share keeps its cap, and the rest is split among the others.
fn waterFill(cap: []u64, total: u64) void
{
    var sum: u64 = 0;
    for (cap) |c|
    {
        sum +|= c;
    }
    if (sum <= total)
    {
        return;
    }
    var left = total;
    var open: usize = 0;
    for (cap) |c|
    {
        open += @intFromBool(c > 0);
    }
    var fixed = std.mem.zeroes([max_ranks]bool);
    while (open > 0)
    {
        const share = left / open;
        var moved = false;
        for (cap, 0..) |c, i|
        {
            if (c > 0 and !fixed[i] and c <= share)
            {
                fixed[i] = true;
                left -= c;
                open -= 1;
                moved = true;
            }
        }
        if (!moved)
        {
            // Every open rank takes an equal share, plus the remainder as slack for whole experts.
            for (cap, 0..) |*c, i|
            {
                if (c.* > 0 and !fixed[i])
                {
                    c.* = share + left % open;
                }
            }
            return;
        }
    }
}

/// Use counts per (layer, expert), kept by the dashboard for each model:
///
///   tfuse 1
///   layers L experts E
///   LAYER COUNT...
pub fn parseUse(a: std.mem.Allocator, text: []const u8, layers: usize, experts: usize) ![]u64
{
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    if (!std.mem.eql(u8, std.mem.trim(u8, lines.next() orelse return error.BadUse, " \r\t"), "tfuse 1"))
    {
        return error.BadUse;
    }
    var head = std.mem.tokenizeAny(u8, lines.next() orelse return error.BadUse, " \r\t");
    const l = Placement.field(&head, "layers") catch return error.BadUse;
    const e = Placement.field(&head, "experts") catch return error.BadUse;
    // The engine counts no use for multi-token prediction layers, which the model's file does.
    if (l > layers or e != experts)
    {
        return error.UseMismatch;
    }
    const out = try a.alloc(u64, layers * e);
    errdefer a.free(out);
    @memset(out, 0);
    while (lines.next()) |raw|
    {
        const line = std.mem.trim(u8, raw, " \r\t");
        if (line.len == 0)
        {
            continue;
        }
        var f = std.mem.tokenizeAny(u8, line, " \t");
        const layer = std.fmt.parseInt(usize, f.next().?, 10) catch return error.BadUse;
        if (layer >= l)
        {
            return error.BadUse;
        }
        for (0..e) |x|
        {
            out[layer * e + x] = std.fmt.parseInt(u64, f.next() orelse return error.BadUse, 10) catch return error.BadUse;
        }
    }
    return out;
}

pub fn writeUse(w: *std.Io.Writer, use: []const u64, layers: usize, experts: usize) !void
{
    try w.print("tfuse 1\nlayers {d} experts {d}\n", .{ layers, experts });
    for (0..layers) |layer|
    {
        try w.print("{d}", .{layer});
        for (use[layer * experts ..][0..experts]) |c|
        {
            try w.print(" {d}", .{c});
        }
        try w.writeByte('\n');
    }
}

test "placements round-trip, and the older manifest still reads" {
    const a = std.testing.allocator;
    var p = try Placement.even(a, 3, 2, 8, null);
    defer p.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 1, 1, 1, 2, 2 }, p.row(1));
    p.tier[9] = .nvme;
    p.owner[9] = 2;
    const text = try p.toText(a, 0);
    defer a.free(text);
    var q = try Placement.parse(a, text, 2, 8, 0);
    defer q.deinit(a);
    try std.testing.expectEqualSlices(u8, p.owner, q.owner);
    try std.testing.expectEqualSlices(Tier, p.tier, q.tier);
    try std.testing.expectEqual(@as(usize, 3), try Placement.ranksOf(text));
    try std.testing.expectError(error.PlacementMismatch, Placement.parse(a, text, 2, 16, 0));
    try std.testing.expectError(error.BadPlacement, Placement.parse(a, "tfplace 1\nranks 2 layers 1 experts 2\n0 v0 v2\n", 1, 2, 0));
    try std.testing.expectError(error.BadPlacement, Placement.parse(a, "tfplace 1\nranks 2 layers 1 experts 2\n0 v0\n", 1, 2, 0));
    var old = try Placement.parse(a, "# r\n0 0-1\n2 2-5\n1 6-7\n", 2, 8, 0);
    defer old.deinit(a);
    try std.testing.expectEqual(@as(u32, 3), old.ranks);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 2, 2, 2, 2, 1, 1 }, old.row(1));
    try std.testing.expect(old.uniform());
    try std.testing.expect(!p.uniform());
    try std.testing.expectError(error.BadPlacement, Placement.parse(a, "0 0-6\n", 2, 8, 2));
}

test "the tiered plan fills the fastest, closest tiers with the hottest experts" {
    const a = std.testing.allocator;
    // Two layers of four experts, 10 bytes each.
    const bytes: [8]u64 = @splat(10);
    const use = [_]u64{ 5, 80, 1, 30, 70, 2, 60, 3 };
    const rooms = [_]Room{
        .{ .vram = 20, .ram = 20, .disk = std.math.maxInt(u64), .gpu = true },
        .{ .vram = 20, .ram = 0, .disk = std.math.maxInt(u64), .gpu = true, .rtt_ms = 5 },
    };
    var p = try plan(a, .{ .layers = 2, .experts = 4, .bytes = &bytes }, &rooms, .{ .use = &use, .cache_slots = 1 });
    defer p.deinit(a);
    // Rank 0's VRAM (cost 1) takes the two hottest, its RAM (2) the next, rank 1's VRAM (6) the next two.
    try std.testing.expectEqual(Tier.vram, p.tier[1]);
    try std.testing.expectEqual(@as(u8, 0), p.owner[1]);
    try std.testing.expectEqual(Tier.vram, p.tier[4]);
    try std.testing.expectEqual(@as(u8, 0), p.owner[6]);
    try std.testing.expectEqual(Tier.ram, p.tier[6]);
    try std.testing.expectEqual(@as(u8, 1), p.owner[3]);
    try std.testing.expectEqual(@as(u8, 1), p.owner[0]);
    // The coldest stream from rank 0's NVMe (20), whose cache slot takes one expert's room in its RAM.
    for ([_]usize{ 7, 5, 2 }) |k|
    {
        try std.testing.expectEqual(Tier.nvme, p.tier[k]);
        try std.testing.expectEqual(@as(u8, 0), p.owner[k]);
    }
    try std.testing.expectEqual(@as(usize, 1), p.count(0, .ram, 0));
    // Limits are never exceeded.
    for (rooms, 0..) |r, i|
    {
        try std.testing.expect(p.count(i, .vram, 0) * 10 <= r.vram);
        try std.testing.expect(p.count(i, .ram, 0) * 10 <= r.ram);
    }
    // A large latency weight sends rank 1's VRAM below rank 0's NVMe.
    var q = try plan(a, .{ .layers = 2, .experts = 4, .bytes = &bytes }, &rooms, .{ .use = &use, .cache_slots = 1, .latency_weight = 10 });
    defer q.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), q.count(1, null, 0));
    // Nowhere to put them.
    const tight = [_]Room{ .{ .vram = 30, .disk = 30, .gpu = true, .stream = false } };
    try std.testing.expectError(error.NoRoom, plan(a, .{ .layers = 2, .experts = 4, .bytes = &bytes }, &tight, .{ .use = &use }));
}

test "the equal policies keep today's owners or share each tier equally" {
    const a = std.testing.allocator;
    const bytes: [16]u64 = @splat(10);
    const rooms = [_]Room{
        .{ .vram = 40, .ram = 1000, .disk = std.math.maxInt(u64), .gpu = true },
        .{ .vram = 20, .ram = 1000, .disk = std.math.maxInt(u64), .gpu = true },
    };
    const m: Model = .{ .layers = 2, .experts = 8, .bytes = &bytes };
    var e = try plan(a, m, &rooms, .{ .policy = .equal });
    defer e.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 1, 1, 1, 1 }, e.row(0));
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 1, 1, 1, 1 }, e.row(1));
    // Rank 0: 4 in VRAM, 4 in RAM; rank 1: 2 and 6.
    try std.testing.expectEqual(@as(usize, 4), e.count(0, .vram, 0));
    try std.testing.expectEqual(@as(usize, 2), e.count(1, .vram, 0));
    // Equal by tier: 60 bytes of VRAM, 20 of it on rank 1, then the rest of RAM split equally.
    var t = try plan(a, m, &rooms, .{ .policy = .equal_by_tier });
    defer t.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), t.count(0, .vram, 0));
    try std.testing.expectEqual(@as(usize, 2), t.count(1, .vram, 0));
    try std.testing.expectEqual(@as(usize, 5), t.count(0, .ram, 0));
    try std.testing.expectEqual(@as(usize, 5), t.count(1, .ram, 0));
    // Fixed owners: only tiers change, hottest first.
    const use = [_]u64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var f = try plan(a, m, &rooms, .{ .owners = e.owner, .use = &use });
    defer f.deinit(a);
    try std.testing.expect(f.sameOwners(e));
    try std.testing.expectEqual(Tier.vram, f.tier[11]);
    try std.testing.expectEqual(Tier.ram, f.tier[3]);
}

test "a rank 0 that only routes is given no experts" {
    const a = std.testing.allocator;
    const bytes: [8]u64 = @splat(10);
    const m: Model = .{ .layers = 2, .experts = 4, .bytes = &bytes };
    var rooms: [3]Room = @splat(.{ .vram = 100, .ram = 100, .disk = std.math.maxInt(u64), .gpu = true });
    rooms[0].routes = true;
    for ([_]Policy{ .tiered, .equal, .equal_by_tier }) |policy|
    {
        var p = try plan(a, m, &rooms, .{ .policy = policy, .cache_slots = 1 });
        defer p.deinit(a);
        for (p.owner) |o|
        {
            try std.testing.expect(o > 0);
        }
    }
    try std.testing.expectError(error.NoRoom, plan(a, m, rooms[0..1], .{ .cache_slots = 1 }));
}

test "the tiered plan shares streamed experts between ranks whose storage costs the same" {
    const a = std.testing.allocator;
    const bytes: [16]u64 = @splat(10);
    const m: Model = .{ .layers = 2, .experts = 8, .bytes = &bytes };
    const rooms = [_]Room{
        .{ .vram = 20, .disk = std.math.maxInt(u64), .gpu = true },
        .{ .vram = 20, .disk = std.math.maxInt(u64), .gpu = true, .rtt_ms = 0.05 },
    };
    var p = try plan(a, m, &rooms, .{ .cache_slots = 0 });
    defer p.deinit(a);
    try std.testing.expectEqual(@as(usize, 6), p.count(0, .nvme, 0));
    try std.testing.expectEqual(@as(usize, 6), p.count(1, .nvme, 0));
}

test "a replan keeps units with their holders unless another rank is clearly cheaper" {
    const a = std.testing.allocator;
    const bytes: [16]u64 = @splat(10);
    const m: Model = .{ .layers = 2, .experts = 8, .bytes = &bytes };
    // Two ranks that cost the same; a fresh plan fills rank 0 first.
    const rooms = [_]Room{
        .{ .vram = 80, .disk = std.math.maxInt(u64), .gpu = true, .unified = true },
        .{ .vram = 80, .disk = std.math.maxInt(u64), .gpu = true, .unified = true, .rtt_ms = 0.01 },
    };
    var use: [16]u64 = undefined;
    for (&use, 0..) |*u, i|
    {
        u.* = i;
    }
    const cur = [_]u8{ 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0 };
    var p = try plan(a, m, &rooms, .{ .use = &use, .current = &cur, .cache_slots = 0 });
    defer p.deinit(a);
    try std.testing.expectEqualSlices(u8, &cur, p.owner);
    // A third rank with only RAM, behind a GPU's VRAM: nothing moves to it.
    const three = [_]Room{ rooms[0], rooms[1], .{ .ram = 80, .disk = std.math.maxInt(u64), .gpu = true } };
    var q = try plan(a, m, &three, .{ .use = &use, .current = &cur, .cache_slots = 0 });
    defer q.deinit(a);
    try std.testing.expectEqualSlices(u8, &cur, q.owner);
    // Halve the VRAM: the overflow moves, and only the overflow.
    const small = [_]Room{ .{ .vram = 40, .disk = std.math.maxInt(u64), .gpu = true, .unified = true }, .{ .vram = 40, .disk = std.math.maxInt(u64), .gpu = true, .unified = true, .rtt_ms = 0.01 }, three[2] };
    var r = try plan(a, m, &small, .{ .use = &use, .current = &cur, .cache_slots = 0 });
    defer r.deinit(a);
    var moved: usize = 0;
    for (r.owner, cur) |o, c|
    {
        moved += @intFromBool(o != c);
    }
    try std.testing.expectEqual(@as(usize, 8), moved);
    try std.testing.expectEqual(@as(usize, 8), r.count(2, null, 0));
    // The coldest moved: each layer's four least-used experts.
    try std.testing.expectEqual(@as(u8, 2), r.owner[0]);
    try std.testing.expectEqual(cur[15], r.owner[15]);
    try std.testing.expect(expectedCost(m, &small, .{ .use = &use }, r) > expectedCost(m, &rooms, .{ .use = &use }, p));
}

test "use counts round-trip" {
    const a = std.testing.allocator;
    const use = [_]u64{ 1, 2, 3, 4, 5, 6 };
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try writeUse(&out.writer, &use, 2, 3);
    const back = try parseUse(a, out.written(), 2, 3);
    defer a.free(back);
    try std.testing.expectEqualSlices(u64, &use, back);
    const longer = try parseUse(a, out.written(), 3, 3);
    defer a.free(longer);
    try std.testing.expectEqualSlices(u64, &use, longer[0..6]);
    try std.testing.expectEqualSlices(u64, &.{ 0, 0, 0 }, longer[6..]);
    try std.testing.expectError(error.UseMismatch, parseUse(a, out.written(), 1, 3));
    try std.testing.expectError(error.UseMismatch, parseUse(a, out.written(), 3, 2));
}
