//! What each machine can give a model's experts, and where its n-gram tables go.
const std = @import("std");
const node_agent = @import("node_agent.zig");
const placement = @import("placement.zig");
const proc = @import("proc.zig");
const settings_file = @import("settings.zig");
const tables = @import("tables.zig");

/// One rank's machine as the planner sees it.
pub const Machine = struct {
    /// Empty for the dashboard's own machine.
    name: []const u8 = "",
    mem_available_mb: u64 = 0,
    gpu: bool = false,
    tiers: proc.Tiers = .{},
    limits: node_agent.Limits = .{},
    rtt_ms: f64 = 0,
    /// Takes no experts.
    routes: bool = false,
    /// It can send n-gram table rows, and the parts of them its share holds.
    table_rows: bool = false,
    tables: []const [2]u64 = &.{},
};

/// Rank 0's weights that are not experts, and how much of them is n-gram tables.
pub const Base = struct {
    bytes: u64,
    tables: u64 = 0,

    /// Whether the machine's memory holds all of it.
    pub fn fits(self: Base, m: Machine, p: settings_file.Placement, gpu_run: bool) bool
    {
        if (self.tables == 0)
        {
            return true;
        }
        const mb: u64 = 1 << 20;
        const unified = gpu_run and m.gpu and m.tiers.unified;
        const device = if (gpu_run and m.gpu and !unified) self.bytes -| self.tables else 0;
        if ((m.mem_available_mb -| (p.reserve_mb + m.limits.keep_ram_mb)) * mb < self.bytes)
        {
            return false;
        }
        return unified or m.tiers.commit_free_mb == 0 or (m.tiers.commit_free_mb -| p.reserve_mb) * mb >= self.bytes + device;
    }

    /// Rank 0's room for experts, with the tables in its memory or not.
    pub fn room(self: Base, m: Machine, p: settings_file.Placement, gpu_run: bool, in_ram: bool) placement.Room
    {
        const rest = self.bytes -| self.tables;
        return roomOf(m, p, gpu_run, if (in_ram) self.bytes else rest, rest);
    }
};

/// Takes a table part's memory out of a machine's room.
pub fn lessRoom(r: *placement.Room, bytes: u64) void
{
    if (r.unified)
    {
        r.vram -|= bytes;
    }
    else
    {
        r.ram -|= bytes;
    }
}

/// Each rank's memory left over once the experts are placed; 0 for rank 0 and ranks that stream.
pub fn leftOver(a: std.mem.Allocator, rooms: []const placement.Room, p: placement.Placement, bytes: []const u64, machines: []const Machine) ![]u64
{
    const free = try a.alloc(u64, rooms.len);
    for (free, rooms, machines, 0..) |*f, r, mc, i|
    {
        f.* = if (i == 0 or !mc.table_rows) 0 else if (r.unified) r.vram else r.ram;
    }
    for (p.owner, p.tier, bytes) |o, t, b|
    {
        if (b > 0 and t.streamed())
        {
            free[o] = 0;
        }
        else if (t == .ram or rooms[o].unified)
        {
            free[o] -|= b;
        }
    }
    return free;
}

pub fn rttsOf(a: std.mem.Allocator, machines: []const Machine) ![]f64
{
    const out = try a.alloc(f64, machines.len);
    for (out, machines) |*o, mc|
    {
        o.* = mc.rtt_ms;
    }
    return out;
}

fn capOf(p: settings_file.Placement, name: []const u8) settings_file.Cap
{
    for (p.caps) |cp|
    {
        if (std.mem.eql(u8, cp.node, name))
        {
            return cp;
        }
    }
    return .{};
}

/// What a machine can give the experts: its free memory less the runtime's reserve, its own limits and the operator's caps.
/// `host` and `device` are the other weights it keeps in memory and on a discrete GPU.
pub fn roomOf(m: Machine, p: settings_file.Placement, gpu_run: bool, host: u64, device: u64) placement.Room
{
    const mb: u64 = 1 << 20;
    const cap = capOf(p, m.name);
    const gpu = gpu_run and m.gpu;
    const unified = gpu and m.tiers.unified;
    var ram = ((m.mem_available_mb -| (p.reserve_mb + m.limits.keep_ram_mb)) * mb) -| host;
    var vram: u64 = 0;
    if (gpu and !unified)
    {
        vram = ((m.tiers.vram_free_mb -| (p.reserve_mb + m.limits.keep_vram_mb)) * mb) -| device;
    }
    if (cap.ram_mb) |v|
    {
        ram = @min(ram, v * mb);
    }
    if (unified)
    {
        vram = ram;
        ram = 0;
    }
    if (cap.vram_mb) |v|
    {
        vram = @min(vram, v * mb);
    }
    // Windows backs VRAM with memory too, and refuses what it cannot back.
    if (m.tiers.commit_free_mb > 0 and !unified)
    {
        const on_gpu = if (vram > 0) vram + device + p.reserve_mb * mb else 0;
        ram = @min(ram, ((m.tiers.commit_free_mb -| p.reserve_mb) * mb) -| (host + on_gpu));
    }
    const stream = !m.limits.no_stream and !(m.limits.no_hdd and m.tiers.hdd);
    return .{
        .vram = vram,
        .ram = ram,
        .disk = if (cap.disk_mb) |v| v * mb else std.math.maxInt(u64),
        .disk_kind = if (m.tiers.hdd) .hdd else .nvme,
        .rtt_ms = m.rtt_ms,
        .gpu = gpu,
        .unified = unified,
        .stream = stream,
        .routes = m.routes,
    };
}

/// The planner's inputs, and one way to place the experts and the n-gram tables.
pub const Placing = struct {
    a: std.mem.Allocator,
    model: placement.Model,
    machines: []const Machine,
    base: Base,
    settings: settings_file.Placement,
    gpu_run: bool,
    options: placement.Options,

    pub const Try = struct {
        home: tables.Home,
        parts: []const tables.Part,
        disk: []bool,
        rooms: []placement.Room,
        p: placement.Placement,

        /// Bytes of experts each load reads from storage, over all ranks or one.
        fn streamed(self: Try, bytes: []const u64, rank: ?usize) u64
        {
            var n: u64 = 0;
            for (self.p.owner, self.p.tier, bytes) |o, t, b|
            {
                n += if (t.streamed() and (rank == null or rank.? == o)) b else 0;
            }
            return n;
        }
    };

    fn attempt(self: Placing, home: tables.Home, parts: []const tables.Part, disk: []bool) !Try
    {
        const rooms = try self.a.alloc(placement.Room, self.machines.len);
        for (rooms, self.machines, 0..) |*r, mc, i|
        {
            r.* = if (i == 0) self.base.room(mc, self.settings, self.gpu_run, home == .ram) else roomOf(mc, self.settings, self.gpu_run, 0, 0);
        }
        for (parts) |t|
        {
            if (!disk[t.rank])
            {
                lessRoom(&rooms[t.rank], t.len);
            }
        }
        return .{ .home = home, .parts = parts, .disk = disk, .rooms = rooms, .p = try placement.plan(self.a, self.model, rooms, self.options) };
    }

    /// Places the tables on nodes; null if they cannot hold every row.
    fn onNodes(self: Placing, list: []const tables.Table, without: Try, shared: bool) !?Try
    {
        var parts: []const tables.Part = &.{};
        if (shared)
        {
            var held: std.ArrayList(tables.Part) = .empty;
            for (self.machines[1..], 1..) |mc, r|
            {
                for (mc.tables) |t|
                {
                    try held.append(self.a, .{ .rank = @intCast(r), .offset = t[0], .len = t[1] });
                }
            }
            parts = held.items;
        }
        else
        {
            parts = try tables.choose(self.a, list, try leftOver(self.a, without.rooms, without.p, self.model.bytes, self.machines), try rttsOf(self.a, self.machines));
        }
        if (!tables.covered(list, parts))
        {
            return null;
        }
        const disk = try self.a.alloc(bool, self.machines.len);
        @memset(disk, false);
        for (self.machines, without.rooms, disk, 0..) |mc, r, *d, i|
        {
            var held: u64 = 0;
            for (parts) |t|
            {
                held += if (t.rank == i) t.len else 0;
            }
            d.* = held > if (r.unified) r.vram else r.ram;
            if (d.* and mc.tiers.hdd)
            {
                return null;
            }
        }
        const got = self.attempt(.nodes, parts, disk) catch |err| switch (err)
        {
            error.NoRoom => null,
            else => return err,
        };
        // A node short of memory reads its rows from its SSD, so its experts stay in memory.
        var again = false;
        for (parts) |t|
        {
            const r = t.rank;
            const short = if (got) |g| g.streamed(self.model.bytes, r) > 0 else true;
            if (short and !disk[r] and !self.machines[r].tiers.hdd)
            {
                disk[r] = true;
                again = true;
            }
        }
        if (!again)
        {
            return got;
        }
        return self.attempt(.nodes, parts, disk) catch |err| switch (err)
        {
            error.NoRoom => null,
            else => return err,
        };
    }

    /// Rank 0's memory, then its SSD; if its drive is a hard drive, nodes, and that drive last.
    pub fn best(self: Placing, list: []const tables.Table, shared: bool) !Try
    {
        const none = try self.a.alloc(bool, self.machines.len);
        @memset(none, false);
        var in_ram: ?Try = null;
        if (self.base.fits(self.machines[0], self.settings, self.gpu_run))
        {
            in_ram = self.attempt(.ram, &.{}, none) catch |err| blk:
            {
                if (err != error.NoRoom or list.len == 0)
                {
                    return err;
                }
                break :blk null;
            };
            if (in_ram) |t|
            {
                if (list.len == 0 or t.streamed(self.model.bytes, 0) == 0)
                {
                    return t;
                }
            }
        }
        const on_disk = try self.attempt(.disk, &.{}, none);
        const other = if (self.machines[0].tiers.hdd) try self.onNodes(list, on_disk, shared) else on_disk;
        if (in_ram) |t|
        {
            const o = other orelse return t;
            return if (o.streamed(self.model.bytes, null) < t.streamed(self.model.bytes, null)) o else t;
        }
        return other orelse on_disk;
    }
};

test "n-gram tables go to this machine's memory, its SSD, then nodes, and a hard drive last" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gb: u64 = 1 << 30;
    const list = [_]tables.Table{.{ .offset = 0, .len = 20 * gb, .row = 128 }};
    var machines = [_]Machine{
        .{ .mem_available_mb = 40 << 10 },
        .{ .name = "far", .mem_available_mb = 32 << 10, .rtt_ms = 9, .table_rows = true },
        .{ .name = "near", .mem_available_mb = 32 << 10, .rtt_ms = 1, .table_rows = true },
    };
    const bytes: [16]u64 = @splat(gb);
    var pl: Placing = .{ .a = a, .model = .{ .layers = 2, .experts = 8, .bytes = &bytes }, .machines = &machines, .base = .{ .bytes = 23 * gb, .tables = 20 * gb }, .settings = .{}, .gpu_run = false, .options = .{} };
    try std.testing.expectEqual(tables.Home.ram, (try pl.best(&list, false)).home);
    // Too little memory for the tables: an SSD is read, a hard drive is not.
    machines[0].mem_available_mb = 16 << 10;
    machines[0].routes = true;
    try std.testing.expectEqual(tables.Home.disk, (try pl.best(&list, false)).home);
    machines[0].tiers.hdd = true;
    var got = try pl.best(&list, false);
    try std.testing.expectEqual(tables.Home.nodes, got.home);
    try std.testing.expect(tables.covered(&list, got.parts));
    try std.testing.expectEqual(@as(u64, 0), got.streamed(&bytes, null));
    // A build that cannot send rows gets none, and nodes with little to spare split them.
    machines[2].table_rows = false;
    machines[1].mem_available_mb = 64 << 10;
    got = try pl.best(&list, false);
    try std.testing.expectEqual(tables.Home.nodes, got.home);
    for (got.parts) |t|
    {
        try std.testing.expectEqual(@as(u8, 1), t.rank);
    }
    machines[2].table_rows = true;
    machines[1].mem_available_mb = 19 << 10;
    machines[2].mem_available_mb = 19 << 10;
    got = try pl.best(&list, false);
    try std.testing.expectEqual(tables.Home.disk, got.home);
    for ([_]usize{ 1, 2 }) |i|
    {
        machines[i].mem_available_mb = 21 << 10;
    }
    got = try pl.best(&list, false);
    try std.testing.expectEqual(tables.Home.nodes, got.home);
    try std.testing.expectEqual(@as(usize, 2), got.parts.len);
    try std.testing.expectEqual(@as(u64, 0), got.streamed(&bytes, null));
    // A share without the tables' parts cannot use its nodes; one with them can, from an SSD if memory is short.
    try std.testing.expectEqual(tables.Home.disk, (try pl.best(&list, true)).home);
    machines[2].tables = &.{.{ 0, 20 * gb }};
    got = try pl.best(&list, true);
    try std.testing.expectEqual(tables.Home.nodes, got.home);
    try std.testing.expect(got.disk[2]);
}
