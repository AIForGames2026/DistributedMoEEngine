//! N-gram tables (Qwen4, LongCat-Flash-Lite): tens of gigabytes of which each token reads a
//! few short rows, on the CPU. Rank 0 keeps them in memory, reads rows from its disk, or asks
//! the nodes that hold them. Rows are named by where they start in the model's offset space.
const std = @import("std");
const gguf = @import("gguf.zig");
const loader = @import("loader.zig");
const mf = @import("model_file.zig");
const pool = @import("pool.zig");
const olmoe = @import("olmoe.zig");
const Arena = @import("arena.zig").Arena;

/// Where rank 0 finds its rows.
pub const Home = enum { ram, disk, nodes };

/// A table in the model's file, and the bytes of one row.
pub const Table = struct { offset: u64, len: u64, row: u64 };

/// Bytes of the tables that one rank holds.
pub const Part = struct { rank: u8, offset: u64, len: u64 };

pub fn isTable(name: []const u8) bool
{
    return std.mem.eql(u8, name, "per_layer_token_embd.weight") or (std.mem.startsWith(u8, name, "ngram_embd.") and std.mem.endsWith(u8, name, ".weight"));
}

/// The model's tables, in file order.
pub fn find(a: std.mem.Allocator, h: gguf.Header) ![]Table
{
    var out: std.ArrayList(Table) = .empty;
    errdefer out.deinit(a);
    for (h.tensors) |t|
    {
        if (isTable(t.name) and t.ndim == 2 and t.dims[1] > 0)
        {
            try out.append(a, .{ .offset = t.offset, .len = t.bytes, .row = t.bytes / t.dims[1] });
        }
    }
    std.mem.sort(Table, out.items, {}, struct {
        fn lt(_: void, x: Table, y: Table) bool
        {
            return x.offset < y.offset;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

pub fn total(list: []const Table) u64
{
    var n: u64 = 0;
    for (list) |t|
    {
        n += t.len;
    }
    return n;
}

/// Splits the tables' rows among ranks by `weight` (one entry per rank, 0 for none).
pub fn divide(a: std.mem.Allocator, list: []const Table, weight: []const u64) ![]Part
{
    var all: u128 = 0;
    for (weight) |w|
    {
        all += w;
    }
    if (all == 0)
    {
        return error.NoRoom;
    }
    var out: std.ArrayList(Part) = .empty;
    errdefer out.deinit(a);
    for (list) |t|
    {
        const rows = t.len / t.row;
        var before: u128 = 0;
        for (weight, 0..) |w, r|
        {
            const lo: u64 = @intCast(before * rows / all);
            before += w;
            const hi: u64 = @intCast(before * rows / all);
            if (hi > lo)
            {
                try out.append(a, .{ .rank = @intCast(r), .offset = t.offset + lo * t.row, .len = (hi - lo) * t.row });
            }
        }
    }
    return out.toOwnedSlice(a);
}

/// Which ranks take the tables: the nearest one with room for all of them, or else a split by
/// free memory. `free` has an entry per rank, 0 for rank 0; empty if there is no room.
pub fn choose(a: std.mem.Allocator, list: []const Table, free: []const u64, rtt_ms: []const f64) ![]Part
{
    const need = total(list);
    var sum: u64 = 0;
    var best: ?usize = null;
    for (free, rtt_ms, 0..) |f, rtt, r|
    {
        sum +|= f;
        if (f >= need and (best == null or rtt < rtt_ms[best.?]))
        {
            best = r;
        }
    }
    // Rounding to rows can pass a rank's share, so a split keeps a little spare.
    if (need == 0 or (best == null and sum < need + need / 64))
    {
        return &.{};
    }
    const weight = try a.dupe(u64, free);
    defer a.free(weight);
    if (best) |b|
    {
        @memset(weight, 0);
        weight[b] = 1;
    }
    return divide(a, list, weight);
}

/// Whether the ranges hold every byte of `part`.
pub fn holds(ranges: []const [2]u64, part: [2]u64) bool
{
    for (ranges) |r|
    {
        if (part[0] >= r[0] and part[1] <= r[1] and part[0] - r[0] <= r[1] - part[1])
        {
            return true;
        }
    }
    return false;
}

/// Whether the parts hold every row between them.
pub fn covered(list: []const Table, parts: []const Part) bool
{
    for (list) |t|
    {
        var at = t.offset;
        while (at < t.offset + t.len)
        {
            const next = for (parts) |p|
            {
                if (p.offset <= at and at + t.row <= p.offset + p.len and (at - t.offset) % t.row == 0)
                {
                    break at + (@min(p.offset + p.len, t.offset + t.len) - at) / t.row * t.row;
                }
            } else return false;
            at = next;
        }
    }
    return true;
}

/// Reads rows from the model's files through the system's file cache.
pub const Disk = struct {
    files: [handles]mf.File,
    turn: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    /// Windows runs one read at a time on a handle, so several are open.
    const handles = 16;

    pub fn open(gpa: std.mem.Allocator, path: [:0]const u8) !*Disk
    {
        const self = try gpa.create(Disk);
        errdefer gpa.destroy(self);
        self.* = .{ .files = undefined };
        var opened: usize = 0;
        errdefer for (self.files[0..opened]) |f|
        {
            f.close();
        };
        for (&self.files) |*f|
        {
            f.* = try mf.File.open(path);
            opened += 1;
        }
        return self;
    }

    pub fn close(self: *Disk, gpa: std.mem.Allocator) void
    {
        for (self.files) |f|
        {
            f.close();
        }
        gpa.destroy(self);
    }

    pub fn rows(self: *Disk) olmoe.TableRows
    {
        return .{ .ctx = self, .read = read };
    }

    const Job = struct {
        disk: *Disk,
        offsets: []const u64,
        row: usize,
        out: []u8,

        fn run(self: Job, first: usize, end: usize) void
        {
            for (first..end) |i|
            {
                const f = self.disk.files[self.disk.turn.fetchAdd(1, .monotonic) % handles];
                f.readAt(self.offsets[i], self.out[i * self.row ..][0..self.row]) catch self.disk.failed.store(true, .release);
            }
        }
    };

    fn read(ctx: *anyopaque, _: std.mem.Allocator, offsets: []const u64, row: usize, out: []u8) anyerror!void
    {
        const self: *Disk = @ptrCast(@alignCast(ctx));
        pool.parallelFor(handles, offsets.len, Job{ .disk = self, .offsets = offsets, .row = row, .out = out }, Job.run);
        if (self.failed.load(.acquire))
        {
            return error.TableReadFailed;
        }
    }
};

/// Table bytes one rank holds, in memory or on its disk.
pub const Held = struct {
    parts: []loader.Range,
    plan: ?loader.Plan = null,
    arena: ?Arena = null,
    disk: ?*Disk = null,

    pub fn init(gpa: std.mem.Allocator, path: [:0]const u8, file: mf.File, parts: []const loader.Range, on_disk: bool) !Held
    {
        var self: Held = .{ .parts = try gpa.dupe(loader.Range, parts) };
        errdefer self.deinit(gpa);
        if (on_disk)
        {
            self.disk = try Disk.open(gpa, path);
            return self;
        }
        self.plan = try loader.Plan.fromRanges(gpa, self.parts, mf.alignment, mf.max_gap, file.bytes);
        self.arena = try Arena.init(@intCast(self.plan.?.region_bytes));
        _ = try mf.readPlan(path, file, self.plan.?, self.arena.?.buf[0..@intCast(self.plan.?.region_bytes)]);
        return self;
    }

    pub fn deinit(self: *Held, gpa: std.mem.Allocator) void
    {
        if (self.disk) |d|
        {
            d.close(gpa);
        }
        if (self.arena) |*x|
        {
            x.deinit();
        }
        if (self.plan) |*p|
        {
            p.deinit(gpa);
        }
        gpa.free(self.parts);
    }

    pub fn bytes(self: Held) u64
    {
        var n: u64 = 0;
        for (self.parts) |p|
        {
            n += p.len;
        }
        return n;
    }

    /// Bytes held in memory; null if they are not.
    pub fn locate(self: *const Held, r: loader.Range) ?[]const u8
    {
        const p = self.plan orelse return null;
        return p.find(self.arena.?.buf[0..@intCast(p.region_bytes)], r);
    }

    /// The rows starting at `offsets`, each of which must be held here.
    pub fn read(self: *Held, a: std.mem.Allocator, offsets: []const u64, row: usize, out: []u8) !void
    {
        for (offsets) |o|
        {
            for (self.parts) |p|
            {
                if (o >= p.offset and row <= p.len and o - p.offset <= p.len - row)
                {
                    break;
                }
            }
            else
            {
                return error.RowNotHeld;
            }
        }
        if (self.disk) |d|
        {
            return Disk.read(d, a, offsets, row, out);
        }
        for (offsets, 0..) |o, i|
        {
            @memcpy(out[i * row ..][0..row], self.locate(.{ .offset = o, .len = row }) orelse return error.RowNotHeld);
        }
    }
};

test "one near node takes the tables if it has room, or else several split them" {
    const a = std.testing.allocator;
    const list = [_]Table{.{ .offset = 0, .len = 6400, .row = 64 }};
    const one = try choose(a, &list, &.{ 0, 7000, 9000, 100 }, &.{ 0, 5, 2, 1 });
    defer a.free(one);
    try std.testing.expectEqualSlices(Part, &.{.{ .rank = 2, .offset = 0, .len = 6400 }}, one);
    const split = try choose(a, &list, &.{ 0, 5000, 0, 5000 }, &.{ 0, 5, 2, 1 });
    defer a.free(split);
    try std.testing.expectEqualSlices(Part, &.{ .{ .rank = 1, .offset = 0, .len = 3200 }, .{ .rank = 3, .offset = 3200, .len = 3200 } }, split);
    try std.testing.expectEqual(@as(usize, 0), (try choose(a, &list, &.{ 0, 3000, 3000 }, &.{ 0, 1, 1 })).len);
    try std.testing.expect(holds(&.{ .{ 0, 10 }, .{ 20, 10 } }, .{ 22, 8 }));
    try std.testing.expect(!holds(&.{ .{ 0, 10 }, .{ 20, 10 } }, .{ 22, 9 }));
}

test "tables are divided by row, and the parts cover them" {
    const a = std.testing.allocator;
    const list = [_]Table{ .{ .offset = 100, .len = 70, .row = 7 }, .{ .offset = 1000, .len = 30, .row = 10 } };
    const parts = try divide(a, &list, &.{ 0, 2, 0, 1 });
    defer a.free(parts);
    try std.testing.expectEqual(@as(usize, 4), parts.len);
    var sum: u64 = 0;
    for (parts) |p|
    {
        sum += p.len;
        try std.testing.expect(p.rank == 1 or p.rank == 3);
    }
    try std.testing.expectEqual(total(&list), sum);
    try std.testing.expect(covered(&list, parts));
    try std.testing.expect(!covered(&list, parts[1..]));
    try std.testing.expect(!covered(&list, parts[0..3]));
    // A part that splits a row does not count as holding it.
    try std.testing.expect(!covered(list[0..1], &.{ .{ .rank = 1, .offset = 100, .len = 10 }, .{ .rank = 2, .offset = 110, .len = 60 } }));
    try std.testing.expectError(error.NoRoom, divide(a, &list, &.{ 0, 0 }));
}
