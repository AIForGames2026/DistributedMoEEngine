//! Planning a rebalance (TASK-57): which units move between which holders when the
//! placement changes, and in what steps, so a node's disk never holds more than it has
//! free. A moved unit stays on its old holder until the step's commit, so each step's
//! incoming bytes must fit before anything is freed, and the next step may use what
//! the last one freed.
//!
//! Holders are indexes into the caller's table: 0 is rank 0 (the dashboard's machine),
//! and the rest are nodes, whether they hold the share now, join it, or leave it.
const std = @import("std");

pub const unlimited: u64 = std.math.maxInt(u64);
pub const no_holder: u8 = 0xFF;

pub const Item = struct { key: u32, from: u8, to: u8, bytes: u64 };

/// The units whose holder changes from `old` to `new`, each `bytes[key]` long.
pub fn diff(a: std.mem.Allocator, old: []const u8, new: []const u8, bytes: []const u64) ![]Item
{
    var out: std.ArrayList(Item) = .empty;
    for (old, new, bytes, 0..) |o, n, b, k|
    {
        if (o != n and b > 0)
        {
            try out.append(a, .{ .key = @intCast(k), .from = o, .to = n, .bytes = b });
        }
    }
    return out.items;
}

/// Splits `items` into steps whose incoming bytes fit each holder's `free` space; `first`
/// is what each holder needs before anything (a joining node's headers). Errors if some
/// unit can never fit, as when two full nodes would swap.
pub fn steps(a: std.mem.Allocator, items: []const Item, free_in: []const u64, first: []const u64) ![][]Item
{
    const free = try a.dupe(u64, free_in);
    for (free, first) |*f, x|
    {
        if (f.* != unlimited)
        {
            if (f.* < x)
            {
                return error.NoRoom;
            }
            f.* -= x;
        }
    }
    // Units from holders short of room go first, since each one frees room for the next step.
    var left: std.ArrayList(Item) = .empty;
    for (items) |it|
    {
        if (free[it.from] != unlimited)
        {
            try left.append(a, it);
        }
    }
    for (items) |it|
    {
        if (free[it.from] == unlimited)
        {
            try left.append(a, it);
        }
    }
    var out: std.ArrayList([]Item) = .empty;
    while (left.items.len > 0)
    {
        var step: std.ArrayList(Item) = .empty;
        var kept: usize = 0;
        for (left.items) |it|
        {
            if (free[it.to] == unlimited or free[it.to] >= it.bytes)
            {
                if (free[it.to] != unlimited)
                {
                    free[it.to] -= it.bytes;
                }
                try step.append(a, it);
            }
            else
            {
                left.items[kept] = it;
                kept += 1;
            }
        }
        if (step.items.len == 0)
        {
            return error.NoRoom;
        }
        left.items.len = kept;
        // Each source frees what it gave once the step is committed.
        for (step.items) |it|
        {
            if (free[it.from] != unlimited)
            {
                free[it.from] += it.bytes;
            }
        }
        try out.append(a, step.items);
    }
    return out.items;
}

/// Applies a step's moves to `holders` (each unit's holder).
pub fn apply(holders: []u8, step: []const Item) void
{
    for (step) |it|
    {
        holders[it.key] = it.to;
    }
}

/// The holders that are ranks after a step, rank 0 first: holder 0, then `keep` in order,
/// then any other holder that still holds a unit (a leaving node not yet emptied).
pub fn ranksAfter(a: std.mem.Allocator, holders: []const u8, keep: []const u8) ![]u8
{
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, 0);
    try out.appendSlice(a, keep);
    for (holders) |h|
    {
        if (h != no_holder and std.mem.indexOfScalar(u8, out.items, h) == null)
        {
            try out.append(a, h);
        }
    }
    return out.items;
}

/// Each unit's rank under `ranks`, as the placement and share owners give it.
pub fn ownersFor(a: std.mem.Allocator, holders: []const u8, ranks: []const u8) ![]u8
{
    const out = try a.alloc(u8, holders.len);
    for (holders, out) |h, *o|
    {
        o.* = @intCast(std.mem.indexOfScalar(u8, ranks, if (h == no_holder) 0 else h) orelse return error.NotARank);
    }
    return out;
}

test "a rebalance copies only what moves, in steps that fit each disk" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Holders: 0 rank 0, 1 node A, 2 node B (joining). Eight units of 10 bytes.
    const old = [_]u8{ 0, 0, 1, 1, 1, 1, 1, 1 };
    const new = [_]u8{ 0, 2, 1, 1, 2, 2, 2, 1 };
    const bytes: [8]u64 = @splat(10);
    const items = try diff(a, &old, &new, &bytes);
    try std.testing.expectEqual(@as(usize, 4), items.len);
    var total: u64 = 0;
    for (items) |it|
    {
        total += it.bytes;
        try std.testing.expectEqual(@as(u8, 2), it.to);
    }
    try std.testing.expectEqual(@as(u64, 40), total);
    // B has room for everything after its 5 bytes of headers: one step.
    const one = try steps(a, items, &.{ unlimited, 0, 100 }, &.{ 0, 0, 5 });
    try std.testing.expectEqual(@as(usize, 1), one.len);
    // A node that only takes units in gets no room from steps.
    try std.testing.expectError(error.NoRoom, steps(a, items, &.{ unlimited, 0, 25 }, &.{ 0, 0, 5 }));
    try std.testing.expectError(error.NoRoom, steps(a, items, &.{ unlimited, 0, 9 }, &.{ 0, 0, 0 }));
    try std.testing.expectError(error.NoRoom, steps(a, items, &.{ unlimited, 0, 100 }, &.{ 0, 0, 200 }));
}

test "a node short of disk that also gives units away takes them in over several steps" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // A (1) is full, B (2) has room for one unit; B takes three and gives two to A.
    const old = [_]u8{ 0, 0, 1, 1, 1, 1, 2, 2 };
    const new = [_]u8{ 0, 2, 1, 1, 2, 2, 1, 1 };
    const bytes: [8]u64 = @splat(10);
    const items = try diff(a, &old, &new, &bytes);
    const free0 = [_]u64{ unlimited, 0, 10 };
    const s = try steps(a, items, &free0, &.{ 0, 0, 0 });
    try std.testing.expect(s.len > 1);
    // Replay: what each node holds beyond today never passes its free space, and all arrive.
    var extra = [_]i64{ 0, 0, 0 };
    var holders = old;
    for (s) |st|
    {
        for (st) |it|
        {
            extra[it.to] += @intCast(it.bytes);
        }
        for (1..3) |h|
        {
            try std.testing.expect(extra[h] <= @as(i64, @intCast(free0[h])));
        }
        for (st) |it|
        {
            extra[it.from] -= @intCast(it.bytes);
        }
        apply(&holders, st);
    }
    try std.testing.expectEqualSlices(u8, &new, &holders);
}

test "two full nodes swap in steps once the first move frees room" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const old = [_]u8{ 1, 1, 2, 2 };
    const new = [_]u8{ 2, 1, 1, 1 };
    const bytes: [4]u64 = @splat(10);
    const items = try diff(a, &old, &new, &bytes);
    // A has room for one more unit, B for one: B's two go to A over two steps.
    const s = try steps(a, items, &.{ unlimited, 10, 10 }, &.{ 0, 0, 0 });
    try std.testing.expectEqual(@as(usize, 2), s.len);
    var holders = old;
    for (s) |st|
    {
        apply(&holders, st);
    }
    try std.testing.expectEqualSlices(u8, &new, &holders);
    // Neither has room: a swap cannot start.
    try std.testing.expectError(error.NoRoom, steps(a, items, &.{ unlimited, 0, 0 }, &.{ 0, 0, 0 }));
}

test "ranks after a step keep the new order and the leaving nodes still holding units" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Node 1 leaves; 3 joins. After the first step node 1 still holds unit 2.
    const holders = [_]u8{ 0, 3, 1, 2 };
    const ranks = try ranksAfter(a, &holders, &.{ 2, 3 });
    try std.testing.expectEqualSlices(u8, &.{ 0, 2, 3, 1 }, ranks);
    try std.testing.expectEqualSlices(u8, &.{ 0, 2, 3, 1 }, try ownersFor(a, &holders, ranks));
    const done = [_]u8{ 0, 3, 3, 2 };
    const final = try ranksAfter(a, &done, &.{ 2, 3 });
    try std.testing.expectEqualSlices(u8, &.{ 0, 2, 3 }, final);
    try std.testing.expectError(error.NotARank, ownersFor(a, &holders, final));
}
