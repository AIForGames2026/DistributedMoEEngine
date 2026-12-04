//! Writes the `.tfsum` index for each .gguf or Hugging Face checkpoint folder in a models folder that lacks
//! a usable one, in the background, once it has stopped changing, so the dashboard and its node agents need no other tool.
const std = @import("std");
const proc = @import("proc.zig");
const plat = @import("plat.zig");
const mf = @import("model_file.zig");
const win32 = @import("win32.zig");
const is_windows = @import("builtin").os.tag == .windows;

const settle_ns = 10 * std.time.ns_per_s;
const scan_ms = 2000;
const max_files = 64;

const State = enum { waiting, indexing, failed, skipped };

const Entry = struct {
    name_buf: [200]u8 = undefined,
    name_len: usize = 0,
    stamp: proc.Stamp,
    /// When this stamp was first seen.
    since_ns: u64,
    state: State = .waiting,
    why_buf: [120]u8 = undefined,
    why_len: usize = 0,

    fn name(self: *const Entry) []const u8
    {
        return self.name_buf[0..self.name_len];
    }

    fn why(self: *const Entry) []const u8
    {
        return self.why_buf[0..self.why_len];
    }

    fn setWhy(self: *Entry, text: []const u8) void
    {
        const n = @min(text.len, self.why_buf.len);
        @memcpy(self.why_buf[0..n], text[0..n]);
        self.why_len = n;
    }
};

var mutex: plat.Mutex = .{};
var entries: [max_files]Entry = undefined;
var count: usize = 0;
var dir_buf: [1024]u8 = undefined;
var dir_len: usize = 0;
var progress: mf.IndexProgress = .{};
var started = false;

/// Starts the background thread for folder `dir` (may be empty until set).
pub fn start(dir: []const u8) !void
{
    setDir(dir);
    mutex.acquire();
    const first = !started;
    started = true;
    mutex.release();
    if (first)
    {
        _ = try std.Thread.spawn(.{}, loop, .{});
    }
}

/// Points the indexer at another folder, as when the dashboard's Settings change it.
pub fn setDir(dir: []const u8) void
{
    mutex.acquire();
    defer mutex.release();
    const n = @min(dir.len, dir_buf.len);
    if (std.mem.eql(u8, dir_buf[0..dir_len], dir[0..n]))
    {
        return;
    }
    @memcpy(dir_buf[0..n], dir[0..n]);
    dir_len = n;
    count = 0;
}

/// The files still without a usable index, as a JSON array for the page.
pub fn writeJson(a: std.mem.Allocator, out: *std.ArrayList(u8)) !void
{
    mutex.acquire();
    defer mutex.release();
    try out.append(a, '[');
    var first = true;
    for (entries[0..count]) |*e|
    {
        if (e.state == .skipped)
        {
            continue;
        }
        try out.appendSlice(a, if (first) "{\"name\":" else ",{\"name\":");
        first = false;
        try proc.jsonString(a, out, e.name());
        try out.print(a, ",\"bytes\":{d},\"state\":\"{t}\",\"percent\":", .{ e.stamp.bytes, e.state });
        const total = progress.total.load(.monotonic);
        if (e.state == .indexing and total > 0)
        {
            try out.print(a, "{d}", .{progress.done.load(.monotonic) * 100 / total});
        }
        else
        {
            try out.appendSlice(a, "null");
        }
        try out.appendSlice(a, ",\"why\":");
        try proc.jsonString(a, out, e.why());
        try out.append(a, '}');
    }
    try out.append(a, ']');
}

fn loop() void
{
    while (true)
    {
        var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
        scan(arena.allocator()) catch |err|
        {
            std.debug.print("index: scanning the models folder failed: {t}\n", .{err});
        };
        arena.deinit();
        plat.sleepMs(scan_ms);
    }
}

/// Brings the list up to date with the folder, then indexes the first file that has settled.
fn scan(a: std.mem.Allocator) !void
{
    mutex.acquire();
    const dir = try a.dupe(u8, dir_buf[0..dir_len]);
    mutex.release();
    if (dir.len == 0)
    {
        return;
    }
    var next: [max_files]Entry = undefined;
    var n: usize = 0;
    const now = proc.monoNs();
    for (try proc.fileNames(a, dir)) |name|
    {
        if (n == max_files or !proc.modelCandidate(a, dir, name) or proc.modelSize(a, dir, name) != null or proc.hasShare(a, dir, name))
        {
            continue;
        }
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, name });
        const stamp = proc.modelStamp(a, path) orelse continue;
        var e: Entry = .{ .stamp = stamp, .since_ns = now };
        @memcpy(e.name_buf[0..name.len], name);
        e.name_len = name.len;
        mutex.acquire();
        for (entries[0..count]) |*old|
        {
            if (std.mem.eql(u8, old.name(), name) and std.meta.eql(old.stamp, stamp))
            {
                e = old.*;
            }
        }
        mutex.release();
        next[n] = e;
        n += 1;
    }
    mutex.acquire();
    if (!std.mem.eql(u8, dir_buf[0..dir_len], dir))
    {
        mutex.release();
        return;
    }
    @memcpy(entries[0..n], next[0..n]);
    count = n;
    var pick: ?usize = null;
    for (entries[0..count], 0..) |*e, i|
    {
        if (e.state == .waiting and now - e.since_ns >= settle_ns)
        {
            pick = i;
            break;
        }
    }
    const i = pick orelse
    {
        mutex.release();
        return;
    };
    const name = try a.dupe(u8, entries[i].name());
    const stamp = entries[i].stamp;
    mutex.release();

    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
    if (beingWritten(a, path))
    {
        mark(dir, name, stamp, .waiting, "");
        return;
    }
    mark(dir, name, stamp, .indexing, "");
    const result = indexFile(path);
    const after = proc.modelStamp(a, path);
    if (after == null or !std.meta.eql(after.?, stamp))
    {
        // Changed while it was read, so the index may not match it.
        const sum = try std.fmt.allocPrintSentinel(a, "{s}.tfsum", .{path}, 0);
        plat.deleteFile(sum);
        mark(dir, name, stamp, .waiting, "");
        return;
    }
    if (result) |_|
    {
        mark(dir, name, stamp, .skipped, "");
    }
    else |err|
    {
        const why = switch (err)
        {
            error.SplitTensors => "holds no tensors (the first part of a split GGUF); the part with the tensors is indexed instead",
            error.UnknownFormat, error.BadMagic, error.Truncated => "not a GGUF model file",
            error.UnsupportedModel => "a model type or quantization the engine cannot run from safetensors yet",
            error.BadConfig => "config.json is missing or lacks a value the engine needs",
            error.BadIndexJson => "model.safetensors.index.json cannot be read",
            error.FileNotFound => "a file the folder's index names is missing (a download still running?)",
            error.MissingTensor, error.BadShape, error.UnsupportedFormat => "a tensor is missing, or its shape or type does not match config.json",
            error.OutOfMemory => "not enough memory to read one layer's experts",
            error.BadTensor => "the file ends before its last tensor (a copy cut short?)",
            error.CannotWriteIndex => "could not write the .tfsum file beside it",
            else => @errorName(err),
        };
        if (err != error.SplitTensors)
        {
            std.debug.print("index: cannot index {s}: {s}\n", .{ path, why });
        }
        mark(dir, name, stamp, if (err == error.SplitTensors) .skipped else .failed, why);
    }
}

fn mark(dir: []const u8, name: []const u8, stamp: proc.Stamp, state: State, why: []const u8) void
{
    mutex.acquire();
    defer mutex.release();
    if (!std.mem.eql(u8, dir_buf[0..dir_len], dir))
    {
        return;
    }
    for (entries[0..count]) |*e|
    {
        if (std.mem.eql(u8, e.name(), name) and std.meta.eql(e.stamp, stamp))
        {
            e.state = state;
            e.setWhy(why);
            if (state == .waiting)
            {
                e.since_ns = proc.monoNs();
            }
        }
    }
}

/// Windows: true if another program has the file, or a file in the folder, open for writing (a copy still running).
fn beingWritten(a: std.mem.Allocator, path: [:0]const u8) bool
{
    if (!is_windows)
    {
        return false;
    }
    if (mf.isDir(path))
    {
        for (proc.fileNames(a, path) catch return true) |name|
        {
            const inner = std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ path, name }, 0) catch return true;
            if (!mf.isDir(inner) and beingWritten(a, inner))
            {
                return true;
            }
        }
        return false;
    }
    var wide: [1024:0]u16 = undefined;
    const w = win32.widePath(path, &wide) orelse return true;
    const h = win32.CreateFileW(w, win32.GENERIC_READ, win32.FILE_SHARE_READ, null, win32.OPEN_EXISTING, win32.FILE_ATTRIBUTE_NORMAL, null);
    if (h == win32.INVALID_HANDLE_VALUE)
    {
        return true;
    }
    _ = win32.CloseHandle(h);
    return false;
}

/// Indexes one model file and prints what it did.
pub fn indexFile(path: [:0]const u8) !void
{
    const gpa = std.heap.smp_allocator;
    const file = try mf.File.open(path);
    defer file.close();
    var state = try mf.openModel(gpa, path, file, null);
    defer state.deinit(gpa);
    std.debug.print("index: making {s}.tfsum\n", .{path});
    const got = try mf.writeIndex(gpa, path, file, state.model, &progress, null);
    std.debug.print("index: CRC32C of {d} expert weights ({d:.2} GB) in {d:.2} s, written to {s}.tfsum\n", .{
        got.weights, @as(f64, @floatFromInt(got.bytes)) / 1e9, @as(f64, @floatFromInt(got.ns)) / 1e9, path,
    });
}
