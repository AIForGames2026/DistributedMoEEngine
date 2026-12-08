//! Child processes and machine facts for the operator dashboard and its node
//! agents (TASK-25). Linux, and Windows (TASK-43) through `win_child.zig` and Win32.
const std = @import("std");
const c = std.c;
const linux = std.os.linux;
const openai = @import("openai.zig");
const plat = @import("plat.zig");
const win32 = @import("win32.zig");
const mf = @import("model_file.zig");
const is_windows = @import("builtin").os.tag == .windows;

pub const FileStat = struct {
    size: u64,
    mode: u32,
};

/// Size and mode of an open file (`path` empty) or of `path`.
pub fn statAt(fd: c.fd_t, path: [*:0]const u8) ?FileStat
{
    var sx: linux.Statx = undefined;
    const empty = path[0] == 0;
    const r = linux.statx(if (empty) fd else linux.AT.FDCWD, path, if (empty) 0x1000 else 0, .{ .TYPE = true, .MODE = true, .SIZE = true }, &sx);
    if (linux.errno(r) != .SUCCESS)
    {
        return null;
    }
    return .{ .size = sx.size, .mode = sx.mode };
}

/// An engine process started by the dashboard or an agent, with its output in a log file.
pub const Child = if (is_windows) @import("win_child.zig").Child else PosixChild;

/// Starts `argv` in a session of its own, so it outlives this process; it keeps no stdin or output.
pub fn spawnDetached(gpa: std.mem.Allocator, argv: []const []const u8) bool
{
    if (is_windows)
    {
        return @import("win_child.zig").spawnDetached(gpa, argv);
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const args = a.allocSentinel(?[*:0]const u8, argv.len, null) catch return false;
    for (argv, 0..) |arg, i|
    {
        args[i] = (a.dupeSentinel(u8, arg, 0) catch return false).ptr;
    }
    const pid = c.fork();
    if (pid < 0)
    {
        return false;
    }
    if (pid == 0)
    {
        // Only async-signal-safe calls between fork and exec.
        _ = c.setsid();
        const nul = c.open("/dev/null", .{ .ACCMODE = .RDWR }, @as(c.mode_t, 0));
        if (nul >= 0)
        {
            _ = c.dup2(nul, 0);
            _ = c.dup2(nul, 1);
            _ = c.dup2(nul, 2);
        }
        var other: c.fd_t = 3;
        while (other < 4096) : (other += 1)
        {
            _ = c.close(other);
        }
        _ = c.execve(args[0].?, args.ptr, @ptrCast(c.environ));
        c._exit(127);
    }
    return true;
}

const PosixChild = struct {
    pid: c.pid_t,
    log_path: []u8,
    started_ns: u64,
    /// Set once the process has exited: its exit code, or 128 plus the signal that ended it.
    exit: ?u8 = null,

    /// Starts `argv` in its own process group with output going to `log_path`. The
    /// child is sent SIGTERM if the thread that started it ends, so call this
    /// from a thread that lives as long as the child should.
    pub fn spawn(gpa: std.mem.Allocator, argv: []const []const u8, log_path: []const u8) !Child
    {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const args = try a.allocSentinel(?[*:0]const u8, argv.len, null);
        for (argv, 0..) |arg, i|
        {
            args[i] = try a.dupeSentinel(u8, arg, 0);
        }
        const log_z = try a.dupeSentinel(u8, log_path, 0);
        const owned_log = try gpa.dupe(u8, log_path);
        errdefer gpa.free(owned_log);
        const pid = c.fork();
        if (pid < 0)
        {
            return error.ForkFailed;
        }
        if (pid == 0)
        {
            // Only async-signal-safe calls between fork and exec.
            _ = c.setpgid(0, 0);
            _ = c.prctl(1, @as(c_ulong, 15));
            const fd = c.open(log_z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
            const nul = c.open("/dev/null", .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
            if (fd < 0 or nul < 0)
            {
                c._exit(126);
            }
            _ = c.dup2(nul, 0);
            _ = c.dup2(fd, 1);
            _ = c.dup2(fd, 2);
            var other: c.fd_t = 3;
            while (other < 4096) : (other += 1)
            {
                _ = c.close(other);
            }
            _ = c.execve(args[0].?, args.ptr, @ptrCast(c.environ));
            c._exit(127);
        }
        // Also from this side, so a stop right away reaches the whole group.
        _ = c.setpgid(pid, pid);
        return .{ .pid = pid, .log_path = owned_log, .started_ns = monoNs() };
    }

    pub fn deinit(self: *Child, gpa: std.mem.Allocator) void
    {
        gpa.free(self.log_path);
    }

    /// Collects the exit status if the process has ended. True while it runs.
    pub fn alive(self: *Child) bool
    {
        if (self.exit != null)
        {
            return false;
        }
        var status: c_int = 0;
        const r = c.waitpid(self.pid, &status, 1);
        if (r == self.pid)
        {
            const s: u32 = @bitCast(status);
            self.exit = if (s & 0x7f == 0) @intCast((s >> 8) & 0xff) else @intCast(128 + (s & 0x7f));
            return false;
        }
        return true;
    }

    /// SIGTERM to the whole group, then SIGKILL after `grace_ms`; waits for the end.
    pub fn stop(self: *Child, grace_ms: u32) void
    {
        if (!self.alive())
        {
            return;
        }
        _ = c.kill(-self.pid, .TERM);
        var waited: u32 = 0;
        while (waited < grace_ms and self.alive())
        {
            sleepMs(50);
            waited += 50;
        }
        if (self.alive())
        {
            _ = c.kill(-self.pid, .KILL);
            while (self.alive())
            {
                sleepMs(20);
            }
        }
    }

    /// True once the log contains `needle`.
    pub fn logHas(self: *const Child, gpa: std.mem.Allocator, needle: []const u8) bool
    {
        const t = tail(gpa, self.log_path, 64 << 10) catch return false;
        defer gpa.free(t);
        return std.mem.indexOf(u8, t, needle) != null;
    }
};

pub fn monoNs() u64
{
    return plat.monoNs();
}

pub fn sleepMs(ms: u32) void
{
    plat.sleepMs(ms);
}

/// The last `max` bytes of a file, starting at a line boundary when cut.
pub fn tail(gpa: std.mem.Allocator, path: []const u8, max: usize) ![]u8
{
    if (is_windows)
    {
        const h = win32.openFile(path, win32.GENERIC_READ, win32.OPEN_EXISTING) orelse return gpa.dupe(u8, "");
        defer _ = win32.CloseHandle(h);
        var bytes: i64 = 0;
        if (win32.GetFileSizeEx(h, &bytes) == 0)
        {
            return error.ReadFailed;
        }
        const size: usize = @intCast(bytes);
        const start = if (size > max) size - max else 0;
        const buf = try gpa.alloc(u8, size - start);
        defer gpa.free(buf);
        const n = win32.readAt(h, start, buf) orelse return error.ReadFailed;
        return tailFrom(gpa, buf[0..n], start);
    }
    const z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(z);
    const fd = c.open(z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd < 0)
    {
        return gpa.dupe(u8, "");
    }
    defer _ = c.close(fd);
    const st = statAt(fd, "") orelse return error.ReadFailed;
    const size: usize = @intCast(st.size);
    const start = if (size > max) size - max else 0;
    if (size == start)
    {
        return gpa.dupe(u8, "");
    }
    const buf = try gpa.alloc(u8, size - start);
    defer gpa.free(buf);
    const n = c.pread(fd, buf.ptr, buf.len, @intCast(start));
    if (n < 0)
    {
        return error.ReadFailed;
    }
    return tailFrom(gpa, buf[0..@intCast(n)], start);
}

/// A copy of `got`, read from offset `start`, without the partial first line when cut.
fn tailFrom(gpa: std.mem.Allocator, bytes: []const u8, start: usize) ![]u8
{
    var got = bytes;
    if (start > 0)
    {
        if (std.mem.indexOfScalar(u8, got, '\n')) |i|
        {
            got = got[i + 1 ..];
        }
    }
    return gpa.dupe(u8, got);
}

/// A whole small file (up to 1 MB), or null if it cannot be read. Reads to the
/// end instead of trusting the size, which is 0 for /proc and /sys files.
pub fn readSmall(gpa: std.mem.Allocator, path: []const u8) ?[]u8
{
    return readUpTo(gpa, path, 1 << 20);
}

/// The file's first `max` bytes, or all of it if shorter; null if it cannot be opened.
pub fn readUpTo(gpa: std.mem.Allocator, path: []const u8, max: usize) ?[]u8
{
    if (is_windows)
    {
        const h = win32.openFile(path, win32.GENERIC_READ, win32.OPEN_EXISTING) orelse return null;
        defer _ = win32.CloseHandle(h);
        var wout: std.ArrayList(u8) = .empty;
        while (wout.items.len < max)
        {
            wout.ensureUnusedCapacity(gpa, 16 << 10) catch break;
            const n = win32.readAt(h, wout.items.len, wout.unusedCapacitySlice()) orelse break;
            if (n == 0)
            {
                break;
            }
            wout.items.len += n;
        }
        return wout.toOwnedSlice(gpa) catch null;
    }
    const z = gpa.dupeSentinel(u8, path, 0) catch return null;
    defer gpa.free(z);
    const fd = c.open(z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd < 0)
    {
        return null;
    }
    defer _ = c.close(fd);
    var out: std.ArrayList(u8) = .empty;
    while (out.items.len < max)
    {
        out.ensureUnusedCapacity(gpa, 16 << 10) catch break;
        const n = c.read(fd, out.unusedCapacitySlice().ptr, out.unusedCapacitySlice().len);
        if (n <= 0)
        {
            break;
        }
        out.items.len += @intCast(n);
    }
    return out.toOwnedSlice(gpa) catch null;
}

pub const ModelFile = struct {
    name: []const u8,
    bytes: u64,
};

/// A model name the agents accept: a plain name, of a .gguf file or a Hugging Face folder.
pub fn validModelName(name: []const u8) bool
{
    if (name.len == 0 or name.len > 200 or name[0] == '.')
    {
        return false;
    }
    for (name) |ch|
    {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '-' or ch == '_'))
        {
            return false;
        }
    }
    return true;
}

fn fileSize(gpa: std.mem.Allocator, path: []const u8) ?u64
{
    if (is_windows)
    {
        return plat.regularFileBytes(path);
    }
    const z = gpa.dupeSentinel(u8, path, 0) catch return null;
    defer gpa.free(z);
    const st = statAt(-1, z) orelse return null;
    if (st.mode & 0o170000 != 0o100000)
    {
        return null;
    }
    return st.size;
}

/// True if `path` is a Hugging Face checkpoint folder: config.json and safetensors weights.
pub fn isModelFolder(gpa: std.mem.Allocator, path: []const u8) bool
{
    for ([_][]const u8{ "model.safetensors.index.json", "model.safetensors" }) |weights|
    {
        const config = std.fmt.allocPrintSentinel(gpa, "{s}/config.json", .{path}, 0) catch return false;
        defer gpa.free(config);
        const w = std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ path, weights }, 0) catch return false;
        defer gpa.free(w);
        if (mf.exists(config) and mf.exists(w))
        {
            return true;
        }
    }
    return false;
}

/// True if `dir/name` is something to index: a .gguf file or a checkpoint folder.
pub fn modelCandidate(gpa: std.mem.Allocator, dir: []const u8, name: []const u8) bool
{
    if (!validModelName(name))
    {
        return false;
    }
    if (std.mem.endsWith(u8, name, ".gguf"))
    {
        return !mf.laterSplitPart(name);
    }
    const path = std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, name }) catch return false;
    defer gpa.free(path);
    return isModelFolder(gpa, path);
}

/// A model's sizes: what its .tfsum index records (a folder's shared offset space) and its weights on disk.
fn modelBytes(gpa: std.mem.Allocator, path: []const u8) ?struct { index: u64, weights: u64 }
{
    if (std.mem.endsWith(u8, path, ".gguf") and mf.splitCount(path) == null)
    {
        if (mf.laterSplitPart(std.fs.path.basename(path)))
        {
            return null;
        }
        const n = fileSize(gpa, path) orelse return null;
        return .{ .index = n, .weights = n };
    }
    if (!std.mem.endsWith(u8, path, ".gguf") and !isModelFolder(gpa, path))
    {
        return null;
    }
    const z = gpa.dupeSentinel(u8, path, 0) catch return null;
    defer gpa.free(z);
    const f = mf.File.open(z) catch return null;
    defer f.close();
    var weights: u64 = 0;
    for (f.shards) |sh|
    {
        weights += sh.bytes;
    }
    return .{ .index = f.bytes, .weights = weights };
}

/// Size of `dir/name`'s weights if it is a model the engine can load (with its .tfsum index).
pub fn modelSize(gpa: std.mem.Allocator, dir: []const u8, name: []const u8) ?u64
{
    if (!validModelName(name))
    {
        return null;
    }
    const path = std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, name }) catch return null;
    defer gpa.free(path);
    const sum = std.fmt.allocPrint(gpa, "{s}.tfsum", .{path}) catch return null;
    defer gpa.free(sum);
    const size = modelBytes(gpa, path) orelse return null;
    if (!indexMatches(gpa, sum, size.index))
    {
        return null;
    }
    return size.weights;
}

/// True if `dir/name` is a model share (TASK-55), whose index its own agent writes once the share is verified.
pub fn hasShare(gpa: std.mem.Allocator, dir: []const u8, name: []const u8) bool
{
    const p = std.fmt.allocPrintSentinel(gpa, "{s}/{s}.share", .{ dir, name }, 0) catch return false;
    defer gpa.free(p);
    return mf.exists(p);
}

/// True if the .tfsum index at `sum_path` was made for a file of `size` bytes.
pub fn indexMatches(gpa: std.mem.Allocator, sum_path: []const u8, size: u64) bool
{
    var buf: [64]u8 = undefined;
    const head = readHead(gpa, sum_path, &buf) orelse return false;
    const line = head[0 .. std.mem.indexOfScalar(u8, head, '\n') orelse return false];
    var words = std.mem.tokenizeScalar(u8, line, ' ');
    if (!std.mem.eql(u8, words.next() orelse "", "tfsum") or !std.mem.eql(u8, words.next() orelse "", "1"))
    {
        return false;
    }
    const n = std.fmt.parseInt(u64, words.next() orelse "", 10) catch return false;
    return n == size;
}

/// The first bytes of a file, up to `buf.len`.
fn readHead(gpa: std.mem.Allocator, path: []const u8, buf: []u8) ?[]u8
{
    if (is_windows)
    {
        const h = win32.openFile(path, win32.GENERIC_READ, win32.OPEN_EXISTING) orelse return null;
        defer _ = win32.CloseHandle(h);
        const n = win32.readAt(h, 0, buf) orelse return null;
        return buf[0..n];
    }
    const z = gpa.dupeSentinel(u8, path, 0) catch return null;
    defer gpa.free(z);
    const fd = c.open(z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd < 0)
    {
        return null;
    }
    defer _ = c.close(fd);
    const n = c.read(fd, buf.ptr, buf.len);
    return if (n < 0) null else buf[0..@intCast(n)];
}

/// A regular file's size and last-write time, to tell when a copy into the folder has finished.
pub const Stamp = struct {
    bytes: u64,
    written: i128,
};

pub fn fileStamp(gpa: std.mem.Allocator, path: []const u8) ?Stamp
{
    if (is_windows)
    {
        var wide: [1024:0]u16 = undefined;
        const w = win32.widePath(path, &wide) orelse return null;
        var attr: win32.FILE_ATTRIBUTE_DATA = undefined;
        if (win32.GetFileAttributesExW(w, 0, &attr) == 0 or attr.attributes & win32.FILE_ATTRIBUTE_DIRECTORY != 0)
        {
            return null;
        }
        return .{ .bytes = (@as(u64, attr.size_high) << 32) | attr.size_low, .written = attr.written };
    }
    const z = gpa.dupeSentinel(u8, path, 0) catch return null;
    defer gpa.free(z);
    var sx: linux.Statx = undefined;
    const r = linux.statx(linux.AT.FDCWD, z, 0, .{ .TYPE = true, .SIZE = true, .MTIME = true }, &sx);
    if (linux.errno(r) != .SUCCESS or sx.mode & 0o170000 != 0o100000)
    {
        return null;
    }
    return .{ .bytes = sx.size, .written = @as(i128, sx.mtime.sec) * std.time.ns_per_s + sx.mtime.nsec };
}

/// A model's stamp: a file's, or for a folder or split GGUF its shards' total size and its files' latest write.
pub fn modelStamp(gpa: std.mem.Allocator, path: []const u8) ?Stamp
{
    if (mf.splitCount(path)) |n|
    {
        var out: Stamp = .{ .bytes = 0, .written = 0 };
        for (1..n + 1) |part|
        {
            const p = mf.splitPart(gpa, path, @intCast(part)) catch return null;
            defer gpa.free(p);
            const s = fileStamp(gpa, p) orelse return null;
            out.bytes += s.bytes;
            out.written = @max(out.written, s.written);
        }
        return out;
    }
    if (fileStamp(gpa, path)) |s|
    {
        return s;
    }
    if (!isModelFolder(gpa, path))
    {
        return null;
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var out: Stamp = .{ .bytes = 0, .written = 0 };
    for (fileNames(a, path) catch return null) |name|
    {
        const s = fileStamp(a, std.fmt.allocPrint(a, "{s}/{s}", .{ path, name }) catch return null) orelse continue;
        if (std.mem.endsWith(u8, name, ".safetensors"))
        {
            out.bytes += s.bytes;
        }
        out.written = @max(out.written, s.written);
    }
    return out;
}

/// The loadable models in `dir`, sorted by name.
pub fn listModels(a: std.mem.Allocator, dir: []const u8) ![]ModelFile
{
    var out: std.ArrayList(ModelFile) = .empty;
    const names = try fileNames(a, dir);
    for (names) |name|
    {
        if (modelSize(a, dir, name)) |size|
        {
            try out.append(a, .{ .name = name, .bytes = size });
        }
    }
    std.mem.sort(ModelFile, out.items, {}, struct {
        fn lt(_: void, x: ModelFile, y: ModelFile) bool
        {
            return std.mem.order(u8, x.name, y.name) == .lt;
        }
    }.lt);
    return out.items;
}

/// The names in folder `dir`, without "." and "..".
pub fn fileNames(a: std.mem.Allocator, dir: []const u8) ![][]const u8
{
    var out: std.ArrayList([]const u8) = .empty;
    if (is_windows)
    {
        var wide: [1024:0]u16 = undefined;
        const pattern = try std.fmt.allocPrint(a, "{s}\\*", .{dir});
        const w = win32.widePath(pattern, &wide) orelse return out.items;
        var data: win32.WIN32_FIND_DATAW = undefined;
        const find = win32.FindFirstFileW(w, &data);
        if (find == win32.INVALID_HANDLE_VALUE)
        {
            return out.items;
        }
        defer _ = win32.FindClose(find);
        while (true)
        {
            const len = std.mem.indexOfScalar(u16, &data.name, 0) orelse data.name.len;
            const name = try std.unicode.utf16LeToUtf8Alloc(a, data.name[0..len]);
            if (!std.mem.eql(u8, name, ".") and !std.mem.eql(u8, name, ".."))
            {
                try out.append(a, name);
            }
            if (win32.FindNextFileW(find, &data) == 0)
            {
                break;
            }
        }
        return out.items;
    }
    const z = try a.dupeSentinel(u8, dir, 0);
    const d = c.opendir(z) orelse return out.items;
    defer _ = c.closedir(d);
    while (c.readdir(d)) |ent|
    {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.eql(u8, name, ".") and !std.mem.eql(u8, name, ".."))
        {
            try out.append(a, try a.dupe(u8, name));
        }
    }
    return out.items;
}

pub const Rdma = struct {
    dev: []const u8,
    /// IPv4 addresses (network order) from the device's RoCE GID table.
    ips: []u32,
};

/// The machine's RDMA devices and their IPv4 addresses, read from sysfs.
pub fn rdmaDevices(a: std.mem.Allocator) ![]Rdma
{
    var out: std.ArrayList(Rdma) = .empty;
    if (is_windows)
    {
        return out.items; // RDMA is Linux only
    }
    const d = c.opendir("/sys/class/infiniband") orelse return out.items;
    defer _ = c.closedir(d);
    while (c.readdir(d)) |ent|
    {
        const dev = std.mem.sliceTo(&ent.name, 0);
        if (dev[0] == '.' or !validDevice(dev))
        {
            continue;
        }
        var ips: std.ArrayList(u32) = .empty;
        var i: usize = 0;
        while (i < 16) : (i += 1)
        {
            const path = try std.fmt.allocPrint(a, "/sys/class/infiniband/{s}/ports/1/gids/{d}", .{ dev, i });
            const text = readSmall(a, path) orelse break;
            if (ipFromGid(std.mem.trim(u8, text, " \n"))) |ip|
            {
                if (std.mem.indexOfScalar(u32, ips.items, ip) == null)
                {
                    try ips.append(a, ip);
                }
            }
        }
        try out.append(a, .{ .dev = try a.dupe(u8, dev), .ips = ips.items });
    }
    return out.items;
}

/// An RDMA device name as the agents accept it.
pub fn validDevice(dev: []const u8) bool
{
    if (dev.len == 0 or dev.len > 32)
    {
        return false;
    }
    for (dev) |ch|
    {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '-'))
        {
            return false;
        }
    }
    return true;
}

/// The IPv4 address in an IPv4-mapped GID ("0000:...:ffff:c0a8:c50d").
pub fn ipFromGid(gid: []const u8) ?u32
{
    const prefix = "0000:0000:0000:0000:0000:ffff:";
    if (gid.len != prefix.len + 9 or !std.mem.startsWith(u8, gid, prefix) or gid[prefix.len + 4] != ':')
    {
        return null;
    }
    const hi = std.fmt.parseInt(u16, gid[prefix.len..][0..4], 16) catch return null;
    const lo = std.fmt.parseInt(u16, gid[prefix.len + 5 ..][0..4], 16) catch return null;
    const b: [4]u8 = .{ @intCast(hi >> 8), @intCast(hi & 0xff), @intCast(lo >> 8), @intCast(lo & 0xff) };
    return @bitCast(b);
}

/// Bits two IPv4 addresses (network order) share from the top.
pub fn commonPrefix(x: u32, y: u32) u6
{
    const a = std.mem.bigToNative(u32, x);
    const b = std.mem.bigToNative(u32, y);
    return @intCast(@clz(a ^ b));
}

pub const Memory = struct {
    total_mb: u64 = 0,
    available_mb: u64 = 0,
};

pub fn memory(gpa: std.mem.Allocator) Memory
{
    var m: Memory = .{};
    if (is_windows)
    {
        var st: win32.MEMORYSTATUSEX = .{};
        if (win32.GlobalMemoryStatusEx(&st) != 0)
        {
            m.total_mb = st.total_phys >> 20;
            m.available_mb = st.avail_phys >> 20;
        }
        return m;
    }
    const text = readSmall(gpa, "/proc/meminfo") orelse return m;
    defer gpa.free(text);
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line|
    {
        const field = if (std.mem.startsWith(u8, line, "MemTotal:")) &m.total_mb else if (std.mem.startsWith(u8, line, "MemAvailable:")) &m.available_mb else continue;
        var words = std.mem.tokenizeScalar(u8, line, ' ');
        _ = words.next();
        const kb = std.fmt.parseInt(u64, words.next() orelse "0", 10) catch 0;
        field.* = kb / 1024;
    }
    return m;
}

/// The first NVIDIA GPU's model name, from the driver's proc files.
pub fn gpuName(a: std.mem.Allocator) ?[]const u8
{
    if (is_windows)
    {
        // A service runs where no display adapters are listed, so ask the driver first.
        if (nvmlName(a)) |n|
        {
            return n;
        }
        // The display adapters Windows knows; the first NVIDIA one.
        var i: u32 = 0;
        while (i < 16) : (i += 1)
        {
            var dd: win32.DISPLAY_DEVICEA = .{};
            if (win32.EnumDisplayDevicesA(null, i, &dd, 0) == 0)
            {
                break;
            }
            const name = std.mem.sliceTo(&dd.string, 0);
            if (std.mem.startsWith(u8, name, "NVIDIA "))
            {
                return std.mem.trim(u8, a.dupe(u8, name["NVIDIA ".len..]) catch return null, " ");
            }
        }
        return null;
    }
    const d = c.opendir("/proc/driver/nvidia/gpus") orelse return null;
    defer _ = c.closedir(d);
    while (c.readdir(d)) |ent|
    {
        const bus = std.mem.sliceTo(&ent.name, 0);
        if (bus[0] == '.')
        {
            continue;
        }
        const path = std.fmt.allocPrint(a, "/proc/driver/nvidia/gpus/{s}/information", .{bus}) catch return null;
        const text = readSmall(a, path) orelse continue;
        var it = std.mem.splitScalar(u8, text, '\n');
        while (it.next()) |line|
        {
            if (std.mem.startsWith(u8, line, "Model:"))
            {
                return std.mem.trim(u8, line[6..], " \t");
            }
        }
    }
    return null;
}

pub fn hostName(buf: *[64]u8) []const u8
{
    @memset(buf, 0);
    return plat.hostName(buf) orelse "";
}

pub fn formatIp4(addr: u32, buf: *[16]u8) []const u8
{
    const b: [4]u8 = @bitCast(addr);
    return std.fmt.bufPrint(buf, "{d}.{d}.{d}.{d}", .{ b[0], b[1], b[2], b[3] }) catch unreachable;
}

/// Appends `s` as a JSON string.
pub fn jsonString(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void
{
    try openai.writeString(a, out, s);
}

test "reads IPv4 addresses from RoCE GIDs" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("192.168.197.13", formatIp4(ipFromGid("0000:0000:0000:0000:0000:ffff:c0a8:c50d").?, &buf));
    try std.testing.expect(ipFromGid("fe80:0000:0000:0000:4a2c:d6ff:fe00:0001") == null);
    const a: u32 = @bitCast([4]u8{ 192, 168, 197, 13 });
    const b: u32 = @bitCast([4]u8{ 192, 168, 197, 12 });
    const o: u32 = @bitCast([4]u8{ 192, 168, 177, 11 });
    try std.testing.expect(commonPrefix(a, b) > commonPrefix(a, o));
}

test "accepts only plain model file names" {
    try std.testing.expect(validModelName("olmoe-1b-7b-q8_0.gguf"));
    try std.testing.expect(!validModelName("../etc/passwd.gguf"));
    try std.testing.expect(!validModelName("a/b.gguf"));
    try std.testing.expect(!validModelName(".hidden.gguf"));
    try std.testing.expect(validModelName("Qwen1.5-MoE-A2.7B"));
    try std.testing.expect(!validModelName("x y.gguf"));
}

test "a model is listed only with an index made for its size" {
    const gpa = std.testing.allocator;
    const dir = if (is_windows) plat.env("TEMP") orelse return error.SkipZigTest else "/tmp";
    const model = try std.fmt.allocPrintSentinel(gpa, "{s}/tf_index_test.gguf", .{dir}, 0);
    defer gpa.free(model);
    const sum = try std.fmt.allocPrintSentinel(gpa, "{s}.tfsum", .{model}, 0);
    defer gpa.free(sum);
    defer plat.deleteFile(model);
    defer plat.deleteFile(sum);
    try plat.writeFile(model, "GGUF0123456789");
    try std.testing.expectEqual(@as(?u64, null), modelSize(gpa, dir, "tf_index_test.gguf"));
    try plat.writeFile(sum, "tfsum 1 13\n0 4 00000000\n");
    try std.testing.expectEqual(@as(?u64, null), modelSize(gpa, dir, "tf_index_test.gguf")); // made for another file
    try plat.writeFile(sum, "tfsum 1 14\n0 4 00000000\n");
    try std.testing.expectEqual(@as(?u64, 14), modelSize(gpa, dir, "tf_index_test.gguf"));
    const before = fileStamp(gpa, model).?;
    try std.testing.expectEqual(@as(u64, 14), before.bytes);
    try plat.writeFile(model, "GGUF0123456789abc");
    try std.testing.expect(!std.meta.eql(before, fileStamp(gpa, model).?));
    try std.testing.expectEqual(@as(?Stamp, null), fileStamp(gpa, dir));
    try std.testing.expectEqual(@as(?Stamp, null), modelStamp(gpa, dir)); // not a checkpoint folder
}

test "a checkpoint folder is one model: shards in one offset space, one index, its weights' size" {
    const gpa = std.testing.allocator;
    const tmp = if (is_windows) plat.env("TEMP") orelse return error.SkipZigTest else "/tmp";
    const dir = try std.fmt.allocPrintSentinel(gpa, "{s}/tf_folder_test", .{tmp}, 0);
    defer gpa.free(dir);
    plat.makeDir(dir);
    defer plat.deleteDir(dir);
    const names = [_][]const u8{ "config.json", "model.safetensors.index.json", "b.safetensors", "a.safetensors" };
    const bodies = [_][]const u8{ "{}", "{\"weight_map\":{\"x\":\"b.safetensors\",\"y\":\"a.safetensors\",\"z\":\"b.safetensors\"}}", "BBBBBBB", "AAAA" };
    var paths: [names.len][:0]u8 = undefined;
    for (names, bodies, &paths) |n, b, *p|
    {
        p.* = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, n }, 0);
        try plat.writeFile(p.*, b);
    }
    defer for (paths) |p|
    {
        plat.deleteFile(p);
        gpa.free(p);
    };
    try std.testing.expect(isModelFolder(gpa, dir));
    const f = try mf.File.open(dir);
    defer f.close();
    try std.testing.expectEqual(@as(usize, 2), f.shards.len);
    try std.testing.expectEqual(mf.shardBase(3), f.bytes); // two shards and the slot for made tensors
    var got: [3]u8 = undefined;
    try f.readAt(mf.shardBase(1) + 2, &got); // shards in name order: a, then b
    try std.testing.expectEqualStrings("BBB", &got);
    try f.readAt(1, &got);
    try std.testing.expectEqualStrings("AAA", &got);
    try std.testing.expectEqual(@as(?u64, null), modelSize(gpa, tmp, "tf_folder_test"));
    const sum = try std.fmt.allocPrintSentinel(gpa, "{s}.tfsum", .{dir}, 0);
    defer gpa.free(sum);
    defer plat.deleteFile(sum);
    const head = try std.fmt.allocPrint(gpa, "tfsum 1 {d}\n", .{mf.shardBase(3)});
    defer gpa.free(head);
    try plat.writeFile(sum, head);
    try std.testing.expectEqual(@as(?u64, 11), modelSize(gpa, tmp, "tf_folder_test"));
    try std.testing.expectEqual(@as(u64, 11), modelStamp(gpa, dir).?.bytes);
}

test "a child's exit code and log are collected" {
    const gpa = std.testing.allocator;
    if (is_windows)
    {
        const temp = plat.env("TEMP") orelse return error.SkipZigTest;
        const log1 = try std.fmt.allocPrint(gpa, "{s}\\tf_proc_test.log", .{temp});
        defer gpa.free(log1);
        const log2 = try std.fmt.allocPrint(gpa, "{s}\\tf_proc_test2.log", .{temp});
        defer gpa.free(log2);
        var ch = try Child.spawn(gpa, &.{ "cmd.exe", "/c", "echo listening on port 5 & exit 3" }, log1);
        defer ch.deinit(gpa);
        var n: usize = 0;
        while (ch.alive() and n < 500) : (n += 1)
        {
            sleepMs(10);
        }
        try std.testing.expectEqual(@as(?u8, 3), ch.exit);
        try std.testing.expect(ch.logHas(gpa, "listening on port"));
        var long = try Child.spawn(gpa, &.{ "cmd.exe", "/c", "ping -n 30 127.0.0.1" }, log2);
        defer long.deinit(gpa);
        long.stop(2000);
        try std.testing.expectEqual(@as(?u8, 128 + 15), long.exit);
        return;
    }
    var ch = try Child.spawn(gpa, &.{ "/bin/sh", "-c", "echo listening on port 5; exit 3" }, "/tmp/tf_proc_test.log");
    defer ch.deinit(gpa);
    var n: usize = 0;
    while (ch.alive() and n < 200) : (n += 1)
    {
        sleepMs(10);
    }
    try std.testing.expectEqual(@as(?u8, 3), ch.exit);
    try std.testing.expect(ch.logHas(gpa, "listening on port"));
    var long = try Child.spawn(gpa, &.{ "/bin/sh", "-c", "sleep 30" }, "/tmp/tf_proc_test2.log");
    defer long.deinit(gpa);
    long.stop(2000);
    try std.testing.expectEqual(@as(?u8, 128 + 15), long.exit);
}

/// What a node can give for experts, by tier (TASK-56).
pub const Tiers = struct {
    /// The first NVIDIA GPU's memory, if NVML reports it.
    vram_total_mb: u64 = 0,
    vram_free_mb: u64 = 0,
    /// The GPU reads host memory in place (GB10): its memory is the RAM's.
    unified: bool = false,
    /// Windows: what programs may still allocate, VRAM included; 0 elsewhere, or if not known.
    commit_free_mb: u64 = 0,
    /// Free space where the models folder is, and the kind of drive.
    disk_free_mb: u64 = 0,
    hdd: bool = false,
};

const NvmlMemory = extern struct { total: u64, free: u64, used: u64 };

/// The first NVIDIA GPU's memory from NVML, the driver's own library; null without one.
/// A GPU that shares host memory (GB10) reports none, so it counts as unified.
fn nvmlMemory() ?NvmlMemory
{
    const Init = *const fn () callconv(.c) c_int;
    const Handle = *const fn (u32, *?*anyopaque) callconv(.c) c_int;
    const Mem = *const fn (?*anyopaque, *NvmlMemory) callconv(.c) c_int;
    var init: Init = undefined;
    var handle: Handle = undefined;
    var mem: Mem = undefined;
    var shutdown: Init = undefined;
    if (is_windows)
    {
        const lib = win32.LoadLibraryW(std.unicode.utf8ToUtf16LeStringLiteral("C:\\Windows\\System32\\nvml.dll")) orelse return null;
        init = @ptrCast(win32.GetProcAddress(lib, "nvmlInit_v2") orelse return null);
        handle = @ptrCast(win32.GetProcAddress(lib, "nvmlDeviceGetHandleByIndex_v2") orelse return null);
        mem = @ptrCast(win32.GetProcAddress(lib, "nvmlDeviceGetMemoryInfo") orelse return null);
        shutdown = @ptrCast(win32.GetProcAddress(lib, "nvmlShutdown") orelse return null);
    }
    else
    {
        var lib = std.DynLib.open("libnvidia-ml.so.1") catch return null;
        init = lib.lookup(Init, "nvmlInit_v2") orelse return null;
        handle = lib.lookup(Handle, "nvmlDeviceGetHandleByIndex_v2") orelse return null;
        mem = lib.lookup(Mem, "nvmlDeviceGetMemoryInfo") orelse return null;
        shutdown = lib.lookup(Init, "nvmlShutdown") orelse return null;
    }
    if (init() != 0)
    {
        return null;
    }
    defer _ = shutdown();
    var dev: ?*anyopaque = null;
    if (handle(0, &dev) != 0)
    {
        return null;
    }
    var m: NvmlMemory = undefined;
    if (mem(dev, &m) != 0)
    {
        return .{ .total = 0, .free = 0, .used = 0 };
    }
    return m;
}

/// The first NVIDIA GPU's name from NVML on Windows, without its "NVIDIA " prefix.
fn nvmlName(a: std.mem.Allocator) ?[]const u8
{
    const Init = *const fn () callconv(.c) c_int;
    const Handle = *const fn (u32, *?*anyopaque) callconv(.c) c_int;
    const Name = *const fn (?*anyopaque, [*]u8, u32) callconv(.c) c_int;
    const lib = win32.LoadLibraryW(std.unicode.utf8ToUtf16LeStringLiteral("C:\\Windows\\System32\\nvml.dll")) orelse return null;
    const init: Init = @ptrCast(win32.GetProcAddress(lib, "nvmlInit_v2") orelse return null);
    const handle: Handle = @ptrCast(win32.GetProcAddress(lib, "nvmlDeviceGetHandleByIndex_v2") orelse return null);
    const name: Name = @ptrCast(win32.GetProcAddress(lib, "nvmlDeviceGetName") orelse return null);
    const shutdown: Init = @ptrCast(win32.GetProcAddress(lib, "nvmlShutdown") orelse return null);
    if (init() != 0)
    {
        return null;
    }
    defer _ = shutdown();
    var dev: ?*anyopaque = null;
    var buf: [96]u8 = undefined;
    if (handle(0, &dev) != 0 or name(dev, &buf, buf.len) != 0)
    {
        return null;
    }
    const text = std.mem.sliceTo(&buf, 0);
    const bare = if (std.mem.startsWith(u8, text, "NVIDIA ")) text["NVIDIA ".len..] else text;
    return a.dupe(u8, std.mem.trim(u8, bare, " ")) catch null;
}

const Statvfs = extern struct { bsize: c_ulong, frsize: c_ulong, blocks: u64, bfree: u64, bavail: u64, rest: [16]u64 };
extern "c" fn statvfs(path: [*:0]const u8, buf: *Statvfs) c_int;

/// The node's tiers: its GPU's memory and the models folder's drive.
pub fn tiers(a: std.mem.Allocator, models: []const u8) Tiers
{
    var t: Tiers = .{};
    if (nvmlMemory()) |m|
    {
        t.vram_total_mb = m.total >> 20;
        t.vram_free_mb = m.free >> 20;
        t.unified = m.total == 0;
    }
    if (is_windows)
    {
        var wide: [1024:0]u16 = undefined;
        if (win32.widePath(models, &wide)) |w|
        {
            var avail: u64 = 0;
            if (win32.GetDiskFreeSpaceExW(w, &avail, null, null) != 0)
            {
                t.disk_free_mb = avail >> 20;
            }
        }
        var st: win32.MEMORYSTATUSEX = .{};
        if (win32.GlobalMemoryStatusEx(&st) != 0)
        {
            t.commit_free_mb = st.avail_page >> 20;
        }
        t.hdd = seekPenalty(models);
        return t;
    }
    const z = a.dupeSentinel(u8, models, 0) catch return t;
    defer a.free(z);
    var st: Statvfs = undefined;
    if (statvfs(z, &st) == 0)
    {
        t.disk_free_mb = (st.bavail * st.frsize) >> 20;
    }
    t.hdd = rotational(a, z);
    return t;
}

/// Windows: whether the volume holding `dir` (a drive-letter path) reports a seek penalty, as a spinning disk does.
fn seekPenalty(dir: []const u8) bool
{
    if (!is_windows or dir.len < 2 or dir[1] != ':')
    {
        return false;
    }
    var name = std.unicode.utf8ToUtf16LeStringLiteral("\\\\.\\C:").*;
    name[4] = std.ascii.toUpper(dir[0]);
    const h = win32.CreateFileW(&name, 0, win32.FILE_SHARE_READ | 0x2, null, win32.OPEN_EXISTING, 0, null);
    if (h == win32.INVALID_HANDLE_VALUE)
    {
        return false;
    }
    defer _ = win32.CloseHandle(h);
    // STORAGE_PROPERTY_QUERY for StorageDeviceSeekPenaltyProperty (7), a standard query.
    const query = [3]u32{ 7, 0, 0 };
    var out: [3]u32 = @splat(0);
    var got: win32.DWORD = 0;
    if (win32.DeviceIoControl(h, win32.IOCTL_STORAGE_QUERY_PROPERTY, &query, @sizeOf(@TypeOf(query)), &out, @sizeOf(@TypeOf(out)), &got, null) == 0 or got < 9)
    {
        return false;
    }
    return out[2] & 0xFF != 0;
}

/// Linux: whether the block device under `dir` spins, from the longest matching mount and sysfs.
fn rotational(a: std.mem.Allocator, dir: [:0]const u8) bool
{
    var real: [4096]u8 = undefined;
    const path = std.mem.sliceTo(c.realpath(dir, &real) orelse return false, 0);
    const mounts = readSmall(a, "/proc/mounts") orelse return false;
    defer a.free(mounts);
    var best: usize = 0;
    var dev: []const u8 = "";
    var it = std.mem.splitScalar(u8, mounts, '\n');
    while (it.next()) |line|
    {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const d = f.next() orelse continue;
        const at = f.next() orelse continue;
        const under = std.mem.eql(u8, at, "/") or (std.mem.startsWith(u8, path, at) and (path.len == at.len or path[at.len] == '/'));
        if (under and at.len >= best and std.mem.startsWith(u8, d, "/dev/"))
        {
            best = at.len;
            dev = d["/dev/".len..];
        }
    }
    if (dev.len == 0 or std.mem.startsWith(u8, dev, "nvme"))
    {
        return false;
    }
    // A partition's queue is its disk's.
    for ([_][]const u8{ "", "/.." }) |up|
    {
        const p = std.fmt.allocPrint(a, "/sys/class/block/{s}{s}/queue/rotational", .{ dev, up }) catch return false;
        defer a.free(p);
        const text = readSmall(a, p) orelse continue;
        defer a.free(text);
        return text.len > 0 and text[0] == '1';
    }
    return false;
}

test "a node reports the free space of its models folder" {
    const t = tiers(std.testing.allocator, ".");
    try std.testing.expect(t.disk_free_mb > 0);
    try std.testing.expect(t.vram_free_mb <= t.vram_total_mb);
}
