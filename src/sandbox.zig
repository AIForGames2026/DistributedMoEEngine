//! Runs Python a model wrote (TASK-75), on the wasm3 interpreter in a process of its own.
//!
//! The program's whole world is this file: its files are in memory, its only output is a buffer, and
//! it has no network. `lockDown` also takes the process's own rights away, in case wasm3 has a bug.
//!
//!   run         the dashboard's side: starts the process below and waits for it
//!   childMain   `tfswarm sandbox-run REQUEST_FILE`
const std = @import("std");
const builtin = @import("builtin");
const is_windows = builtin.os.tag == .windows;
const mf = @import("model_file.zig");
const plat = @import("plat.zig");
const proc = @import("proc.zig");

const gpa = std.heap.c_allocator;

/// How long a program may run.
const run_seconds = 20;
const max_memory = 256 << 20;
/// What a program may keep in files it writes.
const max_files_bytes = 64 << 20;
const max_nodes = 1000;
const max_output = 32 << 10;

const end_mark = "\nsandbox-end: ";

/// How many programs are running, as only a few may at once.
var running: std.atomic.Value(u32) = .init(0);
var count: std.atomic.Value(u32) = .init(0);
const max_running = 2;

pub const busy_message = "Other programs are running in the sandbox. Try again in a moment.";
pub const failed_message = "The sandbox could not be started.";

/// Runs `request`, JSON as `Request`, and returns what the program printed.
pub fn run(a: std.mem.Allocator, request: []const u8, engine: []const u8, dir: []const u8) ![]const u8
{
    if (running.fetchAdd(1, .monotonic) >= max_running)
    {
        _ = running.fetchSub(1, .monotonic);
        return error.Busy;
    }
    defer _ = running.fetchSub(1, .monotonic);
    const n = count.fetchAdd(1, .monotonic);
    const ask = try std.fmt.allocPrintSentinel(a, "{s}/sandbox-{d}-{d}.json", .{ dir, plat.pid(), n }, 0);
    const log = try std.fmt.allocPrintSentinel(a, "{s}/sandbox-{d}-{d}.out", .{ dir, plat.pid(), n }, 0);
    try plat.writeFile(ask, request);
    defer plat.deleteFile(ask);
    defer plat.deleteFile(log);
    // On Windows the process can open no file, so it is given this one open.
    var child = try (if (is_windows) proc.Child.spawnConfined(gpa, &.{ engine, "sandbox-run", "-" }, ask, log) else proc.Child.spawn(gpa, &.{ engine, "sandbox-run", ask }, log));
    defer child.deinit(gpa);
    const start = proc.monoNs();
    while (child.alive())
    {
        // It stops itself, so this is only for one that hangs.
        if (proc.monoNs() - start > (run_seconds + 10) * std.time.ns_per_s)
        {
            child.stop(500);
            return "The program took too long and was stopped.";
        }
        proc.sleepMs(10);
    }
    const said = try proc.tail(a, log, 256 << 10);
    cleanText(said);
    const at = std.mem.lastIndexOf(u8, said, end_mark) orelse return "The sandbox failed while running the program.";
    const why = std.mem.trim(u8, said[at + end_mark.len ..], " \r\n");
    const out = std.mem.trimEnd(u8, said[0..at], " \r\n");
    if (why.len > 0)
    {
        return std.fmt.allocPrint(a, "{s}{s}({s})", .{ out, if (out.len > 0) "\n" else "", why });
    }
    return if (out.len > 0) out else "(The program printed nothing.)";
}

/// Replaces what is not UTF-8, such as a character cut short.
fn cleanText(s: []u8) void
{
    var i: usize = 0;
    while (i < s.len)
    {
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch 0;
        if (n > 0 and i + n <= s.len and std.unicode.utf8ValidateSlice(s[i..][0..n]))
        {
            i += n;
            continue;
        }
        s[i] = '?';
        i += 1;
    }
}

const Request = struct {
    code: []const u8,
    files: []const struct { name: []const u8, text: []const u8 } = &.{},
};

const done_flag = struct {
    var done: std.atomic.Value(bool) = .init(false);
    var why: []const u8 = "";
};

pub fn childMain(args: []const []const u8) !void
{
    if (args.len != 1)
    {
        std.debug.print("usage: tfswarm sandbox-run REQUEST_FILE\n", .{});
        std.process.exit(2);
    }
    const raw = if (is_windows) try readInput() else try mf.readWhole(gpa, args[0]);
    if (!is_windows)
    {
        plat.deleteFile(try gpa.dupeSentinel(u8, args[0], 0));
    }
    const req = try std.json.parseFromSliceLeaky(Request, gpa, raw, .{ .ignore_unknown_fields = true });
    try vfs.setUp(req);
    const wasm = try unpack();
    var warm: [8]u8 = undefined;
    plat.randomBytes(&warm);
    const t = try std.Thread.spawn(.{ .stack_size = 32 << 20 }, interpret, .{wasm});
    t.detach();
    const start = plat.monoNs();
    while (!done_flag.done.load(.acquire))
    {
        if (plat.monoNs() - start > run_seconds * std.time.ns_per_s)
        {
            done_flag.why = std.fmt.comptimePrint("stopped after {d} seconds", .{run_seconds});
            break;
        }
        plat.sleepMs(5);
    }
    const n = output.len.load(.acquire);
    std.debug.print("{s}{s}{s}{s}\n", .{ output.buf[0..n], if (output.lost) "\n(more output was not kept)" else "", end_mark, done_flag.why });
    std.process.exit(0);
}

/// Python itself, from the archive in this program; its library becomes a file.
fn unpack() ![]const u8
{
    const data = @embedFile("python.pack");
    var in: std.Io.Reader = .fixed(data[8..]);
    const all = try gpa.alloc(u8, std.mem.readInt(u32, data[4..8], .little));
    var z: std.compress.flate.Decompress = .init(&in, .zlib, try gpa.alloc(u8, std.compress.flate.max_window_len));
    try z.reader.readSliceAll(all);
    const wasm_len = std.mem.readInt(u32, data[0..4], .little);
    try vfs.add("lib/python314.zip", all[wasm_len..], true);
    return all[0..wasm_len];
}

/// Runs the program's code, then shows its last line's value, as an interactive session does.
const starter =
    \\import sys, _ast
    \\del sys.argv[1:]
    \\def _run():
    \\    with open("/main.py", encoding="utf-8") as f:
    \\        src = f.read()
    \\    import types
    \\    m = types.ModuleType("__main__")
    \\    m.__file__ = "main.py"
    \\    sys.modules["__main__"] = m
    \\    t = compile(src, "main.py", "exec", 0x400)
    \\    last = None
    \\    if t.body and isinstance(t.body[-1], _ast.Expr):
    \\        last = _ast.Expression(t.body.pop().value)
    \\    exec(compile(t, "main.py", "exec"), m.__dict__)
    \\    if last is not None:
    \\        v = eval(compile(last, "main.py", "eval"), m.__dict__)
    \\        if v is not None:
    \\            print(repr(v))
    \\try:
    \\    _run()
    \\except SystemExit:
    \\    raise
    \\except BaseException as e:
    \\    tb = e.__traceback__
    \\    while tb and tb.tb_frame.f_code.co_filename == "<string>":
    \\        tb = tb.tb_next
    \\    try:
    \\        import traceback
    \\        traceback.print_exception(type(e), e, tb)
    \\    except MemoryError:
    \\        print("MemoryError")
    \\    sys.exit(1)
;

const program_args = [_][:0]const u8{ "python", "-s", "-S", "-c", starter };
const program_env = [_][:0]const u8{ "PYTHONHOME=/", "PYTHONPATH=/lib/python314.zip", "PYTHONDONTWRITEBYTECODE=1", "PYTHONUNBUFFERED=1", "PYTHONUTF8=1", "NO_COLOR=1" };

fn interpret(wasm: []const u8) void
{
    done_flag.why = interpretAll(wasm) catch |err| switch (err)
    {
        error.NoLockDown => "the sandbox could not be closed off, so nothing was run",
    };
    done_flag.done.store(true, .release);
}

fn interpretAll(wasm: []const u8) error{NoLockDown}![]const u8
{
    lockDown() catch return error.NoLockDown;
    const env = m3.m3_NewEnvironment() orelse return "out of memory";
    const rt = m3.m3_NewRuntime(env, 8 << 20, null) orelse return "out of memory";
    if (text(m3.m3_SetResourceLimit(rt, m3.limit_memory, max_memory))) |why|
    {
        return why;
    }
    var module: ?*m3.Module = null;
    if (text(m3.m3_ParseModule(env, &module, wasm.ptr, @intCast(wasm.len))) orelse text(m3.m3_LoadModule(rt, module.?))) |why|
    {
        return why;
    }
    inline for (calls) |entry|
    {
        // Python does not import every one of these.
        _ = m3.m3_LinkRawFunction(module.?, "wasi_snapshot_preview1", entry[0], entry[1], Raw(entry[1], entry[2]).call);
    }
    var start: ?*m3.Function = null;
    if (text(m3.m3_FindFunction(&start, rt, "_start"))) |why|
    {
        return why;
    }
    const result = m3.m3_Call(start.?, 0, null);
    if (exit_code) |code|
    {
        return if (code == 0) "" else "the program failed";
    }
    const why = text(result) orelse return "";
    return if (std.mem.indexOf(u8, why, "memory limit") != null) "the program used too much memory" else why;
}

fn text(result: ?[*:0]const u8) ?[]const u8
{
    return if (result) |r| std.mem.span(r) else null;
}

const m3 = struct {
    const Environment = opaque {};
    const Runtime = opaque {};
    const Module = opaque {};
    const Function = opaque {};
    const RawCall = *const fn (?*Runtime, ?*anyopaque, [*]u64, ?*anyopaque) callconv(.c) ?*const anyopaque;
    const limit_memory = 0;

    extern fn m3_NewEnvironment() ?*Environment;
    extern fn m3_NewRuntime(env: *Environment, stack: u32, user: ?*anyopaque) ?*Runtime;
    extern fn m3_SetResourceLimit(rt: *Runtime, limit: c_uint, value: u64) ?[*:0]const u8;
    extern fn m3_ParseModule(env: *Environment, out: *?*Module, bytes: [*]const u8, len: u32) ?[*:0]const u8;
    extern fn m3_LoadModule(rt: *Runtime, module: *Module) ?[*:0]const u8;
    extern fn m3_LinkRawFunction(module: *Module, space: [*:0]const u8, name: [*:0]const u8, signature: [*:0]const u8, f: RawCall) ?[*:0]const u8;
    extern fn m3_FindFunction(out: *?*Function, rt: *Runtime, name: [*:0]const u8) ?[*:0]const u8;
    extern fn m3_Call(f: *Function, argc: u32, argv: ?*const ?*const anyopaque) ?[*:0]const u8;
    extern fn m3_GetMemorySizeAt(memory: ?*const anyopaque) usize;
    extern const m3Err_trapExit: ?[*:0]const u8;
    extern const m3Err_trapOutOfBoundsMemoryAccess: ?[*:0]const u8;
};

const output = struct {
    var buf: [max_output]u8 = undefined;
    var len: std.atomic.Value(usize) = .init(0);
    var lost = false;

    fn write(bytes: []const u8) void
    {
        const at = len.load(.monotonic);
        const n = @min(bytes.len, buf.len - at);
        @memcpy(buf[at..][0..n], bytes[0..n]);
        len.store(at + n, .release);
        lost = lost or n < bytes.len;
    }
};

var exit_code: ?u32 = null;

/// WASI's error numbers.
const Errno = enum(u32) {
    ok = 0,
    access = 2,
    bad_fd = 8,
    exists = 20,
    invalid = 28,
    is_dir = 31,
    too_many = 41,
    none = 44,
    no_space = 51,
    no_call = 52,
    not_dir = 54,
    not_empty = 55,
    not_socket = 57,
    seek_pipe = 70,
};

const Fault = error{Fault};

/// The program's memory, each access checked.
const Memory = struct {
    bytes: []u8,

    fn slice(self: Memory, at: u64, len: u64) Fault![]u8
    {
        if (at > self.bytes.len or len > self.bytes.len - at)
        {
            return error.Fault;
        }
        return self.bytes[@intCast(at)..][0..@intCast(len)];
    }

    fn put(self: Memory, comptime T: type, at: u64, v: T) Fault!void
    {
        std.mem.writeInt(T, (try self.slice(at, @sizeOf(T)))[0..@sizeOf(T)], v, .little);
    }

    fn get(self: Memory, comptime T: type, at: u64) Fault!T
    {
        return std.mem.readInt(T, (try self.slice(at, @sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    /// The buffer at index `i` of a list of them.
    fn vector(self: Memory, list: u64, i: u64) Fault![]u8
    {
        return self.slice(try self.get(u32, list + i * 8), try self.get(u32, list + i * 8 + 4));
    }
};

const Args = [9]u64;
const Handler = fn (Memory, Args) Fault!Errno;

/// A handler as wasm3 calls it.
fn Raw(comptime signature: []const u8, comptime handler: Handler) type
{
    return struct {
        fn call(_: ?*m3.Runtime, _: ?*anyopaque, sp: [*]u64, mem: ?*anyopaque) callconv(.c) ?*const anyopaque
        {
            @setRuntimeSafety(true);
            const size = if (mem == null) 0 else m3.m3_GetMemorySizeAt(mem);
            const memory: Memory = .{ .bytes = if (size == 0) &.{} else @as([*]u8, @ptrCast(mem.?))[0..size] };
            var args: Args = @splat(0);
            const first: usize = if (signature[0] == 'v') 0 else 1;
            for (signature[2 .. signature.len - 1], 0..) |kind, i|
            {
                args[i] = if (kind == 'i') @as(u32, @truncate(sp[first + i])) else sp[first + i];
            }
            const result = handler(memory, args) catch return @ptrCast(m3.m3Err_trapOutOfBoundsMemoryAccess);
            if (exit_code != null)
            {
                return @ptrCast(m3.m3Err_trapExit);
            }
            if (first == 1)
            {
                sp[0] = @intFromEnum(result);
            }
            return null;
        }
    };
}

const calls = .{
    .{ "args_get", "i(ii)", listGet(&program_args) },
    .{ "args_sizes_get", "i(ii)", listSizes(&program_args) },
    .{ "environ_get", "i(ii)", listGet(&program_env) },
    .{ "environ_sizes_get", "i(ii)", listSizes(&program_env) },
    .{ "clock_res_get", "i(ii)", clockRes },
    .{ "clock_time_get", "i(iIi)", clockTime },
    .{ "fd_advise", "i(iIIi)", nothing },
    .{ "fd_close", "i(i)", fdClose },
    .{ "fd_datasync", "i(i)", nothing },
    .{ "fd_fdstat_get", "i(ii)", fdStat },
    .{ "fd_fdstat_set_flags", "i(ii)", nothing },
    .{ "fd_filestat_get", "i(ii)", fdFileStat },
    .{ "fd_filestat_set_size", "i(iI)", fdSetSize },
    .{ "fd_filestat_set_times", "i(iIIi)", nothing },
    .{ "fd_pread", "i(iiiIi)", fdPread },
    .{ "fd_prestat_get", "i(ii)", fdPrestat },
    .{ "fd_prestat_dir_name", "i(iii)", fdPrestatName },
    .{ "fd_pwrite", "i(iiiIi)", fdPwrite },
    .{ "fd_read", "i(iiii)", fdRead },
    .{ "fd_readdir", "i(iiiIi)", fdReaddir },
    .{ "fd_seek", "i(iIii)", fdSeek },
    .{ "fd_sync", "i(i)", nothing },
    .{ "fd_tell", "i(ii)", fdTell },
    .{ "fd_write", "i(iiii)", fdWrite },
    .{ "path_create_directory", "i(iii)", pathMakeDir },
    .{ "path_filestat_get", "i(iiiii)", pathStat },
    .{ "path_filestat_set_times", "i(iiiiIIi)", nothing },
    .{ "path_link", "i(iiiiiii)", refused },
    .{ "path_open", "i(iiiiiIIii)", pathOpen },
    .{ "path_readlink", "i(iiiiii)", noLink },
    .{ "path_remove_directory", "i(iii)", pathRemoveDir },
    .{ "path_rename", "i(iiiiii)", pathRename },
    .{ "path_symlink", "i(iiiii)", refused },
    .{ "path_unlink_file", "i(iii)", pathUnlink },
    .{ "poll_oneoff", "i(iiii)", poll },
    .{ "proc_exit", "v(i)", procExit },
    .{ "sched_yield", "i()", nothing },
    .{ "random_get", "i(ii)", random },
    .{ "sock_accept", "i(iii)", noSocket },
    .{ "sock_recv", "i(iiiiii)", noSocket },
    .{ "sock_send", "i(iiiii)", noSocket },
    .{ "sock_shutdown", "i(ii)", noSocket },
};

fn nothing(_: Memory, _: Args) Fault!Errno
{
    return .ok;
}

fn refused(_: Memory, _: Args) Fault!Errno
{
    return .no_call;
}

fn noLink(_: Memory, _: Args) Fault!Errno
{
    return .invalid;
}

fn noSocket(_: Memory, _: Args) Fault!Errno
{
    return .not_socket;
}

fn listGet(comptime list: []const [:0]const u8) Handler
{
    return struct {
        fn get(m: Memory, args: Args) Fault!Errno
        {
            var at: u32 = @truncate(args[1]);
            for (list, 0..) |s, i|
            {
                try m.put(u32, args[0] + i * 4, at);
                @memcpy(try m.slice(at, s.len + 1), s[0 .. s.len + 1]);
                at += @intCast(s.len + 1);
            }
            return .ok;
        }
    }.get;
}

fn listSizes(comptime list: []const [:0]const u8) Handler
{
    return struct {
        fn sizes(m: Memory, args: Args) Fault!Errno
        {
            var total: u32 = 0;
            for (list) |s|
            {
                total += @intCast(s.len + 1);
            }
            try m.put(u32, args[0], list.len);
            try m.put(u32, args[1], total);
            return .ok;
        }
    }.sizes;
}

fn clockRes(m: Memory, args: Args) Fault!Errno
{
    try m.put(u64, args[1], 1000);
    return .ok;
}

fn clockTime(m: Memory, args: Args) Fault!Errno
{
    try m.put(u64, args[2], if (args[0] == 0) plat.unixMs() * std.time.ns_per_ms else plat.monoNs());
    return .ok;
}

fn random(m: Memory, args: Args) Fault!Errno
{
    plat.randomBytes(try m.slice(args[0], args[1]));
    return .ok;
}

fn procExit(_: Memory, args: Args) Fault!Errno
{
    exit_code = @truncate(args[0]);
    return .ok;
}

/// Waits for the shortest of the timers asked for; everything else is ready at once.
fn poll(m: Memory, args: Args) Fault!Errno
{
    const n = args[2];
    if (n == 0 or n > 64)
    {
        return .invalid;
    }
    var wait: ?u64 = null;
    for (0..n) |i|
    {
        const s = args[0] + i * 48;
        if (try m.get(u8, s + 8) != 0)
        {
            wait = 0;
            continue;
        }
        var ns = try m.get(u64, s + 24);
        if (try m.get(u16, s + 40) & 1 != 0)
        {
            ns -|= if (try m.get(u32, s + 16) == 0) plat.unixMs() * std.time.ns_per_ms else plat.monoNs();
        }
        wait = @min(wait orelse ns, ns);
    }
    plat.sleepMs(@intCast(@min((run_seconds + 1) * 1000, (wait orelse 0) / std.time.ns_per_ms)));
    var events: u32 = 0;
    for (0..n) |i|
    {
        const s = args[0] + i * 48;
        const kind = try m.get(u8, s + 8);
        if (kind == 0 and wait.? == 0 and n > 1)
        {
            continue;
        }
        const e = try m.slice(args[1] + events * 32, 32);
        @memset(e, 0);
        std.mem.writeInt(u64, e[0..8], try m.get(u64, s), .little);
        e[10] = kind;
        events += 1;
    }
    try m.put(u32, args[3], events);
    return .ok;
}

const Node = struct {
    /// Without a leading slash; empty for the top folder.
    path: []const u8,
    dir: bool,
    /// Its inode number to the program.
    number: u64,
    /// Python's own library, which it cannot change.
    fixed: bool = false,
    data: std.ArrayList(u8) = .empty,
};

const Handle = struct { node: *Node, at: u64 = 0, append: bool = false };

/// The program's files. All are in memory.
const vfs = struct {
    var arena: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    var nodes: std.ArrayList(*Node) = .empty;
    /// Numbered from 3, where 3 is the top folder.
    var open: [64]?Handle = @splat(null);
    var used: usize = 0;
    var next_number: u64 = 1;

    fn setUp(req: Request) !void
    {
        for ([_][]const u8{ "", "lib", "lib/python3.14", "lib/python3.14/lib-dynload", "tmp" }) |p|
        {
            _ = try create(p, true);
        }
        try add("main.py", req.code, false);
        for (req.files) |f|
        {
            var name: [128]u8 = undefined;
            const n = cleanName(f.name, &name);
            if (n.len > 0 and find(n) == null)
            {
                try add(try arena.allocator().dupe(u8, n), f.text, false);
            }
        }
        open[0] = .{ .node = nodes.items[0] };
    }

    fn create(path: []const u8, dir: bool) !*Node
    {
        const n = try arena.allocator().create(Node);
        n.* = .{ .path = path, .dir = dir, .number = next_number };
        next_number += 1;
        try nodes.append(arena.allocator(), n);
        return n;
    }

    fn add(path: []const u8, bytes: []const u8, fixed: bool) !void
    {
        const n = try create(path, false);
        n.fixed = fixed;
        try n.data.appendSlice(gpa, bytes);
    }

    fn find(path: []const u8) ?*Node
    {
        for (nodes.items) |n|
        {
            if (std.mem.eql(u8, n.path, path))
            {
                return n;
            }
        }
        return null;
    }

    fn handle(fd: u64) ?*Handle
    {
        if (fd < 3 or fd - 3 >= open.len)
        {
            return null;
        }
        return if (open[@intCast(fd - 3)]) |*h| h else null;
    }

    /// Makes a file at least `len` bytes, if there is room.
    fn grow(n: *Node, len: u64) bool
    {
        if (len <= n.data.items.len)
        {
            return true;
        }
        if (len > max_files_bytes)
        {
            return false;
        }
        const more: usize = @intCast(len - n.data.items.len);
        if (used + more > max_files_bytes)
        {
            return false;
        }
        n.data.appendNTimes(gpa, 0, more) catch return false;
        used += more;
        return true;
    }

    fn cut(n: *Node, len: u64) void
    {
        used -|= n.data.items.len - @as(usize, @intCast(len));
        n.data.shrinkRetainingCapacity(@intCast(len));
    }
};

/// An attached file's name as the program sees it.
fn cleanName(name: []const u8, buf: []u8) []const u8
{
    var n: usize = 0;
    for (name) |ch|
    {
        if (n == buf.len)
        {
            break;
        }
        buf[n] = if (ch == '/' or ch == '\\' or ch < 32) '_' else ch;
        n += 1;
    }
    const out = buf[0..n];
    return if (std.mem.eql(u8, out, ".") or std.mem.eql(u8, out, "..")) "" else out;
}

/// `path` from the folder `base`, with its dots resolved, or null if it leads out of the top folder.
fn resolve(base: []const u8, path: []const u8, buf: *[512]u8) ?[]const u8
{
    var len: usize = 0;
    for ([_][]const u8{ if (std.mem.startsWith(u8, path, "/")) "" else base, path }) |part|
    {
        var it = std.mem.tokenizeScalar(u8, part, '/');
        while (it.next()) |p|
        {
            if (std.mem.eql(u8, p, "."))
            {
                continue;
            }
            if (std.mem.eql(u8, p, ".."))
            {
                if (len == 0)
                {
                    return null;
                }
                len = std.mem.lastIndexOfScalar(u8, buf[0..len], '/') orelse 0;
                continue;
            }
            const slash: usize = @intFromBool(len > 0);
            if (len + slash + p.len > buf.len)
            {
                return null;
            }
            if (slash == 1)
            {
                buf[len] = '/';
            }
            @memcpy(buf[len + slash ..][0..p.len], p);
            len += slash + p.len;
        }
    }
    return buf[0..len];
}

/// The full path a call names by a folder and a path from it.
fn pathArg(m: Memory, fd: u64, at: u64, len: u64, buf: *[512]u8) Fault!?[]const u8
{
    const h = vfs.handle(fd) orelse return null;
    return resolve(h.node.path, try m.slice(at, len), buf);
}

/// The folder a new path would go in.
fn parentOf(path: []const u8) ?*Node
{
    const n = vfs.find(path[0 .. std.mem.lastIndexOfScalar(u8, path, '/') orelse 0]) orelse return null;
    return if (n.dir and path.len > 0) n else null;
}

fn fdClose(_: Memory, args: Args) Fault!Errno
{
    if (args[0] < 3)
    {
        return .ok;
    }
    if (vfs.handle(args[0]) == null)
    {
        return .bad_fd;
    }
    vfs.open[@intCast(args[0] - 3)] = null;
    return .ok;
}

fn fileType(n: *const Node) u8
{
    return if (n.dir) 3 else 4;
}

fn fdStat(m: Memory, args: Args) Fault!Errno
{
    const s = try m.slice(args[1], 24);
    @memset(s, 0);
    if (args[0] >= 3)
    {
        const h = vfs.handle(args[0]) orelse return .bad_fd;
        s[0] = fileType(h.node);
        s[2] = @intFromBool(h.append);
    }
    @memset(s[8..24], 0xff);
    return .ok;
}

fn putStat(m: Memory, at: u64, n: ?*const Node) Fault!Errno
{
    const s = try m.slice(at, 64);
    @memset(s, 0);
    s[24] = 1;
    if (n) |node|
    {
        std.mem.writeInt(u64, s[8..16], node.number, .little);
        s[16] = fileType(node);
        std.mem.writeInt(u64, s[32..40], node.data.items.len, .little);
    }
    return .ok;
}

fn fdFileStat(m: Memory, args: Args) Fault!Errno
{
    if (args[0] < 3)
    {
        return putStat(m, args[1], null);
    }
    const h = vfs.handle(args[0]) orelse return .bad_fd;
    return putStat(m, args[1], h.node);
}

fn pathStat(m: Memory, args: Args) Fault!Errno
{
    var buf: [512]u8 = undefined;
    const path = try pathArg(m, args[0], args[2], args[3], &buf) orelse return .none;
    return putStat(m, args[4], vfs.find(path) orelse return .none);
}

fn fdPrestat(m: Memory, args: Args) Fault!Errno
{
    if (args[0] != 3)
    {
        return .bad_fd;
    }
    try m.put(u32, args[1], 0);
    try m.put(u32, args[1] + 4, 1);
    return .ok;
}

fn fdPrestatName(m: Memory, args: Args) Fault!Errno
{
    if (args[0] != 3 or args[2] < 1)
    {
        return .bad_fd;
    }
    try m.put(u8, args[1], '/');
    return .ok;
}

fn writable(h: *Handle) Errno
{
    return if (h.node.dir) .is_dir else if (h.node.fixed) .access else .ok;
}

fn fdSetSize(_: Memory, args: Args) Fault!Errno
{
    const h = vfs.handle(args[0]) orelse return .bad_fd;
    if (writable(h) != .ok)
    {
        return writable(h);
    }
    if (args[1] < h.node.data.items.len)
    {
        vfs.cut(h.node, args[1]);
        return .ok;
    }
    return if (vfs.grow(h.node, args[1])) .ok else .no_space;
}

fn readAt(m: Memory, n: *Node, list: u64, buffers: u64, start: u64) Fault!u32
{
    var at = start;
    for (0..buffers) |i|
    {
        const to = try m.vector(list, i);
        const from = n.data.items[@intCast(@min(at, n.data.items.len))..];
        const len = @min(to.len, from.len);
        @memcpy(to[0..len], from[0..len]);
        at += len;
        if (len < to.len)
        {
            break;
        }
    }
    return @truncate(at - start);
}

fn fdRead(m: Memory, args: Args) Fault!Errno
{
    var got: u32 = 0;
    if (args[0] >= 3)
    {
        const h = vfs.handle(args[0]) orelse return .bad_fd;
        if (h.node.dir)
        {
            return .is_dir;
        }
        got = try readAt(m, h.node, args[1], args[2], h.at);
        h.at += got;
    }
    try m.put(u32, args[3], got);
    return .ok;
}

fn fdPread(m: Memory, args: Args) Fault!Errno
{
    const h = vfs.handle(args[0]) orelse return .bad_fd;
    if (h.node.dir)
    {
        return .is_dir;
    }
    try m.put(u32, args[4], try readAt(m, h.node, args[1], args[2], args[3]));
    return .ok;
}

/// How many bytes it wrote, or null if there is no room.
fn writeAt(m: Memory, n: *Node, list: u64, buffers: u64, start: u64) Fault!?u32
{
    var at = start;
    for (0..buffers) |i|
    {
        const from = try m.vector(list, i);
        if (!vfs.grow(n, at +| from.len))
        {
            return null;
        }
        @memcpy(n.data.items[@intCast(at)..][0..from.len], from);
        at += from.len;
    }
    return @truncate(at - start);
}

fn fdWrite(m: Memory, args: Args) Fault!Errno
{
    var wrote: u32 = 0;
    if (args[0] == 1 or args[0] == 2)
    {
        for (0..args[2]) |i|
        {
            const from = try m.vector(args[1], i);
            output.write(from);
            wrote +%= @truncate(from.len);
        }
    }
    else
    {
        const h = vfs.handle(args[0]) orelse return .bad_fd;
        if (writable(h) != .ok)
        {
            return writable(h);
        }
        if (h.append)
        {
            h.at = h.node.data.items.len;
        }
        wrote = try writeAt(m, h.node, args[1], args[2], h.at) orelse return .no_space;
        h.at += wrote;
    }
    try m.put(u32, args[3], wrote);
    return .ok;
}

fn fdPwrite(m: Memory, args: Args) Fault!Errno
{
    const h = vfs.handle(args[0]) orelse return .bad_fd;
    if (writable(h) != .ok)
    {
        return writable(h);
    }
    try m.put(u32, args[4], try writeAt(m, h.node, args[1], args[2], args[3]) orelse return .no_space);
    return .ok;
}

fn fdSeek(m: Memory, args: Args) Fault!Errno
{
    const h = vfs.handle(args[0]) orelse return if (args[0] < 3) .seek_pipe else .bad_fd;
    const from: i64 = switch (args[2])
    {
        0 => 0,
        1 => @intCast(h.at),
        2 => @intCast(h.node.data.items.len),
        else => return .invalid,
    };
    const to = from +| @as(i64, @bitCast(args[1]));
    if (to < 0)
    {
        return .invalid;
    }
    h.at = @intCast(@min(to, 1 << 40));
    try m.put(u64, args[3], h.at);
    return .ok;
}

fn fdTell(m: Memory, args: Args) Fault!Errno
{
    const h = vfs.handle(args[0]) orelse return if (args[0] < 3) .seek_pipe else .bad_fd;
    try m.put(u64, args[1], h.at);
    return .ok;
}

/// The name of `n` if it is right inside `dir`.
fn childName(dir: []const u8, n: *const Node) ?[]const u8
{
    if (n.path.len == 0)
    {
        return null;
    }
    const slash = std.mem.lastIndexOfScalar(u8, n.path, '/');
    const in = n.path[0 .. slash orelse 0];
    return if (std.mem.eql(u8, in, dir)) n.path[if (slash) |s| s + 1 else 0..] else null;
}

fn fdReaddir(m: Memory, args: Args) Fault!Errno
{
    const h = vfs.handle(args[0]) orelse return .bad_fd;
    if (!h.node.dir)
    {
        return .not_dir;
    }
    const out = try m.slice(args[1], args[2]);
    var len: usize = 0;
    var i = args[3];
    while (i < vfs.nodes.items.len and len < out.len) : (i += 1)
    {
        const n = vfs.nodes.items[@intCast(i)];
        const name = childName(h.node.path, n) orelse continue;
        var head: [24]u8 = @splat(0);
        std.mem.writeInt(u64, head[0..8], i + 1, .little);
        std.mem.writeInt(u64, head[8..16], n.number, .little);
        std.mem.writeInt(u32, head[16..20], @intCast(name.len), .little);
        head[20] = fileType(n);
        for ([_][]const u8{ &head, name }) |part|
        {
            const k = @min(part.len, out.len - len);
            @memcpy(out[len..][0..k], part[0..k]);
            len += k;
        }
    }
    try m.put(u32, args[4], @intCast(len));
    return .ok;
}

fn pathOpen(m: Memory, args: Args) Fault!Errno
{
    const make = args[4] & 1 != 0;
    const want_dir = args[4] & 2 != 0;
    const only_new = args[4] & 4 != 0;
    const empty = args[4] & 8 != 0;
    var buf: [512]u8 = undefined;
    const path = try pathArg(m, args[0], args[2], args[3], &buf) orelse return .none;
    const slot = for (&vfs.open, 0..) |*o, i|
    {
        if (o.* == null)
        {
            break i;
        }
    }
    else return .too_many;
    const n = if (vfs.find(path)) |n| blk: {
        if (make and only_new)
        {
            return .exists;
        }
        if (want_dir and !n.dir)
        {
            return .not_dir;
        }
        if (empty)
        {
            if (n.dir or n.fixed)
            {
                return if (n.dir) .is_dir else .access;
            }
            vfs.cut(n, 0);
        }
        break :blk n;
    } else blk: {
        if (!make)
        {
            return .none;
        }
        break :blk makeNode(path, false) orelse return .none;
    };
    vfs.open[slot] = .{ .node = n, .append = args[7] & 1 != 0 };
    try m.put(u32, args[8], @intCast(slot + 3));
    return .ok;
}

fn makeNode(path: []const u8, dir: bool) ?*Node
{
    if (parentOf(path) == null or vfs.nodes.items.len >= max_nodes)
    {
        return null;
    }
    return vfs.create(vfs.arena.allocator().dupe(u8, path) catch return null, dir) catch null;
}

fn pathMakeDir(m: Memory, args: Args) Fault!Errno
{
    var buf: [512]u8 = undefined;
    const path = try pathArg(m, args[0], args[1], args[2], &buf) orelse return .none;
    if (vfs.find(path) != null)
    {
        return .exists;
    }
    return if (makeNode(path, true) != null) .ok else .none;
}

fn remove(m: Memory, args: Args, dir: bool) Fault!Errno
{
    var buf: [512]u8 = undefined;
    const path = try pathArg(m, args[0], args[1], args[2], &buf) orelse return .none;
    const n = vfs.find(path) orelse return .none;
    if (n.dir != dir)
    {
        return if (n.dir) .is_dir else .not_dir;
    }
    if (n.fixed or path.len == 0)
    {
        return .access;
    }
    for (vfs.nodes.items) |o|
    {
        if (dir and childName(path, o) != null)
        {
            return .not_empty;
        }
    }
    for (vfs.nodes.items, 0..) |o, i|
    {
        if (o == n)
        {
            _ = vfs.nodes.orderedRemove(i);
            break;
        }
    }
    // What it held stays counted, as it may still be open.
    return .ok;
}

fn pathUnlink(m: Memory, args: Args) Fault!Errno
{
    return remove(m, args, false);
}

fn pathRemoveDir(m: Memory, args: Args) Fault!Errno
{
    return remove(m, args, true);
}

fn pathRename(m: Memory, args: Args) Fault!Errno
{
    var buf: [512]u8 = undefined;
    var buf2: [512]u8 = undefined;
    const from = try pathArg(m, args[0], args[1], args[2], &buf) orelse return .none;
    const to = try pathArg(m, args[3], args[4], args[5], &buf2) orelse return .none;
    const n = vfs.find(from) orelse return .none;
    // Folders stay where they are, since the paths inside them would have to change.
    if (n.dir or n.fixed or parentOf(to) == null)
    {
        return .access;
    }
    if (std.mem.eql(u8, from, to))
    {
        return .ok;
    }
    if (vfs.find(to)) |old|
    {
        if (old.dir or old.fixed)
        {
            return .access;
        }
        old.path = "\x00";
    }
    n.path = vfs.arena.allocator().dupe(u8, to) catch return .no_space;
    return .ok;
}

/// Gives up what this process could do beyond computing: opening files, the network, other programs.
fn lockDown() !void
{
    return if (is_windows) lockDownWindows() else lockDownLinux();
}

const Filter = extern struct { code: u16, jt: u8 = 0, jf: u8 = 0, k: u32 };

fn lockDownLinux() !void
{
    const linux = std.os.linux;
    const arch: u32 = switch (builtin.cpu.arch)
    {
        .x86_64 => 0xC000003E,
        .aarch64 => 0xC00000B7,
        else => return error.NoLockDown,
    };
    const allowed = [_]linux.SYS{ .write, .writev, .mmap, .munmap, .mremap, .mprotect, .brk, .madvise, .futex, .clock_gettime, .clock_nanosleep, .nanosleep, .exit, .exit_group, .rt_sigreturn, .rt_sigprocmask, .getrandom, .sched_yield };
    const load = 0x20;
    const equals = 0x15;
    const ret = 0x06;
    const deny: u32 = 0x00050000 | 1;
    const allow: u32 = 0x7fff0000;
    var prog: [4 + allowed.len * 2 + 1]Filter = undefined;
    prog[0] = .{ .code = load, .k = 4 };
    prog[1] = .{ .code = equals, .jt = 1, .jf = 0, .k = arch };
    prog[2] = .{ .code = ret, .k = deny };
    prog[3] = .{ .code = load, .k = 0 };
    for (allowed, 0..) |s, i|
    {
        prog[4 + i * 2] = .{ .code = equals, .jt = 0, .jf = 1, .k = @intCast(@intFromEnum(s)) };
        prog[5 + i * 2] = .{ .code = ret, .k = allow };
    }
    prog[prog.len - 1] = .{ .code = ret, .k = deny };
    const Program = extern struct { len: u16, filter: [*]const Filter };
    const whole: Program = .{ .len = prog.len, .filter = &prog };
    if (std.c.prctl(38, @as(c_ulong, 1), @as(c_ulong, 0), @as(c_ulong, 0), @as(c_ulong, 0)) != 0)
    {
        return error.NoLockDown;
    }
    // Mode 1 sets a filter, and flag 1 puts every thread under it.
    if (linux.seccomp(1, 1, &whole) != 0)
    {
        return error.NoLockDown;
    }
}

const win = struct {
    const HANDLE = *anyopaque;
    const Limits = extern struct {
        process_time: i64 = 0,
        job_time: i64 = 0,
        flags: u32,
        min_set: usize = 0,
        max_set: usize = 0,
        processes: u32,
        affinity: usize = 0,
        priority: u32 = 0,
        scheduling: u32 = 0,
        io: [6]u64 = @splat(0),
        process_memory: usize,
        job_memory: usize = 0,
        peak_process: usize = 0,
        peak_job: usize = 0,
    };
    const Label = extern struct { sid: *anyopaque, attributes: u32 };

    extern "kernel32" fn CreateJobObjectW(attrs: ?*anyopaque, name: ?[*:0]const u16) callconv(.winapi) ?HANDLE;
    extern "kernel32" fn SetInformationJobObject(job: HANDLE, class: c_int, info: *const anyopaque, len: u32) callconv(.winapi) i32;
    extern "kernel32" fn AssignProcessToJobObject(job: HANDLE, process: HANDLE) callconv(.winapi) i32;
    extern "kernel32" fn GetCurrentProcess() callconv(.winapi) HANDLE;
    extern "kernel32" fn SetProcessMitigationPolicy(policy: c_int, buf: *const anyopaque, len: usize) callconv(.winapi) i32;
    extern "advapi32" fn OpenProcessToken(process: HANDLE, access: u32, out: *?HANDLE) callconv(.winapi) i32;
    extern "advapi32" fn ConvertStringSidToSidW(s: [*:0]const u16, out: *?*anyopaque) callconv(.winapi) i32;
    extern "advapi32" fn GetTokenInformation(token: HANDLE, class: c_int, out: *anyopaque, len: u32, need: *u32) callconv(.winapi) i32;
    extern "kernel32" fn CloseHandle(h: HANDLE) callconv(.winapi) i32;
    extern "kernel32" fn GetStdHandle(which: u32) callconv(.winapi) ?HANDLE;
    extern "kernel32" fn ReadFile(h: HANDLE, buf: [*]u8, len: u32, got: *u32, overlapped: ?*anyopaque) callconv(.winapi) i32;
    extern "advapi32" fn SetTokenInformation(token: HANDLE, class: c_int, info: *const anyopaque, len: u32) callconv(.winapi) i32;
};

fn readInput() ![]const u8
{
    const in = win.GetStdHandle(0xFFFF_FFF6) orelse return error.NoInput;
    var out: std.ArrayList(u8) = .empty;
    while (true)
    {
        try out.ensureUnusedCapacity(gpa, 256 << 10);
        const room = out.unusedCapacitySlice();
        var got: u32 = 0;
        if (win.ReadFile(in, room.ptr, @intCast(@min(room.len, 1 << 20)), &got, null) == 0 or got == 0)
        {
            return out.items;
        }
        out.items.len += got;
    }
}

fn lockDownWindows() !void
{
    const self = win.GetCurrentProcess();
    const job = win.CreateJobObjectW(null, null) orelse return error.NoLockDown;
    // No other programs, and a limit on memory.
    const limits: win.Limits = .{ .flags = 0x8 | 0x100, .processes = 1, .process_memory = max_memory * 2 + (256 << 20) };
    if (win.SetInformationJobObject(job, 9, &limits, @sizeOf(win.Limits)) == 0 or win.AssignProcessToJobObject(job, self) == 0)
    {
        return error.NoLockDown;
    }
    // No new machine code; wasm3 makes none.
    const no_code: u32 = 1;
    if (win.SetProcessMitigationPolicy(2, &no_code, 4) == 0)
    {
        return error.NoLockDown;
    }
    // The lowest integrity level, which can change nothing of the user's.
    var token: ?win.HANDLE = null;
    var sid: ?*anyopaque = null;
    if (win.OpenProcessToken(self, 0x80 | 0x8, &token) == 0 or win.ConvertStringSidToSidW(std.unicode.utf8ToUtf16LeStringLiteral("S-1-16-0"), &sid) == 0)
    {
        return error.NoLockDown;
    }
    const label: win.Label = .{ .sid = sid.?, .attributes = 0x20 };
    if (win.SetTokenInformation(token.?, 25, &label, @sizeOf(win.Label)) == 0)
    {
        return error.NoLockDown;
    }
    // The app container it was started in is what keeps it from files and the network.
    var contained: u32 = 0;
    var len: u32 = 0;
    if (win.GetTokenInformation(token.?, 29, &contained, 4, &len) == 0 or contained == 0)
    {
        return error.NoLockDown;
    }
    _ = win.CloseHandle(token.?);
}

test "a sandbox's output becomes valid text"
{
    var s = "a\xff\xc3\xa9\xe2\x82".*;
    cleanText(&s);
    try std.testing.expectEqualStrings("a?\xc3\xa9??", &s);
}

test "sandbox paths stay inside"
{
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings("a/c", resolve("a", "./b/../c", &buf).?);
    try std.testing.expectEqualStrings("x", resolve("a", "/x", &buf).?);
    try std.testing.expectEqualStrings("", resolve("a", "..", &buf).?);
    try std.testing.expectEqual(null, resolve("a", "../..", &buf));
    var name: [128]u8 = undefined;
    try std.testing.expectEqualStrings(".._x_y", cleanName("../x\\y", &name));
    try std.testing.expectEqualStrings("", cleanName("..", &name));
}

test "a sandbox's memory is bounds checked"
{
    var bytes: [8]u8 = @splat(0);
    const m: Memory = .{ .bytes = &bytes };
    try m.put(u32, 4, 7);
    try std.testing.expectEqual(@as(u32, 7), try m.get(u32, 4));
    try std.testing.expectError(error.Fault, m.put(u32, 5, 7));
    try std.testing.expectError(error.Fault, m.slice(std.math.maxInt(u64), 2));
    try std.testing.expectError(error.Fault, m.slice(2, std.math.maxInt(u64)));
}
