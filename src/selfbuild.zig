//! This program's own build, so the operator can send its build to nodes: what it
//! is (version, platform, engine, SHA-256), putting a new one in place of the
//! running file, and starting again on it.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const plat = @import("plat.zig");
const proc = @import("proc.zig");
const is_windows = builtin.os.tag == .windows;

/// The largest build a node takes.
pub const max_bytes: usize = 1 << 30;

/// Set by the tray launcher and the service, which start the program again when it exits with `restart_code`.
pub const supervised_env = "TFSWARM_SUPERVISED";

pub const os = @tagName(builtin.os.tag);
pub const arch = @tagName(builtin.cpu.arch);
pub const version = build_options.engine_build;
pub const gpu = build_options.gpu;

var path_buf: [4096]u8 = undefined;
var path: []const u8 = "";
var sha_hex: [64]u8 = @splat('0');
var known = false;

/// Hashes this program's file once, at start.
pub fn init(a: std.mem.Allocator) void
{
    path = plat.selfExe("/proc/self/exe", &path_buf) orelse return;
    const bytes = proc.readUpTo(a, path, max_bytes) orelse return;
    defer a.free(bytes);
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &sum, .{});
    sha_hex = std.fmt.bytesToHex(sum, .lower);
    known = true;
}

pub fn exePath() []const u8
{
    return path;
}

pub fn sha256() ?[]const u8
{
    return if (known) &sha_hex else null;
}

/// `"build":{...}` for a report or the dashboard's state; `takes` says the node accepts builds.
pub fn writeJson(a: std.mem.Allocator, out: *std.ArrayList(u8), takes: bool) !void
{
    try out.print(a, ",\"build\":{{\"version\":\"{s}\",\"os\":\"{s}\",\"arch\":\"{s}\",\"gpu\":{},\"sha256\":\"{s}\",\"takes\":{}}}", .{ version, os, arch, gpu, if (known) @as([]const u8, &sha_hex) else "", takes });
}

/// Puts `bytes` where this program's file is; the running one is renamed aside first on Windows.
pub fn install(a: std.mem.Allocator, bytes: []const u8) !void
{
    if (path.len == 0)
    {
        return error.NoSelfPath;
    }
    const dst = try a.dupeSentinel(u8, path, 0);
    const tmp = try std.fmt.allocPrintSentinel(a, "{s}.new", .{path}, 0);
    try plat.writeFile(tmp, bytes);
    if (is_windows)
    {
        // A running program cannot be replaced, but it can be renamed; the last update's old file goes first.
        const old = try std.fmt.allocPrintSentinel(a, "{s}.old", .{path}, 0);
        plat.deleteFile(old);
        if (!plat.renameFile(dst, old))
        {
            plat.deleteFile(tmp);
            return error.CannotMoveRunningFile;
        }
        if (!plat.renameFile(tmp, dst))
        {
            _ = plat.renameFile(old, dst);
            return error.CannotPlaceNewFile;
        }
        return;
    }
    _ = std.c.chmod(tmp, 0o755);
    if (!plat.renameFile(tmp, dst))
    {
        plat.deleteFile(tmp);
        return error.CannotPlaceNewFile;
    }
}

/// Starts again on the new file: a supervisor does it on the restart code, otherwise this program runs `args` itself.
pub fn restart(a: std.mem.Allocator, args: []const []const u8) noreturn
{
    if (plat.env(supervised_env) != null)
    {
        std.process.exit(@import("settings.zig").restart_code);
    }
    var argv: std.ArrayList([]const u8) = .empty;
    argv.append(a, path) catch std.process.exit(1);
    argv.appendSlice(a, args) catch std.process.exit(1);
    if (is_windows)
    {
        if (!@import("win_child.zig").spawnDetached(a, argv.items))
        {
            std.debug.print("could not start the new build; start it again by hand\n", .{});
            std.process.exit(1);
        }
        std.process.exit(0);
    }
    const zs = a.allocSentinel(?[*:0]const u8, argv.items.len, null) catch std.process.exit(1);
    for (argv.items, 0..) |arg, i|
    {
        zs[i] = (a.dupeSentinel(u8, arg, 0) catch std.process.exit(1)).ptr;
    }
    _ = std.c.execve(zs[0].?, zs.ptr, @ptrCast(std.c.environ));
    std.debug.print("could not start the new build; start it again by hand\n", .{});
    std.process.exit(1);
}
