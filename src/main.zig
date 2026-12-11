//! TensorFold-Swarm engine entry point (TASK-01 skeleton).
const std = @import("std");
const gemm = @import("gemm.zig");
const Arena = @import("arena.zig").Arena;

// C ABI boundary (include/tensorfold.h). Declared directly rather than through
// @cImport so the build does not depend on translate-c.
extern fn tf_version() c_uint;

/// Usage: tfswarm-poc [--n N] [--first-kernel]
///   --n N           GEMM size (default 1024)
///   --first-kernel  exit right after the first kernel call; used by
///                   tools/bench/startup.c to time process start to first kernel
pub fn main(init: std.process.Init) !void {
    var n: usize = 1024;
    var first_kernel = false;
    var it = try init.minimal.args.iterateAllocator(init.arena.allocator());
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--first-kernel")) {
            first_kernel = true;
        } else if (std.mem.eql(u8, arg, "--n")) {
            n = try std.fmt.parseInt(usize, it.next() orelse return error.MissingValue, 10);
        } else {
            std.debug.print("unknown argument '{s}'\n", .{arg});
            std.process.exit(2);
        }
    }

    if (first_kernel) {
        var tiny_arena = try Arena.init(3 * 64 * 64 * @sizeOf(f32));
        defer tiny_arena.deinit();
        const t = try tiny_arena.alloc(f32, 3 * 64 * 64);
        gemm.tiled(t[0 .. 64 * 64], t[64 * 64 .. 2 * 64 * 64], t[2 * 64 * 64 ..], 64, 64, 64);
        return;
    }

    const v = tf_version();
    std.debug.print("TensorFold-Swarm engine v{d}.{d}.{d}\n", .{ v >> 16, (v >> 8) & 0xff, v & 0xff });

    var arena = try Arena.init(4 * n * n * @sizeOf(f32));
    defer arena.deinit();
    const a = try arena.alloc(f32, n * n);
    const b = try arena.alloc(f32, n * n);
    const ref = try arena.alloc(f32, n * n);
    const out = try arena.alloc(f32, n * n);

    fill(a, 1);
    fill(b, 2);
    gemm.naive(a, b, ref, n, n, n);
    gemm.tiled(a, b, out, n, n, n);
    std.debug.print("{d}x{d} tiled GEMM max relative error vs naive: {e}\n", .{ n, n, gemm.maxRelErr(ref, out) });
    std.debug.print("arena: {d} KiB used of {d} KiB, base 2 MiB aligned\n", .{ arena.high_water / 1024, arena.capacity() / 1024 });
}

/// Deterministic pseudo-random fill in [-1, 1).
fn fill(buf: []f32, seed: u32) void {
    var s: u32 = seed *% 2654435761 +% 1;
    for (buf) |*x| {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        x.* = @as(f32, @floatFromInt(s >> 8)) / 8388608.0 - 1.0;
    }
}

test {
    _ = @import("arena.zig");
    _ = @import("budget.zig");
    _ = @import("wire.zig");
    _ = @import("tables.zig");
    _ = @import("placing.zig");
    _ = @import("transport.zig");
    _ = @import("tfref.zig");
    _ = @import("moe_ref.zig");
    _ = @import("quant.zig");
    _ = @import("gguf.zig");
    _ = @import("hf_model.zig");
    _ = @import("unicode.zig");
    _ = @import("regex.zig");
    _ = @import("tokenizer.zig");
    _ = @import("chat.zig");
    _ = @import("jinja.zig");
    _ = @import("image.zig");
    _ = @import("vision.zig");
    _ = @import("toolcall.zig");
    _ = @import("sandbox.zig");
    _ = @import("http.zig");
    _ = @import("openai.zig");
    _ = @import("completion.zig");
    _ = @import("telemetry.zig");
    _ = @import("sock.zig");
    _ = @import("safetensors.zig");
    _ = @import("loader.zig");
    _ = @import("model_file.zig");
    _ = @import("share.zig");
    _ = @import("fetch.zig");
    _ = @import("hub.zig");
    _ = @import("share_node.zig");
    _ = @import("move.zig");
    _ = @import("rebalance.zig");
    _ = @import("swarm.zig");
    _ = @import("udp.zig");
    _ = @import("peerlink.zig");
    _ = @import("netaddr.zig");
    _ = @import("placement.zig");
    _ = @import("olmoe.zig");
    _ = @import("longcat.zig");
    _ = @import("lightning.zig");
    _ = @import("parts.zig");
    _ = @import("kv_format.zig");
    _ = @import("expert_cache.zig");
    _ = @import("auth.zig");
    _ = @import("proc.zig");
    _ = @import("settings.zig");
    _ = @import("update.zig");
    if (@import("builtin").os.tag == .windows)
    {
        _ = @import("win_child.zig");
    }
    if (@import("builtin").os.tag == .linux)
    {
        _ = @import("tracker.zig");
        _ = @import("prefix_cache.zig");
        _ = @import("split.zig");
    }
}

test "C ABI reports version 1.1.1" {
    try std.testing.expectEqual(@as(c_uint, 0x010101), tf_version());
}

test "tiled GEMM matches naive within 1e-5" {
    const m = 67;
    const n = 45;
    const k = 33;
    var a: [m * k]f32 = undefined;
    var b: [k * n]f32 = undefined;
    var ref: [m * n]f32 = undefined;
    var out: [m * n]f32 = undefined;
    fill(&a, 3);
    fill(&b, 4);
    gemm.naive(&a, &b, &ref, m, n, k);
    gemm.tiled(&a, &b, &out, m, n, k);
    try std.testing.expect(gemm.maxRelErr(&ref, &out) <= 1e-5);
}
