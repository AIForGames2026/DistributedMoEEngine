//! GPU matmuls (TASK-10) and attention (TASK-12) for the forward pass:
//! csrc/tf_gpu.c on the CUDA driver API, with the kernels from
//! csrc/cuda/kernels.cu embedded as a fatbin. Built only with
//! `zig build tfswarm -Dgpu=true`. TF_GPU_ATTENTION=0 keeps attention on the CPU.
const std = @import("std");
const olmoe = @import("olmoe.zig");
const quant = @import("quant.zig");
const nowNs = @import("model_file.zig").nowNs;

const Handle = opaque {};
const Info = extern struct {
    name: [96]u8,
    major: c_int,
    minor: c_int,
    integrated: c_int,
};

extern fn tf_gpu_open(out: *?*Handle, fatbin: *const anyopaque, err: [*]u8, err_len: usize) c_int;
extern fn tf_gpu_get_info(g: *const Handle, info: *Info) void;
extern fn tf_gpu_map(g: *Handle, host: *anyopaque, len: usize, dev: *u64) c_int;
extern fn tf_gpu_matmul(g: *Handle, w: u64, format: c_int, x: [*]const f32, n: c_int, rows: c_int, cols: c_int, y: [*]f32) c_int;
extern fn tf_gpu_matmuls(g: *Handle, count: c_int, w: [*]const u64, format: c_int, rows: [*]const c_int, x: [*]const f32, n: c_int, cols: c_int, y: [*]const [*]f32) c_int;
extern fn tf_gpu_register(g: *Handle, host: *anyopaque, len: usize, dev: *u64) c_int;
extern fn tf_gpu_unregister(g: *Handle, host: *anyopaque) void;
extern fn tf_gpu_attention(g: *Handle, q: [*]const f32, n: c_int, pos0: c_int, heads: c_int, kv_heads: c_int, kvd: c_int, scale: f32, tiles_k: [*]const u64, tiles_v: [*]const u64, tiles: c_int, splits: c_int, out: [*]f32, fmt: c_int, hd: c_int) c_int;
extern fn tf_gpu_qsa(g: *Handle, q: [*]const f32, iq: [*]const f32, n: c_int, pos0: c_int, heads: c_int, kv_heads: c_int, kvd: c_int, ih: c_int, dim: c_int, bsize: c_int, top: c_int, scale: f32, blocks: u64, tiles_k: [*]const u64, tiles_v: [*]const u64, tiles: c_int, out: [*]f32, kept: ?[*]i32) c_int;
extern fn tf_gpu_delta_rule(g: *Handle, mixed: [*]const f32, beta: [*]const f32, decay: [*]const f32, n: c_int, cd: c_int, kh: c_int, dk: c_int, vh: c_int, dv: c_int, grouped: c_int, state: u64, core: [*]f32) c_int;
extern fn tf_gpu_experts(g: *Handle, groups: c_int, gate: ?[*]const u64, up: [*]const u64, down: [*]const u64, first: [*]const c_int, src: [*]const c_int, inv: [*]const c_int, w: [*]const f32, x: [*]const f32, n: c_int, k: c_int, d: c_int, f: c_int, y: [*]f32, fmt: c_int, fmt_down: c_int, limit: f32) c_int;
extern fn tf_gpu_close(g: *Handle) void;
extern fn tf_gpu_device_bytes() usize;

/// Device memory held outside the resident set that still comes out of
/// system memory: all of it on an integrated GPU (GB10), none on a discrete one.
pub fn systemBytes() u64
{
    const h = handle orelse return 0;
    var info: Info = undefined;
    tf_gpu_get_info(h, &info);
    return if (info.integrated != 0) tf_gpu_device_bytes() else 0;
}

const fatbin align(64) = @embedFile("kernels.fatbin").*;

/// One process-wide GPU; `olmoe.gpu_matmul` points at it once `start` returns.
var handle: ?*Handle = null;
/// Regions `map` made readable by kernels: copied to device memory, or used in place on GB10.
var host_base: [4]usize = @splat(0);
var host_len: [4]usize = @splat(0);
var dev_base: [4]u64 = @splat(0);
var maps: usize = 0;
var live_base: usize = 0;
var live_len: usize = 0;
var live_dev: u64 = 0;
/// Other buffers kernels read weights from (TASK-32's widened BF16 matrices).
var extra_base: [8]usize = @splat(0);
var extra_len: [8]usize = @splat(0);
var extra_dev: [8]u64 = @splat(0);
var extras: usize = 0;
var failed = false;

/// Opens the GPU and loads the kernels. Call before loading weights: on a
/// shared-memory GPU (GB10) next to a co-tenant, the context needs memory
/// that the weights would otherwise take.
pub fn open() !void {
    var err: [256]u8 = @splat(0);
    var h: ?*Handle = null;
    if (tf_gpu_open(&h, &fatbin, &err, err.len) != 0) {
        std.log.err("gpu: {s}", .{std.mem.sliceTo(&err, 0)});
        return error.GpuOpenFailed;
    }
    handle = h;
    const off = if (@import("plat.zig").env("TF_GPU_ATTENTION")) |v| v.len > 0 and v[0] == '0' else false;
    if (!off)
    {
        olmoe.gpu_register = register;
        olmoe.gpu_unregister = unregister;
        olmoe.gpu_adopt = adopt;
        olmoe.gpu_attention = attention;
        olmoe.gpu_delta_rule = deltaRule;
        olmoe.gpu_qsa = qsa;
    }
}

/// QSA attention (TASK-31) on the GPU, for 256-dim heads over an f32 cache.
fn qsa(job: olmoe.QsaJob) bool
{
    if (qsa_failed)
    {
        return false;
    }
    const c = job.cfg;
    if (c.head_dim != 256 or job.blocks_dev == 0)
    {
        return false;
    }
    const kept: ?[*]i32 = if (job.kept.len > 0) job.kept.ptr else null;
    const rc = tf_gpu_qsa(handle.?, job.q.ptr, job.iq.ptr, @intCast(job.n), @intCast(job.pos0), @intCast(c.heads), @intCast(c.kv_heads), @intCast(c.kvDim()), @intCast(c.qsa_heads), @intCast(c.qsa_dim), @intCast(c.qsa_block), @intCast(c.qsaTop()), job.scale, job.blocks_dev, job.tiles_k.ptr, job.tiles_v.ptr, @intCast(job.tiles_k.len), job.out.ptr, kept);
    if (rc != 0)
    {
        std.log.err("gpu: QSA attention failed ({d}); using the CPU from here on", .{-rc});
        qsa_failed = true;
        return false;
    }
    ran.qsa += 1;
    return true;
}

var qsa_failed = false;

/// Calls each kernel ran to the end, so a test can tell the GPU ran a part rather than the CPU (TASK-47).
pub var ran: struct { matmul: u64 = 0, matmuls: u64 = 0, experts: u64 = 0, attention: u64 = 0, delta_rule: u64 = 0, qsa: u64 = 0 } = .{};

fn deltaRule(job: olmoe.DeltaJob) bool
{
    if (delta_failed)
    {
        return false;
    }
    const c = job.cfg;
    if (c.ssm_dk != 128 or c.ssm_dv > 256)
    {
        return false;
    }
    const rc = tf_gpu_delta_rule(handle.?, job.mixed.ptr, job.beta.ptr, job.decay.ptr, @intCast(job.n), @intCast(c.convDim()), @intCast(c.ssm_k_heads), @intCast(c.ssm_dk), @intCast(c.ssm_v_heads), @intCast(c.ssm_dv), @intFromBool(c.ssm_grouped), job.state_dev, job.core.ptr);
    if (rc != 0)
    {
        std.log.err("gpu: delta rule failed ({d}); using the CPU from here on", .{-rc});
        delta_failed = true;
        return false;
    }
    ran.delta_rule += 1;
    return true;
}

var delta_failed = false;

fn register(buf: []u8) ?u64
{
    var dev: u64 = 0;
    const rc = tf_gpu_register(handle orelse return null, buf.ptr, buf.len, &dev);
    if (rc != 0)
    {
        std.log.err("gpu: could not map {d:.2} GB for attention ({d}); attention stays on the CPU", .{ @as(f64, @floatFromInt(buf.len)) / 1e9, -rc });
        return null;
    }
    return dev;
}

fn unregister(buf: []u8) void
{
    tf_gpu_unregister(handle orelse return, buf.ptr);
}

/// Maps `buf` for the rest of the run so matmuls read the weights in it in place.
fn adopt(buf: []u8) bool
{
    if (extras == extra_base.len)
    {
        return false;
    }
    const dev = register(buf) orelse return false;
    extra_base[extras] = @intFromPtr(buf.ptr);
    extra_len[extras] = buf.len;
    extra_dev[extras] = dev;
    extras += 1;
    return true;
}

fn attention(job: olmoe.AttentionJob) bool
{
    // The kernels take 128- and 256-wide heads; other widths stay on the CPU without failing.
    if (attention_failed or (job.hd != 128 and job.hd != 256))
    {
        return false;
    }
    const rc = tf_gpu_attention(handle.?, job.q.ptr, @intCast(job.n), @intCast(job.pos0), @intCast(job.heads), @intCast(job.kv_heads), @intCast(job.kvd), job.scale, job.tiles_k.ptr, job.tiles_v.ptr, @intCast(job.tiles_k.len), @intCast(job.splits), job.out.ptr, @intFromEnum(job.format), @intCast(job.hd));
    if (rc != 0)
    {
        std.log.err("gpu: attention failed ({d}); using the CPU from here on", .{-rc});
        attention_failed = true;
        return false;
    }
    ran.attention += 1;
    return true;
}

var attention_failed = false;

/// Makes `region` (where weights were loaded) readable by kernels, then
/// routes Q8_0 matmuls there. A rank may map several (TASK-56: its VRAM tier apart from the rest).
pub fn map(region: []u8) !void {
    const h = handle orelse return error.GpuNotOpen;
    if (maps == host_base.len) return error.GpuMapFailed;
    if (@import("plat.zig").env("TF_GPU_CHECK")) |v| check = v.len > 0 and v[0] == '1';
    var info: Info = undefined;
    tf_gpu_get_info(h, &info);
    const t0 = nowNs();
    if (tf_gpu_map(h, region.ptr, region.len, &dev_base[maps]) != 0) return error.GpuMapFailed;
    const t1 = nowNs();
    host_base[maps] = @intFromPtr(region.ptr);
    host_len[maps] = region.len;
    maps += 1;
    olmoe.gpu_matmul = matmul;
    olmoe.gpu_matmuls = matmuls;
    olmoe.gpu_experts = experts;
    std.debug.print("gpu: {s} (compute {d}.{d}), weights {s} ({d:.2} GB in {d:.2} s)\n", .{
        std.mem.sliceTo(&info.name, 0),
        info.major,
        info.minor,
        if (info.integrated != 0) "used in place (shared memory)" else "copied to device memory",
        @as(f64, @floatFromInt(region.len)) / 1e9,
        @as(f64, @floatFromInt(t1 - t0)) / 1e9,
    });
}

/// Also makes `region` readable by kernels in place, so later writes to it stay
/// visible (the expert cache). A discrete GPU reads it across the bus (TASK-56).
pub fn mapLive(region: []u8) !bool
{
    const h = handle orelse return error.GpuNotOpen;
    var info: Info = undefined;
    tf_gpu_get_info(h, &info);
    const rc = if (info.integrated != 0) tf_gpu_map(h, region.ptr, region.len, &live_dev) else tf_gpu_register(h, region.ptr, region.len, &live_dev);
    if (rc != 0)
    {
        std.log.err("gpu: could not map {d:.2} GB of expert-cache slots ({d})", .{ @as(f64, @floatFromInt(region.len)) / 1e9, -rc });
        return error.GpuMapFailed;
    }
    live_base = @intFromPtr(region.ptr);
    live_len = region.len;
    // A process holding only cached experts never calls `map`.
    if (@import("plat.zig").env("TF_GPU_CHECK")) |v| check = v.len > 0 and v[0] == '1';
    olmoe.gpu_matmul = matmul;
    olmoe.gpu_matmuls = matmuls;
    olmoe.gpu_experts = experts;
    return true;
}

/// Makes host memory readable by kernels in place, without a copy: a rank's RAM tier (TASK-56).
/// When the driver cannot pin all of it, pins the largest start it can; returns the bytes mapped.
pub fn mapHost(region: []u8) !usize
{
    const h = handle orelse return error.GpuNotOpen;
    if (extras == extra_base.len)
    {
        return error.GpuMapFailed;
    }
    var dev: u64 = 0;
    var len = region.len;
    var rc = tf_gpu_register(h, region.ptr, len, &dev);
    // Windows limits how much memory one process may pin, so try smaller starts, down to 256 MB.
    var lo: usize = 0;
    var hi: usize = region.len;
    while (rc != 0 and hi - lo > 256 << 20)
    {
        len = std.mem.alignBackward(usize, lo + (hi - lo) / 2, 1 << 20);
        rc = tf_gpu_register(h, region.ptr, len, &dev);
        if (rc == 0)
        {
            tf_gpu_unregister(h, region.ptr);
            lo = len;
            rc = -1;
        }
        else
        {
            hi = len;
        }
    }
    if (rc != 0 and lo > 0)
    {
        len = lo;
        rc = tf_gpu_register(h, region.ptr, len, &dev);
    }
    if (rc != 0)
    {
        std.log.err("gpu: could not map any of the {d:.2} GB of RAM-tier experts ({d}); they run on the CPU", .{ @as(f64, @floatFromInt(region.len)) / 1e9, -rc });
        return 0;
    }
    if (len < region.len)
    {
        std.log.warn("gpu: the driver pinned {d:.2} of {d:.2} GB of RAM-tier experts; the rest run on the CPU", .{ @as(f64, @floatFromInt(len)) / 1e9, @as(f64, @floatFromInt(region.len)) / 1e9 });
    }
    extra_base[extras] = @intFromPtr(region.ptr);
    extra_len[extras] = len;
    extra_dev[extras] = dev;
    extras += 1;
    if (@import("plat.zig").env("TF_GPU_CHECK")) |v| check = v.len > 0 and v[0] == '1';
    olmoe.gpu_matmul = matmul;
    olmoe.gpu_matmuls = matmuls;
    olmoe.gpu_experts = experts;
    return len;
}

/// Whether `map` copies to device memory (a discrete GPU) rather than using host memory in place.
pub fn copiesToDevice() bool
{
    const h = handle orelse return false;
    var info: Info = undefined;
    tf_gpu_get_info(h, &info);
    return info.integrated == 0;
}

/// Whether the GPU's expert kernels read all of `e` from mapped memory, so the CPU never needs its bytes.
pub fn onDevice(e: olmoe.Expert) bool
{
    if (check or !e.plain())
    {
        return false;
    }
    const gate_ok = e.ungated() or (expertFormatOf(e.gate) != null and devAddr(e.gate) != null);
    return gate_ok and expertFormatOf(e.up) != null and expertFormatOf(e.down) != null and devAddr(e.up) != null and devAddr(e.down) != null;
}

pub fn stop() void {
    reportFallbacks();
    olmoe.gpu_matmul = null;
    olmoe.gpu_matmuls = null;
    olmoe.gpu_experts = null;
    olmoe.gpu_attention = null;
    olmoe.gpu_delta_rule = null;
    olmoe.gpu_qsa = null;
    olmoe.gpu_register = null;
    olmoe.gpu_unregister = null;
    olmoe.gpu_adopt = null;
    if (handle) |h| tf_gpu_close(h);
    handle = null;
    maps = 0;
    extras = 0;
}

const format_q8_0: c_int = 0;
const format_f32: c_int = 1;
const format_q4_k: c_int = 2;
/// Any other block format (TASK-36): this plus its ggml type id.
const format_ggml: c_int = 100;

/// The kernel format code for `m`, if a kernel reads it.
fn formatOf(m: olmoe.Mat) ?c_int
{
    // The kernels take widths in whole blocks of 32; narrower matrices stay on the CPU.
    if (m.cols % 32 != 0 or m.cols % m.format.blockValues() != 0)
    {
        return null;
    }
    return switch (m.format)
    {
        .q8_0 => format_q8_0,
        .f32 => if (@intFromPtr(m.bytes.ptr) % 16 == 0) format_f32 else null,
        else => format_ggml + @as(c_int, @intCast(m.format.ggmlType())),
    };
}

/// For experts: Q4_K keeps its own code, which picks the tuned kernels when all three are Q4_K.
fn expertFormatOf(m: olmoe.Mat) ?c_int
{
    if (m.format == .f32)
    {
        return null;
    }
    return if (m.format == .q4_k and m.cols % 256 == 0) format_q4_k else formatOf(m);
}

/// Where kernels read `m`, if a kernel reads its format and it lies in a mapped region.
fn devAddr(m: olmoe.Mat) ?u64
{
    if (formatOf(m) == null)
    {
        return null;
    }
    const p = @intFromPtr(m.bytes.ptr);
    for (0..maps) |i|
    {
        if (p >= host_base[i] and p + m.bytes.len <= host_base[i] + host_len[i])
        {
            return dev_base[i] + (p - host_base[i]);
        }
    }
    if (p >= live_base and p + m.bytes.len <= live_base + live_len)
    {
        return live_dev + (p - live_base);
    }
    for (0..extras) |i|
    {
        if (p >= extra_base[i] and p + m.bytes.len <= extra_base[i] + extra_len[i])
        {
            return extra_dev[i] + (p - extra_base[i]);
        }
    }
    return null;
}

/// A layer of experts in one call (TASK-12): inputs gathered, every matmul
/// and SiLU queued, outputs combined on the GPU. TF_GPU_CHECK uses the CPU.
fn experts(job: olmoe.ExpertJob) bool
{
    if (failed or check or job.experts.len > max_group)
    {
        return false;
    }
    var gate: [max_group]u64 = undefined;
    var up: [max_group]u64 = undefined;
    var down: [max_group]u64 = undefined;
    var first: [max_group + 1]c_int = undefined;
    const e0 = job.experts[0];
    if (!e0.plain())
    {
        return onCpu(e0.gate, .biased);
    }
    // Ungated experts (TASK-50) send no gate table, and the kernels take a squared ReLU.
    const ug = e0.ungated();
    const fg = expertFormatOf(e0.up) orelse return onCpu(e0.up, .no_kernel);
    const fd = expertFormatOf(e0.down) orelse return onCpu(e0.down, .no_kernel);
    for (job.experts, 0..) |e, i|
    {
        if (e.ungated() != ug or (!ug and expertFormatOf(e.gate) != fg) or expertFormatOf(e.up) != fg or expertFormatOf(e.down) != fd)
        {
            return onCpu(e.up, .mixed);
        }
        gate[i] = if (ug) 0 else devAddr(e.gate) orelse return onCpu(e.gate, .unmapped);
        up[i] = devAddr(e.up) orelse return onCpu(e.up, .unmapped);
        down[i] = devAddr(e.down) orelse return onCpu(e.down, .unmapped);
        first[i] = @intCast(job.first[i]);
    }
    first[job.experts.len] = @intCast(job.first[job.experts.len]);
    const gates: ?[*]const u64 = if (ug) null else &gate;
    const rc = tf_gpu_experts(handle.?, @intCast(job.experts.len), gates, &up, &down, &first, @ptrCast(job.src.ptr), @ptrCast(job.inv.ptr), job.w.ptr, job.x.ptr, @intCast(job.n), @intCast(job.k), @intCast(e0.up.cols), @intCast(e0.up.rows), job.y.ptr, fg, fd, olmoe.swiglu_limit);
    if (rc != 0)
    {
        std.log.err("gpu: expert batch failed ({d}); using the CPU from here on", .{-rc});
        failed = true;
        return false;
    }
    ran.experts += 1;
    return true;
}

const max_group = 1024;

const Fallback = enum { no_kernel, unmapped, mixed, biased };
const n_formats = std.enums.values(quant.Format).len;
/// Calls that stayed on the CPU, by reason and weight format, reported when the run ends.
var fallbacks: [std.enums.values(Fallback).len][n_formats]u64 = @splat(@splat(0));

/// Notes a weight that stays on the CPU, saying so the first time for each reason and format.
fn onCpu(m: olmoe.Mat, why: Fallback) bool
{
    const count = &fallbacks[@intFromEnum(why)][@intFromEnum(m.format)];
    if (count.* == 0)
    {
        const reason = switch (why)
        {
            .no_kernel => "no GPU kernel reads its format or width",
            .unmapped => "it is outside the memory mapped for the GPU",
            .mixed => "its experts' formats differ within one layer",
            .biased => "the GPU's expert kernels add no biases and use no gpt-oss SwiGLU",
        };
        std.log.warn("gpu: a {s} weight ({d}x{d}) runs on the CPU: {s}", .{ @tagName(m.format), m.rows, m.cols, reason });
    }
    count.* += 1;
    return false;
}

/// Totals of calls left on the CPU (TASK-36), so no weight falls back unnoticed.
pub fn reportFallbacks() void
{
    for (fallbacks, 0..) |row, why|
    {
        for (row, 0..) |count, f|
        {
            if (count > 0)
            {
                std.debug.print("gpu: {d} calls on {s} weights ran on the CPU ({s})\n", .{ count, @tagName(@as(quant.Format, @enumFromInt(f))), @tagName(@as(Fallback, @enumFromInt(why))) });
            }
        }
    }
}

fn matmul(m: olmoe.Mat, x: []const f32, n: usize, y: []f32) bool
{
    // A small f32 matmul for a few tokens (the router in decode) is quicker on the CPU.
    if (failed or (m.format == .f32 and n <= 8 and m.rows * m.cols <= 1 << 20))
    {
        return false;
    }
    const format = formatOf(m) orelse return onCpu(m, .no_kernel);
    const dev = devAddr(m) orelse return onCpu(m, .unmapped);
    const rc = tf_gpu_matmul(handle.?, dev, format, x.ptr, @intCast(n), @intCast(m.rows), @intCast(m.cols), y.ptr);
    if (rc != 0)
    {
        // Fall back to the CPU for the rest of the run rather than abort.
        std.log.err("gpu: matmul failed ({d}); using the CPU from here on", .{-rc});
        failed = true;
        return false;
    }
    if (check)
    {
        verify(m, x, n, y);
    }
    ran.matmul += 1;
    return true;
}

/// Matmuls of one format on the same inputs with one copy in (q, k, and v).
fn matmuls(mats: []const olmoe.Mat, x: []const f32, n: usize, ys: []const []f32) bool
{
    const most = 8;
    if (failed or check or mats.len > most)
    {
        return false;
    }
    var dev: [most]u64 = undefined;
    var rows: [most]c_int = undefined;
    var outs: [most][*]f32 = undefined;
    const format = formatOf(mats[0]) orelse return false;
    for (mats, 0..) |m, i|
    {
        if (formatOf(m) != format or m.cols != mats[0].cols)
        {
            return false;
        }
        dev[i] = devAddr(m) orelse return false;
        rows[i] = @intCast(m.rows);
        outs[i] = ys[i].ptr;
    }
    const rc = tf_gpu_matmuls(handle.?, @intCast(mats.len), &dev, format, &rows, x.ptr, @intCast(n), @intCast(mats[0].cols), &outs);
    if (rc != 0)
    {
        std.log.err("gpu: matmuls failed ({d}); using the CPU from here on", .{-rc});
        failed = true;
        return false;
    }
    ran.matmuls += 1;
    return true;
}

/// TF_GPU_CHECK=1: recompute every GPU matmul on the CPU and report the first
/// mismatch (debugging; very slow).
pub var check = false;
var reported = false;

fn verify(m: olmoe.Mat, x: []const f32, n: usize, y: []f32) void {
    const gpa = std.heap.page_allocator;
    const want = gpa.alloc(f32, n * m.rows) catch return;
    defer gpa.free(want);
    const scratch = gpa.alloc(f32, m.cols) catch return;
    defer gpa.free(scratch);
    const saved = olmoe.gpu_matmul;
    olmoe.gpu_matmul = null;
    m.matmul(x, n, want, scratch);
    olmoe.gpu_matmul = saved;
    var worst: f32 = 0;
    var where: usize = 0;
    for (y, want, 0..) |a, b, i| {
        const e = @abs(a - b);
        if (std.math.isNan(e) or e > worst) {
            worst = if (std.math.isNan(e)) std.math.inf(f32) else e;
            where = i;
        }
    }
    if (worst > 1e-3 and !reported) {
        reported = true;
        std.log.err("gpu check: {d}x{d} matmul, n {d}: output {d} is {e} on the GPU, {e} on the CPU", .{ m.rows, m.cols, n, where, y[where], want[where] });
    }
    @memcpy(y, want);
}
