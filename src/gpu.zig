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
extern fn tf_gpu_experts_oai(g: *Handle, groups: c_int, gate: [*]const u64, up: [*]const u64, down: [*]const u64, bias: [*]const u64, first: [*]const c_int, src: [*]const c_int, inv: [*]const c_int, w: [*]const f32, x: [*]const f32, n: c_int, k: c_int, d: c_int, f: c_int, y: [*]f32, fmt: c_int, fmt_down: c_int, limit: f32) c_int;
extern fn tf_gpu_experts_gelu(g: *Handle, groups: c_int, gate: [*]const u64, up: [*]const u64, down: [*]const u64, first: [*]const c_int, src: [*]const c_int, inv: [*]const c_int, w: [*]const f32, x: [*]const f32, n: c_int, k: c_int, d: c_int, f: c_int, y: [*]f32, fmt: c_int, fmt_down: c_int, approx: c_int) c_int;
extern fn tf_gpu_attention_any(g: *Handle, q: [*]const f32, n: c_int, pos0: c_int, heads: c_int, kv_heads: c_int, kvd: c_int, scale: f32, tiles_k: [*]const u64, tiles_v: [*]const u64, tiles: c_int, out: [*]f32, fmt: c_int, hd: c_int, sinks: ?[*]const f32, window: c_int, cap: f32, temp_after: c_int) c_int;
extern fn tf_gpu_mla(g: *Handle, job: *const CMla) c_int;
extern fn tf_gpu_kda(g: *Handle, job: *const CKda) c_int;
extern fn tf_gpu_mamba(g: *Handle, job: *const CMamba) c_int;

/// tf_gpu.h's structs.
const CMat = extern struct { dev: u64, format: c_int, rows: c_int, cols: c_int };
const CMla = extern struct {
    k_b: CMat,
    v_b: CMat,
    out: CMat,
    k_step: u64,
    v_step: u64,
    q: [*]const f32,
    y: [*]f32,
    iq: ?[*]const f32 = null,
    iw: ?[*]const f32 = null,
    kept: ?[*]i32 = null,
    cache: u64,
    pools: u64 = 0,
    n: c_int,
    pos0: c_int,
    heads: c_int,
    k: c_int,
    rank: c_int,
    row: c_int,
    ih: c_int = 0,
    idim: c_int = 0,
    top: c_int = 0,
    pool: c_int = 1,
    scale: f32,
};
const CKda = extern struct {
    q: CMat,
    k: CMat,
    v: CMat,
    f_a: CMat,
    f_b: CMat,
    g_a: CMat,
    g_b: CMat,
    beta: CMat,
    out: CMat,
    conv: [*]const f32,
    a: [*]const f32,
    dt_bias: [*]const f32,
    norm: [*]const f32,
    x: [*]const f32,
    y: [*]f32,
    state: u64,
    n: c_int,
    heads: c_int,
    dk: c_int,
    taps: c_int,
    lower: f32,
    eps: f32,
};
const CMamba = extern struct {
    in: CMat,
    out: CMat,
    conv: [*]const f32,
    conv_b: [*]const f32,
    dt_bias: [*]const f32,
    a: [*]const f32,
    d: [*]const f32,
    norm: [*]const f32,
    x: [*]const f32,
    y: [*]f32,
    state: u64,
    n: c_int,
    heads: c_int,
    dim: c_int,
    ns: c_int,
    groups: c_int,
    taps: c_int,
    in_scale: f32,
    dt_min: f32,
    eps: f32,
};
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
        // The TASK-54 kernels need f16 tensor cores.
        var info: Info = undefined;
        tf_gpu_get_info(h.?, &info);
        if (info.major >= 8)
        {
            olmoe.gpu_mla = mla;
            olmoe.gpu_kda = kda;
            olmoe.gpu_mamba = mambaLayer;
        }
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
pub var ran: struct { matmul: u64 = 0, matmuls: u64 = 0, experts: u64 = 0, attention: u64 = 0, delta_rule: u64 = 0, qsa: u64 = 0, attention_any: u64 = 0, mla: u64 = 0, dsa: u64 = 0, kda: u64 = 0, mamba: u64 = 0, experts_oai: u64 = 0, experts_gelu: u64 = 0 } = .{};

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
    olmoe.gpu_matmul = matmul;
    return true;
}

fn attention(job: olmoe.AttentionJob) bool
{
    if (attention_failed)
    {
        return false;
    }
    // The tuned kernels take 128- and 256-wide heads without sinks, windows or capped scores.
    if ((job.hd != 128 and job.hd != 256) or job.sinks.len > 0 or job.window > 0 or job.softcap != 0)
    {
        return attentionAny(job);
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

fn attentionAny(job: olmoe.AttentionJob) bool
{
    const sinks: ?[*]const f32 = if (job.sinks.len > 0) job.sinks.ptr else null;
    if (any_failed or job.hd % 4 != 0)
    {
        return false;
    }
    const rc = tf_gpu_attention_any(handle.?, job.q.ptr, @intCast(job.n), @intCast(job.pos0), @intCast(job.heads), @intCast(job.kv_heads), @intCast(job.kvd), job.scale, job.tiles_k.ptr, job.tiles_v.ptr, @intCast(job.tiles_k.len), job.out.ptr, @intFromEnum(job.format), @intCast(job.hd), sinks, @intCast(job.window), job.softcap, @intCast(job.temp_after));
    if (rc != 0)
    {
        std.log.err("gpu: attention failed ({d}); using the CPU from here on", .{-rc});
        any_failed = true;
        return false;
    }
    ran.attention_any += 1;
    return true;
}

var any_failed = false;

/// `m` for a TASK-54 call, if kernels read it.
fn matOf(m: olmoe.Mat) ?CMat
{
    const format = formatOf(m) orelse return null;
    const dev = devAddr(m) orelse return null;
    return .{ .dev = dev, .format = format, .rows = @intCast(m.rows), .cols = @intCast(m.cols) };
}

/// matOf, noting a matrix that keeps its layer on the CPU.
fn matOrCpu(m: olmoe.Mat) ?CMat
{
    if (matOf(m)) |c|
    {
        return c;
    }
    _ = onCpu(m, if (formatOf(m) == null) .no_kernel else .unmapped);
    return null;
}

fn mla(job: olmoe.MlaJob) bool
{
    if (mla_failed or failed or check or job.cache_dev == 0)
    {
        return false;
    }
    var c: CMla = .{
        .k_b = matOrCpu(job.k_b) orelse return false,
        .v_b = matOrCpu(job.v_b) orelse return false,
        .out = matOrCpu(job.out) orelse return false,
        .k_step = job.k_b.bytes.len / job.heads,
        .v_step = job.v_b.bytes.len / job.heads,
        .q = job.q.ptr,
        .y = job.y.ptr,
        .cache = job.cache_dev,
        .n = @intCast(job.n),
        .pos0 = @intCast(job.pos0),
        .heads = @intCast(job.heads),
        .k = @intCast(job.k),
        .rank = @intCast(job.rank),
        .row = @intCast(job.row),
        .scale = job.scale,
    };
    // One head's part of an f32 matrix must start where a whole one could.
    for ([_]olmoe.Mat{ job.k_b, job.v_b }) |m|
    {
        if (m.format == .f32 and m.bytes.len / job.heads % 16 != 0)
        {
            return false;
        }
    }
    var chooses = false;
    if (job.dsa) |s|
    {
        if (s.pools_dev == 0)
        {
            return false;
        }
        c.iq = s.iq.ptr;
        c.iw = s.iw.ptr;
        c.kept = if (s.kept.len > 0) s.kept.ptr else null;
        c.pools = s.pools_dev;
        c.ih = @intCast(s.heads);
        c.idim = @intCast(s.dim);
        c.top = @intCast(s.top);
        c.pool = @intCast(s.pool);
        chooses = (job.pos0 + job.n) / s.pool > s.top;
    }
    const rc = tf_gpu_mla(handle.?, &c);
    if (rc != 0)
    {
        std.log.err("gpu: MLA failed ({d}); using the CPU from here on", .{-rc});
        mla_failed = true;
        return false;
    }
    if (job.dsa) |s|
    {
        // The GPU writes only the tokens that choose; the others keep every position.
        for (0..if (s.kept.len > 0) job.n else 0) |t|
        {
            if ((job.pos0 + t + 1) / s.pool <= s.top)
            {
                @memset(s.kept[t * s.top ..][0..s.top], -1);
            }
        }
    }
    ran.mla += 1;
    ran.dsa += @intFromBool(chooses);
    return true;
}

var mla_failed = false;

fn kda(job: olmoe.KdaJob) bool
{
    const c = job.cfg;
    // The rule's kernels come in these head sizes.
    const sized = c.ssm_dk == c.ssm_dv and for ([_]usize{ 16, 32, 64, 128 }) |s|
    {
        if (c.ssm_dk == s)
        {
            break true;
        }
    } else false;
    if (kda_failed or failed or check or !sized)
    {
        return false;
    }
    const w = job.w;
    const cj: CKda = .{
        .q = matOrCpu(w.q) orelse return false,
        .k = matOrCpu(w.k) orelse return false,
        .v = matOrCpu(w.v) orelse return false,
        .f_a = matOrCpu(w.f_a) orelse return false,
        .f_b = matOrCpu(w.f_b) orelse return false,
        .g_a = matOrCpu(w.g_a) orelse return false,
        .g_b = matOrCpu(w.g_b) orelse return false,
        .beta = matOrCpu(w.beta) orelse return false,
        .out = matOrCpu(w.out) orelse return false,
        .conv = w.conv.ptr,
        .a = w.a.ptr,
        .dt_bias = w.dt_bias.ptr,
        .norm = w.norm.ptr,
        .x = job.x.ptr,
        .y = job.out.ptr,
        .state = job.state_dev,
        .n = @intCast(job.n),
        .heads = @intCast(c.ssm_v_heads),
        .dk = @intCast(c.ssm_dk),
        .taps = @intCast(c.ssm_conv),
        .lower = c.kda_lower,
        .eps = c.eps,
    };
    const rc = tf_gpu_kda(handle.?, &cj);
    if (rc != 0)
    {
        std.log.err("gpu: KDA failed ({d}); using the CPU from here on", .{-rc});
        kda_failed = true;
        return false;
    }
    ran.kda += 1;
    return true;
}

var kda_failed = false;

fn mambaLayer(job: olmoe.MambaJob) bool
{
    const c = job.cfg;
    const sized = c.mamba_dim <= 256 and for ([_]usize{ 16, 32, 64, 128 }) |s|
    {
        if (c.mamba_state == s)
        {
            break true;
        }
    } else false;
    if (mamba_failed or failed or check or !sized)
    {
        return false;
    }
    const w = job.w;
    const cj: CMamba = .{
        .in = matOrCpu(w.in) orelse return false,
        .out = matOrCpu(w.out) orelse return false,
        .conv = w.conv.ptr,
        .conv_b = w.conv_b.ptr,
        .dt_bias = w.dt_bias.ptr,
        .a = w.a.ptr,
        .d = w.d.ptr,
        .norm = w.norm.ptr,
        .x = job.x.ptr,
        .y = job.out.ptr,
        .state = job.state_dev,
        .n = @intCast(job.n),
        .heads = @intCast(c.mamba_heads),
        .dim = @intCast(c.mamba_dim),
        .ns = @intCast(c.mamba_state),
        .groups = @intCast(c.mamba_groups),
        .taps = @intCast(c.ssm_conv),
        .in_scale = w.in_scale,
        // Nemotron-H's own code floors the step size in its chunked scan, but not in its one-token update.
        .dt_min = if (job.n > 1) c.mamba_dt_min else 0,
        .eps = c.eps,
    };
    const rc = tf_gpu_mamba(handle.?, &cj);
    if (rc != 0)
    {
        std.log.err("gpu: Mamba-2 failed ({d}); using the CPU from here on", .{-rc});
        mamba_failed = true;
        return false;
    }
    ran.mamba += 1;
    return true;
}

var mamba_failed = false;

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
/// visible (the expert cache). False if the driver cannot, so they run on the CPU.
pub fn mapLive(region: []u8) !bool
{
    const h = handle orelse return error.GpuNotOpen;
    var info: Info = undefined;
    tf_gpu_get_info(h, &info);
    const rc = if (info.integrated != 0) tf_gpu_map(h, region.ptr, region.len, &live_dev) else tf_gpu_register(h, region.ptr, region.len, &live_dev);
    if (rc != 0)
    {
        std.log.warn("gpu: could not map {d:.2} GB of expert-cache slots ({d})", .{ @as(f64, @floatFromInt(region.len)) / 1e9, -rc });
        return false;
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
/// When the driver cannot pin all of it, pins the largest start that leaves it `spare` bytes more;
/// returns the bytes mapped.
pub fn mapHost(region: []u8, spare: usize) !usize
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
    lo = std.mem.alignBackward(usize, lo -| spare, 1 << 20);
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
    if (check or !e.onGpu() or (e.gate_b.len > 0 and biasAddrs(e) == null))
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
    olmoe.gpu_mla = null;
    olmoe.gpu_kda = null;
    olmoe.gpu_mamba = null;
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
    return devBytes(m.bytes);
}

/// Where kernels read `bytes`, if they lie in a mapped region.
fn devBytes(bytes: []const u8) ?u64
{
    const p = @intFromPtr(bytes.ptr);
    for (0..maps) |i|
    {
        if (p >= host_base[i] and p + bytes.len <= host_base[i] + host_len[i])
        {
            return dev_base[i] + (p - host_base[i]);
        }
    }
    if (p >= live_base and p + bytes.len <= live_base + live_len)
    {
        return live_dev + (p - live_base);
    }
    for (0..extras) |i|
    {
        if (p >= extra_base[i] and p + bytes.len <= extra_base[i] + extra_len[i])
        {
            return extra_dev[i] + (p - extra_base[i]);
        }
    }
    return null;
}

/// Where kernels read an expert's gate, up and down biases (gpt-oss), if all are mapped.
fn biasAddrs(e: olmoe.Expert) ?[3]u64
{
    return .{
        devBytes(std.mem.sliceAsBytes(e.gate_b)) orelse return null,
        devBytes(std.mem.sliceAsBytes(e.up_b)) orelse return null,
        devBytes(std.mem.sliceAsBytes(e.down_b)) orelse return null,
    };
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
    const biased = e0.gate_b.len > 0;
    var bias: [3 * max_group]u64 = undefined;
    // Ungated experts (TASK-50) send no gate table, and the kernels take a squared ReLU.
    const ug = e0.ungated();
    const fg = expertFormatOf(e0.up) orelse return onCpu(e0.up, .no_kernel);
    const fd = expertFormatOf(e0.down) orelse return onCpu(e0.down, .no_kernel);
    for (job.experts, 0..) |e, i|
    {
        if (!e.onGpu())
        {
            return onCpu(e.up, .activation);
        }
        if (biased)
        {
            const at = biasAddrs(e) orelse return onCpu(e.up, .unmapped);
            for (at, 0..) |v, p|
            {
                bias[p * job.experts.len + i] = v;
            }
        }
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
    const rc = if (e0.gating() != .none)
        tf_gpu_experts_gelu(handle.?, @intCast(job.experts.len), &gate, &up, &down, &first, @ptrCast(job.src.ptr), @ptrCast(job.inv.ptr), job.w.ptr, job.x.ptr, @intCast(job.n), @intCast(job.k), @intCast(e0.up.cols), @intCast(e0.up.rows), job.y.ptr, fg, fd, @intFromBool(e0.gating() == .tanh))
    else if (biased)
        tf_gpu_experts_oai(handle.?, @intCast(job.experts.len), &gate, &up, &down, &bias, &first, @ptrCast(job.src.ptr), @ptrCast(job.inv.ptr), job.w.ptr, job.x.ptr, @intCast(job.n), @intCast(job.k), @intCast(e0.up.cols), @intCast(e0.up.rows), job.y.ptr, fg, fd, olmoe.swiglu_limit)
    else
        tf_gpu_experts(handle.?, @intCast(job.experts.len), gates, &up, &down, &first, @ptrCast(job.src.ptr), @ptrCast(job.inv.ptr), job.w.ptr, job.x.ptr, @intCast(job.n), @intCast(job.k), @intCast(e0.up.cols), @intCast(e0.up.rows), job.y.ptr, fg, fd, olmoe.swiglu_limit);
    if (rc != 0)
    {
        std.log.err("gpu: expert batch failed ({d}); using the CPU from here on", .{-rc});
        failed = true;
        return false;
    }
    ran.experts += 1;
    ran.experts_oai += @intFromBool(biased);
    ran.experts_gelu += @intFromBool(e0.gating() != .none);
    return true;
}

const max_group = 1024;

const Fallback = enum { no_kernel, unmapped, mixed, activation };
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
            .activation => "the GPU's expert kernels do not run Grok-1's GELU, and biases only with gpt-oss's SwiGLU",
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
