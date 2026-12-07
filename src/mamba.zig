//! Mamba-2 (TASK-50), the state-space mixer of Nemotron-H and Granite 4, and Mamba-1 (TASK-52), Jamba's,
//! written from transformers' mixers. The state sits in the recurrent-state slots the Gated DeltaNet uses.
const std = @import("std");
const olmoe = @import("olmoe.zig");
const pool = @import("pool.zig");

const Config = olmoe.Config;
const Mat = olmoe.Mat;

/// One Mamba layer's weights, in llama.cpp's layout.
pub const Weights = struct {
    /// Rows: the gate (inner), the convolution's channels (`convDim`), then one step size per head.
    /// Mamba-1's: the inputs, then the gate.
    in: Mat,
    /// The convolution's taps, `ssm_conv` per channel, and its bias.
    conv: []const f32,
    conv_b: []const f32,
    dt_bias: []const f32,
    /// Each head's decay rate, as the converter stores it (already negative); Mamba-1 has one per channel and state.
    a: []const f32,
    /// Each head's skip weight.
    d: []const f32,
    /// The gated norm's weight, inner values (Mamba-2 only).
    norm: []const f32 = &.{},
    out: Mat,
    /// Mamba-1: the projection to the step size, B and C, their norms, and the step size's projection to each channel.
    x: Mat = Mat.empty,
    dt_norm: []const f32 = &.{},
    b_norm: []const f32 = &.{},
    c_norm: []const f32 = &.{},
    dt: Mat = Mat.empty,
    /// Bolt's NVFP4 projections carry one scale each for their outputs; 1 for none.
    in_scale: f32 = 1,
    out_scale: f32 = 1,
};

/// Buffers for one step of `n` tokens.
pub const Buffers = struct {
    proj: []f32,
    xbc: []f32,
    y: []f32,
    /// Mamba-1: each token's step size, B and C; its step size alone; and the step size of each channel.
    xdb: []f32,
    dt_in: []f32,
    dt: []f32,

    pub fn init(a: std.mem.Allocator, cfg: Config, n: usize) !Buffers
    {
        const rec = cfg.mamba_heads != 0;
        const inner = if (rec) cfg.mambaInner() else 0;
        const cd = if (rec) cfg.convDim() else 0;
        const one = rec and cfg.mamba_dt_rank != 0;
        const rank = if (one) cfg.mamba_dt_rank else 0;
        return .{
            .proj = try a.alloc(f32, n * if (rec) inRows(cfg) else 0),
            .xbc = try a.alloc(f32, n * cd),
            .y = try a.alloc(f32, n * inner),
            .xdb = try a.alloc(f32, if (one) n * (rank + 2 * cfg.mamba_state) else 0),
            .dt_in = try a.alloc(f32, n * rank),
            .dt = try a.alloc(f32, if (one) n * inner else 0),
        };
    }
};

/// Rows of the input projection, and where the convolution's channels start in them.
fn inRows(cfg: Config) usize
{
    if (cfg.mamba_dt_rank != 0)
    {
        return 2 * cfg.mambaInner();
    }
    return cfg.mambaInner() + cfg.convDim() + cfg.mamba_heads;
}

fn convAt(cfg: Config) usize
{
    return if (cfg.mamba_dt_rank != 0) 0 else cfg.mambaInner();
}

/// Runs one Mamba layer on `n` tokens of `x`, moving `state` on, and writes its output to `out`.
/// On a GPU that can read the state at `state_dev`, a Mamba-2 layer runs there.
pub fn run(b: *const Buffers, cfg: Config, w: Weights, state: []f32, state_dev: u64, x: []const f32, n: usize, out: []f32, scratch: []f32) void
{
    if (cfg.mamba_dt_rank != 0)
    {
        run1(b, cfg, w, state, x, n, out, scratch);
        return;
    }
    if (olmoe.gpu_mamba) |onGpu|
    {
        if (state_dev != 0 and onGpu(.{ .cfg = cfg, .w = w, .state_dev = state_dev, .x = x, .n = n, .out = out }))
        {
            scale(out[0 .. n * cfg.d_model], w.out_scale);
            return;
        }
    }
    const inner = cfg.mambaInner();
    const cd = cfg.convDim();
    const rows = inner + cd + cfg.mamba_heads;
    const proj = b.proj[0 .. n * rows];
    const xbc = b.xbc[0 .. n * cd];
    const y = b.y[0 .. n * inner];
    w.in.matmul(x, n, proj, scratch);
    scale(proj, w.in_scale);
    const held = cfg.ssm_conv - 1;
    const conv_state = state[0 .. held * cd];
    const heads = state[conv_state.len..];
    const threads = olmoe.cpuThreads();
    const token_threads = if (n >= olmoe.parallel_tokens) threads else 1;
    pool.parallelFor(token_threads, n, Conv{ .cfg = cfg, .w = w, .state = conv_state, .proj = proj, .out = xbc }, Conv.run);
    shift(cfg, conv_state, proj, n);
    pool.parallelFor(threads, cfg.mamba_heads, Scan{ .cfg = cfg, .w = w, .heads = heads, .proj = proj, .xbc = xbc, .y = y, .n = n }, Scan.run);
    pool.parallelFor(token_threads, n, Norm{ .cfg = cfg, .w = w, .proj = proj, .y = y }, Norm.run);
    w.out.matmul(y, n, out, scratch);
    scale(out[0 .. n * cfg.d_model], w.out_scale);
}

fn scale(v: []f32, s: f32) void
{
    if (s == 1)
    {
        return;
    }
    for (v) |*e|
    {
        e.* *= s;
    }
}

/// Tokens `first` to `end` of the causal convolution and its SiLU; the state holds the inputs
/// before the new ones and is moved on afterwards by `shift`.
const Conv = struct {
    cfg: Config,
    w: Weights,
    state: []const f32,
    proj: []const f32,
    out: []f32,

    fn run(self: Conv, first: usize, end: usize) void
    {
        const kw = self.cfg.ssm_conv;
        const cd = self.cfg.convDim();
        const at = convAt(self.cfg);
        const rows = inRows(self.cfg);
        const held = kw - 1;
        for (first..end) |t|
        {
            const o = self.out[t * cd ..][0..cd];
            @memcpy(o, self.w.conv_b);
            for (0..kw) |j|
            {
                const i = t + j;
                const in = if (i < held) self.state[i * cd ..][0..cd] else self.proj[(i - held) * rows + at ..][0..cd];
                for (o, in, 0..) |*e, v, c|
                {
                    e.* += self.w.conv[c * kw + j] * v;
                }
            }
            for (o) |*e|
            {
                e.* = olmoe.silu(e.*);
            }
        }
    }
};

/// The new convolution state: the last inputs of the old state followed by the `n` new tokens'.
fn shift(cfg: Config, state: []f32, proj: []const f32, n: usize) void
{
    const cd = cfg.convDim();
    const at = convAt(cfg);
    const rows = inRows(cfg);
    const held = cfg.ssm_conv - 1;
    for (0..held) |r|
    {
        const i = n + r;
        const src = if (i < held) state[i * cd ..][0..cd] else proj[(i - held) * rows + at ..][0..cd];
        @memcpy(state[r * cd ..][0..cd], src);
    }
}

/// Heads `first` to `end`, token by token: decay the state, take in the input through B, read it out through C.
const Scan = struct {
    cfg: Config,
    w: Weights,
    heads: []f32,
    proj: []const f32,
    xbc: []const f32,
    y: []f32,
    n: usize,

    fn run(self: Scan, first: usize, end: usize) void
    {
        const cfg = self.cfg;
        const p_dim = cfg.mamba_dim;
        const ns = cfg.mamba_state;
        const inner = cfg.mambaInner();
        const cd = cfg.convDim();
        const rows = inner + cd + cfg.mamba_heads;
        const per_group = cfg.mamba_heads / cfg.mamba_groups;
        // Nemotron-H's own code floors the step size in its chunked scan, but not in its one-token update.
        const dt_min = if (self.n > 1) cfg.mamba_dt_min else 0;
        for (first..end) |h|
        {
            const s = self.heads[h * p_dim * ns ..][0 .. p_dim * ns];
            const g = h / per_group;
            for (0..self.n) |t|
            {
                var dt = olmoe.softplus(self.proj[t * rows + inner + cd + h] + self.w.dt_bias[h]);
                if (dt < dt_min)
                {
                    dt = dt_min;
                }
                const decay = @exp(dt * self.w.a[h]);
                const row = self.xbc[t * cd ..][0..cd];
                const xh = row[h * p_dim ..][0..p_dim];
                const bv = row[inner + g * ns ..][0..ns];
                const cv = row[inner + cfg.mamba_groups * ns + g * ns ..][0..ns];
                const yh = self.y[t * inner + h * p_dim ..][0..p_dim];
                for (0..p_dim) |p|
                {
                    const sp = s[p * ns ..][0..ns];
                    const dx = dt * xh[p];
                    var acc: f32 = 0;
                    for (sp, bv, cv) |*e, bb, cc|
                    {
                        e.* = e.* * decay + dx * bb;
                        acc += e.* * cc;
                    }
                    yh[p] = acc + self.w.d[h] * xh[p];
                }
            }
        }
    }
};

/// Tokens `first` to `end`: the output times SiLU of the gate, RMS-normalized over each group.
const Norm = struct {
    cfg: Config,
    w: Weights,
    proj: []const f32,
    y: []f32,

    fn run(self: Norm, first: usize, end: usize) void
    {
        const cfg = self.cfg;
        const inner = cfg.mambaInner();
        const rows = inner + cfg.convDim() + cfg.mamba_heads;
        const size = inner / cfg.mamba_groups;
        for (first..end) |t|
        {
            const z = self.proj[t * rows ..][0..inner];
            const v = self.y[t * inner ..][0..inner];
            for (v, z) |*e, zz|
            {
                e.* *= olmoe.silu(zz);
            }
            for (0..cfg.mamba_groups) |g|
            {
                const part = v[g * size ..][0..size];
                var ss: f32 = 0;
                for (part) |e|
                {
                    ss += e * e;
                }
                const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(size)) + cfg.eps);
                for (part, self.w.norm[g * size ..][0..size]) |*e, nw|
                {
                    e.* = e.* * inv * nw;
                }
            }
        }
    }
};

/// Mamba-1 (Jamba): the convolution over the inputs, the step size, B and C from them, each RMS-normalized,
/// then one state per channel, its output gated by SiLU of the gate.
fn run1(b: *const Buffers, cfg: Config, w: Weights, state: []f32, x: []const f32, n: usize, out: []f32, scratch: []f32) void
{
    const inner = cfg.mambaInner();
    const rank = cfg.mamba_dt_rank;
    const xw = rank + 2 * cfg.mamba_state;
    const proj = b.proj[0 .. n * 2 * inner];
    const xc = b.xbc[0 .. n * inner];
    const y = b.y[0 .. n * inner];
    const xdb = b.xdb[0 .. n * xw];
    const dt_in = b.dt_in[0 .. n * rank];
    const dt = b.dt[0 .. n * inner];
    w.in.matmul(x, n, proj, scratch);
    const held = cfg.ssm_conv - 1;
    const conv_state = state[0 .. held * inner];
    const channels = state[conv_state.len..];
    const threads = olmoe.cpuThreads();
    const token_threads = if (n >= olmoe.parallel_tokens) threads else 1;
    pool.parallelFor(token_threads, n, Conv{ .cfg = cfg, .w = w, .state = conv_state, .proj = proj, .out = xc }, Conv.run);
    shift(cfg, conv_state, proj, n);
    w.x.matmul(xc, n, xdb, scratch);
    for (0..n) |t|
    {
        const row = xdb[t * xw ..][0..xw];
        rms(row[0..rank], w.dt_norm, cfg.eps);
        rms(row[rank..][0..cfg.mamba_state], w.b_norm, cfg.eps);
        rms(row[rank + cfg.mamba_state ..][0..cfg.mamba_state], w.c_norm, cfg.eps);
        @memcpy(dt_in[t * rank ..][0..rank], row[0..rank]);
    }
    w.dt.matmul(dt_in, n, dt, scratch);
    pool.parallelFor(threads, inner, Scan1{ .cfg = cfg, .w = w, .state = channels, .proj = proj, .xc = xc, .xdb = xdb, .dt = dt, .y = y, .n = n }, Scan1.run);
    w.out.matmul(y, n, out, scratch);
}

fn rms(v: []f32, weight: []const f32, eps: f32) void
{
    var ss: f32 = 0;
    for (v) |e|
    {
        ss += e * e;
    }
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(v.len)) + eps);
    for (v, weight) |*e, wv|
    {
        e.* = wv * (e.* * inv);
    }
}

/// Channels `first` to `end`, token by token: each state decays by its own rate, takes in the input through B,
/// and is read out through C.
const Scan1 = struct {
    cfg: Config,
    w: Weights,
    state: []f32,
    proj: []const f32,
    xc: []const f32,
    xdb: []const f32,
    dt: []const f32,
    y: []f32,
    n: usize,

    fn run(self: Scan1, first: usize, end: usize) void
    {
        const inner = self.cfg.mambaInner();
        const ns = self.cfg.mamba_state;
        const rank = self.cfg.mamba_dt_rank;
        const xw = rank + 2 * ns;
        for (first..end) |c|
        {
            const s = self.state[c * ns ..][0..ns];
            const a = self.w.a[c * ns ..][0..ns];
            for (0..self.n) |t|
            {
                const step = olmoe.softplus(self.dt[t * inner + c] + self.w.dt_bias[c]);
                const xv = self.xc[t * inner + c];
                const bv = self.xdb[t * xw + rank ..][0..ns];
                const cv = self.xdb[t * xw + rank + ns ..][0..ns];
                var acc: f32 = 0;
                for (s, a, bv, cv) |*e, av, bb, cc|
                {
                    e.* = @exp(step * av) * e.* + step * bb * xv;
                    acc += e.* * cc;
                }
                const z = self.proj[t * 2 * inner + inner + c];
                self.y[t * inner + c] = (acc + xv * self.w.d[c]) * olmoe.silu(z);
            }
        }
    }
};
