//! Mamba-2 (TASK-50), the state-space mixer of Nemotron-H and Granite 4, on the CPU, written from
//! transformers' mixers. Its state sits in the recurrent-state slots the Gated DeltaNet uses.
const std = @import("std");
const olmoe = @import("olmoe.zig");
const pool = @import("pool.zig");

const Config = olmoe.Config;
const Mat = olmoe.Mat;

/// One Mamba-2 layer's weights, in llama.cpp's layout.
pub const Weights = struct {
    /// Rows: the gate (inner), the convolution's channels (`convDim`), then one step size per head.
    in: Mat,
    /// The convolution's taps, `ssm_conv` per channel, and its bias.
    conv: []const f32,
    conv_b: []const f32,
    dt_bias: []const f32,
    /// Each head's decay rate, as the converter stores it (already negative).
    a: []const f32,
    /// Each head's skip weight.
    d: []const f32,
    /// The gated norm's weight, inner values.
    norm: []const f32,
    out: Mat,
    /// Bolt's NVFP4 projections carry one scale each for their outputs; 1 for none.
    in_scale: f32 = 1,
    out_scale: f32 = 1,
};

/// Buffers for one step of `n` tokens.
pub const Buffers = struct {
    proj: []f32,
    xbc: []f32,
    y: []f32,

    pub fn init(a: std.mem.Allocator, cfg: Config, n: usize) !Buffers
    {
        const rec = cfg.mamba_heads != 0;
        const inner = if (rec) cfg.mambaInner() else 0;
        const cd = if (rec) cfg.convDim() else 0;
        const heads = if (rec) cfg.mamba_heads else 0;
        return .{
            .proj = try a.alloc(f32, n * (inner + cd + heads)),
            .xbc = try a.alloc(f32, n * cd),
            .y = try a.alloc(f32, n * inner),
        };
    }
};

/// Runs one Mamba-2 layer on `n` tokens of `x`, moving `state` on, and writes its output to `out`.
pub fn run(b: *const Buffers, cfg: Config, w: Weights, state: []f32, x: []const f32, n: usize, out: []f32, scratch: []f32) void
{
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
        const inner = self.cfg.mambaInner();
        const rows = inner + cd + self.cfg.mamba_heads;
        const held = kw - 1;
        for (first..end) |t|
        {
            const o = self.out[t * cd ..][0..cd];
            @memcpy(o, self.w.conv_b);
            for (0..kw) |j|
            {
                const i = t + j;
                const in = if (i < held) self.state[i * cd ..][0..cd] else self.proj[(i - held) * rows + inner ..][0..cd];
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
    const inner = cfg.mambaInner();
    const rows = inner + cd + cfg.mamba_heads;
    const held = cfg.ssm_conv - 1;
    for (0..held) |r|
    {
        const i = n + r;
        const src = if (i < held) state[i * cd ..][0..cd] else proj[(i - held) * rows + inner ..][0..cd];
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
