//! Lightning attention (TASK-53, MiniMax-M1 and MiniMax-Text-01, transformers' minimax, GGUF
//! "minimax-01"): a linear attention whose state decays by a fixed rate per head and layer.
//! Each head keeps one matrix of key-value products; a token's output is its query times that
//! matrix, after the token's own key and value are added. The heads' outputs are normalized
//! together, gated by a sigmoid of the input, and projected back to the model's width.
const std = @import("std");
const olmoe = @import("olmoe.zig");
const pool = @import("pool.zig");

const Config = olmoe.Config;
const Mat = olmoe.Mat;

/// The output norm's epsilon: transformers builds it with its default, not the model's.
pub const norm_eps = 1e-6;

pub const Weights = struct {
    /// Each head's query, key and value rows, head after head.
    qkv: Mat,
    gate: Mat,
    norm: []f32,
    out: Mat,
};

pub const Buffers = struct {
    qkv: []f32,
    o: []f32,
    g: []f32,

    pub fn init(a: std.mem.Allocator, cfg: Config, n: usize) !Buffers
    {
        const inner = if (cfg.lightning) cfg.qDim() else 0;
        return .{
            .qkv = try a.alloc(f32, 3 * n * inner),
            .o = try a.alloc(f32, n * inner),
            .g = try a.alloc(f32, n * inner),
        };
    }
};

/// Head `h`'s decay rate in `layer`: a geometric series over the heads, smaller in later layers.
pub fn slope(cfg: Config, layer: usize, h: usize) f32
{
    const heads: f32 = @floatFromInt(cfg.heads);
    const base = 1.0 / std.math.pow(f32, 2, 8 / heads);
    const l: f64 = @floatFromInt(layer);
    const last: f64 = @floatFromInt(cfg.layers - 1);
    const factor: f32 = @floatCast(1 - l / (last + 1e-5) + 1e-5);
    return std.math.pow(f32, base, @floatFromInt(h + 1)) * factor;
}

const Heads = struct {
    cfg: Config,
    layer: usize,
    qkv: []const f32,
    state: []f32,
    o: []f32,
    n: usize,

    fn run(self: @This(), first: usize, end: usize) void
    {
        const dim = self.cfg.head_dim;
        const heads = self.cfg.heads;
        for (first..end) |h|
        {
            const decay = @exp(-slope(self.cfg, self.layer, h));
            const kv = self.state[h * dim * dim ..][0 .. dim * dim];
            for (0..self.n) |t|
            {
                const row = self.qkv[(t * heads + h) * 3 * dim ..][0 .. 3 * dim];
                const q = row[0..dim];
                const k = row[dim..][0..dim];
                const v = row[2 * dim ..][0..dim];
                for (0..dim) |i|
                {
                    const r = kv[i * dim ..][0..dim];
                    for (r, v) |*s, vv|
                    {
                        s.* = decay * s.* + k[i] * vv;
                    }
                }
                const o = self.o[(t * heads + h) * dim ..][0..dim];
                @memset(o, 0);
                for (0..dim) |i|
                {
                    const r = kv[i * dim ..][0..dim];
                    for (o, r) |*oo, s|
                    {
                        oo.* += q[i] * s;
                    }
                }
            }
        }
    }
};

/// Runs `layer`'s lightning attention on `n` normalized inputs `x` into `out`, moving `state`
/// (heads x head_dim x head_dim) on past them.
pub fn run(b: *const Buffers, cfg: Config, w: Weights, layer: usize, state: []f32, x: []const f32, n: usize, out: []f32, scratch: []f32) void
{
    const inner = cfg.qDim();
    const qkv = b.qkv[0 .. 3 * n * inner];
    w.qkv.matmul(x, n, qkv, scratch);
    for (qkv) |*v|
    {
        v.* = v.* / (1 + @exp(-v.*));
    }
    const o = b.o[0 .. n * inner];
    pool.parallelFor(@min(olmoe.cpuThreads(), cfg.heads), cfg.heads, Heads{ .cfg = cfg, .layer = layer, .qkv = qkv, .state = state, .o = o, .n = n }, Heads.run);
    const g = b.g[0 .. n * inner];
    w.gate.matmul(x, n, g, scratch);
    for (0..n) |t|
    {
        const ot = o[t * inner ..][0..inner];
        olmoe.rmsnorm(ot, w.norm, norm_eps, ot);
        for (ot, g[t * inner ..][0..inner]) |*v, gv|
        {
            v.* *= 1 / (1 + @exp(-gv));
        }
    }
    w.out.matmul(o, n, out, scratch);
}

test "the slopes follow transformers' minimax" {
    var cfg: Config = .{ .layers = 5, .d_model = 8, .heads = 4, .kv_heads = 4, .head_dim = 2, .d_ff = 4, .experts = 2, .top_k = 1, .vocab = 10, .eps = 1e-5, .rope_theta = 1e4 };
    cfg.lightning = true;
    // Four heads: base 1/4, so head 1 is 1/16; layer 2 of 5 scales by about one half.
    try std.testing.expectApproxEqRel(@as(f32, 0.25 * (1 + 1e-5)), slope(cfg, 0, 0), 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 0.0625 * (1 - 2.0 / (4.0 + 1e-5) + 1e-5)), slope(cfg, 2, 1), 1e-6);
}
