//! DeepSeek V3 and Kimi K2 (TASK-39, transformers' deepseek_v3, GGUF "deepseek2"),
//! whose layers `olmoe.step` runs with the parts here. Each layer's attention is MLA: keys and
//! values come from one latent per position, plus a small key part shared by every
//! head that rotates (decoupled rope). The cache keeps each position's normalized
//! latent then its rotated key part, and attention runs on them with each head's
//! key and value projections folded in, as llama.cpp does. Routing scores experts
//! by a sigmoid, chooses by score plus a bias among the best groups of experts, and
//! scales the chosen scores; the leading layers are dense and the others add shared
//! experts. DeepSeek V2 (TASK-49) routes by a softmax, its groups ranked by their best
//! probability, and DeepSeek V3.2 adds DSA: an indexer scores every earlier token and each
//! query attends to the best ones (GLM-5.3-Flash's choice with one token per pool).
const std = @import("std");
const olmoe = @import("olmoe.zig");
const glm53 = @import("glm53.zig");
const gguf = @import("gguf.zig");
const loader = @import("loader.zig");
const pool = @import("pool.zig");
const quant = @import("quant.zig");

const Config = olmoe.Config;
const Mat = olmoe.Mat;
const Expert = olmoe.Expert;

/// Widest latent plus rotated part, and most experts and groups, this file handles.
pub const max_row = 2048;
pub const max_experts = 1024;
pub const max_groups = 64;

pub fn config(h: gguf.Header) !Config
{
    const K = struct {
        hh: gguf.Header,
        buf: [128]u8 = undefined,

        fn key(s: *@This(), k: []const u8) []const u8
        {
            // "deepseek2", or "mistral4" for Mistral Large 3 (TASK-48).
            return std.fmt.bufPrint(&s.buf, "{s}.{s}", .{ s.hh.getString("general.architecture").?, k }) catch unreachable;
        }

        fn int(s: *@This(), k: []const u8) !usize
        {
            return @intCast(s.hh.getInt(s.key(k)) orelse
            {
                std.log.err("missing GGUF key {s}", .{s.key(k)});
                return error.MissingKey;
            });
        }

        fn opt(s: *@This(), k: []const u8) ?usize
        {
            return if (s.hh.getInt(s.key(k))) |v| @intCast(v) else null;
        }

        fn float(s: *@This(), k: []const u8, default: ?f32) !f32
        {
            const v = s.hh.get(s.key(k)) orelse return default orelse
            {
                std.log.err("missing GGUF key {s}", .{s.key(k)});
                return error.MissingKey;
            };
            return switch (v) {
                .float => |x| @floatCast(x),
                else => error.MissingKey,
            };
        }
    };
    var g: K = .{ .hh = h };
    const embd = h.tensor("token_embd.weight") orelse return error.MissingTensor;
    const kvr = try g.int("attention.kv_lora_rank");
    const rope = try g.int("rope.dimension_count");
    const d_ff = try g.int("expert_feed_forward_length");
    var cfg: Config = .{
        .layers = try g.int("block_count"),
        .d_model = try g.int("embedding_length"),
        .heads = try g.int("attention.head_count"),
        // The cache keeps one row per position: the latent, then the rotated key part.
        .kv_heads = 1,
        .head_dim = kvr + rope,
        .d_ff = d_ff,
        .experts = try g.int("expert_count"),
        .top_k = try g.int("expert_used_count"),
        .vocab = @intCast(embd.dims[1]),
        .eps = try g.float("attention.layer_norm_rms_epsilon", null),
        .rope_theta = try g.float("rope.freq_base", null),
        .rope_dim = rope,
        .rope_adjacent = true,
        .dense_layers = g.opt("leading_dense_block_count") orelse 0,
        .dense_ff = try g.int("feed_forward_length"),
        .mla_q_rank = g.opt("attention.q_lora_rank") orelse 0,
        .mla_kv_rank = kvr,
        .mla_k = try g.int("attention.key_length_mla"),
        .mla_v = try g.int("attention.value_length_mla"),
        .shared_ff = d_ff * try g.int("expert_shared_count"),
        .route_scale = try g.float("expert_weights_scale", 1),
        .route_groups = g.opt("expert_group_count") orelse 1,
        .route_groups_used = g.opt("expert_group_used_count") orelse 1,
        .route_norm = h.getBool(g.key("expert_weights_norm")) orelse false,
    };
    // A multi-token prediction layer (DeepSeek V3.2's files keep it) is left out.
    cfg.layers -= g.opt("nextn_predict_layers") orelse 0;
    // llama.cpp's expert_gating_func: 2 for DeepSeek V3's sigmoids, else a softmax (Mistral Large 3, DeepSeek V2).
    cfg.router = if ((g.opt("expert_gating_func") orelse 1) == 2) .sigmoid else .softmax;
    cfg.attn_temp = try g.float("attention.temperature_scale", 0);
    if (cfg.attn_temp != 0)
    {
        cfg.attn_temp_len = g.opt("attention.temperature_length") orelse try g.int("rope.scaling.original_context_length");
    }
    cfg.attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.mla_k)));
    if (h.getString(g.key("rope.scaling.type"))) |kind|
    {
        // YaRN as DeepSeek V3 sets it (mscale equal to mscale_all_dim), so cos and sin keep their size.
        if (!std.mem.eql(u8, kind, "yarn"))
        {
            return error.Unsupported;
        }
        const factor = try g.float("rope.scaling.factor", null);
        cfg.yarn = factor;
        cfg.rope_original = try g.int("rope.scaling.original_context_length");
        // The converter stores 0.1 times mscale_all_dim.
        const m = try g.float("rope.scaling.yarn_log_multiplier", 0) * @log(factor) + 1;
        cfg.attn_scale *= m * m;
    }
    if (std.mem.eql(u8, h.getString("general.architecture").?, "deepseek32"))
    {
        // DSA's indexer: every token is a pool of one, and the router's other groups are left out.
        cfg.dsa_heads = try g.int("attention.indexer.head_count");
        cfg.dsa_dim = try g.int("attention.indexer.key_length");
        cfg.dsa_budget = try g.int("attention.indexer.top_k");
        cfg.dsa_pool = 1;
        cfg.route_group_inf = true;
        if (cfg.dsa_heads == 0 or cfg.dsa_heads > glm53.max_dsa_heads or rope > cfg.dsa_dim or cfg.dsa_budget == 0 or cfg.mla_q_rank == 0)
        {
            return error.Unsupported;
        }
    }
    const ok = cfg.dense_layers < cfg.layers and cfg.shared_ff > 0 and
        cfg.experts <= max_experts and cfg.route_groups <= max_groups and
        cfg.route_groups > 0 and cfg.experts % cfg.route_groups == 0 and cfg.route_groups_used <= cfg.route_groups and
        cfg.experts / cfg.route_groups >= 2 and cfg.top_k <= 64 and
        cfg.head_dim <= max_row and rope % 2 == 0 and rope <= cfg.mla_k and
        cfg.mla_k - rope <= max_row and cfg.mla_v <= max_row and
        h.tensor("blk.0.attn_k_b.weight") != null;
    if (!ok)
    {
        // GGUFs with an unsplit attn_kv_b are not handled.
        return error.Unsupported;
    }
    return cfg;
}

/// MLA with decoupled rope: without a query rank `q_b` is the whole query projection.
/// `k_b` holds each head's key projection transposed, `v_b` each head's value projection.
pub const Mla = struct {
    q_a: Mat = Mat.empty,
    q_a_norm: []f32 = &.{},
    q_b: Mat,
    kv_a: Mat,
    kv_a_norm: []f32,
    k_b: Mat,
    v_b: Mat,
    out: Mat,
    /// DeepSeek V3.2's DSA indexer.
    ix: ?Indexer = null,
};

/// DSA's indexer: query heads from the query latent, one key per token with a LayerNorm,
/// and each head's weight from the input.
pub const Indexer = struct {
    q_b: Mat,
    k: Mat,
    k_norm: []f32,
    k_bias: []f32,
    w: Mat,
};

const Tensors = struct {
    h: gguf.Header,
    plan: loader.Plan,
    region: []const u8,
    a: std.mem.Allocator,

    fn info(s: *Tensors, n: []const u8) !gguf.TensorInfo
    {
        return s.h.tensor(n) orelse
        {
            std.log.err("missing tensor {s}", .{n});
            return error.MissingTensor;
        };
    }

    /// `rows` rows of `cols`: the innermost dimension is `cols`, the others multiply to `rows`.
    fn mat(s: *Tensors, n: []const u8, rows: usize, cols: usize) !Mat
    {
        const t = try s.info(n);
        var outer: u64 = 1;
        for (t.dims[1..t.ndim]) |dim|
        {
            outer *= dim;
        }
        if (t.dims[0] != cols or outer != rows)
        {
            std.log.err("{s}: dims {any}, expected {d} rows of {d}", .{ n, t.dims[0..t.ndim], rows, cols });
            return error.BadShape;
        }
        return .{ .format = t.format, .rows = rows, .cols = cols, .bytes = s.plan.locate(s.region, .{ .offset = t.offset, .len = t.bytes }) };
    }

    fn flat(s: *Tensors, n: []const u8, count: usize) ![]f32
    {
        const t = try s.info(n);
        if (t.elements() != count)
        {
            std.log.err("{s}: dims {any}, expected {d} values", .{ n, t.dims[0..t.ndim], count });
            return error.BadShape;
        }
        const out = try s.a.alloc(f32, count);
        try quant.dequantize(t.format, s.plan.locate(s.region, .{ .offset = t.offset, .len = t.bytes }), out);
        return out;
    }

    fn lmat(s: *Tensors, layer: usize, n: []const u8, rows: usize, cols: usize) !Mat
    {
        var b: [96]u8 = undefined;
        return s.mat(std.fmt.bufPrint(&b, "blk.{d}.{s}", .{ layer, n }) catch unreachable, rows, cols);
    }

    fn lflat(s: *Tensors, layer: usize, n: []const u8, count: usize) ![]f32
    {
        var b: [96]u8 = undefined;
        return s.flat(std.fmt.bufPrint(&b, "blk.{d}.{s}", .{ layer, n }) catch unreachable, count);
    }

    fn has(s: *Tensors, layer: usize, n: []const u8) bool
    {
        var b: [96]u8 = undefined;
        return s.h.tensor(std.fmt.bufPrint(&b, "blk.{d}.{s}", .{ layer, n }) catch unreachable) != null;
    }
};

/// Tensor `name` as `rows` rows of `cols` (LongCat's n-gram tables, TASK-53).
pub fn tensorMat(h: gguf.Header, plan: loader.Plan, region: []const u8, name: []const u8, rows: usize, cols: usize) !Mat
{
    var t: Tensors = .{ .h = h, .plan = plan, .region = region, .a = undefined };
    return t.mat(name, rows, cols);
}

/// The non-expert weights, as `olmoe.Weights` (`families.zig` names this for the architecture).
pub fn weights(gpa: std.mem.Allocator, h: gguf.Header, cfg: Config, plan: loader.Plan, region: []const u8) anyerror!olmoe.Weights
{
    var self: olmoe.Weights = .{ .cfg = cfg, .embed = undefined, .layers = undefined, .out_norm = undefined, .head = undefined, .arena = .init(gpa) };
    errdefer self.arena.deinit();
    const a = self.arena.allocator();
    var t: Tensors = .{ .h = h, .plan = plan, .region = region, .a = a };
    const d = cfg.d_model;
    const heads = cfg.heads;
    const kvr = cfg.mla_kv_rank;
    const nope = cfg.mla_k - cfg.rope_dim;
    self.embed = try t.mat("token_embd.weight", cfg.vocab, d);
    self.head = try t.mat("output.weight", cfg.vocab, d);
    self.out_norm = try t.flat("output_norm.weight", d);
    self.layers = try a.alloc(olmoe.Layer, cfg.layers);
    for (self.layers, 0..) |*l, i|
    {
        const dense = !cfg.moeAt(i);
        var parts: Mla = .{
            .q_b = undefined,
            .kv_a = try t.lmat(i, "attn_kv_a_mqa.weight", cfg.head_dim, d),
            .kv_a_norm = try t.lflat(i, "attn_kv_a_norm.weight", kvr),
            .k_b = try t.lmat(i, "attn_k_b.weight", heads * kvr, nope),
            .v_b = try t.lmat(i, "attn_v_b.weight", heads * cfg.mla_v, kvr),
            .out = try t.lmat(i, "attn_output.weight", d, heads * cfg.mla_v),
        };
        const mlp: Expert = if (dense) .{
            .gate = try t.lmat(i, "ffn_gate.weight", cfg.dense_ff, d),
            .up = try t.lmat(i, "ffn_up.weight", cfg.dense_ff, d),
            .down = try t.lmat(i, "ffn_down.weight", d, cfg.dense_ff),
        } else .{
            .gate = try t.lmat(i, "ffn_gate_shexp.weight", cfg.shared_ff, d),
            .up = try t.lmat(i, "ffn_up_shexp.weight", cfg.shared_ff, d),
            .down = try t.lmat(i, "ffn_down_shexp.weight", d, cfg.shared_ff),
        };
        if (cfg.dsa_heads > 0)
        {
            parts.ix = .{
                .q_b = try t.lmat(i, "indexer.attn_q_b.weight", cfg.dsa_heads * cfg.dsa_dim, cfg.mla_q_rank),
                .k = try t.lmat(i, "indexer.attn_k.weight", cfg.dsa_dim, d),
                .k_norm = try t.lflat(i, "indexer.k_norm.weight", cfg.dsa_dim),
                .k_bias = try t.lflat(i, "indexer.k_norm.bias", cfg.dsa_dim),
                .w = try t.lmat(i, "indexer.proj.weight", cfg.dsa_heads, d),
            };
        }
        if (cfg.mla_q_rank > 0)
        {
            parts.q_a = try t.lmat(i, "attn_q_a.weight", cfg.mla_q_rank, d);
            parts.q_a_norm = try t.lflat(i, "attn_q_a_norm.weight", cfg.mla_q_rank);
            parts.q_b = try t.lmat(i, "attn_q_b.weight", heads * cfg.mla_k, cfg.mla_q_rank);
        }
        else
        {
            parts.q_b = try t.lmat(i, "attn_q.weight", heads * cfg.mla_k, d);
        }
        l.* = .{
            .attn_norm = try t.lflat(i, "attn_norm.weight", d),
            .ffn_norm = try t.lflat(i, "ffn_norm.weight", d),
            .router = if (dense) Mat.empty else try t.lmat(i, "ffn_gate_inp.weight", cfg.routerRows(), d),
            .mla_rope = parts,
            .mlp = mlp,
        };
        if (!dense and t.has(i, "exp_probs_b.bias"))
        {
            l.route_bias = try t.lflat(i, "exp_probs_b.bias", cfg.routerRows());
        }
    }
    return self;
}

/// Buffers for one step, sized for `n` tokens.
pub const Buffers = struct {
    qa: []f32,
    q: []f32,
    nope: []f32,
    absorbed: []f32,
    qfull: []f32,
    rows: []f32,
    lsum: []f32,
    att: []f32,
    gather: []f32,
    gather_out: []f32,
    /// DSA: the indexer's queries, keys and head weights, and each token's chosen positions.
    iq: []f32,
    ik: []f32,
    iw: []f32,
    pos: []u32,
    count: []u32,

    pub fn init(a: std.mem.Allocator, cfg: Config, n: usize) !Buffers
    {
        const dsa = cfg.dsa_heads > 0;
        const heads = cfg.heads;
        const kvr = cfg.mla_kv_rank;
        const nope = cfg.mla_k - cfg.rope_dim;
        return .{
            .qa = try a.alloc(f32, n * cfg.mla_q_rank),
            .q = try a.alloc(f32, n * heads * cfg.mla_k),
            .nope = try a.alloc(f32, n * heads * nope),
            .absorbed = try a.alloc(f32, n * heads * kvr),
            .qfull = try a.alloc(f32, n * heads * cfg.head_dim),
            .rows = try a.alloc(f32, n * cfg.head_dim),
            .lsum = try a.alloc(f32, n * heads * kvr),
            .att = try a.alloc(f32, n * heads * cfg.mla_v),
            .gather = try a.alloc(f32, n * @max(nope, kvr)),
            .gather_out = try a.alloc(f32, n * @max(kvr, cfg.mla_v)),
            .iq = try a.alloc(f32, if (dsa) n * cfg.dsa_heads * cfg.dsa_dim else 0),
            .ik = try a.alloc(f32, if (dsa) n * cfg.dsa_dim else 0),
            .iw = try a.alloc(f32, if (dsa) n * cfg.dsa_heads else 0),
            .pos = try a.alloc(u32, if (dsa) n * glm53.choiceStride(cfg) else 0),
            .count = try a.alloc(u32, if (dsa) n else 0),
        };
    }
};

/// One MLA layer on `n` normalized inputs `x` from position `pos0`; each position's
/// latent and rotated key part go into the cache's layer `li`.
pub fn mla(b: *const Buffers, cfg: Config, w: Mla, rope: *const olmoe.Rope, cs: []const f32, sn: []const f32, cache: *olmoe.KvCache, li: usize, x: []const f32, n: usize, pos0: usize, out: []f32, kept: []i32, scratch: []f32) void
{
    const heads = cfg.heads;
    const kvr = cfg.mla_kv_rank;
    const r = cfg.rope_dim;
    const nope = cfg.mla_k - r;
    const row = cfg.head_dim;
    const half = rope.half;
    const eps = if (cfg.mla_eps != 0) cfg.mla_eps else cfg.eps;
    const q = b.q[0 .. n * heads * cfg.mla_k];
    if (cfg.mla_q_rank > 0)
    {
        const qa = b.qa[0 .. n * cfg.mla_q_rank];
        w.q_a.matmul(x, n, qa, scratch);
        for (0..n) |t|
        {
            const v = qa[t * cfg.mla_q_rank ..][0..cfg.mla_q_rank];
            olmoe.rmsnorm(v, w.q_a_norm, eps, v);
        }
        w.q_b.matmul(qa, n, q, scratch);
    }
    else
    {
        w.q_b.matmul(x, n, q, scratch);
    }
    if (cfg.mla_q_scale != 1)
    {
        scale(q, cfg.mla_q_scale);
    }
    const rows = b.rows[0 .. n * row];
    w.kv_a.matmul(x, n, rows, scratch);
    for (0..n) |t|
    {
        const v = rows[t * row ..][0..row];
        olmoe.rmsnorm(v[0..kvr], w.kv_a_norm, eps, v[0..kvr]);
        if (cfg.mla_kv_scale != 1)
        {
            scale(v[0..kvr], cfg.mla_kv_scale);
        }
        rope.applyAt(v[kvr..][0..r], 1, r, cs[t * half ..][0..half], sn[t * half ..][0..half]);
        for (0..heads) |hh|
        {
            const qh = q[(t * heads + hh) * cfg.mla_k ..][0..cfg.mla_k];
            rope.applyAt(qh[nope..][0..r], 1, r, cs[t * half ..][0..half], sn[t * half ..][0..half]);
        }
    }
    cache.store(li, pos0, n, rows, &.{});
    if (w.ix) |ix|
    {
        index(b, cfg, ix, rope, cs, sn, cache, li, x, n, pos0, scratch);
    }
    if (olmoe.gpu_mla) |run|
    {
        if (cfg.attn_temp != 0)
        {
            for (0..n) |t|
            {
                scale(q[t * heads * cfg.mla_k ..][0 .. heads * cfg.mla_k], cfg.queryScale(pos0 + t));
            }
        }
        const dsa: ?olmoe.MlaJob.Dsa = if (w.ix != null) .{ .iq = b.iq, .iw = b.iw, .heads = cfg.dsa_heads, .dim = cfg.dsa_dim, .top = cfg.dsaTop(), .pool = cfg.dsa_pool, .pools_dev = cache.dsaKeysDev(li), .kept = kept } else null;
        if (run(.{ .k_b = w.k_b, .v_b = w.v_b, .out = w.out, .q = q, .y = out, .n = n, .pos0 = pos0, .heads = heads, .k = cfg.mla_k, .rank = kvr, .row = row, .scale = cfg.attn_scale, .cache_dev = cache.rowsDev(li), .dsa = dsa }))
        {
            return;
        }
    }
    const scaled = cfg.attn_temp != 0 and olmoe.gpu_mla != null;
    if (w.ix != null)
    {
        // With pools of one token, the pools are the keys themselves.
        pool.parallelFor(glm53.tokenThreads(n), n, glm53.Choose{ .cfg = cfg, .iq = b.iq, .iw = b.iw, .pools = cache.dsaKeys(li), .pos0 = pos0, .pos = b.pos, .count = b.count, .kept = kept }, glm53.Choose.run);
    }
    for (0..n * heads) |i|
    {
        @memcpy(b.nope[i * nope ..][0..nope], q[i * cfg.mla_k ..][0..nope]);
    }
    // Each head's query against the latent: its key projection folded into the query.
    glm53.perHead(w.k_b, heads, kvr, b.nope, n, b.absorbed, b.gather, b.gather_out, scratch);
    for (0..n * heads) |i|
    {
        const dst = b.qfull[i * row ..][0..row];
        @memcpy(dst[0..kvr], b.absorbed[i * kvr ..][0..kvr]);
        @memcpy(dst[kvr..][0..r], q[i * cfg.mla_k + nope ..][0..r]);
    }
    if (cfg.attn_temp != 0 and !scaled)
    {
        for (0..n) |t|
        {
            const s = cfg.queryScale(pos0 + t);
            for (b.qfull[t * heads * row ..][0 .. heads * row]) |*v|
            {
                v.* *= s;
            }
        }
    }
    const groups = heads / headGroup(heads);
    pool.parallelFor(olmoe.cpuThreads(), n * groups, Attend{ .cfg = cfg, .q = b.qfull, .rows = cache.keysF32(li), .pos0 = pos0, .lsum = b.lsum, .pos = b.pos, .count = b.count }, Attend.run);
    // Each head's weighted latent through its value projection.
    glm53.perHead(w.v_b, heads, cfg.mla_v, b.lsum, n, b.att, b.gather, b.gather_out, scratch);
    w.out.matmul(b.att[0 .. n * heads * cfg.mla_v], n, out, scratch);
}

fn scale(v: []f32, s: f32) void
{
    for (v) |*x|
    {
        x.* *= s;
    }
}

/// DeepSeek V3.2's indexer on `n` tokens: their keys go into the cache's layer `li`, and their
/// queries and head weights into `b.iq` and `b.iw`. The indexer rotates the first rope
/// dimensions of each head as two halves, where MLA rotates adjacent pairs.
fn index(b: *const Buffers, cfg: Config, ix: Indexer, rope: *const olmoe.Rope, cs: []const f32, sn: []const f32, cache: *olmoe.KvCache, li: usize, x: []const f32, n: usize, pos0: usize, scratch: []f32) void
{
    const dim = cfg.dsa_dim;
    const ih = cfg.dsa_heads;
    const half = rope.half;
    var halves = rope.*;
    halves.adjacent = false;
    ix.q_b.matmul(b.qa[0 .. n * cfg.mla_q_rank], n, b.iq[0 .. n * ih * dim], scratch);
    const ik = b.ik[0 .. n * dim];
    ix.k.matmul(x, n, ik, scratch);
    ix.w.matmul(x, n, b.iw[0 .. n * ih], scratch);
    for (0..n) |t|
    {
        const kt = ik[t * dim ..][0..dim];
        glm53.layerNorm(kt, ix.k_norm, ix.k_bias, 1e-6);
        halves.applyAt(kt, 1, dim, cs[t * half ..][0..half], sn[t * half ..][0..half]);
        halves.applyAt(b.iq[t * ih * dim ..][0 .. ih * dim], ih, dim, cs[t * half ..][0..half], sn[t * half ..][0..half]);
    }
    const keys = cache.dsaKeys(li);
    @memcpy(keys[pos0 * dim ..][0 .. n * dim], ik);
}

/// Heads that attend together, reading each cached row once: up to 8.
fn headGroup(heads: usize) usize
{
    var g: usize = 8;
    while (heads % g != 0)
    {
        g /= 2;
    }
    return g;
}

/// Causal attention for work items `first` to `end`, each a token and a group of heads:
/// a softmax over every earlier position per head, then the latents weighted by it into `lsum`.
const Attend = struct {
    cfg: Config,
    q: []const f32,
    rows: []const f32,
    pos0: usize,
    lsum: []f32,
    /// With DSA, each token's chosen positions; empty for all of them.
    pos: []const u32,
    count: []const u32,

    fn run(self: @This(), first: usize, end: usize) void
    {
        const c = self.cfg;
        const heads = c.heads;
        const kvr = c.mla_kv_rank;
        const row = c.head_dim;
        const gs = headGroup(heads);
        const groups = heads / gs;
        const most = self.pos0 + (end - 1) / groups + 1;
        const scores = std.heap.page_allocator.alloc(f32, gs * most) catch @panic("out of memory in MLA attention");
        defer std.heap.page_allocator.free(scores);
        const sparse = self.count.len > 0;
        const stride = if (sparse) glm53.choiceStride(c) else 0;
        for (first..end) |item|
        {
            const t = item / groups;
            const h0 = (item % groups) * gs;
            const chosen: []const u32 = if (sparse) self.pos[t * stride ..][0..self.count[t]] else &.{};
            const len = if (sparse) chosen.len else self.pos0 + t + 1;
            const q = self.q[(t * heads + h0) * row ..][0 .. gs * row];
            var mx: [8]f32 = @splat(-std.math.inf(f32));
            for (0..len) |i|
            {
                const s = if (sparse) chosen[i] else i;
                const r = self.rows[s * row ..][0..row];
                for (0..gs) |g|
                {
                    const sc = olmoe.dot(q[g * row ..][0..row], r) * c.attn_scale;
                    scores[g * most + i] = sc;
                    mx[g] = @max(mx[g], sc);
                }
            }
            var sum: [8]f32 = @splat(0);
            for (0..gs) |g|
            {
                for (scores[g * most ..][0..len]) |*sc|
                {
                    sc.* = @exp(sc.* - mx[g]);
                    sum[g] += sc.*;
                }
            }
            const out = self.lsum[(t * heads + h0) * kvr ..][0 .. gs * kvr];
            @memset(out, 0);
            for (0..len) |i|
            {
                const s = if (sparse) chosen[i] else i;
                const r = self.rows[s * row ..][0..kvr];
                for (0..gs) |g|
                {
                    glm53.axpy(out[g * kvr ..][0..kvr], scores[g * most + i] / sum[g], r);
                }
            }
        }
    }
};

/// Sigmoid scores; the top k by score plus bias among the best groups (each scored by its
/// two best), as transformers does it; their scores renormalized if set, then scaled.
/// GLM-5.3-Flash's router is this with one group.
pub fn route(cfg: Config, bias: []const f32, logits: []f32, n: usize, idx: []u32, wts: []f32, gaps: []f32) void
{
    const k = cfg.top_k;
    const e = cfg.experts;
    const per = e / cfg.route_groups;
    var choice_buf: [max_experts]f32 = undefined;
    var gscore: [max_groups]f32 = undefined;
    var gidx: [max_groups]u32 = undefined;
    var val: [64]f32 = undefined;
    for (0..n) |t|
    {
        const s = logits[t * e ..][0..e];
        const choice = choice_buf[0..e];
        for (s, choice, 0..) |*sv, *cv, ex|
        {
            sv.* = 1.0 / (1.0 + @exp(-sv.*));
            cv.* = sv.* + if (bias.len > 0) bias[ex] else 0;
        }
        if (cfg.route_groups_used < cfg.route_groups)
        {
            for (0..cfg.route_groups) |gi|
            {
                var top2: [2]u32 = undefined;
                var top2v: [2]f32 = undefined;
                olmoe.topK(choice[gi * per ..][0..per], 2, &top2, &top2v);
                gscore[gi] = top2v[0] + top2v[1];
            }
            olmoe.topK(gscore[0..cfg.route_groups], cfg.route_groups_used, gidx[0..cfg.route_groups_used], val[0..cfg.route_groups_used]);
            // Experts outside the chosen groups score 0, as transformers 4.57 has it, or cannot be chosen (DeepSeek V3.2).
            for (0..cfg.route_groups) |gi|
            {
                if (std.mem.indexOfScalar(u32, gidx[0..cfg.route_groups_used], @intCast(gi)) == null)
                {
                    @memset(choice[gi * per ..][0..per], if (cfg.route_group_inf) -std.math.inf(f32) else 0);
                }
            }
        }
        const it = idx[t * k ..][0..k];
        olmoe.topK(choice, k, it, val[0..k]);
        if (gaps.len > 0)
        {
            var next: f32 = -std.math.inf(f32);
            for (choice, 0..) |cv, ex|
            {
                if (cv > next and std.mem.indexOfScalar(u32, it, @intCast(ex)) == null)
                {
                    next = cv;
                }
            }
            gaps[t] = val[k - 1] - next;
        }
        const wt = wts[t * k ..][0..k];
        var sum: f32 = 0;
        for (it, wt) |ex, *wv|
        {
            wv.* = s[ex];
            sum += wv.*;
        }
        for (wt) |*wv|
        {
            if (cfg.route_norm)
            {
                wv.* /= sum + 1e-20;
            }
            wv.* *= cfg.route_scale;
        }
    }
}
