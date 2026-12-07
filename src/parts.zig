//! Part tests (TASK-47). Each layer's attention block (GQA with its variants, Gated DeltaNet, KDA,
//! both MLAs, Mamba-2, Mamba-1), router, routed experts, shared experts and dense block of the converter tiny models
//! runs alone on transformers' input to it and is compared with transformers' output, from
//! tools/ref/ref_parts.py. The parts run through `step`, whose `dump` hook swaps in each part's
//! input, so no error carries from one part to the next. parts_gpu.zig runs the same on the GPU.
//!
//! Each model runs in three schedules: all tokens in one step, then one token as a decode step,
//! and chunks of 5, 8 and 11, which carry the cache and recurrent state between steps.
const std = @import("std");
const olmoe = @import("olmoe.zig");
const gguf = @import("gguf.zig");
const loader = @import("loader.zig");
const tfref = @import("tfref.zig");

/// Largest difference allowed from transformers, over the larger of 1 and the reference's largest
/// magnitude: float32 sums in another order, over 24 tokens.
pub const tolerance = struct {
    pub const attention = 2e-5;
    pub const ffn = 2e-5;
    pub const router_w = 1e-5;
};

pub const max_layers = 8;
pub const Part = enum { attention, dense, router, routed, shared, ffn, parallel };
pub const schedules = [_][]const u8{ "one step", "then decode", "chunks" };

/// One schedule's outputs: each layer's parts over every token.
pub const Outputs = struct {
    attn: [max_layers][]f32,
    routed: [max_layers][]f32,
    mlp: [max_layers][]f32,
    router_w: [max_layers][]f32,
    idx: [max_layers][]u32,
    /// Arctic's dense block beside the MoE block, where a layer has one.
    par: [max_layers][]f32,
};

/// A converter tiny model, loaded, with its part fixture.
pub const Model = struct {
    stem: []const u8,
    file: []align(64) u8,
    h: gguf.Header,
    cfg: olmoe.Config,
    m: loader.Model,
    plan: loader.Plan,
    w: olmoe.Weights,
    local: olmoe.LocalExperts,
    ref: tfref.File,
    tokens: []u32,
    T: usize,

    /// Loads `stem`.gguf and `stem`.parts.tfref; `a` holds what lives as long as the model.
    pub fn init(self: *Model, gpa: std.mem.Allocator, a: std.mem.Allocator, comptime stem: []const u8) !void
    {
        const embedded = @embedFile(stem ++ ".gguf");
        self.stem = stem;
        self.file = try gpa.alignedAlloc(u8, .fromByteUnits(64), embedded.len);
        errdefer gpa.free(self.file);
        @memcpy(self.file, embedded);
        self.h = try gguf.parse(gpa, self.file, self.file.len);
        errdefer self.h.deinit(gpa);
        self.cfg = try olmoe.Config.fromGguf(self.h);
        self.m = try loader.Model.fromGguf(gpa, self.h);
        errdefer self.m.deinit(gpa);
        var whole = [_]loader.Range{.{ .offset = 0, .len = self.file.len }};
        self.plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, self.file.len);
        errdefer self.plan.deinit(gpa);
        self.w = try olmoe.Weights.init(gpa, self.h, self.cfg, self.plan, self.file);
        errdefer self.w.deinit();
        var owned: [64]bool = @splat(true);
        self.local = try olmoe.LocalExperts.init(a, self.cfg, self.m, owned[0..self.cfg.experts], self.plan, self.file);
        self.ref = try tfref.File.parse(@embedFile(stem ++ ".parts.tfref"));
        const conf = (try self.ref.get("config")).i32s();
        self.T = @intCast(conf[0]);
        if (@as(usize, @intCast(conf[1])) != self.cfg.layers or self.cfg.layers > max_layers)
        {
            return error.TestFixtureMismatch;
        }
        self.tokens = try a.alloc(u32, self.T);
        for (self.tokens, (try self.ref.get("tokens")).i32s()) |*t, id|
        {
            t.* = @intCast(id);
        }
    }

    pub fn deinit(self: *Model, gpa: std.mem.Allocator) void
    {
        self.local.deinit();
        self.w.deinit();
        self.plan.deinit(gpa);
        self.m.deinit(gpa);
        self.h.deinit(gpa);
        gpa.free(self.file);
    }

    fn fixture(self: *const Model, comptime fmt: []const u8, l: usize) ?tfref.Tensor
    {
        var buf: [64]u8 = undefined;
        return self.ref.get(std.fmt.bufPrint(&buf, fmt, .{l}) catch return null) catch null;
    }

    /// Runs every schedule, each from an empty cache.
    pub fn run(self: *Model, gpa: std.mem.Allocator, a: std.mem.Allocator) ![schedules.len]Outputs
    {
        const cfg = self.cfg;
        const T = self.T;
        const d = cfg.d_model;
        const k = cfg.top_k;
        const layers = cfg.layers;
        var p: Probe = .{ .d = d, .k = k };
        for (0..layers) |l|
        {
            // A Nemotron-H layer (TASK-50) has only one of the two.
            p.attn_x[l] = if (self.fixture("layer{d}.attn.x", l)) |t| t.f32s() else &.{};
            p.ffn_x[l] = if (self.fixture("layer{d}.ffn.x", l)) |t| t.f32s() else &.{};
            p.par_x[l] = if (self.fixture("layer{d}.par.x", l)) |t| t.f32s() else &.{};
        }
        probe = &p;
        defer probe = null;
        olmoe.dump = hook;
        defer olmoe.dump = null;
        const steps = [schedules.len][]const usize{ &.{T}, &.{ T - 1, 1 }, &.{ 5, 8, T - 13 } };
        const topk = try a.alloc(u32, T * layers * k);
        const logits = try a.alloc(f32, cfg.vocab);
        var all: [schedules.len]Outputs = undefined;
        for (&all, steps) |*o, plan|
        {
            for (0..layers) |l|
            {
                o.attn[l] = try a.alloc(f32, T * d);
                o.routed[l] = try a.alloc(f32, T * d);
                o.mlp[l] = try a.alloc(f32, T * d);
                o.router_w[l] = try a.alloc(f32, T * k);
                o.idx[l] = try a.alloc(u32, T * k);
                o.par[l] = try a.alloc(f32, if (p.par_x[l].len > 0) T * d else 0);
            }
            p.out = o;
            var cache = try olmoe.KvCache.init(gpa, cfg, T);
            defer cache.deinit(gpa);
            p.first = 0;
            for (plan) |n|
            {
                p.n = n;
                const trace: olmoe.Trace = .{ .hidden = &.{}, .topk = topk[0 .. layers * n * k] };
                try olmoe.step(gpa, &self.w, self.local.moe(), &cache, self.tokens[p.first..][0..n], logits, trace);
                for (0..layers) |l|
                {
                    @memcpy(o.idx[l][p.first * k ..][0 .. n * k], topk[l * n * k ..][0 .. n * k]);
                }
                p.first += n;
            }
        }
        return all;
    }

    /// Checks each schedule's parts against transformers', with the tolerances above times `slack`.
    pub fn checkRef(self: *const Model, a: std.mem.Allocator, outs: []const Outputs, label: []const u8, slack: f32) !void
    {
        const T = self.T;
        const d = self.cfg.d_model;
        for (outs, schedules) |o, sc|
        {
            for (0..self.cfg.layers) |l|
            {
                if (self.fixture("layer{d}.attn.y", l)) |t|
                {
                    try self.check(label, sc, .attention, l, o.attn[l], t.f32s(), tolerance.attention * slack);
                }
                if (self.fixture("layer{d}.par.y", l)) |t|
                {
                    try self.check(label, sc, .parallel, l, o.par[l], t.f32s(), tolerance.ffn * slack);
                }
                const want_ffn = (self.fixture("layer{d}.ffn.y", l) orelse continue).f32s();
                if (self.fixture("layer{d}.ffn.dense", l) != null)
                {
                    try self.check(label, sc, .dense, l, o.mlp[l], want_ffn, tolerance.ffn * slack);
                    continue;
                }
                try self.checkRouter(label, sc, l, o.idx[l], o.router_w[l], tolerance.router_w * slack);
                const want_routed = self.fixture("layer{d}.ffn.routed", l).?.f32s();
                try self.check(label, sc, .routed, l, o.routed[l], want_routed, tolerance.ffn * slack);
                if (self.fixture("layer{d}.ffn.shared", l) != null)
                {
                    // The gated shared experts' part of the block's output.
                    const got = try a.alloc(f32, T * d);
                    const want = try a.alloc(f32, T * d);
                    for (got, want, o.mlp[l], o.routed[l], want_ffn, want_routed) |*g, *wv, mo, ro, y, r|
                    {
                        g.* = mo - ro;
                        wv.* = y - r;
                    }
                    try self.check(label, sc, .shared, l, got, want, tolerance.ffn * slack);
                }
                try self.check(label, sc, .ffn, l, o.mlp[l], want_ffn, tolerance.ffn * slack);
            }
        }
    }

    fn check(self: *const Model, label: []const u8, schedule: []const u8, part: Part, layer: usize, got: []const f32, want: []align(1) const f32, tol: f32) !void
    {
        const err = relErr(got, want);
        if (report())
        {
            std.debug.print("parts: {s} {s} {s} layer {d} {s}: {e:.2}\n", .{ self.stem, label, schedule, layer, @tagName(part), err });
        }
        if (!(err <= tol))
        {
            std.debug.print("parts: {s}, {s}, {s}, layer {d}, {s}: off by {e:.3} of its scale, over {e:.1}\n", .{ self.stem, label, schedule, layer, @tagName(part), err, tol });
            return error.TestPartMismatch;
        }
    }

    /// Each token's experts, as a set, and their weights where the fixture has them.
    fn checkRouter(self: *const Model, label: []const u8, schedule: []const u8, l: usize, idx: []const u32, wts: []const f32, tol: f32) !void
    {
        const k = self.cfg.top_k;
        const want_idx = self.fixture("layer{d}.ffn.idx", l).?.i32s();
        const want_w: ?[]align(1) const f32 = if (self.fixture("layer{d}.ffn.w", l)) |t| t.f32s() else null;
        const Pair = struct { e: u32, w: f32 };
        var worst: f32 = 0;
        for (0..self.T) |t|
        {
            var pairs: [64]Pair = undefined;
            for (0..k) |j|
            {
                pairs[j] = .{ .e = idx[t * k + j], .w = wts[t * k + j] };
            }
            std.mem.sort(Pair, pairs[0..k], {}, struct {
                fn lt(_: void, x: Pair, y: Pair) bool
                {
                    return x.e < y.e;
                }
            }.lt);
            for (0..k) |j|
            {
                if (pairs[j].e != @as(u32, @intCast(want_idx[t * k + j])))
                {
                    std.debug.print("parts: {s}, {s}, {s}, layer {d}, router: token {d} chose expert {d} where transformers chose {d}\n", .{ self.stem, label, schedule, l, t, pairs[j].e, want_idx[t * k + j] });
                    return error.TestPartMismatch;
                }
                if (want_w) |ww|
                {
                    worst = @max(worst, @abs(pairs[j].w - ww[t * k + j]));
                }
            }
        }
        if (report())
        {
            if (want_w == null)
            {
                // transformers keeps these weights inside the block, so the routed experts' sum checks them.
                std.debug.print("parts: {s} {s} {s} layer {d} router: same choices\n", .{ self.stem, label, schedule, l });
            }
            else
            {
                std.debug.print("parts: {s} {s} {s} layer {d} router: {e:.2}\n", .{ self.stem, label, schedule, l, worst });
            }
        }
        if (!(worst <= tol))
        {
            std.debug.print("parts: {s}, {s}, {s}, layer {d}, router weights: off by {e:.3}, over {e:.1}\n", .{ self.stem, label, schedule, l, worst, tol });
            return error.TestPartMismatch;
        }
    }

    /// The largest relative difference between two runs over every part, schedule and layer, with
    /// the same expert choices required; `exact` reports each part that is not bit for bit the same.
    pub fn compare(self: *const Model, x: []const Outputs, y: []const Outputs, label: []const u8, exact: bool) !f32
    {
        var worst: f32 = 0;
        for (x, y, schedules) |ox, oy, sc|
        {
            for (0..self.cfg.layers) |l|
            {
                const pairs = [_]struct { part: Part, a: []const f32, b: []const f32 }{
                    .{ .part = .attention, .a = ox.attn[l], .b = oy.attn[l] },
                    .{ .part = .routed, .a = ox.routed[l], .b = oy.routed[l] },
                    .{ .part = .router, .a = ox.router_w[l], .b = oy.router_w[l] },
                    .{ .part = .ffn, .a = ox.mlp[l], .b = oy.mlp[l] },
                    .{ .part = .parallel, .a = ox.par[l], .b = oy.par[l] },
                };
                if (!std.mem.eql(u32, ox.idx[l], oy.idx[l]))
                {
                    std.debug.print("parts: {s}, {s}, {s}, layer {d}: the two runs chose different experts\n", .{ self.stem, label, sc, l });
                    return error.TestPartMismatch;
                }
                for (pairs) |pr|
                {
                    const err = relErr(pr.a, pr.b);
                    worst = @max(worst, err);
                    if (exact and !std.mem.eql(u8, std.mem.sliceAsBytes(pr.a), std.mem.sliceAsBytes(pr.b)))
                    {
                        std.debug.print("parts: {s}, {s}, {s}, layer {d}, {s}: two runs differ by {e:.2}\n", .{ self.stem, label, sc, l, @tagName(pr.part), err });
                    }
                }
            }
        }
        return worst;
    }
};

/// The fixture's inputs the hook swaps in, and where it keeps the engine's outputs.
const Probe = struct {
    d: usize,
    k: usize,
    /// The tokens of the current step: rows `first` to `first + n`.
    first: usize = 0,
    n: usize = 0,
    attn_x: [max_layers][]align(1) const f32 = undefined,
    ffn_x: [max_layers][]align(1) const f32 = undefined,
    par_x: [max_layers][]align(1) const f32 = undefined,
    out: *Outputs = undefined,
};

var probe: ?*Probe = null;

fn hook(name: []const u8, layer: usize, data: []f32) void
{
    const p = probe orelse return;
    const rows = p.first * p.d;
    const width = p.n * p.d;
    if (std.mem.eql(u8, name, "attn_in"))
    {
        @memcpy(data[0..width], p.attn_x[layer][rows..][0..width]);
    }
    else if (std.mem.eql(u8, name, "mlp_in"))
    {
        @memcpy(data[0..width], p.ffn_x[layer][rows..][0..width]);
    }
    else if (std.mem.eql(u8, name, "par_in"))
    {
        @memcpy(data[0..width], p.par_x[layer][rows..][0..width]);
    }
    else if (std.mem.eql(u8, name, "par_out"))
    {
        @memcpy(p.out.par[layer][rows..][0..width], data[0..width]);
    }
    else if (std.mem.eql(u8, name, "attn_out"))
    {
        @memcpy(p.out.attn[layer][rows..][0..width], data[0..width]);
    }
    else if (std.mem.eql(u8, name, "routed_out"))
    {
        @memcpy(p.out.routed[layer][rows..][0..width], data[0..width]);
    }
    else if (std.mem.eql(u8, name, "mlp_out"))
    {
        @memcpy(p.out.mlp[layer][rows..][0..width], data[0..width]);
    }
    else if (std.mem.eql(u8, name, "router_w"))
    {
        @memcpy(p.out.router_w[layer][p.first * p.k ..][0 .. p.n * p.k], data[0 .. p.n * p.k]);
    }
}

/// The largest difference between `got` and `want`, over the larger of 1 and `want`'s largest magnitude.
fn relErr(got: []const f32, want: anytype) f32
{
    var scale: f32 = 1;
    for (want) |v|
    {
        scale = @max(scale, @abs(v));
    }
    var worst: f32 = 0;
    for (got, want) |x, y|
    {
        if (!std.math.isFinite(x) or !std.math.isFinite(y))
        {
            return std.math.inf(f32);
        }
        worst = @max(worst, @abs(x - y));
    }
    return worst / scale;
}

pub fn report() bool
{
    return if (@import("plat.zig").env("TF_PARTS_REPORT")) |v| v.len > 0 and v[0] == '1' else false;
}

/// The converter tiny model of every family; parts_gpu.zig adds the GPU-shaped ones.
pub const stems = .{ "olmoe_conv", "qwen2_moe_conv", "qwen3_moe_conv", "mixtral_conv", "deepseek_v3_conv", "gpt_oss_conv", "qwen3_5_moe_conv", "qwen4_exp_conv", "glm5_next_conv", "dots1_conv", "glm4_moe_conv", "glm4_moe_47_conv", "qwen3_next_conv", "minimax_m2_conv", "hunyuan_v1_moe_conv", "ernie4_5_moe_conv", "mistral4_conv", "bailing_moe_v2_conv", "granitemoe_conv", "dbrx_conv", "phimoe_conv", "grok-1_conv", "grok-2_conv", "arctic_conv", "deepseek_v2_conv", "deepseek_v32_conv", "nemotron_h_moe_conv", "nemotron_h_puzzle_conv", "granitemoehybrid_conv", "llama4_conv", "jamba_conv", "longcat_flash_conv", "longcat_flash_ngram_conv", "minimax_m1_conv" };

test "each part of every family matches transformers' module on its own inputs (tools/ref/ref_parts.py)"
{
    const gpa = std.testing.allocator;
    inline for (stems) |stem|
    {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var model: Model = undefined;
        try model.init(gpa, arena.allocator(), stem);
        defer model.deinit(gpa);
        const outs = try model.run(gpa, arena.allocator());
        model.checkRef(arena.allocator(), &outs, "cpu", 1) catch |err|
        {
            std.debug.print("{s}: {s}\n", .{ stem, @errorName(err) });
            return err;
        };
    }
}
