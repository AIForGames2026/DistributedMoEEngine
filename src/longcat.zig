//! LongCat-Flash and LongCat-Flash-Lite (TASK-53, transformers' longcat_flash and Meituan's
//! LongcatFlashNgram, GGUF "longcat-flash-ngram" from InquiringMinds-AI's llama.cpp fork).
//! Each of the model's layers has two MLA blocks, each with its own dense feed-forward block,
//! and one MoE block that reads the first block's input to its feed-forward block. The fork's
//! files split each layer in two: an even block with the first attention, the MoE block and the
//! first dense block (stored as a shared expert), and an odd block with the second attention and
//! dense block. The MoE block's output skips over to the odd block's feed-forward output.
//!
//! The router has rows for zero-compute experts past the real ones: a token that chooses one
//! keeps its input, weighed. MLA scales its query and its normalized latent by fixed factors.
//! Lite adds the n-gram embedding: hashes of each token's last few tokens pick rows of extra
//! tables, which are projected to the model's width and averaged with the token's embedding.
const std = @import("std");
const olmoe = @import("olmoe.zig");
const deepseek = @import("deepseek.zig");
const gguf = @import("gguf.zig");
const loader = @import("loader.zig");
const quant = @import("quant.zig");

const Config = olmoe.Config;
const Mat = olmoe.Mat;

/// Most n-gram tables this file handles.
pub const max_tables = 64;

pub fn config(h: gguf.Header) !Config
{
    var cfg = try deepseek.config(h);
    cfg.name = "LongCat-Flash";
    // DeepSeek's YaRN leaves cos and sin unscaled; its size is in `attn_scale`.
    cfg.yarn_mscale = false;
    var buf: [96]u8 = undefined;
    const arch = h.getString("general.architecture").?;
    const key = struct {
        fn get(b: []u8, a: []const u8, k: []const u8) []const u8
        {
            return std.fmt.bufPrint(b, "{s}.{s}", .{ a, k }) catch unreachable;
        }
    }.get;
    cfg.zero_experts = if (h.getInt(key(&buf, arch, "expert_zero_count"))) |v| @intCast(v) else 0;
    cfg.moe_shortcut = true;
    cfg.shared_ff = cfg.dense_ff;
    if (cfg.mla_q_rank == 0)
    {
        return error.Unsupported;
    }
    cfg.mla_q_scale = @sqrt(@as(f32, @floatFromInt(cfg.d_model)) / @as(f32, @floatFromInt(cfg.mla_q_rank)));
    cfg.mla_kv_scale = @sqrt(@as(f32, @floatFromInt(cfg.d_model)) / @as(f32, @floatFromInt(cfg.mla_kv_rank)));
    // transformers builds these norms with its default, not the model's.
    cfg.mla_eps = 1e-6;
    // Even blocks have the MoE block, odd ones a dense block, and the MoE block's output waits for the odd block.
    cfg.hybrid = true;
    if (cfg.layers % 2 != 0 or cfg.layers > 256 or cfg.routerRows() > deepseek.max_experts)
    {
        return error.Unsupported;
    }
    for (0..cfg.layers) |l|
    {
        const one = @as(u256, 1) << @intCast(l);
        cfg.layer_attn |= one;
        if (l % 2 == 0)
        {
            cfg.layer_moe |= one;
        }
        else
        {
            cfg.layer_mlp |= one;
        }
    }
    if (h.getInt(key(&buf, arch, "ngram.neighbor_num"))) |n|
    {
        cfg.name = "LongCat-Flash-Lite";
        cfg.ngram = @intCast(n);
        cfg.ngram_split = @intCast(h.getInt(key(&buf, arch, "ngram.split_num")) orelse return error.MissingKey);
        const ratio: u64 = @intCast(h.getInt(key(&buf, arch, "ngram.vocab_size_ratio")) orelse return error.MissingKey);
        cfg.ngram_base = ratio * cfg.vocab;
        // Meituan's n-grams start over after its end-of-text token, which its config sets to 2.
        cfg.ngram_eos = @intCast(h.getInt("tokenizer.ggml.eos_token_id") orelse 2);
        if (cfg.ngram < 2 or cfg.ngram_split == 0 or cfg.ngramTables() > max_tables or cfg.d_model % cfg.ngramTables() != 0 or cfg.ngram_base == 0)
        {
            return error.Unsupported;
        }
    }
    return cfg;
}

/// The non-expert weights: DeepSeek's layout with the zero-compute rows on the router, plus the n-gram tables.
pub fn weights(gpa: std.mem.Allocator, h: gguf.Header, cfg: Config, plan: loader.Plan, region: []const u8) anyerror!olmoe.Weights
{
    var self = try deepseek.weights(gpa, h, cfg, plan, region);
    errdefer self.deinit();
    if (cfg.ngram == 0)
    {
        return self;
    }
    const a = self.arena.allocator();
    const tables = cfg.ngramTables();
    const dim = cfg.d_model / tables;
    self.ngram_tables = try a.alloc(Mat, tables);
    self.ngram_projs = try a.alloc(Mat, tables);
    self.ngram_at = try a.alloc(u64, tables);
    for (0..tables) |j|
    {
        var b: [64]u8 = undefined;
        const t = h.tensor(std.fmt.bufPrint(&b, "ngram_embd.{d}.weight", .{j}) catch unreachable) orelse return error.MissingTensor;
        // Rows of every table are asked for together, so they must be alike.
        if (t.dims[0] != dim or t.dims[1] != tableRows(cfg, j) or (j > 0 and t.format != self.ngram_tables[0].format))
        {
            return error.BadShape;
        }
        self.ngram_at[j] = t.offset;
        self.ngram_tables[j] = .{ .format = t.format, .rows = tableRows(cfg, j), .cols = dim, .bytes = plan.find(region, .{ .offset = t.offset, .len = t.bytes }) orelse &.{} };
        self.ngram_projs[j] = try deepseek.tensorMat(h, plan, region, std.fmt.bufPrint(&b, "ngram_proj.{d}.weight", .{j}) catch unreachable, cfg.d_model, dim);
    }
    return self;
}

/// Rows of n-gram table `j`: each table is a little larger than the one before.
pub fn tableRows(cfg: Config, j: usize) usize
{
    return @intCast(cfg.ngram_base + 2 * j + 1);
}

/// Token `p` back `d` positions, or 0 where that reaches before the first position or past an
/// end-of-text token, as Meituan's `_shift_right_ignore_eos`.
fn shifted(cfg: Config, hist: []const u32, p: usize, d: usize) u64
{
    if (d > p)
    {
        return 0;
    }
    for (hist[p - d .. p]) |t|
    {
        if (t == cfg.ngram_eos)
        {
            return 0;
        }
    }
    return hist[p - d];
}

/// Table `index`'s row for position `p` (an n-gram of `size` tokens ending there), as Meituan's
/// `_get_ngram_ids`: a polynomial hash with each power of the vocabulary taken modulo the table's rows.
pub fn rowOf(cfg: Config, hist: []const u32, p: usize, size: usize, index: usize) u64
{
    const rows: u64 = tableRows(cfg, index);
    var id: u64 = hist[p];
    var power: u64 = 1;
    for (1..size) |d|
    {
        power = power * cfg.vocab % rows;
        id += shifted(cfg, hist, p, d) * power;
    }
    return id % rows;
}

/// The embeddings of `tokens` at positions `pos0` on into `h` (n x d_model). `hist` holds every
/// position's token through the last new one.
pub fn embed(a: std.mem.Allocator, cfg: Config, w: *const olmoe.Weights, hist: []const u32, pos0: usize, n: usize, h: []f32, scratch: []f32) !void
{
    const d = cfg.d_model;
    const tables = cfg.ngramTables();
    const dim = d / tables;
    const ids = try a.alloc(u64, n * tables);
    const all = try a.alloc(f32, n * d);
    const proj = try a.alloc(f32, n * d);
    for (0..n) |t|
    {
        w.embed.row(hist[pos0 + t], h[t * d ..][0..d]);
    }
    for (0..tables) |index|
    {
        for (0..n) |t|
        {
            ids[index * n + t] = rowOf(cfg, hist, pos0 + t, 2 + index / cfg.ngram_split, index);
        }
    }
    if (w.ngram_tables[0].bytes.len > 0)
    {
        for (0..tables) |index|
        {
            try olmoe.tableRows(a, null, w.ngram_tables[index], w.ngram_at[index], ids[index * n ..][0..n], all[index * n * dim ..][0..n * dim]);
        }
    }
    else
    {
        // One request for every table's rows, as offsets from the model's start.
        const rb = w.ngram_tables[0].rowBytes();
        const src = w.rows orelse return error.TableNotLoaded;
        const raw = try a.alloc(u8, ids.len * rb);
        for (ids, 0..) |*id, i|
        {
            id.* = w.ngram_at[i / n] + id.* * rb;
        }
        try src.read(src.ctx, a, ids, rb, raw);
        for (0..ids.len) |i|
        {
            try quant.dequantize(w.ngram_tables[0].format, raw[i * rb ..][0..rb], all[i * dim ..][0..dim]);
        }
    }
    for (2..cfg.ngram + 1) |size|
    {
        for (0..cfg.ngram_split) |j|
        {
            const index = (size - 2) * cfg.ngram_split + j;
            w.ngram_projs[index].matmul(all[index * n * dim ..][0 .. n * dim], n, proj, scratch);
            for (h[0 .. n * d], proj) |*o, v|
            {
                o.* += v;
            }
        }
    }
    const over = 1.0 / @as(f32, @floatFromInt(1 + tables));
    for (h[0 .. n * d]) |*v|
    {
        v.* *= over;
    }
}

test "n-gram rows reach back within a document only" {
    var cfg: Config = .{ .layers = 2, .d_model = 8, .heads = 1, .kv_heads = 1, .head_dim = 8, .d_ff = 4, .experts = 2, .top_k = 1, .vocab = 10, .eps = 1e-5, .rope_theta = 1e4 };
    cfg.ngram = 3;
    cfg.ngram_split = 2;
    cfg.ngram_base = 20;
    cfg.ngram_eos = 2;
    const hist = [_]u32{ 5, 7, 2, 4, 9 };
    // Table 2 (trigrams, first split) has 25 rows: 10 mod 25 is 10, then 100 mod 25 is 0.
    try std.testing.expectEqual(@as(u64, (7 + 5 * 10) % 25), rowOf(cfg, &hist, 1, 3, 2));
    // Position 3 follows an end-of-text token, so it looks back on nothing.
    try std.testing.expectEqual(@as(u64, 4), rowOf(cfg, &hist, 3, 2, 0));
    try std.testing.expectEqual(@as(u64, 4), rowOf(cfg, &hist, 3, 3, 2));
    // The end-of-text token itself still reads the tokens before it; table 1 has 23 rows.
    try std.testing.expectEqual(@as(u64, (2 + 7 * 10) % 23), rowOf(cfg, &hist, 2, 2, 1));
    try std.testing.expectEqual(@as(u64, (9 + 4 * 10) % 21), rowOf(cfg, &hist, 4, 2, 0));
}
