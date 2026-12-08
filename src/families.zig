//! The model families (TASK-42): one entry per GGUF architecture, the only place an
//! architecture name is checked. Each entry reads its GGUF keys into a `Config` that
//! describes the model by its parts (attention, rope, norms, router, experts), fills in
//! what the file does not record, and names the code that loads its non-expert weights.
const std = @import("std");
const gguf = @import("gguf.zig");
const loader = @import("loader.zig");
const olmoe = @import("olmoe.zig");
const glm53 = @import("glm53.zig");
const deepseek = @import("deepseek.zig");
const gptoss = @import("gptoss.zig");
const longcat = @import("longcat.zig");

const Config = olmoe.Config;

pub const Family = struct {
    /// The GGUF's `general.architecture`.
    gguf: []const u8,
    config: *const fn (h: gguf.Header) anyerror!Config,
    weights: *const fn (gpa: std.mem.Allocator, h: gguf.Header, cfg: Config, plan: loader.Plan, region: []const u8) anyerror!olmoe.Weights = olmoe.Weights.standard,
};

pub const all = [_]Family{
    .{ .gguf = "olmoe", .config = olmoeConfig },
    .{ .gguf = "qwen3moe", .config = qwen3Config },
    .{ .gguf = "qwen35moe", .config = qwen35Config },
    .{ .gguf = "qwen4exp", .config = qwen38Config },
    .{ .gguf = "glm5-next", .config = glm53Config, .weights = glm53.weights },
    .{ .gguf = "llama", .config = mixtralConfig },
    .{ .gguf = "deepseek2", .config = deepseekConfig, .weights = deepseek.weights },
    .{ .gguf = "gpt-oss", .config = gptossConfig },
    .{ .gguf = "qwen2moe", .config = qwen2Config },
    // TASK-48: families from existing parts.
    .{ .gguf = "qwen3next", .config = qwen3NextConfig },
    .{ .gguf = "minimax-m2", .config = minimaxConfig },
    .{ .gguf = "hunyuan-moe", .config = hunyuanConfig },
    .{ .gguf = "dots1", .config = dots1Config },
    .{ .gguf = "ernie4_5-moe", .config = ernieConfig },
    .{ .gguf = "glm4moe", .config = glm45Config },
    .{ .gguf = "bailingmoe2", .config = ling2Config },
    .{ .gguf = "mistral4", .config = mistral4Config, .weights = deepseek.weights },
    // TASK-49: families from small new parts.
    .{ .gguf = "granitemoe", .config = graniteConfig },
    .{ .gguf = "dbrx", .config = dbrxConfig },
    .{ .gguf = "phimoe", .config = phimoeConfig },
    .{ .gguf = "grok", .config = grokConfig },
    .{ .gguf = "arctic", .config = arcticConfig },
    .{ .gguf = "deepseek32", .config = deepseek32Config, .weights = deepseek.weights },
    // TASK-50: Mamba-2 hybrids.
    .{ .gguf = "nemotron_h_moe", .config = nemotronConfig },
    .{ .gguf = "granitehybrid", .config = graniteHybridConfig },
    // TASK-51: Llama 4, text only.
    .{ .gguf = "llama4", .config = llama4Config },
    // TASK-52: Mamba-1 hybrids.
    .{ .gguf = "jamba", .config = jambaConfig },
    // TASK-53: unusual MoE blocks.
    .{ .gguf = "longcat-flash-ngram", .config = longcat.config, .weights = longcat.weights },
    .{ .gguf = "minimax-01", .config = minimax01Config },
};

/// The entry for the GGUF's architecture.
pub fn find(h: gguf.Header) !*const Family
{
    const name = h.getString("general.architecture") orelse return error.NotOlmoe;
    for (&all) |*f|
    {
        if (std.mem.eql(u8, f.gguf, name))
        {
            return f;
        }
    }
    return error.NotOlmoe;
}

/// Reads `ARCH.KEY` values, with ARCH the GGUF's architecture.
const Keys = struct {
    hh: gguf.Header,
    prefix: []const u8,
    buf: [96]u8 = undefined,

    fn init(h: gguf.Header) Keys
    {
        return .{ .hh = h, .prefix = h.getString("general.architecture").? };
    }

    fn key(s: *Keys, k: []const u8) []const u8
    {
        return std.fmt.bufPrint(&s.buf, "{s}.{s}", .{ s.prefix, k }) catch unreachable;
    }

    fn int(s: *Keys, k: []const u8) !usize
    {
        return @intCast(s.hh.getInt(s.key(k)) orelse
        {
            std.log.err("missing GGUF key {s}", .{s.key(k)});
            return error.MissingKey;
        });
    }

    fn opt(s: *Keys, k: []const u8) ?usize
    {
        return if (s.hh.getInt(s.key(k))) |v| @intCast(v) else null;
    }

    /// An integer key, or the largest value of a per-layer array (TASK-50).
    fn most(s: *Keys, k: []const u8) ?usize
    {
        if (s.opt(k)) |v|
        {
            return v;
        }
        var best: ?usize = null;
        var i: u64 = 0;
        while (s.hh.intAt(s.key(k), i)) |v| : (i += 1)
        {
            if (v > 0 and (best == null or @as(usize, @intCast(v)) > best.?))
            {
                best = @intCast(v);
            }
        }
        return best;
    }

    fn float(s: *Keys, k: []const u8, default: f32) f32
    {
        const v = s.hh.get(s.key(k)) orelse return default;
        return switch (v) {
            .float => |x| @floatCast(x),
            else => default,
        };
    }
};

/// The keys every family with grouped-query attention shares.
fn common(h: gguf.Header, name: []const u8) !Config
{
    var g: Keys = .init(h);
    const d = try g.int("embedding_length");
    const heads = try g.int("attention.head_count");
    const kv_heads = g.opt("attention.head_count_kv") orelse heads;
    if (kv_heads == 0 or heads % kv_heads != 0)
    {
        return error.Unsupported;
    }
    const embd = h.tensor("token_embd.weight") orelse return error.MissingTensor;
    return .{
        .name = name,
        .layers = try g.int("block_count"),
        .d_model = d,
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = g.opt("attention.key_length") orelse d / heads,
        .d_ff = g.opt("expert_feed_forward_length") orelse try g.int("feed_forward_length"),
        .experts = try g.int("expert_count"),
        .top_k = try g.int("expert_used_count"),
        .vocab = @intCast(embd.dims[1]),
        .eps = g.float("attention.layer_norm_rms_epsilon", 1e-5),
        .rope_theta = g.float("rope.freq_base", 10000),
    };
}

/// OLMoE: QK norm over the whole projection, top-k probabilities used as they are.
fn olmoeConfig(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "OLMoE");
    cfg.qk_norm = .whole;
    cfg.route_norm = false;
    return cfg;
}

/// Qwen3-MoE (TASK-12): QK norm per head, top-k renormalized.
fn qwen3Config(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "Qwen3-MoE");
    cfg.name_yarn = "Qwen3-MoE (YaRN)";
    return cfg;
}

/// Qwen3.5-MoE (TASK-29): Qwen3-MoE plus Gated DeltaNet layers, gated attention, and a gated shared expert.
fn qwen35Config(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "Qwen3.5-MoE");
    try qwen35Parts(h, &cfg);
    cfg.ffn_norm_name = "post_attention_norm";
    return cfg;
}

fn qwen35Parts(h: gguf.Header, cfg: *Config) !void
{
    var g: Keys = .init(h);
    for (&cfg.rope_sections, 0..) |*s, i|
    {
        s.* = @intCast(@max(0, h.intAt(g.key("rope.dimension_sections"), i) orelse 0));
    }
    // Blocks for multi-token prediction come last and are not run.
    cfg.layers -= g.opt("nextn_predict_layers") orelse 0;
    cfg.rope_dim = g.opt("rope.dimension_count") orelse 0;
    cfg.attn_interval = g.opt("full_attention_interval") orelse 4;
    cfg.attn_gate = true;
    cfg.shared_ff = try g.int("expert_shared_feed_forward_length");
    cfg.ssm_conv = try g.int("ssm.conv_kernel");
    cfg.ssm_dk = try g.int("ssm.state_size");
    cfg.ssm_k_heads = try g.int("ssm.group_count");
    cfg.ssm_v_heads = try g.int("ssm.time_step_rank");
    const inner = try g.int("ssm.inner_size");
    if (cfg.ssm_v_heads == 0 or inner % cfg.ssm_v_heads != 0 or cfg.ssm_v_heads % cfg.ssm_k_heads != 0 or cfg.layers % cfg.attn_interval != 0)
    {
        return error.Unsupported;
    }
    cfg.ssm_dv = inner / cfg.ssm_v_heads;
}

/// Qwen3.8-Flash-Next (TASK-31) and Qwen4 (TASK-61): Qwen3.5-MoE with hyper-connections, QSA, and an n-gram embedding.
fn qwen38Config(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    const qwen4 = std.mem.startsWith(u8, h.getString("general.name") orelse "", "Qwen4-");
    var cfg = try common(h, if (qwen4) "Qwen4" else "Qwen3.8-Flash-Next");
    try qwen35Parts(h, &cfg);
    // llama.cpp merges the Gated DeltaNet's projections that read the same input.
    cfg.ssm_merged = true;
    cfg.ssm_sigmoid_gate = true;
    cfg.streams = try g.int("hyper_connection.count");
    cfg.hc_rank = try g.int("hyper_connection.low_rank");
    cfg.qsa_heads = try g.int("attention.indexer.head_count");
    cfg.qsa_dim = try g.int("attention.indexer.key_length");
    cfg.qsa_budget = try g.int("attention.indexer.top_k");
    // Every attention layer compresses by the same ratio, and no other layer does.
    for (0..cfg.layers) |l|
    {
        const r: usize = @intCast(h.intAt(g.key("attention.compress_ratios"), l) orelse return error.MissingKey);
        if (cfg.recurrent(l) != (r == 0) or (r != 0 and cfg.qsa_block != 0 and r != cfg.qsa_block))
        {
            return error.Unsupported;
        }
        if (r != 0)
        {
            cfg.qsa_block = r;
        }
    }
    if (cfg.streams < 2 or cfg.qsa_block == 0 or cfg.qsa_budget % cfg.qsa_block != 0 or cfg.qsa_dim > olmoe.max_head or cfg.qsa_dim > cfg.head_dim)
    {
        return error.Unsupported;
    }
    // One layer with the n-gram embedding, as in the released model.
    if (h.intAt(g.key("ple.layers"), 1) != null)
    {
        return error.Unsupported;
    }
    if (h.intAt(g.key("ple.layers"), 0)) |pl|
    {
        cfg.ple_layer = @intCast(pl);
        cfg.ple_ngram = try g.int("ple.ngram_size");
        cfg.ple_heads_per = try g.int("ple.heads_per_ngram");
        cfg.ple_conv = try g.int("ple.conv_kernel");
        cfg.ple_eos = @intCast(try g.int("ple.eos_token_id"));
        cfg.ple_row = try g.int("embedding_length_per_layer_input");
        if (cfg.ple_ngram < 2 or cfg.ple_ngram > Config.max_ngram or cfg.pleHeads() > Config.max_ple_heads or cfg.ple_layer.? >= cfg.layers)
        {
            return error.Unsupported;
        }
    }
    return cfg;
}

/// GLM-5.3-Flash (TASK-32, GGUF "glm5-next"): KDA and MLA layers with a DSA indexer, mHC, dense leading layers.
fn glm53Config(h: gguf.Header) anyerror!Config
{
    var cfg = try glm53.config(h);
    cfg.name = "GLM-5.3-Flash";
    cfg.router = .sigmoid;
    cfg.route_norm = true;
    return cfg;
}

/// Mixtral (TASK-39, GGUF "llama" with experts): no QK norm, rope on adjacent pairs.
fn mixtralConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Mixtral");
    // A dense Llama has no experts; llama.cpp converts Mixtral as "llama", rotating adjacent pairs.
    if (g.opt("expert_count") == null or (g.opt("rope.dimension_count") orelse cfg.head_dim) != cfg.head_dim or h.get("llama.rope.scaling.type") != null)
    {
        return error.Unsupported;
    }
    cfg.qk_norm = .none;
    // A checkpoint read from safetensors keeps transformers' order, which rotates the two halves.
    cfg.rope_adjacent = !(h.getBool("llama.rope.halves") orelse false);
    return cfg;
}

/// DeepSeek V3 and Kimi K2 (TASK-39, GGUF "deepseek2"): MLA with decoupled rope, grouped sigmoid routing.
fn deepseekConfig(h: gguf.Header) anyerror!Config
{
    var cfg = try deepseek.config(h);
    cfg.name = "DeepSeek V3";
    if (cfg.router == .softmax)
    {
        // A softmax router in "deepseek2" is Mistral Large 3's (TASK-48), which has the query scale, or DeepSeek V2's (TASK-49).
        cfg.name = if (cfg.attn_temp != 0) "Mistral Large 3" else "DeepSeek V2";
    }
    // DeepSeek's YaRN leaves cos and sin unscaled; its size is in `attn_scale`.
    cfg.yarn_mscale = false;
    return cfg;
}

/// Mistral Large 3 converted from transformers' Mistral 4 (TASK-48): DeepSeek V3's MLA with a softmax
/// router and Llama 4's query scale, which these files do not record, so transformers' default is used.
fn mistral4Config(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try deepseek.config(h);
    cfg.name = "Mistral Large 3";
    cfg.yarn_mscale = false;
    if (cfg.attn_temp == 0)
    {
        cfg.attn_temp = 0.1;
        cfg.attn_temp_len = try g.int("rope.scaling.original_context_length");
    }
    return cfg;
}

/// gpt-oss (TASK-39): attention sinks, sliding windows, biases, and its own SwiGLU.
fn gptossConfig(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "gpt-oss");
    cfg.qk_norm = .none;
    cfg.ffn_norm_name = "post_attention_norm";
    cfg.attn_bias = true;
    cfg.attn_out_bias = true;
    cfg.attn_sinks = true;
    cfg.router_bias = true;
    cfg.expert_bias = true;
    cfg.swiglu_oai = true;
    try gptoss.configure(h, &cfg);
    return cfg;
}

/// Qwen2-MoE and Qwen1.5-MoE (TASK-42): biases on the query, key and value projections,
/// no QK norm, a gated shared expert, and top-k probabilities used as they are.
fn qwen2Config(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Qwen2-MoE");
    cfg.qk_norm = .none;
    cfg.attn_bias = true;
    cfg.shared_ff = try g.int("expert_shared_feed_forward_length");
    // transformers' norm_topk_prob, which the GGUF does not record, is false in every released model.
    cfg.route_norm = false;
    return cfg;
}

/// What TASK-48's families share past `common`: leading dense layers, shared experts (gated when the
/// file has `ffn_gate_inp_shexp`), and llama.cpp's router keys. Multi-token prediction layers are left out.
fn moeParts(h: gguf.Header, cfg: *Config) !void
{
    var g: Keys = .init(h);
    cfg.layers -= g.opt("nextn_predict_layers") orelse 0;
    cfg.dense_layers = g.opt("leading_dense_block_count") orelse 0;
    if (cfg.dense_layers > 0)
    {
        cfg.dense_ff = try g.int("feed_forward_length");
    }
    if (cfg.dense_layers >= cfg.layers or (g.opt("interleave_moe_layer_step") orelse 1) != 1)
    {
        return error.Unsupported;
    }
    // The width comes from the tensor: ERNIE 4.5's files give another number in their key.
    var buf: [64]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "blk.{d}.ffn_up_shexp.weight", .{cfg.dense_layers}) catch unreachable;
    if (h.tensor(name)) |t|
    {
        cfg.shared_ff = @intCast(t.dims[1]);
    }
    if ((g.opt("expert_gating_func") orelse 1) == 2)
    {
        cfg.router = .sigmoid;
    }
    cfg.route_scale = g.float("expert_weights_scale", 1);
    cfg.route_norm = h.getBool(g.key("expert_weights_norm")) orelse true;
    cfg.route_groups = g.opt("expert_group_count") orelse 1;
    cfg.route_groups_used = g.opt("expert_group_used_count") orelse 1;
    if (cfg.route_groups == 0 or cfg.experts % cfg.route_groups != 0 or cfg.route_groups_used > cfg.route_groups or
        cfg.experts > deepseek.max_experts or cfg.route_groups > deepseek.max_groups or
        (cfg.router == .softmax and (cfg.route_groups_used < cfg.route_groups or cfg.route_scale != 1)))
    {
        return error.Unsupported;
    }
}

/// Qwen3-Next (TASK-48): Qwen3.5-MoE's parts, with the Gated DeltaNet's value heads in transformers' order.
fn qwen3NextConfig(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "Qwen3-Next");
    try qwen35Parts(h, &cfg);
    try moeParts(h, &cfg);
    cfg.ffn_norm_name = "post_attention_norm";
    cfg.ssm_grouped = true;
    return cfg;
}

/// MiniMax-M2 (TASK-48): QK norm over the whole projection, partial rope, a sigmoid router with a bias.
fn minimaxConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "MiniMax-M2");
    try moeParts(h, &cfg);
    cfg.qk_norm = .whole;
    cfg.rope_dim = g.opt("rope.dimension_count") orelse 0;
    return cfg;
}

/// Hunyuan-A13B (TASK-48): QK norm after rope, an ungated shared expert. The converter has already
/// folded the NTK alpha into the rope base.
fn hunyuanConfig(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "Hunyuan-A13B");
    try moeParts(h, &cfg);
    cfg.qk_norm_after_rope = true;
    return cfg;
}

/// dots.llm1 (TASK-48): Qwen3's attention with DeepSeek V3's router, shared experts and dense first layer.
fn dots1Config(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "dots.llm1");
    try moeParts(h, &cfg);
    return cfg;
}

/// ERNIE 4.5, text only (TASK-48): rope on adjacent pairs, no QK norm, and a softmax router that chooses
/// by probability plus a bias.
fn ernieConfig(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "ERNIE 4.5");
    try moeParts(h, &cfg);
    cfg.qk_norm = .none;
    cfg.rope_adjacent = true;
    return cfg;
}

/// GLM-4.5 to 4.7 (TASK-48): partial rope, query, key and value biases, QK norm in 4.6 and later,
/// and DeepSeek V3's router, shared experts and dense first layers.
fn glm45Config(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "GLM-4.5");
    try moeParts(h, &cfg);
    cfg.rope_dim = g.opt("rope.dimension_count") orelse 0;
    cfg.attn_bias = true;
    cfg.ffn_norm_name = "post_attention_norm";
    cfg.qk_norm = if (h.tensor("blk.0.attn_q_norm.weight") != null) .per_head else .none;
    return cfg;
}

/// Ling 2 (TASK-48): one fused QKV projection, QK norm per head, partial rope, and DeepSeek V3's
/// router with an ungated shared expert and dense first layers.
fn ling2Config(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Ling 2");
    try moeParts(h, &cfg);
    cfg.rope_dim = g.opt("rope.dimension_count") orelse 0;
    return cfg;
}

/// Granite MoE (TASK-49): multipliers on the embeddings, attention scores, residual adds and
/// logits, rope on adjacent pairs, and top-k probabilities renormalized.
fn graniteConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Granite MoE");
    try moeParts(h, &cfg);
    cfg.qk_norm = .none;
    cfg.rope_adjacent = true;
    cfg.embed_scale = g.float("embedding_scale", 1);
    cfg.residual_scale = g.float("residual_scale", 1);
    cfg.attn_scale = g.float("attention.scale", 0);
    // transformers divides the logits by this.
    cfg.logit_scale = 1 / g.float("logit_scale", 1);
    return cfg;
}

/// DBRX (TASK-49): LayerNorm without a bias, a fused QKV projection clamped, and top-k
/// probabilities renormalized.
fn dbrxConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "DBRX");
    cfg.qk_norm = .none;
    cfg.norm = .layer;
    cfg.eps = g.float("attention.layer_norm_epsilon", 1e-5);
    cfg.qkv_clip = g.float("attention.clamp_kqv", 0);
    cfg.ffn_norm_name = "attn_output_norm";
    return cfg;
}

/// Phi-3.5-MoE (TASK-49): LayerNorm with biases, attention and head biases, LongRoPE, and the
/// SparseMixer router.
fn phimoeConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Phi-3.5-MoE");
    cfg.qk_norm = .none;
    cfg.norm = .layer;
    cfg.attn_bias = true;
    cfg.attn_out_bias = true;
    cfg.rope_dim = g.opt("rope.dimension_count") orelse 0;
    cfg.router = .sparsemixer;
    // Phi-3.5-MoE's router_jitter_noise, which the file does not record.
    cfg.mixer_eps = 0.01;
    if (h.tensor("rope_factors_short.weight") != null)
    {
        cfg.rope_original = try g.int("rope.scaling.original_context_length");
        // transformers scales cos and sin by the config's short_mscale (the same as its long_mscale),
        // which the file does not record; llama.cpp's own factor there differs.
        cfg.rope_mscale = 1.243163121016122;
    }
    if (cfg.top_k != 2)
    {
        return error.Unsupported;
    }
    return cfg;
}

/// Grok-2 (TASK-60): Grok-1's parts plus a dense block, two more caps and scores that grow with position.
/// It follows SGLang, so the file's YaRN keys, which llama.cpp's converter adds, are not read.
fn grok2Config(h: gguf.Header, cfg: *Config) !void
{
    var g: Keys = .init(h);
    cfg.name = "Grok-2";
    cfg.expert_gelu = .tanh;
    cfg.dense_beside = std.math.sqrt1_2;
    cfg.dense_ff = try g.int("feed_forward_length");
    cfg.attn_temp_after = g.opt("attention.temperature_length") orelse 0;
    cfg.router_softcap = g.float("router_logit_softcapping", 0);
    cfg.logit_softcap = g.float("final_logit_softcapping", 0);
    if (cfg.attn_softcap == 0 or cfg.attn_temp_after == 1)
    {
        return error.Unsupported;
    }
}

/// Grok-1 (TASK-49): multipliers on the embeddings and logits, its own score scale capped by a
/// tanh, norms after attention and the MoE block, and GELU experts weighed by top-k probabilities.
fn grokConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Grok-1");
    cfg.qk_norm = .none;
    cfg.route_norm = false;
    cfg.post_norms = true;
    cfg.expert_gelu = .exact;
    cfg.embed_scale = g.float("embedding_scale", 1);
    cfg.logit_scale = g.float("logit_scale", 1);
    cfg.attn_scale = g.float("attention.output_scale", 0);
    cfg.attn_softcap = g.float("attn_logit_softcapping", 0);
    if (h.tensor("blk.0.ffn_up.weight") != null)
    {
        try grok2Config(h, &cfg);
    }
    else if (h.get(g.key("rope.scaling.type")) != null)
    {
        return error.Unsupported;
    }
    return cfg;
}

/// Arctic (TASK-49): a dense block beside each MoE block, rope on adjacent pairs, and top-k
/// probabilities renormalized.
fn arcticConfig(h: gguf.Header) anyerror!Config
{
    var cfg = try common(h, "Arctic");
    cfg.qk_norm = .none;
    cfg.rope_adjacent = true;
    cfg.parallel_dense = true;
    cfg.ffn_norm_name = "ffn_norm_exps";
    const t = h.tensor("blk.0.ffn_up.weight") orelse return error.MissingTensor;
    cfg.dense_ff = @intCast(t.dims[1]);
    return cfg;
}

/// DeepSeek V3.2 (TASK-49): DeepSeek V3 with DSA.
fn deepseek32Config(h: gguf.Header) anyerror!Config
{
    var cfg = try deepseek.config(h);
    cfg.name = "DeepSeek V3.2";
    cfg.yarn_mscale = false;
    return cfg;
}

/// TASK-50: what every Mamba-2 hybrid shares. Each layer's kinds come from its tensors, attention
/// has no rope, and Mamba-2's sizes come from the `ssm` keys.
fn mambaParts(h: gguf.Header, cfg: *Config) !void
{
    var g: Keys = .init(h);
    cfg.hybrid = true;
    cfg.nope = true;
    cfg.qk_norm = .none;
    cfg.ssm_conv = try g.int("ssm.conv_kernel");
    cfg.mamba_state = try g.int("ssm.state_size");
    cfg.mamba_groups = try g.int("ssm.group_count");
    cfg.mamba_heads = try g.int("ssm.time_step_rank");
    const inner = try g.int("ssm.inner_size");
    if (cfg.layers > 256 or cfg.ssm_conv < 2 or cfg.mamba_heads == 0 or cfg.mamba_groups == 0 or inner % cfg.mamba_heads != 0 or
        cfg.mamba_heads % cfg.mamba_groups != 0)
    {
        return error.Unsupported;
    }
    cfg.mamba_dim = inner / cfg.mamba_heads;
    try layerKinds(h, cfg);
}

/// A hybrid's key heads (the most any layer has) and each layer's mixer and feed-forward block, by its tensors.
fn layerKinds(h: gguf.Header, cfg: *Config) !void
{
    var g: Keys = .init(h);
    cfg.hybrid = true;
    cfg.kv_heads = g.most("attention.head_count_kv") orelse cfg.heads;
    if (cfg.kv_heads == 0 or cfg.heads % cfg.kv_heads != 0)
    {
        return error.Unsupported;
    }
    for (0..cfg.layers) |l|
    {
        const one = @as(u256, 1) << @intCast(l);
        if (layerHas(h, l, "ssm_in.weight"))
        {
            cfg.layer_ssm |= one;
        }
        else if (layerHas(h, l, "attn_q.weight"))
        {
            cfg.layer_attn |= one;
        }
        if (layerHas(h, l, "ffn_gate_inp.weight"))
        {
            cfg.layer_moe |= one;
        }
        else if (layerHas(h, l, "ffn_up.weight"))
        {
            cfg.layer_mlp |= one;
        }
    }
}

fn layerHas(h: gguf.Header, layer: usize, name: []const u8) bool
{
    var buf: [64]u8 = undefined;
    return h.tensor(std.fmt.bufPrint(&buf, "blk.{d}.{s}", .{ layer, name }) catch unreachable) != null;
}

/// Nemotron 3 Nano and 3.5 Bolt (TASK-50): Mamba-2, attention and MoE layers, one block each, with
/// squared-ReLU experts, a sigmoid router with a bias, and an ungated shared expert; Bolt adds
/// LatentMoE and its own expert count and width in each layer.
fn nemotronConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    const d = try g.int("embedding_length");
    const heads = try g.int("attention.head_count");
    const embd = h.tensor("token_embd.weight") orelse return error.MissingTensor;
    var cfg: Config = .{
        .name = "Nemotron-H",
        .layers = try g.int("block_count"),
        .d_model = d,
        .heads = heads,
        .kv_heads = heads,
        .head_dim = g.opt("attention.key_length") orelse d / heads,
        .d_ff = g.most("expert_feed_forward_length") orelse return error.MissingKey,
        .experts = try g.int("expert_count"),
        .top_k = g.most("expert_used_count") orelse return error.MissingKey,
        .vocab = @intCast(embd.dims[1]),
        .eps = g.float("attention.layer_norm_rms_epsilon", 1e-5),
        .rope_theta = 10000,
    };
    try mambaParts(h, &cfg);
    cfg.single_block = true;
    cfg.relu2 = true;
    // transformers' Nemotron-H clamps each step size from below at the config's time_step_min, which the GGUF does not record.
    cfg.mamba_dt_min = 0.001;
    cfg.latent = g.opt("moe_latent_size") orelse 0;
    // The converter writes the gating key only for puzzle models; llama.cpp's Nemotron-H router is always sigmoid.
    if ((g.opt("expert_gating_func") orelse 2) != 2 or (g.opt("expert_group_count") orelse 1) != 1)
    {
        return error.Unsupported;
    }
    cfg.router = .sigmoid;
    cfg.route_scale = g.float("expert_weights_scale", 1);
    cfg.route_norm = h.getBool(g.key("expert_weights_norm")) orelse true;
    for (0..cfg.layers) |l|
    {
        if (!cfg.moeAt(l))
        {
            continue;
        }
        // Every MoE layer chooses as many experts (Bolt's array gives 0 for the others).
        const used = h.intAt(g.key("expert_used_count"), l);
        if (used != null and used.? != cfg.top_k)
        {
            return error.Unsupported;
        }
        var buf: [64]u8 = undefined;
        const router = h.tensor(std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate_inp.weight", .{l}) catch unreachable) orelse return error.MissingTensor;
        if (router.dims[1] != cfg.experts)
        {
            cfg.per_layer_experts = true;
        }
        if (cfg.shared_ff == 0)
        {
            const t = h.tensor(std.fmt.bufPrint(&buf, "blk.{d}.ffn_up_shexp.weight", .{l}) catch unreachable) orelse return error.MissingTensor;
            cfg.shared_ff = @intCast(t.dims[1]);
        }
    }
    if (cfg.layer_moe == 0 or cfg.experts > deepseek.max_experts or cfg.top_k > 64)
    {
        return error.Unsupported;
    }
    return cfg;
}

/// Granite 4 hybrids (TASK-50): Granite MoE's multipliers and router with Mamba-2 layers in place
/// of most attention, attention without rope, and a gated shared expert.
fn graniteHybridConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Granite 4");
    try mambaParts(h, &cfg);
    try moeParts(h, &cfg);
    cfg.embed_scale = g.float("embedding_scale", 1);
    cfg.residual_scale = g.float("residual_scale", 1);
    cfg.attn_scale = g.float("attention.scale", 0);
    cfg.logit_scale = 1 / g.float("logit_scale", 1);
    // transformers normalizes Mamba-2's output over its whole width, which is llama.cpp's per-group norm only with one group.
    if (cfg.mamba_groups != 1 or cfg.layer_moe != (@as(u256, 1) << @intCast(cfg.layers)) - 1)
    {
        return error.Unsupported;
    }
    return cfg;
}

/// Llama 4, text only (TASK-51): chunked attention on the layers with rope, an unweighted QK norm after
/// rope, every fourth layer without rope and its queries scaled by position, Llama 3's rope factors, one
/// expert per token whose router weight scales its input, a shared expert, and Maverick's dense layers.
fn llama4Config(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Llama 4");
    // llama.cpp's files record neither the chunk nor the query scale, so these are transformers' defaults,
    // which Scout and Maverick use; a size of 0 is MobileLLM's, which has no experts.
    const chunk = g.opt("attention.sliding_window") orelse 8192;
    const step = g.opt("interleave_moe_layer_step") orelse 1;
    if (chunk == 0 or step == 0 or cfg.layers > 256 or cfg.top_k != 1 or cfg.experts > deepseek.max_experts)
    {
        return error.Unsupported;
    }
    cfg.attn_chunk = chunk;
    cfg.attn_temp = g.float("attention.temperature_scale", 0.1);
    cfg.attn_temp_len = g.opt("attention.temperature_length") orelse 8192;
    cfg.attn_temp_offset = 1;
    // As llama.cpp has it: every fourth layer has no rope, and only Maverick (128 experts) has no QK norm.
    for (0..cfg.layers) |l|
    {
        if ((l + 1) % 4 == 0)
        {
            cfg.nope_layers |= @as(u256, 1) << @intCast(l);
        }
    }
    cfg.qk_norm = if (cfg.experts == 128) .none else .unit;
    cfg.rope_adjacent = true;
    cfg.rope_freqs = h.tensor("rope_freqs.weight") != null;
    cfg.router = .sigmoid;
    cfg.route_norm = false;
    cfg.route_scale = 1;
    cfg.route_input = true;
    if (step > 1)
    {
        cfg.moe_step = step;
        cfg.dense_ff = try g.int("feed_forward_length");
    }
    var buf: [64]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "blk.{d}.ffn_up_shexp.weight", .{step - 1}) catch unreachable;
    const shared = h.tensor(name) orelse return error.MissingTensor;
    cfg.shared_ff = @intCast(shared.dims[1]);
    return cfg;
}

/// Jamba (TASK-52): Mamba-1 layers with attention without rope in some, MoE blocks in every other layer and
/// dense ones between, and a softmax router whose top-k probabilities are used as they are.
fn jambaConfig(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "Jamba");
    if (cfg.layers > 256)
    {
        return error.Unsupported;
    }
    cfg.nope = true;
    cfg.qk_norm = .none;
    cfg.ssm_conv = try g.int("ssm.conv_kernel");
    cfg.mamba_state = try g.int("ssm.state_size");
    cfg.mamba_dt_rank = try g.int("ssm.time_step_rank");
    cfg.mamba_heads = try g.int("ssm.inner_size");
    cfg.mamba_dim = 1;
    cfg.mamba_groups = 1;
    if (cfg.ssm_conv < 2 or cfg.mamba_heads == 0 or cfg.mamba_state == 0 or cfg.mamba_dt_rank == 0)
    {
        return error.Unsupported;
    }
    try layerKinds(h, &cfg);
    cfg.dense_ff = try g.int("feed_forward_length");
    cfg.route_norm = false;
    if (cfg.layer_moe == 0)
    {
        return error.Unsupported;
    }
    return cfg;
}

/// MiniMax-M1 and MiniMax-Text-01 (TASK-53): lightning attention in most layers and attention with
/// rope on part of each head in the rest, post-norm residuals scaled by one multiplier, and a
/// softmax router whose top-k probabilities are renormalized in every layer.
fn minimax01Config(h: gguf.Header) anyerror!Config
{
    var g: Keys = .init(h);
    var cfg = try common(h, "MiniMax-M1");
    try moeParts(h, &cfg);
    cfg.qk_norm = .none;
    cfg.rope_dim = g.opt("rope.dimension_count") orelse 0;
    cfg.lightning = true;
    cfg.postnorm_alpha = g.float("residual_scale", 1);
    cfg.hybrid = true;
    if (cfg.layers > 256 or cfg.layers < 2 or cfg.rope_dim > cfg.head_dim or cfg.rope_dim % 2 != 0)
    {
        return error.Unsupported;
    }
    // llama.cpp's files do not record which layers are lightning attention, so their tensors say.
    for (0..cfg.layers) |l|
    {
        const one = @as(u256, 1) << @intCast(l);
        if (layerHas(h, l, "attn_qkv.weight"))
        {
            cfg.layer_ssm |= one;
        }
        else if (layerHas(h, l, "attn_q.weight"))
        {
            cfg.layer_attn |= one;
        }
        else
        {
            return error.Unsupported;
        }
        cfg.layer_moe |= one;
    }
    return cfg;
}
