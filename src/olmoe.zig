//! OLMoE forward pass on CPU (TASK-10), matching Hugging Face's
//! OlmoeForCausalLM: per layer, pre-norm attention with RMSNorm on the full
//! query and key projections (QK norm), rotary embeddings in the rotate-half
//! (NeoX) layout, causal softmax attention; then a pre-norm sparse MoE block
//! that takes the softmax over all experts, keeps the top k without
//! renormalizing, and sums the chosen SwiGLU experts' outputs weighted by
//! those probabilities. Final RMSNorm, then the LM head.
//!
//! Qwen3-MoE (TASK-12, matching Qwen3MoeForCausalLM) differs in three places:
//! keys and values have fewer heads than queries (each serves a group of
//! query heads), QK norm applies to each head on its own, and the top-k
//! probabilities are renormalized to sum to 1. It can also use YaRN rope
//! scaling (`Rope`) to run past its native context.
//!
//! Qwen3.5-MoE (TASK-29, matching Qwen3_5MoeForCausalLM, as in Qwen3.6-35B-A3B)
//! is a hybrid. Three of every four layers mix tokens with a Gated DeltaNet
//! (a linear attention whose fixed-size state is updated by the delta rule,
//! `recurrentMix`) instead of attention. The others use attention with an
//! output gate and rotary embeddings on part of each head. Every MoE block
//! adds a gated shared expert.
//!
//! Qwen3.8-Flash-Next (TASK-31, matching Qwen4ExpForCausalLM) adds three
//! things on top (`qwen38.zig`): a residual of several streams mixed by
//! hyper-connections in place of the norms, QSA attention that keeps each
//! query's highest-scoring blocks of tokens, and a hashed n-gram embedding
//! at one layer.
//!
//! Since TASK-42 every family runs through `step`: `families.zig` describes
//! each GGUF architecture by its parts in `Config`, and each layer calls the
//! parts it has (GQA attention here, Gated DeltaNet, or KDA and MLA from
//! `glm53.zig` and `deepseek.zig`), with plain, hyper-connection or mHC residuals,
//! a softmax or sigmoid router, and a dense or MoE feed-forward block.
//!
//! Weights stay in their GGUF block format and are dequantized one row at a
//! time. The MoE block calls experts through `Moe`, so a process can run the
//! experts it owns and send the rest to a peer (`olmoe_run.zig`).
const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant.zig");
const gguf = @import("gguf.zig");
const loader = @import("loader.zig");
const pool = @import("pool.zig");
const kv_format = @import("kv_format.zig");
const qwen38 = @import("qwen38.zig");
const vision = @import("vision.zig");
const glm53 = @import("glm53.zig");
const deepseek = @import("deepseek.zig");
const gptoss = @import("gptoss.zig");
const families = @import("families.zig");
const mamba = @import("mamba.zig");
const longcat = @import("longcat.zig");
const lightning = @import("lightning.zig");
pub const KvFormat = kv_format.KvFormat;

pub const QkNorm = enum { none, whole, per_head, unit };
pub const Router = enum { softmax, sigmoid, sparsemixer };
pub const NormKind = enum { rms, layer };
/// How experts gate: SiLU (or gpt-oss's SwiGLU), or GELU, exact or by its tanh approximation.
pub const Gelu = enum { none, exact, tanh };

pub const Config = struct {
    /// The family's name, for messages, and its name with YaRN turned on, if it differs.
    name: []const u8 = "OLMoE",
    name_yarn: []const u8 = "",
    /// QK norm: none, over each token's whole projection (OLMoE), or over each head; `unit` is
    /// Llama 4's, over each head with no weight, after rope and on layers with rope only.
    qk_norm: QkNorm = .per_head,
    /// QK norm comes after rope rather than before it (Hunyuan, TASK-48).
    qk_norm_after_rope: bool = false,
    /// Gated DeltaNet value heads are grouped by key head, as transformers keeps them (Qwen3-Next,
    /// TASK-48), rather than tiled as llama.cpp reorders them for Qwen3.5.
    ssm_grouped: bool = false,
    /// Llama 4's query scale by position (Mistral Large 3, TASK-48): 1 plus this times the log of
    /// one plus the position (plus `attn_temp_offset`) over `attn_temp_len`; 0 for none. With
    /// grouped-query attention it scales the layers without rope only (Llama 4, TASK-51).
    attn_temp: f32 = 0,
    attn_temp_len: usize = 0,
    attn_temp_offset: usize = 0,
    /// The GGUF name of each layer's norm before its feed-forward block.
    ffn_norm_name: []const u8 = "ffn_norm",
    /// The Gated DeltaNet's projections are merged as [qkv; z] and [beta; alpha] (llama.cpp's Qwen3.8).
    ssm_merged: bool = false,
    /// Router scores: a softmax, or sigmoids chosen by score plus a bias (DeepSeek V3, GLM-5.3-Flash).
    /// A softmax router with a layer bias chooses by probability plus bias (ERNIE 4.5, TASK-48).
    router: Router = .softmax,
    /// Biases on the query, key and value projections, on the output projection, and on the router,
    /// and a learned sink per head in each attention softmax (gpt-oss has all four).
    attn_bias: bool = false,
    attn_out_bias: bool = false,
    router_bias: bool = false,
    attn_sinks: bool = false,
    /// Experts with biases and gpt-oss's clamped SwiGLU.
    expert_bias: bool = false,
    swiglu_oai: bool = false,
    /// YaRN scales cos and sin by its size; DeepSeek V3 puts it in `attn_scale` instead.
    yarn_mscale: bool = true,
    layers: usize,
    d_model: usize,
    heads: usize,
    /// Key and value heads; each serves `heads / kv_heads` query heads.
    kv_heads: usize,
    head_dim: usize,
    d_ff: usize,
    experts: usize,
    top_k: usize,
    vocab: usize,
    eps: f32,
    rope_theta: f32,
    /// How many of a head's rotary pairs follow an image token's time, row and column (TASK-75); 0 for text-only models.
    rope_sections: [3]usize = @splat(0),
    /// YaRN rope scaling (TASK-12): 0 for none, else the factor over `rope_original` positions.
    yarn: f32 = 0,
    rope_original: usize = 0,
    /// YaRN's ramp starts and ends on whole dimensions (transformers' `truncate`, false for gpt-oss).
    yarn_truncate: bool = true,
    /// Dimensions of each head that rotate (the first ones); 0 for all of them.
    rope_dim: usize = 0,
    /// Rope rotates adjacent pairs (llama.cpp's "norm" rope) rather than each half against the other.
    rope_adjacent: bool = false,
    /// Every this-many-th layer uses attention, the others a Gated DeltaNet; 0 for attention everywhere.
    attn_interval: usize = 0,
    /// Attention multiplies its output by a sigmoid gate that comes with the query projection.
    attn_gate: bool = false,
    /// The shared expert's hidden size, 0 for none.
    shared_ff: usize = 0,
    /// Gated DeltaNet sizes: conv width, key heads and their size, value heads and their size.
    ssm_conv: usize = 0,
    ssm_k_heads: usize = 0,
    ssm_dk: usize = 0,
    ssm_v_heads: usize = 0,
    ssm_dv: usize = 0,
    /// The Gated DeltaNet's output gate is a sigmoid rather than SiLU (TASK-31).
    ssm_sigmoid_gate: bool = false,
    /// Residual streams mixed by hyper-connections (TASK-31), 1 for a plain residual, and the mix's rank.
    streams: usize = 1,
    hc_rank: usize = 0,
    /// QSA (TASK-31): indexer heads (0 for dense attention), their size, tokens kept, and tokens per block.
    qsa_heads: usize = 0,
    qsa_dim: usize = 0,
    qsa_budget: usize = 0,
    qsa_block: usize = 0,
    /// The n-gram embedding (TASK-31): its layer, longest n-gram, hash heads per n-gram size,
    /// values per table row, convolution taps, and the token that starts n-grams over.
    ple_layer: ?usize = null,
    ple_ngram: usize = 0,
    ple_heads_per: usize = 0,
    ple_row: usize = 0,
    ple_conv: usize = 0,
    ple_eos: u32 = 0,
    /// GLM-5.3-Flash (TASK-32): leading layers with a dense feed-forward block, and its size.
    dense_layers: usize = 0,
    dense_ff: usize = 0,
    /// KDA's forget gate lower bound (its heads and sizes are the ssm_ fields).
    kda_lower: f32 = 0,
    /// MLA: query rank, key and value latent width, and each head's key and value sizes.
    mla_q_rank: usize = 0,
    mla_kv_rank: usize = 0,
    mla_k: usize = 0,
    mla_v: usize = 0,
    /// DSA: indexer heads, their size, tokens kept, and tokens per pool.
    dsa_heads: usize = 0,
    dsa_dim: usize = 0,
    dsa_budget: usize = 0,
    dsa_pool: usize = 0,
    /// mHC: Sinkhorn iterations and its epsilon (the streams are `streams`).
    hc_iters: usize = 0,
    hc_eps: f32 = 0,
    /// Router: sigmoid scores with a choice bias, renormalized and scaled by this.
    route_scale: f32 = 0,
    /// SwiGLU inputs clamped at this, 0 for none.
    swiglu_limit: f32 = 0,
    /// DeepSeek V3 (TASK-39): experts in groups, the best groups whose experts may be chosen,
    /// and whether the chosen scores are renormalized before `route_scale`.
    route_groups: usize = 1,
    route_groups_used: usize = 1,
    route_norm: bool = true,
    /// Attention's score scale, 0 for one over the square root of the key size.
    attn_scale: f32 = 0,
    /// gpt-oss (TASK-39): every other layer, from the first, attends over this many positions; 0 for none.
    sliding_window: usize = 0,
    /// TASK-49: the layer norms are RMSNorm, or LayerNorm with a bias where the file has one (DBRX, Phi-3.5-MoE).
    norm: NormKind = .rms,
    /// Multipliers on the embeddings, on each block's output before its residual add, and on the
    /// logits (Granite MoE, Grok-1); 1 for none.
    embed_scale: f32 = 1,
    residual_scale: f32 = 1,
    logit_scale: f32 = 1,
    /// Attention scores capped at plus or minus this by a tanh (Grok-1), 0 for none.
    attn_softcap: f32 = 0,
    /// Grok-2 (TASK-60): past this position, the capped scores grow with the log of the query's position; 0 for none.
    attn_temp_after: usize = 0,
    /// Caps on the router's and the model's logits, by a tanh as `attn_softcap` (Grok-2), 0 for none.
    router_softcap: f32 = 0,
    logit_softcap: f32 = 0,
    /// The query, key and value projections clamped to plus or minus this (DBRX), 0 for none.
    qkv_clip: f32 = 0,
    /// Norms after attention and after the MoE block, before each residual add (Grok-1).
    post_norms: bool = false,
    /// A dense block beside the MoE block (Arctic): it reads the residual after attention, the
    /// MoE block reads the residual from before it, and both add into it.
    parallel_dense: bool = false,
    /// A GELU dense block on the MoE block's own input (Grok-2); their sum is multiplied by this. 0 for none.
    dense_beside: f32 = 0,
    /// Routed experts gate by GELU rather than SiLU (Grok-1's exact, Grok-2's approximate).
    expert_gelu: Gelu = .none,
    /// LongRoPE (Phi-3.5-MoE): cos and sin scaled by this, 0 for none; its factors are in `Weights`.
    rope_mscale: f32 = 0,
    /// Experts outside the chosen groups cannot be chosen, rather than scoring 0 (DeepSeek V3.2).
    route_group_inf: bool = false,
    /// SparseMixer's threshold (Phi-3.5-MoE's router): experts further below the best than twice
    /// this, relative to their size, leave its softmax.
    mixer_eps: f32 = 0,
    /// TASK-50: a hybrid's layer kinds, one bit per layer: Mamba-2 or attention, then an MoE or a
    /// dense block. Without `hybrid` every layer has attention (or `attn_interval`'s Gated DeltaNet)
    /// and an MoE block (or a leading dense one).
    hybrid: bool = false,
    layer_ssm: u256 = 0,
    layer_attn: u256 = 0,
    layer_moe: u256 = 0,
    layer_mlp: u256 = 0,
    /// Each layer is one block, a norm then one mixer or feed-forward block, its norm `attn_norm` (Nemotron-H).
    single_block: bool = false,
    /// Attention without rope (Nemotron-H, Granite 4).
    nope: bool = false,
    /// Mamba-2: heads, each head's size, state size and groups; the short convolution's width is `ssm_conv`.
    mamba_heads: usize = 0,
    mamba_dim: usize = 0,
    mamba_state: usize = 0,
    mamba_groups: usize = 0,
    /// Mamba-2's step sizes are clamped from below at this (transformers' Nemotron-H), 0 for none.
    mamba_dt_min: f32 = 0,
    /// TASK-52: Mamba-1 (Jamba) when nonzero, the step size's rank. Its channels are then heads of
    /// size 1 in one group, and the convolution runs over the inputs alone.
    mamba_dt_rank: usize = 0,
    /// Experts with an up and a down projection only, squared ReLU between them (Nemotron-H).
    relu2: bool = false,
    /// LatentMoE (Nemotron 3.5): the experts run on a projection of the input to this size, 0 for none.
    latent: usize = 0,
    /// Layers with their own expert counts (Bolt): `experts` is then the largest, and each MoE
    /// layer's router has as many rows as it has experts.
    per_layer_experts: bool = false,
    /// TASK-51 (Llama 4): layers whose attention has no rope, one bit each.
    nope_layers: u256 = 0,
    /// Layers with rope attend only within their own chunk of this many positions, 0 for none.
    attn_chunk: usize = 0,
    /// The router's weight scales each expert's input rather than its output (one expert per token).
    route_input: bool = false,
    /// Every this-many-th layer has an MoE block and the others a dense one (Maverick); 0 for all.
    moe_step: usize = 0,
    /// The file's `rope_freqs` divide each pair's frequency (Llama 3's rope scaling).
    rope_freqs: bool = false,
    /// TASK-53 (LongCat-Flash): router rows past `experts` that choose the identity, a zero-compute
    /// expert that passes its input through, weighed like any other.
    zero_experts: usize = 0,
    /// An MoE layer's routed output skips ahead: it is added with the next layer's feed-forward block.
    moe_shortcut: bool = false,
    /// MLA's query and normalized latent are multiplied by these (LongCat-Flash); 1 for none.
    mla_q_scale: f32 = 1,
    mla_kv_scale: f32 = 1,
    /// The epsilon of MLA's two inner norms, or 0 for the model's own.
    mla_eps: f32 = 0,
    /// LongCat's n-gram embedding: longest n-gram (0 for none), hash tables per n-gram size,
    /// the tables' base size, and the token n-grams never reach back past.
    ngram: usize = 0,
    ngram_split: usize = 0,
    ngram_base: u64 = 0,
    ngram_eos: u32 = 0,
    /// MiniMax-M1: the recurrent layers are lightning attention (a linear attention with decay).
    lightning: bool = false,
    /// Post-norm residuals (MiniMax): each block adds to its normalized input times this, 0 for none.
    postnorm_alpha: f32 = 0,

    pub fn qDim(self: Config) usize
    {
        return self.heads * self.head_dim;
    }

    pub fn rotaryDim(self: Config) usize
    {
        return if (self.rope_dim == 0) self.head_dim else self.rope_dim;
    }

    /// Whether `layer` is a Gated DeltaNet (or Mamba-2) layer rather than attention.
    pub fn recurrent(self: Config, layer: usize) bool
    {
        if (self.hybrid)
        {
            return bit(self.layer_ssm, layer);
        }
        return self.attn_interval != 0 and (layer + 1) % self.attn_interval != 0;
    }

    /// Layers with attention, which are the ones the KV cache holds.
    pub fn attnLayers(self: Config) usize
    {
        if (self.hybrid)
        {
            return @popCount(self.layer_attn);
        }
        return if (self.attn_interval == 0) self.layers else self.layers / self.attn_interval;
    }

    /// Where attention layer `layer` sits among the attention layers.
    pub fn attnIndex(self: Config, layer: usize) usize
    {
        if (self.hybrid)
        {
            return below(self.layer_attn, layer);
        }
        return if (self.attn_interval == 0) layer else layer / self.attn_interval;
    }

    /// Where Gated DeltaNet layer `layer` sits among those layers.
    pub fn recurrentIndex(self: Config, layer: usize) usize
    {
        if (self.hybrid)
        {
            return below(self.layer_ssm, layer);
        }
        return layer - layer / self.attn_interval;
    }

    pub fn recurrentLayers(self: Config) usize
    {
        if (self.hybrid)
        {
            return @popCount(self.layer_ssm);
        }
        return self.layers - self.attnLayers();
    }

    /// Whether `layer` has attention or a recurrent mixer, and whether it has a feed-forward block.
    pub fn hasMixer(self: Config, layer: usize) bool
    {
        return !self.hybrid or bit(self.layer_ssm | self.layer_attn, layer);
    }

    pub fn hasFfn(self: Config, layer: usize) bool
    {
        return !self.hybrid or bit(self.layer_moe | self.layer_mlp, layer);
    }

    /// Whether `layer`'s feed-forward block is an MoE block, rather than a dense one or none.
    pub fn moeAt(self: Config, layer: usize) bool
    {
        if (self.hybrid)
        {
            return bit(self.layer_moe, layer);
        }
        if (self.moe_step > 1)
        {
            return (layer + 1) % self.moe_step == 0;
        }
        return layer >= self.dense_layers;
    }

    /// Llama 4's query scale at position `pos` (`attn_temp`).
    pub fn queryScale(self: Config, pos: usize) f32
    {
        const p: f32 = @floatFromInt((pos + self.attn_temp_offset) / self.attn_temp_len);
        return 1 + self.attn_temp * @log(1 + p);
    }

    /// Grok-2's multiplier on the query's scores at position `pos` (`attn_temp_after`).
    pub fn scoreTemp(self: Config, pos: usize) f32
    {
        if (self.attn_temp_after == 0 or pos <= self.attn_temp_after)
        {
            return 1;
        }
        return @log2(@as(f32, @floatFromInt(pos))) / @log2(@as(f32, @floatFromInt(self.attn_temp_after)));
    }

    /// Whether `layer`'s attention rotates its queries and keys.
    pub fn ropeAt(self: Config, layer: usize) bool
    {
        return !self.nope and !bit(self.nope_layers, layer);
    }

    /// The size of the experts' input and output: the model's width, or LatentMoE's latent size.
    pub fn expertDim(self: Config) usize
    {
        return if (self.latent != 0) self.latent else self.d_model;
    }

    fn bit(mask: u256, layer: usize) bool
    {
        return layer < 256 and (mask >> @intCast(layer)) & 1 != 0;
    }

    /// Set bits of `mask` below `layer`.
    fn below(mask: u256, layer: usize) usize
    {
        const low = (@as(u256, 1) << @intCast(@min(layer, 255))) - 1;
        return @popCount(mask & low);
    }

    /// Channels the short convolution runs over: the Gated DeltaNet's queries, keys and values,
    /// or Mamba-2's inputs and its B and C.
    pub fn convDim(self: Config) usize
    {
        if (self.mamba_dt_rank != 0)
        {
            return self.mambaInner();
        }
        if (self.mamba_heads != 0)
        {
            return self.mambaInner() + 2 * self.mamba_groups * self.mamba_state;
        }
        return 2 * self.ssm_k_heads * self.ssm_dk + self.ssm_v_heads * self.ssm_dv;
    }

    /// Mamba-2's inner width: heads times each head's size.
    pub fn mambaInner(self: Config) usize
    {
        return self.mamba_heads * self.mamba_dim;
    }

    /// Floats of one recurrent layer's state: the last inputs of the convolution, then each
    /// value head's matrix (Gated DeltaNet) or each head's state (Mamba-2).
    pub fn stateFloats(self: Config) usize
    {
        if (self.lightning)
        {
            return self.heads * self.head_dim * self.head_dim;
        }
        if (self.mamba_heads != 0)
        {
            return (self.ssm_conv - 1) * self.convDim() + self.mamba_heads * self.mamba_dim * self.mamba_state;
        }
        return (self.ssm_conv - 1) * self.convDim() + self.ssm_v_heads * self.ssm_dk * self.ssm_dv;
    }

    /// The router's rows: the experts, then any zero-compute ones.
    pub fn routerRows(self: Config) usize
    {
        return self.experts + self.zero_experts;
    }

    /// The n-gram embedding's tables: one per n-gram size from 2 and split.
    pub fn ngramTables(self: Config) usize
    {
        return (self.ngram - 1) * self.ngram_split;
    }

    pub fn kvDim(self: Config) usize
    {
        return self.kv_heads * self.head_dim;
    }

    /// Floats of one token's residual: every stream.
    pub fn residual(self: Config) usize
    {
        return self.streams * self.d_model;
    }

    /// Complete blocks QSA keeps per query.
    pub fn qsaTop(self: Config) usize
    {
        return self.qsa_budget / self.qsa_block;
    }

    /// The n-gram embedding's hash heads (each with its own table), across n-gram sizes 2 and up.
    pub fn pleHeads(self: Config) usize
    {
        return (self.ple_ngram - 1) * self.ple_heads_per;
    }

    /// Past inputs its dilated convolution reads: taps apart by the n-gram size.
    pub fn pleHeld(self: Config) usize
    {
        return (self.ple_conv - 1) * self.ple_ngram;
    }

    /// DSA's complete pools kept per query.
    pub fn dsaTop(self: Config) usize
    {
        return self.dsa_budget / self.dsa_pool;
    }

    /// The model's description, from its family's entry in `families.zig`.
    pub fn fromGguf(h: gguf.Header) !Config
    {
        return (try families.find(h)).config(h);
    }

    /// Longest n-gram and most hash heads the n-gram embedding handles.
    pub const max_ngram = 4;
    pub const max_ple_heads = 64;

    /// Turns on YaRN with `factor` over `original` positions (Qwen uses 4 over 32,768 for 128k).
    pub fn withYarn(self: Config, factor: f32, original: usize) Config
    {
        var c = self;
        c.yarn = factor;
        c.rope_original = original;
        return c;
    }
};

/// Set by a caller with a GPU (`gpu.zig`): runs a matmul there and returns
/// true, or returns false (unsupported format, say) to use the CPU path.
pub var gpu_matmul: ?*const fn (m: Mat, x: []const f32, n: usize, y: []f32) bool = null;

/// Set with a GPU: several matmuls on the same inputs in one call, ys[i] =
/// mats[i] x, or false to run them one at a time.
pub var gpu_matmuls: ?*const fn (mats: []const Mat, x: []const f32, n: usize, ys: []const []f32) bool = null;

/// Set with a GPU (TASK-12): pins `buf` for kernels to read in place and
/// returns its device address, or null to leave attention on the CPU.
pub var gpu_register: ?*const fn (buf: []u8) ?u64 = null;
pub var gpu_unregister: ?*const fn (buf: []u8) void = null;

/// Set with a GPU (TASK-32): maps a buffer of weights for the rest of the run, so matmuls
/// on weights in it run there; false leaves them on the CPU.
pub var gpu_adopt: ?*const fn (buf: []u8) bool = null;

/// Set with a GPU (TASK-12): runs a group of experts there in one call, each
/// on its own rows of `x`, and returns true, or false to use the CPU path.
pub var gpu_experts: ?*const fn (job: ExpertJob) bool = null;
/// Diagnosis and tests: called with a layer's intermediate values by name (TF_DUMP_LAYER in olmoe_run).
/// A test may overwrite a part's input (`attn_in`, `mlp_in`) to run that part alone (TASK-47).
pub var dump: ?*const fn (name: []const u8, layer: usize, data: []f32) void = null;

/// Set with a GPU (TASK-29): the gated delta rule of one Gated DeltaNet layer
/// there, updating the state in place, or false to run it on the CPU.
pub var gpu_delta_rule: ?*const fn (job: DeltaJob) bool = null;

/// One Gated DeltaNet layer's delta rule over `n` tokens (`Recurrent.Rule`):
/// `mixed` rows of convDim prepared queries, keys and values, `beta` and the
/// decay's log per token and value head, the state's device address, and the
/// outputs, n x value heads x dv.
pub const DeltaJob = struct {
    cfg: Config,
    mixed: []const f32,
    beta: []const f32,
    decay: []const f32,
    state_dev: u64,
    core: []f32,
    n: usize,
};

/// An expert with at most this many rows in a GPU job runs on the small-batch kernels (SMALL_ROWS in tf_gpu.c).
/// A job lists those experts first.
pub const gpu_small_rows = 8;

/// One layer's experts for `n` tokens with `k` calls each: batch row i is token src[i],
/// and y[t] adds call j's batch row inv[t k + j] times w[t k + j], in order.
pub const ExpertJob = struct {
    experts: []const Expert,
    first: []const u32,
    src: []const u32,
    inv: []const u32,
    w: []const f32,
    x: []const f32,
    n: usize,
    k: usize,
    y: []f32,
};

/// Set with a GPU (TASK-12): runs one layer's attention there and returns
/// true, or false to use the CPU path.
pub var gpu_attention: ?*const fn (job: AttentionJob) bool = null;

/// Set with a GPU (TASK-31): QSA attention for one layer there (block scores, the kept
/// blocks, and attention over them), or false to use the CPU path.
pub var gpu_qsa: ?*const fn (job: QsaJob) bool = null;

/// One QSA layer's attention for `n` new tokens from `pos0`: their queries (normalized and
/// rotated), indexer queries, the device address of every complete block's pooled key, the
/// cache's tiles, and the outputs; `kept` (n x qsaTop(), or empty) takes each selecting
/// query's blocks, ascending.
pub const QsaJob = struct {
    cfg: Config,
    q: []const f32,
    iq: []const f32,
    n: usize,
    pos0: usize,
    scale: f32,
    blocks_dev: u64,
    tiles_k: []const u64,
    tiles_v: []const u64,
    out: []f32,
    kept: []i32,
};

/// Set with a GPU (TASK-54): one MLA layer's attention there, from its queries to its output, or false.
pub var gpu_mla: ?*const fn (job: MlaJob) bool = null;
/// Set with a GPU (TASK-54): a whole KDA or Mamba-2 layer there, moving its state on, or false.
pub var gpu_kda: ?*const fn (job: KdaJob) bool = null;
pub var gpu_mamba: ?*const fn (job: MambaJob) bool = null;

/// One MLA layer's attention for `n` tokens from `pos0`: rotated queries over the layer's cached rows.
/// With DSA, `kept` (or empty) takes the pools of the tokens that choose.
pub const MlaJob = struct {
    k_b: Mat,
    v_b: Mat,
    out: Mat,
    q: []const f32,
    y: []f32,
    n: usize,
    pos0: usize,
    heads: usize,
    k: usize,
    rank: usize,
    row: usize,
    scale: f32,
    cache_dev: u64,
    dsa: ?Dsa = null,

    pub const Dsa = struct {
        iq: []const f32,
        iw: []const f32,
        heads: usize,
        dim: usize,
        top: usize,
        pool: usize,
        pools_dev: u64,
        kept: []i32,
    };
};

pub const KdaJob = struct {
    cfg: Config,
    w: glm53.Kda,
    state_dev: u64,
    x: []const f32,
    n: usize,
    out: []f32,
};

pub const MambaJob = struct {
    cfg: Config,
    w: mamba.Weights,
    state_dev: u64,
    x: []const f32,
    n: usize,
    out: []f32,
};

/// Time spent in each part of `step`, summed over every call (TASK-12).
pub const Profile = struct {
    projections: u64 = 0,
    qk_rope: u64 = 0,
    attention: u64 = 0,
    /// Gated DeltaNet layers (TASK-29), projections included.
    recurrent: u64 = 0,
    output: u64 = 0,
    router: u64 = 0,
    experts: u64 = 0,
    head: u64 = 0,
    /// QSA layer passes that chose blocks (TASK-31), on the GPU and on the CPU.
    qsa_gpu: u64 = 0,
    qsa_cpu: u64 = 0,

    /// Adds the time since `t` to `field` and moves `t` on.
    pub fn lap(field: *u64, t: *u64) void
    {
        const now = nowNs();
        field.* += now - t.*;
        t.* = now;
    }
};

pub var profile: Profile = .{};

/// One layer's causal attention for `n` new tokens at positions `pos0` on,
/// reading keys and values through tiles of `tile_positions` positions.
pub const AttentionJob = struct {
    q: []const f32,
    n: usize,
    pos0: usize,
    heads: usize,
    kv_heads: usize,
    kvd: usize,
    scale: f32,
    /// Device addresses of each tile's first key and first value.
    tiles_k: []const u64,
    tiles_v: []const u64,
    splits: usize,
    out: []f32,
    /// How the tiles store each position (TASK-27).
    format: KvFormat = .f32,
    /// Values per head: `head_dim`, or 256 for Qwen3.5 (TASK-29).
    hd: usize = head_dim,
    /// Each head's sink logit, or empty; a sliding window and a cap on scores, 0 for none (TASK-54).
    sinks: []const f32 = &.{},
    window: usize = 0,
    softcap: f32 = 0,
    /// `Config.attn_temp_after` (TASK-60).
    temp_after: usize = 0,

    pub const tile_positions = 32;
    pub const head_dim = 128;

    /// Head sizes the GPU kernels handle.
    pub fn gpuHeadDim(hd: usize) bool
    {
        return hd % 4 == 0;
    }

    /// How many blocks share the tiles: enough to fill the GPU when there
    /// are few query rows (decode), and a function of the shape only, so
    /// any two runs of the same shape add up in the same order.
    pub fn splitsFor(n: usize, heads: usize, kv_heads: usize, tiles: usize) usize
    {
        const rows = n * (heads / kv_heads);
        const blocks = (rows + 31) / 32 * kv_heads;
        const want = (128 + blocks - 1) / blocks;
        return std.math.clamp(@min(want, tiles / 8), 1, 256);
    }
};

/// A row-major weight in a ggml block format: `rows` rows of `cols` values.
pub const Mat = struct {
    format: quant.Format,
    rows: usize,
    cols: usize,
    bytes: []const u8,

    pub const empty: Mat = .{ .format = .f32, .rows = 0, .cols = 0, .bytes = &.{} };

    pub fn rowBytes(self: Mat) usize {
        return self.cols / self.format.blockValues() * self.format.blockBytes();
    }

    /// Rows `first` to `first + count` - 1 as a matrix of their own (one part of a merged weight).
    pub fn rowRange(self: Mat, first: usize, count: usize) Mat
    {
        const rb = self.rowBytes();
        return .{ .format = self.format, .rows = count, .cols = self.cols, .bytes = self.bytes[first * rb ..][0 .. count * rb] };
    }

    /// The rows `order` names, copied in that order into memory from `a` (Qwen3-Next's interleaved beta and alpha).
    pub fn gatherRows(self: Mat, a: std.mem.Allocator, order: []const usize) !Mat
    {
        const rb = self.rowBytes();
        const out = try a.alloc(u8, order.len * rb);
        for (order, 0..) |r, i|
        {
            @memcpy(out[i * rb ..][0..rb], self.bytes[r * rb ..][0..rb]);
        }
        return .{ .format = self.format, .rows = order.len, .cols = self.cols, .bytes = out };
    }

    /// One row, dequantized into `out` (`cols` values).
    pub fn row(self: Mat, r: usize, out: []f32) void {
        const rb = self.rowBytes();
        quant.dequantize(self.format, self.bytes[r * rb ..][0..rb], out[0..self.cols]) catch unreachable;
    }

    /// y[t][r] = sum over c of W[r][c] * x[t][c], for `n` inputs (x is n x cols,
    /// y is n x rows). Each row is dequantized once and used for every input.
    pub fn matmul(self: Mat, x: []const f32, n: usize, y: []f32, scratch: []f32) void {
        std.debug.assert(x.len >= n * self.cols and y.len >= n * self.rows and scratch.len >= self.cols);
        if (gpu_matmul) |f| if (f(self, x[0 .. n * self.cols], n, y[0 .. n * self.rows])) return;
        const threads = cpuThreads();
        if (threads > 1 and self.rows >= 2 * threads and self.rows * n * self.cols >= parallel_min and self.cols <= max_parallel_cols)
        {
            return self.matmulParallel(x, n, y, threads);
        }
        self.matmulRows(x, n, y, scratch, 0, self.rows);
    }

    /// Below this many multiply-adds a matmul stays on one thread.
    pub var parallel_min: usize = 1 << 21;
    const max_parallel_cols = 16384;

    /// Splits the rows among threads. Each row is computed exactly as on one
    /// thread, so the result does not change.
    fn matmulParallel(self: Mat, x: []const f32, n: usize, y: []f32, threads: usize) void
    {
        const Work = struct {
            m: Mat,
            x: []const f32,
            n: usize,
            y: []f32,
            fn run(w: @This(), first: usize, end: usize) void
            {
                var buf: [max_parallel_cols]f32 = undefined;
                w.m.matmulRows(w.x, w.n, w.y, &buf, first, end);
            }
        };
        pool.parallelFor(threads, self.rows, Work{ .m = self, .x = x, .n = n, .y = y }, Work.run);
    }

    /// Rows `first` to `end` - 1 of y = W x.
    fn matmulRows(self: Mat, x: []const f32, n: usize, y: []f32, scratch: []f32, first: usize, end: usize) void
    {
        if (self.format == .f32 and @intFromPtr(self.bytes.ptr) % @alignOf(f32) == 0)
        {
            // Rows are already f32 (the router, say): read them in place, same sums.
            const wv: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, self.bytes[0 .. self.rows * self.cols * 4]));
            // Inputs in blocks that stay in cache while every row passes over them.
            const block = @max(1, (256 * 1024) / (self.cols * @sizeOf(f32)));
            var t0: usize = 0;
            while (t0 < n) : (t0 += block)
            {
                const t1 = @min(t0 + block, n);
                for (first..end) |r|
                {
                    for (t0..t1) |t|
                    {
                        y[t * self.rows + r] = dot(wv[r * self.cols ..][0..self.cols], x[t * self.cols ..][0..self.cols]);
                    }
                }
            }
            return;
        }
        for (first..end) |r|
        {
            self.row(r, scratch);
            for (0..n) |t|
            {
                y[t * self.rows + r] = dot(scratch[0..self.cols], x[t * self.cols ..][0..self.cols]);
            }
        }
    }
};

const max_threads = pool.max_threads;
var thread_count = std.atomic.Value(usize).init(0);

/// Threads for CPU matmuls: TF_THREADS, else the CPU count, at most 32.
pub fn cpuThreads() usize
{
    const cached = thread_count.load(.monotonic);
    if (cached != 0)
    {
        return cached;
    }
    var count: usize = std.Thread.getCpuCount() catch 1;
    if (@import("plat.zig").env("TF_THREADS")) |v|
    {
        count = std.fmt.parseInt(usize, v, 10) catch count;
    }
    count = std.math.clamp(count, 1, max_threads);
    thread_count.store(count, .monotonic);
    return count;
}

pub fn dot(a: []const f32, b: []const f32) f32 {
    const V = @Vector(16, f32);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) {
        const va: V = a[i..][0..16].*;
        const vb: V = b[i..][0..16].*;
        acc += va * vb;
    }
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

/// Whether every value is finite: x times 0 is 0 for those, NaN for infinities and NaNs.
pub fn allFinite(x: []const f32) bool
{
    const V = @Vector(16, f32);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 16 <= x.len) : (i += 16)
    {
        const v: V = x[i..][0..16].*;
        acc += v * @as(V, @splat(0));
    }
    var s = @reduce(.Add, acc);
    while (i < x.len) : (i += 1)
    {
        s += x[i] * 0;
    }
    return s == 0;
}

/// How many rows of `width` values hold a non-finite value.
fn badRows(x: []const f32, width: usize) usize
{
    var bad: usize = 0;
    for (0..x.len / width) |r|
    {
        bad += @intFromBool(!allFinite(x[r * width ..][0..width]));
    }
    return bad;
}

fn firstBadRow(x: []const f32, width: usize) usize
{
    for (0..x.len / width) |r|
    {
        if (!allFinite(x[r * width ..][0..width]))
        {
            return r;
        }
    }
    return x.len / width;
}

/// The largest magnitude in `x`, or NaN if any value is NaN.
pub fn maxAbs(x: []const f32) f32
{
    var m: f32 = 0;
    for (x) |v|
    {
        if (std.math.isNan(v))
        {
            return v;
        }
        m = @max(m, @abs(v));
    }
    return m;
}

/// TF_NAN_TRACE=1 logs each layer's largest values and any expert call that comes out huge (TASK-31's rare NaN).
pub fn nanTrace() bool
{
    const S = struct {
        var on: ?bool = null;
    };
    if (S.on == null)
    {
        S.on = builtin.os.tag != .windows and if (std.c.getenv("TF_NAN_TRACE")) |v| v[0] == '1' else false;
    }
    return S.on.?;
}

test "allFinite catches NaN and infinities" {
    var x: [37]f32 = @splat(1.5);
    try std.testing.expect(allFinite(&x));
    x[20] = std.math.nan(f32);
    try std.testing.expect(!allFinite(&x));
    x[20] = 1;
    x[36] = -std.math.inf(f32);
    try std.testing.expect(!allFinite(&x));
}

pub fn rmsnorm(x: []const f32, w: []const f32, eps: f32, out: []f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (out[0..x.len], x, w) |*o, v, g| o.* = v * inv * g;
}

/// LayerNorm of `x` into `out`, with a bias unless `b` is empty (TASK-49).
pub fn layerNorm(x: []const f32, w: []const f32, b: []const f32, eps: f32, out: []f32) void
{
    var mean: f32 = 0;
    for (x) |v|
    {
        mean += v;
    }
    mean /= @floatFromInt(x.len);
    var variance: f32 = 0;
    for (x) |v|
    {
        variance += (v - mean) * (v - mean);
    }
    variance /= @floatFromInt(x.len);
    const inv = 1.0 / @sqrt(variance + eps);
    for (out[0..x.len], x, w, 0..) |*o, v, g, i|
    {
        o.* = (v - mean) * inv * g + if (b.len > 0) b[i] else 0;
    }
}

/// A layer norm of the kind the model uses.
pub fn normRow(kind: NormKind, x: []const f32, w: []const f32, b: []const f32, eps: f32, out: []f32) void
{
    switch (kind)
    {
        .rms => rmsnorm(x, w, eps, out),
        .layer => layerNorm(x, w, b, eps, out),
    }
}

/// GELU with the exact error function, as torch's default (Grok-1's experts).
pub fn gelu(x: f32) f32
{
    const v: f64 = x;
    return @floatCast(0.5 * v * (2 - erfc(v / std.math.sqrt2)));
}

/// GELU's tanh approximation, as torch's (Grok-2's experts).
pub fn geluTanh(x: f32) f32
{
    return 0.5 * x * (1 + std.math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

/// Every value capped at plus or minus `cap` by a tanh (Grok-1 and Grok-2), as it is for a cap of 0.
pub fn softcap(values: []f32, cap: f32) void
{
    if (cap == 0)
    {
        return;
    }
    for (values) |*v|
    {
        v.* = cap * std.math.tanh(v.* / cap);
    }
}

/// The complementary error function, to about 1e-7 relative (Numerical Recipes' Chebyshev fit).
fn erfc(x: f64) f64
{
    const z = @abs(x);
    const t = 2 / (2 + z);
    const ty = 4 * t - 2;
    const cof = [_]f64{
        -1.3026537197817094,   6.4196979235649026e-1, 1.9476473204185836e-2,  -9.561514786808631e-3, -9.46595344482036e-4,
        3.66839497852761e-4,   4.2523324806907e-5,    -2.0278578112534e-5,    -1.624290004647e-6,    1.303655835580e-6,
        1.5626441722e-8,       -8.5238095915e-8,      6.529054439e-9,         5.059343495e-9,        -9.91364156e-10,
        -2.27365122e-10,       9.6467911e-11,         2.394038e-12,           -6.886027e-12,         8.94487e-13,
        3.13092e-13,           -1.12708e-13,          3.81e-16,               7.106e-15,             -1.523e-15,
        -9.4e-17,              1.21e-16,              -2.8e-17,
    };
    var d: f64 = 0;
    var dd: f64 = 0;
    var j: usize = cof.len - 1;
    while (j > 0) : (j -= 1)
    {
        const tmp = d;
        d = ty * d - dd + cof[j];
        dd = tmp;
    }
    const r = t * @exp(-z * z + 0.5 * (cof[0] + ty * d) - dd);
    return if (x >= 0) r else 2 - r;
}

test "erfc and the exact GELU match known values" {
    const cases = [_][2]f64{ .{ 0, 1 }, .{ 0.5, 0.4795001221869535 }, .{ 1, 0.15729920705028513 }, .{ 2, 0.004677734981047266 }, .{ -1, 1.8427007929497148 }, .{ 4, 1.541725790028002e-8 } };
    for (cases) |c|
    {
        try std.testing.expectApproxEqRel(c[1], erfc(c[0]), 1e-14);
    }
    try std.testing.expectApproxEqRel(@as(f32, 0.8413447460685429), gelu(1), 1e-7);
    try std.testing.expectApproxEqRel(@as(f32, -0.00404969409489028), gelu(-3), 1e-6);
    try std.testing.expectEqual(@as(f32, 0), gelu(0));
}

/// QK norm in place on one token's projection `v`: over all of it (OLMoE)
/// or over each head (Qwen3).
fn qkNorm(cfg: Config, v: []f32, w: []const f32) void
{
    if (cfg.qk_norm == .unit)
    {
        var at: usize = 0;
        while (at < v.len) : (at += cfg.head_dim)
        {
            const head = v[at..][0..cfg.head_dim];
            var ss: f32 = 0;
            for (head) |e|
            {
                ss += e * e;
            }
            const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(head.len)) + cfg.eps);
            for (head) |*e|
            {
                e.* *= inv;
            }
        }
        return;
    }
    if (w.len == 0)
    {
        return;
    }
    if (cfg.qk_norm == .whole)
    {
        rmsnorm(v, w, cfg.eps, v);
        return;
    }
    var off: usize = 0;
    while (off < v.len) : (off += cfg.head_dim)
    {
        rmsnorm(v[off..][0..cfg.head_dim], w, cfg.eps, v[off..][0..cfg.head_dim]);
    }
}

/// Squared ReLU (Nemotron-H's experts and dense blocks, TASK-50).
pub fn relu2(x: f32) f32
{
    const r = @max(x, 0);
    return r * r;
}

pub fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

pub fn sigmoid(x: f32) f32
{
    return 1.0 / (1.0 + @exp(-x));
}

/// As torch's softplus: linear past 20, where exp would add nothing.
pub fn softplus(x: f32) f32
{
    if (x > 20)
    {
        return x;
    }
    return std.math.log1p(@exp(x));
}

/// Largest value-head size `recurrentMix` handles.
pub const max_head = 256;

/// A Gated DeltaNet layer (TASK-29) on `n` new tokens: their normalized
/// inputs `x` (n x d_model) become `out` (n x d_model), and `state` moves on
/// from the cache's last position to the last new one. Matches transformers'
/// Qwen3_5MoeGatedDeltaNet: a causal depthwise convolution with SiLU over the
/// query, key and value projections, L2-normalized queries and keys, and per
/// value head a matrix updated token by token by the gated delta rule, read
/// out by the query and passed through an RMSNorm gated by SiLU(z).
/// Buffers for `recurrentMix` and `sharedExpert`, allocated once per step and
/// reused by every layer: GPU results copied into fresh pages each layer made
/// those copies many times slower.
const MixBuffers = struct {
    qkv: []f32,
    mixed: []f32,
    z: []f32,
    beta: []f32,
    decay: []f32,
    core: []f32,
    g: []f32,
    u: []f32,
    y: []f32,

    fn init(a: std.mem.Allocator, cfg: Config, n: usize) !MixBuffers
    {
        const rec = cfg.recurrentLayers() > 0;
        const cd = if (rec) cfg.convDim() else 0;
        const vh = if (rec) cfg.ssm_v_heads else 0;
        const inner = vh * cfg.ssm_dv;
        return .{
            .qkv = try a.alloc(f32, n * cd),
            .mixed = try a.alloc(f32, n * cd),
            .z = try a.alloc(f32, n * inner),
            .beta = try a.alloc(f32, n * vh),
            .decay = try a.alloc(f32, n * vh),
            .core = try a.alloc(f32, n * inner),
            .g = try a.alloc(f32, n * cfg.shared_ff),
            .u = try a.alloc(f32, n * cfg.shared_ff),
            .y = try a.alloc(f32, if (cfg.shared_ff != 0) n * cfg.d_model else 0),
        };
    }
};

fn recurrentMix(bufs: *const MixBuffers, cfg: Config, lin: Linear, state: []f32, state_dev: u64, x: []const f32, n: usize, out: []f32, scratch: []f32) !void
{
    const cd = cfg.convDim();
    const vh = cfg.ssm_v_heads;
    const inner = vh * cfg.ssm_dv;
    std.debug.assert(cfg.ssm_dv <= max_head);
    const qkv = bufs.qkv[0 .. n * cd];
    const mixed = bufs.mixed[0 .. n * cd];
    const z = bufs.z[0 .. n * inner];
    const beta = bufs.beta[0 .. n * vh];
    const decay = bufs.decay[0 .. n * vh];
    const core = bufs.core[0 .. n * inner];
    const d = cfg.d_model;
    const fused = if (gpu_matmuls) |f| f(&.{ lin.qkv, lin.z, lin.beta, lin.alpha }, x[0 .. n * d], n, &.{ qkv, z, beta, decay }) else false;
    if (!fused)
    {
        lin.qkv.matmul(x, n, qkv, scratch);
        lin.z.matmul(x, n, z, scratch);
        lin.beta.matmul(x, n, beta, scratch);
        lin.alpha.matmul(x, n, decay, scratch);
    }
    const conv_state = state[0 .. (cfg.ssm_conv - 1) * cd];
    const mats = state[conv_state.len..];
    const threads = cpuThreads();
    const token_threads = if (n >= parallel_tokens) threads else 1;
    pool.parallelFor(token_threads, n, Recurrent.Conv{ .cfg = cfg, .w = lin.conv, .state = conv_state, .qkv = qkv, .out = mixed }, Recurrent.Conv.run);
    Recurrent.Conv.shift(cfg, conv_state, qkv, n);
    pool.parallelFor(token_threads, n, Recurrent.Prepare{ .cfg = cfg, .lin = lin, .mixed = mixed, .beta = beta, .decay = decay }, Recurrent.Prepare.run);
    // The matrices follow the convolution's inputs in the state, on the device as on the host.
    const on_gpu = if (gpu_delta_rule) |f| state_dev != 0 and f(.{ .cfg = cfg, .mixed = mixed, .beta = beta, .decay = decay, .state_dev = state_dev + conv_state.len * @sizeOf(f32), .core = core, .n = n }) else false;
    if (!on_gpu)
    {
        pool.parallelFor(threads, vh, Recurrent.Rule{ .cfg = cfg, .mats = mats, .mixed = mixed, .beta = beta, .decay = decay, .core = core, .n = n }, Recurrent.Rule.run);
    }
    pool.parallelFor(token_threads, n, Recurrent.Norm{ .cfg = cfg, .w = lin.norm, .core = core, .z = z }, Recurrent.Norm.run);
    lin.out.matmul(core, n, out, scratch);
}

/// The pieces of `recurrentMix`, for `pool.parallelFor`.
const Recurrent = struct {
    /// Tokens `first` to `end` of the causal convolution, channels innermost so rows are read in order;
    /// the state holds the inputs before the new ones and is moved on afterwards by `shift`.
    const Conv = struct {
        cfg: Config,
        w: []const f32,
        state: []const f32,
        qkv: []const f32,
        out: []f32,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const kw = self.cfg.ssm_conv;
            const cd = self.cfg.convDim();
            const held = kw - 1;
            for (first..end) |t|
            {
                const o = self.out[t * cd ..][0..cd];
                @memset(o, 0);
                for (0..kw) |j|
                {
                    const i = t + j;
                    const in = if (i < held) self.state[i * cd ..][0..cd] else self.qkv[(i - held) * cd ..][0..cd];
                    for (o, in, 0..) |*e, x, c|
                    {
                        e.* += self.w[c * kw + j] * x;
                    }
                }
                for (o) |*e|
                {
                    e.* = silu(e.*);
                }
            }
        }

        /// The new state: the last inputs of the old state followed by the `n` new tokens.
        fn shift(cfg: Config, state: []f32, qkv: []const f32, n: usize) void
        {
            const cd = cfg.convDim();
            const held = cfg.ssm_conv - 1;
            for (0..held) |r|
            {
                const i = n + r;
                const src = if (i < held) state[i * cd ..][0..cd] else qkv[(i - held) * cd ..][0..cd];
                @memcpy(state[r * cd ..][0..cd], src);
            }
        }
    };

    /// Per token: L2-normalized queries (scaled by 1 / sqrt(dk)) and keys, beta as a sigmoid, and the decay's log.
    const Prepare = struct {
        cfg: Config,
        lin: Linear,
        mixed: []f32,
        beta: []f32,
        decay: []f32,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const cfg = self.cfg;
            const cd = cfg.convDim();
            const dk = cfg.ssm_dk;
            const vh = cfg.ssm_v_heads;
            const qscale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
            for (first..end) |t|
            {
                const row = self.mixed[t * cd ..];
                for (0..2 * cfg.ssm_k_heads) |hh|
                {
                    const v = row[hh * dk ..][0..dk];
                    var ss: f32 = 0;
                    for (v) |e|
                    {
                        ss += e * e;
                    }
                    var inv = 1.0 / @sqrt(ss + 1e-6);
                    if (hh < cfg.ssm_k_heads)
                    {
                        inv *= qscale;
                    }
                    for (v) |*e|
                    {
                        e.* *= inv;
                    }
                }
                for (0..vh) |hh|
                {
                    const i = t * vh + hh;
                    self.beta[i] = sigmoid(self.beta[i]);
                    self.decay[i] = self.lin.a[hh] * softplus(self.decay[i] + self.lin.dt_bias[hh]);
                }
            }
        }
    };

    /// Value heads `first` to `end`, token by token: decay the matrix, correct it toward the value, read it out.
    const Rule = struct {
        cfg: Config,
        mats: []f32,
        mixed: []const f32,
        beta: []const f32,
        decay: []const f32,
        core: []f32,
        n: usize,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const cfg = self.cfg;
            const cd = cfg.convDim();
            const dk = cfg.ssm_dk;
            const dv = cfg.ssm_dv;
            const kh = cfg.ssm_k_heads;
            const vh = cfg.ssm_v_heads;
            var mem: [max_head]f32 = undefined;
            for (first..end) |hh|
            {
                // Tiled value heads: head hh reads key head hh mod kh; grouped ones, hh over vh / kh.
                const kq = if (cfg.ssm_grouped) hh / (vh / kh) else hh % kh;
                const m = self.mats[hh * dk * dv ..][0 .. dk * dv];
                for (0..self.n) |t|
                {
                    const row = self.mixed[t * cd ..];
                    const q = row[kq * dk ..][0..dk];
                    const k = row[(kh + kq) * dk ..][0..dk];
                    const v = row[2 * kh * dk + hh * dv ..][0..dv];
                    const g = @exp(self.decay[t * vh + hh]);
                    const b = self.beta[t * vh + hh];
                    const kv = mem[0..dv];
                    @memset(kv, 0);
                    for (0..dk) |i|
                    {
                        const mi = m[i * dv ..][0..dv];
                        for (mi, kv) |*e, *acc|
                        {
                            e.* *= g;
                            acc.* += e.* * k[i];
                        }
                    }
                    for (kv, v) |*e, vv|
                    {
                        e.* = (vv - e.*) * b;
                    }
                    const o = self.core[t * vh * dv + hh * dv ..][0..dv];
                    @memset(o, 0);
                    for (0..dk) |i|
                    {
                        const mi = m[i * dv ..][0..dv];
                        for (mi, kv, o) |*e, delta, *acc|
                        {
                            e.* += k[i] * delta;
                            acc.* += e.* * q[i];
                        }
                    }
                }
            }
        }
    };

    /// Per token and value head: RMSNorm with its weight, times SiLU of the gate z.
    const Norm = struct {
        cfg: Config,
        w: []const f32,
        core: []f32,
        z: []const f32,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const dv = self.cfg.ssm_dv;
            const inner = self.cfg.ssm_v_heads * dv;
            for (first..end) |t|
            {
                for (0..self.cfg.ssm_v_heads) |hh|
                {
                    const o = self.core[t * inner + hh * dv ..][0..dv];
                    const zz = self.z[t * inner + hh * dv ..][0..dv];
                    var ss: f32 = 0;
                    for (o) |e|
                    {
                        ss += e * e;
                    }
                    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(dv)) + self.cfg.eps);
                    for (o, zz, self.w) |*e, g, wt|
                    {
                        e.* = wt * (e.* * inv) * (if (self.cfg.ssm_sigmoid_gate) sigmoid(g) else silu(g));
                    }
                }
            }
        }
    };
};

/// The shared expert (TASK-29) on `n` normalized inputs, scaled per token by
/// a sigmoid of `gate_w` dotted with the input, added into `out`.
fn sharedExpert(bufs: *const MixBuffers, se: Expert, gate_w: []const f32, x: []const f32, n: usize, out: []f32, scratch: []f32) !void
{
    const f = se.gate.rows;
    const d = se.down.rows;
    const g = bufs.g[0 .. n * f];
    const u = bufs.u[0 .. n * f];
    const y = bufs.y[0 .. n * d];
    const fused = if (gpu_matmuls) |fm| fm(&.{ se.gate, se.up }, x[0 .. n * d], n, &.{ g, u }) else false;
    if (!fused)
    {
        se.gate.matmul(x, n, g, scratch);
        se.up.matmul(x, n, u, scratch);
    }
    for (g, u) |*e, uu|
    {
        e.* = silu(e.*) * uu;
    }
    se.down.matmul(g, n, y, scratch);
    for (0..n) |t|
    {
        const s = sigmoid(dot(x[t * d ..][0..d], gate_w));
        for (out[t * d ..][0..d], y[t * d ..][0..d]) |*o, yy|
        {
            o.* += s * yy;
        }
    }
}

/// Rotary frequencies for one head (`head_dim / 2` of them) and the factor
/// cos and sin are scaled by, as transformers computes them: plain, or YaRN.
pub const Rope = struct {
    inv_freq: [max_half]f32,
    half: usize,
    scale: f32,
    /// Pairs are (2i, 2i + 1) rather than (i, i + half).
    adjacent: bool = false,
    /// Images in the conversation (TASK-75), whose tokens turn by their row and column.
    scene: ?*const vision.Scene = null,
    sections: [3]usize = @splat(0),

    pub const max_half = 256;

    pub fn init(cfg: Config) Rope
    {
        const dim = cfg.rotaryDim();
        var r: Rope = .{ .inv_freq = undefined, .half = dim / 2, .scale = 1, .adjacent = cfg.rope_adjacent };
        const fdim: f32 = @floatFromInt(dim);
        for (0..r.half) |i|
        {
            r.inv_freq[i] = 1.0 / std.math.pow(f32, cfg.rope_theta, @as(f32, @floatFromInt(2 * i)) / fdim);
        }
        if (cfg.yarn <= 1)
        {
            return r;
        }
        // Low frequencies are interpolated by the factor, high ones kept, with a linear ramp between.
        const f = cfg.yarn;
        const correction = struct {
            fn dimFor(rotations: f64, d: f64, base: f64, positions: f64) f64
            {
                return d * @log(positions / (rotations * 2 * std.math.pi)) / (2 * @log(base));
            }
        }.dimFor;
        const orig: f64 = @floatFromInt(cfg.rope_original);
        var low = correction(32, fdim, cfg.rope_theta, orig);
        var high = correction(1, fdim, cfg.rope_theta, orig);
        if (cfg.yarn_truncate)
        {
            low = @floor(low);
            high = @ceil(high);
        }
        low = @max(low, 0);
        high = @min(high, fdim - 1);
        if (low == high)
        {
            high += 0.001;
        }
        for (0..r.half) |i|
        {
            const ramp: f32 = @floatCast(std.math.clamp((@as(f64, @floatFromInt(i)) - low) / (high - low), 0, 1));
            const extrapolate = 1 - ramp;
            const interp = r.inv_freq[i] / f;
            r.inv_freq[i] = interp * (1 - extrapolate) + r.inv_freq[i] * extrapolate;
        }
        r.scale = if (cfg.yarn_mscale) 0.1 * @log(f) + 1.0 else 1;
        return r;
    }

    /// LongRoPE (Phi-3.5-MoE, TASK-49) and Llama 3's factors: each pair's frequency divided by its
    /// factor, cos and sin scaled by LongRoPE's `rope_mscale`.
    pub fn longRope(self: *Rope, cfg: Config, factors: []const f32) void
    {
        const fdim: f32 = @floatFromInt(cfg.rotaryDim());
        for (0..self.half) |i|
        {
            self.inv_freq[i] = 1.0 / (factors[i] * std.math.pow(f32, cfg.rope_theta, @as(f32, @floatFromInt(2 * i)) / fdim));
        }
        self.scale = if (cfg.rope_mscale != 0) cfg.rope_mscale else 1;
    }

    /// Rotates each `head_dim` slice of `x` (one token, all heads) in place:
    /// pairs are (i, i + half), as in rotate_half, over the first 2 half dimensions.
    pub fn apply(self: *const Rope, x: []f32, heads: usize, head_dim: usize, pos: usize) void
    {
        var cs: [max_half]f32 = undefined;
        var sn: [max_half]f32 = undefined;
        self.angles(pos, &cs, &sn);
        self.applyAt(x, heads, head_dim, &cs, &sn);
    }

    /// The scaled cos and sin for position `pos`, `half` of each.
    pub fn angles(self: *const Rope, pos: usize, cs: []f32, sn: []f32) void
    {
        if (self.scene) |scene|
        {
            return self.anglesAt(scene.place(pos), cs, sn);
        }
        for (0..self.half) |i|
        {
            const angle = @as(f32, @floatFromInt(pos)) * self.inv_freq[i];
            cs[i] = @cos(angle) * self.scale;
            sn[i] = @sin(angle) * self.scale;
        }
    }

    /// `angles` for a time, row and column, whose pairs alternate.
    fn anglesAt(self: *const Rope, place: [3]usize, cs: []f32, sn: []f32) void
    {
        for (0..self.half) |i|
        {
            const axis: usize = if (i < 3 * self.sections[i % 3]) i % 3 else 0;
            const angle = @as(f32, @floatFromInt(place[axis])) * self.inv_freq[i];
            cs[i] = @cos(angle) * self.scale;
            sn[i] = @sin(angle) * self.scale;
        }
    }

    /// `apply` with the cos and sin from `angles`.
    pub fn applyAt(self: *const Rope, x: []f32, heads: usize, head_dim: usize, cs_all: []const f32, sn_all: []const f32) void
    {
        if (self.adjacent)
        {
            for (0..heads) |h|
            {
                const v = x[h * head_dim ..];
                for (0..self.half) |i|
                {
                    const a = v[2 * i];
                    const b = v[2 * i + 1];
                    v[2 * i] = a * cs_all[i] - b * sn_all[i];
                    v[2 * i + 1] = b * cs_all[i] + a * sn_all[i];
                }
            }
            return;
        }
        for (0..self.half) |i|
        {
            const cs = cs_all[i];
            const sn = sn_all[i];
            for (0..heads) |h|
            {
                const v = x[h * head_dim ..];
                const a = v[i];
                const b = v[i + self.half];
                v[i] = a * cs - b * sn;
                v[i + self.half] = b * cs + a * sn;
            }
        }
    }
};

/// One expert's SwiGLU: down(silu(gate x) * up x), for one token.
pub const Expert = struct {
    gate: Mat,
    up: Mat,
    down: Mat,
    /// Biases of each projection (gpt-oss, TASK-39); empty for none.
    gate_b: []const f32 = &.{},
    up_b: []const f32 = &.{},
    down_b: []const f32 = &.{},
    /// Gates by exact GELU, whatever the routed experts do (Grok-2's dense blocks).
    gelu: bool = false,

    /// How it gates.
    pub fn gating(self: Expert) Gelu
    {
        return if (self.gelu) .exact else expert_gelu;
    }

    /// After the gate and up projections of `rows` calls: their biases, then the activation, into `g`.
    pub fn activate(self: Expert, g: []f32, u: []f32, rows: usize) void
    {
        const f = self.up.rows;
        for (0..rows) |r|
        {
            const gr = g[r * f ..][0..f];
            const ur = u[r * f ..][0..f];
            if (self.ungated())
            {
                for (gr, ur) |*a, b|
                {
                    a.* = relu2(b);
                }
                continue;
            }
            if (self.gate_b.len > 0)
            {
                for (gr, self.gate_b, ur, self.up_b) |*a, ab, *b, bb|
                {
                    a.* += ab;
                    b.* += bb;
                }
            }
            if (swiglu_oai)
            {
                for (gr, ur) |*a, b|
                {
                    a.* = gptoss.swiglu(a.*, b, swiglu_limit);
                }
            }
            else switch (self.gating())
            {
                .exact => for (gr, ur) |*a, b|
                {
                    a.* = gelu(a.*) * b;
                },
                .tanh => for (gr, ur) |*a, b|
                {
                    a.* = geluTanh(a.*) * b;
                },
                .none => for (gr, ur) |*a, b|
                {
                    a.* = glm53.swiglu(a.*, b, swiglu_limit);
                },
            }
        }
    }

    /// After the down projection of `rows` calls: its bias.
    pub fn finish(self: Expert, y: []f32, rows: usize) void
    {
        if (self.down_b.len == 0)
        {
            return;
        }
        const d = self.down.rows;
        for (0..rows) |r|
        {
            for (y[r * d ..][0..d], self.down_b) |*o, b|
            {
                o.* += b;
            }
        }
    }

    /// Whether the GPU's expert kernels can run it: no exact GELU except a dense block's, and biases
    /// only with gpt-oss's SwiGLU.
    pub fn onGpu(self: Expert) bool
    {
        const biased = self.gate_b.len > 0 and self.up_b.len > 0 and self.down_b.len > 0;
        const plain = self.gate_b.len == 0 and self.up_b.len == 0 and self.down_b.len == 0;
        return (expert_gelu != .exact or self.gelu) and if (swiglu_oai) biased else plain;
    }

    /// Nemotron-H's experts (TASK-50): an up and a down projection with a squared ReLU between.
    pub fn ungated(self: Expert) bool
    {
        return self.gate.rows == 0;
    }

    /// Its hidden width.
    pub fn width(self: Expert) usize
    {
        return self.up.rows;
    }

    /// `scratch` needs 3 * d_ff + max(d_model, d_ff) values.
    pub fn forward(self: Expert, x: []const f32, out: []f32, scratch: []f32) void {
        if (gpu_experts) |run|
        {
            const first = [_]u32{ 0, 1 };
            const zero = [_]u32{0};
            const one = [_]f32{1};
            if (run(.{ .experts = &.{self}, .first = &first, .src = &zero, .inv = &zero, .w = &one, .x = x[0..self.up.cols], .n = 1, .k = 1, .y = out[0..self.down.rows] }))
            {
                return;
            }
        }
        self.forwardCpu(x, out, scratch);
    }

    /// `forward` without the GPU.
    pub fn forwardCpu(self: Expert, x: []const f32, out: []f32, scratch: []f32) void {
        const f = self.up.rows;
        const g = scratch[0..f];
        const u = scratch[f..][0..f];
        const row = scratch[2 * f ..][0..@max(self.up.cols, f)];
        if (!self.ungated())
        {
            self.gate.matmul(x, 1, g, row);
        }
        self.up.matmul(x, 1, u, row);
        self.activate(g, u, 1);
        self.down.matmul(g, 1, out, row);
        self.finish(out, 1);
    }
};

/// SwiGLU input clamp for routed experts (TASK-32's GLM-5.3-Flash), 0 for none. Every process
/// that runs experts sets it from its model's config (`LocalExperts.init`, the expert cache).
pub var swiglu_limit: f32 = 0;

/// Routed experts use gpt-oss's SwiGLU (TASK-39), set with `swiglu_limit`.
pub var swiglu_oai: bool = false;

/// Routed experts gate by GELU (TASK-49); Grok-1's exact one runs on the CPU.
pub var expert_gelu: Gelu = .none;

/// How the MoE block reaches its experts.
pub const Moe = struct {
    ctx: *anyopaque,
    /// For each of the `n` rows of `x` (normalized hidden states, n x d_model)
    /// adds sum over j of w[t][j] * expert idx[t][j] (x[t]) to out[t] (zeroed
    /// by the caller). idx and w are n x top_k.
    run: *const fn (ctx: *anyopaque, layer: usize, x: []const f32, n: usize, idx: []const u32, w: []const f32, out: []f32) anyerror!void,
    /// If set, guesses the experts of later layers while the forward pass runs.
    ahead: ?*Lookahead = null,
    /// Called with each guess (TASK-11), before `layer` starts. It may start
    /// loading those experts but must not change any result.
    prefetch: ?*const fn (ctx: *anyopaque, layer: usize, experts: []const u32) anyerror!void = null,
    /// If set, called as each step of `tokens` tokens begins and after it ends, for telemetry.
    mark: ?*const fn (ctx: *anyopaque, begin: bool, tokens: usize) void = null,
    /// If set, caps each expert's calls per layer (TASK-17); `run` skips calls marked `Capacity.skip`.
    capacity: ?*Capacity = null,
};

/// Capacity (TASK-17): the most calls each process, and optionally each expert, takes per layer in one step.
/// Calls past a limit with the lowest gate weights are dropped, so their tokens keep only the residual path.
pub const Capacity = struct {
    /// Calls per layer each rank takes (`rank_limit[r]`), and each expert.
    rank_limit: [max_ranks]u32 = @splat(none),
    expert_limit: u32 = none,
    /// Which rank owns each expert, per expert or per (layer, expert); without it every call is rank 0's.
    owner: ?[]const u8 = null,
    /// The current layer's owners, set by `apply`.
    row: ?[]const u8 = null,
    /// (token, expert) calls routed and dropped, and layer passes that dropped any.
    routed: u64 = 0,
    dropped: u64 = 0,
    layers_over: u64 = 0,

    /// Processes in one split (TASK-33), as the transport's 6-bit rank allows.
    pub const max_ranks = 64;
    pub const none = std.math.maxInt(u32);
    /// Marks a dropped call in `idx`.
    pub const skip = std.math.maxInt(u32);

    /// `factor` times an even share of `nominal` tokens' calls over `share`
    /// of the experts, rounded up; never below 1.
    pub fn limitFor(factor: f32, nominal: usize, cfg: Config, share: usize) u32
    {
        const even = @as(f32, @floatFromInt(nominal * cfg.top_k * share)) / @as(f32, @floatFromInt(cfg.experts));
        return @max(1, @as(u32, @intFromFloat(@min(@ceil(factor * even), 4e9))));
    }

    /// Limits for each rank (`rank_factor`) and each expert (`expert_factor`), 0 for none.
    pub fn init(cfg: Config, nominal: usize, rank_factor: f32, expert_factor: f32, owner: ?[]const u8) Capacity
    {
        var self: Capacity = .{ .owner = owner };
        if (expert_factor > 0)
        {
            self.expert_limit = limitFor(expert_factor, nominal, cfg, 1);
        }
        if (rank_factor > 0)
        {
            for (&self.rank_limit, 0..) |*l, r|
            {
                const owned = ownedShare(cfg, owner, r);
                if (owned > 0)
                {
                    l.* = limitFor(rank_factor, nominal, cfg, owned);
                }
            }
        }
        return self;
    }

    /// Experts rank `r` owns in an average layer, rounded up (TASK-56 places them per layer).
    pub fn ownedShare(cfg: Config, owner: ?[]const u8, r: usize) usize
    {
        const o = owner orelse return if (r == 0) cfg.experts else 0;
        var owned: usize = 0;
        for (o) |x|
        {
            owned += @intFromBool(x == r);
        }
        const layers = o.len / cfg.experts;
        return (owned + layers - 1) / layers;
    }

    fn rankOf(self: *const Capacity, e: u32) usize
    {
        return if (self.row) |o| o[e] else 0;
    }

    /// Drops calls past each expert's limit, then each rank's, keeping the highest gate weights.
    /// `count` holds one entry per expert, `list` one per call.
    pub fn apply(self: *Capacity, layer: usize, idx: []u32, wts: []f32, calls: usize, count: []u32, list: []u32) void
    {
        if (self.owner) |o|
        {
            const e = count.len;
            self.row = if (o.len > e) o[layer * e ..][0..e] else o;
        }
        @memset(count, 0);
        var per_rank: [max_ranks]u32 = @splat(0);
        var over = false;
        for (idx[0..calls]) |e|
        {
            if (e == skip)
            {
                continue;
            }
            count[e] += 1;
            self.routed += 1;
            over = over or count[e] > self.expert_limit;
            const r = self.rankOf(e);
            per_rank[r] += 1;
            over = over or per_rank[r] > self.rank_limit[r];
        }
        if (!over)
        {
            return;
        }
        self.layers_over += 1;
        for (count, 0..) |cnt, e|
        {
            if (cnt > self.expert_limit)
            {
                const ctx: Pick = .{ .cap = self, .expert = @intCast(e) };
                per_rank[self.rankOf(@intCast(e))] -= self.dropOver(idx, wts, calls, list, ctx, self.expert_limit);
            }
        }
        for (per_rank, 0..) |cnt, r|
        {
            if (cnt > self.rank_limit[r])
            {
                _ = self.dropOver(idx, wts, calls, list, .{ .cap = self, .rank = r }, self.rank_limit[r]);
            }
        }
    }

    /// Which calls a limit covers: one expert's, or one rank's.
    const Pick = struct {
        cap: *const Capacity,
        expert: ?u32 = null,
        rank: usize = 0,

        fn has(self: Pick, e: u32) bool
        {
            if (e == skip)
            {
                return false;
            }
            return if (self.expert) |x| e == x else self.cap.rankOf(e) == self.rank;
        }
    };

    /// Keeps the `limit` highest-weight calls `pick` covers; returns how many it dropped.
    fn dropOver(self: *Capacity, idx: []u32, wts: []f32, calls: usize, list: []u32, pick: Pick, limit: u32) u32
    {
        var m: usize = 0;
        for (idx[0..calls], 0..) |x, s|
        {
            if (pick.has(x))
            {
                list[m] = @intCast(s);
                m += 1;
            }
        }
        if (m <= limit)
        {
            return 0;
        }
        const byWeight = struct {
            fn lt(w: []const f32, a: u32, b: u32) bool
            {
                return w[a] > w[b] or (w[a] == w[b] and a < b);
            }
        }.lt;
        std.mem.sort(u32, list[0..m], wts, byWeight);
        for (list[limit..m]) |s|
        {
            idx[s] = skip;
            wts[s] = 0;
        }
        self.dropped += m - limit;
        return @intCast(m - limit);
    }
};

/// The lookahead predictor (TASK-11). After layer S's attention, it applies
/// each later layer T's own MoE norm and router to S's hidden state and keeps
/// the top_k + extra experts per token as T's guess. It needs no training,
/// and the real router still picks the experts that run.
pub const Lookahead = struct {
    /// How many layers ahead to guess: 1 or 2. Layers before that are
    /// guessed from the token embeddings, as early as they can be.
    horizon: usize = 2,
    /// Candidates beyond top_k in each guess.
    extra: usize = 2,
    /// By how far ahead each guess was made: true experts found among the
    /// guesses, and true experts.
    hits: [max_horizon]u64 = @splat(0),
    total: [max_horizon]u64 = @splat(0),
    prefetches: u64 = 0,
    /// Time spent guessing, and in whole layers, for the overhead figure.
    predict_ns: u64 = 0,
    layer_ns: u64 = 0,
    /// Share of guesses replaced with wrong experts, to test miss handling
    /// (TASK-14), and how many were replaced.
    mispredict: f32 = 0,
    replaced: u64 = 0,
    rng: u64 = 0x9E3779B97F4A7C15,

    pub const max_horizon = 2;

    /// A fresh count with the same settings.
    pub fn restart(self: *Lookahead) void
    {
        self.* = .{ .horizon = self.horizon, .extra = self.extra, .mispredict = self.mispredict, .rng = self.rng };
    }

    /// Replaces about a `mispredict` share of one token's guesses with
    /// experts it does not hold.
    fn corrupt(self: *Lookahead, row: []u32, experts: usize) void
    {
        for (row) |*e|
        {
            if (self.uniform() >= self.mispredict)
            {
                continue;
            }
            while (true)
            {
                const r: u32 = @intCast(self.random() % experts);
                if (std.mem.indexOfScalar(u32, row, r) == null)
                {
                    e.* = r;
                    break;
                }
            }
            self.replaced += 1;
        }
    }

    fn random(self: *Lookahead) u64
    {
        self.rng +%= 0x9E3779B97F4A7C15;
        var z = self.rng;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    fn uniform(self: *Lookahead) f32
    {
        return @as(f32, @floatFromInt(self.random() >> 40)) / 16777216.0;
    }

    pub fn recall(self: Lookahead, h: usize) f64
    {
        if (self.total[h - 1] == 0)
        {
            return 0;
        }
        return @as(f64, @floatFromInt(self.hits[h - 1])) / @as(f64, @floatFromInt(self.total[h - 1]));
    }

    pub fn overhead(self: Lookahead) f64
    {
        if (self.layer_ns == 0)
        {
            return 0;
        }
        return @as(f64, @floatFromInt(self.predict_ns)) / @as(f64, @floatFromInt(self.layer_ns));
    }
};

pub const Layer = struct {
    attn_norm: []f32,
    /// Attention weights; empty in a Gated DeltaNet layer. With a gate, `q` gives each head's query then its gate.
    q: Mat = Mat.empty,
    k: Mat = Mat.empty,
    v: Mat = Mat.empty,
    o: Mat = Mat.empty,
    q_norm: []f32 = &.{},
    k_norm: []f32 = &.{},
    ffn_norm: []f32,
    router: Mat,
    /// Set in a Gated DeltaNet layer (TASK-29).
    lin: ?Linear = null,
    /// The shared expert every token goes through, scaled by a sigmoid of `shared_gate` dotted with the input.
    shared: ?Expert = null,
    shared_gate: []f32 = &.{},
    /// With hyper-connections (TASK-31), the mixes in place of `attn_norm` and `ffn_norm`.
    hc_attn: ?Hyper = null,
    hc_ffn: ?Hyper = null,
    /// QSA's indexer, in an attention layer of a model with QSA.
    indexer: ?Indexer = null,
    /// The n-gram embedding, in its one layer.
    ple: ?PleLayer = null,
    /// In place of attention: KDA, or MLA with a DSA indexer (GLM-5.3-Flash, TASK-32),
    /// or MLA with decoupled rope (DeepSeek V3, TASK-39).
    kda: ?glm53.Kda = null,
    mla_dsa: ?glm53.Mla = null,
    mla_rope: ?deepseek.Mla = null,
    /// With mHC (GLM-5.3-Flash), the mixes of the streams before attention and the feed-forward
    /// block, each followed by its norm.
    mhc_attn: ?glm53.Hc = null,
    mhc_ffn: ?glm53.Hc = null,
    /// A dense layer's feed-forward block (`router` is then empty), or ungated shared experts.
    mlp: ?Expert = null,
    /// A sigmoid router's choice bias; empty for none.
    route_bias: []f32 = &.{},
    /// Attention and router biases, sinks and a window (gpt-oss's, TASK-39; Qwen2-MoE's query, key and value biases).
    extras: ?gptoss.Parts = null,
    /// TASK-49: LayerNorm biases (Phi-3.5-MoE), empty for none.
    attn_norm_b: []f32 = &.{},
    ffn_norm_b: []f32 = &.{},
    /// Norms on attention's and the MoE block's outputs (Grok-1), empty for none.
    post_attn_norm: []f32 = &.{},
    post_ffn_norm: []f32 = &.{},
    /// The dense block beside the MoE block, and its norm (Arctic).
    par: ?Expert = null,
    par_norm: []f32 = &.{},
    /// TASK-50: a Mamba-2 mixer in place of attention, and LatentMoE's projections to the
    /// experts' size and back (empty for none).
    mamba: ?mamba.Weights = null,
    latent_down: Mat = Mat.empty,
    latent_up: Mat = Mat.empty,
    /// TASK-53: MiniMax's lightning attention in place of attention.
    lightning: ?lightning.Weights = null,
};

/// A hyper-connection (TASK-31): an RMSNorm over each stream (`norm`, streams x d_model),
/// a low-rank gate (`down`, then `up`) that mixes the streams into one input, and with
/// `inject` rows after `down`'s, each stream's weight for the block's output.
pub const Hyper = struct {
    norm: []f32,
    /// hc_rank rows, then `streams` inject rows unless this is the final mix.
    down: Mat,
    up: Mat,
    inject: bool,
};

/// QSA's indexer (TASK-31): query heads and one key, each with an RMSNorm.
pub const Indexer = struct {
    q: Mat,
    k: Mat,
    q_norm: []f32,
    k_norm: []f32,
};

/// The n-gram embedding's layer weights (TASK-31); the table itself is in `Weights.ple`.
pub const PleLayer = struct {
    key: Mat,
    value: Mat,
    norm_key: []f32,
    norm_query: []f32,
    norm_conv: []f32,
    /// residual() rows of ple_conv taps, oldest input first.
    conv: []f32,
};

/// The n-gram embedding's hashed tables (TASK-31): one table per hash head, stacked
/// as `offsets` and `sizes` say, and each n-gram position's multiplier.
pub const Ple = struct {
    /// Without bytes when its rows are read through `Weights.rows`.
    table: Mat,
    /// Where it starts in the model's file.
    at: u64 = 0,
    mult: [Config.max_ngram]u64,
    offsets: [Config.max_ple_heads]u64,
    sizes: [Config.max_ple_heads]u64,
};

/// A Gated DeltaNet layer's weights, in llama.cpp's layout: value heads tiled,
/// so value head h reads key head h mod key heads, and `a` already -exp(A_log).
pub const Linear = struct {
    /// Queries, keys, values (convDim rows), then the output gate, beta, and alpha projections.
    qkv: Mat,
    z: Mat,
    beta: Mat,
    alpha: Mat,
    a: []f32,
    dt_bias: []f32,
    /// convDim rows of ssm_conv taps, oldest input first.
    conv: []f32,
    norm: []f32,
    out: Mat,
};

/// Reads table rows that are not in this process's memory (`tables.zig`): the bytes of each
/// row starting at one of `offsets` in the model's file, `row` bytes apiece.
pub const TableRows = struct {
    ctx: *anyopaque,
    read: *const fn (ctx: *anyopaque, a: std.mem.Allocator, offsets: []const u64, row: usize, out: []u8) anyerror!void,
};

/// Rows `ids` of a table that starts at `at` in the model's file, dequantized.
pub fn tableRows(a: std.mem.Allocator, rows: ?TableRows, table: Mat, at: u64, ids: []const u64, out: []f32) !void
{
    const cols = table.cols;
    if (table.bytes.len > 0)
    {
        for (ids, 0..) |id, i|
        {
            table.row(@intCast(id), out[i * cols ..][0..cols]);
        }
        return;
    }
    const src = rows orelse return error.TableNotLoaded;
    const rb = table.rowBytes();
    const offsets = try a.alloc(u64, ids.len);
    for (offsets, ids) |*o, id|
    {
        o.* = at + id * rb;
    }
    const raw = try a.alloc(u8, ids.len * rb);
    try src.read(src.ctx, a, offsets, rb, raw);
    for (0..ids.len) |i|
    {
        try quant.dequantize(table.format, raw[i * rb ..][0..rb], out[i * cols ..][0..cols]);
    }
}

/// Every weight except the experts, pointing into a region loaded by a plan
/// (norm vectors are copied out as aligned f32).
pub const Weights = struct {
    cfg: Config,
    embed: Mat,
    layers: []Layer,
    /// Empty with hyper-connections, which end in `out_hc` instead.
    out_norm: []f32,
    head: Mat,
    out_hc: ?Hyper = null,
    ple: ?Ple = null,
    /// LongCat's n-gram tables and their projections to the model's width (TASK-53), empty for none.
    ngram_tables: []Mat = &.{},
    ngram_projs: []Mat = &.{},
    /// Where each starts in the model's file.
    ngram_at: []u64 = &.{},
    /// Reads the n-gram tables' rows when they are not in memory.
    rows: ?TableRows = null,
    /// TASK-49: the output norm's bias and the head's (Phi-3.5-MoE), empty for none.
    out_norm_b: []f32 = &.{},
    head_b: []f32 = &.{},
    /// LongRoPE's factor per rotated pair, for contexts up to the original length and past it (Phi-3.5-MoE).
    rope_short: []f32 = &.{},
    rope_long: []f32 = &.{},
    arena: std.heap.ArenaAllocator,

    pub fn deinit(self: *Weights) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// The non-expert tensors' byte ranges but the n-gram tables', to add to a load plan.
    pub fn ranges(gpa: std.mem.Allocator, h: gguf.Header) ![]loader.Range {
        var list: std.ArrayList(loader.Range) = .empty;
        for (h.tensors) |t| {
            if (std.mem.indexOf(u8, t.name, "_exps.") != null or @import("tables.zig").isTable(t.name)) continue;
            try list.append(gpa, .{ .offset = t.offset, .len = t.bytes });
        }
        return list.toOwnedSlice(gpa);
    }

    /// Loaded as the model's family says.
    pub fn init(gpa: std.mem.Allocator, h: gguf.Header, cfg: Config, plan: loader.Plan, region: []const u8) !Weights
    {
        return (try families.find(h)).weights(gpa, h, cfg, plan, region);
    }

    /// The layout most families share: attention or Gated DeltaNet layers, each with experts.
    pub fn standard(gpa: std.mem.Allocator, h: gguf.Header, cfg: Config, plan: loader.Plan, region: []const u8) anyerror!Weights
    {
        var self: Weights = .{ .cfg = cfg, .embed = undefined, .layers = undefined, .out_norm = undefined, .head = undefined, .arena = .init(gpa) };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        const Get = struct {
            hh: gguf.Header,
            p: loader.Plan,
            reg: []const u8,
            al: std.mem.Allocator,
            fn info(s: @This(), name: []const u8) !gguf.TensorInfo {
                return s.hh.tensor(name) orelse {
                    std.log.err("missing tensor {s}", .{name});
                    return error.MissingTensor;
                };
            }
            fn mat(s: @This(), name: []const u8, rows: usize, cols: usize) !Mat {
                const t = try s.info(name);
                if (t.dims[0] != cols or t.dims[1] != rows) {
                    std.log.err("{s}: dims {any}, expected [{d}, {d}]", .{ name, t.dims[0..t.ndim], cols, rows });
                    return error.BadShape;
                }
                return .{ .format = t.format, .rows = rows, .cols = cols, .bytes = s.p.locate(s.reg, .{ .offset = t.offset, .len = t.bytes }) };
            }
            fn vec(s: @This(), name: []const u8, n: usize) ![]f32 {
                const m = try s.mat(name, 1, n);
                const out = try s.al.alloc(f32, n);
                try quant.dequantize(m.format, m.bytes, out);
                return out;
            }
            /// A tensor of any shape holding `n` values, as floats.
            fn flat(s: @This(), name: []const u8, n: usize) ![]f32 {
                const t = try s.info(name);
                var count: usize = 1;
                for (t.dims[0..t.ndim]) |dim|
                {
                    count *= @intCast(dim);
                }
                if (count != n)
                {
                    std.log.err("{s}: dims {any}, expected {d} values", .{ name, t.dims[0..t.ndim], n });
                    return error.BadShape;
                }
                const out = try s.al.alloc(f32, n);
                try quant.dequantize(t.format, s.p.locate(s.reg, .{ .offset = t.offset, .len = t.bytes }), out);
                return out;
            }
        };
        const g: Get = .{ .hh = h, .p = plan, .reg = region, .al = a };
        const d = cfg.d_model;
        const hyper = cfg.streams > 1;
        const R = cfg.residual();
        const Hc = struct {
            fn get(gg: Get, c: Config, prefix: []const u8, inject: bool) !Hyper
            {
                var b: [64]u8 = undefined;
                const fmt = std.fmt.bufPrint;
                const r = c.residual();
                return .{
                    .norm = try gg.vec(fmt(&b, "{s}_norm.weight", .{prefix}) catch unreachable, r),
                    .down = if (inject) try gg.mat(fmt(&b, "{s}_down_inject.weight", .{prefix}) catch unreachable, c.hc_rank + c.streams, r) else try gg.mat(fmt(&b, "{s}_down.weight", .{prefix}) catch unreachable, c.hc_rank, r),
                    .up = try gg.mat(fmt(&b, "{s}_up.weight", .{prefix}) catch unreachable, r, c.hc_rank),
                    .inject = inject,
                };
            }
        };
        self.embed = try g.mat("token_embd.weight", cfg.vocab, d);
        // Tied embeddings (ERNIE 4.5, Hunyuan): the file has no output.weight.
        self.head = if (h.tensor("output.weight") != null) try g.mat("output.weight", cfg.vocab, d) else self.embed;
        if (hyper)
        {
            self.out_norm = &.{};
            self.out_hc = try Hc.get(g, cfg, "output_hc", false);
        }
        else
        {
            self.out_norm = try g.vec("output_norm.weight", d);
        }
        if (h.tensor("output_norm.bias") != null)
        {
            self.out_norm_b = try g.vec("output_norm.bias", d);
        }
        if (h.tensor("output.bias") != null)
        {
            self.head_b = try g.flat("output.bias", cfg.vocab);
        }
        if (cfg.rope_mscale != 0)
        {
            const half = cfg.rotaryDim() / 2;
            self.rope_short = try g.flat("rope_factors_short.weight", half);
            self.rope_long = try g.flat("rope_factors_long.weight", half);
        }
        else if (cfg.rope_freqs)
        {
            // Llama 3's rope scaling (Llama 4): one set of factors for every context length.
            self.rope_short = try g.flat("rope_freqs.weight", cfg.rotaryDim() / 2);
            self.rope_long = self.rope_short;
        }
        if (cfg.ple_layer != null)
        {
            const t = try g.info("per_layer_token_embd.weight");
            if (t.dims[0] != cfg.ple_row)
            {
                return error.BadShape;
            }
            var p: Ple = .{ .table = undefined, .at = t.offset, .mult = @splat(0), .offsets = @splat(0), .sizes = @splat(0) };
            p.table = .{ .format = t.format, .rows = @intCast(t.dims[1]), .cols = cfg.ple_row, .bytes = plan.find(region, .{ .offset = t.offset, .len = t.bytes }) orelse &.{} };
            // The keys carry the file's architecture as their prefix.
            const arch = h.getString("general.architecture").?;
            var kb: [3][96]u8 = undefined;
            const mult_key = std.fmt.bufPrint(&kb[0], "{s}.ple.layer_multipliers", .{arch}) catch return error.MissingKey;
            const offsets_key = std.fmt.bufPrint(&kb[1], "{s}.ple.head_offsets", .{arch}) catch return error.MissingKey;
            const sizes_key = std.fmt.bufPrint(&kb[2], "{s}.ple.head_vocab_sizes", .{arch}) catch return error.MissingKey;
            for (0..cfg.ple_ngram) |i|
            {
                p.mult[i] = @bitCast(h.intAt(mult_key, i) orelse return error.MissingKey);
            }
            for (0..cfg.pleHeads()) |i|
            {
                p.offsets[i] = @bitCast(h.intAt(offsets_key, i) orelse return error.MissingKey);
                p.sizes[i] = @bitCast(h.intAt(sizes_key, i) orelse return error.MissingKey);
                if (p.sizes[i] == 0 or p.offsets[i] + p.sizes[i] > p.table.rows)
                {
                    return error.BadShape;
                }
            }
            self.ple = p;
        }
        self.layers = try a.alloc(Layer, cfg.layers);
        for (self.layers, 0..) |*l, i| {
            var buf: [64]u8 = undefined;
            const n = struct {
                fn f(b: []u8, layer: usize, s: []const u8) []const u8 {
                    return std.fmt.bufPrint(b, "blk.{d}.{s}.weight", .{ layer, s }) catch unreachable;
                }
            }.f;
            const qn = if (cfg.qk_norm == .whole) cfg.qDim() else cfg.head_dim;
            const kn = if (cfg.qk_norm == .whole) cfg.kvDim() else cfg.head_dim;
            const moe_here = cfg.moeAt(i);
            const ne = if (moe_here) try expertsAt(h, cfg, i) else 0;
            l.* = .{
                .attn_norm = if (hyper) &.{} else try g.vec(n(&buf, i, "attn_norm"), d),
                .ffn_norm = if (hyper or !cfg.hasFfn(i) or cfg.single_block) &.{} else try g.vec(n(&buf, i, cfg.ffn_norm_name), d),
                .router = if (!moe_here) Mat.empty else try g.mat(n(&buf, i, "ffn_gate_inp"), ne, d),
            };
            if (cfg.single_block)
            {
                // Nemotron-H's one block per layer: its norm comes before whichever block it has.
                l.ffn_norm = l.attn_norm;
            }
            if (cfg.norm == .layer)
            {
                var b2: [64]u8 = undefined;
                const ab = std.fmt.bufPrint(&b2, "blk.{d}.attn_norm.bias", .{i}) catch unreachable;
                if (h.tensor(ab) != null)
                {
                    l.attn_norm_b = try g.vec(ab, d);
                }
                const fb = std.fmt.bufPrint(&b2, "blk.{d}.{s}.bias", .{ i, cfg.ffn_norm_name }) catch unreachable;
                if (h.tensor(fb) != null)
                {
                    l.ffn_norm_b = try g.vec(fb, d);
                }
            }
            if (cfg.post_norms)
            {
                // Grok-1's converter names the norm after the MoE block either way.
                l.post_attn_norm = try g.vec(n(&buf, i, "attn_output_norm"), d);
                const post = if (h.tensor(n(&buf, i, "layer_output_norm")) != null) "layer_output_norm" else "post_ffw_norm";
                l.post_ffn_norm = try g.vec(n(&buf, i, post), d);
            }
            if (cfg.parallel_dense)
            {
                l.par_norm = try g.vec(n(&buf, i, "ffn_norm"), d);
                l.par = .{
                    .gate = try g.mat(n(&buf, i, "ffn_gate"), cfg.dense_ff, d),
                    .up = try g.mat(n(&buf, i, "ffn_up"), cfg.dense_ff, d),
                    .down = try g.mat(n(&buf, i, "ffn_down"), d, cfg.dense_ff),
                };
            }
            if (cfg.relu2 and !moe_here and cfg.hasFfn(i))
            {
                // Nemotron-H's dense layers: up, squared ReLU, down, each layer its own width.
                const ff = try rowsOf(h, n(&buf, i, "ffn_up"));
                l.mlp = .{
                    .gate = Mat.empty,
                    .up = try g.mat(n(&buf, i, "ffn_up"), ff, d),
                    .down = try g.mat(n(&buf, i, "ffn_down"), d, ff),
                };
            }
            else if (!moe_here and cfg.hasFfn(i))
            {
                // Leading dense layers (dots.llm1, GLM-4.5, ERNIE 4.5, Ling 2; TASK-48).
                l.mlp = .{
                    .gate = try g.mat(n(&buf, i, "ffn_gate"), cfg.dense_ff, d),
                    .up = try g.mat(n(&buf, i, "ffn_up"), cfg.dense_ff, d),
                    .down = try g.mat(n(&buf, i, "ffn_down"), d, cfg.dense_ff),
                };
            }
            else if (moe_here)
            {
                if (cfg.dense_beside != 0)
                {
                    l.mlp = .{
                        .gate = try g.mat(n(&buf, i, "ffn_gate"), cfg.dense_ff, d),
                        .up = try g.mat(n(&buf, i, "ffn_up"), cfg.dense_ff, d),
                        .down = try g.mat(n(&buf, i, "ffn_down"), d, cfg.dense_ff),
                        .gelu = true,
                    };
                }
                // A router's choice bias (sigmoid routers, and ERNIE 4.5's softmax one).
                var b2: [64]u8 = undefined;
                const bias = std.fmt.bufPrint(&b2, "blk.{d}.exp_probs_b.bias", .{i}) catch unreachable;
                if (h.tensor(bias) != null)
                {
                    l.route_bias = try g.flat(bias, ne);
                }
                if (cfg.latent != 0)
                {
                    l.latent_down = try g.mat(n(&buf, i, "ffn_latent_down"), cfg.latent, d);
                    l.latent_up = try g.mat(n(&buf, i, "ffn_latent_up"), d, cfg.latent);
                }
            }
            if (hyper)
            {
                var b2: [64]u8 = undefined;
                l.hc_attn = try Hc.get(g, cfg, std.fmt.bufPrint(&b2, "blk.{d}.hc_attn", .{i}) catch unreachable, true);
                l.hc_ffn = try Hc.get(g, cfg, std.fmt.bufPrint(&b2, "blk.{d}.hc_ffn", .{i}) catch unreachable, true);
            }
            if (cfg.ple_layer == i)
            {
                const e = cfg.pleHeads() * cfg.ple_row;
                l.ple = .{
                    .key = try g.mat(n(&buf, i, "ple_key"), R, e),
                    .value = try g.mat(n(&buf, i, "ple_value"), d, e),
                    .norm_key = try g.vec(n(&buf, i, "ple_norm_key"), R),
                    .norm_query = try g.vec(n(&buf, i, "ple_norm_query"), R),
                    .norm_conv = try g.vec(n(&buf, i, "ple_norm_conv"), R),
                    .conv = try g.flat(n(&buf, i, "ple_conv1d"), R * cfg.ple_conv),
                };
            }
            if (!cfg.hasMixer(i))
            {
                // A Nemotron-H layer with only a feed-forward block.
            }
            else if (cfg.recurrent(i) and cfg.mamba_heads != 0)
            {
                l.mamba = try mambaWeights(g, h, cfg, i);
            }
            else if (cfg.recurrent(i) and cfg.lightning)
            {
                const inner = cfg.qDim();
                l.lightning = .{
                    .qkv = try g.mat(n(&buf, i, "attn_qkv"), 3 * inner, d),
                    .gate = try g.mat(n(&buf, i, "attn_gate"), inner, d),
                    .norm = try g.vec(n(&buf, i, "attn_norm_2"), inner),
                    .out = try g.mat(n(&buf, i, "attn_output"), d, inner),
                };
            }
            else if (cfg.recurrent(i) and cfg.ssm_merged)
            {
                // llama.cpp merges weights that read the same input: [qkv; z] and [beta; alpha].
                var b2: [64]u8 = undefined;
                const inner = cfg.ssm_v_heads * cfg.ssm_dv;
                const qkvz = try g.mat(n(&buf, i, "attn_qkv_gate"), cfg.convDim() + inner, d);
                const ba = try g.mat(n(&buf, i, "ssm_beta_alpha"), 2 * cfg.ssm_v_heads, d);
                l.lin = .{
                    .qkv = qkvz.rowRange(0, cfg.convDim()),
                    .z = qkvz.rowRange(cfg.convDim(), inner),
                    .beta = ba.rowRange(0, cfg.ssm_v_heads),
                    .alpha = ba.rowRange(cfg.ssm_v_heads, cfg.ssm_v_heads),
                    .a = try g.flat(std.fmt.bufPrint(&b2, "blk.{d}.ssm_a", .{i}) catch unreachable, cfg.ssm_v_heads),
                    .dt_bias = try g.flat(std.fmt.bufPrint(&b2, "blk.{d}.ssm_dt.bias", .{i}) catch unreachable, cfg.ssm_v_heads),
                    .conv = try g.flat(std.fmt.bufPrint(&b2, "blk.{d}.ssm_conv1d.weight", .{i}) catch unreachable, cfg.convDim() * cfg.ssm_conv),
                    .norm = try g.vec(n(&buf, i, "ssm_norm"), cfg.ssm_dv),
                    .out = try g.mat(n(&buf, i, "ssm_out"), d, inner),
                };
            }
            else if (cfg.recurrent(i))
            {
                var b2: [64]u8 = undefined;
                const inner = cfg.ssm_v_heads * cfg.ssm_dv;
                const conv = try g.flat(std.fmt.bufPrint(&b2, "blk.{d}.ssm_conv1d.weight", .{i}) catch unreachable, cfg.convDim() * cfg.ssm_conv);
                var beta: Mat = undefined;
                var alpha: Mat = undefined;
                if (cfg.ssm_grouped)
                {
                    // Qwen3-Next's ssm_ba holds each key head's betas, then its alphas.
                    const vh = cfg.ssm_v_heads;
                    const per = vh / cfg.ssm_k_heads;
                    const ba = try g.mat(n(&buf, i, "ssm_ba"), 2 * vh, d);
                    const order = try a.alloc(usize, 2 * vh);
                    for (0..vh) |hh|
                    {
                        order[hh] = (hh / per) * 2 * per + hh % per;
                        order[vh + hh] = order[hh] + per;
                    }
                    beta = try ba.gatherRows(a, order[0..vh]);
                    alpha = try ba.gatherRows(a, order[vh..]);
                }
                else
                {
                    beta = try g.mat(n(&buf, i, "ssm_beta"), cfg.ssm_v_heads, d);
                    alpha = try g.mat(n(&buf, i, "ssm_alpha"), cfg.ssm_v_heads, d);
                }
                l.lin = .{
                    .qkv = try g.mat(n(&buf, i, "attn_qkv"), cfg.convDim(), d),
                    .z = try g.mat(n(&buf, i, "attn_gate"), inner, d),
                    .beta = beta,
                    .alpha = alpha,
                    .a = try g.flat(std.fmt.bufPrint(&b2, "blk.{d}.ssm_a", .{i}) catch unreachable, cfg.ssm_v_heads),
                    .dt_bias = try g.flat(std.fmt.bufPrint(&b2, "blk.{d}.ssm_dt.bias", .{i}) catch unreachable, cfg.ssm_v_heads),
                    .conv = conv,
                    .norm = try g.vec(n(&buf, i, "ssm_norm"), cfg.ssm_dv),
                    .out = try g.mat(n(&buf, i, "ssm_out"), d, inner),
                };
            }
            else
            {
                const gate: usize = if (cfg.attn_gate) 2 else 1;
                if (h.tensor(n(&buf, i, "attn_qkv")) != null and gate == 1)
                {
                    // One fused projection, rows in query, key, value order (Ling 2).
                    const qkv = try g.mat(n(&buf, i, "attn_qkv"), cfg.qDim() + 2 * cfg.kvDim(), d);
                    l.q = qkv.rowRange(0, cfg.qDim());
                    l.k = qkv.rowRange(cfg.qDim(), cfg.kvDim());
                    l.v = qkv.rowRange(cfg.qDim() + cfg.kvDim(), cfg.kvDim());
                }
                else
                {
                    l.q = try g.mat(n(&buf, i, "attn_q"), gate * cfg.qDim(), d);
                    l.k = try g.mat(n(&buf, i, "attn_k"), cfg.kvDim(), d);
                    l.v = try g.mat(n(&buf, i, "attn_v"), cfg.kvDim(), d);
                }
                l.o = try g.mat(n(&buf, i, "attn_output"), d, cfg.qDim());
                if (cfg.qk_norm != .none and cfg.qk_norm != .unit)
                {
                    l.q_norm = try g.vec(n(&buf, i, "attn_q_norm"), qn);
                    l.k_norm = try g.vec(n(&buf, i, "attn_k_norm"), kn);
                }
                if (cfg.attn_bias or cfg.attn_out_bias or cfg.attn_sinks or cfg.router_bias)
                {
                    l.extras = try gptoss.parts(h, plan, region, a, cfg, i);
                }
                if (cfg.qsa_heads > 0)
                {
                    l.indexer = .{
                        .q = try g.mat(n(&buf, i, "indexer.q_proj"), cfg.qsa_heads * cfg.qsa_dim, d),
                        .k = try g.mat(n(&buf, i, "indexer.k_proj"), cfg.qsa_dim, d),
                        .q_norm = try g.vec(n(&buf, i, "indexer.q_norm"), cfg.qsa_dim),
                        .k_norm = try g.vec(n(&buf, i, "indexer.k_norm"), cfg.qsa_dim),
                    };
                }
            }
            if (cfg.shared_ff != 0 and moe_here)
            {
                const se: Expert = .{
                    .gate = if (cfg.relu2) Mat.empty else try g.mat(n(&buf, i, "ffn_gate_shexp"), cfg.shared_ff, d),
                    .up = try g.mat(n(&buf, i, "ffn_up_shexp"), cfg.shared_ff, d),
                    .down = try g.mat(n(&buf, i, "ffn_down_shexp"), d, cfg.shared_ff),
                };
                if (h.tensor(n(&buf, i, "ffn_gate_inp_shexp")) != null)
                {
                    l.shared = se;
                    l.shared_gate = try g.flat(n(&buf, i, "ffn_gate_inp_shexp"), d);
                }
                else
                {
                    // Ungated shared experts (TASK-48), added as DeepSeek's are.
                    l.mlp = se;
                }
            }
        }
        return self;
    }

    /// A Mamba-2 layer's weights, with Bolt's output scales where the file has them (TASK-50), or a Mamba-1 layer's (TASK-52).
    fn mambaWeights(g: anytype, h: gguf.Header, cfg: Config, i: usize) !mamba.Weights
    {
        const inner = cfg.mambaInner();
        const cd = cfg.convDim();
        const heads = cfg.mamba_heads;
        var nb: [64]u8 = undefined;
        const name = struct {
            fn f(b: []u8, layer: usize, s: []const u8) []const u8 {
                return std.fmt.bufPrint(b, "blk.{d}.{s}", .{ layer, s }) catch unreachable;
            }
        }.f;
        const conv_b = if (h.tensor(name(&nb, i, "ssm_conv1d.bias")) != null) try g.flat(name(&nb, i, "ssm_conv1d.bias"), cd) else try g.al.alloc(f32, cd);
        if (h.tensor(name(&nb, i, "ssm_conv1d.bias")) == null)
        {
            @memset(conv_b, 0);
        }
        if (cfg.mamba_dt_rank != 0)
        {
            const rank = cfg.mamba_dt_rank;
            const ns = cfg.mamba_state;
            return .{
                .in = try g.mat(name(&nb, i, "ssm_in.weight"), 2 * inner, cfg.d_model),
                .conv = try g.flat(name(&nb, i, "ssm_conv1d.weight"), cd * cfg.ssm_conv),
                .conv_b = conv_b,
                .dt_bias = try g.flat(name(&nb, i, "ssm_dt.bias"), inner),
                .a = try g.flat(name(&nb, i, "ssm_a"), inner * ns),
                .d = try g.flat(name(&nb, i, "ssm_d"), inner),
                .out = try g.mat(name(&nb, i, "ssm_out.weight"), cfg.d_model, inner),
                .x = try g.mat(name(&nb, i, "ssm_x.weight"), rank + 2 * ns, inner),
                .dt_norm = try g.flat(name(&nb, i, "ssm_dt_norm.weight"), rank),
                .b_norm = try g.flat(name(&nb, i, "ssm_b_norm.weight"), ns),
                .c_norm = try g.flat(name(&nb, i, "ssm_c_norm.weight"), ns),
                .dt = try g.mat(name(&nb, i, "ssm_dt.weight"), inner, rank),
            };
        }
        return .{
            .in = try g.mat(name(&nb, i, "ssm_in.weight"), inner + cd + heads, cfg.d_model),
            .conv = try g.flat(name(&nb, i, "ssm_conv1d.weight"), cd * cfg.ssm_conv),
            .conv_b = conv_b,
            .dt_bias = try g.flat(name(&nb, i, "ssm_dt.bias"), heads),
            .a = try g.flat(name(&nb, i, "ssm_a"), heads),
            .d = try g.flat(name(&nb, i, "ssm_d"), heads),
            .norm = try g.flat(name(&nb, i, "ssm_norm.weight"), inner),
            .out = try g.mat(name(&nb, i, "ssm_out.weight"), cfg.d_model, inner),
            .in_scale = if (h.tensor(name(&nb, i, "ssm_in.scale")) != null) (try g.flat(name(&nb, i, "ssm_in.scale"), 1))[0] else 1,
            .out_scale = if (h.tensor(name(&nb, i, "ssm_out.scale")) != null) (try g.flat(name(&nb, i, "ssm_out.scale"), 1))[0] else 1,
        };
    }
};

/// The experts of MoE layer `layer`: its router's rows, which differ by layer in Bolt (TASK-50).
pub fn expertsAt(h: gguf.Header, cfg: Config, layer: usize) !usize
{
    if (!cfg.per_layer_experts)
    {
        return cfg.experts;
    }
    var buf: [64]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate_inp.weight", .{layer}) catch unreachable;
    const rows = try rowsOf(h, name);
    if (rows == 0 or rows > cfg.experts)
    {
        return error.BadShape;
    }
    return rows;
}

/// A matrix tensor's rows.
fn rowsOf(h: gguf.Header, name: []const u8) !usize
{
    const t = h.tensor(name) orelse
    {
        std.log.err("missing tensor {s}", .{name});
        return error.MissingTensor;
    };
    return @intCast(t.dims[1]);
}

/// Per-layer values recorded during `forward`, for comparison with the
/// reference: hidden state after each layer (layers x n x d_model) and the
/// chosen experts (layers x n x top_k).
pub const Trace = struct {
    /// layers x n x residual(): with hyper-connections, every stream.
    hidden: []f32,
    topk: []u32,
    /// With QSA (TASK-31): per attention layer and token, the blocks it kept in
    /// ascending order (attention layers x n x qsaTop()), or -1s where it kept every block.
    qsa: []i32 = &.{},
    /// Optional, layers x n: each token's gap between its k-th and (k+1)-th router choice score.
    gaps: []f32 = &.{},
};

/// Top-k of `p` by value, largest first; ties go to the lower index (as
/// torch.topk does on CPU in practice).
pub fn topK(p: []const f32, k: usize, idx: []u32, val: []f32) void {
    for (0..k) |j| {
        var best: ?usize = null;
        for (p, 0..) |v, e| {
            var taken = false;
            for (idx[0..j]) |x| taken = taken or x == e;
            if (taken) continue;
            if (best == null or v > p[best.?]) best = e;
        }
        idx[j] = @intCast(best.?);
        val[j] = p[best.?];
    }
}

/// Keys (after QK norm and rotary) and values for every position seen so
/// far, per layer, so each new token attends to them without recomputing.
/// Each position is one row of keys and one of values, `row` bytes each, in `format` (TASK-27).
pub const KvCache = struct {
    cap: usize,
    d: usize,
    kv_heads: usize,
    format: KvFormat = .f32,
    /// Bytes per position of the keys (index 0) and the values (1).
    row: [2]usize,
    /// Bytes from one layer's first position to the next layer's: whole pages, for O_DIRECT.
    layer_bytes: [2]usize = .{ 0, 0 },
    len: usize = 0,
    k: []u8,
    v: []u8,
    /// Device addresses of `k` and `v` when a GPU reads them in place, else 0.
    dev_k: u64 = 0,
    dev_v: u64 = 0,
    /// Set for a cache whose cold middle lives on NVMe (TASK-12); `k` and `v` are then empty.
    tier: ?Tier = null,
    /// Each Gated DeltaNet layer's state after `len` positions (TASK-29), `state_floats` apiece.
    state: []f32 = &.{},
    state_floats: usize = 0,
    /// Device address of `state` when a GPU updates it in place, else 0.
    dev_state: u64 = 0,
    /// QSA (TASK-31), per attention layer: each position's indexer key, then each complete block's
    /// pooled key, `qsa_floats` apiece.
    qsa: []f32 = &.{},
    qsa_floats: usize = 0,
    qsa_dim: usize = 0,
    /// Device address of `qsa` when a GPU reads it in place, else 0.
    dev_qsa: u64 = 0,
    /// The same for `dsa`.
    dev_dsa: u64 = 0,
    /// DSA (TASK-32), per MLA layer: each position's indexer key and pooling gate, then each
    /// complete pool's key, `dsa_floats` apiece.
    dsa: []f32 = &.{},
    dsa_floats: usize = 0,
    dsa_dim: usize = 0,
    dsa_pool: usize = 1,
    /// The n-gram embedding's state (TASK-31): the last tokens before `len`, and its convolution's past inputs.
    ple_ctx: [Config.max_ngram]u32 = @splat(0),
    ple_eos: u32 = 0,
    ple_conv: []f32 = &.{},
    /// LongCat's n-gram embedding (TASK-53): every position's token, which its n-grams read back over.
    tokens: []u32 = &.{},
    /// The conversation's images (TASK-75), whose embeddings replace their tokens' own.
    scene: ?*const vision.Scene = null,

    /// Where a tiered cache keeps its positions (`kv_tier.zig`). Attention
    /// on it runs on the GPU only.
    pub const Tier = struct {
        ctx: *anyopaque,
        /// Takes `n` new positions' keys and values (n x kvd each) from `pos0` on.
        store: *const fn (ctx: *anyopaque, layer: usize, pos0: usize, n: usize, k: []const f32, v: []const f32) void,
        /// Device addresses of every tile of `layer` up to `len` positions, once they are readable.
        tiles: *const fn (ctx: *anyopaque, layer: usize, len: usize, out_k: []u64, out_v: []u64) anyerror!void,
        /// Called before a forward pass over positions `len` on, and after it with the new length.
        begin: *const fn (ctx: *anyopaque, len: usize) anyerror!void,
        end: *const fn (ctx: *anyopaque, len: usize) anyerror!void,
    };

    /// A cache that keeps its positions through `tier`, in `format`, with room for `cap`.
    /// What is not keys and values (Gated DeltaNet state, QSA keys, n-gram state) stays in memory.
    pub fn tiered(cfg: Config, cap_in: usize, format: KvFormat, tier: Tier) !KvCache
    {
        // Rounded up to whole tiles, as `initAs` does, so QSA's block keys line up with it.
        const cap = (cap_in + AttentionJob.tile_positions - 1) / AttentionJob.tile_positions * AttentionJob.tile_positions;
        var self: KvCache = .{ .cap = cap, .d = cfg.kvDim(), .kv_heads = cfg.kv_heads, .format = format, .row = format.rows(cfg.kvDim(), cfg.kv_heads), .k = &.{}, .v = &.{}, .tier = tier };
        try self.addExtras(cfg);
        return self;
    }

    /// Everything but the keys and values, for `cap` positions: allocated, reset, and mapped for a GPU.
    fn addExtras(self: *KvCache, cfg: Config) !void
    {
        if (cfg.recurrentLayers() > 0)
        {
            self.state_floats = cfg.stateFloats();
            self.state = try big_allocator.alloc(f32, cfg.recurrentLayers() * self.state_floats);
            @memset(self.state, 0);
        }
        errdefer big_allocator.free(self.state);
        if (cfg.qsa_heads > 0)
        {
            self.qsa_dim = cfg.qsa_dim;
            self.qsa_floats = self.cap * cfg.qsa_dim + self.cap / cfg.qsa_block * cfg.qsa_dim;
            self.qsa = try big_allocator.alloc(f32, cfg.attnLayers() * self.qsa_floats);
        }
        errdefer big_allocator.free(self.qsa);
        if (cfg.dsa_heads > 0)
        {
            self.dsa_dim = cfg.dsa_dim;
            self.dsa_pool = cfg.dsa_pool;
            self.dsa_floats = 2 * self.cap * cfg.dsa_dim + self.cap / cfg.dsa_pool * cfg.dsa_dim;
            self.dsa = try big_allocator.alloc(f32, cfg.attnLayers() * self.dsa_floats);
        }
        errdefer big_allocator.free(self.dsa);
        if (cfg.ple_layer != null)
        {
            self.ple_eos = cfg.ple_eos;
            self.ple_conv = try big_allocator.alloc(f32, cfg.pleHeld() * cfg.residual());
        }
        errdefer big_allocator.free(self.ple_conv);
        if (cfg.ngram > 0)
        {
            self.tokens = try big_allocator.alloc(u32, self.cap);
        }
        self.resetPle();
        if (gpu_register) |reg|
        {
            if (self.state.len > 0 and gpu_delta_rule != null)
            {
                self.dev_state = reg(std.mem.sliceAsBytes(self.state)) orelse 0;
            }
            if (self.qsa.len > 0 and gpu_qsa != null)
            {
                self.dev_qsa = reg(std.mem.sliceAsBytes(self.qsa)) orelse 0;
            }
            if (self.dsa.len > 0 and gpu_mla != null)
            {
                self.dev_dsa = reg(std.mem.sliceAsBytes(self.dsa)) orelse 0;
            }
        }
    }

    fn freeExtras(self: *KvCache) void
    {
        if (gpu_unregister) |un|
        {
            if (self.dev_state != 0)
            {
                un(std.mem.sliceAsBytes(self.state));
            }
            if (self.dev_qsa != 0)
            {
                un(std.mem.sliceAsBytes(self.qsa));
            }
            if (self.dev_dsa != 0)
            {
                un(std.mem.sliceAsBytes(self.dsa));
            }
        }
        big_allocator.free(self.state);
        big_allocator.free(self.qsa);
        big_allocator.free(self.dsa);
        big_allocator.free(self.ple_conv);
        big_allocator.free(self.tokens);
    }

    /// Device address of an attention layer's complete blocks' pooled keys, or 0 without a GPU.
    pub fn qsaBlocksDev(self: KvCache, layer: usize) u64
    {
        return if (self.dev_qsa == 0) 0 else self.dev_qsa + (layer * self.qsa_floats + self.cap * self.qsa_dim) * @sizeOf(f32);
    }

    /// Room for `cap` positions in every layer, in f32.
    pub fn init(a: std.mem.Allocator, cfg: Config, cap: usize) !KvCache
    {
        return initAs(a, cfg, cap, .f32);
    }

    /// Room for `cap` positions in every layer, in `format`, from `big_allocator`.
    /// Page-aligned, so a GPU can map it; `a` is unused and kept for callers.
    pub fn initAs(a: std.mem.Allocator, cfg: Config, cap: usize, format: KvFormat) !KvCache
    {
        _ = a;
        const d = cfg.kvDim();
        var row = format.rows(d, cfg.kv_heads);
        // MLA models keep one latent per position (with DeepSeek's rotated key part) and no values.
        if (cfg.mla_kv_rank > 0)
        {
            row[1] = 0;
        }
        // Positions rounded up to whole tiles, so the GPU never reads past the end.
        const room = (cap + AttentionJob.tile_positions - 1) / AttentionJob.tile_positions * AttentionJob.tile_positions;
        const layer_bytes: [2]usize = .{
            std.mem.alignForward(usize, room * row[0], std.heap.page_size_max),
            std.mem.alignForward(usize, room * row[1], std.heap.page_size_max),
        };
        // Only attention layers keep keys and values; a Gated DeltaNet layer keeps a fixed-size state.
        const k = try allocPages(cfg.attnLayers() * layer_bytes[0]);
        errdefer freePages(k);
        const v: []u8 = if (layer_bytes[1] == 0) @constCast(&[_]u8{}) else try allocPages(cfg.attnLayers() * layer_bytes[1]);
        errdefer freePages(v);
        var self: KvCache = .{ .cap = room, .d = d, .kv_heads = cfg.kv_heads, .format = format, .row = row, .layer_bytes = layer_bytes, .k = k, .v = v };
        try self.addExtras(cfg);
        errdefer self.freeExtras();
        if (gpu_register) |reg|
        {
            if (AttentionJob.gpuHeadDim(cfg.head_dim) and k.len > 0)
            {
                if (v.len == 0)
                {
                    // MLA reads only its latents.
                    self.dev_k = if (gpu_mla != null) reg(k) orelse 0 else 0;
                }
                else if (reg(k)) |dk|
                {
                    if (reg(v)) |dv|
                    {
                        self.dev_k = dk;
                        self.dev_v = dv;
                    }
                    else
                    {
                        gpu_unregister.?(k);
                    }
                }
            }
        }
        return self;
    }

    pub fn deinit(self: *KvCache, a: std.mem.Allocator) void
    {
        _ = a;
        self.freeExtras();
        if (self.tier != null)
        {
            self.* = undefined;
            return;
        }
        if (self.dev_k != 0)
        {
            if (gpu_unregister) |un|
            {
                un(self.k);
                if (self.dev_v != 0)
                {
                    un(self.v);
                }
            }
        }
        freePages(self.k);
        freePages(self.v);
        self.* = undefined;
    }

    /// Empties the cache, so the next step starts at position 0.
    pub fn reset(self: *KvCache) void
    {
        self.len = 0;
        @memset(self.state, 0);
        self.resetPle();
    }

    /// Before the first token, n-grams look back on end-of-text tokens and the convolution on zeros.
    fn resetPle(self: *KvCache) void
    {
        self.ple_ctx = @splat(self.ple_eos);
        @memset(self.ple_conv, 0);
    }

    /// One attention layer's QSA indexer keys, `qsa_dim` per position.
    pub fn qsaKeys(self: KvCache, layer: usize) []f32
    {
        return self.qsa[layer * self.qsa_floats ..][0 .. self.cap * self.qsa_dim];
    }

    /// Its complete blocks' pooled keys, normalized and rotated, `qsa_dim` per block.
    pub fn qsaBlocks(self: KvCache, layer: usize) []f32
    {
        return self.qsa[layer * self.qsa_floats + self.cap * self.qsa_dim ..][0 .. self.qsa_floats - self.cap * self.qsa_dim];
    }

    /// Keeps the first `len` positions and returns how many it kept. A Gated
    /// DeltaNet state cannot step back, so a hybrid model keeps all or nothing.
    pub fn truncate(self: *KvCache, len: usize) usize
    {
        if (len >= self.len)
        {
            return self.len;
        }
        if (self.state.len > 0)
        {
            self.reset();
            return 0;
        }
        self.len = len;
        return len;
    }

    /// One MLA layer's DSA indexer keys, `dsa_dim` per position.
    pub fn dsaKeys(self: KvCache, layer: usize) []f32
    {
        return self.dsa[layer * self.dsa_floats ..][0 .. self.cap * self.dsa_dim];
    }

    /// Its pooling gate scores, `dsa_dim` per position.
    pub fn dsaGates(self: KvCache, layer: usize) []f32
    {
        return self.dsa[layer * self.dsa_floats + self.cap * self.dsa_dim ..][0 .. self.cap * self.dsa_dim];
    }

    /// Its complete pools' keys, `dsa_dim` per pool.
    pub fn dsaPools(self: KvCache, layer: usize) []f32
    {
        return self.dsa[layer * self.dsa_floats + 2 * self.cap * self.dsa_dim ..][0 .. self.cap / self.dsa_pool * self.dsa_dim];
    }

    /// Device addresses of an MLA layer's rows, its indexer keys and its pools' keys, or 0 without a GPU.
    pub fn rowsDev(self: KvCache, layer: usize) u64
    {
        return if (self.dev_k == 0) 0 else self.dev_k + layer * self.layer_bytes[0];
    }

    pub fn dsaKeysDev(self: KvCache, layer: usize) u64
    {
        return if (self.dev_dsa == 0) 0 else self.dev_dsa + layer * self.dsa_floats * @sizeOf(f32);
    }

    pub fn dsaPoolsDev(self: KvCache, layer: usize) u64
    {
        return if (self.dev_dsa == 0) 0 else self.dsaKeysDev(layer) + 2 * self.cap * self.dsa_dim * @sizeOf(f32);
    }

    /// The state of the `index`-th Gated DeltaNet layer.
    pub fn recurrentState(self: KvCache, index: usize) []f32
    {
        return self.state[index * self.state_floats ..][0..self.state_floats];
    }

    /// Its device address, or 0 without a GPU.
    pub fn recurrentStateDev(self: KvCache, index: usize) u64
    {
        return if (self.dev_state == 0) 0 else self.dev_state + index * self.state_floats * @sizeOf(f32);
    }

    const page_align = std.mem.Alignment.fromByteUnits(std.heap.page_size_max);

    fn allocPages(n: usize) ![]u8
    {
        const bytes = big_allocator.rawAlloc(n, page_align, @returnAddress()) orelse return error.OutOfMemory;
        return bytes[0..n];
    }

    fn freePages(s: []u8) void
    {
        if (s.len == 0)
        {
            return;
        }
        big_allocator.rawFree(s, page_align, @returnAddress());
    }

    /// Device addresses of each tile of `layer` covering positions 0 to `len` - 1.
    pub fn tiles(self: KvCache, layer: usize, len: usize, out_k: []u64, out_v: []u64) void
    {
        const tp = AttentionJob.tile_positions;
        for (0..(len + tp - 1) / tp) |i|
        {
            out_k[i] = self.dev_k + layer * self.layer_bytes[0] + i * tp * self.row[0];
            out_v[i] = self.dev_v + layer * self.layer_bytes[1] + i * tp * self.row[1];
        }
    }

    /// Adds `n` positions' keys and values (n x kvd each) from `pos0` on.
    pub fn store(self: *KvCache, layer: usize, pos0: usize, n: usize, k: []const f32, v: []const f32) void
    {
        if (self.tier) |t|
        {
            return t.store(t.ctx, layer, pos0, n, k, v);
        }
        const dk = self.keys(layer)[pos0 * self.row[0] ..];
        const dv = self.values(layer)[pos0 * self.row[1] ..];
        if (self.format == .f32)
        {
            @memcpy(dk[0 .. n * self.row[0]], std.mem.sliceAsBytes(k[0 .. n * self.d]));
            if (self.row[1] > 0)
            {
                @memcpy(dv[0 .. n * self.row[1]], std.mem.sliceAsBytes(v[0 .. n * self.d]));
            }
            return;
        }
        const Rows = struct {
            c: *const KvCache,
            k: []const f32,
            v: []const f32,
            dk: []u8,
            dv: []u8,
            fn run(w: @This(), first: usize, end: usize) void
            {
                const c = w.c;
                for (first..end) |i|
                {
                    c.format.part(0).encodeRow(w.k[i * c.d ..][0..c.d], w.dk[i * c.row[0] ..][0..c.row[0]], c.kv_heads);
                    c.format.part(1).encodeRow(w.v[i * c.d ..][0..c.d], w.dv[i * c.row[1] ..][0..c.row[1]], c.kv_heads);
                }
            }
        };
        // Rows are encoded independently, so a long prefill chunk spreads them over threads.
        const threads = if (n >= parallel_tokens) cpuThreads() else 1;
        pool.parallelFor(threads, n, Rows{ .c = self, .k = k, .v = v, .dk = dk, .dv = dv }, Rows.run);
    }

    /// One layer's keys, `row[0]` bytes per position.
    pub fn keys(self: KvCache, layer: usize) []u8
    {
        return self.k[layer * self.layer_bytes[0] ..][0 .. self.cap * self.row[0]];
    }

    pub fn values(self: KvCache, layer: usize) []u8
    {
        return self.v[layer * self.layer_bytes[1] ..][0 .. self.cap * self.row[1]];
    }

    /// One layer's keys (kind 0) or values (1) with the padding after them: page-aligned and whole pages.
    pub fn pages(self: KvCache, layer: usize, kind: usize) []u8
    {
        const lb = self.layer_bytes[kind];
        return (if (kind == 0) self.k else self.v)[layer * lb ..][0..lb];
    }

    /// Bytes one position takes in one layer, keys and values together.
    pub fn positionBytes(self: KvCache) usize
    {
        return self.row[0] + self.row[1];
    }

    /// One layer's keys as floats, for an f32 cache.
    pub fn keysF32(self: KvCache, layer: usize) []f32
    {
        std.debug.assert(self.format == .f32);
        return @alignCast(std.mem.bytesAsSlice(f32, self.keys(layer)));
    }

    pub fn valuesF32(self: KvCache, layer: usize) []f32
    {
        std.debug.assert(self.format == .f32);
        return @alignCast(std.mem.bytesAsSlice(f32, self.values(layer)));
    }
};

/// Runs `tokens` (positions 0 to n-1) through the model and writes every
/// position's logits (n x vocab).
pub fn forward(gpa: std.mem.Allocator, w: *const Weights, moe: Moe, tokens: []const u32, logits: []f32, trace: ?Trace) !void
{
    return forwardAs(gpa, w, moe, tokens, logits, trace, .f32);
}

/// `forward` with the KV cache in `format` (TASK-27).
pub fn forwardAs(gpa: std.mem.Allocator, w: *const Weights, moe: Moe, tokens: []const u32, logits: []f32, trace: ?Trace, format: KvFormat) !void
{
    var cache = try KvCache.initAs(gpa, w.cfg, tokens.len, format);
    defer cache.deinit(gpa);
    try step(gpa, w, moe, &cache, tokens, logits, trace);
}

/// Runs `tokens` at the positions after those already in `cache`, adding
/// them to it. `logits` takes every new position's logits (n x vocab), or
/// only the last one's if it holds fewer rows than that. Every family runs
/// here, each layer through the parts it has (TASK-42).
pub fn step(gpa: std.mem.Allocator, w: *const Weights, moe: Moe, cache: *KvCache, tokens: []const u32, logits: []f32, trace: ?Trace) !void
{
    const cfg = w.cfg;
    const n = tokens.len;
    const d = cfg.d_model;
    const k = cfg.top_k;
    const pos0 = cache.len;
    if (pos0 + n > cache.cap)
    {
        return error.ContextFull;
    }
    const all_logits = logits.len >= n * cfg.vocab;
    if (logits.len < cfg.vocab)
    {
        return error.LogitsTooSmall;
    }
    const has: Has = .of(w);
    // MLA reads its cache as f32 in memory.
    if ((has.mla_dsa or has.mla_rope) and (cache.tier != null or cache.format != .f32))
    {
        return error.Unsupported;
    }
    if (moe.mark) |m|
    {
        m(moe.ctx, true, n);
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const qd = if (has.gqa) cfg.qDim() else 0;
    var rope: Rope = if ((has.gqa or has.mla_rope) and !cfg.nope) .init(cfg) else .{ .inv_freq = undefined, .half = 0, .scale = 1 };
    if (w.rope_short.len > 0)
    {
        // The long factors serve a cache longer than the original context, as llama.cpp chooses them.
        rope.longRope(cfg, if (cache.cap > cfg.rope_original) w.rope_long else w.rope_short);
    }
    rope.scene = cache.scene;
    rope.sections = cfg.rope_sections;
    // With hyper-connections, each token's residual is several streams, and `inj` weighs a block's output per stream.
    const R = cfg.residual();
    var h = try a.alloc(f32, n * R);
    const inj = try a.alloc(f32, n * cfg.streams);
    var hcfg = cfg;
    if (!has.hc)
    {
        hcfg.streams = 1;
    }
    const hc_bufs = try qwen38.Buffers.init(a, hcfg, n);
    var mhc: ?glm53.Mhc = if (has.mhc) try glm53.Mhc.init(a, cfg, n) else null;
    const x = try a.alloc(f32, n * d);
    const tmp = try a.alloc(f32, n * @max(d, qd));
    // Cos and sin for each new position, shared by every layer.
    const rope_cs = try a.alloc(f32, n * rope.half);
    const rope_sn = try a.alloc(f32, n * rope.half);
    const big = @max(@max(@max(cfg.d_ff, cfg.shared_ff), @max(cfg.dense_ff, cfg.ssm_v_heads * cfg.ssm_dv)), cfg.mambaInner());
    const scratch = try a.alloc(f32, @max(@max(@max(d, qd), @max(big, R)), @max(@max(cfg.heads * cfg.mla_v, cfg.heads * cfg.mla_k), cfg.mla_q_rank)));
    const probs = try a.alloc(f32, n * cfg.routerRows());
    const idx = try a.alloc(u32, n * k);
    // LongCat (TASK-53): each token's choices with the zero-compute ones, their weights summed, and
    // the MoE block's output that waits for the next layer.
    const idx_all = try a.alloc(u32, if (cfg.zero_experts > 0) n * k else 0);
    const zero_w = try a.alloc(f32, if (cfg.zero_experts > 0) n else 0);
    const shortcut = try a.alloc(f32, if (cfg.moe_shortcut) n * d else 0);
    const wts = try a.alloc(f32, n * k);
    const routed_x = try a.alloc(f32, if (cfg.route_input) n * d else 0);
    // Lookahead guesses: per horizon and target layer, top_k + extra experts per token.
    const la = moe.ahead;
    const kx = if (la) |p| k + p.extra else 0;
    const horizon = if (la) |p| @min(p.horizon, Lookahead.max_horizon) else 0;
    const guess = try a.alloc(u32, horizon * cfg.layers * n * kx);
    const guess_val = try a.alloc(f32, kx);
    const votes = try a.alloc(u32, if (la != null) cfg.experts else 0);
    const wanted_list = try a.alloc(u32, votes.len);
    const cap_count = try a.alloc(u32, if (moe.capacity != null) cfg.experts else 0);
    const cap_list = try a.alloc(u32, if (moe.capacity != null) n * k else 0);
    var mcfg = cfg;
    if (!has.gdn)
    {
        mcfg.attn_interval = 0;
    }
    if (!has.gated_shared)
    {
        mcfg.shared_ff = 0;
    }
    const mix_bufs = try MixBuffers.init(a, mcfg, n);
    // A dense block or ungated shared experts: gate, up, and output.
    const mlp_g = try a.alloc(f32, if (has.mlp) n * big else 0);
    const mlp_u = try a.alloc(f32, mlp_g.len);
    const mlp_y = try a.alloc(f32, if (has.mlp) n * d else 0);
    // Arctic: the residual from before attention, which its MoE block reads.
    const h_pre = try a.alloc(f32, if (has.par) n * d else 0);
    const glm_bufs: ?glm53.Buffers = if (has.kda or has.mla_dsa) try glm53.Buffers.init(a, cfg, n) else null;
    const ds_bufs: ?deepseek.Buffers = if (has.mla_rope) try deepseek.Buffers.init(a, cfg, n) else null;
    const attn: Attention = if (has.gqa) try .init(a, cfg, n, pos0) else undefined;
    const mamba_bufs: mamba.Buffers = try .init(a, cfg, n);
    const light_bufs: lightning.Buffers = try .init(a, cfg, n);
    const lat_x = try a.alloc(f32, n * cfg.latent);
    const lat_y = try a.alloc(f32, n * cfg.latent);

    for (tokens) |tok|
    {
        if (tok >= cfg.vocab)
        {
            return error.BadToken;
        }
    }
    if (cfg.ngram > 0)
    {
        @memcpy(cache.tokens[pos0..][0..n], tokens);
        try longcat.embed(a, cfg, w, cache.tokens, pos0, n, h, scratch);
    }
    else
    {
        for (tokens, 0..) |tok, t|
        {
            const ht = h[t * R ..][0..R];
            w.embed.row(tok, ht[0..d]);
            if (cfg.embed_scale != 1)
            {
                for (ht[0..d]) |*v|
                {
                    v.* *= cfg.embed_scale;
                }
            }
            if (cache.scene) |scene|
            {
                if (scene.embed(pos0 + t, d)) |e|
                {
                    @memcpy(ht[0..d], e);
                }
            }
            for (1..cfg.streams) |s|
            {
                @memcpy(ht[s * d ..][0..d], ht[0..d]);
            }
        }
    }
    const guess_inj = try a.alloc(f32, if (la != null) n * cfg.streams else 0);
    const ahead: Guesser = .{ .w = w, .moe = moe, .n = n, .kx = kx, .out = guess, .val = guess_val, .votes = votes, .wanted_list = wanted_list, .hc = &hc_bufs, .inj = guess_inj, .mhc = if (mhc) |*m| m else null };
    if (cache.tier) |tr|
    {
        try tr.begin(tr.ctx, pos0);
    }
    if (la) |p|
    {
        // The first layers' guesses come from the token embeddings, before any attention.
        const t0 = nowNs();
        for (1..@min(horizon, cfg.layers) + 1) |hz|
        {
            try ahead.guess(hz - 1, hz, h, x, probs, scratch);
        }
        p.predict_ns += nowNs() - t0;
    }
    // Loops over tokens split across threads in long passes; each token comes out the same.
    const threads = if (n >= parallel_tokens) cpuThreads() else 1;
    if (rope.half > 0)
    {
        pool.parallelFor(threads, n, TokenLoops.Angles{ .rope = &rope, .pos0 = pos0, .cs = rope_cs, .sn = rope_sn }, TokenLoops.Angles.run);
    }
    for (w.layers, 0..) |*l, li|
    {
        const layer_t0 = if (la != null) nowNs() else 0;
        var pt = nowNs();
        if (l.ple) |pl|
        {
            try qwen38.ple(a, cfg, w.ple.?, w.rows, pl, &hc_bufs, &cache.ple_ctx, cache.ple_conv, tokens, h);
        }
        var attn_max: f32 = 0;
        // A Nemotron-H layer with only a feed-forward block skips this half (TASK-50).
        if (cfg.hasMixer(li))
        {
            if (l.hc_attn) |hy|
            {
                qwen38.mix(cfg, hy, &hc_bufs, h, n, x, inj);
            }
            else if (l.mhc_attn) |hc|
            {
                mhc.?.pre(cfg, hc, l.attn_norm, h, n, x, scratch);
                Profile.lap(&profile.output, &pt);
            }
            else
            {
                pool.parallelFor(threads, n, TokenLoops.Norm{ .h = h, .x = x, .w = l.attn_norm, .b = l.attn_norm_b, .kind = cfg.norm, .eps = cfg.eps, .d = d }, TokenLoops.Norm.run);
            }
            if (dump) |f|
            {
                f("attn_in", li, x[0 .. n * d]);
            }
            if (l.par != null)
            {
                // Arctic's MoE block reads the residual from before attention.
                @memcpy(h_pre, h[0 .. n * d]);
            }
            if (l.mamba) |mw|
            {
                const ri = cfg.recurrentIndex(li);
                mamba.run(&mamba_bufs, cfg, mw, cache.recurrentState(ri), cache.recurrentStateDev(ri), x, n, tmp, scratch);
                Profile.lap(&profile.recurrent, &pt);
            }
            else if (l.lightning) |lw|
            {
                lightning.run(&light_bufs, cfg, lw, li, cache.recurrentState(cfg.recurrentIndex(li)), x, n, tmp, scratch);
                Profile.lap(&profile.recurrent, &pt);
            }
            else if (l.lin) |lin|
            {
                const ri = cfg.recurrentIndex(li);
                try recurrentMix(&mix_bufs, cfg, lin, cache.recurrentState(ri), cache.recurrentStateDev(ri), x, n, tmp, scratch);
                Profile.lap(&profile.recurrent, &pt);
            }
            else if (l.kda) |kw|
            {
                const ri = cfg.recurrentIndex(li);
                glm53.kda(&glm_bufs.?, cfg, kw, cache.recurrentState(ri), cache.recurrentStateDev(ri), x, n, tmp, scratch);
                Profile.lap(&profile.recurrent, &pt);
            }
            else if (l.mla_dsa) |mw|
            {
                const ai = cfg.attnIndex(li);
                const top = cfg.dsaTop();
                const kept: []i32 = if (trace) |tr| (if (tr.qsa.len > 0) tr.qsa[ai * n * top ..][0 .. n * top] else &.{}) else &.{};
                glm53.mla(&glm_bufs.?, cfg, mw, cache, ai, x, n, pos0, tmp, kept, scratch);
                Profile.lap(&profile.attention, &pt);
            }
            else if (l.mla_rope) |mw|
            {
                const ai = cfg.attnIndex(li);
                const top = if (cfg.dsa_heads > 0) cfg.dsaTop() else 0;
                const kept: []i32 = if (trace) |tr| (if (tr.qsa.len > 0 and top > 0) tr.qsa[ai * n * top ..][0 .. n * top] else &.{}) else &.{};
                deepseek.mla(&ds_bufs.?, cfg, mw, &rope, rope_cs, rope_sn, cache, ai, x, n, pos0, tmp, kept, scratch);
                Profile.lap(&profile.attention, &pt);
            }
            else
            {
                try attn.run(cfg, l, li, cache, cfg.attnIndex(li), &rope, rope_cs, rope_sn, x, n, pos0, threads, trace, tmp, scratch, &pt);
            }
            if (dump) |f|
            {
                f("attn_out", li, tmp[0 .. n * d]);
            }
            if (l.post_attn_norm.len > 0)
            {
                pool.parallelFor(threads, n, TokenLoops.Norm{ .h = tmp, .x = tmp, .w = l.post_attn_norm, .eps = cfg.eps, .d = d }, TokenLoops.Norm.run);
            }
            attn_max = if (nanTrace()) maxAbs(tmp[0 .. n * d]) else 0;
            if (l.hc_attn != null)
            {
                qwen38.inject(cfg, h, tmp, inj, n);
            }
            else if (l.mhc_attn != null)
            {
                mhc.?.post(cfg, &h, tmp, n);
            }
            else
            {
                pool.parallelFor(threads, n, TokenLoops.Add{ .h = h, .y = tmp, .d = d, .scale = cfg.residual_scale, .base = if (cfg.postnorm_alpha != 0) x else &.{}, .alpha = cfg.postnorm_alpha }, TokenLoops.Add.run);
            }
        }

        if (l.par) |e|
        {
            // Arctic's dense block on the residual after attention, added before the MoE block's output.
            pool.parallelFor(threads, n, TokenLoops.Norm{ .h = h, .x = x, .w = l.par_norm, .eps = cfg.eps, .d = d }, TokenLoops.Norm.run);
            if (dump) |f|
            {
                f("par_in", li, x[0 .. n * d]);
            }
            @memset(tmp[0 .. n * d], 0);
            glm53.mlp(e, 0, x, n, mlp_g, mlp_u, mlp_y, tmp, scratch);
            if (dump) |f|
            {
                f("par_out", li, tmp[0 .. n * d]);
            }
            pool.parallelFor(threads, n, TokenLoops.Add{ .h = h, .y = tmp, .d = d }, TokenLoops.Add.run);
        }

        if (la) |p|
        {
            const t0 = nowNs();
            if (li + horizon < cfg.layers)
            {
                try ahead.guess(li + horizon, horizon, h, x, probs, scratch);
            }
            p.predict_ns += nowNs() - t0;
        }

        const dense = !cfg.moeAt(li);
        const out = tmp[0 .. n * d];
        // A Nemotron-H layer with only a mixer skips this half.
        if (cfg.hasFfn(li))
        {
            if (l.hc_ffn) |hy|
            {
                qwen38.mix(cfg, hy, &hc_bufs, h, n, x, inj);
            }
            else if (l.mhc_ffn) |hc|
            {
                mhc.?.pre(cfg, hc, l.ffn_norm, h, n, x, scratch);
            }
            else
            {
                const src = if (l.par != null) h_pre else h;
                pool.parallelFor(threads, n, TokenLoops.Norm{ .h = src, .x = x, .w = l.ffn_norm, .b = l.ffn_norm_b, .kind = cfg.norm, .eps = cfg.eps, .d = d }, TokenLoops.Norm.run);
            }
            if (dump) |f|
            {
                f("mlp_in", li, x[0 .. n * d]);
            }
            Profile.lap(&profile.output, &pt);
            @memset(tmp, 0);
            if (dense)
            {
                glm53.mlp(l.mlp.?, cfg.swiglu_limit, x, n, mlp_g, mlp_u, mlp_y, out, scratch);
                Profile.lap(&profile.experts, &pt);
                if (dump) |f|
                {
                    f("mlp_out", li, out);
                }
                if (cfg.moe_shortcut and li > 0 and cfg.moeAt(li - 1))
                {
                    for (out, shortcut) |*o, v|
                    {
                        o.* += v;
                    }
                }
            }
            else
            {
                l.router.matmul(x, n, probs, scratch);
                // Bolt's layers each have their own expert count, its router's rows (TASK-50).
                var rcfg = cfg;
                rcfg.experts = l.router.rows;
                if (l.extras) |ex|
                {
                    gptoss.addRows(probs[0 .. n * rcfg.experts], ex.router_b);
                }
                softcap(probs[0 .. n * rcfg.experts], cfg.router_softcap);
                switch (cfg.router)
                {
                    .softmax => pool.parallelFor(threads, n, TokenLoops.Route{ .cfg = rcfg, .probs = probs, .bias = l.route_bias, .idx = idx, .wts = wts }, TokenLoops.Route.run),
                    .sparsemixer => pool.parallelFor(threads, n, TokenLoops.SparseMixer{ .cfg = rcfg, .logits = probs, .idx = idx, .wts = wts }, TokenLoops.SparseMixer.run),
                    .sigmoid =>
                    {
                        const gaps: []f32 = if (trace) |tr| (if (tr.gaps.len > 0) tr.gaps[li * n ..][0..n] else &.{}) else &.{};
                        deepseek.route(rcfg, l.route_bias, probs, n, idx, wts, gaps);
                    },
                }
                if (la) |p|
                {
                    scoreGuesses(p, guess, idx, li, n, k, kx, horizon, cfg.layers);
                }
                if (cfg.zero_experts > 0)
                {
                    // Zero-compute experts run here, as their weight times the input, and the others skip them.
                    @memcpy(idx_all, idx);
                    @memset(zero_w, 0);
                    for (idx, wts, 0..) |*e, wt, c|
                    {
                        if (e.* >= cfg.experts)
                        {
                            zero_w[c / k] += wt;
                            e.* = Capacity.skip;
                        }
                    }
                }
                if (moe.capacity) |cap|
                {
                    cap.apply(li, idx, wts, n * k, cap_count, cap_list);
                }
                Profile.lap(&profile.router, &pt);
                if (dump) |f|
                {
                    f("router_w", li, wts[0 .. n * k]);
                }
                if (cfg.zero_experts > 0)
                {
                    // A skipped call must weigh nothing.
                    for (idx, wts) |e, *wt|
                    {
                        if (e == Capacity.skip)
                        {
                            wt.* = 0;
                        }
                    }
                }
                if (l.latent_down.rows > 0)
                {
                    // LatentMoE: the experts run on the input projected down, and their sum is projected back up.
                    const lat = cfg.latent;
                    l.latent_down.matmul(x, n, lat_x, scratch);
                    @memset(lat_y[0 .. n * lat], 0);
                    try moe.run(moe.ctx, li, lat_x[0 .. n * lat], n, idx, wts, lat_y[0 .. n * lat]);
                    l.latent_up.matmul(lat_y, n, out, scratch);
                }
                else if (cfg.route_input)
                {
                    // Llama 4 weighs each token's input to its one expert, whose output then counts in full.
                    for (0..n) |t|
                    {
                        for (routed_x[t * d ..][0..d], x[t * d ..][0..d]) |*o, v|
                        {
                            o.* = v * wts[t];
                        }
                        wts[t] = 1;
                    }
                    try moe.run(moe.ctx, li, routed_x, n, idx, wts, out);
                }
                else
                {
                    try moe.run(moe.ctx, li, x, n, idx, wts, out);
                }
                if (cfg.zero_experts > 0)
                {
                    for (0..n) |t|
                    {
                        for (out[t * d ..][0..d], x[t * d ..][0..d]) |*o, v|
                        {
                            o.* += zero_w[t] * v;
                        }
                    }
                    @memcpy(idx, idx_all);
                }
                if (dump) |f|
                {
                    f("routed_out", li, out);
                }
                if (cfg.moe_shortcut)
                {
                    // LongCat's routed output joins the next layer's feed-forward output instead.
                    @memcpy(shortcut, out);
                    @memset(out, 0);
                }
                if (l.shared) |se|
                {
                    try sharedExpert(&mix_bufs, se, l.shared_gate, x, n, out, scratch);
                }
                if (l.mlp) |e|
                {
                    glm53.mlp(e, cfg.swiglu_limit, x, n, mlp_g, mlp_u, mlp_y, out, scratch);
                }
                if (cfg.dense_beside != 0)
                {
                    for (out) |*v|
                    {
                        v.* *= cfg.dense_beside;
                    }
                }
                Profile.lap(&profile.experts, &pt);
                if (dump) |f|
                {
                    f("mlp_out", li, out);
                }
            }
            if (l.post_ffn_norm.len > 0)
            {
                pool.parallelFor(threads, n, TokenLoops.Norm{ .h = out, .x = out, .w = l.post_ffn_norm, .eps = cfg.eps, .d = d }, TokenLoops.Norm.run);
            }
            if (nanTrace())
            {
                std.debug.print("trace: layer {d} at {d}+{d}: input {e:.3}, attention out {e:.3}, experts out {e:.3}, residual {e:.3}\n", .{ li, pos0, n, maxAbs(x[0 .. n * d]), attn_max, maxAbs(out), maxAbs(h) });
            }
            if (l.hc_ffn != null)
            {
                qwen38.inject(cfg, h, tmp, inj, n);
            }
            else if (l.mhc_ffn != null)
            {
                mhc.?.post(cfg, &h, out, n);
            }
            else
            {
                pool.parallelFor(threads, n, TokenLoops.Add{ .h = h, .y = tmp, .d = d, .scale = cfg.residual_scale, .base = if (cfg.postnorm_alpha != 0) x else &.{}, .alpha = cfg.postnorm_alpha }, TokenLoops.Add.run);
            }
        }
        if (la) |p|
        {
            p.layer_ns += nowNs() - layer_t0;
        }

        // A non-finite value would spread to every later token and layer; stop where it first shows (TASK-31).
        if (!allFinite(h))
        {
            std.log.err("step: a non-finite value in the residual after layer {d} (positions {d} to {d}); non-finite rows: expert input {d}, expert output {d}, residual {d}, first at token {d}", .{
                li, pos0, pos0 + n - 1, badRows(x[0 .. n * d], d), badRows(out, d), badRows(h, R), firstBadRow(h, R),
            });
            return error.NonFinite;
        }
        if (trace) |tr|
        {
            if (tr.hidden.len > 0)
            {
                @memcpy(tr.hidden[li * n * R ..][0 .. n * R], h);
            }
            // A dense layer chooses no experts, so its rows stay as they were.
            if (!dense)
            {
                @memcpy(tr.topk[li * n * k ..][0 .. n * k], idx);
            }
        }
    }
    cache.len = pos0 + n;
    if (cache.tier) |tr|
    {
        try tr.end(tr.ctx, cache.len);
    }
    var head_t = nowNs();
    defer Profile.lap(&profile.head, &head_t);
    if (w.out_hc) |hy|
    {
        // The streams' final mix takes the place of the output norm.
        if (all_logits)
        {
            qwen38.mix(cfg, hy, &hc_bufs, h, n, x, inj);
            w.head.matmul(x, n, logits, scratch);
        }
        else
        {
            qwen38.mix(cfg, hy, &hc_bufs, h[(n - 1) * R ..][0..R], 1, x, inj);
            w.head.matmul(x, 1, logits, scratch);
        }
    }
    else if (cfg.streams > 1)
    {
        // mHC's streams are averaged, then normalized.
        const first: usize = if (all_logits) 0 else n - 1;
        glm53.streamMean(cfg, w.out_norm, h, first, n, x);
        w.head.matmul(x, n - first, logits, scratch);
    }
    else if (all_logits)
    {
        pool.parallelFor(threads, n, TokenLoops.Norm{ .h = h, .x = x, .w = w.out_norm, .b = w.out_norm_b, .kind = cfg.norm, .eps = cfg.eps, .d = d }, TokenLoops.Norm.run);
        w.head.matmul(x, n, logits, scratch);
        headExtras(cfg, w, logits[0 .. n * cfg.vocab]);
    }
    else
    {
        normRow(cfg.norm, h[(n - 1) * d ..][0..d], w.out_norm, w.out_norm_b, cfg.eps, x[0..d]);
        w.head.matmul(x, 1, logits, scratch);
        headExtras(cfg, w, logits[0..cfg.vocab]);
    }
    if (after_step) |f|
    {
        f();
    }
    if (moe.mark) |m|
    {
        m(moe.ctx, false, n);
    }
}

/// The head's bias, then the logits' multiplier (TASK-49) and cap (TASK-60).
fn headExtras(cfg: Config, w: *const Weights, logits: []f32) void
{
    gptoss.addRows(logits, w.head_b);
    if (cfg.logit_scale != 1)
    {
        for (logits) |*v|
        {
            v.* *= cfg.logit_scale;
        }
    }
    softcap(logits, cfg.logit_softcap);
}

/// Which parts the model's layers use, so a step sizes only the buffers they need.
const Has = struct {
    gqa: bool = false,
    gdn: bool = false,
    kda: bool = false,
    mla_dsa: bool = false,
    mla_rope: bool = false,
    hc: bool = false,
    mhc: bool = false,
    mlp: bool = false,
    par: bool = false,
    gated_shared: bool = false,

    fn of(w: *const Weights) Has
    {
        var s: Has = .{};
        for (w.layers) |l|
        {
            s.gdn = s.gdn or l.lin != null;
            s.kda = s.kda or l.kda != null;
            s.mla_dsa = s.mla_dsa or l.mla_dsa != null;
            s.mla_rope = s.mla_rope or l.mla_rope != null;
            s.gqa = s.gqa or (l.lin == null and l.kda == null and l.mla_dsa == null and l.mla_rope == null and l.mamba == null and l.lightning == null and l.q.rows > 0);
            s.hc = s.hc or l.hc_attn != null;
            s.mhc = s.mhc or l.mhc_attn != null;
            s.mlp = s.mlp or l.mlp != null or l.par != null;
            s.par = s.par or l.par != null;
            s.gated_shared = s.gated_shared or l.shared != null;
        }
        return s;
    }
};

/// Grouped-query attention (with QK norm, an output gate, QSA, biases, sinks and a window
/// as the layer has them): its buffers for one step, and `run` for one layer.
const Attention = struct {
    q: []f32,
    qg: []f32,
    gate: []f32,
    att: []f32,
    kn: []f32,
    vn: []f32,
    iq: []f32,
    scores: []f32,
    tiles_k: []u64,
    tiles_v: []u64,
    kh: []f32,
    vh: []f32,

    fn init(a: std.mem.Allocator, cfg: Config, n: usize, pos0: usize) !Attention
    {
        const qd = cfg.qDim();
        const kvd = cfg.kvDim();
        const tile_count = (pos0 + n + AttentionJob.tile_positions - 1) / AttentionJob.tile_positions;
        return .{
            .q = try a.alloc(f32, n * qd),
            // With an output gate, the query projection gives each head's query then its gate.
            .qg = try a.alloc(f32, if (cfg.attn_gate) 2 * n * qd else 0),
            .gate = try a.alloc(f32, if (cfg.attn_gate) n * qd else 0),
            .att = try a.alloc(f32, n * qd),
            .kn = try a.alloc(f32, n * kvd),
            .vn = try a.alloc(f32, n * kvd),
            .iq = try a.alloc(f32, n * cfg.qsa_heads * cfg.qsa_dim),
            .scores = try a.alloc(f32, pos0 + n),
            .tiles_k = try a.alloc(u64, tile_count),
            .tiles_v = try a.alloc(u64, tile_count),
            .kh = try a.alloc(f32, cfg.head_dim),
            .vh = try a.alloc(f32, cfg.head_dim),
        };
    }

    /// Attention layer `ai` on `n` normalized inputs `x` from `pos0`, into `out` (n x d_model).
    fn run(self: *const Attention, cfg: Config, l: *const Layer, li: usize, cache: *KvCache, ai: usize, rope: *const Rope, rope_cs: []const f32, rope_sn: []const f32, x: []const f32, n: usize, pos0: usize, threads: usize, trace: ?Trace, out: []f32, scratch: []f32, pt: *u64) !void
    {
        const d = cfg.d_model;
        const qd = cfg.qDim();
        const kvd = cfg.kvDim();
        const group = cfg.heads / cfg.kv_heads;
        const q = self.q;
        const qg = self.qg;
        const gate = self.gate;
        const att = self.att;
        const kn = self.kn;
        const vn = self.vn;
        const iq = self.iq;
        const scores = self.scores;
        const tiles_k = self.tiles_k;
        const tiles_v = self.tiles_v;
        const kh = self.kh;
        const vh = self.vh;
        // Granite MoE and Grok-1 (TASK-49) give their own score scale.
        const scale = if (cfg.attn_scale != 0) cfg.attn_scale else 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const qp = if (cfg.attn_gate) qg else q;
        const use_rope = cfg.ropeAt(li);
        // Llama 4's layers with rope attend within their chunk, from the chunk's first position.
        const chunk = if (use_rope) cfg.attn_chunk else 0;
        const fused = if (gpu_matmuls) |f| f(&.{ l.q, l.k, l.v }, x[0 .. n * d], n, &.{ qp[0 .. n * l.q.rows], kn[0 .. n * kvd], vn[0 .. n * kvd] }) else false;
        if (!fused)
        {
            l.q.matmul(x, n, qp, scratch);
            l.k.matmul(x, n, kn, scratch);
            l.v.matmul(x, n, vn, scratch);
        }
        if (l.extras) |ex|
        {
            gptoss.addRows(qp[0 .. n * qd], ex.q_b);
            gptoss.addRows(kn[0 .. n * kvd], ex.k_b);
            gptoss.addRows(vn[0 .. n * kvd], ex.v_b);
        }
        if (cfg.qkv_clip != 0)
        {
            // DBRX clamps its fused projection's output.
            for ([_][]f32{ q[0 .. n * qd], kn[0 .. n * kvd], vn[0 .. n * kvd] }) |part|
            {
                for (part) |*v|
                {
                    v.* = std.math.clamp(v.*, -cfg.qkv_clip, cfg.qkv_clip);
                }
            }
        }
        if (cfg.attn_gate)
        {
            pool.parallelFor(threads, n, TokenLoops.SplitGate{ .qg = qg, .q = q, .gate = gate, .heads = cfg.heads, .hd = cfg.head_dim }, TokenLoops.SplitGate.run);
        }
        Profile.lap(&profile.projections, pt);
        pool.parallelFor(threads, n, TokenLoops.QkRope{ .cfg = cfg, .rope = rope, .q = q, .k = kn, .q_norm = l.q_norm, .k_norm = l.k_norm, .cs = rope_cs, .sn = rope_sn, .use_rope = use_rope, .pos0 = pos0 }, TokenLoops.QkRope.run);
        cache.store(ai, pos0, n, kn, vn);
        // QSA keeps only some blocks once there are more than its budget; until then attention is dense.
        const sparse = if (l.indexer) |ix| blk: {
            qwen38.index(cfg, ix, rope, rope_cs, rope_sn, x, n, pos0, cache.qsaKeys(ai), cache.qsaBlocks(ai), iq, scratch);
            break :blk !qwen38.dense(cfg, pos0, n);
        } else false;
        const kept: []i32 = if (trace) |tr| (if (tr.qsa.len > 0) tr.qsa[ai * n * cfg.qsaTop() ..][0 .. n * cfg.qsaTop()] else &.{}) else &.{};
        if (l.indexer != null and !sparse)
        {
            @memset(kept, -1);
        }
        Profile.lap(&profile.qk_rope, pt);
        var on_gpu = false;
        if (sparse)
        {
            var done = false;
            if (gpu_qsa) |f|
            {
                if (cache.dev_qsa != 0 and cache.format == .f32 and (cache.dev_k != 0 or cache.tier != null))
                {
                    if (cache.tier) |tr|
                    {
                        try tr.tiles(tr.ctx, ai, pos0 + n, tiles_k, tiles_v);
                    }
                    else
                    {
                        cache.tiles(ai, pos0 + n, tiles_k, tiles_v);
                    }
                    const count = (pos0 + n + AttentionJob.tile_positions - 1) / AttentionJob.tile_positions;
                    done = f(.{ .cfg = cfg, .q = q, .iq = iq, .n = n, .pos0 = pos0, .scale = scale, .blocks_dev = cache.qsaBlocksDev(ai), .tiles_k = tiles_k[0..count], .tiles_v = tiles_v[0..count], .out = att, .kept = kept });
                    profile.qsa_gpu += @intFromBool(done);
                    // The GPU writes only the queries that choose; the others keep every block.
                    for (0..if (done and kept.len > 0) n else 0) |t|
                    {
                        if ((pos0 + t + 1) / cfg.qsa_block <= cfg.qsaTop())
                        {
                            @memset(kept[t * cfg.qsaTop() ..][0..cfg.qsaTop()], -1);
                        }
                    }
                }
            }
            if (!done)
            {
                if (cache.tier != null)
                {
                    return error.OffloadNeedsGpu;
                }
                if (cache.format != .f32)
                {
                    return error.Unsupported;
                }
                profile.qsa_cpu += 1;
                pool.parallelFor(threads, n, qwen38.Attend{ .cfg = cfg, .q = q, .iq = iq, .keys = cache.keysF32(ai), .values = cache.valuesF32(ai), .blocks = cache.qsaBlocks(ai), .pos0 = pos0, .scale = scale, .out = att, .kept = kept }, qwen38.Attend.run);
            }
            on_gpu = true; // `att` is done, so the dense loops below are skipped

        }
        else if (gpu_attention != null and chunk % AttentionJob.tile_positions == 0 and (cache.dev_k != 0 or cache.tier != null))
        {
            if (cache.tier) |tr|
            {
                try tr.tiles(tr.ctx, ai, pos0 + n, tiles_k, tiles_v);
            }
            else
            {
                cache.tiles(ai, pos0 + n, tiles_k, tiles_v);
            }
            // The queries of each chunk run together, from the chunk's first tile (one run without chunks).
            var t0: usize = 0;
            on_gpu = true;
            while (t0 < n and on_gpu)
            {
                const first = if (chunk > 0) (pos0 + t0) / chunk * chunk else 0;
                const t1 = if (chunk > 0) @min(n, first + chunk - pos0) else n;
                const ft = first / AttentionJob.tile_positions;
                const count = (pos0 + t1 + AttentionJob.tile_positions - 1) / AttentionJob.tile_positions - ft;
                const m = t1 - t0;
                on_gpu = gpu_attention.?(.{
                    .q = q[t0 * qd ..][0 .. m * qd],
                    .n = m,
                    .pos0 = pos0 + t0 - first,
                    .heads = cfg.heads,
                    .kv_heads = cfg.kv_heads,
                    .kvd = kvd,
                    .scale = scale,
                    .tiles_k = tiles_k[ft..][0..count],
                    .tiles_v = tiles_v[ft..][0..count],
                    .splits = AttentionJob.splitsFor(m, cfg.heads, cfg.kv_heads, count),
                    .out = att[t0 * qd ..][0 .. m * qd],
                    .format = cache.format,
                    .hd = cfg.head_dim,
                    .sinks = if (l.extras) |ex| ex.sinks else &.{},
                    .window = if (l.extras) |ex| ex.window else 0,
                    .softcap = cfg.attn_softcap,
                    .temp_after = cfg.attn_temp_after,
                });
                t0 = t1;
            }
        }
        if (!on_gpu and cache.tier != null)
        {
            return error.OffloadNeedsGpu;
        }
        // A compact cache decodes each position's head into `kh` and `vh` as it is read.
        const plain = cache.format == .f32;
        const layer_k = if (on_gpu or !plain) &[_]f32{} else cache.keysF32(ai);
        const layer_v = if (on_gpu or !plain) &[_]f32{} else cache.valuesF32(ai);
        for (0..n) |t|
        {
            if (on_gpu)
            {
                break;
            }
            const last = pos0 + t;
            // gpt-oss: a sliding layer sees the last `sliding_window` positions, and a sink per head joins each softmax.
            const window = if (l.extras) |ex| ex.window else 0;
            const temp = cfg.scoreTemp(last);
            const from = if (chunk > 0) last / chunk * chunk else if (window > 0 and last + 1 > window) last + 1 - window else 0;
            for (0..cfg.heads) |hd|
            {
                const off = hd * cfg.head_dim;
                const kv_off = hd / group * cfg.head_dim;
                const qh = q[t * qd + off ..][0..cfg.head_dim];
                const sink: ?f32 = if (l.extras) |ex| (if (ex.sinks.len > 0) ex.sinks[hd] else null) else null;
                var mx: f32 = if (sink) |sv| sv else -std.math.inf(f32);
                for (0..last + 1) |s|
                {
                    if (s < from)
                    {
                        scores[s] = -std.math.inf(f32);
                        continue;
                    }
                    const ks = if (plain) layer_k[s * kvd + kv_off ..][0..cfg.head_dim] else blk: {
                        cache.format.part(0).decodeHead(cache.keys(ai)[s * cache.row[0] ..][0..cache.row[0]], kvd, hd / group, kh);
                        break :blk kh;
                    };
                    scores[s] = dot(qh, ks) * scale;
                    if (cfg.attn_softcap != 0)
                    {
                        // Grok-1 caps each score by a tanh, which Grok-2 then scales by the query's position.
                        scores[s] = cfg.attn_softcap * std.math.tanh(scores[s] / cfg.attn_softcap) * temp;
                    }
                    mx = @max(mx, scores[s]);
                }
                var sum: f32 = if (sink) |sv| @exp(sv - mx) else 0;
                for (scores[from .. last + 1]) |*sc|
                {
                    sc.* = @exp(sc.* - mx);
                    sum += sc.*;
                }
                const o = att[t * qd + off ..][0..cfg.head_dim];
                @memset(o, 0);
                for (from..last + 1) |s|
                {
                    const p = scores[s] / sum;
                    const vs = if (plain) layer_v[s * kvd + kv_off ..][0..cfg.head_dim] else blk: {
                        cache.format.part(1).decodeHead(cache.values(ai)[s * cache.row[1] ..][0..cache.row[1]], kvd, hd / group, vh);
                        break :blk vh;
                    };
                    for (o, vs) |*ov, vv|
                    {
                        ov.* += p * vv;
                    }
                }
            }
        }
        if (cfg.attn_gate)
        {
            pool.parallelFor(threads, n, TokenLoops.ApplyGate{ .att = att, .gate = gate, .qd = qd }, TokenLoops.ApplyGate.run);
        }
        Profile.lap(&profile.attention, pt);
        l.o.matmul(att, n, out, scratch);
        if (l.extras) |ex|
        {
            gptoss.addRows(out[0 .. n * d], ex.o_b);
        }
    }
};

/// Called at the end of every step when set (TASK-17: the memory budget's check).
pub var after_step: ?*const fn () void = null;

/// Where the KV cache and batched expert space come from; the engine points
/// it at its budgeted heap (TASK-17).
pub var big_allocator: std.mem.Allocator = std.heap.page_allocator;

/// From this many tokens on, `step` splits its loops over tokens across threads.
pub var parallel_tokens: usize = 64;

/// The per-token loops of `step`, as pieces for `pool.parallelFor`.
const TokenLoops = struct {
    const Angles = struct {
        rope: *const Rope,
        pos0: usize,
        cs: []f32,
        sn: []f32,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const half = self.rope.half;
            for (first..end) |t|
            {
                self.rope.angles(self.pos0 + t, self.cs[t * half ..][0..half], self.sn[t * half ..][0..half]);
            }
        }
    };

    const Norm = struct {
        h: []const f32,
        x: []f32,
        w: []const f32,
        b: []const f32 = &.{},
        kind: NormKind = .rms,
        eps: f32,
        d: usize,
        fn run(self: @This(), first: usize, end: usize) void
        {
            for (first..end) |t|
            {
                normRow(self.kind, self.h[t * self.d ..][0..self.d], self.w, self.b, self.eps, self.x[t * self.d ..][0..self.d]);
            }
        }
    };

    const QkRope = struct {
        cfg: Config,
        rope: *const Rope,
        q: []f32,
        k: []f32,
        q_norm: []const f32,
        k_norm: []const f32,
        cs: []const f32,
        sn: []const f32,
        /// Whether this layer rotates; Llama 4's layers without rope scale their queries by position.
        use_rope: bool = true,
        pos0: usize = 0,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const cfg = self.cfg;
            const qd = cfg.qDim();
            const kvd = cfg.kvDim();
            const half = self.rope.half;
            const norm_first = !cfg.qk_norm_after_rope and cfg.qk_norm != .unit;
            const norm_after = !norm_first and (cfg.qk_norm != .unit or self.use_rope);
            for (first..end) |t|
            {
                const qt = self.q[t * qd ..][0..qd];
                const kt = self.k[t * kvd ..][0..kvd];
                const cs = self.cs[t * half ..][0..half];
                const sn = self.sn[t * half ..][0..half];
                if (norm_first)
                {
                    qkNorm(cfg, qt, self.q_norm);
                    qkNorm(cfg, kt, self.k_norm);
                }
                if (self.use_rope)
                {
                    self.rope.applyAt(qt, cfg.heads, cfg.head_dim, cs, sn);
                    self.rope.applyAt(kt, cfg.kv_heads, cfg.head_dim, cs, sn);
                }
                else if (cfg.attn_temp != 0)
                {
                    const s = cfg.queryScale(self.pos0 + t);
                    for (qt) |*e|
                    {
                        e.* *= s;
                    }
                }
                if (norm_after)
                {
                    qkNorm(cfg, qt, self.q_norm);
                    qkNorm(cfg, kt, self.k_norm);
                }
            }
        }
    };

    /// Splits each head's query and gate out of the gated query projection.
    const SplitGate = struct {
        qg: []const f32,
        q: []f32,
        gate: []f32,
        heads: usize,
        hd: usize,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const qd = self.heads * self.hd;
            for (first..end) |t|
            {
                for (0..self.heads) |hh|
                {
                    const src = self.qg[t * 2 * qd + hh * 2 * self.hd ..];
                    @memcpy(self.q[t * qd + hh * self.hd ..][0..self.hd], src[0..self.hd]);
                    @memcpy(self.gate[t * qd + hh * self.hd ..][0..self.hd], src[self.hd..][0..self.hd]);
                }
            }
        }
    };

    const ApplyGate = struct {
        att: []f32,
        gate: []const f32,
        qd: usize,
        fn run(self: @This(), first: usize, end: usize) void
        {
            for (self.att[first * self.qd .. end * self.qd], self.gate[first * self.qd .. end * self.qd]) |*o, g|
            {
                o.* *= sigmoid(g);
            }
        }
    };

    const Add = struct {
        h: []f32,
        y: []const f32,
        d: usize,
        /// Granite MoE's residual multiplier (TASK-49).
        scale: f32 = 1,
        /// MiniMax's post-norm residual (TASK-53): the block's normalized input times `alpha` takes the residual's place.
        base: []const f32 = &.{},
        alpha: f32 = 0,
        fn run(self: @This(), first: usize, end: usize) void
        {
            if (self.base.len > 0)
            {
                for (self.h[first * self.d .. end * self.d], self.y[first * self.d .. end * self.d], self.base[first * self.d .. end * self.d]) |*hh, o, b|
                {
                    hh.* = b * self.alpha + o;
                }
                return;
            }
            if (self.scale != 1)
            {
                for (self.h[first * self.d .. end * self.d], self.y[first * self.d .. end * self.d]) |*hh, o|
                {
                    hh.* += o * self.scale;
                }
                return;
            }
            for (self.h[first * self.d .. end * self.d], self.y[first * self.d .. end * self.d]) |*hh, o|
            {
                hh.* += o;
            }
        }
    };

    const Route = struct {
        cfg: Config,
        probs: []f32,
        /// A choice bias (ERNIE 4.5): experts are chosen by probability plus bias, weighed by probability.
        bias: []const f32 = &.{},
        idx: []u32,
        wts: []f32,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const cfg = self.cfg;
            const k = cfg.top_k;
            var choice_buf: [deepseek.max_experts]f32 = undefined;
            for (first..end) |t|
            {
                const p = self.probs[t * cfg.experts ..][0..cfg.experts];
                var mx: f32 = -std.math.inf(f32);
                for (p) |pv|
                {
                    mx = @max(mx, pv);
                }
                var sum: f32 = 0;
                for (p) |*pv|
                {
                    pv.* = @exp(pv.* - mx);
                    sum += pv.*;
                }
                for (p) |*pv|
                {
                    pv.* /= sum;
                }
                const it = self.idx[t * k ..][0..k];
                const wt = self.wts[t * k ..][0..k];
                const grouped = cfg.route_groups_used < cfg.route_groups;
                if (self.bias.len > 0 or grouped)
                {
                    const choice = choice_buf[0..cfg.experts];
                    for (choice, p, 0..) |*c, pv, e|
                    {
                        c.* = pv + if (self.bias.len > 0) self.bias[e] else 0;
                    }
                    if (grouped)
                    {
                        maskGroups(cfg, p, choice);
                    }
                    topK(choice, k, it, wt);
                    for (it, wt) |e, *w|
                    {
                        w.* = p[e];
                    }
                }
                else
                {
                    topK(p, k, it, wt);
                }
                if (cfg.route_norm)
                {
                    // Qwen3 renormalizes the chosen probabilities to sum to 1.
                    var s: f32 = 0;
                    for (wt) |v|
                    {
                        s += v;
                    }
                    for (wt) |*v|
                    {
                        v.* /= s;
                    }
                }
                if (cfg.route_scale != 0 and cfg.route_scale != 1)
                {
                    for (wt) |*v|
                    {
                        v.* *= cfg.route_scale;
                    }
                }
            }
        }

        /// DeepSeek V2's group limit (TASK-49): each group ranked by its best probability, and the
        /// experts outside the best groups score 0 in `choice`, as in transformers.
        fn maskGroups(cfg: Config, p: []const f32, choice: []f32) void
        {
            const per = cfg.experts / cfg.route_groups;
            var gscore: [deepseek.max_groups]f32 = undefined;
            var gidx: [deepseek.max_groups]u32 = undefined;
            var gval: [deepseek.max_groups]f32 = undefined;
            for (0..cfg.route_groups) |gi|
            {
                var best: f32 = -std.math.inf(f32);
                for (p[gi * per ..][0..per]) |v|
                {
                    best = @max(best, v);
                }
                gscore[gi] = best;
            }
            const used = cfg.route_groups_used;
            topK(gscore[0..cfg.route_groups], used, gidx[0..used], gval[0..used]);
            for (0..cfg.route_groups) |gi|
            {
                if (std.mem.indexOfScalar(u32, gidx[0..used], @intCast(gi)) == null)
                {
                    @memset(choice[gi * per ..][0..per], 0);
                }
            }
        }
    };

    /// Phi-3.5-MoE's SparseMixer router at inference (TASK-49), two experts: the best by logit,
    /// weighed by a softmax over the logits near it, then the next best likewise without the first.
    const SparseMixer = struct {
        cfg: Config,
        logits: []const f32,
        idx: []u32,
        wts: []f32,
        fn run(self: @This(), first: usize, end: usize) void
        {
            const e = self.cfg.experts;
            for (first..end) |t|
            {
                const s = self.logits[t * e ..][0..e];
                const none = std.math.maxInt(usize);
                const first_e = best(s, none);
                const second_e = best(s, first_e);
                self.idx[t * 2] = @intCast(first_e);
                self.idx[t * 2 + 1] = @intCast(second_e);
                self.wts[t * 2] = self.gate(s, first_e, none);
                self.wts[t * 2 + 1] = self.gate(s, second_e, first_e);
            }
        }

        /// The largest logit's expert, the first of any tie, leaving out `skip`.
        fn best(s: []const f32, skip: usize) usize
        {
            var at: usize = if (skip == 0) 1 else 0;
            for (s, 0..) |v, i|
            {
                if (i != skip and v > s[at])
                {
                    at = i;
                }
            }
            return at;
        }

        /// Expert `chosen`'s share of a softmax over the logits within the threshold of its own.
        fn gate(self: @This(), s: []const f32, chosen: usize, skip: usize) f32
        {
            const top = s[chosen];
            const limit = 2 * self.cfg.mixer_eps;
            var sum: f32 = 0;
            for (s, 0..) |v, i|
            {
                if (i == skip or (top - v) / @max(@abs(v), top) > limit)
                {
                    continue;
                }
                sum += @exp(v - top);
            }
            return 1 / sum;
        }
    };
};

/// One forward pass's lookahead guesses (n x kx experts per horizon and target).
const Guesser = struct {
    w: *const Weights,
    moe: Moe,
    n: usize,
    kx: usize,
    out: []u32,
    val: []f32,
    /// Per expert: how many tokens guessed it.
    votes: []u32,
    wanted_list: []u32,
    /// With hyper-connections (TASK-31): the mix's buffers and stream weights, free between a block's inject and the next mix.
    hc: *const qwen38.Buffers,
    inj: []f32,
    /// With mHC: its buffers, likewise free there.
    mhc: ?*const glm53.Mhc = null,

    /// Guesses layer `target`'s experts from the hidden states `h`, `hz` layers
    /// early, and passes them to `moe.prefetch`. `x` and `logits` are scratch
    /// the caller overwrites later.
    fn guess(self: Guesser, target: usize, hz: usize, h: []const f32, x: []f32, logits: []f32, scratch: []f32) !void
    {
        const cfg = self.w.cfg;
        const d = cfg.d_model;
        const n = self.n;
        const tl = &self.w.layers[target];
        if (!cfg.moeAt(target))
        {
            return;
        }
        const out = self.out[((hz - 1) * cfg.layers + target) * n * self.kx ..][0 .. n * self.kx];
        if (tl.hc_ffn) |hy|
        {
            // The target layer's own mix of the streams as they are now, in place of its norm.
            qwen38.mix(cfg, hy, self.hc, h, n, x, self.inj);
        }
        else if (tl.mhc_ffn) |hc|
        {
            self.mhc.?.pre(cfg, hc, tl.ffn_norm, h, n, x, scratch);
        }
        else
        {
            for (0..n) |t|
            {
                normRow(cfg.norm, h[t * d ..][0..d], tl.ffn_norm, tl.ffn_norm_b, cfg.eps, x[t * d ..][0..d]);
            }
        }
        tl.router.matmul(x, n, logits, scratch);
        const rows = tl.router.rows;
        for (0..n) |t|
        {
            // Softmax keeps the order, so the raw router outputs rank the same; a sigmoid router ranks by score plus bias.
            const row = out[t * self.kx ..][0..self.kx];
            const scores = logits[t * rows ..][0..rows];
            if (cfg.router == .sigmoid)
            {
                for (scores, 0..) |*v, e|
                {
                    v.* = sigmoid(v.*) + if (tl.route_bias.len > 0) tl.route_bias[e] else 0;
                }
            }
            else if (tl.route_bias.len > 0)
            {
                // A softmax router with a choice bias ranks by probability plus bias.
                var mx: f32 = -std.math.inf(f32);
                for (scores) |v|
                {
                    mx = @max(mx, v);
                }
                var sum: f32 = 0;
                for (scores) |*v|
                {
                    v.* = @exp(v.* - mx);
                    sum += v.*;
                }
                for (scores, tl.route_bias) |*v, b|
                {
                    v.* = v.* / sum + b;
                }
            }
            topK(scores, self.kx, row, self.val);
            const p = self.moe.ahead.?;
            if (p.mispredict > 0)
            {
                p.corrupt(row, cfg.experts);
            }
        }
        const f = self.moe.prefetch orelse return;
        @memset(self.votes, 0);
        var count: usize = 0;
        for (out) |e|
        {
            // A zero-compute expert (LongCat) has nothing to load.
            if (e >= cfg.experts)
            {
                continue;
            }
            if (self.votes[e] == 0)
            {
                self.wanted_list[count] = e;
                count += 1;
            }
            self.votes[e] += 1;
        }
        // Experts that more tokens guessed are hinted, and so loaded, first.
        std.sort.insertion(u32, self.wanted_list[0..count], self.votes, struct {
            fn more(v: []u32, a: u32, b: u32) bool
            {
                return v[a] > v[b];
            }
        }.more);
        try f(self.moe.ctx, target, self.wanted_list[0..count]);
        self.moe.ahead.?.prefetches += 1;
    }
};

/// Counts how many of layer `li`'s chosen experts its earlier guesses held.
fn scoreGuesses(p: *Lookahead, guess: []const u32, idx: []const u32, li: usize, n: usize, k: usize, kx: usize, horizon: usize, layers: usize) void
{
    // The first layers were guessed from the embeddings, fewer layers ahead.
    const hz = @min(horizon, li + 1);
    const g = guess[((hz - 1) * layers + li) * n * kx ..][0 .. n * kx];
    for (0..n) |t|
    {
        for (idx[t * k ..][0..k]) |e|
        {
            p.hits[hz - 1] += @intFromBool(std.mem.indexOfScalar(u32, g[t * kx ..][0..kx], e) != null);
        }
    }
    p.total[hz - 1] += n * k;
}

pub fn nowNs() u64
{
    if (@import("builtin").os.tag == .windows)
    {
        return @import("win32.zig").nowNs();
    }
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Index of the largest value; ties go to the lowest index, as torch.argmax.
pub fn argmax(x: []align(1) const f32) usize
{
    var best: usize = 0;
    for (x, 0..) |v, i|
    {
        if (v > x[best])
        {
            best = i;
        }
    }
    return best;
}

/// Picks the next token from a row of logits: the highest one when
/// `temperature` is 0, otherwise a seeded draw, so a run can be repeated.
pub const Sampler = struct {
    temperature: f32 = 0,
    /// Draw only from this many of the most likely tokens; 0 keeps them all.
    top_k: usize = 0,
    /// Draw only from the most likely tokens that together hold this much probability.
    top_p: f32 = 1,
    rng: std.Random.DefaultPrng = .init(0),

    pub fn seeded(temperature: f32, top_k: usize, seed: u64) Sampler
    {
        return .{ .temperature = temperature, .top_k = top_k, .rng = .init(seed) };
    }

    /// `scratch` needs as many values as `logits`.
    pub fn pick(self: *Sampler, logits: []const f32, scratch: []f32) u32
    {
        const best = argmax(logits);
        if (self.temperature <= 0)
        {
            return @intCast(best);
        }
        const p = scratch[0..logits.len];
        var floor: f32 = -std.math.inf(f32);
        if (self.top_k > 0 and self.top_k < logits.len)
        {
            @memcpy(p, logits);
            std.sort.pdq(f32, p, {}, std.sort.desc(f32));
            floor = p[self.top_k - 1];
        }
        var sum: f32 = 0;
        for (logits, p) |v, *pv|
        {
            pv.* = if (v >= floor) @exp((v - logits[best]) / self.temperature) else 0;
            sum += pv.*;
        }
        if (self.top_p > 0 and self.top_p < 1)
        {
            sum = nucleus(p, sum * self.top_p);
        }
        var r = self.rng.random().float(f32) * sum;
        for (p, 0..) |pv, i|
        {
            r -= pv;
            if (pv > 0 and r < 0)
            {
                return @intCast(i);
            }
        }
        return @intCast(best);
    }

    /// Zeroes the weights below the highest cutoff whose kept weights still
    /// reach `target`, found by bisection; returns the kept total.
    fn nucleus(p: []f32, target: f32) f32
    {
        var lo: f32 = 0;
        var hi: f32 = 1; // the most likely token's weight is exactly 1
        for (0..40) |_|
        {
            const mid = (lo + hi) / 2;
            var mass: f32 = 0;
            for (p) |pv|
            {
                if (pv >= mid)
                {
                    mass += pv;
                }
            }
            if (mass >= target)
            {
                lo = mid;
            }
            else
            {
                hi = mid;
            }
        }
        var kept: f32 = 0;
        for (p) |*pv|
        {
            if (pv.* < lo)
            {
                pv.* = 0;
            }
            kept += pv.*;
        }
        return kept;
    }
};

test "top-p keeps only the most likely tokens" {
    // Weights relative to the top token: 1, 0.5, 0.25, 0.125.
    const logits = [_]f32{ 0, -std.math.ln2, -2 * std.math.ln2, -3 * std.math.ln2 };
    var scratch: [4]f32 = undefined;
    var seen: [4]bool = @splat(false);
    var s = Sampler.seeded(1, 0, 7);
    s.top_p = 0.7; // 1 and 0.5 hold 1.5 of 1.875, which is 0.8
    for (0..200) |_|
    {
        seen[s.pick(&logits, &scratch)] = true;
    }
    try std.testing.expect(seen[0] and seen[1] and !seen[2] and !seen[3]);
}

/// Feeds `prompt` from an empty cache, then picks `out.len` tokens one at a
/// time. If set, `step_logits` gets the logits each token was picked from
/// (out.len x vocab). The cache needs room for prompt.len + out.len - 1.
pub fn generate(gpa: std.mem.Allocator, w: *const Weights, moe: Moe, cache: *KvCache, prompt: []const u32, sampler: *Sampler, out: []u32, step_logits: ?[]f32) !void
{
    const vocab = w.cfg.vocab;
    const row = try gpa.alloc(f32, 2 * vocab);
    defer gpa.free(row);
    cache.reset();
    try step(gpa, w, moe, cache, prompt, row[0..vocab], null);
    for (out, 0..) |*tok, i|
    {
        if (step_logits) |sl|
        {
            @memcpy(sl[i * vocab ..][0..vocab], row[0..vocab]);
        }
        tok.* = sampler.pick(row[0..vocab], row[vocab..]);
        if (i + 1 < out.len)
        {
            try step(gpa, w, moe, cache, out[i..][0..1], row[0..vocab], null);
        }
    }
}

/// Whether a mask marks (layer, expert): one entry per expert for every layer, or one per (layer, expert) (TASK-56).
/// A file's multi-token prediction layers, which the engine does not run, may add rows.
pub fn ownsKey(owned: []const bool, cfg: Config, layer: usize, expert: usize) bool
{
    return if (owned.len > cfg.experts) owned[layer * cfg.experts + expert] else owned[expert];
}

test "a mask with a row for a multi-token prediction layer still gives each layer its own owners" {
    var cfg: Config = undefined;
    cfg.layers = 2;
    cfg.experts = 2;
    const owned = [_]bool{ true, true, false, true, false, false };
    try std.testing.expect(ownsKey(&owned, cfg, 0, 0));
    try std.testing.expect(!ownsKey(&owned, cfg, 1, 0));
    try std.testing.expect(ownsKey(&owned, cfg, 1, 1));
    try std.testing.expect(ownsKey(owned[0..2], cfg, 1, 1));
}

// Experts held in this process, by (layer, expert); null if not owned.
pub const LocalExperts = struct {
    cfg: Config,
    experts: []?Expert,
    scratch: []f32,
    out: []f32,
    /// Working space for batched calls (TASK-12), grown as needed.
    batch: []f32 = &.{},
    /// Below this many tokens, calls run one at a time.
    batch_min: usize = 16,
    /// Expert calls run so far, for the live diagram's check (TASK-16b).
    calls: u64 = 0,

    const max_group = 1024;

    pub fn init(a: std.mem.Allocator, cfg: Config, m: loader.Model, owned: []const bool, plan: loader.Plan, region: []const u8) !LocalExperts {
        swiglu_limit = cfg.swiglu_limit;
        swiglu_oai = cfg.swiglu_oai;
        expert_gelu = cfg.expert_gelu;
        const ex = try a.alloc(?Expert, cfg.layers * cfg.experts);
        @memset(ex, null);
        var self: LocalExperts = .{
            .cfg = cfg,
            .experts = ex,
            .scratch = try a.alloc(f32, 3 * cfg.d_ff + @max(cfg.expertDim(), cfg.d_ff)),
            .out = try a.alloc(f32, cfg.expertDim()),
        };
        self.add(m, owned, plan, region);
        return self;
    }

    /// Adds the `owned` experts read into `region` by `plan`, such as a second tier's (TASK-56).
    pub fn add(self: *LocalExperts, m: loader.Model, owned: []const bool, plan: loader.Plan, region: []const u8) void {
        const cfg = self.cfg;
        for (self.experts, 0..) |*e, i| {
            const layer: u32 = @intCast(i / cfg.experts);
            const id: u32 = @intCast(i % cfg.experts);
            if (!ownsKey(owned, cfg, layer, id) or !cfg.moeAt(layer) or !m.exists(layer, id)) {
                continue;
            }
            const mk = struct {
                fn f(w: loader.ExpertWeight, p: loader.Plan, r: []const u8) Mat {
                    return .{ .format = w.format, .rows = @intCast(w.rows), .cols = @intCast(w.cols), .bytes = p.locate(r, w.parts[0]) };
                }
            }.f;
            const gw = m.weight(layer, .gate, id);
            e.* = .{
                .gate = if (gw.parts[0].len == 0) Mat.empty else mk(gw, plan, region),
                .up = mk(m.weight(layer, .up, id), plan, region),
                .down = mk(m.weight(layer, .down, id), plan, region),
                .gate_b = loader.biasOf(m.weight(layer, .gate, id), plan.partsOf(region, m.weight(layer, .gate, id))),
                .up_b = loader.biasOf(m.weight(layer, .up, id), plan.partsOf(region, m.weight(layer, .up, id))),
                .down_b = loader.biasOf(m.weight(layer, .down, id), plan.partsOf(region, m.weight(layer, .down, id))),
            };
        }
    }

    pub fn get(self: *const LocalExperts, layer: usize, expert: usize) ?Expert {
        return self.experts[layer * self.cfg.experts + expert];
    }

    /// `Moe` for a process that owns every expert.
    pub fn moe(self: *LocalExperts) Moe {
        return .{ .ctx = self, .run = runAll };
    }

    /// Frees the batch space.
    pub fn deinit(self: *LocalExperts) void
    {
        if (self.batch.len > 0)
        {
            big_allocator.free(self.batch);
        }
        self.batch = &.{};
    }

    fn runAll(ctx: *anyopaque, layer: usize, x: []const f32, n: usize, idx: []const u32, w: []const f32, out: []f32) anyerror!void {
        const self: *LocalExperts = @ptrCast(@alignCast(ctx));
        const d = self.cfg.expertDim();
        const k = self.cfg.top_k;
        if (n >= self.batch_min or gpu_experts != null)
        {
            return self.runBatched(layer, x, n, idx, w, out);
        }
        for (0..n) |t| {
            for (0..k) |j| {
                if (idx[t * k + j] == Capacity.skip)
                {
                    continue;
                }
                const e = self.get(layer, idx[t * k + j]) orelse return error.ExpertNotLocal;
                e.forward(x[t * d ..][0..d], self.out, self.scratch);
                self.calls += 1;
                for (out[t * d ..][0..d], self.out) |*o, y| o.* += w[t * k + j] * y;
            }
        }
    }

    /// Runs each expert once on all the tokens that chose it, which a long
    /// prefill needs. Each row comes out the same as a call on its own, and
    /// the outputs are summed in the same order, so the result is unchanged.
    fn runBatched(self: *LocalExperts, layer: usize, x: []const f32, n: usize, idx: []const u32, w: []const f32, out: []f32) !void
    {
        const d = self.cfg.expertDim();
        const f = self.cfg.d_ff;
        const k = self.cfg.top_k;
        const ne = self.cfg.experts;
        const calls = n * k;
        if (ne > max_group)
        {
            return error.TooManyExperts;
        }
        // Call order, batch row of each call, then the CPU path's inputs, gate, up, and outputs.
        const small = 2 * calls + n * d;
        const need = small + if (gpu_experts != null) 0 else 3 * calls * d + 2 * calls * f;
        if (self.batch.len < need)
        {
            if (self.batch.len > 0)
            {
                big_allocator.free(self.batch);
            }
            self.batch = &.{};
            self.batch = try big_allocator.alloc(f32, need);
        }
        const order: []u32 = @ptrCast(self.batch[0..calls]);
        const inv: []u32 = @ptrCast(self.batch[calls..][0..calls]);
        const sum = self.batch[2 * calls ..][0 .. n * d];
        // Calls grouped by expert, each group in call order; dropped calls get no row.
        var count: [max_group]u32 = @splat(0);
        var rows: usize = 0;
        for (idx[0..calls]) |e|
        {
            if (e == Capacity.skip)
            {
                continue;
            }
            if (e >= ne)
            {
                return error.BadExpert;
            }
            count[e] += 1;
            rows += 1;
        }
        // Experts with few calls come first, as the GPU's kernels expect (gpu_small_rows).
        var start: [max_group]u32 = undefined;
        var at: u32 = 0;
        for ([_]bool{ true, false }) |few|
        {
            for (0..ne) |e|
            {
                if (count[e] > 0 and (count[e] <= gpu_small_rows) == few)
                {
                    start[e] = at;
                    at += count[e];
                }
            }
        }
        var fill: [max_group]u32 = undefined;
        @memcpy(fill[0..ne], start[0..ne]);
        for (idx[0..calls], 0..) |e, c|
        {
            if (e == Capacity.skip)
            {
                // Weight 0 on row 0 adds nothing on the GPU path.
                inv[c] = 0;
                continue;
            }
            order[fill[e]] = @intCast(c);
            inv[c] = fill[e];
            fill[e] += 1;
        }
        const kept = order[0..rows];
        var used: [max_group]Expert = undefined;
        var starts: [max_group + 1]u32 = undefined;
        var groups: usize = 0;
        for ([_]bool{ true, false }) |few|
        {
            for (0..ne) |e|
            {
                if (count[e] == 0 or (count[e] <= gpu_small_rows) != few)
                {
                    continue;
                }
                used[groups] = self.get(layer, e) orelse return error.ExpertNotLocal;
                starts[groups] = start[e];
                groups += 1;
            }
        }
        starts[groups] = @intCast(rows);
        if (rows == 0)
        {
            return;
        }
        for (0..groups) |g|
        {
            self.calls += starts[g + 1] - starts[g];
        }
        if (gpu_experts) |run|
        {
            // Batch row i is token order[i] / k: reuse `order` once it holds tokens.
            for (kept) |*c|
            {
                c.* /= @intCast(k);
            }
            if (run(.{ .experts = used[0..groups], .first = starts[0 .. groups + 1], .src = kept, .inv = inv, .w = w[0..calls], .x = x[0 .. n * d], .n = n, .k = k, .y = sum }))
            {
                for (out[0 .. n * d], sum) |*o, v|
                {
                    o.* += v;
                }
                return;
            }
            for (inv, 0..) |r, c|
            {
                if (idx[c] != Capacity.skip)
                {
                    order[r] = @intCast(c);
                }
            }
        }
        // Without a GPU the batch has room for the CPU path; after a GPU failure it is borrowed.
        const cpu_need = 3 * calls * d + 2 * calls * f;
        const borrowed = if (self.batch.len < small + cpu_need) try big_allocator.alloc(f32, cpu_need) else @as([]f32, &.{});
        defer
        {
            if (borrowed.len > 0)
            {
                big_allocator.free(borrowed);
            }
        }
        const rest = if (borrowed.len > 0) borrowed else self.batch[small..];
        const xb = rest[0 .. calls * d];
        const gb = rest[calls * d ..][0 .. calls * f];
        const ub = rest[calls * d + calls * f ..][0 .. calls * f];
        const yb = rest[calls * d + 2 * calls * f ..][0 .. calls * d];
        const contrib = rest[2 * calls * d + 2 * calls * f ..][0 .. calls * d];
        for (kept, 0..) |c, i|
        {
            @memcpy(xb[i * d ..][0..d], x[(c / k) * d ..][0..d]);
        }
        for (used[0..groups], 0..) |ex, gi|
        {
            const first = starts[gi];
            const cnt = starts[gi + 1] - first;
            if (!ex.ungated())
            {
                ex.gate.matmul(xb[first * d ..], cnt, gb, self.scratch);
            }
            ex.up.matmul(xb[first * d ..], cnt, ub, self.scratch);
            ex.activate(gb, ub, cnt);
            ex.down.matmul(gb, cnt, yb[first * d ..], self.scratch);
            ex.finish(yb[first * d ..], cnt);
        }
        for (kept, 0..) |c, i|
        {
            @memcpy(contrib[c * d ..][0..d], yb[i * d ..][0..d]);
        }
        for (0..n) |t|
        {
            for (0..k) |j|
            {
                const c = t * k + j;
                if (idx[c] == Capacity.skip)
                {
                    continue;
                }
                for (out[t * d ..][0..d], contrib[c * d ..][0..d]) |*o, y|
                {
                    o.* += w[c] * y;
                }
            }
        }
    }
};

test {
    _ = pool;
    _ = glm53;
}

test "capacity keeps each expert's highest-weight calls and drops the rest" {
    // Two choices per token over 4 experts; expert 1 is chosen by all five tokens.
    var idx = [_]u32{ 1, 0, 1, 2, 1, 3, 1, 0, 1, 2 };
    var wts = [_]f32{ 0.5, 0.1, 0.9, 0.1, 0.2, 0.1, 0.9, 0.1, 0.7, 0.3 };
    var count: [4]u32 = undefined;
    var list: [10]u32 = undefined;
    var cap: Capacity = .{ .expert_limit = 2 };
    cap.apply(0, &idx, &wts, idx.len, &count, &list);
    // Kept: 0.9 at call 2 and the tied 0.9 at call 6 (the earlier token first).
    const want = [_]u32{ Capacity.skip, 0, 1, 2, Capacity.skip, 3, 1, 0, Capacity.skip, 2 };
    try std.testing.expectEqualSlices(u32, &want, &idx);
    try std.testing.expectEqual(@as(f32, 0), wts[0]);
    try std.testing.expectEqual(@as(u64, 3), cap.dropped);
    try std.testing.expectEqual(@as(u64, 10), cap.routed);
    try std.testing.expectEqual(@as(u64, 1), cap.layers_over);
    // Applying again changes nothing: the kept calls already fit.
    cap.apply(0, &idx, &wts, idx.len, &count, &list);
    try std.testing.expectEqual(@as(u64, 3), cap.dropped);
    try std.testing.expectEqualSlices(u32, &want, &idx);
    const cfg: Config = .{ .layers = 1, .d_model = 1, .d_ff = 1, .heads = 1, .kv_heads = 1, .head_dim = 1, .experts = 64, .top_k = 8, .vocab = 1, .eps = 0, .rope_theta = 0 };
    try std.testing.expectEqual(@as(u32, 10), Capacity.limitFor(1.25, 64, cfg, 1));
    try std.testing.expectEqual(@as(u32, 1), Capacity.limitFor(1.25, 1, cfg, 1));
    // Half the experts each: 1.25 x 64 tokens x 8 choices / 2.
    var owner: [64]u8 = undefined;
    for (&owner, 0..) |*o, e|
    {
        o.* = @intFromBool(e >= 32);
    }
    const split = Capacity.init(cfg, 64, 1.25, 0, &owner);
    try std.testing.expectEqual(@as(u32, 320), split.rank_limit[0]);
    try std.testing.expectEqual(@as(u32, 320), split.rank_limit[1]);
    try std.testing.expectEqual(Capacity.none, split.expert_limit);
    try std.testing.expectEqual(@as(u32, 640), Capacity.init(cfg, 64, 1.25, 0, null).rank_limit[0]);
}

test "capacity per rank keeps each rank's highest-weight calls" {
    // Four experts, 0 and 1 on rank 0, 2 and 3 on rank 1; two choices per token.
    const owner = [_]u8{ 0, 0, 1, 1 };
    var idx = [_]u32{ 2, 0, 3, 1, 2, 3, 2, 0 };
    var wts = [_]f32{ 0.6, 0.4, 0.7, 0.3, 0.5, 0.5, 0.9, 0.1 };
    var count: [4]u32 = undefined;
    var list: [8]u32 = undefined;
    var limits: [Capacity.max_ranks]u32 = @splat(Capacity.none);
    limits[1] = 3;
    var cap: Capacity = .{ .owner = &owner, .rank_limit = limits };
    cap.apply(0, &idx, &wts, idx.len, &count, &list);
    // Rank 1 had 5 calls (weights 0.6, 0.7, 0.5, 0.5, 0.9): it keeps 0.9, 0.7, 0.6.
    const want = [_]u32{ 2, 0, 3, 1, Capacity.skip, Capacity.skip, 2, 0 };
    try std.testing.expectEqualSlices(u32, &want, &idx);
    try std.testing.expectEqual(@as(u64, 2), cap.dropped);
    // An expert limit first, then the rank's: expert 2 keeps one call, so rank 1 fits.
    var idx2 = [_]u32{ 2, 0, 3, 1, 2, 3, 2, 0 };
    var wts2 = [_]f32{ 0.6, 0.4, 0.7, 0.3, 0.5, 0.5, 0.9, 0.1 };
    var both: Capacity = .{ .owner = &owner, .rank_limit = limits, .expert_limit = 1 };
    both.apply(0, &idx2, &wts2, idx2.len, &count, &list);
    const want2 = [_]u32{ Capacity.skip, 0, 3, 1, Capacity.skip, Capacity.skip, 2, Capacity.skip };
    try std.testing.expectEqualSlices(u32, &want2, &idx2);
    try std.testing.expectEqual(@as(u64, 4), both.dropped);
}

test "capacity: unchanged output when nothing is dropped, finite output when calls are" {
    const gpa = std.testing.allocator;
    const file = @embedFile("olmoe_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [8]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);
    defer local.deinit();
    // 6 tokens run calls one at a time; 24 run them batched.
    for ([_]usize{ 6, 24 }) |n|
    {
        const tokens = try gpa.alloc(u32, n);
        defer gpa.free(tokens);
        for (tokens, 0..) |*t, i|
        {
            t.* = @intCast((i * 37 + 5) % cfg.vocab);
        }
        const plain = try gpa.alloc(f32, n * cfg.vocab);
        defer gpa.free(plain);
        const roomy = try gpa.alloc(f32, n * cfg.vocab);
        defer gpa.free(roomy);
        const tight = try gpa.alloc(f32, n * cfg.vocab);
        defer gpa.free(tight);
        try forward(gpa, &w, local.moe(), tokens, plain, null);
        var big: Capacity = .{ .expert_limit = @intCast(n) };
        var with = local.moe();
        with.capacity = &big;
        try forward(gpa, &w, with, tokens, roomy, null);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain), std.mem.sliceAsBytes(roomy));
        try std.testing.expectEqual(@as(u64, 0), big.dropped);
        const calls_before = local.calls;
        var small: Capacity = .{ .expert_limit = 1 };
        with.capacity = &small;
        try forward(gpa, &w, with, tokens, tight, null);
        try std.testing.expect(small.dropped > 0);
        try std.testing.expectEqual(small.routed - small.dropped, local.calls - calls_before);
        for (tight) |v|
        {
            try std.testing.expect(std.math.isFinite(v));
        }
        try std.testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(plain), std.mem.sliceAsBytes(tight)));
    }
}

test "tiny OLMoE matches transformers (tools/ref/ref_olmoe.py --tiny)" {
    const tfref = @import("tfref.zig");
    const gpa = std.testing.allocator;
    const file = @embedFile("olmoe_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    // The whole file is the loaded region: one span at offset 0.
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [8]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);

    const golden = try tfref.File.parse(@embedFile("olmoe_tiny.tfref"));
    const prompts: usize = @intCast((try golden.get("config")).i32s()[0]);
    for (0..prompts) |p| {
        var buf: [64]u8 = undefined;
        const ids = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.tokens", .{p}))).i32s();
        const tokens = try gpa.alloc(u32, ids.len);
        defer gpa.free(tokens);
        for (tokens, ids) |*t, id| t.* = @intCast(id);
        const logits = try gpa.alloc(f32, ids.len * cfg.vocab);
        defer gpa.free(logits);
        const trace: Trace = .{ .hidden = try gpa.alloc(f32, cfg.layers * ids.len * cfg.d_model), .topk = try gpa.alloc(u32, cfg.layers * ids.len * cfg.top_k) };
        defer gpa.free(trace.hidden);
        defer gpa.free(trace.topk);
        try forward(gpa, &w, local.moe(), tokens, logits, trace);

        const want = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.logits", .{p}))).f32s();
        for (logits, want) |a, b| try std.testing.expectApproxEqAbs(b, a, 1e-4);
        for (0..cfg.layers) |l| {
            const gi = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.topk_idx", .{ p, l }))).i32s();
            for (trace.topk[l * ids.len * cfg.top_k ..][0 .. ids.len * cfg.top_k], gi) |got, exp| try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
        }
    }
}

test "cached generation matches a full recompute and transformers' generate() on the tiny OLMoE" {
    const tfref = @import("tfref.zig");
    const gpa = std.testing.allocator;
    const file = @embedFile("olmoe_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [8]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);

    const golden = try tfref.File.parse(@embedFile("olmoe_tiny.tfref"));
    const prompts: usize = @intCast((try golden.get("config")).i32s()[0]);
    for (0..prompts) |p|
    {
        var buf: [64]u8 = undefined;
        const ids = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.tokens", .{p}))).i32s();
        const want = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_tokens", .{p}))).i32s();
        const want_logits = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_logits", .{p}))).f32s();
        const g = want.len;
        const all = try gpa.alloc(u32, ids.len + g);
        defer gpa.free(all);
        for (all[0..ids.len], ids) |*t, id|
        {
            t.* = @intCast(id);
        }
        var cache = try KvCache.init(gpa, cfg, ids.len + g);
        defer cache.deinit(gpa);
        var sampler: Sampler = .{};
        const step_logits = try gpa.alloc(f32, g * cfg.vocab);
        defer gpa.free(step_logits);
        try generate(gpa, &w, local.moe(), &cache, all[0..ids.len], &sampler, all[ids.len..], step_logits);

        for (all[ids.len..], want) |got, exp|
        {
            try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
        }
        for (step_logits, want_logits) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-4);
        }
        // The same logits with no cache: one pass over the prompt and every generated token but the last.
        const full = try gpa.alloc(f32, (ids.len + g - 1) * cfg.vocab);
        defer gpa.free(full);
        try forward(gpa, &w, local.moe(), all[0 .. ids.len + g - 1], full, null);
        for (step_logits, full[(ids.len - 1) * cfg.vocab ..]) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-5);
        }
    }
}

test "compact KV caches stay close to f32, and cached steps match a full pass in the same format" {
    const gpa = std.testing.allocator;
    const Case = struct { file: []const u8, yarn: bool };
    const cases = [_]Case{ .{ .file = @embedFile("olmoe_tiny.gguf"), .yarn = false }, .{ .file = @embedFile("qwen3_tiny.gguf"), .yarn = true } };
    for (cases) |cs|
    {
        var h = try gguf.parse(gpa, cs.file, cs.file.len);
        defer h.deinit(gpa);
        const base = try Config.fromGguf(h);
        const cfg = if (cs.yarn) base.withYarn(4, 16) else base;
        var m = try loader.Model.fromGguf(gpa, h);
        defer m.deinit(gpa);
        var whole = [_]loader.Range{.{ .offset = 0, .len = cs.file.len }};
        var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, cs.file.len);
        defer plan.deinit(gpa);
        var w = try Weights.init(gpa, h, cfg, plan, cs.file);
        defer w.deinit();
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var owned: [8]bool = @splat(true);
        var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, cs.file);
        defer local.deinit();

        const n = 40;
        var tokens: [n]u32 = undefined;
        for (&tokens, 0..) |*t, i|
        {
            t.* = @intCast((i * 7919 + 13) % cfg.vocab);
        }
        const ref = try gpa.alloc(f32, n * cfg.vocab);
        defer gpa.free(ref);
        try forward(gpa, &w, local.moe(), &tokens, ref, null);
        var peak: f32 = 0;
        for (ref) |x|
        {
            peak = @max(peak, @abs(x));
        }
        for ([_]KvFormat{ .bf16, .fp8, .bf16_fp8 }) |fmt|
        {
            const got = try gpa.alloc(f32, n * cfg.vocab);
            defer gpa.free(got);
            try forwardAs(gpa, &w, local.moe(), &tokens, got, null, fmt);
            var worst: f32 = 0;
            for (got, ref) |a, b|
            {
                worst = @max(worst, @abs(a - b));
            }
            // Close to f32, and not equal to it: the cache really holds the compact values.
            const bound: f32 = if (fmt == .bf16) 0.02 else 0.1;
            try std.testing.expect(worst > 0 and worst <= bound * peak);

            // One token at a time through a cache of the same format gives the full pass's logits.
            var cache = try KvCache.initAs(gpa, cfg, n, fmt);
            defer cache.deinit(gpa);
            const one = try gpa.alloc(f32, cfg.vocab);
            defer gpa.free(one);
            for (0..n) |t|
            {
                try step(gpa, &w, local.moe(), &cache, tokens[t .. t + 1], one, null);
                for (one, got[t * cfg.vocab ..][0..cfg.vocab]) |a, b|
                {
                    try std.testing.expectApproxEqAbs(b, a, 1e-4);
                }
            }
        }
    }
}

test "tiny Qwen3-MoE with YaRN matches transformers (tools/ref/ref_qwen3.py --tiny)" {
    const tfref = @import("tfref.zig");
    const gpa = std.testing.allocator;
    const file = @embedFile("qwen3_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = (try Config.fromGguf(h)).withYarn(4, 16);
    try std.testing.expectEqualStrings("Qwen3-MoE", cfg.name);
    try std.testing.expectEqual(@as(usize, 2), cfg.kv_heads);
    try std.testing.expectEqual(@as(usize, 32), cfg.head_dim);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [8]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);
    defer local.deinit();

    const golden = try tfref.File.parse(@embedFile("qwen3_tiny.tfref"));
    const prompts: usize = @intCast((try golden.get("config")).i32s()[0]);
    for (0..prompts) |p|
    {
        var buf: [64]u8 = undefined;
        const ids = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.tokens", .{p}))).i32s();
        const tokens = try gpa.alloc(u32, ids.len);
        defer gpa.free(tokens);
        for (tokens, ids) |*t, id|
        {
            t.* = @intCast(id);
        }
        const logits = try gpa.alloc(f32, ids.len * cfg.vocab);
        defer gpa.free(logits);
        const trace: Trace = .{ .hidden = try gpa.alloc(f32, cfg.layers * ids.len * cfg.d_model), .topk = try gpa.alloc(u32, cfg.layers * ids.len * cfg.top_k) };
        defer gpa.free(trace.hidden);
        defer gpa.free(trace.topk);
        try forward(gpa, &w, local.moe(), tokens, logits, trace);
        const want = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.logits", .{p}))).f32s();
        for (logits, want) |a, b|
        {
            try std.testing.expectApproxEqAbs(b, a, 1e-4);
        }
        for (0..cfg.layers) |l|
        {
            const gi = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.topk_idx", .{ p, l }))).i32s();
            for (trace.topk[l * ids.len * cfg.top_k ..][0 .. ids.len * cfg.top_k], gi) |got, exp|
            {
                try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
            }
        }

        const want_tokens = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_tokens", .{p}))).i32s();
        const want_logits = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_logits", .{p}))).f32s();
        const g = want_tokens.len;
        const all = try gpa.alloc(u32, ids.len + g);
        defer gpa.free(all);
        @memcpy(all[0..ids.len], tokens);
        var cache = try KvCache.init(gpa, cfg, ids.len + g);
        defer cache.deinit(gpa);
        var sampler: Sampler = .{};
        const step_logits = try gpa.alloc(f32, g * cfg.vocab);
        defer gpa.free(step_logits);
        try generate(gpa, &w, local.moe(), &cache, all[0..ids.len], &sampler, all[ids.len..], step_logits);
        for (all[ids.len..], want_tokens) |got, exp|
        {
            try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
        }
        for (step_logits, want_logits) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-4);
        }
    }
}

test "tiny Qwen3.5-MoE (Gated DeltaNet, gated attention, shared expert) matches transformers (tools/ref/ref_qwen35.py --tiny)" {
    const tfref = @import("tfref.zig");
    const gpa = std.testing.allocator;
    const file = @embedFile("qwen35_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    try std.testing.expectEqualStrings("Qwen3.5-MoE", cfg.name);
    try std.testing.expect(cfg.recurrent(0) and cfg.recurrent(2) and !cfg.recurrent(3));
    try std.testing.expectEqual(@as(usize, 1), cfg.attnLayers());
    try std.testing.expectEqual(@as(usize, 8), cfg.rotaryDim());
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [8]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);
    defer local.deinit();

    const golden = try tfref.File.parse(@embedFile("qwen35_tiny.tfref"));
    const prompts: usize = @intCast((try golden.get("config")).i32s()[0]);
    for (0..prompts) |p|
    {
        var buf: [64]u8 = undefined;
        const ids = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.tokens", .{p}))).i32s();
        const tokens = try gpa.alloc(u32, ids.len);
        defer gpa.free(tokens);
        for (tokens, ids) |*t, id|
        {
            t.* = @intCast(id);
        }
        const logits = try gpa.alloc(f32, ids.len * cfg.vocab);
        defer gpa.free(logits);
        const trace: Trace = .{ .hidden = try gpa.alloc(f32, cfg.layers * ids.len * cfg.d_model), .topk = try gpa.alloc(u32, cfg.layers * ids.len * cfg.top_k) };
        defer gpa.free(trace.hidden);
        defer gpa.free(trace.topk);
        try forward(gpa, &w, local.moe(), tokens, logits, trace);
        // Each layer's output (all but the last, which transformers reports after the final norm).
        for (0..cfg.layers - 1) |l|
        {
            const hw = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.hidden", .{ p, l }))).f32s();
            for (trace.hidden[l * ids.len * cfg.d_model ..][0 .. ids.len * cfg.d_model], hw, 0..) |a, b, i|
            {
                if (@abs(a - b) > 1e-4)
                {
                    std.debug.print("layer {d}, token {d}, value {d}: {d} against {d}\n", .{ l, i / cfg.d_model, i % cfg.d_model, a, b });
                    return error.TestHiddenMismatch;
                }
            }
        }
        const want = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.logits", .{p}))).f32s();
        for (logits, want) |a, b|
        {
            try std.testing.expectApproxEqAbs(b, a, 1e-4);
        }
        for (0..cfg.layers) |l|
        {
            const gi = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.topk_idx", .{ p, l }))).i32s();
            for (trace.topk[l * ids.len * cfg.top_k ..][0 .. ids.len * cfg.top_k], gi) |got, exp|
            {
                try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
            }
        }

        // Generation steps one token at a time, so the Gated DeltaNet state carries across steps.
        const want_tokens = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_tokens", .{p}))).i32s();
        const want_logits = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_logits", .{p}))).f32s();
        const g = want_tokens.len;
        const all = try gpa.alloc(u32, ids.len + g);
        defer gpa.free(all);
        @memcpy(all[0..ids.len], tokens);
        var cache = try KvCache.init(gpa, cfg, ids.len + g);
        defer cache.deinit(gpa);
        var sampler: Sampler = .{};
        const step_logits = try gpa.alloc(f32, g * cfg.vocab);
        defer gpa.free(step_logits);
        try generate(gpa, &w, local.moe(), &cache, all[0..ids.len], &sampler, all[ids.len..], step_logits);
        for (all[ids.len..], want_tokens) |got, exp|
        {
            try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
        }
        for (step_logits, want_logits) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-4);
        }

        // A hybrid cache cannot step back: truncating empties it, and a rerun gives the same logits.
        try std.testing.expectEqual(@as(usize, 0), cache.truncate(ids.len));
        const again = try gpa.alloc(f32, cfg.vocab);
        defer gpa.free(again);
        try step(gpa, &w, local.moe(), &cache, tokens, again, null);
        for (again, logits[(ids.len - 1) * cfg.vocab ..][0..cfg.vocab]) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-5);
        }
    }
}

test "tiny Qwen3.8-Flash-Next (hyper-connections, QSA, n-gram embedding) matches transformers (tools/ref/ref_qwen38.py --tiny)" {
    const tfref = @import("tfref.zig");
    const gpa = std.testing.allocator;
    const file = @embedFile("qwen38_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    try std.testing.expectEqualStrings("Qwen3.8-Flash-Next", cfg.name);
    try std.testing.expectEqual(@as(usize, 4), cfg.streams);
    try std.testing.expectEqual(@as(usize, 2), cfg.qsaTop());
    try std.testing.expectEqual(@as(?usize, 1), cfg.ple_layer);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [16]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);
    defer local.deinit();

    const golden = try tfref.File.parse(@embedFile("qwen38_tiny.tfref"));
    const prompts: usize = @intCast((try golden.get("config")).i32s()[0]);
    const R = cfg.residual();
    const top = cfg.qsaTop();
    var checked_blocks: usize = 0;
    for (0..prompts) |p|
    {
        var buf: [64]u8 = undefined;
        const ids = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.tokens", .{p}))).i32s();
        const n = ids.len;
        const tokens = try gpa.alloc(u32, n);
        defer gpa.free(tokens);
        for (tokens, ids) |*t, id|
        {
            t.* = @intCast(id);
        }
        const logits = try gpa.alloc(f32, n * cfg.vocab);
        defer gpa.free(logits);
        const trace: Trace = .{
            .hidden = try gpa.alloc(f32, cfg.layers * n * R),
            .topk = try gpa.alloc(u32, cfg.layers * n * cfg.top_k),
            .qsa = try gpa.alloc(i32, cfg.attnLayers() * n * top),
        };
        defer gpa.free(trace.hidden);
        defer gpa.free(trace.topk);
        defer gpa.free(trace.qsa);
        try forward(gpa, &w, local.moe(), tokens, logits, trace);
        // Each layer's output, every stream (all but the last, which transformers reports after the final mix).
        for (0..cfg.layers - 1) |l|
        {
            const hw = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.hidden", .{ p, l }))).f32s();
            for (trace.hidden[l * n * R ..][0 .. n * R], hw, 0..) |a, b, i|
            {
                if (@abs(a - b) > 1e-4)
                {
                    std.debug.print("layer {d}, token {d}, value {d}: {d} against {d}\n", .{ l, i / R, i % R, a, b });
                    return error.TestHiddenMismatch;
                }
            }
        }
        for (0..cfg.layers) |l|
        {
            const gi = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.topk_idx", .{ p, l }))).i32s();
            for (trace.topk[l * n * cfg.top_k ..][0 .. n * cfg.top_k], gi) |got, exp|
            {
                try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
            }
            if (cfg.recurrent(l))
            {
                continue;
            }
            // Every block QSA kept, for each query with more complete blocks than its budget.
            const kept = trace.qsa[cfg.attnIndex(l) * n * top ..][0 .. n * top];
            const from_t = golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.qsa_from", .{ p, l })) catch
            {
                for (kept) |b|
                {
                    try std.testing.expectEqual(@as(i32, -1), b);
                }
                continue;
            };
            const from: usize = @intCast(from_t.i32s()[0]);
            const gb = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.qsa_blocks", .{ p, l }))).i32s();
            for (kept[0 .. from * top]) |b|
            {
                try std.testing.expectEqual(@as(i32, -1), b);
            }
            for (kept[from * top ..], gb, 0..) |got, exp, i|
            {
                if (got != exp)
                {
                    std.debug.print("layer {d}, token {d}: kept block {d}, transformers {d}\n", .{ l, from + i / top, got, exp });
                    return error.TestQsaMismatch;
                }
            }
            checked_blocks += gb.len;
        }
        const want = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.logits", .{p}))).f32s();
        for (logits, want) |a, b|
        {
            try std.testing.expectApproxEqAbs(b, a, 1e-4);
        }

        // Generation steps one token at a time, so the recurrent, n-gram and QSA state carries across steps.
        const want_tokens = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_tokens", .{p}))).i32s();
        const want_logits = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_logits", .{p}))).f32s();
        const g = want_tokens.len;
        const all = try gpa.alloc(u32, n + g);
        defer gpa.free(all);
        @memcpy(all[0..n], tokens);
        var cache = try KvCache.init(gpa, cfg, n + g);
        defer cache.deinit(gpa);
        var sampler: Sampler = .{};
        const step_logits = try gpa.alloc(f32, g * cfg.vocab);
        defer gpa.free(step_logits);
        try generate(gpa, &w, local.moe(), &cache, all[0..n], &sampler, all[n..], step_logits);
        for (all[n..], want_tokens) |got, exp|
        {
            try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
        }
        for (step_logits, want_logits) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-4);
        }

        // A prompt fed in pieces gives the same last logits as in one pass.
        cache.reset();
        const half = n / 2;
        const piece = try gpa.alloc(f32, cfg.vocab);
        defer gpa.free(piece);
        try step(gpa, &w, local.moe(), &cache, tokens[0..half], piece, null);
        try step(gpa, &w, local.moe(), &cache, tokens[half..], piece, null);
        for (piece, logits[(n - 1) * cfg.vocab ..][0..cfg.vocab]) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-5);
        }
    }
    try std.testing.expect(checked_blocks > 0);
}

test "tiny GLM-5.3-Flash (mHC, KDA, MLA with DSA, dense layers) matches transformers (tools/ref/ref_glm53.py --tiny)" {
    const tfref = @import("tfref.zig");
    const gpa = std.testing.allocator;
    const file = @embedFile("glm53_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    try std.testing.expectEqualStrings("GLM-5.3-Flash", cfg.name);
    try std.testing.expectEqual(@as(usize, 4), cfg.streams);
    try std.testing.expectEqual(@as(usize, 1), cfg.dense_layers);
    try std.testing.expectEqual(@as(usize, 2), cfg.dsaTop());
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [8]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);
    defer local.deinit();
    const golden = try tfref.File.parse(@embedFile("glm53_tiny.tfref"));

    // Q4_K, which the tiny experts do not use, against gguf-py on a separate tensor.
    const qt = h.tensor("test.q4_k").?;
    const want_q = (try golden.get("test.q4_k")).f32s();
    const got_q = try gpa.alloc(f32, want_q.len);
    defer gpa.free(got_q);
    try quant.dequantize(qt.format, file[qt.offset..][0..qt.bytes], got_q);
    for (got_q, want_q) |got, exp|
    {
        try std.testing.expectApproxEqAbs(exp, got, 1e-6);
    }

    const prompts: usize = @intCast((try golden.get("config")).i32s()[0]);
    const R = cfg.residual();
    const k = cfg.top_k;
    const top = cfg.dsaTop();
    var checked_pools: usize = 0;
    for (0..prompts) |p|
    {
        var buf: [64]u8 = undefined;
        const ids = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.tokens", .{p}))).i32s();
        const n = ids.len;
        const tokens = try gpa.alloc(u32, n);
        defer gpa.free(tokens);
        for (tokens, ids) |*t, id|
        {
            t.* = @intCast(id);
        }
        const logits = try gpa.alloc(f32, n * cfg.vocab);
        defer gpa.free(logits);
        const trace: Trace = .{
            .hidden = try gpa.alloc(f32, cfg.layers * n * R),
            .topk = try gpa.alloc(u32, cfg.layers * n * k),
            .qsa = try gpa.alloc(i32, cfg.attnLayers() * n * top),
        };
        defer gpa.free(trace.hidden);
        defer gpa.free(trace.topk);
        defer gpa.free(trace.qsa);
        try forward(gpa, &w, local.moe(), tokens, logits, trace);
        for (0..cfg.layers) |l|
        {
            const hw = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.hidden", .{ p, l }))).f32s();
            for (trace.hidden[l * n * R ..][0 .. n * R], hw, 0..) |a, b, i|
            {
                if (@abs(a - b) > 1e-4)
                {
                    std.debug.print("layer {d}, token {d}, value {d}: {d} against {d}\n", .{ l, i / R, i % R, a, b });
                    return error.TestHiddenMismatch;
                }
            }
            if (l >= cfg.dense_layers)
            {
                // transformers' choice order is unspecified, so the sets are compared, ascending.
                const gi = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.topk_idx", .{ p, l }))).i32s();
                for (0..n) |t|
                {
                    const row = trace.topk[(l * n + t) * k ..][0..k];
                    std.mem.sort(u32, row, {}, std.sort.asc(u32));
                    for (row, gi[t * k ..][0..k]) |got, exp|
                    {
                        try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
                    }
                }
            }
            if (cfg.recurrent(l))
            {
                continue;
            }
            const kept = trace.qsa[cfg.attnIndex(l) * n * top ..][0 .. n * top];
            const from_t = golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.dsa_from", .{ p, l })) catch
            {
                for (kept) |b|
                {
                    try std.testing.expectEqual(@as(i32, -1), b);
                }
                continue;
            };
            const from: usize = @intCast(from_t.i32s()[0]);
            const gp = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.dsa_pools", .{ p, l }))).i32s();
            for (kept[0 .. from * top]) |b|
            {
                try std.testing.expectEqual(@as(i32, -1), b);
            }
            for (kept[from * top ..], gp, 0..) |got, exp, i|
            {
                if (got != exp)
                {
                    std.debug.print("layer {d}, token {d}: kept pool {d}, transformers {d}\n", .{ l, from + i / top, got, exp });
                    return error.TestDsaMismatch;
                }
            }
            checked_pools += gp.len;
        }
        const want = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.logits", .{p}))).f32s();
        for (logits, want) |a, b|
        {
            try std.testing.expectApproxEqAbs(b, a, 1e-4);
        }

        // Generation steps one token at a time, so the KDA, MLA and DSA state carries across steps.
        const want_tokens = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_tokens", .{p}))).i32s();
        const want_logits = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_logits", .{p}))).f32s();
        const g = want_tokens.len;
        const all = try gpa.alloc(u32, n + g);
        defer gpa.free(all);
        @memcpy(all[0..n], tokens);
        var cache = try KvCache.init(gpa, cfg, n + g);
        defer cache.deinit(gpa);
        var sampler: Sampler = .{};
        const step_logits = try gpa.alloc(f32, g * cfg.vocab);
        defer gpa.free(step_logits);
        try generate(gpa, &w, local.moe(), &cache, all[0..n], &sampler, all[n..], step_logits);
        for (all[n..], want_tokens) |got, exp|
        {
            try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
        }
        for (step_logits, want_logits) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-4);
        }

        // A prompt fed in pieces gives the same last logits as in one pass.
        cache.reset();
        const half = n / 2;
        const piece = try gpa.alloc(f32, cfg.vocab);
        defer gpa.free(piece);
        try step(gpa, &w, local.moe(), &cache, tokens[0..half], piece, null);
        try step(gpa, &w, local.moe(), &cache, tokens[half..], piece, null);
        for (piece, logits[(n - 1) * cfg.vocab ..][0..cfg.vocab]) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-5);
        }
    }
    try std.testing.expect(checked_pools > 0);
}

test "lookahead on hyper-connections leaves every logit bit-identical" {
    const gpa = std.testing.allocator;
    const file = @embedFile("qwen38_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [16]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);
    const Log = struct {
        calls: usize = 0,
        fn prefetch(ctx: *anyopaque, layer: usize, experts: []const u32) anyerror!void
        {
            _ = layer;
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += @intFromBool(experts.len > 0);
        }
    };
    var log: Log = .{};
    var la: Lookahead = .{ .horizon = 2, .extra = 1 };
    // Experts run through `local`; prefetch hints go to the log.
    const Moe2 = struct {
        local: *LocalExperts,
        log: *Log,
        fn run(ctx: *anyopaque, layer: usize, x: []const f32, n: usize, idx: []const u32, wt: []const f32, out: []f32) anyerror!void
        {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return LocalExperts.runAll(self.local, layer, x, n, idx, wt, out);
        }
        fn prefetch(ctx: *anyopaque, layer: usize, experts: []const u32) anyerror!void
        {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return Log.prefetch(self.log, layer, experts);
        }
    };
    var both: Moe2 = .{ .local = &local, .log = &log };
    const with: Moe = .{ .ctx = &both, .run = Moe2.run, .ahead = &la, .prefetch = Moe2.prefetch };

    const tokens = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 2, 19, 20, 21, 22, 23, 24, 25 };
    const plain = try gpa.alloc(f32, tokens.len * cfg.vocab);
    defer gpa.free(plain);
    const guessed = try gpa.alloc(f32, tokens.len * cfg.vocab);
    defer gpa.free(guessed);
    try forward(gpa, &w, local.moe(), &tokens, plain, null);
    try forward(gpa, &w, with, &tokens, guessed, null);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain), std.mem.sliceAsBytes(guessed));
    try std.testing.expectEqual(@as(usize, cfg.layers), log.calls);
    try std.testing.expect(la.recall(1) > 0 and la.recall(1) <= 1);
}

test "the n-gram hash starts over after an end-of-text token" {
    var cfg: Config = .{ .layers = 1, .d_model = 1, .heads = 1, .kv_heads = 1, .head_dim = 1, .d_ff = 1, .experts = 1, .top_k = 1, .vocab = 16, .eps = 1e-6, .rope_theta = 1 };
    cfg.ple_ngram = 3;
    cfg.ple_heads_per = 1;
    cfg.ple_eos = 2;
    var p: Ple = .{ .table = Mat.empty, .mult = .{ 3, 5, 7, 0 }, .offsets = @splat(0), .sizes = @splat(1 << 40) };
    p.offsets[1] = 1000;
    var out: [8]u64 = undefined;
    // Tokens 9, 2 (end of text), 4: the bigram and trigram at 4 see end-of-text before it,
    // and the trigram at 9 reads the two held end-of-text tokens.
    qwen38.ngramRows(cfg, p, &.{ 2, 2 }, &.{ 9, 2, 4, 6 }, &out);
    try std.testing.expectEqual(@as(u64, (9 * 3) ^ (2 * 5)), out[0]);
    try std.testing.expectEqual(@as(u64, ((9 * 3) ^ (2 * 5) ^ (2 * 7)) + 1000), out[1]);
    try std.testing.expectEqual(@as(u64, (4 * 3) ^ (2 * 5)), out[4]);
    try std.testing.expectEqual(@as(u64, ((4 * 3) ^ (2 * 5) ^ (2 * 7)) + 1000), out[5]);
    try std.testing.expectEqual(@as(u64, ((6 * 3) ^ (4 * 5) ^ (2 * 7)) + 1000), out[7]);
}

test "lookahead guesses leave every logit bit-identical and arrive before their layer" {
    const gpa = std.testing.allocator;
    const file = @embedFile("olmoe_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [8]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);

    // Records each prefetch's target and the layers that had run by then.
    const Log = struct {
        local: *LocalExperts,
        layers_run: usize = 0,
        ok: bool = true,
        calls: usize = 0,
        fn run(ctx: *anyopaque, layer: usize, x: []const f32, n: usize, idx: []const u32, wt: []const f32, out: []f32) anyerror!void
        {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.layers_run = layer + 1;
            return LocalExperts.runAll(self.local, layer, x, n, idx, wt, out);
        }
        fn prefetch(ctx: *anyopaque, layer: usize, experts: []const u32) anyerror!void
        {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            self.ok = self.ok and layer >= self.layers_run and experts.len > 0;
        }
    };
    var log: Log = .{ .local = &local };
    var la: Lookahead = .{ .horizon = 2, .extra = 1 };
    const with: Moe = .{ .ctx = &log, .run = Log.run, .ahead = &la, .prefetch = Log.prefetch };

    const tokens = [_]u32{ 3, 17, 200, 45, 9, 1, 2, 3 };
    const plain = try gpa.alloc(f32, tokens.len * cfg.vocab);
    defer gpa.free(plain);
    const guessed = try gpa.alloc(f32, tokens.len * cfg.vocab);
    defer gpa.free(guessed);
    try forward(gpa, &w, local.moe(), &tokens, plain, null);
    try forward(gpa, &w, with, &tokens, guessed, null);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain), std.mem.sliceAsBytes(guessed));
    try std.testing.expect(log.ok);
    // Tiny OLMoE has 2 layers, both guessed from the embeddings: layer 0 one layer ahead, layer 1 two.
    try std.testing.expectEqual(@as(usize, 2), log.calls);
    try std.testing.expectEqual(@as(u64, tokens.len * cfg.top_k), la.total[0]);
    try std.testing.expectEqual(@as(u64, tokens.len * cfg.top_k), la.total[1]);
    try std.testing.expect(la.recall(1) > 0 and la.recall(1) <= 1);
    try std.testing.expect(la.layer_ns > 0);
}

test "threaded CPU matmuls give the same output as one thread" {
    const gpa = std.testing.allocator;
    const rows = 96;
    const cols = 64;
    const n = 5;
    var rng: std.Random.DefaultPrng = .init(3);
    const r = rng.random();
    const wf = try gpa.alloc(f32, rows * cols);
    defer gpa.free(wf);
    const x = try gpa.alloc(f32, n * cols);
    defer gpa.free(x);
    for ([_][]f32{ wf, x }) |buf|
    {
        for (buf) |*v|
        {
            v.* = r.float(f32) * 2 - 1;
        }
    }
    // Q8_0 blocks: an f16 scale, then 32 signed bytes.
    const q8 = try gpa.alloc(u8, rows * cols / 32 * 34);
    defer gpa.free(q8);
    r.bytes(q8);
    var b: usize = 0;
    while (b < q8.len) : (b += 34)
    {
        std.mem.writeInt(u16, q8[b..][0..2], @bitCast(@as(f16, 0.01)), .little);
    }
    const scratch = try gpa.alloc(f32, cols);
    defer gpa.free(scratch);
    for ([_]Mat{
        .{ .format = .f32, .rows = rows, .cols = cols, .bytes = std.mem.sliceAsBytes(wf) },
        .{ .format = .q8_0, .rows = rows, .cols = cols, .bytes = q8 },
    }) |m|
    {
        const one = try gpa.alloc(f32, n * rows);
        defer gpa.free(one);
        const many = try gpa.alloc(f32, n * rows);
        defer gpa.free(many);
        const saved = Mat.parallel_min;
        defer Mat.parallel_min = saved;
        Mat.parallel_min = std.math.maxInt(usize);
        m.matmul(x, n, one, scratch);
        Mat.parallel_min = 1;
        m.matmulParallel(x, n, many, 4);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(one), std.mem.sliceAsBytes(many));
    }
}

test "batched expert calls give the same output as one call at a time" {
    const gpa = std.testing.allocator;
    const file = @embedFile("olmoe_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    const cfg = try Config.fromGguf(h);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [8]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);
    defer local.deinit();
    var tokens: [40]u32 = undefined;
    for (&tokens, 0..) |*t, i|
    {
        t.* = @intCast((i * 37 + 11) % cfg.vocab);
    }
    const one = try gpa.alloc(f32, tokens.len * cfg.vocab);
    defer gpa.free(one);
    const batched = try gpa.alloc(f32, tokens.len * cfg.vocab);
    defer gpa.free(batched);
    local.batch_min = std.math.maxInt(usize);
    try forward(gpa, &w, local.moe(), &tokens, one, null);
    local.batch_min = 1;
    try forward(gpa, &w, local.moe(), &tokens, batched, null);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(one), std.mem.sliceAsBytes(batched));
}

test "seeded sampling repeats with the same seed and stays inside top_k" {
    const logits = [_]f32{ 0.1, 2.0, 1.9, -1.0, 1.8, 0.0 };
    var scratch: [logits.len]f32 = undefined;
    var a = Sampler.seeded(1.0, 3, 42);
    var b = Sampler.seeded(1.0, 3, 42);
    for (0..200) |_|
    {
        const x = a.pick(&logits, &scratch);
        try std.testing.expectEqual(x, b.pick(&logits, &scratch));
        try std.testing.expect(x == 1 or x == 2 or x == 4);
    }
    var greedy: Sampler = .{};
    try std.testing.expectEqual(@as(u32, 1), greedy.pick(&logits, &scratch));
}

test "rope matches rotate_half on one pair" {
    var x = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0 }; // head_dim 4: pairs (0, 2), (1, 3)
    const cfg: Config = .{ .layers = 1, .d_model = 8, .heads = 2, .kv_heads = 2, .head_dim = 4, .d_ff = 4, .experts = 1, .top_k = 1, .vocab = 1, .eps = 1e-5, .rope_theta = 10000 };
    const r: Rope = .init(cfg);
    r.apply(&x, 2, 4, 1);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1)), x[0], 1e-6);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 1)), x[2], 1e-6);
}

test "topK keeps order and breaks ties toward the lower index" {
    var idx: [3]u32 = undefined;
    var val: [3]f32 = undefined;
    topK(&.{ 0.1, 0.3, 0.3, 0.05, 0.25 }, 3, &idx, &val);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 4 }, &idx);
}

/// Runs a TASK-39 tiny model against transformers' outputs from its tools/ref script: logits,
/// each recorded hidden state, each MoE layer's chosen experts as a set, and greedy generation.
fn checkTiny(comptime stem: []const u8, name: []const u8) !void
{
    return checkTinyMtp(stem, name, 0);
}

/// The same, with the file saying it ends with `mtp` blocks for multi-token prediction.
fn checkTinyMtp(comptime stem: []const u8, name: []const u8, mtp: u64) !void
{
    const tfref = @import("tfref.zig");
    const gpa = std.testing.allocator;
    const embedded = @embedFile(stem ++ ".gguf");
    // An embedded file is only byte aligned, and expert biases are read in place as floats.
    const file = try gpa.alignedAlloc(u8, .fromByteUnits(64), embedded.len);
    defer gpa.free(file);
    @memcpy(file, embedded);
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    var mtp_key: [64]u8 = undefined;
    if (mtp > 0)
    {
        for (h.kvs) |*kv|
        {
            if (std.mem.endsWith(u8, kv.key, ".block_count"))
            {
                kv.value.int += mtp;
            }
        }
        h.kvs = try gpa.realloc(h.kvs, h.kvs.len + 1);
        h.kvs[h.kvs.len - 1] = .{ .key = try std.fmt.bufPrint(&mtp_key, "{s}.nextn_predict_layers", .{h.getString("general.architecture").?}), .value = .{ .int = mtp } };
    }
    const cfg = try Config.fromGguf(h);
    try std.testing.expectEqualStrings(name, cfg.name);
    var m = try loader.Model.fromGguf(gpa, h);
    defer m.deinit(gpa);
    var whole = [_]loader.Range{.{ .offset = 0, .len = file.len }};
    var plan = try loader.Plan.fromRanges(gpa, &whole, 1, 0, file.len);
    defer plan.deinit(gpa);
    var w = try Weights.init(gpa, h, cfg, plan, file);
    defer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned: [64]bool = @splat(true);
    var local = try LocalExperts.init(arena.allocator(), cfg, m, owned[0..cfg.experts], plan, file);
    defer local.deinit();
    const golden = try tfref.File.parse(@embedFile(stem ++ ".tfref"));
    const prompts: usize = @intCast((try golden.get("config")).i32s()[0]);
    const R = cfg.residual(); // a layer's output holds every hyper-connection stream
    const k = cfg.top_k;
    for (0..prompts) |p|
    {
        var buf: [64]u8 = undefined;
        const ids = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.tokens", .{p}))).i32s();
        const n = ids.len;
        const tokens = try gpa.alloc(u32, n);
        defer gpa.free(tokens);
        for (tokens, ids) |*t, id|
        {
            t.* = @intCast(id);
        }
        const logits = try gpa.alloc(f32, n * cfg.vocab);
        defer gpa.free(logits);
        const trace: Trace = .{ .hidden = try gpa.alloc(f32, cfg.layers * n * R), .topk = try gpa.alloc(u32, cfg.layers * n * k) };
        defer gpa.free(trace.hidden);
        defer gpa.free(trace.topk);
        try forward(gpa, &w, local.moe(), tokens, logits, trace);
        for (0..cfg.layers) |l|
        {
            if (golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.hidden", .{ p, l }))) |hw|
            {
                for (trace.hidden[l * n * R ..][0 .. n * R], hw.f32s(), 0..) |a, b, i|
                {
                    if (@abs(a - b) > 1e-4)
                    {
                        std.debug.print("{s}: prompt {d}, layer {d}, token {d}, value {d}: {d} against {d}\n", .{ stem, p, l, i / R, i % R, a, b });
                        return error.TestHiddenMismatch;
                    }
                }
            }
            else |_|
            {}
            const gi = (golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.layer{d}.topk_idx", .{ p, l })) catch continue).i32s();
            var want: [64]u32 = undefined;
            for (0..n) |t|
            {
                const row = trace.topk[(l * n + t) * k ..][0..k];
                for (want[0..k], gi[t * k ..][0..k]) |*o, v|
                {
                    o.* = @intCast(v);
                }
                std.mem.sort(u32, row, {}, std.sort.asc(u32));
                std.mem.sort(u32, want[0..k], {}, std.sort.asc(u32));
                try std.testing.expectEqualSlices(u32, want[0..k], row);
            }
        }
        const want = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.logits", .{p}))).f32s();
        for (logits, want) |a, b|
        {
            try std.testing.expectApproxEqAbs(b, a, 1e-4);
        }

        const want_tokens = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_tokens", .{p}))).i32s();
        const want_logits = (try golden.get(try std.fmt.bufPrint(&buf, "prompt{d}.gen_logits", .{p}))).f32s();
        const g = want_tokens.len;
        const all = try gpa.alloc(u32, n + g);
        defer gpa.free(all);
        @memcpy(all[0..n], tokens);
        var cache = try KvCache.init(gpa, cfg, n + g);
        defer cache.deinit(gpa);
        var sampler: Sampler = .{};
        const step_logits = try gpa.alloc(f32, g * cfg.vocab);
        defer gpa.free(step_logits);
        try generate(gpa, &w, local.moe(), &cache, all[0..n], &sampler, all[n..], step_logits);
        for (all[n..], want_tokens) |got, exp|
        {
            try std.testing.expectEqual(@as(u32, @intCast(exp)), got);
        }
        for (step_logits, want_logits) |got, exp|
        {
            try std.testing.expectApproxEqAbs(exp, got, 1e-4);
        }
    }
}

test "tiny Mixtral (GGUF llama with experts, rope on adjacent pairs) matches transformers (tools/ref/ref_mixtral.py --tiny)"
{
    try checkTiny("mixtral_tiny", "Mixtral");
}

test "tiny DeepSeek V3 (MLA with decoupled rope, grouped routing, YaRN) matches transformers (tools/ref/ref_deepseek.py --tiny)"
{
    try checkTiny("deepseek_tiny", "DeepSeek V3");
}

test "tiny gpt-oss (sinks, sliding window, biases, MXFP4 experts) matches transformers (tools/ref/ref_gptoss.py --tiny)"
{
    try checkTiny("gptoss_tiny", "gpt-oss");
}

test "tiny Qwen2-MoE (attention biases, gated shared expert, built from existing parts) matches transformers (tools/ref/ref_qwen2moe.py --tiny)"
{
    try checkTiny("qwen2moe_tiny", "Qwen2-MoE");
}

test "tiny Qwen3.5-MoE and Qwen3.8 run the same when the file counts an MTP block (TASK-61)"
{
    try checkTinyMtp("qwen3_5_moe_conv", "Qwen3.5-MoE", 1);
    try checkTinyMtp("qwen4_exp_conv", "Qwen3.8-Flash-Next", 1);
}

test "tiny models of every family from llama.cpp's converter match transformers (tools/ref/ref_hf.py --tiny)"
{
    const cases = .{
        .{ "olmoe_conv", "OLMoE" },
        .{ "qwen2_moe_conv", "Qwen2-MoE" },
        .{ "qwen3_moe_conv", "Qwen3-MoE" },
        .{ "mixtral_conv", "Mixtral" },
        .{ "deepseek_v3_conv", "DeepSeek V3" },
        .{ "gpt_oss_conv", "gpt-oss" },
        .{ "qwen3_5_moe_conv", "Qwen3.5-MoE" },
        .{ "qwen4_exp_conv", "Qwen3.8-Flash-Next" },
        .{ "glm5_next_conv", "GLM-5.3-Flash" },
        // TASK-48: families from existing parts.
        .{ "dots1_conv", "dots.llm1" },
        .{ "glm4_moe_conv", "GLM-4.5" },
        .{ "glm4_moe_47_conv", "GLM-4.5" },
        .{ "qwen3_next_conv", "Qwen3-Next" },
        .{ "minimax_m2_conv", "MiniMax-M2" },
        .{ "hunyuan_v1_moe_conv", "Hunyuan-A13B" },
        .{ "ernie4_5_moe_conv", "ERNIE 4.5" },
        .{ "mistral4_conv", "Mistral Large 3" },
        .{ "bailing_moe_v2_conv", "Ling 2" },
        // TASK-49: families from small new parts.
        .{ "granitemoe_conv", "Granite MoE" },
        .{ "dbrx_conv", "DBRX" },
        .{ "phimoe_conv", "Phi-3.5-MoE" },
        .{ "grok-1_conv", "Grok-1" },
        .{ "grok-2_conv", "Grok-2" },
        .{ "arctic_conv", "Arctic" },
        .{ "deepseek_v2_conv", "DeepSeek V2" },
        .{ "deepseek_v32_conv", "DeepSeek V3.2" },
        // TASK-50: Mamba-2 hybrids.
        .{ "nemotron_h_moe_conv", "Nemotron-H" },
        .{ "nemotron_h_puzzle_conv", "Nemotron-H" },
        .{ "granitemoehybrid_conv", "Granite 4" },
        // TASK-51: Llama 4, with Maverick's dense layers between its MoE ones.
        .{ "llama4_conv", "Llama 4" },
        // TASK-52 and TASK-53: Mamba-1, zero-compute experts with the n-gram embedding, and lightning attention.
        .{ "jamba_conv", "Jamba" },
        .{ "longcat_flash_conv", "LongCat-Flash" },
        .{ "longcat_flash_ngram_conv", "LongCat-Flash-Lite" },
        .{ "minimax_m1_conv", "MiniMax-M1" },
    };
    inline for (cases) |c|
    {
        checkTiny(c[0], c[1]) catch |err|
        {
            std.debug.print("{s}: {s}\n", .{ c[0], @errorName(err) });
            return err;
        };
    }
}
