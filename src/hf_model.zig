//! Hugging Face checkpoint folders (TASK-58): config.json and safetensors shards, read in place.
//! The non-expert tensors get their GGUF names and config.json its GGUF keys, so the family
//! table and the weight loaders work unchanged; the experts go straight into a `loader.Model`.
const std = @import("std");
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const loader = @import("loader.zig");
const quant = @import("quant.zig");
const mf = @import("model_file.zig");
const tokenizer = @import("tokenizer.zig");

pub const Opened = struct {
    header: gguf.Header,
    model: loader.Model,
    /// Owns the names and strings the header points to.
    arena: *std.heap.ArenaAllocator,
    kind: []const u8,
};

/// One transformers `model_type` and the GGUF architecture it runs as.
const Family = struct {
    model_type: []const u8,
    arch: []const u8,
    /// The layer's MoE block in transformers' names.
    moe: []const u8 = "mlp",
    /// Expert projections for gate, up and down.
    proj: [3][]const u8 = .{ "gate_proj", "up_proj", "down_proj" },
    /// The GGUF name of the norm before the experts.
    ffn_norm: []const u8 = "ffn_norm",
    /// The router inside the MoE block.
    router: []const u8 = "gate",
    /// gpt-oss: every expert of a layer in one MXFP4 tensor, gate and up rows interleaved.
    fused: bool = false,
    /// DeepSeek V3: multi-head latent attention, whose kv_b_proj the engine takes as two tensors.
    mla: bool = false,
    /// transformers' default `rms_norm_eps`, for a config.json that leaves it out.
    eps: f64 = 1e-6,
    /// Whether a checkpoint of this family has passed a transformers golden; the rest are refused.
    tested: bool = true,
};

const families = [_]Family{
    .{ .model_type = "qwen2_moe", .arch = "qwen2moe" },
    .{ .model_type = "olmoe", .arch = "olmoe", .eps = 1e-5 },
    .{ .model_type = "qwen3_moe", .arch = "qwen3moe" },
    .{ .model_type = "mixtral", .arch = "llama", .moe = "block_sparse_moe", .proj = .{ "w1", "w3", "w2" }, .eps = 1e-5, .tested = false },
    .{ .model_type = "gpt_oss", .arch = "gpt-oss", .router = "router", .ffn_norm = "post_attention_norm", .fused = true, .eps = 1e-5 },
    .{ .model_type = "deepseek_v3", .arch = "deepseek2", .mla = true },
    .{ .model_type = "kimi_k2", .arch = "deepseek2", .mla = true, .tested = false },
};

/// Tensors that only scale another (quantized) one, read along with it.
const scale_suffixes = [_][]const u8{ ".weight_scale_inv", ".weight_scale", ".weight_scale_2", ".input_scale", ".k_scale", ".v_scale" };

/// Per-layer tensors whose names differ only by the layer number.
const layer_names = [_][2][]const u8{
    .{ "input_layernorm.weight", "attn_norm.weight" },
    .{ "self_attn.q_proj.weight", "attn_q.weight" },
    .{ "self_attn.k_proj.weight", "attn_k.weight" },
    .{ "self_attn.v_proj.weight", "attn_v.weight" },
    .{ "self_attn.o_proj.weight", "attn_output.weight" },
    .{ "self_attn.q_proj.bias", "attn_q.bias" },
    .{ "self_attn.k_proj.bias", "attn_k.bias" },
    .{ "self_attn.v_proj.bias", "attn_v.bias" },
    .{ "self_attn.o_proj.bias", "attn_output.bias" },
    .{ "self_attn.q_norm.weight", "attn_q_norm.weight" },
    .{ "self_attn.k_norm.weight", "attn_k_norm.weight" },
    .{ "mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight" },
    .{ "mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight" },
    .{ "mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight" },
    .{ "mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight" },
    .{ "self_attn.sinks", "attn_sinks.weight" },
    .{ "self_attn.q_a_proj.weight", "attn_q_a.weight" },
    .{ "self_attn.q_a_layernorm.weight", "attn_q_a_norm.weight" },
    .{ "self_attn.q_b_proj.weight", "attn_q_b.weight" },
    .{ "self_attn.kv_a_proj_with_mqa.weight", "attn_kv_a_mqa.weight" },
    .{ "self_attn.kv_a_layernorm.weight", "attn_kv_a_norm.weight" },
    .{ "mlp.gate.e_score_correction_bias", "exp_probs_b.bias" },
    .{ "mlp.shared_experts.gate_proj.weight", "ffn_gate_shexp.weight" },
    .{ "mlp.shared_experts.up_proj.weight", "ffn_up_shexp.weight" },
    .{ "mlp.shared_experts.down_proj.weight", "ffn_down_shexp.weight" },
    .{ "mlp.gate_proj.weight", "ffn_gate.weight" },
    .{ "mlp.up_proj.weight", "ffn_up.weight" },
    .{ "mlp.down_proj.weight", "ffn_down.weight" },
    .{ "self_attn.kv_b_proj.weight", "attn_kv_b.weight" },
};

/// config.json's values.
const Config = struct {
    obj: std.json.ObjectMap,

    fn int(self: Config, names: []const []const u8) ?u64
    {
        for (names) |n|
        {
            if (self.obj.get(n)) |v|
            {
                if (v == .integer and v.integer >= 0)
                {
                    return @intCast(v.integer);
                }
            }
        }
        return null;
    }

    fn need(self: Config, names: []const []const u8) !u64
    {
        return self.int(names) orelse
        {
            std.debug.print("config.json has no {s}\n", .{names[0]});
            return error.BadConfig;
        };
    }

    fn float(self: Config, name: []const u8) ?f64
    {
        const v = self.obj.get(name) orelse return null;
        return switch (v)
        {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => null,
        };
    }

    fn string(self: Config, name: []const u8) ?[]const u8
    {
        const v = self.obj.get(name) orelse return null;
        return if (v == .string) v.string else null;
    }

    fn object(self: Config, name: []const u8) ?Config
    {
        const v = self.obj.get(name) orelse return null;
        return if (v == .object) .{ .obj = v.object } else null;
    }

    fn boolean(self: Config, name: []const u8) ?bool
    {
        const v = self.obj.get(name) orelse return null;
        return if (v == .bool) v.bool else null;
    }

    /// True if `name` is present and not null.
    fn has(self: Config, name: []const u8) bool
    {
        const v = self.obj.get(name) orelse return false;
        return v != .null;
    }
};

fn formatOf(d: safetensors.DType) ?quant.Format
{
    return switch (d)
    {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        else => null,
    };
}

/// Whether the engine runs a checkpoint of this `model_type`.
pub fn runsType(model_type: []const u8) bool
{
    for (&families) |*f|
    {
        if (std.mem.eql(u8, f.model_type, model_type))
        {
            return f.tested;
        }
    }
    return false;
}

/// Whether the engine reads weights quantized this way.
pub fn readsQuant(method: []const u8, algo: []const u8) bool
{
    const nvfp4 = std.mem.eql(u8, method, "modelopt") and std.mem.eql(u8, algo, "NVFP4");
    return std.mem.eql(u8, method, "fp8") or std.mem.eql(u8, method, "mxfp4") or nvfp4;
}

/// Opens the checkpoint folder `dir`, whose shards `file` holds open.
pub fn open(gpa: std.mem.Allocator, dir: []const u8, file: mf.File) !Opened
{
    const arena = try gpa.create(std.heap.ArenaAllocator);
    arena.* = .init(gpa);
    errdefer
    {
        arena.deinit();
        gpa.destroy(arena);
    }
    const a = arena.allocator();

    const config_path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir});
    const config_text = mf.readWhole(a, config_path) catch |err|
    {
        std.debug.print("{s}: cannot read config.json ({t})\n", .{ dir, err });
        return error.BadConfig;
    };
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, config_text, .{}) catch return error.BadConfig;
    if (root != .object)
    {
        return error.BadConfig;
    }
    const cfg: Config = .{ .obj = root.object };
    const model_type = cfg.string("model_type") orelse return error.BadConfig;
    const fam = for (&families) |*f|
    {
        if (std.mem.eql(u8, f.model_type, model_type))
        {
            break f;
        }
    }
    else
    {
        std.debug.print("{s}: model_type {s} is not one the engine runs from safetensors\n", .{ dir, model_type });
        return error.UnsupportedModel;
    };
    if (!fam.tested)
    {
        std.debug.print("{s}: no {s} checkpoint has been tested from safetensors yet; use its GGUF\n", .{ dir, model_type });
        return error.UnsupportedModel;
    }
    var block: [2]u64 = .{ 128, 128 };
    if (cfg.object("quantization_config")) |q|
    {
        const method = q.string("quant_method") orelse "";
        if (!readsQuant(method, q.string("quant_algo") orelse ""))
        {
            std.debug.print("{s}: quantization {s} is not one the engine reads (fp8, mxfp4, ModelOpt NVFP4)\n", .{ dir, method });
            return error.UnsupportedModel;
        }
        if (q.obj.get("weight_block_size")) |v|
        {
            if (v != .array or v.array.items.len != 2 or v.array.items[0] != .integer or v.array.items[1] != .integer)
            {
                return error.BadConfig;
            }
            block = .{ @intCast(v.array.items[0].integer), @intCast(v.array.items[1].integer) };
        }
    }
    const yarn = cfg.object("rope_scaling");
    if (yarn) |r|
    {
        if (!(fam.fused or fam.mla) or !std.mem.eql(u8, r.string("rope_type") orelse r.string("type") orelse "", "yarn"))
        {
            std.debug.print("{s}: rope_scaling in config.json is not supported for {s}\n", .{ dir, model_type });
            return error.UnsupportedModel;
        }
    }

    // Every shard's tensors, by name, at their offsets in the folder's shared offset space.
    var all: std.StringHashMapUnmanaged(safetensors.TensorInfo) = .empty;
    for (file.shards, 0..) |sh, i|
    {
        var first: [8]u8 = undefined;
        try file.readAt(mf.shardBase(i), &first);
        const n = safetensors.headerBytes(&first);
        if (n > sh.bytes)
        {
            std.debug.print("{s}: header runs past the end of the file\n", .{sh.path});
            return error.BadHeader;
        }
        const prefix = try a.alloc(u8, @intCast(n));
        try file.readAt(mf.shardBase(i), prefix);
        const h = safetensors.parse(a, prefix, sh.bytes) catch |err|
        {
            std.debug.print("{s}: {t}\n", .{ sh.path, err });
            return err;
        };
        for (h.tensors) |t|
        {
            var moved = t;
            moved.offset += mf.shardBase(i);
            try all.put(a, t.name, moved);
        }
    }

    const layers = try cfg.need(&.{"num_hidden_layers"});
    const experts = try cfg.need(&.{ "num_experts", "num_local_experts", "n_routed_experts" });
    const dense = cfg.int(&.{"first_k_dense_replace"}) orelse 0;
    const d = try cfg.need(&.{"hidden_size"});
    const d_ff = try cfg.need(&.{ "moe_intermediate_size", "intermediate_size" });
    const heads = try cfg.need(&.{"num_attention_heads"});

    var kvs: std.ArrayList(gguf.KV) = .empty;
    defer kvs.deinit(gpa);
    const Kv = struct {
        list: *std.ArrayList(gguf.KV),
        al: std.mem.Allocator,
        g: std.mem.Allocator,
        arch: []const u8,

        fn put(s: @This(), key: []const u8, v: gguf.Value) !void
        {
            const full = try std.fmt.allocPrint(s.al, "{s}.{s}", .{ s.arch, key });
            try s.list.append(s.g, .{ .key = full, .value = v });
        }
    };
    const kv: Kv = .{ .list = &kvs, .al = a, .g = gpa, .arch = fam.arch };
    try kvs.append(gpa, .{ .key = "general.architecture", .value = .{ .string = fam.arch } });
    try kv.put("block_count", .{ .int = layers });
    try kv.put("embedding_length", .{ .int = d });
    try kv.put("attention.head_count", .{ .int = heads });
    try kv.put("attention.head_count_kv", .{ .int = cfg.int(&.{"num_key_value_heads"}) orelse heads });
    if (cfg.int(&.{"head_dim"})) |hd|
    {
        try kv.put("attention.key_length", .{ .int = hd });
    }
    try kv.put("expert_feed_forward_length", .{ .int = d_ff });
    try kv.put("feed_forward_length", .{ .int = cfg.int(&.{"intermediate_size"}) orelse d_ff });
    try kv.put("expert_count", .{ .int = experts });
    try kv.put("expert_used_count", .{ .int = try cfg.need(&.{ "num_experts_per_tok", "experts_per_token" }) });
    try kv.put("attention.layer_norm_rms_epsilon", .{ .float = cfg.float("rms_norm_eps") orelse fam.eps });
    try kv.put("rope.freq_base", .{ .float = cfg.float("rope_theta") orelse 10000 });
    if (cfg.int(&.{"shared_expert_intermediate_size"})) |s|
    {
        try kv.put("expert_shared_feed_forward_length", .{ .int = s });
    }
    if (cfg.int(&.{"sliding_window"})) |w|
    {
        try kv.put("attention.sliding_window", .{ .int = w });
    }
    if (fam.mla)
    {
        try mlaKeys(cfg, kv, dense);
    }
    if (yarn) |r|
    {
        if (fam.mla)
        {
            // The converter stores 0.1 times mscale_all_dim.
            try kv.put("rope.scaling.yarn_log_multiplier", .{ .float = 0.1 * (r.float("mscale_all_dim") orelse 0) });
        }
        try kv.put("rope.scaling.type", .{ .string = "yarn" });
        try kv.put("rope.scaling.factor", .{ .float = r.float("factor") orelse return error.BadConfig });
        try kv.put("rope.scaling.original_context_length", .{ .int = r.int(&.{"original_max_position_embeddings"}) orelse return error.BadConfig });
        try kv.put("rope.scaling.yarn_beta_fast", .{ .float = r.float("beta_fast") orelse 32 });
        try kv.put("rope.scaling.yarn_beta_slow", .{ .float = r.float("beta_slow") orelse 1 });
    }
    if (std.mem.eql(u8, fam.arch, "llama"))
    {
        // transformers rotates the two halves of each head; llama.cpp's conversion reorders q and k for adjacent pairs.
        try kv.put("rope.halves", .{ .boolean = true });
    }

    const maker = try a.create(Maker);
    maker.* = .{ .base = mf.shardBase(file.shards.len), .block = block };
    const src: Sources = .{ .all = &all, .a = a, .dir = dir };
    var tensors: std.ArrayList(gguf.TensorInfo) = .empty;
    defer tensors.deinit(gpa);
    var skipped: usize = 0;
    var it = all.iterator();
    while (it.next()) |e|
    {
        const name = e.key_ptr.*;
        if (std.mem.indexOf(u8, name, ".experts.") != null)
        {
            continue;
        }
        for (scale_suffixes) |suffix|
        {
            if (std.mem.endsWith(u8, name, suffix))
            {
                break;
            }
        }
        else
        {
            const g_name = try ggufName(a, fam, name) orelse
            {
                if (skipped < 4)
                {
                    std.debug.print("{s}: ignoring tensor {s}\n", .{ dir, name });
                }
                skipped += 1;
                continue;
            };
            const t = e.value_ptr.*;
            if (fam.mla and std.mem.endsWith(u8, name, ".self_attn.kv_b_proj.weight"))
            {
                try src.splitKvB(maker, &tensors, gpa, cfg, g_name, t);
                continue;
            }
            if (try src.quantized(maker, name, t)) |made|
            {
                try tensors.append(gpa, .{ .name = g_name, .dims = .{ made.cols, made.rows, 1, 1 }, .ndim = 2, .ggml_type = made.format.ggmlType(), .format = made.format, .offset = made.range.offset, .bytes = made.range.len });
            }
            else
            {
                try tensors.append(gpa, try toGguf(g_name, t));
            }
        }
    }
    const has_head = for (tensors.items) |t|
    {
        if (std.mem.eql(u8, t.name, "output.weight"))
        {
            break true;
        }
    }
    else false;
    if (!has_head)
    {
        // Tied embeddings: the output projection reads the embedding table.
        const embd = all.get("model.embed_tokens.weight") orelse return error.MissingTensor;
        try tensors.append(gpa, try toGguf("output.weight", embd));
    }

    var m = try loader.Model.alloc(gpa, layers, experts, d, d_ff);
    errdefer m.deinit(gpa);
    for (m.weights, 0..) |*w, i|
    {
        const e: u32 = @intCast(i % m.experts);
        const p: loader.Projection = @fromBackingInt(@intCast((i / m.experts) % 3));
        const l: u32 = @intCast(i / m.experts / 3);
        const s = m.shapeOf(p);
        w.* = .{ .layer = l, .proj = p, .expert = e, .rows = s[0], .cols = s[1], .layout = .gguf, .format = .f32, .parts = .{ .{}, .{}, .{} } };
        if (l < dense)
        {
            // A leading dense layer has no experts; its entries stay empty.
            continue;
        }
        if (fam.fused)
        {
            const got = try src.fusedExpert(maker, l, p, e, s);
            w.format = .mxfp4;
            w.parts = .{ got.data, got.bias, .{} };
            continue;
        }
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "model.layers.{d}.{s}.experts.{d}.{s}.weight", .{ l, fam.moe, e, fam.proj[@backingInt(p)] }) catch unreachable;
        const t = try src.get(name);
        if (try src.quantized(maker, name, t)) |made|
        {
            if (made.rows != s[0] or made.cols != s[1])
            {
                std.debug.print("{s}: {s} holds [{d}, {d}], expected [{d}, {d}] from config.json\n", .{ dir, name, made.rows, made.cols, s[0], s[1] });
                return error.BadShape;
            }
            w.format = made.format;
            w.parts[0] = made.range;
            continue;
        }
        const format = formatOf(t.dtype) orelse
        {
            std.debug.print("{s}: {s} is {t}, not BF16, F16, F32, or FP8 or NVFP4 with its scales\n", .{ dir, name, t.dtype });
            return error.UnsupportedFormat;
        };
        if (t.ndim != 2 or t.shape[0] != s[0] or t.shape[1] != s[1])
        {
            std.debug.print("{s}: {s} has shape {any}, expected [{d}, {d}] from config.json\n", .{ dir, name, t.shape[0..t.ndim], s[0], s[1] });
            return error.BadShape;
        }
        w.format = format;
        w.parts[0] = .{ .offset = t.offset, .len = t.bytes };
    }
    if (maker.list.items.len > 0)
    {
        maker.makes = maker.list.items;
        file.made.?.* = .{ .ctx = maker, .read = Maker.read };
    }

    const header: gguf.Header = .{
        .version = 3,
        .kvs = try kvs.toOwnedSlice(gpa),
        .tensors = try tensors.toOwnedSlice(gpa),
        .alignment = 1,
        .data_offset = 0,
    };
    const fmt = m.weights[m.weights.len - 1].format;
    const kind = try std.fmt.allocPrint(a, "Hugging Face safetensors ({s} experts, {d} shards)", .{ switch (fmt)
    {
        .bf16 => "BF16",
        .f16 => "F16",
        .fp8 => "FP8",
        .nvfp4_f32 => "NVFP4",
        .mxfp4 => "MXFP4",
        else => "F32",
    }, file.shards.len });
    return .{ .header = header, .model = m, .arena = arena, .kind = kind };
}

/// A tensor made as it is read: its place in the made slot, format and shape.
const Made = struct { range: loader.Range, format: quant.Format, rows: u64, cols: u64 };

/// The folder's tensors by name, and the checks that pair a quantized tensor with its scales.
const Sources = struct {
    all: *const std.StringHashMapUnmanaged(safetensors.TensorInfo),
    a: std.mem.Allocator,
    dir: []const u8,

    fn get(self: Sources, name: []const u8) !safetensors.TensorInfo
    {
        return self.all.get(name) orelse
        {
            std.debug.print("{s}: missing tensor {s}\n", .{ self.dir, name });
            return error.MissingTensor;
        };
    }

    fn opt(self: Sources, base: []const u8, suffix: []const u8) ?safetensors.TensorInfo
    {
        var buf: [192]u8 = undefined;
        const n = std.fmt.bufPrint(&buf, "{s}{s}", .{ base, suffix }) catch return null;
        return self.all.get(n);
    }

    /// An FP8 or NVFP4 weight with its scales, repacked into the made slot; null for a plain one.
    fn quantized(self: Sources, maker: *Maker, name: []const u8, t: safetensors.TensorInfo) !?Made
    {
        if (!std.mem.endsWith(u8, name, ".weight") or t.ndim != 2)
        {
            return null;
        }
        const base = name[0 .. name.len - ".weight".len];
        if (t.dtype == .f8_e4m3)
        {
            const sc = self.opt(base, ".weight_scale_inv") orelse return null;
            const rows = t.shape[0];
            const cols = t.shape[1];
            const br = maker.block[0];
            const bc = maker.block[1];
            if (cols % 32 != 0 or bc % 32 != 0 or sc.ndim != 2 or sc.shape[0] != (rows + br - 1) / br or sc.shape[1] != (cols + bc - 1) / bc or (sc.dtype != .f32 and sc.dtype != .bf16))
            {
                std.debug.print("{s}: {s} and its scales do not fit {d} x {d} blocks\n", .{ self.dir, name, br, bc });
                return error.BadShape;
            }
            const bytes = rows * cols / 32 * 36;
            const at = try maker.add(self.a, .{ .kind = .fp8, .bytes = bytes, .rows = rows, .cols = cols, .src = .{ t.offset, sc.offset, 0 }, .scale_cols = sc.shape[1], .scale_f32 = sc.dtype == .f32 });
            return .{ .range = .{ .offset = at, .len = bytes }, .format = .fp8, .rows = rows, .cols = cols };
        }
        if (t.dtype == .u8)
        {
            const global = self.opt(base, ".weight_scale_2") orelse return null;
            const sc = self.opt(base, ".weight_scale") orelse return error.MissingTensor;
            const rows = t.shape[0];
            const cols = t.shape[1] * 2;
            if (cols % 16 != 0 or sc.dtype != .f8_e4m3 or sc.ndim != 2 or sc.shape[0] != rows or sc.shape[1] != cols / 16 or global.dtype != .f32 or global.bytes != 4)
            {
                std.debug.print("{s}: {s} and its scales are not ModelOpt NVFP4\n", .{ self.dir, name });
                return error.BadShape;
            }
            const bytes = rows * cols / 16 * 12;
            const at = try maker.add(self.a, .{ .kind = .nvfp4, .bytes = bytes, .rows = rows, .cols = cols, .src = .{ t.offset, sc.offset, global.offset } });
            return .{ .range = .{ .offset = at, .len = bytes }, .format = .nvfp4_f32, .rows = rows, .cols = cols };
        }
        return null;
    }

    /// DeepSeek's kv_b_proj as the engine's k_b (each head's key part, transposed) and v_b (its value part).
    fn splitKvB(self: Sources, maker: *Maker, tensors: *std.ArrayList(gguf.TensorInfo), gpa: std.mem.Allocator, cfg: Config, g_name: []const u8, t: safetensors.TensorInfo) !void
    {
        const heads = try cfg.need(&.{"num_attention_heads"});
        const nope = try cfg.need(&.{"qk_nope_head_dim"});
        const vdim = try cfg.need(&.{"v_head_dim"});
        const kvr = try cfg.need(&.{"kv_lora_rank"});
        const format = formatOf(t.dtype) orelse
        {
            std.debug.print("{s}: {s} is {t}; the split needs BF16, F16 or F32\n", .{ self.dir, g_name, t.dtype });
            return error.UnsupportedFormat;
        };
        if (t.ndim != 2 or t.shape[0] != heads * (nope + vdim) or t.shape[1] != kvr)
        {
            return error.BadShape;
        }
        const es = format.blockBytes();
        const stem = g_name[0 .. g_name.len - "attn_kv_b.weight".len];
        const k_bytes = heads * kvr * nope * es;
        const k_at = try maker.add(self.a, .{ .kind = .k_b, .bytes = k_bytes, .rows = heads * kvr, .cols = nope, .src = .{ t.offset, 0, 0 }, .heads = heads, .nope = nope, .vdim = vdim, .elem = es });
        try tensors.append(gpa, .{ .name = try std.fmt.allocPrint(self.a, "{s}attn_k_b.weight", .{stem}), .dims = .{ nope, heads * kvr, 1, 1 }, .ndim = 2, .ggml_type = format.ggmlType(), .format = format, .offset = k_at, .bytes = k_bytes });
        const v_bytes = heads * vdim * kvr * es;
        const v_at = try maker.add(self.a, .{ .kind = .v_b, .bytes = v_bytes, .rows = heads * vdim, .cols = kvr, .src = .{ t.offset, 0, 0 }, .heads = heads, .nope = nope, .vdim = vdim, .elem = es });
        try tensors.append(gpa, .{ .name = try std.fmt.allocPrint(self.a, "{s}attn_v_b.weight", .{stem}), .dims = .{ kvr, heads * vdim, 1, 1 }, .ndim = 2, .ggml_type = format.ggmlType(), .format = format, .offset = v_at, .bytes = v_bytes });
    }

    /// One gpt-oss expert's projection out of its layer's MXFP4 tensor, and its bias in f32.
    fn fusedExpert(self: Sources, maker: *Maker, l: u32, p: loader.Projection, e: u32, s: [2]u64) !struct { data: loader.Range, bias: loader.Range }
    {
        var buf: [128]u8 = undefined;
        const stem = std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.{s}_proj", .{ l, if (p == .down) "down" else "gate_up" }) catch unreachable;
        const blocks = try self.get(try std.fmt.allocPrint(self.a, "{s}_blocks", .{stem}));
        const scales = try self.get(try std.fmt.allocPrint(self.a, "{s}_scales", .{stem}));
        const bias = try self.get(try std.fmt.allocPrint(self.a, "{s}_bias", .{stem}));
        const step: u64 = if (p == .down) 1 else 2;
        const nb = s[1] / 32;
        const fused = blocks.shape[1];
        if (blocks.ndim != 4 or blocks.dtype != .u8 or blocks.shape[1] != s[0] * step or blocks.shape[2] != nb or blocks.shape[3] != 16 or e >= blocks.shape[0] or
            scales.ndim != 3 or scales.dtype != .u8 or scales.shape[1] != fused or scales.shape[2] != nb or bias.ndim != 2 or bias.dtype != .bf16 or bias.shape[1] != fused)
        {
            std.debug.print("{s}: {s} does not hold {d} rows of {d} for each expert\n", .{ self.dir, stem, s[0], s[1] });
            return error.BadShape;
        }
        // transformers takes the gate from even rows and the up projection from odd ones.
        const row0: u64 = if (p == .up) 1 else 0;
        const data_bytes = s[0] * nb * 17;
        const data = try maker.add(self.a, .{ .kind = .mxfp4, .bytes = data_bytes, .rows = s[0], .cols = s[1], .src = .{ blocks.offset, scales.offset, 0 }, .expert = e, .row0 = row0, .step = step, .fused_rows = fused });
        const b = try maker.add(self.a, .{ .kind = .bias, .bytes = s[0] * 4, .rows = s[0], .cols = 1, .src = .{ bias.offset, 0, 0 }, .expert = e, .row0 = row0, .step = step, .fused_rows = fused });
        return .{ .data = .{ .offset = data, .len = data_bytes }, .bias = .{ .offset = b, .len = s[0] * 4 } };
    }
};

/// The deepseek2 keys DeepSeek V3's config.json holds under other names.
fn mlaKeys(cfg: Config, kv: anytype, dense: u64) !void
{
    try kv.put("attention.kv_lora_rank", .{ .int = try cfg.need(&.{"kv_lora_rank"}) });
    const rope = try cfg.need(&.{"qk_rope_head_dim"});
    try kv.put("rope.dimension_count", .{ .int = rope });
    if (cfg.int(&.{"q_lora_rank"})) |q|
    {
        try kv.put("attention.q_lora_rank", .{ .int = q });
    }
    try kv.put("attention.key_length_mla", .{ .int = try cfg.need(&.{"qk_nope_head_dim"}) + rope });
    try kv.put("attention.value_length_mla", .{ .int = try cfg.need(&.{"v_head_dim"}) });
    try kv.put("leading_dense_block_count", .{ .int = dense });
    try kv.put("expert_shared_count", .{ .int = cfg.int(&.{"n_shared_experts"}) orelse 0 });
    try kv.put("expert_weights_scale", .{ .float = cfg.float("routed_scaling_factor") orelse 1 });
    try kv.put("expert_group_count", .{ .int = cfg.int(&.{"n_group"}) orelse 1 });
    try kv.put("expert_group_used_count", .{ .int = cfg.int(&.{"topk_group"}) orelse 1 });
    try kv.put("expert_weights_norm", .{ .boolean = cfg.boolean("norm_topk_prob") orelse false });
    // llama.cpp's gating function ids: 1 softmax, 2 sigmoid.
    const sigmoid = std.mem.eql(u8, cfg.string("scoring_func") orelse "softmax", "sigmoid");
    try kv.put("expert_gating_func", .{ .int = @as(u64, if (sigmoid) 2 else 1) });
}

/// One tensor made as it is read, from tensors in the shards.
const Make = struct {
    kind: enum { fp8, nvfp4, mxfp4, bias, k_b, v_b },
    /// From the start of the made slot.
    at: u64 = 0,
    bytes: u64,
    rows: u64,
    cols: u64,
    /// The source tensors' offsets: values, then scales, then a tensor scale.
    src: [3]u64,
    scale_cols: u64 = 0,
    scale_f32: bool = true,
    /// gpt-oss: the expert, its first row in the layer's tensor, the step between its rows, and that tensor's rows.
    expert: u64 = 0,
    row0: u64 = 0,
    step: u64 = 1,
    fused_rows: u64 = 0,
    /// DeepSeek's kv_b_proj: heads, each head's key and value rows, and bytes per value.
    heads: u64 = 0,
    nope: u64 = 0,
    vdim: u64 = 0,
    elem: u64 = 2,
};

/// Makes repacked tensors for `mf.File.readAt`, from several threads at once (the expert cache's loaders).
const Maker = struct {
    list: std.ArrayList(Make) = .empty,
    makes: []const Make = &.{},
    next: u64 = 0,
    base: u64,
    block: [2]u64,

    fn add(self: *Maker, a: std.mem.Allocator, m: Make) !u64
    {
        var x = m;
        x.at = self.next;
        self.next = std.mem.alignForward(u64, self.next + m.bytes, 256);
        try self.list.append(a, x);
        return self.base + x.at;
    }

    fn read(ctx: *anyopaque, file: mf.File, offset: u64, dst: []u8) anyerror!void
    {
        const self: *Maker = @ptrCast(@alignCast(ctx));
        const gpa = std.heap.smp_allocator;
        @memset(dst, 0);
        const end = offset + dst.len;
        // The first tensor that ends after `offset`.
        var lo: usize = 0;
        var hi: usize = self.makes.len;
        while (lo < hi)
        {
            const mid = (lo + hi) / 2;
            if (self.makes[mid].at + self.makes[mid].bytes <= offset)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        var i = lo;
        while (i < self.makes.len and self.makes[i].at < end) : (i += 1)
        {
            const m = self.makes[i];
            const from = @max(m.at, offset);
            const to = @min(m.at + m.bytes, end);
            if (from == m.at and to == m.at + m.bytes)
            {
                try make(file, self.block, m, dst[@intCast(m.at - offset)..][0..@intCast(m.bytes)]);
                continue;
            }
            const whole = try gpa.alloc(u8, @intCast(m.bytes));
            defer gpa.free(whole);
            try make(file, self.block, m, whole);
            @memcpy(dst[@intCast(from - offset)..][0..@intCast(to - from)], whole[@intCast(from - m.at)..][0..@intCast(to - from)]);
        }
    }
};

fn make(file: mf.File, block: [2]u64, m: Make, out: []u8) !void
{
    const gpa = std.heap.smp_allocator;
    const rows: usize = @intCast(m.rows);
    const cols: usize = @intCast(m.cols);
    switch (m.kind)
    {
        .fp8 =>
        {
            const vals = try gpa.alloc(u8, rows * cols);
            defer gpa.free(vals);
            try file.readAt(m.src[0], vals);
            const sr = (m.rows + block[0] - 1) / block[0];
            const sc: usize = @intCast(m.scale_cols);
            const scales = try gpa.alloc(u8, @intCast(sr * sc * @as(u64, if (m.scale_f32) 4 else 2)));
            defer gpa.free(scales);
            try file.readAt(m.src[1], scales);
            for (0..rows) |r|
            {
                for (0..cols / 32) |b|
                {
                    const si = (r / @as(usize, @intCast(block[0]))) * sc + (b * 32) / @as(usize, @intCast(block[1]));
                    const scale: f32 = if (m.scale_f32) @bitCast(std.mem.readInt(u32, scales[si * 4 ..][0..4], .little)) else quant.bf16ToF32(std.mem.readInt(u16, scales[si * 2 ..][0..2], .little));
                    const o = out[(r * (cols / 32) + b) * 36 ..][0..36];
                    std.mem.writeInt(u32, o[0..4], @bitCast(scale), .little);
                    @memcpy(o[4..36], vals[r * cols + b * 32 ..][0..32]);
                }
            }
        },
        .nvfp4 =>
        {
            const vals = try gpa.alloc(u8, rows * cols / 2);
            defer gpa.free(vals);
            try file.readAt(m.src[0], vals);
            const scales = try gpa.alloc(u8, rows * cols / 16);
            defer gpa.free(scales);
            try file.readAt(m.src[1], scales);
            var gb: [4]u8 = undefined;
            try file.readAt(m.src[2], &gb);
            const global: f32 = @bitCast(std.mem.readInt(u32, &gb, .little));
            for (0..rows * cols / 16) |g|
            {
                const o = out[g * 12 ..][0..12];
                std.mem.writeInt(u32, o[0..4], @bitCast(quant.e4m3ToF32(scales[g]) * global), .little);
                // ModelOpt packs values 2j and 2j + 1 into byte j; the block wants j and j + 8.
                const q = vals[g * 8 ..][0..8];
                for (0..8) |k|
                {
                    const lo_v = nibble(q, k);
                    const hi_v = nibble(q, k + 8);
                    o[4 + k] = lo_v | (hi_v << 4);
                }
            }
        },
        .mxfp4 =>
        {
            const nb = cols / 32;
            const fused: usize = @intCast(m.fused_rows);
            const e: usize = @intCast(m.expert);
            const blocks = try gpa.alloc(u8, fused * nb * 16);
            defer gpa.free(blocks);
            try file.readAt(m.src[0] + e * fused * nb * 16, blocks);
            const scales = try gpa.alloc(u8, fused * nb);
            defer gpa.free(scales);
            try file.readAt(m.src[1] + e * fused * nb, scales);
            for (0..rows) |i|
            {
                const r: usize = @intCast(m.row0 + i * m.step);
                for (0..nb) |b|
                {
                    const o = out[(i * nb + b) * 17 ..][0..17];
                    o[0] = scales[r * nb + b];
                    // transformers' layout packs values 2j and 2j + 1 into byte j; ggml's wants j and j + 16.
                    const q = blocks[(r * nb + b) * 16 ..][0..16];
                    for (0..16) |k|
                    {
                        o[1 + k] = nibble(q, k) | (nibble(q, k + 16) << 4);
                    }
                }
            }
        },
        .k_b, .v_b =>
        {
            const heads: usize = @intCast(m.heads);
            const nope: usize = @intCast(m.nope);
            const vdim: usize = @intCast(m.vdim);
            const es: usize = @intCast(m.elem);
            const kvr = if (m.kind == .k_b) rows / heads else cols;
            const raw = try gpa.alloc(u8, heads * (nope + vdim) * kvr * es);
            defer gpa.free(raw);
            try file.readAt(m.src[0], raw);
            for (0..heads) |h|
            {
                const head = raw[h * (nope + vdim) * kvr * es ..];
                if (m.kind == .v_b)
                {
                    @memcpy(out[h * vdim * kvr * es ..][0 .. vdim * kvr * es], head[nope * kvr * es ..][0 .. vdim * kvr * es]);
                    continue;
                }
                // Row c of the head's block is column c of its key rows.
                for (0..kvr) |c|
                {
                    for (0..nope) |n|
                    {
                        @memcpy(out[((h * kvr + c) * nope + n) * es ..][0..es], head[(n * kvr + c) * es ..][0..es]);
                    }
                }
            }
        },
        .bias =>
        {
            const fused: usize = @intCast(m.fused_rows);
            const raw = try gpa.alloc(u8, fused * 2);
            defer gpa.free(raw);
            try file.readAt(m.src[0] + m.expert * fused * 2, raw);
            for (0..rows) |i|
            {
                const r: usize = @intCast(m.row0 + i * m.step);
                const v = quant.bf16ToF32(std.mem.readInt(u16, raw[r * 2 ..][0..2], .little));
                std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
            }
        },
    }
}

/// Value `i` of bytes that hold two 4-bit values each, low nibble first.
fn nibble(q: []const u8, i: usize) u8
{
    return if (i % 2 == 0) q[i / 2] & 0xF else q[i / 2] >> 4;
}

/// The folder's tokenizer: tokenizer.json, with the special tokens, BOS rule and chat template
/// from tokenizer_config.json (or chat_template.jinja), and config.json's ids where it names none.
pub fn loadTokenizer(gpa: std.mem.Allocator, dir: []const u8) !tokenizer.Tokenizer
{
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const json = mf.readWhole(a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{dir})) catch |err|
    {
        std.debug.print("{s}: cannot read tokenizer.json ({t})\n", .{ dir, err });
        return err;
    };
    var tok = try tokenizer.Tokenizer.fromJson(gpa, json);
    errdefer tok.deinit();
    const keep = tok.arena.allocator();
    const tc = readObject(a, dir, "tokenizer_config.json");
    const config = readObject(a, dir, "config.json");
    if (tc) |o|
    {
        tok.bos = idOf(tok, o.get("bos_token"));
        tok.eos = idOf(tok, o.get("eos_token"));
        tok.unk = idOf(tok, o.get("unk_token"));
        tok.pad = idOf(tok, o.get("pad_token"));
        if (o.get("add_bos_token")) |v|
        {
            tok.add_bos = v == .bool and v.bool;
        }
        if (o.get("chat_template")) |v|
        {
            tok.chat_template = try templateOf(keep, v);
        }
    }
    if (config) |o|
    {
        tok.bos = tok.bos orelse intId(o.get("bos_token_id"));
        tok.eos = tok.eos orelse intId(o.get("eos_token_id"));
    }
    tok.add_bos = tok.add_bos and tok.bos != null;
    if (readOptional(a, dir, "chat_template.jinja")) |t|
    {
        tok.chat_template = try keep.dupe(u8, t);
    }
    // A chat model's end of turn, when generation_config.json stops on more than the end of text.
    if (readObject(a, dir, "generation_config.json")) |o|
    {
        if (o.get("eos_token_id")) |v|
        {
            const ids: []const std.json.Value = if (v == .array) v.array.items else &.{v};
            for (ids) |x|
            {
                const id = intId(x) orelse continue;
                if (tok.eos == null)
                {
                    tok.eos = id;
                }
                else if (id != tok.eos.? and tok.eot == null)
                {
                    tok.eot = id;
                }
            }
        }
    }
    return tok;
}

/// A file the folder may leave out, read quietly.
fn readOptional(a: std.mem.Allocator, dir: []const u8, name: []const u8) ?[]u8
{
    const path = std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0) catch return null;
    if (!mf.exists(path))
    {
        return null;
    }
    return mf.readWhole(a, path) catch null;
}

fn readObject(a: std.mem.Allocator, dir: []const u8, name: []const u8) ?std.json.ObjectMap
{
    const text = readOptional(a, dir, name) orelse return null;
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return null;
    return if (v == .object) v.object else null;
}

fn intId(v: ?std.json.Value) ?u32
{
    const x = v orelse return null;
    return if (x == .integer and x.integer >= 0 and x.integer <= std.math.maxInt(u32)) @intCast(x.integer) else null;
}

/// The id of a special token given as its text or as {"content": text}.
fn idOf(tok: tokenizer.Tokenizer, v: ?std.json.Value) ?u32
{
    const x = v orelse return null;
    const text = switch (x)
    {
        .string => |s| s,
        .object => |o| if (o.get("content")) |c| (if (c == .string) c.string else return null) else return null,
        else => return null,
    };
    for (tok.pieces, 0..) |p, i|
    {
        if (std.mem.eql(u8, p, text))
        {
            return @intCast(i);
        }
    }
    return null;
}

/// A chat template given as a string or as a list of named templates, of which "default" is used.
fn templateOf(a: std.mem.Allocator, v: std.json.Value) !?[]const u8
{
    switch (v)
    {
        .string => |s| return try a.dupe(u8, s),
        .array => |arr|
        {
            for (arr.items) |item|
            {
                if (item != .object)
                {
                    continue;
                }
                const name = item.object.get("name") orelse continue;
                const t = item.object.get("template") orelse continue;
                if (name == .string and t == .string and std.mem.eql(u8, name.string, "default"))
                {
                    return try a.dupe(u8, t.string);
                }
            }
            return null;
        },
        else => return null,
    }
}

/// The GGUF name of a non-expert tensor, or null if the engine has no use for it.
fn ggufName(a: std.mem.Allocator, fam: *const Family, name: []const u8) !?[]const u8
{
    if (std.mem.eql(u8, name, "model.embed_tokens.weight"))
    {
        return "token_embd.weight";
    }
    if (std.mem.eql(u8, name, "lm_head.weight"))
    {
        return "output.weight";
    }
    if (std.mem.eql(u8, name, "model.norm.weight"))
    {
        return "output_norm.weight";
    }
    const pre = "model.layers.";
    if (!std.mem.startsWith(u8, name, pre))
    {
        return null;
    }
    const rest = name[pre.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const part = rest[dot + 1 ..];
    var gate_buf: [64]u8 = undefined;
    const gate = std.fmt.bufPrint(&gate_buf, "{s}.{s}.weight", .{ fam.moe, fam.router }) catch unreachable;
    var bias_buf: [64]u8 = undefined;
    const gate_bias = std.fmt.bufPrint(&bias_buf, "{s}.{s}.bias", .{ fam.moe, fam.router }) catch unreachable;
    const to: []const u8 = if (std.mem.eql(u8, part, "post_attention_layernorm.weight"))
        try std.fmt.allocPrint(a, "{s}.weight", .{fam.ffn_norm})
    else if (std.mem.eql(u8, part, gate))
        "ffn_gate_inp.weight"
    else if (std.mem.eql(u8, part, gate_bias))
        "ffn_gate_inp.bias"
    else for (layer_names) |pair|
    {
        if (std.mem.eql(u8, part, pair[0]))
        {
            break pair[1];
        }
    }
    else return null;
    return try std.fmt.allocPrint(a, "blk.{d}.{s}", .{ layer, to });
}

fn toGguf(name: []const u8, t: safetensors.TensorInfo) !gguf.TensorInfo
{
    const format = formatOf(t.dtype) orelse
    {
        std.debug.print("{s}: {t} is not BF16, F16 or F32\n", .{ name, t.dtype });
        return error.UnsupportedFormat;
    };
    var out: gguf.TensorInfo = .{
        .name = name,
        .dims = .{ 1, 1, 1, 1 },
        .ndim = @max(t.ndim, 1),
        .ggml_type = format.ggmlType(),
        .format = format,
        .offset = t.offset,
        .bytes = t.bytes,
    };
    for (0..t.ndim) |i|
    {
        out.dims[i] = t.shape[t.ndim - 1 - i];
    }
    return out;
}

test "transformers names map to GGUF names" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const qwen2 = &families[0];
    const mixtral = &families[3];
    try std.testing.expectEqualStrings("blk.3.attn_q.bias", (try ggufName(a, qwen2, "model.layers.3.self_attn.q_proj.bias")).?);
    try std.testing.expectEqualStrings("blk.0.ffn_gate_inp.weight", (try ggufName(a, qwen2, "model.layers.0.mlp.gate.weight")).?);
    try std.testing.expectEqualStrings("blk.1.ffn_gate_inp.weight", (try ggufName(a, mixtral, "model.layers.1.block_sparse_moe.gate.weight")).?);
    try std.testing.expectEqualStrings("blk.2.ffn_norm.weight", (try ggufName(a, qwen2, "model.layers.2.post_attention_layernorm.weight")).?);
    try std.testing.expectEqualStrings("blk.9.ffn_gate_inp_shexp.weight", (try ggufName(a, qwen2, "model.layers.9.mlp.shared_expert_gate.weight")).?);
    try std.testing.expectEqual(@as(?[]const u8, null), try ggufName(a, qwen2, "model.layers.0.self_attn.rotary_emb.inv_freq"));
}

test "a tensor's shape is reversed into GGUF dims" {
    const t: safetensors.TensorInfo = .{ .name = "x", .dtype = .bf16, .shape = .{ 5, 7, 1, 1 }, .ndim = 2, .offset = 64, .bytes = 70 };
    const g = try toGguf("blk.0.attn_q.weight", t);
    try std.testing.expectEqual([4]u64{ 7, 5, 1, 1 }, g.dims);
    try std.testing.expectEqual(quant.Format.bf16, g.format);
}

test "repacked FP8, NVFP4 and MXFP4 tensors decode to the checkpoint's values" {
    const plat = @import("plat.zig");
    const gpa = std.testing.allocator;
    const dir = if (@import("builtin").os.tag == .windows) plat.env("TEMP") orelse return error.SkipZigTest else "/tmp";
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/tf_hf_make_test.bin", .{dir}, 0);
    defer gpa.free(path);
    defer plat.deleteFile(path);
    var src: [512]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(58);
    rng.random().bytes(&src);
    for (src[0..256]) |*s|
    {
        if (s.* & 0x7F == 0x7F)
        {
            s.* ^= 1; // no E4M3 NaNs among the FP8 values
        }
    }
    for (src[256..272]) |*s|
    {
        s.* = 0x30 | (s.* & 0x07); // E4M3 scales near one, never NaN
    }
    std.mem.writeInt(u32, src[272..276], @bitCast(@as(f32, 0.75)), .little);
    for (src[300..316]) |*s|
    {
        s.* = 120 + s.* % 16; // E8M0 scales near one
    }
    try plat.writeFile(path, &src);
    const file = try mf.File.open(path);
    defer file.close();
    var out: [256]u8 = undefined;
    var got: [64]f32 = undefined;

    // FP8: 2 x 64 values from offset 0, one f32 scale at 272 for the whole 128 x 128 block.
    try make(file, .{ 128, 128 }, .{ .kind = .fp8, .bytes = 4 * 36, .rows = 2, .cols = 64, .src = .{ 0, 272, 0 }, .scale_cols = 1 }, &out);
    var all: [128]f32 = undefined;
    try quant.dequantize(.fp8, out[0 .. 4 * 36], &all);
    for (all, src[0..128]) |v, q|
    {
        try std.testing.expectEqual(quant.e4m3ToF32(q) * 0.75, v);
    }

    // NVFP4: 2 x 32 values (32 bytes at 0), 4 block scales at 256, the tensor scale at 272.
    try make(file, .{ 128, 128 }, .{ .kind = .nvfp4, .bytes = 4 * 12, .rows = 2, .cols = 32, .src = .{ 0, 256, 272 } }, &out);
    try quant.dequantize(.nvfp4_f32, out[0 .. 4 * 12], &got);
    var want: [64]f32 = undefined;
    try quant.dequantizeModelOptNvfp4(src[0..32], src[256..260], 0.75, 2, 32, &want);
    try std.testing.expectEqualSlices(f32, &want, &got);

    // MXFP4: expert 1 of 2, its 4 fused rows of 64 values; the gate is the even rows.
    try make(file, .{ 128, 128 }, .{ .kind = .mxfp4, .bytes = 2 * 2 * 17, .rows = 2, .cols = 64, .src = .{ 0, 300, 0 }, .expert = 1, .row0 = 0, .step = 2, .fused_rows = 4 }, &out);
    var gate: [128]f32 = undefined;
    try quant.dequantize(.mxfp4, out[0 .. 2 * 2 * 17], &gate);
    for (0..2) |i|
    {
        const r = 4 + i * 2; // row in the layer's tensor: the expert's own rows come after expert 0's
        for (0..64) |c|
        {
            const b = r * 2 + c / 32;
            const code = nibble(src[b * 16 ..][0..16], c % 32);
            try std.testing.expectEqual(quant.e8m0Half(src[300 + b]) * e2m1Doubled(code), gate[i * 64 + c]);
        }
    }
}

fn e2m1Doubled(code: u8) f32
{
    const t = [16]f32{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    return t[code];
}
