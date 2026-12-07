//! GPU part tests (TASK-47), `zig build parts-gpu -Dgpu=true`. Runs parts.zig's harness on each
//! model on the CPU, then twice on the GPU. The GPU must match transformers and the CPU within the
//! stated tolerances, each GPU-shaped model must reach the kernels its parts have, and a part whose
//! two GPU runs differ is reported, as TASK-42 reported the split's fp8 activations.
const std = @import("std");
const parts = @import("parts.zig");
const gpu = @import("gpu.zig");
const olmoe = @import("olmoe.zig");

/// The GPU against the CPU, over the larger of 1 and the CPU output's largest magnitude.
pub const tolerance_vs_cpu = 1e-4;
/// The GPU against transformers: parts.tolerance times this.
pub const slack = 5;

/// The kernels a model's parts must reach; matmuls always.
const Need = struct { attention: bool = false, qsa: bool = false, delta_rule: bool = false, experts: bool = true };

/// The GPU-shaped models (tools/ref/ref_hf.py --tiny --gpu) first, then every family's tiny model,
/// whose heads the attention kernels do not take but whose matmuls and experts run there.
const models = .{
    .{ "qwen3_moe_gpu", Need{ .attention = true } },
    .{ "qwen3_5_moe_gpu", Need{ .attention = true, .delta_rule = true } },
    .{ "qwen4_exp_gpu", Need{ .qsa = true, .delta_rule = true } },
    .{ "qwen3_next_gpu", Need{ .attention = true, .delta_rule = true } },
    .{ "llama4_gpu", Need{ .attention = true } },
    .{ "olmoe_conv", Need{} },
    .{ "qwen2_moe_conv", Need{} },
    .{ "qwen3_moe_conv", Need{} },
    .{ "mixtral_conv", Need{} },
    .{ "deepseek_v3_conv", Need{} },
    .{ "gpt_oss_conv", Need{ .experts = false } },
    .{ "qwen3_5_moe_conv", Need{} },
    .{ "qwen4_exp_conv", Need{} },
    .{ "glm5_next_conv", Need{} },
    .{ "dots1_conv", Need{} },
    .{ "glm4_moe_conv", Need{} },
    .{ "glm4_moe_47_conv", Need{} },
    .{ "qwen3_next_conv", Need{} },
    .{ "minimax_m2_conv", Need{} },
    .{ "hunyuan_v1_moe_conv", Need{} },
    .{ "ernie4_5_moe_conv", Need{} },
    .{ "mistral4_conv", Need{} },
    .{ "bailing_moe_v2_conv", Need{} },
    .{ "granitemoe_conv", Need{} },
    .{ "dbrx_conv", Need{} },
    .{ "phimoe_conv", Need{} },
    .{ "grok-1_conv", Need{ .experts = false } },
    .{ "arctic_conv", Need{} },
    .{ "deepseek_v2_conv", Need{} },
    .{ "deepseek_v32_conv", Need{} },
    .{ "nemotron_h_moe_conv", Need{} },
    // Its experts' widths are not multiples of 32, which the GPU's kernels need.
    .{ "nemotron_h_puzzle_conv", Need{ .experts = false } },
    .{ "granitemoehybrid_conv", Need{} },
    .{ "llama4_conv", Need{} },
    .{ "jamba_conv", Need{} },
    .{ "longcat_flash_conv", Need{} },
    .{ "longcat_flash_ngram_conv", Need{} },
    .{ "minimax_m1_conv", Need{} },
};

const Hooks = struct {
    matmul: @TypeOf(olmoe.gpu_matmul),
    matmuls: @TypeOf(olmoe.gpu_matmuls),
    experts: @TypeOf(olmoe.gpu_experts),
    attention: @TypeOf(olmoe.gpu_attention),
    delta_rule: @TypeOf(olmoe.gpu_delta_rule),
    qsa: @TypeOf(olmoe.gpu_qsa),
    register: @TypeOf(olmoe.gpu_register),
    unregister: @TypeOf(olmoe.gpu_unregister),
    adopt: @TypeOf(olmoe.gpu_adopt),

    fn take() Hooks
    {
        const h: Hooks = .{
            .matmul = olmoe.gpu_matmul,
            .matmuls = olmoe.gpu_matmuls,
            .experts = olmoe.gpu_experts,
            .attention = olmoe.gpu_attention,
            .delta_rule = olmoe.gpu_delta_rule,
            .qsa = olmoe.gpu_qsa,
            .register = olmoe.gpu_register,
            .unregister = olmoe.gpu_unregister,
            .adopt = olmoe.gpu_adopt,
        };
        olmoe.gpu_matmul = null;
        olmoe.gpu_matmuls = null;
        olmoe.gpu_experts = null;
        olmoe.gpu_attention = null;
        olmoe.gpu_delta_rule = null;
        olmoe.gpu_qsa = null;
        olmoe.gpu_register = null;
        olmoe.gpu_unregister = null;
        olmoe.gpu_adopt = null;
        return h;
    }

    fn put(h: Hooks) void
    {
        olmoe.gpu_matmul = h.matmul;
        olmoe.gpu_matmuls = h.matmuls;
        olmoe.gpu_experts = h.experts;
        olmoe.gpu_attention = h.attention;
        olmoe.gpu_delta_rule = h.delta_rule;
        olmoe.gpu_qsa = h.qsa;
        olmoe.gpu_register = h.register;
        olmoe.gpu_unregister = h.unregister;
        olmoe.gpu_adopt = h.adopt;
    }
};

fn checkModel(comptime stem: []const u8, need: Need) !void
{
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    try gpu.open();
    defer gpu.stop();
    var model: parts.Model = undefined;
    try model.init(gpa, a, stem);
    defer model.deinit(gpa);

    const on = Hooks.take();
    const cpu = try model.run(gpa, a);
    on.put();
    try gpu.map(model.file);
    gpu.ran = .{};
    const first = try model.run(gpa, a);
    const ran = gpu.ran;
    const second = try model.run(gpa, a);

    std.debug.print("parts-gpu: {s}: kernels ran {d} matmuls, {d} fused, {d} expert groups, {d} attention, {d} QSA, {d} delta rule\n", .{ stem, ran.matmul, ran.matmuls, ran.experts, ran.attention, ran.qsa, ran.delta_rule });
    const missing = (ran.matmul + ran.matmuls == 0) or (need.experts and ran.experts == 0) or (need.attention and ran.attention == 0) or
        (need.qsa and ran.qsa == 0) or (need.delta_rule and ran.delta_rule == 0);
    if (missing)
    {
        std.debug.print("parts-gpu: {s}: a part that has a kernel ran on the CPU\n", .{stem});
        return error.TestKernelNotRun;
    }
    try model.checkRef(a, &first, "gpu", slack);
    const vs_cpu = try model.compare(&cpu, &first, "gpu against cpu", false);
    const repeat = try model.compare(&first, &second, "gpu twice", true);
    std.debug.print("parts-gpu: {s}: against the CPU {e:.2}, two GPU runs {e:.2}\n", .{ stem, vs_cpu, repeat });
    if (!(vs_cpu <= tolerance_vs_cpu))
    {
        std.debug.print("parts-gpu: {s}: the GPU is {e:.3} from the CPU, over {e:.1}\n", .{ stem, vs_cpu, tolerance_vs_cpu });
        return error.TestPartMismatch;
    }
}

test "every part runs on the GPU as on the CPU and as in transformers"
{
    inline for (models) |entry|
    {
        checkModel(entry[0], entry[1]) catch |err|
        {
            std.debug.print("{s}: {s}\n", .{ entry[0], @errorName(err) });
            return err;
        };
    }
}
