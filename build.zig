const std = @import("std");

const c_sources = [_][]const u8{ "csrc/tf_version.c", "csrc/tf_wire.c", "csrc/tf_crc32c.c" };
const wasm3_sources = [_][]const u8{
    "csrc/wasm3/m3_bind.c",     "csrc/wasm3/m3_code.c",          "csrc/wasm3/m3_compile.c",  "csrc/wasm3/m3_core.c",
    "csrc/wasm3/m3_env.c",      "csrc/wasm3/m3_deterministic.c", "csrc/wasm3/m3_exec.c",     "csrc/wasm3/m3_function.c",
    "csrc/wasm3/m3_info.c",     "csrc/wasm3/m3_module.c",        "csrc/wasm3/m3_parse.c",    "csrc/wasm3/m3_snapshot.c",
    "csrc/wasm3/m3_validate.c", "csrc/wasm3/m3_xxh64.c",
};
// Only what Python needs is built in, and always optimized: it is an interpreter.
const wasm3_flags = [_][]const u8{
    "-O3",                          "-fno-sanitize=undefined", "-Dd_m3HasSnapshots=0", "-Dd_m3HasStackSwitching=0",
    "-Dd_m3HasMemory64=0",          "-Dd_m3HasMultiMemory=0",  "-Dd_m3HasAtomics=0",   "-Dd_m3HasWideArithmetic=0",
    "-Dd_m3GuardedMemory=0",        "-Dd_m3HasExceptionHandling=0", "-Dd_m3HasTypedRefs=0",    "-Dd_m3HasGasMetering=0",
};
const c_flags = [_][]const u8{ "-std=c11", "-Wall", "-Wextra", "-Werror" };

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const engine = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    engine.addIncludePath(b.path("include"));
    engine.addCSourceFiles(.{ .files = &c_sources, .flags = &c_flags });
    // Golden outputs from tools/ref/ref_moe.py, embedded for the reference test.
    engine.addAnonymousImport("moe_tiny.tfref", .{ .root_source_file = b.path("tests/golden/moe_tiny.tfref") });
    // Quantized-format fixture and its golden values from tools/ref/ref_quant.py.
    engine.addAnonymousImport("quant_tiny.gguf", .{ .root_source_file = b.path("tests/golden/quant_tiny.gguf") });
    engine.addAnonymousImport("quant_tiny.tfref", .{ .root_source_file = b.path("tests/golden/quant_tiny.tfref") });
    engine.addAnonymousImport("quant_formats.gguf", .{ .root_source_file = b.path("tests/golden/quant_formats.gguf") });
    engine.addAnonymousImport("quant_formats.tfref", .{ .root_source_file = b.path("tests/golden/quant_formats.tfref") });
    engine.addAnonymousImport("nvfp4_tiny.safetensors", .{ .root_source_file = b.path("tests/golden/nvfp4_tiny.safetensors") });
    engine.addAnonymousImport("nvfp4_tiny.config.json", .{ .root_source_file = b.path("tests/golden/nvfp4_tiny.config.json") });
    engine.addAnonymousImport("nvfp4_tiny.tfref", .{ .root_source_file = b.path("tests/golden/nvfp4_tiny.tfref") });
    // Tiny random OLMoE and transformers' outputs for it (tools/ref/ref_olmoe.py --tiny).
    engine.addAnonymousImport("olmoe_tiny.gguf", .{ .root_source_file = b.path("tests/golden/olmoe_tiny.gguf") });
    engine.addAnonymousImport("olmoe_tiny.tfref", .{ .root_source_file = b.path("tests/golden/olmoe_tiny.tfref") });
    // Tiny random Qwen3-MoE with YaRN and transformers' outputs for it (tools/ref/ref_qwen3.py --tiny).
    engine.addAnonymousImport("qwen3_tiny.gguf", .{ .root_source_file = b.path("tests/golden/qwen3_tiny.gguf") });
    engine.addAnonymousImport("qwen3_tiny.tfref", .{ .root_source_file = b.path("tests/golden/qwen3_tiny.tfref") });
    engine.addAnonymousImport("qwen35_tiny.gguf", .{ .root_source_file = b.path("tests/golden/qwen35_tiny.gguf") });
    engine.addAnonymousImport("qwen35_tiny.tfref", .{ .root_source_file = b.path("tests/golden/qwen35_tiny.tfref") });
    engine.addAnonymousImport("qwen38_tiny.gguf", .{ .root_source_file = b.path("tests/golden/qwen38_tiny.gguf") });
    engine.addAnonymousImport("qwen38_tiny.tfref", .{ .root_source_file = b.path("tests/golden/qwen38_tiny.tfref") });
    engine.addAnonymousImport("glm53_tiny.gguf", .{ .root_source_file = b.path("tests/golden/glm53_tiny.gguf") });
    engine.addAnonymousImport("glm53_tiny.tfref", .{ .root_source_file = b.path("tests/golden/glm53_tiny.tfref") });
    // TASK-39's three families, from tools/ref/ref_{mixtral,deepseek,gptoss}.py --tiny, and TASK-46's
    // tiny models from llama.cpp's converter (tools/ref/ref_hf.py --tiny).
    for ([_][]const u8{ "mixtral_tiny", "deepseek_tiny", "gptoss_tiny", "qwen2moe_tiny", "olmoe_conv", "qwen2_moe_conv", "qwen3_moe_conv", "mixtral_conv", "deepseek_v3_conv", "gpt_oss_conv", "qwen3_5_moe_conv", "qwen4_exp_conv", "glm5_next_conv", "dots1_conv", "glm4_moe_conv", "glm4_moe_47_conv", "qwen3_next_conv", "minimax_m2_conv", "hunyuan_v1_moe_conv", "ernie4_5_moe_conv", "mistral4_conv", "bailing_moe_v2_conv", "granitemoe_conv", "dbrx_conv", "phimoe_conv", "grok-1_conv", "grok-2_conv", "arctic_conv", "deepseek_v2_conv", "deepseek_v32_conv", "nemotron_h_moe_conv", "nemotron_h_puzzle_conv", "granitemoehybrid_conv", "llama4_conv", "jamba_conv", "longcat_flash_conv", "longcat_flash_ngram_conv", "minimax_m1_conv" }) |stem|
    {
        for ([_][]const u8{ ".gguf", ".tfref", ".parts.tfref" }) |ext|
        {
            // Part fixtures (TASK-47, tools/ref/ref_parts.py) exist for the converter's models only.
            if (std.mem.eql(u8, ext, ".parts.tfref") and !std.mem.endsWith(u8, stem, "_conv"))
            {
                continue;
            }
            const name = b.fmt("{s}{s}", .{ stem, ext });
            engine.addAnonymousImport(name, .{ .root_source_file = b.path(b.fmt("tests/golden/{s}", .{name})) });
        }
    }
    // The TCP transport uses Winsock on Windows.
    if (target.result.os.tag == .windows) engine.linkSystemLibrary("ws2_32", .{});

    const exe = b.addExecutable(.{ .name = "tfswarm-poc", .root_module = engine });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run the engine").dependOn(&run.step);

    // Pure C consumer of the public headers, to prove the ABI from the C side.
    const abi = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    abi.addIncludePath(b.path("include"));
    abi.addCSourceFiles(.{ .files = &c_sources, .flags = &c_flags });
    abi.addCSourceFile(.{ .file = b.path("tests/abi_test.c"), .flags = &c_flags });
    const abi_test = b.addExecutable(.{ .name = "abi_test", .root_module = abi });

    const tests = b.addTest(.{ .root_module = engine });
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    test_step.dependOn(&b.addRunArtifact(abi_test).step);

    // Two-process dispatch/combine check (TASK-02).
    const dispatch_mod = b.createModule(.{
        .root_source_file = b.path("src/dispatch.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    dispatch_mod.addIncludePath(b.path("include"));
    dispatch_mod.addCSourceFiles(.{ .files = &c_sources, .flags = &c_flags });
    dispatch_mod.addAnonymousImport("moe_tiny.tfref", .{ .root_source_file = b.path("tests/golden/moe_tiny.tfref") });
    if (target.result.os.tag == .windows) dispatch_mod.linkSystemLibrary("ws2_32", .{});
    // RDMA transport (TASK-07): opt in, since it needs libibverbs (Linux).
    const rdma = b.option(bool, "rdma", "Build dispatch with the RDMA transport (needs libibverbs)") orelse false;
    const dispatch_options = b.addOptions();
    dispatch_options.addOption(bool, "rdma", rdma);
    dispatch_mod.addOptions("build_options", dispatch_options);
    if (rdma) {
        dispatch_mod.addCSourceFile(.{ .file = b.path("csrc/tf_rdma.c"), .flags = &c_flags });
        dispatch_mod.linkSystemLibrary("ibverbs", .{});
    }
    const dispatch = b.addExecutable(.{ .name = "dispatch", .root_module = dispatch_mod });
    b.installArtifact(dispatch);
    const run_dispatch = b.addRunArtifact(dispatch);
    run_dispatch.addPassthruArgs();
    b.step("dispatch", "Run the dispatch/combine check (args after --)").dependOn(&run_dispatch.step);

    // Swarm node tracker (TASK-09), Linux only like the engine's other services.
    if (target.result.os.tag == .linux) {
        const tracker_mod = b.createModule(.{
            .root_source_file = b.path("src/tracker.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        const tracker = b.addExecutable(.{ .name = "tracker", .root_module = tracker_mod });
        b.installArtifact(tracker);
    }

    // Process start to first kernel call (TASK-01).
    const startup_mod = b.createModule(.{ .target = target, .optimize = .ReleaseFast, .link_libc = true });
    startup_mod.addCSourceFile(.{ .file = b.path("tools/bench/startup.c"), .flags = &c_flags });
    const startup = b.addExecutable(.{ .name = "startup", .root_module = startup_mod });
    const run_startup = b.addRunArtifact(startup);
    run_startup.addArtifactArg(exe);
    b.step("startup", "Time process start to first kernel (median of 20)").dependOn(&run_startup.step);

    const uring = b.option([]const u8, "uring", "liburing install prefix, if not in system paths");
    const cuda = b.option([]const u8, "cuda", "CUDA toolkit root (default /usr/local/cuda, or CUDA_PATH on Windows)") orelse
        if (target.result.os.tag == .windows) (b.graph.environ_map.get("CUDA_PATH") orelse "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1") else "/usr/local/cuda";
    addIo(b, target, optimize, uring, rdma, cuda);
    addGate(b, target, optimize, uring, cuda);
}

/// Links liburing, from `prefix` if given, else from the system paths.
/// Zig keeps the configure phase's results, so it runs again only when git's commit, branch, tags or index change.
fn dependOnGit(b: *std.Build) void {
    var code: u8 = 0;
    const dir = std.mem.trim(u8, b.runAllowFail(&.{ "git", "rev-parse", "--git-dir" }, &code, .ignore) catch return, " \r\n");
    const ref = std.mem.trim(u8, b.runAllowFail(&.{ "git", "symbolic-ref", "-q", "HEAD" }, &code, .ignore) catch "", " \r\n");
    // A missing file cannot be tracked, and packed-refs or a loose branch file may not exist.
    for ([_][]const u8{ "HEAD", "packed-refs", "index", "refs/tags", ref }) |sub| {
        if (sub.len == 0) {
            continue;
        }
        const p = b.pathJoin(&.{ dir, sub });
        std.Io.Dir.cwd().access(b.graph.io, p, .{}) catch continue;
        const lazy: std.Build.LazyPath = if (std.fs.path.isAbsolute(p)) .{ .cwd_relative = p } else b.path(p);
        if (std.mem.eql(u8, sub, "refs/tags")) {
            b.dependOnDirectoryContents(lazy);
        } else if (std.mem.eql(u8, sub, "index")) {
            b.dependOnFileMetadata(lazy);
        } else {
            b.dependOnFileContents(lazy);
        }
    }
}

fn linkUring(b: *std.Build, mod: *std.Build.Module, prefix: ?[]const u8) void {
    if (prefix) |p| {
        mod.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ p, "include" }) });
        const lib = b.pathJoin(&.{ p, "lib" });
        mod.addLibraryPath(.{ .cwd_relative = lib });
        mod.addRPath(.{ .cwd_relative = lib });
    }
    mod.linkSystemLibrary("uring", .{});
}

/// Links the CUDA driver API: the toolkit's stub on Linux, the driver loading at run time. On
/// Windows, an import library for nvcuda.dll made from a .def, since cuda.lib wants MSVC's runtime.
fn linkCuda(b: *std.Build, mod: *std.Build.Module, cuda: []const u8, on_windows: bool) void {
    if (on_windows)
    {
        const dlltool = b.addSystemCommand(&.{ b.graph.zig_exe, "dlltool", "-m", "i386:x86-64", "-d" });
        dlltool.addFileArg(b.path("csrc/cuda/nvcuda.def"));
        dlltool.addArg("-l");
        mod.addObjectFile(dlltool.addOutputFileArg("libnvcuda.a"));
        return;
    }
    mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ cuda, "lib64", "stubs" }) });
    mod.linkSystemLibrary("cuda", .{});
}

/// The model reader and the shared C sources: io_uring on Linux, overlapped ReadFile on Windows (TASK-40).
fn addReader(b: *std.Build, target: std.Build.ResolvedTarget, mod: *std.Build.Module, uring: ?[]const u8) void {
    if (target.result.os.tag == .windows)
    {
        mod.addCSourceFiles(.{ .files = &(c_sources ++ [_][]const u8{"csrc/io/win_reader.c"}), .flags = &c_flags });
        return;
    }
    mod.addCSourceFiles(.{ .files = &(c_sources ++ [_][]const u8{"csrc/io/uring_reader.c"}), .flags = &c_flags });
    linkUring(b, mod, uring);
}

/// io_uring expert reader (TASK-03): its unit test and bench need liburing,
/// so they live in their own step, like the gate.
fn addIo(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, uring: ?[]const u8, rdma: bool, cuda: []const u8) void {
    const io_test = b.step("io-test", "Run the io_uring reader unit test (needs liburing)");
    const io_bench = b.step("io-bench", "Build tools/bench/uring_bench (needs liburing)");
    const programs = [_]struct { name: []const u8, src: []const u8, step: *std.Build.Step }{
        .{ .name = "reader_test", .src = "tests/reader_test.c", .step = io_test },
        .{ .name = "uring_bench", .src = "tools/bench/uring_bench.c", .step = io_bench },
    };
    for (programs) |p| {
        const mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
        mod.addIncludePath(b.path("include"));
        mod.addCSourceFiles(.{ .files = &.{ "csrc/io/uring_reader.c", p.src }, .flags = &c_flags });
        linkUring(b, mod, uring);
        const exe = b.addExecutable(.{ .name = p.name, .root_module = mod });
        const install = b.addInstallArtifact(exe, .{});
        if (p.step == io_test) {
            p.step.dependOn(&b.addRunArtifact(exe).step);
        } else {
            p.step.dependOn(&install.step);
        }
    }

    // Expert loader tool (TASK-08): GGUF / safetensors through the reader.
    const tfload_mod = b.createModule(.{
        .root_source_file = b.path("src/tfload.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    tfload_mod.addIncludePath(b.path("include"));
    addReader(b, target, tfload_mod, uring);
    const tfload = b.addExecutable(.{ .name = "tfload", .root_module = tfload_mod });
    b.step("tfload", "Build the expert loader tool (needs liburing)").dependOn(&b.addInstallArtifact(tfload, .{}).step);

    // Tokenizer and chat template check tool (TASK-30, TASK-38); libc for the local date.
    const tftok_mod = b.createModule(.{
        .root_source_file = b.path("src/tftok.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const tftok = b.addExecutable(.{ .name = "tftok", .root_module = tftok_mod });
    b.step("tftok", "Build the tokenizer check tool").dependOn(&b.addInstallArtifact(tftok, .{}).step);

    // OLMoE forward pass (TASK-10): loads through the same reader.
    const olmoe_mod = b.createModule(.{
        .root_source_file = b.path("src/olmoe_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    olmoe_mod.addIncludePath(b.path("include"));
    addReader(b, target, olmoe_mod, uring);
    if (target.result.os.tag == .windows)
    {
        olmoe_mod.linkSystemLibrary("ws2_32", .{});
    }
    // The server's built-in chat page (TASK-30).
    olmoe_mod.addAnonymousImport("live.html", .{ .root_source_file = b.path("web/live.html") });
    // The operator dashboard's page (TASK-25).
    olmoe_mod.addAnonymousImport("dashboard.html", .{ .root_source_file = b.path("web/dashboard.html") });
    olmoe_mod.addAnonymousImport("dashboard.js", .{ .root_source_file = b.path("web/dashboard.js") });
    olmoe_mod.addAnonymousImport("dashboard.css", .{ .root_source_file = b.path("web/dashboard.css") });
    olmoe_mod.addAnonymousImport("chat.js", .{ .root_source_file = b.path("web/chat.js") });
    olmoe_mod.addAnonymousImport("search.js", .{ .root_source_file = b.path("web/search.js") });
    olmoe_mod.addAnonymousImport("filework.js", .{ .root_source_file = b.path("web/filework.js") });
    // The chat page's code sandbox (TASK-75): Python, and the interpreter that runs it.
    olmoe_mod.addAnonymousImport("python.pack", .{ .root_source_file = b.path("csrc/python/python.pack") });
    olmoe_mod.addCSourceFiles(.{ .files = &wasm3_sources, .flags = &wasm3_flags });
    // A node's own read-only view of the cluster.
    olmoe_mod.addAnonymousImport("node.html", .{ .root_source_file = b.path("web/node.html") });
    olmoe_mod.addAnonymousImport("node.js", .{ .root_source_file = b.path("web/node.js") });
    // The first-run setup page (TASK-44).
    olmoe_mod.addAnonymousImport("setup.html", .{ .root_source_file = b.path("web/setup.html") });
    olmoe_mod.addAnonymousImport("setup.js", .{ .root_source_file = b.path("web/setup.js") });
    const gpu = b.option(bool, "gpu", "Build tfswarm with CUDA matmuls (needs nvcc and the driver)") orelse false;
    const olmoe_options = b.addOptions();
    olmoe_options.addOption(bool, "rdma", rdma);
    olmoe_options.addOption(bool, "gpu", gpu);
    // The engine build, part of a saved prefix's fingerprint (TASK-28); git's, unless given.
    var git_code: u8 = 0;
    dependOnGit(b);
    const engine_build = b.option([]const u8, "engine-build", "Engine build name for saved prefixes (default: git describe)") orelse
        std.mem.trim(u8, b.runAllowFail(&.{ "git", "describe", "--tags", "--match", "v[0-9]*", "--always", "--dirty" }, &git_code, .ignore) catch "unknown", " \r\n");
    olmoe_options.addOption([]const u8, "engine_build", engine_build);
    olmoe_mod.addOptions("build_options", olmoe_options);
    if (rdma) {
        olmoe_mod.addCSourceFile(.{ .file = b.path("csrc/tf_rdma.c"), .flags = &c_flags });
        olmoe_mod.linkSystemLibrary("ibverbs", .{});
    }
    var fatbin_file: ?std.Build.LazyPath = null;
    const on_windows = target.result.os.tag == .windows;
    // Windows (TASK-40): nvcc's host compiler is MSVC's cl.exe, from this directory unless it is on PATH.
    const ccbin = b.option([]const u8, "ccbin", "Directory holding the cl.exe nvcc should use (Windows)");
    if (gpu) {
        // Kernels for Ampere (sm_86, such as the RTX 3060 Ti and 3070), the RTX 5070 Ti (sm_120),
        // and GB10 (sm_121), plus PTX for anything newer; loaded at run time through the driver API.
        const nvcc = b.addSystemCommand(&.{
            b.pathJoin(&.{ cuda, "bin", if (on_windows) "nvcc.exe" else "nvcc" }), "-fatbin",
            "-O3",                                 "-gencode",
            "arch=compute_86,code=sm_86",          "-gencode",
            "arch=compute_120,code=sm_120",        "-gencode",
            "arch=compute_121,code=sm_121",        "-gencode",
            "arch=compute_120,code=compute_120",   "-o",
        });
        const fatbin = nvcc.addOutputFileArg("kernels.fatbin");
        if (ccbin) |dir|
        {
            nvcc.addArgs(&.{ "-ccbin", dir });
        }
        fatbin_file = fatbin;
        nvcc.addFileArg(b.path("csrc/cuda/kernels.cu"));
        nvcc.addFileInput(b.path("csrc/cuda/blocks.cuh"));
        nvcc.addFileInput(b.path("csrc/cuda/parts.cuh"));
        nvcc.addFileInput(b.path("csrc/cuda/iq_tables.cuh"));
        olmoe_mod.addAnonymousImport("kernels.fatbin", .{ .root_source_file = fatbin });
        olmoe_mod.addCSourceFile(.{ .file = b.path("csrc/tf_gpu.c"), .flags = &c_flags });
        olmoe_mod.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ cuda, "include" }) });
        linkCuda(b, olmoe_mod, cuda, on_windows);
    }
    const olmoe = b.addExecutable(.{ .name = "tfswarm", .root_module = olmoe_mod });
    const olmoe_step = b.step("tfswarm", "Build the engine, tfswarm (needs liburing)");
    olmoe_step.dependOn(&b.addInstallArtifact(olmoe, .{}).step);
    // The Windows tray launcher (TASK-44), installed beside tfswarm.exe; no console window, no libc.
    if (on_windows)
    {
        const launcher_mod = b.createModule(.{
            .root_source_file = b.path("src/launcher.zig"),
            .target = target,
            .optimize = optimize,
        });
        launcher_mod.addWin32ResourceFile(.{ .file = b.path("res/windows/launcher.rc") });
        // The release it compares with GitHub's newest (TASK-45); git's latest v tag, unless given.
        const version = b.option([]const u8, "version", "Release version for the launcher's update check (default: git describe of the latest v tag)") orelse
            std.mem.trimStart(u8, std.mem.trim(u8, b.runAllowFail(&.{ "git", "describe", "--tags", "--match", "v[0-9]*" }, &git_code, .ignore) catch "0.0.0", " \r\n"), "v");
        const launcher_options = b.addOptions();
        launcher_options.addOption([]const u8, "version", version);
        launcher_mod.addOptions("build_options", launcher_options);
        const launcher = b.addExecutable(.{ .name = "tfswarm-operator", .root_module = launcher_mod });
        launcher.subsystem = .windows;
        olmoe_step.dependOn(&b.addInstallArtifact(launcher, .{}).step);
    }

    // Attention kernel benchmark (TASK-12), with the same kernels.
    if (gpu) {
        const bench_mod = b.createModule(.{
            .root_source_file = b.path("src/attbench.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        bench_mod.addIncludePath(b.path("include"));
        bench_mod.addAnonymousImport("kernels.fatbin", .{ .root_source_file = fatbin_file.? });
        bench_mod.addCSourceFile(.{ .file = b.path("csrc/tf_gpu.c"), .flags = &c_flags });
        bench_mod.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ cuda, "include" }) });
        linkCuda(b, bench_mod, cuda, on_windows);
        const bench = b.addExecutable(.{ .name = "attbench", .root_module = bench_mod });
        b.step("attbench", "Build the attention kernel benchmark (needs -Dgpu=true)").dependOn(&b.addInstallArtifact(bench, .{}).step);

        // Part tests on the GPU (TASK-47): each part on the CPU and twice on the GPU, against transformers.
        const parts_mod = b.createModule(.{
            .root_source_file = b.path("src/parts_gpu.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        parts_mod.addIncludePath(b.path("include"));
        parts_mod.addCSourceFiles(.{ .files = &c_sources, .flags = &c_flags });
        parts_mod.addAnonymousImport("kernels.fatbin", .{ .root_source_file = fatbin_file.? });
        parts_mod.addCSourceFile(.{ .file = b.path("csrc/tf_gpu.c"), .flags = &c_flags });
        parts_mod.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ cuda, "include" }) });
        linkCuda(b, parts_mod, cuda, on_windows);
        for ([_][]const u8{ "olmoe_conv", "qwen2_moe_conv", "qwen3_moe_conv", "mixtral_conv", "deepseek_v3_conv", "gpt_oss_conv", "qwen3_5_moe_conv", "qwen4_exp_conv", "glm5_next_conv", "qwen3_moe_gpu", "qwen3_5_moe_gpu", "qwen4_exp_gpu", "qwen3_next_gpu", "dots1_conv", "glm4_moe_conv", "glm4_moe_47_conv", "qwen3_next_conv", "minimax_m2_conv", "hunyuan_v1_moe_conv", "ernie4_5_moe_conv", "mistral4_conv", "bailing_moe_v2_conv", "granitemoe_conv", "dbrx_conv", "phimoe_conv", "grok-1_conv", "grok-2_conv", "arctic_conv", "deepseek_v2_conv", "deepseek_v32_conv", "nemotron_h_moe_conv", "nemotron_h_puzzle_conv", "granitemoehybrid_conv", "llama4_conv", "llama4_gpu", "glm5_next_gpu", "jamba_conv", "longcat_flash_conv", "longcat_flash_ngram_conv", "minimax_m1_conv" }) |stem|
        {
            for ([_][]const u8{ ".gguf", ".parts.tfref" }) |ext|
            {
                const name = b.fmt("{s}{s}", .{ stem, ext });
                parts_mod.addAnonymousImport(name, .{ .root_source_file = b.path(b.fmt("tests/golden/{s}", .{name})) });
            }
        }
        // Only this test: the files it imports have tests of their own that embed other fixtures.
        const parts_test = b.addTest(.{ .root_module = parts_mod, .filters = &.{"every part runs on the GPU"} });
        b.step("parts-gpu", "Run the part tests on the GPU (needs -Dgpu=true)").dependOn(&b.addRunArtifact(parts_test).step);
    }
}

/// Toolchain gate (TASK-01): links liburing and the CUDA runtime, so it is a
/// separate step that only machines with both installed need to build.
fn addGate(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, uring: ?[]const u8, cuda: []const u8) void {
    const gate = b.createModule(.{
        .root_source_file = b.path("src/gate.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    gate.addIncludePath(b.path("include"));
    gate.addCSourceFiles(.{ .files = &(c_sources ++ [_][]const u8{ "csrc/tf_uring.c", "csrc/tf_cuda.c" }), .flags = &c_flags });

    gate.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ cuda, "include" }) });
    const cuda_lib = b.pathJoin(&.{ cuda, "lib64" });
    gate.addLibraryPath(.{ .cwd_relative = cuda_lib });
    gate.addRPath(.{ .cwd_relative = cuda_lib });
    gate.linkSystemLibrary("cudart", .{});

    linkUring(b, gate, uring);

    const exe = b.addExecutable(.{ .name = "gate", .root_module = gate });
    const install = b.addInstallArtifact(exe, .{});
    const run = b.addRunArtifact(exe);
    run.step.dependOn(&install.step);
    b.step("gate", "Build and run the toolchain gate (needs liburing and CUDA)").dependOn(&run.step);
}
