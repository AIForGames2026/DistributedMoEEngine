//! The operator's Model Search (TASK-79): finds models on Hugging Face, says which ones this
//! engine can run, and downloads them into the models folder. A model is judged twice: from the
//! architecture Hugging Face lists, and, once picked, by the engine itself opening the
//! file's real header in a process of its own (`tfswarm hub-check`).
const std = @import("std");
const fetch = @import("fetch.zig");
const families = @import("families.zig");
const hf_model = @import("hf_model.zig");
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const olmoe = @import("olmoe.zig");
const tokenizer = @import("tokenizer.zig");
const vision = @import("vision.zig");
const chat = @import("chat.zig");
const share = @import("share.zig");
const mf = @import("model_file.zig");
const proc = @import("proc.zig");
const plat = @import("plat.zig");

const Value = std.json.Value;
const gpa = std.heap.smp_allocator;

pub const Reply = struct { status: u16 = 200, body: []const u8 };

fn fail(a: std.mem.Allocator, status: u16, comptime fmt: []const u8, args: anytype) !Reply
{
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"error\":");
    try proc.jsonString(a, &out, try std.fmt.allocPrint(a, fmt, args));
    try out.append(a, '}');
    return .{ .status = status, .body = out.items };
}

fn hubError(a: std.mem.Allocator, err: anyerror) !Reply
{
    return switch (err)
    {
        error.NotAuthorized => fail(a, 502, "Hugging Face refused this: the model does not exist, or is private or gated. If it is gated, put a token that has access in hf.token beside the settings.", .{}),
        error.NotFound => fail(a, 502, "Hugging Face has no such model.", .{}),
        error.RateLimited => fail(a, 502, "Hugging Face is limiting requests; wait a minute and try again.", .{}),
        else => fail(a, 502, "Could not reach Hugging Face ({t}).", .{err}),
    };
}

fn field(v: Value, name: []const u8) ?Value
{
    return if (v == .object) v.object.get(name) else null;
}

fn text(v: ?Value) ?[]const u8
{
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn number(v: ?Value) u64
{
    const x = v orelse return 0;
    return if (x == .integer and x.integer > 0) @intCast(x.integer) else 0;
}

fn gatedOf(v: ?Value) bool
{
    const x = v orelse return false;
    return switch (x)
    {
        .bool => |b| b,
        .string => true,
        else => false,
    };
}

fn putText(a: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, s: []const u8) !void
{
    try out.print(a, "\"{s}\":", .{key});
    try proc.jsonString(a, out, s);
}

/// Percent-encodes a query value.
fn encode(a: std.mem.Allocator, s: []const u8) ![]const u8
{
    var out: std.ArrayList(u8) = .empty;
    for (s) |ch|
    {
        if (std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.')
        {
            try out.append(a, ch);
        }
        else
        {
            try out.print(a, "%{X:0>2}", .{ch});
        }
    }
    return out.items;
}

/// What the engine makes of a model from what Hugging Face lists about it.
const Verdict = struct {
    runs: bool,
    why: []const u8 = "",
};

/// llama.cpp has kept a layer's experts in one tensor since this day; the engine reads only those files.
const experts_merged = "2024-04-03";

fn judgeGguf(a: std.mem.Allocator, info: Value, updated: []const u8) !Verdict
{
    const name = text(field(info, "architecture")) orelse return .{ .runs = false, .why = "Hugging Face lists no architecture for it" };
    for (&families.all) |*f|
    {
        if (!std.mem.eql(u8, f.gguf, name))
        {
            continue;
        }
        if (updated.len > 0 and std.mem.lessThan(u8, updated, experts_merged))
        {
            return .{ .runs = false, .why = "Its file is from before April 2024, in an expert layout the engine does not read" };
        }
        const template: []const u8 = text(field(info, "chat_template")) orelse "";
        if (template.len == 0)
        {
            return .{ .runs = false, .why = "It has no chat template" };
        }
        return .{ .runs = true };
    }
    return .{ .runs = false, .why = try std.fmt.allocPrint(a, "The {s} architecture is not supported", .{name}) };
}

fn judgeFolder(a: std.mem.Allocator, config: ?Value) !Verdict
{
    const model_type = text(field(config orelse .null, "model_type")) orelse return .{ .runs = false, .why = "Hugging Face lists no model type for it" };
    if (!hf_model.runsType(model_type))
    {
        return .{ .runs = false, .why = try std.fmt.allocPrint(a, "{s} is not supported from safetensors", .{model_type}) };
    }
    const q = field(config orelse .null, "quantization_config") orelse .null;
    if (q == .object)
    {
        const method = text(field(q, "quant_method")) orelse "";
        if (!hf_model.readsQuant(method, text(field(q, "quant_algo")) orelse ""))
        {
            return .{ .runs = false, .why = try std.fmt.allocPrint(a, "{s} quantization is not supported", .{method}) };
        }
    }
    return .{ .runs = true };
}

/// The first GGUF in a repository that holds a model's header.
fn firstGguf(siblings: ?Value) ?[]const u8
{
    const list = siblings orelse return null;
    if (list != .array)
    {
        return null;
    }
    for (list.array.items) |s|
    {
        const name = text(field(s, "rfilename")) orelse continue;
        if (modelGguf(name) and fetch.validRepoFile(name))
        {
            return name;
        }
    }
    return null;
}

/// True for a GGUF that is a model, or the first part of one, and not a helper file.
fn modelGguf(name: []const u8) bool
{
    if (!std.mem.endsWith(u8, name, ".gguf") or mf.laterSplitPart(name))
    {
        return false;
    }
    const base = std.fs.path.basename(name);
    for ([_][]const u8{ "mmproj", "imatrix" }) |skip|
    {
        if (std.ascii.findIgnoreCase(base, skip) != null)
        {
            return false;
        }
    }
    return true;
}

const SearchRequest = struct {
    query: []const u8 = "",
    sort: []const u8 = "match",
    gguf: bool = true,
    safetensors: bool = false,
};

/// Models on Hugging Face matching a query, each with whether the engine runs its architecture.
pub fn search(a: std.mem.Allocator, body: []const u8, token: ?[]const u8) !Reply
{
    const req = std.json.parseFromSliceLeaky(SearchRequest, a, body, .{ .ignore_unknown_fields = true }) catch return fail(a, 400, "The search is malformed.", .{});
    const query = std.mem.trim(u8, req.query, " \t\r\n");
    if (query.len > 200)
    {
        return fail(a, 400, "The search is too long.", .{});
    }
    const sorts = [_][2][]const u8{ .{ "likes", "likes" }, .{ "downloads", "downloads" }, .{ "updated", "lastModified" } };
    var sort: []const u8 = "trendingScore";
    for (sorts) |s|
    {
        if (std.mem.eql(u8, req.sort, s[0]))
        {
            sort = s[1];
        }
    }
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"models\":[");
    var n: usize = 0;
    if (req.gguf)
    {
        listInto(a, &out, &n, query, sort, true, token) catch |err| return hubError(a, err);
    }
    if (req.safetensors)
    {
        listInto(a, &out, &n, query, sort, false, token) catch |err| return hubError(a, err);
    }
    try out.appendSlice(a, "]}");
    return .{ .body = out.items };
}

fn listInto(a: std.mem.Allocator, out: *std.ArrayList(u8), n: *usize, query: []const u8, sort: []const u8, is_gguf: bool, token: ?[]const u8) !void
{
    var url: std.ArrayList(u8) = .empty;
    try url.print(a, "https://huggingface.co/api/models?filter={s}&sort={s}&limit={d}&expand=downloads&expand=likes&expand=lastModified&expand=gated&expand=siblings&expand={s}", .{
        if (is_gguf) "gguf" else "safetensors", sort, if (is_gguf) @as(u32, 1000) else 300, if (is_gguf) "gguf" else "config&expand=safetensors",
    });
    if (query.len > 0)
    {
        try url.print(a, "&search={s}", .{try encode(a, query)});
    }
    const list = std.json.parseFromSliceLeaky(Value, a, try fetch.getAll(a, url.items, token, 96 << 20), .{}) catch return error.BadAnswer;
    if (list != .array)
    {
        return error.BadAnswer;
    }
    for (list.array.items) |m|
    {
        const id = text(field(m, "id")) orelse continue;
        if (!fetch.validRepo(id))
        {
            continue;
        }
        const info: Value = field(m, if (is_gguf) "gguf" else "safetensors") orelse .null;
        const arch = if (is_gguf) text(field(info, "architecture")) else text(field(field(m, "config") orelse .null, "model_type"));
        const v = if (is_gguf) try judgeGguf(a, info, text(field(m, "lastModified")) orelse "") else try judgeFolder(a, field(m, "config"));
        try out.appendSlice(a, if (n.* == 0) "{" else ",{");
        n.* += 1;
        try putText(a, out, "id", id);
        try out.print(a, ",\"format\":\"{s}\",\"downloads\":{d},\"likes\":{d},\"params\":{d},\"gated\":{},\"runs\":{},", .{
            if (is_gguf) "gguf" else "safetensors", number(field(m, "downloads")), number(field(m, "likes")), number(field(info, "total")), gatedOf(field(m, "gated")), v.runs,
        });
        try putText(a, out, "updated", text(field(m, "lastModified")) orelse "");
        try out.append(a, ',');
        try putText(a, out, "arch", arch orelse "");
        try out.append(a, ',');
        try putText(a, out, "why", v.why);
        try out.append(a, ',');
        try putText(a, out, "file", if (is_gguf and v.runs) firstGguf(field(m, "siblings")) orelse "" else "");
        try out.append(a, '}');
    }
}

const ProbeItem = struct { id: []const u8, file: []const u8, arch: []const u8 };

const max_probes = 24;

/// Whether each listed GGUF has experts, from the start of its file. An architecture's
/// name does not say: "llama" is both Mixtral and dense Llama.
pub fn probe(a: std.mem.Allocator, body: []const u8, token: ?[]const u8) !Reply
{
    const Request = struct { models: []const ProbeItem };
    const req = std.json.parseFromSliceLeaky(Request, a, body, .{ .ignore_unknown_fields = true }) catch return fail(a, 400, "The request is malformed.", .{});
    if (req.models.len > max_probes)
    {
        return fail(a, 400, "Ask about at most {d} models at a time.", .{max_probes});
    }
    var work: ProbeWork = .{ .items = req.models, .token = token };
    var threads: [8]?std.Thread = @splat(null);
    for (&threads) |*t|
    {
        t.* = std.Thread.spawn(.{}, ProbeWork.run, .{&work}) catch null;
    }
    work.run();
    for (threads) |t|
    {
        if (t) |th|
        {
            th.join();
        }
    }
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"models\":[");
    for (req.models, 0..) |m, i|
    {
        try out.appendSlice(a, if (i == 0) "{" else ",{");
        try putText(a, &out, "id", m.id);
        const moe: []const u8 = switch (work.moe[i])
        {
            .yes => "true",
            .no => "false",
            .unknown => "null",
        };
        try out.print(a, ",\"moe\":{s}}}", .{moe});
    }
    try out.appendSlice(a, "]}");
    return .{ .body = out.items };
}

const Moe = enum { unknown, yes, no };

const ProbeWork = struct {
    items: []const ProbeItem,
    token: ?[]const u8,
    next: std.atomic.Value(usize) = .init(0),
    moe: [max_probes]Moe = @splat(.unknown),

    fn run(self: *ProbeWork) void
    {
        while (true)
        {
            const i = self.next.fetchAdd(1, .monotonic);
            if (i >= self.items.len)
            {
                return;
            }
            self.moe[i] = probeOne(self.items[i], self.token);
        }
    }
};

const probe_bytes = 64 << 10;

fn probeOne(m: ProbeItem, token: ?[]const u8) Moe
{
    if (!fetch.validRepo(m.id) or !fetch.validRepoFile(m.file))
    {
        return .unknown;
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const url = std.fmt.allocPrint(a, "https://huggingface.co/{s}/resolve/main/{s}", .{ m.id, m.file }) catch return .unknown;
    var buf: Buffer = .{ .a = a };
    _ = fetch.get(a, url, .{ .offset = 0, .len = probe_bytes }, token, buf.sink()) catch return .unknown;
    return hasExperts(buf.out.items, m.arch);
}

/// Looks for ARCH.expert_count in a GGUF's first bytes, whose model keys come before its tokenizer.
fn hasExperts(head: []const u8, arch: []const u8) Moe
{
    var kb: [128]u8 = undefined;
    const key = std.fmt.bufPrint(&kb, "{s}.expert_count", .{arch}) catch return .unknown;
    if (!std.mem.startsWith(u8, head, "GGUF"))
    {
        return .unknown;
    }
    const at = std.mem.indexOf(u8, head, key) orelse
    {
        // Only a head that reached the tokenizer has shown every model key.
        return if (std.mem.indexOf(u8, head, "tokenizer.ggml.") != null) .no else .unknown;
    };
    const rest = head[at + key.len ..];
    if (rest.len < 8)
    {
        return .unknown;
    }
    return if (std.mem.readInt(u32, rest[4..8], .little) > 0) .yes else .no;
}

const Buffer = struct {
    a: std.mem.Allocator,
    out: std.ArrayList(u8) = .empty,

    fn sink(self: *Buffer) fetch.Sink
    {
        return .{ .ctx = self, .write = write };
    }

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
    {
        const self: *Buffer = @ptrCast(@alignCast(ctx));
        try self.out.appendSlice(self.a, bytes);
    }
};

/// The weight format a GGUF's name gives, such as Q4_K_M; empty if it gives none.
fn quantLabel(a: std.mem.Allocator, name: []const u8) ![]const u8
{
    const base = std.fs.path.basename(name);
    var stem = base[0 .. base.len - ".gguf".len];
    if (mf.splitCount(name) != null)
    {
        stem = stem[0 .. stem.len - "-00001-of-00002".len];
    }
    var found: []const u8 = "";
    var dynamic = false;
    var prev: []const u8 = "";
    var it = std.mem.tokenizeAny(u8, stem, "-.");
    while (it.next()) |p|
    {
        if (isQuant(p))
        {
            found = p;
            dynamic = std.ascii.eqlIgnoreCase(prev, "UD");
        }
        prev = p;
    }
    const upper = try std.ascii.allocUpperString(a, found);
    return if (dynamic) std.fmt.allocPrint(a, "UD-{s}", .{upper}) else upper;
}

fn isQuant(p: []const u8) bool
{
    for ([_][]const u8{ "BF16", "F16", "FP16", "F32", "F8_", "MXFP4", "NVFP4" }) |w|
    {
        if (std.ascii.startsWithIgnoreCase(p, w))
        {
            return true;
        }
    }
    for ([_][]const u8{ "IQ", "TQ", "Q" }) |w|
    {
        if (std.ascii.startsWithIgnoreCase(p, w) and p.len >= w.len + 2 and std.ascii.isDigit(p[w.len]) and p[w.len + 1] == '_')
        {
            return true;
        }
    }
    return false;
}

/// Formats the engine cannot read, as file names spell them.
fn quantRefused(label: []const u8) bool
{
    const q = if (std.mem.startsWith(u8, label, "UD-")) label[3..] else label;
    for ([_][]const u8{ "TQ", "F8_", "Q4_0_4", "Q4_0_8" }) |w|
    {
        if (std.mem.startsWith(u8, q, w))
        {
            return true;
        }
    }
    return std.mem.eql(u8, q, "Q1_0") or std.mem.eql(u8, q, "Q2_0");
}

fn fileNamed(files: []const fetch.RepoFile, name: []const u8) ?fetch.RepoFile
{
    for (files) |f|
    {
        if (std.mem.eql(u8, f.name, name))
        {
            return f;
        }
    }
    return null;
}

/// A GGUF's size over all its parts; null if one is missing.
fn ggufBytes(a: std.mem.Allocator, files: []const fetch.RepoFile, name: []const u8) !?u64
{
    const parts = mf.splitCount(name) orelse return (fileNamed(files, name) orelse return null).bytes;
    if (parts > mf.max_shards)
    {
        return null;
    }
    var sum: u64 = 0;
    for (1..parts + 1) |p|
    {
        sum += (fileNamed(files, try mf.splitPart(a, name, @intCast(p))) orelse return null).bytes;
    }
    return sum;
}

const ModelRequest = struct { repo: []const u8, commit: []const u8 = "", file: []const u8 = "" };

fn modelRequest(a: std.mem.Allocator, body: []const u8) ?ModelRequest
{
    const req = std.json.parseFromSliceLeaky(ModelRequest, a, body, .{ .ignore_unknown_fields = true }) catch return null;
    if (!fetch.validRepo(req.repo))
    {
        return null;
    }
    if (req.file.len > 0 and (!fetch.validRepoFile(req.file) or !modelGguf(req.file)))
    {
        return null;
    }
    return req;
}

/// One model's page: its counts, download options and README.
pub fn model(a: std.mem.Allocator, body: []const u8, token: ?[]const u8) !Reply
{
    const req = modelRequest(a, body) orelse return fail(a, 400, "The model is OWNER/NAME.", .{});
    const url = try std.fmt.allocPrint(a, "https://huggingface.co/api/models/{s}/revision/main?blobs=true", .{req.repo});
    const raw = fetch.getAll(a, url, token, 32 << 20) catch |err| return hubError(a, err);
    const info = fetch.parseRepoInfo(a, raw) catch |err| return hubError(a, err);
    const v = std.json.parseFromSliceLeaky(Value, a, raw, .{}) catch return hubError(a, error.BadAnswer);
    const g: Value = field(v, "gguf") orelse .null;
    const st: Value = field(v, "safetensors") orelse .null;
    const config = field(v, "config");
    const arch = text(field(g, "architecture")) orelse text(field(config orelse .null, "model_type")) orelse "";
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, '{');
    try putText(a, &out, "id", req.repo);
    try out.print(a, ",\"commit\":\"{s}\",\"gated\":{},\"token\":{},\"downloads\":{d},\"likes\":{d},\"params\":{d},\"context\":{d},", .{
        info.commit, info.gated, token != null, number(field(v, "downloads")), number(field(v, "likes")), @max(number(field(g, "total")), number(field(st, "total"))), number(field(g, "context_length")),
    });
    try putText(a, &out, "updated", text(field(v, "lastModified")) orelse "");
    try out.append(a, ',');
    try putText(a, &out, "arch", arch);
    try out.appendSlice(a, ",\"options\":[");
    var n: usize = 0;
    const gv = try judgeGguf(a, g, text(field(v, "lastModified")) orelse "");
    for (info.files) |f|
    {
        if (!modelGguf(f.name))
        {
            continue;
        }
        const bytes = try ggufBytes(a, info.files, f.name) orelse continue;
        const label = try quantLabel(a, f.name);
        var why = gv.why;
        if (gv.runs and quantRefused(label))
        {
            why = try std.fmt.allocPrint(a, "{s} weights are not supported", .{label});
        }
        else if (!fetch.validRepoFile(f.name) or !proc.validModelName(std.fs.path.basename(f.name)))
        {
            why = "Its file name has characters the models folder does not take";
        }
        try option(a, &out, &n, "gguf", f.name, label, bytes, why);
    }
    if (fileNamed(info.files, "config.json") != null and (fileNamed(info.files, "model.safetensors") != null or fileNamed(info.files, "model.safetensors.index.json") != null))
    {
        var bytes: u64 = 0;
        for (info.files) |f|
        {
            if (std.mem.startsWith(u8, f.name, "model") and std.mem.endsWith(u8, f.name, ".safetensors"))
            {
                bytes += f.bytes;
            }
        }
        const fv = try judgeFolder(a, config);
        const q = field(config orelse .null, "quantization_config") orelse .null;
        try option(a, &out, &n, "safetensors", "", try std.ascii.allocUpperString(a, text(field(q, "quant_method")) orelse ""), bytes, fv.why);
    }
    try out.appendSlice(a, "],");
    const readme = if (fileNamed(info.files, "README.md") != null) readmeOf(a, req.repo, info.commit, token) else "";
    try putText(a, &out, "readme", readme);
    try out.append(a, '}');
    return .{ .body = out.items };
}

fn option(a: std.mem.Allocator, out: *std.ArrayList(u8), n: *usize, format: []const u8, file: []const u8, label: []const u8, bytes: u64, why: []const u8) !void
{
    try out.appendSlice(a, if (n.* == 0) "{" else ",{");
    n.* += 1;
    try putText(a, out, "file", file);
    try out.append(a, ',');
    try putText(a, out, "label", label);
    try out.append(a, ',');
    try putText(a, out, "why", why);
    try out.print(a, ",\"format\":\"{s}\",\"bytes\":{d}}}", .{ format, bytes });
}

fn readmeOf(a: std.mem.Allocator, repo: []const u8, commit: []const u8, token: ?[]const u8) []const u8
{
    const url = fetch.resolveUrl(a, repo, commit, "README.md") catch return "";
    const bytes = fetch.getAll(a, url, token, 2 << 20) catch return "";
    return if (std.unicode.utf8ValidateSlice(bytes)) bytes else "";
}

const Cached = struct { key: []const u8, body: []const u8 };

var check_mutex: plat.Mutex = .{};
var check_count: u32 = 0;
var checked: [256]?Cached = @splat(null);
var checked_next: usize = 0;

const check_timeout_ns = 120 * std.time.ns_per_s;

/// Asks the engine, in a process of its own, whether it can run one file, from its header alone.
pub fn check(a: std.mem.Allocator, body: []const u8, engine: []const u8, log_dir: []const u8, token_path: ?[]const u8) !Reply
{
    const req = modelRequest(a, body) orelse return fail(a, 400, "The check is malformed.", .{});
    if (!fetch.validCommit(req.commit))
    {
        return fail(a, 400, "The check is malformed.", .{});
    }
    const key = try std.fmt.allocPrint(a, "{s}@{s}/{s}", .{ req.repo, req.commit, req.file });
    // One at a time: each reads a header of a few megabytes.
    check_mutex.acquire();
    defer check_mutex.release();
    for (checked) |c|
    {
        if (c) |hit|
        {
            if (std.mem.eql(u8, hit.key, key))
            {
                return .{ .body = try a.dupe(u8, hit.body) };
            }
        }
    }
    check_count += 1;
    const dir = try std.fmt.allocPrintSentinel(a, "{s}/hub-check-{d}", .{ log_dir, check_count }, 0);
    removeFolder(a, dir);
    plat.makeDir(dir);
    defer removeFolder(a, dir);
    const log = try std.fmt.allocPrint(a, "{s}/hub-check.log", .{log_dir});
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ engine, "hub-check", req.repo, req.commit, if (req.file.len > 0) req.file else "-", dir });
    if (token_path) |t|
    {
        try argv.append(a, t);
    }
    var child = try proc.Child.spawn(gpa, argv.items, log);
    defer child.deinit(gpa);
    const start = proc.monoNs();
    while (child.alive())
    {
        if (proc.monoNs() - start > check_timeout_ns)
        {
            child.stop(1000);
            return fail(a, 504, "Reading the file's header took too long.", .{});
        }
        proc.sleepMs(20);
    }
    const said = try proc.tail(a, log, 64 << 10);
    const at = std.mem.lastIndexOf(u8, said, check_mark) orelse
    {
        return .{ .body = "{\"ok\":false,\"reason\":\"The engine failed while reading this file's header\"}" };
    };
    const rest = said[at + check_mark.len ..];
    const line = rest[0 .. std.mem.indexOfAny(u8, rest, "\r\n") orelse rest.len];
    const answer = std.json.parseFromSliceLeaky(Value, a, line, .{}) catch return fail(a, 500, "The check's answer is malformed.", .{});
    if (text(field(answer, "network"))) |why|
    {
        return fail(a, 502, "Could not read the file's header from Hugging Face ({s}).", .{why});
    }
    const kept_key = try gpa.dupe(u8, key);
    errdefer gpa.free(kept_key);
    const kept_body = try gpa.dupe(u8, line);
    const slot = &checked[checked_next % checked.len];
    checked_next += 1;
    if (slot.*) |old|
    {
        gpa.free(old.key);
        gpa.free(old.body);
    }
    slot.* = .{ .key = kept_key, .body = kept_body };
    return .{ .body = line };
}

/// Deletes a folder this file made, and the plain files in it.
fn removeFolder(a: std.mem.Allocator, dir: [:0]const u8) void
{
    if (!mf.isDir(dir))
    {
        return;
    }
    const names = proc.fileNames(a, dir) catch return;
    for (names) |n|
    {
        plat.deleteFile(std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, n }, 0) catch return);
    }
    plat.deleteDir(dir);
}

const check_mark = "hub-check: ";

/// `tfswarm hub-check REPO COMMIT FILE|- DIR [TOKEN_FILE]`: fetches a model's headers into DIR,
/// opens them as a load would, and prints what came of it as JSON.
pub fn checkMain(args: []const []const u8) !void
{
    if (args.len < 4)
    {
        std.debug.print("usage: tfswarm hub-check REPO COMMIT FILE|- DIR [TOKEN_FILE]\n", .{});
        std.process.exit(2);
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var token: ?[]const u8 = null;
    if (args.len > 4)
    {
        if (proc.readSmall(a, args[4])) |t|
        {
            token = std.mem.trim(u8, t, " \r\n\t");
        }
    }
    const file = if (std.mem.eql(u8, args[2], "-")) "" else args[2];
    var out: std.ArrayList(u8) = .empty;
    if (fetchHeads(a, args[0], args[1], file, args[3], token)) |name|
    {
        try inspect(a, &out, args[3], name);
    }
    else |err| switch (@as(anyerror, err))
    {
        error.BadMagic, error.BadVersion, error.BadValueType, error.BadTensor, error.BadHeader => try refuse(a, &out, "Its header is damaged, or is not a model's"),
        error.UnsupportedType => try refuse(a, &out, "It has weights in a format the engine does not read"),
        else => try out.print(a, "{{\"network\":\"{t}\"}}", .{err}),
    }
    std.debug.print("{s}{s}\n", .{ check_mark, out.items });
}

fn refuse(a: std.mem.Allocator, out: *std.ArrayList(u8), why: []const u8) !void
{
    try out.appendSlice(a, "{\"ok\":false,");
    try putText(a, out, "reason", why);
    try out.append(a, '}');
}

/// Writes each file's header into a sparse copy in `dir`; the model's name there, empty for `dir` itself.
fn fetchHeads(a: std.mem.Allocator, repo: []const u8, commit: []const u8, file: []const u8, dir: []const u8, token: ?[]const u8) ![]const u8
{
    const info = try fetch.repoInfo(a, repo, commit, token);
    var client = try fetch.Client.init();
    defer client.deinit();
    if (file.len > 0)
    {
        const parts = mf.splitCount(file) orelse 1;
        for (1..parts + 1) |p|
        {
            const name = if (parts == 1) file else try mf.splitPart(a, file, @intCast(p));
            const f = fileNamed(info.files, name) orelse return error.MissingFile;
            const head = try ggufHead(a, &client, try fetch.resolveUrl(a, repo, commit, name), f.bytes, token, if (p == 1) 4 << 20 else 1 << 20);
            try place(a, dir, std.fs.path.basename(name), f.bytes, head);
        }
        return std.fs.path.basename(file);
    }
    for (info.files) |f|
    {
        if (smallFile(f))
        {
            const bytes = try fetch.getAll(a, try fetch.resolveUrl(a, repo, commit, f.name), token, 64 << 20);
            try place(a, dir, f.name, bytes.len, bytes);
        }
    }
    for (try shards(a, repo, commit, info.files, token)) |name|
    {
        const f = fileNamed(info.files, name) orelse return error.MissingFile;
        const url = try fetch.resolveUrl(a, repo, commit, name);
        const first = try startOf(a, &client, url, @min(f.bytes, 8), token);
        if (first.len < 8)
        {
            return error.BadHeader;
        }
        const n = safetensors.headerBytes(first[0..8]);
        if (n > f.bytes or n > 64 << 20)
        {
            return error.BadHeader;
        }
        try place(a, dir, name, f.bytes, try startOf(a, &client, url, n, token));
    }
    return "";
}

/// A file's first `len` bytes.
fn startOf(a: std.mem.Allocator, client: *fetch.Client, url: []const u8, len: u64, token: ?[]const u8) ![]const u8
{
    if (len == 0)
    {
        return error.BadHeader;
    }
    var buf: Buffer = .{ .a = a };
    _ = try client.get(a, url, .{ .offset = 0, .len = len }, token, buf.sink());
    return buf.out.items;
}

/// A GGUF's bytes through its tensor table, reading more until it all fits.
fn ggufHead(a: std.mem.Allocator, client: *fetch.Client, url: []const u8, bytes: u64, token: ?[]const u8, first: u64) ![]const u8
{
    var want = first;
    while (true)
    {
        const n = @min(want, bytes);
        const head = try startOf(a, client, url, n, token);
        _ = gguf.parse(a, head, bytes) catch |err|
        {
            if (err == error.Truncated and n < bytes and n < 256 << 20)
            {
                want *= 4;
                continue;
            }
            return if (err == error.Truncated) error.BadHeader else err;
        };
        return head;
    }
}

fn place(a: std.mem.Allocator, dir: []const u8, name: []const u8, bytes: u64, head: []const u8) !void
{
    const f = try share.SparseFile.open(try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0), bytes);
    defer f.close();
    try f.writeAt(0, head);
}

/// Opens the model in `dir` the way a load does.
fn inspect(a: std.mem.Allocator, out: *std.ArrayList(u8), dir: []const u8, name: []const u8) !void
{
    const folder = name.len == 0;
    const path = if (folder) try a.dupeSentinel(u8, dir, 0) else try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
    const f = mf.File.open(path) catch return refuse(a, out, "Its files cannot be opened together");
    defer f.close();
    const st = mf.openModel(gpa, path, f, null) catch |err| return refuse(a, out, switch (@as(anyerror, err))
    {
        error.NotMoe => "It is not a mixture-of-experts model",
        error.UnsupportedModel => "Its model type or quantization is not supported from safetensors",
        error.UnsupportedType, error.UnsupportedFormat => "It has weights in a format the engine does not read",
        error.BadShape, error.MissingTensor => "Its expert weights are laid out in a way the engine does not read",
        error.BadSplit, error.SplitTensors => "It is split in a way the engine does not read",
        else => try std.fmt.allocPrint(a, "The engine cannot open it ({t})", .{err}),
    });
    const h = st.gguf_header orelse return refuse(a, out, "The engine cannot run this format");
    const cfg = olmoe.Config.fromGguf(h) catch |err| return refuse(a, out, switch (@as(anyerror, err))
    {
        error.NotOlmoe => try std.fmt.allocPrint(a, "The {s} architecture is not supported", .{h.getString("general.architecture") orelse "unnamed"}),
        error.MissingKey => "It lacks settings the engine needs, often because it is not a mixture-of-experts model",
        error.Unsupported => "It uses a variant of its architecture that the engine does not run",
        else => try std.fmt.allocPrint(a, "The engine cannot run it ({t})", .{err}),
    });
    if (cfg.experts == 0)
    {
        return refuse(a, out, "It is not a mixture-of-experts model");
    }
    const made: anyerror!tokenizer.Tokenizer = if (folder) hf_model.loadTokenizer(gpa, path) else tokenizer.Tokenizer.fromGguf(gpa, h);
    var tok = made catch |err| return refuse(a, out, switch (err)
    {
        error.UnsupportedTokenizer => "Its tokenizer is not supported",
        else => try std.fmt.allocPrint(a, "Its tokenizer cannot be read ({t})", .{err}),
    });
    const prompts = try chat.Chat.init(gpa, &tok);
    if (!prompts.usable())
    {
        return refuse(a, out, try std.fmt.allocPrint(a, "It cannot chat: {s}", .{prompts.refused}));
    }
    try out.appendSlice(a, "{\"ok\":true,");
    try putText(a, out, "family", cfg.name);
    try out.print(a, ",\"layers\":{d},\"experts\":{d},\"top_k\":{d}}}", .{ cfg.layers, cfg.experts, cfg.top_k });
}

/// Files of a checkpoint folder that are wanted whole, besides its weights.
fn smallFile(f: fetch.RepoFile) bool
{
    if (!fetch.validRepoFile(f.name) or std.mem.indexOfScalar(u8, f.name, '/') != null or f.bytes == 0 or f.bytes > 64 << 20)
    {
        return false;
    }
    for ([_][]const u8{ ".json", ".jinja", ".model", ".txt" }) |k|
    {
        if (std.mem.endsWith(u8, f.name, k))
        {
            return true;
        }
    }
    return false;
}

/// A checkpoint folder's weight files.
fn shards(a: std.mem.Allocator, repo: []const u8, commit: []const u8, files: []const fetch.RepoFile, token: ?[]const u8) ![]const []const u8
{
    var names: std.ArrayList([]const u8) = .empty;
    const index = "model.safetensors.index.json";
    if (fileNamed(files, index) == null)
    {
        try names.append(a, "model.safetensors");
        return names.items;
    }
    const v = std.json.parseFromSliceLeaky(Value, a, try fetch.getAll(a, try fetch.resolveUrl(a, repo, commit, index), token, 64 << 20), .{}) catch return error.BadHeader;
    const map = field(v, "weight_map") orelse return error.BadHeader;
    if (map != .object)
    {
        return error.BadHeader;
    }
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var it = map.object.iterator();
    while (it.next()) |e|
    {
        const name = text(e.value_ptr.*) orelse return error.BadHeader;
        if (!proc.validModelName(name))
        {
            return error.BadHeader;
        }
        if (!(try seen.getOrPut(a, name)).found_existing)
        {
            try names.append(a, name);
        }
    }
    return names.items;
}

const DownloadState = enum { downloading, checking, paused, done, failed };

const Item = struct {
    url: []const u8,
    /// Where it ends up, and where it is until every file is whole.
    path: [:0]const u8,
    part: [:0]const u8,
    bytes: u64,
    hash: share.Hash,
};

const Download = struct {
    arena: std.heap.ArenaAllocator,
    id: u32,
    repo: []const u8 = "",
    name: []const u8 = "",
    label: []const u8 = "",
    /// The checkpoint folder it makes, if it makes one.
    folder: ?[:0]const u8 = null,
    items: []Item = &.{},
    total: u64 = 0,
    token: ?[]const u8 = null,
    done: std.atomic.Value(u64) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    /// This and what follows are guarded by `mutex`.
    state: DownloadState = .downloading,
    busy: bool = true,
    /// Canceled: its thread removes it when it ends.
    drop: bool = false,
    why: []const u8 = "",
};

var mutex: plat.Mutex = .{};
var downloads: std.ArrayList(*Download) = .empty;
var next_id: u32 = 1;
const max_downloads = 4;

/// Every download, for the state the page polls.
pub fn writeJson(a: std.mem.Allocator, out: *std.ArrayList(u8)) !void
{
    mutex.acquire();
    defer mutex.release();
    try out.append(a, '[');
    var n: usize = 0;
    for (downloads.items) |d|
    {
        if (d.drop)
        {
            continue;
        }
        try out.appendSlice(a, if (n == 0) "{" else ",{");
        n += 1;
        try putText(a, out, "repo", d.repo);
        try out.append(a, ',');
        try putText(a, out, "name", d.name);
        try out.append(a, ',');
        try putText(a, out, "label", d.label);
        try out.append(a, ',');
        try putText(a, out, "why", d.why);
        try out.print(a, ",\"id\":{d},\"state\":\"{t}\",\"total\":{d},\"done\":{d}}}", .{ d.id, d.state, d.total, d.done.load(.monotonic) });
    }
    try out.append(a, ']');
}

/// Starts downloading a model into the models folder.
pub fn download(a: std.mem.Allocator, body: []const u8, models: []const u8, token: ?[]const u8) !Reply
{
    const req = modelRequest(a, body) orelse return fail(a, 400, "The download is malformed.", .{});
    if (!fetch.validCommit(req.commit))
    {
        return fail(a, 400, "The download is malformed.", .{});
    }
    if (models.len == 0)
    {
        return fail(a, 409, "Set the models folder in Settings first.", .{});
    }
    const name = std.fs.path.basename(if (req.file.len > 0) req.file else req.repo);
    if (!proc.validModelName(name))
    {
        return fail(a, 400, "The models folder cannot hold a file named {s}.", .{name});
    }
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, name }, 0);
    if (proc.hasShare(a, models, name))
    {
        return fail(a, 409, "This machine already holds a share of {s}.", .{name});
    }
    if (if (req.file.len > 0) mf.exists(path) else proc.isModelFolder(a, path))
    {
        return fail(a, 409, "{s} is already in the models folder.", .{name});
    }
    const info = fetch.repoInfo(a, req.repo, req.commit, token) catch |err| return hubError(a, err);
    const d = try gpa.create(Download);
    d.* = .{ .arena = .init(gpa), .id = 0 };
    var kept = false;
    defer
    {
        if (!kept)
        {
            d.arena.deinit();
            gpa.destroy(d);
        }
    }
    const da = d.arena.allocator();
    d.repo = try da.dupe(u8, req.repo);
    d.name = try da.dupe(u8, name);
    d.label = if (req.file.len > 0) try quantLabel(da, req.file) else "";
    d.token = token;
    var items: std.ArrayList(Item) = .empty;
    if (req.file.len > 0)
    {
        const parts = mf.splitCount(req.file) orelse 1;
        addVision(a, da, &items, info, req, models, token) catch |err|
        {
            std.debug.print("dashboard: {s} is downloading without its vision file ({t})\n", .{ name, err });
        };
        // The first part goes last, so nothing opens the model before all of it is there.
        var p: u32 = parts;
        while (p >= 1) : (p -= 1)
        {
            const file = if (parts == 1) req.file else try mf.splitPart(a, req.file, p);
            addItem(da, &items, info, req, file, models) catch |err| return fail(a, 502, "{s} cannot be downloaded ({t}).", .{ file, err });
        }
    }
    else
    {
        d.folder = try da.dupeSentinel(u8, path, 0);
        const files = shards(a, req.repo, req.commit, info.files, token) catch |err| return hubError(a, err);
        for (files) |file|
        {
            addItem(da, &items, info, req, file, path) catch |err| return fail(a, 502, "{s} cannot be downloaded ({t}).", .{ file, err });
        }
        // config.json goes last, which is what makes the folder a model.
        for ([_]bool{ false, true }) |config|
        {
            for (info.files) |f|
            {
                if (smallFile(f) and std.mem.eql(u8, f.name, "config.json") == config)
                {
                    addItem(da, &items, info, req, f.name, path) catch |err| return fail(a, 502, "{s} cannot be downloaded ({t}).", .{ f.name, err });
                }
            }
        }
    }
    d.items = items.items;
    var have: u64 = 0;
    for (d.items) |it|
    {
        d.total += it.bytes;
        have += @min(plat.regularFileBytes(it.part) orelse 0, it.bytes);
    }
    d.done.store(have, .monotonic);
    const room = proc.tiers(a, models).disk_free_mb << 20;
    if (d.total - have + (1 << 30) > room)
    {
        return fail(a, 409, "{s} needs {d:.1} GB, and the models folder's drive has {d:.1} GB free.", .{ name, @as(f64, @floatFromInt(d.total - have)) / 1e9, @as(f64, @floatFromInt(room)) / 1e9 });
    }
    mutex.acquire();
    defer mutex.release();
    var running: usize = 0;
    for (downloads.items) |o|
    {
        if (std.mem.eql(u8, o.name, d.name) and o.state != .done)
        {
            return fail(a, 409, "{s} is already in the downloads.", .{name});
        }
        running += @intFromBool(o.busy);
    }
    if (running >= max_downloads)
    {
        return fail(a, 409, "{d} downloads are already running.", .{max_downloads});
    }
    try downloads.ensureUnusedCapacity(gpa, 1);
    d.id = next_id;
    const t = std.Thread.spawn(.{}, downloadMain, .{d}) catch return fail(a, 500, "Could not start the download.", .{});
    t.detach();
    next_id += 1;
    downloads.appendAssumeCapacity(d);
    kept = true;
    return .{ .status = 202, .body = "{\"ok\":true}" };
}

fn addItem(a: std.mem.Allocator, items: *std.ArrayList(Item), info: fetch.RepoInfo, req: ModelRequest, file: []const u8, dir: []const u8) !void
{
    const f = fileNamed(info.files, file) orelse return error.MissingFile;
    return addItemAs(a, items, f, try fetch.resolveUrl(a, req.repo, req.commit, file), std.fs.path.basename(file), dir);
}

fn addItemAs(a: std.mem.Allocator, items: *std.ArrayList(Item), f: fetch.RepoFile, url: []const u8, base: []const u8, dir: []const u8) !void
{
    const hash: share.Hash = if (f.sha256) |h| .{ .sha256 = h } else if (f.git) |g| .{ .git = g } else return error.NoHash;
    if (!proc.validModelName(base))
    {
        return error.BadName;
    }
    // The part's name holds its hash, so a resumed download never continues another file's bytes.
    const tag = switch (hash)
    {
        .sha256 => |h| std.mem.readInt(u64, h[0..8], .big),
        .git => |h| std.mem.readInt(u64, h[0..8], .big),
    };
    try items.append(a, .{
        .url = url,
        .path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, base }, 0),
        .part = try std.fmt.allocPrintSentinel(a, "{s}/{s}.{x:0>16}.part", .{ dir, base, tag }, 0),
        .bytes = f.bytes,
        .hash = hash,
    });
}

/// Adds the file a model sees images with, if the repository has one the engine reads. It is named
/// for the repository, since they are nearly all called the same.
fn addVision(a: std.mem.Allocator, da: std.mem.Allocator, items: *std.ArrayList(Item), info: fetch.RepoInfo, req: ModelRequest, dir: []const u8, token: ?[]const u8) !void
{
    const found = visionFile(info.files) orelse return;
    const base = try std.fmt.allocPrint(a, "mmproj-{s}.gguf", .{std.fs.path.basename(req.repo)});
    if (mf.exists(try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, base }, 0)))
    {
        return;
    }
    const url = try fetch.resolveUrl(da, req.repo, req.commit, found.name);
    var client = try fetch.Client.init();
    defer client.deinit();
    const h = try gguf.parse(a, try ggufHead(a, &client, url, found.bytes, token, 1 << 20), found.bytes);
    if (vision.Encoder.supports(h))
    {
        try addItemAs(da, items, found, url, base, dir);
    }
}

/// A repository's vision file, half precision if there is a choice.
fn visionFile(files: []const fetch.RepoFile) ?fetch.RepoFile
{
    var best: ?fetch.RepoFile = null;
    for (files) |f|
    {
        const base = std.fs.path.basename(f.name);
        if (!std.mem.endsWith(u8, base, ".gguf") or std.ascii.findIgnoreCase(base, "mmproj") == null or !fetch.validRepoFile(f.name))
        {
            continue;
        }
        if (best == null or std.ascii.findIgnoreCase(base, "bf16") != null or (std.ascii.findIgnoreCase(base, "f16") != null and std.ascii.findIgnoreCase(best.?.name, "bf16") == null))
        {
            best = f;
        }
    }
    return best;
}

/// Pauses, resumes or cancels a download; canceling a finished one only clears it from the list.
pub fn control(a: std.mem.Allocator, body: []const u8) !Reply
{
    const Request = struct { id: u32, action: []const u8 };
    const req = std.json.parseFromSliceLeaky(Request, a, body, .{ .ignore_unknown_fields = true }) catch return fail(a, 400, "The request is malformed.", .{});
    mutex.acquire();
    defer mutex.release();
    const d = for (downloads.items) |d|
    {
        if (d.id == req.id and !d.drop)
        {
            break d;
        }
    }
    else return fail(a, 404, "No such download.", .{});
    if (std.mem.eql(u8, req.action, "pause"))
    {
        d.stop.store(true, .monotonic);
    }
    else if (std.mem.eql(u8, req.action, "resume"))
    {
        if (d.busy or d.state == .done)
        {
            return fail(a, 409, "It is still running, or is done.", .{});
        }
        d.stop.store(false, .monotonic);
        d.state = .downloading;
        d.why = "";
        d.busy = true;
        const t = std.Thread.spawn(.{}, downloadMain, .{d}) catch
        {
            d.busy = false;
            d.state = .failed;
            return fail(a, 500, "Could not start the download.", .{});
        };
        t.detach();
    }
    else if (std.mem.eql(u8, req.action, "cancel"))
    {
        d.stop.store(true, .monotonic);
        d.drop = true;
        if (!d.busy)
        {
            discard(d);
        }
    }
    else
    {
        return fail(a, 400, "The action is pause, resume or cancel.", .{});
    }
    return .{ .body = "{\"ok\":true}" };
}

/// Takes a download out of the list and, unless it finished, deletes its parts. Call with the lock held.
fn discard(d: *Download) void
{
    for (downloads.items, 0..) |o, i|
    {
        if (o == d)
        {
            _ = downloads.orderedRemove(i);
            break;
        }
    }
    if (d.state != .done)
    {
        for (d.items) |it|
        {
            if (mf.exists(it.part))
            {
                plat.deleteFile(it.part);
            }
        }
        if (d.folder) |f|
        {
            plat.deleteDir(f);
        }
    }
    d.arena.deinit();
    gpa.destroy(d);
}

fn downloadMain(d: *Download) void
{
    const result: anyerror!void = downloadAll(d);
    mutex.acquire();
    defer mutex.release();
    d.busy = false;
    if (result) |_|
    {
        d.state = .done;
        d.done.store(d.total, .monotonic);
        std.debug.print("dashboard: downloaded {s} from {s}\n", .{ d.name, d.repo });
    }
    else |err|
    {
        d.state = if (err == error.Stopped) .paused else .failed;
        d.why = switch (err)
        {
            error.Stopped => "",
            error.HashMismatch => "It does not match the hash Hugging Face publishes; resume to download it again",
            error.WriteFailed, error.CannotCreate, error.CannotSize, error.CannotMakeSparse => "Could not write to the models folder; is the drive full?",
            error.NotAuthorized => "Hugging Face refused it; the model is private or gated",
            error.CannotRename => "Could not move the finished file into place",
            else => "The connection to Hugging Face failed",
        };
        if (d.state == .failed)
        {
            std.debug.print("dashboard: downloading {s} failed: {t}\n", .{ d.name, err });
        }
    }
    if (d.drop)
    {
        discard(d);
    }
}

fn downloadAll(d: *Download) !void
{
    if (d.folder) |f|
    {
        plat.makeDir(f);
    }
    var client = try fetch.Client.init();
    defer client.deinit();
    var before: u64 = 0;
    for (d.items) |it|
    {
        try downloadOne(d, &client, it, before);
        before += it.bytes;
        d.done.store(before, .monotonic);
    }
    for (d.items) |it|
    {
        if (mf.exists(it.part) and !plat.renameFile(it.part, it.path))
        {
            return error.CannotRename;
        }
    }
}

/// Bytes of one file as they arrive: written, hashed and counted.
const Arriving = struct {
    d: *Download,
    file: share.SparseFile,
    hash: share.Sha256,
    at: u64,
    /// The bytes of the files before this one.
    before: u64,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
    {
        const self: *Arriving = @ptrCast(@alignCast(ctx));
        if (self.d.stop.load(.monotonic))
        {
            return error.Stopped;
        }
        try self.file.writeAt(self.at, bytes);
        self.hash.update(bytes);
        self.at += bytes.len;
        self.d.done.store(self.before + self.at, .monotonic);
    }
};

fn setState(d: *Download, s: DownloadState) void
{
    mutex.acquire();
    defer mutex.release();
    d.state = s;
}

fn downloadOne(d: *Download, client: *fetch.Client, it: Item, before: u64) !void
{
    // Already in place, from a run that stopped while moving files.
    if (!mf.exists(it.part) and plat.regularFileBytes(it.path) == it.bytes)
    {
        return;
    }
    var have = plat.regularFileBytes(it.part) orelse 0;
    if (have > it.bytes)
    {
        have = 0;
    }
    const f = try share.SparseFile.open(it.part, have);
    defer f.close();
    var in: Arriving = .{ .d = d, .file = f, .hash = share.Sha256.init(.{}), .at = 0, .before = before };
    if (have > 0)
    {
        setState(d, .checking);
        const buf = try gpa.alloc(u8, 4 << 20);
        defer gpa.free(buf);
        while (in.at < have)
        {
            if (d.stop.load(.monotonic))
            {
                return error.Stopped;
            }
            const n: usize = @intCast(@min(buf.len, have - in.at));
            try f.readAt(in.at, buf[0..n]);
            in.hash.update(buf[0..n]);
            in.at += n;
        }
        d.done.store(before + have, .monotonic);
        setState(d, .downloading);
    }
    var tries: u5 = 0;
    while (in.at < it.bytes)
    {
        const start = in.at;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        _ = client.get(arena.allocator(), it.url, .{ .offset = in.at, .len = it.bytes - in.at }, d.token, .{ .ctx = &in, .write = Arriving.write }) catch |err|
        {
            switch (@as(anyerror, err))
            {
                error.Stopped, error.WriteFailed, error.NotAuthorized, error.NotFound => return err,
                else => {},
            }
            // Counting starts over once bytes arrive again.
            tries = if (in.at > start) 0 else tries + 1;
            if (tries >= 6)
            {
                return err;
            }
            const pause = @as(u32, 1000) << tries;
            var waited: u32 = 0;
            while (waited < pause) : (waited += 200)
            {
                if (d.stop.load(.monotonic))
                {
                    return error.Stopped;
                }
                proc.sleepMs(200);
            }
        };
    }
    var good = false;
    switch (it.hash)
    {
        .sha256 => |want|
        {
            var got: [32]u8 = undefined;
            in.hash.final(&got);
            good = std.mem.eql(u8, &got, &want);
        },
        .git =>
        {
            const whole = try gpa.alloc(u8, @intCast(it.bytes));
            defer gpa.free(whole);
            try f.readAt(0, whole);
            good = it.hash.matches(whole);
        },
    }
    if (!good)
    {
        // Emptied, so that resuming starts over.
        (try share.SparseFile.open(it.part, 0)).close();
        return error.HashMismatch;
    }
    f.sync();
}

test "quant labels come from file names"
{
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf", "Q4_K_M" },
        .{ "olmoe-1b-7b-0924-instruct-q8_0.gguf", "Q8_0" },
        .{ "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "UD-Q4_K_M" },
        .{ "Qwen3-30B-A3B.IQ4_XS.gguf", "IQ4_XS" },
        .{ "model-TQ1_0.gguf", "TQ1_0" },
        .{ "gpt-oss-20b-mxfp4.gguf", "MXFP4" },
        .{ "Qwen3-Q.gguf", "" },
    };
    for (cases) |c|
    {
        try std.testing.expectEqualStrings(c[1], try quantLabel(a, c[0]));
    }
    try std.testing.expect(quantRefused("TQ1_0"));
    try std.testing.expect(quantRefused("UD-Q2_0"));
    try std.testing.expect(!quantRefused("Q2_K"));
    try std.testing.expect(!quantRefused("UD-Q4_K_XL"));
}

test "a model is judged by the architectures the engine has"
{
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gguf_cases = [_]struct { []const u8, []const u8, bool }{
        .{ "{\"architecture\":\"olmoe\",\"chat_template\":\"x\"}", "2024-09-10T00:00:00.000Z", true },
        .{ "{\"architecture\":\"qwen4exp\",\"chat_template\":\"x\"}", "2026-12-01T00:00:00.000Z", true },
        .{ "{\"architecture\":\"gemma4\",\"chat_template\":\"x\"}", "2026-12-01T00:00:00.000Z", false },
        .{ "{\"architecture\":\"olmoe\"}", "2024-09-10T00:00:00.000Z", false },
        .{ "{\"architecture\":\"llama\",\"chat_template\":\"x\"}", "2023-12-14T00:00:00.000Z", false },
        .{ "{}", "2026-12-01T00:00:00.000Z", false },
    };
    for (gguf_cases) |c|
    {
        const info = try std.json.parseFromSliceLeaky(Value, a, c[0], .{});
        try std.testing.expectEqual(c[2], (try judgeGguf(a, info, c[1])).runs);
    }
    const fp8 = try std.json.parseFromSliceLeaky(Value, a, "{\"model_type\":\"qwen3_moe\",\"quantization_config\":{\"quant_method\":\"fp8\"}}", .{});
    try std.testing.expect((try judgeFolder(a, fp8)).runs);
    const awq = try std.json.parseFromSliceLeaky(Value, a, "{\"model_type\":\"qwen3_moe\",\"quantization_config\":{\"quant_method\":\"awq\"}}", .{});
    try std.testing.expect(!(try judgeFolder(a, awq)).runs);
    // Mixtral has not been tested from safetensors.
    const mixtral = try std.json.parseFromSliceLeaky(Value, a, "{\"model_type\":\"mixtral\"}", .{});
    try std.testing.expect(!(try judgeFolder(a, mixtral)).runs);
}

test "the start of a GGUF says whether it has experts"
{
    const moe = "GGUF....llama.expert_count\x04\x00\x00\x00\x08\x00\x00\x00tokenizer.ggml.model";
    try std.testing.expectEqual(Moe.yes, hasExperts(moe, "llama"));
    try std.testing.expectEqual(Moe.no, hasExperts("GGUF....llama.block_count....tokenizer.ggml.model", "llama"));
    try std.testing.expectEqual(Moe.unknown, hasExperts("GGUF....llama.block_count", "llama"));
    try std.testing.expectEqual(Moe.unknown, hasExperts("<html>", "llama"));
}

test "helper files are not models"
{
    try std.testing.expect(modelGguf("a/Qwen4-UD-Q4_K_M-00001-of-00002.gguf"));
    try std.testing.expect(!modelGguf("a/Qwen4-UD-Q4_K_M-00002-of-00002.gguf"));
    try std.testing.expect(!modelGguf("mmproj-F16.gguf"));
    const sees = [_]fetch.RepoFile{ .{ .name = "a.gguf", .bytes = 1, .sha256 = null, .git = null }, .{ .name = "mmproj-F32.gguf", .bytes = 1, .sha256 = null, .git = null }, .{ .name = "mmproj-BF16.gguf", .bytes = 1, .sha256 = null, .git = null }, .{ .name = "mmproj-F16.gguf", .bytes = 1, .sha256 = null, .git = null } };
    try std.testing.expectEqualStrings("mmproj-BF16.gguf", visionFile(&sees).?.name);
    try std.testing.expectEqual(null, visionFile(sees[0..1]));
    try std.testing.expect(!modelGguf("model.imatrix.gguf"));
    try std.testing.expect(!modelGguf("config.json"));
}
