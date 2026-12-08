//! Qwen's vision encoder (TASK-75), read from the `mmproj` GGUF that ships beside a model:
//! an image becomes a grid of embeddings that stand in for its tokens in the prompt.
const std = @import("std");
const olmoe = @import("olmoe.zig");
const gguf = @import("gguf.zig");
const quant = @import("quant.zig");
const mf = @import("model_file.zig");
const pool = @import("pool.zig");
const image = @import("image.zig");

/// The images of one conversation, by where their tokens sit in it.
pub const Scene = struct {
    spans: []const Span = &.{},

    pub const Span = struct {
        /// Position of the first token, then the grid of tokens, row by row.
        at: usize,
        rows: usize,
        cols: usize,
        /// rows x cols x d_model.
        embeds: []const f32,

        fn count(self: Span) usize
        {
            return self.rows * self.cols;
        }
    };

    /// The embedding at position `pos`, if an image covers it.
    pub fn embed(self: *const Scene, pos: usize, d: usize) ?[]const f32
    {
        for (self.spans) |s|
        {
            if (pos >= s.at and pos < s.at + s.count())
            {
                return s.embeds[(pos - s.at) * d ..][0..d];
            }
        }
        return null;
    }

    /// Time, row and column for the rope at position `pos`. After an image they go on from its
    /// longer side, so later text sits closer than its token count.
    pub fn place(self: *const Scene, pos: usize) [3]usize
    {
        var saved: usize = 0;
        for (self.spans) |s|
        {
            if (pos < s.at)
            {
                break;
            }
            if (pos < s.at + s.count())
            {
                const start = s.at - saved;
                const i = pos - s.at;
                return .{ start, start + i / s.cols, start + i % s.cols };
            }
            saved += s.count() - @max(s.rows, s.cols);
        }
        return @splat(pos - saved);
    }
};

/// The prompt with each image's one token repeated for its whole grid, and the same with those
/// tokens made from the picture. Sets where each span starts; null if images and tokens do not pair up.
pub fn placeImages(a: std.mem.Allocator, prompt: []const u32, token: u32, files: []const []const u8, spans: []Scene.Span) !?struct { prompt: std.ArrayList(u32), keys: std.ArrayList(u32) }
{
    var out: std.ArrayList(u32) = .empty;
    var keys: std.ArrayList(u32) = .empty;
    var i: usize = 0;
    for (prompt) |id|
    {
        if (id != token)
        {
            try out.append(a, id);
            try keys.append(a, id);
            continue;
        }
        if (i == spans.len)
        {
            return null;
        }
        const n = spans[i].rows * spans[i].cols;
        spans[i].at = out.items.len;
        try out.appendNTimes(a, token, n);
        // The top bit keeps these apart from real ids.
        try keys.appendNTimes(a, @as(u32, @truncate(std.hash.Wyhash.hash(75, files[i]))) | 1 << 31, n);
        i += 1;
    }
    return if (i == spans.len) .{ .prompt = out, .keys = keys } else null;
}

/// An image's tokens: the grid, and one embedding per cell.
pub const Encoded = struct {
    rows: usize,
    cols: usize,
    embeds: []f32,
};

/// The size an image is scaled to, in pixels.
pub const Size = struct { width: usize, height: usize };

/// transformers' `smart_resize`: both sides a multiple of `factor`, the area within the limits.
pub fn fit(width: usize, height: usize, factor: usize, min_pixels: usize, max_pixels: usize) error{ImageTooNarrow}!Size
{
    const w: f64 = @floatFromInt(width);
    const h: f64 = @floatFromInt(height);
    const f: f64 = @floatFromInt(factor);
    if (@max(w, h) / @min(w, h) > 200)
    {
        return error.ImageTooNarrow;
    }
    var nw = roundEven(w / f) * f;
    var nh = roundEven(h / f) * f;
    if (nw * nh > @as(f64, @floatFromInt(max_pixels)))
    {
        const beta = @sqrt(w * h / @as(f64, @floatFromInt(max_pixels)));
        nw = @max(f, @floor(w / beta / f) * f);
        nh = @max(f, @floor(h / beta / f) * f);
    }
    else if (nw * nh < @as(f64, @floatFromInt(min_pixels)))
    {
        const beta = @sqrt(@as(f64, @floatFromInt(min_pixels)) / (w * h));
        nw = @ceil(w * beta / f) * f;
        nh = @ceil(h * beta / f) * f;
    }
    return .{ .width = @intFromFloat(nw), .height = @intFromFloat(nh) };
}

/// Python's `round`: halves go to the even side.
fn roundEven(v: f64) f64
{
    const r = @round(v);
    return if (@abs(v - @trunc(v)) == 0.5) 2 * @round(v / 2) else r;
}

fn cubic(x: f64) f64
{
    const a = -0.5;
    const t = @abs(x);
    if (t < 1)
    {
        return ((a + 2) * t - (a + 3)) * t * t + 1;
    }
    return if (t < 2) (((t - 5) * t + 8) * t - 4) * a else 0;
}

/// One line of a bicubic resize that widens its reach when shrinking, as Pillow and torchvision do.
const Weights = struct {
    first: []usize,
    w: []f32,
    reach: usize,
    counts: []usize,

    fn init(a: std.mem.Allocator, from: usize, to: usize) !Weights
    {
        const scale = @as(f64, @floatFromInt(from)) / @as(f64, @floatFromInt(to));
        const wide = @max(scale, 1);
        const support = 2 * wide;
        const reach = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;
        const self: Weights = .{ .first = try a.alloc(usize, to), .counts = try a.alloc(usize, to), .w = try a.alloc(f32, to * reach), .reach = reach };
        for (0..to) |i|
        {
            const center = (@as(f64, @floatFromInt(i)) + 0.5) * scale;
            const lo: usize = @intFromFloat(@max(0, @trunc(center - support + 0.5)));
            const hi: usize = @min(from, @as(usize, @intFromFloat(@trunc(center + support + 0.5))));
            var sum: f64 = 0;
            for (lo..hi) |j|
            {
                sum += cubic((@as(f64, @floatFromInt(j)) - center + 0.5) / wide);
            }
            for (lo..hi, 0..) |j, k|
            {
                self.w[i * reach + k] = @floatCast(cubic((@as(f64, @floatFromInt(j)) - center + 0.5) / wide) / sum);
            }
            self.first[i] = lo;
            self.counts[i] = hi - lo;
        }
        return self;
    }
};

fn toByte(v: f32) u8
{
    return @intFromFloat(std.math.clamp(@round(v), 0, 255));
}

/// `img` scaled to `size`.
pub fn resize(a: std.mem.Allocator, img: image.Image, size: Size) !image.Image
{
    const across: Weights = try .init(a, img.width, size.width);
    const mid = try a.alloc(u8, size.width * img.height * 3);
    for (0..img.height) |y|
    {
        for (0..size.width) |x|
        {
            for (0..3) |c|
            {
                var sum: f32 = 0;
                for (0..across.counts[x]) |k|
                {
                    sum += across.w[x * across.reach + k] * @as(f32, @floatFromInt(img.rgb[(y * img.width + across.first[x] + k) * 3 + c]));
                }
                mid[(y * size.width + x) * 3 + c] = toByte(sum);
            }
        }
    }
    const down: Weights = try .init(a, img.height, size.height);
    const out = try a.alloc(u8, size.width * size.height * 3);
    for (0..size.height) |y|
    {
        for (0..size.width * 3) |x|
        {
            var sum: f32 = 0;
            for (0..down.counts[y]) |k|
            {
                sum += down.w[y * down.reach + k] * @as(f32, @floatFromInt(mid[(down.first[y] + k) * size.width * 3 + x]));
            }
            out[y * size.width * 3 + x] = toByte(sum);
        }
    }
    return .{ .width = size.width, .height = size.height, .rgb = out };
}

const Linear = struct {
    m: olmoe.Mat,
    bias: []const f32,

    fn run(self: Linear, x: []const f32, n: usize, y: []f32, scratch: []f32) void
    {
        self.m.matmul(x, n, y, scratch);
        for (0..n) |t|
        {
            for (y[t * self.m.rows ..][0..self.m.rows], self.bias) |*v, b|
            {
                v.* += b;
            }
        }
    }
};

const Norm = struct { w: []const f32, b: []const f32 };

const Block = struct { ln1: Norm, ln2: Norm, qkv: Linear, out: Linear, up: Linear, down: Linear };

pub const Encoder = struct {
    arena: std.heap.ArenaAllocator,
    width: usize,
    heads: usize,
    patch: usize,
    merge: usize,
    /// Positions learned along one side of a square.
    side: usize,
    ff: usize,
    eps: f32,
    out_dim: usize,
    mean: [3]f32,
    dev: [3]f32,
    patch_embed: Linear,
    positions: []const f32,
    blocks: []Block,
    post: Norm,
    merge1: Linear,
    merge2: Linear,

    pub const min_pixels = 65536;
    /// The image is scaled to at most this many pixels, a thousand or so tokens.
    pub const max_pixels = 1 << 20;

    /// What an `mmproj` file is for, read without its weights.
    pub const About = struct { name: [96]u8, name_len: usize, dim: usize, supported: bool };

    pub fn about(gpa: std.mem.Allocator, path: [:0]const u8) !About
    {
        const file = try mf.File.openSingle(path);
        defer file.close();
        var r = try mf.readGgufHeader(gpa, file);
        defer gpa.free(r.prefix);
        defer r.h.deinit(gpa);
        var out: About = .{ .name = undefined, .name_len = 0, .dim = @intCast(r.h.getInt("clip.vision.projection_dim") orelse 0), .supported = supports(r.h) };
        const name = r.h.getString("general.name") orelse "";
        out.name_len = @min(name.len, out.name.len);
        @memcpy(out.name[0..out.name_len], name[0..out.name_len]);
        return out;
    }

    pub fn supports(h: gguf.Header) bool
    {
        if (!std.mem.eql(u8, h.getString("general.architecture") orelse "", "clip") or !std.mem.eql(u8, h.getString("clip.projector_type") orelse "", "qwen3vl_merger"))
        {
            return false;
        }
        // Qwen3-VL's encoder also feeds the model's early layers, which the engine does not do.
        var i: u64 = 0;
        while (h.intAt("clip.vision.is_deepstack_layers", i)) |v| : (i += 1)
        {
            if (v != 0)
            {
                return false;
            }
        }
        return true;
    }

    const Reading = struct {
        a: std.mem.Allocator,
        file: mf.File,
        h: gguf.Header,
        /// Every weight, so a GPU can be given them at once.
        all: []f32,
        used: usize = 0,

        fn tensor(self: *Reading, name: []const u8, count: usize) ![]f32
        {
            const t = self.h.tensor(name) orelse return error.MissingTensor;
            if (t.elements() != count)
            {
                return error.BadShape;
            }
            const raw = try self.a.alloc(u8, @intCast(t.bytes));
            defer self.a.free(raw);
            try self.file.readAt(t.offset, raw);
            if (count > self.all.len - self.used)
            {
                return error.BadShape;
            }
            const out = self.take(count);
            try quant.dequantize(t.format, raw, out);
            return out;
        }

        /// Zeros, on 64-byte steps as the kernels want.
        fn take(self: *Reading, count: usize) []f32
        {
            const out = self.all[self.used..][0..count];
            self.used = @min(self.all.len, std.mem.alignForward(usize, self.used + count, 16));
            @memset(out, 0);
            return out;
        }

        /// `linear` with zeros past its real rows and columns, to widths the GPU's kernels take.
        fn padded(self: *Reading, prefix: []const u8, rows: usize, cols: usize, to_rows: usize, to_cols: usize) !Linear
        {
            const start = self.used;
            const l = try self.linear(prefix, rows, cols);
            if (rows == to_rows and cols == to_cols)
            {
                return l;
            }
            const w = try self.a.dupe(f32, @alignCast(std.mem.bytesAsSlice(f32, l.m.bytes)));
            defer self.a.free(w);
            const b = try self.a.dupe(f32, l.bias);
            defer self.a.free(b);
            self.used = start;
            if (to_rows * to_cols + to_rows + 16 > self.all.len - self.used)
            {
                return error.BadShape;
            }
            const wide = self.take(to_rows * to_cols);
            for (0..rows) |r|
            {
                @memcpy(wide[r * to_cols ..][0..cols], w[r * cols ..][0..cols]);
            }
            const bias = self.take(to_rows);
            @memcpy(bias[0..rows], b);
            return .{ .m = .{ .format = .f32, .rows = to_rows, .cols = to_cols, .bytes = std.mem.sliceAsBytes(wide) }, .bias = bias };
        }

        fn named(self: *Reading, comptime fmt: []const u8, args: anytype, count: usize) ![]f32
        {
            var buf: [96]u8 = undefined;
            return self.tensor(try std.fmt.bufPrint(&buf, fmt, args), count);
        }

        fn norm(self: *Reading, prefix: []const u8, n: usize) !Norm
        {
            return .{ .w = try self.named("{s}.weight", .{prefix}, n), .b = try self.named("{s}.bias", .{prefix}, n) };
        }

        fn linear(self: *Reading, prefix: []const u8, rows: usize, cols: usize) !Linear
        {
            const w = try self.named("{s}.weight", .{prefix}, rows * cols);
            return .{ .m = .{ .format = .f32, .rows = rows, .cols = cols, .bytes = std.mem.sliceAsBytes(w) }, .bias = try self.named("{s}.bias", .{prefix}, rows) };
        }
    };

    /// Reads the weights as f32, and gives them to the GPU if there is one.
    pub fn open(gpa: std.mem.Allocator, path: [:0]const u8) !Encoder
    {
        const file = try mf.File.openSingle(path);
        defer file.close();
        var r = try mf.readGgufHeader(gpa, file);
        defer gpa.free(r.prefix);
        defer r.h.deinit(gpa);
        const h = r.h;
        if (!supports(h))
        {
            return error.UnsupportedVision;
        }
        var self: Encoder = undefined;
        self.arena = .init(std.heap.page_allocator);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.width = @intCast(h.getInt("clip.vision.embedding_length") orelse return error.MissingKey);
        self.heads = @intCast(h.getInt("clip.vision.attention.head_count") orelse return error.MissingKey);
        self.patch = @intCast(h.getInt("clip.vision.patch_size") orelse return error.MissingKey);
        self.merge = @intCast(h.getInt("clip.vision.spatial_merge_size") orelse 2);
        self.ff = @intCast(h.getInt("clip.vision.feed_forward_length") orelse return error.MissingKey);
        self.out_dim = @intCast(h.getInt("clip.vision.projection_dim") orelse return error.MissingKey);
        self.eps = 1e-6;
        const layers: usize = @intCast(h.getInt("clip.vision.block_count") orelse return error.MissingKey);
        for (0..3) |i|
        {
            self.mean[i] = @floatCast(h.floatAt("clip.vision.image_mean", i) orelse 0.5);
            self.dev[i] = @floatCast(h.floatAt("clip.vision.image_std", i) orelse 0.5);
        }
        const d = self.width;
        if (d == 0 or d > 8192 or self.heads == 0 or d % self.heads != 0 or d / self.heads % 4 != 0 or d / self.heads > max_head or
            self.patch == 0 or self.patch > 64 or self.merge != 2 or layers > 256 or self.ff > 1 << 16 or self.out_dim > 1 << 16)
        {
            return error.UnsupportedVision;
        }
        var total: usize = 0;
        for (h.tensors) |t|
        {
            // Room for the padded feed-forward weights too.
            total += std.mem.alignForward(usize, @intCast(t.dims[0]), 32) * std.mem.alignForward(usize, @intCast(t.elements() / @max(1, t.dims[0])), 32);
        }
        var in: Reading = .{ .a = gpa, .file = file, .h = h, .all = try a.alignedAlloc(f32, .fromByteUnits(4096), total) };
        const cell = 3 * self.patch * self.patch;
        self.patch_embed = try in.linear("v.patch_embd", d, cell);
        if (h.tensor("v.patch_embd.weight.1") != null)
        {
            // Two frames' filters; a still image is the same frame twice.
            const first: []f32 = @constCast(@as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, self.patch_embed.m.bytes))));
            for (first, try in.tensor("v.patch_embd.weight.1", d * cell)) |*p, q|
            {
                p.* += q;
            }
        }
        const pos = h.tensor("v.position_embd.weight") orelse return error.MissingTensor;
        self.side = std.math.sqrt(@as(usize, @intCast(pos.elements() / d)));
        if (self.side < 2)
        {
            return error.BadShape;
        }
        self.positions = try in.tensor("v.position_embd.weight", self.side * self.side * d);
        const real_ff = self.ff;
        self.ff = std.mem.alignForward(usize, self.ff, 32);
        self.blocks = try a.alloc(Block, layers);
        for (self.blocks, 0..) |*b, i|
        {
            var buf: [6][48]u8 = undefined;
            const name = struct {
                fn f(to: *[48]u8, layer: usize, part: []const u8) []const u8
                {
                    return std.fmt.bufPrint(to, "v.blk.{d}.{s}", .{ layer, part }) catch unreachable;
                }
            }.f;
            b.* = .{
                .ln1 = try in.norm(name(&buf[0], i, "ln1"), d),
                .ln2 = try in.norm(name(&buf[1], i, "ln2"), d),
                .qkv = try in.linear(name(&buf[2], i, "attn_qkv"), 3 * d, d),
                .out = try in.linear(name(&buf[3], i, "attn_out"), d, d),
                .up = try in.padded(name(&buf[4], i, "ffn_up"), real_ff, d, self.ff, d),
                .down = try in.padded(name(&buf[5], i, "ffn_down"), d, real_ff, d, self.ff),
            };
        }
        const big = d * self.merge * self.merge;
        self.post = try in.norm("v.post_ln", d);
        self.merge1 = try in.linear("mm.0", big, big);
        self.merge2 = try in.linear("mm.2", self.out_dim, big);
        if (olmoe.gpu_adopt) |adopt|
        {
            _ = adopt(std.mem.sliceAsBytes(in.all));
        }
        return self;
    }

    pub fn deinit(self: *Encoder) void
    {
        self.arena.deinit();
    }

    /// Scales an image and encodes it; the embeddings come from `gpa`.
    pub fn encode(self: *const Encoder, gpa: std.mem.Allocator, img: image.Image) !Encoded
    {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const size = try fit(img.width, img.height, self.patch * self.merge, min_pixels, max_pixels);
        const scaled = try resize(arena.allocator(), img, size);
        const gh = size.height / self.patch;
        const gw = size.width / self.patch;
        const x = try arena.allocator().alloc(f32, gh * gw * 3 * self.patch * self.patch);
        var cells: Cells = .init(gh, gw, self.merge);
        var i: usize = 0;
        while (cells.next()) |at|
        {
            for (0..3) |c|
            {
                for (0..self.patch) |y|
                {
                    for (0..self.patch) |px|
                    {
                        const v: f32 = @floatFromInt(scaled.rgb[((at[0] * self.patch + y) * size.width + at[1] * self.patch + px) * 3 + c]);
                        x[i] = (v / 255 - self.mean[c]) / self.dev[c];
                        i += 1;
                    }
                }
            }
        }
        const out = try gpa.alloc(f32, gh * gw / (self.merge * self.merge) * self.out_dim);
        errdefer gpa.free(out);
        try self.forward(arena.allocator(), x, gh, gw, out);
        return .{ .rows = gh / self.merge, .cols = gw / self.merge, .embeds = out };
    }

    /// `x` holds the patches' pixels in `Cells` order; `out` gets one embedding per merged patch.
    pub fn forward(self: *const Encoder, a: std.mem.Allocator, x: []const f32, gh: usize, gw: usize, out: []f32) !void
    {
        const n = gh * gw;
        const d = self.width;
        const big = d * self.merge * self.merge;
        const hd = d / self.heads;
        const scratch = try a.alloc(f32, @max(@max(big, self.ff), 3 * self.patch * self.patch));
        const h = try a.alloc(f32, n * d);
        const t = try a.alloc(f32, n * d);
        const qkv = try a.alloc(f32, n * 3 * d);
        const up = try a.alloc(f32, n * self.ff);
        self.patch_embed.run(x, n, h, scratch);

        const cs = try a.alloc(f32, n * hd / 2);
        const sn = try a.alloc(f32, n * hd / 2);
        const quarter = hd / 4;
        var cells: Cells = .init(gh, gw, self.merge);
        var i: usize = 0;
        while (cells.next()) |at| : (i += 1)
        {
            self.addPosition(h[i * d ..][0..d], at, gh, gw);
            for (0..quarter) |f|
            {
                const freq = 1.0 / std.math.pow(f32, 10000, @as(f32, @floatFromInt(2 * f)) / @as(f32, @floatFromInt(hd / 2)));
                for (0..2) |axis|
                {
                    const angle = @as(f32, @floatFromInt(at[axis])) * freq;
                    cs[i * hd / 2 + axis * quarter + f] = @cos(angle);
                    sn[i * hd / 2 + axis * quarter + f] = @sin(angle);
                }
            }
        }
        const threads = olmoe.cpuThreads();
        const wide = std.mem.alignForward(usize, hd, lanes);
        const heads = try a.alloc(f32, 3 * n * self.heads * wide);
        @memset(heads, 0);
        for (self.blocks) |b|
        {
            pool.parallelFor(threads, n, Norms{ .norm = b.ln1, .eps = self.eps, .x = h, .y = t }, Norms.run);
            b.qkv.run(t, n, qkv, scratch);
            const job: Attention = .{ .n = n, .heads = self.heads, .hd = hd, .wide = wide, .qkv = qkv, .cs = cs, .sn = sn, .buf = heads, .out = t };
            pool.parallelFor(threads, n, job, Attention.split);
            pool.parallelFor(threads, n, job, Attention.attend);
            b.out.run(t, n, qkv[0 .. n * d], scratch);
            add(h, qkv[0 .. n * d]);
            pool.parallelFor(threads, n, Norms{ .norm = b.ln2, .eps = self.eps, .x = h, .y = t }, Norms.run);
            b.up.run(t, n, up, scratch);
            pool.parallelFor(threads, up.len, Gelu{ .x = up }, Gelu.tanh);
            b.down.run(up, n, t, scratch);
            add(h, t);
        }
        pool.parallelFor(threads, n, Norms{ .norm = self.post, .eps = self.eps, .x = h, .y = t }, Norms.run);
        const merged = n / (self.merge * self.merge);
        const m1 = h[0 .. merged * big];
        self.merge1.run(t, merged, m1, scratch);
        pool.parallelFor(threads, m1.len, Gelu{ .x = m1 }, Gelu.exact);
        self.merge2.run(m1, merged, out, scratch);
    }

    /// Adds the learned position of the patch at (row, column) of the grid, blended from the nearest four.
    fn addPosition(self: *const Encoder, h: []f32, at: [2]usize, gh: usize, gw: usize) void
    {
        const last: f32 = @floatFromInt(self.side - 1);
        var lo: [2]usize = undefined;
        var t: [2]f32 = undefined;
        for (0..2, [2]usize{ gh, gw }) |axis, size|
        {
            const v = if (size > 1) @as(f32, @floatFromInt(at[axis])) * last / @as(f32, @floatFromInt(size - 1)) else 0;
            lo[axis] = @min(@as(usize, @intFromFloat(v)), self.side - 2);
            t[axis] = v - @as(f32, @floatFromInt(lo[axis]));
        }
        for (0..2) |y|
        {
            for (0..2) |x|
            {
                const wy = if (y == 0) 1 - t[0] else t[0];
                const wx = if (x == 0) 1 - t[1] else t[1];
                const row = self.positions[((lo[0] + y) * self.side + lo[1] + x) * self.width ..][0..self.width];
                for (h, row) |*v, p|
                {
                    v.* += wy * wx * p;
                }
            }
        }
    }
};

/// The patches of a grid in the encoder's order: the cells of each merged square together.
const Cells = struct {
    gh: usize,
    gw: usize,
    merge: usize,
    i: usize = 0,

    fn init(gh: usize, gw: usize, merge: usize) Cells
    {
        return .{ .gh = gh, .gw = gw, .merge = merge };
    }

    fn next(self: *Cells) ?[2]usize
    {
        const m = self.merge;
        if (self.i == self.gh * self.gw)
        {
            return null;
        }
        const square = self.i / (m * m);
        const in = self.i % (m * m);
        self.i += 1;
        const across = self.gw / m;
        return .{ square / across * m + in / m, square % across * m + in % m };
    }
};

fn add(x: []f32, y: []const f32) void
{
    for (x, y) |*v, w|
    {
        v.* += w;
    }
}

const Norms = struct {
    norm: Norm,
    eps: f32,
    x: []const f32,
    y: []f32,

    fn run(self: Norms, first: usize, end: usize) void
    {
        const d = self.norm.w.len;
        for (first..end) |t|
        {
            olmoe.layerNorm(self.x[t * d ..][0..d], self.norm.w, self.norm.b, self.eps, self.y[t * d ..][0..d]);
        }
    }
};

const Gelu = struct {
    x: []f32,

    fn tanh(self: Gelu, first: usize, end: usize) void
    {
        for (self.x[first..end]) |*v|
        {
            v.* = olmoe.geluTanh(v.*);
        }
    }

    fn exact(self: Gelu, first: usize, end: usize) void
    {
        for (self.x[first..end]) |*v|
        {
            v.* = olmoe.gelu(v.*);
        }
    }
};

const lanes = 16;
const V = @Vector(lanes, f32);
const max_head = 256;

/// Every patch attends to every other, on the CPU. Heads are padded to whole vectors.
const Attention = struct {
    n: usize,
    heads: usize,
    hd: usize,
    wide: usize,
    qkv: []const f32,
    cs: []const f32,
    sn: []const f32,
    /// q, then k, then v: heads x n x wide.
    buf: []f32,
    out: []f32,

    fn at(self: Attention, part: usize, head: usize, t: usize) []f32
    {
        return self.buf[((part * self.heads + head) * self.n + t) * self.wide ..][0..self.wide];
    }

    /// Spreads tokens `first` to `end` into heads and rotates the queries and keys.
    fn split(self: Attention, first: usize, end: usize) void
    {
        const half = self.hd / 2;
        const d = self.heads * self.hd;
        for (first..end) |t|
        {
            const cs = self.cs[t * half ..][0..half];
            const sn = self.sn[t * half ..][0..half];
            for (0..3) |part|
            {
                for (0..self.heads) |head|
                {
                    const from = self.qkv[t * 3 * d + part * d + head * self.hd ..][0..self.hd];
                    const to = self.at(part, head, t);
                    if (part == 2)
                    {
                        @memcpy(to[0..self.hd], from);
                        continue;
                    }
                    for (0..half) |i|
                    {
                        to[i] = from[i] * cs[i] - from[i + half] * sn[i];
                        to[i + half] = from[i + half] * cs[i] + from[i] * sn[i];
                    }
                }
            }
        }
    }

    fn attend(self: Attention, first: usize, end: usize) void
    {
        const gpa = std.heap.page_allocator;
        const scores = gpa.alloc(f32, std.mem.alignForward(usize, self.n, lanes)) catch @panic("out of memory in image attention");
        defer gpa.free(scores);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.hd)));
        const d = self.heads * self.hd;
        for (0..self.heads) |head|
        {
            for (first..end) |t|
            {
                const q = self.at(0, head, t);
                @memset(scores, -std.math.inf(f32));
                var most: f32 = -std.math.inf(f32);
                for (0..self.n) |s|
                {
                    scores[s] = dot(q, self.at(1, head, s)) * scale;
                    most = @max(most, scores[s]);
                }
                var total: f32 = 0;
                var s: usize = 0;
                while (s < scores.len) : (s += lanes)
                {
                    const e = exp(@as(V, scores[s..][0..lanes].*) - @as(V, @splat(most)));
                    scores[s..][0..lanes].* = e;
                    total += @reduce(.Add, e);
                }
                var acc: [max_head]f32 = @splat(0);
                for (0..self.n) |j|
                {
                    const p: V = @splat(scores[j]);
                    const v = self.at(2, head, j);
                    var i: usize = 0;
                    while (i < self.wide) : (i += lanes)
                    {
                        acc[i..][0..lanes].* = @as(V, acc[i..][0..lanes].*) + p * @as(V, v[i..][0..lanes].*);
                    }
                }
                for (self.out[t * d + head * self.hd ..][0..self.hd], acc[0..self.hd]) |*o, v|
                {
                    o.* = v / total;
                }
            }
        }
    }
};

fn dot(p: []const f32, q: []const f32) f32
{
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i < p.len) : (i += lanes)
    {
        acc += @as(V, p[i..][0..lanes].*) * @as(V, q[i..][0..lanes].*);
    }
    return @reduce(.Add, acc);
}

/// e to the x for x at most 0.
fn exp(x_in: V) V
{
    const x = @max(x_in, @as(V, @splat(-87)));
    const n = @round(x * @as(V, @splat(1.44269504088896341)));
    const r = (x - n * @as(V, @splat(0.693359375))) + n * @as(V, @splat(2.12194440e-4));
    var p: V = @splat(1.9875691500e-4);
    inline for (.{ 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1.0, 1.0 }) |c|
    {
        p = p * r + @as(V, @splat(c));
    }
    const whole: @Vector(lanes, i32) = @intFromFloat(n);
    const bits = (whole + @as(@Vector(lanes, i32), @splat(127))) << @as(@Vector(lanes, u5), @splat(23));
    return p * @as(V, @bitCast(bits));
}

test "image tokens keep their place in the grid, and text goes on from the longer side"
{
    const embeds: [12]f32 = @splat(0);
    const scene: Scene = .{ .spans = &.{ .{ .at = 4, .rows = 2, .cols = 3, .embeds = &embeds }, .{ .at = 11, .rows = 2, .cols = 2, .embeds = &embeds } } };
    try std.testing.expectEqual([3]usize{ 3, 3, 3 }, scene.place(3));
    try std.testing.expectEqual([3]usize{ 4, 4, 6 }, scene.place(6));
    try std.testing.expectEqual([3]usize{ 4, 5, 4 }, scene.place(7));
    try std.testing.expectEqual([3]usize{ 7, 7, 7 }, scene.place(10));
    try std.testing.expectEqual([3]usize{ 8, 9, 9 }, scene.place(14));
    try std.testing.expectEqual([3]usize{ 10, 10, 10 }, scene.place(15));
    try std.testing.expect(scene.embed(3, 2) == null);
    try std.testing.expect(scene.embed(9, 2) != null);
}

test "images are sized as transformers sizes them"
{
    try std.testing.expectEqual(Size{ .width = 640, .height = 480 }, try fit(640, 480, 32, 65536, 1 << 20));
    try std.testing.expectEqual(Size{ .width = 1344, .height = 768 }, try fit(1920, 1080, 32, 65536, 1 << 20));
    try std.testing.expectEqual(Size{ .width = 256, .height = 256 }, try fit(40, 40, 32, 65536, 1 << 20));
    try std.testing.expectError(error.ImageTooNarrow, fit(1000, 2, 32, 65536, 1 << 20));
}

test "the vector exp agrees with the plain one"
{
    var in: [lanes]f32 = undefined;
    for (0..lanes) |i|
    {
        in[i] = -0.37 * @as(f32, @floatFromInt(i * i));
    }
    const got: [lanes]f32 = exp(in);
    for (got, in) |g, v|
    {
        try std.testing.expectApproxEqAbs(@exp(v), g, 1e-6);
    }
}

test "patches come a merged square at a time"
{
    var cells: Cells = .init(4, 6, 2);
    const want = [_][2]usize{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 2 } };
    for (want) |w|
    {
        try std.testing.expectEqual(w, cells.next().?);
    }
    var rest: usize = want.len;
    while (cells.next()) |_|
    {
        rest += 1;
    }
    try std.testing.expectEqual(@as(usize, 24), rest);
}

test "an image's token is repeated for its grid"
{
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var spans = [_]Scene.Span{ .{ .at = 0, .rows = 2, .cols = 2, .embeds = &.{} }, .{ .at = 0, .rows = 1, .cols = 1, .embeds = &.{} } };
    const got = (try placeImages(a, &.{ 5, 9, 6, 9, 7 }, 9, &.{ "a", "b" }, &spans)).?;
    try std.testing.expectEqualSlices(u32, &.{ 5, 9, 9, 9, 9, 6, 9, 7 }, got.prompt.items);
    try std.testing.expectEqual(@as(usize, 1), spans[0].at);
    try std.testing.expectEqual(@as(usize, 6), spans[1].at);
    try std.testing.expect(got.keys.items[1] != got.keys.items[6] and got.keys.items[5] == 6);
    try std.testing.expect(try placeImages(a, &.{ 9, 9, 9 }, 9, &.{ "a", "b" }, &spans) == null);
    try std.testing.expect(try placeImages(a, &.{9}, 9, &.{ "a", "b" }, &spans) == null);
}
