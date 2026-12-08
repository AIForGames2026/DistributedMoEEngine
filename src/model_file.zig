//! Model files (TASK-08, TASK-10): opening a GGUF or ModelOpt NVFP4
//! safetensors checkpoint, parsing its header into a `loader.Model`, and
//! reading a `loader.Plan` into memory through the TASK-03 io_uring O_DIRECT
//! reader, or on Windows its unbuffered ReadFile twin (TASK-40). Shared by `tfload` and `tfswarm`.
const std = @import("std");
const c = std.c;
const is_windows = @import("builtin").os.tag == .windows;
const win32 = @import("win32.zig");
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const loader = @import("loader.zig");
const hf_model = @import("hf_model.zig");
const plat = @import("plat.zig");
const Arena = @import("arena.zig").Arena;

pub const Reader = opaque {};
pub const ReaderOpts = extern struct { queue_depth: c_uint, block_bytes: usize, sqpoll: c_int };
pub const ReaderInfo = extern struct {
    file_bytes: u64,
    dio_mem_align: u32,
    dio_offset_align: u32,
    fixed_buffer: c_int,
    fixed_file: c_int,
    sqpoll: c_int,
};
extern fn tf_reader_open(out: *?*Reader, path: [*:0]const u8, opts: *const ReaderOpts, region: *anyopaque, region_len: usize) c_int;
extern fn tf_reader_get_info(r: *const Reader, info: *ReaderInfo) void;
extern fn tf_reader_read(r: *Reader, offset: u64, len: usize, dst: *anyopaque, lat_ns: ?[*]u32, lat_count: ?*usize, lat_cap: usize) c_int;
extern fn tf_reader_close(r: *Reader) void;

/// Plans are aligned to this; it must be a multiple of the file system's
/// direct-I/O alignment (512 or 4096 in practice).
pub const alignment = 4096;
/// Gaps up to this size between wanted ranges are read rather than skipped.
pub const max_gap = 64 * 1024;

/// A Hugging Face folder's shards share one offset space: shard i starts at i shifted by this,
/// far enough apart that no read plan merges ranges from two shards.
pub const shard_shift = 40;
pub const max_shards = 256;

pub fn shardBase(i: usize) u64
{
    return @as(u64, i) << shard_shift;
}

pub fn shardOf(offset: u64) usize
{
    return @intCast(offset >> shard_shift);
}

/// Tensors a Hugging Face folder's loader makes as they are read (repacked or converted),
/// at offsets in the slot after the folder's last shard.
pub const Made = struct {
    ctx: *anyopaque,
    read: *const fn (ctx: *anyopaque, file: File, offset: u64, dst: []u8) anyerror!void,
};

/// A model file opened for buffered reads (headers, the end-of-file tail), or a
/// Hugging Face safetensors folder, whose shards it reads as one file.
pub const File = struct {
    fd: Fd,
    bytes: u64,
    /// A safetensors folder's shards, in order; empty for a single file.
    shards: []Shard = &.{},
    /// A folder's made tensors, shared by every copy of the File; set once its model is opened.
    made: ?*?Made = null,

    pub const Fd = if (is_windows) win32.HANDLE else c.fd_t;
    pub const Shard = struct { fd: Fd, bytes: u64, path: [:0]const u8 };

    pub fn open(path: [:0]const u8) !File {
        if (isDir(path))
        {
            return openFolder(path);
        }
        if (splitCount(path)) |n|
        {
            return openParts(path, n);
        }
        return openSingle(path);
    }

    /// One file, even the first part of a split GGUF.
    pub fn openSingle(path: [:0]const u8) !File {
        const one = try openOne(path);
        return .{ .fd = one.fd, .bytes = one.bytes };
    }

    /// True for a Hugging Face folder, false for a GGUF, split or not.
    pub fn isFolder(self: File) bool {
        return self.made != null;
    }

    /// Every part of the split GGUF whose first part is `first`, in order.
    fn openParts(first: [:0]const u8, n: u32) !File {
        const gpa = std.heap.smp_allocator;
        if (n > max_shards)
        {
            return error.TooManyParts;
        }
        const shards = try gpa.alloc(Shard, n);
        var opened: usize = 0;
        errdefer
        {
            for (shards[0..opened]) |sh|
            {
                closeFd(sh.fd);
                gpa.free(sh.path);
            }
            gpa.free(shards);
        }
        for (shards, 1..) |*sh, part|
        {
            const path = try splitPart(gpa, first, @intCast(part));
            if (!exists(path))
            {
                gpa.free(path);
                return error.FileNotFound;
            }
            const one = openOne(path) catch |err|
            {
                gpa.free(path);
                return err;
            };
            sh.* = .{ .fd = one.fd, .bytes = one.bytes, .path = path };
            opened += 1;
        }
        return .{ .fd = shards[0].fd, .bytes = shardBase(n), .shards = shards };
    }

    fn openOne(path: [:0]const u8) !struct { fd: Fd, bytes: u64 } {
        if (is_windows)
        {
            const h = win32.openFile(path, win32.GENERIC_READ, win32.OPEN_EXISTING) orelse {
                std.debug.print("cannot open {s}\n", .{path});
                return error.FileNotFound;
            };
            var size: i64 = 0;
            if (win32.GetFileSizeEx(h, &size) == 0)
            {
                _ = win32.CloseHandle(h);
                return error.Unexpected;
            }
            return .{ .fd = h, .bytes = @intCast(size) };
        }
        const fd = c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) {
            std.debug.print("cannot open {s}\n", .{path});
            return error.FileNotFound;
        }
        const end = c.lseek(fd, 0, c.SEEK.END);
        if (end < 0) return error.Unexpected;
        return .{ .fd = fd, .bytes = @intCast(end) };
    }

    /// The shards named by `model.safetensors.index.json`, or the one `model.safetensors`.
    fn openFolder(dir: [:0]const u8) !File {
        const gpa = std.heap.smp_allocator;
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(gpa);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const index_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors.index.json", .{dir}, 0);
        if (exists(index_path))
        {
            const one = try openOne(index_path);
            defer closeFd(one.fd);
            const text = try a.alloc(u8, @intCast(@min(one.bytes, 64 << 20)));
            try readFdAt(one.fd, 0, text);
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return error.BadIndexJson;
            const map = if (parsed == .object) parsed.object.get("weight_map") else null;
            if (map == null or map.? != .object)
            {
                return error.BadIndexJson;
            }
            var it = map.?.object.iterator();
            while (it.next()) |e|
            {
                const f = if (e.value_ptr.* == .string) e.value_ptr.string else return error.BadIndexJson;
                for (names.items) |n|
                {
                    if (std.mem.eql(u8, n, f))
                    {
                        break;
                    }
                }
                else
                {
                    try names.append(gpa, f);
                }
            }
        }
        else
        {
            try names.append(gpa, "model.safetensors");
        }
        std.mem.sort([]const u8, names.items, {}, struct {
            fn lt(_: void, x: []const u8, y: []const u8) bool
            {
                return std.mem.order(u8, x, y) == .lt;
            }
        }.lt);
        if (names.items.len == 0 or names.items.len > max_shards)
        {
            return error.BadIndexJson;
        }
        const shards = try gpa.alloc(Shard, names.items.len);
        var opened: usize = 0;
        errdefer
        {
            for (shards[0..opened]) |sh|
            {
                closeFd(sh.fd);
                gpa.free(sh.path);
            }
            gpa.free(shards);
        }
        for (names.items, shards) |n, *sh|
        {
            if (std.mem.indexOfAny(u8, n, "/\\") != null or n.len == 0 or n[0] == '.')
            {
                return error.BadIndexJson;
            }
            const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, n }, 0);
            if (!exists(path))
            {
                // Quietly, as the dashboard asks again while a download runs.
                gpa.free(path);
                return error.FileNotFound;
            }
            const one = openOne(path) catch |err|
            {
                gpa.free(path);
                return err;
            };
            sh.* = .{ .fd = one.fd, .bytes = one.bytes, .path = path };
            opened += 1;
        }
        const made = try gpa.create(?Made);
        made.* = null;
        return .{ .fd = shards[0].fd, .bytes = shardBase(shards.len + 1), .shards = shards, .made = made };
    }

    pub fn close(self: File) void {
        if (self.shards.len > 0)
        {
            for (self.shards) |sh|
            {
                closeFd(sh.fd);
                std.heap.smp_allocator.free(sh.path);
            }
            std.heap.smp_allocator.free(self.shards);
            if (self.made) |m|
            {
                std.heap.smp_allocator.destroy(m);
            }
            return;
        }
        closeFd(self.fd);
    }

    pub fn readAt(self: File, offset: u64, dst: []u8) !void {
        if (self.shards.len > 0)
        {
            const i = shardOf(offset);
            if (i == self.shards.len)
            {
                const m = (self.made orelse return error.ShortRead).* orelse return error.ShortRead;
                return m.read(m.ctx, self, offset - shardBase(i), dst);
            }
            if (i > self.shards.len)
            {
                return error.ShortRead;
            }
            return readFdAt(self.shards[i].fd, offset - shardBase(i), dst);
        }
        return readFdAt(self.fd, offset, dst);
    }
};

fn closeFd(fd: File.Fd) void
{
    if (is_windows)
    {
        _ = win32.CloseHandle(fd);
        return;
    }
    _ = c.close(fd);
}

fn readFdAt(fd: File.Fd, offset: u64, dst: []u8) !void
{
    var done: usize = 0;
    while (done < dst.len)
    {
        if (is_windows)
        {
            const got = win32.readAt(fd, offset + done, dst[done..]) orelse return error.ShortRead;
            if (got == 0)
            {
                return error.ShortRead;
            }
            done += got;
            continue;
        }
        const n = c.pread(fd, dst[done..].ptr, dst.len - done, @intCast(offset + done));
        if (n <= 0)
        {
            return error.ShortRead;
        }
        done += @intCast(n);
    }
}

/// True if a file or folder `path` exists.
pub fn exists(path: [:0]const u8) bool
{
    if (is_windows)
    {
        var wide: [1024:0]u16 = undefined;
        const w = win32.widePath(path, &wide) orelse return false;
        var attr: win32.FILE_ATTRIBUTE_DATA = undefined;
        return win32.GetFileAttributesExW(w, 0, &attr) != 0;
    }
    return c.access(path, 0) == 0;
}

/// True if `path` names a folder (a Hugging Face checkpoint) rather than a file.
pub fn isDir(path: [:0]const u8) bool
{
    if (is_windows)
    {
        var wide: [1024:0]u16 = undefined;
        const w = win32.widePath(path, &wide) orelse return false;
        var attr: win32.FILE_ATTRIBUTE_DATA = undefined;
        return win32.GetFileAttributesExW(w, 0, &attr) != 0 and attr.attributes & win32.FILE_ATTRIBUTE_DIRECTORY != 0;
    }
    const d = c.opendir(path) orelse return false;
    _ = c.closedir(d);
    return true;
}

pub fn readWhole(gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    const z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(z);
    const f = try File.open(z);
    defer f.close();
    const buf = try gpa.alloc(u8, @intCast(f.bytes));
    errdefer gpa.free(buf);
    try f.readAt(0, buf);
    return buf;
}

pub const ModelState = struct {
    kind: []const u8,
    model: loader.Model,
    prefix: []u8,
    gguf_header: ?gguf.Header = null,
    st_header: ?safetensors.Header = null,
    /// A split GGUF's first part, whose metadata the header's keys point into.
    meta_prefix: ?[]u8 = null,
    /// A Hugging Face folder's tensor names and keys, which the header points into.
    hf_arena: ?*std.heap.ArenaAllocator = null,
    /// A split GGUF's later parts' headers, which the combined header points into.
    part_prefixes: ?[][]u8 = null,

    pub fn deinit(self: *ModelState, gpa: std.mem.Allocator) void {
        self.model.deinit(gpa);
        if (self.gguf_header) |*h| h.deinit(gpa);
        if (self.st_header) |*h| h.deinit();
        gpa.free(self.prefix);
        if (self.meta_prefix) |p|
        {
            gpa.free(p);
        }
        if (self.hf_arena) |a|
        {
            a.deinit();
            gpa.destroy(a);
        }
        if (self.part_prefixes) |ps|
        {
            for (ps) |p|
            {
                gpa.free(p);
            }
            gpa.free(ps);
        }
    }
};

/// Reads a GGUF header from the start of `file`, reading more until it fits.
pub fn readGgufHeader(gpa: std.mem.Allocator, file: File) !struct { h: gguf.Header, prefix: []u8 } {
    var want: u64 = 4 << 20;
    while (true) {
        const n = @min(want, file.bytes);
        const prefix = try gpa.alloc(u8, @intCast(n));
        try file.readAt(0, prefix);
        const h = gguf.parse(gpa, prefix, file.bytes) catch |err| {
            gpa.free(prefix);
            if (err == error.Truncated and n < file.bytes) {
                want *= 4;
                continue;
            }
            return err;
        };
        return .{ .h = h, .prefix = prefix };
    }
}

/// The path of part `part` of the split GGUF that `path` belongs to (`...-00002-of-00002.gguf`).
pub fn splitPart(gpa: std.mem.Allocator, path: []const u8, part: u32) ![:0]u8 {
    const at = std.mem.lastIndexOf(u8, path, "-of-") orelse return error.NotSplitName;
    if (at < 5)
    {
        return error.NotSplitName;
    }
    const out = try gpa.dupeSentinel(u8, path, 0);
    _ = std.fmt.bufPrint(out[at - 5 .. at], "{d:0>5}", .{part}) catch return error.NotSplitName;
    return out;
}

/// True if `name` is a later part of a split GGUF, which its first part names.
pub fn laterSplitPart(name: []const u8) bool
{
    if (!std.mem.endsWith(u8, name, ".gguf") or name.len < "-00002-of-00002.gguf".len)
    {
        return false;
    }
    const tail = name[name.len - "-00002-of-00002.gguf".len ..];
    if (tail[0] != '-' or !std.mem.eql(u8, tail[6..10], "-of-"))
    {
        return false;
    }
    const part = std.fmt.parseInt(u32, tail[1..6], 10) catch return false;
    _ = std.fmt.parseInt(u32, tail[10..15], 10) catch return false;
    return part > 1;
}

/// The part count if `path` names the first part of a split GGUF (`...-00001-of-00003.gguf`).
pub fn splitCount(path: []const u8) ?u32
{
    const name = std.fs.path.basename(path);
    if (!std.mem.endsWith(u8, name, ".gguf") or name.len < "-00001-of-00002.gguf".len)
    {
        return null;
    }
    const tail = name[name.len - "-00001-of-00002.gguf".len ..];
    if (!std.mem.startsWith(u8, tail, "-00001-of-"))
    {
        return null;
    }
    const n = std.fmt.parseInt(u32, tail[10..15], 10) catch return null;
    return if (n >= 2) n else null;
}

/// llama.cpp splits a large GGUF so that the first part holds the metadata and
/// later parts the tensors. Given the part holding every tensor, adds the
/// first part's keys to `h`; the engine then reads weights from this one file.
fn addSplitMetadata(gpa: std.mem.Allocator, path: []const u8, h: *gguf.Header) !?[]u8 {
    const count = h.getInt("split.count") orelse return null;
    if (count < 2 or h.getString("general.architecture") != null)
    {
        return null;
    }
    if (h.getInt("split.tensors.count")) |all|
    {
        if (all != h.tensors.len)
        {
            std.debug.print("{s}: holds {d} of the model's {d} tensors; the engine needs them all in one part\n", .{ path, h.tensors.len, all });
            return error.SplitTensors;
        }
    }
    const first = try splitPart(gpa, path, 1);
    defer gpa.free(first);
    const f = try File.openSingle(first);
    defer f.close();
    var meta = try readGgufHeader(gpa, f);
    defer meta.h.deinit(gpa);
    errdefer gpa.free(meta.prefix);
    if (meta.h.tensors.len != 0)
    {
        return error.SplitTensors;
    }
    const kvs = try gpa.alloc(gguf.KV, meta.h.kvs.len + h.kvs.len);
    @memcpy(kvs[0..meta.h.kvs.len], meta.h.kvs);
    @memcpy(kvs[meta.h.kvs.len..], h.kvs);
    gpa.free(h.kvs);
    h.kvs = kvs;
    return meta.prefix;
}

/// Reads as much of the file start as the header needs and builds the model.
/// For a split GGUF, `path` names the part with the tensors.
pub fn openModel(gpa: std.mem.Allocator, path: []const u8, file: File, config_path: ?[]const u8) !ModelState {
    if (file.shards.len > 0 and !file.isFolder())
    {
        return openSplitGguf(gpa, file);
    }
    if (file.shards.len > 0)
    {
        const hf = try hf_model.open(gpa, path, file);
        return .{ .kind = hf.kind, .model = hf.model, .prefix = try gpa.alloc(u8, 0), .gguf_header = hf.header, .hf_arena = hf.arena };
    }
    var magic: [8]u8 = undefined;
    try file.readAt(0, &magic);
    if (std.mem.eql(u8, magic[0..4], "GGUF")) {
        var got = try readGgufHeader(gpa, file);
        errdefer gpa.free(got.prefix);
        errdefer got.h.deinit(gpa);
        if (got.h.tensors.len == 0 and (got.h.getInt("split.count") orelse 1) > 1)
        {
            std.debug.print("{s} is the metadata part of a split GGUF; pass the part with the tensors\n", .{path});
            return error.SplitTensors;
        }
        const meta = try addSplitMetadata(gpa, path, &got.h);
        errdefer if (meta) |p| gpa.free(p);
        return .{ .kind = "GGUF", .model = try loader.Model.fromGguf(gpa, got.h), .prefix = got.prefix, .gguf_header = got.h, .meta_prefix = meta };
    }
    const n = safetensors.headerBytes(&magic);
    if (n > file.bytes) return error.UnknownFormat;
    const prefix = try gpa.alloc(u8, @intCast(n));
    errdefer gpa.free(prefix);
    try file.readAt(0, prefix);
    var h = try safetensors.parse(gpa, prefix, file.bytes);
    errdefer h.deinit();
    const config = try readWhole(gpa, config_path orelse {
        std.debug.print("safetensors checkpoints need --config config.json\n", .{});
        return error.MissingConfig;
    });
    defer gpa.free(config);
    return .{ .kind = "safetensors (ModelOpt NVFP4)", .model = try loader.Model.fromSafetensors(gpa, h, config), .prefix = prefix, .st_header = h };
}

/// A GGUF split over parts as one header: the first part's keys, and every part's
/// tensors at their offsets in the parts' shared offset space.
fn openSplitGguf(gpa: std.mem.Allocator, file: File) !ModelState {
    const n = file.shards.len;
    const prefixes = try gpa.alloc([]u8, n);
    defer gpa.free(prefixes);
    var got: usize = 0;
    defer for (prefixes[0..got]) |p|
    {
        gpa.free(p);
    };
    var headers: std.ArrayList(gguf.Header) = .empty;
    defer
    {
        for (headers.items) |*h|
        {
            h.deinit(gpa);
        }
        headers.deinit(gpa);
    }
    var kv_count: usize = 0;
    var tensor_count: usize = 0;
    for (file.shards) |sh|
    {
        const part: File = .{ .fd = sh.fd, .bytes = sh.bytes };
        const r = try readGgufHeader(gpa, part);
        prefixes[got] = r.prefix;
        got += 1;
        try headers.append(gpa, r.h);
        kv_count += r.h.kvs.len;
        tensor_count += r.h.tensors.len;
    }
    const first = headers.items[0];
    if (first.getString("general.architecture") == null or (first.getInt("split.count") orelse 0) != n)
    {
        return error.BadSplit;
    }
    if (first.getInt("split.tensors.count")) |all|
    {
        if (all != tensor_count)
        {
            return error.BadSplit;
        }
    }
    const kvs = try gpa.alloc(gguf.KV, kv_count);
    errdefer gpa.free(kvs);
    const tensors = try gpa.alloc(gguf.TensorInfo, tensor_count);
    errdefer gpa.free(tensors);
    var k: usize = 0;
    var t: usize = 0;
    for (headers.items, 0..) |h, i|
    {
        @memcpy(kvs[k..][0..h.kvs.len], h.kvs);
        k += h.kvs.len;
        for (h.tensors) |ti|
        {
            tensors[t] = ti;
            tensors[t].offset += shardBase(i);
            t += 1;
        }
    }
    const h: gguf.Header = .{ .version = first.version, .kvs = kvs, .tensors = tensors, .alignment = first.alignment, .data_offset = first.data_offset };
    const model = try loader.Model.fromGguf(gpa, h);
    const rest = try gpa.dupe([]u8, prefixes[1..]);
    const prefix = prefixes[0];
    got = 0;
    return .{ .kind = "GGUF (split)", .model = model, .prefix = prefix, .gguf_header = h, .part_prefixes = rest };
}

pub fn describe(m: loader.Model, path: []const u8, kind: []const u8) void {
    // The first layer with experts: leading dense layers (DeepSeek, GLM) have none.
    var layer: u32 = 0;
    while (layer + 1 < m.layers and m.weight(layer, .gate, 0).parts[0].len == 0)
    {
        layer += 1;
    }
    var expert_bytes: u64 = 0;
    for ([_]loader.Projection{ .gate, .up, .down }) |p|
    {
        for (m.weight(layer, p, 0).parts) |r|
        {
            expert_bytes += r.len;
        }
    }
    std.debug.print("{s}: {s}, {d} layers x {d} experts, d_model {d}, d_ff {d}; gate/up/down {t}/{t}/{t}; {d:.2} MB per expert per layer\n", .{
        std.fs.path.basename(path), kind, m.layers, m.experts, m.d_model, m.d_ff,
        m.weight(layer, .gate, 0).format, m.weight(layer, .up, 0).format, m.weight(layer, .down, 0).format, @as(f64, @floatFromInt(expert_bytes)) / 1e6,
    });
}

/// One file of a model: the file itself, or one shard of a folder.
const Piece = struct { path: [:0]const u8, fd: File.Fd, bytes: u64, base: u64, made: bool = false };

fn pieceAt(file: File, path: [:0]const u8, offset: u64) !struct { piece: Piece, index: usize } {
    if (file.shards.len == 0)
    {
        return .{ .piece = .{ .path = path, .fd = file.fd, .bytes = file.bytes, .base = 0 }, .index = 0 };
    }
    const i = shardOf(offset);
    if (i == file.shards.len and file.made != null)
    {
        return .{ .piece = .{ .path = path, .fd = file.fd, .bytes = 0, .base = shardBase(i), .made = true }, .index = i };
    }
    if (i >= file.shards.len)
    {
        return error.ReadFailed;
    }
    const sh = file.shards[i];
    return .{ .piece = .{ .path = sh.path, .fd = sh.fd, .bytes = sh.bytes, .base = shardBase(i) }, .index = i };
}

fn openReader(path: [:0]const u8, region: []u8, info: *ReaderInfo) !*Reader {
    var r: ?*Reader = null;
    const ropts: ReaderOpts = .{ .queue_depth = 16, .block_bytes = 1 << 20, .sqpoll = 0 };
    const rc = tf_reader_open(&r, path, &ropts, region.ptr, region.len);
    if (rc != 0) {
        std.debug.print("tf_reader_open {s}: error {d}\n", .{ path, -rc });
        return error.ReaderOpenFailed;
    }
    tf_reader_get_info(r.?, info);
    if (alignment % info.dio_offset_align != 0 or alignment % info.dio_mem_align != 0)
    {
        tf_reader_close(r.?);
        return error.UnsupportedAlignment;
    }
    return r.?;
}

/// Reads go in pieces this long, so a load can say how far it is.
const read_piece = 64 << 20;

/// Print `load: N%` lines as plans are read, for the dashboard's loading bar.
pub var show_load = false;
/// What the load will read in all, and how much it has.
pub var load_total: u64 = 0;
var load_done: u64 = 0;

/// What a `load: N%` line starts with.
pub const load_prefix = "load: ";

fn countLoad(bytes: u64) void
{
    if (!show_load or load_total == 0)
    {
        return;
    }
    const before = load_done * 100 / load_total;
    load_done += bytes;
    const now = @min(100, load_done * 100 / load_total);
    if (now > before)
    {
        std.debug.print(load_prefix ++ "{d}%\n", .{now});
    }
}

/// Reads every span of `plan` into `region` through io_uring O_DIRECT; a span
/// that runs into the last partial block of its file reads that tail with a
/// plain pread instead. A folder's shards each get a reader when first read.
pub fn readPlan(path: [:0]const u8, file: File, plan: loader.Plan, region: []align(4096) u8) !ReaderInfo {
    var readers: [max_shards + 1]?*Reader = @splat(null);
    defer for (readers) |r|
    {
        if (r) |x|
        {
            tf_reader_close(x);
        }
    };
    var info: ReaderInfo = std.mem.zeroes(ReaderInfo);
    for (plan.spans) |s| {
        const at = try pieceAt(file, path, s.file_offset);
        const pc = at.piece;
        if (pc.made)
        {
            try file.readAt(s.file_offset, region[@intCast(s.mem_offset)..][0..@intCast(s.len)]);
            countLoad(s.len);
            continue;
        }
        const r = readers[at.index] orelse blk: {
            readers[at.index] = try openReader(pc.path, region, &info);
            break :blk readers[at.index].?;
        };
        const local = s.file_offset - pc.base;
        const direct_end = std.mem.alignBackward(u64, pc.bytes, alignment);
        const dst = region[@intCast(s.mem_offset)..][0..@intCast(s.len)];
        const direct = @min(s.len, direct_end -| local);
        var at_byte: u64 = 0;
        while (at_byte < direct)
        {
            const n = @min(read_piece, direct - at_byte);
            const e = tf_reader_read(r, local + at_byte, @intCast(n), dst.ptr + @as(usize, @intCast(at_byte)), null, null, 0);
            if (e != 0) {
                std.debug.print("tf_reader_read {s} at {d}: error {d}\n", .{ pc.path, local + at_byte, -e });
                return error.ReadFailed;
            }
            at_byte += n;
            countLoad(n);
        }
        if (direct < s.len and local + direct < pc.bytes) {
            const tail_end = @min(local + s.len, pc.bytes);
            try readFdAt(pc.fd, local + direct, dst[@intCast(direct)..][0..@intCast(tail_end - local - direct)]);
        }
        countLoad(s.len - direct);
    }
    info.file_bytes = file.bytes;
    return info;
}

/// Reads single byte ranges into a fixed memory region through the io_uring
/// O_DIRECT reader (TASK-11's expert cache), widening each to whole blocks.
pub const DirectSource = struct {
    path: [:0]const u8,
    file: File,
    region: []u8,
    /// One per file; a folder's shards are opened when first read.
    readers: [max_shards + 1]?*Reader = @splat(null),

    pub fn open(path: [:0]const u8, file: File, region: []u8) !DirectSource
    {
        var self: DirectSource = .{ .path = path, .file = file, .region = region };
        var info: ReaderInfo = undefined;
        self.readers[0] = try openReader(if (file.shards.len > 0) file.shards[0].path else path, region, &info);
        return self;
    }

    pub fn close(self: *DirectSource) void
    {
        for (self.readers) |r|
        {
            if (r) |x|
            {
                tf_reader_close(x);
            }
        }
    }

    /// A range needs this many bytes beyond its length in `dst`.
    pub const pad = 2 * alignment;

    pub fn read(ctx: *anyopaque, r: loader.Range, dst: []u8) anyerror!usize
    {
        const self: *DirectSource = @ptrCast(@alignCast(ctx));
        const at_piece = try pieceAt(self.file, self.path, r.offset);
        const pc = at_piece.piece;
        if (pc.made)
        {
            try self.file.readAt(r.offset, dst[0..@intCast(r.len)]);
            return 0;
        }
        const local = r.offset - pc.base;
        const start = std.mem.alignBackward(u64, local, alignment);
        const end = std.mem.alignForward(u64, local + r.len, alignment);
        const at: usize = @intCast(local - start);
        if (end > std.mem.alignBackward(u64, pc.bytes, alignment))
        {
            // The file's last partial block cannot be read directly.
            try readFdAt(pc.fd, local, dst[at..][0..@intCast(r.len)]);
            return at;
        }
        const reader = self.readers[at_piece.index] orelse blk: {
            var info: ReaderInfo = undefined;
            self.readers[at_piece.index] = try openReader(pc.path, self.region, &info);
            break :blk self.readers[at_piece.index].?;
        };
        const rc = tf_reader_read(reader, start, @intCast(end - start), dst.ptr, null, null, 0);
        if (rc != 0)
        {
            std.debug.print("tf_reader_read {s} at {d}: error {d}\n", .{ pc.path, start, -rc });
            return error.ReadFailed;
        }
        return at;
    }
};

/// Expert bytes checksummed so far and in all, read by other threads.
pub const IndexProgress = struct {
    done: std.atomic.Value(u64) = .init(0),
    total: std.atomic.Value(u64) = .init(0),
};

/// The experts one rank holds, for a share's index (TASK-55).
/// Owners per expert index, or per (layer, expert) (TASK-56).
pub const Owned = struct {
    owner: []const u8,
    rank: u8,
    /// Writes `.tfsum.next`, which a rebalance puts in place when it commits (TASK-57).
    next: bool = false,

    fn has(self: Owned, m: loader.Model, w: loader.ExpertWeight) bool
    {
        const k = if (self.owner.len > m.experts) w.layer * m.experts + w.expert else w.expert;
        return self.owner[k] == self.rank;
    }
};

/// Writes `path`.tfsum, the CRC32C of every expert weight (or only `only`'s), reading one stacked
/// tensor at a time. The index appears only once whole, so a half-written one is never loaded.
pub fn writeIndex(gpa: std.mem.Allocator, path: [:0]const u8, file: File, m: loader.Model, progress: ?*IndexProgress, only: ?Owned) !struct { weights: usize, bytes: u64, ns: u64 } {
    var total: u64 = 0;
    var kept: usize = 0;
    for (m.weights) |w|
    {
        if (only) |o|
        {
            if (!o.has(m, w))
            {
                continue;
            }
        }
        kept += 1;
        for (w.parts) |r|
        {
            total += r.len;
        }
    }
    if (progress) |p|
    {
        p.total.store(total, .monotonic);
        p.done.store(0, .monotonic);
    }
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try out.writer.print("tfsum 1 {d}\n", .{file.bytes});
    const start = nowNs();
    var read: u64 = 0;
    var group: usize = 0;
    var picked: std.ArrayList(loader.ExpertWeight) = .empty;
    defer picked.deinit(gpa);
    while (group < m.layers * 3) : (group += 1)
    {
        picked.clearRetainingCapacity();
        for (m.weights[group * m.experts ..][0..m.experts]) |w|
        {
            if (only == null or only.?.has(m, w))
            {
                try picked.append(gpa, w);
            }
        }
        const ws = picked.items;
        var plan = try loader.Plan.make(gpa, ws, alignment, max_gap, file.bytes);
        defer plan.deinit(gpa);
        if (plan.region_bytes > 0)
        {
            var arena = try Arena.init(@intCast(plan.region_bytes));
            defer arena.deinit();
            const region = arena.buf[0..@intCast(plan.region_bytes)];
            _ = try readPlan(path, file, plan, region);
            try loader.writeIndexLines(&out.writer, plan, region, ws);
        }
        read += plan.wanted_bytes;
        if (progress) |p|
        {
            p.done.store(read, .monotonic);
        }
    }
    const ext: []const u8 = if (only != null and only.?.next) ".tfsum.next" else ".tfsum";
    const sum_path = try std.fmt.allocPrintSentinel(gpa, "{s}{s}", .{ path, ext }, 0);
    defer gpa.free(sum_path);
    const tmp_path = try std.fmt.allocPrintSentinel(gpa, "{s}.tfsum.{d}.tmp", .{ path, plat.pid() }, 0); // a dashboard and agent may share a folder
    defer gpa.free(tmp_path);
    if (!plat.replaceFile(tmp_path, sum_path, out.written()))
    {
        plat.deleteFile(tmp_path);
        return error.CannotWriteIndex;
    }
    return .{ .weights = kept, .bytes = read, .ns = nowNs() - start };
}

pub fn nowNs() u64 {
    if (is_windows)
    {
        return win32.nowNs();
    }
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Appends a GGUF u64 key to raw metadata bytes.
fn appendU64Key(a: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, v: u64) !void
{
    try out.appendSlice(a, std.mem.asBytes(&@as(u64, key.len)));
    try out.appendSlice(a, key);
    try out.appendSlice(a, std.mem.asBytes(&@as(u32, 10)));
    try out.appendSlice(a, std.mem.asBytes(&v));
}

/// One part of a split GGUF made from `file`: the metadata `kv` (count `n_kv`), then `tensors` and their bytes.
fn testPart(a: std.mem.Allocator, file: []const u8, h: gguf.Header, kv: []const u8, n_kv: u64, tensors: []const gguf.TensorInfo) ![]u8
{
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "GGUF");
    try out.appendSlice(a, std.mem.asBytes(&@as(u32, 3)));
    try out.appendSlice(a, std.mem.asBytes(&@as(u64, tensors.len)));
    try out.appendSlice(a, std.mem.asBytes(&n_kv));
    try out.appendSlice(a, kv);
    var rel: u64 = 0;
    for (tensors) |t|
    {
        try out.appendSlice(a, std.mem.asBytes(&@as(u64, t.name.len)));
        try out.appendSlice(a, t.name);
        try out.appendSlice(a, std.mem.asBytes(&t.ndim));
        for (t.dims[0..t.ndim]) |d|
        {
            try out.appendSlice(a, std.mem.asBytes(&d));
        }
        try out.appendSlice(a, std.mem.asBytes(&t.ggml_type));
        try out.appendSlice(a, std.mem.asBytes(&rel));
        rel = std.mem.alignForward(u64, rel + t.bytes, h.alignment);
    }
    try out.appendNTimes(a, 0, @intCast(std.mem.alignForward(u64, out.items.len, h.alignment) - out.items.len));
    for (tensors) |t|
    {
        try out.appendSlice(a, file[@intCast(t.offset)..][0..@intCast(t.bytes)]);
        try out.appendNTimes(a, 0, @intCast(std.mem.alignForward(u64, out.items.len, h.alignment) - out.items.len));
    }
    return out.items;
}

test "a GGUF split over two parts opens from its first part as one model" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const file = @embedFile("quant_tiny.gguf");
    var h = try gguf.parse(gpa, file, file.len);
    defer h.deinit(gpa);
    var whole = try loader.Model.fromGguf(gpa, h);
    defer whole.deinit(gpa);

    // As llama.cpp's gguf-split writes it: the first part has the metadata and the first tensors.
    const table = @intFromPtr(h.tensors[0].name.ptr) - @intFromPtr(file.ptr) - 8;
    const half = h.tensors.len / 2;
    var kv1: std.ArrayList(u8) = .empty;
    try kv1.appendSlice(a, file[24..table]);
    try appendU64Key(a, &kv1, "split.no", 0);
    try appendU64Key(a, &kv1, "split.count", 2);
    try appendU64Key(a, &kv1, "split.tensors.count", h.tensors.len);
    var kv2: std.ArrayList(u8) = .empty;
    try appendU64Key(a, &kv2, "split.no", 1);
    try appendU64Key(a, &kv2, "split.count", 2);
    try appendU64Key(a, &kv2, "split.tensors.count", h.tensors.len);
    const parts = [_][]u8{
        try testPart(a, file, h, kv1.items, h.kvs.len + 3, h.tensors[0..half]),
        try testPart(a, file, h, kv2.items, 3, h.tensors[half..]),
    };

    const tmp = if (is_windows) plat.env("TEMP") orelse return error.SkipZigTest else "/tmp";
    var paths: [2][:0]u8 = undefined;
    for (&paths, parts, 1..) |*p, bytes, i|
    {
        p.* = try std.fmt.allocPrintSentinel(a, "{s}/tf-split-test-{d:0>5}-of-00002.gguf", .{ tmp, i }, 0);
        try plat.writeFile(p.*, bytes);
    }
    defer for (paths) |p|
    {
        plat.deleteFile(p);
    };
    try std.testing.expectEqual(@as(?u32, 2), splitCount(paths[0]));
    try std.testing.expectEqual(@as(?u32, null), splitCount(paths[1]));
    try std.testing.expect(laterSplitPart(std.fs.path.basename(paths[1])));
    try std.testing.expect(!laterSplitPart(std.fs.path.basename(paths[0])));

    const f = try File.open(paths[0]);
    defer f.close();
    try std.testing.expectEqual(@as(usize, 2), f.shards.len);
    try std.testing.expect(!f.isFolder());
    var state = try openModel(gpa, paths[0], f, null);
    defer state.deinit(gpa);
    try std.testing.expectEqual(whole.weights.len, state.model.weights.len);
    var later = false;
    for (whole.weights, state.model.weights) |w0, w1|
    {
        for (w0.parts, w1.parts) |r0, r1|
        {
            try std.testing.expectEqual(r0.len, r1.len);
            if (r1.len == 0)
            {
                continue;
            }
            later = later or shardOf(r1.offset) == 1;
            const got = try a.alloc(u8, @intCast(r1.len));
            try f.readAt(r1.offset, got);
            try std.testing.expectEqualSlices(u8, file[@intCast(r0.offset)..][0..@intCast(r0.len)], got);
        }
    }
    try std.testing.expect(later); // some experts are in the second part
}
