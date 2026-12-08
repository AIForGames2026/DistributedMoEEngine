//! Model shares (TASK-55): a node keeps only its share of a model, as sparse
//! files at the model's own byte offsets, so the loader's read plans work unchanged.
//!
//! Beside the model sits `{model}.share`, the share record: where the model came
//! from, each file's size and published hash, and the pieces this node holds:
//!
//!   tfshare 1
//!   model NAME
//!   repo OWNER/NAME
//!   revision COMMIT
//!   rank R RANKS
//!   file I NAME BYTES HASH        (HASH is sha256:HEX, or git:HEX for a small file)
//!   piece I OFFSET LEN SHA256     (- until the piece is hashed)
//!   state fetching|fetched|verified
//!
//! No machine holds a whole file, so the whole file's SHA-256 is computed by a
//! relay: each node continues the hash over the bytes it holds and passes on the
//! hash's state (`encodeState`), until the last node finishes it.
const std = @import("std");
const c = std.c;
const linux = std.os.linux;
const is_windows = @import("builtin").os.tag == .windows;
const win32 = @import("win32.zig");

pub const Sha256 = std.crypto.hash.sha2.Sha256;

/// The hash's state as text: its eight words, the bytes hashed so far, and any partial block.
pub fn encodeState(h: Sha256, out: *[state_text_max]u8) []const u8
{
    var words: [32]u8 = undefined;
    for (h.s, 0..) |w, i|
    {
        std.mem.writeInt(u32, words[i * 4 ..][0..4], w, .big);
    }
    const partial = h.buf[0..@intCast(h.total_len % 64)];
    return std.fmt.bufPrint(out, "{x} {d} {x}", .{ &words, h.total_len, partial }) catch unreachable;
}

pub const state_text_max = 64 + 1 + 20 + 1 + 128;

pub fn decodeState(text: []const u8) !Sha256
{
    var it = std.mem.tokenizeScalar(u8, text, ' ');
    const words_hex = it.next() orelse return error.BadState;
    const total = std.fmt.parseInt(u64, it.next() orelse return error.BadState, 10) catch return error.BadState;
    const partial_hex = it.next() orelse "";
    if (it.next() != null or words_hex.len != 64 or partial_hex.len != (total % 64) * 2)
    {
        return error.BadState;
    }
    var words: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&words, words_hex) catch return error.BadState;
    var h = Sha256.init(.{});
    for (&h.s, 0..) |*w, i|
    {
        w.* = std.mem.readInt(u32, words[i * 4 ..][0..4], .big);
    }
    _ = std.fmt.hexToBytes(h.buf[0..@intCast(total % 64)], partial_hex) catch return error.BadState;
    h.buf_len = @intCast(total % 64);
    h.total_len = total;
    return h;
}

pub const Hash = union(enum) {
    sha256: [32]u8,
    /// A small file's git blob id, which is all Hugging Face publishes for it.
    git: [20]u8,

    pub fn parse(text: []const u8) !Hash
    {
        if (std.mem.startsWith(u8, text, "sha256:") and text.len == 7 + 64)
        {
            var h: [32]u8 = undefined;
            _ = std.fmt.hexToBytes(&h, text[7..]) catch return error.BadHash;
            return .{ .sha256 = h };
        }
        if (std.mem.startsWith(u8, text, "git:") and text.len == 4 + 40)
        {
            var h: [20]u8 = undefined;
            _ = std.fmt.hexToBytes(&h, text[4..]) catch return error.BadHash;
            return .{ .git = h };
        }
        return error.BadHash;
    }

    pub fn format(self: Hash, w: *std.Io.Writer) std.Io.Writer.Error!void
    {
        switch (self)
        {
            .sha256 => |h| try w.print("sha256:{x}", .{&h}),
            .git => |h| try w.print("git:{x}", .{&h}),
        }
    }

    /// True if `bytes`, a whole file, has this hash.
    pub fn matches(self: Hash, bytes: []const u8) bool
    {
        switch (self)
        {
            .sha256 => |want|
            {
                var got: [32]u8 = undefined;
                Sha256.hash(bytes, &got, .{});
                return std.mem.eql(u8, &got, &want);
            },
            .git => |want|
            {
                return std.mem.eql(u8, &gitBlobId(bytes), &want);
            },
        }
    }
};

/// git's id for a file: the SHA-1 of "blob LEN\0" and the bytes.
pub fn gitBlobId(bytes: []const u8) [20]u8
{
    var h = std.crypto.hash.Sha1.init(.{});
    var head: [32]u8 = undefined;
    h.update(std.fmt.bufPrint(&head, "blob {d}\x00", .{bytes.len}) catch unreachable);
    h.update(bytes);
    var out: [20]u8 = undefined;
    h.final(&out);
    return out;
}

pub const State = enum { fetching, fetched, verified };

pub const FileEntry = struct { name: []const u8, bytes: u64, hash: Hash };

pub const Piece = struct {
    file: u32,
    offset: u64,
    len: u64,
    sha256: ?[32]u8 = null,
};

/// A share record; its strings point into the text it was parsed from, or the caller's.
pub const Record = struct {
    model: []const u8,
    repo: []const u8,
    revision: []const u8,
    rank: u16,
    ranks: u16,
    files: []FileEntry,
    pieces: []Piece,
    state: State,
    /// The owner of each (layer, expert) the share was made for (TASK-56), as `placement.encodeOwners`
    /// writes them; empty in older records, made for the even split.
    owners: []const u8 = "",
    /// Parts of the model's n-gram tables this rank also holds: offset in the model, and length.
    tables: []const [2]u64 = &.{},

    pub fn parse(a: std.mem.Allocator, text: []const u8) !Record
    {
        var lines = std.mem.tokenizeAny(u8, text, "\r\n");
        if (!std.mem.eql(u8, lines.next() orelse "", "tfshare 1"))
        {
            return error.BadRecord;
        }
        var r: Record = .{ .model = "", .repo = "", .revision = "", .rank = 0, .ranks = 0, .files = &.{}, .pieces = &.{}, .state = .fetching };
        var files: std.ArrayList(FileEntry) = .empty;
        var pieces: std.ArrayList(Piece) = .empty;
        var held_tables: std.ArrayList([2]u64) = .empty;
        while (lines.next()) |line|
        {
            var w = std.mem.tokenizeScalar(u8, line, ' ');
            const key = w.next() orelse continue;
            if (std.mem.eql(u8, key, "model"))
            {
                r.model = w.next() orelse return error.BadRecord;
            }
            else if (std.mem.eql(u8, key, "repo"))
            {
                r.repo = w.next() orelse return error.BadRecord;
            }
            else if (std.mem.eql(u8, key, "revision"))
            {
                r.revision = w.next() orelse return error.BadRecord;
            }
            else if (std.mem.eql(u8, key, "rank"))
            {
                r.rank = try num(u16, w.next());
                r.ranks = try num(u16, w.next());
            }
            else if (std.mem.eql(u8, key, "file"))
            {
                const i = try num(u32, w.next());
                if (i != files.items.len)
                {
                    return error.BadRecord;
                }
                const name = w.next() orelse return error.BadRecord;
                const bytes = try num(u64, w.next());
                try files.append(a, .{ .name = name, .bytes = bytes, .hash = try Hash.parse(w.next() orelse "") });
            }
            else if (std.mem.eql(u8, key, "piece"))
            {
                var p: Piece = .{ .file = try num(u32, w.next()), .offset = try num(u64, w.next()), .len = try num(u64, w.next()) };
                const h = w.next() orelse return error.BadRecord;
                if (!std.mem.eql(u8, h, "-"))
                {
                    var d: [32]u8 = undefined;
                    if (h.len != 64)
                    {
                        return error.BadRecord;
                    }
                    _ = std.fmt.hexToBytes(&d, h) catch return error.BadRecord;
                    p.sha256 = d;
                }
                try pieces.append(a, p);
            }
            else if (std.mem.eql(u8, key, "table"))
            {
                const at = try num(u64, w.next());
                try held_tables.append(a, .{ at, try num(u64, w.next()) });
            }
            else if (std.mem.eql(u8, key, "owners"))
            {
                r.owners = w.next() orelse return error.BadRecord;
            }
            else if (std.mem.eql(u8, key, "state"))
            {
                r.state = std.meta.stringToEnum(State, w.next() orelse "") orelse return error.BadRecord;
            }
        }
        r.files = files.items;
        r.pieces = pieces.items;
        r.tables = held_tables.items;
        for (r.pieces) |p|
        {
            if (p.file >= r.files.len or p.offset > r.files[p.file].bytes or p.len > r.files[p.file].bytes - p.offset)
            {
                return error.BadRecord;
            }
        }
        if (r.model.len == 0 or r.files.len == 0 or r.ranks == 0 or r.rank >= r.ranks)
        {
            return error.BadRecord;
        }
        return r;
    }

    pub fn write(self: Record, w: *std.Io.Writer) !void
    {
        try w.print("tfshare 1\nmodel {s}\nrepo {s}\nrevision {s}\nrank {d} {d}\n", .{ self.model, self.repo, self.revision, self.rank, self.ranks });
        for (self.files, 0..) |f, i|
        {
            try w.print("file {d} {s} {d} {f}\n", .{ i, f.name, f.bytes, f.hash });
        }
        for (self.pieces) |p|
        {
            try w.print("piece {d} {d} {d} ", .{ p.file, p.offset, p.len });
            if (p.sha256) |h|
            {
                try w.print("{x}\n", .{&h});
            }
            else
            {
                try w.writeAll("-\n");
            }
        }
        if (self.owners.len > 0)
        {
            try w.print("owners {s}\n", .{self.owners});
        }
        for (self.tables) |t|
        {
            try w.print("table {d} {d}\n", .{ t[0], t[1] });
        }
        try w.print("state {t}\n", .{self.state});
    }

    /// Bytes of the pieces this node holds.
    pub fn heldBytes(self: Record) u64
    {
        var n: u64 = 0;
        for (self.pieces) |p|
        {
            n += p.len;
        }
        return n;
    }

    /// True if the pieces of file `file` cover [offset, offset + len).
    pub fn covers(self: Record, file: u32, offset: u64, len: u64) bool
    {
        var at = offset;
        const end = offset + len;
        while (at < end)
        {
            var next = at;
            for (self.pieces) |p|
            {
                if (p.file == file and p.offset <= at and p.offset + p.len > at)
                {
                    next = @max(next, p.offset + p.len);
                }
            }
            if (next == at)
            {
                return false;
            }
            at = next;
        }
        return true;
    }
};

fn num(comptime T: type, text: ?[]const u8) !T
{
    return std.fmt.parseInt(T, text orelse return error.BadRecord, 10) catch error.BadRecord;
}

/// A file of a share, written at offsets; what is never written stays a hole.
pub const SparseFile = struct {
    fd: Fd,

    pub const Fd = if (is_windows) win32.HANDLE else c.fd_t;

    /// Opens `path` for writing, creating it sparse at `bytes` if it is missing or another size.
    pub fn open(path: [:0]const u8, bytes: u64) !SparseFile
    {
        if (is_windows)
        {
            var wide: [1024:0]u16 = undefined;
            const w = win32.widePath(path, &wide) orelse return error.BadPath;
            const h = win32.CreateFileW(w, win32.GENERIC_READ | win32.GENERIC_WRITE, win32.FILE_SHARE_READ | 0x2, null, win32.OPEN_ALWAYS, win32.FILE_ATTRIBUTE_NORMAL, null);
            if (h == win32.INVALID_HANDLE_VALUE)
            {
                return error.CannotCreate;
            }
            errdefer _ = win32.CloseHandle(h);
            var ret: win32.DWORD = 0;
            if (win32.DeviceIoControl(h, win32.FSCTL_SET_SPARSE, null, 0, null, 0, &ret, null) == 0)
            {
                return error.CannotMakeSparse;
            }
            var size: i64 = 0;
            if (win32.GetFileSizeEx(h, &size) == 0)
            {
                return error.CannotCreate;
            }
            if (@as(u64, @intCast(size)) != bytes)
            {
                var info: win32.FILE_END_OF_FILE_INFO = .{ .end = @intCast(bytes) };
                if (win32.SetFileInformationByHandle(h, win32.FileEndOfFileInfo, &info, @sizeOf(win32.FILE_END_OF_FILE_INFO)) == 0)
                {
                    return error.CannotSize;
                }
            }
            return .{ .fd = h };
        }
        const fd = c.open(path, .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true }, @as(c.mode_t, 0o644));
        if (fd < 0)
        {
            return error.CannotCreate;
        }
        errdefer _ = c.close(fd);
        const end = c.lseek(fd, 0, c.SEEK.END);
        if (end < 0)
        {
            return error.CannotCreate;
        }
        if (@as(u64, @intCast(end)) != bytes and c.ftruncate(fd, @intCast(bytes)) != 0)
        {
            return error.CannotSize;
        }
        return .{ .fd = fd };
    }

    pub fn close(self: SparseFile) void
    {
        if (is_windows)
        {
            _ = win32.CloseHandle(self.fd);
            return;
        }
        _ = c.close(self.fd);
    }

    pub fn writeAt(self: SparseFile, offset: u64, bytes: []const u8) !void
    {
        var done: usize = 0;
        while (done < bytes.len)
        {
            const at = offset + done;
            const chunk = bytes[done..][0..@min(bytes.len - done, 1 << 30)];
            if (is_windows)
            {
                var ov: win32.OVERLAPPED = .{ .offset = @truncate(at), .offset_high = @intCast(at >> 32) };
                var n: win32.DWORD = 0;
                if (win32.WriteFile(self.fd, chunk.ptr, @intCast(chunk.len), &n, &ov) == 0 or n == 0)
                {
                    return error.WriteFailed;
                }
                done += n;
                continue;
            }
            const n = c.pwrite(self.fd, chunk.ptr, chunk.len, @intCast(at));
            if (n <= 0)
            {
                return error.WriteFailed;
            }
            done += @intCast(n);
        }
    }

    pub fn readAt(self: SparseFile, offset: u64, dst: []u8) !void
    {
        var done: usize = 0;
        while (done < dst.len)
        {
            if (is_windows)
            {
                const got = win32.readAt(self.fd, offset + done, dst[done..]) orelse return error.ShortRead;
                if (got == 0)
                {
                    return error.ShortRead;
                }
                done += got;
                continue;
            }
            const n = c.pread(self.fd, dst[done..].ptr, dst.len - done, @intCast(offset + done));
            if (n <= 0)
            {
                return error.ShortRead;
            }
            done += @intCast(n);
        }
    }

    /// Flushes what was written to the disk.
    pub fn sync(self: SparseFile) void
    {
        if (is_windows)
        {
            _ = win32.FlushFileBuffers(self.fd);
            return;
        }
        _ = c.fsync(self.fd);
    }

    /// Frees [offset, offset + len) on disk, leaving a hole that reads as zeros (TASK-57).
    pub fn punch(self: SparseFile, offset: u64, len: u64) !void
    {
        if (len == 0)
        {
            return;
        }
        if (is_windows)
        {
            var info: win32.FILE_ZERO_DATA_INFORMATION = .{ .offset = @intCast(offset), .beyond = @intCast(offset + len) };
            var ret: win32.DWORD = 0;
            if (win32.DeviceIoControl(self.fd, win32.FSCTL_SET_ZERO_DATA, &info, @sizeOf(win32.FILE_ZERO_DATA_INFORMATION), null, 0, &ret, null) == 0)
            {
                return error.CannotPunch;
            }
            return;
        }
        const keep_size = 0x01;
        const punch_hole = 0x02;
        const r = linux.fallocate(self.fd, keep_size | punch_hole, @intCast(offset), @intCast(len));
        if (linux.errno(r) != .SUCCESS)
        {
            return error.CannotPunch;
        }
    }
};

/// A unit's key with this bit set is a file's header, or a small file whole; the file's index is below it.
pub const file_unit: u32 = 1 << 31;
pub const no_source: u16 = 0xFFFF;

pub const Range = struct { file: u32, offset: u64, len: u64 };

/// What a unit in a frame asks for.
pub const UnitKind = enum(u8) {
    /// Hash it and send the hash back (at a seal).
    hash = 0,
    /// Fetch it and check it against `sha256` (a move).
    fetch = 1,
    /// Free its bytes once the move is committed.
    drop = 2,
    /// Its hash, as a node answers a seal.
    hashed = 3,
};

/// The unit of transfer between nodes (TASK-57): one (layer, expert)'s bytes, or a file's header or small file.
pub const Unit = struct {
    key: u32,
    kind: UnitKind = .hash,
    /// The index of the source to try first, or `no_source`.
    from: u16 = no_source,
    sha256: [32]u8 = @splat(0),
    ranges: []const Range = &.{},

    pub fn bytes(self: Unit) u64
    {
        var n: u64 = 0;
        for (self.ranges) |r|
        {
            n += r.len;
        }
        return n;
    }
};

const unit_head = 4 + 2 + 2 + 1 + 3 + 32;
const range_bytes = 4 + 8 + 8;

/// Packs units into frames of at most `max` bytes each.
pub fn encodeUnits(a: std.mem.Allocator, units: []const Unit, max: usize) ![][]u8
{
    var frames: std.ArrayList([]u8) = .empty;
    var cur: std.ArrayList(u8) = .empty;
    for (units) |u|
    {
        const need = unit_head + range_bytes * u.ranges.len;
        if (need > max or u.ranges.len > 0xFFFF)
        {
            return error.UnitTooLarge;
        }
        if (cur.items.len + need > max)
        {
            try frames.append(a, try cur.toOwnedSlice(a));
        }
        var head: [unit_head]u8 = @splat(0);
        std.mem.writeInt(u32, head[0..4], u.key, .little);
        std.mem.writeInt(u16, head[4..6], u.from, .little);
        std.mem.writeInt(u16, head[6..8], @intCast(u.ranges.len), .little);
        head[8] = @intFromEnum(u.kind);
        @memcpy(head[12..44], &u.sha256);
        try cur.appendSlice(a, &head);
        for (u.ranges) |r|
        {
            var rb: [range_bytes]u8 = undefined;
            std.mem.writeInt(u32, rb[0..4], r.file, .little);
            std.mem.writeInt(u64, rb[4..12], r.offset, .little);
            std.mem.writeInt(u64, rb[12..20], r.len, .little);
            try cur.appendSlice(a, &rb);
        }
    }
    if (cur.items.len > 0)
    {
        try frames.append(a, try cur.toOwnedSlice(a));
    }
    return frames.items;
}

/// Reads the units packed in frames' bytes, appended one after another.
pub fn decodeUnits(a: std.mem.Allocator, bytes: []const u8) ![]Unit
{
    var out: std.ArrayList(Unit) = .empty;
    var at: usize = 0;
    while (at < bytes.len)
    {
        if (bytes.len - at < unit_head)
        {
            return error.BadUnits;
        }
        const h = bytes[at..][0..unit_head];
        if (h[8] > @intFromEnum(UnitKind.hashed))
        {
            return error.BadUnits;
        }
        var u: Unit = .{
            .key = std.mem.readInt(u32, h[0..4], .little),
            .from = std.mem.readInt(u16, h[4..6], .little),
            .kind = @enumFromInt(h[8]),
        };
        @memcpy(&u.sha256, h[12..44]);
        const n = std.mem.readInt(u16, h[6..8], .little);
        at += unit_head;
        if (bytes.len - at < range_bytes * @as(usize, n))
        {
            return error.BadUnits;
        }
        const ranges = try a.alloc(Range, n);
        for (ranges) |*r|
        {
            const rb = bytes[at..][0..range_bytes];
            r.* = .{ .file = std.mem.readInt(u32, rb[0..4], .little), .offset = std.mem.readInt(u64, rb[4..12], .little), .len = std.mem.readInt(u64, rb[12..20], .little) };
            at += range_bytes;
        }
        u.ranges = ranges;
        try out.append(a, u);
    }
    return out.items;
}

/// SHA-256 of a unit's ranges, read in order from open files.
pub fn hashUnit(files: []const SparseFile, u: Unit, buf: []u8) ![32]u8
{
    var h = Sha256.init(.{});
    for (u.ranges) |r|
    {
        if (r.file >= files.len)
        {
            return error.BadFile;
        }
        var at = r.offset;
        while (at < r.offset + r.len)
        {
            const n: usize = @intCast(@min(buf.len, r.offset + r.len - at));
            try files[r.file].readAt(at, buf[0..n]);
            h.update(buf[0..n]);
            at += n;
        }
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return d;
}

/// One file of a share as the dashboard keeps it, to plan transfers later.
pub const MapFile = struct {
    entry: FileEntry,
    /// Where it starts in the model's offset space; null for a small file every rank holds whole.
    base: ?u64,
    header: u64,
    /// Its path in the repository.
    path: []const u8,
};

pub const UnitHash = struct { key: u32, sha256: [32]u8 };

/// The dashboard's map of a share (TASK-57): its source, files, nodes in rank order, and every unit's hash.
///
///   tfmap 1
///   model NAME
///   repo OWNER/NAME
///   revision COMMIT
///   folder 0|1
///   nodes NAME...          (rank 1 first)
///   routes 1               (only if rank 0 was to hold no experts)
///   file NAME BYTES HASH BASE HEADER PATH   (BASE is - for a small file)
///   unit KEY SHA256
pub const Map = struct {
    model: []const u8,
    repo: []const u8,
    revision: []const u8,
    folder: bool,
    nodes: []const []const u8,
    files: []MapFile,
    /// Sorted by key.
    units: []UnitHash,
    /// Rank 0 only routes.
    routes: bool = false,

    pub fn parse(a: std.mem.Allocator, text: []const u8) !Map
    {
        var lines = std.mem.tokenizeAny(u8, text, "\r\n");
        if (!std.mem.eql(u8, lines.next() orelse "", "tfmap 1"))
        {
            return error.BadMap;
        }
        var m: Map = .{ .model = "", .repo = "", .revision = "", .folder = false, .nodes = &.{}, .files = &.{}, .units = &.{} };
        var nodes: std.ArrayList([]const u8) = .empty;
        var files: std.ArrayList(MapFile) = .empty;
        var units: std.ArrayList(UnitHash) = .empty;
        while (lines.next()) |line|
        {
            var w = std.mem.tokenizeScalar(u8, line, ' ');
            const key = w.next() orelse continue;
            if (std.mem.eql(u8, key, "model"))
            {
                m.model = w.next() orelse return error.BadMap;
            }
            else if (std.mem.eql(u8, key, "repo"))
            {
                m.repo = w.next() orelse return error.BadMap;
            }
            else if (std.mem.eql(u8, key, "revision"))
            {
                m.revision = w.next() orelse return error.BadMap;
            }
            else if (std.mem.eql(u8, key, "folder"))
            {
                m.folder = std.mem.eql(u8, w.next() orelse "", "1");
            }
            else if (std.mem.eql(u8, key, "routes"))
            {
                m.routes = std.mem.eql(u8, w.next() orelse "", "1");
            }
            else if (std.mem.eql(u8, key, "nodes"))
            {
                while (w.next()) |n|
                {
                    try nodes.append(a, n);
                }
            }
            else if (std.mem.eql(u8, key, "file"))
            {
                const name = w.next() orelse return error.BadMap;
                const bytes = num(u64, w.next()) catch return error.BadMap;
                const hash = Hash.parse(w.next() orelse "") catch return error.BadMap;
                const base_text = w.next() orelse return error.BadMap;
                const base: ?u64 = if (std.mem.eql(u8, base_text, "-")) null else num(u64, base_text) catch return error.BadMap;
                const header = num(u64, w.next()) catch return error.BadMap;
                const path = w.next() orelse return error.BadMap;
                try files.append(a, .{ .entry = .{ .name = name, .bytes = bytes, .hash = hash }, .base = base, .header = header, .path = path });
            }
            else if (std.mem.eql(u8, key, "unit"))
            {
                var u: UnitHash = .{ .key = num(u32, w.next()) catch return error.BadMap, .sha256 = undefined };
                const hex = w.next() orelse return error.BadMap;
                if (hex.len != 64)
                {
                    return error.BadMap;
                }
                _ = std.fmt.hexToBytes(&u.sha256, hex) catch return error.BadMap;
                try units.append(a, u);
            }
        }
        m.nodes = nodes.items;
        m.files = files.items;
        m.units = units.items;
        std.mem.sort(UnitHash, m.units, {}, lessUnit);
        if (m.model.len == 0 or m.files.len == 0 or m.nodes.len == 0)
        {
            return error.BadMap;
        }
        return m;
    }

    pub fn write(self: Map, w: *std.Io.Writer) !void
    {
        try w.print("tfmap 1\nmodel {s}\nrepo {s}\nrevision {s}\nfolder {d}\nnodes", .{ self.model, self.repo, self.revision, @intFromBool(self.folder) });
        for (self.nodes) |n|
        {
            try w.print(" {s}", .{n});
        }
        try w.writeAll(if (self.routes) "\nroutes 1\n" else "\n");
        for (self.files) |f|
        {
            try w.print("file {s} {d} {f} ", .{ f.entry.name, f.entry.bytes, f.entry.hash });
            if (f.base) |b|
            {
                try w.print("{d}", .{b});
            }
            else
            {
                try w.writeAll("-");
            }
            try w.print(" {d} {s}\n", .{ f.header, f.path });
        }
        for (self.units) |u|
        {
            try w.print("unit {d} {x}\n", .{ u.key, &u.sha256 });
        }
    }

    /// The hash of unit `key`, if the map has it.
    pub fn hashOf(self: Map, key: u32) ?[32]u8
    {
        var lo: usize = 0;
        var hi: usize = self.units.len;
        while (lo < hi)
        {
            const mid = (lo + hi) / 2;
            if (self.units[mid].key < key)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        if (lo < self.units.len and self.units[lo].key == key)
        {
            return self.units[lo].sha256;
        }
        return null;
    }
};

fn lessUnit(_: void, x: UnitHash, y: UnitHash) bool
{
    return x.key < y.key;
}

/// The bytes a file takes on disk, which for a sparse file leaves out its holes.
pub fn allocatedBytes(path: [:0]const u8) ?u64
{
    if (is_windows)
    {
        var wide: [1024:0]u16 = undefined;
        const w = win32.widePath(path, &wide) orelse return null;
        var high: win32.DWORD = 0;
        const low = win32.GetCompressedFileSizeW(w, &high);
        if (low == 0xFFFFFFFF and win32.GetLastError() != 0)
        {
            return null;
        }
        return (@as(u64, high) << 32) | low;
    }
    var sx: linux.Statx = undefined;
    const r = linux.statx(linux.AT.FDCWD, path, 0, .{ .BLOCKS = true }, &sx);
    if (linux.errno(r) != .SUCCESS)
    {
        return null;
    }
    return sx.blocks * 512;
}

test "a SHA-256 continued over several nodes' bytes equals the whole file's" {
    var bytes: [1000]u8 = undefined;
    for (&bytes, 0..) |*b, i|
    {
        b.* = @truncate(i * 7 + 3);
    }
    var want: [32]u8 = undefined;
    Sha256.hash(&bytes, &want, .{});
    // Cuts that leave partial blocks in the state, as pieces of any size do.
    const cuts = [_]usize{ 0, 1, 63, 64, 200, 517, 1000 };
    var text: [state_text_max]u8 = undefined;
    var passed: []const u8 = encodeState(Sha256.init(.{}), &text);
    for (cuts[0 .. cuts.len - 1], cuts[1..]) |from, to|
    {
        var h = try decodeState(passed);
        h.update(bytes[from..to]);
        passed = encodeState(h, &text);
    }
    var h = try decodeState(passed);
    var got: [32]u8 = undefined;
    h.final(&got);
    try std.testing.expectEqualSlices(u8, &want, &got);
    try std.testing.expectError(error.BadState, decodeState("00 1 aa"));
}

test "a share record reads back as written, and knows what it covers" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var files = [_]FileEntry{
        .{ .name = "m-00001-of-00002.gguf", .bytes = 100, .hash = try Hash.parse("sha256:abababababababababababababababababababababababababababababababab") },
        .{ .name = "config.json", .bytes = 2, .hash = .{ .git = gitBlobId("{}") } },
    };
    var pieces = [_]Piece{
        .{ .file = 0, .offset = 0, .len = 10, .sha256 = @splat(7) },
        .{ .file = 0, .offset = 10, .len = 30 },
        .{ .file = 1, .offset = 0, .len = 2 },
    };
    const r: Record = .{ .model = "m-00001-of-00002.gguf", .repo = "o/r", .revision = "abc", .rank = 1, .ranks = 3, .files = &files, .pieces = &pieces, .state = .fetched, .tables = &.{.{ 20, 8 }} };
    var out: std.Io.Writer.Allocating = .init(a);
    try r.write(&out.writer);
    const back = try Record.parse(a, out.written());
    try std.testing.expectEqualSlices([2]u64, &.{.{ 20, 8 }}, back.tables);
    try std.testing.expectEqualStrings("o/r", back.repo);
    try std.testing.expectEqual(@as(u16, 3), back.ranks);
    try std.testing.expectEqual(State.fetched, back.state);
    try std.testing.expectEqual(@as(usize, 3), back.pieces.len);
    try std.testing.expectEqual(@as(?[32]u8, @splat(7)), back.pieces[0].sha256);
    try std.testing.expectEqual(@as(?[32]u8, null), back.pieces[1].sha256);
    try std.testing.expect(back.files[1].hash.matches("{}"));
    try std.testing.expect(!back.files[1].hash.matches("{ }"));
    try std.testing.expect(back.covers(0, 5, 30));
    try std.testing.expect(!back.covers(0, 5, 40));
    try std.testing.expectEqual(@as(u64, 42), back.heldBytes());
    try std.testing.expectError(error.BadRecord, Record.parse(a, "tfshare 1\nmodel m\nrank 0 1\nfile 0 x 5 git:0000000000000000000000000000000000000000\npiece 0 3 9 -\n"));
}

test "units survive their frames, and a share map reads back as written" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r1 = [_]Range{ .{ .file = 0, .offset = 100, .len = 10 }, .{ .file = 0, .offset = 900, .len = 20 } };
    var units: [40]Unit = undefined;
    for (&units, 0..) |*u, i|
    {
        u.* = .{ .key = @intCast(i), .kind = .fetch, .from = @intCast(i % 3), .sha256 = @splat(@intCast(i)), .ranges = &r1 };
    }
    units[39].key = file_unit | 2;
    // Small frames force several, as a long list does over the link.
    const frames = try encodeUnits(a, &units, 400);
    try std.testing.expect(frames.len > 1);
    var all: std.ArrayList(u8) = .empty;
    for (frames) |f|
    {
        try std.testing.expect(f.len <= 400);
        try all.appendSlice(a, f);
    }
    const back = try decodeUnits(a, all.items);
    try std.testing.expectEqual(@as(usize, 40), back.len);
    try std.testing.expectEqual(@as(u32, file_unit | 2), back[39].key);
    try std.testing.expectEqual(@as(u16, 2), back[5].from);
    try std.testing.expectEqual(UnitKind.fetch, back[5].kind);
    try std.testing.expectEqual(@as(u64, 30), back[5].bytes());
    try std.testing.expectEqual(@as(u8, 5), back[5].sha256[31]);
    try std.testing.expectError(error.BadUnits, decodeUnits(a, all.items[0..50]));
    var files = [_]MapFile{
        .{ .entry = .{ .name = "config.json", .bytes = 2, .hash = .{ .git = gitBlobId("{}") } }, .base = null, .header = 0, .path = "config.json" },
        .{ .entry = .{ .name = "m.safetensors", .bytes = 1000, .hash = try Hash.parse("sha256:abababababababababababababababababababababababababababababababab") }, .base = 1 << 40, .header = 80, .path = "m.safetensors" },
    };
    var hashes = [_]UnitHash{ .{ .key = 7, .sha256 = @splat(1) }, .{ .key = 3, .sha256 = @splat(2) } };
    const nodes = [_][]const u8{ "spark-a", "wsl" };
    const m: Map = .{ .model = "M", .repo = "o/r", .revision = "abc", .folder = true, .nodes = &nodes, .files = &files, .units = &hashes };
    var out: std.Io.Writer.Allocating = .init(a);
    try m.write(&out.writer);
    const got = try Map.parse(a, out.written());
    try std.testing.expect(got.folder);
    try std.testing.expectEqual(@as(usize, 2), got.nodes.len);
    try std.testing.expectEqualStrings("wsl", got.nodes[1]);
    try std.testing.expectEqual(@as(?u64, null), got.files[0].base);
    try std.testing.expectEqual(@as(?u64, 1 << 40), got.files[1].base);
    try std.testing.expectEqual(@as(u64, 80), got.files[1].header);
    try std.testing.expectEqual(@as(?[32]u8, @splat(2)), got.hashOf(3));
    try std.testing.expectEqual(@as(?[32]u8, null), got.hashOf(4));
}

test "a share file is sparse: only what was written takes disk space" {
    const gpa = std.testing.allocator;
    const tmp = if (is_windows) @import("plat.zig").env("TEMP") orelse return error.SkipZigTest else "/tmp";
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/tf-share-test.bin", .{tmp}, 0);
    defer gpa.free(path);
    defer @import("plat.zig").deleteFile(path);
    const size: u64 = 64 << 20;
    const f = try SparseFile.open(path, size);
    const chunk = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(chunk);
    @memset(chunk, 0x5A);
    try f.writeAt(size / 2, chunk);
    var back: [4]u8 = undefined;
    try f.readAt(size / 2 + 100, &back);
    try std.testing.expectEqualSlices(u8, "\x5A\x5A\x5A\x5A", &back);
    try f.readAt(100, &back);
    try std.testing.expectEqualSlices(u8, "\x00\x00\x00\x00", &back);
    f.sync();
    f.close();
    try std.testing.expectEqual(@as(?u64, size), @import("plat.zig").fileBytes(path));
    const used = allocatedBytes(path) orelse return error.TestUnexpectedResult;
    try std.testing.expect(used >= 1 << 20 and used < 8 << 20);
    // A punched range is freed again and reads as zeros (TASK-57).
    const g = try SparseFile.open(path, size);
    try g.writeAt(4 << 20, chunk);
    try g.writeAt(8 << 20, chunk);
    g.sync();
    const before = allocatedBytes(path) orelse return error.TestUnexpectedResult;
    try g.punch(4 << 20, 1 << 20);
    g.sync();
    try g.readAt((4 << 20) + 100, &back);
    try std.testing.expectEqualSlices(u8, "\x00\x00\x00\x00", &back);
    try g.readAt((8 << 20) + 100, &back);
    try std.testing.expectEqualSlices(u8, "\x5A\x5A\x5A\x5A", &back);
    g.close();
    const after = allocatedBytes(path) orelse return error.TestUnexpectedResult;
    try std.testing.expect(after + (512 << 10) <= before);
}
