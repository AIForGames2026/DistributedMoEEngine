//! One node's part in a model share (TASK-55), used by the node agent and by the
//! dashboard, which holds rank 0's share. `plan` splits a model's bytes among the
//! ranks; a `Job` then fetches one rank's pieces into sparse files, hashes ranges
//! for the relay, checks its pieces against a second source, and seals the share:
//! a SHA-256 per piece, and a `.tfsum` index of only this rank's experts.
const std = @import("std");
const share = @import("share.zig");
const tables = @import("tables.zig");
const fetch = @import("fetch.zig");
const swarm = @import("swarm.zig");
/// Hugging Face requests in flight for a share, and the bytes each asks for (TASK-59).
const hf_workers = 8;
const hf_slice: u64 = 8 << 20;
const mf = @import("model_file.zig");
const loader = @import("loader.zig");
const proc = @import("proc.zig");
const plat = @import("plat.zig");
const placement = @import("placement.zig");
const peerlink = @import("peerlink.zig");
const auth = @import("auth.zig");
const move = @import("move.zig");
/// Links to each helper on the node's network, and the most helpers a share uses (TASK-59).
const helper_workers = 4;
const max_helpers = 16;

/// One file of a model as the planner sees it.
pub const PlanFile = struct {
    /// Where the file starts in the model's offset space; null for a small file every rank holds whole.
    base: ?u64,
    bytes: u64,
    /// Bytes at the start (the header) that every rank reads.
    header: u64,
    /// Whether the relay checks this file against a published SHA-256.
    relay: bool,
};

/// A run of a file's bytes hashed by one rank in the relay.
pub const Segment = struct { offset: u64, len: u64, rank: u16 };

pub const Plan = struct {
    /// Each rank's pieces, sorted by file and offset.
    pieces: [][]share.Piece,
    /// For each file, the relay's segments in order, or empty if the file is not relayed.
    relay: [][]Segment,
};

/// The rank that owns expert `e` of `experts` under the engine's even split.
pub fn ownerOf(e: usize, experts: usize, ranks: usize) u16
{
    return @intCast(e * ranks / experts);
}

const Run = struct { offset: u64, len: u64 };

fn lessRun(_: void, x: Run, y: Run) bool
{
    return x.offset < y.offset;
}

/// Sorts runs and joins those that touch or overlap.
fn mergeRuns(runs: *std.ArrayList(Run)) void
{
    std.mem.sort(Run, runs.items, {}, lessRun);
    var out: usize = 0;
    for (runs.items) |r|
    {
        if (r.len == 0)
        {
            continue;
        }
        if (out > 0 and runs.items[out - 1].offset + runs.items[out - 1].len >= r.offset)
        {
            const prev = &runs.items[out - 1];
            prev.len = @max(prev.offset + prev.len, r.offset + r.len) - prev.offset;
            continue;
        }
        runs.items[out] = r;
        out += 1;
    }
    runs.items.len = out;
}

/// Splits `m`'s bytes among `ranks` ranks. Rank r > 0 gets its experts' bytes and
/// every header and small file; rank 0 (the router) gets every other byte, so each
/// byte of a relayed file has exactly one holder in the relay. `owner` gives each
/// (layer, expert)'s rank (TASK-56); without it, the even split by expert index. `parts` are
/// copies of n-gram table bytes that ranks hold besides, which the relay leaves to rank 0.
pub fn plan(a: std.mem.Allocator, files: []const PlanFile, m: loader.Model, ranks: u16, owner: ?[]const u8, parts: []const tables.Part) !Plan
{
    if (ranks == 0 or ranks > 64)
    {
        return error.BadRanks;
    }
    if (owner) |o|
    {
        if (o.len != m.layers * m.experts)
        {
            return error.BadOwners;
        }
        for (o) |r|
        {
            if (r >= ranks)
            {
                return error.BadOwners;
            }
        }
    }
    // Expert runs by rank and file.
    const runs = try a.alloc([]std.ArrayList(Run), ranks);
    for (runs) |*r|
    {
        r.* = try a.alloc(std.ArrayList(Run), files.len);
        @memset(r.*, .empty);
    }
    for (m.weights) |w|
    {
        const r = if (owner) |o| o[w.layer * m.experts + w.expert] else ownerOf(w.expert, m.experts, ranks);
        for (w.parts) |part|
        {
            if (part.len == 0)
            {
                continue;
            }
            const at = try fileOf(files, part.offset, part.len);
            try runs[r][at.file].append(a, .{ .offset = at.offset, .len = part.len });
        }
    }
    for (runs) |per|
    {
        for (per) |*l|
        {
            mergeRuns(l);
        }
    }
    const pieces = try a.alloc([]share.Piece, ranks);
    for (pieces, 0..) |*out, r|
    {
        var list: std.ArrayList(share.Piece) = .empty;
        for (files, 0..) |f, fi|
        {
            var mine: std.ArrayList(Run) = .empty;
            if (f.base == null)
            {
                try mine.append(a, .{ .offset = 0, .len = f.bytes });
            }
            else if (r > 0)
            {
                try mine.append(a, .{ .offset = 0, .len = @min(f.header, f.bytes) });
                try mine.appendSlice(a, runs[r][fi].items);
                for (parts) |t|
                {
                    const at = try fileOf(files, t.offset, t.len);
                    if (t.rank == r and at.file == fi)
                    {
                        try mine.append(a, .{ .offset = at.offset, .len = t.len });
                    }
                }
            }
            else
            {
                // The complement of every other rank's experts.
                var others: std.ArrayList(Run) = .empty;
                for (runs[1..]) |per|
                {
                    try others.appendSlice(a, per[fi].items);
                }
                mergeRuns(&others);
                var at: u64 = 0;
                for (others.items) |o|
                {
                    try mine.append(a, .{ .offset = at, .len = o.offset - at });
                    at = o.offset + o.len;
                }
                try mine.append(a, .{ .offset = at, .len = f.bytes - at });
            }
            mergeRuns(&mine);
            for (mine.items) |run|
            {
                try list.append(a, .{ .file = @intCast(fi), .offset = run.offset, .len = run.len });
            }
        }
        out.* = list.items;
    }
    const relay = try a.alloc([]Segment, files.len);
    for (files, relay, 0..) |f, *out, fi|
    {
        out.* = &.{};
        if (!f.relay or f.base == null)
        {
            continue;
        }
        var segs: std.ArrayList(Segment) = .empty;
        var held: std.ArrayList(Segment) = .empty;
        for (runs[1..], 1..) |per, r|
        {
            for (per[fi].items) |run|
            {
                try held.append(a, .{ .offset = run.offset, .len = run.len, .rank = @intCast(r) });
            }
        }
        std.mem.sort(Segment, held.items, {}, struct {
            fn lt(_: void, x: Segment, y: Segment) bool
            {
                return x.offset < y.offset;
            }
        }.lt);
        var at: u64 = 0;
        for (held.items) |h|
        {
            try addSegment(a, &segs, .{ .offset = at, .len = h.offset - at, .rank = 0 });
            try addSegment(a, &segs, h);
            at = h.offset + h.len;
        }
        try addSegment(a, &segs, .{ .offset = at, .len = f.bytes - at, .rank = 0 });
        out.* = segs.items;
    }
    return .{ .pieces = pieces, .relay = relay };
}

/// The file holding [offset, offset + len) of the model's offset space, and the offset in it.
pub fn fileOf(files: []const PlanFile, offset: u64, len: u64) !struct { file: u32, offset: u64 }
{
    const base = mf.shardBase(mf.shardOf(offset));
    const fi = for (files, 0..) |f, i|
    {
        if (f.base != null and f.base.? == base)
        {
            break i;
        }
    } else return error.ConvertedExperts;
    const local = offset - base;
    if (local + len > files[fi].bytes)
    {
        return error.BadRange;
    }
    return .{ .file = @intCast(fi), .offset = local };
}

/// Every unit of a share (TASK-57): each (layer, expert)'s ranges in weight order, then
/// each file's header, or a small file whole.
pub fn units(a: std.mem.Allocator, files: []const PlanFile, m: loader.Model) ![]share.Unit
{
    const lists = try a.alloc(std.ArrayList(share.Range), m.layers * m.experts);
    @memset(lists, .empty);
    for (m.weights) |w|
    {
        for (w.parts) |part|
        {
            if (part.len == 0)
            {
                continue;
            }
            const at = try fileOf(files, part.offset, part.len);
            try lists[w.layer * m.experts + w.expert].append(a, .{ .file = at.file, .offset = at.offset, .len = part.len });
        }
    }
    var out: std.ArrayList(share.Unit) = .empty;
    for (lists, 0..) |l, k|
    {
        if (l.items.len > 0)
        {
            try out.append(a, .{ .key = @intCast(k), .ranges = l.items });
        }
    }
    for (files, 0..) |f, fi|
    {
        const len = if (f.base == null) f.bytes else @min(f.header, f.bytes);
        if (len > 0)
        {
            const r = try a.alloc(share.Range, 1);
            r[0] = .{ .file = @intCast(fi), .offset = 0, .len = len };
            try out.append(a, .{ .key = share.file_unit | @as(u32, @intCast(fi)), .ranges = r });
        }
    }
    return out.items;
}

/// Pieces covering `have` and `add` but not `drop`, sorted and merged; hashes are left out.
pub fn pieceUnion(a: std.mem.Allocator, have: []const share.Piece, add: []const share.Range, drop: []const share.Range, files: usize) ![]share.Piece
{
    var out: std.ArrayList(share.Piece) = .empty;
    for (0..files) |fi|
    {
        var runs: std.ArrayList(Run) = .empty;
        for (have) |p|
        {
            if (p.file == fi)
            {
                try runs.append(a, .{ .offset = p.offset, .len = p.len });
            }
        }
        for (add) |r|
        {
            if (r.file == fi)
            {
                try runs.append(a, .{ .offset = r.offset, .len = r.len });
            }
        }
        mergeRuns(&runs);
        var cut: std.ArrayList(Run) = .empty;
        for (drop) |r|
        {
            if (r.file == fi)
            {
                try cut.append(a, .{ .offset = r.offset, .len = r.len });
            }
        }
        mergeRuns(&cut);
        for (runs.items) |run|
        {
            var at = run.offset;
            const end = run.offset + run.len;
            for (cut.items) |d|
            {
                if (d.offset + d.len <= at or d.offset >= end)
                {
                    continue;
                }
                if (d.offset > at)
                {
                    try out.append(a, .{ .file = @intCast(fi), .offset = at, .len = d.offset - at });
                }
                at = @max(at, d.offset + d.len);
            }
            if (at < end)
            {
                try out.append(a, .{ .file = @intCast(fi), .offset = at, .len = end - at });
            }
        }
    }
    return out.items;
}

fn addSegment(a: std.mem.Allocator, segs: *std.ArrayList(Segment), s: Segment) !void
{
    if (s.len == 0)
    {
        return;
    }
    if (segs.items.len > 0)
    {
        const last = &segs.items[segs.items.len - 1];
        if (last.rank == s.rank and last.offset + last.len == s.offset)
        {
            last.len += s.len;
            return;
        }
    }
    try segs.append(a, s);
}

/// The header size of a GGUF or safetensors file, from its first bytes; null if more are needed.
pub fn headerBytes(gpa: std.mem.Allocator, prefix: []const u8, file_bytes: u64) !?u64
{
    if (prefix.len >= 4 and std.mem.eql(u8, prefix[0..4], "GGUF"))
    {
        var h = @import("gguf.zig").parse(gpa, prefix, file_bytes) catch |err|
        {
            if (err == error.Truncated)
            {
                return null;
            }
            return err;
        };
        defer h.deinit(gpa);
        return h.data_offset;
    }
    if (prefix.len < 8)
    {
        return null;
    }
    const n = std.mem.readInt(u64, prefix[0..8], .little);
    if (n > file_bytes - 8)
    {
        return error.UnknownFormat;
    }
    return 8 + n;
}

/// What the dashboard sends a node to begin its share (JSON).
pub const Command = struct {
    model: []const u8,
    folder: bool = false,
    repo: []const u8,
    revision: []const u8,
    rank: u16,
    ranks: u16,
    /// "hf": the node fetches from Hugging Face; "dashboard": the dashboard sends the pieces.
    source: []const u8 = "hf",
    files: []const struct { name: []const u8, path: []const u8, bytes: u64, hash: []const u8 },
    pieces: []const [3]u64,
    /// The placement's owner of each (layer, expert), as `placement.encodeOwners` writes them (TASK-56).
    owners: []const u8 = "",
    /// Parts of the n-gram tables among the pieces: offset in the model, and length.
    tables: []const [2]u64 = &.{},
    /// Nodes on this node's network that fetch from Hugging Face for it (TASK-59).
    helpers: []const peerlink.Source = &.{},
};

/// A range a helper supplied, so a bad one can be named at the check.
const Supplied = struct { file: u32, offset: u64, len: u64, helper: u16 };

pub const Phase = enum(u8) { fetching, fetched, checking, checked, sealing, verified, failed };

/// One rank's share being fetched, checked or sealed.
pub const Job = struct {
    arena: std.heap.ArenaAllocator,
    models: []const u8,
    folder: bool,
    rec: share.Record,
    /// Each file's local path and its name in the repository.
    paths: [][:0]u8,
    repo_paths: [][]const u8,
    out: []share.SparseFile,
    /// Cleared once sealed, so a loader on Windows can open the files alone.
    files_open: bool = true,
    source: []const u8,
    phase: std.atomic.Value(u8) = .init(@intFromEnum(Phase.fetching)),
    done: std.atomic.Value(u64) = .init(0),
    total: u64 = 0,
    replaced: std.atomic.Value(u64) = .init(0),
    /// Bytes of each piece received from the dashboard, to tell when a pushed share is whole.
    got: []u64,
    mutex: plat.Mutex = .{},
    message_buf: [240]u8 = undefined,
    message_len: usize = 0,
    /// The dashboard's Hugging Face token, used only by the dashboard's own jobs.
    token: ?[]const u8 = null,
    helpers: []const peerlink.Source = &.{},
    /// The node secret and this node's name, to link to helpers; helpers are skipped without them.
    secret: []const u8 = "",
    name: []const u8 = "",
    supplied: std.ArrayList(Supplied) = .empty,
    /// Bytes from each helper that differed from Hugging Face at the check.
    blamed: []u64 = &.{},

    pub fn getPhase(self: *Job) Phase
    {
        return @enumFromInt(self.phase.load(.acquire));
    }

    pub fn setPhase(self: *Job, p: Phase) void
    {
        self.phase.store(@intFromEnum(p), .release);
    }

    pub fn say(self: *Job, comptime fmt: []const u8, args: anytype) void
    {
        self.mutex.acquire();
        defer self.mutex.release();
        const t = std.fmt.bufPrint(&self.message_buf, fmt, args) catch self.message_buf[0..];
        self.message_len = t.len;
        std.debug.print("share {s}: {s}\n", .{ self.rec.model, t });
    }

    pub fn fail(self: *Job, comptime fmt: []const u8, args: anytype) void
    {
        self.say(fmt, args);
        self.setPhase(.failed);
    }

    /// Checks a command and creates the share's sparse files and record.
    pub fn begin(gpa: std.mem.Allocator, models: []const u8, body: []const u8) !*Job
    {
        const self = try gpa.create(Job);
        errdefer gpa.destroy(self);
        self.* = .{ .arena = .init(gpa), .models = "", .folder = false, .rec = undefined, .paths = &.{}, .repo_paths = &.{}, .out = &.{}, .source = "", .got = &.{} };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        // The body is the link's buffer, so every string must be copied out of it.
        const cmd = try std.json.parseFromSliceLeaky(Command, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
        if (!proc.validModelName(cmd.model) or !fetch.validRepo(cmd.repo) or !fetch.validCommit(cmd.revision))
        {
            return error.BadCommand;
        }
        if (cmd.ranks < 1 or cmd.ranks > 64 or cmd.rank >= cmd.ranks or cmd.files.len == 0 or cmd.files.len > mf.max_shards + 64)
        {
            return error.BadCommand;
        }
        if (!std.mem.eql(u8, cmd.source, "hf") and !std.mem.eql(u8, cmd.source, "dashboard"))
        {
            return error.BadCommand;
        }
        for (cmd.owners) |ch|
        {
            if (ch < '0' or ch - '0' >= cmd.ranks)
            {
                return error.BadCommand;
            }
        }
        if (cmd.helpers.len > max_helpers)
        {
            return error.BadCommand;
        }
        for (cmd.helpers) |h|
        {
            if (!auth.validName(h.name))
            {
                return error.BadCommand;
            }
        }
        self.helpers = cmd.helpers;
        self.blamed = try a.alloc(u64, cmd.helpers.len);
        @memset(self.blamed, 0);
        self.models = try a.dupe(u8, models);
        self.folder = cmd.folder;
        self.source = cmd.source;
        const files = try a.alloc(share.FileEntry, cmd.files.len);
        self.paths = try a.alloc([:0]u8, cmd.files.len);
        self.repo_paths = try a.alloc([]const u8, cmd.files.len);
        if (cmd.folder)
        {
            const dir = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, cmd.model }, 0);
            plat.makeDir(dir);
        }
        for (cmd.files, files, self.paths, self.repo_paths) |f, *e, *p, *rp|
        {
            // Every file is a plain name in the models folder, or in the model's own folder.
            if (!proc.validModelName(f.name) or !fetch.validRepoFile(f.path) or !std.mem.eql(u8, std.fs.path.basename(f.path), f.name))
            {
                return error.BadCommand;
            }
            if (!cmd.folder and !std.mem.endsWith(u8, f.name, ".gguf"))
            {
                return error.BadCommand;
            }
            e.* = .{ .name = f.name, .bytes = f.bytes, .hash = try share.Hash.parse(f.hash) };
            p.* = if (cmd.folder) try std.fmt.allocPrintSentinel(a, "{s}/{s}/{s}", .{ models, cmd.model, f.name }, 0) else try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ models, f.name }, 0);
            rp.* = f.path;
        }
        if (!cmd.folder and !std.mem.eql(u8, files[0].name, cmd.model))
        {
            return error.BadCommand;
        }
        const pieces = try a.alloc(share.Piece, cmd.pieces.len);
        for (cmd.pieces, pieces) |c, *p|
        {
            if (c[0] >= files.len or c[1] > files[c[0]].bytes or c[2] > files[c[0]].bytes - c[1] or c[2] == 0)
            {
                return error.BadCommand;
            }
            p.* = .{ .file = @intCast(c[0]), .offset = c[1], .len = c[2] };
            self.total += c[2];
        }
        self.rec = .{ .model = try a.dupe(u8, cmd.model), .repo = try a.dupe(u8, cmd.repo), .revision = try a.dupe(u8, cmd.revision), .rank = cmd.rank, .ranks = cmd.ranks, .files = files, .pieces = pieces, .state = .fetching, .owners = cmd.owners, .tables = cmd.tables };
        self.got = try a.alloc(u64, pieces.len);
        @memset(self.got, 0);
        // The record comes first, so the indexer leaves the files alone while they fill.
        try self.writeRecord();
        self.out = try a.alloc(share.SparseFile, files.len);
        var opened: usize = 0;
        errdefer for (self.out[0..opened]) |f|
        {
            f.close();
        };
        for (files, self.paths, self.out) |f, p, *o|
        {
            o.* = try share.SparseFile.open(p, f.bytes);
            opened += 1;
        }
        // A previous tfsum belongs to another copy; this share writes its own once sealed.
        plat.deleteFile(try std.fmt.allocPrintSentinel(a, "{s}.tfsum", .{try self.modelPath()}, 0));
        return self;
    }

    pub fn deinit(self: *Job, gpa: std.mem.Allocator) void
    {
        self.closeFiles();
        self.arena.deinit();
        gpa.destroy(self);
    }

    /// The path the engine opens: the folder, or the GGUF (its first part).
    pub fn modelPath(self: *Job) ![:0]u8
    {
        return std.fmt.allocPrintSentinel(self.arena.allocator(), "{s}/{s}", .{ self.models, self.rec.model }, 0);
    }

    pub fn writeRecord(self: *Job) !void
    {
        const gpa = std.heap.smp_allocator;
        var w: std.Io.Writer.Allocating = .init(gpa);
        defer w.deinit();
        try self.rec.write(&w.writer);
        const dst = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}.share", .{ self.models, self.rec.model }, 0);
        defer gpa.free(dst);
        const tmp = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}.share.{d}.tmp", .{ self.models, self.rec.model, plat.pid() }, 0);
        defer gpa.free(tmp);
        if (!plat.replaceFile(tmp, dst, w.written()))
        {
            return error.CannotWriteRecord;
        }
    }

    fn url(self: *Job, a: std.mem.Allocator, file: u32) ![]const u8
    {
        return fetch.resolveUrl(a, self.rec.repo, self.rec.revision, self.repo_paths[file]);
    }

    /// Fetches every piece from Hugging Face; run on its own thread.
    pub fn fetchHf(self: *Job) void
    {
        self.fetchAll() catch |err|
        {
            self.fail("fetching from Hugging Face failed: {t}", .{err});
            return;
        };
        self.finishFetch();
    }

    fn fetchAll(self: *Job) !void
    {
        const gpa = std.heap.smp_allocator;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        self.say("fetching {d:.2} GB from Hugging Face", .{@as(f64, @floatFromInt(self.total)) / 1e9});
        var ranges: std.ArrayList(share.Range) = .empty;
        for (self.rec.pieces) |p|
        {
            try ranges.append(a, .{ .file = p.file, .offset = p.offset, .len = p.len });
        }
        const items = try swarm.slices(a, ranges.items, hf_slice);
        if (items.len == 0)
        {
            return;
        }
        var src: HfSource = .{ .job = self };
        defer src.deinit();
        var sources: std.ArrayList(swarm.Source) = .empty;
        try sources.append(a, .{ .name = "Hugging Face", .workers = hf_workers, .ctx = &src, .fetch = HfSource.fetchItem, .done = HfSource.workerDone });
        // Helpers fetch from Hugging Face too and pass the bytes on over the local network.
        const helpers = if (self.secret.len > 0) self.helpers else &.{};
        const hs = try a.alloc(HelperSource, helpers.len);
        defer for (hs) |*h|
        {
            h.deinit();
        };
        for (helpers, hs, 0..) |h, *x, i|
        {
            x.* = .{ .job = self, .index = @intCast(i) };
            try sources.append(a, .{ .name = h.name, .workers = helper_workers, .ctx = x, .fetch = HelperSource.fetchItem, .done = HelperSource.workerDone });
        }
        if (helpers.len > 0)
        {
            self.say("fetching {d:.2} GB from Hugging Face, with {d} helper{s} on this network", .{ @as(f64, @floatFromInt(self.total)) / 1e9, helpers.len, if (helpers.len == 1) "" else "s" });
        }
        var sw = try swarm.Swarm.init(gpa, items, sources.items, .{ .ctx = self, .write = writeItem });
        defer sw.deinit();
        const result = sw.run();
        for (sources.items, 0..) |so, k|
        {
            const st = sw.statOf(k);
            std.debug.print("share {s}: {d:.2} GB from {s}\n", .{ self.rec.model, @as(f64, @floatFromInt(st.bytes)) / 1e9, so.name });
        }
        try result;
    }

    fn writeItem(ctx: *anyopaque, item: *const swarm.Item, data: []const u8, source: usize) anyerror!void
    {
        const self: *Job = @ptrCast(@alignCast(ctx));
        // Source 0 is Hugging Face; the rest are helpers.
        if (source > 0)
        {
            self.mutex.acquire();
            defer self.mutex.release();
            for (item.ranges) |r|
            {
                try self.supplied.append(self.arena.allocator(), .{ .file = r.file, .offset = r.offset, .len = r.len, .helper = @intCast(source - 1) });
            }
        }
        var at: usize = 0;
        for (item.ranges) |r|
        {
            try self.out[r.file].writeAt(r.offset, data[at..][0..@intCast(r.len)]);
            at += @intCast(r.len);
        }
        _ = self.done.fetchAdd(data.len, .monotonic);
    }

    /// Hugging Face as a swarm source: one open client per worker.
    const HfSource = struct {
        job: *Job,
        clients: [hf_workers]?fetch.Client = @splat(null),

        fn deinit(self: *HfSource) void
        {
            for (&self.clients) |*c|
            {
                if (c.*) |*cl|
                {
                    cl.deinit();
                }
                c.* = null;
            }
        }

        fn workerDone(ctx: *anyopaque, worker: u16) void
        {
            const self: *HfSource = @ptrCast(@alignCast(ctx));
            if (self.clients[worker]) |*cl|
            {
                cl.deinit();
            }
            self.clients[worker] = null;
        }

        fn fetchItem(ctx: *anyopaque, worker: u16, item: *const swarm.Item, out: []u8, cancel: swarm.Cancel) anyerror!void
        {
            const self: *HfSource = @ptrCast(@alignCast(ctx));
            if (self.clients[worker] == null)
            {
                self.clients[worker] = try fetch.Client.init();
            }
            var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var at: usize = 0;
            for (item.ranges) |r|
            {
                const u = try self.job.url(a, r.file);
                var w: BufWriter = .{ .buf = out[at..][0..@intCast(r.len)], .cancel = cancel };
                _ = try self.clients[worker].?.get(a, u, .{ .offset = r.offset, .len = r.len }, self.job.token, .{ .ctx = &w, .write = BufWriter.write });
                at += @intCast(r.len);
            }
        }
    };

    /// A helper on this node's network as a swarm source: one peer link per worker (TASK-59).
    const HelperSource = struct {
        job: *Job,
        index: u16,
        peers: [helper_workers]?*peerlink.Peer = @splat(null),

        fn deinit(self: *HelperSource) void
        {
            for (&self.peers) |*p|
            {
                if (p.*) |x|
                {
                    x.close(std.heap.smp_allocator);
                }
                p.* = null;
            }
        }

        fn workerDone(ctx: *anyopaque, worker: u16) void
        {
            const self: *HelperSource = @ptrCast(@alignCast(ctx));
            if (self.peers[worker]) |x|
            {
                x.close(std.heap.smp_allocator);
            }
            self.peers[worker] = null;
        }

        fn link(self: *HelperSource, worker: u16) !*peerlink.Peer
        {
            if (self.peers[worker]) |p|
            {
                return p;
            }
            const src = self.job.helpers[self.index];
            var notes: peerlink.Notes = .{};
            // The helper's speed is bound by Hugging Face, and TCP was never the slower way on a local network.
            const p = peerlink.connect(std.heap.smp_allocator, src, self.job.secret, self.job.name, .tcp, &notes) catch
                try peerlink.connect(std.heap.smp_allocator, src, self.job.secret, self.job.name, .udp, &notes);
            if (worker == 0)
            {
                std.debug.print("share {s}: helper {s}: {s}\n", .{ self.job.rec.model, src.name, notes.text() });
            }
            self.peers[worker] = p;
            return p;
        }

        fn fetchItem(ctx: *anyopaque, worker: u16, item: *const swarm.Item, out: []u8, cancel: swarm.Cancel) anyerror!void
        {
            const self: *HelperSource = @ptrCast(@alignCast(ctx));
            const p = try self.link(worker);
            self.getOver(p, item, out, cancel) catch |err|
            {
                // The link may be mid-answer, so it is let go.
                HelperSource.workerDone(self, worker);
                return err;
            };
        }

        fn getOver(self: *HelperSource, p: *peerlink.Peer, item: *const swarm.Item, out: []u8, cancel: swarm.Cancel) !void
        {
            const job = self.job;
            var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var at: usize = 0;
            for (item.ranges) |r|
            {
                const ask: move.Get = .{ .model = job.rec.model, .file = r.file, .offset = r.offset, .len = r.len, .hf = .{ .repo = job.rec.repo, .revision = job.rec.revision, .path = job.repo_paths[r.file] } };
                try p.link.send(.get, try std.json.Stringify.valueAlloc(a, ask, .{}));
                const dst = out[at..][0..@intCast(r.len)];
                var got: u64 = 0;
                while (true)
                {
                    // The helper waits on Hugging Face, so a slow start is allowed.
                    const f = (try p.link.recv(30_000)) orelse return error.HelperTimeout;
                    switch (f.kind)
                    {
                        .piece =>
                        {
                            got += try move.copyPiece(f.body, r, dst);
                            if (cancel.cancelled())
                            {
                                return error.Cancelled;
                            }
                        },
                        .answer =>
                        {
                            const Answer = struct { ok: bool = false, sha256: []const u8 = "" };
                            const ans = std.json.parseFromSliceLeaky(Answer, a, f.body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch return error.BadAnswer;
                            if (!ans.ok or got != r.len)
                            {
                                return error.HelperFailed;
                            }
                            // The helper's hash of what Hugging Face sent it must match what arrived here, unless it is trusted.
                            if (job.helpers[self.index].trusted)
                            {
                                break;
                            }
                            var want: [32]u8 = undefined;
                            _ = std.fmt.hexToBytes(&want, ans.sha256) catch return error.BadAnswer;
                            var d: [32]u8 = undefined;
                            share.Sha256.hash(dst, &d, .{});
                            if (!std.mem.eql(u8, &d, &want))
                            {
                                std.debug.print("share {s}: helper {s} sent bytes that do not match its own hash\n", .{ job.rec.model, job.helpers[self.index].name });
                                return error.HelperHashMismatch;
                            }
                            break;
                        },
                        else => return error.BadFrame,
                    }
                }
                at += @intCast(r.len);
            }
        }
    };

    /// Counts differing bytes at `offset` against the helper that supplied them, if one did.
    fn blame(self: *Job, file: u32, offset: u64, diff: u64) void
    {
        self.mutex.acquire();
        defer self.mutex.release();
        for (self.supplied.items) |sp|
        {
            if (sp.file == file and offset >= sp.offset and offset < sp.offset + sp.len)
            {
                self.blamed[sp.helper] += diff;
                return;
            }
        }
    }

    const BufWriter = struct {
        buf: []u8,
        at: usize = 0,
        cancel: swarm.Cancel,

        fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
        {
            const self: *BufWriter = @ptrCast(@alignCast(ctx));
            if (bytes.len > self.buf.len - self.at)
            {
                return error.TooLong;
            }
            @memcpy(self.buf[self.at..][0..bytes.len], bytes);
            self.at += bytes.len;
            if (self.cancel.cancelled())
            {
                return error.Cancelled;
            }
        }
    };

    /// Writes (or with `check`, compares and repairs) bytes as they arrive.
    const Writer = struct {
        job: *Job,
        file: u32,
        at: u64,
        check: bool,

        fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
        {
            const self: *Writer = @ptrCast(@alignCast(ctx));
            if (self.check)
            {
                try self.job.compare(self.file, self.at, bytes);
            }
            else
            {
                try self.job.out[self.file].writeAt(self.at, bytes);
            }
            self.at += bytes.len;
            _ = self.job.done.fetchAdd(bytes.len, .monotonic);
        }
    };

    /// Compares `bytes` with what is on disk at `offset`, and replaces any that differ.
    fn compare(self: *Job, file: u32, offset: u64, bytes: []const u8) !void
    {
        var buf: [64 << 10]u8 = undefined;
        var i: usize = 0;
        while (i < bytes.len)
        {
            const n = @min(buf.len, bytes.len - i);
            try self.out[file].readAt(offset + i, buf[0..n]);
            if (!std.mem.eql(u8, buf[0..n], bytes[i..][0..n]))
            {
                var diff: u64 = 0;
                for (buf[0..n], bytes[i..][0..n]) |x, y|
                {
                    diff += @intFromBool(x != y);
                }
                try self.out[file].writeAt(offset + i, bytes[i..][0..n]);
                _ = self.replaced.fetchAdd(diff, .monotonic);
                self.blame(file, offset + i, diff);
            }
            i += n;
        }
    }

    /// A piece's bytes sent by the dashboard: file, offset and data. With the job checking, they are compared.
    pub fn putPiece(self: *Job, body: []const u8) !void
    {
        if (body.len < 12)
        {
            return error.BadPiece;
        }
        const file = std.mem.readInt(u32, body[0..4], .little);
        const offset = std.mem.readInt(u64, body[4..12], .little);
        const data = body[12..];
        try self.openFiles();
        const phase = self.getPhase();
        if (phase != .fetching and phase != .checking)
        {
            return error.NotExpecting;
        }
        const i = for (self.rec.pieces, 0..) |p, k|
        {
            if (p.file == file and offset >= p.offset and offset + data.len <= p.offset + p.len)
            {
                break k;
            }
        } else return error.NotMyPiece;
        if (phase == .checking)
        {
            try self.compare(file, offset, data);
        }
        else
        {
            try self.out[file].writeAt(offset, data);
        }
        self.got[i] += data.len;
        const done = self.done.fetchAdd(data.len, .monotonic) + data.len;
        if (done >= self.total)
        {
            if (phase == .checking)
            {
                self.finishCheck();
            }
            else
            {
                self.finishFetch();
            }
        }
    }

    /// Small files are checked whole against their published hash as soon as they are here.
    fn checkSmallFiles(self: *Job) !void
    {
        const gpa = std.heap.smp_allocator;
        for (self.rec.files, 0..) |f, fi|
        {
            if (f.bytes > 64 << 20 or !self.rec.covers(@intCast(fi), 0, f.bytes))
            {
                continue;
            }
            const bytes = try gpa.alloc(u8, @intCast(f.bytes));
            defer gpa.free(bytes);
            try self.out[fi].readAt(0, bytes);
            if (!f.hash.matches(bytes))
            {
                std.debug.print("share {s}: {s} does not match its published hash\n", .{ self.rec.model, f.name });
                return error.SmallFileMismatch;
            }
        }
    }

    fn finishFetch(self: *Job) void
    {
        for (self.out) |f|
        {
            f.sync();
        }
        self.checkSmallFiles() catch |err|
        {
            self.fail("a small file failed its check: {t}", .{err});
            return;
        };
        self.rec.state = .fetched;
        self.writeRecord() catch {};
        self.say("fetched {d:.2} GB", .{@as(f64, @floatFromInt(self.total)) / 1e9});
        self.setPhase(.fetched);
    }

    fn closeFiles(self: *Job) void
    {
        if (!self.files_open)
        {
            return;
        }
        for (self.out) |f|
        {
            f.close();
        }
        self.files_open = false;
    }

    /// Opens the files again after a seal, for another relay or check.
    pub fn openFiles(self: *Job) !void
    {
        if (self.files_open)
        {
            return;
        }
        var opened: usize = 0;
        errdefer for (self.out[0..opened]) |f|
        {
            f.close();
        };
        for (self.rec.files, self.paths, self.out) |f, p, *o|
        {
            o.* = try share.SparseFile.open(p, f.bytes);
            opened += 1;
        }
        self.files_open = true;
    }

    /// Starts a check of every piece against a second source.
    pub fn startCheck(self: *Job) !void
    {
        try self.openFiles();
        self.done.store(0, .monotonic);
        self.replaced.store(0, .monotonic);
        @memset(self.got, 0);
        self.setPhase(.checking);
    }

    /// Fetches every piece again from Hugging Face, replacing what differs; run on its own thread.
    pub fn checkHf(self: *Job) void
    {
        var arena: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
        defer arena.deinit();
        self.say("checking every piece against Hugging Face", .{});
        for (self.rec.pieces) |p|
        {
            _ = arena.reset(.retain_capacity);
            const a = arena.allocator();
            const u = self.url(a, p.file) catch |err| return self.fail("cannot check: {t}", .{err});
            var w: Writer = .{ .job = self, .file = p.file, .at = p.offset, .check = true };
            _ = fetch.get(a, u, .{ .offset = p.offset, .len = p.len }, self.token, .{ .ctx = &w, .write = Writer.write }) catch |err|
            {
                return self.fail("checking against Hugging Face failed: {t}", .{err});
            };
        }
        self.finishCheck();
    }

    fn finishCheck(self: *Job) void
    {
        for (self.out) |f|
        {
            f.sync();
        }
        var named: [160]u8 = undefined;
        var w: std.Io.Writer = .fixed(&named);
        for (self.blamed, 0..) |b, i|
        {
            if (b > 0)
            {
                w.print("; helper {s} sent {d} of them", .{ self.helpers[i].name, b }) catch {};
            }
        }
        self.say("checked every piece; {d} bytes differed and were replaced{s}", .{ self.replaced.load(.monotonic), w.buffered() });
        self.setPhase(.checked);
    }

    /// Continues the relay's hash over `ranges` of `file` and returns its new state.
    pub fn hashRanges(self: *Job, file: u32, state_text: []const u8, ranges: []const [2]u64, out: *[share.state_text_max]u8) ![]const u8
    {
        if (file >= self.out.len)
        {
            return error.BadFile;
        }
        try self.openFiles();
        var h = try share.decodeState(state_text);
        for (ranges) |r|
        {
            if (!self.rec.covers(file, r[0], r[1]))
            {
                return error.NotHeld;
            }
        }
        try hashFile(&h, self.out[file], ranges);
        return share.encodeState(h, out);
    }

    /// Hashes each piece, writes the index of this rank's experts, and marks the share verified.
    pub fn seal(self: *Job) !void
    {
        const gpa = std.heap.smp_allocator;
        self.setPhase(.sealing);
        self.say("hashing each piece and indexing this rank's experts", .{});
        try self.openFiles();
        const buf = try gpa.alloc(u8, 4 << 20);
        defer gpa.free(buf);
        for (self.rec.pieces) |*p|
        {
            var h = share.Sha256.init(.{});
            var at = p.offset;
            while (at < p.offset + p.len)
            {
                const n: usize = @intCast(@min(buf.len, p.offset + p.len - at));
                try self.out[p.file].readAt(at, buf[0..n]);
                h.update(buf[0..n]);
                at += n;
            }
            var d: [32]u8 = undefined;
            h.final(&d);
            p.sha256 = d;
        }
        self.closeFiles();
        const path = try self.modelPath();
        const file = try mf.File.open(path);
        defer file.close();
        var st = try mf.openModel(gpa, path, file, null);
        defer st.deinit(gpa);
        const owner = if (self.rec.owners.len > 0) try placement.decodeOwners(gpa, self.rec.owners, self.rec.ranks) else try gpa.alloc(u8, st.model.experts);
        defer gpa.free(owner);
        if (self.rec.owners.len == 0)
        {
            for (owner, 0..) |*o, e|
            {
                o.* = @intCast(ownerOf(e, st.model.experts, self.rec.ranks));
            }
        }
        else if (owner.len != st.model.layers * st.model.experts)
        {
            return error.BadOwners;
        }
        _ = try mf.writeIndex(gpa, path, file, st.model, null, .{ .owner = owner, .rank = @intCast(self.rec.rank) });
        self.rec.state = .verified;
        try self.writeRecord();
        self.say("verified: {d:.2} GB held on disk", .{@as(f64, @floatFromInt(self.rec.heldBytes())) / 1e9});
        self.setPhase(.verified);
    }

    /// Hashes the units the dashboard asks for at a seal (TASK-57), each one held whole here.
    pub fn hashUnits(self: *Job, a: std.mem.Allocator, asked: []const share.Unit) ![]share.Unit
    {
        try self.openFiles();
        defer self.closeFiles();
        const buf = try a.alloc(u8, 4 << 20);
        const out = try a.alloc(share.Unit, asked.len);
        for (asked, out) |u, *o|
        {
            for (u.ranges) |r|
            {
                if (!self.rec.covers(r.file, r.offset, r.len))
                {
                    return error.NotHeld;
                }
            }
            o.* = .{ .key = u.key, .kind = .hashed, .sha256 = try share.hashUnit(self.out, u, buf) };
        }
        return out;
    }

    /// The job as JSON, for a report.
    pub fn writeJson(self: *Job, a: std.mem.Allocator, out: *std.ArrayList(u8)) !void
    {
        try out.appendSlice(a, "{\"model\":");
        try proc.jsonString(a, out, self.rec.model);
        try out.print(a, ",\"rank\":{d},\"ranks\":{d},\"phase\":\"{t}\",\"done\":{d},\"total\":{d},\"replaced\":{d},\"message\":", .{ self.rec.rank, self.rec.ranks, self.getPhase(), self.done.load(.monotonic), self.total, self.replaced.load(.monotonic) });
        self.mutex.acquire();
        const msg = try a.dupe(u8, self.message_buf[0..self.message_len]);
        self.mutex.release();
        try proc.jsonString(a, out, msg);
        try out.append(a, '}');
    }
};

/// Continues `h` over `ranges` of an open file.
pub fn hashFile(h: *share.Sha256, f: share.SparseFile, ranges: []const [2]u64) !void
{
    const gpa = std.heap.smp_allocator;
    const buf = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(buf);
    for (ranges) |r|
    {
        var at = r[0];
        while (at < r[0] + r[1])
        {
            const n: usize = @intCast(@min(buf.len, r[0] + r[1] - at));
            try f.readAt(at, buf[0..n]);
            h.update(buf[0..n]);
            at += n;
        }
    }
}

/// The share records in a models folder, as a JSON array for a report.
pub fn writeSharesJson(a: std.mem.Allocator, models: []const u8, out: *std.ArrayList(u8)) !void
{
    try out.append(a, '[');
    var first = true;
    for (proc.fileNames(a, models) catch &.{}) |name|
    {
        if (!std.mem.endsWith(u8, name, ".share"))
        {
            continue;
        }
        const text = proc.readUpTo(a, try std.fmt.allocPrint(a, "{s}/{s}", .{ models, name }), max_record) orelse continue;
        const r = share.Record.parse(a, text) catch continue;
        try out.appendSlice(a, if (first) "{\"model\":" else ",{\"model\":");
        first = false;
        try proc.jsonString(a, out, r.model);
        try out.print(a, ",\"rank\":{d},\"ranks\":{d},\"state\":\"{t}\",\"held\":{d},\"tables\":[", .{ r.rank, r.ranks, r.state, r.heldBytes() });
        for (r.tables, 0..) |t, i|
        {
            try out.print(a, "{s}[{d},{d}]", .{ if (i == 0) "" else ",", t[0], t[1] });
        }
        try out.appendSlice(a, "]}");
    }
    try out.append(a, ']');
}

/// A record has a line for each piece, and experts placed by use make many.
const max_record = 64 << 20;

/// The share record for `model` in `models`, if there is one.
pub fn readRecord(a: std.mem.Allocator, models: []const u8, model: []const u8) ?share.Record
{
    const text = proc.readUpTo(a, std.fmt.allocPrint(a, "{s}/{s}.share", .{ models, model }) catch return null, max_record) orelse return null;
    return share.Record.parse(a, text) catch null;
}

test "a share plan gives each byte of a file one holder, and each rank its experts and the headers" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Two layers' worth of three projections, four experts, each expert 100 bytes, after a 1000-byte header.
    const m = try loader.Model.alloc(a, 2, 4, 8, 8);
    for (m.weights, 0..) |*w, i|
    {
        w.* = .{ .layer = 0, .proj = .gate, .expert = @intCast(i % 4), .rows = 1, .cols = 1, .layout = .gguf, .format = .f32, .parts = .{ .{ .offset = 1000 + i * 100, .len = 100 }, .{}, .{} } };
    }
    const files = [_]PlanFile{
        .{ .base = 0, .bytes = 1000 + 24 * 100 + 50, .header = 1000, .relay = true },
        .{ .base = null, .bytes = 30, .header = 0, .relay = false },
    };
    const p = try plan(a, &files, m, 2, null, &.{});
    // Rank 1 owns experts 2 and 3: six runs of 200 bytes, the header, and the small file.
    var r1: u64 = 0;
    for (p.pieces[1]) |pc|
    {
        if (pc.file == 0)
        {
            r1 += pc.len;
        }
    }
    try std.testing.expectEqual(@as(u64, 1000 + 6 * 200), r1);
    try std.testing.expectEqual(@as(u64, 30), p.pieces[1][p.pieces[1].len - 1].len);
    // Rank 0 holds everything else of file 0, including the trailing bytes.
    var r0: u64 = 0;
    for (p.pieces[0]) |pc|
    {
        if (pc.file == 0)
        {
            r0 += pc.len;
        }
    }
    try std.testing.expectEqual(files[0].bytes - 6 * 200, r0);
    // The relay covers file 0 once, in order, alternating holders.
    var at: u64 = 0;
    for (p.relay[0]) |s|
    {
        try std.testing.expectEqual(at, s.offset);
        at += s.len;
    }
    try std.testing.expectEqual(files[0].bytes, at);
    try std.testing.expectEqual(@as(usize, 13), p.relay[0].len);
    try std.testing.expectEqual(@as(usize, 0), p.relay[1].len);
    try std.testing.expectEqual(@as(u16, 1), ownerOf(3, 4, 2));
}

test "a share plan follows owners that change by layer" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = try loader.Model.alloc(a, 2, 4, 8, 8);
    for (m.weights, 0..) |*w, i|
    {
        w.* = .{ .layer = @intCast(i / 12), .proj = .gate, .expert = @intCast(i % 4), .rows = 1, .cols = 1, .layout = .gguf, .format = .f32, .parts = .{ .{ .offset = 1000 + i * 100, .len = 100 }, .{}, .{} } };
    }
    const files = [_]PlanFile{.{ .base = 0, .bytes = 1000 + 24 * 100, .header = 1000, .relay = true }};
    // Layer 0: rank 1 owns expert 0; layer 1: experts 1 to 3.
    const owner = [_]u8{ 1, 0, 0, 0, 0, 1, 1, 1 };
    const p = try plan(a, &files, m, 2, &owner, &.{});
    var r1: u64 = 0;
    for (p.pieces[1]) |pc|
    {
        r1 += pc.len;
    }
    try std.testing.expectEqual(@as(u64, 1000 + 4 * 3 * 100), r1);
    try std.testing.expectError(error.BadOwners, plan(a, &files, m, 2, owner[0..4], &.{}));
    // A part of rank 0's bytes that rank 1 also holds changes neither rank 0's pieces nor the relay.
    const q = try plan(a, &files, m, 2, &owner, &.{.{ .rank = 1, .offset = 1100, .len = 100 }});
    var r1q: u64 = 0;
    for (q.pieces[1]) |pc|
    {
        r1q += pc.len;
    }
    try std.testing.expectEqual(r1 + 100, r1q);
    try std.testing.expectEqualSlices(share.Piece, p.pieces[0], q.pieces[0]);
    try std.testing.expectEqualSlices(Segment, p.relay[0], q.relay[0]);
    const text = try placement.encodeOwners(a, &owner);
    try std.testing.expectEqualStrings("10000111", text);
    try std.testing.expectEqualSlices(u8, &owner, try placement.decodeOwners(a, text, 2));
    try std.testing.expectError(error.BadOwners, placement.decodeOwners(a, "102", 2));
}

test "a node refuses a share command that names a path, and keeps its strings once the link buffer is reused" {
    const gpa = std.testing.allocator;
    const tmp = if (@import("builtin").os.tag == .windows) plat.env("TEMP") orelse return error.SkipZigTest else "/tmp";
    const models = try std.fmt.allocPrintSentinel(gpa, "{s}/tf-share-cmd", .{tmp}, 0);
    defer gpa.free(models);
    plat.makeDir(models);
    const hash = "sha256:abababababababababababababababababababababababababababababababab";
    const bad = [_][]const u8{
        "{\"model\":\"../x.gguf\",\"repo\":\"o/r\",\"revision\":\"0123456789012345678901234567890123456789\",\"rank\":1,\"ranks\":2,\"files\":[{\"name\":\"../x.gguf\",\"path\":\"x.gguf\",\"bytes\":1000,\"hash\":\"" ++ hash ++ "\"}],\"pieces\":[[0,0,1000]]}",
        "{\"model\":\"x.gguf\",\"repo\":\"o/r\",\"revision\":\"0123456789012345678901234567890123456789\",\"rank\":1,\"ranks\":2,\"files\":[{\"name\":\"x.gguf\",\"path\":\"../x.gguf\",\"bytes\":1000,\"hash\":\"" ++ hash ++ "\"}],\"pieces\":[[0,0,1000]]}",
        "{\"model\":\"x.gguf\",\"repo\":\"o/r\",\"revision\":\"0123456789012345678901234567890123456789\",\"rank\":1,\"ranks\":2,\"files\":[{\"name\":\"x.gguf\",\"path\":\"/etc/x.gguf\",\"bytes\":1000,\"hash\":\"" ++ hash ++ "\"}],\"pieces\":[[0,0,1000]]}",
        "{\"model\":\"x.gguf\",\"repo\":\"o/r\",\"revision\":\"0123456789012345678901234567890123456789\",\"rank\":1,\"ranks\":2,\"files\":[{\"name\":\"x.gguf\",\"path\":\"x.gguf\",\"bytes\":1000,\"hash\":\"" ++ hash ++ "\"}],\"pieces\":[[0,900,200]]}",
        "{\"model\":\"x.gguf\",\"repo\":\"o/r\",\"revision\":\"main\",\"rank\":1,\"ranks\":2,\"files\":[{\"name\":\"x.gguf\",\"path\":\"x.gguf\",\"bytes\":1000,\"hash\":\"" ++ hash ++ "\"}],\"pieces\":[[0,0,1000]]}",
    };
    for (bad) |cmd|
    {
        try std.testing.expectError(error.BadCommand, Job.begin(gpa, models, cmd));
    }
    const good = "{\"model\":\"x.gguf\",\"repo\":\"o/r\",\"revision\":\"0123456789012345678901234567890123456789\",\"rank\":1,\"ranks\":2,\"files\":[{\"name\":\"x.gguf\",\"path\":\"sub/x.gguf\",\"bytes\":1000,\"hash\":\"" ++ hash ++ "\"}],\"pieces\":[[0,0,1000]]}";
    const buf = try gpa.dupe(u8, good);
    defer gpa.free(buf);
    const j = try Job.begin(gpa, models, buf);
    @memset(buf, 'z');
    try std.testing.expectEqualStrings("x.gguf", j.rec.files[0].name);
    try std.testing.expectEqualStrings("sub/x.gguf", j.repo_paths[0]);
    try std.testing.expectEqualStrings("hf", j.source);
    j.deinit(gpa);
    for ([_][]const u8{ "x.gguf", "x.gguf.share" }) |name|
    {
        const p = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ models, name }, 0);
        defer gpa.free(p);
        plat.deleteFile(p);
    }
}
