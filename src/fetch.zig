//! HTTPS downloads for model shares (TASK-55): whole files and byte ranges from
//! Hugging Face, through WinHTTP on Windows and Zig's HTTP client on Linux.
//! Redirects are followed by hand, and only to allowed hosts (Hugging Face and its
//! download hosts). A token goes only to huggingface.co itself, never to a redirect's host.
const std = @import("std");
const is_windows = @import("builtin").os.tag == .windows;

pub const user_agent = "tfswarm/" ++ @import("build_options").engine_build;

/// Hugging Face's own site and the hosts it redirects downloads to.
pub fn allowedHost(host: []const u8) bool
{
    const suffixes = [_][]const u8{ ".huggingface.co", ".hf.co" };
    if (std.ascii.eqlIgnoreCase(host, "huggingface.co") or std.ascii.eqlIgnoreCase(host, "hf.co"))
    {
        return true;
    }
    for (suffixes) |s|
    {
        if (host.len > s.len and std.ascii.endsWithIgnoreCase(host, s) and validHostChars(host))
        {
            return true;
        }
    }
    return false;
}

fn validHostChars(host: []const u8) bool
{
    for (host) |ch|
    {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '-'))
        {
            return false;
        }
    }
    return true;
}

/// The host of an https URL, or null for anything else (http, a user part, a port).
pub fn httpsHost(url: []const u8) ?[]const u8
{
    if (!std.mem.startsWith(u8, url, "https://"))
    {
        return null;
    }
    const rest = url["https://".len..];
    const end = std.mem.indexOfAny(u8, rest, "/?#") orelse rest.len;
    const host = rest[0..end];
    if (host.len == 0 or std.mem.indexOfAny(u8, host, "@:") != null)
    {
        return null;
    }
    return host;
}

/// A Hugging Face repository name: OWNER/NAME.
pub fn validRepo(repo: []const u8) bool
{
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return false;
    return validPart(repo[0..slash]) and validPart(repo[slash + 1 ..]);
}

fn validPart(p: []const u8) bool
{
    if (p.len == 0 or p.len > 96 or p[0] == '.' or p[0] == '-')
    {
        return false;
    }
    for (p) |ch|
    {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '-' or ch == '_'))
        {
            return false;
        }
    }
    return std.mem.indexOf(u8, p, "..") == null;
}

/// A pinned revision: a 40-digit commit id.
pub fn validCommit(rev: []const u8) bool
{
    if (rev.len != 40)
    {
        return false;
    }
    for (rev) |ch|
    {
        if (!std.ascii.isHex(ch) or std.ascii.isUpper(ch))
        {
            return false;
        }
    }
    return true;
}

/// A file in a repository: plain names joined by '/', none starting with a dot.
pub fn validRepoFile(name: []const u8) bool
{
    if (name.len == 0 or name.len > 255)
    {
        return false;
    }
    var it = std.mem.splitScalar(u8, name, '/');
    while (it.next()) |p|
    {
        if (!validPart(p))
        {
            return false;
        }
    }
    return true;
}

/// Where Hugging Face serves `file` of `repo` at commit `rev`.
pub fn resolveUrl(a: std.mem.Allocator, repo: []const u8, rev: []const u8, file: []const u8) ![]const u8
{
    if (!validRepo(repo) or !validCommit(rev) or !validRepoFile(file))
    {
        return error.BadName;
    }
    return std.fmt.allocPrint(a, "https://huggingface.co/{s}/resolve/{s}/{s}", .{ repo, rev, file });
}

pub const Range = struct { offset: u64, len: u64 };

/// Receives a download's bytes in order.
pub const Sink = struct {
    ctx: *anyopaque,
    write: *const fn (ctx: *anyopaque, bytes: []const u8) anyerror!void,
};

const max_redirects = 6;

/// GETs `url`, or `range` of it, into `sink`, following redirects to allowed hosts.
/// Fails unless exactly the asked-for bytes arrive. Opens and closes its own connections.
pub fn get(a: std.mem.Allocator, url: []const u8, range: ?Range, token: ?[]const u8, sink: Sink) !u64
{
    var client = try Client.init();
    defer client.deinit();
    return client.get(a, url, range, token, sink);
}

/// How long a redirect's target is reused before asking Hugging Face again.
const redirect_ttl_ns: u64 = 5 * 60 * std.time.ns_per_s;

/// One worker's HTTPS client (TASK-59): connections stay open between requests, and the
/// download host a file redirects to is reused for a few minutes. Use one per thread.
pub const Client = struct {
    session: if (is_windows) HINTERNET else void,
    http: if (is_windows) void else *std.http.Client,
    from_buf: [2048]u8 = undefined,
    from_len: usize = 0,
    to_buf: [8192]u8 = undefined,
    to_len: usize = 0,
    cached_at: u64 = 0,

    pub fn init() !Client
    {
        if (is_windows)
        {
            const agent = comptime std.unicode.utf8ToUtf16LeStringLiteral(user_agent);
            const s = win.WinHttpOpen(agent, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, null, null, 0) orelse return error.NoSession;
            return .{ .session = s, .http = {} };
        }
        const h = try std.heap.smp_allocator.create(std.http.Client);
        h.* = .{ .allocator = std.heap.smp_allocator, .io = ioInstance() };
        return .{ .session = {}, .http = h };
    }

    pub fn deinit(self: *Client) void
    {
        if (is_windows)
        {
            _ = win.WinHttpCloseHandle(self.session);
        }
        else
        {
            self.http.deinit();
            std.heap.smp_allocator.destroy(self.http);
        }
    }

    fn cachedTarget(self: *Client, url: []const u8) ?[]const u8
    {
        if (self.to_len == 0 or !std.mem.eql(u8, self.from_buf[0..self.from_len], url) or nowNs() -% self.cached_at > redirect_ttl_ns)
        {
            return null;
        }
        return self.to_buf[0..self.to_len];
    }

    fn remember(self: *Client, url: []const u8, target: []const u8) void
    {
        if (url.len > self.from_buf.len or target.len > self.to_buf.len)
        {
            return;
        }
        @memcpy(self.from_buf[0..url.len], url);
        self.from_len = url.len;
        @memcpy(self.to_buf[0..target.len], target);
        self.to_len = target.len;
        self.cached_at = nowNs();
    }

    /// Like `get`, over this client's open connections.
    pub fn get(self: *Client, a: std.mem.Allocator, url: []const u8, range: ?Range, token: ?[]const u8, sink: Sink) !u64
    {
        if (self.cachedTarget(url)) |target|
        {
            var counted: Counted = .{ .inner = sink };
            const t = try a.dupe(u8, target);
            if (self.follow(a, t, range, null, counted.sink())) |r|
            {
                return r.n;
            }
            else |err|
            {
                // A stale target is asked for again, unless some bytes already went to the sink.
                self.to_len = 0;
                if (counted.n > 0)
                {
                    return err;
                }
            }
        }
        const r = try self.follow(a, url, range, token, sink);
        if (r.hops > 0)
        {
            self.remember(url, r.final);
        }
        return r.n;
    }

    fn follow(self: *Client, a: std.mem.Allocator, url: []const u8, range: ?Range, token: ?[]const u8, sink: Sink) !struct { n: u64, final: []const u8, hops: usize }
    {
        var current: []const u8 = try a.dupe(u8, url);
        var hops: usize = 0;
        while (true) : (hops += 1)
        {
            const host = httpsHost(current) orelse return error.NotHttps;
            if (!allowedHost(host))
            {
                std.debug.print("fetch: refusing {s}, which is not a Hugging Face host\n", .{host});
                return error.HostNotAllowed;
            }
            const send_token = if (std.ascii.eqlIgnoreCase(host, "huggingface.co")) token else null;
            const r = if (is_windows) try getWindows(a, self.session, current, range, send_token, sink) else try getLinux(a, self.http, current, range, send_token, sink);
            switch (r)
            {
                .done => |n|
                {
                    if (range) |rg|
                    {
                        if (n != rg.len)
                        {
                            return error.ShortBody;
                        }
                    }
                    return .{ .n = n, .final = current, .hops = hops };
                },
                .redirect => |loc|
                {
                    if (hops + 1 >= max_redirects)
                    {
                        return error.TooManyRedirects;
                    }
                    if (std.mem.startsWith(u8, loc, "/"))
                    {
                        current = try std.fmt.allocPrint(a, "https://{s}{s}", .{ host, loc });
                    }
                    else
                    {
                        current = try a.dupe(u8, loc);
                    }
                },
            }
        }
    }
};

/// Passes bytes on to a sink, counting them.
const Counted = struct {
    inner: Sink,
    n: u64 = 0,

    fn sink(self: *Counted) Sink
    {
        return .{ .ctx = self, .write = write };
    }

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
    {
        const self: *Counted = @ptrCast(@alignCast(ctx));
        try self.inner.write(self.inner.ctx, bytes);
        self.n += bytes.len;
    }
};

fn nowNs() u64
{
    return @import("auth.zig").monoNs();
}

/// A whole small file, at most `max` bytes.
pub fn getAll(a: std.mem.Allocator, url: []const u8, token: ?[]const u8, max: usize) ![]u8
{
    const Buf = struct {
        a: std.mem.Allocator,
        out: std.ArrayList(u8) = .empty,
        max: usize,

        fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void
        {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.out.items.len + bytes.len > self.max)
            {
                return error.TooLarge;
            }
            try self.out.appendSlice(self.a, bytes);
        }
    };
    var b: Buf = .{ .a = a, .max = max };
    _ = try get(a, url, null, token, .{ .ctx = &b, .write = Buf.write });
    return b.out.items;
}

const Outcome = union(enum) {
    done: u64,
    redirect: []const u8,
};

fn statusError(status: u32) anyerror
{
    return switch (status)
    {
        401, 403 => error.NotAuthorized,
        404 => error.NotFound,
        416 => error.BadRange,
        429 => error.RateLimited,
        else => error.BadStatus,
    };
}

var io_mutex: @import("plat.zig").Mutex = .{};
var io_threaded: ?std.Io.Threaded = null;

fn ioInstance() std.Io
{
    io_mutex.acquire();
    defer io_mutex.release();
    if (io_threaded == null)
    {
        io_threaded = std.Io.Threaded.init(std.heap.smp_allocator, .{});
    }
    return io_threaded.?.io();
}

fn getLinux(a: std.mem.Allocator, client: *std.http.Client, url: []const u8, range: ?Range, token: ?[]const u8, sink: Sink) !Outcome
{
    if (is_windows)
    {
        unreachable;
    }
    const uri = try std.Uri.parse(url);
    var extra: [1]std.http.Header = undefined;
    var n_extra: usize = 0;
    if (range) |rg|
    {
        extra[0] = .{ .name = "Range", .value = try std.fmt.allocPrint(a, "bytes={d}-{d}", .{ rg.offset, rg.offset + rg.len - 1 }) };
        n_extra = 1;
    }
    var private: [1]std.http.Header = undefined;
    var n_private: usize = 0;
    if (token) |t|
    {
        private[0] = .{ .name = "Authorization", .value = try std.fmt.allocPrint(a, "Bearer {s}", .{t}) };
        n_private = 1;
    }
    var req = try client.request(.GET, uri, .{
        .redirect_behavior = .unhandled,
        .keep_alive = true,
        .headers = .{ .user_agent = .{ .override = user_agent }, .accept_encoding = .omit },
        .extra_headers = extra[0..n_extra],
        .privileged_headers = private[0..n_private],
    });
    defer req.deinit();
    try req.sendBodiless();
    var redirect_buf: [16 << 10]u8 = undefined;
    var res = try req.receiveHead(&redirect_buf);
    const status: u32 = @intFromEnum(res.head.status);
    if (status >= 300 and status < 400)
    {
        return .{ .redirect = try a.dupe(u8, res.head.location orelse return error.BadRedirect) };
    }
    if (status != (if (range != null) @as(u32, 206) else 200))
    {
        return statusError(status);
    }
    var transfer: [64 << 10]u8 = undefined;
    const body = res.reader(&transfer);
    var chunk: [256 << 10]u8 = undefined;
    var total: u64 = 0;
    while (true)
    {
        const got = body.readSliceShort(&chunk) catch return error.ReadFailed;
        if (got == 0)
        {
            break;
        }
        try sink.write(sink.ctx, chunk[0..got]);
        total += got;
        if (got < chunk.len)
        {
            break;
        }
    }
    return .{ .done = total };
}

const W = std.unicode.utf8ToUtf16LeStringLiteral;
const HINTERNET = *anyopaque;

const URL_COMPONENTS = extern struct {
    size: u32 = @sizeOf(URL_COMPONENTS),
    scheme: ?[*]u16 = null,
    scheme_len: u32 = 0,
    scheme_id: c_int = 0,
    host: ?[*]u16 = null,
    host_len: u32 = std.math.maxInt(u32),
    port: u16 = 0,
    user: ?[*]u16 = null,
    user_len: u32 = 0,
    password: ?[*]u16 = null,
    password_len: u32 = 0,
    path: ?[*]u16 = null,
    path_len: u32 = std.math.maxInt(u32),
    extra: ?[*]u16 = null,
    extra_len: u32 = std.math.maxInt(u32),
};

const win = if (is_windows) struct {
    extern "winhttp" fn WinHttpOpen(agent: [*:0]const u16, access: u32, proxy: ?[*:0]const u16, bypass: ?[*:0]const u16, flags: u32) callconv(.winapi) ?HINTERNET;
    extern "winhttp" fn WinHttpCrackUrl(url: [*]const u16, len: u32, flags: u32, parts: *URL_COMPONENTS) callconv(.winapi) c_int;
    extern "winhttp" fn WinHttpConnect(session: HINTERNET, host: [*:0]const u16, port: u16, reserved: u32) callconv(.winapi) ?HINTERNET;
    extern "winhttp" fn WinHttpOpenRequest(conn: HINTERNET, verb: [*:0]const u16, object: [*:0]const u16, version: ?[*:0]const u16, referrer: ?[*:0]const u16, accept: ?*const anyopaque, flags: u32) callconv(.winapi) ?HINTERNET;
    extern "winhttp" fn WinHttpSetOption(h: HINTERNET, option: u32, buf: *const anyopaque, len: u32) callconv(.winapi) c_int;
    extern "winhttp" fn WinHttpSendRequest(req: HINTERNET, headers: ?[*]const u16, headers_len: u32, optional: ?*anyopaque, optional_len: u32, total: u32, context: usize) callconv(.winapi) c_int;
    extern "winhttp" fn WinHttpReceiveResponse(req: HINTERNET, reserved: ?*anyopaque) callconv(.winapi) c_int;
    extern "winhttp" fn WinHttpQueryHeaders(req: HINTERNET, info: u32, name: ?[*:0]const u16, buf: *anyopaque, len: *u32, index: ?*u32) callconv(.winapi) c_int;
    extern "winhttp" fn WinHttpReadData(req: HINTERNET, buf: [*]u8, to_read: u32, read: *u32) callconv(.winapi) c_int;
    extern "winhttp" fn WinHttpCloseHandle(h: HINTERNET) callconv(.winapi) c_int;
} else struct {};

const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY = 4;
const WINHTTP_FLAG_SECURE = 0x00800000;
const WINHTTP_QUERY_STATUS_CODE = 19;
const WINHTTP_QUERY_LOCATION = 33;
const WINHTTP_QUERY_FLAG_NUMBER = 0x20000000;
const WINHTTP_OPTION_REDIRECT_POLICY = 88;
const WINHTTP_OPTION_REDIRECT_POLICY_NEVER: u32 = 0;
const WINHTTP_OPTION_DISABLE_FEATURE = 63;
const WINHTTP_DISABLE_COOKIES: u32 = 0x1;

fn getWindows(a: std.mem.Allocator, session: HINTERNET, url: []const u8, range: ?Range, token: ?[]const u8, sink: Sink) !Outcome
{
    if (!is_windows)
    {
        unreachable;
    }
    const wurl = try std.unicode.utf8ToUtf16LeAllocZ(a, url);
    var parts: URL_COMPONENTS = .{};
    if (win.WinHttpCrackUrl(wurl.ptr, @intCast(wurl.len), 0, &parts) == 0)
    {
        return error.BadUrl;
    }
    const host = try a.dupeSentinel(u16, parts.host.?[0..parts.host_len], 0);
    const object = try a.dupeSentinel(u16, parts.path.?[0 .. parts.path_len + parts.extra_len], 0);
    const conn = win.WinHttpConnect(session, host, parts.port, 0) orelse return error.ConnectFailed;
    defer _ = win.WinHttpCloseHandle(conn);
    const req = win.WinHttpOpenRequest(conn, W("GET"), object, null, null, null, WINHTTP_FLAG_SECURE) orelse return error.RequestFailed;
    defer _ = win.WinHttpCloseHandle(req);
    _ = win.WinHttpSetOption(req, WINHTTP_OPTION_REDIRECT_POLICY, &WINHTTP_OPTION_REDIRECT_POLICY_NEVER, @sizeOf(u32));
    _ = win.WinHttpSetOption(req, WINHTTP_OPTION_DISABLE_FEATURE, &WINHTTP_DISABLE_COOKIES, @sizeOf(u32));
    var headers: std.ArrayList(u8) = .empty;
    if (range) |rg|
    {
        try headers.print(a, "Range: bytes={d}-{d}\r\n", .{ rg.offset, rg.offset + rg.len - 1 });
    }
    if (token) |t|
    {
        try headers.print(a, "Authorization: Bearer {s}\r\n", .{t});
    }
    const wh = try std.unicode.utf8ToUtf16LeAlloc(a, headers.items);
    if (win.WinHttpSendRequest(req, if (wh.len > 0) wh.ptr else null, @intCast(wh.len), null, 0, 0, 0) == 0 or win.WinHttpReceiveResponse(req, null) == 0)
    {
        return error.NoResponse;
    }
    var status: u32 = 0;
    var status_len: u32 = @sizeOf(u32);
    if (win.WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, null, &status, &status_len, null) == 0)
    {
        return error.NoResponse;
    }
    if (status >= 300 and status < 400)
    {
        var loc: [4096]u16 = undefined;
        var loc_len: u32 = @sizeOf(@TypeOf(loc));
        if (win.WinHttpQueryHeaders(req, WINHTTP_QUERY_LOCATION, null, &loc, &loc_len, null) == 0)
        {
            return error.BadRedirect;
        }
        return .{ .redirect = try std.unicode.utf16LeToUtf8Alloc(a, loc[0 .. loc_len / 2]) };
    }
    if (status != (if (range != null) @as(u32, 206) else 200))
    {
        return statusError(status);
    }
    var total: u64 = 0;
    var buf: [256 << 10]u8 = undefined;
    while (true)
    {
        var n: u32 = 0;
        if (win.WinHttpReadData(req, &buf, buf.len, &n) == 0)
        {
            return error.ReadFailed;
        }
        if (n == 0)
        {
            break;
        }
        try sink.write(sink.ctx, buf[0..n]);
        total += n;
    }
    return .{ .done = total };
}

/// One file of a Hugging Face repository at a commit.
pub const RepoFile = struct {
    name: []const u8,
    bytes: u64,
    /// The SHA-256 Hugging Face publishes for a large (LFS) file.
    sha256: ?[32]u8,
    /// The git blob id, which is all a small file has.
    git: ?[20]u8,
};

pub const RepoInfo = struct {
    commit: []const u8,
    files: []RepoFile,
    gated: bool,
};

/// Reads a repository's files at `rev` (a branch, tag or commit) and the commit it names.
pub fn repoInfo(a: std.mem.Allocator, repo: []const u8, rev: []const u8, token: ?[]const u8) !RepoInfo
{
    if (!validRepo(repo) or !validPart(rev))
    {
        return error.BadName;
    }
    const url = try std.fmt.allocPrint(a, "https://huggingface.co/api/models/{s}/revision/{s}?blobs=true", .{ repo, rev });
    const body = try getAll(a, url, token, 16 << 20);
    return parseRepoInfo(a, body);
}

pub fn parseRepoInfo(a: std.mem.Allocator, body: []const u8) !RepoInfo
{
    const Lfs = struct { sha256: []const u8 = "", size: u64 = 0 };
    const Sibling = struct { rfilename: []const u8, size: ?u64 = null, blobId: ?[]const u8 = null, lfs: ?Lfs = null };
    const Info = struct { sha: []const u8, gated: std.json.Value = .{ .bool = false }, siblings: []const Sibling = &.{} };
    const info = std.json.parseFromSliceLeaky(Info, a, body, .{ .ignore_unknown_fields = true }) catch return error.BadRepoInfo;
    if (!validCommit(info.sha))
    {
        return error.BadRepoInfo;
    }
    var files: std.ArrayList(RepoFile) = .empty;
    for (info.siblings) |s|
    {
        var f: RepoFile = .{ .name = s.rfilename, .bytes = s.size orelse 0, .sha256 = null, .git = null };
        if (s.lfs) |l|
        {
            if (l.sha256.len == 64)
            {
                var h: [32]u8 = undefined;
                _ = std.fmt.hexToBytes(&h, l.sha256) catch return error.BadRepoInfo;
                f.sha256 = h;
                f.bytes = l.size;
            }
        }
        else if (s.blobId) |b|
        {
            if (b.len == 40)
            {
                var h: [20]u8 = undefined;
                _ = std.fmt.hexToBytes(&h, b) catch return error.BadRepoInfo;
                f.git = h;
            }
        }
        try files.append(a, f);
    }
    const gated = switch (info.gated)
    {
        .bool => |b| b,
        .string => true,
        else => false,
    };
    return .{ .commit = info.sha, .files = files.items, .gated = gated };
}

test "only Hugging Face hosts are allowed, over https" {
    try std.testing.expect(allowedHost("huggingface.co"));
    try std.testing.expect(allowedHost("cdn-lfs-us-1.hf.co"));
    try std.testing.expect(allowedHost("cas-bridge.xethub.hf.co"));
    try std.testing.expect(!allowedHost("huggingface.co.evil.com"));
    try std.testing.expect(!allowedHost("evilhuggingface.co"));
    try std.testing.expect(!allowedHost("example.com"));
    try std.testing.expect(!allowedHost(".hf.co"));
    try std.testing.expectEqualStrings("huggingface.co", httpsHost("https://huggingface.co/x/y").?);
    try std.testing.expectEqual(@as(?[]const u8, null), httpsHost("http://huggingface.co/x"));
    try std.testing.expectEqual(@as(?[]const u8, null), httpsHost("https://user@huggingface.co/x"));
    try std.testing.expectEqual(@as(?[]const u8, null), httpsHost("https://huggingface.co:8443/x"));
}

test "a download names a repository, a commit and a file, never a path" {
    const a = std.testing.allocator;
    const commit = "0123456789abcdef0123456789abcdef01234567";
    const url = try resolveUrl(a, "allenai/OLMoE-1B-7B-0924-Instruct", commit, "model-00001-of-00003.safetensors");
    defer a.free(url);
    try std.testing.expectEqualStrings("https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/resolve/" ++ commit ++ "/model-00001-of-00003.safetensors", url);
    try std.testing.expectError(error.BadName, resolveUrl(a, "allenai/OLMoE", commit, "../secrets"));
    try std.testing.expectError(error.BadName, resolveUrl(a, "allenai/OLMoE", commit, "/etc/passwd"));
    try std.testing.expectError(error.BadName, resolveUrl(a, "allenai/OLMoE", "main", "x.gguf"));
    try std.testing.expectError(error.BadName, resolveUrl(a, "allenai", commit, "x.gguf"));
    try std.testing.expectError(error.BadName, resolveUrl(a, "a/b/c", commit, "x.gguf"));
    try std.testing.expect(validRepoFile("sub/x.gguf"));
    try std.testing.expect(!validRepoFile("sub//x.gguf"));
    try std.testing.expect(!validRepoFile("sub/.git/config"));
}

test "a repository's files, sizes and published hashes are read from its API answer" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const body =
        \\{"id":"o/r","sha":"0123456789abcdef0123456789abcdef01234567","gated":false,"siblings":[
        \\{"rfilename":"config.json","size":2,"blobId":"9e26dfeeb6e641a33dae4961196235bdb965b21b"},
        \\{"rfilename":"m.gguf","size":10,"blobId":"aa","lfs":{"sha256":"ab00000000000000000000000000000000000000000000000000000000000000","size":10,"pointerSize":130}}]}
    ;
    const info = try parseRepoInfo(arena.allocator(), body);
    try std.testing.expectEqualStrings("0123456789abcdef0123456789abcdef01234567", info.commit);
    try std.testing.expectEqual(@as(usize, 2), info.files.len);
    try std.testing.expectEqual(@as(u8, 0x9e), info.files[0].git.?[0]);
    try std.testing.expectEqual(@as(u8, 0xab), info.files[1].sha256.?[0]);
    try std.testing.expectEqual(@as(u64, 10), info.files[1].bytes);
    try std.testing.expect(!info.gated);
}
