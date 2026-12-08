//! Decodes PNG and JPEG images into RGB (TASK-75). They come from whoever is chatting, so this
//! keeps Zig's bounds and overflow checks on in every build, and refuses large images before
//! allocating for them.
const std = @import("std");

pub const Error = error{ NotAnImage, BadImage, UnsupportedImage, ImageTooLarge, OutOfMemory };

pub const Image = struct {
    width: usize,
    height: usize,
    /// Rows of red, green, blue bytes, with transparency blended onto white.
    rgb: []u8,
};

pub const max_side = 16384;
pub const max_pixels = 24 << 20;

/// Decodes `bytes`; everything comes from `a`, best an arena.
pub fn decode(a: std.mem.Allocator, bytes: []const u8) Error!Image
{
    @setRuntimeSafety(true);
    if (std.mem.startsWith(u8, bytes, png_magic))
    {
        return decodePng(a, bytes);
    }
    if (std.mem.startsWith(u8, bytes, "\xff\xd8\xff"))
    {
        var j: Jpeg = .{ .a = a, .bytes = bytes };
        return j.decode();
    }
    return error.NotAnImage;
}

fn checkSize(width: usize, height: usize) Error!void
{
    if (width == 0 or height == 0)
    {
        return error.BadImage;
    }
    if (width > max_side or height > max_side or width * height > max_pixels)
    {
        return error.ImageTooLarge;
    }
}

const png_magic = "\x89PNG\r\n\x1a\n";

const Png = struct {
    width: usize,
    height: usize,
    depth: usize,
    color: u8,
    channels: usize,
    palette: []const u8 = &.{},
    trns: []const u8 = &.{},
    rgb: []u8,

    fn rowBytes(self: Png, w: usize) usize
    {
        @setRuntimeSafety(true);
        return (w * self.channels * self.depth + 7) / 8;
    }

    /// Sample `i` of a row, as stored.
    fn sample(self: Png, row: []const u8, i: usize) u16
    {
        @setRuntimeSafety(true);
        switch (self.depth)
        {
            8 => return row[i],
            16 => return std.mem.readInt(u16, row[2 * i ..][0..2], .big),
            else => {
                const bit = i * self.depth;
                const shift: u3 = @intCast(8 - self.depth - bit % 8);
                const mask = (@as(u16, 1) << @intCast(self.depth)) - 1;
                return (row[bit / 8] >> shift) & mask;
            },
        }
    }

    fn to8(self: Png, v: u16) u8
    {
        @setRuntimeSafety(true);
        if (self.depth == 16)
        {
            return @intCast(v >> 8);
        }
        const top = (@as(u32, 1) << @intCast(self.depth)) - 1;
        return @intCast(@as(u32, v) * 255 / top);
    }

    fn put(self: Png, row: []const u8, i: usize, x: usize, y: usize) Error!void
    {
        @setRuntimeSafety(true);
        var c: [3]u8 = undefined;
        var alpha: u32 = 255;
        if (self.color == 3)
        {
            const at: usize = self.sample(row, i);
            if (3 * at + 3 > self.palette.len)
            {
                return error.BadImage;
            }
            c = self.palette[3 * at ..][0..3].*;
            if (at < self.trns.len)
            {
                alpha = self.trns[at];
            }
        }
        else
        {
            var v: [4]u16 = undefined;
            for (0..self.channels) |k|
            {
                v[k] = self.sample(row, i * self.channels + k);
            }
            const colors: usize = if (self.color & 2 != 0) 3 else 1;
            for (0..3) |k|
            {
                c[k] = self.to8(v[if (colors == 3) k else 0]);
            }
            if (self.color & 4 != 0)
            {
                alpha = self.to8(v[colors]);
            }
            else if (self.trns.len >= 2 * colors)
            {
                var same = true;
                for (0..colors) |k|
                {
                    same = same and std.mem.readInt(u16, self.trns[2 * k ..][0..2], .big) == v[k];
                }
                alpha = if (same) 0 else 255;
            }
        }
        const out = self.rgb[(y * self.width + x) * 3 ..][0..3];
        for (out, c) |*o, s|
        {
            o.* = @intCast((@as(u32, s) * alpha + 255 * (255 - alpha) + 127) / 255);
        }
    }
};

fn paeth(a: u8, b: u8, c: u8) u8
{
    @setRuntimeSafety(true);
    const p = @as(i32, a) + b - c;
    const pa = @abs(p - a);
    const pb = @abs(p - b);
    const pc = @abs(p - c);
    if (pa <= pb and pa <= pc)
    {
        return a;
    }
    return if (pb <= pc) b else c;
}

fn decodePng(a: std.mem.Allocator, bytes: []const u8) Error!Image
{
    @setRuntimeSafety(true);
    var p: ?Png = null;
    var interlaced = false;
    var packed_data: std.ArrayList(u8) = .empty;
    var at: usize = png_magic.len;
    while (bytes.len - at >= 12)
    {
        const len: usize = std.mem.readInt(u32, bytes[at..][0..4], .big);
        if (len > bytes.len - at - 12)
        {
            return error.BadImage;
        }
        const kind = bytes[at + 4 ..][0..4];
        const body = bytes[at + 8 ..][0..len];
        at += len + 12;
        if (p == null)
        {
            if (!std.mem.eql(u8, kind, "IHDR") or len != 13)
            {
                return error.BadImage;
            }
            const w: usize = std.mem.readInt(u32, body[0..4], .big);
            const h: usize = std.mem.readInt(u32, body[4..8], .big);
            try checkSize(w, h);
            const depth = body[8];
            const color = body[9];
            const ok = switch (color)
            {
                0 => depth == 1 or depth == 2 or depth == 4 or depth == 8 or depth == 16,
                3 => depth == 1 or depth == 2 or depth == 4 or depth == 8,
                2, 4, 6 => depth == 8 or depth == 16,
                else => false,
            };
            if (!ok or body[10] != 0 or body[11] != 0 or body[12] > 1)
            {
                return error.BadImage;
            }
            interlaced = body[12] == 1;
            const channels: usize = switch (color)
            {
                2 => 3,
                4 => 2,
                6 => 4,
                else => 1,
            };
            p = .{ .width = w, .height = h, .depth = depth, .color = color, .channels = channels, .rgb = try a.alloc(u8, w * h * 3) };
        }
        else if (std.mem.eql(u8, kind, "PLTE"))
        {
            p.?.palette = body;
        }
        else if (std.mem.eql(u8, kind, "tRNS"))
        {
            p.?.trns = body;
        }
        else if (std.mem.eql(u8, kind, "IDAT"))
        {
            try packed_data.appendSlice(a, body);
        }
        else if (std.mem.eql(u8, kind, "IEND"))
        {
            break;
        }
    }
    const png = p orelse return error.BadImage;

    // The seven passes of an interlaced image: first pixel and spacing, across and down.
    const passes: []const [4]usize = if (interlaced)
        &.{ .{ 0, 0, 8, 8 }, .{ 4, 0, 8, 8 }, .{ 0, 4, 4, 8 }, .{ 2, 0, 4, 4 }, .{ 0, 2, 2, 4 }, .{ 1, 0, 2, 2 }, .{ 0, 1, 1, 2 } }
    else
        &.{.{ 0, 0, 1, 1 }};
    var in: std.Io.Reader = .fixed(packed_data.items);
    const window = try a.alloc(u8, std.compress.flate.max_window_len);
    var z: std.compress.flate.Decompress = .init(&in, .zlib, window);
    const full = png.rowBytes(png.width);
    var row = try a.alloc(u8, full);
    var above = try a.alloc(u8, full);
    const bpp = @max(1, png.channels * png.depth / 8);
    for (passes) |ps|
    {
        if (ps[0] >= png.width or ps[1] >= png.height)
        {
            continue;
        }
        const w = (png.width - ps[0] + ps[2] - 1) / ps[2];
        const h = (png.height - ps[1] + ps[3] - 1) / ps[3];
        const len = png.rowBytes(w);
        @memset(above, 0);
        for (0..h) |y|
        {
            var filter: [1]u8 = undefined;
            z.reader.readSliceAll(&filter) catch return error.BadImage;
            z.reader.readSliceAll(row[0..len]) catch return error.BadImage;
            for (row[0..len], 0..) |*v, i|
            {
                const left: u8 = if (i >= bpp) row[i - bpp] else 0;
                const corner: u8 = if (i >= bpp) above[i - bpp] else 0;
                v.* +%= switch (filter[0])
                {
                    0 => 0,
                    1 => left,
                    2 => above[i],
                    3 => @intCast((@as(u16, left) + above[i]) / 2),
                    4 => paeth(left, above[i], corner),
                    else => return error.BadImage,
                };
            }
            for (0..w) |i|
            {
                try png.put(row[0..len], i, ps[0] + i * ps[2], ps[1] + y * ps[3]);
            }
            std.mem.swap([]u8, &row, &above);
        }
    }
    return .{ .width = png.width, .height = png.height, .rgb = png.rgb };
}

const zigzag = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

/// A baseline or progressive JPEG, gray or three colors.
const Jpeg = struct {
    a: std.mem.Allocator,
    bytes: []const u8,
    at: usize = 2,
    width: usize = 0,
    height: usize = 0,
    progressive: bool = false,
    comps: [3]Comp = undefined,
    count: usize = 0,
    hmax: usize = 1,
    vmax: usize = 1,
    mcus_x: usize = 0,
    mcus_y: usize = 0,
    quant: [4]?[64]u16 = @splat(null),
    /// DC tables, then AC ones.
    huff: [2][4]?Huff = @splat(@splat(null)),
    restart: usize = 0,
    /// Adobe's marker says the colors are RGB as they are.
    rgb: bool = false,
    bits: u32 = 0,
    nbits: u6 = 0,
    eobrun: u32 = 0,

    const Comp = struct {
        id: u8,
        h: usize,
        v: usize,
        tq: u8,
        /// Blocks stored across and down, whole MCUs.
        bw: usize = 0,
        bh: usize = 0,
        coef: []i16 = &.{},
        pred: i32 = 0,
        dc: u8 = 0,
        ac: u8 = 0,
        pixels: []u8 = &.{},
    };

    const Huff = struct {
        /// The largest code of each length, or -1, and what to add to a code to find its value.
        max: [17]i32 = @splat(-1),
        delta: [17]i32 = @splat(0),
        values: [256]u8 = @splat(0),
        count: usize = 0,
    };

    /// Far more scans than a real progressive file has.
    const max_scans = 64;

    fn decode(self: *Jpeg) Error!Image
    {
        @setRuntimeSafety(true);
        var scans: usize = 0;
        while (true)
        {
            const marker = self.nextMarker() orelse
            {
                // A file cut short still shows what it has.
                if (scans > 0)
                {
                    break;
                }
                return error.BadImage;
            };
            if (marker == 0xd9)
            {
                break;
            }
            if (marker == 0x01 or (marker >= 0xd0 and marker <= 0xd8))
            {
                continue;
            }
            if (self.bytes.len - self.at < 2)
            {
                return error.BadImage;
            }
            const len: usize = std.mem.readInt(u16, self.bytes[self.at..][0..2], .big);
            if (len < 2 or len > self.bytes.len - self.at)
            {
                return error.BadImage;
            }
            const seg = self.bytes[self.at + 2 .. self.at + len];
            self.at += len;
            switch (marker)
            {
                0xc0, 0xc1, 0xc2 => try self.frame(seg, marker == 0xc2),
                0xc3, 0xc5...0xc7, 0xc9...0xcb, 0xcd...0xcf => return error.UnsupportedImage,
                0xc4 => try self.tables(seg),
                0xdb => try self.quants(seg),
                0xdd => {
                    if (seg.len < 2)
                    {
                        return error.BadImage;
                    }
                    self.restart = std.mem.readInt(u16, seg[0..2], .big);
                },
                0xee => {
                    if (seg.len >= 12 and std.mem.eql(u8, seg[0..5], "Adobe"))
                    {
                        self.rgb = seg[11] == 0;
                    }
                },
                0xda => {
                    scans += 1;
                    if (scans > max_scans)
                    {
                        return error.BadImage;
                    }
                    try self.scan(seg);
                },
                else => {},
            }
        }
        if (scans == 0)
        {
            return error.BadImage;
        }
        return self.finish();
    }

    fn nextMarker(self: *Jpeg) ?u8
    {
        @setRuntimeSafety(true);
        while (self.at + 1 < self.bytes.len)
        {
            const b = self.bytes[self.at + 1];
            if (self.bytes[self.at] == 0xff and b != 0 and b != 0xff)
            {
                self.at += 2;
                return b;
            }
            self.at += 1;
        }
        return null;
    }

    fn quants(self: *Jpeg, seg: []const u8) Error!void
    {
        @setRuntimeSafety(true);
        var i: usize = 0;
        while (i < seg.len)
        {
            const wide = seg[i] >> 4;
            const id = seg[i] & 15;
            i += 1;
            if (wide > 1 or id > 3 or seg.len - i < 64 * (@as(usize, wide) + 1))
            {
                return error.BadImage;
            }
            var t: [64]u16 = undefined;
            for (zigzag) |z|
            {
                if (wide == 1)
                {
                    t[z] = std.mem.readInt(u16, seg[i..][0..2], .big);
                    i += 2;
                }
                else
                {
                    t[z] = seg[i];
                    i += 1;
                }
            }
            self.quant[id] = t;
        }
    }

    fn tables(self: *Jpeg, seg: []const u8) Error!void
    {
        @setRuntimeSafety(true);
        var i: usize = 0;
        while (i < seg.len)
        {
            const class = seg[i] >> 4;
            const id = seg[i] & 15;
            if (class > 1 or id > 3 or seg.len - i < 17)
            {
                return error.BadImage;
            }
            const counts = seg[i + 1 ..][0..16];
            i += 17;
            var t: Huff = .{};
            var code: i32 = 0;
            for (counts, 1..) |n, len|
            {
                t.delta[len] = @as(i32, @intCast(t.count)) - code;
                if (n > 0)
                {
                    code += n;
                    t.count += n;
                    t.max[len] = code - 1;
                }
                if (t.count > 256 or code > @as(i32, 1) << @intCast(len))
                {
                    return error.BadImage;
                }
                code *= 2;
            }
            if (seg.len - i < t.count)
            {
                return error.BadImage;
            }
            @memcpy(t.values[0..t.count], seg[i..][0..t.count]);
            i += t.count;
            self.huff[class][id] = t;
        }
    }

    fn frame(self: *Jpeg, seg: []const u8, progressive: bool) Error!void
    {
        @setRuntimeSafety(true);
        if (self.count > 0 or seg.len < 6)
        {
            return error.BadImage;
        }
        if (seg[0] != 8)
        {
            return error.UnsupportedImage;
        }
        self.height = std.mem.readInt(u16, seg[1..3], .big);
        self.width = std.mem.readInt(u16, seg[3..5], .big);
        try checkSize(self.width, self.height);
        const n: usize = seg[5];
        if (n != 1 and n != 3)
        {
            return error.UnsupportedImage;
        }
        if (seg.len < 6 + 3 * n)
        {
            return error.BadImage;
        }
        for (self.comps[0..n], 0..) |*c, i|
        {
            const s = seg[6 + 3 * i ..][0..3];
            c.* = .{ .id = s[0], .h = s[1] >> 4, .v = s[1] & 15, .tq = s[2] };
            if (c.h < 1 or c.h > 4 or c.v < 1 or c.v > 4 or c.tq > 3)
            {
                return error.BadImage;
            }
            if (n == 1)
            {
                c.h = 1;
                c.v = 1;
            }
            self.hmax = @max(self.hmax, c.h);
            self.vmax = @max(self.vmax, c.v);
        }
        self.mcus_x = (self.width + 8 * self.hmax - 1) / (8 * self.hmax);
        self.mcus_y = (self.height + 8 * self.vmax - 1) / (8 * self.vmax);
        for (self.comps[0..n]) |*c|
        {
            c.bw = self.mcus_x * c.h;
            c.bh = self.mcus_y * c.v;
            // Odd sampling factors can ask for far more blocks than the picture has pixels.
            if (c.bw * c.bh * 64 > 2 * max_pixels)
            {
                return error.ImageTooLarge;
            }
            c.coef = try self.a.alloc(i16, c.bw * c.bh * 64);
            @memset(c.coef, 0);
        }
        self.progressive = progressive;
        self.count = n;
    }

    const Scan = struct { ss: usize, se: usize, ah: u4, al: u4 };

    fn scan(self: *Jpeg, seg: []const u8) Error!void
    {
        @setRuntimeSafety(true);
        if (self.count == 0 or seg.len < 1)
        {
            return error.BadImage;
        }
        const n: usize = seg[0];
        if (n < 1 or n > self.count or seg.len < 4 + 2 * n)
        {
            return error.BadImage;
        }
        var list: [3]*Comp = undefined;
        for (0..n) |i|
        {
            list[i] = for (self.comps[0..self.count]) |*c|
            {
                if (c.id == seg[1 + 2 * i])
                {
                    break c;
                }
            } else return error.BadImage;
            list[i].dc = seg[2 + 2 * i] >> 4;
            list[i].ac = seg[2 + 2 * i] & 15;
            if (list[i].dc > 3 or list[i].ac > 3)
            {
                return error.BadImage;
            }
        }
        const tail = seg[1 + 2 * n ..][0..3];
        var s: Scan = .{ .ss = tail[0], .se = tail[1], .ah = @intCast(tail[2] >> 4), .al = @intCast(tail[2] & 15) };
        if (!self.progressive)
        {
            s = .{ .ss = 0, .se = 63, .ah = 0, .al = 0 };
        }
        else if (s.ss > s.se or s.se > 63 or s.al > 13 or (s.ss == 0 and s.se != 0) or (s.ss > 0 and n != 1))
        {
            return error.BadImage;
        }
        self.resetBits();
        var w = self.mcus_x;
        var h = self.mcus_y;
        if (n == 1)
        {
            // A scan of one component has only the blocks the picture covers.
            w = blocksFor(self.width, list[0].h, self.hmax);
            h = blocksFor(self.height, list[0].v, self.vmax);
        }
        var left = self.restart;
        for (0..h) |y|
        {
            for (0..w) |x|
            {
                if (self.restart > 0)
                {
                    if (left == 0)
                    {
                        if (!self.takeRestart())
                        {
                            return;
                        }
                        left = self.restart;
                    }
                    left -= 1;
                }
                if (n == 1)
                {
                    try self.block(list[0], x, y, s);
                    continue;
                }
                for (list[0..n]) |c|
                {
                    for (0..c.v) |by|
                    {
                        for (0..c.h) |bx|
                        {
                            try self.block(c, x * c.h + bx, y * c.v + by, s);
                        }
                    }
                }
            }
        }
    }

    fn blocksFor(size: usize, factor: usize, most: usize) usize
    {
        @setRuntimeSafety(true);
        return ((size * factor + most - 1) / most + 7) / 8;
    }

    fn resetBits(self: *Jpeg) void
    {
        @setRuntimeSafety(true);
        self.bits = 0;
        self.nbits = 0;
        self.eobrun = 0;
        for (&self.comps) |*c|
        {
            c.pred = 0;
        }
    }

    /// Moves past a restart marker; false if another marker, or the end, comes first.
    fn takeRestart(self: *Jpeg) bool
    {
        @setRuntimeSafety(true);
        const from = self.at;
        if (self.nextMarker()) |m|
        {
            if (m >= 0xd0 and m <= 0xd7)
            {
                self.resetBits();
                return true;
            }
        }
        self.at = from;
        return false;
    }

    /// The next bit; zeros once the data runs into a marker.
    fn bit(self: *Jpeg) u1
    {
        @setRuntimeSafety(true);
        if (self.nbits == 0)
        {
            var b: u8 = 0;
            if (self.at < self.bytes.len)
            {
                b = self.bytes[self.at];
                if (b != 0xff)
                {
                    self.at += 1;
                }
                else if (self.at + 1 < self.bytes.len and self.bytes[self.at + 1] == 0)
                {
                    self.at += 2;
                }
                else
                {
                    b = 0;
                }
            }
            self.bits = b;
            self.nbits = 8;
        }
        self.nbits -= 1;
        return @intCast((self.bits >> @intCast(self.nbits)) & 1);
    }

    fn take(self: *Jpeg, n: usize) u32
    {
        @setRuntimeSafety(true);
        var v: u32 = 0;
        for (0..n) |_|
        {
            v = v << 1 | self.bit();
        }
        return v;
    }

    fn symbol(self: *Jpeg, class: usize, id: u8) Error!u8
    {
        @setRuntimeSafety(true);
        const t = if (self.huff[class][id]) |*h| h else return error.BadImage;
        var code: i32 = 0;
        for (1..17) |len|
        {
            code = code << 1 | self.bit();
            if (code <= t.max[len])
            {
                const i = code + t.delta[len];
                if (i < 0 or i >= t.count)
                {
                    return error.BadImage;
                }
                return t.values[@intCast(i)];
            }
        }
        return error.BadImage;
    }

    /// An `n`-bit value whose top bit is its sign.
    fn signed(self: *Jpeg, n: usize) Error!i32
    {
        @setRuntimeSafety(true);
        if (n == 0)
        {
            return 0;
        }
        if (n > 15)
        {
            return error.BadImage;
        }
        const v: i32 = @intCast(self.take(n));
        const half = @as(i32, 1) << @intCast(n - 1);
        return if (v < half) v - 2 * half + 1 else v;
    }

    fn narrow(v: i32) Error!i16
    {
        @setRuntimeSafety(true);
        return std.math.cast(i16, v) orelse error.BadImage;
    }

    fn block(self: *Jpeg, c: *Comp, x: usize, y: usize, s: Scan) Error!void
    {
        @setRuntimeSafety(true);
        const b = c.coef[(y * c.bw + x) * 64 ..][0..64];
        if (s.ss == 0)
        {
            if (s.ah > 0)
            {
                if (self.bit() == 1)
                {
                    b[0] = try narrow(@as(i32, b[0]) | @as(i32, 1) << s.al);
                }
                return;
            }
            c.pred += try self.signed(try self.symbol(0, c.dc));
            if (@abs(c.pred) > 1 << 16)
            {
                return error.BadImage;
            }
            b[0] = try narrow(c.pred << s.al);
            if (self.progressive)
            {
                return;
            }
        }
        var k = @max(s.ss, 1);
        if (!self.progressive)
        {
            while (k < 64)
            {
                const rs = try self.symbol(1, c.ac);
                const size = rs & 15;
                if (size == 0)
                {
                    if (rs != 0xf0)
                    {
                        break;
                    }
                    k += 16;
                    continue;
                }
                k += rs >> 4;
                if (k > 63)
                {
                    return error.BadImage;
                }
                b[zigzag[k]] = try narrow(try self.signed(size));
                k += 1;
            }
            return;
        }
        if (s.ah == 0)
        {
            if (self.eobrun > 0)
            {
                self.eobrun -= 1;
                return;
            }
            while (k <= s.se)
            {
                const rs = try self.symbol(1, c.ac);
                const run = rs >> 4;
                const size = rs & 15;
                if (size == 0)
                {
                    if (run < 15)
                    {
                        self.eobrun = (@as(u32, 1) << @intCast(run)) - 1 + self.take(run);
                        break;
                    }
                    k += 16;
                    continue;
                }
                k += run;
                if (k > s.se)
                {
                    return error.BadImage;
                }
                b[zigzag[k]] = try narrow(try self.signed(size) << s.al);
                k += 1;
            }
            return;
        }
        // A refining scan: one more bit of each value seen so far, and new ones of size one.
        const one = @as(i32, 1) << s.al;
        if (self.eobrun == 0)
        {
            while (k <= s.se)
            {
                const rs = try self.symbol(1, c.ac);
                var run = rs >> 4;
                var new: i32 = 0;
                if (rs & 15 == 0)
                {
                    if (run < 15)
                    {
                        self.eobrun = (@as(u32, 1) << @intCast(run)) + self.take(run);
                        break;
                    }
                }
                else
                {
                    new = if (self.bit() == 1) one else -one;
                }
                while (k <= s.se)
                {
                    const v = &b[zigzag[k]];
                    k += 1;
                    if (v.* != 0)
                    {
                        try self.refine(v, one);
                    }
                    else if (run == 0)
                    {
                        v.* = try narrow(new);
                        break;
                    }
                    else
                    {
                        run -= 1;
                    }
                }
            }
        }
        if (self.eobrun > 0)
        {
            while (k <= s.se) : (k += 1)
            {
                const v = &b[zigzag[k]];
                if (v.* != 0)
                {
                    try self.refine(v, one);
                }
            }
            self.eobrun -= 1;
        }
    }

    fn refine(self: *Jpeg, v: *i16, one: i32) Error!void
    {
        @setRuntimeSafety(true);
        if (self.bit() == 1 and @abs(@as(i32, v.*)) & @as(u32, @intCast(one)) == 0)
        {
            v.* = try narrow(if (v.* > 0) @as(i32, v.*) + one else @as(i32, v.*) - one);
        }
    }

    /// Cosines of the inverse transform, by output then frequency.
    const cosines = blk: {
        @setEvalBranchQuota(10000);
        var t: [8][8]f32 = undefined;
        for (0..8) |x|
        {
            for (0..8) |u|
            {
                const scale: f64 = if (u == 0) 0.35355339059327373 else 0.5;
                t[x][u] = @floatCast(scale * @cos(@as(f64, @floatFromInt((2 * x + 1) * u)) * std.math.pi / 16.0));
            }
        }
        break :blk t;
    };

    fn inverse(coef: *const [64]i16, q: *const [64]u16, out: *[64]u8) void
    {
        @setRuntimeSafety(true);
        var half: [64]f32 = undefined;
        for (0..8) |v|
        {
            for (0..8) |x|
            {
                var sum: f32 = 0;
                for (0..8) |u|
                {
                    sum += cosines[x][u] * @as(f32, @floatFromInt(@as(i32, coef[v * 8 + u]) * q[v * 8 + u]));
                }
                half[v * 8 + x] = sum;
            }
        }
        for (0..8) |y|
        {
            for (0..8) |x|
            {
                var sum: f32 = 128;
                for (0..8) |v|
                {
                    sum += cosines[y][v] * half[v * 8 + x];
                }
                out[y * 8 + x] = byte(sum);
            }
        }
    }

    fn byte(v: f32) u8
    {
        @setRuntimeSafety(true);
        return @intFromFloat(std.math.clamp(@round(v), 0, 255));
    }

    /// A component's pixel at the picture's (x, y), blending between its own pixels where it has fewer.
    fn at2(self: *const Jpeg, c: *const Comp, x: usize, y: usize) f32
    {
        @setRuntimeSafety(true);
        const row = c.bw * 8;
        if (c.h == self.hmax and c.v == self.vmax)
        {
            return @floatFromInt(c.pixels[y * row + x]);
        }
        const w = (self.width * c.h + self.hmax - 1) / self.hmax;
        const h = (self.height * c.v + self.vmax - 1) / self.vmax;
        const xs = spot(x, c.h, self.hmax, w);
        const ys = spot(y, c.v, self.vmax, h);
        const p = c.pixels;
        const top = lerp(p[ys.lo * row + xs.lo], p[ys.lo * row + xs.hi], xs.t);
        const low = lerp(p[ys.hi * row + xs.lo], p[ys.hi * row + xs.hi], xs.t);
        return top + (low - top) * ys.t;
    }

    fn lerp(p: u8, q: u8, t: f32) f32
    {
        const f: f32 = @floatFromInt(p);
        return f + (@as(f32, @floatFromInt(q)) - f) * t;
    }

    fn spot(x: usize, factor: usize, most: usize, size: usize) struct { lo: usize, hi: usize, t: f32 }
    {
        @setRuntimeSafety(true);
        const s = (@as(f32, @floatFromInt(x)) + 0.5) * @as(f32, @floatFromInt(factor)) / @as(f32, @floatFromInt(most)) - 0.5;
        const c = std.math.clamp(s, 0, @as(f32, @floatFromInt(size - 1)));
        const lo: usize = @intFromFloat(@floor(c));
        return .{ .lo = lo, .hi = @min(lo + 1, size - 1), .t = c - @floor(c) };
    }

    fn finish(self: *Jpeg) Error!Image
    {
        @setRuntimeSafety(true);
        for (self.comps[0..self.count]) |*c|
        {
            const q = if (self.quant[c.tq]) |*t| t else return error.BadImage;
            c.pixels = try self.a.alloc(u8, c.bw * c.bh * 64);
            for (0..c.bh) |by|
            {
                for (0..c.bw) |bx|
                {
                    var px: [64]u8 = undefined;
                    inverse(c.coef[(by * c.bw + bx) * 64 ..][0..64], q, &px);
                    for (0..8) |y|
                    {
                        @memcpy(c.pixels[((by * 8 + y) * c.bw + bx) * 8 ..][0..8], px[y * 8 ..][0..8]);
                    }
                }
            }
        }
        const out = try self.a.alloc(u8, self.width * self.height * 3);
        for (0..self.height) |y|
        {
            for (0..self.width) |x|
            {
                const o = out[(y * self.width + x) * 3 ..][0..3];
                const l = self.at2(&self.comps[0], x, y);
                if (self.count == 1)
                {
                    @memset(o, byte(l));
                    continue;
                }
                const b = self.at2(&self.comps[1], x, y);
                const r = self.at2(&self.comps[2], x, y);
                if (self.rgb)
                {
                    o.* = .{ byte(l), byte(b), byte(r) };
                    continue;
                }
                o.* = .{ byte(l + 1.402 * (r - 128)), byte(l - 0.344136 * (b - 128) - 0.714136 * (r - 128)), byte(l + 1.772 * (b - 128)) };
            }
        }
        return .{ .width = self.width, .height = self.height, .rgb = out };
    }
};

/// The largest and mean difference between a decoded fixture and Pillow's pixels.
fn compare(comptime name: []const u8) !struct { most: u32, mean: f64 }
{
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try decode(arena.allocator(), @embedFile("image_tests/" ++ name));
    const want = @embedFile("image_tests/" ++ name ++ ".rgb");
    try std.testing.expectEqual(@as(usize, 45), got.width);
    try std.testing.expectEqual(@as(usize, 37), got.height);
    try std.testing.expectEqual(want.len, got.rgb.len);
    var most: u32 = 0;
    var sum: u64 = 0;
    for (want, got.rgb) |p, q|
    {
        const d = @abs(@as(i32, p) - q);
        most = @max(most, d);
        sum += d;
    }
    return .{ .most = most, .mean = @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(want.len)) };
}

test "PNG images decode exactly"
{
    inline for (.{ "rgb.png", "gray.png", "palette.png", "bits1.png", "rgba.png", "gray16.png", "adam7.png" }) |name|
    {
        const d = try compare(name);
        std.testing.expect(d.most <= 1) catch |err|
        {
            std.debug.print("{s}: off by {d}\n", .{ name, d.most });
            return err;
        };
    }
}

test "JPEG images decode as Pillow does"
{
    inline for (.{ "base444.jpg", "base420.jpg", "prog420.jpg", "gray.jpg", "restart.jpg" }) |name|
    {
        const d = try compare(name);
        std.testing.expect(d.mean < 1.5) catch |err|
        {
            std.debug.print("{s}: mean {d:.2}, most {d}\n", .{ name, d.mean, d.most });
            return err;
        };
    }
}

test "damaged images give an error or a picture, never a crash"
{
    var prng: std.Random.DefaultPrng = .init(75);
    const rand = prng.random();
    inline for (.{ "rgb.png", "adam7.png", "palette.png", "base420.jpg", "prog420.jpg", "restart.jpg" }) |name|
    {
        const good = @embedFile("image_tests/" ++ name);
        for (0..400) |round|
        {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const bad = try a.dupe(u8, good);
            for (0..1 + round % 8) |_|
            {
                bad[rand.uintLessThan(usize, bad.len)] = rand.int(u8);
            }
            const end = if (round % 3 == 0) rand.uintLessThan(usize, bad.len) else bad.len;
            _ = decode(a, bad[0..end]) catch {};
        }
    }
}
