//! A small backtracking regex engine for pre-tokenizer patterns (TASK-47). It matches as
//! Oniguruma does for the constructs those patterns use, and refuses anything else by name.
//!
//! Supported: literals, `.`, alternation, groups (`(...)`, `(?:...)`, `(?i:...)` over literals and case-folded classes),
//! `$` (end of line), lookahead (`(?=...)`, `(?!...)`), greedy `?`, `*`, `+` and `{m,n}`, possessive `?+`, `*+` and `++`, classes with ranges,
//! negation, nested classes and `&&`, and the escapes \r \n \t \f \v \s \S \xHH \uHHHH and
//! \p{...} or \P{...} for L, Lu, Ll, Lt, Lm, Lo, M, N, P, S and Han.
const std = @import("std");
const unicode = @import("unicode.zig");

pub const Error = error{ Unsupported, OutOfMemory };

/// Why `compile` refused a pattern: the construct, and the code point offset it was found at.
pub const Diag = struct {
    what: []const u8 = "",
    at: usize = 0,
};

/// A backtracking choice: where to resume when the current path fails.
pub const Frame = struct { pc: u32, pos: u32 };

const Prop = enum { letter, upper, lower, title, modifier, other_letter, mark, number, punct, symbol, han, space };

const prop_names = [_]struct { name: []const u8, prop: Prop }{
    .{ .name = "L", .prop = .letter },
    .{ .name = "Lu", .prop = .upper },
    .{ .name = "Ll", .prop = .lower },
    .{ .name = "Lt", .prop = .title },
    .{ .name = "Lm", .prop = .modifier },
    .{ .name = "Lo", .prop = .other_letter },
    .{ .name = "M", .prop = .mark },
    .{ .name = "N", .prop = .number },
    .{ .name = "P", .prop = .punct },
    .{ .name = "S", .prop = .symbol },
    .{ .name = "Han", .prop = .han },
};

fn hasProp(p: Prop, cp: u21) bool
{
    return switch (p) {
        .letter => unicode.isLetter(cp),
        .upper => unicode.isUpper(cp) and !unicode.isTitle(cp),
        .lower => unicode.isLower(cp),
        .title => unicode.isTitle(cp),
        .modifier => unicode.isModifier(cp),
        .other_letter => unicode.isOtherLetter(cp) and !unicode.isModifier(cp),
        .mark => unicode.isMark(cp),
        .number => unicode.isNumber(cp),
        .punct => unicode.isPunctuation(cp),
        .symbol => unicode.isSymbol(cp),
        .han => unicode.isHan(cp),
        .space => unicode.isSpace(cp),
    };
}

const Item = union(enum) {
    range: [2]u21,
    prop: struct { p: Prop, neg: bool },
    class: u32,
};

const Class = struct {
    neg: bool,
    items: []const Item,
    /// After `&&`: a class every match must also be in.
    also: ?u32 = null,
};

const Op = union(enum) {
    char: u21,
    /// A literal under `(?i:...)`, stored folded.
    fold: u21,
    class: u32,
    /// A class under `(?i:...)` whose members are all case-folded: tested with the code point's fold.
    fold_class: u32,
    any,
    /// `$`: the end of the text or just before a newline, matching nothing.
    eol,
    jmp: u32,
    /// Tries the first target, then the second if that path fails.
    split: [2]u32,
    /// A lookahead: the program from the next op up to its `match`, then `next`.
    look: struct { neg: bool, next: u32 },
    /// A possessive repeat: the program from the next op up to its `match`, kept as first matched, then `next`.
    atomic: u32,
    match,
};

const Node = union(enum) {
    char: u21,
    fold: u21,
    class: u32,
    fold_class: u32,
    any,
    eol,
    cat: []const u32,
    alt: []const u32,
    repeat: struct { sub: u32, min: u32, max: ?u32 },
    look: struct { sub: u32, neg: bool },
    atomic: u32,
};

/// The most copies of one repeated part a program may hold.
const max_copies = 64;

pub const Regex = struct {
    ops: []const Op,
    classes: []const Class,

    /// Compiles valid UTF-8 `src`; allocations stay in `a` for the regex's life.
    pub fn compile(a: std.mem.Allocator, src: []const u8, diag: ?*Diag) Error!Regex
    {
        var cps: std.ArrayList(u21) = .empty;
        var view = (std.unicode.Utf8View.init(src) catch return refuse(diag, "invalid UTF-8", 0)).iterator();
        while (view.nextCodepoint()) |cp|
        {
            try cps.append(a, cp);
        }
        var p: Parser = .{ .a = a, .diag = diag, .src = cps.items };
        const root = try p.parseAlt();
        if (p.i < p.src.len)
        {
            return p.fail("an unmatched )");
        }
        try p.emit(root);
        _ = try p.op(.match);
        return .{ .ops = p.ops.items, .classes = p.classes.items };
    }

    /// The end of the match starting at `i` in `cps`, or null if none matches or it is empty.
    /// Lookahead sees nothing past the end of `cps`.
    pub fn matchAt(self: *const Regex, gpa: std.mem.Allocator, stack: *std.ArrayList(Frame), cps: []const u21, i: usize) !?usize
    {
        const end = try self.run(gpa, stack, cps, 0, i) orelse return null;
        return if (end > i) end else null;
    }

    fn run(self: *const Regex, gpa: std.mem.Allocator, stack: *std.ArrayList(Frame), cps: []const u21, start: u32, from: usize) !?usize
    {
        const base = stack.items.len;
        defer stack.shrinkRetainingCapacity(base);
        var pc: u32 = start;
        var pos: usize = from;
        while (true)
        {
            const ok = switch (self.ops[pc]) {
                .char => |c| pos < cps.len and cps[pos] == c,
                .fold => |c| pos < cps.len and unicode.fold(cps[pos]) == c,
                .class => |ci| pos < cps.len and self.inClass(ci, cps[pos]),
                .fold_class => |ci| pos < cps.len and self.inClass(ci, unicode.fold(cps[pos])),
                .any => pos < cps.len and cps[pos] != '\n',
                .eol => blk: {
                    if (pos == cps.len or cps[pos] == '\n')
                    {
                        pc += 1;
                        continue;
                    }
                    break :blk false;
                },
                .jmp => |t| {
                    pc = t;
                    continue;
                },
                .split => |s| {
                    try stack.append(gpa, .{ .pc = s[1], .pos = @intCast(pos) });
                    pc = s[0];
                    continue;
                },
                .look => |l| blk: {
                    const hit = try self.run(gpa, stack, cps, pc + 1, pos) != null;
                    if (hit != l.neg)
                    {
                        pc = l.next;
                        continue;
                    }
                    break :blk false;
                },
                .atomic => |next| blk: {
                    if (try self.run(gpa, stack, cps, pc + 1, pos)) |end|
                    {
                        pc = next;
                        pos = end;
                        continue;
                    }
                    break :blk false;
                },
                .match => return pos,
            };
            if (ok)
            {
                pc += 1;
                pos += 1;
                continue;
            }
            if (stack.items.len == base)
            {
                return null;
            }
            const f = stack.pop().?;
            pc = f.pc;
            pos = f.pos;
        }
    }

    fn inClass(self: *const Regex, ci: u32, cp: u21) bool
    {
        const c = self.classes[ci];
        var hit = false;
        for (c.items) |it|
        {
            const in = switch (it) {
                .range => |r| cp >= r[0] and cp <= r[1],
                .prop => |pr| hasProp(pr.p, cp) != pr.neg,
                .class => |sub| self.inClass(sub, cp),
            };
            if (in)
            {
                hit = true;
                break;
            }
        }
        if (hit)
        {
            if (c.also) |x|
            {
                hit = self.inClass(x, cp);
            }
        }
        return hit != c.neg;
    }
};

fn refuse(diag: ?*Diag, what: []const u8, at: usize) Error
{
    if (diag) |d|
    {
        d.* = .{ .what = what, .at = at };
    }
    return error.Unsupported;
}

const Escaped = union(enum) { char: u21, item: Item };

const not_folded = "a class inside (?i:...) with members that are not their own case fold";

const Parser = struct {
    a: std.mem.Allocator,
    diag: ?*Diag,
    src: []const u21,
    i: usize = 0,
    fold: bool = false,
    nodes: std.ArrayList(Node) = .empty,
    classes: std.ArrayList(Class) = .empty,
    ops: std.ArrayList(Op) = .empty,

    fn fail(self: *const Parser, what: []const u8) Error
    {
        return refuse(self.diag, what, self.i);
    }

    fn peek(self: *const Parser) ?u21
    {
        return self.at(0);
    }

    fn at(self: *const Parser, k: usize) ?u21
    {
        return if (self.i + k < self.src.len) self.src[self.i + k] else null;
    }

    fn add(self: *Parser, n: Node) Error!u32
    {
        try self.nodes.append(self.a, n);
        return @intCast(self.nodes.items.len - 1);
    }

    fn parseAlt(self: *Parser) Error!u32
    {
        var alts: std.ArrayList(u32) = .empty;
        try alts.append(self.a, try self.parseCat());
        while (self.peek() == '|')
        {
            self.i += 1;
            try alts.append(self.a, try self.parseCat());
        }
        if (alts.items.len == 1)
        {
            return alts.items[0];
        }
        return self.add(.{ .alt = alts.items });
    }

    fn parseCat(self: *Parser) Error!u32
    {
        var items: std.ArrayList(u32) = .empty;
        while (self.peek()) |c|
        {
            if (c == '|' or c == ')')
            {
                break;
            }
            const atom = try self.parseAtom();
            try items.append(self.a, try self.parseQuant(atom));
        }
        return self.add(.{ .cat = items.items });
    }

    fn parseQuant(self: *Parser, atom: u32) Error!u32
    {
        const c = self.peek() orelse return atom;
        var min: u32 = 0;
        var max: ?u32 = null;
        switch (c)
        {
            '?' => max = 1,
            '*' => {},
            '+' => min = 1,
            '{' => {
                self.i += 1;
                min = try self.number();
                max = min;
                if (self.peek() == ',')
                {
                    self.i += 1;
                    max = if (self.peek() == '}') null else try self.number();
                }
                if (self.peek() != '}')
                {
                    return self.fail("an unclosed {");
                }
                if (max != null and max.? < min)
                {
                    return self.fail("a repeat whose maximum is below its minimum");
                }
            },
            else => return atom,
        }
        self.i += 1;
        // Oniguruma's Ruby syntax, which Hugging Face's tokenizers library uses, reads `{m,n}+` as a repeat of a repeat.
        const possessive = c != '{' and self.peek() == '+';
        if (possessive)
        {
            self.i += 1;
        }
        if (self.peek()) |n|
        {
            switch (n)
            {
                '?' => return self.fail(if (possessive) "a repeat of a repeat" else "a lazy repeat"),
                '+', '*', '{' => return self.fail("a repeat of a repeat"),
                else => {},
            }
        }
        const rep = try self.add(.{ .repeat = .{ .sub = atom, .min = min, .max = max } });
        return if (possessive) self.add(.{ .atomic = rep }) else rep;
    }

    fn number(self: *Parser) Error!u32
    {
        var n: u32 = 0;
        var digits: usize = 0;
        while (self.peek()) |c|
        {
            if (c < '0' or c > '9')
            {
                break;
            }
            n = n * 10 + (c - '0');
            digits += 1;
            self.i += 1;
            if (n > max_copies)
            {
                return self.fail("a repeat count above 64");
            }
        }
        if (digits == 0)
        {
            return self.fail("a { without a count");
        }
        return n;
    }

    fn parseAtom(self: *Parser) Error!u32
    {
        const c = self.src[self.i];
        switch (c)
        {
            '(' => return self.parseGroup(),
            '[' => {
                self.i += 1;
                const ci = try self.parseClass();
                if (!self.fold)
                {
                    return self.add(.{ .class = ci });
                }
                // Exact when every member is its own case fold: then a code point matches by its fold (Ling 2's [sdmt], TASK-48).
                const cls = self.classes.items[ci];
                if (cls.neg or cls.also != null)
                {
                    return self.fail(not_folded);
                }
                for (cls.items) |it|
                {
                    if (it != .range or it.range[1] - it.range[0] > 4096)
                    {
                        return self.fail(not_folded);
                    }
                    var cp = it.range[0];
                    while (true)
                    {
                        if (unicode.fold(cp) != cp)
                        {
                            return self.fail(not_folded);
                        }
                        if (cp == it.range[1])
                        {
                            break;
                        }
                        cp += 1;
                    }
                }
                return self.add(.{ .fold_class = ci });
            },
            '.' => {
                self.i += 1;
                return self.add(.any);
            },
            '\\' => return self.parseEscape(),
            '*', '+', '?', '{' => return self.fail("a repeat with nothing before it"),
            '$' => {
                self.i += 1;
                return self.add(.eol);
            },
            '^' => return self.fail("an anchor"),
            else => {},
        }
        self.i += 1;
        return self.literal(c);
    }

    fn literal(self: *Parser, c: u21) Error!u32
    {
        return self.add(if (self.fold) .{ .fold = unicode.fold(c) } else .{ .char = c });
    }

    fn parseGroup(self: *Parser) Error!u32
    {
        self.i += 1;
        const Kind = enum { plain, look, not_look };
        var kind: Kind = .plain;
        const outer = self.fold;
        defer self.fold = outer;
        if (self.peek() == '?')
        {
            self.i += 1;
            const k = self.peek() orelse return self.fail("an unclosed (");
            if (k == ':')
            {
                self.i += 1;
            }
            else if (k == '!')
            {
                self.i += 1;
                kind = .not_look;
            }
            else if (k == '=')
            {
                self.i += 1;
                kind = .look;
            }
            else if (k == 'i' and self.at(1) == ':')
            {
                self.i += 2;
                self.fold = true;
            }
            else if (k == '<')
            {
                return self.fail("a lookbehind or named group");
            }
            else
            {
                return self.fail("a group option other than ?:, ?i:, ?= and ?!");
            }
        }
        // A capturing group matches as a plain one, since nothing reads captures.
        const sub = try self.parseAlt();
        if (self.peek() != ')')
        {
            return self.fail("an unclosed (");
        }
        self.i += 1;
        return switch (kind) {
            .plain => sub,
            .look => self.add(.{ .look = .{ .sub = sub, .neg = false } }),
            .not_look => self.add(.{ .look = .{ .sub = sub, .neg = true } }),
        };
    }

    fn parseEscape(self: *Parser) Error!u32
    {
        switch (try self.escape())
        {
            .char => |c| return self.literal(c),
            .item => |it| {
                if (self.fold)
                {
                    return self.fail(not_folded);
                }
                try self.classes.append(self.a, .{ .neg = false, .items = try self.a.dupe(Item, &.{it}) });
                return self.add(.{ .class = @intCast(self.classes.items.len - 1) });
            },
        }
    }

    fn escape(self: *Parser) Error!Escaped
    {
        self.i += 1;
        const c = self.peek() orelse return self.fail("a trailing \\");
        self.i += 1;
        switch (c)
        {
            'r' => return .{ .char = '\r' },
            'n' => return .{ .char = '\n' },
            't' => return .{ .char = '\t' },
            'f' => return .{ .char = 0x0C },
            'v' => return .{ .char = 0x0B },
            's' => return .{ .item = .{ .prop = .{ .p = .space, .neg = false } } },
            'S' => return .{ .item = .{ .prop = .{ .p = .space, .neg = true } } },
            'p', 'P' => return .{ .item = .{ .prop = .{ .p = try self.property(), .neg = c == 'P' } } },
            'x' => {
                if (self.peek() == '{')
                {
                    self.i += 1;
                    const v = try self.hex(1, 6);
                    if (self.peek() != '}')
                    {
                        return self.fail("an unclosed \\x{");
                    }
                    self.i += 1;
                    return .{ .char = v };
                }
                return .{ .char = try self.hex(2, 2) };
            },
            'u' => return .{ .char = try self.hex(4, 4) },
            else => {
                if (c < 0x80 and std.ascii.isAlphanumeric(@intCast(c)))
                {
                    self.i -= 1;
                    return self.fail("an escape other than \\r \\n \\t \\f \\v \\s \\S \\p \\P \\x and \\u");
                }
                return .{ .char = c };
            },
        }
    }

    fn property(self: *Parser) Error!Prop
    {
        if (self.peek() != '{')
        {
            return self.fail("a \\p without {");
        }
        self.i += 1;
        const from = self.i;
        while (self.peek()) |c|
        {
            if (c == '}')
            {
                break;
            }
            self.i += 1;
        }
        if (self.peek() != '}')
        {
            return self.fail("an unclosed \\p{");
        }
        const name = self.src[from..self.i];
        self.i += 1;
        for (prop_names) |pn|
        {
            if (pn.name.len == name.len)
            {
                var same = true;
                for (pn.name, name) |x, y|
                {
                    if (x != y)
                    {
                        same = false;
                    }
                }
                if (same)
                {
                    return pn.prop;
                }
            }
        }
        self.i = from;
        return self.fail("a \\p{} property other than L, Lu, Ll, Lt, Lm, Lo, M, N, P, S and Han");
    }

    fn hex(self: *Parser, least: usize, most: usize) Error!u21
    {
        var v: u32 = 0;
        var n: usize = 0;
        while (n < most)
        {
            const c = self.peek() orelse break;
            const d: u32 = switch (c) {
                '0'...'9' => c - '0',
                'a'...'f' => c - 'a' + 10,
                'A'...'F' => c - 'A' + 10,
                else => break,
            };
            v = v * 16 + d;
            n += 1;
            self.i += 1;
        }
        if (n < least or v > 0x10FFFF)
        {
            return self.fail("a bad hex escape");
        }
        return @intCast(v);
    }

    /// The class after its `[`, through its `]`.
    fn parseClass(self: *Parser) Error!u32
    {
        var neg = false;
        if (self.peek() == '^')
        {
            neg = true;
            self.i += 1;
        }
        return self.classBody(neg);
    }

    fn classBody(self: *Parser, neg: bool) Error!u32
    {
        var items: std.ArrayList(Item) = .empty;
        var also: ?u32 = null;
        while (true)
        {
            const c = self.peek() orelse return self.fail("an unclosed [");
            if (c == ']')
            {
                if (items.items.len == 0)
                {
                    return self.fail("an empty class");
                }
                self.i += 1;
                break;
            }
            if (c == '&' and self.at(1) == '&')
            {
                self.i += 2;
                // The rest of the class, through its `]`, is what each match must also be in.
                also = try self.classBody(false);
                break;
            }
            if (c == '[')
            {
                self.i += 1;
                try items.append(self.a, .{ .class = try self.parseClass() });
                continue;
            }
            var lo: u21 = c;
            if (c == '\\')
            {
                switch (try self.escape())
                {
                    .char => |e| lo = e,
                    .item => |it| {
                        try items.append(self.a, it);
                        continue;
                    },
                }
            }
            else
            {
                self.i += 1;
            }
            const next = self.at(1);
            if (self.peek() == '-' and next != null and next.? != ']')
            {
                self.i += 1;
                var hi: u21 = next.?;
                if (hi == '\\')
                {
                    switch (try self.escape())
                    {
                        .char => |e| hi = e,
                        .item => return self.fail("a range ending in a class"),
                    }
                }
                else
                {
                    self.i += 1;
                }
                if (hi < lo)
                {
                    return self.fail("a range whose end is below its start");
                }
                try items.append(self.a, .{ .range = .{ lo, hi } });
                continue;
            }
            try items.append(self.a, .{ .range = .{ lo, lo } });
        }
        try self.classes.append(self.a, .{ .neg = neg, .items = items.items, .also = also });
        return @intCast(self.classes.items.len - 1);
    }

    fn op(self: *Parser, o: Op) Error!u32
    {
        try self.ops.append(self.a, o);
        return @intCast(self.ops.items.len - 1);
    }

    fn here(self: *const Parser) u32
    {
        return @intCast(self.ops.items.len);
    }

    fn nullable(self: *const Parser, n: u32) bool
    {
        return switch (self.nodes.items[n]) {
            .char, .fold, .class, .fold_class, .any => false,
            .eol => true,
            .cat => |xs| for (xs) |x|
            {
                if (!self.nullable(x))
                {
                    break false;
                }
            } else true,
            .alt => |xs| for (xs) |x|
            {
                if (self.nullable(x))
                {
                    break true;
                }
            } else false,
            .repeat => |r| r.min == 0 or self.nullable(r.sub),
            .look => true,
            .atomic => |sub| self.nullable(sub),
        };
    }

    fn emit(self: *Parser, n: u32) Error!void
    {
        switch (self.nodes.items[n])
        {
            .char => |c| _ = try self.op(.{ .char = c }),
            .fold => |c| _ = try self.op(.{ .fold = c }),
            .class => |c| _ = try self.op(.{ .class = c }),
            .fold_class => |c| _ = try self.op(.{ .fold_class = c }),
            .any => _ = try self.op(.any),
            .eol => _ = try self.op(.eol),
            .cat => |xs| for (xs) |x|
            {
                try self.emit(x);
            },
            .alt => |xs| {
                var jumps: std.ArrayList(u32) = .empty;
                for (xs, 0..) |x, k|
                {
                    if (k + 1 == xs.len)
                    {
                        try self.emit(x);
                        break;
                    }
                    const sp = try self.op(.{ .split = .{ 0, 0 } });
                    self.ops.items[sp].split[0] = self.here();
                    try self.emit(x);
                    try jumps.append(self.a, try self.op(.{ .jmp = 0 }));
                    self.ops.items[sp].split[1] = self.here();
                }
                for (jumps.items) |j|
                {
                    self.ops.items[j].jmp = self.here();
                }
            },
            .repeat => |r| {
                if (r.max == null and self.nullable(r.sub))
                {
                    return self.fail("a repeat of something that can match nothing");
                }
                for (0..r.min) |_|
                {
                    try self.emit(r.sub);
                }
                if (r.max) |m|
                {
                    var outs: std.ArrayList(u32) = .empty;
                    for (r.min..m) |_|
                    {
                        const sp = try self.op(.{ .split = .{ 0, 0 } });
                        self.ops.items[sp].split[0] = self.here();
                        try outs.append(self.a, sp);
                        try self.emit(r.sub);
                    }
                    for (outs.items) |sp|
                    {
                        self.ops.items[sp].split[1] = self.here();
                    }
                }
                else
                {
                    const sp = try self.op(.{ .split = .{ 0, 0 } });
                    self.ops.items[sp].split[0] = self.here();
                    try self.emit(r.sub);
                    _ = try self.op(.{ .jmp = sp });
                    self.ops.items[sp].split[1] = self.here();
                }
            },
            .look => |l| {
                const at_op = try self.op(.{ .look = .{ .neg = l.neg, .next = 0 } });
                try self.emit(l.sub);
                _ = try self.op(.match);
                self.ops.items[at_op].look.next = self.here();
            },
            .atomic => |sub| {
                const at_op = try self.op(.{ .atomic = 0 });
                try self.emit(sub);
                _ = try self.op(.match);
                self.ops.items[at_op].atomic = self.here();
            },
        }
    }
};

fn expectMatch(src: []const u8, text: []const u8, i: usize, want: ?usize) !void
{
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const re = try Regex.compile(a, src, null);
    var cps: std.ArrayList(u21) = .empty;
    var view = (try std.unicode.Utf8View.init(text)).iterator();
    while (view.nextCodepoint()) |cp|
    {
        try cps.append(a, cp);
    }
    var stack: std.ArrayList(Frame) = .empty;
    try std.testing.expectEqual(want, try re.matchAt(a, &stack, cps.items, i));
}

test "regex takes the first alternative that matches, as Oniguruma does" {
    try expectMatch("a|ab", "ab", 0, 1);
    try expectMatch("ab|a", "ab", 0, 2);
    try expectMatch("\\s+(?!\\S)|\\s+", "   x", 0, 2);
    try expectMatch("\\s+(?!\\S)|\\s+", "   ", 0, 3);
    try expectMatch("\\p{N}{1,3}", "12345", 0, 3);
    try expectMatch("\\p{N}{1,3}", "x1", 0, null);
}

test "regex folds case only inside (?i:...)" {
    try expectMatch("(?i:'s|'ll)", "'S", 0, 2);
    try expectMatch("(?i:'s|'ll)", "'LL", 0, 3);
    try expectMatch("(?i:'s)", "'\u{17F}", 0, 2);
    try expectMatch("'s", "'S", 0, null);
    try expectMatch("'(?i:[sdmt]|ll)", "'D", 0, 2);
    try expectMatch("'(?i:[sdmt]|ll)", "'\u{17F}", 0, 2);
    try expectMatch("'(?i:[sdmt]|ll)", "'x", 0, null);
}

test "regex possessive repeats keep what they first took" {
    try expectMatch("a*+a", "aaa", 0, null);
    try expectMatch("a*a", "aaa", 0, 3);
    try expectMatch("a?+b", "ab", 0, 2);
    try expectMatch("(?:ab|a)++c", "ababc", 0, 5);
    try expectMatch("[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+", " word", 0, 5);
    try expectMatch(" ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*", " !!\n", 0, 4);
}

test "regex classes take ranges, properties, nesting and &&" {
    try expectMatch("[\\p{L}&&[^\\p{Han}]]+", "abc\u{4E2D}", 0, 3);
    try expectMatch("[^\\r\\n\\p{L}\\p{N}]?\\p{L}+", " word", 0, 5);
    try expectMatch("[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+", "\\abc", 0, 4);
    try expectMatch("[\u{4e00}-\u{9fa5}]+", "\u{4E2D}\u{6587}x", 0, 2);
    try expectMatch("[\\p{Lu}\\p{Lt}]+", "A\u{1C5}a", 0, 2);
    // `$` as Oniguruma's: the end of the text or just before a newline (DeepSeek V2).
    try expectMatch("\\s+$", "ab  ", 2, 4);
    try expectMatch("\\s+$", "a  b", 1, null);
    try expectMatch("b$", "ab\ncd", 1, 2);
    try expectMatch("[$]", "$", 0, 1);
}

test "regex refuses what it does not support, by name" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const cases = [_]struct { src: []const u8, what: []const u8 }{
        .{ .src = "a+?", .what = "a lazy repeat" },
        .{ .src = "(?<=a)b", .what = "a lookbehind or named group" },
        .{ .src = "\\d+", .what = "an escape other than \\r \\n \\t \\f \\v \\s \\S \\p \\P \\x and \\u" },
        .{ .src = "\\p{Nd}", .what = "a \\p{} property other than L, Lu, Ll, Lt, Lm, Lo, M, N, P, S and Han" },
        .{ .src = "(?i:[A-Z])", .what = not_folded },
        .{ .src = "(?i:\\p{L})", .what = not_folded },
        .{ .src = "^a", .what = "an anchor" },
        .{ .src = "(a?)*", .what = "a repeat of something that can match nothing" },
        .{ .src = "a{2}+", .what = "a repeat of a repeat" },
        .{ .src = "a++?", .what = "a repeat of a repeat" },
    };
    for (cases) |c|
    {
        var d: Diag = .{};
        try std.testing.expectError(error.Unsupported, Regex.compile(arena.allocator(), c.src, &d));
        try std.testing.expectEqualStrings(c.what, d.what);
    }
}
