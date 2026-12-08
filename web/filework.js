// A worker for the Chat page's attached files: takes the text out of PDF and Office files, and runs
// the tools a model may call to look in long ones. The page ends it if it takes too long.
"use strict";

const MAX_TEXT = 8 * 1024 * 1024;
const MAX_UNPACKED = 64 * 1024 * 1024;

const latin = (bytes) => new TextDecoder("latin1").decode(bytes);

// The bytes of a compressed part, up to `limit`; what came out before any damage is kept.
async function inflate(bytes, format, limit = MAX_UNPACKED) {
  const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream(format)).getReader();
  const parts = [];
  let size = 0;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      size += value.length;
      if (size > limit) {
        throw new RangeError("too large");
      }
      parts.push(value);
    }
  } catch (e) {
    if (e instanceof RangeError) {
      throw new Error("it unpacks to too much");
    }
  }
  const out = new Uint8Array(size);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

async function unzip(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let end = bytes.length - 22;
  while (end >= 0 && v.getUint32(end, true) !== 0x06054b50) {
    end--;
  }
  if (end < 0) {
    throw new Error("it is damaged");
  }
  const files = new Map();
  let at = v.getUint32(end + 16, true);
  for (let i = v.getUint16(end + 10, true); i > 0 && v.getUint32(at, true) === 0x02014b50; i--) {
    const nameLen = v.getUint16(at + 28, true);
    const name = new TextDecoder().decode(bytes.subarray(at + 46, at + 46 + nameLen));
    files.set(name, { method: v.getUint16(at + 10, true), size: v.getUint32(at + 20, true), start: v.getUint32(at + 42, true) });
    at += 46 + nameLen + v.getUint16(at + 30, true) + v.getUint16(at + 32, true);
  }
  let left = MAX_UNPACKED;
  return {
    names: [...files.keys()],
    async text(name) {
      const f = files.get(name);
      if (!f) {
        return "";
      }
      const from = f.start + 30 + v.getUint16(f.start + 26, true) + v.getUint16(f.start + 28, true);
      const raw = bytes.subarray(from, from + f.size);
      const out = f.method === 8 ? await inflate(raw, "deflate-raw", left) : raw;
      left -= out.length;
      return new TextDecoder().decode(out);
    },
  };
}

const ENTITIES = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " ", mdash: "—", ndash: "–", hellip: "…", lsquo: "‘", rsquo: "’", ldquo: "“", rdquo: "”" };

function unescapeXml(s) {
  return s.replace(/&(#x[0-9a-f]+|#\d+|\w+);/gi, (all, e) => {
    if (e[0] !== "#") {
      return ENTITIES[e] ?? all;
    }
    const code = e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : Number(e.slice(1));
    return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "";
  });
}

// XML as text: what is inside the `keep` tags (or everything), with each tag in `marks` as its string.
function xmlText(xml, marks, keep) {
  let out = "";
  let depth = keep ? 0 : 1;
  for (const [, tag, text] of xml.matchAll(/<([^>]*)>|([^<]+)/g)) {
    if (tag === undefined) {
      out += depth > 0 ? unescapeXml(text) : "";
      continue;
    }
    const name = tag.match(/^\/?[\w:.-]+/)?.[0] || "";
    if (keep && !tag.endsWith("/")) {
      if (name === keep) {
        depth++;
      } else if (name === "/" + keep) {
        depth = Math.max(0, depth - 1);
      }
    }
    out += marks[name] ?? "";
  }
  return out;
}

const tidy = (s) => s.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
const byNumber = (a, b) => a.localeCompare(b, "en", { numeric: true });

async function office(bytes) {
  const zip = await unzip(bytes);
  const has = (n) => zip.names.includes(n);
  if (has("word/document.xml")) {
    const parts = [];
    for (const n of ["word/document.xml", "word/footnotes.xml", "word/endnotes.xml"]) {
      parts.push(xmlText(await zip.text(n), { "/w:p": "\n", "w:tab": "\t", "w:br": "\n", "/w:tc": "\t" }, "w:t"));
    }
    return tidy(parts.join("\n").replace(/\n\t/g, "\t"));
  }
  if (has("ppt/presentation.xml")) {
    const out = [];
    const slides = zip.names.filter((n) => /^ppt\/slides\/slide\d+\.xml$/.test(n)).sort(byNumber);
    for (const [i, n] of slides.entries()) {
      out.push(`Slide ${i + 1}\n${tidy(xmlText(await zip.text(n), { "/a:p": "\n", "a:br": "\n", "/a:tc": "\t" }, "a:t"))}`);
    }
    return out.join("\n\n");
  }
  if (has("xl/workbook.xml")) {
    return workbook(zip);
  }
  if (has("content.xml")) {
    return tidy(xmlText((await zip.text("content.xml")).replace(/^[\s\S]*?<office:body/, "<office:body"), { "/text:p": "\n", "/text:h": "\n", "text:tab": "\t", "text:line-break": "\n", "text:s": " ", "/table:table-cell": "\t", "/table:table-row": "\n" }).replace(/\n\t/g, "\t"));
  }
  const pages = zip.names.filter((n) => /\.x?html?$/i.test(n)).sort(byNumber);
  if (has("META-INF/container.xml") && pages.length) {
    const out = [];
    for (const n of pages) {
      const body = (await zip.text(n)).replace(/<(script|style|head)\b[\s\S]*?<\/\1>/gi, "");
      out.push(tidy(xmlText(body.replace(/\s*\n\s*/g, " "), { "/p": "\n\n", "/div": "\n", br: "\n", "/li": "\n", "/h1": "\n\n", "/h2": "\n\n", "/h3": "\n\n", "/tr": "\n", "/td": "\t" })));
    }
    return out.join("\n\n");
  }
  throw new Error("it is not a kind of document this page knows");
}

async function workbook(zip) {
  const shared = [...(await zip.text("xl/sharedStrings.xml")).matchAll(/<si\b[^>]*>([\s\S]*?)<\/si>/g)].map((m) => xmlText(m[1].replace(/<rPh\b[\s\S]*?<\/rPh>/g, ""), {}, "t"));
  const links = new Map();
  for (const [, tag] of (await zip.text("xl/_rels/workbook.xml.rels")).matchAll(/<Relationship\b([^>]*)>/g)) {
    links.set(tag.match(/\bId="([^"]*)"/)?.[1], (tag.match(/\bTarget="([^"]*)"/)?.[1] || "").replace(/^\/?(xl\/)?/, "xl/"));
  }
  const out = [];
  for (const [, tag] of (await zip.text("xl/workbook.xml")).matchAll(/<sheet\b([^>]*)>/g)) {
    const xml = await zip.text(links.get(tag.match(/\br:id="([^"]*)"/)?.[1]) || "");
    const rows = [];
    for (const [, row] of xml.matchAll(/<row\b[^>]*?>([\s\S]*?)<\/row>/g)) {
      const cells = [];
      for (const [, attrs, body] of row.matchAll(/<c\b([^>]*?)(?:\/>|>([\s\S]*?)<\/c>)/g)) {
        const letters = attrs.match(/\br="([A-Z]{1,3})\d+"/)?.[1];
        const col = letters ? [...letters].reduce((n, l) => n * 26 + l.charCodeAt(0) - 64, 0) - 1 : cells.length;
        const kind = attrs.match(/\bt="(\w+)"/)?.[1];
        const value = kind === "inlineStr" ? xmlText(body || "", {}, "t") : unescapeXml((body || "").match(/<v\b[^>]*>([\s\S]*?)<\/v>/)?.[1] || "");
        cells[col] = kind === "s" ? shared[Number(value)] ?? "" : kind === "b" ? (value === "1" ? "TRUE" : "FALSE") : value;
      }
      const line = Array.from(cells, (v) => (v ?? "").replace(/[\t\n]/g, " ")).join("\t").trimEnd();
      if (line) {
        rows.push(line);
      }
    }
    out.push(`Sheet: ${unescapeXml(tag.match(/\bname="([^"]*)"/)?.[1] || "")}\n${rows.join("\n")}`);
  }
  return out.join("\n\n");
}

// A name or an operator in a PDF, kept apart from strings.
class Name {
  constructor(s) {
    this.s = s;
  }
}
class Op {
  constructor(s) {
    this.s = s;
  }
}
class Ref {
  constructor(n) {
    this.n = n;
  }
}

const nameOf = (v) => v instanceof Name ? v.s : "";
const SPACE = /[\0\t\n\f\r ]/;
const BREAK = /[\0\t\n\f\r ()<>[\]{}/%]/;

// Reads PDF objects from text that holds one character per byte. Strings come out the same way.
class Parser {
  constructor(text, at = 0) {
    this.t = text;
    this.at = at;
  }

  skip() {
    while (this.at < this.t.length) {
      if (this.t[this.at] === "%") {
        while (this.at < this.t.length && this.t[this.at] !== "\n" && this.t[this.at] !== "\r") {
          this.at++;
        }
      } else if (SPACE.test(this.t[this.at])) {
        this.at++;
      } else {
        return;
      }
    }
  }

  // The next object, or undefined at the end.
  next(depth = 0) {
    this.skip();
    const t = this.t;
    const ch = t[this.at];
    if (ch === undefined || depth > 60) {
      this.at = t.length;
      return undefined;
    }
    if (ch === "/") {
      const from = ++this.at;
      while (this.at < t.length && !BREAK.test(t[this.at])) {
        this.at++;
      }
      return new Name(t.slice(from, this.at).replace(/#([0-9a-f]{2})/gi, (_, h) => String.fromCharCode(parseInt(h, 16))));
    }
    if (ch === "(") {
      return this.string();
    }
    if (ch === "<" && t[this.at + 1] !== "<") {
      const end = t.indexOf(">", this.at);
      let hex = t.slice(this.at + 1, end < 0 ? t.length : end).replace(/[^0-9a-f]/gi, "");
      this.at = end < 0 ? t.length : end + 1;
      hex += hex.length % 2 ? "0" : "";
      return hex.replace(/../g, (h) => String.fromCharCode(parseInt(h, 16)));
    }
    if (ch === "<" || ch === "[") {
      this.at += ch === "<" ? 2 : 1;
      const items = [];
      for (;;) {
        const v = this.next(depth + 1);
        if (v === undefined || (v instanceof Op && (v.s === ">>" || v.s === "]"))) {
          break;
        }
        if (v instanceof Op && v.s === "R" && items.length >= 2) {
          items.pop();
          items.push(new Ref(items.pop()));
        } else {
          items.push(v instanceof Op ? { true: true, false: false }[v.s] ?? null : v);
        }
      }
      if (ch === "[") {
        return items;
      }
      const dict = new Map();
      for (let i = 0; i + 1 < items.length; i += 2) {
        dict.set(nameOf(items[i]), items[i + 1]);
      }
      return dict;
    }
    if (ch === ">" || ch === "]") {
      const two = ch === ">" && t[this.at + 1] === ">";
      this.at += two ? 2 : 1;
      return new Op(two ? ">>" : ch);
    }
    if (BREAK.test(ch)) {
      this.at++;
      return new Op(ch);
    }
    const from = this.at;
    while (this.at < t.length && !BREAK.test(t[this.at])) {
      this.at++;
    }
    const word = t.slice(from, this.at);
    return /^[+-]?(\d+\.?\d*|\.\d+)$/.test(word) ? Number(word) : new Op(word);
  }

  string() {
    const t = this.t;
    let out = "";
    let depth = 1;
    this.at++;
    while (this.at < t.length) {
      const ch = t[this.at++];
      if (ch === "(") {
        depth++;
      } else if (ch === ")" && --depth === 0) {
        break;
      } else if (ch === "\\") {
        const oct = /^[0-7]{1,3}/.exec(t.slice(this.at, this.at + 3));
        if (oct) {
          out += String.fromCharCode(parseInt(oct[0], 8) & 255);
          this.at += oct[0].length;
          continue;
        }
        const e = t[this.at++];
        if (e === "\r" && t[this.at] === "\n") {
          this.at++;
        }
        out += e === "\r" || e === "\n" ? "" : { n: "\n", r: "\r", t: "\t", b: "\b", f: "\f" }[e] ?? e ?? "";
        continue;
      }
      out += ch;
    }
    return out;
  }
}

class Pdf {
  constructor(bytes) {
    this.bytes = bytes;
    this.t = latin(bytes);
    this.objects = new Map();
    this.fonts = new Map();
    this.left = MAX_UNPACKED;
  }

  get(v) {
    for (let i = 0; i < 20 && v instanceof Ref; i++) {
      v = this.object(v.n);
    }
    return v;
  }

  object(n) {
    const o = this.objects.get(n);
    if (!o) {
      return undefined;
    }
    if (!("value" in o)) {
      const p = new Parser(o.text, o.at);
      o.value = p.next();
      p.skip();
      if (o.value instanceof Map && o.text === this.t && this.t.startsWith("stream", p.at)) {
        const from = p.at + 6 + (this.t.startsWith("\r\n", p.at + 6) ? 2 : 1);
        o.value.start = from;
      }
    }
    return o.value;
  }

  dict(v) {
    const d = this.get(v);
    return d instanceof Map ? d : new Map();
  }

  list(v) {
    const l = this.get(v);
    return Array.isArray(l) ? l : [];
  }

  async stream(d) {
    if (!(d instanceof Map) || d.start === undefined) {
      return new Uint8Array();
    }
    let end = d.start + (Number(this.get(d.get("Length"))) || -1);
    if (end < d.start || !/^\s*endstream/.test(this.t.slice(end, end + 20))) {
      end = this.t.indexOf("endstream", d.start);
      end = end < 0 ? this.t.length : end;
    }
    let data = this.bytes.subarray(d.start, end);
    const f = this.get(d.get("Filter"));
    for (const name of (Array.isArray(f) ? f : f ? [f] : []).map((x) => nameOf(this.get(x)))) {
      if (name === "FlateDecode" || name === "Fl") {
        data = await inflate(data, "deflate", this.left);
        this.left -= data.length;
      } else if (name === "ASCIIHexDecode" || name === "AHx") {
        data = Uint8Array.from(latin(data).split(">")[0].replace(/[^0-9a-f]/gi, "").match(/../g) || [], (h) => parseInt(h, 16));
      } else if (name === "ASCII85Decode" || name === "A85") {
        data = ascii85(latin(data));
      } else {
        return new Uint8Array();
      }
    }
    return data;
  }

  async open() {
    // Objects are found by looking for them, so a damaged index does not matter. The last of a number wins.
    for (const m of this.t.matchAll(/(?:^|[\s>])(\d{1,9})\s+\d{1,5}\s+obj\b/g)) {
      this.objects.set(Number(m[1]), { text: this.t, at: m.index + m[0].length });
    }
    for (const m of this.t.matchAll(/\btrailer\b/g)) {
      if (this.dict(new Parser(this.t, m.index + 7).next()).has("Encrypt")) {
        throw new Error("it is encrypted");
      }
    }
    for (const n of [...this.objects.keys()]) {
      const d = this.object(n);
      const type = d instanceof Map ? nameOf(d.get("Type")) : "";
      if (type === "XRef" && d.has("Encrypt")) {
        throw new Error("it is encrypted");
      }
      if (type !== "ObjStm") {
        continue;
      }
      const text = latin(await this.stream(d));
      const p = new Parser(text);
      const first = Number(this.get(d.get("First"))) || 0;
      for (let i = Math.min(Number(this.get(d.get("N"))) || 0, 100000); i > 0; i--) {
        const id = p.next();
        const at = p.next();
        if (typeof id !== "number" || typeof at !== "number") {
          break;
        }
        // A plain object of the same number would be an older one only in files saved in place.
        if (!this.objects.has(id) || this.objects.get(id).text !== this.t) {
          this.objects.set(id, { text, at: first + at });
        }
      }
    }
  }

  pages() {
    const out = [];
    const seen = new Set();
    const walk = (v, resources, depth) => {
      const d = this.get(v);
      if (!(d instanceof Map) || seen.has(d) || depth > 60 || out.length >= 5000) {
        return;
      }
      seen.add(d);
      const res = d.get("Resources") ?? resources;
      if (d.has("Kids")) {
        for (const k of this.list(d.get("Kids"))) {
          walk(k, res, depth + 1);
        }
      } else if (nameOf(this.get(d.get("Type"))) === "Page" || d.has("Contents")) {
        out.push({ contents: d.get("Contents"), resources: this.dict(res) });
      }
    };
    for (const n of this.objects.keys()) {
      const d = this.object(n);
      if (d instanceof Map && nameOf(this.get(d.get("Type"))) === "Catalog") {
        walk(d.get("Pages"), undefined, 0);
      }
    }
    return out;
  }

  async font(v) {
    const key = v instanceof Ref ? v.n : v;
    if (!this.fonts.has(key)) {
      this.fonts.set(key, await this.readFont(this.dict(v)));
    }
    return this.fonts.get(key);
  }

  async readFont(d) {
    const f = { wide: nameOf(this.get(d.get("Subtype"))) === "Type0", map: null, names: new Map(), widths: new Map(), usual: 500, unit: 0.001 };
    const tu = this.get(d.get("ToUnicode"));
    if (tu instanceof Map) {
      f.map = readCmap(latin(await this.stream(tu)), f);
    }
    if (f.wide) {
      const c = this.dict(this.list(d.get("DescendantFonts"))[0]);
      f.usual = Number(this.get(c.get("DW")) ?? 1000);
      const w = this.list(c.get("W")).map((x) => this.get(x));
      for (let i = 0; i < w.length;) {
        if (Array.isArray(w[i + 1])) {
          w[i + 1].forEach((x, j) => f.widths.set(w[i] + j, Number(this.get(x))));
          i += 2;
        } else {
          for (let code = w[i]; code <= w[i + 1] && code < w[i] + 65536; code++) {
            f.widths.set(code, w[i + 2]);
          }
          i += 3;
        }
      }
      return f;
    }
    const first = Number(this.get(d.get("FirstChar"))) || 0;
    this.list(d.get("Widths")).forEach((x, i) => f.widths.set(first + i, Number(this.get(x))));
    const matrix = this.list(d.get("FontMatrix"));
    if (matrix.length) {
      f.unit = Math.abs(Number(this.get(matrix[0]))) || 0.001;
    }
    const enc = this.get(d.get("Encoding"));
    f.mac = nameOf(enc instanceof Map ? this.get(enc.get("BaseEncoding")) : enc) === "MacRomanEncoding";
    if (enc instanceof Map) {
      let code = 0;
      for (const x of this.list(enc.get("Differences")).map((y) => this.get(y))) {
        if (typeof x === "number") {
          code = x;
        } else {
          const ch = glyphText(nameOf(x));
          if (ch) {
            f.names.set(code, ch);
          }
          code++;
        }
      }
    }
    return f;
  }

  async text() {
    await this.open();
    const pages = this.pages();
    const out = [];
    let size = 0;
    for (const [i, pg] of pages.entries()) {
      const w = new Writer();
      const parts = [];
      const c = this.get(pg.contents);
      for (const s of Array.isArray(c) ? c : [c]) {
        parts.push(latin(await this.stream(this.get(s))));
      }
      await this.draw(parts.join("\n"), pg.resources, w, [1, 0, 0, 1, 0, 0], 0);
      const text = tidy(w.out);
      if (text) {
        out.push(pages.length > 1 ? `Page ${i + 1}\n${text}` : text);
      }
      size += text.length;
      if (size > MAX_TEXT) {
        break;
      }
    }
    return out.join("\n\n");
  }

  // Follows a page's drawing commands and writes down the text they show.
  async draw(code, resources, w, start, depth) {
    const fonts = this.dict(resources.get("Font"));
    const forms = this.dict(resources.get("XObject"));
    const p = new Parser(code);
    let ctm = start;
    let s = { font: null, size: 1, tc: 0, tw: 0, th: 1, tl: 0 };
    const stack = [];
    let tm = [1, 0, 0, 1, 0, 0];
    let line = tm;
    let args = [];
    const move = (x, y) => {
      line = mul([1, 0, 0, 1, x, y], line);
      tm = line;
    };
    const show = (str) => {
      if (!s.font || typeof str !== "string") {
        return;
      }
      for (const [text, code2, space] of glyphs(s.font, str)) {
        const at = mul(tm, ctm);
        const width = ((s.font.widths.get(code2) ?? s.font.usual) * s.font.unit * s.size + s.tc + (space ? s.tw : 0)) * s.th;
        const end = mul(mul([1, 0, 0, 1, width, 0], tm), ctm);
        w.put(text, at, end, s.size * Math.hypot(at[2], at[3]));
        tm = mul([1, 0, 0, 1, width, 0], tm);
      }
    };
    for (let count = 0; count < 5e6; count++) {
      const v = p.next();
      if (v === undefined) {
        break;
      }
      if (!(v instanceof Op)) {
        if (args.length < 100) {
          args.push(v);
        }
        continue;
      }
      const n = (i) => Number(args[i]) || 0;
      switch (v.s) {
        case "q":
          if (stack.length < 200) {
            stack.push([ctm, { ...s }]);
          }
          break;
        case "Q":
          if (stack.length) {
            [ctm, s] = stack.pop();
          }
          break;
        case "cm":
          ctm = mul(args.slice(0, 6).map(Number), ctm);
          break;
        case "BT":
          tm = line = [1, 0, 0, 1, 0, 0];
          break;
        case "Tf":
          s.font = fonts.has(nameOf(args[0])) ? await this.font(fonts.get(nameOf(args[0]))) : null;
          s.size = n(1);
          break;
        case "Tc":
          s.tc = n(0);
          break;
        case "Tw":
          s.tw = n(0);
          break;
        case "Tz":
          s.th = n(0) / 100;
          break;
        case "TL":
          s.tl = n(0);
          break;
        case "Td":
          move(n(0), n(1));
          break;
        case "TD":
          s.tl = -n(1);
          move(n(0), n(1));
          break;
        case "Tm":
          tm = line = args.slice(0, 6).map(Number);
          break;
        case "T*":
          move(0, -s.tl);
          break;
        case "Tj":
          show(args[0]);
          break;
        case "'":
          move(0, -s.tl);
          show(args[0]);
          break;
        case '"':
          s.tw = n(0);
          s.tc = n(1);
          move(0, -s.tl);
          show(args[2]);
          break;
        case "TJ":
          for (const x of Array.isArray(args[0]) ? args[0] : []) {
            if (typeof x === "number") {
              tm = mul([1, 0, 0, 1, -x / 1000 * s.size * s.th, 0], tm);
            } else {
              show(x);
            }
          }
          break;
        case "ID": {
          // An image in the page itself.
          const end = /\sEI(?=\s|$)/g;
          end.lastIndex = p.at;
          const m = end.exec(p.t);
          p.at = m ? m.index + 3 : p.t.length;
          break;
        }
        case "Do": {
          const f = this.get(forms.get(nameOf(args[0])));
          if (f instanceof Map && nameOf(this.get(f.get("Subtype"))) === "Form" && depth < 6) {
            const matrix = this.list(f.get("Matrix")).map((x) => Number(this.get(x)));
            const inner = this.dict(f.get("Resources"));
            await this.draw(latin(await this.stream(f)), inner.size ? inner : resources, w, matrix.length === 6 ? mul(matrix, ctm) : ctm, depth + 1);
          }
          break;
        }
      }
      args = [];
      if (w.out.length > MAX_TEXT) {
        return;
      }
    }
  }
}

function mul(a, b) {
  return [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3], a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5]];
}

// Glyphs as text, with the line breaks and spaces their places imply.
class Writer {
  constructor() {
    this.out = "";
    this.end = null;
    this.size = 0;
  }

  put(text, at, end, size) {
    if (this.end) {
      const dx = at[4] - this.end[4];
      const dy = at[5] - this.end[5];
      const along = Math.hypot(at[0], at[1]) || 1;
      const forward = (dx * at[0] + dy * at[1]) / along;
      const off = Math.abs(dx * at[1] - dy * at[0]) / along;
      const em = Math.max(size, this.size, 0.1);
      if (off > em * 0.5) {
        this.out += off > em * 1.9 ? "\n\n" : "\n";
      } else if (forward > em * 1.5) {
        this.out += "\t";
      } else if (forward > em * 0.18 && !/\s$/.test(this.out) && !/^\s/.test(text)) {
        this.out += " ";
      } else if (forward < -em * 2) {
        this.out += "\n";
      }
    }
    this.out += text;
    this.end = end;
    this.size = size;
  }
}

// A shown string's glyphs: the text, the code, and whether word spacing applies.
function* glyphs(f, str) {
  if (f.wide) {
    for (let i = 0; i + 1 < str.length; i += 2) {
      const code = str.charCodeAt(i) << 8 | str.charCodeAt(i + 1);
      yield [f.map?.get(code) ?? "", code, false];
    }
    return;
  }
  for (const ch of str) {
    const code = ch.charCodeAt(0);
    yield [f.map?.get(code) ?? f.names.get(code) ?? oneByte(code, f.mac), code, code === 32];
  }
}

const oneByte = (code, mac) => code < 32 ? "" : new TextDecoder(mac ? "macintosh" : "windows-1252").decode(new Uint8Array([code]));

const utf16 = (s) => {
  let out = "";
  for (let i = 0; i + 1 < s.length; i += 2) {
    out += String.fromCharCode(s.charCodeAt(i) << 8 | s.charCodeAt(i + 1));
  }
  return out;
};

const codeOf = (s) => [...s].reduce((n, c) => n * 256 + c.charCodeAt(0), 0);

// A font's table from codes to text.
function readCmap(text, f) {
  const map = new Map();
  const p = new Parser(text);
  let args = [];
  for (let v = p.next(); v !== undefined; v = p.next()) {
    if (!(v instanceof Op)) {
      args.push(v);
      continue;
    }
    if (v.s === "endcodespacerange" && typeof args[0] === "string") {
      f.wide = args[0].length === 2;
    } else if (v.s === "endbfchar") {
      for (let i = 0; i + 1 < args.length; i += 2) {
        if (typeof args[i] === "string" && typeof args[i + 1] === "string") {
          map.set(codeOf(args[i]), utf16(args[i + 1]));
        }
      }
    } else if (v.s === "endbfrange") {
      for (let i = 0; i + 2 < args.length; i += 3) {
        if (typeof args[i] !== "string" || typeof args[i + 1] !== "string") {
          continue;
        }
        const lo = codeOf(args[i]);
        const hi = Math.min(codeOf(args[i + 1]), lo + 65535);
        for (let code = lo; code <= hi; code++) {
          if (Array.isArray(args[i + 2])) {
            const s = args[i + 2][code - lo];
            if (typeof s === "string") {
              map.set(code, utf16(s));
            }
          } else if (typeof args[i + 2] === "string") {
            const s = utf16(args[i + 2]);
            const last = s.codePointAt(s.length - 1) + code - lo;
            map.set(code, s.slice(0, -1) + String.fromCharCode(last & 0xffff));
          }
        }
      }
    }
    args = [];
  }
  return map;
}

const GLYPHS = { space: " ", exclam: "!", quotedbl: '"', numbersign: "#", dollar: "$", percent: "%", ampersand: "&", quotesingle: "'", quoteright: "’", quoteleft: "‘", parenleft: "(", parenright: ")", asterisk: "*", plus: "+", comma: ",", hyphen: "-", period: ".", slash: "/", zero: "0", one: "1", two: "2", three: "3", four: "4", five: "5", six: "6", seven: "7", eight: "8", nine: "9", colon: ":", semicolon: ";", less: "<", equal: "=", greater: ">", question: "?", at: "@", bracketleft: "[", backslash: "\\", bracketright: "]", asciicircum: "^", underscore: "_", grave: "`", braceleft: "{", bar: "|", braceright: "}", asciitilde: "~", quotedblleft: "“", quotedblright: "”", endash: "–", emdash: "—", bullet: "•", ellipsis: "…", fi: "fi", fl: "fl", ff: "ff", ffi: "ffi", ffl: "ffl", degree: "°", copyright: "©", registered: "®", trademark: "™", section: "§", paragraph: "¶", dagger: "†", minus: "−", multiply: "×", divide: "÷", plusminus: "±", mu: "µ", Euro: "€", sterling: "£", yen: "¥", cent: "¢", germandbls: "ß", ae: "æ", AE: "Æ", oe: "œ", OE: "Œ", oslash: "ø", Oslash: "Ø", dotlessi: "ı", nbspace: " ", alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", theta: "θ", lambda: "λ", pi: "π", sigma: "σ", tau: "τ", phi: "φ", omega: "ω", Delta: "Δ", Sigma: "Σ", Omega: "Ω", infinity: "∞", summation: "∑", integral: "∫", partialdiff: "∂", radical: "√", lessequal: "≤", greaterequal: "≥", notequal: "≠", approxequal: "≈", arrowright: "→", arrowleft: "←" };
const ACCENTS = { acute: "́", grave: "̀", circumflex: "̂", tilde: "̃", dieresis: "̈", ring: "̊", cedilla: "̧", caron: "̌" };

function glyphText(name) {
  const base = name.split(".")[0];
  if (GLYPHS[base]) {
    return GLYPHS[base];
  }
  if (/^[A-Za-z]$/.test(base)) {
    return base;
  }
  const hex = /^(?:uni([0-9A-F]{4})|u([0-9A-F]{4,6}))/.exec(base);
  if (hex) {
    const code = parseInt(hex[1] || hex[2], 16);
    return code <= 0x10ffff ? String.fromCodePoint(code) : "";
  }
  const accent = /^([A-Za-z])(\w+)$/.exec(base);
  return accent && ACCENTS[accent[2]] ? (accent[1] + ACCENTS[accent[2]]).normalize("NFC") : "";
}

function ascii85(s) {
  const out = [];
  let group = [];
  const flush = (n) => {
    const v = group.reduce((x, d) => x * 85 + d, 0);
    out.push(...[v >>> 24, v >>> 16, v >>> 8, v].slice(0, n).map((b) => b & 255));
    group = [];
  };
  for (const ch of s.split("~")[0].replace(/^<~/, "")) {
    if (ch === "z" && group.length === 0) {
      out.push(0, 0, 0, 0);
    } else if (ch >= "!" && ch <= "u") {
      group.push(ch.charCodeAt(0) - 33);
      if (group.length === 5) {
        flush(4);
      }
    }
  }
  if (group.length > 1) {
    const n = group.length - 1;
    while (group.length < 5) {
      group.push(84);
    }
    flush(n);
  }
  return Uint8Array.from(out);
}

async function extract(bytes) {
  const b = new Uint8Array(bytes);
  if (latin(b.subarray(0, 1024)).includes("%PDF-")) {
    return new Pdf(b).text();
  }
  if (b[0] === 0x50 && b[1] === 0x4b) {
    return office(b);
  }
  throw new Error("it is not a kind of document this page knows");
}

const crop = (s, n) => s.length > n ? s.slice(0, n) + "..." : s;

// The files a call names, or all of them.
function chosen(files, name) {
  if (!name) {
    return files;
  }
  const want = String(name).toLowerCase();
  const found = files.filter((f) => f.name.toLowerCase() === want);
  return found.length ? found : files.filter((f) => f.name.toLowerCase().includes(want));
}

const noFile = (files) => `There is no such file. The files are: ${files.map((f) => f.name).join(", ")}`;

function grep(files, { pattern, file, ignore_case = true, context = 0 }, room) {
  if (typeof pattern !== "string" || !pattern) {
    return "Give a pattern to look for.";
  }
  const among = chosen(files, file);
  if (!among.length) {
    return noFile(files);
  }
  let re;
  let literal = "";
  const flags = ignore_case === false ? "u" : "iu";
  try {
    re = new RegExp(pattern, flags);
  } catch (e) {
    re = new RegExp(pattern.replace(/[.*+?^${}()|[\]\\/-]/g, (c) => "\\x" + c.charCodeAt(0).toString(16)), flags);
    literal = " (the pattern is not a valid regular expression, so it was looked for as plain text)";
  }
  const around = Math.min(10, Math.max(0, Number(context) || 0));
  const out = [];
  let used = 0;
  let count = 0;
  let left = 0;
  for (const f of among) {
    const lines = f.text.split("\n");
    let named = false;
    let shown = -1;
    for (let i = 0; i < lines.length; i++) {
      if (!re.test(lines[i])) {
        continue;
      }
      count++;
      if (used > room || count > 200) {
        left++;
        continue;
      }
      if (!named) {
        out.push(`${f.name}:`);
        named = true;
      }
      for (let j = Math.max(shown + 1, i - around); j <= Math.min(lines.length - 1, i + around); j++) {
        const text = `  ${j + 1}${j === i ? ":" : "-"} ${crop(lines[j], 300)}`;
        out.push(text);
        used += text.length;
        shown = j;
      }
    }
  }
  if (!count) {
    return `No matches${literal}.`;
  }
  return `${count} matching ${count === 1 ? "line" : "lines"}${literal}\n${out.join("\n")}${left ? `\n(${left} more not shown; use a narrower pattern)` : ""}`;
}

function readLines(files, { file, start = 1, lines = 200 }, room) {
  const f = chosen(files, file)[0];
  if (!f) {
    return noFile(files);
  }
  const all = f.text.split("\n");
  const from = Math.max(1, Math.floor(Number(start)) || 1);
  const most = Math.max(1, Math.floor(Number(lines)) || 200);
  if (from > all.length) {
    return `${f.name} has only ${all.length} lines.`;
  }
  const out = [];
  let used = 0;
  let i = from;
  for (; i <= all.length && i < from + most && used < room; i++) {
    const text = `${i}: ${crop(all[i - 1], 2000)}`;
    out.push(text);
    used += text.length + 1;
  }
  const more = i <= all.length ? `(the file goes on to line ${all.length}; continue with start ${i})` : "(end of the file)";
  return `${f.name}, lines ${from} to ${i - 1}\n${out.join("\n")}\n${more}`;
}

const words = (s) => s.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
// A plural and its singular count as one word.
const stem = (w) => w.length > 4 ? w.replace(/(ies|es|s)$/, (e) => e === "ies" ? "y" : "") : w;

// Passages of a file, about a paragraph or two each.
function passages(f) {
  const lines = f.text.split("\n");
  const out = [];
  let from = 0;
  let size = 0;
  for (let i = 0; i < lines.length; i++) {
    size += lines[i].length + 1;
    const blank = !lines[i].trim();
    if (size > 1400 || (blank && size > 700) || i === lines.length - 1) {
      const text = lines.slice(from, i + 1).join("\n");
      if (text.trim()) {
        out.push({ file: f.name, from: from + 1, to: i + 1, text, words: words(text).map(stem) });
      }
      from = i + 1;
      size = 0;
    }
  }
  return out;
}

// The passages that match a question's words best, by BM25.
function search(files, { query, file }, room) {
  const among = chosen(files, file);
  if (!among.length) {
    return noFile(files);
  }
  const want = [...new Set(words(String(query ?? "")).map(stem))];
  if (!want.length) {
    return "Give words to look for.";
  }
  const all = among.flatMap(passages);
  const mean = all.reduce((n, p) => n + p.words.length, 0) / Math.max(1, all.length) || 1;
  const counts = all.map((p) => {
    const c = new Map();
    for (const w of p.words) {
      c.set(w, (c.get(w) || 0) + 1);
    }
    return c;
  });
  const idf = new Map(want.map((w) => {
    const n = counts.reduce((k, c) => k + (c.has(w) ? 1 : 0), 0);
    return [w, Math.log(1 + (all.length - n + 0.5) / (n + 0.5))];
  }));
  const scored = all.map((p, i) => {
    let score = 0;
    for (const w of want) {
      const tf = counts[i].get(w) || 0;
      score += idf.get(w) * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * p.words.length / mean));
    }
    return { p, score };
  }).filter((x) => x.score > 0).sort((a, b) => b.score - a.score);
  const out = [];
  let used = 0;
  for (const { p } of scored.slice(0, 8)) {
    const text = crop(p.text, 3000);
    if (out.length && used + text.length > room) {
      break;
    }
    out.push(`${p.file}, lines ${p.from} to ${p.to}:\n${text}`);
    used += text.length;
  }
  return out.length ? out.join("\n\n") : "No passage has any of those words. Try others.";
}

const TOOLS = { grep, read_file: readLines, search_files: search };

async function work(job) {
  if (job.kind === "extract") {
    return extract(job.bytes);
  }
  const tool = Object.hasOwn(TOOLS, job.name) ? TOOLS[job.name] : null;
  return tool ? tool(job.files, job.args, job.room) : `There is no tool called ${job.name}.`;
}

// Tests load this file without a page around it.
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  onmessage = async (ev) => {
    try {
      postMessage({ text: await work(ev.data) });
    } catch (e) {
      postMessage({ error: e.message });
    }
  };
}
