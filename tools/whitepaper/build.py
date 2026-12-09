"""Builds docs/WHITEPAPER.pdf from docs/WHITEPAPER.md with LibreOffice.

Reads the Markdown the whitepaper uses: headings, paragraphs, lists, tables, images, links, bold,
italics and code. It stops if a figure or table names no recorded setup, or links to no file in bench/.
"""
import argparse
import base64
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "WHITEPAPER.md"
PDF = SOURCE.with_suffix(".pdf")
REPO = "https://github.com/AIForGames2026/DistributedMoEEngine"
WIDTH = 6.5 # inches between the margins

INLINE = re.compile(r"\*\*(?P<bold>.+?)\*\*|\*(?P<ital>[^*]+)\*|`(?P<code>[^`]+)`|\[(?P<label>[^\]]+)\]\((?P<href>[^)]+)\)")
CAPTION = re.compile(r"\*\*(Figure|Table) (\d+)\.\*\* ")


def slug(text):
    return re.sub(r"[^a-z0-9 -]", "", text.lower()).replace(" ", "-")


def target(href):
    if href.startswith("#") or "://" in href:
        return href
    path = (SOURCE.parent / href).resolve()
    if not path.exists():
        raise SystemExit(f"broken link: {href}")
    kind = "tree" if path.is_dir() else "blob"
    return f"{REPO}/{kind}/main/{path.relative_to(ROOT).as_posix()}"


def inline(text):
    out, at = [], 0
    for m in INLINE.finditer(text):
        out.append(escape(text[at:m.start()]))
        at = m.end()
        if m["bold"]:
            out.append(f'<text:span text:style-name="Bold">{inline(m["bold"])}</text:span>')
        elif m["ital"]:
            out.append(f'<text:span text:style-name="Ital">{inline(m["ital"])}</text:span>')
        elif m["code"]:
            out.append(f'<text:span text:style-name="Code">{escape(m["code"])}</text:span>')
        else:
            out.append(f'<text:a xlink:type="simple" xlink:href={quoteattr(target(m["href"]))} text:style-name="Link">{inline(m["label"])}</text:a>')
    out.append(escape(text[at:]))
    return "".join(out)


def para(style, text):
    return f'<text:p text:style-name="{style}">{inline(text)}</text:p>'


def image(alt, href, number):
    path = SOURCE.parent / href
    if not path.exists():
        raise SystemExit(f"missing image: {href}")
    svg = path.read_text(encoding="utf-8")
    w, h = (float(x) / 72 for x in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups())
    scale = min(1, WIDTH / w)
    data = base64.b64encode(svg.encode()).decode()
    return (f'<text:p text:style-name="Figure"><draw:frame draw:style-name="Frame" draw:name="Figure{number}" text:anchor-type="as-char" '
            f'svg:width="{w * scale:.3f}in" svg:height="{h * scale:.3f}in"><draw:image draw:mime-type="image/svg+xml"><office:binary-data>{data}</office:binary-data></draw:image>'
            f"<svg:title>{escape(alt)}</svg:title></draw:frame></text:p>")


def plain(text):
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).replace("*", "").replace("`", "")


def table(rows, number, styles):
    weight = []
    for c in range(len(rows[0])):
        longest = max(len(plain(r[c])) for r in rows)
        word = max(len(w) for r in rows for w in plain(r[c]).split())
        weight.append(max(min(longest, 46), word, 9))
    cols = []
    for c, w in enumerate(weight):
        styles.append(f'<style:style style:name="T{number}C{c}" style:family="table-column"><style:table-column-properties style:column-width="{WIDTH * w / sum(weight):.3f}in"/></style:style>')
        cols.append(f'<table:table-column table:style-name="T{number}C{c}"/>')

    def row(cells, cell, style):
        return '<table:table-row table:style-name="Row">' + "".join(f'<table:table-cell table:style-name="{cell}" office:value-type="string">{para(style, c)}</table:table-cell>' for c in cells) + "</table:table-row>"

    return (f'<table:table table:name="Table{number}" table:style-name="Table">' + "".join(cols)
            + f"<table:table-header-rows>{row(rows[0], 'HeadCell', 'CellHead')}</table:table-header-rows>"
            + "".join(row(r, "Cell", "CellText") for r in rows[1:]) + '</table:table><text:p text:style-name="Gap"/>')


def blocks(source):
    """(kind, value) for each block of the Markdown."""
    lines = source.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif m := re.match(r"(#+) (.*)", line):
            yield "heading", (len(m[1]), m[2])
            i += 1
        elif m := re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line):
            yield "image", (m[1], m[2])
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            yield "table", [rows[0], *rows[2:]]
        elif re.match(r"- |\d+\. ", line):
            kind = "bullets" if line.startswith("- ") else "numbers"
            items = []
            while i < len(lines) and (m := re.match(r"(?:- |\d+\. )(.*)", lines[i])):
                items.append(m[1])
                i += 1
            yield kind, items
        else:
            yield "para", line
            i += 1


def is_setups(kind, value):
    return kind == "table" and value[0][0] == "Setup"


def check(parts):
    """Every image and results table needs a caption with its setup and raw files."""
    setups = {r[0] for kind, value in parts if is_setups(kind, value) for r in value[1:]}
    count = {"Figure": 0, "Table": 0}
    for i, (kind, value) in enumerate(parts):
        if kind not in ("image", "table") or is_setups(kind, value):
            continue
        name = "Figure" if kind == "image" else "Table"
        near = parts[i + 1] if kind == "image" else parts[i - 1]
        m = CAPTION.match(near[1]) if near[0] == "para" else None
        count[name] += 1
        if not m or m[1] != name or int(m[2]) != count[name]:
            raise SystemExit(f"{name} {count[name]} has no caption, or the wrong number: {value[0]}")
        if "No data." in near[1]:
            continue
        used = re.findall(r"\[([A-Z])\]\(#setups\)", near[1])
        if not used or not set(used) <= setups:
            raise SystemExit(f"{name} {m[2]}: no recorded setup ({used})")
        if "](../bench/" not in near[1]:
            raise SystemExit(f"{name} {m[2]}: no link into bench/")
    return count


def convert(source):
    if re.search("[\u2013\u2014]", source):
        raise SystemExit("the source has an em-dash or en-dash")
    parts = list(blocks(source))
    count = check(parts)
    names = {slug(v[1]) for k, v in parts if k == "heading"}
    for anchor in re.findall(r"\]\(#([^)]+)\)", source):
        if anchor not in names:
            raise SystemExit(f"broken link: #{anchor}")
    out, styles, images, tables = [], [], 0, 0
    title, subtitle = "", False
    for kind, value in parts:
        if kind == "heading":
            level, text = value
            if level == 1:
                title, subtitle = text, True
                out.append(para("Heading", text))
                continue
            out.append(f'<text:h text:style-name="H{level - 1}" text:outline-level="{level - 1}"><text:bookmark text:name="{slug(text)}"/>{inline(text)}</text:h>')
        elif kind == "para":
            style = "Subtitle" if subtitle else "Body"
            if m := CAPTION.match(value):
                style = "Caption" if m[1] == "Figure" else "TableCaption"
            out.append(para(style, value))
            subtitle = False
        elif kind == "image":
            images += 1
            out.append(image(*value, images))
        elif kind == "table":
            tables += 1
            out.append(table(value, tables, styles))
        else:
            style = "Bullets" if kind == "bullets" else "Numbers"
            out.append(f'<text:list text:style-name="{style}">' + "".join(f"<text:list-item>{para('Item', t)}</text:list-item>" for t in value) + "</text:list>")
    page = TEMPLATE
    for key, text in {"@TITLE@": escape(title), "@STYLES@": "".join(styles), "@BODY@": "\n".join(out)}.items():
        page = page.replace(key, text)
    return page, count


def style(name, family, para_props="", text_props=""):
    return (f'<style:style style:name="{name}" style:family="{family}">'
            + (f"<style:paragraph-properties {para_props}/>" if para_props else "")
            + (f"<style:text-properties {text_props}/>" if text_props else "") + "</style:style>")


def font(points, color="#191919", bold=False):
    weight = ' fo:font-weight="bold"' if bold else ""
    return f'fo:font-size="{points}pt" style:font-name="Calibri" fo:color="{color}" fo:language="en" fo:country="US"{weight}'


NAMESPACES = " ".join(f'xmlns:{k}="urn:oasis:names:tc:opendocument:xmlns:{v}:1.0"' for k, v in {
    "office": "office", "style": "style", "text": "text", "table": "table", "draw": "drawing", "meta": "meta",
    "fo": "xsl-fo-compatible", "svg": "svg-compatible"}.items()) + ' xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:dc="http://purl.org/dc/elements/1.1/"'

LEVEL = ('<text:list-level-style-{kind} text:level="1" {what}><style:list-level-properties text:list-level-position-and-space-mode="label-alignment">'
         '<style:list-level-label-alignment text:label-followed-by="listtab" text:list-tab-stop-position="0.25in" fo:text-indent="-0.2in" fo:margin-left="0.25in"/>'
         "</style:list-level-properties></text:list-level-style-{kind}>")

TEMPLATE = f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document {NAMESPACES} office:version="1.3" office:mimetype="application/vnd.oasis.opendocument.text">
<office:meta><dc:title>@TITLE@</dc:title></office:meta>
<office:font-face-decls>
<style:font-face style:name="Calibri" svg:font-family="Calibri, Carlito" style:font-family-generic="swiss"/>
<style:font-face style:name="Consolas" svg:font-family="Consolas, 'Liberation Mono'" style:font-family-generic="modern"/>
</office:font-face-decls>
<office:styles>
{style("Body", "paragraph", 'fo:margin-bottom="0.09in" fo:line-height="118%" fo:orphans="2" fo:widows="2"', font(10.5))}
{style("Heading", "paragraph", 'fo:margin-bottom="0.05in"', font(22, bold=True))}
{style("Subtitle", "paragraph", 'fo:margin-bottom="0.2in"', font(10.5, "#666666"))}
{style("H1", "paragraph", 'fo:margin-top="0.24in" fo:margin-bottom="0.08in" fo:keep-with-next="always"', font(16, bold=True))}
{style("H2", "paragraph", 'fo:margin-top="0.15in" fo:margin-bottom="0.05in" fo:keep-with-next="always"', font(12, bold=True))}
{style("Figure", "paragraph", 'fo:margin-top="0.1in" fo:margin-bottom="0.05in" fo:keep-with-next="always" fo:text-align="center"', font(10.5))}
{style("Caption", "paragraph", 'fo:margin-bottom="0.18in" fo:line-height="112%" fo:keep-together="always"', font(9, "#444444"))}
{style("TableCaption", "paragraph", 'fo:margin-top="0.1in" fo:margin-bottom="0.05in" fo:line-height="112%" fo:keep-with-next="always"', font(9, "#444444"))}
{style("Item", "paragraph", 'fo:margin-bottom="0.05in" fo:line-height="116%" fo:orphans="2" fo:widows="2"', font(10.5))}
{style("CellText", "paragraph", 'fo:line-height="108%"', font(9))}
{style("CellHead", "paragraph", 'fo:keep-with-next="always"', font(9, bold=True))}
{style("Gap", "paragraph", 'fo:margin-bottom="0.06in"', font(5))}
{style("Foot", "paragraph", 'fo:text-align="center"', font(8.5, "#666666"))}
{style("Bold", "text", "", 'fo:font-weight="bold"')}
{style("Ital", "text", "", 'fo:font-style="italic"')}
{style("Code", "text", "", 'style:font-name="Consolas"')}
{style("Link", "text", "", 'fo:color="#1b5fb0" style:text-underline-style="none"')}
<text:list-style style:name="Bullets">{LEVEL.format(kind="bullet", what='text:bullet-char="&#8226;"')}</text:list-style>
<text:list-style style:name="Numbers">{LEVEL.format(kind="number", what='style:num-format="1" style:num-suffix="."')}</text:list-style>
</office:styles>
<office:automatic-styles>
<style:style style:name="Table" style:family="table"><style:table-properties style:width="{WIDTH}in" table:align="margins" style:may-break-between-rows="true"/></style:style>
<style:style style:name="Row" style:family="table-row"><style:table-row-properties fo:keep-together="always"/></style:style>
<style:style style:name="HeadCell" style:family="table-cell"><style:table-cell-properties fo:padding="0.04in" fo:border-bottom="1pt solid #666666"/></style:style>
<style:style style:name="Cell" style:family="table-cell"><style:table-cell-properties fo:padding="0.04in" fo:border-bottom="0.5pt solid #e4e4e4"/></style:style>
<style:style style:name="Frame" style:family="graphic"><style:graphic-properties style:vertical-pos="top" style:vertical-rel="baseline"/></style:style>
<style:page-layout style:name="Page"><style:page-layout-properties fo:page-width="8.5in" fo:page-height="11in" fo:margin-top="0.9in" fo:margin-bottom="0.6in" fo:margin-left="1in" fo:margin-right="1in"/><style:footer-style><style:header-footer-properties fo:min-height="0.3in" fo:margin-top="0.15in"/></style:footer-style></style:page-layout>
@STYLES@
</office:automatic-styles>
<office:master-styles><style:master-page style:name="Standard" style:page-layout-name="Page"><style:footer><text:p text:style-name="Foot">@TITLE@, page <text:page-number text:select-page="current"/> of <text:page-count/></text:p></style:footer></style:master-page></office:master-styles>
<office:body><office:text>
@BODY@
</office:text></office:body>
</office:document>
"""


def soffice():
    windows = r"C:\Program Files\LibreOffice\program\soffice.com"
    for name in ("soffice.com", "soffice", "libreoffice", windows):
        if found := shutil.which(name):
            return found
    raise SystemExit("LibreOffice not found; pass --soffice")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--soffice", help="path to LibreOffice's soffice")
    ap.add_argument("--check", action="store_true", help="check the source, and build nothing")
    args = ap.parse_args()
    page, count = convert(SOURCE.read_text(encoding="utf-8"))
    print(f"{count['Figure']} figures and {count['Table']} tables, each captioned")
    if args.check:
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        tmp = Path(folder).resolve()
        doc = tmp / "WHITEPAPER.fodt"
        doc.write_text(page, encoding="utf-8")
        options = '{"ExportBookmarks":{"type":"boolean","value":"true"},"UseTaggedPDF":{"type":"boolean","value":"true"}}'
        run = subprocess.run([args.soffice or soffice(), f"-env:UserInstallation={(tmp / 'profile').as_uri()}", "--headless",
                              "--convert-to", f"pdf:writer_pdf_Export:{options}", "--outdir", str(tmp), str(doc)],
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
        made = doc.with_suffix(".pdf")
        if not made.exists():
            raise SystemExit(f"LibreOffice made no PDF:\n{run.stdout}{run.stderr}")
        shutil.copyfile(made, PDF)
    print(f"wrote {PDF.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
