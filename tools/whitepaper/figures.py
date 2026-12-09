"""Draws the whitepaper's figures from the raw runs in bench/ into docs/images/whitepaper/.

Needs matplotlib. Every number comes out of a log, and a log that no longer parses is an error.
`--values` also prints what each figure plots.
"""
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"
OUT = ROOT / "docs" / "images" / "whitepaper"
FINAL = BENCH / "final" / "2026-11-21"
GPU = BENCH / "olmoe" / "2026-12-07-gpu-kernels" / "logs"
QWEN4 = BENCH / "olmoe" / "2026-12-07-qwen4" / "logs"
GLM = BENCH / "olmoe" / "2026-11-17-glm53"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e4e4e4", "#b0b0b0"

plt.rcParams.update({
    "font.family": ["Calibri", "DejaVu Sans"],
    "font.size": 10.5,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "svg.hashsalt": "tfswarm",
    "figure.facecolor": "white",
})

values = {}


def text(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def find(path, pattern, kind=float):
    m = re.search(pattern, text(path))
    if not m:
        raise SystemExit(f"{path}: nothing matches {pattern}")
    return kind(m.group(1))


def median(folder, glob, pattern):
    files = sorted(Path(folder).glob(glob))
    if not files:
        raise SystemExit(f"{folder}: no {glob}")
    return statistics.median(find(f, pattern) for f in files)


DECODE = r"decode [\d.]+ s per token \(([\d.]+) tokens/s\)"


def decode(path):
    return find(path, DECODE)


def save(fig, name, data):
    values[name] = data
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.08, metadata={"Date": None})
    plt.close(fig)


def bars(ax, names, nums, colors, fmt="{:.1f}", pad=0.015):
    ax.barh(range(len(names)), nums, height=0.6, color=colors)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    top = max(nums)
    ax.set_xlim(0, top * 1.14)
    for i, n in enumerate(nums):
        ax.text(n + top * pad, i, fmt.format(n), va="center", color=INK)


def architecture():
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def box(x, y, w, h, title, lines, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=edge, lw=1.5))
        ax.text(x + 2, y + h - 2, title, va="top", fontweight="bold", fontsize=10.5)
        ax.text(x + 2, y + h - 6.2, "\n".join(lines), va="top", fontsize=9.2, color=MUTED, linespacing=1.4)

    def arrow(a, b, color, rad=0.0, style="-|>"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.5, connectionstyle=f"arc3,rad={rad}"))

    box(0.3, 18, 22, 18, "Clients", ["Dashboard chat", "OpenAI-style API"], GRAY)
    box(30, 10, 33, 34, "Rank 0: the router", ["Attention, KV cache", "Picks each token's experts", "Runs the experts it holds", "Adds results in fixed order", "Guesses the next experts", "", "Holds: all weights but", "other ranks' experts"], BLUE)
    for i, (name, kind) in enumerate([("Rank 1: experts", "DGX Spark, over RDMA"), ("Rank 2: experts", "PC with a GPU, over TCP"), ("Rank N: experts", "CPU-only PC, over TCP")]):
        y = 38 - i * 18
        box(74.5, y, 33, 14, name, [kind, "RAM, then disk" if i == 2 else "VRAM, RAM, then disk"], AQUA)
        arrow((63.5, 31 - i * 4), (74, y + 9), ORANGE)
        arrow((74, y + 5), (63.5, 29 - i * 4), GRAY)
    arrow((22.8, 27), (29.5, 27), GRAY, style="<|-|>")
    ax.text(73, 53, "hidden states out,\nresults back", ha="right", va="top", fontsize=9, color=MUTED)
    ax.text(46.5, 5, "One 7,552-byte packet format on every link", ha="center", fontsize=9, color=MUTED)
    save(fig, "architecture", {})


def transport():
    names = [("shm", "Shared memory"), ("rdma2", "RDMA, through the network card"), ("tcp", "TCP, loopback")]
    num = r"one-way latency.*?{} ([\d.]+) us"
    lat = {n: [median(FINAL / "transport", f"{n}--latency-[0-9].log", num.format(k)) for k in ("min", "p50", "p99")] for n, _ in names}
    rate = {n: median(FINAL / "transport", f"{n}-[0-9].log", r"([\d.]+) Gb/s both directions") for n, _ in names}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 1.9), sharey=True, gridspec_kw={"wspace": 0.12})
    for i, (n, _) in enumerate(names):
        lo, mid, hi = lat[n]
        a.plot([lo, hi], [i, i], color=BLUE, lw=3, alpha=0.35, solid_capstyle="round")
        a.plot(mid, i, "o", color=BLUE, ms=8)
        a.text(mid, i - 0.28, f"{mid:.2f}", ha="center", va="bottom")
    a.set_xlim(0, 8)
    a.set_title("One-way latency (µs)")
    a.grid(axis="y", visible=False)
    a.spines["left"].set_visible(False)
    bars(b, [x for _, x in names], [rate[n] for n, _ in names], BLUE)
    b.set_title("Both directions (Gb/s)")
    b.set_ylim(2.5, -0.65)
    save(fig, "transport", {"latency": lat, "rate": rate})


def storage():
    fio = statistics.median(json.loads(text(f))["jobs"][0]["read"]["bw_bytes"] / 1e9 for f in (FINAL / "setup").glob("fio-seq-*.json"))
    reader = median(FINAL / "setup", "uring-*.log", r"([\d.]+) GB/s \(I/O time\)")
    load = r"O_DIRECT read [\d.]+ s \(([\d.]+) GB/s"
    first = statistics.median(find(f, load) for f in (FINAL / "storage").glob("tfload-*-1.log"))
    again = statistics.median(find(f, load) for m in ("olmoe", "qwen3") for k in (2, 3) for f in (FINAL / "followup" / "loader").glob(f"tfload-zig-out-final-{m}-{k}.log"))
    nums = [fio, reader, again, first]
    fig, ax = plt.subplots(figsize=(6.6, 1.9))
    bars(ax, ["fio, the drive's own speed", "Engine's reader", "Loading experts, repeated", "Loading experts, first time"], nums, [GRAY, BLUE, BLUE, BLUE], "{:.2f}")
    ax.set_xlabel("GB/s")
    save(fig, "storage", nums)


def gpu_speeds():
    return {(a, int(b)): float(c) for a, b, c in re.findall(r"^(\w+) (\d+) exit 0 .*?" + DECODE, text(GPU / "speed-after.txt"), re.M)}


def speed():
    after = gpu_speeds()
    rows = []
    for key, name in [("olmoe", "OLMoE-1B-7B"), ("qwen2moe", "Qwen1.5-MoE-A2.7B"), ("qwen3", "Qwen3-30B-A3B"), ("qwen36", "Qwen3.6-35B-A3B"), ("mixtral", "Mixtral-8x7B")]:
        rows.append((name, *[median(FINAL / "speed", f"{key}-gpu-{n}-*.log", DECODE) for n in (512, 4000 if key == "olmoe" else 4096)]))
    for key, name in [("h", "Granite 4 H Tiny"), ("m", "Moonlight-16B-A3B"), ("g", "gpt-oss-20b"), ("v", "DeepSeek-V2-Lite"), ("l", "LongCat-Flash-Lite"), ("b", "Nemotron 3.5 Bolt"), ("j", "Jamba Mini 1.7")]:
        rows.append((name, after[key, 512], after.get((key, 4096))))
    rows.append(("Qwen4-35B-A3B", decode(QWEN4 / "speed-512.log"), decode(QWEN4 / "speed-4096.log")))
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for i, (_, a, b) in enumerate(rows):
        if b is not None:
            ax.plot([a, b], [i, i], color=GRID, lw=3, zorder=1)
            ax.plot(b, i, "o", mfc="white", mec=ORANGE, mew=2, ms=7.5, zorder=2)
        ax.plot(a, i, "o", color=BLUE, ms=8, zorder=3)
        ax.text(max(a, b or 0) + 2, i, f"{a:.1f}", va="center")
    ax.plot([], [], "o", color=BLUE, ms=8, label="512 tokens of context (labeled)")
    ax.plot([], [], "o", mfc="white", mec=ORANGE, mew=2, ms=7.5, label="About 4,096 tokens")
    ax.legend(loc="lower right")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Tokens per second while generating")
    save(fig, "speed", rows)


def scaling():
    d = BENCH / "rc" / "2026-11-11-two-sparks"
    soak = r"soak: \d+ tokens in [\d.]+ min \(([\d.]+) tokens/s\)"
    olmoe = [find(d / "run1-onenode-gx10-02.log", soak), find(d / "run2-twonode.rank0-gx10-02.log", soak)]
    chats = BENCH / "trace" / "2026-11-20-desktop-gpu"
    link = [statistics.median(map(float, re.findall(r"([\d.]+) tokens/s decoding", text(chats / f"chat-{n}-r0.log")))) for n in ("spark", "desktop-gpu", "desktop-cpu")]
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.6, 3.5), gridspec_kw={"height_ratios": [2, 3], "hspace": 0.75})
    bars(a, ["Both processes on one Spark", "One process on each of two"], olmoe, [GRAY, BLUE])
    a.set_title("A second GPU: OLMoE-1B-7B in two processes (tokens/s)")
    bars(b, ["Same Spark as the rest", "Desktop's GPU, 2 ms away", "Desktop's CPU, 2 ms away"], link, [GRAY, BLUE, BLUE])
    b.set_title("A slow link: Qwen3-30B-A3B, by where the fourth process runs (tokens/s)")
    for ax in (a, b):
        ax.set_title(ax.get_title(loc="left"), loc="left", x=-0.36)
    save(fig, "scaling", {"olmoe": olmoe, "link": link})


def cache():
    glm = [(n, *[decode(FINAL / "storage" / f"glm53-cache{n}{s}.log") for s in ("", "-ahead")]) for n in (1000, 2500, 4000, 5500)]
    qwen = [(n, *[decode(FINAL / "fixup" / f"qwen3-cache{n}{s}.log") for s in ("", "-ahead")]) for n in (1536, 3072)]
    gb = r"expert cache: \d+ slots \(([\d.]+) GB\)"
    size = {n: find(FINAL / "storage" / f"glm53-cache{n}.log", gb) for n, *_ in glm}
    qsize = {n: find(FINAL / "fixup" / f"qwen3-cache{n}.log", gb) for n, *_ in qwen}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"wspace": 0.25})
    for ax, rows, sizes, title, top in [(axes[0], qwen, qsize, "Qwen3-30B-A3B, 32 GB", 24), (axes[1], glm, size, "GLM-5.3-Flash, 170 GB", 3.4)]:
        x = [sizes[r[0]] for r in rows]
        ax.plot(x, [r[1] for r in rows], "-o", color=BLUE, lw=2, ms=7, label="No lookahead")
        ax.plot(x, [r[2] for r in rows], "--s", color=ORANGE, lw=2, ms=6.5, label="Lookahead")
        ax.set_ylim(0, top)
        ax.set_xlim(0, max(x) * 1.12)
        ax.set_title(title)
        ax.set_xlabel("Expert cache (GB)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Tokens per second")
    axes[1].legend(loc="lower right")
    save(fig, "cache", {"glm": glm, "qwen": qwen, "gb": [size, qsize]})


def kv():
    k = FINAL / "kv"
    mean = lambda f: statistics.mean(decode(k / f"32k-{f}-{i}.log") for i in (1, 2))
    data = {
        "32k": [("f32", mean("f32")), ("fp8", mean("fp8"))],
        "64k": [("f32", decode(k / "tier64k-f32-ram.log")), ("fp8", decode(k / "tier64k-fp8-ram.log"))],
        "128k": [("f32", decode(k / "128k-f32.log")), ("fp8", decode(k / "128k-fp8.log"))],
    }
    disk = [decode(k / "tier64k-f32-nvme.log"), decode(k / "tier64k-fp8-nvme.log")]
    rows = [(f"{n}, in memory", p[0][1], p[1][1]) for n, p in data.items()]
    rows.append(("64k, mostly on disk", *disk))
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    for i, (_, a, b) in enumerate(rows):
        for y, n, c in [(i - 0.19, a, BLUE), (i + 0.19, b, ORANGE)]:
            ax.barh(y, n, height=0.33, color=c)
            ax.text(n + 0.4, y, f"{n + 1e-9:.1f}", va="center", fontsize=9.5)
    ax.barh(0, 0, color=BLUE, label="f32 (exact)")
    ax.barh(0, 0, color=ORANGE, label="fp8 (a quarter of the size)")
    ax.legend(loc="lower right")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 30)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Tokens per second while generating")
    save(fig, "kv", rows)


def placement():
    log = text(BENCH / "serve" / "2026-12-04-placement" / "spark-run56-policies.log")
    runs = []
    for part in re.split(r"^== ", log, flags=re.M)[1:]:
        use = re.search(r'"use": (true|false)', part)
        speeds = [float(x) for x in re.findall(r"([\d.]+) tokens/s decoding", part)]
        runs.append((part.split("\n", 1)[0].strip(), use.group(1) == "true", speeds))
    names = {("equal", True): "Equal split", ("equal_by_tier", True): "Equal split, by tier", ("tiered", False): "By use, before any counts", ("tiered", True): "By use, with counts"}
    rows = [(names[p, u], s) for p, u, s in runs]
    order = list(names.values())
    rows.sort(key=lambda r: order.index(r[0]))
    if [r[0] for r in rows] != order or any(len(s) != 4 for _, s in rows):
        raise SystemExit(f"placement: unexpected runs {rows}")
    fig, ax = plt.subplots(figsize=(6.6, 1.9))
    for i, (n, s) in enumerate(rows):
        ax.plot(s, [i] * len(s), "o", color=BLUE if i == 3 else GRAY, ms=8, mec="white", mew=1)
        ax.text(max(s) + 0.3, i, f"{min(s):.1f} to {max(s):.1f}", va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(3.6, -0.6)
    ax.set_xlim(0, 15)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Tokens per second, one dot for each of four requests")
    save(fig, "placement", rows)


def soak():
    s = FINAL / "soak"
    rate = [float(x) for x in re.findall(r"([\d.]+) tokens/s decoding", text(s / "r0.log"))]
    made = sum(int(x) for x in re.findall(r"(\d+) generated in", text(s / "r0.log")))
    rss = [[int(x) / 1048576 for x in m.split()] for m in re.findall(r"rss_kb ([\d ]+)", text(s / "samples.txt"))]
    rss = [r for r in rss if len(r) == 4]
    hours = [i / 60 for i in range(len(rss))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.3), gridspec_kw={"wspace": 0.25})
    a.plot(range(1, len(rate) + 1), rate, ".", color=BLUE, ms=2.5)
    a.set_ylim(0, 18)
    a.set_title("Speed of each reply (tokens/s)")
    a.set_xlabel("Reply")
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    b.plot(hours, [max(r) for r in rss], color=BLUE, lw=2)
    b.plot(hours, [min(r) for r in rss], color=ORANGE, lw=2)
    b.text(hours[-1] / 2, max(rss[-1]) - 0.4, "Router", ha="center", va="top")
    b.text(hours[-1] / 2, min(rss[-1]) - 0.4, "Each expert process", ha="center", va="top")
    b.set_ylim(0, 12)
    b.set_title("Memory in use (GiB)")
    b.set_xlabel("Hours")
    save(fig, "soak", {"replies": len(rate), "tokens": made, "median": statistics.median(rate), "range": [min(rate), max(rate)], "hours": hours[-1], "router": [rss[1], rss[-1]]})


def noise():
    pct = r"prompt 3 \(2600 tokens.*?same \(([\d.]+)%\)"
    glm = [100 - find(GLM / "accuracy" / "cmp_p6.log", pct), 100 - find(GLM / "accuracy" / "golden-amended.log", pct)]
    q = r"prompt 3: experts \d+/\d+ \(([\d.]+)%\)"
    qwen = [100 - find(QWEN4 / "control-20-1e-6.log", q), 100 - find(QWEN4 / "golden-gpu.log", pct)]
    fig, ax = plt.subplots(figsize=(6.6, 2.0))
    for i, (_, (a, b)) in enumerate([("GLM-5.3-Flash", glm), ("Qwen4-35B-A3B", qwen)]):
        for y, n, c in [(i - 0.19, a, GRAY), (i + 0.19, b, BLUE)]:
            ax.barh(y, n, height=0.33, color=c)
            ax.text(n + 0.03, y, f"{n:.2f}%", va="center", fontsize=9.5)
    ax.barh(0, 0, color=GRAY, label="transformers with tiny noise added")
    ax.barh(0, 0, color=BLUE, label="This engine")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1), ncols=2)
    ax.set_yticks([0, 1], ["GLM-5.3-Flash", "Qwen4-35B-A3B"])
    ax.invert_yaxis()
    ax.set_xlim(0, 3.2)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Expert choices that differ from plain transformers (%)")
    save(fig, "noise", {"glm": glm, "qwen4": qwen})


for draw in (architecture, transport, storage, speed, scaling, cache, kv, placement, soak, noise):
    draw()
if "--values" in sys.argv:
    print(json.dumps(values, indent=1))
