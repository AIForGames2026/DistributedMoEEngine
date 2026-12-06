"""split_spans.py SPANS.json: writes SPANS-desk.json (first half of the bytes) and SPANS-hf.json (the rest)."""
import json
import sys

p = sys.argv[1]
plan = json.load(open(p))
total = sum(n for _, n in plan["spans"])
desk, hf, acc = [], [], 0
for off, n in plan["spans"]:
    (desk if acc < total // 2 else hf).append((off, n))
    acc += n
for name, part in (("desk", desk), ("hf", hf)):
    json.dump({"size": plan["size"], "spans": part}, open(p.replace(".json", f"-{name}.json"), "w"))
    print(name, len(part), f"{sum(n for _, n in part) / 1e9:.2f} GB")
