"""glm_spans.py PART2.gguf FIRST LAST OUT.json: byte spans of a share holding the header, every non-expert tensor and experts FIRST to LAST."""
import json
import os
import sys

import gguf

path, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) + 1, sys.argv[4]
r = gguf.GGUFReader(path)
spans = [(0, int(r.tensors[0].data_offset))]
for t in r.tensors:
    off, n = int(t.data_offset), int(t.n_bytes)
    if "_exps." in t.name:
        per = n // int(t.shape[-1])
        spans.append((off + lo * per, (hi - lo) * per))
    else:
        spans.append((off, n))
spans.sort()
merged = []
for off, n in spans:
    if merged and off <= merged[-1][0] + merged[-1][1]:
        end = max(merged[-1][0] + merged[-1][1], off + n)
        merged[-1] = (merged[-1][0], end - merged[-1][0])
    else:
        merged.append((off, n))
total = sum(n for _, n in merged)
json.dump({"size": os.path.getsize(path), "spans": merged}, open(out, "w"))
print(f"experts {lo} to {hi - 1}: {len(merged)} spans, {total / 1e9:.2f} GB")
