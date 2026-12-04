"""Writes a placement like BASE but with keys LO to HI (inclusive) set to TOKEN, e.g. v2.
Usage: variant.py BASE OUT LO HI TOKEN"""
import sys

base, out, lo, hi, tok = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
lines = open(base).read().split("\n")
res = lines[:2]
experts = int(lines[1].split()[-1])
for line in lines[2:]:
    f = line.split()
    if f:
        layer = int(f[0])
        for e in range(experts):
            if lo <= layer * experts + e <= hi:
                f[1 + e] = tok
        line = " ".join(f)
    res.append(line)
open(out, "w", newline="\n").write("\n".join(res))
