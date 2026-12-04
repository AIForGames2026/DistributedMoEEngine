"""Writes a use-count file where COUNT (layer, expert)s from key START are called far more than the rest.
Usage: make_use.py OUT START COUNT"""
import sys

out, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
layers, experts = 16, 64
lines = ["tfuse 1", f"layers {layers} experts {experts}"]
for l in range(layers):
    counts = []
    for e in range(experts):
        k = l * experts + e
        counts.append("1000" if start <= k < start + count else "1")
    lines.append(f"{l} " + " ".join(counts))
open(out, "w", newline="\n").write("\n".join(lines) + "\n")
