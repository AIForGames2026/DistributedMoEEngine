"""Writes test placements (TASK-56). Usage: mkplace.py OUT RANKS LAYERS EXPERTS PATTERN
PATTERN: mix (tiers cycle v, r, n by key; owners rotate by layer) or a single tier letter (v, r, n)."""
import sys
out, ranks, layers, experts, pattern = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
lines = ["tfplace 1", f"ranks {ranks} layers {layers} experts {experts}"]
for l in range(layers):
    toks = []
    for e in range(experts):
        k = l * experts + e
        owner = ((e + l) % experts) * ranks // experts
        tier = "vrn"[(k * 7) % 3] if pattern == "mix" else pattern
        toks.append(f"{tier}{owner}")
    lines.append(f"{l} " + " ".join(toks))
open(out, "w", newline="\n").write("\n".join(lines) + "\n")
