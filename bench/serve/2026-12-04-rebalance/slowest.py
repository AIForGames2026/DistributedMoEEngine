"""Prints the longest request in an ask log (lines start with START to END times)."""
import sys
from datetime import datetime

worst = (0.0, "")
for line in open(sys.argv[1]):
    f = line.split(" ", 3)
    if len(f) < 4 or f[1] != "to":
        continue
    a, b = (datetime.strptime(x, "%H:%M:%S.%f") for x in (f[0], f[2]))
    worst = max(worst, ((b - a).total_seconds(), line.strip()))
print(f"{worst[0]:.1f} s: {worst[1]}")
