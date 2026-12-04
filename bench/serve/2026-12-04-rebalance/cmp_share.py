"""Compares every piece a share record lists against the whole file, and reports the first differing offsets.
Usage: cmp_share.py WHOLE SHARE RECORD"""
import sys

whole, share, record = sys.argv[1], sys.argv[2], sys.argv[3]
bad = 0
total = 0
with open(whole, "rb") as w, open(share, "rb") as s:
    for line in open(record):
        f = line.split()
        if not f or f[0] != "piece":
            continue
        off, n = int(f[2]), int(f[3])
        total += n
        done = 0
        while done < n:
            step = min(16 << 20, n - done)
            w.seek(off + done)
            s.seek(off + done)
            a, b = w.read(step), s.read(step)
            if a != b:
                first = next(i for i in range(step) if a[i] != b[i])
                print(f"differs at {off + done + first}")
                bad += 1
            done += step
print(f"{share}: {total} bytes in pieces, {bad} differing blocks")
