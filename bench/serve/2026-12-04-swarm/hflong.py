#!/usr/bin/env python3
"""TASK-59 baseline: one long Range request, printing its rate every 5 s, to see whether a long stream slows.

Usage: hflong.py START_MB LEN_MB
"""
import sys, time, urllib.request

URL = "https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/main/olmoe-1b-7b-0924-instruct-q8_0.gguf"
lo = int(sys.argv[1]) << 20
hi = lo + (int(sys.argv[2]) << 20) - 1
req = urllib.request.Request(URL, headers={"Range": f"bytes={lo}-{hi}"})
t0 = last = time.time()
got = mark = 0
with urllib.request.urlopen(req) as r:
    while True:
        b = r.read(1 << 20)
        if not b:
            break
        got += len(b)
        now = time.time()
        if now - last >= 5:
            print(f"+{now - t0:5.1f}s {got / 1e9:.2f} GB, {(got - mark) / (now - last) / 1e6:.1f} MB/s", flush=True)
            last, mark = now, got
print(f"total {got / 1e9:.2f} GB in {time.time() - t0:.1f}s, {got / (time.time() - t0) / 1e6:.1f} MB/s")
