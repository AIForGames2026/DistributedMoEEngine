#!/usr/bin/env python3
"""TASK-59 baseline: raw Hugging Face speed with N parallel Range requests, data discarded.

Usage: hfspeed.py STREAMS TOTAL_MB [START_MB]
Each stream fetches TOTAL_MB / STREAMS of OLMoE Q8_0 as consecutive 32 MB ranges.
"""
import sys, threading, time, urllib.request

URL = "https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/main/olmoe-1b-7b-0924-instruct-q8_0.gguf"
STEP = 32 << 20


def final_url():
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req) as r:
        return r.geturl()


def worker(url, lo, hi, got, i):
    at = lo
    while at < hi:
        end = min(at + STEP, hi) - 1
        req = urllib.request.Request(url, headers={"Range": f"bytes={at}-{end}"})
        with urllib.request.urlopen(req) as r:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                got[i] += len(b)
        at = end + 1


def main():
    streams = int(sys.argv[1])
    total = int(sys.argv[2]) << 20
    start = (int(sys.argv[3]) if len(sys.argv) > 3 else 0) << 20
    url = final_url()
    per = total // streams
    got = [0] * streams
    t0 = time.time()
    ts = [threading.Thread(target=worker, args=(url, start + i * per, start + (i + 1) * per, got, i)) for i in range(streams)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.time() - t0
    n = sum(got)
    host = url.split("/")[2]
    print(f"hf streams={streams} bytes={n} seconds={dt:.2f} MB/s={n / dt / 1e6:.1f} host={host}")


main()
