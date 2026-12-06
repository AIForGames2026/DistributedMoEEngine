"""hf_spans.py URL SPANS.json DEST WORKERS: fetches each span from Hugging Face by Range request into DEST and records its SHA-256."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time

url, plan, dest, workers = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], int(sys.argv[4])
fd = os.open(dest, os.O_WRONLY | os.O_CREAT, 0o644)
if os.fstat(fd).st_size < plan["size"]:
    os.ftruncate(fd, plan["size"])
done = {}
start = time.time()


def fetch(span):
    off, n = span
    for attempt in range(5):
        h = hashlib.sha256()
        pos = off
        p = subprocess.Popen(["curl", "-sfL", "--retry", "3", "-r", f"{off}-{off + n - 1}", url], stdout=subprocess.PIPE)
        while True:
            b = p.stdout.read(8 << 20)
            if not b:
                break
            os.pwrite(fd, b, pos)
            h.update(b)
            pos += len(b)
        if p.wait() == 0 and pos == off + n:
            return off, h.hexdigest()
        time.sleep(5)
    raise RuntimeError(f"span at {off} failed")


got = 0
with concurrent.futures.ThreadPoolExecutor(workers) as ex:
    for (off, n), (o, digest) in zip(plan["spans"], ex.map(fetch, plan["spans"])):
        done[str(o)] = digest
        got += n
        print(f"{got / 1e9:.1f} GB, {got / (time.time() - start) / 1e6:.0f} MB/s", flush=True)
os.fsync(fd)
os.close(fd)
json.dump(done, open(dest + ".hfsums.json", "w"))
print(f"HF_DONE {got} bytes in {time.time() - start:.0f} s", flush=True)
