"""span_send.py PORT FILE SPANS.json: waits for one Spark to dial in, then sends the file's size and each span as offset, length and bytes."""
import hashlib
import json
import socket
import struct
import sys
import time

port, path, plan = int(sys.argv[1]), sys.argv[2], json.load(open(sys.argv[3]))
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
srv.bind(("0.0.0.0", port))
srv.listen(1)
print(f"listening {port}", flush=True)
conn, peer = srv.accept()
print(f"from {peer[0]}", flush=True)
h = hashlib.sha256()
conn.sendall(struct.pack("<Q", plan["size"]))
sent, start, last = 0, time.time(), time.time()
with open(path, "rb", buffering=0) as f:
    for off, n in plan["spans"]:
        conn.sendall(struct.pack("<QQ", off, n))
        f.seek(off)
        left = n
        while left:
            b = f.read(min(left, 8 << 20))
            if not b:
                sys.exit(f"short read at {off}")
            conn.sendall(b)
            h.update(b)
            left -= len(b)
            sent += len(b)
        if time.time() - last >= 30:
            last = time.time()
            print(f"{sent / 1e9:.1f} GB, {sent / (last - start) / 1e6:.0f} MB/s", flush=True)
conn.sendall(struct.pack("<QQ", 2**64 - 1, 0))
conn.shutdown(socket.SHUT_WR)
conn.recv(1)
secs = time.time() - start
print(f"bytes {sent} in {secs:.0f} s, {sent / secs / 1e6:.0f} MB/s", flush=True)
print(f"sha256 {h.hexdigest()}", flush=True)
