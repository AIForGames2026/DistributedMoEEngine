"""span_recv.py HOST PORT DEST: dials the desktop and writes each span it sends at its offset in a sparse file of the full length."""
import hashlib
import os
import socket
import struct
import sys

host, port, dest = sys.argv[1], int(sys.argv[2]), sys.argv[3]
s = socket.create_connection((host, port))
s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
f = s.makefile("rb", buffering=8 << 20)


def need(n):
    b = f.read(n)
    if len(b) != n:
        sys.exit("connection ended early")
    return b


size = struct.unpack("<Q", need(8))[0]
fd = os.open(dest, os.O_WRONLY | os.O_CREAT, 0o644)
os.ftruncate(fd, size)
h = hashlib.sha256()
got = 0
while True:
    off, n = struct.unpack("<QQ", need(16))
    if off == 2**64 - 1:
        break
    while n:
        b = f.read(min(n, 8 << 20))
        if not b:
            sys.exit("connection ended early")
        os.pwrite(fd, b, off)
        h.update(b)
        off += len(b)
        n -= len(b)
        got += len(b)
os.fsync(fd)
os.close(fd)
s.sendall(b"k")
print(f"bytes {got}", flush=True)
print(f"sha256 {h.hexdigest()}", flush=True)
