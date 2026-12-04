#!/usr/bin/env python3
"""TASK-59 baseline: raw TCP speed of a path, with P parallel streams.

  tcpbulk.py serve PORT [BIND]          sends each connection the byte count it asks for
  tcpbulk.py get HOST PORT MB STREAMS   asks for MB in total over STREAMS connections and times it
  tcpbulk.py put HOST PORT MB STREAMS   sends MB in total over STREAMS connections and times it
The receiver connects, so a machine that takes no inbound connections can still be measured receiving.
"""
import socket, struct, sys, threading, time

BUF = bytes(1 << 20)


def serve(port, bind):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((bind, port))
    s.listen(64)
    while True:
        c, _ = s.accept()
        threading.Thread(target=send, args=(c,), daemon=True).start()


def send(c):
    with c:
        want = struct.unpack("<Q", c.recv(8, socket.MSG_WAITALL))[0]
        if want >> 63:
            buf = bytearray(1 << 20)
            left = want & ((1 << 63) - 1)
            while left > 0:
                k = c.recv_into(buf)
                if k == 0:
                    break
                left -= k
            c.sendall(b"k")
            return
        while want > 0:
            n = min(want, len(BUF))
            c.sendall(BUF[:n])
            want -= n


def fetch(host, port, n, got, i):
    c = socket.create_connection((host, port))
    with c:
        c.sendall(struct.pack("<Q", n))
        buf = bytearray(1 << 20)
        while got[i] < n:
            k = c.recv_into(buf)
            if k == 0:
                break
            got[i] += k


def push(host, port, n, got, i):
    c = socket.create_connection((host, port))
    with c:
        c.sendall(struct.pack("<Q", n | (1 << 63)))
        left = n
        while left > 0:
            k = min(left, len(BUF))
            c.sendall(BUF[:k])
            left -= k
        c.recv(1)
        got[i] = n


def get(host, port, mb, streams, fn=fetch):
    per = (mb << 20) // streams
    got = [0] * streams
    t0 = time.time()
    ts = [threading.Thread(target=fn, args=(host, port, per, got, i)) for i in range(streams)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.time() - t0
    print(f"tcp {host}:{port} streams={streams} bytes={sum(got)} seconds={dt:.2f} MB/s={sum(got) / dt / 1e6:.1f}")


if sys.argv[1] == "serve":
    serve(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "0.0.0.0")
else:
    get(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), push if sys.argv[1] == "put" else fetch)
