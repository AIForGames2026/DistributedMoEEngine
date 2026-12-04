"""Lets a WSL2 node agent (NAT networking) reach a dashboard on Windows loopback.

In WSL: python3 wsl_relay.py listen WSL_PORT WINDOWS_PORT WINDOWS_PYTHON THIS_FILE_AS_WINDOWS_PATH
Each connection to 127.0.0.1:WSL_PORT in WSL runs this file under Windows Python
("connect WINDOWS_PORT"), which joins the Windows loopback port and pumps stdin and stdout.
The two ports differ, since WSL forwards its own listeners to Windows loopback.
"""
import socket
import subprocess
import sys
import threading


def pump(read, write):
    try:
        while True:
            b = read(65536)
            if not b:
                break
            write(b)
    except OSError:
        pass


def connect(port):
    s = socket.create_connection(("127.0.0.1", port))
    out = sys.stdout.buffer

    def to_stdout(n):
        b = s.recv(n)
        return b

    def write_out(b):
        out.write(b)
        out.flush()

    t = threading.Thread(target=pump, args=(to_stdout, write_out), daemon=True)
    t.start()
    pump(sys.stdin.buffer.raw.read, s.sendall)
    s.shutdown(socket.SHUT_WR)
    t.join()


def serve(port, win_port, py, script):
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("127.0.0.1", port))
    ls.listen(8)
    while True:
        c, _ = ls.accept()
        p = subprocess.Popen([py, script, "connect", str(win_port)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

        def down(c=c, p=p):
            pump(p.stdout.read, c.sendall)
            c.close()

        def up(c=c, p=p):
            pump(c.recv, p.stdin.write)
            p.stdin.close()

        threading.Thread(target=down, daemon=True).start()
        threading.Thread(target=up, daemon=True).start()


if __name__ == "__main__":
    if sys.argv[1] == "connect":
        connect(int(sys.argv[2]))
    else:
        serve(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
