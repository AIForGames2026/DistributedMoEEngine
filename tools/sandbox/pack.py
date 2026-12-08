"""Packs Python for the chat page's sandbox (TASK-75) into csrc/python/python.pack.

  python -I pack.py python-3.14.9-wasi_sdk-24.zip OUT

The zip is from https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.14.9.
The module's debug data and the parts of the library that cannot work there are left out. The rest
of the library is compiled first, by that same Python (Node 20 or later runs it).
"""
import hashlib
import io
import os
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

SHA256 = "8de7834105edef8db8a13299e2587cf8945021dd8764f2691d83bbc25129dfa2"
LIB = "lib/python3.14/"
SKIP = (
    "test/", "idlelib/", "tkinter/", "turtledemo/", "ensurepip/", "pydoc_data/", "venv/", "curses/", "dbm/", "sqlite3/",
    "multiprocessing/", "concurrent/interpreters/", "_pyrepl/", "wsgiref/", "xmlrpc/", "ctypes/", "lib-dynload/", "site-packages/",
    "asyncio/", "unittest/", "email/", "http/", "urllib/", "distutils/", "lib2to3/", "profiling/", "compression/",
    "turtle", "pydoc", "pdb", "doctest", "imaplib", "smtplib", "poplib", "ftplib", "nntplib", "telnetlib", "socketserver", "ssl",
    "webbrowser", "mailbox", "cProfile", "profile", "pstats", "tarfile", "zipapp", "pty", "tty", "antigravity", "_sysconfigdata",
    "__phello__/", "subprocess", "trace.py", "bdb", "cmd.py", "code.py", "rlcompleter", "nturl2path", "ntpath",
)


def leb(d, p):
    r = s = 0
    while True:
        b = d[p]
        p += 1
        r |= (b & 127) << s
        s += 7
        if b < 128:
            return r, p


def strip(d):
    """The module without its custom sections."""
    out = d[:8]
    p = 8
    while p < len(d):
        n, q = leb(d, p + 1)
        if d[p] != 0:
            out += d[p:q + n]
        p = q + n
    return out


NODE = """
const { WASI } = require("wasi");
const fs = require("fs");
const wasi = new WASI({ version: "preview1", args: ["python", "-S", "-P", "/compile.py"], env: { PYTHONHOME: "/", PYTHONDONTWRITEBYTECODE: "1" }, preopens: { "/": process.argv[1] } });
WebAssembly.instantiate(fs.readFileSync(process.argv[1] + "/python.wasm"), wasi.getImportObject()).then(({ instance }) => wasi.start(instance));
"""

COMPILE = """
from importlib import _bootstrap_external as b
for i, name in enumerate(open("/names").read().split()):
    src = open(f"/{i}.py", "rb").read()
    code = compile(src, name, "exec", dont_inherit=True)
    with open(f"/{i}.pyc", "wb") as f:
        f.write(b._code_to_hash_pyc(code, bytes(8), False))
"""


def compiled(z, names):
    """The compiled form of each library file."""
    with tempfile.TemporaryDirectory() as d:
        # Node cannot list folders for it on Windows, so the library is a zip there too.
        os.mkdir(os.path.join(d, "lib"))
        with zipfile.ZipFile(os.path.join(d, "lib", "python314.zip"), "w") as lib:
            for i, n in enumerate(names):
                lib.writestr(n.removeprefix(LIB), z.read(n))
                with open(os.path.join(d, f"{i}.py"), "wb") as f:
                    f.write(z.read(n))
        z.extract("python.wasm", d)
        with open(os.path.join(d, "names"), "w", newline="") as f:
            f.write(" ".join(n.removeprefix(LIB) for n in names))
        with open(os.path.join(d, "compile.py"), "w", newline="") as f:
            f.write(COMPILE)
        subprocess.run(["node", "--no-warnings", "-e", NODE, d], check=True)
        out = {}
        for i, n in enumerate(names):
            with open(os.path.join(d, f"{i}.pyc"), "rb") as f:
                out[n] = f.read()
        return out


def main(src, dst):
    raw = open(src, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "this is not the expected file"
    z = zipfile.ZipFile(io.BytesIO(raw))
    wasm = strip(z.read("python.wasm"))
    lib = io.BytesIO()
    names = [n for n in sorted(z.namelist()) if n.startswith(LIB) and n.endswith(".py") and not n.removeprefix(LIB).startswith(SKIP)]
    with zipfile.ZipFile(lib, "w", zipfile.ZIP_STORED) as out:
        for n, data in compiled(z, names).items():
            out.writestr(zipfile.ZipInfo(n.removeprefix(LIB) + "c"), data)
    all_ = wasm + lib.getvalue()
    data = struct.pack("<II", len(wasm), len(all_)) + zlib.compress(all_, 9)
    open(dst, "wb").write(data)
    print(f"{len(names)} modules, {len(wasm)} + {lib.tell()} bytes, packed to {len(data)}")


main(*sys.argv[1:])
