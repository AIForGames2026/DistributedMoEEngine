"""Prints where one (layer, expert)'s gate weights start in a GGUF file, for the wrong-piece test.
Usage: unit_offset.py FILE LAYER EXPERT"""
import struct
import sys

path, layer, expert = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
f = open(path, "rb")


def u32():
    return struct.unpack("<I", f.read(4))[0]


def u64():
    return struct.unpack("<Q", f.read(8))[0]


def string():
    return f.read(u64()).decode()


sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def skip_value(t):
    if t == 8:
        string()
    elif t == 9:
        inner, n = u32(), u64()
        for _ in range(n):
            skip_value(inner)
    else:
        f.read(sizes[t])


assert f.read(4) == b"GGUF"
version, tensors, kvs = u32(), u64(), u64()
align = 32
for _ in range(kvs):
    key, t = string(), u32()
    if key == "general.alignment":
        align = u32()
    else:
        skip_value(t)
infos = {}
for _ in range(tensors):
    name = string()
    dims = [u64() for _ in range(u32())]
    kind, off = u32(), u64()
    infos[name] = (dims, kind, off)
data = (f.tell() + align - 1) // align * align
dims, kind, off = infos[f"blk.{layer}.ffn_gate_exps.weight"]
assert kind == 8, "expects Q8_0"
per_expert = dims[0] * dims[1] // 32 * 34
print(data + off + expert * per_expert, per_expert)
