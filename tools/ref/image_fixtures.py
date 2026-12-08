"""Writes src/image_tests: small images and Pillow's decoding of each, for src/image.zig's tests."""
import io
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1] if len(sys.argv) > 1 else "src/image_tests")
out.mkdir(parents=True, exist_ok=True)
W, H = 45, 37
y, x = np.mgrid[0:H, 0:W]
rgb = np.stack([x * 255 // (W - 1), y * 255 // (H - 1), (128 + 100 * np.sin(x / 5) * np.cos(y / 4))], -1).astype(np.uint8)
im = Image.fromarray(rgb)


def save(name, image, **opts):
    buf = io.BytesIO()
    image.save(buf, "PNG" if name.endswith("png") else "JPEG", **opts)
    write(name, buf.getvalue())


def write(name, data):
    (out / name).write_bytes(data)
    got = Image.open(io.BytesIO(data))
    if got.mode.startswith("I"):
        a = (np.asarray(got).astype(np.uint32) >> 8).astype(np.uint8)
        got = Image.fromarray(np.stack([a] * 3, -1))
    elif "A" in got.getbands() or "transparency" in got.info:
        got = got.convert("RGBA")
        back = Image.new("RGBA", got.size, "white")
        got = Image.alpha_composite(back, got).convert("RGB")
    (out / (name + ".rgb")).write_bytes(got.convert("RGB").tobytes())


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def adam7():
    raw = b""
    for x0, y0, dx, dy in [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]:
        for row in rgb[y0::dy, x0::dx]:
            raw += b"\0" + row.tobytes()
    head = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 1)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


rgba = np.dstack([rgb, (x * 5 % 256).astype(np.uint8)])
save("rgb.png", im)
save("gray.png", im.convert("L"))
save("palette.png", im.quantize(16))
save("bits1.png", im.convert("1"))
save("rgba.png", Image.fromarray(rgba))
save("gray16.png", Image.fromarray((x * 1400 + y * 37).astype(np.uint16)))
write("adam7.png", adam7())
save("base444.jpg", im, quality=90, subsampling=0)
save("base420.jpg", im, quality=85, subsampling=2)
save("prog420.jpg", im, quality=85, subsampling=2, progressive=True)
save("gray.jpg", im.convert("L"), quality=85)
save("restart.jpg", im, quality=85, subsampling=2, restart_marker_blocks=2)
