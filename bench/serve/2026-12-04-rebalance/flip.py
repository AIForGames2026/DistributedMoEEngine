"""Flips one byte inside each listed (layer, expert)'s gate weights in a share file, or puts them back.
Usage: flip.py MODEL SHARE SAVED flip KEY...   or   flip.py MODEL SHARE SAVED restore KEY..."""
import json
import os
import subprocess
import sys

model, share, saved, action, keys = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], [int(k) for k in sys.argv[5:]]
here = os.path.dirname(os.path.abspath(__file__))
old = json.load(open(saved)) if os.path.exists(saved) else {}
with open(share, "r+b") as f:
    for k in keys:
        out = subprocess.check_output([sys.executable, os.path.join(here, "unit_offset.py"), model, str(k // 64), str(k % 64)])
        at = int(out.split()[0]) + 1000
        f.seek(at)
        if action == "flip":
            b = f.read(1)[0]
            old[str(k)] = [at, b]
            f.seek(at)
            f.write(bytes([b ^ 0x40]))
        elif str(k) in old:
            f.write(bytes([old[str(k)][1]]))
json.dump(old, open(saved, "w"))
print(action, keys)
