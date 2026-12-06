"""check_hf.py FILE SPANS.json SUMS.json: hashes each span of the local file and compares with the SHA-256 a Spark recorded from Hugging Face."""
import hashlib
import json
import sys

path, plan, sums = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
bad = 0
with open(path, "rb", buffering=0) as f:
    for off, n in plan["spans"]:
        f.seek(off)
        h = hashlib.sha256()
        left = n
        while left:
            b = f.read(min(left, 16 << 20))
            h.update(b)
            left -= len(b)
        if sums.get(str(off)) != h.hexdigest():
            bad += 1
            print(f"MISMATCH span at {off}", flush=True)
print(f"{len(plan['spans'])} spans checked, {bad} differ", flush=True)
