import hashlib, json, sys
plan = json.load(open(sys.argv[2]))
h = hashlib.sha256()
with open(sys.argv[1], "rb", buffering=0) as f:
    for off, n in plan["spans"]:
        f.seek(off)
        left = n
        while left:
            b = f.read(min(left, 16 << 20))
            h.update(b)
            left -= len(b)
print("sha256", h.hexdigest())
