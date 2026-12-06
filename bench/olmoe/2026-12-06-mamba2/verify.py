#!/usr/bin/env python3
"""TASK-49: checks each downloaded file's SHA-256 against Hugging Face's record for the pinned revision.
Usage: verify.py REPO REVISION DIR [FILE ...]   (every LFS file of the revision by default)"""
import hashlib
import os
import sys

from huggingface_hub import HfApi

repo, rev, folder, *only = sys.argv[1:]
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
bad = 0
for s in info.siblings:
    if s.lfs is None or (only and s.rfilename not in only):
        continue
    h = hashlib.sha256()
    with open(os.path.join(folder, s.rfilename), "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    ok = h.hexdigest() == s.lfs.sha256
    bad += not ok
    print(f"{s.rfilename}: {'sha256 ok' if ok else 'MISMATCH'}")
sys.exit(1 if bad else 0)
