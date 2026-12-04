"""Prints the start of a chat completion's answer, or its error, from stdin."""
import json
import sys

raw = sys.stdin.read()
try:
    r = json.loads(raw)
    print(repr(r["choices"][0]["message"]["content"][:70]) if "choices" in r else "error: " + r["error"]["message"])
except Exception:
    print("bad response", repr(raw[:60]))
