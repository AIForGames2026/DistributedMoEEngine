"""Writes OLMoE's tokenizer.json with a pre-tokenizer pattern no hand-written splitter has (TASK-47)."""
import json
import sys

PATTERNS = {
    # Mistral's Tekken pattern: gpt-oss's case-split words without contractions, single digits.
    "tekken": [r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"],
    # Two splits in turn: numbers in pairs first, then words, punctuation and spaces with a lookahead.
    "two": [r"\p{N}{1,2}", r"(?i:'s|'re)| ?\p{L}+(?!\p{L})| ?[\p{P}\p{S}]+|\s+(?!\S)|\s+"],
}

src, kind, out = sys.argv[1:4]
d = json.load(open(src, encoding="utf-8"))
d["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [
    {"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": False} for r in PATTERNS[kind]
] + [{"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]}
json.dump(d, open(out, "w", encoding="utf-8", newline=""), ensure_ascii=False)
print(f"wrote {out}: {PATTERNS[kind]}")
