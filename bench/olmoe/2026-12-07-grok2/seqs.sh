#!/usr/bin/env bash
# TASK-60 on gx10-02: 32 tokens from the engine after each prompt, for tools/ref/ref_grok2.py to check.
# Usage: seqs.sh TFSWARM SRC OUT_DIR
set -u
source ~/lukehinojosa/env.sh
O=$1
S=$2
R=$3
M=~/lukehinojosa/models/t60
F=$M/grok2/grok-2-UD-IQ1_S-00001-of-00002.gguf
mkdir -p "$R"
PYTHONPATH=$S/tools/ref ~/lukehinojosa/tools/ref-venv/bin/python - "$M/tok/tokenizer.json" "$S/LICENSE" "$R" << 'PY'
import json, struct, sys
from tokenizers import Tokenizer
from check_tokenizer import golden_prompts
tok = Tokenizer.from_file(sys.argv[1])
prompts = [tok.encode(p).ids for p in golden_prompts()]
# The last prompt runs past position 1,024, where the attention scores start to grow.
prompts.append(tok.encode(open(sys.argv[2], encoding="utf-8").read()).ids[:1200])
for i, p in enumerate(prompts):
    open(f"{sys.argv[3]}/{i}.tokens", "wb").write(struct.pack(f"<{len(p)}I", *p))
json.dump(prompts, open(f"{sys.argv[3]}/prompts.json", "w"))
PY
for i in 0 1 2 3
do
    n=$(($(stat -c %s "$R/$i.tokens") / 4))
    "$O" local "$F" --gpu --context $n --tokens "$R/$i.tokens" --generate 32 --save "$R/$i.bin" > "$R/$i.log" 2>&1
    echo "prompt $i: exit $?, $(tail -n 1 "$R/$i.log")"
done
python3 - "$R" << 'PY'
import json, struct, sys
out = []
for i, p in enumerate(json.load(open(f"{sys.argv[1]}/prompts.json"))):
    b = open(f"{sys.argv[1]}/{i}.bin", "rb").read()
    n, g = struct.unpack("<2Q", b[:16])
    assert n == len(p)
    out.append([p, list(struct.unpack(f"<{g}I", b[16:16 + 4 * g]))])
json.dump(out, open(f"{sys.argv[1]}/seqs.json", "w"))
PY
