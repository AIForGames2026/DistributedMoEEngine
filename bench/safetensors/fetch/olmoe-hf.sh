#!/usr/bin/env bash
# TASK-58: downloads allenai/OLMoE-1B-7B-0924-Instruct (13.8 GB in large files) into this folder and checks each large file's SHA-256.
set -u
cd "$(dirname "$0")"
base=https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/resolve/7f1c97f440f06ce36705e4f2b843edb5925f4498
rm -f fetch.result
ok=1
for f in README.md config.json generation_config.json model.safetensors.index.json olmoe-logo.png special_tokens_map.json tokenizer.json tokenizer_config.json; do
    curl -fsSL --retry 5 -o "$f" "$base/$f" || ok=0
done
while read -r f sum; do
    curl -fL -C - --retry 5 -s -o "$f" "$base/$f" || ok=0
    echo "$sum  $f" | sha256sum -c - >>fetch.result 2>&1 || ok=0
done <<'EOF'
model-00001-of-00003.safetensors 6c79ac0487c3f23e8ee3d38752197d1e4a1a39d6c1438ec5fd7862874bb19321
model-00002-of-00003.safetensors b58ca7a9f28f35d76b56b0ec40fc46c356fd84ccf078083b251a3ad6a2da9a35
model-00003-of-00003.safetensors e93653ed509223e63eabae6f72ac8ea5a41115c5c7785574b9b2068ca0961c45
EOF
if [ $ok = 1 ]; then echo ALL-OK >>fetch.result; else echo FAILED >>fetch.result; fi
