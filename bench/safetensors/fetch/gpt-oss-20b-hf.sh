#!/usr/bin/env bash
# TASK-58: downloads openai/gpt-oss-20b (13.8 GB in large files) into this folder and checks each large file's SHA-256.
set -u
cd "$(dirname "$0")"
base=https://huggingface.co/openai/gpt-oss-20b/resolve/6cee5e81ee83917806bbde320786a8fb61efebee
rm -f fetch.result
ok=1
for f in LICENSE README.md USAGE_POLICY chat_template.jinja config.json generation_config.json model.safetensors.index.json special_tokens_map.json tokenizer_config.json; do
    curl -fsSL --retry 5 -o "$f" "$base/$f" || ok=0
done
while read -r f sum; do
    curl -fL -C - --retry 5 -s -o "$f" "$base/$f" || ok=0
    echo "$sum  $f" | sha256sum -c - >>fetch.result 2>&1 || ok=0
done <<'EOF'
model-00000-of-00002.safetensors 16d0f997dcfc4462089d536bffe51b4bcea2f872f5c430be09ef8ed392312427
model-00001-of-00002.safetensors 4fbe328ab445455d6f58dc73852b85873bd626986310abd91cd4d2ce3245eaea
model-00002-of-00002.safetensors a18106b209e9ab35c3406db4f6f12a927364a058b21e9d1373d682e20674b303
tokenizer.json 0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3
EOF
if [ $ok = 1 ]; then echo ALL-OK >>fetch.result; else echo FAILED >>fetch.result; fi
