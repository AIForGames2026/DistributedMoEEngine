#!/usr/bin/env bash
# TASK-58: downloads nvidia/Qwen3-30B-A3B-NVFP4 (18.1 GB in large files) into this folder and checks each large file's SHA-256.
set -u
cd "$(dirname "$0")"
base=https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4/resolve/2538ded2a4edb247b4d2b4a8ba24e44bd4c017c3
rm -f fetch.result
ok=1
for f in LICENSE README.md added_tokens.json chat_template.jinja config.json generation_config.json hf_quant_config.json merges.txt model.safetensors.index.json special_tokens_map.json tokenizer_config.json vocab.json; do
    curl -fsSL --retry 5 -o "$f" "$base/$f" || ok=0
done
while read -r f sum; do
    curl -fL -C - --retry 5 -s -o "$f" "$base/$f" || ok=0
    echo "$sum  $f" | sha256sum -c - >>fetch.result 2>&1 || ok=0
done <<'EOF'
model-00001-of-00004.safetensors 15bb083c92a763a643972134681a65e0953122df749fb0d236ca905e78e709bd
model-00002-of-00004.safetensors ab6edfed51af3b8c6ca57fc0020290f9da253e9eb2170d7ef051517a845c6b82
model-00003-of-00004.safetensors 57417b5d0bd8b092024608fa98ae8af722c05fe2abb3640a25326a9c231ad939
model-00004-of-00004.safetensors 06c1a1a674d5cd7ccba0a1cd4c56921b573a8c874e36ef02549913daf3efa501
tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
EOF
if [ $ok = 1 ]; then echo ALL-OK >>fetch.result; else echo FAILED >>fetch.result; fi
