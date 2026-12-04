#!/usr/bin/env bash
# TASK-58: downloads Qwen/Qwen3-30B-A3B-FP8 (32.5 GB in large files) into this folder and checks each large file's SHA-256.
set -u
cd "$(dirname "$0")"
base=https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/resolve/d206ba732169f29bb77fbf80fc2c4b81d4d30782
rm -f fetch.result
ok=1
for f in LICENSE README.md config.json generation_config.json merges.txt model.safetensors.index.json tokenizer_config.json vocab.json; do
    curl -fsSL --retry 5 -o "$f" "$base/$f" || ok=0
done
while read -r f sum; do
    curl -fL -C - --retry 5 -s -o "$f" "$base/$f" || ok=0
    echo "$sum  $f" | sha256sum -c - >>fetch.result 2>&1 || ok=0
done <<'EOF'
model-00001-of-00007.safetensors f8491994563a8ef470fe940838d7346d9d3d1bab94c20d502ea296cc911889bd
model-00002-of-00007.safetensors c35060a9398b98a3dc4f6aca05a8d0e3e9a895a5c0b63087bc3aeee61c30c0ba
model-00003-of-00007.safetensors 555993d80ccf12dfc63a6c19f6b54f8252e48819f07a0b52c29f66959415c379
model-00004-of-00007.safetensors 714ec1cab66a49faad208ad96891a0d3214cbfc546c6de2dc62569f4ad5945d0
model-00005-of-00007.safetensors f0d9da7fd143c96c53f32aad7cfad873c3b4947cd204fa20d301e83f53161afe
model-00006-of-00007.safetensors 74d23e6c0978f437962cd074e9a708b447451bfc398b1d27f2f70f6558fc934e
model-00007-of-00007.safetensors 0dd3273ac4b27382172c7fb80632da3b08f8da83fd2826af44698e15247d088f
tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
EOF
if [ $ok = 1 ]; then echo ALL-OK >>fetch.result; else echo FAILED >>fetch.result; fi
