#!/usr/bin/env bash
# TASK-61 on gx10-02: Qwen4's tokenizer and chat template against Hugging Face's.
source ~/lukehinojosa/env.sh
cd ~/lukehinojosa/src-t61
zig build tftok -Doptimize=ReleaseFast --prefix ../zig-out-t61tok || zig build -Doptimize=ReleaseFast --prefix ../zig-out-t61tok
T=$(realpath ../zig-out-t61tok/bin/tftok)
M=~/lukehinojosa/models/t61
F=$M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
P=~/lukehinojosa/tools/ref-venv5/bin/python
$P tools/ref/check_tokenizer.py --tokenizer $M/tokenizer-compat/tokenizer.json --tftok $T --source $F --long Plan.md
$P tools/ref/check_chat.py --hf-dir $M/tokenizer-compat --tftok $T --source $F --gguf-template $F
