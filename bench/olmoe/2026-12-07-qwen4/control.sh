#!/usr/bin/env bash
# TASK-61 on gx10-02: control.py with fewer threads, then with rounding-sized noise; and where the engine's choices first differ.
source ~/lukehinojosa/env.sh
cd ~/lukehinojosa
M=models/t61
A="$M/qwen4_golden.tfref $M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf $M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf $M/config.json"
TF_GOLDEN_DETAIL=1 zig-out-t61/bin/tfswarm local $M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --golden $M/qwen4_golden.tfref --gpu --max-step 4096 > bench-t61/logs/detail-gpu.log 2>&1
export PYTHONPATH=tools/llama.cpp/gguf-py
for c in "7 0" "20 1e-7" "20 1e-6"
do
    tools/ref-venv5/bin/python bench-t61/control.py src-t61/tools/ref $c $A > "bench-t61/logs/control-${c// /-}.log" 2>&1
done
echo CONTROL_DONE
