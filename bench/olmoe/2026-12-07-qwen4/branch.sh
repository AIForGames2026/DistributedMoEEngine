#!/usr/bin/env bash
# TASK-61 on gx10-02: the engine against the reference with 1e-6 noise.
source ~/lukehinojosa/env.sh
cd ~/lukehinojosa
M=models/t61
F=$M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
PYTHONPATH=tools/llama.cpp/gguf-py tools/ref-venv5/bin/python bench-t61/control.py src-t61/tools/ref 20 1e-6 $M/qwen4_golden.tfref $F ${F/00001-of/00002-of} $M/config.json bench-t61/noisy.tfref > bench-t61/logs/branch-ref.log 2>&1
TF_GOLDEN_DETAIL=1 zig-out-t61/bin/tfswarm local $F --golden bench-t61/noisy.tfref --gpu --max-step 4096 > bench-t61/logs/branch-gpu.log 2>&1
zig-out-t61/bin/tfswarm local $F --golden bench-t61/noisy.tfref --max-step 4096 > bench-t61/logs/branch-cpu.log 2>&1
echo BRANCH_DONE
