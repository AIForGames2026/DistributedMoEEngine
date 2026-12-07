#!/usr/bin/env bash
# TASK-53 on gx10-02: LongCat-Flash-Lite golden from transformers 4.57 and Meituan code on the GGUF's dequantized weights.
cd ~/lukehinojosa
source env.sh
T=tools
export LONGCAT_CODE=$PWD/models/t53/lite-src
M=models/t53
PYTHONPATH=$T/longcat-llama.cpp/gguf-py $T/ref-venv/bin/python src-t53/tools/ref/ref_hf.py --gguf $M/lite/LongCat-Flash-Lite-Q4_K_M.gguf \
    --config $M/lite-src/config.json --tokenizer $M/lite-src/tokenizer.json --out $M/lite_golden.tfref --generate 32
echo "GOLDEN_EXIT=$?"
