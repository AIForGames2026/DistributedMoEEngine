#!/usr/bin/env bash
# TASK-61 on gx10-02: the reference for Qwen4, transformers 5.23's qwen4_exp on the GGUF's dequantized weights.
cd ~/lukehinojosa
M=models/t61
PYTHONPATH=tools/llama.cpp/gguf-py tools/ref-venv5/bin/python src-t61/tools/ref/ref_qwen38.py --gguf $M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf \
    --config $M/config.json --tokenizer $M/tokenizer-compat/tokenizer.json --out $M/qwen4_golden.tfref --generate 32 \
    --long models/qwen38-flash-next/long_prompt.txt --long-tokens 2600 --tail 32
echo "GOLDEN_EXIT=$?"
