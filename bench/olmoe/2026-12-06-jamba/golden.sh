#!/usr/bin/env bash
# TASK-52 on gx10-02: Jamba Mini 1.7's golden from transformers 5.23 on the GGUF's dequantized weights.
cd ~/lukehinojosa
source env.sh
T=tools
M=models/t52
PYTHONPATH=$T/llama.cpp/gguf-py $T/ref-venv5/bin/python src-t52/tools/ref/ref_hf.py --gguf $M/jamba/ai21labs_AI21-Jamba-Mini-1.7-IQ4_XS.gguf \
    --config $M/jamba-src/config.json --tokenizer $M/jamba-src/tokenizer.json --out $M/jamba_golden.tfref --generate 32
echo "GOLDEN_EXIT=$?"
