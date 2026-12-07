#!/usr/bin/env bash
# TASK-60 on gx10-02: Grok-2's golden from the PyTorch port on the GGUF's dequantized weights.
cd ~/lukehinojosa
M=models/t60
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tools/llama.cpp/gguf-py tools/ref-venv/bin/python src-t60/tools/ref/ref_grok2.py --gguf $M/grok2/grok-2-UD-IQ1_S-0000{1,2}-of-00002.gguf \
    --config $M/xai/config.json --seqs bench-t60/seqs/seqs.json --out $M/grok2_golden.tfref --yarn-too
echo "GOLDEN_EXIT=$?"
