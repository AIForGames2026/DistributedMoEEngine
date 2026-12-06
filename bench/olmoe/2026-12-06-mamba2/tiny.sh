#!/usr/bin/env bash
# TASK-50: one tiny model with the harness. Usage: tiny.sh KIND [extra args]
K=$1
shift
T=~/lukehinojosa/tools
cd ~/lukehinojosa
PYTHONPATH=$T/llama.cpp/gguf-py $T/${VENV:-ref-venv5}/bin/python src-t50/tools/ref/ref_hf.py --tiny $K --llama-cpp $T/llama.cpp \
    --convert-python $T/ref-venv/bin/python --out-dir t50/tiny "$@"
