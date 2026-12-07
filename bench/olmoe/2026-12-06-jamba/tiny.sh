#!/usr/bin/env bash
# TASK-52: one tiny model with the harness. Usage: tiny.sh KIND [extra args]
K=$1
shift
T=~/lukehinojosa/tools
cd ~/lukehinojosa
PYTHONPATH=$T/llama.cpp/gguf-py $T/${VENV:-ref-venv5}/bin/python src-t52/tools/ref/ref_hf.py --tiny $K --llama-cpp $T/llama.cpp \
    --convert-python $T/ref-venv/bin/python --out-dir t52/tiny "$@"
