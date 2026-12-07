#!/usr/bin/env bash
# TASK-53: one tiny model with the harness. Usage: tiny.sh KIND [extra args]
K=$1
shift
T=~/lukehinojosa/tools
cd ~/lukehinojosa
export LONGCAT_CODE=$PWD/models/t53/lite-src
case $K in
    longcat*) V=ref-venv; C=$T/longcat-llama.cpp ;;
    *) V=ref-venv5; C=$T/llama.cpp ;;
esac
PYTHONPATH=$C/gguf-py $T/$V/bin/python src-t53/tools/ref/ref_hf.py --tiny $K --llama-cpp $C \
    --convert-python $T/ref-venv/bin/python --out-dir t53/tiny "$@"
