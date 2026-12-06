#!/usr/bin/env bash
# TASK-49 on gx10-02: each real model's golden from transformers, then the engine's checks against it
# and the scripted chat, one model at a time. A golden already made is kept.
# Usage: real.sh [model ...]   (models: granite v2lite phi; all by default)
set -u
source ~/lukehinojosa/env.sh
B=~/lukehinojosa/bench-t49
S=~/lukehinojosa/src-t49
O=~/lukehinojosa/zig-out-t49/bin/tfswarm
M=~/lukehinojosa/models/t49
P4=~/lukehinojosa/tools/ref-venv/bin/python
P5=~/lukehinojosa/tools/ref-venv5/bin/python
export PYTHONPATH=~/lukehinojosa/tools/llama.cpp/gguf-py
W=${*:-granite v2lite phi}
log()
{
    echo "$(date +%T) $*"
}
cd "$S"
for w in $W
do
    case $w in
        granite)
            F=$M/granite-3.1-3b-a800m-instruct-Q8_0.gguf
            H=$M/granite-src
            G=$M/granite_golden.tfref
            [ -f $G ] || "$P4" tools/ref/ref_hf.py --gguf $F --config $H --tokenizer $H/tokenizer.json --generate 32 --out $G > $B/logs/golden-granite.log 2>&1
            ;;
        v2lite)
            # transformers 5.23: 4.57's DeepSeek V2 attention leaves out YaRN's scale.
            F=$M/DeepSeek-V2-Lite-Chat-Q8_0.gguf
            H=$M/v2lite-src
            G=$M/v2lite_golden.tfref
            [ -f $G ] || "$P5" tools/ref/ref_hf.py --gguf $F --config $H --tokenizer $H/tokenizer.json --generate 32 --out $G > $B/logs/golden-v2lite.log 2>&1
            ;;
        phi)
            F=$M/phi35moe/Phi-3.5-MoE-instruct-Q4_K_M.gguf
            H=$M/phi35moe/hf
            G=$M/phi35moe_golden.tfref
            [ -f $G ] || "$P4" tools/ref/ref_hf.py --gguf $F --config $H --tokenizer $H/tokenizer.json --generate 32 --out $G > $B/logs/golden-phi.log 2>&1
            ;;
    esac
    log "$w golden exit $?"
    bash $B/check.sh $O $S $B/logs $w
    bash $B/chat.sh $O $S $B/logs $w $F --max-tokens 200
done
log REAL_DONE
