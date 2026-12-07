#!/usr/bin/env bash
# TASK-52 on gx10-02: the final build checks, chat, bit-for-bit comparison and tests, one after another.
source ~/lukehinojosa/env.sh
B=~/lukehinojosa/bench-t52
S=~/lukehinojosa/src-t52
O=~/lukehinojosa/zig-out-t52/bin/tfswarm
M=~/lukehinojosa/models/t52
L=$B/final
mkdir -p $L
cd $S
bash $B/check.sh $O $S $L tiny jamba > $L/check.txt 2>&1
bash $B/chat.sh $O $S $L jamba $M/jamba/ai21labs_AI21-Jamba-Mini-1.7-IQ4_XS.gguf --max-tokens 200 > $L/chat-run.txt 2>&1
export TF_PARTS_REPORT=1
{ zig build test --summary all > $L/test.log 2>&1; echo "TEST_EXIT=$?" >> $L/test.log; }
{ zig build parts-gpu -Dgpu=true > $L/parts-gpu.log 2>&1; echo "PARTS_EXIT=$?" >> $L/parts-gpu.log; }
cd ~/lukehinojosa/bench-t48
B=$HOME/lukehinojosa/bench-t48 bash record.sh $O compare $L/compare tiny olmoe qwen3 qwen36 mixtral moonlight gptoss > $L/record-compare.log 2>&1
echo COMPARE_EXIT=$? >> $L/record-compare.log
echo FINAL_DONE > $L/done
