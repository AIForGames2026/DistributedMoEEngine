#!/usr/bin/env bash
# TASK-51 on gx10-02: the final build checks, chat, bit-for-bit comparison and tests, one after another.
source ~/lukehinojosa/env.sh
B=~/lukehinojosa/bench-t51
S=~/lukehinojosa/src-t51
O=~/lukehinojosa/zig-out-t51/bin/tfswarm
M=~/lukehinojosa/models/t51
L=$B/final
mkdir -p $L
cd $S
bash $B/check.sh $O $S $L tiny scout > $L/check.txt 2>&1
bash $B/chat.sh $O $S $L scout $M/scout/Llama-4-Scout-17B-16E-Instruct-Q4_K_M-00001-of-00002.gguf --max-tokens 200 > $L/chat-run.txt 2>&1
export TF_PARTS_REPORT=1
{ zig build test --summary all > $L/test.log 2>&1; echo "TEST_EXIT=$?" >> $L/test.log; }
{ zig build parts-gpu -Dgpu=true > $L/parts-gpu.log 2>&1; echo "PARTS_EXIT=$?" >> $L/parts-gpu.log; }
cd ~/lukehinojosa/bench-t48
B=$HOME/lukehinojosa/bench-t48 bash record.sh $O compare $L/compare tiny olmoe qwen3 qwen36 mixtral moonlight gptoss > $L/record-compare.log 2>&1
echo COMPARE_EXIT=$? >> $L/record-compare.log
echo FINAL_DONE > $L/done
