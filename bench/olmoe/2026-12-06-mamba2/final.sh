#!/usr/bin/env bash
# TASK-50 on gx10-02: the final build's checks, chats, bit-for-bit comparison and tests, one after another.
source ~/lukehinojosa/env.sh
B=~/lukehinojosa/bench-t50
S=~/lukehinojosa/src-t50
O=~/lukehinojosa/zig-out-t50/bin/tfswarm
M=~/lukehinojosa/models/t50
L=$B/final
mkdir -p $L
cd $S
bash $B/check.sh $O $S $L tiny granite bolt > $L/check.txt 2>&1
bash $B/chat.sh $O $S $L granite4 $M/granite-4.0-h-tiny-Q8_0.gguf --max-tokens 200 > $L/chat-run.txt 2>&1
bash $B/chat.sh $O $S $L bolt $M/bolt/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf --max-tokens 200 >> $L/chat-run.txt 2>&1
export TF_PARTS_REPORT=1
{ zig build test --summary all > $L/test.log 2>&1; echo "TEST_EXIT=$?" >> $L/test.log; }
{ zig build parts-gpu -Dgpu=true > $L/parts-gpu.log 2>&1; echo "PARTS_EXIT=$?" >> $L/parts-gpu.log; }
cd ~/lukehinojosa/bench-t48
B=$HOME/lukehinojosa/bench-t48 bash record.sh $O compare $L/compare tiny olmoe qwen3 qwen36 mixtral moonlight gptoss > $L/record-compare.log 2>&1
echo COMPARE_EXIT=$? >> $L/record-compare.log
echo FINAL_DONE > $L/done
