#!/usr/bin/env bash
# TASK-60 on gx10-02: build, reference checks, chat, tests, then the bit-for-bit comparison with TASK-54's build.
source ~/lukehinojosa/env.sh
B=~/lukehinojosa/bench-t60
S=~/lukehinojosa/src-t60
O=~/lukehinojosa/zig-out-t60/bin/tfswarm
L=$B/final
mkdir -p $L
cd $S
zig build tfswarm -Doptimize=ReleaseFast -Drdma=true -Dgpu=true --prefix ../zig-out-t60 > $L/build.log 2>&1
echo "BUILD_EXIT=$?"
bash $B/check.sh $O $S $L tiny real long > $L/check.txt 2>&1
bash $B/chat.sh $O $S $L grok2 ~/lukehinojosa/models/t60/grok2/grok-2-UD-IQ1_S-00001-of-00002.gguf --max-tokens 120 > $L/chat-run.txt 2>&1
export TF_PARTS_REPORT=1
zig build test --summary all > $L/test.log 2>&1
echo "TEST_EXIT=$?" >> $L/test.log
zig build parts-gpu -Dgpu=true > $L/parts-gpu.log 2>&1
echo "PARTS_EXIT=$?" >> $L/parts-gpu.log
unset TF_PARTS_REPORT
export B=$HOME/lukehinojosa/bench-t60/same
mkdir -p $B
cp -r ~/lukehinojosa/bench-t48/tiny $B/
W="tiny olmoe qwen3 qwen36 mixtral moonlight gptoss"
bash ~/lukehinojosa/bench-t48/record.sh ~/lukehinojosa/zig-out-t54/bin/tfswarm save $B/save $W > $L/record-save.log 2>&1
bash ~/lukehinojosa/bench-t48/record.sh $O compare $B/compare $W > $L/record-compare.log 2>&1
echo FINAL_DONE > $L/done
