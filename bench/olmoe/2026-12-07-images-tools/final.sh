#!/usr/bin/env bash
# TASK-75 on gx10-02: tests, then every family's bits against TASK-54's build.
source ~/lukehinojosa/env.sh
L=~/lukehinojosa/bench-t75/final
mkdir -p $L
rm -f $L/done
cd ~/lukehinojosa/src-t75
~/lukehinojosa/tools/zig/zig build test --search-prefix ~/lukehinojosa/tools --summary all > $L/test.log 2>&1
echo "TEST_EXIT=$?" >> $L/test.log
export B=$HOME/lukehinojosa/bench-t60/same
bash ~/lukehinojosa/bench-t48/record.sh ~/lukehinojosa/zig-out-t75/bin/tfswarm compare $L/compare tiny olmoe qwen3 qwen36 mixtral moonlight gptoss > $L/record-compare.log 2>&1
echo FINAL_DONE > $L/done
