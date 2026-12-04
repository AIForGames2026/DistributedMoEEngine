#!/bin/bash
# TASK-56 same-results check on one Spark: OLMoE, one process against two with mixed placements.
set -u
source ~/lukehinojosa/env.sh
T=~/lukehinojosa/t56/same
BIN=~/lukehinojosa/src/engine/zig-out-56/bin/tfswarm
M=~/lukehinojosa/models/olmoe-1b-7b-0924-instruct-q8_0.gguf
mkdir -p $T
cd $T
common="--gpu --context 256 --tokens $T/real.tokens --generate 24 --chunk 64"
$BIN local $M $common --save $T/base.bin > /dev/null 2> $T/base.log
grep -a "PASS\|FAIL\|decode" $T/base.log | tail -2
$BIN local $M $common --placement $T/mix1.place --compare $T/base.bin > /dev/null 2> $T/mix1.log
echo "mix1 local: $(grep -a 'PASS\|FAIL' $T/mix1.log)"
for p in mix2 mix2vr; do
  $BIN expert $M --port 47480 --rank 1 --ranks 2 --placement $T/$p.place --gpu --payload f32 > /dev/null 2> $T/$p-rank1.log &
  ex=$!
  sleep 20
  $BIN router $M --peer tcp:127.0.0.1:47480 --placement $T/$p.place --payload f32 $common --compare $T/base.bin > /dev/null 2> $T/$p.log
  kill $ex 2>/dev/null
  wait $ex 2>/dev/null
  echo "$p two ranks: $(grep -a 'PASS\|FAIL' $T/$p.log)"
  grep -a "grouped jobs" $T/$p-rank1.log | sed 's/, [0-9]* us each.*//'
done
