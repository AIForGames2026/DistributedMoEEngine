#!/bin/bash
# Runs one placement file on the whole OLMoE file (router plus expert ranks on spare ports) and compares
# every token and logit with one process. Usage: place57.sh PLACEMENT LABEL
set -u
source ~/lukehinojosa/env.sh
T=~/lukehinojosa/t57
BIN=${BIN:-~/lukehinojosa/src/engine/zig-out-57/bin/tfswarm}
M=$T/dmodels/olmoe-1b-7b-0924-instruct-q8_0.gguf
P=$1
L=$2
cd $T/same
ranks=$(sed -n 2p $P | awk '{print $2}')
common="--gpu --context 256 --tokens $T/real.tokens --generate 24 --chunk 64"
peers=""
pids=""
for r in $(seq 1 $((ranks - 1))); do
  $BIN expert $M --port $((47480 + r)) --rank $r --ranks $ranks --gpu --placement $P --payload f32 > /dev/null 2> $L-rank-$r.log &
  pids="$pids $!"
  peers="$peers --peer tcp:127.0.0.1:$((47480 + r))"
done
sleep 15
cache=""
if sed 1,2d $P | grep -q "n0"; then
  cache="--cache 64"
fi
$BIN router $M $peers --payload f32 --placement $P $cache $common --compare base.bin > /dev/null 2> $L.log
echo "$L: $(grep -a 'PASS\|FAIL' $L.log | tail -1)"
kill $pids 2>/dev/null
wait 2>/dev/null
