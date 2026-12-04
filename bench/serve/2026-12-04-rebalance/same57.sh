#!/bin/bash
# TASK-57 bit-for-bit check: reruns the dashboard's own ranks (the same share files and placements)
# with the router comparing every token and logit to one process on the whole file. Usage: same57.sh LABEL NODES
# It stops the dashboard's run, runs the check, and loads the model again on the same nodes.
set -u
source ~/lukehinojosa/env.sh
T=~/lukehinojosa/t57
BIN=~/lukehinojosa/src/engine/zig-out-57/bin/tfswarm
M=$T/dmodels/olmoe-1b-7b-0924-instruct-q8_0.gguf
L=$1
mkdir -p $T/same
cd $T/same
common="--gpu --context 256 --tokens $T/real.tokens --generate 24 --chunk 64"
if [ ! -f base.bin ]; then
  $BIN local $M $common --save base.bin > /dev/null 2> base.log
fi
ps -o args= -C tfswarm | grep " router " > $L.router
ps -o args= -C tfswarm | grep " expert " | sort > $L.experts
mkdir -p $L
cp $T/dashboard-logs/placement.txt $L/placement.txt
for f in $T/n1/logs/placement-rank*.txt $T/n2/logs/placement-rank*.txt; do
  [ -f $f ] && cp $f $L/$(basename $(dirname $(dirname $f)))-$(basename $f)
done
nodes=$2
$T/run57.sh state > $L.state
curl -s -H "Authorization: Bearer $(tr -d '\r\n' < $T/dashboard.token)" -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8097/api/stop > /dev/null
sleep 6
pids=""
while read -r line; do
  set -- $line
  shift
  # Each expert's placement file is copied, since the agent rewrites it on the next load.
  args=$(echo "$*" | sed "s#--placement [^ ]*/\(n[0-9]\)/logs/\(placement-rank[0-9]*.txt\)#--placement $T/same/$L/\1-\2#")
  # WHOLE=1 runs each expert rank on the whole file instead of its share, to tell data from placement.
  if [ -n "${WHOLE:-}" ]; then
    args=$(echo "$args" | sed "s#/n[0-9]/models/#/dmodels/#")
  fi
  $BIN $args --payload f32 > /dev/null 2> $L-$(echo "$args" | grep -o 'rank [0-9]*' | tr ' ' '-').log &
  pids="$pids $!"
done < $L.experts
sleep 20
set -- $(cat $L.router)
shift
args=$(echo "$*" | sed -e "s#--serve [^ ]*##" -e "s#--ctx [^ ]*##" -e "s#--use-file [^ ]*##" -e "s#--placement [^ ]*#--placement $T/same/$L/placement.txt#" -e "s#--gpu##")
$BIN $args $common --compare base.bin > /dev/null 2> $L.log
echo "$L: $(grep -a 'PASS\|FAIL' $L.log | tail -1)"
kill $pids 2>/dev/null
wait 2>/dev/null
echo "placement ranks: $(sed -n 2p $L/placement.txt)"
$T/run57.sh load $nodes
