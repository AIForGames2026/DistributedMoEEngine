#!/bin/bash
# TASK-54: GPU speeds of one build: speed.sh OUT_DIR BUILD NAME:MODEL:CONTEXT...
cd ~/lukehinojosa; . env.sh
L=bench-t54/$1; B=$2; mkdir -p $L; shift 2
for s in "$@"; do
IFS=: read n m c <<< "$s"
timeout 1500 $B local models/$m --tokens bench-final/synth.tokens --generate 128 --chunk 512 --context $c --gpu > $L/$n-$c.log 2>&1; echo "$n $c exit $? $(grep -o 'time to first.*' $L/$n-$c.log)"; grep -E "time:|rror|warn" $L/$n-$c.log
done
