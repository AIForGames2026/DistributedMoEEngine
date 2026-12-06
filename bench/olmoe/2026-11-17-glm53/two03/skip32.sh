#!/bin/bash
# Stops run.sh once 128k is done and it moves on to long32, then removes what 32k started.
out=~/lukehinojosa/bench-glm53/two03/run-long.out
until grep -q "== long32" "$out"
do
    if ! pgrep -f "[r]un.sh long128 long32" > /dev/null
    then
        echo "run.sh ended before long32"
        exit 0
    fi
    sleep 2
done
pkill -f "[r]un.sh long128 long32"
sleep 1
pkill -f "[r]dma-router .*--context 32640"
ssh -n admin@192.168.197.13 'kill $(cat /tmp/lh_g32.pid) 2>/dev/null; sleep 2; kill -9 $(cat /tmp/lh_g32.pid) 2>/dev/null; rm -f /tmp/lh_g32.pid /tmp/lh_g32_32k.log; pgrep -af "[o]lmoe-g32p" || echo "gx10-03 clear"'
pgrep -af "[o]lmoe rdma" || echo "gx10-02 clear"
echo "long32 skipped $(date +%T)" | tee -a "$out"
echo G32_DONE >> "$out"
