#!/bin/bash
# GLM-5.3-Flash on gx10-02 and gx10-03 (TASK-54): glm.sh NAME ROUTER_BUILD EXPERT_BUILD. Skips when gx10-03 is busy.
name=$1; RB=$2; XB=$3
busy=$(ssh -n admin@192.168.197.13 'nvidia-smi --query-compute-apps=pid --format=csv,noheader; awk "/MemAvailable/ && \$2 < 100000000 {print \"low\"}" /proc/meminfo')
if [ -n "$busy" ]; then echo "gx10-03 is busy ($busy): skipped"; exit 1; fi
export RANKS=2 PAIR=03 O=$RB EB=$XB STOP_AT=${STOP_AT:-23:50}
set --
. ~/lukehinojosa/bench-glm53/run.sh
out=~/lukehinojosa/bench-t54/glm-$name; mkdir -p $out
D=models/glm53-flash
[ "$SKIP512" ] || router 512 900 --tokens bench-final/synth.tokens --context 512 --generate 128 --chunk 512 --max-step 2048
[ "$ONLY512" ] || router 8k 900 --tokens $D/repo.tokens --context 8192 --generate 64 --chunk 2048 --max-step 2048
[ "$GOLDEN" ] && golden
echo GLM_DONE
