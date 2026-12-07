#!/bin/bash
cd ~/lukehinojosa; . env.sh
B=$HOME/lukehinojosa/zig-out-t54base/bin/tfswarm
L=bench-t54/base
run() { n=$1; m=$2; c=$3; g=$4; timeout 1500 $B local models/$m --tokens bench-final/synth.tokens --generate $g --chunk 512 --context $c --gpu > $L/$n-$c.log 2>&1; echo "$n $c exit $? $(grep -o 'time to first.*' $L/$n-$c.log)"; }
run gptoss gpt-oss-20b/gpt-oss-20b-MXFP4.gguf 4096 128
run v2lite t49/DeepSeek-V2-Lite-Chat-Q8_0.gguf 512 128
run v2lite t49/DeepSeek-V2-Lite-Chat-Q8_0.gguf 4096 128
run granite4h t50/granite-4.0-h-tiny-Q8_0.gguf 512 128
run granite4h t50/granite-4.0-h-tiny-Q8_0.gguf 4096 128
run bolt t50/bolt/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf 512 128
run lite t53/lite/LongCat-Flash-Lite-Q4_K_M.gguf 512 128
run lite t53/lite/LongCat-Flash-Lite-Q4_K_M.gguf 4096 128
run jamba t52/jamba/ai21labs_AI21-Jamba-Mini-1.7-IQ4_XS.gguf 512 128
bash bench-t54/glm.sh base $B bin/tfswarm-t54base
echo BASE_DONE
