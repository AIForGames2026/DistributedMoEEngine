#!/usr/bin/env bash
# TASK-54 on gx10-02: one build's GPU results against transformers' goldens. Usage: check.sh TFSWARM OUT_DIR [model ...]
set -u
source ~/lukehinojosa/env.sh
O=$1
R=$2
W=${*:3}
W=${W:-moonlight gptoss v2lite granite4h granite31 phi35 bolt lite jamba}
M=~/lukehinojosa/models
mkdir -p "$R"
run()
{
    local name=$1
    shift
    timeout 1500 "$O" "$@" > "$R/$name.log" 2>&1
    echo "$name: exit $? $(grep -aE "PASS|FAIL|match|error|ran on the CPU" "$R/$name.log" | grep -v "^expert" | tail -n 6 | tr "\n" "|")"
}
for w in $W
do
    e=()
    case $w in
        moonlight) f=$M/moonlight-16b/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf; g=$M/moonlight-16b/moonlight_golden.tfref ;;
        gptoss) f=$M/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf; g=$M/gpt-oss-20b/gptoss_golden.tfref ;;
        v2lite) f=$M/t49/DeepSeek-V2-Lite-Chat-Q8_0.gguf; g=$M/t49/v2lite_golden.tfref ;;
        granite4h) f=$M/t50/granite-4.0-h-tiny-Q8_0.gguf; g=$M/t50/granite4_golden.tfref ;;
        granite31) f=$M/t49/granite-3.1-3b-a800m-instruct-Q8_0.gguf; g=$M/t49/granite_golden.tfref ;;
        phi35) f=$M/t49/phi35moe/Phi-3.5-MoE-instruct-Q4_K_M.gguf; g=$M/t49/phi35moe_golden.tfref ;;
        bolt) f=$M/t50/bolt/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf; g=$M/t50/bolt_golden.tfref ;;
        lite) f=$M/t53/lite/LongCat-Flash-Lite-Q4_K_M.gguf; g=$M/t53/lite_golden.tfref ;;
        jamba) f=$M/t52/jamba/ai21labs_AI21-Jamba-Mini-1.7-IQ4_XS.gguf; g=$M/t52/jamba_golden.tfref ;;
    esac
    run $w local "$f" --golden "$g" --gpu --generate 32
    if [ $w = gptoss ]
    then
        # Its experts streamed through the cache, biases included: the same bits as with all of them in memory.
        run gptoss-cache local "$f" --golden "$g" --gpu --generate 32 --cache 400
        run gptoss-cache-cpu local "$f" --golden "$g" --generate 32 --cache 400
    fi
done
echo CHECK_DONE
