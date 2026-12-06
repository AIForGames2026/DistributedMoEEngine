#!/usr/bin/env bash
# TASK-49 on gx10-02: the engine against transformers' goldens and the tiny converter models.
# Usage: check.sh TFSWARM SRC OUT_DIR [model ...]   (models: tiny granite v2lite phi; all by default)
set -u
source ~/lukehinojosa/env.sh
O=$1
S=$2
R=$3
W=${*:4}
W=${W:-tiny granite v2lite phi}
M=~/lukehinojosa/models/t49
mkdir -p "$R"
run()
{
    local name=$1
    shift
    "$O" "$@" > "$R/$name.log" 2>&1
    echo "$name: $(grep -E "PASS|FAIL|error" "$R/$name.log" | grep -v "^expert" | tail -n 2 | tr '\n' ' ')"
}
golden()
{
    local name=$1 file=$2 ref=$3
    "$O" index "$file" > /dev/null 2>&1
    run $name-local-gpu local "$file" --golden "$ref" --gpu --generate 32
    run $name-local-cpu local "$file" --golden "$ref" --generate 32
    # The split sends f32 activations, so it is held to the same bar as one process.
    run $name-shm3-gpu shm "$file" --golden "$ref" --ranks 3 --gpu --payload f32 --generate 32
}
for w in $W
do
    case $w in
        tiny)
            for s in granitemoe dbrx phimoe grok-1 arctic deepseek_v2 deepseek_v32
            do
                T=$S/tests/golden
                "$O" index $T/${s}_conv.gguf > /dev/null 2>&1
                run tiny-$s-local local $T/${s}_conv.gguf --golden $T/${s}_conv.tfref --payload f32 --generate 16
                run tiny-$s-shm3-gpu shm $T/${s}_conv.gguf --golden $T/${s}_conv.tfref --ranks 3 --gpu --payload f32 --generate 16
            done
            ;;
        granite) golden granite $M/granite-3.1-3b-a800m-instruct-Q8_0.gguf $M/granite_golden.tfref ;;
        v2lite) golden v2lite $M/DeepSeek-V2-Lite-Chat-Q8_0.gguf $M/v2lite_golden.tfref ;;
        phi) golden phi $M/phi35moe/Phi-3.5-MoE-instruct-Q4_K_M.gguf $M/phi35moe_golden.tfref ;;
    esac
done
echo CHECK_DONE
