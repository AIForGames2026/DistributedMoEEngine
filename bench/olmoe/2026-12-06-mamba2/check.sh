#!/usr/bin/env bash
# TASK-50 on gx10-02: the engine against transformers' goldens and the tiny converter models.
# Usage: check.sh TFSWARM SRC OUT_DIR [model ...]   (models: tiny granite bolt; all by default)
set -u
source ~/lukehinojosa/env.sh
O=$1
S=$2
R=$3
W=${*:4}
W=${W:-tiny granite bolt}
M=~/lukehinojosa/models/t50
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
    run $name-shm3-gpu shm "$file" --golden "$ref" --ranks 3 --gpu --payload f32 --generate 32
}
for w in $W
do
    case $w in
        tiny)
            for s in nemotron_h_moe nemotron_h_puzzle granitemoehybrid
            do
                T=$S/tests/golden
                "$O" index $T/${s}_conv.gguf > /dev/null 2>&1
                run tiny-$s-local local $T/${s}_conv.gguf --golden $T/${s}_conv.tfref --payload f32 --generate 16
                run tiny-$s-gpu local $T/${s}_conv.gguf --golden $T/${s}_conv.tfref --gpu --generate 16
                run tiny-$s-shm3-gpu shm $T/${s}_conv.gguf --golden $T/${s}_conv.tfref --ranks 3 --gpu --payload f32 --generate 16
            done
            ;;
        granite) golden granite $M/granite-4.0-h-tiny-Q8_0.gguf $M/granite4_golden.tfref ;;
        bolt) golden bolt $M/bolt/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf $M/bolt_golden.tfref ;;
    esac
done
echo CHECK_DONE
