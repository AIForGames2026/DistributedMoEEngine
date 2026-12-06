#!/usr/bin/env bash
# TASK-48 on gx10-02: the engine against transformers' goldens and the tiny converter models.
# Usage: check.sh TFSWARM SRC OUT_DIR [model ...]   (models: tiny ernie ling glm qwen; all by default)
set -u
O=$1
S=$2
R=$3
W=${*:4}
W=${W:-tiny ernie ling glm qwen}
M=~/lukehinojosa/models/t48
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
    run $name-local-gpu local "$file" --golden "$ref" --gpu --generate 32
    run $name-local-cpu local "$file" --golden "$ref" --generate 32
    # The split sends f32 activations, so it is held to the same bar as one process.
    run $name-shm3-gpu shm "$file" --golden "$ref" --ranks 3 --gpu --payload f32 --generate 32
}
for w in $W
do
    case $w in
        tiny)
            for s in qwen3_next minimax_m2 hunyuan_v1_moe dots1 bailing_moe_v2 ernie4_5_moe mistral4 glm4_moe glm4_moe_47
            do
                T=$S/tests/golden
                run tiny-$s-local local $T/${s}_conv.gguf --golden $T/${s}_conv.tfref --payload f32 --generate 16
                run tiny-$s-shm3-gpu shm $T/${s}_conv.gguf --golden $T/${s}_conv.tfref --ranks 3 --gpu --payload f32 --generate 16
            done
            ;;
        ernie) golden ernie $M/ernie45-21b/ERNIE-4.5-21B-A3B-PT-Q8_0.gguf $M/ernie45-21b/ernie45_golden.tfref ;;
        ling) golden ling $M/ling-mini-2/Ling-mini-2.0-Q8_0.gguf $M/ling-mini-2/ling2_golden.tfref ;;
        glm) golden glm $M/glm45-air/GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf $M/glm45-air/glm45air_golden.tfref ;;
        qwen) golden qwen $M/qwen3-next-80b/Qwen3-Next-80B-A3B-Instruct-Q8_0-00001-of-00003.gguf $M/qwen3-next-80b/qwen3next_golden.tfref ;;
    esac
done
echo CHECK_DONE
