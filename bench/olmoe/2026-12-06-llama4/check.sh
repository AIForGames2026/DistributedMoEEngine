#!/usr/bin/env bash
# TASK-51 on gx10-02: the engine against transformers goldens and the tiny converter models.
# Usage: check.sh TFSWARM SRC OUT_DIR [model ...]   (models: tiny scout; all by default)
set -u
source ~/lukehinojosa/env.sh
O=$1
S=$2
R=$3
W=${*:4}
W=${W:-tiny scout}
M=~/lukehinojosa/models/t51
mkdir -p "$R"
run()
{
    local name=$1
    shift
    "$O" "$@" > "$R/$name.log" 2>&1
    echo "$name: $(grep -E "PASS|FAIL|error" "$R/$name.log" | grep -v "^expert" | tail -n 2 | tr "\n" " ")"
}
for w in $W
do
    case $w in
        tiny)
            T=$S/tests/golden
            for s in llama4_conv llama4_gpu
            do
                "$O" index $T/$s.gguf > /dev/null 2>&1
                run tiny-$s-local local $T/$s.gguf --golden $T/$s.tfref --payload f32 --generate 16
                run tiny-$s-gpu local $T/$s.gguf --golden $T/$s.tfref --gpu --generate 16
                run tiny-$s-ahead local $T/$s.gguf --golden $T/$s.tfref --gpu --generate 16 --lookahead 2 --extra 2
                run tiny-$s-shm3-gpu shm $T/$s.gguf --golden $T/$s.tfref --ranks 3 --gpu --payload f32 --generate 16
            done
            ;;
        scout)
            F=$M/scout/Llama-4-Scout-17B-16E-Instruct-Q4_K_M-00001-of-00002.gguf
            G=$M/scout_golden.tfref
            "$O" index "$F" > /dev/null 2>&1
            run scout-local-gpu local "$F" --golden "$G" --gpu --generate 32
            run scout-local-cpu local "$F" --golden "$G" --generate 32
            run scout-shm3-gpu shm "$F" --golden "$G" --ranks 3 --gpu --payload f32 --generate 32
            ;;
    esac
done
echo CHECK_DONE
