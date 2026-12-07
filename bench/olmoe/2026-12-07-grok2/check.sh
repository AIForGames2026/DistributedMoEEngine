#!/usr/bin/env bash
# TASK-60 on gx10-02: the engine against Grok-2's goldens (tools/ref/ref_grok2.py).
# Usage: check.sh TFSWARM SRC OUT_DIR [tiny] [real] [long]
set -u
source ~/lukehinojosa/env.sh
O=$1
S=$2
R=$3
M=~/lukehinojosa/models/t60
F=$M/grok2/grok-2-UD-IQ1_S-00001-of-00002.gguf
mkdir -p "$R"
run()
{
    local name=$1
    shift
    "$O" "$@" > "$R/$name.log" 2>&1
    echo "$name: exit $?, $(grep -E "PASS|FAIL|error" "$R/$name.log" | grep -v "^expert" | tail -n 2 | tr "\n" " ")"
}
for w in "${@:4}"
do
    case $w in
        tiny)
            T=$S/tests/golden
            s=grok-2_conv
            "$O" index $T/$s.gguf > /dev/null 2>&1
            run tiny-local local $T/$s.gguf --golden $T/$s.tfref --payload f32 --generate 16
            run tiny-gpu local $T/$s.gguf --golden $T/$s.tfref --gpu --generate 16
            run tiny-ahead local $T/$s.gguf --golden $T/$s.tfref --gpu --generate 16 --lookahead 2 --extra 2
            run tiny-shm3-gpu shm $T/$s.gguf --golden $T/$s.tfref --ranks 3 --gpu --payload f32 --generate 16
            ;;
        real)
            run real-local-gpu local "$F" --golden $M/grok2_golden.tfref --gpu --generate 32
            run real-shm3-gpu shm "$F" --golden $M/grok2_golden.tfref --ranks 3 --gpu --payload f32 --generate 32
            run real-local-cpu local "$F" --golden $M/grok2_golden.tfref --generate 32
            ;;
        long)
            run long-gpu local "$F" --golden $M/grok2_golden_long.tfref --gpu --generate 32
            ;;
    esac
done
echo CHECK_DONE
