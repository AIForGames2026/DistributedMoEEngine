#!/usr/bin/env bash
# TASK-61 on gx10-02, after golden.sh: Qwen4 against its reference, speeds, chat, tests, and the bit-for-bit comparison.
source ~/lukehinojosa/env.sh
B=~/lukehinojosa/bench-t61
S=~/lukehinojosa/src-t61
O=~/lukehinojosa/zig-out-t61/bin/tfswarm
M=~/lukehinojosa/models/t61
F=$M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
G=$M/qwen4_golden.tfref
L=$B/logs
mkdir -p $L
run()
{
    local name=$1
    shift
    "$O" "$@" > "$L/$name.log" 2>&1
    echo "$name: exit $?, $(grep -E "PASS|FAIL|error" "$L/$name.log" | tail -n 2 | tr "\n" " ")"
}
run golden-gpu local "$F" --golden "$G" --gpu --generate 32 --max-step 4096
run golden-shm3 shm "$F" --golden "$G" --ranks 3 --gpu --payload f32 --generate 32 --max-step 4096
run golden-cpu local "$F" --golden "$G" --generate 32 --max-step 4096
for c in 512 4096 32768
do
    run speed-$c local "$F" --tokens ~/lukehinojosa/models/qwen38-flash-next/repo.tokens --generate 128 --chunk 512 --context $c --gpu
    grep -E "time to first|tokens/s" "$L/speed-$c.log" | tail -n 3
done
for mode in off low
do
    "$O" local "$F" --gpu --serve 127.0.0.1:8094 --ctx 8192 > "$L/chat-$mode.server.log" 2>&1 &
    pid=$!
    for _ in $(seq 300)
    do
        if curl -s -o /dev/null http://127.0.0.1:8094/
        then
            break
        fi
        sleep 1
    done
    args="--max-tokens 200"
    if [ $mode = low ]
    then
        args="--max-tokens 600 --thinking --effort low"
    fi
    timeout 900 python3 "$S/tools/ref/record_chat.py" --base http://127.0.0.1:8094 $args > "$L/chat-$mode.txt" 2>&1
    echo "chat-$mode: exit $?"
    kill -TERM $pid
    wait $pid
done
cd $S
zig build test --summary all > $L/test.log 2>&1
echo "test: exit $?"
zig build parts-gpu -Dgpu=true > $L/parts-gpu.log 2>&1
echo "parts-gpu: exit $?"
export B=$HOME/lukehinojosa/bench-t60/same
bash ~/lukehinojosa/bench-t48/record.sh $O compare $HOME/lukehinojosa/bench-t61/compare tiny olmoe qwen3 qwen36 mixtral moonlight gptoss > $L/record-compare.log 2>&1
echo "record: exit $?"
echo RUN_DONE
