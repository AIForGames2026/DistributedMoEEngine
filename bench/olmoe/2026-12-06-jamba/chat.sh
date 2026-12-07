#!/usr/bin/env bash
# TASK-52 on gx10-02: the scripted three-turn chat through each real model's own template.
# Usage: chat.sh TFSWARM SRC OUT_DIR NAME MODEL.gguf [record_chat.py flags...]
set -u
O=$1
S=$2
R=$3
N=$4
F=$5
mkdir -p "$R"
"$O" local "$F" --gpu --serve 127.0.0.1:8094 --ctx 8192 > "$R/chat-$N.server.log" 2>&1 &
pid=$!
for _ in $(seq 600)
do
    if curl -s -o /dev/null http://127.0.0.1:8094/
    then
        break
    fi
    sleep 1
done
timeout 1500 python3 "$S/tools/ref/record_chat.py" --base http://127.0.0.1:8094 "${@:6}" > "$R/chat-$N.txt" 2>&1
echo "chat-$N exit $?"
kill -TERM $pid 2>/dev/null
wait $pid
