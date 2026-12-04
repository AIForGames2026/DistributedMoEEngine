#!/usr/bin/env bash
# TASK-55 three-node run: starts this machine's node agent with an empty models folder.
# gx10-02: agent.sh gx10-02 ~/lukehinojosa/q8 ~/lukehinojosa/zig-out-t55/bin/tfswarm 47390 100.122.124.37
#   (after the desktop opens ssh -R 127.0.0.1:47390:127.0.0.1:47390 gx10-02)
# WSL2:    agent.sh wsl ~/q8 ~/tfs-t55/out/bin/tfswarm 47388 127.0.0.1   (behind wsl_relay.py)
NAME=$1 DIR=$2 BIN=$3 PORT=$4 ADV=$5
[ -f ~/lukehinojosa/env.sh ] && . ~/lukehinojosa/env.sh
mkdir -p "$DIR/models" "$DIR/logs"
rm -f "$DIR"/models/*
cd "$DIR"
nohup setsid "$BIN" node --dashboard 127.0.0.1:$PORT --models "$DIR/models" --secret-file "$DIR/node.secret" \
    --name "$NAME" --log-dir "$DIR/logs" --advertise "$ADV" > node.log 2>&1 < /dev/null &
sleep 3
cat node.log
