#!/usr/bin/env bash
# TASK-59 runs: starts one node agent with an empty models folder.
# Usage: [DASH=host] agent59.sh NAME DIR BIN DASH_PORT ADVERTISE PEER_PORT   (DASH defaults to 127.0.0.1)
# gx10-02: agent59.sh n1 ~/lukehinojosa/t59/n1 ~/lukehinojosa/src/engine/zig-out-57/bin/tfswarm 47390 100.122.124.37 47320
#   (after the desktop opens ssh -R 127.0.0.1:47390:127.0.0.1:47390 gx10-02)
# WSL2:    agent59.sh wsl ~/t59/wsl ~/tfs-scratch/out59/bin/tfswarm 47388 127.0.0.1 47322   (behind wsl_relay.py)
NAME=$1 DIR=$2 BIN=$3 PORT=$4 ADV=$5 PEER=$6
[ -f ~/lukehinojosa/env.sh ] && . ~/lukehinojosa/env.sh
mkdir -p "$DIR/models" "$DIR/logs"
rm -f "$DIR"/models/*
cd "$DIR"
nohup setsid "$BIN" node --dashboard ${DASH:-127.0.0.1}:$PORT --models "$DIR/models" --secret-file "$DIR/../node.secret" \
    --name "$NAME" --log-dir "$DIR/logs" --advertise "$ADV" --peer-port "$PEER" > node.log 2>&1 < /dev/null &
sleep 3
cat node.log
