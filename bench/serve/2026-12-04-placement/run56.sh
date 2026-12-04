#!/bin/bash
# TASK-56 policy benchmark on one Spark: dashboard (rank 0) and a node agent (rank 1), both capped.
set -u
source ~/lukehinojosa/env.sh
T=~/lukehinojosa/t56
BIN=~/lukehinojosa/src/engine/zig-out-56/bin/tfswarm
M=~/lukehinojosa/models/qwen3-30b-a3b
MODEL=Qwen3-30B-A3B-Q8_0.gguf
CAP=${CAP:-8192}
mkdir -p $T
cd $T
settings() {
cat > $T/settings.json <<EOF
{"role":"dashboard","dashboard":{"models":"$M","port":8095,"node_port":47395,"router_port":18095,"expert_port":47460,"gpu":true,
 "placement":{"policy":"$1","cache_slots":64,"caps":[{"node":"","vram_mb":$CAP},{"node":"spark-b","vram_mb":$CAP}]}}}
EOF
}
api() { curl -s -b $T/c.txt -H 'Content-Type: application/json' "$@"; }
state() { api http://127.0.0.1:8095/api/state; }
settings tiered
if ! pgrep -f "tfswarm dashboard --settings $T" >/dev/null; then
  setsid nohup $BIN dashboard --settings $T/settings.json > $T/dash.log 2>&1 < /dev/null &
  sleep 3
  setsid nohup $BIN node --dashboard 127.0.0.1:47395 --models $M --secret-file $T/node.secret --name spark-b --log-dir $T/node-logs ${NODE_ARGS:-} > $T/node.log 2>&1 < /dev/null &
  sleep 3
fi
curl -s -c $T/c.txt -H 'Content-Type: application/json' -d "{\"token\":\"$(tr -d '\r\n' < $T/dashboard.token)\"}" http://127.0.0.1:8095/api/login >/dev/null
api -d '{"name":"spark-b"}' http://127.0.0.1:8095/api/nodes/approve >/dev/null
sleep 4
for pol in "$@"; do
  settings $pol
  # Settings are re-read through the API so the running dashboard uses them.
  api -d "$(python3 -c "import json; print(json.dumps(json.load(open('$T/settings.json'))['dashboard']))")" http://127.0.0.1:8095/api/settings >/dev/null
  echo "== $pol"
  api -d "{\"model\":\"$MODEL\",\"nodes\":[\"spark-b\"],\"gpu\":true,\"ctx\":4096}" http://127.0.0.1:8095/api/load; echo
  sleep 5
  for i in $(seq 1 200); do s=$(state | python3 -c "import json,sys; print(json.load(sys.stdin)['run']['state'])"); [ "$s" != starting ] && break; sleep 3; done
  state | python3 -c "import json,sys; r=json.load(sys.stdin)['run']; print(r['state'], r['message']); print(json.dumps(r.get('placed')))"
  grep -h "load:\|tier\|given back\|cache:" $T/dashboard-logs/router.log $T/node-logs/rank1.log | head -12
  for p in "Explain how a hash table handles collisions, with a short example in C." "Write a short story about a lighthouse keeper who finds a message in a bottle." "List the planets of the solar system with one fact about each." "Explain how a hash table handles collisions, with a short example in C."; do
    curl -s -m 600 -H 'Content-Type: application/json' -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":64,\"temperature\":0}" http://127.0.0.1:18095/v1/chat/completions > /dev/null
  done
  grep "request" $T/dashboard-logs/router.log | tail -4
  free -m | sed -n 2p
  ps -o rss=,args= -C tfswarm | awk '{printf "%d MB %s %s\n", $1/1024, $2, $3}'
  if [ "$pol" = tiered ] && grep -q "calibration run" $T/dash.log && ! grep -q "calibration run done" $T/dash.log; then
    for i in $(seq 1 60); do grep -q "calibration run done" $T/dash.log && break; sleep 5; done
    echo "calibrated"
  fi
done
