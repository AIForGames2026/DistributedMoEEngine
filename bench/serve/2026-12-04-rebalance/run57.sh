#!/bin/bash
# TASK-57 live checks on one Spark: a dashboard (rank 0, whole OLMoE copy) and node agents
# n1 and n2, each with an empty models folder and its own peer port. Usage: run57.sh CMD [ARGS]
#   up                    start the dashboard and both agents, approve them
#   caps R0 N1 N2         placement caps for rank 0, n1 and n2, each VRAM_MB/DISK_MB
#   use FILE              copy a use-count file beside the dashboard's model
#   share                 share OLMoE from the dashboard's copy to n1 only, then wait
#   load NODES            load on the comma-separated nodes (GPU, f32 payloads), then wait
#   ask                   four greedy requests through /v1, printing each answer's start
#   plan NODES            dry run of a rebalance onto NODES
#   rb NODES              run a rebalance onto NODES while requests keep coming, then wait
#   state                 the run, share and rebalance parts of /api/state
#   disk                  each folder's share size on disk
set -u
source ~/lukehinojosa/env.sh
T=~/lukehinojosa/t57
BIN=${BIN:-~/lukehinojosa/src/engine/zig-out-57/bin/tfswarm}
MODEL=olmoe-1b-7b-0924-instruct-q8_0.gguf
U=http://127.0.0.1:8097
mkdir -p $T/dmodels $T/n1/models $T/n2/models
cd $T
api() { curl -s -H "Authorization: Bearer $(tr -d '\r\n' < $T/dashboard.token)" -H 'Content-Type: application/json' "$@"; }
part() { api $U/api/state | python3 -c "import json,sys; s=json.load(sys.stdin); print(json.dumps({k: s.get(k) for k in sys.argv[1:]}))" "$@"; }
cap() { echo "{\"node\":\"$1\",\"vram_mb\":${2%/*},\"disk_mb\":${2#*/}}"; }
settings() {
cat > $T/settings.json <<EOF
{"role":"dashboard","dashboard":{"models":"$T/dmodels","port":8097,"node_port":47397,"router_port":18097,"expert_port":47470,"gpu":true,
 "placement":{"policy":"tiered","cache_slots":64,"caps":[$(cap "" $1),$(cap n1 $2),$(cap n2 $3)${4:+,$(cap wsl $4)}]}}}
EOF
}
wait_busy() {
  # $1 is the state part to watch; it ends when that part is no longer busy.
  while true; do
    s=$(api $U/api/state | python3 -c "import json,sys; p=json.load(sys.stdin)['$1']; print('busy' if p and p['busy'] else 'idle', (p or {}).get('message',''))")
    echo "$(date +%T) $s"
    case $s in busy*) sleep 5 ;; *) break ;; esac
  done
}
wait_run() {
  for i in $(seq 1 200); do
    s=$(part run | python3 -c "import json,sys; r=json.load(sys.stdin)['run']; print(r['state'], r['message'])")
    case $s in starting*|stopping*) sleep 3 ;; *) break ;; esac
  done
  echo "$s"
}
ask() {
  for p in "Explain how a hash table handles collisions." "Write a haiku about a lighthouse." "List three planets with one fact each." "Explain how a hash table handles collisions."; do
    t0=$(date +%T.%N | cut -c1-12)
    r=$(curl -s -m 600 -H 'Content-Type: application/json' -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":32,\"temperature\":0}" $U/v1/chat/completions)
    echo "$t0 to $(date +%T.%N | cut -c1-12) $(echo "$r" | python3 $T/answer.py)"
  done
}
case $1 in
up)
  ln -f ~/lukehinojosa/models/$MODEL $T/dmodels/$MODEL
  ln -f ~/lukehinojosa/models/$MODEL.tfsum $T/dmodels/$MODEL.tfsum
  cp -n ~/lukehinojosa/t56/dashboard.token ~/lukehinojosa/t56/node.secret $T/
  [ -f $T/settings.json ] || settings 0/2500 7200/7200 7200/7200
  setsid nohup $BIN dashboard --settings $T/settings.json > $T/dash.log 2>&1 < /dev/null &
  sleep 3
  for n in 1 2; do
    setsid nohup $BIN node --dashboard 127.0.0.1:47397 --models $T/n$n/models --secret-file $T/node.secret --name n$n \
      --log-dir $T/n$n/logs --peer-port 4732$n ${NODE_ARGS:-} > $T/n$n/node.log 2>&1 < /dev/null &
  done
  sleep 4
  for n in n1 n2; do api -d "{\"name\":\"$n\"}" $U/api/nodes/approve; echo; done ;;
node)
  # Restarts one agent with extra options, e.g. node n2 --keep-disk 40000
  n=$2; shift 2
  setsid nohup $BIN node --dashboard 127.0.0.1:47397 --models $T/$n/models --secret-file $T/node.secret --name $n \
    --log-dir $T/$n/logs --peer-port 4732${n#n} "$@" > $T/$n/node.log 2>&1 < /dev/null &
  sleep 4; tail -3 $T/$n/node.log ;;
caps)
  settings $2 $3 $4 ${5:-}
  api -d "$(python3 -c "import json; print(json.dumps(json.load(open('$T/settings.json'))['dashboard']))")" $U/api/settings > /dev/null; echo "caps set: $2 $3 $4 ${5:-}" ;;
use) cp $2 $T/dmodels/$MODEL.use ;;
share)
  api -d "{\"repo\":\"allenai/OLMoE-1B-7B-0924-Instruct-GGUF\",\"file\":\"$MODEL\",\"source\":\"dashboard\",\"nodes\":[\"n1\"]}" $U/api/shares; echo
  wait_busy share ;;
load)
  nodes=$(python3 -c "import json,sys; print(json.dumps(sys.argv[1].split(',')))" $2)
  api -d "{\"model\":\"$MODEL\",\"nodes\":$nodes,\"gpu\":true,\"payload\":\"f32\",\"ctx\":4096}" $U/api/load; echo
  sleep 3; wait_run ;;
ask) ask ;;
plan)
  nodes=$(python3 -c "import json,sys; print(json.dumps(sys.argv[1].split(',')))" $2)
  api -d "{\"model\":\"$MODEL\",\"nodes\":$nodes,\"dry\":true}" $U/api/shares/rebalance; echo ;;
rb)
  nodes=$(python3 -c "import json,sys; print(json.dumps(sys.argv[1].split(',')))" $2)
  api -d "{\"model\":\"$MODEL\",\"nodes\":$nodes}" $U/api/shares/rebalance; echo
  # Requests keep coming during the move; each line is one answer, or the error it got.
  touch $T/rb.busy
  ( while [ -f $T/rb.busy ]; do ask; done > $T/rb-asks.log 2>&1 ) &
  wait_busy rebalance
  rm -f $T/rb.busy
  wait
  part rebalance run
  echo "answers during the rebalance:"; cut -d' ' -f4- $T/rb-asks.log | sort | uniq -c
  echo "slowest: $(python3 $T/slowest.py $T/rb-asks.log)" ;;
state) part run share rebalance ;;
disk)
  for d in dmodels n1/models n2/models; do
    echo "$d: $(du -B1 --apparent-size $T/$d/$MODEL 2>/dev/null | cut -f1) apparent, $(du -B1 $T/$d/$MODEL 2>/dev/null | cut -f1) on disk"
  done ;;
esac
