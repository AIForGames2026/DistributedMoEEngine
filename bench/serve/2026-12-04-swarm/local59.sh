#!/bin/bash
# TASK-59 checks on gx10-02 alone: a dashboard (rank 0) and agents n1, n2, each with an empty models folder.
# Usage: BIN=path [NODES="1 2 3"] [NODEARGS="--block-rungs udp"] [N2ARGS="--helper-corrupt"] local59.sh up | share SOURCE NODES | rb NODES | caps MB | stop
#   caps: 3800 MB per machine, so a two-rank share splits OLMoE about evenly.
set -u
source ~/lukehinojosa/env.sh
T=~/lukehinojosa/t59/local
BIN=${BIN:-~/lukehinojosa/src/engine59/zig-out-59/bin/tfswarm}
MODEL=olmoe-1b-7b-0924-instruct-q8_0.gguf
U=http://127.0.0.1:8096
CAP=${CAP:-3800}
NODES=${NODES:-1 2}
mkdir -p $T
cd $T
api() { curl -s -H "Authorization: Bearer $(tr -d '\r\n' < $T/dashboard.token)" -H 'Content-Type: application/json' "$@"; }
list() { python3 -c "import json,sys; print(json.dumps(sys.argv[1].split(',')))" "$1"; }
wait_part() {
  t0=$(date +%s.%N)
  while true; do
    s=$(api $U/api/state | python3 -c "import json,sys; p=json.load(sys.stdin)['$1']; print('busy' if p and p['busy'] else 'idle', (p or {}).get('message',''))")
    printf "%s +%.0fs %s\n" "$(date +%T)" "$(echo "$(date +%s.%N) - $t0" | bc)" "$s"
    case $s in busy*) sleep 2 ;; *) break ;; esac
  done
}
case $1 in
up)
  pkill -f "[t]59/local/" ; sleep 1
  rm -rf $T/dmodels $T/n[0-9] $T/dash-logs; mkdir -p $T/dmodels; for n in $NODES; do mkdir -p $T/n$n/models; done
  CAPS=$(for n in "" $(printf "n%s " $NODES); do printf ',{"node":"%s","vram_mb":%s,"disk_mb":%s}' "$n" $CAP $CAP; done | cut -c2-)
  cp -n ~/lukehinojosa/t57/dashboard.token ~/lukehinojosa/t57/node.secret $T/
  cat > $T/settings.json <<EOF
{"role":"dashboard","dashboard":{"models":"$T/dmodels","port":8096,"node_port":47396,"router_port":18096,"expert_port":47480,
 "placement":{"policy":"tiered","cache_slots":64,"caps":[$CAPS]}}}
EOF
  setsid nohup $BIN dashboard --settings $T/settings.json --token-file $T/dashboard.token --node-secret-file $T/node.secret --log-dir $T/dash-logs > $T/dash.log 2>&1 < /dev/null &
  sleep 3
  for n in $NODES; do
    setsid nohup $BIN node --dashboard 127.0.0.1:47396 --models $T/n$n/models --secret-file $T/node.secret --name n$n \
      --log-dir $T/n$n/logs --peer-port 4734$n ${NODEARGS:-} $([ $n = 2 ] && echo ${N2ARGS:-}) > $T/n$n/node.log 2>&1 < /dev/null &
  done
  sleep 4
  for n in $(printf "n%s " $NODES); do api -d "{\"name\":\"$n\"}" $U/api/nodes/approve; echo; done ;;
share)
  api -d "{\"repo\":\"allenai/OLMoE-1B-7B-0924-Instruct-GGUF\",\"file\":\"$MODEL\",\"source\":\"$2\",\"nodes\":$(list $3)}" $U/api/shares; echo
  wait_part share ;;
rb)
  api -d "{\"model\":\"$MODEL\",\"nodes\":$(list $2)}" $U/api/shares/rebalance; echo
  wait_part rebalance ;;
caps)
  # New caps for every machine, e.g. caps 2500
  python3 - "$2" <<'PY' > $T/settings.json.new
import json, sys
s = json.load(open("/home/admin/lukehinojosa/t59/local/settings.json"))
for c in s["dashboard"]["placement"]["caps"]:
    c["vram_mb"] = c["disk_mb"] = int(sys.argv[1])
print(json.dumps(s))
PY
  mv $T/settings.json.new $T/settings.json
  api -d "$(python3 -c "import json; print(json.dumps(json.load(open('$T/settings.json'))['dashboard']))")" $U/api/settings > /dev/null; echo "caps set to $2 MB" ;;
resume)
  # The dashboard and agents again after a stop, keeping every share.
  setsid nohup $BIN dashboard --settings $T/settings.json --token-file $T/dashboard.token --node-secret-file $T/node.secret --log-dir $T/dash-logs >> $T/dash.log 2>&1 < /dev/null &
  sleep 3
  for n in $NODES; do
    echo "=== resume $(date +%T) ${NODEARGS:-}" >> $T/n$n/node.log
    setsid nohup $BIN node --dashboard 127.0.0.1:47396 --models $T/n$n/models --secret-file $T/node.secret --name n$n --log-dir $T/n$n/logs --peer-port 4734$n ${NODEARGS:-} >> $T/n$n/node.log 2>&1 < /dev/null &
  done
  sleep 4; echo resumed ;;
restart)
  # The agents only, keeping their shares, e.g. NODEARGS="--block-rungs udp" local59.sh restart
  pkill -f "[t]59/local/n[0-9]/models" ; sleep 1
  for n in $NODES; do
    echo "=== restart $(date +%T) ${NODEARGS:-}" >> $T/n$n/node.log
    setsid nohup $BIN node --dashboard 127.0.0.1:47396 --models $T/n$n/models --secret-file $T/node.secret --name n$n       --log-dir $T/n$n/logs --peer-port 4734$n ${NODEARGS:-} >> $T/n$n/node.log 2>&1 < /dev/null &
  done
  sleep 4; echo restarted ;;
stop) pkill -f "[t]59/local/"; sleep 1; pgrep -fa "[t]59/local/" || echo stopped ;;
esac
