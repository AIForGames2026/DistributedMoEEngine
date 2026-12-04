#!/usr/bin/env bash
# Calls the desktop dashboard's API from Git Bash, timing each share or rebalance.
#   api59.sh approve NODES          approves the comma-separated nodes
#   api59.sh share SOURCE NODES     shares OLMoE Q8_0 (source hf or dashboard) onto NODES, then waits
#   api59.sh rb NODES               rebalances the share onto NODES, then waits
#   api59.sh state
T=$(tr -d '\r\n' < "$LOCALAPPDATA/Temp/dash55/dashboard.token")
U=http://127.0.0.1:8099
MODEL=olmoe-1b-7b-0924-instruct-q8_0.gguf
post() { curl -s -H "Authorization: Bearer $T" -H "Content-Type: application/json" -d "$2" $U$1; echo; }
list() { python -c "import json,sys; print(json.dumps(sys.argv[1].split(',')))" "$1"; }
wait_part() {
    t0=$(date +%s)
    while true; do
        s=$(curl -s -H "Authorization: Bearer $T" $U/api/state | python -c "import json,sys; p=json.load(sys.stdin)['$1']; print('busy' if p and p['busy'] else 'idle', (p or {}).get('message',''))")
        echo "$(date +%T) +$(( $(date +%s) - t0 ))s $s"
        case $s in busy*) sleep 5 ;; *) break ;; esac
    done
}
case $1 in
approve) for n in ${2//,/ }; do post /api/nodes/approve "{\"name\":\"$n\"}"; done ;;
share) post /api/shares "{\"repo\":\"allenai/OLMoE-1B-7B-0924-Instruct-GGUF\",\"file\":\"$MODEL\",\"source\":\"$2\",\"nodes\":$(list $3)}"; wait_part share ;;
rb) post /api/shares/rebalance "{\"model\":\"$MODEL\",\"nodes\":$(list $2)}"; wait_part rebalance ;;
state) curl -s -H "Authorization: Bearer $T" $U/api/state | python -c "import json,sys; s=json.load(sys.stdin); print(json.dumps({k: s.get(k) for k in ('share','rebalance','nodes')}, indent=1))" ;;
esac
