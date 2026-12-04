#!/usr/bin/env bash
cd ~/lukehinojosa && . ./env.sh
B=$PWD/zig-out-t58/bin/tfswarm
D=$PWD/dash58
cd $D
$B dashboard --models $D/models --listen 127.0.0.1:8097 --node-port 47390 --expert-port 47491 --router-port 18097 --token-file $D/dashboard.token --node-secret-file $D/node.secret --nodes-file $D/dashboard.nodes --log-dir $D/logs > dashboard.log 2>&1 &
sleep 3
$B node --dashboard 127.0.0.1:47390 --models $D/models --secret-file $D/node.secret --name n1 --log-dir $D/nodelogs > node.log 2>&1 &
sleep 5
T=$(cat dashboard.token)
H="Authorization: Bearer $T"
curl -s -H "$H" http://127.0.0.1:8097/api/state | python3 -c "import json,sys; s=json.load(sys.stdin); print(\"models\", s[\"local\"][\"models\"]); print(\"nodes\", [(n[\"name\"], n[\"approved\"], n[\"report\"][\"models\"] if n.get(\"report\") else None) for n in s[\"nodes\"]])"
curl -s -H "$H" -H "Content-Type: application/json" -d "{\"name\":\"n1\"}" http://127.0.0.1:8097/api/nodes/approve; echo
curl -s -H "$H" -H "Content-Type: application/json" -d "{\"model\":\"olmoe-hf\",\"nodes\":[\"n1\"],\"gpu\":true,\"payload\":\"f32\",\"reuse\":false}" http://127.0.0.1:8097/api/load; echo
for i in $(seq 1 60); do curl -s http://127.0.0.1:8097/v1/models | grep -q olmoe && break; sleep 3; done
curl -s http://127.0.0.1:8097/v1/models; echo
echo DASH_READY
