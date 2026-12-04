#!/usr/bin/env bash
# TASK-55 trial on one Spark: a dashboard (rank 0) and one agent (rank 1), each with an empty models folder,
# share a model from Hugging Face. Args: REPO FILE [SOURCE]
cd ~/lukehinojosa && . ./env.sh
B=$PWD/zig-out-t55/bin/tfswarm
D=$PWD/dash55
mkdir -p $D/models $D/nodemodels $D/logs $D/nodelogs
cp -n dash58/dashboard.token dash58/node.secret $D/ 2>/dev/null
cd $D
pkill -f "[z]ig-out-t55/bin/tfswarm" ; sleep 1
$B dashboard --models $D/models --listen 127.0.0.1:8098 --node-port 47395 --expert-port 47501 --router-port 18098 --token-file $D/dashboard.token --node-secret-file $D/node.secret --nodes-file $D/dashboard.nodes --log-dir $D/logs > dashboard.log 2>&1 &
sleep 2
$B node --dashboard 127.0.0.1:47395 --models $D/nodemodels --secret-file $D/node.secret --name n1 --log-dir $D/nodelogs > node.log 2>&1 &
sleep 4
T=$(cat dashboard.token)
H="Authorization: Bearer $T"
curl -s -H "$H" -H "Content-Type: application/json" -d '{"name":"n1"}' http://127.0.0.1:8098/api/nodes/approve; echo
curl -s -H "$H" -H "Content-Type: application/json" -d "{\"repo\":\"$1\",\"file\":\"$2\",\"source\":\"${3:-hf}\",\"nodes\":[\"n1\"]}" http://127.0.0.1:8098/api/shares; echo
