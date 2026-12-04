#!/bin/bash
# Stops one t57 node agent and its expert rank. Usage: stopnode.sh NAME
pkill -f "[z]ig-out-57/bin/tfswarm node .*--name $1 "
sleep 2
pgrep -fa "[z]ig-out-57/bin/tfswarm node .*--name $1 " || echo "$1 stopped"
