#!/bin/bash
# Stops every process started from the t57 build.
pkill -f "[z]ig-out-57/bin/tfswarm"
sleep 2
pgrep -fa "[z]ig-out-57/bin/tfswarm" || echo stopped
