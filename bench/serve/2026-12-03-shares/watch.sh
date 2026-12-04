#!/usr/bin/env bash
# Prints the share's progress until it is no longer busy.
D=~/lukehinojosa/dash55
T=$(cat $D/dashboard.token)
while true; do
  S=$(curl -s -H "Authorization: Bearer $T" http://127.0.0.1:${PORT:-8098}/api/state)
  echo "$S" | python3 -c "import json,sys; s=json.load(sys.stdin)['share']; print(s and s['message']); sys.exit(0 if s and s['busy'] else 3)" || break
  sleep ${EVERY:-20}
done
