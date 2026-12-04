#!/bin/bash
# Logs the disk's free MB and n2's share size on disk twice a second until the file STOP exists.
# Usage: diskwatch.sh OUT STOP
while [ ! -f "$2" ]; do
  echo "$(date +%T.%N | cut -c1-11) $(df -m --output=avail ~/lukehinojosa/t57 | tail -1 | tr -d ' ') $(du -m ~/lukehinojosa/t57/n2/models/olmoe-1b-7b-0924-instruct-q8_0.gguf | cut -f1)"
  sleep 0.5
done > "$1"
