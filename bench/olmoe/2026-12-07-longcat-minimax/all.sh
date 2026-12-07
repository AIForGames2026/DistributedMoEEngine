#!/usr/bin/env bash
# TASK-53 on gx10-02: waits for the golden, then runs the final checks.
cd ~/lukehinojosa
until grep -q GOLDEN_EXIT bench-t53/logs/golden-lite.log
do
    sleep 10
done
bash bench-t53/final.sh
