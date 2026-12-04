#!/usr/bin/env bash
cd ~/lukehinojosa && . ./env.sh
while ! grep -q ROUND4_DONE bench-t58/round4.log; do sleep 30; done
B=./zig-out-t58/bin/tfswarm
run() { # model, label, extra args
  local M=models/$1; shift; local label=$1; shift
  echo "== $(basename $M) $label $(date -u +%T)"; $B "$@" 2>&1 | grep -v "heap:\|^expert:\|^gpu:" | grep "PASS\|FAIL\|error\|prompt [0-9] (\|load:\|same as" | tail -16
}
$B --version 2>&1 | head -1
for m in qwen2moe-a2.7b olmoe-hf gpt-oss-20b-hf qwen3-30b-a3b-fp8 qwen3-30b-a3b-nvfp4 moonlight-16b-hf; do
  M=models/$m; G=$M/hf_golden.tfref
  run $m "local cpu" local $M --golden $G --generate 32
  run $m "local gpu" local $M --golden $G --generate 32 --gpu
  run $m "shm cpu f32" shm $M --golden $G --generate 32 --max-step 2048 --payload f32
  run $m "shm gpu f32" shm $M --golden $G --generate 32 --max-step 2048 --payload f32 --gpu
done
echo "== gpu-formats"; $B gpu-formats 2>&1 | tail -40
echo FINAL_DONE
