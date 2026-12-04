#!/usr/bin/env bash
cd ~/lukehinojosa && . ./env.sh
B=./zig-out-t58/bin/tfswarm
PY=tools/ref-venv/bin/python3
run() { # model, label, extra args
  local M=models/$1; shift; local label=$1; shift
  echo "== $(basename $M) $label"; $B "$@" 2>&1 | grep -v "heap:\|^expert:\|^gpu:" | grep "PASS\|FAIL\|error\|prompt [0-9] (\|load:" | tail -12
}
for m in qwen2moe-a2.7b olmoe-hf; do
  G=models/$m/hf_golden.tfref
  run $m "shm cpu f32" shm models/$m --golden $G --generate 32 --max-step 2048 --payload f32
  run $m "shm gpu f32" shm models/$m --golden $G --generate 32 --max-step 2048 --payload f32 --gpu
done
for m in gpt-oss-20b-hf qwen3-30b-a3b-nvfp4; do
  M=models/$m
  echo "== $m index"; $B index $M 2>&1 | tail -2
  echo "== $m reference $(date -u +%T)"; $PY src-t58/tools/ref/ref_hf.py --model $M --out $M/hf_golden.tfref --generate 32 2>&1 | grep -v Warning | tail -12
  G=$M/hf_golden.tfref
  run $m "local cpu" local $M --golden $G --generate 32
  run $m "local gpu" local $M --golden $G --generate 32 --gpu
  run $m "shm cpu f32" shm $M --golden $G --generate 32 --max-step 2048 --payload f32
  run $m "shm gpu f32" shm $M --golden $G --generate 32 --max-step 2048 --payload f32 --gpu
done
echo ROUND2_DONE
