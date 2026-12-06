#!/usr/bin/env bash
# TASK-48 on gx10-02: each real model's golden from transformers, then the engine's checks against it,
# one model at a time. GLM-4.5-Air is deleted after its checks to make room for Qwen3-Next.
set -u
B=~/lukehinojosa/bench-t48
S=~/lukehinojosa/src-t48
O=~/lukehinojosa/zig-out-t48/bin/tfswarm
M=~/lukehinojosa/models/t48
P4=~/lukehinojosa/tools/ref-venv/bin/python
P5=~/lukehinojosa/tools/ref-venv5/bin/python
export PYTHONPATH=~/lukehinojosa/tools/llama.cpp/gguf-py
log()
{
    echo "$(date +%T) $*"
}
cd "$S"
E=$M/ernie45-21b
"$P5" tools/ref/ref_hf.py --gguf $E/ERNIE-4.5-21B-A3B-PT-Q8_0.gguf --config $E --tokenizer $E/tokenizer.json --generate 32 --out $E/ernie45_golden.tfref > $B/logs/golden-ernie.log 2>&1
log "ernie golden exit $?"
bash $B/check.sh $O $S $B/logs ernie
L=$M/ling-mini-2
BAILING_CODE=$L "$P4" tools/ref/ref_hf.py --gguf $L/Ling-mini-2.0-Q8_0.gguf --config $L --tokenizer $L/tokenizer.json --generate 32 --out $L/ling2_golden.tfref > $B/logs/golden-ling.log 2>&1
log "ling golden exit $?"
bash $B/check.sh $O $S $B/logs ling
G=$M/glm45-air
"$P4" tools/ref/ref_hf.py --gguf $G/GLM-4.5-Air-Q4_K_M-0000{1,2}-of-00002.gguf --config $G/hf --tokenizer $G/hf/tokenizer.json --generate 32 --out $G/glm45air_golden.tfref > $B/logs/golden-glm.log 2>&1
log "glm golden exit $?"
bash $B/check.sh $O $S $B/logs glm
rm -f $G/*.gguf $G/*.gguf.tfsum
log "glm gguf deleted"
python3 -I $B/fetch48spark.py qwen3-next-80b > $B/fetch-qwen.log 2>&1
log "qwen fetch exit $? $(grep -c 'sha256 ok' $B/fetch-qwen.log) ok, $(grep -c MISMATCH $B/fetch-qwen.log) mismatched"
Q=$M/qwen3-next-80b
$O index $Q/Qwen3-Next-80B-A3B-Instruct-Q8_0-00001-of-00003.gguf > /dev/null 2>&1
bash $B/check.sh $O $S $B/logs qwen
bash $B/chat.sh $O $S $B/logs qwen $Q/Qwen3-Next-80B-A3B-Instruct-Q8_0-00001-of-00003.gguf --max-tokens 200
log REAL_DONE
