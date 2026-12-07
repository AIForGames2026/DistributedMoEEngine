#!/usr/bin/env bash
# TASK-52 on gx10-02: Jamba Mini 1.7 (bartowski IQ4_XS), checked by hash, and FlagRelease's ungated copy of Jamba 1.5 Mini's small files.
cd ~/lukehinojosa
source env.sh
export HF_HOME=$PWD/hf-home
P=tools/ref-venv/bin
S=FlagRelease/AI21-Jamba-1.5-Mini-nvidia-FlagOS
SR=$($P/python -I -c "from huggingface_hub import HfApi; print(HfApi().model_info(\"$S\").sha)")
echo "revision $SR" > t52/logs/dl-src.log
$P/hf download $S config.json generation_config.json tokenizer.json tokenizer.model tokenizer_config.json special_tokens_map.json --revision $SR --local-dir models/t52/jamba-src >> t52/logs/dl-src.log 2>&1
echo "DL_EXIT=$?" >> t52/logs/dl-src.log
$P/python -I t52/verify.py $S $SR models/t52/jamba-src tokenizer.model >> t52/logs/dl-src.log 2>&1
G=bartowski/ai21labs_AI21-Jamba-Mini-1.7-GGUF
GR=$($P/python -I -c "from huggingface_hub import HfApi; print(HfApi().model_info(\"$G\").sha)")
F=ai21labs_AI21-Jamba-Mini-1.7-IQ4_XS.gguf
echo "revision $GR" > t52/logs/dl-jamba.log
$P/hf download $G $F --revision $GR --local-dir models/t52/jamba >> t52/logs/dl-jamba.log 2>&1
echo "DL_EXIT=$?" >> t52/logs/dl-jamba.log
$P/python -I t52/verify.py $G $GR models/t52/jamba $F >> t52/logs/dl-jamba.log 2>&1
echo DL_ALL_DONE >> t52/logs/dl-jamba.log
