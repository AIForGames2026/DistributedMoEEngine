#!/usr/bin/env bash
# TASK-53 on gx10-02: LongCat-Flash-Lite Q4_K_M (InquiringMinds-AI, made by the fork's converter) and Meituan's small files at the pinned commit, checked by hash.
cd ~/lukehinojosa
source env.sh
export HF_HOME=$PWD/hf-home
P=tools/ref-venv/bin
S=meituan-longcat/LongCat-Flash-Lite
SR=b62b68827ead0b7fef3ba98b57f18484acaaec06
echo "revision $SR" > t53/logs/dl-src.log
$P/hf download $S config.json configuration_longcat_ngram.py modeling_longcat_ngram.py generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json LICENSE model_hashes.txt --revision $SR --local-dir models/t53/lite-src >> t53/logs/dl-src.log 2>&1
echo "DL_EXIT=$?" >> t53/logs/dl-src.log
sha256sum models/t53/lite-src/* >> t53/logs/dl-src.log
G=InquiringMinds-AI/LongCat-Flash-Lite-GGUF
GR=43130dbea82a0daf7bac400e0084f1d780d2cd67
F=LongCat-Flash-Lite-Q4_K_M.gguf
echo "revision $GR" > t53/logs/dl-lite.log
$P/hf download $G $F --revision $GR --local-dir models/t53/lite >> t53/logs/dl-lite.log 2>&1
echo "DL_EXIT=$?" >> t53/logs/dl-lite.log
$P/python -I t53/verify.py $G $GR models/t53/lite $F >> t53/logs/dl-lite.log 2>&1
echo DL_ALL_DONE >> t53/logs/dl-lite.log
