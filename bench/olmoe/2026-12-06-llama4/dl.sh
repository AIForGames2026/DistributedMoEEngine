#!/usr/bin/env bash
# TASK-51 on gx10-02: Llama 4 Scout (ggml-org Q4_K_M) and the small files of unsloth's mirror, each checked by hash.
cd ~/lukehinojosa
source env.sh
export HF_HOME=$PWD/hf-home
P=tools/ref-venv/bin
S=unsloth/Llama-4-Scout-17B-16E-Instruct; SR=afd8e498c87bda51c7ea8ec68ea2f7c066e6340b
$P/hf download $S config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja LICENSE --revision $SR --local-dir models/t51/scout-src > t51/logs/dl-src.log 2>&1
echo "DL_EXIT=$?" >> t51/logs/dl-src.log
$P/python -I t51/verify.py $S $SR models/t51/scout-src tokenizer.json >> t51/logs/dl-src.log 2>&1
G=ggml-org/Llama-4-Scout-17B-16E-Instruct-GGUF; GR=42675345
GR=$($P/python -I -c "from huggingface_hub import HfApi; print(HfApi().model_info(\"$G\").sha)")
echo "revision $GR" > t51/logs/dl-scout.log
$P/hf download $G Llama-4-Scout-17B-16E-Instruct-Q4_K_M-00001-of-00002.gguf Llama-4-Scout-17B-16E-Instruct-Q4_K_M-00002-of-00002.gguf --revision $GR --local-dir models/t51/scout >> t51/logs/dl-scout.log 2>&1
echo "DL_EXIT=$?" >> t51/logs/dl-scout.log
$P/python -I t51/verify.py $G $GR models/t51/scout Llama-4-Scout-17B-16E-Instruct-Q4_K_M-00001-of-00002.gguf Llama-4-Scout-17B-16E-Instruct-Q4_K_M-00002-of-00002.gguf >> t51/logs/dl-scout.log 2>&1
echo DL_ALL_DONE >> t51/logs/dl-scout.log
