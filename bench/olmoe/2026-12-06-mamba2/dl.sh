#!/usr/bin/env bash
cd ~/lukehinojosa
source env.sh
export HF_HOME=$PWD/hf-home
P=tools/ref-venv/bin
G=ibm-granite/granite-4.0-h-tiny; GR=791e0d3d28c86e106c9b6e0b4cecdee0375b6124
$P/hf download $G --revision $GR --local-dir models/t50/granite4-src > t50/logs/dl-granite4.log 2>&1
echo "DL_EXIT=$?" >> t50/logs/dl-granite4.log
$P/python -I t50/verify.py $G $GR models/t50/granite4-src >> t50/logs/dl-granite4.log 2>&1
B=nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF; BR=e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246
$P/hf download $B NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf --revision $BR --local-dir models/t50/bolt > t50/logs/dl-bolt.log 2>&1
echo "DL_EXIT=$?" >> t50/logs/dl-bolt.log
$P/python -I t50/verify.py $B $BR models/t50/bolt NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf >> t50/logs/dl-bolt.log 2>&1
echo DL_ALL_DONE >> t50/logs/dl-bolt.log
