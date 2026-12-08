cd ~/lukehinojosa/bench-t75
source ~/lukehinojosa/env.sh
until [ -f final/done ]; do sleep 10; done
M=../models/t61
export PYTHONPATH=../tools/llama.cpp/gguf-py
for n in 3e-6 1e-5; do echo "noise $n"; NOISE=$n ../tools/ref-venv5/bin/python ../src-t75/tools/ref/ref_vision.py reply shapes.reply $M/config.json shapes.png.npy 13 20 $M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf 2>/dev/null; done > noise2.log
echo NOISE_DONE >> noise2.log
