cd ~/lukehinojosa; G=models/; P=t53/lite/LongCat-Flash-Lite-Q4_K_M.gguf; V=t49/DeepSeek-V2-Lite-Chat-Q8_0.gguf; H=t50/granite-4.0-h-tiny-Q8_0.gguf; O=gpt-oss-20b/gpt-oss-20b-MXFP4.gguf; W=moonlight-16b/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf
bash bench-t54/speed.sh after $PWD/zig-out-t54/bin/tfswarm m:$W:512 m:$W:4096 g:$O:512 g:$O:4096 h:$H:512 h:$H:4096 v:$V:512 v:$V:4096 l:$P:512 l:$P:4096 b:t50/bolt/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf:512 j:t52/jamba/ai21labs_AI21-Jamba-Mini-1.7-IQ4_XS.gguf:512
echo AFTER_DONE
