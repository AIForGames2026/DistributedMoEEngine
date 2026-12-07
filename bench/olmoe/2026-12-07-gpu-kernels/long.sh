# TASK-54 on gx10-02: 4,096 positions on the new kernels against the CPU attention of the build before.
cd ~/lukehinojosa; . env.sh; D=bench-t54/long; mkdir -p $D
while read n m; do
a="models/$m --tokens bench-final/synth.tokens --context 4096 --generate 32 --chunk 512 --gpu"
timeout 1500 zig-out-t54base/bin/tfswarm local $a --save $D/$n.bin > $D/$n-base.log 2>&1
timeout 900 zig-out-t54/bin/tfswarm local $a --compare $D/$n.bin > $D/$n.log 2>&1 < /dev/null
echo "$n: $(grep -aE "PASS|FAIL" $D/$n.log | tail -1)"
done <<X
moonlight moonlight-16b/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf
granite4h t50/granite-4.0-h-tiny-Q8_0.gguf
lite t53/lite/LongCat-Flash-Lite-Q4_K_M.gguf
gptoss gpt-oss-20b/gpt-oss-20b-MXFP4.gguf
X
echo LONG_DONE
