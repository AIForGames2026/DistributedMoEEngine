# TASK-54 on gx10-02: the new kernels against themselves, bit for bit.
source ~/lukehinojosa/env.sh
L=~/lukehinojosa; O=$L/zig-out-t54/bin/tfswarm; M=$L/models; D=$L/bench-t54/self; B=$L/bench-t48; mkdir -p $D
say() { echo "$1: $(grep -aE "PASS|FAIL|error" $D/$1.log | tail -1)"; }
one()
{
    local n=$1 f=$2; shift 2
    local a=("$@")
    $O local $f "${a[@]}" --gpu --save $D/$n.bin > $D/$n-save.log 2>&1
    $O local $f "${a[@]}" --gpu --compare $D/$n.bin > $D/$n-rerun.log 2>&1; say $n-rerun
    $O local $f "${a[@]}" --gpu --lookahead 2 --extra 2 --compare $D/$n.bin > $D/$n-ahead.log 2>&1; say $n-ahead
    $O shm $f "${a[@]}" --ranks 3 --gpu --payload f32 --compare $D/$n.bin > $D/$n-shm3.log 2>&1; say $n-shm3
    [ $n = gptoss ] && { $O local $f "${a[@]}" --gpu --cache 400 --compare $D/$n.bin > $D/$n-cache.log 2>&1; say $n-cache; }
}
for s in olmoe qwen3 qwen35 glm53 mixtral deepseek gptoss; do one tiny-$s $B/tiny/${s}_tiny.gguf --context 40 --tokens $B/tiny.tokens --generate 16 --chunk 16; done
R="--context 256 --tokens $B/real.tokens --generate 24 --chunk 64"
one moonlight $M/moonlight-16b/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf $R
one gptoss $M/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf $R
one granite4h $M/t50/granite-4.0-h-tiny-Q8_0.gguf $R
one lite $M/t53/lite/LongCat-Flash-Lite-Q4_K_M.gguf $R
echo SELF_DONE
