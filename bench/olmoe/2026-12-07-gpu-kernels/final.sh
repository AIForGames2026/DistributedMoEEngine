#!/usr/bin/env bash
# TASK-54 on gx10-02: the final build's checks and speeds, one after another.
source ~/lukehinojosa/env.sh
L=~/lukehinojosa; B=$L/bench-t54; F=$B/final; O=$L/zig-out-t54/bin/tfswarm; OB=$L/zig-out-t54base/bin/tfswarm; M=$L/models
mkdir -p $F
cd $B && sed -e 's#bench-t54/self#bench-t54/final/self#' self.sh > self2.sh
cd $L/src-t54
export TF_PARTS_REPORT=1
{ zig build test --summary all > $F/test.log 2>&1; echo "TEST_EXIT=$?" >> $F/test.log; }
{ zig build parts-gpu -Dgpu=true > $F/parts-gpu.log 2>&1; echo "PARTS_EXIT=$?" >> $F/parts-gpu.log; }
bash $B/check.sh $O $F/gold > $F/check.txt 2>&1
bash $B/self2.sh > $F/self.txt 2>&1
cd $L/bench-t48
B=$L/bench-t48 bash record.sh $O compare $F/compare tiny olmoe qwen3 qwen36 mixtral moonlight gptoss > $F/record-compare.log 2>&1
cd $L
sed "s#speed.sh after #speed.sh final/speed #" $B/after.sh > $B/after2.sh
bash $B/after2.sh > $F/speed.txt 2>&1
echo STAGE1_DONE >> $F/progress
cd $L/src-t54
bash $L/bench-t52/check.sh $OB $L/src-t54 $F/redo52 jamba > $F/redo52.txt 2>&1
bash $L/bench-t53/check.sh $OB $L/src-t54 $F/redo53 lite > $F/redo53.txt 2>&1
bash $L/bench-t52/chat.sh $OB $L/src-t54 $F/redo52 jamba $M/t52/jamba/ai21labs_AI21-Jamba-Mini-1.7-IQ4_XS.gguf --max-tokens 200 >> $F/redo52.txt 2>&1
bash $L/bench-t53/chat.sh $OB $L/src-t54 $F/redo53 lite $M/t53/lite/LongCat-Flash-Lite-Q4_K_M.gguf --max-tokens 200 >> $F/redo53.txt 2>&1
cd $L
GOLDEN=1 bash $B/glm.sh final $O bin/tfswarm-t54 > $F/glm.txt 2>&1
echo FINAL_DONE >> $F/progress
