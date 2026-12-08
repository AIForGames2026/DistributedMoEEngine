cd ~/lukehinojosa/bench-t75
source ~/lukehinojosa/env.sh
M=../models/t61
bash serve.sh >/dev/null
cat > getreply.py <<'P'
import base64,json,urllib.request,sys
f,q,out=sys.argv[1:]
u="data:image/png;base64,"+base64.b64encode(open(f,"rb").read()).decode()
b={"temperature":0,"max_tokens":64,"return_tokens":True,"chat_template_kwargs":{"enable_thinking":False},"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":u}},{"type":"text","text":q}]}]}
d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600))
json.dump(d,open(out,"w")); print(d["choices"][0]["message"]["content"])
P
python3 getreply.py shapes.png "What is in this image?" shapes.reply
python3 getreply.py photo.png "Describe this photo." photo.reply
pkill -x tfswarm
export PYTHONPATH=../tools/llama.cpp/gguf-py
P=../tools/ref-venv5/bin/python
G="$M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf $M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
for x in "shapes.png 13 20" "photo.png 18 28"
do
    set -- $x
    ../zig-out-t75/bin/tfswarm vision $M/mmproj-BF16.gguf --tokens $1 --save $1.emb --gpu > /dev/null 2>&1
    $P ../src-t75/tools/ref/ref_vision.py check $M/mmproj-BF16.gguf $M/config.json $1.npz $1.emb $1.npy
    $P ../src-t75/tools/ref/ref_vision.py reply ${1%.png}.reply $M/config.json $1.npy $2 $3 $G
done
echo REPLY_DONE
