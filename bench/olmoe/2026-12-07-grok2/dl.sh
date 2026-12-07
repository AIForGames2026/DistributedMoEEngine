#!/usr/bin/env bash
# TASK-60 on gx10-02: Grok-2's UD-IQ1_S GGUF, xAI's tokenizer and the Hugging Face copy of it, by pinned revision.
set -u
D=~/lukehinojosa/models/t60
mkdir -p $D/grok2 $D/xai $D/tok
get()
{
    curl -sfL -C - --retry 20 --retry-all-errors --retry-delay 5 -o "$2" "https://huggingface.co/$1" || echo "failed $1"
}
for f in config.json tokenizer.tok.json LICENSE README.md
do
    get xai-org/grok-2/resolve/daf4395a80ad177386cfe39641b64fc12b1d70ed/$f $D/xai/$f
done
for f in chat_template.jinja special_tokens_map.json tokenizer.json tokenizer_config.json
do
    get alvarobartt/grok-2-tokenizer/resolve/3616abf9e105e26f992891af8853ba36238bd450/$f $D/tok/$f
done
cd $D/grok2
for i in 1 2
do
    get unsloth/grok-2-GGUF/resolve/7b560aeb31bbd8ff7a026f3cfd981c0364024cbf/UD-IQ1_S/grok-2-UD-IQ1_S-0000$i-of-00002.gguf grok-2-UD-IQ1_S-0000$i-of-00002.gguf
done
sha256sum -c <<X
6f7b7ff1d9d79e3cfcc95c4ddb24d54540245026c69b7a3558912525200a4df7  grok-2-UD-IQ1_S-00001-of-00002.gguf
abf15e09acd519830d571c2e0b21c8a786dbb861e38b58648ba8b7b4ebc17576  grok-2-UD-IQ1_S-00002-of-00002.gguf
X
echo "DL_DONE $(date +%T)"
