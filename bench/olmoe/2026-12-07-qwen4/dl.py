import hashlib, os
from huggingface_hub import hf_hub_download, HfApi
out = os.path.expanduser("~/lukehinojosa/models/t61")
api = HfApi()
jobs = [("Qwen/Qwen4-35B-A3B", f, "849378c8db0d4537b7c6731738147378729d8920") for f in ["config.json", "generation_config.json", "encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model", "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/chat_template.jinja"]]
jobs += [("unsloth/Qwen4-35B-A3B-GGUF", f"UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{i}-of-00002.gguf", "85a51187d937d87d799be9a10fa30732ee31432c") for i in (1, 2)]
for repo, name, rev in jobs:
    info = api.get_paths_info(repo, [name], expand=True, revision=rev)[0]
    path = hf_hub_download(repo, name, local_dir=out, revision=rev)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    want = info.lfs.sha256 if info.lfs else None
    print(name, info.size, h.hexdigest(), "-" if want is None else "OK" if h.hexdigest() == want else "MISMATCH", flush=True)
print("DONE", flush=True)
