"""Checks `tfswarm vision` against transformers (TASK-75), on the mmproj GGUF's own weights.

  prepare IMAGE OUT.npz                     (needs Pillow) resizes the image and cuts its patches
  check MMPROJ CONFIG IN.npz EMBEDS [OUT]   (needs torch, transformers, gguf) runs the reference on
                                            them and compares the embeddings `tfswarm vision --save` wrote
  reply REPLY.json CONFIG EMBEDS.npy ROWS COLS GGUF...
                                            runs the whole model on a reply's prompt and completion ids
                                            (`return_tokens`), with the reference's embeddings for its one
                                            image, and says which tokens it would have picked too;
                                            NOISE=1e-6 in the environment adds that much to the embeddings,
                                            to see how far rounding alone moves it
"""
import json
import math
import sys

import numpy as np

PATCH, MERGE, MIN_PIXELS, MAX_PIXELS = 16, 2, 65536, 1 << 20


def smart_resize(h, w, f=PATCH * MERGE):
    nh, nw = round(h / f) * f, round(w / f) * f
    if nh * nw > MAX_PIXELS:
        beta = math.sqrt(h * w / MAX_PIXELS)
        nh, nw = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
    elif nh * nw < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (h * w))
        nh, nw = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return nh, nw


def prepare(path, out):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    h, w = smart_resize(im.height, im.width)
    a = np.asarray(im.resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
    a = ((a - 0.5) / 0.5).transpose(2, 0, 1)
    a = np.stack([a, a])
    gh, gw = h // PATCH, w // PATCH
    p = a.reshape(1, 2, 3, gh // 2, 2, PATCH, gw // 2, 2, PATCH).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    np.savez(out, pixels=p.reshape(gh * gw, -1), grid=np.array([1, gh, gw]))


def model(mmproj, config):
    import torch
    from gguf import GGUFReader
    from gguf.quants import dequantize
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

    cfg = Qwen4ExpVisionConfig(**json.load(open(config))["vision_config"])
    net = Qwen4ExpVisionModel(cfg).eval().float()
    t = {x.name: torch.from_numpy(np.array(dequantize(x.data, x.tensor_type), dtype=np.float32)).reshape([int(d) for d in reversed(x.shape)]) for x in GGUFReader(mmproj).tensors}
    sd = {
        "patch_embed.proj.weight": torch.stack([t["v.patch_embd.weight"], t["v.patch_embd.weight.1"]], 2),
        "patch_embed.proj.bias": t["v.patch_embd.bias"],
        "pos_embed.weight": t["v.position_embd.weight"],
    }
    names = {"merger.norm": "v.post_ln", "merger.linear_fc1": "mm.0", "merger.linear_fc2": "mm.2"}
    for i in range(cfg.depth):
        for a, b in [("norm1", "ln1"), ("norm2", "ln2"), ("attn.qkv", "attn_qkv"), ("attn.proj", "attn_out"), ("mlp.linear_fc1", "ffn_up"), ("mlp.linear_fc2", "ffn_down")]:
            names[f"blocks.{i}.{a}"] = f"v.blk.{i}.{b}"
    for a, b in names.items():
        for s in ("weight", "bias"):
            sd[f"{a}.{s}"] = t[f"{b}.{s}"]
    missing, extra = net.load_state_dict(sd, strict=False)
    assert not missing and not extra, (missing, extra)
    return net


def check(mmproj, config, inputs, embeds, out=None):
    import torch

    d = np.load(inputs)
    with torch.no_grad():
        ref = model(mmproj, config)(torch.from_numpy(d["pixels"]), torch.from_numpy(d["grid"])[None]).pooler_output.numpy()
    if out:
        np.save(out, ref)
    raw = open(embeds, "rb").read()
    rows, cols = np.frombuffer(raw[:8], np.uint32)
    got = np.frombuffer(raw[8:], np.float32).reshape(ref.shape)
    cos = (got * ref).sum(1) / np.linalg.norm(got, axis=1) / np.linalg.norm(ref, axis=1)
    err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    print(f"{rows} x {cols} tokens: relative error {err:.2e}, lowest cosine {cos.min():.6f}")


def reply(path, config, embeds, rows, cols, *ggufs):
    import os

    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    argv, sys.argv = sys.argv, sys.argv[:1]
    from ref_qwen38 import build

    sys.argv = argv
    rows, cols = int(rows), int(cols)
    t = json.load(open(path))["tfswarm"]
    prompt, done = t["prompt_ids"], t["completion_ids"]
    ids = prompt + done
    net, cfg = build(list(ggufs), config)
    image = json.load(open(config))["image_token_id"]
    first = ids.index(image)
    n = rows * cols
    assert ids[first:first + n] == [image] * n and image not in ids[first + n:]
    pos = []
    for i in range(len(ids)):
        if i < first:
            pos.append([i] * 3)
        elif i < first + n:
            pos.append([first, first + (i - first) // cols, first + (i - first) % cols])
        else:
            pos.append([i - n + max(rows, cols)] * 3)
    ref = torch.from_numpy(np.load(embeds))
    noise = float(os.environ.get("NOISE", 0))

    def see(_mod, _args, out):
        out = out.clone()
        out[0, first:first + n] = ref
        if noise:
            out += noise * out.std() * torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(out)
        return out

    net.model.embed_tokens.register_forward_hook(see)
    with torch.no_grad():
        logits = net(input_ids=torch.tensor([ids]), position_ids=torch.tensor(pos).T[:, None], use_cache=False).logits[0].float()
    same = 0
    for k, tok in enumerate(done):
        row = logits[len(prompt) + k - 1]
        best = int(row.argmax())
        same += best == tok
        if best != tok:
            print(f"token {k}: the engine picked {tok}, the reference {best}, {float(row[best] - row[tok]):.4f} higher")
    print(f"{same} of {len(done)} tokens are the reference's choice")


{"prepare": prepare, "check": check, "reply": reply}[sys.argv[1]](*sys.argv[2:])
