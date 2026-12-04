#!/usr/bin/env python3
"""TASK-58 reference for Hugging Face checkpoint folders: runs transformers' own model class
(float32, eager attention, CPU) on the folder's safetensors and writes the same golden values
as ref_olmoe.py. Quantized weights (FP8 with block scales, ModelOpt NVFP4, gpt-oss's MXFP4) are dequantized to
float32 exactly, so the comparison tests the engine and not a second rounding; to fit in memory,
each expert's projections dequantize from the memory-mapped shards when a token picks them.
Testing only.

Usage:
  python3 tools/ref/ref_hf.py --model DIR --out golden.tfref [--generate 32] [--threads N]
"""
import argparse
import glob
import json
import os
import sys

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_moe import serialize  # noqa: E402
from ref_olmoe import PROMPTS, record  # noqa: E402
from ref_gptoss import LazyExperts  # noqa: E402

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class Shards:
    """Every tensor in the folder, by name, read from the memory-mapped shards on demand."""

    def __init__(self, folder, block):
        self.where = {}
        self.block = block
        for f in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
            h = safe_open(f, "pt")
            for k in h.keys():
                self.where[k] = h

    def has(self, name):
        return name in self.where

    def raw(self, name):
        return self.where[name].get_tensor(name)

    def weight(self, name):
        """Float32 values of `name`, dequantized when the folder stores it quantized."""
        base = name[: -len(".weight")] if name.endswith(".weight") else None
        t = self.raw(name)
        if base and self.has(base + ".weight_scale_inv"):
            # FP8 E4M3 with one scale per block of rows and columns.
            s = self.raw(base + ".weight_scale_inv").float()
            br, bc = self.block
            rows, cols = t.shape
            full = s.repeat_interleave(br, 0)[:rows].repeat_interleave(bc, 1)[:, :cols]
            return t.float() * full
        if base and self.has(base + ".weight_scale_2"):
            # ModelOpt NVFP4: two E2M1 values per byte, low nibble first; an E4M3 scale per 16, one f32 scale.
            rows = t.shape[0]
            codes = torch.stack([t & 15, t >> 4], dim=-1).reshape(rows, -1).long()
            scale = self.raw(base + ".weight_scale").float().repeat_interleave(16, 1)
            return E2M1[codes] * scale * self.raw(base + ".weight_scale_2").float()
        return t.float()


def mxfp4(blocks, scales):
    """gpt-oss's MXFP4 rows (blocks [rows, n, 16], E8M0 scales [rows, n]) as float32, as transformers unpacks them."""
    rows, n = scales.shape
    codes = torch.stack([blocks & 15, blocks >> 4], dim=-1).reshape(rows, n, 32).long()
    return (E2M1[codes] * torch.pow(2.0, scales.float() - 127)[..., None]).reshape(rows, n * 32)


def fused_getter(shards, l):
    """One gpt-oss layer's experts for LazyExperts: gate_up (d x 2f, interleaved), its bias, down (f x d), its bias."""
    pre = f"model.layers.{l}.mlp.experts."
    part = lambda name, e: shards.where[pre + name].get_slice(pre + name)[e]  # noqa: E731
    gate_up_b = shards.raw(pre + "gate_up_proj_bias").float()
    down_b = shards.raw(pre + "down_proj_bias").float()

    def get(e):
        gate_up = mxfp4(part("gate_up_proj_blocks", e), part("gate_up_proj_scales", e))
        down = mxfp4(part("down_proj_blocks", e), part("down_proj_scales", e))
        return gate_up.T.contiguous(), gate_up_b[e], down.T.contiguous(), down_b[e]

    return get


class LazyLinear(torch.nn.Module):
    """One expert's projection, dequantized from the shards on use."""

    def __init__(self, shards, name, bias=None):
        super().__init__()
        self.shards, self.name, self.bias_name = shards, name, bias
        self.rows = int(shards.where[name].get_slice(name).get_shape()[0])

    def forward(self, x):
        if x.shape[0] == 0:  # transformers calls every expert, even ones no token chose
            return x.new_zeros((0, self.rows))
        b = self.shards.weight(self.bias_name) if self.bias_name else None
        return torch.nn.functional.linear(x, self.shards.weight(self.name), b)


def build(folder):
    cfg = AutoConfig.from_pretrained(folder)
    raw = json.load(open(os.path.join(folder, "config.json")))
    block = tuple((raw.get("quantization_config") or {}).get("weight_block_size") or (128, 128))
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    cfg.torch_dtype = torch.float32
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    shards = Shards(folder, block)
    state = {}
    for name, _ in list(model.named_parameters()) + list(model.named_buffers()):
        if ".experts." in name or not shards.has(name):
            continue
        state[name] = shards.weight(name)
    if not shards.has("lm_head.weight") and getattr(cfg, "tie_word_embeddings", False):
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing = model.load_state_dict(state, strict=False, assign=True)
    for l, layer in enumerate(model.model.layers):
        moe = getattr(layer, "mlp", None) or getattr(layer, "block_sparse_moe")
        experts = getattr(moe, "experts", None)
        if experts is None:
            continue
        if shards.has(f"model.layers.{l}.mlp.experts.gate_up_proj_blocks"):
            moe.experts = LazyExperts(fused_getter(shards, l), cfg.num_local_experts, cfg.hidden_size)
            continue
        for e, mlp in enumerate(experts):
            pre = f"model.layers.{l}.{'mlp' if hasattr(layer, 'mlp') else 'block_sparse_moe'}.experts.{e}."
            for proj in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
                if hasattr(mlp, proj):
                    setattr(mlp, proj, LazyLinear(shards, pre + proj + ".weight"))
    left = [k for k in missing.missing_keys if ".experts." not in k and "rotary" not in k]
    if left:
        sys.exit(f"weights not mapped: missing {left[:5]}")
    # Rotary inverse frequencies are buffers built on the meta device; rebuild them.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg)
    if not hasattr(cfg, "num_experts"):
        cfg.num_experts = getattr(cfg, "num_local_experts", None) or getattr(cfg, "n_routed_experts")
    return model.eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the checkpoint folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--generate", type=int, default=0, help="also record this many tokens of greedy generate()")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    model, cfg = build(args.model)
    if os.path.exists(os.path.join(args.model, "tokenizer.json")):
        tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
        prompts = [tok.encode(text, add_special_tokens=False).ids for text in PROMPTS]
    else:
        # Moonshot's tiktoken tokenizer loads only through its own code, as in ref_deepseek.py.
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        prompts = [tok.encode(text, add_special_tokens=False) for text in PROMPTS]
    if cfg.model_type in ("deepseek_v3", "kimi_k2"):
        # Dense leading layers and a sigmoid router with a choice bias: DeepSeek's own recording.
        from ref_deepseek import record as record_mla

        out, gap = record_mla(model, cfg, prompts, args.generate)
    else:
        out, gap = record(model, cfg, prompts, args.generate)
    for p, ids in enumerate(prompts):
        top1 = out[f"prompt{p}.logits"].argmax(-1).tolist()
        print(f"prompt {p}: {len(ids)} tokens; next token after the prompt: {tok.decode([top1[-1]])!r}")
        if args.generate:
            print(f"  greedy: {tok.decode(ids + out[f'prompt{p}.gen_tokens'].tolist())!r}")
    print(f"smallest gap between the k-th and (k+1)-th router probability: {gap:.2e}")
    with open(args.out, "wb") as f:
        f.write(serialize(out))
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes, {len(out)} tensors)")


if __name__ == "__main__":
    main()
