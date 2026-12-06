#!/usr/bin/env python3
"""Part fixtures (TASK-47): each layer's attention (or linear attention) and feed-forward block of
a converter tiny model (tests/golden/*_conv.gguf), run by transformers on random tokens, with the
inputs and outputs of each part, so the engine can run each part alone on the same inputs.
Testing only.

Hooks on transformers' own modules record:
  config               [tokens, layers]
  tokens               the random token ids
  layer{l}.attn.x      the attention block's input (after its norm), tokens x d_model
  layer{l}.attn.y      its output
  layer{l}.ffn.x       the feed-forward block's input (after its norm)
  layer{l}.ffn.y       its output: routed experts plus shared experts, or the dense block's
  layer{l}.ffn.dense   [1] where the block is dense
  layer{l}.ffn.idx     each token's experts, ascending, tokens x top_k
  layer{l}.ffn.w       their weights, where the model hands them to its experts
  layer{l}.ffn.routed  the routed experts' weighted sum alone
  layer{l}.ffn.shared  the shared experts' output, before any gate

Usage (PYTHONPATH=LLAMA_CPP/gguf-py; qwen3_5_moe, qwen4_exp and glm5_next under transformers 5.23):
  python tools/ref/ref_parts.py olmoe qwen2_moe qwen3_moe mixtral deepseek_v3 gpt_oss qwen3_moe_gpu [--out-dir tests/golden]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_hf import GOLDEN_DIR, build_gguf  # noqa: E402
from ref_moe import serialize  # noqa: E402

SEED = 47
TOKENS = 24


def layers_of(model):
    inner = model.model
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    return inner.layers


def first_tensor(args, kwargs, key):
    if key in kwargs:
        return kwargs[key]
    return args[0] if args else None


def out_tensor(out):
    return out[0] if isinstance(out, tuple) else out


def record(kind, out_dir):
    stem = os.path.join(out_dir, kind if kind.endswith("_gpu") else f"{kind}_conv")
    model, cfg, fam = build_gguf([stem + ".gguf"], stem + ".config.json")
    gen = torch.Generator().manual_seed(SEED)
    vocab = cfg.vocab_size
    ids = torch.randint(3, vocab - 8, (1, TOKENS), generator=gen)
    layers = layers_of(model)
    out = {"config": np.array([TOKENS, len(layers)], dtype=np.int32), "tokens": ids[0].numpy().astype(np.int32)}
    rows = {}
    hooks = []

    def save(name, x):
        out[name] = x.detach().float().reshape(TOKENS, -1).numpy().astype(np.float32) if x.dim() > 1 else x.detach().float().numpy()

    for l, layer in enumerate(layers):
        attn = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None) or layer.attention  # Ling 2's name
        ffn = getattr(layer, "mlp", None) or getattr(layer, "block_sparse_moe")

        def attn_hook(mod, args, kwargs, res, l=l):
            save(f"layer{l}.attn.x", first_tensor(args, kwargs, "hidden_states"))
            save(f"layer{l}.attn.y", out_tensor(res))

        def ffn_pre(mod, args, kwargs, l=l):
            rows[l] = first_tensor(args, kwargs, "hidden_states").detach().reshape(TOKENS, -1)

        def ffn_hook(mod, args, kwargs, res, l=l):
            save(f"layer{l}.ffn.x", first_tensor(args, kwargs, "hidden_states"))
            save(f"layer{l}.ffn.y", out_tensor(res))

        hooks.append(attn.register_forward_hook(attn_hook, with_kwargs=True))
        hooks.append(ffn.register_forward_pre_hook(ffn_pre, with_kwargs=True))
        hooks.append(ffn.register_forward_hook(ffn_hook, with_kwargs=True))
        experts = getattr(ffn, "experts", None)
        if experts is None:
            out[f"layer{l}.ffn.dense"] = np.array([1], dtype=np.int32)
            continue
        if isinstance(experts, torch.nn.ModuleList):
            # Each expert gets its tokens' rows, copied exactly, so the rows name the tokens.
            picks = {}
            for e, mlp in enumerate(experts):
                def pick(mod, args, res, l=l, e=e, picks=picks):
                    x = args[0].reshape(-1, args[0].shape[-1])
                    for r in x:
                        t = int(((rows[l] == r).all(-1)).nonzero()[0, 0])
                        picks.setdefault((l, t), []).append(e)
                hooks.append(mlp.register_forward_hook(pick))
            out[f"_picks{l}"] = picks
        else:
            def fused(mod, args, kwargs, res, l=l):
                idx = args[1] if len(args) > 1 else kwargs.get("top_k_index", kwargs.get("router_indices"))
                w = args[2] if len(args) > 2 else kwargs.get("top_k_weights", kwargs.get("routing_weights"))
                idx = idx.reshape(TOKENS, -1)
                w = w.reshape(TOKENS, -1)
                if w.shape[1] != idx.shape[1]:
                    w = torch.gather(w, 1, idx)  # gpt-oss passes every expert's score
                order = idx.argsort(-1)
                out[f"layer{l}.ffn.idx"] = torch.gather(idx, 1, order).numpy().astype(np.int32)
                out[f"layer{l}.ffn.w"] = torch.gather(w, 1, order).detach().float().numpy().astype(np.float32)
                save(f"layer{l}.ffn.routed", out_tensor(res))
            hooks.append(experts.register_forward_hook(fused, with_kwargs=True))
        if fam.record == "deepseek" or kind == "deepseek_v3":
            def gate(mod, args, res, l=l):
                idx, w = res[0].reshape(TOKENS, -1), res[1].reshape(TOKENS, -1)
                order = idx.argsort(-1)
                out[f"layer{l}.ffn.w"] = torch.gather(w, 1, order).detach().float().numpy().astype(np.float32)
            hooks.append(ffn.gate.register_forward_hook(gate))
        shared = getattr(ffn, "shared_expert", None) or getattr(ffn, "shared_experts", None)
        if shared is not None:
            hooks.append(shared.register_forward_hook(lambda mod, args, res, l=l: save(f"layer{l}.ffn.shared", res)))
        sg = getattr(ffn, "shared_expert_gate", None)
        if sg is not None:
            hooks.append(sg.register_forward_hook(lambda mod, args, res, l=l: save(f"_sgate{l}", res)))

    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()

    for l in range(len(layers)):
        picks = out.pop(f"_picks{l}", None)
        if picks is not None:
            idx = np.array([sorted(picks[(l, t)]) for t in range(TOKENS)], dtype=np.int32)
            out[f"layer{l}.ffn.idx"] = idx
        gate = out.pop(f"_sgate{l}", None)
        if f"layer{l}.ffn.routed" not in out and f"layer{l}.ffn.dense" not in out:
            routed = out[f"layer{l}.ffn.y"].copy()
            if f"layer{l}.ffn.shared" in out:
                s = out[f"layer{l}.ffn.shared"]
                routed -= s / (1 + np.exp(-gate)) if gate is not None else s
            out[f"layer{l}.ffn.routed"] = routed.astype(np.float32)
    path = stem + ".parts.tfref"
    with open(path, "wb") as f:
        f.write(serialize({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}))
    print(f"wrote {path} ({os.path.getsize(path)} bytes, {len(out)} tensors)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kinds", nargs="+", help="families, as tests/golden/KIND_conv.gguf names them, or KIND_gpu for --tiny --gpu's")
    ap.add_argument("--out-dir", default=GOLDEN_DIR)
    args = ap.parse_args()
    torch.manual_seed(0)
    for kind in args.kinds:
        record(kind, args.out_dir)


if __name__ == "__main__":
    main()
