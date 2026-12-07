#!/usr/bin/env python3
"""Part fixtures (TASK-47): each layer's attention (or linear attention) and feed-forward block of
a converter tiny model (tests/golden/*_conv.gguf), run by transformers on random tokens, with the
inputs and outputs of each part, so the engine can run each part alone on the same inputs.
Testing only.

Hooks on transformers' own modules record:
  config               [tokens, layers]
  tokens               the random token ids
  layer{l}.attn.x      the attention block's input (after its norm), tokens x d_model, or Mamba-2's
  layer{l}.attn.y      its output
  layer{l}.ffn.x       the feed-forward block's input (after its norm)
  layer{l}.ffn.y       its output: routed experts plus shared experts, or the dense block's
  layer{l}.ffn.dense   [1] where the block is dense
  layer{l}.ffn.idx     each token's experts, ascending, tokens x top_k
  layer{l}.ffn.w       their weights, where the model hands them to its experts
  layer{l}.ffn.routed  the routed experts' weighted sum alone
  layer{l}.ffn.shared  the shared experts' output, before any gate
  layer{l}.par.x       Arctic's dense block beside the MoE block: its input (after its norm)
  layer{l}.par.y       its output

A Nemotron-H layer has one block, so it has either the attention parts or the feed-forward parts.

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
    if hasattr(model, "transformer"):
        return model.transformer.blocks  # DBRX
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


def longcat_hooks(layers, out, save):
    """Hooks for LongCat (TASK-53), whose layers are two of the engine's: the first has the MoE block, whose
    output joins the second's, and a dense block on the same input; the second has a dense block."""
    out["config"] = np.array([TOKENS, 2 * len(layers)], dtype=np.int32)
    hooks = []

    def part(mod, x_name, y_name):
        def hook(_mod, args, kwargs, res):
            if x_name:
                save(x_name, first_tensor(args, kwargs, "hidden_states"))
            save(y_name, out_tensor(res))
        hooks.append(mod.register_forward_hook(hook, with_kwargs=True))

    for l, layer in enumerate(layers):
        for i in (0, 1):
            part(layer.self_attn[i], f"layer{2 * l + i}.attn.x", f"layer{2 * l + i}.attn.y")
            part(layer.mlps[i], f"layer{2 * l + i}.ffn.x", f"layer{2 * l + i}.ffn.y")
        out[f"layer{2 * l + 1}.ffn.dense"] = np.array([1], dtype=np.int32)
        part(layer.mlp, None, f"layer{2 * l}.ffn.routed")

        def router(_mod, _args, res, l=l):
            order = res[0].argsort(-1)
            out[f"layer{2 * l}.ffn.idx"] = torch.gather(res[0], 1, order).numpy().astype(np.int32)
            out[f"layer{2 * l}.ffn.w"] = torch.gather(res[1], 1, order).detach().float().numpy().astype(np.float32)
        hooks.append(layer.mlp.router.register_forward_hook(router))
    return hooks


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

    if hasattr(layers[0], "mlps"):
        hooks = longcat_hooks(layers, out, save)
        layers = []
    for l, layer in enumerate(layers):
        mixer = getattr(layer, "mixer", None)
        if mixer is not None:
            # Nemotron-H: the layer's one block is a mixer or a feed-forward block.
            moe = hasattr(mixer, "experts") or hasattr(mixer, "up_proj")
            attn, ffn = (None, mixer) if moe else (mixer, None)
        else:
            attn = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None) or getattr(layer, "attn", None) or getattr(layer, "mamba", None)
            if attn is None:
                attn = layer.norm_attn_norm.attn if hasattr(layer, "norm_attn_norm") else layer.attention  # DBRX's, then Ling 2's
            ffn = (getattr(layer, "mlp", None) or getattr(layer, "block_sparse_moe", None) or getattr(layer, "moe_block", None)
                   or getattr(layer, "feed_forward", None) or layer.ffn)

        def attn_hook(mod, args, kwargs, res, l=l):
            save(f"layer{l}.attn.x", first_tensor(args, kwargs, "hidden_states"))
            save(f"layer{l}.attn.y", out_tensor(res))

        def ffn_pre(mod, args, kwargs, l=l):
            rows[l] = first_tensor(args, kwargs, "hidden_states").detach().reshape(TOKENS, -1)

        def ffn_hook(mod, args, kwargs, res, l=l):
            save(f"layer{l}.ffn.x", first_tensor(args, kwargs, "hidden_states"))
            save(f"layer{l}.ffn.y", out_tensor(res))

        if attn is not None:
            hooks.append(attn.register_forward_hook(attn_hook, with_kwargs=True))
        if ffn is None:
            continue
        hooks.append(ffn.register_forward_pre_hook(ffn_pre, with_kwargs=True))
        hooks.append(ffn.register_forward_hook(ffn_hook, with_kwargs=True))
        par = getattr(layer, "residual_mlp", None)
        if par is not None and getattr(layer, "parallel_attn_mlp_res", False):
            def par_hook(mod, args, res, l=l):
                save(f"layer{l}.par.x", args[0])
                save(f"layer{l}.par.y", res)
            hooks.append(par.register_forward_hook(par_hook))
        experts = getattr(ffn, "experts", None)
        router = getattr(ffn, "router", None)
        if experts is None and hasattr(ffn, "input_linear"):
            # Granite MoE sorts tokens by expert inside the block; its router's logits give the choice.
            def granite(mod, args, res, l=l):
                top, idx = res[4].float().topk(mod.top_k, dim=-1)
                w = torch.softmax(top, dim=-1)
                order = idx.argsort(-1)
                out[f"layer{l}.ffn.idx"] = torch.gather(idx, 1, order).numpy().astype(np.int32)
                out[f"layer{l}.ffn.w"] = torch.gather(w, 1, order).numpy().astype(np.float32)
            hooks.append(router.register_forward_hook(granite))
            side = getattr(layer, "shared_mlp", None)
            if side is not None:
                # Granite 4's shared MLP runs beside the MoE block, and the layer adds the two.
                hooks.append(side.register_forward_hook(lambda mod, args, res, l=l: save(f"layer{l}.ffn.shared", res)))
                out[f"_beside{l}"] = True
            continue
        if experts is None:
            out[f"layer{l}.ffn.dense"] = np.array([1], dtype=np.int32)
            continue
        if isinstance(experts, torch.nn.ModuleList):
            # Each expert gets its tokens' rows, copied exactly, so the rows name the tokens. Arctic's
            # MoE block reads the layer's input, where a repeated token gives the same row.
            picks = {}
            for e, mlp in enumerate(experts):
                def pick(mod, args, res, l=l, e=e, picks=picks):
                    x = args[0].reshape(-1, args[0].shape[-1])
                    for r in x:
                        for t in ((rows[l] == r).all(-1)).nonzero()[:, 0].tolist():
                            picks.setdefault((l, t), set()).add(e)
                hooks.append(mlp.register_forward_hook(pick))
            out[f"_picks{l}"] = picks
        elif type(getattr(ffn, "gate", None)).__name__ == "Llama4Gate":
            # Llama 4 (TASK-51): ref_hf.py's gate gives the choices and the weights that scale their input.
            def llama4(mod, args, res, l=l):
                idx, w = res[2].reshape(TOKENS, -1), res[1].reshape(TOKENS, -1)
                order = idx.argsort(-1)
                out[f"layer{l}.ffn.idx"] = torch.gather(idx, 1, order).numpy().astype(np.int32)
                out[f"layer{l}.ffn.w"] = torch.gather(w, 1, order).detach().float().numpy().astype(np.float32)
            hooks.append(ffn.gate.register_forward_hook(llama4))
        else:
            def fused(mod, args, kwargs, res, l=l, block=ffn):
                idx = args[1] if len(args) > 1 else kwargs.get("top_k_index", kwargs.get("router_indices"))
                w = args[2] if len(args) > 2 else kwargs.get("top_k_weights", kwargs.get("routing_weights"))
                if len(args) == 4:
                    idx, w = args[3], args[2]  # DBRX: (x, every weight, top weights, top experts)
                idx = idx.reshape(TOKENS, -1)
                w = w.reshape(TOKENS, -1)
                if w.shape[1] != idx.shape[1]:
                    w = torch.gather(w, 1, idx)  # gpt-oss passes every expert's score
                order = idx.argsort(-1)
                out[f"layer{l}.ffn.idx"] = torch.gather(idx, 1, order).numpy().astype(np.int32)
                out[f"layer{l}.ffn.w"] = torch.gather(w, 1, order).detach().float().numpy().astype(np.float32)
                # LatentMoE's experts work in the latent size; their sum is then the block's output less the shared expert's.
                if isinstance(getattr(block, "fc2_latent_proj", torch.nn.Identity()), torch.nn.Identity):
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
        if out.pop(f"_beside{l}", False):
            out[f"layer{l}.ffn.routed"] = out[f"layer{l}.ffn.y"].copy()
            out[f"layer{l}.ffn.y"] = (out[f"layer{l}.ffn.y"] + out[f"layer{l}.ffn.shared"]).astype(np.float32)
        picks = out.pop(f"_picks{l}", None)
        if picks is not None:
            idx = np.array([sorted(picks[(l, t)]) for t in range(TOKENS)], dtype=np.int32)
            out[f"layer{l}.ffn.idx"] = idx
        gate = out.pop(f"_sgate{l}", None)
        if f"layer{l}.ffn.y" in out and f"layer{l}.ffn.routed" not in out and f"layer{l}.ffn.dense" not in out:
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
