#!/usr/bin/env python3
"""Grok-2 in PyTorch (TASK-60), written from SGLang, which xAI's release names as the way to run it:
https://github.com/sgl-project/sglang at 0b1064bdf9f7484fd9c0dbf615efcb76e08e497d (Apache-2.0).
Nothing of SGLang's runs. Testing only.

Each part follows these lines of python/sglang/srt:
  models/grok.py  Grok1MLP (the dense block; its triton GELU is torch's exact one), Grok1MoE (the
                  router's cap, no renormalizing), ScalingRotaryEmbedding ("original" leaves the
                  frequencies plain, and cos and sin unscaled), Grok1DecoderLayer (the norms,
                  moe_with_rmoe's square root of two), Grok1Model (the embedding's multiplier)
  layers/moe/fused_moe_triton  activation="gelu": the experts' tanh approximation of GELU
  layers/attention             xai_temperature_len: after the cap, a query past that position has
                               its scores multiplied by log2(position) / log2(xai_temperature_len)
  layers/logits_processor.py   final_logit_softcapping

ref_hf.py uses it for the tiny model. A real golden runs here, one layer at a time from the GGUF:
every sequence is a prompt and the tokens the engine generated after it, so a token is right when
it is the argmax of the logits before it.

  python tools/ref/ref_grok2.py --gguf PART1 PART2 --config config.json --seqs seqs.json --out grok2.tfref
seqs.json is [[prompt ids, generated ids], ...].
"""
import argparse
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class RMSNorm(torch.nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight, self.eps = torch.nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def cap(x, c):
    return c * torch.tanh(x / c) if c else x


def frequencies(cfg, yarn=False):
    """The rope's inverse frequencies. `yarn` gives llama.cpp's reading of the config instead, for comparison."""
    dim, base = cfg.head_dim, int(cfg.rope_theta)
    plain = 1.0 / base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)
    if not yarn:
        return plain
    at = lambda rot: dim * math.log(cfg.original_max_position_embeddings / (rot * 2 * math.pi)) / (2 * math.log(base))  # noqa: E731
    low, high = max(math.floor(at(cfg.beta_fast)), 0), min(math.ceil(at(cfg.beta_slow)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float) - low) / (high - low)).clamp(0, 1)
    return plain / cfg.scaling_factor * ramp + plain * (1 - ramp)


def rotate(x, freq):
    """x is heads x tokens x head_dim, rotated as pairs half a head apart."""
    angle = torch.outer(torch.arange(x.shape[1], dtype=torch.float), freq)
    cos, sin = torch.cat([angle.cos()] * 2, -1), torch.cat([angle.sin()] * 2, -1)
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], -1) * sin


def attend(cfg, q, k, v, freq):
    """One sequence's attention from its projections, tokens x (heads x head_dim)."""
    n = q.shape[0]
    q, k, v = (x.view(n, -1, cfg.head_dim).transpose(0, 1) for x in (q, k, v))
    q, k = rotate(q, freq), rotate(k, freq)
    k, v = (x.repeat_interleave(q.shape[0] // x.shape[0], dim=0) for x in (k, v))
    s = cap(q @ k.transpose(1, 2) * cfg.head_dim ** -0.5, cfg.attn_logit_softcapping)
    pos = torch.arange(n, dtype=torch.float)
    temp = torch.where(pos > cfg.attn_temperature_len, torch.log2(pos.clamp(min=1)) / math.log2(cfg.attn_temperature_len), 1.0)
    s = (s * temp[None, :, None]).masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf"))
    return (torch.softmax(s, dim=-1) @ v).transpose(0, 1).reshape(n, -1)


class Attention(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, q, kv = cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
        self.q_proj, self.k_proj, self.v_proj = (torch.nn.Linear(d, w, bias=False) for w in (q, kv, kv))
        self.o_proj = torch.nn.Linear(q, d, bias=False)

    def forward(self, x):
        return self.o_proj(attend(self.cfg, self.q_proj(x), self.k_proj(x), self.v_proj(x), frequencies(self.cfg)))


class Mlp(torch.nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate_proj, self.up_proj = torch.nn.Linear(d, f, bias=False), torch.nn.Linear(d, f, bias=False)
        self.down_proj = torch.nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


class Gate(torch.nn.Linear):
    """The router: its logits, capped."""

    def __init__(self, cfg):
        super().__init__(cfg.hidden_size, cfg.num_local_experts, bias=False)
        self.cap = cfg.router_logit_softcapping

    def forward(self, x):
        return cap(super().forward(x), self.cap)


class Experts(torch.nn.Module):
    """Every expert's gate, up and down, stacked; `get` may be replaced by a loader that reads one at a time."""

    def __init__(self, cfg):
        super().__init__()
        e, d, f = cfg.num_local_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.gate = torch.nn.Parameter(torch.zeros(e, f, d))
        self.up = torch.nn.Parameter(torch.zeros(e, f, d))
        self.down = torch.nn.Parameter(torch.zeros(e, d, f))
        self.n = e

    def forward(self, x, idx, w):
        out = torch.zeros_like(x)
        for e in range(self.n):
            t, j = (idx == e).nonzero(as_tuple=True)
            if len(t):
                h = F.gelu(F.linear(x[t], self.gate[e]), approximate="tanh") * F.linear(x[t], self.up[e])
                out.index_add_(0, t, F.linear(h, self.down[e]) * w[t, j, None])
        return out


class Ffn(torch.nn.Module):
    """The MoE block and the dense block beside it, on the same input."""

    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.num_experts_per_tok
        self.gate, self.experts = Gate(cfg), Experts(cfg)
        self.shared_expert = Mlp(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x):
        w, idx = torch.softmax(self.gate(x), dim=-1).topk(self.k, dim=-1)
        return (self.shared_expert(x) + self.experts(x, idx, w)) / 1.4142135623730951


class Layer(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn, self.ffn = Attention(cfg), Ffn(cfg)
        for name in ("pre_attn_norm", "post_attn_norm", "pre_moe_norm", "post_moe_norm"):
            setattr(self, name, RMSNorm(cfg.hidden_size, cfg.rms_norm_eps))

    def forward(self, h):
        h = h + self.post_attn_norm(self.self_attn(self.pre_attn_norm(h)))
        return h + self.post_moe_norm(self.ffn(self.pre_moe_norm(h)))


class Grok2(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = torch.nn.ModuleList(Layer(cfg) for _ in range(cfg.num_hidden_layers))
        self.model.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, **_):
        h = self.model.embed_tokens(input_ids[0]) * self.config.embedding_multiplier_scale
        hidden = [h[None]]
        for layer in self.model.layers:
            h = layer(h)
            hidden.append(h[None])
        logits = self.lm_head(self.model.norm(h)) * self.config.output_multiplier_scale
        return types.SimpleNamespace(logits=cap(logits, self.config.final_logit_softcapping)[None], hidden_states=tuple(hidden))


def config(d):
    """xAI's config.json, refused where it asks for something this port does not do."""
    if d["rope_type"] != "original" or not d["residual_moe"] or d.get("sliding_window_size", -1) > 0 or d.get("rope_rotate_half_dims"):
        sys.exit("not Grok-2's config")
    return types.SimpleNamespace(**d)


def rename(name):
    """The module's names as xAI's, which llama.cpp's converter knows."""
    for mine, theirs in ((".ffn.shared_expert.", ".mlp."), (".ffn.", ".block_sparse_moe.")):
        name = name.replace(mine, theirs)
    return name


def save(model, folder, d):
    """The tiny model as a checkpoint for llama.cpp's converter."""
    from safetensors.torch import save_file

    os.makedirs(folder, exist_ok=True)
    state = {}
    for k, v in model.state_dict().items():
        box, _, part = k.rpartition(".experts.")
        if box:
            for e in range(v.shape[0]):
                w = {"gate": "w1", "up": "w3", "down": "w2"}[part]
                state[f"{rename(box + '.')[:-1]}.experts.{e}.{w}.weight"] = v[e].clone().contiguous()
        else:
            state[rename(k)] = v.contiguous()
    save_file(state, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(d, f, indent=1)


def experts(g, cfg, l, part, e):
    return g.expert(f"blk.{l}.ffn_{part}_exps.weight", e)


LONG = 512
POOL = None
G = None


def _rows(job):
    """Multiplies x (a file in shared memory) by the rows [a, b) of a GGUF matrix (or of expert e's), in a worker."""
    name, e, a, b, path = job
    t = G.t[name]
    data = t.data if e is None else t.data[e]
    m = G.gguf.quants.dequantize(np.asarray(data[a:b]), t.tensor_type).astype(np.float32)
    return np.load(path, mmap_mode="r") @ m.T


def matmul(name, x, e=None, piece=256):
    """x (tokens x columns) times a GGUF matrix of any size, dequantized a few rows at a time."""
    rows = G.t[name].data.shape[-2]
    path = f"/dev/shm/ref_grok2.{os.getpid()}.npy"
    np.save(path, x)
    jobs = [(name, e, a, min(a + piece, rows), path) for a in range(0, rows, piece)]
    out = np.concatenate(POOL.map(_rows, jobs, chunksize=1), axis=1)
    os.unlink(path)
    return out


def run_real(args):
    global POOL, G
    import multiprocessing as mp

    from ref_hf import Gguf
    from ref_moe import serialize

    with open(args.config) as f:
        cfg = config(json.load(f))
    G = Gguf(args.gguf)
    POOL = mp.get_context("fork").Pool(args.workers)
    with open(args.seqs) as f:
        seqs = json.load(f)
    yarn = [False] * len(seqs)
    ids = [p + g for p, g in seqs]
    if args.yarn_too:
        yarn += [True] * len(seqs)
        ids += ids
    ends = np.cumsum([len(s) for s in ids]).tolist()
    starts = [0] + ends[:-1]
    flat = np.array([t for s in ids for t in s])
    vec = lambda name: G(name).numpy()  # noqa: E731
    norm = lambda x, w: (x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + cfg.rms_norm_eps)) * w).astype(np.float32)  # noqa: E731
    emb = G.t["token_embd.weight"]
    h = G.gguf.quants.dequantize(np.asarray(emb.data)[flat], emb.tensor_type).astype(np.float32) * np.float32(cfg.embedding_multiplier_scale)
    k = cfg.num_experts_per_tok
    freqs = [frequencies(cfg, y) for y in yarn]
    out = {"config": torch.tensor([len(seqs), cfg.num_hidden_layers, cfg.num_local_experts, k, cfg.hidden_size, cfg.vocab_size], dtype=torch.int32)}
    gap = float("inf")
    torch.set_num_threads(args.workers)
    rng = np.random.default_rng(60)
    for l in range(cfg.num_hidden_layers):
        t0 = time.time()
        b = f"blk.{l}."
        x = norm(h, vec(b + "attn_norm.weight"))
        q, kk, v = (torch.from_numpy(matmul(f"{b}attn_{p}.weight", x)) for p in "qkv")
        att = [attend(cfg, q[s:e], kk[s:e], v[s:e], fr).numpy() for s, e, fr in zip(starts, ends, freqs)]
        h = h + norm(matmul(b + "attn_output.weight", np.concatenate(att)), vec(b + "attn_output_norm.weight"))
        m = norm(h, vec(b + "ffn_norm.weight"))
        logits = cap(torch.from_numpy(m @ vec(b + "ffn_gate_inp.weight").T), cfg.router_logit_softcapping)
        top, order = torch.softmax(logits, -1).topk(k + 1, dim=-1)
        gap = min(gap, float((top[:, k - 1] - top[:, k])[: ends[len(seqs) - 1]].min()))
        idx, w = order[:, :k], top[:, :k]
        g = F.gelu(torch.from_numpy(matmul(b + "ffn_gate.weight", m))) * torch.from_numpy(matmul(b + "ffn_up.weight", m))
        y = matmul(b + "ffn_down.weight", g.numpy())
        for e in range(cfg.num_local_experts):
            t, j = (idx == e).nonzero(as_tuple=True)
            if len(t) == 0:
                continue
            xe = m[t.numpy()]
            g = F.gelu(torch.from_numpy(matmul(b + "ffn_gate_exps.weight", xe, e)), approximate="tanh")
            g = g * torch.from_numpy(matmul(b + "ffn_up_exps.weight", xe, e))
            np.add.at(y, t.numpy(), matmul(b + "ffn_down_exps.weight", g.numpy(), e) * w[t, j, None].numpy())
        h = h + norm(y / np.float32(1.4142135623730951), vec(b + "post_ffw_norm.weight"))
        if args.noise:
            h = h * (1 + args.noise * rng.standard_normal(h.shape, dtype=np.float32))
        for p, (prompt, _) in enumerate(seqs):
            s = slice(starts[p], starts[p] + len(prompt))
            # A long prompt keeps no hidden states, and only its last logits.
            if l + 1 < cfg.num_hidden_layers and len(prompt) <= LONG:
                out[f"prompt{p}.layer{l}.hidden"] = torch.from_numpy(h[s].copy())
            out[f"prompt{p}.layer{l}.topk_idx"] = idx[s].to(torch.int32).clone()
            out[f"prompt{p}.layer{l}.topk_w"] = w[s].clone()
            out[f"prompt{p}.layer{l}.gap"] = (top[s, k - 1] - top[s, k]).clone()
        print(f"layer {l}: {time.time() - t0:.0f} s, largest |h| {np.abs(h).max():.1f}", flush=True)
    logits = matmul("output.weight", norm(h, vec("output_norm.weight")), piece=1024)
    logits = cap(torch.from_numpy(logits) * cfg.output_multiplier_scale, cfg.final_logit_softcapping)
    bad = 0
    for p, (prompt, gen) in enumerate(seqs):
        part = logits[starts[p] : ends[p]]
        n = len(prompt)
        out[f"prompt{p}.tokens"] = torch.tensor(prompt, dtype=torch.int32)
        first = n - 64 if n > LONG else 0
        out[f"prompt{p}.logits"] = part[first:n].clone()
        if first:
            out[f"prompt{p}.logits_from"] = torch.tensor([first], dtype=torch.int32)
        if gen:
            at = part[n - 1 : n - 1 + len(gen)]
            best = at.argmax(-1)
            wrong = (best != torch.tensor(gen)).nonzero()[:, 0].tolist()
            bad += len(wrong)
            print(f"prompt {p}: {n} tokens, {len(gen) - len(wrong)} of {len(gen)} generated tokens are the argmax"
                  + "".join(f"; step {i}: {gen[i]} at {float(at[i, gen[i]]):.4f}, best {int(best[i])} at {float(at[i, best[i]]):.4f}" for i in wrong))
            out[f"prompt{p}.gen_tokens"] = torch.tensor(gen, dtype=torch.int32)
            out[f"prompt{p}.gen_logits"] = at.clone()
    for i, y in enumerate(yarn):
        part, s = logits[starts[i] : ends[i]], torch.tensor(ids[i])
        loss = F.cross_entropy(part[:-1], s[1:], reduction="none")
        print(f"sequence {i}{' (YaRN)' if y else ''}: {len(s)} tokens, mean loss {float(loss.mean()):.4f}, past position 512 "
              f"{float(loss[512:].mean()) if len(loss) > 512 else float('nan'):.4f}")
    print(f"smallest gap between the k-th and (k+1)-th router choice: {gap:.2e}; generated tokens that differ: {bad}")
    # Long prompts go in a file of their own: ranks take a limited number of tokens per step.
    for path, want in ((args.out, False), (args.out.replace(".tfref", "_long.tfref"), True)):
        keep = [p for p, (prompt, _) in enumerate(seqs) if (len(prompt) > LONG) == want]
        part = {f"prompt{i}.{n.partition('.')[2]}": x for i, p in enumerate(keep) for n, x in out.items() if n.startswith(f"prompt{p}.")}
        if keep:
            with open(path, "wb") as f:
                f.write(serialize({"config": torch.cat([torch.tensor([len(keep)], dtype=torch.int32), out["config"][1:]]), **part}))
            print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", nargs="+", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--yarn-too", action="store_true", help="also run every sequence with llama.cpp's YaRN, for its loss")
    ap.add_argument("--noise", type=float, default=0, help="multiply each layer's output by one plus this times a normal deviate, to see how rounding spreads")
    run_real(ap.parse_args())


if __name__ == "__main__":
    main()
