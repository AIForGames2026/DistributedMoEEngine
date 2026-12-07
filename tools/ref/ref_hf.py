#!/usr/bin/env python3
"""Reference harness (TASK-58, TASK-46): runs transformers' own model class (float32, eager
attention, CPU) on a model's weights and writes the same golden values as ref_olmoe.py.
Testing only.

Two sources of weights:
  - a Hugging Face checkpoint folder (TASK-58). Quantized weights (FP8 with block scales,
    ModelOpt NVFP4, gpt-oss's MXFP4) are dequantized to float32 exactly.
  - a GGUF file (TASK-46). The model is built from its config on the meta device and filled
    from the GGUF: names map back through gguf-py's tensor_mapping (llama.cpp, MIT), and the
    converter's changes are undone by the family's rules in FAMILIES.
Either way the experts dequantize when a token picks them, so large models fit in memory.

--tiny FAMILY makes a tiny model from the family's real config (tools/ref/configs/): the
config is shrunk, a seeded random model is saved, llama.cpp's convert_hf_to_gguf.py converts
it, and the golden comes from loading that GGUF here. The loader is checked first: an f32
conversion must load back to the saved weights.

The GGUF paths need a llama.cpp checkout's gguf-py (PYTHONPATH=LLAMA_CPP/gguf-py), whose
tensor_mapping knows the newer architectures. The converter itself wants the transformers that
llama.cpp pins (4.57): with transformers 5 it reads some configs differently, so a 5.23 family's
tiny model passes --convert-python with a 4.57 environment's Python.

Usage:
  python3 tools/ref/ref_hf.py --model DIR --out golden.tfref [--generate 32] [--threads N]
  python3 tools/ref/ref_hf.py --gguf MODEL.gguf [MORE.gguf] --config config.json \\
      (--tokenizer tokenizer.json | --prompts-from GOLDEN.tfref) --out golden.tfref [--generate 32]
  python3 tools/ref/ref_hf.py --tiny FAMILY --llama-cpp DIR [--convert-python PY] [--out-dir tests/golden] [--check] [--gpu]
"""
import argparse
import glob
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_moe import LazyRows, parse, serialize  # noqa: E402
from ref_olmoe import PROMPTS, record  # noqa: E402
from ref_gptoss import LazyExperts  # noqa: E402
import ref_grok2  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN_DIR = os.path.join(HERE, "..", "..", "tests", "golden")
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


class Gguf:
    """The tensors and keys of one GGUF model (all its parts), dequantized to float32 on request."""

    def __init__(self, paths):
        import gguf

        self.gguf = gguf
        self.readers = [gguf.GGUFReader(p) for p in paths]
        self.t = {t.name: t for r in self.readers for t in r.tensors}
        self.arch = self.field("general.architecture")
        arch = {v: k for k, v in gguf.MODEL_ARCH_NAMES.items()}[self.arch]
        self.map = gguf.get_tensor_name_map(arch, int(self.field(f"{self.arch}.block_count")))

    def field(self, key):
        f = self.readers[0].fields[key]
        if f.types and f.types[0] == self.gguf.GGUFValueType.STRING:
            return bytes(f.parts[f.data[0]]).decode()
        vals = [f.parts[i].tolist() for i in f.data]
        vals = [v[0] if len(v) == 1 else v for v in vals]
        return vals if f.types[0] == self.gguf.GGUFValueType.ARRAY else vals[0]

    def name(self, hf):
        """The GGUF tensor that tensor_mapping gives for a Hugging Face name, if the file has it."""
        hf = hf.replace("model.language_model.", "model.")
        base = self.map.get_name(hf, try_suffixes=(".weight", ".bias"))
        if base is None:
            return None
        suffix = next((s for s in (".weight", ".bias") if hf.endswith(s)), "")
        for cand in (base + suffix, base, base + ".weight", base + ".bias"):
            if cand in self.t:
                return cand
        return None

    def _dequant(self, t, data, shape):
        q = self.gguf.GGMLQuantizationType
        if t.tensor_type in (q.F32, q.F16):
            x = np.asarray(data, dtype=np.float32)
        else:
            x = self.gguf.quants.dequantize(np.asarray(data), t.tensor_type).astype(np.float32)
        return torch.from_numpy(np.array(x.reshape(shape)))

    def __contains__(self, name):
        return name in self.t

    def __call__(self, name):
        """The whole tensor, dims outermost first (Hugging Face's order)."""
        t = self.t[name]
        return self._dequant(t, t.data, tuple(int(d) for d in reversed(t.shape)))

    def expert(self, name, e):
        """Expert `e`'s slice of a stacked expert tensor."""
        t = self.t[name]
        return self._dequant(t, t.data[e], tuple(int(d) for d in reversed(t.shape))[1:])


class LazyExpertLinear(torch.nn.Module):
    """One expert's projection in a list of expert modules, dequantized from the GGUF on use."""

    def __init__(self, get, rows):
        super().__init__()
        self.get, self.rows = get, rows

    def forward(self, x):
        if x.shape[0] == 0:  # transformers calls every expert, even ones no token chose
            return x.new_zeros((0, self.rows))
        return torch.nn.functional.linear(x, self.get())


class LazyStack:
    """Stands in for a stacked expert parameter: indexing by expert dequantizes only that expert."""

    def __init__(self, n, get):
        self.n, self.get = n, get

    def __getitem__(self, e):
        return self.get(int(e))

    def __len__(self):
        return self.n


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def tiled_to_grouped(x, dim, k_heads, v_per_k, head_dim):
    """Undoes llama.cpp's linear-attention value-head reorder along `dim` (a [v_heads * head_dim] axis)."""
    shape = list(x.shape)
    x = x.reshape(shape[:dim] + [v_per_k, k_heads, head_dim] + shape[dim + 1:])
    return x.transpose(dim, dim + 1).contiguous().reshape(shape)


def unpermute(w, heads):
    """Undoes llama.cpp's LlamaModel.permute of query or key rows."""
    return w.reshape(heads, w.shape[0] // heads // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def join_kv_b(k_b, v_b):
    """kv_b_proj from the converter's per-head k_b (transposed) and v_b."""
    return torch.cat([k_b.transpose(1, 2), v_b], dim=1).reshape(-1, k_b.shape[1])


def undo_llama(g, cfg, name, x):
    if name.endswith("q_proj.weight"):
        return unpermute(x, cfg.num_attention_heads)
    if name.endswith("k_proj.weight"):
        return unpermute(x, cfg.num_key_value_heads)
    return x


def undo_deepseek(g, cfg, name, x):
    if name.endswith("kv_b_proj.weight"):
        l = layer_of(name)
        return join_kv_b(g(f"blk.{l}.attn_k_b.weight"), g(f"blk.{l}.attn_v_b.weight"))
    if x is None and name.endswith("e_score_correction_bias"):
        return torch.zeros(cfg.n_routed_experts)  # older GGUFs of models without the bias
    return x


def undo_score_bias(g, cfg, name, x):
    """A sigmoid or softmax router's choice bias, which gguf-py maps for DeepSeek's module path only."""
    if x is None and name.endswith("e_score_correction_bias"):
        return g(f"blk.{layer_of(name)}.exp_probs_b.bias")
    return x


def undo_ling(g, cfg, name, x):
    if x is None and name.endswith("mlp.gate.expert_bias"):
        return g(f"blk.{layer_of(name)}.exp_probs_b.bias")
    return x


# inclusionAI's Ling 2 code from Ling-mini-2.0 at a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab, read in full
# before it first ran (TASK-48). It runs only when its files match these hashes.
BAILING_PINS = {"configuration_bailing_moe_v2.py": "84828155191d3644b25f02ad35e0dc781454606b564ba89bb535968645dbc480",
                "modeling_bailing_moe_v2.py": "2f73b14e5f9f56c5e78df01813bddce43e856ffe4fdcfcd77ec0a3a2111cd1dd"}


def bailing_code():
    """The pinned Ling 2 modeling module, from the folder the BAILING_CODE environment variable names."""
    import hashlib
    import importlib
    import importlib.machinery
    import types

    if "bailing_moe_v2" not in sys.modules:
        folder = os.environ.get("BAILING_CODE")
        if not folder:
            sys.exit("Ling 2 needs BAILING_CODE: a folder with inclusionAI/Ling-mini-2.0's two .py files "
                     "at revision a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab")
        for name, want in BAILING_PINS.items():
            with open(os.path.join(folder, name), "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != want:
                    sys.exit(f"{name} in {folder} is not the pinned file")
        pkg = types.ModuleType("bailing_moe_v2")
        pkg.__path__ = [folder]
        sys.modules["bailing_moe_v2"] = pkg
    return importlib.import_module("bailing_moe_v2.modeling_bailing_moe_v2")


def ling_cfg(d):
    d = {k: v for k, v in d.items() if k not in ("auto_map", "architectures", "quantization_config")}
    cfg = bailing_code().BailingMoeV2Config(**d)
    cfg.dtype = cfg.torch_dtype = torch.float32
    cfg.n_routed_experts = cfg.num_experts  # the name ref_deepseek's recording reads
    return cfg


def undo_ernie(g, cfg, name, x):
    if x is None and name.endswith("moe_statics.e_score_correction_bias"):
        return g(f"blk.{layer_of(name)}.exp_probs_b.bias").reshape(1, -1)
    return x


def undo_qwen3_next(g, cfg, name, x):
    """Qwen3-Next's in_proj_qkvz, which the converter split into [q; k; v] and z, back in its per-key-head order."""
    l = layer_of(name)
    pre = f"blk.{l}."
    if name.endswith("linear_attn.in_proj_qkvz.weight"):
        kh, vh = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        qkv, z = g(pre + "attn_qkv.weight"), g(pre + "attn_gate.weight")
        d = qkv.shape[1]
        q, k, v = qkv[:kh * dk], qkv[kh * dk:2 * kh * dk], qkv[2 * kh * dk:]
        per = [t.reshape(kh, -1, d) for t in (q, k, v, z.reshape(vh * dv, d))]
        return torch.cat(per, dim=1).reshape(-1, d)
    if name.endswith("linear_attn.A_log"):
        return torch.log(-x)
    if name.endswith("linear_attn.dt_bias"):
        return g(pre + "ssm_dt.bias")
    if name.endswith("linear_attn.conv1d.weight"):
        return x.reshape(x.shape[0], 1, -1)
    return x - 1.0 if x is not None and offset_norm(name) else x


def offset_norm(name):
    """Qwen3.5-style RMSNorms that scale by (1 + w): the converter stored w + 1."""
    return re.search(r"norm(_\w+)?\.weight$", name) and not name.endswith("linear_attn.norm.weight")


def undo_linear_attn(g, cfg, name, x, merged=False):
    """Gated DeltaNet weights (Qwen3.5, Qwen3.8): value heads back in grouped order."""
    l = layer_of(name)
    kh, vh = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    hv, key_dim = cfg.linear_value_head_dim, cfg.linear_key_head_dim * cfg.linear_num_key_heads
    untile = lambda t, dim, hd: tiled_to_grouped(t, dim, kh, vh // kh, hd)  # noqa: E731
    pre, conv_dim = f"blk.{l}.", 2 * key_dim + vh * hv
    if merged:
        qkvz = g(pre + "attn_qkv_gate.weight") if "in_proj_qkv" in name or "in_proj_z" in name else None
        ba = g(pre + "ssm_beta_alpha.weight") if "in_proj_b" in name or "in_proj_a" in name else None
    tail = name.split("linear_attn.")[1]
    if tail == "in_proj_qkv.weight":
        qkv = qkvz[:conv_dim] if merged else x
        return torch.cat([qkv[:2 * key_dim], untile(qkv[2 * key_dim:], 0, hv)])
    if tail == "in_proj_z.weight":
        return untile(qkvz[conv_dim:] if merged else x, 0, hv)
    if tail == "in_proj_b.weight":
        return untile(ba[:vh] if merged else x, 0, 1)
    if tail == "in_proj_a.weight":
        return untile(ba[vh:] if merged else x, 0, 1)
    if tail == "A_log":
        return torch.log(-untile(x, 0, 1))
    if tail == "dt_bias":
        return untile(g(pre + "ssm_dt.bias"), 0, 1)
    if tail == "conv1d.weight":
        conv = x.reshape(x.shape[0], -1)
        return torch.cat([conv[:2 * key_dim], untile(conv[2 * key_dim:], 0, hv)])
    if tail == "out_proj.weight":
        return untile(x, 1, hv)
    return x


def undo_qwen35(g, cfg, name, x):
    if ".linear_attn." in name:
        return undo_linear_attn(g, cfg, name, x)
    return x - 1.0 if offset_norm(name) else x


def undo_qwen38(g, cfg, name, x):
    l = layer_of(name)
    if ".linear_attn." in name:
        return undo_linear_attn(g, cfg, name, x, merged=True)
    m = re.search(r"(attn|mlp)_hyper_connection\.|hyper_connection_mixer\.", name)
    if m:
        gg = f"blk.{l}.hc_{'attn' if m.group(1) == 'attn' else 'ffn'}" if m.group(1) else "output_hc"
        part = name[m.end():]
        if part == "hc_norm.weight":
            return g(gg + "_norm.weight") - 1.0
        if part == "input_mix_weight_up.weight":
            return g(gg + "_up.weight")
        if not m.group(1):
            return g(gg + "_down.weight")
        di = g(gg + "_down_inject.weight")
        return di[:cfg.hc_lowrank] if part == "input_mix_weight_down.weight" else di[cfg.hc_lowrank:]
    if name.endswith("indexer.index_qk_proj.weight"):
        return torch.cat([g(f"blk.{l}.indexer.q_proj.weight"), g(f"blk.{l}.indexer.k_proj.weight")])
    if name.endswith("indexer.q_layernorm.weight"):
        return g(f"blk.{l}.indexer.q_norm.weight") - 1.0
    if name.endswith("indexer.k_layernorm.weight"):
        return g(f"blk.{l}.indexer.k_norm.weight") - 1.0
    m = re.search(r"\.ple\.(\w+)\.weight$", name)
    if m:
        part = m.group(1)
        if part.startswith("norm_"):
            return g(f"blk.{l}.ple_{part}.weight") - 1.0
        return g(f"blk.{l}.ple_{part.replace('_proj', '')}.weight")
    return x - 1.0 if x is not None and offset_norm(name) else x


def patch_qwen38(g, cfg, model):
    """The n-gram table stays quantized (only the rows a batch names dequantize), and its hash
    constants come from the GGUF, checked against transformers' own on tiny vocabularies."""
    table = g.t["per_layer_token_embd.weight"]
    rows = lambda ids: g.gguf.quants.dequantize(np.asarray(table.data[ids]), table.tensor_type)  # noqa: E731
    consts = [g.field(f"{g.arch}.ple.{k}") for k in ("layer_multipliers", "head_offsets", "head_vocab_sizes")]
    for l, layer in enumerate(model.model.layers):
        if layer.ple is None:
            continue
        emb = layer.ple.ple_embedding
        want = type(emb)(cfg, cfg.ple_embed_dim, l, emb.ple_layer_index) if cfg.vocab_size < 4096 else None
        mult, offs, sizes = (torch.tensor(np.ravel(x), dtype=torch.long) for x in consts)
        if want is not None and not (torch.equal(want.layer_multipliers, mult) and torch.equal(want.ngram_heads_offsets, offs)
                                     and torch.equal(want.ngram_heads_vocab_sizes, sizes)):
            sys.exit("the GGUF's n-gram hash constants differ from transformers'")
        emb.layer_multipliers, emb.ngram_heads_offsets, emb.ngram_heads_vocab_sizes = mult, offs, sizes
        emb.ngram_embedding = LazyRows(rows)


def undo_glm53(g, cfg, name, x):
    l = layer_of(name)
    pre = f"blk.{l}."
    m = re.search(r"\.(attn|ffn)_hc\.(fn|base|scale)$", name)
    if m:
        return g(pre + f"hc_{m.group(1)}_{m.group(2)}.weight")
    if name.endswith("self_attn.conv1d.weight"):
        return torch.cat([g(pre + f"ssm_conv1d_{c}.weight") for c in "qkv"])
    m = re.search(r"forget_gate\.(f_[ab])_proj\.weight$", name)
    if m:
        return g(pre + f"ssm_{m.group(1)}.weight")
    if name.endswith("forget_gate.A_log"):
        return torch.log(-g(pre + "ssm_a"))
    if name.endswith("forget_gate.dt_bias"):
        return g(pre + "ssm_dt.bias")
    if name.endswith("kv_b_proj.weight"):
        return join_kv_b(g(pre + "attn_k_b.weight"), g(pre + "attn_v_b.weight"))
    ix = {"wq_b.weight": "indexer.attn_q_b.weight", "wk.weight": "indexer.attn_k.weight",
          "k_norm.weight": "indexer.k_norm.weight", "k_norm.bias": "indexer.k_norm.bias",
          "weights_proj.weight": "indexer.proj.weight", "index_kpool_compress_ape": "indexer_compressor_ape.weight",
          "index_kpool_compress_gate": "indexer_compressor_gate.weight"}
    if ".indexer." in name:
        return g(pre + ix[name.split(".indexer.")[1]])
    return x


def experts_rows(g, cfg, l, part, e):
    """A stacked expert parameter of one expert, as transformers 5 stores it: gate_up is [gate; up]."""
    pre = f"blk.{l}.ffn_"
    if part == "down_proj":
        return g.expert(pre + "down_exps.weight", e)
    if pre + "gate_up_exps.weight" in g:
        return g.expert(pre + "gate_up_exps.weight", e)
    return torch.cat([g.expert(pre + "gate_exps.weight", e), g.expert(pre + "up_exps.weight", e)])


def experts_gptoss(g, cfg, l, part, e):
    """gpt-oss keeps experts transposed, gate and up interleaved, with biases."""
    pre = f"blk.{l}.ffn_"
    if part == "down_proj":
        return g.expert(pre + "down_exps.weight", e).T.contiguous()
    if part == "down_proj_bias":
        return g.expert(pre + "down_exps.bias", e)
    kind = "bias" if part.endswith("_bias") else "weight"
    gate, up = g.expert(pre + f"gate_exps.{kind}", e), g.expert(pre + f"up_exps.{kind}", e)
    if kind == "weight":
        gate, up = gate.T, up.T
    out = torch.empty(gate.shape[:-1] + (2 * gate.shape[-1],))
    out[..., ::2], out[..., 1::2] = gate, up
    return out


def experts_llama4(g, cfg, l, part, e):
    """Llama 4 keeps experts transposed: gate_up is [hidden, gate | up], down is [inner, hidden]."""
    pre = f"blk.{l}.ffn_"
    if part == "down_proj":
        return g.expert(pre + "down_exps.weight", e).T.contiguous()
    return torch.cat([g.expert(pre + "gate_exps.weight", e), g.expert(pre + "up_exps.weight", e)]).T.contiguous()


class Llama4Gate(torch.nn.Module):
    """Llama 4's router as record_gate reads a gate: its logits, the chosen experts' sigmoids, and the choices."""

    def __init__(self, router):
        super().__init__()
        self.router, self.top_k, self.num_experts = router, router.top_k, router.num_experts

    def forward(self, x):
        logits = torch.nn.functional.linear(x, self.router.weight)
        top = torch.topk(logits, self.top_k, dim=-1)
        return logits, torch.sigmoid(top.values.float()), top.indices


def patch_llama4(g, cfg, model):
    """Llama 4's MoE block runs every expert on every token, the unchosen ones on zeros; this runs only the
    chosen ones (whose input the router weight scales, as transformers has it), so the GGUF's experts
    dequantize only when picked. The shared expert reads the unscaled input."""
    for layer in model.model.layers:
        moe = layer.feed_forward
        if not hasattr(moe, "router"):
            continue
        moe.gate = Llama4Gate(moe.router)

        def forward(hidden, moe=moe):
            x = hidden.reshape(-1, moe.hidden_dim)
            logits, w, idx = moe.gate(x)
            out = moe.shared_expert(x)
            for e in idx.unique().tolist():
                t, slot = (idx == e).nonzero(as_tuple=True)
                gate, up = ((x[t] * w[t, slot].unsqueeze(-1)) @ moe.experts.gate_up_proj[e]).chunk(2, dim=-1)
                out.index_add_(0, t, (up * moe.experts.act_fn(gate)) @ moe.experts.down_proj[e])
            return out, logits

        moe.forward = forward


def text_cfg(cls):
    def make(d):
        cfg = getattr(transformers, cls)(**d.get("text_config", d))
        cfg.dtype = torch.float32
        return cfg
    return make


def glm_model(cfg):
    """GLM-5.3's text model, built inside its multimodal class (whose names the GGUF follows) without the vision tower."""
    full = transformers.Glm5NextConfig(text_config=cfg.to_dict(), vision_config={
        "depth": 1, "hidden_size": 32, "num_heads": 2, "intermediate_size": 32, "out_hidden_size": 32})
    full.text_config.dtype = torch.float32
    full._attn_implementation = full.text_config._attn_implementation = "eager"
    full._experts_implementation = full.text_config._experts_implementation = "eager"
    model = transformers.Glm5NextForConditionalGeneration(full)
    model.model.visual = None
    return model


# Router choice scores for record_gate, as each family's mlp.gate computes them.
def choice_sigmoid(logits, mlp):
    return torch.sigmoid(logits.float())


def choice_softmax(logits, mlp):
    return torch.softmax(logits.float(), dim=-1)


def choice_sigmoid_bias(logits, mlp):
    return torch.sigmoid(logits.float()) + mlp.e_score_correction_bias


def choice_ernie(logits, mlp):
    return torch.softmax(logits.float(), dim=-1) + mlp.gate.moe_statics.e_score_correction_bias.squeeze()


# TASK-49: modeling code for families transformers lacks, read in full before it first ran. Each
# runs only from the folder its environment variable names, and only when its files match these hashes.
PINNED = {
    "grok-1": ("GROK_CODE", "hpcai-tech/grok-1 at babfc31aa6cffb15aa89202aaa01ac47bd1925a2", "modeling_grok1",
               {"configuration_grok1.py": "46a250d1a9afa212cc95d782d47571ff6929ef8e500ad9c24bf7efdf8e2ab99a",
                "modeling_grok1.py": "299f7273bf38f0e4c5b1e94d53f934796fb10edf2da070b838ea2b80aeddc8a8",
                "modeling_grok1_outputs.py": "ac186fb99a116ae92c716ad58026fb389febd2f09c6e4e84b3909a8bd3518383"}),
    "arctic": ("ARCTIC_CODE", "Snowflake/snowflake-arctic-instruct at be318cae5aba5291208f27d30991a5150500887d", "modeling_arctic",
               {"configuration_arctic.py": "08e22049a3ca8ae700906644d225dfc87b61ebb1f28090a931e8d5e5b49f6b3a",
                "modeling_arctic.py": "d659a74ebdf84d58652129f1888adea98f74356e8f4671315112073edc8224bb"}),
    # TASK-53: LongCat-Flash-Lite's n-gram embedding (MIT), on transformers' longcat_flash.
    "longcat-lite": ("LONGCAT_CODE", "meituan-longcat/LongCat-Flash-Lite at b62b68827ead0b7fef3ba98b57f18484acaaec06",
                     "modeling_longcat_ngram",
                     {"configuration_longcat_ngram.py": "a16827e05dd0e4a5d97d5636bfd69d82a8d7698f22c42a15b10ccb810ea83c41",
                      "modeling_longcat_ngram.py": "d75c6bfc20a1c8045b3958eb2e2167d3e80bb110e8475d64390abe8eb160968f"}),
}


def pinned_code(kind):
    """The pinned modeling module of `kind` (a key of PINNED)."""
    import hashlib
    import importlib
    import types

    env, where, module, pins = PINNED[kind]
    pkg_name = "pinned_" + kind.replace("-", "_")
    if pkg_name not in sys.modules:
        folder = os.environ.get(env)
        if not folder:
            sys.exit(f"{kind} needs {env}: a folder with {where}'s {', '.join(pins)}")
        for name, want in pins.items():
            with open(os.path.join(folder, name), "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != want:
                    sys.exit(f"{name} in {folder} is not the pinned file")
        if kind == "arctic":
            # Arctic's code imports deepspeed, and uses it only when transformers finds it installed.
            stub = types.ModuleType("deepspeed")
            stub.__spec__ = importlib.machinery.ModuleSpec("deepspeed", None)  # found, but with no package metadata
            sys.modules.setdefault("deepspeed", stub)
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [folder]
        sys.modules[pkg_name] = pkg
    return importlib.import_module(f"{pkg_name}.{module}")


def pinned_cfg(kind, cls):
    def make(d):
        d = {k: v for k, v in d.items() if k not in ("auto_map", "architectures", "quantization_config")}
        cfg = getattr(pinned_code(kind), cls)(**d)
        cfg.dtype = cfg.torch_dtype = torch.float32
        return cfg
    return make


def grok_rename(name):
    """Grok-1's names in hpcai's port, as Grok-2's and Mixtral's that the converter knows."""
    name = name.replace(".attn.", ".self_attn.").replace(".moe_block.gate.", ".block_sparse_moe.gate.")
    for mine, theirs in (("linear_v", "w3"), ("linear_1", "w2"), ("linear", "w1")):
        name = re.sub(rf"\.moe_block\.experts\.(\d+\.)?{mine}\.", rf".block_sparse_moe.experts.\g<1>{theirs}.", name)
    return name[: -len(".scale")] + ".weight" if name.endswith(".scale") else name


def save_renamed(rename, extra):
    """A `save` hook: the model's tensors under the converter's names, and its config with `extra` keys."""
    def save(model, folder, d):
        from safetensors.torch import save_file

        os.makedirs(folder, exist_ok=True)
        tied = getattr(model.config, "tie_word_embeddings", False)
        state = {rename(k): v.detach().contiguous() for k, v in model.state_dict().items()
                 if not (tied and k == "lm_head.weight") and "rotary" not in k}
        save_file(state, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump({**d, **extra(d)}, f, indent=1)
    return save


def grok_extra(d):
    # The converter's names for Grok-1's class, expert count and score cap.
    return dict(architectures=["Grok1ForCausalLM"], num_local_experts=d["num_experts"], attn_logit_softcapping=d["max_attn_value"])


def undo_granite(g, cfg, name, x):
    """Granite MoE's experts: the converter split each expert's [gate; up] in two."""
    l = layer_of(name)
    if name.endswith("block_sparse_moe.input_linear.weight"):
        return torch.cat([g(f"blk.{l}.ffn_gate_exps.weight"), g(f"blk.{l}.ffn_up_exps.weight")], dim=1)
    if name.endswith("block_sparse_moe.output_linear.weight"):
        return g(f"blk.{l}.ffn_down_exps.weight")
    return undo_llama(g, cfg, name, x)


def undo_mamba2(g, l, rest):
    """Mamba-2's A, which the converter stored as minus its exponential, and its dt bias; None for other names."""
    if rest == "A_log":
        return torch.log(-g(f"blk.{l}.ssm_a"))
    if rest == "dt_bias":
        return g(f"blk.{l}.ssm_dt.bias")
    return None


# TASK-50: Nemotron-H's names in each layer (a norm and one mixer), as the converter writes them.
NEMOTRON_NAMES = {
    "norm.weight": "attn_norm.weight", "mixer.in_proj.weight": "ssm_in.weight", "mixer.conv1d.weight": "ssm_conv1d.weight",
    "mixer.conv1d.bias": "ssm_conv1d.bias", "mixer.D": "ssm_d", "mixer.norm.weight": "ssm_norm.weight",
    "mixer.out_proj.weight": "ssm_out.weight", "mixer.q_proj.weight": "attn_q.weight", "mixer.k_proj.weight": "attn_k.weight",
    "mixer.v_proj.weight": "attn_v.weight", "mixer.o_proj.weight": "attn_output.weight", "mixer.up_proj.weight": "ffn_up.weight",
    "mixer.down_proj.weight": "ffn_down.weight", "mixer.gate.weight": "ffn_gate_inp.weight",
    "mixer.gate.e_score_correction_bias": "exp_probs_b.bias", "mixer.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
    "mixer.shared_experts.down_proj.weight": "ffn_down_shexp.weight", "mixer.fc1_latent_proj.weight": "ffn_latent_down.weight",
    "mixer.fc2_latent_proj.weight": "ffn_latent_up.weight",
}


def undo_nemotron(g, cfg, name, x):
    m = re.match(r"model\.layers\.(\d+)\.(.+)$", name)
    if m is None:
        top = {"model.embeddings.weight": "token_embd.weight", "model.norm_f.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
        return g(top[name]) if name in top and top[name] in g else x
    l, rest = m.groups()
    a = undo_mamba2(g, l, rest.removeprefix("mixer."))
    if a is not None:
        return a
    gname = f"blk.{l}.{NEMOTRON_NAMES[rest]}" if rest in NEMOTRON_NAMES else None
    if gname in g:
        x = g(gname)
        # Bolt's NVFP4 Mamba projections carry one scale each, which llama.cpp applies to their outputs.
        scale = gname.removesuffix(".weight") + ".scale"
        if scale in g:
            x = x * g(scale).reshape(())
    # The converter permutes queries and keys as Llama's, though Nemotron-H's attention has no rope.
    return undo_llama(g, cfg, name, x)


def experts_nemotron(g, cfg, l, part, e):
    """Nemotron's experts have no gate: an up and a down projection each."""
    return g.expert(f"blk.{l}.ffn_{part.removesuffix('_proj')}_exps.weight", e)


def puzzle_cfg(d):
    """Bolt's puzzle config as transformers 5.23's nemotron_h: one config for the model, whose
    MoE sizes are the largest layer's, and `block_configs` for each layer's own."""
    blocks = d["block_configs"]
    skip = ("block_configs", "mtp_block_configs", "blockwise_members", "auto_map", "quantization_config", "architectures",
            "time_step_limit", "model_type", "mtp_layers_block_type", "num_local_experts", "num_experts")
    base = {k: v for k, v in d.items() if k not in skip}
    base["layers_block_type"] = [b["block_type"] for b in blocks]
    moe = [b for b in blocks if b["block_type"] == "moe"]
    base.update({k: max(b[k] for b in moe) for k in ("n_routed_experts", "moe_intermediate_size", "num_experts_per_tok")})
    cfg = AutoConfig.for_model("nemotron_h", **base)
    cfg.dtype = torch.float32
    cfg.block_configs = blocks
    return cfg


def puzzle_model(cfg):
    """transformers' NemotronHForCausalLM with each MoE layer rebuilt from its own block config, as NVIDIA's puzzle class does."""
    import copy

    model = transformers.NemotronHForCausalLM(cfg)
    for l, b in enumerate(cfg.block_configs):
        if b["block_type"] == "moe":
            own = copy.deepcopy(cfg)
            for k, v in b.items():
                if k != "block_type":
                    setattr(own, k, v)
            model.model.layers[l] = type(model.model.layers[l])(own, layer_idx=l)
    return model


def undo_granite_hybrid(g, cfg, name, x):
    """Granite 4's Mamba-2 layers, then Granite MoE's experts; its shared expert's [gate; up] the converter split."""
    m = re.match(r"model\.layers\.(\d+)\.(.+)$", name)
    if m:
        l, rest = m.groups()
        a = undo_mamba2(g, l, rest.removeprefix("mamba."))
        if a is not None:
            return a
        if rest == "shared_mlp.input_linear.weight":
            return torch.cat([g(f"blk.{l}.ffn_gate_shexp.weight"), g(f"blk.{l}.ffn_up_shexp.weight")])
    return undo_granite(g, cfg, name, x)


def undo_jamba(g, cfg, name, x):
    """Jamba's A, which the converter stored as minus its exponential (TASK-52)."""
    if name.endswith("mamba.A_log"):
        return torch.log(-g(f"blk.{layer_of(name)}.ssm_a"))
    return x


def patch_jamba(g, cfg, model):
    """Jamba's MoE blocks call their router `router`; the goldens' hooks look for `gate`, so it is named both."""
    for layer in model.model.layers:
        ffn = layer.feed_forward
        if hasattr(ffn, "router"):
            ffn.__dict__["gate"] = ffn.router


class LazyDbrxGlu(torch.nn.Module):
    """DBRX's experts' weights ([experts x hidden, d_model] each, w2 transposed), dequantized per expert on use."""

    def __init__(self, g, l, mlp):
        super().__init__()
        self.g, self.l = g, l
        self.moe_num_experts, self.ffn_hidden_size, self.hidden_size = mlp.moe_num_experts, mlp.ffn_hidden_size, mlp.hidden_size
        self.activation_fn = mlp.activation_fn

    def expert(self, part, e):
        name = {"w1": "gate", "v1": "up", "w2": "down"}[part]
        x = self.g.expert(f"blk.{self.l}.ffn_{name}_exps.weight", e)
        return x.T if part == "w2" else x

    def full(self, part):
        return torch.cat([self.expert(part, e) for e in range(self.moe_num_experts)])

    def forward(self, x, e):
        gate = self.activation_fn(x.matmul(self.expert("w1", e).t()))
        return (gate * x.matmul(self.expert("v1", e).t())).matmul(self.expert("w2", e))


def patch_dbrx(g, cfg, model):
    """DBRX's experts slice one stacked weight per expert; the stand-in keeps them quantized."""
    for l, block in enumerate(model.transformer.blocks):
        box = block.ffn.experts
        lazy = LazyDbrxGlu(g, l, box.mlp)
        box.mlp = lazy

        def forward(x, weights, top_weights, top_experts, box=box):
            bsz, q_len, d = x.shape
            x = x.view(-1, d)
            out = torch.zeros_like(x)
            mask = torch.nn.functional.one_hot(top_experts, num_classes=box.moe_num_experts).permute(2, 1, 0)
            for e in range(box.moe_num_experts):
                topk_idx, token_idx = torch.where(mask[e])
                if token_idx.shape[0] == 0:
                    continue
                y = box.mlp(x[None, token_idx].reshape(-1, d), e) * top_weights[token_idx, topk_idx, None]
                out.index_add_(0, token_idx, y)
            return out.reshape(bsz, q_len, d)

        box.forward = forward
        ffn = block.ffn

        def ffn_forward(x, ffn=ffn, inner=ffn.forward):
            # DBRX's block reports its router's probabilities; the goldens take logits.
            return inner(x)[0], ffn.router.layer(x.reshape(-1, x.shape[-1]))

        ffn.forward = ffn_forward


def choice_gate_bias(logits, mlp):
    return torch.sigmoid(logits.float()) + mlp.gate.e_score_correction_bias


def longcat_rename(name):
    """transformers' LongCat names as the fork's converter renames them (TASK-53): each layer is two
    blocks, the first with the MoE block and the first dense block (as shared experts), the second
    with the second dense block."""
    if name.startswith("model.ngram_embeddings.embedders."):
        return "lazy"  # patch_longcat reads the n-gram tables row by row
    m = re.match(r"model\.layers\.(\d+)\.(.*)$", name)
    if not m:
        return name
    layer, rest = int(m.group(1)), m.group(2)
    sub = re.match(r"(self_attn|input_layernorm|post_attention_layernorm)\.([01])\.(.*)$", rest)
    if sub:
        return f"model.layers.{2 * layer + int(sub.group(2))}.{sub.group(1)}.{sub.group(3)}"
    for old, new, odd in (("mlps.0.", "mlp.shared_experts.", 0), ("mlps.1.", "mlp.", 1),
                          ("mlp.router.classifier.", "mlp.gate.", 0), ("mlp.router.", "mlp.gate.", 0),
                          ("mlp.experts.", "mlp.experts.", 0)):
        if rest.startswith(old):
            return f"model.layers.{2 * layer + odd}.{new}{rest[len(old):]}"
    return name


def undo_longcat(g, cfg, name, x):
    block = layer_of(longcat_rename(name))
    if name.endswith("kv_b_proj.weight"):
        return join_kv_b(g(f"blk.{block}.attn_k_b.weight"), g(f"blk.{block}.attn_v_b.weight"))
    if x is None and name.endswith("e_score_correction_bias"):
        return g(f"blk.{block}.exp_probs_b.bias")
    return x


def patch_longcat(g, cfg, model):
    """Lite's n-gram tables stay as the GGUF has them: only the rows a batch names are dequantized."""
    emb = getattr(model.model, "ngram_embeddings", None)
    if emb is None:
        return
    q = g.gguf.GGMLQuantizationType

    def rows_of(t):
        if t.tensor_type in (q.F32, q.F16):
            return lambda ids: np.asarray(t.data[ids], dtype=np.float32)
        return lambda ids: g.gguf.quants.dequantize(np.asarray(t.data[ids]), t.tensor_type)

    for j in range(len(emb.embedders)):
        emb.embedders[j] = LazyRows(rows_of(g.t[f"ngram_embd.{j}.weight"]))


def longcat_cfg(d):
    d = {k: v for k, v in d.items() if k not in ("auto_map", "architectures", "quantization_config")}
    cfg = transformers.LongcatFlashConfig(**d)
    cfg.torch_dtype = torch.float32
    return cfg


def longcat_save(model, folder, d):
    """The fork's converter knows LongCat by Lite's class name only, and reads Lite's n-gram keys when they are there."""
    from safetensors.torch import save_file

    os.makedirs(folder, exist_ok=True)
    # Lite's n-gram embedding holds the token embedding too, under a second name.
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items() if "word_embeddings" not in k}
    save_file(state, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump({**d, "architectures": ["LongcatFlashNgramForCausalLM"]}, f, indent=1)


def record_longcat(model, cfg, prompts, gen):
    """Goldens for LongCat (TASK-53) by the engine's blocks: each of transformers' layers is two, the
    first ending after its first dense block, and the first holds the layer's expert choices."""
    layers = model.model.layers
    blocks = 2 * len(layers)
    k = cfg.moe_topk
    out = {"config": torch.tensor([len(prompts), blocks, cfg.n_routed_experts, k, cfg.hidden_size, cfg.vocab_size],
                                  dtype=torch.int32)}
    seen = {"on": False}
    gaps = []

    def gap_of(router, x):
        logits = torch.nn.functional.linear(x.reshape(-1, cfg.hidden_size).float(), router.classifier.weight.float())
        s = torch.topk(logits.softmax(dim=-1) + router.e_score_correction_bias, k + 1, dim=-1).values
        return float((s[..., k - 1] - s[..., k]).min())

    def on_router(l):
        def hook(mod, args, res):
            if seen["on"]:
                seen[("idx", l)] = res[0].clone()
                seen["gap"] = min(seen.get("gap", float("inf")), gap_of(mod, args[0]))
            elif seen.get("gen"):
                g_now = gap_of(mod, args[0].reshape(-1, cfg.hidden_size)[-1:])
                if l == 0:
                    gaps.append(g_now)
                else:
                    gaps[-1] = min(gaps[-1], g_now)
        return hook

    def on_middle(l):
        def hook(_mod, args):
            if seen["on"]:
                seen[("hidden", 2 * l)] = args[0][0].clone()
        return hook

    def on_layer(l):
        def hook(_mod, _args, res):
            if seen["on"]:
                seen[("hidden", 2 * l + 1)] = (res[0] if isinstance(res, tuple) else res)[0].clone()
        return hook

    hooks = [layers[l].mlp.router.register_forward_hook(on_router(l)) for l in range(len(layers))]
    hooks += [layers[l].input_layernorm[1].register_forward_pre_hook(on_middle(l)) for l in range(len(layers))]
    hooks += [layers[l].register_forward_hook(on_layer(l)) for l in range(len(layers))]
    with torch.no_grad():
        for p, ids in enumerate(prompts):
            seen["on"] = True
            res = model(torch.tensor([ids]), use_cache=False)
            seen["on"] = False
            out[f"prompt{p}.tokens"] = torch.tensor(ids, dtype=torch.int32)
            out[f"prompt{p}.logits"] = res.logits[0].contiguous()
            for b in range(blocks):
                out[f"prompt{p}.layer{b}.hidden"] = seen[("hidden", b)].contiguous()
                if b % 2 == 0:
                    idx = seen[("idx", b // 2)]
                    out[f"prompt{p}.layer{b}.topk_idx"] = torch.sort(idx, dim=-1).values.to(torch.int32).contiguous()
            if gen:
                gaps.clear()
                seen["gen"] = True
                g = model.generate(torch.tensor([ids]), max_new_tokens=gen, min_new_tokens=gen, do_sample=False,
                                   eos_token_id=None, pad_token_id=0, output_logits=True, return_dict_in_generate=True)
                seen["gen"] = False
                out[f"prompt{p}.gen_tokens"] = g.sequences[0, len(ids):].to(torch.int32).contiguous()
                out[f"prompt{p}.gen_logits"] = torch.cat([x.float() for x in g.logits]).contiguous()
                if len(gaps) != gen:
                    sys.exit(f"recorded {len(gaps)} router gaps for {gen} generated steps")
                out[f"prompt{p}.gen_gaps"] = torch.tensor(gaps, dtype=torch.float32)
    for h in hooks:
        h.remove()
    return out, seen.get("gap", float("inf"))


def m1_cfg(d):
    """MiniMax-M1's config as transformers' minimax config: lightning attention where its list has 0."""
    m1_only = ("auto_map", "architectures", "quantization_config", "model_type", "attn_type_list", "rotary_dim", "postnorm",
               "shared_intermediate_size", "shared_moe_mode", "rope_theta", "layernorm_full_attention_alpha",
               "layernorm_full_attention_beta", "layernorm_linear_attention_alpha", "layernorm_linear_attention_beta",
               "layernorm_mlp_alpha", "layernorm_mlp_beta")
    if d.get("rotary_dim", d["head_dim"]) != d["head_dim"] or d.get("shared_intermediate_size", 0) or not d.get("postnorm", True):
        sys.exit("transformers' minimax rotates whole heads and has no shared expert and only post-norm layers")
    cfg = transformers.MiniMaxConfig(
        **{k: v for k, v in d.items() if k not in m1_only},
        layer_types=["full_attention" if t else "linear_attention" for t in d["attn_type_list"]],
        full_attn_alpha_factor=d["layernorm_full_attention_alpha"], full_attn_beta_factor=d["layernorm_full_attention_beta"],
        linear_attn_alpha_factor=d["layernorm_linear_attention_alpha"],
        linear_attn_beta_factor=d["layernorm_linear_attention_beta"],
        mlp_alpha_factor=d["layernorm_mlp_alpha"], mlp_beta_factor=d["layernorm_mlp_beta"],
        rope_parameters=dict(rope_type="default", rope_theta=d["rope_theta"]))
    cfg.dtype = torch.float32
    return cfg


M1_DECAYS = ("slope_rate", "query_decay", "key_decay", "diagonal_decay")


def m1_model(cfg):
    """transformers' minimax, whose saved weights leave out the decays it computes."""
    model = transformers.MiniMaxForCausalLM(cfg)
    for layer in model.model.layers:
        layer.self_attn._non_persistent_buffers_set.update(M1_DECAYS)
    return model


def patch_m1(g, cfg, model):
    for layer in model.model.layers:
        attn = layer.self_attn
        if hasattr(attn, "slope_rate"):
            slope = attn.get_slope_rate(device="cpu")
            for name, x in zip(M1_DECAYS, (slope, *attn.decay_factors(slope))):
                setattr(attn, name, x)


def record_nocache(model, cfg, prompts, gen):
    """record() for modeling code that generate() no longer drives (Grok-1's and Arctic's legacy caches):
    the same goldens, with each greedy token from a whole forward pass."""
    gates = [m for n, m in model.named_modules() if n.endswith(".gate") and isinstance(m, torch.nn.Linear)]

    def with_router_logits(ids, output_router_logits=False, **kw):
        # Neither returns its router's logits, so they come from hooks on each gate, in layer order.
        seen = []
        hooks = [g.register_forward_hook(lambda _m, _a, res: seen.append(res)) for g in gates]
        try:
            res = model(ids, **kw)
        finally:
            for h in hooks:
                h.remove()
        res.router_logits = tuple(seen)
        return res

    out, gap = record(with_router_logits, cfg, prompts, 0)
    with torch.no_grad():
        for p, ids in enumerate(prompts):
            seq, toks, logits = list(ids), [], []
            for _ in range(gen):
                last = model(torch.tensor([seq]), use_cache=False).logits[0, -1].float()
                toks.append(int(last.argmax()))
                logits.append(last)
                seq.append(toks[-1])
            if gen:
                out[f"prompt{p}.gen_tokens"] = torch.tensor(toks, dtype=torch.int32)
                out[f"prompt{p}.gen_logits"] = torch.stack(logits).contiguous()
    return out, gap


LONGCAT_TINY = dict(ffn_hidden_size=96, expert_ffn_hidden_size=32, zero_expert_num=4, moe_topk=3, qk_nope_head_dim=32,
                    qk_rope_head_dim=8, v_head_dim=24, head_dim=8)
MAMBA_TINY = dict(mamba_num_heads=8, mamba_head_dim=16, ssm_state_size=16, n_groups=2, chunk_size=4)


class Family:
    """What one model family needs beyond the generic loader. `undo(g, cfg, name, x)` turns the GGUF
    tensor tensor_mapping found (x, or None) into the Hugging Face one; `experts(g, cfg, l, part, e)`
    gives one expert of a stacked expert parameter; `tiny` overrides the shrunk real config."""

    def __init__(self, transformers="4.57.1", config=None, model=None, undo=None, experts=experts_rows, patch=None,
                 record=None, tiny=None, keep=None, tiny_bias=False, rename=None, save=None):
        self.transformers, self.config, self.model, self.undo = transformers, config, model, undo
        # TASK-49: a model whose names the converter does not know is saved under names it does
        # (`save`), and `rename` gives that name for each of the model's own.
        self.rename, self.save = rename or (lambda name: name), save
        self.experts, self.patch, self.record, self.tiny, self.keep = experts, patch, record, tiny or {}, keep
        # Seed the router's choice bias when it is a buffer, which tiny_init leaves at zero (TASK-48).
        self.tiny_bias = tiny_bias


# Keyed by the Hugging Face model_type. `keep` picks the real layers a tiny model keeps, so its layer mix
# matches the real one's; `tiny` holds the sizes the generic shrink does not cover.
FAMILIES = {
    "olmoe": Family(record="olmoe", keep=[0, 1]),
    "qwen2_moe": Family(record="olmoe", keep=[0, 1]),
    "qwen3_moe": Family(record="olmoe", keep=[0, 1], tiny=dict(head_dim=32)),
    "mixtral": Family(undo=undo_llama, record="olmoe", keep=[0, 1]),
    "deepseek_v3": Family(undo=undo_deepseek, record="deepseek", keep=[0, 1, 2],
                          tiny=dict(num_key_value_heads=4, n_routed_experts=16, num_experts_per_tok=3, n_group=4, topk_group=2,
                                    kv_lora_rank=32, qk_nope_head_dim=32, qk_rope_head_dim=8, v_head_dim=24)),
    "gpt_oss": Family(experts=experts_gptoss, record="olmoe", keep=[0, 1, 2], tiny=dict(sliding_window=4)),
    "qwen3_5_moe": Family("5.23.0", text_cfg("Qwen3_5MoeTextConfig"), lambda c: transformers.Qwen3_5MoeForCausalLM(c),
                          undo_qwen35, record="olmoe", keep=[0, 1, 2, 3], tiny=dict(head_dim=32)),
    "qwen4_exp": Family("5.23.0", text_cfg("Qwen4ExpTextConfig"), lambda c: transformers.Qwen4ExpForCausalLM(c),
                        undo_qwen38, patch=patch_qwen38, record="qwen38", keep=[0, 1, 2, 3],
                        tiny=dict(head_dim=32, hc_lowrank=16, ple_embed_dim=64, indexer_head_dim=32,
                                  indexer_budget=8, ngram_vocab_size_base=1000, split_ngram_parts=4,
                                  make_ngram_vocab_size_divisible_by=4, heads_per_ngram=2)),
    "glm5_next": Family("5.23.0", lambda d: glm_text_cfg(d), glm_model, undo_glm53, record="glm53", keep=[0, 1, 2, 3, 4],
                        tiny=dict(num_key_value_heads=4, index_head_dim=32, index_n_heads=4, index_topk=8,
                                  qk_head_dim=32, qk_nope_head_dim=32, v_head_dim=32,
                                  linear_attn_config=dict(num_heads=4, head_dim=16))),
    # TASK-48: families from existing parts.
    "glm4_moe": Family(keep=[0, 1, 2], tiny=dict(first_k_dense_replace=1), tiny_bias=True),
    "dots1": Family(tiny_bias=True),
    "minimax_m2": Family("5.23.0", undo=undo_score_bias, record=choice_sigmoid_bias, tiny_bias=True,
                         tiny=dict(rotary_dim=8, use_mtp=False, num_mtp_modules=0)),
    "qwen3_next": Family(undo=undo_qwen3_next, keep=[0, 1, 2, 3], tiny=dict(head_dim=32)),
    # The converter asserts the real model's RoPE sizes, so the tiny one keeps them.
    "hunyuan_v1_moe": Family("5.23.0", record=choice_softmax, tiny=dict(hidden_size=256, num_attention_heads=2, num_key_value_heads=1, head_dim=128,
                                       attention_head_dim=128, max_position_embeddings=32768,
                                       moe_intermediate_size=[96, 96], moe_topk=[2, 2], num_shared_expert=[1, 1])),
    "ernie4_5_moe": Family("5.23.0", undo=undo_ernie, record=choice_ernie, tiny=dict(moe_num_experts=8, moe_k=2)),
    "mistral4": Family("5.23.0", model=lambda c: transformers.Mistral4ForCausalLM(c), undo=undo_deepseek, record=choice_softmax,
                       keep=[0, 1, 2], tiny=dict(first_k_dense_replace=1, num_key_value_heads=4, kv_lora_rank=32, qk_nope_head_dim=32,
                                                 qk_rope_head_dim=8, v_head_dim=24,
                                                 # A short original context, so the query scale by position changes within a prompt.
                                                 rope_parameters=dict(original_max_position_embeddings=6))),
    # Ling 2's model_type is bailing_moe; its code is inclusionAI's, pinned above.
    "bailing_moe": Family(config=ling_cfg, model=lambda c: bailing_code().BailingMoeV2ForCausalLM(c), undo=undo_ling,
                          record="deepseek", keep=[0, 1, 2], tiny_bias=True,
                          tiny=dict(num_experts=16, num_experts_per_tok=3, n_group=4, topk_group=2,
                                    moe_shared_expert_intermediate_size=32)),
    # TASK-49: families from small new parts.
    "granitemoe": Family(undo=undo_granite, record="olmoe"),
    # DBRX's sizes live in its own keys; a tight QKV clip so the tiny model reaches it.
    "dbrx": Family(record="olmoe", patch=patch_dbrx,
                   tiny=dict(d_model=64, n_heads=4, n_layers=2, max_seq_len=64, attn_config=dict(kv_n_heads=2, clip_qkv=1.0),
                             ffn_config=dict(ffn_hidden_size=32, moe_num_experts=8, moe_top_k=2))),
    # Eight of LongRoPE's factors for the tiny head, the original context kept long so the short ones apply.
    "phimoe": Family(record="olmoe", tiny=dict(rope_scaling=dict(
        short_factor=[1.0, 1.05, 1.07, 1.16, 1.35, 1.91, 2.01, 2.79], long_factor=[1.02, 1.06, 1.37, 6.43, 18.84, 44.0, 63.94, 64.96]))),
    # Grok-1 runs hpcai's port (pinned above); a low score cap so the tiny model reaches it.
    "grok-1": Family(config=pinned_cfg("grok-1", "Grok1Config"), model=lambda c: pinned_code("grok-1").Grok1ModelForCausalLM(c),
                     rename=grok_rename, save=save_renamed(grok_rename, grok_extra),
                     record="nocache", tiny=dict(max_attn_value=1.0)),
    # Grok-2 (TASK-60) runs a port of SGLang's code. Low caps and a low start for the scores' growth, so the
    # tiny model reaches them, and a smaller embedding multiplier, so its layers count.
    "grok-2": Family(config=ref_grok2.config, model=ref_grok2.Grok2, rename=ref_grok2.rename, save=ref_grok2.save, experts=ref_grok2.experts,
                     record="nocache", tiny=dict(model_type="grok-2", attn_temperature_len=6, attn_logit_softcapping=1.0,
                                                 router_logit_softcapping=2.0, final_logit_softcapping=3.0, embedding_multiplier_scale=8.0)),
    # Arctic runs Snowflake's code (pinned above); the converter permutes its queries and keys as Llama's.
    "arctic": Family(config=pinned_cfg("arctic", "ArcticConfig"), model=lambda c: pinned_code("arctic").ArcticForCausalLM(c),
                     undo=undo_llama, record="nocache"),
    # DeepSeek V2 runs transformers 5.23, whose attention has YaRN's scale (4.57's drops it).
    "deepseek_v2": Family("5.23.0", undo=undo_deepseek, record=choice_softmax, keep=[0, 1, 2],
                          tiny=dict(num_key_value_heads=4, n_routed_experts=16, num_experts_per_tok=3, n_group=4, topk_group=2,
                                    topk_method="group_limited_greedy", routed_scaling_factor=1.5,
                                    kv_lora_rank=32, qk_nope_head_dim=32, qk_rope_head_dim=8, v_head_dim=24)),
    # DSA keeps 4 tokens, so most prompts choose. With few indexer heads a key often scores exactly 0
    # on every one, a tie either choice fits, so the tiny model keeps 16.
    "deepseek_v32": Family("5.23.0", undo=undo_deepseek, record=choice_gate_bias, keep=[0, 3, 4], tiny_bias=True,
                           tiny=dict(num_key_value_heads=4, n_routed_experts=16, num_experts_per_tok=3, n_group=4, topk_group=2,
                                     kv_lora_rank=32, qk_nope_head_dim=32, qk_rope_head_dim=8, v_head_dim=24,
                                     index_n_heads=16, index_head_dim=16, index_topk=4, first_k_dense_replace=1)),
    # TASK-50: Mamba-2 hybrids. A chunk of 4 positions, so the prompts cross chunks in transformers' scan.
    "nemotron_h": Family("5.23.0", undo=undo_nemotron, keep=list(range(6)),
                         tiny=dict(MAMBA_TINY, hybrid_override_pattern="M-M*M-", head_dim=16, attention_head_dim=16),
                         record=choice_gate_bias),
    "nemotron_h_moe": Family("5.23.0", undo=undo_nemotron, experts=experts_nemotron, record=choice_gate_bias, tiny_bias=True,
                             keep=list(range(6)), tiny=dict(MAMBA_TINY, hybrid_override_pattern="ME*EME", routed_scaling_factor=2.5,
                                                            moe_shared_expert_intermediate_size=64)),
    # Bolt: its MoE layers differ in expert count and width, as the real ones do, and run on a latent of 32.
    # Its config's hidden_act (relu2, which mlp_hidden_act also gives) fails the converter's check for Granite's SiLU.
    "nemotron_h_puzzle": Family("5.23.0", config=puzzle_cfg, model=puzzle_model, undo=undo_nemotron, experts=experts_nemotron,
                                record=choice_gate_bias, tiny_bias=True, keep=list(range(6)),
                                tiny=dict(MAMBA_TINY, moe_latent_size=32, moe_shared_expert_intermediate_size=64, n_routed_experts=12, hidden_act=None,
                                          block_configs=[dict(block_type="mamba"),
                                                         dict(block_type="moe", moe_intermediate_size=32, n_routed_experts=8, num_experts_per_tok=3),
                                                         dict(block_type="attention"),
                                                         dict(block_type="moe", moe_intermediate_size=48, n_routed_experts=12, num_experts_per_tok=3),
                                                         dict(block_type="mamba"),
                                                         dict(block_type="moe", moe_intermediate_size=40, n_routed_experts=10, num_experts_per_tok=3)])),
    # One Mamba group, as Granite 4 has: transformers' PyTorch path normalizes over the whole width, llama.cpp per group.
    "granitemoehybrid": Family(undo=undo_granite_hybrid, record="olmoe", keep=[0, 5, 6],
                               tiny=dict(mamba_n_heads=8, mamba_d_head=16, mamba_d_state=16, mamba_n_groups=1, mamba_chunk_size=4,
                                         shared_intermediate_size=64)),
    # TASK-51: Llama 4, text only. Chunks of 8 positions and a query scale that steps every 4, so the prompts
    # cross both; MoE in every other layer, as Maverick has it, so the dense block runs too.
    "llama4": Family("5.23.0", text_cfg("Llama4TextConfig"), lambda c: transformers.Llama4ForCausalLM(c), experts=experts_llama4,
                     patch=patch_llama4, record=choice_sigmoid, keep=[0, 1, 2, 3],
                     tiny=dict(num_experts_per_tok=1, intermediate_size=32, intermediate_size_mlp=96, interleave_moe_layer_step=2,
                               moe_layers=[1, 3], attention_chunk_size=8, floor_scale=4)),
    # TASK-52: Jamba, Mamba-1 with attention and MoE. Six layers with attention in layers 1 and 4, so
    # attention meets both an MoE and a dense block, and a step-size rank the tiny width allows.
    "jamba": Family("5.23.0", undo=undo_jamba, patch=patch_jamba, record=choice_softmax, keep=list(range(6)),
                    tiny=dict(attn_layer_period=3, attn_layer_offset=1, mamba_dt_rank=8)),
    # TASK-53: LongCat-Flash, 8 experts and 4 zero-compute ones, with the fork's converter. Lite adds the
    # n-gram embedding (Meituan's code, pinned above), with six tables, which the converter maps only up
    # to the block count, so three layers.
    "longcat_flash": Family(config=longcat_cfg, model=lambda c: transformers.LongcatFlashForCausalLM(c), rename=longcat_rename,
                            undo=undo_longcat, record="longcat", tiny_bias=True, save=longcat_save,
                            tiny=dict(LONGCAT_TINY, model_type="longcat_flash")),
    "longcat_flash_ngram": Family(config=pinned_cfg("longcat-lite", "LongcatFlashNgramConfig"),
                                  model=lambda c: pinned_code("longcat-lite").LongcatFlashNgramForCausalLM(c),
                                  rename=longcat_rename, undo=undo_longcat, patch=patch_longcat, record="longcat",
                                  tiny_bias=True, keep=[0, 1, 2], save=longcat_save,
                                  tiny=dict(LONGCAT_TINY, model_type="longcat_flash_ngram", hidden_size=96, emb_neighbor_num=4,
                                            emb_split_num=2, ngram_vocab_size_ratio=2)),
    # MiniMax-M1 on transformers' minimax: lightning attention around one attention layer, as M1 has every
    # eighth; blocks of 4 positions so the prompts cross them, and whole heads rotated, as transformers does.
    "minimax_m1": Family("5.23.0", config=m1_cfg, model=m1_model, patch=patch_m1, record=choice_softmax,
                         keep=[0, 6, 7, 8], tiny=dict(rotary_dim=16, block_size=4)),
}


def glm_text_cfg(d):
    if d.get("model_type") == "glm5_next_text":
        cfg = transformers.Glm5NextTextConfig(**d)
    else:
        cfg = transformers.Glm5NextConfig(**d).text_config
    cfg.dtype = torch.float32
    return cfg


def family_config(d):
    """The family and transformers config for a config.json's contents (a whole one or its text part)."""
    # LongCat's configs give their class only (TASK-53).
    by_class = {"LongcatFlashForCausalLM": "longcat_flash", "LongcatFlashNgramForCausalLM": "longcat_flash_ngram"}
    kind = (d.get("model_type") or by_class.get((d.get("architectures") or [""])[0], "")).removesuffix("_text")
    if kind == "nemotron_h":
        # One model_type for dense, MoE and puzzle models, told apart as the converter does.
        kind = "nemotron_h_puzzle" if "block_configs" in d else "nemotron_h_moe" if "num_experts_per_tok" in d else kind
    fam = FAMILIES.get(kind)
    if fam is None:
        fam = Family()
    if fam.transformers != transformers.__version__:
        print(f"warning: {kind}'s goldens use transformers {fam.transformers}; this is {transformers.__version__}")
    if fam.config:
        cfg = fam.config(d)
    else:
        d = {k: v for k, v in d.items() if k not in ("quantization_config", "auto_map")}
        cfg = AutoConfig.for_model(**d)
        cfg.torch_dtype = torch.float32
    cfg._attn_implementation = "eager"
    # transformers 5 runs experts through grouped matmuls unless told to loop over them.
    cfg._experts_implementation = "eager"
    ffn = getattr(cfg, "ffn_config", None)  # DBRX keeps its experts' sizes there
    if not hasattr(cfg, "num_experts"):
        cfg.num_experts = getattr(cfg, "num_local_experts", None) or getattr(cfg, "n_routed_experts", None) or ffn.moe_num_experts
    if ffn is not None and not hasattr(cfg, "num_experts_per_tok"):
        cfg.num_experts_per_tok = ffn.moe_top_k
    return fam, cfg


def read_config(path):
    with open(os.path.join(path, "config.json") if os.path.isdir(path) else path) as f:
        return json.load(f)


def make_model(fam, cfg):
    return fam.model(cfg) if fam.model else AutoModelForCausalLM.from_config(cfg)


def rebuild_meta_buffers(model, cfg):
    """Buffers built on the meta device hold no values; rotary embeddings are rebuilt on the CPU."""
    for path, mod in list(model.named_modules()):
        if any(b.is_meta for b in mod.buffers(recurse=False)) and "Rotary" in type(mod).__name__:
            parent, _, attr = path.rpartition(".")
            if hasattr(mod, "base") and not hasattr(mod, "config"):
                # Older modeling code (DBRX, Grok-1, Arctic) builds it from sizes.
                new = type(mod)(mod.dim, max_position_embeddings=mod.max_position_embeddings, base=mod.base)
            else:
                new = type(mod)(config=getattr(mod, "config", None) or cfg)
            setattr(model.get_submodule(parent) if parent else model, attr, new)


def build_gguf(paths, config):
    """transformers' model for the config, filled from the GGUF; the experts stay quantized."""
    fam, cfg = family_config(read_config(config))
    g = Gguf(paths)
    with torch.device("meta"):
        model = make_model(fam, cfg)
    containers = {n: m for n, m in model.named_modules() if n.endswith(".experts")}
    state, unmapped = {}, []
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if any(name.startswith(c + ".") for c in containers) or "rotary" in name or name.startswith("model.visual"):
            continue
        gname = g.name(fam.rename(name))
        x = g(gname) if gname else None
        if fam.undo:
            x = fam.undo(g, cfg, name, x)
        if x is None and name == "lm_head.weight" and getattr(cfg, "tie_word_embeddings", False):
            x = g("token_embd.weight")
        if x is None:
            unmapped.append(name)
            continue
        state[name] = x.reshape(p.shape).contiguous()
    if fam.patch is None and unmapped:
        sys.exit(f"weights not mapped: {unmapped[:8]}")
    model.load_state_dict(state, strict=False, assign=True)
    # Tied embeddings (ERNIE 4.5, Hunyuan): the GGUF has no output.weight, and assign= broke the tie.
    head = model.get_output_embeddings()
    if getattr(cfg, "tie_word_embeddings", False) and head is not None and head.weight.is_meta:
        head.weight = model.get_input_embeddings().weight
    for path, box in containers.items():
        l = layer_of(path + ".")
        if isinstance(box, torch.nn.ModuleList):
            for e, mlp in enumerate(box):
                for proj, lin in list(mlp.named_children()):
                    if not isinstance(lin, torch.nn.Linear):
                        continue
                    gname = g.name(fam.rename(f"{path}.{proj}.weight"))
                    get = lambda gname=gname, e=e: g.expert(gname, e)  # noqa: E731
                    setattr(mlp, proj, LazyExpertLinear(get, lin.out_features))
            continue
        for part in list(box._parameters):
            n = box._parameters[part].shape[0]
            del box._parameters[part]
            setattr(box, part, LazyStack(n, lambda e, part=part, l=l: fam.experts(g, cfg, l, part, e)))
    if fam.patch:
        fam.patch(g, cfg, model)
    rebuild_meta_buffers(model, cfg)
    meta = [n for n, x in list(model.named_parameters()) + list(model.named_buffers()) if x.is_meta]
    if meta:
        sys.exit(f"tensors left unfilled: {meta[:8]}")
    return model.eval(), cfg, fam


def ffn_of(layer):
    """A layer's feed-forward block: its mlp, Llama 4's feed_forward, or Nemotron-H's mixer (TASK-50), which is one of four kinds."""
    return getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None) or layer.mixer


def record_gate(model, cfg, prompts, gen, choice):
    """Goldens for transformers 5 families whose mlp.gate returns (logits, weights, choices): each layer's
    output, each sparse layer's choices, and the smallest gap in the family's choice scores."""
    layers = model.model.layers
    moe = {l: ffn_of(layers[l]) for l in range(cfg.num_hidden_layers)}
    sparse = [l for l in moe if hasattr(moe[l], "gate")]
    # Hunyuan's config gives top-k per layer, its gate one number; Bolt's layers differ in expert count.
    k = moe[sparse[0]].gate.top_k if sparse else 0
    experts = max((moe[l].gate.num_experts for l in sparse), default=0)
    out = {"config": torch.tensor([len(prompts), cfg.num_hidden_layers, experts, k,
                                   cfg.hidden_size, cfg.vocab_size], dtype=torch.int32)}
    seen = {"on": False}
    gaps = []

    def gap_of(logits, mlp, rows):
        s = torch.topk(choice(logits[rows], mlp), k + 1, dim=-1).values
        return float((s[..., k - 1] - s[..., k]).min())

    def on_gate(l):
        def hook(mod, args, res):
            mlp = moe[l]
            if seen["on"]:
                seen[("idx", l)] = res[2].clone()
                seen["gap"] = min(seen.get("gap", float("inf")), gap_of(res[0], mlp, slice(None)))
            elif seen.get("gen"):
                g_now = gap_of(res[0], mlp, slice(-1, None))
                if l == sparse[0]:
                    gaps.append(g_now)
                else:
                    gaps[-1] = min(gaps[-1], g_now)
        return hook

    def on_layer(l):
        def hook(_mod, _args, res):
            if seen["on"]:
                seen[("hidden", l)] = (res[0] if isinstance(res, tuple) else res)[0].clone()
        return hook

    hooks = [moe[l].gate.register_forward_hook(on_gate(l)) for l in sparse]
    hooks += [layers[l].register_forward_hook(on_layer(l)) for l in range(cfg.num_hidden_layers)]
    with torch.no_grad():
        for p, ids in enumerate(prompts):
            seen["on"] = True
            res = model(torch.tensor([ids]), use_cache=False)
            seen["on"] = False
            out[f"prompt{p}.tokens"] = torch.tensor(ids, dtype=torch.int32)
            out[f"prompt{p}.logits"] = res.logits[0].contiguous()
            for l in range(cfg.num_hidden_layers):
                out[f"prompt{p}.layer{l}.hidden"] = seen[("hidden", l)].contiguous()
                if l in sparse:
                    out[f"prompt{p}.layer{l}.topk_idx"] = torch.sort(seen[("idx", l)], dim=-1).values.to(torch.int32).contiguous()
            if gen:
                gaps.clear()
                seen["gen"] = True
                g = model.generate(torch.tensor([ids]), max_new_tokens=gen, min_new_tokens=gen, do_sample=False,
                                   eos_token_id=None, pad_token_id=0, output_logits=True, return_dict_in_generate=True)
                seen["gen"] = False
                out[f"prompt{p}.gen_tokens"] = g.sequences[0, len(ids):].to(torch.int32).contiguous()
                out[f"prompt{p}.gen_logits"] = torch.cat([x.float() for x in g.logits]).contiguous()
                if sparse and len(gaps) != gen:
                    sys.exit(f"recorded {len(gaps)} router gaps for {gen} generated steps")
                if sparse:
                    out[f"prompt{p}.gen_gaps"] = torch.tensor(gaps, dtype=torch.float32)
    for h in hooks:
        h.remove()
    return out, seen.get("gap", float("inf"))


def record_with(fam, model, cfg, prompts, gen):
    if callable(fam.record):
        return record_gate(model, cfg, prompts, gen, fam.record)
    if fam.record == "deepseek":
        from ref_deepseek import record as rec
    elif fam.record == "qwen38":
        from ref_qwen38 import record as rec
    elif fam.record == "glm53":
        from ref_glm53 import record as rec
    elif fam.record == "longcat":
        rec = record_longcat
    elif fam.record == "nocache":
        rec = record_nocache
    elif fam.record == "olmoe" or "output_router_logits" in inspect.signature(model.forward).parameters:
        rec = record
    else:
        # No router logits to report: a sigmoid router whose gate returns its choices, as DeepSeek's does.
        from ref_deepseek import record as rec
    return rec(model, cfg, prompts, gen)


TINY_SEED = 20261205
TINY_PROMPTS = [[3, 17, 200, 45, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                [250, 128, 64, 32, 16, 8, 4]]
TINY_GENERATE = 16
# Sizes for keys a real config may have; a key the real config lacks is not added.
TINY_SIZES = dict(vocab_size=256, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                  shared_expert_intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                  num_experts=8, num_local_experts=8, n_routed_experts=8, num_experts_per_tok=2, experts_per_token=2,
                  max_position_embeddings=64, linear_num_key_heads=2, linear_num_value_heads=4,
                  linear_key_head_dim=32, linear_value_head_dim=32, q_lora_rank=64, kv_lora_rank=32)
# Special tokens moved inside the tiny vocabulary.
TOKEN_IDS = dict(pad_token_id=0, bos_token_id=1, eos_token_id=2, image_token_id=252, video_token_id=253,
                 vision_start_token_id=254, vision_end_token_id=255)


# TASK-47: --tiny --gpu gives the families with GPU kernels the head sizes those kernels take.
GPU_SIZES = {
    "qwen3_moe": dict(head_dim=128),
    "qwen3_5_moe": dict(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128),
    "qwen4_exp": dict(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128, indexer_head_dim=64),
    "qwen3_next": dict(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128),
    # Chunks of one GPU tile, which the generated tokens cross.
    "llama4": dict(head_dim=128, attention_chunk_size=32),
    # TASK-54: KDA heads whose low-rank projections the GPU's matmuls take.
    "glm5_next": dict(linear_attn_config=dict(num_heads=4, head_dim=32)),
}


def shrink(d, fam, extra=None):
    """The real config with tiny sizes, keeping `fam.keep` of its layers (or the first two) and so its layer mix."""
    d = json.loads(json.dumps(d))
    text = d.get("text_config", d)
    # DBRX's name, and LongCat's count of layers that are two blocks each.
    count = next((c for c in ("n_layers", "num_hidden_layers", "num_layers") if c in text), "num_hidden_layers")
    # Bolt's config gives its layer count only as the length of its layer list.
    n = text[count] if count in text else len(text["layers_block_type"])
    keep = fam.keep or list(range(n))[:2]
    def layers(c):
        for key, v in list(c.items()):
            if isinstance(v, dict):
                layers(v)
            elif isinstance(v, list) and len(v) == n:
                c[key] = [v[i] for i in keep]
            elif isinstance(v, list) and key.endswith(("layers", "layer_ids")) and all(isinstance(i, int) for i in v):
                c[key] = [keep.index(i) for i in v if i in keep]  # layer indices, renumbered
            elif key in TINY_SIZES and v is not None:
                c[key] = TINY_SIZES[key]

    layers(text)
    for key, v in list(fam.tiny.items()) + list((extra or {}).items()):
        if isinstance(v, dict) and isinstance(text.get(key), dict):
            text[key].update(v)
        else:
            text[key] = v
    text[count] = len(keep)
    for c in (d, text):
        for key, v in TOKEN_IDS.items():
            if key in c:
                c[key] = v
        for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
            if key in c:
                c[key] = 0
        c.pop("quantization_config", None)
        c.pop("auto_map", None)
    return d


def tiny_init(model, seed):
    """Seeded weights at scales that keep activations near one and router choices clear-cut."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if p.dim() >= 2 and not name.endswith("conv1d.weight"):
                router = re.search(r"(mlp\.gate|router)\.weight$", name)
                p.copy_(r * ((4.0 if router else 1.0) / p.shape[-1] ** 0.5))
            elif re.search(r"norm", name):
                p.copy_(p + 0.1 * r)
            elif name.endswith("bias"):
                p.copy_(0.2 * r)
            else:
                p.copy_(p + 0.1 * r)


SHIM = r'''
import sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(1, sys.argv[1] + "/gguf-py")
import convert_hf_to_gguf as conv

def tiny_vocab(self):
    # A byte-level vocabulary of 256 tokens: tiny models take token ids, not text.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    toks = [chr(c) for _, c in sorted(zip(bs, cs))]
    self.gguf_writer.add_tokenizer_model("gpt2")
    self.gguf_writer.add_tokenizer_pre("default")
    self.gguf_writer.add_token_list(toks)
    self.gguf_writer.add_token_types([1] * 256)
    self.gguf_writer.add_token_merges([])

# Older converters (the LongCat fork's) pick the class through ModelBase.
old = not hasattr(conv, "get_model_class")
pick = conv.ModelBase.from_model_architecture if old else conv.get_model_class

def per_layer_experts(inner):
    # TASK-50: a puzzle model's MoE layers each have their own expert count; the converter merges by one.
    def modify(self, data, name, bid):
        blocks = self.hparams.get("block_configs") or []
        own = blocks[bid].get("n_routed_experts") if bid is not None and bid < len(blocks) else None
        if own is None:
            yield from inner(self, data, name, bid)
            return
        keep = self.hparams["n_routed_experts"]
        self.hparams["n_routed_experts"] = own
        try:
            yield from inner(self, data, name, bid)
        finally:
            self.hparams["n_routed_experts"] = keep
    return modify

def tiny_class(*args, **kwargs):
    cls = pick(*args, **kwargs)
    # A wrapper class (Mistral 3's) hands the work to a nested class, which needs the same changes.
    for c in [cls] + [v for v in vars(cls).values() if isinstance(v, type) and hasattr(v, "set_vocab")]:
        c.set_vocab = tiny_vocab
        c.no_mtp = True  # tiny models have no multi-token prediction layers
    if "Puzzle" in cls.__name__:
        cls.modify_tensors = per_layer_experts(cls.modify_tensors)
    if cls.__name__ == "Llama4Model":
        cls.set_gguf_parameters = llama4_keys(cls.set_gguf_parameters)
    if cls.__name__ == "LongcatFlashNgramModel":
        cls.set_gguf_parameters = longcat_keys(cls.set_gguf_parameters)
    if cls.__name__ == "MiniMaxText01Model":
        cls._get_suppress_tokens = lambda self: None  # it reads the real tokenizer and shards
    return cls

def longcat_keys(inner):
    # TASK-53: the fork writes n-gram keys for every model, which plain LongCat-Flash lacks, and Lite's
    # n-grams start over after the end-of-text token, which the tiny vocabulary leaves out.
    def params(self):
        if self.hparams.get("emb_neighbor_num") is None:
            for k in ("emb_neighbor_num", "emb_split_num", "ngram_vocab_size_ratio"):
                self.hparams[k] = 0
            w = self.gguf_writer
            w.add_ngram_neighbor_num = w.add_ngram_split_num = w.add_ngram_vocab_size_ratio = lambda value: None
        else:
            self.gguf_writer.add_eos_token_id(self.hparams["eos_token_id"])
        inner(self)
    return params

def llama4_keys(inner):
    # TASK-51: llama.cpp's Llama 4 files leave out the chunk and the query scale, which tiny models shrink.
    def params(self):
        inner(self)
        self.gguf_writer.add_sliding_window(self.hparams["attention_chunk_size"])
        self.gguf_writer.add_attn_temperature_length(self.hparams["floor_scale"])
        self.gguf_writer.add_attn_temperature_scale(self.hparams["attn_scale"])
    return params

if old:
    conv.ModelBase.from_model_architecture = staticmethod(tiny_class)
else:
    conv.get_model_class = tiny_class
sys.argv = ["convert_hf_to_gguf.py"] + sys.argv[2:]
conv.main()
'''


def convert(llama_cpp, hf_dir, out, outtype, python):
    """llama.cpp's convert_hf_to_gguf.py, run as a tool in its own process, with a tiny vocabulary."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(SHIM)
    try:
        r = subprocess.run([python, f.name, llama_cpp, hf_dir, "--outfile", out, "--outtype", outtype],
                           capture_output=True, text=True)
    finally:
        os.unlink(f.name)
    if r.returncode:
        sys.exit(f"convert_hf_to_gguf.py failed:\n{r.stderr[-4000:]}")


def tiny_stem(kind, gpu):
    return f"{kind}_gpu" if gpu else f"{kind}_conv"


def make_tiny(kind, llama_cpp, out_dir, python, gpu=False):
    """Writes OUT_DIR/{kind}_conv.{gguf,tfref} ({kind}_gpu with `gpu`); returns the smallest router gap and the loader's worst error."""
    real = read_config(os.path.join(HERE, "configs", f"{kind}.json"))
    # A second config of a family (glm4_moe_47 for GLM-4.7) takes its model_type's entry.
    fam = FAMILIES.get(kind) or FAMILIES.get(real.get("model_type", "")) or Family()
    if gpu and kind not in GPU_SIZES:
        sys.exit(f"--gpu: no GPU sizes for {kind} (only {', '.join(GPU_SIZES)})")
    d = shrink(real, fam, GPU_SIZES[kind] if gpu else None)
    _, cfg = family_config(d)
    torch.manual_seed(TINY_SEED)
    model = make_model(fam, cfg).float().eval()
    tiny_init(model, TINY_SEED)
    if fam.tiny_bias:
        g = torch.Generator().manual_seed(TINY_SEED + 1)
        with torch.no_grad():
            for name, b in model.named_buffers():
                if name.endswith(("e_score_correction_bias", "gate.expert_bias")):
                    b.copy_(0.2 * torch.randn(b.shape, generator=g))
    stem = os.path.join(out_dir, tiny_stem(kind, gpu))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # Windows keeps mapped GGUFs
        hf = os.path.join(tmp, "hf")
        if fam.save:
            fam.save(model, hf, d)
        else:
            model.save_pretrained(hf)
            with open(os.path.join(hf, "config.json"), "w") as f:
                json.dump(d, f, indent=1)
        # The loader first: an f32 conversion must load back to the saved weights.
        convert(llama_cpp, hf, os.path.join(tmp, "f32.gguf"), "f32", python)
        back, _, _ = build_gguf([os.path.join(tmp, "f32.gguf")], hf)
        err = loader_error(model, back, fam, cfg)
        convert(llama_cpp, hf, stem + ".gguf", "q8_0", python)
        with open(stem + ".config.json", "w") as f:
            json.dump(d, f, indent=1)
            f.write("\n")
    golden, cfg, fam = build_gguf([stem + ".gguf"], stem + ".config.json")
    out, gap = record_with(fam, golden, cfg, TINY_PROMPTS, TINY_GENERATE)
    with open(stem + ".tfref", "wb") as f:
        f.write(serialize(out))
    return gap, err


def loader_error(want, got, fam, cfg):
    """The largest difference between the saved model's weights and the ones loaded from the GGUF, experts included."""
    worst = 0.0
    have = dict(got.named_parameters())
    have.update(got.named_buffers())
    for name, p in want.named_parameters():
        if name.startswith("model.visual"):
            continue
        path, _, part = name.rpartition(".")
        box = got.get_submodule(path)
        if hasattr(box, "full"):
            x = box.full(part)
        elif type(box).__name__ == "LazyRows":
            x = torch.from_numpy(np.array(box.rows(np.arange(p.shape[0])), dtype=np.float32))
        elif name in have:
            x = have[name]
        else:
            if isinstance(getattr(box, part, None), LazyStack):
                x = torch.stack([getattr(box, part)[e] for e in range(p.shape[0])])
            elif isinstance(box, LazyExpertLinear):
                x = box.get()
            else:
                sys.exit(f"loader check: {name} was not loaded")
        if x.shape != p.shape:
            sys.exit(f"loader check: {name} has shape {tuple(x.shape)}, want {tuple(p.shape)}")
        err = float((x.detach().float() - p.detach().float()).abs().max()) if p.numel() else 0.0
        if err > 1e-5 * max(1.0, float(p.detach().abs().max())):
            sys.exit(f"loader check: {name} differs from the saved weights by {err:.3e}")
        worst = max(worst, err)
    return worst


def tiny_main(args):
    import hashlib

    if not args.llama_cpp:
        sys.exit("--tiny needs --llama-cpp, a llama.cpp checkout (its convert_hf_to_gguf.py and gguf-py)")
    names = [f"{tiny_stem(args.tiny, args.gpu)}{ext}" for ext in (".gguf", ".tfref", ".config.json")]
    digest = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
    if not args.check:
        gap, err = make_tiny(args.tiny, args.llama_cpp, args.out_dir, args.convert_python, args.gpu)
        for n in names:
            print(f"wrote {os.path.join(args.out_dir, n)} ({os.path.getsize(os.path.join(args.out_dir, n))} bytes)")
        print(f"loader check: f32 conversion loads back within {err:.2e}")
        print(f"smallest gap between the k-th and (k+1)-th router choice: {gap:.2e}")
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        make_tiny(args.tiny, args.llama_cpp, tmp, args.convert_python, args.gpu)
        bad = [n for n in names if digest(os.path.join(tmp, n)) != digest(os.path.join(args.out_dir, n))]
    if bad:
        sys.exit(f"MISMATCH: {', '.join(bad)} differ from a fresh run")
    print(f"OK: {', '.join(names)} match a fresh run")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="a checkpoint folder")
    ap.add_argument("--gguf", nargs="+", help="a GGUF model (all its parts)")
    ap.add_argument("--config", help="config.json, or its folder, for --gguf")
    ap.add_argument("--tokenizer", help="tokenizer.json for --gguf")
    ap.add_argument("--prompts-from", help="take the prompts' token ids from this golden")
    ap.add_argument("--out")
    ap.add_argument("--generate", type=int, default=0, help="also record this many tokens of greedy generate()")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tiny", help="make a tiny model of this family (a model_type in FAMILIES)")
    ap.add_argument("--llama-cpp", help="llama.cpp checkout for --tiny")
    ap.add_argument("--out-dir", default=GOLDEN_DIR)
    # transformers 5 renames some config values (Qwen3.8's full_attention layers) that the converter reads.
    ap.add_argument("--convert-python", default=sys.executable,
                    help="Python for the converter, with the transformers llama.cpp pins (4.57)")
    ap.add_argument("--check", action="store_true", help="with --tiny, compare a fresh run with OUT_DIR's files")
    ap.add_argument("--gpu", action="store_true", help="with --tiny, the GPU kernels' head sizes (TASK-47), as KIND_gpu")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    if args.tiny:
        return tiny_main(args)
    if not args.out:
        sys.exit("--out is needed")
    tok = None
    if args.gguf:
        model, cfg, fam = build_gguf(args.gguf, args.config)
        if args.prompts_from:
            with open(args.prompts_from, "rb") as f:
                ref = parse(f.read())
            prompts = [ref[f"prompt{p}.tokens"].tolist() for p in range(int(ref["config"][0]))]
        else:
            tok = Tokenizer.from_file(args.tokenizer)
            prompts = [tok.encode(text, add_special_tokens=False).ids for text in PROMPTS]
        out, gap = record_with(fam, model, cfg, prompts, args.generate)
    else:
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
        shown = repr(tok.decode([top1[-1]])) if tok else top1[-1]
        print(f"prompt {p}: {len(ids)} tokens; next token after the prompt: {shown}")
        if args.generate and tok:
            print(f"  greedy: {tok.decode(ids + out[f'prompt{p}.gen_tokens'].tolist())!r}")
    print(f"smallest gap between the k-th and (k+1)-th router choice: {gap:.2e}")
    with open(args.out, "wb") as f:
        f.write(serialize(out))
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes, {len(out)} tensors)")


if __name__ == "__main__":
    main()
