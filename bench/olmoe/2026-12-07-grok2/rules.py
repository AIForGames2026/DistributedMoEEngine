# TASK-60: how far the tiny Grok-2's logits move when the reference drops one of Grok-2's rules.
import sys
import torch
sys.path.insert(0, sys.argv[1] + "/tools/ref")
import ref_grok2 as r
from ref_hf import TINY_PROMPTS, build_gguf
import torch.nn.functional as F
stem = sys.argv[1] + "/tests/golden/grok-2_conv"
def logits(change=None):
    m, cfg, _ = build_gguf([stem + ".gguf"], stem + ".config.json")
    if change:
        change(m, cfg)
    with torch.no_grad():
        return m(torch.tensor([TINY_PROMPTS[1]])).logits[0]
base = logits()
def setc(k, v):
    return lambda m, c: setattr(c, k, v)
def gates(m, c):
    for l in m.model.layers:
        l.ffn.gate.cap = 0
def dense(m, c):
    for l in m.model.layers:
        l.ffn.shared_expert.forward = lambda x: torch.zeros_like(x)
for name, ch in {"attention cap": setc("attn_logit_softcapping", 0), "growth with position": setc("attn_temperature_len", 1000),
                 "router cap": gates, "final cap": setc("final_logit_softcapping", 0), "dense block": dense}.items():
    print(f"without the {name}: logits move by up to {float((logits(ch) - base).abs().max()):.2e}")
keep = F.gelu
F.gelu = lambda x, approximate="none": keep(x)
print(f"exact GELU in the experts: {float((logits() - base).abs().max()):.2e}")
F.gelu = lambda x, approximate="none": keep(x, approximate="tanh")
print(f"approximate GELU in the dense block: {float((logits() - base).abs().max()):.2e}")
F.gelu = keep
fr = r.frequencies
r.frequencies = lambda c, y=False: fr(c, True)
print(f"llama.cpp's YaRN: {float((logits() - base).abs().max()):.2e}")
