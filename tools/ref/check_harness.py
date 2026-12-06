#!/usr/bin/env python3
"""TASK-46: checks ref_hf.py's GGUF loader against the per-family reference scripts. For each
family, loads that script's tiny GGUF through ref_hf.py with the script's own tiny config,
records the same prompts, and compares every tensor with the script's golden: integer
tensors (tokens, expert choices, pools) must match exactly, logits within --tol, and other
float tensors within --tol-other.
Also compares two goldens of one real model (--real A.tfref B.tfref).

  python check_harness.py olmoe qwen3 ...      (5.23-only families need transformers 5.23)
  python check_harness.py --real A.tfref B.tfref
"""
import argparse
import importlib
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_hf  # noqa: E402
from ref_moe import parse  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "golden")
# Script, its config class, the attribute holding rope scaling (if any), and its tiny stem.
SCRIPTS = {
    "olmoe": ("ref_olmoe", "OlmoeConfig", None, "olmoe_tiny"),
    "qwen3": ("ref_qwen3", "Qwen3MoeConfig", "TINY_YARN", "qwen3_tiny"),
    "qwen2moe": ("ref_qwen2moe", "Qwen2MoeConfig", None, "qwen2moe_tiny"),
    "mixtral": ("ref_mixtral", "MixtralConfig", None, "mixtral_tiny"),
    "deepseek": ("ref_deepseek", "DeepseekV3Config", "TINY_YARN", "deepseek_tiny"),
    "gptoss": ("ref_gptoss", "GptOssConfig", "TINY_YARN", "gptoss_tiny"),
    "qwen35": ("ref_qwen35", "Qwen3_5MoeTextConfig", None, "qwen35_tiny"),
    "qwen38": ("ref_qwen38", "Qwen4ExpTextConfig", None, "qwen38_tiny"),
    "glm53": ("ref_glm53", "Glm5NextTextConfig", None, "glm53_tiny"),
}


def compare(a, b, tol, tol_other):
    """Worst differences between two goldens over the tensors both hold, and the failures: logits
    beyond `tol`, other floats (hidden states, router weights and gaps) beyond `tol_other`."""
    worst = {}
    bad = []
    for name, x in a.items():
        if name not in b:
            continue
        y = b[name]
        kind = name.split(".")[-1]
        if x.shape != y.shape:
            bad.append(f"{name}: shape {tuple(x.shape)} against {tuple(y.shape)}")
            continue
        if x.dtype == torch.int32:
            if not torch.equal(x, y):
                diff = int((x != y).sum())
                bad.append(f"{name}: {diff} of {x.numel()} differ")
            continue
        err = float((x - y).abs().max()) if x.numel() else 0.0
        worst[kind] = max(worst.get(kind, 0.0), err)
        if err > (tol if kind in ("logits", "gen_logits") else tol_other):
            bad.append(f"{name}: off by {err:.3e}")
    missing = sorted(set(a) - set(b))
    return worst, bad, missing


def check_tiny(fam, tol, tol_other):
    script, cls, yarn, stem = SCRIPTS[fam]
    mod = importlib.import_module(script)
    import transformers

    cfg = getattr(transformers, cls)(**mod.TINY)
    if yarn:
        cfg.rope_scaling = dict(getattr(mod, yarn))
    d = cfg.to_dict()
    if fam == "glm53":
        d = {"model_type": "glm5_next", "text_config": d}
    path = os.path.join(GOLDEN, stem + ".gguf")
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = os.path.join(tmp, "config.json")
        with open(cfg_path, "w") as f:
            json.dump(d, f)
        model, cfg, kind = ref_hf.build_gguf([path], cfg_path)
        out, _ = ref_hf.record_with(kind, model, cfg, mod.TINY_PROMPTS, mod.TINY_GENERATE)
        # The script's own loader on the same file and machine, which rules out the platform's rounding.
        args = {"qwen3": (path, cfg_path, None), "qwen38": ([path], cfg_path), "glm53": ([path], cfg_path, False)}
        smodel, scfg = mod.build(*args.get(fam, (path, cfg_path)))
        here, _ = mod.record(smodel, scfg, mod.TINY_PROMPTS, mod.TINY_GENERATE)
    with open(os.path.join(GOLDEN, stem + ".tfref"), "rb") as f:
        want = parse(f.read())
    return compare(want, out, tol, tol_other), compare(here, out, tol, tol_other)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("families", nargs="*")
    ap.add_argument("--real", nargs=2, metavar=("WANT", "GOT"))
    ap.add_argument("--tol", type=float, default=1e-5, help="for logits (TASK-46's bar on tiny models)")
    ap.add_argument("--tol-other", type=float, default=1e-4, help="for other floats (the engine's own bar for hidden states)")
    args = ap.parse_args()
    torch.manual_seed(0)
    failed = False
    runs = [(f, None) for f in args.families] + ([("real", args.real)] if args.real else [])
    for fam, files in runs:
        if files:
            a, b = (parse(open(p, "rb").read()) for p in files)
            results = [("against the first", compare(a, b, args.tol, args.tol_other))]
        else:
            golden, here = check_tiny(fam, args.tol, args.tol_other)
            results = [("against the golden", golden), ("against the script here", here)]
        for what, (worst, bad, missing) in results:
            shown = ", ".join(f"{k} {v:.2e}" for k, v in sorted(worst.items()))
            print(f"{fam} {what}: {'FAIL' if bad else 'OK'}; worst {shown}")
            if missing:
                print(f"  not recorded by the harness: {missing[:6]}{' ...' if len(missing) > 6 else ''}")
            for line in bad[:10]:
                print(f"  {line}")
            failed |= bool(bad)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
