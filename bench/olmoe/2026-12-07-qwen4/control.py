"""TASK-61: the Qwen4 reference against itself, to see how far rounding alone moves it.
Usage: control.py REF_DIR THREADS NOISE GOLDEN GGUF1 GGUF2 CONFIG [OUT]
Reruns the golden's prompts with THREADS threads and the embeddings multiplied by 1 + NOISE * a normal value, and saves the
result as a golden in OUT."""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ref_qwen38 as ref  # noqa: E402
from ref_moe import parse, serialize  # noqa: E402

torch.set_num_threads(int(sys.argv[2]))
noise = float(sys.argv[3])
gold = parse(open(sys.argv[4], "rb").read())
model, cfg = ref.build(sys.argv[5:7], sys.argv[7])
if noise:
    w = model.model.embed_tokens.weight
    with torch.no_grad():
        model.model.embed_tokens.weight = torch.nn.Parameter(w * (1 + noise * torch.randn(w.shape, generator=torch.Generator().manual_seed(1))))
P = 4
ids = [np.asarray(gold[f"prompt{p}.tokens"]).tolist() for p in range(P)]
out, _ = ref.record(model, cfg, ids, 0, [None] * (P - 1) + [32])
if len(sys.argv) > 8:
    with open(sys.argv[8], "wb") as f:
        f.write(serialize(out))
for p in range(P):
    same = total = blocks = btotal = 0
    for l in range(cfg.num_hidden_layers):
        a, b = (np.asarray(x[f"prompt{p}.layer{l}.topk_idx"]) for x in (gold, out))
        s = sum(len(np.intersect1d(i, j)) for i, j in zip(a, b))
        same, total = same + s, total + a.size
        if p == P - 1 and l < 4:
            print(f"prompt {p}, layer {l}: {a.size - s} of {a.size} expert choices differ")
        k = f"prompt{p}.layer{l}.qsa_blocks"
        if k in gold:
            a, b = np.asarray(gold[k]), np.asarray(out[k])
            s = sum(len(np.intersect1d(i, j)) for i, j in zip(a, b))
            print(f"prompt {p}, layer {l}: QSA blocks {s}/{a.size} same")
            blocks, btotal = blocks + s, btotal + a.size
    x, y = (np.asarray(g[f"prompt{p}.logits"]) for g in (gold, out))
    print(f"prompt {p}: experts {same}/{total} ({100 * same / total:.3f}%), QSA blocks {100 * blocks / max(btotal, 1):.3f}%, "
          f"logits {np.abs(x - y).max():.2e}, top-1 {(x.argmax(-1) == y.argmax(-1)).sum()}/{len(x)}", flush=True)
