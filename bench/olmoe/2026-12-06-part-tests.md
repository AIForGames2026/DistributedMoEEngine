# Part tests across CPU and GPU (2026-12-06)

TASK-47. Every part of every family is now checked on its own against transformers' own module, on the CPU in `zig build test` and on the GPU in a new `zig build parts-gpu -Dgpu=true` step. GPU parts are also checked against the CPU and run twice to check they repeat. A small regex engine now takes pre-tokenizer patterns that no hand-written splitter has, so a new pattern needs one table row, or none when it comes from a tokenizer.json. All of it passes on Windows, in WSL2 and on gx10-02 (GB10), and on the desktop's RTX 5070 Ti.

## How the part tests work

- **Fixtures:** `tools/ref/ref_parts.py` builds each family's tiny transformers model from its committed converter GGUF (`tests/golden/{kind}_conv.gguf`, TASK-46). It runs 24 seeded random tokens through it and hooks each layer's attention (or linear attention), feed-forward block, router, experts and shared expert. It saves each part's input and output, plus the router's expert choices and weights, to `tests/golden/{kind}_conv.parts.tfref` (1.3 MB for all 12).
- **The engine side:** `src/parts.zig` runs the engine on the same tokens. The layer dump hook (now writable) swaps the fixture's input into each part, so each part is compared on exactly transformers' input, and an error in one part does not carry into the next.
- **Three schedules:** the 24 tokens as one step, as 23 then a 1-token decode against the cache, and as chunks of 5, 8 and 11. So the cache paths are checked too, not just a single prefill.
- **What is compared, per layer:**
  - attention
  - a dense block (DeepSeek's and GLM's first layers)
  - the router's expert choices, which must be identical, and its weights where transformers exposes them (DeepSeek, gpt-oss, Qwen3.5, Qwen3.8, GLM). For the 4.57 families, the weights are checked through the routed experts' sum.
  - the routed experts' sum
  - the shared expert, with its gate
  - the whole feed-forward block
- **Tolerance:** the worst absolute error over the larger of 1 and the reference's largest magnitude, 2e-5 for attention and feed-forward parts, 1e-5 for router weights. `TF_PARTS_REPORT=1` prints every comparison.

### Which family covers which part

| Part | Families |
|---|---|
| GQA attention with QK norm | Qwen3-MoE, Qwen3.5, Qwen3.8, OLMoE (its norm is over all heads) |
| Attention gate | Qwen3.5, Qwen3.8 |
| Attention biases, sinks and sliding window | gpt-oss |
| Plain GQA with biases | Qwen2-MoE |
| Gated DeltaNet | Qwen3.5, Qwen3.8 |
| Qwen3.8's indexed (QSA) attention | Qwen3.8 |
| KDA and MLA with the DSA indexer | GLM-5.3-Flash |
| MLA | DeepSeek V3 |
| Softmax router | OLMoE, Qwen2-MoE, Qwen3-MoE, Mixtral, gpt-oss, Qwen3.5, Qwen3.8 |
| Sigmoid router with groups and bias | DeepSeek V3, GLM-5.3-Flash |
| Experts | all 9 |
| Shared experts (gated or not) | Qwen2-MoE, DeepSeek V3, Qwen3.5, Qwen3.8, GLM-5.3-Flash |

## CPU against transformers

342 comparisons, all passing. The worst error per part over the three schedules ([cpu-windows.log](2026-12-06-part-tests/logs/cpu-windows.log)):

| Family | Attention | Dense block | Router weights | Routed | Shared | Feed-forward |
|---|---|---|---|---|---|---|
| OLMoE | 3.98e-7 | | same choices | 5.51e-7 | | 5.51e-7 |
| Qwen2-MoE | 3.13e-7 | | same choices | 5.86e-7 | 4.16e-7 | 5.56e-7 |
| Qwen3-MoE | 3.10e-7 | | same choices | 4.65e-7 | | 4.65e-7 |
| Mixtral | 3.78e-7 | | same choices | 5.79e-7 | | 5.79e-7 |
| DeepSeek V3 | **6.59e-6** | 4.31e-7 | 1.79e-7 | 2.94e-7 | 4.18e-7 | 3.80e-7 |
| gpt-oss | 5.34e-7 | | 4.77e-7 | 4.59e-7 | | 4.59e-7 |
| Qwen3.5 | 1.24e-6 | | 7.15e-7 | 7.10e-7 | 4.69e-7 | 6.71e-7 |
| Qwen3.8 | 5.26e-7 | | 3.28e-7 | 2.68e-7 | 1.27e-7 | 2.68e-7 |
| GLM-5.3-Flash | 6.93e-7 | 3.58e-7 | 2.38e-7 | 5.04e-7 | 3.71e-7 | 5.18e-7 |

DeepSeek's MLA is the largest, at a third of the tolerance.

## GPU

The tiny converter models have head sizes the attention kernels do not take (they take 128 and 256), so `ref_hf.py --tiny KIND --gpu` makes three more tiny models with GPU-sized heads: `qwen3_moe_gpu` (head 128), `qwen3_5_moe_gpu` (head 256, linear heads 128) and `qwen4_exp_gpu` (the same, with a 64-wide indexer). Their goldens and part fixtures are committed beside the others (5.1 MB). `gpu.attention()` now declines head sizes it has no kernel for, where it used to fail, so those models fall back to the CPU as intended.

`src/parts_gpu.zig` runs each of the 12 models once on the CPU, then twice on the GPU. It checks:

- **Kernels reached:** counters in `gpu.zig` must show that each model reached the kernels its parts have, so a part cannot pass by quietly running on the CPU.
- **Against transformers:** at 5 times the CPU tolerances.
- **Against the CPU:** within 1e-4.
- **Repeatability:** a part whose two runs differ is reported, not failed.

Logs: [gpu-5070ti.log](2026-12-06-part-tests/logs/gpu-5070ti.log), [gpu-gb10.log](2026-12-06-part-tests/logs/gpu-gb10.log). The two GPUs gave identical numbers:

| Model | Kernels reached (one run of the three schedules) | GPU against CPU | Two GPU runs |
|---|---|---|---|
| qwen3_moe_gpu | matmuls, 12 expert groups, 12 attention | 9.54e-7 | identical |
| qwen3_5_moe_gpu | matmuls, 24 expert groups, 6 attention, 18 delta rule | 6.23e-7 | identical |
| qwen4_exp_gpu | matmuls, 24 expert groups, 1 attention, 5 QSA, 18 delta rule | 2.98e-7 | identical |
| the 9 converter models | matmuls and expert groups (gpt-oss: matmuls only) | 3.48e-7 to 1.44e-6 | identical |

What stays on the CPU, as expected: gpt-oss's experts (their biases have no kernel), both MLAs, KDA, both routers, and sinks and windows. TASK-54's kernels will join the same test: their counters go into the model's list of kernels it must reach.

## Tokenizers

The existing hand-written splitters stay, so no family's tokens change. `src/regex.zig` (812 lines with its tests) is a backtracking engine with Oniguruma's semantics (the first alternative that matches wins, as in Hugging Face's tokenizers). It takes what the known patterns use:

- literals, `.` and alternation
- groups, `(?i:...)` over literals, and lookahead
- greedy repeats, including `{m,n}`
- classes with ranges, negation, nesting and intersection (`&&`, Kimi K2's pattern)
- the `\p{...}` categories the patterns use, and Han

Anything else is refused by name when the tokenizer loads, for example "a lazy repeat" or "an anchor". New Unicode tables for titlecase, modifier letters and case folding were generated by `tools/ref/gen_unicode.py`. Every existing table is byte-identical; the desktop's `regex` package gives a different Han table than the one committed, so only the new tables were spliced in.

- **A table row** (`Pre` in `src/tokenizer.zig`) names a pre-tokenizer, its regexes as Hugging Face writes them, its hand-written splitter if any, and its NFC and ignore_merges flags.
- **From a tokenizer.json,** a `Sequence` of `Split`s followed by a ByteLevel without regex is accepted. Regexes equal to a row's use that row's hand-written splitter; others run on the engine, with no table row needed.
- **Engine against the hand-written splitters:** a unit test runs every row's regexes on the engine and through its splitter, on 30 edge-case texts and 3,000 seeded random strings each, and requires the same pieces. Breaking one character of the GPT-2 or the Kimi K2 regex made it fail.
- **Against Hugging Face** (`tools/ref/check_tokenizer.py`, 535 texts in many scripts, [tokenizer-new-patterns.log](2026-12-06-part-tests/logs/tokenizer-new-patterns.log)): OLMoE's tokenizer.json was given two pre-tokenizers no splitter has ([newpat.py](2026-12-06-part-tests/newpat.py)), and loaded with no table row.
  - **Mistral's Tekken pattern:** 535/535 texts identical (12,331 tokens).
  - **Two splits in turn,** with `\p{N}{1,2}`, `(?i:...)` and lookahead: 535/535 identical (12,277 tokens).
  - **OLMoE's own,** on its hand-written splitter: still 535/535 identical (12,242 tokens).

So the criterion holds: a new pattern takes one table row, or none from a tokenizer.json.

## Platforms

| Where | `zig build test` | `zig build parts-gpu -Dgpu=true` |
|---|---|---|
| Windows (desktop) | pass | pass (RTX 5070 Ti) |
| WSL2 (desktop) | pass | |
| gx10-02 | pass | pass (GB10) |

## How to reproduce

```
zig build test
zig build parts-gpu -Dgpu=true
TF_PARTS_REPORT=1 zig build test
```

On Windows, the GPU step also needs `-Dccbin=` set to MSVC's `Hostx64\x64` folder. To make the fixtures again, with the family's transformers version as for `ref_hf.py` (4.57, or 5.23 for Qwen3.5, Qwen3.8 and GLM-5.3-Flash):

```
python tools/ref/ref_hf.py --tiny KIND --gpu --llama-cpp DIR
python tools/ref/ref_parts.py KIND KIND_gpu
```
