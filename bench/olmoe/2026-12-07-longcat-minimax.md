# LongCat-Flash and MiniMax-M1 (2026-12-07)

TASK-53. The engine now runs two families whose blocks are unlike the others':
- **LongCat-Flash:** zero-compute experts and an MoE block joined by a shortcut. LongCat-Flash-Lite adds an n-gram embedding.
- **MiniMax-M1:** lightning attention, a linear attention.
- **Real model:** LongCat-Flash-Lite at Q4_K_M passes its reference on `gx10-02` in one process on the GPU and CPU, and split over three processes. MiniMax-M1 and LongCat-Flash itself are too large, so tiny models stand in.
- **Tests:** three tiny models are in `zig build test` and in TASK-47's part tests on the CPU and GPU.
- **Same results:** existing families give the same bits as before.

## What was built

- **LongCat's layers** (`src/longcat.zig`): each of the model's layers has two MLA blocks, each with a dense block, and one MoE block. The GGUF splits it into two engine layers. The MoE block reads the first one's feed-forward input, and its output is added after the second one's dense block.
- **Zero-compute experts:** the router has rows past the real experts. A token that chooses one gets its own input back, weighed, computed where the router runs. No expert call is made or sent.
- **N-gram embedding (Lite):** hashes of the last 2, 3 and 4 tokens pick rows of 12 tables, whose projections are averaged with the token's embedding. N-grams do not reach back past an end-of-text token. The KV cache keeps the tokens, so decoding and reused prompt prefixes can hash across steps.
- **MLA:** LongCat scales the query and the normalized latent by fixed factors.
- **Lightning attention** (`src/lightning.zig`, on the CPU as Mamba is): each head keeps one matrix of key-value products that decays at a fixed rate per head and layer. The output is normalized and gated. The state is in the recurrent slots.
- **MiniMax's residuals:** each block adds its output to its scaled, normalized input (post-norm).
- **Tokenizer:** LongCat's GGUF names its pre-tokenizer `bloom`, but its pattern is its own. `src/tokenizer.zig` picks that pattern by architecture.

Nothing was borrowed, so `THIRD_PARTY.md` is unchanged. `flash-linear-attention` was not needed.

## The real model

| Family | Model | GGUF | Size |
|---|---|---|---|
| LongCat | LongCat-Flash-Lite-GGUF (InquiringMinds-AI, `43130dbe`) | Q4_K_M | 40.2 GB |

- **Shape:** 14 layers (28 in the engine), 256 experts and 128 zero-compute ones, 12 chosen. The n-gram tables are about 17.7 GB.
- **Converter (user's decision):** llama.cpp does not convert LongCat, so the tiny models use InquiringMinds-AI's fork, pinned at `56abe857`.
- **Reference (user's decision):** Meituan's own code for Lite (`b62b6882`, MIT), pinned by hash, on transformers 4.57's `longcat_flash`.
- **Hashes:** [`dl.sh`](2026-12-07-longcat-minimax/dl.sh) and [`verify.py`](2026-12-07-longcat-minimax/verify.py), `logs/dl-*.log`.

## Checks against the reference

The golden is Meituan's code on the GGUF's dequantized weights, in float32, over 3 golden prompts, then 32 greedy tokens per prompt (`logs/golden-lite.log`). [`check.sh`](2026-12-07-longcat-minimax/check.sh) runs the model three ways.

| Run | Prompt logits, worst | Top-1 | Expert choices same | Generated tokens same | Decode, prompt included |
|---|---|---|---|---|---|
| One process, GPU | 1.66e-4 | 39 of 39 | 6,552 of 6,552 | 96 of 96 | 15.6 to 16.9 tokens/s |
| One process, CPU | 2.21e-4 | 39 of 39 | 6,552 of 6,552 | 96 of 96 | 2.6 tokens/s |
| Split over three, GPU | 1.66e-4 | 39 of 39 | 6,552 of 6,552 | 96 of 96 | 15.0 to 16.7 tokens/s |

- **Generated tokens' logits:** worst 1.80e-3.
- **Speeds corrected Dec 7 (TASK-54):** the speeds first given here were lower (0.4 tokens/s on the CPU), because that build had no `-Doptimize=ReleaseFast`. These are from a release build of the same commit (`../2026-12-07-gpu-kernels/logs/redo.txt`). The logs kept here are the first ones; their accuracy results are unchanged.
- **Zero-compute experts** are 939 of the 6,552 choices (14%).
- **The n-gram reset** is exercised: the first prompt's generated text holds end-of-text tokens.
- **Near-ties:** the smallest gap between the last chosen expert and the next is 1.0e-8. No choice differs.

## Tiny models

| Tiny model | What it covers | Logits, worst (CPU) | Logits, worst (GPU, split) | Parts, worst (CPU) | Parts, GPU against CPU |
|---|---|---|---|---|---|
| `longcat_flash_conv` | Zero-compute experts, the shortcut, scaled MLA | 4.53e-6 | 4.65e-6 | 4.47e-7 | 5.80e-7 |
| `longcat_flash_ngram_conv` | The same with Lite's n-gram embedding | 8.05e-6 | 8.51e-6 | 7.74e-7 | 5.68e-7 |
| `minimax_m1_conv` | Lightning attention in 3 of 4 layers, post-norm | 1.55e-6 | 1.67e-6 | 7.48e-7 | 8.42e-7 |

- **Matches:** each runs on the CPU, the GPU, with lookahead, and split over three. Every top-1 token and 16 generated tokens per prompt match in all 12 runs.
- **The fixtures** come from `ref_hf.py --tiny` ([`tiny.sh`](2026-12-07-longcat-minimax/tiny.sh)), and a fresh run reproduces them byte for byte.

## Bugs found

- **Skipped calls on the GPU:** the GPU's expert path in one process needs a skipped call's weight to be 0. Zero-compute choices kept theirs, so another expert's output was added. Only LongCat, new here, was affected.
- **MLA's inner norms:** transformers builds them with its default epsilon (1e-6), where the engine used the model's. LongCat's is 1e-5, and using 1e-6 for it cut MLA's error from about 8e-6 to 5e-7.
  - **Left alone:** DeepSeek-type models with a 1e-5 epsilon still use the model's, as llama.cpp does. The tiny DeepSeek V3 shows the gap (about 6e-6 in attention, within its tolerance). Changing it would break the bit-for-bit criterion.
- **Jamba's tiny model** was in TASK-52's part tests but not in the end-to-end tiny test. It is now, and passes.

## Where references disagree

- **LongCat in the fork's llama.cpp:** its graph adds up every zero-compute expert's probability, takes the top experts from the real ones only, and scales attention by an extra YaRN factor. The engine follows Meituan and transformers.
- **MiniMax rope:** transformers' `minimax` rotates whole heads, where the real M1 rotates 64 of 128 dimensions. The tiny model rotates whole heads, so the engine's partial rotation (from the GGUF's `rope.dimension_count`) is not checked for MiniMax.
- **MiniMax's lightning norm:** transformers uses an epsilon of 1e-6, llama.cpp the file's. The engine follows transformers.

## Tokenizer and chat

- **Tokenizer:** 535 of 535 texts identical, with intact round trips (`logs/tok-lite.log`).
- **Chat template:** 140 of 140 prompts match transformers 4.57, token ids included (`logs/chattemplate-4.57.log`).
- **Live chat:** the scripted three-turn chat on `gx10-02`'s GPU, at 17.4 to 17.8 tokens/s, with coherent replies (`logs/chat-lite.txt`). The second and third turns reuse part of the prompt.

## Same results for existing families

`record.sh compare` on `gx10-02` matches every existing family bit for bit against TASK-48's baseline, with the final build (`logs/record-compare-final.log`, 56 of 56).

## Not covered

- **MiniMax-M1 and LongCat-Flash themselves** are too large for one Spark. MiniMax's tokenizer is not added.
- **Long context:** checked at the golden prompts' lengths and the chat's.
- **The GPU:** lightning attention and MLA run on the CPU, with their matrix products on the GPU. TASK-54 has since moved MLA to the GPU.

## Tests

- **`gx10-02`:** `zig build test` passes 203 of 203. `zig build parts-gpu -Dgpu=true` passes for all 38 models, every second GPU run identical (`logs/test-gx10-02.log`, `parts-gpu-gx10-02.log`).
- **Windows:** passes 200 of 200 (`logs/test-windows.log`), the Linux-only tests left out.
- **Fixtures:** every existing file in `tests/golden/` is unchanged.
