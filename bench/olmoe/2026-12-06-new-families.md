# Eight families from existing parts (2026-12-06)

TASK-48. Eight model families now run on parts the engine already had, each a table entry in `src/families.zig`: Qwen3-Next, MiniMax-M2, Hunyuan-A13B, dots.llm1, Ling 2 (Bailing), ERNIE 4.5 (text only), Mistral Large 3, and GLM-4.5 to 4.7. Four of them needed one small flag on an existing part. Four real models pass transformers' checks on `gx10-02`, in one process and split over three. Every family's tiny model is in `zig build test`, and every tokenizer and chat template matches Hugging Face. Existing families give the same bits as before.

## What was built

- **The family table** (`src/families.zig`): one config function per family. A shared helper `moeParts` reads what they have in common past the base keys:
  - leading dense layers
  - shared experts, gated or not, with their width taken from the tensor (ERNIE 4.5's key gives another number)
  - llama.cpp's router keys: sigmoid or softmax, scale, renormalization, and expert groups
  - multi-token prediction layers, which are left out
- **The four flags:**
  - **Hunyuan-A13B:** QK norm after rope rather than before (`qk_norm_after_rope`).
  - **ERNIE 4.5:** a softmax router that chooses by probability plus a bias, but weighs by probability alone.
  - **Mistral Large 3:** Llama 4's query scale by position (`attn_temp`), one below the original context. Its GGUF does not record the scale, so transformers' default is used.
  - **Qwen3-Next:** its GGUF keeps the Gated DeltaNet's value heads in transformers' order, each key head's value heads together, where Qwen3.5's files interleave them. `ssm_grouped` picks the key head the other way in the delta rule, on the CPU and GPU, and reorders the joined beta and alpha rows at load.
- **Loader:**
  - Ling 2's fused QKV projection is split into query, key and value views.
  - Mistral Large 3's fused gate and up experts are read as two halves of each expert's slice.
  - Mistral Large 3 runs through DeepSeek V3's MLA weights with a softmax router.
- **Tokenizers** (`src/tokenizer.zig`, `src/regex.zig`):
  - New pre-tokenizer rows: `bailingmoe2` (Ling 2), `hunyuan`, `minimax-m2`, `tekken` (Mistral Large 3).
  - The regex engine learned possessive repeats and case-folded classes.
  - A tokenizer.json `Split` with behavior `Removed` and `invert` keeps only its matches.
  - A post-processor's leading special token becomes the BOS.
- **Chat templates** (`src/jinja.zig`): methods that change a dict or a list (`update`, `append`, `pop` and the rest) are refused, as transformers' sandbox refuses them. Hunyuan's template calls `dict.update` on some inputs, so the engine and transformers now refuse the same 7 of its 140 prompts.
- **References** (`tools/ref/ref_hf.py`): each family has a reference and a tiny model.
  - **Ling 2:** it is not in transformers, so its reference runs inclusionAI's own modeling code. The code was read in full first and pinned to Ling-mini-2.0 at `a810f641`. `ref_hf.py` holds the two files' SHA-256s and loads them only from the folder `BAILING_CODE` names.
  - **Qwen3-Next:** a second tiny model with GPU-sized heads (`qwen3_next_gpu`) reaches the attention and delta-rule kernels.
- **A load fix found on the way:** a model with leading dense layers counted its empty dense entries as experts held. ERNIE printed "1792 of 1728 experts held", and GLM-5.3 had the same miscount. The load loop now skips those entries, and any layer past the model's own, which a per-layer placement mask would otherwise index past. No bytes read change.

## The real models

| Family | Model | GGUF | Size |
|---|---|---|---|
| ERNIE 4.5 | ERNIE-4.5-21B-A3B-PT (`87db9548`) | our Q8_0 with the pinned llama.cpp (`ffc87c3a`) | 23.2 GB |
| Ling 2 | Ling-mini-2.0 (`a810f641`) | our Q8_0 with the pinned llama.cpp | 17.3 GB |
| GLM-4.5 | GLM-4.5-Air | ggml-org Q4_K_M (`c295fbe5`) | 63.6 GB |
| Qwen3-Next | Qwen3-Next-80B-A3B-Instruct | ggml-org Q8_0 (`9c34de99`) | 84.8 GB |

- **The others** (MiniMax-M2, Hunyuan-A13B, dots.llm1, Mistral Large 3, GLM-4.7) are too big for one Spark and are checked by tiny model.
- **Hashes:** every file's SHA-256 was checked against Hugging Face's, or, for our conversions, between the desktop and `gx10-02`.

## Checks against transformers

The goldens are transformers on each GGUF's dequantized weights, in float32 ([`real.sh`](2026-12-06-new-families/real.sh)). ERNIE uses transformers 5.23, the others 4.57.1. Each run covers 3 golden prompts, then 32 greedy tokens per prompt. `check.sh` runs each model three ways: one process on the GPU, one on the CPU, and split over three processes on the GPU with f32 activations.

| Model | Logits, worst | Top-1 | Expert choices same | Generated tokens same | Decode, one process (GPU) | Decode, split |
|---|---|---|---|---|---|---|
| ERNIE-4.5-21B | 6.87e-5 | 44 of 44 | 7,128 of 7,128 | 96 of 96 | 33 to 37 tokens/s | 24 to 26 tokens/s |
| Ling-mini-2.0 | 9.44e-5 | 40 of 40 | 6,080 of 6,080 | 96 of 96 | 82 to 85 tokens/s | 49 to 52 tokens/s |
| GLM-4.5-Air | 6.29e-5 | 37 of 37 | 13,320 of 13,320 | 96 of 96 | 12 to 13 tokens/s | 10 to 11 tokens/s |
| Qwen3-Next-80B | 4.20e-5 | 37 of 37 | 17,760 of 17,760 | 96 of 96 | 23 to 24 tokens/s | 15 to 16 tokens/s |

- **All three ways pass** for every model, with the same counts. The worst error above is over all three runs.
- **Near-ties:**
  - The smallest gap between a chosen expert and the next, over the golden prompts, is 4.5e-7 (Qwen3-Next), 1.9e-6 (GLM), 7.5e-6 (Ling) and 7.6e-6 (ERNIE). No choice differs.
  - During generation, ERNIE (step 19 of prompt 1) and GLM (step 18) each meet an exact tie in transformers, a gap of 0. TASK-10's rule holds the logits up to that step. Every generated token still matches.
- **The CPU** decodes at 1.1 to 4.2 tokens/s. It is checked for correctness, not speed.
- **Logs:** `2026-12-06-new-families/logs/{ernie,ling,glm,qwen}-*.log`, and the goldens' own output in `golden-*.log`.

## Tiny models

Each family's tiny converter model (`tests/golden/{kind}_conv.*`, made with llama.cpp's own converter from a seeded random transformers model):
- runs in `zig build test`
- has its parts checked one by one on the CPU and GPU (TASK-47's tests)
- passes against transformers through `tfswarm` in one process and split over three processes ([`check.sh`](2026-12-06-new-families/check.sh) `tiny`)

| Family (tiny) | Logits, worst (one process) | Logits, worst (split) |
|---|---|---|
| Qwen3-Next | 2.30e-5 | 2.37e-5 |
| MiniMax-M2 | 5.25e-6 | 4.62e-6 |
| Hunyuan-A13B | 6.59e-6 | 6.50e-6 |
| dots.llm1 | 5.36e-6 | 5.25e-6 |
| Ling 2 | 6.20e-6 | 3.64e-6 |
| ERNIE 4.5 | 5.07e-6 | 4.77e-6 |
| Mistral Large 3 | 8.40e-6 | 8.58e-6 |
| GLM-4.5 | 3.70e-6 | 3.22e-6 |
| GLM-4.7 (QK norm) | 3.81e-6 | 4.53e-6 |

Every top-1 token, expert choice and 16 generated tokens match in all 18 runs.

## Tokenizers and chat

- **Tokenizers:** `check_tokenizer.py` gives 535 of 535 texts identical for every family, with the decode round trip intact (`logs/tok-*.log`).
  - **The real models:** checked through their GGUFs.
  - **The others:** checked through their tokenizer.json at pinned revisions.
  - **Ling 2:** checked both ways.
- **Chat templates:** `check_chat.py` renders 140 prompts with the engine and with transformers' `apply_chat_template`. All match for every family (`logs/chattemplate-*.log`, `chat-ling-gguf.log`), and for the real models the token ids match too.
- **Live chat:** the scripted three-turn chat through each real model's own template on `gx10-02`'s GPU ([`chat.sh`](2026-12-06-new-families/chat.sh)). GLM-4.5-Air ran with thinking on.

| Model | Decode | Replies |
|---|---|---|
| Ling-mini-2.0 | 88 to 92 tokens/s | coherent |
| ERNIE-4.5-21B | 37.5 to 38 tokens/s | coherent |
| Qwen3-Next-80B | 25 tokens/s | coherent |
| GLM-4.5-Air | 12.3 to 12.9 tokens/s | coherent, with its reasoning |

The transcripts are `logs/chat-*.txt`.

## Same results for existing families

`2026-11-20-shared-parts/record.sh compare` on `gx10-02` matches every existing family's tokens and logits bit for bit against a baseline saved before TASK-48 (`logs/record-compare.log`, 56 of 56). The families covered are the tiny models, OLMoE, Qwen3, Qwen3.6, Mixtral, Moonlight and gpt-oss, each on the CPU, the GPU, split over three, and with lookahead. GLM-5.3-Flash is left out: `gx10-02` holds only half of its experts since TASK-32's two-Spark runs. It was run again with the final build, after the load fix, and again matched 56 of 56 (`logs/record-compare-final.log`).

## Tests

- **`gx10-02`:** `zig build test` passes 199 of 199, and `zig build parts-gpu -Dgpu=true` passes for all 22 models (`logs/test-gx10-02.log`, `parts-gpu-gx10-02.log`).
- **Windows:** passes 196 of 196. The desktop's GPU part tests also pass for every model, the worst within about 1e-6 of transformers.
- **The load fix:** it came after the last Windows run and was tested on `gx10-02` only, for the reason below. The test module does not include `olmoe_run.zig`, so the fix is covered by the real-model reruns, the tiny runs and the final compare.

## What went wrong

The desktop crashed three times during this work:

| Time | Crash | What was running |
|---|---|---|
| 02:26 | HYPERVISOR_ERROR (0x20001) | two conversions and a golden at once |
| 03:37 | hard freeze, no dump | one GLM-4.5-Air golden |
| 05:45 | PAGE_FAULT_IN_NONPAGED_AREA (0x50) | a plain `zig build` |

- **Likely cause:** three kinds of crash under three different loads point to the hardware, not the jobs. The RAM runs at its stock 2133, Windows logged no WHEA hardware errors, and there were no other bugchecks in the 60 days before.
- **What was lost:** Ling's conversion was half written and was redone. ERNIE's GGUF was complete; its 22,131 blocks were scanned for zeroed data and none were found.
- **Where the work moved:** every remaining golden ran on `gx10-02`, which has both reference environments.
