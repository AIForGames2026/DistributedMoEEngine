# Seven families from small new parts (2026-12-06)

TASK-49. Seven model families now run, each on a small new part: Granite MoE, Grok-1, DBRX, Phi-3.5-MoE, Arctic, DeepSeek V2 and DeepSeek V3.2. Each new part is a field in `Config`, read from the GGUF by the family's entry in `src/families.zig`. Three real models pass transformers' checks on `gx10-02`, in one process and split over three: Granite-3.1-3B-A800M, DeepSeek-V2-Lite-Chat and Phi-3.5-MoE. Every family's tiny model is in `zig build test` and in TASK-47's part tests. Every tokenizer and chat template matches Hugging Face, and existing families give the same bits as before.

## What was built

- **The parts** (`src/olmoe.zig`, `src/deepseek.zig`):
  - **LayerNorm**, with or without a bias, beside RMSNorm (`norm`). DBRX, Phi-3.5-MoE.
  - **Multipliers** on the embedding, residual adds, attention scores and logits (`embed_scale`, `residual_scale`, `attn_scale`, `logit_scale`). Granite MoE, Grok-1.
  - **Logit capping** of the attention scores by a tanh (`attn_softcap`). Grok-1.
  - **QKV clipping**, the fused projection clamped (`qkv_clip`). DBRX.
  - **A dense block in parallel** with the MoE block, both reading the layer input (`parallel_dense`). Arctic.
  - **A softmax router limited to groups**, the groups ranked by their best expert. DeepSeek V2.
  - **DSA on MLA**: an indexer scores every earlier token and each query attends to its best few. DeepSeek V3.2.
  - **SparseMixer** (`router = .sparsemixer`): Phi-3.5-MoE's router, which picks each of its two experts after masking scores too far below the best.
  - **Four more found by reading the code** (user's decision):
    - GELU-gated experts with the exact error function (`expert_gelu`). Grok-1.
    - Norms after attention and after the MoE block (`post_norms`). Grok-1.
    - LongRoPE's per-dimension rope factors with transformers' cos and sin scale (`rope_mscale`). Phi-3.5-MoE.
    - A bias on the output head. Phi-3.5-MoE.
- **Where they run:** Grok-1's GELU experts and capped scores run on the CPU, as attention sinks and windows already did. Every other part runs on the CPU and the GPU.
- **The family table** (`src/families.zig`): one config function per family. DeepSeek V2 shares `deepseek2` with Mistral Large 3, told apart by the query scale only Mistral Large 3 has.
- **Part tests** (`src/parts.zig`, `src/parts_gpu.zig`, `tools/ref/ref_parts.py`): the 7 tiny models join TASK-47's tests. Arctic's dense block gets its own input and output from transformers (`par.x`, `par.y`), and is checked on its own.
- **Tokenizers** (`src/tokenizer.zig`, `src/regex.zig`):
  - New pre-tokenizer rows: `refact` (Granite), `deepseek-llm` (DeepSeek V2, with transformers' digit split) and `dbrx` (cl100k).
  - The regex engine learned `$`, which DeepSeek V2's pattern uses.
  - SentencePiece's leading space goes before every piece of text for Phi-3.5-MoE and Grok-1 (the older Llama normalizer), and only at the start for Arctic (its own class, `legacy=False`).
  - Added tokens with `lstrip` or `rstrip` take the whitespace beside them. Phi-3.5-MoE's GGUF gets llama.cpp's Phi-3 rule: every added token but `<unk>`, `<s>` and `<|endoftext|>` strips on its right.
  - A vocabulary missing some byte tokens (Granite's) is accepted, and those bytes are skipped where the byte fallback would need them.
- **References** (`tools/ref/ref_hf.py`): each family has a reference and a tiny model.
  - **Grok-1:** hpcai-tech's PyTorch port (`hpcai-tech/grok-1`), read in full first and pinned by hash, as Ling 2's was. Grok-2 has no PyTorch code and moves to TASK-60.
  - **Arctic:** Snowflake's own `modeling_arctic.py`, read in full first and pinned by hash. DeepSpeed, which it imports but the reference never calls, is a stub.
  - **DBRX:** the tiny model's router logits come from a wrapped forward, since transformers' DBRX does not return them.
  - **DeepSeek V3.2:** the tiny model's indexer has 16 heads. With 4, two tokens' scores tied exactly at zero, and transformers and the engine kept different ones.

## The real models

| Family | Model | GGUF | Size |
|---|---|---|---|
| Granite MoE | granite-3.1-3b-a800m-instruct (`a0278068`) | our Q8_0 with the pinned llama.cpp (`ffc87c3a`) | 3.5 GB |
| DeepSeek V2 | DeepSeek-V2-Lite-Chat (`85864749`) | our Q8_0 with the pinned llama.cpp | 16.7 GB |
| Phi-3.5-MoE | Phi-3.5-MoE-instruct | bartowski Q4_K_M (`4b580329`) | 25.3 GB |

- **The others** (Grok-1, DBRX, Arctic, DeepSeek V3.2) are too big for one Spark and are checked by tiny model.
- **Hashes:** every downloaded file's SHA-256 was checked against Hugging Face's ([`verify.py`](2026-12-06-small-parts/verify.py)). The source safetensors were deleted after conversion.
- **Disk:** to make room, ERNIE-4.5's and Ling-mini-2.0's Q8_0 GGUFs from TASK-48 were deleted on `gx10-02` (user's choice). The desktop keeps its copies.

## Checks against transformers

The goldens are transformers on each GGUF's dequantized weights, in float32 ([`real.sh`](2026-12-06-small-parts/real.sh)). DeepSeek V2 uses transformers 5.23, the others 4.57.1. Each run covers 3 golden prompts, then 32 greedy tokens per prompt. `check.sh` runs each model three ways: one process on the GPU, one on the CPU, and split over three processes on the GPU with f32 activations.

| Model | Logits, worst | Top-1 | Expert choices same | Generated tokens same | Decode, one process (GPU) | Decode, split |
|---|---|---|---|---|---|---|
| Granite-3.1-3B-A800M | 7.77e-5 | 41 of 41 | 10,496 of 10,496 | 96 of 96 | 105 to 117 tokens/s | 38 to 41 tokens/s |
| DeepSeek-V2-Lite-Chat | 3.29e-4 | 42 of 42 | 6,552 of 6,552 | 96 of 96 | 21 to 23 tokens/s | 17 to 18 tokens/s |
| Phi-3.5-MoE | 8.77e-5 | 46 of 46 | 2,944 of 2,944 | 96 of 96 | 27 to 29 tokens/s | 21 to 22 tokens/s |

- **All three ways pass** for every model, with the same counts. The worst error above is over all three runs. DeepSeek V2's is on the CPU; on the GPU it is 1.70e-4.
- **Near-ties:** the smallest gap between a chosen expert and the next, over the golden prompts, is 4.6e-7 (DeepSeek V2), 7.5e-7 (Granite) and 6.9e-6 (Phi). No choice differs.
- **The CPU** decodes at 2.9 to 3.4 tokens/s. It is checked for correctness, not speed.
- **Decode speed** counts the prompt, as `check.sh` reports it. DeepSeek's MLA attention runs on the CPU, as it did for Moonlight.
- **Logs:** `2026-12-06-small-parts/logs/{granite,v2lite,phi}-*.log`, and the goldens' own output in `golden-*.log`.

## Tiny models

Each family's tiny converter model (`tests/golden/{kind}_conv.*`, made with llama.cpp's own converter from a seeded random transformers model):
- runs in `zig build test`
- has its parts checked one by one on the CPU and GPU (TASK-47's tests)
- passes against transformers through `tfswarm` in one process and split over three processes on the GPU ([`check.sh`](2026-12-06-small-parts/check.sh) `tiny`)

| Family (tiny) | Logits, worst (one process) | Logits, worst (split) |
|---|---|---|
| Granite MoE | 5.96e-7 | 3.58e-7 |
| Grok-1 | 1.04e-7 | 1.04e-7 |
| DBRX | 2.56e-6 | 2.50e-6 |
| Phi-3.5-MoE | 4.89e-6 | 4.17e-6 |
| Arctic | 2.86e-6 | 3.10e-6 |
| DeepSeek V2 | 1.32e-5 | 1.11e-5 |
| DeepSeek V3.2 (DSA) | 5.54e-6 | 6.44e-6 |

Every top-1 token, expert choice and 16 generated tokens match in all 14 runs. DeepSeek V3.2's indexer keeps 4 positions, fewer than every prompt has, so its choice is exercised.

## Tokenizers and chat

- **Tokenizers:** `check_tokenizer.py` gives 535 of 535 texts identical for every family (`logs/tok-*.log`).
  - **The real models:** checked through their GGUFs.
  - **DeepSeek V3.2:** through its tokenizer.json at a pinned revision.
  - **DBRX:** both ways, through `Xenova/dbrx-instruct-tokenizer` (`f2253a25`), since the official repository is gated.
  - **Arctic:** through a vocab-only GGUF made from Snowflake's `tokenizer.model` (`be318cae`), against Arctic's own tokenizer class.
  - **Grok-1:** through a vocab-only GGUF made from xai-org's `tokenizer.model` (GitHub `7050ed20`, the same SHA-256 as `keyfan/grok-1-hf`'s), against hpcai-tech's tokenizer.json.
  - **Round trips:** every decode round trip is intact except Phi-3.5-MoE's, on 69 texts with added tokens. The ids match Hugging Face's, but the `rstrip` rule drops the whitespace after those tokens, so decoding cannot give it back.
  - **SentencePiece tokenizer.json files:** Arctic's and Grok-1's are refused by the engine (`tok-arctic-json.log`, `tok-grok1-json.log`). Their GGUFs carry the SentencePiece vocabulary, which is what the engine runs.
- **Chat templates:** `check_chat.py` renders 140 prompts with the engine and with transformers' `apply_chat_template`. All match for Granite, DeepSeek V2, Phi-3.5-MoE, DBRX and Arctic, and where a tokenizer.json exists the token ids match too (`logs/chattemplate-*.log`). Grok-1's and DeepSeek V3.2's tokenizer configs carry no chat template.
- **Live chat:** the scripted three-turn chat through each real model's own template on `gx10-02`'s GPU ([`chat.sh`](2026-12-06-small-parts/chat.sh)).

| Model | Decode | Replies |
|---|---|---|
| Granite-3.1-3B-A800M | 61 to 95 tokens/s | coherent |
| DeepSeek-V2-Lite-Chat | 23 to 24 tokens/s | coherent |
| Phi-3.5-MoE | 30 to 31 tokens/s | coherent, two replies cut at chat.sh's 200 tokens |

The transcripts are `logs/chat-*.txt`.

## Same results for existing families

`2026-11-20-shared-parts/record.sh compare` on `gx10-02` matches every existing family's tokens and logits bit for bit against TASK-48's baseline, with the final build (`logs/record-compare-final.log`, 56 of 56). The families covered are the tiny models, OLMoE, Qwen3, Qwen3.6, Mixtral, Moonlight and gpt-oss, each on the CPU, the GPU, split over three, and with lookahead. The new parts are fields whose defaults leave every existing family's arithmetic as it was.

## Tests

- **`gx10-02`:** `zig build test` passes 201 of 201, and `zig build parts-gpu -Dgpu=true` passes for all 29 models, each within 1.44e-6 of the CPU and every second GPU run identical (`logs/test-gx10-02.log`, `parts-gpu-gx10-02.log`).
- **Windows:** passes 198 of 198 (`logs/test-windows.log`), the Linux-only tests left out.
- **Fixtures:** the 7 new tiny models were made on `gx10-02`. Every existing file in `tests/golden/` is byte for byte the one TASK-48 committed.
- **Two test fixes at the end:** the first final run failed 2 of 201 tests.
  - The new `lstrip` test's JSON named one vocabulary key twice.
  - DBRX's pattern is GLM-4's (OpenAI's cl100k), so its row now uses the hand-written splitter a table test expects. Its merges are kept. DBRX's tokenizer was checked again after the change, 535 of 535 both ways.
