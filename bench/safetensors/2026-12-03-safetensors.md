# Hugging Face safetensors checkpoints, loaded natively (2026-12-03)

TASK-58. The engine and the dashboard loaded only GGUF files. They now load a Hugging Face checkpoint folder (`config.json`, the tokenizer files and the safetensors shards) as it is, with no conversion step, in BF16, F16, FP8 with block scales, gpt-oss's MXFP4 and ModelOpt NVFP4.

## What was built

- **One folder, one offset space** (`src/model_file.zig`): a folder opens as one `File` whose shard *i* starts at offset *i* x 2^40, so no read spans two shards. Load plans, the expert cache, the readers and the `.tfsum` index work across shards unchanged; each range goes to its shard's reader. A slot past the last shard holds tensors made at read time (below). The index is one `{folder}.tfsum` beside the folder.
- **Families** (`src/hf_model.zig`): `config.json` becomes the same header keys a GGUF has, under the architecture GGUF uses, and Hugging Face's tensor names map to GGUF's (dims reversed). Experts go straight into the loader's per-expert parts. Tested: `qwen2_moe`, `olmoe`, `qwen3_moe`, `gpt_oss`, `deepseek_v3`. `mixtral` and `kimi_k2` are mapped but refused, with a message, until a checkpoint of theirs passes a golden. An unknown `model_type` or quantization is refused with a message naming it.
- **Tensors made at read time:**
  - FP8 E4M3 with `weight_scale_inv` blocks (128x128, or `weight_block_size`) becomes a new 36-byte format, 32 values with an f32 scale.
  - ModelOpt NVFP4 becomes a new 12-byte format, 16 values with one f32 scale (the E4M3 block scale times the tensor scale), nibbles reordered. Its attention weights are NVFP4 too.
  - gpt-oss's MXFP4 blocks become ggml's MXFP4 blocks (nibbles reordered), gate and up taken from their interleaved rows; its biases become f32.
  - DeepSeek's `kv_b_proj` is split into each head's `k_b` (transposed) and `v_b`.
- **Kernels:** the two new formats have CPU decoders (`src/quant.zig`, E4M3 through a 256-entry table) and GPU decode branches with matmul and expert kernels (`csrc/cuda/blocks.cuh`).
- **Tokenizer** (`hf_model.loadTokenizer`): `tokenizer.json`, the special tokens and BOS rule from `tokenizer_config.json`, the chat template from it or `chat_template.jinja`, ids `config.json` names, and `generation_config.json`'s second end id as the end of turn.
- **Dashboard, agents and indexer** (`src/proc.zig`, `src/indexer.zig`): a folder with `config.json` and safetensors weights is a model, named by the folder. It is indexed once its files stop changing; its listed size is its shards' total, which a node's copy must match.
- **Reference** (`tools/ref/ref_hf.py`): runs transformers' own model class from the checkpoint (float32, eager attention), with FP8, NVFP4 and MXFP4 weights dequantized exactly and experts read from the memory-mapped shards on use.

## Checks

**Checkpoints**, on `gx10-02` as downloaded (`fetch/` has each download script, pinned to a revision, with every large file's SHA-256 checked):

| Model | Format | Shards | `model_type` |
|---|---|---|---|
| Qwen/Qwen1.5-MoE-A2.7B-Chat | BF16 | 8 | `qwen2_moe` |
| allenai/OLMoE-1B-7B-0924-Instruct | BF16 | 3 | `olmoe` |
| openai/gpt-oss-20b | MXFP4 experts, BF16 rest | 3 | `gpt_oss` |
| Qwen/Qwen3-30B-A3B-FP8 | FP8, 128x128 block scales | 7 | `qwen3_moe` |
| nvidia/Qwen3-30B-A3B-NVFP4 | ModelOpt NVFP4, experts and attention | 4 | `qwen3_moe` |
| moonshotai/Moonlight-16B-A3B-Instruct | BF16, MLA, a dense first layer | 27 | `deepseek_v3` |

**Goldens.** Each reference is `tools/ref/ref_hf.py --model DIR --generate 32` with transformers 4.57.1, from the same folder the engine read. All six pass the TASK-10 and TASK-24 checks every way they were run, in one pass with one build (`gold/final.sh`, `gold/final.log`): every top-1 token matches, the experts chosen match, and all 32 generated tokens match `generate()` on all three prompts. Worst logit gap, limit 1e-2:

| Model | CPU | GPU | Two processes, shared memory, CPU | Two processes, shared memory, GPU |
|---|---|---|---|---|
| Qwen1.5-MoE-A2.7B (BF16) | 1.93e-4 | 2.00e-4 | 1.93e-4 | 2.00e-4 |
| OLMoE-1B-7B (BF16) | 6.10e-5 | 5.91e-5 | 6.10e-5 | 5.91e-5 |
| gpt-oss-20b (MXFP4) | 1.17e-4 | 1.12e-4 | 1.17e-4 | 1.13e-4 |
| Qwen3-30B-A3B (FP8) | 2.48e-4 | 2.44e-4 | 2.48e-4 | 2.44e-4 |
| Qwen3-30B-A3B (NVFP4) | 4.31e-4 | 4.75e-4 | 4.31e-4 | 4.75e-4 |
| Moonlight-16B-A3B (BF16) | 6.48e-4 | 6.42e-4 | 6.48e-4 | 6.42e-4 |

The two-process runs send f32 activations (`--payload f32`). With the default FP8 payload, Qwen1.5 drifted from `generate()` (24, 32 and 1 matching tokens on the three prompts, logits off by up to 4) (`gold/golden2.log`, whose OLMoE runs predate the fix below), as OLMoE did in earlier tasks. `gold/round2.log` to `round4.log` are the first runs, with the same numbers. The first golden for Qwen1.5 had been made from its Q8_0 GGUF, so it differed by up to 1.4, and OLMoE first differed until its default `rms_norm_eps` was set to transformers' 1e-5. The FP8 model's first CPU run took about 22 minutes (`round3a.log`), because the E4M3 decoder called `pow` for every weight; with a table, the same run takes under two minutes and gives the same numbers.

**Kernels.** `tfswarm gpu-formats` (end of `gold/final.log`) checks the new formats' GPU matmuls and experts against the CPU decoders, limit 1e-3: largest gap 3.81e-6 for the FP8 format's matmuls and 3.34e-6 for the NVFP4 format's, and 3.10e-6 and 1.37e-6 for their experts. A unit test repacks small FP8, NVFP4 and MXFP4 tensors from a file and checks the decoded values against the checkpoint's own decoding, bit for bit.

**Unit tests:** 144 of 144 on `gx10-02` (`gold/unit-tests-gx10-02.log`), 140 of 140 on Windows. A test builds a two-shard folder and checks its offset space, that its shards are read in name order, that it is listed only with its index, and its listed size. One earlier run on `gx10-02` failed a test once while the golden runs were using the GPU, and passed on every run since.

**Indexes.** `tfswarm index` on a folder reads every expert's bytes across the shards: 28.8 GB of Moonlight in 7.9 s, 32.6 GB of the FP8 model in 26 s, on `gx10-02`.

**Dashboard on Windows** (native, `E:\models`, a hard drive). The dashboard found the OLMoE folder, waited for its files to stop changing, and indexed it (12.9 GB of experts in 75.6 s) into `E:\models\olmoe-hf.tfsum`. It then listed it at 13.84 GB, its shards' total. `tfswarm local E:\models\olmoe-hf --gpu --serve` on the RTX 5070 Ti passes both steps of `tools/ref/check_serve.py`: curl and `openai`, streamed and not, agree on all 4 conversations at about 13 tokens/s, and the tokens match `tfswarm local` for the same prompt tokens (`dashboard/serve-windows.json`, `dashboard/windows-serve.log`).

**Dashboard on `gx10-02`** (`dashboard/dash.sh`). A dashboard and a node agent ran as two processes, with a models folder holding OLMoE's folder. Both listed it at the same size; after approving the agent, the load ran rank 0 under the dashboard and rank 1 under the agent, over TCP, with `--gpu` and f32 payloads. `check_serve.py` passes through the dashboard's `/v1` (requests sent from the desktop through an SSH tunnel, at about 49 tokens/s), and the compare step matches `tfswarm local` on all 4 conversations. The stop left no engine process.

**Across two machines.** The desktop's dashboard (on loopback, `E:\models`) loaded OLMoE's folder with rank 0 on the RTX 5070 Ti and rank 1 on `gx10-02`'s GPU, over TCP, with f32 payloads. The agent on `gx10-02` linked to the dashboard through an SSH reverse tunnel (`ssh -R 47390:127.0.0.1:47390`), so the desktop needed no inbound firewall rule, and gave `--advertise` with its own address, so the router dialed it directly. Both machines listed their copies at the same 13,838,721,960 bytes. `check_serve.py` passes both steps through the dashboard's `/v1`: curl and `openai` agree on all 4 conversations, and the tokens match `tfswarm local` on the desktop (`dashboard/serve-two-machines.json`, `two-machines-*.log`). Decoding ran at 0.6 tokens/s, because the two machines reach each other through a Tailscale relay with a 32 ms round trip. On the stop, rank 1 exited with code 1, since the router closed the link just before the agent's stop arrived; no engine process was left on either machine.

## Not done

- Serving Moonlight from its folder: it ships a tiktoken tokenizer (`tiktoken.model` and Python code), not `tokenizer.json`. Its golden uses the token ids from Moonshot's own tokenizer; serving it needs a tiktoken reader in `src/tokenizer.zig`.
- Mixtral and Kimi K2, mapped but untested, and Qwen3-Next's Gated DeltaNet, not mapped.
