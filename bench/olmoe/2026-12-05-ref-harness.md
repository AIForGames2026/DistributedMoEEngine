# One reference harness for every family (2026-12-05)

TASK-46. `tools/ref/ref_hf.py` now builds any family's transformers model on the meta device, fills it from a GGUF, and records the same golden the per-family scripts record. It also makes a family's tiny model: it shrinks the real config, saves a seeded random model, and has llama.cpp's own `convert_hf_to_gguf.py` convert it. All 9 families reproduce their tiny goldens, their converter tiny models pass the engine in one process and split (CPU and GPU), and two families the engine does not have yet (dots.llm1 and GLM-4.5-Air) produced tiny models and goldens with no family code at all.

## How it works

- **Names:** gguf-py's `TensorNameMap` (llama.cpp, MIT, imported from a checkout, not copied) maps each transformers parameter name to its GGUF name. What the converter changed on the way is undone by a few rules written from reading it:
  - **Llama's permutation:** Mixtral's query and key rows.
  - **MLA:** DeepSeek's and GLM's `kv_b`, rejoined from `k_b` and `v_b`.
  - **Linear attention:** Qwen3.5's and Qwen3.8's reordered value heads, and their merged projections split back.
  - **Small fixes:** offset norms (the converter adds 1), `A_log` from `ssm_a`, and GLM's hyper-connection parts.
- **Experts:** dequantized one at a time when used, as before. transformers 4.57's expert lists get lazy linear layers; transformers 5's fused experts and gpt-oss's get a lazy stack that dequantizes on indexing (with `_experts_implementation = "eager"`, or transformers 5 calls grouped matmul on the whole stack).
- **Recording:** the OLMoE, DeepSeek, Qwen3.8 and GLM scripts' recorders are reused. A family without one gets the OLMoE recorder when its model returns router logits, otherwise the DeepSeek one.
- **A family entry** (`FAMILIES` in `ref_hf.py`) names only what differs: the transformers version, a config or model builder, an undo rule, an expert reader, a patch, its recorder, and its tiny sizes. OLMoE, Qwen2-MoE and Qwen3-MoE are one line each; Qwen3.8 is the largest, about 60 lines with its n-gram table patch. The 9 per-family scripts are 3,261 lines; `ref_hf.py` is 873 lines, of which the safetensors path (TASK-58) and the tiny-model maker are about 300.

## Tiny models from the converter

`ref_hf.py --tiny KIND --llama-cpp DIR` shrinks `tools/ref/configs/KIND.json` (the real Hugging Face config), keeping chosen layers so each layer type survives (DeepSeek's dense first layer, gpt-oss's sliding and full layers, Qwen3.5's and GLM's linear and full attention). It seeds a random model, saves it, and runs the converter on it as a separate program, with its vocabulary step replaced by a 256-token byte vocabulary. Two conversions are made:

- **Loader check:** an f32 conversion must load back to the saved weights. It does exactly (0) for the 6 transformers 4.57 families, and within 6e-8 for the 3 transformers 5.23 ones (their checkpoint conversion goes through a float round trip).
- **The golden:** a q8_0 conversion, recorded with 3 prompts and 16 greedy tokens each, written to `tests/golden/<model_type>_conv.{gguf,tfref,config.json}`.

`--check` makes them again and compares sha256s. All 9 were byte-identical to a fresh run on this desktop.

**The converter needs transformers 4.57.** llama.cpp pins 4.57.6. Under 5.23, `AutoConfig` renames Qwen3.8's `full_attention` layers to `indexed_attention`, and the converter then wrote every `compress_ratios` entry as 0. So `--convert-python` runs the converter under a 4.57 environment, while the model itself is built under 5.23 for the three families that need it.

## Results

### Same goldens, tiny models

`tools/ref/check_harness.py` loads each script's committed tiny GGUF with the script's own tiny config through `ref_hf.py`, records the same prompts, and compares with the committed golden and with the script itself run on this desktop. Integer tensors (tokens, expert choices) must match exactly, logits within 1e-5, other floats within 1e-4 (the engine's bar for hidden states). Logs: [tiny-goldens-457.log](2026-12-05-ref-harness/tiny-goldens-457.log), [tiny-goldens-523.log](2026-12-05-ref-harness/tiny-goldens-523.log).

| Family | Against the committed golden (worst logits, gen logits, hidden) | Against the script on this desktop |
|---|---|---|
| OLMoE | 1.2e-6, 2.2e-6, 4.8e-7 | identical |
| Qwen3-MoE | 1.7e-6, 1.9e-6, 9.5e-7 | identical |
| Qwen2-MoE | 2.2e-6, 2.2e-6, 1.8e-6 | identical |
| Mixtral | 2.5e-6, 2.0e-6, 1.4e-6 | identical |
| DeepSeek V3 | 2.6e-6, 3.3e-6, 4.8e-6 | identical |
| gpt-oss | 4.0e-6, **1.18e-5**, 5.3e-6 | identical |
| Qwen3.5-MoE | 6.1e-6, 6.6e-6, 8.1e-6 | within 2.1e-6 |
| Qwen3.8-Flash-Next | 1.4e-6, 1.9e-6, 4.2e-6 | within 1.2e-6 |
| GLM-5.3-Flash | 7.5e-6, 9.4e-6, 1.1e-5 | within 5.5e-6 |

Every token and expert choice matches. The 6 transformers 4.57 families are bit-identical to their scripts. The 3 on 5.23 differ by up to 5.5e-6, because transformers' own expert loop sums in a different order than the scripts' lazy experts.

**gpt-oss's generated logits are 1.18e-5 off the golden, past the 1e-5 bar.** The difference comes from this machine, not the harness: on this desktop, `ref_gptoss.py` itself writes different GGUF bytes and records a golden 7.4e-6 off the committed one, and the harness matches the script exactly. The committed golden was made on `gx10-02` (Nov 18). Run there with the same transformers versions ([tiny-goldens-gx10-02.log](2026-12-05-ref-harness/tiny-goldens-gx10-02.log)), the harness reproduces 7 of the 9 committed goldens bit for bit: Qwen2-MoE, Mixtral, DeepSeek V3, gpt-oss, Qwen3.5, Qwen3.8 and GLM. OLMoE's and Qwen3-MoE's goldens were made elsewhere, and come within 2.7e-6. So on the machine where they were made, the harness and the scripts are the same program.

### Same goldens, real models

The harness loaded each real GGUF with the model's Hugging Face config, took the prompts from the existing golden, and recorded them the way the per-family script did. It was compared against that golden with the engine's real-model bar, 1e-2 on logits. Logs: [real-olmoe.log](2026-12-05-ref-harness/real-olmoe.log), [real-qwen3-30b.log](2026-12-05-ref-harness/real-qwen3-30b.log), [real-mixtral.log](2026-12-05-ref-harness/real-mixtral.log), [real-moonlight.log](2026-12-05-ref-harness/real-moonlight.log), [real-gptoss.log](2026-12-05-ref-harness/real-gptoss.log), [real-qwen36.log](2026-12-05-ref-harness/real-qwen36.log).

| Model | Golden | Tokens and experts | Worst logits | Worst hidden | Time |
|---|---|---|---|---|---|
| OLMoE-1B-7B-0924-Instruct, Q8_0 | `olmoe_generate.tfref` (TASK-24): 3 prompts, 64 greedy tokens each | all the same, including all 192 generated tokens | 1.5e-5 | 3.1e-5 | 17 min, CPU |
| Qwen3-30B-A3B, Q8_0 | `qwen3_forward.tfref`: 3 prompts, 48 layers | all the same (148 integer tensors) | 1.5e-4 (5e-6 of the largest logit) | 1.3e-3 (on hidden values in the hundreds) | 4 min, CPU |
| Mixtral-8x7B-Instruct, Q4_K_M (on `gx10-02`) | `mixtral_golden.tfref` (TASK-39): 3 prompts, 32 greedy tokens each | all the same | 0 (bit for bit) | 0 | 69 min, CPU |
| Moonlight-16B-A3B-Instruct, Q4_K_M (on `gx10-02`) | `moonlight_golden.tfref` (TASK-39): 3 prompts, 32 greedy tokens each | all the same, and the choice gaps too | 0 (bit for bit) | 0 | 8 min, CPU |
| gpt-oss-20b, MXFP4 (on `gx10-02`) | `gptoss_golden.tfref` (TASK-39): 3 prompts, 32 greedy tokens each | all the same | 0 (bit for bit) | 0 | 22 min, CPU |
| Qwen3.6-35B-A3B, Q8_0 (on `gx10-02`) | `qwen35_generate.tfref`: 3 prompts, 32 greedy tokens each | all the same | 0 (bit for bit) | 0 | 7 min, CPU |

Qwen3-30B's closest router choice is only 2.2e-7 apart, and the harness still picked the same experts as the golden. OLMoE and Qwen3-30B ran on this desktop. The other four goldens are on `gx10-02`, and ran there after TASK-32's run ended at 19:30, with 32 generated tokens per prompt as their goldens have. All four reproduce their goldens bit for bit, on the machine that made them. Qwen3.6's golden also holds the generated tokens' choice gaps, which the recorder the harness uses for Qwen3.5 does not record; every tensor both hold is identical. There is no Qwen1.5-MoE real golden to compare with.

### Tiny models in the engine

Each converter tiny model ran through `tfswarm local` (one process) and `tfswarm shm --ranks 3 --payload f32` (split across 3 ranks), with the CPU build and the CUDA build (`--gpu`, RTX 5070 Ti). All 36 runs pass, with every top-1 token and expert choice the same as transformers. Logs: [split-cpu](2026-12-05-ref-harness/split-cpu/), [split-gpu](2026-12-05-ref-harness/split-gpu/).

| Family | Worst logits, CPU (local and split) | Worst logits, GPU (local, split) |
|---|---|---|
| OLMoE | 7.5e-6 | 5.7e-6, 5.7e-6 |
| Qwen2-MoE | 4.9e-6 | 6.3e-6, 6.3e-6 |
| Qwen3-MoE | 7.6e-6 | 9.9e-6, 9.9e-6 |
| Mixtral | 2.9e-6 | 4.3e-6, 4.3e-6 |
| DeepSeek V3 | 5.2e-5 | 5.1e-5, 5.1e-5 |
| gpt-oss | 4.7e-6 | 6.6e-6, 6.3e-6 |
| Qwen3.5-MoE | 6.5e-5 | 5.0e-5, 5.0e-5 |
| Qwen3.8-Flash-Next | 7.5e-6 | 6.1e-6, 6.1e-6 |
| GLM-5.3-Flash | 1.2e-5 | 1.1e-5, 1.1e-5 |

`zig build test` runs the same 9 in one process (a new test in `olmoe.zig`): 185 tests pass on Windows. The engine's tiny check now sizes its hidden-state comparison by the residual width, so GLM's hyper-connection streams are compared whole.

The converter's models are harder than the hand-written ones in one way: the closest router choices are close. The smallest gap between the k-th and (k+1)-th expert is 2.9e-6 in Qwen2-MoE's and 4e-5 in Qwen3-MoE's. Every engine run still chose the same experts, but a seed with a smaller gap could flip one on another machine.

### A new family from the harness alone

With only its real config in `tools/ref/configs/` and no family entry, the harness made tiny models and goldens for two families the engine does not have ([new-families.log](2026-12-05-ref-harness/new-families.log)):

| Family | Loader check | Smallest router gap | Remade byte for byte |
|---|---|---|---|
| dots.llm1 (`dots1`) | 0 | 2.9e-3 | yes |
| GLM-4.5-Air (`glm4_moe`) | 0 | 5.8e-4 | yes |

Neither records router logits, so both took the DeepSeek recorder (sigmoid scores, choice gaps). The engine refuses them for now (`NotOlmoe`), which is TASK-48's table entry. Three other TASK-48 families need a small entry first:

- **ERNIE 4.5:** its router bias is stored as `moe_statics`, which gguf-py does not map back.
- **Hunyuan-A13B:** the converter asserts on the shrunk config's RoPE scaling.
- **Qwen3-Next:** its merged `in_proj_qkvz` and `dt_bias` need the same splitting Qwen3.5's got.

## Not done

- **GLM-5.3-Flash and Qwen3.8 real goldens:** GLM's took 10 hours with its script's lazy dense layers, which the harness does not have, and Qwen3.8's GGUF is gone. Neither was rerun.
- **The per-family scripts stay,** as the task says, until the harness replaces their real goldens too.

## Reproduce

```
# transformers 4.57 environment, with llama.cpp's gguf-py on PYTHONPATH
python tools/ref/check_harness.py olmoe qwen3 qwen2moe mixtral deepseek gptoss
python tools/ref/ref_hf.py --tiny olmoe --llama-cpp LLAMA_CPP --check
# transformers 5.23 environment
python tools/ref/check_harness.py qwen35 qwen38 glm53
python tools/ref/ref_hf.py --tiny glm5_next --llama-cpp LLAMA_CPP --convert-python PY457 --check
# a real model
python tools/ref/ref_hf.py --gguf MODEL.gguf --config config.json --prompts-from GOLDEN.tfref --generate 64 --out harness.tfref
python tools/ref/check_harness.py --real GOLDEN.tfref harness.tfref
```

Tools: llama.cpp `ffc87c3a`, transformers 4.57.1 with torch 2.9.0 (CPU), and transformers 5.23 with torch 2.15, on Windows 11.
