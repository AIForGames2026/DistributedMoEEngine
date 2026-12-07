# GPU kernels for the CPU-only parts (2026-12-07)

TASK-54. Several parts ran on the CPU while the rest of a step ran on the GPU. They now have GPU kernels:
- **Faster:** decode is about 2x faster at 512 positions and 8x faster at 4,096 for Moonlight and gpt-oss-20b, and 1.8x to 1.9x faster for GLM-5.3-Flash on two Sparks.
- **Correct:** ten real models still pass their references on the GPU, and every part test passes on GB10 and on the desktop's 5070 Ti.
- **Same results:** every CPU path gives the same bits as before.
- **Expert cache:** gpt-oss can now stream its experts.

## Speeds

`gx10-02`, one process with `--gpu`, 128 generated tokens, chunks of 512 ([`speeds.sh`](2026-12-07-gpu-kernels/speeds.sh), `logs/speed-*.txt`). "Before" is TASK-53's commit. Both are release builds.

| Model | Positions | First token, before | First token, after | Decode, before | Decode, after |
|---|---|---|---|---|---|
| Moonlight | 512 | 1.47 s | 0.94 s | 23.9 tokens/s | 56.9 tokens/s |
| Moonlight | 4,096 | 25.1 s | 6.5 s | 6.2 tokens/s | 54.1 tokens/s |
| gpt-oss-20b | 512 | 10.1 s | 0.52 s | 25.9 tokens/s | 50.3 tokens/s |
| gpt-oss-20b | 4,096 | 240.5 s | 5.2 s | 6.3 tokens/s | 48.4 tokens/s |
| DeepSeek-V2-Lite | 512 | 1.47 s | 0.88 s | 21.3 tokens/s | 45.3 tokens/s |
| DeepSeek-V2-Lite | 4,096 | 26.9 s | 8.5 s | 6.2 tokens/s | 43.3 tokens/s |
| LongCat-Flash-Lite | 512 | 2.75 s | 1.75 s | 15.1 tokens/s | 40.4 tokens/s |
| LongCat-Flash-Lite | 4,096 | 53.2 s | 15.7 s | 5.0 tokens/s | 38.4 tokens/s |
| Granite 4 H tiny | 512 | 0.98 s | 0.53 s | 26.7 tokens/s | 62.4 tokens/s |
| Granite 4 H tiny | 4,096 | 7.4 s | 4.2 s | 28.6 tokens/s | 61.0 tokens/s |
| Nemotron 3.5 Bolt | 512 | 2.49 s | 1.48 s | 11.9 tokens/s | 22.5 tokens/s |
| Jamba Mini 1.7 | 512 | 2.96 s | 2.99 s | 14.9 tokens/s | 14.9 tokens/s |

Jamba is unchanged because Mamba-1 is still on the CPU.

### GLM-5.3-Flash on two Sparks

`gx10-02` and `gx10-03` over RDMA, half the experts each ([`glm.sh`](2026-12-07-gpu-kernels/glm.sh), user's decision). `gx10-03` was checked to be idle before each run.

| Positions | First token, before | First token, after | Decode, before | Decode, after |
|---|---|---|---|---|
| 512 | 19.4 s | 17.6 s | 4.14 tokens/s | 7.40 tokens/s |
| 8,192 | 343.0 s | 276.9 s | 3.82 tokens/s | 7.32 tokens/s |

Where the time went at 512 positions, over 127 decode steps (`logs/glm-*-512.log`):

| Part | Before | After |
|---|---|---|
| Experts | 7.8 s | 7.9 s |
| KDA | 11.5 s | 5.3 s |
| MLA with DSA | 7.4 s | 2.1 s |
| Router | 2.4 s | 0.3 s |

The prompt improves less because its experts take most of the time (235 s of the 277 s at 8,192), and they did not change.

## What was built

All new kernels are in `csrc/cuda/parts.cuh`. Nothing was borrowed from llama.cpp, so `THIRD_PARTY.md` is unchanged.

- **Attention for any head size:** takes any head size that is a multiple of 4, every KV format, attention sinks, sliding windows and capped scores. The tuned 128 and 256 kernels still run where they did.
- **MLA:** DeepSeek's and GLM's, in one call. With DSA, the GPU also scores and selects the positions.
- **KDA and Mamba-2:** the whole layer runs in one call. The state stays in host memory that the GPU reads and writes directly.
- **gpt-oss's experts:** biases and the clamped SwiGLU.
- **f32 matrix products for up to 8 tokens:** the only f32 kernel was built for large batches. GLM's five small KDA matrices took 1.3 of 2.4 ms per layer on it, more than its large ones (`logs/glm-profile.log`). This also sped up GLM's and Bolt's routers.
- **Expert cache:** a slot now holds an expert's biases after its weights.

The new attention, MLA, KDA and Mamba-2 kernels need compute capability 8 or above. `TF_GPU_ATTENTION=0` turns them off.

## Checks

### Real models against their references

[`check.sh`](2026-12-07-gpu-kernels/check.sh), on the GPU, with 32 generated tokens per prompt (`logs/check*`). Every top-1 token and generated token matches in all of these:

| Model | Logits, worst |
|---|---|
| Moonlight | 6.24e-4 |
| gpt-oss-20b | 1.27e-4 |
| gpt-oss-20b, experts streamed (400 slots) | 1.27e-4 |
| DeepSeek-V2-Lite | 1.96e-4 |
| LongCat-Flash-Lite | 1.87e-4 |
| Granite 4 H tiny | 7.82e-5 |
| Granite 3.1 3B | 7.20e-5 |
| Phi-3.5-MoE | 8.77e-5 |
| Nemotron 3.5 Bolt | 2.48e-4 |
| Jamba Mini 1.7 | 2.37e-4 |

**GLM-5.3-Flash** passes TASK-32's check on two Sparks (`logs/glm-golden.log`). On the 2,600-token prompt, 97.157% of expert choices match (at least 97% needed) and 99.687% of DSA's pools (at least 99.6%). One top-1 token differs, at a near-tie. Generated tokens pass.

### Long prompts

Part tests are short, so [`long.sh`](2026-12-07-gpu-kernels/long.sh) compares 4,096 positions with the build before, whose attention ran on the CPU. All 32 generated tokens match for each model, with logits within these (`logs/long.txt`; the script reports "FAIL" because it asks for identical bits):

| Model | Logits, largest difference |
|---|---|
| gpt-oss-20b | 6.10e-5 |
| Granite 4 H tiny | 4.42e-4 |
| Moonlight | 4.57e-4 |
| LongCat-Flash-Lite | 1.94e-3 |

### Part tests

`zig build parts-gpu -Dgpu=true` passes for all 39 models on GB10 and on the 5070 Ti. The GPU is within 1.44e-6 of the CPU, and a second GPU run is always identical. A new tiny GLM (`glm5_next_gpu`) has KDA heads large enough for the kernels. The tests fail if any new kernel does not run.

### Same bits

`record.sh compare` against TASK-48's baseline (`logs/record-compare.log`), 56 runs:

- **29 match bit for bit:** all 14 CPU runs, and every GPU run of OLMoE, Qwen3, Qwen3.6, Mixtral and the tiny Qwen3.8.
- **27 differ, as expected:** GPU runs of Moonlight, gpt-oss and the tiny models, which now use the new kernels. Every generated token is the same.
- **The new kernels repeat themselves:** [`self.sh`](2026-12-07-gpu-kernels/self.sh) reruns them, with lookahead, split over three, and with gpt-oss streamed. All 34 runs match bit for bit (`logs/self.txt`).

### Unit tests

`zig build test` passes 204 of 204 on `gx10-02` and 201 of 201 on Windows.

## Corrected speeds

TASK-53's speeds, and by the same signs TASK-52's, came from builds without `-Doptimize=ReleaseFast`, so they were too low. Both write-ups now have speeds from a release build (`logs/redo.txt`). Their accuracy results stand.

## Not covered

- **Still on the CPU:** Mamba-1, lightning attention, GELU experts (Grok-1) and hyper-connections (GLM).
- **Speeds on the 5070 Ti:** only the part tests ran there.
- **GLM's slow golden run:** generating in the golden check runs at 0.3 to 1.1 tokens/s. During it, only 16 of 93 GB of weights were in huge pages and the driver's fault thread was busy. A speed run had all its weights in huge pages. The cause was not found.
