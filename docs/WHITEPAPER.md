# TensorFold-Swarm: running large MoE models across small machines

Architecture and benchmark report. Luke Hinojosa, December 8, 2026. Version 1.1.0.

## Summary

Mixture-of-experts (MoE) language models are large, but each token uses only a few of their experts. TensorFold-Swarm uses this to run models on hardware people already have. It spreads a model's experts over several machines, or streams them from a solid-state drive, and sends each token only to the experts it needs.

The engine is written in Zig, with CUDA kernels, and its benchmark machine is the NVIDIA DGX Spark. The main results:

- **Models too big for one machine run.** GLM-5.3-Flash (170 GB) runs at 7.4 tokens per second over two 128 GB Sparks, or 2.9 on one Spark that streams its experts from the drive.
- **Splitting a model that already fits makes it slower.** Every layer waits for the slowest machine, so more machines add capacity, usually not speed.
- **The network is fast where it has to be.** A packet crosses the cable between two Sparks in 4.4 µs, 1.3 times what the standard RDMA test tool takes.
- **Choosing what stays in memory matters a lot.** Keeping the most used experts in fast memory more than doubled speed compared with an even split of the same size.
- **Guessing ahead helps only sometimes.** The engine predicts 82% of the experts a token will need two layers later. That sped up one streamed model by 7 to 13%, and slowed another by 1 to 7% at most cache sizes.
- **Results match the reference.** Generated tokens match Hugging Face transformers on nearly every model checked. Two models miss the strict check on long prompts, [explained below](#correctness).

Every figure and table names the hardware and software that produced it, listed under [Setups](#setups), and links to the raw data.

## Why experts can be spread out

In an MoE model, most of the weights belong to experts: small networks, many per layer. A router in each layer picks a few of them for each token. In OLMoE-1B-7B, each layer has 64 experts and uses 8 per token. The rest sit idle in memory.

This gives two ways to run a model that is too big for one machine:

- **Split it:** put different experts on different machines, and send each token to the machines that hold its experts.
- **Stream it:** keep some experts in memory and read the others from the drive when a token needs them.

Both have a cost. Splitting adds a network round trip to every layer. Streaming adds a drive read whenever a needed expert is not in memory. Most of the design below reduces those two costs.

## Architecture

![The router sends hidden states to expert processes on other machines and adds up their results](images/whitepaper/architecture.svg)

**Figure 1.** One router and any number of expert processes, up to 63. No data.

A run is a set of processes called ranks. Rank 0 is the router. It serves the chat page and the API, runs attention, keeps the KV cache (the model's memory of the conversation), and picks the experts. The other ranks only run experts. For each layer:

1. Rank 0 runs attention and picks each token's experts.
2. It sends each token's hidden state to the ranks that hold those experts, and runs its own experts meanwhile.
3. Each rank groups its calls into GPU jobs and sends the results back.
4. Rank 0 adds the results in a fixed order, so the order they arrive in does not matter.

### Network

Every link uses the same 7,552-byte packet, which carries one token's hidden state with a checksum ([wire format](wire-format.md)). Vectors too large for one packet take several. Three transports carry it:

- **RDMA** between Sparks: the network card writes each packet straight into the other machine's memory. The receiver grants credits, so a sender waits when the receiver's buffer is full and never overwrites it.
- **TCP** between any other machines.
- **Shared memory** between processes on one machine.

### Memory and storage

The dashboard plans where each expert goes: GPU memory first, then main memory, then the drive. It counts how often each expert is used and gives the most used ones the fastest memory. Experts on the drive load through a cache, with reads that bypass the operating system's own cache (`io_uring` on Linux). A missing expert is loaded on demand, so a miss costs time and does not change the output.

### Lookahead

After a layer's attention, rank 0 applies the router from two layers ahead to the current hidden state and guesses which experts will be needed there. The ranks that hold them start loading. The real router still makes the choice, so a wrong guess only wastes a read. The predictor needs no training.

### KV cache

On long prompts the KV cache can outgrow memory. The engine can store it in smaller number formats, and move the middle of the context to the drive. It can also save a prompt's KV cache and reuse it.

### Running a cluster

A tracker watches which machines are alive, and the router refuses to send work to one that stops responding. Machines download only the parts of a model they need, from Hugging Face or from each other. People use the dashboard to pick machines, load models and chat.

## Network results

Table 1 compares the engine with `perftest`, the standard RDMA benchmark, over the cable between two Sparks. The engine's time includes checking every packet and one copy, which `perftest` skips.

**Table 1.** Two Sparks, 7,552-byte messages. Setup [B](#setups). Data: [two-Spark report](../bench/rc/2026-11-11-two-sparks.md). These runs' output was not kept, so the report is the only record.

| Measure | perftest | This engine | Ratio |
|---|---|---|---|
| One-way latency, median | 3.34 to 3.41 µs | 4.38 to 4.44 µs | 1.30 |
| One-direction bandwidth | 106 Gb/s | 98.3 Gb/s (median) | 0.93 |

Figure 2 compares the three transports on one machine, where RDMA loops back inside the network card. TCP's latency is close to RDMA's only because nothing leaves the machine. Between the desktop and a Spark on the campus network, a round trip took about 2 ms.

![Latency and throughput of shared memory, RDMA and TCP](images/whitepaper/transport.svg)

**Figure 2.** Two processes on one Spark, medians of 5 runs. Dots are the median packet, and bars run from the fastest packet to the 99th percentile. Setup [A](#setups). Data: [transport logs](../bench/final/2026-11-21/transport).

## Drive results

![Read speeds of the drive, the reader and the loader](images/whitepaper/storage.svg)

**Figure 3.** Reading from the Spark's NVMe drive, medians. Setup [A](#setups). Data: [drive logs](../bench/final/2026-11-21/setup), [first loads](../bench/final/2026-11-21/storage), [repeated loads](../bench/final/2026-11-21/followup/loader).

The engine's reader gets 94% of the speed that `fio`, a standard drive benchmark, measures. The first load of a file is slower. The likely cause is the operating system dropping its own cached copy of the file first, but confirming that needs root access, which we did not have.

## Speed on one machine

![Generation speed of 13 models on one Spark](images/whitepaper/speed.svg)

**Figure 4.** One process, every expert in memory. Setup [A](#setups) for OLMoE, Qwen1.5, Qwen3, Qwen3.6 and Mixtral (medians of 3 runs), [E](#setups) for Qwen4, and [D](#setups) for the rest (one run each). Data: [November](../bench/final/2026-11-21/speed), [December](../bench/olmoe/2026-12-07-gpu-kernels/logs), [Qwen4](../bench/olmoe/2026-12-07-qwen4/logs).

The models use different weight formats (mostly 8-bit or 4-bit), so Figure 4 shows what each runs at and does not rank the designs. The November models have not been rerun on the December build. Bolt and Jamba were only run at 512.

Most models slow down with context because attention reads everything before it. Qwen3.6 and Granite 4 H keep a fixed-size state in most layers, and barely slow down.

The largest speedup came from moving more work to the GPU. Until December, several attention types ran on the CPU (Table 2). Jamba did not change, because its Mamba-1 layers are still on the CPU.

**Table 2.** Generated tokens per second before and after the new GPU kernels. GLM runs on two Sparks and the others on one. Setup [D](#setups). Data: [GPU kernel logs](../bench/olmoe/2026-12-07-gpu-kernels/logs).

| Model | Context | Before | After |
|---|---|---|---|
| Moonlight-16B-A3B | 512 | 23.9 | 56.9 |
| Moonlight-16B-A3B | 4,096 | 6.2 | 54.1 |
| gpt-oss-20b | 512 | 25.9 | 50.3 |
| gpt-oss-20b | 4,096 | 6.3 | 48.4 |
| DeepSeek-V2-Lite | 4,096 | 6.2 | 43.3 |
| GLM-5.3-Flash | 8,192 | 3.82 | 7.32 |

## Speed across machines

![A second GPU raises speed; a slow link lowers it](images/whitepaper/scaling.svg)

**Figure 5.** Top: OLMoE, 30 minutes on one Spark and 40 on two. Setup [B](#setups). Data: [two-Spark logs](../bench/rc/2026-11-11-two-sparks). Bottom: median reply of a three-turn chat. Setup [C](#setups). Data: [chat logs](../bench/trace/2026-11-20-desktop-gpu).

The top of Figure 5 shows two Sparks generating 2.7 times as fast as one. That comparison needs care: on one Spark, the two processes shared a GPU. A single process on one Spark reached 96.7 tokens per second with a later build (Figure 4), well above both. **OLMoE fits on one Spark, so splitting it only costs speed.** Split four ways on one Spark, that same build fell to 49.0.

The benefit is capacity. GLM-5.3-Flash does not fit on one Spark:

**Table 3.** GLM-5.3-Flash (170 GB). Setups [A](#setups) (one Spark), [D](#setups) (two Sparks) and [H](#setups) (131,040). Data: [one Spark](../bench/final/2026-11-21/storage), [two Sparks](../bench/olmoe/2026-12-07-gpu-kernels/logs), [131,040](../bench/olmoe/2026-11-17-glm53/two03).

| Run | Context | First token | Tokens per second |
|---|---|---|---|
| One Spark, streaming, older kernels | 512 | 136.0 s | 2.86 |
| Two Sparks, older kernels | 512 | 19.4 s | 4.14 |
| Two Sparks | 512 | 17.6 s | 7.40 |
| Two Sparks | 8,192 | 276.9 s | 7.32 |
| Two Sparks, older kernels | 131,040 | 6,367 s | 2.82 |

Long prompts are slow on this model. The longest took 1 hour 46 minutes, most of it running experts.

Slow links are costly, as the bottom of Figure 5 shows. A desktop GPU 2 ms away added about 2 ms to each of Qwen3's 48 layers, so each token took 161 ms instead of 69.

## Experts that do not fit in memory

### Cache size and lookahead

![Speed rises with cache size; lookahead helps Qwen3 but not GLM](images/whitepaper/cache.svg)

**Figure 6.** Experts streamed from the drive on one Spark at 512 tokens of context, one run per point. Setup [A](#setups). Data: [GLM](../bench/final/2026-11-21/storage), [Qwen3](../bench/final/2026-11-21/fixup).

A larger cache is the reliable way to go faster. The predictor is accurate: on OLMoE it found 82.7% of the needed experts two layers ahead on encyclopedia text and 82.2% on code, for under 2% of the compute time ([report](../bench/olmoe/2026-11-10-lookahead.md)). The speed gained is smaller than that suggests:

- **Qwen3:** 7 to 13% faster.
- **OLMoE on two Sparks:** 17 to 23% faster ([report](../bench/olmoe/2026-11-11-two-sparks.md)).
- **GLM-5.3-Flash:** 6% faster with the smallest cache, and 1 to 7% slower with larger ones. Misses are common, so the predictor's reads compete with urgent ones for the drive.

These are single runs, so differences of a few percent may be noise.

### Placement by use

![Placing experts by use more than doubles speed](images/whitepaper/placement.svg)

**Figure 7.** Qwen3-30B-A3B over two processes on one Spark, each limited to 8 GB of fast memory, with the rest streamed. Setup [F](#setups). Data: [placement log](../bench/serve/2026-12-04-placement/spark-run56-policies.log).

Every run in Figure 7 keeps the same number of experts in memory. Only the choice of experts differs. Keeping the most used ones gives 9.1 to 12.1 tokens per second instead of about 4. Some of the counts came from the same test requests, so varied use may gain less.

## Long contexts

![Compact KV formats are faster at every length](images/whitepaper/kv.svg)

**Figure 8.** Qwen3-30B-A3B on one Spark, by context length and KV format. The 32k bars are the mean of 2 runs, and the rest are single runs. Setup [A](#setups). Data: [KV logs](../bench/final/2026-11-21/kv).

The 8-bit format is 1.7 to 2.6 times as fast in memory, because attention reads a quarter of the data. It also changes some generated tokens, so the exact 32-bit format is the reference.

Moving the middle of the cache to the drive gives exactly the same output, but at 0.5 to 1.8 tokens per second it is a last resort. Reusing a saved prompt helps more in daily use: the first token of a 16k prompt came in 0.56 s instead of 20.2 s ([report](../bench/final/2026-11-21.md)).

## Correctness

Each model's output is compared with Hugging Face transformers on the same weights: the scores for the next token, the experts chosen, and the generated text. With exact 32-bit values sent between machines, splitting a model or streaming its experts gave the same tokens in the runs checked. The default 8-bit values use less network but round, and do not pass the strict check.

Two models needed a closer look. On a 2,600-token prompt, GLM-5.3-Flash and Qwen4 choose a different expert 2 to 3% of the time. Both often have near-ties between experts, where a rounding error decides. To test whether that explains it, we added noise of about one part in a million to the input of transformers and compared it with itself.

![The engine differs from transformers about as much as transformers with noise does](images/whitepaper/noise.svg)

**Figure 9.** Expert choices that differ from plain transformers on a 2,600-token prompt. Setups [G](#setups) (GLM) and [E](#setups) (Qwen4). Data: [GLM](../bench/olmoe/2026-11-17-glm53/accuracy), [Qwen4](../bench/olmoe/2026-12-07-qwen4/logs).

Qwen4's difference is almost the same as the noise alone causes. GLM's is larger than in its noise run, 2.76% against 2.06%. We treat both as rounding, and the generated text of Qwen4 matches fully. GLM's pass mark was lowered to just under its noise run's agreement. Qwen4's was left alone, so it still reports a failure on this prompt.

## Reliability

We left Qwen3-30B-A3B serving chats for 17.4 hours. It answered 2,136 messages (878,036 tokens) without an error. Speed stayed between 14.2 and 14.6 tokens per second, and the router's memory grew by 5.1 MiB.

![Speed and memory stayed flat for 17.4 hours](images/whitepaper/soak.svg)

**Figure 10.** A 17.4-hour run of Qwen3-30B-A3B over four processes on one Spark. Setup [A](#setups). Data: [soak logs](../bench/final/2026-11-21/soak).

Other tests:

- **A machine fails:** the tracker noticed a killed process in 52 ms and a frozen one in 0.79 s ([report](../bench/tracker/2026-11-11.md)).
- **A load spike:** with capacity limits on, steps three times the usual size took at most 0.7 s instead of 1.7 s, by dropping the lowest-weighted expert calls. This changes the output, so it is off by default ([report](../bench/rc/2026-11-16-guardrails.md)).
- **A hang, probably fixed:** a 128k prompt over two Sparks stopped partway, most likely because both sides were waiting for credits. It finished after that was fixed ([report](../bench/olmoe/2026-11-17-glm53.md)).

**One problem is unexplained.** In a 30-minute two-Spark run on November 11, round 164 was slow and gave different output. A 40-minute repeat with added checks did not show it again ([report](../bench/rc/2026-11-11-two-sparks.md)).

## Limits of these results

- **Builds differ.** The engine changed weekly, so differences between setups are not only the hardware's.
- **Shared machines.** In setup B, the second Spark was also holding another group's model in memory.
- **Few repeats.** Many points are single runs.
- **No comparison with other engines.** We did not benchmark llama.cpp, vLLM or others on this hardware.
- **Few machines.** The RDMA results here use at most two Sparks. Three have run together, but that recording was not kept.

## Future work

These are not built yet:

- **Compressed experts on the drive:** cut after a study. The best possible saving in load time was 6 to 8%, below the 10% we required ([study](../bench/storage/2026-11-11-compression.md)).
- **Other GPUs:** Vulkan, starting with Intel's, and Metal for Macs both wait for hardware to test on.
- **Mamba-1 on the GPU:** Jamba's remaining CPU work.
- **More models and formats:** listed in the [plan](../Plan.md).

## Setups

All Spark runs used optimized builds (Zig 0.17.0) with GPU support. A DGX Spark is an NVIDIA GB10 with 20 Arm cores, 128 GB of memory shared by CPU and GPU, an NVMe drive and ConnectX-7 networking. Both Sparks ran Linux 7.0.0-1019-nvidia with NVIDIA driver 580.178.04. November's versions are recorded with its runs, and December's in [this file](../bench/platform/versions-2026-12-08.txt).

| Setup | Date | Machines | Commit | Records |
|---|---|---|---|---|
| A | Nov 21 to 22 | Spark gx10-02, otherwise idle | `f3873c4` | [Report](../bench/final/2026-11-21.md), [versions](../bench/final/2026-11-21/setup/versions.txt) |
| B | Nov 11 | Sparks gx10-02 (otherwise idle) and gx10-03 (also holding another group's 96 GB model), one cable | `f07b91a`, plus extra checks in the 40-minute run | [Report](../bench/rc/2026-11-11-two-sparks.md), [versions](../bench/rc/2026-11-11-two-sparks/versions.txt) |
| C | Nov 20 | Spark gx10-02 and a Windows desktop (RTX 5070 Ti, driver 617.42, i7-12700K), campus network | `23c64d3` | [Report](../bench/trace/2026-11-20-desktop-gpu.md) |
| D | Dec 7 | Spark gx10-02; for GLM, also gx10-03 (idle) | `15806b6` (before: `dacfbd4`) | [Report](../bench/olmoe/2026-12-07-gpu-kernels.md) |
| E | Dec 7 | Spark gx10-02 | `40581a0`; transformers 5.23 | [Report](../bench/olmoe/2026-12-07-qwen4.md) |
| F | Dec 4 | Spark gx10-02 | `00517d4` | [Report](../bench/serve/2026-12-04-placement.md) |
| G | Nov 18 | Spark gx10-02; transformers on the desktop's CPU | `14cf7b8`; transformers 5.23 | [Report](../bench/olmoe/2026-11-17-glm53.md) |
| H | Dec 5 | Sparks gx10-02 and gx10-03, one cable | Nov 20 build with the fix in `6a451a4` | [Report](../bench/olmoe/2026-11-17-glm53.md) |