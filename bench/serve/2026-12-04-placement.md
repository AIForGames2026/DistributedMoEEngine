# TASK-56: expert placement by tier and use (Dec 4)

The dashboard now plans, for every layer's every expert, which machine holds it and in which tier: GPU memory (`vram`), host memory the GPU reads in place (`ram`), or streamed through the expert cache from NVMe or a spinning disk. It plans within each node's free memory, the node's own `--keep` limits and the operator's caps.

Hardware:
- The desktop: RTX 5070 Ti with 16 GB, 64 GB RAM, models on a 16 TB HDD (E:).
- `gx10-02`: a DGX Spark with 128 GB of unified memory, models on NVMe.

Engine builds are from this commit: `zig-out-gpu56` on Windows and `zig-out-56` on the Spark, both `-Dgpu=true`. Logs and scripts are in [`2026-12-04-placement/`](2026-12-04-placement/).

## Results

| Criterion | Result |
|---|---|
| Placement | Met. On the desktop, on `gx10-02`, and in one load across both, each node's VRAM fills first, then RAM, then the rest streams. The most used experts go first, and the run panel shows each machine's share by tier. |
| Faster | Met. Qwen3-30B-A3B Q8_0 over two ranks capped at 8 GB each (16 GB of fast memory for 31 GB of experts): tiered with use counts decodes at 9.1 to 12.1 tokens/s. Equal gets 4.0 to 4.2 and equal-by-tier 4.0 to 4.1. |
| Limits | Met. In every run, each rank's experts plus its cache slots stayed within its caps and its own `--keep-ram`. |
| Same results | Met. On both machines' GPUs (f32 payloads), one process, a mixed placement in one process, and two ranks with owners changing by layer and all three tiers give the same tokens and logits bit for bit. Moving rank 1's experts to its CPU keeps all 24 tokens, with logits within 1.24e-5 (TASK-10 allows 1e-2). |

## Faster: Qwen3-30B-A3B larger than the capped fast memory

`run56.sh` starts a dashboard (rank 0) and a node agent (rank 1, `spark-b`) on `gx10-02`. Both ranks are capped at 8 GB of VRAM, which on a Spark is its one memory tier. Each policy then loads, and four chat requests of 64 tokens are timed by the router.

The plan is the same size for every policy: each rank holds 1,649 (layer, expert) pairs (7.9 GB) and streams 1,423 from NVMe through 64 cache slots. Only which experts go where differs. The table gives decode speed in tokens/s, from `spark-run56-policies.log`.

| Policy | Requests | Decode |
|---|---|---|
| tiered, first load (no use counts yet) | 4 | 4.1, 4.2, 4.2, 4.2 |
| equal (today's owners by expert index) | 4 | 4.0, 4.1, 4.1, 4.2 |
| equal by tier | 4 | 4.0, 4.1, 4.1, 4.1 |
| tiered, with use counts | 4 | 9.1, 12.1, 9.6, 10.8 |

On the first load, the tiered policy has no counts, so it ranks every expert the same and plans like the equal split. The dashboard then sends a calibration run (six prompts). The counts gathered from it, and from the equal runs' requests, are enough to keep the experts these prompts use in memory, and decode is about 2.5 times as fast. Time to first token falls from about 2.1 s to 1.1 s.

The desktop shows the same on OLMoE (one rank, VRAM capped at 3 GB: 481 pairs in VRAM, 543 in RAM, from `desktop-olmoe-policies.log`):
- equal: 16.4 to 16.8 tokens/s
- equal by tier: 16.4 to 16.9 tokens/s
- tiered: 22.4 to 28.3 tokens/s, after only seven requests of counts

The gap varies by prompt because those few counts favor the calibration prompts.

### Two faults found on the way

- **Round trip.** The first try (`spark-run56-first.log`) put every streamed expert on rank 0, so one cache did all the loading. The tiered first load decoded at 3.5 tokens/s, against 4.1 for equal. The node's round trip came from the kernel's smoothed RTT on the agent link, which carries one-way reports. Delayed acknowledgements inflate that value to tens of milliseconds, even on loopback. The planner now reads the lowest RTT the kernel has seen (`tcpi_min_rtt`, Windows `MinRttUs`), which is 0.002 to 0.005 ms here.
- **Spreading streamed experts.** Ranks whose storage costs within one unit of each other now share the streamed experts, each next-hottest one going to the rank with the least streamed use so far. This way, every cache loads its part.

## Placement and limits

- **Desktop, one rank** (OLMoE, VRAM cap 3,072 MB): 481 pairs in VRAM (3,066 MB) and 543 in RAM (3,461 MB), read by the GPU in place. 3.21 GB of host copies of VRAM-tier experts were given back.
- **`gx10-02`, two ranks** (above): 7,884 MB of experts plus 306 MB of cache slots on each rank, within 8,192 MB. Resident memory was 10.8 GB on rank 0, which also holds the other weights and the KV cache, and 8.4 GB on rank 1.
- **A node's own limit** (`spark-run56-keep.log`): rank 1 started with `--keep-ram 106000` and no operator caps. Its room came to 10,444 MB. Under the equal policy, which fixes the owners, it held 10,136 MB of experts plus a 306 MB cache, and streamed the 952 that did not fit.
- **Both machines in one load** (`cross-desktop-spark.log`): the desktop dashboard was rank 0 and a `gx10-02` agent rank 1, reached through `ssh -R` and the relayed tailnet. With the desktop capped at 3,072 MB of VRAM and 1,024 MB of RAM, and the Spark at 2,048 MB:
  - desktop: 481 pairs in VRAM (3,066 MB) and 160 in RAM (1,020 MB)
  - Spark: 257 pairs in memory (1,638 MB, plus a 0.43 GB cache) and 126 streamed from NVMe

  The order follows cost: desktop VRAM (1), Spark memory (1 plus its round trip), desktop RAM (2), then NVMe. Decode was 1.7 tokens/s, the relay's limit, as in TASK-55.

Through the tunnel, the dashboard sees the agent's link as loopback, so its RTT (0.002 ms) is the tunnel's and not the 32 ms tailnet path the experts' calls take. Placement across a relay therefore treats the far machine as near. On a direct LAN, the link's RTT is the experts' RTT.

## Same results

Each run used OLMoE, 256 prompt tokens and 24 generated, `--gpu`, f32 payloads, compared with one process holding everything (`base-gpu.log` on the desktop, `base.log` in `spark-same.log` on `gx10-02`). The placements are `mix1.place` and `mix2.place` from `mkplace.py`, where tiers cycle `v`, `r`, `n` by key and owners rotate by layer. `mix2vr.place` is the same without the streamed tier.

| Run | Desktop (5070 Ti) | `gx10-02` (GB10) |
|---|---|---|
| one process, `mix1` (VRAM, RAM, HDD or NVMe) | bit for bit | bit for bit |
| two ranks, even split | bit for bit | (not run) |
| two ranks, `mix2vr` | bit for bit | bit for bit |
| two ranks, `mix2` (all three tiers on both) | bit for bit | bit for bit |
| two ranks, `mix2vr`, rank 1 on its CPU | 24 of 24 tokens, logits within 1.24e-5 | (not run) |

The first two-rank `mix2` run differed by up to 9.54e-6, with all tokens the same. The old `--cache` path on an expert rank, with no placement at all, differed by the same amount (`cache2-gpu.log`), so the fault predates this task.

The cause was the expert process's 200 µs gather window. While a cache load held up the router, a layer's calls sometimes arrived in two parts and ran as two GPU jobs. The grouped kernels choose their layout by row count, so the bits changed. The router now marks each layer's last call to each process (`flags` bit 7, `docs/wire-format.md`), and a process that has seen the mark runs only whole layers. Every passing run has exactly 432 grouped jobs (16 layers × 27 steps); the failing ones had 434 and 442.

## Unit tests

160 pass on `gx10-02` and 157 on Windows, where 3 tests run only on Linux. New tests cover:
- the placement format and its owners
- the tiered, equal and equal-by-tier plans, limits, the latency weight, and spreading streamed experts
- use counts
- a share plan whose owners change by layer
- the disk probe
- the RTT probe
