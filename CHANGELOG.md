# Release notes

## Unreleased

**Improved**
- **Website and Live View on phones:** the page scrolls as one, both diagrams show at a readable size, nothing is cut off, and buttons are big enough to tap.
- **Dashboard on phones and tablets:** labelled page buttons at the bottom of the screen, tables that read as lists, full model names, and Model Search opens a model on its own page with a way back. Node pages get the same layout.

## 1.1.1 (Dec 11)

**Fixed**
- **Live View:** it stayed on "Waiting for the engine's live feed" for Qwen4 and other models with a skipped MTP layer. The engine now sends the expert map only for the layers it runs.
- **Nodes page:** the operator's own node agent no longer shows as a second card for the same machine.
- **Chat:** a model's thinking is shown as written, so code in it keeps its asterisks instead of turning into italics.

## 1.1.0 (Dec 8)

A new dashboard with its own chat page, and many more models.

**New**
- **Chat:** a full chat page. Attach images (Qwen4), PDFs and documents, let the model search long files, and let it run Python in a sandbox.
- **Model Search:** find Hugging Face models this engine runs, then download one or share it across your machines.
- **Dashboard:** rebuilt as a sidebar of pages. Each node serves it too, without the operator's controls.
- **Cluster:** update nodes from the operator, hand the operator role to another machine, join with a passphrase, read every machine's logs, and run as a Windows service.
- **Rebalancing:** it starts from the Run page, shows its progress and recovers from being cut off. The operator can route without running experts.
- **API:** tool calls and images, with [what stays unchanged in 1.x](docs/API.md) now written down, and an [operator runbook](docs/RUNBOOK.md).
- **Whitepaper:** [how it works and how fast it is](docs/WHITEPAPER.pdf).

**Models added**
- **Run for real and checked against a reference:** Qwen3-Next, Qwen4, GLM-4.5-Air, ERNIE 4.5, Ling 2, Granite MoE, Granite 4 hybrid, Phi-3.5-MoE, DeepSeek V2, Nemotron 3.5 Bolt, Llama 4 Scout (text only), Jamba, LongCat-Flash-Lite and Grok-2.
- **Checked on small test models only:** MiniMax-M1 and M2, Hunyuan-A13B, dots.llm1, Mistral Large 3, GLM-4.6 and 4.7, Grok-1, DBRX, Arctic and DeepSeek V3.2.

**Faster:** one-Spark generation went from 23.9 to 56.9 tokens/s for Moonlight and 25.9 to 50.3 for gpt-oss-20b. GLM-5.3-Flash on two Sparks went from 4.1 to 7.4.

**Fixed**
- Models that nearly fill memory load again.
- Qwen4, and other models with a multi-token prediction layer, load when shared unevenly across machines.
- Qwen4's 22 GB n-gram table no longer goes on the GPU. A first machine without the RAM for it reads it from its SSD, or from other machines' memory if its drive is a hard drive.
- A machine short of memory no longer fails when it streams most of the first layer's experts from disk.
- The server no longer stops when a client leaves early, or on some longer prompts.
- The website's recordings play again.

**Updating:** put every machine in a cluster on 1.1.0.

**Known limits**
- The dashboard uses plain HTTP, so keep it on a private network.
- The Windows programs are unsigned, so Windows may warn before running them.
- The Linux downloads run on the CPU. [Build from source](docs/BUILDING.md) for the GPU or RDMA.

## 1.0.0 (Dec 4)

The engine, the operator dashboard and the node agent now run natively on Windows, with a setup wizard; models load straight from Hugging Face checkpoints; and nodes fetch only their share of a model, from Hugging Face, the dashboard or each other. Downloads: the Windows installer, and CPU builds for Linux x86_64 and DGX Spark.

**In this build**
- **Windows:** the engine in every mode, CUDA builds and the OpenAI server (TASK-40); the dashboard and node agent (TASK-43); a tray launcher with settings in the dashboard (TASK-44); and an installer that updates itself from GitHub Releases, checking each download's SHA-256 (TASK-45). `.\build.ps1` installs Zig, and for `-Gpu` or `-Installer` the CUDA toolkit, Visual Studio's C++ tools and Inno Setup, when they are missing.
- **Models:** every family runs from one step loop built from a table of parts, which added Qwen2-MoE with no new step code (TASK-42); Hugging Face safetensors checkpoints load as they are, with FP8, NVFP4 and MXFP4 weights (TASK-58).
- **Model shares:** each node fetches only its share from Hugging Face or the dashboard, checked against Hugging Face's SHA-256 (TASK-55); experts are placed by memory tier and use (TASK-56); nodes serve pieces to each other and the dashboard rebalances shares while the model keeps serving (TASK-57); and pieces come from every source at once over the fastest link it measures: signed UDP, direct TCP, connection reversal, hole punching or Tailscale (TASK-59).
- **Final benchmarks on one Spark:** every single-machine figure at one commit, including 58 of 58 runs bit for bit and a 17.4-hour serving soak with no errors and flat memory ([`bench/final/2026-11-21.md`](bench/final/2026-11-21.md)).

**Not in this build**
- The whitepaper (TASK-19) and the API freeze with developer documentation (TASK-20) were moved after v1 (Dec 4). The one-Spark benchmarks they draw on are done.
- Vulkan (TASK-34) and Metal with macOS (TASK-35) wait for borrowed hardware; more model families (TASK-46 to 54) follow v1.
- GLM-5.3-Flash's 128k-token prompt over two Sparks (TASK-32) waits for a second Spark.
- Mixtral and Kimi K2 safetensors checkpoints are mapped but refused until tested.
- The Linux downloads are CPU builds; build GPU and RDMA from source ([docs/BUILDING.md](docs/BUILDING.md)).

**Known bugs and limits**
- FP8 and BF16 payloads keep every top-1 token but miss the 1e-2 logits target; F32 meets it.
- GLM-5.3-Flash's long-prompt accuracy targets were lowered on Nov 18 ([write-up](bench/olmoe/2026-11-17-glm53.md)).
- A peer link's speed measured while Hugging Face shares the line is low, so later checks of that link stay lenient until its daily retry ([write-up](bench/serve/2026-12-04-swarm.md)).
- The cross-machine benchmarks are from Nov 11, 16 and 20, not re-run at this release.
- The dashboard uses plain HTTP: keep it on a private network. The binaries are unsigned, so SmartScreen may warn.

## 0.3.0-beta (Beta, Nov 20)

The website is now the engine itself: recorded chats and runs of the real engine, replayed in the browser, with each token's experts lit on the machine that ran them. Checked on the live site (Nov 20): all nine recordings play with each machine's call count matching the engine's own, and the mission page loads, with no console errors.

**In this build**
- **Generation and chat:** token-by-token generation with a KV cache, matching transformers' `generate()` (TASK-24), and an OpenAI-compatible server with a built-in chat page (TASK-30).
- **The Beta engine features:** a lookahead router that guesses the next layers' experts so they load in time (TASK-11), exact miss handling when a guess is wrong (TASK-14), a swarm tracker that expert processes join and that notices a lost one (TASK-09), a KV cache that spills to NVMe for 128k-token prompts (TASK-12), and expert processes on a CPU (TASK-22) or an RTX 30-series GPU (TASK-26).
- **Beyond the Beta plan:** any number of expert machines (TASK-33); Qwen3-30B-A3B, Qwen3.6, Qwen3.8-Flash-Next, GLM-5.3-Flash, Mixtral, DeepSeek V3, gpt-oss and Qwen2-MoE, every family run by one step loop from a table of parts (TASK-42); every GGUF quant format, tokenizers and chat templates read from the GGUF (TASK-29, 31, 32, 36 to 39); and an operator dashboard (TASK-25).
- **The website:** nine recordings, each with two diagrams at their own speeds (All experts, and One token climbing the layers), a chat that reads like a chat, and a status line with a progress bar for each. Each result links to its raw data in [`bench/`](bench/).

**Changed after Testing Session 1** ([feedback summary](FEEDBACK.md))
- The diagram now explains what it shows, step by step ([#45](https://github.com/AIForGames2026/DistributedMoEEngine/issues/45), [#53](https://github.com/AIForGames2026/DistributedMoEEngine/issues/53)).
- The front page animates the real engine's recorded runs, not a simulation ([#46](https://github.com/AIForGames2026/DistributedMoEEngine/issues/46)).
- It opens on a four-machine run whose reply describes experts correctly, and OLMoE's misleading reply carries a note ([#47](https://github.com/AIForGames2026/DistributedMoEEngine/issues/47)).
- The operator dashboard controls the machines, the router, the models and the API ([#51](https://github.com/AIForGames2026/DistributedMoEEngine/issues/51)).
- The guided mission moved to `inspector.html`, unchanged; its three issues are won't-fix ([#48](https://github.com/AIForGames2026/DistributedMoEEngine/issues/48) to [#50](https://github.com/AIForGames2026/DistributedMoEEngine/issues/50)).

**Content lock (Nov 20).** The site's pages, views and recordings, and the engine's features for v1, are locked at this build. Until v1, changes are fixes, measurements and documents only:
- **Release Candidate (`v0.9.0-rc1`, Nov 29):** the benchmark report and architecture whitepaper (TASK-19), developer documentation and the API freeze (TASK-20), and sharing the project with other developers once the site is final ([#52](https://github.com/AIForGames2026/DistributedMoEEngine/issues/52)).
- **Final (`v1.0.0`, Dec 6):** the public release and docs freeze.
- Post-v1 work in progress (GLM-5.3-Flash's 128k prompt over two Sparks, TASK-32) adds results to `bench/`, not new site content.
- **Amended Nov 20:** the native Windows engine (TASK-40) and the native Windows dashboard and node agent (TASK-43), and the Windows tray launcher with settings in the dashboard (TASK-44), are pulled in before v1. They add Windows code; Linux builds and tests are unchanged.

**Not in this build**
- Compressed expert streaming (TASK-13) was cut on Nov 11.
- GLM-5.3-Flash's 128k-token prompt over two Sparks: the first run hung, and a fix for the cause found (a credit deadlock in the transport) is in this build but not yet run on the real model.
- The engine on native Windows (TASK-40), Vulkan (TASK-34) and Metal (TASK-35): Windows runs the two-process check only.
- GPU and RDMA builds are not in the downloads; build them from source ([docs/BUILDING.md](docs/BUILDING.md)).

**Known bugs and limits**
- At 1x, All experts can wait on one layer for a long time where the recording did (16.8 s on the four-machine run's first prompt layer), since it plays at the recorded pace.
- The live view shows only rank 0's expert cache.
- FP8 and BF16 payloads keep every top-1 token but miss the 1e-2 logits target; F32 meets it.
- GLM-5.3-Flash's long-prompt accuracy targets were lowered on Nov 18 after transformers itself, with 1e-6 noise, shared only 97.9% of expert choices with its plain run ([write-up](bench/olmoe/2026-11-17-glm53.md)).
- One run of the unit tests on Nov 20 failed without naming a test, and 24 reruns passed; it is likely a timing-sensitive multi-process test.

## 0.2.0-alpha (Alpha, Nov 10)

Played through on the live site from a second machine, a laptop separate from the build desktop (Nov 5).

Changed after the Nov 8 deadline: on Nov 10, a "Desktop + laptop (RTX 3060), Tailscale" cluster option and its real result were added to the inspector. The guided mission is unchanged.

**In this build**
- Guided mission on first load: intro, three experiments with check questions, final challenge, report card, Play again, and Exit.
- The full inspector, with three clusters (including the direct TCP link measured this week), the stress trace, and loading your own trace file. It opens directly with `?explore=1`.
- A panel of results recorded on the real hardware, kept separate from the simulation and linked to the raw data.
- Engine, not part of the test session: RoCE v2 RDMA transport, GGUF and NVFP4 expert loader, and OLMoE-1B-7B split across two processes on CPU or CUDA, matching Hugging Face's output ([`bench/`](bench/)).

**Not in this build**
- No live connection to the engine: everything on the page is simulated or recorded. Traces recorded from the engine arrive with TASK-16.
- No token generation yet: the engine processes whole prompts (TASK-24).
- No lookahead router, tracker, or miss handling yet (Beta).
- The operator dashboard is post-v1 ([TASK-25](Plan.md#task-25-operator-dashboard)).

**Known bugs and limits**
- Simulated speeds assume both machines compute at full GPU speed, so they run higher than the real CPU results the report card quotes. The simulation also leaves out the direct link's bandwidth limit.
- Throughput shows in the panel before you press Run, since it comes from the trace, so the challenge can be solved without running it.
- Phones work, but the card and controls compete for a small screen. A desktop browser is recommended.
- Copy can fall back to "Press Ctrl+C" if the browser blocks clipboard access; the line is selected for you.
- Engine, off the main path: one unexplained GPU failure in 16 runs on `gx10-03` (see [`bench/olmoe/2026-11-05.md`](bench/olmoe/2026-11-05.md)), and the direct TCP link only works with the Spark connecting to the desktop.

Engine binaries are not part of this slice and classmates are not asked to run any. Operators can build from source or download them from [GitHub Releases](https://github.com/AIForGames2026/DistributedMoEEngine/releases), where each one has a published SHA-256 to verify.
