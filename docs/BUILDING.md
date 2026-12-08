# Building and running everything

The [README](../README.md) has the quick version. This page covers every program, check, and benchmark.

## Web inspector

Requires Node.js 22 or newer.

```bash
cd web
npm ci
npm run dev
```

Then open the URL Vite prints (usually http://localhost:5173/inspector.html) for the simulator.

`npm run build` writes the static site to `web/dist/`, and `npm run preview` serves it:
- Its main page, `index.html`, is the engine's own 2D page (`web/live.html`) in showcase mode. `scripts/showcase.mjs` builds it, with the recordings listed in `web/showcase.json` copied beside it and labeled. That page never connects to an engine.
- `inspector.html` is the simulator.
- `scripts/check-bundle.mjs` then fails the build if the site holds an executable or installer, a page without a Content-Security-Policy, or a main page over 5 MB to load.

`npm test` checks the trace generator, that the guided mission's lessons still hold, and that the bundle check catches what it should.

## Engine

Requires Zig 0.17.0 (pinned in `.zig-version`) on Linux or WSL2. One-time setup on WSL2 (Ubuntu 24.04), from the repo root:

```bash
bash tools/setup/install-zig.sh
```

```bash
sudo bash tools/setup/wsl2-packages.sh
```

The first installs Zig into `~/tools/zig` (checksum verified, no sudo). The second installs liburing, rdma-core, fio, and the CUDA 13.0 toolkit from NVIDIA's WSL repository (the GPU driver comes from Windows).

```bash
zig build test --summary all
```

Toolchain gate (links liburing and the CUDA runtime, then calls both). Add `-During=<prefix>` if liburing is not in the system paths, as on the Sparks:

```bash
zig build gate
```

io_uring expert reader (TASK-03): unit test, then a throughput run against a 1 GiB pattern file (delete it afterward):

```bash
zig build io-test
```

```bash
zig build io-bench -Doptimize=ReleaseFast && zig-out/bin/uring_bench mk /tmp/expert.bin 1024 && zig-out/bin/uring_bench read /tmp/expert.bin --bs 256 --qd 16 --verify
```

Reference harness (TASK-06, testing only): regenerates `tests/golden/moe_tiny.tfref` from a fixed seed, or checks that the committed file still matches. Needs PyTorch (CPU build), for example in a virtual environment:

```bash
python3 -m venv ~/tools/ref-venv && ~/tools/ref-venv/bin/pip install -r tools/ref/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

```bash
~/tools/ref-venv/bin/python tools/ref/ref_moe.py --check
```

`tools/ref/ref_quant.py --check` does the same for the expert loader's fixtures (TASK-08): a GGUF file with Q8_0, MXFP4, and NVFP4 expert tensors written with llama.cpp's gguf-py, and a ModelOpt NVFP4 safetensors checkpoint.

Expert loader (TASK-08): `tfload` reads only the experts a process owns from a GGUF or ModelOpt NVFP4 safetensors checkpoint, through the io_uring reader, and checks each one against a CRC32C index written once by `tfload index`. For example, with allenai's [OLMoE-1B-7B-0924-Instruct Q8_0 GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF) (7.4 GB) in `~/models`:

```bash
zig build tfload -Doptimize=ReleaseFast && zig-out/bin/tfload index ~/models/olmoe-1b-7b-0924-instruct-q8_0.gguf && zig-out/bin/tfload load ~/models/olmoe-1b-7b-0924-instruct-q8_0.gguf --experts 0-31
```

Add `--golden FILE.tfref` (from `ref_quant.py --model ... --out FILE.tfref`) to compare the dequantized experts with llama.cpp's own dequantizer. Results: [`bench/storage/gx10-03-2026-11-05.md`](../bench/storage/gx10-03-2026-11-05.md).

OLMoE-1B-7B forward pass (TASK-10): `tfswarm` runs the model split across two processes, rank 0 with attention, router, LM head, and experts 0 to 31, rank 1 with experts 32 to 63, and compares the output with Hugging Face transformers on the same weights. Make the reference once (needs the model's `config.json` and `tokenizer.json` from [allenai/OLMoE-1B-7B-0924-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct)):

```bash
~/tools/ref-venv/bin/python tools/ref/ref_olmoe.py --gguf ~/models/olmoe-1b-7b-0924-instruct-q8_0.gguf --config ~/models/config.json --tokenizer ~/models/tokenizer.json --out ~/models/olmoe_forward.tfref
```

Then, for example over RDMA with CUDA matmuls (drop `-Dgpu=true` and `--gpu` for CPU only; `shm`, `local`, and `expert` / `router` over TCP work the same way):

```bash
zig build tfswarm -Doptimize=ReleaseFast -Drdma=true -Dgpu=true && zig-out/bin/tfswarm rdma ~/models/olmoe-1b-7b-0924-instruct-q8_0.gguf --golden ~/models/olmoe_forward.tfref --payload f32 --gpu
```

Qwen3-MoE and long context (TASK-12): every `tfswarm` mode also runs Qwen3-30B-A3B from Qwen's [Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) (32.5 GB). It has grouped KV heads, per-head QK norm, and renormalized top-8 routing. `--yarn 4` turns on YaRN rope scaling, which Qwen documents for 128k tokens (4 × its 32,768 native positions). `tools/ref/ref_qwen3.py` makes the goldens, with transformers' own `Qwen3MoeForCausalLM`; it takes the same arguments as `ref_olmoe.py`, plus `--yarn F`. With `--gpu`, attention runs on the GPU too, reading the KV cache in place, and each layer's experts run in one GPU call that also gathers their inputs and adds up their outputs. Q8_0 matmuls with more than 8 inputs run on the tensor cores: the weights' 8-bit values are exact in f16, and each input row is scaled by a power of 2 and split into two f16 parts, which keeps results closer to exact than the f32 kernel. Decode uses a kernel that reads each weight once for up to 8 inputs, and the f32 router runs on the GPU too, except for 8 tokens or fewer. Prefill attention also runs on the tensor cores, with every f32 input split into two f16 parts so results stay within about 1e-6 of the f32 kernel. `TF_GPU_ATTENTION=0` keeps attention on the CPU. `TF_ATT_KERNEL` picks an attention kernel: 1 is the first one, 2 the wide f32 one (used for decode), 3 tensor cores with 64 query rows per block, and 4 with 128. `TF_MM_KERNEL` picks the matmul kernels: 1 is the first one, 2 the tiled f32 one. Loops over tokens, and large CPU matmuls, use every CPU thread; `TF_THREADS=N` sets how many. `zig build attbench -Dgpu=true` builds a benchmark of the attention kernels (`attbench --pos 16384,65536`); `attbench --mm` times the matmul kernels instead, and `--alloc host` puts the data in pinned memory.

For a long prompt, `tools/ref/make_tokens.py --tokenizer tokenizer.json --out long.tokens FILE...` tokenizes text files. Then `--context N --tokens long.tokens` prefills N tokens `--chunk` at a time (default 2048), decodes `--generate M` tokens greedily, and reports the time to first token and the decode speed. `--kv-offload DIR` keeps only the first 128 positions and the most recent `--kv-window` (default 8192) in memory and moves the rest of the KV cache to a file in DIR on NVMe. Each layer's middle is read back through the io_uring reader while the previous layer runs. `--save F` and `--compare F` check that two runs, say all in memory and offloaded, produce the same tokens and logits bit for bit:

```bash
zig-out/bin/tfswarm local Qwen3-30B-A3B-Q8_0.gguf --gpu --yarn 4 --tokens long.tokens --context 131040 --generate 32 --save ram.bin
```

```bash
zig-out/bin/tfswarm local Qwen3-30B-A3B-Q8_0.gguf --gpu --yarn 4 --tokens long.tokens --context 131040 --generate 32 --kv-offload /path/on/nvme --compare ram.bin
```

Saved prompt prefixes (TASK-28): `--prefix-cache DIR` (with `--context`, in-memory KV cache only) saves each prompt's KV cache, tokens, and last logits to a `.tfpx` file in DIR after prefill. A later prompt reads back the longest matching saved prefix through the io_uring reader instead of prefilling it. An identical prompt takes everything, including the logits, and skips prefill. A prompt that only starts with saved tokens takes whole chunks of them and prefills the rest from there, so its chunks line up with a cold run's and its output matches a cold run bit for bit. A file is used only when its fingerprint matches: the engine build (`git describe`, or `-Dengine-build=NAME` for a tree without git), the model file's name and size, `--yarn`, `--gpu`, `--chunk`, `TF_ATT_KERNEL`, and `TF_MM_KERNEL`. A 128k Qwen3 prompt takes about 26 GB; files are never deleted automatically. Results: [`bench/olmoe/2026-11-11-prefix-cache.md`](../bench/olmoe/2026-11-11-prefix-cache.md).

Compact KV cache (TASK-27): `--kv-format bf16` or `--kv-format fp8` stores the KV cache smaller than the default f32, in any mode, on the CPU or GPU, and with `--kv-offload` or `--prefix-cache`. BF16 rounds each value to nearest even, at half the size. FP8 stores E4M3 values with one power-of-two scale per head, at about a quarter. `--kv-format bf16_fp8` keeps keys in BF16 and values in FP8, at about 2.6 times smaller, since FP8 loses most of its accuracy in the keys. Values are rounded once, as they enter the cache, and the CPU and every GPU kernel read back exactly the same numbers. Golden checks then report how far the logits move instead of failing at 1e-2. The format is part of a saved prefix's fingerprint. Results: [`bench/olmoe/2026-11-16-kv-formats.md`](../bench/olmoe/2026-11-16-kv-formats.md) and [`bench/olmoe/2026-11-16-kv-bf16-fp8.md`](../bench/olmoe/2026-11-16-kv-bf16-fp8.md).

Qwen3.6-35B-A3B (TASK-29): every `tfswarm` mode also runs ggml-org's [Q8_0 GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) (36.9 GB), architecture `qwen35moe`. Three of every four layers are Gated DeltaNet layers, a linear attention whose fixed-size state the KV cache keeps instead of keys and values. The rest use attention with 256-dim heads, an output gate, and rotary embeddings on the first 64 dimensions. Every MoE block adds a shared expert. `tools/ref/ref_qwen35.py` makes the goldens with transformers' own `Qwen3_5MoeForCausalLM` (in its own venv from `tools/ref/requirements-qwen35.txt`, since `qwen3_5_moe` needs transformers 5.23), and `--tiny` writes the small test model. With `--gpu`, the 256-dim attention and the delta rule run on the GPU. The attention uses the tensor cores, with inputs split into two f16 parts as for 128-dim heads, for prefill and decode alike; `TF_ATT_KERNEL` 1, 2 or 5 picks the plain f32 kernel instead, and `attbench --hd 256 --heads 16 --kv-heads 2` times both. A Gated DeltaNet state cannot step back, so the server's prompt reuse keeps a whole session or starts over, and `--kv-offload` and `--prefix-cache` refuse this model for now. Results: [`bench/olmoe/2026-11-16-qwen35.md`](../bench/olmoe/2026-11-16-qwen35.md).

CPU-only expert node (TASK-22): any `tfswarm` process run without `--gpu` (or built without `-Dgpu=true`) runs its experts on the CPU, so a machine with no NVIDIA GPU can be rank 1, for example `tfswarm expert` in WSL2 on a desktop with a GPU router on a Spark. When the Spark has to dial in through a relay on Windows, point the relay at the WSL2 VM's own address (`hostname -I` in WSL2), not `localhost`: WSL2's localhost relay made generation 3.7x slower ([`bench/olmoe/2026-11-11-cpu-expert.md`](../bench/olmoe/2026-11-11-cpu-expert.md)).

Any number of expert nodes (TASK-33): a split can have up to 64 processes. `shm` and `rdma` take `--ranks N` and fork N-1 expert ranks on one machine. Across machines, start each expert with `--rank R --ranks N` (`tfswarm expert MODEL --port P --rank 2 --ranks 3`) and give the router one `--peer IP:PORT` per expert, in rank order; a `tcp:` or `rdma:` prefix picks that peer's transport, so one run can mix them, and `@DEV` picks the RDMA device that reaches that peer when it is not `--dev` (as on a Spark cabled to two others). Each link uses its transport's ring size (64 slots for TCP, 256 for RDMA) unless `--slots` sets one, matching what its expert uses. A server on a split prefills in steps of at most `--max-step` tokens. Without `--placement`, the experts are split into N equal ranges, rank 0 first, and a manifest may name any rank below N. Rank 0 sends each call to the rank that owns its expert and adds the results in a fixed order, so with CPU experts a run gives the same bits over any number of processes. Results: [`bench/olmoe/2026-11-16-nodes.md`](../bench/olmoe/2026-11-16-nodes.md).

`--payload f32` is exact (two packets per expert call); `bf16` and `fp8` (the default) are smaller but round the hidden state. Results: [`bench/olmoe/2026-11-05.md`](../bench/olmoe/2026-11-05.md). A tiny random OLMoE (`ref_olmoe.py --tiny`, in `tests/golden/`) runs the same forward pass in `zig build test`, and so does a tiny Qwen3-MoE with YaRN (`ref_qwen3.py --tiny`).

Token generation (TASK-24): add `--generate 64` to the reference command to also record 64 tokens of transformers' greedy `generate()` after each prompt (written to `--out` with the rest), then add `--generate 64` to any `tfswarm` command. After the prompt check, it generates one token at a time with a KV cache and compares every token, and the logits it was picked from, with the reference. `--temperature T`, `--top-k K`, and `--seed S` sample instead (repeatable for a given seed, so not compared). `--minutes 10` then repeats the generation for 10 minutes and fails if any round's tokens or logits change or resident memory grows by 1% or more after the first round. It names each round that differs (prompt, first differing token, largest logit difference), and each process checks at exit that its weights in memory are unchanged.

Lookahead predictor (TASK-11): add `--lookahead 2` to any `tfswarm` command. After each layer's attention, rank 0 guesses the experts two layers ahead (the first layers from the token embeddings) by applying that later layer's own norm and router, keeps the top 8 + `--extra` (default 2), and sends rank 1 a prefetch hint for its share. It reports recall (the share of chosen experts that were guessed), the time spent guessing as a share of layer time, and runs every prompt and generation a second time with the predictor off to check the output is bit-identical. Rank 1 reports how long before each layer's first expert call its hint arrived. `--lookahead 1` guesses one layer ahead. `tools/ref/lookahead_study.py` measures the same recall in transformers over text files, for example WikiText-2 and HumanEval.

Expert cache (TASK-11): add `--cache N` to hold each process's experts in N slots (about 6.7 MB each for OLMoE) instead of loading them all at startup. A worker thread reads experts from the model file through the io_uring reader when a prefetch hint names them, and on demand when a call needs one that is not loaded; each expert's CRC32C is checked the first time it is read. `--pin L` keeps layers below L loaded (default 1, since layer 0 is guessed worst). Each run reports how expert calls found their expert: already loaded, loaded by a hint in time, hinted but still loading, or missed. On a GPU that reads host memory in place (GB10) the cached experts run on the GPU; on a discrete GPU they run on the CPU.

Miss handling (TASK-14): `--loaders N` sets how many threads read experts for the cache, each with its own reader (default 2). A hint whose layer has already started is dropped instead of loaded, and an expert that is not loaded when a call needs it is loaded ahead of every hint. Both ranks run the calls whose experts are ready first and the rest as their experts arrive; results are still added in a fixed order, so the output does not change. `--mispredict 0.1` replaces 10% of the guesses with wrong experts, to test all of this. With the predictor on, `--minutes M` checks every round's tokens and logits against a round run with the predictor off.

Swarm tracker (TASK-09): `tracker serve` (built by `zig build install`, Linux) keeps the live list of engine processes on TCP port 47300. Each process sends a heartbeat every 250 ms, and every change goes out to all of them at once. A process is marked unhealthy when its connection closes without a goodbye (killed) or after 1 s without a heartbeat (stopped or hung). Add `--tracker IP[:PORT]` to `tfswarm expert` (or `rdma-expert`) to announce its address and its experts, and to `tfswarm router` (or `rdma-router`) in place of `--host`. The router then waits for `--ranks N` - 1 healthy expert processes (one by default), takes each expert from the first of them (by announced rank, then tracker id) that owns it, holds any expert none of them owns itself, and stops with `error.PeerUnhealthy` instead of routing once the tracker marks any of them unhealthy. A killed expert over TCP shows up as a lost link first; the router then waits up to 2 s for the tracker's verdict, so it reports the refusal either way. `--advertise IP` sets the address an expert announces; by default it is the one the tracker sees. `tracker watch IP` prints the map on every change, and `tracker bench IP --peers 16` measures how long joins and failures take to reach every peer:

```bash
zig-out/bin/tracker serve
```

```bash
zig-out/bin/tfswarm rdma-expert ~/models/olmoe-1b-7b-0924-instruct-q8_0.gguf --port 7480 --tracker <tracker IPv4> --gpu --payload f32
```

```bash
zig-out/bin/tfswarm rdma-router ~/models/olmoe-1b-7b-0924-instruct-q8_0.gguf --tracker <tracker IPv4> --golden ~/models/olmoe_forward.tfref --gpu --payload f32
```

Operator dashboard (TASK-25, Linux): `tfswarm dashboard` runs on the machine that will hold rank 0. It serves a page where an operator signs in, approves machines as they join, loads a model across the chosen ones, and chats with it; the OpenAI-compatible API that harnesses call is the dashboard's own `/v1`. It starts the router (with `--serve` on a local port) as its own child, and each other machine runs `tfswarm node`, an agent that links to the dashboard and starts one expert rank on its command. A machine that joins is used from the next load. Start the dashboard first; on its first run it writes a random admin token to `dashboard.token` and a node secret to `node.secret`, both readable by their owner only:

```bash
zig-out/bin/tfswarm dashboard --models ~/models --listen 127.0.0.1:8080
```

Open `http://127.0.0.1:8080/` and paste the token. On each expert machine, copy `node.secret` over (with `chmod 600`), put the same model file in a models directory, and start the agent. The dashboard and each agent write a model's `.tfsum` checksum index themselves once its file has stopped changing for 10 s (`tfswarm index MODEL` does it by hand):

```bash
zig-out/bin/tfswarm node --dashboard <dashboard IPv4> --models ~/models --secret-file node.secret
```

It appears on the page as waiting for approval. Approve it on the Nodes page, tick it on the Run page, and Load. The agent and the dashboard each prove they hold the node secret, and every frame between them is signed, so a machine without it cannot join or send commands; the agent accepts only a model file name and a few numbers, never a path or a command line. Every control action needs the session from signing in (an HttpOnly, SameSite=Strict cookie) or the token as `Authorization: Bearer`, and POSTs from pages served elsewhere are refused. `/v1` is open to anyone who can reach the dashboard unless `--api-key-file F` is given. The dashboard speaks plain HTTP and binds to 127.0.0.1 by default; to reach it from another machine, give `--listen 0.0.0.0:8080` on a private network only, or put a TLS proxy in front. Over RDMA, it picks for each node the device pair whose addresses share a subnet. Over TCP, the router dials each node at the address its agent linked from; an agent behind NAT (such as WSL) gives `--advertise IP` instead, for example `--advertise 127.0.0.1` with an SSH tunnel carrying the dashboard machine's expert port back to it (`ssh -N -R 47401:127.0.0.1:47401 <dashboard machine>`). Other options: `--node-port P` (default 47310), `--expert-port P` (the first node's rank listens there, the next one port up, default 47401), `--router-port P` (default 18080), `--engine PATH` (default this `tfswarm`), and `--token-file`, `--node-secret-file`, `--nodes-file` (the approved machines, default `dashboard.nodes`), `--log-dir` (the router's log). `tools/ref/check_dashboard.py` checks the authentication from outside.

Hugging Face checkpoints (TASK-58): wherever a `.gguf` file goes, a checkpoint folder works too, as downloaded (`config.json`, `tokenizer.json`, `tokenizer_config.json` and the safetensors shards with their `model.safetensors.index.json`), with no conversion. Its `.tfsum` index goes beside the folder (`tfswarm index ~/models/OLMoE-1B-7B-0924-Instruct` writes `~/models/OLMoE-1B-7B-0924-Instruct.tfsum`), and the dashboard and agents list it by the folder's name. Supported: Qwen1.5-MoE and Qwen2-MoE, OLMoE, Qwen3-MoE, gpt-oss and DeepSeek-V3 (including Moonlight), in BF16, F16, FP8 with block scales (such as Qwen3-30B-A3B-FP8), gpt-oss's MXFP4 and NVIDIA ModelOpt NVFP4. Others are refused with a message naming what is missing. `tools/ref/ref_hf.py --model DIR --out golden.tfref` makes a transformers golden from the same folder. Results: [`bench/safetensors/2026-12-03-safetensors.md`](../bench/safetensors/2026-12-03-safetensors.md).

Chat (TASK-81): the dashboard's "Chat" page (`#chat`) talks to the loaded model, and its model button loads or switches one. Replies stream in with their reasoning folded away, and can be stopped, regenerated (earlier tries are kept), edited, or branched into a new chat. A bar shows how much of the model's weights this machine has read while it loads (a node's rank may still be reading its own share), and the button beside it cancels the load or unloads the model. Files can be attached, dropped or pasted: text up to 8 MB in any common encoding, PDFs and documents up to 64 MB (docx, xlsx, pptx, odt, ods, odp, epub; their text only), and images if the model sees them (below). What cannot be read is refused with the reason, such as a scanned PDF. A message too long for the context goes back in the box instead of into the chat. The settings panel holds each chat's system prompt, thinking and effort, sampling, length limit and stop strings. Chats are kept in the browser (IndexedDB), not on the dashboard, so each browser and each address the page is opened at (`localhost` and `127.0.0.1` differ) has its own, and signing out does not remove them. Export, import and delete are in the Chats menu. Math is shown as its source.

Long files (TASK-75): a file over 8,000 tokens, or over a quarter of the context, is not sent whole. A model that calls tools is given three for looking in the chat's files: `search_files` (the passages that match some words best, ranked by BM25), `grep` (a regular expression) and `read_file` (a range of lines). They run in the browser, and each call shows above the reply. A model without tools is sent the passages that match each message instead. "Long files" in the chat's settings sends them whole.

Python (TASK-75): unless "Python" is off in a chat's settings, a model that calls tools can run programs, and the chat shows each program as it is written and what it printed. They run on the machine that serves the page (the operator, or a node for its own page), in a `tfswarm sandbox-run` process for each, on Python 3.14 inside the wasm3 interpreter; nothing has to be installed. A program has the standard library (no numpy or other packages), its own files in memory with the chat's text files among them, no network, 256 MB and 20 seconds. The process also gives up its own rights before it starts: seccomp on Linux; on Windows, an app container, which keeps it from your files and the network, the lowest integrity level, no new processes and no new machine code. `tools/sandbox/pack.py` makes the Python it carries.

Images (TASK-75): a model sees images when its vision file, an `mmproj` GGUF, is in the same folder. Only the Qwen3.5 to Qwen4 kind without deepstack is read. Model Search downloads it with the model, or put it there yourself (any name with `mmproj` in it), or pass `--mmproj FILE`. In the API, images are `image_url` parts that hold a `data:` URL of a PNG or JPEG; the server never fetches an address. An image is scaled to at most about a million pixels, or 1,024 tokens.

Tools (TASK-75): `/v1/chat/completions` takes `tools`, `tool_choice` (`auto` or `none`), and `tool` messages, for models whose chat template has them. Calls are read in the formats of Hermes and Qwen3, Qwen3.5 on, GLM, MiniMax and gpt-oss. `/v1/models` says whether the loaded model takes images (`input_modalities`) and tools.

Model Search (TASK-79): the dashboard's "Model Search" page (`#search`) finds models on Hugging Face and downloads them into the models folder. "Runs on TFSwarm" (on by default) hides what this build cannot run: an architecture, safetensors type or quantization it lacks, a dense model, a file with no chat template, or a GGUF from before April 2024, when llama.cpp changed how it stores experts. With it off, each such model shows its reason. Picking a download option also has the engine open that file's real header, in a process of its own (`tfswarm hub-check`), and Download stays off if it refuses. "Fits in memory" compares an estimate with this machine's and its online nodes' memory. Downloads pause, resume and cancel from the Downloads button, and are checked against Hugging Face's hash before they take their final name. A download interrupted by a restart is not listed again, but downloading the same file continues its `.part` file. "Across nodes", shown when an approved node is online, shares the model over the nodes you tick instead, as below, with its progress on the same page and a button to load it when it is done. Gated models need `hf.token`, as below.

Model shares (TASK-55): no machine needs the whole model. With the nodes approved and online, choose "Across nodes" in Model Search, or fill in "Share by repository" on the My Models page: a repository, a `.gguf` in it (the first part, `-00001-of-NNNNN.gguf`, of a split model), a revision, the source, and the nodes in rank order. The same request is `POST /api/shares` with `{"repo", "file", "revision", "source", "nodes"}`. Each node, and the dashboard as rank 0, fetches only its own share into a sparse file in its models folder. A share holds its rank's experts and every file's header, and rank 0 holds the rest. The source is `hf` (Hugging Face, over HTTPS to its own hosts only), `dashboard` (the dashboard's whole copy, sent over the node link) or `auto` (the dashboard's copy if it has the whole model, otherwise Hugging Face). Before anything loads, a SHA-256 relay over the shares must match the hash Hugging Face publishes for each file. On a mismatch, every piece is fetched again from a second source, what differs is replaced, and the relay runs again. "Check again" (`POST /api/shares/verify`) repeats this at any time. A shared model loads only on the nodes it was shared with, in the same order. For a gated model, put a Hugging Face token in `hf.token` beside the settings file (or in the dashboard's working folder). The dashboard then fetches those pieces itself, and the nodes never see the token. Results: [`bench/serve/2026-12-03-shares.md`](../bench/serve/2026-12-03-shares.md).

Expert placement (TASK-56): at each load the dashboard decides, for every layer's every expert, which machine holds it and in which tier: GPU memory (`vram`), host memory the GPU reads in place (`ram`), or streamed from storage through the expert cache (`nvme`, `hdd`). A Spark's memory is one tier. Nodes report their free VRAM, RAM and disk space and whether the models folder is on a spinning disk. Each node keeps what it declares for itself: `--keep-vram MB`, `--keep-ram MB`, `--keep-disk MB`, `--no-hdd` (never stream from a spinning disk) and `--no-stream` (the same fields in its settings file). Untick this machine on Run or in Rebalance (`"experts_here": false` in the API) and it holds no experts and only routes. Settings, "Expert placement", holds the policy, the latency weight, the cache slots, the memory left for each machine's runtime and caps per machine and tier. The policies:
- `tiered` (the default) puts the most used experts on the cheapest slot, where cost is the tier's speed plus the latency weight times the node's round trip.
- `equal` keeps today's owners by expert index.
- `equal_by_tier` gives every machine an equal share of each tier.

N-gram tables (Qwen4, Qwen3.8-Flash-Next, LongCat-Flash-Lite) are large, but each token reads only a few short rows, on the CPU. The router keeps them in memory if they fit. If not, it reads rows from its drive when that is an SSD. When it is a hard drive, the nearest node with the memory to spare holds them, or else several nodes split them; if none can, the router reads its hard drive. Sharing a model makes that choice and sends nodes their parts, so a model shared before 1.1.0 must be shared again to use nodes. By hand: `--tables ram|disk|nodes`, and `--table-part RANK:OFFSET:BYTES` on the router and on the rank that holds it.

Use counts come from the router, which adds every expert call to `MODEL.use` beside the model (`--use-file`, saved every 30 s). A load with no counts sends a short calibration run once the model is up, so the next load has some. A model shared with TASK-55 keeps the owners it was shared for (the planner picks them when the share is made, recorded in the share and in `MODEL.owners`), and only the tiers are chosen at load time. The Run page shows each machine's share by tier. The engine takes the same plan by hand: `--placement FILE` in the `tfplace 1` format (a line per layer, one token per expert: the tier letter `v`, `r`, `n` or `h` and the rank, such as `v0 r1 n0`). The older range manifest still reads, with every expert in memory. Results: [`bench/serve/2026-12-04-placement.md`](../bench/serve/2026-12-04-placement.md).

Peers and rebalancing (TASK-57): each node agent serves its verified share to other nodes on a peer port, 47320 by default (`--peer-port P`, or `peer_port` in its settings file; 0 serves none). Peer links are signed with the node secret, and the port must be reachable from the other nodes. When a share is sealed, every holder hashes each (layer, expert) it owns, and the dashboard keeps the hashes in `shares/MODEL.map` under its log folder. Shares made before TASK-57 have no map: share them again to rebalance them. To rebalance, choose "Rebalance across nodes" from the model's menu on the My Models page, pick the nodes after the rebalance (add a node to join it, leave one out to drop it), and press "Preview" for a dry run: the units and bytes that would move, the steps, and the expected cost now and after. "Rebalance" runs it. The same request is `POST /api/shares/rebalance` with `{"model", "nodes", "dry"}`. Each unit comes from the node that holds it if that node can be reached, then from the dashboard, then from Hugging Face, and is checked against its hash. A node that is short of disk (its free space less `--keep-disk`) gets its units in several steps. The model keeps serving until each step's switch, when the dashboard holds new requests, lets running ones finish, and loads the model again on the new owners. A node that leaves keeps its old share files; delete them by hand. Results: [`bench/serve/2026-12-04-rebalance.md`](../bench/serve/2026-12-04-rebalance.md).

Node logs: the Logs page, or "View logs" in an online node's menu, or `POST /api/nodes/logs` with `{"node", "file", "bytes"}`, reads the tail of that agent's log files (`--log-dir`, `agent.log` and each rank's log, plus the tray launcher's and the unattended service's `launcher.log`, `service.log` and `setup.log` beside its settings file); `"node": ""` reads the dashboard's own. `agent.log` and `dashboard.log` keep the end of the previous run's log, marked, so what led to a restart (such as an update) can still be read.

Node page: each agent serves the operator's page, restricted to what a node may do, on `http://127.0.0.1:47330/` (`--view-port P`, or `view_port` in its settings; 0 serves none). It shows the cluster as the operator last sent it, chats through the operator's `/v1`, and adds what this machine holds, its own logs and its settings. Loading, searching for models, approving nodes and the live view stay with the operator. Programs on the node can use `http://127.0.0.1:47330/v1` without a key. In the Windows tray, a node's click opens it. If a handoff made this machine the operator, the click and this address lead to the operator's page instead.

Trusted nodes and the cluster passphrase: set a passphrase of 8 or more characters under Settings, Cluster passphrase (`--passphrase-file`, `cluster.passphrase` beside the settings). A node started with `--passphrase-file` instead of `--secret-file` (or "Cluster passphrase" on the setup page) links with it through a PAKE, so a wrong guess learns nothing and ten wrong tries in ten minutes lock it out. It still waits for approval; once approved the dashboard sends it the node secret, kept in memory, for its peer links, and marks it trusted. Any approved node can be trusted or untrusted from its menu on the Nodes page (`POST /api/nodes/trust` with `{"name", "trusted"}`). Pieces fetched from a trusted node or helper skip their SHA-256 check, a share held only by trusted nodes skips the whole-file SHA-256 relay when it is sealed, and a trusted node's rank skips the CRC32C check when it loads (`--no-verify` on the engine). Bytes from Hugging Face are always checked.

Operator handoff: "Make it the operator" in an online approved node's menu, or `POST /api/handoff` with `{"node"}`, moves the operator role there. The loaded model stops, the dashboard sends its settings, secrets, approvals and share records over the signed link, the node starts a dashboard with them (same admin token and API key) and loads the model again on the same nodes, every online node links to it, and the old machine rejoins as a trusted node. A node that is offline at the time keeps the old address; point it at the new one by hand. A share's experts that the old operator held (its rank 0) stay on the old machine and do not move; rebalance the share to place them elsewhere. An operator with no record of a share (it was made under another operator) asks the nodes holding it which rank holds each expert before it loads, and keeps their answer as `MODEL.owners`; a node refuses a plan that gives it experts its share does not hold, and the page says why. The new operator's page listens where the old one did (loopback unless it was open to the network).

Node updates: the Nodes page shows each node's build (hover it for the platform, engine and SHA-256). "Update" on a node, or "Update all", sends the operator's own `tfswarm` build to nodes on the same platform and engine (CPU or CUDA) that run a different one and no rank (`POST /api/nodes/update` with `{"name"}`). The build goes over the node's signed link in pieces; the node refuses it while it runs a rank, a share or a move, checks its SHA-256, renames its running file to `.old` and puts the new one in its place, then starts again on it: a node under the tray launcher or the unattended service exits with 75 and is started again, and one run by hand starts itself again with the same arguments. This works for any commit the operator was built from, not only a release. Nodes on builds from before this feature need one update by hand, and only `tfswarm` is sent, not the tray launcher.

Two-process dispatch and combine check (TASK-02), over shared memory, or over TCP between two machines (start the expert first):

```bash
zig build install -Doptimize=ReleaseFast && zig-out/bin/dispatch shm
```

```bash
zig-out/bin/dispatch expert --port 7470
```

```bash
zig-out/bin/dispatch router --host <expert IPv4> --port 7470
```

The PoC check: add `--moe` to any of the three commands above to run the tiny MoE split across the two processes and compare against the PyTorch goldens (prints PASS, or exits non-zero).

```bash
zig-out/bin/dispatch shm --moe
```

RDMA transport (TASK-07, Linux with an RDMA device and libibverbs): build with `-Drdma=true`, then run the same checks over RoCE v2. Plain `rdma` runs both ranks on one machine through the NIC (HCA loopback); `rdma-expert` and `rdma-router` run them separately, swapping queue-pair details over TCP on `--port` first. `--dev` picks the device (default: the first), `--gid` the GID index (default: the first RoCE v2 IPv4 GID).

```bash
zig build install -Doptimize=ReleaseFast -Drdma=true -Dcpu=native && zig-out/bin/dispatch rdma --dev roceP2p1s0f0 --moe
```

`--latency` (one-way latency, comparable to `ib_write_lat`) and `--oneway` (one-direction bandwidth, comparable to `ib_write_bw`) work on every backend in place of `--moe`. Results: [`bench/transport/2026-11-05.md`](../bench/transport/2026-11-05.md).

```bash
zig build run
```

Cross-compile for the DGX Sparks:

```bash
zig build -Dtarget=aarch64-linux-gnu -Dcpu=cortex_a78
```

`-Dcpu=cortex_a78` keeps the ARMv8 CRC32C instructions (GB10's cores support them); without it the baseline target falls back to software CRC, about 14x slower per token.

## Engine on Windows 11 (native)

The engine (`tfswarm.exe`, TASK-40), `dispatch.exe` and `tfswarm-poc.exe` also build natively for Windows 11 x86_64. From PowerShell (5.1 or 7) in the repo root:

```powershell
.\build.ps1
```

It finds Zig 0.17.0 on PATH or in `~\tools\zig` (installing it there with `tools\setup\install-zig.ps1`, checksum verified, no admin, if missing), runs the unit tests, builds ReleaseFast into `zig-out\bin`, and runs the dispatch and `--moe` checks over shared memory and TCP loopback. `-SkipChecks` stops after the build; `-Package` also writes a zip and its SHA-256 to `dist\`. `-Model M.gguf -Golden G.tfref` also runs `tfswarm local` and `tfswarm shm` against a golden file. If PowerShell refuses to run scripts, use `powershell -ExecutionPolicy Bypass -File .\build.ps1`.

```powershell
.\zig-out\bin\dispatch.exe shm --moe
```

Windows has no `fork`, so in `shm` mode each program starts a copy of itself for every expert rank, which maps the same named shared memory (`tfswarm shm-expert`). TCP mode is the same as on Linux, and Windows and Linux processes can be each other's peer. Model files are read with unbuffered, overlapped `ReadFile` in place of io_uring.

A native Windows expert needs no WSL2 or tunnel: start `.\zig-out\bin\tfswarm.exe expert MODEL.gguf --port 7480 --payload f32` in PowerShell, then point a router at the PC's address with `--host <PC address> --port 7480`. Windows asks once whether `tfswarm.exe` may accept connections.

**GPU:** `.\build.ps1 -Gpu` builds `tfswarm.exe` with CUDA. It needs the CUDA toolkit (13.1 checked; `CUDA_PATH` names it, and the script installs 13.1 with winget if it finds none, which asks for admin) and Visual Studio's C++ tools, whose `cl.exe` nvcc uses to compile the kernels. CUDA 13.1 takes MSVC up to 19.49, so the script picks the newest 14.4x toolset (Visual Studio 2022), not Visual Studio 2026's 14.5x, and installs Visual Studio 2022 Build Tools with the C++ workload with winget if it finds none. It loads that toolset's environment (`vcvarsall.bat x64 -vcvars_ver=14.44`) before building, since nvcc otherwise sets up the install's default toolset, and Visual Studio 2026 with the 14.44 component would pair its 14.5x headers with the older `cl.exe`. The engine links `nvcuda.dll` through an import library built from `csrc/cuda/nvcuda.def`, since the toolkit's `cuda.lib` asks for MSVC's runtime libraries. By hand: `zig build tfswarm -Dtarget=x86_64-windows-gnu -Dgpu=true -Dccbin="<folder of cl.exe>"`.

`--serve` (with the built-in page and its live feed) and `--record` work as on Linux, and so do `tfswarm dashboard` and `tfswarm node` (TASK-43). On Windows the dashboard starts each engine process in a job object, which ends it, and anything it started, when stopped or when the dashboard or agent exits. A token or secret file must lie inside the user's profile folder instead of having mode 600. The build also makes `tfswarm-operator.exe` (TASK-44), a tray launcher with no console window: it runs `tfswarm setup` the first time, then `tfswarm dashboard --settings` or `tfswarm node --settings` with the settings file in `%LOCALAPPDATA%\TFSwarm` (or `TFSWARM_HOME`), and opens the dashboard through a one-time sign-in link (`POST /api/login-link` with the admin token, then `GET /signin/CODE`, which works once within 60 s). The dashboard exits with 75 when its Settings page asks for a restart, and the launcher starts it again. The menu's Preferences tick three things. "Run unattended" installs a Windows service (`TFSwarm`, after one admin prompt) that runs the dashboard or node agent as the system account from boot, before anyone signs in and after they sign out, starts it again when it exits (at once after 75, otherwise after 5 s, doubling to 5 minutes), and logs to `service.log`; the icon then shows and restarts the service instead of running its own copy, and the user who installed it may start and stop it without admin rights. The service gets the user's profile folder (`--profile`), so the token and secret checks still find their files there. "Run at startup" adds the icon to the user's Run key (and recognises the installer's startup shortcut). `tfswarm-operator.exe --supervise [--home DIR]` runs the same restart loop in the foreground, for a test; `--install-service` and `--uninstall-service` are what the ticks run. The installer stops the service while it replaces files and starts it again after, and uninstalling removes it. `--settings FILE` and `tfswarm setup` work on Linux too, with `~/.config/tfswarm` as the default folder. Still Linux only: RDMA, the tracker, the NVMe KV tier and saved prefixes, and the toolchain gate.

**Installer (TASK-45):** `.\build.ps1 -Installer` also builds `dist\TFSwarm-Setup-VERSION.exe` with Inno Setup 6 or 7, and installs Inno Setup 7 with winget if it finds neither. It needs what `-Gpu` needs, since it carries a CPU and a CUDA build of `tfswarm.exe` and installs the one chosen (CUDA by default when an NVIDIA driver is found; `/ENGINE=cpu` or `/ENGINE=cuda` chooses from the command line). It installs for the current user without admin rights, or for everyone. The version comes from `git describe`, or `-AppVersion 1.2.3`. Pushing a `v*` tag runs `.github/workflows/release.yml`, which builds the installer on a Windows runner and publishes it with the Linux packages (see [Making a release](#making-a-release)). The tray launcher checks GitHub's newest release a minute after it starts and then daily (the menu turns this off), and "Update to" downloads that release's installer, checks its size and SHA-256 against GitHub's digest, and runs it quietly; settings are kept. `TFSWARM_UPDATE_URL` points the check at another feed, for tests. Uninstalling asks whether to delete the settings folder (`/DELETESETTINGS` does so quietly). The dashboard's Load form starts with GPU ticked on the CUDA engine, which its Settings page can change, and greys it out on the CPU engine.

## Deploying the website

The site is hosted on GitHub Pages (the Dec 6 host), and any member with write access can redeploy:

1. Check it locally: in `web/`, run `npm ci && npm test && npm run build && npm run preview`.
2. Push to `main`; the [Pages workflow](https://github.com/AIForGames2026/DistributedMoEEngine/actions/workflows/pages.yml) builds, checks and publishes the site.
3. To redeploy with no code change, run `gh workflow run pages.yml --ref main`.
4. When it passes, open the [live site](https://aiforgames2026.github.io/DistributedMoEEngine/) in a private window and replay each recording.
5. On a fork, first set **Settings > Pages > Source** to **GitHub Actions**.

The main page's recordings are listed in `web/showcase.json`. During a test window, push only fixes the session needs, and list each one in the [release notes](../CHANGELOG.md).

## Making a release

1. Add the version's section to `CHANGELOG.md`; it becomes the release page.
2. Push to `main` and wait for CI.
3. Push a tag, such as `v1.1.0`. The [Release workflow](https://github.com/AIForGames2026/DistributedMoEEngine/actions/workflows/release.yml) builds the Windows installer and both Linux packages, and publishes them together once all of them succeed.

Running that workflow by hand builds everything and publishes nothing, as a rehearsal.

## Lab machine access

Lab machines are reached over Tailscale with SSH keys, never passwords stored in the repo. One-time setup from Git Bash or WSL2:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/spark_ed25519 -C "tensorfold-swarm"
```

```bash
ssh-copy-id -i ~/.ssh/spark_ed25519.pub admin@gx10-03
```

Then add a host entry to `~/.ssh/config`:

```
Host gx10-03
    User admin
    IdentityFile ~/.ssh/spark_ed25519
```

The `admin` account is shared, so all project files on a Spark live in `~/lukehinojosa/` and are activated with `source ~/lukehinojosa/env.sh`.
