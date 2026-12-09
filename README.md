# TensorFold-Swarm

[![CI](https://github.com/AIForGames2026/DistributedMoEEngine/actions/workflows/ci.yml/badge.svg)](https://github.com/AIForGames2026/DistributedMoEEngine/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**Run AI models too big for one computer by splitting them across several.** It works on Windows and Linux PCs and NVIDIA DGX Sparks, and you control it from your browser.

![The TFSwarm dashboard, chatting with a model](docs/images/dashboard.png)

## Get started

You need one computer to be the **operator**, which runs the dashboard. Others can join it as **nodes** to share the work.

### Windows 11

1. Download and run `TFSwarm-Setup` from [Releases](https://github.com/AIForGames2026/DistributedMoEEngine/releases/latest).
2. Choose **Host the dashboard**.
3. In **Model Search**, download a model.
4. On **Run**, load it, then open **Chat**.

**To add a PC:** install TFSwarm on it, choose **Join a dashboard**, and paste the node secret from the operator's Settings. Then approve it on the operator's **Nodes** page.

**To build it yourself:** with [Git](https://git-scm.com/downloads/win) installed, run this in PowerShell.

```powershell
git clone https://github.com/AIForGames2026/DistributedMoEEngine.git
cd DistributedMoEEngine
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\build.ps1 -Gpu
```

Leave out `-Gpu` if you have no NVIDIA GPU. The script installs any build tools it needs, and Windows may ask for permission. Then open `zig-out\bin\tfswarm-operator.exe` and continue from step 2.

### Linux (Ubuntu 24.04)

Build it, which takes about five minutes:

```bash
sudo apt update && sudo apt install -y git curl python3 xz-utils liburing-dev
git clone https://github.com/AIForGames2026/DistributedMoEEngine.git && cd DistributedMoEEngine
bash tools/setup/install-zig.sh && export PATH="$HOME/tools/zig:$PATH"
zig build install tfswarm -Doptimize=ReleaseFast
```

Start the operator:

```bash
mkdir -p ~/models && zig-out/bin/tfswarm dashboard --models ~/models
```

Open <http://127.0.0.1:8080> and sign in with the token in the `dashboard.token` file. From there it is the same as Windows, from step 3.

**To add a machine:** build TFSwarm on it, copy the operator's `node.secret` file there, and run this. Then approve it on the operator's **Nodes** page.

```bash
mkdir -p ~/models && chmod 600 node.secret
zig-out/bin/tfswarm node --dashboard OPERATOR_IP --models ~/models --secret-file node.secret
```

These Linux steps run models on the CPU. For an NVIDIA GPU, see the [build guide](docs/BUILDING.md).

> **Keep it on a private network.** The dashboard does not encrypt its traffic.

## How it works

A Mixture-of-Experts model is made of many small parts called experts, and uses only a few of them for each word. TensorFold-Swarm gives each machine some of the experts and sends each word to the machines that hold the ones it needs.

[![One word lighting up its experts on three machines](docs/images/experts.png)](https://aiforgames2026.github.io/DistributedMoEEngine/)

**[Watch recorded runs in your browser](https://aiforgames2026.github.io/DistributedMoEEngine/)**, with nothing to install.

## Learn more

| To | Read |
|---|---|
| Keep a cluster running, or fix one | [Operator runbook](docs/RUNBOOK.md) |
| Use it from your own programs | [API](docs/API.md) |
| Build for a GPU or RDMA, or see every option | [Build guide](docs/BUILDING.md) |
| See what changed | [Release notes](CHANGELOG.md) |
| See how it works and how fast it is | [Whitepaper](docs/WHITEPAPER.pdf) and [benchmarks](bench/) |
| Learn how the project is built | [Project overview](docs/PROJECT.md) and [plan](Plan.md) |

## License

[GPL-3.0-or-later](LICENSE)
