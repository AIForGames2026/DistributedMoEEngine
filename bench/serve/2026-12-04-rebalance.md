# Peer-to-peer pieces and rebalancing (TASK-57), Dec 4

A node now fetches the pieces it lacks from other nodes first, checking each against a per-(layer, expert) SHA-256, and falls back to the dashboard and then Hugging Face. An operator can rebalance a share from the dashboard: the planner makes a new placement from the use counts and the chosen nodes, only the units that change holder are copied, and the model keeps serving on the old placement until the new one is verified and switched in.

## What was built

- **Unit hashes** (`src/share.zig`, `src/share_node.zig`):
  - When a share is sealed, every holder hashes the (layer, expert)s it owns. Rank 0 hashes its own, plus every file header and small file.
  - The dashboard keeps them in a map, `shares/MODEL.map` beside its logs, with the files, the nodes in rank order and one `unit KEY SHA256` line per unit.
- **Peers** (`src/move.zig`, `src/auth.zig`, `src/sock.zig`):
  - Each node agent serves its verified share on a peer port (47320 by default; `--peer-port`, or `peer_port` in settings, 0 for none).
  - Peer links use the node secret with their own handshake labels, so a peer proof cannot pass as a dashboard one. A peer serves only ranges its verified record covers.
  - A fetching node connects with a 3 s limit. An unreachable peer, a refused link or a unit that fails its hash sends that unit to the next source: the dashboard (`want` frames on the node link), then Hugging Face (through the dashboard for a gated model).
- **Moves on a node:**
  - It checks that the units it gains fit in its free disk less `--keep-disk`, fetches and checks them, then writes the new record and index beside the old ones (`.share.next`, `.tfsum.next`) while the old share keeps serving.
  - At the commit (ranks stopped) the new files are renamed into place, and every byte outside the new pieces is punched out of the sparse file: `fallocate` on Linux, `FSCTL_SET_ZERO_DATA` on Windows.
- **Planning** (`src/placement.zig`, `src/rebalance.zig`):
  - The planner takes the current holders and keeps a unit where it is unless another rank is cheaper by more than half a cost unit, so a replan moves little.
  - The moves are split into steps whose incoming bytes fit each holder's free space. A step's sources free their bytes at its commit, so a node short of disk that also gives units away takes the rest in later steps. Moves from such holders go first. A rebalance that can never fit is refused before anything moves.
- **Dashboard:**
  - `POST /api/shares/rebalance {"model", "nodes", "dry"}` and a "Rebalance a share" section on the page, which shows the dry run: units, bytes, steps, the expected cost now and after, and each machine's bytes in and out.
  - Each step fetches with the model serving. The switch then holds new `/v1` requests (up to 3 minutes), lets requests already running finish, stops the ranks, commits every rank, saves the map and owners, and loads the model again on the new placement.
- **Fixes found by these checks:**
  - **Agent crash** (`src/move.zig`): a node's second move freed the first move's peer links with a different allocator than made them, and the agent died silently. Peers are now freed through `dropPeer`.
  - **Dropped request** (`src/dashboard.zig`): a request already running when a switch began was cut off when the ranks stopped. The switch now waits for running requests, and its hold is lifted even when a switch fails.
  - **Logits differ by placement** (`src/split.zig`, `src/wire.zig`; this predates TASK-57): until an expert rank saw its first "last call of the layer" mark, it also ran its gathered calls after a 200 µs pause. Its first layer could then be cut into jobs by timing, which can move an expert across the 8-row line between the GPU's two kernels. Routers now set `flag_marks` on every call, so a rank runs whole layers from the first call. Old ranks reject the bit, as they did `flag_last`.

## Setup

- **`gx10-02`:** one Spark runs a dashboard (rank 0, a hard link to its whole OLMoE-1B-7B-0924-Instruct Q8_0, 7.36 GB) and node agents `n1` and `n2`, each with an empty models folder and its own peer port (`run57.sh`). Every rank runs on the GPU, with f32 payloads.
- **Caps:** placement caps steer the planner. Rank 0 has no VRAM and 2.5 GB of disk, so it streams cold experts through a 64-slot cache.
- **WSL2 on the desktop:** it reaches the dashboard through `ssh -L` and `wsl_relay.py`. The peers advertise 127.0.0.1, which inside WSL2 is WSL2 itself, so no peer can reach it.
- **Bit for bit:** `same57.sh` reruns the dashboard's own ranks on the share files with their placement files. The router compares every generated token and logit (24 tokens after 256 positions) with one process on the whole file (`same/base.log`). `place57.sh` runs any placement file on the whole file.

## Checks

| Check | Result |
|---|---|
| Share to `n1` from the dashboard's copy | Verified in 25 s; `n1` holds all 1024 experts, 6.85 GB on disk |
| `n2` joins (p2), caps 3000 MB each | 554 units planned in one step. All 3.14 GB that `n2` needed came from the peer, in 15 s; the other 0.56 GB went back to rank 0, which already held it. `n1` punched down to 3.14 GB (`p2-rb.log`) |
| Use drift (p3, `hot84.use`), `n2` short of disk | 252 units around the ring (rank 0 to `n1`, `n1` to `n2`, `n2` to rank 0) in 2 steps. Step 1 took 0.31 GB from peers and 0.56 GB from the dashboard and committed. Step 2 found the agent crash above (`p3-rb.log`) |
| The same, resumed after the fix (p3b) | The planner started from the committed step 1: 53 units in 2 steps, 0.25 GB from peers, 0 failed (`p3b-rb.log`) |
| Disk never filled | `n2` ran with `--keep-disk` leaving it 150 MB. The disk's free space never went below its keep: low point 36,680 MB against 36,677 MB (`p3b-disk.log`, `p3b-keep.txt`) |
| Second drift (p4, `hot841.use`) | 183 units in 1 step, 0.66 GB from the dashboard (the holder was rank 0) |
| Wrong piece (p5) | One byte flipped in each of keys 380 to 384 on `n1` (`flips.json`), then caps moved 78 of `n1`'s units to `n2`. All 5 failed their check on `n2` and came from the dashboard: 0.49 GB from the peer, 0.04 GB from the dashboard, 5 failed (`p5-rb.log`, `n2-node.log`) |
| A node no peer can reach (WSL2, p6) | 157 units, 1.04 GB, all from the dashboard after both peers refused the connection, in 6 min 40 s over the relayed link. Every piece matches the desktop's whole copy byte for byte; sealed as rank 3 of 4 (`p6-wsl-rb.log`, `wsl-node.log`) |
| A node leaves (p7) | `wsl` left: 156 units back to rank 0, nothing copied (`p7-leave-rb.log`) |
| Serving during moves | After the drain fix, every request during p4 and p5 was answered, 28 in all. The slowest took 3.7 s, held through the switch (`p4-rb.log`, `p5-rb.log`). Before it, one request running at the switch came back empty (`p3b-rb.log`) |
| Bit for bit | p1 (`n1` alone), p2, p3, p4, p5 and p7 each match one process on the whole file, every token and logit (`same/`). p5 first differed by 7.4e-6; bisecting placements on the whole file narrowed it to key 311 alone, the pause flush above. After the fix p5 matches on the share files and on the whole file (`same/p5c.log`, `same/z-*.log`) |
| Unit tests | 168 of 168 on `gx10-02` (`unit-tests.log`); all pass on Windows |

## Limits

- **A node that leaves keeps its old share.** The dashboard tells only the ranks after a step to commit, so a leaving node's files stay on its disk until the operator deletes them. The map no longer lists that node, so a load never uses them.
- **One disk for both agents:** `n1` and `n2` share `gx10-02`'s disk, so each node's keep was checked against the disk's free space as a whole, and only `n2` had a keep.
- **WSL2's speed** (about 2.6 MB/s) is the relay's, not the move's.
