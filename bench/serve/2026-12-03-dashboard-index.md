# The dashboard and node agents make model indexes themselves (2026-12-03)

Before this change, a model's `.tfsum` checksum index could only be written by `tfload index`, which is Linux only. A Windows dashboard or node therefore needed WSL2, or a copy made on another machine, before a model could be loaded. Now the dashboard and each node agent write the index themselves for any `.gguf` in their models folder that lacks one. This was the user's decision, to make it automatic rather than add a button. It isn't tracked as a task.

## What changed

- **One index writer** (`model_file.writeIndex`):
  - It is tfload's writer moved to the portable model reader, so it runs on Windows (unbuffered ReadFile) and Linux (io_uring O_DIRECT).
  - It reads one stacked expert tensor at a time and reports progress.
  - The index is written to a temporary file named with the process id, then renamed into place. A stopped or failed run leaves nothing, and a dashboard and an agent sharing one folder can't overwrite each other's temporary file.
  - `tfload index` now calls it, and `tfswarm index MODEL` does the same by hand on any platform.
- **Background indexer** (`src/indexer.zig`), started by `tfswarm dashboard` and `tfswarm node`:
  - Every 2 s it lists the folder. A `.gguf` without a usable index waits until its size and write time have held for 10 s, and on Windows until no other program has it open for writing. Only then is it indexed, one file at a time.
  - A file that changes while it is being read loses its index and waits again.
  - A file that can't be indexed is reported once, with the reason, and is tried again only if it changes.
  - The metadata-only first part of a split GGUF (GLM-5.3's `-00001-of-00002`) is skipped without a message, since its tensors are in the other part.
  - The dashboard points it at the new folder when Settings changes the models folder.
- **A stale index no longer counts:** a model is listed as loadable only when its index's first line records the file's current size. A replaced model therefore gets a fresh index, instead of failing its checksums at load.
- **Page:**
  - Each machine's Models cell lists files still being indexed, as "indexing NAME (40%)", "waiting to index" or "cannot index NAME: reason".
  - The node picker shows "still indexing this model" for a node whose copy isn't ready yet.
  - With nothing loadable yet, the model list says models will appear when ready.
  - The machine table no longer rebuilds when free memory or the indexing percent changes; both are updated in place. Indexing moves memory every second, and rebuilding the table pulled the Approve button out from under the pointer.
- **Setup page and BUILDING.md** say the index is made automatically, in place of "made with tfload index on Linux".

## Checks

| Check | Result |
|---|---|
| Unit tests | Windows 136, WSL2 140, `gx10-02` (RDMA and GPU) 140, all pass. New test: a model is listed only with an index made for its size, and a rewrite changes its size-and-time stamp |
| `tfswarm index` on Windows, OLMoE-1B-7B Q8_0 on `E:` (a hard drive) | 3,072 expert weights, 6.85 GB in 29 s; byte-identical to tfload's index from Nov 20 |
| Windows dashboard and agent, each with an unindexed hard link to OLMoE | Both indexed it in the background with progress on the page, 49 s with both reading the same drive. Approve worked while the percent climbed, and the agent's copy was greyed out in the picker until done. Both indexes are identical to tfload's |
| A run stopped during indexing | Left no index and no temporary file |
| Windows load through the dashboard, rank 0 plus the agent, f32 payloads, no prefix reuse | `check_serve.py requests` PASS (curl and `openai`, streamed and not, agree on 4 of 4, 12 to 13 tokens/s on this CPU build); `compare` PASS (the same tokens as `tfswarm local`, 4 of 4) |
| A junk `.gguf` and GLM-5.3's metadata part in the dashboard's folder | The junk file shows "cannot index junk-test.gguf: not a GGUF model file" (after this run, the message was changed from `UnknownFormat` to that wording); the metadata part is skipped with no message |
| WSL2 dashboard and agent, with OLMoE and Qwen3-30B-A3B Q8_0 | The state API showed Qwen3 at 9% on the dashboard and OLMoE at 68% on the agent, then both listed as models. Qwen3: 18,432 expert weights, 30.8 GB in 11.9 s. Both indexes are identical to tfload's |
| `gx10-02` dashboard and agent | OLMoE in 1.8 s and Qwen3 in 7.5 s, from the page cache; identical to tfload's |
| `gx10-02`, a file that grew 64 MiB a second for 20 s and stopped at 1.3 GB, short of a whole model | Not tried while it grew. Tried once afterwards, and failed with "the file ends before its last tensor (a copy cut short?)", in the log and on the page |

`tfload index` and `tfswarm index` on WSL2's mount of a Windows drive (`/mnt/e`) stop with `ReaderOpenFailed`, since that mount refuses O_DIRECT. This was true before this change, and the dashboard and agents on Windows itself are unaffected.

## Notes

- Indexes are now written owner-only on Linux (`plat.replaceFile`), where tfload used to write them readable by all. The engine runs as the same user as the dashboard or agent, so nothing reads them as anyone else.
- Indexing reads every expert byte once, so it competes for the drive with anything else running. On the desktop's hard drive, OLMoE took 29 s alone and 49 s with two indexers at once. It runs before a load is possible, but it doesn't pause if a model is already running from the same drive.
