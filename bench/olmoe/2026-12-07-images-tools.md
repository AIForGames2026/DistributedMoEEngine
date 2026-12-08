# Images, files and tools in chat (2026-12-07)

TASK-75. Qwen4-35B-A3B (UD-Q4_K_M, with its BF16 `mmproj`) on `gx10-02` now sees images, answers from documents too long to send, and runs Python in a sandbox.

## The vision encoder against transformers

| Image | Relative error |
|---|---|
| shapes.png | 1.1e-5 |
| tiny.png | 2.2e-5 |
| photo.png | 3.1e-4 |
| photo.jpg | 7e-2 |

The JPEG's difference comes from its pixels, which two decoders round differently by 1. Changing the reference's own pixels by 1 moves it 0.12.

Encoding 504 tokens takes 2.9 s on the GPU and 6.4 s on the CPU.

## The whole model

64 greedy tokens for each of two image prompts, checked one by one against transformers ([`reply.sh`](2026-12-07-images-tools/reply.sh)):

| Image | Tokens that are the reference's choice |
|---|---|
| photo.png | 64 of 64 |
| shapes.png | 63 of 64 |

At the token that differs, the reference prefers its own choice by 0.17. Noise of up to 3e-6 on the reference's inputs leaves that unchanged. Noise of 1e-5, about the encoder's error, makes the reference agree with the engine on all 64 (`noise.log`, `noise2.log`; one seed each). So rounding can explain it.

## The chat page

Tested with the real model in the dashboard's page, through a proxy to the server on `gx10-02`:
- **Images:** two in one message, described correctly.
- **Long document:** a 900-paragraph docx. The model called `search_files` and `grep`, and found the one sentence asked about.
- **Without tools** (turned off in the page): it answered from the passages the page found.
- **Refused with a reason:** damaged files, a file that unpacks to too much, audio, and old Office formats.

- **Python:** it wrote a program that totaled an attached CSV and found the 1,000th prime, ran it, and answered from what it printed.

Not tested: downloading a vision file through Model Search, and tool calls with models other than Qwen4.

## The sandbox

Python 3.14 on wasm3, inside the operator and, since TASK-82, each node. Adds about 4.5 MB to `tfswarm`.

| Program | Windows desktop | `gx10-02` |
|---|---|---|
| `1+1`, start to finish | 0.4 s | 0.17 s |
| A million-step empty loop | 0.6 s | |

What was tried, and what happened:

| Program | Result |
|---|---|
| Opens `/etc/passwd` or `C:/Windows/win.ini` | No such file |
| Starts a program, opens a socket | Not there, or not supported |
| Allocates without end | MemoryError |
| Writes a file without end | No space left (64 MB) |
| Recurses without end | RecursionError |
| Loops without end | Stopped after 20 seconds, keeping what it printed |

On `gx10-02`, `/proc` shows seccomp on for both of the process's threads. On Windows each step of the lockdown must succeed or nothing runs. No attempt was made to attack wasm3 itself.

For TASK-82, native code put inside the locked-down Windows process, as if a program had got out of wasm3, tried:

| Attempt | Result |
|---|---|
| Reads a file in the user's profile, on `D:` or on `E:` | Access denied |
| Reads a file in `C:\Windows` or Public Documents | Works: Windows shows these to every app |
| Writes to `C:\Users\Public` | Access denied |
| Opens another process to read its memory | Refused |
| Opens the registry's `Software` keys to read | Works |
| Connects to `1.1.1.1` (TCP) | Access denied |
| Connects to the node's own page on `127.0.0.1` | Timed out |
| Sends a DNS query to `1.1.1.1` (UDP) | The send reports success, but no answer comes (one does outside the sandbox) |

The bit-for-bit comparison below was run before the sandbox was added, which changes none of the model code.

## Same results

Every existing family gives the same bits as before: 56 of 56 (`record-compare.log`). Unit tests pass on Windows and `gx10-02`.
