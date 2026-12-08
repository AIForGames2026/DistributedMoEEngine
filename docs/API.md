# API and stability

What a program can rely on through every 1.x release, and what may change in any of them.

| Interface | In 1.x |
|---|---|
| The chat API, `/v1` and `/health` | Stable |
| The control calls [listed below](#control-the-dashboard) | Stable |
| `include/tensorfold.h` and `include/tf_wire.h` | Stable |
| Every other header, all Zig code, and the dashboard's other `/api` calls | Internal: may change |
| Command-line options, settings files and the files TFSwarm writes | May change; the release notes say when |

**Stable** means nothing listed is removed or changes meaning before 2.0. New fields, options and calls can be added, so ignore any you don't know.

**Between machines, run one build everywhere.** An operator and its nodes do not support different builds together. The Nodes page shows each node's build and updates it.

## Chat

Any OpenAI client works with the base URL `http://<operator>:8080/v1`. It needs a key only if you set one; send it as `Authorization: Bearer KEY`.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

| Call | Does |
|---|---|
| `POST /v1/chat/completions` | Answers a chat, whole or streamed |
| `GET /v1/models` | The loaded model, its `context_length`, `input_modalities`, and whether it takes `tools` |
| `GET /health` | `{"status":"ok"}`, with no key. It does not say whether a model is loaded |

`/v1/chat/completions` reads these fields:

| Field | Notes |
|---|---|
| `messages` | Required. Roles `system` (or `developer`), `user`, `assistant` and `tool` |
| `stream`, `stream_options.include_usage` | Server-sent events |
| `max_tokens` or `max_completion_tokens` | At least 1 |
| `temperature`, `top_p`, `seed` | Temperature 0 to 2, `top_p` above 0 to 1; both default to 1 |
| `top_k` | Not in OpenAI's API; 0, the default, is off |
| `stop` | A string, or up to 4 |
| `tools`, `tool_choice` | `auto` or `none`, on models whose chat template has tools |
| `chat_template_kwargs` | `enable_thinking` and `reasoning_effort`, on models that have them |
| `return_tokens` | `true` adds the token ids to the reply's `tfswarm` object |

Images are `image_url` parts holding a PNG or JPEG as a `data:` URL, up to 32 in a request. `n` must be 1, and other fields are ignored.

A model's reasoning comes back as `reasoning_content`. Each whole reply carries a `tfswarm` object with its speed.

Errors look like OpenAI's: 400 for a bad request, 401 for a missing key, 429 when too many requests are waiting, and 503 when no model is loaded.

## Control the dashboard

Send the admin token as `Authorization: Bearer TOKEN`. POST bodies are JSON, and an error is `{"error": "why"}`. A 202 means the work has started: follow it in `GET /api/state`.

| Call | Body | Does |
|---|---|---|
| `GET /api/state` | | The fields below |
| `POST /api/load` | `{"model", "nodes", "gpu", "ctx"}` | Loads a model. Only `model` is required |
| `POST /api/stop` | | Unloads it |
| `POST /api/nodes/approve` | `{"name"}` | Lets a node join |
| `POST /api/nodes/forget` | `{"name"}` | Takes that back |
| `POST /api/shares` | `{"repo", "file", "revision", "source", "nodes"}` | Shares a Hugging Face model across nodes |
| `POST /api/shares/rebalance` | `{"model", "nodes", "dry"}` | Splits a share again; `dry` only plans it |

`GET /api/state` returns much more, but only these are stable:

| Field | Meaning |
|---|---|
| `run.state` | `idle`, `starting`, `running`, `stopping` or `failed` |
| `run.message` | What it last did, or why it failed |
| `run.model`, `run.nodes` | What is loaded or loading, if anything |
| `local.models[].name` | Models you can load |
| `nodes[].name`, `.approved`, `.online` | Each node |

For example, to load a model:

```bash
curl http://127.0.0.1:8080/api/load -H "Authorization: Bearer $(cat dashboard.token)" \
  -d '{"model": "olmoe-1b-7b-0924-instruct-q8_0.gguf"}'
```

## C headers

TFSwarm is a set of programs, not a library, so the headers are for tools that read or write its packets. Compile `csrc/tf_version.c`, `csrc/tf_wire.c` and `csrc/tf_crc32c.c` with your program and add `include/` to its include path; [`tests/abi_test.c`](../tests/abi_test.c) is an example.

| Header | Holds | In 1.x |
|---|---|---|
| `tensorfold.h` | `tf_version`, the version of these headers | Stable |
| `tf_wire.h` | The [packet layout](wire-format.md), immediates and CRC32C | Stable |
| `tf_io.h`, `tf_gpu.h`, `tf_rdma.h`, `tf_gate.h` | Calls between the engine's own parts | Internal |

A packet's size and field offsets are fixed in 1.x. Its `flags` may gain bits.
