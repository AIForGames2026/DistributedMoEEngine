# Wire Format v0

Status: **frozen for 1.x** (TASK-20). The packet's size and field offsets stay as they are; changing them bumps `TF_WIRE_VERSION` / `wire.version`. `flags` may gain bits, so every machine in a cluster must run the same build.

The format is defined twice, in [`src/wire.zig`](../src/wire.zig) and [`include/tf_wire.h`](../include/tf_wire.h). Both assert every size and offset below at compile time, and `zig build test` checks that the two agree at run time (`tf_wire_layout`).

## Token packet (7,552 bytes)

One packet carries one token's hidden state to one expert (dispatch) or one expert's output back to its origin (combine). It is written whole into a fixed-size slot of the receiver's ring. All integers are little-endian; every machine in the project (GB10, x86_64) is little-endian, so the structs are sent as-is.

| Offset | Size | Field | Type | Notes |
|---|---|---|---|---|
| `0x0000` | 8 | `token_id` | `u64` | Global sequence index |
| `0x0008` | 8 | `generation` | `u64` | Full slot generation, starts at 1, +1 each time the slot is reused |
| `0x0010` | 2 | `src_rank` | `u16` | Sending node |
| `0x0012` | 2 | `layer` | `u16` | Target layer |
| `0x0014` | 2 | `expert` | `u16` | Target expert (global index) |
| `0x0016` | 2 | `flags` | `u16` | Payload encoding (bits 0 to 1), chunk (bits 2 to 5), prefetch hint (bit 6), last call of a layer (bit 7), router marks layers (bit 8) and table rows (bit 9); see below. 0 means the default: FP8, one packet |
| `0x0018` | 4 | `gate_weight` | `f32` | Top-k gate weight, applied on combine |
| `0x001C` | 4 | `payload_len` | `u32` | Valid bytes in `payload` |
| `0x0020` | 7,168 | `payload` | `fp8_e4m3[7168]` | Hidden state; unused tail bytes are zero |
| `0x1C20` | 224 | `scales` | `e8m0[224]` | One scale per 32-element block |
| `0x1D00` | 112 | `pad` | `u8[112]` | Zero; brings the packet to 59 x 128 bytes |
| `0x1D70` | 4 | `tail.crc32c` | `u32` | CRC32C of bytes `0x0000` to `0x1D6F` |
| `0x1D74` | 4 | `tail.generation_lo` | `u32` | Low 32 bits of `generation` |
| `0x1D78` | 8 | `tail.reserved` | `u8[8]` | Zero |

### Decisions

- **7,552 bytes, not the blueprint's 7,424.** The research blueprint lists `fp8_e8m0[224]` scales but gives them only 208 bytes (`0x1C20` to `0x1CEF`). With 224 scales the packet is 32 + 7,168 + 224 + 16 = 7,440 bytes. That is padded to 7,552 (59 x 128) so every slot starts on a 128-byte boundary. This is the size measured on `gx10-03`: 3.26 us per packet in RDMA loopback ([probe](../bench/platform/gx10-03-2026-10-26.md)).
- **7,168-byte payload.** This fits DeepSeek-V3-class hidden sizes (7,168) at one byte per element. Smaller models, like OLMoE-1B-7B (2,048), set `payload_len` and leave the rest zero. A slot size per model would need a new wire version.
- **Full 64-bit generation.** An 8-bit epoch wraps after 256 reuses of a slot, which happens within seconds. The full value lives in the header. The tail repeats its low 32 bits and is written last, so a receiver that polls memory (instead of waiting for a completion) can tell a fully placed packet from a stale one.
- **CRC32C** (Castagnoli, the iSCSI polynomial) covers everything before the tail. Check value: `CRC32C("123456789") = 0xE3069283`.

### Payload encodings (`flags`, added Nov 5 for TASK-10)

The packet layout is unchanged; `flags`, reserved until now, says how `payload` holds the hidden state. A packet with `flags` 0 is exactly the original v0 packet.

| Bits | Field | Values |
|---|---|---|
| 0 to 1 | encoding | 0: FP8 E4M3 ("e4m3fn") with one E8M0 scale per 32 values in `scales`, up to 7,168 values. 1: bfloat16, up to 3,584. 2: float32, exact, up to 1,792 |
| 2 to 5 | chunk | For a vector larger than one packet holds: chunk *i* carries values *i* x max to (*i* + 1) x max. The chunks of one vector are sent back to back |
| 6 | prefetch | 1: a prefetch hint (TASK-11), not an expert call; see below |
| 7 | last call | 1: the last expert call of a layer (TASK-56); see below |
| 8 | marks layers | 1: the router sets bit 7 (TASK-57); see below |
| 9 to 15 | reserved | 0 |

`payload_len` is the byte count of this packet's values. The FP8 block scale is the smallest power of two that keeps the block within 448, E4M3's largest value; values round to nearest even. Measured on OLMoE-1B-7B (2,048 values): FP8 and BF16 each fit one packet but round the hidden state, while F32 takes two packets and is exact ([`bench/olmoe/2026-11-05.md`](../bench/olmoe/2026-11-05.md)). The code is in `src/wire.zig` (`encodePayload`, `encodeChunk`).

### Prefetch hints (`flags` bit 6, added Nov 10 for TASK-11)

A dispatch packet with bit 6 set tells the receiving process which of its experts the sender's lookahead predictor expects a later layer to use, so it can start loading them. `token_id` numbers the sender's forward pass, `layer` is the layer the hint is for, `expert` is how many experts are listed, and the payload holds their ids as little-endian `u16` (`payload_len` = 2 x count). The receiver sends nothing back. A hint never changes which experts run, and a packet with bit 6 set never decodes as a hidden state. The code is in `src/wire.zig` (`beginPrefetch`, `addPrefetch`, `prefetchCount`).

### Last call of a layer (`flags` bit 7, added Dec 4 for TASK-56)

The router sets bit 7 on every packet of the last expert call it sends a process for one layer. An expert process that has seen the bit runs a layer's gathered calls when that call arrives, never on a pause. That way an expert's calls always run in one GPU job and give the same bits however the packets are spaced in time (a cache load can pause the sender). A process whose router never sets it keeps running gathered calls after 200 µs without a packet. The bit does not change how the payload decodes.

### Router marks layers (`flags` bit 8, added Dec 4 for TASK-57)

The router sets bit 8 on every dispatch packet. An expert process that sees it never runs gathered calls on a pause, even before its first bit-7 packet arrives. Without it, a process's first layer could still be cut into GPU jobs by timing, which changed results by placement. Processes older than TASK-57 reject a packet with bit 8 set, as older ones did bit 7, so routers and expert processes must be the same version. The bit does not change how the payload decodes.

### Table rows (`flags` bit 9, added Dec 8 for TASK-61)

A packet with bit 9 set carries no expert call. The router asks an expert process for rows of an n-gram table that the process holds. In the dispatch, `layer` is the bytes in one row, `expert` is how many rows, and the payload lists where each row starts in the model as a `u64`. The process answers with a combine that has bit 9 set, the same `token_id`, and the rows in the order asked. Processes older than this reject the packet.

## Immediate data (32 bits)

Sent with every RDMA `WRITE_WITH_IMM`, and carried in the frame header by the TCP and shared-memory backends, so all transports look the same to the engine.

| Bits | Field | Meaning |
|---|---|---|
| 0 to 15 | `slot` | Slot index in the receiver's ring (up to 65,536 slots) |
| 16 to 17 | `kind` | 0 dispatch, 1 combine, 2 credit grant (`slot` = number of slots freed), 3 control (with `gen8` 0, `slot` = message: 1 = goodbye; with `gen8` 1, `slot` = a capacity grant, below) |
| 18 to 25 | `gen8` | Low 8 bits of the slot generation |
| 26 to 31 | `src_rank` | Sending node (up to 64) |

The two research documents proposed different immediate layouts. Both packed token, expert, and routing data into the immediate, which duplicates the header and caps experts at 256. v0 instead makes the immediate answer only "which slot just landed, from whom, and is it the generation I expect?" Everything else is read from the header. `gen8` is a quick check before the receiver touches the slot; the authoritative check is the full `generation` plus the CRC.

A capacity grant (TASK-17) is how many expert calls per layer the sending process takes from its peer in one step, or 0 for no limit. An expert process sends one before it serves; a router run with `--capacity` waits for it and drops the calls past it (the lowest gate weights), counting them. The ring's slot credits still decide when each packet may be written; the grant bounds how much work a step can bring.

C helpers: `TF_IMM(slot, kind, gen8, src)` and `TF_IMM_SLOT/KIND/GEN8/SRC(imm)`. Zig: `wire.Imm` (a `packed struct(u32)`).

## Receiver checks

On every packet, in order:

1. `imm.kind` is valid and `imm.slot` is inside the ring.
2. `imm.gen8` matches the expected generation for that slot.
3. `header.generation` and `tail.generation_lo` both match the expected generation (`Packet.check`).
4. `tail.crc32c` matches (`Packet.check`).

A failure in 2 or 3 is a protocol bug (a sender overwrote a slot it had no credit for). A failure in 4 is corruption. Both are counted and logged; v0 drops the packet and fails the test run.
