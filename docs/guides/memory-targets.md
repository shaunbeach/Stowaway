# Memory targets

`--ram <GB>` sets a target for the whole server process, in whole gigabytes or
with one decimal (`--ram 2.5`). On a 16 GB Mac, 10 suits a machine with little
else running and 8 leaves room for a browser.

## What the target covers

The expert cache gets what is left after:

- the weights that stay in memory, and the vision encoder if one is loaded
  (`--no-mmproj` leaves it out);
- the runtime and its scratch space for reading prompts;
- the K/V cache of a conversation as long as `--context` (32,768 tokens if not
  given);
- the prompt cache's RAM tier (512 MiB under a target; `--prompt-cache-ram`
  changes it).

A bigger expert cache means fewer SSD reads and faster writing. A conversation
longer than planned grows past the target, and the server logs
`ram over target`. `GET /metrics` shows each part under `memory`.

Cached experts a layer each target buys, text only (21 December 2026):

| `--ram` | 7 | 8 | 9 | 10 | 11 | 11.2 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 35B-A3B, UD-Q4_K_M | | 48 | | 72 | | 96 (no RAM prompt cache) |
| Swift Inkling 2 Mini | 32 | 40 | 48 | 48 | 72 | |

A vision encoder takes about 0.8 GB of that. The first line of the server's log
says what it planned (`slots=`).

## Small Macs

Each model has a minimum: its weights, runtime and scratch, plus the smallest
cache that holds one token's experts. The server refuses a target below it and
names the number.

| Model | Minimum, text only |
|---|---:|
| LFM2.5 8B-A1B | 1.9 GB |
| Ornith 1.5 35B-A3B, 4-bit | 2.4 GB |
| Gemma 4 26B-A4B | 2.9 GB (MLX 4-bit), 4.1 GB (UD-Q4_K_XL) |
| Inkling 2 Mini, NVFP4 | 3.0 GB |
| Qwen4 35B-A3B | 3.8 GB |
| Qwen3.8-Flash-Next 125B-A6B | 6.2 GB (November 2026) |

Just above the minimum, the server first gives up the prompt cache's RAM tier
(snapshots still go to disk), then reads prompts in chunks of 1,024 tokens, then
plans for a shorter conversation, unless you set those values yourself.

A small target works, slowly: Ornith at `--ram 2.7` peaked at 2.6 GB and wrote
4–6 tokens a second, because almost every expert came from the SSD. LFM2.5 8B at
`--ram 2` peaked at 1.6 GB, and from `--ram 6.3` it holds all its experts in
memory.

## Without a target

Without `--ram`, the expert cache uses the model's own measured budget, held to a
third of physical memory. On a 16 GB Mac, Ornith at 4-bit gets 4.2 GB.

## Giving the memory back

The launcher unloads the model after five minutes without requests, which leaves
the server at about 0.3 GB, and reloads it on the next request. Conversations
resume from the prompt cache on the SSD. `--idle <minutes>` changes the wait, and
`--idle 0` keeps the model loaded.

## Slot granularity & memory lifecycle

Four runtime lifecycle improvements keep peak RAM tighter around `--ram`:

- **Finer expert-slot rungs:** `allowedExpertCacheSlots` steps smoothly across
  intermediate slot counts (no longer skipping rungs like 56, 104 or 120), and
  changing slot counts no longer invalidates saved KV/GDN prompt-cache snapshots.
- **Streaming snapshot save & restore:** Prompt-cache snapshots stream in
  1–4 MiB `F_NOCACHE` chunks directly into and out of GPU-shared Metal buffers
  with a running SHA-256 check, avoiding a full-payload RAM copy beside live
  KV/GDN state.
- **Single-layer KV & QSA resize purge:** During context growth, old layer
  buffers are purged synchronously immediately after each layer's copy, cutting
  the resize peak spike from all layers to one layer.
- **Aliased prefill scratch (opt-in):** `STOWAWAY_PREFILL_HEAP_ALIAS=1` (default
  `0`) aliases disjoint prefill scratch buffers on a shared `MTLHeap` (bit-identical
  output).
