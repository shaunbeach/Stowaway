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

For Inkling 2 Mini, the target buys this many cached experts a layer: 16 at
`--ram 7`, 24 at 7.5, 40 at 9 and 48 at 10. Measured at 24: 6.2 GB of memory at
5,000 tokens, 6.8 GB at 18,000 and 7.3 GB at 35,000.

## Small Macs

Each model has a minimum: its weights, runtime and scratch, plus the smallest
cache that holds one token's experts. The server refuses a target below it and
names the number.

| Model | Minimum |
|---|---:|
| LFM2.5 8B-A1B | 1.9 GB |
| Ornith 1.5 35B-A3B | 2.6 GB (3.5 GB with its vision encoder) |
| Gemma 4 26B-A4B | 2.9 GB |
| Inkling 2 Mini | 3.5 GB |
| Qwen3.8-Flash-Next 125B-A6B | 6.2 GB |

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
