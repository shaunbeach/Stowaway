# Stowaway

**Run 35B mixture-of-experts models on a 16 GB Mac.**

Stowaway is a Swift and Metal inference engine for Apple Silicon. It runs
mixture-of-experts (MoE) models that are larger than memory by keeping the
always-used weights in RAM and streaming the routed experts from the SSD. A
local server exposes it through the OpenAI and Anthropic APIs.

On a fanless 16 GB MacBook Air M4, Qwen4 35B-A3B (32.4 GiB on disk) decodes at
14.4 tok/s after a 1,800-token document and 7.1 tok/s from a short code prompt.
With the optional approximate mode, [Tempo](#tempo), those become 18.1 and
16.8 tok/s. The server uses about 11.3 GiB.

## Architecture

A 35B-A3B model activates about 3B parameters for each token. Stowaway splits
the weights by how often they are needed:

| | Where it lives | Qwen4 35B-A3B |
|---|---|---:|
| Always-used weights: attention, router, shared expert, output head | RAM, except 0.5 GiB of token embeddings read by the row | 2.8 GiB |
| Routed experts: 40 layers × 256 | SSD, with a cache in RAM | 18.8 GiB |
| N-gram embedding table (Qwen4 only) | SSD, backed by a 16 MiB decoded-row RAM LRU cache | 10.7 GiB |

```mermaid
flowchart LR
    A[Attention] --> R[Router picks<br/>8 of 256 experts]
    R --> Q{In the<br/>layer's cache?}
    Q -- yes --> G[GPU computes<br/>the experts]
    Q -- no --> S[SSD read into<br/>a cache slot] --> G
    G -- next layer --> A
    G -- last layer --> T[Token]
```

- **Expert cache.** Each layer has a fixed number of slots (shaped per layer on
  Qwen4 and Inkling to put more slots where misses hurt most). Eviction uses
  rank-weighted Ghost-LFU with decay. At `--ram 11.2`, Qwen4 gets a 96-slot-class
  cache for its 256 experts.
- **Reads.** Four threads read whole experts straight into GPU-visible memory and
  bypass the file cache, so memory use stays bounded. On this Mac the SSD tops
  out at about 2.2 GB/s, which makes cache misses the main cost of exact decoding.
- **Prefetch.** One expert is read one layer ahead, into a buffer outside the
  cache, so a wrong guess evicts nothing.
- **Prefill.** Prompts are read in chunks of up to 4,096 tokens. Each expert is
  loaded once per chunk and applied to every token that chose it, using dedicated
  small-row (1–8 row) kernels alongside dual-half simdgroup-matrix tiles.
- **Memory plan.** `--ram` is a target for the whole process. The planner subtracts
  the resident weights, scratch space, K/V cache, prompt cache and vision encoder,
  and packs what is left into fine-grained expert-slot rungs. Prompt-cache snapshots
  stream in 1–4 MiB chunks directly through GPU-shared buffers, and K/V resizes
  reclaim old layers synchronously one layer at a time.
- **Quantization.** GGUF experts keep their original blocks, and each supported
  format has its own Metal kernels. The remaining weights are 8-bit.

### Tempo

Tempo is an optional approximation, off by default. When a chosen expert is not in
memory, the closest one that is may stand in for it, if the estimated error is
within a budget. The top-ranked expert is never replaced by default. Tempo
affects decoding only; prompts are always read exactly.

It costs some accuracy, given as *loss* in the table below, and its output can
differ between runs. Opt-in selective exact rollback (`--tempo-rollback`) can
re-evaluate low-confidence tokens with exact experts to recover part of that
loss. [How it works](docs/guides/tempo.md)

## Performance

All figures are from one machine: a 16 GB MacBook Air M4 with an 8-core GPU and no
fan, on macOS 26.

### Decode

![Decode speed by model, exact and with Tempo](docs/assets/charts/decode_speed.png)

| Model | Setup | Exact, document / code | Tempo, document / code | Loss on code, exact → Tempo |
|---|---|---:|---:|---:|
| Qwen4 35B-A3B | UD-Q4_K_M, `--ram 11.2`, 96 slots | 14.4 / 7.1 tok/s | 17.8 / 16.1 tok/s | 0.0069 → 0.0102 |
| Gemma 4 26B-A4B | UD-Q4_K_XL, `--ram 11.2`, 64 slots | 14.4 / 13.6 tok/s | 15.9 / 16.1 tok/s | 0.029 → 0.045 |
| Inkling 2 Mini | NVFP4, 48 slots | not measured | 15.2 / 14.0 tok/s | 0.0052 → 0.0116 |

*Document* is after a 1,800-token document with a warm expert cache. *Code* is from
a prompt of about 70 tokens. Each figure is the mean of two interleaved rounds of
256 tokens at temperature 0, with 75-second cool-downs, in December 2026. Each
model ran with its default `--tempo` budget (0.02 for Qwen4, 0.04 for Gemma 4,
1.0 for Inkling under calibrated sigmoid-bias scoring). Inkling ran with an opt-in
8-bit K/V cache (at `--ram 11` / 80 slots and budget 0.8 it reaches 17.6–18.1
tok/s on code). All three ran with `--prompt-cache-ram 0`, and Qwen4 and Gemma with
`--no-mmproj` (text only); without those flags the same `--ram` gives fewer slots.

*Loss* is mean KL divergence from a higher-precision build of the same model; lower
is better. Each model has its own reference and test, so compare it within a row
only. Speeds drift by up to about 15% between sessions, so small differences between
models mean little.

Older results for other models are in the lower half of the chart. They used
different prompts and cache sizes.

### Prefill

![Prefill time before and after kernel changes](docs/assets/charts/prefill_speedup.png)

Ornith 1.5 at 4-bit reads a 5,000-token prompt in 36.6 s, against 143.7 s with the
original 5.10 baseline kernels. At 10,000 tokens it is 65 s against 428 s.
Qwen4 reads 8,075 tokens in 38 s, or 212 tok/s. The Qwen4 and Inkling bars compare
against Stowaway's own previous build.

These comparisons use the 5.10 baseline that Stowaway originally branched from;
later upstream releases were not tested.

### Memory

![Size on disk against memory used](docs/assets/charts/memory_footprint.png)

`--ram` trades memory for speed. Ornith ran in 2.6 GiB at `--ram 2.7`, at 4–6 tok/s,
because almost every expert came from the SSD. On a 16 GB Mac, `--ram 10` suits a
machine with little else running, and 8 leaves room for a browser. The 11.2 used
above is more than the launcher recommends, and it says so.

Full data: [Qwen4](docs/studies/qwen4.md) · [Gemma 4](docs/studies/gemma4.md) ·
[Inkling 2 Mini](docs/studies/inkling-2-mini.md) ·
[Qwen 3.6](docs/studies/qwen36-4bit-quality.md) ·
[parity with llama.cpp](docs/contributing/parity.md)

## Quickstart

You need an Apple Silicon Mac with macOS 26 and Apple's command-line tools with Swift
6.3 or newer (`xcode-select --install`).

```bash
# Build and install the programs and the `stowaway` command (in ~/.local/bin)
git clone https://github.com/shaunbeach/Stowaway.git ~/Documents/Stowaway
cd ~/Documents/Stowaway && tools/install_optimized.sh
```

Then add a model:

```bash
# Gemma 4 26B-A4B: 17 GB download, 56 GB free while installing, 17 GB kept.
# The smaller of the two, and quick without Tempo.
stowaway add-model unsloth/gemma-4-26B-A4B-it-GGUF \
  --gguf-file gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf

# Qwen4 35B-A3B: 35 GB download, 110 GB free while installing, 35 GB kept.
# The larger model. Short code prompts are slow without Tempo.
stowaway add-model unsloth/Qwen4-35B-A3B-GGUF \
  --gguf-file Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
```

Start the server and send a request:

```bash
stowaway --ram 10 --thinking on

# in another terminal
curl -s localhost:8081/v1/models          # lists the model ids
curl -s localhost:8081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"<id>","messages":[{"role":"user","content":"Hello"}]}'
```

At `--ram 10`, Gemma 4 has 48 cache slots and decodes at about 11 tok/s in exact mode.
The faster setups measured above use more memory, and the launcher warns about it:

```bash
# Gemma 4, exact: 14.4 tok/s after a document, 13.6 on code
stowaway --ram 11.2 --prompt-cache-ram 0 --no-mmproj

# Qwen4 with Tempo (default budget 0.02): 17.8 and 16.1 tok/s
stowaway --ram 11.2 --prompt-cache-ram 0 --no-mmproj --tempo
```

[QUICKSTART.md](QUICKSTART.md) covers connecting a client and troubleshooting.

`Stowaway.app`, a macOS monitoring app, shows [live readings and every past request](QUICKSTART.md#7-see-what-it-did).
`stowaway-stats` queries the same [local records](docs/reference/telemetry-records.md), which never hold prompts or replies.

## Supported models

| Model | Install from | Images | Install size | Smallest `--ram` |
|---|---|:---:|---:|---:|
| Gemma 4 26B-A4B | Hugging Face URL, GGUF | ✓ | 15.8 GiB | 4.1 |
| Qwen4 35B-A3B | GGUF | ✓ | 32.4 GiB | 3.8 |
| Ornith 1.5 35B-A3B | Hugging Face URL | ✓ | 18.2 GiB | 2.4 |
| Qwen 3.6 35B-A3B | Hugging Face URL, GGUF | ✓ | 18–19 GiB | |
| MiniCPM-V 4.7 35B-A3B | Converter | ✓ | | |
| Inkling 2 Mini | GGUF, converter | ✓ | 14.5 GiB | 3.0 |
| LFM2.5 24B-A2B | Converter | | | |
| Qwen3.8-Flash-Next 125B-A6B | Catalogue | | 163 GiB | 6.2 |
| Qwen 3.5 9B, 4B, 2B (dense) | Catalogue | | | |

Sizes are for the builds measured above, or 4-bit. Blank cells have not been recorded.
Flash-Next's speed on a 16 GB Mac has not been recorded either.

GGUF import covers Q3_K to Q6_K, Q8_0, the IQ1 to IQ4 formats, Q4_0 to Q5_1, Q2_0 and
NVFP4, for the four architectures marked GGUF. Other sizes of these families and other
architectures, such as Llama, do not run.
[Installing models](docs/guides/models.md)

## Server

| | |
|---|---|
| **APIs** | OpenAI Chat Completions and Responses, Anthropic Messages |
| **Clients** | Claude Code, Codex, Zed, OpenCode, Qwen Code, or anything that takes an OpenAI base URL |
| **Features** | Streaming, tool calls, JSON schema output, images, reasoning levels, thinking budget |
| **Prompt cache** | Conversations resume from RAM or SSD instead of being read again |
| **Idle** | The model unloads after five minutes, leaving about 0.3 GB in use |

The server listens on `127.0.0.1` only and has no authentication. Do not expose it to
a network. [API reference](docs/reference/server-api.md)

## Correctness

- **Golden outputs.** Engine changes must reproduce stored greedy output byte for byte
  on real models.
- **Parity.** On the same GGUF and greedy chat prompts, Stowaway picks the same top
  token as llama.cpp at 98.8% of positions for Gemma 4 and 97.6% for Qwen4.
- **Tests.** About 2,000 Swift tests, plus Python suites and a ThreadSanitizer run in
  CI. None loads a model.

## Limitations

- Everything was tuned and measured on one 16 GB M4. Other Apple Silicon Macs should
  work but are untested.
- One model is loaded at a time, and by default one request runs at a time.
- Tempo output is not reproducible. Exact greedy output is.
- No video input and no quantized vision encoders.

## Origins and license

Stowaway originally forked from [TinyTitan](https://github.com/Pummelchen/TinyTitan)
5.10 by André Borchert (itself forked from
[turbo-fieldfare](https://github.com/drumih/turbo-fieldfare)), and now develops
independently. Qwen 3.6 integration originated with
[NeelM0906](https://github.com/NeelM0906) in
[turbo-fieldfare PR #29](https://github.com/drumih/turbo-fieldfare/pull/29), and
concise mode derives from the
[Nail-Qwen3.6-35B-A3B](https://huggingface.co/peculiar-ragdoll/Nail-Qwen3.6-35B-A3B-MLX)
chat template by [peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll).

Stowaway is not affiliated with these projects. Apache License 2.0 — see
[LICENSE](LICENSE), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
