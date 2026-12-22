# Stowaway

**Run 35B mixture-of-experts models on a 16 GB Mac.**

Stowaway is a Swift and Metal inference engine for Apple Silicon that runs
language models larger than the machine's memory. The weights every token needs
stay in RAM; the rest, the routed experts, are streamed from the SSD as the
model asks for them. It includes a local server that speaks the OpenAI and
Anthropic APIs, so Claude Code, Codex, Zed, OpenCode, Qwen Code and `curl` work
with it as they are.

On a fanless 16 GB MacBook Air M4, Qwen4 35B-A3B (a 32 GB install) writes
15–17 tokens a second within an 11.2 GB memory target, using the optional
[HotRod](#performance) mode.

Stowaway is a fork of [TinyTitan](https://github.com/Pummelchen/TinyTitan) 5.10
by André Borchert. [What Stowaway adds](#what-stowaway-adds) separates the work
done here from what it inherits.

## How it works

A mixture-of-experts model holds many small networks ("experts", often 128 or
256) in each layer and uses only a few of them for each token. Stowaway keeps a cache of
experts in memory and reads the missing ones from disk:

```mermaid
flowchart LR
    P[Prompt] --> C[Prompt cache]
    C --> R[Router picks<br/>a few experts]
    R --> Q{In the<br/>expert cache?}
    Q -- yes --> G[GPU computes<br/>the layer]
    Q -- no --> S[Read from SSD] --> G
    G -- next layer --> R
    G -- last layer --> T[Token]
```

Most of the engineering is in keeping the GPU busy despite that: predicting
which experts come next, overlapping reads with computation, and Metal kernels
written for each weight format.

## Performance

All figures are from one machine, a 16 GB MacBook Air M4 with an 8-core GPU.

**Against TinyTitan 5.10**, Ornith 1.5 35B-A3B at 4-bit, September 2026
(approximate):

| | TinyTitan 5.10 | Stowaway |
|---|---:|---:|
| Read a 10,000-token prompt | ~7 min | ~65 s |
| Read a 20,000-token prompt | ~25 min | ~2¾ min |
| Write, short conversation | ~12 tok/s | ~12 tok/s |
| Write, after 48,000 tokens | ~2.6 tok/s | ~11 tok/s |

**Qwen4 35B-A3B** (Unsloth UD-Q4_K_M), 11.2 GB memory target, December 2026,
from interleaved runs with cool-downs. Loss is the mean KL divergence from the
8-bit model on code; lower is better.

| Mode | Loss | Writing after a 1,800-token document | Writing from a short code prompt |
|---|---:|---:|---:|
| Exact | 0.0069 | 12.0–12.2 tok/s | 5.7–5.9 tok/s |
| HotRod, budget 0.04 | 0.0133 | 17.5 tok/s | 15.2 tok/s |

*HotRod* is an optional approximation: when an expert is not in memory, the
closest one that is may stand in for it, within a set error budget. The exact
row was measured about a week earlier with a slightly smaller expert cache (80
slots a layer against 88), which affects its speed but not its output. The
document speeds are with a warm cache.
[How HotRod works](docs/guides/hotrod.md) ·
[All Qwen4 measurements](docs/studies/qwen4.md)

**Three models side by side**, each from the internal SSD and measured the same
way: the server, the same 1,800-token document (cache warm) and short code
prompt, 256 tokens, two interleaved rounds with cool-downs. Loss is measured
against each model's own 8-bit reference, but not by one method (footnotes),
so compare it within a model, not across them.

| Model and setup | Memory target, expert slots | Loss on code | Writing after a 1,800-token document | Writing from a short code prompt |
|---|---|---:|---:|---:|
| Qwen4 35B-A3B UD-Q4_K_M, exact | 11.2 GB, 80 | 0.0069¹ | 12.0–12.2 tok/s | 5.7–5.9 tok/s |
| Qwen4 35B-A3B UD-Q4_K_M, HotRod 0.04 | 11.2 GB, 88 | 0.0133¹ | 17.5 tok/s | 15.2 tok/s |
| Inkling 2 Mini NVFP4, HotRod 1 | 11 GB, 64 | 0.0093² | 13.3 tok/s | 11.0 tok/s |
| Gemma 4 26B-A4B UD-Q4_K_XL, exact | 11.2 GB, 64 | 0.029³ | 14.4 tok/s | 13.0–14.2 tok/s |
| Gemma 4 26B-A4B UD-Q4_K_XL, HotRod 0.04 | 11.2 GB, 64 | 0.045³ | 15.9 tok/s | 16.0–16.1 tok/s |
| Gemma 4 26B-A4B UD-Q4_K_XL, HotRod 0.04 | 10.5 GB, 48 | 0.063³ | 13.9–14.5 tok/s | 13.0–13.9 tok/s |

¹ Against Unsloth's Q8_0 (llama.cpp's logits), 4 × 4,096 tokens of C and
Python, December 2026. ² Against llama.cpp's UD-Q4_K_XL of the same release
(Inkling ships no 8-bit model), the same kind of code text, 6 December 2026.
³ Against Unsloth's Q8_0 imported here, inside a chat turn, 2 × 1,024 code
positions, 20 December 2026; noisy (± about 0.01). At 11.2 GB, Gemma pushes
0.35–0.6 GB of other apps into swap the first time it reads a 32,000-token
prompt; at 10.5 GB nothing swaps.
[All Gemma 4 measurements](docs/studies/gemma4.md) ·
[Inkling 2 Mini](docs/studies/inkling-2-mini.md)

## Quick start

You need an Apple Silicon Mac with macOS 26, Apple's command-line tools with
Swift 6.3 or newer (`xcode-select --install`), and about 50 GB of free disk space
while a model installs. Converting a model from its original weights also needs
Python 3.10 or newer; macOS's own is 3.9. GGUF files install without it.

```bash
# Build and install; this also creates the `stowaway` and `stowaway-app` commands
# in ~/.local/bin (add that folder to your PATH if the command is not found)
git clone https://github.com/shaunbeach/Stowaway.git ~/Documents/Stowaway
cd ~/Documents/Stowaway && tools/install_optimized.sh

# Add a model (about 70 GB downloaded, 20 GB kept).
# Name it ornith-1.5-35b-a3b when asked, so it gets its tuned settings.
stowaway add-model https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B

# Start the server on http://127.0.0.1:8081
stowaway --ram 10 --thinking on
```

Then, from another terminal:

```bash
curl -s localhost:8081/v1/models        # the ids to use as "model"
stowaway-app                            # a window to watch it work
```

[QUICKSTART.md](QUICKSTART.md) is the full walkthrough, including connecting a
client and troubleshooting.

## Supported models

| Model | Install from | Images | Regression baseline |
|---|---|:---:|:---:|
| Qwen4 35B-A3B | GGUF | ✓ | ✓ |
| Ornith 1.5 35B-A3B | Hugging Face URL | ✓ | ✓ |
| Qwen 3.6 35B-A3B | Hugging Face URL, GGUF | ✓ | ✓ |
| Inkling 2 Mini | GGUF, converter | ✓ | ✓ |
| Gemma 4 26B-A4B | Hugging Face URL, GGUF | ✓ | ✓ |
| Qwen3.8-Flash-Next 125B-A6B | Catalogue | | ✓ |
| MiniCPM-V 4.7 35B-A3B | Converter | ✓ | |
| LFM2.5 24B-A2B | Converter | | |
| Qwen 3.5 9B, 4B, 2B (dense) | Catalogue | | upstream |

A *regression baseline* is a stored output that every engine change must
reproduce byte for byte; *upstream* means the baseline was captured by TinyTitan
on an M3 and has not been repeated here.

[Installing models](docs/guides/models.md) covers each route, the supported GGUF
formats and what was measured for each model.

## Using the server

```bash
stowaway --ram 10 --thinking on     # 10 GB memory target, reasoning on
stowaway --hotrod                   # faster, approximate (see above)
stowaway --client claude            # start the server and open Claude Code on it
stowaway --help                     # every option
```

| | |
|---|---|
| **APIs** | OpenAI Chat Completions and Responses, Anthropic Messages |
| **Features** | Streaming, tool calls, schema-enforced JSON output, images, reasoning levels and a thinking budget |
| **Prompt cache** | Conversations resume from RAM or SSD instead of being read again |
| **Memory** | `--ram` sets a target for the whole process; the model unloads after five idle minutes |
| **Monitoring** | `GET /metrics`, live readings on `GET /v1/telemetry`, [an app](docs/guides/app.md) that shows them, every past request, trends and comparisons, the live part as a [web dashboard](docs/reference/server-api.md#web-dashboard), llama.cpp-style `timings` on Chat Completions, and [records](docs/reference/telemetry-records.md) of past runs and requests (never their text) that `stowaway-stats` answers questions about |

The server listens on `127.0.0.1` only and has no authentication. Do not expose
it to a network.

More: [API reference](docs/reference/server-api.md) ·
[Memory targets](docs/guides/memory-targets.md) ·
[Images](docs/guides/images.md) ·
[Models on several drives](docs/guides/managing-models.md)

## What Stowaway adds

TinyTitan provided the streaming engine, the install format, the converter and
the server. Built on top of it here:

- **Faster prompt reading.** Matrix-unit Metal kernels for attention, the router
  and the experts on M1–M4 GPUs.
- **Steady speed in long conversations.** Attention during writing is spread
  across GPU threadgroups instead of walking the keys one at a time.
- **New model families.** Qwen4, Inkling 2 Mini, Gemma 4 (ported from
  turbo-fieldfare), LFM2.5 and MiniCPM-V 4.7.
- **GGUF import.** llama.cpp files install with their experts' original
  quantization kept, in K-quant, IQ, legacy and NVFP4 formats.
- **Image input** through each model's own vision encoder, on all three APIs.
- **HotRod**, the budgeted approximation described above.
- **Better prompt reuse.** Save points after the system prompt and tools, and
  resuming after tool calls instead of re-reading the conversation.
- **Fuller memory accounting.** TinyTitan's `--ram` target now also counts the
  K/V cache, the prompt cache and the vision encoder, and each model has its own
  minimum instead of a fixed 4 GB.
- **Quality tooling.** KL-divergence scoring against llama.cpp, and a calibrated
  4-bit Qwen 3.6 four times closer to the original than the standard 4-bit
  build ([study](docs/studies/qwen36-4bit-quality.md)).
- **Model management.** Adding a model from its URL, moving installs between
  drives, and a history of every change.

Experiments that did not pay off are written up too, for example
[speculative decoding on Inkling 2](docs/studies/inkling-dflash2.md) and
[looping Qwen4's layers](docs/studies/qwen4-looping.md).

## Development

```bash
swift build -c release
swift test --no-parallel      # about 2,000 tests; none loads a model
tests/run_python.sh           # the scripts' and converters' tests
tools/lint.sh                 # the gates CI enforces beyond the compiler
```

With only the command-line tools installed (no Xcode), `swift test` also needs
the path to the testing plugin:

```bash
swift test --no-parallel -Xswiftc -plugin-path \
  -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing
```

CI requires a warning-free release build, the lint gates, the Swift and Python
suites, valid documentation links and a ThreadSanitizer run. Engine changes must
also pass the golden check (`tools/golden-baseline.sh --check <target>`), which
runs four greedy prompts on a real model and compares the output byte for byte.

| Path | Contents |
|---|---|
| `sources/` | Engine, Metal kernels, installer, CLI and server |
| `tests/` | Tests, mirroring `sources/`; `tests/tools/` covers `tools/` |
| `tools/` | Install, conversion, model management and verification scripts |
| `ui/` | The screens of the app and the web dashboard |
| `benchmark/` | Golden outputs and measurement scripts ([index](benchmark/README.md)) |
| `docs/` | Guides, reference and studies ([index](docs/README.md)) |

The programs, settings and folders keep their TinyTitan names
(`TinyTitanServer`, `TINYTITAN_*`, `~/.tinytitan`) so that existing installs and
scripts keep working. [AGENTS.md](AGENTS.md) holds the working rules for coding
agents and contributors.

## Limitations

- Tuned and measured on a single 16 GB M4; other Macs should work, but are
  untested here.
- One model is loaded at a time, and by default one request is generated at a
  time.
- HotRod's output can differ between runs, because it depends on which experts
  are in memory. Without HotRod, greedy output is reproducible.
- Video input and quantized vision encoders are not supported.

## Credits

- [TinyTitan](https://github.com/Pummelchen/TinyTitan) by André Borchert is the
  engine, format, converter and server Stowaway is built on. Everything not
  listed under [What Stowaway adds](#what-stowaway-adds) is his work or that of
  the projects below.
- [turbo-fieldfare](https://github.com/drumih/turbo-fieldfare) is the project
  TinyTitan was forked from, and the source of Stowaway's Gemma 4 support.
- TinyTitan's Qwen 3.6 integration was created by
  [NeelM0906](https://github.com/NeelM0906) in
  [turbo-fieldfare PR #29](https://github.com/drumih/turbo-fieldfare/pull/29).
  Its concise mode derives from the
  [Nail-Qwen3.6-35B-A3B](https://huggingface.co/peculiar-ragdoll/Nail-Qwen3.6-35B-A3B-MLX)
  chat template by [peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll).

Stowaway is not affiliated with either project. Please report problems with it
[here](https://github.com/shaunbeach/Stowaway/issues), not to them.

## License

Apache License 2.0, the same as TinyTitan and turbo-fieldfare. See
[LICENSE](LICENSE), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
