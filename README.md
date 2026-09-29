# TinyTitan (optimized fork)

A private fork of **[TinyTitan](https://github.com/Pummelchen/TinyTitan)** by
André Borchert, taken at release 5.10. TinyTitan is a Swift and Metal inference
engine that runs large mixture-of-experts models on Apple Silicon by streaming
their routed experts from the SSD, so a model bigger than RAM still runs. It
serves them through a local OpenAI- and Anthropic-compatible server.

This fork keeps that engine and changes three things: it reads long prompts
several times faster, it keeps writing at full speed in long conversations, and
it makes adding compatible models and moving them between drives a
single command each. It is not affiliated with the original project; for
TinyTitan itself, its documentation and its releases, go to
[Pummelchen/TinyTitan](https://github.com/Pummelchen/TinyTitan).

**New here? Start with [QUICKSTART.md](QUICKSTART.md).**

## What this fork changes

Measured on a 16 GB MacBook Air (M4) with Ornith 1.5 35B-A3B at 4-bit:

| | TinyTitan 5.10 | This fork |
|---|---:|---:|
| Read a fresh 20k-token prompt | ~25 min | ~2¾ min |
| Read a fresh 10k-token prompt | ~7 min | ~65 s |
| Write, short conversation | ~12 tok/s | ~12 tok/s |
| Write, after a 48k-token conversation | ~2.6 tok/s | ~11 tok/s |

- **Prompt reading on the GPU's matrix units.** A simdgroup-matrix
  flash-attention kernel for GPUs without Apple10 tensor ops (M1–M4), and
  simdgroup-matrix kernels for the routed experts, the router and the shared
  expert (batched, with its gate in one dispatch).
- **Long-context writing.** Decode attention runs one threadgroup per KV head
  and chunk instead of walking the keys one at a time, so speed no longer
  collapses as the conversation grows.
- **Fewer re-reads in agent use.** The prompt cache resumes after tool calls
  for ChatML models instead of re-reading the whole conversation.
- **Any compatible checkpoint from a URL.** `tools/add_model.sh` checks a
  Hugging Face repo from its metadata alone, then downloads, converts,
  installs and verifies it on the drive you choose. See [Models](#models).
- **Models across drives.** `tools/model_manager.sh` lists, moves, swaps and
  deletes installs between an internal drive and an external one, re-verifying
  each move so the model still loads.
- **Another model's chat template on an existing install.**
  `TinyTitanServer --chat-template <file>` renders prompts with a different
  Jinja template without touching the install or its receipt; every prompt,
  with or without tools, goes through it, and prompt-cache continuations are
  verified against it. Tiel-Coder is Ornith 1.5's weights with the Sharp
  template (checked tensor by tensor against Ornith's checkpoint), so the
  Ornith install plus Tiel's template, `--model-id tiel-coder-35b-a3b`, is
  Tiel, and unlike Tiel on llama.cpp it reasons before tool calls.
- **An installer for the faster server.** `tools/install_optimized.sh` swaps
  this build into an existing TinyTitan install, with `--restore` to undo it.

Every kernel change has its own off switch (`TINYTITAN_FLASH_ATTN=0`,
`TINYTITAN_DECODE_GQA=0`, …), listed in
[QUICKSTART.md](QUICKSTART.md#if-something-looks-wrong). The commit messages
carry the per-kernel measurements.

## Getting started

[QUICKSTART.md](QUICKSTART.md) is the full walkthrough. In short:

```bash
# 1. Install the official TinyTitan once (engine, a model, the `tinytitan` command)
bash -c "$(curl -fsSL https://raw.githubusercontent.com/Pummelchen/TinyTitan/main/tools/install_tinytitan.sh)"

# 2. Build this fork's server and install it over that
gh repo clone shaunbeach/Tinytitan_optimize ~/Documents/TinyTitan
cd ~/Documents/TinyTitan && tools/install_optimized.sh

# 3. Start it
tinytitan --port 8081 --ram 10 --thinking on
```

Building needs Apple's command-line tools (`xcode-select --install`). Don't
re-run the official installer afterwards: it puts the stock server back. If
that happens, run `tools/install_optimized.sh` again.

## Models

These install at 4-bit and 8-bit through the upstream catalogue
(`tools/install_models.sh`):

- **Qwen3.8-Flash-Next 125B-A6B**
- **KAT-Coder-V2.5-Dev 35B-A3B**
- **Qwen-AgentWorld 35B-A3B**
- **Ornith 1.5 35B-A3B** (the default)
- **Qwen 3.6 35B-A3B**
- **Qwen 3.5 9B, 4B, 2B** (dense; these also run on the CPU engine)

Beyond the catalogue, **any Qwen3.5-MoE checkpoint with Qwen 3.6 35B-A3B's
exact geometry** can be added from its Hugging Face URL. That covers Qwen 3.5
and 3.6 35B-A3B and their fine-tunes, such as
[empero-ai/Qwen3.8-35B-A3B-Distill](https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill):

```bash
tools/add_model.sh https://huggingface.co/<org>/<name>            # or add --dry-run
python3 tools/model_check.py https://huggingface.co/<org>/<name>  # the check alone
```

The check reads only the repo's config, tensor index and chat template, and
answers `ready`, `blocked` (the architecture is served but the repo is gated or
incomplete) or `unsupported`, with the reason. Other sizes of the same family
(Qwen3.5-122B-A10B, for example) and other architectures (Llama, Gemma, Qwen3
MoE) are not supported. An added model runs on the family's default tuning,
without the golden baseline, profile row and ANE sidecar that the catalogue
models have. [docs/adding-a-model.md](docs/adding-a-model.md) covers both
paths.

## Managing models across drives

A 35B model is about 20 GB installed, and converting one needs about 50 GB
free while it runs. On a small internal drive, keep the models you use most
there and the rest on an external one:

```bash
tools/model_manager.sh                      # list every model on every drive, then a menu
tools/model_manager.sh move katcoder        # to the other drive
tools/model_manager.sh swap ornith qwen3.6  # exchange two; it works out which goes first
tools/model_manager.sh delete <model>       # asks you to type the folder name
tools/model_manager.sh verify <model>       # re-issue a receipt after a manual mv
tools/model_manager.sh clean                # remove leftovers of interrupted runs
```

An install's receipt is bound to its folder, and a model moved by hand refuses
to load until the receipt is re-issued. A move here copies the model, re-checks
every file at the new place, re-issues the receipt there, and only then
deletes the original, so an interrupted move leaves the original untouched.
The drives are named folders:

```bash
export TINYTITAN_MODEL_LOCATIONS="internal=$HOME/.tinytitan/models;external=/Volumes/External/tinytitan/models"
```

Unset, it uses the launcher's models folder plus any mounted volume that has a
`TinyTitan/models` folder. The add wizard offers the same drives. The server
reads one models folder at a time, so start a model on another drive with
`TINYTITAN_MODELS_DIR=<folder> tinytitan`.

## Using it

The server, its clients and its runtime controls are upstream's and unchanged
here. It listens on `127.0.0.1` only, speaks OpenAI Chat Completions, the
Responses API and the Anthropic Messages API, and works with Codex, Claude
Code, Qwen Code, OpenCode, Zed and `curl`. For those details, see the upstream
[README](https://github.com/Pummelchen/TinyTitan#readme) and
[wiki](https://github.com/Pummelchen/TinyTitan/wiki), in particular the
[server guide](https://github.com/Pummelchen/TinyTitan/wiki/OpenAI-Compatible-Server)
and [runtime controls](https://github.com/Pummelchen/TinyTitan/wiki/Runtime-Controls).
Using it from Arc is in [QUICKSTART.md](QUICKSTART.md#5-add-it-to-arc).

## Development

```bash
swift build -c release
swift test --no-parallel                  # never loads a model
tools/lint.sh                             # the gates CI enforces beyond the compiler
cd benchmark && python3 -m unittest test_prepare_qwen38 test_qwen38_resume_e2e \
    test_model_check test_model_manager   # converter and tooling suites
```

With only the Command Line Tools installed (no Xcode), `swift test` fails with
`no such module 'Testing'`: the framework is there but not on the search path.
Add it:

```bash
F=/Library/Developer/CommandLineTools/Library/Developer/Frameworks
swift test --no-parallel -Xswiftc -F -Xswiftc $F -Xlinker -F -Xlinker $F \
  -Xlinker -rpath -Xlinker $F \
  -Xlinker -rpath -Xlinker /Library/Developer/CommandLineTools/Library/Developer/usr/lib
```

[AGENTS.md](AGENTS.md) holds the working rules, including the model-run
preconditions and the golden-baseline check
(`tools/golden-baseline.sh --check <target>`) that any runtime change must
pass. [docs/repository-layout.md](docs/repository-layout.md) maps the tree.

### Following upstream

This repository's remotes are `mine` (this fork) and `upstream`
(Pummelchen/TinyTitan). The upstream push URL is disabled on purpose, so
nothing from here can reach the original project:

```bash
git fetch upstream
git log --oneline HEAD..upstream/main   # what upstream has that this fork doesn't
```

## Credits

- **[TinyTitan](https://github.com/Pummelchen/TinyTitan)** by André Borchert
  is the engine, format, converter, server and tooling this fork is built on.
  Everything not listed under [What this fork changes](#what-this-fork-changes)
  is his work.
- TinyTitan is itself a fork of
  [drumih/turbo-fieldfare](https://github.com/drumih/turbo-fieldfare). Its Qwen
  3.6 integration was created by [NeelM0906](https://github.com/NeelM0906) in
  [upstream PR #29](https://github.com/drumih/turbo-fieldfare/pull/29), and its
  concise mode derives from the
  [Nail-Qwen3.6-35B-A3B](https://huggingface.co/peculiar-ragdoll/Nail-Qwen3.6-35B-A3B-MLX)
  chat template by [peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll).

Please don't send upstream issues or email about this fork; its changes are
not theirs to support.

## License

Apache License 2.0, as upstream: see [LICENSE](LICENSE) and [NOTICE](NOTICE)
(TinyTitan, Copyright (c) 2026 André Borchert). This fork's modifications are
described above and in its commit history, and are released under the same
license.
