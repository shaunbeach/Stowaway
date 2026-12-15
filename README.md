# Stowaway

Stowaway runs mixture-of-experts models that are bigger than your Mac's memory:
most of the model rides along on the SSD, and only the experts a token needs
are brought aboard. It is a Swift and Metal engine for Apple Silicon with a
local OpenAI- and Anthropic-compatible server, and it serves Qwen 3.5/3.6,
Qwen4 35B-A3B, Ornith, MiniCPM-V 4.7 and Gemma 4, with images.

Stowaway began as a fork of **[TinyTitan](https://github.com/Pummelchen/TinyTitan)**
by André Borchert, taken at release 5.10, which is itself a fork of
[turbo-fieldfare](https://github.com/drumih/turbo-fieldfare). It keeps
TinyTitan's engine, install format and server, reads long prompts several times
faster, keeps writing at full speed in long conversations, brings Gemma 4 back
from turbo-fieldfare, and adds images. It is not affiliated with either
project; see [Credits](#credits). What you see is called Stowaway: the
`stowaway` command, the server's ready line (`Stowaway 1.0 (TinyTitan 5.10)
ready at …`) and its log lines. Underneath, the names are still TinyTitan's
(`TinyTitanServer`, `~/.tinytitan`, `TINYTITAN_*` settings), so existing
installs and scripts keep working.

**New here? Start with [QUICKSTART.md](QUICKSTART.md).**

## What Stowaway changes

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
- **Save points in the prompt cache.** A fresh prompt with a long system part
  (1,024 tokens or more, tools included) is read in two steps and the state
  at the end of the system part is kept, so a new conversation with the same
  system prompt and tools reads only its own messages (Inkling 2: 37.8 s ->
  1.4 s for a 4,353-token prompt). On Inkling 2 the turn before the newest is
  kept as well when its snapshot already exists, so an edited or regenerated
  last message resumes there instead of re-reading the conversation; it is
  dropped rather than written to the SSD if RAM pushes it out. Restoring is
  exact; on Inkling the request that takes the system save point writes what
  a cached continuation would (its prompt is read in two parts), on Ornith
  exactly what an uncached read writes. `TINYTITAN_SYSTEM_CHECKPOINT=0` and
  `TINYTITAN_EDIT_CHECKPOINT=0` turn them off.
- **Any compatible checkpoint from a URL.** `tools/add_model.sh` checks a
  Hugging Face repo from its metadata alone, then downloads, converts,
  installs and verifies it on the drive you choose. See [Models](#models).
- **GGUFs from Hugging Face.** `tools/add_gguf.sh` installs a llama.cpp GGUF
  of Qwen 3.5/3.6 35B-A3B, Inkling 2 Mini, Gemma 4 26B-A4B or Qwen4 35B-A3B, K-quant, legacy
  or IQ (Unsloth's UD files included), and keeps its experts' blocks as they
  are. See [GGUFs](#ggufs).
- **Models across drives.** `tools/model_manager.sh` lists, moves, swaps and
  deletes installs between an internal drive and an external one, re-verifying
  each move so the model still loads, and keeps a history of what it and
  `tools/add_model.sh` did ([below](#the-model-history)).
- **Another model's chat template on an existing install.**
  `TinyTitanServer --chat-template <file>` renders prompts with a different
  Jinja template without touching the install or its receipt; every prompt,
  with or without tools, goes through it, and prompt-cache continuations are
  verified against it.
- **Gemma 4 26B-A4B.** Text, thinking, tool calls and images, verified
  against turbo-fieldfare, which it outruns on the M4 Air: 22 against 10 tok/s
  writing a short answer, 10.6 against 5.4 at 27k tokens of context, and a
  one-image question in 5.5–9.7 s against 10.5–16.8. See [Gemma 4](#gemma-4).
- **Images.** With a model's mmproj in `~/.tinytitan/mmproj/` (or Gemma's
  vision pack beside its install), the server takes images on all three APIs.
  See [Images](#images).
- **An installer of its own.** `tools/install_optimized.sh` builds Stowaway,
  installs all of its programs into `~/.tinytitan/bin` and creates the
  `stowaway` command; upstream's installer is not needed.
- **8-bit layers at full speed.** Installs that keep attention and the head at
  8 bits (Unsloth's UD-MLX layout) prefill on the tensor-core path and decode
  through a vectorized 8-bit GEMV with a fused GDN input projection; a RAM
  target gets cache sizes between 64 and 96 slots. On the calibrated Qwen 3.6:
  time to first token 27 s → 7.6 s on a 1.8k-token prompt, sampled decode
  8 → 13 tok/s.
- **Measured quality, and a better Qwen 3.6.** `TinyTitanCLI --kld-base`
  scores an install against a llama.cpp KL-divergence reference, and
  `benchmark/calibrated_expert_quant.py` re-rounds a 4-bit checkpoint's experts
  with an importance matrix. The resulting Qwen 3.6 is 4× closer to the
  original model than the plain mlx-community 4-bit. See the
  [quality study](docs/qwen36-4bit-quality-study.md).

Every kernel change has its own off switch (`TINYTITAN_FLASH_ATTN=0`,
`TINYTITAN_DECODE_GQA=0`, …), listed in
[QUICKSTART.md](QUICKSTART.md#if-something-looks-wrong). The commit messages
carry the per-kernel measurements. The rest of the documentation is indexed in
[docs/README.md](docs/README.md).

## Getting started

[QUICKSTART.md](QUICKSTART.md) is the full walkthrough. In short:

```bash
# 1. Build Stowaway and install it, with a `stowaway` command
gh repo clone shaunbeach/Stowaway ~/Documents/Stowaway
cd ~/Documents/Stowaway && tools/install_optimized.sh

# 2. Add a model: Ornith 1.5 35B-A3B, about 70 GB downloaded and 20 GB kept.
#    Name it ornith-1.5-35b-a3b when asked, so it gets its measured profile.
stowaway add-model https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B

# 3. Start it
stowaway --ram 10 --thinking on
```

Building needs Apple's command-line tools (`xcode-select --install`). Nothing
from upstream TinyTitan's own installer is needed: the programs go into
`~/.tinytitan/bin`, the models into `~/.tinytitan/models`, and `stowaway` runs
this checkout's launcher on port 8081. `install_optimized.sh` writes that
command only when there is none, or when it is one it wrote, so a wrapper of
your own at `~/.local/bin/stowaway` is left alone.

### Memory

`--ram <GB>` is a target for the whole server process (whole or one decimal,
such as `--ram 2.5`): the expert cache gets what is left after the resident
weights, the runtime and its prompt-reading scratch, the K/V of a conversation
as long as `--context` (32k tokens when it is not given) and the prompt cache's
RAM tier (512 MiB under a target). A longer conversation grows past the target,
and the server logs `ram over target`; `GET /metrics` shows the parts under
`memory`. Inkling 2 plans 16 expert slots at `--ram 7`, 24 at 7.5, 40 at 9 and
48 at 10. Measured at 24 slots: 6.2 GB at 5k tokens, 6.8 at 18k, 7.3 at 35k
(it was 8.5, 9.5 and 10.5 GB when only the weights were counted). 10 suits a
16 GB Mac with little else running; 8 leaves room for a browser.

**Small Macs.** Each model has a floor: its weights, runtime and scratch plus
the smallest cache that holds one token's experts. Below it the server refuses
the target and names the number. Above it, a small target first turns off the
prompt cache's RAM tier (snapshots still go to disk), then reads prompts in
1,024-token chunks, then plans K/V for a shorter chat, unless you set those
yourself. Floors here: LFM2.5 8B-A1B 1.9 GB, Ornith 2.6 GB (3.5 with its
vision encoder; `--no-mmproj` leaves it out), Gemma 4 2.9, Inkling 3.5,
Qwen3.8 6.2. Measured: LFM2.5 at `--ram 2` peaked at 1.6 GB; Ornith at
`--ram 2.7` peaked at 2.6 GB and wrote 4-6 tok/s, since almost every expert is
read from the SSD. LFM2.5 holds all 32 experts a layer from `--ram 6.3`, so it
never reads the SSD after warming up.

Without `--ram`, the cache uses the install's measured profile (`ModelProfile.swift`: 9 GiB for the 35B-A3B models
at 4-bit, 10 GiB at 8-bit), held to a third of physical memory and rounded down to
whole cache slots: on a 16 GB Mac, Ornith 4-bit gets 4.2 GB (64 slots).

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

Unattended, every question is a flag (`--bits 4 --to internal --yes`, and
`--progress json` for one JSON event per line). Every failure has a stable code
explained, with its fix, in [docs/add-model-errors.md](docs/add-model-errors.md).

The check reads only the repo's config, tensor index and chat template, and
answers `ready`, `blocked` (the architecture is served but the repo is gated or
incomplete) or `unsupported`, with the reason. Other sizes of the same family
(Qwen3.5-122B-A10B, for example) and other architectures (Llama, Qwen3 MoE)
are not supported; Gemma 4 has its own path, below. An added model runs on the family's default tuning,
without the golden baseline, profile row and ANE sidecar that the catalogue
models have. [docs/adding-a-model.md](docs/adding-a-model.md) covers both
paths.

### GGUFs

A llama.cpp GGUF of the Qwen3.5-MoE 35B-A3B architecture, of Inkling 2
Mini (`inkling2_loop`, NVFP4 experts included), or of Gemma 4 26B-A4B
(`gemma4`), installs with its own quantization: the routed experts keep the file's blocks (the
K-quants Q3_K-Q6_K, Q8_0, the legacy Q4_0/Q4_1/Q5_0/Q5_1, Q2_0, and the IQ
formats IQ1_S, IQ2_XXS/XS/S, IQ3_XXS/S and IQ4_NL/XS -- every Q2-Q8 file most
uploaders publish, Unsloth's "UD" ones included), and the rest of the model
is requantized to 8-bit. Each layer keeps its own expert size, so a file that
widens only a few layers costs nothing on the others. The tokenizer and chat template come from the
original model's repository.

```bash
tools/add_model.sh https://huggingface.co/<org>/<name>-GGUF      # lists the files, asks the rest
tools/add_model.sh <org>/<name>-GGUF --check-only                # the file list alone
tools/add_model.sh <org>/<name>-GGUF --gguf-file <file>.gguf --to <location> --yes
```

`add_model.sh` takes the GGUF route for a repository named `-GGUF`, a link to
one `.gguf` file, or a repository with no checkpoint but GGUF files
(`tools/add_gguf.sh` is the same route under its first name). It lists the
files smallest first with the disk each needs, marks the ones it cannot read
(TQ, MXFP4, BF16) and the ones already installed, and
leaves out projectors, MTP heads, drafts and importance matrices. It reads the
chosen file's header with a range request before downloading, takes the
tokenizer from the original model (named in the file, the model card, or the
repository's name without `-GGUF`; `--gguf-base` overrides), and resumes an
interrupted download. Allow about three times the file's size free while it
installs. Measured on Qwen 3.6 (bartowski's
Q3_K_M, KLD against Q8 over 8k tokens): 0.053, against 0.018 for the
calibrated 4-bit and 0.073 for the plain MLX 4-bit, with experts 84% of the
4-bit size. Gemma 4 26B-A4B (Unsloth, KLD against the Q8_0 GGUF inside a
chat turn): UD-Q4_K_S 0.056 and UD-IQ4_XS 0.130, against 0.657 for the MLX
4-bit install; on the internal SSD IQ4_XS decodes 15-16% under the MLX install
(16.4 against 19.8 tok/s warm) and Q4_K_S 35-38% under it. Stowaway agrees with
llama.cpp on the same file: 99.0% same top token in chat turns
([docs/parity.md](docs/parity.md), which also checks chat templates against
transformers). [docs/gguf-import-plan.md](docs/gguf-import-plan.md) has the details and
what is still open.

### MiniCPM-V 4.7 and LFM2.5

These two install by hand rather than through `add_model.sh`.

**MiniCPM-V 4.7 35B-A3B** is a Qwen3.5-MoE 35B-A3B inside openbmb's own
wrapper. Convert it with
`tools/prepare_agentworld.py --model minicpmv47 --bits 4 --output <dir> --work <dir>`
and install the snapshot with `TinyTitanRepack --input-snapshot <dir>
--model-id minicpm-v-4.7-35b-a3b-4bit --output <install>`. Measured here
against openbmb's Q8_0 GGUF on wikitext: mean KLD 0.110, 87.5% same top token,
and 18.7-20.3 tok/s decode (Ornith 4-bit: 0.183 against its own Q8_0, 21.5
tok/s). It takes images with its own mmproj (see Images).

**LFM2.5-24B-A2B** (LiquidAI, its own `lfm2moe` family: short convolutions and
attention, 64 experts at top-4) converts from `LiquidAI/LFM2.5-24B-A2B-MLX-bf16`
with `tools/prepare_lfm2.py --source <mlx-bf16> --out <dir> --experts-bits 4
--rest-bits 8` (needs `mlx`) and installs the same way. Text only, with its
Python-style tool calls. On this 16 GB Mac it decodes at about 12 tok/s: its
5.3 MB experts make it no faster than the 35B-A3B models.

### Inkling 2 Mini

**Inkling 2 Mini** (thinkingmachines, `inkling2_loop`: a 24-layer model whose
middle 12 layers run three times per token, 128 experts at top-8) converts
from the vendor's NVFP4/MXFP8 checkpoint with
`tools/prepare_inkling2.py --bits 4 --dense-bits 8 --experts nvfp4 --output <dir>`
(the vendor's NVFP4 experts read as shipped) and installs with
`TinyTitanRepack --input-snapshot <dir> --model-id inkling-2-mini
--output <install>`. Text and images (through its own mmproj; see
[Images](#images)), with thinking and tool calls. On this Mac it decodes at
about 11 tok/s after a 3.7k-token prompt with `--hotrod`, 4.7 without. Build choices, quality numbers
and what was tried: [docs/inkling-2-mini.md](docs/inkling-2-mini.md).

### Qwen4 35B-A3B

Qwen4-35B-A3B (`qwen4_moe`, the Flash-Next architecture: hyper-connection
streams, sparse-indexed attention every fourth layer, 256 experts top-8, and
a hashed n-gram embedding at layer 1) installs from Unsloth's GGUF. Its
n-gram table ships as the second file of the split, an 11.5 GB IQ4_NL
tensor, which the install keeps as `ngram_table.bin` and reads a few rows
per token; the converter-built fp16 table would be 41 GB. The tokenizer,
`config.json` and chat template come from Qwen's repository. `add_model.sh`
takes this route (the model card names `Qwen/Qwen4-35B-A3B`):

```bash
tools/add_model.sh unsloth/Qwen4-35B-A3B-GGUF                     # lists the quants, asks the rest
tools/add_model.sh unsloth/Qwen4-35B-A3B-GGUF --to <location> --yes \
  --gguf-file Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
```

It downloads both parts and installs with the same command as by hand:

```bash
TinyTitanRepack --input-gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --config-dir <Qwen/Qwen4-35B-A3B config, generation_config, tokenizer files, chat_template.jinja> \
  --model-id qwen4-35b-a3b-ud-q4_k_m --output <models>/qwen4-35b-a3b-ud-q4_k_m
```

The UD-Q4_K_M download is 35.2 GB, the install 32.4 GB, and about 110 GB
must be free while it installs. Images need the mmproj linked by hand
([Images](#images)); the route does not fetch it. Thinking levels are what
its template defines: off, low, high (the
default for "on") and xhigh. Its template writes a system line on every chat
("Reasoning effort is set to off."), compact `<think></think>`, and tool
results as a `tool` turn, so every Qwen4 chat is rendered through the
template, which matches transformers on all 20 parity prompts. Against
llama.cpp on the same file: mean KLD 0.022 over 4,094 WikiText-2 positions
(PPL 7.28 against 7.22) and 97.6% the same top token in chat turns, short of
Gemma 4's 99.0%; where the difference comes from is still open
([docs/parity.md](docs/parity.md#qwen4)).

Speed and quality on a 16 GB M4 Air (2026-12-13), the UD-Q4_K_M install at
`--ram 11.2 --prompt-cache-ram 0 --no-mmproj` (88 expert slots), KV 8-bit.
KLD is against Unsloth's Q8_0 over 4 x 4,096 tokens each of code and of
WikiText; speed is decode on a 1.8k-token document read cold, then warm, and
on a short code prompt, 256 tokens at temperature 0:

| HotRod | KLD code | KLD WikiText | tok/s cold / warm / code |
|---|---|---|---|
| off (80 slots, 2026-12-05/08) | 0.0069 | 0.037 | 9.8-10.1 / 12.0-12.2 / 5.7-5.9 |
| `--hotrod-budget 0.03` | 0.0122 | 0.063 | 14.7 / 17.2 / 13.8 |
| `--hotrod-budget 0.04` | 0.0133 | 0.071 | 15.3 / 17.5 / 15.2 |
| `--hotrod-budget 0.05` | 0.0146 | 0.075 | 15.7 / 17.5 / 15.8 |

Each step down in budget lowers KLD by about 8% and costs speed mostly on
code. Unsloth's Q8_0 n-gram table in place of the IQ4_NL one changed neither
KLD nor speed measurably. A hybrid build, Unsloth's experts with
imatrix-calibrated 4-bit residents, is ~10% faster on warm documents but
scores worse (0.126 WikiText at budget 0.05). Builds, every measurement and
how each was made: [docs/qwen4.md](docs/qwen4.md).

**DFlash speculative decoding (experimental, opt-in).** With the DFlash2
drafter for Qwen4 installed beside the model (a GGUF conversion of
`RadixArk/Qwen4-35B-A3B-Dflash2`, installed with `TinyTitanRepack
--input-gguf`, 0.4 GB), `TINYTITAN_DFLASH=1` drafts a block of tokens each
step and checks them in one pass of the full model. With HotRod off the output
is byte-identical to DFlash off, greedy and seeded sampling alike. Measured:
code +24% with HotRod off and +8% at budget 0.05; a 9.2k-token document is
even with HotRod off and 4-15% slower at 0.05. An adaptive switch pauses
drafting when it is not paying (`TINYTITAN_DFLASH_ADAPTIVE=0` turns it off).
The drafter's memory is not yet counted in `--ram`, and there is no server
flag for it. Plan and results: [docs/plan-dflash.md](docs/plan-dflash.md).

### Gemma 4

Gemma 4 26B-A4B runs from turbo-fieldfare's install of
`mlx-community/gemma-4-26b-a4b-it-4bit` (`gemma4.gturbo`, about 16 GB), which
Stowaway loads as it is:

```bash
TinyTitanServer --model <path>/gemma4.gturbo --ram-budget 10G
```

It also installs from a llama.cpp GGUF of `google/gemma-4-26B-A4B-it`
(`tools/add_model.sh unsloth/gemma-4-26B-A4B-it-GGUF`, see [GGUFs](#ggufs)),
which keeps the file's calibrated experts and 8-bit attention: closer to the
original than the MLX 4-bit install, at about 2.5 GB of resident weights
against 1.4. Its vision pack, `gemma4.vision.gturbo` beside the install, is found by
itself. Thinking, tool calls and the prompt cache work as they do for Qwen.
Reading long prompts is still about 15% slower than turbo-fieldfare (114
against 136 tok/s at 27k tokens); writing is about twice as fast. Its 25
sliding-window layers keep only their 1,024-token window between prompt
chunks (compact rings, as on Inkling 2): 397 MiB less K/V at every length,
same speed and output (`TINYTITAN_COMPACT_RINGS=0` restores the old rings).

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
tools/model_manager.sh log                  # what the tools did, newest last
tools/model_manager.sh check                # find changes made outside the tools
```

An install's receipt is bound to its folder, and a model moved by hand refuses
to load until the receipt is re-issued. A move here copies the model, re-checks
every file at the new place, re-issues the receipt there, and only then
deletes the original, so an interrupted move leaves the original untouched.
The drives are named folders:

```bash
export TINYTITAN_MODEL_LOCATIONS="internal=$HOME/.tinytitan/models;external=/Volumes/External/tinytitan/models"
```

### The model history

Every add, install, move, swap, delete, verify and clean that
`tools/add_model.sh` and `tools/model_manager.sh` make is appended to
`~/.tinytitan/model-log.jsonl` (`TINYTITAN_MODEL_LOG` moves it), one JSON
object a line: when, what, where from and to, and each install's manifest
SHA-256, which tells apart two installs that share a model id. A long
operation writes a start line and an end line, so one cut off part way shows
as a start with no end. The file is on the boot disk, so it is there when an
external drive is not.

```bash
tools/model_manager.sh log [--last N] [--all]   # the history as a table
tools/model_manager.sh log note "<text>"        # record something done by hand
tools/model_manager.sh check                    # compare the drives with the history
```

What is done outside the tools (a folder deleted in Finder, one install copied
over another) is not recorded as it happens. `check` replays the history,
compares it with the connected drives and records each difference (`missing`,
`new`, `changed`) with the date it was found; a drive that is not connected is
left out. The first `check` records what is installed as the starting point.

Unset, it uses the launcher's models folder plus any mounted volume that has a
`TinyTitan/models` folder. The add wizard offers the same drives. The server
reads one models folder at a time, so start a model on another drive with
`TINYTITAN_MODELS_DIR=<folder> stowaway`.

## Using it

The server, its clients and its runtime controls are upstream's, with the
changes listed below. It listens on `127.0.0.1` only, speaks OpenAI Chat Completions, the
Responses API and the Anthropic Messages API, and works with Codex, Claude
Code, Qwen Code, OpenCode, Zed and `curl`. For those details, see the upstream
[README](https://github.com/Pummelchen/TinyTitan#readme) and
[wiki](https://github.com/Pummelchen/TinyTitan/wiki), in particular the
[server guide](https://github.com/Pummelchen/TinyTitan/wiki/OpenAI-Compatible-Server)
and [runtime controls](https://github.com/Pummelchen/TinyTitan/wiki/Runtime-Controls).
Using it from Arc is in [QUICKSTART.md](QUICKSTART.md#5-add-it-to-arc).

What differs from upstream's server (the audit record is
[docs/upstream-audit-sweep.md](docs/upstream-audit-sweep.md)):

- A request whose `Host` is not this Mac is refused (403), which closes DNS
  rebinding; clients on `127.0.0.1` or `localhost`, and SSH tunnels, are
  unaffected.
- Text in a message that spells a control token (`<|im_end|>`,
  `<|im_start|>`, Gemma's turn markers) stays text: a fetched page or tool
  result cannot close its turn and open a system one. Upstream refuses such
  requests instead, which would also refuse an agent reading source files
  that mention the markers.
- `min_p` is honoured (candidates below `min_p` x the top token's probability
  are dropped); upstream refuses a non-zero value.
- A busy `--port` is reported before the model loads, and a crash risk in the
  request queue (upstream's AUD-143) is fixed.
- A thinking budget, off by default, as llama.cpp has it:
  `--reasoning-budget N` caps each request's thinking at N tokens (-1 no
  limit, 0 no thinking), and `--reasoning-budget-message "..."` is forced on
  its own line before the end-of-thinking tag when it runs out; the model then
  answers. A request overrides both with `reasoning_budget_tokens` (or
  `thinking_budget_tokens`) and `reasoning_budget_message`, and an Anthropic
  `thinking.budget_tokens` is enforced the same way. The launcher takes the
  same two flags (`stowaway --reasoning-budget 8192`). Every request's log line
  reports `thinking_tokens=` and `budget_hit=`, so a budget can be chosen from
  how long a model really thinks: keep a log (`stowaway 2>&1 | tee -a
  ~/.tinytitan/server.log`) and `python3 tools/thinking_report.py <log>` prints
  the spread. [docs/reasoning-budget.md](docs/reasoning-budget.md) has the
  details and how to choose one.

### Timings and metrics

Stowaway adds two things upstream does not have:

- **A `timings` object on every Chat Completions response.** It goes at the
  top level of a normal response, and on the chunk that carries
  `finish_reason` in a stream. It uses llama.cpp's field names with
  llama.cpp's meanings: `prompt_n` is the number of tokens actually
  prefilled, `cache_n` the number served from the prompt cache, plus
  `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`,
  `predicted_per_second`, and `draft_n` / `draft_n_accepted` when MTP ran.
  Tools that read llama.cpp's tok/s read these too. Stowaway's own fields:
  `ttft_ms` and `first_content_ms` (from arrival to the first token, and to
  the first answer token after any thinking), `queue_ms`, `load_ms` (a model
  load or switch), `setup_ms` with its parts `prepare_ms`, `cache_lookup_ms`
  and `vision_ms`, `total_ms`, `cache_tier` (`live`, `ram`, `disk` or
  `none`), and `expert_hits`, `expert_misses`, `expert_hit_rate` and
  `ssd_read_mib` for routed experts. The Responses and Messages APIs keep
  their bodies as their clients expect them; their timings are in `/metrics`.
- **`GET /metrics`**, a JSON document for monitoring: server version and
  uptime, the model, requests (completed, failed, cancelled, running, queued,
  per endpoint), token totals, average prefill and decode tok/s and TTFT,
  prompt-cache hits by tier, expert hit rate and SSD reads, the process's
  memory footprint, and the last 32 requests with their timings
  (`recent_requests`, newest last; `last_request` is the newest). The ids
  match the response ids (`chatcmpl-…`, `resp_…`, `msg_…`).

```bash
curl -s 127.0.0.1:8081/metrics | jq '.averages, .last_request.timings'
```

The server log's `request … completed` line ends with the same figures:
`queue= ttft= prefill=N@tok/s decode=N@tok/s cache= ssd=`.

## Images

Gemma 4 reads images through its vision pack, `<install>.vision.gturbo`,
found beside the install (or in `~/.tinytitan/mmproj/` under the model's
name). Each image is scaled to 280 tokens, Google's default;
`--image-max-tokens` takes 70 to 1120 for finer detail (a 24-line parts list
read exactly at both 280 and 1120, and 1120 costs about 14 s to encode instead
of 2). The rest of this section is about Qwen.

Qwen 3.6 and Ornith 1.5 35B-A3B are vision-language models; the installer
keeps only their text weights. Their vision tower comes as an mmproj
GGUF, the file llama.cpp uses. Put it in `~/.tinytitan/mmproj/`, named after
the model, and the server loads it by itself -- plain `stowaway` then takes
images:

```bash
mkdir -p ~/.tinytitan/mmproj
ln -s ~/Downloads/mmproj-Ornith-1.5-35B-BF16.gguf ~/.tinytitan/mmproj/ornith-1.5-35b-a3b.gguf
ln -s ~/Downloads/mmproj-BF16.gguf               ~/.tinytitan/mmproj/qwen3.6-35b-a3b.gguf
```

The name is the install's model ID (`manifest.json`), with or without its
`-4bit`/`-8bit` suffix, so one file serves both widths. `--mmproj <file>` names
a file explicitly, `--no-mmproj` turns images off, and `TINYTITAN_MMPROJ_DIR`
moves the folder. A file that doesn't fit its model is logged and skipped;
the model still starts, text-only.

| Model | mmproj |
|---|---|
| Ornith 1.5 35B-A3B | `mmproj-Ornith-1.5-35B-BF16.gguf` from [ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) |
| Qwen 3.6 35B-A3B | `mmproj-BF16.gguf` (or F16/F32) from [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) |
| MiniCPM-V 4.7 35B-A3B | `mmproj-model-f16.gguf` from [openbmb/MiniCPM-V-4.7-35B-A3B-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf), named `minicpm-v-4.7-35b-a3b.gguf` |

The two Qwen files hold identical weights (all 334 tensors), so either works with
either model. Only the mmproj is needed, not the large GGUFs beside it. It
must be F32, F16 or BF16 (not quantized), a Qwen3-VL merger
(`clip.projector_type = qwen3vl_merger`), and write rows as wide as the
model's hidden size; the server checks all three at launch.

MiniCPM-V's tower is its own design (SigLIP with two 2x2 merges, the 16x
mode). Each image is read once at overview resolution, about 448x448 pixels
and 64 tokens, encoded in about 0.3 s; MiniCPM's own processor also cuts a
large image into up to nine detail slices, which this server does not, so very
fine print in a large image is read less well than upstream. The 4x mmproj
(`mmproj-model-f16-4x.gguf`) is not supported.

Inkling 2 Mini reads images through its own mmproj, named
`inkling-2-mini.gguf`, at one token per 40x40 pixels and up to 1,296 tokens
(1920x1080) unless `--image-max-tokens` says otherwise. See
[docs/inkling-2-mini.md](docs/inkling-2-mini.md#images).

- **Sending images.** Chat Completions `image_url` parts, Responses
  `input_image` parts and Anthropic `image` blocks, in user messages and in
  tool results (a screenshot a tool returned). Images must be inline
  (`data:` URLs or base64): the server is loopback-only and fetches nothing.
  With a vision tower available the request body limit rises from 1 MiB to
  32 MiB.
- **Resolution.** Each image is scaled to between `--image-min-tokens` and
  `--image-max-tokens` prompt tokens (both default 1024, about a megapixel).
  Don't lower the minimum to save time: at 300 tokens the model misread 64 px
  bold text ("HIRE" for "HELLO 42"), and read it exactly at 1024. llama.cpp
  warns about the same threshold. An image over 25 megapixels is decoded at a
  reduced size first, and one over 120 megapixels is refused.
- **Cost.** On the M4 Air, encoding a 1024-token image takes about 3.4 s, and
  its tokens are then prefilled like text. The tower's weights stay in the
  mapped file, so they cost memory only while an image is being encoded.
- **Limits.** Requests with images are not prompt-cached (identical image
  tokens can't tell two images apart) and don't use MTP. Images need the GPU
  engine, one request at a time (`--max-concurrent-sequences 1`, the default). Video is
  not supported.

The encoder is checked against transformers' `Qwen3VLVisionModel`:
`tools/vision_reference.py` compares it on real images (0.2–1% relative
error, where transformers' own bf16 run is 5–12% off). The multimodal rotary
positions are unit-tested against `get_rope_index`, and text-only prompts
decode byte-identically with and without this change.

## Development

```bash
swift build -c release
swift test --no-parallel                  # never loads a model
tools/lint.sh                             # the gates CI enforces beyond the compiler
cd benchmark && python3 -m unittest test_prepare_qwen38 test_qwen38_resume_e2e \
    test_model_check test_model_manager test_add_model   # converter and tooling suites
```

With only the Command Line Tools installed (no Xcode), `swift test` fails with
`plugin for module 'TestingMacros' not found`. Point it at the plugin:

```bash
swift test --no-parallel \
  -Xswiftc -plugin-path -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing
```

[AGENTS.md](AGENTS.md) holds the working rules, including the model-run
preconditions and the golden-baseline check
(`tools/golden-baseline.sh --check <target>`) that any runtime change must
pass. [docs/repository-layout.md](docs/repository-layout.md) maps the tree.

### Following upstream

This repository's remotes are `mine` (Stowaway) and `upstream`
(Pummelchen/TinyTitan). The upstream push URL is disabled on purpose, so
nothing from here can reach the original project:

```bash
git fetch upstream
git log --oneline HEAD..upstream/main   # what TinyTitan has that Stowaway doesn't
```

## Credits

- **[TinyTitan](https://github.com/Pummelchen/TinyTitan)** by André Borchert
  is the engine, format, converter, server and tooling Stowaway is built on.
  Everything not listed under [What Stowaway changes](#what-stowaway-changes)
  is his work.
- TinyTitan is itself a fork of
  [drumih/turbo-fieldfare](https://github.com/drumih/turbo-fieldfare). Its Qwen
  3.6 integration was created by [NeelM0906](https://github.com/NeelM0906) in
  [upstream PR #29](https://github.com/drumih/turbo-fieldfare/pull/29), and its
  concise mode derives from the
  [Nail-Qwen3.6-35B-A3B](https://huggingface.co/peculiar-ragdoll/Nail-Qwen3.6-35B-A3B-MLX)
  chat template by [peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll).
- Stowaway's Gemma 4 support, including its vision pack format and the
  fused kernels it ports, comes from
  [turbo-fieldfare](https://github.com/drumih/turbo-fieldfare), which it was
  checked against.

Please don't send TinyTitan or turbo-fieldfare issues or email about
Stowaway; its changes are not theirs to support.

## License

Apache License 2.0, as TinyTitan and turbo-fieldfare: see [LICENSE](LICENSE)
and [NOTICE](NOTICE) (TinyTitan, Copyright (c) 2026 André Borchert).
Stowaway's modifications are described above and in its commit history, and
are released under the same license.
