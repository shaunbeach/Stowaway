# Installing models

Every way to install a model, what each route supports, and what was measured.
The [README](../../README.md#supported-models) has the short list of supported
models.

Commands that start with `stowaway` use `~/.stowaway/models`. The scripts under
`tools/` use the checkout's own `models/` folder unless `STOWAWAY_MODELS_DIR`
says otherwise, so set it once in a shell where you call them directly:

```bash
export STOWAWAY_MODELS_DIR=~/.stowaway/models
```

Unless a line says otherwise, measurements are from a 16 GB MacBook Air M4.
"KLD" is mean KL divergence from the named reference; lower is closer.

## From a Hugging Face URL

```bash
stowaway add-model https://huggingface.co/<org>/<name>            # asks the rest
stowaway add-model https://huggingface.co/<org>/<name> --dry-run  # stops before downloading
python3 tools/model_check.py https://huggingface.co/<org>/<name>  # the compatibility check alone
```

This downloads the original checkpoint, quantizes it, installs it and verifies
the result. It accepts:

- **Qwen3.5-MoE at the exact shape of Qwen 3.6 35B-A3B**: Ornith 1.5, and Qwen
  3.5 and 3.6 35B-A3B. 4-bit or 8-bit.
- **Gemma 4 26B-A4B**, 4-bit.

The check reads only the repository's config, tensor index and chat template. It
answers `ready`, `blocked` (a supported architecture, but the repository is
gated or incomplete) or `unsupported`, with the reason. Other sizes of the same
family, such as Qwen3.5-122B-A10B, and other architectures, such as Llama, are
not supported.

A 35B-A3B at 4-bit downloads about 70 GB, needs about 50 GB free while it
converts (one source file is on disk at a time) and keeps 20 GB. For Ornith 1.5,
type `ornith-1.5-35b-a3b` as the name, so that it gets its measured speed
profile; a name Stowaway does not know runs on the family's defaults.

For scripts, every question is a flag: `--bits 4 --to internal --yes`, and
`--progress json` prints one JSON event per line. Each failure has a stable code,
explained in [add-model-errors.md](add-model-errors.md).

## From a GGUF

```bash
stowaway add-model <org>/<name>-GGUF                 # lists the files, asks the rest
stowaway add-model <org>/<name>-GGUF --check-only    # the file list alone
stowaway add-model <org>/<name>-GGUF --gguf-file <file>.gguf --to <location> --yes
```

A llama.cpp GGUF installs with its own quantization: the experts keep the file's
blocks unchanged, and the rest of the model is converted to 8-bit. The tokenizer
and chat template come from the original model's repository.

| | Supported |
|---|---|
| Architectures | Qwen 3.5/3.6 35B-A3B, Qwen4 35B-A3B, Inkling 2 Mini, Gemma 4 26B-A4B |
| K-quants | Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 |
| IQ formats | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| Others | Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, NVFP4 |
| Not supported | TQ, MXFP4 and BF16 experts |

That includes Unsloth's "UD" files, which mix formats between layers. Each layer
keeps its own expert size, so a file that widens a few layers costs nothing on
the others.

The wizard lists the files smallest first with the disk space each needs, leaves
out projectors and draft heads, and reads the chosen file's header before
downloading. The original model is found from the file, the model card or the
repository's name; `--gguf-base` overrides it. Allow about three times the file's
size in free space during the install. An interrupted download resumes.

The import was checked against llama.cpp on the same files
([parity.md](../contributing/parity.md)), and [gguf-import.md](../studies/gguf-import.md) has the
design and the per-model results.

## From the catalogue

`tools/install_models.sh` installs a fixed list of models from pinned releases:

```bash
export STOWAWAY_MODELS_DIR=~/.stowaway/models
tools/install_models.sh              # what is available, and what is installed
tools/install_models.sh qwen36       # install one (4-bit)
tools/install_models.sh --help       # sources and disk sizes
```

It includes Ornith 1.5, Qwen 3.6, Qwen-AgentWorld and KAT-Coder V2.5 35B-A3B,
Qwen3.8-Flash-Next 125B-A6B, the pruned Groot 19B-A3B and 65B-A6B, and the dense
Qwen 3.5 2B, 4B and 9B, each at 4-bit and 8-bit. Run it without arguments for the
full list. Those not in the README's table (AgentWorld, KAT-Coder, Groot) come
from the upstream baseline and have not been measured on this project's Mac. The dense models also run on the CPU engine. Qwen3.8-Flash-Next is a
360 GB download.

## Notes by model

### Qwen4 35B-A3B

```bash
stowaway add-model unsloth/Qwen4-35B-A3B-GGUF \
  --gguf-file Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --to <location> --yes
```

The download is 35.2 GB in two parts, the install is 32.4 GiB (34.8 GB), and about
110 GB must be free while it installs. The second part is an 11.5 GB n-gram embedding
table, which stays on disk and is read a few rows per token. Reasoning levels
are off, low, high (the default for "on") and xhigh.

Measured in December 2026 with UD-Q4_K_M at
`--ram 11.2 --prompt-cache-ram 0 --no-mmproj`, 8-bit K/V, 256 tokens at temperature
0. KLD is against Unsloth's Q8_0 over 4 × 4,096 tokens each of code and WikiText.
Speed is for a 1,800-token document read with a cold and then a warm expert cache,
and for a short code prompt:

| Tempo | Slots a layer | KLD, code | KLD, WikiText | tok/s cold / warm / code | Measured |
|---|---:|---:|---:|---|---|
| off | 96 | 0.0069 | 0.0367 | 11.4 / 14.4 / 7.1 | 21 / 25 December |
| **`--tempo` (`0.02` default)** | **96** | **0.0102** | **0.0494** | **17.2 / 17.8 / 16.1** | 25 December |
| `--tempo-budget 0.03` | 96 | 0.0109 | 0.0545 | 17.7 / 18.1 / 16.8 | 25 December |
| `--tempo-budget 0.04` | 96 | 0.0122 | 0.0570 | 17.9 / 18.5 / 17.4 | 25 December |

From a short code prompt, the default `0.02` budget writes 2.3× as fast as exact
mode; after a warm document, 1.24×. At 96-slot-class budgets, Qwen4 spreads the
same total memory across layers using the `qwen4-sensitivity` layout. The same
arguments have given 96 slots instead of 88 since 16 December, when the
token-embedding table moved to disk, where it is read a row at a time.

On the same UD-Q4_K_M file and WikiText positions, Stowaway scores a KLD of
0.0335 against the Q8_0 and llama.cpp 0.0345: the engine adds no measurable loss
of its own. [qwen4.md](../studies/qwen4.md) has every build and measurement.

**DFlash speculative decoding (experimental, off by default).** With the DFlash2
drafter installed beside the model, `STOWAWAY_DFLASH=1` drafts several tokens
at a time and checks them in one pass. With Tempo off, the output is
byte-identical to decoding without it (+24% on code; neutral on a 9,200-token
document). Under the post-overhaul Tempo `0.02` setup on a 16 GB Mac
(26 December 2026), it adds only +3.7–5.6% on short warm code (−1.4% cold)
while costing 8 expert slots (disabling off-RAM embeddings: 96 → 88), +420 MB
outside `--ram`, and +18–46% more SSD reads; it also turns off under
`--reasoning-budget` and slows long-document summaries under Tempo. See
[qwen4-dflash.md](../studies/qwen4-dflash.md).

### Inkling 2 Mini

A 24-layer model whose middle 12 layers run three times per token. It installs
from a GGUF, or from the vendor's checkpoint with its NVFP4 experts kept as
shipped:

```bash
python3 tools/prepare_inkling2.py --bits 4 --dense-bits 8 --experts nvfp4 --output <snapshot>
~/.stowaway/bin/StowawayRepack --input-snapshot <snapshot> --model-id inkling-2-mini --output <install>
```

On the NVFP4 build with `--tempo` (default budget `1.0` under calibrated
sigmoid-bias scoring, 8-bit K/V, 26 December 2026), it writes 15.2 tok/s after
a warm 1,800-token document and 14.0–15.3 tok/s on short code at 48 slots
(reaching 17.6–18.1 tok/s on code at `--ram 11` / 80 slots with budget `0.8`).
For higher K/V accuracy than symmetric `STOWAWAY_INKLING_KV8=1` (`K8/V8`), pass
`--kv-k-bits 16 --kv-v-bits 8` (`K16/V8`): keeping Inkling's un-normed keys in
FP16 cuts mean K/V KLD by 18% and max KLD by 56.5% at nearly identical speed
while still saving 23.4% K/V RAM vs `K16/V16`.
It cannot turn reasoning off; "off" selects its lowest level.
[inkling-2-mini.md](../studies/inkling-2-mini.md) covers builds, quality and what was tried.

### Gemma 4 26B-A4B

Gemma 4 installs from its URL, from a GGUF such as
`unsloth/gemma-4-26B-A4B-it-GGUF`, or not at all: Stowaway loads a
turbo-fieldfare install (`gemma4.gturbo`) as it is.

Loss measured inside a chat turn, against the Q8_0 GGUF, and warm decode speed
after a 3,700-token prompt on the internal SSD (30 November 2026):

| Build | KLD | tok/s |
|---|---:|---:|
| GGUF UD-Q4_K_S | 0.056 | 12.0–12.4 |
| GGUF UD-IQ4_XS | 0.130 | 16.4 |
| MLX 4-bit | 0.657 | 19.6–20.0 |

Unsloth's UD-Q4_K_XL (20 December 2026) scores 0.053 on the same text and
writes 14.4 tok/s after a 1,800-token document at `--ram 11.2` (64 slots),
15.9 with `--tempo-budget 0.04`. Use `--ram 10.5` (48 slots) to keep long
prompts from pushing other apps into swap. For an extra ~20% decode speedup on
internal NVMe (`16.7 → 20.0 tok/s` with Tempo), opt in to the barrier-free
sliding-window attention kernel with `STOWAWAY_GEMMA4_FAST_SWA=1` (median KLD
`2.4e-5`; off by default to preserve bit-identical goldens). [gemma4.md](../studies/gemma4.md)
has the full panel, the external-drive numbers and where a token's time goes.

### Qwen 3.6 35B-A3B

Against the Q8_0 over 4 × 4,096 tokens, all at about 4-bit size or less:

| Build | KLD |
|---|---:|
| Calibrated 4-bit, made here | 0.018 |
| GGUF UD-Q3_K_XL | 0.039 |
| GGUF Q3_K_M (bartowski) | 0.053 |
| MLX 4-bit | 0.073 |

`tools/calibrated_expert_quant.py` makes the calibrated build. The
[quality study](../studies/qwen36-4bit-quality.md) explains how and why.

### MiniCPM-V 4.7 35B-A3B

A Qwen3.5-MoE 35B-A3B in openbmb's own wrapper, converted by hand:

```bash
python3 tools/prepare_agentworld.py --model minicpmv47 --bits 4 --output <snapshot> --work <dir>
~/.stowaway/bin/StowawayRepack --input-snapshot <snapshot> --model-id minicpm-v-4.7-35b-a3b-4bit --output <install>
```

KLD is 0.110 against openbmb's Q8_0 GGUF on WikiText, and it writes 18.7–20.3
tokens a second (October 2026).

### LFM2.5 24B-A2B

LiquidAI's hybrid of short convolutions and attention, converted by hand (needs
`mlx`). Text only:

```bash
python3 tools/prepare_lfm2.py --source <LFM2.5-24B-A2B-MLX-bf16> --out <snapshot> \
  --experts-bits 4 --rest-bits 8
~/.stowaway/bin/StowawayRepack --input-snapshot <snapshot> --model-id lfm2.5-24b-a2b --output <install>
```

It writes about 12 tokens a second (October 2026). The engine also runs LFM2.5
8B-A1B.

## Three models side by side

Each from the internal SSD and measured the same
way: the server, the same 1,800-token document (cache warm) and short code
prompt, 256 tokens, two interleaved rounds with cool-downs. Loss is measured
against each model's own 8-bit reference, but not by one method (footnotes),
so compare it within a model, not across them.

| Model and setup | Memory target, expert slots | Loss on code | Writing after a 1,800-token document | Writing from a short code prompt |
|---|---|---:|---:|---:|
| Qwen4 35B-A3B UD-Q4_K_M, exact | 11.2 GB, 96 | 0.0069¹ | 14.4 tok/s | 7.1 tok/s |
| Qwen4 35B-A3B UD-Q4_K_M, Tempo 0.02 (default) | 11.2 GB, 96 | 0.0102¹ | 17.8 tok/s | 16.1 tok/s |
| Qwen4 35B-A3B UD-Q4_K_M, Tempo 0.03 | 11.2 GB, 96 | 0.0109¹ | 18.1 tok/s | 16.8 tok/s |
| Inkling 2 Mini NVFP4, Tempo 1.0 (default) | 48 slots (`I3`, KV8) | 0.0116² | 15.2 tok/s | 14.0 tok/s |
| Inkling 2 Mini NVFP4, Tempo 0.8 | 48 slots (`I3`, KV8) | 0.0111² | 14.7 tok/s | 14.1 tok/s |
| Gemma 4 26B-A4B UD-Q4_K_XL, exact | 11.2 GB, 64 | 0.029³ | 14.4 tok/s | 13.0–14.2 tok/s |
| Gemma 4 26B-A4B UD-Q4_K_XL, Tempo 0.04 (default) | 11.2 GB, 64 | 0.045³ | 15.9 tok/s | 16.0–16.1 tok/s |
| Gemma 4 26B-A4B UD-Q4_K_XL, Tempo 0.04 | 10.5 GB, 48 | 0.063³ | 13.9–14.5 tok/s | 13.0–13.9 tok/s |

¹ Against Unsloth's Q8_0 (llama.cpp's logits), 4 × 4,096 tokens of C and
Python, 25 December 2026. ² Swift Inkling 2 Mini NVFP4 against llama.cpp's
UD-Q4_K_XL reference over 4,094 code positions (`ref-code6-c4096.bin`, exact
baseline 0.0052; steady pos 64+ is 0.0114 at 1.0 and 0.0105 at 0.8), 26
December 2026; at `--ram 11` (80 slots, budget 0.8), short code reaches
17.6–18.1 tok/s.
³ Against Unsloth's Q8_0 imported here, inside a chat turn, 2 × 1,024 code
positions, 20 December 2026; noisy (± about 0.01). At 11.2 GB, Gemma pushes
0.35–0.6 GB of other apps into swap the first time it reads a 32,000-token
prompt; at 10.5 GB nothing swaps.
[All Gemma 4 measurements](../studies/gemma4.md) ·
[Inkling 2 Mini](../studies/inkling-2-mini.md)

## In the tree, not supported

Flint 40B-A2.5B and Maxwell-V1-Flash have converters and engine code, but no
regression baseline and no published measurements. Treat them as experiments. [flint.md](../studies/flint.md)
says what was never checked.

## Adding a new family

[adding-a-model.md](../contributing/adding-a-model.md) is the runbook for making a checkpoint a
fully supported model: wiring, conversion, verification and documentation.
