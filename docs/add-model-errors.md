# Adding a model: errors and how to fix them

`tools/add_model.sh` (also `stowaway add-model`) stops on any failure with one
error that has a stable code:

```
error ADD-DISK-SPACE: only 31 GB free in /Volumes/External/tinytitan/models; this build needs about 50 GB while converting
  fix:  free some space, choose another drive, or a smaller build; ...
  log:  /Volumes/External/tinytitan/add-model-staging/<name>/add-model.log
  more: docs/add-model-errors.md#add-disk-space
```

With `--progress json` the same error is a single JSON line,
`{"event":"error","code":"ADD-DISK-SPACE","message":…,"fix":…,"doc":…,"log":…,"resumable":…}`.
The code never changes. The message describes this particular failure, and the
fix line gives the usual remedy. This page has the full explanation for each
code.

**Resumable** means that running the same command again is the fix, but not
that the run picks up where it stopped. What a rerun keeps:

- A finished conversion (the snapshot in `add-model-staging/<name>/affine-*`).
  The rerun skips the download and goes straight to the install.
- A finished install. It is left alone.
- Source shards that were downloaded but not yet converted. The converter
  fetches a few ahead, and those few resume.

What it does not keep: shards that were already converted. Each one is deleted
as soon as it is converted, so that only about one shard's worth of space is
used, and a partial snapshot is cleared on rerun. **A download or conversion
that fails part way therefore starts over from the first shard.** A failure
late in a ~70 GB run costs most of the download again.

The staging folder is `add-model-staging/<name>` next to the models folder.
It is deleted only after a successful run, and only if you say yes or leave
`--keep-staging` off.

The log (`add-model.log` in that staging folder) holds the full output from
the converter and the repacker. When the fix line points to the log, the cause
is in its last 20 lines.

## Before anything is downloaded

### ADD-USAGE

**What happened:** the command line could not be understood: an unknown
option, `--bits` with a value other than `4`, `8` or `both`, or more than one
URL. In unattended mode it also means a required answer was missing: `--yes`
needs `--bits` and `--to`, and `--progress json` needs `--yes`.

**Why:** without a terminal, nobody is there to answer the questions, so the
script refuses to start rather than wait forever for an answer.

**Fix:** use the form shown in `tools/add_model.sh --help`. For an unattended
run, the minimum is
`tools/add_model.sh <url> --bits 4 --to internal --yes`.

Resumable: nothing has started.

### ADD-PREREQ

**What happened:** `curl` was not found.

**Why:** the converter downloads with `curl`. It ships with macOS at
`/usr/bin/curl`, so this almost always means `PATH` was changed. An app
started from Finder, for example, gets a very short `PATH`.

**Fix:** make sure `/usr/bin` is on `PATH`.

### ADD-BAD-URL

**What happened:** the text given is not a Hugging Face model.

**Why:** the checker accepts a model page URL (`https://huggingface.co/<org>/<name>`,
also with `hf.co` or `www.`), a `/tree/<revision>` or `/blob/…` link, or plain
`<org>/<name>`. Datasets and Spaces are refused, as are links to other sites.

**Fix:** copy the address from the model's page in a browser, or type
`<org>/<name>`.

### ADD-NETWORK

**What happened:** the repo's metadata could not be fetched: no connection, a
timeout, a server error from Hugging Face, or a reply that was not the expected
JSON.

**Why:** the check reads the repo's API record, `config.json`, the safetensors
index and the chat template before anything else, so it needs a working
connection.

**Fix:** check the connection, then run the command again. If
`https://huggingface.co` opens in a browser and the error persists, Hugging
Face may be having a problem; wait and try again.

Resumable: nothing has been downloaded yet.

### ADD-ACCESS

**What happened:** Hugging Face refused access (HTTP 401 or 403), or the repo
is gated (you must accept a licence) or private.

**Why:** the converter downloads anonymously, without a token, so a gated or
private repo cannot be installed as it is. A 401/403 also appears when the repo
**does not exist**, because Hugging Face answers a misspelled name the same way
it answers a private one.

**Fix:**
1. Check the spelling: open `https://huggingface.co/<org>/<name>` in a browser.
2. If the page asks you to accept terms, or says the repo is private, look for
   another upload of the same weights that is public and ungated. Fine-tunes
   are often mirrored by others.

### ADD-BLOCKED

**What happened:** the model's architecture is one Stowaway runs, but this
particular repo cannot be converted. The message names the first problem; the
human output and the `check` event's `reasons` list them all.

**Why:** usually one of these:

| Reason in the message | Meaning |
|---|---|
| `no tokenizer.json` / `no tokenizer_config.json` / `no config.json` | the upload is incomplete |
| `no model.safetensors.index.json` | a single-file or non-safetensors checkpoint (GGUF, MLX, `.bin`) |
| `tensors outside the namespaces the converter knows` | a layout the converter was not written for, e.g. a text-only export or a different wrapper |
| `no lm_head.weight` | the output head is tied or missing; the 35B-A3B format needs it untied |
| `no chat template` | neither `chat_template.jinja` nor a template in `tokenizer_config.json` |

**Fix:** look for the original BF16 safetensors upload of the same model. That
is usually the author's own repo, not a quantized repack such as `-GGUF`,
`-MLX`, `-4bit` or `-AWQ`. A repository that holds GGUF files never stops
here: the script notices them and takes the GGUF route instead.

### ADD-UNSUPPORTED

**What happened:** Stowaway does not run this model.

**Why:** the converter takes only a Qwen3.5-MoE checkpoint (`model_type`
`qwen3_5_moe`) at exactly Qwen 3.6 35B-A3B's size (256 experts, 8 active, 40
layers, hidden size 2048, …). A different size of the same family, such as
Qwen3.5-122B-A10B, or any other architecture (Llama, Qwen3 MoE, dense Qwen 3.5
fine-tunes) is not implemented. When the size is the problem, the message lists
the fields that differ.

A GGUF stops here when its architecture (`general.architecture` in the file)
is not `qwen35moe` (the Qwen 3.5/3.6 35B-A3B family, Ornith included),
`inkling2_loop` (Inkling 2 Mini), `gemma4` (Gemma 4 26B-A4B) or `qwen4exp`
(Qwen4 35B-A3B). Qwen's own Qwen4 checkpoint (`qwen4_moe`) stops here too:
Qwen4 installs from a GGUF such as `unsloth/Qwen4-35B-A3B-GGUF`.

**Fix:** none from this script. Choose a model in the 35B-A3B family, or a
GGUF of one of the four GGUF architectures. The README's *Models* section lists
the ones installed by other means, such as Qwen3.8-Flash-Next, MiniCPM-V 4.7
and LFM2.5.

### ADD-CHECK-FAILED

**What happened:** the compatibility checker ended without giving an answer.

**Why:** an unexpected crash in `tools/model_check.py`, often an unusual
API reply from Hugging Face. This is a bug, either in the checker or in what it
assumed about the repo.

**Fix:** run `python3 tools/model_check.py <url>` to see its full output, and
report it with that output.

### ADD-BAD-NAME

**What happened:** the name for the install is not allowed.

**Why:** the name becomes a folder (`<name>_4Bit`) and the model id clients use
(`<name>_4-Bit`), so it must be lowercase letters, digits, dots and dashes,
starting with a letter or digit. A GGUF install's folder is the name itself,
and underscores are allowed there too (`inkling-2-mini-ud-q4_k_xl`).

**Fix:** pick a name such as `my-tune-35b-a3b`, or leave `--name` off to use
the one the checker suggests. A name a shipped model already uses, such as
`ornith-1.5-35b-a3b`, is allowed on purpose: that install then picks up the
shipped model's measured profile.

### ADD-LOCATION

**What happened:** `--to` named a location that does not exist, or the drive
for a known location is not connected.

**Why:** a value for `--to` without a leading `/` or `~` is a location label
from `TINYTITAN_MODEL_LOCATIONS` (for example `internal`, `t7`). A relative
path such as `models/x` is read as a label too, so it ends up here.

**Fix:** `tools/add_model.sh --list-locations` shows the labels that are
available right now. Connect the drive, use one of those labels, or give a full
path.

### ADD-GGUF-FILE

**What happened:** the GGUF file asked for cannot be installed: it is not in
the repository, it is in a format Stowaway does not read, or the repository
has no GGUF model files at all.

**Why:** the GGUF route reads the routed experts' own blocks, in the formats
Q2_0, Q3_K to Q6_K, Q8_0, Q4_0/Q4_1/Q5_0/Q5_1, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S,
IQ4_NL/XS and NVFP4. The TQ files, MXFP4 and the 16-bit BF16/F16 files are not
read. The file list marks those before anything is downloaded,
and the chosen file's header is read (a few MB) to confirm its experts. A
split set (`-00001-of-00003.gguf`) is named by its first part. A repository
that holds only an `mmproj` file has a vision projector, not a model.

**Fix:** `tools/add_model.sh <repo> --check-only` lists the files with their
sizes and marks the ones that cannot be read; choose a Q2-Q8 one.

### ADD-GGUF-BASE

**What happened:** the script could not find the original model the GGUF was
made from, or that repository is missing its tokenizer or config.

**Why:** a GGUF carries its own tokenizer, but Stowaway takes the tokenizer,
chat template and `config.json` from the original model's repository so that
they match the safetensors installs byte for byte. The original is read from
the file (`general.base_model`), else from the GGUF repository's model card.

**Fix:** pass `--gguf-base <org>/<name>`, the original (non-GGUF) model's
repository, for example `--gguf-base Qwen/Qwen3.6-35B-A3B`. A gated original
needs `HF_TOKEN` set.

## Choosing the destination

### ADD-FOLDER

**What happened:** the models folder or its staging folder could not be used:
the path is not absolute, the nearest existing parent folder is not writable,
or creating the folder failed.

**Why:** a drive that is read-only (an NTFS volume, a disk image mounted
read-only), a folder owned by another user, or a drive unplugged in the middle
of the run.

**Fix:** choose a folder you own on a connected, writable drive. `ls -ld <the
parent>` shows who owns it.

### ADD-DISK-SPACE

**What happened:** the destination drive has less free space than the build
needs at its peak.

**Why:** near the end of a run, the downloading source shards, the converted
snapshot and the finished install all exist at the same time. The peaks are
about 50 GB for 4-bit, 84 GB for 8-bit and 125 GB for both. The installs alone
are about 20 and 37 GB.

**Fix:** free some space, choose another drive, or build 4-bit only. When
**resuming** a run whose staging folder is already on that drive, the free
space looks smaller than it really is, because some of what the run needs is
already there. Add `--allow-low-space` in that case. Interactively, the
question "Continue anyway?" does the same thing.

## Setting up the tools

### ADD-PYTHON

**What happened:** no Python 3.10 or newer was found for the converter.

**Why:** the converter needs Python 3.10+ with `numpy`, `safetensors` and
`ml_dtypes`. The stock `/usr/bin/python3` on macOS is 3.9. The checker runs on
3.9, but the converter does not. The script uses an interpreter that already
has the packages, or its own virtualenv at `~/.tinytitan/converter-venv`, or it
creates that virtualenv from any Python 3.10+.

**Fix:** `brew install python`, then run the command again. To use an
interpreter that already has the packages, set `TINYTITAN_PYTHON` to its path.

### ADD-VENV

**What happened:** creating `~/.tinytitan/converter-venv`, or installing
`numpy`, `safetensors` and `ml_dtypes` into it, failed.

**Why:** usually no connection to PyPI, or a half-made virtualenv left behind
by an earlier run that was interrupted.

**Fix:** check the connection. If it keeps failing, delete
`~/.tinytitan/converter-venv` and run the command again. The log shows pip's
own error.

### ADD-BUILD

**What happened:** `TinyTitanRepack` was not built, and building it failed or
`swift` is missing.

**Why:** the repacker writes the install. The script builds it from the
checkout when `TINYTITAN_BIN_DIR` (by default `.build/release`) has no
repacker in it.

**Fix:** install Apple's command-line tools (`xcode-select --install`) if
`swift` is missing. Otherwise run `swift build -c release` in the checkout to
see the compiler error. Running `tools/install_optimized.sh` once also puts a
built repacker in `~/.tinytitan/bin`. Point `TINYTITAN_BIN_DIR` there.

## During the run

### ADD-CONVERT

**What happened:** the download or the conversion stopped with an error.

**Why:** mostly the network: a chunk failed every retry (the converter tries
each chunk several times with backoff before giving up), or the connection
dropped. Less often a disk filled up, or a shard was not what its index said.

**Fix:** read the last lines of the log, which name the shard and the
reason, then run the same command again. The conversion starts over from the
first shard: shards already converted were deleted, so they are downloaded
again. Only the few fetched ahead are kept (see *Resumable* above). On an
unreliable connection, run it when the connection is steady. The
`caffeinate` the script starts already keeps the Mac awake.

Resumable: yes, from the first shard.

### ADD-CHECKSUM

**What happened:** (GGUF route) a downloaded part has the right size but not the
SHA-256 Hugging Face lists for it. The part has been deleted.

**Why:** the download was damaged, or a partial file left by an older run came
from an earlier upload of the same file.

**Fix:** run the same command again. Parts that passed are kept, and the deleted
one is downloaded from the start. If the message says the file could not be
read, check that the drive is connected first.

Resumable.

### ADD-INSTALL

**What happened:** `TinyTitanRepack` could not turn the converted snapshot
(or, on the GGUF route, the downloaded GGUF) into an install.

**Why:** the drive filled up while writing, the snapshot is incomplete, or the
repacker's cross-check found the converted weights inconsistent.

**Fix:** read the last lines of the log. The converted snapshot is kept, so
a rerun retries only the install, without downloading again. If the log says
the snapshot itself is inconsistent, delete `add-model-staging/<name>` and run
again. That downloads everything again, because the source shards were
deleted as they were converted. On the GGUF route the download is kept too,
and a rerun checks each part's size and checksum and goes straight to the install.

### ADD-VERIFY

**What happened:** the install was written, but issuing its receipt
(`verified-install.json`) failed.

**Why:** a file in the install does not match its manifest, often because a
drive was unplugged or ran out of space during the last writes.

**Fix:** run `TinyTitanRepack --verify-install --input-gturbo <install folder>`
to see which file is wrong. If one is, delete the install folder and run the
command again. The snapshot is still in staging, so nothing is downloaded
again.

### ADD-CANCELLED

**What happened:** the run was stopped from outside: Ctrl-C, a `kill`, or
Cancel in an app.

**Fix:** run the same command again whenever you like. If the stop came
during the download, the conversion starts over from the first shard. If it
came after the snapshot was finished, only the install is redone.

Resumable: yes, with the limits under *Resumable* above.

## The JSON events

`--progress json` writes exactly one JSON object per line on stdout, and
nothing else. Every object has an `"event"` field:

| Event | Fields | When |
|---|---|---|
| `message` | `text` | progress text that would otherwise go to the terminal |
| `location` | `label`, `path`, `free_gb`, `start`, `named` | `--list-locations`, one per drive (`named: false` is a volume that would get a new folder; pass its `path` to `--to`) |
| `check` | `verdict`, `repo`, `revision`, `model_id`, `download_gb`, `template`, `reasons[]`, `notes[]` | after the compatibility check |
| `check` (GGUF) | `verdict`, `route` (`gguf`), `repo`, `revision`, `architecture`, `base`, `base_note`, `checked_file` and `experts` (with `--gguf-file`), `files[]` (`file`, `quant`, `size_gb`, `parts`, `supported`, `reason`, `installed`, `name`, `need_gb`) | after listing a GGUF repository and reading a header |
| `plan` | `name`, `repo`, `revision`, `bits[]`, `models_dir`, `staging`, `need_gb`, `free_gb`, `download_gb`, `create_venv`, `build_repack` | before anything is written |
| `plan` (GGUF) | `route` (`gguf`), `name`, `repo`, `revision`, `file`, `base`, `experts`, `models_dir`, `staging`, `need_gb`, `free_gb`, `download_gb`, `parts`, `build_repack`, `already_installed` | before anything is written |
| `dry_run` | `commands[]` | `--dry-run`, last event |
| `phase` | `phase` (`venv`, `build`, `download`, `install`, `cleanup`), `state` (`start`, `done`, `skip`), `bits` for `install` | each step |
| `shard` | `done`, `total`, `name` | each source shard the converter finishes |
| `download` | `file`, `done_bytes`, `total_bytes`, `part`, `parts` | GGUF route: every two seconds while a file downloads, and once when it is complete |
| `log` | `line` | each line of converter or repacker output (also in the log file) |
| `done` | `name`, `installs[]` (`bits`, `path`, `serve_as`), `start` | success, last event (on the GGUF route `bits` is the width the server reports, or `null`) |
| `error` | `code`, `message`, `fix`, `doc`, `log`, `resumable` | failure, last event |

The exit status is 0 after `done` (and after `--check-only` and `--dry-run`
that succeed), and 1 after `error`.
