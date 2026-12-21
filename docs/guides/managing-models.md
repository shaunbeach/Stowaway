# Managing models across drives

A 35B model takes 20–35 GB installed. On a small internal drive, keep the models
you use most there and the rest on an external one. `tools/model_manager.sh`
moves them safely and keeps a history.

## Setup

Name the folders once, for example in `~/.zshrc`:

```bash
export TINYTITAN_MODEL_LOCATIONS="internal=$HOME/.tinytitan/models;external=/Volumes/External/tinytitan/models"
```

Without it, the tool looks in `TINYTITAN_MODELS_DIR` (or the checkout's own
`models/` folder) and in `tinytitan/models` on each mounted volume.
`stowaway add-model` offers the same locations.

## Commands

```bash
tools/model_manager.sh                      # list every model on every drive, then a menu
tools/model_manager.sh move gemma-4         # to the other drive
tools/model_manager.sh swap ornith qwen3.6  # exchange two; it works out which goes first
tools/model_manager.sh delete <model>       # asks you to type the folder name
tools/model_manager.sh verify <model>       # re-issue a receipt after moving a folder by hand
tools/model_manager.sh clean                # remove leftovers of interrupted runs
tools/model_manager.sh log                  # what the tools did, newest last
tools/model_manager.sh check                # find changes made outside the tools
```

Each install has a receipt bound to its folder, so a model moved by hand refuses
to load with `model directory mismatch`. Nothing is damaged; `verify` re-checks
the files and issues a new receipt.

`move` copies the model, checks every file at the new place, issues the receipt
there, and only then deletes the original. An interrupted move leaves the
original untouched.

The server reads one models folder at a time. To serve the external one:

```bash
TINYTITAN_MODELS_DIR=/Volumes/External/tinytitan/models stowaway
```

## Keeping Qwen4's n-gram table on another drive

About half of a Qwen4 or Qwen3.8-Flash-Next install is one file, the n-gram
table. It needs very little bandwidth (about 4 KB a token), so it can sit on an
external drive while the experts stay on the internal SSD. In the install folder,
replace `ngram_table.bin` with a one-line `ngram_table.location` naming the
table's absolute path:

```bash
mv <install>/ngram_table.bin <external drive>/tables/<model>.ngram_table.bin
echo <external drive>/tables/<model>.ngram_table.bin > <install>/ngram_table.location
tools/model_manager.sh verify <model>
```

The path must be absolute, without `..`, and name a regular file; symbolic links
are refused. `verify` checks the table like the install's own files. If the drive
is not connected, the model does not load and the message names the path. `move`
moves only the install folder: the table stays where the file points, and the
sizes listed leave it out.

## The model history

Every add, move, swap, delete, verify and clean is appended to
`~/.tinytitan/model-log.jsonl` (`TINYTITAN_MODEL_LOG` moves it), one JSON object a
line: when, what, from where to where, and each install's manifest SHA-256, which
tells apart two installs that share a model ID. A long operation writes a start
and an end line, so one that was cut off shows as a start with no end. The file
is on the startup disk, so it is readable when an external drive is not
connected.

```bash
tools/model_manager.sh log [--last N] [--all]   # the history as a table
tools/model_manager.sh log note "<text>"        # record something done by hand
tools/model_manager.sh check                    # compare the drives with the history
```

Changes made outside the tools, such as a folder deleted in Finder, are not
recorded as they happen. `check` compares the connected drives with the history
and records each difference (`missing`, `new` or `changed`) with the date it was
found. The first `check` records what is installed as the starting point.
