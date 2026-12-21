# Qwen4-Exp readiness

**Superseded.** Written before Qwen4's release; the model has since been installed
and measured ([qwen4.md](studies/qwen4.md)). Kept as a record of the preparation.

Preparing for a Qwen4 built on Qwen3.8-Flash-Next's architecture
(`model_type: qwen4_exp`: hyper-connections, the QSA sparse indexer, the PLE
n-gram block, gated DeltaNet). No such checkpoint is public yet. The leaked
Qwen4-35B-A3B (from a withdrawn SGLang PR, unverified) is hidden 2048,
40 layers, 16 query / 2 KV heads of 256, 256 experts top-8 at 512, a 512-wide
shared expert, the same indexer (4 × 128, ratio 4, budget 2048) and PLE block
(one layer, n-gram 3, 8 heads per n-gram), 1M context. Its n-gram table would
be roughly 35 GB in fp16.

Nothing here makes it supported: that takes the real files, a golden capture
and a quality check. It removes what would have stopped a different size of the
architecture from loading.

## What is in place

- **Geometry comes from the manifest.** The repacker writes the whole
  architecture into `manifest.json`; `ArchConfig.qwen4Exp(manifest:)` reads it
  back, and `validateQwen4ExpSupport` refuses, by name, a geometry the kernels
  cannot run (width not a multiple of 64, more than 512 experts or top-16, more
  than 8 hyper-connection streams, an indexer budget not a multiple of its
  ratio, …). Before this, the runtime chose a preset by expert count, so a
  256-expert Qwen4 would have been loaded as the 65B pruned Flash and refused.
  Flash-Next's own manifest reads back exactly as its preset; manifests from
  before these fields were written still use the presets.
- **Converter.** `tools/prepare_qwen38.py` takes the indexer's query width
  from `indexer_n_heads × indexer_head_dim` instead of a constant. An audit of
  the runtime and kernels for Flash-Next's numbers (2560, 48 layers, 512
  experts, top-10, 24 heads, 48 V heads, 320 rank, 160-wide n-gram rows) found
  no other fixed value on the load or decode path.
- **End-to-end synthetic test** (`Qwen4ExpEndToEndTests`). A random-weight
  `qwen4_exp` checkpoint in the converter's output form, at the leak's ratios
  and at Flash-Next's ratios with a width of 320, each with the indexer's
  selection live: repack, verify, resolve, load, 40 decode steps and a
  chunked prefill, with finite logits and prefill agreeing with decode. It
  finds shape assumptions; with no reference it cannot find wrong math.
- **Golden baseline for Flash-Next** (`qwen38-4`, on the external drive): the guard that
  the above changed nothing for the model that exists. Its `longdoc` file is
  empty on purpose: on that raw (non-chat) prompt Flash-Next ends its turn
  after one token, which the rerun with the installed build reproduced
  (9,212-token prefill, then end of turn). It still pins that first token.

## Keeping the n-gram table on another drive

The table is most of such an install's bytes and the part that needs no
bandwidth (about 4 KB a token, off the critical path), so it can sit on an
external drive while the experts stay on the internal SSD. In the install
directory, replace `ngram_table.bin` with a one-line `ngram_table.location`
naming the table's absolute path:

```bash
mv  <install>/ngram_table.bin <external drive>/tables/<model>.ngram_table.bin
echo <external drive>/tables/<model>.ngram_table.bin > <install>/ngram_table.location
TinyTitanRepack --verify-install --input-gturbo <install>
```

The named file must be a regular file at an absolute path without `..`.
Symbolic links are refused here as everywhere else in an install.
`--verify-install` hashes the table against the manifest's digest just like
the install's own files. If the drive is not connected, loading fails with a
message naming the path. `tools/model_manager.sh move` moves the install
directory only. The table stays where the sidecar points, and the sizes it
lists leave the table out.

## On release day

1. Convert with `tools/prepare_qwen38.py` (check the config for fields this
   code has not seen: rope theta, the n-gram vocabulary base, hyper-connection
   settings and DeltaNet head counts were not in the leak).
2. Install and verify; the manifest geometry must load without a preset.
3. Compare against the Python reference (`tools/qwen38_reference.py`) for a
   few tokens, then capture its golden baseline and measure KLD against a
   higher-precision reference before calling it supported.
4. Tune: the family's decode settings (12 GiB expert budget, prefetch depth 1)
   were measured for the 125B and are not right for a 35B-A3B on 16 GB.
5. Optional: a GGUF route for `qwen4exp` (n-gram rows in GGUF quant formats),
   only if GGUFs are what gets published.
