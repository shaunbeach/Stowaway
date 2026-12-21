# Flint 40B-A2.5B

**Status: in the tree since November 2026, not supported.** The engine, the
importer and a converter have code for Flint. No quality or speed measurement
exists, and there is no regression baseline. Treat it as an experiment.
[Supported models](../guides/models.md) lists what is tested.

## The model

`RecursiveSI/flint` on Hugging Face (`model_type: "flint"`): about 39.8 billion
parameters, about 2.5 billion used per token. The checkpoint is about 79.6 GB of
BF16.

| Part | Flint |
|---|---|
| Layers | 49: 2 dense (width 6144), then 47 mixture-of-experts |
| Experts | 256 per layer, 6 used per token, sigmoid router, width 512 |
| Shared expert | width 1024, no gate, on every mixture-of-experts layer |
| Hidden size, vocabulary | 2048; 150,144, with a separate output head |
| Attention | 32 query heads, 4 K/V heads, head size 128, no output gate, V not normalized |
| Sliding-window layers | 35, window 513, rotary positions |
| Full-attention layers | 14 (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48), no positional encoding |
| Attention sink | one learned value per query head (`self_attn.softmax_offset`), added to the softmax denominator only |
| Tool calls | `<tool_call>name<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>` |

Estimates, not measurements, for a 4-bit build:

- 1.1 to 1.3 GB of non-expert weights in memory.
- About 20.4 GB of experts on disk.
- 28 KiB of K/V per token of conversation.
- 282 expert evaluations per token against 320 for Qwen 3.6 35B-A3B.

## What the code does

| Piece | Where |
|---|---|
| Geometry, tensor names | `ArchConfig.flint_40B_A2_5B` in `ModelTypes.swift`; `FlintFamily.swift` |
| Attention sink | `attention_decode_combine` (decode); the tiled and `flash_sgmm` prefill kernels |
| Two feed-forward widths | `denseIntermediateSize` in the manifest and `ArchConfig` |
| Chat format and tool calls | the `flint` dialect in `Tokenizer.swift`; `FlintToolCallParser.swift` |
| Import | `loadFlint` in `ArchInfo.swift`, which refuses a config that differs from the table above |
| Conversion | `tools/prepare_flint.py`, 4-bit or 8-bit affine; the router, norms and sink stay BF16 |
| Settings | one 4-bit row in `ModelProfile.swift`, not tuned on the model |

To try it:

```bash
python3 tools/prepare_flint.py --source <checkpoint> --output <snapshot> --bits 4
~/.tinytitan/bin/TinyTitanRepack --input-snapshot <snapshot> \
  --model-id flint-40b-a2.5b --output <install>
```

The converter needs `torch` and `safetensors`. The catalogue installer
(`tools/install_models.sh`) does not offer Flint.

## What was never validated

- **The model's output.** No record shows a full Flint install compared with a
  reference implementation.
- **The attention sink.** No test checks the sink in the decode or prefill
  kernels against a CPU reference.
- **Layers without positional encoding.** No test covers a rotation of 0 pairs.
- **The tokenizer.** The Flint tokenizer tests check neither its stop tokens nor
  its developer role.
- **Speed and memory** on any machine.
- **A baseline.** `tools/golden-baseline.sh` has no Flint target.

What is checked: the tool-call parser, the choice of its settings row, and the
chat-template text, which matches transformers
([Parity checks](../contributing/parity.md)).

To support Flint, start with a KL-divergence run against a reference, then the
two missing kernel tests, then a baseline.

The full dated notebook, with every intermediate measurement, is in git: `git show pre-cleanup-2026-12-21:docs/plan-flint.md`.
