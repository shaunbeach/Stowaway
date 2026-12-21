# Qwen3.8-Flash-Next 125B-A6B: design and port

**Status: supported, text only.** The port was made in TinyTitan, Stowaway's parent
project, in August and September 2026. All speeds here were measured there, on a
24 GB M3. The 4-bit build answers correctly and has a regression baseline
(`qwen38-4`). Decode is slow, because expert reads from the SSD limit it.

Qwen presents this architecture (`qwen4_exp`) as the preview of Qwen4, and
[Qwen4 35B-A3B](qwen4.md) runs on the same code. Later work on the shared kernels is
recorded there.

## Architecture

The geometry was read from the official `config.json` and the `transformers`
`qwen4_exp` source, then confirmed against a real checkpoint's tensors.

| | Qwen3.5-MoE | Qwen3.8-Flash-Next |
|---|---|---|
| Layers | 40, (3 linear + 1 full attention) x 10 | 48, (3 linear + 1 sparse attention) x 12 |
| Hidden size | 2048 | 2560 |
| Experts a layer | 256, top 8, width 512 | 512, top 10, width 640 |
| Router | softmax, top-k | the same, with the top-k weights normalized |
| Attention | 16 query / 2 K/V heads of 256 | 24 query / 2 K/V heads of 256 |
| Linear attention (GDN) | 16 key / 32 value heads of 128, conv 4 | 16 key / 48 value heads of 128, conv 4 |
| Rotary positions | first 64 dimensions, θ 1e7 | the same |
| Vocabulary | 248,320 | the same |
| Shared expert | 1, sigmoid gate | the same, width 640 |

The native context is 262,144 tokens. The checkpoint also has a vision tower and an
MTP draft head. The vision tower is never installed.

Four parts were new to the engine.

### 1. Hyper-connections ("Gated Residual")

The residual is four streams of 2,560 values (10,240) through the whole stack. Each
attention and MLP block reads and writes it through gates:

```
normed  = grouped_rmsnorm(streams)                    # one weight per stream value
mix     = sigmoid(W_up @ silu(W_down @ normed / 4))   # 10240 -> 320 -> 10240
input   = mean_over_streams(mix * normed)             # 2560, feeds the block
inject  = 2 * sigmoid(W_inj @ normed / 4)             # 4 weights
streams = streams + block_output ⊗ inject
```

- **There are no layer norms and no final norm.** The norm inside each gate replaces
  them. A last mixer (no write gate) collapses the streams before the output head.
- **The write gate is `2 * sigmoid`.** A plain sigmoid would look plausible and be
  wrong.

### 2. Sparse attention and its indexer

Each full-attention layer picks which keys a query may see:

- Keys are grouped in blocks of 4. A block's key is the mean of its raw keys, then
  normed and rotated at the block's own position.
- A block scores Σ relu(q·k) / √128 over 4 indexer heads. The top 512 blocks are
  kept, plus the incomplete last block.
- **Up to 2,051 visible keys everything is kept**, so dense attention is exact. Past
  that the indexer is required. `QSAExactness` holds this limit.

The indexer keeps two caches a layer: raw keys, and pooled block keys.

### 3. N-gram embeddings (PLE)

One block, before the second layer, adds a hashed lookup. Each token reads 16 rows of
160 values from a table of 320,001,446 rows. The rows depend only on token IDs, so
they are read ahead of need. The table (`ngram_table.bin`) stays on disk at fp16:
102.4 GB. The hash is exact integer math over the last tokens, and an end-of-text
token cuts the context.

The block, as the reference computes it:

```
emb        = table[rows]                                 # [T,16,160] -> [T,2560]
key, value = key_proj(emb), value_proj(emb)              # [T,10240], [T,2560]
s          = sum(norm_key(key) * norm_query(hidden)) / sqrt(2560)   # per stream
gate       = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
gated      = value (on every stream) * gate              # [T,4,2560]
conv[t,c]  = sum over k of w[c,k] * norm_conv(gated)[t - (K-1-k)*3, c]   # K = 4
result     = hidden + gated + silu(conv)                 # state: the last 9 rows
```

Two details are easy to miss: the result adds **both** `gated` and the convolution,
and the square root has a floor of 1e-6.

### 4. Top-10 routing

Expert buffers hold up to 16 experts for every family (`kMaxStreamedExperts`), because
Metal array sizes are fixed when a kernel compiles. Router select and the phase-2
reduce have **variants for top-k other than 8** (`_kn`). They run only when k is not
8, so the top-8 models keep their exact output.

## The build

| Route | What it does |
|---|---|
| `tools/prepare_qwen38.py` (the catalogue's route) | converts Qwen's BF16 release, a download of ~360 GB, at 4 or 8 bits |
| `TinyTitanRepack --model qwen38flash` | streams a ready 4-bit MLX build, `RockTalk/Qwen3.8-Flash-Next-MLX-4bit` at `478474da92599ad0cf9f8bd447e658b29cb8480a` |

Sizes of the MLX build:

| Part | Size |
|---|---|
| Weights | 71.4 GB |
| N-gram table, fp16 | 102.4 GB |
| MTP draft head | 1.5 GB |
| Total | 175.3 GB |

It is affine 4-bit in groups of 64, with 8-bit embedding, output head, router and
shared-expert gate.

**The MLX build's rounding was checked** (2026-08-28), because its author was
unknown. `benchmark/quality/tinytitan_quant_fidelity.py` fetches the same tensors from
both repositories. On the five 4-bit tensors checked, the error was 1.02x the lowest
that 4-bit rounding allows. That covers the weights, not the model's behaviour.

## Getting it to answer: six defects

The model ran before it answered. Five of the six defects raised no error and
produced fluent nonsense. They were found by comparing each stage with a reference.

| Defect | Why it was hard to see |
|---|---|
| Attention scratch sized for 16 query heads, not 24 | the only one that failed loudly |
| The linear-attention output gate used silu; this family uses sigmoid | both are smooth |
| The n-gram convolution applied silu twice and read BF16 weights as fp16 | wrong values looked like plausible small numbers |
| 8 of 10 experts computed, because a specialized kernel fixed k at 8 | the missing part was about 1% of the MLP output, like quantization noise |
| The 8-bit output head was read as 4-bit | every one of the 48 layers beneath was exact |
| RMSNorm weights stored as an offset from one, used as the gain (148 tensors) | the weights matched the checkpoint exactly; their meaning was wrong |

The sixth hit only the build converted from Qwen's BF16 release (found 2026-09-01).
`Qwen3_5RMSNorm` computes `normalized * (1.0 + weight)`, so the converter must add the
one. MLX's converter does, and `prepare_qwen38.py` now does. Two kinds of tensor must
**not** get it: `linear_attn.norm`, which uses its weight directly, and `ple.conv1d`,
which is a convolution.

This also explains an earlier parity gap in that build, first blamed on the
quantizer.

**Two lessons for the next port:**

- Two artifacts that each match a third can still differ from each other. Compare
  them directly.
- A convention is invisible to any check that reads the value the same way on both
  sides. A reference copied by hand can carry the same mistake.

## How it is checked

The harness reads the installed weights, so rounding is the same on both sides and any
difference is in the computation:

- `tools/qwen38_reference.py`: the model in numpy, one token at a time, with all four
  states.
- `tools/qwen38_parity.py`, `qwen38_full_forward.py` and `qwen38_sequence_parity.py`:
  compare it with a run's dumps.
- `TINYTITAN_ACT_DUMP=<dir>` writes the dumps. `TINYTITAN_ACT_DUMP_POSITIONS` sets how
  many positions.
- `TINYTITAN_SEQUENTIAL_HC_PREFILL=1` reads the prompt one token at a time. The dumps
  need it to cover a prompt's positions.
- `TINYTITAN_QSA_BUDGET` lowers the indexer's limit, so the sparse path can be checked
  on short prompts.

Start at position 0. Every carried state is empty there, so a difference belongs to
one layer.

**Results.** At position 0 every layer and the final output match to cosine 1.00000.
Later positions drift to about 0.99 by position five. Each block on its own still
matches at 1.00000, so the drift is fp16 precision and not a bug. The top token follows
the reference on the tokens checked.

**The indexer,** with the limit lowered to 67 keys: layer 3's attention output matches
to cosine 0.99997 or better over 80 positions. Batched and one-token prefill select the
same keys at the first full-attention layer. Compare only that layer: at a harsh limit
tiny differences move a block across the cut, and later layers diverge.

## Speed

7,550 prompt tokens, 256 new, greedy, two interleaved runs a point, 24 GB M3
(2026-09-18):

| Expert slots | Cache | Hit rate | Decode | Read a token |
|---|---|---|---|---|
| 64 | 7.92 GiB | 67.7% | 3.44 tok/s | 408.0 MiB |
| 96 (the default then) | 11.88 GiB | 76.5% | 3.66 tok/s | 296.7 MiB |
| 128 | 15.84 GiB | 82.6% | 1.21 tok/s | 220.0 MiB |

At 128 slots the cache no longer fits beside the weights in 24 GB. The hit rate is
still rising there, because each token needs 10 of 512 experts in 48 layers. Qwen 3.6
reaches 93.6%.

**Reading prompts.** The first version read one token at a time. Batching gave the same
bytes and was roughly 7x faster. Chunk size matters most: a 1,761-token prompt took
129.9 s in chunks of 128 and 75.2 s in chunks of 2,048.

## Reasoning and sampling

The chat template defines `reasoning_effort` as low, medium or xhigh (the default)
while thinking is on. Low and xhigh add a sentence to the system block, and medium adds
nothing. Sampling defaults follow the thinking mode: temperature 1.0, top-p 0.95 and
top-k 20 with thinking, and 0.7, 0.80, 20 and presence penalty 1.5 without.

## MTP: measured, and closed

The checkpoint's draft head installs with `TinyTitanRepack --model qwen38flash-mtp` and
runs with `TinyTitanServer --mtp-model`. It is off unless asked for, and should stay off:
**about 3x slower** (2026-09-01, 128 tokens, warm).

| | Wall time | About |
|---|---|---|
| MTP on | 65.6 / 67.8 s | 2.0 tok/s |
| MTP off | 23.2 / 22.5 s | 6.4 tok/s |

Guessing is not the problem: 71.3% of drafts were accepted (62 of 87), or 1.72 tokens a
pass. But checking two tokens reads 1.65x the expert weights of one, before any other
cost, and doubling is the most it could ever gain. Adjacent tokens share only 3.49 of
their 10 experts.

- **How the draft head combines its inputs is inferred, not verified.** `transformers`
  drops the `mtp.*` tensors. A wrong guess costs speed, not correctness.
- **MTP can change the text here.** Checking runs through the batched prefill, which sums
  in another order, so near-ties can go the other way. Both answers are valid greedy
  output.
- `TINYTITAN_MTP_TRACE=1` prints each step's draft and result.

## Tried and dropped

| What | Result | Why |
|---|---|---|
| Group-32 kernels for `Vontra/Qwen3.8-Flash-Next-MLX-4bit` | not built | the build that was used has groups of 64, the format the engine already reads |
| Waiting for an mlx-community build | dropped 2026-08-28 | none had been released, and the RockTalk build answered the open questions |
| Quantizing the n-gram table | not done | it would lose precision in a part whose effect on quality was never measured |
| Refusing contexts past 2,051 keys | replaced | the indexer now runs in both prefill and decode |
| 128 expert slots on 24 GB | 1.21 tok/s | the cache no longer fits |

## Open

- **Long contexts were never compared with a reference** at full length. The sparse path
  was checked only with the limit lowered, because the reference could not hold this
  model.
- **A fix since then was not rechecked on this model.** The indexer now rotates 64 of its
  128 dimensions ([Qwen4](qwen4.md#the-indexers-rope)).
- **Speed on a 16 GB Mac** is not recorded here.
- **The converter's own MTP route** (`tools/prepare_qwen38_mtp.py`) had never produced a
  build when these notes were written.

The full dated notebook, with every intermediate measurement, is in git: `git show pre-cleanup-2026-12-21:docs/qwen38-flash-next-port.md`.
