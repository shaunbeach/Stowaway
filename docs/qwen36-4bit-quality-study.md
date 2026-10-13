# Qwen 3.6 35B-A3B at 4 bits: how lossy was it, and can we do better?

A lab notebook for the study run on 12–13 October 2026 on a 16 GB MacBook
Air M4. It records what we started with, every source we pulled
from, what we measured, what we threw away, and how the final model was built,
in enough detail for someone else to check or redo it.

Raw logs for every number below are in
[`benchmark/results/qwen36-kld-2026-10/`](../benchmark/results/qwen36-kld-2026-10/).

---

## Plain-language summary

**The question.** Stowaway runs a large AI model (Qwen 3.6, 35 billion
parameters) on a laptop by storing it in a compressed "4-bit" form. Compression
always loses something. We wanted to know how much our copy had lost, and
whether a better-compressed copy of the same size exists.

**How we measured it.** We gave the compressed model and a near-original
reference copy the same 8,160 words of Wikipedia text, and at every word
compared how each one rated every possible next word. The score we used (KL
divergence) is zero when the two agree perfectly and grows the more the
compressed model's opinions drift. We also counted how often both picked the
same top word.

**What we found.**

- The model we had been running was **badly compressed**: its first choice for
  the next word disagreed with the reference about **1 time in 8**. On the
  public comparison chart Unsloth published, it behaved like a much smaller,
  3-bit file.
- The problem was not Stowaway itself. Stowaway runs a high-quality copy almost
  perfectly. The loss came from **how the file had been compressed**.
- A free, better-compressed version from Unsloth was **3× more accurate** at
  nearly the same size. It keeps the delicate parts of the model at higher
  precision and compresses only the bulk.
- We then improved on Unsloth's version ourselves. We **re-compressed the bulk
  using knowledge of which numbers matter most**, using a published "importance
  map", and cut the remaining error by another **17%**.
- The result, now installed as the Qwen 3.6 model, is **4× more faithful** than
  what we started with: the top-word disagreement went from 1 in 8 to about
  1 in 18. It is the same size and format, so it should run at the same speed
  (not yet measured).

**What it means in practice.** Casual chat would feel similar. The gain shows
in exacting work (code, arithmetic, precise facts, tool calls), where one wrong
word early on sends everything after it down a different path. The rare
confident mistakes are the ones that went down the most (the worst case fell
from 4.4 to 1.4).

---

## 1. Where we started

| | |
|---|---|
| Machine | MacBook Air M4 (`Mac16,12`), 16 GB, 8-core GPU, fanless; macOS 26.7.1 (25G241) |
| Engine | Stowaway at commit `17d70fd` (plus the uncommitted scoring mode described in §4) |
| Installed model | `~/.tinytitan/models/qwen3.6_35B_A3B_4Bit`, model ID `qwen3.6-35b-a3b-4bit` |
| Its source | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) at revision `38740b847e4cb78f352aba30aa41c76e08e6eb46` (the installer's pinned revision) |
| Its layout | Everything 4-bit affine, groups of 64, BF16 scale and bias, **except** the 80 router gates (`mlp.gate`, `mlp.shared_expert_gate`) at 8-bit. Output head and embeddings 4-bit. 19.55 GB on disk; resident (non-expert) weights 1.39 GB. |

The prompt for the study was Unsloth's chart *"Qwen3.6-35B-A3B KLD GGUF
Benchmarks"* (mean KLD against BF16 vs. disk size, for GGUF quants from
Unsloth, Bartowski, AesSedai, DevQuasar, lmstudio-community and Noctrex). Where
this document gives chart values, they are **read off that image by eye** and
are approximate. Unsloth does not publish the text, context length or token
count behind it.

## 2. Sources we pulled

Everything below was downloaded with `hf download` (huggingface_hub 0.36.2)
into a working folder on an external USB drive (called `$WORK` below) unless
noted. Revisions are the commit each
download resolved to.

| What | Repository / URL | Revision | Size | Used for |
|---|---|---|---|---|
| Q8_0 GGUF | [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) `Qwen3.6-35B-A3B-Q8_0.gguf` | `a483e9e6cbd5…` | 36.90 GB | **The reference** for every KLD number |
| UD-Q4_K_XL GGUF | same repo, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` | `a483e9e6cbd5…` | 22.36 GB | Anchor (top of the chart) |
| Unsloth importance matrix | same repo, `imatrix_unsloth.gguf_file` | `a483e9e6cbd5…` | 192 MB | **Calibration for our build** |
| Q4_0 GGUF | [`bartowski/Qwen_Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF) `Qwen_Qwen3.6-35B-A3B-Q4_0.gguf` | `5c2410d71524…` | 20.84 GB | Anchor (plain 4-bit GGUF) |
| Bartowski importance matrix | same repo, `Qwen_Qwen3.6-35B-A3B-imatrix.gguf` | `5c2410d71524…` | 192 MB | Downloaded, **not used** (build C2 not run) |
| UD-MLX-4bit | [`unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit) | `6700c3e5bdeb…` | 21.63 GB | Tested; **template for our build** (all non-expert tensors and config come from here) |
| 4bit-DWQ | [`mlx-community/Qwen3.6-35B-A3B-4bit-DWQ`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit-DWQ) | `73c707af4243…` | 20.66 GB | Tested, not kept |
| 8-bit MLX | [`mlx-community/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-8bit) | `e06a74e6236a…` | ~35 GB | Engine check; source for build C3 |
| BF16 MLX | [`mlx-community/Qwen3.6-35B-A3B-bf16`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-bf16) | `04bbe07c3ed2…` | 70.2 GB | **Source for our build C1** |
| Test text | wikitext-2-raw-v1 `wiki.test.raw`, from `https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip` (the file llama.cpp's scripts fetch) | — | 1.29 MB | All KLD runs |
| Independent results | [`deepsweet/mlx-eval`](https://github.com/deepsweet/mlx-eval/tree/main/results), `results/Qwen3.6-35B-A3B.txt` | main, read 2026-10-13 | — | Cross-check only |
| Unsloth's MLX table | [unsloth.ai/docs/models/qwen3.6/gguf-benchmarks](https://unsloth.ai/docs/models/qwen3.6/gguf-benchmarks) | read 2026-10-12 | — | Cross-check only (Qwen3.6-27B dense: MLX 4-bit 0.0227, 8-bit 0.0028) |

**What we took from Unsloth, specifically:**

- The Q8_0 GGUF (our reference).
- The UD-Q4_K_XL GGUF (anchor).
- The importance matrix (the calibration input to our quantizer).
- The UD-MLX-4bit checkpoint. Our final model **is** that checkpoint with
  only the 120 routed-expert tensors (×3: weight, scales, biases) replaced.
  Every other tensor (attention, shared expert, router, embeddings, output
  head, vision tower) and the config are Unsloth's, byte for byte.
- The chart that started this.

Tools: llama.cpp `llama-perplexity` / `llama-quantize` 0.4.0 (build 10809,
commit `5266f24da`, Homebrew); llama.cpp's `gguf-py` reader (from a llama.cpp
checkout); MLX 0.29.1, numpy
2.1.3 (Anaconda Python 3.13); Swift 6.4 (Command Line Tools).

## 3. How KLD was measured

**Reference.** llama.cpp scored the Q8_0 GGUF over wikitext and saved its full
next-token distribution at every scored position:

```
llama-perplexity -m Qwen3.6-35B-A3B-Q8_0.gguf -f wikitext/wikitext-2-raw/wiki.test.raw \
  -c 512 -b 512 --chunks 32 -dev none -ngl 0 --no-repack --load-mode mmap \
  --kl-divergence-base ref-q8-32.bin
```

- 32 chunks of 512 tokens. In each chunk the first 256 tokens are context
  only and the next 255 positions are scored, so **8,160 positions** in total.
  No BOS token (the Qwen GGUF has `add_bos = false`; the first stored tokens
  are text).
- Reference perplexity 5.4688 (llama.cpp's own estimate); 111 s per chunk;
  output file 4.05 GB. The file stores each position's log-probabilities over
  all 248,320 tokens, quantized to 16 bits over a 16-nat window. That rounding
  alone sets a KLD floor of order 10⁻⁴.
- **Q8_0, not BF16, is the reference.** BF16 is 70 GB and llama.cpp would
  stream it from an external drive for many hours. Q8_0's own KLD against BF16 is
  ~0.001–0.003 (Unsloth's MLX table gives 0.0028 for 8-bit on the 27B), well
  under every gap we were trying to see. Absolute numbers are therefore
  slightly optimistic for everything; the ranking is unaffected.

**GGUF quants** were scored by llama.cpp against that file:

```
llama-perplexity -m <quant>.gguf -c 512 -b 512 -dev none -ngl 0 --no-repack \
  --load-mode mmap --kl-divergence-base ref-q8-32.bin --kl-divergence
```

**Stowaway installs** were scored by a new CLI mode (§4):

```
.build/release/TinyTitanCLI --model <install> --kv-bits 8 --kld-base ref-q8-32.bin
```

**Did our scale match Unsloth's?** Yes. Our Q4_0 measured 0.0341 against the
chart's ~0.036, and our Q4_K_XL 0.0117 against the chart's ~0.012. Different
text, same scale, which is why we treat placements on the chart as meaningful.

**The "±"** printed with each mean is the standard error assuming independent
positions. All arms score the *same* positions, so a paired comparison would be
tighter. We did not compute one (see §9).

## 4. The scoring mode added to Stowaway

`TinyTitanCLI --kld-base <file> [--kld-chunks n]` in
`sources/TinyTitanCLI/KLDivergence.swift` (Args/main changes in the same
directory; tests in `tests/TinyTitan/CLI/KLDivergenceTests.swift`). It does the
following:

- Reads llama.cpp's reference file. Layout: `_logits_`, n_ctx, n_vocab,
  n_chunk, the tokens, then per chunk 255 rows of `2·⌈n_vocab/2⌉+4` uint16, the
  first four being two floats (scale, min log-prob).
- For each chunk it resets the sequence and runs tokens 0…256 through
  Stowaway's **chunked prefill**. The logits that leaves are the first scored
  row. Positions 257…510 then go through the **single-token decode step**, the
  path generation uses. The logits head is forced (no fused greedy head), so
  this measures what the sampler sees, in FP16 as Stowaway produces it.
- Feeds the **token IDs from the reference file**, so tokenizer differences
  cannot enter.
- Computes per-position KLD, perplexity of both models and top-token agreement
  with **the same arithmetic as llama.cpp's `kl_divergence`**, including its
  rule of skipping reference entries below −16 nats.

**Checks:**

- 5 unit tests: header parsing, rejecting truncated or foreign files,
  identical logits scoring ≈0 (below the 16-bit floor), agreement with an
  exact KLD within 10⁻³, and argument parsing. Plus the existing CLI-argument
  tests: 22/22 passing.
- `tools/lint.sh` clean. The converter gate was not checked, because
  `ml_dtypes` is not installed.
- End to end, the reference perplexity Stowaway recomputes from the file
  matched llama.cpp's: 4.0914 on a one-chunk probe, and 5.4663 against
  llama.cpp's 5.466304 on the full run.

The mode is a separate code path. It does not change the server or generation,
and the golden outputs are unaffected by it.

## 5. Experiments, in the order they ran

### 5.1 The original install, and the KV cache
Stowaway, old plain 4-bit, 32 chunks, run twice (KV cache 16-bit and 8-bit):
**0.0750 / 0.0746**. The KV precision makes no difference. All later Stowaway
runs use KV 8, the server default.

### 5.2 Anchors in llama.cpp
Bartowski Q4_0: **0.0341**. Unsloth UD-Q4_K_XL: **0.0117**. Both match the
chart, which validated the setup. This also showed the original install sat at
**2.2× Q4_0's error**, and raised the question: is it the weights, or
Stowaway?

### 5.3 Test A: plain 4-bit in a clean engine
To see what "uniform 4-bit, plain rounding, head included" costs without
Stowaway in the loop:

```
llama-quantize --allow-requantize --pure Qwen3.6-35B-A3B-Q8_0.gguf testA-pure-Q4_1.gguf Q4_1
```

`--pure` puts every tensor, output head included, at Q4_1 (group 32, scale +
min, 5.02 bits per weight, 20.73 GiB). Scored in llama.cpp: **0.0586**. With
*more* bits than MLX's group-64 format, plain rounding alone already costs most
of the original's 0.075. **The weights were the main cause.**

### 5.4 Engine check: 8-bit in Stowaway
`mlx-community/Qwen3.6-35B-A3B-8bit`, imported into Stowaway, KV 16, run from
the external drive (~270 s per chunk). We stopped it after 3 chunks:
0.0026 / 0.0031 / **0.0063** cumulative. That is the size of the gap between
two different 8-bit quantizations (MLX 8-bit against llama.cpp Q8_0). **Stowaway
adds no measurable error of its own.**

### 5.5 Better MLX conversions
Two published 4-bit MLX conversions with a better layout (we read each
`config.json`):

| | Routed experts | Everything else | Rounding of experts | Vision tower |
|---|---|---|---|---|
| mlx-community 4bit (original) | 4-bit | 4-bit (router gates 8) | plain | yes |
| mlx-community 4bit-DWQ | 4-bit | **8-bit** | distilled (DWQ) | **no** |
| Unsloth UD-MLX-4bit | 4-bit | **8-bit** | **plain** (see §5.6) | yes |
| mlx-community OptiQ-4bit | 4-bit, **11 expert tensors 8-bit** (layers 0–3, 39) | 8-bit | ? | yes |

Imported into Stowaway (`TinyTitanRepack --input-snapshot`) and scored:
**DWQ 0.0280, UD 0.0224.**

OptiQ was **not tested**, for three reasons:
- deepsweet's independent numbers put it level with UD (0.0285 against 0.0293
  on their scale).
- It is 3 GB larger.
- It mixes widths *inside* one layer's experts (e.g. layer 1 `gate_proj`
  4-bit, `up_proj`/`down_proj` 8-bit), which Stowaway's single-routed-width
  expert path is not expected to load (not tried).

### 5.6 Are UD's experts calibrated?
For layers 5 and 30, `down_proj`, Unsloth's packed expert words equal
`mx.quantize(bf16_weights, group_size=64, bits=4)` of the BF16 checkpoint in
**100.00 %** of words. UD's experts are plain MLX rounding. **All of UD's 3.3×
gain over the original comes from keeping the non-expert parts at 8-bit.** That
meant calibration had never been applied to these experts, so any gain from it
would add on top of UD. Build "C0" (plain rounding in UD's layout) was skipped:
it would be UD.

### 5.7 Our calibrated builds
Built with `benchmark/calibrated_expert_quant.py` (§6), imported, given a
one-line sanity prompt (both answered "Paris, a city renowned for its iconic
landmarks…"), then scored.

| Build | Expert source | Importance matrix | Mean KLD |
|---|---|---|---|
| C3 | 8-bit MLX (dequantized) | Unsloth | **0.0192** |
| C1 | BF16 MLX | Unsloth | **0.0185** |

C1 and C3 are within noise of each other: each wins some statistics (§7).
**The source precision barely matters; the calibration is the gain.** C1 was
kept because it is built from the original weights and has the lowest mean
and the lowest maximum.

Build names: C0–C3 were labels in the plan's table (C = calibration build),
numbered in the order listed, not the order run. C2 (Bartowski's imatrix) was
never built.

## 6. How the calibrated build works

**MLX's 4-bit format.** Each group of 64 consecutive input weights in a row is
stored as 4-bit levels q ∈ {0…15}, plus a BF16 `scale` and `bias`. Decoding is
`w ≈ q·scale + bias`. The levels are packed eight to a uint32, low nibble
first.

**Plain rounding** (`mx.quantize`) takes scale and bias from the group's
min/max and rounds each weight to the nearest level. It minimizes the error in
the weights, every weight counting equally.

**What matters is the output.** A row computes `Σ wᵢ·xᵢ`, and some input
columns carry much larger `xᵢ` than others. llama.cpp's importance matrix
records, for every expert of every layer, `in_sum2` (sum of xᵢ² per input
column over the calibration text) and `counts` (tokens routed to that expert).
`importance = in_sum2 / counts`. Unsloth's was computed over 76 chunks of
11,008 tokens of their calibration text
(`unsloth_calibration_Qwen3.6-35B-A3B.txt`). Bartowski's (unused) used 802
chunks of 512 tokens of `calibration_datav5.txt`. **Neither is wikitext**, so
the gain cannot come from tuning to our test text.

**The search**, per group of 64, vectorized on the GPU with MLX:

1. Per-weight error weight `aᵢ = importanceᵢ · √(mean(x²) + xᵢ²)`. This is
   llama.cpp's Q4_K weighting: importance from the imatrix, sharpened toward
   larger weights.
2. Candidate 0 = plain `mx.quantize`. Because it is always a candidate, **no
   group can end up worse than plain rounding** under the weighted error.
3. 21 more candidates: inverse scale `(15 − 1 + 0.1·k) / (max − min)` for
   k = 0…20. For each:
   - assign levels from the group min;
   - solve the weighted least-squares (scale, bias) for those levels in closed
     form;
   - round scale and bias to BF16 (what decode will use);
   - re-round the levels against the rounded values;
   - measure `Σ aᵢ (q·scale + bias − xᵢ)²`.
   This is the idea of llama.cpp's `make_qkx3_quants`, adapted to MLX's
   signed-bias format.
4. Keep the lowest-error candidate.
5. An expert the calibration text never routed to (count 0) gets its layer's
   mean importance.

Mapping: GGUF `blk.N.ffn_{gate,up,down}_exps` ↔ MLX
`language_model.model.layers.N.mlp.switch_mlp.{gate,up,down}_proj`; the
imatrix data is [256 experts × input width] in expert order.

**Output** = the UD-MLX-4bit snapshot with those tensors replaced, in exactly
MLX's layout, saved with `mx.save_safetensors`. It imports with the unmodified
`TinyTitanRepack --input-snapshot` and runs on the unmodified engine.

**Checks on the quantizer:**

- Packing round-trips `mx.quantize` output byte for byte.
- `level·scale + bias` in FP32, rounded to BF16, equals `mx.dequantize` in
  100 % of values.
- Every one of the 120 tensors has lower weighted error than plain rounding.
  In C1: −21.4 % to −59.3 %, mean −27.7 %, median −27.8 %. By projection:
  gate −29.5 %, up −28.7 %, down −24.8 %. The largest drops are in layer 39
  `down_proj` (−59.3 %) and layer 0 (gate −50.8 %, up −48.5 %, down −36.0 %),
  the first and last layers, where plain rounding hurts most.
- After import, C3's `layer_05.bin` differs from UD's in 318 M of 453 M bytes,
  while `model_weights.bin` (non-expert) is byte-identical to UD's. The change
  landed exactly where intended.
- **Note:** the importer prints the same "source fingerprint" (`ea703ce…`) for
  UD, C3 and C1, even though their expert bytes differ. It evidently does not
  hash tensor contents. We did not check exactly what it covers, so do not
  use it to tell builds apart.

**Cost:** about 30 minutes per build (1,792–1,802 s) and about 12.6 GB peak
memory footprint, with no swap growth after the fix in §8.

## 7. Results

All rows score the same 8,160 positions against the same Q8_0 reference.
"Same top" = the reference's most likely token is also the model's.

| Model | Engine | Size | Mean KLD (± s.e.) | Median | 90 % | 99 % | 99.9 % | Max | Same top | PPL (ref 5.466) |
|---|---|---|---|---|---|---|---|---|---|---|
| Unsloth UD-Q4_K_XL (GGUF) | llama.cpp | 22.36 GB | 0.0117 ± 0.0004 | 0.0040 | 0.0245 | 0.128 | 0.481 | 1.51 | 95.64 % | 5.468 |
| **C1 — calibrated, BF16 source (installed)** | Stowaway | 20.78 GB | **0.0185 ± 0.0005** | 0.0066 | 0.0416 | 0.213 | 0.664 | **1.42** | 94.40 % | 5.526 |
| C3 — calibrated, 8-bit source | Stowaway | ~20.7 GB | 0.0192 ± 0.0006 | 0.0066 | 0.0417 | 0.208 | 0.651 | 2.01 | 94.42 % | 5.522 |
| Unsloth UD-MLX-4bit | Stowaway | 21.63 GB¹ | 0.0224 ± 0.0008 | 0.0077 | 0.0473 | 0.232 | 0.918 | 3.37 | 94.07 % | 5.524 |
| mlx-community 4bit-DWQ | Stowaway | 20.70 GB | 0.0280 ± 0.0009 | 0.0108 | 0.0608 | 0.287 | 1.090 | 2.63 | 93.03 % | 5.572 |
| Bartowski Q4_0 (GGUF) | llama.cpp | 20.84 GB | 0.0341 ± 0.0009 | 0.0138 | 0.0781 | 0.325 | 1.164 | 2.50 | 92.55 % | 5.532 |
| Test A: plain Q4_1 `--pure` (GGUF) | llama.cpp | 21.7 GB | 0.0586 ± 0.0014 | 0.0284 | 0.1314 | 0.513 | 1.765 | 3.72 | 89.53 % | 5.669 |
| **Original mlx-community 4bit**, KV 8 | Stowaway | 19.55 GB | **0.0746 ± 0.0017** | 0.0373 | 0.1670 | 0.613 | 1.965 | 4.38 | 87.84 % | 5.715 |
| Original, KV 16 | Stowaway | 19.55 GB | 0.0750 ± 0.0017 | 0.0373 | 0.1698 | 0.644 | 1.928 | 4.43 | 87.73 % | 5.713 |
| mlx-community 8bit (3 of 32 chunks) | Stowaway | ~37 GB | 0.0063 ± 0.0006 | — | — | — | — | — | 97.91 % | — |

¹ Hugging Face size including about 1 GB of vision weights. The imported
Stowaway install is about 20.7 GB.

**Headline ratios** (mean KLD):
- original → UD: 3.3× lower
- UD → C1: 17 % lower
- original → C1: **4.0× lower**
- same-top disagreement: 12.2 % → 5.6 %

**Placement on Unsloth's chart** (read by eye): the original sat among the
low-Q3 quants (~0.055–0.09, 12–14 GB files). C1 sits around Unsloth's
Q4_K_S/Q4_K_M. Unsloth's Q4_K_XL GGUF remains about 1.6× better.

**Independent cross-check** (deepsweet/mlx-eval: MLX engine, BF16 reference,
16 × 8,192-token windows of deliberately mixed text, so the absolute values
differ from ours):

| | Plain Q4 | UD-MLX-4bit | Plain Q5 | Plain Q8 | UD-MLX-3bit | OptiQ-4bit |
|---|---|---|---|---|---|---|
| Their mean KLD | 0.0883 | 0.0293 | 0.0380 | 0.0138 | 0.0719 | 0.0285² |

² From their README; not in their raw results file.

The same pattern holds there: plain → UD is 3.0× for them and 3.3× for us, and
in their data UD 4-bit even beats plain 5-bit. They did not test DWQ.

**Size and memory of the installed C1:** 20.78 GB on disk against 19.55 GB for
the original. Resident (non-expert) weights 2.62 GB against 1.39 GB, so about
1.2 GB more RAM. The streamed expert bytes per token are unchanged.

## 8. What went wrong, what we discarded, and why

**Things that failed and were fixed:**

- **llama.cpp on the GPU ran out of memory** with the 37 GB Q8_0
  (`kIOGPUCommandBufferCallbackErrorOutOfMemory`), even with `--cpu-moe`.
  - Fix: CPU only (`-dev none -ngl 0`).
- **llama.cpp's weight repacking pushed 13.7 GB into swap** on the internal
  SSD (38 GB free at the time) and kept climbing.
  - Fix: we stopped that run and added `--no-repack --load-mode mmap`, which
    keeps the weights memory-mapped from the external drive.
  - Swap then stayed under 1 GB, and the reference got faster: 172 → 111 s per
    chunk.
- **Claude Code's memory-pressure safeguard killed the first reference run
  and the downloads.** The cause was mmap page cache, which looks like low
  memory but is reclaimable.
  - Fix: the agent harness (Claude Code) was restarted with
    `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`.
- **Streaming install of the 8-bit was too slow.**
  `TinyTitanRepack --model qwen36-8bit` reached 0.4–4.6 MB/s.
  - Fix: we stopped it, removed its partial with `--discard-partial`, and
    instead downloaded the snapshot with `hf` (≥25 MB/s), then imported it
    with `--input-snapshot`.
- **Two queued scoring jobs deadlocked.** Each waited for no process matching
  `TinyTitanCLI`, and each one's own command line contained that word.
  - Fix: we killed them and ran the jobs sequentially. About 25 minutes lost.
- **The quantizer's first version took 207 s and 26 GB for one layer's
  `down_proj`.** MLX's lazy evaluation stacked all 21 candidates into one
  graph.
  - Fix: evaluate after each candidate. That brought it to 14.7 s and 4.5 GB.
- **The first full build grew swap by about 1.3 GB per 2 minutes.** MLX's
  freed-buffer cache was uncapped.
  - Fix: we stopped the build and added `mx.set_cache_limit(1 GiB)` plus
    `mx.clear_cache()` after each tensor and shard. Swap then held at about
    1 GB.
- **The quantizer's first dequantize check failed on a tolerance.** The
  difference was BF16 output rounding.
  - Fix: we replaced the tolerance with an exact comparison after rounding to
    BF16, which matched 100 %.

**Discarded or not pursued:**

| What | Why |
|---|---|
| The original plain 4-bit | 0.0746: about low-Q3 quality. Kept as a backup on the external drive. |
| DWQ | 0.0280: worse than UD and has no vision tower. Kept on the external drive. |
| UD as the final model | Beaten by C1. Was installed for a few hours; kept on the external drive as `qwen3.6-ud_35B_A3B_4Bit`. |
| C3 | Tied with C1; C1 preferred (original-weight source, lowest mean and max). Kept on the external drive as `qwen3.6-calibC3_…`. |
| C0 (plain rounding, UD layout) | Not built; it is UD, bit for bit. |
| C2 (Bartowski's imatrix) | Not built; optional, time. |
| OptiQ-4bit | Not tested; see §5.5. |
| A BF16 GGUF reference | Too slow to stream; Q8_0 is close enough (§3). |
| Finishing the 8-bit engine run | Stopped at 3 chunks; the answer was already clear. |
| Ornith 1.5 | Same plain recipe, almost certainly the same loss. Shelved for now (2026-10-13). |

**A trap worth knowing:** Stowaway picks a model's tuned settings (expert-cache
budget, prefetch, cache wiring) by the **model ID** in its manifest. Importing
with a new ID (`qwen3.6-ud_35B_A3B`) silently falls back to family defaults,
which code comments measured as ~7 % slower decode on Ornith. The final
install was therefore imported with the original ID `qwen3.6-35b-a3b-4bit`.
The test installs on the external drive have made-up IDs, which is fine for KLD (a
numerics measure) but not for speed tests.

## 9. Limits of this study

- **One text, one context length.** Wikitext at 512 tokens per chunk; nothing
  long-context, code-heavy or chat-formatted. deepsweet's 8k mixed-domain
  results agree on the ranking.
- **Q8_0 reference, not BF16.** It shifts every number by roughly the same
  ~0.002.
- **No paired significance test.** C1 against UD (17 %) is far outside the
  unpaired standard errors. C1 against C3 is not, and we call it a tie.
- **No task benchmarks.** KLD measures faithfulness to the original model, not
  coding or reasoning scores.
- **Speed not measured** for C1 (or UD). The format and streamed expert bytes
  are unchanged, but resident weights grew by 1.2 GB, which leaves the expert
  cache less room at the same `--ram`.
- **Images not tested** after the swap. Stowaway pairs the separate image pack
  `~/.tinytitan/mmproj/qwen3.6-35b-a3b.gguf` by model name, which is
  unchanged.
- **Golden check:** `tools/golden-baseline.sh --check qwen36-4` will now fail
  by design, because the weights changed. Re-capturing it needs the
  maintainer's approval, with this study as the quality evidence.

## 10. Where everything is

`$WORK` and `$EXT_MODELS` are placeholders for a working folder and a models
folder on an external drive; `~/.tinytitan/models` is Stowaway's standard
install folder.

| Thing | Location |
|---|---|
| **Installed Qwen 3.6 (C1)** | `~/.tinytitan/models/qwen3.6_35B_A3B_4Bit`, model ID `qwen3.6-35b-a3b-4bit` |
| Original plain 4-bit (backup) | `$EXT_MODELS/qwen3.6_35B_A3B_4Bit` on the external drive (moved with `tools/model_manager.sh move`, which re-issues the receipt) |
| UD, DWQ, 8-bit, C3, C1 test installs | `$EXT_MODELS/qwen3.6-ud_…`, `qwen3.6-dwq_…`, `qwen3.6_35B_A3B_8Bit`, `qwen3.6-calibC3_…`, `qwen3.6-calibC1_…` |
| Reference, GGUFs, snapshots, imatrix, wikitext | `$WORK` (external drive) |
| Raw logs (copied for review) | `benchmark/results/qwen36-kld-2026-10/` |
| Scoring mode | `sources/TinyTitanCLI/KLDivergence.swift`, tests in `tests/TinyTitan/CLI/KLDivergenceTests.swift` |
| Quantizer | `benchmark/calibrated_expert_quant.py` |
| Build + score driver used for C3/C1 | `benchmark/results/qwen36-kld-2026-10/run_c3_c1.sh` |

**To reproduce the final model:**

```bash
# WORK: working folder holding bf16-src/, ud-src/, imatrix/ and ref-q8-32.bin
# LLAMA_CPP_GGUF_PY: <llama.cpp checkout>/gguf-py (not needed if `gguf` is pip-installed)
D=$WORK
python3.13 benchmark/calibrated_expert_quant.py check --source $D/bf16-src \
    --imatrix $D/imatrix/imatrix_unsloth.gguf_file --template $D/ud-src --layer 5
python3.13 benchmark/calibrated_expert_quant.py build --source $D/bf16-src \
    --template $D/ud-src --imatrix $D/imatrix/imatrix_unsloth.gguf_file \
    --mode calibrated --out $D/build-C1
TinyTitanRepack --input-snapshot $D/build-C1 --model-id qwen3.6-35b-a3b-4bit \
    --output ~/.tinytitan/models/qwen3.6_35B_A3B_4Bit
TinyTitanCLI --model ~/.tinytitan/models/qwen3.6_35B_A3B_4Bit --kv-bits 8 \
    --kld-base $D/ref-q8-32.bin          # expect mean KLD ≈ 0.0185
```

The build is deterministic: two runs of the same layer gave identical errors.
Check each upstream repository's licence before redistributing any derived
weights.

## 11. Open next steps

1. Speed: C1 against UD/original at `--ram 9` and `--ram 10`, with the
   interleaved cool-down protocol. Image request through the server.
2. Golden re-capture for `qwen36-4` (needs approval).
3. A paired per-position comparison in the scorer, to separate close builds
   properly.
4. C2 (Bartowski's imatrix), or both imatrices combined.
5. Ornith 1.5 with the same recipe once it is picked back up. It needs an
   Ornith source (8-bit or BF16) and, since no Ornith GGUF exists, a
   Stowaway-written reference.
6. Closing the remaining 1.6× gap to Q4_K_XL: finer per-layer widths (needs
   engine work) or other formats.
