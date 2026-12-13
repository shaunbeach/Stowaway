# Qwen 3.6 35B-A3B at 4 bits: how lossy was it, and can we do better?

A lab notebook for the study run on 12–13 October 2026 on a 16 GB MacBook
Air M4. It records what we started with, every source we pulled
from, what we measured, what we threw away, and how the final model was built,
in enough detail for someone else to check or redo it.

Raw logs for every number below were kept in the repository until 2026-12-13;
they are in git at tag `pre-cleanup-2026-12-13`, under `benchmark/results/qwen36-kld-2026-10/`.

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
  1 in 18. It holds up on longer text too.
- **The catch, found in testing: it is slower.** It writes about 8–12 words a
  second against the original's ~20, and takes about 4× longer to read a long
  prompt. Stowaway's fastest code only handles the 4-bit parts, and this
  version keeps some parts at 8-bit. That is fixable in part; it is the next
  piece of work.
- On real tasks (200 math problems, 164 coding problems) it was at least as
  good as the original and slightly ahead on math. Both are near the top of
  those tests, so the difference there is small.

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
| Engine | Stowaway at commit `6a92726` (plus the uncommitted scoring mode described in §4) |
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
- **Task benchmarks** were run afterwards (§12.4): near the ceiling for both
  models, so they can only show a small difference.
- **Speed:** measured afterwards (§12.3). C1 is substantially slower.
- **Images:** tested afterwards (§12.1) and working.
- **Golden check:** `qwen36-4` was re-captured from C1 after this study (§12.2).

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
| Raw logs (copied for review) | `benchmark/results/qwen36-kld-2026-10/` at tag `pre-cleanup-2026-12-13` |
| Scoring mode | `sources/TinyTitanCLI/KLDivergence.swift`, tests in `tests/TinyTitan/CLI/KLDivergenceTests.swift` |
| Quantizer | `benchmark/calibrated_expert_quant.py` |
| Build + score driver used for C3/C1 | `benchmark/results/qwen36-kld-2026-10/run_c3_c1.sh` at tag `pre-cleanup-2026-12-13` |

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

1. **Recover the speed** (§12.3, §12.6):
   - an 8-bit prefill path;
   - middle layouts scored for both KLD and speed;
   - the cache step size at `--ram 9`.
2. A paired per-position comparison in the scorer, to separate close builds
   properly.
3. C2 (Bartowski's imatrix), or both imatrices combined.
4. Ornith 1.5 with the same recipe once it is picked back up. It needs an
   Ornith source (8-bit or BF16) and, since no Ornith GGUF exists, a
   Stowaway-written reference.
5. Closing the remaining 1.6× gap to Q4_K_XL: finer per-layer widths (needs
   engine work) or other formats.

## 12. Validation run (13 October 2026)

After C1 was installed, five tests were run back to back, unattended. Logs,
scripts and every per-problem answer are in
`benchmark/results/qwen36-kld-2026-10/validation/` (git tag `pre-cleanup-2026-12-13`).

**Engine for all tests:** commit `8b7a189` for the CLI and the already
installed server binary (built at `6a92726`; the commits since touch only the
CLI). **Arms:**
- **OLD:** the original plain 4-bit, copied to the internal drive for the run.
- **C1:** the installed model.
- **UD:** test 5 only, read from the external drive.

### 12.1 Smoke tests through the server: 6 of 6 pass

Server started exactly as the `stowaway` launcher does (`--ram-budget 9G`,
KV 8, multi-prefix prompt cache).

| Check | Result |
|---|---|
| Chat (`/v1/chat/completions`) | "The capital of Japan is Tokyo." |
| Streaming | 15 chunks, "1, 2, 3, 4, 5", finish `stop` |
| Anthropic Messages (`/v1/messages`) | "Jupiter is the largest planet…", `end_turn` |
| Image (a PNG made for the test, reading "PELICAN 4817") | "PELICAN 4817" |
| Tool call (`get_weather`) | `get_weather({"city":"Paris"})`, finish `tool_calls` |
| Thinking on | 868 characters of reasoning, answer "9" (correct) |

The image pack paired by name ("found for qwen3.6-35b-a3b-4bit"). With
`TINYTITAN_RUNNER_STATS=1` the server logs
`profile model=qwen3.6-35b-a3b bits=4 … tabled`, so the tuned profile applies.

### 12.2 Golden check

- `ornith-4`: **byte-identical** on all four prompts. Today's commits did not
  change generation.
- `qwen36-4`: mismatched against the old baseline, as expected.
- C1's four answers were read before re-capturing:
  - mutex: a correct definition;
  - merge-intervals: opens with `<think>` (raw-prompt mode) and plans the
    algorithm correctly;
  - train arithmetic: correct (210/84 = 2.5 h);
  - long document: an accurate summary.
- Re-captured, re-checked clean, and committed as `6676601`.

### 12.3 Speed: C1 is slower; this is the main finding

- **Arms:** OLD and C1 at `--ram 9`, plus C1 at `--ram 10`. A fresh server
  per run with warm start and prompt cache off, so every run starts cold.
- **Protocol:** 3 rounds in rotated order with 75 s cool-downs. One
  1,822-token prompt, 256 generated tokens.
- Timing measured client-side over streaming. The server's own timing line
  is buffered and only appears when it exits.

| Arm | Expert cache | Warm decode, tok/s (3 runs) | Time to first token | Prefill | Peak RSS |
|---|---|---|---|---|---|
| **OLD, `--ram 9`** | 6.33 GB, 96 slots | **19.7** (18.9–20.2) | 6.5 s | 281 tok/s | 8.4 GB |
| C1, `--ram 9` | 4.22 GB, 64 slots | 8.2 (7.9–8.6) | 27.1 s | 67 tok/s | 7.5 GB |
| C1, `--ram 10` | 6.33 GB, 96 slots | 12.3 (12.2–12.3) | 27.0 s | 67 tok/s | 9.6 GB |

- **Repeatability:** repeats of an arm produced identical text, and C1 gives
  the same text at `--ram 9` and `10`.
- **Cold first request:** OLD 16.2, C1@9 6.9, C1@10 9.4 tok/s.
- **Sampler path (temperature 0.6):** within 2 % of greedy.

**Where the time goes**, from the runner counters (ms per token, a warm run):

| | OLD @9 | C1 @9 | C1 @10 |
|---|---|---|---|
| attention etc. (`cb1`) | 2.4 | 7.3 | 5.4 |
| output head | 3.2 | 14.4 | 7.2 |
| SSD wait (`io`) | 21.7 | 39.3 | 18.7 |
| GPU wait | 31.2 | 76.9 | 44.1 |
| total (`body`) | 58 | 130 | 71 |
| expert hit rate | 88.6 % | 83.7 % | 94.5 % |

**Three causes:**

1. **Prefill is slow because of a missing fast path.** The tensor-core
   prefill path (MPP) for attention projections is only taken when
   `weightBits == 4` (`RealForwardRunner+Prefill.swift`). C1's 8-bit attention
   falls back to a slow per-row path. This is a gap, not physics, and looks
   fixable. The MPP kernel's constructor already accepts 8-bit.
2. **Decode reads twice the bytes in the 8-bit parts.** The 8-bit head reads
   508 MB per token instead of 254 MB and already runs near the memory
   bandwidth limit (~70 GB/s against ~80 for the 4-bit kernel). Kernel tuning
   would win back little; reading fewer bytes would win back more.
3. **Cache step size.** At `--ram 9`, C1's extra 1.15 GB of resident weights
   cost 2.1 GB of expert cache (96 → 64 slots). The planner appears to step
   in large increments; not yet investigated.

### 12.4 Real tasks: C1 at least as good, slightly ahead on math

Greedy, thinking off, the same server settings for both arms (C1 at
`--ram 10`; output does not depend on `--ram`). HumanEval code ran under
`sandbox-exec` with no network and writes confined to a throwaway folder. The
harness was validated first: 164/164 reference solutions passed, a wrong
solution failed, and the GSM8K answer parser was checked on sample formats.

| Set | OLD | C1 | Only OLD solved | Only C1 solved | Sign test p |
|---|---|---|---|---|---|
| 4a: the repo's `quant_quality_ab.py`, 20 short checkable prompts | 20/20 | 20/20 | – | – | – |
| 4b: GSM8K, first 200 of the test split | 186 (93.0 %) | **190 (95.0 %)** | 3 | 7 | 0.34 |
| 4c: HumanEval, 164 | 154 (93.9 %) | 154 (93.9 %) | 3 | 3 | 1.00 |
| **4b + 4c** | | | **6** | **10** | **0.45** |

- **Datasets:** `openai/gsm8k` (revision `740312ad…`) and
  `openai/openai_humaneval` (revision `7dce6050…`) from Hugging Face.
- **Answer limits:** 768 tokens for math, 1,024 for code.
- **Answers cut off at that limit:** GSM8K OLD 10, C1 7; HumanEval OLD 6, C1 5.
- **Mean time per problem** (math / code): OLD 34.9 / 42.2 s, C1 58.1 / 54.6 s.

**C1's GSM8K failures, read one by one** (first 124 problems):
- **Three were cut off at the 768-token limit.** In one of them (#2), C1 had
  already reached the right answer and was still re-checking.
- **Two are disputed references:**
  - #93: "improved his speed by 10 %" means the time divides by 1.1 =
    36.36 s; the reference subtracts 10 % of the time.
  - #119: "30 % higher than Lylah" read as Lylah = 40,000/1.3; the reference
    treats it as "30 % less".
- **One is a genuine error:** #143, where C1 counted eggs as a non-food item.

The harder problems tend to defeat both models.

**Reading:** on these benchmarks both models sit near the ceiling. C1 matches
or beats OLD everywhere, but the difference is not statistically significant.
The 4× KLD gain shows up here as a small edge, not a step change. These tests
do not measure long, multi-step work, where small errors compound.

### 12.5 Long-context KLD (4,096-token windows): ranking holds

The reference was rebuilt with
`llama-perplexity -c 4096 -b 512 --chunks 4` on the same Q8_0 and wikitext.
Each chunk scores its second half, 4 × 2,047 = 8,188 positions. Reference
perplexity 5.0632; 911 s per chunk.

| Model | Mean KLD | Median | 90 % | 99 % | 99.9 % | Max | Same top | PPL (ref 5.062) |
|---|---|---|---|---|---|---|---|---|
| **C1** | **0.0180 ± 0.0005** | 0.0060 | 0.0409 | 0.192 | 0.578 | 1.19 | **94.74 %** | 5.101 |
| UD | 0.0208 ± 0.0006 | 0.0070 | 0.0474 | 0.224 | 0.615 | 1.45 | 94.35 % | 5.109 |
| OLD | 0.0731 ± 0.0017 | 0.0361 | 0.1592 | 0.708 | 1.841 | 4.33 | 88.26 % | 5.259 |

| Ratio (mean KLD) | 512-token windows | 4,096-token windows |
|---|---|---|
| UD over C1 (C1's gain from calibration) | −17 % | −14 % |
| OLD over C1 | 4.0× | 4.1× |

### 12.6 What it adds up to

C1 is the most faithful build and works end to end: server, images, tools and
thinking all pass. On real tasks it is at least as good as the original. But
it **decodes at 42 % (`--ram 9`) to 62 % (`--ram 10`) of the original's speed,
and prefills 4× slower**, because Stowaway's fast paths only cover 4-bit
weights. The quality gain currently costs speed; the next work is to recover
it:
- an 8-bit prefill path;
- middle layouts (for example the output head back to 4-bit, calibrated),
  measured for both KLD and speed;
- the cache step size at `--ram 9`.

## 13. Recovering C1's speed (13–14 October 2026)

Logs and scripts:
`benchmark/results/qwen36-kld-2026-10/speedup/` (git tag `pre-cleanup-2026-12-13`).

**Before anything was changed, C1 was protected:**
- the installed copy was compared file by file with its test copy on the
  external drive: identical except the model-ID label and the receipt path;
- a full backup was made under its real model ID, outside the models folder,
  with restore instructions;
- the build was reproduced from BF16: all 120 per-tensor results identical,
  so it is deterministic.

### 13.1 Profile (`TINYTITAN_KERNEL_STATS=1`, CLI, same prompt, 96 slots, 256 tokens)

| | Original | C1 |
|---|---|---|
| Prefill, 1,822 tokens | 9.8 s | 28.6 s |
| – linear-attention projections (`prefill_gdn_router`) | 2.4 s | **18.1 s** |
| – full-attention projections (`prefill_attn_router`) | 1.0 s | **5.7 s** |
| Decode | 15.1 tok/s | 9.7 tok/s |
| – attention input projections (`attn_norm_qkv`), per token | 12.9 ms | **30.2 ms** |
| – head, per token | 3.2 ms (fused greedy) | 8.8 ms (logits + sample) |
| – attention tail + router | 2.9 ms | 5.1 ms |
| – shared expert | 1.8 ms | 3.2 ms |

### 13.2 Step 1: the 8-bit prefill path (engine change)

**Cause:** in `RealForwardRunner+Prefill.swift`, the tensor-core (MPP)
prefill matmul was gated on `weightBits == 4`. 8-bit `q`-family projections,
GDN `in_proj_qkv` (8192×2048) included, fell to per-row GEMV: one pass over
the matrix per token. The MPP kernel already supported 8-bit and was tested
at 8 against a CPU reference (`affineThreadgroupSupportsHigherBitWeights`).

**Change:** the gate is now
`weightBits == model.attentionWeightBits` (the width the pipeline is
compiled for). For 4-bit installs nothing changes.

**Verification:**
- `TINYTITAN_PROJ_TRACE=1` shows every 8-bit `q`/`kv`/`o` projection on
  `mpp`.
- New test `longPrefillThroughMPPMatchesPureDecode`: a 40-token prefill
  agrees with token-by-token decode at 4 and 8 bits. The existing tests used
  1–5 tokens and never reached MPP.
- `ornith-4` golden: byte-identical.
- C1's output changes (a different summation order). KLD at 512-token windows
  is unchanged within noise:

  | | Mean | Median | 99 % | 99.9 % | Max | Same top |
  |---|---|---|---|---|---|---|
  | before | 0.0185 ± 0.0005 | 0.0066 | 0.213 | 0.664 | 1.42 | 94.40 % |
  | after | 0.0189 ± 0.0006 | 0.0066 | 0.212 | 0.611 | 3.23 | 94.23 % |

- `qwen36-4` golden: `mutex`, `code` and `reasoning` are identical.
  `longdoc` (8k tokens, the only prompt that reaches the new path) changed
  its wording slightly; both versions are accurate. **The re-capture is
  pending the maintainer's approval.**

**Result:** C1's 1,822-token prefill went from 28.6 s to 12.2 s (CLI). Through
the server, time to first token went from 27.2 s to **7.8 s**, against 6.5 s
for the original.

### 13.3 Step 3: cache sizes between 64 and 96 (engine change)

**Cause:** the expert cache came only in fixed sizes (… 48, 64, 96, 112 …).
Under `--ram-budget 9G`, C1 fits 91.9 slots and got 64, leaving 1.8 GiB of
the target unused.

**Change:** 72, 80 and 88 are now allowed for the fit-to-target path, and for
explicit `--expert-cache-slots`. The nearest-rung rounding for tuned budgets
keeps the old list (`tunedExpertCacheSlots`), so no profile's default can
round *down*.

**Tests:**
- `ramTargetUsesTheInBetweenRungs`: C1 gets 88; the original keeps 96.
- `nearestRoundingIgnoresTheInBetweenRungs`.

### 13.4 Speed after steps 1 and 3

Server, warm, 1,822-token prompt, 2 rotated rounds, 75 s cool-downs.

| Arm | Cache | Greedy | Sampled (0.6) | Time to first token |
|---|---|---|---|---|
| C1, server before the changes, `--ram 9` | 64 | 7.4 tok/s | 8.2 | 27.2 s |
| **C1, new server, `--ram 9`** | **88** | **11.8** | **9.9** | **7.8 s** |
| C1, new server, `--ram 10` | 96 | 13.2 | 10.5 | 7.6 s |
| Original, new server, `--ram 9` | 96 | 18.5 | 18.7 | 6.5 s |

The original's output is byte-identical (same hash), so there is no 4-bit
regression.

### 13.5 Step 2: layout variants

Built with the new `requant` command of `benchmark/calibrated_expert_quant.py`.
It takes the C1 snapshot and moves chosen roles from 8-bit to 4-bit,
re-quantized from BF16 with the importance-weighted search. Unsloth's
imatrix covers attention and the shared expert, but **not the output head**,
which is searched with uniform column weights.

**Engine fix needed for V1:** the Qwen 3.6 schema check required the head at
the embedding's width, while the runtime already honours a per-tensor head
width. The check now uses the same rule (`quant.slot(forTensorNamed:)`), with
a test that an 8-bit install with a 4-bit head loads and decodes. The fused
greedy head additionally requires 4-bit attention; that rule was left as it
is.

**Results** (KLD at 512-token windows; speed is warm greedy / sampled, mean of
2 rounds, C1 measured in the same session):

| Variant | Resident | Mean KLD | Same top | Speed | C1 same session |
|---|---|---|---|---|---|
| **C1** (attention, shared, head 8-bit) | 2.62 GB | **0.0189** | 94.2 % | ~11.8 / 7–10 | – |
| V1: head 4-bit | 2.37 GB | 0.0268 | 92.4 % | 12.2 / 9.8 (noisy) | 11.8 / 8.4 |
| V2: head + shared 4-bit | 2.31 GB | stopped (see below) | | | |
| **V3: attention 4-bit** | 1.98 GB | 0.0464 | 91.4 % | **16.7 / 14.7** | 9.8 / 7.1 |
| V4: attention + shared 4-bit | 1.92 GB | 0.0505 | 90.9 % | 15.9 / 12.5 | 12.0 / 9.4 |
| Original (reference) | 1.39 GB | 0.0746 | 87.8 % | 18.5 / 18.7 | |

**Reading:**
- **The head is costly to shrink and saves little time.** V1 costs +42 %
  KLD for a speed difference within the noise. V2 was stopped part-way,
  since every variant with a 4-bit head would carry that cost. The head is
  not where C1's decode time goes.
- **Attention is both where the time goes and where the quality lives.**
  V3 recovers most of the original's speed (16.7 against 18.5 tok/s
  greedy), but its KLD is 2.5× C1's. It is still clearly better than the
  original (0.046 against 0.075; about the Q3_K_XL region on Unsloth's chart, read by eye).
- **V4 is dominated by V3**: worse quality, no faster.

**Noise:** the machine had been under load for many hours. Speeds drifted
(C1 greedy measured 7.9–12.1 across sessions) although no thermal warning was
logged. The second round of V1 dropped for both arms. Cool-downs were raised
to 150 s from V3 on. V3's runs repeated within 2 %.

### 13.6 Open finding: C1's per-request variance

Within one C1 server, per-token cost swings between requests: cold 130 ms,
greedy 75 ms, sampled 118 ms. The swing is in attention encode (`cb1`
5.8–20 ms), head (7.7–15.1 ms) and GPU wait. The expert hit rate barely moves
(90–94 %), so it is not cache misses. V3 on the same protocol is flat
(`cb1` 2.2–2.3 ms). This points at the 8-bit attention decode path (the
general-purpose affine GEMV) and belongs to the deferred kernel work
(step 4).

### 13.7 Where this leaves the choice

| Option | Quality (KLD) | Decode greedy / sampled | Time to first token | Note |
|---|---|---|---|---|
| C1 + the engine fixes, `--ram 9` | **0.019** | 11.8 / ~9–10 | 7.8 s | best quality |
| C1, `--ram 10` | 0.019 | 13.2 / 10.5 | 7.6 s | +1 GB RAM |
| **V3** | 0.046 | **16.7 / 14.7** | 7.4 s | middle option, not installed |
| Original | 0.075 | 18.5 / 18.7 | 6.5 s | |

**Next steps:**
- the step 4 kernel work for C1's 8-bit attention decode;
- an imatrix that covers the output head (computed locally with
  llama.cpp), which may make a 4-bit head viable.

## 14. Step 4: 8-bit decode kernels (14 October 2026)

### 14.1 Where the time went

**Kernels in isolation.** `TinyTitanBench head_*` gained
`TINYTITAN_BENCH_GEMV_SHAPE=MxN` (any projection) and
`TINYTITAN_BENCH_GEMV_COPIES=N` (cycle N distinct weight matrices, so each
read comes from DRAM, as in decode). With the weights coming from DRAM, the
generic 8-bit kernel (`affine_quant_gemv_simd` at bits=8) ran at 73–90 GB/s at
the decode shapes, the dedicated `dequant_int8_gemv_simd` at 78–95, and the
int4 kernel at a steady ~104. Both 8-bit kernels give each lane 2 bytes of a
64-byte group per iteration and reload scale/bias in every lane.

**Two hypotheses rejected:**
- **Paging.** Wired memory rose 9.03 GiB when C1 loaded: the 6.33 GB cache
  plus the 2.62 GB resident weights, so both `mlock`s succeeded.
- **`TINYTITAN_KERNEL_SPLIT=1` as a measure of per-kernel cost.** It puts
  each kernel in its own command buffer. The plain 4-bit install's fused
  kernels then measured as slow as C1's 8-bit ones, so the per-buffer
  overhead swamps kernel differences. Those numbers were discarded.

### 14.2 Changes

1. **`dequant_int8_gemv_vec`** (`dequant_int8.metal`): the int4 kernel's
   structure at 8 bits.
   - A lane reads 8 contiguous bytes (four `ushort` loads; resident tensors
     are only 2-byte aligned) and two `half4` of x, so 32 lanes cover 4 groups
     per pass, 8 lanes per group.
   - The affine factoring is kept per group; a 2-bytes-a-lane tail covers
     group counts that are not a multiple of 4.
   - `AffineQuantGEMV` uses it for every single-row 8-bit GEMV (role
     projections, `out_proj`/`o_proj`, the 8-bit head, slot GEMVs). An x
     offset that is not 8-byte aligned keeps the generic kernel; the two-row
     MTP path is unchanged.
2. **`gdn_in_proj_gemv_i8`** (`gdn.metal`): the four 8-bit GDN input
   projections (`qkv`, `z`, `a`, `b`) in one dispatch, as the int4 path
   already did. The row body is a copy of the vectorized one (the module must
   be self-contained), so it is byte-identical to four separate vectorized
   GEMVs.
3. **`TINYTITAN_INT8_GEMV=affine`** turns both off, for A/B runs.

**Kernel speed (DRAM-cycled, per launch):**

| Shape | Generic 8-bit | **Vectorized 8-bit** | int4 |
|---|---|---|---|
| 8192×2048 | 225 µs | **169 µs** (105 GB/s) | 94 µs |
| 4096×2048 | 102 µs | **92 µs** | 45 µs |
| 2048×4096 | 111 µs | **93 µs** | 46 µs |
| 2048×512 | 15.8 µs | **11.4 µs** | 7.9 µs |
| 248,320×2048 (head) | 6.03 ms | **5.25 ms** (103 GB/s) | 2.84 ms |

### 14.3 Checks

- **New tests:**
  - `int8GemvMatchesTheAffineReference` at 2048, 320 and 512 columns,
    against an exact CPU affine dot, with an unaligned-x fallback case;
  - `fusedInt8InputProjectionMatchesSeparateGEMVs`, byte-identical, at 256,
    320 and 192 columns, with an offset and a ragged threadgroup.
- **Full suite:** 1,592 tests pass. Lint is clean (converter gate not
  checked: `ml_dtypes` missing).
- **`ornith-4` golden:** byte-identical. 4-bit installs and the 8-bit routers
  are untouched.
- **`qwen36-4` golden:** `mutex`, `code` and `reasoning` are byte-identical;
  `longdoc` changed (summation order).
- **KLD, C1, 512-token windows:** 0.0195 ± 0.0009, against 0.0189 ± 0.0006
  before.
  - Median 0.00653 (was 0.00661); 90 % 0.0415 (same); same-top 94.24 %
    (same).
  - The whole difference in the mean is one position whose KLD went to 5.33.
    One position adds about 0.00065 to a mean over 8,160, which is the full
    gap. Equivalent.

### 14.4 Speed

Server, C1, `--ram-budget 10G`, one binary, A = `TINYTITAN_INT8_GEMV=affine`,
B = default. 3 rounds (A B, B A, A B), 150 s cool-downs.

| | A (generic kernels) | **B (vectorized + fused)** | Change |
|---|---|---|---|
| Warm greedy decode | 12.96 / 13.25 / 13.10 tok/s | **14.03 / 13.96 / 13.77** | **+6 %** |
| **Sampled decode (0.6)** | 9.87 / 9.97 / 9.10 | **12.95 / 13.28 / 13.07** | **+36 %** |
| Attention encode `cb1`, ms/token | 5.8–9.6 | **2.7–2.9** | |
| Head, ms/token | 6.9–10.7 | **5.5–6.0** | |
| Time to first token | ~7.6 s | ~7.6 s | |

- Text hashes repeat within each arm.
- **The per-request variance (§13.6) is gone.** Under the generic kernels the
  sampled requests showed doubled encode and head times; under B every
  request is flat.

### 14.5 Where C1 stands now

| | Start of this work | Now (`--ram 10`) | Original |
|---|---|---|---|
| Quality (mean KLD) | 0.0185 | 0.0195 (same within noise) | 0.0746 |
| Decode, greedy / sampled | 8.2 / 8.5 tok/s | **13.9 / 13.1** | 18.5 / 18.7 |
| Time to first token (1.8k prompt) | 27 s | **7.6 s** | 6.5 s |

The remaining decode gap to the original is mostly bytes: 8-bit attention
reads twice the data on a bandwidth-bound machine, and the kernels now run
near that bandwidth.
