# Qwen 3.6 35B-A3B at 4 bits: a better build of the same size

**Status: finished (October 2026).** The standard 4-bit MLX build of Qwen 3.6
loses much more than 4 bits have to. A build with calibrated experts and 8-bit
non-expert weights is about **4 times closer** to the 8-bit reference at nearly
the same size. It needs about 1.2 GB more RAM and decodes more slowly. No install
of either build is kept on the reference Mac; the [recipe](#reproducing-the-build)
rebuilds it.

## The result

"Original" is `mlx-community/Qwen3.6-35B-A3B-4bit`. "C1" is the calibrated build.

| | Original | C1 |
|---|---|---|
| Mean KLD against Q8_0, 512-token windows | 0.0746 | 0.0195 |
| Same, 4,096-token windows (measured before the kernel changes) | 0.0731 | 0.0180 |
| Same top token, 512-token windows | 87.84 % | 94.24 % |
| Size on disk | 19.55 GB | 20.78 GB |
| Resident (non-expert) weights | 1.39 GB | 2.62 GB |
| Decode, greedy / temperature 0.6 | 18.5 / 18.7 tok/s | 13.9 / 13.1 tok/s |
| Time to first token, 1.8k-token prompt | 6.5 s | 7.6 s |

Speeds are through the server on a 16 GB MacBook Air M4, 96 expert slots, warm:
the original at `--ram 9`, C1 at `--ram 10` after the last kernel change (13–14
October 2026).

C1's KLD was first measured as 0.0185. It read 0.0189 after a new prefill path
and 0.0195 after new decode kernels. The build is the same; only the order of
summation changed. The last step comes from one position out of 8,160.

## How KLD was measured

- **Reference:** Unsloth's `Qwen3.6-35B-A3B-Q8_0.gguf` (revision
  `a483e9e6cbd5…`), scored by llama.cpp 0.4.0 (commit `5266f24da`) on the CPU.
  Q8_0 itself is ~0.001–0.003 from BF16, well under the gaps measured here.
- **Text:** wikitext-2-raw `wiki.test.raw`, 32 chunks of 512 tokens. The second
  half of each chunk is scored: 8,160 positions.
- **Stowaway installs:** `TinyTitanCLI --kld-base <file>`
  (`sources/TinyTitanCLI/KLDivergence.swift`). It reads the token IDs from
  llama.cpp's file, prefills each chunk, then decodes one token at a time, and
  uses the same arithmetic as llama.cpp.
- **GGUF files:** scored by llama.cpp against the same reference.

```bash
llama-perplexity -m Qwen3.6-35B-A3B-Q8_0.gguf -f wikitext/wikitext-2-raw/wiki.test.raw \
  -c 512 -b 512 --chunks 32 -dev none -ngl 0 --no-repack --load-mode mmap \
  --kl-divergence-base ref-q8-32.bin
~/.tinytitan/bin/TinyTitanCLI --model <install> --kv-bits 8 --kld-base ref-q8-32.bin
```

Two checks on the method:

- The Q4_0 and UD-Q4_K_XL files land where Unsloth's published chart puts them
  (0.0341 against ~0.036, and 0.0117 against ~0.012, read by eye).
- An 8-bit install in Stowaway scores 0.0063 over 3 of 32 chunks, about the gap
  between two different 8-bit formats. The engine adds no measurable loss.

## All builds

The same 8,160 positions for every row. C1 here is the first measurement.

| Model | Engine | Size | Mean KLD (± s.e.) | 99 % | Max | Same top | PPL (ref 5.466) |
|---|---|---|---|---|---|---|---|
| Unsloth UD-Q4_K_XL (GGUF) | llama.cpp | 22.36 GB | 0.0117 ± 0.0004 | 0.128 | 1.51 | 95.64 % | 5.468 |
| **C1: calibrated, BF16 source** | Stowaway | 20.78 GB | **0.0185 ± 0.0005** | 0.213 | 1.42 | 94.40 % | 5.526 |
| C3: calibrated, 8-bit source | Stowaway | ~20.7 GB | 0.0192 ± 0.0006 | 0.208 | 2.01 | 94.42 % | 5.522 |
| Unsloth UD-MLX-4bit | Stowaway | 21.63 GB (with vision) | 0.0224 ± 0.0008 | 0.232 | 3.37 | 94.07 % | 5.524 |
| mlx-community 4bit-DWQ | Stowaway | 20.70 GB | 0.0280 ± 0.0009 | 0.287 | 2.63 | 93.03 % | 5.572 |
| Bartowski Q4_0 (GGUF) | llama.cpp | 20.84 GB | 0.0341 ± 0.0009 | 0.325 | 2.50 | 92.55 % | 5.532 |
| Plain Q4_1, `--pure` (GGUF) | llama.cpp | 21.7 GB | 0.0586 ± 0.0014 | 0.513 | 3.72 | 89.53 % | 5.669 |
| **Original mlx-community 4bit** | Stowaway | 19.55 GB | **0.0746 ± 0.0017** | 0.613 | 4.38 | 87.84 % | 5.715 |

What the table shows:

- **The non-expert weights matter most.** Unsloth's MLX build uses the same plain
  rounding for its experts as the original. All of its 3.3× gain comes from
  keeping everything else at 8 bits.
- **Calibrating the experts removes another 17 %**, or 14 % at 4,096-token
  windows.
- **The source precision hardly matters.** C1 and C3 are within noise.
- **K/V precision makes no difference** to the original: 0.0750 at 16 bits,
  0.0746 at 8.

An independent test (deepsweet/mlx-eval: BF16 reference, mixed text) shows the
same pattern: plain 4-bit to UD-MLX-4bit is 3.0× there.

**Real tasks** (13 October 2026; greedy, thinking off). C1 matches the original or
is slightly ahead, but the difference is not significant. Both models are near
the ceiling of these tests.

| Set | Original | C1 | Only original solved | Only C1 solved | Sign test p |
|---|---|---|---|---|---|
| GSM8K, first 200 of the test split | 186 (93.0 %) | 190 (95.0 %) | 3 | 7 | 0.34 |
| HumanEval, 164 | 154 (93.9 %) | 154 (93.9 %) | 3 | 3 | 1.00 |

## How the calibrated build works

MLX's 4-bit format stores each group of 64 weights as levels 0…15 plus a BF16
scale and bias. Plain rounding takes the scale and bias from the group's minimum
and maximum, and counts every weight equally. But some input columns carry much
larger values than others. llama.cpp's importance matrix records that, per
expert and column.

`tools/calibrated_expert_quant.py` searches each group:

1. Weight each error by `importance · √(mean(x²) + x²)`, as llama.cpp's Q4_K does.
2. Candidate 0 is plain rounding, so no group can end up worse.
3. Try 21 more scales. For each, solve the best scale and bias in closed form,
   round them to BF16, and re-round the levels.
4. Keep the candidate with the lowest weighted error.
5. An expert the calibration text never reached uses its layer's mean importance.

The importance matrix is Unsloth's (`imatrix_unsloth.gguf_file`). It was not made
from wikitext, so the gain is not tuned to the test text.

The output is the Unsloth UD-MLX-4bit snapshot with only its 120 routed-expert
tensors replaced. Every tensor has a lower weighted error than plain rounding,
27.7 % lower on average. A build takes about 30 minutes and about 12.6 GB of
memory, and is deterministic.

## Reproducing the build

Sources, as Hugging Face repositories and revisions:

| What | Repository | Revision |
|---|---|---|
| BF16 weights | `mlx-community/Qwen3.6-35B-A3B-bf16` (70.2 GB) | `04bbe07c3ed2…` |
| Template: all non-expert tensors and config | `unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit` (21.63 GB) | `6700c3e5bdeb…` |
| Importance matrix and Q8_0 reference | `unsloth/Qwen3.6-35B-A3B-GGUF` | `a483e9e6cbd5…` |

```bash
# WORK holds bf16-src/, ud-src/, imatrix/ and ref-q8-32.bin
D=$WORK
python3 tools/calibrated_expert_quant.py check --source $D/bf16-src \
    --imatrix $D/imatrix/imatrix_unsloth.gguf_file --template $D/ud-src --layer 5
python3 tools/calibrated_expert_quant.py build --source $D/bf16-src \
    --template $D/ud-src --imatrix $D/imatrix/imatrix_unsloth.gguf_file \
    --mode calibrated --out $D/build-C1
~/.tinytitan/bin/TinyTitanRepack --input-snapshot $D/build-C1 --model-id qwen3.6-35b-a3b-4bit \
    --output ~/.tinytitan/models/qwen3.6_35B_A3B_4Bit
```

Notes:

- The script needs MLX and, for the importance matrix, llama.cpp's `gguf`
  package (`LLAMA_CPP_GGUF_PY` can point at a checkout's `gguf-py`).
- Keep the model ID `qwen3.6-35b-a3b-4bit`. The tuned settings are chosen by ID,
  and an unknown ID falls back to family defaults, which are slower.
- The importer prints the same source fingerprint for different builds. Do not
  use it to tell builds apart.
- Check each repository's licence before redistributing derived weights.

## Speed

The first C1 install decoded at 8.2 tok/s and took 27.1 s to the first token
(`--ram 9`), because the fast paths covered only 4-bit weights. Three engine
changes fixed most of that. All of them are in the engine today and help every
install with 8-bit non-expert weights:

| Change | Effect on C1 |
|---|---|
| Matrix-unit prefill for 8-bit projections | first token 27.2 → 7.8 s (1,822-token prompt) |
| Expert-cache sizes of 72, 80 and 88 slots | 88 slots instead of 64 at `--ram 9` |
| Vectorized 8-bit decode kernels (`dequant_int8_gemv_vec`, `gdn_in_proj_gemv_i8`) | greedy +6 %, sampled +36 %, and steady from request to request |

`TINYTITAN_INT8_GEMV=affine` turns the last one off. The rest of the gap is
bytes: 8-bit attention reads twice the data, and the kernels run near the memory
bandwidth.

**Smaller layouts** save memory and time but cost quality. Mean KLD at 512-token
windows; speeds are warm, greedy / sampled, and were measured before the
vectorized decode kernels:

| Layout | Resident | Mean KLD | Same top | tok/s |
|---|---|---|---|---|
| C1: attention, shared expert and head at 8 bits | 2.62 GB | 0.0189 | 94.2 % | ~11.8 / 7–10 |
| head at 4 bits | 2.37 GB | 0.0268 | 92.4 % | 12.2 / 9.8 (noisy) |
| attention at 4 bits | 1.98 GB | 0.0464 | 91.4 % | 16.7 / 14.7 |
| attention and shared expert at 4 bits | 1.92 GB | 0.0505 | 90.9 % | 15.9 / 12.5 |

Attention at 4 bits is the only useful middle option. It is still clearly better
than the original (0.0746).

## Tried and dropped

| What | Result | Why |
|---|---|---|
| 4bit-DWQ | 0.0280 | worse than UD-MLX-4bit, and no vision tower |
| UD-MLX-4bit as the final build | 0.0224 | C1 is better |
| C3 (8-bit source) | 0.0192 | a tie; C1 starts from the original weights |
| Head and shared expert at 4 bits | stopped part-way | the head alone costs +42 % KLD and saves little time |
| OptiQ-4bit | not tested | 3 GB larger, level with UD in an independent test, and mixes widths inside one layer's experts |
| Bartowski's importance matrix | not built | optional |

## Limits

- One text. Nothing chat-formatted or code-heavy was scored.
- The standard errors are not paired, although every row scores the same
  positions. C1 against C3 is called a tie for that reason.
- Speeds come from a fanless machine that had been under load for hours. The
  original's 18.5 tok/s and C1's 13.9 are from different sessions.
- UD-Q4_K_XL is still about 1.6× closer to the reference than C1.

The raw logs are at the git tag `pre-cleanup-2026-12-13`, under
`benchmark/results/qwen36-kld-2026-10/`.

The full dated notebook, with every intermediate measurement, is in git: `git show pre-cleanup-2026-12-21:docs/qwen36-4bit-quality-study.md`.
