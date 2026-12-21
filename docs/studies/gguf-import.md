# GGUF import: route, status and results

Goal: install a Hugging Face GGUF of an architecture Stowaway already runs and
serve it, with the file's routed-expert blocks kept byte for byte, so the
experts carry exactly the quantization the GGUF's author made. Many models are
published only as GGUFs, and llama.cpp's K-quants beat plain affine
quantization at the same size, most of all at 3 bits.

```bash
tools/add_gguf.sh https://huggingface.co/<org>/<name>-GGUF          # lists the files, asks
tools/add_model.sh <org>/<name>-GGUF --gguf-file <file>.gguf ...     # the same, via add-model
TinyTitanRepack --input-gguf <file>.gguf --config-dir <original-repo-files> \
  --model-id <id> --output <models>/<folder>                          # the installer step alone
```

**Route: convert at install time.** The installer reads the GGUF and writes a
staged snapshot: routed experts as the GGUF's blocks (declared per tensor as
`gguf_<format>` in `config.json`), every other matrix requantized to 8-bit
group-64 affine, vectors as bf16. The ordinary snapshot import then packs it,
one contiguous read per expert, and removes the staging copy. Running GGUFs
as-is (upstream's route) would need three reads per expert and a separate
decoder of about 37,000 lines.

## Status (2026-12-15)

| Phase | State |
|---|---|
| A. Reader and CPU decoders | Done |
| B. Format: a block scheme per expert tensor | Done |
| C. Metal kernels: decode GEMV and prefill tiles, Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 | Done |
| D. Importer (`qwen35moe`), `tools/add_gguf.sh`, `tools/gguf_check.py` | Done |
| E. First install (bartowski Qwen 3.6 Q3_K_M), KLD against Q8 | Done |
| F. IQ and legacy formats, per-layer stride (Unsloth UD files) | Done |
| G. Qwen4 35B-A3B (`qwen4exp`), its n-gram table kept as shipped | Done (2026-12-03); in `add_model.sh` since 2026-12-14. Results in [qwen4.md](qwen4.md) |
| H. Inkling 2 Mini (`inkling2_loop`), GGUF NVFP4 | Done (2026-11-29) |
| I. Gemma 4 26B-A4B (`gemma4`) | Done (2026-11-30) |
| J. Qwen3.8-Flash-Next 125B (`qwen4exp`) | Name map verified; not installed or tested from a GGUF (see Open) |

### What each part is

- **Reader** (`sources/TinyTitanFormat/GGUF/`, from upstream's 6.x tree,
  Apache-2.0): bounded directory parsing, split sets, CPU decoders for every
  K-quant and the IQ formats, each checked bit for bit against ggml
  (`GGUFDequantVectors.txt`; Q3_K, new here, against gguf-py). It lives in the
  format module so the installer can use it without the runtime.
- **Format.** A routed matrix in GGUF blocks is one sub-tensor (`gate`, `up`,
  `down`: dtype U32, logical shape `[rows, columns]`, no `_scales`/`_biases`;
  the scales are inside the blocks), 16-byte aligned. The manifest's override
  for the tensor names the scheme (`gguf_q3_k`, ...); the runtime refuses a
  layer whose gate and up differ or that declares only some of its three.
  Layers may differ (Q3_K_M widens half the down projections to Q4_K); the
  layout keeps one stride, so narrower layers are padded to the widest.
- **Kernels** (`Metal/Quant/gguf_blocks.metal`, `moe_*_gguf_<format>` in
  `moe.metal`, function constant 122 in `prefill.metal`): every scale in
  these formats covers a multiple of sixteen values, so both the decode GEMV
  (one sixteen-value chunk per lane per step) and the prefill tile loader (one
  chunk per thread) decode chunks. Seventeen formats at first (IQ1_S, IQ1_M
  and NVFP4 followed): Q3_K, Q4_K, Q5_K, Q6_K,
  Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
  IQ4_NL, IQ4_XS. The IQ grids are constant tables generated from gguf-py
  (`tools/gguf-iq-tables.py`, which also checks the CPU decoders' copies).
  The GPU decode is bit-identical to the CPU decoders for all seventeen; both
  MoE phases match a float64 reference to fp16 rounding (~5e-4), as the NVFP4
  kernels do (`GGUFExpertKernelTests`, `PrefillGroupedRoutedMoETests+GGUF`).
- **Per-layer stride.** A layer whose experts are narrower than the widest
  records its own `expertStride` in the layout; each layer's streamer reads
  and caches at its own size, buffers shared across layers size for the
  widest, and the memory planner plans slots at the average
  (`Manifest.cacheExpertStride`). Unsloth's UD-Q3_K_XL has 36 layers at
  1,359,872 bytes, 3 at 1,671,168 and one at 1,835,008: one stride for all
  would have made every expert larger than the 4-bit one.
- **Importer** (`sources/TinyTitanRepack/Core/GGUF/`). llama.cpp's
  `qwen35moe` conventions, each checked tensor by tensor against the C1
  install of the same model: norms are stored as the runtime reads them;
  `ssm_a` is `-exp(A_log)`; the value heads of `attn_qkv`, `attn_gate`,
  `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt`, `ssm_conv1d` (rows) and
  `ssm_out` (columns) are tiled rather than grouped; `attn_q` is already the
  gate-packed `[query; gate]`. After the untiling, conv1d, A_log and dt_bias
  match C1 exactly, the F32 router and shared-expert gate exactly, and every
  quantized matrix differs only by its format's noise (Q8_0 ~1%, Q6_K 2%,
  Q4_K 8%, Q3_K 15%). The MTP layer llama.cpp appends (`blk.40.nextn.*`) is
  left out. The tokenizer, chat template and `config.json` come from the
  original repository (`--base`, the GGUF's `general.base_model`, or the GGUF
  repository's model card).

### First install: bartowski Qwen 3.6 35B-A3B Q3_K_M

File SHA-256 `17350b13...033794f` (17.1 GB), 40 layers: gate/up Q3_K, down
Q3_K on 20 layers and Q4_K on 20. Installed in 3 min 19 s to the external drive as
`qwen3.6_35B_A3B_Q3KM` (17 GB: 14 GB of experts against C1's 18 GB; an expert
read is 1,490,944 bytes, 84% of the 4-bit 1,769,472).

KLD against the Q8 reference (`kld-qwen36/tests-2026-10/ref-q8-c4096.bin`,
4 x 4096 tokens), `TinyTitanCLI --kv-bits 8 --kld-base`, no HotRod:

| Install | Expert bytes | Mean KLD | 99% KLD | Same top | PPL (Q8 5.062) |
|---|---|---|---|---|---|
| C1 (calibrated 4-bit), same day | 100% | 0.0180 | 0.190 | 94.8% | 5.103 |
| **Q3_K_M via this importer** | **84%** | **0.0530** | 0.522 | 90.8% | 5.218 |
| Original MLX 4-bit (2026-11-23) | 100% | 0.073 | | | |

### Second install: Unsloth Qwen 3.6 35B-A3B UD-Q3_K_XL

File SHA-256 `a832b968...b515617` (16.8 GB): gate/up IQ3_XXS, down IQ4_XS on
36 layers and Q5_K/Q6_K on 4. Installed in 4 min 16 s (16 GB; experts average
79% of the 4-bit size). Same KLD harness, and a speed A/B against C1 on the
external drive (fresh server per run, warm start and prompt cache off, kv 8,
`--ram-budget 10G`, 1,822-token prompt, 256 tokens, two interleaved rounds,
75 s cool-down):

| Install | Mean KLD | Same top | PPL | Slots | Warm decode | Warm TTFT |
|---|---|---|---|---|---|---|
| C1 | 0.0180 | 94.8% | 5.103 | 80 | 6.8 / 6.7 tok/s | 18.0 / 18.3 s |
| **UD-Q3_K_XL here** | **0.0389** | 92.2% | 5.154 | 112 | **11.0 / 10.1 tok/s** | **13.0 / 13.0 s** |
| UD-Q3_K_XL in llama.cpp | 0.0389 | 92.2% | 5.163 | | | |

(C1's run also set aside 0.84 GB for its vision encoder.)

### Inkling 2 Mini (Unsloth's GGUFs)

`inkling2_loop` maps tensor by tensor onto the NVFP4 install (checked by
range reads; `GGUFInkling2Map`): `attn_rel_bias` is transposed, the
dynamic-convolution layers' K/V kernels are `static_w` transposed with the
taps reversed, layer L's `attn_res_query` is `attn_queries.(L-1)`, loop layer
6+j's `loop_msg_query` rows go to the two cross-pass tables
(`[q[2j], kv[2j], kv[2j+1], q[2j+1]]`), and `ffn_gate_up_exps` holds each
expert's gate rows then up rows. A layer that is NVFP4 throughout is repacked
losslessly into the vendor layout and runs on the tuned NVFP4 kernels (the
installed files for layers 0-19 are byte-identical to the NVFP4 install's);
other layers keep their blocks, GGUF NVFP4 included (format 18). A matrix's
`.scale` multiplies its output whatever its format: UD-Q3_K_XL requantized
eight layers' gate/up from NVFP4 and kept the scale.

Unsloth's UD-Q4_K_XL, UD-Q4_K_M and UD-IQ4_XS carry the vendor's NVFP4
experts in 20 of 24 layers, like the NVFP4 install; they differ from it only
in layers 20-23 (Q8_0, Q5_K/Q8_0 or a 4-5-bit mix against the install's
4-bit affine). Speed on the external drive (`--ram-budget 10G`, two rounds, warm decode):
all three and the install 2.7-2.9 tok/s with HotRod off and 8.9-10.1 with it
on (budget 2); UD-Q3_K_XL 4.2 and 12.8. Quality was not measured: the files
can only differ in those four layers, which HotRod's own cost outweighs.

### Gemma 4 26B-A4B (Unsloth's GGUFs)

`gemma4` maps tensor by tensor onto the runtime's Gemma schema
(`GGUFGemma4Map`), checked by range-reading Unsloth's UD-Q4_K_XL and Q8_0
against `google/gemma-4-26B-A4B-it` in a sliding layer and a full one: every
norm, the router, its two scales and the layer scalar are bit-identical
(llama.cpp folds no +1 into Gemma 4's norms and no constant into the router
scale), the Q8_0 matrices match at Q8_0 noise with no row reordering, and
`ffn_gate_up_exps` holds each expert's gate rows then up rows in Google's
order. Two conventions differ from the install: `ffn_down_exps.scale` is
Google's `router.per_expert_scale` (llama.cpp scales the down projection's
output, Stowaway the routing weight; the same product), so it installs as the
router tensor rather than as a matrix scale; and `rope_freqs` (64 ones then
1e30, llama.cpp's form of the proportional partial rope over all 512 head
dimensions) is left out because the runtime computes the same rotation. Full
layers carry no `attn_v` (K = V) and the head is tied, as in the checkpoint.
The repacker learned the `gemma4` family for this (config pinned to the one
26B-A4B geometry the runtime implements), and now starts every resident
tensor on a 4-byte boundary: Gemma's 2-byte `layer_scalar` had left half the
layers' projections 2 bytes off, which the 4-bit GEMV tolerates and the 8-bit
one (these installs' resident width) traps on. No runtime change: the GGUF
expert kernels already applied Gemma's GELU and cover its 2816/704 shapes.

Unsloth's files keep the 704-column down projections in 32-value formats:
UD-IQ4_XS is IQ3_S gate/up with IQ4_NL down (one layer IQ4_XS/Q8_0),
UD-Q4_K_S is Q4_K with Q5_0 down (one layer Q8_0 down). Installed on the external drive:
13 GB and 16 GB, each with 2.5 GB of 8-bit resident weights (the MLX 4-bit
install's are 4-bit); a typical expert is 2.8 MB (IQ4_XS) and 3.4 MB (Q4_K_S)
against the MLX install's 3.4 MB.

Quality. Gemma 4 is an instruct model, and on raw wikitext it is out of its
regime: llama.cpp's own Q8_0 scores PPL 23,709 there, and this importer's
Q8_0 against llama.cpp's (same weights) already gives mean KLD 0.53, so small
numeric differences swamp a raw-text comparison. In a chat turn Stowaway and
llama.cpp agree on the same file (UD-IQ4_XS): 99.0% same top token over 604
positions, top-10 KL 0.002 ([parity.md](../contributing/parity.md)). Measured inside the
model's turn of a chat-templated conversation (`TinyTitanBench kvdump` /
`kvscore`, 4,096-token window, the last 1,536 positions scored, 8-bit KV,
HotRod off), against this importer's Q8_0:

| Install | Mean KLD | p99 KLD | Same top |
|---|---|---|---|
| UD-Q4_K_S via this importer | 0.056 | 0.95 | 95.9% |
| UD-IQ4_XS via this importer | 0.130 | 2.12 | 92.1% |
| MLX 4-bit (`mlx-community/gemma-4-26b-a4b-it-4bit`) | 0.657 | 8.07 | 81.8% |

Speed on the external drive (0.7 GB/s; `--ram-budget 10G`, `--no-mmproj`, prompt cache
off, 256 tokens at temperature 0 after a ~3.7k-token prompt, cold then warm
expert cache, two interleaved rounds with 75 s cool-downs):

| Install | Slots | Cold decode | Warm decode | Warm prefill |
|---|---|---|---|---|
| MLX 4-bit | 72 | 9.1 / 9.3 tok/s | 15.5 / 16.1 | 17.4 / 17.6 s |
| UD-IQ4_XS | 72 | 9.3 / 9.3 | 13.9 / 13.9 | 17.6 / 17.6 |
| UD-Q4_K_S | 48 | 5.5 / 5.4 | 6.9 / 6.7 | 18.0 / 18.0 |

IQ4_XS's smaller experts buy back its 1.1 GB larger resident floor (the same
72 slots); warm decode is 12% under the MLX install because the 8-bit
attention, dense MLP and tied head read twice the resident bytes a token.
Q4_K_S's 3.4 MB experts beside that floor land on the 48-slot rung, and on
the external drive the misses dominate; it is the most accurate of the three.

The same test on the internal SSD (2.2 GB/s; installs copied there, receipts
re-issued, same protocol):

| Install | Slots | Cold decode | Warm decode | Prefill |
|---|---|---|---|---|
| MLX 4-bit | 72 | 16.2 / 16.4 tok/s | 20.0 / 19.6 | 17.0 / 17.0 s |
| UD-IQ4_XS | 72 | 13.9 / 13.6 | 16.4 / 16.4 | 17.3 / 17.3 s |
| UD-Q4_K_S | 48 | 10.8 / 10.4 | 12.4 / 12.0 | 17.7 / 17.8 s |

IQ4_XS is 15-16% under the MLX install there (cold and warm), Q4_K_S 35-38%:
with misses cheaper, the 8-bit resident weights' extra bytes a token show
fully, and Q4_K_S still pays for its 48 slots.

Files: `<external drive>/LLMs/kld-gemma4-gguf-2026-11-30` on the maintainer's drive
(the llama.cpp reference, the chat text, the dumps and logs).

## Open

- **Qwen3.8-Flash-Next (`qwen4exp`).** Written before Qwen4's import, which
  has since added IQ4_NL n-gram tables. Every tensor of Unsloth's files maps to the
  install's by name, checked by range-reading one layer of each kind against
  the 4-bit install (vectors exact after the same untiling with 48 value
  heads; norms as stored; `per_layer_token_embd` is the n-gram table). What a
  GGUF changes there: Unsloth's "3-bit" files keep the experts' 640-column
  down projections in 32-value formats (IQ4_NL, Q5_0; Q2_0 on two layers)
  and widen six layers' gate/up to IQ4_XS, so UD-Q3_K_XL's experts are
  56.2 GB against the 4-bit install's 68 GB (UD-IQ3_XXS about 50 GB); four
  layers' gate/up are IQ2_S (2.5 bits). The large saving is the n-gram table:
  28.8 GB as IQ4_NL against the install's 102 GB of fp16. The install's attention and shared experts are
  4-bit (10% off the model); a GGUF's are Q6_K/Q8_0, requantized to 8-bit
  here, which is more precise but about 2.5 GB more resident memory.
- **Native resident blocks.** The resident matrices are requantized to 8-bit
  (near-lossless, ~0.6% added error) because the dense GEMVs read affine only.
- **Other architectures.** Ornith GGUFs are `qwen35moe` too (they need the
  Ornith config as `--base`).
- **MTP head.** `blk.40.nextn.*` could become a draft head.
