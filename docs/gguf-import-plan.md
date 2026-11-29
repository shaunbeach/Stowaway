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

## Status (2026-11-28)

| Phase | State |
|---|---|
| A. Reader and CPU decoders | Done |
| B. Format: a block scheme per expert tensor | Done |
| C. Metal kernels: decode GEMV and prefill tiles, Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 | Done |
| D. Importer (`qwen35moe`), `tools/add_gguf.sh`, `tools/gguf_check.py` | Done |
| E. First install (bartowski Qwen 3.6 Q3_K_M), KLD against Q8 | Done |
| F. IQ and legacy formats, per-layer stride (Unsloth UD files) | Done |
| G. Qwen3.8 (`qwen4exp`) | Name map verified; install not started (see Open) |
| H. Inkling 2 Mini (`inkling2_loop`), GGUF NVFP4 | Done (2026-11-29) |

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
  chunk per thread) decode chunks. Seventeen formats: Q3_K, Q4_K, Q5_K, Q6_K,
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
Q3_K on 20 layers and Q4_K on 20. Installed in 3 min 19 s to the T7 as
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
T7 (fresh server per run, warm start and prompt cache off, kv 8,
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
4-bit affine). Speed on the T7 (`--ram-budget 10G`, two rounds, warm decode):
all three and the install 2.7-2.9 tok/s with HotRod off and 8.9-10.1 with it
on (budget 2); UD-Q3_K_XL 4.2 and 12.8. Quality was not measured: the files
can only differ in those four layers, which HotRod's own cost outweighs.

## Open

- **Qwen3.8 (`qwen4exp`).** Every tensor of Unsloth's files maps to the
  install's by name, checked by range-reading one layer of each kind against
  the 4-bit install (vectors exact after the same untiling with 48 value
  heads; norms as stored; `per_layer_token_embd` is the n-gram table). What a
  GGUF changes there: Unsloth's "3-bit" files keep the experts' 640-column
  down projections in 32-value formats (IQ4_NL, Q5_0; Q2_0 on two layers)
  and widen six layers' gate/up to IQ4_XS, so UD-Q3_K_XL's experts are
  56.2 GB against the 4-bit install's 68 GB (UD-IQ3_XXS about 50 GB); four
  layers' gate/up are IQ2_S (2.5 bits). The large saving is the n-gram table:
  28.8 GB as IQ4_NL against the install's 102 GB of fp16, which needs the PLE
  gather to read IQ4_NL rows. The install's attention and shared experts are
  4-bit (10% off the model); a GGUF's are Q6_K/Q8_0, requantized to 8-bit
  here, which is more precise but about 2.5 GB more resident memory.
- **Native resident blocks.** The resident matrices are requantized to 8-bit
  (near-lossless, ~0.6% added error) because the dense GEMVs read affine only.
- **Other architectures.** Ornith GGUFs are `qwen35moe` too (they need the
  Ornith config as `--base`); Qwen3.8's `qwen4exp` needs its own name map
  (including the n-gram/PLE table) and a 3-bit file whose experts are K-quants.
- **MTP head.** `blk.40.nextn.*` could become a draft head.
