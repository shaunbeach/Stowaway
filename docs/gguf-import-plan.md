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
  chunk per thread) decode chunks. The GPU decode is bit-identical to the CPU
  decoders for all five formats; both MoE phases match a float64 reference to
  fp16 rounding (~5e-4), as the NVFP4 kernels do (`GGUFExpertKernelTests`,
  `PrefillGroupedRoutedMoETests+GGUF`).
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

## Open

- **IQ formats** (Unsloth's UD files: IQ3_XXS, IQ4_XS, IQ2_*). The CPU
  decoders exist; the kernels need the lookup tables (in constant memory) and
  a chunk decoder each. `tools/gguf_check.py` refuses these files until then.
- **Per-layer stride.** Padding Q3_K layers to the Q4_K stride reads 10% more
  on half the layers; a stride per layer would make an expert read 80% of the
  4-bit size instead of 84%.
- **Native resident blocks.** The resident matrices are requantized to 8-bit
  (near-lossless, ~0.6% added error) because the dense GEMVs read affine only.
- **Other architectures.** Ornith GGUFs are `qwen35moe` too (they need the
  Ornith config as `--base`); Qwen3.8's `qwen4exp` needs its own name map
  (including the n-gram/PLE table) and a 3-bit file whose experts are K-quants.
- **MTP head.** `blk.40.nextn.*` could become a draft head.
