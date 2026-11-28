# GGUF import: plan and status

Goal: install a Hugging Face GGUF of an architecture Stowaway already runs
(`tools/add_model.sh <hf-url>`) and serve it, with the file's quantized blocks
kept byte for byte, so quality is exactly what the GGUF's author made. Many
models are published only as GGUFs, and llama.cpp's K-quants and IQ formats
beat plain affine quantization at the same size, most of all at 3 bits.

**Route: convert at install time.** The installer reads the GGUF and rewrites
each routed expert into Stowaway's layout, one contiguous read per expert,
without re-quantizing. Running GGUFs as-is (upstream's route) would need three
reads per expert and a separate decoder of about 37,000 lines.

## Status

| Phase | State |
|---|---|
| A. Reader and CPU decoders | **Done** (2026-11-28) |
| B. Format: a block scheme per tensor, per-layer expert sizes | Not started |
| C. Metal kernels: expert GEMV (decode) and GEMM (prefill) per block format | Not started |
| D. Importer: name maps per architecture, expert repacking, resident weights | Not started |
| E. Runtime wiring, first install, golden and KLD | Not started |

### A. What exists

`sources/TinyTitan/Infrastructure/ModelIO/GGUF/` (ported from upstream's
6.x tree, Apache-2.0):
- `GGUFReader`, `GGUFSplitModel`: bounded directory parsing, split sets
  (`-00001-of-0000N`), tensor offsets checked against the file; `GGUFType` is
  GGML's type table with block geometry.
- `GGUFDequant`: CPU reference decoders for Q2_K, **Q3_K** (new here; upstream
  had none), Q4_K, Q5_K, Q6_K, Q8_0, Q2_0, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS, IQ4_NL, IQ4_XS, NVFP4, MXFP4. Each is checked bit for bit against
  ggml's own decoder (`GGUFDequantVectors.txt`; Q3_K's vectors come from
  gguf-py, which matches ggml on the five types they share).
- `GGUFExpertLayout`: where an expert's gate/up/down rows sit in the stacked
  `ffn_*_exps` tensors.
- `GGUFRealFileTests` (opt-in, `TINYTITAN_GGUF_FILES=a.gguf:b.gguf`): read
  LFM3-1.7B Q8_0, GLM-OCR Q8_0 and two vision packs (BF16, F16) end to end.

Not yet decoded: Q4_0/Q4_1/Q5_0/Q5_1 (legacy), IQ3_S, IQ1_M, TQ1_0/TQ2_0.

## Next phases

**B. Format.** The manifest gains a block scheme per tensor (today: affine
4/8-bit or NVFP4 per role) and the packed-experts layout a stride per layer:
Q3_K_M and Unsloth's UD files give some layers' experts a wider format.

**C. Kernels.** Port `gguf_block_decoders.metal`, `gguf_gemv_ids.metal`
(expert GEMV by id) and `gguf_gemm_tiled.metal` (prefill), each checked against
the CPU decoders. Order: Q4_K, Q5_K, Q6_K, Q8_0, Q3_K (Q3_K kernels are new),
then the IQ formats Unsloth uses at 2-3 bits.

**D. Importer.** `TinyTitanRepack --input-gguf`: a tensor-name map per
architecture (`qwen35moe` for Qwen 3.5/3.6/Ornith first; Qwen3.8's `qwen4exp`
later, including its n-gram/PLE table), routed experts repacked with their
blocks intact. Resident weights (attention, GDN, shared experts, head; ~1.3 GB
for the 35B models) are first converted to Stowaway's 8-bit affine format
(near-lossless, not exact), so phase C only needs expert kernels; native
blocks for them can follow. The tokenizer comes from the original repository.

**E. First install.** Qwen 3.6 35B-A3B at Q3_K_M (or UD-Q3_K_XL), about
17 GB, on the T7, with a golden baseline and a KLD comparison against the
calibrated C1. Downloading it is a separate job the user starts. Then a true
3-bit Qwen3.8 GGUF (check its tensor list first: Unsloth's "IQ3_XXS" puts most
gate/up experts at IQ2_S, about 2.5 bits).

Open questions: the decode speed of K-quant GEMV against the 4-bit fast path
(this Mac is SSD-bound, so fewer bytes should win, unmeasured); IQ lookup
tables in threadgroup memory; HotRod with mixed per-layer formats.
