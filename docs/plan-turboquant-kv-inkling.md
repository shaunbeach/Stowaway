# Note: TurboQuant K/V for Inkling 2 (not started)

Status: written 2026-11-30, deliberately not built. Step 5 of the plan taken
from the RustingStrata review (`docs/parity.md` came out of step 1). Pick this
up only if Inkling's memory at long context becomes the limit.

## What it is

RustingStrata's `--kv turbo4` (CUDA only; `src/kv_turbo.rs`,
`src/cuda/kernels.cu` around lines 3335-3505 and 3761-3903,
`src/vulkan/shaders/tq.glsl`): each 128-value block of K and V is rotated by a
signed Walsh-Hadamard transform (`D2 H D1`, two fixed random sign vectors),
quantized to 4 (or 3, 2) bits against Lloyd-Max centroids for a Gaussian, and
stored with one fp16 scale per block, `norm / sqrt(sum(centroid^2))` (the
reconstruction-corrected norm; the raw norm shrinks every vector). Attention
rotates Q once, scores and accumulates V in the rotated domain, and
de-rotates the output once. Size: 66 bytes per 128 values at 4 bits (4.125
bits a value), about 28% of fp16.

## Why only Inkling

- Qwen 3.6 / Ornith keep K/V for 10 full-attention layers with 2 KV heads;
  Gemma 4's 25 sliding layers keep a 1,024-token ring (compact rings) and its
  5 full layers 2 KV heads. Their K/V is small already, and 4-bit affine K/V
  (`--kv-bits 4`, groups of 64, 4.5 bits a value) exists for them.
- Inkling 2 stores 16-bit K/V by default (8-bit is opt-in,
  `TINYTITAN_INKLING_KV8=1` with `--kv-bits 8`) and has no 4-bit path. At
  ~80k tokens its K/V is about 2.5 GB at 16-bit and ~1.25 GB at 8-bit;
  turbo4 would be ~0.7 GB, saving ~0.5-0.6 GB over 8-bit on a 16 GB Mac
  (the maintainer's Arc setup runs Inkling at a 122,880-token window).
- It is memory only: the 2026-11-30 K/V study measured no decode speed gain
  from 8-bit K/V, so K/V bandwidth does not limit decode here.

## What building it takes

1. Metal port of the transform: `simd_shuffle_xor` over a 32-lane simdgroup,
   `float4` per lane for 128-value blocks (5 shuffle stages, scale
   `1/sqrt(128)`); sign tables `kTqS1`/`kTqS2` and centroids/midpoints copied
   from `kv_turbo.rs`; a unit test against `kv_turbo.rs`'s reference
   rotation and quantization (fixtures from `tools/gen_tq_fixtures.cpp`).
2. A store kernel beside `kv_cache_quantize_affine` (Inkling's head
   dimension decides the block count) and a `KVCachePrecision` case that the
   manager, the memory budget, the runtime digest and the prompt-cache domain
   all report (see `KVCachePrecision.effective`).
3. Inkling's decode attention reading rotated K/V: rotate Q once per head,
   score and accumulate in the rotated domain, de-rotate once. Split-KV
   chunks combine linearly, so the de-rotation can move into the combine.
4. Prefill: either de-rotate tiles on load or keep prefill on 16-bit and
   convert at the chunk boundary.
5. Quality before anything else: it changes output. Gate it behind a flag,
   measure with `TinyTitanBench kvdump/kvscore` against 16-bit at 16k, 32k
   and 64k (the 8-bit opt-in measured KLD 0.044 / 0.029 / 0.0067 there),
   and decide only then. RustingStrata publishes no quality numbers for it.

Multi-day. Not byte-identical by nature; the golden check stays on the
default (16-bit) path.
