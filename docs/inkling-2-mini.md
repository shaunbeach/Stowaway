# Inkling 2 Mini

Notes on [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
in Stowaway, as of 2026-11-23: what runs, how it was built, what it measures
on the 16 GB M4 Air, and what was tried and left out.

## Status

| Part | State |
|---|---|
| Text chat (prefill, decode, long context) | works |
| Chat template, thinking | works; "thinking off" sends effort level 0, and the model still writes a short thinking section, which the server returns as reasoning |
| Tool calls | template and reply parser wired in; not yet exercised in a live tool-calling session |
| HotRod (`--hotrod`) | works; budget picked per build (below) |
| Vision | **not supported**. The engine runs Qwen3-VL, MiniCPM-V and Gemma vision towers only. An Inkling mmproj is found, rejected (`projector type …`) and the model is served text-only. Reference for a port: llama.cpp `tools/mtmd/models/inkling2.cpp` |
| DSpark draft (`mtp.safetensors`) | **not used**; the converter drops it. See *Speculative decoding* |

Golden targets: `inkling-mixed` (the mixed build) and `inkling-4` (the
all-4-bit build). Both install as `inkling-2-mini_4Bit`, so check the one that
is installed.

## The model, briefly

24 physical layers: a prelude (0-5), a core (6-17) run three times per token
with per-pass low-rank controllers, and a coda (18-23): 48 layer visits and 48
KV caches. Residuals are block attention-residual mixes. Attention uses
factorized projections, short convolutions on K, V, the attention output and
the MLP, a relative-position bias, learned sinks, a sigmoid output gate, q/k L2
clips and log-length scaling on full-attention layers; sliding layers see 1,024
tokens. 128 experts per layer, top 8, sigmoid router with a selection bias and
route scale 8. Final logit softcap 30.

The vendor checkpoint stores experts as NVFP4 (layers 0-19) and MXFP8 (20-23),
the rest as BF16. Stowaway converts everything to affine groups of 64.

## Builds

```bash
python3 tools/prepare_inkling2.py --bits 4 --dense-bits 8 --output <snapshot>
TinyTitanRepack --input-snapshot <snapshot> --model-id inkling-2-mini --output <install>
```

`--bits` is the experts' width, `--dense-bits` the attention projections,
embedding and output head (default: the same). Quality is the mean KL
divergence from an 8-bit build (the reference), teacher-forced over 320
positions each of prose and code after 2.3k/3.5k-token prompts:

| Build | Size | KL prose / code | Decode at 3.7k, HotRod off |
|---|---|---|---|
| all 4-bit | 14 GB | 0.037 / 0.033 | 4.7-5.1 tok/s |
| **mixed** (4-bit experts, 8-bit rest) | 15 GB | **0.018 / 0.017** | 4.1-4.2 tok/s |

The mixed build reads about 0.95 GB more per token (attention 0.75 → 1.5 GB,
head 0.26 → 0.46 GB), which accounts for its slower decode: no kernel,
pinning or swap cause was found. It is the daily install.

## HotRod on Inkling

HotRod replaces an uncached expert with the best cached one when
`routing weight × logit gap ≤ budget`, never at rank 0, in decode only. With
`--hotrod` alone the budget follows the build: **1** on the mixed build,
**0.25** on all-4-bit. `--hotrod-budget` overrides it.

| Setup | KL prose / code vs 8-bit | Decode at 3.7k |
|---|---|---|
| all 4-bit, budget 0.25 | 0.044 / 0.030 | 7.0-8.1 tok/s (before the wait fix) |
| **mixed, budget 1** (daily) | **0.026 / 0.022** | 9.6-9.8 tok/s (after the wait and staged-commit fixes below) |

HotRod output is not reproducible run to run: a finished prefetch counts as
cached, so which expert stands in depends on I/O timing. Compare outputs with
HotRod off.

## Speed work

Measured on the internal drive with a 3,682-token prompt.

- **Prefill**: about 56 s at the start, 24-25 s now (tiled flash attention,
  batched controller and dynamic-tap kernels, MPP projections for the mixed
  widths).
- **Decode attention**: split-K across the context, 4.09 → 4.56 tok/s at 3.7k
  and 3.36 → 3.92 at 12k (all-4-bit, HotRod off).
- **The router wait** (`CompletionSpinner`): each of the 48 visits makes the
  CPU read the router before it can send the layer's experts, and Inkling has
  no shared expert to fill that gap. Waking on a GPU-signalled event instead
  of `waitUntilCompleted`: +10% (HotRod off) and +13% (HotRod on), output
  identical. `TINYTITAN_DECODE_WAIT=block` restores the old wait.

- **Staged commits**: each layer's attention side (~40 kernels) was encoded
  into one command buffer and committed at the end. Committing it at seven
  stage boundaries lets the GPU start while the rest is still being encoded;
  the same work then took ~55 instead of ~97 ms of GPU-busy time a token.
  +28% (code prompt) and +33% (3.7k) with HotRod, +8% without, output
  identical. `TINYTITAN_INKLING_STAGED_COMMITS=0` restores the single buffer.

- **Fused controllers** (upstream TinyTitan's `control_down` idea): each of
  the ~96 loop controllers a token went from five dispatches to two, written
  to be bit-identical. +8% with HotRod off; neutral with HotRod on, where GPU
  time is no longer the limit. `TINYTITAN_INKLING_FUSED_CONTROLLER=0`
  restores the five.

Where a decode token goes now (mixed, HotRod 1, 3.7k), timed stage by stage
(`TINYTITAN_KERNEL_SPLIT=1 TINYTITAN_KERNEL_STATS=1`), GPU ms a token:

| Stage | ms |
|---|---|
| experts, gate/up (phase 1) + cached-hit pass | 17.2 |
| q / r / gate projections | 11.0 |
| experts, down + weighted sum (phase 2) | 6.7 |
| attention-side controllers, depth mix, norms | 4.8 |
| output projection | 4.0 |
| attention (split-K) | 3.8 |
| MLP-side convolution, depth mix, controllers | 3.4 |
| k / v projections | 3.0 |
| K/V convolutions and cache store | 2.2 |
| router and next-layer guess | 1.8 |

About 58 ms plus ~5 ms for the head, against ~105 ms a token of wall time;
the rest is SSD reads for missed experts and ~200 µs a visit of CPU planning
and command submission. The large weight readers already run at roughly
70-90 GB/s; the small-op stages (controllers, mixes, convolutions, router,
~12 ms) are where upstream TinyTitan's Inkling fusions apply. A buffer parked
on a CPU-signalled event starts no sooner than a fresh commit (185 vs 192 µs),
so removing the per-visit CPU step needs expert selection on the GPU.

## Tried and left out

**Speculative decoding (the bundled DSpark draft).** The 3-layer draft was
replayed in Python (vLLM's `vllm/models/inkling2/nvidia/dspark.py`) over
Inkling's own hidden states: it accepts 2.24 of 7 drafted tokens on code and
1.10 on prose (2.75 / 2.09 tokens per verify pass). Verifying 8 tokens touches
3.3x the experts of one. Stowaway's batched prefill path is far too slow as a
verifier (2/4/8 tokens: 624 / 1,013 / 1,425 ms against 140 ms for a decode
step), and a purpose-built multi-token decode path would gain 1.2-1.5x at best,
greedy only. Parked.

**Strata-HotRod's learned look-ahead and read-ahead policies** (interleaved
A/B, two rounds, mixed + HotRod 1):

| Idea | Result |
|---|---|
| online low-rank correction to the router's guess (offline replay) | under 1% more of the must-read experts guessed; the plain guess already covers 91% of misses in its top 8 |
| read only guesses a stand-in would not serve | 3-7% slower: the skipped reads were warming the cache for later passes and tokens |
| 2 or 3 reads per layer | 2-20% slower: reads queue and arrive late |
| reading two visits ahead | +5% on a short prompt, -2% at 3.7k |

The prefetch stays at one read, one visit ahead.

## Open

- Vision (port the encoder).
- Native NVFP4 experts: the vendor's exact expert weights at the same size
  (4.5 bits a weight, like affine groups of 64), so a quality gain, not a
  speed one.
- Upstream TinyTitan's remaining small-op fusions (depth mix with its norm,
  K/V finish, residual inside the post-convolution): ~1-2 ms of GPU a token
  each, which only shows with HotRod off. With HotRod on a ~108 ms token is
  ~62 ms GPU, ~25 ms waiting on SSD reads for missed experts and ~18 ms of
  per-layer CPU planning and encoding (164 µs of encoding a visit, one
  compute encoder per dispatch).
- `golden-baseline.sh --server inkling-mixed` reports a mismatch that is only
  presentation: the server returns the thinking as reasoning, the CLI prints it.
- HotRod reproducibility (stand-ins chosen only from the cache as it stood
  when the layer began).
