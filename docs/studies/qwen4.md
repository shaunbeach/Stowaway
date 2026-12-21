# Qwen4 35B-A3B on Stowaway

The lab notebook for Qwen4: what was done to make it fast on the 16 GB M4 Air,
what each step measured, and how to go back. Sections are dated and kept as
written, so a later one can supersede an earlier one; the current setup comes
first. To install the model, see [models.md](../guides/models.md#qwen4-35b-a3b).
Measurements follow AGENTS.md's protocol unless a line
says otherwise: interleaved arms, 75 s cool-down, two rounds, `/bin/bash`,
`--ram 10`, KV 8-bit, prompt cache off, temperature 0.

## The setups in use (2026-12-13)

The daily entry is now **`Qwen4-35B-A3B-hotrod-04`**: UD-Q4_K_M, `--ram 11.2
--prompt-cache-ram 0 --hotrod-budget 0.04 --no-mmproj`, thinking high, 88
slots, `TINYTITAN_ELASTIC_SLOTS=1`. Alongside it the client offers the same
setup with HotRod off and at 0.02, Vision (now at budget 0.02) and Precise.
The hybrid build was retired the same day (see [Installs](#installs)). Why 0.04: "HotRod budget
and the Q8_0 n-gram table at 88 slots (2026-12-13)" below.

Since 2026-12-16 the embedding table (515 MiB) stays on disk and a step reads
only its token's row, so the same `--ram 11.2` plans **96 slots** instead of 88
(11.02 GB planned against 10.93), and Vision plans 88 at `--ram 11.3` (80 at
11.2, 70 MB short). Two interleaved rounds of the same chats: replies 17.00 to
17.21 tok/s (+1.2%), a 37,629-token prompt unchanged (204.6 s and 204.8 s),
output byte-identical. Any model with a separate output head does the same;
`TINYTITAN_EMBED_IN_RAM=1` keeps the table resident, and an MTP adapter or a
DFlash drafter does too, since both read the whole table.

### As of 2026-12-06

What the client starts, each through this checkout's launcher and build (port
8081) with `--client server --answers default
--concurrency 1`, KV 8-bit. Every entry has the expert slots resident through
the model's residency set, on by default since 75838661
(`TINYTITAN_RESIDENCY_SET=0` turns it off), and queues an awake buffer behind
each router wait, on by default since db74ef76 (`TINYTITAN_DECODE_AWAKE=0`
turns it off; see "The GPU's clock state" below). Slots are what each entry's
`ram target` line planned when started exactly as configured (5f137269):

| Entry | Install | Launcher arguments | HotRod | Images | Slots | Planned |
|---|---|---|---|---|---|---|
| Vision | UD-Q4_K_M | `--ram 11.2 --prompt-cache-ram 0 --hotrod-budget 0.05`, thinking high | 0.05 | yes | 80 | 11.12 GB |
| Coder | UD-Q4_K_M | `--ram 11.2 --prompt-cache-ram 0 --hotrod-budget 0.02 --no-mmproj`, thinking high | 0.02 | no | 88 | 10.87 GB |
| Chat | hybrid | `--ram 11 --prompt-cache-ram 0 --hotrod-budget 0.05 --no-mmproj`, thinking low | 0.05 | no | 96 | 10.57 GB |
| Precise | UD-Q4_K_M | `--ram 11 --no-mmproj`, thinking high | off | no | 80 | 10.78 GB |

The default, UD-Q4_K_M with HotRod 0.05 at 80 slots, is the Vision entry.
`--prompt-cache-ram 0` drops only the prompt cache's RAM tier; the next turn
of the same conversation still continues from the engine's own K/V. Since
2026-12-14 a Qwen4 snapshot also carries the sparse indexer's keys and the
n-gram block's state, so a conversation resumes from
`~/.tinytitan/prompt-cache` after an idle unload instead of being read again
(~64 MB plus ~14 KB a token on the SSD, written once the session has been
quiet for 20 s or as the model unloads). With the opt-in DFlash drafter it
still resumes only from the live K/V: the drafter's context is not saved.
`--ram 11.2` is above the launcher's 10 GB recommendation (it says so at
start); the Vision setup peaked at 11.0-11.2 GB.

- **Chat is back at the 96 slots of 2026-12-05 through
  `--prompt-cache-ram 0`** (2026-12-06). Counting the indexer's key caches in
  `--ram` since 9456f987 (the plan's `kv=` went from 0.39 to 0.49 GB) had
  brought it down to 88 slots at 10.48 GB with the 0.5 GB prompt-cache RAM
  tier; without that tier the same `--ram 11` plans 96 slots at 10.57 GB.
- **Code decode with the projector loaded is slower than without it at the
  same 80 slots**, with the same hits and bytes read: 12.0-13.7 tok/s over
  six runs of the Vision setup on 2026-12-06 (residency set on) against 14.8
  (`--ram-budget 10.5G --no-mmproj`, the same morning), while the document
  prompt is about the same (14.3-14.9 / 16.8-17.2 tok/s cold / warm against
  14.4 / 16.6).
  The GPU's clock state explains it (2026-12-07): the code prompt's short
  prefill leaves the GPU in a low performance state (mean P6-7 of 15) for
  the whole decode, where a long document's prefill takes it to the top. The
  awake buffer, on by default since db74ef76, lifts the Vision setup's code
  decode from 13.18 to 14.94 tok/s (mean P-state 6.9 -> 13.0), level with
  the 14.8 measured without the projector; the projector's memory was not
  the cause. Code work belongs on the Coder entry in any case.

Vision setup on the cleanup build (5f137269), `tools/speed-check.sh`, the
server at the same plan with the prompt cache off, 2 interleaved rounds against
75838661: cold / warm / code 14.68 / 17.15 / 13.47 tok/s (75838661: 14.76 /
17.20 / 13.06), prefill 12.0 s / 8.7 s / 3.6 s, hit rate 0.952 / 0.991 /
0.937, peak 10.9-11.0 GB.

## Installs

| Install (model ID) | Experts | Residents | Size on the internal drive |
|---|---|---|---|
| `qwen4-35b-a3b-ud-q4_k_m` | Unsloth UD-Q4_K_M: IQ4_XS gate/up, Q5_K down, Q5_K/Q6_K in the last layers (~5.0 bits a weight, 1.97 MB an expert on average) | 8-bit affine | 32.4 GB, holds the 11.5 GB IQ4_NL n-gram table |
| hybrid, `qwen4-35b-a3b-ud-q4_k_m_r4` | the GGUF install's, byte for byte (hard-linked) | 4-bit affine, imatrix-calibrated; embedding, LM head, routers 8-bit | ~1.5 GB of its own |
| C1-style, `qwen4-35b-a3b` (deleted) | 4-bit affine, imatrix-calibrated (1.77 MB) | 8-bit affine | 20 GB |
| res4, `qwen4-35b-a3b-q4_res4` (deleted) | the C1-style build's (hard-linked) | as the hybrid | ~2.5 GB of its own |

The hybrid was moved to the external drive and then deleted on 2026-12-13
(worse KLD than UD-Q4_K_M at every HotRod budget for ~10% more warm speed);
its snapshot below can rebuild it.

The hybrid reads the GGUF install's n-gram table through
`ngram_table.location` (same SHA-256), and its expert files are hard links to
the GGUF install's, so deleting either keeps the other whole. Its snapshot,
`<external drive>/LLMs/gguf/qwen4-35b-a3b/snap-hyb`, is the backup (reinstall:
`TinyTitanRepack --input-snapshot`, ~10 minutes).

The C1-style and res4 builds lost to these two on both quality and speed and
were deleted on 2026-12-04 with their snapshots; the commands below rebuild
them from `qwen-src` (the BF16 release, kept on the external drive with the Q8_0
reference and its logits).

## Quality

Mean KLD against Unsloth's Q8_0 (llama.cpp logits, WikiText-2, 4 chunks of
4,096 tokens, 8,188 scored positions; `TinyTitanCLI --kld-base`). The Q8_0
reference itself: PPL 5.622.

| Build | HotRod | mean KLD | same top | PPL |
|---|---|---|---|---|
| GGUF UD-Q4_K_M | off | **0.040** | 92.2% | 5.621 |
| C1-style | off | 0.063 | 91.0% | 5.654 |
| hybrid | off | 0.106 | 87.2% | 5.667 |
| res4 | off | 0.124 | 86.9% | 5.715 |
| GGUF UD-Q4_K_M | budget 0.05 | 0.097 | 88.5% | 5.700 |
| GGUF UD-Q4_K_M | unbounded | 0.170 | 85.1% | 5.916 |
| hybrid | budget 0.05 | 0.153 | 84.6% | 5.793 |
| hybrid | unbounded | 0.234 | 82.2% | 6.093 |

What this says:

- **The C1 recipe does not beat Unsloth's GGUF here.** On Qwen 3.6 the
  calibrated build was compared with a plain MLX 4-bit build (0.018 against
  0.073). Unsloth's UD-Q4_K_M is itself imatrix-calibrated and spends ~0.5
  bits a weight more on the experts (5-bit down projections, larger quants in
  the last layers) than 4-bit affine with bf16 scales can. Affine experts are
  4 or 8 bits, one width for all three roles, so matching it would need 5-bit
  affine kernels.
- **4-bit residents cost about +0.065 KLD** on either set of experts, even
  calibrated (the search cut each tensor's weighted error by a median 29%).
- **HotRod is the largest quality cost.** Unbounded (every family's default
  but Inkling's) takes the GGUF install from 0.040 to 0.170. Budget 0.05
  (`--hotrod-budget 0.05`: a missing pick at router rank 1 or later is
  replaced by the resident expert with the highest router logit only when
  its routing weight times the logit gap is at most 0.05; `HotRodPlan.swift`)
  halves that, as it did on Qwen 3.6 C1.

## Speed

Server, current build (fused gates off in this run; they add ~1%), 1,833-token
document cold then warm, and a code prompt, 256 tokens each, 2 interleaved
rounds with 75 s cool-down, commit a90d8811:

| Build | HotRod | tok/s doc warm / cold / code | prefill, cold doc |
|---|---|---|---|
| GGUF | off | 10.8-10.9 / 9.3-9.4 / 5.7 | 13.2 s |
| GGUF | budget 0.05 | 14.9 / 13.8-13.9 / 13.2-13.7 | 13.3 s |
| GGUF | unbounded | 15.2 / 14.8-14.9 / 15.0 | 13.1 s |
| hybrid | off | 13.9 / 11.5-11.6 / 7.4-7.5 | 12.5 s |
| hybrid | budget 0.05 | 17.8 / 16.3 / 15.4-15.6 | 12.5-12.8 s |
| hybrid | unbounded | 18.2 / 17.6 / 18.1-18.2 | 12.5 s |

C1-style, earlier run under the family-default profile (commit 9647811c):
HotRod on 16.2-16.7, off 11.2-12.9 (code 7.7). The hybrid at budget 0.05 is
both better (0.153 against 0.170) and faster (16.3-17.8 against 14.9-15.2)
than the GGUF install under today's default (unbounded).

### Where the time goes

With HotRod the expert hit rate is 99.7% and exposed I/O under 1 ms, so a
token is GPU-bound. Per role on the C1-style build (`TINYTITAN_KERNEL_STATS=1`,
ms per token): GDN in_proj 9.1, routed experts 8.0, LM head 5.3, GDN out_proj
3.4, hyper-connection reads 6.4, QSA q/k/v + o 4.0, shared expert 2.3, the
rest ~6. Almost all of it is reading resident weights, which is why 4-bit
residents buy ~20%. The next ~2.6 ms would be a 4-bit LM head; not tried.

## Building the hybrid

```bash
D=$EXT/LLMs/gguf/qwen4-35b-a3b   # EXT: a folder on the external drive
# 1. calibrated 4-bit residents (the experts are reused, not quantized again)
python3.13 benchmark/prepare_qwen4_calibrated.py --source $D/qwen-src --tokenizer $D/config-dir \
  --ngram-from <install with the table> --imatrix $D/imatrix_unsloth.gguf_file \
  --experts-from $D/snap-c1 --resident-bits 4 --out $D/snap-r4
# 2. the GGUF as a snapshot, without installing it
TinyTitanRepack --input-gguf $D/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --config-dir $D/config-dir --snapshot-only --output $D/snap-gguf
# 3. merge and install
python3 benchmark/merge_qwen4_snapshot.py --experts-from $D/snap-gguf --residents-from $D/snap-r4 --out $D/snap-hyb
TinyTitanRepack --input-snapshot $D/snap-hyb --model-id qwen4-35b-a3b-ud-q4_k_m_r4 --output <install>
```

`--experts-from` needs some finished snapshot's experts only to skip the
40-minute expert search; with `--imatrix` alone the script searches them.

## Model ID

A build is tuned by its profile row, found from the model ID. The C1-style
build first ran as `qwen4-35b-a3b-c1`, which no row matches (12 GiB budget,
cache unwired, no prefill chunk); it was re-imported as `qwen4-35b-a3b`, the
convention for a calibrated build. `qwen4-35b-a3b-ud-q4_k_m_r4` and
`qwen4-35b-a3b-q4_res4` reach the row through the quant-suffix rule.

## Images

Qwen4 reads images through Unsloth's `mmproj-F16.gguf` (revision 85a51187,
SHA-256 `3805de49…7ac6`, 0.9 GB), linked as `~/.tinytitan/mmproj/<model ID>.gguf` for both installs. Its
tower is a `qwen3vl_merger` with Qwen 3.6's geometry (27 blocks of 1152, patch
16, merge 2, 2048 out, no deepstack), so the existing encoder loads it; the
weights are Qwen4's own.

What the text side needed (Transformers' `qwen4_moe` is the reference):

- The image rows replace the token embedding before it is widened into the
  four hyper-connection streams, which the prefill already did.
- The n-gram table hashes the placeholder ids at image positions, which it
  already did: the reference takes the ids before the image scatter.
- The sparse-attention indexer turns with the attention's interleaved mRoPE:
  its query rows take each row's (t, h, w) position, a pooled block takes its
  first member's, and after an image every 1-D position adds the slot's
  offset. `QSAIndexer.RopePositions` carries both.

Checked on the GGUF install against llama.cpp (same GGUF and mmproj, greedy,
`--image-min-tokens 64` so both size images natively): the same prompt token
counts (349 / 496 / 153) and the same facts on three images (shapes, colors and
`HARBOR 7319`; five bars in order; a photo), at 10-17 s against llama.cpp's
77-125 s. Correct with ~3,000 tokens of text before or after the image (4.9k
tokens, past the indexer's 2,051-key window) and on a follow-up turn that
reuses the cached image prompt. The hybrid with `--hotrod-budget 0.05` passes
the same checks but once answered a photo description in Chinese.

Stowaway's default scales small images up to 1,024 tokens
(`--image-min-tokens`), as it does for Qwen 3.6, because the tower misreads
fine text below that.

## Indexer rope width

The indexer's heads are 128 wide; rope turned all 128 dims. Transformers'
`qwen4_exp` and `qwen4_moe` rotate only the attention's rotary width (256 x
0.25 = 64) and pass the rest through, as llama.cpp's `qwen4exp` does. Fixed in
f7131b5f. Output changes only once a query sees more than 2,051 keys; KLD
against the Q8_0 (4 x 4,096 tokens, GGUF, HotRod off) went from 0.0401 to
**0.0367**, same top 92.20% to 92.54%, each chunk lower. The KLD table above
was measured before it. The qwen4-4 longdoc golden (~8k tokens) changes with
it; the other three prompts stay identical. Qwen3.8 Flash-Next shares the code
and the reference rule but is not installed, so it is untested.

## Decode overheads (2026-12-04)

Six suggested changes, each checked against the code, built behind a switch and
measured on the GGUF install. Server, 1,833-token document cold then warm and
a code prompt, 256 tokens each, temperature 0, `--ram-budget 10G`, 2
interleaved rounds with 75 s cool-down, `TINYTITAN_KERNEL_STATS=1` in every
arm. With HotRod off every arm's output was byte-identical; with HotRod the
text differs run to run by design, so the code prompt varies by about 5%.

| Change | Switch (default) | HotRod 0.05: cold / warm / code tok/s | HotRod off | Verdict |
|---|---|---|---|---|
| before (all switches off) | | 13.53 / 14.58 / 12.80 | 8.55 / 9.99 / 5.12 | |
| GDN bf16 a/b in the fused 8-bit projection | `TINYTITAN_GDN_AB_FUSED` (on) | within noise; GDN in_proj GPU 9.1 -> 8.35 ms a token | identical | kept: 30 dispatches instead of 120, bit-identical |
| Spinner for the router and head waits | `TINYTITAN_DECODE_WAIT` (spin on Qwen4) | warm +2%, code +2% | within noise | kept |
| n-gram gather overlaps layer 0 | `TINYTITAN_PLE_GATHER` (async) | gather 0.55 -> 0.01 ms a token, wall +0.5% | same | kept |
| Coarse staged commits | `TINYTITAN_DECODE_STAGES` (coarse under HotRod) | 13.91 / 15.72 / 13.34 against 13.50 / 14.83 / ~12.95 | -15% (code 8.19 -> 6.91) | kept under HotRod only |
| Early-heavy slot layout | `TINYTITAN_SLOT_LAYOUT` (uniform) | within noise | -0 to -3%; hit rate unchanged (code 0.7280 vs 0.7283) | not enabled |
| HotRod budget 0.05 by default | `--hotrod-budget` | KLD 0.0938 (unbounded was 0.170) | n/a | kept; `--hotrod-budget 1e30` is the old Max |

Final defaults (commit 00612ba4) against the old behaviour under plain
`--hotrod`, 2 interleaved rounds: warm document 14.27 -> 15.57 tok/s (+9%),
cold 13.37 -> 13.61 (+2%), code 12.57 -> 13.17 (+5%). KLD (measured with the
first coarse set, without the attention output boundary; HotRod text depends
on timing, not on where buffers are split): HotRod off 0.0367 (unchanged),
budget 0.05 0.0938. Warm document, per token: decode GPU 50.4 -> 49.7 ms, wall
60.3 -> 56.3 ms, GPU wait 49.3 -> 46.1 ms, so the GPU idles ~11% of a token
instead of ~16%.

What the measurements said about each idea:

- **Coarse commits help only when nearly every expert is cached.** Under
  HotRod (98.5% hits on the warm document) fewer, larger command buffers cut
  the GPU's idle gaps. With misses the same sets lose: HotRod off, code prompt
  (73% hits), 8.19 tok/s at every boundary against 6.91 coarse and 7.56 with
  the tail's boundaries added. The coarse set is the layer's first piece, the
  attention core and output, and the routed phase 1.
- **The tail's commit points are not free to drop on their own.** They commit
  part of the tail buffer before the attention buffer's own final commit, so a
  set that keeps them but not the attention output (`gdn.outproj`,
  `qsa.oproj`) let the GPU read the attention output before it was written:
  different text, with HotRod off. The switch takes presets for that reason.
- **The spinner gains less than the ~4.5 ms the wake-ups add up to,** because
  the shared expert already runs on the GPU during the router wait. Under the
  spinner the head is queued behind the last routed command, one wake-up a
  token instead of two.
- **The a/b fusion is real GPU time (-0.7 ms a token)** but does not show in
  wall time beyond noise; it is bit-identical and stays.
- **Early-heavy changed nothing here.** The claimed cache-hit win on code
  prompts was not reproduced (hit rates equal to four places).
- **Largest gap left:** the GPU idles ~10.6 ms a token between the shared
  expert and the routed MoE, while the CPU reads the router and plans the
  experts.

## Tier 2: kernels and prefill (2026-12-04/05)

Thirteen suggestions from a second list, each checked against the code, built
behind a switch and measured on the GGUF install. Tier 1 is 13ded259 (tag
`qwen4-pre-tier2`), built in a worktree; tier 2 is b0bcf47f. Server,
1,833-token document cold then warm and a code prompt, 256 tokens each,
temperature 0, `--ram-budget 10G`, arms interleaved with 120 s cool-down.
Kernel times are `TINYTITAN_KERNEL_STATS=1 TINYTITAN_KERNEL_SPLIT=1`, GPU ms a
token on the warm document under HotRod, two runs each.

| Suggestion | What the code showed | Result | Verdict |
|---|---|---|---|
| bf16 inject, so the write gate fuses | true: the GGUF inject is bf16 and never fused | attention write 1.79 -> 1.37 ms, MLP write (in moe_phase2) -0.17 | kept, bit-identical |
| phase-1 occupancy, the norm rebuilt per threadgroup | true | 2 rows a simdgroup and a one-pass norm: entry reads 3.22 / 3.32 -> 2.97 / 3.02; 4 rows and 8 passes were 11-13% slower | kept, bit-identical |
| inject recomputing its GEMV in 32 threadgroups | partly | one element a thread 1.36-1.38, four 1.38-1.42 | kept |
| phase 2: more than 2 lanes a row, wider loads | | 2 passes a simdgroup best of 1, 2, 4 | kept |
| vectorize the int8 kernels | the main GEMVs already use `dequant_int8_gemv_vec`; only the shared expert's are scalar, and wider loads would change the sum order | ushort / half2 pair loads instead: shared expert 2.35 -> 2.02 | kept, bit-identical |
| Qwen4 shapes (512, 2048), (2048, 512) | | added with the pair loads | kept |
| function-constant `dequant_int8_gemv_vec` at 5 shapes | | qsa.qkv 3.00-3.25 and gdn.inproj 8.45-8.62 either way | dropped (noise) |
| GGUF down: 4 rows per 1,024-thread group, acts staged | | moe_phase2 5.90-6.18 at 1 row (the old kernel), 7.63-7.87 at 4, 8.25-8.50 at 2 | dropped (slower) |
| 32-bit word loads for Q4_K, Q5_K, Q6_K, IQ4_XS | true: bytes loaded one at a time | moe_phase1 6.42 -> 5.93, moe_phase2 6.52 -> 5.94; cold TTFT -2.4% | kept, bit-identical |
| bf16 prefill row loops -> `encodeTokens` | true | in the prefill total below | kept, bit-identical |
| parallel `gatherPLERowsPrefill` | true: one token's 16 rows at a time, 825-842 ms | each distinct row read once, all in flight: 419 ms (the SSD's ~58k random rows/s), overlapped with layers 0-1, 260-340 ms left at layer 2 | kept, bit-identical |
| MPP for the gates and `ple.value_proj` | a numerics change (the tensor kernel sums in its own order) | GPU stage 5.32-5.48 -> 4.38-4.54 s, but the expert reads it hid behind grew 0.6-0.9 s: TTFT cold -0.6%, warm -2%; KLD 0.0367 -> 0.0375, same top 92.54 -> 92.29% | opt-in only (`TINYTITAN_PREFILL_GATES_MPP=1`), not worth it |
| `TINYTITAN_QSA_GPU_SELECT=verify` past 2,051 keys | | 40 of 40 checks matched on a 9,223-token prompt; HotRod-off text identical; HotRod 10.55-10.91 vs 9.30-10.06 tok/s on the CPU (+12%) | on for Qwen4 |

Tier 1 against tier 2:

| | Tier 1 | Tier 2 | |
|---|---|---|---|
| TTFT, document cold (11 runs) | 13.23 s | 12.07 s | -8.7% |
| TTFT, document warm | 10.55 s | 9.22 s | -12.6% |
| TTFT, code prompt | 4.13 s | 4.06 s | -1.9% |
| decode, HotRod off, cold / warm / code (2 rounds) | 8.19 / 9.60 / 4.93 | 8.44 / 9.88 / 5.08 | +3%, output identical |
| decode, HotRod 0.05, warm, median of 12 | 15.47 | 15.03 | see below |
| decode, HotRod 0.05, cold / code, median of 12 | 13.17 / 11.6 | 12.22 / 10.55 | see below |
| decode GPU time, split, warm (sum of roles) | 50.3 ms | 48.0 ms | -4.6% |
| KLD, HotRod off | 0.036721 | 0.036721 | identical |
| KLD, HotRod 0.05 | 0.0938 | 0.0927 | same within noise |

**HotRod decode is not settled.** Tier 2's warm-document runs split into two
groups: six at 15.75-15.79 tok/s (faster than any tier-1 run but one) and six
at 13.6-14.3; tier 1 stayed at 15.0-15.9. The code prompt was slower on tier 2
in most rounds (median 10.55 against 11.6). Switching the new kernels off did
not explain it: with the row kernels and pair loads both off the code prompt
gave 11.0-11.9, but in the last session tier 2 itself was the fastest build on
every warm run (15.75-15.79 against 15.53-15.65) while that switch-off arm
ranged 15.21-16.05. Prefill-path and word-load switch-offs were inside the
same spread. The differences are smaller than the variance below.

**A slow state that hits every build.** Some requests run with every GPU
kernel and the CPU's command encoding about twice as slow for the whole
request (head 6 -> 9-11 ms a token, encode 0.5 -> 1.1-1.6 ms), down to 5.6-7.4
tok/s. Over these runs: tier 1 2 of 36 requests, tier 2 4 of 36, the
switch-off variants 3 of 48. It is not heat: the chassis stays cool, and this
Mac has run models for 20+ hours without slowing. The sampler (2 s, ioreg and
vm_stat) shows no swap-ins and the same paging in slow and normal requests.
Both CPU and GPU slowing together points at system power management; seeing
it needs `sudo powermetrics --samplers cpu_power,gpu_power -i 500` during a
HotRod run, which the job could not run.

Goldens at 29522d7d: ornith-4, qwen36-4, gemma4-4 and inkling-nvfp4 identical
(16 of 16); qwen4-4 mutex, code and reasoning identical, longdoc identical to
the post-rope-fix output, and again at b0bcf47f with GPU selection on. The
longdoc file was re-captured at the merge into main (3b7efc21); all four
qwen4-4 prompts pass against it.

## Four client setups, measured as run (2026-12-05)

(Superseded for Vision and Coder by "The setups in use" above.)

The four entries a client now offers, each started through the launcher
exactly as configured (`--ram 11`, prompt cache on), which fixes its expert
slots, then timed and scored at those slots. Speed: server at the same slot
count with the prompt cache off, the 1.8k-token document warm and cold and the
code prompt, 256 tokens, 120 s cool-down, 2-4 runs (one run with every
kernel at half speed dropped per setup where it happened). KLD: `TinyTitanCLI
--kld-base` with `--expert-cache-slots` set to the same count.

| Setup | Build | HotRod | Slots | KLD | same top | warm / cold / code tok/s | TTFT warm |
|---|---|---|---|---|---|---|---|
| Vision (projector loaded) | UD-Q4_K_M | 0.05 | 72 | 0.0846 | 89.3% | 16.0-16.5 / 13.8-14.4 / 12.5-13.9 | 8.9-9.1 s |
| Chat (thinking low) | hybrid | 0.05 | 96 | 0.1261 | 85.8% | 19.2-19.5 / 15.9 / 15.6-15.8 | 8.4 s |
| Chat, HotRod off | hybrid | off | 96 | 0.1051 | 87.4% | 15.0-15.2 / 11.8-12.0 / 7.4-7.5 | 8.3-8.4 s |
| Coder | UD-Q4_K_M | 0.05 | 80 | 0.0805 | 89.7% | 15.5-16.5 / 13.1-14.5 / 11.9-14.4 | 8.7-8.9 s |
| Precise | UD-Q4_K_M | off | 80 | 0.0367 | 92.5% | 12.0-12.2 / 9.8-10.1 / 5.7-5.9 | 8.7-8.9 s |

- **HotRod's KLD depends on the cache size.** A larger cache leaves HotRod
  fewer missing experts to stand in for: UD-Q4_K_M at budget 0.05 scored 0.093
  at 64 slots, 0.085 at 72 and 0.081 at 80; the hybrid 0.155 at 64 and 0.126
  at 96. With HotRod off the slot count changes speed only, never output.
- **The KLD tool's own default is 64 slots** on this Mac (a third of memory,
  rounded to the nearest tuned rung, which skips 72-88), so every earlier
  HotRod KLD in this file is a 64-slot figure.
- **The hybrid's HotRod-off KLD after the rope fix is 0.1051** (0.106 before).
- `--no-mmproj` (launcher flag since 0fcf7f64) gives the projector's 0.84 GB to
  the cache: 72 -> 80 slots for UD-Q4_K_M at `--ram 11`.
- The server's `ram target` line reports the planned slot count;
  `--expert-cache-slots` replaces it at load without changing that line (the
  HotRod-off hit rates matched the 80-slot runs exactly).

### HotRod budget below 0.05 (2026-12-05)

UD-Q4_K_M at Coder's 80 slots. Speed as above (server, prompt cache off,
`--ram-budget 10.5G --no-mmproj` = 80 slots, 120 s cool-down, orders
0.01 / 0.02 / 0.05 then reversed, 2 runs each); HotRod off is the Precise runs
from the same morning. KLD with `--expert-cache-slots 80`.

| Budget | KLD | median | 99% | same top | PPL | code tok/s | cold tok/s | warm tok/s |
|---|---|---|---|---|---|---|---|---|
| off | 0.0367 | 0.0112 | 0.44 | 92.5% | 5.630 | 5.7-5.9 | 9.8-10.1 | 12.0-12.2 |
| 0.01 | 0.0459 | 0.0143 | 0.49 | 91.7% | 5.617 | 6.9-7.2 | 10.4-10.7 | 12.3-14.5 |
| 0.02 | 0.0581 | 0.0183 | 0.63 | 91.2% | 5.648 | 8.8-9.2 | 11.5-12.2 | 13.6-15.5 |
| 0.05 | 0.0805 | 0.0249 | 0.90 | 89.7% | 5.671 | 12.1-12.4 | 13.5-13.7 | 15.4-15.6 |

(PPL of the Q8_0 reference: 5.613.) There is no knee: the code prompt, where
22% of the needed experts are missing with HotRod off, gains about 2.5% speed
for every 0.001 of KLD given up, at every step. The warm document varies
between runs at 0.01 and 0.02 (one fast run, one slow), so the code and cold
columns are the ones to compare. Hit rates (cold / warm / code): 0.01
0.918 / 0.970 / 0.855, 0.02 0.934 / 0.982 / 0.898, 0.05 0.953 / 0.991 / 0.940.

## Smaller Unsloth quants: UD-Q3_K_XL and UD-Q2_K_XL (2026-12-05/06)

Do smaller experts beat the Q4 setups on quality against speed? Builds from
commit `5bc831e6` (branch `qwen4-loop`). The scripts and raw logs are not in the
repository.

| Install | Experts (gate/up; down) | Expert stride | Slots at `--ram 11 --no-mmproj` |
|---|---|---|---|
| `qwen4-35b-a3b-ud-q4_k_m` | IQ4_XS/Q4_K/Q5_K; Q5_K/Q6_K | 2,310,144 | 80 |
| `qwen4-35b-a3b-ud-q3_k_xl` | IQ3_S/IQ4_XS; Q4_K | 1,703,936 | 96 |
| `qwen4-35b-a3b-ud-q2_k_xl` | IQ3_XXS; IQ3_S/IQ4_XS | 1,359,872 | 112 |

Unsloth's "Q2_K_XL" has no 2-bit experts. Most residents are Q8_0 in all
three GGUFs, but Q3 and Q2 store the LM head as Q6_K and the embedding as
IQ4_NL (Q4: Q8_0 and Q5_K), and Q2 the GDN input projections as Q5_K.
Stowaway turns every resident into 8-bit affine on import, which keeps what
the source has and cannot restore what it lost. All three share one n-gram
table (`per_layer_token_embd`, IQ4_NL); the Q8_0 reference has its own at
Q8_0. A GGUF import
stages a full snapshot on the destination drive first (about twice the
install), which did not fit the internal drive, so the Q3 was installed to
the external drive from a staged snapshot, with its own table. Until 2026-12-06 a copy
without the table sat on the internal drive, reading the Q4 install's
n-gram table through `ngram_table.location` (same SHA-256); no client setup
used it, so it was removed after the external drive install was re-verified.

**Quality.** KLD against Unsloth's Q8_0 (llama.cpp logits) at each install's
slot count: WikiText-2, 4 x 4,096 tokens, as in the tables above; and a
held-out code text, 4 x 4,096 tokens, whose Q8_0 reference (PPL 1.2876) was
made for this test (`code-q8-c4096x4.bin`).

| Build | HotRod | WikiText KLD | same top | code KLD | same top |
|---|---|---|---|---|---|
| Q4 | off | 0.0367 | 92.5% | 0.0069 | 98.4% |
| Q4 | 0.02 | 0.0581 | 91.2% | 0.0115 | 97.9% |
| Q4 | 0.05 | 0.0805 | 89.7% | 0.0143 | 97.8% |
| Q3 | off | 0.0553 | 90.7% | 0.0108 | 97.9% |
| Q3 | 0.02 | 0.0665 | 89.7% | 0.0136 | 97.7% |
| Q3 | 0.05 | 0.0798 | 89.4% | 0.0160 | 97.7% |
| Q2 | off | 0.0973 | 88.1% | not run | |
| Q2 | 0.02 | 0.1019 | 87.7% | not run | |
| Q2 | 0.05 | 0.1089 | 87.8% | not run | |

Paired per position on the code text (Q3 minus Q4, same budget): off
+0.0039 (SE 0.0004), 0.02 +0.0020 (0.0006), 0.05 +0.0017 (0.0007). On
WikiText, Q3 at 0.05 and Q4 at 0.05 are equal; on code Q3 is ~12% worse.

**The Q3 import is faithful.** llama.cpp scoring the same Q3 GGUF against
the same Q8_0 logits gives mean KLD 0.0554, same top 90.95%, PPL 5.391;
Stowaway gives 0.0553, 90.73%, 5.410. So Q3's WikiText PPL below the
Q8_0's (5.61, also -4.0% in llama.cpp) belongs to the quant, not the import,
and KLD is the yardstick. The same comparison for Q4 is in `parity.md`.

**Speed.** Server at each install's slots (`--ram-budget 10.5G
--no-mmproj`), prompt cache off, greedy, 256 tokens; the 1.8k-token document
cold then warm, then the code prompt; 120 s cool-down; 2 rounds, the second
in reverse order.

| Build | HotRod | warm / cold / code tok/s | TTFT doc / code | hit rate cold / warm / code | code MiB read |
|---|---|---|---|---|---|
| Q4 | off | 12.0 / 9.7-9.9 / 5.7-5.8 | 12.3 / 3.8 s | 0.879 / 0.939 / 0.784 | 35,000 |
| Q4 | 0.02 | 15.5 / 12.6-12.8 / 8.6-9.1 | 12.2 / 3.7 s | 0.934 / 0.982 / 0.894 | 17,100 |
| Q4 | 0.05 | 16.2 / 13.8-14.3 / 14.0-14.4 | 12.2 / 3.8 s | 0.952 / 0.991 / 0.938 | 10,100 |
| Q3 | off | 14.3-14.4 / 11.8 / 8.0 | 11.0 / 3.1 s | 0.905 / 0.964 / 0.837 | 20,900 |
| Q3 | 0.02 | 17.0-17.3 / 14.1-14.5 / 11.2-11.9 | 10.7 / 2.9 s | 0.944 / 0.991 / 0.922 | 10,000 |
| Q3 | 0.05 | 17.2-17.7 / 13.9-15.9 / 16.0 | 10.9 / 3.0 s | 0.957 / 0.996 / 0.950 | 6,300 |
| Q2 | off | 15.8 / 13.4-13.5 / 12.1 | 9.4 / 2.1 s | 0.917 / 0.978 / 0.866 | 14,300 |
| Q2 | 0.02 | 17.6-18.0 / 14.0-15.0 / 7.1-8.8 | 9.4 / 2.1 s | 0.949 / 0.995 / 0.947 | 5,600 |
| Q2 | 0.05 | 17.9-18.0 / 16.2-16.7 / 13.4-17.1 | 9.4 / 2.1 s | 0.959 / 0.998 / 0.962 | 4,000 |

Both Q2 at 0.02 code runs were in the slow state (CPU encode and LM head
1.4-3x slower, little I/O), and the slower Q2 at 0.05 code run (13.4) shows
it more mildly; they were kept, so those cells are low. With HotRod on,
output depends on timing, so its code runs differ between rounds. The code
request is a 71-token prompt asking for a Python LRU cache module with
tests, reasoning off, so all 256 timed tokens are code; it follows the
document, so its experts start out of the cache (the hardest case).

What this says:

- **Q2 loses.** Its WikiText KLD (0.097 off) is worse than Q4 at 0.05, and
  it is no faster than Q3 with HotRod on. Not worth an entry.
- **Q3 is faster at every budget**: its experts are 26% smaller and 16 more
  slots raise the hit rate, so the code prompt reads 38-42% fewer bytes.
  TTFT is 1.3-1.5 s shorter on the document.
- **Q3 at 0.05 against Coder (Q4 at 0.05):** same WikiText KLD, +0.0017 on
  code (0.0160 against 0.0143); 11-14% faster on code, 6-9% warm, TTFT 1.3 s
  shorter.
- **Q3 at 0.02 is a new point between Precise and Coder.** Against Coder:
  lower KLD on WikiText (0.0665 against 0.0805) and on code (0.0136 against
  0.0143, inside noise), faster on the warm document and TTFT, but 15-22%
  slower on code generation (11.2-11.9 against 14.0-14.4).
- **Q3 off against Q4 at 0.02:** about the same on both texts and speeds,
  with exact routing (reproducible output).
- **Precise (Q4 off) stays the most accurate** by a clear margin on both
  texts.
- **Against the Chat entry** (hybrid at 0.05, 96 slots, measured on 2026-12-05
  by the same protocol): Q3 at 0.05 has much lower KLD (0.0798
  against 0.1261), the same code speed (16.0 against 15.6-15.8), and ~10%
  slower warm (17.2-17.7 against 19.2-19.5).

The client entries are unchanged; which of these to offer is the user's
choice.

## Memory: the sparse indexer's key caches (2026-12-06)

The indexer sized each sparse layer's raw-key and pooled-block caches to the
full context on first use: 262,144 tokens x 320 bytes = ~84 MB a layer, ~0.8
GiB over the ten sparse layers, outside the `--ram` plan. Since 9456f987 they
follow the K/V cache: 8,192 tokens at the start of a sequence, the same growth
ladder and shrink slack, reserved where the K/V is (before anything is
encoded), dropped on reset, and counted in the plan's K/V allowance (~0.1 GB at
the covered 32,768 tokens; the `kv=` figure in the `ram target` line went from
0.39G to 0.49G). The A/B switch for the old allocation
(`TINYTITAN_QSA_PREALLOCATE`, 6742e384) was removed in the 2026-12-06 cleanup.

Greedy output is unchanged: golden qwen4-4 passes, and an 8,150-token prompt +
100 tokens (growth during decode) and a 12,000-token prompt (growth during
prefill) give the same text with the old and the new allocation.

Peak and steady footprint, server at `--ram-budget 10.5G --no-mmproj`, prompt
cache off, the document cold and warm and the code prompt, `/metrics` polled
every second:

| Install (slots) | Old: peak / steady MiB | New: peak / steady MiB | Freed |
|---|---|---|---|
| Q4 (80) | 11,687 / 11,382 | 10,986 / 10,603 | 701 / 779 MiB |
| Q3 (96) | 11,333 / 11,156 | 10,631 / 10,376 | 702 / 780 MiB |

The old steady figure is the `footprint 11.11G against 10.50G` warning the Q4
runs printed. Q4 is now under its 10.5 GiB target except during a prefill
(peak 10.73 GiB, for a few seconds of the second request).

**What it buys in slots.** The planner gives the same slots at the same target
(80 / 96 at 10.5G): it never counted the indexer. Spending the freed memory
instead means a higher target. Q4 at 88 slots (`--ram-budget 11.2G`) peaks at
11,581 MiB and settles at 11,212, both below the old 80-slot build. Measured,
2 rounds each, decode tok/s cold / warm / code:

| HotRod | 80 slots | 88 slots | code hit rate 80 -> 88 |
|---|---|---|---|
| off | 10.01-10.19 / 12.33-12.41 / 5.85-5.88 | 10.38-10.51 / 12.80-12.95 / 6.48-6.53 | 0.784 -> 0.808 |
| 0.05 | 14.55-14.58 / 16.59-16.69 / 13.84-14.05 | 14.28-14.64 / 16.56-16.66 / 13.21-13.22 | 0.936-0.938 -> 0.942-0.944 |

So 88 slots make Precise (HotRod off) 11% faster on code and 3-4% on the
document, output identical; under HotRod 0.05 they gain nothing, and code was
5% slower in both rounds (not explained). Q3's freed memory is worth 12 slots
(65 MiB each), but the rungs above 96 are 112 (needs 1.02 GiB) and nothing in
between; a 104 rung would be needed, and was not tried.

## Expert decode: four values at a time (2026-12-15)

The GGUF expert kernels read their blocks at 55-68 GB/s where a kernel that
only reads the same bytes gets about 100. The time went into unpacking: one
shift, mask and integer-to-float conversion per weight. `gguf_scale_bytes16`
(`gguf_blocks.metal`) masks four packed values in one word and reinterprets
two bytes of it at a time as a `half2`: an integer n below 1024 read as fp16
bits is exactly n * 2^-24, and the 2^24 goes into the block's scale. It serves
Q4_K, Q5_K and Q6_K, in decode and prefill; IQ4_XS instead reads its value
table as floats.

Output is unchanged: against the old shaders on real UD-Q4_K_M experts, all
1.0e9 decoded weights are equal (some Q6_K zeros change sign) and 0 of 737,280
kernel outputs differ; the qwen4-4, ornith-4 and qwen36-4 goldens are
byte-identical.

Expert GPU time a token: 10.20 -> 6.80 ms in a saturated kernel benchmark, and
13.2 -> 9.8 ms in the engine (warm document, `TINYTITAN_KERNEL_STATS=1
TINYTITAN_KERNEL_SPLIT=1`, one run each). Decode, old and new shaders under the
same binary, `--ram-budget 11.2G --no-mmproj`, no prompt-cache RAM, 88 slots,
75 s cool-down, medians:

| HotRod | request | old tok/s | new tok/s | |
|---|---|---|---|---|
| 0.04, elastic slots (4 rounds) | cold | 15.09 | 15.53 | +2.9% |
| | warm | 16.96 | 18.20 | +7.3% |
| | code | 13.01 | 13.76 | +5.8% |
| off (2 rounds) | cold | 10.52 | 10.54 | +0.1% |
| | warm | 13.08 | 13.61 | +4.0% |
| | code | 6.20 | 6.34 | +2.1% |

Prefill is 0.5-2.3% faster. With HotRod off the texts are identical across all
runs. In the single kernel-stats pair the new build's code prompt was 7.7%
slower: kernels this change does not touch ran 14-35% slower in that run, so
the GPU was clocked lower.

**The 8-bit kernels have no such gap.** The same unpacking in
`dequant_int8_gemv_vec` at Qwen4's shapes is bit-identical and saves nothing
(23.26 -> 23.18 ms summed over a token's calls): they already run at 88-96 GB/s
against 92-98 for reading alone. Also tried on the expert kernels without
gain: 4-32 rows per simdgroup, and factoring the scales out of the sum (which
changes rounding too). Benchmarks and logs:
`stowaway-bench/gguf-fast-decode-2026-12-15`.

## Reading prompts past 2,048 tokens: one load per key for eight heads (2026-12-15)

Prefill speed halved once a conversation passed the indexer's 2,048-key
budget: ~190-210 tok/s below it, 97-122 above. Above it the ten attention
layers switch from the dense flash kernel to the sparse one
(`attention_prefill_causal_qsa_tiled`), which ran one threadgroup per query
row and query head. Eight query heads share a KV head here, so each selected
key and value was loaded and dequantized eight times, and all 256 threads
computed every key's softmax weight.

`attention_prefill_causal_qsa_shared_kv` runs one threadgroup per query row
and KV head: one load for the eight heads, each weight computed once, key
bytes turned into floats two at a time. It covers head dim 256, 8-bit K/V and
eight query heads a KV head (Qwen4 and Qwen3.8 at `--kv-bits 8`); anything else
takes the old kernel, as does `TINYTITAN_QSA_SHARED_KV=0`.

| | Old | New |
|---|---|---|
| Kernel alone, 1,024 rows x 2,048 keys | 694 ms | 56.5 ms |
| 1,803-token prompt (dense, not affected) | 9.39 / 9.43 s | 9.39 / 9.31 s |
| 3,185-token prompt | 28.32 / 28.07 s | 14.63 / 14.60 s |
| 8,075-token prompt | 83.03 / 82.39 s | 38.01 / 37.90 s |
| Attention + router GPU time at 8,075 | 54.2 / 53.9 s | 9.6 / 9.5 s |

Prefill seconds, two rounds (off, on, on, off), `--ram-budget 11.2G`, 88 slots,
HotRod off, prompt cache off, warm experts, 40 s between sizes.

One long chat at the daily settings (HotRod 0.04, elastic slots, 88 slots,
`--prompt-cache-memory-mib 0`), time to first token in two rounds (off, on,
on, off), 90 s between chats:

| Turn | New tokens | Old | New |
|---|---|---|---|
| 1 (nothing cached) | 37,631 | 431.4 / 430.4 s | 199.4 / 200.3 s |
| 2 | 86 | 4.35 / 4.37 s | 4.13 / 4.26 s |
| 3 | 295 | 8.48 / 8.52 s | 7.35 / 7.26 s |
| 4 | 1,047 | 15.21 / 15.30 s | 8.57 / 8.60 s |
| 5 | ~101 | 4.79 / 4.57 s | 4.34 / 4.53 s |
| 6 | 509 | 10.35 / 10.40 s | 7.32 / 7.54 s |
| 7 | 1,283 | 17.45 / 19.70 s | 9.38 / 9.38 s |

Short turns are no longer held up by the GPU: with the new kernel it is busy
1.8-2.0 of ~4.2 s at 86-101 tokens and 2.6-2.7 of ~7.2 s at 295. What fills the
rest has not been broken down; expert reads are the likely part (staging starts
at 256 tokens). Reply speed was the same in both arms except one: the second
old-kernel run decoded turn 1 at 5.5 tok/s against 10.4-11.3 in the other
three, unexplained.

Same output: 0 differing bits against the old kernel over random 8-bit K/V
(empty, partial, full and partly hidden selections, three score scales) and
the timing case; goldens qwen4-4, ornith-4 and qwen36-4 12 of 12 identical
(the Qwen4 long document takes this path).

What is left above 2,048 tokens is mostly the GDN layers (15.3 s of 38.0 at
8,075) and the experts (11.0 s). The GPU is busy ~99.9% of the time there, so
reading the next layer's experts earlier has nothing to gain there on a warm
cache.

## 6-bit residents: too much quality lost (2026-12-16)

Would 6-bit always-loaded weights be good enough to be worth a faster kernel?
Every 8-bit resident tensor of UD-Q4_K_M (415, 2.77 GB) was rounded to 6-bit
affine, groups of 64, and stored in the existing 8-bit slots, so the current
kernels read exactly what a 6-bit install would hold. HotRod off, 80 slots, KV
8-bit, 4 x 4,096 tokens against Q8_0. The 8-bit rows are earlier runs.

| Residents | KLD code | same top | KLD WikiText | same top |
|---|---|---|---|---|
| 8-bit | 0.0069 +/- 0.0003 | 98.4% | 0.0367 +/- 0.0011 | 92.5% |
| 6-bit | 0.0107 +/- 0.0006 | 98.1% | 0.0488 +/- 0.0015 | 91.0% |

That is +54% on code and +33% on WikiText, for a speedup estimated (not
measured) at 10%. Code lands where Q3 with HotRod off does (0.0108). No kernel
was built. Not tried: rounding only some tensors, or a fit weighted by an
importance matrix instead of plain minimum/maximum rounding.

## Loading experts early starts at 512 new tokens (2026-12-16)

Prefill staging reads every expert of a layer that is not in memory while the
layer's attention runs, before the route is known. On a short turn many of
those reads are wasted (61% used at 323 tokens, 82% at 1,470), and they hold up
the next layer. Time to first token in a live chat, daily settings, two rounds
(staged, not, not, staged), 75 s between:

| New tokens | Staged | Not staged | Staging |
|---|---|---|---|
| 323 | 7.21 / 7.05 s | 5.86 / 5.82 s | loses 1.3 s |
| 394 | 7.29 / 6.94 s | 5.87 / 5.70 s | loses 1.3 s |
| 474 | 7.17 / 7.07 s | 6.76 / 6.71 s | loses 0.4 s |
| 652 | 7.24 / 7.21 s | 7.89 / 7.92 s | saves 0.7 s |
| 1,035 | 7.87 / 7.85 s | 9.87 / 9.81 s | saves 2.0 s |
| 1,430 | 8.65 / 8.62 s | 11.26 / 11.20 s | saves 2.6 s |

The cutoff for the Qwen3.8/Qwen4 family went from 256 to 512
(`TINYTITAN_PREFILL_STAGING_MIN` overrides it). It changes when bytes are read,
not what is computed. Not built: dropping the queued reads a layer turns out
not to need once its route is known.

## Replies past 2,048 tokens: four heads share each load (2026-12-16)

The same waste in decode. Past the indexer's budget every query head walked
the whole keep mask and loaded the same selected keys and values
(`attention_decode_partial_simd`); the shared `_gqa` kernel is dense only.
`attention_decode_partial_shared` carries four of the eight heads through a
chunk with one walk and one load. `TINYTITAN_DECODE_SHARED_KV=0` falls back.

Kernel alone at 40,000 keys, 1,937 kept: 472 -> 138 us a layer (eight heads a
threadgroup: 191). In the engine, daily settings (HotRod 0.04, elastic slots,
88 slots), 384-token replies, two rounds (off, on, on, off), 75 s between:

| Prompt | Old | New | | Attention GPU a token |
|---|---|---|---|---|
| 4,100 | 16.02 / 16.11 tok/s | 16.33 / 16.28 | +1.5% | 4.29 / 4.27 -> 3.71 ms |
| 37,025 | 16.18 / 16.19 tok/s | 16.71 / 16.66 | +3.1% | 7.38 -> 4.40 / 4.37 ms |

The GPU time is the `qsa.attention` command buffer, which also holds the
Q/K/V projection (~3 ms). Output is identical: 0 of 13.1 million partial values
differ over 200 random cases, and goldens qwen4-4, ornith-4 and qwen36-4 match
12 of 12. The last-bit match depends on the rounding forms noted beside the
kernel.

## HotRod: protecting rank 1, and the stand-in's weight (2026-12-06)

The reviewer's worst-1% examples (a near-certain digit or identifier replaced)
raised two changes: never replace the router's top two picks (`min_rank` 2,
`--hotrod-min-rank 2`), and compute a stand-in with its own router weight
rather than the replaced pick's (`TINYTITAN_HOTROD_WEIGHT`, 9a642926 and 59b7b405;
removed in the 2026-12-06 cleanup, 6aa64ea8):
`own` = the pick's weight x exp(stand-in logit - pick logit), `own-norm` = the
same with the token's weights rescaled to their former sum (the softmax over
the final picks), and a control, `drop` = weight 0 with the rest rescaled.

Code KLD against the Q8_0 (4 x 4,096 tokens, 8,188 positions), one run each.
"Confident flips" are positions where the Q8_0's top token has p >= 0.98 (6,065
of the 8,188) and the model's top token differs; HotRod off makes none.

| Run | mean KLD | p99 | p99.9 | same top | confident flips | stand-ins |
|---|---|---|---|---|---|---|
| Q4 off | 0.0069 | 0.129 | 0.373 | 98.41% | 0 | 0 |
| Q4 0.05 shipped rule | 0.0137 | 0.234 | 0.690 | 97.73% | 1 | 380,975 |
| Q4 0.05 shipped rule, earlier run | 0.0140 | 0.267 | 0.717 | 97.85% | 1 | 379,587 |
| Q4 0.05 min_rank 2 | 0.0140 | 0.259 | 0.933 | 97.79% | 1 | 363,367 |
| Q4 0.05 own | 0.0141 | 0.245 | 1.101 | 97.81% | 1 | 380,824 |
| Q4 0.05 own-norm | 0.0143 | 0.250 | 0.858 | 97.72% | 1 | 382,850 |
| Q4 0.05 min_rank 2 + own | 0.0135 | 0.246 | 0.815 | 97.69% | 1 | 365,590 |
| Q4 0.05 drop (control) | 0.0181 | 0.312 | 1.288 | 97.56% | 1 | 389,059 |
| Q3 0.05 shipped rule (earlier run) | 0.0159 | 0.279 | 0.777 | 97.67% | 3 | 292,672 |
| Q3 0.05 min_rank 2 | 0.0156 | 0.272 | 0.940 | 97.74% | 1 | 279,471 |
| Q3 0.05 min_rank 2 + own | 0.0152 | 0.263 | 0.806 | 97.66% | 2 | 278,741 |
| Q3 0.02 shipped rule (earlier run) | 0.0134 | 0.232 | 0.680 | 97.84% | 1 | 231,488 |
| Q3 0.02 min_rank 2 | 0.0139 | 0.235 | 0.812 | 97.84% | 0 | 230,150 |
| Q3 0.02 min_rank 2 + own | 0.0134 | 0.221 | 0.720 | 97.97% | 0 | 228,819 |

None of the changes moves the mean or the tail beyond what two runs of the
same setting differ by (Q4 0.05: 0.0137 against 0.0140, p99 0.234 against
0.267; each run's standard error is ~0.0007). Rank 1 carries only 2.3% of the
stand-ins, so protecting it removes 5% of them. Confident flips are 0-3 a run
under HotRod: the examples were real, but rare, and too few to rank variants
by. The control shows a stand-in is worth computing: leaving the pick out
(`drop`) is clearly worse (0.0181).

Speed of `min_rank` 2 (2 rounds, code tok/s, shipped rule first): Q4 0.05
14.78 / 14.83 against 14.76 / 14.66; Q3 0.05 16.63 / 16.11 against 16.28 /
16.32; Q3 0.02 14.21 / 12.81 against 13.57 / 13.12. The shipped rule stays;
the weight modes were removed. What does move the tail is the budget: Q4
code p99 0.129 off, 0.21 at 0.02, 0.23-0.27 at 0.05.

## Writing code end to end: six tasks, pass/fail (2026-12-06)

KLD scores the next token on a fixed text; this checks free generation. The
six C and Python tasks of the 2026-12-05 code test (ring buffer, CSV parser,
string map; interval set, TTL cache, expression evaluator), graded against
their hidden tests (C under ASan and UBSan, each test in its own process; the
references pass all 88). Server as the client entries run (`--ram-budget 11G
--no-mmproj`, RAM prompt cache), reasoning off, greedy, up to 8,192 tokens;
an answer that fails gets one fix turn with the grader's output. One answer
per task and setting, so one task either way is noise. The tasks, answers and
logs are not in the repository.

| Setting | ringbuf | intervals | csv | ttlcache | strmap | eval | solved first try | solved after fix | tests passed |
|---|---|---|---|---|---|---|---|---|---|
| Q4 off | no build -> 12/12 | 19/19 | 6 -> 7/15 | 17 -> 17/18 | no build -> 7/11 | 9 -> 13/13 | 1 | 3 | 75/88 |
| Q4 0.02 | no build -> 4/12 | 18 -> 15/19 | no build -> 15/15 | 16 -> 17/18 | no build -> 7/11 | 0 -> 13/13 | 0 | 2 | 71/88 |
| Q4 0.05 | no build -> 4/12 | 19/19 | 14 -> 15/15 | 17 -> 18/18 | no build -> 7/11 | 7 -> 13/13 | 1 | 4 | 76/88 |
| Q4 0.05, min_rank 2 + own | no build -> 4/12 | 19/19 | 15/15 | 12 -> 16/18 | no build -> 7/11 | 13/13 | 3 | 3 | 74/88 |
| Q3 0.02 | no build -> 12/12 | 17 -> 19/19 | no build -> 12/15 | 17 -> 16/18 | no build -> 7/11 | 13/13 | 1 | 3 | 79/88 |
| Q3 0.05 | no build -> 12/12 | 19/19 | no build -> 12/15 | 17 -> 17/18 | no build -> 1/11 | 9 -> 13/13 | 1 | 3 | 74/88 |

What it shows:

- **No setting stands apart**: 2-4 of 6 solved, 71-79 of 88 tests. Precise
  (HotRod off) is not ahead.
- **The common failures are the model's.** Every setting first included a
  header the task never mentions (`ringbuffer.h`, `strmap.h`), which the fix
  turn removes. Four settings, Precise among them, end the string map at 7/11
  with the same four failing tests (deletion and growth of the open-addressing
  table).
- **One failure follows HotRod on Q4.** All three Q4 HotRod settings wrote the
  same off-by-one in `rb_push` (the count raised before the write position is
  taken, so every value lands one slot late; 4/12), and the fix turn did not
  find it; Q4 off and both Q3 settings wrote it correctly. With one answer each
  this is a hint, not a measurement.
- Q3 at 0.02 spent 8,192 tokens on its first string-map answer, rewriting the
  whole file four times after confusing itself in the delete function.

Decode speed over each session's answers (median, tok/s): Q4 off 7.8, Q4 0.02
12.8, Q4 0.05 14.8, Q4 0.05 min_rank 2 15.9, Q3 0.05 16.7, Q3 0.02 6.6. Q3 at
0.02 ran 7 of its 11 answers in the slow state (5.2-6.6 tok/s at 98-99% expert
hits; 16-17 tok/s otherwise), and Q3 0.05 and Q4 0.05 one each; these are not
a speed measurement.

## Where the GPU waits between the router and the experts (2026-12-06)

The reviewer measured ~10.6 ms a token of GPU idle between the shared expert
and the routed experts. `TINYTITAN_ROUTER_GAP=1` (0f05e9a7, 1d00714d; removed in
the 2026-12-06 cleanup, d43a7e95, so build 1d00714d to repeat this) times
every layer of every decode token from the router's command buffer to the
first routed one, from the buffers' GPU timestamps and CPU marks on the same
clock, and prints a `Stowaway routergap` line per request. Q4 at 80 slots, the
document cold and warm and the code prompt, 2 rounds, 120 s cool-down.

Per token, HotRod 0.05 (HotRod off in brackets), warm document:

| Segment | ms a token | µs a layer, p50 |
|---|---|---|
| GPU idle, end of shared expert to first routed kernel | 9.8-10.1 (10.7-10.9) | 244 (257) |
| router done to CPU awake ("wake") | 3.4 (4.6) | 87 (113) |
| shared expert still running after the router | 2.0 (1.9) | ~49 |
| CPU: readback, HotRod, cache plan, encode, commit | 1.75 (1.55) | ~44 |
| commit to first routed kernel ("launch") | 6.6-6.85 (6.5-6.6) | 164 (151) |
| - in the queue | 0.24 | 6 |
| - driver (`kernelStartTime` to `kernelEndTime`) | 1.9-2.0 | 49 |
| - scheduled to running on the GPU (`gpuStartTime`) | 4.5-4.6 | 114 |

The idle adds up: (87 - 49) + 44 + 164 ≈ 250 µs a layer, 40 layers. Cold and
code requests look the same (idle 9.5-10.5 ms). `TINYTITAN_KERNEL_STATS=1`
agrees: its kernel-to-kernel gaps into the routed kernels total ~9.5 ms a
token on the same requests.

**Why.** Each of the 40 layers makes a CPU round trip, and two thirds of it
is Metal's own latency, not Stowaway's work: about 165 µs from committing a
command buffer to its first kernel running, and 65-90 µs from a kernel ending
to the CPU seeing the event it signals. The CPU's share (planning, HotRod,
encoding) is ~44 µs a layer, 1.75 ms a token. The shared expert, the only GPU
work queued during the round trip, lasts ~50 µs, so it hides little.

What was tried:

- **Spinning instead of sleeping** (`TINYTITAN_DECODE_SPIN_ONLY=1`, removed with
  the timeline in d43a7e95): the wake
  falls only to 67-78 µs at p50 (HotRod) and the idle by 0.6-1.1 ms (HotRod off: wake 4.6 -> 3.1 ms, idle -2.6 ms), but the
  GPU work itself gets slower (the runner's GPU wait goes 46.0-46.3 ->
  52.5-53.0 ms a token warm; 48.8 -> 65.5 HotRod off), so decode drops 10-20%
  (warm 16.5 -> 14.9 tok/s; code 15.0 -> 12.0). The sleep-then-spin waiter
  stays; the remaining wake is the event's own delivery time.
- **A residency set for the expert slots** (f968ca2b as an experiment; on by
  default since 75838661, `TINYTITAN_RESIDENCY_SET=0` turns it off): every slot buffer joins one `MTLResidencySet` on
  the decode queue, and the routed encoders stop naming their eight slot
  buffers with `useResource`. The launch falls from 6.5-6.8 to 4.9-5.2 ms a
  token (driver 1.9-2.0 -> 0.9-1.0 ms, scheduled-to-running 4.6 -> 3.9 ms),
  the idle by 1.3-1.7 ms. Interleaved A/B, 2 rounds each (`results-rset.txt`):

  | HotRod | request | default tok/s | residency set | change |
  |---|---|---|---|---|
  | 0.05 | cold | 14.37 / 14.57 | 15.04 / 15.00 | +3.8% |
  | 0.05 | warm | 16.46 / 16.60 | 16.96 / 16.97 | +2.6% |
  | 0.05 | code | 14.36 / 14.85 | 14.90 / 14.89 | +2.0% |
  | off | cold | 9.95 / 9.98 | 10.04 / 10.05 | +0.8% |
  | off | warm | 12.40 / 12.42 | 12.58 / 12.59 | +1.4% |
  | off | code | 5.88 / 5.92 | 5.88 / 6.02 | +0.8% |

  HotRod-off output is byte-identical (same hashes in all four runs of each
  request). The experiment's set was process-wide and kept the buffers it
  held alive, so a server that switched models would have kept the old
  model's slots (~6 GB) until exit. Since 75838661 each model has its own
  set: every runner attaches it to its queue when it is built and detaches
  it when it goes, the last one takes it off the queue
  (`removeResidencySet`), and the set and its slots go with the model.
  Checked in the server with the router (Q4 at 80 slots, switch to Q3 at 88,
  idle unload after 25 s, then Q4 again; `footprint`'s MALLOC_LARGE, which
  is the slot buffers):

  | | Q4 loaded | after Q4 request | switched to Q3 | idle-unloaded | Q4 again |
  |---|---|---|---|---|---|
  | set on (default) | 93 MB | 5,565 MB | 5,489 MB | 198 MB | 5,607 MB |
  | `TINYTITAN_RESIDENCY_SET=0` | 97 MB | 5,568 MB | 5,489 MB | 198 MB | 5,607 MB |

  Same answers in both. Golden check with the set on (75838661): qwen4-4,
  ornith-4, qwen36-4, gemma4-4 and inkling-nvfp4 byte-identical (20 of 20),
  and CLI and server agree on qwen4-4 (`--server`); qwen38-4 not checked
  (Qwen3.8 is not installed).

What could shrink it further, none built:

1. **Commit the routed command buffer before the router finishes**, gated on
   an `MTLSharedEvent` the CPU signals after writing the slot addresses and
   dispatch sizes into the argument buffer (the indirect-dispatch scheme of
   the unmerged all-hit path, branch `gpu-hit-path`, with the CPU, not a GPU
   kernel, as the gate, so HotRod keeps working). That moves the ~165 µs
   launch off the critical path, leaving the CPU-signal-to-GPU latency, which
   is not measured yet. Upper bound ~5 ms a token with the residency set (+8% warm under HotRod).
   Same kernels and inputs, so byte-identical. The first step is a
   micro-benchmark of that signal latency (half a day, no runtime change);
   the change itself is a few days, in the most sensitive loop. Note the
   all-hit path measured only +2% on Ornith because the host still committed
   the residual tail after waking: anything committed after the wake pays
   the launch again, so the tail would need the same gate.
2. **Trim the CPU segment**: start the next layer's prefetch after the
   commit rather than before (0.24 ms a token), and shave the plan (0.7 ms).
   At most ~0.5 ms a token, ~1%.
3. **Routing and HotRod on the GPU** for all-hit layers would remove both
   halves (~10 ms), but moves HotRod's decisions and the cache's authority off
   the CPU; large, and not worth starting before (1) shows what the gate
   costs.

Option 1 is answered by inco.ai's Splash, which built and measured it (M5
Pro, `docs/internals.md`, "Host steps"): a buffer gated on an event the CPU
signals still starts 106-170 µs after the signal, so it trades one handoff for
another and saved 5-49 µs of a 160-460 µs gap. Not built here.

### The GPU's clock state, and an awake buffer (2026-12-07)

Splash keeps the GPU awake through a CPU round trip with one GPU thread that
spins until the CPU releases it (a private Metal memory scope). A standalone
probe of the decode loop's pattern on this Mac found the spin works (it saw
the CPU's release in 90,520 of 90,520 handoffs) but is not what helps: with
one buffer in flight while the CPU plans, the GPU stays in its lowest
performance state (P1) and the same reads run at half speed. A queued buffer
that waits on the router's event, with no spin, lifts it just as well (token
time 94 -> 48.5 ms in the probe); the same buffer without the wait does not.
Splash's spin adds nothing over it, so the private scope is not used.

The real decode, unmodified, shows the same thing in part (GPU P-state
residency from IOReport): after a long prefill it decodes near the top state
(warm document 94% at P15), but a short-prompt decode sits at a mean P6.

The awake buffer (on by default since db74ef76; `TINYTITAN_DECODE_AWAKE=0`
turns it off) queues, after each router buffer and the shared expert, a buffer that waits on
the GPU for the router's spinner signal and runs one thread
(`CompletionSpinner.commitAwakeBuffer`, kernel `decode_awake_noop`). It orders
nothing and writes only an untracked scratch word. It applies where the decode
loop waits through the spinner on a hyper-connection family (Qwen4,
Qwen3.8); a spinner forced on another family (`TINYTITAN_DECODE_WAIT=spin`)
runs without it, as it was not measured there. Golden check with it on:
qwen4-4 byte-identical (4/4, HotRod off), CLI and server agree, ornith-4,
qwen36-4 and gemma4-4 identical. Rechecked as the default (db74ef76, no switch
set): the same five checks pass, and one round at the Vision settings against
`TINYTITAN_DECODE_AWAKE=0` gave cold 15.09 / 14.39, warm 17.12 / 16.97, code
15.07 / 13.21 tok/s.

Interleaved A/B, 2 rounds, 75 s cool-down, energy from IOReport (CPU + GPU +
DRAM + fabric) over each decode:

| Setup | request | tok/s off -> on | mean P-state | SoC energy per token |
|---|---|---|---|---|
| Vision (0.05, 80 slots) | cold | 14.52 -> 15.43 (+6.3%) | 10.8 -> 13.1 | +2.7% |
| | warm | 16.92 -> 17.08 (+0.9%) | 14.8 -> 15.0 | +1.0% |
| | code | 13.18 -> 14.94 (+13.4%) | 6.9 -> 13.0 | +14.7% |
| Coder (0.02, 88 slots) | cold | 12.79 -> 13.82 (+8.0%) | 8.1 -> 11.5 | +6.6% |
| | warm | 16.29 -> 16.58 (+1.8%) | 14.3 -> 15.0 | +1.4% |
| | code | 9.70 -> 10.42 (+7.4%) | 3.4 -> 4.2 | -3.4% |

Coder's code decode reads 14 GB from the SSD at 91% hits; the buffer covers
only the router's round trip, not the waits for reads, so its clocks rise
less. Sustained, 17 minutes of back-to-back code requests at the Coder
settings (off first, then on after cooling back to the start temperature):
off 16.09 tok/s mean, its clocks stepping down from minute 10 (mean P-state
~12.9 -> ~10.3, 16.5 -> 15.7 tok/s); on 16.47 tok/s, level for all 17
minutes. SoC 11.6 -> 12.0 W, energy per token +1.4%, die peak 70.4 -> 72.2 C,
thermal state nominal and no macOS thermal or performance warning in either.
Back-to-back requests keep the clocks up by themselves, which is why the off
arm ran faster there than in the A/B.

### An awake buffer across the expert reads: no gain (2026-12-15)

The awake buffer covers the router's round trip, not the waits for SSD reads,
and with HotRod off the GPU sits near its lowest state on the code prompt (mean
P1.9 of 15; the warm document 14.3). A second awake buffer, held by a
CPU-signalled event until a layer's reads land, was built on branch
`awake-through-ssd` (58fe8617, `TINYTITAN_DECODE_AWAKE_IO`, unmerged) and
measured on the decode queue ("same") and on a queue of its own ("own"): 2
rounds each, 88 slots, 75 s cool-down, change in mean decode tok/s:

| HotRod | arm | cold | warm | code | mean P-state, code | SoC energy a token |
|---|---|---|---|---|---|---|
| 0.04 | same | -1.0% | -1.3% | -1.3% | 8.6 -> 8.6 | -1 to +8% |
| | own | -8.0% | -6.3% | -0.2% | 8.6 -> 11.2 | +25 to +29% |
| off | same | +3.0% | +0.8% | +3.3% | 1.9 -> 1.9 | -6 to -11% |
| | own | +3.1% | +2.2% | +3.7% | 1.9 -> 1.9 | -7 to -17% |

With HotRod off, where the reads are longest, the waiting buffer does not lift
the clock at all, so the small gains there are not explained by it. Under
HotRod its own queue lifts the clock on code, but decode is no faster and the
documents are slower. Outputs with HotRod off are identical in all arms. Not
merged. Logs: `stowaway-bench/awake-io-2026-12-15`.

## Memory on long prompts (2026-12-07)

Reading a 33k-token prompt on the Vision entry (`--ram 11.2`, 80 slots,
projector, prompt cache RAM 0) peaked at 12.66 GiB against its 11.2 GiB
target, and the second turn of the same chat (62k tokens) reached 15.0 GiB with
the Mac swapping before it was stopped. Four things added up; three were bugs.

1. **Each turn's snapshot stayed in memory** (a1da254c, on main). The prompt
   cache builds a snapshot of the conversation after every reply, hundreds of
   MB and a different size each time, in a malloc'd buffer; malloc keeps the
   pages of a freed block that large. `footprint` showed MALLOC_LARGE rising
   by 405 then 711 MiB over two turns, the two snapshots' sizes, and staying.
   cb594961 had moved Inkling 2's payloads to an anonymous mapping for this
   reason (the ballooning fixed on 2026-11-24); every family maps them now.
   Same two-turn chat at `--ram 9`: 9,348 MiB after it, against 10,524.
2. **The indexer's prefill scratch grew with the context** (6f967a12). The
   host selection scored a whole 4,096-token chunk at once and built a byte
   mask per visible key per row: 16 + 16 MiB more for every 4,096 tokens of
   context, grow-only and outside the plan (196 MiB at 22k, ~1 GiB at 128k).
   The selection now runs on the GPU (`qsa_select_prefill_rows`, the decode
   kernel's radix select with one threadgroup per row), scoring and selecting
   in groups of rows whose scores fit 32 MiB and writing only the index list
   the attention reads (it never read the mask). The scratch is 68 MiB at any
   length and is counted in the plan: the Vision entry's estimate went from
   11.12 to 11.18 GiB at the same 80 slots.
3. **Buffers a chunk replaced were held until the reply ended** (46645f01).
   A prompt that never waits on the SSD runs as one job of its task, and the
   concurrency runtime drains a job's autorelease pool only when the job ends,
   so every old K/V store and old scratch stayed allocated. The per-chunk
   trace (`TINYTITAN_PREFILL_MEMTRACE=1`) grew by exactly the old buffers
   (chunk 4 -> 5: +600 MiB = new K/V 220 + old K/V 220 + scratch 32 + old
   scratch 128). It needs a warm cache: at 80 slots 99.4% of experts hit, at
   48 slots (`--ram 9`) the SSD waits drained the pool, which is why the
   smaller repro never showed it. A `Task.yield` after each chunk drains it.
   Decode does not have the problem: 5,000 tokens at 80 slots held
   10,692-10,695 MiB.
4. **K/V past 32k is outside the plan, by design.** The planner covers 32,768
   tokens unless `--context` says more, and Qwen4 holds ~14 KB of K/V and
   indexer keys a token at 8-bit, so a 122,880-token chat needs ~1.3 GB more
   than planned. This is what is left (below). Planned for more, the same
   targets give fewer slots; `--context` is also the server's context limit,
   so the client's window has to match it:

| Entry (target) | 32k (default) | `--context 65536` | `--context 131072` |
|---|---|---|---|
| Vision (11.2 GiB, projector) | 80 slots | 72 | 48 |
| Coder (11.2 GiB) | 88 | 80 | 72 |
| Chat (11 GiB, r4) | 96 | 88 | 80 |

The same two-turn chat on the Vision entry, footprint polled every 3 s, the
watchdog set to kill at 12.8 GiB:

| Build | Turn 1 (33,076 tokens) peak | Turn 2 (62,556 tokens) |
|---|---|---|
| main before a1da254c | 12,964 MiB | 15.0 GiB, swapping, stopped |
| a1da254c (snapshots) | 12,544 MiB | killed at 13,131 MiB, ~45k tokens |
| 46645f01 (all three) | 11,634 MiB | peak 11,971 MiB, finished |

What remains over the 11,469 MiB target in turn 2 is the K/V past the plan
(880 MiB of K/V at 62k against the 0.49 GB planned). Memory pressure stayed
normal or warn throughout.

The GPU selection agrees with the host one row for row: unit tests (dense
rows, ties, zeros, every tail length, a chunk in several groups) and
`TINYTITAN_QSA_PREFILL_SELECT=verify` on a 22k-token prompt (60 of 60
layer-chunks). Goldens pass (qwen4-4 and its server check, ornith-4,
qwen36-4, gemma4-4).

It is also faster, because no layer waits for its scores and the CPU no longer
ranks every block per row (2.7 s a layer-chunk at 37k on the host). Vision
entry, one 34,098-token prompt, greedy, thinking off, 2 rounds interleaved with
75 s cool-downs:

| Selection | Prefill tok/s | TTFT | Reply hash |
|---|---|---|---|
| GPU | 79.4 / 78.0 | 430 / 438 s | fc003f70 / 7c55ef7e |
| host (`=cpu`) | 64.9 / 64.5 | 526 / 529 s | 7c55ef7e / 7c55ef7e |

+22% prefill at 34k; the host path's cost grows with the square of the
context, so the gap widens past it (85.6 tok/s at 33k and 74.1 at 62k in the
two-turn chat above). The first GPU round's reply differs: HotRod output is
timing-dependent by design, and the second GPU round matches both host rounds.

### Elastic slots: the expert cache pays for K/V past the plan (2026-12-07, off by default)

`TINYTITAN_ELASTIC_SLOTS=1` keeps a `--ram` target as K/V grows past the
context the plan covered, without planning for the long chat up front. The
cache starts at the plan's full count (80 on the Vision entry). Every time the
K/V cache or the indexer's key caches grow or shrink, the runner compares what
they hold with what they would hold at the covered context, and retires that
difference from the expert cache, one slot in every routed layer at a time,
rounded up (a slot is 75 MiB across Qwen4 Q4's 40 layers). A new or shorter
conversation that shrinks them brings the slots back. It never goes below the
model's own floor (8 slots on Qwen4, its top-k). The server turns it on only
with a `--ram` target, one sequence and no MTP, and prints
`Stowaway elastic_slots on: …` at load and
`Stowaway elastic_slots slots=N of M kv=… covered=…` at each change.

Both sides of the comparison come from the stores themselves
(`allocatedBytes(holding:)`, the same capacity ladder `reserve` follows), not
from the planner's estimate. Retiring evicts the least valuable experts, the
ones eviction would pick anyway, and skips any slot a GPU job still holds; it
changes no arithmetic. With HotRod off, output is the same at any slot count.
Under HotRod, fewer slots means more stand-ins, as any smaller cache does.

Returning the memory needed each slot in its own mapping. Every way of
emptying a slot in place was tried on this machine and failed:

- `madvise(MADV_FREE_REUSABLE)` gives the pages back. But on memory the GPU
  has used, `MADV_FREE_REUSE` returns success and leaves them reusable, so
  the kernel could later discard live expert bytes.
- Metal's purgeable `.empty` freed nothing.

Each slot is now its own anonymous mapping, wrapped without a copy. Retiring
releases the buffer, which unmaps it, and the footprint drops at once.
`buffer.contents()` autoreleases the buffer, so the release happens inside an
autorelease pool, or it never comes.

**Same output.** A 21,210-token prompt, greedy, HotRod off, thinking off, with
`TINYTITAN_ELASTIC_COVERED_TOKENS=2048` so slots retire within one prompt
(80 → 78 → 75):

| Switch | Reply hash | Expert cache | Footprint after | Prefill | Decode | Hits / SSD |
|---|---|---|---|---|---|---|
| off | 9b36d9ee | 6,010 MiB | 11,317 MiB | 85.6 tok/s | 7.96 tok/s | 86.4% / 16,132 MiB |
| on | 9b36d9ee | 5,634 MiB | 10,963 MiB | 86.3 tok/s | 7.99 tok/s | 85.6% / 17,130 MiB |

**The long chat.** The two-turn chat from above, on the Vision entry
(`--ram 11.2`, 80 slots, projector, prompt cache RAM 0, HotRod 0.05), with
footprint sampled once a second against the 11,469 MiB target:

| Switch | Turn 1 (33,076 tokens) peak / median / samples over | Turn 2 (~62.5k) peak / median / samples over | Slots at the end |
|---|---|---|---|
| off | 11,532 / 11,230 / 3 of 383 | 12,226 / 11,567 / 475 of 835 | 80 |
| on | 11,338 / 11,204 / 0 of 428 | 11,698 / 11,292 / 1 of 441 | 74 (80 → 77 → 74) |

Turn 2 is not the same work in both runs. The on run reused the live
conversation (33,102 tokens cached), while the off run's reply re-tokenized
differently and turn 2 prefilled all 62,556 tokens. So compare the per-chunk
trace by K/V size instead:

| K/V held | Footprint, off | Footprint, on |
|---|---|---|
| 660 MiB | 11,536-11,636 MiB | 11,256-11,282 MiB |
| 880 MiB | 11,759-11,906 MiB | 11,247-11,415 MiB |

The memory stays flat while K/V grows, which is what the switch is for. A
fresh 3,006-token chat afterwards brought all 80 slots back
(`slots=80 of 80 kv=0.08G`).

The one sample over target in the on run (11,698 MiB, one second) comes when
K/V grows from 660 to 880 MiB. The new stores are allocated and filled before
the runner gives slots back, so for a moment both sizes are held. Retiring
ahead of a growing `reserve` would remove that spike; not built.

Turn 1's prefill was 77.1 tok/s in the on run against 86.4 off. The on run
started 24 s after twenty minutes of back-to-back runs, so a thermal cause
was likely but unproven. The interleaved check settles it: at short context
no slot is retired, so the switch changes only how slots are allocated, and
the speed is the same (`tools/speed-check.sh`, Vision settings, 2 rounds,
75 s cool-downs, 82ebe662):

| Request | Decode off / on | Prefill off / on | Peak off / on |
|---|---|---|---|
| cold 1.8k document | 15.27 / 15.39 tok/s (+0.8%) | 11.96 / 11.77 s | 10,938 / 10,800 MiB |
| same, warm | 17.23 / 17.26 (+0.2%) | 8.64 / 8.77 s | 11,007 / 10,958 MiB |
| code prompt | 15.24 / 15.47 (+1.5%) | 3.52 / 3.45 s | 10,623 / 10,574 MiB |

The hit rates match (95.2 / 99.2 / 93.6% against 95.2 / 99.2 / 93.5%).
Under HotRod the hashes differ from run to run in both arms, as they do.

## HotRod budget and the Q8_0 n-gram table at 88 slots (2026-12-13)

The daily setup's question: does Unsloth's Q8_0 n-gram table (the second file
of their Q8_0 split, 21.7 GB) do better than the UD-Q4_K_M split's IQ4_NL
table, and which budget? An install with the Q8_0 table (UD-Q4_K_M shard 1
plus Q8_0 shard 2, `--input-gguf`) was built on the internal drive, its
other 46 files hard links to the UD-Q4_K_M install's. Commit 3fd60eee, 88
slots, KV 8-bit. KLD: `TinyTitanCLI --kld-base <ref> --kv-bits 8
--expert-cache-slots 88`, `TINYTITAN_HOTROD=1 TINYTITAN_HOTROD_BUDGET=<b>`,
against the saved Q8_0 logits (code and WikiText, 4 x 4,096 tokens each), one
run per arm. Speed: the server as the client starts it (`--ram-budget 11.2G
--no-mmproj --prompt-cache-mode off`), the 1.8k document cold and warm and the
code prompt, 256 tokens, temperature 0, two interleaved rounds, 120 s
cool-down; the two sessions ran 1.5 hours apart, each with its own Q4 0.05
arm.

| Table | HotRod | KLD code | same top | KLD WikiText | same top | tok/s cold / warm / code |
|---|---|---|---|---|---|---|
| IQ4_NL | 0.05 | 0.0146 +/- 0.0007 | 97.8% | 0.0754 +/- 0.0023 | 90.3% | 15.3 / 17.3 / 15.3 (session 1); 15.7 / 17.5 / 15.8 (session 2) |
| Q8_0 | 0.05 | 0.0141 | 97.8% | 0.0767 | 89.9% | 15.3 / 17.0 / 15.0 |
| Q8_0 | 0.04 | 0.0136 | 98.1% | 0.0687 | 90.2% | 15.0 / 17.3 / 15.3 |
| IQ4_NL | 0.04 | 0.0133 | 97.9% | 0.0706 | 90.0% | 15.3 / 17.5 / 15.2 |
| IQ4_NL | 0.03 | 0.0122 | 97.8% | 0.0631 | 90.3% | 14.7 / 17.2 / 13.8 |
| Q8_0 | 0.03 | 0.0123 | 98.1% | 0.0630 | 90.2% | 14.5 / 17.1 / 14.0 |

- **The Q8_0 table changes nothing measurable**, at either budget, in KLD or
  speed. Its internal copy was deleted; the import stays on the external drive.
- **Each 0.01 step down lowers KLD by about 8%** on both texts; the same top
  token barely moves, so the gain is in the probabilities, not the choices.
- **The cost is mostly on code**: 0.04 is within 2-4% of 0.05, 0.03 is 13%
  slower on the code prompt, as fewer stand-ins mean more reads (round 1 code:
  9,565 / 10,681 / 11,627 MiB of experts read at 0.05 / 0.04 / 0.03).
- The daily entry moved from 0.05 to 0.04.

## Fixes made for Qwen4

| Commit | Change | Effect | Output |
|---|---|---|---|
| fe0756b6 | Staged commits stay on under HotRod for hyper-connection models | HotRod 10.0/11.4 -> 14.5/14.7 tok/s (GGUF) | HotRod output is timing-dependent by design; HotRod-off identical |
| c11e5e45 | Fused hyper-connection gates refuse weights they cannot decode | `TINYTITAN_HC_FUSED=1` no longer stops after 2 tokens | n/a (was opt-in) |
| 051b2436 | Each role's weight width resolved once at load | ~2 ms CPU per token less | identical |
| 25965225 | A token's n-gram rows read concurrently | gather 1.8 -> 0.5 ms | identical |
| 1784f0d1, 6e2ed131 | Tiled affine prefill QMM; bf16 projections batched over tokens | 1,833-token prefill 24-25 s -> 13.1 s | identical (20/20 goldens, 5 models) |
| 9647811c | n-gram tables at Q8_0 and Q5_1 | Unsloth's more precise tables load | n/a |
| cd4b8aff | Embed and stream broadcast in one command buffer | one GPU round trip less per token | identical |
| 0b8a4065, 73647b1c | 8-bit fused hyper-connection gates, on for Qwen4 | +0.3-1.3% decode | identical (unit test at 4 and 8 bits, qwen4-4 golden) |
| e023bef8, 91ae6310 | `TinyTitanRepack --snapshot-only` for GGUF imports | builds a snapshot from parts | n/a |
| a90d8811 | `prepare_qwen4_calibrated.py`, `merge_qwen4_snapshot.py` | the builds above | n/a |
| f7131b5f | Indexer rope over the attention's 64 rotary dims, not 128 | KLD 0.0401 -> 0.0367 | changes past 2,051 keys (longdoc) |
| 40e9afe4 | Images for Qwen4: mRoPE in the indexer, gate opened for the family | images, checked against llama.cpp | text-only identical |
| 5ebc9330 | GDN bf16 a/b ride the 8-bit fused input projection | 120 -> 30 dispatches a token, GDN in_proj GPU -0.7 ms | identical |
| 4c3752fe | HotRod budget 0.05 by default on Qwen4 | KLD 0.170 -> 0.094 under plain `--hotrod` | HotRod output changes (by design) |
| be5fc543 | Spinner for the router and head waits | +2% warm under HotRod | identical |
| 152a7a87 | n-gram gather overlaps layer 0 | gather 0.55 -> 0.01 ms a token | identical |
| d8b5ca81, 00612ba4 | Coarse staged commits under HotRod | warm doc +6%, cold +3%, code ~+3% (HotRod 0.05) | identical (HotRod off unaffected) |
| 1d5dd0f1 | Prefill n-gram rows batched and overlapped; bf16 projections batched | TTFT warm 10.55 -> 9.22 s with the rows below | identical |
| 14f73b12 | GGUF Q4_K / Q5_K / Q6_K / IQ4_XS chunks read whole words | moe phases -0.5 ms each a token, cold TTFT -2.4% | identical |
| 5b25c45e | Opt-in MPP for the gates and n-gram value in prefill | TTFT -0.6 to -2% | changes output (KLD +0.0008); off |
| e2b4f2ba | int8 pair loads, Qwen4 shared-expert shapes | shared expert 2.35 -> 2.02 ms a token | identical |
| 29522d7d | Hyper-connection row layouts; bf16 inject fused | gate reads -8%, attention write -23% | identical |
| b0bcf47f | Decode key selection on the GPU for Qwen4 | +12% at 9.2k tokens under HotRod | identical (verified 40/40) |
| 9456f987, 6742e384 | Indexer key caches follow the K/V cache and count in `--ram` | 0.70-0.78 GiB less resident; Q4 steady 11.11 -> 10.35 GiB | identical (golden, 8k/12k prompts) |
| f968ca2b, 75838661 | Expert slots resident through one residency set per model, on by default | launch -1.5 ms a token: +2-4% decode under HotRod 0.05, ~+1% off | identical (20/20 goldens, 5 models) |
| a1da254c | Every family's prompt-cache snapshot is a mapping | a turn's snapshot (0.4-0.7 GB at 33-62k) no longer stays resident | identical bytes (unit test), goldens |
| 6f967a12 | Prefill key selection on the GPU, scratch bounded and planned | scratch 68 MiB at any length (was ~1 GiB at 128k); prefill +22% at 34k | identical (verify 60/60, goldens) |
| 46645f01 | A suspension after each prefill chunk | replaced K/V and scratch freed per chunk, not at the end of the reply | identical (goldens) |

## How to go back

- Code: tag `qwen4-pre-hc8` is the tree before the fused-gate work;
  `TINYTITAN_HC_FUSED=0` turns the gates off at run time. Every change above is
  its own commit and reverts alone.
- Models: the GGUF install is unchanged and still the best quality; the
  hybrid's snapshot is its backup. The model log (`tools/model_manager.sh
  log`) records each build, copy and deletion.
- HotRod: plain `--hotrod` is budget 0.05 on Qwen4 since 4c3752fe;
  `--hotrod-budget 1e30` gives the old unbounded behaviour. Every decode change of 2026-12-04 has a switch:
  `TINYTITAN_DECODE_WAIT=block`, `TINYTITAN_GDN_AB_FUSED=0`,
  `TINYTITAN_PLE_GATHER=inline`, `TINYTITAN_DECODE_STAGES=all`.
- Tier 2: tag `qwen4-pre-tier2` (13ded259) is the tree before it. Switches:
  `TINYTITAN_PLE_PREFILL_GATHER=per-token` (or `sync`),
  `TINYTITAN_BF16_PREFILL_ROWS=1`, `TINYTITAN_HC_ROWS=0` (the layout itself:
  `TINYTITAN_HC_P1_ROWS`, `_P2_STEPS`, `_INJ`), `TINYTITAN_INT8_PAIR_LOADS=0`,
  `TINYTITAN_QSA_GPU_SELECT=0`. The word loads have no switch; revert
  14f73b12.
- Long-prompt memory (2026-12-07): `TINYTITAN_QSA_PREFILL_SELECT=cpu` selects
  on the host again (`=verify` runs both and logs each layer-chunk), and
  `TINYTITAN_PREFILL_YIELD=0` drops the per-chunk suspension.
- Elastic slots are off unless `TINYTITAN_ELASTIC_SLOTS=1`; off, slots are
  allocated and held as before. `TINYTITAN_ELASTIC_COVERED_TOKENS=<n>` moves
  the point where slots start going back (the plan's covered context by
  default).
- Goldens: `benchmark/golden/Mac16,12/qwen4-35b-a3b-ud-q4_k_m*.txt` were
  captured at 4246d137, and longdoc again at 3b7efc21 (agreed 2026-12-05),
  because the indexer rope fix (f7131b5f, KLD 0.0401 -> 0.0367) changes it.
  The new output stops after two lines of the raw prompt's own style, where
  the old one answered after a stray tag; KLD, not this raw-prompt hash, is
  the quality evidence. To compare against the old file: `git show
  4246d137:"benchmark/golden/Mac16,12/qwen4-35b-a3b-ud-q4_k_m-longdoc.txt"`. Ornith and Gemma 4 goldens pass after the vision work.
- Images: `--no-mmproj`, or removing the two links in `~/.tinytitan/mmproj`,
  serves Qwen4 text-only again.
