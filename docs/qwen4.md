# Qwen4 35B-A3B on Stowaway

What was done to make Qwen4 fast on the 16 GB M4 Air, what each step measured,
and how to go back. Measurements follow AGENTS.md's protocol unless a line
says otherwise: interleaved arms, 75 s cool-down, two rounds, `/bin/bash`,
`--ram 10`, KV 8-bit, prompt cache off, temperature 0.

## Installs

| Install (model ID) | Experts | Residents | Size on the internal drive |
|---|---|---|---|
| `qwen4-35b-a3b-ud-q4_k_m` | Unsloth UD-Q4_K_M: IQ4_XS gate/up, Q5_K down, Q5_K/Q6_K in the last layers (~5.0 bits a weight, 1.97 MB an expert on average) | 8-bit affine | 32.4 GB, holds the 11.5 GB IQ4_NL n-gram table |
| hybrid, `qwen4-35b-a3b-ud-q4_k_m_r4` | the GGUF install's, byte for byte (hard-linked) | 4-bit affine, imatrix-calibrated; embedding, LM head, routers 8-bit | ~1.5 GB of its own |
| C1-style, `qwen4-35b-a3b` | 4-bit affine, imatrix-calibrated (1.77 MB) | 8-bit affine | 20 GB |
| res4, `qwen4-35b-a3b-q4_res4` | the C1-style build's (hard-linked) | as the hybrid | ~2.5 GB of its own |

The hybrid reads the GGUF install's n-gram table through
`ngram_table.location` (same SHA-256), and its expert files are hard links to
the GGUF install's, so deleting either keeps the other whole. Its snapshot,
`/Volumes/T7/LLMs/gguf/qwen4-35b-a3b/snap-hyb`, is the backup (reinstall:
`TinyTitanRepack --input-snapshot`, ~10 minutes).

The C1-style and res4 builds lost to these two on both quality and speed and
were deleted on 2026-12-04 with their snapshots; the commands below rebuild
them from `qwen-src` (the BF16 release, kept on the T7 with the Q8_0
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
  (`--hotrod-budget 0.05`: at most 5% of a token's routing weight per layer
  is served by a stand-in expert) halves that, as it did on Qwen 3.6 C1.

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
D=/Volumes/T7/LLMs/gguf/qwen4-35b-a3b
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

## How to go back

- Code: tag `qwen4-pre-hc8` is the tree before the fused-gate work;
  `TINYTITAN_HC_FUSED=0` turns the gates off at run time. Every change above is
  its own commit and reverts alone.
- Models: the GGUF install is unchanged and still the best quality; the
  hybrid's snapshot is its backup. The model log (`tools/model_manager.sh
  log`) records each build, copy and deletion.
- HotRod: no default was changed. `--hotrod-budget 0.05` is a flag.
- Goldens: `benchmark/golden/Mac16,12/qwen4-35b-a3b-ud-q4_k_m*.txt` were
  captured at 4246d137 and still pass.
