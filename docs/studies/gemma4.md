# Gemma 4 26B-A4B on Stowaway

The lab notebook for Gemma 4: what was measured, how, and what it says. To
install the model, see [models.md](../guides/models.md#gemma-4-26b-a4b). Earlier Gemma
work (the November GGUF import and its first measurements) is in
[gguf-import.md](gguf-import.md#gemma-4-26b-a4b-unsloths-ggufs).

## UD-Q4_K_XL panel (2026-12-20)

Unsloth's `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (17.0 GB, commit `c099eb48`),
installed with `tools/add_model.sh --gguf-file` as
`gemma-4-26b-a4b-it-ud-q4_k_xl` (15.8 GiB: experts Q4_K gate/up with Q5_1
down, Q5_K/Q8_0 in the last layer; residents 8-bit; 3.7 MB a typical expert, 4.8 MB in the last layer). It
takes the tuned Gemma profile row (prefetch 1, wired cache). The vision
projector is not needed: Gemma reads images through its turbo-fieldfare
vision pack. Build: commit `10bbbb0c` (`dashboard-with-audit-fixes`, which is
`main` plus the dashboard and the audit fixes of 2026-12-20; no Gemma code
differs from `main`).

**Checks.** `golden-baseline.sh --check gemma4-4` (the MLX install) passes,
all four prompts byte-identical. With HotRod off, all seven timed runs of the new
install gave the same output (one hash per prompt), on both drives and at both
slot counts. Basic chat answers are right, in English and German.

### Memory and swap

`--ram 11.2 --no-mmproj --prompt-cache-ram 0`, the Qwen4 daily target, plans
**64 slots** (of 128 experts a layer; estimate 10.53 GB). `--ram 10.5` and
`--ram 10` plan 48, `--ram 11.5` 72. A 32,079-token prompt, then 256 tokens,
with swap sampled every second:

| Drive | Target | Slots | HotRod | Prefill | Writing | Peak footprint | New swap / swapped out |
|---|---|---:|---|---|---:|---:|---|
| internal | 11.2 | 64 | off | 206 s (156 tok/s) | 11.4 tok/s | 11.02 GiB | 619 / 659 MB |
| internal | 11.2 | 64 | 0.04 | 207 s (155 tok/s) | 12.4 tok/s | 11.01 GiB | 0 / 66 MB |
| internal | 10.5 | 48 | off (2 runs) | 207-208 s (155 tok/s) | 9.8-10.0 tok/s | 9.32 GiB | 0 / 0 MB |
| external | 11.2 | 64 | off (2 runs) | 255-264 s (122-126 tok/s) | 6.5-7.0 tok/s | 11.02 GiB | 348 / 644 MB, then 0 / 0 |
| external | 11.2 | 64 | 0.04 | 265 s (121 tok/s) | 8.0 tok/s | 11.01 GiB | 0 / 0 MB |

At 64 slots the server's own footprint stays flat; what swaps is the rest of
the Mac. As the footprint passes about 11.0 GiB early in the prefill, macOS
pushes 0.35-0.6 GB of other processes out in a few seconds, once: the run
after it, on the same session, swapped nothing. **`--ram 10.5` (48 slots) is
the setting with no new swap at 32k**; `--ram 11.2` is faster and costs that
one-time push. Measured with the Mac otherwise idle; with heavy apps open,
the push at 11.2 would be larger.

### Quality

Mean KL divergence from Unsloth's Q8_0 of the same model, imported the same
way (`gemma-4-26b-a4b-it-q8_0`, run at 32 slots, HotRod off), measured inside
the model's turn of a chat-templated conversation: `TinyTitanBench kvdump` /
`kvscore`, a 4,096-token window, 8-bit K/V, the last 1,536 positions scored on
the prose text (the November test's) and the last 1,024 on each of two code
texts (C and Python, from the Qwen4 code set, framed as "continue this
source code"). The scorer took `TINYTITAN_EXPERT_CACHE_SLOTS` so each arm ran
at the slots it is timed with; that switch is in the server already and not
yet in `kvdump`.

| HotRod | Slots | Prose KLD | p99 | Same top | Code KLD | Same top |
|---|---:|---:|---:|---:|---:|---:|
| off | 64 | 0.053 ± 0.009 | 0.80 | 96.4% | 0.029 ± 0.008 | 99.1% |
| 0.02 | 64 | 0.067 ± 0.009 | 1.26 | 95.0% | 0.030 ± 0.008 | 99.0% |
| 0.04 | 64 | 0.090 ± 0.011 | 1.55 | 94.3% | 0.045 ± 0.011 | 98.8% |
| 0.06 | 64 | 0.101 ± 0.013 | 1.88 | 93.8% | 0.053 ± 0.012 | 98.5% |
| 0.04 | 48 | 0.119 ± 0.015 | 1.93 | 93.4% | 0.063 ± 0.013 | 98.5% |

(Code: the mean of the two texts; C alone off / 0.02 / 0.04 / 0.06 0.032 /
0.029 / 0.032 / 0.031, Python 0.025 / 0.031 / 0.058 / 0.075.) The median
KLD on code is 0: almost every code position is certain, and a few dozen
positions carry the mean, so the code column's steps below 0.04 are within
its noise. On prose each 0.02 of budget costs about 0.015-0.025.

- **HotRod off matches the November UD-Q4_K_S** on the same prose text
  (0.053 against 0.056; that file has Q5_0 down projections where this one has
  Q5_1) and is far ahead of the IQ4_XS (0.130) and the MLX 4-bit install
  (0.657).
- **48 slots raise HotRod's loss by about a third** (0.090 -> 0.119 prose at
  0.04): more experts are missing, so more stand in.

### Speed

`bench.py` (the requests of `tools/speed-check.sh`: a 1,868-token document
with the expert cache cold, the same document again warm, then a 64-token
code prompt; 256 greedy tokens each, reasoning off), one server per run,
`--ram-budget <target> --no-mmproj --kv-bits 8`, prompt cache off; four arms,
two rounds, the second in reverse order, 75 s cool-downs. Ranges are the two
rounds.

**Internal SSD, `--ram 11.2` (64 slots)**

| HotRod | tok/s cold / warm / code | Hit rate cold / warm / code | SSD MB/s, code | Peak footprint |
|---|---|---|---:|---:|
| off | 11.9-12.0 / 14.4 / 13.0-14.2 | 95.1 / 97.7 / 93.9% | 737-801 | 10.71 GiB |
| 0.02 | 12.9-13.0 / 15.3-15.4 / 15.4-15.6 | 96.4 / 98.6-98.8 / 95.2-95.3% | 682-689 | 10.71 GiB |
| 0.04 | 13.4-13.7 / 15.9 / 16.0-16.1 | 97.0-97.1 / 99.2 / 96.2-96.3% | 553-563 | 10.71 GiB |
| 0.06 | 14.1 / 16.2 / 16.9-17.0 | 97.5 / 99.4 / 96.8% | 505-506 | 10.73 GiB |

**Internal SSD, `--ram 10.5` (48 slots, no swap at 32k)**

| HotRod | tok/s cold / warm / code | Hit rate cold / warm / code | SSD MB/s, code | Peak footprint |
|---|---|---|---:|---:|
| off | 10.1-10.2 / 11.2-11.5 / 10.3-10.9 | 91.1 / 93.7 / 88.7% | 1,084-1,142 | 9.02 GiB |
| 0.02 | 11.2-11.5 / 13.0-13.3 / 12.0-12.4 | 93.6-93.8 / 96.2 / 91.1-91.2% | 981-1,025 | 9.04 GiB |
| 0.04 | 12.4-12.6 / 13.9-14.5 / 13.0-13.9 | 95.4 / 97.4 / 93.0-93.2% | 843-882 | 9.04 GiB |
| 0.06 | 13.0-13.2 / 14.8-14.9 / 15.2-15.5 | 96.1-96.3 / 98.0 / 94.3-94.5% | 792-806 | 8.83 GiB |

**External drive (Samsung T7, USB), `--ram 11.2` (64 slots)**

| HotRod | tok/s cold / warm / code | Hit rate cold / warm / code | SSD MB/s, code |
|---|---|---|---:|
| off | 6.6-6.7 / 9.7-9.8 / 6.3-7.0 | 94.8 / 97.5 / 93.7% | 369-409 |
| 0.02 | 7.4-7.7 / 11.6-12.2 / 7.5-7.8 | 95.5 / 98.3-98.5 / 94.7-94.8% | 371-378 |
| 0.04 | 8.3 / 13.5-13.7 / 9.5-10.0 | 96.2-96.3 / 99.1 / 96.0-96.1% | 356-364 |
| 0.06 | 8.6-8.7 / 14.3-14.7 / 10.9-11.8 | 96.7 / 99.3 / 96.5-96.6% | 353-379 |

Prefill of the document: 9.0-9.3 s on the internal SSD (about 205 tok/s
cold, 240 warm), 23.4-23.9 s on the external drive.

What it says:

- **Gemma gains less from HotRod than Qwen4** because it misses less: with
  HotRod off, 94% of the code prompt's experts are already in memory at 64
  slots (Qwen4 at 80 slots: 78%). Budget 0.04 adds 15-20% on code and
  10-14% on the document, where Qwen4 more than doubles its code speed.
- **The drive matters more than the budget below 64 slots.** The external
  drive halves cold and code speed with HotRod off.
- **At 0.04 Gemma is level with the Qwen4 daily setup** on code (16.0 against
  15.2 tok/s) and behind it on a warm document (15.9 against 17.5).

### Where a token's time goes

`TINYTITAN_KERNEL_SPLIT=1 TINYTITAN_KERNEL_STATS=1`, internal SSD, 64 slots,
HotRod 0.04, the warm document (15.9 tok/s, 62.7 ms a token), GPU ms a token
by stage:

| Stage | ms | Share |
|---|---:|---:|
| Routed experts: gate/up, down, the cached-hit pass | 13.4 | 21% |
| Attention: sliding-window layers (25) and full layers (5) | 12.1 | 19% |
| Attention input: norm and Q/K/V projections (8-bit) | 8.3 | 13% |
| Output head: the tied 262,144 x 2,816 embedding (8-bit) | 7.6 | 12% |
| Dense MLP beside the experts (8-bit) | 6.3 | 10% |
| After attention: output projection and norms (8-bit) | 5.1 | 8% |
| Router and small steps | 2.2 | 4% |
| Not on the GPU (CPU, waits) | ~7.6 | 12% |

On the code prompt (short context) attention falls to 2.4 ms and the rest is
the same, which is why code runs faster than the document there.

- **Two fifths of every token is the resident 8-bit weights** (27 ms), read
  in full each step whatever the cache holds; the experts, which the SSD and
  HotRod affect, are a fifth. That is why Gemma stops near 16 tok/s even at a
  99% hit rate, and why the November MLX 4-bit install (4-bit residents) wrote
  about 20 tok/s with far worse quality.
- **Sliding-window attention is the largest single stage** at chat lengths
  (0.46 ms a layer at a full 1,024-key window). A barrier-free GQA kernel
  measured 0.23 ms in November but changes the summation order (a numerics
  change, not made).

Leads: 4-bit residents (the Qwen4 hybrid's recipe; on Qwen4 it
cost +0.065 KLD; tried for Gemma and rejected, below); a 4-bit or two-step output head; the barrier-free
sliding-window kernel. Each changes output and would need a quality
comparison first; the last two are not built.

### 4-bit resident weights, rejected (2026-12-21)

The first lead was tried and rejected. An importer option at tag
`archive/gemma4-qat-residents` (`TinyTitanRepack --resident-bits 4`, unmerged) writes
every resident weight but the router at 4 bits, group 64. Two builds: the
regular UD-Q4_K_XL (R4) and Unsloth's QAT GGUF (`gemma-4-26B-A4B-it-qat-GGUF`,
every weight Q4_0, regrouped from 32 to 64 values). Both freed room for 16-24
more slots at `--ram 11.2` and ran 30-45% faster with HotRod off (R4:
14.4 / 18.7 / 20.0 tok/s cold / warm / code, 80 slots). Chat-turn KLD against
the Q8_0 rose from 0.053 to 0.611 on prose (R4) and 0.456 (QAT), and R4
agreed with llama.cpp on 91.9% of top tokens against 98.8%.

R4's next-token log-probability on real code matched the Q8_0, so a task
test settled it: the six C and Python tasks of the Qwen4 code test, greedy
plus three seeds at Gemma's sampling defaults, a 4,096-token cap and one fix
turn with the grader's feedback.

| | UD-Q4_K_XL | R4 |
|---|---:|---:|
| Solved first try (of 24) | 14 | 1 |
| Solved after one fix | 16 | 4 |
| Hidden tests passed | 315 / 352 | 108 / 352 |
| First tries that hit the cap | 2 | 22 |
| Answers with stray words in other scripts | 0 of 34 | 19 of 47 |

The QAT file is also worse than the regular one before any regrouping: run
with 8-bit residents, its KLD is 0.395 on prose and its code log-probability
falls (-1.17 against -1.03 on C). The UD-Q4_K_XL with 8-bit residents stays.

### Daily setting

`--ram 11.4 --prompt-cache-ram 0`, HotRod off: **72 slots** (estimate 11.37
GB; slots come in steps of eight, 0.84 GB each for this model, so 11.2 stops
at 64). One reply each on the internal SSD: an essay at 16.0 tok/s and a C++
answer at 16.9 tok/s, 98.1-98.5% expert hit rate; with HotRod 0.02 at 72
slots, 17.1 and 17.5. Not run through the panel, and not tried with a 32k
prompt. On the external drive HotRod is worth more (code 6.7 against 9.8
tok/s at 0.04, 64 slots).

### Agreement with llama.cpp

`tools/llama_parity.py` on the same GGUF ([parity.md](../contributing/parity.md)): 20
greedy prompts, 606 positions, llama.cpp on the CPU against Stowaway, HotRod
off. **Same top token 98.84%; top-10 KL mean 0.0019, median 0, p99 0.028**,
level with the November IQ4_XS (99.01%, 0.0021). The seven disagreements are
near-ties: llama.cpp's own top-1 margin is 0.06-0.26 nats at six of them and
0.80 at the seventh; the German prompt's two
answers agree for 12 tokens and then pick a different near-tie. The typo seen
in the first German answer ("Gasmolekküle") is the model's at this
quantization, not a Stowaway fault: nothing here separates the engines.

## Audit sweep: Phases 1 & 4 (2027-01-01)

Commit `e0e5d298` on `gemma-4-26b-a4b-it-ud-q4_k_xl` (16 GB M4 Air):

- **Phase 1 bit-identical fixes (shipped):** Eliminated the duplicate `kProj(x)`
  GEMV on Gemma 4's 5 `attentionKEqV: true` full-attention layers (decode and
  prefill), fixed the Single-CB + Tempo `outWeights` data race with per-slot
  weight buffers, and inlined single-expert misses in `expert_io.c`.
- **Phase 3.2 `STOWAWAY_PREFILL_SMALL_ROW_MOE=1` (promoted to default `1`):**
  Byte-identical on `gemma4-4` (4/4 goldens) and active for Gemma 4's GGUF
  routed experts.
- **Phase 4.2 barrier-free shared-KV SWA (`STOWAWAY_GEMMA4_FAST_SWA=1`, opt-in,
  default `0`):** Wired `attn_ring_slot` into a barrier-free shared-KV decode
  kernel for Gemma 4's 25 SWA layers (`headDim=256`, `qPerKV=2`, `window=1024`).
  - **Kernel A/B (wrapped 1,024-token ring, 2 rounds, 75 s cool-down):**
    `attn_softmax_swa` GPU time dropped **84.9%** (`705.9 → 106.4 ms` across
    1,575 dispatches, **6.63× faster**, `−9.5 ms/tok`).
  - **Quality (`kvdump`, `ctx=1408`, `scored=128`):** median KLD `0.000024`,
    mean KLD `0.00514`, `same top` `98.44%`, mean `logp(target)` `-1.2682 → -1.2610`.
  - **Live internal-NVMe quick check (`--ram 11.2`, `--tempo-budget 0.05`):**
    exact `15.0 tok/s`, baseline Tempo `16.7 tok/s`, **`FAST_SWA=1` `20.0 tok/s`
    (+19.8%, matching the `−9.5 ms/tok` profiler prediction)**, and
    `FAST_SWA=1 + --tempo-rollback --tempo-rollback-p 0.45` **`19.0 tok/s`**
    (zero GDN overhead on Gemma 4). Kept opt-in pending a deliberate golden
    re-capture.

### Tried and dropped

| What | Result | Why |
|---|---|---|
| `SharedExpertInt8` / `DequantInt8GEMV` 8-byte vectorization (`dequant_int8_gemv_vec`, 2027-01-01) | Isolated `shared_expert` GPU `808.1 → 789.4 ms` (−2.3%, noise), decode `4.305 → 4.317 tok/s` (+0.3%); median KLD `2.2e-5`, max `0.29` | Scalar `dequant_int8_gemv_simd` already saturates M4 DRAM bandwidth on the 17.8 MB/layer shared weights; dropped rather than keeping a non-bit-identical path for zero gain |
