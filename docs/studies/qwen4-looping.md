# Looping Qwen4's middle layers

**Status (2026-12-05): built, no gain on the 4-bit model, stopped.** The code is
in the engine and off by default. `TINYTITAN_LOOP_ADAPTER` turns it on.

Looped-Qwen4-35B-A3B (`sliderforthewin` on Hugging Face, code at
`jasontitus/loopedqwen`) is a 22.8 MB add-on for the unchanged Qwen4 weights. It
runs layers 12 to 27 three times per token (T = 3) instead of once. Its model
card reports better answers on one coding benchmark, measured on the FP8 model.

## Result

Qwen4 UD-Q4_K_M, HotRod off, 80 expert slots, 8-bit K/V, 8,188 scored positions
per text, commit 9a0031c0. T = 1 is the normal model:

| Text | PPL, T = 1 | PPL, T = 3 | Change per token, 95% interval |
|---|---|---|---|
| WikiText-2 | 5.6295 | 5.6199 | -0.0057 to +0.0023 nats |
| Held-out code | 1.2891 | 1.2892 | -0.0015 to +0.0016 nats |

- **No measurable gain.** Both intervals contain zero. Both exclude the
  0.0075-nat gain the add-on's authors report.
- **No change in KLD.** Against Q8_0 on WikiText it is 0.0367 at T = 1 and 0.0372
  at T = 3.
- **Slower.** A 4,096-token chunk took 1.37x as long on WikiText and 1.27x on
  code. These runs had no cool-downs, so the figures are rough.

Two explanations fit, and this test cannot tell them apart. The authors may have
validated on text like their training data. Or the gain may depend on the FP8
weights the add-on was trained on. The one benchmark that moved in their own
scorecard is LiveCodeBench v6, 29 to 40 of 60. Their identical-model control
moved that suite by 4-5 problems.

## Switches

| Variable | Meaning |
|---|---|
| `TINYTITAN_LOOP_ADAPTER=<file>.safetensors` | the add-on, with its `.json` beside it; runs at the add-on's own pass count |
| `TINYTITAN_LOOP_ADAPTER=identity` | every extra pass equals the first (a parity test) |
| `TINYTITAN_LOOP_PASSES=<n>` | 1 turns the loop off; any other value must equal the add-on's `num_passes` |

A runner with the loop on prints `Stowaway loop passes=3 core=12..<28 …` on
stderr.

## How it works

Layers 0-11 and 28-39 run once. For layers 12-27:

- **Pass 0** runs the layers normally. Its input is saved as the anchor.
- **Later passes** start from the anchor plus a small mix of the previous pass's
  output. At layers 15, 19, 23 and 27 a second small mix is added.
- **Each pass has its own state:** K/V rows, sparse-attention keys and
  linear-attention state. The router runs again on each pass. Weights and the
  expert cache are shared.

The gates are small: each extra pass starts from about 98.5% anchor.

The code is `RealForwardRunner+CoreLoop.swift`, `CoreLoopAdapter.swift` and
`Metal/Loop/coreloop.metal`. The kernels compile only when the loop is on.

## Checks

All on UD-Q4_K_M at commit aff4b880:

| Check | Result |
|---|---|
| Golden `qwen4-4`, loop off | all 4 prompts byte-identical |
| Golden `qwen4-4`, `identity`, 3 passes | all 4 byte-identical |
| Entry and mixers against a float64 NumPy reference (250 cases) | worst error 0.998 half-precision ulp |
| Batched against one-token prefill, KL over 23 positions | 4.7e-4 with the loop, 5.9e-4 without |

## Limits

- Each extra pass adds about 25 MB of linear-attention state, 4 layers of K/V, and
  4 key buffers of about 84 MB each at a 262k context. `--ram` does not count
  them.
- The reference's LoopCD option and its router and LoRA variants are refused.
- Prompt-cache snapshots do not record which add-on made them. One made with a
  different pass count is refused, but one made by another add-on with the same
  count is reused. Clear the prompt cache after changing add-ons.
- T = 2 was not measured. Its add-on exists.

It would be worth another look only if an add-on is trained on 4-bit weights, or
shows gains on held-out text.

The full dated notebook, with every intermediate measurement, is in git: `git show pre-cleanup-2026-12-21:docs/qwen4-looping-plan.md`.
