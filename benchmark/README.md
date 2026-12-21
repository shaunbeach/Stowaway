# Benchmarks and measurements

| Folder | What | Needs a model |
|---|---|:---:|
| [golden/](golden/README.md) | The stored outputs every engine change must reproduce byte for byte | yes |
| `quality/` | Perplexity and answer comparisons between two installs, and how far a quantized tensor is from its source | yes |
| `dflash/` | A numpy reference for the DFlash2 drafter, and what its passes should cost ([study](../docs/studies/qwen4-dflash.md)) | traces from one |
| `memory/` | Agent memory: long multi-session scenarios, and how well the side engine answers ([tasks](../docs/reference/side-engine-tasks.md), [prompts](memory/master-prompts.md)) | yes |
| [ane-prefill/](ane-prefill/README.md) | Reading prompts on the Neural Engine against the GPU | yes |
| `watchdog_calibrate.py` | How the [watchdogs'](../docs/reference/watchdogs.md) thresholds were measured | no |

Three things people look for here are elsewhere:

- **Speed** of a server setup: `tools/speed-check.sh`, with the protocol in
  [AGENTS.md](../AGENTS.md).
- **KL divergence** against a llama.cpp reference: `TinyTitanCLI --kld-base`.
- **Results**: [docs/studies/](../docs/README.md). Raw logs are not kept in the
  repository.

A script's tests sit beside it. `tests/run_python.sh` runs them all; none needs a
model.
