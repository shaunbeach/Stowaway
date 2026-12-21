# Parity with transformers and llama.cpp

The golden check (`tools/golden-baseline.sh`) compares Stowaway with an older
Stowaway: it catches a change in output, not a mistake the engine has always
made. Two tools compare it with other implementations instead.

## Chat templates: `tools/template_parity.py`

```bash
tools/template_parity.py --install <install-dir> [--effort minimal]
```

Renders the 20 prompts of `tools/testdata/parity/prompts.json` (single-turn,
system prompt, code, maths, other languages) through the install's chat
template twice, by Stowaway (`TinyTitanBench parity-tokens`, thinking off)
and by Python's jinja2 with transformers' settings (`trim_blocks`,
`lstrip_blocks`, its `{% generation %}` tag), and compares the text. It needs
no model run, only the tokenizer, and jinja2 in the `python3` it runs under.
Inkling 2 cannot turn thinking off, so Stowaway renders "off" as its lowest
level, minimal (effort 0.1): check it with `--effort minimal`.

Found with it (2026-11-30): swift-jinja implements whitespace control for
`{%- -%}` and `{{- -}}` but not for comments, so the blank line before Gemma 4's
`{#- Pre-scan ... -#}` reached every Gemma chat as a newline after `<bos>`
(and a second one after a system turn). `GFTokenizer.sanitizeChatTemplate`
now applies a comment's dashes itself. All 20 prompts match transformers for
both Gemma 4 installs, Inkling 2, Maxwell, Flint and LFM2.5. The ChatML
families (Qwen, Ornith) use Stowaway's own renderer for plain chats.

## Logits: `tools/llama_parity.py`

```bash
tools/llama_parity.py --install <stowaway-install> --gguf <the same GGUF> --out <dir>
```

After RustingStrata's parity gate. For an install imported from a GGUF
(`tools/add_gguf.sh`), so both engines read the same weights:

1. `TinyTitanBench parity-tokens` renders the prompts and writes the token ids.
2. llama-server (127.0.0.1, CPU) gets those ids verbatim and returns its greedy
   continuation (32 tokens) with its top-10 log-probabilities at every step;
   cached as `<dir>/reference.json`.
3. `TinyTitanBench parity-score` teacher-forces the prompt and that
   continuation through Stowaway (16-bit KV, HotRod off, the family's final
   softcap applied) and records its top 10 and its log-probabilities for
   llama.cpp's top-10 ids.
4. The script reports how often the top token agrees, the KL divergence over
   llama.cpp's top 10, and the worst positions with llama.cpp's own top-1
   margin (a disagreement at a margin of a few hundredths is a near-tie).

Raw text (llama-perplexity's wikitext KLD) is the wrong yardstick for an
instruct model like Gemma 4: there llama.cpp's own Q8_0 scores PPL 23,709, and
Stowaway against llama.cpp on identical weights already gives mean KLD 0.53.
Inside a chat turn the two agree:

| Install (same GGUF both sides) | Positions | Same top token | Top-10 KL mean / median / p99 |
|---|---|---|---|
| Gemma 4 26B-A4B UD-IQ4_XS | 604 | 99.01% | 0.0021 / 0.0000 / 0.035 |
| Gemma 4 26B-A4B UD-Q4_K_XL (20 December) | 606 | 98.84% | 0.0019 / 0.0000 / 0.028 |
| Qwen4 35B-A3B UD-Q4_K_M | 593 | 97.64% | 0.0189 / 0.0001 / 0.374 |

The six disagreements are at llama.cpp margins of 0.05-0.25 nats. Results and
logs: `<external drive>/LLMs/parity-2026-11-30` on the maintainer's drive.

### Qwen4

Measured 2026-12-04, dev build on branch `qwen4-gguf`, the install on the
internal SSD, llama.cpp built from its Qwen4 support (`qwen4exp`).

- Chat turns (`tools/llama_parity.py`, the table above): 97.64% the same
  top token. Unlike Gemma's, several disagreements are at llama.cpp margins
  of 0.5-1.1 nats, and the German prompt's first answer token has the top
  two at p 0.91 / 0.05 here against 0.51 / 0.39 in llama.cpp.
- Raw text (`llama-perplexity --kl-divergence-base`, 2 chunks of 4,096
  tokens of WikiText-2, then `TinyTitanCLI --kld-base`): mean KLD 0.0225,
  median 0.0080, 99% 0.254, same top 93.5%, PPL 7.279 against 7.224. With a
  16-bit KV cache the first chunk scores 0.02547 against 0.02546 at 8-bit, so
  the cache is not the cause.
- Where it is not: per-layer dumps on the German prompt (llama.cpp's
  `llama-eval-callback` against `TINYTITAN_ACT_DUMP`) agree at each attention
  layer to 1-4% for every row; layer 3's router, recomputed from the GGUF's
  F32 weights and from bf16-rounded ones, picks llama.cpp's experts for every
  row checked; the n-gram hash constants and the EOS cut match llama.cpp's;
  the sparse indexer keeps every key block at these lengths. The difference
  grows gradually through the 40 layers instead of entering at one stage.
- Not tried, and no longer needed (next item): keeping `ple_value` (BF16 in the GGUF) at bf16 rather than
  8-bit; the router in F32 (bf16 here); the hyper-connection mixing and its
  four residual streams in f32.
- **After the indexer rope fix (f7131b5f) the gap is gone where it counts.**
  The 0.0225 above was measured before it. Measured 2026-12-06 against the
  Q8_0 instead, on the same 4,094 WikiText positions (the first two 4,096-token
  chunks): llama.cpp's own UD-Q4_K_M scores mean KLD 0.0345 (same top 92.1%),
  Stowaway's 0.0335; paired per position the difference is -0.0010 (SE
  0.0009). For UD-Q3_K_XL over all four chunks: llama.cpp 0.0554, Stowaway
  0.0553 (`docs/studies/qwen4.md`). Stowaway's arithmetic adds no measurable loss
  against the reference, so the untried items above would have nothing to
  recover in KLD.

Logs: `<external drive>/LLMs/gguf/qwen4-35b-a3b/{kld,parity}` on the maintainer's
drive.

