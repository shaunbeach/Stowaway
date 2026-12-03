# Parity with transformers and llama.cpp

The golden check (`tools/golden-baseline.sh`) compares Stowaway with an older
Stowaway: it catches a change in output, not a mistake the engine has always
made. Two tools compare it with other implementations instead.

## Chat templates: `tools/template_parity.py`

```bash
tools/template_parity.py --install <install-dir> [--effort minimal]
```

Renders the 20 prompts of `benchmark/parity/prompts.json` (single-turn,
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

The six disagreements are at llama.cpp margins of 0.05-0.25 nats. Results and
logs: `/Volumes/T7/LLMs/parity-2026-11-30` on the maintainer's drive.
