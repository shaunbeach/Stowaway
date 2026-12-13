# Stowaway: quickstart

Stowaway runs big mixture-of-experts models (Qwen4 35B, Ornith 1.5 35B,
Qwen3.8 Flash 125B, Gemma 4 26B…) on a 16 GB Mac by streaming their experts from the SSD. It
began as [TinyTitan](https://github.com/Pummelchen/TinyTitan) 5.10: it reads
prompts several times faster, and keeps writing at full speed in long
conversations (see [What's changed](#whats-changed)).

**Already set up on this Mac?** Start at [Everyday use](#everyday-use). The
steps below set everything up from nothing, for example on a new Mac.

---

## 1. Get Stowaway

You need Apple's developer tools. If `swift --version` doesn't work, run
`xcode-select --install`.

```bash
cd ~/Documents
gh repo clone shaunbeach/Stowaway
```

(`gh` is GitHub's tool: `brew install gh`, then `gh auth login`.)

## 2. Install it

```bash
cd ~/Documents/Stowaway
tools/install_optimized.sh
```

This builds Stowaway (a few minutes the first time) and installs all of its
programs -- the server, `TinyTitanCLI`, `TinyTitanRepack` and `TinyTitanBench`
-- into `~/.tinytitan/bin` with their GPU code. It ends with
`Installed Stowaway (<commit>)` and creates the `stowaway` command in
`~/.local/bin` (it tells you if that folder needs adding to your `PATH`). No
backup copies are kept: to go back to an older version, check out that commit
and run it again.

The `~/.tinytitan` folder name is inherited from TinyTitan and kept on
purpose. You don't need upstream TinyTitan's own installer; if you have run it,
don't run it again, because it puts its stock server back (if that happens, run
`tools/install_optimized.sh` again).

## 3. Add a model

```bash
stowaway add-model https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B
```

It checks that Stowaway can run the model and asks three things:

- **Name:** type `ornith-1.5-35b-a3b`. The suggested name has the publisher in
  front (`ornith-ai-…`), which keeps a fine-tune from taking a catalogue
  model's name, but then the install misses Ornith's measured speed settings.
- **Width:** **4-bit**, about 20 GB.
- **Drive:** the internal one (`~/.tinytitan/models`) unless it is short of space.

It then downloads (about 70 GB, one piece
at a time), converts, installs and verifies it in `~/.tinytitan/models`. The
first run also sets up the Python packages the converter needs, in
`~/.tinytitan/converter-venv`. Converting needs about 50 GB free while it runs.

## 4. Start the server

```bash
stowaway --ram 10 --thinking on
```

| Part | Why |
|---|---|
| port 8081 | `stowaway` uses it by default, keeping off 8080, which llama.cpp-based tools often take (`--port` changes it) |
| `--ram 10` | Memory target in GB. 10 suits a 16 GB Mac; use 8 if the Mac feels tight |
| `--thinking on` | Or `off`. **Must match your client's thinking setting** (see step 6) |

It asks a few questions; pressing Return accepts each answer. It's ready when
it prints the server address. Leave that Terminal window open; Ctrl+C stops it.

You don't need to stop it to get your memory back: after 5 minutes with no
requests it unloads the model (the server drops to about 0.3 GB) and reloads
it on the next request, a few seconds before the first word. `--idle <minutes>`
changes the wait; `--idle 0` keeps the model loaded.

When you start it, it also reads back the experts it had cached last time
(about 3 s, in the background), so the first reply doesn't start on an empty
cache. `TINYTITAN_WARM_START=0` turns that off.

## 5. Connect a client

The server speaks the OpenAI and Anthropic APIs on your Mac only. Any client
that takes an OpenAI-compatible base URL works (Zed, Codex, Claude Code
through its Anthropic setting, scripts):

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8081/v1` |
| API key | anything (the server does not check it) |
| Model | an id from `curl -s localhost:8081/v1/models` |

A first request from the terminal:

```bash
curl -s localhost:8081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"<id from /v1/models>","messages":[{"role":"user","content":"Hello"}]}'
```

The launcher can also start a supported coding client against the server: run
it without `--client` and it asks which.

**Example: Arc.** Arc setup:
<https://github.com/shaunbeach/Arc/blob/main/QUICKSTART.md>. Then add this
under `providers:` in `~/.arc/models.yml` (two spaces before `stowaway:`):

```yaml
  stowaway:
    baseUrl: http://localhost:8081/v1
    auth: none
    discover: true
    name: Stowaway
    contextWindow: 49152          # 48k keeps writing fast and re-reads short
    reasoning: true
    maxTokens: 16384
    sampling:
      thinking: { temperature: 0.6 }
      instruct: { temperature: 0.6, top_p: 0.95, presence_penalty: 0 }
```

## 6. Use it

**The one rule:** the client's thinking setting must match how the server was
started. In Arc (`cd ~/some-project`, then `arc -m Stowaway`):

| Server started with | In Arc use |
|---|---|
| `--thinking on` | `/mode thinking` |
| `--thinking off` | `/mode instruct` |

Other clients have their own reasoning or thinking switch. If they don't
match it still works, but Stowaway re-reads the whole
conversation on every message, which is very slow. To switch, stop the
server (Ctrl+C) and start it again with the other setting.

**One big model at a time.** Don't run Stowaway alongside Gemma or a large
llama.cpp model: together they don't fit in 16 GB, and everything crawls.

---

## Everyday use

| Do this | Type |
|---|---|
| Start (thinking) | `stowaway --ram 10 --thinking on` |
| Start (fast answers) | `stowaway --ram 10 --thinking off` |
| Use it | point your client at `http://127.0.0.1:8081/v1` (Arc: `arc -m Stowaway`) |
| Is it running? | `curl -s localhost:8081/v1/models` |
| Stop | Ctrl+C in the server's window |
| Keep the Mac awake on a long job | `caffeinate -ims stowaway …` |

A small wrapper script of your own can fix those flags: for example one that
runs `stowaway --ram 10` and stops other model servers first, and another that
points `TINYTITAN_MODELS_DIR` at models kept on an external drive and uses
another port. Put it at `~/.local/bin/stowaway` and `install_optimized.sh`
leaves it alone.

## Speeds (16 GB MacBook Air M4, Ornith 35B 4-bit)

| | Stock 5.10 | Stowaway |
|---|---|---|
| Read a fresh 20k-token prompt | ~25 min | ~2¾ min |
| Read a fresh 10k-token prompt | | ~65 s |
| Write, short conversation | ~12 tok/s | ~12 tok/s |
| Write, 48k-token conversation | ~2.6 tok/s | ~11 tok/s |

Later messages in a conversation are much faster: the server reuses what it
has already read.

## Updating after a change

```bash
cd ~/Documents/Stowaway
git pull
tools/install_optimized.sh
```

Then restart the server.

## If something looks wrong

Every speed-up can be turned off on its own, without rebuilding: put
`NAME=0` in front of the start command, for example
`TINYTITAN_DECODE_GQA=0 stowaway …`.

| Switch | What it speeds up |
|---|---|
| `TINYTITAN_FLASH_ATTN` | Prompt reading: attention |
| `TINYTITAN_ROUTED_SGMM` | Prompt reading: the experts |
| `TINYTITAN_ROUTER_SGMM` | Prompt reading: choosing the experts |
| `TINYTITAN_BATCHED_SHARED_EXPERT` | Prompt reading: the shared expert |
| `TINYTITAN_BATCHED_SCALAR_GATE` | Prompt reading: the shared expert's gate |
| `TINYTITAN_GDN_DELTA_MULTIROW` | Prompt reading: the GDN layers' running memory |
| `TINYTITAN_PREFILL_RESIDENT_FIRST` | Prompt reading: experts already in RAM first (fewer SSD reads) |
| `TINYTITAN_PREFILL_STAGING` | Prompt reading: experts read during attention (a pool size; default 192, `0` = off) |
| `TINYTITAN_PREFILL_SHARED_OVERLAP` | Prompt reading: SSD reads start during the shared expert |
| `TINYTITAN_SLOT_LAYOUT=uniform` | Writing: more cache slots for the early and last layers (set `uniform` to turn off) |
| `TINYTITAN_DECODE_SIMD` | Writing in long conversations |
| `TINYTITAN_DECODE_GQA` | Writing in long conversations (the bigger win) |
| `TINYTITAN_INT8_GEMV=affine` | Writing with 8-bit attention/head layers: the vectorized 8-bit kernel and the fused GDN projection (set `affine` to turn off) |

If turning one off fixes the problem, that switch has a bug. If nothing
helps, check out an earlier commit and run `tools/install_optimized.sh` again.

---

## What's changed

Compared with TinyTitan 5.10, Stowaway adds:

- Prompt reading on the GPU's matrix units: a flash-attention kernel, and
  simdgroup-matrix kernels for the routed experts, the router, and the
  shared expert (batched, with its gate in one dispatch).
- Long-context writing: full attention spreads each step across many GPU
  threadgroups (one per KV head and chunk) instead of walking the keys one by
  one, so writing speed no longer collapses as the conversation grows.
- The prompt cache resumes after tool calls for ChatML models (fewer re-reads
  in agent use).
- Adding any compatible model from its Hugging Face URL
  (`tools/add_model.sh`), and listing, moving, swapping and deleting models
  across drives (`tools/model_manager.sh`); see the [README](README.md).
- `tools/install_optimized.sh`, the `stowaway` command, and this guide.

Tests for the new kernels are under `tests/` (for example
`SimdPartialAttentionTests`, `PrefillAttentionTests`). The original
documentation is upstream's
[README](https://github.com/Pummelchen/TinyTitan#readme) and
[wiki](https://github.com/Pummelchen/TinyTitan/wiki).

TinyTitan is by André Borchert, Apache License 2.0 (see [NOTICE](NOTICE) and
[LICENSE](LICENSE)). Stowaway is private and not affiliated with the original project.
