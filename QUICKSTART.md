# Stowaway: quickstart

This guide takes you from nothing to a running local model. The
[README](README.md) explains what Stowaway is and lists the supported models.

You need an Apple Silicon Mac with macOS 26 and about 50 GB of free disk space.

**Already set up on this Mac?** Start at [Everyday use](#everyday-use). The
steps below are for a new Mac.

---

## 1. Get Stowaway

You need Apple's developer tools. If `swift --version` doesn't work, run
`xcode-select --install`.

```bash
cd ~/Documents
git clone https://github.com/shaunbeach/Stowaway.git
```

## 2. Install it

```bash
cd ~/Documents/Stowaway
tools/install_optimized.sh
```

This builds Stowaway (a few minutes the first time) and installs its
programs (the server, `TinyTitanCLI`, `TinyTitanRepack` and `TinyTitanBench`)
into `~/.tinytitan/bin` with their GPU code. It ends with
`Installed Stowaway (<commit>)` and creates the `stowaway` command in
`~/.local/bin` (it tells you if that folder needs adding to your `PATH`). No
backup copies are kept: to go back to an older version, check out that commit
and run it again.

The `~/.tinytitan` folder name comes from
[TinyTitan](https://github.com/Pummelchen/TinyTitan), the project Stowaway is
based on. If you also use TinyTitan, its installer writes to the same folder and
replaces Stowaway's server; run `tools/install_optimized.sh` again to put it
back.

## 3. Add a model

```bash
stowaway add-model https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B
```

It checks that Stowaway can run the model and asks three things:

- **Name:** type `ornith-1.5-35b-a3b`. The suggested name has the publisher in
  front (`ornith-ai-…`), and an install under that name misses Ornith's measured
  speed settings.
- **Width:** **4-bit**, about 20 GB.
- **Drive:** the internal one (`~/.tinytitan/models`) unless it is short of space.

It then downloads (about 70 GB, one piece at a time), converts, installs and
verifies the model in `~/.tinytitan/models`. The first run also sets up the
Python packages the converter needs, in `~/.tinytitan/converter-venv`.
Converting needs about 50 GB free while it runs.

Other models, including ready-made GGUF files that skip the conversion, are in
[docs/guides/models.md](docs/guides/models.md).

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

The launcher can also start a coding client against the server: add
`--client claude` (or `codex`, `qwen`, `opencode`, `zed`), or leave it out and
it asks.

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

**One big model at a time.** Don't run Stowaway alongside another large local
model: together they don't fit in 16 GB, and everything slows to a crawl.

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

To keep your usual flags, write a small script of your own. If you put it at
`~/.local/bin/stowaway`, `install_optimized.sh` leaves it alone.

The first message of a long conversation takes the longest (a 10,000-token
prompt takes about a minute with Ornith on an M4 Air). Later messages are much
faster, because the server reuses what it has already read.

More: [memory targets](docs/guides/memory-targets.md), [images](docs/guides/images.md),
[models on an external drive](docs/guides/managing-models.md),
[the faster approximate mode](docs/guides/hotrod.md).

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
