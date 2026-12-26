# Stowaway: quickstart

This guide takes you from nothing to a running local model. The
[README](README.md) explains what Stowaway is and lists the supported models.

You need an Apple Silicon Mac with macOS 26, and free disk space for a model:
56 GB while Gemma 4 installs, or 110 GB for Qwen4. Once installed they take 17 GB
and 35 GB.

**Already set up on this Mac?** Start at [Everyday use](#everyday-use). The
steps below are for a new Mac.

---

## 1. Get Stowaway

You need Apple's developer tools. If `swift --version` doesn't work, run
`xcode-select --install`.

```bash
git clone https://github.com/shaunbeach/Stowaway.git
```

Anywhere will do; keep the folder, since the `stowaway` command runs from it.

## 2. Install it

```bash
cd Stowaway
tools/install_optimized.sh
```

This builds Stowaway (a few minutes the first time) and installs its
programs (the server, `TinyTitanCLI`, `TinyTitanRepack`, `TinyTitanBench` and
`Stowaway.app`) into `~/.tinytitan/bin` with their GPU code. It prints
`Installed Stowaway (<commit>)` and creates the commands `stowaway`,
`stowaway-app` and `stowaway-stats` in `~/.local/bin` (it tells you if that
folder needs adding to your `PATH`). Node.js is not needed. No backup copies are kept: to go back to an older version, check out that commit
and run it again.

The `~/.tinytitan` folder name comes from
[TinyTitan](https://github.com/Pummelchen/TinyTitan), the project Stowaway is
based on. If you also use TinyTitan, its installer writes to the same folder and
replaces Stowaway's server; run `tools/install_optimized.sh` again to put it
back.

## 3. Add a model

Start with one of these two. Both are ready-made GGUF files, so nothing has to be
converted.

| | Gemma 4 26B-A4B | Qwen4 35B-A3B |
|---|---|---|
| Good for | The smaller install, and quick without approximation | The larger model; short code prompts are slow without [HotRod](docs/guides/hotrod.md) |
| Download | 17 GB | 35 GB |
| Free space while installing | 56 GB | 110 GB |
| Kept on disk | 17 GB | 35 GB |

```bash
# Gemma 4 26B-A4B
stowaway add-model unsloth/gemma-4-26B-A4B-it-GGUF \
  --gguf-file gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf

# Qwen4 35B-A3B (the second part is found by itself)
stowaway add-model unsloth/Qwen4-35B-A3B-GGUF \
  --gguf-file Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
```

It reads the file's header to check that Stowaway can run it, then asks:

- **Name:** press Return. The suggested name starts with the model's own, which is
  how the install gets that model's measured speed settings.
- **Drive:** the internal one (`~/.tinytitan/models`) unless it is short of space.

After you confirm, it downloads, installs and verifies the model. At the end it
offers to delete the downloaded file; say yes, since the install does not need it.

Other models are in [docs/guides/models.md](docs/guides/models.md).

## 4. Start the server

```bash
stowaway --ram 10 --thinking on
```

| Part | Why |
|---|---|
| port 8081 | `stowaway` uses it by default, keeping off 8080, which llama.cpp-based tools often take (`--port` changes it) |
| `--ram 10` | Memory target in GB. 10 suits a 16 GB Mac; use 8 if the Mac feels tight |
| `--thinking on` | Or `off`: the default for clients that do not say (see step 6) |

It asks a few questions; pressing Return accepts each answer. It's ready when
it prints the server address. Leave that Terminal window open; Ctrl+C stops it.

At `--ram 10`, Gemma 4 writes about 11 tokens a second. With little else running on
the Mac, these are faster. They use more memory than the launcher recommends, and
it says so:

```bash
# Gemma 4: 14.4 tokens a second after a document, 13.6 on code
stowaway --ram 11.2 --prompt-cache-ram 0 --no-mmproj

# Qwen4 with HotRod (default budget 0.03): 18.1 and 16.8 (14.4 and 7.1 without it)
stowaway --ram 11.2 --prompt-cache-ram 0 --no-mmproj --hotrod
```

`--no-mmproj` means text only. `--prompt-cache-ram 0` keeps saved conversations on
the SSD instead of in memory. HotRod trades a little accuracy for the speed.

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

**Example: a client configured by a file.** In
[Arc](https://github.com/shaunbeach/Arc/blob/main/QUICKSTART.md), add this under
`providers:` in `~/.arc/models.yml` (two spaces before `stowaway:`):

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

**Thinking.** A client can ask for thinking on, off or a level with each message,
whatever the server was started with. Changing it in the middle of a conversation
makes the next reply slow, because the conversation is read again once; the
messages after that are fast.

**One big model at a time.** Don't run Stowaway alongside another large local
model: together they don't fit in 16 GB, and everything slows to a crawl.

## 7. See what it did

```bash
stowaway-app                 # a window: live readings, then every past request
stowaway-stats recent        # the last requests as a table
```

Both work from records the server keeps on your Mac, which never hold your prompts
or the replies. [Profiling a model](docs/guides/profiling.md) shows what to look for.

---

## Everyday use

| Do this | Type |
|---|---|
| Start (thinking) | `stowaway --ram 10 --thinking on` |
| Start (fast answers) | `stowaway --ram 10 --thinking off` |
| Use it | point your client at `http://127.0.0.1:8081/v1` |
| Watch it | `stowaway-app` |
| Is it running? | `curl -s localhost:8081/v1/models` |
| Stop | Ctrl+C in the server's window |
| Keep the Mac awake on a long job | `caffeinate -ims stowaway …` |

To keep your usual flags, write a small script of your own. If you put it at
`~/.local/bin/stowaway`, `install_optimized.sh` leaves it alone.

The first message of a long conversation takes the longest (an 8,000-token
prompt takes about 40 seconds with Qwen4 on an M4 Air). Later messages are much
faster, because the server reuses what it has already read.

More: [memory targets](docs/guides/memory-targets.md), [images](docs/guides/images.md),
[models on an external drive](docs/guides/managing-models.md),
[the faster approximate mode](docs/guides/hotrod.md).

## Updating after a change

```bash
cd Stowaway          # wherever you cloned it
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
| `TINYTITAN_SLOT_LAYOUT=uniform` | Writing: sensitivity-aware cache slots across layers (set `uniform` to turn off) |
| `TINYTITAN_INKLING_GPU_SELECT` | Writing on Inkling: GPU-side expert selection and zero-bubble fast-path |
| `TINYTITAN_INKLING_CTRL_BATCH` | Writing on Inkling: batched attention-side controllers and exit path |
| `TINYTITAN_DECODE_SIMD` | Writing in long conversations |
| `TINYTITAN_DECODE_GQA` | Writing in long conversations (the bigger win) |
| `TINYTITAN_INT8_GEMV=affine` | Writing with 8-bit attention/head layers: the vectorized 8-bit kernel and the fused GDN projection (set `affine` to turn off) |

If turning one off fixes the problem, that switch has a bug. If nothing
helps, check out an earlier commit and run `tools/install_optimized.sh` again.
