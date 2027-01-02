#!/usr/bin/env bash
# The one Stowaway launcher: start the server, or start it and open a coding
# client against it. Interactive by default; every question has a default, so
# pressing Enter through them launches the recommended setup.
#
#   tools/server_launcher.sh
#   tools/server_launcher.sh add-model [<huggingface-url>]
#              add a model from a Hugging Face URL (tools/add_model.sh): checks
#              it can run, asks for the width and the disk, then converts and
#              installs it
#
# Positional form (backwards compatible with the old launcher):
#
#   tools/server_launcher.sh [<client>] [fast|full] [<model> [4|8]] \
#                            [default|concise] [<thinking>] [<ram>]
#
#   <client>   server (default), or one of the coding clients:
#              codex, claude, qwen, opencode, zed
#   <model>    an install key (ornith|qwen36|agentworld|katcoder|groot19|groot65|qwen38, or
#              qwen35-2b|qwen35-4b|qwen35-9b) optionally followed by 4|8, or a
#              catalog id such as ornith-1.5-35b-a3b_8-Bit, which names its own
#              width. The three qwen35-* keys are the dense Qwen 3.5 models
#              (2B, 4B, 9B): both engines implement their family
#              (`qwen3_5_dense`), so they are the one install shape whose engine
#              is a real choice -- GPU by default, CPU on request.
#   <thinking> off, on, or any level the chosen model lists
#              (minimal, low, medium, high, xhigh, max). The dense Qwen 3.5
#              models define the binary thinking switch, so their levels are
#              exactly off|on -- off for a direct answer, on to reason first.
#   <ram>      resident-memory target for the server in GB, e.g. 2.5, 4, 8 or 16.
#              Anything over five eighths of this Mac's physical memory (10 GB
#              of 16) is warned about in red and used anyway. Omit it to use the install's own measured
#              profile, whose cache budget the runtime holds to a third of
#              physical memory (a third of the cache plus the resident weights is
#              what the process then holds). The CPU engine has no expert cache,
#              so it does not ask and the flag does not apply there.
#
# Flags (override the positional form, and work in any order):
#
#   --client <c>    server|@CLIENTS@
#              (the list is filled from STOWAWAY_CLIENTS in tools/stowaway_models.sh,
#              which the coder benchmark reads too)
#   --model <m>     model key or catalog id
#   --bits <4|8>    quantization for a model key
#   --engine <cpu|gpu>  which engine serves the model. Almost every install
#              declares exactly one -- a MoE family is GPU-only, a snapshot is
#              CPU-only -- and asking for the other is refused with the reason.
#              The dense Qwen 3.5 models (2B/4B/9B) are the exception: both
#              engines implement their family, so the engine is a real choice,
#              asked interactively and named by an `@cpu`/`@gpu` suffix on the
#              model id a request uses.
#   --mode <fast|full>       fast strips CLI boilerplate; full keeps tools
#   --answers <default|concise>
#   --thinking <level>
#   --ram <GB>   resident-memory target for the server in GB, whole or with one
#              decimal such as 2.5 (GPU models only); the expert cache gets what
#              is left after the resident weights and the runtime. Each model has
#              its own floor, checked by the server (about 1.9 GB for LFM2.5 8B,
#              2.6 GB for Ornith without vision, 6.2 GB for the 125B install); over five
#              eighths of this Mac's physical memory is warned about, not refused
#   --context <n|native|max> native 262144, or 524288/1048576 with --yarn
#   --kv <4|8|16>   KV-cache precision for both K and V (default 8)
#   --kv-k-bits <4|8|16>  Override K-cache precision (supported pairs:
#              K16/V16, K16/V8, K8/V8, K4/V4, K8/V4)
#   --kv-v-bits <4|8|16>  Override V-cache precision (e.g. --kv-k-bits 8
#              --kv-v-bits 4)
#   --gdn-snapshot-bits <32|8>  GDN recurrent-state precision inside
#              prompt-cache snapshots only (default 32; 8 packs Q8_0 on
#              snapshot and unpacks to FP32 on restore; live state stays FP32)
#   --no-mmproj     text only: skip the vision projector a model would load from
#              ~/.stowaway/mmproj. Under a --ram target its memory (0.84 GB for
#              Qwen4) goes to the expert cache instead
#   --tempo        faster, approximate writing: an expert that is not in memory
#              may be replaced by the closest one that is (off by default;
#              docs/guides/tempo.md). `--tempo-budget <x>` caps how far a
#              stand-in may stray and `--tempo-min-rank <n>` (default 1) keeps
#              the top picks exact; either one implies --tempo
#   --slot-layout <name>  expert-cache slot layout: a built-in name (`uniform`,
#              `early-heavy`, `qwen4-sensitivity`, `inkling2-sensitivity`), a
#              saved profile in `~/.stowaway/slot-layouts/<name>.json` created
#              by `stowaway-layouts`, or a path to a `.json` layout file
#   --yarn          enable YaRN context scaling
#   --port <n>      default 8080 (STOWAWAY_PORT overrides)
#   --concurrency <n>  generations served at once through one model (default 1:
#              one at a time). A power of two up to 256 -- 1, 2, 4, 8, 16, ... --
#              because an agentic workload may want many, and the runtime clamps
#              the width to what this Mac's memory can hold, logging what it
#              built. Above 1 each running sequence keeps its own KV cache, so
#              memory use rises, and one GPU shared between them makes every
#              answer slower -- it buys fairness (nobody queues), not throughput.
#              The prompt cache is off above 1, so follow-up turns re-read their
#              whole prompt. The launcher asks, and warns in red, because this is
#              the setting a person turns on once and then wonders why the Mac is
#              swapping. GPU models only: the CPU engine runs one generation at a
#              time whatever it is told.
#   --memory        enable persistent agent memory for this project
#   --dry-run       print the server command and client setup; start nothing
#   --prompt-cache <multi-prefix|off>  prompt-state reuse (default multi-prefix,
#              1 GiB in RAM, spilling to ~/.stowaway/prompt-cache). `off` is for the cache A/B harnesses, which
#              have to be able to ask for the arm they measure.
#   --prompt-cache-ram <MiB>  RAM for prompt-cache snapshots, 0-4096 (default:
#              the server's, 512 MiB under --ram, which counts it). 0 keeps live
#              continuation and gives the RAM to the expert cache; snapshots then
#              go to ~/.stowaway/prompt-cache only. Qwen4's (~64 MB + ~14 KB a
#              token) are saved there once the session is quiet, as Inkling's
#              are, and resume a conversation after an idle unload.
#   --mtp-model <dir>   attach a native speculative draft head. GPU only (the
#              draft shares the target's embedding and head), and not a catalog
#              entry, because a sidecar has no weights for the catalog to
#              describe. `--mtp-memory-mib <n>` sets its budget (default 384).
#   --idle <minutes>   release the model's memory after this many minutes with
#              no requests (default 5; 0 keeps it loaded). The server keeps
#              running on its port, and the next request reloads the model;
#              saved conversations come back from the prompt cache's disk copy.
#   --reasoning-budget <n>   cap thinking at n tokens per request (-1 no limit,
#              the default; 0 ends thinking at once). When it runs out the
#              end-of-thinking tag is forced and the model answers.
#              `--reasoning-budget-message <text>` is forced before that tag.
#              A request's reasoning_budget_tokens / reasoning_budget_message
#              override both, as in llama.cpp.
#   --help, -h
#
# What the server runs: every installed model is reachable by name through
# the API (--models-dir), one resident at a time; GPU models are pinned to
# native 262,144-token context, a 1 GiB multi-prefix prompt cache that spills
# to ~/.stowaway/prompt-cache, 8-bit KV
# and MTP off. Everything tuned per model and quantization -- the expert-cache
# budget, prefetch, the prefill chunk, sampling -- comes from the install's own
# ModelProfile row, so the launcher never overrides a measured optimum.
#
# --ram is a **process target**, not a cache size: the runtime subtracts the
# resident weights and a measured runtime reserve and gives the routed-expert
# cache what is left, stepping down the slot ladder so the server stays under
# the number. Each model has its own floor -- its weights plus the smallest
# cache that holds one token's experts -- and the server refuses a target below
# it with that model's number; a small target above it first gives up the
# prompt cache's RAM tier, then plans K/V for a shorter chat. Past five eighths of
# physical memory the server starts competing with the rest of the machine -- the
# cache is wired and cannot be paged out -- so this launcher warns above that line and
# passes the size on as asked; the runtime separately holds the *profile's* own
# cache value to a third of physical memory on the default (no-flag) path.
# CPU models take none of the pinned flags: that backend has no prompt cache, no
# quantized KV and no expert cache, so --kv, --context, --yarn and --ram are
# reported as not applying rather than passed or dropped in silence.
#
# Overrides: STOWAWAY_PORT, STOWAWAY_THINKING_MODE, STOWAWAY_CATALOG_JSON,
# STOWAWAY_PHYSICAL_RAM_BYTES (the RAM-ceiling test seam), STOWAWAY_MODELS_DIR (the
# installs directory, models/ by default), STOWAWAY_LAUNCHER_DRY_RUN=1, and the
# per-client ones below.
# STOWAWAY_SERVER_LOG: where the server's log goes when a terminal client
# (Codex, Claude Code, Qwen Code, OpenCode) is launched, so the log does not
# draw over it. Default ~/.stowaway/logs/server-<port>.log; the run before is
# kept as <file>.1.
# STOWAWAY_LAUNCHER_ASSUME_TTY=1 answers the interactive questions from a pipe
# while still starting nothing (it is the test seam for this script's
# questions, not something a person needs).
set -euo pipefail

# Warn loudly if any legacy TINYTITAN_* environment variable is set; Stowaway
# reads STOWAWAY_* only (clean break, no silent fallback).
legacy_tinytitan_vars="$(env | sed -n 's/^\(TINYTITAN_[A-Za-z0-9_]*\)=.*/\1/p' | sort)"
if [[ -n "$legacy_tinytitan_vars" ]]; then
  printf 'WARNING: legacy TINYTITAN_* environment variables are ignored; rename to STOWAWAY_*:\n' >&2
  printf '%s\n' "$legacy_tinytitan_vars" | sed 's/^/  /' >&2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
# `stowaway add-model` is the model wizard, not a launch; hand it over before
# any launcher state is read.
if [[ "${1:-}" == add-model ]]; then
  shift
  exec "$SCRIPT_DIR/add_model.sh" "$@"
fi
# Where the built binaries are. A checkout builds into `.build/release`; an
# install from the release tarball keeps them in `~/.stowaway/bin` and says so
# with STOWAWAY_BIN_DIR, because there is no `.build` in that layout — the whole
# point of installing a release is that nothing had to be built.
BIN_DIR="${STOWAWAY_BIN_DIR:-$BASE_DIR/.build/release}"
BINARY="$BIN_DIR/StowawayServer"
MODELS_DIR="${STOWAWAY_MODELS_DIR:-$BASE_DIR/models}"
# The installed server is outside the checkout, so it is told where the built
# dashboard is. One that is not built is simply not served.
if [[ -z "${STOWAWAY_UI_DIR:-}" && -f "$BASE_DIR/ui/dist/index.html" ]]; then
  export STOWAWAY_UI_DIR="$BASE_DIR/ui/dist"
fi
# One catalogue for the model list, the install paths and the port.
# shellcheck source=tools/stowaway_models.sh
source "$SCRIPT_DIR/stowaway_models.sh"

say()  { printf '%s\n' "$*"; }
rule() { printf '%s\n' "------------------------------------------------------------"; }
# Bold red, for the warning a person has to notice before the model starts.
# Colour only when a terminal is watching stderr and NO_COLOR is unset: a pipe,
# a log file or TERM=dumb gets the same words without the escape.
warn_red() {
  if [[ -t 2 && -z "${NO_COLOR:-}" && "${TERM:-}" != "dumb" ]]; then
    printf '\033[1;31m%s\033[0m\n' "$*" >&2
  else
    printf '%s\n' "$*" >&2
  fi
}

# ============================================================
# Arguments
# ============================================================

usage() {
  # The client list is filled from the shared catalogue rather than copied
  # here, so this help cannot name a client the launcher does not accept.
  sed -n '2,/^set -euo pipefail/p' "$0" \
    | sed 's/^# \{0,1\}//' \
    | sed "s/@CLIENTS@/$(stowaway_client_ids_csv '|')/" \
    | sed '$d'
}

DRY_RUN=0
if [[ "${STOWAWAY_LAUNCHER_DRY_RUN:-0}" == 1 ]]; then DRY_RUN=1; fi

# A dry run and a piped run must never block on a question: they take every
# default instead. Interactive only when a person is actually there -- except
# under the test seam, which answers the questions from a pipe while the dry
# run still decides that nothing is started.
INTERACTIVE=1
if [[ "$DRY_RUN" == "1" || ! -t 0 ]]; then INTERACTIVE=0; fi
if [[ "${STOWAWAY_LAUNCHER_ASSUME_TTY:-0}" == "1" ]]; then INTERACTIVE=1; fi

CLIENT=""; MODE=""; MODEL_ARG=""; BITS=""; ANSWERS=""; THINKING_ARG=""
RAM_ARG=""; CONTEXT_ARG=""; KV_ARG=""; KV_K_ARG=""; KV_V_ARG=""; GDN_SNAPSHOT_BITS_ARG=""; YARN=0; PORT_ARG=""; MEMORY=0; ENGINE_ARG=""
CACHE_ARG=""; CACHE_RAM_ARG=""; MTP_MODEL_ARG=""; MTP_MEMORY_ARG=""; CONCURRENCY_ARG=""; IDLE_ARG=""
TEMPO=0; TEMPO_MIN_RANK=""; TEMPO_BUDGET=""
if [[ "${STOWAWAY_TEMPO:-}" == "1" || "${STOWAWAY_TEMPO:-}" == "true" ]]; then TEMPO=1; fi
NO_MMPROJ=0
REASONING_BUDGET=""; REASONING_BUDGET_MESSAGE=""; REASONING_BUDGET_MESSAGE_SET=0
SLOT_LAYOUT="${STOWAWAY_SLOT_LAYOUT:-}"
# Defined before the argument parse, which takes a positional thinking level
# by asking this; defined after it (as it was), the call failed with its
# error discarded and every positional level was silently dropped.
normalize_level() {
  local word
  word="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$word" in
    0|off|nothink|false|no) echo off ;;
    1|on|think|true|yes) echo on ;;
    minimal|low|medium|high|max) echo "$word" ;;
    xhigh|extra-high|"extra high") echo xhigh ;;
    *) return 1 ;;
  esac
}
# Defined here because the positional parse below reads an unlabelled RAM value.
# The tiers are the sizes a person can reason about, not the runtime's own
# slot rungs. The runtime derives slots from the budget and the model's own
# expert stride, so the same tier means fewer slots on a wider model.
ram_tier() {
  # GB, whole or with one decimal (2.5), with or without the "G" suffix, from
  # 1 up. Each model's real floor depends on its weights and its smallest
  # cache, so the server checks it at load and refuses a target below it with
  # that model's number; this only turns away what no install can meet. The
  # benchmark profile passes its own value through STOWAWAY_BENCH_RAM_BUDGET.
  local value="${1%[Gg]}"
  [[ "$value" =~ ^[0-9]+(\.[0-9])?$ ]] || return 1
  (( $(ram_tenths "$value") >= 10 )) || return 1
  # Drop a trailing ".0" and leading zeros so 4.0 and 04 read as 4.
  local whole="${value%%.*}" tenth=""
  [[ "$value" == *.* ]] && tenth="${value##*.}"
  whole="$(( 10#$whole ))"
  if [[ -n "$tenth" && "$tenth" != "0" ]]; then echo "$whole.$tenth"; else echo "$whole"; fi
}

# A RAM value (whole or one decimal) in tenths of a GB, for comparing.
ram_tenths() {
  local value="$1" whole tenth=0
  whole="${value%%.*}"
  [[ "$value" == *.* ]] && tenth="${value##*.}"
  echo "$(( 10#$whole * 10 + 10#$tenth ))"
}

positional=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --client)   CLIENT="${2:?--client needs a value}"; shift 2 ;;
    --model)    MODEL_ARG="${2:?--model needs a value}"; shift 2 ;;
    --bits)     BITS="${2:?--bits needs 4 or 8}"; shift 2 ;;
    --engine)   ENGINE_ARG="${2:?--engine needs cpu or gpu}"; shift 2 ;;
    --mode)     MODE="${2:?--mode needs fast or full}"; shift 2 ;;
    --answers)  ANSWERS="${2:?--answers needs default or concise}"; shift 2 ;;
    --thinking) THINKING_ARG="${2:?--thinking needs a level}"; shift 2 ;;
    --ram)      RAM_ARG="${2:?--ram needs a GB size}"; shift 2 ;;
    --context)  CONTEXT_ARG="${2:?--context needs a value}"; shift 2 ;;
    --kv)       KV_ARG="${2:?--kv needs 4, 8 or 16}"; shift 2 ;;
    --kv-k-bits) KV_K_ARG="${2:?--kv-k-bits needs 4, 8 or 16}"; shift 2 ;;
    --kv-v-bits) KV_V_ARG="${2:?--kv-v-bits needs 4, 8 or 16}"; shift 2 ;;
    --gdn-snapshot-bits) GDN_SNAPSHOT_BITS_ARG="${2:?--gdn-snapshot-bits needs 32 or 8}"; shift 2 ;;
    --yarn)     YARN=1; shift ;;
    # The benchmark harnesses measure the prompt cache as a variable, so the
    # launcher has to be able to turn it off; `multi-prefix` (the default) is
    # the 1 GiB cache (the earlier baseline used 256 MiB).
    --prompt-cache) CACHE_ARG="${2:?--prompt-cache needs multi-prefix or off}"; shift 2 ;;
    # The cache's RAM tier alone. 0 keeps live continuation (the next turn of
    # the conversation in the engine) and sends snapshots straight to the
    # SSD tier, which is where Qwen4's and Inkling's large ones go anyway.
    --prompt-cache-ram) CACHE_RAM_ARG="${2:?--prompt-cache-ram needs MiB (0-4096)}"; shift 2 ;;
    # The native speculative draft head. It is not a catalog entry (a sidecar
    # has no weights of its own for the catalog to describe), and it is the
    # only way to reach the speculative path, so a harness that measures MTP
    # could not otherwise go through this script at all.
    --mtp-model) MTP_MODEL_ARG="${2:?--mtp-model needs a directory}"; shift 2 ;;
    --mtp-memory-mib) MTP_MEMORY_ARG="${2:?--mtp-memory-mib needs a number}"; shift 2 ;;
    --port)     PORT_ARG="${2:?--port needs a number}"; shift 2 ;;
    --idle)     IDLE_ARG="${2:?--idle needs minutes}"; shift 2 ;;
    # How many generations one server serves at once. The server's own default
    # is one, so this only ever raises it, and raising it is warned about.
    --concurrency) CONCURRENCY_ARG="${2:?--concurrency needs a power of two}"; shift 2 ;;
    --tempo)   TEMPO=1; shift ;;
    --tempo-min-rank) TEMPO=1; TEMPO_MIN_RANK="${2:?--tempo-min-rank needs a number}"; shift 2 ;;
    --tempo-budget) TEMPO=1; TEMPO_BUDGET="${2:?--tempo-budget needs a number}"; shift 2 ;;
    --tempo-rollback) TEMPO=1; TEMPO_ROLLBACK=1; shift ;;
    --tempo-rollback-p) TEMPO=1; TEMPO_ROLLBACK=1; TEMPO_ROLLBACK_P="${2:?--tempo-rollback-p needs a number}"; shift 2 ;;
    --slot-layout) SLOT_LAYOUT="${2:?--slot-layout needs a layout name or path}"; shift 2 ;;
    --reasoning-budget) REASONING_BUDGET="${2:?--reasoning-budget needs a token count (-1 no limit)}"; shift 2 ;;
    --reasoning-budget-message)
      [[ $# -ge 2 ]] || { echo "--reasoning-budget-message needs a value" >&2; exit 2; }
      REASONING_BUDGET_MESSAGE="$2"; REASONING_BUDGET_MESSAGE_SET=1; shift 2 ;;
    --no-mmproj) NO_MMPROJ=1; shift ;;
    --memory)   MEMORY=1; shift ;;
    --dry-run)  DRY_RUN=1; shift ;;
    --help|-h)  usage; exit 0 ;;
    --)         shift; while [[ $# -gt 0 ]]; do positional+=("$1"); shift; done ;;
    -*)         echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    *)          positional+=("$1"); shift ;;
  esac
done

# Old five-argument form without a model: `... <api> <mode> <bits> ...`
# inserts the default model so the positions below line up. Kept because the
# benchmark harness and older notes call it that way.
if (( ${#positional[@]} >= 3 )); then
  case "${positional[1]}:${positional[2]}" in
    full:4|full:8|full:4bit|full:8bit|fast:4|fast:8|fast:4bit|fast:8bit)
      positional=( "${positional[0]:-}" "${positional[1]:-}" ornith "${positional[2]}" \
                   "${positional[3]:-}" "${positional[4]:-}" "${positional[5]:-}" )
      ;;
  esac
fi

# Positional defaults for anything the flags did not set. Values are consumed
# in order and disambiguated by shape, so a flag may supply the model and
# still leave the width or the later fields positional.
pos=0
# The old launcher's first position named the API (openai|anthropic) rather
# than a client. The server now speaks both at once, so such a value selects
# no client and is simply consumed.
if [[ -n "$CLIENT" && ${#positional[@]} -gt 0 ]]; then
  case "${positional[0]}" in
    openai|anthropic) pos=1 ;;
  esac
fi
# Only a value that names a client is taken as one. `ornith 4` and
# `--model ornith 4` must leave the model where the model pass looks for it.
if [[ -z "$CLIENT" && ${#positional[@]} -gt $pos ]]; then
  case "${positional[$pos]}" in
    server|codex|claude|qwen|opencode|zed|openai|anthropic|none|api)
      CLIENT="${positional[$pos]}"; pos=$((pos + 1)) ;;
  esac
fi
if [[ -z "$MODE" && ${#positional[@]} -gt $pos ]]; then
  case "${positional[$pos]}" in
    fast|full|1|0) MODE="${positional[$pos]}"; pos=$((pos + 1)) ;;
  esac
fi
if [[ -z "$MODEL_ARG" && ${#positional[@]} -gt $pos ]]; then
  MODEL_ARG="${positional[$pos]}"; pos=$((pos + 1))
fi
if [[ -z "$BITS" && ${#positional[@]} -gt $pos ]]; then
  case "${positional[$pos]}" in
    4|8|4bit|8bit) BITS="${positional[$pos]}"; pos=$((pos + 1)) ;;
  esac
fi
# Answers, thinking and RAM are optional and unlabelled, so take them in
# whatever order they appear. A value that can be none of them is ignored
# rather than silently treated as a mode.
for value in "${positional[@]:$pos}"; do
  [[ -z "$value" ]] && continue
  if [[ -z "$ANSWERS" ]]; then
    case "$value" in
      default|standard|concise) ANSWERS="$value"; continue ;;
    esac
  fi
  if [[ -z "$THINKING_ARG" ]]; then
    if normalize_level "$value" >/dev/null 2>&1; then THINKING_ARG="$value"; continue; fi
  fi
  if [[ -z "$RAM_ARG" ]]; then
    if ram_tier "$value" >/dev/null 2>&1; then RAM_ARG="$value"; continue; fi
    # A number here can only have been meant as the RAM tier, so refuse it
    # instead of ignoring it the way an unrecognised word is ignored: silently
    # dropping a positional `2` is how a person ends up running the model
    # default while believing they set a limit.
    if [[ "$value" =~ ^[0-9]+(\.[0-9]+)?[Gg]?$ ]]; then
      echo "unknown RAM target: $value (GB from 1, whole or with one decimal such as 2.5; each model's own floor is checked when it loads)" >&2
      exit 2
    fi
  fi
done

# ============================================================
# 1) Client
# ============================================================

client_label() {
  case "$1" in
    server) echo "Server only (no client)" ;;
    *)      stowaway_client_label "$1" || echo "$1" ;;
  esac
}

normalize_client() {
  case "$1" in
    ""|server|none|api) echo server; return 0 ;;
    # The coding-CLI spellings earlier versions accepted.
    claude|claude-code) echo claude; return 0 ;;
    qwen|qwen-code)     echo qwen; return 0 ;;
    # The old API names meant "start the server for that API".
    openai|anthropic)   echo server; return 0 ;;
  esac
  # Everything else has to be a client the shared catalogue carries.
  if stowaway_client_label "$1" >/dev/null 2>&1; then echo "$1"; return 0; fi
  return 1
}

if [[ -z "$CLIENT" ]] && (( INTERACTIVE )); then
  menu_ids=()
  while IFS= read -r id; do menu_ids+=("$id"); done < <(stowaway_client_ids)
  echo "What do you want to launch?"
  echo "  1) Server only — start the API, no client (default)"
  for (( menu_index = 0; menu_index < ${#menu_ids[@]}; menu_index++ )); do
    printf '  %d) %s\n' "$((menu_index + 2))" "$(client_label "${menu_ids[$menu_index]}")"
  done
  printf "Choice [1-%d] (default 1): " "$(( ${#menu_ids[@]} + 1 ))"
  read -r client_choice || exit 1
  client_choice="${client_choice:-1}"
  if [[ "$client_choice" == "1" ]]; then
    CLIENT=server
  elif [[ "$client_choice" =~ ^[0-9]+$ ]] \
    && (( client_choice >= 2 && client_choice <= ${#menu_ids[@]} + 1 )); then
    CLIENT="${menu_ids[$((client_choice - 2))]}"
  else
    echo "invalid choice: $client_choice" >&2; exit 2
  fi
fi
[[ -z "$CLIENT" ]] && CLIENT=server
requested_client="$CLIENT"
if ! CLIENT="$(normalize_client "$requested_client")"; then
  # Name what was asked for: the assignment above has already emptied CLIENT.
  echo "unknown client: $requested_client (server|$(stowaway_client_ids_csv '|'))" >&2
  exit 2
fi

# Which API surface the client needs. Only used to print the right setup and
# to pick the right config shape; the server speaks all of them at once.
case "$CLIENT" in
  claude) API=anthropic ;;
  *)      API=openai ;;
esac

# ============================================================
# 2) Mode: full agent loop, or fast chat
# ============================================================

if [[ -n "$MODE" ]]; then
  case "$MODE" in
    fast|1) model_word=fast ;;
    full|0) model_word=full ;;
    *) echo "unknown mode: $MODE (fast|full)" >&2; exit 2 ;;
  esac
else
  # A plain API server has no agent loop to preserve, so it does not ask.
  if [[ "$CLIENT" == "server" || ! -t 0 ]]; then
    model_word=full
  else
    echo ""
    echo "Full agent loop or fast chat?"
    echo "  1) Full (keep agent tools; multi-thousand-token prefill, slower)"
    echo "  2) Fast (strip CLI boilerplate, seconds-per-answer chat)"
    printf "Choice [1-2] (default 1): "
    read -r model_choice || exit 1
    case "${model_choice:-1}" in
      1) model_word=full ;;
      2) model_word=fast ;;
      *) echo "invalid choice: $model_choice" >&2; exit 2 ;;
    esac
  fi
fi

# ============================================================
# 3) Model and quantization
# ============================================================

# The installed models: the server's own catalog, or the built-in list. Both
# are held to installs that are really on disk, so the menu never offers a model
# or a width that cannot be loaded.
dynamic=0
if stowaway_load_catalog "$BINARY" "$MODELS_DIR"; then
  if stowaway_catalog_keep_installed; then
    dynamic=1
  else
    catalog_error="none of the models it lists are under $MODELS_DIR"
  fi
else
  catalog_error="$STOWAWAY_CATALOG_ERROR"
fi
if (( ! dynamic )); then
  echo "" >&2
  echo "NOTE: the model catalog is unavailable ($catalog_error)." >&2
  echo "      Offering the installs this checkout has instead; the server will" >&2
  echo "      serve only the model chosen here, and switching needs a restart." >&2
  if ! stowaway_static_catalog "$MODELS_DIR"; then
    echo "" >&2
    echo "ERROR: $STOWAWAY_CATALOG_ERROR." >&2
    echo "       Add one first: tools/add_model.sh <hugging-face-url>, or tools/install_models.sh (docs/guides/models.md)." >&2
    exit 2
  fi
  if (( ${#STOWAWAY_CATALOG_MISSING[@]} > 0 )); then
    echo "      Supported but not installed here: ${STOWAWAY_CATALOG_MISSING[*]+"${STOWAWAY_CATALOG_MISSING[*]}"}" >&2
  fi
fi

if [[ -z "$MODEL_ARG" ]]; then
  count=${#STOWAWAY_CAT_ID[@]}
  default_idx="$(stowaway_catalog_find_dir ornith-1.5_35B_A3B_8Bit)" || default_idx=0
  echo ""
  if (( dynamic )); then
    echo "Which model? (loaded first; every other one stays available by name)"
  else
    echo "Which model?"
  fi
  # An install both engines can serve says so: `GPU+CPU`. One is the default
  # and the other is a choice the next question offers.
  engine_column() {
    local list="$1"
    if [[ "$list" == *,* ]]; then
      # `tr` rather than `${list^^}`: the uppercase expansion is bash 4+, and
      # /bin/bash is 3.2 on a factory Mac ("bad substitution", at runtime, in the
      # middle of the model menu).
      printf '%s' "$list" | tr '[:lower:]' '[:upper:]' | tr ',' '+'
    else
      [[ "$list" == cpu ]] && echo CPU || echo GPU
    fi
  }
  # Engine and thinking levels are the two things a person is choosing between
  # here, so both are in the list rather than discovered after the fact.
  printf "  %-3s %-28s %-6s %-4s %8s  %-22s %-24s %s\n" \
    "#" "model" "bits" "engine" "size" "api id" "thinking" ""
  for (( i = 0; i < count; i++ )); do
    size=""
    if [[ "${STOWAWAY_CAT_SIZE[$i]}" != "-" ]]; then size="${STOWAWAY_CAT_SIZE[$i]} GB"; fi
    note=""
    if (( i == default_idx )); then note="  (default)"; fi
    printf "  %2d) %-28s %s-bit  %-4s %8s  %-22s %-24s%s\n" "$((i + 1))" \
      "${STOWAWAY_CAT_NAME[$i]}" "${STOWAWAY_CAT_QUANT[$i]}" \
      "$( engine_column "${STOWAWAY_CAT_ENGINES[$i]:-${STOWAWAY_CAT_BACKEND[$i]}}" )" \
      "$size" "${STOWAWAY_CAT_ID[$i]}" "${STOWAWAY_CAT_THINKING[$i]//,/, }" "$note"
  done
  printf "Choice [1-%d] (default %d): " "$count" "$((default_idx + 1))"
  read -r pick || exit 1
  pick="${pick:-$((default_idx + 1))}"
  if [[ "$pick" =~ ^[0-9]+$ ]] && (( pick >= 1 && pick <= count )); then
    idx=$((pick - 1))
  else
    echo "invalid choice: $pick" >&2; exit 2
  fi
else
  if idx="$(stowaway_catalog_find_id "$MODEL_ARG")"; then
    if [[ -n "$BITS" ]]; then
      case "$BITS" in
        4|8|4bit|8bit)
          if [[ "${BITS%bit}" != "${STOWAWAY_CAT_QUANT[$idx]}" ]]; then
            echo "$MODEL_ARG is ${STOWAWAY_CAT_QUANT[$idx]}-bit, not ${BITS%bit}-bit" >&2
            exit 2
          fi ;;
        *) echo "unknown bits: $BITS (4|8)" >&2; exit 2 ;;
      esac
    fi
  else
    if ! stowaway_resolve_model "$MODEL_ARG" 2>/dev/null; then
      echo "unknown model: $MODEL_ARG (a model id, or ornith|qwen36|agentworld|katcoder|groot19|groot65|qwen38|qwen35-2b|qwen35-4b|qwen35-9b)" >&2
      if (( dynamic )); then echo "installed: ${STOWAWAY_CAT_ID[*]+"${STOWAWAY_CAT_ID[*]}"}" >&2; fi
      exit 2
    fi
    # No width given means 8-bit, the historical default.
    stowaway_resolve_quant "${BITS:-8}" || exit 2
    if ! idx="$(stowaway_catalog_find_dir "${STOWAWAY_MODEL_STEM}_${STOWAWAY_QUANT_DIR}")"; then
      echo "ERROR: $STOWAWAY_MODEL_LABEL ${STOWAWAY_QUANT%bit}-bit is not installed (no ${STOWAWAY_MODEL_STEM}_${STOWAWAY_QUANT_DIR} under $MODELS_DIR)" >&2
      # Name the widths that are here: "not installed" alone reads like the
      # whole model is missing when only the one asked for is.
      installed_widths=""
      for width_idx in "${!STOWAWAY_CAT_PATH[@]}"; do
        if [[ "$(basename "${STOWAWAY_CAT_PATH[$width_idx]}")" == "${STOWAWAY_MODEL_STEM}_"* ]]; then
          installed_widths="$installed_widths ${STOWAWAY_CAT_QUANT[$width_idx]}-bit"
        fi
      done
      if [[ -n "$installed_widths" ]]; then
        echo "       installed here:$installed_widths" >&2
      fi
      echo "       Install it first: tools/install_models.sh (see --help for the target names)" >&2
      exit 1
    fi
  fi
fi

MODEL_ID="${STOWAWAY_CAT_ID[$idx]}"
MODEL_NAME="${STOWAWAY_CAT_NAME[$idx]}"
MODEL_QUANT="${STOWAWAY_CAT_QUANT[$idx]}"
MODEL_BACKEND="${STOWAWAY_CAT_BACKEND[$idx]}"
MODEL_DIR="${STOWAWAY_CAT_PATH[$idx]}"
IFS=',' read -r -a levels <<< "${STOWAWAY_CAT_THINKING[$idx]}"
level_when_on="${STOWAWAY_CAT_THINKING_ON[$idx]:--}"

# ============================================================
# 3b) Engine: which engine serves this install, and what was asked for
# ============================================================

# The catalog says which engines can serve an install. Almost every install has
# exactly one -- a MoE family is GPU-only because the CPU engine does not
# implement those shapes, and a converted snapshot is CPU-only -- but the dense
# Qwen 3.5 models (2B/4B/9B) are implemented by *both*, from the same `.gturbo`
# payload. That is the one case where the engine is a real choice, so it is the
# one case that asks.
IFS=',' read -r -a engines <<< "${STOWAWAY_CAT_ENGINES[$idx]:-$MODEL_BACKEND}"
default_engine="${STOWAWAY_CAT_BACKEND[$idx]}"
engine_family="${STOWAWAY_CAT_FAMILY[$idx]:--}"
engine_name() { if [[ "$1" == cpu ]]; then echo CPU; else echo GPU; fi; }
engine_available() {
  local candidate
  for candidate in "${engines[@]+"${engines[@]}"}"; do [[ "$candidate" == "$1" ]] && return 0; done
  return 1
}
engine_reason() {
  if [[ "$1" == cpu ]]; then
    echo "$MODEL_NAME ${MODEL_QUANT}-bit declares family $engine_family, which the GPU engine does not implement; it runs on the CPU engine"
  else
    echo "$MODEL_NAME ${MODEL_QUANT}-bit declares family $engine_family, which the CPU engine does not implement; it runs on the GPU engine"
  fi
}

if [[ -n "$ENGINE_ARG" ]]; then
  case "$ENGINE_ARG" in
    cpu|gpu) ;;
    *) echo "unknown --engine: $ENGINE_ARG (cpu|gpu)" >&2; exit 2 ;;
  esac
  if ! engine_available "$ENGINE_ARG"; then
    echo "$(engine_reason "$default_engine")." >&2
    echo "--engine $ENGINE_ARG is not available for it." >&2
    exit 2
  fi
  ENGINE="$ENGINE_ARG"
elif (( ${#engines[@]} > 1 )) && (( INTERACTIVE )); then
  echo ""
  echo "Which engine? $MODEL_NAME ${MODEL_QUANT}-bit runs on both."
  default_choice=1
  for (( i = 0; i < ${#engines[@]}; i++ )); do
    note=""
    if [[ "${engines[$i]}" == "$default_engine" ]]; then
      default_choice=$((i + 1))
      note="  (default)"
    fi
    printf "  %d) %s%s\n" "$((i + 1))" "$(engine_name "${engines[$i]}")" "$note"
  done
  printf "Choice [1-%d] (default %d): " "${#engines[@]}" "$default_choice"
  read -r engine_choice || exit 1
  engine_choice="${engine_choice:-$default_choice}"
  if [[ "$engine_choice" =~ ^[0-9]+$ ]] \
     && (( engine_choice >= 1 && engine_choice <= ${#engines[@]} )); then
    ENGINE="${engines[$((engine_choice - 1))]}"
  else
    echo "invalid choice: $engine_choice" >&2; exit 2
  fi
else
  ENGINE="$default_engine"
fi

# The engine is stated, and whether it was a choice. The list's engine column
# shows the default; this says which one this run will use and why there is (or
# is not) an alternative.
if (( ${#engines[@]} > 1 )); then
  engine_line="$(engine_name "$ENGINE") -- your choice of $(printf '%s' "${engines[*]+"${engines[*]}"}" | tr ' ' '/')"
else
  engine_line="$(engine_name "$ENGINE") only -- $(engine_reason "$ENGINE")"
fi
if (( INTERACTIVE )); then echo "Engine: $engine_line"; fi
# The request names the engine with an `@cpu`/`@gpu` suffix when it is not the
# install's default; the server registers those aliases from the same catalog
# field, so the two cannot disagree about what is available.
MODEL_ID_LAUNCH="$MODEL_ID"
if [[ "$ENGINE" != "$default_engine" ]]; then
  MODEL_ID_LAUNCH="${MODEL_ID}@${ENGINE}"
fi
MODEL_BACKEND="$ENGINE"

# ============================================================
# 4) Answers: standard or concise
# ============================================================

if [[ -n "$ANSWERS" ]]; then
  case "$ANSWERS" in
    default|standard|1) mode_suffix="" ; mode_word=default ;;
    concise|2)          mode_suffix="_concise" ; mode_word=concise ;;
    *) echo "unknown answers mode: $ANSWERS (default|concise)" >&2; exit 2 ;;
  esac
elif (( ! INTERACTIVE )); then
  mode_suffix="" ; mode_word=default
else
  echo ""
  echo "Which answer style?"
  echo "  1) Standard (default)"
  echo "  2) Concise (terse answers)"
  printf "Choice [1-2] (default 1): "
  read -r answers_choice || exit 1
  case "${answers_choice:-1}" in
    1) mode_suffix="" ; mode_word=default ;;
    2) mode_suffix="_concise" ; mode_word=concise ;;
    *) echo "invalid choice: $answers_choice" >&2; exit 2 ;;
  esac
fi

# ============================================================
# 5) Thinking: only the levels this model lists, off first and default
# ============================================================

thinking_label() { case "$1" in xhigh) echo "extra high" ;; *) echo "$1" ;; esac; }
has_level() {
  local level
  for level in "${levels[@]+"${levels[@]}"}"; do [[ "$level" == "$1" ]] && return 0; done
  return 1
}
# "on" has no exact match on a model with effort levels, so it takes the
# level the catalog says the template applies by itself (high for Inkling 2,
# extra high for Qwen3.8) -- what the server does with a bare "on" -- and
# failing that, from an older build, medium or the first level above off. A
# level the model lacks is refused rather than mapped to a neighbour.
level_for_model() {
  if has_level "$1"; then echo "$1"; return 0; fi
  if [[ "$1" == on ]] && (( ${#levels[@]} > 1 )); then
    if [[ "$level_when_on" != - ]] && has_level "$level_when_on"; then echo "$level_when_on"
    elif has_level medium; then echo medium; else echo "${levels[1]}"; fi
    return 0
  fi
  return 1
}
level_names() {
  local level out=""
  for level in "${levels[@]+"${levels[@]}"}"; do out="${out:+$out, }$(thinking_label "$level")"; done
  echo "$out"
}

thinking_default="${STOWAWAY_THINKING_MODE:-off}"
if ! default_word="$(normalize_level "$thinking_default")"; then
  echo "invalid STOWAWAY_THINKING_MODE: $thinking_default (off|on|minimal|low|medium|high|xhigh|max)" >&2
  exit 2
fi
if ! default_level="$(level_for_model "$default_word")"; then
  # A default the model cannot render is a person's mistake worth naming, not
  # a level to substitute in silence.
  default_level="${levels[0]}"
  echo "NOTE: STOWAWAY_THINKING_MODE=$thinking_default is not a level $MODEL_NAME ${MODEL_QUANT}-bit renders" >&2
  echo "      ($(level_names)); using $default_level." >&2
fi

if [[ -n "$THINKING_ARG" ]]; then
  if ! word="$(normalize_level "$THINKING_ARG")"; then
    echo "unknown thinking level: $THINKING_ARG (off|on|minimal|low|medium|high|xhigh|max)" >&2
    exit 2
  fi
  if ! thinking_level="$(level_for_model "$word")"; then
    echo "$MODEL_NAME ${MODEL_QUANT}-bit has no thinking level $THINKING_ARG; it has: $(level_names)" >&2
    exit 2
  fi
  if [[ "$word" != "$thinking_level" ]]; then
    echo "Thinking on -> $(thinking_label "$thinking_level"): $MODEL_NAME takes an effort level, not on/off." >&2
  fi
elif (( ${#levels[@]} == 1 )); then
  thinking_level="${levels[0]}"
elif (( ! INTERACTIVE )); then
  thinking_level="$default_level"
else
  echo ""
  if [[ "${levels[*]+"${levels[*]}"}" == "off on" ]]; then
    echo "Reasoning (thinking)? $MODEL_NAME ${MODEL_QUANT}-bit defines the binary switch"
    echo "off|on; a client can switch it per request with reasoning_effort."
  else
    echo "Reasoning effort? $MODEL_NAME ${MODEL_QUANT}-bit renders $(level_names)."
  fi
  default_choice=1
  for (( i = 0; i < ${#levels[@]}; i++ )); do
    level="${levels[$i]}"
    note=""
    case "$level" in
      off) note="direct answers" ;;
      on)  note="model reasons before answering" ;;
    esac
    if [[ "$level" == "$default_level" ]]; then
      default_choice=$((i + 1))
      note="${note:+$note, }default"
    fi
    printf "  %d) %s%s\n" "$((i + 1))" "$(thinking_label "$level")" "${note:+ ($note)}"
  done
  printf "Choice [1-%d] (default %d): " "${#levels[@]}" "$default_choice"
  read -r think_choice || exit 1
  think_choice="${think_choice:-$default_choice}"
  if [[ "$think_choice" =~ ^[0-9]+$ ]] && (( think_choice >= 1 && think_choice <= ${#levels[@]} )); then
    thinking_level="${levels[$((think_choice - 1))]}"
  else
    echo "invalid choice: $think_choice" >&2; exit 2
  fi
fi
think_word="$(thinking_label "$thinking_level")"

# ============================================================
# 6) RAM target: what the whole server may hold (the cache gets the rest)
# ============================================================

# Five eighths of physical memory: the `--ram` target past which this launcher
# recommends against, and warns. 10 GB on a 16 GB Mac, the most the README
# suggests there ("10 suits a 16 GB Mac with little else running"); 5 on 8, 15
# on 24.
#
# `--ram` is a target for the whole server process -- weights, runtime, K/V,
# the prompt cache's RAM tier and the wired expert cache -- so what is left is
# macOS and whatever else the person runs. This rule used to be 30%, from when
# the flag sized only the expert cache (measured on a 24 GB Mac with Qwen 3.8
# 4-bit: a 12 GiB cache, with the weights beside it, left 11% of memory free and
# glitched CoreAudio while the model was merely loaded). Applied to a
# whole-process target, 30% -- 4.8 GB on 16 -- sat below most models' own
# floors and warned about the README's own example on every launch. It is a
# recommendation, not a limit: the runtime clamps the *install's* profile
# **cache budget** to a third of physical memory on the default path, and an
# explicit budget passes through as `--ram-budget` -- a target for the whole
# process, not just the cache -- which is the person's call, so this script warns
# in red and starts anyway. (`BatchedMemoryBudget` separately holds the batched
# KV/slot headroom to half of physical memory less the expert cache; that half is
# about concurrency, not about this flag.)
#
# `STOWAWAY_PHYSICAL_RAM_BYTES` is the test seam: this mapping has to be checkable
# on a machine of any size.
physical_ram_bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
if [[ -n "${STOWAWAY_PHYSICAL_RAM_BYTES:-}" ]]; then
  physical_ram_bytes="$STOWAWAY_PHYSICAL_RAM_BYTES"
fi
case "$physical_ram_bytes" in
  *[!0-9]*|"") physical_ram_bytes=0 ;;
esac
physical_ram_gb=$(( (physical_ram_bytes + 1073741823) / 1073741824 ))
# Five eighths, floored to a tenth of a GB -- 5 on an 8 GB Mac, 10 on 16, 15 on
# 24 -- because `--ram` takes one decimal.
ram_rule_tenths=$(( physical_ram_bytes * 50 / 8 / 1073741824 ))
if (( ram_rule_tenths % 10 )); then
  ram_rule_gb="$(( ram_rule_tenths / 10 )).$(( ram_rule_tenths % 10 ))"
else
  ram_rule_gb="$(( ram_rule_tenths / 10 ))"
fi
# An unreadable size means no warning rather than a warning at 1 GB: the same
# thing the runtime's own guard does, and the launcher must not invent a limit
# it cannot justify.
(( physical_ram_bytes > 0 )) || { ram_rule_gb=0; ram_rule_tenths=0; }

ram_over_rule=0
warn_ram_over_rule() {
  # A budget past this launcher's rule is allowed and warned about, never
  # reduced: the runtime takes an explicit --ram-budget verbatim, and this is
  # the operator's trade to make. What the warning has to be is unmissable and
  # specific -- swapping costs far more throughput than the extra slots buy.
  (( ram_rule_tenths > 0 )) || return 0
  (( $(ram_tenths "$ram_gb") > ram_rule_tenths )) || return 0
  ram_over_rule=1
  warn_red "WARNING: the server would hold about ${ram_gb} GB, more than the ${ram_rule_gb} GB"
  warn_red "         this launcher recommends (5/8 of this Mac's ${physical_ram_gb} GB). The"
  warn_red "         expert cache is wired, so it cannot be paged out, and macOS and"
  warn_red "         your other apps have to fit in what is left. Expect:"
  warn_red "           * system instability while the model is loaded"
  warn_red "           * heavy swapping, which stalls other apps (audio, calls)"
  warn_red "           * much slower generation: a paging cache loses more than the"
  warn_red "             extra slots gain"
  warn_red "         Starting anyway with ${ram_gb} GB, because you asked for it."
}

if [[ -n "$RAM_ARG" ]]; then
  if ! ram_gb="$(ram_tier "$RAM_ARG")"; then
    echo "unknown RAM target: $RAM_ARG (GB from 1, whole or with one decimal such as 2.5; each model's own floor is checked when it loads)" >&2
    exit 2
  fi
  if [[ "$ENGINE" != "cpu" ]]; then warn_ram_over_rule; fi
elif [[ "$ENGINE" == "cpu" ]]; then
  # Nothing to ask: the CPU engine holds the whole model resident and has no
  # routed-expert cache, so a budget would be a number that changes nothing.
  ram_gb=""
elif (( ! INTERACTIVE )); then
  # Unattended or dry run: keep the install's own measured profile, whose cache
  # budget the runtime holds to a third of physical memory. That profile is why this
  # rule is a warning: on the machine it was tuned on it is the right number,
  # and on a smaller one the runtime's own clamp already applies.
  ram_gb=""
else
  echo ""
  echo "RAM target for the server?"
  echo "  This is what the whole server may hold, weights and runtime included;"
  echo "  the expert cache gets the remainder. More cache means fewer SSD reads"
  echo "  and faster answers, and less left for everything else on the Mac."
  if (( ram_rule_tenths > 0 )); then
    echo "  It is wired, so it cannot be paged out. This launcher recommends"
    echo "  at most 5/8 of this Mac's ${physical_ram_gb} GB (${ram_rule_gb} GB): asking for"
    echo "  more is allowed and warned about, because past that point the"
    echo "  Mac starts swapping."
    rule_hint="5/8 of this Mac is ${ram_rule_gb} GB"
  else
    rule_hint="recommended"
  fi
  echo "  1) 4 GB    2) 8 GB    3) 16 GB   4) 32 GB"
  echo "  (smaller targets such as --ram 2.5 work from the command line; each"
  echo "   model has its own floor, about 2.6 GB for Ornith without vision)"
  echo "  5) Model default (measured per install; ${rule_hint})"
  printf "Choice [1-5] (default 5): "
  read -r ram_choice || exit 1
  case "${ram_choice:-5}" in
    1) ram_gb=4 ;;  2) ram_gb=8 ;;  3) ram_gb=16 ;; 4) ram_gb=32 ;;
    5) ram_gb="" ;;
    *) echo "invalid choice: $ram_choice" >&2; exit 2 ;;
  esac
  if [[ -n "$ram_gb" ]]; then warn_ram_over_rule; fi
fi
if (( ram_rule_tenths > 0 )); then
  ram_note="model default (measured; 5/8 of this Mac is ${ram_rule_gb} GB)"
else
  ram_note="model default (measured)"
fi
if [[ -n "$ram_gb" ]]; then
  ram_note="${ram_gb} GB (your choice)"
  # The banner is the last thing printed before the model starts, so the
  # summary line carries the risk once more for anyone who scrolled past the
  # warning itself.
  if (( ram_over_rule )); then
    ram_note="${ram_gb} GB (your choice; over 5/8 of this Mac's RAM)"
  fi
fi

# A CPU model ignores the routed-expert cache entirely, so say what the number
# does rather than leaving a budget that never takes effect.
if [[ "$ENGINE" == "cpu" ]]; then
  ram_note="not applicable (no routed-expert cache on the CPU engine)"
  if [[ -n "$RAM_ARG" ]]; then
    echo "NOTE: $MODEL_NAME runs on the CPU and has no routed-expert cache;" >&2
    echo "      --ram $RAM_ARG does not apply to it." >&2
  fi
fi

# ============================================================
# 7) Advanced server features
# ============================================================

# Context and KV are only offered interactively when the caller asked for the
# detailed choices; the defaults are what almost everyone wants.
kv_bits="${KV_ARG:-8}"
case "$kv_bits" in 4|8|16) : ;; *) echo "unknown --kv: $kv_bits (4|8|16)" >&2; exit 2 ;; esac
kv_k_bits="${KV_K_ARG:-$kv_bits}"
kv_v_bits="${KV_V_ARG:-$kv_bits}"
case "$kv_k_bits" in 4|8|16) : ;; *) echo "unknown --kv-k-bits: $kv_k_bits (4|8|16)" >&2; exit 2 ;; esac
case "$kv_v_bits" in 4|8|16) : ;; *) echo "unknown --kv-v-bits: $kv_v_bits (4|8|16)" >&2; exit 2 ;; esac
case "${kv_k_bits}:${kv_v_bits}" in
  16:16|16:8|8:8|4:4|8:4) : ;;
  *) echo "unsupported KV cache precision pair K=${kv_k_bits}-bit / V=${kv_v_bits}-bit (supported: K16/V16, K16/V8, K8/V8, K4/V4, K8/V4)" >&2; exit 2 ;;
esac
gdn_snapshot_bits="${GDN_SNAPSHOT_BITS_ARG:-}"
if [[ -n "$gdn_snapshot_bits" ]]; then
  case "$gdn_snapshot_bits" in
    32|8) : ;;
    *) echo "unknown --gdn-snapshot-bits: $gdn_snapshot_bits (32|8)" >&2; exit 2 ;;
  esac
fi

max_context=""
rope_scaling="none"
if (( YARN )); then
  rope_scaling="yarn"
  max_context="${CONTEXT_ARG:-1048576}"
elif [[ -n "$CONTEXT_ARG" ]]; then
  case "$CONTEXT_ARG" in
    native|max) max_context=262144 ;;
    *[!0-9]*) echo "unknown --context: $CONTEXT_ARG (a token count, native, or max)" >&2; exit 2 ;;
    *) max_context="$CONTEXT_ARG" ;;
  esac
fi

# Concurrency: how many generations one server serves at once. It is opt-in --
# the server's own default is one -- because it is the one setting that changes
# what the machine has to hold *while it works*: every running sequence keeps its
# own KV cache and scratch, and the single GPU is shared between them. The
# runtime clamps the width when the worst case does not fit in memory, and says
# so; that clamp is the backstop, not the reason to be quiet about the bill.
# The engine's slot ceiling (`KVCacheManager.maximumSlots`). Kept as a number
# here rather than derived, because this is a shell script and one constant to
# keep beside the Swift one is cheaper than a build dependency.
MAX_CONCURRENCY=256

# A power of two in range. Asking for more than this Mac can run is allowed on
# purpose -- the runtime clamps the width it builds and logs it -- but a number
# that is not a power of two is a typo, and is refused here.
valid_concurrency() {
  local value="$1"
  case "$value" in ''|*[!0-9]*) return 1 ;; esac
  (( 10#$value >= 1 && 10#$value <= MAX_CONCURRENCY )) || return 1
  (( (10#$value & (10#$value - 1)) == 0 ))
}

warn_concurrency() {
  # Unmissable and specific, the same way the expert-cache warning is: this is
  # the trade the operator is making, and the summary repeats it for anyone who
  # scrolled past.
  warn_red "WARNING: the server will serve ${concurrency} generations at once."
  warn_red "         Each running sequence keeps its own KV cache and scratch, so"
  warn_red "         memory use rises with the count: the worst case is"
  warn_red "         ${concurrency} x one sequence, on top of the weights and the"
  warn_red "         expert cache. The runtime clamps the width if that does not"
  warn_red "         fit, and says so when it does."
  warn_red "         One GPU is shared: ${concurrency} clients make progress together"
  warn_red "         instead of queueing, but each answer takes roughly"
  warn_red "         ${concurrency} times longer. This buys fairness, not throughput."
  warn_red "         The prompt cache is off above 1, so every follow-up turn"
  warn_red "         re-reads its whole prompt."
  warn_red "         Starting anyway with ${concurrency}, because you asked for it."
  if (( concurrency > 16 )); then
    warn_red "         At ${concurrency} the clamp is likely to bind: read the server's"
    warn_red "         own 'batch width' line to see how many slots it really built."
  fi
}

# A width of one is the default and needs no warning; only a raised one does.
warn_concurrency_if_many() {
  (( concurrency > 1 )) || return 0
  warn_concurrency
}

concurrency=1
# The flag is validated whether or not it can take effect, so a typo is refused
# rather than silently swallowed on the CPU engine.
if [[ -n "$CONCURRENCY_ARG" ]]; then
  if ! valid_concurrency "$CONCURRENCY_ARG"; then
    echo "unknown --concurrency: $CONCURRENCY_ARG (a power of two from 1 to $MAX_CONCURRENCY)" >&2
    exit 2
  fi
  concurrency="$CONCURRENCY_ARG"
fi

if [[ "$ENGINE" == "cpu" ]]; then
  # Nothing to ask and nothing to warn about: the CPU backend's actor runs a
  # generation to completion before the next starts, so a width above one only
  # widens the admission window. The flag is reported as not applying in the CPU
  # block below, and the value that reaches the server is pinned to one, so the
  # summary cannot advertise a width the server will not run.
  concurrency=1
elif (( INTERACTIVE )) && [[ -z "$CONCURRENCY_ARG" ]]; then
  echo ""
  echo "How many generations should the server serve at once?"
  echo "  1 is the default and the fastest per answer: the whole GPU works on"
  echo "  your request. More lets that many people (or agents) make progress"
  echo "  together instead of queueing, and costs: each extra sequence holds"
  echo "  its own KV cache, so memory use rises, and one GPU shared n ways"
  echo "  makes every answer about n times slower. The prompt cache is off"
  echo "  above 1, so follow-up turns re-read their whole prompt."
  echo "  This Mac may hold fewer than you ask for: the server clamps the width"
  echo "  it builds to the memory available, and its log says what it built."
  echo "  1) One (default)   2) Two        3) Four"
  echo "  4) Eight           5) Sixteen    6) A custom power of two"
  printf "Choice [1-6] (default 1): "
  read -r concurrency_choice || exit 1
  case "${concurrency_choice:-1}" in
    1) concurrency=1 ;; 2) concurrency=2 ;; 3) concurrency=4 ;;
    4) concurrency=8 ;; 5) concurrency=16 ;;
    6)
      printf "Power of two [1-%s] (default 32): " "$MAX_CONCURRENCY"
      read -r custom_concurrency || exit 1
      custom_concurrency="${custom_concurrency:-32}"
      if ! valid_concurrency "$custom_concurrency"; then
        echo "invalid choice: $custom_concurrency (a power of two from 1 to $MAX_CONCURRENCY)" >&2
        exit 2
      fi
      concurrency="$custom_concurrency"
      ;;
    *) echo "invalid choice: $concurrency_choice" >&2; exit 2 ;;
  esac
fi
# Outside the branches on purpose: a raised width has to warn whether it came
# from the flag or the question.
warn_concurrency_if_many

# The port is the last question about the *server* rather than the model, so it is
# asked last and it is skippable: `--port` or `STOWAWAY_PORT` answers it, and an
# unattended run takes the default. The default itself lives in one place —
# `STOWAWAY_DEFAULT_PORT` in stowaway_models.sh — so a changed default cannot
# leave one script pointing where the others do not.
if [[ -n "$PORT_ARG" ]]; then
  PORT="$PORT_ARG"
elif [[ -n "${STOWAWAY_PORT:-}" ]]; then
  PORT="$STOWAWAY_PORT"
elif (( INTERACTIVE )); then
  echo ""
  echo "Port for the server?"
  echo "  Clients reach the API at http://127.0.0.1:<port>. ${STOWAWAY_DEFAULT_PORT} is the default;"
  echo "  change it when something else already holds that port, or to run a"
  echo "  second model beside this one."
  printf "Port [1-65535] (default %s): " "$STOWAWAY_DEFAULT_PORT"
  read -r port_choice || exit 1
  PORT="${port_choice:-$STOWAWAY_DEFAULT_PORT}"
else
  PORT="$STOWAWAY_DEFAULT_PORT"
fi
case "$PORT" in
  ''|*[!0-9]*) echo "unknown port: $PORT (a number 1-65535)" >&2; exit 2 ;;
esac
if (( PORT < 1 || PORT > 65535 )); then
  echo "unknown port: $PORT (a number 1-65535)" >&2; exit 2
fi
# Below 1024 macOS wants root. Say so now, rather than let the server exit with a
# bind error after the model has been chosen and the client wiring decided.
if (( PORT < 1024 )); then
  echo "NOTE: port $PORT is privileged; macOS requires root to bind it." >&2
fi
non_default_port=0
if (( PORT != STOWAWAY_DEFAULT_PORT )); then non_default_port=1; fi

# The context, KV and YaRN flags reach the GPU runtime only. Asking for one of
# them against a CPU model is a misunderstanding worth naming: the CPU engine
# takes its context from the model's own config (clamped by the backend) and
# has no quantized KV cache to pick a width for.
if [[ "$ENGINE" == "cpu" ]]; then
  inert_flags=()
  [[ -n "$KV_ARG" ]] && inert_flags+=(--kv)
  [[ -n "$KV_K_ARG" ]] && inert_flags+=(--kv-k-bits)
  [[ -n "$KV_V_ARG" ]] && inert_flags+=(--kv-v-bits)
  [[ -n "$GDN_SNAPSHOT_BITS_ARG" ]] && inert_flags+=(--gdn-snapshot-bits)
  [[ -n "$CONTEXT_ARG" ]] && inert_flags+=(--context)
  [[ -n "$CONCURRENCY_ARG" ]] && inert_flags+=(--concurrency)
  (( YARN )) && inert_flags+=(--yarn)
  if (( ${#inert_flags[@]} > 0 )); then
    echo "NOTE: ${inert_flags[*]+"${inert_flags[*]}"} do not apply to the CPU engine; ignoring" >&2
    echo "      ${inert_flags[*]+"${inert_flags[*]}"} for $MODEL_NAME." >&2
  fi
  kv_bits=""; kv_k_bits=""; kv_v_bits=""; gdn_snapshot_bits=""; max_context=""; rope_scaling="none"
fi

if [[ "$MEMORY" == "1" ]]; then
  export STOWAWAY_MEMORY=1
fi

# ============================================================
# 8) The server command
# ============================================================

# Pinned for GPU models; per-install tuning comes from the profile. The
# prompt cache's RAM tier is left to the server unless the cache is off: under
# a --ram target the server counts that tier and sizes it itself (512 MiB),
# and without one it keeps its 1 GiB default.
prompt_cache_mode="multi-prefix"
prompt_cache_mib=""
case "$CACHE_ARG" in
  ""|multi-prefix) ;;
  off) prompt_cache_mode="off"; prompt_cache_mib=0 ;;
  *) echo "unknown --prompt-cache: $CACHE_ARG (multi-prefix or off)" >&2; exit 2 ;;
esac
if [[ -n "$CACHE_RAM_ARG" ]]; then
  case "$CACHE_RAM_ARG" in
    ''|*[!0-9]*) echo "unknown --prompt-cache-ram: $CACHE_RAM_ARG (MiB, 0-4096)" >&2; exit 2 ;;
  esac
  if (( CACHE_RAM_ARG > 4096 )); then
    echo "unknown --prompt-cache-ram: $CACHE_RAM_ARG (MiB, 0-4096)" >&2; exit 2
  fi
  [[ "$prompt_cache_mode" == "off" ]] || prompt_cache_mib="$CACHE_RAM_ARG"
fi
gpu_runtime=(--prompt-cache-mode "$prompt_cache_mode" --kv-bits "$kv_bits")
if [[ -n "$KV_K_ARG" ]]; then
  gpu_runtime+=(--kv-k-bits "$kv_k_bits")
fi
if [[ -n "$KV_V_ARG" ]]; then
  gpu_runtime+=(--kv-v-bits "$kv_v_bits")
fi
if [[ -n "$gdn_snapshot_bits" ]]; then
  gpu_runtime+=(--gdn-snapshot-bits "$gdn_snapshot_bits")
fi
if [[ -n "$prompt_cache_mib" ]]; then
  gpu_runtime+=(--prompt-cache-memory-mib "$prompt_cache_mib")
fi
# --max-context only when --context or --yarn named one: a --ram target plans
# K/V for an explicit context, and the server's own default (262144, with K/V
# planned for 32768 under a target) is what the launcher used to pin anyway.
if [[ -n "$max_context" ]]; then
  gpu_runtime+=(--max-context "$max_context" --rope-scaling "$rope_scaling")
fi
if [[ -n "$ram_gb" && "$MODEL_BACKEND" != "cpu" ]]; then
  gpu_runtime+=(--ram-budget "${ram_gb}G")
fi
# The draft head shares the target's embedding and head on the GPU path, so it
# attaches there only; the CPU engine has no speculative path to attach to.
if [[ -n "$MTP_MODEL_ARG" ]]; then
  if [[ "$MODEL_BACKEND" == "cpu" ]]; then
    echo "ERROR: --mtp-model does not apply to the CPU engine (no speculative path)" >&2
    exit 2
  fi
  if [[ ! -f "$MTP_MODEL_ARG/manifest.json" ]]; then
    echo "ERROR: MTP draft head not found at $MTP_MODEL_ARG" >&2
    exit 2
  fi
  gpu_runtime+=(--mtp-model "$MTP_MODEL_ARG" --mtp-memory-mib "${MTP_MEMORY_ARG:-384}")
fi

if (( dynamic )); then
  server_cmd=("$BINARY" --models-dir "$MODELS_DIR" --model "$MODEL_ID_LAUNCH" --reasoning "$thinking_level" --port "$PORT")
else
  server_cmd=("$BINARY" --model "$MODEL_DIR" --port "$PORT" --thinking "$( [[ "$thinking_level" == off ]] && echo off || echo on )")
fi

if [[ "$MODEL_BACKEND" == "cpu" ]]; then
  if (( dynamic )); then
    # The catalog knows which engine each model uses; --cpu is refused here.
    runtime_note="CPU backend | no prompt cache | context clamped by the backend | sampling from the model"
  else
    server_cmd+=(--cpu)
    runtime_note="CPU backend | no prompt cache | context clamped by the backend | sampling from the model"
  fi
  # Pin the single-generation width the CPU engine runs at anyway, so the
  # server's admission window matches what this launcher just told the operator.
  server_cmd+=(--max-concurrent-sequences 1)
  runtime_note="$runtime_note | one generation at a time"
else
  server_cmd+=("${gpu_runtime[@]+"${gpu_runtime[@]}"}" --max-concurrent-sequences "$concurrency")
  mtp_note="off"
  [[ -n "$MTP_MODEL_ARG" ]] && mtp_note="on (draft head)"
  # The cache mode in force, not the one asked for: above one slot the server
  # switches the session-wide cache off, and a summary that said "multi-prefix"
  # while the server ran `prompt_cache=off` would be a misreport.
  cache_note="$prompt_cache_mode"
  if [[ "$prompt_cache_mode" != "off" && -n "$CACHE_RAM_ARG" ]]; then
    cache_note="$cache_note, ${CACHE_RAM_ARG} MiB RAM"
  fi
  if [[ "$prompt_cache_mode" != "off" && "$gdn_snapshot_bits" == "8" ]]; then
    cache_note="$cache_note, GDN Q8_0"
  fi
  if (( concurrency > 1 )); then cache_note="off (above 1 at once)"; fi
  # The precision the cache is stored at, not the one asked for: Inkling 2
  # keeps 16-bit unless STOWAWAY_INKLING_KV8=1 opts it in to 8-bit
  # (KVCachePrecision.effective), and a summary that said 8-bit over a 16-bit
  # cache sent a long agent run past its RAM target unexplained.
  if [[ "$kv_k_bits" == "$kv_v_bits" ]]; then
    kv_note="${kv_k_bits}-bit"
  else
    kv_note="K${kv_k_bits}/V${kv_v_bits}"
  fi
  if [[ "$engine_family" == inkling2* ]]; then
    if [[ "$kv_k_bits" == 16 && "$kv_v_bits" == 8 ]]; then
      kv_note="K16/V8"
    elif [[ "${STOWAWAY_INKLING_KV8:-}" == 1 && ( "$kv_k_bits" != 16 || "$kv_v_bits" != 16 ) ]]; then
      kv_note="8-bit (STOWAWAY_INKLING_KV8=1)"
    else
      kv_note="16-bit (8-bit needs STOWAWAY_INKLING_KV8=1)"
    fi
  fi
  runtime_note="context ${max_context:-262144} | KV ${kv_note} | cache ${cache_note} | MTP ${mtp_note}"
  if (( concurrency > 1 )); then
    runtime_note="$runtime_note | ${concurrency} at once (yours)"
  else
    runtime_note="$runtime_note | one generation at a time"
  fi
  if [[ -n "$ram_gb" ]]; then
    runtime_note="$runtime_note | RAM target ${ram_gb} GB (yours)"
  else
    runtime_note="$runtime_note | expert cache, prefetch, sampling from the model profile"
  fi
fi

if (( TEMPO )); then
  server_cmd+=(--tempo)
  if [[ -n "${TEMPO_MIN_RANK:-}" ]]; then
    server_cmd+=(--tempo-min-rank "$TEMPO_MIN_RANK")
    runtime_note="$runtime_note | Tempo mode (min-rank $TEMPO_MIN_RANK)"
  else
    runtime_note="$runtime_note | Tempo mode"
  fi
  if [[ -n "${TEMPO_BUDGET:-}" ]]; then
    server_cmd+=(--tempo-budget "$TEMPO_BUDGET")
    runtime_note="$runtime_note (budget $TEMPO_BUDGET)"
  fi
  if (( ${TEMPO_ROLLBACK:-0} )); then
    server_cmd+=(--tempo-rollback)
    if [[ -n "${TEMPO_ROLLBACK_P:-}" ]]; then
      server_cmd+=(--tempo-rollback-p "$TEMPO_ROLLBACK_P")
      runtime_note="$runtime_note (rollback p=$TEMPO_ROLLBACK_P)"
    else
      runtime_note="$runtime_note (rollback)"
    fi
  fi
fi

if [[ -n "${SLOT_LAYOUT:-}" ]]; then
  server_cmd+=(--slot-layout "$SLOT_LAYOUT")
  runtime_note="$runtime_note | slot layout $SLOT_LAYOUT"
fi

if (( NO_MMPROJ )); then
  server_cmd+=(--no-mmproj)
  runtime_note="$runtime_note | text only (no vision projector)"
fi

# Thinking budget (llama.cpp's --reasoning-budget): off unless asked for; a
# request's reasoning_budget_tokens overrides it.
if [[ -n "$REASONING_BUDGET" ]]; then
  server_cmd+=(--reasoning-budget "$REASONING_BUDGET")
  [[ "$REASONING_BUDGET" != "-1" ]] && runtime_note="$runtime_note | thinking budget $REASONING_BUDGET tokens"
fi
if (( REASONING_BUDGET_MESSAGE_SET )); then
  server_cmd+=(--reasoning-budget-message "$REASONING_BUDGET_MESSAGE")
fi

# Idle unload: like Ollama's keep-alive, the model's memory is released after
# a quiet spell and reloaded by the next request; the server itself stays up.
idle_minutes="${IDLE_ARG:-5}"
if ! [[ "$idle_minutes" =~ ^[0-9]+$ ]] || (( idle_minutes > 1440 )); then
  echo "--idle takes whole minutes, 0...1440 (got: $idle_minutes)" >&2; exit 2
fi
if (( idle_minutes > 0 )); then
  server_cmd+=(--idle-unload-seconds "$(( idle_minutes * 60 ))")
  runtime_note="$runtime_note | unloads after ${idle_minutes} min idle"
else
  runtime_note="$runtime_note | stays loaded"
fi

# The base API id is what the catalog calls the install (it ends in the
# routed-expert width, e.g. ornith-1.5-35b-a3b_8-Bit). The "<id>-fast" alias
# serves the same weights with the CLI-strip heuristic instead of the agentic
# tool loop.
# The API id is whatever the server advertises (it ends in the routed-expert
# width, e.g. ornith-1.5-35b-a3b_8-Bit; the bare name is not accepted). It is
# read back from /v1/models once the server is up, so the client config is
# written with the id that really exists rather than a guess.
resolve_launch_model() {
  local base="$1"
  if [[ "$model_word" == "fast" ]]; then
    launch_model="${base}-fast"
    api_model_note="(fast alias, seconds-per-answer chat)"
  else
    launch_model="$base"
    api_model_note="(full agent loop)"
  fi
}
launch_model="$MODEL_ID"
api_model_note=""

# A terminal client (Codex, Claude Code, Qwen Code, OpenCode) draws a full-screen
# interface in this terminal, and the server's log lines -- per-request timings,
# warm-start reads -- would print straight over it. For those the server writes
# to a file instead; a server-only run and Zed (its own window) keep the log in
# the terminal. STOWAWAY_SERVER_LOG names another file.
server_log=""
case "$CLIENT" in
  codex|claude|qwen|opencode)
    server_log="${STOWAWAY_SERVER_LOG:-$HOME/.stowaway/logs/server-${PORT}.log}" ;;
esac

# The context window to tell a client about: the server's, on the GPU engine.
# The CPU engine clamps the model's own context in the backend, so it is not
# known here, and nothing is claimed.
client_context=""
if [[ "$ENGINE" != "cpu" ]]; then client_context="${max_context:-262144}"; fi

# ============================================================
# 9) Printing
# ============================================================

print_setup() {
  echo ""
  echo "============================================================"
  echo " Stowaway ready — $MODEL_NAME ${MODEL_QUANT}-bit ($( [[ "$MODEL_BACKEND" == cpu ]] && echo CPU || echo GPU ))"
  echo "                                            answers ${mode_word}, thinking ${think_word}"
  echo "============================================================"
  echo ""
  if [[ "$API" == "anthropic" ]]; then
    echo "Anthropic API setup — point any Anthropic Messages client at this:"
    echo "  ANTHROPIC_BASE_URL=http://127.0.0.1:${PORT}"
    echo "  ANTHROPIC_API_KEY=stowaway   (any value; the server does not authenticate)"
    echo "  Model:      $launch_model $api_model_note"
    echo "  Endpoint:   POST /v1/messages"
  else
    echo "OpenAI API setup — point any OpenAI-compatible client at this:"
    echo "  Base URL:   http://127.0.0.1:${PORT}/v1"
    echo "  API key:    any value (the server does not authenticate)"
    echo "  Model:      $launch_model $api_model_note"
    echo "  Endpoints:  POST /v1/chat/completions, POST /v1/responses"
  fi
  if (( non_default_port )); then
    echo ""
    echo "Port $PORT is not the default, so a client that assumes ${STOWAWAY_DEFAULT_PORT} needs"
    echo "telling: give it http://127.0.0.1:${PORT}/v1."
  fi
  echo ""
  if (( dynamic )); then
    echo "Every installed model is available by name through the API: send any"
    echo "id from GET /v1/models and the server switches to it on demand, keeping"
    echo "one model resident at a time (a switch reloads weights)."
  else
    echo "Single-model mode (no catalog): this server serves only the model above;"
    echo "switching models needs a restart."
  fi
  echo "  Runtime:    $runtime_note"
  echo "  Engine:     $engine_line"
  if [[ "$MEMORY" == "1" ]]; then
    echo "  Memory:     on (persistent, repo-scoped; guard on)"
  fi
  echo ""
  echo "Model: $MODEL_DIR"
  echo "Thinking: $think_word | RAM: $ram_note | At once: $concurrency | Port: $PORT | Ctrl-C to stop"
  if [[ -n "$server_log" ]]; then
    echo "Server log: $server_log (follow it with: tail -f \"$server_log\")"
  fi
  if (( ram_over_rule )); then
    warn_red "WARNING: ${ram_gb} GB of RAM is over the ${ram_rule_gb} GB this launcher"
    warn_red "         recommends for this Mac (5/8). Expect swapping, a less stable"
    warn_red "         system and slower tokens."
  fi
  if (( concurrency > 1 )); then
    warn_red "WARNING: ${concurrency} generations are served at once. Each holds its own KV"
    warn_red "         cache, so memory use is up to ${concurrency}x one sequence, and one GPU"
    warn_red "         shared ${concurrency} ways makes each answer about ${concurrency}x slower."
    warn_red "         The prompt cache is off above 1."
    if (( concurrency > 16 )); then
      warn_red "         This Mac may build fewer slots: see the server's 'batch width' line."
    fi
  fi
  echo "============================================================"
  echo ""
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo ""
  rule
  echo "DRY RUN — nothing started, nothing stopped."
  rule
  echo "Client:     $(client_label "$CLIENT")"
  echo "Server cmd:"
  printf '  '; printf '%q ' "${server_cmd[@]+"${server_cmd[@]}"}"; echo ""
  echo ""
  echo "Client setup the launcher would write/use:"
  case "$CLIENT" in
    server)   echo "  Server only; nothing to configure." ;;
    codex)    echo "  ~/.codex-stowaway/config.toml -> $launch_model via $API at port $PORT" ;;
    claude)   echo "  ANTHROPIC_BASE_URL=http://127.0.0.1:$PORT, model $launch_model${client_context:+, CLAUDE_CODE_MAX_CONTEXT_TOKENS=${CLAUDE_CODE_MAX_CONTEXT_TOKENS:-$client_context}}" ;;
    qwen)     echo "  ~/.qwen-stowaway/settings.json -> $launch_model at port $PORT" ;;
    opencode) echo "  ~/.config/opencode/opencode.jsonc provider 'stowaway' (model $launch_model)" ;;
    zed)      echo "  ~/.config/zed/settings.json openai_compatible 'stowaway' (model $launch_model)" ;;
  esac
  if [[ -n "$server_log" ]]; then
    echo "Server log: $server_log (the terminal stays the client's)"
  fi
  echo ""
  print_setup
  exit 0
fi

# Persistent memory, when STOWAWAY_MEMORY=1. The workspace is the directory this
# was launched from, so each repository keeps its own memory.
stowaway_export_memory_environment "$PWD"

if [[ "$MEMORY" == "1" ]]; then
  echo "Memory: on (in-process, ${STOWAWAY_MEMORY_DIR}${STOWAWAY_MEMORY_CACHE_MIB:+, cap ${STOWAWAY_MEMORY_CACHE_MIB} MiB}, workspace $(basename "$PWD"))"
fi

# ============================================================
# 10) Start the server
# ============================================================

# Stop only a stale StowawayServer on this port -- never an unrelated process --
# then wait until the port actually frees, so a slow teardown cannot race the
# new server's bind.
if lsof -i :"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Stopping the existing StowawayServer on port $PORT..."
  for pid in $(lsof -ti :"$PORT" -sTCP:LISTEN); do
    if ps -p "$pid" -o command= | grep -q StowawayServer; then
      kill "$pid"
    else
      echo "  skipping non-StowawayServer pid $pid on port $PORT" >&2
    fi
  done
  for _ in $(seq 1 100); do
    lsof -i :"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || break
    sleep 0.1
  done
  # If it is still held, the holder is not ours — the loop above skips those on
  # purpose. Name it and stop, instead of letting the server fail to bind after
  # the model has been chosen and the client wiring decided.
  if lsof -i :"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: port $PORT is held by a process that is not a StowawayServer:" >&2
    lsof -i :"$PORT" -sTCP:LISTEN | tail -n +2 | sed 's/^/  /' >&2
    echo "       Choose another port with --port, or stop that process yourself." >&2
    exit 2
  fi
fi

if [[ ! -e "$MODEL_DIR" ]]; then
  echo "ERROR: $MODEL_NAME ${MODEL_QUANT}-bit not found at $MODEL_DIR" >&2
  echo "Install it first: tools/install_models.sh (see --help for the target names)" >&2
  exit 1
fi

echo "Starting Stowaway ($MODEL_NAME ${MODEL_QUANT}-bit, $model_word, $mode_word, thinking $think_word) on port $PORT..."

if [[ -n "$server_log" ]]; then
  # One previous run is kept beside it, so a restart after a crash does not
  # wipe the log that shows the crash.
  mkdir -p "$(dirname "$server_log")"
  if [[ -f "$server_log" ]]; then mv -f "$server_log" "${server_log}.1"; fi
  echo "Server log: $server_log"
  "${server_cmd[@]+"${server_cmd[@]}"}" >"$server_log" 2>&1 &
else
  "${server_cmd[@]+"${server_cmd[@]}"}" &
fi
server_pid=$!

# The trap belongs here, with the server, not only on the client path below.
# A harness starts this script and later signals it; without a trap on this
# path the backgrounded server is orphaned, which leaves a model process
# running -- and this project's own guard then refuses the next golden or gate.
#
# The server is signalled once, from the EXIT trap, and waited for: it saves
# its warm-start list and prompt cache as it stops, and a second signal a
# second or more after the first makes it quit without saving. HUP is a closed
# terminal window.
cleanup() {
  trap - EXIT
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# Wait for the API to answer, not for a fixed number of seconds.
for _ in $(seq 1 240); do
  curl -s --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && break
  kill -0 "$server_pid" 2>/dev/null || break
  sleep 2
done
if ! models_json="$(curl -s --max-time 5 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null)" || [[ -z "$models_json" ]]; then
  echo "ERROR: StowawayServer did not come up on port $PORT" >&2
  if [[ -n "$server_log" && -f "$server_log" ]]; then
    echo "       The end of its log ($server_log):" >&2
    tail -n 40 "$server_log" | sed 's/^/  /' >&2
  fi
  kill "$server_pid" 2>/dev/null || true
  exit 1
fi
# The startup lines (RAM plan, catalog, ready banner) went to the log; show them
# here as a server-only run would, before the client takes the terminal. Lines
# from here on stay in the file.
if [[ -n "$server_log" && -f "$server_log" ]]; then
  cat "$server_log"
fi
# The first model id in a /v1/models reply, or nothing when it names none (the
# caller warns and falls back, so an empty answer must not end the script).
advertised_model_id() {
  printf '%s' "$1" \
    | grep -oE '"id"[[:space:]]*:[[:space:]]*"[^"]+"' \
    | sed -E 's/.*"([^"]+)"$/\1/' | grep -v -- '-fast$' | head -1 || true
}

# The id the server actually advertises for this install. The catalog knows
# it when it is available; otherwise ask the running server.
if (( dynamic )); then
  MODEL="$MODEL_ID_LAUNCH"
else
  MODEL="$(advertised_model_id "$models_json")"
fi
if [[ -z "$MODEL" ]]; then
  echo "WARNING: could not read the model id from /v1/models" >&2
  MODEL="$MODEL_ID"
fi
resolve_launch_model "$MODEL"

# ============================================================
# 11) Client configuration
# ============================================================

BASE_URL="http://127.0.0.1:${PORT}/v1"

# Keep the file as it was before this launcher first rewrote it. Later runs leave
# that copy alone: it is the one without our changes.
backup_once() {
  local file="$1"
  [[ -f "$file" ]] || return 0
  local backup="${file}.stowaway-backup"
  [[ -f "$backup" ]] || cp "$file" "$backup"
}

configure_codex() {
  local dir="${CODEX_HOME_STOWAWAY:-$HOME/.codex-stowaway}"
  mkdir -p "$dir"
  local file="$dir/config.toml" kept=""
  backup_once "$file"
  # Codex keeps its own settings in this file too, such as which folders are
  # trusted, so only the lines written here are replaced: two keys above the
  # first table, and our provider's table.
  if [[ -f "$file" ]]; then
    kept="$(awk '
      /^[[:space:]]*\[/ { table = 1; ours = ($0 ~ /^[[:space:]]*\[model_providers\.stowaway\]/) }
      ours { next }
      !table && /^[[:space:]]*(model|model_provider)[[:space:]]*=/ { next }
      /^# Written by Stowaway tools\/server_launcher\.sh$/ { next }
      { print }' "$file")"
  fi
  # What is kept may start with keys that belong above any table, and ours is a
  # table, so it goes last.
  {
    printf '# Written by Stowaway tools/server_launcher.sh\nmodel = "%s"\nmodel_provider = "stowaway"\n' "$launch_model"
    [[ -z "$kept" ]] || printf '%s\n' "$kept"
    printf '\n[model_providers.stowaway]\nname = "Stowaway"\nbase_url = "%s"\nwire_api = "responses"\n' "$BASE_URL"
  } > "$file.new" && mv "$file.new" "$file"
  export CODEX_HOME="$dir"
  export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
  echo "  Codex configured: $dir/config.toml"
}

configure_claude() {
  # Claude Code reads the Anthropic surface from the environment, so there is
  # no file to write. The two extra model variables matter: without them it
  # asks for a claude-* id for its background tasks and gets a 404.
  export ANTHROPIC_BASE_URL="http://127.0.0.1:${PORT}"
  export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-stowaway}"
  export ANTHROPIC_MODEL="$launch_model"
  export ANTHROPIC_DEFAULT_HAIKU_MODEL="$launch_model"
  export ANTHROPIC_SMALL_FAST_MODEL="$launch_model"
  # Claude Code does not know this model id, so it assumes a 1M-token window,
  # warns at startup, and would not compact before the server's context runs
  # out. Tell it the server's real window. A value already set is kept.
  if [[ -n "$client_context" ]]; then
    export CLAUDE_CODE_MAX_CONTEXT_TOKENS="${CLAUDE_CODE_MAX_CONTEXT_TOKENS:-$client_context}"
  fi
  echo "  Claude Code configured: ANTHROPIC_BASE_URL=http://127.0.0.1:${PORT}${CLAUDE_CODE_MAX_CONTEXT_TOKENS:+, context ${CLAUDE_CODE_MAX_CONTEXT_TOKENS} tokens}"
}

configure_qwen() {
  # Qwen Code reads JSON settings from $QWEN_HOME (default ~/.qwen/), not a
  # Codex-style TOML. A dedicated home leaves the user's real qwen-code
  # config (providers, keys, memories) untouched.
  local dir="${QWEN_HOME_STOWAWAY:-$HOME/.qwen-stowaway}"
  mkdir -p "$dir"
  merge_client_config "$dir/settings.json" qwen openai "$launch_model" 0
  export QWEN_HOME="$dir"
  export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
  # Stowaway's cold prefill of qwen-code's large system prompt can exceed
  # qwen-code's default 240s stream-idle timeout; disable it so the request is
  # not aborted mid-generation. Also disable the 900s stream-lifetime cap,
  # which would otherwise abort long reasoning generations mid-answer.
  export QWEN_STREAM_IDLE_TIMEOUT_MS=0
  export QWEN_STREAM_MAX_LIFETIME_MS=0
  echo "  Qwen Code configured: $dir/settings.json"
}

# Merge the Stowaway provider into a JSONC settings file, keeping everything
# else. Comments and trailing commas are tolerated on read; the file is
# rewritten as plain JSON (Zed and OpenCode both accept that) with a backup
# kept beside it, and only when the provider's entry changes. Each client has its own schema, so the shape is passed in:
#   zed       language_models.openai_compatible.<id> = {api_url, available_models}
#   opencode  provider.<id> = {npm, name, options.baseURL, models}
#   qwen      modelProviders.<id> = [{id, name, baseUrl, envKey}], and its model
merge_client_config() {
  local file="$1" schema="$2" provider="$3" model="$4" context="$5"
  mkdir -p "$(dirname "$file")"
  backup_once "$file"
  STOWAWAY_MERGE_FILE="$file" STOWAWAY_MERGE_SCHEMA="$schema" STOWAWAY_MERGE_PROVIDER="$provider" \
  STOWAWAY_MERGE_MODEL="$model" STOWAWAY_MERGE_URL="$BASE_URL" STOWAWAY_MERGE_CONTEXT="$context" \
  python3 - <<'PY'
import json, os, sys, tempfile

path = os.environ["STOWAWAY_MERGE_FILE"]
schema = os.environ["STOWAWAY_MERGE_SCHEMA"]
provider = os.environ["STOWAWAY_MERGE_PROVIDER"]
model = os.environ["STOWAWAY_MERGE_MODEL"]
base_url = os.environ["STOWAWAY_MERGE_URL"]
context = int(os.environ["STOWAWAY_MERGE_CONTEXT"])


def plain_json(text):
    """JSONC -> JSON: drop comments and trailing commas, outside strings only."""
    out, i, n, in_str, esc = [], 0, len(text), False, False
    comma = None  # where in `out` a comma waits for the value it promises
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j == -1 else j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i)
            i = n if j == -1 else j + 2
            continue
        if c in "}]" and comma is not None:
            out[comma] = ""
        if c == ",":
            comma = len(out)
        elif not c.isspace():
            comma = None
        in_str = c == '"'
        out.append(c)
        i += 1
    return "".join(out)


try:
    raw = open(path, encoding="utf-8").read()
except FileNotFoundError:
    raw = "{}"
text = plain_json(raw)
try:
    data = json.loads(text) if text.strip() else {}
except json.JSONDecodeError as error:
    print(f"  WARNING: {path} is not parseable ({error}); left untouched.", file=sys.stderr)
    sys.exit(0)
if not isinstance(data, dict):
    print(f"  WARNING: {path} is not a JSON object; left untouched.", file=sys.stderr)
    sys.exit(0)
before = json.dumps(data)


def table(parent, key):
    value = parent.get(key)
    if not isinstance(value, dict):
        value = {}
        parent[key] = value
    return value


if schema == "opencode":
    block = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Stowaway (local)",
        "options": {"baseURL": base_url, "apiKey": "stowaway"},
        "models": {
            model: {
                "name": f"Stowaway — {model}",
                "limit": {"context": context, "output": 65536},
            }
        },
    }
    table(table(data, "provider"), provider).update(block)
elif schema == "qwen":
    providers = table(data, "modelProviders")
    others = [entry for entry in providers.get(provider) or []
              if not str(entry.get("name", "")).startswith("[Stowaway]")]
    providers[provider] = [{
        "id": model,
        "name": f"[Stowaway] {model}",
        "baseUrl": base_url,
        "description": "Stowaway local server",
        "envKey": "OPENAI_API_KEY",
    }] + others
    table(table(data, "security"), "auth")["selectedType"] = provider
    table(data, "model")["name"] = model
    for key in ("enableManagedAutoMemory", "enableManagedAutoDream", "enableAutoSkill"):
        table(data, "memory").setdefault(key, False)
else:  # zed
    block = {
        "api_url": base_url,
        "available_models": [
            {
                "name": model,
                "display_name": f"Stowaway — {model}",
                "max_tokens": context,
                "capabilities": {
                    "tools": True,
                    "images": False,
                    "parallel_tool_calls": False,
                    "prompt_cache_key": False,
                    "chat_completions": True,
                    "interleaved_reasoning": False,
                    "max_tokens_parameter": False,
                },
            }
        ],
    }
    table(table(data, "language_models"), "openai_compatible")[provider] = block

if json.dumps(data) == before:
    sys.exit(0)  # already set up: keep the file, comments and layout included
# Written beside the file and moved into place, so a run stopped here leaves the
# old settings rather than half of the new. A linked settings file stays a link.
target = os.path.realpath(path)
handle, temporary = tempfile.mkstemp(dir=os.path.dirname(target), prefix=".stowaway-")
try:
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False)
        out.write("\n")
    os.chmod(temporary, os.stat(target).st_mode & 0o777 if os.path.exists(target) else 0o644)
    os.replace(temporary, target)
except BaseException:
    os.unlink(temporary)
    raise
PY
}

configure_opencode() {
  local file="$HOME/.config/opencode/opencode.jsonc"
  # OpenCode has no environment override for a provider, so the provider block
  # is written into its config. The provider is named "stowaway" so nothing of
  # the user's own "openai" setup is touched.
  merge_client_config "$file" opencode stowaway "$launch_model" "${max_context:-262144}"
  echo "  Pick \"$launch_model\" under the stowaway provider in OpenCode's model list."
}

configure_zed() {
  local file="$HOME/.config/zed/settings.json"
  merge_client_config "$file" zed stowaway "$launch_model" "${max_context:-262144}"
  echo "  In Zed: Settings -> AI -> LLM Providers; choose the stowaway provider's model."
}

case "$CLIENT" in
  server)   : ;;
  codex)    configure_codex ;;
  claude)   configure_claude ;;
  qwen)     configure_qwen ;;
  opencode) configure_opencode ;;
  zed)      configure_zed ;;
esac

# ============================================================
# 12) Hand over to the client
# ============================================================

# The model is loaded and the served id is real. State what was built and where
# to point a client before anything takes over the terminal: for a server-only
# run this banner IS the handover, and it is the one place the base URL, the
# served model id and the port are printed together. It was reachable only
# through --dry-run, so the default `server` path — which is what the installer
# hands off to — started a server and never told the user its address.
print_setup

# A server-only run stays in the foreground so Ctrl-C stops the model.
if [[ "$CLIENT" == "server" ]]; then
  wait "$server_pid"
  exit $?
fi

client_bin() {
  local id="$1" var="" candidate override
  case "$id" in
    codex)    var=CODEX ;;
    claude)   var=CLAUDE ;;
    qwen)     var=QWEN ;;
    opencode) var=OPENCODE ;;
    zed)      var=ZED ;;
  esac
  if [[ -n "$var" && -n "${!var-}" ]]; then echo "${!var}"; return 0; fi
  # The binary names the shared catalogue carries, first one on PATH.
  for candidate in $(stowaway_client_binaries "$id"); do
    if override="$(command -v "$candidate" 2>/dev/null)"; then
      echo "$override"
      return 0
    fi
  done
  # Where each client installs itself when PATH does not carry it.
  case "$id" in
    codex)    echo "$HOME/.local/bin/codex" ;;
    qwen)     echo "$HOME/.qwen-code/bin/qwen-code" ;;
    opencode) echo "/opt/homebrew/bin/opencode" ;;
    zed)      echo "/usr/local/bin/zed" ;;
    claude)   echo "$HOME/.local/bin/claude" ;;
  esac
}

BIN="$(client_bin "$CLIENT")"
if [[ ! -x "$BIN" ]]; then
  echo "" >&2
  echo "WARNING: $(client_label "$CLIENT") was not found at $BIN." >&2
  echo "         The server is running on http://127.0.0.1:${PORT} — point your" >&2
  echo "         client at that address, or install it and re-run." >&2
  wait "$server_pid"
  exit $?
fi

echo "Launching $(client_label "$CLIENT")..."
echo ""

# The server stops with the launcher, by the trap installed with it above, so
# when the client exits or the person presses Ctrl-C.

client_status=0
case "$CLIENT" in
  codex)    "$BIN" || client_status=$? ;;
  claude)   "$BIN" || client_status=$? ;;
  qwen)     "$BIN" -i || client_status=$? ;;
  opencode) "$BIN" || client_status=$? ;;
  zed)      "$BIN" "${ZED_PROJECT:-$PWD}" || client_status=$? ;;
esac
if [[ -n "$server_log" ]]; then
  echo "Stopping the server. Its log: $server_log"
fi
exit "$client_status"
