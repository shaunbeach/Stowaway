#!/usr/bin/env bash
# Shared model and client catalogue for every launcher and start script.
#
# One place decides which installs exist, what they are called and where
# they live, for the server launcher and the model installer.
#
# The client list lives here for the same reason: a test
# (tests/tools/test_launcher_clients.py) fails if the launcher's help, menu or
# checks drift from it.
#
# Every model serves on one port. The server switches models on demand by
# name, one resident at a time, so a port per install only left client
# configs to keep in step. STOWAWAY_PORT still overrides it: the memory
# harness runs its own server on 8096 that way.
STOWAWAY_DEFAULT_PORT=8080

# --- Clients ---------------------------------------------------------------
#
# Every client the launcher starts, in menu order:
#
#   id|label|kind|binaries
#
# `coder` clients are command-line agents; `editor` clients are configured and
# opened instead (Zed's CLI has no prompt mode).
STOWAWAY_CLIENTS=(
  "codex|Codex|coder|codex"
  "claude|Claude Code|coder|claude"
  "qwen|Qwen Code|coder|qwen qwen-code"
  "opencode|OpenCode|coder|opencode"
  "zed|Zed editor|editor|zed"
)

# --- What a person is offered to install ------------------------------------
#
# The install menu, in the order it is shown:
#
#   key|label|bits|installed GB|what it is for
#
# `key` is an `install_models.sh` target and a `StowawayRepack --model` selector.
# `label` is what the menu prints; it is spelled out here rather than derived,
# because `stowaway_resolve_model` takes the base keys (ornith15, qwen38) and
# not the `-8bit` targets or `qwen38flash`, and a menu that fell back to printing
# `qwen35-4b-8bit` at a person is not a menu.
#
# The sizes are **installed** sizes, not downloads: a MoE install is built from a
# ~70 GB bf16 fetch and the widths share it, so the number a person has to have
# free is this one. The first row is the default, and it is the model every
# release is verified against.
#
# Kept here rather than in the installer so the installer, the model installer
# and any future menu cannot disagree about what exists or how big it is.
STOWAWAY_MODEL_CHOICES=(
  "ornith15-8bit|Ornith 1.5 35B-A3B|8|36.9|Recommended. Best measured coding and tooling results."
  "ornith15|Ornith 1.5 35B-A3B|4|19.5|The same model at 4-bit: half the disk, faster decode."
  "qwen36-8bit|Qwen 3.6 35B-A3B|8|37.8|The other 35B family, at 8-bit."
  "qwen36|Qwen 3.6 35B-A3B|4|19.5|The other 35B family, at 4-bit."
  "agentworld-8bit|Qwen-AgentWorld 35B-A3B|8|41.0|Tuned for agentic tool use."
  "agentworld|Qwen-AgentWorld 35B-A3B|4|20.0|Agentic tool use at 4-bit."
  "katcoder-8bit|KAT-Coder-V2.5-Dev 35B-A3B|8|38.0|Coding-specialised Qwen 3.6 fine-tune."
  "katcoder|KAT-Coder-V2.5-Dev 35B-A3B|4|20.0|Coding-specialised, at 4-bit."
  "groot19-8bit|Groot 19B-A3B|8|21.0|Groot 19B-A3B at 8-bit."
  "groot19|Groot 19B-A3B|4|11.0|128-expert pruned Qwen 3.6 reasoning model."
  "qwen35-4b|Qwen 3.5 4B|4|3.7|Dense and small: the quickest way to see it work, and it runs on the CPU too."
  "qwen35-4b-8bit|Qwen 3.5 4B|8|5.3|Dense 4B at 8-bit."
  "qwen35-9b|Qwen 3.5 9B|4|7.5|Dense 9B: more capable, still light on disk."
  "qwen35-9b-8bit|Qwen 3.5 9B|8|11.0|Dense 9B at 8-bit."
  "qwen35-2b|Qwen 3.5 2B|4|2.3|Dense 2B: seconds to load. Weak at arithmetic and long instructions."
  "qwen35-2b-8bit|Qwen 3.5 2B|8|2.2|Dense 2B at 8-bit."
  "qwen38flash|Qwen3.8-Flash-Next 125B-A6B|4|162.0|The largest model, and the most disk."
  "qwen38flash-8bit|Qwen3.8-Flash-Next 125B-A6B|8|220.0|The largest model at 8-bit."
  "groot65|Groot 65B-A6B|4|133.0|Groot 65B-A6B: 256-expert pruned Flash-Next reasoning model."
  "groot65-8bit|Groot 65B-A6B|8|170.0|Groot 65B-A6B at 8-bit."
)

# stowaway_client_ids -> one client id per line, in menu order.
stowaway_client_ids() {
  local entry
  for entry in "${STOWAWAY_CLIENTS[@]+"${STOWAWAY_CLIENTS[@]}"}"; do printf '%s\n' "${entry%%|*}"; done
}

# stowaway_client_field <id> <2 label | 3 kind | 4 binaries> -> that field.
# Returns 1 for an id the list does not carry.
stowaway_client_field() {
  local entry rest
  for entry in "${STOWAWAY_CLIENTS[@]+"${STOWAWAY_CLIENTS[@]}"}"; do
    [[ "${entry%%|*}" == "$1" ]] || continue
    rest="${entry#*|}"
    case "$2" in
      2) printf '%s\n' "${rest%%|*}" ;;
      3) rest="${rest#*|}"; printf '%s\n' "${rest%%|*}" ;;
      4) printf '%s\n' "${rest#*|}" ;;
      *) return 1 ;;
    esac
    return 0
  done
  return 1
}

stowaway_client_label()    { stowaway_client_field "$1" 2; }
stowaway_client_binaries() { stowaway_client_field "$1" 4; }

# stowaway_client_ids_csv <separator> -> "codex<sep>claude<sep>…", for help text.
stowaway_client_ids_csv() {
  local separator="${1:-|}" first=1 id
  while IFS= read -r id; do
    (( first )) || printf '%s' "$separator"
    printf '%s' "$id"
    first=0
  done < <(stowaway_client_ids)
  printf '\n'
}

# stowaway_resolve_model <key> -> STOWAWAY_MODEL_{KEY,STEM,LABEL,ENGINES,THINKING,THINKING_ON,FAMILY}
#
# THINKING_ON is the level plain "thinking on" gets: the template's own
# default effort for a family with effort levels, "-" for an on/off one.
#
# ENGINES, THINKING and FAMILY are what the built-in fallback list needs to
# describe an install truthfully when the server cannot report its catalog:
# which engines can serve the family, default first, the thinking levels its
# chat template renders, and the family's own name as the runtime spells it
# (the engine message names it). The catalog is still the better source -- it
# reads all three off the install -- and the fallback is only reached without
# it.
stowaway_resolve_model() {
  STOWAWAY_MODEL_THINKING_ON=-
  case "${1:-}" in
    ornith|ornith15|ornith1.5)
      STOWAWAY_MODEL_KEY=ornith
      STOWAWAY_MODEL_STEM="ornith-1.5_35B_A3B"
      STOWAWAY_MODEL_LABEL="Ornith 1.5 35B-A3B"
      STOWAWAY_MODEL_FAMILY=qwen36
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,on" ;;
    qwen36|qwen3.6)
      STOWAWAY_MODEL_KEY=qwen36
      STOWAWAY_MODEL_STEM="qwen3.6_35B_A3B"
      STOWAWAY_MODEL_LABEL="Qwen 3.6 35B-A3B"
      STOWAWAY_MODEL_FAMILY=qwen36
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,on" ;;
    agentworld|aw)
      STOWAWAY_MODEL_KEY=agentworld
      STOWAWAY_MODEL_STEM="qwen-agentworld_35B_A3B"
      STOWAWAY_MODEL_LABEL="Qwen-AgentWorld 35B-A3B"
      STOWAWAY_MODEL_FAMILY=qwen36
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,on" ;;
    katcoder|kat|kat-coder)
      STOWAWAY_MODEL_KEY=katcoder
      STOWAWAY_MODEL_STEM="kat-coder-v2.5_35B_A3B"
      STOWAWAY_MODEL_LABEL="KAT-Coder-V2.5-Dev 35B-A3B"
      STOWAWAY_MODEL_FAMILY=qwen36
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,on" ;;
    groot19|groot)
      STOWAWAY_MODEL_KEY=groot19
      STOWAWAY_MODEL_STEM="groot-19B_A3B"
      STOWAWAY_MODEL_LABEL="Groot 19B-A3B"
      STOWAWAY_MODEL_FAMILY=qwen36
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,on" ;;
    qwen38|qwen3.8)
      STOWAWAY_MODEL_KEY=qwen38
      STOWAWAY_MODEL_STEM="qwen3.8-flash-next_125B_A6B"
      STOWAWAY_MODEL_LABEL="Qwen3.8-Flash-Next 125B-A6B"
      STOWAWAY_MODEL_FAMILY=qwen38flash
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,low,medium,xhigh"; STOWAWAY_MODEL_THINKING_ON=xhigh ;;
    groot65)
      STOWAWAY_MODEL_KEY=groot65
      STOWAWAY_MODEL_STEM="groot-65B_A6B"
      STOWAWAY_MODEL_LABEL="Groot 65B-A6B"
      STOWAWAY_MODEL_FAMILY=qwen38flash
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,low,medium,xhigh"; STOWAWAY_MODEL_THINKING_ON=xhigh ;;
    flint)
      STOWAWAY_MODEL_KEY=flint
      STOWAWAY_MODEL_STEM="flint_40B_A2.5B"
      STOWAWAY_MODEL_LABEL="Flint 40B-A2.5B"
      STOWAWAY_MODEL_FAMILY=flint
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,on" ;;
    inkling|inkling2|inkling-2-mini)
      STOWAWAY_MODEL_KEY=inkling2
      STOWAWAY_MODEL_STEM="inkling-2-mini"
      STOWAWAY_MODEL_LABEL="Inkling 2 Mini"
      STOWAWAY_MODEL_FAMILY=inkling2_loop
      STOWAWAY_MODEL_ENGINES=gpu
      STOWAWAY_MODEL_THINKING="off,minimal,low,medium,high,xhigh"; STOWAWAY_MODEL_THINKING_ON=high ;;
    # The dense models: the one shape both engines implement, GPU by default.
    qwen35-2b|qwen3.5-2b)
      STOWAWAY_MODEL_KEY=qwen35-2b
      STOWAWAY_MODEL_STEM="qwen3.5_2B"
      STOWAWAY_MODEL_LABEL="Qwen 3.5 2B"
      STOWAWAY_MODEL_FAMILY=qwen3_5_dense
      STOWAWAY_MODEL_ENGINES="gpu,cpu"
      STOWAWAY_MODEL_THINKING="off,on" ;;
    qwen35-4b|qwen3.5-4b)
      STOWAWAY_MODEL_KEY=qwen35-4b
      STOWAWAY_MODEL_STEM="qwen3.5_4B"
      STOWAWAY_MODEL_LABEL="Qwen 3.5 4B"
      STOWAWAY_MODEL_FAMILY=qwen3_5_dense
      STOWAWAY_MODEL_ENGINES="gpu,cpu"
      STOWAWAY_MODEL_THINKING="off,on" ;;
    qwen35-9b|qwen3.5-9b)
      STOWAWAY_MODEL_KEY=qwen35-9b
      STOWAWAY_MODEL_STEM="qwen3.5_9B"
      STOWAWAY_MODEL_LABEL="Qwen 3.5 9B"
      STOWAWAY_MODEL_FAMILY=qwen3_5_dense
      STOWAWAY_MODEL_ENGINES="gpu,cpu"
      STOWAWAY_MODEL_THINKING="off,on" ;;
    *)
      echo "unknown AI model: ${1:-} (ornith|qwen36|agentworld|katcoder|groot19|groot65|qwen38|flint|inkling2|qwen35-2b|qwen35-4b|qwen35-9b)" >&2
      return 2 ;;
  esac
}

# stowaway_resolve_quant <4|8|4bit|8bit> -> STOWAWAY_QUANT ("4bit"/"8bit"), STOWAWAY_QUANT_DIR ("4Bit"/"8Bit")
stowaway_resolve_quant() {
  case "${1:-}" in
    4|4bit) STOWAWAY_QUANT=4bit; STOWAWAY_QUANT_DIR=4Bit ;;
    8|8bit) STOWAWAY_QUANT=8bit; STOWAWAY_QUANT_DIR=8Bit ;;
    *) echo "unknown quantization: ${1:-} (4|8)" >&2; return 2 ;;
  esac
}

# Every model this checkout knows about, for help text and for the fallback
# list when the server cannot report its catalog. One list: the catalog is
# still the source of what is installed.
STOWAWAY_ALL_MODELS=(ornith qwen36 agentworld katcoder groot19 groot65 qwen38 flint inkling2 qwen35-2b qwen35-4b qwen35-9b)

# --- Installed models, from the server's catalog -----------------------
#
# The server knows what is installed -- GPU installs and CPU snapshots,
# their ids, widths and the thinking levels each one supports -- so the
# launcher asks it instead of keeping a second list that goes stale:
# `StowawayServer --catalog --models-dir <dir>` prints JSON. STOWAWAY_CATALOG_JSON
# reads the same JSON from a file instead, so the launcher can be exercised
# against tools/testdata/catalog-example.json without a build.
#
# stowaway_load_catalog <binary> <models-dir> fills parallel arrays, one entry
# per model and quantization, GPU entries first:
#   STOWAWAY_CAT_ID  STOWAWAY_CAT_NAME  STOWAWAY_CAT_QUANT (4|8)  STOWAWAY_CAT_BACKEND (gpu|cpu)
#   STOWAWAY_CAT_PATH  STOWAWAY_CAT_THINKING (comma-separated, off first)  STOWAWAY_CAT_SIZE (GB, or -)
#   STOWAWAY_CAT_THINKING_ON (the level "on" gets, or - for an on/off model or an older build)
#   STOWAWAY_CAT_FAMILY (the manifest's family, e.g. qwen3_5_dense)
#   STOWAWAY_CAT_ENGINES (comma-separated engines that can serve it, default first)
# and returns 1 with the reason in STOWAWAY_CATALOG_ERROR when there is no
# usable catalog.

# Levels in the order they are offered; anything newer the server adds is
# kept, after these.
STOWAWAY_CATALOG_PARSER='
import json, sys
LEVELS = ["off", "on", "minimal", "low", "medium", "high", "xhigh", "max"]
def field(value):
    text = str(value)
    if not text or any(c in text for c in "\t\r\n"):
        raise ValueError("empty or multi-line field")
    return text
try:
    models = json.load(sys.stdin)["models"]
except (ValueError, KeyError, TypeError) as error:
    sys.exit("catalog: not the expected JSON (%s)" % error)
if not isinstance(models, list):
    sys.exit("catalog: \"models\" is not a list")
gpu, cpu = [], []
for model in models:
    try:
        backend = field(model["backend"])
        if backend not in ("gpu", "cpu"):
            raise ValueError("backend %r" % backend)
        listed = [str(level) for level in (model.get("thinking") or ["off"])]
        levels = [l for l in LEVELS if l in listed] + [l for l in listed if l not in LEVELS]
        size = model.get("size_gb")
        family = field(model.get("family") or "-")
        engines = field(model.get("engines") or backend)
        when_on = field(model.get("thinking_on") or "-")
        row = [field(model["id"]), field(model["name"]), field(int(model["quant"])),
               backend, field(model["path"]), field(",".join(levels)),
               "%.1f" % float(size) if size is not None else "-", family, engines, when_on]
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        name = model.get("id") if isinstance(model, dict) else model
        print("catalog: skipping %r (%s)" % (name, error), file=sys.stderr)
        continue
    (gpu if backend == "gpu" else cpu).append(row)
for row in gpu + cpu:
    print("\t".join(row))
'

stowaway_reset_catalog() {
  STOWAWAY_CAT_ID=(); STOWAWAY_CAT_NAME=(); STOWAWAY_CAT_QUANT=(); STOWAWAY_CAT_BACKEND=()
  STOWAWAY_CAT_PATH=(); STOWAWAY_CAT_THINKING=(); STOWAWAY_CAT_SIZE=(); STOWAWAY_CAT_FAMILY=()
  STOWAWAY_CAT_ENGINES=(); STOWAWAY_CAT_THINKING_ON=(); STOWAWAY_CATALOG_MISSING=()
}

stowaway_load_catalog() {
  local binary="$1" models_dir="$2" json rows
  local id name quant backend path thinking size family engines when_on
  STOWAWAY_CATALOG_ERROR=""
  stowaway_reset_catalog
  if [[ -n "${STOWAWAY_CATALOG_JSON:-}" ]]; then
    if ! json="$(cat "$STOWAWAY_CATALOG_JSON" 2>/dev/null)"; then
      STOWAWAY_CATALOG_ERROR="cannot read STOWAWAY_CATALOG_JSON=$STOWAWAY_CATALOG_JSON"
      return 1
    fi
  elif [[ ! -x "$binary" ]]; then
    STOWAWAY_CATALOG_ERROR="no server binary at $binary"
    return 1
  elif ! json="$("$binary" --catalog --models-dir "$models_dir" 2>/dev/null)"; then
    STOWAWAY_CATALOG_ERROR="$(basename "$binary") --catalog failed; this build may predate it"
    return 1
  fi
  if ! command -v python3 >/dev/null 2>&1; then
    STOWAWAY_CATALOG_ERROR="python3 is needed to read it"
    return 1
  fi
  if ! rows="$(printf '%s' "$json" | python3 -c "$STOWAWAY_CATALOG_PARSER")"; then
    STOWAWAY_CATALOG_ERROR="its output could not be read"
    return 1
  fi
  # Tab-separated with no empty fields (the parser writes "-"), because
  # read collapses runs of tabs and an empty column would shift the rest.
  while IFS=$'\t' read -r id name quant backend path thinking size family engines when_on; do
    [[ -n "$id" ]] || continue
    STOWAWAY_CAT_ID+=("$id"); STOWAWAY_CAT_NAME+=("$name"); STOWAWAY_CAT_QUANT+=("$quant")
    STOWAWAY_CAT_BACKEND+=("$backend"); STOWAWAY_CAT_PATH+=("$path")
    STOWAWAY_CAT_THINKING+=("$thinking"); STOWAWAY_CAT_SIZE+=("$size")
    STOWAWAY_CAT_FAMILY+=("$family"); STOWAWAY_CAT_ENGINES+=("$engines")
    STOWAWAY_CAT_THINKING_ON+=("${when_on:--}")
  done <<< "$rows"
  if (( ${#STOWAWAY_CAT_ID[@]} == 0 )); then
    STOWAWAY_CATALOG_ERROR="it lists no installed models"
    return 1
  fi
}

# stowaway_catalog_keep_installed: drop every entry whose install directory is
# gone, so what the launcher presents is what the disk holds whatever the
# catalog came from. STOWAWAY_CATALOG_JSON can name an older build's output and a
# model can be deleted between two runs; neither may leave a model or a width
# on the menu that cannot be loaded. Returns 1 when nothing is left.
stowaway_catalog_keep_installed() {
  local i
  local ids=() names=() quants=() backends=() paths=()
  local thinking=() sizes=() families=() engines=() when_on=()
  for (( i = 0; i < ${#STOWAWAY_CAT_ID[@]}; i++ )); do
    [[ -e "${STOWAWAY_CAT_PATH[$i]}" ]] || continue
    ids+=("${STOWAWAY_CAT_ID[$i]}"); names+=("${STOWAWAY_CAT_NAME[$i]}")
    quants+=("${STOWAWAY_CAT_QUANT[$i]}"); backends+=("${STOWAWAY_CAT_BACKEND[$i]}")
    paths+=("${STOWAWAY_CAT_PATH[$i]}"); thinking+=("${STOWAWAY_CAT_THINKING[$i]}")
    sizes+=("${STOWAWAY_CAT_SIZE[$i]}"); families+=("${STOWAWAY_CAT_FAMILY[$i]}")
    engines+=("${STOWAWAY_CAT_ENGINES[$i]}"); when_on+=("${STOWAWAY_CAT_THINKING_ON[$i]:--}")
  done
  stowaway_reset_catalog
  (( ${#ids[@]} > 0 )) || return 1
  STOWAWAY_CAT_ID=("${ids[@]+"${ids[@]}"}"); STOWAWAY_CAT_NAME=("${names[@]+"${names[@]}"}")
  STOWAWAY_CAT_QUANT=("${quants[@]+"${quants[@]}"}"); STOWAWAY_CAT_BACKEND=("${backends[@]+"${backends[@]}"}")
  STOWAWAY_CAT_PATH=("${paths[@]+"${paths[@]}"}"); STOWAWAY_CAT_THINKING=("${thinking[@]+"${thinking[@]}"}")
  STOWAWAY_CAT_SIZE=("${sizes[@]+"${sizes[@]}"}"); STOWAWAY_CAT_FAMILY=("${families[@]+"${families[@]}"}")
  STOWAWAY_CAT_ENGINES=("${engines[@]+"${engines[@]}"}")
  STOWAWAY_CAT_THINKING_ON=("${when_on[@]+"${when_on[@]}"}")
}

# stowaway_static_catalog <models-dir>: the same arrays from the built-in list,
# for a server that cannot report its catalog. No ids: such a server reports
# its one id once up.
#
# Only installs that are on disk are listed: this menu is what the person is
# about to load, so a model or a width that is not in models/ is not offered.
# The labels left out are collected in STOWAWAY_CATALOG_MISSING, so the caller can
# say in one line what TinyTitan supports but this checkout does not have. Returns
# 1 with STOWAWAY_CATALOG_ERROR set when models/ holds none of them.
stowaway_static_catalog() {
  local models_dir="$1" key bits dir added
  local missing=()
  stowaway_reset_catalog
  for key in "${STOWAWAY_ALL_MODELS[@]+"${STOWAWAY_ALL_MODELS[@]}"}"; do
    stowaway_resolve_model "$key"
    added=0
    for bits in 8 4; do
      stowaway_resolve_quant "$bits"
      dir="$models_dir/${STOWAWAY_MODEL_STEM}_${STOWAWAY_QUANT_DIR}"
      [[ -e "$dir" ]] || continue
      STOWAWAY_CAT_ID+=("-"); STOWAWAY_CAT_NAME+=("$STOWAWAY_MODEL_LABEL"); STOWAWAY_CAT_QUANT+=("$bits")
      STOWAWAY_CAT_BACKEND+=("${STOWAWAY_MODEL_ENGINES%%,*}")
      STOWAWAY_CAT_PATH+=("$dir"); STOWAWAY_CAT_THINKING+=("$STOWAWAY_MODEL_THINKING")
      STOWAWAY_CAT_SIZE+=("-"); STOWAWAY_CAT_FAMILY+=("$STOWAWAY_MODEL_FAMILY")
      STOWAWAY_CAT_ENGINES+=("$STOWAWAY_MODEL_ENGINES")
      STOWAWAY_CAT_THINKING_ON+=("$STOWAWAY_MODEL_THINKING_ON")
      added=1
    done
    (( added )) || missing+=("$STOWAWAY_MODEL_LABEL")
  done
  (( ${#missing[@]} > 0 )) && STOWAWAY_CATALOG_MISSING=("${missing[@]+"${missing[@]}"}")
  if (( ${#STOWAWAY_CAT_ID[@]} == 0 )); then
    STOWAWAY_CATALOG_ERROR="no install under $models_dir matches the built-in list"
    return 1
  fi
}

# stowaway_catalog_find_id <id> -> echoes the index of the entry with that id.
stowaway_catalog_find_id() {
  local i
  for (( i = 0; i < ${#STOWAWAY_CAT_ID[@]}; i++ )); do
    if [[ "${STOWAWAY_CAT_ID[$i]}" != "-" && "${STOWAWAY_CAT_ID[$i]}" == "$1" ]]; then
      echo "$i"
      return 0
    fi
  done
  return 1
}

# stowaway_catalog_find_dir <install directory name> -> echoes the index of the
# entry installed there. This is how an install key and a width (ornith 8)
# find their entry: the directory name is fixed by the installer, while
# the id is the server's to choose.
stowaway_catalog_find_dir() {
  local i
  for (( i = 0; i < ${#STOWAWAY_CAT_PATH[@]}; i++ )); do
    if [[ "$(basename "${STOWAWAY_CAT_PATH[$i]}")" == "$1" ]]; then
      echo "$i"
      return 0
    fi
  done
  return 1
}

# --- Persistent memory -------------------------------------------------
#
# Off unless STOWAWAY_MEMORY=1. Memory runs inside the server process, so there
# is no database to install or start, and it takes what it needs: measured,
# a hundred-chapter novel over ten sessions was about 100 KB. There is no
# RAM ceiling by default; STOWAWAY_MEMORY_CACHE_MIB sets one for anyone who
# wants it. The files live in a dedicated folder under the checkout,
# <TinyTitan>/memory, beside models/ (override with STOWAWAY_MEMORY_DIR). One file
# per project; a project untouched for 30 days is deleted, and at most 100
# are kept (STOWAWAY_MEMORY_RETENTION_DAYS, STOWAWAY_MEMORY_MAX_WORKSPACES).
#
# The workspace defaults to the directory the launcher was run from, which
# is the repository being worked on, so two checkouts never share memory.

stowaway_export_memory_environment() {
  local workspace_dir="${1:-$PWD}"
  export STOWAWAY_MEMORY="${STOWAWAY_MEMORY:-0}"
  [[ "$STOWAWAY_MEMORY" == "1" ]] || return 0
  # The home directory, its parent and the root are not projects. A server
  # launched from one and used for everything would put a novel and a
  # codebase in one fact store, so this refuses to start rather than mix.
  # The server applies the same rule on its own; this just says it earlier
  # and in the terminal the person is looking at.
  if [[ -z "${STOWAWAY_MEMORY_WORKSPACE:-}" ]]; then
    local resolved home_dir
    resolved="$(cd "$workspace_dir" 2>/dev/null && pwd -P)"
    home_dir="$(cd "$HOME" 2>/dev/null && pwd -P)"
    if [[ "$resolved" == "$home_dir" || "$resolved" == "$(dirname "$home_dir")" || "$resolved" == "/" ]]; then
      echo "ERROR: STOWAWAY_MEMORY=1 but this is launched from $resolved, which is not a project directory." >&2
      echo "       Memory would collect every project into one store. Either:" >&2
      echo "         cd <your project>   and run the start script again" >&2
      echo "       or name the workspace explicitly:" >&2
      echo "         STOWAWAY_MEMORY_WORKSPACE=my-project <start script>" >&2
      exit 2
    fi
  fi
  export STOWAWAY_WORKSPACE_DIR="${STOWAWAY_WORKSPACE_DIR:-$workspace_dir}"
  export STOWAWAY_MEMORY_NAMESPACE="${STOWAWAY_MEMORY_NAMESPACE:-tinytitan}"
  local stowaway_root
  stowaway_root="${BASE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
  export STOWAWAY_MEMORY_DIR="${STOWAWAY_MEMORY_DIR:-$stowaway_root/memory}"
}
