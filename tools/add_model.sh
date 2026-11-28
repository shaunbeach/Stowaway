#!/usr/bin/env bash
# Add a model from a Hugging Face URL: check it, pick a width and a disk, and
# let this script do the rest -- download, quantize, install, verify, clean up.
#
#   tools/add_model.sh                                   # asks for everything
#   tools/add_model.sh https://huggingface.co/<org>/<name>
#   tools/add_model.sh <org>/<name> --dry-run            # stop before downloading
#   stowaway add-model [...]                             # the same, via the launcher
#
# A GGUF repository (a name ending in -GGUF, or --gguf-file <file>) is handed
# to tools/add_gguf.sh, which keeps the GGUF's own quantization.
#
# Without a terminal (a script, an app), every question is a flag, and --yes
# answers each confirmation with its default:
#
#   tools/add_model.sh <url> --bits 4|8|both --to <location|/full/path> --yes
#       [--name <id>] [--keep-staging] [--allow-low-space] [--progress json]
#   tools/add_model.sh <url> --check-only [--progress json]    # the check alone
#   tools/add_model.sh --list-locations [--progress json]      # where it can go
#
# Every failure carries a stable code (`error ADD-DISK-SPACE: ...`) whose
# causes and fix are in docs/add-model-errors.md. --progress json writes one
# JSON object per line on stdout and nothing else there; the same document
# lists the events.
#
# What it can install is what the runtime serves: a Qwen3.5-MoE checkpoint at
# the 35B-A3B geometry (Qwen 3.6, Ornith 1.5, KAT-Coder, AgentWorld and their
# fine-tunes). tools/model_check.py decides that from the repo's metadata before
# a byte of weights is fetched, and says why when the answer is no.
#
# The pipeline is the one tools/install_models.sh runs for the shipped models --
# tools/prepare_agentworld.py (one ~70 GB download, one shard on disk at a
# time) then TinyTitanRepack --input-snapshot -- with the repo and commit taken
# from the URL instead of a pinned table row. The commit is resolved to a full
# sha once, so everything after this script's first question is reproducible.
#
# Staging lives on the chosen disk beside the models folder (add-model-staging),
# so one free-space check covers the whole run. The disks offered are the
# locations tools/model_manager.sh manages (TINYTITAN_MODEL_LOCATIONS); a model
# on another disk is served by pointing the launcher at its folder with
# TINYTITAN_MODELS_DIR.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${TINYTITAN_BIN_DIR:-$ROOT/.build/release}"
REPACK="$BIN_DIR/TinyTitanRepack"
DEFAULT_MODELS="${TINYTITAN_MODELS_DIR:-$ROOT/models}"
VENV="$HOME/.tinytitan/converter-venv"
ERRORS_DOC="$ROOT/docs/add-model-errors.md"
# The checker and the converter. Overridable only so the tests can stand in
# for a 70 GB download; a person has no reason to set these.
CHECK_SCRIPT="${TINYTITAN_MODEL_CHECK:-$ROOT/tools/model_check.py}"
CONVERTER="${TINYTITAN_ADD_MODEL_CONVERTER:-$ROOT/tools/prepare_agentworld.py}"

# shellcheck source=tools/lib/python.sh
source "$ROOT/tools/lib/python.sh"
# shellcheck source=tools/lib/model_locations.sh
source "$ROOT/tools/lib/model_locations.sh"

# Peak disk per choice, GB: in-flight source shards, the affine snapshot(s) and
# the install(s) all exist at once near the end. From docs/adding-a-model.md,
# re-derived against `prepare_agentworld.py --plan` (20.0 GB at 4-bit, 36.9 GB
# at 8-bit for the 35B-A3B geometry).
NEED_4=50
NEED_8=84
NEED_BOTH=125

SOURCE_ARG=""
DRY_RUN=0
ASSUME_YES=0
CHECK_ONLY=0
LIST_LOCATIONS=0
KEEP_STAGING=0
ALLOW_LOW_SPACE=0
JSON=0
OPT_NAME=""
OPT_BITS=""
OPT_TO=""
OPT_GGUF_FILE=""
LOG=""

# --- output ------------------------------------------------------------------

# A JSON string literal. Lines come from this script and from the converter and
# repacker; neither prints other control characters, and escape sequences are
# dropped rather than escaped.
json_str() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\t'/\\t}"
  s="${s//$'\r'/\\r}"
  s="${s//$'\n'/\\n}"
  s="${s//$'\033'/}"
  printf '"%s"' "$s"
}
# `,"key":"value"` and `,"key":value` (number, bool or prebuilt JSON).
jstr() { printf ',"%s":%s' "$1" "$(json_str "$2")"; }
jraw() { printf ',"%s":%s' "$1" "$2"; }
# A JSON array of strings from the arguments.
json_arr() {
  local out="" item
  for item in "$@"; do out="$out${out:+,}$(json_str "$item")"; done
  printf '[%s]' "$out"
}
# One event line on stdout: emit <event> [<fields from jstr/jraw>].
emit() { printf '{"event":"%s"%s}\n' "$1" "${2:-}"; }

# Text for a person. In JSON mode it is a `message` event, so stdout stays
# parseable line by line.
say() {
  if (( JSON )); then emit message "$(jstr text "$*")"; else printf '%s\n' "$*"; fi
}
bold() {
  if (( JSON )); then emit message "$(jstr text "$*")"
  elif [[ -t 1 ]]; then printf '\033[1m%s\033[0m\n' "$*"
  else printf '%s\n' "$*"; fi
}

# fail <code> <message> [<fix>] -- the one way this script stops on an error.
# The code is stable and is a heading in docs/add-model-errors.md; the message
# says what happened this time, the fix what to do about it.
fail() {
  local code="$1" message="$2" fix="${3:-}" anchor resumable=false
  anchor="$(printf '%s' "$code" | tr '[:upper:]' '[:lower:]')"
  case "$code" in ADD-NETWORK|ADD-CONVERT|ADD-CANCELLED) resumable=true ;; esac
  if [[ -n "$LOG" && -d "$(dirname "$LOG")" ]]; then
    printf 'error %s: %s\n' "$code" "$message" >> "$LOG"
  fi
  if (( JSON )); then
    emit error "$(jstr code "$code")$(jstr message "$message")$(jstr fix "$fix")$(jstr doc "$ERRORS_DOC#$anchor")$(jstr log "$LOG")$(jraw resumable "$resumable")"
  else
    {
      printf 'error %s: %s\n' "$code" "$message"
      [[ -n "$fix" ]] && printf '  fix:  %s\n' "$fix"
      [[ -n "$LOG" ]] && printf '  log:  %s\n' "$LOG"
      printf '  more: %s#%s\n' "$ERRORS_DOC" "$anchor"
    } >&2
  fi
  exit 1
}

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

# y/n question with a default; returns 0 for yes. --yes takes the default
# without asking, so a default-no question must be handled before it is asked.
confirm() {
  local prompt="$1" default="${2:-n}" reply hint="[y/N]"
  if (( ASSUME_YES )); then [[ "$default" == y ]]; return; fi
  [[ "$default" == y ]] && hint="[Y/n]"
  printf '%s %s ' "$prompt" "$hint"
  read -r reply || reply=""
  reply="${reply:-$default}"
  case "$reply" in
    y|Y|yes|YES|Yes) return 0 ;;
    *) return 1 ;;
  esac
}

# Free space in whole GB on the filesystem holding $1 (or its nearest parent).
# The label lets the tests pretend a disk is full (TINYTITAN_FREE_KB_OVERRIDE).
free_gb() {
  local kb
  kb="$(tinytitan_free_kb "$1" "${2:-}")"
  [[ -n "$kb" ]] && printf '%d' "$(( kb / 1000000 ))"
}

# Run a step, keeping its output in the log. In JSON mode each line becomes a
# `log` event, and the converter's `[n/N] <shard>` lines also a `shard` event.
run_logged() {
  if (( JSON )); then
    local line shard_re='^\[([0-9]+)/([0-9]+)\] (.+)$'
    "$@" 2>&1 | while IFS= read -r line; do
      printf '%s\n' "$line" >> "$LOG"
      emit log "$(jstr line "$line")"
      if [[ "$line" =~ $shard_re ]]; then
        emit shard "$(jraw done "${BASH_REMATCH[1]}")$(jraw total "${BASH_REMATCH[2]}")$(jstr name "${BASH_REMATCH[3]}")"
      fi
    done
    return "${PIPESTATUS[0]}"
  fi
  "$@" 2>&1 | tee -a "$LOG"
  return "${PIPESTATUS[0]}"
}

phase() {  # phase <name> <start|done|skip> [<bits>]
  (( JSON )) || return 0
  local extra=""
  [[ -n "${3:-}" ]] && extra="$(jraw bits "$3")"
  emit phase "$(jstr phase "$1")$(jstr state "$2")$extra"
}

# --- arguments ---------------------------------------------------------------

# --progress first, so even an argument error comes out in the format asked for.
prev=""
for arg in "$@"; do
  [[ "$prev" == --progress && "$arg" == json ]] && JSON=1
  prev="$arg"
done

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)         DRY_RUN=1; shift ;;
    --yes|-y)          ASSUME_YES=1; shift ;;
    --check-only)      CHECK_ONLY=1; shift ;;
    --list-locations)  LIST_LOCATIONS=1; shift ;;
    --keep-staging)    KEEP_STAGING=1; shift ;;
    --allow-low-space) ALLOW_LOW_SPACE=1; shift ;;
    --name|--bits|--to|--progress|--gguf-file)
      [[ $# -ge 2 ]] || fail ADD-USAGE "$1 needs a value" "see tools/add_model.sh --help"
      case "$1" in
        --gguf-file) OPT_GGUF_FILE="$2" ;;
        --name)     OPT_NAME="$2" ;;
        --bits)     OPT_BITS="$2" ;;
        --to)       OPT_TO="$2" ;;
        --progress) [[ "$2" == json || "$2" == text ]] \
                      || fail ADD-USAGE "--progress takes json or text, not $2" ;;
      esac
      shift 2 ;;
    --help|-h) usage; exit 0 ;;
    -*)        fail ADD-USAGE "unknown option: $1" "see tools/add_model.sh --help" ;;
    *)         [[ -z "$SOURCE_ARG" ]] || fail ADD-USAGE "one model at a time" "give one URL"
               SOURCE_ARG="$1"; shift ;;
  esac
done

# A GGUF repository (llama.cpp's format) has its own route: tools/add_gguf.sh
# keeps the file's K-quant experts instead of quantizing from bf16. Anything
# named *-GGUF, or given --gguf-file, goes there with the flags that apply.
if [[ -n "$OPT_GGUF_FILE" || "$(printf '%s' "$SOURCE_ARG" | tr '[:upper:]' '[:lower:]')" == *-gguf ]]; then
  gguf_args=("$SOURCE_ARG")
  [[ -n "$OPT_GGUF_FILE" ]] && gguf_args+=(--file "$OPT_GGUF_FILE")
  [[ -n "$OPT_TO" ]] && gguf_args+=(--to "$OPT_TO")
  [[ -n "$OPT_NAME" ]] && gguf_args+=(--name "$OPT_NAME")
  (( ASSUME_YES )) && gguf_args+=(--yes)
  (( DRY_RUN )) && gguf_args+=(--dry-run)
  exec "$ROOT/tools/add_gguf.sh" ${gguf_args[@]+"${gguf_args[@]}"}
fi

case "$OPT_BITS" in
  ""|4|8|both) ;;
  *) fail ADD-USAGE "--bits takes 4, 8 or both, not $OPT_BITS" ;;
esac
# The modes that ask nothing. Everything else either has a person at a
# terminal or has every answer in a flag.
asks_nothing=$(( CHECK_ONLY || LIST_LOCATIONS ))
if (( ! asks_nothing && ! ASSUME_YES )); then
  (( JSON )) && fail ADD-USAGE "--progress json needs --yes: there is no one to answer questions" \
    "add --yes with --bits and --to"
  [[ -t 0 ]] || fail ADD-USAGE "this asks questions and there is no terminal to answer them" \
    "run it in a terminal, or pass --bits, --to and --yes"
fi
if (( ASSUME_YES && ! asks_nothing )); then
  [[ -n "$SOURCE_ARG" ]] || fail ADD-USAGE "--yes needs the model URL" "pass it as the first argument"
  [[ -n "$OPT_BITS" ]] || fail ADD-USAGE "--yes needs --bits (4, 8 or both)" "add --bits 4 for the usual build"
  [[ -n "$OPT_TO" ]] || fail ADD-USAGE "--yes needs --to (a location such as internal, or a full path)" \
    "tools/add_model.sh --list-locations shows the choices"
fi

# A stop from outside (Ctrl-C, or an app's Cancel) is reported like any other
# end, so whoever started it learns that a rerun resumes.
trap 'fail ADD-CANCELLED "stopped before it finished" "run the same command again to start over; a finished install is kept"' INT TERM

# --- the disks ---------------------------------------------------------------

# Candidates: the named locations (tools/lib/model_locations.sh -- the same
# ones tools/model_manager.sh moves models between), then any other mounted
# volume, which would get a new TinyTitan/models folder. /Volumes/<boot disk>
# is a symlink to /, and offering it would list the same disk twice.
disk_labels=()
disk_models=()
disk_starts=()
disk_named=()
find_disks() {
  local i vol covered
  tinytitan_load_locations "$ROOT"
  for (( i = 0; i < ${#LOC_LABELS[@]}; i++ )); do
    tinytitan_location_online "${LOC_PATHS[$i]}" || continue
    disk_labels+=("${LOC_LABELS[$i]}")
    disk_models+=("${LOC_PATHS[$i]}")
    disk_starts+=("${LOC_STARTS[$i]}")
    disk_named+=(1)
  done
  for vol in /Volumes/*; do
    [[ -d "$vol" && ! -L "$vol" && -w "$vol" ]] || continue
    covered=0
    for (( i = 0; i < ${#disk_models[@]}; i++ )); do
      [[ "${disk_models[$i]}" == "$vol"/* ]] && covered=1
    done
    (( covered )) && continue
    disk_labels+=("$(basename "$vol") (new folder)")
    disk_models+=("$vol/TinyTitan/models")
    disk_starts+=("")
    disk_named+=(0)
  done
}

if (( LIST_LOCATIONS )); then
  find_disks
  for (( i = 0; i < ${#disk_labels[@]}; i++ )); do
    gb="$(free_gb "${disk_models[$i]}" "${disk_labels[$i]}")"
    if (( JSON )); then
      named=false; (( disk_named[i] )) && named=true
      emit location "$(jstr label "${disk_labels[$i]}")$(jstr path "${disk_models[$i]}")$(jraw free_gb "${gb:-null}")$(jstr start "${disk_starts[$i]}")$(jraw named "$named")"
    else
      printf '%-24s %6s GB free  %s\n' "${disk_labels[$i]}" "${gb:-?}" "${disk_models[$i]}"
    fi
  done
  exit 0
fi

command -v curl >/dev/null || fail ADD-PREREQ "curl is not installed" \
  "curl ships with macOS; check that /usr/bin is on PATH"

(( JSON )) || { echo; bold "Stowaway: add a model from Hugging Face"; echo; }

# --- 1. the model ------------------------------------------------------------

if [[ -z "$SOURCE_ARG" ]]; then
  (( ASSUME_YES || asks_nothing )) && fail ADD-USAGE "no model given" "pass the Hugging Face URL"
  printf 'Model URL (or <org>/<name>): '
  read -r SOURCE_ARG || SOURCE_ARG=""
fi
[[ -n "$SOURCE_ARG" ]] || fail ADD-USAGE "no model given" "pass the Hugging Face URL"

# The checker is standard-library Python, so any python3 runs it -- including
# the stock 3.9 that cannot run the converter itself.
CHECK_PY="$(command -v python3 || echo /usr/bin/python3)"
say "Checking $SOURCE_ARG (metadata only, no weights) ..."
check_out="$("$CHECK_PY" "$CHECK_SCRIPT" "$SOURCE_ARG" --kv 2>&1)"

verdict="" repo="" revision="" model_id="" download_gb="" template="" error_kind="" model_type=""
reasons=()
notes=()
while IFS= read -r line; do
  key="${line%%=*}"
  value="${line#*=}"
  case "$key" in
    verdict)     verdict="$value" ;;
    error_kind)  error_kind="$value" ;;
    repo)        repo="$value" ;;
    revision)    revision="$value" ;;
    model_type)  model_type="$value" ;;
    model_id)    model_id="$value" ;;
    download_gb) download_gb="$value" ;;
    template)    template="$value" ;;
    reason)      reasons+=("$value") ;;
    note)        notes+=("$value") ;;
  esac
done <<<"$check_out"

if (( JSON )); then
  emit check "$(jstr verdict "${verdict:-error}")$(jstr repo "$repo")$(jstr revision "$revision")$(jstr model_id "$model_id")$(jraw download_gb "${download_gb:-0}")$(jstr template "$template")$(jraw reasons "$(json_arr ${reasons[@]+"${reasons[@]}"})")$(jraw notes "$(json_arr ${notes[@]+"${notes[@]}"})")"
else
  echo
  case "$verdict" in
    ready)
      bold "Compatible: $repo"
      say "  commit   $revision"
      say "  download ~${download_gb} GB"
      for n in ${notes[@]+"${notes[@]}"}; do say "  note     $n"; done
      ;;
    blocked)     bold "This repo cannot be installed as it stands:" ;;
    unsupported) bold "Stowaway does not run this model:" ;;
    *)           bold "The check did not complete:" ;;
  esac
  [[ "$verdict" == ready ]] || for r in ${reasons[@]+"${reasons[@]}"}; do say "  $r"; done
fi

first_reason="${reasons[0]:-}"
case "$verdict" in
  ready) ;;
  blocked)
    for r in ${reasons[@]+"${reasons[@]}"}; do
      case "$r" in
        "the repo is gated"*|"the repo is private"*)
          fail ADD-ACCESS "$r" "pick another upload of the same model that is public and not gated" ;;
      esac
    done
    fail ADD-BLOCKED "$first_reason" \
      "look for another upload of the same model with complete BF16 safetensors and a tokenizer" ;;
  unsupported)
    fail ADD-UNSUPPORTED "$first_reason" \
      "only Qwen3.5-MoE checkpoints at the 35B-A3B size install this way (README, Models)" ;;
  error)
    case "$error_kind" in
      input)  fail ADD-BAD-URL "$first_reason" \
                "paste the model page's address, https://huggingface.co/<org>/<name>, or just <org>/<name>" ;;
      access) fail ADD-ACCESS "$first_reason" \
                "check the spelling; if the page opens in a browser, the repo is gated or private" ;;
      *)      fail ADD-NETWORK "$first_reason" \
                "check the internet connection, then try again" ;;
    esac ;;
  *)
    (( JSON )) || [[ ${#reasons[@]} -gt 0 ]] || printf '%s\n' "$check_out" >&2
    fail ADD-CHECK-FAILED "the compatibility check stopped without an answer: $(printf '%s' "$check_out" | tail -1)" \
      "run python3 tools/model_check.py <url> to see its whole output" ;;
esac
if [[ "$template" == differs ]]; then
  (( JSON )) || echo
  say "The chat template differs from Qwen 3.6's. The model will run, but check"
  say "tool calls and thinking output before relying on them."
fi
(( CHECK_ONLY )) && exit 0

# The name it is served under (`<id>_4-Bit`) and installed as (`<id>_4Bit`).
if [[ -n "$OPT_NAME" ]]; then
  model_id="$OPT_NAME"
elif (( ! ASSUME_YES )); then
  echo
  printf 'Name for this model [%s]: ' "$model_id"
  read -r reply || reply=""
  [[ -n "$reply" ]] && model_id="$reply"
fi
if [[ ! "$model_id" =~ ^[a-z0-9][a-z0-9.-]*$ ]]; then
  fail ADD-BAD-NAME "\"$model_id\" is not a usable name" \
    "use lowercase letters, digits, dots and dashes, starting with a letter or digit"
fi

# --- 2. the width ------------------------------------------------------------

if [[ "$model_type" == "gemma4" ]]; then
  if [[ -n "$OPT_BITS" && "$OPT_BITS" != "4" ]]; then
    fail ADD-USAGE "Gemma 4 is served at 4-bit (with 8-bit router) by Stowaway" \
      "choose 4-bit for Gemma 4 models"
  fi
  OPT_BITS=4
  widths=(4)
  need=65
elif [[ -z "$OPT_BITS" ]]; then
  echo
  say "Which build?"
  say "  1) 4-bit   ~20 GB installed   smaller, faster to stream  (peak disk ~${NEED_4} GB)"
  say "  2) 8-bit   ~37 GB installed   closest to the original    (peak disk ~${NEED_8} GB)"
  say "  3) both    one download, two installs                    (peak disk ~${NEED_BOTH} GB)"
  printf 'Choice [1-3] (Enter for 4-bit): '
  read -r reply || reply=""
  case "${reply:-1}" in
    1) OPT_BITS=4 ;;
    2) OPT_BITS=8 ;;
    3) OPT_BITS=both ;;
    *) fail ADD-USAGE "not a choice: $reply" "answer 1, 2 or 3" ;;
  esac
fi
case "$OPT_BITS" in
  4)    widths=(4); need=${need:-$NEED_4} ;;
  8)    widths=(8); need=$NEED_8 ;;
  both) widths=(4 8); need=$NEED_BOTH ;;
esac

# --- 3. the disk -------------------------------------------------------------

# Staging goes beside the models folder, never inside it, so a half-converted
# snapshot can never be mistaken for an install; model_manager.sh's `clean`
# knows the name.
find_disks
models_dir=""
start_cmd=""
disk_label=""
if [[ -n "$OPT_TO" && "$OPT_TO" != /* && "$OPT_TO" != "~"* ]]; then
  # A location by label. One that exists but is not mounted gets its own
  # message: "not found" would send a person looking for a typo.
  for (( i = 0; i < ${#disk_labels[@]}; i++ )); do
    if [[ "${disk_labels[$i]}" == "$OPT_TO" ]]; then
      models_dir="${disk_models[$i]}"
      start_cmd="${disk_starts[$i]}"
      disk_label="$OPT_TO"
    fi
  done
  if [[ -z "$models_dir" ]]; then
    if tinytitan_location_index "$OPT_TO" >/dev/null; then
      fail ADD-LOCATION "the drive for location $OPT_TO is not connected" \
        "connect it, or choose another location"
    fi
    fail ADD-LOCATION "no location named $OPT_TO (known: ${LOC_LABELS[*]+"${LOC_LABELS[*]}"})" \
      "use one of the known names, or a full path starting with /"
  fi
elif [[ -n "$OPT_TO" ]]; then
  models_dir="$OPT_TO"
else
  echo
  say "Where should it be stored? (needs ~${need} GB free while converting)"
  # Enter takes the first disk with room, not merely the first disk: offering a
  # default that fails the space check an hour into the download helps no one.
  default_disk=0
  for (( i = 0; i < ${#disk_labels[@]}; i++ )); do
    gb="$(free_gb "${disk_models[$i]}" "${disk_labels[$i]}")"
    mark="ok"
    if [[ -n "$gb" ]] && (( gb < need )); then
      mark="NOT ENOUGH SPACE"
    elif (( default_disk == 0 )); then
      default_disk=$(( i + 1 ))
    fi
    printf '  %d) %-24s %6s GB free  %-16s %s\n' "$((i + 1))" "${disk_labels[$i]}" \
      "${gb:-?}" "$mark" "${disk_models[$i]}"
  done
  other=$(( ${#disk_labels[@]} + 1 ))
  printf '  %d) another folder...\n' "$other"
  (( default_disk > 0 )) || default_disk=$other
  printf 'Choice [1-%d] (Enter for %d): ' "$other" "$default_disk"
  read -r reply || reply=""
  reply="${reply:-$default_disk}"
  [[ "$reply" =~ ^[0-9]+$ ]] && (( reply >= 1 && reply <= other )) \
    || fail ADD-USAGE "not a choice: $reply" "answer with one of the numbers listed"
  if (( reply == other )); then
    printf 'Folder for the models (a full path, e.g. /Volumes/Disk/models): '
    read -r models_dir || models_dir=""
    [[ -n "$models_dir" ]] || fail ADD-USAGE "no folder given" "type a full path, e.g. /Volumes/Disk/models"
  else
    models_dir="${disk_models[$((reply - 1))]}"
    start_cmd="${disk_starts[$((reply - 1))]}"
    disk_label="${disk_labels[$((reply - 1))]}"
  fi
fi
if [[ -z "$disk_label" ]]; then
  # A folder given by path, from --to or the menu's last entry.
  models_dir="${models_dir/#\~/$HOME}"
  # A relative answer is almost always a menu number typed at the wrong
  # prompt, and it would quietly create a folder under the current directory.
  [[ "$models_dir" == /* ]] || fail ADD-FOLDER "$models_dir is not a full path" \
    "give a full path starting with / or ~"
  models_dir="${models_dir%/}"
  parent="$models_dir"
  while [[ ! -e "$parent" ]]; do parent="$(dirname "$parent")"; done
  [[ -d "$parent" && -w "$parent" ]] || fail ADD-FOLDER "cannot write under $parent" \
    "choose a folder you own, on a drive that is connected and not read-only"
  if [[ ! -d "$models_dir" ]]; then
    confirm "$models_dir does not exist. Create it?" y || exit 1
  fi
  # A path that is one of the named locations still gets its start command.
  for (( i = 0; i < ${#disk_models[@]}; i++ )); do
    [[ "${disk_models[$i]}" == "$models_dir" ]] && start_cmd="${disk_starts[$i]}"
  done
fi
staging_root="$(dirname "$models_dir")/add-model-staging"
staging="$staging_root/$model_id"

gb="$(free_gb "$models_dir" "$disk_label")"
if [[ -n "$gb" ]] && (( gb < need )); then
  if (( ALLOW_LOW_SPACE )); then
    say "Only ${gb} GB free there (about ${need} GB needed); continuing as asked."
  elif (( ASSUME_YES )); then
    fail ADD-DISK-SPACE "only ${gb} GB free in $models_dir; this build needs about ${need} GB while converting" \
      "free some space, choose another drive, or a smaller build; add --allow-low-space when resuming a run whose download is already on that disk"
  else
    say "Only ${gb} GB free there; this needs about ${need} GB."
    confirm "Continue anyway?" n || exit 1
  fi
fi

# --- 4. the tools ------------------------------------------------------------

PY=""
need_venv=0
if [[ "$model_type" == "gemma4" ]]; then
  gemma_deps="import torch, safetensors, huggingface_hub"
  for candidate in \
    "${TINYTITAN_PYTHON:-}" \
    "$(command -v python3.14 2>/dev/null)" \
    "$(command -v python3.13 2>/dev/null)" \
    "$(command -v python3.12 2>/dev/null)" \
    "$(command -v python3.11 2>/dev/null)" \
    "$(command -v python3.10 2>/dev/null)" \
    "$(command -v python3 2>/dev/null)" \
    "$(command -v python 2>/dev/null)" \
    "$VENV/bin/python"
  do
    [[ -n "$candidate" && -x "$candidate" ]] || continue
    if "$candidate" -c "$gemma_deps" 2>/dev/null; then
      PY="$candidate"
      break
    fi
  done
  if [[ -z "$PY" ]]; then
    fail ADD-PYTHON "the Gemma 4 converter needs Python with torch, safetensors and huggingface_hub" \
      "install them with: python3 -m pip install torch safetensors huggingface_hub"
  fi
else
  # The converter's Python: whatever tools/lib/python.sh finds, else this
  # script's own virtualenv, else offer to make one. Nothing is installed without
  # asking.
  if [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c "$TINYTITAN_PYTHON_DEPS" 2>/dev/null; then
    PY="$VENV/bin/python"
  elif PY="$(tinytitan_resolve_python 2>/dev/null)"; then
    :
  else
    PY=""
  fi
  if [[ -z "$PY" ]]; then
    base_py=""
    for candidate in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
      c="$(command -v "$candidate" 2>/dev/null)" || continue
      "$c" -c 'import sys; assert sys.version_info >= (3, 10)' 2>/dev/null || continue
      base_py="$c"
      break
    done
    [[ -n "$base_py" ]] || fail ADD-PYTHON "the converter needs Python 3.10 or newer and none was found" \
      "install one (brew install python), then run this again"
    need_venv=1
  fi
fi

need_build=0
[[ -x "$REPACK" ]] || need_build=1
if (( need_build )); then
  command -v swift >/dev/null || fail ADD-BUILD "TinyTitanRepack is not built and swift is not installed" \
    "install Apple's command-line tools (xcode-select --install), or run tools/install_optimized.sh"
fi

# --- 5. confirm --------------------------------------------------------------

snapshot_for() {
  if (( ${#widths[@]} == 1 )); then echo "$staging/affine-${widths[0]}bit"
  else echo "$staging/affine-$1bit"; fi
}

if (( JSON )); then
  emit plan "$(jstr name "$model_id")$(jstr repo "$repo")$(jstr revision "$revision")$(jraw bits "[$(IFS=,; printf '%s' ${widths[*]+"${widths[*]}"})]")$(jstr models_dir "$models_dir")$(jstr staging "$staging")$(jraw need_gb "$need")$(jraw free_gb "${gb:-null}")$(jraw download_gb "${download_gb:-0}")$(jraw create_venv "$( (( need_venv )) && echo true || echo false)")$(jraw build_repack "$( (( need_build )) && echo true || echo false)")"
else
  echo
  bold "Ready to add $repo"
  say "  name        $model_id"
  say "  build       $(for w in ${widths[@]+"${widths[@]}"}; do printf '%s-bit ' "$w"; done)"
  say "  models in   $models_dir"
  say "  staging in  $staging (deleted at the end if you choose)"
  say "  download    ~${download_gb} GB; the run usually takes an hour or more"
  (( need_venv )) && say "  first       create $VENV and install numpy, safetensors, ml_dtypes"
  (( need_build )) && say "  first       build TinyTitanRepack (swift build -c release, a few minutes)"
  echo
fi
if (( DRY_RUN )); then
  if [[ "$model_type" == "gemma4" ]]; then
    commands=("$PY tools/prepare_gemma.py --repo $repo ${revision:+--revision $revision} --staging $staging/shards --output $models_dir/${model_id}_4Bit")
  else
    (( ${#widths[@]} == 1 )) && out_arg="$(snapshot_for "${widths[0]}")" || out_arg="$staging/affine"
    commands=("${PY:-<venv python>} tools/prepare_agentworld.py --repo $repo --revision $revision --bits ${widths[*]+"${widths[*]}"} --output $out_arg --work $staging/shards")
    for w in ${widths[@]+"${widths[@]}"}; do
      commands+=("$REPACK --input-snapshot $(snapshot_for "$w") --model-id $model_id --output $models_dir/${model_id}_${w}Bit")
    done
  fi
  if (( JSON )); then
    emit dry_run "$(jraw commands "$(json_arr ${commands[@]+"${commands[@]}"})")"
  else
    say "Dry run: this is where it would start. Commands:"
    for c in ${commands[@]+"${commands[@]}"}; do say "  $c"; done
  fi
  exit 0
fi
confirm "Start?" y || exit 1

# --- 6. run ------------------------------------------------------------------

mkdir -p "$staging" "$models_dir" || fail ADD-FOLDER "cannot create $staging or $models_dir" \
  "check the drive is connected and writable"
# Mark the staging folder as in use for as long as this script runs, so
# `tools/model_manager.sh clean` in another window cannot delete the download
# out from under it. A marker left by a killed run names a dead process and
# stops protecting anything.
printf '%s\n' "$$" > "$staging/.in-use"
trap 'rm -f "$staging/.in-use"' EXIT
LOG="$staging/add-model.log"
say "Logging to $LOG"
# Keep the Mac awake for the length of the run; the download is the long part
# and sleep would stall it.
caffeinate -i -w $$ >/dev/null 2>&1 &
# Python's output reaches the log (and an app) as it is printed, not in blocks.
export PYTHONUNBUFFERED=1

if (( need_venv )); then
  phase venv start
  say "Creating the converter's Python environment ..."
  run_logged "$base_py" -m venv "$VENV" || fail ADD-VENV "could not create $VENV" \
    "delete $VENV if it exists, then run this again"
  run_logged "$VENV/bin/pip" install --quiet --disable-pip-version-check numpy safetensors ml_dtypes \
    || fail ADD-VENV "could not install numpy, safetensors and ml_dtypes into $VENV" \
      "check the internet connection; if it keeps failing, delete $VENV and run this again"
  PY="$VENV/bin/python"
  phase venv done
fi
if (( need_build )); then
  phase build start
  say "Building TinyTitanRepack ..."
  ( cd "$ROOT" && run_logged swift build -c release --product TinyTitanRepack ) \
    || fail ADD-BUILD "building TinyTitanRepack failed" \
      "run swift build -c release in $ROOT to see the compiler error"
  phase build done
fi

installed=()
if [[ "$model_type" == "gemma4" ]]; then
  dest="$models_dir/${model_id}_4Bit"
  if [[ -f "$dest/manifest.json" && -f "$dest/verified-install.json" ]]; then
    phase download skip
    phase install skip 4
    say "$dest is already installed; leaving it."
    installed=(4)
  else
    if [[ -e "$dest" ]]; then
      say "$dest exists but is not a complete install."
      confirm "Replace it?" y || exit 1
      rm -rf "$dest"
    fi
    phase download start
    bold "Downloading and converting (about ${download_gb} GB) ..."
    run_logged "$PY" "$ROOT/tools/prepare_gemma.py" --repo "$repo" \
        ${revision:+--revision "$revision"} \
        --model-id "$model_id" \
        --staging "$staging/shards" --output "$dest" \
        --repack "$REPACK" \
      || fail ADD-CONVERT "downloading or converting the Gemma 4 weights failed" \
        "the log's last lines say what stopped it; run the same command again to retry"
    phase download done
    phase install start 4
    if [[ ! -f "$dest/verified-install.json" ]]; then
      say "Issuing the install receipt ..."
      run_logged "$REPACK" --verify-install --input-gturbo "$dest" \
        || fail ADD-VERIFY "the 4-bit install at $dest did not verify" \
          "run TinyTitanRepack --verify-install --input-gturbo $dest to see which file is wrong"
    fi
    phase install done 4
    installed=(4)
  fi
else
  snapshots_complete=1
  for w in ${widths[@]+"${widths[@]}"}; do
    [[ -f "$(snapshot_for "$w")/model.safetensors.index.json" ]] || snapshots_complete=0
  done
  if (( snapshots_complete )); then
    phase download skip
    say "Converted snapshot already present; skipping the download."
  else
    # The converter never clears its output folder, so a run that died part way
    # leaves orphan shards the next one would install beside the new ones. The
    # in-flight source shards under shards/ are kept: those downloads resume.
    for w in ${widths[@]+"${widths[@]}"}; do
      snap="$(snapshot_for "$w")"
      if [[ -d "$snap" ]]; then
        say "A previous run left a partial snapshot at $snap."
        confirm "Remove it and convert again?" y || exit 1
        rm -rf "$snap"
      fi
    done
    (( ${#widths[@]} == 1 )) && out_arg="$(snapshot_for "${widths[0]}")" || out_arg="$staging/affine"
    phase download start
    bold "Downloading and converting (about ${download_gb} GB) ..."
    run_logged "$PY" "$CONVERTER" --repo "$repo" --revision "$revision" \
        --bits ${widths[@]+"${widths[@]}"} --output "$out_arg" --work "$staging/shards" \
      || fail ADD-CONVERT "downloading or converting the weights failed" \
        "the log's last lines say what stopped it; run the same command again to retry (the conversion starts over from the first shard)"
    phase download done
  fi

  for w in ${widths[@]+"${widths[@]}"}; do
    dest="$models_dir/${model_id}_${w}Bit"
    if [[ -f "$dest/manifest.json" && -f "$dest/verified-install.json" ]]; then
      phase install skip "$w"
      say "$dest is already installed; leaving it."
      installed+=("$w")
      continue
    fi
    overwrite=()
    if [[ -e "$dest" ]]; then
      say "$dest exists but is not a complete install."
      confirm "Replace it?" y || exit 1
      overwrite=(--overwrite)
    fi
    phase install start "$w"
    bold "Installing ${w}-bit -> $dest"
    run_logged "$REPACK" --input-snapshot "$(snapshot_for "$w")" --model-id "$model_id" \
        --output "$dest" ${overwrite[@]+"${overwrite[@]}"} \
      || fail ADD-INSTALL "TinyTitanRepack could not install the ${w}-bit build into $dest" \
        "the log's last lines name the problem; run this again to retry from the converted snapshot"
    if [[ ! -f "$dest/verified-install.json" ]]; then
      say "Issuing the install receipt ..."
      run_logged "$REPACK" --verify-install --input-gturbo "$dest" \
        || fail ADD-VERIFY "the ${w}-bit install at $dest did not verify" \
          "run TinyTitanRepack --verify-install --input-gturbo $dest to see which file is wrong"
    fi
    phase install done "$w"
    installed+=("$w")
  done
fi

# --- 7. clean up and say how to run it ---------------------------------------

(( JSON )) || echo
if (( KEEP_STAGING )); then
  say "Keeping the staging copy in $staging."
elif confirm "Delete the staging copy in $staging to free its space?" y; then
  phase cleanup start
  # Only the folder this script made for this model.
  rm -rf "$staging"
  rmdir "$staging_root" 2>/dev/null || true
  phase cleanup done
fi

if [[ "$model_type" == "gemma4" ]]; then
  if command -v gemma >/dev/null 2>&1 && [[ "$model_id" == "gemma-4" ]]; then
    start_line="gemma"
  else
    start_line="~/.tinytitan/bin/TinyTitanServer --model $models_dir/${model_id}_4Bit --port 8083"
  fi
else
  served="${model_id}_${installed[0]}-Bit"
  if [[ -n "$start_cmd" ]]; then
    start_line="$start_cmd --model $served"
  elif [[ "$models_dir" == "$DEFAULT_MODELS" ]]; then
    start_line="stowaway --model $served"
  else
    start_line="TINYTITAN_MODELS_DIR=\"$models_dir\" stowaway --model $served"
  fi
fi
if (( JSON )); then
  installs=""
  for w in ${installed[@]+"${installed[@]}"}; do
    installs="$installs${installs:+,}{\"bits\":$w$(jstr path "$models_dir/${model_id}_${w}Bit")$(jstr serve_as "${model_id}_${w}-Bit")}"
  done
  emit done "$(jstr name "$model_id")$(jraw installs "[$installs]")$(jstr start "$start_line")"
  exit 0
fi
echo
bold "Done: $model_id"
for w in ${installed[@]+"${installed[@]}"}; do
  say "  ${w}-bit   $models_dir/${model_id}_${w}Bit   (served as ${model_id}_${w}-Bit)"
done
echo
say "Start it:"
say "  $start_line"
if [[ "$model_type" != "gemma4" && -z "$start_cmd" && "$models_dir" != "$DEFAULT_MODELS" ]]; then
  say "(the launcher reads one models folder; put that export in ~/.zshrc to make it stick)"
fi
say "First check: ask it to complete \"The capital of France is\" and expect Paris."
