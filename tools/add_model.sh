#!/usr/bin/env bash
# Add a model from a Hugging Face URL: check it, pick a width and a disk, and
# let this script do the rest -- download, quantize, install, verify, clean up.
#
#   tools/add_model.sh                                   # asks for everything
#   tools/add_model.sh https://huggingface.co/<org>/<name>
#   tools/add_model.sh <org>/<name> --dry-run            # stop before downloading
#   stowaway add-model [...]                             # the same, via the launcher
#
# Two routes. A model page with BF16 safetensors is downloaded and quantized
# here (below). A GGUF repository (llama.cpp's format: a name ending in -GGUF,
# a link to one .gguf file, --gguf or --gguf-file) installs with the GGUF's own
# quantization: it lists the files, checks the chosen one's header before
# downloading, and takes the tokenizer from the original model's repository.
# A repository with no usable safetensors but GGUF files takes that route too.
#
# Without a terminal (a script, an app), every question is a flag, and --yes
# answers each confirmation with its default:
#
#   tools/add_model.sh <url> --bits 4|8|both --to <location|/full/path> --yes
#       [--name <id>] [--keep-staging] [--allow-low-space] [--progress json]
#   tools/add_model.sh <org>/<name>-GGUF --gguf-file <file>.gguf --to <...> --yes
#       [--gguf-base <org>/<original>] [--name <id>] [--keep-staging] [--progress json]
#   tools/add_model.sh <url> --check-only [--progress json]    # the check alone
#   tools/add_model.sh --list-locations [--progress json]      # where it can go
#
# Every failure carries a stable code (`error ADD-DISK-SPACE: ...`) whose
# causes and fix are in docs/guides/add-model-errors.md. --progress json writes one
# JSON object per line on stdout and nothing else there; the same document
# lists the events.
#
# What it can install is what the runtime serves: a Qwen3.5-MoE checkpoint at
# the 35B-A3B geometry (Qwen 3.6, Ornith 1.5, KAT-Coder, AgentWorld and their
# fine-tunes), a Gemma 4 26B-A4B, or a GGUF of the Qwen 3.5/3.6 35B-A3B family,
# of Inkling 2 Mini, of Gemma 4 26B-A4B or of Qwen4 35B-A3B (whose n-gram table
# is the second file of the split). tools/model_check.py (safetensors) and
# tools/gguf_check.py (GGUF) decide that before a byte of weights is fetched,
# and say why when the answer is no.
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
#
# What a run installs, replaces and deletes (the staging copy) is recorded in
# the model history, ~/.tinytitan/model-log.jsonl (tools/lib/model_log.sh;
# `tools/model_manager.sh log` reads it). A check or dry run records nothing.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${TINYTITAN_BIN_DIR:-$ROOT/.build/release}"
REPACK="$BIN_DIR/TinyTitanRepack"
DEFAULT_MODELS="${TINYTITAN_MODELS_DIR:-$ROOT/models}"
VENV="$HOME/.tinytitan/converter-venv"
ERRORS_DOC="$ROOT/docs/guides/add-model-errors.md"
# The checker and the converter. Overridable only so the tests can stand in
# for a 70 GB download; a person has no reason to set these.
CHECK_SCRIPT="${TINYTITAN_MODEL_CHECK:-$ROOT/tools/model_check.py}"
CONVERTER="${TINYTITAN_ADD_MODEL_CONVERTER:-$ROOT/tools/prepare_agentworld.py}"
GGUF_CHECK_SCRIPT="${TINYTITAN_GGUF_CHECK:-$ROOT/tools/gguf_check.py}"
HF_BASE="${TINYTITAN_HF_BASE:-https://huggingface.co}"

# shellcheck source=tools/lib/python.sh
source "$ROOT/tools/lib/python.sh"
# shellcheck source=tools/lib/model_locations.sh
source "$ROOT/tools/lib/model_locations.sh"
# shellcheck source=tools/lib/model_log.sh
source "$ROOT/tools/lib/model_log.sh"
mlog_setup "$ROOT" add_model
trap mlog_exit_hook EXIT

# Peak disk per choice, GB: in-flight source shards, the affine snapshot(s) and
# the install(s) all exist at once near the end. From docs/contributing/adding-a-model.md,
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
OPT_GGUF_BASE=""
GGUF_ROUTE=0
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
# The code is stable and is a heading in docs/guides/add-model-errors.md; the message
# says what happened this time, the fix what to do about it.
fail() {
  local code="$1" message="$2" fix="${3:-}" anchor resumable=false
  anchor="$(printf '%s' "$code" | tr '[:upper:]' '[:lower:]')"
  case "$code" in ADD-NETWORK|ADD-CHECKSUM|ADD-CONVERT|ADD-CANCELLED) resumable=true ;; esac
  MLOG_REASON="$code: $message"
  [[ "$code" == ADD-CANCELLED ]] && MLOG_STOP_RESULT=cancelled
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
    --gguf)            GGUF_ROUTE=1; shift ;;
    --name|--bits|--to|--progress|--gguf-file|--gguf-base)
      [[ $# -ge 2 ]] || fail ADD-USAGE "$1 needs a value" "see tools/add_model.sh --help"
      case "$1" in
        --gguf-file) OPT_GGUF_FILE="$2"; GGUF_ROUTE=1 ;;
        --gguf-base) OPT_GGUF_BASE="$2"; GGUF_ROUTE=1 ;;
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
  disk_labels=() disk_models=() disk_starts=() disk_named=()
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

# choose_disk: the destination for an install needing $need GB at its peak,
# from --to or a menu. Sets models_dir, start_cmd, disk_label and gb.
choose_disk() {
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

# How to start an install, by the name the server serves it under.
start_line_for() {
  if [[ -n "$start_cmd" ]]; then
    printf '%s --model %s' "$start_cmd" "$1"
  elif [[ "$models_dir" == "$DEFAULT_MODELS" ]]; then
    printf 'stowaway --model %s' "$1"
  else
    printf 'TINYTITAN_MODELS_DIR="%s" stowaway --model %s' "$models_dir" "$1"
  fi
}

# --- the GGUF route ------------------------------------------------------------
#
# A GGUF keeps the quantization it was made with: the routed experts stay in
# its blocks byte for byte and the rest is requantized to 8-bit by
# TinyTitanRepack --input-gguf. There is no width to choose and no Python
# converter; what a person picks is the file. docs/studies/gguf-import.md has the
# format details.

start_cmd=""
models_dir=""

# <org>/<name> from a pasted address: a model page, a /tree/ or /blob/ view, or
# a /resolve/ download link.
hf_repo() {
  local r="$1"
  r="${r#https://}"; r="${r#http://}"; r="${r#huggingface.co/}"; r="${r%%\?*}"
  printf '%s' "$r" | awk -F/ '{ if (NF >= 2) print $1 "/" $2; else print $0 }'
}
# The file inside a link to one .gguf file (/blob/<rev>/<path> or
# /resolve/<rev>/<path>), else nothing.
hf_link_file() {
  local r="${1%%\?*}"
  case "$r" in
    */blob/*/*.gguf|*/resolve/*/*.gguf)
      r="${r#*/blob/}"; r="${r#*/resolve/}"; printf '%s' "${r#*/}" ;;
  esac
}
looks_like_gguf() {
  local r
  r="$(printf '%s' "${1%/}" | tr '[:upper:]' '[:lower:]')"
  r="${r%%\?*}"; r="${r%%/tree/*}"
  [[ "$r" == *-gguf || "$r" == *.gguf ]]
}
# The token goes to curl through a file descriptor: on its command line, every
# process on this Mac could read it for as long as a download takes.
hf_auth() {
  [[ -z "${HF_TOKEN:-}" ]] || printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN"
}
hf_api() {
  curl -sfL --connect-timeout 15 -H "User-Agent: stowaway-add-model" -K <(hf_auth) "$@"
}
# A resumable download: curl's progress bar for a person, quiet for an app.
# For an app (--progress json) the bar is a `download` event every two
# seconds with the bytes on disk, and a last one when the file is complete.
hf_download() {  # <url> <destination> [<expected bytes> <part> <parts>]
  if (( ! JSON )); then
    curl -fL -C - --retry 5 --retry-delay 5 -# -H "User-Agent: stowaway-add-model" \
      -K <(hf_auth) -o "$2" "$1"
    return
  fi
  local fields
  fields="$(jstr file "$(basename "$2")")$(jraw total_bytes "${3:-0}")$(jraw part "${4:-1}")$(jraw parts "${5:-1}")"
  curl -fL -C - --retry 5 --retry-delay 5 -sS -H "User-Agent: stowaway-add-model" \
    -K <(hf_auth) -o "$2" "$1" &
  local pid=$! status
  while kill -0 "$pid" 2>/dev/null; do
    emit download "$fields$(jraw done_bytes "$(file_bytes "$2")")"
    sleep 2
  done
  wait "$pid"
  status=$?
  (( status == 0 )) && emit download "$fields$(jraw done_bytes "$(file_bytes "$2")")"
  return $status
}
file_bytes() { stat -f %z "$1" 2>/dev/null || echo 0; }
file_sha256() {
  "$CHECK_PY" -c '
import hashlib, sys
digest = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for block in iter(lambda: f.read(1 << 23), b""):
        digest.update(block)
print(digest.hexdigest())
' "$1"
}
gb1() { awk -v b="$1" 'BEGIN { printf "%.1f", b / 1e9 }'; }

# One line per installable file in a repository listing (JSON on stdin), the
# smallest first: first file, total bytes, part count, quant label, why it
# cannot be read ("-" when it can), and "path=bytes=sha256;..." for every part
# ("-" for a file the Hub gives no SHA-256 for). A
# split set (-00001-of-00003) is one line, named by its first part. Files
# that ride beside the model are left out: vision projectors (mmproj-), MTP
# heads (mtp-), speculative drafts (Unsloth's dspark- and dflash-) and
# importance matrices.
#
# The names come from whoever made the repository, and the shell splits these
# rows on tabs, ";" and "=" and does arithmetic on the numbers, which evaluates
# `$(...)`. So a path is offered only when every folder and the file are plain
# names; the rest are counted on stderr.
GGUF_LIST_PY='
import json, re, sys
rows = {}
skipped = 0
plain = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._+-]*(?:/[A-Za-z0-9_][A-Za-z0-9._+-]*)*")
for f in json.load(sys.stdin):
    p = f.get("path", "")
    if f.get("type") != "file" or not p.lower().endswith(".gguf"):
        continue
    if not plain.fullmatch(p):
        skipped += 1
        continue
    low = p.lower()
    base = low.split("/")[-1]
    if (base.startswith(("mmproj", "mtp-", "dspark", "dflash", "draft-")) or "imatrix" in base
            or "/dspark" in "/" + low):
        continue
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", p, re.I)
    key = m.group(1) if m else p[:-5]
    size = max(0, int(f.get("size") or (f.get("lfs") or {}).get("size") or 0))
    row = rows.setdefault(key, {"first": None, "size": 0, "parts": []})
    row["size"] += size
    sha = str((f.get("lfs") or {}).get("oid") or "").lower()
    row["parts"].append("%s=%d=%s" % (p, size, sha if re.match(r"[0-9a-f]{64}$", sha) else "-"))
    if m is None or m.group(2) == "00001":
        row["first"] = p
if skipped:
    print("skipped %d file%s whose name is not plain letters, digits and . _ + -"
          % (skipped, "" if skipped == 1 else "s"), file=sys.stderr)
quant = re.compile(r"((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|NVFP4|TQ\d_\d))$", re.I)
for key, row in sorted(rows.items(), key=lambda kv: kv[1]["size"]):
    if not row["first"]:
        continue
    stem = key.split("/")[-1]
    m = quant.search(stem)
    label = m.group(1) if m else stem
    q = label.upper().replace("UD-", "")
    why = "-"
    if q.startswith("TQ"):
        why = "ternary experts (TQ)"
    elif q.startswith("MXFP4"):
        why = "MXFP4 experts"
    elif q in ("BF16", "F16", "F32"):
        why = "16-bit experts"
    print("\t".join([row["first"], str(row["size"]), str(len(row["parts"])), label, why,
                     ";".join(sorted(row["parts"]))]))
'

gguf_repo_has_files() {  # <org>/<name>
  [[ "$1" == */* ]] || return 1
  local listing
  listing="$(hf_api --max-time 30 "$HF_BASE/api/models/$1/tree/main?recursive=true" 2>/dev/null)" || return 1
  [[ -n "$(printf '%s' "$listing" | "$CHECK_PY" -c "$GGUF_LIST_PY" 2>/dev/null)" ]]
}

# The install name a file suggests: its name in lowercase, without the part
# number, and without the organisation bartowski's files lead with
# (Qwen_Qwen3.6-35B-A3B-Q3_K_M). Unsloth's names have underscores only in the
# quant (Inkling-2-Mini-UD-Q4_K_XL), which stays.
gguf_default_name() {
  local stem lead
  stem="$(basename "$1")"; stem="${stem%.gguf}"; stem="${stem%-00001-of-*}"
  stem="$(printf '%s' "$stem" | tr '[:upper:]' '[:lower:]')"
  lead="${stem%%_*}"
  [[ "$lead" != "$stem" && "$lead" != *-* ]] && stem="${stem#*_}"
  printf '%s' "$stem"
}

# Read one file's header with tools/gguf_check.py (a range request of a few MB).
# Sets GH_ARCH, GH_BASE, GH_EXPERTS and GH_REASON; returns the checker's status:
# 0 installable, 1 not installable, 2 header unreadable.
gguf_header() {
  local out line status
  out="$("$CHECK_PY" "$GGUF_CHECK_SCRIPT" "$1" 2>&1)"
  status=$?
  GH_ARCH="" GH_BASE="" GH_EXPERTS="" GH_REASON=""
  while IFS= read -r line; do
    case "$line" in
      architecture=*)  GH_ARCH="${line#*=}" ;;
      base_model=*)    GH_BASE="${line#*=}" ;;
      # F32 there is an NVFP4 matrix's separate scale, not an expert format.
      expert_types=*)  GH_EXPERTS="$(printf '%s' "${line#*=}" | tr ',' '\n' | grep -vx F32 | paste -sd, -)" ;;
      reason=*)        GH_REASON="${line#*=}" ;;
    esac
  done <<<"$out"
  [[ $status -eq 0 || -n "$GH_REASON" ]] || GH_REASON="$(printf '%s' "$out" | tail -1)"
  return $status
}
# The GGUF architectures the importer maps (tools/gguf_check.py SUPPORTED_ARCHS).
gguf_arch_supported() {
  case "$1" in qwen35moe|inkling2_loop|gemma4|qwen4exp) return 0 ;; *) return 1 ;; esac
}
gguf_arch_label() {
  case "$1" in
    qwen35moe)     echo "Qwen 3.5/3.6 35B-A3B family (qwen35moe)" ;;
    inkling2_loop) echo "Inkling 2 Mini (inkling2_loop)" ;;
    gemma4)        echo "Gemma 4 26B-A4B (gemma4)" ;;
    qwen4exp)      echo "Qwen4 35B-A3B (qwen4exp)" ;;
    *)             echo "$1" ;;
  esac
}
gguf_header_failed() {  # <status> <file>: stops with the right code
  if [[ "$1" -eq 2 ]]; then
    case "$GH_REASON" in
      *"HTTP Error 4"*) fail ADD-ACCESS "could not read $2: $GH_REASON" \
                          "check the name; a gated or private repository needs HF_TOKEN set" ;;
      *) fail ADD-NETWORK "could not read the header of $2: $GH_REASON" \
           "check the internet connection, then try again" ;;
    esac
  fi
  case "$GH_ARCH" in
    qwen35moe|inkling2_loop|gemma4|qwen4exp)
      fail ADD-GGUF-FILE "$2 cannot be installed: $GH_REASON" \
        "choose another file from the same repository (tools/add_model.sh <repo> --check-only lists them)" ;;
    *)
      fail ADD-UNSUPPORTED "$GH_REASON" \
        "a GGUF installs for the Qwen 3.5/3.6 35B-A3B family (Ornith included), Inkling 2 Mini, Gemma 4 26B-A4B and Qwen4 35B-A3B" ;;
  esac
}

# The id the server gives an install (it adds the width from the manifest),
# from its own catalog; empty when the server is not installed.
served_id_for() {  # <models dir> <install dir>
  local server="$BIN_DIR/TinyTitanServer" json
  [[ -x "$server" ]] || return 0
  json="$("$server" --catalog --models-dir "$1" 2>/dev/null)" || return 0
  printf '%s' "$json" | "$CHECK_PY" -c '
import json, sys
d = json.load(sys.stdin)
for m in (d if isinstance(d, list) else d.get("models", [])):
    if str(m.get("path", "")).rstrip("/") == sys.argv[1].rstrip("/"):
        print(m.get("id", "")); break' "$2" 2>/dev/null
}

# Delete this run's staging folder (and the staging root if that leaves it
# empty), recording what was freed in the model history.
staging_deleted() {
  local kb
  kb="$(du -sk "$staging" 2>/dev/null | awk '{ print $1 }')"
  rm -rf "$staging"
  rmdir "$staging_root" 2>/dev/null || true
  if [[ -e "$staging" ]]; then
    mlog_event staging failed "path=$staging" "reason=some files could not be removed"
  else
    mlog_event staging deleted "path=$staging" \
      "size_gb=#$(awk -v k="${kb:-0}" 'BEGIN { printf "%.1f", k / 1048576 }')"
  fi
}

# The last word of a GGUF install: where it is, the name it is served under
# (from the server's catalog, which adds the width) and how to start it.
gguf_finish() {  # <name> <install dir>
  local name="$1" dest="$2" served bits=null start_line
  served="$(served_id_for "$models_dir" "$dest")"
  [[ -n "$served" ]] || served="$name"
  [[ "$served" =~ _([0-9]+)-Bit$ ]] && bits="${BASH_REMATCH[1]}"
  start_line="$(start_line_for "$served")"
  if (( JSON )); then
    emit done "$(jstr name "$name")$(jraw installs "[{\"bits\":$bits$(jstr path "$dest")$(jstr serve_as "$served")}]")$(jstr start "$start_line")"
    exit 0
  fi
  echo
  bold "Done: $name"
  say "  $dest   (served as $served)"
  echo
  say "Start it:"
  say "  $start_line"
  if [[ -z "$start_cmd" && "$models_dir" != "$DEFAULT_MODELS" ]]; then
    say "(the launcher reads one models folder; put that export in ~/.zshrc to make it stick)"
  fi
  say "First check: ask it to complete \"The capital of France is\" and expect Paris."
  exit 0
}

# Compare a finished part with the SHA-256 the Hub lists for it. A part that
# differs is deleted: its size is right, so a rerun would otherwise take it for
# a finished download.
gguf_checksum() {  # <file> <sha256 or ->
  local actual
  if [[ "$2" == - ]]; then
    say "Hugging Face lists no checksum for $(basename "$1"); only its size was checked."
    return 0
  fi
  say "Checking $(basename "$1") ..."
  actual="$(file_sha256 "$1")" || fail ADD-CHECKSUM "could not read $1 to check it" \
    "check the drive is connected, then run the same command again"
  [[ "$actual" == "$2" ]] && return 0
  printf 'checksum %s: expected %s, got %s\n' "$(basename "$1")" "$2" "$actual" >> "$LOG"
  rm -f "$1" "$1.sha256"
  fail ADD-CHECKSUM "$(basename "$1") did not match its checksum on Hugging Face and was deleted" \
    "run the same command again; that file is downloaded from the start"
}

gguf_route() {
  local repo listing rows status f b p q w spec i n pick probe base name dest tok_dir
  local link_file commit
  link_file="$(hf_link_file "$SOURCE_ARG")"
  [[ -n "$link_file" && -z "$OPT_GGUF_FILE" ]] && OPT_GGUF_FILE="$link_file"
  repo="$(hf_repo "$SOURCE_ARG")"
  [[ "$repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || fail ADD-BAD-URL \
    "expected <org>/<name> or a huggingface.co address, got $SOURCE_ARG" \
    "paste the GGUF repository's address, https://huggingface.co/<org>/<name>-GGUF"
  [[ -z "$OPT_BITS" ]] || say "A GGUF keeps the quantization it was made with; --bits does not apply and is ignored."
  if (( ASSUME_YES && ! CHECK_ONLY )); then
    [[ -n "$OPT_GGUF_FILE" ]] || fail ADD-USAGE "--yes with a GGUF repository needs --gguf-file <file>" \
      "tools/add_model.sh $repo --check-only lists the files"
    [[ -n "$OPT_TO" ]] || fail ADD-USAGE "--yes needs --to (a location such as internal, or a full path)" \
      "tools/add_model.sh --list-locations shows the choices"
  fi

  # --- 1. the files
  say "Listing the GGUF files in $repo ..."
  # Everything is then read at the commit `main` is on now. Parts fetched from a
  # moving `main` could come from two uploads.
  listing="$(hf_api --max-time 60 "$HF_BASE/api/models/$repo")"
  status=$?
  if (( status == 0 )); then
    commit="$(printf '%s' "$listing" | "$CHECK_PY" -c 'import json, sys; print(json.load(sys.stdin).get("sha") or "")' 2>/dev/null)"
    [[ "$commit" =~ ^[0-9a-f]{40}$ ]] || fail ADD-CHECK-FAILED "Hugging Face gave no commit for $repo" \
      "run the same command again; if it keeps failing, report it with the repository name"
    listing="$(hf_api --max-time 60 "$HF_BASE/api/models/$repo/tree/$commit?recursive=true")"
    status=$?
  fi
  if (( status == 22 )); then
    fail ADD-ACCESS "Hugging Face has no repository $repo that this Mac can read" \
      "check the spelling; if the page opens in a browser, the repository is gated or private (set HF_TOKEN)"
  elif (( status != 0 )); then
    fail ADD-NETWORK "could not reach Hugging Face to list $repo (curl exit $status)" \
      "check the internet connection, then try again"
  fi
  rows="$(printf '%s' "$listing" | "$CHECK_PY" -c "$GGUF_LIST_PY")" \
    || fail ADD-CHECK-FAILED "could not read Hugging Face's file list for $repo" \
      "run the same command again; if it keeps failing, report it with the repository name"
  [[ -n "$rows" ]] || fail ADD-GGUF-FILE "$repo has no GGUF model files (a vision projector alone is not a model)" \
    "open the repository page and pick the one that holds the model's .gguf files"
  g_file=() g_bytes=() g_parts=() g_quant=() g_why=() g_spec=()
  while IFS=$'\t' read -r f b p q w spec; do
    [[ "$b" =~ ^[0-9]+$ && "$p" =~ ^[0-9]+$ ]] || fail ADD-CHECK-FAILED \
      "Hugging Face's file list for $repo has a size that is not a number" \
      "run the same command again; if it keeps failing, report it with the repository name"
    g_file+=("$f"); g_bytes+=("$b"); g_parts+=("$p"); g_quant+=("$q"); g_why+=("$w"); g_spec+=("$spec")
  done <<<"$rows"
  n=${#g_file[@]}

  # The file asked for, if any; else the smallest readable one stands in for
  # the repository when checking what model it is.
  pick=-1 probe=-1
  if [[ -n "$OPT_GGUF_FILE" ]]; then
    for (( i = 0; i < n; i++ )); do
      f="${g_file[$i]}"
      if [[ "$f" == "$OPT_GGUF_FILE" || "$f" == */"$OPT_GGUF_FILE" || "$(basename "$f")" == "$(basename "$OPT_GGUF_FILE")" ]]; then
        pick=$i
      fi
    done
    (( pick >= 0 )) || fail ADD-GGUF-FILE "$OPT_GGUF_FILE is not one of the GGUF files in $repo" \
      "tools/add_model.sh $repo --check-only lists them (a split set is named by its -00001-of- part)"
    [[ "${g_why[$pick]}" == - ]] || fail ADD-GGUF-FILE \
      "$(basename "${g_file[$pick]}") cannot be installed: ${g_why[$pick]} are not supported" \
      "choose a Q2-Q8 file from the same repository"
    probe=$pick
    say "Reading the header of $(basename "${g_file[$probe]}") (a few MB, not the weights) ..."
    gguf_header "$HF_BASE/$repo/resolve/$commit/${g_file[$probe]}"
    status=$?
  else
    # The smallest readable file stands in for the repository. A file of
    # another architecture (a sidecar the name did not give away) is skipped
    # for the next one, up to three.
    local tried=0
    for (( i = 0; i < n && tried < 3; i++ )); do
      [[ "${g_why[$i]}" == - ]] || continue
      probe=$i tried=$((tried + 1))
      say "Reading the header of $(basename "${g_file[$i]}") (a few MB, not the weights) ..."
      gguf_header "$HF_BASE/$repo/resolve/$commit/${g_file[$i]}"
      status=$?
      (( status == 1 )) && ! gguf_arch_supported "$GH_ARCH" || break
      g_why[$i]="a $GH_ARCH model, not one Stowaway serves"
    done
    (( probe >= 0 )) || fail ADD-GGUF-FILE "none of the files in $repo is in a format Stowaway reads (${g_why[0]})" \
      "look for another upload of the same model with Q2-Q8 files"
  fi
  if (( status != 0 )); then
    # The stand-in's experts are only that file's; another file may still do.
    if (( status == 1 && pick < 0 )) && gguf_arch_supported "$GH_ARCH"; then
      :
    else
      gguf_header_failed "$status" "$(basename "${g_file[$probe]}")"
    fi
  fi
  local arch="$GH_ARCH" experts="$GH_EXPERTS"
  (( status == 0 )) || experts=""

  base="$OPT_GGUF_BASE"
  [[ -z "$base" && -n "$GH_BASE" ]] && base="$(hf_repo "$GH_BASE")"
  if [[ -z "$base" ]]; then
    base="$(hf_api --max-time 30 "$HF_BASE/api/models/$repo" 2>/dev/null | "$CHECK_PY" -c '
import json, sys
card = json.load(sys.stdin).get("cardData") or {}
b = card.get("base_model")
print((b[0] if isinstance(b, list) and b else b) or "")' 2>/dev/null)"
  fi
  # Last, the same name without -GGUF (ornith-ai/Ornith-1.5-35B-A3B-GGUF ->
  # ornith-ai/Ornith-1.5-35B-A3B), when that repository has a config.json.
  local base_note=""
  if [[ -z "$base" ]]; then
    local guess="${repo%-[Gg][Gg][Uu][Ff]}"
    if [[ "$guess" != "$repo" ]] \
       && hf_api --max-time 30 -o /dev/null -I "$HF_BASE/$guess/resolve/main/config.json" 2>/dev/null; then
      base="$guess" base_note=" (by its name: the GGUF does not say; --gguf-base overrides)"
    fi
  fi

  # Is any of these already installed? Same name on any connected location.
  find_disks
  g_installed=()
  for (( i = 0; i < n; i++ )); do
    local where="" d
    for (( d = 0; d < ${#disk_models[@]}; d++ )); do
      [[ -f "${disk_models[$d]}/$(gguf_default_name "${g_file[$i]}")/verified-install.json" ]] \
        && where="${where:+$where, }${disk_labels[$d]}"
    done
    g_installed+=("${where:--}")
  done

  if (( JSON )); then
    local files="" sup
    for (( i = 0; i < n; i++ )); do
      sup=true; [[ "${g_why[$i]}" == - ]] || sup=false
      files="$files${files:+,}{\"file\":$(json_str "${g_file[$i]}"),\"quant\":$(json_str "${g_quant[$i]}"),\"size_gb\":$(gb1 "${g_bytes[$i]}"),\"parts\":${g_parts[$i]},\"supported\":$sup,\"reason\":$(json_str "${g_why[$i]/#-/}"),\"installed\":$(json_str "${g_installed[$i]/#-/}"),\"name\":$(json_str "$(gguf_default_name "${g_file[$i]}")"),\"need_gb\":$(( (g_bytes[i] + 999999999) / 1000000000 * 3 + 2 ))}"
    done
    # A run that named a file (--gguf-file) also reports that file's experts,
    # read from its header.
    local checked="" checked_experts=""
    (( pick >= 0 )) && { checked="${g_file[$pick]}"; checked_experts="$experts"; }
    emit check "$(jstr verdict ready)$(jstr route gguf)$(jstr repo "$repo")$(jstr revision "$commit")$(jstr architecture "$arch")$(jstr base "$base")$(jstr base_note "${base_note# }")$(jstr checked_file "$checked")$(jstr experts "$checked_experts")$(jraw files "[$files]")"
  else
    echo
    bold "GGUF repository: $repo"
    say "  model      $(gguf_arch_label "$arch")"
    say "  tokenizer  ${base:-not named in the file or the model card}$base_note"
  fi

  if (( pick < 0 )) || (( CHECK_ONLY )); then
    if (( ! JSON )); then
      echo
      say "A GGUF keeps the quantization it was made with: a bigger file is closer to"
      say "the original, a smaller one streams faster from the SSD."
      echo
      printf '  %3s  %-18s %9s  %11s  %s\n' "#" "quant" "size" "disk needed" ""
      for (( i = 0; i < n; i++ )); do
        local note="" need_i=$(( (g_bytes[i] + 999999999) / 1000000000 * 3 + 2 ))
        (( g_parts[i] > 1 )) && note="${g_parts[$i]} parts"
        [[ "${g_installed[$i]}" == - ]] || note="${note:+$note; }installed on ${g_installed[$i]}"
        if [[ "${g_why[$i]}" == - ]]; then
          printf '  %3d  %-18s %6s GB  %8d GB  %s\n' "$((i + 1))" "${g_quant[$i]}" \
            "$(gb1 "${g_bytes[$i]}")" "$need_i" "$note"
        else
          printf '  %3d  %-18s %6s GB  %11s  not supported: %s\n' "$((i + 1))" "${g_quant[$i]}" \
            "$(gb1 "${g_bytes[$i]}")" "" "${g_why[$i]}"
        fi
      done
    fi
    if (( CHECK_ONLY )); then
      (( pick >= 0 && ! JSON )) && { echo; say "Checked $(basename "${g_file[$pick]}"): experts in ${experts//,/, }."; }
      exit 0
    fi
    echo
    local reply
    while :; do
      printf 'Which file? [1-%d]: ' "$n"
      read -r reply || fail ADD-USAGE "no file chosen" "run it again and answer with a number from the list"
      if [[ "$reply" =~ ^[0-9]+$ ]] && (( reply >= 1 && reply <= n )); then
        if [[ "${g_why[$((reply - 1))]}" == - ]]; then pick=$((reply - 1)); break; fi
        say "That one has ${g_why[$((reply - 1))]}, which Stowaway does not read; pick another."
      else
        say "Answer with one of the numbers listed."
      fi
    done
  fi
  local file="${g_file[$pick]}" bytes="${g_bytes[$pick]}" parts="${g_parts[$pick]}"
  if (( pick != probe )) || [[ -z "$experts" ]]; then
    say "Reading the header of $(basename "$file") ..."
    gguf_header "$HF_BASE/$repo/resolve/$commit/$file" || gguf_header_failed "$?" "$(basename "$file")"
    experts="$GH_EXPERTS"
  fi
  (( JSON )) || say "  experts    ${experts//,/, }"

  # --- 2. the original model, which supplies the tokenizer and chat template
  if [[ -z "$base" ]]; then
    (( ASSUME_YES )) && fail ADD-GGUF-BASE "neither the GGUF nor its model card names the model it was made from" \
      "pass --gguf-base <org>/<name>, the original model's repository (it supplies the tokenizer)"
    echo
    say "The GGUF does not say which model it was made from; the tokenizer and chat"
    say "template come from that model's repository."
    printf 'Original model (<org>/<name>): '
    read -r base || base=""
    base="$(hf_repo "$base")"
  fi
  # It can come from the file's own header, so it is held to a repository's form
  # before it goes into a URL.
  [[ "$base" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || fail ADD-GGUF-BASE "no original model given" \
    "pass --gguf-base <org>/<name>, the repository the GGUF was made from"
  # One commit for the checks and the downloads, and in the model history.
  local base_rev
  base_rev="$(hf_api --max-time 30 "$HF_BASE/api/models/$base" 2>/dev/null | "$CHECK_PY" -c '
import json, re, sys
sha = json.load(sys.stdin).get("sha") or ""
print(sha if re.fullmatch("[0-9a-f]{40}", sha) else "")' 2>/dev/null || true)"
  base_rev="${base_rev:-main}"
  # Where the tokenizer files are: the top level, or tokenizer-compat/ when the
  # top level holds another tokenizer (Qwen4 ships tiktoken there and the
  # Hugging Face set, chat template included, under tokenizer-compat/).
  tok_dir=""
  if ! hf_api --max-time 30 -o /dev/null -I "$HF_BASE/$base/resolve/$base_rev/tokenizer.json" 2>/dev/null \
     && hf_api --max-time 30 -o /dev/null -I "$HF_BASE/$base/resolve/$base_rev/tokenizer-compat/tokenizer.json" 2>/dev/null; then
    tok_dir="tokenizer-compat/"
  fi
  local needed
  for needed in config.json "${tok_dir}tokenizer.json" "${tok_dir}tokenizer_config.json"; do
    hf_api --max-time 30 -o /dev/null -I "$HF_BASE/$base/resolve/$base_rev/$needed" \
      || fail ADD-GGUF-BASE "$base has no $needed that this Mac can read" \
        "pass --gguf-base with the original (non-GGUF) model's repository; a gated one needs HF_TOKEN"
  done

  # --- 3. the name
  name="${OPT_NAME:-$(gguf_default_name "$file")}"
  if [[ -z "$OPT_NAME" ]] && (( ! ASSUME_YES )); then
    echo
    say "Keep the original model's name at the front: it picks that model's tuning."
    printf 'Name for this install [%s]: ' "$name"
    read -r reply || reply=""
    [[ -n "$reply" ]] && name="$reply"
  fi
  [[ "$name" =~ ^[a-z0-9][a-z0-9._-]*$ ]] || fail ADD-BAD-NAME "\"$name\" is not a usable name" \
    "use lowercase letters, digits, dots, dashes and underscores, starting with a letter or digit"
  model_id="$name"

  # --- 4. the disk: the download, the repacker's staged copy and the install
  # all exist at once near the end
  need=$(( (bytes + 999999999) / 1000000000 * 3 + 2 ))
  choose_disk
  dest="$models_dir/$name"
  staging_root="$(dirname "$models_dir")/add-model-staging"
  staging="$staging_root/$name"
  local already=0
  [[ -f "$dest/manifest.json" && -f "$dest/verified-install.json" ]] && already=1
  local need_build=0
  [[ -x "$REPACK" ]] || need_build=1
  if (( need_build )); then
    command -v swift >/dev/null || fail ADD-BUILD "TinyTitanRepack is not built and swift is not installed" \
      "install Apple's command-line tools (xcode-select --install), or run tools/install_optimized.sh"
  fi

  # --- 5. confirm
  local first_local="$staging/$(basename "$file")"
  if (( JSON )); then
    emit plan "$(jstr route gguf)$(jstr name "$name")$(jstr repo "$repo")$(jstr revision "$commit")$(jstr file "$file")$(jstr base "$base")$(jstr experts "$experts")$(jstr models_dir "$models_dir")$(jstr staging "$staging")$(jraw need_gb "$need")$(jraw free_gb "${gb:-null}")$(jraw download_gb "$(gb1 "$bytes")")$(jraw parts "$parts")$(jraw build_repack "$( (( need_build )) && echo true || echo false)")$(jraw already_installed "$( (( already )) && echo true || echo false)")"
  else
    echo
    bold "Ready to add $(basename "$file")"
    say "  from        $repo"
    say "  commit      $commit"
    say "  model       $(gguf_arch_label "$arch"), experts ${experts//,/, }"
    say "  tokenizer   $base"
    say "  name        $name"
    say "  models in   $models_dir"
    say "  staging in  $staging (deleted at the end if you choose)"
    say "  download    $(gb1 "$bytes") GB$( (( parts > 1 )) && echo " in $parts parts"); about $need GB needed at the peak, ${gb:-?} GB free"
    (( already )) && say "  note        $dest is already installed; only the download would be repeated"
    (( need_build )) && say "  first       build TinyTitanRepack (swift build -c release, a few minutes)"
    echo
  fi
  if (( DRY_RUN )); then
    local commands=("curl -fL -C - -o $first_local $HF_BASE/$repo/resolve/$commit/$file"
                    "$REPACK --input-gguf $first_local --config-dir $staging/config --model-id $name --output $dest")
    if (( JSON )); then
      emit dry_run "$(jraw commands "$(json_arr ${commands[@]+"${commands[@]}"})")"
    else
      say "Dry run: this is where it would start. Commands:"
      for c in ${commands[@]+"${commands[@]}"}; do say "  $c"; done
    fi
    exit 0
  fi
  if (( already )); then
    say "$dest is already installed."
    confirm "Download and install it again anyway?" n || gguf_finish "$name" "$dest"
  fi
  confirm "Start?" y || exit 1

  # --- 6. run
  mkdir -p "$staging/config" "$models_dir" || fail ADD-FOLDER "cannot create $staging or $models_dir" \
    "check the drive is connected and writable"
  printf '%s\n' "$$" > "$staging/.in-use"
  trap 'rm -f "$staging/.in-use"; mlog_exit_hook' EXIT
  LOG="$staging/add-model.log"
  say "Logging to $LOG"
  caffeinate -i -w $$ >/dev/null 2>&1 &
  mlog_begin add "route=gguf" "repo=$repo" "revision=$commit" "gguf_file=$file" "base=$base" "base_revision=$base_rev" "name=$name" \
    "to=$models_dir" ${disk_label:+"location=$disk_label"} "staging=$staging"

  if (( need_build )); then
    phase build start
    say "Building TinyTitanRepack ..."
    ( cd "$ROOT" && run_logged swift build -c release --product TinyTitanRepack ) \
      || fail ADD-BUILD "building TinyTitanRepack failed" \
        "run swift build -c release in $ROOT to see the compiler error"
    phase build done
  fi

  phase download start
  local cfg
  local from
  for cfg in config.json tokenizer.json tokenizer_config.json chat_template.jinja \
             generation_config.json special_tokens_map.json; do
    case "$cfg" in config.json|generation_config.json) from="$cfg" ;; *) from="$tok_dir$cfg" ;; esac
    if ! hf_api --max-time 120 -o "$staging/config/$cfg" "$HF_BASE/$base/resolve/$base_rev/$from"; then
      rm -f "$staging/config/$cfg"
      case "$cfg" in
        config.json|tokenizer.json|tokenizer_config.json)
          fail ADD-NETWORK "could not download $cfg from $base" "check the internet connection, then try again" ;;
      esac
    fi
  done
  local part_spec part_path part_bytes part_sha k=0 local_path
  local IFS_SAVE="$IFS"
  IFS=';'
  local part_list=(${g_spec[$pick]})
  IFS="$IFS_SAVE"
  for part_spec in ${part_list[@]+"${part_list[@]}"}; do
    k=$((k + 1))
    part_sha="${part_spec##*=}"; part_spec="${part_spec%=*}"
    part_path="${part_spec%=*}"
    part_bytes="${part_spec##*=}"
    [[ "$part_bytes" =~ ^[0-9]+$ ]] || fail ADD-CHECK-FAILED \
      "Hugging Face's file list for $repo has a size that is not a number" \
      "run the same command again; if it keeps failing, report it with the repository name"
    local_path="$staging/$(basename "$part_path")"
    # What an earlier run left is only worth resuming if it was a download of
    # this same file: the repository may have replaced it since. A partial from
    # before this note was kept has none, and the check below decides.
    if [[ -f "$local_path.sha256" && "$(cat "$local_path.sha256")" != "$part_sha" ]] \
       || [[ "$part_bytes" -gt 0 && "$(file_bytes "$local_path")" -gt "$part_bytes" ]]; then
      say "$(basename "$part_path") has changed on Hugging Face since the last run; starting it again."
      rm -f "$local_path"
    fi
    printf '%s\n' "$part_sha" > "$local_path.sha256"
    if [[ "$part_bytes" -gt 0 && "$(file_bytes "$local_path")" == "$part_bytes" ]]; then
      say "Already downloaded: $(basename "$part_path")"
      gguf_checksum "$local_path" "$part_sha"
      continue
    fi
    bold "Downloading $(basename "$part_path")$( (( parts > 1 )) && echo " ($k of $parts)") -- $(gb1 "$part_bytes") GB"
    printf 'download %s\n' "$part_path" >> "$LOG"
    hf_download "$HF_BASE/$repo/resolve/$commit/$part_path" "$local_path" "$part_bytes" "$k" "$parts" \
      || fail ADD-NETWORK "the download of $(basename "$part_path") stopped" \
        "run the same command again; the download resumes where it stopped"
    if [[ "$part_bytes" -gt 0 && "$(file_bytes "$local_path")" != "$part_bytes" ]]; then
      fail ADD-NETWORK "$(basename "$part_path") is $(file_bytes "$local_path") bytes, not $part_bytes" \
        "run the same command again; the download resumes where it stopped"
    fi
    gguf_checksum "$local_path" "$part_sha"
  done
  phase download done

  local overwrite=()
  if [[ -e "$dest" ]]; then
    (( already )) || say "$dest exists but is not a complete install."
    confirm "Replace it?" y || exit 1
    overwrite=(--overwrite)
  fi
  phase install start
  bold "Installing -> $dest"
  run_logged "$REPACK" --input-gguf "$first_local" --config-dir "$staging/config" --model-id "$name" \
      --output "$dest" ${overwrite[@]+"${overwrite[@]}"} \
    || fail ADD-INSTALL "TinyTitanRepack could not install $(basename "$file") into $dest" \
      "the log's last lines name the problem; the download is kept, so the same command again goes straight to the install"
  if [[ ! -f "$dest/verified-install.json" ]]; then
    say "Issuing the install receipt ..."
    run_logged "$REPACK" --verify-install --input-gturbo "$dest" \
      || fail ADD-VERIFY "the install at $dest did not verify" \
        "run TinyTitanRepack --verify-install --input-gturbo $dest to see which file is wrong"
  fi
  mlog_model_fields "$dest" "${disk_label:-}"
  mlog_event install ok ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} "source=$repo/$file" \
    ${overwrite[@]+"replaced=true"}
  phase install done

  # --- 7. clean up and say how to run it
  (( JSON )) || echo
  if (( KEEP_STAGING )); then
    say "Keeping the download in $staging."
    mlog_event staging kept "path=$staging"
  elif confirm "Delete the downloaded GGUF in $staging ($(gb1 "$bytes") GB)?" y; then
    phase cleanup start
    staging_deleted
    phase cleanup done
  else
    mlog_event staging kept "path=$staging"
  fi
  mlog_end ok "name=$name" "path=$dest"
  gguf_finish "$name" "$dest"
}

# The checkers are standard-library Python, so any python3 runs them --
# including the stock 3.9 that cannot run the converter itself.
CHECK_PY="$(command -v python3 || echo /usr/bin/python3)"

(( JSON )) || { echo; bold "Stowaway: add a model from Hugging Face"; echo; }

# --- 1. the model ------------------------------------------------------------

if [[ -z "$SOURCE_ARG" ]]; then
  (( ASSUME_YES || asks_nothing )) && fail ADD-USAGE "no model given" "pass the Hugging Face URL"
  say "Paste a model page (safetensors), a GGUF repository (<name>-GGUF) or a link"
  say "to one .gguf file."
  printf 'Model URL (or <org>/<name>): '
  read -r SOURCE_ARG || SOURCE_ARG=""
fi
[[ -n "$SOURCE_ARG" ]] || fail ADD-USAGE "no model given" "pass the Hugging Face URL"
looks_like_gguf "$SOURCE_ARG" && GGUF_ROUTE=1
(( GGUF_ROUTE )) && gguf_route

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

# No checkpoint the converter takes, but GGUF files in the same repository
# (an upload that ships only GGUFs): take those instead of stopping.
if [[ "$verdict" == blocked || "$verdict" == unsupported ]] \
   && gguf_repo_has_files "$(hf_repo "${repo:-$SOURCE_ARG}")"; then
  say "No checkpoint here that the converter takes, but the repository holds GGUF files;"
  say "installing from those instead."
  SOURCE_ARG="$(hf_repo "${repo:-$SOURCE_ARG}")"
  gguf_route
fi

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
      "only Qwen3.5-MoE checkpoints at the 35B-A3B size and Gemma 4 26B-A4B install this way; so does a GGUF repository of Qwen 3.5/3.6 35B-A3B, Inkling 2 Mini, Gemma 4 26B-A4B or Qwen4 35B-A3B (README, Models)" ;;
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
  (( ASSUME_YES )) && fail ADD-USAGE "--yes needs --bits (4, 8 or both)" "add --bits 4 for the usual build"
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

choose_disk
staging_root="$(dirname "$models_dir")/add-model-staging"
staging="$staging_root/$model_id"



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
    emit dry_run "$(jraw commands "$(json_arr ${commands[@]+${commands[@]+"${commands[@]}"}})")"
  else
    say "Dry run: this is where it would start. Commands:"
    for c in ${commands[@]+${commands[@]+"${commands[@]}"}}; do say "  $c"; done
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
trap 'rm -f "$staging/.in-use"; mlog_exit_hook' EXIT
LOG="$staging/add-model.log"
say "Logging to $LOG"
# Keep the Mac awake for the length of the run; the download is the long part
# and sleep would stall it.
caffeinate -i -w $$ >/dev/null 2>&1 &
# Python's output reaches the log (and an app) as it is printed, not in blocks.
export PYTHONUNBUFFERED=1
mlog_begin add "route=$model_type" "repo=$repo" ${revision:+"revision=$revision"} "name=$model_id" \
  "bits=${widths[*]+"${widths[*]}"}" "to=$models_dir" ${disk_label:+"location=$disk_label"} "staging=$staging"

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
    mlog_model_fields "$dest" "${disk_label:-}"
    mlog_event install skipped ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} "reason=already installed"
    installed=(4)
  else
    replaced=""
    if [[ -e "$dest" ]]; then
      say "$dest exists but is not a complete install."
      confirm "Replace it?" y || exit 1
      rm -rf "$dest"
      replaced="replaced=true"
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
    mlog_model_fields "$dest" "${disk_label:-}"
    mlog_event install ok ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} "source=$repo" "bits=#4" ${replaced:+"$replaced"}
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
      mlog_model_fields "$dest" "${disk_label:-}"
      mlog_event install skipped ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} "reason=already installed"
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
    mlog_model_fields "$dest" "${disk_label:-}"
    mlog_event install ok ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} "source=$repo" "bits=#$w" \
      ${overwrite[@]+"replaced=true"}
    phase install done "$w"
    installed+=("$w")
  done
fi

# --- 7. clean up and say how to run it ---------------------------------------

(( JSON )) || echo
if (( KEEP_STAGING )); then
  say "Keeping the staging copy in $staging."
  mlog_event staging kept "path=$staging"
elif confirm "Delete the staging copy in $staging to free its space?" y; then
  phase cleanup start
  # Only the folder this script made for this model.
  staging_deleted
  phase cleanup done
else
  mlog_event staging kept "path=$staging"
fi
mlog_end ok "name=$model_id" "installs=${installed[*]+"${installed[*]}"}"

if [[ "$model_type" == "gemma4" ]]; then
  if command -v gemma >/dev/null 2>&1 && [[ "$model_id" == "gemma-4" ]]; then
    start_line="gemma"
  else
    start_line="~/.tinytitan/bin/TinyTitanServer --model $models_dir/${model_id}_4Bit --port 8083"
  fi
else
  start_line="$(start_line_for "${model_id}_${installed[0]}-Bit")"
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
