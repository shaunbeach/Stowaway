#!/usr/bin/env bash
# The model history: what the model tools did to the installs, one JSON object
# per line, appended and never rewritten.
#
# Sourced, never executed, by tools/model_manager.sh and tools/add_model.sh.
# The file is TINYTITAN_MODEL_LOG, by default ~/.tinytitan/model-log.jsonl: on
# the boot disk, so it is there when an external drive is not. Read it with
# `tools/model_manager.sh log`.
#
# Every line has `time`, `action`, `result`, `via` (terminal, script, or what
# TINYTITAN_LOG_VIA names, e.g. StowawayAdd), `tool` and `commit` (which
# checkout's script wrote it). A line about an install adds `model` (folder
# name), `path`, `location`, `model_id`, `manifest_sha256` (what tells two
# installs with one model id apart) and `size_gb`.
#
# Long operations write a `started` line and a closing line with the same `op`
# id, so one cut off part way shows as a start with no end. Steps inside an
# operation (the two moves of a swap, the installs of an add) carry its id as
# `parent`.
#
# Writing the log never stops the work: a failed write warns once on stderr.

MODEL_LOG="${TINYTITAN_MODEL_LOG:-$HOME/.tinytitan/model-log.jsonl}"
MLOG_OP=""          # the open operation's id, shared by its start and end lines
MLOG_ACTION=""
MLOG_PARENT=""      # the enclosing operation while a step of it is open
MLOG_PARENT_ACTION=""
MLOG_REASON=""      # why it stopped, set by the scripts' die/fail
MLOG_STOP_RESULT="" # what an exit with the operation still open records
MLOG_WARNED=0
MLOG_TOOL=""
MLOG_COMMIT=""
MLOG_KEEP=""        # see mlog_exit_hook

# A JSON string literal (paths, names, messages: no other control characters).
mlog_json() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\t'/\\t}"
  s="${s//$'\r'/\\r}"
  s="${s//$'\n'/\\n}"
  s="${s//$'\033'/}"
  printf '"%s"' "$s"
}

# mlog_setup <root> <tool>: which checkout and script the lines come from.
mlog_setup() {
  MLOG_TOOL="$2"
  MLOG_COMMIT="$(git -C "$1" rev-parse --short HEAD 2>/dev/null || true)"
}

mlog_via() {
  if [[ -n "${TINYTITAN_LOG_VIA:-}" ]]; then printf '%s' "$TINYTITAN_LOG_VIA"
  elif [[ -t 0 ]]; then printf 'terminal'
  else printf 'script'; fi
}

# The fields of an install, as `key=value` words for mlog_event:
#   mlog_model_fields <dir> [<location label>]
# Read before a delete or move removes the folder.
MLOG_FIELDS=()
mlog_model_fields() {
  local dir="${1%/}" label="${2:-}" sha="" id="" kb
  MLOG_FIELDS=("model=$(basename "$dir")" "path=$dir")
  [[ -n "$label" ]] && MLOG_FIELDS+=("location=$label")
  if [[ -f "$dir/manifest.json" ]]; then
    sha="$(shasum -a 256 "$dir/manifest.json" 2>/dev/null | awk '{ print $1 }')"
    id="$(grep -o '"modelID"[[:space:]]*:[[:space:]]*"[^"]*"' "$dir/manifest.json" 2>/dev/null \
          | head -1 | sed -e 's/.*:[[:space:]]*"//' -e 's/"$//')"
  fi
  [[ -n "$id" ]] && MLOG_FIELDS+=("model_id=$id")
  [[ -n "$sha" ]] && MLOG_FIELDS+=("manifest_sha256=$sha")
  kb="$(du -sk "$dir" 2>/dev/null | awk '{ print $1 }')"
  [[ -n "$kb" ]] && MLOG_FIELDS+=("size_gb=#$(awk -v k="$kb" 'BEGIN { printf "%.1f", k / 1048576 }')")
}

mlog_write() {
  local line="$1" dir
  dir="$(dirname "$MODEL_LOG")"
  if { [[ -d "$dir" ]] || mkdir -p "$dir" 2>/dev/null; } \
      && printf '%s\n' "$line" >> "$MODEL_LOG" 2>/dev/null; then
    return 0
  fi
  if (( ! MLOG_WARNED )); then
    printf 'warning: could not write the model history %s\n' "$MODEL_LOG" >&2
    MLOG_WARNED=1
  fi
  return 0
}

# mlog_event <action> <result> [key=value ...]: one line. A value written
# `key=#1.5` is a number. Lines inside an open operation carry its id.
mlog_event() {
  local action="$1" result="$2" kv key value body
  shift 2
  body="\"time\":$(mlog_json "$(date '+%Y-%m-%dT%H:%M:%S%z')")"
  body="$body,\"action\":$(mlog_json "$action"),\"result\":$(mlog_json "$result")"
  [[ -n "$MLOG_OP" ]] && body="$body,\"op\":$(mlog_json "$MLOG_OP")"
  [[ -n "$MLOG_PARENT" ]] && body="$body,\"parent\":$(mlog_json "$MLOG_PARENT")"
  for kv in "$@"; do
    [[ "$kv" == *=* ]] || continue
    key="${kv%%=*}"; value="${kv#*=}"
    if [[ "$value" == \#* && "${value#\#}" =~ ^-?[0-9]+(\.[0-9]+)?$ ]]; then
      body="$body,$(mlog_json "$key"):${value#\#}"
    else
      body="$body,$(mlog_json "$key"):$(mlog_json "$value")"
    fi
  done
  body="$body,\"via\":$(mlog_json "$(mlog_via)")"
  [[ -n "$MLOG_TOOL" ]] && body="$body,\"tool\":$(mlog_json "$MLOG_TOOL")"
  [[ -n "$MLOG_COMMIT" ]] && body="$body,\"commit\":$(mlog_json "$MLOG_COMMIT")"
  mlog_write "{$body}"
}

# mlog_begin <action> [key=value ...]: open an operation (a `started` line).
# One level of nesting: a step opened inside an operation keeps it as parent.
mlog_begin() {
  local action="$1"
  shift
  if [[ -n "$MLOG_OP" ]]; then
    MLOG_PARENT="$MLOG_OP"
    MLOG_PARENT_ACTION="$MLOG_ACTION"
  fi
  MLOG_OP="$(date '+%Y%m%dT%H%M%S')-$$-$RANDOM"
  MLOG_ACTION="$action"
  MLOG_REASON=""
  MLOG_STOP_RESULT=""
  mlog_event "$action" started "$@"
}

# mlog_end <result> [key=value ...]: close the open operation.
mlog_end() {
  [[ -n "$MLOG_OP" ]] || return 0
  local result="$1"
  shift
  mlog_event "$MLOG_ACTION" "$result" "$@"
  MLOG_OP="$MLOG_PARENT"
  MLOG_ACTION="$MLOG_PARENT_ACTION"
  MLOG_PARENT=""
  MLOG_PARENT_ACTION=""
}

# For the scripts' EXIT traps: an operation still open when the script exits
# did not finish. Closes the step, then its enclosing operation -- except one
# named in MLOG_KEEP, which a subshell sets to leave its parent shell's
# operation for that shell to close.
mlog_exit_hook() {
  local status=$? result reason
  while [[ -n "$MLOG_OP" && "$MLOG_OP" != "${MLOG_KEEP:-}" ]]; do
    result="${MLOG_STOP_RESULT:-failed}"
    reason="${MLOG_REASON:-exit status $status}"
    mlog_end "$result" "reason=$reason"
  done
  return "$status"
}
