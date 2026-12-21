#!/usr/bin/env bash
# See, move, swap and delete installed models across drives.
#
#   tools/model_manager.sh                    # list, then a menu (in a terminal)
#   tools/model_manager.sh list
#   tools/model_manager.sh move <model> [<location>]
#   tools/model_manager.sh swap <model> <model>
#   tools/model_manager.sh delete <model>
#   tools/model_manager.sh verify <model>     # re-issue its receipt where it is
#   tools/model_manager.sh clean              # remove leftovers of interrupted runs
#   tools/model_manager.sh log [--last N] [--all]   # what the tools did, newest last
#   tools/model_manager.sh log note <text>    # record something done by hand
#   tools/model_manager.sh check              # find changes made outside the tools
#
# <model> is a number from the list or any unique part of the folder name
# (`katcoder`, `qwen3.6`, `ornith`). <location> is a label such as `internal` or
# `external`; with only two locations it can be left out. Locations come from
# TINYTITAN_MODEL_LOCATIONS -- see tools/lib/model_locations.sh.
#
# A move never risks the only copy: it copies into a hidden folder beside the
# destination (the server's catalog skips hidden folders), renames it into
# place, re-hashes every file and re-issues the receipt there -- a receipt is
# bound to its folder, and a moved model refuses to load until this is done --
# and only then deletes the original. Interrupted or failed, the original is
# untouched and the partial copy is what `clean` removes.
#
# Models in use cannot be moved safely, so a running TinyTitan server is named
# and stopped only if you say so.
#
# Every move, swap, delete, verify and clean is recorded in the model history
# (~/.tinytitan/model-log.jsonl, see tools/lib/model_log.sh), with each
# install's manifest hash. `check` compares the drives with that history and
# records what changed by hand (a folder deleted in Finder, a copy over an
# install); the first `check` records what is there as the starting point.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${TINYTITAN_BIN_DIR:-$ROOT/.build/release}"
REPACK="$BIN_DIR/TinyTitanRepack"
# A little room beyond the model itself, so a move never fills a disk to zero.
# (Overridable for the tests, whose models are kilobytes.)
MARGIN_KB="${TINYTITAN_MOVE_MARGIN_KB:-$(( 1024 * 1024 ))}"

# shellcheck source=tools/lib/model_locations.sh
source "$ROOT/tools/lib/model_locations.sh"
# shellcheck source=tools/lib/model_log.sh
source "$ROOT/tools/lib/model_log.sh"
mlog_setup "$ROOT" model_manager
trap mlog_exit_hook EXIT

bold() { if [[ -t 1 ]]; then printf '\033[1m%s\033[0m\n' "$*"; else printf '%s\n' "$*"; fi; }
say()  { printf '%s\n' "$*"; }
die()  { MLOG_REASON="$*"; printf 'error: %s\n' "$*" >&2; exit 1; }
gb()   { awk -v k="$1" 'BEGIN { printf "%.1f", k / 1048576 }'; }

confirm() {
  local prompt="$1" default="${2:-n}" reply hint="[y/N]"
  [[ "$default" == y ]] && hint="[Y/n]"
  if [[ "${TINYTITAN_ASSUME_YES:-0}" == 1 ]]; then return 0; fi
  printf '%s %s ' "$prompt" "$hint"
  read -r reply || reply=""
  reply="${reply:-$default}"
  case "$reply" in y|Y|yes|YES|Yes) return 0 ;; *) return 1 ;; esac
}

usage() { sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'; }

# --- inventory ---------------------------------------------------------------

M_NAMES=()
M_DIRS=()
M_LOCS=()
M_KB=()
M_STATE=()
LEFTOVERS=()

BUSY=()
MOVE_MARKER=""
# The copy in flight and what a cancel must remove. A background `cp` in a
# script ignores Ctrl+C by POSIX rule, so without this a cancelled move leaves
# the copy running on its own; cancel() stops it explicitly.
COPY_PID=""
COPY_TMP=""
MOVE_SRC=""

# Whether a marker file names a process that is still running. The markers are
# written by tools/add_model.sh (staging) and move_one (a copy in progress).
in_use() {
  local pid
  [[ -f "$1" ]] || return 1
  # Any process named in it: the script, and for a move the `cp` it started.
  while IFS= read -r pid; do
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && return 0
  done < "$1"
  return 1
}

cancel() {
  trap '' INT TERM HUP
  if [[ -n "$COPY_PID" ]] && kill -0 "$COPY_PID" 2>/dev/null; then
    kill -TERM "$COPY_PID" 2>/dev/null
    wait "$COPY_PID" 2>/dev/null
  fi
  [[ -n "$COPY_TMP" ]] && rm -rf "$COPY_TMP"
  [[ -n "$MOVE_MARKER" ]] && rm -f "$MOVE_MARKER"
  MLOG_STOP_RESULT=cancelled
  MLOG_REASON="cancelled; the model is untouched at $MOVE_SRC"
  echo
  say "Cancelled. Nothing was moved; the model is untouched at $MOVE_SRC"
  exit 130
}

# The folder a receipt was issued for. Swift's encoder may escape `/` as `\/`.
receipt_path() {
  grep -o '"modelDirectoryPath"[[:space:]]*:[[:space:]]*"[^"]*"' "$1" 2>/dev/null \
    | sed -e 's/.*:[[:space:]]*"//' -e 's/"$//' -e 's#\\/#/#g'
}

scan() {
  M_NAMES=(); M_DIRS=(); M_LOCS=(); M_KB=(); M_STATE=(); LEFTOVERS=(); BUSY=()
  local i dir name state kb lock
  for (( i = 0; i < ${#LOC_PATHS[@]}; i++ )); do
    tinytitan_location_online "${LOC_PATHS[$i]}" || continue
    [[ -d "${LOC_PATHS[$i]}" ]] || continue
    for dir in "${LOC_PATHS[$i]}"/*/; do
      [[ -d "$dir" ]] || continue
      dir="${dir%/}"
      name="$(basename "$dir")"
      if [[ ! -f "$dir/manifest.json" ]]; then
        state="incomplete (no manifest.json)"
      elif [[ ! -f "$dir/verified-install.json" ]]; then
        state="no receipt: run verify"
      elif [[ "$(receipt_path "$dir/verified-install.json")" == "$dir" ]]; then
        state="ready"
      else
        state="moved: run verify"
      fi
      kb="$(du -sk "$dir" 2>/dev/null | awk '{ print $1 }')"
      M_NAMES+=("$name"); M_DIRS+=("$dir"); M_LOCS+=("$i")
      M_KB+=("${kb:-0}"); M_STATE+=("$state")
    done
    # What interrupted runs leave behind: a move's hidden partial copy, and
    # lock files whose install is no longer beside them.
    for dir in "${LOC_PATHS[$i]}"/.*.moving; do
      [[ -e "$dir" ]] || continue
      if in_use "$dir.pid"; then
        BUSY+=("$dir")
      else
        LEFTOVERS+=("$dir")
      fi
    done
    for lock in "${LOC_PATHS[$i]}"/.*.moving.pid; do
      [[ -e "$lock" ]] || continue
      in_use "$lock" || LEFTOVERS+=("$lock")
    done
    for lock in "${LOC_PATHS[$i]}"/*.install.lock; do
      [[ -e "$lock" && ! -d "${lock%.install.lock}" ]] && LEFTOVERS+=("$lock")
    done
    # tools/add_model.sh stages beside the models folder, one folder per
    # model. A folder whose install is still running is not a leftover:
    # deleting it would pull the download out from under the converter.
    dir="$(dirname "${LOC_PATHS[$i]}")/add-model-staging"
    if [[ -d "$dir" ]]; then
      local stage
      for stage in "$dir"/*/; do
        [[ -d "$stage" ]] || continue
        stage="${stage%/}"
        if in_use "$stage/.in-use"; then
          BUSY+=("$stage")
        else
          LEFTOVERS+=("$stage")
        fi
      done
    fi
  done
}

list() {
  local i j free any shown
  for (( i = 0; i < ${#LOC_LABELS[@]}; i++ )); do
    echo
    if ! tinytitan_location_online "${LOC_PATHS[$i]}"; then
      bold "${LOC_LABELS[$i]}  ${LOC_PATHS[$i]}  (drive not connected)"
      continue
    fi
    free="$(tinytitan_free_kb "${LOC_PATHS[$i]}" "${LOC_LABELS[$i]}")"
    bold "${LOC_LABELS[$i]}  ${LOC_PATHS[$i]}  ($(gb "${free:-0}") GB free)"
    any=0
    for (( j = 0; j < ${#M_NAMES[@]}; j++ )); do
      [[ "${M_LOCS[$j]}" == "$i" ]] || continue
      any=1
      printf '  %2d) %-42s %7s GB  %s\n' "$((j + 1))" "${M_NAMES[$j]}" \
        "$(gb "${M_KB[$j]}")" "${M_STATE[$j]}"
    done
    (( any )) || say "      (no models)"
  done
  if (( ${#BUSY[@]} > 0 )); then
    echo
    bold "In progress (left alone by clean)"
    for shown in ${BUSY[@]+"${BUSY[@]}"}; do say "      $shown"; done
  fi
  if (( ${#LEFTOVERS[@]} > 0 )); then
    echo
    bold "Leftovers (remove with: clean)"
    for shown in ${LEFTOVERS[@]+"${LEFTOVERS[@]}"}; do
      say "      $shown ($(gb "$(du -sk "$shown" 2>/dev/null | awk '{ print $1 }')") GB)"
    done
  fi
}

# Resolve a model reference to its index in M_*, or die naming the choices.
SEL=-1
select_model() {
  local ref="$1" j norm_ref norm hits=()
  if [[ "$ref" =~ ^[0-9]+$ ]]; then
    (( ref >= 1 && ref <= ${#M_NAMES[@]} )) || die "no model number $ref"
    SEL=$(( ref - 1 ))
    return
  fi
  for (( j = 0; j < ${#M_NAMES[@]}; j++ )); do
    if [[ "${M_NAMES[$j]}" == "$ref" ]]; then SEL=$j; return; fi
  done
  # Loose match: case and punctuation ignored, so `katcoder` finds
  # `kat-coder-v2.5_35B_A3B_4Bit`.
  norm_ref="$(printf '%s' "$ref" | tr '[:upper:]' '[:lower:]' | tr -cd '[:alnum:]')"
  [[ -n "$norm_ref" ]] || die "no model matches '$ref'"
  for (( j = 0; j < ${#M_NAMES[@]}; j++ )); do
    norm="$(printf '%s' "${M_NAMES[$j]}" | tr '[:upper:]' '[:lower:]' | tr -cd '[:alnum:]')"
    [[ "$norm" == *"$norm_ref"* ]] && hits+=("$j")
  done
  case ${#hits[@]} in
    0) die "no model matches '$ref' (see: list)" ;;
    1) SEL="${hits[0]}" ;;
    *) printf 'error: %s matches more than one model:\n' "$ref" >&2
       for j in ${hits[@]+"${hits[@]}"}; do printf '  %s  (%s)\n' "${M_NAMES[$j]}" "${LOC_LABELS[${M_LOCS[$j]}]}" >&2; done
       exit 1 ;;
  esac
}

# The destination location's index: named, or the only other one.
DEST=-1
select_dest() {
  local label="${1:-}" from="$2" i
  if [[ -n "$label" ]]; then
    DEST="$(tinytitan_location_index "$label")" \
      || die "no location '$label' (locations: ${LOC_LABELS[*]+"${LOC_LABELS[*]}"})"
    return
  fi
  if (( ${#LOC_LABELS[@]} == 2 )); then
    DEST=$(( 1 - from ))
    return
  fi
  die "say where to: move <model> <location> (locations: ${LOC_LABELS[*]+"${LOC_LABELS[*]}"})"
}

# --- safety ------------------------------------------------------------------

STOPPED=0
# What counts as a model process: the program's own name, not its command line,
# which an editor or a `tail` on one of these files has too. Overridable only so the tests, which answer
# every question yes, can never stop a real server on the machine running them.
SERVER_PATTERN="${TINYTITAN_SERVER_PATTERN:-TinyTitanServer|TinyTitanCLI}"
ensure_no_server() {
  (( STOPPED )) && return 0
  local running
  running="$(pgrep -x "$SERVER_PATTERN" 2>/dev/null | tr '\n' ',' || true)"
  [[ -n "$running" ]] && running="$(ps -o pid=,command= -p "${running%,}" 2>/dev/null || true)"
  if [[ -n "$running" ]]; then
    say "A Stowaway process is running and may be reading these models:"
    printf '%s\n' "$running" | sed 's/^/  /'
    confirm "Stop it now?" y || die "nothing changed; stop the server first"
    pkill -x "$SERVER_PATTERN" 2>/dev/null
    local waited=0
    while pgrep -x "$SERVER_PATTERN" >/dev/null 2>&1 && (( waited < 20 )); do
      sleep 1; waited=$(( waited + 1 ))
    done
    pgrep -x "$SERVER_PATTERN" >/dev/null 2>&1 && die "the server did not stop"
  fi
  STOPPED=1
}

need_repack() {
  [[ -x "$REPACK" ]] || die "TinyTitanRepack not found at $REPACK (set TINYTITAN_BIN_DIR)"
}

start_hint() {
  local loc="$1" name="$2" cmd="${LOC_STARTS[$1]}"
  if [[ -n "$cmd" ]]; then
    say "$name starts with: $cmd  (the ${LOC_LABELS[$loc]} models)"
  else
    say "Serve it with: TINYTITAN_MODELS_DIR=\"${LOC_PATHS[$loc]}\" stowaway"
  fi
}

# --- actions -----------------------------------------------------------------

# Copy with a progress line: `cp` alone is silent for the minutes a 20 GB copy
# takes, which reads as a hang.
copy_with_progress() {
  local src="$1" dst="$2" total="$3" pid done_kb status
  cp -RLp "$src" "$dst" &
  pid=$!
  COPY_PID=$pid
  [[ -n "$MOVE_MARKER" ]] && printf '%s\n' "$pid" >> "$MOVE_MARKER"
  while kill -0 "$pid" 2>/dev/null; do
    sleep 1
    done_kb="$(du -sk "$dst" 2>/dev/null | awk '{ print $1 }')"
    if [[ -t 1 ]]; then
      printf '\r  copied %s of %s GB   ' "$(gb "${done_kb:-0}")" "$(gb "$total")"
    fi
  done
  wait "$pid"
  status=$?
  COPY_PID=""
  [[ -t 1 ]] && printf '\r  copied %s GB%*s\n' "$(gb "$total")" 20 ""
  return "$status"
}

move_one() {
  local j="$1" d="$2" src name from dest tmp free need lock
  src="${M_DIRS[$j]}"; name="${M_NAMES[$j]}"; from="${M_LOCS[$j]}"
  (( from != d )) || die "$name is already on ${LOC_LABELS[$d]}"
  tinytitan_location_online "${LOC_PATHS[$d]}" || die "${LOC_LABELS[$d]} is not connected"
  dest="${LOC_PATHS[$d]}/$name"
  tmp="${LOC_PATHS[$d]}/.$name.moving"
  [[ ! -e "$dest" ]] || die "$dest already exists; nothing was moved"
  need=$(( M_KB[j] + MARGIN_KB ))
  free="$(tinytitan_free_kb "${LOC_PATHS[$d]}" "${LOC_LABELS[$d]}")"
  (( ${free:-0} >= need )) \
    || die "${LOC_LABELS[$d]} has $(gb "${free:-0}") GB free; $name needs $(gb "$need") GB"
  need_repack
  ensure_no_server
  mkdir -p "${LOC_PATHS[$d]}" || die "cannot create ${LOC_PATHS[$d]}"
  if [[ -e "$tmp" ]]; then
    in_use "$tmp.pid" && die "another move of $name is in progress"
    say "Removing an interrupted earlier copy at $tmp"
    rm -rf "$tmp"
  fi
  # Marks the copy as in progress for `clean` in another window.
  MOVE_MARKER="$tmp.pid"
  printf '%s\n' "$$" > "$MOVE_MARKER"
  trap 'move_status=$?; rm -f "$MOVE_MARKER"; ( exit "$move_status" ); mlog_exit_hook' EXIT
  mlog_model_fields "$src" "${LOC_LABELS[$from]}"
  mlog_begin move ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} "from=${LOC_LABELS[$from]}" "to=${LOC_LABELS[$d]}" "to_path=$dest"
  MOVE_SRC="$src"
  COPY_TMP="$tmp"
  trap cancel INT TERM HUP

  bold "Moving $name: ${LOC_LABELS[$from]} -> ${LOC_LABELS[$d]} ($(gb "${M_KB[$j]}") GB)"
  if ! copy_with_progress "$src" "$tmp" "${M_KB[$j]}"; then
    rm -rf "$tmp"
    die "the copy failed; $name is untouched at $src"
  fi
  # Checked again: the copy took minutes, and `mv` onto a folder that has
  # appeared since would put this one inside it.
  if [[ -e "$dest" ]]; then
    rm -rf "$tmp"
    die "$dest appeared during the copy; $name is untouched at $src"
  fi
  mv "$tmp" "$dest" || die "could not rename the copy into place; $name is untouched at $src"
  # Until it verifies, the renamed copy is still only a copy: a cancel removes it.
  COPY_TMP="$dest"
  say "Re-checking every file and re-issuing the receipt at the new place ..."
  if ! "$REPACK" --verify-install --input-gturbo "$dest"; then
    rm -rf "$dest"
    die "the copy did not verify and was removed; $name is untouched at $src"
  fi
  # Verified: from here the new copy is the model, and a cancel must not
  # remove it while the original is being deleted.
  COPY_TMP=""
  trap '' INT TERM HUP
  rm -f "$tmp.pid"
  rm -rf "$src"
  lock="$(dirname "$src")/$name.install.lock"
  rm -f "$lock"
  trap - INT TERM HUP
  mlog_model_fields "$dest" "${LOC_LABELS[$d]}"
  mlog_end ok ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} "from=${LOC_LABELS[$from]}" "to=${LOC_LABELS[$d]}" "from_path=$src"
  say "Moved. $name is on ${LOC_LABELS[$d]}: $dest"
}

cmd_move() {
  [[ $# -ge 1 ]] || die "usage: move <model> [<location>]"
  select_model "$1"
  local j=$SEL
  select_dest "${2:-}" "${M_LOCS[$j]}"
  move_one "$j" "$DEST"
  start_hint "$DEST" "${M_NAMES[$j]}"
}

cmd_swap() {
  [[ $# -eq 2 ]] || die "usage: swap <model> <model>"
  select_model "$1"; local a=$SEL
  select_model "$2"; local b=$SEL
  local la="${M_LOCS[$a]}" lb="${M_LOCS[$b]}" fa fb ka kb first second
  (( la != lb )) || die "both are on ${LOC_LABELS[$la]}; nothing to swap"
  fa="$(tinytitan_free_kb "${LOC_PATHS[$la]}" "${LOC_LABELS[$la]}")"
  fb="$(tinytitan_free_kb "${LOC_PATHS[$lb]}" "${LOC_LABELS[$lb]}")"
  ka=$(( M_KB[a] + MARGIN_KB )); kb=$(( M_KB[b] + MARGIN_KB ))
  # Whichever order fits. A first needs room for A on B's side, and then B
  # needs room on A's side once A's space is released -- and the reverse.
  if (( fb >= ka && fa + M_KB[a] >= kb )); then
    first=$a; second=$b
  elif (( fa >= kb && fb + M_KB[b] >= ka )); then
    first=$b; second=$a
  else
    die "not enough room to swap in either order: ${LOC_LABELS[$la]} has $(gb "$fa") GB free, ${LOC_LABELS[$lb]} has $(gb "$fb") GB"
  fi
  bold "Swapping ${M_NAMES[$a]} (${LOC_LABELS[$la]}) and ${M_NAMES[$b]} (${LOC_LABELS[$lb]})"
  say "${M_NAMES[$first]} moves first, to make room."
  confirm "Go ahead?" y || exit 1
  local dest_first="${M_LOCS[$second]}" dest_second="${M_LOCS[$first]}"
  mlog_begin swap "a=${M_NAMES[$a]}" "b=${M_NAMES[$b]}" \
    "a_from=${LOC_LABELS[$la]}" "b_from=${LOC_LABELS[$lb]}"
  trap mlog_exit_hook EXIT
  move_one "$first" "$dest_first"
  # In a subshell so its failure can be reported against the half-done swap
  # instead of exiting with only the second move's own message. The subshell
  # closes only its own move in the history; the swap is closed here.
  ( MLOG_KEEP="$MLOG_OP"; move_one "$second" "$dest_second" ) \
    || die "${M_NAMES[$first]} moved, but ${M_NAMES[$second]} did not and is still on ${LOC_LABELS[$dest_first]}"
  mlog_end ok "a=${M_NAMES[$a]}" "b=${M_NAMES[$b]}"
  echo
  start_hint "$dest_first" "${M_NAMES[$first]}"
  start_hint "$dest_second" "${M_NAMES[$second]}"
}

cmd_delete() {
  [[ $# -eq 1 ]] || die "usage: delete <model>"
  select_model "$1"
  local j=$SEL reply
  bold "Delete ${M_NAMES[$j]} from ${LOC_LABELS[${M_LOCS[$j]}]} ($(gb "${M_KB[$j]}") GB)?"
  say "  ${M_DIRS[$j]}"
  say "This is the only copy. Getting it back means installing it again"
  say "(a download of 20 GB, or ~70 GB for a converted model)."
  if [[ "${TINYTITAN_ASSUME_YES:-0}" != 1 ]]; then
    printf 'Type the folder name to confirm: '
    read -r reply || reply=""
    [[ "$reply" == "${M_NAMES[$j]}" ]] || die "not deleted"
  fi
  ensure_no_server
  mlog_model_fields "${M_DIRS[$j]}" "${LOC_LABELS[${M_LOCS[$j]}]}"
  local fields=(${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"})
  rm -rf "${M_DIRS[$j]}"
  if [[ -e "${M_DIRS[$j]}" ]]; then
    mlog_event delete failed ${fields[@]+"${fields[@]}"} "reason=some files could not be removed"
    die "some files of ${M_NAMES[$j]} could not be removed: ${M_DIRS[$j]}"
  fi
  mlog_event delete ok ${fields[@]+"${fields[@]}"}
  rm -f "$(dirname "${M_DIRS[$j]}")/${M_NAMES[$j]}.install.lock"
  say "Deleted ${M_NAMES[$j]}; $(gb "${M_KB[$j]}") GB freed on ${LOC_LABELS[${M_LOCS[$j]}]}."
}

cmd_verify() {
  [[ $# -eq 1 ]] || die "usage: verify <model>"
  select_model "$1"
  need_repack
  say "Re-checking every file of ${M_NAMES[$SEL]} (nothing is downloaded) ..."
  if ! "$REPACK" --verify-install --input-gturbo "${M_DIRS[$SEL]}"; then
    mlog_model_fields "${M_DIRS[$SEL]}" "${LOC_LABELS[${M_LOCS[$SEL]}]}"
    mlog_event verify failed ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"}
    die "verification failed"
  fi
  mlog_model_fields "${M_DIRS[$SEL]}" "${LOC_LABELS[${M_LOCS[$SEL]}]}"
  mlog_event verify ok ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"}
  say "Receipt re-issued for ${M_DIRS[$SEL]}."
}

cmd_clean() {
  if (( ${#LEFTOVERS[@]} == 0 )); then say "Nothing to clean."; return 0; fi
  local item
  bold "These are left from interrupted runs:"
  for item in ${LEFTOVERS[@]+"${LEFTOVERS[@]}"}; do say "  $item"; done
  confirm "Remove them?" y || exit 1
  ensure_no_server
  local kb
  for item in ${LEFTOVERS[@]+"${LEFTOVERS[@]}"}; do
    kb="$(du -sk "$item" 2>/dev/null | awk '{ print $1 }')"
    rm -rf "$item"
    if [[ -e "$item" ]]; then
      mlog_event clean failed "path=$item" "size_gb=#$(gb "${kb:-0}")"
    else
      mlog_event clean ok "path=$item" "size_gb=#$(gb "${kb:-0}")"
    fi
  done
  say "Removed ${#LEFTOVERS[@]} item(s)."
}

# The history reader (tools/model_log.py) needs only the standard library, so
# any python3 will do.
log_py() {
  local py
  py="$(command -v python3 2>/dev/null)" || die "reading the model history needs python3"
  "$py" "$ROOT/tools/model_log.py" "$@"
}

cmd_log() {
  if [[ "${1:-}" == note ]]; then
    shift
    [[ $# -gt 0 ]] || die "usage: log note <text>"
    mlog_event note ok "text=$*"
    say "Noted in $MODEL_LOG"
    return 0
  fi
  log_py show "$MODEL_LOG" "$@"
}

# The location label of a folder, from the location it sits in.
location_of() {
  local path="$1" i lower
  lower="$(printf '%s' "$path" | tr '[:upper:]' '[:lower:]')"
  for (( i = 0; i < ${#LOC_PATHS[@]}; i++ )); do
    if [[ "$lower" == "$(printf '%s' "${LOC_PATHS[$i]}" | tr '[:upper:]' '[:lower:]')/"* ]]; then
      printf '%s' "${LOC_LABELS[$i]}"
      return 0
    fi
  done
}

cmd_check() {
  local i j roots=() offline=() inventory="" kind path detail found=0 label
  for (( i = 0; i < ${#LOC_PATHS[@]}; i++ )); do
    if tinytitan_location_online "${LOC_PATHS[$i]}"; then
      roots+=("${LOC_PATHS[$i]}")
    else
      offline+=("${LOC_LABELS[$i]}")
    fi
  done
  for (( j = 0; j < ${#M_DIRS[@]}; j++ )); do
    [[ -f "${M_DIRS[$j]}/manifest.json" ]] || continue
    inventory="$inventory${M_DIRS[$j]}"$'\t'"$(shasum -a 256 "${M_DIRS[$j]}/manifest.json" | awk '{ print $1 }')"$'\n'
  done
  local report
  report="$(printf '%s' "$inventory" | log_py diff "$MODEL_LOG" ${roots[@]+"${roots[@]}"})" \
    || die "could not read the model history $MODEL_LOG"
  while IFS=$'\t' read -r kind path detail; do
    [[ -n "$kind" ]] || continue
    found=$(( found + 1 ))
    label="$(location_of "$path")"
    case "$kind" in
      missing)
        mlog_event check missing "model=$(basename "$path")" "path=$path" \
          ${label:+"location=$label"} ${detail:+"manifest_sha256=$detail"}
        say "  missing   $path  (in the history, not on the drive)" ;;
      changed)
        mlog_model_fields "$path" "$label"
        mlog_event check changed ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} "recorded_sha256=$detail"
        say "  changed   $path  (manifest is not the one recorded: ${detail:0:16}...)" ;;
      new)
        mlog_model_fields "$path" "$label"
        mlog_event check new ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"}
        say "  new       $path  (not added by the tools)" ;;
      baseline)
        mlog_model_fields "$path" "$label"
        mlog_event check baseline ${MLOG_FIELDS[@]+"${MLOG_FIELDS[@]}"} ;;
    esac
  done <<EOF_REPORT
$report
EOF_REPORT
  if [[ "$report" == baseline* ]]; then
    say "No history yet: recorded the $found install(s) on the connected drives as the starting point."
  elif (( found == 0 )); then
    say "The connected drives match the history."
  else
    say "Recorded $found change(s) made outside the tools in $MODEL_LOG."
  fi
  (( ${#offline[@]} == 0 )) || say "Not checked (not connected): ${offline[*]+"${offline[*]}"}"
}

menu() {
  local choice ref ref2 label
  while :; do
    tinytitan_load_locations "$ROOT"; scan; list
    echo
    printf '[m]ove  [s]wap  [d]elete  [v]erify  [c]lean  [l]og  chec[k]  [q]uit: '
    read -r choice || return 0
    case "$choice" in
      m|move)
        printf 'Which model (number or name)? '; read -r ref || return 0
        label=""
        if (( ${#LOC_LABELS[@]} > 2 )); then
          printf 'To which location (%s)? ' "${LOC_LABELS[*]+"${LOC_LABELS[*]}"}"; read -r label || return 0
        fi
        ( cmd_move "$ref" ${label:+"$label"} ) ;;
      s|swap)
        printf 'First model: '; read -r ref || return 0
        printf 'Second model: '; read -r ref2 || return 0
        ( cmd_swap "$ref" "$ref2" ) ;;
      d|delete)
        printf 'Which model? '; read -r ref || return 0
        ( cmd_delete "$ref" ) ;;
      v|verify)
        printf 'Which model? '; read -r ref || return 0
        ( cmd_verify "$ref" ) ;;
      c|clean) ( cmd_clean ) ;;
      l|log)   ( cmd_log --last 20 ) ;;
      k|check) ( cmd_check ) ;;
      q|quit|"") return 0 ;;
      *) say "not a choice: $choice" ;;
    esac
  done
}

tinytitan_load_locations "$ROOT"
(( ${#LOC_LABELS[@]} > 0 )) || die "no model locations (see tools/lib/model_locations.sh)"
command="${1:-}"
[[ $# -gt 0 ]] && shift
case "$command" in
  "")          if [[ -t 0 ]]; then menu; else scan; list; fi ;;
  list|ls)     scan; list ;;
  move|mv)     scan; cmd_move "$@" ;;
  swap)        scan; cmd_swap "$@" ;;
  delete|rm)   scan; cmd_delete "$@" ;;
  verify)      scan; cmd_verify "$@" ;;
  clean)       scan; cmd_clean ;;
  log|history) cmd_log "$@" ;;
  check)       scan; cmd_check ;;
  --help|-h|help) usage ;;
  *)           die "unknown command: $command (try --help)" ;;
esac
