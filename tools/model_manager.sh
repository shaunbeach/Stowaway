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
#
# <model> is a number from the list or any unique part of the folder name
# (`katcoder`, `qwen3.6`, `ornith`). <location> is a label such as `internal` or
# `t7`; with only two locations it can be left out. Locations come from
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
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${TINYTITAN_BIN_DIR:-$ROOT/.build/release}"
REPACK="$BIN_DIR/TinyTitanRepack"
# A little room beyond the model itself, so a move never fills a disk to zero.
# (Overridable for the tests, whose models are kilobytes.)
MARGIN_KB="${TINYTITAN_MOVE_MARGIN_KB:-$(( 1024 * 1024 ))}"

# shellcheck source=tools/lib/model_locations.sh
source "$ROOT/tools/lib/model_locations.sh"

bold() { if [[ -t 1 ]]; then printf '\033[1m%s\033[0m\n' "$*"; else printf '%s\n' "$*"; fi; }
say()  { printf '%s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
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

usage() { sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; }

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
# What counts as a model process. Overridable only so the tests, which answer
# every question yes, can never stop a real server on the machine running them.
SERVER_PATTERN="${TINYTITAN_SERVER_PATTERN:-TinyTitanServer|TinyTitanCLI}"
ensure_no_server() {
  (( STOPPED )) && return 0
  local running
  running="$(pgrep -fl "$SERVER_PATTERN" 2>/dev/null || true)"
  if [[ -n "$running" ]]; then
    say "A TinyTitan process is running and may be reading these models:"
    printf '%s\n' "$running" | sed 's/^/  /'
    confirm "Stop it now?" y || die "nothing changed; stop the server first"
    pkill -f "$SERVER_PATTERN" 2>/dev/null
    local waited=0
    while pgrep -f "$SERVER_PATTERN" >/dev/null 2>&1 && (( waited < 20 )); do
      sleep 1; waited=$(( waited + 1 ))
    done
    pgrep -f "$SERVER_PATTERN" >/dev/null 2>&1 && die "the server did not stop"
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
    say "Serve it with: TINYTITAN_MODELS_DIR=\"${LOC_PATHS[$loc]}\" tinytitan"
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
  trap 'rm -f "$MOVE_MARKER"' EXIT
  MOVE_SRC="$src"
  COPY_TMP="$tmp"
  trap cancel INT TERM HUP

  bold "Moving $name: ${LOC_LABELS[$from]} -> ${LOC_LABELS[$d]} ($(gb "${M_KB[$j]}") GB)"
  if ! copy_with_progress "$src" "$tmp" "${M_KB[$j]}"; then
    rm -rf "$tmp"
    die "the copy failed; $name is untouched at $src"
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
  move_one "$first" "$dest_first"
  # In a subshell so its failure can be reported against the half-done swap
  # instead of exiting with only the second move's own message.
  ( move_one "$second" "$dest_second" ) \
    || die "${M_NAMES[$first]} moved, but ${M_NAMES[$second]} did not and is still on ${LOC_LABELS[$dest_first]}"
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
  rm -rf "${M_DIRS[$j]}"
  rm -f "$(dirname "${M_DIRS[$j]}")/${M_NAMES[$j]}.install.lock"
  say "Deleted ${M_NAMES[$j]}; $(gb "${M_KB[$j]}") GB freed on ${LOC_LABELS[${M_LOCS[$j]}]}."
}

cmd_verify() {
  [[ $# -eq 1 ]] || die "usage: verify <model>"
  select_model "$1"
  need_repack
  say "Re-checking every file of ${M_NAMES[$SEL]} (nothing is downloaded) ..."
  "$REPACK" --verify-install --input-gturbo "${M_DIRS[$SEL]}" || die "verification failed"
  say "Receipt re-issued for ${M_DIRS[$SEL]}."
}

cmd_clean() {
  if (( ${#LEFTOVERS[@]} == 0 )); then say "Nothing to clean."; return 0; fi
  local item
  bold "These are left from interrupted runs:"
  for item in ${LEFTOVERS[@]+"${LEFTOVERS[@]}"}; do say "  $item"; done
  confirm "Remove them?" y || exit 1
  ensure_no_server
  for item in ${LEFTOVERS[@]+"${LEFTOVERS[@]}"}; do rm -rf "$item"; done
  say "Removed ${#LEFTOVERS[@]} item(s)."
}

menu() {
  local choice ref ref2 label
  while :; do
    tinytitan_load_locations "$ROOT"; scan; list
    echo
    printf '[m]ove  [s]wap  [d]elete  [v]erify  [c]lean  [q]uit: '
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
  --help|-h|help) usage ;;
  *)           die "unknown command: $command (try --help)" ;;
esac
