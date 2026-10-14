#!/usr/bin/env bash
# Where this Mac keeps its models: named folders, usually one per drive.
#
# Sourced, never executed, by tools/model_manager.sh and tools/add_model.sh so
# both mean the same thing by "internal" or "external".
#
#   TINYTITAN_MODEL_LOCATIONS="internal=$HOME/.tinytitan/models|tinytitan;external=/Volumes/External/tinytitan/models|tinytitan-external"
#
# Entries are `;`-separated `<label>=<models folder>[|<start command>]`. The
# optional command is only what the tools print as "start it with"; a
# location's launcher is the person's own (each needs its own
# TINYTITAN_MODELS_DIR, since the server reads one folder).
#
# Unset, the locations are the launcher's own folder (TINYTITAN_MODELS_DIR, or
# this checkout's models/) as `internal`, plus every mounted volume that already
# has a TinyTitan/models or tinytitan/models folder, labelled by its lowercased
# volume name.

LOC_LABELS=()
LOC_PATHS=()
LOC_STARTS=()

tinytitan_load_locations() {
  local root="$1" spec entry label rest path start vol lower seen
  LOC_LABELS=()
  LOC_PATHS=()
  LOC_STARTS=()
  spec="${TINYTITAN_MODEL_LOCATIONS:-}"
  if [[ -z "$spec" ]]; then
    spec="internal=${TINYTITAN_MODELS_DIR:-$root/models}"
    for vol in /Volumes/*; do
      [[ -d "$vol" && ! -L "$vol" ]] || continue
      for sub in TinyTitan/models tinytitan/models; do
        if [[ -d "$vol/$sub" ]]; then
          lower="$(basename "$vol" | tr '[:upper:] ' '[:lower:]-')"
          spec="$spec;$lower=$vol/$sub"
          break
        fi
      done
    done
  fi
  local IFS=';'
  for entry in $spec; do
    [[ -n "$entry" && "$entry" == *=* ]] || continue
    label="${entry%%=*}"
    rest="${entry#*=}"
    path="${rest%%|*}"
    start=""
    [[ "$rest" == *"|"* ]] && start="${rest#*|}"
    path="${path/#\~/$HOME}"
    path="${path%/}"
    # One folder can be reached by two spellings on a case-insensitive disk;
    # listing it twice would offer to move a model onto itself.
    seen=0
    local i
    for (( i = 0; i < ${#LOC_PATHS[@]}; i++ )); do
      if [[ "$(printf '%s' "${LOC_PATHS[$i]}" | tr '[:upper:]' '[:lower:]')" \
            == "$(printf '%s' "$path" | tr '[:upper:]' '[:lower:]')" ]]; then
        seen=1
      fi
    done
    (( seen )) && continue
    LOC_LABELS+=("$label")
    LOC_PATHS+=("$path")
    LOC_STARTS+=("$start")
  done
}

# Index of a location by label, or nothing (and status 1).
tinytitan_location_index() {
  local want="$1" i
  for (( i = 0; i < ${#LOC_LABELS[@]}; i++ )); do
    if [[ "${LOC_LABELS[$i]}" == "$want" ]]; then
      echo "$i"
      return 0
    fi
  done
  return 1
}

# Whether a location's drive is present. A folder under /Volumes/<name> is
# only reachable while that volume is mounted; anything else is the boot disk.
tinytitan_location_online() {
  local path="$1" vol
  case "$path" in
    /Volumes/*)
      vol="/Volumes/$(printf '%s' "${path#/Volumes/}" | cut -d/ -f1)"
      [[ -d "$vol" ]] && mount | grep -q " on $vol "
      ;;
    *) return 0 ;;
  esac
}

# Free KB on the filesystem holding $1 (or its nearest existing parent).
# TINYTITAN_FREE_KB_OVERRIDE="<label>=<kb>;..." is the test seam; a person has
# no reason to set it.
tinytitan_free_kb() {
  local path="$1" label="${2:-}" pair
  if [[ -n "$label" && -n "${TINYTITAN_FREE_KB_OVERRIDE:-}" ]]; then
    local IFS=';'
    for pair in $TINYTITAN_FREE_KB_OVERRIDE; do
      if [[ "${pair%%=*}" == "$label" ]]; then
        echo "${pair#*=}"
        return 0
      fi
    done
  fi
  while [[ ! -e "$path" && "$path" != "/" ]]; do path="$(dirname "$path")"; done
  df -Pk "$path" 2>/dev/null | awk 'NR == 2 { print $4 }'
}
