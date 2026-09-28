#!/usr/bin/env bash
# Add a model from a Hugging Face URL: check it, pick a width and a disk, and
# let this script do the rest -- download, quantize, install, verify, clean up.
#
#   tools/add_model.sh                                   # asks for everything
#   tools/add_model.sh https://huggingface.co/<org>/<name>
#   tools/add_model.sh <org>/<name> --dry-run            # stop before downloading
#   tinytitan add-model [...]                            # the same, via the launcher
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

bold() { if [[ -t 1 ]]; then printf '\033[1m%s\033[0m\n' "$*"; else printf '%s\n' "$*"; fi; }
say()  { printf '%s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

usage() {
  sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
}

# y/n question with a default; returns 0 for yes.
confirm() {
  local prompt="$1" default="${2:-n}" reply hint="[y/N]"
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
free_gb() {
  local path="$1"
  while [[ ! -e "$path" && "$path" != "/" ]]; do path="$(dirname "$path")"; done
  df -Pk "$path" 2>/dev/null | awk 'NR == 2 { printf "%d", $4 / 1000000 }'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --help|-h) usage; exit 0 ;;
    -*)        die "unknown option: $1 (try --help)" ;;
    *)         [[ -z "$SOURCE_ARG" ]] || die "one model at a time"
               SOURCE_ARG="$1"; shift ;;
  esac
done

[[ -t 0 ]] || die "this is interactive; run it in a terminal"
command -v curl >/dev/null || die "curl is required"

echo
bold "TinyTitan: add a model from Hugging Face"
echo

# --- 1. the model ------------------------------------------------------------

if [[ -z "$SOURCE_ARG" ]]; then
  printf 'Model URL (or <org>/<name>): '
  read -r SOURCE_ARG || SOURCE_ARG=""
fi
[[ -n "$SOURCE_ARG" ]] || die "no model given"

# The checker is standard-library Python, so any python3 runs it -- including
# the stock 3.9 that cannot run the converter itself.
CHECK_PY="$(command -v python3 || echo /usr/bin/python3)"
say "Checking $SOURCE_ARG (metadata only, no weights) ..."
check_out="$("$CHECK_PY" "$ROOT/tools/model_check.py" "$SOURCE_ARG" --kv 2>&1)"

verdict="" repo="" revision="" model_id="" download_gb="" template=""
reasons=()
notes=()
while IFS= read -r line; do
  key="${line%%=*}"
  value="${line#*=}"
  case "$key" in
    verdict)     verdict="$value" ;;
    repo)        repo="$value" ;;
    revision)    revision="$value" ;;
    model_id)    model_id="$value" ;;
    download_gb) download_gb="$value" ;;
    template)    template="$value" ;;
    reason)      reasons+=("$value") ;;
    note)        notes+=("$value") ;;
  esac
done <<<"$check_out"

echo
case "$verdict" in
  ready)
    bold "Compatible: $repo"
    say "  commit   $revision"
    say "  download ~${download_gb} GB"
    for n in ${notes[@]+"${notes[@]}"}; do say "  note     $n"; done
    ;;
  blocked|unsupported)
    if [[ "$verdict" == blocked ]]; then
      bold "This repo cannot be installed as it stands:"
    else
      bold "TinyTitan does not run this model:"
    fi
    for r in ${reasons[@]+"${reasons[@]}"}; do say "  $r"; done
    exit 1
    ;;
  *)
    bold "The check did not complete:"
    for r in ${reasons[@]+"${reasons[@]}"}; do say "  $r"; done
    [[ ${#reasons[@]} -gt 0 ]] || say "$check_out"
    exit 1
    ;;
esac
if [[ "$template" == differs ]]; then
  echo
  say "The chat template differs from Qwen 3.6's. The model will run, but check"
  say "tool calls and thinking output before relying on them."
fi

# The name it is served under (`<id>_4-Bit`) and installed as (`<id>_4Bit`).
echo
printf 'Name for this model [%s]: ' "$model_id"
read -r reply || reply=""
if [[ -n "$reply" ]]; then
  if [[ ! "$reply" =~ ^[a-z0-9][a-z0-9.-]*$ ]]; then
    die "use lowercase letters, digits, dots and dashes"
  fi
  model_id="$reply"
fi

# --- 2. the width ------------------------------------------------------------

echo
say "Which build?"
say "  1) 4-bit   ~20 GB installed   smaller, faster to stream  (peak disk ~${NEED_4} GB)"
say "  2) 8-bit   ~37 GB installed   closest to the original    (peak disk ~${NEED_8} GB)"
say "  3) both    one download, two installs                    (peak disk ~${NEED_BOTH} GB)"
printf 'Choice [1-3] (Enter for 4-bit): '
read -r reply || reply=""
case "${reply:-1}" in
  1) widths=(4); need=$NEED_4 ;;
  2) widths=(8); need=$NEED_8 ;;
  3) widths=(4 8); need=$NEED_BOTH ;;
  *) die "not a choice: $reply" ;;
esac

# --- 3. the disk -------------------------------------------------------------

# Candidates: the named locations (tools/lib/model_locations.sh -- the same
# ones tools/model_manager.sh moves models between), then any other mounted
# volume, which would get a new TinyTitan/models folder. /Volumes/<boot disk>
# is a symlink to /, and offering it would list the same disk twice.
#
# Staging goes beside the models folder, never inside it, so a half-converted
# snapshot can never be mistaken for an install; model_manager.sh's `clean`
# knows the name.
disk_labels=()
disk_models=()
disk_starts=()
tinytitan_load_locations "$ROOT"
for (( i = 0; i < ${#LOC_LABELS[@]}; i++ )); do
  tinytitan_location_online "${LOC_PATHS[$i]}" || continue
  disk_labels+=("${LOC_LABELS[$i]}")
  disk_models+=("${LOC_PATHS[$i]}")
  disk_starts+=("${LOC_STARTS[$i]}")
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
done

echo
say "Where should it be stored? (needs ~${need} GB free while converting)"
# Enter takes the first disk with room, not merely the first disk: offering a
# default that fails the space check an hour into the download helps no one.
default_disk=0
for (( i = 0; i < ${#disk_labels[@]}; i++ )); do
  gb="$(free_gb "${disk_models[$i]}")"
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
[[ "$reply" =~ ^[0-9]+$ ]] && (( reply >= 1 && reply <= other )) || die "not a choice: $reply"
if (( reply == other )); then
  printf 'Folder for the models (a full path, e.g. /Volumes/Disk/models): '
  read -r models_dir || models_dir=""
  [[ -n "$models_dir" ]] || die "no folder given"
  models_dir="${models_dir/#\~/$HOME}"
  # A relative answer is almost always a menu number typed at the wrong
  # prompt, and it would quietly create a folder under the current directory.
  [[ "$models_dir" == /* ]] || die "give a full path starting with / or ~"
  models_dir="${models_dir%/}"
  parent="$models_dir"
  while [[ ! -e "$parent" ]]; do parent="$(dirname "$parent")"; done
  [[ -d "$parent" && -w "$parent" ]] || die "cannot write under $parent"
  if [[ ! -d "$models_dir" ]]; then
    confirm "$models_dir does not exist. Create it?" y || exit 1
  fi
  start_cmd=""
else
  models_dir="${disk_models[$((reply - 1))]}"
  start_cmd="${disk_starts[$((reply - 1))]}"
fi
staging_root="$(dirname "$models_dir")/add-model-staging"
staging="$staging_root/$model_id"

gb="$(free_gb "$models_dir")"
if [[ -n "$gb" ]] && (( gb < need )); then
  say "Only ${gb} GB free there; this needs about ${need} GB."
  confirm "Continue anyway?" n || exit 1
fi

# --- 4. the tools ------------------------------------------------------------

# The converter's Python: whatever tools/lib/python.sh finds, else this
# script's own virtualenv, else offer to make one. Nothing is installed without
# asking.
PY=""
if [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c "$TINYTITAN_PYTHON_DEPS" 2>/dev/null; then
  PY="$VENV/bin/python"
elif PY="$(tinytitan_resolve_python 2>/dev/null)"; then
  :
else
  PY=""
fi
need_venv=0
if [[ -z "$PY" ]]; then
  base_py=""
  for candidate in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
    c="$(command -v "$candidate" 2>/dev/null)" || continue
    "$c" -c 'import sys; assert sys.version_info >= (3, 10)' 2>/dev/null || continue
    base_py="$c"
    break
  done
  [[ -n "$base_py" ]] || die "the converter needs Python 3.10 or newer (e.g. brew install python), then run this again"
  need_venv=1
fi

need_build=0
[[ -x "$REPACK" ]] || need_build=1
if (( need_build )); then
  command -v swift >/dev/null || die "TinyTitanRepack is not built and swift is not installed"
fi

# --- 5. confirm --------------------------------------------------------------

snapshot_for() {
  if (( ${#widths[@]} == 1 )); then echo "$staging/affine-${widths[0]}bit"
  else echo "$staging/affine-$1bit"; fi
}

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
if (( DRY_RUN )); then
  say "Dry run: this is where it would start. Commands:"
  (( ${#widths[@]} == 1 )) && out_arg="$(snapshot_for "${widths[0]}")" || out_arg="$staging/affine"
  say "  ${PY:-<venv python>} tools/prepare_agentworld.py --repo $repo --revision $revision \\"
  say "      --bits ${widths[*]+"${widths[*]}"} --output $out_arg --work $staging/shards"
  for w in ${widths[@]+"${widths[@]}"}; do
    say "  $REPACK --input-snapshot $(snapshot_for "$w") \\"
    say "      --model-id $model_id --output $models_dir/${model_id}_${w}Bit"
  done
  exit 0
fi
confirm "Start?" y || exit 1

# --- 6. run ------------------------------------------------------------------

mkdir -p "$staging" "$models_dir" || die "cannot create $staging or $models_dir"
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

if (( need_venv )); then
  say "Creating the converter's Python environment ..."
  "$base_py" -m venv "$VENV" || die "could not create $VENV"
  "$VENV/bin/pip" install --quiet --disable-pip-version-check numpy safetensors ml_dtypes \
    || die "could not install the converter's packages into $VENV"
  PY="$VENV/bin/python"
fi
if (( need_build )); then
  say "Building TinyTitanRepack ..."
  ( cd "$ROOT" && swift build -c release --product TinyTitanRepack ) || die "build failed"
fi

snapshots_complete=1
for w in ${widths[@]+"${widths[@]}"}; do
  [[ -f "$(snapshot_for "$w")/model.safetensors.index.json" ]] || snapshots_complete=0
done
if (( snapshots_complete )); then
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
  bold "Downloading and converting (about ${download_gb} GB) ..."
  "$PY" "$ROOT/tools/prepare_agentworld.py" --repo "$repo" --revision "$revision" \
      --bits ${widths[@]+"${widths[@]}"} --output "$out_arg" --work "$staging/shards" 2>&1 | tee -a "$LOG"
  (( PIPESTATUS[0] == 0 )) || die "conversion failed; see $LOG. Run this again to resume the download."
fi

installed=()
for w in ${widths[@]+"${widths[@]}"}; do
  dest="$models_dir/${model_id}_${w}Bit"
  if [[ -f "$dest/manifest.json" && -f "$dest/verified-install.json" ]]; then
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
  bold "Installing ${w}-bit -> $dest"
  "$REPACK" --input-snapshot "$(snapshot_for "$w")" --model-id "$model_id" \
      --output "$dest" ${overwrite[@]+"${overwrite[@]}"} 2>&1 | tee -a "$LOG"
  (( PIPESTATUS[0] == 0 )) || die "install failed; see $LOG"
  if [[ ! -f "$dest/verified-install.json" ]]; then
    say "Issuing the install receipt ..."
    "$REPACK" --verify-install --input-gturbo "$dest" 2>&1 | tee -a "$LOG"
    (( PIPESTATUS[0] == 0 )) || die "verification failed; see $LOG"
  fi
  installed+=("$w")
done

# --- 7. clean up and say how to run it ---------------------------------------

echo
if confirm "Delete the staging copy in $staging to free its space?" y; then
  # Only the folder this script made for this model.
  rm -rf "$staging"
  rmdir "$staging_root" 2>/dev/null || true
fi

echo
bold "Done: $model_id"
for w in ${installed[@]+"${installed[@]}"}; do
  say "  ${w}-bit   $models_dir/${model_id}_${w}Bit   (served as ${model_id}_${w}-Bit)"
done
echo
say "Start it:"
if [[ -n "$start_cmd" ]]; then
  say "  $start_cmd --model ${model_id}_${installed[0]}-Bit"
elif [[ "$models_dir" == "$DEFAULT_MODELS" ]]; then
  say "  tinytitan --model ${model_id}_${installed[0]}-Bit"
else
  say "  TINYTITAN_MODELS_DIR=\"$models_dir\" tinytitan --model ${model_id}_${installed[0]}-Bit"
  say "(the launcher reads one models folder; put that export in ~/.zshrc to make it stick)"
fi
say "First check: ask it to complete \"The capital of France is\" and expect Paris."
