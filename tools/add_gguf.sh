#!/usr/bin/env bash
# Install a model from a GGUF on Hugging Face (llama.cpp's format), keeping the
# GGUF's own quantization: the routed experts stay in its K-quant blocks, the
# rest is requantized to 8-bit. docs/gguf-import-plan.md has the details.
#
#   tools/add_gguf.sh https://huggingface.co/<org>/<name>-GGUF          # lists the files, asks
#   tools/add_gguf.sh <org>/<name>-GGUF --file <name>-Q3_K_M.gguf --to <location|/path> [--yes]
#       [--name <install-folder>] [--base <org>/<original-model>] [--keep-gguf] [--dry-run]
#
# What it can install: GGUFs of the qwen35moe architecture (Qwen 3.5/3.6
# 35B-A3B, Ornith 1.5) or inkling2_loop (Inkling 2 Mini) whose experts are
# K-quants, Q8_0, legacy Q4/Q5, Q2_0, IQ2-IQ4 or NVFP4 -- every Q2-Q8 file most
# uploaders publish, Unsloth's UD ones included.
# tools/gguf_check.py reads the chosen file's header with a range request and
# refuses anything else before the download starts.
#
# The tokenizer, chat template and config.json come from the original model's
# repository: --base, else the GGUF's own general.base_model, else the GGUF
# repository's model card. The GGUF, a staged copy and the install all exist at
# once near the end, so it needs about three times the file's size free.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${TINYTITAN_BIN_DIR:-$ROOT/.build/release}"
REPACK="$BIN_DIR/TinyTitanRepack"
PY=/usr/bin/python3
command -v python3 >/dev/null 2>&1 && PY="$(command -v python3)"

# shellcheck source=tools/lib/model_locations.sh
source "$ROOT/tools/lib/model_locations.sh"

SOURCE_ARG="" OPT_FILE="" OPT_TO="" OPT_NAME="" OPT_BASE=""
ASSUME_YES=0 KEEP_GGUF=0 DRY_RUN=0

say() { printf '%s\n' "$*"; }
fail() { printf 'error: %s\n' "$1" >&2; [[ -n "${2:-}" ]] && printf '  %s\n' "$2" >&2; exit 1; }
usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; }
confirm() {
  (( ASSUME_YES )) && return 0
  local answer
  read -r -p "$1 [y/N] " answer
  [[ "$answer" == y || "$answer" == Y || "$answer" == yes ]]
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --yes|-y) ASSUME_YES=1; shift ;;
    --keep-gguf) KEEP_GGUF=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --file|--to|--name|--base)
      [[ $# -ge 2 ]] || fail "$1 needs a value"
      case "$1" in
        --file) OPT_FILE="$2" ;;
        --to) OPT_TO="$2" ;;
        --name) OPT_NAME="$2" ;;
        --base) OPT_BASE="$2" ;;
      esac
      shift 2 ;;
    --help|-h) usage; exit 0 ;;
    -*) fail "unknown option: $1" "see tools/add_gguf.sh --help" ;;
    *) [[ -z "$SOURCE_ARG" ]] || fail "one repository at a time"; SOURCE_ARG="$1"; shift ;;
  esac
done
[[ -n "$SOURCE_ARG" ]] || { usage; exit 2; }
repo="${SOURCE_ARG#https://huggingface.co/}"
repo="${repo%%/tree/*}"
repo="${repo%/}"
[[ "$repo" == */* ]] || fail "expected <org>/<name> or a huggingface.co URL, got $SOURCE_ARG"

hf_api() { curl -sfL -H "User-Agent: stowaway-add-gguf" ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} "$@"; }

# --- 1. the files ------------------------------------------------------------
listing="$(hf_api "https://huggingface.co/api/models/$repo/tree/main?recursive=true")" \
  || fail "could not list $repo on Hugging Face" "check the name; set HF_TOKEN for a gated repository"
# One line per installable file: name, size in bytes, shard count. A split set
# (-00001-of-00003) is listed once, by its first shard, with the set's size.
files="$(printf '%s' "$listing" | "$PY" -c '
import json, re, sys
rows = {}
for f in json.load(sys.stdin):
    p = f.get("path", "")
    if f.get("type") != "file" or not p.endswith(".gguf"): continue
    base = p.split("/")[-1]
    if base.startswith("mmproj") or base.startswith("mtp-"): continue
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", p)
    key = m.group(1) if m else p
    first, size, count = rows.get(key, (None, 0, 0))
    if m is None or m.group(2) == "00001": first = p
    rows[key] = (first, size + f.get("size", 0), count + 1)
for key in sorted(rows):
    first, size, count = rows[key]
    if first: print("%s\t%d\t%d" % (first, size, count))
')"
[[ -n "$files" ]] || fail "$repo has no GGUF files (vision projectors are not models)"

if [[ -z "$OPT_FILE" ]]; then
  (( ASSUME_YES )) && fail "--yes needs --file" "pick one of the files listed without --yes"
  say "GGUF files in $repo:"
  i=0
  while IFS=$'\t' read -r name size count; do
    i=$((i + 1))
    printf '  %2d  %-60s %6.1f GB%s\n' "$i" "$name" "$(echo "$size / 1000000000" | bc -l)" \
      "$( (( count > 1 )) && echo " ($count parts)")"
  done <<< "$files"
  read -r -p "Which one? [1-$i] " pick
  [[ "$pick" =~ ^[0-9]+$ ]] && (( pick >= 1 && pick <= i )) || fail "no such choice"
  OPT_FILE="$(printf '%s\n' "$files" | sed -n "${pick}p" | cut -f1)"
fi
row="$(printf '%s\n' "$files" | awk -F'\t' -v f="$OPT_FILE" '$1 == f || $1 ~ ("/" f "$")')"
[[ -n "$row" ]] || fail "$OPT_FILE is not a GGUF in $repo"
file="$(printf '%s' "$row" | cut -f1)"
bytes="$(printf '%s' "$row" | cut -f2)"
parts="$(printf '%s' "$row" | cut -f3)"
gb=$(( (bytes + 999999999) / 1000000000 ))

# --- 2. can it be installed? -------------------------------------------------
check="$("$PY" "$ROOT/tools/gguf_check.py" "https://huggingface.co/$repo/resolve/main/$file")"
status=$?
printf '%s\n' "$check" | sed 's/^/  /'
(( status == 0 )) || fail "$(printf '%s\n' "$check" | sed -n 's/^reason=//p' | head -1)"

base="$OPT_BASE"
[[ -z "$base" ]] && base="$(printf '%s\n' "$check" | sed -n 's|^base_model=https://huggingface.co/||p')"
if [[ -z "$base" ]]; then
  base="$(hf_api "https://huggingface.co/api/models/$repo" | "$PY" -c '
import json, sys
card = (json.load(sys.stdin).get("cardData") or {})
b = card.get("base_model")
print((b[0] if isinstance(b, list) else b) or "")' 2>/dev/null)"
fi
[[ -n "$base" ]] || fail "the original model is not named anywhere" "pass --base <org>/<name> (the repository the GGUF was made from)"

# --- 3. where ----------------------------------------------------------------
tinytitan_load_locations "$ROOT"
if [[ -z "$OPT_TO" ]]; then
  (( ASSUME_YES )) && fail "--yes needs --to"
  say "Locations:"
  for (( i = 0; i < ${#LOC_LABELS[@]}; i++ )); do
    printf '  %-10s %s (%s GB free)\n' "${LOC_LABELS[$i]}" "${LOC_PATHS[$i]}" \
      "$(( $(tinytitan_free_kb "${LOC_PATHS[$i]}" "${LOC_LABELS[$i]}") / 1000000 ))"
  done
  read -r -p "Install to which location (or a full path)? " OPT_TO
fi
if idx="$(tinytitan_location_index "$OPT_TO")"; then
  models_dir="${LOC_PATHS[$idx]}"
else
  models_dir="$OPT_TO"
fi
[[ "$models_dir" == /* ]] || fail "$OPT_TO is neither a location nor a full path"
stem="$(basename "$file" .gguf)"
stem="${stem%-00001-of-*}"
id="$(printf '%s' "$stem" | tr '[:upper:]' '[:lower:]')"
id="${id#*_}"   # bartowski's "<Org>_<Model>-<quant>" names lead with the org
[[ -n "$OPT_NAME" ]] || OPT_NAME="$id"
dest="$models_dir/$OPT_NAME"
[[ ! -e "$dest" ]] || fail "$dest already exists" "pick another --name, or remove it with tools/model_manager.sh"
staging="$models_dir/add-model-staging/$OPT_NAME"
free_gb=$(( $(tinytitan_free_kb "$models_dir") / 1000000 ))
need_gb=$(( gb * 3 + 2 ))

say ""
say "  file      $file ($gb GB$( (( parts > 1 )) && echo ", $parts parts"))"
say "  tokenizer from $base"
say "  install   $dest (model id $id)"
say "  disk      needs about $need_gb GB at the peak, $free_gb GB free"
(( free_gb >= need_gb )) || fail "not enough free space on $models_dir"
(( DRY_RUN )) && { say "dry run: stopping before the download"; exit 0; }
confirm "Download and install?" || exit 1

# --- 4. download -------------------------------------------------------------
mkdir -p "$staging/config" || fail "cannot create $staging"
download() {  # url, destination: resumable
  curl -fL -C - --retry 5 --retry-delay 5 -H "User-Agent: stowaway-add-gguf" \
    ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} -o "$2" "$1"
}
for name in config.json tokenizer.json tokenizer_config.json chat_template.jinja \
            generation_config.json special_tokens_map.json; do
  if ! download "https://huggingface.co/$base/resolve/main/$name" "$staging/config/$name" 2>/dev/null; then
    rm -f "$staging/config/$name"
    case "$name" in
      config.json|tokenizer.json|tokenizer_config.json)
        fail "$base has no $name" "pass --base with the original model's repository" ;;
    esac
  fi
done
first_local=""
if (( parts > 1 )); then
  prefix="${file%-00001-of-*}"
  total="$(printf '%05d' "$parts")"
  for (( n = 1; n <= parts; n++ )); do
    part="$prefix-$(printf '%05d' "$n")-of-$total.gguf"
    say "downloading $(basename "$part") ($n of $parts)"
    download "https://huggingface.co/$repo/resolve/main/$part" "$staging/$(basename "$part")" \
      || fail "the download of $part failed" "run the same command again to resume"
  done
  first_local="$staging/$(basename "$file")"
else
  say "downloading $file"
  download "https://huggingface.co/$repo/resolve/main/$file" "$staging/$(basename "$file")" \
    || fail "the download failed" "run the same command again to resume"
  first_local="$staging/$(basename "$file")"
fi

# --- 5. install ----------------------------------------------------------------
if [[ ! -x "$REPACK" ]]; then
  say "Building TinyTitanRepack ..."
  ( cd "$ROOT" && swift build -c release --product TinyTitanRepack ) || fail "building TinyTitanRepack failed"
fi
"$REPACK" --input-gguf "$first_local" --config-dir "$staging/config" --model-id "$id" --output "$dest" \
  || fail "the install failed" "the download is kept in $staging; run the same command again"
if (( KEEP_GGUF )); then
  say "kept the GGUF in $staging"
else
  rm -rf "$staging"
  rmdir "$models_dir/add-model-staging" 2>/dev/null || true
fi
say "Installed $id at $dest"
