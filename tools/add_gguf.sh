#!/usr/bin/env bash
# Install a model from a GGUF on Hugging Face (llama.cpp's format), keeping the
# GGUF's own quantization. This is tools/add_model.sh's GGUF route under its
# first name; add_model.sh (`stowaway add-model`) takes GGUF repositories too.
#
#   tools/add_gguf.sh https://huggingface.co/<org>/<name>-GGUF          # lists the files, asks
#   tools/add_gguf.sh <org>/<name>-GGUF --file <name>-Q3_K_M.gguf --to <location|/path> [--yes]
#       [--name <install-folder>] [--base <org>/<original-model>] [--keep-gguf] [--dry-run]
#
# Every other add_model.sh flag passes through (--check-only, --progress json,
# --allow-low-space). docs/guides/add-model-errors.md explains each error code.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --file)      [[ $# -ge 2 ]] || { echo "error: --file needs a value" >&2; exit 2; }
                 args+=(--gguf-file "$2"); shift 2 ;;
    --base)      [[ $# -ge 2 ]] || { echo "error: --base needs a value" >&2; exit 2; }
                 args+=(--gguf-base "$2"); shift 2 ;;
    --keep-gguf) args+=(--keep-staging); shift ;;
    --help|-h)   sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)           args+=("$1"); shift ;;
  esac
done
exec "$ROOT/tools/add_model.sh" --gguf ${args[@]+"${args[@]}"}
