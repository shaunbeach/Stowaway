#!/bin/bash
# Import + sanity + score C3, then build + import + sanity + score C1. One GPU job at a time.
set -u
cd "$(dirname "$0")/../../.."   # repository root
D="${WORK:?set WORK to the study working folder (reference, snapshots, imatrix)}"
M="${EXT_MODELS:?set EXT_MODELS to a models folder, e.g. /Volumes/<external-drive>/tinytitan/models}"
REPACK=.build/release/TinyTitanRepack
CLI=.build/release/TinyTitanCLI

install_and_score() {  # $1 build dir, $2 model-id, $3 label
  local out="$M/$2_35B_A3B_4Bit"
  echo "== import $3"
  $REPACK --input-snapshot "$1" --model-id "$2" --output "$out" 2>&1 | tail -2 || return 1
  echo "== sanity $3"
  $CLI --model "$out" --prompt "The capital of France is" --max-new 24 --temperature 0 --quiet 2>&1 | tail -3
  echo
  echo "== score $3"
  $CLI --model "$out" --kv-bits 8 --kld-base $D/ref-q8-32.bin > $D/stowaway-$3-kv8.log 2>&1
  echo "score exit $?"
  tail -10 $D/stowaway-$3-kv8.log
}

install_and_score $D/build-C3-q8src-unsloth qwen3.6-calibC3 C3
echo "== build C1"
/opt/anaconda3/bin/python3.13 benchmark/calibrated_expert_quant.py build --source $D/bf16-src \
  --template $D/ud-src --imatrix $D/imatrix/imatrix_unsloth.gguf_file --mode calibrated \
  --out $D/build-C1-bf16-unsloth > $D/build-C1.log 2>&1
echo "build exit $?"
install_and_score $D/build-C1-bf16-unsloth qwen3.6-calibC1 C1
echo "== all done"
