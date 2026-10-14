#!/bin/bash
# Step 0: per-kernel GPU profile, OLD vs C1, same prompt, same 96-slot cache. A B A B with cool-downs.
set -u
S="<work>/speedup"
CLI="<repo>/.build/release/TinyTitanCLI"
run() {  # $1 label, $2 model
  TINYTITAN_KERNEL_STATS=1 TURBO_FIELDFARE_PHASES=1 TINYTITAN_RUNNER_STATS=1 "$CLI" --model "$2" \
    --messages-file $S/speed-messages.json --max-new 256 --temperature 0 --kv-bits 8 \
    --expert-cache-slots 96 > $S/profile-$1.out 2> $S/profile-$1.err
  echo "$1 exit $?"; tail -2 $S/profile-$1.err
}
OLD=$HOME/.tinytitan/models-bench/qwen3.6_35B_A3B_4Bit
C1=$HOME/.tinytitan/models/qwen3.6_35B_A3B_4Bit
sleep 75; run A1 $OLD; sleep 75; run B1 $C1; sleep 75; run A2 $OLD; sleep 75; run B2 $C1
echo "profile done"
