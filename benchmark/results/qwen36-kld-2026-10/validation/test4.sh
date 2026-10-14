#!/bin/bash
# Test 4: real-task quality, OLD vs C1. One model process at a time.
set -u
T="<work>/tests"
REPO="<repo>"
WD="<scratch>/he-work"
OLD=$HOME/.tinytitan/models-bench/qwen3.6_35B_A3B_4Bit
C1=$HOME/.tinytitan/models/qwen3.6_35B_A3B_4Bit

echo "== 4a quant_quality_ab (CLI)"
cd "$REPO" && /opt/anaconda3/bin/python3.13 benchmark/quant_quality_ab.py "$OLD" "$C1" > $T/test4a.log 2>&1
echo "4a exit $?"; tail -4 $T/test4a.log

serve_and_eval() {  # $1 arm label, $2 models dir, $3 ram
  echo "== server $1 ($3)"
  TINYTITAN_WARM_START=0 $HOME/.tinytitan/bin/TinyTitanServer --models-dir "$2" --model qwen3.6-35b-a3b_4-Bit \
    --reasoning off --port 8081 --prompt-cache-mode off --prompt-cache-disk off --kv-bits 8 \
    --max-context 262144 --rope-scaling none --ram-budget "$3" --max-concurrent-sequences 1 \
    --idle-unload-seconds 3600 > $T/test4-server-$1.log 2>&1 &
  local pid=$!
  for _ in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8081/v1/models >/dev/null && break; sleep 1; done
  cd $T && /opt/anaconda3/bin/python3.13 eval_tasks.py --arm "$1" --sets gsm8k,humaneval \
    --out $T/test4-$1 --workdir "$WD" --sandbox $T/sandbox.sb > $T/test4-eval-$1.log 2>&1
  echo "eval $1 exit $?"
  kill $pid; wait $pid 2>/dev/null
  sleep 75
}
serve_and_eval OLD "$HOME/.tinytitan/models-bench" 9G
serve_and_eval C1 "$HOME/.tinytitan/models" 10G
echo "== test 4 done"
