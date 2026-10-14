#!/bin/bash
# Step 4 A/B: same binary, C1, --ram 10. A = generic int8 kernels (TINYTITAN_INT8_GEMV=affine), B = vectorized + fused.
set -u
S="<work>/speedup"
BIN="<repo>/.build/release/TinyTitanServer"
PROMPT="<work>/tests/speed-prompt.txt"
OUT=$S/speed3-results.tsv
printf 'round\tarm\treq\tttft_s\tdecode_tok_s\tsha\tcb1\tio\thead\twait\tbody\thit\n' > $OUT
run() {  # $1 round $2 arm
  local log=$S/speed3-r$1-$2.log mode=""
  [ $2 = A ] && mode=affine
  TINYTITAN_INT8_GEMV=$mode TINYTITAN_RUNNER_STATS=1 TINYTITAN_WARM_START=0 "$BIN" --models-dir $HOME/.tinytitan/models \
    --model qwen3.6-35b-a3b_4-Bit --reasoning off --port 8081 --prompt-cache-mode off --prompt-cache-disk off \
    --kv-bits 8 --max-context 262144 --rope-scaling none --ram-budget 10G --max-concurrent-sequences 1 \
    --idle-unload-seconds 3600 > $log 2>&1 &
  local pid=$!
  for _ in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8081/v1/models >/dev/null && break; sleep 1; done
  for req in warm1 warm sampled; do
    local temp=0; [ $req = sampled ] && temp=0.6
    read -r ptok comp ttft dec rate tot sha <<< "$(python3 $S/speed_client.py $PROMPT $temp)"
    [ $req = warm1 ] || printf '%s\t%s\t%s\t%s\t%s\t%s\n' $1 $2 $req $ttft $rate $sha >> $OUT
    echo "r$1 $2 $req: ttft ${ttft}s decode ${rate} tok/s sha $sha"
  done
  kill $pid; wait $pid 2>/dev/null
  grep "runner cb1" $log | sed -E 's/.*cb1_ms=([0-9.]+) io_ms=([0-9.]+).*head_ms=([0-9.]+).*wait_ms=([0-9.]+) body_ms=([0-9.]+).*expert_hit_rate=([0-9.]+).*/    cb1 \1 io \2 head \3 wait \4 body \5 hit \6/'
}
sleep 150
for r in 1 2 3; do
  if [ $((r % 2)) = 1 ]; then o="A B"; else o="B A"; fi
  for a in $o; do run $r $a; sleep 150; done
done
echo "speed3 done"
