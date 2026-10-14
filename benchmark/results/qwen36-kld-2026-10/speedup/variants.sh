#!/bin/bash
# Step 2: layout variants of C1. One variant at a time: requant -> import -> sanity -> KLD -> speed A/B vs C1.
set -u
D="<work>"
S=$D/speedup-2026-10
REPO="<repo>"
PY=/opt/anaconda3/bin/python3.13
export LLAMA_CPP_GGUF_PY="<llama.cpp>/gguf-py"
VDIR=$HOME/.tinytitan/models-variants
NEWBIN=$REPO/.build/release/TinyTitanServer
RES=$S/variants-results.tsv
[ -f $RES ] || printf 'variant\troles\tkld_mean\tkld_p99\tsame_top\tarm\tround\treq\tttft_s\tdecode_tok_s\tpeak_rss_gb\tresident_gb\tslots\n' > $RES

speed_run() {  # $1 label, $2 models dir, $3 round
  local log=$S/vspeed-$1-r$3.log
  TINYTITAN_RUNNER_STATS=1 TINYTITAN_WARM_START=0 "$NEWBIN" --models-dir "$2" --model qwen3.6-35b-a3b_4-Bit \
    --reasoning off --port 8081 --prompt-cache-mode off --prompt-cache-disk off --kv-bits 8 \
    --max-context 262144 --rope-scaling none --ram-budget 9G --max-concurrent-sequences 1 \
    --idle-unload-seconds 3600 > "$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8081/v1/models >/dev/null && break; sleep 1; done
  ( while kill -0 $pid 2>/dev/null; do ps -o rss= -p $pid; sleep 1; done ) > "$log.rss" 2>/dev/null &
  local sampler=$!
  for req in warm1 warm sampled; do
    local temp=0; [ $req = sampled ] && temp=0.6
    read -r ptok comp ttft dec rate tot sha <<< "$(python3 $S/speed_client.py $D/tests-2026-10/speed-prompt.txt $temp)"
    local peak; peak=$(sort -n "$log.rss" | tail -1); peak=$(python3 -c "print(round(${peak:-0}/1048576,2))")
    local rf sl; rf=$(grep -oE "resident_floor=[0-9.]+" "$log" | head -1 | cut -d= -f2); sl=$(grep -oE "slots=[0-9]+" "$log" | head -1 | cut -d= -f2)
    [ $req = warm1 ] && continue
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$V" "$ROLES" "$KM" "$K99" "$KTOP" "$1" "$3" "$req" "$ttft" "$rate" "$peak" "$rf" "$sl" >> $RES
    echo "  $1 r$3 $req: ttft ${ttft}s decode ${rate} tok/s peak ${peak}GB slots ${sl}"
  done
  kill $pid; wait $pid 2>/dev/null; kill $sampler 2>/dev/null
}

for spec in "V3:attn" "V4:attn,shared"; do
  V=${spec%%:*}; ROLES=${spec#*:}
  echo "=== $V ($ROLES) $(date)"
  rm -rf $S/snap-$V
  $PY $REPO/benchmark/calibrated_expert_quant.py requant --source $D/bf16-src --template $S/snap-C1 \
     --imatrix $D/imatrix/imatrix_unsloth.gguf_file --roles "$ROLES" --out $S/snap-$V > $S/requant-$V.log 2>&1 \
     || { echo "requant $V failed"; tail -5 $S/requant-$V.log; continue; }
  rm -rf $VDIR; mkdir -p $VDIR
  $REPO/.build/release/TinyTitanRepack --input-snapshot $S/snap-$V --model-id qwen3.6-35b-a3b-4bit \
     --output $VDIR/qwen3.6_35B_A3B_4Bit > $S/import-$V.log 2>&1 || { echo "import $V failed"; tail -5 $S/import-$V.log; continue; }
  echo "  resident: $(stat -f%z $VDIR/qwen3.6_35B_A3B_4Bit/model_weights.bin) bytes"
  $REPO/.build/release/TinyTitanCLI --model $VDIR/qwen3.6_35B_A3B_4Bit --prompt "The capital of France is" \
     --max-new 24 --temperature 0 --quiet 2>&1 | tail -2
  echo; sleep 60
  $REPO/.build/release/TinyTitanCLI --model $VDIR/qwen3.6_35B_A3B_4Bit --kv-bits 8 --kld-base $D/ref-q8-32.bin > $S/kld-$V.log 2>&1
  KM=$(grep -oE "mean KLD +[0-9.]+" $S/kld-$V.log | tail -1 | awk '{print $3}')
  K99=$(grep -E "^  99% KLD" $S/kld-$V.log | awk '{print $3}')
  KTOP=$(grep -E "same top" $S/kld-$V.log | tail -1 | awk '{print $3}')
  echo "  KLD $V: mean $KM p99 $K99 same-top $KTOP"
  for r in 1 2; do
    sleep 150; speed_run $V $VDIR $r
    sleep 150; speed_run C1 $HOME/.tinytitan/models $r
  done
  rm -rf $VDIR $S/snap-$V
done
echo "=== variants done $(date)"
