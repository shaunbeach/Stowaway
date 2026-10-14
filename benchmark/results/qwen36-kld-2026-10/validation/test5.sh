#!/bin/bash
# Test 5: long-context KLD at 4,096-token windows. Runs after test 4.
set -u
T="<work>/tests"
W="<work>"
REPO="<repo>"
until grep -q "test 4 done" $T/test4-run.log 2>/dev/null; do sleep 60; done
sleep 75
echo "== reference (Q8_0, c=4096, 4 chunks) $(date)"
cd $W && llama-perplexity -m Qwen3.6-35B-A3B-Q8_0.gguf -f wikitext/wikitext-2-raw/wiki.test.raw \
  -c 4096 -b 512 --chunks 4 -dev none -ngl 0 --no-repack --load-mode mmap \
  --kl-divergence-base $T/ref-q8-c4096.bin > $T/test5-ref.log 2>&1
echo "ref exit $? $(date)"; grep -E "Final|seconds per pass" $T/test5-ref.log
for arm in C1:$HOME/.tinytitan/models/qwen3.6_35B_A3B_4Bit OLD:$HOME/.tinytitan/models-bench/qwen3.6_35B_A3B_4Bit "UD:${EXT_MODELS:?set EXT_MODELS}/qwen3.6-ud_35B_A3B_4Bit"; do
  name=${arm%%:*}; path=${arm#*:}
  sleep 75
  echo "== score $name $(date)"
  $REPO/.build/release/TinyTitanCLI --model "$path" --kv-bits 8 --kld-base $T/ref-q8-c4096.bin > $T/test5-$name.log 2>&1
  echo "score $name exit $?"; tail -9 $T/test5-$name.log
done
echo "== test 5 done $(date)"
