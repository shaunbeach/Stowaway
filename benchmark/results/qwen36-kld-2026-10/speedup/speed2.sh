#!/bin/bash
# Test 3: decode/prefill speed, OLD vs C1 at --ram 9 vs C1 at --ram 10.
# Fresh server per run, warm start and prompt cache off, 75 s cool-down between runs.
set -u
T="<work>/speedup"
OLDBIN=$HOME/.tinytitan/bin/TinyTitanServer; NEWBIN="<repo>/.build/release/TinyTitanServer"
PROMPT="<work>/tests/speed-prompt.txt"
OUT=$T/speed-results.tsv
printf 'round\tarm\treq\tprompt_tok\tcompletion\tttft_s\tdecode_s\tdecode_tok_s\tpeak_rss_gb\tmem_free_pct\ttext_sha\ttotal_s\n' > "$OUT"

arm_dir() { case $1 in S) echo "$HOME/.tinytitan/models-bench";; *) echo "$HOME/.tinytitan/models";; esac; }
arm_bin() { case $1 in P) echo "$OLDBIN";; *) echo "$NEWBIN";; esac; }
arm_ram() { case $1 in R) echo 10G;; *) echo 9G;; esac; }

run_arm() {  # $1 round, $2 arm
  local r=$1 a=$2 log=$T/speed-r$1-$2.log
  TINYTITAN_RUNNER_STATS=1 TINYTITAN_WARM_START=0 "$(arm_bin $a)" --models-dir "$(arm_dir $a)" \
    --model qwen3.6-35b-a3b_4-Bit --reasoning off --port 8081 --prompt-cache-mode off \
    --prompt-cache-disk off --kv-bits 8 --max-context 262144 --rope-scaling none \
    --ram-budget "$(arm_ram $a)" --max-concurrent-sequences 1 --idle-unload-seconds 3600 > "$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8081/v1/models >/dev/null && break; sleep 1; done
  local peak=0
  ( while kill -0 $pid 2>/dev/null; do ps -o rss= -p $pid; sleep 1; done ) > "$T/speed-r$r-$a.rss" &
  local sampler=$!
  for req in cold warm sampled; do
    local temp=0; [ $req = sampled ] && temp=0.6
    local res
    res=$(python3 "$T/speed_client.py" "$PROMPT" "$temp")
    local ptok comp pf dc rate tot sha
    read -r ptok comp pf dc rate tot sha <<< "$res"
    local free; free=$(memory_pressure -Q | awk -F': ' '/percentage/{print $2}')
    peak=$(sort -n "$T/speed-r$r-$a.rss" | tail -1); peak=$(python3 -c "print(round(${peak:-0}/1048576,2))")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$r" "$a" "$req" "$ptok" "$comp" "$pf" "$dc" "$rate" "$peak" "$free" "$sha" "$tot" >> "$OUT"
    printf '%s\t%s\t%s\tttft %ss decode %s tok/s (%s tok) total %ss rss %s GB\n' "$r" "$a" "$req" "$pf" "$rate" "$comp" "$tot" "$peak"
  done
  kill $pid; wait $pid 2>/dev/null; kill $sampler 2>/dev/null
}

order=("P Q R S" "S R Q P")
for r in 1 2; do
  for a in ${order[$((r-1))]}; do
    run_arm $r $a
    echo "cool-down 75 s"; sleep 75
  done
done
echo "done"
