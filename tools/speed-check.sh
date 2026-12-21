#!/bin/bash
# Interleaved decode/prefill speed check of server builds or settings, run the
# way AGENTS.md's "Measuring" section asks: arms alternate (round 2 reversed),
# a cool-down before every run but the first, and per request the server's own
# decode tok/s and prefill time, the expert hit rate and bytes read, the peak
# footprint (from /metrics, once a second) and a hash of the output.
#
#   tools/speed-check.sh --model <id> [--models-dir DIR] [--rounds N] [--cool S]
#       [--port P] [--out DIR] --arm LABEL=BINARY[@VAR=VALUE[,VAR=VALUE...]]
#       [--arm ...] [-- <server arguments for every arm>]
#
# Example: the current build against a saved one, Qwen4 as the launcher runs it
# with --ram 11.2 --prompt-cache-ram 0 --hotrod-budget 0.05 (vision found, 80 slots).
#   cp .build/release/TinyTitanServer /tmp/TinyTitanServer.base
#   tools/speed-check.sh --model qwen4-35b-a3b-ud-q4_k_m_4-Bit \
#     --arm base=/tmp/TinyTitanServer.base --arm new=.build/release/TinyTitanServer \
#     -- --kv-bits 8 --ram-budget 11.2G --hotrod --hotrod-budget 0.05
# A setting against itself: --arm on=BIN --arm off=BIN@TINYTITAN_RESIDENCY_SET=0
#
# Requests per run, 256 greedy tokens each: a ~1.8k-token document with the
# expert cache cold, the same document again (cache warm), then a short code
# prompt (tools/testdata/speed-check/). The prompt cache is off so every
# request prefills. Under HotRod the output depends on timing, so its hashes
# may differ between runs; with HotRod off they must not.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HELPER="$ROOT/tools/speed_check.py"
DATA="$ROOT/tools/testdata/speed-check"
model=""; models_dir="$HOME/.tinytitan/models"; rounds=2; cool=75; port=8099
out="$ROOT/.build/speed-check/$(date +%Y%m%d-%H%M%S)"
arms=(); server_args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model) model="${2:?--model needs an id}"; shift 2 ;;
    --models-dir) models_dir="${2:?}"; shift 2 ;;
    --rounds) rounds="${2:?}"; shift 2 ;;
    --cool) cool="${2:?}"; shift 2 ;;
    --port) port="${2:?}"; shift 2 ;;
    --out) out="${2:?}"; shift 2 ;;
    --arm) arms+=("${2:?--arm needs LABEL=BINARY}"); shift 2 ;;
    --) shift; server_args=("$@"); break ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$model" ] || { echo "--model is required" >&2; exit 2; }
[ ${#arms[@]} -ge 1 ] || { echo "at least one --arm is required" >&2; exit 2; }
for a in ${arms[@]+"${arms[@]}"}; do
  bin="${a#*=}"; bin="${bin%%@*}"
  [ -x "$bin" ] || { echo "arm ${a%%=*}: $bin is not an executable" >&2; exit 2; }
done
mkdir -p "$out"
results="$out/results.tsv"
printf 'arm\tround\trequest\tprompt_tokens\tcompletion_tokens\tttft_s\tprefill_s\tdecode_tok_s\thit_rate\tread_mib\tpeak_mib\tsha\n' > "$results"
{
  echo "# commit $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null) $(date)"
  echo "# model $model rounds $rounds cool ${cool}s server args: ${server_args[*]+"${server_args[*]}"}"
  for a in ${arms[@]+"${arms[@]}"}; do echo "# arm $a"; done
} | tee "$out/meta.txt"

order=(${arms[@]+"${arms[@]}"})
reversed=(); i=${#arms[@]}; while [ $i -gt 0 ]; do i=$((i - 1)); reversed+=("${arms[$i]}"); done
run=0
# Stopping this script stops the server it started.
pid="" poller=""
trap 'kill -INT ${pid:-} ${poller:-} 2>/dev/null' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((round = 1; round <= rounds; round++)); do
  if [ $((round % 2)) -eq 0 ]; then list=(${reversed[@]+"${reversed[@]}"}); else list=(${order[@]+"${order[@]}"}); fi
  for a in ${list[@]+"${list[@]}"}; do
    label="${a%%=*}"; spec="${a#*=}"; bin="${spec%%@*}"; envs=()
    case "$spec" in *@*) IFS=, read -r -a envs <<< "${spec#*@}" ;; esac
    if pgrep -fl 'TinyTitanServer|TinyTitanCLI|TinyTitanPackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm' >/dev/null; then
      echo "another model process is running; stopping" >&2; exit 3
    fi
    [ $run -gt 0 ] && sleep "$cool"
    run=$((run + 1))
    log="$out/$run-$label-r$round.log"
    echo "== run $run: $label round $round $(date +%H:%M:%S) $(pmset -g batt 2>/dev/null | head -1)"
    env ${envs[@]+"${envs[@]}"} TINYTITAN_RUNNER_STATS=1 TINYTITAN_WARM_START=0 "$bin" \
      --models-dir "$models_dir" --model "$model" --port "$port" --reasoning off \
      --prompt-cache-mode off --prompt-cache-disk off --max-concurrent-sequences 1 \
      --idle-unload-seconds 3600 ${server_args[@]+"${server_args[@]}"} > "$log" 2>&1 &
    pid=$!
    ready=0
    for _ in $(seq 1 600); do
      kill -0 $pid 2>/dev/null || break
      curl -s -m 2 "http://127.0.0.1:$port/v1/models" >/dev/null && { ready=1; break; }
      sleep 1
    done
    [ $ready = 1 ] || { echo "server did not start; see $log" >&2; kill $pid 2>/dev/null; exit 1; }
    : > "$out/$run.mem"
    ( while kill -0 $pid 2>/dev/null; do
        echo "$(cat "$out/$run.phase" 2>/dev/null) $(python3 "$HELPER" metrics "$port")" >> "$out/$run.mem"
        sleep 1
      done ) &
    poller=$!
    replies=()
    for req in cold warm code; do
      pfile="$DATA/document.txt"; [ $req = code ] && pfile="$DATA/code.txt"
      echo "$req" > "$out/$run.phase"
      reply=$(python3 "$HELPER" request "$port" "$model" "$pfile") || { echo "request failed; see $log" >&2; kill -INT $pid; exit 1; }
      replies+=("$req $reply")
    done
    echo after > "$out/$run.phase"
    # The server's log is block-buffered: its per-request lines are complete
    # only once it has stopped.
    kill -INT $pid; wait $pid 2>/dev/null
    kill $poller 2>/dev/null; wait $poller 2>/dev/null
    pid="" poller=""
    field() { echo "$1" | tr ' ' '\n' | sed -n "s/^$2=//p" | head -1; }
    n=0
    for r in ${replies[@]+"${replies[@]}"}; do
      n=$((n + 1))
      read -r req ptok ctok ttft sha <<< "$r"
      gen=$(grep "Stowaway generation\|TinyTitan generation" "$log" | sed -n "${n}p")
      rnr=$(grep "Stowaway runner\|TinyTitan runner" "$log" | sed -n "${n}p")
      peak=$(awk -v p="$req" '$1 == p && NF > 1 && $2 > m { m = $2 } END { if (m) print m }' "$out/$run.mem")
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$round" "$req" "$ptok" "$ctok" "$ttft" \
        "$(field "$gen" prefill_s)" "$(field "$gen" decode_tok_s)" "$(field "$rnr" expert_hit_rate)" \
        "$(field "$rnr" expert_read_mib)" "$peak" "$sha" | tee -a "$results"
    done
    grep -o "ram target=.*" "$log" | head -1
  done
done
echo
python3 "$HELPER" summarize "$results" | tee "$out/summary.txt"
echo "results in $out"
