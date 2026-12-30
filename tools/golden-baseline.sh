#!/usr/bin/env bash
# Capture a deterministic generation baseline, so a refactor of the runtime
# can be checked against byte-identical output rather than "the tests still
# pass".
#
#   tools/golden-baseline.sh --check <target ...>    # compare against the stored files
#   tools/golden-baseline.sh --server <target ...>   # CLI and server must agree
#   tools/golden-baseline.sh --capture <target ...>  # replace the stored files
#
# --capture has to be asked for: it overwrites the reference every later check
# trusts.
#
# Targets: ornith-4, ornith-8, qwen36-4, qwen36-8, qwen38-4, qwen38-8,
# agentworld-4, agentworld-8, katcoder-4, katcoder-8, and the dense
# qwen35-{2b,4b,9b}-{4,8}, inkling-4, inkling-mixed, inkling-nvfp4, gemma4-4
# and qwen4-4. The katcoder and qwen35 targets are declared whether
# or not their install is present: a target is inert until the directory is
# there, and checked as soon as it is.
#
# Qwen3.8-Flash-Next is the broader gate: it is the only family exercising
# hyper-connections, the PLE block and the QSA indexer, and at 8-bit it is the
# only one exercising the affine GEMV path through them. Ornith reaches none
# of that, so an Ornith-only baseline can pass while those kernels are wrong.
# Qwen4 35B-A3B (qwen4-4, the Unsloth UD-Q4_K_M GGUF install) runs the same
# architecture with GGUF K-quant experts and an IQ4_NL n-gram table, and is
# the gate for those kernels on a Mac without the Qwen3.8 install.
#
# Determinism comes from greedy decoding: --temperature 0 with a fixed seed and
# a fixed prompt. Greedy means the sampler never draws, so the only inputs are
# the weights and the kernels — exactly what a runtime refactor must not change.
#
# --server exists because the stored baselines only ever drove TinyTitanCLI, and a
# server binary 15 hours older than the runtime it links went unnoticed until
# it refused a promoted 8-bit model by hand. The two modes catch different
# things and neither substitutes for the other:
#
#   the stored file   the runtime changed        (CLI vs its own past output)
#   --server          the two front ends diverged (CLI vs server, same build)
#
# So --server stores nothing. It renders one message list through both paths at
# the same settings and requires the text to match, which needs no re-capture
# after a deliberate numerics change and cannot go stale. Comparing raw
# --prompt output against the server would be meaningless: the server always
# applies the chat template, so both sides are driven from --messages-file.
#
# SCOPE: a baseline is valid for one (machine, build, model) triple. Metal
# reduction order is not guaranteed across GPU families, so a file captured on
# an M3 is not a reference for an M4. Re-capture after a deliberate numerics
# change; a diff at any other time is a regression.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# GOLDEN_CLI points at another build's CLI, to capture a reference from an
# older commit (GOLDEN_COMMIT then names it in the file header).
CLI="${GOLDEN_CLI:-$ROOT/.build/release/StowawayCLI}"
SERVER="$ROOT/.build/release/StowawayServer"
LAUNCHER="$ROOT/tools/server_launcher.sh"

# The launcher resolves a model key or the catalog id the server advertises,
# not a directory, so ask the server's own catalog which id names this
# install. Rebuilding the id here from the manifest (`<modelID>_<bits>-Bit`)
# went wrong whenever the server normalises the name: it drops a quantization
# suffix the manifest already spells (`qwen3.6-35b-a3b-4bit` is served as
# `qwen3.6-35b-a3b_4-Bit`) and an organisation prefix, so the launcher refused
# the id and the check never started.
catalog_id_for() {
  "$SERVER" --catalog --models-dir "$(dirname "$1")" 2>/dev/null | python3 -c '
import json, os, sys
want = os.path.realpath(sys.argv[1])
for entry in json.load(sys.stdin).get("models", []):
    if os.path.realpath(entry.get("path", "")) == want:
        print(entry["id"])
        sys.exit(0)
sys.exit(1)
' "$1"
}
# A baseline is valid for one machine (see SCOPE), so each Mac keeps its own
# folder, named by `hw.model`: upstream's M3 files are under Mac15,3/.
OUT_DIR="${OUT_DIR:-$ROOT/benchmark/golden/$(sysctl -n hw.model)}"
# Installs live under the checkout's models/ upstream, and in
# ~/.tinytitan/models on a machine that keeps them with the install.
if [ -n "${TINYTITAN_MODELS_DIR:-}" ]; then
  MODELS_DIR="$TINYTITAN_MODELS_DIR"
elif [ -d "$ROOT/models" ]; then
  MODELS_DIR="$ROOT/models"
else
  MODELS_DIR="$HOME/.tinytitan/models"
fi
# The launcher (--server) has its own default; give it the folder chosen here.
export TINYTITAN_MODELS_DIR="$MODELS_DIR"
BUILD_COMMIT="${GOLDEN_COMMIT:-$(git -C "$ROOT" rev-parse --short HEAD)}"

# One prompt was a thin gate: 96 tokens of one answer, too short to reach a
# second 4,096-token prefill chunk. The suite adds code, step-by-step
# arithmetic and a pinned ~8k-token document (two chunks), so prefill's
# multi-chunk path is compared too. An explicit PROMPT runs that prompt alone,
# as before, into the `mutex` file.
SUITE_PROMPTS="mutex code reasoning longdoc"
if [ -n "${PROMPT+x}" ]; then SUITE_PROMPTS="mutex"; fi
PROMPT="${PROMPT:-Explain what a mutex is and when you would use one.}"
MAX_NEW="${MAX_NEW:-96}"
prompt_text() {
  case "$1" in
    mutex)     printf '%s' "$PROMPT" ;;
    code)      printf '%s' "Write a Python function that merges overlapping intervals in a list, with a docstring and three example calls." ;;
    reasoning) printf '%s' "A train leaves at 9:40 and travels 210 km at 84 km/h, stops for 25 minutes, then travels another 96 km at 64 km/h. At what time does it arrive? Work it out step by step." ;;
    longdoc)   cat "$ROOT/benchmark/golden/prompts/long-document.txt"
               printf '\n\n%s' "Summarize the decisions recorded above in five bullet points." ;;
  esac
}
prompt_max_new() { case "$1" in mutex) echo "$MAX_NEW" ;; *) echo 128 ;; esac; }
SEED="${SEED:-1234}"
# Loading a 220 GB install off SSD is minutes, not seconds, and the readiness
# line is block-buffered when stdout is a file — so poll the port, not the log.
PORT="${PORT:-8757}"
READY_TIMEOUT="${READY_TIMEOUT:-1800}"

# Pin the ANE prefill switch OFF, and export it so the CLI, the server, and
# anything the server spawns all inherit it.
#
# `RuntimePrefillANE.environmentValue` returns `.on` when the variable is unset,
# so without this line the gate follows that default. It must not, because the
# ANE sidecar is deliberately NOT byte-identical to the GPU path -- fp16 with a
# different reduction order, ~1% mean per-layer deviation -- which is the one
# property this script exists to rely on.
#
# The runner reasons that stored baselines still hold because the ANE path only
# engages at >= one full 4,096-token chunk and the baseline prompt is shorter.
# That is true of the current PROMPT and MAX_NEW, but both are overridable above,
# and a longer PROMPT is the natural thing to pass when testing long context.
# Worse, whether a sidecar exists at all is a property of the machine, not of
# the (machine, build, model) triple the SCOPE note names -- so the reference
# would silently stop meaning one thing. A gate whose meaning depends on an
# unrelated local file is not a gate.
#
# This measures the GPU path, deliberately not following the default: the ANE
# path is a qualified speed/quality trade rather than the reference arithmetic,
# and a regression in the GPU path is what this has to catch.
export TINYTITAN_PREFILL_ANE=off

mode=""
server_mode=0
targets=()
for arg in "$@"; do
  case "$arg" in
    --check)   mode=check ;;
    --capture) mode=capture ;;
    --server)  server_mode=1 ;;
    -*)        echo "unknown option: $arg (--check, --capture, --server)" >&2; exit 2 ;;
    *)         targets+=("$arg") ;;
  esac
done
if [ ${#targets[@]} -eq 0 ] || { [ -z "$mode" ] && [ "$server_mode" = 0 ]; }; then
  echo "usage: tools/golden-baseline.sh --check|--server|--capture <target ...>   (for example --check qwen4-4)" >&2
  exit 2
fi

if [ ! -x "$CLI" ]; then
  echo "missing $CLI — run: swift build -c release" >&2
  exit 2
fi
if [ "$server_mode" = 1 ] && [ ! -x "$SERVER" ]; then
  echo "missing $SERVER — run: swift build -c release --product StowawayServer" >&2
  exit 2
fi

# AGENTS.md: never run alongside another model process, and never terminate one
# we did not start. Refuse rather than race.
#
# The refusal names what it matched, because the pattern is deliberately broad:
# `swiftpm-testing-helper` belongs to *any* SwiftPM package on the machine, so a
# run in an unrelated checkout trips it. That is the safe direction -- a foreign
# test helper may itself be driving the GPU and this script cannot tell -- but
# "a model process is already running" sent the operator looking for the wrong
# thing when it was another project's tests. Do not narrow the pattern to fix
# that: reporting the matches is what lets a human judge.
if busy=$(pgrep -fl 'StowawayServer|StowawayCLI|StowawayPackageTests|TinyTitanServer|TinyTitanCLI|TinyTitanPackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm' 2>/dev/null); then
  echo "refusing to start: these processes match the model-process guard" >&2
  echo "$busy" | sed 's/^/  /' >&2
  echo "stop them yourself, or re-run when they are gone. This script never terminates a process it did not start." >&2
  exit 3
fi

mkdir -p "$OUT_DIR" "$ROOT/.build"
status=0

# Only ever holds a PID this script started, which is what makes killing it in
# the trap compatible with the rule above.
srv_pid=""
cleanup() {
  if [ -n "$srv_pid" ] && kill -0 "$srv_pid" 2>/dev/null; then
    kill "$srv_pid" 2>/dev/null
    for _ in $(seq 1 30); do
      kill -0 "$srv_pid" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$srv_pid" 2>/dev/null
  fi
  srv_pid=""
}
trap cleanup EXIT
# A trapped signal does not end the script by itself; without the exit, Ctrl-C
# stopped one prompt and the loop went on to the next.
trap 'exit 130' INT
trap 'exit 143' TERM

# Render the same message list through the server and through the CLI, and
# require the generated text to match.
server_check() {
  local model="$1" t="$2"
  local work msg cli_out srv_out srv_log body
  work="$(mktemp -d "$ROOT/.build/golden-server.XXXXXX")"
  msg="$work/messages.json"
  cli_out="$work/cli.txt"; srv_out="$work/server.txt"; srv_log="$work/server.log"

  python3 - "$msg" "$PROMPT" <<'PY'
import json, sys
json.dump([{"role": "user", "content": sys.argv[2]}], open(sys.argv[1], "w"))
PY

  "$CLI" --model "$model" --messages-file "$msg" --max-new "$MAX_NEW" \
         --temperature 0 --seed "$SEED" --quiet > "$cli_out" 2>"$work/cli.err"
  if [ $? -ne 0 ]; then
    echo "  server: FAILED — CLI leg exited nonzero"
    sed 's/^/    /' "$work/cli.err" | head -10
    rm -rf "$work"; return 1
  fi

  # Prompt caching is off so a rerun cannot answer from a cached prefix, which
  # would prove the cache works rather than that the paths agree.
  #
  # Started through the user-facing launcher, like every other harness, so the
  # gate's server is configured the way a user's server is. The flags the
  # launcher adds -- native 262,144 context, no YaRN, KV 8-bit, no MTP -- are
  # the server's own defaults, which is all this invocation relied on before,
  # and the launcher installs its cleanup trap with the server, so the pid
  # captured below really does own it.
  local catalog_id
  if ! catalog_id="$(catalog_id_for "$model")"; then
    echo "  server: FAILED — cannot read the catalog id from ${model#$ROOT/}"
    rm -rf "$work"; return 1
  fi
  "$LAUNCHER" --client server --model "$catalog_id" --port "$PORT" \
      --prompt-cache off --thinking off \
      > "$srv_log" 2>&1 &
  srv_pid=$!

  local ready=0 waited=0
  while [ "$waited" -lt "$READY_TIMEOUT" ]; do
    if ! kill -0 "$srv_pid" 2>/dev/null; then
      echo "  server: FAILED — exited during load"
      sed 's/^/    /' "$srv_log" | tail -5
      rm -rf "$work"; srv_pid=""; return 1
    fi
    if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 \
            "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)" = "200" ]; then
      ready=1; break
    fi
    sleep 5; waited=$(( waited + 5 ))
  done
  if [ "$ready" != 1 ]; then
    echo "  server: FAILED — not ready after ${READY_TIMEOUT}s"
    cleanup; rm -rf "$work"; return 1
  fi

  local model_id
  model_id="$(curl -s --max-time 30 "http://127.0.0.1:$PORT/v1/models" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"

  body="$(python3 - "$model_id" "$PROMPT" "$MAX_NEW" "$SEED" <<'PY'
import json, sys
print(json.dumps({"model": sys.argv[1],
                  "messages": [{"role": "user", "content": sys.argv[2]}],
                  "max_tokens": int(sys.argv[3]),
                  "seed": int(sys.argv[4]),
                  "temperature": 0}))
PY
)"
  # The CLI prints every generated token as one stream; the server splits
  # what the model reasoned from what it answered. Rejoin them, reasoning
  # first, as generated. A model that cannot turn thinking off (Inkling 2
  # loads its lowest level instead) reasons before it answers, and within
  # MAX_NEW tokens may not reach the answer at all.
  curl -s --max-time 3600 "http://127.0.0.1:$PORT/v1/chat/completions" \
       -H 'Content-Type: application/json' -d "$body" \
    | python3 -c '
import json, sys
message = json.load(sys.stdin)["choices"][0]["message"]
print((message.get("reasoning_content") or "") + (message.get("content") or ""), end="")
' > "$srv_out" 2>"$work/srv.err"
  if [ ! -s "$srv_out" ]; then
    echo "  server: FAILED — no completion returned"
    sed 's/^/    /' "$work/srv.err" | head -10
    cleanup; rm -rf "$work"; return 1
  fi
  cleanup

  # The CLI writes the generated text to stdout; the server returns it inside a
  # JSON string. Whether a trailing newline survives that is a property of the
  # transport, not of the tokens, so normalise trailing whitespace per line and
  # trailing blank lines on both sides. Everything else still has to match
  # exactly -- this must fail when the two front ends really do disagree.
  norm() {
    python3 -c 'import sys; print("\n".join(l.rstrip() for l in sys.stdin.read().split("\n")).rstrip())' \
      < "$1"
  }
  if diff -q <(norm "$cli_out") <(norm "$srv_out") >/dev/null; then
    echo "  server: ok — CLI and server agree ($(wc -c < "$srv_out" | tr -d ' ') bytes)"
    rm -rf "$work"; return 0
  fi
  echo "  server: MISMATCH — CLI and server disagree on the same messages:"
  diff <(norm "$cli_out") <(norm "$srv_out") | head -30 | sed 's/^/    /'
  rm -rf "$work"; return 1
}

for t in "${targets[@]+"${targets[@]}"}"; do
  # The folder name `stowaway add-model` gives, where it differs from the catalogue's.
  alt=""
  case "$t" in
    ornith-4) dir="ornith-1.5_35B_A3B_4Bit"; alt="ornith-1.5-35b-a3b_4Bit"; file="ornith-1.5-35b-a3b-4bit.txt"; q=4 ;;
    ornith-8) dir="ornith-1.5_35B_A3B_8Bit"; alt="ornith-1.5-35b-a3b_8Bit"; file="ornith-1.5-35b-a3b-8bit.txt"; q=8 ;;
    qwen38-4)   dir="qwen3.8-flash-next_125B_A6B_4Bit"
                file="qwen3.8-flash-next-125b-a6b-4bit.txt"; q=4 ;;
    qwen38-8)   dir="qwen3.8-flash-next_125B_A6B_8Bit"
                file="qwen3.8-flash-next-125b-a6b-8bit.txt"; q=8 ;;
    qwen36-4) dir="qwen3.6_35B_A3B_4Bit"; file="qwen3.6-35b-a3b-4bit.txt"; q=4 ;;
    qwen36-8) dir="qwen3.6_35B_A3B_8Bit"; file="qwen3.6-35b-a3b-8bit.txt"; q=8 ;;
    agentworld-4) dir="qwen-agentworld_35B_A3B_4Bit"; file="qwen-agentworld-35b-a3b-4bit.txt"; q=4 ;;
    agentworld-8) dir="qwen-agentworld_35B_A3B_8Bit"; file="qwen-agentworld-35b-a3b-8bit.txt"; q=8 ;;
    katcoder-4) dir="kat-coder-v2.5_35B_A3B_4Bit"; file="kat-coder-v2.5-35b-a3b-4bit.txt"; q=4 ;;
    katcoder-8) dir="kat-coder-v2.5_35B_A3B_8Bit"; file="kat-coder-v2.5-35b-a3b-8bit.txt"; q=8 ;;
    # The dense Qwen 3.5 models, which had no baseline at all. They are the one
    # shape that runs on either engine, so this drives the default engine (GPU);
    # the CPU-versus-GPU equivalence is a separate opt-in test.
    qwen35-2b-4) dir="qwen3.5_2B_4Bit"; file="qwen3.5-2b-4bit.txt"; q=4 ;;
    qwen35-2b-8) dir="qwen3.5_2B_8Bit"; file="qwen3.5-2b-8bit.txt"; q=8 ;;
    qwen35-4b-4) dir="qwen3.5_4B_4Bit"; file="qwen3.5-4b-4bit.txt"; q=4 ;;
    qwen35-4b-8) dir="qwen3.5_4B_8Bit"; file="qwen3.5-4b-8bit.txt"; q=8 ;;
    qwen35-9b-4) dir="qwen3.5_9B_4Bit"; file="qwen3.5-9b-4bit.txt"; q=4 ;;
    qwen35-9b-8) dir="qwen3.5_9B_8Bit"; file="qwen3.5-9b-8bit.txt"; q=8 ;;
    # Inkling 2 Mini: the looped core, block residuals, short convolutions and
    # relative attention reach none of the Qwen kernels' paths.
    # inkling-4 is the all-4-bit build; inkling-mixed is the mixed build
    # (8-bit attention, embedding and head over 4-bit experts). All three
    # install under the same folder name, so check whichever one is installed.
    inkling-4)  dir="inkling-2-mini_4Bit"; file="inkling-2-mini-4bit.txt"; q=4 ;;
    inkling-mixed) dir="inkling-2-mini_4Bit"; file="inkling-2-mini-mixed.txt"; q=4 ;;
    # The NVFP4 build: the checkpoint's own NVFP4 experts (layers 0-19), 8-bit dense.
    inkling-nvfp4) dir="inkling-2-mini_4Bit"; file="inkling-2-mini-nvfp4.txt"; q=4 ;;
    # Gemma 4 26B-A4B: sandwich norms, per-expert router scales, sliding-window
    # and K=V full attention, logit softcap. No Qwen target reaches those.
    gemma4-4)   dir="gemma-4_26B_A4B_4Bit"; file="gemma-4-26b-a4b-4bit.txt"; q=4 ;;
    # Qwen4 35B-A3B from Unsloth's UD-Q4_K_M GGUF: hyper-connections, the QSA
    # indexer and the PLE block, with K-quant experts and the IQ4_NL table.
    qwen4-4)    dir="qwen4-35b-a3b-ud-q4_k_m"; file="qwen4-35b-a3b-ud-q4_k_m.txt"; q=4 ;;
    *) echo "unknown target: $t (ornith-4, ornith-8, qwen36-4, qwen36-8, qwen38-4, qwen38-8, agentworld-4, agentworld-8, katcoder-4, katcoder-8, qwen35-2b-4, qwen35-2b-8, qwen35-4b-4, qwen35-4b-8, qwen35-9b-4, qwen35-9b-8, inkling-4, inkling-mixed, inkling-nvfp4, gemma4-4, qwen4-4)" >&2
       status=1; continue ;;
  esac
  model="$MODELS_DIR/$dir"
  [ -z "$alt" ] || [ -d "$model" ] || model="$MODELS_DIR/$alt"
  if [ ! -f "$model/verified-install.json" ]; then
    echo "missing baseline model $t: no verified install at $model" >&2
    status=1
    continue
  fi
  base="${file%.txt}"

  echo "== $t =="

  if [ "$server_mode" = 1 ]; then
    server_check "$model" "$t" || status=1
    continue
  fi

  for name in $SUITE_PROMPTS; do
  if [ "$name" = mutex ]; then file="$OUT_DIR/$base.txt"; else file="$OUT_DIR/$base-$name.txt"; fi
  prompt="$(prompt_text "$name")"
  max_new="$(prompt_max_new "$name")"
  work="$(mktemp "$ROOT/.build/golden-baseline.XXXXXX")"

  # --quiet keeps the timing footer out of the compared text; only the
  # generated tokens are the contract. Timings vary run to run by design.
  "$CLI" --model "$model" --prompt "$prompt" --max-new "$max_new" \
         --temperature 0 --seed "$SEED" --quiet > "$work" 2>"$work.err"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "  $name: FAILED (exit $rc)"; sed 's/^/  /' "$work.err" | head -20
    rm -f "$work" "$work.err"; status=1; continue
  fi

  if [ "$mode" = capture ]; then
    mkdir -p "$OUT_DIR"
    {
      if [ "$name" = longdoc ]; then
        echo "# prompt:      benchmark/golden/prompts/long-document.txt + summary request"
      else
        echo "# prompt:      $prompt"
      fi
      echo "# max-new:     $max_new"
      echo "# temperature: 0 (greedy)"
      echo "# seed:        $SEED"
      echo "# target:      $t (${q}-bit)"
      echo "# captured-on: $(sysctl -n hw.model), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $(sw_vers -productVersion)"
      echo "# commit:      $BUILD_COMMIT"
      echo "---"
      cat "$work"
    } > "$file"
    echo "  $name: captured -> ${file#$ROOT/} ($(wc -c < "$work" | tr -d ' ') bytes)"
  else
    if [ ! -f "$file" ]; then
      echo "  $name: no baseline at ${file#$ROOT/} (--capture makes one)"; status=1
    elif diff -q <(sed '1,/^---$/d' "$file") "$work" >/dev/null; then
      echo "  $name: ok — output identical to baseline"
    else
      echo "  $name: MISMATCH against ${file#$ROOT/}:"
      diff <(sed '1,/^---$/d' "$file") "$work" | head -30 | sed 's/^/    /'
      status=1
    fi
  fi
  rm -f "$work" "$work.err"
  done
done

exit $status
