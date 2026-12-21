#!/bin/bash
# Run every Python test suite in the repository, several at a time.
#
#   tests/run_python.sh              # all of them
#   tests/run_python.sh launcher     # only suites whose path contains "launcher"
#
# Suites are found, not listed, so a new test_*.py runs here and in CI without
# being added anywhere. None needs a model, a server build or the network. The
# converter suites need numpy, safetensors and ml_dtypes, and the ANE ones
# coremltools; without them they skip, and the skip is shown. TINYTITAN_PYTHON
# picks the interpreter (3.10 or newer), TINYTITAN_TEST_JOBS how many run at once.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PYTHON="${TINYTITAN_PYTHON:-python3}"
JOBS="${TINYTITAN_TEST_JOBS:-6}"
FILTER="${1:-}"
"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
  || { echo "$PYTHON is older than 3.10; set TINYTITAN_PYTHON" >&2; exit 2; }

LOGS="$(mktemp -d "${TMPDIR:-/tmp}/stowaway-python-tests.XXXXXX")" || exit 1
trap 'rm -rf "$LOGS"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

suites="$(find tests/tools benchmark -name 'test_*.py' -not -path '*/__pycache__/*' | grep -F -- "$FILTER" | sort)"
[[ -n "$suites" ]] || { echo "no suite matches '$FILTER'" >&2; exit 2; }

# Each suite runs in its own folder and process: they import their neighbours by
# bare name, and one that hangs or changes the environment cannot reach another.
export PYTHON LOGS
printf '%s\n' "$suites" | xargs -P "$JOBS" -I{} /bin/bash -c '
  suite="$1"; module="$(basename "$suite" .py)"; log="$LOGS/$module.log"
  cd "$(dirname "$suite")" && "$PYTHON" -B -m unittest "$module" >"$log" 2>&1
  echo $? >"$LOGS/$module.status"' - {}

failed=0 count=0
for suite in $suites; do
  module="$(basename "$suite" .py)"; count=$((count + 1))
  status="$(cat "$LOGS/$module.status" 2>/dev/null || echo "no result")"
  ran="$(grep -E '^Ran [0-9]+ test' "$LOGS/$module.log" 2>/dev/null | tail -1)"
  skipped="$(grep -oE 'skipped=[0-9]+' "$LOGS/$module.log" 2>/dev/null | tail -1)"
  if [[ "$status" == 0 ]]; then
    printf 'ok    %-58s %s%s\n' "$suite" "$ran" "${skipped:+ ($skipped)}"
  else
    failed=$((failed + 1))
    printf 'FAIL  %-58s exit %s\n' "$suite" "$status"
    sed 's/^/      /' "$LOGS/$module.log" 2>/dev/null
  fi
done
echo "$count suites, $failed failed"
(( failed == 0 ))
