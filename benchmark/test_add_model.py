"""tools/add_model.sh's unattended mode, under the system bash, with fake tools.

A fake checker answers with whatever key=value report a test gives it, a fake
converter writes a snapshot folder and prints the `[n/N] <shard>` lines the
real one does, and a fake TinyTitanRepack writes an install and its receipt.
What is pinned is what a script or an app relies on: with --yes nothing is
asked, every failure is one `error` with a stable code, --progress json keeps
stdout to one JSON object per line, and a finished run says where the model is
and how to start it.

No network, no model, no Python packages: the converter and checker are
replaced, and the converter's virtualenv is found ready-made in a fake HOME.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "add_model.sh"
BASH = "/bin/bash"   # the factory 3.2, which is what the lint gate holds scripts to
DOC = ROOT / "docs" / "guides" / "add-model-errors.md"

READY = """verdict=ready
repo=example/Qwen3.6-35B-A3B-Tune
revision=0123456789abcdef0123456789abcdef01234567
model_type=qwen3_5_moe
model_id=qwen3.6-35b-a3b-tune
download_gb=70
template=identical
note=chat template is byte-identical to Qwen 3.6's
"""

FAKE_CHECK = """import os, sys
sys.stdout.write(os.environ["FAKE_CHECK_OUT"])
sys.exit(int(os.environ.get("FAKE_CHECK_STATUS", "0")))
"""

FAKE_CONVERTER = """import os, pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--output") + 1])
i = args.index("--bits") + 1
bits = []
while i < len(args) and not args[i].startswith("--"):
    bits.append(args[i]); i += 1
print("[1/2] model-00001-of-00002.safetensors", flush=True)
if os.environ.get("FAKE_CONVERT_FAIL"):
    print("curl: (56) connection reset", flush=True)
    sys.exit(1)
print("[2/2] model-00002-of-00002.safetensors", flush=True)
for w in bits:
    snap = out if len(bits) == 1 else pathlib.Path(f"{out}-{w}bit")
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model.safetensors.index.json").write_text("{}")
"""

FAKE_REPACK = """#!/bin/sh
# Stand-in for TinyTitanRepack: --input-snapshot <s> --model-id <id> --output <d>.
[ -n "$FAKE_REPACK_FAIL" ] && { echo "repack: shard 3 is truncated"; exit 1; }
while [ $# -gt 0 ]; do
  case "$1" in --output) out="$2"; shift 2 ;; *) shift ;; esac
done
mkdir -p "$out" && echo '{}' > "$out/manifest.json" && echo '{}' > "$out/verified-install.json"
echo "installed $out"
"""


class AddModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="add-model-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.internal = self.tmp / "internal" / "models"
        self.external = self.tmp / "ext" / "models"
        self.internal.mkdir(parents=True)
        self.external.mkdir(parents=True)
        home = self.tmp / "home"
        venv_bin = home / ".tinytitan" / "converter-venv" / "bin"
        venv_bin.mkdir(parents=True)
        # The "venv" passes the dependency import check: its python ignores -c.
        (venv_bin / "python").write_text(
            f'#!/bin/sh\n[ "$1" = -c ] && exit 0\nexec {sys.executable} "$@"\n')
        (venv_bin / "python").chmod(0o755)
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "TinyTitanRepack").write_text(FAKE_REPACK)
        (bin_dir / "TinyTitanRepack").chmod(0o755)
        (self.tmp / "check.py").write_text(FAKE_CHECK)
        (self.tmp / "convert.py").write_text(FAKE_CONVERTER)
        self.env = dict(
            os.environ,
            HOME=str(home),
            TINYTITAN_BIN_DIR=str(bin_dir),
            TINYTITAN_MODEL_LOCATIONS=f"internal={self.internal}|stowaway;external={self.external}|stowaway-external",
            TINYTITAN_MODEL_CHECK=str(self.tmp / "check.py"),
            TINYTITAN_ADD_MODEL_CONVERTER=str(self.tmp / "convert.py"),
            FAKE_CHECK_OUT=READY,
            # A repository the checker refuses is looked at for GGUF files; keep that
            # lookup off the network (nothing listens on port 9).
            TINYTITAN_HF_BASE="http://127.0.0.1:9",
            # Plenty of room on both named locations, whatever this Mac has.
            TINYTITAN_FREE_KB_OVERRIDE="internal=900000000;external=900000000",
            TINYTITAN_MODEL_LOG=str(self.tmp / "model-log.jsonl"),
            TINYTITAN_LOG_VIA="test",
        )
        self.env.pop("TINYTITAN_PYTHON", None)
        self.history = self.tmp / "model-log.jsonl"

    def run_tool(self, *args: str, extra: dict | None = None,
                 ok: bool = True) -> subprocess.CompletedProcess:
        env = dict(self.env)
        env.update(extra or {})
        result = subprocess.run([BASH, str(SCRIPT), *args], env=env, text=True,
                                capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def events(self, result: subprocess.CompletedProcess) -> list[dict]:
        # Every stdout line must be one JSON object with an event name.
        lines = [json.loads(line) for line in result.stdout.splitlines()]
        for event in lines:
            self.assertIn("event", event)
        return lines

    def error(self, result: subprocess.CompletedProcess) -> dict:
        errors = [e for e in self.events(result) if e["event"] == "error"]
        self.assertEqual(len(errors), 1, result.stdout)
        return errors[0]

    def install(self, *extra_args: str, extra: dict | None = None,
                ok: bool = True) -> subprocess.CompletedProcess:
        return self.run_tool("example/Qwen3.6-35B-A3B-Tune", "--yes", "--progress", "json",
                             *extra_args, extra=extra, ok=ok)

    # --- a whole run --------------------------------------------------------

    def test_unattended_run_installs_and_says_how_to_start(self) -> None:
        events = self.events(self.install("--bits", "4", "--to", "external"))
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds[kinds.index("check")], "check")
        self.assertLess(kinds.index("check"), kinds.index("plan"))
        self.assertEqual([e["done"] for e in events if e["event"] == "shard"], [1, 2])
        done = events[-1]
        self.assertEqual(done["event"], "done")
        dest = self.external / "qwen3.6-35b-a3b-tune_4Bit"
        self.assertEqual(done["installs"], [{"bits": 4, "path": str(dest),
                                             "serve_as": "qwen3.6-35b-a3b-tune_4-Bit"}])
        self.assertEqual(done["start"], "stowaway-external --model qwen3.6-35b-a3b-tune_4-Bit")
        self.assertTrue((dest / "verified-install.json").exists())
        self.assertFalse((self.tmp / "ext" / "add-model-staging").exists())

    def test_both_widths_name_and_kept_staging(self) -> None:
        events = self.events(self.install("--bits", "both", "--to", "internal",
                                          "--name", "my-tune", "--keep-staging"))
        self.assertEqual([i["bits"] for i in events[-1]["installs"]], [4, 8])
        for w in (4, 8):
            self.assertTrue((self.internal / f"my-tune_{w}Bit" / "manifest.json").exists())
        self.assertTrue((self.tmp / "internal" / "add-model-staging" / "my-tune").is_dir())

    def test_text_mode_prints_the_same_run_for_a_person(self) -> None:
        out = self.run_tool("example/Qwen3.6-35B-A3B-Tune", "--yes", "--bits", "8",
                            "--to", str(self.tmp / "elsewhere" / "models"),
                            "--allow-low-space").stdout
        self.assertIn("Done: qwen3.6-35b-a3b-tune", out)
        self.assertIn('TINYTITAN_MODELS_DIR="', out)

    def test_dry_run_lists_commands_and_writes_nothing(self) -> None:
        events = self.events(self.install("--bits", "4", "--to", "external", "--dry-run"))
        self.assertEqual(events[-1]["event"], "dry_run")
        self.assertIn("--input-snapshot", events[-1]["commands"][1])
        self.assertEqual(list(self.external.iterdir()), [])

    def test_check_only_stops_after_the_check(self) -> None:
        events = self.events(self.run_tool("example/x", "--check-only", "--progress", "json"))
        self.assertEqual([e["event"] for e in events if e["event"] != "message"], ["check"])
        self.assertEqual(events[-1]["model_id"], "qwen3.6-35b-a3b-tune")

    def test_list_locations(self) -> None:
        events = self.events(self.run_tool("--list-locations", "--progress", "json"))
        named = {e["label"]: e for e in events if e["named"]}
        self.assertEqual(named["external"]["path"], str(self.external))
        self.assertEqual(named["external"]["start"], "stowaway-external")
        self.assertIsInstance(named["internal"]["free_gb"], int)

    # --- every failure is one code ------------------------------------------

    def assert_code(self, result: subprocess.CompletedProcess, code: str) -> dict:
        error = self.error(result)
        self.assertEqual(error["code"], code, error)
        self.assertTrue(error["message"])
        self.assertTrue(error["doc"].endswith("#" + code.lower()))
        return error

    def test_usage_errors(self) -> None:
        self.assert_code(self.install("--to", "external", ok=False), "ADD-USAGE")      # no --bits
        self.assert_code(self.install("--bits", "4", ok=False), "ADD-USAGE")    # no --to
        self.assert_code(self.install("--bits", "16", "--to", "external", ok=False), "ADD-USAGE")
        self.assert_code(self.run_tool("x/y", "--progress", "json", ok=False), "ADD-USAGE")
        # Without a terminal and without --yes it refuses instead of hanging.
        result = self.run_tool("x/y", ok=False)
        self.assertIn("error ADD-USAGE:", result.stderr)
        self.assertIn(str(DOC) + "#add-usage", result.stderr)

    def test_check_verdicts_map_to_codes(self) -> None:
        cases = [
            ("verdict=error\nerror_kind=input\nreason=not a Hugging Face URL: x\n", "ADD-BAD-URL"),
            ("verdict=error\nerror_kind=access\nreason=HTTP 401\n", "ADD-ACCESS"),
            ("verdict=error\nerror_kind=network\nreason=timed out\n", "ADD-NETWORK"),
            ("verdict=blocked\nreason=the repo is gated (auto); the converter downloads without a token\n",
             "ADD-ACCESS"),
            ("verdict=blocked\nreason=no tokenizer.json in the repo\n", "ADD-BLOCKED"),
            ("verdict=unsupported\nreason=model_type llama: an architecture this runtime does not implement\n",
             "ADD-UNSUPPORTED"),
            ("Traceback (most recent call last):\nKeyError: 'sha'\n", "ADD-CHECK-FAILED"),
        ]
        for report, code in cases:
            with self.subTest(code=code):
                result = self.install("--bits", "4", "--to", "external", ok=False,
                                      extra={"FAKE_CHECK_OUT": report, "FAKE_CHECK_STATUS": "1"})
                self.assert_code(result, code)
        self.assertEqual(list(self.external.iterdir()), [])

    def test_bad_name_and_location(self) -> None:
        self.assert_code(self.install("--bits", "4", "--to", "external", "--name", "My Model", ok=False),
                         "ADD-BAD-NAME")
        self.assert_code(self.install("--bits", "4", "--to", "nowhere", ok=False), "ADD-LOCATION")
        self.assert_code(self.install("--bits", "4", "--to", "relative/models", ok=False),
                         "ADD-LOCATION")
        self.assert_code(self.install("--bits", "4", "--to", "/dev/null/models", ok=False),
                         "ADD-FOLDER")

    def test_low_space_stops_unless_allowed(self) -> None:
        low = {"TINYTITAN_FREE_KB_OVERRIDE": "external=10000000"}     # 10 GB
        error = self.assert_code(self.install("--bits", "4", "--to", "external", extra=low, ok=False),
                                 "ADD-DISK-SPACE")
        self.assertIn("10 GB", error["message"])
        self.assertEqual(list(self.external.iterdir()), [])
        self.events(self.install("--bits", "4", "--to", "external", "--allow-low-space", extra=low))

    def test_conversion_failure_is_resumable_and_logged(self) -> None:
        error = self.assert_code(self.install("--bits", "4", "--to", "external", ok=False,
                                              extra={"FAKE_CONVERT_FAIL": "1"}), "ADD-CONVERT")
        self.assertTrue(error["resumable"])
        log = pathlib.Path(error["log"]).read_text()
        self.assertIn("connection reset", log)
        self.assertIn("error ADD-CONVERT", log)
        # The rerun finishes.
        self.assertEqual(self.events(self.install("--bits", "4", "--to", "external"))[-1]["event"], "done")

    def test_install_failure(self) -> None:
        error = self.assert_code(self.install("--bits", "4", "--to", "external", ok=False,
                                              extra={"FAKE_REPACK_FAIL": "1"}), "ADD-INSTALL")
        self.assertFalse(error["resumable"])
        start, end = self.entries()
        self.assertEqual((start["action"], start["result"]), ("add", "started"))
        self.assertEqual((end["op"], end["result"]), (start["op"], "failed"))
        self.assertTrue(end["reason"].startswith("ADD-INSTALL: "), end)

    # --- the model history ----------------------------------------------------

    def entries(self) -> list[dict]:
        if not self.history.exists():
            return []
        return [json.loads(line) for line in self.history.read_text().splitlines()]

    def test_a_run_is_recorded_install_by_install(self) -> None:
        self.install("--bits", "both", "--to", "external", "--name", "my-tune")
        lines = self.entries()
        self.assertEqual([(e["action"], e["result"]) for e in lines],
                         [("add", "started"), ("install", "ok"), ("install", "ok"),
                          ("staging", "deleted"), ("add", "ok")])
        self.assertEqual({e["op"] for e in lines}, {lines[0]["op"]})
        self.assertEqual(lines[0]["repo"], "example/Qwen3.6-35B-A3B-Tune")
        self.assertEqual(lines[0]["bits"], "4 8")
        self.assertEqual(lines[0]["location"], "external")
        for e, w in zip(lines[1:3], (4, 8)):
            dest = self.external / f"my-tune_{w}Bit"
            self.assertEqual((e["path"], e["bits"], e["location"]), (str(dest), w, "external"))
            self.assertEqual(e["manifest_sha256"],
                             hashlib.sha256((dest / "manifest.json").read_bytes()).hexdigest())
            self.assertEqual((e["via"], e["tool"]), ("test", "add_model"))
        self.assertEqual(lines[3]["path"], str(self.tmp / "ext" / "add-model-staging" / "my-tune"))

    def test_kept_staging_and_a_rerun_are_recorded(self) -> None:
        self.install("--bits", "4", "--to", "external", "--keep-staging")
        self.install("--bits", "4", "--to", "external")
        results = [(e["action"], e["result"]) for e in self.entries()]
        self.assertEqual(results[:4], [("add", "started"), ("install", "ok"),
                                       ("staging", "kept"), ("add", "ok")])
        self.assertIn(("install", "skipped"), results[4:])

    def test_a_check_or_dry_run_records_nothing(self) -> None:
        self.run_tool("example/x", "--check-only", "--progress", "json")
        self.install("--bits", "4", "--to", "external", "--dry-run")
        self.assertEqual(self.entries(), [])

    def test_every_code_is_documented(self) -> None:
        codes = set()
        for line in SCRIPT.read_text().splitlines():
            for word in line.replace('"', " ").split():
                if word.startswith("ADD-") and word[4:].replace("-", "").isalpha():
                    codes.add(word.rstrip(")|"))
        self.assertGreater(len(codes), 10)
        headings = {line[4:].strip() for line in DOC.read_text().splitlines()
                    if line.startswith("### ")}
        self.assertEqual(sorted(codes - headings), [])


if __name__ == "__main__":
    unittest.main()
