"""tools/model_manager.sh against fake drives, under the system bash.

Two temporary folders stand in for the internal drive and an external one, and
a fake TinyTitanRepack re-issues receipts the way the real one does (binding
`modelDirectoryPath` to the folder it was run on). What is pinned is what a
person relies on: a move leaves exactly one verified copy, a failed verify
leaves the original untouched, a swap picks the order that fits, and delete
and clean remove only what they name.

No model is loaded and no real server can be touched: the process pattern is
pointed at a name nothing runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import signal
import subprocess
import tempfile
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "model_manager.sh"
BASH = "/bin/bash"   # the factory 3.2, which is what the lint gate holds scripts to

FAKE_REPACK = """#!/bin/sh
# Stand-in for `TinyTitanRepack --verify-install --input-gturbo <dir>`.
[ "$1" = --verify-install ] && [ "$2" = --input-gturbo ] || exit 64
[ -n "$FAKE_VERIFY_FAIL" ] && exit 1
[ -n "$FAKE_VERIFY_SLEEP" ] && { touch "$FAKE_LOG.verifying"; sleep "$FAKE_VERIFY_SLEEP"; }
[ -f "$3/manifest.json" ] || exit 2
printf '{"modelDirectoryPath":"%s"}' "$(echo "$3" | sed 's#/#\\\\/#g')" > "$3/verified-install.json"
echo "verified $3" >> "$FAKE_LOG"
"""

GIB_KB = 1024 * 1024


class ModelManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="model-manager-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.internal = self.tmp / "internal" / "models"
        self.external = self.tmp / "ext" / "models"
        self.internal.mkdir(parents=True)
        self.external.mkdir(parents=True)
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        repack = bin_dir / "TinyTitanRepack"
        repack.write_text(FAKE_REPACK)
        repack.chmod(0o755)
        self.log = self.tmp / "repack.log"
        self.env = dict(
            os.environ,
            TINYTITAN_BIN_DIR=str(bin_dir),
            TINYTITAN_MODEL_LOCATIONS=f"internal={self.internal}|tinytitan;external={self.external}|tinytitan-external",
            TINYTITAN_ASSUME_YES="1",
            TINYTITAN_SERVER_PATTERN="no-such-process-model-manager-test",
            FAKE_LOG=str(self.log),
            # Never the person's own history.
            TINYTITAN_MODEL_LOG=str(self.tmp / "model-log.jsonl"),
            TINYTITAN_LOG_VIA="test",
        )
        self.history = self.tmp / "model-log.jsonl"

    def install(self, where: pathlib.Path, name: str, payload: str = "weights") -> pathlib.Path:
        model = where / name
        (model / "packed_experts").mkdir(parents=True)
        (model / "manifest.json").write_text("{}")
        (model / "model_weights.bin").write_text(payload)
        (model / "packed_experts" / "layer_0.bin").write_text(payload * 3)
        (model / "verified-install.json").write_text(
            json.dumps({"modelDirectoryPath": str(model)}))
        return model

    def run_tool(self, *args: str, free: dict | None = None, extra: dict | None = None,
                 ok: bool = True) -> subprocess.CompletedProcess:
        env = dict(self.env)
        if free:
            env["TINYTITAN_FREE_KB_OVERRIDE"] = ";".join(f"{k}={v}" for k, v in free.items())
        env.update(extra or {})
        result = subprocess.run([BASH, str(SCRIPT), *args], env=env, text=True,
                                capture_output=True, stdin=subprocess.DEVNULL)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def entries(self) -> list[dict]:
        if not self.history.exists():
            return []
        return [json.loads(line) for line in self.history.read_text().splitlines()]

    @staticmethod
    def sha(model: pathlib.Path) -> str:
        return hashlib.sha256((model / "manifest.json").read_bytes()).hexdigest()

    def receipt_dir(self, model: pathlib.Path) -> str:
        return json.loads((model / "verified-install.json").read_text())["modelDirectoryPath"]

    # --- list ---------------------------------------------------------------

    def test_list_shows_state_and_leftovers(self) -> None:
        self.install(self.internal, "kat-coder-v2.5_35B_A3B_4Bit")
        moved = self.install(self.external, "qwen3.6_35B_A3B_4Bit")
        (moved / "verified-install.json").write_text(
            json.dumps({"modelDirectoryPath": "/somewhere/else"}))
        (self.external / "ornith.install.lock").touch()          # orphan
        (self.external / ".kat.moving").mkdir()                  # interrupted move
        out = self.run_tool("list").stdout
        self.assertIn("kat-coder-v2.5_35B_A3B_4Bit", out)
        self.assertRegex(out, r"qwen3\.6_35B_A3B_4Bit .* moved: run verify")
        self.assertRegex(out, r"kat-coder.* ready")
        self.assertIn("ornith.install.lock", out)
        self.assertIn(".kat.moving", out)

    # --- move ---------------------------------------------------------------

    def test_move_leaves_one_verified_copy(self) -> None:
        src = self.install(self.internal, "kat-coder-v2.5_35B_A3B_4Bit")
        (self.internal / "kat-coder-v2.5_35B_A3B_4Bit.install.lock").touch()
        out = self.run_tool("move", "katcoder").stdout      # loose name, only other location
        dest = self.external / "kat-coder-v2.5_35B_A3B_4Bit"
        self.assertFalse(src.exists())
        self.assertFalse((self.internal / "kat-coder-v2.5_35B_A3B_4Bit.install.lock").exists())
        self.assertEqual((dest / "packed_experts" / "layer_0.bin").read_text(), "weights" * 3)
        self.assertEqual(self.receipt_dir(dest), str(dest))
        self.assertFalse(any(p.name.endswith(".moving") for p in self.external.iterdir()))
        self.assertIn("tinytitan-external", out)

    def test_failed_verify_keeps_the_original(self) -> None:
        src = self.install(self.internal, "qwen3.6_35B_A3B_4Bit")
        result = self.run_tool("move", "qwen3.6", "external", extra={"FAKE_VERIFY_FAIL": "1"}, ok=False)
        self.assertIn("untouched", result.stderr)
        self.assertTrue((src / "model_weights.bin").exists())
        self.assertEqual(self.receipt_dir(src), str(src))
        self.assertEqual(list(self.external.iterdir()), [])

    def test_move_refuses_without_room_or_onto_an_existing_copy(self) -> None:
        self.install(self.internal, "qwen3.6_35B_A3B_4Bit")
        result = self.run_tool("move", "qwen3.6", "external", free={"external": 1000}, ok=False)
        self.assertIn("needs", result.stderr)
        self.install(self.external, "qwen3.6_35B_A3B_4Bit")
        result = self.run_tool("move", "1", "external", ok=False)
        self.assertIn("already exists", result.stderr)

    def test_ambiguous_and_unknown_names_are_refused(self) -> None:
        self.install(self.internal, "qwen3.6_35B_A3B_4Bit")
        self.install(self.internal, "qwen3.6_35B_A3B_8Bit")
        self.assertIn("more than one", self.run_tool("move", "qwen3.6", ok=False).stderr)
        self.assertIn("no model matches", self.run_tool("move", "llama", ok=False).stderr)
        self.assertIn("no location", self.run_tool("move", "8bit", "moon", ok=False).stderr)

    def ctrl_c_during(self, ready, extra: dict) -> subprocess.CompletedProcess:
        """Start a move, wait for `ready()`, then Ctrl+C it as a terminal does:
        SIGINT to the whole foreground process group, `cp` included."""
        env = dict(self.env, **extra)
        proc = subprocess.Popen([BASH, str(SCRIPT), "move", "model-a", "external"], env=env,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        deadline = time.time() + 20
        while not ready() and time.time() < deadline:
            time.sleep(0.1)
        self.assertTrue(ready(), "the move never reached the point to interrupt")
        os.killpg(proc.pid, signal.SIGINT)
        out, _ = proc.communicate(timeout=30)
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, "")

    def test_ctrl_c_during_the_copy_stops_it(self) -> None:
        # A `cp` that takes long enough to be interrupted. It reports when
        # started, and a TERM (which the script sends) ends it at once.
        shim_dir = self.tmp / "shim"
        shim_dir.mkdir()
        started = self.tmp / "cp-started"
        (shim_dir / "cp").write_text(
            f"#!/bin/sh\ntouch {started}\nsleep 60 >/dev/null 2>&1 &\n"
            "trap 'kill $! 2>/dev/null; exit 143' TERM\nwait\nexec /bin/cp \"$@\"\n")
        (shim_dir / "cp").chmod(0o755)
        src = self.install(self.internal, "model-a")
        marker = self.external / ".model-a.moving.pid"
        result = self.ctrl_c_during(
            lambda: started.exists() and marker.exists() and len(marker.read_text().split()) == 2,
            {"PATH": f"{shim_dir}:{os.environ['PATH']}"})
        self.assertEqual(result.returncode, 130, result.stdout)
        self.assertIn("Cancelled", result.stdout)
        self.assertTrue((src / "model_weights.bin").exists())
        self.assertEqual(list(self.external.iterdir()), [])
        pids = subprocess.run(["pgrep", "-f", str(shim_dir)], capture_output=True, text=True).stdout
        self.assertEqual(pids.strip(), "", "the copy kept running after Ctrl+C")

    def test_ctrl_c_during_verify_removes_the_unverified_copy(self) -> None:
        src = self.install(self.internal, "model-a")
        verifying = pathlib.Path(str(self.log) + ".verifying")
        result = self.ctrl_c_during(verifying.exists, {"FAKE_VERIFY_SLEEP": "30"})
        self.assertEqual(result.returncode, 130, result.stdout)
        self.assertTrue((src / "model_weights.bin").exists())
        self.assertFalse((self.external / "model-a").exists())
        self.assertEqual(self.receipt_dir(src), str(src))

    # --- swap ---------------------------------------------------------------

    def test_swap_moves_the_one_that_fits_first(self) -> None:
        # Only one order fits: the internal drive cannot take B until A has
        # left, while the external one has room for A. Declining at the
        # prompt shows the plan without moving anything.
        self.install(self.internal, "model-a", payload="a" * 60_000)
        self.install(self.external, "model-b", payload="b" * 60_000)
        env = dict(self.env, TINYTITAN_MOVE_MARGIN_KB="0",
                   TINYTITAN_FREE_KB_OVERRIDE=f"internal=100;external={50 * GIB_KB}")
        env.pop("TINYTITAN_ASSUME_YES")
        for order in (("model-b", "model-a"), ("model-a", "model-b")):
            result = subprocess.run([BASH, str(SCRIPT), "swap", *order], env=env, text=True,
                                    input="n\n", capture_output=True)
            with self.subTest(order=order):
                self.assertIn("model-a moves first", result.stdout)
        self.assertTrue((self.internal / "model-a").exists())

    def test_swap_exchanges_the_two(self) -> None:
        a = self.install(self.internal, "model-a")
        b = self.install(self.external, "model-b")
        self.run_tool("swap", "model-a", "model-b", extra={"TINYTITAN_MOVE_MARGIN_KB": "0"})
        self.assertFalse(a.exists() or b.exists())
        self.assertEqual(self.receipt_dir(self.external / "model-a"), str(self.external / "model-a"))
        self.assertEqual(self.receipt_dir(self.internal / "model-b"), str(self.internal / "model-b"))

    def test_swap_refuses_when_no_order_fits(self) -> None:
        a = self.install(self.internal, "model-a")
        b = self.install(self.external, "model-b")
        result = self.run_tool("swap", "model-a", "model-b",
                               free={"internal": 100, "external": 100}, ok=False)
        self.assertIn("not enough room", result.stderr)
        self.assertTrue(a.exists() and b.exists())

    def test_swap_needs_two_locations(self) -> None:
        self.install(self.internal, "model-a")
        self.install(self.internal, "model-b")
        self.assertIn("nothing to swap", self.run_tool("swap", "model-a", "model-b", ok=False).stderr)

    # --- delete, verify, clean ----------------------------------------------

    def test_delete_removes_only_that_model(self) -> None:
        keep = self.install(self.internal, "model-a")
        gone = self.install(self.internal, "model-b")
        self.run_tool("delete", "model-b")
        self.assertFalse(gone.exists())
        self.assertTrue(keep.exists())

    def test_delete_requires_the_typed_name(self) -> None:
        model = self.install(self.internal, "model-a")
        env = dict(self.env)
        env.pop("TINYTITAN_ASSUME_YES")
        result = subprocess.run([BASH, str(SCRIPT), "delete", "model-a"], env=env, text=True,
                                input="model-b\n", capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(model.exists())

    def test_verify_rebinds_a_moved_model(self) -> None:
        model = self.install(self.internal, "model-a")
        (model / "verified-install.json").write_text(json.dumps({"modelDirectoryPath": "/old"}))
        self.run_tool("verify", "model-a")
        self.assertEqual(self.receipt_dir(model), str(model))

    def test_clean_removes_leftovers_and_nothing_else(self) -> None:
        model = self.install(self.external, "model-a")
        lock_in_use = self.external / "model-a.install.lock"
        lock_in_use.touch()
        orphan = self.external / "gone.install.lock"
        orphan.touch()
        partial = self.external / ".model-b.moving"
        partial.mkdir()
        staging = self.external.parent / "add-model-staging" / "some-model"
        staging.mkdir(parents=True)
        self.run_tool("clean")
        self.assertFalse(orphan.exists() or partial.exists() or staging.exists())
        self.assertTrue(model.exists() and lock_in_use.exists())

    def test_clean_leaves_a_running_install_and_move_alone(self) -> None:
        # The regression: `clean` in one window deleted the staging folder a
        # conversion in another window was downloading into. A marker naming
        # a live process protects it; one naming a dead process does not.
        dead_pid = subprocess.Popen(["/usr/bin/true"])
        dead_pid.wait()
        root = self.external.parent / "add-model-staging"
        running = root / "running-model"
        (running / "shards").mkdir(parents=True)
        (running / ".in-use").write_text(f"{os.getpid()}\n")
        stale = root / "killed-model"
        stale.mkdir()
        (stale / ".in-use").write_text(f"{dead_pid.pid}\n")
        moving = self.external / ".model-a.moving"
        moving.mkdir()
        (self.external / ".model-a.moving.pid").write_text(f"{os.getpid()}\n")
        stale_marker = self.external / ".gone.moving.pid"
        stale_marker.write_text(f"{dead_pid.pid}\n")

        listing = self.run_tool("list").stdout
        self.assertIn("In progress", listing)
        self.run_tool("clean")
        self.assertTrue((running / "shards").is_dir())
        self.assertTrue(moving.is_dir())
        self.assertFalse(stale.exists())
        self.assertFalse(stale_marker.exists())

    def test_a_move_in_progress_is_not_restarted_over(self) -> None:
        self.install(self.internal, "model-a")
        (self.external / ".model-a.moving").mkdir()
        (self.external / ".model-a.moving.pid").write_text(f"{os.getpid()}\n")
        result = self.run_tool("move", "model-a", "external", ok=False)
        self.assertIn("in progress", result.stderr)
        self.assertTrue((self.internal / "model-a").exists())

    def test_a_finished_move_leaves_no_marker(self) -> None:
        self.install(self.internal, "model-a")
        self.run_tool("move", "model-a", "external")
        self.assertEqual(sorted(p.name for p in self.external.iterdir()), ["model-a"])

    def test_a_disconnected_drive_is_reported_not_scanned(self) -> None:
        self.install(self.internal, "model-a")
        env = {"TINYTITAN_MODEL_LOCATIONS":
               f"internal={self.internal};gone=/Volumes/no-such-volume-mm-test/models"}
        out = self.run_tool("list", extra=env).stdout
        self.assertIn("gone  /Volumes/no-such-volume-mm-test/models  (drive not connected)", out)

    # --- the model history ----------------------------------------------------

    def test_move_is_recorded_with_where_from_and_the_manifest(self) -> None:
        src = self.install(self.internal, "model-a")
        sha = self.sha(src)
        self.run_tool("move", "model-a", "external")
        start, end = self.entries()
        self.assertEqual((start["action"], start["result"]), ("move", "started"))
        self.assertEqual((end["action"], end["result"]), ("move", "ok"))
        self.assertEqual(start["op"], end["op"])
        self.assertEqual(end["path"], str(self.external / "model-a"))
        self.assertEqual(end["from_path"], str(src))
        self.assertEqual((end["from"], end["to"], end["location"]), ("internal", "external", "external"))
        self.assertEqual(end["manifest_sha256"], sha)
        self.assertEqual(start["manifest_sha256"], sha)
        self.assertEqual(end["via"], "test")
        self.assertEqual(end["tool"], "model_manager")
        self.assertIsInstance(end["size_gb"], float)

    def test_a_failed_move_is_recorded_with_its_reason(self) -> None:
        self.install(self.internal, "model-a")
        self.run_tool("move", "model-a", "external", extra={"FAKE_VERIFY_FAIL": "1"}, ok=False)
        start, end = self.entries()
        self.assertEqual(end["op"], start["op"])
        self.assertEqual(end["result"], "failed")
        self.assertIn("did not verify", end["reason"])

    def test_a_cancelled_move_is_recorded_as_cancelled(self) -> None:
        self.install(self.internal, "model-a")
        verifying = pathlib.Path(str(self.log) + ".verifying")
        self.ctrl_c_during(verifying.exists, {"FAKE_VERIFY_SLEEP": "30"})
        start, end = self.entries()
        self.assertEqual((end["op"], end["result"]), (start["op"], "cancelled"))
        self.assertIn("untouched", end["reason"])

    def test_a_refused_move_records_nothing(self) -> None:
        self.install(self.internal, "model-a")
        self.run_tool("move", "model-a", "external", free={"external": 1000}, ok=False)
        self.assertEqual(self.entries(), [])

    def test_swap_is_one_operation_holding_both_moves(self) -> None:
        self.install(self.internal, "model-a")
        self.install(self.external, "model-b")
        self.run_tool("swap", "model-a", "model-b", extra={"TINYTITAN_MOVE_MARGIN_KB": "0"})
        lines = self.entries()
        self.assertEqual([(e["action"], e["result"]) for e in lines],
                         [("swap", "started"), ("move", "started"), ("move", "ok"),
                          ("move", "started"), ("move", "ok"), ("swap", "ok")])
        swap_op = lines[0]["op"]
        self.assertEqual(lines[-1]["op"], swap_op)
        for e in lines[1:5]:
            self.assertEqual(e["parent"], swap_op)
        self.assertNotIn("parent", lines[-1])

    def test_a_half_done_swap_closes_the_second_move_and_the_swap(self) -> None:
        self.install(self.internal, "model-a")
        self.install(self.external, "model-b")
        # The first move verifies; every verify after it fails, so the second
        # move stops part way.
        shim = self.tmp / "bin" / "TinyTitanRepack"
        shim.write_text(shim.read_text().replace(
            '[ -n "$FAKE_VERIFY_FAIL" ] && exit 1',
            '[ -f "$FAKE_LOG" ] && grep -q verified "$FAKE_LOG" && exit 1'))
        self.run_tool("swap", "model-a", "model-b", extra={"TINYTITAN_MOVE_MARGIN_KB": "0"}, ok=False)
        lines = self.entries()
        self.assertEqual([(e["action"], e["result"]) for e in lines],
                         [("swap", "started"), ("move", "started"), ("move", "ok"),
                          ("move", "started"), ("move", "failed"), ("swap", "failed")])
        self.assertIn("did not", lines[-1]["reason"])

    def test_delete_records_the_manifest_it_removed(self) -> None:
        model = self.install(self.internal, "model-a")
        sha = self.sha(model)
        self.run_tool("delete", "model-a")
        (line,) = self.entries()
        self.assertEqual((line["action"], line["result"]), ("delete", "ok"))
        self.assertEqual((line["path"], line["manifest_sha256"]), (str(model), sha))
        self.assertNotIn("op", line)

    def test_a_declined_delete_records_nothing(self) -> None:
        self.install(self.internal, "model-a")
        env = dict(self.env)
        env.pop("TINYTITAN_ASSUME_YES")
        subprocess.run([BASH, str(SCRIPT), "delete", "model-a"], env=env, text=True,
                       input="nope\n", capture_output=True)
        self.assertEqual(self.entries(), [])

    def test_verify_and_clean_are_recorded(self) -> None:
        model = self.install(self.internal, "model-a")
        (self.external / "gone.install.lock").touch()
        self.run_tool("verify", "model-a")
        self.run_tool("clean")
        verify, clean = self.entries()
        self.assertEqual((verify["action"], verify["result"], verify["path"]),
                         ("verify", "ok", str(model)))
        self.assertEqual((clean["action"], clean["result"], clean["path"]),
                         ("clean", "ok", str(self.external / "gone.install.lock")))

    def test_check_starts_from_a_baseline_then_finds_changes_by_hand(self) -> None:
        a = self.install(self.internal, "model-a")
        b = self.install(self.external, "model-b")
        c = self.install(self.external, "model-c")
        out = self.run_tool("check").stdout
        self.assertIn("starting point", out)
        self.assertEqual(sorted((e["result"], e["model"]) for e in self.entries()),
                         [("baseline", "model-a"), ("baseline", "model-b"), ("baseline", "model-c")])
        self.assertIn("match", self.run_tool("check").stdout)
        # By hand: one deleted, one appears, one overwritten by another build.
        old_c = self.sha(c)
        shutil.rmtree(b)
        self.install(self.internal, "model-d")
        (c / "manifest.json").write_text('{"modelID": "other"}')
        out = self.run_tool("check").stdout
        self.assertIn("missing", out)
        self.assertIn("new", out)
        self.assertIn("changed", out)
        found = {e["result"]: e for e in self.entries()[3:]}
        self.assertEqual(set(found), {"missing", "new", "changed"})
        self.assertEqual(found["missing"]["path"], str(b))
        self.assertEqual(found["missing"]["location"], "external")
        self.assertEqual(found["new"]["path"], str(self.internal / "model-d"))
        self.assertEqual(found["changed"]["recorded_sha256"], old_c)
        self.assertEqual(found["changed"]["manifest_sha256"], self.sha(c))
        self.assertEqual(found["changed"]["model_id"], "other")
        # Recorded once: the next check agrees with the drives again.
        self.assertIn("match", self.run_tool("check").stdout)
        self.assertTrue(a.exists())

    def test_check_follows_the_tools_own_moves_and_deletes(self) -> None:
        self.install(self.internal, "model-a")
        self.install(self.internal, "model-b")
        self.run_tool("check")
        self.run_tool("move", "model-a", "external")
        self.run_tool("delete", "model-b")
        self.assertIn("match", self.run_tool("check").stdout)

    def test_check_leaves_a_disconnected_drive_alone(self) -> None:
        self.install(self.internal, "model-a")
        self.install(self.external, "model-b")
        self.run_tool("check")
        env = {"TINYTITAN_MODEL_LOCATIONS":
               f"internal={self.internal};external=/Volumes/no-such-volume-mm-test/models"}
        # model-b's drive is "not connected" under that spelling: not missing.
        out = self.run_tool("check", extra=env).stdout
        self.assertIn("Not checked (not connected): external", out)
        self.assertNotIn("missing", out)

    def test_log_shows_one_line_per_operation_and_takes_notes(self) -> None:
        self.install(self.internal, "model-a")
        self.run_tool("move", "model-a", "external")
        self.run_tool("log", "note", "deleted", "the", "Q3_K_XL", "gguf", "by", "hand")
        out = self.run_tool("log").stdout
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 2, out)
        self.assertRegex(lines[0], r"move\s+ok\s+model-a  internal -> external")
        self.assertIn("deleted the Q3_K_XL gguf by hand", lines[1])
        self.assertEqual(len(self.run_tool("log", "--all").stdout.strip().splitlines()), 3)

    def test_an_operation_cut_off_shows_with_no_end(self) -> None:
        self.history.write_text(json.dumps(
            {"time": "2026-12-01T10:00:00-0800", "action": "move", "result": "started",
             "op": "x", "model": "model-a", "from": "internal", "to": "external"}) + "\n")
        self.assertIn("NO END", self.run_tool("log").stdout)

    def test_an_unwritable_history_warns_and_the_work_goes_on(self) -> None:
        self.install(self.internal, "model-a")
        result = self.run_tool("move", "model-a", "external",
                               extra={"TINYTITAN_MODEL_LOG": "/dev/null/no/model-log.jsonl"})
        self.assertIn("could not write the model history", result.stderr)
        self.assertEqual(result.stderr.count("could not write"), 1)
        self.assertTrue((self.external / "model-a" / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
