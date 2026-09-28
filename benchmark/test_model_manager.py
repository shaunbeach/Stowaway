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

import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "model_manager.sh"
BASH = "/bin/bash"   # the factory 3.2, which is what the lint gate holds scripts to

FAKE_REPACK = """#!/bin/sh
# Stand-in for `TinyTitanRepack --verify-install --input-gturbo <dir>`.
[ "$1" = --verify-install ] && [ "$2" = --input-gturbo ] || exit 64
[ -n "$FAKE_VERIFY_FAIL" ] && exit 1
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
            TINYTITAN_MODEL_LOCATIONS=f"internal={self.internal}|tinytitan;t7={self.external}|tinytitan-t7",
            TINYTITAN_ASSUME_YES="1",
            TINYTITAN_SERVER_PATTERN="no-such-process-model-manager-test",
            FAKE_LOG=str(self.log),
        )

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
        self.assertIn("tinytitan-t7", out)

    def test_failed_verify_keeps_the_original(self) -> None:
        src = self.install(self.internal, "qwen3.6_35B_A3B_4Bit")
        result = self.run_tool("move", "qwen3.6", "t7", extra={"FAKE_VERIFY_FAIL": "1"}, ok=False)
        self.assertIn("untouched", result.stderr)
        self.assertTrue((src / "model_weights.bin").exists())
        self.assertEqual(self.receipt_dir(src), str(src))
        self.assertEqual(list(self.external.iterdir()), [])

    def test_move_refuses_without_room_or_onto_an_existing_copy(self) -> None:
        self.install(self.internal, "qwen3.6_35B_A3B_4Bit")
        result = self.run_tool("move", "qwen3.6", "t7", free={"t7": 1000}, ok=False)
        self.assertIn("needs", result.stderr)
        self.install(self.external, "qwen3.6_35B_A3B_4Bit")
        result = self.run_tool("move", "1", "t7", ok=False)
        self.assertIn("already exists", result.stderr)

    def test_ambiguous_and_unknown_names_are_refused(self) -> None:
        self.install(self.internal, "qwen3.6_35B_A3B_4Bit")
        self.install(self.internal, "qwen3.6_35B_A3B_8Bit")
        self.assertIn("more than one", self.run_tool("move", "qwen3.6", ok=False).stderr)
        self.assertIn("no model matches", self.run_tool("move", "llama", ok=False).stderr)
        self.assertIn("no location", self.run_tool("move", "8bit", "moon", ok=False).stderr)

    # --- swap ---------------------------------------------------------------

    def test_swap_moves_the_one_that_fits_first(self) -> None:
        # Only one order fits: the internal drive cannot take B until A has
        # left, while the external one has room for A. Declining at the
        # prompt shows the plan without moving anything.
        self.install(self.internal, "model-a", payload="a" * 60_000)
        self.install(self.external, "model-b", payload="b" * 60_000)
        env = dict(self.env, TINYTITAN_MOVE_MARGIN_KB="0",
                   TINYTITAN_FREE_KB_OVERRIDE=f"internal=100;t7={50 * GIB_KB}")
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
                               free={"internal": 100, "t7": 100}, ok=False)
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
        staging = self.external.parent / "add-model-staging"
        staging.mkdir()
        self.run_tool("clean")
        self.assertFalse(orphan.exists() or partial.exists() or staging.exists())
        self.assertTrue(model.exists() and lock_in_use.exists())

    def test_a_disconnected_drive_is_reported_not_scanned(self) -> None:
        self.install(self.internal, "model-a")
        env = {"TINYTITAN_MODEL_LOCATIONS":
               f"internal={self.internal};gone=/Volumes/no-such-volume-mm-test/models"}
        out = self.run_tool("list", extra=env).stdout
        self.assertIn("gone  /Volumes/no-such-volume-mm-test/models  (drive not connected)", out)


if __name__ == "__main__":
    unittest.main()
