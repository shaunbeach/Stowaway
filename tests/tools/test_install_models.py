"""tools/install_models.sh reports a failed repack as a failure.

The script has no `set -e`, so each install has to pass its own status on. Most
did not: a TinyTitanRepack that failed was followed by `return 0`, and the
caller was told the model was installed.

Run from a copy of the script in a temporary checkout, with a fake
TinyTitanRepack, a fake Python and ready-made snapshots. No network, no model.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "install_models.sh"
BASH = "/bin/bash"

FAKE_REPACK = """#!/bin/bash
echo "$*" >> "$FAKE_LOG"
out=""
while [[ $# -gt 0 ]]; do [[ "$1" == --output ]] && out="$2"; shift; done
if [[ -n "$FAKE_FAIL" && "$out" == *$FAKE_FAIL ]]; then echo "repack failed" >&2; exit 3; fi
if [[ -n "$out" ]]; then mkdir -p "$out"; fi
"""

# Answers the size probe of the Ornith draft head, and fetches nothing.
FAKE_CURL = """#!/bin/bash
echo "Content-Length: 4"
"""

CATALOGUE = [line.strip().strip('"').split("|")
             for line in re.search(r"^CATALOGUE=\((.*?)^\)", SCRIPT.read_text(), re.S | re.M)
             .group(1).splitlines() if line.strip().startswith('"')]


class InstallModelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="install-models-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        tools = self.root / "tools"
        (tools / "lib").mkdir(parents=True)
        for name in ("install_models.sh", "tinytitan_models.sh", "lib/python.sh"):
            shutil.copy(ROOT / "tools" / name, tools / name)
        self.models = self.root / "models"
        self.log = self.root / "repack.log"
        self.executable("bin/TinyTitanRepack", FAKE_REPACK)
        self.executable("path/curl", FAKE_CURL)
        # Every snapshot is already converted, so no converter runs.
        snapshots = ["qwen38-mtp-affine", "qwen36-mtp-affine", "ornith-mtp-affine"]
        for width in (4, 8):
            snapshots += [f"{p}-affine-{width}bit" for p in
                          ("qwen38", "groot65", "agentworld", "katcoder", "groot19", "qwen36",
                           "ornith15", "qwen35-2b", "qwen35-4b", "qwen35-9b")]
        for name in snapshots:
            snapshot = self.root / ".build" / name
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}")
            (snapshot / "model.safetensors.index.json").write_text("{}")
        source = self.root / ".build" / "ornith-mtp-src"
        source.mkdir()
        for name in ("config.json", "model.safetensors.index.json", "model-00016-of-00016.safetensors"):
            (source / name).write_text("four")

    def executable(self, name: str, body: str) -> None:
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(body)
        path.chmod(0o755)

    def run_script(self, *arguments: str, fail: str = "") -> subprocess.CompletedProcess:
        environment = {
            "HOME": str(self.root / "home"), "PATH": f"{self.root / 'path'}:/usr/bin:/bin",
            "TINYTITAN_BIN_DIR": str(self.root / "bin"), "TINYTITAN_MODELS_DIR": str(self.models),
            "TINYTITAN_PYTHON": "/usr/bin/false", "FAKE_LOG": str(self.log), "FAKE_FAIL": fail,
        }
        return subprocess.run([BASH, str(self.root / "tools/install_models.sh"), *arguments],
                              cwd=self.root, env=environment, capture_output=True, text=True, timeout=60)

    def test_the_catalogue_was_read(self) -> None:
        self.assertGreater(len(CATALOGUE), 20)

    def test_a_failed_repack_fails_the_install_of_every_model(self) -> None:
        for name, directory, *_ in CATALOGUE:
            with self.subTest(model=name):
                self.log.write_text("")
                result = self.run_script(name, fail=directory)
                self.assertIn(directory, self.log.read_text(), "the repack never ran")
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_a_repack_that_works_succeeds_for_every_model(self) -> None:
        for name, directory, *_ in CATALOGUE:
            with self.subTest(model=name):
                result = self.run_script(name)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue((self.models / directory).is_dir())

    def test_both_stops_at_the_width_that_failed(self) -> None:
        result = self.run_script("qwen36", "both", fail="qwen3.6_35B_A3B_4Bit")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("8Bit", self.log.read_text())

    def test_all_carries_on_past_a_failure_and_names_it(self) -> None:
        for width, failing in (("4", "katcoder"), ("8", "katcoder-8bit")):
            with self.subTest(width=width):
                rows = [row for row in CATALOGUE if row[2] == width]
                directory = next(row[1] for row in rows if row[0] == failing)
                result = self.run_script(f"--all-{width}bit", fail=directory)
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"not installed: {failing}\n", result.stderr)
                for row in rows:
                    self.assertEqual((self.models / row[1]).is_dir(), row[0] != failing, row[0])

    def test_all_succeeds_when_every_install_does(self) -> None:
        for width in ("4", "8"):
            with self.subTest(width=width):
                result = self.run_script(f"--all-{width}bit")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
