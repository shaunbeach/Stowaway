"""The launcher's `--ram` rule: five eighths of physical memory, warned not capped.

`--ram` is a target for the whole server process, and the rule belongs to the
launcher as a recommendation rather than a limit: a larger target is warned
about in red and passed on, because the machine is the operator's. These tests
pin the arithmetic (five eighths, floored to a tenth of a GB, which is what
`--ram` takes: 10 GB on a 16 GB Mac) and both sides of the boundary.

The dry run needs a real install to name. It is found where the launcher looks
(`TINYTITAN_MODELS_DIR`, else the checkout's `models/`), falling back to
`~/.tinytitan/models`, where Stowaway keeps its installs.

`TINYTITAN_PHYSICAL_RAM_BYTES` is the launcher's seam for exactly this: the mapping
has to be checkable on a machine of any size.

Run from this directory, like the other benchmark tests:

    cd benchmark && python3 -m unittest test_launcher_ram -v
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "tools/server_launcher.sh"
SERVER = ROOT / ".build/release/TinyTitanServer"


def models_dir() -> pathlib.Path:
    named = os.environ.get("TINYTITAN_MODELS_DIR")
    if named:
        return pathlib.Path(named)
    checkout = ROOT / "models"
    if any(checkout.glob("*/manifest.json")):
        return checkout
    return pathlib.Path.home() / ".tinytitan/models"


MODELS = models_dir()

# Installed memory in bytes, and the launcher's rule for it: five eighths,
# floored to a tenth. 18 GB is there for the tenth (11.25 -> 11.2).
MACHINES = {
    8 * 2**30: "5",
    16 * 2**30: "10",
    18 * 2**30: "11.2",
    24 * 2**30: "15",
    32 * 2**30: "20",
    64 * 2**30: "40",
}


def installed_model() -> str | None:
    """The first served id under models/, or None when nothing is installed.

    The launcher's dry run needs a model that is really there — its catalog is
    the only place a served id comes from — and this test has to be runnable on
    a checkout whose models/ is empty.
    """
    if not SERVER.is_file():
        return None
    try:
        listing = subprocess.run(
            [str(SERVER), "--catalog", "--models-dir", str(MODELS)],
            text=True, capture_output=True, check=True, timeout=120,
        ).stdout
        models = json.loads(listing)["models"]
    except Exception:
        return None
    return models[0]["id"] if models else None


def dry_run(*args: str, physical_bytes: int) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["TINYTITAN_PHYSICAL_RAM_BYTES"] = str(physical_bytes)
    environment["TINYTITAN_MODELS_DIR"] = str(MODELS)
    return subprocess.run(
        ["bash", str(LAUNCHER), "--client", "server", *args, "--dry-run"],
        text=True, capture_output=True, check=False, env=environment,
    )


class RamRuleTests(unittest.TestCase):
    def setUp(self) -> None:
        model = installed_model()
        if model is None:
            self.skipTest(f"no install under {MODELS} or no built server to list one")
        self.model = model

    def test_rule_is_five_eighths_rounded_down(self) -> None:
        for memory, expected in MACHINES.items():
            with self.subTest(memory_gb=memory // 2**30):
                run = dry_run("--model", self.model, physical_bytes=memory)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(
                    f"RAM: model default (measured; 5/8 of this Mac is {expected} GB)",
                    run.stdout,
                )

    def test_at_the_rule_is_silent_and_above_it_warns(self) -> None:
        # 10 is the README's own suggestion for a 16 GB Mac, so it must be
        # silent there; a tenth more is over.
        memory = 16 * 2**30
        at_rule = dry_run("--model", self.model, "--ram", "10", physical_bytes=memory)
        self.assertEqual(at_rule.returncode, 0, at_rule.stderr)
        self.assertNotIn("WARNING", at_rule.stderr)
        self.assertIn("--ram-budget 10G", at_rule.stdout)

        above = dry_run("--model", self.model, "--ram", "10.1", physical_bytes=memory)
        self.assertEqual(above.returncode, 0, above.stderr)
        self.assertIn("WARNING: the server would hold about 10.1 GB", above.stderr)
        self.assertIn("5/8 of this Mac's 16 GB", above.stderr)
        self.assertIn("Starting anyway with 10.1 GB", above.stderr)
        # Warned, not capped: the requested size is what the server is given.
        self.assertIn("--ram-budget 10.1G", above.stdout)
        self.assertIn("over 5/8 of this Mac's RAM", above.stdout)

    def test_default_path_warns_about_nothing(self) -> None:
        run = dry_run("--model", self.model, physical_bytes=16 * 2**30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertNotIn("WARNING", run.stderr)
        self.assertNotIn("--ram-budget", run.stdout)

    def test_unreadable_memory_means_no_rule(self) -> None:
        # No rule, so nothing to warn about even for a large explicit size…
        run = dry_run("--model", self.model, "--ram", "32", physical_bytes=0)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertNotIn("WARNING", run.stderr)
        self.assertNotIn("5/8 of this Mac", run.stdout)
        self.assertIn("--ram-budget 32G", run.stdout)
        # …and the default's note claims no fraction either.
        default = dry_run("--model", self.model, physical_bytes=0)
        self.assertIn("RAM: model default (measured) |", default.stdout)

    def test_boundary_scales_with_the_machine(self) -> None:
        # The rule is 5 GB on an 8 GB Mac and 10 on 16, so 6 is over it on
        # the small one and well under it on the larger.
        small = dry_run("--model", self.model, "--ram", "6", physical_bytes=8 * 2**30)
        self.assertEqual(small.returncode, 0, small.stderr)
        self.assertIn("WARNING: the server would hold about 6 GB", small.stderr)
        self.assertIn("--ram-budget 6G", small.stdout)

        large = dry_run("--model", self.model, "--ram", "6", physical_bytes=16 * 2**30)
        self.assertEqual(large.returncode, 0, large.stderr)
        self.assertNotIn("WARNING", large.stderr)
        self.assertIn("--ram-budget 6G", large.stdout)

    def test_targets_no_install_can_meet_are_refused(self) -> None:
        # The launcher takes GB from 1, whole or with one decimal; each model's
        # real floor is the server's to check, with that model's number. What
        # it turns away is what no install can meet or `--ram` cannot say.
        for ram in ("0", "0.5", "0.9", "2.55", "lots"):
            with self.subTest(placement="flag", ram=ram):
                run = dry_run("--model", self.model, "--ram", ram,
                              physical_bytes=16 * 2**30)
                self.assertEqual(run.returncode, 2, run.stdout)
                self.assertIn("unknown RAM target", run.stderr)
                self.assertNotIn("--ram-budget", run.stdout)
        # A positional number that cannot be a target is refused too, rather
        # than ignored as an unknown word. 1 and 0 are not tested positionally:
        # they are thinking levels ("on", "off") and are read as those first.
        for ram in ("0.5", "2.55", "2.55G"):
            with self.subTest(placement="positional", ram=ram):
                run = dry_run("--model", self.model, ram,
                              physical_bytes=16 * 2**30)
                self.assertEqual(run.returncode, 2, run.stdout)
                self.assertIn("unknown RAM target", run.stderr)
                self.assertNotIn("--ram-budget", run.stdout)
        # And a valid positional target is taken, with or without "G".
        for ram, flag in (("2.5", "--ram-budget 2.5G"), ("7G", "--ram-budget 7G")):
            with self.subTest(placement="positional-ok", ram=ram):
                run = dry_run("--model", self.model, ram, physical_bytes=16 * 2**30)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(flag, run.stdout)

if __name__ == "__main__":
    unittest.main()
