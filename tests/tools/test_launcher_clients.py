"""The launcher starts exactly the clients its catalogue names.

The list lives once, in `tools/tinytitan_models.sh` (`TINYTITAN_CLIENTS`). These
tests pin the launcher's help, its menu and its `--client` validation to it, so a
client added to one and not the other fails here.

Run from this directory:

    cd tests/tools && python3 -m unittest test_launcher_clients -v
"""
from __future__ import annotations

import subprocess
import unittest

from launcher_stub import MOE, ROOT, run_launcher


def catalogue() -> list[dict[str, str]]:
    """TINYTITAN_CLIENTS, read by the shell that defines it."""
    listing = subprocess.run(
        ["/bin/bash", "-c", 'source "$1"; printf "%s\\n" "${TINYTITAN_CLIENTS[@]}"',
         "-", str(ROOT / "tools/tinytitan_models.sh")],
        text=True, capture_output=True, check=True).stdout
    keys = ("id", "label", "kind", "binaries")
    return [dict(zip(keys, line.split("|"))) for line in listing.splitlines()]


CLIENTS = catalogue()


class ClientCatalogueTests(unittest.TestCase):
    def test_entries_are_well_formed(self) -> None:
        self.assertTrue(CLIENTS)
        for client in CLIENTS:
            with self.subTest(client=client.get("id")):
                self.assertEqual(set(client), {"id", "label", "kind", "binaries"})
                self.assertTrue(all(client.values()))
                self.assertIn(client["kind"], ("coder", "editor"))
        ids = [client["id"] for client in CLIENTS]
        self.assertEqual(len(ids), len(set(ids)), "duplicate client id")

    def test_help_lists_exactly_the_catalogue(self) -> None:
        run = run_launcher("--help")
        self.assertEqual(run.returncode, 0, run.stderr)
        line = next(line for line in run.stdout.splitlines() if "--client" in line)
        self.assertEqual(line.split()[-1].removeprefix("server|").split("|"),
                         [client["id"] for client in CLIENTS])

    def test_the_menu_numbers_every_client(self) -> None:
        run = run_launcher(stdin="\n", interactive=True)
        self.assertIn("What do you want to launch?", run.stdout)
        for index, client in enumerate(CLIENTS, start=2):
            with self.subTest(client=client["id"]):
                self.assertIn(f"  {index}) {client['label']}", run.stdout)

    def test_an_unknown_client_is_refused_with_the_catalogue(self) -> None:
        run = run_launcher("--client", "not-a-client")
        self.assertEqual(run.returncode, 2)
        self.assertIn("unknown client: not-a-client", run.stderr)
        for client in CLIENTS:
            self.assertIn(client["id"], run.stderr)

    def test_the_launcher_accepts_every_client(self) -> None:
        for client in CLIENTS:
            with self.subTest(client=client["id"]):
                run = run_launcher("--client", client["id"], "--model", MOE)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(f"Client:     {client['label']}", run.stdout)


if __name__ == "__main__":
    unittest.main()
