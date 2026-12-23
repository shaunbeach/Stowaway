#!/usr/bin/env python3
"""Where the server's log goes when the launcher hands the terminal to a client.

A terminal client (Codex, Claude Code, Qwen Code, OpenCode) draws a
full-screen interface in the launcher's terminal. The server used to write its
per-request lines into that same terminal, so they appeared on top of the
client's prompt. Now, for those clients, the server writes to a log file:
the startup lines are shown once before the client starts, and later lines go
only to the file. A server-only run keeps its log in the terminal.

Claude Code also gets the server's context window in
CLAUDE_CODE_MAX_CONTEXT_TOKENS, because it does not know a local model's id and
would otherwise assume a 1M-token window.

These tests use a fake TinyTitanServer (a tiny HTTP server that prints a line
every 0.1 s) and a fake client, with the catalog given as JSON, so they need
no build and load no model. Run from this directory:

    cd tests/tools && python3 -m unittest test_launcher_client_log -v
"""
from __future__ import annotations

import json
import os
import pathlib
import socket
import subprocess
import tempfile
import textwrap
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "tools/server_launcher.sh"
MODEL_ID = "fake-moe_4-Bit"

FAKE_SERVER = textwrap.dedent("""\
    #!/bin/bash
    port=""; prev=""
    for a in "$@"; do [[ "$prev" == --port ]] && port="$a"; prev="$a"; done
    echo "FAKE startup line"
    echo "FAKE startup warning" >&2
    python3 -c '
    import http.server, json, sys
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": sys.argv[2]}]}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
    ' "$port" "%s" &
    web=$!
    trap 'kill $web; echo "FAKE stopped"; exit 0' TERM INT
    echo "FAKE ready"
    i=0; while :; do sleep 0.1; i=$((i+1)); echo "FAKE request line $i"; done
    """) % MODEL_ID

# Stays until the fake server has written ten more lines to its log. A fixed
# sleep is not enough: a busy CI machine wrote five lines in a second. It gives
# up after 30 seconds, and the test then fails on what the log holds.
FAKE_CLIENT = textwrap.dedent("""\
    #!/bin/bash
    echo "CLIENT window=${CLAUDE_CODE_MAX_CONTEXT_TOKENS-unset}"
    log="${TINYTITAN_SERVER_LOG:-$FAKE_SERVER_LOG}"
    lines() { grep -c "request line" "$log" 2>/dev/null || true; }
    enough=$(( $(lines) + 10 ))
    for _ in $(seq 1 300); do
        [[ "$(lines)" -ge "$enough" ]] && break
        sleep 0.1
    done
    echo "CLIENT done"
    exit 3
    """)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LauncherClientLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.home = self.dir / "home"
        self.home.mkdir()
        bin_dir = self.dir / "bin"
        bin_dir.mkdir()
        server = bin_dir / "TinyTitanServer"
        server.write_text(FAKE_SERVER)
        server.chmod(0o755)
        self.client = self.dir / "client"
        self.client.write_text(FAKE_CLIENT)
        self.client.chmod(0o755)
        model_dir = self.dir / "models" / "fake-moe"
        model_dir.mkdir(parents=True)
        catalog = self.dir / "catalog.json"
        catalog.write_text(json.dumps({"models": [{
            "id": MODEL_ID, "name": "Fake MoE", "family": "qwen36", "quant": 4,
            "backend": "gpu", "path": str(model_dir), "thinking": ["off", "on"],
            "size_gb": 1.0}]}))
        self.port = free_port()
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.home),
            "TINYTITAN_BIN_DIR": str(bin_dir),
            "TINYTITAN_MODELS_DIR": str(self.dir / "models"),
            "TINYTITAN_CATALOG_JSON": str(catalog),
            "CLAUDE": str(self.client),
            "CODEX": str(self.client),
        }
        self.log = self.home / ".tinytitan/logs" / f"server-{self.port}.log"
        self.env["FAKE_SERVER_LOG"] = str(self.log)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def launch(self, client: str, *extra: str,
               env: dict | None = None) -> subprocess.CompletedProcess[str]:
        args = ["/bin/bash", str(LAUNCHER), "--client", client,
                "--model", MODEL_ID, "--answers", "default", "--thinking", "off",
                "--engine", "gpu", "--concurrency", "1",
                "--port", str(self.port), *extra]
        return subprocess.run(args, env={**self.env, **(env or {})},
                              stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=120)

    def client_part(self, output: str) -> str:
        """The terminal output from the client's first line on."""
        start = output.find("CLIENT window=")
        self.assertNotEqual(start, -1, output)
        return output[start:]

    def test_terminal_client_gets_a_quiet_terminal(self) -> None:
        run = self.launch("claude")
        self.assertEqual(run.returncode, 3, run.stdout + run.stderr)
        terminal = run.stdout + run.stderr
        # Startup lines are shown once, before the client takes over...
        self.assertIn("FAKE startup line", terminal)
        self.assertIn("FAKE startup warning", terminal)
        self.assertIn(f"Server log: {self.log}", terminal)
        # ...and nothing from the server is drawn over the client.
        self.assertNotIn("FAKE", self.client_part(run.stdout))
        log = self.log.read_text()
        self.assertIn("FAKE startup warning", log)
        self.assertIn("FAKE stopped", log)
        written = [line for line in log.splitlines() if "request line" in line]
        shown = [line for line in terminal.splitlines() if "request line" in line]
        self.assertGreater(len(written), len(shown) + 5)

    def test_claude_is_told_the_servers_window(self) -> None:
        run = self.launch("claude")
        self.assertIn("CLIENT window=262144", run.stdout)
        run = self.launch("claude", "--context", "131072")
        self.assertIn("CLIENT window=131072", run.stdout)
        run = self.launch("claude",
                          env={"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "200000"})
        self.assertIn("CLIENT window=200000", run.stdout)

    def test_other_clients_are_not_given_claudes_window(self) -> None:
        run = self.launch("codex")
        self.assertIn("CLIENT window=unset", run.stdout)
        self.assertNotIn("FAKE", self.client_part(run.stdout))

    def test_a_restart_keeps_the_previous_log(self) -> None:
        self.launch("claude")
        first = self.log.read_text()
        self.launch("claude")
        self.assertEqual(pathlib.Path(f"{self.log}.1").read_text(), first)

    def test_named_log_file(self) -> None:
        named = self.dir / "elsewhere" / "server.log"
        run = self.launch("claude", env={"TINYTITAN_SERVER_LOG": str(named)})
        self.assertIn(f"Server log: {named}", run.stdout)
        self.assertIn("FAKE stopped", named.read_text())

    def test_server_only_run_keeps_the_log_in_the_terminal(self) -> None:
        run = self.launch("server", "--dry-run")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertNotIn("Server log", run.stdout)
        run = self.launch("claude", "--dry-run")
        self.assertIn(f"Server log: {self.log}", run.stdout)
        self.assertIn("CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144", run.stdout)


if __name__ == "__main__":
    unittest.main()
