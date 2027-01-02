"""Launcher forwarding and validation for --gdn-snapshot-bits and asymmetric KV."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from launcher_stub import DENSE, MOE, run_launcher


class LauncherKVAndGDNTests(unittest.TestCase):
    def test_defaults_omit_opt_in_flags(self):
        res = run_launcher("--client", "server", "--model", MOE)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--kv-bits 8", res.stdout)
        self.assertNotIn("--kv-k-bits", res.stdout)
        self.assertNotIn("--kv-v-bits", res.stdout)
        self.assertNotIn("--gdn-snapshot-bits", res.stdout)

    def test_gdn_snapshot_bits_forwarded_and_reported(self):
        res = run_launcher("--client", "server", "--model", MOE,
                           "--gdn-snapshot-bits", "8")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--gdn-snapshot-bits 8", res.stdout)
        self.assertIn("GDN Q8_0", res.stdout)

    def test_asymmetric_kv_k8_v4_forwarded_and_reported(self):
        res = run_launcher("--client", "server", "--model", MOE,
                           "--kv-k-bits", "8", "--kv-v-bits", "4")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--kv-k-bits 8", res.stdout)
        self.assertIn("--kv-v-bits 4", res.stdout)
        self.assertIn("KV K8/V4", res.stdout)

    def test_asymmetric_kv_k16_v8_forwarded_and_reported(self):
        res = run_launcher("--client", "server", "--model", MOE,
                           "--kv-k-bits", "16", "--kv-v-bits", "8")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--kv-k-bits 16", res.stdout)
        self.assertIn("--kv-v-bits 8", res.stdout)
        self.assertIn("KV K16/V8", res.stdout)

    def test_inkling_k16_v8_banner_reports_k16_v8_without_kv8_env(self):
        with tempfile.TemporaryDirectory(prefix="stowaway-inkling-stub-") as tmp:
            root = pathlib.Path(tmp)
            model_dir = root / "models" / "inkling-2-mini_4Bit"
            model_dir.mkdir(parents=True)
            (model_dir / "manifest.json").write_text("{}")
            (model_dir / "verified-install.json").write_text("{}")
            catalog = {"models": [{
                "id": "inkling-2-mini_4-Bit", "name": "inkling-2-mini",
                "family": "inkling2_loop", "quant": 4,
                "backend": "gpu", "engines": "gpu",
                "path": str(model_dir), "thinking": ["low", "high"],
                "thinking_on": "high",
                "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                "size_gb": 14.5,
            }]}
            (root / "catalog.json").write_text(json.dumps(catalog))
            server = root / "bin" / "StowawayServer"
            server.parent.mkdir()
            server.write_text('#!/bin/sh\n'
                              '[ "$1" = --catalog ] || exit 1\n'
                              f'cat "{root}/catalog.json"\n')
            server.chmod(0o755)
            res = run_launcher(
                "--client", "server", "--model", "inkling-2-mini_4-Bit",
                "--kv-k-bits", "16", "--kv-v-bits", "8",
                env={"STOWAWAY_BIN_DIR": str(root / "bin"),
                     "STOWAWAY_MODELS_DIR": str(root / "models")})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--kv-k-bits 16", res.stdout)
            self.assertIn("--kv-v-bits 8", res.stdout)
            self.assertIn("KV K16/V8", res.stdout)
            self.assertNotIn("8-bit needs STOWAWAY_INKLING_KV8=1", res.stdout)

    def test_invalid_values_and_unsupported_pairs_fail_fast(self):
        for bad in (
            ["--gdn-snapshot-bits", "16"],
            ["--kv-k-bits", "4", "--kv-v-bits", "8"],
            ["--kv-k-bits", "16", "--kv-v-bits", "4"],
            ["--kv-v-bits", "2"],
        ):
            res = run_launcher("--client", "server", "--model", MOE, *bad)
            self.assertEqual(res.returncode, 2, f"expected exit 2 for {bad}: {res.stdout}")

    def test_cpu_engine_ignores_gpu_only_kv_and_gdn_flags(self):
        res = run_launcher("--client", "server", "--model", DENSE,
                           "--engine", "cpu", "--gdn-snapshot-bits", "8",
                           "--kv-v-bits", "4")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--gdn-snapshot-bits", res.stderr)
        self.assertIn("--kv-v-bits", res.stderr)
        self.assertNotIn("--gdn-snapshot-bits 8", res.stdout)
        self.assertNotIn("--kv-v-bits 4", res.stdout)


if __name__ == "__main__":
    unittest.main()
