"""Launcher forwarding and validation for --gdn-snapshot-bits and asymmetric KV."""
from __future__ import annotations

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
