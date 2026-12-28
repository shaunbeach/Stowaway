"""Tests for tools/slot_layout_tool.py (`stowaway-layouts`)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import slot_layout_tool as tool

NOW = 1_797_800_000_000


class SlotLayoutToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.layouts = os.path.join(self.root, "slot-layouts")
        self.model_dir = os.path.join(self.root, "fake-model")
        os.makedirs(os.path.join(self.model_dir, "packed_experts"), exist_ok=True)
        with open(os.path.join(self.model_dir, "manifest.json"), "w") as fh:
            json.dump({"model_id": "test-moe-4bit"}, fh)
        # 4 layers: layers 0-1 are narrower (16 KiB * 2), layers 2-3 are wider (16 KiB * 3).
        with open(os.path.join(self.model_dir, "packed_experts", "layout.json"), "w") as fh:
            json.dump({
                "numLayers": 4,
                "expertsPerLayer": 64,
                "expertStride": 49152,
                "layers": [
                    {"layer": 0, "file": "l0.bin", "expertStride": 32768, "experts": [0]},
                    {"layer": 1, "file": "l1.bin", "expertStride": 32768, "experts": [0]},
                    {"layer": 2, "file": "l2.bin", "experts": [0]},
                    {"layer": 3, "file": "l3.bin", "experts": [0]},
                ],
            }, fh)

    def run_cli(self, *argv, expect=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tool.main(["--layouts-dir", self.layouts] + list(argv))
        self.assertEqual(code, expect, f"stdout={out.getvalue()}\nstderr={err.getvalue()}")
        return out.getvalue(), err.getvalue()

    def test_fit_from_trace_save_list_show_export_and_delete(self):
        trace_path = os.path.join(self.root, "cpp.trace")
        # Layer 0 cycles across 24 experts (benefits strongly from >=24 slots).
        # Layer 1 cycles across 16 experts.
        # Layers 2 & 3 only ever use 4 experts (need only the floor of 8 slots).
        with open(trace_path, "w") as fh:
            for pos in range(120):
                e0 = [(pos + k) % 24 for k in range(4)]
                e1 = [(pos + k) % 16 for k in range(4)]
                e2 = [0, 1, 2, 3]
                e3 = [0, 1, 2, 3]
                fh.write(f"{pos} 0 {' '.join(map(str, e0))}\n")
                fh.write(f"{pos} 1 {' '.join(map(str, e1))}\n")
                fh.write(f"{pos} 2 {' '.join(map(str, e2))}\n")
                fh.write(f"{pos} 3 {' '.join(map(str, e3))}\n")

        out, _ = self.run_cli(
            "fit", "--model", self.model_dir, "--from-trace", trace_path,
            "--base", "16", "--floor", "8", "--max-slots", "32",
            "--objective", "balanced", "--save", "cpp-code", "--json",
        )
        data = json.loads(out)
        slots = data["slots"]
        self.assertEqual(len(slots), 4)
        self.assertTrue(all(s % 8 == 0 and s >= 8 for s in slots))
        self.assertLessEqual(data["used_bytes"], data["budget_bytes"])
        self.assertLess(data["fitted_misses"], data["uniform_misses"])
        # High-churn layer 0 gets more slots than constant layers 2-3.
        self.assertGreater(slots[0], slots[2])
        self.assertGreater(slots[0], slots[3])

        # Refuses overwrite without --force and refuses built-in names.
        self.run_cli("fit", "--model", self.model_dir, "--from-trace", trace_path,
                     "--base", "16", "--floor", "8", "--save", "cpp-code", expect=1)
        self.run_cli("fit", "--model", self.model_dir, "--from-trace", trace_path,
                     "--base", "16", "--floor", "8", "--save", "uniform", expect=1)

        # list / show / export-env / delete round trip.
        listed, _ = self.run_cli("list", "--json")
        self.assertEqual([item["name"] for item in json.loads(listed)], ["cpp-code"])
        shown, _ = self.run_cli("show", "cpp-code", "--json")
        self.assertEqual(json.loads(shown)["slots"], slots)
        env_out, _ = self.run_cli("export-env", "cpp-code")
        self.assertEqual(env_out.strip(), "TINYTITAN_LAYER_SLOTS=" + ",".join(map(str, slots)))
        del_out, _ = self.run_cli("delete", "cpp-code", "--json")
        self.assertEqual(json.loads(del_out)["deleted"], "cpp-code")
        empty_list, _ = self.run_cli("list", "--json")
        self.assertEqual(json.loads(empty_list), [])
        err_out, _ = self.run_cli("show", "cpp-code", "--json", expect=1)
        self.assertIn("error", json.loads(err_out))

    def test_fit_from_telemetry_shifts_spare_to_tight_within_budget_and_max_shift(self):
        tel_dir = os.path.join(self.root, "telemetry")
        os.makedirs(tel_dir, exist_ok=True)
        run = {
            "record": "run", "run_id": "run-cpp", "ts_ms": NOW, "model_id": "test-moe-4bit",
            "slot_layout": "uniform", "slots_per_layer": [16, 16, 16, 16],
        }
        reqs = [
            {
                "record": "request", "request_id": f"req-{n}", "run_id": "run-cpp",
                "ts_ms": NOW + n * 1000, "model_id": "test-moe-4bit",
                "status": "completed", "prompt_tokens": 200, "prefill_tokens": 100,
                "completion_tokens": 120, "decode_tok_s": 15.0,
                "layers": {
                    "active_slots": [16, 16, 16, 16],
                    "exact_hits": [40, 80, 95, 95],
                    "hotrod_standins": [10, 5, 2, 2],
                    "misses": [50, 15, 3, 3],
                    "demand_read_bytes": [700, 200, 50, 50],
                    "usage_entropy_bits": [4.5, 3.8, 2.5, 2.5],
                    "churn": [0.8, 0.5, 0.2, 0.2],
                },
            }
            for n in range(6)
        ]
        with open(os.path.join(tel_dir, "server.jsonl"), "w") as fh:
            for rec in [run] + reqs:
                fh.write(json.dumps(rec) + "\n")

        out, _ = self.run_cli(
            "fit", "--model", "test-moe-4bit", "--model-dir", self.model_dir,
            "--from-telemetry", "--telemetry-dir", tel_dir,
            "--base", "16", "--floor", "8", "--max-slots", "32", "--max-shift", "8",
            "--objective", "balanced", "--json",
        )
        data = json.loads(out)
        slots = data["slots"]
        self.assertLessEqual(data["used_bytes"], data["budget_bytes"])
        self.assertGreater(slots[0], slots[2])
        self.assertGreater(slots[0], slots[3])
        # Respects --max-shift=8 around anchor=16.
        for count in slots:
            self.assertLessEqual(abs(count - 16), 8)

    def test_simulate_ghost_lfu_matches_engine_rank_weights_and_pre_step_eviction(self):
        # Verify exact HotRodTuning.rankWeights = (30, 20, 14, 10, 8, 7, 6, 5), fallback 4.
        self.assertEqual(tool.RANK_WEIGHTS, (30, 20, 14, 10, 8, 7, 6, 5))
        self.assertEqual(tool.DEFAULT_RANK_WEIGHT, 4)

        # Pre-step eviction & rank-weight discrimination vs old [8,4,2,1]:
        # Capacity 5:
        # Step 1: [10, 1, 11, 2] -> res={10(30), 1(20), 11(14), 2(10)}
        # Step 2: [10, 11, 12, 2] -> 12 loads into 5th slot; scores: 1=20, 2=20
        # Step 3: [10, 11, 12, 2] -> all hit; scores: 1=20 (1x rank-1), 2=30 (3x rank-3).
        #   Under old [8,4,2,1]: 1 had 4 > 2's 3 (evicted 2).
        #   Under engine [30,20,14,10,...]: 2 has 30 > 1's 20 (evicts 1!).
        # Step 4: [10, 11, 12, 99] -> 99 misses; non-hits are 1(20) and 2(30) -> evicts 1!
        # Step 5: [2, 10, 11, 12] -> 2 MUST hit (0 misses on step 5).
        steps_disc = [
            [10, 1, 11, 2],
            [10, 11, 12, 2],
            [10, 11, 12, 2],
            [10, 11, 12, 99],
            [2, 10, 11, 12],
        ]
        tm, r0, lookups = tool.simulate_ghost_lfu(steps_disc, capacity=5)
        self.assertEqual(lookups, 20)
        self.assertEqual((tm, r0), (6, 1))

    def test_fit_from_trace_mixed_dense_and_moe_keeps_zero_budget_for_dense_layers(self):
        mixed_dir = os.path.join(self.root, "mixed-model")
        os.makedirs(os.path.join(mixed_dir, "packed_experts"), exist_ok=True)
        with open(os.path.join(mixed_dir, "manifest.json"), "w") as fh:
            json.dump({"model_id": "lfm2.5-test-4bit"}, fh)
        # Layers 0-1 dense (empty experts -> 0 bytes), layers 2-3 routed (32 KiB and 64 KiB).
        with open(os.path.join(mixed_dir, "packed_experts", "layout.json"), "w") as fh:
            json.dump({
                "numLayers": 4,
                "expertsPerLayer": 64,
                "expertStride": 65536,
                "layers": [
                    {"layer": 0, "file": "", "experts": []},
                    {"layer": 1, "file": "", "experts": []},
                    {"layer": 2, "file": "l2.bin", "expertStride": 32768, "experts": [0]},
                    {"layer": 3, "file": "l3.bin", "expertStride": 65536, "experts": [0]},
                ],
            }, fh)
        trace_path = os.path.join(self.root, "mixed.trace")
        with open(trace_path, "w") as fh:
            for pos in range(100):
                e2 = [(pos + k) % 24 for k in range(4)]
                e3 = [0, 1, 2, 3]
                fh.write(f"{pos} 2 {' '.join(map(str, e2))}\n")
                fh.write(f"{pos} 3 {' '.join(map(str, e3))}\n")

        out, _ = self.run_cli(
            "fit", "--model", mixed_dir, "--from-trace", trace_path,
            "--base", "16", "--floor", "8", "--max-slots", "32",
            "--objective", "balanced", "--save", "lfm-mixed", "--json",
        )
        data = json.loads(out)
        self.assertEqual(data["slots"][0], 0)
        self.assertEqual(data["slots"][1], 0)
        self.assertGreater(data["slots"][2], data["slots"][3])
        # Exact routed byte budget: 16 * (32768 + 65536), NOT inflated by dense layers.
        self.assertEqual(data["budget_bytes"], 16 * (32768 + 65536))
        self.assertLessEqual(data["used_bytes"], data["budget_bytes"])


if __name__ == "__main__":
    unittest.main()
