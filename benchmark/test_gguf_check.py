"""tools/gguf_check.py on small GGUF headers written here: which architectures
and expert formats it accepts, and the exit status add_model.sh reads.
Standard library only; no model or network."""
from __future__ import annotations

import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECK = ROOT / "tools" / "gguf_check.py"
Q4_K, IQ4_NL, F32, TQ1_0 = 12, 20, 0, 34


def gguf_string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def header(arch: str, blocks: int, tensors: list[tuple[str, int]]) -> bytes:
    """A GGUF v3 header: architecture, block count, and tensor infos."""
    meta = [("general.architecture", 8, gguf_string(arch)),
            (f"{arch}.block_count", 4, struct.pack("<I", blocks))]
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, kind, value in meta:
        out += gguf_string(key) + struct.pack("<I", kind) + value
    for name, kind in tensors:
        out += gguf_string(name) + struct.pack("<I", 2) + struct.pack("<QQ", 256, 256)
        out += struct.pack("<IQ", kind, 0)
    return out


class GGUFCheckTests(unittest.TestCase):
    def run_check(self, data: bytes) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "model.gguf"
            path.write_bytes(data)
            result = subprocess.run([sys.executable, str(CHECK), str(path)],
                                    capture_output=True, text=True, timeout=30)
        lines = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        return result.returncode, lines

    def test_each_served_architecture_is_accepted(self) -> None:
        for arch in ("qwen35moe", "inkling2_loop", "gemma4", "qwen4exp"):
            with self.subTest(arch=arch):
                status, out = self.run_check(header(arch, 2, [
                    ("blk.0.ffn_gate_exps.weight", Q4_K), ("blk.1.ffn_down_exps.weight", Q4_K)]))
                self.assertEqual(status, 0, out)
                self.assertEqual(out["supported"], "yes")
                self.assertEqual(out["expert_types"], "Q4_K")

    def test_qwen4_table_is_not_an_expert(self) -> None:
        # Qwen4's n-gram table (per_layer_token_embd) is IQ4_NL; only *_exps count.
        status, out = self.run_check(header("qwen4exp", 1, [
            ("per_layer_token_embd.weight", IQ4_NL), ("blk.0.ffn_up_exps.weight", Q4_K)]))
        self.assertEqual(status, 0, out)
        self.assertEqual(out["expert_types"], "Q4_K")

    def test_other_architecture_is_refused(self) -> None:
        status, out = self.run_check(header("llama", 1, [("blk.0.ffn_gate_exps.weight", Q4_K)]))
        self.assertEqual(status, 1)
        self.assertIn("architecture llama", out["reason"])

    def test_unreadable_experts_are_refused(self) -> None:
        status, out = self.run_check(header("qwen4exp", 1, [("blk.0.ffn_gate_exps.weight", TQ1_0)]))
        self.assertEqual(status, 1)
        self.assertIn("TQ1_0", out["reason"])

    def test_not_a_gguf(self) -> None:
        status, out = self.run_check(b"PK\x03\x04" + b"\0" * 64)
        self.assertEqual(status, 2)


if __name__ == "__main__":
    unittest.main()
