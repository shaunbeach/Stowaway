"""The DFlash2 numpy reference's own building blocks, on synthetic weights.

`dflash_reference.py` is what the Metal drafter will be checked against, so
its properties are pinned here: causal block attention makes a shorter block
reproduce the longer block's first rows (plan open question 7) while
bidirectional attention does not; the conv never reaches across a block; the
sliding window drops exactly the keys older than `window - 1`; the greedy
selector walk equals SGLang's lattice-then-follow; the head's streamed top-k
equals a full sort; the install's affine rows dequantize as
`tools/gturbo_reader.py` does.

No model, no GGUF, no built binary.

    cd benchmark/dflash && python3 -m unittest test_dflash_reference -v
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import pathlib
import sys
import unittest
import warnings
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module   # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


ref = _load("dflash_reference", "benchmark/dflash/dflash_reference.py")

# numpy 2.x on macOS raises spurious FP flags from BLAS matmul even on
# small random float32 inputs; the tests check finiteness themselves.
warnings.filterwarnings("ignore", message=r".* encountered in matmul")

VOCAB = 64


def tiny_config(**overrides):
    values = dict(hidden=32, layers=2, heads=4, kv_heads=2, head_dim=8, ffn=48,
                  rope_theta=1e4, block_size=8, conv_taps=2, conv_group=4,
                  selector_rank=4, selector_top_k=3, target_layers=(1, 2),
                  window=6, causal=True, eps=1e-6, logit_scale=1.0, mask_token=VOCAB - 1)
    values.update(overrides)
    return ref.DrafterConfig(**values)


def tiny_weights(cfg, seed=0):
    rng = np.random.default_rng(seed)
    D, H, KV, hd, F, G = cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.ffn, cfg.groups

    def m(rows, cols, scale=0.2):
        return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    tensors = {
        "fc.weight": m(D, D * len(cfg.target_layers)),
        "enc.output_norm.weight": norm(D),
        "output_norm.weight": norm(D),
        "selector_hidden.weight": m(cfg.selector_rank, D),
    }
    for l in range(cfg.layers):
        b = f"blk.{l}."
        tensors.update({
            b + "attn_norm.weight": norm(D), b + "ffn_norm.weight": norm(D),
            b + "attn_conv_base": (rng.standard_normal((2, cfg.conv_taps, D)) * 0.5).astype(np.float32),
            b + "ffn_conv_base": (rng.standard_normal((2, cfg.conv_taps, D)) * 0.5).astype(np.float32),
            b + "attn_conv_proj.weight": m(2 * cfg.conv_taps * G, D, 0.1),
            b + "ffn_conv_proj.weight": m(2 * cfg.conv_taps * G, D, 0.1),
            b + "attn_q.weight": m(H * hd, D), b + "attn_k.weight": m(KV * hd, D),
            b + "attn_v.weight": m(KV * hd, D), b + "attn_output.weight": m(D, H * hd),
            b + "attn_q_norm.weight": norm(hd), b + "attn_k_norm.weight": norm(hd),
            b + "ffn_gate.weight": m(F, D), b + "ffn_up.weight": m(F, D), b + "ffn_down.weight": m(D, F),
        })
    predecessor = m(VOCAB, cfg.selector_rank, 1.0)
    successor = m(VOCAB, cfg.selector_rank, 1.0)
    weights = ref.DrafterWeights(tensors, lambda ids: predecessor[np.asarray(ids)],
                                 lambda ids: successor[np.asarray(ids)])
    ref.check_shapes(cfg, weights)
    return weights, predecessor, successor


class FakeTarget:
    def __init__(self, hidden, seed=1):
        rng = np.random.default_rng(seed)
        self.embedding = rng.standard_normal((VOCAB, hidden)).astype(np.float32)
        self.head = rng.standard_normal((VOCAB, hidden)).astype(np.float32)
        self.vocab = VOCAB

    def embed_rows(self, ids):
        return self.embedding[np.asarray(ids)]

    def head_blocks(self, block_rows):
        for start in range(0, VOCAB, block_rows):
            yield start, self.head[start:start + block_rows]


def drafter_with_context(cfg, n=20, seed=0, block_attention="causal"):
    weights, predecessor, successor = tiny_weights(cfg, seed)
    drafter = ref.Drafter(cfg, weights, block_attention)
    taps = np.random.default_rng(seed + 7).standard_normal((n, cfg.hidden * len(cfg.target_layers)))
    drafter.commit_context(taps.astype(np.float32))
    return drafter, predecessor, successor


class BlockTests(unittest.TestCase):
    def test_causal_shorter_block_is_a_prefix(self):
        cfg = tiny_config()
        drafter, _, _ = drafter_with_context(cfg)
        target = FakeTarget(cfg.hidden)
        anchors = np.array([5, 12])
        tokens = np.array([3, 9])
        long = drafter.block_hidden(anchors, tokens, target.embed_rows, block_size=8)
        short = drafter.block_hidden(anchors, tokens, target.embed_rows, block_size=4)
        self.assertTrue(np.isfinite(long).all())
        np.testing.assert_allclose(short, long[:, :4], rtol=1e-5, atol=1e-5, equal_nan=False)

    def test_bidirectional_shorter_block_differs(self):
        cfg = tiny_config()
        drafter, _, _ = drafter_with_context(cfg, block_attention="bidirectional")
        target = FakeTarget(cfg.hidden)
        anchors = np.array([12])
        tokens = np.array([9])
        long = drafter.block_hidden(anchors, tokens, target.embed_rows, block_size=8)
        short = drafter.block_hidden(anchors, tokens, target.embed_rows, block_size=4)
        self.assertGreater(np.abs(short[0, 1] - long[0, 1]).max(), 1e-4)

    def test_conv_mixes_only_earlier_positions_of_its_block(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((2, 4, 8)).astype(np.float32)
        base = rng.standard_normal((2, 8)).astype(np.float32)
        delta = rng.standard_normal((2, 4, 2, 2)).astype(np.float32)
        out = ref.grouped_conv(x, base, delta, group=4)
        coefficients = base[None, None] + np.repeat(delta, 4, axis=-1)
        # Position 0 of every block sees only itself.
        np.testing.assert_allclose(out[:, 0], coefficients[:, 0, 0] * x[:, 0], rtol=1e-6)
        # Position 2 sees itself and position 1.
        expected = coefficients[:, 2, 0] * x[:, 2] + coefficients[:, 2, 1] * x[:, 1]
        np.testing.assert_allclose(out[:, 2], expected, rtol=1e-6)

    def test_window_drops_exactly_the_old_keys(self):
        cfg = tiny_config(window=6)
        drafter, _, _ = drafter_with_context(cfg, n=20)
        target = FakeTarget(cfg.hidden)
        anchors = np.array([15])
        tokens = np.array([4])
        before = drafter.block_hidden(anchors, tokens, target.embed_rows, block_size=1)
        # Row 0 at p = 15 sees context keys 10..14 (window 6 including itself).
        for layer in range(cfg.layers):
            drafter.ctx_k[layer][9] += 5.0
            drafter.ctx_v[layer][9] += 5.0
        unchanged = drafter.block_hidden(anchors, tokens, target.embed_rows, block_size=1)
        np.testing.assert_allclose(unchanged, before, rtol=1e-6, atol=1e-6)
        for layer in range(cfg.layers):
            drafter.ctx_v[layer][10] += 5.0
        changed = drafter.block_hidden(anchors, tokens, target.embed_rows, block_size=1)
        self.assertGreater(np.abs(changed - before).max(), 1e-4)

    def test_rope_neox_keeps_norms_and_is_identity_at_zero(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((5, 2, 8)).astype(np.float32)
        rotated = ref.rope_neox(x, np.arange(5), 1e4)
        np.testing.assert_allclose(np.linalg.norm(rotated, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-5)
        np.testing.assert_allclose(rotated[0], x[0], rtol=1e-6)
        # NeoX pairs dimension i with i + d/2.
        one = np.zeros((1, 1, 8), dtype=np.float32)
        one[0, 0, 0] = 1.0
        turned = ref.rope_neox(one, np.array([1]), 1e4)
        self.assertAlmostEqual(float(turned[0, 0, 0]), float(np.cos(1.0)), places=5)
        self.assertAlmostEqual(float(turned[0, 0, 4]), float(np.sin(1.0)), places=5)


class SelectorTests(unittest.TestCase):
    def test_greedy_walk_equals_lattice_then_follow(self):
        cfg = tiny_config()
        drafter, predecessor, successor = drafter_with_context(cfg)
        rng = np.random.default_rng(5)
        A, S, K = 3, 7, cfg.selector_top_k
        hidden = rng.standard_normal((A, S, cfg.hidden)).astype(np.float32)
        candidates = np.stack([np.stack([rng.choice(VOCAB - 1, K, replace=False) for _ in range(S)])
                               for _ in range(A)])
        unary = rng.standard_normal((A, S, K))
        anchors = np.array([1, 2, 3])
        drafts, chosen, _, _ = drafter.walk(hidden, candidates, unary, anchors)

        # SGLang: score[e, p, c] over the whole lattice, then follow argmax maps.
        h = hidden @ drafter.w["selector_hidden.weight"].T                  # [A, S, rank]
        for a in range(A):
            prev_ids = np.concatenate([np.full((1, K), anchors[a]), candidates[a, :-1]], axis=0)
            score = unary[a][:, None, :] + np.einsum(
                "spr,scr->spc", predecessor[prev_ids] * h[a][:, None, :], successor[candidates[a]])
            index = int(np.argmax(score[0, 0]))
            path = [index]
            for e in range(1, S):
                index = int(np.argmax(score[e, index]))
                path.append(index)
            np.testing.assert_array_equal(chosen[a], path)
            np.testing.assert_array_equal(drafts[a], candidates[a, np.arange(S), path])

    def test_sampled_walk_is_seeded_and_greedy_at_low_temperature(self):
        cfg = tiny_config()
        drafter, _, _ = drafter_with_context(cfg)
        rng = np.random.default_rng(6)
        A, S, K = 4, 7, cfg.selector_top_k
        hidden = rng.standard_normal((A, S, cfg.hidden)).astype(np.float32)
        candidates = rng.integers(0, VOCAB - 1, (A, S, K))
        unary = rng.standard_normal((A, S, K)) * 3
        anchors = np.arange(A)
        a, _, _, _ = drafter.walk(hidden, candidates, unary, anchors, 0.7, np.random.default_rng(9))
        b, _, _, _ = drafter.walk(hidden, candidates, unary, anchors, 0.7, np.random.default_rng(9))
        np.testing.assert_array_equal(a, b)
        greedy, _, _, _ = drafter.walk(hidden, candidates, unary, anchors)
        cold, _, _, _ = drafter.walk(hidden, candidates, unary, anchors, 1e-4, np.random.default_rng(1))
        np.testing.assert_array_equal(cold, greedy)


class HeadTests(unittest.TestCase):
    def test_streamed_top_k_equals_full_sort(self):
        target = FakeTarget(16)
        rows = np.random.default_rng(7).standard_normal((6, 16)).astype(np.float32)
        best = ref.head_top_k(rows, target, ["full"], None, 3, top_k=5, block_rows=7, logit_scale=1.0)
        values, ids = best["full"]
        logits = rows @ target.head.T
        expected = np.argsort(-logits, axis=1, kind="stable")[:, :5]
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_allclose(values, np.take_along_axis(logits, expected, axis=1), rtol=1e-6)

    def test_per_anchor_mask_restricts_candidates(self):
        target = FakeTarget(16)
        rows = np.random.default_rng(8).standard_normal((4, 16)).astype(np.float32)   # 2 anchors x 2 rows
        tiles = np.zeros((2, VOCAB // ref.TILE), dtype=bool)
        tiles[0, 1] = True        # anchor 0: rows 16..31
        tiles[1, 3] = True        # anchor 1: rows 48..63
        best = ref.head_top_k(rows, target, ["shortlist"], tiles, 2, top_k=4, block_rows=10, logit_scale=1.0)
        _, ids = best["shortlist"]
        self.assertTrue(((ids[:2] >= 16) & (ids[:2] < 32)).all())
        self.assertTrue(((ids[2:] >= 48) & (ids[2:] < 64)).all())

    def test_shortlist_tiles_grow_with_the_sequence(self):
        vocab = 40000
        tokens = np.array([39000, 5, 39500, 7])
        tiles = ref.shortlist_tiles(tokens, np.array([0, 2]), vocab)
        self.assertTrue(tiles[0, 39000 // ref.TILE])
        self.assertFalse(tiles[0, 39500 // ref.TILE])
        self.assertTrue(tiles[1, 39500 // ref.TILE])
        self.assertTrue(tiles[1, 100])     # inside the 32K base


class ScoringTests(unittest.TestCase):
    def test_accepted_lengths_and_summary(self):
        tokens = np.array([0, 1, 2, 3, 4, 5, 6, 7])
        anchors = np.array([0, 2])
        drafts = np.array([[1, 2, 9], [3, 4, 5]])
        lengths = ref.accepted_lengths(drafts, tokens, anchors)
        np.testing.assert_array_equal(lengths, [2, 3])
        summary = ref.acceptance_summary(lengths, 3)
        self.assertEqual(summary["cumulative"], [1.0, 1.0, 0.5])
        self.assertEqual(summary["tokens_per_pass"][3], 1 + 2.5)

    def test_filtered_probs(self):
        logits = np.array([3.0, 2.0, 1.0, 0.0, -1.0])
        p = ref.filtered_probs(logits, 1.0, top_k=2)
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertEqual(int((p > 0).sum()), 2)
        q = ref.filtered_probs(logits, 1.0, top_p=0.5)
        self.assertEqual(int((q > 0).sum()), 1)


class GTurboRowTests(unittest.TestCase):
    def _target(self, rows, cols, bits):
        rng = np.random.default_rng(10)
        q = rng.integers(0, 2 ** bits, (rows, cols), dtype=np.uint8)
        groups = cols // 64
        scales = rng.standard_normal((rows, groups)).astype(np.float32)
        biases = rng.standard_normal((rows, groups)).astype(np.float32)
        to_bf16 = lambda a: (a.view(np.uint32) >> 16).astype(np.uint16)
        scales_b, biases_b = to_bf16(scales), to_bf16(biases)
        if bits == 8:
            payload = q.reshape(-1)
        else:
            payload = (q[:, 0::2] | (q[:, 1::2] << 4)).reshape(-1)
        blob = np.concatenate([payload, scales_b.view(np.uint8).reshape(-1), biases_b.view(np.uint8).reshape(-1)])
        entry = dict(dtype=0, offset=0, size=payload.size, shape=(rows, cols),
                     scale_offset=payload.size, scale_size=scales_b.nbytes,
                     bias_offset=payload.size + scales_b.nbytes, bias_size=biases_b.nbytes)
        target = ref.GTurboTarget.__new__(ref.GTurboTarget)
        target.mm = blob
        expected = (q.astype(np.float32).reshape(rows, groups, 64)
                    * ref._bf16(scales_b)[:, :, None] + ref._bf16(biases_b)[:, :, None]).reshape(rows, cols)
        return target, entry, expected

    def test_affine_rows_8_and_4_bit(self):
        for bits in (8, 4):
            target, entry, expected = self._target(5, 128, bits)
            np.testing.assert_allclose(target._rows(entry, 1, 4), expected[1:4], rtol=1e-6)


class CommandLineTests(unittest.TestCase):
    def test_a_drafter_must_be_named(self):
        said = io.StringIO()
        with mock.patch.dict(os.environ), contextlib.redirect_stderr(said), self.assertRaises(SystemExit) as stop:
            os.environ.pop("TINYTITAN_DFLASH_GGUF", None)
            ref.main(["--dump", "none", "--target", "none"])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("name the drafter", said.getvalue())


if __name__ == "__main__":
    unittest.main()
