#!/usr/bin/env python3.13
"""LFM2 MoE (LFM2.5-24B-A2B) forward pass in numpy, on an installed .gturbo.

The parity reference for the `lfm2moe` runtime family. It reads the weights
the runtime runs (`gturbo_reader`), so quantization is common to both sides
and a disagreement is in the forward pass. The math follows mlx-lm's
`lfm2_moe.py` and transformers' `modeling_lfm2_moe.py`:

    h = embed[token]
    per layer:  r = conv(norm(h)) or attention(norm(h));  h = h + r
                h = h + ffn(norm(h))      dense SwiGLU, or sigmoid-routed top-4
    logits = embed @ final_norm(h)        (tied head)

Run a prompt through the runtime with activation dumps, then compare:

    TINYTITAN_ACT_DUMP=/tmp/lfm-dump TINYTITAN_ACT_DUMP_POSITIONS=4 \\
      .build/release/TinyTitanCLI --model <install> --raw-prompt-ids 1,2,3,4 ...
    python3 tools/lfm2_reference.py <install> --tokens 1,2,3,4 --dump /tmp/lfm-dump

Prints, per position and layer, the relative error of the residual entering
each layer and of the logits, and the top-1 agreement.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gturbo_reader import GTurboWeights, PackedExperts  # noqa: E402

P = "language_model.model."


def rms_norm(x, w, eps):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rope(x, position, theta):
    """NeoX (half-split) rotation over the whole head; x is [heads, d]."""
    d = x.shape[-1]
    half = d // 2
    freqs = theta ** (-np.arange(0, d, 2, dtype=np.float64) / d)
    angle = position * freqs
    c, s = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


class Reference:
    def __init__(self, install):
        self.w = GTurboWeights(install)
        self.experts = PackedExperts(install)
        arch = self.w.manifest["arch"]
        self.D = arch["hiddenSize"]
        self.layers = arch["numLayers"]
        self.mask = arch["fullAttentionLayerMask"]
        self.heads = arch["numHeads"]
        self.kv_heads = arch["numFullKVHeads"]
        self.head_dim = arch["fullHeadDim"]
        self.theta = arch["fullRopeTheta"]
        self.top_k = arch["topKExperts"]
        self.eps = 1e-5
        self.dense_layers = 2
        self.kernel = arch["linearConvKernelSize"]
        self._cache = {}
        self.reset()

    def t(self, name):
        if name not in self._cache:
            self._cache[name] = self.w.get(P + name)
        return self._cache[name]

    def reset(self):
        self.conv_state = {L: np.zeros((self.kernel - 1, self.D), np.float32)
                           for L in range(self.layers) if self.mask[L] == 3}
        self.k_cache = {L: [] for L in range(self.layers) if self.mask[L] == 1}
        self.v_cache = {L: [] for L in range(self.layers) if self.mask[L] == 1}

    def conv(self, L, x):
        bcx = self.t(f"layers.{L}.conv.in_proj.weight") @ x
        B, C, xx = bcx[:self.D], bcx[self.D:2 * self.D], bcx[2 * self.D:]
        bx = B * xx
        w = self.t(f"layers.{L}.conv.conv1d.weight").reshape(self.D, self.kernel)
        window = np.concatenate([self.conv_state[L], bx[None, :]], axis=0)  # [K, D]
        out = np.sum(w.T * window, axis=0)
        self.conv_state[L] = window[1:]
        return self.t(f"layers.{L}.conv.out_proj.weight") @ (C * out)

    def attention(self, L, x, position):
        hd = self.head_dim
        q = (self.t(f"layers.{L}.self_attn.q_proj.weight") @ x).reshape(self.heads, hd)
        k = (self.t(f"layers.{L}.self_attn.k_proj.weight") @ x).reshape(self.kv_heads, hd)
        v = (self.t(f"layers.{L}.self_attn.v_proj.weight") @ x).reshape(self.kv_heads, hd)
        q = rope(rms_norm(q, self.t(f"layers.{L}.self_attn.q_norm.weight"), self.eps),
                 position, self.theta)
        k = rope(rms_norm(k, self.t(f"layers.{L}.self_attn.k_norm.weight"), self.eps),
                 position, self.theta)
        self.k_cache[L].append(k)
        self.v_cache[L].append(v)
        K = np.stack(self.k_cache[L])            # [T, kvh, hd]
        V = np.stack(self.v_cache[L])
        group = self.heads // self.kv_heads
        out = np.empty((self.heads, hd), np.float32)
        for h in range(self.heads):
            kvh = h // group
            scores = K[:, kvh, :] @ q[h] / np.sqrt(hd)
            p = np.exp(scores - scores.max())
            p /= p.sum()
            out[h] = p @ V[:, kvh, :]
        return self.t(f"layers.{L}.self_attn.o_proj.weight") @ out.reshape(-1)

    def ffn(self, L, x):
        if L < self.dense_layers:
            g = self.t(f"layers.{L}.mlp.gate_proj.weight") @ x
            u = self.t(f"layers.{L}.mlp.up_proj.weight") @ x
            return self.t(f"layers.{L}.mlp.down_proj.weight") @ (silu(g) * u), None
        logits = self.t(f"layers.{L}.mlp.gate.weight") @ x
        scores = sigmoid(logits)
        key = scores + self.t(f"layers.{L}.mlp.expert_bias")
        chosen = sorted(range(len(key)), key=lambda e: (-key[e], e))[:self.top_k]
        weights = scores[chosen] / (scores[chosen].sum() + 1e-6)
        y = np.zeros(self.D, np.float32)
        for e, wgt in zip(chosen, weights):
            g = self.experts.tensor(L, e, "gate") @ x
            u = self.experts.tensor(L, e, "up") @ x
            y += wgt * (self.experts.tensor(L, e, "down") @ (silu(g) * u))
        return y, chosen

    def step(self, token, position):
        """Returns (residual entering each layer, logits, routing per layer)."""
        h = self.t("embed_tokens.weight")[token].astype(np.float32)
        entries, routes = [], []
        for L in range(self.layers):
            entries.append(h.copy())
            x = rms_norm(h, self.t(f"layers.{L}.input_layernorm.weight"), self.eps)
            r = self.conv(L, x) if self.mask[L] == 3 else self.attention(L, x, position)
            h = h + r
            x = rms_norm(h, self.t(f"layers.{L}.post_attention_layernorm.weight"), self.eps)
            f, chosen = self.ffn(L, x)
            routes.append(chosen)
            h = h + f
        out = rms_norm(h, self.t("norm.weight"), self.eps)
        logits = self.t("embed_tokens.weight") @ out
        return entries, logits, routes


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("install")
    ap.add_argument("--tokens", required=True, help="comma-separated prompt token ids")
    ap.add_argument("--dump", help="TINYTITAN_ACT_DUMP directory to compare against")
    args = ap.parse_args()
    ref = Reference(args.install)
    tokens = [int(t) for t in args.tokens.split(",")]
    for pos, tok in enumerate(tokens):
        entries, logits, routes = ref.step(tok, pos)
        top = int(np.argmax(logits))
        line = f"pos {pos} token {tok}: ref top-1 {top} logit {logits[top]:.3f}"
        if args.dump:
            d = Path(args.dump) / f"pos{pos}"
            if not d.exists():
                d = Path(args.dump) / f"position_{pos}"
            worst = (0.0, -1)
            for L, e in enumerate(entries):
                f = d / f"L{L}_entry.f16"
                if f.exists():
                    r = rel(np.fromfile(f, np.float16).astype(np.float32), e)
                    worst = max(worst, (r, L))
            line += f" | worst layer-entry rel err {worst[0]:.4f} at L{worst[1]}"
            lf = d / "logits.f16"
            if lf.exists():
                rt = np.fromfile(lf, np.float16).astype(np.float32)[:len(logits)]
                line += (f" | logits rel err {rel(rt, logits):.4f}, "
                         f"runtime top-1 {int(np.argmax(rt))}")
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
