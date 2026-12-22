#!/usr/bin/env python3
"""DFlash2 drafter for Qwen4, in numpy: the reference (plan phase 1).

The Metal drafter (phase 3) is checked against this, so it follows the
reference implementation, SGLang's `models/dflash.py` (`DFlashDraftModel`,
`DFlashGroupedConv`, `CandidateSelector`, `DFlash2DraftModel`), step by step
and in float32, and it reads the same weights the runtime will: the drafter
from RadixArk's GGUF (Unsloth's conversion), the target's embedding and LM
head from the Stowaway install (or a target GGUF), and the target's hidden
states from a `TINYTITAN_ACT_DUMP` run. `docs/studies/qwen4-dflash.md` ("What the
drafter is", open questions 1-8) has the derivation of every step.

**Context.** For each committed target token at position `t`:
`c_t = RMSNorm(fc(concat(tap_20, tap_24, tap_28, tap_32, tap_36)), enc.output_norm)`,
where `tap_L` is layer L's attention input after the hyper-connection read
(dumped as `pos{t}/L{L}_attn_in.f16`). Each drafter layer keeps
`K_t = rope(k_norm(attn_k(c_t)), t)` and `V_t = attn_v(c_t)`.

**Draft pass** at anchor position `p` (the token there is the last one the
target emitted; its own context entry does not exist yet): the block
`[anchor, MASK x 7]` at positions `p … p+7`, embedded with the target's
embedding, through 5 layers of
    x = RMSNorm(r)            -> conv(side 0) -> attention -> conv(side 1) -> r +=
    x = RMSNorm(r)            -> conv(side 0) -> SwiGLU    -> conv(side 1) -> r +=
with a dynamic 2-tap conv along the block whose kernel is projected from the
normed input, causal attention over context keys `[p+i-2047, p)` and block
keys `p … p+i`, and a final RMSNorm. Rows 1…7 go through the target's LM
head; the top 16 per row are candidates, re-ranked by the selector's 16 x 16
lattice and walked greedily.

**What it reports**, against the token sequence in the dump (the prompt,
teacher-forced, and the target's own greedy output after it):
- per-position cumulative acceptance and tokens per pass for verify lengths
  k = 1…7, for the full head, warpgrid's 64K head and coastline-mlx's
  prompt-adaptive shortlist (open question 3), with the selector and without
  it (plain top-1);
- with `logits.f16` in the dump (positions where the target's head ran), the
  first draft's acceptance at temperature T for argmax drafts (`p_T(d)`) and
  for sampled drafts (`Σ min(p_T, q_T)`), and a lower bound on tokens per
  pass at T for argmax drafts (open question 7, plan phase 6);
- optionally every intermediate of one anchor (`--trace-anchor`), for
  comparing the Metal kernels stage by stage.

**The dump** (one greedy CLI run on a free machine; see plan phase 1):

    TINYTITAN_ACT_DUMP=<dir> TINYTITAN_ACT_DUMP_LAYERS=36 \\
    TINYTITAN_ACT_DUMP_POSITIONS=<prompt + generated> \\
    TINYTITAN_SEQUENTIAL_PREFILL=1 \\
    .build/release/TinyTitanCLI --model ~/.tinytitan/models/qwen4-35b-a3b-ud-q4_k_m \\
      --prompt "$(cat <prompt file>)" --temperature 0 --max-new <n>

Then:

    python3 benchmark/dflash/dflash_reference.py --dump <dir> --gguf <drafter GGUF> \\
      --target ~/.tinytitan/models/qwen4-35b-a3b-ud-q4_k_m \\
      --prompt-tokens <prompt length> [--json out.json] [--save-drafts d.npz]

Memory: about 1.6 GB of float32 drafter weights (the selector codebooks stay
quantized and are read by row), plus `rows x --head-block` float32 logits per
head block. Needs `numpy` and `gguf` (llama.cpp's gguf-py).

Tests (synthetic weights, no files): `cd benchmark/dflash && python3 -m unittest
test_dflash_reference -v`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys
from dataclasses import dataclass, field

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
MASK_TOKEN = 248077              # RadixArk config.json dflash_config.mask_token_id
SHORTLIST_BASE_ROWS = 32768      # coastline-mlx build_draft_shortlist_tiles base_size
SHORTLIST_SPECIAL_TILES = (15502, 15503, 15504)   # rows 248032..248079
TILE = 16
HEAD_64K_ROWS = 65280            # warpgrid: rows 0..65279 ...
HEAD_64K_SPECIALS_FROM = 248044  # ... plus every row from here up


# --------------------------------------------------------------------------
# Configuration and weights


@dataclass
class DrafterConfig:
    hidden: int = 2048
    layers: int = 5
    heads: int = 16
    kv_heads: int = 2
    head_dim: int = 128
    ffn: int = 6144
    rope_theta: float = 1e7
    block_size: int = 8
    conv_taps: int = 2
    conv_group: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    target_layers: tuple = (20, 24, 28, 32, 36)
    window: int = 2048
    causal: bool = True
    eps: float = 1e-6
    logit_scale: float = 1.0
    mask_token: int = MASK_TOKEN

    @property
    def groups(self) -> int:
        return self.hidden // self.conv_group


@dataclass
class DrafterWeights:
    """Float32 matrices `[out, in]` keyed by GGUF name, plus row readers for
    the two `[vocab, rank]` selector codebooks (kept quantized)."""
    tensors: dict
    predecessor_rows: object   # callable(ids) -> float32 [len(ids), rank]
    successor_rows: object

    def __getitem__(self, name):
        return self.tensors[name]


def _field_value(reader, name, default=None):
    field_ = reader.fields.get(name)
    if field_ is None:
        return default
    value = field_.contents()
    return value


def load_gguf_drafter(path) -> tuple[DrafterConfig, DrafterWeights]:
    """Reads RadixArk's drafter GGUF (`general.architecture = dflash`)."""
    from gguf import GGUFReader
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import dequantize

    reader = GGUFReader(str(path))
    arch = _field_value(reader, "general.architecture")
    if arch != "dflash":
        raise ValueError(f"{path}: general.architecture is {arch!r}, not 'dflash'")

    def kv(key, default=None):
        return _field_value(reader, f"dflash.{key}", default)

    cfg = DrafterConfig(
        hidden=int(kv("embedding_length")),
        layers=int(kv("block_count")),
        heads=int(kv("attention.head_count")),
        kv_heads=int(kv("attention.head_count_kv")),
        head_dim=int(kv("attention.key_length")),
        ffn=int(kv("feed_forward_length")),
        rope_theta=float(kv("rope.freq_base")),
        block_size=int(kv("block_size")),
        conv_taps=int(kv("conv_kernel_size")),
        conv_group=int(kv("conv_group_size")),
        selector_rank=int(kv("selector_rank")),
        selector_top_k=int(kv("selector_top_k")),
        target_layers=tuple(int(x) for x in kv("target_layers")),
        window=int(kv("attention.sliding_window")),
        causal=bool(kv("attention.causal", True)),
        eps=float(kv("attention.layer_norm_rms_epsilon")),
        logit_scale=float(kv("logit_scale", 1.0)),
        mask_token=int(kv("mask_token_id", MASK_TOKEN)),
    )
    if int(kv("rope.dimension_count", cfg.head_dim)) != cfg.head_dim:
        raise ValueError("this reference ropes all head dimensions; the GGUF says otherwise")

    plain = (GGMLQuantizationType.F32, GGMLQuantizationType.F16)

    def full(tensor):
        if tensor.tensor_type in plain:
            return np.asarray(tensor.data, dtype=np.float32)
        return np.asarray(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32)

    def row_reader(tensor):
        def rows(ids):
            ids = np.asarray(ids, dtype=np.int64)
            if tensor.tensor_type in plain:
                return np.asarray(tensor.data[ids], dtype=np.float32)
            return np.asarray(dequantize(tensor.data[ids], tensor.tensor_type), dtype=np.float32)
        return rows

    tensors = {}
    codebooks = {}
    for tensor in reader.tensors:
        if tensor.name in ("selector_predecessor.weight", "selector_successor.weight"):
            codebooks[tensor.name] = row_reader(tensor)
        else:
            tensors[tensor.name] = full(tensor)
    weights = DrafterWeights(tensors, codebooks["selector_predecessor.weight"],
                             codebooks["selector_successor.weight"])
    check_shapes(cfg, weights)
    return cfg, weights


def load_installed_drafter(directory) -> tuple[DrafterConfig, DrafterWeights]:
    """Reads a drafter installed by `TinyTitanRepack --input-gguf` (manifest
    `GTURBO-DFLASH`, `drafter_weights.bin` in the resident index format):
    the weights the Metal drafter runs, 8-bit affine group 64 for matrices and
    fp32 for vectors. Compared with the GGUF this measures the requantization."""
    directory = pathlib.Path(directory)
    m = json.loads((directory / "manifest.json").read_text())
    if m.get("magic") != "GTURBO-DFLASH":
        raise ValueError(f"{directory}: not an installed DFlash drafter")
    cfg = DrafterConfig(
        hidden=m["hiddenSize"], layers=m["numLayers"], heads=m["numHeads"], kv_heads=m["numKVHeads"],
        head_dim=m["headDim"], ffn=m["ffnIntermediate"], rope_theta=m["ropeTheta"],
        block_size=m["blockSize"], conv_taps=m["convTaps"], conv_group=m["convGroupSize"],
        selector_rank=m["selectorRank"], selector_top_k=m["selectorTopK"],
        target_layers=tuple(m["targetLayers"]), window=m["slidingWindow"], causal=m["causal"],
        eps=m["rmsEps"], logit_scale=m["logitScale"], mask_token=m["maskTokenID"])
    mm = np.memmap(directory / "drafter_weights.bin", dtype=np.uint8, mode="r")
    index_size, _resident, count = np.frombuffer(mm[:24].tobytes(), dtype="<u8")
    entries = {}
    for i in range(int(count)):
        raw = mm[24 + 72 * i:24 + 72 * (i + 1)].tobytes()
        name_off, name_len = np.frombuffer(raw[:4], "<u4")[0], np.frombuffer(raw[4:6], "<u2")[0]
        dtype = raw[6]
        off, size = np.frombuffer(raw[8:24], "<u8")
        shape = tuple(int(d) for d in np.frombuffer(raw[24:40], "<u4") if d)
        s_off, s_size, b_off, b_size = np.frombuffer(raw[40:72], "<u8")
        name = mm[name_off:name_off + name_len].tobytes().decode()
        entries[name] = (dtype, int(off), int(size), shape, int(s_off), int(s_size), int(b_off), int(b_size))

    def rows_of(name, ids=None):
        dtype, off, size, shape, s_off, _s, b_off, _b = entries[name]
        if dtype == 3:
            return np.frombuffer(mm[off:off + size].tobytes(), "<f4").reshape(shape).copy()
        rows, cols = shape
        groups = cols // 64
        ids = np.arange(rows) if ids is None else np.asarray(ids, dtype=np.int64)
        codes = np.asarray(mm[off:off + size]).reshape(rows, cols)[ids].astype(np.float32)
        sc = _bf16(np.asarray(mm[s_off:s_off + rows * groups * 2]).view("<u2").reshape(rows, groups)[ids])
        bi = _bf16(np.asarray(mm[b_off:b_off + rows * groups * 2]).view("<u2").reshape(rows, groups)[ids])
        return (codes.reshape(len(ids), groups, 64) * sc[:, :, None] + bi[:, :, None]).reshape(len(ids), cols)

    tensors = {name: rows_of(name) for name in entries
               if name not in ("selector_predecessor.weight", "selector_successor.weight")}
    weights = DrafterWeights(tensors, lambda ids: rows_of("selector_predecessor.weight", ids),
                             lambda ids: rows_of("selector_successor.weight", ids))
    check_shapes(cfg, weights)
    return cfg, weights


def check_shapes(cfg: DrafterConfig, w: DrafterWeights):
    D, H, KV, hd, F = cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.ffn
    expected = {
        "fc.weight": (D, D * len(cfg.target_layers)),
        "enc.output_norm.weight": (D,),
        "output_norm.weight": (D,),
        "selector_hidden.weight": (cfg.selector_rank, D),
    }
    for l in range(cfg.layers):
        b = f"blk.{l}."
        expected.update({
            b + "attn_norm.weight": (D,), b + "ffn_norm.weight": (D,),
            b + "attn_conv_base": (2, cfg.conv_taps, D), b + "ffn_conv_base": (2, cfg.conv_taps, D),
            b + "attn_conv_proj.weight": (2 * cfg.conv_taps * cfg.groups, D),
            b + "ffn_conv_proj.weight": (2 * cfg.conv_taps * cfg.groups, D),
            b + "attn_q.weight": (H * hd, D), b + "attn_k.weight": (KV * hd, D),
            b + "attn_v.weight": (KV * hd, D), b + "attn_output.weight": (D, H * hd),
            b + "attn_q_norm.weight": (hd,), b + "attn_k_norm.weight": (hd,),
            b + "ffn_gate.weight": (F, D), b + "ffn_up.weight": (F, D), b + "ffn_down.weight": (D, F),
        })
    for name, shape in expected.items():
        if name not in w.tensors:
            raise ValueError(f"drafter weights lack {name}")
        if tuple(w.tensors[name].shape) != shape:
            raise ValueError(f"{name}: shape {tuple(w.tensors[name].shape)}, expected {shape}")


# --------------------------------------------------------------------------
# The target's embedding and LM head


def _bf16(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


class GTurboTarget:
    """The target's `embed_tokens` and `lm_head` rows from a Stowaway install.

    Reads `model_weights.bin` through `tools/gturbo_reader.py`'s index, but
    dequantizes by row range instead of whole tensors (each is 248320 x 2048,
    2 GB as float32). Affine tensors: groups of 64 along the row, bf16 scale
    and bias per group, 8 or 4 bits a value (low nibble first).
    """

    GROUP = 64

    def __init__(self, directory, embed_name=None, head_name=None):
        sys.path.insert(0, str(ROOT / "tools"))
        from gturbo_reader import GTurboWeights
        self.weights = GTurboWeights(directory)
        self.mm = np.memmap(self.weights.path, dtype=np.uint8, mode="r")
        self.embed = self._entry(embed_name, "embed_tokens.weight")
        self.head = self._entry(head_name, "lm_head.weight")
        self.vocab, self.hidden = self.head["shape"][0], self.head["shape"][1]

    def _entry(self, name, suffix):
        if name is not None:
            return self.weights.entries[name]
        matches = [n for n in self.weights.entries
                   if n.endswith(suffix) and "per_layer" not in n and "mtp" not in n]
        if len(matches) != 1:
            raise ValueError(f"expected one tensor ending {suffix!r}, found {matches}; "
                             "name it with --embed-name / --head-name")
        return self.weights.entries[matches[0]]

    def _rows(self, e, start, stop):
        rows, cols = e["shape"][0], e["shape"][1]
        n = stop - start
        dtype = e["dtype"]
        if dtype in (1, 2, 3):   # bf16, fp16, fp32
            size = {1: 2, 2: 2, 3: 4}[dtype]
            raw = self.mm[e["offset"] + start * cols * size:e["offset"] + stop * cols * size]
            if dtype == 1:
                return _bf16(raw.view(np.uint16)).reshape(n, cols)
            return raw.view(np.float16 if dtype == 2 else np.float32).astype(np.float32).reshape(n, cols)
        if e["scale_size"] == 0:
            raise ValueError("a raw u32 tensor is not an embedding or a head")
        row_bytes = e["size"] // rows
        groups = cols // self.GROUP
        raw = self.mm[e["offset"] + start * row_bytes:e["offset"] + stop * row_bytes].reshape(n, row_bytes)
        if row_bytes == cols:
            q = raw
        elif row_bytes == cols // 2:
            q = np.empty((n, cols), dtype=np.uint8)
            q[:, 0::2] = raw & 0x0F
            q[:, 1::2] = raw >> 4
        else:
            raise ValueError(f"{row_bytes} bytes a row for {cols} values is neither 4- nor 8-bit")
        scales = _bf16(self.mm[e["scale_offset"] + start * groups * 2:
                               e["scale_offset"] + stop * groups * 2].view(np.uint16)).reshape(n, groups)
        biases = _bf16(self.mm[e["bias_offset"] + start * groups * 2:
                               e["bias_offset"] + stop * groups * 2].view(np.uint16)).reshape(n, groups)
        out = q.astype(np.float32).reshape(n, groups, self.GROUP)
        return (out * scales[:, :, None] + biases[:, :, None]).reshape(n, cols)

    def embed_rows(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        unique, inverse = np.unique(ids, return_inverse=True)
        table = np.stack([self._rows(self.embed, int(i), int(i) + 1)[0] for i in unique])
        return table[inverse]

    def head_blocks(self, block_rows):
        for start in range(0, self.vocab, block_rows):
            stop = min(self.vocab, start + block_rows)
            yield start, self._rows(self.head, start, stop)


class GGUFTarget:
    """The same rows from a target GGUF (`token_embd.weight`, `output.weight`)."""

    def __init__(self, path):
        from gguf import GGUFReader
        from gguf.quants import dequantize
        self._dequantize = dequantize
        reader = GGUFReader(str(path))
        tensors = {t.name: t for t in reader.tensors}
        self.embed = tensors["token_embd.weight"]
        self.head = tensors.get("output.weight", self.embed)
        self.vocab = self.head.data.shape[0]

    def _rows(self, tensor, rows):
        from gguf.constants import GGMLQuantizationType
        data = tensor.data[rows]
        if tensor.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            return np.asarray(data, dtype=np.float32)
        return np.asarray(self._dequantize(data, tensor.tensor_type), dtype=np.float32)

    def embed_rows(self, ids):
        return self._rows(self.embed, np.asarray(ids, dtype=np.int64))

    def head_blocks(self, block_rows):
        for start in range(0, self.vocab, block_rows):
            stop = min(self.vocab, start + block_rows)
            yield start, self._rows(self.head, slice(start, stop))


# --------------------------------------------------------------------------
# The activation dump


@dataclass
class Dump:
    tokens: np.ndarray              # [n] input token at each position
    taps: np.ndarray                # [n, 5 * hidden] float32
    logits_positions: list = field(default_factory=list)
    directory: pathlib.Path | None = None

    def logits(self, position):
        path = self.directory / f"pos{position}" / "logits.f16"
        return np.fromfile(path, dtype="<f2").astype(np.float32)


def load_dump(directory, target_layers, hidden) -> Dump:
    """Reads `pos{p}/token.txt` and `pos{p}/L{L}_attn_in.f16` for every
    position. Positions must run 0…n-1 without gaps: the context is every
    committed token, and a missing one would shift every later key."""
    directory = pathlib.Path(directory)
    positions = sorted(int(m.group(1)) for d in directory.iterdir()
                       if (m := re.fullmatch(r"pos(\d+)", d.name)) and d.is_dir())
    if not positions:
        raise ValueError(f"{directory}: no pos<N> directories")
    if positions != list(range(len(positions))):
        missing = sorted(set(range(positions[-1] + 1)) - set(positions))[:10]
        raise ValueError(f"{directory}: positions are not contiguous from 0 (missing {missing}...)")
    n = len(positions)
    tokens = np.empty(n, dtype=np.int64)
    taps = np.empty((n, hidden * len(target_layers)), dtype=np.float32)
    logits_positions = []
    for p in positions:
        pdir = directory / f"pos{p}"
        tokens[p] = int((pdir / "token.txt").read_text().split()[0])
        for i, layer in enumerate(target_layers):
            path = pdir / f"L{layer}_attn_in.f16"
            if not path.exists():
                raise ValueError(f"{path} is missing: dump with TINYTITAN_ACT_DUMP_LAYERS>={max(target_layers)} "
                                 "and TINYTITAN_SEQUENTIAL_PREFILL=1 (the prefill path dumps no GDN-layer input)")
            values = np.fromfile(path, dtype="<f2")
            if values.size != hidden:
                raise ValueError(f"{path}: {values.size} values, expected {hidden}")
            taps[p, i * hidden:(i + 1) * hidden] = values
        if (pdir / "logits.f16").exists():
            logits_positions.append(p)
    return Dump(tokens, taps, logits_positions, directory)


# --------------------------------------------------------------------------
# Building blocks


def rms_norm(x, weight, eps):
    x64 = x.astype(np.float64)
    scale = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 * scale).astype(np.float32) * weight


def rope_neox(x, positions, theta):
    """NeoX rotary over the whole last dimension: pairs `(i, i + d/2)`.
    `x` is `[..., n, heads, d]` with `positions` broadcastable to `[..., n]`."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = theta ** (-np.arange(0, d, 2, dtype=np.float64) / d)
    angles = np.asarray(positions, dtype=np.float64)[..., None] * inv_freq   # [..., n, half]
    cos = np.cos(angles)[..., None, :].astype(np.float32)
    sin = np.sin(angles)[..., None, :].astype(np.float32)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def grouped_conv(x, base, delta, group):
    """SGLang `_grouped_conv` over one block per row of `x`.

    `x`: `[A, B, D]` (A blocks of B positions); `base`: `[taps, D]` (one side
    of the static kernel); `delta`: `[A, B, taps, G]`. Position `t` of a block
    mixes `x[t - tap]` for every tap with `t >= tap`: nothing crosses a block.
    """
    taps = base.shape[0]
    coefficients = base[None, None] + np.repeat(delta, group, axis=-1)   # [A, B, taps, D]
    out = coefficients[:, :, 0] * x
    for tap in range(1, taps):
        shifted = np.zeros_like(x)
        shifted[:, tap:] = x[:, :-tap]
        out = out + coefficients[:, :, tap] * shifted
    return out


def silu(x):
    return x / (1.0 + np.exp(-x))


def softmax(x, axis=-1):
    x64 = x.astype(np.float64)
    x64 = x64 - np.max(x64, axis=axis, keepdims=True)
    e = np.exp(x64)
    return e / np.sum(e, axis=axis, keepdims=True)


# --------------------------------------------------------------------------
# The drafter


class Drafter:
    def __init__(self, cfg: DrafterConfig, weights: DrafterWeights, block_attention="causal"):
        if block_attention not in ("causal", "bidirectional"):
            raise ValueError("block_attention is 'causal' or 'bidirectional'")
        self.cfg = cfg
        self.w = weights
        self.block_attention = block_attention
        self.ctx_k = None
        self.ctx_v = None

    # Context ---------------------------------------------------------------

    def commit_context(self, taps):
        """K/V for every position of `taps` (`[n, 5D]`), all layers at once."""
        cfg, w = self.cfg, self.w
        c = rms_norm(taps @ w["fc.weight"].T, w["enc.output_norm.weight"], cfg.eps)
        n = c.shape[0]
        positions = np.arange(n)
        self.ctx_k, self.ctx_v = [], []
        for l in range(cfg.layers):
            b = f"blk.{l}."
            k = (c @ w[b + "attn_k.weight"].T).reshape(n, cfg.kv_heads, cfg.head_dim)
            k = rms_norm(k, w[b + "attn_k_norm.weight"], cfg.eps)
            self.ctx_k.append(rope_neox(k, positions, cfg.rope_theta))
            self.ctx_v.append((c @ w[b + "attn_v.weight"].T).reshape(n, cfg.kv_heads, cfg.head_dim))
        return c

    # Draft pass ------------------------------------------------------------

    def _attention(self, l, x, positions, anchors, trace=None):
        cfg, w = self.cfg, self.w
        b = f"blk.{l}."
        A, B, _ = x.shape
        H, KV, hd = cfg.heads, cfg.kv_heads, cfg.head_dim
        q = (x @ w[b + "attn_q.weight"].T).reshape(A, B, H, hd)
        k = (x @ w[b + "attn_k.weight"].T).reshape(A, B, KV, hd)
        v = (x @ w[b + "attn_v.weight"].T).reshape(A, B, KV, hd)
        q = rope_neox(rms_norm(q, w[b + "attn_q_norm.weight"], cfg.eps), positions, cfg.rope_theta)
        k = rope_neox(rms_norm(k, w[b + "attn_k_norm.weight"], cfg.eps), positions, cfg.rope_theta)
        if trace is not None:
            trace[f"L{l}_q"], trace[f"L{l}_k"], trace[f"L{l}_v"] = q[0], k[0], v[0]
        group = H // KV
        scale = 1.0 / math.sqrt(hd)
        out = np.empty((A, B, H, hd), dtype=np.float32)
        rows = np.arange(B)
        for a in range(A):
            p = int(anchors[a])
            lo = max(0, p - (cfg.window - 1))
            keys = np.concatenate([self.ctx_k[l][lo:p], k[a]], axis=0)      # [Lc + B, KV, hd]
            values = np.concatenate([self.ctx_v[l][lo:p], v[a]], axis=0)
            key_pos = np.concatenate([np.arange(lo, p), p + rows])
            query_pos = p + rows
            allowed = key_pos[None, :] >= query_pos[:, None] - (cfg.window - 1)
            in_block = np.arange(keys.shape[0]) >= (p - lo)
            if self.block_attention == "causal":
                allowed &= ~in_block[None, :] | (key_pos[None, :] <= query_pos[:, None])
            keys_h = np.repeat(keys, group, axis=1)                            # [L, H, hd]
            values_h = np.repeat(values, group, axis=1)
            scores = np.einsum("bhd,lhd->hbl", q[a], keys_h) * scale
            scores = np.where(allowed[None], scores, -np.inf)
            probs = softmax(scores, axis=-1).astype(np.float32)
            out[a] = np.einsum("hbl,lhd->bhd", probs, values_h)
        return out.reshape(A, B, H * hd) @ w[b + "attn_output.weight"].T

    def block_hidden(self, anchors, anchor_tokens, embed_rows, block_size=None, trace=None):
        """Final-normed drafter output `[A, B, D]` for blocks at `anchors`.

        `trace`, if a dict, receives the first block's intermediates.
        """
        cfg, w = self.cfg, self.w
        B = block_size or cfg.block_size
        anchors = np.asarray(anchors, dtype=np.int64)
        A = anchors.shape[0]
        if self.ctx_k is None:
            raise RuntimeError("commit_context first")
        if int(anchors.max()) > self.ctx_k[0].shape[0]:
            raise ValueError("an anchor lies past the committed context")
        ids = np.full((A, B), cfg.mask_token, dtype=np.int64)
        ids[:, 0] = anchor_tokens
        positions = anchors[:, None] + np.arange(B)[None, :]
        residual = embed_rows(ids.reshape(-1)).reshape(A, B, cfg.hidden).astype(np.float32)
        G, taps = cfg.groups, cfg.conv_taps
        pending = None
        for l in range(cfg.layers):
            b = f"blk.{l}."
            if pending is not None:
                residual = residual + pending
            if trace is not None:
                trace[f"L{l}_residual_in"] = residual[0]
            xa = rms_norm(residual, w[b + "attn_norm.weight"], cfg.eps)
            dyn = (xa @ w[b + "attn_conv_proj.weight"].T).reshape(A, B, 2, taps, G)
            base = w[b + "attn_conv_base"]
            xc = grouped_conv(xa, base[0], dyn[:, :, 0], cfg.conv_group)
            o = self._attention(l, xc, positions, anchors, trace)
            oc = grouped_conv(o, base[1], dyn[:, :, 1], cfg.conv_group)
            residual = residual + oc
            xf = rms_norm(residual, w[b + "ffn_norm.weight"], cfg.eps)
            dyn2 = (xf @ w[b + "ffn_conv_proj.weight"].T).reshape(A, B, 2, taps, G)
            base2 = w[b + "ffn_conv_base"]
            xc2 = grouped_conv(xf, base2[0], dyn2[:, :, 0], cfg.conv_group)
            m = (silu(xc2 @ w[b + "ffn_gate.weight"].T) * (xc2 @ w[b + "ffn_up.weight"].T)) @ w[b + "ffn_down.weight"].T
            pending = grouped_conv(m, base2[1], dyn2[:, :, 1], cfg.conv_group)
            if trace is not None:
                trace[f"L{l}_attn_normed"] = xa[0]
                trace[f"L{l}_attn_dyn"] = dyn[0]
                trace[f"L{l}_attn_conv_in"] = xc[0]
                trace[f"L{l}_attn_out"] = o[0]
                trace[f"L{l}_attn_conv_out"] = oc[0]
                trace[f"L{l}_residual_after_attn"] = residual[0]
                trace[f"L{l}_ffn_normed"] = xf[0]
                trace[f"L{l}_ffn_dyn"] = dyn2[0]
                trace[f"L{l}_ffn_conv_in"] = xc2[0]
                trace[f"L{l}_mlp_out"] = m[0]
                trace[f"L{l}_mlp_conv_out"] = pending[0]
        out = rms_norm(residual + pending, w["output_norm.weight"], cfg.eps)
        if trace is not None:
            trace["final_hidden"] = out[0]
        return out

    # Selector --------------------------------------------------------------

    def lattice_rows(self, hidden_rows, candidates, unary, prev_tokens):
        """Edge scores for one walk step, for many rows at once.

        `hidden_rows`: `[R, D]` drafter rows; `candidates`, `unary`: `[R, K]`;
        `prev_tokens`: `[R]` the predecessor token of each row's step.
        Returns `[R, K]`: `unary + Σ_r pred[prev][r] · h[r] · succ[cand][r]`.
        """
        h = hidden_rows @ self.w["selector_hidden.weight"].T                 # [R, rank]
        pred = self.w.predecessor_rows(prev_tokens)                           # [R, rank]
        succ = self.w.successor_rows(candidates.reshape(-1)).reshape(*candidates.shape, -1)
        return unary + np.einsum("rk,rck->rc", pred * h, succ)

    def walk(self, hidden, candidates, unary, anchor_tokens, temperature=0.0, rng=None):
        """The selector walk over slots 1…B-1.

        `hidden`: `[A, S, D]` (S = B-1 rows); `candidates`, `unary`: `[A, S, K]`.
        Greedy at temperature 0. Otherwise each step samples from
        `softmax(score / T)` as SGLang's `sample_path` does. Returns drafts
        `[A, S]`, the chosen candidate index `[A, S]`, the walked score rows
        `[A, S, K]`, and the confidence feature `max softmax(row)` at T (1 for
        greedy) `[A, S]`.
        """
        A, S, K = candidates.shape
        drafts = np.empty((A, S), dtype=np.int64)
        chosen = np.empty((A, S), dtype=np.int64)
        rows = np.empty((A, S, K), dtype=np.float64)
        prev = np.asarray(anchor_tokens, dtype=np.int64)
        for e in range(S):
            score = self.lattice_rows(hidden[:, e], candidates[:, e], unary[:, e], prev)
            rows[:, e] = score
            if temperature > 0:
                probs = softmax(score / temperature, axis=-1)
                u = rng.random(A)
                index = np.minimum((u[:, None] >= np.cumsum(probs, axis=-1)).sum(axis=-1), K - 1)
            else:
                index = np.argmax(score, axis=-1)
            chosen[:, e] = index
            drafts[:, e] = candidates[np.arange(A), e, index]
            prev = drafts[:, e]
        t = temperature if temperature > 0 else 1.0
        confidence = softmax(rows / t, axis=-1).max(axis=-1)
        return drafts, chosen, rows, confidence


# --------------------------------------------------------------------------
# Candidates from the target's head, three ways


def head_variant_masks(variants, start, stop, anchor_tiles):
    """Per variant, a mask over head rows `[start, stop)`: None (every row),
    a `[rows]` bool (same for every row), or a `[A, rows]` bool (per anchor)."""
    rows = np.arange(start, stop)
    masks = {}
    for variant in variants:
        if variant == "full":
            masks[variant] = None
        elif variant == "64k":
            masks[variant] = (rows < HEAD_64K_ROWS) | (rows >= HEAD_64K_SPECIALS_FROM)
        elif variant == "shortlist":
            masks[variant] = anchor_tiles[:, rows // TILE]
        else:
            raise ValueError(f"unknown head variant {variant!r}")
    return masks


def shortlist_tiles(tokens, anchors, vocab):
    """coastline-mlx's shortlist for each anchor: the first 32K rows, the
    special tiles, and the tile of every token up to and including the
    anchor. `[A, vocab / 16]` bool."""
    tiles = vocab // TILE
    base = np.zeros(tiles, dtype=bool)
    base[:SHORTLIST_BASE_ROWS // TILE] = True
    for tile in SHORTLIST_SPECIAL_TILES:
        if tile < tiles:
            base[tile] = True
    out = np.empty((len(anchors), tiles), dtype=bool)
    seen = base.copy()
    order = np.argsort(anchors)
    upto = 0
    for index in order:
        p = int(anchors[index])
        while upto <= p:
            seen[int(tokens[upto]) // TILE] = True
            upto += 1
        out[index] = seen
    return out


def head_top_k(rows_hidden, target, variants, anchor_tiles, rows_per_anchor, top_k, block_rows, logit_scale):
    """Streams the target head once and keeps each variant's top `top_k`
    ids and logits for every row. `rows_hidden`: `[R, D]`, R = A x rows_per_anchor."""
    R = rows_hidden.shape[0]
    best = {v: (np.full((R, top_k), -np.inf, dtype=np.float32),
                np.full((R, top_k), -1, dtype=np.int64)) for v in variants}
    for start, weights in target.head_blocks(block_rows):
        stop = start + weights.shape[0]
        logits = (rows_hidden @ weights.T) * logit_scale                     # [R, rows]
        masks = head_variant_masks(variants, start, stop, anchor_tiles)
        for variant in variants:
            mask = masks[variant]
            block = logits
            if mask is not None:
                if mask.ndim == 2:
                    mask = np.repeat(mask, rows_per_anchor, axis=0)
                block = np.where(mask, logits, -np.inf)
            k = min(top_k, block.shape[1])
            index = np.argpartition(-block, k - 1, axis=1)[:, :k]
            values = np.take_along_axis(block, index, axis=1)
            vals, ids = best[variant]
            all_vals = np.concatenate([vals, values], axis=1)
            all_ids = np.concatenate([ids, index + start], axis=1)
            keep = np.argpartition(-all_vals, top_k - 1, axis=1)[:, :top_k]
            best[variant] = (np.take_along_axis(all_vals, keep, axis=1),
                             np.take_along_axis(all_ids, keep, axis=1))
    for variant in variants:
        vals, ids = best[variant]
        order = np.lexsort((ids, -vals), axis=1)
        best[variant] = (np.take_along_axis(vals, order, axis=1), np.take_along_axis(ids, order, axis=1))
    return best


# --------------------------------------------------------------------------
# Scoring


def accepted_lengths(drafts, tokens, anchors):
    """Leading drafts equal to the dumped tokens, per anchor (0…S)."""
    A, S = drafts.shape
    truth = np.stack([tokens[anchors + i + 1] for i in range(S)], axis=1)
    match = drafts == truth
    lengths = np.where(match.all(axis=1), S, np.argmin(match, axis=1))
    return lengths


def acceptance_summary(lengths, S):
    """Cumulative P(first i accepted) for i = 1…S, and tokens a pass
    (1 + min(accepted, k)) for verify lengths k = 1…S."""
    lengths = np.asarray(lengths)
    if lengths.size == 0:
        return {"anchors": 0}
    return {
        "anchors": int(lengths.size),
        "cumulative": [float(np.mean(lengths >= i)) for i in range(1, S + 1)],
        "tokens_per_pass": {k: float(np.mean(1 + np.minimum(lengths, k))) for k in range(1, S + 1)},
    }


def filtered_probs(logits, temperature, top_k=0, top_p=1.0):
    """Temperature, then top-k, then top-p, renormalized. An approximation of
    Stowaway's sampler (no min-p, no penalties)."""
    z = logits.astype(np.float64) / temperature
    if 0 < top_k < z.size:
        kth = np.partition(z, -top_k)[-top_k]
        z = np.where(z >= kth, z, -np.inf)
    p = softmax(z)
    if 0 < top_p < 1:
        order = np.argsort(-p)
        cumulative = np.cumsum(p[order])
        keep = cumulative - p[order] < top_p
        mask = np.zeros_like(p, dtype=bool)
        mask[order[keep]] = True
        p = np.where(mask, p, 0)
        p = p / p.sum()
    return p


def temperature_metrics(dump, anchors, drafts, candidates, slot_rows, temperatures, top_k, top_p, S):
    """Acceptance at temperature T where the dump holds the target's logits.

    First draft, exactly: `p_T(d1)` for argmax drafts, `Σ min(p_T, q_T)` for
    sampled drafts (`q_T` the selector's slot-0 row at T). And for argmax
    drafts, tokens a pass at verify length k, as a lower bound: the product
    of `p_T(d_j)` along the drafts, counted only while the earlier drafts
    equal the dumped tokens (beyond that the target's distribution was never
    computed, and the term is taken as 0).
    """
    have = set(dump.logits_positions)
    results = {}
    for T in temperatures:
        first_argmax, first_sampled = [], []
        expected = {k: [] for k in range(1, S + 1)}
        for a, p in enumerate(anchors):
            p = int(p)
            if p not in have:
                continue
            probs0 = filtered_probs(dump.logits(p), T, top_k, top_p)
            first_argmax.append(probs0[drafts[a, 0]])
            q = softmax(slot_rows[a, 0] / T)
            first_sampled.append(float(np.sum(np.minimum(probs0[candidates[a, 0]], q))))
            survive = 1.0
            running = []
            for j in range(S):
                position = p + j
                if j > 0 and (drafts[a, j - 1] != dump.tokens[p + j] or position not in have):
                    survive = 0.0
                if survive > 0:
                    pj = probs0 if j == 0 else filtered_probs(dump.logits(position), T, top_k, top_p)
                    survive *= float(pj[drafts[a, j]])
                running.append(survive)
            for k in range(1, S + 1):
                expected[k].append(1.0 + sum(running[:k]))
        if first_argmax:
            results[str(T)] = {
                "anchors": len(first_argmax),
                "first_draft_argmax_p": float(np.mean(first_argmax)),
                "first_draft_sampled_overlap": float(np.mean(first_sampled)),
                "tokens_per_pass_lower_bound_argmax": {k: float(np.mean(v)) for k, v in expected.items()},
            }
    return results


# --------------------------------------------------------------------------
# Command line


def parse_list(text, cast):
    return [cast(x) for x in text.split(",") if x.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dump", required=True, help="TINYTITAN_ACT_DUMP directory")
    parser.add_argument("--gguf", default=os.environ.get("TINYTITAN_DFLASH_GGUF"),
                        help="drafter GGUF, such as dflash-Qwen4-35B-A3B-Q8_0.gguf (default: $TINYTITAN_DFLASH_GGUF)")
    parser.add_argument("--drafter-install", help="read an installed drafter directory instead of the GGUF")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--target", help="Stowaway Qwen4 install directory")
    source.add_argument("--target-gguf", help="target GGUF (token_embd / output)")
    parser.add_argument("--embed-name", help="embedding tensor name in the install")
    parser.add_argument("--head-name", help="LM head tensor name in the install")
    parser.add_argument("--prompt-tokens", type=int, default=None,
                        help="prompt length: anchors before it score teacher-forced text, after it the target's output")
    parser.add_argument("--first-anchor", type=int, default=1)
    parser.add_argument("--last-anchor", type=int, default=None)
    parser.add_argument("--anchor-stride", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=None, help="draft block (default: the GGUF's, 8)")
    parser.add_argument("--block-attention", choices=("causal", "bidirectional"), default="causal")
    parser.add_argument("--heads", default="full,64k,shortlist", help="head variants (default all three)")
    parser.add_argument("--head-block", type=int, default=8192, help="head rows per streamed block")
    parser.add_argument("--anchor-batch", type=int, default=64, help="anchors per draft batch")
    parser.add_argument("--temperatures", default="0.6,1.0",
                        help="temperatures for the logits-based metrics (needs logits.f16 in the dump)")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--sample-seed", type=int, default=None,
                        help="also walk the selector sampled at the first temperature, with this seed")
    parser.add_argument("--trace-anchor", type=int, default=None, help="save this anchor's intermediates")
    parser.add_argument("--trace-out", default="dflash_trace.npz")
    parser.add_argument("--save-drafts", help="npz of anchors, candidates, logits, lattice rows and drafts")
    parser.add_argument("--json", help="write the summary here")
    args = parser.parse_args(argv)
    if not (args.gguf or args.drafter_install):
        parser.error("name the drafter: --gguf (or TINYTITAN_DFLASH_GGUF), or --drafter-install")

    cfg, weights = (load_installed_drafter(args.drafter_install) if args.drafter_install
                    else load_gguf_drafter(args.gguf))
    block = args.block_size or cfg.block_size
    S = block - 1
    print(f"drafter {args.drafter_install or args.gguf}: {cfg.layers} layers, block {block}, taps {list(cfg.target_layers)}, "
          f"window {cfg.window}, causal {cfg.causal} (running {args.block_attention})")

    target = GTurboTarget(args.target, args.embed_name, args.head_name) if args.target else GGUFTarget(args.target_gguf)
    dump = load_dump(args.dump, cfg.target_layers, cfg.hidden)
    n = dump.tokens.shape[0]
    print(f"dump {args.dump}: {n} positions, logits at {len(dump.logits_positions)}")

    last = n - 1 - S if args.last_anchor is None else min(args.last_anchor, n - 1 - S)
    anchors = np.arange(max(args.first_anchor, 1), last + 1, args.anchor_stride, dtype=np.int64)
    if anchors.size == 0:
        print("no anchors: the dump is shorter than one block", file=sys.stderr)
        return 1

    drafter = Drafter(cfg, weights, args.block_attention)
    drafter.commit_context(dump.taps)

    if args.trace_anchor is not None:
        trace = {}
        a = np.array([args.trace_anchor])
        drafter.block_hidden(a, dump.tokens[a], target.embed_rows, block, trace)
        trace = {k: np.asarray(v) for k, v in trace.items() if v is not None}
        np.savez(args.trace_out, anchor=args.trace_anchor, **trace)
        print(f"wrote {len(trace)} intermediates of anchor {args.trace_anchor} to {args.trace_out}")

    hidden_parts = []
    for start in range(0, anchors.size, args.anchor_batch):
        batch = anchors[start:start + args.anchor_batch]
        out = drafter.block_hidden(batch, dump.tokens[batch], target.embed_rows, block)
        hidden_parts.append(out[:, 1:])
        print(f"  drafted {min(start + args.anchor_batch, anchors.size)}/{anchors.size} anchors", end="\r")
    print()
    hidden = np.concatenate(hidden_parts, axis=0)                     # [A, S, D]
    A = anchors.size

    variants = parse_list(args.heads, str)
    tiles = shortlist_tiles(dump.tokens, anchors, target.vocab) if "shortlist" in variants else None
    best = head_top_k(hidden.reshape(A * S, cfg.hidden), target, variants, tiles, S,
                      cfg.selector_top_k, args.head_block, cfg.logit_scale)

    regions = {"all": np.ones(A, dtype=bool)}
    if args.prompt_tokens is not None:
        # An anchor's drafts are scored against the dumped tokens after it:
        # all prompt text, or all the target's own output.
        regions["prompt"] = anchors + S < args.prompt_tokens
        regions["generated"] = anchors >= args.prompt_tokens - 1
    summary = {"dump": str(args.dump), "gguf": str(args.drafter_install or args.gguf), "block": block,
               "block_attention": args.block_attention, "anchors": int(A), "variants": {}}
    saved = {"anchors": anchors}
    temperatures = parse_list(args.temperatures, float)
    for variant in variants:
        unary, candidates = best[variant]
        unary = unary.reshape(A, S, -1).astype(np.float64)
        candidates = candidates.reshape(A, S, -1)
        drafts, chosen, rows, confidence = drafter.walk(hidden, candidates, unary, dump.tokens[anchors])
        plain = candidates[:, :, 0]
        entry = {}
        for name, draft_set in (("selector", drafts), ("top1", plain)):
            lengths = accepted_lengths(draft_set, dump.tokens, anchors)
            entry[name] = {region: acceptance_summary(lengths[mask], S) for region, mask in regions.items()}
        entry["mean_confidence"] = [float(x) for x in confidence.mean(axis=0)]
        if dump.logits_positions and temperatures:
            entry["temperature"] = temperature_metrics(dump, anchors, drafts, candidates, rows,
                                                       temperatures, args.top_k, args.top_p, S)
        if args.sample_seed is not None and temperatures:
            rng = np.random.default_rng(args.sample_seed)
            sampled, _, _, _ = drafter.walk(hidden, candidates, unary, dump.tokens[anchors],
                                            temperature=temperatures[0], rng=rng)
            lengths = accepted_lengths(sampled, dump.tokens, anchors)
            entry[f"sampled_T{temperatures[0]}_vs_dump"] = {
                region: acceptance_summary(lengths[mask], S) for region, mask in regions.items()}
            saved[f"{variant}_sampled_drafts"] = sampled
        summary["variants"][variant] = entry
        saved.update({f"{variant}_candidates": candidates, f"{variant}_unary": unary,
                      f"{variant}_lattice_rows": rows, f"{variant}_drafts": drafts,
                      f"{variant}_confidence": confidence})

    print("\nTokens a pass if every row is verified, greedy, against the dump "
          "(1 + accepted drafts, capped at k)")
    for variant, entry in summary["variants"].items():
        for name in ("selector", "top1"):
            for region, stats in entry[name].items():
                if not stats.get("anchors"):
                    continue
                cells = " ".join(f"k{k}={v:.2f}" for k, v in stats["tokens_per_pass"].items())
                cumulative = " ".join(f"{x:.2f}" for x in stats["cumulative"])
                print(f"{variant:>9} {name:>8} {region:>9} n={stats['anchors']:<5} {cells}")
                print(f"{'':>9} {'':>8} {'':>9} cumulative acceptance {cumulative}")
        for T, metrics in entry.get("temperature", {}).items():
            bound = " ".join(f"k{k}={v:.2f}" for k, v in metrics["tokens_per_pass_lower_bound_argmax"].items())
            print(f"{variant:>9} T={T}: first draft p(argmax) {metrics['first_draft_argmax_p']:.3f}, "
                  f"sampled overlap {metrics['first_draft_sampled_overlap']:.3f} "
                  f"(n={metrics['anchors']}); argmax tokens/pass >= {bound}")

    if args.save_drafts:
        np.savez(args.save_drafts, **saved)
        print(f"wrote {args.save_drafts}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(summary, indent=2, sort_keys=True, default=float))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
