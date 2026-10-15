#!/usr/bin/env python3.13
"""Re-round a 4-bit MLX checkpoint's routed experts with an importance matrix.

Plain MLX quantization (`mx.quantize`) picks each group's scale and bias from
the group's min and max and rounds every weight to the nearest level: it
minimises error in the *weights*, all weights alike. What the model's output
feels is `sum_i w_i * x_i`, and some input columns carry far larger `x_i` than
others. A llama.cpp importance matrix records, per expert, the mean square of
every input column over calibration text; this script searches each group's
(scale, bias) to minimise the error weighted by it -- the K-quant search
(`make_qkx3_quants` in llama.cpp), written for MLX's affine format.

The output is the *template* snapshot (e.g. Unsloth's UD-MLX-4bit) with only
`switch_mlp.{gate,up,down}_proj.{weight,scales,biases}` replaced, in exactly
MLX's 4-bit layout (groups of 64, bf16 scale and bias), so it imports with
`TinyTitanRepack --input-snapshot` and runs on the unchanged engine.

    python3.13 benchmark/calibrated_expert_quant.py check  --source <bf16-dir>
    python3.13 benchmark/calibrated_expert_quant.py build  --source <bf16-or-8bit-dir> \\
        --template <ud-dir> --imatrix <imatrix.gguf> --mode calibrated --out <dir>

`--mode plain` writes `mx.quantize` of the source instead: the control that
isolates the rounding from everything else. Needs MLX and numpy; the imatrix
is read with llama.cpp's gguf-py: an installed `gguf` package, or the
`gguf-py` folder of a llama.cpp checkout given by `--gguf-py` or
`LLAMA_CPP_GGUF_PY`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

GROUP = 64
BITS = 4
NMAX = (1 << BITS) - 1
PROJS = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}
PREFIX = "language_model.model.layers.{}.mlp.switch_mlp.{}"
EXPERT_BATCH = 16
# MLX keeps freed GPU buffers for reuse; uncapped, that cache grew with every
# layer and pushed a 16 GB Mac 6 GB into swap. One layer's work fits in 1 GiB.
mx.set_cache_limit(1 << 30)


# --- packing (MLX affine, 4-bit: eight values per uint32, low nibble first) ---

def pack4(levels: mx.array) -> mx.array:
    """(..., n) integer levels 0..15 -> (..., n/8) uint32."""
    q = levels.astype(mx.uint32).reshape(*levels.shape[:-1], -1, 8)
    shifts = mx.arange(8, dtype=mx.uint32) * 4
    return mx.sum(q << shifts, axis=-1).astype(mx.uint32)


def unpack4(packed: mx.array) -> mx.array:
    shifts = mx.arange(8, dtype=mx.uint32) * 4
    q = (packed[..., None] >> shifts) & 0xF
    return q.reshape(*packed.shape[:-1], -1)


# --- the search ---------------------------------------------------------------

def weighted_fit(x, w, levels):
    """Least-squares (scale, bias) for fixed levels, weights w, per group."""
    sw = mx.sum(w, -1)
    sl = mx.sum(w * levels, -1)
    sl2 = mx.sum(w * levels * levels, -1)
    sx = mx.sum(w * x, -1)
    sxl = mx.sum(w * x * levels, -1)
    det = sw * sl2 - sl * sl
    ok = det > 1e-20
    safe = mx.where(ok, det, 1.0)
    scale = mx.where(ok, (sw * sxl - sx * sl) / safe, 0.0)
    bias = mx.where(ok, (sl2 * sx - sl * sxl) / safe, 0.0)
    return scale, bias


def levels_for(x, scale, bias):
    safe = mx.where(mx.abs(scale) > 1e-30, scale, 1.0)
    return mx.clip(mx.round((x - bias[..., None]) / safe[..., None]), 0, NMAX)


def werr(x, w, scale, bias, levels):
    d = scale[..., None] * levels + bias[..., None] - x
    return mx.sum(w * d * d, -1)


def calibrated_groups(x: mx.array, imp: mx.array):
    """x: (..., 64) float32 groups; imp: same shape, column importance.

    Returns levels, scale, bias (bf16-rounded, which is what decode uses) and
    the weighted error of plain rounding and of the result, per group.
    """
    # llama.cpp's Q4_K weighting: importance times sqrt(sigma^2 + x^2).
    sigma2 = mx.mean(x * x, -1, keepdims=True)
    w = imp * mx.sqrt(sigma2 + x * x)

    # Candidate 0 is plain MLX rounding, so the result can never be worse
    # than `mx.quantize` under the weighted error.
    flat = x.reshape(-1, x.shape[-1]).astype(mx.bfloat16)
    pq, ps, pb = mx.quantize(flat, group_size=GROUP, bits=BITS)
    best_l = unpack4(pq).reshape(x.shape).astype(mx.float32)
    best_s = ps.reshape(x.shape[:-1]).astype(mx.float32)
    best_b = pb.reshape(x.shape[:-1]).astype(mx.float32)
    plain_err = werr(x, w, best_s, best_b, best_l)
    best_e = plain_err

    lo = mx.min(x, -1)
    hi = mx.max(x, -1)
    span = mx.maximum(hi - lo, 1e-12)
    for step in range(21):  # iscale = (nmax + rdelta*step + rmin) / span
        iscale = (NMAX - 1.0 + 0.1 * step) / span
        lv = mx.clip(mx.round((x - lo[..., None]) * iscale[..., None]), 0, NMAX)
        s, b = weighted_fit(x, w, lv)
        s = s.astype(mx.bfloat16).astype(mx.float32)
        b = b.astype(mx.bfloat16).astype(mx.float32)
        lv = levels_for(x, s, b)          # re-round against the stored scale
        e = werr(x, w, s, b, lv)
        better = e < best_e
        best_e = mx.where(better, e, best_e)
        best_s = mx.where(better, s, best_s)
        best_b = mx.where(better, b, best_b)
        best_l = mx.where(better[..., None], lv, best_l)
        # MLX is lazy: without this the 21 candidates pile up into one graph
        # (measured 26 GB peak and 207 s for a single layer's down_proj).
        mx.eval(best_e, best_s, best_b, best_l)
    return best_l, best_s, best_b, plain_err, best_e


# --- I/O ----------------------------------------------------------------------

class Source:
    """A BF16 or MLX-quantized snapshot; returns any tensor as float32."""

    def __init__(self, root: Path):
        self.root = root
        index = json.loads((root / "model.safetensors.index.json").read_text())
        self.map = index["weight_map"]
        self.cache: dict[str, dict] = {}

    def _file(self, name):
        shard = self.map[name]
        if shard not in self.cache:
            self.cache.clear()  # one shard resident at a time
            self.cache[shard] = mx.load(str(self.root / shard))
        return self.cache[shard]

    def experts(self, layer: int, proj: str) -> mx.array:
        base = PREFIX.format(layer, proj)
        t = self._file(base + ".weight")[base + ".weight"]
        if base + ".scales" in self.map:  # quantized source: dequantize it
            bits = 32 * t.shape[-1] // (self._file(base + ".scales")[base + ".scales"].shape[-1] * GROUP)
            s = self._file(base + ".scales")[base + ".scales"]
            b = self._file(base + ".biases")[base + ".biases"]
            t = mx.dequantize(t, s, b, group_size=GROUP, bits=bits)
        return t


def load_imatrix(path: Path, gguf_py: str | None) -> dict[str, np.ndarray]:
    if gguf_py:
        sys.path.insert(0, gguf_py)
    try:
        import gguf  # noqa: E402  (llama.cpp's reader)
    except ImportError:
        sys.exit("cannot import gguf: pass --gguf-py <llama.cpp>/gguf-py, set "
                 "LLAMA_CPP_GGUF_PY, or install the gguf package")
    reader = gguf.GGUFReader(str(path))
    sums, counts = {}, {}
    for t in reader.tensors:
        if t.name.endswith(".in_sum2"):
            sums[t.name[:-len(".in_sum2")]] = np.array(t.data, dtype=np.float32)
        elif t.name.endswith(".counts"):
            counts[t.name[:-len(".counts")]] = np.array(t.data, dtype=np.float32)
    out = {}
    for name, s in sums.items():
        c = counts[name].reshape(-1)
        s = s.reshape(c.size, -1) if c.size > 1 else s.reshape(1, -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            imp = s / c[:, None]
        # An expert the calibration text never routed to has no data: give it
        # the layer's average importance rather than nothing.
        unseen = ~(c > 0)
        if unseen.any():
            imp[unseen] = imp[~unseen].mean(axis=0) if (~unseen).any() else 1.0
        out[name] = imp
    return out


def quantize_layer_proj(src: Source, imatrix, layer: int, proj: str, mode: str):
    w = src.experts(layer, proj).astype(mx.float32)        # (E, out, in)
    n_exp, rows, cols = w.shape
    if mode == "plain":
        q, s, b = mx.quantize(w.astype(mx.bfloat16), group_size=GROUP, bits=BITS)
        mx.eval(q, s, b)
        return q, s, b, None
    imp_all = mx.array(imatrix[f"blk.{layer}.{PROJS[proj]}.weight"])  # (E, in)
    assert imp_all.shape == (n_exp, cols), (imp_all.shape, w.shape)
    qs, ss, bs = [], [], []
    plain_tot = calib_tot = 0.0
    for e0 in range(0, n_exp, EXPERT_BATCH):
        x = w[e0:e0 + EXPERT_BATCH].reshape(-1, rows, cols // GROUP, GROUP)
        imp = imp_all[e0:e0 + EXPERT_BATCH].reshape(-1, 1, cols // GROUP, GROUP)
        imp = mx.broadcast_to(imp, x.shape)
        lv, s, b, pe, ce = calibrated_groups(x, imp)
        q = pack4(lv.reshape(x.shape[0], rows, cols))
        qs.append(q)
        ss.append(s.astype(mx.bfloat16))
        bs.append(b.astype(mx.bfloat16))
        plain_tot += mx.sum(pe).item()
        calib_tot += mx.sum(ce).item()
    q = mx.concatenate(qs)
    s = mx.concatenate(ss).reshape(n_exp, rows, cols // GROUP)
    b = mx.concatenate(bs).reshape(n_exp, rows, cols // GROUP)
    mx.eval(q, s, b)
    return q, s, b, (plain_tot, calib_tot)


# --- commands -------------------------------------------------------------------

def cmd_check(args):
    """Packing round-trips mx.quantize bit for bit, and calibration only helps."""
    src = Source(Path(args.source))
    w = src.experts(args.layer, "down_proj")[:4].astype(mx.float32)
    q, s, b = mx.quantize(w.astype(mx.bfloat16), group_size=GROUP, bits=BITS)
    repacked = pack4(unpack4(q))
    same_bytes = bool(mx.all(repacked == q).item())
    # level * scale + bias in float32, rounded once to bf16 as MLX returns it.
    mine = (s.astype(mx.float32)[..., None] * unpack4(q).reshape(*s.shape, GROUP).astype(mx.float32)
            + b.astype(mx.float32)[..., None]).reshape(w.shape).astype(mx.bfloat16)
    theirs = mx.dequantize(q, s, b, group_size=GROUP, bits=BITS)
    equal = mx.mean((mine == theirs).astype(mx.float32)).item()
    print(f"dequantize: {100 * equal:.4f}% of values bit-identical to mx.dequantize")
    same_values = equal == 1.0
    print(f"pack/unpack reproduces mx.quantize bytes: {same_bytes}")
    print(f"dequantize formula matches mx.dequantize: {same_values}")
    if args.imatrix:
        imatrix = load_imatrix(Path(args.imatrix), args.gguf_py)
        t0 = time.time()
        _, _, _, (pe, ce) = quantize_layer_proj(src, imatrix, args.layer, args.proj, "calibrated")
        print(f"layer {args.layer} {args.proj}: weighted error plain {pe:.6g} -> "
              f"calibrated {ce:.6g} ({100 * (1 - ce / pe):.1f}% lower), {time.time() - t0:.1f}s")
    if args.template:
        tmpl = Source(Path(args.template))
        base = PREFIX.format(args.layer, "down_proj")
        tq = tmpl._file(base + ".weight")[base + ".weight"]
        full = src.experts(args.layer, "down_proj")
        pq, _, _ = mx.quantize(full.astype(mx.bfloat16), group_size=GROUP, bits=BITS)
        same = mx.mean((pq == tq).astype(mx.float32)).item()
        print(f"template experts equal plain mx.quantize of the source: {100 * same:.2f}% of words")
    return 0 if same_bytes and same_values else 1


def cmd_build(args):
    src = Source(Path(args.source))
    tmpl_root = Path(args.template)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    imatrix = load_imatrix(Path(args.imatrix), args.gguf_py) if args.mode == "calibrated" else None
    index = json.loads((tmpl_root / "model.safetensors.index.json").read_text())
    by_shard: dict[str, list[str]] = {}
    for name, shard in index["weight_map"].items():
        by_shard.setdefault(shard, []).append(name)
    for f in tmpl_root.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.startswith("."):
            shutil.copy2(f, out / f.name)
    report = {"mode": args.mode, "source": str(src.root), "template": str(tmpl_root),
              "imatrix": args.imatrix, "tensors": {}}
    started = time.time()
    # A projection's weight, scales and biases can land in different template
    # shards; the parts a later shard still needs are kept here until then.
    carried: dict[str, mx.array] = {}
    for shard, names in sorted(by_shard.items()):
        tensors = dict(mx.load(str(tmpl_root / shard)))
        done = set()
        for name in names:
            if ".switch_mlp." not in name or name in done:
                continue
            if name in carried:
                assert carried[name].shape == tensors[name].shape, (name, carried[name].shape)
                tensors[name] = carried.pop(name)
                done.add(name)
                continue
            parts = name.split(".")
            layer = int(parts[parts.index("layers") + 1])
            proj = parts[parts.index("switch_mlp") + 1]
            base = PREFIX.format(layer, proj)
            q, s, b, errs = quantize_layer_proj(src, imatrix, layer, proj, args.mode)
            for suffix, value in ((".weight", q), (".scales", s), (".biases", b)):
                key = base + suffix
                if key in tensors:
                    assert value.shape == tensors[key].shape, (key, value.shape)
                    tensors[key] = value
                    done.add(key)
                else:
                    carried[key] = value
            del q, s, b
            mx.clear_cache()
            if errs:
                report["tensors"][base] = {"plain": errs[0], "calibrated": errs[1]}
                print(f"  {base}: weighted error -{100 * (1 - errs[1] / errs[0]):.1f}%", flush=True)
        mx.save_safetensors(str(out / shard), tensors, metadata={"format": "mlx"})
        del tensors
        src.cache.clear()
        mx.clear_cache()
        print(f"{shard}: {len(done)} expert arrays replaced, "
              f"{time.time() - started:.0f}s elapsed", flush=True)
    assert not carried, sorted(carried)
    (out / "calibration-report.json").write_text(json.dumps(report, indent=1))
    return 0


# --- requant: move non-expert roles of a finished snapshot to 4 bits -----------

# MLX tensor (without .weight) -> imatrix tensor, per role. The output head has
# no imatrix entry (llama.cpp does not collect one for output.weight), so it is
# searched with uniform column importance.
ROLE_PATTERNS = {
    "head": [("language_model.lm_head", None)],
    "shared": [(f"language_model.model.layers.{{L}}.mlp.shared_expert.{p}_proj", f"blk.{{L}}.ffn_{p}_shexp")
               for p in ("gate", "up", "down")],
    "attn": [(f"language_model.model.layers.{{L}}.self_attn.{p}_proj", f"blk.{{L}}.attn_{g}")
             for p, g in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "output"))]
            + [(f"language_model.model.layers.{{L}}.linear_attn.{p}", f"blk.{{L}}.{g}")
               for p, g in (("in_proj_qkv", "attn_qkv"), ("in_proj_z", "attn_gate"),
                            ("in_proj_a", "ssm_alpha"), ("in_proj_b", "ssm_beta"),
                            ("out_proj", "ssm_out"))],
}
ROW_CHUNK = 4096


def quantize_matrix(w: mx.array, imp_cols):
    """(out, in) float32 -> 4-bit MLX affine, importance-weighted by column."""
    rows, cols = w.shape
    qs, ss, bs = [], [], []
    plain_tot = calib_tot = 0.0
    imp_row = mx.ones((cols,)) if imp_cols is None else mx.array(imp_cols)
    for r0 in range(0, rows, ROW_CHUNK):
        x = w[r0:r0 + ROW_CHUNK].reshape(-1, cols // GROUP, GROUP)
        imp = mx.broadcast_to(imp_row.reshape(1, cols // GROUP, GROUP), x.shape)
        lv, s, b, pe, ce = calibrated_groups(x, imp)
        qs.append(pack4(lv.reshape(x.shape[0], cols)))
        ss.append(s.astype(mx.bfloat16))
        bs.append(b.astype(mx.bfloat16))
        plain_tot += mx.sum(pe).item()
        calib_tot += mx.sum(ce).item()
        mx.clear_cache()
    q, s, b = mx.concatenate(qs), mx.concatenate(ss), mx.concatenate(bs)
    mx.eval(q, s, b)
    return q, s, b, (plain_tot, calib_tot)


def cmd_requant(args):
    """Copy a finished snapshot, re-quantizing the chosen roles to 4 bits from the source."""
    src_root, tmpl_root, out = Path(args.source), Path(args.template), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    imatrix = load_imatrix(Path(args.imatrix), args.gguf_py)
    src_map = json.loads((src_root / "model.safetensors.index.json").read_text())["weight_map"]
    index = json.loads((tmpl_root / "model.safetensors.index.json").read_text())
    layers = 1 + max(int(k.split(".layers.")[1].split(".")[0]) for k in index["weight_map"] if ".layers." in k)
    targets = {}
    for role in args.roles.split(","):
        for mlx_pat, im_pat in ROLE_PATTERNS[role]:
            for L in (range(layers) if "{L}" in mlx_pat else [None]):
                name = mlx_pat.format(L=L) if L is not None else mlx_pat
                # Only tensors the template stores quantized: one it keeps at
                # bf16 on purpose (the GDN a/b pair in the converter's builds)
                # must not be pushed down to 4 bits by a role pattern.
                if name + ".weight" in index["weight_map"] and name + ".scales" in index["weight_map"]:
                    targets[name] = im_pat.format(L=L) + ".weight" if im_pat else None
    for f in tmpl_root.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.startswith("."):
            shutil.copy2(f, out / f.name)
    # The per-tensor quantization overrides say 8 for these; they are 4 now.
    cfg = json.loads((out / "config.json").read_text())
    for key in ("quantization", "quantization_config"):
        q = cfg.get(key)
        if isinstance(q, dict):
            for name in targets:
                q[name] = {"group_size": GROUP, "bits": BITS}
    (out / "config.json").write_text(json.dumps(cfg, indent=4))
    by_shard: dict[str, list[str]] = {}
    for name, shard in index["weight_map"].items():
        by_shard.setdefault(shard, []).append(name)
    src_cache: dict[str, dict] = {}
    report = {"roles": args.roles, "tensors": {}}
    started = time.time()
    # Parts of a re-quantized tensor that live in a later template shard.
    carried: dict[str, mx.array] = {}
    for shard, names in sorted(by_shard.items()):
        tensors = dict(mx.load(str(tmpl_root / shard)))
        replaced = 0
        for key in [k for k in names if k in carried]:
            assert carried[key].shape == tensors[key].shape, (key, carried[key].shape)
            tensors[key] = carried.pop(key)
        bases = {n.rsplit(".", 1)[0] for n in names}
        for name in sorted(b for b in bases if b in targets and b not in report["tensors"]):
            sshard = src_map[name + ".weight"]
            if sshard not in src_cache:
                src_cache.clear()
                src_cache[sshard] = mx.load(str(src_root / sshard))
            w = src_cache[sshard][name + ".weight"]
            if name + ".scales" in src_map:
                # A quantized source (an 8-bit snapshot): dequantize it first.
                def part(suffix):
                    sh = src_map[name + suffix]
                    if sh not in src_cache:
                        src_cache[sh] = mx.load(str(src_root / sh))
                    return src_cache[sh][name + suffix]
                sc = part(".scales")
                bits = 32 * w.shape[-1] // (sc.shape[-1] * GROUP)
                w = mx.dequantize(w, sc, part(".biases"), group_size=GROUP, bits=bits)
            w = w.astype(mx.float32)
            imp = imatrix[targets[name]][0] if targets[name] else None
            q, s, b, (pe, ce) = quantize_matrix(w, imp)
            for suffix, value in ((".weight", q), (".scales", s), (".biases", b)):
                if name + suffix in tensors:
                    assert value.shape == tensors[name + suffix].shape, (name + suffix, value.shape)
                    tensors[name + suffix] = value
                else:
                    carried[name + suffix] = value
            report["tensors"][name] = {"plain": pe, "calibrated": ce, "imatrix": targets[name]}
            replaced += 1
            del w, q, s, b
            mx.clear_cache()
        mx.save_safetensors(str(out / shard), tensors, metadata={"format": "mlx"})
        del tensors
        mx.clear_cache()
        print(f"{shard}: {replaced} tensors re-quantized to 4-bit, {time.time() - started:.0f}s", flush=True)
    # Shards whose layout changed size need the index's total recomputed by the
    # importer, not here; the weight map itself (names -> shard) is unchanged.
    assert not carried, sorted(carried)
    (out / "calibration-report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(targets)} tensors in roles {args.roles}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--source", required=True)
    c.add_argument("--imatrix")
    c.add_argument("--template")
    c.add_argument("--layer", type=int, default=5)
    c.add_argument("--proj", default="down_proj", choices=list(PROJS))
    b = sub.add_parser("build")
    b.add_argument("--source", required=True)
    b.add_argument("--template", required=True)
    b.add_argument("--imatrix")
    b.add_argument("--mode", choices=["plain", "calibrated"], required=True)
    b.add_argument("--out", required=True)
    r = sub.add_parser("requant", help="re-quantize non-expert roles of a finished snapshot to 4 bits")
    r.add_argument("--source", required=True, help="BF16 snapshot the roles are re-quantized from")
    r.add_argument("--template", required=True, help="finished snapshot to copy (e.g. a calibrated build)")
    r.add_argument("--imatrix", required=True)
    r.add_argument("--roles", required=True, help="comma-separated: " + ",".join(ROLE_PATTERNS))
    r.add_argument("--out", required=True)
    for p in (c, b, r):
        p.add_argument("--gguf-py", default=os.environ.get("LLAMA_CPP_GGUF_PY"),
                       help="gguf-py folder of a llama.cpp checkout (default: $LLAMA_CPP_GGUF_PY)")
    args = ap.parse_args()
    if args.cmd == "build" and args.mode == "calibrated" and not args.imatrix:
        ap.error("--mode calibrated needs --imatrix")
    if args.cmd == "requant":
        return cmd_requant(args)
    return cmd_check(args) if args.cmd == "check" else cmd_build(args)


if __name__ == "__main__":
    sys.exit(main())
