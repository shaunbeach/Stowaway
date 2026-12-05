#!/usr/bin/env python3.13
"""Build a C1-style affine snapshot of Qwen4-35B-A3B from Qwen's BF16 release.

C1 (the calibrated Qwen 3.6 install) is 8-bit residents with 4-bit routed
experts whose rounding was searched against Unsloth's importance matrix. This
does the same for Qwen4 directly from the BF16 tensors:

  * every non-expert tensor goes through `tools/prepare_qwen38.py`'s own
    naming, norm folding and bit policy at `--resident-bits` (8 by default,
    which also keeps the router, GDN a/b, PLE key, indexer and write gate at
    bf16 exactly as the 8-bit Flash-Next build does);
  * the routed experts are written at 4 bits, MLX affine layout (groups of 64,
    bf16 scale and bias), each group's (scale, bias) chosen by
    `benchmark/calibrated_expert_quant.py`'s weighted search (`--mode
    calibrated`) or by the converter's plain min/max rounding (`--mode plain`,
    the control);
  * the n-gram table is not rebuilt from the 41 GB of BF16 shards: the table
    and its `ple_constants.json` are copied from `--ngram-from` (an install or
    folder holding Unsloth's IQ4_NL or Q8_0 table already in Stowaway's form);
  * the MTP draft and the vision tower are left out.

The result imports with `TinyTitanRepack --input-snapshot`.

    python3.13 benchmark/prepare_qwen4_calibrated.py --source <qwen-src> \\
        --tokenizer <dir with tokenizer.json> --ngram-from <install> \\
        --imatrix <imatrix.gguf> --out <dir> [--mode plain] [--layers 0,1]

The source shards are only read, never deleted.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import ml_dtypes
import mlx.core as mx
import numpy as np
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrated_expert_quant as ceq  # noqa: E402  (sets MLX's cache limit)

_spec = importlib.util.spec_from_file_location("prepare_qwen38", HERE.parent / "tools" / "prepare_qwen38.py")
p38 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p38)

EXPERT_BITS = 4
EXPERT_SUFFIXES = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
IMATRIX_NAME = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}
# Resident tensor -> the importance-matrix entry recorded for its input. Tensors
# reading the same input share one (q/k/v; qkv and z; a and b; a gate's down
# projection and its inject). A tensor with no entry, or whose entry is not as
# wide as its input, is searched with uniform importance.
RESIDENT_IMATRIX = (
    (r"\.linear_attn\.in_proj_(qkv|z)\.weight$", "attn_qkv_gate"),
    (r"\.linear_attn\.in_proj_(a|b)\.weight$", "ssm_beta_alpha"),
    (r"\.linear_attn\.out_proj\.weight$", "ssm_out"),
    (r"\.self_attn\.q_proj\.weight$", "attn_q"),
    (r"\.self_attn\.k_proj\.weight$", "attn_k"),
    (r"\.self_attn\.v_proj\.weight$", "attn_v"),
    (r"\.self_attn\.o_proj\.weight$", "attn_output"),
    (r"\.self_attn\.indexer\.index_q_proj\.weight$", "indexer.q_proj"),
    (r"\.self_attn\.indexer\.index_k_proj\.weight$", "indexer.k_proj"),
    (r"\.mlp\.shared_expert\.gate_proj\.weight$", "ffn_gate_shexp"),
    (r"\.mlp\.shared_expert\.up_proj\.weight$", "ffn_up_shexp"),
    (r"\.mlp\.shared_expert\.down_proj\.weight$", "ffn_down_shexp"),
    (r"\.attn_hyper_connection\.(input_mix_weight_down|block_inject_weight)\.weight$", "hc_attn_down_inject"),
    (r"\.attn_hyper_connection\.input_mix_weight_up\.weight$", "hc_attn_up"),
    (r"\.mlp_hyper_connection\.(input_mix_weight_down|block_inject_weight)\.weight$", "hc_ffn_down_inject"),
    (r"\.mlp_hyper_connection\.input_mix_weight_up\.weight$", "hc_ffn_up"),
    (r"\.ple\.key_proj\.weight$", "ple_key"),
    (r"\.ple\.value_proj\.weight$", "ple_value"),
)


def resident_importance(name: str, cols: int, imatrix) -> tuple[np.ndarray | None, str]:
    import re
    if imatrix is None or ".layers." not in name:
        return None, "uniform"
    layer = layer_of(name)
    for pattern, entry in RESIDENT_IMATRIX:
        if re.search(pattern, name):
            imp = imatrix.get(f"blk.{layer}.{entry}.weight")
            if imp is None:
                return None, "uniform (no entry)"
            imp = imp.reshape(-1)
            if imp.size != cols:
                return None, f"uniform ({entry} is {imp.size} wide, input {cols})"
            return imp, entry
    return None, "uniform (unmapped)"


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "chat_template.jinja", "generation_config.json")


def layer_of(name: str) -> int:
    parts = name.split(".")
    return int(parts[parts.index("layers") + 1])


def resident_bits_policy(resident_bits: int, keep8: tuple[str, ...] = ()):
    """`quant_bits` with routed experts pinned to 4 bits under any resident width,
    and the `keep8` families held at 8 bits under a 4-bit resident width."""
    base = p38.quant_bits

    def quant_bits(name: str, width: int = resident_bits) -> int | None:
        if ".switch_mlp." in name and name.endswith(".weight"):
            return EXPERT_BITS
        bits = base(name, width)
        if bits == 4 and any(k in name for k in keep8):
            return 8
        return bits
    return quant_bits


def quantize_experts(w: np.ndarray, imp: np.ndarray | None):
    """(E, rows, cols) bf16 -> MLX 4-bit (weight uint32, scales bf16, biases bf16)."""
    n_exp, rows, cols = w.shape
    qs, ss, bs = [], [], []
    plain = calib = 0.0
    for e0 in range(0, n_exp, ceq.EXPERT_BATCH):
        x = mx.array(w[e0:e0 + ceq.EXPERT_BATCH].astype(np.float32))
        n = x.shape[0]
        if imp is None:
            # The converter's own rounding (min/max, bf16 scale and bias), so
            # the control is exactly what prepare_qwen38 would have written.
            q, s, b = p38.quantize_affine(np.asarray(x), EXPERT_BITS)
            qs.append(q)
            ss.append(s)
            bs.append(b)
            continue
        xg = x.reshape(n, rows, cols // ceq.GROUP, ceq.GROUP)
        ig = mx.array(imp[e0:e0 + n].astype(np.float32)).reshape(n, 1, cols // ceq.GROUP, ceq.GROUP)
        ig = mx.broadcast_to(ig, xg.shape)
        lv, s, b, pe, ce = ceq.calibrated_groups(xg, ig)
        q = ceq.pack4(lv.reshape(n, rows, cols))
        s = s.reshape(n, rows, cols // ceq.GROUP)
        b = b.reshape(n, rows, cols // ceq.GROUP)
        # The packed result must decode to exactly the searched values.
        deq = mx.dequantize(q.reshape(n * rows, -1), s.reshape(n * rows, -1).astype(mx.bfloat16),
                            b.reshape(n * rows, -1).astype(mx.bfloat16),
                            group_size=ceq.GROUP, bits=EXPERT_BITS).astype(mx.float32)
        want = (s[..., None] * lv.reshape(n, rows, cols // ceq.GROUP, ceq.GROUP) + b[..., None])
        err = mx.max(mx.abs(deq.reshape(want.shape) - want)).item()
        assert err <= 1e-2 * max(1.0, mx.max(mx.abs(want)).item()), f"pack mismatch {err}"
        qs.append(np.array(q, dtype=np.uint32))
        ss.append(np.array(s, dtype=np.float32).astype(ml_dtypes.bfloat16))
        bs.append(np.array(b, dtype=np.float32).astype(ml_dtypes.bfloat16))
        plain += mx.sum(pe).item()
        calib += mx.sum(ce).item()
        mx.clear_cache()
    return (np.concatenate(qs), np.concatenate(ss), np.concatenate(bs),
            (plain, calib) if imp is not None else None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--ngram-from", type=Path, required=True)
    ap.add_argument("--imatrix", type=Path)
    ap.add_argument("--gguf-py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("calibrated", "plain"), default="calibrated")
    ap.add_argument("--resident-bits", type=int, choices=(4, 8), default=8)
    ap.add_argument("--experts-from", type=Path,
                    help="copy the routed experts from this finished snapshot instead of quantizing them")
    ap.add_argument("--keep8", default="",
                    help="comma list of name fragments kept at 8 bits under --resident-bits 4")
    ap.add_argument("--layers", help="comma list: convert only these layers' experts (a timing/quality probe; no snapshot)")
    args = ap.parse_args()
    if args.mode == "calibrated" and not args.imatrix and not args.experts_from:
        ap.error("--mode calibrated needs --imatrix")

    config = json.loads((args.source / "config.json").read_text())
    text_config = config.get("text_config", config)
    p38.configure_geometry(text_config)
    keep8 = tuple(k for k in args.keep8.split(",") if k)
    p38.quant_bits = resident_bits_policy(args.resident_bits, keep8)
    experts_src = None
    if args.experts_from:
        ex_index = json.loads((args.experts_from / "model.safetensors.index.json").read_text())["weight_map"]
        experts_src = (args.experts_from, ex_index)
    imatrix = ceq.load_imatrix(args.imatrix, args.gguf_py) if args.mode == "calibrated" else None
    wm = json.loads((args.source / "model.safetensors.index.json").read_text())["weight_map"]
    probe = {int(x) for x in args.layers.split(",")} if args.layers else None

    by_shard: dict[str, list[str]] = {}
    for name, shard in wm.items():
        if p38.is_multimodal(name) or p38.is_ngram(name) or p38.is_ple_buffer(name) or name.startswith("mtp."):
            continue
        by_shard.setdefault(shard, []).append(name)
    missing = [s for s in by_shard if not (args.source / s).exists()]
    if missing:
        raise SystemExit(f"source shards missing: {missing}")

    if probe is None:
        if args.out.exists() and any(args.out.iterdir()):
            raise SystemExit(f"{args.out} is not empty")
        writer = p38.OutputWriter(args.out)
    report = {"mode": args.mode, "resident_bits": args.resident_bits, "imatrix": str(args.imatrix),
              "source": str(args.source), "tensors": {}}
    started = time.time()
    for shard in sorted(by_shard):
        with safe_open(str(args.source / shard), framework="np") as src:
            for name in sorted(by_shard[shard]):
                is_expert = name.endswith(EXPERT_SUFFIXES)
                if probe is not None and not (is_expert and layer_of(name) in probe):
                    continue
                value = src.get_tensor(name)
                if not is_expert:
                    for out_name, _ in p38.outputs_for(name, list(value.shape)):
                        if out_name.endswith("indexer.index_q_proj.weight"):
                            piece = value[:p38.INDEXER_QUERY_ROWS]
                        elif out_name.endswith("indexer.index_k_proj.weight"):
                            piece = value[p38.INDEXER_QUERY_ROWS:]
                        else:
                            piece = value
                        bits = p38.quant_bits(out_name, args.resident_bits)
                        if bits is None:
                            writer.add(out_name, np.ascontiguousarray(p38.fold_unit_offset(out_name, piece)))
                            continue
                        stem = out_name[: -len(".weight")]
                        if bits == 4 and args.mode == "calibrated" and imatrix is not None:
                            imp, source = resident_importance(out_name, piece.shape[-1], imatrix)
                            mq, ms, mb, errs = ceq.quantize_matrix(
                                mx.array(np.ascontiguousarray(piece).astype(np.float32)), imp)
                            q = np.array(mq, dtype=np.uint32)
                            s = np.array(ms.astype(mx.float32)).astype(ml_dtypes.bfloat16)
                            b = np.array(mb.astype(mx.float32)).astype(ml_dtypes.bfloat16)
                            report["tensors"][stem] = {"plain": errs[0], "calibrated": errs[1], "importance": source}
                            mx.clear_cache()
                        else:
                            q, s, b = p38.quantize_affine(np.ascontiguousarray(piece), bits)
                        writer.add(stem + ".weight", q)
                        writer.add(stem + ".scales", s)
                        writer.add(stem + ".biases", b)
                    continue
                layer = layer_of(name)
                for out_name, _ in p38.outputs_for(name, list(value.shape)):
                    proj = out_name.split(".switch_mlp.")[1].split(".")[0]
                    if proj == "gate_proj":
                        piece = value[:, : value.shape[1] // 2, :]
                    elif proj == "up_proj":
                        piece = value[:, value.shape[1] // 2:, :]
                    else:
                        piece = value
                    stem = out_name[: -len(".weight")]
                    if experts_src is not None:
                        root, ex_index = experts_src
                        parts = []
                        for suffix in (".weight", ".scales", ".biases"):
                            with safe_open(str(root / ex_index[stem + suffix]), framework="np") as ex:
                                parts.append(ex.get_tensor(stem + suffix))
                        if probe is None:
                            for suffix, arr in zip((".weight", ".scales", ".biases"), parts):
                                writer.add(stem + suffix, arr)
                        continue
                    imp = None
                    if imatrix is not None:
                        imp = imatrix[f"blk.{layer}.{IMATRIX_NAME[proj]}.weight"]
                        assert imp.shape == (piece.shape[0], piece.shape[2]), (imp.shape, piece.shape)
                    t0 = time.time()
                    q, s, b, errs = quantize_experts(np.ascontiguousarray(piece), imp)
                    line = f"  L{layer} {proj}: {time.time() - t0:.0f}s"
                    if errs:
                        report["tensors"][stem] = {"plain": errs[0], "calibrated": errs[1]}
                        line += f", weighted error -{100 * (1 - errs[1] / errs[0]):.1f}% vs mx.quantize"
                    print(line, flush=True)
                    if probe is None:
                        writer.add(stem + ".weight", q)
                        writer.add(stem + ".scales", s)
                        writer.add(stem + ".biases", b)
                del value
        print(f"{shard} done, {time.time() - started:.0f}s elapsed", flush=True)

    if probe is not None:
        print(json.dumps(report["tensors"], indent=1))
        return 0
    writer.finish()
    p38.write_config(config, args.out, writer.index.keys(), args.resident_bits)
    for name in ("ple_constants.json", "ngram_table.bin"):
        print(f"copying {name} from {args.ngram_from}", flush=True)
        shutil.copyfile(args.ngram_from / name, args.out / name)
    for name in TOKENIZER_FILES:
        if (args.tokenizer / name).exists():
            shutil.copyfile(args.tokenizer / name, args.out / name)
    (args.out / "calibration-report.json").write_text(json.dumps(report, indent=1))
    print(f"snapshot written to {args.out}: {writer.shard_no} shards, {writer.total / 1e9:.1f} GB, "
          f"{time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
