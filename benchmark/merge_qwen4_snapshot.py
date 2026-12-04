#!/usr/bin/env python3
"""Build a snapshot from two: routed experts from one, everything else from another.

Made for Qwen4: the experts of Unsloth's UD-Q4_K_M (imatrix-calibrated GGUF
blocks, ~5.0 bits a weight, staged with `TinyTitanRepack --input-gguf ...
--snapshot-only`) with the imatrix-calibrated 4-bit residents of
`benchmark/prepare_qwen4_calibrated.py --resident-bits 4`. Both snapshots
name tensors the way the runtime does, so the merge is by name:

  * every `.switch_mlp.` tensor, and its `quantization` entry, comes from
    `--experts-from`;
  * every other tensor, the base `quantization` block and its other entries,
    the tokenizer, `ple_constants.json` and `ngram_table.bin` come from
    `--residents-from`.

The result imports with `TinyTitanRepack --input-snapshot`. Both inputs are
only read. `ngram_table.bin` is hard-linked when both are on one volume.

    python3 benchmark/merge_qwen4_snapshot.py --experts-from <snap-gguf> \\
        --residents-from <snap-r4> --out <snapshot>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from safetensors import safe_open

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("prepare_qwen38", HERE.parent / "tools" / "prepare_qwen38.py")
p38 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p38)


def is_expert(name: str) -> bool:
    return ".switch_mlp." in name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experts-from", type=Path, required=True)
    ap.add_argument("--residents-from", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")

    ex_map = json.loads((args.experts_from / "model.safetensors.index.json").read_text())["weight_map"]
    res_map = json.loads((args.residents_from / "model.safetensors.index.json").read_text())["weight_map"]
    ex_names = sorted(n for n in ex_map if is_expert(n))
    res_names = sorted(n for n in res_map if not is_expert(n))
    # The two must describe the same model: same resident names on both sides.
    ex_res = {n for n in ex_map if not is_expert(n)}
    if ex_res != set(res_names):
        only_ex = sorted(ex_res - set(res_names))[:5]
        only_res = sorted(set(res_names) - ex_res)[:5]
        # The quantized side carries .scales/.biases the other may store as
        # plain tensors, so compare stems, not names.
        stems = lambda names: {n.rsplit(".", 1)[0] for n in names}
        if stems(ex_res) != stems(res_names):
            raise SystemExit(f"resident tensors differ: only in experts' snapshot {only_ex}, "
                             f"only in residents' snapshot {only_res}")
    if not ex_names:
        raise SystemExit(f"no .switch_mlp. tensors in {args.experts_from}")

    writer = p38.OutputWriter(args.out)
    for root, names, mapping in ((args.residents_from, res_names, res_map),
                                 (args.experts_from, ex_names, ex_map)):
        by_shard: dict[str, list[str]] = {}
        for n in names:
            by_shard.setdefault(mapping[n], []).append(n)
        for shard in sorted(by_shard):
            with safe_open(str(root / shard), framework="np") as f:
                for n in by_shard[shard]:
                    writer.add(n, f.get_tensor(n))
            print(f"  {root.name}/{shard}: {len(by_shard[shard])} tensors", flush=True)
    writer.finish()

    config = json.loads((args.residents_from / "config.json").read_text())
    ex_quant = json.loads((args.experts_from / "config.json").read_text())["quantization"]
    quant = {k: v for k, v in config["quantization"].items() if not is_expert(k)}
    added = {k: v for k, v in ex_quant.items() if isinstance(v, dict) and is_expert(k)}
    quant.update(added)
    config["quantization"] = quant
    (args.out / "config.json").write_text(json.dumps(config, indent=1))

    for f in args.residents_from.iterdir():
        if not f.is_file() or f.name.endswith(".safetensors") or f.name in (
                "model.safetensors.index.json", "config.json", "calibration-report.json"):
            continue
        dest = args.out / f.name
        if f.name == "ngram_table.bin":
            try:
                os.link(f, dest)
                continue
            except OSError:
                pass
        shutil.copyfile(f, dest)
    (args.out / "merge.json").write_text(json.dumps({
        "experts_from": str(args.experts_from), "residents_from": str(args.residents_from),
        "expert_entries": len(added)}, indent=1))
    print(f"merged snapshot {args.out}: {writer.shard_no} shards, {writer.total / 1e9:.1f} GB, "
          f"{len(added)} expert entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
