#!/usr/bin/env python3.13
"""Quantize LiquidAI's LFM2.5-24B-A2B (MLX bf16) into an MLX affine snapshot
that `TinyTitanRepack --input-snapshot` installs.

Source: `LiquidAI/LFM2.5-24B-A2B-MLX-bf16` (experts already stacked as
`feed_forward.switch_mlp.*`, the short-conv kernel already in MLX's
`[channels, kernel, 1]` layout). The weights are LFM2's; the *names* are
written in the `language_model.model.layers.N.*` form the repacker already
classifies, with the routed experts under `mlp.switch_mlp.*`, so the installer
needs an architecture reader and nothing else. The runtime's `lfm2moe` schema
spells the same names.

    source                                        snapshot
    model.embed_tokens                            language_model.model.embed_tokens
    model.embedding_norm  (the *final* norm)      language_model.model.norm
    layers.N.operator_norm                        layers.N.input_layernorm
    layers.N.ffn_norm                             layers.N.post_attention_layernorm
    layers.N.self_attn.{q,k,v}_proj               layers.N.self_attn.{q,k,v}_proj
    layers.N.self_attn.out_proj                   layers.N.self_attn.o_proj
    layers.N.self_attn.{q,k}_layernorm            layers.N.self_attn.{q,k}_norm
    layers.N.conv.{in_proj,out_proj}              layers.N.conv.{in_proj,out_proj}
    layers.N.conv.conv                            layers.N.conv.conv1d       (bf16)
    layers.N.feed_forward.gate                    layers.N.mlp.gate          (router)
    layers.N.feed_forward.expert_bias             layers.N.mlp.expert_bias   (fp32)
    layers.N.feed_forward.switch_mlp.*            layers.N.mlp.switch_mlp.*  (experts)
    layers.N.feed_forward.{gate,up,down}_proj     layers.N.mlp.{gate,up,down}_proj (dense layers 0-1)

The norms carry the gain directly (`weight * normalized`, initialised to ones
in transformers' Lfm2MoeRMSNorm), so nothing is folded.

Widths: `--experts-bits` for the routed experts, `--rest-bits` for every other
matrix (attention, conv projections, dense FFN, embedding/tied head), and the
router kept unquantized in bf16 (the checkpoint ships it in fp32). The router
is 10 MB, and it is the one tensor this model cannot afford to round: LFM2
picks 4 of 64 experts by thin margins, and an 8-bit router -- what MLX's own
LFM2 quantization and LiquidAI's MLX-4bit use -- flips enough choices to cost a
mean KLD of 0.065 against the full model on its own, where a bf16 router costs
nothing measurable. `--router-bits 8` reproduces the MLX layout. Layouts:

    P   --experts-bits 4 --rest-bits 4     what LiquidAI's MLX-4bit is
    L   --experts-bits 4 --rest-bits 8     C1's layout: experts 4-bit, the rest 8
    M   --experts-bits 4 --rest-bits 4 --embed-bits 8    L with 4-bit mixers and dense FFN
    E8  --experts-bits 8 --rest-bits 8     the engine-correctness build

    python3.13 tools/prepare_lfm2.py --source <mlx-bf16> --out <dir> --experts-bits 4 --rest-bits 8
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx

GROUP = 64
ROUTER_BITS: int | None = None   # None: bf16, unquantized
SHARD_BYTES = 4 << 30
mx.set_cache_limit(1 << 30)

LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

LAYER_RENAMES = [
    ("operator_norm.weight", "input_layernorm.weight"),
    ("ffn_norm.weight", "post_attention_layernorm.weight"),
    ("self_attn.out_proj.weight", "self_attn.o_proj.weight"),
    ("self_attn.q_layernorm.weight", "self_attn.q_norm.weight"),
    ("self_attn.k_layernorm.weight", "self_attn.k_norm.weight"),
    ("conv.conv.weight", "conv.conv1d.weight"),
    ("feed_forward.gate.weight", "mlp.gate.weight"),
    ("feed_forward.expert_bias", "mlp.expert_bias"),
]


def destination(name: str) -> str:
    if name == "model.embed_tokens.weight":
        return "language_model.model.embed_tokens.weight"
    if name == "model.embedding_norm.weight":
        return "language_model.model.norm.weight"
    m = LAYER.match(name)
    if not m:
        raise SystemExit(f"unexpected tensor {name}")
    layer, tail = m.group(1), m.group(2)
    for old, new in LAYER_RENAMES:
        if tail == old:
            tail = new
            break
    else:
        tail = tail.replace("feed_forward.", "mlp.", 1)
    return f"language_model.model.layers.{layer}.{tail}"


EMBED_BITS: int | None = None   # None: same as --rest-bits


def width(dest: str, experts_bits: int, rest_bits: int) -> int | None:
    """Bits for a matrix, None for a tensor kept in its source dtype."""
    if dest.endswith(("norm.weight", "layernorm.weight", ".expert_bias", ".conv1d.weight")):
        return None
    if dest.endswith(".mlp.gate.weight"):
        return ROUTER_BITS
    if ".mlp.switch_mlp." in dest:
        return experts_bits
    if dest.endswith("embed_tokens.weight") and EMBED_BITS is not None:
        return EMBED_BITS   # the tied embedding is also the output head
    return rest_bits


class ShardWriter:
    def __init__(self, out: Path):
        self.out, self.pending, self.size, self.files = out, {}, 0, []
        self.weight_map: dict[str, str] = {}

    def add(self, name: str, arr: mx.array):
        mx.eval(arr)
        self.pending[name] = arr
        self.size += arr.nbytes
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        fname = f"model-{len(self.files) + 1:05d}.safetensors"
        mx.save_safetensors(str(self.out / fname), self.pending, metadata={"format": "mlx"})
        for k in self.pending:
            self.weight_map[k] = fname
        self.files.append(fname)
        self.pending, self.size = {}, 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--experts-bits", type=int, choices=(4, 8), required=True)
    ap.add_argument("--rest-bits", type=int, choices=(4, 8), required=True)
    ap.add_argument("--wait-for-log", type=Path,
                    help="a download log; each shard is processed once the log "
                         "reports it verified (`ok <shard>`)")
    ap.add_argument("--embed-bits", type=int, choices=(4, 8), default=None,
                    help="width of the tied embedding / output head (default: --rest-bits)")
    ap.add_argument("--router-bits", type=int, choices=(8,), default=None,
                    help="quantize the router (MLX's layout) instead of keeping it bf16")
    args = ap.parse_args()
    global ROUTER_BITS, EMBED_BITS
    ROUTER_BITS = args.router_bits
    EMBED_BITS = args.embed_bits

    src, out = args.source, args.out
    config = json.loads((src / "config.json").read_text())
    if config.get("model_type") != "lfm2_moe":
        raise SystemExit(f"model_type is {config.get('model_type')}, expected lfm2_moe")
    out.mkdir(parents=True, exist_ok=False)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name, shard in index.items():
        by_shard.setdefault(shard, []).append(name)

    writer = ShardWriter(out)
    overrides: dict[str, dict] = {}
    t0 = time.time()
    for shard in sorted(by_shard):
        while args.wait_for_log and f"ok {shard}" not in args.wait_for_log.read_text():
            time.sleep(15)
        tensors = mx.load(str(src / shard))
        for name in sorted(by_shard[shard]):
            dest = destination(name)
            w = tensors[name]
            bits = width(dest, args.experts_bits, args.rest_bits)
            if bits is None:
                # The router is stored bf16 (the runtime's bf16 router path);
                # norms and the conv kernel keep bf16; the selection bias is fp32
                # (the router kernels read float*).
                if dest.endswith(".mlp.gate.weight"):
                    w = w.astype(mx.bfloat16)
                elif dest.endswith(".expert_bias"):
                    w = w.astype(mx.float32)
                writer.add(dest, w)
                continue
            wq, scales, biases = mx.quantize(w.astype(mx.bfloat16), group_size=GROUP, bits=bits)
            stem = dest[: -len(".weight")]
            writer.add(dest, wq)
            writer.add(stem + ".scales", scales)
            writer.add(stem + ".biases", biases)
            if bits != args.experts_bits:
                overrides[stem] = {"group_size": GROUP, "bits": bits}
        del tensors
        print(f"{shard} done ({time.time() - t0:.0f}s)", flush=True)
    writer.flush()

    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": dict(sorted(writer.weight_map.items()))}, indent=2))
    config["quantization"] = {"group_size": GROUP, "bits": args.experts_bits, "mode": "affine",
                              **dict(sorted(overrides.items()))}
    config["quantization_config"] = config["quantization"]
    (out / "config.json").write_text(json.dumps(config, indent=2))
    hardened_template = Path(__file__).parent / "lfm2_chat_template.jinja"
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
              "generation_config.json", "LICENSE"):
        if f == "chat_template.jinja" and hardened_template.exists():
            shutil.copy2(hardened_template, out / f)
        elif (src / f).exists():
            shutil.copy2(src / f, out / f)
    print(f"wrote {len(writer.weight_map)} tensors in {len(writer.files)} shards to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
