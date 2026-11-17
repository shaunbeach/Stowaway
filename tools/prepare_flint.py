#!/usr/bin/env python3
"""Convert RecursiveSI/flint (Flint 40B-A2.5B) from BF16 safetensors into
an affine 4-bit or 8-bit snapshot that TinyTitanRepack installs.

Flint Architecture:
- 49 layers: layers 0-1 are dense SwiGLU; layers 2-48 are MoE.
- 256 routed experts per MoE layer (top-6 routed, sigmoid bias).
- Routed experts in checkpoint ship per-expert:
    model.layers.{L}.mlp.experts.{0..255}.{gate,up,down}_proj.weight
  Stacked here into switch_mlp.{gate,up,down}_proj.weight ([256, F, D]).
- Ungated shared expert on layers 2-48:
    model.layers.{L}.mlp.shared_expert.{gate,up,down}_proj.weight
- Dense SwiGLU on layers 0-1:
    model.layers.{L}.mlp.{gate,up,down}_proj.weight
- Standard unshifted RMSNorms: do NOT fold +1.0.
- Router (mlp.gate.weight), norms, and softmax_offset kept in BF16.
- Zero-filled expert_bias ([256] FP32) emitted for layers 2-48.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError as exc:
    sys.exit(f"missing dependency: {exc}\n"
             f"  install them for {sys.executable}: -m pip install torch safetensors")

GROUP_SIZE = 64
SHARD_BYTES = 2 << 30
NUM_LAYERS = 49
NUM_EXPERTS = 256
EXPERT_ROLES = ("gate_proj", "up_proj", "down_proj")

PER_EXPERT_PATTERN = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\.(?P<role>gate_proj|up_proj|down_proj)\.weight$"
)


def quantize_affine_torch(value: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group-wise affine quantization with scales and biases in BF16, packed into U32."""
    orig_shape = value.shape
    last_dim = orig_shape[-1]
    if last_dim % GROUP_SIZE != 0:
        raise ValueError(f"last dimension {last_dim} is not divisible by group size {GROUP_SIZE}")

    val = value.to(torch.float32)
    grouped = val.reshape(*orig_shape[:-1], last_dim // GROUP_SIZE, GROUP_SIZE)
    bias = grouped.amin(dim=-1)
    high = grouped.amax(dim=-1)
    levels = (1 << bits) - 1

    scale = torch.where(high == bias, torch.ones_like(high), (high - bias) / levels)
    scale_bf16 = scale.to(torch.bfloat16)
    bias_bf16 = bias.to(torch.bfloat16)

    scale_f32 = scale_bf16.to(torch.float32).unsqueeze(-1)
    bias_f32 = bias_bf16.to(torch.float32).unsqueeze(-1)

    quantized = torch.clamp(torch.round((grouped - bias_f32) / scale_f32), 0, levels).to(torch.int64).reshape(*orig_shape)

    lanes = 32 // bits
    words = quantized.reshape(*quantized.shape[:-1], quantized.shape[-1] // lanes, lanes)
    packed = torch.zeros(words.shape[:-1], dtype=torch.int64)
    for lane in range(lanes):
        packed |= (words[..., lane] << (bits * lane))

    return packed.to(torch.uint32), scale_bf16, bias_bf16


class ShardWriter:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.pending: dict[str, torch.Tensor] = {}
        self.size = 0
        self.files: list[str] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        tensor = tensor.contiguous()
        self.pending[name] = tensor
        elem_size = tensor.element_size()
        tensor_bytes = tensor.numel() * elem_size
        self.size += tensor_bytes
        self.total_bytes += tensor_bytes
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        fname = f"model-{len(self.files) + 1:05d}.safetensors"
        save_file(self.pending, str(self.out_dir / fname), metadata={"format": "pt"})
        for k in self.pending:
            self.weight_map[k] = fname
        self.files.append(fname)
        self.pending.clear()
        self.size = 0

    def finish(self) -> None:
        self.flush()
        total_shards = len(self.files)
        final_map: dict[str, str] = {}
        for old_k, old_f in self.weight_map.items():
            shard_num = int(old_f.split("-")[1].split(".")[0])
            final_map[old_k] = f"model-{shard_num:05d}-of-{total_shards:05d}.safetensors"
        for i in range(1, total_shards + 1):
            src = self.out_dir / f"model-{i:05d}.safetensors"
            dst = self.out_dir / f"model-{i:05d}-of-{total_shards:05d}.safetensors"
            if src.exists():
                src.rename(dst)
        index_json = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": dict(sorted(final_map.items())),
        }
        (self.out_dir / "model.safetensors.index.json").write_text(json.dumps(index_json, indent=2))


class FusedFlintExperts:
    """Stacks 256 routed expert tensors per role per layer into [256, F, D]."""

    def __init__(self, writer: ShardWriter, bits: int):
        self.writer = writer
        self.bits = bits
        # (layer, role) -> dict with 'tensors' list of 256 elements and count
        self.slots: dict[tuple[int, str], dict] = {}

    def add_expert(self, layer: int, expert_idx: int, role: str, tensor: torch.Tensor) -> None:
        key = (layer, role)
        if key not in self.slots:
            self.slots[key] = {
                "tensors": [None] * NUM_EXPERTS,
                "count": 0,
            }
        slot_info = self.slots[key]
        if slot_info["tensors"][expert_idx] is not None:
            raise ValueError(f"Duplicate expert {expert_idx} on layer {layer} for {role}")

        slot_info["tensors"][expert_idx] = tensor.cpu()
        slot_info["count"] += 1

        if slot_info["count"] == NUM_EXPERTS:
            self._emit_layer_role(layer, role, slot_info["tensors"])
            del self.slots[key]

    def _emit_layer_role(self, layer: int, role: str, expert_tensors: list[torch.Tensor]) -> None:
        stacked = torch.stack(expert_tensors, dim=0)  # [256, out_dim, in_dim]
        out_stem = f"model.layers.{layer}.mlp.switch_mlp.{role}"
        weight_name = f"{out_stem}.weight"
        packed, scales, biases = quantize_affine_torch(stacked, self.bits)
        self.writer.add(weight_name, packed)
        self.writer.add(f"{out_stem}.scales", scales)
        self.writer.add(f"{out_stem}.biases", biases)

    def verify_all_emitted(self) -> None:
        if self.slots:
            missing = []
            for (layer, role), info in self.slots.items():
                missing.append(f"layer {layer} {role} has only {info['count']}/{NUM_EXPERTS} experts")
            raise RuntimeError("Incomplete expert stacks: " + "; ".join(missing))


def is_kept_bf16(name: str) -> bool:
    """Tensors kept unquantized at BF16."""
    if name.endswith("norm.weight"):
        return True
    if name.endswith(".mlp.gate.weight"):
        return True
    if name.endswith(".self_attn.softmax_offset"):
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Flint 40B-A2.5B for TinyTitanRepack")
    ap.add_argument("--source", type=Path, required=True,
                    help="Directory containing unquantized safetensors shards of RecursiveSI/flint")
    ap.add_argument("--output", type=Path, required=True,
                    help="Directory to write the quantized affine snapshot")
    ap.add_argument("--bits", type=int, choices=(4, 8), default=4,
                    help="Quantization width for weights (default: 4)")
    ap.add_argument("--embed-bits", type=int, choices=(4, 8), default=None,
                    help="Quantization width for embedding and lm_head (default: same as --bits)")
    args = ap.parse_args()

    src_dir = args.source
    out_dir = args.output
    bits = args.bits
    embed_bits = args.embed_bits or bits

    if not src_dir.exists():
        sys.exit(f"Source directory does not exist: {src_dir}")

    config_path = src_dir / "config.json"
    if not config_path.exists():
        sys.exit(f"Missing config.json in {src_dir}")

    config = json.loads(config_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    # Locate shards
    index_file = src_dir / "model.safetensors.index.json"
    if index_file.exists():
        index_data = json.loads(index_file.read_text())
        shard_names = sorted(set(index_data["weight_map"].values()))
        shard_paths = [src_dir / s for s in shard_names]
    else:
        shard_paths = sorted(src_dir.glob("*.safetensors"))
        if not shard_paths:
            sys.exit(f"No safetensors found in {src_dir}")

    writer = ShardWriter(out_dir)
    fused = FusedFlintExperts(writer, bits)

    print(f"Converting Flint 40B-A2.5B to {bits}-bit affine snapshot in {out_dir}...", flush=True)
    t0 = time.time()

    for shard_idx, shard_path in enumerate(shard_paths, 1):
        t_shard = time.time()
        print(f"[{shard_idx}/{len(shard_paths)}] Processing {shard_path.name}...", flush=True)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)
                # Check for per-expert routed weight
                m = PER_EXPERT_PATTERN.match(name)
                if m:
                    layer = int(m.group("layer"))
                    expert_idx = int(m.group("expert"))
                    role = m.group("role")
                    fused.add_expert(layer, expert_idx, role, tensor)
                    continue

                # Kept in BF16
                if is_kept_bf16(name):
                    writer.add(name, tensor.to(torch.bfloat16))
                    continue

                # Quantized matrices
                target_bits = embed_bits if name in ("model.embed_tokens.weight", "lm_head.weight") else bits
                stem = name[:-len(".weight")] if name.endswith(".weight") else name
                packed, scales, biases = quantize_affine_torch(tensor, target_bits)
                writer.add(name, packed)
                writer.add(f"{stem}.scales", scales)
                writer.add(f"{stem}.biases", biases)

        print(f"  Done in {time.time() - t_shard:.1f}s", flush=True)

    # Verify all routed experts were collected
    fused.verify_all_emitted()

    # Emit zero-filled expert_bias ([256] FP32) for MoE layers 2..48
    print("Emitting zero expert_bias for MoE layers 2..48...", flush=True)
    for l in range(2, NUM_LAYERS):
        writer.add(f"model.layers.{l}.mlp.expert_bias", torch.zeros(NUM_EXPERTS, dtype=torch.float32))

    writer.finish()

    # Normalize config.json
    config["model_type"] = "flint"
    quant_info = {
        "group_size": GROUP_SIZE,
        "bits": bits,
        "mode": "affine"
    }
    if embed_bits != bits:
        quant_info["model.embed_tokens"] = {"group_size": GROUP_SIZE, "bits": embed_bits}
        quant_info["lm_head"] = {"group_size": GROUP_SIZE, "bits": embed_bits}
    config["quantization"] = quant_info
    config["quantization_config"] = quant_info
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    # Copy tokenizer and ancillary files
    ancillary = [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "special_tokens_map.json"
    ]
    for fname in ancillary:
        fpath = src_dir / fname
        if fpath.exists():
            shutil.copy2(fpath, out_dir / fname)

    elapsed = time.time() - t0
    print(f"Successfully converted Flint snapshot to {out_dir} in {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
