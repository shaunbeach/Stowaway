#!/usr/bin/env python3
"""Convert maxwell-model/Maxwell-V1-Flash from BF16 safetensors into
an affine 4-bit or 8-bit snapshot that TinyTitanRepack installs.

Maxwell-V1-Flash Architecture:
- 45 layers: layers 0-2 are dense SwiGLU; layers 3-44 are MoE.
- 256 routed experts per MoE layer (top-12 routed, sigmoid bias).
- Routed experts in checkpoint ship per-expert:
    model.layers.{L}.block_sparse_moe.experts.{0..255}.w1.weight (gate_proj)
    model.layers.{L}.block_sparse_moe.experts.{0..255}.w3.weight (up_proj)
    model.layers.{L}.block_sparse_moe.experts.{0..255}.w2.weight (down_proj)
  Stacked here into switch_mlp.{gate_proj,up_proj,down_proj}.weight ([256, F, D]).
- Ungated shared expert on layers 3-44:
    model.layers.{L}.block_sparse_moe.shared_expert.w1.weight -> mlp.shared_expert.gate_proj
    model.layers.{L}.block_sparse_moe.shared_expert.w3.weight -> mlp.shared_expert.up_proj
    model.layers.{L}.block_sparse_moe.shared_expert.w2.weight -> mlp.shared_expert.down_proj
- Dense SwiGLU on layers 0-2:
    model.layers.{L}.block_sparse_moe.w1.weight -> mlp.gate_proj
    model.layers.{L}.block_sparse_moe.w3.weight -> mlp.up_proj
    model.layers.{L}.block_sparse_moe.w2.weight -> mlp.down_proj
- Manifold Hyper-Connections (mHC):
    alpha_pre, alpha_post, alpha_res concatenated into alpha ([24] FP32)
    bias ([24] FP32)
    mapping_proj.weight ([24, 8192] BF16)
    model.hc_head.hc_head_fn ([4, 8192] BF16)
    model.hc_head.hc_head_base ([4] FP32)
    model.hc_head.hc_head_scale ([1] FP32)
- Norms and router gate kept in BF16 unquantized.
- Linear weights affine-quantized to 4-bit (or 8-bit) with group size 64.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Beside this file. Other tools load converters by path, without `tools` on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shard_names import checked_index  # noqa: E402

try:
    import ml_dtypes
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file
except ImportError as exc:
    sys.exit(f"missing dependency: {exc}\n"
             f"  install them for {sys.executable}: -m pip install safetensors numpy ml_dtypes")

DEFAULT_REPO = "maxwell-model/Maxwell-V1-Flash"
GROUP_SIZE = 64
SHARD_BYTES = 2 << 30  # 2 GiB per output shard
NUM_LAYERS = 45
NUM_DENSE_LAYERS = 3
NUM_EXPERTS = 256
HIDDEN_SIZE = 2048
STREAM_COUNT = 4
WIDE_DIM = HIDDEN_SIZE * STREAM_COUNT  # 8192
MIX_DIM = 24

PER_EXPERT_PATTERN = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.block_sparse_moe\.experts\.(?P<expert>\d+)\.(?P<role>w1|w2|w3)\.weight$"
)


def quantize_affine_np(value: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-wise affine quantization with scales and biases in BF16, packed into U32."""
    orig_shape = value.shape
    last_dim = orig_shape[-1]
    if last_dim % GROUP_SIZE != 0:
        raise ValueError(f"last dimension {last_dim} is not divisible by group size {GROUP_SIZE}")

    val = value.astype(np.float32)
    grouped = val.reshape(*orig_shape[:-1], last_dim // GROUP_SIZE, GROUP_SIZE)
    bias = grouped.min(axis=-1)
    high = grouped.max(axis=-1)
    levels = (1 << bits) - 1

    scale = np.where(high == bias, np.float32(1), (high - bias) / levels)
    scale_bf16 = scale.astype(ml_dtypes.bfloat16)
    bias_bf16 = bias.astype(ml_dtypes.bfloat16)

    scale_f32 = scale_bf16.astype(np.float32)[..., None]
    bias_f32 = bias_bf16.astype(np.float32)[..., None]

    quantized = np.rint((grouped - bias_f32) / scale_f32).clip(0, levels).astype(np.uint32).reshape(orig_shape)

    lanes = 32 // bits
    words = quantized.reshape(*quantized.shape[:-1], quantized.shape[-1] // lanes, lanes)
    packed = np.zeros(words.shape[:-1], dtype=np.uint32)
    for lane in range(lanes):
        packed |= words[..., lane] << np.uint32(bits * lane)

    return packed, scale_bf16, bias_bf16


class ShardWriter:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.pending: dict[str, np.ndarray] = {}
        self.size = 0
        self.files: list[str] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0

    def add(self, name: str, tensor: np.ndarray) -> None:
        tensor = np.ascontiguousarray(tensor)
        self.pending[name] = tensor
        tensor_bytes = tensor.nbytes
        self.size += tensor_bytes
        self.total_bytes += tensor_bytes
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        fname = f"model-{len(self.files) + 1:05d}.safetensors"
        save_file(self.pending, str(self.out_dir / fname))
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


class FusedMaxwellExperts:
    """Stacks 256 routed expert tensors per role per layer into [256, F, D]."""

    ROLE_MAP = {
        "w1": "gate_proj",
        "w3": "up_proj",
        "w2": "down_proj",
    }

    def __init__(self, writer: ShardWriter, bits: int):
        self.writer = writer
        self.bits = bits
        self.slots: dict[tuple[int, str], dict[str, Any]] = {}

    def add_expert(self, layer: int, expert_idx: int, role: str, tensor: np.ndarray) -> None:
        std_role = self.ROLE_MAP[role]
        key = (layer, std_role)
        if key not in self.slots:
            self.slots[key] = {
                "tensors": [None] * NUM_EXPERTS,
                "count": 0,
            }
        slot_info = self.slots[key]
        if slot_info["tensors"][expert_idx] is not None:
            raise ValueError(f"Duplicate expert {expert_idx} on layer {layer} for {std_role}")

        slot_info["tensors"][expert_idx] = tensor
        slot_info["count"] += 1

        if slot_info["count"] == NUM_EXPERTS:
            self._emit_layer_role(layer, std_role, slot_info["tensors"])
            del self.slots[key]

    def _emit_layer_role(self, layer: int, role: str, expert_tensors: list[np.ndarray]) -> None:
        stacked = np.stack(expert_tensors, axis=0)  # [256, out_dim, in_dim]
        out_stem = f"model.layers.{layer}.mlp.switch_mlp.{role}"
        weight_name = f"{out_stem}.weight"
        packed, scales, biases = quantize_affine_np(stacked, self.bits)
        self.writer.add(weight_name, packed)
        self.writer.add(f"{out_stem}.scales", scales)
        self.writer.add(f"{out_stem}.biases", biases)

    def verify_all_emitted(self) -> None:
        if self.slots:
            missing = [f"layer {l} {r} ({info['count']}/{NUM_EXPERTS})" for (l, r), info in self.slots.items()]
            raise RuntimeError("Incomplete expert stacks: " + "; ".join(missing))


class HyperConnectionCollector:
    """Collects alpha_pre, alpha_post, alpha_res per layer and emits concatenated alpha [24]."""

    def __init__(self, writer: ShardWriter):
        self.writer = writer
        self.sublayers: dict[tuple[int, str], dict[str, np.ndarray]] = {}

    def add_alpha_part(self, layer: int, sublayer: str, part: str, tensor: np.ndarray) -> None:
        key = (layer, sublayer)
        if key not in self.sublayers:
            self.sublayers[key] = {}
        self.sublayers[key][part] = tensor

        parts = self.sublayers[key]
        if "alpha_pre" in parts and "alpha_post" in parts and "alpha_res" in parts:
            pre_val = float(parts["alpha_pre"].ravel()[0])
            post_val = float(parts["alpha_post"].ravel()[0])
            res_val = float(parts["alpha_res"].ravel()[0])
            alpha_24 = np.concatenate([
                np.full(4, pre_val, dtype=np.float32),
                np.full(4, post_val, dtype=np.float32),
                np.full(16, res_val, dtype=np.float32),
            ]).astype(np.float32)
            name = f"model.layers.{layer}.{sublayer}_hyper_connection.alpha"
            self.writer.add(name, alpha_24)
            del self.sublayers[key]

    def verify_all_emitted(self) -> None:
        if self.sublayers:
            missing = [f"layer {l} {s} ({list(parts.keys())})" for (l, s), parts in self.sublayers.items()]
            raise RuntimeError("Incomplete mHC alphas: " + "; ".join(missing))


def is_kept_unquantized(name: str) -> bool:
    """Tensors kept unquantized at BF16 or FP32."""
    if name.endswith("norm.weight"):
        return True
    if name.endswith(".mlp.gate.weight") or name.endswith(".block_sparse_moe.gate.weight"):
        return True
    if name.endswith(".mlp.expert_bias") or name.endswith(".block_sparse_moe.expert_bias"):
        return True
    if "hyper_connection.mapping_proj.weight" in name:
        return True
    if "hyper_connection.bias" in name:
        return True
    if name.startswith("model.hc_head."):
        return True
    return False


def standardize_name(name: str) -> str:
    """Maps checkpoint name to standard Stowaway tensor name."""
    # Attention norms
    name = re.sub(r"\.self_attn\.q_layernorm\.weight$", ".self_attn.q_norm.weight", name)
    name = re.sub(r"\.self_attn\.k_layernorm\.weight$", ".self_attn.k_norm.weight", name)

    # Router gate and bias
    name = re.sub(r"\.block_sparse_moe\.gate\.weight$", ".mlp.gate.weight", name)
    name = re.sub(r"\.block_sparse_moe\.expert_bias$", ".mlp.expert_bias", name)

    # Shared expert (layers 3..44)
    name = re.sub(r"\.block_sparse_moe\.shared_expert\.w1\.weight$", ".mlp.shared_expert.gate_proj.weight", name)
    name = re.sub(r"\.block_sparse_moe\.shared_expert\.w3\.weight$", ".mlp.shared_expert.up_proj.weight", name)
    name = re.sub(r"\.block_sparse_moe\.shared_expert\.w2\.weight$", ".mlp.shared_expert.down_proj.weight", name)

    # Dense layers (layers 0..2)
    name = re.sub(r"\.block_sparse_moe\.w1\.weight$", ".mlp.gate_proj.weight", name)
    name = re.sub(r"\.block_sparse_moe\.w3\.weight$", ".mlp.up_proj.weight", name)
    name = re.sub(r"\.block_sparse_moe\.w2\.weight$", ".mlp.down_proj.weight", name)

    return name


def download_file(url: str, dest: Path) -> None:
    """Downloads a single file via curl with retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_file = dest.with_suffix(dest.suffix + ".tmp")
    cmd = [
        "curl", "-fL", "--retry", "5", "--retry-delay", "3",
        "--retry-all-errors", "-o", str(temp_file), url
    ]
    subprocess.check_call(cmd)
    temp_file.rename(dest)


def prepare_maxwell(
    repo: str,
    source_dir: Path | None,
    staging_dir: Path,
    output_dir: Path,
    bits: int = 4,
    plan_only: bool = False,
) -> None:
    print(f"=== Maxwell-V1-Flash Converter (Target: {bits}-bit affine) ===")
    staging_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_url = f"https://huggingface.co/{repo}/raw/main/model.safetensors.index.json"
    index_dest = staging_dir / "model.safetensors.index.json"
    if not index_dest.exists():
        print(f"Fetching index from {index_url}...")
        download_file(index_url, index_dest)

    index_data = checked_index(json.loads(index_dest.read_text()))
    weight_map: dict[str, str] = index_data["weight_map"]
    all_shards = sorted(set(weight_map.values()))
    print(f"Total source tensors in index: {len(weight_map)}")
    print(f"Total source shards: {len(all_shards)}")

    if plan_only:
        print("\n--- Plan ---")
        print(f"Model: {repo} (45 layers, 256 routed experts top-12, mHC 4 streams)")
        print(f"Shards to process: {len(all_shards)}")
        print(f"Output directory: {output_dir}")
        print("Plan complete (no download or conversion requested).")
        return

    # Download config and tokenizer files
    meta_files = [
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"
    ]
    for mf in meta_files:
        mf_dest = output_dir / mf
        if not mf_dest.exists():
            mf_url = f"https://huggingface.co/{repo}/raw/main/{mf}"
            try:
                print(f"Fetching {mf}...")
                download_file(mf_url, mf_dest)
            except Exception as e:
                print(f"Warning: could not fetch {mf}: {e}")

    # Inject quantization metadata into config.json
    cfg_file = output_dir / "config.json"
    if cfg_file.exists():
        try:
            cfg_dict = json.loads(cfg_file.read_text())
            cfg_dict["quantization"] = {
                "bits": bits,
                "group_size": GROUP_SIZE,
                "mode": "affine",
            }
            cfg_file.write_text(json.dumps(cfg_dict, indent=2))
        except Exception as e:
            print(f"Warning: could not inject quantization slot into config.json: {e}")

    writer = ShardWriter(output_dir)
    expert_fuser = FusedMaxwellExperts(writer, bits)
    mhc_collector = HyperConnectionCollector(writer)

    t0 = time.time()
    for shard_idx, shard_name in enumerate(all_shards, 1):
        print(f"\n[{shard_idx}/{len(all_shards)}] Processing shard {shard_name}...")
        is_temporary_shard = False

        if source_dir and (source_dir / shard_name).exists():
            shard_path = source_dir / shard_name
        else:
            shard_path = staging_dir / shard_name
            if not shard_path.exists():
                shard_url = f"https://huggingface.co/{repo}/resolve/main/{shard_name}"
                print(f"  Downloading {shard_name} from Hugging Face...")
                download_file(shard_url, shard_path)
                is_temporary_shard = True

        with safe_open(str(shard_path), framework="numpy") as f:
            for k in f.keys():
                # Skip MTP speculative decoding layers
                if k.startswith("mtp_layers."):
                    continue

                tensor = f.get_tensor(k)

                # Check if this is a routed expert tensor
                m_expert = PER_EXPERT_PATTERN.match(k)
                if m_expert:
                    layer = int(m_expert.group("layer"))
                    expert_idx = int(m_expert.group("expert"))
                    role = m_expert.group("role")
                    expert_fuser.add_expert(layer, expert_idx, role, tensor)
                    continue

                # Check if this is an mHC alpha parameter
                m_alpha = re.match(r"^model\.layers\.(\d+)\.(self_attn|mlp)_hyper_connection\.(alpha_pre|alpha_post|alpha_res)$", k)
                if m_alpha:
                    layer = int(m_alpha.group(1))
                    sublayer = m_alpha.group(2)
                    part = m_alpha.group(3)
                    mhc_collector.add_alpha_part(layer, sublayer, part, tensor)
                    continue

                # Normal tensor processing
                target_name = standardize_name(k)

                # Unquantized tensors (norms, router gate/bias, mHC mapping/bias, HCHead)
                if is_kept_unquantized(target_name):
                    # Maintain float32 for biases/alphas/scales
                    if target_name.endswith(".bias") or target_name.endswith(".alpha") or target_name.endswith(".expert_bias") or target_name.endswith("_base") or target_name.endswith("_scale"):
                        writer.add(target_name, tensor.astype(np.float32))
                    else:
                        writer.add(target_name, tensor.astype(ml_dtypes.bfloat16))
                    continue

                # Quantized linear weights
                stem = target_name[: -len(".weight")] if target_name.endswith(".weight") else target_name
                packed, scales, biases = quantize_affine_np(tensor, bits)
                writer.add(f"{stem}.weight", packed)
                writer.add(f"{stem}.scales", scales)
                writer.add(f"{stem}.biases", biases)

        if source_dir is None and shard_path.exists():
            print(f"  Cleaning up downloaded shard {shard_name}...")
            shard_path.unlink()

    print("\nVerifying all expert stacks and hyperconnection parameters...")
    expert_fuser.verify_all_emitted()
    mhc_collector.verify_all_emitted()

    print("Finishing output shards and writing index...")
    writer.finish()

    elapsed = time.time() - t0
    print(f"\nConversion finished successfully in {elapsed / 60:.1f} minutes!")
    print(f"Output saved to: {output_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Maxwell-V1-Flash for TinyTitanRepack")
    ap.add_argument("--repo", type=str, default=DEFAULT_REPO,
                    help=f"Hugging Face repository ID (default: {DEFAULT_REPO})")
    ap.add_argument("--source", type=Path, default=None,
                    help="Optional path to local directory with raw safetensors shards")
    ap.add_argument("--staging", type=Path, default=Path(".build/maxwell_staging"),
                    help="Directory for temporary shard downloads")
    ap.add_argument("--output", type=Path, required=True,
                    help="Directory to write the quantized affine snapshot")
    ap.add_argument("--bits", type=int, choices=(4, 8), default=4,
                    help="Quantization width for weights (default: 4)")
    ap.add_argument("--plan", action="store_true",
                    help="Print conversion plan and exit without downloading or converting")
    args = ap.parse_args()

    prepare_maxwell(
        repo=args.repo,
        source_dir=args.source,
        staging_dir=args.staging,
        output_dir=args.output,
        bits=args.bits,
        plan_only=args.plan,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
