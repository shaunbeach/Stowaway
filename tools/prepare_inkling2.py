#!/usr/bin/env python3
"""Convert thinkingmachines/Inkling-2-Mini from NVFP4/MXFP8 safetensors
into an affine 4-bit (or 8-bit) snapshot that TinyTitanRepack installs.

Inkling 2 Mini Architecture:
- 24 physical layers:
    Prelude: layers 0-5
    Core: layers 6-17 (executed 3 times per token with shared weights)
    Coda: layers 18-23
- 128 routed experts per MoE layer (top-8 routed, router bias).
- Layers 0-19 experts in NVFP4 (FP4 E2M1 block-16 with FP8 E4M3 scale + amax/denom).
- Layers 20-23 experts in MXFP8 (FP8 E4M3 block-32 with E8M0 scale).
- Attention: factorized down-up projections (wq_du, wr_du, wk_dv, wv_dv, wo_ud, gate_attn),
  depthwise short-convolution (k_sconv, v_sconv, attn_sconv), relative logits with L2 clipping,
  and learned attention sinks.
- Controllers in layers 6-17: low-rank recurrent state across loop passes.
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

try:
    import ml_dtypes
    import numpy as np
    if not hasattr(np, "float8_e4m3fn"):
        np.float8_e4m3fn = ml_dtypes.float8_e4m3fn
    if not hasattr(np, "bfloat16"):
        np.bfloat16 = ml_dtypes.bfloat16
    from safetensors import safe_open
    from safetensors.numpy import save_file
except ImportError as exc:
    sys.exit(f"missing dependency: {exc}\n"
             f"  install them for {sys.executable}: -m pip install safetensors numpy ml_dtypes")

DEFAULT_REPO = "thinkingmachines/Inkling-2-Mini"
GROUP_SIZE = 64
SHARD_BYTES = 2 << 30  # 2 GiB per output shard
NUM_LAYERS = 24
NUM_EXPERTS = 128
TOP_K = 8
HIDDEN_SIZE = 2304
INTERMEDIATE_SIZE = 1152

FP4_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
], dtype=np.float32)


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

        index_data = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": final_map,
        }
        (self.out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_data, indent=2)
        )


def standardize_name(name: str) -> str:
    """Map Inkling-2 model.llm namespace to Stowaway naming convention."""
    if not name.startswith("model.llm."):
        return name

    sub = name[len("model.llm."):]

    # Special global tensors
    if sub == "embed.weight":
        return "model.embed_tokens.weight"
    if sub == "embed_norm.weight":
        return "model.embed_norm.weight"
    if sub == "unembed.weight":
        return "lm_head.weight"
    if sub == "norm.weight":
        return "model.norm.weight"
    if sub.startswith("attn_res."):
        return f"model.{sub}"
    if sub.startswith("middle_cycle_cross_pass_"):
        return f"model.{sub}"

    # Layers
    m = re.match(r"^layers\.(\d+)\.(.+)$", sub)
    if not m:
        return f"model.{sub}"

    layer = m.group(1)
    tail = m.group(2)

    # Norms
    if tail == "attn_norm.weight":
        return f"model.layers.{layer}.input_layernorm.weight"
    if tail == "mlp_norm.weight":
        return f"model.layers.{layer}.post_attention_layernorm.weight"
    if tail == "attn_sconv.weight":
        return f"model.layers.{layer}.attn_sconv.weight"
    if tail == "mlp_sconv.weight":
        return f"model.layers.{layer}.mlp_sconv.weight"

    # Router
    if tail == "mlp.gate.weight":
        return f"model.layers.{layer}.mlp.gate.weight"
    if tail == "mlp.gate.bias":
        return f"model.layers.{layer}.mlp.expert_bias"

    # Attention projections
    if tail.startswith("attn."):
        attn_sub = tail[len("attn."):]
        return f"model.layers.{layer}.self_attn.{attn_sub}"

    # Controllers
    if tail.startswith("controllers."):
        return f"model.layers.{layer}.{tail}"

    return f"model.layers.{layer}.{tail}"


def is_kept_unquantized(name: str) -> bool:
    """Tensors kept in BF16 or FP32 without affine quantization."""
    if name.endswith("_norm.weight") or name.endswith(".norm.weight") or "layernorm" in name:
        return True
    if name.endswith(".bias") or name.endswith(".expert_bias") or name.endswith(".scale"):
        return True
    if "sconv" in name:
        return True
    if ".controllers." in name:
        return True
    if "attn_res" in name or "cross_pass" in name:
        return True
    if name.endswith("mlp.gate.weight"):
        return True
    if "attn_sink_proj" in name or "rel_logits_proj" in name:
        return True
    return False


def dequant_nvfp4(
    w_bytes: np.ndarray,
    scale_raw: np.ndarray,
    amax_val: np.ndarray,
    denom_val: float
) -> np.ndarray:
    """Dequantizes an NVFP4 tensor [E, Rows, Cols_packed] into float32 [E, Rows, Cols]."""
    shape = w_bytes.shape
    num_experts, rows, packed_cols = shape
    cols = packed_cols * 2

    unpacked = np.empty((num_experts, rows, cols), dtype=np.float32)
    unpacked[..., 0::2] = FP4_LUT[w_bytes & 0x0F]
    unpacked[..., 1::2] = FP4_LUT[(w_bytes >> 4) & 0x0F]

    # Block scale (16 elements per scale)
    num_blocks = cols // 16
    unpacked = unpacked.reshape(num_experts, rows, num_blocks, 16)
    scale_f32 = scale_raw.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)[..., None]
    global_scale = (amax_val / denom_val)[:, None, None, None]

    decompressed = unpacked * scale_f32 * global_scale
    return decompressed.reshape(num_experts, rows, cols)


def dequant_mxfp8(w_raw: np.ndarray, scale_raw: np.ndarray) -> np.ndarray:
    """Dequantizes an MXFP8 tensor [E, Rows, Cols] with E8M0 scale [E, Rows, Cols//32]."""
    num_experts, rows, cols = w_raw.shape
    w_f32 = w_raw.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
    scale_f32 = 2.0 ** (scale_raw.astype(np.float32) - 127.0)

    num_blocks = cols // 32
    w_blocks = w_f32.reshape(num_experts, rows, num_blocks, 32)
    decompressed = w_blocks * scale_f32[..., None]
    return decompressed.reshape(num_experts, rows, cols)


def raw_bytes(tensor: np.ndarray) -> np.ndarray:
    """The tensor's bytes as uint8, whatever 1-byte dtype safetensors gave it."""
    t = np.ascontiguousarray(tensor)
    assert t.dtype.itemsize == 1, t.dtype
    return t.view(np.uint8)


def nvfp4_matrix_scale_container(global_scale: np.ndarray) -> np.ndarray:
    """Per-expert fp32 matrix scales as [E, 8] bf16: 4 bytes of fp32 and 12
    of padding, so every region of the packed expert stays 16-byte aligned.
    The installer has no fp32-per-expert companion; only the bytes matter."""
    e = global_scale.shape[0]
    out = np.zeros((e, 16), dtype=np.uint8)
    out[:, :4] = global_scale.astype("<f4").view(np.uint8).reshape(e, 4)
    return out.view(np.uint16).view(ml_dtypes.bfloat16)


def write_nvfp4_experts(f, writer, layer: int, w13_name: str, w2_name: str,
                        overrides: dict) -> None:
    """Layer `layer`'s experts as the checkpoint's NVFP4 bytes.

    Per matrix: `.weight` the E2M1 codes (two per byte, low nibble first)
    viewed as uint32 [E, rows, cols / 8]; `.scales` the E4M3 block scales (one
    per 16 columns) in a bf16 container [E, rows, cols / 32]; `.biases` the fp32
    matrix scale amax / denominator (nvfp4_matrix_scale_container). w13's rows
    interleave gate (even) and up (odd), codes and scales alike, so splitting
    them moves bytes without changing a value. Before writing, one expert's
    rows are re-decoded from the output and compared with dequant_nvfp4.
    """
    w13 = raw_bytes(f.get_tensor(w13_name))                 # [E, 2F, D/2]
    w13_sc = raw_bytes(f.get_tensor(f"{w13_name}_scale"))   # [E, 2F, D/16]
    w13_amax = f.get_tensor(f"{w13_name}_amax").astype(np.float32)
    w13_den = float(f.get_tensor(f"{w13_name}_outer_scale_denominator")[0])
    w2 = raw_bytes(f.get_tensor(w2_name))                   # [E, D, F/2]
    w2_sc = raw_bytes(f.get_tensor(f"{w2_name}_scale"))     # [E, D, F/16]
    w2_amax = f.get_tensor(f"{w2_name}_amax").astype(np.float32)
    w2_den = float(f.get_tensor(f"{w2_name}_outer_scale_denominator")[0])
    g13 = (w13_amax / np.float32(w13_den)).astype(np.float32)
    g2 = (w2_amax / np.float32(w2_den)).astype(np.float32)
    parts = {
        "gate_proj": (w13[:, 0::2], w13_sc[:, 0::2], g13),
        "up_proj": (w13[:, 1::2], w13_sc[:, 1::2], g13),
        "down_proj": (w2, w2_sc, g2),
    }

    # Self-check on expert 0: decoding the rearranged bytes must give exactly
    # what dequant_nvfp4 gives for the checkpoint's rows.
    ref13 = dequant_nvfp4(w13[:1], w13_sc[:1], w13_amax[:1], w13_den)[0]
    ref2 = dequant_nvfp4(w2[:1], w2_sc[:1], w2_amax[:1], w2_den)[0]
    for role, (codes, sc, glob) in parts.items():
        mine = dequant_nvfp4(np.ascontiguousarray(codes[:1]), np.ascontiguousarray(sc[:1]),
                             glob[:1] * np.float32(1.0), 1.0)[0]
        ref = ref13[0::2] if role == "gate_proj" else ref13[1::2] if role == "up_proj" else ref2
        if not np.array_equal(mine, ref):
            raise SystemExit(f"layer {layer} {role}: NVFP4 rearrangement changed values")

    for role, (codes, sc, glob) in parts.items():
        stem = f"model.layers.{layer}.mlp.switch_mlp.{role}"
        writer.add(f"{stem}.weight", np.ascontiguousarray(codes).view(np.uint32))
        writer.add(f"{stem}.scales", np.ascontiguousarray(sc).view(np.uint16).view(ml_dtypes.bfloat16))
        writer.add(f"{stem}.biases", nvfp4_matrix_scale_container(glob))
        overrides[stem] = {"bits": 4, "group_size": 16, "mode": "nvfp4"}


def prepare_inkling2(
    source_file: Path,
    output_dir: Path,
    bits: int = 4,
    plan_only: bool = False,
    dense_bits: int | None = None,
    experts: str = "affine",
) -> None:
    """`bits` is the routed experts' width; `dense_bits` (default: the same)
    is every other quantized tensor's -- the attention projections, the
    embedding and the output head -- recorded as per-tensor overrides.
    `dense_bits` 16 keeps the attention projections in the checkpoint's BF16
    (the embedding and head stay 8-bit).

    `experts` "nvfp4" keeps layers 0-19's experts in the checkpoint's own
    NVFP4 (only rearranged: gate and up de-interleaved), tagged
    mode "nvfp4" for the installer; layers 20-23 (MXFP8 in the checkpoint)
    are quantized at `bits` as before."""
    dense_bits = dense_bits or bits
    print(f"=== Inkling-2-Mini Converter (experts {experts} / {bits}-bit, "
          f"dense {'bf16' if dense_bits == 16 else str(dense_bits) + '-bit affine'}) ===")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source_file.exists():
        sys.exit(f"Source file not found: {source_file}")

    print(f"Source safetensors: {source_file} ({source_file.stat().st_size / (1024**3):.2f} GiB)")

    if plan_only:
        print("\n--- Plan ---")
        print(f"Model: {DEFAULT_REPO} (24 layers, 128 experts top-8, 3-pass looped core)")
        print(f"Output directory: {output_dir}")
        print("Plan complete (no conversion requested).")
        return

    # Copy metadata files from source_file's parent directory
    source_dir = source_file.parent
    hardened_template = Path(__file__).parent / "inkling2_chat_template.jinja"
    meta_files = [
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"
    ]
    for mf in meta_files:
        if mf == "chat_template.jinja" and hardened_template.exists():
            shutil.copy2(hardened_template, output_dir / mf)
        else:
            src = source_dir / mf
            if src.exists():
                shutil.copy2(src, output_dir / mf)

    # Inject quantization info into config.json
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
    dense_overrides: dict[str, dict] = {}

    print("\nReading source safetensors...")
    t0 = time.time()
    with safe_open(str(source_file), framework="numpy") as f:
        keys = list(f.keys())
        print(f"Total tensors in file: {len(keys)}")

        # Process layer by layer
        for layer in range(NUM_LAYERS):
            layer_t0 = time.time()
            print(f"\n--- Processing Layer {layer}/{NUM_LAYERS - 1} ---")

            # 1. Dequantize and pack experts (w13 and w2)
            w13_name = f"model.llm.layers.{layer}.mlp.experts.w13_weight"
            w2_name = f"model.llm.layers.{layer}.mlp.experts.w2_weight"

            if layer < 20 and experts == "nvfp4":
                write_nvfp4_experts(f, writer, layer, w13_name, w2_name, dense_overrides)
                print(f"  Layer {layer} experts kept as NVFP4 ({time.time() - layer_t0:.1f}s)")
                continue
            if layer < 20:
                # NVFP4
                w13_bytes = f.get_tensor(w13_name)
                w13_scale = f.get_tensor(f"{w13_name}_scale")
                w13_amax = f.get_tensor(f"{w13_name}_amax")
                w13_denom = float(f.get_tensor(f"{w13_name}_outer_scale_denominator")[0])
                w13_f32 = dequant_nvfp4(w13_bytes, w13_scale, w13_amax, w13_denom)

                w2_bytes = f.get_tensor(w2_name)
                w2_scale = f.get_tensor(f"{w2_name}_scale")
                w2_amax = f.get_tensor(f"{w2_name}_amax")
                w2_denom = float(f.get_tensor(f"{w2_name}_outer_scale_denominator")[0])
                w2_f32 = dequant_nvfp4(w2_bytes, w2_scale, w2_amax, w2_denom)
            else:
                # MXFP8
                w13_raw = f.get_tensor(w13_name)
                w13_scale = f.get_tensor(f"{w13_name}_scale")
                w13_f32 = dequant_mxfp8(w13_raw, w13_scale)

                w2_raw = f.get_tensor(w2_name)
                w2_scale = f.get_tensor(f"{w2_name}_scale")
                w2_f32 = dequant_mxfp8(w2_raw, w2_scale)

            # In NVFP4/MXFP8 checkpoints, w13 is interleaved row-by-row:
            # Row 2*r is gate[r], Row 2*r + 1 is up[r].
            gate_f32 = w13_f32[:, 0::2, :]
            up_f32 = w13_f32[:, 1::2, :]
            # down (w2): [128, 2304, 1152]
            down_f32 = w2_f32

            # Quantize expert matrices into affine GTurbo slots
            for role, mat in [("gate_proj", gate_f32), ("up_proj", up_f32), ("down_proj", down_f32)]:
                stem = f"model.layers.{layer}.mlp.switch_mlp.{role}"
                packed, scales, biases = quantize_affine_np(mat, bits)
                writer.add(f"{stem}.weight", packed)
                writer.add(f"{stem}.scales", scales)
                writer.add(f"{stem}.biases", biases)

            print(f"  Layer {layer} experts converted and quantized ({time.time() - layer_t0:.1f}s)")

        # Process all remaining non-expert tensors
        print("\nProcessing resident and linear weights...")
        for k in keys:
            # Skip multimodal visual tower and MTP
            if k.startswith("model.visual.") or k.startswith("mtp."):
                continue
            # Skip raw expert tensors (already processed)
            if ".mlp.experts." in k:
                continue

            tensor = f.get_tensor(k)
            target_name = standardize_name(k)

            if is_kept_unquantized(target_name):
                if target_name.endswith(".bias") or target_name.endswith(".expert_bias") or target_name.endswith(".scale"):
                    writer.add(target_name, tensor.astype(np.float32))
                else:
                    writer.add(target_name, tensor.astype(ml_dtypes.bfloat16))
                continue

            # Quantize linear projections (wq_du, wo_ud, wk_dv, wv_dv, wr_du, gate_attn, embed, unembed)
            stem = target_name[: -len(".weight")] if target_name.endswith(".weight") else target_name
            width = dense_bits
            if dense_bits == 16:
                if "embed_tokens" not in stem and not stem.startswith("lm_head"):
                    # The attention projections in the checkpoint's BF16; the
                    # runtime reads a BF16 projection by its dtype.
                    writer.add(target_name, tensor.astype(ml_dtypes.bfloat16))
                    continue
                width = 8
            packed, scales, biases = quantize_affine_np(tensor, width)
            if width != bits:
                dense_overrides[stem] = {"bits": width, "group_size": GROUP_SIZE}
            writer.add(f"{stem}.weight", packed)
            writer.add(f"{stem}.scales", scales)
            writer.add(f"{stem}.biases", biases)

    print("\nFinishing output shards and writing index...")
    writer.finish()
    if dense_overrides and cfg_file.exists():
        cfg_dict = json.loads(cfg_file.read_text())
        cfg_dict["quantization"].update(dense_overrides)
        cfg_file.write_text(json.dumps(cfg_dict, indent=2))
        print(f"Recorded {len(dense_overrides)} per-tensor overrides in config.json")
    elapsed = time.time() - t0
    print(f"\nConversion finished successfully in {elapsed / 60:.1f} minutes!")
    print(f"Output saved to: {output_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Inkling-2-Mini for TinyTitanRepack")
    ap.add_argument("--source", type=Path, default=Path("/Volumes/T7/LLMs/inkling-2-mini/model-00001-of-00001.safetensors"),
                    help="Path to raw model-00001-of-00001.safetensors")
    ap.add_argument("--output", type=Path, required=True,
                    help="Directory to write the quantized affine snapshot")
    ap.add_argument("--bits", type=int, choices=(4, 8), default=4,
                    help="Quantization width for weights (default: 4)")
    ap.add_argument("--dense-bits", type=int, choices=(4, 8, 16), default=None,
                    help="Width of the attention projections, embedding and output head "
                         "(default: --bits); e.g. --bits 4 --dense-bits 8 for a mixed build. "
                         "16 keeps the attention projections in BF16 (embedding and head 8-bit)")
    ap.add_argument("--experts", choices=("affine", "nvfp4"), default="affine",
                    help="nvfp4: keep layers 0-19's experts in the checkpoint's NVFP4 "
                         "(layers 20-23 at --bits affine)")
    ap.add_argument("--plan", action="store_true",
                    help="Print conversion plan and exit without converting")
    args = ap.parse_args()

    prepare_inkling2(
        source_file=args.source,
        output_dir=args.output,
        bits=args.bits,
        plan_only=args.plan,
        dense_bits=args.dense_bits,
        experts=args.experts,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
