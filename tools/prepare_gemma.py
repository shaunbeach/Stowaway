#!/usr/bin/env python3
"""Convert bottlecapai/ThinkingCap-gemma-4-26B-A4B-it (or any Gemma 4 26B-A4B
BF16 checkpoint) directly into Stowaway's 4-bit SSD streaming format.

Pipeline:
1. Downloads BF16 safetensors shards and tokenizer files to a staging directory
   (default: staging/thinkingcap-gemma-4 beside $TINYTITAN_MODELS_DIR).
2. Quantizes linear projections and routed experts to 4-bit affine (group 64)
   with BF16 scales and biases.
3. Quantizes router projections to 8-bit affine (group 64).
4. Slices 128 routed experts per layer into packed_experts/layer_{00..29}.bin
   at Gemma 4's fixed stride of 3,358,720 bytes, and writes layout.json.
5. Writes resident parameters into model_weights.bin with ResidentIndex header.
6. Emits manifest.json and copies tokenizer assets.
7. Calls TinyTitanRepack --verify-install to validate checksums and generate
   verified-install.json.

Usage:
    tools/prepare_gemma.py --plan
    tools/prepare_gemma.py [--staging DIR] [--output DIR]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

# Beside this file. Other tools load converters by path, without `tools` on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shard_names import checked_index  # noqa: E402

try:
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
except ImportError as exc:
    sys.exit(f"missing dependency: {exc}\n"
             f"  install them for {sys.executable}: -m pip install torch safetensors huggingface_hub")

REPO_ID = "bottlecapai/ThinkingCap-gemma-4-26B-A4B-it"
_MODELS_DIR = Path(os.environ.get("TINYTITAN_MODELS_DIR", str(Path.home() / ".tinytitan" / "models")))
DEFAULT_STAGING = _MODELS_DIR.parent / "staging" / "thinkingcap-gemma-4"
DEFAULT_OUTPUT = _MODELS_DIR / "thinkingcap-gemma-4_26B_A4B_4Bit"

NUM_LAYERS = 30
NUM_EXPERTS = 128
EXPERT_STRIDE = 3358720
GROUP_SIZE = 64
FULL_ATTENTION_LAYERS = {5, 11, 17, 23, 29}

ANCILLARY_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
]

SHARD_FILES = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
]


def quantize_affine_torch(value: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group-wise affine quantization with scales and biases in BF16, packed into U32 words."""
    orig_shape = value.shape
    last_dim = orig_shape[-1]
    if last_dim % GROUP_SIZE != 0:
        raise ValueError(f"last dimension {last_dim} not divisible by group size {GROUP_SIZE}")

    val = value.to(torch.float32)
    grouped = val.reshape(*orig_shape[:-1], last_dim // GROUP_SIZE, GROUP_SIZE)
    bias = grouped.amin(dim=-1)
    high = grouped.amax(dim=-1)
    levels = (1 << bits) - 1

    scale = torch.where(high == bias, torch.ones_like(high), (high - bias) / levels)
    scale_bf16 = scale.to(torch.bfloat16)
    bias_bf16 = bias.to(torch.bfloat16)

    scale_f32 = scale_bf16.to(torch.float32).unsqueeze(-1)
    scale_f32 = torch.where(scale_f32 == 0, torch.ones_like(scale_f32), scale_f32)
    bias_f32 = bias_bf16.to(torch.float32).unsqueeze(-1)

    quantized = torch.clamp(torch.round((grouped - bias_f32) / scale_f32), 0, levels).to(torch.int64).reshape(*orig_shape)

    lanes = 32 // bits
    words = quantized.reshape(*quantized.shape[:-1], quantized.shape[-1] // lanes, lanes)
    packed = torch.zeros(words.shape[:-1], dtype=torch.int64)
    for lane in range(lanes):
        packed |= (words[..., lane] << (bits * lane))

    return packed.to(torch.uint32), scale_bf16, bias_bf16


def tensor_to_bytes(t: torch.Tensor) -> bytes:
    """Return raw bytes of a PyTorch tensor, even if bfloat16."""
    return bytes(t.contiguous().untyped_storage())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class ShardReader:
    def __init__(self, staging_dir: Path, weight_map: dict[str, str]):
        self.staging_dir = staging_dir
        self.weight_map = weight_map
        self.handles: dict[str, safe_open] = {}

    def get(self, name: str) -> torch.Tensor:
        shard = self.weight_map.get(name)
        if not shard:
            raise KeyError(f"Tensor {name} not found in model index weight_map")
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.staging_dir / shard), framework="pt", device="cpu")
        return self.handles[shard].get_tensor(name)

    def close(self) -> None:
        self.handles.clear()


def download_repo(repo_id: str, staging_dir: Path, revision: str | None = None) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)

    # First fetch index if available to discover all safetensors shards
    index_name = "model.safetensors.index.json"
    target_index = staging_dir / index_name
    if not (target_index.exists() and target_index.stat().st_size > 0):
        try:
            print(f"Fetching {index_name} from {repo_id}...")
            hf_hub_download(
                repo_id=repo_id,
                filename=index_name,
                revision=revision or None,
                local_dir=str(staging_dir),
                local_dir_use_symlinks=False,
            )
        except Exception:
            pass

    shard_files = []
    if target_index.exists():
        try:
            idx = json.loads(target_index.read_text())
            wm = checked_index(idx).get("weight_map", {})
            shard_files = sorted(set(wm.values()))
        except Exception:
            pass

    if not shard_files:
        shard_files = ["model.safetensors"]

    all_files = ANCILLARY_FILES + [f for f in shard_files if f not in ANCILLARY_FILES]
    for i, filename in enumerate(all_files, 1):
        target = staging_dir / filename
        if target.exists() and target.stat().st_size > 0:
            print(f"[{i}/{len(all_files)}] {filename} (cached, {target.stat().st_size:,} bytes)")
            continue
        print(f"[{i}/{len(all_files)}] Fetching {filename} from {repo_id}...")
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision or None,
                local_dir=str(staging_dir),
                local_dir_use_symlinks=False,
            )
        except Exception as exc:
            if filename in ("chat_template.jinja", "generation_config.json"):
                print(f"  Note: optional file {filename} not in repo ({exc})")
            else:
                raise


def pack_resident_file(entries: list[dict], out_path: Path) -> None:
    """Pack resident entries into model_weights.bin with 24B header + 72B entry table."""
    entry_count = len(entries)
    strings = []
    offsets = []
    cur_off = 0
    for e in entries:
        s_bytes = e["name"].encode("utf-8")
        strings.append(s_bytes)
        offsets.append(cur_off)
        cur_off += len(s_bytes)
    str_table = b"".join(strings)

    entries_size = 24 + entry_count * 72
    str_table_base = entries_size
    raw_index_size = str_table_base + len(str_table)
    index_size = (raw_index_size + 16383) // 16384 * 16384

    cur_payload_off = index_size
    entry_records = []

    with out_path.open("wb") as f:
        # Pre-allocate index area
        f.write(b"\x00" * index_size)

        for i, e in enumerate(entries):
            name_off = str_table_base + offsets[i]
            name_len = len(strings[i])
            dtype = e["dtype"]
            w_bytes = e["data_bytes"]
            w_size = len(w_bytes)
            w_off = cur_payload_off
            f.write(w_bytes)
            cur_payload_off += w_size

            sc_bytes = e.get("scale_bytes")
            if sc_bytes:
                sc_size = len(sc_bytes)
                sc_off = cur_payload_off
                f.write(sc_bytes)
                cur_payload_off += sc_size
            else:
                sc_size, sc_off = 0, 0

            b_bytes = e.get("bias_bytes")
            if b_bytes:
                b_size = len(b_bytes)
                b_off = cur_payload_off
                f.write(b_bytes)
                cur_payload_off += b_size
            else:
                b_size, b_off = 0, 0

            sh = e["shape4"]
            rec = struct.pack(
                "<IHBBQQIIIIQQQQ",
                name_off, name_len, dtype, 0,
                w_off, w_size,
                sh[0], sh[1], sh[2], sh[3],
                sc_off, sc_size, b_off, b_size,
            )
            entry_records.append(rec)

        resident_size = cur_payload_off - index_size
        header = struct.pack("<QQQ", index_size, resident_size, entry_count)
        index_buf = header + b"".join(entry_records) + str_table
        index_buf += b"\x00" * (index_size - len(index_buf))

        f.seek(0)
        f.write(index_buf)


def convert_model(staging_dir: Path, output_dir: Path, model_id: str = REPO_ID) -> None:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    experts_dir = output_dir / "packed_experts"
    experts_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir = output_dir / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    index_data = checked_index(json.loads(
        (staging_dir / "model.safetensors.index.json").read_text()))
    weight_map = index_data["weight_map"]
    reader = ShardReader(staging_dir, weight_map)

    print("\n--- 1. Slicing and Packing Routed Experts ---")
    layout_layers = []

    for L in range(NUM_LAYERS):
        t_layer = time.time()
        gate_up_name = f"model.language_model.layers.{L}.experts.gate_up_proj"
        down_name = f"model.language_model.layers.{L}.experts.down_proj"

        gate_up = reader.get(gate_up_name)  # [128, 1408, 2816]
        down = reader.get(down_name)        # [128, 2816, 704]

        gate = gate_up[:, :704, :].contiguous()
        up = gate_up[:, 704:, :].contiguous()

        p_gate, s_gate, b_gate = quantize_affine_torch(gate, 4)
        p_up, s_up, b_up = quantize_affine_torch(up, 4)
        p_down, s_down, b_down = quantize_affine_torch(down, 4)

        # Convert to bytes
        b_p_gate = tensor_to_bytes(p_gate)
        b_s_gate = tensor_to_bytes(s_gate)
        b_b_gate = tensor_to_bytes(b_gate)

        b_p_up = tensor_to_bytes(p_up)
        b_s_up = tensor_to_bytes(s_up)
        b_b_up = tensor_to_bytes(b_up)

        b_p_down = tensor_to_bytes(p_down)
        b_s_down = tensor_to_bytes(s_down)
        b_b_down = tensor_to_bytes(b_down)

        stride_gate = 991232
        stride_scales = 61952
        stride_biases = 61952

        layer_file_name = f"layer_{L:02d}.bin"
        layer_path = experts_dir / layer_file_name
        expert_records = []

        with layer_path.open("wb") as lf:
            for e in range(NUM_EXPERTS):
                expert_offset = e * EXPERT_STRIDE

                # Slice expert bytes
                cg = b_p_gate[e * stride_gate : (e + 1) * stride_gate]
                csg = b_s_gate[e * stride_scales : (e + 1) * stride_scales]
                cbg = b_b_gate[e * stride_biases : (e + 1) * stride_biases]

                cu = b_p_up[e * stride_gate : (e + 1) * stride_gate]
                csu = b_s_up[e * stride_scales : (e + 1) * stride_scales]
                cbu = b_b_up[e * stride_biases : (e + 1) * stride_biases]

                cd = b_p_down[e * stride_gate : (e + 1) * stride_gate]
                csd = b_s_down[e * stride_scales : (e + 1) * stride_scales]
                cbd = b_b_down[e * stride_biases : (e + 1) * stride_biases]

                expert_blob = cg + csg + cbg + cu + csu + cbu + cd + csd + cbd
                pad = b"\x00" * (EXPERT_STRIDE - len(expert_blob))
                lf.write(expert_blob + pad)

                expert_records.append({
                    "expert": e,
                    "offset": expert_offset,
                    "size": EXPERT_STRIDE,
                    "tensors": {
                        "gate": {"bits": 4, "dtype": "U32", "offset": 0, "shape": [704, 2816], "size": 991232},
                        "gate_scales": {"dtype": "BF16", "offset": 991232, "shape": [704, 44], "size": 61952},
                        "gate_biases": {"dtype": "BF16", "offset": 1053184, "shape": [704, 44], "size": 61952},
                        "up": {"bits": 4, "dtype": "U32", "offset": 1115136, "shape": [704, 2816], "size": 991232},
                        "up_scales": {"dtype": "BF16", "offset": 2106368, "shape": [704, 44], "size": 61952},
                        "up_biases": {"dtype": "BF16", "offset": 2168320, "shape": [704, 44], "size": 61952},
                        "down": {"bits": 4, "dtype": "U32", "offset": 2230272, "shape": [2816, 704], "size": 991232},
                        "down_scales": {"dtype": "BF16", "offset": 3221504, "shape": [2816, 11], "size": 61952},
                        "down_biases": {"dtype": "BF16", "offset": 3283456, "shape": [2816, 11], "size": 61952},
                    },
                })

        del gate_up, down, gate, up
        del p_gate, s_gate, b_gate, p_up, s_up, b_up, p_down, s_down, b_down
        del b_p_gate, b_s_gate, b_b_gate, b_p_up, b_s_up, b_b_up, b_p_down, b_s_down, b_b_down
        gc.collect()

        layout_layers.append({
            "layer": L,
            "file": layer_file_name,
            "experts": expert_records,
        })
        print(f"[{L + 1}/{NUM_LAYERS}] Packing layer {L:02d}/29 in {time.time() - t_layer:.2f}s")

    layout_json = {
        "numLayers": NUM_LAYERS,
        "expertsPerLayer": NUM_EXPERTS,
        "expertStride": EXPERT_STRIDE,
        "layers": layout_layers,
    }
    (experts_dir / "layout.json").write_text(json.dumps(layout_json, indent=2))

    print("\n--- 2. Packing Resident Parameters (model_weights.bin) ---")
    resident_entries = []

    def add_quantized(name: str, tensor: torch.Tensor, bits: int = 4):
        packed, scales, biases = quantize_affine_torch(tensor, bits)
        t_shape = list(tensor.shape) if len(tensor.shape) > 0 else [1]
        shape = t_shape + [0] * (4 - len(t_shape))
        resident_entries.append({
            "name": name,
            "dtype": 0,  # U32
            "shape4": tuple(shape[:4]),
            "data_bytes": tensor_to_bytes(packed),
            "scale_bytes": tensor_to_bytes(scales),
            "bias_bytes": tensor_to_bytes(biases),
        })

    def add_bf16(name: str, tensor: torch.Tensor):
        t_shape = list(tensor.shape) if len(tensor.shape) > 0 else [1]
        shape = t_shape + [0] * (4 - len(t_shape))
        resident_entries.append({
            "name": name,
            "dtype": 1,  # BF16
            "shape4": tuple(shape[:4]),
            "data_bytes": tensor_to_bytes(tensor.to(torch.bfloat16)),
        })

    # Embedding
    print("  Processing embed_tokens...")
    embed = reader.get("model.language_model.embed_tokens.weight")
    add_quantized("language_model.model.embed_tokens.weight", embed, bits=4)

    # Layer resident parameters
    for L in range(NUM_LAYERS):
        is_full = L in FULL_ATTENTION_LAYERS
        prefix = f"model.language_model.layers.{L}"
        out_prefix = f"language_model.model.layers.{L}"

        # Attention
        add_quantized(f"{out_prefix}.self_attn.q_proj.weight", reader.get(f"{prefix}.self_attn.q_proj.weight"), bits=4)
        add_quantized(f"{out_prefix}.self_attn.k_proj.weight", reader.get(f"{prefix}.self_attn.k_proj.weight"), bits=4)
        if not is_full:
            add_quantized(f"{out_prefix}.self_attn.v_proj.weight", reader.get(f"{prefix}.self_attn.v_proj.weight"), bits=4)
        add_quantized(f"{out_prefix}.self_attn.o_proj.weight", reader.get(f"{prefix}.self_attn.o_proj.weight"), bits=4)
        add_bf16(f"{out_prefix}.self_attn.q_norm.weight", reader.get(f"{prefix}.self_attn.q_norm.weight"))
        add_bf16(f"{out_prefix}.self_attn.k_norm.weight", reader.get(f"{prefix}.self_attn.k_norm.weight"))

        # Router (8-bit proj, BF16 scale / per_expert_scale)
        add_quantized(f"{out_prefix}.router.proj.weight", reader.get(f"{prefix}.router.proj.weight"), bits=8)
        add_bf16(f"{out_prefix}.router.scale", reader.get(f"{prefix}.router.scale"))
        add_bf16(f"{out_prefix}.router.per_expert_scale", reader.get(f"{prefix}.router.per_expert_scale"))

        # Shared MLP
        add_quantized(f"{out_prefix}.mlp.gate_proj.weight", reader.get(f"{prefix}.mlp.gate_proj.weight"), bits=4)
        add_quantized(f"{out_prefix}.mlp.up_proj.weight", reader.get(f"{prefix}.mlp.up_proj.weight"), bits=4)
        add_quantized(f"{out_prefix}.mlp.down_proj.weight", reader.get(f"{prefix}.mlp.down_proj.weight"), bits=4)

        # Norms & scalar
        add_bf16(f"{out_prefix}.input_layernorm.weight", reader.get(f"{prefix}.input_layernorm.weight"))
        add_bf16(f"{out_prefix}.post_attention_layernorm.weight", reader.get(f"{prefix}.post_attention_layernorm.weight"))
        add_bf16(f"{out_prefix}.pre_feedforward_layernorm.weight", reader.get(f"{prefix}.pre_feedforward_layernorm.weight"))
        add_bf16(f"{out_prefix}.pre_feedforward_layernorm_2.weight", reader.get(f"{prefix}.pre_feedforward_layernorm_2.weight"))
        add_bf16(f"{out_prefix}.post_feedforward_layernorm.weight", reader.get(f"{prefix}.post_feedforward_layernorm.weight"))
        add_bf16(f"{out_prefix}.post_feedforward_layernorm_1.weight", reader.get(f"{prefix}.post_feedforward_layernorm_1.weight"))
        add_bf16(f"{out_prefix}.post_feedforward_layernorm_2.weight", reader.get(f"{prefix}.post_feedforward_layernorm_2.weight"))
        add_bf16(f"{out_prefix}.layer_scalar", reader.get(f"{prefix}.layer_scalar"))

    # Final norm
    print("  Processing norm...")
    add_bf16("language_model.model.norm.weight", reader.get("model.language_model.norm.weight"))
    reader.close()

    weights_bin_path = output_dir / "model_weights.bin"
    print(f"  Writing {len(resident_entries)} resident tensors to {weights_bin_path.name}...")
    pack_resident_file(resident_entries, weights_bin_path)

    print("\n--- 3. Tokenizer and Manifest ---")
    for fname in ["tokenizer.json", "tokenizer_config.json", "config.json", "chat_template.jinja", "generation_config.json"]:
        src = staging_dir / fname
        if src.exists():
            shutil.copy2(src, tokenizer_dir / fname)
            if fname in ("config.json", "generation_config.json", "chat_template.jinja"):
                shutil.copy2(src, output_dir / fname)

    # Compute manifest file inventory
    files_map = {}
    for p in output_dir.rglob("*"):
        if p.is_file() and p.name != "manifest.json" and p.name != "verified-install.json":
            rel = str(p.relative_to(output_dir))
            files_map[rel] = {
                "sha256": sha256_file(p),
                "size": p.stat().st_size,
            }

    source_index_sha = sha256_file(staging_dir / "model.safetensors.index.json")

    manifest = {
        "arch": {
            "attentionKEqV": True,
            "attentionScale": 1.0,
            "attnOutputGate": False,
            "embeddingScaledBySqrtHidden": True,
            "family": "gemma4",
            "ffnIntermediate": 2112,
            "ffnSandwichNorms": True,
            "finalLogitSoftcap": 30.0,
            "fullAttentionLayerMask": [1 if i in FULL_ATTENTION_LAYERS else 0 for i in range(NUM_LAYERS)],
            "fullHeadDim": 512,
            "fullRopeTheta": 1000000.0,
            "headDim": 256,
            "hiddenActivation": "gelu_pytorch_tanh",
            "hiddenSize": 2816,
            "moeIntermediateSize": 704,
            "numExperts": 128,
            "numFullKVHeads": 2,
            "numHeads": 16,
            "numKVHeads": 8,
            "numLayers": 30,
            "partialRotaryFactor": 0.25,
            "ropeNeoxSubdim": False,
            "ropeTheta": 10000.0,
            "routerScaled": True,
            "sharedExpertGated": False,
            "slidingWindow": 1024,
            "tieWordEmbeddings": True,
            "topKExperts": 8,
            "vocabSize": 262144,
        },
        "bitWidthOverridesHonored": 30,
        "expertsPerLayer": 128,
        "expertStride": EXPERT_STRIDE,
        "files": files_map,
        "flags": {
            "aneSharedExpert": False,
            "streamingPresent": True,
            "turboQuantKV": False,
        },
        "magic": "GTURBO",
        "modelID": model_id,
        "numLayers": NUM_LAYERS,
        "quant": {
            "attention": {
                "biasType": "BF16",
                "groupSize": 64,
                "scaleType": "BF16",
                "scheme": "affine",
                "weightBits": 4,
            },
            "embedding": {
                "biasType": "BF16",
                "groupSize": 64,
                "scaleType": "BF16",
                "scheme": "affine",
                "weightBits": 4,
            },
            "routedExpert": {
                "biasType": "BF16",
                "groupSize": 64,
                "scaleType": "BF16",
                "scheme": "affine",
                "weightBits": 4,
            },
            "router": {
                "biasType": "BF16",
                "groupSize": 64,
                "scaleType": "BF16",
                "scheme": "affine",
                "weightBits": 8,
            },
            "sharedExpert": {
                "biasType": "BF16",
                "groupSize": 64,
                "scaleType": "BF16",
                "scheme": "affine",
                "weightBits": 4,
            },
        },
        "sourceSnapshotHash": f"sha256:{source_index_sha}",
        "versionMajor": 1,
        "versionMinor": 0,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"  Emitted manifest.json with {len(files_map)} files")

    elapsed = time.time() - t0
    print(f"\nModel converted successfully in {elapsed:.1f}s ({elapsed / 60:.1f} min)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=REPO_ID, help=f"Hugging Face repository ID (default: {REPO_ID})")
    parser.add_argument("--staging", type=Path, default=DEFAULT_STAGING, help=f"Staging path (default: {DEFAULT_STAGING})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"Output path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--revision", default="", help="Hugging Face revision sha or branch")
    parser.add_argument("--model-id", default="", help="Identifier stored in manifest.json")
    parser.add_argument("--repack", type=Path, default=None, help="Path to TinyTitanRepack binary")
    parser.add_argument("--plan", action="store_true", help="Print plan and exit without downloading or converting")
    parser.add_argument("--skip-download", action="store_true", help="Skip download and convert directly from existing staging files")
    args = parser.parse_args()

    model_id = args.model_id or args.repo

    if args.plan:
        print(f"Model ID: {model_id}")
        print(f"Staging:  {args.staging}")
        print(f"Output:   {args.output}")
        print(f"Files to download: ~51.6 GB across shards")
        print(f"Final output: ~16.0 GB (1.35 GB resident + 30 x 429.9 MB expert layers)")
        return 0

    if not args.skip_download:
        print(f"=== Step 1: Downloading from {args.repo} ===")
        download_repo(args.repo, args.staging, revision=args.revision or None)
    else:
        print("=== Step 1: Skipping download (using existing staging files) ===")

    print(f"\n=== Step 2: Converting model to {args.output} ===")
    convert_model(args.staging, args.output, model_id=model_id)

    print("\n=== Step 3: Verifying Install with TinyTitanRepack ===")
    repack_bin = None
    if args.repack and args.repack.exists():
        repack_bin = args.repack
    else:
        for cand in [Path.home() / ".tinytitan/bin/TinyTitanRepack", Path(__file__).resolve().parent.parent / ".build/release/TinyTitanRepack"]:
            if cand.exists():
                repack_bin = cand
                break

    if repack_bin:
        import subprocess
        res = subprocess.run([str(repack_bin), "--verify-install", "--input-gturbo", str(args.output)], capture_output=True, text=True)
        print(res.stdout)
        if res.returncode != 0:
            print(f"Verification error: {res.stderr}", file=sys.stderr)
            return res.returncode
    else:
        print("  Warning: TinyTitanRepack binary not found for verification")

    print("\n=== Conversion complete! ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
