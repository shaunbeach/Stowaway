#!/usr/bin/env python3
"""Reference check for TinyTitan's vision encoder.

Loads a Qwen3-VL merger mmproj (the GGUF llama.cpp and the model publishers
ship, e.g. Qwen 3.6 / Ornith 1.5 35B-A3B) into transformers'
`Qwen3VLVisionModel`, runs it on the patches TinyTitan dumped, and compares the
output with TinyTitan's embeddings.

    TINYTITAN_TEST_MMPROJ=<mmproj.gguf> TINYTITAN_TEST_VISION_IMAGE=<image> \\
    TINYTITAN_TEST_VISION_DUMP=<dir> swift test --no-parallel --filter VisionEncoderLiveTests
    python3 tools/vision_reference.py --mmproj <mmproj.gguf> --dump <dir>

The dump directory holds `grid.json` ({"height", "width"} in patches),
`patches.f32` ([N, 3*p*p] float32, merge order, one frame) and
`embeddings.f32` ([N/4, projection] float32). The reference duplicates the
frame for the temporal axis, as Qwen's processor does for a still image.

Needs numpy, torch, transformers (>= 4.57, for qwen3_vl) and gguf.
"""

import argparse
import json
import pathlib
import sys

import numpy as np


def load_tensors(path):
    from gguf import GGUFReader

    reader = GGUFReader(path)
    meta = {}
    for field in reader.fields.values():
        if field.types and field.types[0].name != "ARRAY":
            value = field.parts[field.data[0]]
            meta[field.name] = value.tobytes().decode() if field.types[0].name == "STRING" else value[0]
    tensors = {}
    for t in reader.tensors:
        raw = np.asarray(t.data)
        if t.tensor_type.name == "BF16":
            a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t.tensor_type.name in ("F16", "F32"):
            a = raw.astype(np.float32)
        else:
            sys.exit(f"tensor {t.name} is {t.tensor_type.name}; only F32/F16/BF16 are supported")
        tensors[t.name] = a.reshape([int(x) for x in reversed(t.shape)])
    return meta, tensors


def build_model(meta, tensors):
    import torch
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    depth = int(meta["clip.vision.block_count"])
    hidden = int(meta["clip.vision.embedding_length"])
    config = Qwen3VLVisionConfig(
        depth=depth,
        hidden_size=hidden,
        intermediate_size=int(meta["clip.vision.feed_forward_length"]),
        num_heads=int(meta["clip.vision.attention.head_count"]),
        out_hidden_size=int(meta["clip.vision.projection_dim"]),
        patch_size=int(meta["clip.vision.patch_size"]),
        spatial_merge_size=int(meta.get("clip.vision.spatial_merge_size", 2)),
        temporal_patch_size=2,
        num_position_embeddings=tensors["v.position_embd.weight"].shape[0],
        deepstack_visual_indexes=[],
        hidden_act="gelu_pytorch_tanh",
        in_channels=3,
    )
    config._attn_implementation = "eager"
    model = Qwen3VLVisionModel(config).float().eval()
    sd = {
        "patch_embed.proj.weight": np.stack(
            [tensors["v.patch_embd.weight"], tensors["v.patch_embd.weight.1"]], axis=2),
        "patch_embed.proj.bias": tensors["v.patch_embd.bias"],
        "pos_embed.weight": tensors["v.position_embd.weight"],
        "merger.norm.weight": tensors["v.post_ln.weight"],
        "merger.norm.bias": tensors["v.post_ln.bias"],
        "merger.linear_fc1.weight": tensors["mm.0.weight"],
        "merger.linear_fc1.bias": tensors["mm.0.bias"],
        "merger.linear_fc2.weight": tensors["mm.2.weight"],
        "merger.linear_fc2.bias": tensors["mm.2.bias"],
    }
    names = [("attn_qkv", "attn.qkv"), ("attn_out", "attn.proj"), ("ffn_up", "mlp.linear_fc1"),
             ("ffn_down", "mlp.linear_fc2"), ("ln1", "norm1"), ("ln2", "norm2")]
    for i in range(depth):
        for ours, theirs in names:
            for part in ("weight", "bias"):
                sd[f"blocks.{i}.{theirs}.{part}"] = tensors[f"v.blk.{i}.{ours}.{part}"]
    state = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        sys.exit(f"state dict mismatch: missing={missing} unexpected={unexpected}")
    return model, config


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--dump", required=True, help="directory TinyTitan's live test wrote")
    args = ap.parse_args()

    dump = pathlib.Path(args.dump)
    grid = json.loads((dump / "grid.json").read_text())
    meta, tensors = load_tensors(args.mmproj)
    model, config = build_model(meta, tensors)

    p = config.patch_size
    patches = np.fromfile(dump / "patches.f32", dtype=np.float32).reshape(-1, 3, p, p)
    # Qwen's processor repeats a still image along the temporal axis:
    # (c, t, ph, pw) per patch.
    pixel_values = np.repeat(patches[:, :, None, :, :], 2, axis=2).reshape(patches.shape[0], -1)
    grid_thw = torch.tensor([[1, grid["height"], grid["width"]]])
    inputs = torch.from_numpy(pixel_values)
    with torch.no_grad():
        reference, _ = model(inputs, grid_thw)
        # The same model in bf16 -- the dtype the checkpoint ships and is
        # usually served in -- is the yardstick for "close enough".
        served, _ = model.to(torch.bfloat16)(inputs.to(torch.bfloat16), grid_thw)
    reference = reference.numpy()
    served = served.float().numpy()

    ours = np.fromfile(dump / "embeddings.f32", dtype=np.float32).reshape(reference.shape)

    def stats(x):
        rel = np.linalg.norm(x - reference) / np.linalg.norm(reference)
        cos = np.sum(x * reference, axis=1) / (
            np.linalg.norm(x, axis=1) * np.linalg.norm(reference, axis=1))
        return rel, cos, np.abs(x - reference).max()

    rel, cos, worst = stats(ours)
    served_rel, served_cos, served_worst = stats(served)
    print(f"grid {grid['height']}x{grid['width']} patches -> {reference.shape[0]} tokens x {reference.shape[1]}")
    print(f"TinyTitan vs fp32:   relative L2 {rel:.5f}  max abs {worst:.4f}  "
          f"cosine min {cos.min():.6f} mean {cos.mean():.6f}")
    print(f"torch bf16 vs fp32:  relative L2 {served_rel:.5f}  max abs {served_worst:.4f}  "
          f"cosine min {served_cos.min():.6f} mean {served_cos.mean():.6f}")
    # Pass when TinyTitan is closer to the fp32 reference than the model's own
    # bf16 serving precision is, with an absolute ceiling besides.
    ok = rel < min(0.03, served_rel) and cos.mean() > 0.9995
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
