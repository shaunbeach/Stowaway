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

`--minicpm` checks MiniCPM-V 4.7 (MiniCPMVisionEncoderLiveTests, which also
dumps `coordinates.i32`) against llama.cpp's graph written out in torch.

`--inkling` checks Inkling 2 (InklingVisionEncoderLiveTests) against
transformers' `Inkling2VisionModel` written out in torch, and with `--image`
also the dumped pixels against its image processor.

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


def load_gemma_pack(pack_dir):
    """A Gemma 4 vision pack (`<model>.vision.gturbo`, TurboFieldfare's format):
    manifest.json lists every tensor's dtype, shape and offset in
    vision_weights.bin. Returns float32 numpy arrays by name; the 4-bit
    projector is dequantized (MLX affine: 8 nibbles per u32, low first,
    value = q * scale + bias per group of 64)."""
    pack = pathlib.Path(pack_dir)
    manifest = json.loads((pack / "manifest.json").read_text())
    blob = np.memmap(pack / "vision_weights.bin", dtype=np.uint8, mode="r")
    raw = {}
    for t in manifest["tensors"]:
        data = blob[t["offset"]:t["offset"] + t["size"]]
        if t["dtype"] == "bf16":
            a = (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t["dtype"] == "u32":
            a = np.frombuffer(data, dtype=np.uint32)
        else:
            sys.exit(f"unsupported dtype {t['dtype']} for {t['name']}")
        raw[t["name"]] = a.reshape(t["shape"])
    stem = "embed_vision.embedding_projection."
    packed, scales, biases = raw.pop(stem + "weight"), raw.pop(stem + "scales"), raw.pop(stem + "biases")
    rows = packed.shape[0]
    nibbles = ((packed[..., None] >> (np.arange(8, dtype=np.uint32) * 4)) & 0xF).reshape(rows, -1)
    q = nibbles.astype(np.float32).reshape(rows, scales.shape[1], -1)
    raw[stem + "weight"] = (q * scales[..., None] + biases[..., None]).reshape(rows, -1)
    return raw


def gemma_main(args):
    import torch
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig, Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel, Gemma4MultimodalEmbedder

    install_config = json.loads(pathlib.Path(args.install_config).read_text())
    vc = dict(install_config["vision_config"])
    vc["rope_parameters"] = {"rope_theta": vc["rope_parameters"]["rope_theta"], "rope_type": "axial"}
    config = Gemma4VisionConfig(**{k: v for k, v in vc.items() if k not in ("_name_or_path", "architectures", "id2label", "label2id")})
    config._attn_implementation = "eager"
    tensors = load_gemma_pack(args.gemma_pack)
    tower = Gemma4VisionModel(config).float().eval()
    state = {k[len("vision_tower."):]: torch.from_numpy(np.ascontiguousarray(v))
             for k, v in tensors.items() if k.startswith("vision_tower.")}
    missing, unexpected = tower.load_state_dict(state, strict=False)
    if missing or unexpected:
        sys.exit(f"vision state mismatch: missing={missing} unexpected={unexpected}")
    text = Gemma4TextConfig(hidden_size=install_config["text_config"]["hidden_size"])
    embedder = Gemma4MultimodalEmbedder(config, text).float().eval()
    embedder.embedding_projection.weight.data = torch.from_numpy(
        np.ascontiguousarray(tensors["embed_vision.embedding_projection.weight"]))

    dump = pathlib.Path(args.dump)
    patches = np.fromfile(dump / "patches.f32", dtype=np.float32).reshape(1, -1, 768)
    positions = np.fromfile(dump / "positions.i32", dtype=np.int32).reshape(1, -1, 2)
    with torch.no_grad():
        pixel = torch.from_numpy(patches)
        pos = torch.from_numpy(positions.astype(np.int64))
        reference = embedder(tower(pixel_values=pixel, pixel_position_ids=pos).last_hidden_state).numpy()
        served = embedder.to(torch.bfloat16)(
            tower.to(torch.bfloat16)(pixel_values=pixel.to(torch.bfloat16),
                                     pixel_position_ids=pos).last_hidden_state).float().numpy()
    reference = reference.reshape(-1, reference.shape[-1])
    served = served.reshape(reference.shape)
    ours = np.fromfile(dump / "embeddings.f32", dtype=np.float32).reshape(reference.shape)
    report(ours, served, reference, f"{positions.shape[1]} patches")


def minicpm_forward(meta, tensors, patches, grid, dtype):
    """MiniCPM-V 4.7's tower as llama.cpp's `clip_graph_minicpmv4_6` builds it:
    patches row-major, gathers by explicit row-major indices -- deliberately not
    the nested order TinyTitan's encoder relies on."""
    import torch
    import torch.nn.functional as F

    def t(name):
        return torch.from_numpy(tensors[name]).to(dtype)

    hidden = int(meta["clip.vision.embedding_length"])
    heads = int(meta["clip.vision.attention.head_count"])
    depth = int(meta["clip.vision.block_count"])
    eps = float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
    insert = int(np.asarray(tensors["__wa_layer_indexes"])[0])
    gh, gw = grid["height"], grid["width"]
    n = gh * gw

    def ln(x, prefix):
        return F.layer_norm(x, (x.shape[-1],), t(prefix + ".weight"), t(prefix + ".bias"), eps)

    def linear(x, prefix):
        return x @ t(prefix + ".weight").T + t(prefix + ".bias")

    def attention(x, prefix, mask=None):
        q, k, v = (linear(x, f"{prefix}.attn_{w}").view(-1, heads, hidden // heads).transpose(0, 1)
                   for w in ("q", "k", "v"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return linear(out.transpose(0, 1).reshape(-1, hidden), f"{prefix}.attn_out")

    def block(x, i):
        p = f"v.blk.{i}"
        x = x + attention(ln(x, p + ".ln1"), p)
        h = F.gelu(linear(ln(x, p + ".ln2"), p + ".ffn_up"), approximate="tanh")
        return x + linear(h, p + ".ffn_down")

    def ds_index(rows, cols, dr, dc):
        return torch.tensor([(2 * i + dr) * cols + 2 * j + dc
                             for i in range(rows // 2) for j in range(cols // 2)])

    weight = t("v.patch_embd.weight").reshape(hidden, -1)
    x = patches.to(dtype) @ weight.T + t("v.patch_embd.bias")
    side = int(round(tensors["v.position_embd.weight"].shape[0] ** 0.5))
    pos = [int(np.floor(side * i / gh)) * side + int(np.floor(side * j / gw))
           for i in range(gh) for j in range(gw)]
    x = x + t("v.position_embd.weight")[pos]
    for i in range(insert + 1):
        x = block(x, i)
    # Window merger: window-major reorder, block-diagonal mask, back.
    window = torch.tensor([(2 * wi + a) * gw + 2 * wj + b
                           for wi in range(gh // 2) for wj in range(gw // 2)
                           for a in range(2) for b in range(2)])
    inverse = torch.empty_like(window)
    inverse[window] = torch.arange(n)
    mask = torch.full((n, n), float("-inf"), dtype=dtype)
    for w in range(n // 4):
        mask[4 * w:4 * w + 4, 4 * w:4 * w + 4] = 0
    cur = ln(x, "v.vit_merger.ln1")[window]
    x = attention(cur, "v.vit_merger", mask)[inverse] + x
    parts = [x[ds_index(gh, gw, a, b)] for a in range(2) for b in range(2)]
    mean = sum(parts) / 4
    h = F.gelu(linear(ln(torch.cat(parts, dim=1), "v.vit_merger.ds_ln"), "v.vit_merger.ds_ffn_up"),
               approximate="tanh")
    x = linear(h, "v.vit_merger.ds_ffn_down") + mean
    for i in range(insert + 1, depth):
        x = block(x, i)
    x = ln(x, "v.post_ln")
    parts = [x[ds_index(gh // 2, gw // 2, a, b)] for a in range(2) for b in range(2)]
    h = F.gelu(linear(ln(torch.cat(parts, dim=1), "mm.input_norm"), "mm.up"))
    return linear(h, "mm.down").float().numpy()


def minicpm_main(args):
    import torch

    dump = pathlib.Path(args.dump)
    grid = json.loads((dump / "grid.json").read_text())
    meta, tensors = load_tensors(args.mmproj)
    from gguf import GGUFReader
    field = GGUFReader(args.mmproj).fields["clip.vision.wa_layer_indexes"]
    tensors["__wa_layer_indexes"] = np.array([int(field.parts[i][0]) for i in field.data])
    p = int(meta["clip.vision.patch_size"])
    patches = np.fromfile(dump / "patches.f32", dtype=np.float32).reshape(-1, 3 * p * p)
    coords = np.fromfile(dump / "coordinates.i32", dtype=np.int32).reshape(-1, 2)
    # TinyTitan's nested order back to row-major, which the reference indexes.
    row_major = np.empty_like(patches)
    row_major[coords[:, 0] * grid["width"] + coords[:, 1]] = patches
    inputs = torch.from_numpy(row_major)
    with torch.no_grad():
        reference = minicpm_forward(meta, tensors, inputs, grid, torch.float32)
        served = minicpm_forward(meta, tensors, inputs, grid, torch.bfloat16)
    ours = np.fromfile(dump / "embeddings.f32", dtype=np.float32).reshape(reference.shape)
    report(ours, served, reference, f"grid {grid['height']}x{grid['width']} patches")


def inkling_pixels(path, p):
    """transformers' Inkling2ImageProcessor: checkerboard under transparency,
    pad right and bottom to 2p blocks with -1 on the 0-255 scale, (x/255-.5)/.5.
    Returns ([N, 3*p*p] channel-major in merge order, grid in patches)."""
    from PIL import Image

    image = Image.open(path)
    if image.has_transparency_data:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.int32)
        ys, xs = np.indices(rgba.shape[:2])
        under = np.where((ys // 8 + xs // 8) % 2 == 0, 204, 153)[..., None]
        a = rgba[..., 3:]
        rgb = (rgba[..., :3] * a + under * (255 - a) + 127) // 255
    else:
        rgb = np.asarray(image.convert("RGB"))
    side = 2 * p
    h, w = rgb.shape[:2]
    rows, cols = -(-h // side), -(-w // side)
    padded = np.full((rows * side, cols * side, 3), -1.0, np.float32)
    padded[:h, :w] = rgb
    x = (padded / 255 - 0.5) / 0.5
    x = x.reshape(rows, 2, p, cols, 2, p, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    return x.reshape(-1, 3 * p * p), {"height": 2 * rows, "width": 2 * cols}


def inkling_forward(meta, tensors, patches, grid, dtype):
    import torch
    import torch.nn.functional as F

    t = {k: torch.from_numpy(np.array(v)).to(dtype) for k, v in tensors.items()}
    hidden = int(meta["clip.vision.embedding_length"])
    heads = int(meta["clip.vision.attention.head_count"])
    depth = int(meta["clip.vision.block_count"])
    eps = float(meta["clip.vision.attention.layer_norm_epsilon"])
    theta = float(meta.get("clip.vision.rope.freq_base", 10000.0))
    hd = hidden // heads
    gh, gw = grid["height"], grid["width"]

    def linear(x, name):
        return F.linear(x, t[name + ".weight"], t.get(name + ".bias"))

    def ln(x, name):
        return F.layer_norm(x, (hidden,), t[name + ".weight"], t[name + ".bias"], eps)

    # (row, col) of each patch in merge order.
    rows, cols = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    merge = lambda g: g.reshape(gh // 2, 2, gw // 2, 2).permute(0, 2, 1, 3).reshape(-1)
    rows, cols = merge(rows), merge(cols)

    table = t["v.position_embd.weight"]
    side = int(round(table.shape[0] ** 0.5))
    pos = F.interpolate(table.float().reshape(1, side, side, hidden).permute(0, 3, 1, 2),
                        size=(gh, gw), mode="bilinear", align_corners=False)[0]
    pos = pos[:, rows, cols].T.to(dtype)
    x = F.linear(patches.to(dtype), t["v.patch_embd.weight"].reshape(hidden, -1)) + pos
    cls = (t["v.class_embd"] + t["v.class_position_embd.weight"]).reshape(1, hidden)
    x = ln(torch.cat([cls, x]), "v.pre_ln")

    # Axial rotary over interleaved pairs, width first; class token at (0, 0).
    inv = 1.0 / theta ** (torch.arange(0, hd // 2, 2).float() / (hd // 2))
    zero = torch.zeros(1)
    ph = torch.cat([zero, rows.float() + 1])
    pw = torch.cat([zero, cols.float() + 1])
    angles = torch.cat([pw[:, None] * inv, ph[:, None] * inv], dim=-1)
    turn = torch.polar(torch.ones_like(angles), angles)[:, None]

    def rotate(v):
        z = torch.view_as_complex(v.float().reshape(*v.shape[:-1], -1, 2))
        return torch.view_as_real(z * turn).flatten(-2).to(dtype)

    for i in range(depth):
        p = f"v.blk.{i}."
        h = ln(x, p + "ln1")
        q, k, v = (linear(h, p + n).reshape(-1, heads, hd) for n in ("attn_q", "attn_k", "attn_v"))
        q, k = rotate(q), rotate(k)
        a = F.scaled_dot_product_attention(*(y.transpose(0, 1)[None] for y in (q, k, v)))
        x = x + t[p + "ls1.weight"] * linear(a[0].transpose(0, 1).reshape(-1, hidden), p + "attn_out")
        h = F.gelu(linear(ln(x, p + "ln2"), p + "ffn_up"))
        x = x + t[p + "ls2.weight"] * linear(h, p + "ffn_down")
    h = x[1:].reshape(-1, 4 * hidden)
    return linear(F.gelu(linear(h, "mm.1")), "mm.2").float().numpy()


def inkling_main(args):
    import torch

    dump = pathlib.Path(args.dump)
    grid = json.loads((dump / "grid.json").read_text())
    meta, tensors = load_tensors(args.mmproj)
    p = int(meta["clip.vision.patch_size"])
    patches = np.fromfile(dump / "patches.f32", dtype=np.float32).reshape(-1, 3 * p * p)
    if args.image:
        expected, expected_grid = inkling_pixels(args.image, p)
        if expected_grid != grid:
            sys.exit(f"grid {grid}, the processor makes {expected_grid}")
        print(f"pixels: max difference {np.abs(expected - patches).max() * 127.5:.3f} on the 0-255 scale")
    inputs = torch.from_numpy(patches)
    with torch.no_grad():
        reference = inkling_forward(meta, tensors, inputs, grid, torch.float32)
        served = inkling_forward(meta, tensors, inputs, grid, torch.bfloat16)
    ours = np.fromfile(dump / "embeddings.f32", dtype=np.float32).reshape(reference.shape)
    report(ours, served, reference, f"grid {grid['height']}x{grid['width']} patches")


def report(ours, served, reference, what):
    def stats(x):
        rel = np.linalg.norm(x - reference) / np.linalg.norm(reference)
        cos = np.sum(x * reference, axis=1) / (
            np.linalg.norm(x, axis=1) * np.linalg.norm(reference, axis=1))
        return rel, cos, np.abs(x - reference).max()
    rel, cos, worst = stats(ours)
    served_rel, served_cos, served_worst = stats(served)
    print(f"{what} -> {reference.shape[0]} tokens x {reference.shape[1]}")
    print(f"TinyTitan vs fp32:   relative L2 {rel:.5f}  max abs {worst:.4f}  "
          f"cosine min {cos.min():.6f} mean {cos.mean():.6f}")
    print(f"torch bf16 vs fp32:  relative L2 {served_rel:.5f}  max abs {served_worst:.4f}  "
          f"cosine min {served_cos.min():.6f} mean {served_cos.mean():.6f}")
    ok = rel < min(0.03, served_rel) and cos.mean() > 0.9995
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmproj", help="Qwen3-VL merger mmproj GGUF")
    ap.add_argument("--gemma-pack", help="Gemma 4 vision pack directory (<model>.vision.gturbo)")
    ap.add_argument("--install-config", help="with --gemma-pack: the install's tokenizer/config.json")
    ap.add_argument("--dump", required=True, help="directory TinyTitan's live test wrote")
    ap.add_argument("--minicpm", action="store_true",
                    help="--mmproj is a MiniCPM-V 4.7 mmproj (MiniCPMVisionEncoderLiveTests' dump)")
    ap.add_argument("--inkling", action="store_true",
                    help="--mmproj is an Inkling 2 mmproj (InklingVisionEncoderLiveTests' dump)")
    ap.add_argument("--image", help="with --inkling: the image, to check the dumped pixels too")
    args = ap.parse_args()
    if args.gemma_pack:
        return gemma_main(args)
    if args.minicpm:
        return minicpm_main(args)
    if args.inkling:
        return inkling_main(args)
    if not args.mmproj:
        sys.exit("one of --mmproj or --gemma-pack is required")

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
