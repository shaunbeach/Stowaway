#!/usr/bin/env python3
"""De-interleave gate and up projections in packed_experts/layer_XX.bin for Inkling-2-Mini.

In the HuggingFace safetensors checkpoint, w13_weight is packed interleaved row-by-row:
  Row 2*r is gate[r], Row 2*r + 1 is up[r].
During initial conversion, w13 was sliced linearly (:1152 and 1152:), causing gate and up
to each receive alternating rows of gate and up.
Because each row was quantized independently with row-wise affine scales and biases,
true gate and up rows can be recovered exactly by de-interleaving the concatenated rows:
  true_gate = all_rows[0::2]
  true_up   = all_rows[1::2]
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

# Usage: fix_inkling2_experts.py [model dir]; default: inkling-2-mini_4Bit in
# $TINYTITAN_MODELS_DIR (or ~/.tinytitan/models).
MODEL_DIR = (Path(sys.argv[1]) if len(sys.argv) > 1 else
             Path(os.environ.get("TINYTITAN_MODELS_DIR", str(Path.home() / ".tinytitan" / "models")))
             / "inkling-2-mini_4Bit")
NUM_LAYERS = 24
NUM_EXPERTS = 128
EXPERT_STRIDE = 4489216

W_SIZE = 1327104  # 1152 * 1152 bytes (1152 rows of 2304 4-bit weights)
SB_SIZE = 82944   # 1152 * 72 bytes (1152 rows of 36 BF16 values)

GATE_W_OFF = 0
GATE_S_OFF = 1327104
GATE_B_OFF = 1410048

UP_W_OFF = 1492992
UP_S_OFF = 2820096
UP_B_OFF = 2903040


def process_layer(layer_path: Path) -> str:
    print(f"Processing {layer_path.name}...")
    t0 = time.time()
    hasher = hashlib.sha256()

    with open(layer_path, "r+b") as f:
        for e in range(NUM_EXPERTS):
            base = e * EXPERT_STRIDE

            # 1. Read gate tensors
            f.seek(base + GATE_W_OFF)
            gw_bytes = f.read(W_SIZE)
            f.seek(base + GATE_S_OFF)
            gs_bytes = f.read(SB_SIZE)
            f.seek(base + GATE_B_OFF)
            gb_bytes = f.read(SB_SIZE)

            # 2. Read up tensors
            f.seek(base + UP_W_OFF)
            uw_bytes = f.read(W_SIZE)
            f.seek(base + UP_S_OFF)
            us_bytes = f.read(SB_SIZE)
            f.seek(base + UP_B_OFF)
            ub_bytes = f.read(SB_SIZE)

            # 3. Reshape into row arrays
            gw = np.frombuffer(gw_bytes, dtype=np.uint8).reshape(1152, 1152)
            uw = np.frombuffer(uw_bytes, dtype=np.uint8).reshape(1152, 1152)

            gs = np.frombuffer(gs_bytes, dtype=np.uint8).reshape(1152, 72)
            us = np.frombuffer(us_bytes, dtype=np.uint8).reshape(1152, 72)

            gb = np.frombuffer(gb_bytes, dtype=np.uint8).reshape(1152, 72)
            ub = np.frombuffer(ub_bytes, dtype=np.uint8).reshape(1152, 72)

            # 4. Concatenate and de-interleave
            all_w = np.concatenate([gw, uw], axis=0)
            all_s = np.concatenate([gs, us], axis=0)
            all_b = np.concatenate([gb, ub], axis=0)

            true_gw = all_w[0::2].tobytes()
            true_uw = all_w[1::2].tobytes()

            true_gs = all_s[0::2].tobytes()
            true_us = all_s[1::2].tobytes()

            true_gb = all_b[0::2].tobytes()
            true_ub = all_b[1::2].tobytes()

            # 5. Write back in place
            f.seek(base + GATE_W_OFF)
            f.write(true_gw)
            f.seek(base + GATE_S_OFF)
            f.write(true_gs)
            f.seek(base + GATE_B_OFF)
            f.write(true_gb)

            f.seek(base + UP_W_OFF)
            f.write(true_uw)
            f.seek(base + UP_S_OFF)
            f.write(true_us)
            f.seek(base + UP_B_OFF)
            f.write(true_ub)

        # Compute SHA-256
        f.seek(0)
        while chunk := f.read(4 * 1024 * 1024):
            hasher.update(chunk)

    elapsed = time.time() - t0
    sha = hasher.hexdigest()
    print(f"  Done in {elapsed:.2f}s (sha256: {sha[:16]}...)")
    return sha


def main() -> int:
    if not MODEL_DIR.exists():
        print(f"Error: model dir {MODEL_DIR} does not exist", file=sys.stderr)
        return 1

    manifest_path = MODEL_DIR / "manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    experts_dir = MODEL_DIR / "packed_experts"
    t_start = time.time()

    for l in range(NUM_LAYERS):
        layer_file = f"layer_{l:02d}.bin"
        layer_path = experts_dir / layer_file
        if not layer_path.exists():
            print(f"Error: missing {layer_path}", file=sys.stderr)
            return 1

        new_sha = process_layer(layer_path)
        manifest["files"][f"packed_experts/{layer_file}"]["sha256"] = new_sha

    # Update manifest.json
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nUpdated {manifest_path} with new SHA256 hashes.")
    print(f"All 24 layers de-interleaved in {time.time() - t_start:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
