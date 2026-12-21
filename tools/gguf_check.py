#!/usr/bin/env python3
"""Check a GGUF before downloading it: read its header from the first bytes of
the file (a local path, or a Hugging Face URL fetched with an HTTP range
request) and say whether Stowaway can install it.

    tools/gguf_check.py <file.gguf | https://huggingface.co/.../resolve/main/x.gguf>

Prints `key=value` lines (architecture, base_model, layers, expert_types,
supported, reason). Exits 0 when the file can be installed, 1 when it cannot,
2 when the header could not be read. Standard library only, so it runs on the
system Python.
"""
import os
import struct
import sys
import urllib.request

SUPPORTED_ARCHS = {"qwen35moe", "inkling2_loop", "gemma4", "qwen4exp"}
EXPERT_TYPES = {"IQ1_S", "IQ1_M", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1",
                "Q2_0", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "NVFP4",
                "F32"}  # F32: an NVFP4 matrix's separate .scale
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0",
}


class Truncated(Exception):
    pass


class Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, fmt):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise Truncated()
        value = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return value[0]

    def string(self):
        n = self.take("<Q")
        if self.pos + n > len(self.data):
            raise Truncated()
        s = self.data[self.pos:self.pos + n].decode("utf-8", "replace")
        self.pos += n
        return s

    def value(self, kind):
        scalar = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
                  7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if kind in scalar:
            return self.take(scalar[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            item, count = self.take("<I"), self.take("<Q")
            values = [self.value(item) for _ in range(count)]
            return values if count <= 16 else "[%d items]" % count
        raise ValueError("unknown GGUF value type %d" % kind)


def read_header(data):
    r = Reader(data)
    if r.data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    r.pos = 4
    r.take("<I")
    tensors, keys = r.take("<Q"), r.take("<Q")
    meta = {}
    for _ in range(keys):
        key = r.string()
        meta[key] = r.value(r.take("<I"))
    infos = []
    for _ in range(tensors):
        name = r.string()
        dims = [r.take("<Q") for _ in range(r.take("<I"))]
        kind = r.take("<I")
        r.take("<Q")
        infos.append((name, dims, GGML_TYPES.get(kind, "type%d" % kind)))
    return meta, infos


def fetch(source, size):
    if source.startswith("http"):
        request = urllib.request.Request(source, headers={"Range": "bytes=0-%d" % (size - 1),
                                                          "User-Agent": "stowaway-gguf-check"})
        token = os.environ.get("HF_TOKEN")
        hub = os.environ.get("TINYTITAN_HF_BASE") or "https://huggingface.co"
        if token and source.startswith(hub.rstrip("/") + "/"):
            # Not sent on to the host a download redirects to.
            request.add_unredirected_header("Authorization", "Bearer " + token)
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read(size)
    with open(source, "rb") as handle:
        return handle.read(size)


def main():
    if len(sys.argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    size = 8 << 20
    while True:
        try:
            meta, infos = read_header(fetch(sys.argv[1], size))
            break
        except Truncated:
            if size >= 128 << 20:
                print("reason=the header is larger than 128 MB")
                return 2
            size *= 2
        except Exception as error:  # network, file or format
            print("reason=%s" % error)
            return 2
    arch = meta.get("general.architecture", "?")
    blocks = meta.get("%s.block_count" % arch, 0)
    mtp = meta.get("%s.nextn_predict_layers" % arch, 0)
    layers = blocks - mtp if isinstance(blocks, int) and isinstance(mtp, int) else blocks
    # A later shard of a split set carries no block_count; count every expert
    # tensor there (the MTP layer is only ever in the set's last block).
    limit = layers if isinstance(layers, int) and layers > 0 else 1 << 30
    expert_types = sorted({t for n, _, t in infos if "_exps." in n
                           and int(n.split(".")[1]) < limit})
    print("architecture=%s" % arch)
    print("name=%s" % meta.get("general.name", ""))
    print("base_model=%s" % meta.get("general.base_model.0.repo_url", ""))
    print("layers=%s" % layers)
    print("expert_types=%s" % ",".join(expert_types))
    reason = ""
    if arch not in SUPPORTED_ARCHS:
        reason = "architecture %s is not one Stowaway installs from a GGUF (qwen35moe, inkling2_loop, gemma4, qwen4exp)" % arch
    elif not expert_types:
        reason = "no routed-expert tensors"
    elif not set(expert_types) <= EXPERT_TYPES:
        reason = ("experts in %s, which the GGUF route does not read (TQ and "
                  "MXFP4 types are not supported)" % ",".join(sorted(set(expert_types) - EXPERT_TYPES)))
    print("supported=%s" % ("no" if reason else "yes"))
    if reason:
        print("reason=%s" % reason)
    return 1 if reason else 0


if __name__ == "__main__":
    sys.exit(main())
