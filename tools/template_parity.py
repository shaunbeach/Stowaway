#!/usr/bin/env python3
"""Does Stowaway render a chat exactly as transformers does?

Renders every prompt of `tools/testdata/parity/prompts.json` (or `--prompts`)
through the install's chat template twice -- by Stowaway
(`TinyTitanBench parity-tokens`, thinking off) and by Python's jinja2 with
transformers' settings (`trim_blocks`, `lstrip_blocks`, its `{% generation %}`
tag) -- and compares the text, decoding Stowaway's tokens back. A mismatch is a
prompt the model sees differently from how it was trained and how llama.cpp
renders it: this is how the swift-jinja comment bug (a newline after Gemma 4's
<bos>) was found.

  tools/template_parity.py --install <dir> [--effort minimal]

Needs jinja2 (Anaconda's python3 has it). Exit status 1 on any mismatch.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Generation(Extension):
    """transformers' `{% generation %}` marks assistant text; it renders its body."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


def byte_decoder():
    """GPT-2 byte-level BPE: the printable character each byte is stored as."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def compare(model, tokens_path, prompts_path, effort):
    folder = os.path.join(model, "tokenizer")
    tj = json.load(open(os.path.join(folder, "tokenizer.json")))
    vocab = tj["model"]["vocab"]
    names = {i: t for t, i in vocab.items()} if isinstance(vocab, dict) else {i: t[0] for i, t in enumerate(vocab)}
    special = set()
    for added in tj.get("added_tokens", []):
        names[added["id"]] = added["content"]
        special.add(added["content"])
    config = json.load(open(os.path.join(folder, "tokenizer_config.json")))
    bos = config.get("bos_token")
    bos = bos.get("content") if isinstance(bos, dict) else bos
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(folder), trim_blocks=True, lstrip_blocks=True,
                             extensions=[Generation])
    template = env.get_template("chat_template.jinja")
    extra = {"reasoning_effort": effort} if effort else {}
    decoder = byte_decoder()
    tokens = {t["id"]: t["tokens"] for t in json.load(open(tokens_path))}
    bad = 0
    for prompt in json.load(open(prompts_path)):
        reference = template.render(messages=prompt["messages"], add_generation_prompt=True,
                                    enable_thinking=False, bos_token=bos or "", **extra)
        pieces = [names[t] for t in tokens[prompt["id"]]]
        if any("Ġ" in p or "Ċ" in p for p in pieces):
            ours = "".join(p if p in special else bytes(decoder.get(c, 0) for c in p).decode("utf-8", "replace")
                           for p in pieces)
        else:
            ours = "".join(pieces).replace("▁", " ")
        if ours != reference:
            bad += 1
            i = next((k for k in range(min(len(ours), len(reference))) if ours[k] != reference[k]),
                     min(len(ours), len(reference)))
            print(f"DIFF {prompt['id']} at {i}: stowaway {ours[max(0, i - 30):i + 30]!r}")
            print(f"     {' ' * len(prompt['id'])}      transformers {reference[max(0, i - 30):i + 30]!r}")
    print(f"matching transformers: {len(tokens) - bad} of {len(tokens)}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", required=True)
    ap.add_argument("--prompts", default=os.path.join(ROOT, "tools/testdata/parity/prompts.json"))
    ap.add_argument("--bench", default=os.path.join(ROOT, ".build/release/TinyTitanBench"))
    ap.add_argument("--effort", help="reasoning_effort to render with (Inkling 2: minimal, which is what Stowaway renders for thinking off)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tokens_path = os.path.join(tmp, "tokens.json")
        subprocess.run([args.bench, "parity-tokens", args.install, args.prompts, tokens_path], check=True,
                       stdout=subprocess.DEVNULL)
        return compare(args.install, tokens_path, args.prompts, args.effort)


if __name__ == "__main__":
    sys.exit(main())
