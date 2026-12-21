#!/usr/bin/env python3
"""Can Stowaway install this Hugging Face checkpoint as it stands?

    python3 tools/model_check.py https://huggingface.co/<org>/<name>
    python3 tools/model_check.py <org>/<name> [--revision <sha|branch>]
    python3 tools/model_check.py <org>/<name> --kv      # key=value, for tools/add_model.sh

Reads the model's API record, config.json, the safetensors index and the chat
template -- a few hundred KB, never a weight -- and answers with one verdict:

  ready        a Qwen3.5-MoE checkpoint at the exact 35B-A3B geometry the
               runtime serves (Qwen 3.6, Ornith, KAT-Coder, AgentWorld and their
               fine-tunes). tools/add_model.sh can convert and install it.
  blocked      the architecture is served, but something about this repo stops
               the install (gated, a tensor layout the converter does not know,
               no tokenizer). The reasons say what.
  unsupported  an architecture or geometry the runtime does not implement. A
               different Qwen3.5-MoE size is here: it needs the runtime to read
               the MoE architecture from the manifest instead of the 35B preset.

The expected geometry mirrors `crossCheckProductionQwen35MoE` in
sources/TinyTitanRepack/Core/Format/ArchInfo.swift, key for key. That check is
what the repacker enforces after a 70 GB download; this one exists so the answer
arrives before it. Standard library only, so it runs before the converter's
numpy stack is known to be present.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from shard_names import bad_shard_names

HF = "https://huggingface.co"

# The Qwen 3.6 base every `ready` checkpoint shares geometry with; its template
# is the reference the tool-call parser and reasoning markers were built for.
# Same pin as `MODELS["qwen36"]` in tools/prepare_agentworld.py.
REFERENCE_REPO = "Qwen/Qwen3.6-35B-A3B"
REFERENCE_REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"

# config.json -> text_config keys and the value the 35B-A3B contract demands.
EXPECTED_TEXT_CONFIG = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 248_320,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}
# Read with the repacker's defaults when absent (ArchInfo.loadQwen35MoE).
EXPECTED_DEFAULTED = {
    "hidden_act": ("silu", "silu"),
    "attn_output_gate": (False, True),
    "tie_word_embeddings": (False, False),
}
EXPECTED_ROPE_THETA = 10_000_000.0
EXPECTED_PARTIAL_ROTARY = 0.25
EXPECTED_LAYER_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                        for i in range(40)]

EXPECTED_GEMMA4_CONFIG = {
    "hidden_size": 2816,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 256,
    "vocab_size": 262_144,
    "moe_intermediate_size": 704,
    "intermediate_size": 2112,
    "num_experts": 128,
}

EXPECTED_QWEN4_EXP_CONFIG = {
    "hidden_size": 2560,
    "num_hidden_layers": 48,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 248_320,
    "moe_intermediate_size": 640,
    "shared_expert_intermediate_size": 640,
    "num_experts": (256, 512),
    "num_experts_per_tok": 10,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "hc_count": 4,
    "hc_lowrank": 320,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
}

# The only namespaces tools/prepare_agentworld.py converts or skips.
KNOWN_PREFIXES = ("model.language_model.", "model.visual.", "mtp.")

# Ids the shipped installs use; a custom install must not shadow one.
SHIPPED_IDS = {"qwen3.6-35b-a3b", "ornith-1.5-35b-a3b", "kat-coder-v2.5",
               "qwen-agentworld", "qwen3.8-flash-next", "groot-19b-a3b", "groot-65b-a6b"}


@dataclass
class Report:
    repo: str
    revision: str = ""
    verdict: str = "unsupported"
    reasons: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    model_type: str = ""
    download_bytes: int = 0
    model_id: str = ""
    template: str = "unknown"      # identical | differs | tokenizer_config | missing


# --- input -------------------------------------------------------------------


def parse_source(text: str) -> tuple[str, str]:
    """`<org>/<name>` and an optional revision, from a URL or a bare id.

    Accepts the forms a person copies out of a browser: the model page, a
    `/tree/<rev>` or `/blob/<rev>/<file>` link, `hf.co` and `www.` hosts.
    """
    text = text.strip()
    if "://" in text or text.startswith(("huggingface.co/", "hf.co/", "www.")):
        if "://" not in text:
            text = "https://" + text
        url = urllib.parse.urlparse(text)
        host = url.netloc.lower().removeprefix("www.")
        if host not in ("huggingface.co", "hf.co"):
            raise ValueError(f"not a Hugging Face URL: {text}")
        parts = [p for p in url.path.split("/") if p]
    else:
        parts = [p for p in text.split("/") if p]
    if parts and parts[0] in ("datasets", "spaces"):
        raise ValueError("that is a dataset or a Space, not a model")
    if len(parts) < 2:
        raise ValueError(f"expected <org>/<name>, got {text!r}")
    repo = f"{parts[0]}/{parts[1]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", repo):
        raise ValueError(f"not a model id: {repo!r}")
    revision = ""
    if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        revision = urllib.parse.unquote(parts[3])
    return repo, revision


def suggest_model_id(repo: str) -> str:
    """The install's model id: the repo's name, lowercased, safe as a path."""
    name = repo.split("/", 1)[1].lower()
    name = re.sub(r"[^a-z0-9.-]+", "-", name).strip("-.")
    for suffix in ("-4bit", "-8bit", "-bf16", "-fp16"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    if name in SHIPPED_IDS:
        name = f"{repo.split('/', 1)[0].lower()}-{name}"
    return name or "custom-model"


# --- classification ----------------------------------------------------------


def check_geometry(tc: dict) -> list:
    """Every field that differs from the 19B-A3B / 35B-A3B contract, as readable text."""
    diffs = []
    for key, want in EXPECTED_TEXT_CONFIG.items():
        if key == "num_experts":
            if tc.get(key) not in (128, 256):
                diffs.append(f"{key} is {tc.get(key)!r}, expected 128 or 256")
            continue
        if tc.get(key) != want:
            diffs.append(f"{key} is {tc.get(key)!r}, expected {want}")
    for key, (default, want) in EXPECTED_DEFAULTED.items():
        got = tc.get(key, default)
        if got != want:
            diffs.append(f"{key} is {got!r}, expected {want!r}")
    rope = tc.get("rope_parameters") or {}
    theta = rope.get("rope_theta", tc.get("rope_theta"))
    if theta is None or float(theta) != EXPECTED_ROPE_THETA:
        diffs.append(f"rope_theta is {theta!r}, expected {EXPECTED_ROPE_THETA:g}")
    prf = rope.get("partial_rotary_factor", tc.get("partial_rotary_factor"))
    if prf is None or float(prf) != EXPECTED_PARTIAL_ROTARY:
        diffs.append(f"partial_rotary_factor is {prf!r}, expected {EXPECTED_PARTIAL_ROTARY}")
    if tc.get("layer_types") != EXPECTED_LAYER_TYPES:
        diffs.append("layer_types is not 3x linear_attention then 1x full_attention over 40 layers")
    return diffs


def check_gemma4_geometry(tc: dict) -> list:
    """Every field that differs from the Gemma 4 26B-A4B contract."""
    diffs = []
    for key, want in EXPECTED_GEMMA4_CONFIG.items():
        if tc.get(key) != want:
            diffs.append(f"{key} is {tc.get(key)!r}, expected {want}")
    act = tc.get("hidden_activation", tc.get("hidden_act"))
    if act != "gelu_pytorch_tanh":
        diffs.append(f"hidden_activation is {act!r}, expected 'gelu_pytorch_tanh'")
    top_k = tc.get("top_k_experts", tc.get("num_experts_per_tok"))
    if top_k != 8:
        diffs.append(f"top_k_experts is {top_k!r}, expected 8")
    return diffs


def check_qwen4_exp_geometry(tc: dict) -> list:
    """Every field that differs from the supported Qwen4-Exp / Flash-Next contract."""
    diffs = []
    for key, want in EXPECTED_QWEN4_EXP_CONFIG.items():
        if key == "num_experts":
            if tc.get(key) not in (256, 512):
                diffs.append(f"{key} is {tc.get(key)!r}, expected 256 or 512")
            continue
        if tc.get(key) != want:
            diffs.append(f"{key} is {tc.get(key)!r}, expected {want}")
    rope = tc.get("rope_parameters") or {}
    theta = rope.get("rope_theta", tc.get("rope_theta"))
    if theta is None or float(theta) != EXPECTED_ROPE_THETA:
        diffs.append(f"rope_theta is {theta!r}, expected {EXPECTED_ROPE_THETA:g}")
    prf = rope.get("partial_rotary_factor", tc.get("partial_rotary_factor"))
    if prf is None or float(prf) != EXPECTED_PARTIAL_ROTARY:
        diffs.append(f"partial_rotary_factor is {prf!r}, expected {EXPECTED_PARTIAL_ROTARY}")
    expected_layers = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)]
    if tc.get("layer_types") != expected_layers:
        diffs.append("layer_types is not 3x linear_attention then 1x full_attention over 48 layers")
    return diffs


def classify(repo: str, api: dict, config: dict, index: dict | None,
             template: str | None, tokenizer_config: dict | None,
             reference_template: str | None) -> Report:
    """The verdict from already-fetched metadata. No I/O, so it is testable."""
    report = Report(repo=repo, revision=str(api.get("sha") or ""))
    report.model_id = suggest_model_id(repo)
    blockers = report.reasons

    model_type = str(config.get("model_type") or "")
    bad = bad_shard_names(index)
    if bad:
        report.model_type = model_type
        report.verdict = "blocked"
        blockers.append(f"the index names {len(bad)} shard(s) that are not plain .safetensors "
                        f"file names, e.g. {bad[0]}")
        return report
    archs = config.get("architectures") or []
    is_gemma4 = (
        model_type in ("gemma4", "gemma4_text")
        or (isinstance(archs, list) and "Gemma4ForConditionalGeneration" in archs)
    )

    if is_gemma4:
        report.model_type = "gemma4"
        tc = config.get("text_config") or config
        diffs = check_gemma4_geometry(tc)
        if diffs:
            report.verdict = "unsupported"
            blockers.append("Gemma 4, but not the 26B-A4B geometry the runtime serves:")
            blockers.extend("  " + d for d in diffs)
            return report

        if api.get("gated"):
            blockers.append(f"the repo is gated ({api.get('gated')}); the converter "
                            "downloads without a token")
        if api.get("private"):
            blockers.append("the repo is private")
        files = {s.get("rfilename"): s.get("size") or 0 for s in api.get("siblings") or []}
        for required in ("tokenizer.json", "tokenizer_config.json", "config.json"):
            if required not in files:
                blockers.append(f"no {required} in the repo")
        if index is None:
            blockers.append("no model.safetensors.index.json (single-file or non-safetensors "
                            "checkpoints are not converted)")
        else:
            wm = index.get("weight_map") or {}
            if not any("experts" in k for k in wm):
                blockers.append("no routed expert tensors in model index")
            shards = set(wm.values())
            report.download_bytes = sum(files.get(s, 0) for s in shards)

        if template is not None:
            report.template = "differs"
            report.notes.append("uses Gemma 4 chat template")
        elif tokenizer_config and isinstance(tokenizer_config.get("chat_template"), str):
            report.template = "tokenizer_config"
            report.notes.append("chat template lives in tokenizer_config.json")
        else:
            report.template = "missing"
            blockers.append("no chat template in repo")

        report.verdict = "blocked" if blockers else "ready"
        return report

    if model_type == "qwen4_exp":
        report.model_type = "qwen4_exp"
        tc = config.get("text_config") or config
        diffs = check_qwen4_exp_geometry(tc)
        if diffs:
            report.verdict = "unsupported"
            blockers.append("Qwen4-Exp / Flash-Next, but not the 65B or 125B geometry the runtime serves:")
            blockers.extend("  " + d for d in diffs)
            return report

        if api.get("gated"):
            blockers.append(f"the repo is gated ({api.get('gated')}); the converter "
                            "downloads without a token")
        if api.get("private"):
            blockers.append("the repo is private")
        files = {s.get("rfilename"): s.get("size") or 0 for s in api.get("siblings") or []}
        for required in ("tokenizer.json", "tokenizer_config.json", "config.json"):
            if required not in files:
                blockers.append(f"no {required} in the repo")
        if index is None:
            blockers.append("no model.safetensors.index.json (single-file or non-safetensors "
                            "checkpoints are not converted)")
        else:
            wm = index.get("weight_map") or {}
            outside = sorted(k for k in wm if k != "lm_head.weight"
                             and not k.startswith(KNOWN_PREFIXES))
            if outside:
                blockers.append(f"{len(outside)} tensors outside the namespaces the converter "
                                f"knows, e.g. {outside[0]}")
            if "lm_head.weight" not in wm and not any(k.endswith("lm_head.weight") for k in wm):
                blockers.append("no lm_head.weight")
            if not any(k.startswith("model.language_model.") for k in wm):
                blockers.append("no model.language_model.* tensors")
            shards = {s for k, s in wm.items()
                      if not k.startswith(("model.visual.", "mtp."))}
            report.download_bytes = sum(files.get(s, 0) for s in shards)
            if any(k.startswith("mtp.") for k in wm):
                report.notes.append("carries an MTP draft head; it is not converted "
                                    "(the base model runs without it)")

        if template is not None:
            report.template = "differs"
            report.notes.append("uses custom chat template")
        elif tokenizer_config and isinstance(tokenizer_config.get("chat_template"), str):
            report.template = "tokenizer_config"
            report.notes.append("chat template lives in tokenizer_config.json")
        else:
            report.template = "missing"
            blockers.append("no chat template in repo")

        report.verdict = "blocked" if blockers else "ready"
        return report

    report.model_type = model_type
    if model_type != "qwen3_5_moe":
        report.verdict = "unsupported"
        hint = {
            "qwen3_5_moe_text": "a text-only Qwen3.5-MoE export; the converter reads "
                                "the multimodal wrapper's layout (model.language_model.*)",
            "qwen3_5": "a dense Qwen 3.5; only Qwen's own 2B/4B/9B are wired "
                       "(tools/prepare_qwen35.py), not fine-tunes",
            "qwen3_5_text": "a dense Qwen 3.5 text export; not wired for fine-tunes",
            "qwen4_exp": "Qwen3.8-Flash-Next; install it with tools/install_models.sh qwen38flash",
            "qwen4_moe": "Qwen4 35B-A3B installs from a GGUF, not from this checkpoint: "
                         "paste a Qwen4 GGUF repository such as unsloth/Qwen4-35B-A3B-GGUF",
        }.get(model_type, "an architecture this runtime does not implement")
        blockers.append(f"model_type {model_type or '(none)'}: {hint}")
        return report

    tc = config.get("text_config") or config
    diffs = check_geometry(tc)
    if diffs:
        report.verdict = "unsupported"
        blockers.append("Qwen3.5-MoE, but not the 35B-A3B geometry the runtime serves "
                        "(a different size needs the runtime to read the MoE "
                        "architecture from the manifest):")
        blockers.extend("  " + d for d in diffs)
        return report

    # The architecture is served. From here on a problem is this repo's, not
    # the runtime's, so the verdict is `blocked` rather than `unsupported`.
    if api.get("gated"):
        blockers.append(f"the repo is gated ({api.get('gated')}); the converter "
                        "downloads without a token")
    if api.get("private"):
        blockers.append("the repo is private")
    files = {s.get("rfilename"): s.get("size") or 0 for s in api.get("siblings") or []}
    for required in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        if required not in files:
            blockers.append(f"no {required} in the repo")
    if index is None:
        blockers.append("no model.safetensors.index.json (single-file or non-safetensors "
                        "checkpoints are not converted)")
    else:
        wm = index.get("weight_map") or {}
        outside = sorted(k for k in wm if k != "lm_head.weight"
                         and not k.startswith(KNOWN_PREFIXES))
        if outside:
            blockers.append(f"{len(outside)} tensors outside the namespaces the converter "
                            f"knows, e.g. {outside[0]}")
        if "lm_head.weight" not in wm:
            blockers.append("no lm_head.weight (the 35B-A3B contract has an untied head)")
        if not any(k.startswith("model.language_model.") for k in wm):
            blockers.append("no model.language_model.* tensors")
        shards = {s for k, s in wm.items()
                  if not k.startswith(("model.visual.", "mtp."))}
        report.download_bytes = sum(files.get(s, 0) for s in shards)
        if any(k.startswith("mtp.") for k in wm):
            report.notes.append("carries an MTP draft head; it is not converted "
                                "(the base model runs without it)")

    if template is not None:
        if reference_template is not None and template == reference_template:
            report.template = "identical"
            report.notes.append("chat template is byte-identical to Qwen 3.6's")
        else:
            report.template = "differs"
            report.notes.append("chat template differs from Qwen 3.6's: tool calls and "
                                "reasoning may not parse the same way -- test them")
    elif tokenizer_config and isinstance(tokenizer_config.get("chat_template"), str):
        report.template = "tokenizer_config"
        report.notes.append("chat template lives in tokenizer_config.json; the converter "
                            "writes it out as chat_template.jinja")
    else:
        report.template = "missing"
        blockers.append("no chat template (chat_template.jinja or tokenizer_config.json); "
                        "the runtime renders every prompt with the model's own template")

    report.verdict = "blocked" if blockers else "ready"
    return report


# --- network -----------------------------------------------------------------


class AccessError(RuntimeError):
    """HTTP 401/403: the repo is gated, private or does not exist. Kept apart
    from other network failures because the fix is different (a token or a
    licence click, not a retry)."""


def _get(url: str, *, want_json: bool, missing_ok: bool = False):
    request = urllib.request.Request(url, headers={"User-Agent": "tinytitan-model-check"})
    token = os.environ.get("HF_TOKEN")
    if token:
        # Not sent on to the host a download redirects to.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        if missing_ok and exc.code == 404:
            return None
        if exc.code in (401, 403):
            raise AccessError(f"{url}: HTTP {exc.code} (gated, private or does not exist)")
        raise RuntimeError(f"{url}: HTTP {exc.code}")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{url}: {exc.reason}")
    return json.loads(body) if want_json else body.decode("utf-8", "replace")


def check(repo: str, revision: str = "") -> Report:
    api_url = f"{HF}/api/models/{repo}"
    if revision:
        api_url += f"/revision/{urllib.parse.quote(revision, safe='')}"
    api = _get(api_url + "?blobs=true", want_json=True)
    sha = str(api.get("sha") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"the Hub returned no commit sha for {repo}")
    base = f"{HF}/{repo}/resolve/{sha}"
    files = {s.get("rfilename") for s in api.get("siblings") or []}
    config = _get(f"{base}/config.json", want_json=True)
    index = None
    if "model.safetensors.index.json" in files:
        index = _get(f"{base}/model.safetensors.index.json", want_json=True)
    template = None
    if "chat_template.jinja" in files:
        template = _get(f"{base}/chat_template.jinja", want_json=False)
    tokenizer_config = None
    if template is None and "tokenizer_config.json" in files:
        tokenizer_config = _get(f"{base}/tokenizer_config.json", want_json=True,
                                missing_ok=True)
    reference = None
    if template is not None:
        reference = _get(f"{HF}/{REFERENCE_REPO}/resolve/{REFERENCE_REVISION}/"
                         "chat_template.jinja", want_json=False, missing_ok=True)
    return classify(repo, api, config, index, template, tokenizer_config, reference)


# --- output ------------------------------------------------------------------


def print_human(report: Report) -> None:
    label = {"ready": "READY -- Stowaway can install this model",
             "blocked": "BLOCKED -- supported architecture, but this repo cannot be installed",
             "unsupported": "UNSUPPORTED -- the runtime does not implement this model"}
    print(f"{report.repo} @ {report.revision[:12] or '?'}")
    print(f"  model_type: {report.model_type or '(none)'}")
    print(f"  verdict:    {label[report.verdict]}")
    for reason in report.reasons:
        print(f"    - {reason}" if not reason.startswith("  ") else f"    {reason}")
    for note in report.notes:
        print(f"  note: {note}")
    if report.download_bytes:
        print(f"  download:   ~{report.download_bytes / 1e9:.0f} GB (fetched a shard at a time)")


def print_kv(report: Report) -> None:
    # One `key=value` per line with no shell syntax, for a `read` loop. Values
    # are either computed here or sanitized, never passed through raw.
    def clean(value: str) -> str:
        return re.sub(r"[\r\n=]", " ", str(value))
    print(f"verdict={report.verdict}")
    print(f"repo={report.repo}")
    print(f"revision={report.revision}")
    print(f"model_type={clean(report.model_type)}")
    print(f"model_id={report.model_id}")
    print(f"download_gb={round(report.download_bytes / 1e9)}")
    print(f"template={report.template}")
    for reason in report.reasons:
        print(f"reason={clean(reason)}")
    for note in report.notes:
        print(f"note={clean(note)}")


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="a Hugging Face model URL or <org>/<name>")
    ap.add_argument("--revision", default="", help="branch, tag or commit (default: main)")
    ap.add_argument("--kv", action="store_true", help="key=value output for scripts")
    args = ap.parse_args(argv)
    try:
        repo, url_revision = parse_source(args.source)
        report = check(repo, args.revision or url_revision)
    except (ValueError, RuntimeError, OSError) as exc:
        if args.kv:
            # input: the URL is not a model id; access: 401/403; network:
            # anything else that stopped the metadata arriving (a timeout, a
            # reply that was not JSON).
            if isinstance(exc, AccessError):
                kind = "access"
            elif isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError):
                kind = "input"
            else:
                kind = "network"
            print("verdict=error")
            print(f"error_kind={kind}")
            print("reason=" + re.sub(r"[\r\n=]", " ", str(exc)))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    (print_kv if args.kv else print_human)(report)
    return 0 if report.verdict == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
