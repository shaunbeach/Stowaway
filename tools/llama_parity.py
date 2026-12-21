#!/usr/bin/env python3
"""Token-by-token agreement between Stowaway and llama.cpp on the same GGUF.

The golden check compares Stowaway with an older Stowaway, so a mistake the
engine has always made never shows there. This compares it with llama.cpp:

  1. `TinyTitanBench parity-tokens` renders every prompt through the install's
     chat template (thinking off) and writes the token ids.
  2. llama-server (loopback, CPU) gets those ids verbatim and returns its greedy
     continuation with its top-10 log-probabilities at every step. Cached in
     `<out>/reference.json`, so later runs need no llama.cpp.
  3. `TinyTitanBench parity-score` teacher-forces the same prompt and
     continuation through Stowaway and records its top 10 and its
     log-probability for each of llama.cpp's top-10 ids.
  4. This script reports how often the two pick the same top token, the KL
     divergence over llama.cpp's top 10 (both renormalized over those ids), and
     the worst positions.

Usage (the install must be an import of the same GGUF, e.g. via add_gguf.sh):

  tools/llama_parity.py --install <stowaway-install> --gguf <file.gguf> --out <dir>
      [--n 32] [--port 8199] [--bench .build/release/TinyTitanBench]
      [--prompts tools/testdata/parity/prompts.json] [--threads 8]

Standard library only. One model process runs at a time: llama-server is
stopped before Stowaway loads.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def post(port, path, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready(port, proc, seconds=900):
    for _ in range(seconds):
        if proc.poll() is not None:
            raise SystemExit("llama-server exited before it was ready (see its log)")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1)
    raise SystemExit("llama-server did not become ready")


def top_entries(step):
    """llama-server's per-token alternatives, across its two response shapes."""
    rows = step.get("top_logprobs") or step.get("probs") or []
    out = []
    for r in rows:
        tid = r.get("id", r.get("tok"))
        lp = r.get("logprob")
        if lp is None and r.get("prob") is not None:
            lp = math.log(max(r["prob"], 1e-30))
        if tid is not None and lp is not None:
            out.append((int(tid), float(lp)))
    return out


def reference(args, tokens):
    path = os.path.join(args.out, "reference.json")
    if os.path.exists(path):
        print(f"reference: cached {path}")
        return json.load(open(path))
    log = open(os.path.join(args.out, "llama-server.log"), "w")
    proc = subprocess.Popen(["llama-server", "-m", args.gguf, "--host", "127.0.0.1", "--port", str(args.port),
                             "-c", "4096", "-np", "1", "-dev", "none", "-ngl", "0", "-t", str(args.threads)],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(args.port, proc)
        cases = []
        for item in tokens:
            started = time.time()
            r = post(args.port, "/completion", {
                "prompt": item["tokens"], "n_predict": args.n, "temperature": 0, "top_k": 1,
                "n_probs": 10, "post_sampling_probs": False, "return_tokens": True,
                "cache_prompt": False, "stream": False})
            evaluated = r.get("tokens_evaluated")
            if evaluated is not None and evaluated != len(item["tokens"]):
                print(f"  warning {item['id']}: llama-server evaluated {evaluated} prompt tokens, "
                      f"sent {len(item['tokens'])} (an added BOS?)")
            steps = r.get("completion_probabilities") or []
            continuation = r.get("tokens") or [s.get("id") for s in steps]
            tops = [top_entries(s) for s in steps]
            cases.append({"id": item["id"], "prompt": item["tokens"], "continuation": continuation,
                          "reference_top": [[t for t, _ in row] for row in tops],
                          "reference_top_logprobs": [[lp for _, lp in row] for row in tops],
                          "text": r.get("content", "")})
            print(f"  {item['id']}: {len(continuation)} tokens in {time.time() - started:.0f}s")
        json.dump(cases, open(path, "w"))
        return cases
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def compare(cases, scored):
    by_id = {s["id"]: s for s in scored}
    positions = agree = 0
    kls, worst = [], []
    for case in cases:
        s = by_id.get(case["id"])
        if not s:
            continue
        for i, target in enumerate(case["continuation"]):
            if i >= len(s["top"]):
                break
            positions += 1
            mine = int(s["top"][i][0][0])
            if mine == target:
                agree += 1
            ref_lp = case["reference_top_logprobs"][i] if i < len(case["reference_top_logprobs"]) else []
            my_lp = s["reference_logprobs"][i] if i < len(s["reference_logprobs"]) else []
            if ref_lp and len(ref_lp) == len(my_lp) and all(math.isfinite(x) for x in my_lp):
                p = [math.exp(x) for x in ref_lp]
                q = [math.exp(x) for x in my_lp]
                sp, sq = sum(p), sum(q)
                kl = sum((a / sp) * math.log((a / sp) / max(b / sq, 1e-30)) for a, b in zip(p, q) if a > 0)
                kls.append(kl)
                margin = ref_lp[0] - ref_lp[1] if len(ref_lp) > 1 else float("inf")
                worst.append((kl, case["id"], i, target, mine, margin))
    worst.sort(reverse=True)
    return positions, agree, kls, worst[:8]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bench", default=os.path.join(ROOT, ".build/release/TinyTitanBench"))
    ap.add_argument("--prompts", default=os.path.join(ROOT, "tools/testdata/parity/prompts.json"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tokens_path = os.path.join(args.out, "tokens.json")
    subprocess.run([args.bench, "parity-tokens", args.install, args.prompts, tokens_path], check=True)
    cases = reference(args, json.load(open(tokens_path)))
    scored_path = os.path.join(args.out, "scored.json")
    subprocess.run([args.bench, "parity-score", args.install, os.path.join(args.out, "reference.json"),
                    scored_path], check=True)
    positions, agree, kls, worst = compare(cases, json.load(open(scored_path)))
    if not positions:
        raise SystemExit("nothing scored")
    kls_sorted = sorted(kls)
    print(f"\npositions {positions} over {len(cases)} prompts")
    print(f"same top token  {100 * agree / positions:.2f}%")
    if kls:
        print(f"top-10 KL       mean {sum(kls) / len(kls):.5f}  median {kls_sorted[len(kls) // 2]:.5f}  "
              f"p99 {kls_sorted[min(len(kls) - 1, int(0.99 * len(kls)))]:.5f}")
    print("worst positions (KL, prompt, step, llama token, stowaway token, llama top-1 margin):")
    for kl, cid, i, target, mine, margin in worst:
        print(f"  {kl:.4f}  {cid}  step {i}  llama {target}  stowaway {mine}  margin {margin:.3f}")
    json.dump({"positions": positions, "same_top": agree / positions,
               "kl_mean": sum(kls) / len(kls) if kls else None}, open(os.path.join(args.out, "summary.json"), "w"))


if __name__ == "__main__":
    sys.exit(main())
