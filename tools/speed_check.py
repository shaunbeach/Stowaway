#!/usr/bin/env python3
"""Helpers for tools/speed-check.sh (standard library only).

  speed_check.py request <port> <model> <prompt file>
      One streaming request, greedy, 256 tokens. Prints
      "prompt_tokens completion_tokens ttft_s sha12"; the time to first token
      and the hash cover reasoning (`reasoning_content`) as well as the answer,
      since a thinking model's 256 tokens can be all reasoning.
  speed_check.py metrics <port>
      The server's footprint in MiB from /metrics, or nothing.
  speed_check.py summarize <results.tsv>
      Median per arm and request, and each arm against the first.
"""
import hashlib, json, statistics, sys, time, urllib.request


def request(port, model, prompt_file):
    body = {"model": model, "temperature": 0, "seed": 7, "max_tokens": 256, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": open(prompt_file).read()}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = ""; reasoning = ""; usage = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                delta = c.get("delta") or {}
                piece, thought = delta.get("content") or "", delta.get("reasoning_content") or ""
                if piece or thought:
                    first = first or time.time()
                    text += piece
                    reasoning += thought
    ttft = (first or time.time()) - t0
    digest = hashlib.sha256((reasoning + "\x00" + text).encode()).hexdigest()[:12]
    print(usage.get("prompt_tokens", "?"), usage.get("completion_tokens", "?"), f"{ttft:.3f}", digest)


def metrics(port):
    def find(d):
        if isinstance(d, dict):
            if "footprint_mib" in d:
                return d["footprint_mib"]
            for v in d.values():
                r = find(v)
                if r is not None:
                    return r
        return None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=1) as r:
            v = find(json.load(r))
        if v is not None:
            print(f"{float(v):.0f}")
    except Exception:
        pass


def summarize(path):
    rows = [l.rstrip("\n").split("\t") for l in open(path) if l.strip() and not l.startswith("#")]
    head, rows = rows[0], rows[1:]
    col = {k: i for i, k in enumerate(head)}
    arms, reqs = [], []
    for r in rows:
        if r[col["arm"]] not in arms: arms.append(r[col["arm"]])
        if r[col["request"]] not in reqs: reqs.append(r[col["request"]])

    def med(arm, req, key):
        vals = [float(r[col[key]]) for r in rows
                if r[col["arm"]] == arm and r[col["request"]] == req and r[col[key]] not in ("", "?")]
        return statistics.median(vals) if vals else None

    def fmt(v, nd=2):
        return "-" if v is None else f"{v:.{nd}f}"
    print(f"{'arm':<14}{'request':<10}{'n':>3}{'decode tok/s':>14}{'vs ' + arms[0]:>12}"
          f"{'prefill s':>11}{'hit rate':>10}{'read MiB':>10}{'peak MiB':>10}  hashes")
    for arm in arms:
        for req in reqs:
            sel = [r for r in rows if r[col["arm"]] == arm and r[col["request"]] == req]
            tok, base = med(arm, req, "decode_tok_s"), med(arms[0], req, "decode_tok_s")
            delta = "" if arm == arms[0] or tok is None or not base else f"{100 * (tok / base - 1):+.1f}%"
            hashes = ",".join(sorted({r[col["sha"]] for r in sel}))
            print(f"{arm:<14}{req:<10}{len(sel):>3}{fmt(tok):>14}{delta:>12}"
                  f"{fmt(med(arm, req, 'prefill_s'), 3):>11}{fmt(med(arm, req, 'hit_rate'), 4):>10}"
                  f"{fmt(med(arm, req, 'read_mib'), 0):>10}{fmt(med(arm, req, 'peak_mib'), 0):>10}  {hashes}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "request": request(*sys.argv[2:5])
    elif cmd == "metrics": metrics(sys.argv[2])
    elif cmd == "summarize": summarize(sys.argv[2])
    else: sys.exit(f"unknown command {cmd}")
