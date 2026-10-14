#!/usr/bin/env python3
"""One timed streaming request. Prints: prompt_tok completion ttft_s decode_s decode_tok_s total_s sha"""
import hashlib, json, sys, time, urllib.request
prompt_file, temp = sys.argv[1], float(sys.argv[2])
body = {"model": "qwen3.6-35b-a3b_4-Bit", "temperature": temp, "seed": 7, "max_tokens": 256, "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": open(prompt_file).read()}]}
req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time(); first = last = None; text = ""; pieces = 0; usage = {}
with urllib.request.urlopen(req, timeout=1800) as resp:
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        for c in d.get("choices", []):
            delta = (c.get("delta") or {}).get("content") or ""
            if delta:
                now = time.time()
                if first is None:
                    first = now
                last = now; pieces += 1; text += delta
end = time.time()
comp = usage.get("completion_tokens", pieces)
ttft = (first or end) - t0
dec = (last or end) - (first or end)
rate = (comp - 1) / dec if dec > 0 else 0.0
print(usage.get("prompt_tokens", "?"), comp, f"{ttft:.3f}", f"{dec:.3f}", f"{rate:.3f}", f"{end - t0:.3f}",
      hashlib.sha256(text.encode()).hexdigest()[:12])
