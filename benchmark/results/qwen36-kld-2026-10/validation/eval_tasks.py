#!/usr/bin/env python3
"""Test 4b/4c: GSM8K (first 200) and HumanEval (164) against the server on :8081.

Greedy (temperature 0), thinking off, one answer per problem. Every answer is
appended to <out>.jsonl as soon as it is scored, and a rerun skips what is
already there, so an interruption loses nothing.

    python3 eval_tasks.py --arm C1 --sets gsm8k,humaneval --out results-C1

HumanEval programs run in a fresh folder under --workdir, with `python -I -B`,
a 10 s limit, and macOS sandbox-exec denying network and any write outside
that folder.
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL = "qwen3.6-35b-a3b_4-Bit"
PY = "/opt/anaconda3/bin/python3.13"


def chat(prompt, max_tokens):
    body = {"model": MODEL, "temperature": 0, "seed": 7, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    c = d["choices"][0]
    return c["message"].get("content") or "", c.get("finish_reason"), d.get("usage", {}), time.time() - t0


# --- GSM8K ----------------------------------------------------------------------

GSM_PROMPT = ("{q}\n\nSolve this step by step. On the last line, write the final answer "
              "as '#### <number>' with no units.")


def gsm_number(text):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def gsm_items():
    df = pd.read_parquet(HERE / "datasets/gsm8k/main/test-00000-of-00001.parquet")
    for i, row in df.head(200).iterrows():
        ref = float(row["answer"].split("####")[-1].strip().replace(",", ""))
        yield f"gsm8k/{i}", GSM_PROMPT.format(q=row["question"]), ref


def gsm_score(item, text):
    got = gsm_number(text)
    return got is not None and abs(got - item[2]) < 1e-6, {"got": got, "ref": item[2]}


# --- HumanEval -------------------------------------------------------------------

HE_PROMPT = ("Complete the following Python function. Reply with the complete function "
             "(including the signature and any imports it needs) in a single ```python code block.\n\n"
             "```python\n{p}```")


def he_items():
    df = pd.read_parquet(HERE / "datasets/humaneval/openai_humaneval/test-00000-of-00001.parquet")
    for _, row in df.iterrows():
        yield row["task_id"], HE_PROMPT.format(p=row["prompt"]), row


def extract_code(text, row):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = max(blocks, key=len) if blocks else text
    if f"def {row['entry_point']}" not in code:
        code = row["prompt"] + code
    # Keep the prompt's imports available even if the model dropped them.
    header = "\n".join(l for l in row["prompt"].splitlines() if l.startswith(("import ", "from ")))
    return header + "\n" + code


def he_score(item, text, workdir, sandbox):
    row = item[2]
    program = extract_code(text, row) + "\n\n" + row["test"] + f"\n\ncheck({row['entry_point']})\n"
    d = Path(tempfile.mkdtemp(prefix="he-", dir=workdir))
    (d / "prog.py").write_text(program)
    try:
        r = subprocess.run(["sandbox-exec", "-f", str(Path(sandbox).resolve()), "-D", f"WORKDIR={d}",
                            PY, "-I", "-B", "prog.py"], cwd=d, capture_output=True, text=True, timeout=10)
        ok, err = r.returncode == 0, r.stderr[-300:]
    except subprocess.TimeoutExpired:
        ok, err = False, "timeout"
    shutil.rmtree(d, ignore_errors=True)
    return ok, {"err": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--sets", default="gsm8k,humaneval")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--sandbox", required=True)
    args = ap.parse_args()
    out = Path(args.out + ".jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()}
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for s in args.sets.split(","):
            items = gsm_items() if s == "gsm8k" else he_items()
            n = ok_n = 0
            for item in items:
                if item[0] in done:
                    continue
                text, finish, usage, secs = chat(item[1], 768 if s == "gsm8k" else 1024)
                if s == "gsm8k":
                    ok, extra = gsm_score(item, text)
                else:
                    ok, extra = he_score(item, text, args.workdir, args.sandbox)
                n += 1; ok_n += ok
                rec = {"arm": args.arm, "set": s, "id": item[0], "pass": bool(ok), "finish": finish,
                       "completion_tokens": usage.get("completion_tokens"), "seconds": round(secs, 2),
                       "response": text, **extra}
                f.write(json.dumps(rec, default=str) + "\n"); f.flush()
                print(f"{args.arm} {item[0]:22s} {'PASS' if ok else 'fail'}  {secs:6.1f}s  "
                      f"[{ok_n}/{n} this session]", flush=True)


if __name__ == "__main__":
    main()
