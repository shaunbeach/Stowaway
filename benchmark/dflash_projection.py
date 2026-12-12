#!/usr/bin/env python3
"""DFlash go/no-go projection (docs/plan-dflash.md, "Cost model for the go/no-go").

Takes acceptance from shadow-mode logs (TINYTITAN_DFLASH_SHADOW_LOG, one JSON
line per scored draft), the expert-union replay from `route_union.py`
(`union-*.json`), and today's measured decode time per token, and prices a
verify pass of N = k + 1 rows:

    t_pass = t_draft + resident * f(N) + routed * U(N) + idle + fixed
             + io_pass(N) + snap * (N - 1)

* `fixed` is the rest of today's token time: baseline - (resident + routed +
  idle + io_1), with io_1 today's SSD time per token.
* `U(N)` is the replay's distinct experts per layer per pass over 8 (top-8).
* `io_pass` is loads x expert bytes / SSD bandwidth. Two bounds: optimistic,
  the replay's loads per emitted token at N (as if every draft were accepted)
  times tokens per pass; pessimistic, the whole union of N rows loaded each
  pass for the tokens it emits.
* tokens per pass: mean of 1 + min(accepted, k) over the scored drafts.

Each k gets a range: high end f(N) = 1.0 with optimistic I/O, low end
f(N) = 1.65 (the prefill path's measured cost for a few rows) with
pessimistic I/O. Gain = tokens_per_pass * baseline / t_pass - 1.
"""

import argparse
import json
import statistics
import sys


def load_shadow(paths):
    accepted, gpu, walk, conf = [], [], [], []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                accepted.append(d["accepted"])
                gpu.append(d["gpu_ms"])
                walk.append(d.get("walk_ms", 0.0))
                conf.append((d["confidence"], d["drafts"], d["truth"]))
    return accepted, gpu, walk, conf


def tokens_per_pass(accepted, k):
    return sum(1 + min(a, k) for a in accepted) / len(accepted)


def confidence_cut(conf, threshold, k_max):
    """Tokens a pass and rows verified a pass when the block is cut at the
    first slot whose confidence falls below `threshold` (at least one row,
    at most k_max)."""
    tokens = rows = 0
    for confidence, drafts, truth in conf:
        k = 0
        while k < k_max and (k == 0 or confidence[k] >= threshold):
            k += 1
        acc = 0
        while acc < k and drafts[acc] == truth[acc]:
            acc += 1
        tokens += 1 + acc
        rows += k + 1
    n = len(conf)
    return tokens / n, rows / n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shadow", nargs="+", required=True, help="shadow JSON-lines logs")
    p.add_argument("--union", required=True, help="route_union.py JSON (one slot count)")
    p.add_argument("--slots", type=int, default=88)
    p.add_argument("--baseline-ms", type=float, required=True, help="today's decode ms/token for this arm")
    p.add_argument("--io1-loads", type=float, help="today's SSD loads per token (default: the replay's N=1)")
    p.add_argument("--draft-ms", type=float, help="draft pass ms (default: the logs' median GPU + walk)")
    p.add_argument("--resident-ms", type=float, default=40.0)
    p.add_argument("--routed-ms", type=float, default=8.0)
    p.add_argument("--idle-ms", type=float, default=10.0)
    p.add_argument("--snap-ms", type=float, default=0.5, help="GDN snapshot per extra row")
    p.add_argument("--expert-mb", type=float, default=2.310144)
    p.add_argument("--ssd-gbs", type=float, default=2.26)
    p.add_argument("--f-low", type=float, default=1.65)
    p.add_argument("--ks", default="1,2,3,4,5,7")
    p.add_argument("--json", help="write the table here")
    args = p.parse_args(argv)

    accepted, gpu, walk, conf = load_shadow(args.shadow)
    if not accepted:
        sys.exit("no scored drafts")
    union = json.load(open(args.union))["replay"]
    draft = args.draft_ms if args.draft_ms is not None else statistics.median(gpu) + statistics.median(walk)
    ms_per_load = args.expert_mb / args.ssd_gbs
    io1_loads = args.io1_loads if args.io1_loads is not None else union[f"{args.slots}/1"]["misses_per_token"]
    io1 = io1_loads * ms_per_load
    scale = io1_loads / union[f"{args.slots}/1"]["misses_per_token"]
    fixed = args.baseline_ms - (args.resident_ms + args.routed_ms + args.idle_ms + io1)
    print(f"{len(accepted)} drafts; baseline {args.baseline_ms:.1f} ms/token "
          f"({1000 / args.baseline_ms:.2f} tok/s); io_1 {io1_loads:.1f} loads = {io1:.1f} ms; "
          f"fixed {fixed:.1f} ms; draft {draft:.2f} ms")
    rows = []
    for k in [int(x) for x in args.ks.split(",")]:
        n = k + 1
        key = f"{args.slots}/{n}"
        if key not in union:
            continue
        r = union[key]
        tpp = tokens_per_pass(accepted, k)
        u = r["union_per_layer_pass"] / 8.0
        io_opt = r["misses_per_token"] * scale * tpp * ms_per_load
        io_pes = r["misses_per_pass"] * scale * ms_per_load
        common = draft + args.routed_ms * u + args.idle_ms + fixed + args.snap_ms * (n - 1)
        hi = tpp * args.baseline_ms / (common + args.resident_ms * 1.0 + io_opt) - 1
        lo = tpp * args.baseline_ms / (common + args.resident_ms * args.f_low + io_pes) - 1
        rows.append({"k": k, "tokens_per_pass": tpp, "U": u, "gain_low": lo, "gain_high": hi,
                     "tok_s_low": (1 + lo) * 1000 / args.baseline_ms,
                     "tok_s_high": (1 + hi) * 1000 / args.baseline_ms})
        print(f"  k={k}: {tpp:.2f} tokens a pass, U={u:.2f}: {lo:+.0%} to {hi:+.0%} "
              f"({rows[-1]['tok_s_low']:.1f}-{rows[-1]['tok_s_high']:.1f} tok/s)")
    cuts = []
    for threshold in (0.3, 0.5, 0.7, 0.9):
        tpp, verified = confidence_cut(conf, threshold, 7)
        cuts.append({"threshold": threshold, "tokens_per_pass": tpp, "rows_per_pass": verified})
        print(f"  confidence cut {threshold}: {tpp:.2f} tokens a pass verifying {verified:.2f} rows")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"drafts": len(accepted), "baseline_ms": args.baseline_ms, "draft_ms": draft,
                       "fixed_ms": fixed, "io1_loads": io1_loads, "rows": rows, "cuts": cuts}, f, indent=1)


if __name__ == "__main__":
    main()
