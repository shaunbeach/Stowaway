#!/usr/bin/env python3
"""How long a model thinks, from server logs: the `thinking_tokens=` and
`budget_hit=` fields of each request's `Stowaway generation` line.

    python3 tools/thinking_report.py ~/.tinytitan/server.log [more logs...]
    stowaway 2>&1 | tee -a ~/.tinytitan/server.log      # one way to keep a log

Prints how many requests thought at all, the spread of their thinking lengths
(median, 75th, 90th, 95th, 99th percentile, maximum), roughly how long that
is at the log's own decode speed, and how often a budget cut a thought short.
A cap a little above the 90th percentile of requests that went well leaves the
usual work alone and catches the runaways. Standard library only.
"""
import re
import statistics
import sys

LINE = re.compile(r"(?:Stowaway|TinyTitan) generation .*?decode_tok_s=([0-9.]+)"
                  r".*?thinking_tokens=(\d+).*?budget_hit=(\d)")


def percentile(sorted_values, q):
    if not sorted_values:
        return 0
    index = min(len(sorted_values) - 1, int(round(q * (len(sorted_values) - 1))))
    return sorted_values[index]


def main(paths):
    rows = []
    for path in paths:
        try:
            with open(path, errors="replace") as handle:
                for line in handle:
                    m = LINE.search(line)
                    if m:
                        rows.append((float(m.group(1)), int(m.group(2)), m.group(3) == "1"))
        except OSError as error:
            print("cannot read %s: %s" % (path, error), file=sys.stderr)
            return 2
    if not rows:
        print("no generation lines with thinking_tokens= found (logs from before the reasoning budget have none)")
        return 1
    thinking = sorted(t for _, t, _ in rows if t > 0)
    rates = [r for r, _, _ in rows if r > 0]
    rate = statistics.median(rates) if rates else 0
    hits = sum(1 for _, _, hit in rows if hit)
    print("requests: %d, of which %d thought (%d cut short by a budget)" % (len(rows), len(thinking), hits))
    if not thinking:
        return 0
    print("thinking tokens per request that thought (minutes at %.1f tok/s):" % rate)
    for label, q in [("median", 0.5), ("75%", 0.75), ("90%", 0.9), ("95%", 0.95), ("99%", 0.99), ("max", 1.0)]:
        value = percentile(thinking, q)
        minutes = value / rate / 60 if rate else 0
        print("  %-6s %7d   (%.1f min)" % (label, value, minutes))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        sys.exit(0 if len(sys.argv) >= 2 else 2)
    sys.exit(main(sys.argv[1:]))
