#!/usr/bin/env python3
"""What a DFlash verify pass costs in experts: the union table (plan phase 1).

A verify pass runs N rows through the target at once. On a sparse MoE its
routed cost tracks the *union* of the experts those rows route to, and every
expert in the union that is not cached is an SSD read. This prices that from
one real routing trace, without a model:

1. **Distinct experts per layer** for windows of N consecutive decode tokens
   (N = 1..5 by default), as a mean and percentiles, and as `U(N)` = mean /
   top-k, the multiplier the plan's cost model uses (`U(2)` was 1.585 on
   Qwen3.6).
2. **Cache replay at 80, 88 and 96 slots**: the slot cache's own policy
   replayed over the trace, once decoding token by token (today) and once
   in verify passes of N rows that plan their union together. Reported as
   misses per pass, misses per emitted token, the union's hit rate, and the
   ratio to sequential decode.

The trace: `TINYTITAN_ROUTE_TRACE=<file>` makes the runtime append one line
per layer and token, `position layer e0 e1 ... e7`, for prefill rows and
decode tokens alike, recorded before HotRod stand-ins
(`RealForwardRunner.recordRouteTrace`). Several requests may share one file.

The trace holds routing only, not residency, so the cache is simulated with
the runtime's policy (`PreadExpertStreamer.planExpertsCached` /
`shouldEvictSlot`): per layer, LFU on per-expert use counts that every plan
increments, ties broken least-recently-used, empty slots evicted first, and
the counts zeroed at the prefill-to-decode switch
(`resetExpertUseCountsAfterPrefill`). Prefill is replayed one plan per chunk
and layer, which approximates the prefill path's own staging; with
`--skip-decode N` the first N decode tokens of each request warm the cache
without being counted.

Verify passes are modeled with the actual next tokens' routing for every row.
A rejected row in a real pass would route a draft token instead, so
`--emit` (tokens emitted per pass; default N, every draft accepted) prices
the rows that are verified and thrown away only approximately.

`TINYTITAN_PREFETCH_TRACE=<file>` (JSONL) records the cache's real residency
before each decode plan. Given one from the same run (`--prefetch-trace`),
the replay's sequential misses are checked against the real ones. That trace
records experts *after* HotRod stand-ins, so compare runs with HotRod off.

No model, no built binary, no GPU:

    python3 benchmark/dflash/route_union.py <route-trace> [--slots 80,88,96]
        [--windows 1-5] [--emit 3.07] [--manifest <install>/manifest.json]
        [--prefetch-trace <file>] [--json <out.json>]

Tests: `cd benchmark/dflash && python3 -m unittest test_route_union -v`.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
from dataclasses import dataclass, field

TOP_K_DEFAULT = 8
NUM_EXPERTS_DEFAULT = 256


# --------------------------------------------------------------------------
# Parsing


@dataclass
class Request:
    """One request's routing: prefill chunks, then decode tokens, in order.

    `prefill` holds `(layer, [experts of each row])` per chunk and layer, in
    trace order. `decode` holds one `{layer: experts}` per decode token, in
    order, and `decode_positions` their positions.
    """
    prefill: list[tuple[int, list[list[int]]]] = field(default_factory=list)
    decode: list[dict[int, list[int]]] = field(default_factory=list)
    decode_positions: list[int] = field(default_factory=list)


def parse_lines(lines) -> list[tuple[int, int, list[int]]]:
    """`position layer e0 ...` lines into tuples; blank lines are skipped."""
    records = []
    for number, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 3:
            raise ValueError(f"line {number}: expected 'position layer experts...', got {line!r}")
        try:
            values = [int(p) for p in parts]
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
        records.append((values[0], values[1], values[2:]))
    return records


def split_requests(records) -> list[Request]:
    """Groups trace records into requests of prefill chunks and decode tokens.

    A prefill chunk writes, for each layer in turn, one line per row with
    consecutive positions and the same layer. A decode token writes one line
    per layer with the same position. So a run of two or more lines sharing
    a layer is a prefill chunk; anything else is a decode token. (A one-row
    chunk is indistinguishable from a decode token and is counted as one.)

    A new request starts when a prefill chunk follows decode tokens, or when
    a decode token's position does not advance past the previous one's.
    """
    requests: list[Request] = []
    current = Request()
    i = 0
    n = len(records)
    while i < n:
        position, layer, experts = records[i]
        # A prefill run: same layer, positions advancing by one.
        j = i + 1
        while (j < n and records[j][1] == layer
               and records[j][0] == records[j - 1][0] + 1):
            j += 1
        if j - i >= 2:
            if current.decode:
                requests.append(current)
                current = Request()
            current.prefill.append((layer, [records[k][2] for k in range(i, j)]))
            i = j
            continue
        # A decode token: consecutive lines with this position.
        j = i + 1
        while j < n and records[j][0] == position and records[j][1] != layer:
            j += 1
        token = {records[k][1]: records[k][2] for k in range(i, j)}
        if current.decode_positions and position <= current.decode_positions[-1]:
            requests.append(current)
            current = Request()
        current.decode.append(token)
        current.decode_positions.append(position)
        i = j
    if current.prefill or current.decode:
        requests.append(current)
    return requests


def read_trace(path) -> list[Request]:
    with open(path, encoding="utf-8") as handle:
        return split_requests(parse_lines(handle))


# --------------------------------------------------------------------------
# Distinct experts in windows


def window_unions(tokens: list[dict[int, list[int]]], width: int):
    """Yields `(layer, distinct)` for every window of `width` consecutive
    tokens and every layer all of them routed."""
    for start in range(0, len(tokens) - width + 1):
        window = tokens[start:start + width]
        layers = set(window[0])
        for token in window[1:]:
            layers &= set(token)
        for layer in sorted(layers):
            union = set()
            for token in window:
                union.update(token[layer])
            yield layer, len(union)


def percentile(sorted_values, q):
    if not sorted_values:
        return math.nan
    index = min(len(sorted_values) - 1, max(0, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[index]


def union_table(requests, widths, top_k):
    """Per width: mean, p50, p90, max distinct experts per layer, and U."""
    table = {}
    for width in widths:
        values = []
        per_layer: dict[int, list[int]] = {}
        for request in requests:
            for layer, distinct in window_unions(request.decode, width):
                values.append(distinct)
                per_layer.setdefault(layer, []).append(distinct)
        values.sort()
        mean = statistics.fmean(values) if values else math.nan
        table[width] = {
            "windows_x_layers": len(values),
            "mean": mean,
            "p50": percentile(values, 0.50),
            "p90": percentile(values, 0.90),
            "max": values[-1] if values else math.nan,
            "U": mean / top_k if values else math.nan,
            "per_layer_mean": {layer: statistics.fmean(v) for layer, v in sorted(per_layer.items())},
        }
    return table


# --------------------------------------------------------------------------
# The slot cache, replayed


class LayerCache:
    """One layer's expert slots under the runtime's LFU policy.

    Mirrors `PreadExpertStreamer.planExpertsCached`: experts already resident
    are hits; the misses take the evictable slots in eviction order (empty
    slots first, then the lowest use count, then the least recently used),
    sorted *before* this plan's counts are added; then every planned expert's
    count goes up by one and every slot it touched is stamped with the clock.
    Use counts are per expert and survive eviction.
    """

    def __init__(self, slots: int, num_experts: int = NUM_EXPERTS_DEFAULT):
        if slots <= 0:
            raise ValueError("slots must be positive")
        self.slots = slots
        self.slot_expert = [-1] * slots
        self.slot_last_use = [0] * slots
        self.use_count = [0] * num_experts
        self.clock = 0

    def resident(self) -> set[int]:
        return {e for e in self.slot_expert if e >= 0}

    def reset_counts(self) -> None:
        self.use_count = [0] * len(self.use_count)

    def seed(self, experts) -> None:
        """Starts from a known residency: these experts in the first slots,
        the rest empty, every count and timestamp zero (decode starts with
        zeroed counts; the timestamps are not recorded anywhere)."""
        experts = list(dict.fromkeys(experts))[:self.slots]
        self.slot_expert = experts + [-1] * (self.slots - len(experts))
        self.slot_last_use = [0] * self.slots
        self.reset_counts()

    def _evict_key(self, slot):
        expert = self.slot_expert[slot]
        if expert < 0:
            return (0, 0, self.slot_last_use[slot])
        return (1, self.use_count[expert], self.slot_last_use[slot])

    def plan(self, experts) -> tuple[int, list[int]]:
        """Plans distinct `experts`; returns (hits, misses in plan order).

        More distinct experts than slots cannot be planned at once (the
        runtime refuses such a plan); the caller truncates first.
        """
        ordered = list(dict.fromkeys(experts))
        if len(ordered) > self.slots:
            raise ValueError(f"{len(ordered)} experts do not fit in {self.slots} slots")
        where = {e: s for s, e in enumerate(self.slot_expert) if e >= 0}
        hit_slots = [where[e] for e in ordered if e in where]
        misses = [e for e in ordered if e not in where]
        reserved = set(hit_slots)
        evictable = sorted((s for s in range(self.slots) if s not in reserved),
                           key=self._evict_key)
        self.clock += 1
        for expert in ordered:
            if 0 <= expert < len(self.use_count):
                self.use_count[expert] += 1
        for slot in hit_slots:
            self.slot_last_use[slot] = self.clock
        for expert, slot in zip(misses, evictable):
            self.slot_expert[slot] = expert
            self.slot_last_use[slot] = self.clock
        return len(hit_slots), misses


class ModelCache:
    def __init__(self, slots, num_experts=NUM_EXPERTS_DEFAULT):
        self.slots = slots
        self.num_experts = num_experts
        self.layers: dict[int, LayerCache] = {}

    def layer(self, index) -> LayerCache:
        if index not in self.layers:
            self.layers[index] = LayerCache(self.slots, self.num_experts)
        return self.layers[index]

    def reset_counts(self):
        for cache in self.layers.values():
            cache.reset_counts()


def residency_seeds(prefetch_rows):
    """`{position: {layer: resident}}` from a prefetch trace: the cache's
    real contents before each decode plan."""
    seeds: dict[int, dict[int, list[int]]] = {}
    for position, layer, _experts, _misses, resident in prefetch_rows:
        seeds.setdefault(position, {})[layer] = resident
    return seeds


def start_request(cache: ModelCache, request: Request, warm=True, seeds=None):
    """The cache state at the request's first decode token: the real
    residency when `seeds` has it, else the prefill replay."""
    if seeds and request.decode_positions and request.decode_positions[0] in seeds:
        for layer, resident in seeds[request.decode_positions[0]].items():
            cache.layer(layer).seed(resident)
        return
    if warm:
        warm_with_prefill(cache, request)


def warm_with_prefill(cache: ModelCache, request: Request):
    """One plan per prefill chunk and layer: the chunk's distinct experts,
    most used first, cut to the slot count. Then the counts are zeroed, as
    the runtime does when decode starts."""
    for layer, rows in request.prefill:
        frequency: dict[int, int] = {}
        for row in rows:
            for expert in row:
                frequency[expert] = frequency.get(expert, 0) + 1
        ordered = sorted(frequency, key=lambda e: (-frequency[e], e))[:cache.slots]
        cache.layer(layer).plan(ordered)
    cache.reset_counts()


def advance_schedule(total: int, width: int, emit: float):
    """Pass starts for verify passes of `width` rows that emit `emit` tokens
    on average: the advance is floor of the running total, at least 1 and at
    most `width`, so 3.07 a pass alternates 3s with an occasional 4."""
    if not (1 <= emit <= width):
        raise ValueError(f"emit {emit} must be within 1..{width}")
    starts = []
    start = 0
    carried = 0.0
    while start < total:
        starts.append(start)
        carried += emit
        step = min(width, max(1, int(math.floor(carried + 1e-9))))
        carried -= step
        start += step
    return starts


@dataclass
class ReplayResult:
    passes: int = 0
    tokens: int = 0
    union_experts: int = 0
    hits: int = 0
    misses: int = 0
    layer_passes: int = 0

    def as_dict(self):
        planned = self.hits + self.misses
        return {
            "passes": self.passes,
            "tokens_emitted": self.tokens,
            "misses": self.misses,
            "misses_per_pass": self.misses / self.passes if self.passes else math.nan,
            "misses_per_token": self.misses / self.tokens if self.tokens else math.nan,
            "union_per_layer_pass": (self.union_experts / self.layer_passes
                                     if self.layer_passes else math.nan),
            "union_hit_rate": self.hits / planned if planned else math.nan,
        }


def replay(requests, slots, width, emit=None, skip_decode=0, warm=True,
           num_experts=NUM_EXPERTS_DEFAULT, seeds=None) -> ReplayResult:
    """Replays every request through a fresh cache: prefill warm-up, then
    decode in passes of `width` rows (width 1 is today's decode). Each request
    keeps the cache the previous one left, as the server's does."""
    cache = ModelCache(slots, num_experts)
    result = ReplayResult()
    emit = float(width) if emit is None else float(emit)
    for request in requests:
        start_request(cache, request, warm, seeds)
        tokens = request.decode
        # Warm-up tokens: decoded one at a time, not counted.
        warmup = min(skip_decode, len(tokens))
        for token in tokens[:warmup]:
            for layer, experts in token.items():
                cache.layer(layer).plan(experts)
        measured = tokens[warmup:]
        # Every measured token is emitted by exactly one pass.
        result.tokens += len(measured)
        effective_emit = min(emit, width) if width > 1 else 1.0
        for start in advance_schedule(len(measured), width, effective_emit):
            rows = measured[start:start + width]
            layers = set(rows[0])
            for row in rows[1:]:
                layers &= set(row)
            for layer in sorted(layers):
                union = list(dict.fromkeys(e for row in rows for e in row[layer]))
                # A union wider than the cache cannot be planned at once; the
                # experts past the slot count are counted as misses.
                hits, misses = cache.layer(layer).plan(union[:slots])
                result.hits += hits
                result.misses += len(misses) + max(0, len(union) - slots)
                result.union_experts += len(union)
                result.layer_passes += 1
            result.passes += 1
    return result


# --------------------------------------------------------------------------
# Checking the replay against real residency


def read_prefetch_trace(path):
    """`(position, layer, experts, misses, resident)` per decode plan, in order."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error}") from None
            rows.append((record["position"], record["layer"], record["experts"],
                         record["misses"], record["resident"]))
    return rows


def check_against_prefetch(requests, prefetch_rows, slots, num_experts=NUM_EXPERTS_DEFAULT,
                           seeds=None):
    """Sequential replay alongside the real per-plan residency.

    Pairs the n-th decode plan of the replay with the n-th record of the
    prefetch trace (both are written by the decode path, in order) and
    reports how often the two agree on each planned expert's hit or miss,
    the real loads (planned experts not resident before the plan, including
    those a prefetch buffer served, which the trace's `misses` leaves out)
    against the replayed misses, and the mean Jaccard overlap of the
    resident sets. A count mismatch is reported instead of guessed around.
    """
    plans = []
    cache = ModelCache(slots, num_experts)
    for request in requests:
        start_request(cache, request, True, seeds)
        for position, token in zip(request.decode_positions, request.decode):
            for layer in sorted(token):
                before = cache.layer(layer).resident()
                hits, misses = cache.layer(layer).plan(token[layer])
                plans.append((position, layer, token[layer], set(misses), before))
    if len(plans) != len(prefetch_rows):
        return {"error": f"{len(plans)} replayed decode plans but "
                         f"{len(prefetch_rows)} prefetch-trace records"}
    agree = total = 0
    real_loads = replay_misses = prefetch_served = 0
    jaccard = []
    mismatched_keys = 0
    for (position, layer, experts, misses, before), real in zip(plans, prefetch_rows):
        r_position, r_layer, r_experts, r_misses, r_resident = real
        if (position, layer) != (r_position, r_layer):
            mismatched_keys += 1
            continue
        # The trace's `misses` leave out experts a predictive-prefetch buffer
        # served; those were read from the SSD too, a little earlier. What the
        # plan had to read is every planned expert not resident before it.
        resident_before = set(r_resident)
        real_load_set = set(r_experts) - resident_before
        prefetch_served += len(real_load_set - set(r_misses))
        for expert in experts:
            total += 1
            agree += (expert in misses) == (expert in real_load_set)
        real_loads += len(real_load_set)
        replay_misses += len(misses)
        resident = resident_before
        union = before | resident
        jaccard.append(len(before & resident) / len(union) if union else 1.0)
    return {
        "plans": len(plans),
        "position_layer_mismatches": mismatched_keys,
        "hit_miss_agreement": agree / total if total else math.nan,
        "real_loads": real_loads,
        "real_loads_served_by_prefetch": prefetch_served,
        "replayed_misses": replay_misses,
        "resident_jaccard_mean": statistics.fmean(jaccard) if jaccard else math.nan,
    }


# --------------------------------------------------------------------------
# Command line


def parse_widths(text):
    widths = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            low, high = part.split("-", 1)
            widths.update(range(int(low), int(high) + 1))
        elif part:
            widths.add(int(part))
    if not widths or min(widths) < 1:
        raise argparse.ArgumentTypeError("widths must be positive integers")
    return sorted(widths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trace", help="TINYTITAN_ROUTE_TRACE file")
    parser.add_argument("--slots", default="80,88,96",
                        help="slot counts per layer to replay (default 80,88,96)")
    parser.add_argument("--windows", type=parse_widths, default=parse_widths("1-5"),
                        help="verify widths N, e.g. 1-5 or 2,4,8 (default 1-5)")
    parser.add_argument("--emit", type=float, default=None,
                        help="tokens emitted per verify pass (default: N, every draft accepted)")
    parser.add_argument("--skip-decode", type=int, default=0,
                        help="decode tokens per request that warm the cache uncounted")
    parser.add_argument("--no-prefill-warm", action="store_true",
                        help="start every replay with an empty cache")
    parser.add_argument("--top-k", type=int, default=None,
                        help="experts per token (default: from the trace)")
    parser.add_argument("--manifest", help="install manifest.json: expert stride for MB figures")
    parser.add_argument("--prefetch-trace", help="TINYTITAN_PREFETCH_TRACE file from the same run")
    parser.add_argument("--seed-from-prefetch", action="store_true",
                        help="start each request's decode from the prefetch trace's real residency "
                             "instead of the prefill replay (exact only at the run's own slot count)")
    parser.add_argument("--per-layer", action="store_true", help="print the per-layer union means")
    parser.add_argument("--json", help="write every number to this file")
    args = parser.parse_args(argv)

    requests = read_trace(args.trace)
    decode_tokens = sum(len(r.decode) for r in requests)
    if decode_tokens == 0:
        print("no decode tokens in the trace", file=sys.stderr)
        return 1
    first = next(t for r in requests for t in r.decode)
    top_k = args.top_k or len(next(iter(first.values())))
    num_experts = NUM_EXPERTS_DEFAULT
    expert_bytes = None
    if args.manifest:
        manifest = json.loads(pathlib.Path(args.manifest).read_text())
        num_experts = int(manifest.get("expertsPerLayer", num_experts))
        expert_bytes = int(manifest.get("expertStride", 0)) or None
    slots = [int(s) for s in args.slots.split(",") if s.strip()]
    prefetch_rows = read_prefetch_trace(args.prefetch_trace) if args.prefetch_trace else None
    if args.seed_from_prefetch and not prefetch_rows:
        parser.error("--seed-from-prefetch needs --prefetch-trace")
    seeds = residency_seeds(prefetch_rows) if args.seed_from_prefetch else None
    if seeds:
        first_seed = next(iter(seeds.values()))
        width = max(len(v) for v in first_seed.values())
        if any(s != width for s in slots):
            print(f"note: the seed holds {width} experts a layer; replays at other slot counts "
                  "start from a cut or padded copy of it, not from a real state")

    print(f"trace {args.trace}: {len(requests)} request(s), "
          f"{sum(len(r.prefill) for r in requests)} prefill chunk-layers, "
          f"{decode_tokens} decode tokens, top-k {top_k}")

    table = union_table(requests, args.windows, top_k)
    print("\nDistinct experts per layer, windows of N consecutive decode tokens")
    print(f"{'N':>3} {'windows x layers':>17} {'mean':>7} {'p50':>5} {'p90':>5} {'max':>5} {'U(N)':>7}")
    for width in args.windows:
        row = table[width]
        print(f"{width:>3} {row['windows_x_layers']:>17} {row['mean']:>7.2f} "
              f"{row['p50']:>5} {row['p90']:>5} {row['max']:>5} {row['U']:>7.3f}")
    if args.per_layer:
        for width in args.windows:
            means = " ".join(f"{layer}:{mean:.1f}" for layer, mean in table[width]["per_layer_mean"].items())
            print(f"  N={width}: {means}")

    replays = {}
    print("\nCache replay (LFU, LRU ties; counts reset after prefill"
          + ("; decode starts from the real residency" if seeds else "; prefill replayed") + ")"
          + (f"; {args.skip_decode} warm-up decode tokens a request" if args.skip_decode else ""))
    emit_note = "every draft accepted" if args.emit is None else f"{args.emit} tokens a pass"
    print(f"verify passes emit {emit_note}; rejected rows priced with the actual tokens' routing")
    header = (f"{'slots':>5} {'N':>3} {'passes':>7} {'union/L':>8} {'hit%':>6} "
              f"{'miss/pass':>10} {'miss/tok':>9} {'vs N=1':>7}")
    if expert_bytes:
        header += f" {'MB/tok':>7}"
    print(header)
    for slot_count in slots:
        baseline = replay(requests, slot_count, 1, skip_decode=args.skip_decode,
                          warm=not args.no_prefill_warm, num_experts=num_experts, seeds=seeds).as_dict()
        for width in args.windows:
            emit = None if args.emit is None else min(args.emit, width)
            result = baseline if width == 1 else replay(
                requests, slot_count, width, emit=emit, skip_decode=args.skip_decode,
                warm=not args.no_prefill_warm, num_experts=num_experts, seeds=seeds).as_dict()
            ratio = (result["misses_per_token"] / baseline["misses_per_token"]
                     if baseline["misses_per_token"] else math.nan)
            result["misses_per_token_vs_sequential"] = ratio
            if expert_bytes:
                result["mb_per_token"] = result["misses_per_token"] * expert_bytes / 1e6
            replays[f"{slot_count}/{width}"] = result
            line = (f"{slot_count:>5} {width:>3} {result['passes']:>7} "
                    f"{result['union_per_layer_pass']:>8.2f} {100 * result['union_hit_rate']:>6.2f} "
                    f"{result['misses_per_pass']:>10.2f} {result['misses_per_token']:>9.3f} "
                    f"{ratio:>7.3f}")
            if expert_bytes:
                line += f" {result['mb_per_token']:>7.2f}"
            print(line)

    check = None
    if args.prefetch_trace:
        check = {}
        print("\nReplay against the prefetch trace's real residency (sequential decode)")
        for slot_count in slots:
            check[slot_count] = check_against_prefetch(
                requests, prefetch_rows, slot_count, num_experts, seeds)
            c = check[slot_count]
            if "error" in c:
                print(f"{slot_count:>5}: {c['error']}")
            else:
                print(f"{slot_count:>5}: hit/miss agreement {100 * c['hit_miss_agreement']:.2f}%, "
                      f"loads real {c['real_loads']} (prefetch-served {c['real_loads_served_by_prefetch']}) "
                      f"replayed {c['replayed_misses']}, "
                      f"resident Jaccard {c['resident_jaccard_mean']:.3f}, "
                      f"key mismatches {c['position_layer_mismatches']}")
        print("Only the slot count the run actually used is a fair comparison.")

    if args.json:
        payload = {
            "trace": str(args.trace),
            "requests": len(requests),
            "decode_tokens": decode_tokens,
            "top_k": top_k,
            "skip_decode": args.skip_decode,
            "prefill_warm": not args.no_prefill_warm,
            "seeded_from_prefetch": bool(seeds),
            "emit": args.emit,
            "union": {str(k): v for k, v in table.items()},
            "replay": replays,
            "prefetch_check": check,
        }
        pathlib.Path(args.json).write_text(json.dumps(payload, indent=2, sort_keys=True))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
