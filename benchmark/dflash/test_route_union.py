"""The routing-trace parsing and cache replay behind `route_union.py`.

The union table prices DFlash verification, so a mis-split trace (a prefill
chunk read as decode tokens) or a cache that evicts in another order than the
runtime's would quietly change the go/no-go. Pinned here: the split of
prefill chunks from decode tokens and of one request from the next, the
distinct-expert windows, the LFU/LRU eviction order of
`PreadExpertStreamer.shouldEvictSlot`, the pass schedule, and the replay's
agreement with a residency trace written from the same rules.

No model, no built binary.

    cd benchmark/dflash && python3 -m unittest test_route_union -v
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module   # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


ru = _load("route_union", "benchmark/dflash/route_union.py")


def trace_lines(prefill_rows, decode_tokens, start=0, layers=(0, 1)):
    """Writes a request the way the runtime does: each prefill chunk layer by
    layer with one line per row, then each decode token layer by layer."""
    lines = []
    for layer in layers:
        for row, experts in enumerate(prefill_rows):
            lines.append(f"{start + row} {layer} " + " ".join(map(str, experts[layer])))
    position = start + len(prefill_rows)
    for token in decode_tokens:
        for layer in layers:
            lines.append(f"{position} {layer} " + " ".join(map(str, token[layer])))
        position += 1
    return lines


class ParseTests(unittest.TestCase):
    def test_prefill_and_decode_and_requests_are_split(self):
        prefill = [{0: [1, 2], 1: [3, 4]}, {0: [2, 5], 1: [4, 6]}, {0: [1, 7], 1: [3, 8]}]
        decode = [{0: [1, 2], 1: [3, 4]}, {0: [9, 2], 1: [3, 10]}]
        lines = trace_lines(prefill, decode) + trace_lines(prefill[:2], decode[:1])
        requests = ru.split_requests(ru.parse_lines(lines))
        self.assertEqual(len(requests), 2)
        first = requests[0]
        self.assertEqual([layer for layer, _ in first.prefill], [0, 1])
        self.assertEqual(first.prefill[0][1], [[1, 2], [2, 5], [1, 7]])
        self.assertEqual(first.decode_positions, [3, 4])
        self.assertEqual(first.decode[1], {0: [9, 2], 1: [3, 10]})
        self.assertEqual(requests[1].decode_positions, [2])

    def test_decode_only_requests_split_when_position_goes_back(self):
        token = {0: [1], 1: [2]}
        lines = trace_lines([], [token, token], start=10) + trace_lines([], [token], start=4)
        requests = ru.split_requests(ru.parse_lines(lines))
        self.assertEqual([r.decode_positions for r in requests], [[10, 11], [4]])

    def test_bad_line_is_reported(self):
        with self.assertRaises(ValueError):
            ru.parse_lines(["3 0"])


class UnionTests(unittest.TestCase):
    def test_window_distinct_counts(self):
        tokens = [{0: [1, 2]}, {0: [2, 3]}, {0: [3, 4]}]
        self.assertEqual(sorted(d for _, d in ru.window_unions(tokens, 1)), [2, 2, 2])
        self.assertEqual(sorted(d for _, d in ru.window_unions(tokens, 2)), [3, 3])
        self.assertEqual([d for _, d in ru.window_unions(tokens, 3)], [4])
        table = ru.union_table([ru.Request(decode=tokens)], [1, 2], top_k=2)
        self.assertEqual(table[1]["U"], 1.0)
        self.assertEqual(table[2]["U"], 1.5)


class CacheTests(unittest.TestCase):
    def test_empty_slots_first_then_least_used_then_oldest(self):
        cache = ru.LayerCache(3)
        self.assertEqual(cache.plan([1, 2]), (0, [1, 2]))     # fills two slots, one empty left
        cache.plan([1])                                       # count(1) = 2, count(2) = 1
        hits, misses = cache.plan([3])                        # takes the empty slot
        self.assertEqual((hits, misses), (0, [3]))
        self.assertEqual(cache.resident(), {1, 2, 3})
        cache.plan([4])                                       # counts 1:2, 2:1, 3:1 -> evict 2 (older)
        self.assertEqual(cache.resident(), {1, 3, 4})
        cache.reset_counts()
        cache.plan([3])
        cache.plan([5])                                       # all counts 0 or 1: 1 and 4 at 0, 1 older
        self.assertEqual(cache.resident(), {3, 4, 5})

    def test_hits_do_not_move(self):
        cache = ru.LayerCache(2)
        cache.plan([1, 2])
        self.assertEqual(cache.plan([2, 1]), (2, []))

    def test_too_many_experts_refused(self):
        with self.assertRaises(ValueError):
            ru.LayerCache(2).plan([1, 2, 3])


class ReplayTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(ru.advance_schedule(10, 4, 4), [0, 4, 8])
        starts = ru.advance_schedule(100, 4, 3.07)
        steps = [b - a for a, b in zip(starts, starts[1:])]
        self.assertTrue(set(steps) <= {3, 4})
        self.assertAlmostEqual(100 / len(starts), 3.07, delta=0.1)

    def test_repeated_routing_costs_nothing_once_warm(self):
        token = {0: [1, 2], 1: [3, 4]}
        request = ru.Request(prefill=[(0, [[1, 2]]), (1, [[3, 4]])], decode=[token] * 6)
        for width in (1, 3):
            result = ru.replay([request], slots=4, width=width)
            self.assertEqual(result.misses, 0)
            self.assertEqual(result.tokens, 6)

    def test_union_pass_reads_each_new_expert_once(self):
        tokens = [{0: [1, 2]}, {0: [3, 4]}, {0: [1, 3]}, {0: [5, 6]}]
        request = ru.Request(decode=tokens)
        sequential = ru.replay([request], slots=8, width=1, warm=False)
        verify = ru.replay([request], slots=8, width=4, warm=False)
        self.assertEqual(sequential.misses, 6)
        self.assertEqual(verify.misses, 6)
        self.assertEqual(verify.passes, 1)
        self.assertEqual(verify.as_dict()["union_per_layer_pass"], 6)

    def test_union_wider_than_the_cache_counts_the_overflow(self):
        tokens = [{0: [1, 2]}, {0: [3, 4]}]
        result = ru.replay([ru.Request(decode=tokens)], slots=3, width=2, warm=False)
        self.assertEqual(result.misses, 4)

    def test_check_against_a_matching_prefetch_trace(self):
        tokens = [{0: [1, 2]}, {0: [2, 3]}, {0: [4, 1]}]
        request = ru.Request(decode=tokens, decode_positions=[5, 6, 7])
        cache = ru.LayerCache(2)
        rows = []
        for position, token in zip(request.decode_positions, tokens):
            resident = sorted(cache.resident())
            _, misses = cache.plan(token[0])
            rows.append((position, 0, token[0], misses, resident))
        check = ru.check_against_prefetch([request], rows, slots=2)
        self.assertEqual(check["hit_miss_agreement"], 1.0)
        self.assertEqual(check["real_loads"], check["replayed_misses"])
        self.assertEqual(check["real_loads_served_by_prefetch"], 0)
        self.assertEqual(check["resident_jaccard_mean"], 1.0)

    def test_prefetch_served_experts_count_as_loads(self):
        tokens = [{0: [1, 2]}, {0: [3, 4]}]
        request = ru.Request(decode=tokens, decode_positions=[5, 6])
        # Token 6's expert 4 came from a prefetch buffer: absent from the
        # trace's misses, but not resident before the plan either.
        rows = [(5, 0, [1, 2], [1, 2], []), (6, 0, [3, 4], [3], [1, 2])]
        check = ru.check_against_prefetch([request], rows, slots=4)
        self.assertEqual(check["real_loads"], 4)
        self.assertEqual(check["real_loads_served_by_prefetch"], 1)
        self.assertEqual(check["hit_miss_agreement"], 1.0)

    def test_seeded_start_uses_the_real_residency(self):
        request = ru.Request(prefill=[(0, [[7, 8]])], decode=[{0: [1, 2]}], decode_positions=[9])
        seeds = ru.residency_seeds([(9, 0, [1, 2], [], [1, 2])])
        self.assertEqual(ru.replay([request], slots=4, width=1, seeds=seeds).misses, 0)
        self.assertEqual(ru.replay([request], slots=4, width=1).misses, 2)


if __name__ == "__main__":
    unittest.main()
