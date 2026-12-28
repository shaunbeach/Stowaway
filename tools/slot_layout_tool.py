#!/usr/bin/env python3
"""Fit, save, inspect and manage named per-layer expert-cache slot layouts.

    stowaway-layouts fit --model <dir-or-id> --from-trace trace.jsonl [--save cpp-code]
    stowaway-layouts fit --model <dir-or-id> --from-telemetry [--day YYYY-MM-DD] [--save cpp-code]
    stowaway-layouts list
    stowaway-layouts show <name>
    stowaway-layouts delete <name>
    stowaway-layouts export-env <name>

Saved layouts live in `~/.tinytitan/slot-layouts/<name>.json` and are loaded
with `stowaway --slot-layout <name>` (or `TinyTitanServer` / `TinyTitanCLI`).
"""

import argparse
import contextlib
import datetime
import json
import math
import os
import re
import resource
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import stowaway_history as history
import stowaway_stats as stats

GRANULARITY = 8
# Exact rank weights from HotRodTuning.swift (`sum = 100` for top-8; fallback 4).
RANK_WEIGHTS = (30, 20, 14, 10, 8, 7, 6, 5)
DEFAULT_RANK_WEIGHT = 4
DEFAULT_LAYOUTS_DIR = os.path.expanduser("~/.tinytitan/slot-layouts")
DEFAULT_MODELS_DIR = os.path.expanduser("~/.tinytitan/models")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Built-in sensitivity references (kept in sync with ExpertSlotLayout.swift).
BUILTIN_REFERENCES = {
    "qwen4-35b-a3b": {
        "base": 96,
        "floor": 48,
        "slots": [
            144, 112, 128, 96, 104, 96, 72, 72, 104, 104,
            72, 96, 104, 120, 152, 80, 88, 112, 144, 64,
            64, 104, 120, 112, 64, 72, 112, 72, 88, 80,
            96, 72, 80, 88, 88, 96, 88, 88, 96, 104,
        ],
    },
    "inkling-2-mini": {
        "base": 48,
        "floor": 24,
        "slots": [
            48, 48, 64, 48, 56, 64,
            64, 48, 40, 40, 48, 48,
            64, 48, 56, 48, 56, 64,
            24, 24, 32, 32, 40, 48,
        ],
    },
}

BUILTIN_NAMES = frozenset({"uniform", "early-heavy", "qwen4-sensitivity", "inkling2-sensitivity"})


class LayoutToolError(Exception):
    pass


def layouts_dir(override=None):
    raw = override or os.environ.get("TINYTITAN_SLOT_LAYOUTS_DIR") or DEFAULT_LAYOUTS_DIR
    return os.path.expanduser(raw)


def normalize_model_stem(model_id):
    """Strip repo prefix, width suffix, and GGUF quant tag to match ModelProfile."""
    name = model_id.rsplit("/", 1)[-1]
    for suffix in ("_4-Bit", "_8-Bit", "_6-Bit", "-4bit", "-8bit", "-6bit"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    name = re.sub(r"-(?:ud-)?i?q[1-8](?:_[a-z0-9]+)*$", "", name, flags=re.IGNORECASE)
    for stem in BUILTIN_REFERENCES:
        if name == stem or name.endswith("-" + stem) or name.startswith(stem + "-"):
            return stem
    return name


def validate_layout_name(name):
    if not name or name in (".", "..") or ".." in name or not NAME_RE.match(name):
        raise LayoutToolError(
            "invalid layout name '%s': use letters, digits, '.', '-' or '_'" % name
        )
    if name in BUILTIN_NAMES:
        raise LayoutToolError("'%s' is a built-in layout name; choose another name" % name)


def resolve_model_dir(model_arg, explicit_dir=None):
    """Locate a `.gturbo` install directory if one was given or sits under ~/.tinytitan/models."""
    if explicit_dir:
        path = os.path.expanduser(explicit_dir)
        if not os.path.isdir(path):
            raise LayoutToolError("model directory not found: %s" % path)
        return path
    if model_arg:
        candidate = os.path.expanduser(model_arg)
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "manifest.json")):
            return candidate
        models_root = os.path.expanduser(os.environ.get("TINYTITAN_MODELS_DIR") or DEFAULT_MODELS_DIR)
        if os.path.isdir(models_root):
            # Try exact folder name, then strip telemetry "_4-Bit" suffix, then stem match.
            raw = model_arg.rsplit("/", 1)[-1]
            stripped = re.sub(r"_[0-9]+-Bit$", "", raw)
            for guess in (raw, stripped):
                path = os.path.join(models_root, guess)
                if os.path.isdir(path) and os.path.isfile(os.path.join(path, "manifest.json")):
                    return path
    return None


def read_model_geometry(model_dir):
    """Read model_id, num_layers, experts_per_layer, and page-aligned slot bytes per layer."""
    manifest_path = os.path.join(model_dir, "manifest.json")
    layout_path = os.path.join(model_dir, "packed_experts", "layout.json")
    if not os.path.isfile(manifest_path) or not os.path.isfile(layout_path):
        raise LayoutToolError("incomplete .gturbo install (missing manifest or packed_experts/layout.json): %s"
                              % model_dir)
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    with open(layout_path) as fh:
        layout = json.load(fh)

    page = resource.getpagesize()
    default_stride = int(layout.get("expertStride", 0))
    layers = sorted(layout["layers"], key=lambda row: int(row["layer"]))
    slot_bytes = []
    for row in layers:
        if not row.get("experts"):
            slot_bytes.append(0)
        else:
            stride = int(row.get("expertStride", default_stride))
            slot_bytes.append((stride + page - 1) // page * page)
    return {
        "model_id": manifest.get("model_id") or manifest.get("modelId") or os.path.basename(model_dir),
        "num_layers": int(layout["numLayers"]),
        "experts_per_layer": int(layout["expertsPerLayer"]),
        "slot_bytes": slot_bytes,
    }


def parse_route_traces(paths):
    """Parse one or more TINYTITAN_ROUTE_TRACE files (`position layer e0 e1 ...`)."""
    by_layer = {}
    max_expert = 0
    lines_read = 0
    for path in paths:
        expanded = os.path.expanduser(path)
        if not os.path.isfile(expanded):
            raise LayoutToolError("trace file not found: %s" % expanded)
        with open(expanded) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    layer = int(parts[1])
                    experts = [int(x) for x in parts[2:]]
                except ValueError:
                    continue
                by_layer.setdefault(layer, []).append(experts)
                for eid in experts:
                    if eid > max_expert:
                        max_expert = eid
                lines_read += 1
    if not by_layer:
        raise LayoutToolError("no valid route trace lines found in %s" % ", ".join(paths))
    return by_layer, max_expert + 1, lines_read


def simulate_ghost_lfu(layer_steps, capacity, decay_period=256):
    """Replay Stowaway's rank-weighted Ghost-LFU with periodic halving decay.

    Matches `PreadExpertStreamer.makeExpertCachePlan` + `updateCacheAccountingUnlocked`:
    eviction victims are chosen from pre-step scores (excluding this step's hits),
    then periodic halving (`>> 1` every 256 steps) and `HotRodTuning.rankWeights`
    (`[30, 20, 14, 10, 8, 7, 6, 5]`, fallback `4`) are applied.

    Returns `(total_misses, rank0_misses, total_lookups)`.
    """
    if capacity <= 0:
        total = sum(len(step) for step in layer_steps)
        return total, len(layer_steps), total
    resident = set()
    ghost_score = {}
    last_touch = {}
    total_misses = 0
    rank0_misses = 0
    total_lookups = 0

    for step_idx, experts in enumerate(layer_steps, start=1):
        total_lookups += len(experts)
        hits = []
        misses = []
        seen_in_step = set()
        for rank, eid in enumerate(experts):
            if eid in seen_in_step:
                continue
            seen_in_step.add(eid)
            if eid in resident:
                hits.append(eid)
            else:
                misses.append((rank, eid))

        total_misses += len(misses)
        if misses and misses[0][0] == 0:
            rank0_misses += 1

        # Select victims from pre-step scores, excluding this step's resident hits.
        free_slots = capacity - len(resident)
        evictions_needed = max(0, len(misses) - free_slots)
        if evictions_needed > 0:
            hit_set = set(hits)
            evictable = [eid for eid in resident if eid not in hit_set]
            evictable.sort(key=lambda x: (ghost_score.get(x, 0), last_touch.get(x, 0)))
            for victim in evictable[:evictions_needed]:
                resident.remove(victim)

        # Periodic halving decay every 256 decode steps (after victim selection).
        if step_idx % decay_period == 0:
            for eid in list(ghost_score):
                decayed = ghost_score[eid] >> 1
                if decayed == 0 and eid not in resident:
                    del ghost_score[eid]
                else:
                    ghost_score[eid] = decayed

        # Add rank-weighted Ghost-LFU scores and refresh recency for hits & new loads.
        for rank, eid in enumerate(experts):
            weight = RANK_WEIGHTS[rank] if rank < len(RANK_WEIGHTS) else DEFAULT_RANK_WEIGHT
            ghost_score[eid] = ghost_score.get(eid, 0) + weight
        for eid in hits:
            last_touch[eid] = step_idx
        for _, eid in misses:
            if len(resident) < capacity:
                resident.add(eid)
                last_touch[eid] = step_idx

    return total_misses, rank0_misses, total_lookups


def objective_cost(total_misses, rank0_misses, objective):
    if objective == "misses":
        return float(total_misses)
    if objective == "rank0":
        return 2.5 * rank0_misses + float(total_misses - rank0_misses)
    # balanced: weight rank-0 misses 2.0x over secondary ranks.
    return 2.0 * rank0_misses + float(total_misses - rank0_misses)


def sensitivity_prior_weights(stem, num_layers, base):
    """Per-layer sensitivity multiplier (>= 1.0 for high-sensitivity layers) for `balanced`."""
    ref = BUILTIN_REFERENCES.get(stem)
    if not ref or len(ref["slots"]) != num_layers:
        return [1.0] * num_layers
    ref_base = float(ref["base"])
    # Gentle multiplier centered near 1.0 so sensitivity breaks ties and protects
    # high-KLD layers without overriding strong workload-specific miss slopes.
    return [0.75 + 0.25 * (count / ref_base) for count in ref["slots"]]


def fit_from_trace(trace_paths, num_layers, slot_bytes, base, floor_slots, max_slots,
                   objective, model_stem):
    """Fit per-layer slot counts via Ghost-LFU miss-curve replay + byte-budgeted greedy allocation."""
    by_layer, _, lines_read = parse_route_traces(trace_paths)
    if num_layers is None:
        num_layers = max(by_layer) + 1
    if slot_bytes is None:
        slot_bytes = [1] * num_layers
    if len(slot_bytes) != num_layers:
        raise LayoutToolError("trace has %d layers, model has %d" % (max(by_layer) + 1, num_layers))

    step = GRANULARITY
    floor_slots = max(step, (floor_slots // step) * step)
    max_slots = max(base, (max_slots // step) * step)
    candidates = list(range(floor_slots, max_slots + 1, step))
    if base not in candidates:
        candidates = sorted(set(candidates + [base]))

    curves = []
    uniform_total = 0
    uniform_rank0 = 0
    total_lookups = 0
    for layer in range(num_layers):
        steps = by_layer.get(layer, [])
        layer_curve = {}
        for cap in candidates:
            tm, r0, lk = simulate_ghost_lfu(steps, cap)
            layer_curve[cap] = (tm, r0)
            if cap == base:
                uniform_total += tm
                uniform_rank0 += r0
                total_lookups += lk
        curves.append(layer_curve)

    prior = sensitivity_prior_weights(model_stem, num_layers, base) if objective == "balanced" else [1.0] * num_layers
    weights = [int(b) for b in slot_bytes]
    if not any(w > 0 for w in weights):
        raise LayoutToolError("model has no routed MoE layers to allocate slots for")
    byte_budget = base * sum(weights)

    counts = [min(floor_slots, base) if weights[layer] > 0 else 0 for layer in range(num_layers)]
    used_bytes = sum(c * w for c, w in zip(counts, weights))
    if used_bytes > byte_budget:
        raise LayoutToolError("floor %d exceeds base budget %d" % (floor_slots, base))

    # Greedy marginal gain per byte in steps of 8 slots.
    while True:
        best_layer = None
        best_gain = -1.0
        for layer in range(num_layers):
            cur = counts[layer]
            nxt = cur + step
            if weights[layer] == 0 or nxt > max_slots or nxt not in curves[layer]:
                continue
            cost_bytes = step * weights[layer]
            if used_bytes + cost_bytes > byte_budget:
                continue
            cur_cost = objective_cost(*curves[layer][cur], objective=objective)
            nxt_cost = objective_cost(*curves[layer][nxt], objective=objective)
            marginal = max(0.0, cur_cost - nxt_cost) * prior[layer]
            gain_per_byte = marginal / float(cost_bytes)
            if gain_per_byte > best_gain:
                best_gain = gain_per_byte
                best_layer = layer
        if best_layer is None:
            break
        counts[best_layer] += step
        used_bytes += step * weights[best_layer]

    fitted_total = sum(curves[layer][counts[layer]][0] for layer in range(num_layers) if weights[layer] > 0)
    fitted_rank0 = sum(curves[layer][counts[layer]][1] for layer in range(num_layers) if weights[layer] > 0)
    return {
        "slots": counts,
        "num_layers": num_layers,
        "reference_base": base,
        "floor_slots": floor_slots,
        "used_bytes": used_bytes,
        "budget_bytes": byte_budget,
        "trace_lines": lines_read,
        "total_lookups": total_lookups,
        "uniform_misses": uniform_total,
        "fitted_misses": fitted_total,
        "uniform_rank0_misses": uniform_rank0,
        "fitted_rank0_misses": fitted_rank0,
    }


def resolve_telemetry_model(connection, model_arg):
    """Find the exact telemetry `model_id` matching a full id, path, or stem."""
    found = [row["model_id"] for row in stats.query(
        connection, "SELECT DISTINCT model_id FROM requests WHERE model_id IS NOT NULL")[0]]
    if model_arg in found:
        return model_arg
    stem = normalize_model_stem(model_arg)
    matches = [mid for mid in found if normalize_model_stem(mid) == stem or model_arg in mid]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # Prefer the one with the most layer rows.
        best = max(matches, key=lambda mid: stats.query(
            connection, "SELECT count(*) AS n FROM requests WHERE model_id = ?", [mid])[0][0]["n"])
        return best
    raise LayoutToolError("no telemetry records found for model '%s' (available: %s)"
                          % (model_arg, ", ".join(sorted(found)) or "none"))


def fit_from_telemetry(telemetry_dir, model_arg, slot_bytes, base, floor_slots, max_slots,
                       objective, day=None, run_id=None, prompt=None, all_replies=False, max_shift=24):
    """Adjust per-layer slot counts from recorded telemetry demand share and working-set pressure."""
    with contextlib.closing(stats.open_database(telemetry_dir)) as conn:
        model_id = resolve_telemetry_model(conn, model_arg)
        where, params = "q.model_id = ?", [model_id]
        if prompt:
            where += " AND " + history.PROMPTS[prompt]
        fit_data = history.layout_fit(conn, where, params, day=day, run_id=run_id)
        if not fit_data["layouts"]:
            raise LayoutToolError("no per-layer telemetry matched model=%s day=%s run_id=%s"
                                  % (model_id, day or "all", run_id or "all"))
        entry = fit_data["layouts"][0]
        scope = entry["all"] if (all_replies or not entry["decode"]) else entry["decode"]

    layers = scope["layers"]
    num_layers = len(layers)
    if slot_bytes is None:
        slot_bytes = [1] * num_layers
    if len(slot_bytes) != num_layers:
        raise LayoutToolError("telemetry has %d layers, model directory has %d" % (num_layers, len(slot_bytes)))
    weights = [int(b) for b in slot_bytes]
    routed_layers = [i for i in range(num_layers) if weights[i] > 0]
    if not routed_layers:
        raise LayoutToolError("model has no routed MoE layers to allocate slots for")

    current_slots = [row["slots"] or 0 for row in layers]
    if base is None:
        total_w = sum(weights)
        inferred = sum(current_slots[i] * weights[i] for i in routed_layers) / float(total_w)
        base = max(GRANULARITY, int(round(inferred / GRANULARITY)) * GRANULARITY)

    step = GRANULARITY
    floor_slots = max(step, min(base, (floor_slots // step) * step))
    max_slots = max(base, (max_slots // step) * step)
    byte_budget = base * sum(weights)

    # Start from the observed layout scaled to `base` (or uniform if slots were missing).
    if all(current_slots[i] > 0 for i in routed_layers):
        cur_bytes = sum(current_slots[i] * weights[i] for i in routed_layers)
        scale = byte_budget / float(cur_bytes) if cur_bytes > 0 else 1.0
        anchor = [
            min(max_slots, max(floor_slots, int(round(current_slots[i] * scale / step)) * step))
            if weights[i] > 0 else 0
            for i in range(num_layers)
        ]
    else:
        anchor = [base if weights[i] > 0 else 0 for i in range(num_layers)]

    # Compute desired proportional share from demand_ratio, pressure, and stand-ins.
    mean_w = sum(weights[i] for i in routed_layers) / float(len(routed_layers))
    raw_scores = []
    for layer_idx, row in enumerate(layers):
        if weights[layer_idx] == 0:
            raw_scores.append(0.0)
            continue
        dem_ratio = row["demand_ratio"] if row["demand_ratio"] is not None else 1.0
        pressure = row["pressure"] if row["pressure"] is not None else 1.0
        standin = row["standin_rate"] if row["standin_rate"] is not None else 0.0
        if objective == "misses":
            need = max(0.25, dem_ratio)
        elif objective == "rank0":
            need = max(0.25, 0.7 * dem_ratio + 0.3 * pressure)
        else:
            # balanced: consider both SSD demand bytes, working-set pressure, and stand-in pressure.
            need = max(0.25, 0.50 * dem_ratio + 0.35 * pressure + 0.15 * (1.0 + standin * 4.0))
        # Adjust relative to anchor slots and account for byte cost (narrow layers buy more per MB).
        byte_efficiency = (mean_w / float(weights[layer_idx])) ** 0.35
        damping = 0.45 if objective == "balanced" else 0.65
        factor = (need ** damping) * (byte_efficiency ** 0.5)
        raw_scores.append(anchor[layer_idx] * factor)

    # Convert continuous target scores into multiples of 8 clamped to +/- max_shift around anchor.
    score_bytes = sum(s * w for s, w in zip(raw_scores, weights))
    norm = byte_budget / float(score_bytes) if score_bytes > 0 else 1.0
    counts = []
    for idx, score in enumerate(raw_scores):
        if weights[idx] == 0:
            counts.append(0)
            continue
        lo = max(floor_slots, anchor[idx] - max_shift)
        hi = min(max_slots, anchor[idx] + max_shift)
        rounded = int(round((score * norm) / step)) * step
        counts.append(min(hi, max(lo, rounded)))

    # Enforce exact byte budget: trim lowest-need layers if over, fill highest-need layers if under.
    used_bytes = sum(c * w for c, w in zip(counts, weights))
    need_order = [
        ((layers[i]["demand_ratio"] or 1.0) * (layers[i]["pressure"] or 1.0) / float(weights[i]))
        if weights[i] > 0 else 0.0
        for i in range(num_layers)
    ]
    while used_bytes > byte_budget:
        within_shift = [
            i for i in routed_layers
            if counts[i] - step >= max(floor_slots, anchor[i] - max_shift)
        ]
        candidates = within_shift or [i for i in routed_layers if counts[i] - step >= floor_slots]
        if not candidates:
            break
        victim = min(candidates, key=lambda i: (need_order[i], -counts[i]))
        counts[victim] -= step
        used_bytes -= step * weights[victim]

    while True:
        candidates = [
            i for i in routed_layers
            if counts[i] + step <= min(max_slots, anchor[i] + max_shift)
            and used_bytes + step * weights[i] <= byte_budget
        ]
        if not candidates:
            break
        winner = max(candidates, key=lambda i: (need_order[i], -counts[i]))
        counts[winner] += step
        used_bytes += step * weights[winner]

    tight_before = [r["layer"] for r in layers if r["status"] == "tight"]
    spare_before = [r["layer"] for r in layers if r["status"] == "spare"]
    return {
        "model_id": model_id,
        "source_layout": entry["layout"],
        "replies": scope["replies"],
        "runs": scope["runs"],
        "anchor_slots": anchor,
        "slots": counts,
        "num_layers": num_layers,
        "reference_base": base,
        "floor_slots": floor_slots,
        "used_bytes": used_bytes,
        "budget_bytes": byte_budget,
        "demand_cv": scope["demand_cv"],
        "stability_r": scope["stability_r"],
        "tight_before": tight_before,
        "spare_before": spare_before,
    }


def save_layout(directory, payload, force=False):
    validate_layout_name(payload["name"])
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, payload["name"] + ".json")
    if os.path.exists(path) and not force:
        raise LayoutToolError("layout '%s' already exists at %s (pass --force to overwrite)"
                              % (payload["name"], path))
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def load_saved_layout(directory, name):
    path = os.path.expanduser(name) if ("/" in name or name.endswith(".json")) else os.path.join(directory, name + ".json")
    if not os.path.isfile(path):
        raise LayoutToolError("saved layout not found: %s" % path)
    with open(path) as fh:
        return json.load(fh), path


def cmd_fit(args):
    model_dir = resolve_model_dir(args.model, args.model_dir)
    geom = read_model_geometry(model_dir) if model_dir else None
    model_id = geom["model_id"] if geom else args.model
    model_stem = normalize_model_stem(model_id)
    slot_bytes = geom["slot_bytes"] if geom else None
    num_layers = geom["num_layers"] if geom else None
    experts_per_layer = geom["experts_per_layer"] if geom else 256

    ref = BUILTIN_REFERENCES.get(model_stem)
    default_floor = ref["floor"] if ref else (24 if (num_layers or 40) <= 28 else 48)
    floor_slots = args.floor if args.floor is not None else default_floor

    if args.from_trace:
        base = args.base if args.base is not None else (ref["base"] if ref else 96)
        max_slots = args.max_slots if args.max_slots is not None else min(
            experts_per_layer, max(base, int((base * 1.6) // GRANULARITY) * GRANULARITY))
        result = fit_from_trace(
            args.from_trace, num_layers=num_layers, slot_bytes=slot_bytes,
            base=base, floor_slots=floor_slots, max_slots=max_slots,
            objective=args.objective, model_stem=model_stem,
        )
        source = "trace"
        anchor = [base] * result["num_layers"]
    else:
        tel_dir = os.path.expanduser(args.telemetry_dir or os.environ.get("TINYTITAN_TELEMETRY_RECORDS") or stats.DEFAULT_DIR)
        base_for_max = args.base if args.base is not None else (ref["base"] if ref else 96)
        max_slots = args.max_slots if args.max_slots is not None else min(
            experts_per_layer, max(base_for_max, int((base_for_max * 1.7) // GRANULARITY) * GRANULARITY))
        result = fit_from_telemetry(
            tel_dir, args.model, slot_bytes=slot_bytes, base=args.base,
            floor_slots=floor_slots, max_slots=max_slots, objective=args.objective,
            day=args.day, run_id=args.run_id, prompt=args.prompt,
            all_replies=args.all_replies, max_shift=args.max_shift,
        )
        source = "telemetry"
        model_id = geom["model_id"] if geom else result["model_id"]
        anchor = result["anchor_slots"]

    payload = {
        "name": args.save or "preview",
        "model_id": normalize_model_stem(model_id),
        "num_layers": result["num_layers"],
        "reference_base": result["reference_base"],
        "floor_slots": result["floor_slots"],
        "slots": result["slots"],
        "source": source,
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": args.notes or ("Fitted with --objective=%s from %s" % (args.objective, source)),
    }

    saved_path = None
    if args.save:
        saved_path = save_layout(layouts_dir(args.layouts_dir), payload, force=args.force)

    if args.json:
        out = dict(result, layout=payload, saved_path=saved_path)
        print(json.dumps(out, indent=2))
        return 0

    print("Model: %s (%d layers, byte strides: %s)" % (
        payload["model_id"], result["num_layers"],
        "exact from .gturbo" if geom else "equal weights (pass --model-dir for exact mixed-quant bytes)"))
    print("Source: %s | Objective: %s | Base: %d | Floor: %d | Range: %d..%d" % (
        source, args.objective, result["reference_base"], result["floor_slots"],
        min(result["slots"]), max(result["slots"])))
    if geom:
        print("Budget: %.1f MiB / %.1f MiB" % (
            result["used_bytes"] / 1_048_576.0, result["budget_bytes"] / 1_048_576.0))
    if source == "trace":
        um, fm = result["uniform_misses"], result["fitted_misses"]
        ur, fr = result["uniform_rank0_misses"], result["fitted_rank0_misses"]
        dpct = (fm - um) / float(um) * 100.0 if um else 0.0
        rpct = (fr - ur) / float(ur) * 100.0 if ur else 0.0
        print("Trace replay (%d lines): total misses %d -> %d (%+.1f%%), rank-0 misses %d -> %d (%+.1f%%)"
              % (result["trace_lines"], um, fm, dpct, ur, fr, rpct))
    else:
        print("Telemetry slice: %d replies (%d runs), starting from %s (CV=%s, r=%s)" % (
            result["replies"], result["runs"], result["source_layout"],
            result["demand_cv"], result["stability_r"]))

    changes = [(i, anchor[i], result["slots"][i]) for i in range(result["num_layers"])
               if args.verbose or anchor[i] != result["slots"][i]]
    if changes:
        print("\nLayer changes (anchor -> fitted):")
        for i, old, new in changes:
            delta = new - old
            sign = "+" if delta > 0 else ""
            print("  L%02d: %3d -> %3d (%s%d)" % (i, old, new, sign, delta))
    else:
        print("\nNo layer changes needed; layout already matches target.")

    print("\nSlots: %s" % ",".join(str(x) for x in result["slots"]))
    if saved_path:
        print("\nSaved to %s" % saved_path)
        print("Use with: stowaway --slot-layout %s --hotrod" % payload["name"])
    return 0


def cmd_list(args):
    folder = layouts_dir(args.layouts_dir)
    if not os.path.isdir(folder):
        if args.json:
            print("[]")
        else:
            print("No saved layouts in %s" % folder)
        return 0
    files = sorted(f for f in os.listdir(folder) if f.endswith(".json"))
    if not files:
        if args.json:
            print("[]")
        else:
            print("No saved layouts in %s" % folder)
        return 0
    entries = []
    for fname in files:
        try:
            with open(os.path.join(folder, fname)) as fh:
                data = json.load(fh)
            entries.append(data)
        except (OSError, ValueError):
            continue
    if args.json:
        print(json.dumps(entries, indent=2))
        return 0
    print("%-20s %-18s %6s %5s %9s %-10s %s" % (
        "NAME", "MODEL", "LAYERS", "BASE", "RANGE", "SOURCE", "NOTES"))
    for item in entries:
        slots = item.get("slots") or []
        span = "%d..%d" % (min(slots), max(slots)) if slots else "-"
        print("%-20s %-18s %6s %5s %9s %-10s %s" % (
            item.get("name", "?"), item.get("model_id") or "-",
            item.get("num_layers", len(slots)), item.get("reference_base", "-"),
            span, item.get("source") or "-", item.get("notes") or ""))
    return 0


def cmd_show(args):
    data, path = load_saved_layout(layouts_dir(args.layouts_dir), args.name)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    slots = data["slots"]
    print("Name: %s (%s)" % (data.get("name"), path))
    print("Model: %s | Layers: %d | Reference base: %d | Floor: %s | Source: %s" % (
        data.get("model_id") or "-", data.get("num_layers", len(slots)),
        data.get("reference_base", 0), data.get("floor_slots", "-"), data.get("source") or "-"))
    if data.get("notes"):
        print("Notes: %s" % data["notes"])
    print("Slots (%d..%d):" % (min(slots), max(slots)))
    for start in range(0, len(slots), 10):
        chunk = " ".join("L%02d=%3d" % (i, slots[i]) for i in range(start, min(start + 10, len(slots))))
        print("  " + chunk)
    return 0


def cmd_delete(args):
    folder = layouts_dir(args.layouts_dir)
    validate_layout_name(args.name)
    path = os.path.join(folder, args.name + ".json")
    if not os.path.isfile(path):
        raise LayoutToolError("no saved layout '%s' at %s" % (args.name, path))
    os.remove(path)
    if args.json:
        print(json.dumps({"deleted": args.name, "path": path}))
    else:
        print("Deleted %s" % path)
    return 0


def cmd_export_env(args):
    data, _ = load_saved_layout(layouts_dir(args.layouts_dir), args.name)
    print("TINYTITAN_LAYER_SLOTS=%s" % ",".join(str(x) for x in data["slots"]))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="stowaway-layouts", description=__doc__.split("\n\n")[0])
    parser.add_argument("--layouts-dir", help="folder for saved layouts (default ~/.tinytitan/slot-layouts)")
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="fit a per-layer slot layout from trace(s) or telemetry")
    fit.add_argument("--model", required=True, help="model install directory or telemetry model_id")
    fit.add_argument("--model-dir", help="explicit .gturbo directory for exact per-layer expert byte sizes")
    src = fit.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-trace", nargs="+", metavar="FILE", help="TINYTITAN_ROUTE_TRACE file(s)")
    src.add_argument("--from-telemetry", action="store_true", help="fit from ~/.tinytitan/telemetry")
    fit.add_argument("--telemetry-dir", help="override telemetry folder")
    fit.add_argument("--day", help="telemetry filter: YYYY-MM-DD")
    fit.add_argument("--run-id", help="telemetry filter: specific server run_id")
    fit.add_argument("--prompt", choices=("short", "medium", "long"), help="telemetry filter: prompt size bucket")
    fit.add_argument("--all-replies", action="store_true", help="use all replies instead of decode-focused")
    fit.add_argument("--base", type=int, help="target uniform base slot count (e.g. 88 or 96)")
    fit.add_argument("--floor", type=int, help="minimum slots per layer (multiple of 8)")
    fit.add_argument("--max-slots", type=int, help="maximum slots per layer (multiple of 8)")
    fit.add_argument("--max-shift", type=int, default=24, help="max +/- slot shift per layer in telemetry mode (default 24)")
    fit.add_argument("--objective", choices=("balanced", "rank0", "misses"), default="balanced",
                     help="optimization target (default: balanced)")
    fit.add_argument("--save", metavar="NAME", help="save the fitted layout as ~/.tinytitan/slot-layouts/<NAME>.json")
    fit.add_argument("--force", action="store_true", help="overwrite an existing saved layout")
    fit.add_argument("--notes", help="optional note saved inside the layout JSON")
    fit.add_argument("--verbose", action="store_true", help="print every layer, not only changed ones")
    fit.add_argument("--json", action="store_true", help="output JSON")
    fit.set_defaults(action=cmd_fit)

    ls = sub.add_parser("list", help="list saved layouts")
    ls.add_argument("--json", action="store_true")
    ls.set_defaults(action=cmd_list)

    show = sub.add_parser("show", help="show one saved layout")
    show.add_argument("name", help="saved layout name or path")
    show.add_argument("--json", action="store_true")
    show.set_defaults(action=cmd_show)

    rm = sub.add_parser("delete", help="delete a saved layout")
    rm.add_argument("name", help="saved layout name")
    rm.add_argument("--json", action="store_true")
    rm.set_defaults(action=cmd_delete)

    exp = sub.add_parser("export-env", help="print TINYTITAN_LAYER_SLOTS=... for a saved layout")
    exp.add_argument("name", help="saved layout name or path")
    exp.set_defaults(action=cmd_export_env)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except (LayoutToolError, stats.StatsError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}))
        else:
            print("error: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
