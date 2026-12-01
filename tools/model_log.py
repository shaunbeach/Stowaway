#!/usr/bin/env python3
"""Read the model history that tools/lib/model_log.sh writes.

    model_log.py show <log> [--last N] [--all]
        The history as a table, newest last. An operation shows as one line
        (its closing line); one with a start and no end is marked, since it
        was cut off (or is still running). --all also prints the start lines.

    model_log.py diff <log> <root>... < inventory
        What changed outside the tools. The inventory on stdin is one install
        per line, `<path>\\t<manifest sha256>`, for every install under the
        given roots (the model folders of the drives that are connected). The
        log is replayed to what those roots should hold, and each difference
        printed as `<kind>\\t<path>\\t<detail>`: `missing` (in the history,
        not on disk), `new` (on disk, never recorded), `changed` (another
        manifest than the one recorded). With no install recorded yet, every
        install is printed as `baseline`. Installs under roots not named (a
        drive not connected) are left alone.

Standard library only: it runs under the system python3.
"""
from __future__ import annotations

import json
import sys


def read_log(path: str) -> list[dict]:
    lines: list[dict] = []
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    lines.append(json.loads(raw))
                except json.JSONDecodeError:
                    lines.append({"action": "unreadable", "result": "", "text": raw[:120]})
    except FileNotFoundError:
        pass
    return lines


def key(path: str) -> str:
    # The drives here are case-insensitive: one folder, two spellings.
    return path.rstrip("/").lower()


def replay(lines: list[dict]) -> dict[str, tuple[str, str]]:
    """What the history says is installed: key -> (path, manifest sha)."""
    state: dict[str, tuple[str, str]] = {}

    def present(e: dict) -> None:
        if e.get("path"):
            state[key(e["path"])] = (e["path"], e.get("manifest_sha256", ""))

    for e in lines:
        action, result = e.get("action"), e.get("result")
        if action in ("install", "verify") and result == "ok":
            present(e)
        elif action == "move" and result == "ok":
            if e.get("from_path"):
                state.pop(key(e["from_path"]), None)
            present(e)
        elif action == "delete" and result == "ok":
            state.pop(key(e.get("path", "")), None)
        elif action == "check":
            if result == "missing":
                state.pop(key(e.get("path", "")), None)
            elif result in ("new", "changed", "baseline"):
                present(e)
    return state


def under(path: str, roots: list[str]) -> bool:
    k = key(path)
    return any(k.startswith(key(r) + "/") for r in roots)


def diff(log: str, roots: list[str]) -> int:
    lines = read_log(log)
    state = replay(lines)
    on_disk: dict[str, tuple[str, str]] = {}
    for raw in sys.stdin:
        raw = raw.rstrip("\n")
        if not raw:
            continue
        path, _, sha = raw.partition("\t")
        on_disk[key(path)] = (path, sha)
    if not state:
        for path, _sha in sorted(on_disk.values()):
            print(f"baseline\t{path}\t")
        return 0
    for k, (path, sha) in sorted(state.items()):
        if not under(path, roots):
            continue
        if k not in on_disk:
            print(f"missing\t{path}\t{sha}")
        elif sha and on_disk[k][1] and on_disk[k][1] != sha:
            print(f"changed\t{on_disk[k][0]}\t{sha}")
    for k, (path, _sha) in sorted(on_disk.items()):
        if k not in state:
            print(f"new\t{path}\t")
    return 0


def describe(e: dict) -> str:
    action = e.get("action", "")
    if action == "note":
        return e.get("text", "")
    if action == "add":
        if not e.get("repo"):
            # The closing line names what was made, not where from.
            return " ".join(x for x in (e.get("name", ""), e.get("path", "")) if x)
        src = e["repo"]
        if e.get("gguf_file"):
            src += f" ({e['gguf_file']})"
        dest = e.get("to", "")
        return f"{src} -> {dest}" if dest else src
    if action == "staging":
        return e.get("path", "")
    if action == "clean":
        return e.get("path", "")
    if action == "swap":
        return f"{e.get('a', '')} <-> {e.get('b', '')}"
    what = e.get("model") or e.get("path", "")
    if action == "move":
        where = f"{e.get('from', '?')} -> {e.get('to', e.get('location', '?'))}"
        return f"{what}  {where}"
    if e.get("location"):
        what += f"  ({e['location']})"
    return what


def show(log: str, last: int, show_all: bool) -> int:
    lines = read_log(log)
    if not lines:
        print(f"No model history yet ({log}).")
        return 0
    closed = {e.get("op") for e in lines if e.get("op") and e.get("result") != "started"}
    rows = []
    for e in lines:
        result = e.get("result", "")
        if result == "started" and not show_all:
            if e.get("op") in closed:
                continue
            result = "NO END (cut off, or still running)"
        when = str(e.get("time", ""))[:16].replace("T", " ")
        detail = describe(e)
        extra = []
        if e.get("manifest_sha256"):
            extra.append(f"manifest {e['manifest_sha256'][:16]}")
        if e.get("size_gb") is not None:
            extra.append(f"{e['size_gb']} GB")
        if e.get("reason") and result != "ok":
            extra.append(e["reason"])
        if e.get("via") and e.get("via") != "terminal":
            extra.append(f"via {e['via']}")
        rows.append((when, e.get("action", ""), result, detail, ", ".join(extra)))
    rows = rows[-last:] if last > 0 else rows
    wa = max(len(r[1]) for r in rows)
    wr = max(len(r[2]) for r in rows)
    for when, action, result, detail, extra in rows:
        tail = f"   [{extra}]" if extra else ""
        print(f"{when}  {action:<{wa}}  {result:<{wr}}  {detail}{tail}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "show":
        last, show_all, rest = 40, False, argv[2:]
        while rest:
            if rest[0] == "--all":
                show_all, rest = True, rest[1:]
            elif rest[0] == "--last" and len(rest) > 1 and rest[1].isdigit():
                last, rest = int(rest[1]), rest[2:]
            else:
                print(f"model_log.py: unknown option {rest[0]}", file=sys.stderr)
                return 64
        return show(argv[1], last, show_all)
    if len(argv) >= 2 and argv[0] == "diff":
        return diff(argv[1], argv[2:])
    print(__doc__, file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
