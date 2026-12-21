#!/usr/bin/env python3
"""Check that the documentation points at things that exist.

    python3 tools/check_docs.py          # or: tools/lint.sh docs

Three checks over the files git tracks:

* a relative Markdown link names a file that exists;
* its #anchor is a heading in that file;
* a repository path written in prose or in a comment (docs/x.md, tools/y.py)
  exists. A path that lives only in history is fine when the same line, or one
  beside it, names the tag or branch that has it.

Golden prompts, the frozen perplexity text and the speed-check texts are model
input, not documentation, and are left alone.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from functools import lru_cache

FROZEN = ("benchmark/golden/", "benchmark/quality/corpus/", "tools/testdata/")
LINK = re.compile(r"\]\(([^)\s]+)\)")
PATH = re.compile(r"(?<![\w/.<-])((?:docs|tools|benchmark|sources|tests|ui/src)/[\w./+-]+"
                  r"\.(?:md|py|sh|swift|metal|json|txt|c|h|tsx?|jinja))\b")
IN_HISTORY = re.compile(r"upstream-5\.10|pre-cleanup-20|\bbranch\b|archive/")


def slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    heading = heading.replace("`", "").strip().lower()
    return re.sub(r"\s", "-", re.sub(r"[^\w\- ]", "", heading))


@lru_cache(maxsize=None)
def anchors(path: str) -> frozenset[str]:
    found, fenced, seen = set(), False, {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("```"):
                fenced = not fenced
            match = re.match(r"#{1,6}\s+(.*)", line)
            if match and not fenced:
                name = slug(match.group(1))
                count = seen.get(name, 0)
                seen[name] = count + 1
                found.add(name if count == 0 else f"{name}-{count}")
    return frozenset(found)


def problems(path: str) -> list[str]:
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().split("\n")
    except UnicodeDecodeError:
        return []
    out = []
    for number, line in enumerate(lines, 1):
        if path.endswith(".md"):
            for target in LINK.findall(line):
                if re.match(r"[a-z]+:", target):
                    continue
                name, _, anchor = target.partition("#")
                full = os.path.normpath(os.path.join(os.path.dirname(path), name)) if name else path
                if not os.path.exists(full):
                    out.append(f"{path}:{number}: broken link {target}")
                elif anchor and full.endswith(".md") and anchor not in anchors(full):
                    out.append(f"{path}:{number}: no such heading {target}")
        near = " ".join(lines[max(0, number - 3):number + 2])
        for match in PATH.finditer(line):
            if not os.path.exists(match.group(1)) and not IN_HISTORY.search(near):
                out.append(f"{path}:{number}: names {match.group(1)}, which does not exist")
    return out


def main() -> int:
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tracked = subprocess.run(["git", "ls-files"], text=True, capture_output=True,
                             check=True).stdout.splitlines()
    files = [f for f in tracked if os.path.isfile(f) and not f.startswith(FROZEN)]
    found = [line for f in files if f != "tools/check_docs.py" for line in problems(f)]
    print("\n".join(found) if found else f"ok ({len(files)} files)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
