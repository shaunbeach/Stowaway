"""The file names a checkpoint's index may name.

`model.safetensors.index.json` comes from the repository being converted, and
the converters download to `work / <shard name>`, truncate what is there and
delete it afterwards. A name like `../../notes.txt` would do all of that to a
file outside the work folder, so every converter passes its index through
`checked_index` before it builds a path. The Swift importer refuses such names
itself.
"""
from __future__ import annotations

import re

# One path component, not hidden: no separator, no `..`, nothing curl or a
# shell would read as an option.
_SHARD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._+-]*\.safetensors")


def bad_shard_names(index: object) -> list[str]:
    """The names in an index's `weight_map` that are not plain shard files."""
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        return []
    return sorted({repr(s) for s in weight_map.values()
                   if not (isinstance(s, str) and _SHARD.fullmatch(s))})


def checked_index(index: dict) -> dict:
    """`index` itself, or exit naming the shard that is not a plain file name."""
    bad = bad_shard_names(index)
    if bad:
        raise SystemExit(f"refusing this checkpoint: its index names {len(bad)} shard(s) that "
                         f"are not plain .safetensors file names, e.g. {bad[0]}")
    return index
