"""A stand-in server and two installs, for the launcher's dry-run tests.

The launcher asks `TinyTitanServer --catalog` which installs exist. A real answer
needs a release build and a downloaded model, so on a fresh checkout and in CI
these suites used to skip every test. The stand-in answers with one
mixture-of-experts model and one dense model, the only model both engines serve.
A dry run starts nothing, so the catalog is all the launcher needs from it.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "tools/server_launcher.sh"
MOE = "qwen3.6_35B_A3B_4-Bit"
DENSE = "qwen3.5_2B_4-Bit"

_box: pathlib.Path | None = None


def _install() -> pathlib.Path:
    """Build the stand-in once per test process."""
    global _box
    if _box is not None:
        return _box
    box = pathlib.Path(tempfile.mkdtemp(prefix="stowaway-launcher-stub-"))
    # Kept for the whole process: several suites and test classes share it.
    import atexit
    atexit.register(shutil.rmtree, box, ignore_errors=True)
    models = []
    for name, model_id, family, engines, size in (
            ("qwen3.6_35B_A3B_4Bit", MOE, "qwen36", "gpu", 19.5),
            ("qwen3.5_2B_4Bit", DENSE, "qwen3_5_dense", "gpu,cpu", 2.3)):
        path = box / "models" / name
        path.mkdir(parents=True)
        (path / "manifest.json").write_text("{}")
        (path / "verified-install.json").write_text("{}")
        models.append({"id": model_id, "name": name.removesuffix("_4Bit"),
                       "family": family, "quant": 4,
                       "backend": engines.split(",")[0], "engines": engines,
                       "path": str(path), "thinking": ["off", "on"], "thinking_on": "on",
                       "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                       "size_gb": size})
    (box / "catalog.json").write_text(json.dumps({"models": models}))
    server = box / "bin" / "TinyTitanServer"
    server.parent.mkdir()
    server.write_text('#!/bin/sh\n'
                      '[ "$1" = --catalog ] || { echo "the stand-in only lists models" >&2; exit 1; }\n'
                      f'cat "{box}/catalog.json"\n')
    server.chmod(0o755)
    _box = box
    return box


def environment(**extra: str) -> dict[str, str]:
    """This process's environment with the launcher pointed at the stand-in.

    Settings of the person running the tests that would change a default are
    removed.
    """
    box = _install()
    env = {k: v for k, v in os.environ.items()
           if k not in ("TINYTITAN_PORT", "TINYTITAN_LAUNCHER_ASSUME_TTY",
                        "TINYTITAN_THINKING_MODE", "TINYTITAN_CATALOG_JSON")}
    env.update(TINYTITAN_BIN_DIR=str(box / "bin"), TINYTITAN_MODELS_DIR=str(box / "models"),
               TINYTITAN_LAUNCHER_DRY_RUN="1", HOME=str(box / "home"))
    env.update(extra)
    return env


def run_launcher(*args: str, env: dict | None = None, stdin: str = "",
                 interactive: bool = False) -> subprocess.CompletedProcess[str]:
    """One dry run. `interactive` answers its questions from `stdin`."""
    full = environment(**(env or {}))
    if interactive:
        full["TINYTITAN_LAUNCHER_ASSUME_TTY"] = "1"
    return subprocess.run(["/bin/bash", str(LAUNCHER), "--dry-run", *args], input=stdin,
                          text=True, capture_output=True, check=False, env=full, timeout=120)
