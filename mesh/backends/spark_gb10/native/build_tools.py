"""Locate the build tool the just-in-time native extensions need, before they need it.

torch's extension loader runs ``ninja`` on the first load in every process, even
when the compiled library is already cached.  Learners often run from a thin
interpreter environment whose packages live in another environment; the
``ninja`` program then sits in that other environment's ``bin`` directory, which
is not on PATH.  A learner must not find that out on its first training step,
after it has been admitted and has downloaded its initial checkpoint.

Standard library only: this file is also run directly as a script by the join
command's preflight, so it must not import torch or the surrounding package.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import sys


def _ninja_package_dir() -> Path | None:
    """Directory of the importable ``ninja`` package, if there is one."""
    try:
        spec = importlib.util.find_spec("ninja")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).resolve().parent


def _candidate_dirs() -> list[Path]:
    out: list[Path] = [Path(sys.prefix) / "bin"]
    pkg = _ninja_package_dir()
    if pkg is not None:
        # Wheels that carry the program inside the package.
        out.append(pkg / "data" / "bin")
        # Wheels that install it as a script: <env>/lib/pythonX.Y/site-packages/ninja -> <env>/bin
        if len(pkg.parents) >= 4:
            out.append(pkg.parents[3] / "bin")
    return out


def ensure_ninja_on_path() -> str:
    """Return the path of a usable ``ninja``, adding its directory to PATH if needed.

    Raises RuntimeError with the searched locations when there is none.
    """
    if os.environ.get("MESH_RELEASE_DIR"):
        # a packaged learner loads the release's compiled kernels and has no build tool
        return ""
    found = shutil.which("ninja")
    if found:
        return found
    searched = []
    for cand in _candidate_dirs():
        searched.append(str(cand))
        exe = cand / "ninja"
        if exe.is_file() and os.access(exe, os.X_OK):
            parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
            if str(cand) not in parts:
                os.environ["PATH"] = os.pathsep.join([str(cand), *parts])
            return str(exe)
    raise RuntimeError(
        "ninja not found: the native extensions cannot be loaded. Searched PATH and "
        + ", ".join(searched)
        + ". Install ninja or put its directory on PATH before starting a learner."
    )


if __name__ == "__main__":
    try:
        print(ensure_ninja_on_path())
    except RuntimeError as exc:
        print(f"RuntimeError: {exc}", file=sys.stderr)
        raise SystemExit(1)
