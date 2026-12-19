"""Opt-in SIGUSR2 faulthandler stack dump registration for supervisor and rank processes."""
from __future__ import annotations

import faulthandler
import os
from pathlib import Path
import signal
from typing import Any

_STACK_FILE_HANDLES: list[Any] = []


def register_stack_dump_signal(dump_path: Path | str | None = None) -> Path | None:
    """Register SIGUSR2 -> faulthandler stack dump into a dedicated file without touching rank stdout."""
    sig = getattr(signal, "SIGUSR2", None)
    if sig is None:
        return None
    target = dump_path or os.environ.get("MESH_STACK_DUMP_FILE") or ""
    if not target:
        return None
    resolved = Path(target)
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        fh = resolved.open("a", encoding="utf-8", buffering=1)
        _STACK_FILE_HANDLES.append(fh)
        faulthandler.register(sig, file=fh, all_threads=True, chain=False)
        return resolved
    except (OSError, ValueError, RuntimeError):
        return None
