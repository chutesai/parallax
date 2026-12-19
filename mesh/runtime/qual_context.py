"""Qualification-only knobs (Review round 7 P2, 2026-09-14).

The CPU qualification soak (ops/qual/soak_fleet.py) drives a few faults and
layouts through MESH_QUAL_* environment knobs. They must never act under a
production launch: every knob is read through :func:`qual_knob`, which honours
it only when the soak's explicit context ``MESH_QUAL_CONTEXT=1`` is present and
REFUSES loudly (SystemExit at startup, never a silent ignore) when a knob is
set without it -- a stray ``MESH_QUAL_ADAPTER_RESET_ONCE=0:0`` in a production
wrapper used to reset an adapter head on rank 0 at step 0.
"""
from __future__ import annotations

import os

QUAL_CONTEXT_ENV = "MESH_QUAL_CONTEXT"
QUAL_KNOBS = (
    "MESH_QUAL_ADAPTER_RESET_ONCE",
    "MESH_QUAL_LEGACY_OPTIMIZER_GROUPS",
    "MESH_QUAL_FOLD_TAIL_FAULT_ONCE",
)


def qual_context_active(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get(QUAL_CONTEXT_ENV, "")).strip() == "1"


def _knob_is_set(value: str | None) -> bool:
    return value is not None and value.strip() not in ("", "0")


def qual_knob(name: str, environ=None) -> str:
    """The knob's value (\"\" when unset or the context is absent and the knob
    is unset). A knob that is SET without ``MESH_QUAL_CONTEXT=1`` refuses."""
    env = os.environ if environ is None else environ
    value = env.get(name, "")
    if not _knob_is_set(value):
        return ""
    if not qual_context_active(env):
        raise SystemExit(
            f"{name}={value!r} is a qualification-only knob (ops/qual/soak_fleet.py) and "
            f"{QUAL_CONTEXT_ENV}=1 is not set: refusing to start under what looks like a "
            "production launch (unset the knob, or run it through the qualification soak)"
        )
    return value.strip()


def refuse_stray_qual_knobs(environ=None) -> list[str]:
    """Startup sweep: every set MESH_QUAL_* knob without the context refuses; returns the
    knobs honoured (context present)."""
    env = os.environ if environ is None else environ
    return [name for name in QUAL_KNOBS if qual_knob(name, env)]
