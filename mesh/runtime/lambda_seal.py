"""Lambda-run seal gate (LAMBDA_PLAN.md).

``MESH_LAMBDA_SEAL=1`` marks a process as running under the lambda seal. Every
lambda-only refusal or sealed behaviour is keyed on :func:`lambda_seal_active`,
so with the key unset (the default) every code path is the legacy one,
bitwise identical.
"""

from __future__ import annotations

import os

ENV_LAMBDA_SEAL = "MESH_LAMBDA_SEAL"


def lambda_seal_active() -> bool:
    """True iff ``MESH_LAMBDA_SEAL`` is ``"1"``; any other non-empty value is refused."""
    raw = os.environ.get(ENV_LAMBDA_SEAL, "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        if "MESH_PREFLIGHT_SCRATCH" in os.environ and os.environ["MESH_PREFLIGHT_SCRATCH"] != "1":
            raise LambdaSealRefusal("lambda seal requires MESH_PREFLIGHT_SCRATCH=1 when present")
        if "MESH_LR_SCHEDULE_MARK_SCALE" in os.environ and os.environ.get("MESH_PREFLIGHT_SCRATCH") != "1":
            raise LambdaSealRefusal("MESH_LR_SCHEDULE_MARK_SCALE requires MESH_PREFLIGHT_SCRATCH=1")
        return True
    raise ValueError(f"{ENV_LAMBDA_SEAL} must be 0 or 1, got {raw!r}")


class LambdaSealRefusal(ValueError):
    """A configuration or live control the lambda seal forbids."""
