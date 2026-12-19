"""Cheap O(size) update guards, robust aggregation, reputation, and validation.

All components are gated behind the single sealed RunObject parameter block
`update_guards` (`mesh.control.update_guards`). When absent or `enabled=False`,
no guard logic runs and syncer/owner behavior is bit-identical to `the main lane`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GuardVerdict:
    ok: bool
    reason: str = ""
    weight_scale: float = 1.0
    norm_clip_scale: float = 1.0
    effective_norm: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def allow(
        cls,
        *,
        weight_scale: float = 1.0,
        norm_clip_scale: float = 1.0,
        effective_norm: float = 0.0,
        details: dict[str, Any] | None = None,
    ) -> "GuardVerdict":
        return cls(
            ok=True,
            reason="",
            weight_scale=float(weight_scale),
            norm_clip_scale=float(norm_clip_scale),
            effective_norm=float(effective_norm),
            details=dict(details or {}),
        )

    @classmethod
    def reject(cls, reason: str, *, details: dict[str, Any] | None = None) -> "GuardVerdict":
        return cls(ok=False, reason=str(reason), details=dict(details or {}))
