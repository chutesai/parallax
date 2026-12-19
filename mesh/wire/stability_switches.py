"""Runtime kill switches for stability mitigations (default ON, logged at start).

Every switch uses the ``MESH_`` prefix so it is forwarded automatically across
hosts by the ``MESH_`` prefix forwarding rule.
"""
from __future__ import annotations

import logging
import os
import socket
from collections.abc import Mapping

_log = logging.getLogger(__name__)
_BOOL_FALSE_VALUES = frozenset(("0", "false", "no", "off"))

STABILITY_SWITCH_NAMES = (
    "MESH_CANON_SIGN_SERIALIZE",
    "MESH_TRANSIENT_REFUSAL_RETRY",
    "MESH_RANK_BRIDGE_RETRY_LIMIT",
    "MESH_NATIVE_BATCH_DEADLINE_S",
    "MESH_HOST_TURN_TRANSIENT_BUDGET_S",
    "MESH_GRANT_PREDECESSOR_MAX_STALL_S",
    "MESH_UNFENCED_AUTH_RETRY_S",
    "MESH_RENEWAL_STALE_HEAD_GRACE",
)

_SIGN_SERIALIZE_LOGGED = False
_TRANSIENT_RETRY_LOGGED = False
_UNFENCED_AUTH_RETRY_LOGGED = False
_RENEWAL_STALE_HEAD_GRACE_LOGGED = False
_DEFAULT_UNFENCED_AUTH_RETRY_S = 90.0


def _parse_bool_default_on(raw: object) -> tuple[bool, str]:
    text = str(raw).strip().lower()
    return (text not in _BOOL_FALSE_VALUES), text


def canon_sign_serialize_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Kill switch for SignCanonHttp client/provider serialization (default ON)."""
    global _SIGN_SERIALIZE_LOGGED
    raw_val = os.environ.get("MESH_CANON_SIGN_SERIALIZE", "1") if environ is None else environ.get("MESH_CANON_SIGN_SERIALIZE", "1")
    enabled, raw = _parse_bool_default_on(raw_val)
    if environ is None and not _SIGN_SERIALIZE_LOGGED:
        _SIGN_SERIALIZE_LOGGED = True
        _log.info("CANON_SIGN_SERIALIZE enabled=%d env=%r", int(enabled), raw)
    return enabled


def transient_refusal_retry_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Kill switch for 36544983b transient refusal reclassifications (default ON)."""
    global _TRANSIENT_RETRY_LOGGED
    raw_val = os.environ.get("MESH_TRANSIENT_REFUSAL_RETRY", "1") if environ is None else environ.get("MESH_TRANSIENT_REFUSAL_RETRY", "1")
    enabled, raw = _parse_bool_default_on(raw_val)
    if environ is None and not _TRANSIENT_RETRY_LOGGED:
        _TRANSIENT_RETRY_LOGGED = True
        _log.info("TRANSIENT_REFUSAL_RETRY enabled=%d env=%r", int(enabled), raw)
    return enabled


def unfenced_auth_retry_s(environ: Mapping[str, str] | None = None) -> float:
    """Bounded retry window (seconds) for unfenced transient REFUSED_AUTH (default 90.0s; 0 disables)."""
    global _UNFENCED_AUTH_RETRY_LOGGED
    raw = (
        os.environ.get("MESH_UNFENCED_AUTH_RETRY_S", "").strip()
        if environ is None
        else str(environ.get("MESH_UNFENCED_AUTH_RETRY_S", "")).strip()
    )
    budget = _DEFAULT_UNFENCED_AUTH_RETRY_S
    if raw:
        try:
            budget = max(0.0, float(raw))
        except ValueError:
            budget = _DEFAULT_UNFENCED_AUTH_RETRY_S
    if environ is None and not _UNFENCED_AUTH_RETRY_LOGGED:
        _UNFENCED_AUTH_RETRY_LOGGED = True
        _log.info("UNFENCED_AUTH_RETRY budget_s=%.1f env=%r", budget, raw or str(_DEFAULT_UNFENCED_AUTH_RETRY_S))
    return budget


def renewal_stale_head_grace_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Kill switch for bounded relay-side lease renewal under head age in (T_hb_max, T_stale] (default ON)."""
    global _RENEWAL_STALE_HEAD_GRACE_LOGGED
    raw_val = (
        os.environ.get("MESH_RENEWAL_STALE_HEAD_GRACE", "1")
        if environ is None
        else environ.get("MESH_RENEWAL_STALE_HEAD_GRACE", "1")
    )
    enabled, raw = _parse_bool_default_on(raw_val)
    if environ is None and not _RENEWAL_STALE_HEAD_GRACE_LOGGED:
        _RENEWAL_STALE_HEAD_GRACE_LOGGED = True
        _log.info("RENEWAL_STALE_HEAD_GRACE enabled=%d env=%r", int(enabled), raw)
    return enabled


def effective_stability_switches(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Compute effective runtime values for every stability switch."""
    env = os.environ if environ is None else environ
    sign_on, _ = _parse_bool_default_on(env.get("MESH_CANON_SIGN_SERIALIZE", "1"))
    retry_on, _ = _parse_bool_default_on(env.get("MESH_TRANSIENT_REFUSAL_RETRY", "1"))
    bridge_on, _ = _parse_bool_default_on(env.get("MESH_RANK_BRIDGE_RETRY_LIMIT", "1"))
    grace_on, _ = _parse_bool_default_on(env.get("MESH_RENEWAL_STALE_HEAD_GRACE", "1"))
    batch_raw = str(env.get("MESH_NATIVE_BATCH_DEADLINE_S", "")).strip() or "auto"
    host_budget = str(env.get("MESH_HOST_TURN_TRANSIENT_BUDGET_S", "")).strip() or "3600.0"
    pred_stall = str(env.get("MESH_GRANT_PREDECESSOR_MAX_STALL_S", "")).strip() or "600.0"
    unfenced_auth = str(env.get("MESH_UNFENCED_AUTH_RETRY_S", "")).strip() or f"{_DEFAULT_UNFENCED_AUTH_RETRY_S:.1f}"
    return {
        "MESH_CANON_SIGN_SERIALIZE": "1" if sign_on else "0",
        "MESH_TRANSIENT_REFUSAL_RETRY": "1" if retry_on else "0",
        "MESH_RANK_BRIDGE_RETRY_LIMIT": "1" if bridge_on else "0",
        "MESH_NATIVE_BATCH_DEADLINE_S": batch_raw,
        "MESH_HOST_TURN_TRANSIENT_BUDGET_S": host_budget,
        "MESH_GRANT_PREDECESSOR_MAX_STALL_S": pred_stall,
        "MESH_UNFENCED_AUTH_RETRY_S": unfenced_auth,
        "MESH_RENEWAL_STALE_HEAD_GRACE": "1" if grace_on else "0",
    }


def format_stability_switches(environ: Mapping[str, str] | None = None, *, host: str | None = None) -> str:
    """Format one single-line startup log entry listing effective stability switch values."""
    env = os.environ if environ is None else environ
    resolved_host = (host if host is not None else str(env.get("NODE_NAME", "")).strip()) or socket.gethostname()
    resolved_host = "_".join(resolved_host.split()) or socket.gethostname()
    eff = effective_stability_switches(env)
    pairs = " ".join(f"{k}={eff[k]}" for k in STABILITY_SWITCH_NAMES)
    return f"STABILITY_SWITCHES host={resolved_host} {pairs}"
