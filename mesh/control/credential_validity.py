"""Signed launch credential-validity policy for RunObject v2 and ops/launch/fine3.

Protocol maximum lifetimes in ``mesh/identity`` (and mirrored in ``pxp2p``):
- ``control-service-cert`` / ``operator-cert``: 180 days (``mesh/identity/certificates.py:187``,
  ``mesh/control/genesis.py:52``, ``pxp2p/src/parallax_trust.rs:313,391,2232``).
- ``role-cert``: 30 days (``mesh/identity/certificates.py:187``,
  ``pxp2p/src/parallax_trust.rs:318``).
- ``join-token``: 30 days (``mesh/identity/credentials.py:24``,
  ``pxp2p/src/parallax_trust.rs:862``).
- ``owner-capability-evidence`` / ``native-benchmark-result``: schema requires
  ``not_before_unix_ms < expiry_unix_ms`` (``mesh/control/schema.py:2013,2751``), bounded
  by the qualifier ``operator-cert`` (180 days); launch policy caps qualification at 30 days.
- NAS tile exporter ``valid_until_unix_ms``: ``mesh/data/nas_stream.py:158`` requires
  ``valid_until_unix_ms > now_ms`` with no hard numeric upper bound; launch policy caps at 30 days.
"""
from __future__ import annotations

from typing import Mapping

from mesh.identity.certificates import DAY
from mesh.wire.status import DynError, DynStatus

MAX_CERT_TTL_MS = 180 * DAY
MAX_ROLE_TTL_MS = 30 * DAY
MAX_QUALIFICATION_TTL_MS = 30 * DAY
MAX_JOIN_TOKEN_TTL_MS = 30 * DAY
MAX_NAS_EXPORTER_TTL_MS = 30 * DAY

VALIDITY_CAPS_MS: dict[str, int] = {
    "cert_ttl_ms": MAX_CERT_TTL_MS,
    "role_ttl_ms": MAX_ROLE_TTL_MS,
    "qualification_ttl_ms": MAX_QUALIFICATION_TTL_MS,
    "join_token_ttl_ms": MAX_JOIN_TOKEN_TTL_MS,
    "nas_exporter_ttl_ms": MAX_NAS_EXPORTER_TTL_MS,
}

REQUIRED_KEYS = ("v",) + tuple(VALIDITY_CAPS_MS.keys())

PRODUCTION_DEFAULTS: dict[str, int] = {
    "v": 1,
    "cert_ttl_ms": MAX_CERT_TTL_MS,
    "role_ttl_ms": MAX_ROLE_TTL_MS,
    "qualification_ttl_ms": MAX_QUALIFICATION_TTL_MS,
    "join_token_ttl_ms": MAX_JOIN_TOKEN_TTL_MS,
    "nas_exporter_ttl_ms": MAX_NAS_EXPORTER_TTL_MS,
}

ACCEPTANCE_DEFAULTS: dict[str, int] = {
    "v": 1,
    "cert_ttl_ms": DAY,
    "role_ttl_ms": DAY,
    "qualification_ttl_ms": DAY,
    "join_token_ttl_ms": DAY,
    "nas_exporter_ttl_ms": DAY,
}


def _reject(msg: str) -> DynError:
    return DynError(DynStatus.RECORD_REJECTED, msg)


def validate_config(cfg: Mapping[str, object]) -> dict[str, int]:
    """Validate a ``credential_validity`` map against protocol caps."""
    if not isinstance(cfg, Mapping):
        raise _reject("credential_validity must be a mapping")
    keys = set(cfg.keys())
    expected = set(REQUIRED_KEYS)
    unknown = keys - expected
    if unknown:
        raise _reject(f"unknown credential_validity fields: {sorted(unknown)}")
    missing = expected - keys
    if missing:
        raise _reject(f"missing credential_validity fields: {sorted(missing)}")
    if type(cfg["v"]) is not int or cfg["v"] != 1:
        raise _reject("credential_validity.v must be 1")
    out: dict[str, int] = {"v": 1}
    for field, cap in VALIDITY_CAPS_MS.items():
        val = cfg[field]
        if type(val) is not int or val <= 0 or val > cap:
            raise _reject(f"credential_validity.{field} must be in 1..{cap}, got {val!r}")
        out[field] = val
    for delegated in ("role_ttl_ms", "qualification_ttl_ms", "join_token_ttl_ms"):
        if out[delegated] > out["cert_ttl_ms"]:
            raise _reject(
                f"credential_validity.{delegated} ({out[delegated]}) exceeds cert_ttl_ms ({out['cert_ttl_ms']})"
            )
    return out


def optional(run: Mapping[str, object] | None) -> dict[str, int] | None:
    """Validate ``run['credential_validity']`` when present, returning None if absent."""
    if not isinstance(run, Mapping) or "credential_validity" not in run or run["credential_validity"] is None:
        return None
    return validate_config(run["credential_validity"])


def extract_from_template(template: Mapping[str, object]) -> dict[str, int]:
    """Extract and validate ``credential_validity`` from a launch template JSON."""
    raw = template.get("credential_validity")
    if raw is not None:
        if not isinstance(raw, Mapping):
            raise _reject("template credential_validity must be a mapping")
        cleaned = {k: v for k, v in raw.items() if not str(k).startswith("_")}
        return validate_config(cleaned)
    if bool(template.get("production_eligible")):
        return dict(PRODUCTION_DEFAULTS)
    return dict(ACCEPTANCE_DEFAULTS)


def skew_back_ms(cfg: Mapping[str, int], default_skew_ms: int = 60_000) -> int:
    """Choose a safe backdate window for ``not_before_unix_ms`` that never consumes short test TTLs."""
    validated = validate_config(cfg)
    min_ttl = min(validated[k] for k in VALIDITY_CAPS_MS)
    return min(int(default_skew_ms), max(1_000, min_ttl // 4))


def window_for(now_ms: int, cfg: Mapping[str, int], field: str) -> tuple[int, int]:
    """Return ``(not_before_unix_ms, not_after_unix_ms)`` with exact lifetime ``cfg[field] <= cap``."""
    validated = validate_config(cfg)
    if field not in VALIDITY_CAPS_MS:
        raise _reject(f"unknown credential_validity field: {field!r}")
    not_before = int(now_ms) - skew_back_ms(validated)
    ttl = validated[field]
    return not_before, not_before + ttl
