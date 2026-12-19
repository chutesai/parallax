"""Numeric limits stay UNSEALED until verify_seal accepts the caller pin.

The envelope's root and clock are not authority. A JSON document that claims
SEALED is passed to verify_seal and its numbers are not copied. A verified
envelope that names another study does not keep the transaction limits
verify_plan installed.
"""

import json
from pathlib import Path

from ops.qual.dyn_hardware.errors import PlanRejection


def _pins(trusted_root, trust, accepted_crl_cid, head_time_unix_ms, crl_seq_floor) -> dict:
    crl_fields = (accepted_crl_cid, head_time_unix_ms, crl_seq_floor)
    if trust is not None:
        crl = "trust-store"
    elif all(item is not None for item in crl_fields):
        crl = "caller-pin"
    elif any(item is not None for item in crl_fields):
        crl = "partial"
    else:
        crl = "absent"
    return {
        "trusted_root": "caller" if trusted_root is not None else "absent",
        "envelope_root_used": False,
        "crl": crl,
    }


def assess_envelope(
    envelope: bytes,
    *,
    trusted_root: bytes | None = None,
    trust=None,
    accepted_crl_cid: bytes | None = None,
    head_time_unix_ms: int | None = None,
    crl_seq_floor: int | None = None,
    now_ms: int | None = None,
    package_digest: bytes | None = None,
) -> dict:
    """Call verify_seal. Limits are copied only when verified is true."""
    from ops.fleet.artifacts import verify_seal

    pins = _pins(trusted_root, trust, accepted_crl_cid, head_time_unix_ms, crl_seq_floor)
    result = verify_seal(
        envelope,
        now_ms,
        trusted_root=trusted_root,
        trust=trust,
        accepted_crl_cid=accepted_crl_cid,
        head_time_unix_ms=head_time_unix_ms,
        crl_seq_floor=crl_seq_floor,
        package_digest=package_digest,
    )
    verified = isinstance(result, dict) and result.get("verified") is True
    limits = result.get("limits") if verified and isinstance(result, dict) else "UNSEALED"
    return {
        "called": True,
        "function": "ops.fleet.artifacts.verify_seal",
        "verified": verified,
        "limits_copied": verified,
        "limits": limits if verified else "UNSEALED",
        "shape": result.get("shape") if verified and isinstance(result, dict) else None,
        "classes": result.get("classes") if verified and isinstance(result, dict) else None,
        "run_object_sha256": result.get("run_object_sha256") if verified and isinstance(result, dict) else None,
        "package_sha256": result.get("package_sha256") if verified and isinstance(result, dict) else None,
        "probed_device": False,
        "hardware_pass": False,
        **pins,
    }


def _study_match(seal: dict, *, expected_shape, expected_classes, expected_run_sha) -> tuple[bool, str]:
    """A verified envelope applies only to this study's shape, classes, and run."""
    if seal.get("verified") is not True:
        return False, "verify_seal did not accept the caller pin"
    if expected_shape is None or seal.get("shape") != expected_shape:
        return False, "verified seal shape differs from the study"
    got = seal.get("classes")
    if type(got) is not list or not expected_classes or set(got) != set(expected_classes):
        return False, "verified seal classes differ from the study"
    sealed_run = seal.get("run_object_sha256")
    if type(expected_run_sha) is not str or sealed_run != expected_run_sha:
        return False, "verified seal run object differs from the study"
    return True, "verify_seal accepted the caller pin for this study"


def _public_seal(seal: dict, *, copy_limits: bool) -> dict:
    public = dict(seal)
    if not copy_limits:
        public["limits"] = "UNSEALED"
        public["limits_copied"] = False
    return public


def _txn_limit_tables() -> tuple:
    """The four process registries genesis.verify_plan installs through seal_limits."""
    from mesh.control import txn as txn

    return (
        txn._SEALED_MAX_OPS,
        txn._SEALED_REPLAY_WINDOW,
        txn._SEALED_BYTES,
        txn._SEALED_HEAD_WINDOW,
    )


def _txn_limit_snapshot() -> tuple:
    return tuple(dict(table) for table in _txn_limit_tables())


def _txn_limit_restore(snap: tuple) -> None:
    """Put back the pre-call registries. seal_limits can only lower a cap."""
    for table, previous in zip(_txn_limit_tables(), snap):
        table.clear()
        table.update(previous)


def read_bounds(
    path: str | None,
    *,
    trusted_root: bytes | None = None,
    trust=None,
    accepted_crl_cid: bytes | None = None,
    head_time_unix_ms: int | None = None,
    crl_seq_floor: int | None = None,
    now_ms: int | None = None,
    package_digest: bytes | None = None,
    expected_shape: str | None = None,
    expected_classes: tuple | list = (),
    expected_run_sha: str | None = None,
) -> dict:
    """Read a bounds path, if any, and always consult verify_seal."""
    absent_probe = assess_envelope(
        b'{"status":"SEALED"}',
        trusted_root=trusted_root,
        trust=trust,
        accepted_crl_cid=accepted_crl_cid,
        head_time_unix_ms=head_time_unix_ms,
        crl_seq_floor=crl_seq_floor,
        now_ms=now_ms,
        package_digest=None,
    )
    if path is None:
        return {
            "status": "UNSEALED",
            "verified": False,
            "reason": "bounds input absent",
            "limits_copied": False,
            "probed_device": False,
            "seal": absent_probe,
        }
    file = Path(path)
    if not file.is_file():
        return {
            "status": "ABSENT",
            "verified": False,
            "reason": "bounds path missing",
            "limits_copied": False,
            "probed_device": False,
            "seal": absent_probe,
        }
    try:
        raw = file.read_bytes()
    except OSError as exc:
        raise PlanRejection("malformed", "bounds file is not readable") from exc
    # verify_seal keeps process limits when the envelope signature checks out.
    # Study pins are applied after that call, so a mismatch must restore them.
    prior_limits = _txn_limit_snapshot()
    retain_limits = False
    try:
        seal = assess_envelope(
            raw,
            trusted_root=trusted_root,
            trust=trust,
            accepted_crl_cid=accepted_crl_cid,
            head_time_unix_ms=head_time_unix_ms,
            crl_seq_floor=crl_seq_floor,
            now_ms=now_ms,
            package_digest=package_digest,
        )
        claimed = None
        if raw.lstrip().startswith((b"{", b"[")):
            try:
                document = json.loads(raw.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise PlanRejection("malformed", "bounds file is not utf-8 json") from exc
            if not isinstance(document, dict):
                raise PlanRejection("malformed", "bounds file must be a JSON object")
            status = document.get("status")
            claimed = status if isinstance(status, str) else None
        applies, reason = _study_match(
            seal, expected_shape=expected_shape, expected_classes=expected_classes, expected_run_sha=expected_run_sha,
        )
        if not applies:
            return {
                "status": "UNSEALED",
                "claimed_status": claimed,
                "verified": False,
                "reason": reason,
                "limits_copied": False,
                "probed_device": False,
                "seal": _public_seal(seal, copy_limits=False),
            }
        sealed = {
            "status": "SEALED",
            "claimed_status": claimed,
            "verified": True,
            "reason": reason,
            "limits_copied": True,
            "limits": seal["limits"],
            "shape": seal["shape"],
            "classes": seal["classes"],
            "run_object_sha256": seal["run_object_sha256"],
            "package_sha256": seal["package_sha256"],
            "probed_device": False,
            "seal": seal,
        }
        retain_limits = True
        return sealed
    finally:
        if not retain_limits:
            _txn_limit_restore(prior_limits)
