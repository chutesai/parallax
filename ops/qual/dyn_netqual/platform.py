"""Fail-fast platform checks. This module does not open a socket or a namespace."""

import os
import platform

from ops.qual.dyn_netqual.errors import PlanRejection


def observe() -> dict:
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "euid": os.geteuid(),
    }


def local_blockers(system: str, euid: int) -> list[str]:
    """Reasons this process must not change namespaces."""
    found = []
    if system != "Linux":
        found.append("platform-refused")
    if euid == 0:
        found.append("refusing-root")
    return found


def read_host_seal(path, topology_sha256: str) -> dict:
    """Read an owner host seal. A seal is not a resource budget and not a PASS."""
    if path is None:
        raise PlanRejection("absent", "host seal absent")
    raw_path = path if hasattr(path, "is_file") else None
    if raw_path is None or not raw_path.is_file():
        raise PlanRejection("absent", "host seal absent")
    import json
    try:
        document = json.loads(raw_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PlanRejection("malformed", "host seal is not JSON") from exc
    if not isinstance(document, dict):
        raise PlanRejection("malformed", "host seal must be an object")
    allowed = {"schema", "eligible_host_id", "topology_sha256", "allows_namespace"}
    if set(document) != allowed:
        raise PlanRejection("malformed", "host seal contains an invented field")
    if document.get("schema") != "dyn-netqual-host-seal-v1":
        raise PlanRejection("malformed", "host seal schema")
    host_id = document.get("eligible_host_id")
    if not isinstance(host_id, str) or not host_id or host_id != host_id.strip():
        raise PlanRejection("malformed", "eligible host id")
    digest = document.get("topology_sha256")
    if digest != topology_sha256:
        raise PlanRejection("stale", "host seal topology hash")
    if type(document.get("allows_namespace")) is not bool:
        raise PlanRejection("malformed", "allows_namespace")
    if document.get("t06_pass") is True or document.get("verdict") == "PASS":
        raise PlanRejection("refused", "host seal cannot accept T06")
    return {
        "eligible_host_id": host_id,
        "topology_sha256": digest,
        "allows_namespace": document["allows_namespace"],
        "namespaces_changed": False,
    }


def _digest(value, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise PlanRejection("malformed", label)
    return value


def read_artifact_seal(path, topology_sha256: str) -> dict:
    """Read an owner artifact pin. Digests are not a T06 PASS and not a budget."""
    if path is None or not hasattr(path, "is_file") or not path.is_file():
        raise PlanRejection("absent", "artifact seal absent")
    import json
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PlanRejection("malformed", "artifact seal is not JSON") from exc
    if not isinstance(document, dict):
        raise PlanRejection("malformed", "artifact seal must be an object")
    allowed = {
        "schema", "topology_sha256", "package_sha256", "run_object_sha256",
        "source_sha256", "pxp2p_sha256",
    }
    if set(document) != allowed:
        raise PlanRejection("malformed", "artifact seal contains an invented field")
    if document.get("schema") != "dyn-netqual-artifact-seal-v1":
        raise PlanRejection("malformed", "artifact seal schema")
    if document.get("topology_sha256") != topology_sha256:
        raise PlanRejection("stale", "artifact seal topology hash")
    if document.get("t06_pass") is True or document.get("verdict") == "PASS":
        raise PlanRejection("refused", "artifact seal cannot accept T06")
    return {
        "topology_sha256": topology_sha256,
        "package_sha256": _digest(document.get("package_sha256"), "package digest"),
        "run_object_sha256": _digest(document.get("run_object_sha256"), "run object digest"),
        "source_sha256": _digest(document.get("source_sha256"), "source digest"),
        "pxp2p_sha256": _digest(document.get("pxp2p_sha256"), "pxp2p digest"),
        "namespaces_changed": False,
    }
