"""Negative evidence gate. A complete shape still leaves T06 open."""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path

from ops.qual.dyn_netqual.copyplan import CLOSURE_GAPS, binding_failures
from ops.qual.dyn_netqual.topology import cleanup_sequence, namespace_ids

_FORBIDDEN = ("ByteReplicas", "FixtureProbe", "SinkSidecar", "loopback")


def _load(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"_malformed": True}


def _loopback_text(value) -> bool:
    if not isinstance(value, str):
        return False
    text = value.split("%", 1)[0].strip("[]")
    if text in {"localhost", "::1", "::"} or text.startswith("127."):
        return True
    try:
        parsed = ipaddress.ip_address(text)
    except ValueError:
        return False
    return parsed.is_loopback or parsed.is_unspecified


def _object(body, type_code: str):
    """A JSON list or scalar is a structured failure. It is not indexed."""
    if not isinstance(body, dict):
        return None, [type_code]
    return body, []


def assess(path, doc: dict) -> dict:
    gaps = list(CLOSURE_GAPS)
    if path is None:
        return {
            "binding_failures": [
                "namespace-evidence-absent",
                "nat-evidence-absent",
                "probe-evidence-absent",
                "copy-evidence-absent",
                "cleanup-evidence-absent",
            ],
            "closure_gaps": gaps,
        }
    root = Path(path)
    failures = []
    failures.extend(_namespace(_load(root / "namespace.json"), doc))
    failures.extend(_nat(_load(root / "nat.json"), doc))
    failures.extend(_probe(_load(root / "probe.json"), doc))
    copy = _load(root / "copy.json")
    if copy is None:
        failures.append("copy-evidence-absent")
    elif not isinstance(copy, dict):
        failures.append("copy-evidence-type")
    elif copy.get("_malformed"):
        failures.append("copy-evidence-malformed")
    else:
        failures.extend(binding_failures(copy))
    failures.extend(_cleanup(_load(root / "cleanup.json"), doc))
    return {"binding_failures": failures, "closure_gaps": gaps}


def _namespace(body, doc: dict) -> list[str]:
    if body is None:
        return ["namespace-evidence-absent"]
    body, failed = _object(body, "namespace-evidence-type")
    if failed:
        return failed
    if body.get("_malformed") or body.get("ids") != namespace_ids(doc):
        return ["namespace-evidence"]
    if body.get("platform") != "linux":
        return ["namespace-platform"]
    return []


def _localhost_claim(body: dict) -> bool:
    if body.get("loopback") is not False or body.get("per_namespace_localhost") is True:
        return True
    for key in ("masquerade", "transport_source", "observed_source"):
        if _loopback_text(body.get(key)):
            return True
    rows = body.get("namespace_results")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("source", "observed", "endpoint"):
                if _loopback_text(row.get(key)):
                    return True
    return False


def _nat(body, doc: dict) -> list[str]:
    if body is None:
        return ["nat-evidence-absent"]
    body, failed = _object(body, "nat-evidence-type")
    if failed:
        return failed
    if body.get("_malformed"):
        return ["nat-evidence"]
    failures = []
    participants = [row["id"] for row in doc["participants"]]
    if body.get("kind") != "shared-snat" or body.get("masquerade") != doc["nat"]["masquerade"]:
        failures.append("nat-evidence")
    if body.get("participants") != participants or body.get("transport_source") != doc["nat"]["masquerade"]:
        failures.append("nat-source")
    if _localhost_claim(body):
        failures.append("nat-loopback")
    return failures


def _probe(body, doc: dict) -> list[str]:
    if body is None:
        return ["probe-evidence-absent"]
    body, failed = _object(body, "probe-evidence-type")
    if failed:
        return failed
    if body.get("_malformed"):
        return ["probe-evidence"]
    producer = body.get("producer")
    if not isinstance(producer, str) or any(token in producer for token in _FORBIDDEN):
        return ["probe-producer-forbidden"]
    failures = []
    relays = {row["id"]: row for row in doc["relays"]}
    candidate = relays.get(doc["autonat"]["candidate"])
    witness_ids = doc["autonat"]["witnesses"]
    if candidate is None or body.get("candidate") != candidate["id"]:
        failures.append("probe-candidate")
    if body.get("autonat") != "public":
        failures.append("autonat")
    if body.get("role") != "relay" or body.get("peer_id_hex") != candidate["peer_id_hex"]:
        failures.append("probe-peer")
    if body.get("witnesses") != witness_ids:
        failures.append("probe-witnesses")
    if _localhost_claim(body):
        failures.append("probe-loopback")
    observations = body.get("observations")
    if not isinstance(observations, list):
        failures.append("probe-observations")
        return failures
    from mesh.control.relay_sessions import PROBE_FRESH_MS

    now = body.get("now_ms")
    if type(now) is not int:
        failures.append("probe-stale")
        return failures
    seen = []
    for row in observations:
        if not isinstance(row, dict):
            failures.append("probe-observations")
            return failures
        endpoint = row.get("endpoint")
        expect = f"{candidate['listen']}:{candidate['port']}"
        if not isinstance(endpoint, str) or _loopback_text(endpoint.split(":", 1)[0]) or _loopback_text(endpoint):
            failures.append("probe-loopback")
        if endpoint != expect:
            failures.append("probe-endpoint")
        if row.get("ok") is not True or row.get("witness") not in witness_ids:
            failures.append("probe-observations")
        observed = row.get("observed_unix_ms")
        if type(observed) is not int or observed > now or now - observed > PROBE_FRESH_MS:
            failures.append("probe-stale")
        seen.append(row.get("witness"))
    if sorted(seen) != sorted(witness_ids):
        failures.append("probe-witnesses")
    return failures


def _cleanup(body, doc: dict) -> list[str]:
    if body is None:
        return ["cleanup-evidence-absent"]
    body, failed = _object(body, "cleanup-evidence-type")
    if failed:
        return failed
    if body.get("_malformed"):
        return ["cleanup-evidence"]
    expected = cleanup_sequence(doc)
    steps = body.get("steps")
    if not isinstance(steps, list):
        return ["cleanup-evidence"]
    got = []
    failures = []
    for row in steps:
        if not isinstance(row, dict) or row.get("status") != "removed" or not isinstance(row.get("id"), str):
            failures.append("cleanup-status")
            continue
        got.append(row["id"])
    if got != expected:
        failures.append("cleanup-exact")
    if body.get("leftover") != []:
        failures.append("cleanup-leftover")
    return failures
