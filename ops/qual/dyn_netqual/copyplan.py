"""Source-to-relay copy and repair checks. Fixture bytes and a dial do not pass."""

from __future__ import annotations

ALLOWED_PRODUCER = "mesh.control.services.placement.Placement.prepare"
FORBIDDEN = ("ByteReplicas", "FixtureProbe", "SinkSidecar", "loopback")
CLOSURE_GAPS = (
    "artifact-seal-absent",
    "linux-execution-pending",
    "mover-live-absent",
    "native-linux-dial-pending",
    "owner-host-absent",
)


def contract_bounds() -> dict:
    from mesh.control.relay_sessions import PROBE_FRESH_MS
    from mesh.control.services.placement import COPY_DEADLINE_MS, CUT_DEADLINE_MS

    return {
        "label": "needs seal",
        "is_numeric_resource_seal": False,
        "host_cpu": "UNSEALED",
        "host_memory": "UNSEALED",
        "host_disk": "UNSEALED",
        "txn_budget": "UNSEALED",
        "recovery_budget": "UNSEALED",
        "contract_copy_deadline_ms": COPY_DEADLINE_MS,
        "contract_cut_deadline_ms": CUT_DEADLINE_MS,
        "contract_probe_fresh_ms": PROBE_FRESH_MS,
        "cited_from": [
            "mesh.control.services.placement.COPY_DEADLINE_MS",
            "mesh.control.services.placement.CUT_DEADLINE_MS",
            "mesh.control.relay_sessions.PROBE_FRESH_MS",
        ],
    }


def payload_binding(snapshot: bytes, delta: bytes) -> dict:
    """Digests of snapshot || delta. This does not create a receipt or a PASS."""
    from mesh.control.services.placement import attested_bytes
    from mesh.wire.ids import cid, sha256

    payload = attested_bytes(snapshot, delta)
    return {
        "snapshot_hex": snapshot.hex(),
        "delta_hex": delta.hex(),
        "byte_count": len(payload),
        "snapshot_sha256": sha256(snapshot).hex(),
        "delta_sha256": sha256(delta).hex(),
        "payload_sha256": sha256(payload).hex(),
        "bytes_cid": cid(payload).hex(),
        "readback_sha256": sha256(payload).hex(),
        "reconstructed_sha256": sha256(payload).hex(),
    }


def spec() -> dict:
    return {
        "producer": ALLOWED_PRODUCER,
        "fixture_byte_replicas_qualify": False,
        "dial_only_qualifies": False,
        "kinds": ["tile"],
        "origin_reconstruction": "sha256(snapshot || delta)",
        "receipts": {
            "minimum_copies": 2,
            "distinct_replicas": True,
            "distinct_failure_domains": True,
            "fsync": True,
            "signature_verified_here": False,
        },
        "head": "revalidate current certified head before and after; stale or revoked refuses",
        "placement": "epoch increases by one across a successful copy",
        "two_copy_loss": "frozen, unrecovered, no rollback",
        "one_copy_repair": "restore two copies and the origin tile bytes",
        "symbols": {
            "prepare": "mesh.control.services.placement.Placement.prepare",
            "attested_bytes": "mesh.control.services.placement.attested_bytes",
            "loss_proof_digest": "mesh.control.services.placement.loss_proof_digest",
            "failure_proof_digest": "mesh.control.services.placement.failure_proof_digest",
        },
    }


def _hex(value, size: int, failures: list[str], label: str) -> bytes | None:
    if not isinstance(value, str) or len(value) != size * 2:
        failures.append(label)
        return None
    try:
        raw = bytes.fromhex(value)
    except ValueError:
        failures.append(label)
        return None
    if value != raw.hex():
        failures.append(label)
        return None
    return raw


def _binding(body: dict, failures: list[str], label: str) -> bytes | None:
    from mesh.control.services.placement import attested_bytes
    from mesh.wire.ids import cid, sha256

    if not isinstance(body, dict):
        failures.append(f"{label}-absent")
        return None
    if not isinstance(body.get("object_id"), str) or not body["object_id"]:
        failures.append(f"{label}-object")
    try:
        snapshot = bytes.fromhex(body["snapshot_hex"])
        delta = bytes.fromhex(body["delta_hex"])
    except (KeyError, TypeError, ValueError):
        failures.append(f"{label}-bytes")
        return None
    if body.get("snapshot_hex") != snapshot.hex() or body.get("delta_hex") != delta.hex():
        failures.append(f"{label}-bytes")
        return None
    payload = attested_bytes(snapshot, delta)
    expect = {
        "byte_count": len(payload),
        "snapshot_sha256": sha256(snapshot).hex(),
        "delta_sha256": sha256(delta).hex(),
        "payload_sha256": sha256(payload).hex(),
        "bytes_cid": cid(payload).hex(),
        "readback_sha256": sha256(payload).hex(),
        "reconstructed_sha256": sha256(payload).hex(),
    }
    for key, value in expect.items():
        if body.get(key) != value:
            failures.append(f"{label}-{key}")
    return payload


def _receipts(body: dict, payload: bytes, failures: list[str], label: str) -> None:
    from mesh.wire.ids import cid, sha256

    rows = body.get("receipts")
    if not isinstance(rows, list) or len(rows) != 2:
        failures.append(f"{label}-receipt-count")
        return
    replicas = []
    domains = []
    for row in rows:
        if not isinstance(row, dict):
            failures.append(f"{label}-receipt")
            return
        replica = _hex(row.get("replica_hex"), 38, failures, f"{label}-replica")
        domain = row.get("failure_domain")
        if not isinstance(domain, str) or not domain:
            failures.append(f"{label}-domain")
        if row.get("fsync") is not True:
            failures.append(f"{label}-fsync")
        envelope = row.get("envelope_hex")
        if not isinstance(envelope, str) or not envelope:
            failures.append(f"{label}-receipt-envelope")
        if row.get("bytes_cid") != cid(payload).hex() or row.get("readback_sha256") != sha256(payload).hex():
            failures.append(f"{label}-receipt-hash")
        if replica is not None:
            replicas.append(replica)
        if isinstance(domain, str):
            domains.append(domain)
    if len(set(replicas)) != 2:
        failures.append(f"{label}-replicas")
    if len(set(domains)) != 2:
        failures.append(f"{label}-domains")


def binding_failures(evidence) -> list[str]:
    """Hash, receipt, head, and loss contradictions. Closure gaps are separate."""
    if not isinstance(evidence, dict):
        return ["copy-evidence-absent"]
    failures: list[str] = []
    producer = evidence.get("producer")
    if not isinstance(producer, str) or any(token in producer for token in FORBIDDEN):
        failures.append("producer-forbidden")
        return failures
    if producer != ALLOWED_PRODUCER:
        failures.append("producer-unmounted")
    if evidence.get("dial_only") is not False:
        failures.append("dial-only")
    head_before = _hex(evidence.get("head_before"), 36, failures, "head-before")
    head_after = _hex(evidence.get("head_after"), 36, failures, "head-after")
    if head_before is not None and head_after is not None and head_before != head_after:
        failures.append("head-changed")
    if evidence.get("head_status") != "current":
        failures.append("head-not-current")
    before = evidence.get("placement_before_epoch")
    after = evidence.get("placement_after_epoch")
    if type(before) is not int or type(after) is not int or after != before + 1:
        failures.append("placement-epoch")
    payload = _binding(evidence.get("tile"), failures, "tile")
    if payload is not None and isinstance(evidence.get("tile"), dict):
        _receipts(evidence["tile"], payload, failures, "tile")
    repair = evidence.get("repair")
    if not isinstance(repair, dict):
        failures.append("repair-absent")
    else:
        repaired = _binding(repair, failures, "repair")
        if repaired is not None:
            _receipts(repair, repaired, failures, "repair")
            if payload is not None and repaired != payload:
                failures.append("repair-origin")
        if repair.get("copies_lost") != 1 or repair.get("copies_after") != 2:
            failures.append("repair-copies")
        if repair.get("origin_matches") is not True:
            failures.append("repair-origin")
        _failure_proof(repair.get("failure_proof"), failures)
    _loss(evidence.get("two_copy_loss"), failures)
    _bind_original(evidence, failures)
    return failures


def _bind_original(evidence: dict, failures: list[str]) -> None:
    """Repair, loss, proof epoch, and source head belong to this copy."""
    tile = evidence.get("tile") if isinstance(evidence.get("tile"), dict) else None
    repair = evidence.get("repair") if isinstance(evidence.get("repair"), dict) else None
    loss = evidence.get("two_copy_loss") if isinstance(evidence.get("two_copy_loss"), dict) else None
    tile_id = tile.get("object_id") if tile is not None else None
    if not isinstance(tile_id, str) or not tile_id:
        failures.append("tile-object")
    else:
        if repair is not None and repair.get("object_id") != tile_id:
            failures.append("repair-object")
        proof = repair.get("failure_proof") if repair is not None else None
        if isinstance(proof, dict) and proof.get("object_id") != tile_id:
            failures.append("failure-proof-object")
        if loss is not None and loss.get("object_id") != tile_id:
            failures.append("loss-object")
    before = evidence.get("placement_before_epoch")
    after = evidence.get("placement_after_epoch")
    if tile is not None and tile.get("placement_epoch") != before:
        failures.append("tile-placement-epoch")
    if repair is not None and repair.get("placement_epoch") != after:
        failures.append("repair-placement-epoch")
    proof = repair.get("failure_proof") if repair is not None else None
    if isinstance(proof, dict) and proof.get("epoch") != before:
        failures.append("failure-proof-epoch")
    if loss is not None and loss.get("epoch") != after:
        failures.append("loss-epoch")
    source_head = evidence.get("source_head")
    if source_head != evidence.get("head_before") or source_head != evidence.get("head_after"):
        failures.append("source-head")
    source_id = evidence.get("source_id")
    if not isinstance(source_id, str) or not source_id:
        failures.append("source-id")
        return
    for label, body in (("tile", tile), ("repair", repair), ("loss", loss)):
        if body is None or body.get("source_id") != source_id:
            failures.append(f"{label}-source")


def _failure_proof(body, failures: list[str]) -> None:
    from mesh.control.services.placement import failure_proof_digest

    if not isinstance(body, dict):
        failures.append("failure-proof-absent")
        return
    peer = _hex(body.get("peer_hex"), 38, failures, "failure-proof-peer")
    epoch = body.get("epoch")
    incident = body.get("incident_id")
    object_id = body.get("object_id")
    if peer is None or type(epoch) is not int or not isinstance(incident, str) or not isinstance(object_id, str):
        failures.append("failure-proof")
        return
    expect = failure_proof_digest(incident, peer, "tile", object_id, epoch).hex()
    if body.get("decision_digest") != expect:
        failures.append("failure-proof-digest")


def _loss(body, failures: list[str]) -> None:
    from mesh.control.services.placement import loss_proof_digest

    if not isinstance(body, dict):
        failures.append("two-copy-loss-absent")
        return
    if body.get("frozen") is not True or body.get("recovered") is not False or body.get("rollback") is not False:
        failures.append("two-copy-loss")
    missing_hex = body.get("missing_hex")
    epoch = body.get("epoch")
    if (
        not isinstance(missing_hex, list)
        or len(missing_hex) != 2
        or type(epoch) is not int
        or not isinstance(body.get("incident_id"), str)
        or not isinstance(body.get("object_id"), str)
    ):
        failures.append("two-copy-loss")
        return
    missing = []
    for item in missing_hex:
        peer = _hex(item, 38, failures, "loss-peer")
        if peer is None:
            return
        missing.append(peer)
    if len(set(missing)) != 2:
        failures.append("two-copy-loss")
    expect = loss_proof_digest(
        body["incident_id"], "tile", body["object_id"], epoch, missing
    ).hex()
    if body.get("decision_digest") != expect:
        failures.append("loss-digest")
