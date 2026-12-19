"""Receipt, hash, head, and two-copy loss contradictions."""

from mesh.control.services.placement import failure_proof_digest, loss_proof_digest
from mesh.wire.ids import cid

from ops.qual.dyn_netqual.copyplan import (
    ALLOWED_PRODUCER,
    CLOSURE_GAPS,
    binding_failures,
    contract_bounds,
    payload_binding,
    spec,
)
from ops.qual.dyn_netqual.topology import example_topology


def _receipt(peer: bytes, domain: str, binding: dict) -> dict:
    return {
        "replica_hex": peer.hex(),
        "failure_domain": domain,
        "fsync": True,
        "envelope_hex": "01",
        "bytes_cid": binding["bytes_cid"],
        "readback_sha256": binding["readback_sha256"],
    }


def complete_copy() -> dict:
    """Shape that matches the hash contract. It is still not a T06 PASS."""
    peers = [bytes.fromhex(row["peer_id_hex"]) for row in example_topology()["relays"]]
    tile = payload_binding(b"origin-snapshot", b"origin-delta")
    tile["object_id"] = "tile-1"
    tile["source_id"] = "origin-1"
    tile["placement_epoch"] = 3
    tile["receipts"] = [_receipt(peers[0], "fd-r0", tile), _receipt(peers[1], "fd-r1", tile)]
    repair = payload_binding(b"origin-snapshot", b"origin-delta")
    repair["object_id"] = "tile-1"
    repair["source_id"] = "origin-1"
    repair["placement_epoch"] = 4
    repair["receipts"] = [_receipt(peers[0], "fd-r0", repair), _receipt(peers[1], "fd-r1", repair)]
    repair["copies_lost"] = 1
    repair["copies_after"] = 2
    repair["origin_matches"] = True
    epoch = 3
    repair["failure_proof"] = {
        "peer_hex": peers[2].hex(),
        "epoch": epoch,
        "incident_id": "fail-1",
        "object_id": "tile-1",
        "decision_digest": failure_proof_digest("fail-1", peers[2], "tile", "tile-1", epoch).hex(),
    }
    missing = [peers[1], peers[2]]
    epoch = 4
    head = cid(b"head-v1").hex()
    return {
        "producer": ALLOWED_PRODUCER,
        "dial_only": False,
        "head_before": head,
        "head_after": head,
        "source_head": head,
        "source_id": "origin-1",
        "head_status": "current",
        "placement_before_epoch": 3,
        "placement_after_epoch": 4,
        "tile": tile,
        "repair": repair,
        "two_copy_loss": {
            "frozen": True,
            "recovered": False,
            "rollback": False,
            "missing_hex": [peer.hex() for peer in missing],
            "epoch": epoch,
            "incident_id": "loss-1",
            "object_id": "tile-1",
            "source_id": "origin-1",
            "decision_digest": loss_proof_digest("loss-1", "tile", "tile-1", epoch, missing).hex(),
        },
    }


def test_matching_hashes_still_leave_closure_gaps():
    assert binding_failures(complete_copy()) == []
    assert "mover-live-absent" in CLOSURE_GAPS
    bounds = contract_bounds()
    assert bounds["is_numeric_resource_seal"] is False
    assert bounds["host_cpu"] == "UNSEALED"
    assert spec()["fixture_byte_replicas_qualify"] is False
    assert spec()["dial_only_qualifies"] is False
    assert spec()["receipts"]["signature_verified_here"] is False
    binding = payload_binding(b"origin-snapshot", b"origin-delta")
    assert binding["byte_count"] == len(b"origin-snapshot") + len(b"origin-delta")
    assert binding["reconstructed_sha256"] == binding["payload_sha256"]


def test_hash_receipt_head_and_loss_mismatches():
    hashed = complete_copy()
    hashed["tile"]["payload_sha256"] = "0" * 64
    assert "tile-payload_sha256" in binding_failures(hashed)

    receipt = complete_copy()
    receipt["tile"]["receipts"][0]["readback_sha256"] = "ab" * 32
    assert "tile-receipt-hash" in binding_failures(receipt)

    short = complete_copy()
    short["tile"]["receipts"] = short["tile"]["receipts"][:1]
    assert "tile-receipt-count" in binding_failures(short)

    head = complete_copy()
    head["head_after"] = cid(b"other-head").hex()
    assert "head-changed" in binding_failures(head)

    stale = complete_copy()
    stale["head_status"] = "revoked"
    assert "head-not-current" in binding_failures(stale)

    epoch = complete_copy()
    epoch["placement_after_epoch"] = epoch["placement_before_epoch"]
    assert "placement-epoch" in binding_failures(epoch)

    dial = complete_copy()
    dial["dial_only"] = True
    assert "dial-only" in binding_failures(dial)

    fixture = complete_copy()
    fixture["producer"] = "tests.dyn.q.support.ByteReplicas"
    assert binding_failures(fixture) == ["producer-forbidden"]

    loss = complete_copy()
    loss["two_copy_loss"]["recovered"] = True
    assert "two-copy-loss" in binding_failures(loss)

    digest = complete_copy()
    digest["two_copy_loss"]["decision_digest"] = "cd" * 32
    assert "loss-digest" in binding_failures(digest)

    proof = complete_copy()
    proof["repair"]["failure_proof"]["decision_digest"] = "ef" * 32
    assert "failure-proof-digest" in binding_failures(proof)

    repair = complete_copy()
    repair["repair"]["copies_after"] = 1
    assert "repair-copies" in binding_failures(repair)

    origin = complete_copy()
    other = payload_binding(b"origin-snapshot", b"different-delta")
    origin["repair"]["delta_hex"] = other["delta_hex"]
    origin["repair"]["delta_sha256"] = other["delta_sha256"]
    origin["repair"]["payload_sha256"] = other["payload_sha256"]
    origin["repair"]["byte_count"] = other["byte_count"]
    origin["repair"]["bytes_cid"] = other["bytes_cid"]
    origin["repair"]["readback_sha256"] = other["readback_sha256"]
    origin["repair"]["reconstructed_sha256"] = other["reconstructed_sha256"]
    for row in origin["repair"]["receipts"]:
        row["bytes_cid"] = other["bytes_cid"]
        row["readback_sha256"] = other["readback_sha256"]
    assert "repair-origin" in binding_failures(origin)

    rebound = complete_copy()
    rebound["repair"]["object_id"] = "other-tile"
    assert "repair-object" in binding_failures(rebound)

    proof_epoch = complete_copy()
    peer = bytes.fromhex(proof_epoch["repair"]["failure_proof"]["peer_hex"])
    proof_epoch["repair"]["failure_proof"]["epoch"] = 9
    proof_epoch["repair"]["failure_proof"]["decision_digest"] = failure_proof_digest(
        "fail-1", peer, "tile", "tile-1", 9,
    ).hex()
    assert "failure-proof-epoch" in binding_failures(proof_epoch)

    lost = complete_copy()
    lost["two_copy_loss"]["object_id"] = "other-tile"
    assert "loss-object" in binding_failures(lost)

    source = complete_copy()
    source["source_head"] = cid(b"substituted-head").hex()
    assert "source-head" in binding_failures(source)
