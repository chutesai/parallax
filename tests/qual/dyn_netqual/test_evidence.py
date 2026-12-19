"""Missing namespace, probe, copy, and cleanup evidence stays open."""

import hashlib
import json

from ops.qual.dyn_netqual.copyplan import CLOSURE_GAPS
from ops.qual.dyn_netqual.evidence import assess
from ops.qual.dyn_netqual.topology import cleanup_sequence, example_topology, namespace_ids, validate
from ops.qual.relay_authority import open_lab
from tests.qual.dyn_netqual.test_copy import complete_copy


def _doc():
    authority, binding = open_lab(hashlib.sha256(b"grscanner-lab").digest())
    return validate(example_topology(), authority, run_binding=binding)


def _write(root, name, body):
    (root / name).write_text(json.dumps(body), encoding="utf-8")


def _shape(root, doc, copy=None, probe=None, cleanup=None):
    root.mkdir(parents=True)
    candidate = next(row for row in doc["relays"] if row["id"] == doc["autonat"]["candidate"])
    now = 1_700_000_000_000
    _write(root, "namespace.json", {"ids": namespace_ids(doc), "platform": "linux"})
    _write(root, "nat.json", {
        "kind": "shared-snat",
        "masquerade": doc["nat"]["masquerade"],
        "participants": [row["id"] for row in doc["participants"]],
        "transport_source": doc["nat"]["masquerade"],
        "loopback": False,
    })
    _write(root, "probe.json", probe or {
        "producer": "x2-autonat-witness",
        "candidate": candidate["id"],
        "autonat": "public",
        "role": "relay",
        "peer_id_hex": candidate["peer_id_hex"],
        "witnesses": list(doc["autonat"]["witnesses"]),
        "loopback": False,
        "now_ms": now,
        "observations": [
            {
                "endpoint": f"{candidate['listen']}:{candidate['port']}",
                "ok": True,
                "witness": witness,
                "observed_unix_ms": now,
            }
            for witness in doc["autonat"]["witnesses"]
        ],
    })
    _write(root, "copy.json", complete_copy() if copy is None else copy)
    _write(root, "cleanup.json", cleanup or {
        "steps": [{"id": item, "status": "removed"} for item in cleanup_sequence(doc)],
        "leftover": [],
    })


def test_absent_directory_names_every_missing_leg():
    checked = assess(None, _doc())
    assert checked["closure_gaps"] == list(CLOSURE_GAPS)
    assert checked["binding_failures"] == [
        "namespace-evidence-absent",
        "nat-evidence-absent",
        "probe-evidence-absent",
        "copy-evidence-absent",
        "cleanup-evidence-absent",
    ]


def test_shape_complete_evidence_is_still_open(tmp_path):
    doc = _doc()
    root = tmp_path / "evidence"
    _shape(root, doc)
    checked = assess(root, doc)
    assert checked["binding_failures"] == []
    assert checked["closure_gaps"] == list(CLOSURE_GAPS)


def test_fixture_probe_and_prefix_endpoint_fail(tmp_path):
    doc = _doc()
    fixture = tmp_path / "fixture"
    _shape(fixture, doc, probe={
        "producer": "mesh.control.relay_sessions.FixtureProbe",
        "candidate": "r0",
        "autonat": "public",
        "role": "relay",
        "peer_id_hex": doc["relays"][0]["peer_id_hex"],
        "witnesses": ["r1", "r2"],
        "loopback": False,
        "now_ms": 1,
        "observations": [],
    })
    assert "probe-producer-forbidden" in assess(fixture, doc)["binding_failures"]

    prefixed = tmp_path / "prefix"
    candidate = doc["relays"][0]
    now = 1_700_000_000_000
    _shape(prefixed, doc, probe={
        "producer": "x2-autonat-witness",
        "candidate": candidate["id"],
        "autonat": "public",
        "role": "relay",
        "peer_id_hex": candidate["peer_id_hex"],
        "witnesses": ["r1", "r2"],
        "loopback": False,
        "now_ms": now,
        "observations": [
            {
                "endpoint": f"{candidate['listen']}0:{candidate['port']}",
                "ok": True,
                "witness": witness,
                "observed_unix_ms": now,
            }
            for witness in ("r1", "r2")
        ],
    })
    assert "probe-endpoint" in assess(prefixed, doc)["binding_failures"]


def test_cleanup_must_be_exact(tmp_path):
    doc = _doc()
    steps = [{"id": item, "status": "removed"} for item in cleanup_sequence(doc)]

    dropped = tmp_path / "drop"
    _shape(dropped, doc, cleanup={"steps": steps[:-1], "leftover": []})
    assert "cleanup-exact" in assess(dropped, doc)["binding_failures"]

    extra = tmp_path / "extra"
    _shape(extra, doc, cleanup={"steps": steps + [{"id": "ns:extra", "status": "removed"}], "leftover": []})
    assert "cleanup-exact" in assess(extra, doc)["binding_failures"]

    swapped = tmp_path / "order"
    reordered = list(steps)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    _shape(swapped, doc, cleanup={"steps": reordered, "leftover": []})
    assert "cleanup-exact" in assess(swapped, doc)["binding_failures"]

    dirty = tmp_path / "status"
    bad = list(steps)
    bad[0] = {"id": bad[0]["id"], "status": "present"}
    _shape(dirty, doc, cleanup={"steps": bad, "leftover": []})
    assert "cleanup-status" in assess(dirty, doc)["binding_failures"]

    left = tmp_path / "left"
    _shape(left, doc, cleanup={"steps": steps, "leftover": ["ns:nq-nat"]})
    assert "cleanup-leftover" in assess(left, doc)["binding_failures"]


def test_non_object_evidence_is_a_structured_failure(tmp_path):
    doc = _doc()
    for name, body, code in (
        ("namespace.json", ["nq-nat"], "namespace-evidence-type"),
        ("nat.json", "192.0.2.10", "nat-evidence-type"),
        ("probe.json", 1, "probe-evidence-type"),
        ("copy.json", ["tile"], "copy-evidence-type"),
        ("cleanup.json", True, "cleanup-evidence-type"),
    ):
        root = tmp_path / name
        _shape(root, doc)
        (root / name).write_text(json.dumps(body), encoding="utf-8")
        assert code in assess(root, doc)["binding_failures"]


def test_per_namespace_localhost_does_not_qualify(tmp_path):
    doc = _doc()
    root = tmp_path / "localhost"
    _shape(root, doc)
    nat = json.loads((root / "nat.json").read_text(encoding="utf-8"))
    nat["per_namespace_localhost"] = True
    nat["namespace_results"] = [{"source": "127.0.0.1", "observed": "127.0.0.1"}]
    (root / "nat.json").write_text(json.dumps(nat), encoding="utf-8")
    assert "nat-loopback" in assess(root, doc)["binding_failures"]


def test_missing_namespace_file(tmp_path):
    doc = _doc()
    root = tmp_path / "partial"
    _shape(root, doc)
    (root / "namespace.json").unlink()
    assert "namespace-evidence-absent" in assess(root, doc)["binding_failures"]
    (root / "copy.json").write_text("{", encoding="utf-8")
    assert "copy-evidence-malformed" in assess(root, doc)["binding_failures"]
