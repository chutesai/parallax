"""Sealed ``legacy_trunk_home.dist_mirrors`` with the REAL learner client on the CPU backend (DIST_TIER.md).

The harness of ``test_trunk_transport_keys_real_client.py``: three real relays over gRPC with Ed25519 trunk
auth, a real trunk home (``TrunkSyncer`` over the relay transport) and two real learners
(``attach_legacy_trunk_adapter``: ``TrunkLearner`` + ``RelayLearnerTransport``). Added under the sealed key:
three mirror processes, TWO of them the hostile implementation that acknowledges every push and serves
garbage (so that most runs meet one: a learner's order of the mirrors follows its key), a director process that signs the mirror list, the home's pusher, and the learners' mirror
transport, which the binding puts around the relay transport from the sealed policy.
"""
from __future__ import annotations

import json
from pathlib import Path

from tests.runtime.test_trunk_transport_keys_real_client import _check_common, _run

KEYS = {"exact_publication": True, "publication_zstd_level": 1, "offer_coding": "compact1"}
LIMITS = {"k": 2, "push_wait_ms": 1500, "push_grace_ms": 200, "list_ttl_s": 60, "mirror_timeout_ms": 2000, "avoid_s": 30}


def test_the_real_client_takes_published_blobs_from_mirrors_and_a_hostile_mirror_costs_time_only(tmp_path: Path, monkeypatch):
    plain_dir, dist_dir = tmp_path / "plain", tmp_path / "dist"
    plain_dir.mkdir()
    dist_dir.mkdir()
    plain = _run(plain_dir, monkeypatch, KEYS)
    _check_common(plain)
    assert plain["transport_types"] == ["RelayLearnerTransport", "RelayLearnerTransport"]      # without the key: as before
    assert not any("dist.mask" in rec["stats"] for _p, rec, _b in plain["records"])

    out = _run(dist_dir, monkeypatch, KEYS, dist_tier={"limits": LIMITS, "faults": ["garbage", "", "garbage"]})
    _check_common(out)                                   # both learners at the home's digests, no digest mismatch
    assert out["transport_types"] == ["MirrorBlobTransport", "MirrorBlobTransport"]
    updates = [(p, rec, blob) for p, rec, blob in out["records"] if rec["kind"] == "UPDATE" and blob]
    assert len(updates) == 4
    # the home pushed every version before its record, and every record says which mirrors hold its blob: all three
    # (the hostile one acknowledges too)
    assert all(rec["stats"]["dist.mask"] == 7.0 and rec["stats"]["dist.seq"] >= 1 for _p, rec, _b in updates), \
        [rec["stats"].get("dist.mask") for _p, rec, _b in updates]
    assert out["pusher"]["pushes"] == 4 and out["pusher"]["acks"] == 12 and out["pusher"].get("pushes_under_k", 0) == 0
    assert [st["puts"] for st in out["mirror_status"]] == [4, 4, 4]          # each blob sent to each mirror once
    counters = out["dist_counters"]
    # every blob both learners installed came from a mirror; the relays sent none of them
    assert sum(c["blobs_from_mirrors"] for c in counters) == 8 and sum(c["blobs_from_relay"] for c in counters) == 0, counters
    assert sum(c["bytes_from_mirrors"] for c in counters) == 2 * sum(len(blob) for _p, _r, blob in updates)
    # the hostile mirrors: at most one garbage transfer per learner and hostile mirror, dropped by the content id,
    # then that mirror is avoided; no blob of theirs was ever handed on
    wasted = 0
    garbage = []
    for i in (0, 2):
        bad = out["mirror_urls"][i]
        per_learner = [snap["by_mirror"].get(bad, {}).get("garbage", 0) for snap in out["dist_snapshots"]]
        assert all(g <= 1 for g in per_learner)
        assert sum(per_learner) == out["mirror_status"][i].get("garbage_served", 0)
        assert all(snap["by_mirror"].get(bad, {}).get("blobs", 0) == 0 for snap in out["dist_snapshots"])
        wasted += sum(snap["by_mirror"].get(bad, {}).get("bytes_wasted", 0) for snap in out["dist_snapshots"])
        garbage.append(per_learner)
    assert sum(c["bytes_wasted"] for c in counters) == wasted
    assert out["mirror_status"][1]["gets"] == 8                    # every installed blob came from the one honest mirror
    # persistent connections: a learner opens at most two per mirror here (list reads have their own)
    assert all(snap["connections_opened"] <= 6 for snap in out["dist_snapshots"]), [snap["connections_opened"] for snap in out["dist_snapshots"]]
    # the key changes where bytes come from and two numbers in a record, nothing else: the same versions end in
    # the same digests as without it
    if out["home_versions"] == plain["home_versions"]:
        assert out["home_digests"] == plain["home_digests"]
    print("REAL_CLIENT_DIST " + json.dumps({
        "versions": out["home_versions"], "same_versions_as_plain": out["home_versions"] == plain["home_versions"],
        "same_digests_as_plain": out["home_digests"] == plain["home_digests"],
        "blobs_from_mirrors": sum(c["blobs_from_mirrors"] for c in counters),
        "blobs_from_relay": sum(c["blobs_from_relay"] for c in counters),
        "garbage_transfers": garbage, "bytes_wasted": sum(c["bytes_wasted"] for c in counters),
        "published_bytes": sum(len(blob) for _p, _r, blob in updates), "pusher": out["pusher"],
        "mirror_status": out["mirror_status"],
    }, sort_keys=True), flush=True)
