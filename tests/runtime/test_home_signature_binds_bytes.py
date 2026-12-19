"""The home's signature on a put binds the bytes.

The plain home header signs ``{fragment_id, version, digest}``; the relay did
not check the blob against it, and a checkpoint's payload ids were not signed.
Someone who captured a home's header (a wire observer) could replay it inside
the skew window with other bytes. Under a sealed relay policy a put must now
also carry the home's content signature, which covers the content id of the
exact bytes; the relay recomputes it from what it received.

Two real relay servers (home relay and mirror), signed trunk auth required,
relay policy sealed. The ATTACKER is a separate client that holds genuine,
fresh home headers it observed for one put and replays them with other bytes.
"""
from __future__ import annotations

import hashlib

import pytest

from mesh.runtime.backbone import trunk_auth as ta
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BlobStore
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from tests.runtime.test_private_reads_and_closed_lanes import _seal_relay_policy
from tests.runtime.test_s98_relay_rpc_auth import (
    HOLDER_ID,
    RUN_ID,
    _TwoRelayCluster,
    _make_checkpoint,
    _wait_until,
)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    c = _TwoRelayCluster(tmp_path, monkeypatch)
    _seal_relay_policy(c)
    try:
        yield c
    finally:
        c.close()


def _observed_absolute_headers(cluster, version: int, digest: str, blob: bytes):
    """The two headers the home syncer sends for this exact absolute put."""
    plain = cluster.home_auth.rpc_metadata(
        "TrunkPutAbsolute", {"fragment_id": 0, "version": version, "digest": digest},
    )
    content = cluster.home_auth.content_metadata(
        "TrunkPutAbsolute", ta.absolute_content_detail(0, version, digest, BlobStore.cid_of(blob)),
    )
    return plain, content


def test_an_observed_home_header_cannot_carry_other_absolute_bytes(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    genuine = b"GENUINE-ABSOLUTE" * 64
    digest = hashlib.blake2b(genuine, digest_size=16).hexdigest()
    plain, content = _observed_absolute_headers(cluster, 7, digest, genuine)
    evil = b"POISONED-ABSOLUTE" * 64

    def put(stub, blob, md, replicate):
        return stub.TrunkPutAbsolute(
            th.absolute_put_frames(
                RUN_ID, 0, 7, digest, blob, term=grant.term, replicate=replicate,
                holder_id=HOLDER_ID, lease_token=grant.token,
            ),
            timeout=5.0, metadata=md,
        )

    for name, stub, svc in (("home", cluster.stub0, cluster.svc0), ("mirror", cluster.stub1, cluster.svc1)):
        for replicate in (True, False):
            for label, md in (
                ("both observed headers, other bytes", plain + content),
                ("plain header only, other bytes", plain),
                ("plain header only, genuine bytes", plain),
            ):
                blob = genuine if "genuine bytes" in label else evil
                ack = put(stub, blob, md, replicate)
                where = f"{name} replicate={replicate} {label}"
                assert not ack.accepted, f"replayed home header accepted: {where}"
                assert ack.reason.startswith("auth_rejected:"), (where, ack.reason)
                assert "content" in ack.reason, (where, ack.reason)
    assert cluster.svc0.store.trunk_absolute_newest(RUN_ID, 0, None) is None
    assert cluster.svc1.store.trunk_absolute_newest(RUN_ID, 0, None) is None

    # The observed headers with the bytes they were signed for are the home's own put.
    assert put(cluster.stub0, genuine, plain + content, True).accepted
    # Legitimate: the syncer's put (signs the content), the home relay's
    # replica leg to the mirror (carries both headers), and a put through the mirror.
    good = b"LEGIT-ABSOLUTE" * 64
    good_digest = hashlib.blake2b(good, digest_size=16).hexdigest()
    assert cluster.home_transport.put_absolute(0, 8, good_digest, good, term=grant.term)["accepted"]
    assert _wait_until(
        lambda: (cluster.svc1.store.trunk_absolute_newest(RUN_ID, 0, None) or {}).get("digest") == good_digest
    ), "the home relay's replica leg did not land on the mirror"
    via_mirror = RelaySyncerTransport(
        [cluster.ep1], run_id=RUN_ID, holder_id=HOLDER_ID, auth=cluster.home_auth, auto_renew=False,
    )
    try:
        via_mirror.token, via_mirror.term = cluster.home_transport.token, cluster.home_transport.term
        good2 = b"LEGIT-ABSOLUTE-2" * 64
        d2 = hashlib.blake2b(good2, digest_size=16).hexdigest()
        assert via_mirror.put_absolute(0, 9, d2, good2, term=grant.term)["accepted"]
        assert cluster.svc0.store.trunk_absolute_newest(RUN_ID, 0, None)["digest"] == d2
    finally:
        via_mirror.close()


def test_an_observed_home_header_cannot_carry_other_checkpoint_payloads(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    ckpt, payloads = _make_checkpoint(0, version=3, relays=cluster.relays, term=grant.term)
    ckpt = th.check_checkpoint(ckpt)
    plain = cluster.home_auth.rpc_metadata(
        "TrunkPutCheckpoint", {"fragment_id": 0, "version": 3, "digest": ckpt["digest"]},
    )
    content = cluster.home_auth.content_metadata(
        "TrunkPutCheckpoint",
        ta.checkpoint_content_detail(ckpt, {n: BlobStore.cid_of(d) for n, d in payloads.items()}),
    )
    # Same fragment, version and digest (all the plain header signs); the
    # syncer state payload and its id in the checkpoint row are the attacker's.
    evil_payloads = dict(payloads, u=b"POISONED-SYNCER-STATE" * 8)
    evil = dict(ckpt, u_cid=BlobStore.cid_of(evil_payloads["u"]))

    def put(stub, c, p, md, replicate):
        return stub.TrunkPutCheckpoint(
            th.checkpoint_frames(
                RUN_ID, c, p, replicate=replicate, holder_id=HOLDER_ID, lease_token=grant.token,
            ),
            timeout=5.0, metadata=md,
        )

    for name, stub in (("home", cluster.stub0), ("mirror", cluster.stub1)):
        for replicate in (True, False):
            for label, md in (("both observed headers", plain + content), ("plain header only", plain)):
                ack = put(stub, evil, evil_payloads, md, replicate)
                where = f"{name} replicate={replicate} {label}"
                assert not ack.accepted, f"replayed home header accepted with other payloads: {where}"
                assert ack.reason.startswith("auth_rejected:") and "content" in ack.reason, (where, ack.reason)
    for svc in (cluster.svc0, cluster.svc1):
        assert svc.store.trunk_checkpoint_get(RUN_ID, 0, None) is None

    # Legitimate: the syncer's checkpoint put and its replica on the mirror.
    state = cluster.home_transport.put_checkpoint(ckpt, payloads, wait_replicas=1, wait_timeout_s=10.0)
    assert state["stored"] and state["replicas"] >= 1, state
    assert cluster.svc1.store.trunk_checkpoint_get(RUN_ID, 0, 3) is not None


def test_without_a_sealed_relay_policy_the_plain_home_header_is_enough(tmp_path, monkeypatch):
    c = _TwoRelayCluster(tmp_path, monkeypatch)  # signed trunk auth on, NO relay policy
    try:
        grant = c.home_transport.lease([0], genesis={0: "0" * 32})
        blob = b"BASE-ABSOLUTE" * 64
        digest = hashlib.blake2b(blob, digest_size=16).hexdigest()
        plain = c.home_auth.rpc_metadata("TrunkPutAbsolute", {"fragment_id": 0, "version": 1, "digest": digest})
        ack = c.stub0.TrunkPutAbsolute(
            th.absolute_put_frames(
                RUN_ID, 0, 1, digest, blob, term=grant.term, replicate=True,
                holder_id=HOLDER_ID, lease_token=grant.token,
            ),
            timeout=5.0, metadata=plain,
        )
        assert ack.accepted, ack
    finally:
        c.close()
