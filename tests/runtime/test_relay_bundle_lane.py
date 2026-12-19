"""Relay bundle lane (51f5 R3): publish is fenced by the lease term and the
holder, versions are strictly monotonic, checksums are verified, fetch serves
only newer-than-have, and the bundle blob survives mail collection."""
from __future__ import annotations

import hashlib
import time

import pytest

pytest.importorskip("grpc")

from mesh.runtime.backbone import backbone_pb2 as pb  # noqa: E402
from mesh.runtime.backbone.server import Member  # noqa: E402
from tests.runtime.test_backbone import _boot_solo  # noqa: E402


def _add(state, composer_id, node_id, weight=1.0):
    with state.lock:
        state.members[int(composer_id)] = Member(
            composer_id=int(composer_id), node_id=int(node_id), weight=float(weight),
            region="solo", last_seen=time.monotonic(),
        )


def _publish(conn, *, node, composer, term, version, payload, checksum=None):
    digest = checksum or hashlib.blake2b(payload, digest_size=16).hexdigest()
    header = pb.BundleHeader(run_id="b", channel="msa_indexer", composer_id=composer,
                             node_id=node, term=term, version=version, checksum=digest)

    def chunks():
        first = True
        step = 1 << 16
        for off in range(0, max(len(payload), 1), step):
            m = pb.BundleChunk(payload=payload[off:off + step], last_chunk=off + step >= len(payload),
                               total_bytes=len(payload))
            if first:
                m.header.CopyFrom(header); first = False
            yield m
    return conn.stub.PublishBundle(chunks(), timeout=60)


def _fetch(conn, have):
    header = None; parts = []
    for c in conn.stub.FetchBundle(pb.BundleRequest(run_id="b", channel="msa_indexer", have_version=have, composer_id=99), timeout=60):
        if header is None and c.HasField("header"): header = c.header
        if c.payload: parts.append(bytes(c.payload))
    return header, b"".join(parts)


def test_publish_is_fenced_by_lease_and_versions_are_monotonic(tmp_path):
    server, servicer, conn = _boot_solo(tmp_path / "bundle.db")
    try:
        state = servicer._run("b")
        _add(state, 0, 0); _add(state, 8, 1)
        payload = bytes(range(256)) * 4000  # ~1 MB
        # No lease yet -> refused.
        assert _publish(conn, node=0, composer=0, term=1, version=10, payload=payload).reason == "no_lease"
        grant = conn.stub.ClaimLease(pb.LeaseClaim(run_id="b", channel="msa_indexer", composer_id=0, node_id=0), timeout=30)
        assert grant.granted and grant.term == 1
        # Wrong holder, wrong term, bad checksum.
        assert _publish(conn, node=1, composer=8, term=1, version=10, payload=payload).reason == "not_holder"
        assert _publish(conn, node=0, composer=0, term=2, version=10, payload=payload).reason == "stale_term"
        assert _publish(conn, node=0, composer=0, term=1, version=10, payload=payload, checksum="00" * 16).reason == "checksum_mismatch"
        ack = _publish(conn, node=0, composer=0, term=1, version=10, payload=payload)
        assert ack.accepted and ack.version == 10 and ack.cid
        # Version regression refused; newer accepted.
        assert _publish(conn, node=0, composer=0, term=1, version=10, payload=payload).reason == "version_regression"
        payload2 = payload[::-1]
        assert _publish(conn, node=0, composer=0, term=1, version=11, payload=payload2).accepted
        # Fetch: newer than have=10 -> v11 bytes; have=11 -> header only.
        header, got = _fetch(conn, 10)
        assert header.version == 11 and header.term == 1 and got == payload2
        header, got = _fetch(conn, 11)
        assert header.version == 11 and got == b""
        header, got = _fetch(conn, -1)
        assert header.version == 11 and got == payload2
        # Durable: the store row and blob exist; collection keeps the blob.
        row = servicer.store.load_bundle("b", "msa_indexer")
        assert row["version"] == 11 and servicer.store.blobs.has(row["cid"])
        servicer.store._collect_blobs({row["cid"]})
        assert servicer.store.blobs.has(row["cid"]), "bundle blob must survive collection"
    finally:
        conn.close(); servicer.shutdown(); server.stop(grace=0).wait()


def test_fetch_with_no_bundle_is_header_only(tmp_path):
    server, servicer, conn = _boot_solo(tmp_path / "bundle2.db")
    try:
        servicer._run("b")
        header, got = _fetch(conn, -1)
        assert header.version == -1 and got == b""
    finally:
        conn.close(); servicer.shutdown(); server.stop(grace=0).wait()
