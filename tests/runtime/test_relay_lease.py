"""ClaimLease: leader lease for exact-publication channels (51f5 R3).

Rules under test: only live owners (weight>0) may claim; a vacant lease goes
to the LOWEST live owner node id with term 1; a non-lowest owner is refused
and told the holder; the holder renews without a term change; when the
holder is ejected (not live) or the lease expires, the next lowest live owner
takes it with term+1; the lease survives a store round-trip.
"""
from __future__ import annotations

import time

import pytest

pytest.importorskip("grpc")

from mesh.runtime.backbone import backbone_pb2 as pb  # noqa: E402
from mesh.runtime.backbone.server import Member  # noqa: E402
from tests.runtime.test_backbone import _boot_solo  # noqa: E402


def _add(state, composer_id, node_id, weight=1.0, live=True):
    with state.lock:
        state.members[int(composer_id)] = Member(
            composer_id=int(composer_id), node_id=int(node_id), weight=float(weight),
            region="solo", last_seen=time.monotonic(), live=live,
        )


def _claim(conn, *, node, composer, ttl=0.0, channel="msa_indexer"):
    return conn.stub.ClaimLease(
        pb.LeaseClaim(run_id="lease", channel=channel, composer_id=composer,
                      node_id=node, ttl_s=ttl),
        timeout=30,
    )


def test_lowest_live_owner_wins_and_holder_renews(tmp_path):
    server, servicer, conn = _boot_solo(tmp_path / "lease.db")
    try:
        state = servicer._run("lease")
        _add(state, 0, 0)          # owner node 0
        _add(state, 8, 1)          # owner node 1
        _add(state, 80, 10, weight=0.0)  # learner: never eligible
        learner = _claim(conn, node=10, composer=80)
        assert not learner.granted and learner.reason == "not_owner"
        second = _claim(conn, node=1, composer=8)
        assert not second.granted and second.reason == "not_lowest_live_owner"
        first = _claim(conn, node=0, composer=0)
        assert first.granted and first.reason == "granted" and first.term == 1
        assert first.holder_node == 0 and first.expires_in_s > 0
        held = _claim(conn, node=1, composer=8)
        assert not held.granted and held.reason == "held"
        assert held.holder_node == 0 and held.term == 1
        renew = _claim(conn, node=0, composer=0)
        assert renew.granted and renew.reason == "renewed" and renew.term == 1
        # Durable: the store row carries the holder and the term.
        row = servicer.store.load_lease("lease", "msa_indexer")
        assert row["holder_node"] == 0 and row["term"] == 1
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_dead_holder_and_expiry_hand_the_lease_to_the_next_live_owner(tmp_path):
    server, servicer, conn = _boot_solo(tmp_path / "lease2.db")
    try:
        state = servicer._run("lease")
        _add(state, 0, 0)
        _add(state, 8, 1)
        _add(state, 16, 2)
        assert _claim(conn, node=0, composer=0).granted
        # Holder ejected (silent past the member horizon): live=False.
        with state.lock:
            state.members[0].live = False
        # Node 2 is not the lowest LIVE owner; node 1 is.
        deny = _claim(conn, node=2, composer=16)
        assert not deny.granted and deny.reason == "not_lowest_live_owner"
        takeover = _claim(conn, node=1, composer=8)
        assert takeover.granted and takeover.reason == "granted"
        assert takeover.term == 2 and takeover.holder_node == 1
        # The old holder heals (contact resumes) but the lease is held and
        # unexpired by a live owner -> it is told who holds it.
        with state.lock:
            state.members[0].live = True
        back = _claim(conn, node=0, composer=0)
        assert not back.granted and back.reason == "held" and back.holder_node == 1
        # Expiry: a short TTL lease lapses; the lowest live owner (node 0)
        # takes it with term 3.
        short = _claim(conn, node=1, composer=8, ttl=0.2)
        assert short.granted and short.reason == "renewed" and short.term == 2
        time.sleep(0.4)
        again = _claim(conn, node=0, composer=0)
        assert again.granted and again.reason == "granted" and again.term == 3
        # A stale claim by the previous holder after losing the lease is a
        # plain "held" (it never regains the old term).
        stale = _claim(conn, node=1, composer=8)
        assert not stale.granted and stale.reason == "held" and stale.term == 3
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_no_owners_is_refused_loudly(tmp_path):
    server, servicer, conn = _boot_solo(tmp_path / "lease3.db")
    try:
        state = servicer._run("lease")
        _add(state, 80, 10, weight=0.0)
        got = _claim(conn, node=10, composer=80)
        assert not got.granted and got.reason == "no_owners"
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()
