"""Learners that only dial out: expert versions from the seeds, over a connection the learner opened.

The owner's rule (2026-12-16): "learners need to be push only, we can't count on firewall holes and
port mappings and so on, push only to our trusted fleet of syncer nodes".  Under the sealed
``learner_serves`` 0 (in ``MESH_EVL_SWARM``) a learner's expert client opens no listening socket,
gives nobody an address, never dials another learner, and takes every blob from a seed.  Real
frames from a real slot worker, a real seed on a local port.
"""
from __future__ import annotations

import threading
import time

import pytest
import torch
from nacl.signing import SigningKey

from mesh.runtime import expert_delta_seed as EDS
from tests.runtime.test_expert_delta_seed import RUN_ID, WK, _learner, _policy, frames  # noqa: F401


def _seed(policy, key, shape):
    seed = EDS.ExpertDeltaSeed(policy, key, run_id=RUN_ID, numel=2 * shape["inter"] * shape["d_in"])
    return seed, seed.start()


def _transport_threads() -> list[str]:
    return sorted(t.name for t in threading.enumerate() if t.name.startswith(("swarm2-accept", "swarm2-keep", "swarm-node")))


def test_seed_only_learners_install_versions_from_the_seed_and_never_listen_or_meet(frames):
    key = SigningKey.generate()
    policy = _policy([key], wire=2, learner_serves=0)
    assert policy.learner_serves == 0
    shape = frames["shape"]
    seed, addr = _seed(policy, key, shape)
    node_threads_before = _transport_threads()
    a = _learner(policy, [addr], shape, node_id=1_000_011)
    b = _learner(policy, [addr], shape, node_id=1_000_012)
    try:
        for name in ("full0", "d1", "d2"):
            assert seed.add_frame(frames[name]) is not None
        for kel in (a, b):
            assert kel.peer.seed_only and kel.peer.link is not None
            assert kel.pull([WK]) == 3
            assert kel.versions[WK] == (2, frames["checksum"][2]) and torch.equal(kel.codes[WK], frames["codes"][2])
            assert kel.stub.calls == 0                                   # nothing from the relay's own call
            # the transport's node was never started: no listener, no address, no accept or keep thread
            assert kel.peer.node._listener is None and kel.peer.node.addr == ""
            st = kel.peer.stats
            assert st["bytes_from_peers"] == 0 and st["bytes_from_seeds"] > 0 and st["blobs"] == 3
            assert st["bytes_from_seeds_after_the_deadline"] == 0 and st["blobs_failed"] == 0
        assert _transport_threads() == node_threads_before
        # what the learner's own report says, which the proof driver sums over the fleet
        rep = a.summary()["peer"]
        assert rep["only_dials_out"] == 1 and rep["listening_sockets_of_the_transport"] == 0
        assert rep["seed_link"]["connections"] == 1 and rep["bytes_from_peers"] == 0
        # the seed was told no learner's address and gave no list of learners to anybody
        assert len(seed._members_seen) == 0 and seed.counters["peer_lists_served"] == 0
        # every byte the learners installed went out of the seed's own store, outside the peers' budget
        assert seed.totals["bytes_to_seed_only_learners"] == a.peer.stats["bytes_from_seeds"] + b.peer.stats["bytes_from_seeds"]
        assert seed.counters["refused_budget"] == 0
        # one more fold: one small delta, over the same connection
        seed.add_frame(frames["d3"])
        assert a.pull([WK]) == 1 and a.versions[WK] == (3, frames["checksum"][3])
        assert torch.equal(a.codes[WK], frames["codes"][3])
        assert a.peer.link.counters["connections"] == 1 and b.peer.link.counters["connections"] == 1
    finally:
        a.peer.stop()
        b.peer.stop()
        seed.stop()


def test_the_one_connection_stays_open_while_the_learner_is_idle(frames):
    """The seed ends a connection it hears nothing on for five seconds; the learner's ping keeps
    its one connection, so a round every few seconds is not a connection per round."""
    key = SigningKey.generate()
    policy = _policy([key], wire=2, learner_serves=0)
    shape = frames["shape"]
    seed, addr = _seed(policy, key, shape)
    kel = _learner(policy, [addr], shape, node_id=1_000_013)
    try:
        seed.add_frame(frames["full0"])
        assert kel.pull([WK]) == 1
        time.sleep(7.0)
        seed.add_frame(frames["d1"])
        assert kel.pull([WK]) == 1 and kel.versions[WK][0] == 1
        link = kel.peer.link
        assert link.counters["connections"] == 1 and link.counters["broken"] == 0 and link.counters["pings"] >= 2
    finally:
        kel.peer.stop()
        seed.stop()


def test_a_blob_that_does_not_hash_to_the_signed_content_id_is_not_installed(frames):
    key = SigningKey.generate()
    policy = _policy([key], wire=2, learner_serves=0)
    shape = frames["shape"]
    seed, addr = _seed(policy, key, shape)
    kel = _learner(policy, [addr], shape, node_id=1_000_014)
    try:
        entry = seed.add_frame(frames["full0"])
        held = seed._store.get(entry["cid"])
        first = bytes(held.chunks[0])
        held.chunks[0] = bytes([first[0] ^ 1]) + first[1:]             # the store gives one wrong byte
        assert kel.pull([WK]) == 0
        assert WK not in kel.versions
        assert kel.peer.stats["blobs_failed"] == 1 and kel.peer.stats["bytes_wasted"] > 0 and kel.peer.stats["blobs"] == 0
        assert kel.stub.calls == 1 and kel.stats["peer_keys_taken_from_the_relay_instead"] == 1
    finally:
        kel.peer.stop()
        seed.stop()


def test_when_its_seed_is_gone_the_learner_dials_the_next_one(frames):
    k1, k2 = SigningKey.generate(), SigningKey.generate()
    policy = _policy([k1, k2], wire=2, learner_serves=0)
    shape = frames["shape"]
    s1, a1 = _seed(policy, k1, shape)
    s2, a2 = _seed(policy, k2, shape)
    kel = _learner(policy, [a1, a2], shape, node_id=1_000_016)       # an even id: the first seed first
    try:
        for s in (s1, s2):
            s.add_frame(frames["full0"])
            s.add_frame(frames["d1"])
        assert kel.pull([WK]) == 2
        first = s1 if s1.totals["bytes_to_seed_only_learners"] else s2
        other = s2 if first is s1 else s1
        assert other.totals["bytes_to_seed_only_learners"] == 0
        first.stop()
        other.add_frame(frames["d2"])
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and kel.versions[WK][0] < 2:
            kel.pull([WK])
            time.sleep(0.2)
        assert kel.versions[WK] == (2, frames["checksum"][2])
        assert other.totals["bytes_to_seed_only_learners"] > 0 and kel.peer.link.counters["connections"] >= 2
        assert kel.peer.stats["bytes_from_peers"] == 0
    finally:
        kel.peer.stop()
        s1.stop()
        s2.stop()


def test_absent_the_key_a_learner_serves_as_before_and_a_seed_gives_no_pieces_this_way(frames):
    key = SigningKey.generate()
    policy = _policy([key], wire=2)
    assert policy.learner_serves == 1
    shape = frames["shape"]
    seed, addr = _seed(policy, key, shape)
    kel = _learner(policy, [addr], shape, node_id=1_000_017)
    try:
        assert not kel.peer.seed_only and kel.peer.link is None
        entry = seed.add_frame(frames["full0"])
        assert kel.pull([WK]) == 1
        assert kel.peer.node._listener is not None and kel.peer.node.addr       # today's learner listens
        got = kel.peer.seed_call({"op": "expert_chunk", "cid": entry["cid"], "i": 0})
        assert got is not None and got[0].get("ok") is False and got[0].get("why") == "not sealed"
        assert seed.totals["bytes_to_seed_only_learners"] == 0
    finally:
        kel.peer.stop()
        seed.stop()


def test_the_sealed_value_is_checked():
    key = bytes(SigningKey.generate().verify_key).hex()
    for bad in (2, -1, "no", True, 0.5):
        with pytest.raises(EDS.ExpertSwarmError):
            EDS.sealed_expert_swarm(EDS.seal_values({"wire": 2, "learner_serves": bad}, [key]))
    with pytest.raises(EDS.ExpertSwarmError):                                   # wire 1 is a connection per request
        EDS.sealed_expert_swarm(EDS.seal_values({"wire": 1, "learner_serves": 0}, [key]))
    assert EDS.sealed_expert_swarm(EDS.seal_values({"wire": 1, "learner_serves": 1}, [key])).learner_serves == 1
