"""Peer-assisted fetch of signed blobs (sealed ``legacy_trunk_home.trunk_swarm``; TRUNK_SWARM.md).

Every node here is a real ``SwarmNode`` / ``SwarmSeed`` with its own TCP listener; the hostile peers
are separate ``HostileSwarmNode`` objects with their own listeners (the simulator's attacker)."""
from __future__ import annotations

import os
import socket
import time

import pytest
from nacl.signing import SigningKey

from mesh.participant.backends.synthetic.swarm_faults import HostileSwarmNode
from mesh.runtime.trunk_syncer import swarm


def _cfg(key: SigningKey, **kw) -> swarm.SwarmConfig:
    base = dict(v=1, chunk_bytes=256, peer_deadline_ms=1500, chunk_timeout_ms=200, max_parallel=4, max_peers=16,
                seed_copies=1, upload_slots=4, free_chunks=4, peer_rate_chunks_s=1000, strikes_to_ban=1, ban_s=60,
                hold_blobs=16, seed_keys=[bytes(key.verify_key).hex()])
    base.update(kw)
    cfg = swarm.config_from_sealed(base)
    assert cfg is not None
    return cfg


@pytest.fixture()
def world():
    made = []

    def make(kind, *args, **kwargs):
        node = kind(*args, **kwargs)
        node.start()
        made.append(node)
        return node

    yield make
    for node in made:
        node.stop()


def test_chunk_list_is_bound_to_the_sealed_seed_keys_and_to_the_blob():
    key, other = SigningKey.generate(), SigningKey.generate()
    blob = os.urandom(1000)
    cl = swarm.chunk_list_of(blob, 256)
    assert cl.n == 4 and cl.chunk_len(3) == 1000 - 3 * 256
    signed = swarm.sign_chunk_list(cl, key)
    assert swarm.verify_chunk_list(signed, [bytes(key.verify_key)], expect_cid=cl.cid) == cl
    with pytest.raises(swarm.SwarmError):                      # signed by a key that is not sealed
        swarm.verify_chunk_list(signed, [bytes(other.verify_key)], expect_cid=cl.cid)
    with pytest.raises(swarm.SwarmError):                      # a list for another blob
        swarm.verify_chunk_list(signed, [bytes(key.verify_key)], expect_cid=swarm.cid_of(b"x"))
    bad = bytearray(signed)
    bad[40] ^= 1
    with pytest.raises(swarm.SwarmError):                      # one digest changed after signing
        swarm.verify_chunk_list(bytes(bad), [bytes(key.verify_key)], expect_cid=cl.cid)


def test_sealed_value_is_validated_and_absent_means_off():
    key = SigningKey.generate()
    assert swarm.config_from_sealed(None) is None
    good = {"v": 1, "seed_keys": [bytes(key.verify_key).hex()]}
    assert swarm.config_from_sealed(good).chunk_bytes == 1 << 20
    for bad in ({"v": 2, "seed_keys": good["seed_keys"]}, {"v": 1}, {"v": 1, "seed_keys": []},
                {"v": 1, "seed_keys": ["zz"]}, dict(good, chunk_bytes=1), dict(good, max_parallel=True),
                dict(good, surprise=1), []):
        with pytest.raises(ValueError):
            swarm.validate_sealed(bad)


def test_the_seed_uploads_one_copy_and_later_learners_take_everything_from_peers(world):
    key = SigningKey.generate()
    cfg = _cfg(key)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 12 + 77)
    cid = seed.add_blob(blob)
    nodes = [world(swarm.SwarmNode, 100 + i, cfg, [seed.addr]) for i in range(6)]
    first = nodes[0].fetch(cid)
    assert first.blob == blob and first.bytes_seed == len(blob) and first.bytes_peer == 0
    for node in nodes[1:]:
        res = node.fetch(cid)
        assert res.blob == blob
        assert res.bytes_seed == 0 and res.bytes_seed_forced == 0 and res.bytes_peer == len(blob)
        assert not res.used_deadline
    # the seed's own count: one copy of the blob for six learners, never more than its budget
    assert seed.counters["bytes_served_budget"] == len(blob)
    assert seed.counters["bytes_served_forced"] == 0
    assert sum(n.counters["bytes_served"] for n in nodes) == 5 * len(blob)


def test_a_peer_serving_garbage_is_detected_at_the_chunk_and_never_asked_again(world):
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=1)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 10)
    cid = seed.add_blob(blob)
    liar = world(HostileSwarmNode, 666, cfg, [seed.addr], fault="garbage")
    liar._peers(cid, True)                                     # announces a blob it does not hold
    honest = world(swarm.SwarmNode, 101, cfg, [seed.addr])
    res = honest.fetch(cid)
    assert res.blob == blob                                     # nothing corrupted
    assert res.banned_garbage == 1
    assert res.bytes_wasted == 256                              # exactly one bad chunk was paid for
    assert liar.counters["garbage_chunks_served"] == 1          # banned locally after the first one
    assert honest._is_banned(666)
    blob2 = os.urandom(256 * 6)
    cid2 = seed.add_blob(blob2)
    liar._peers(cid2, True)
    res2 = honest.fetch(cid2)
    assert res2.blob == blob2 and res2.bytes_wasted == 0        # the ban holds for the next blob
    assert liar.counters["garbage_chunks_served"] == 1


def test_a_stalling_peer_costs_one_timeout_and_is_banned(world):
    # the first ban policy (ban_policy 1); the default now is tested in test_trunk_swarm_bans.py
    key = SigningKey.generate()
    cfg = _cfg(key, chunk_timeout_ms=150, peer_deadline_ms=3000, ban_policy=1)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 10)
    cid = seed.add_blob(blob)
    staller = world(HostileSwarmNode, 667, cfg, [seed.addr], fault="stall")
    staller._peers(cid, True)
    honest = world(swarm.SwarmNode, 102, cfg, [seed.addr])
    t0 = time.monotonic()
    res = honest.fetch(cid)
    took = time.monotonic() - t0
    assert res.blob == blob
    assert res.banned_stall == 1 and honest._is_banned(667)
    assert not res.used_deadline and took < 1.5                 # one timeout, not the deadline
    assert staller.counters["hostile_requests"] == 1


def test_a_learner_surrounded_by_hostile_peers_still_gets_the_blob_from_the_seed_after_the_deadline(world):
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=0, peer_deadline_ms=600, chunk_timeout_ms=100)   # the seed's budget is spent
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 9 + 5)
    cid = seed.add_blob(blob)
    for i in range(8):                                          # every announced peer is hostile
        bad = world(HostileSwarmNode, 700 + i, cfg, [seed.addr], fault="garbage" if i % 2 else "stall")
        bad._peers(cid, True)
    honest = world(swarm.SwarmNode, 103, cfg, [seed.addr])
    t0 = time.monotonic()
    res = honest.fetch(cid)
    took = time.monotonic() - t0
    assert res.blob == blob
    assert res.used_deadline and res.bytes_peer == 0
    assert res.bytes_seed_forced == len(blob) and res.bytes_seed == 0
    assert seed.counters["bytes_served_forced"] == len(blob)
    assert took < 0.6 + 2.0                                     # the deadline plus the forced fetch
    assert res.banned_garbage + res.banned_stall >= 1


def test_without_a_reachable_seed_the_fetch_fails_fast_and_installs_nothing(world):
    key = SigningKey.generate()
    cfg = _cfg(key, peer_deadline_ms=300, chunk_timeout_ms=100)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead = f"127.0.0.1:{sock.getsockname()[1]}"
    sock.close()
    node = world(swarm.SwarmNode, 104, cfg, [dead])
    res = node.fetch(swarm.cid_of(b"whatever"))
    assert res.blob is None and res.why == "no_chunk_list"      # the caller falls back to the relay RPC
    assert res.seconds < 2.0


def test_a_chunk_list_signed_by_an_unsealed_key_is_refused(world):
    key, rogue = SigningKey.generate(), SigningKey.generate()
    cfg = _cfg(key, peer_deadline_ms=300, chunk_timeout_ms=100)
    rogue_seed = world(swarm.SwarmSeed, cfg, rogue)             # signs with a key the run did not seal
    blob = os.urandom(600)
    cid = rogue_seed.add_blob(blob)
    node = world(swarm.SwarmNode, 105, cfg, [rogue_seed.addr])
    res = node.fetch(cid)
    assert res.blob is None and node.counters["bad_chunk_list"] >= 1


def test_a_requester_that_only_takes_is_refused_while_the_node_is_busy(world):
    key = SigningKey.generate()
    cfg = _cfg(key, upload_slots=2, free_chunks=2)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 8)
    cid = seed.add_blob(blob)
    node = world(swarm.SwarmNode, 106, cfg, [seed.addr])
    assert node.fetch(cid).blob == blob
    ask = lambda who, i: swarm.request(node.addr, {"op": "get", "cid": cid, "i": i, "from": who}, timeout_s=1.0)[0]
    for i in range(3):                                          # idle node: anybody is served
        assert ask(900, i)["ok"]
    node._busy_slots = 2                                        # more than half of its slots are in use
    node._taken[901] = 5                                        # 901 delivered chunks to this node before
    assert ask(900, 3) == {"ok": False, "why": "choked", "n": 0}   # took 3, gave 0, allowance 2
    assert ask(901, 3)["ok"]                                    # a peer that gives is still served
    assert node.counters["refused_choked"] == 1
    node._busy_slots = 0


def test_one_requester_cannot_take_more_than_the_sealed_rate(world):
    key = SigningKey.generate()
    cfg = _cfg(key, peer_rate_chunks_s=2)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 8)
    cid = seed.add_blob(blob)
    node = world(swarm.SwarmNode, 107, cfg, [seed.addr])
    assert node.fetch(cid).blob == blob
    answers = [swarm.request(node.addr, {"op": "get", "cid": cid, "i": i, "from": 950}, timeout_s=1.0)[0] for i in range(6)]
    assert sum(1 for a in answers if a["ok"]) <= 3
    assert any(a.get("why") == "rate" for a in answers)
    other = swarm.request(node.addr, {"op": "get", "cid": cid, "i": 0, "from": 951}, timeout_s=1.0)[0]
    assert other["ok"]                                          # the limit is per requester


def test_many_learners_at_once_with_a_fifth_hostile(world):
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=2, peer_deadline_ms=4000, chunk_timeout_ms=150, max_parallel=4)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 24)
    cid = seed.add_blob(blob)
    import threading

    honest = [world(swarm.SwarmNode, 200 + i, cfg, [seed.addr]) for i in range(16)]
    hostile = [world(HostileSwarmNode, 300 + i, cfg, [seed.addr], fault="garbage" if i % 2 else "stall") for i in range(4)]
    out: dict[int, swarm.FetchResult] = {}
    threads = [threading.Thread(target=lambda n=n: out.__setitem__(n.node_id, n.fetch(cid))) for n in honest + hostile]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert all(out[n.node_id].blob == blob for n in honest)     # every honest learner installed the right bytes
    seed_bytes = seed.counters["bytes_served_budget"] + seed.counters["bytes_served_forced"]
    total = 20 * len(blob)
    assert seed.counters["bytes_served_budget"] <= 2 * len(blob)
    assert seed_bytes < 0.5 * total                             # most bytes moved between learners


# --------------------------------------------------------------------------
# the sealed key and the simulator's learner
# --------------------------------------------------------------------------

BLOB = 256 * 5 + 40


def _pub_blob(fid: int, v: int) -> bytes:
    return (f"{fid}:{v}:".encode() * BLOB)[:BLOB]


class _FakeRelay:
    """The learner transport's read call over records 1..head; counts what was asked with blobs."""

    def __init__(self, head: int) -> None:
        from types import SimpleNamespace as NS

        from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, cid_of

        self.head = head
        self.calls: list[tuple] = []
        self.last_record_proofs: dict = {}
        self._rec = lambda fid, v: NS(
            version=v, kind=KIND_UPDATE, blob_cid=cid_of(_pub_blob(fid, v)), digest=f"d{fid}-{v}",
            prev_digest=f"d{fid}-{v - 1}", term=1, contributors=(), stats={}, canonical_bytes=lambda: b"r" * 300)

    def poll_records(self, fid, since, *, max_records=0, include_blobs=True):
        self.calls.append((fid, since, max_records, include_blobs))
        out = []
        for v in range(int(since) + 1, self.head + 1):
            if max_records and len(out) >= max_records:
                break
            out.append((self._rec(fid, v), _pub_blob(fid, v) if include_blobs else None))
        return out


def _sim_learner(tmp_path, relay, node, node_id=777):
    from types import SimpleNamespace as NS

    from mesh.participant.backends.synthetic.learner import LearnerTelemetry, SyntheticLearner

    fids = [0, 1]
    fake = NS(
        _trunk_transport=relay, _install_on_turn=False, _swarm=node,
        telemetry=LearnerTelemetry(label=f"t{node_id}", participant_id="p", node_id=node_id, incarnation=1),
        layouts={f: None for f in fids}, _frag_version={f: 0 for f in fids},
        _frag_digest={f: f"d{f}-0" for f in fids}, _frag_term={f: 1 for f in fids},
        _frag_cov={f: (1, 0, f"d{f}-0") for f in fids}, _seen_receipt_keys=set(),
        _journal_path=tmp_path / f"journal_{node_id}.jsonl", _coverage_plan_of=lambda fid, rec: (1, 0, f"d{fid}-0"),
    )
    fake._poll_records_swarm = SyntheticLearner._poll_records_swarm.__get__(fake)
    return fake


def test_the_key_is_absent_by_default_derives_nothing_and_is_validated():
    from mesh.control import trunk_authority as TA
    from mesh.runtime.trunk_syncer import successor

    key = SigningKey.generate()
    good = {"v": 1, "seed_keys": [bytes(key.verify_key).hex()], "chunk_bytes": 4096}
    assert "trunk_swarm" in TA._OPTIONAL_CONFIG_KEYS
    base = {"legacy_trunk_home": {"max_cohort_per_round": 64, "coverage_spread": True}}
    sealed = {"legacy_trunk_home": dict(base["legacy_trunk_home"], trunk_swarm=good)}
    assert TA.sealed_scale_env(sealed) == TA.sealed_scale_env(base)          # no environment variable is derived
    assert not any("SWARM" in k for k in successor.pins("home", profile="eight-bee-successor-v4"))
    assert not any("SWARM" in k for k in successor.pins("box", profile="eight-bee-successor-v4"))
    import inspect

    src = inspect.getsource(TA.validate)
    assert "_swarm.validate_sealed(cfg[\"trunk_swarm\"])" in src
    assert "trunk_swarm with install_on_turn is not built" in src


def test_a_learner_without_the_key_never_starts_a_node(tmp_path):
    from types import SimpleNamespace as NS

    from mesh.participant.backends.synthetic.learner import SyntheticLearner

    fake = NS(_swarm=None, endpoints=NS(swarm_seeds=("127.0.0.1:1",)), behavior=NS(swarm_fault="none"),
              telemetry=NS(node_id=5))
    SyntheticLearner._start_swarm(fake, None)                                  # key absent
    assert fake._swarm is None
    key = SigningKey.generate()
    fake.endpoints = NS(swarm_seeds=())
    SyntheticLearner._start_swarm(fake, {"v": 1, "seed_keys": [bytes(key.verify_key).hex()]})   # no seed known
    assert fake._swarm is None


def test_the_simulators_learner_takes_no_blob_from_the_relay_when_the_swarm_delivers(world, tmp_path):
    from mesh.participant.backends.synthetic.learner import SyntheticLearner

    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=1)
    seed = world(swarm.SwarmSeed, cfg, key)
    head = 4
    for fid in (0, 1):
        for v in range(1, head + 1):
            seed.add_blob(_pub_blob(fid, v))
    total = 2 * head * BLOB
    learners = []
    for i in range(3):
        relay = _FakeRelay(head)
        fake = _sim_learner(tmp_path, relay, world(swarm.SwarmNode, 800 + i, cfg, [seed.addr]), node_id=800 + i)
        for fid in fake.layouts:
            SyntheticLearner._poll_single_fragment(fake, fid)
        learners.append((fake, relay))
        tel = fake.telemetry
        assert tel.installs == 2 * head and tel.bytes_received == total       # every version installed, as without the key
        assert all(not c[3] for c in relay.calls)                              # the relay was asked for records only
        assert tel.swarm_bytes_relay == 0 and tel.swarm_fetch_failed == 0
        assert tel.swarm_bytes_peer + tel.swarm_bytes_seed == total
    assert learners[0][0].telemetry.swarm_bytes_seed == total                  # the first one seeds from the relay host
    for fake, _relay in learners[1:]:
        assert fake.telemetry.swarm_bytes_peer == total and fake.telemetry.swarm_bytes_seed == 0
    assert seed.counters["bytes_served_budget"] == total                       # one copy left the trusted side


def test_the_simulators_learner_falls_back_to_the_relay_when_no_seed_answers(world, tmp_path):
    from mesh.participant.backends.synthetic.learner import SyntheticLearner

    key = SigningKey.generate()
    cfg = _cfg(key, peer_deadline_ms=200, chunk_timeout_ms=60)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead = f"127.0.0.1:{sock.getsockname()[1]}"
    sock.close()
    relay = _FakeRelay(2)
    fake = _sim_learner(tmp_path, relay, world(swarm.SwarmNode, 810, cfg, [dead]), node_id=810)
    for fid in fake.layouts:
        SyntheticLearner._poll_single_fragment(fake, fid)
    tel = fake.telemetry
    assert tel.installs == 4 and tel.bytes_received == 4 * BLOB
    assert tel.swarm_fetch_failed == 4 and tel.swarm_bytes_relay == 4 * BLOB
    assert sum(1 for c in relay.calls if c[3]) == 4                            # one relay read with its blob per version


def test_the_launcher_carries_the_sealed_map_into_the_run_policy_and_nothing_when_absent():
    """Found by the first kit run of the key: the launcher copied only flags and numbers from the
    template into the sealed policy, the map was dropped, and the seeds refused to start."""
    from ops.launch.fine3.launch_common import _apply_sealed_trunk_scale_policy as apply

    key = SigningKey.generate()
    value = {"v": 1, "seed_keys": [bytes(key.verify_key).hex()], "chunk_bytes": 256}
    sealed = apply({}, {"coverage_spread": True, "trunk_swarm": value}, explicit_trunk_homes=None, n_homes=3)
    assert sealed.get("trunk_swarm") == value and sealed["trunk_swarm"] is not value
    assert "trunk_swarm" not in apply({}, {"coverage_spread": True}, explicit_trunk_homes=None, n_homes=3)


def test_a_seed_that_does_not_hold_the_blob_yet_is_waited_for_briefly_not_until_the_deadline(world):
    """The first kit run with seeds that could not read their relay: every fetch waited the whole peer
    deadline before the relay RPC was used. The wait for a seed that answers "unknown" is its own limit."""
    key = SigningKey.generate()
    cfg = _cfg(key, peer_deadline_ms=3000, seed_wait_ms=200)
    seed = world(swarm.SwarmSeed, cfg, key)                     # alive, holds nothing
    node = world(swarm.SwarmNode, 108, cfg, [seed.addr])
    res = node.fetch(swarm.cid_of(b"not there yet"))
    assert res.blob is None and res.why == "no_chunk_list"
    assert res.seconds < 1.0
    late = os.urandom(700)
    cid = swarm.cid_of(late)
    import threading

    threading.Timer(0.1, lambda: seed.add_blob(late)).start()   # the seed reads it from its relay a moment later
    res2 = node.fetch(cid)
    assert res2.blob == late


def test_a_chunk_whose_copies_went_to_peers_that_keep_them_is_served_again_after_enough_refusals(world):
    """First kit runs with a fifth of the learners hostile: the seeds' budgeted copies of some chunks went to
    hostile peers and honest learners ran to the deadline for them. With seed_refill_after sealed, a seed
    serves such a chunk once more when that many DIFFERENT learners have been refused it."""
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=1, seed_refill_after=3)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 4)
    cid = seed.add_blob(blob)
    ask = lambda who: swarm.request(seed.addr, {"op": "get", "cid": cid, "i": 0, "from": who}, timeout_s=1.0)[0]
    assert ask(1)["ok"]                                         # the budgeted copy
    assert ask(2).get("why") == "budget" and ask(2).get("why") == "budget"   # the same learner asking twice counts once
    assert ask(3).get("why") == "budget"
    again = ask(4)                                              # the third different learner refused: one more copy
    assert again["ok"] and again["forced"] is False
    assert ask(5).get("why") == "budget"                        # and the count starts over
    assert seed.counters["bytes_served_refill"] == 256 and seed.counters["bytes_served_budget"] == 256
    never = world(swarm.SwarmSeed, _cfg(key, seed_copies=1), key)   # without the limit sealed: never
    cid2 = never.add_blob(blob)
    got = [swarm.request(never.addr, {"op": "get", "cid": cid2, "i": 0, "from": w}, timeout_s=1.0)[0]["ok"] for w in range(1, 9)]
    assert got == [True] + [False] * 7


def test_a_large_blob_goes_from_file_to_file_and_a_learner_that_holds_it_serves_it(world, tmp_path):
    """The initial model state a joiner downloads is files of gigabytes: held, served and received from
    disk, never in memory; every chunk checked against the signed list and the whole file against its
    content id; a learner that already holds the file serves it."""
    key = SigningKey.generate()
    cfg = _cfg(key, chunk_bytes=64 << 10, seed_copies=0, chunk_timeout_ms=1000, peer_deadline_ms=20000)   # the seed gives no chunk inside its budget
    seed = world(swarm.SwarmSeed, cfg, key)
    src = tmp_path / "state.bin"
    data = os.urandom(3 * (1 << 20) + 12345)
    src.write_bytes(data)
    cid = seed.add_file(str(src))
    assert cid == swarm.cid_of(data) and seed.counters["files_held"] == 1
    # a learner that joined earlier holds the same file already: it serves it after checking it against the list
    veteran = world(swarm.SwarmNode, 301, cfg, [seed.addr])
    own = tmp_path / "veteran_copy.bin"
    own.write_bytes(data)
    assert veteran.hold_file(str(own), veteran._manifest(cid)[1]) == cid
    veteran._peers(cid, True)
    liar = world(HostileSwarmNode, 666, cfg, [seed.addr], fault="garbage")
    liar._peers(cid, True)
    joiner = world(swarm.SwarmNode, 302, cfg, [seed.addr])
    dest = tmp_path / "joiner.bin"
    res = joiner.fetch_file(cid, str(dest), deadline_s=20.0)
    assert res.blob is None and res.path == str(dest) and dest.read_bytes() == data
    # all of it from the learner that holds it, none from the trusted host; the liar cost one chunk
    assert res.bytes_peer == len(data) and res.bytes_seed == 0 and res.bytes_seed_forced == 0 and not res.used_deadline
    assert res.banned_garbage == 1 and res.bytes_wasted <= 2 * (64 << 10)
    # a second joiner takes it from the two holders
    dest2 = tmp_path / "joiner2.bin"
    second = world(swarm.SwarmNode, 303, cfg, [seed.addr])
    res2 = second.fetch_file(cid, str(dest2), deadline_s=20.0)
    assert res2.path == str(dest2) and dest2.read_bytes() == data and res2.bytes_peer == len(data)
    assert seed.counters["bytes_served_budget"] == 0 and seed.counters["bytes_served_forced"] == 0
    assert veteran.counters["bytes_served"] + joiner.counters["bytes_served"] == 2 * len(data)
    # a file that differs from the signed list is not served
    wrong = tmp_path / "wrong.bin"
    wrong.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(swarm.SwarmError):
        world(swarm.SwarmNode, 304, cfg, [seed.addr]).hold_file(str(wrong), veteran._manifest(cid)[1])


def test_a_learners_node_may_hold_fewer_blobs_than_a_seed(world):
    key = SigningKey.generate()
    cfg = _cfg(key, hold_blobs=16, node_hold_blobs=2)
    seed = world(swarm.SwarmSeed, cfg, key)
    node = world(swarm.SwarmNode, 401, cfg, [seed.addr])
    cids = [seed.add_blob(os.urandom(700)) for _ in range(5)]
    for cid in cids:
        assert node.fetch(cid).blob is not None
    assert len(node._store.cids()) == 2 and len(seed._store.cids()) == 5      # the node keeps the newest two
    assert swarm.config_from_sealed({"v": 1, "seed_keys": [bytes(key.verify_key).hex()]}).node_hold_blobs == 0
