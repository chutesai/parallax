"""Peer-assisted fetch: a timeout is not a ban (TRUNK_SWARM.md, "false bans").

With 256 learner processes on eight cores the first swarm banned 51,000 to 71,000 peers "for
stalling" against about 25 real stallers: one request over the fixed chunk timeout banned its peer
for a minute or two. Here every node is a real ``SwarmNode`` with its own listener; slow and stalling
peers are separate node objects with their own listeners.

1. An honest peer that is slow once is asked again and delivers; it is never banned.
2. A peer that always answers slower than the base timeout is learned (its deadline grows with the
   latency observed), not banned.
3. A peer that never answers is still banned, after more than one event, and what it costs is bounded.
4. When most requests time out the cause is this host or the network, not the peers: nobody is banned
   (so a learner whose every peer stalls bans none of them either: it is bounded by the second request
   it sends elsewhere after the base timeout, and by the deadline).
5. Strikes fade: two timeouts far apart do not add up to a ban.
6. The first policy is still selectable (``ban_policy: 1``) and bans on one event, as it did.
"""
from __future__ import annotations

import os
import socket
import time

import pytest
from nacl.signing import SigningKey

from mesh.participant.backends.synthetic.swarm_faults import HostileSwarmNode
from mesh.runtime.trunk_syncer import swarm


def _cfg(key: SigningKey, **kw) -> swarm.SwarmConfig:
    base = dict(v=1, chunk_bytes=256, peer_deadline_ms=4000, chunk_timeout_ms=150, max_parallel=2, max_peers=16,
                seed_copies=0, upload_slots=8, free_chunks=1 << 16, peer_rate_chunks_s=1000, strikes_to_ban=1, ban_s=60,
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


class _SlowNode(swarm.SwarmNode):
    """An honest holder whose answers to ``get`` take ``delay_s``: the first ``slow_first`` of them, or
    all of them when ``slow_first`` is None."""

    def __init__(self, *args, delay_s: float, slow_first: int | None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.delay_s, self.slow_first, self.gets = float(delay_s), slow_first, 0
        self.io_timeout_s = max(self.io_timeout_s, 4 * self.delay_s)      # it serves patiently

    def _serve(self, sock: socket.socket, header: dict, payload: bytes) -> None:
        if header.get("op") == "get":
            self.gets += 1
            if self.slow_first is None or self.gets <= self.slow_first:
                time.sleep(self.delay_s)
        super()._serve(sock, header, payload)


def _holder(world, kind, node_id, cfg, seed, cid, blob, **kw):
    node = world(kind, node_id, cfg, [seed.addr], **kw)
    _cl, signed = node._manifest(cid)
    node.hold(blob, signed)
    node._peers(cid, True)
    return node


def test_an_honest_peer_that_is_slow_once_is_asked_again_and_never_banned(world):
    key = SigningKey.generate()
    cfg = _cfg(key)                                             # the seed gives nothing inside its budget
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 12)
    cid = seed.add_blob(blob)
    slow = _holder(world, _SlowNode, 301, cfg, seed, cid, blob, delay_s=0.4, slow_first=1)
    node = world(swarm.SwarmNode, 201, cfg, [seed.addr])
    res = node.fetch(cid)
    assert res.blob == blob
    assert res.banned_stall == 0 and not node._is_banned(301), "one slow answer banned an honest peer"
    assert res.bytes_peer == len(blob) and res.bytes_seed_forced == 0 and not res.used_deadline
    assert node.counters["peer_timeouts"] >= 1


def test_a_peer_slower_than_the_base_timeout_is_learned_not_banned(world):
    key = SigningKey.generate()
    cfg = _cfg(key, chunk_timeout_ms=100, chunk_timeout_max_ms=3000, peer_deadline_ms=8000, max_parallel=1)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 8)
    cid = seed.add_blob(blob)
    slow = _holder(world, _SlowNode, 302, cfg, seed, cid, blob, delay_s=0.25, slow_first=None)
    node = world(swarm.SwarmNode, 202, cfg, [seed.addr])
    res = node.fetch(cid)
    assert res.blob == blob and res.banned_stall == 0 and not node._is_banned(302)
    assert res.bytes_peer == len(blob) and not res.used_deadline
    assert node.peer_timeout_s(302) > 0.25                       # its deadline now covers what it was seen to need
    assert slow.gets <= len(blob) // 256 + 4                     # a few requests were lost learning it, not dozens


def test_a_peer_that_never_answers_is_banned_after_more_than_one_event_and_its_cost_is_bounded(world):
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=1, peer_deadline_ms=6000)
    seed = world(swarm.SwarmSeed, cfg, key)
    staller = world(HostileSwarmNode, 667, cfg, [seed.addr], fault="stall")
    honest = world(swarm.SwarmNode, 340, cfg, [seed.addr])       # an honest holder of every blob: most requests are answered
    node = world(swarm.SwarmNode, 203, cfg, [seed.addr])
    asked_when_banned = None
    for round_ in range(14):
        blob = os.urandom(256 * 10)
        cid = seed.add_blob(blob)
        honest.hold(blob, honest._manifest(cid)[1])
        honest._peers(cid, True)
        staller._peers(cid, True)
        t0 = time.monotonic()
        res = node.fetch(cid)
        assert res.blob == blob and not res.used_deadline and time.monotonic() - t0 < 3.0
        if node._is_banned(667):
            if asked_when_banned is None:
                asked_when_banned = (round_, staller.counters["hostile_requests"])
            elif round_ >= asked_when_banned[0] + 2:
                break
        time.sleep(0.4)                                          # past the time it is left alone after a strike
    assert asked_when_banned is not None, "a peer that never answers was never banned"
    # banned only after at least two unanswered requests, after a handful at most, and not asked since
    assert node.counters["banned_stall"] == 1
    # (with the time a never-delivering peer is left alone between requests, the two strikes that ban it can
    # take one or two requests more than without: 5 was seen in two of three runs)
    assert 2 <= asked_when_banned[1] <= 6
    assert staller.counters["hostile_requests"] == asked_when_banned[1]


def test_when_most_requests_time_out_nobody_is_banned(world):
    key = SigningKey.generate()
    cfg = _cfg(key, chunk_timeout_ms=60, chunk_timeout_max_ms=120, peer_deadline_ms=1500, max_parallel=4)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 8)
    cid = seed.add_blob(blob)
    peers = [_holder(world, _SlowNode, 310 + i, cfg, seed, cid, blob, delay_s=0.5, slow_first=None) for i in range(6)]
    node = world(swarm.SwarmNode, 204, cfg, [seed.addr])
    res = node.fetch(cid)
    assert res.blob == blob and res.used_deadline                # nothing lost: the seed serves after the deadline
    assert res.banned_stall == 0 and not any(node._is_banned(p.node_id) for p in peers)
    assert node.counters["strikes_not_counted_most_requests_failing"] >= 1


def test_strikes_fade(world):
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=1, strike_decay_s=1, peer_deadline_ms=6000)
    seed = world(swarm.SwarmSeed, cfg, key)
    node = world(swarm.SwarmNode, 205, cfg, [seed.addr])
    honest = []
    for i in range(3):                                           # enough honest traffic that strikes count
        blob = os.urandom(256 * 6)
        cid = seed.add_blob(blob)
        honest.append(_holder(world, swarm.SwarmNode, 320 + i, cfg, seed, cid, blob))
        assert node.fetch(cid).blob == blob
    node._note_peer_failure(999, None)
    assert not node._is_banned(999) and node.strikes_of(999) == pytest.approx(1.0, abs=0.1)
    time.sleep(2.2)                                              # two half-lives
    assert node.strikes_of(999) < 0.3
    node._note_peer_failure(999, None)
    assert not node._is_banned(999), "two timeouts far apart added up to a ban"
    node._note_peer_failure(999, None)                           # two in a row do
    assert node._is_banned(999)


def test_the_first_policy_is_still_selectable_and_bans_on_one_event(world):
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=1, ban_policy=1)
    seed = world(swarm.SwarmSeed, cfg, key)
    blob = os.urandom(256 * 10)
    cid = seed.add_blob(blob)
    staller = world(HostileSwarmNode, 668, cfg, [seed.addr], fault="stall")
    staller._peers(cid, True)
    node = world(swarm.SwarmNode, 206, cfg, [seed.addr])
    res = node.fetch(cid)
    assert res.blob == blob and res.banned_stall == 1 and node._is_banned(668)
    assert staller.counters["hostile_requests"] == 1


def test_the_new_limits_are_sealed_values_with_bounds():
    key = SigningKey.generate()
    good = {"v": 1, "seed_keys": [bytes(key.verify_key).hex()]}
    cfg = swarm.config_from_sealed(good)
    assert cfg.ban_policy == 2 and cfg.strike_decay_s == 30 and cfg.chunk_timeout_max_ms == 0
    assert swarm.config_from_sealed(dict(good, ban_policy=1)).ban_policy == 1
    for bad in (dict(good, ban_policy=0), dict(good, ban_policy=3), dict(good, strike_decay_s=0),
                dict(good, chunk_timeout_max_ms=-1), dict(good, ban_policy=True)):
        with pytest.raises(ValueError):
            swarm.validate_sealed(bad)


def test_a_peer_that_never_delivered_and_does_not_answer_is_left_alone_longer_each_time_whatever_else_fails(world):
    """Found at 256 learners with a fifth hostile (an internal lane): hostile peers announce every blob at once, so a
    new blob's first holders are mostly peers that answer nothing; while most requests fail nobody gets a
    strike, so they were asked again and again and never banned. Now a peer from which nothing ever came
    is left alone for a time that doubles with every unanswered request, independently of how the other
    requests go and without a ban; one delivery clears it."""
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=1, peer_deadline_ms=6000)
    seed = world(swarm.SwarmSeed, cfg, key)
    stallers = [world(HostileSwarmNode, 700 + i, cfg, [seed.addr], fault="stall") for i in range(6)]
    node = world(swarm.SwarmNode, 203, cfg, [seed.addr])
    asked = []
    for _round in range(8):
        blob = os.urandom(256 * 6)
        cid = seed.add_blob(blob)
        for s in stallers:
            s._peers(cid, True)                               # every peer this node hears of answers nothing
        res = node.fetch(cid)
        assert res.blob == blob                               # from the seed, inside or after the deadline
        asked.append(sum(s.counters["hostile_requests"] for s in stallers))
    # most requests fail, so nobody is struck or banned (the rule of test 4 stands) ...
    assert node.counters["banned_stall"] == 0
    # ... but the stallers are not asked on and on: each was left alone longer after every unanswered request
    assert node.counters["unproven_backoffs"] == node.counters["peer_timeouts"] > 0
    assert sum(node._unproven_fail.get(700 + i, 0) for i in range(6)) == node.counters["unproven_backoffs"]
    assert max(node._unproven_fail.values()) >= 3            # the time it is left alone has doubled at least twice
    # 0.3, 0.6, 1.2, ... s apart: a handful per staller over the eight fetches (477 in all before the change),
    # and fewer in the second four fetches than in the first four
    assert asked[-1] <= 6 * 7, asked
    assert asked[-1] - asked[3] <= asked[3], asked
    # a delivery clears a peer: an honest holder that once failed to answer is asked again at once
    honest = world(swarm.SwarmNode, 340, cfg, [seed.addr])
    with node._lock:
        node._unproven_fail[340] = 5
        node._hold_until[340] = time.monotonic() + 0.3
    time.sleep(0.35)
    blob = os.urandom(256 * 6)
    cid = seed.add_blob(blob)
    honest.hold(blob, honest._manifest(cid)[1])
    honest._peers(cid, True)
    res = node.fetch(cid)
    assert res.blob == blob and res.bytes_peer > 0
    assert 340 not in node._unproven_fail and 340 not in node._hold_until
