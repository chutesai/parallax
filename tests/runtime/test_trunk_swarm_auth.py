"""Peer-assisted fetch with sealed ``auth: 1``: who may ask, announce and be listed (TRUNK_SWARM.md).

A learner proves to a seed that it holds an admitted node key and gets a ticket; every request, to a
seed or to another learner, carries the ticket and the key's signature over what is asked, of whom
and when. Every node here is a real ``SwarmNode`` / ``SwarmSeed`` with its own listener; the attacker
is a separate client with its own key that the run does not admit (and, once, a captured request).

1. Admitted learners fetch from the seed and from each other as before.
2. A key the run does not admit gets no ticket, so: no chunk list, no peer list, no chunk from a seed
   or a learner, and no place in the tracker.
3. A ticket signed by anything but a sealed seed key, for another run, expired, or for an id that is
   not the id of its key is refused.
4. A captured request cannot be used again at the node it was sent to, nor at another node.
5. An admitted learner is listed and credited under the id of ITS key only, whatever it claims.
6. A learner whose admission ends gets no new ticket.
7. Without the sealed value nothing changes: ids are taken on trust as in the prototype.
"""
from __future__ import annotations

import os
import time

import pytest
from nacl.signing import SigningKey

from mesh.runtime.trunk_syncer import swarm

RUN = "run-swarm-auth"


def _cfg(key: SigningKey, **kw) -> swarm.SwarmConfig:
    base = dict(v=1, chunk_bytes=256, peer_deadline_ms=2000, chunk_timeout_ms=300, max_parallel=4, max_peers=16,
                seed_copies=1, upload_slots=8, free_chunks=1 << 16, peer_rate_chunks_s=1000, hold_blobs=16, auth=1,
                seed_keys=[bytes(key.verify_key).hex()])
    base.update(kw)
    return swarm.config_from_sealed(base)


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


def _identity() -> swarm.SwarmIdentity:
    from mesh.wire import ids      # participant ids are derived from the key, as the run does

    seed = bytes(SigningKey.generate())
    ident = swarm.SwarmIdentity(run_id=RUN, seed=seed, participant_id=ids.participant_id(bytes(SigningKey(seed).verify_key)),
                                incarnation=1)
    return ident


def _fleet(world, n=3, **cfg_kw):
    key = SigningKey.generate()
    cfg = _cfg(key, **cfg_kw)
    admitted: set[bytes] = set()
    seed = world(swarm.SwarmSeed, cfg, key, run_id=RUN, admitted=lambda pid, inc, pub: bytes(pub) in admitted)
    idents = [_identity() for _ in range(n)]
    for ident in idents:
        admitted.add(ident.pubkey)
    nodes = [world(swarm.SwarmNode, ident.node_id, cfg, [seed.addr], identity=ident) for ident in idents]
    return key, cfg, seed, nodes, admitted


def test_admitted_learners_fetch_from_the_seed_and_from_each_other(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, n=4)
    blob = os.urandom(256 * 12 + 5)
    cid = seed.add_blob(blob)
    first = nodes[0].fetch(cid)
    assert first.blob == blob and first.bytes_seed == len(blob)
    for node in nodes[1:]:
        res = node.fetch(cid)
        assert res.blob == blob and res.bytes_peer == len(blob) and res.bytes_seed == 0
    assert seed.counters["tickets_issued"] == 4 and seed.counters["refused_auth"] == 0
    assert all(n.counters["refused_auth"] == 0 and n.counters["tickets_obtained"] == 1 for n in nodes)
    assert seed.counters["bytes_served_budget"] == len(blob)


class _Attacker:
    """A client with its own key that the run does not admit. It speaks the wire protocol directly."""

    def __init__(self, cfg, seed_addr):
        self.ident = _identity()
        self.cfg, self.seed_addr = cfg, seed_addr
        self.key = SigningKey(self.ident.seed)

    def ask(self, addr, header):
        head, body, _n = swarm.request(addr, header, timeout_s=1.0)
        return head, body

    def signed(self, addr, header, ticket, *, node=None, run=RUN):
        node = self.ident.node_id if node is None else node
        ts = int(time.time() * 1000)
        msg = swarm._request_message(run, node, addr, str(header.get("op")), str(header.get("cid", "")),
                                     int(header.get("i", -1)), str(header.get("addr", "")), ts)
        return dict(header, tk=ticket, ts=ts, to=addr, sig=bytes(self.key.sign(msg).signature).hex(), **{"from": node})

    def hello(self, *, node=None, pub=None):
        node = self.ident.node_id if node is None else node
        pub = self.ident.pubkey if pub is None else pub
        ts = int(time.time() * 1000)
        msg = swarm._hello_message(RUN, node, pub, self.ident.participant_id, 1, ts)
        return {"op": "ticket", "from": node, "pub": pub.hex(), "pid": self.ident.participant_id, "inc": 1, "ts": ts,
                "sig": bytes(self.key.sign(msg).signature).hex()}


def test_a_key_the_run_does_not_admit_gets_nothing_and_is_not_listed(world):
    key, cfg, seed, nodes, _adm = _fleet(world, n=2)
    blob = os.urandom(256 * 8)
    cid = seed.add_blob(blob)
    assert nodes[0].fetch(cid).blob == blob                       # an honest holder exists
    served_before = nodes[0].counters["chunks_served"]
    seed_served_before = seed.counters["bytes_served_budget"] + seed.counters["bytes_served_forced"]
    atk = _Attacker(cfg, seed.addr)

    # no ticket for a key the run does not admit
    head, _b = atk.ask(seed.addr, atk.hello())
    assert head == {"ok": False, "why": "not_admitted", "n": 0} and seed.counters["tickets_refused"] == 1
    # nor for an admitted learner's id claimed with the attacker's key (the id is derived from the key)
    head, _b = atk.ask(seed.addr, atk.hello(node=nodes[0].node_id))
    assert head["ok"] is False
    # nor with the victim's public key and the attacker's signature
    head, _b = atk.ask(seed.addr, atk.hello(node=nodes[0].node_id, pub=nodes[0].identity.pubkey))
    assert head["ok"] is False
    assert seed.counters["tickets_issued"] == 1 and seed.counters["tickets_refused"] == 3   # only the learner that fetched

    # without a ticket: nothing from the seed, nothing from a learner, no announce
    for addr, header in (
        (seed.addr, {"op": "manifest", "cid": cid, "from": atk.ident.node_id}),
        (seed.addr, {"op": "get", "cid": cid, "i": 0, "from": atk.ident.node_id, "force": True}),
        (seed.addr, {"op": "peers", "cid": cid, "from": atk.ident.node_id, "addr": "127.0.0.1:9", "announce": True, "max": 16}),
        (seed.addr, {"op": "peers", "cid": cid, "from": nodes[0].node_id, "addr": "127.0.0.1:9", "announce": True, "max": 16}),
        (nodes[0].addr, {"op": "get", "cid": cid, "i": 0, "from": nodes[1].node_id}),
        (nodes[0].addr, {"op": "have", "cid": cid, "from": nodes[1].node_id}),
    ):
        head, body = atk.ask(addr, header)
        assert head.get("ok") is False and head.get("why") == "auth" and body == b"", (addr, header["op"], head)
    # with a ticket it signed itself, or a real ticket's body with its own signature
    own = swarm.make_ticket(atk.key, RUN, atk.ident.node_id, atk.ident.pubkey, int(time.time() * 1000) + 600_000)
    real = dict(nodes[0]._my_ticket())
    forged = {"b": real["b"], "s": own["s"]}
    for ticket in (own, forged, {"b": "x", "s": "00"}, None, "ticket"):
        for addr, header in ((seed.addr, {"op": "get", "cid": cid, "i": 0, "force": True}),
                             (seed.addr, {"op": "peers", "cid": cid, "addr": "127.0.0.1:9", "announce": True, "max": 16}),
                             (nodes[0].addr, {"op": "get", "cid": cid, "i": 0})):
            head, body = atk.ask(addr, atk.signed(addr, header, ticket))
            assert head.get("ok") is False and head.get("why") == "auth" and body == b""
    # a real ticket of an admitted learner, with the attacker's signature under it
    head, body = atk.ask(nodes[0].addr, atk.signed(nodes[0].addr, {"op": "get", "cid": cid, "i": 0}, real, node=nodes[0].node_id))
    assert head.get("ok") is False and head.get("why") == "auth"

    # nothing was served to it, and the tracker lists only the learners that fetched
    assert nodes[0].counters["chunks_served"] == served_before
    assert seed.counters["bytes_served_budget"] + seed.counters["bytes_served_forced"] == seed_served_before
    listed = nodes[1]._peers(cid, False)
    assert set(listed) == {nodes[0].node_id} and "127.0.0.1:9" not in listed.values()
    assert nodes[1].fetch(cid).blob == blob                       # and the honest learners are not disturbed


def test_a_ticket_is_bound_to_the_sealed_seed_keys_the_run_its_key_and_its_time():
    key, other = SigningKey.generate(), SigningKey.generate()
    ident = _identity()
    now = 1_000_000
    good = swarm.make_ticket(key, RUN, ident.node_id, ident.pubkey, now + 1000)
    seed_keys = [bytes(key.verify_key)]
    assert swarm.verify_ticket(good, seed_keys, run_id=RUN, now_ms=now) == (ident.node_id, ident.pubkey, now + 1000)
    with pytest.raises(swarm.SwarmError):                         # expired
        swarm.verify_ticket(good, seed_keys, run_id=RUN, now_ms=now + 1000)
    with pytest.raises(swarm.SwarmError):                         # another run
        swarm.verify_ticket(good, seed_keys, run_id="another-run", now_ms=now)
    with pytest.raises(swarm.SwarmError):                         # a key that is not a sealed seed key
        swarm.verify_ticket(swarm.make_ticket(other, RUN, ident.node_id, ident.pubkey, now + 1000), seed_keys, run_id=RUN, now_ms=now)
    with pytest.raises(swarm.SwarmError):                         # an id that is not the id of the key
        swarm.verify_ticket(swarm.make_ticket(key, RUN, ident.node_id + 1, ident.pubkey, now + 1000), seed_keys, run_id=RUN, now_ms=now)
    for bad in ({}, {"b": good["b"]}, {"b": good["b"] + " ", "s": good["s"]}, {"b": good["b"], "s": "zz"}, [], None):
        with pytest.raises(swarm.SwarmError):
            swarm.verify_ticket(bad, seed_keys, run_id=RUN, now_ms=now)


def test_a_captured_request_cannot_be_used_again(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, n=3)
    blob = os.urandom(256 * 6)
    cid = seed.add_blob(blob)
    for node in nodes[:2]:
        assert node.fetch(cid).blob == blob                       # two holders
    a, b, c = nodes[2], nodes[0], nodes[1]
    # what a network observer sees when A asks B for chunk 0: A's ticket, time and signature
    ticket = a._my_ticket()
    ts = int(time.time() * 1000)
    captured = {"op": "get", "cid": cid, "i": 0, "from": a.node_id, "tk": ticket, "ts": ts, "to": b.addr,
                "sig": a._sign(swarm._request_message(RUN, a.node_id, b.addr, "get", cid, 0, "", ts))}
    head, body, _n = swarm.request(b.addr, captured, timeout_s=1.0)
    assert head.get("ok") is True and body == blob[:256]          # the original is served
    given = b._given[a.node_id]
    head, body, _n = swarm.request(b.addr, captured, timeout_s=1.0)
    assert head == {"ok": False, "why": "auth", "n": 0}           # the same request again: refused
    head, body, _n = swarm.request(c.addr, dict(captured), timeout_s=1.0)
    assert head.get("ok") is False and head.get("why") == "auth"  # at another node: signed for B
    head, body, _n = swarm.request(c.addr, dict(captured, to=c.addr), timeout_s=1.0)
    assert head.get("ok") is False and head.get("why") == "auth"  # with the address rewritten: the signature fails
    head, body, _n = swarm.request(b.addr, dict(captured, i=1), timeout_s=1.0)
    assert head.get("ok") is False and head.get("why") == "auth"  # for another chunk: the signature fails
    old = dict(captured, ts=ts - 1000 * (cfg.clock_skew_s + 5))
    head, body, _n = swarm.request(b.addr, old, timeout_s=1.0)
    assert head.get("ok") is False                                 # outside the time window
    assert b._given[a.node_id] == given                            # nothing more was charged to A


def test_an_admitted_learner_is_listed_and_charged_under_the_id_of_its_own_key(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, n=3)
    blob = os.urandom(256 * 6)
    cid = seed.add_blob(blob)
    assert nodes[0].fetch(cid).blob == blob
    liar, victim = nodes[1], nodes[2]
    # the liar announces and asks while claiming the victim's id in the header
    ts = int(time.time() * 1000)
    header = {"op": "peers", "cid": cid, "from": victim.node_id, "addr": "127.0.0.1:1", "announce": True, "max": 16,
              "tk": liar._my_ticket(), "ts": ts, "to": seed.addr,
              "sig": liar._sign(swarm._request_message(RUN, liar.node_id, seed.addr, "peers", cid, -1, "127.0.0.1:1", ts))}
    head, _b, _n = swarm.request(seed.addr, header, timeout_s=1.0)
    assert head.get("ok") is True
    table = dict(seed._announced[cid])
    assert liar.node_id in table and victim.node_id not in table  # listed as itself, not as the victim
    ts = int(time.time() * 1000)
    get = {"op": "get", "cid": cid, "i": 0, "from": victim.node_id, "tk": liar._my_ticket(), "ts": ts, "to": nodes[0].addr,
           "sig": liar._sign(swarm._request_message(RUN, liar.node_id, nodes[0].addr, "get", cid, 0, "", ts))}
    head, body, _n = swarm.request(nodes[0].addr, get, timeout_s=1.0)
    assert head.get("ok") is True
    assert nodes[0]._given[liar.node_id] == 1 and nodes[0]._given[victim.node_id] == 0


def test_a_learner_whose_admission_ended_gets_no_new_ticket(world):
    _key, cfg, seed, nodes, admitted = _fleet(world, n=2, ticket_ttl_s=30)
    blob = os.urandom(256 * 4)
    cid = seed.add_blob(blob)
    assert nodes[0].fetch(cid).blob == blob
    admitted.discard(nodes[1].identity.pubkey)                    # revoked before it ever asked
    res = nodes[1].fetch(cid)
    assert res.blob is None and res.why == "no_chunk_list"        # the caller then uses the relay RPC, which has its own checks
    assert nodes[1].counters["ticket_refused"] >= 1 and seed.counters["tickets_refused"] >= 1
    # a learner that already holds a ticket keeps it until it expires (ticket_ttl_s bounds that)
    admitted.discard(nodes[0].identity.pubkey)
    assert nodes[0]._my_ticket() is not None
    nodes[0]._ticket_exp_ms = 0
    assert nodes[0]._my_ticket() is None


def test_without_the_sealed_value_ids_are_taken_on_trust_and_with_it_a_node_needs_its_key(world):
    key = SigningKey.generate()
    plain = _cfg(key, auth=0)
    assert swarm.config_from_sealed({"v": 1, "seed_keys": [bytes(key.verify_key).hex()]}).auth == 0
    seed = world(swarm.SwarmSeed, plain, key)
    blob = os.urandom(256 * 4)
    cid = seed.add_blob(blob)
    node = world(swarm.SwarmNode, 7, plain, [seed.addr])
    assert node.fetch(cid).blob == blob and seed.counters["tickets_issued"] == 0
    head, _b, _n = swarm.request(seed.addr, {"op": "ticket"}, timeout_s=1.0)
    assert head.get("why") == "unknown_op"                         # no such thing without the sealed value
    sealed = _cfg(key)
    with pytest.raises(swarm.SwarmError):
        swarm.SwarmNode(7, sealed, [seed.addr])
    ident = _identity()
    with pytest.raises(swarm.SwarmError):
        swarm.SwarmNode(ident.node_id + 1, sealed, [seed.addr], identity=ident)
    for bad in (dict(v=1, seed_keys=[bytes(key.verify_key).hex()], auth=2),
                dict(v=1, seed_keys=[bytes(key.verify_key).hex()], ticket_ttl_s=5),
                dict(v=1, seed_keys=[bytes(key.verify_key).hex()], clock_skew_s=0)):
        with pytest.raises(ValueError):
            swarm.validate_sealed(bad)


def test_the_seed_process_admits_a_key_only_through_the_runs_admission_reader():
    """What the seed process does with the run's open-admission reader (the one relays and learners use):
    a ticket needs the reader to verify participant, incarnation and key; the participant id must be the
    id of the key; a reader that fails admits nobody; answers are kept for a while."""
    from mesh.runtime.trunk_syncer.swarm_seed import admission_check_of
    from mesh.wire import ids

    ident, other = _identity(), _identity()
    calls = []

    class _Reader:
        admitted = {(ident.participant_id, 1, ident.pubkey)}
        broken = False

        def verify_participant(self, pid, incarnation, *, node_pubkey=None, **_kw):
            calls.append((pid, incarnation))
            if self.broken:
                raise RuntimeError("the control store cannot be read")
            if (pid, int(incarnation), bytes(node_pubkey)) not in self.admitted:
                raise PermissionError("not admitted")
            return {}, b""

    reader = _Reader()
    admitted = admission_check_of(reader, ttl_s=0.0)
    assert admitted(ident.participant_id, 1, ident.pubkey) is True
    assert admitted(ident.participant_id, 2, ident.pubkey) is False            # another incarnation
    assert admitted(other.participant_id, 1, other.pubkey) is False            # a key the run never admitted
    n = len(calls)
    assert admitted(ident.participant_id, 1, other.pubkey) is False            # an admitted id with another key:
    assert len(calls) == n and ids.participant_id(other.pubkey) != ident.participant_id   # refused before the reader is asked
    reader.broken = True
    assert admitted(ident.participant_id, 1, ident.pubkey) is False            # a reader that cannot answer admits nobody
    reader.broken = False
    reader.admitted = set()
    assert admitted(ident.participant_id, 1, ident.pubkey) is False            # revoked
    cached = admission_check_of(_Reader(), ttl_s=60.0)
    assert cached(ident.participant_id, 1, ident.pubkey) is True
    k = len(calls)
    assert cached(ident.participant_id, 1, ident.pubkey) is True and len(calls) == k


def test_the_seed_admits_from_the_relays_file_of_node_keys(tmp_path):
    """A run whose relays admit learners from a fixed file of node keys: the seed reads the same file."""
    import json

    from mesh.runtime.trunk_syncer.swarm_seed import admission_check_of_file

    ident, other = _identity(), _identity()
    path = tmp_path / "trunk_auth.json"
    path.write_text(json.dumps({"admitted_nodes": {str(ident.node_id): {"participant_id": ident.participant_id,
                                                                        "pubkey_hex": ident.pubkey.hex()}}}), encoding="utf-8")
    admitted = admission_check_of_file(str(path))
    assert admitted(ident.participant_id, 1, ident.pubkey) is True
    assert admitted(other.participant_id, 1, other.pubkey) is False
    assert admitted(other.participant_id, 1, ident.pubkey) is False       # the listed key under another participant id
    assert admission_check_of_file(str(tmp_path / "missing.json"))(ident.participant_id, 1, ident.pubkey) is False


def test_the_learners_transport_takes_blobs_from_its_peer_and_from_the_relay_when_the_peer_fails():
    """``SwarmBlobTransport``: records from the relay without blobs, each blob from the fetch function by the
    content id of its record; a blob the peer does not deliver, or delivers wrong, comes from the relay; the
    training side checks the content id itself."""
    from types import SimpleNamespace

    from mesh.runtime.trunk_syncer.swarm_peer import SwarmBlobTransport
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, cid_of

    blobs = {v: os.urandom(300 + v) for v in (1, 2, 3)}
    recs = [SimpleNamespace(version=v, kind=(KIND_UPDATE if v != 2 else "NOOP"), blob_cid=(cid_of(blobs[v]) if v != 2 else ""))
            for v in (1, 2, 3)]
    calls = []

    class _Relay:
        marker = "inner"

        def poll_records(self, fragment_id, since, *, max_records=0, include_blobs=True):
            calls.append((since, max_records, include_blobs))
            out = [(r, (blobs[r.version] if include_blobs and r.blob_cid else None)) for r in recs if r.version > since]
            return out[:max_records] if max_records else out

    answers = {cid_of(blobs[1]): blobs[1], cid_of(blobs[3]): b"not the blob"}
    t = SwarmBlobTransport(_Relay(), lambda cid: (answers.get(cid), {"bytes_peer": len(answers.get(cid) or b"")}))
    assert t.marker == "inner"                                          # everything else is the relay transport's
    got = t.poll_records(0, 0)
    assert [(r.version, b) for r, b in got] == [(1, blobs[1]), (2, None), (3, blobs[3])]
    assert t.swarm_counters["blobs_from_swarm"] == 1 and t.swarm_counters["blobs_from_relay"] == 1
    assert t.swarm_counters["swarm_wrong_blob"] == 1 and t.swarm_counters["bytes_peer"] == len(blobs[1])
    assert calls[0] == (0, 0, False) and calls[1] == (2, 1, True)       # records without blobs; one blob from the relay
    assert t.poll_next_record(0, 0)[0][0].version == 1
    assert t.poll_records(0, 0, include_blobs=False)[0][1] is None
    down = SwarmBlobTransport(_Relay(), lambda cid: (None, {"why": "peer_unreachable"}))
    assert [(r.version, b) for r, b in down.poll_records(0, 0)] == [(1, blobs[1]), (2, None), (3, blobs[3])]
    assert down.swarm_counters["blobs_from_relay"] == 2 and down.swarm_counters["swarm_failed"] == 2


def test_a_real_learner_uses_its_peer_only_under_the_sealed_key_and_the_control_address_must_be_loopback(tmp_path):
    import json
    from pathlib import Path

    from mesh.runtime import legacy_trunk_binding as LTB
    from mesh.runtime.trunk_syncer.swarm_peer import LocalSwarmPeer

    src = Path(LTB.__file__).read_text()
    assert 'if isinstance(policy.get("trunk_swarm"), dict) and _swarm_control:' in src
    remote = tmp_path / "control.json"
    remote.write_text(json.dumps({"addr": "203.0.113.5:9000", "token": "00"}), encoding="utf-8")
    with pytest.raises(ValueError):
        LocalSwarmPeer(remote)
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"addr": "127.0.0.1:9", "token": "00"}), encoding="utf-8")
    blob, info = LocalSwarmPeer(local, timeout_s=0.5).fetch("b2:" + "0" * 64)      # nobody listens: no blob, no exception
    assert blob is None and str(info.get("why", "")).startswith("peer_unreachable")
