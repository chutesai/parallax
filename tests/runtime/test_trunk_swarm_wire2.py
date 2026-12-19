"""The swarm at fleet size: what sealed ``trunk_swarm.wire: 2`` must hold (TRUNK_SWARM.md section 18).

Every node is a real node with its own listener, every seed a real seed; hostile and slow peers are
separate node objects; the attacker of the last tests is a separate client that speaks the wire itself.

The first six tests state properties of the swarm, not of one wire. They are run against wire 2. Run
against wire 1 (``SWARM_TEST_WIRE=1``, a switch of this test file only) they fail, and that run is the
record of the design before: ``an unpublished measurement``.
"""
from __future__ import annotations

import os
import socket
import threading
import time

import pytest
from nacl.signing import SigningKey

from mesh.participant.backends.synthetic.swarm_faults import hostile_class
from mesh.runtime.trunk_syncer import swarm, swarm2

RUN = "run-swarm-wire2"
WIRE = int(os.environ.get("SWARM_TEST_WIRE", "2"))


def _cfg(key: SigningKey, **kw) -> swarm.SwarmConfig:
    base = dict(v=1, chunk_bytes=256, peer_deadline_ms=3000, chunk_timeout_ms=200, chunk_timeout_max_ms=1500, max_parallel=4,
                max_peers=16, seed_copies=1, upload_slots=4, free_chunks=1 << 16, peer_rate_chunks_s=1000, hold_blobs=64,
                ban_policy=2, strikes_to_ban=2, ban_s=60, auth=1, seed_keys=[bytes(key.verify_key).hex()])
    if WIRE == 2:
        base.update(wire=2, neighbours=4)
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
    from mesh.wire import ids

    seed = bytes(SigningKey.generate())
    return swarm.SwarmIdentity(run_id=RUN, seed=seed, participant_id=ids.participant_id(bytes(SigningKey(seed).verify_key)),
                               incarnation=1)


def _settle(nodes, want: int, timeout_s: float = 15.0) -> None:
    """Wire 2: wait until every node has its neighbours and knows the fleet's size."""
    if WIRE != 2:
        return
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end:
        if all(len(n._conns) >= want and n._fleet >= len(nodes) for n in nodes):
            return
        time.sleep(0.05)
    raise AssertionError({"conns": [len(n._conns) for n in nodes], "fleet": [n._fleet for n in nodes]})


def _fleet(world, n: int, *, kinds: dict | None = None, **cfg_kw):
    key = SigningKey.generate()
    cfg = _cfg(key, **cfg_kw)
    admitted: set[bytes] = set()
    seed = world(swarm.seed_class(cfg), cfg, key, run_id=RUN, admitted=lambda pid, inc, pub: bytes(pub) in admitted)
    nodes = []
    for k in range(n):
        ident = _identity()
        admitted.add(ident.pubkey)
        make = (kinds or {}).get(k) or (lambda *a, **kw: swarm.node_class(cfg)(*a, **kw))
        nodes.append(world(make, ident.node_id, cfg, [seed.addr], identity=ident))
    _settle(nodes, min(n - 1, cfg.neighbours if WIRE == 2 else 0))
    return key, cfg, seed, nodes, admitted


def _all_fetch(nodes, cid):
    out = [None] * len(nodes)

    def one(k):
        out[k] = nodes[k].fetch(cid)

    threads = [threading.Thread(target=one, args=(k,)) for k in range(len(nodes))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    return out


def _count(nodes, *names) -> int:
    return sum(int(n.stats.count.get(name, 0)) for n in nodes for name in names)


def _opened(nodes) -> int:
    return sum(int(v) for n in nodes for k, v in n.stats.count.items() if k.startswith("cli_") and "connections" in k)


# ---------------------------------------------------------------------------------------------
# properties of the swarm (fail on wire 1)
# ---------------------------------------------------------------------------------------------

def test_the_connections_a_node_opens_do_not_grow_with_what_it_fetches(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, 12)
    opened_before = _opened(nodes)
    n_blobs = 8
    for _ in range(n_blobs):
        blob = os.urandom(256 * 6 + 7)
        cid = seed.add_blob(blob)
        assert all(r.blob == blob for r in _all_fetch(nodes, cid))
    opened = _opened(nodes) - opened_before
    # 96 fetches of 7 chunks: on wire 1 every request is a connection (well over a thousand); here the
    # neighbours and the seed were dialled before, and a fetch dials nobody
    assert opened <= len(nodes), opened
    if WIRE == 2:
        assert all(n.stats.high.get("conns_open", 0) <= cfg.neighbours + 2 * cfg.neighbours for n in nodes)


def test_nobody_is_asked_for_a_chunk_it_did_not_announce(world):
    _key, _cfg_, seed, nodes, _adm = _fleet(world, 12)
    for _ in range(6):
        blob = os.urandom(256 * 8 + 1)
        cid = seed.add_blob(blob)
        assert all(r.blob == blob for r in _all_fetch(nodes, cid))
    guesses = _count(nodes, "cli_have_answer_without_the_chunk", "cli_have_answer_holds_nothing") \
        + sum(int(n.counters.get("peer_refused_missing", 0)) for n in nodes)
    assert guesses == 0, guesses


def test_a_new_blob_is_not_a_stampede_on_the_seed(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, 24)
    blob = os.urandom(256 * 9)
    first = 2
    if WIRE == 2:
        # a blob with one to four first holders among the 24 (the expected number is two; which nodes they
        # are follows from the blob's id, so the test picks a blob instead of hoping)
        while not 1 <= sum(1 for n in nodes if n._first_holder(swarm.cid_of(blob))) <= 4:
            blob = os.urandom(256 * 9)
        first = sum(1 for n in nodes if n._first_holder(swarm.cid_of(blob)))
    asked_before = sum(int(v) for k, v in seed.stats.count.items() if k in ("srv_get_requests", "srv_manifest_requests", "srv_peers_requests"))
    cid = seed.add_blob(blob)
    results = _all_fetch(nodes, cid)
    assert all(r.blob == blob for r in results)
    assert not any(r.used_deadline for r in results)
    assert sum(r.bytes_seed_forced for r in results) == 0
    assert sum(r.bytes_seed for r in results) <= cfg.seed_copies * len(blob)          # the budget, as before
    asked = sum(int(v) for k, v in seed.stats.count.items()
                if k in ("srv_get_requests", "srv_manifest_requests", "srv_peers_requests")) - asked_before
    # 24 nodes want 9 chunks each at the same moment. The seed is asked by the few first holders (and by
    # a node whose wait ran out), not by everybody for everything: wire 1 sends it hundreds of requests here
    # (on wire 2: at most one request for the chunk list per node, the chunks of the first holders, and a few
    # of nodes whose wait for a neighbour ran out)
    assert asked <= len(nodes) + (first + 2) * 9 + 9, (asked, first)
    # refusals for budget: the first holders beyond the budgeted copy and a few whose wait ran out (wire 1:
    # every node, for every chunk, again every 0.3 s)
    assert int(seed.counters.get("refused_budget", 0)) <= 6 * 9, dict(seed.counters)


def _pin_busy(node, on: bool) -> None:
    """Every upload slot of ``node`` taken (or given back), as when it is serving others."""
    if WIRE == 2:
        with node._lock:
            node._busy_slots = node.cfg.upload_slots if on else 0
    else:
        for _ in range(node.cfg.upload_slots):
            node._slots.acquire() if on else node._slots.release()


def test_a_busy_node_says_so_at_once_and_nobody_waits_out_a_timeout_or_bans_it(world):
    _key, _cfg_, seed, nodes, _adm = _fleet(world, 2, free_chunks=1 << 16, seed_refill_after=0)
    holder, asker = nodes
    blob = os.urandom(256 * 3)
    cid = seed.add_blob(blob)
    assert holder.fetch(cid).blob == blob                 # takes the seed's one budgeted copy
    time.sleep(0.2)
    _pin_busy(holder, True)
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("res", asker.fetch(cid)))
    t.start()
    time.sleep(0.5)
    refused_while_busy = int(asker.counters.get("peer_refused_busy", 0))
    _pin_busy(holder, False)
    t.join(10)
    res = box["res"]
    assert res.blob == blob and not res.used_deadline and res.bytes_seed_forced == 0
    # told "busy" at once and asked again after a short pause, several times in half a second (wire 1
    # holds the request for half the chunk timeout before it says so)
    assert refused_while_busy >= 4, refused_while_busy
    assert res.timeouts == 0 and asker.ban_events == []


def _slow_class(cfg, delay_s: float):
    base = swarm.node_class(cfg)

    class Slow(base):                                      # an honest node on a link that is slower than any deadline
        def _on_get(self, conn, head, rid):                # wire 2
            time.sleep(delay_s)
            return super()._on_get(conn, head, rid)

        def _serve_get(self, sock, header, requester):     # wire 1
            time.sleep(delay_s)
            return super()._serve_get(sock, header, requester)

    return Slow


def test_an_honest_peer_that_is_too_slow_is_never_banned_and_does_not_hold_up_the_fetch(world):
    key = SigningKey.generate()
    cfg = _cfg(key, chunk_timeout_ms=100, chunk_timeout_max_ms=300, seed_refill_after=1, peer_deadline_ms=4000)
    slow_kind = _slow_class(cfg, 0.8)
    admitted: set[bytes] = set()
    seed = world(swarm.seed_class(cfg), cfg, key, run_id=RUN, admitted=lambda pid, inc, pub: bytes(pub) in admitted)
    idents = [_identity() for _ in range(5)]
    for ident in idents:
        admitted.add(ident.pubkey)
    slow = world(slow_kind, idents[0].node_id, cfg, [seed.addr], identity=idents[0])
    fast = [world(swarm.node_class(cfg), i.node_id, cfg, [seed.addr], identity=i) for i in idents[1:4]]
    asker = world(swarm.node_class(cfg), idents[4].node_id, cfg, [seed.addr], identity=idents[4])
    _settle([slow, asker] + fast, 4)
    took = []
    for _ in range(10):
        blob = os.urandom(256 * 8)
        cid = seed.add_blob(blob)
        # four holders that announce it: three answer at once, one (honest) answers after 0.8 s, which is
        # longer than the longest deadline a peer is given here
        assert all(n.fetch(cid).blob == blob for n in fast + [slow])
        time.sleep(0.05)
        res = asker.fetch(cid)
        assert res.blob == blob and not res.used_deadline
        took.append(res.seconds)
        time.sleep(0.35)
    assert asker.ban_events == [], asker.ban_events       # slowness is never a ban
    assert int(asker.counters.get("banned_stall", 0)) == 0
    # after the first blobs the slow peer is left alone and the fetch does not wait for it
    assert max(took[4:]) < 0.5, took


def test_a_garbage_peer_is_banned_a_stalling_peer_only_paused_and_neither_holds_up_the_fleet(world):
    _hostile_scenario(world)


def _hostile_scenario(world, **cfg_kw):
    key = SigningKey.generate()
    cfg = _cfg(key, seed_copies=1, seed_refill_after=2, **cfg_kw)
    hostile = hostile_class(cfg)
    kinds = {10: (lambda *a, **kw: hostile(*a, fault="garbage", **kw)), 11: (lambda *a, **kw: hostile(*a, fault="stall", **kw))}
    admitted: set[bytes] = set()
    seed = world(swarm.seed_class(cfg), cfg, key, run_id=RUN, admitted=lambda pid, inc, pub: bytes(pub) in admitted)
    nodes = []
    for k in range(12):
        ident = _identity()
        admitted.add(ident.pubkey)
        make = kinds.get(k) or swarm.node_class(cfg)
        nodes.append(world(make, ident.node_id, cfg, [seed.addr], identity=ident))
    _settle(nodes, 4)
    honest, garbage_id, stall_id = nodes[:10], nodes[10].node_id, nodes[11].node_id
    for _ in range(8):
        blob = os.urandom(256 * 6)
        cid = seed.add_blob(blob)
        results = _all_fetch(nodes, cid)
        assert all(r.blob == blob for r in results[:10])
        assert not any(r.used_deadline for r in results[:10])
    bans = [(p, why) for n in honest for p, why in n.ban_events]
    assert all(why == "garbage" and p == garbage_id for p, why in bans), bans     # only provably bad bytes ban
    assert stall_id not in {p for p, _w in bans}
    assert sum(r.bytes_wasted for r in results[:10]) == 0                          # by the last blob nobody pays for either


# ---------------------------------------------------------------------------------------------
# wire 2 itself
# ---------------------------------------------------------------------------------------------

wire2_only = pytest.mark.skipif(WIRE != 2, reason="wire 2")


@wire2_only
def test_first_holders_are_a_few_whatever_the_size_of_the_fleet():
    key = SigningKey.generate()
    cfg = _cfg(key, auth=0, seed_copies=2, first_holders=0)
    for fleet in (64, 256, 1000, 4000):
        picked = 0
        ids = range(1, fleet + 1)
        cids = [swarm.cid_of(os.urandom(16)) for _ in range(40)]
        for nid in ids:
            node = swarm2.MeshNode(nid, cfg, ["127.0.0.1:1", "127.0.0.1:2", "127.0.0.1:3"], run_id=RUN)
            node._fleet = fleet
            picked += sum(1 for cid in cids if node._first_holder(cid))
        per_blob = picked / len(cids)
        assert 8 <= per_blob <= 16, (fleet, per_blob)     # 2 x seed_copies x 3 seeds = 12, at every fleet size
    unknown = swarm2.MeshNode(7, cfg, ["127.0.0.1:1"], run_id=RUN)
    assert unknown._first_holder(cids[0])                  # before the fleet's size is known nobody waits


def test_the_sealed_wire_is_absent_by_default_and_selects_the_node_and_the_seed():
    key = SigningKey.generate()
    good = {"v": 1, "seed_keys": [bytes(key.verify_key).hex()]}
    cfg = swarm.config_from_sealed(good)
    assert cfg.wire == 1 and swarm.node_class(cfg) is swarm.SwarmNode and swarm.seed_class(cfg) is swarm.SwarmSeed
    cfg2 = swarm.config_from_sealed(dict(good, wire=2, neighbours=6, max_inbound=20, first_holders=3))
    assert swarm.node_class(cfg2) is swarm2.MeshNode and swarm.seed_class(cfg2) is swarm2.MeshSeed
    assert (cfg2.neighbours, cfg2.max_inbound, cfg2.first_holders) == (6, 20, 3)
    for bad in (dict(good, wire=3), dict(good, wire=0), dict(good, neighbours=1), dict(good, neighbours=True),
                dict(good, max_inbound=-1), dict(good, first_holders=65)):
        with pytest.raises(ValueError):
            swarm.validate_sealed(bad)


def _raw(addr: str, frame: bytes, timeout_s: float = 1.0):
    host, _, port = addr.rpartition(":")
    with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        sock.sendall(frame)
        try:
            return swarm._recv_msg(sock)
        except (OSError, swarm.SwarmError):
            return None, b""


@wire2_only
def test_a_client_without_an_admitted_key_gets_no_connection_no_chunk_and_no_place_in_the_tracker(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, 3)
    blob = os.urandom(256 * 3)
    cid = seed.add_blob(blob)
    assert all(r.blob == blob for r in _all_fetch(nodes, cid))
    victim = nodes[0]
    # the attacker: its own key, which the run does not admit, speaking the wire directly
    atk = _identity()
    atk_key = SigningKey(atk.seed)
    now = int(time.time() * 1000)
    hello = {"op": "ticket", "from": atk.node_id, "pub": atk.pubkey.hex(), "pid": atk.participant_id, "inc": 1, "ts": now,
             "sig": bytes(atk_key.sign(swarm._hello_message(RUN, atk.node_id, atk.pubkey, atk.participant_id, 1, now)).signature).hex()}
    head, _b = _raw(seed.addr, swarm2._frame(hello))
    assert head is not None and not head.get("ok")                                 # no ticket
    forged = swarm.make_ticket(atk_key, RUN, atk.node_id, atk.pubkey, now + 600_000)   # signed by itself
    sig = bytes(atk_key.sign(swarm._request_message(RUN, atk.node_id, victim.addr, "hello", "", -1, "127.0.0.1:9", now, "ab")).signature).hex()
    hello2 = {"op": "hello", "v": 2, "from": atk.node_id, "addr": "127.0.0.1:9", "ts": now, "to": victim.addr, "nonce": "ab",
              "tk": forged, "sig": sig}
    head, _b = _raw(victim.addr, swarm2._frame(hello2))
    assert head is not None and head.get("op") == "hello_no" and head.get("why") == "auth"
    # a request without a handshake is not answered at all
    head, body = _raw(victim.addr, swarm2._frame({"op": "get", "cid": cid, "i": 0, "id": 1}))
    assert head is None and body == b""
    # the seed: no chunk list, no chunk, no members, and it is not listed
    for op in ("manifest", "get", "members"):
        head, body = _raw(seed.addr, swarm2._frame({"op": op, "cid": cid, "i": 0, "from": atk.node_id, "addr": "127.0.0.1:9", "id": 1}))
        assert head is not None and not head.get("ok") and body == b"", (op, head)
    assert atk.node_id not in seed._members_seen
    assert int(victim.counters.get("refused_auth", 0)) >= 1 and int(victim.counters.get("chunks_served", 0)) >= 0


@wire2_only
def test_an_admitted_node_is_known_by_the_id_of_its_key_whatever_it_claims(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, 3)
    liar, victim, other = nodes
    # the liar dials the victim with its own valid ticket and signature but names another node's id
    head = liar._hello(victim.addr)
    head["from"] = other.node_id
    host, _, port = victim.addr.rpartition(":")
    with socket.create_connection((host, int(port)), timeout=2.0) as sock:
        sock.settimeout(2.0)
        sock.sendall(swarm2._frame(head))
        answer, _b = swarm._recv_msg(sock)
        if answer.get("op") == "hello_ok":
            time.sleep(0.2)
            conn = victim._conns.get(liar.node_id)
            assert conn is not None                          # registered under the id of the key that signed
        else:
            assert answer.get("why") in ("dup", "full")      # it already holds a connection from that key
    assert all(c.peer != other.node_id or c.addr == other.addr or c.outbound for c in victim._conns.values())


@wire2_only
def test_neighbours_that_leave_are_replaced_and_fetches_go_on(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, 10)
    blob = os.urandom(256 * 6)
    cid = seed.add_blob(blob)
    assert all(r.blob == blob for r in _all_fetch(nodes, cid))
    gone, left = nodes[:4], nodes[4:]
    for n in gone:
        n.stop()                                              # four of ten learners leave without a word
    blob2 = os.urandom(256 * 6)
    cid2 = seed.add_blob(blob2)
    results = _all_fetch(left, cid2)
    assert all(r.blob == blob2 and not r.used_deadline for r in results)
    assert all(n.ban_events == [] for n in left)              # a peer that left is not a banned peer
    gone_ids = {n.node_id for n in gone}
    t_end = time.monotonic() + 15.0
    while time.monotonic() < t_end:
        if all(not (set(n._conns) & gone_ids) and len(n._conns) >= min(cfg.neighbours, len(left) - 1) for n in left):
            break
        time.sleep(0.1)
    assert all(not (set(n._conns) & gone_ids) for n in left)
    assert all(len(n._conns) >= min(cfg.neighbours, len(left) - 1) for n in left), [len(n._conns) for n in left]


@wire2_only
def test_a_connection_ends_with_the_ticket_that_opened_it_and_is_dialled_again(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, 4, ticket_ttl_s=30)
    first_tickets = int(seed.counters.get("tickets_issued", 0))
    opened = _opened(nodes)
    time.sleep(33.0)                                          # every first ticket has run out
    blob = os.urandom(256 * 4)
    cid = seed.add_blob(blob)
    assert all(r.blob == blob and not r.used_deadline for r in _all_fetch(nodes, cid))
    assert int(seed.counters.get("tickets_issued", 0)) >= first_tickets + len(nodes)     # each asked for a new one
    assert _opened(nodes) > opened                                                     # and dialled again with it
    now_ms = int(time.time() * 1000)
    assert all(c.exp_ms == 0 or c.exp_ms > now_ms for n in nodes for c in n._conns.values())
    assert all(n.ban_events == [] for n in nodes)


@wire2_only
def test_a_blob_the_swarm_does_not_have_yet_is_given_up_at_once_and_served_once_its_list_exists(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, 3, seed_wait_ms=0, seed_copies=1, seed_refill_after=0)
    first, second, third = nodes
    blob = os.urandom(256 * 5 + 3)
    cid = swarm.cid_of(blob)
    # the home published it and the learner read its record, but the seed has not caught up with its relay
    res = first.fetch(cid)
    assert res.blob is None and res.why == "no_chunk_list"
    assert res.seconds < 0.25, res.seconds                  # no wait for the seed: the caller uses the relay RPC
    first.adopt(cid, blob)                                  # what the learner does with what the relay RPC gave it
    third.adopt(cid, b"not that blob")                      # bytes that are not the blob the list names are never held
    time.sleep(0.3)
    assert first._store.get(cid) is None                    # nothing is held before a sealed seed key signed its list
    seed.add_blob(blob)                                     # the seed catches up
    t_end = time.monotonic() + 5.0
    while time.monotonic() < t_end and first._store.get(cid) is None:
        time.sleep(0.05)
    held = first._store.get(cid)
    assert held is not None and held.have == held.cl.n and int(first.counters.get("blobs_adopted", 0)) == 1
    time.sleep(0.3)
    assert third._store.get(cid) is None and int(third.counters.get("blobs_adopted", 0)) == 0
    got = second.fetch(cid)
    assert got.blob == blob
    again = third.fetch(cid)
    assert again.blob == blob
    # the seed's one budgeted copy at most; the rest came from the node that adopted it and from each other
    assert got.bytes_seed + again.bytes_seed <= len(blob) and got.bytes_peer + again.bytes_peer >= len(blob)
    assert int(first.counters.get("chunks_served", 0)) > 0


@wire2_only
def test_with_prefetch_a_new_blob_is_everywhere_before_anybody_asks_for_it(world):
    _key, cfg, seed, nodes, _adm = _fleet(world, 16, prefetch=1, seed_wait_ms=0, seed_copies=1, seed_refill_after=0)
    blob = os.urandom(256 * 7 + 11)
    while not 1 <= sum(1 for n in nodes if n._first_holder(swarm.cid_of(blob))) <= 4:
        blob = os.urandom(256 * 7 + 11)
    cid = seed.add_blob(blob)                    # the seed tells its learners; nobody has called fetch
    t_end = time.monotonic() + 8.0
    while time.monotonic() < t_end:
        held = [n._store.get(cid) for n in nodes]
        if all(h is not None and h.have >= h.cl.n for h in held):
            break
        time.sleep(0.02)
    held = [n._store.get(cid) for n in nodes]
    assert all(h is not None and h.have >= h.cl.n for h in held), [None if h is None else h.have for h in held]
    assert int(seed.counters.get("bytes_served_budget", 0)) <= cfg.seed_copies * len(blob)
    assert int(seed.counters.get("bytes_served_forced", 0)) == 0
    results = [n.fetch(cid) for n in nodes]      # the learners ask: it is already there
    assert all(r.blob == blob for r in results)
    assert max(r.seconds for r in results) < 0.1, [r.seconds for r in results]
    # and each learner's result says where its copy came from, as if it had fetched it then
    assert all(r.bytes_peer + r.bytes_seed + r.bytes_seed_forced == len(blob) for r in results)
    assert sum(r.bytes_seed for r in results) <= cfg.seed_copies * len(blob)
    assert all(n.ban_events == [] for n in nodes)


@wire2_only
def test_with_prefetch_hostile_peers_that_claim_every_blob_at_once_do_not_hold_up_the_fleet(world):
    _hostile_scenario(world, prefetch=1, seed_wait_ms=0)


@wire2_only
def test_two_fetches_of_one_blob_on_one_node_do_not_ask_for_what_the_other_brought(world):
    """Found in a 256-learner tier with prefetch: a fetch that received a chunk another fetch of the same
    blob had stored meanwhile kept the chunk on its list and asked for it again, without end, and after the
    deadline from the seed with force (2.96 GB forced where 386 MB were installed)."""
    _key, cfg, seed, nodes, _adm = _fleet(world, 4, seed_copies=4, peer_deadline_ms=1500)
    node = nodes[0]
    blob = os.urandom(256 * 24)
    cid = seed.add_blob(blob)
    out = []
    threads = [threading.Thread(target=lambda: out.append(node.fetch(cid))) for _ in range(3)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    took = time.monotonic() - t0
    assert len(out) == 3 and all(r.blob == blob for r in out)
    assert took < 1.0, took                                             # nobody ran to the deadline
    assert int(seed.counters.get("bytes_served_forced", 0)) == 0
    asked = _count([node], "cli_requests_seed_get", "cli_requests_peer_get")
    assert asked <= 3 * 24, asked                                       # at most once per chunk per fetch
