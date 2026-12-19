"""Sealed relay_tier_policy.request_line: the intake of a trunk offer takes fewer turns in the line of the
relay store's lock, and a busy line holds an offer for a shorter time.

The REAL relay store and the REAL trunk home intake (``TrunkHome.submit_envelope``), real offers of distinct
learners. Before the fix the first two tests fail (an accepted offer goes to the back of the line six
times).
"""
from __future__ import annotations

import threading
import time

import pytest

from mesh.runtime.backbone import trunk_home as TH
from mesh.runtime.backbone.store import BackboneStore

from tests.runtime.test_h11_submit_binding_and_relay_caps import RUN_ID, _Key, _offer

try:
    from mesh.control import request_line as RL
except ImportError:                 # the tree before the fix
    RL = None

BLOCK = {"v": 1, "trunk_reads_outside_the_line": True}


def _home(tmp_path, monkeypatch, sealed: bool):
    for var in ("MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND", "MESH_TRUNK_HOME_MAX_BYTES_PER_LEARNER_ROUND",
                "MESH_TRUNK_DYNAMIC_HOMES"):
        monkeypatch.delenv(var, raising=False)
    store = BackboneStore(tmp_path / ("sealed.sqlite" if sealed else "plain.sqlite"))
    home = TH.TrunkHome(store=store, relays=["127.0.0.1:19999"], self_relay="127.0.0.1:19999",
                        peer_stub=lambda _ep: None, verify_csrc=False)
    if sealed and RL is not None and RL.settings({"relay_tier_policy": {"v": 1, "request_line": BLOCK}}) is not None:
        store.trunk_ro_reads = True     # what the relay does from its sealed run object (server.py)
    home.register_genesis(RUN_ID, {0: "0" * 64})
    return store, home


def _turns(store, fn):
    """How many times ``fn`` took a turn at the store's lock (acquisitions that were not reentrant)."""
    lock, n = store._lock, [0]
    real = lock._acquire

    def counted(blocking, timeout, budget):
        if lock._owner != threading.get_ident():
            n[0] += 1
        return real(blocking, timeout, budget)

    lock._acquire = counted
    try:
        out = fn()
    finally:
        lock._acquire = real
    return n[0], out


def test_an_accepted_offer_takes_one_turn_for_its_append_when_sealed(tmp_path, monkeypatch):
    store, home = _home(tmp_path, monkeypatch, sealed=True)
    try:
        key = _Key()
        env, pkts = _offer(key.nid, version=0, offer_id="o-1")
        turns, ack = _turns(store, lambda: home.submit_envelope(RUN_ID, env, pkts))
        assert ack["accepted"] is True, ack
        assert turns <= 2, f"the intake of one accepted offer took {turns} turns at the store's lock"
        # what the reads decide is unchanged: the same offer again is the idempotent duplicate, another
        # offer for the same slot is refused, an offer two versions ahead is refused
        assert home.submit_envelope(RUN_ID, env, pkts)["reason"] == "duplicate"
        env2, pkts2 = _offer(key.nid, version=0, offer_id="o-2")
        assert home.submit_envelope(RUN_ID, env2, pkts2)["reason"] == "duplicate_version"
        env3, pkts3 = _offer(_Key().nid, version=5, offer_id="o-3")
        assert home.submit_envelope(RUN_ID, env3, pkts3)["reason"] == "future_version"
        assert store.trunk_head(RUN_ID, 0)["version"] == 0 and store.trunk_lease_load(RUN_ID) is None
    finally:
        store.close()


def test_a_busy_line_holds_an_offer_for_fewer_turns(tmp_path, monkeypatch):
    """Forty handler threads keep the store's line full (each holds the lock 3 ms a turn); an offer's intake
    waits one trip through the line per turn it takes."""
    store, home = _home(tmp_path, monkeypatch, sealed=True)
    stop = threading.Event()

    def handler():
        while not stop.is_set():
            with store._lock:
                time.sleep(0.003)

    threads = [threading.Thread(target=handler, daemon=True) for _ in range(40)]
    for t in threads:
        t.start()
    try:
        time.sleep(0.3)
        env, pkts = _offer(_Key().nid, version=0, offer_id="o-busy")
        t0 = time.monotonic()
        ack = home.submit_envelope(RUN_ID, env, pkts)
        took = time.monotonic() - t0
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=10)
        store.close()
    assert ack["accepted"] is True, ack
    trip = 40 * 0.003
    assert took < 3.5 * trip, f"one offer took {took:.2f} s; one trip through the line is {trip:.2f} s"


def test_without_the_key_the_intake_is_as_before(tmp_path, monkeypatch):
    store, home = _home(tmp_path, monkeypatch, sealed=False)
    try:
        assert getattr(store, "trunk_ro_reads", False) is False
        env, pkts = _offer(_Key().nid, version=0, offer_id="o-1")
        turns, ack = _turns(store, lambda: home.submit_envelope(RUN_ID, env, pkts))
        assert ack["accepted"] is True and turns >= 6, (turns, ack)
    finally:
        store.close()


@pytest.mark.skipif(RL is None, reason="the key is the fix")
def test_a_read_inside_the_threads_own_transaction_sees_its_uncommitted_row(tmp_path, monkeypatch):
    """A thread that holds the store's lock reads on the writer's connection (its own uncommitted write is
    visible to it); another thread reads the committed row from the pool and never a half-done write."""
    store, home = _home(tmp_path, monkeypatch, sealed=True)
    try:
        seen = {}
        with store._lock:
            store._db.execute("UPDATE trunk_heads SET version=7 WHERE run_id=? AND fragment_id=0", (RUN_ID,))
            seen["own"] = store.trunk_head(RUN_ID, 0)["version"]
            t = threading.Thread(target=lambda: seen.setdefault("other", store.trunk_head(RUN_ID, 0)["version"]))
            t.start(); t.join(timeout=10)
            store._db.rollback()
        assert seen == {"own": 7, "other": 0}, seen
        assert store.trunk_head(RUN_ID, 0)["version"] == 0
    finally:
        store.close()


@pytest.mark.skipif(RL is None, reason="the key is the fix")
def test_the_sealed_block():
    from mesh.wire.status import DynError
    assert RL.validate(dict(BLOCK)) == BLOCK
    for bad in ({}, {"v": 1}, {"v": 1, "trunk_reads_outside_the_line": False},
                {"v": 2, "trunk_reads_outside_the_line": True},
                {"v": 1, "trunk_reads_outside_the_line": True, "switch_interval_us": 1000}):
        with pytest.raises(DynError):
            RL.validate(bad)
    assert RL.settings({"relay_tier_policy": {"v": 1}}) is None
