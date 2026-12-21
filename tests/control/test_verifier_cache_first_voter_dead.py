"""The learner verifier's watch cache when the FIRST control store voter of its process dies (an internal lane (e)).

This is the cache every trunk home, expert owner host and relay verifies learners' session proofs against
(``LearnerAuthVerifier.start_cache``; a home and an owner host build it over a plain store client whose
endpoint order never changes). Its one watch covers the members partition: relay vouches, revocations,
fences, learners' session rows.

What a dead watch costs it: when the stream cannot be opened the cache reads the rows that CHANGED since its
revision, again and again. Such a read shows new and rewritten rows. It cannot show a DELETED row: a learner
session a relay closed stays in the cache, so the session's proofs stay accepted by that process until the
session's own expiry.

THREE REAL voters; the rows are written and deleted with the product's own admission store calls through a
second client (as a relay writes them); the cache under test is the product's class, unchanged, started as a
home starts it.
"""
from __future__ import annotations

import time
from pathlib import Path

from mesh.control import learner_tier as LT
from mesh.wire import envelope
from tests.control._three_voters import three_voters

HOME_STORE_TIMEOUT_S = 2.0          # ops/a1/run_syncer_home.py builds its store with timeout=2.0
BOUND_S = 2 * HOME_STORE_TIMEOUT_S + 3.0
# A voter that stands still costs a plain store client its whole timeout on EVERY read (the read asks the first
# endpoint first): the cache's read of the changed rows is five reads, 10 s here, before the watch is opened again.
STILL_BOUND_S = 40.0
RELAY = b"\xcd" * 32
A, B, C = "a1" * 32, "b2" * 32, "c3" * 32


def _run_object():
    pub = envelope.pubkey_of_seed(b"\x07" * 32)
    return {
        "v": 2, "run_id": "11" * 16, "run_genesis_id": "22" * 16, "lineage_id": "33" * 16,
        "open_admission": {"v": 1, "enabled": True, "validators": [{"validator_id": "v1", "pubkey": pub}],
                           "quorum_threshold": 1, "allow_zero_learners": True},
        "learner_tier": LT.default_policy(enabled=True),
        "limits": {"rpc_query_deadline_ms": 5000, "max_txn_ops": 100},
    }


def _now_ms() -> int:
    return int(time.time() * 1000)


def _open_session(adm, pid: str) -> dict:
    for _ in range(40):                       # a killed voter may have been the leader
        try:
            return adm.claim_session_pointer(pid, 1, RELAY, pid.encode()[:16], now_ms=_now_ms())
        except Exception:  # noqa: BLE001
            time.sleep(0.25)
    raise AssertionError("the session row could not be written through the live voters")


def _close_session(adm, pid: str) -> None:
    for _ in range(40):
        if adm.delete_session_pointer_if_match(pid, expected_relay_peer_id=RELAY):
            return
        if adm.read_session_pointer(pid) is None:
            return
        time.sleep(0.25)
    raise AssertionError("the session row could not be deleted through the live voters")


def _until(cond, bound_s: float) -> float | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < bound_s:
        if cond():
            return round(time.monotonic() - t0, 2)
        time.sleep(0.02)
    return None


def _home_cache(world, ro):
    store = world.store(timeout=HOME_STORE_TIMEOUT_S)           # the first endpoint is v0
    cache = LT.VerifierWatchCache(LT.LearnerAdmissionStore(store, ro), max_staleness_ms=500)
    cache.start()
    return store, cache


def test_first_voter_killed_the_cache_sees_a_session_opened_and_a_session_closed_after_it(tmp_path: Path, record_property):
    ro = _run_object()
    with three_voters(tmp_path) as world:
        store, cache = _home_cache(world, ro)
        wstore = world.store(first="v1", timeout=HOME_STORE_TIMEOUT_S)
        relay_side = LT.LearnerAdmissionStore(wstore, ro)
        try:
            _open_session(relay_side, A)
            assert _until(lambda: cache.get_session_pointer(A) is not None, 5.0) is not None
            opened_before = {n: world.watch_streams_opened(n) for n in ("v1", "v2")}

            world.kill("v0")
            time.sleep(HOME_STORE_TIMEOUT_S + 1.0)       # the stream on v0 is gone and was (or was not) opened again

            _open_session(relay_side, B)
            _close_session(relay_side, A)
            saw_new = _until(lambda: cache.get_session_pointer(B) is not None, BOUND_S)
            saw_closed = _until(lambda: cache.get_session_pointer(A) is None, BOUND_S)
            opened_after = {n: world.watch_streams_opened(n) for n in ("v1", "v2")}
            on_live = sum(opened_after.values()) - sum(opened_before.values())
            stats = cache.stats()
            record_property("seconds_until_the_new_session_was_seen", saw_new)
            record_property("seconds_until_the_closed_session_was_gone", saw_closed)
            record_property("watch_streams_opened_on_the_live_voters_after_the_kill", on_live)
            print(f"MEASURED first voter killed: new session seen after {saw_new} s; closed session gone after "
                  f"{saw_closed} s; watch streams opened on the live voters after the kill: {on_live}; "
                  f"cache: {stats}")
            assert saw_new is not None, "a session opened after the kill was not seen"
            assert saw_closed is not None, (
                f"the first voter was killed, two voters are alive, a relay CLOSED a learner's session and "
                f"{BOUND_S} s later this cache still holds it (its proofs stay accepted here); the session "
                f"opened after the kill was seen after {saw_new} s; watch streams opened on the live voters "
                f"since the kill: {on_live}; cache: {stats}")
            assert on_live >= 1, "the cache holds no watch on a live voter"

            # the killed voter comes back: nothing breaks; later changes are seen
            world.start_again("v0")
            _open_session(relay_side, C)
            _close_session(relay_side, B)
            assert _until(lambda: cache.get_session_pointer(C) is not None, BOUND_S) is not None
            assert _until(lambda: cache.get_session_pointer(B) is None, BOUND_S) is not None
        finally:
            cache.stop()
            store.close()
            wstore.close()


def test_a_session_closed_while_the_cache_has_no_stream_is_still_seen_closed(tmp_path: Path, record_property):
    """The first voter stands still (its port accepts connections, it answers nothing). The relay closes a
    session at once: the deletion is committed while the cache's stream is on the silent voter. When the cache
    opens its watch again it must be given that deletion: it resumes from the revision after the last one its
    stream gave it, not from the revision of its own read of the changed rows (which cannot show a deletion)."""
    ro = _run_object()
    with three_voters(tmp_path) as world:
        world.move_leader_off("v0")
        store, cache = _home_cache(world, ro)
        wstore = world.store(first="v1", timeout=HOME_STORE_TIMEOUT_S)
        relay_side = LT.LearnerAdmissionStore(wstore, ro)
        try:
            _open_session(relay_side, A)
            _open_session(relay_side, B)
            assert _until(lambda: cache.get_session_pointer(B) is not None, 5.0) is not None
            world.stand_still("v0")
            _close_session(relay_side, A)                 # committed by v1 and v2 while the stream is silent
            saw_closed = _until(lambda: cache.get_session_pointer(A) is None, STILL_BOUND_S)
            record_property("seconds_until_the_closed_session_was_gone", saw_closed)
            print(f"MEASURED first voter stands still: closed session gone after {saw_closed} s; cache: {cache.stats()}")
            assert saw_closed is not None, (
                f"a relay closed a learner's session while this cache's stream was on a voter that stands "
                f"still; {STILL_BOUND_S} s later the cache still holds the session; cache: {cache.stats()}")
            assert cache.get_session_pointer(B) is not None
        finally:
            cache.stop()
            store.close()
            wstore.close()
