"""The real learner's re-send of an unacknowledged owner offer: the gate, what ends it, and its bounds.

The companion of ``test_real_learner_resends_an_unacknowledged_owner_offer.py`` (real relay
processes). Here the learner's own send path (``TrunkLearner._dispatch_send`` and the re-send worker) runs
on a learner object that holds only what that path reads, against a transport stand-in that answers what it
is told to: the rules are what is tested, not the wire.

* the gate: nothing is kept without the sealed hold, and nothing for a box that is not an owner;
* the SAME envelope object is sent again, and an acknowledgement settles the pending as accepted;
* it ends when the fragment moved on, when a relay refuses it, when the hold has run out, at the cap, and
  when the box is no longer an owner;
* it never spins: after a re-send without an acknowledgement the next one is a full pause away.
"""
from __future__ import annotations

import collections
import threading
import time
from types import SimpleNamespace

import pytest

from mesh.runtime.backbone.trunk_transport import TrunkSendRefused, TrunkTransportError
from mesh.runtime.trunk_syncer import learner as L


class _Transport:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.sent = []

    def send(self, env, packets):
        self.sent.append((env, packets))
        out = self.outcomes.pop(0) if self.outcomes else "ok"
        if out == "unreachable":
            raise TrunkTransportError("send x: no acknowledgement after 6 attempts (home_unreachable)")
        if out == "stale":
            raise TrunkSendRefused("stale_version", {})


def _box(outcomes, *, hold_s: float, is_owner: bool = True):
    """A learner with the state its send lane reads, one fragment at version 0 with one built offer."""
    box = object.__new__(L.TrunkLearner)
    box.cfg = L.LearnerConfig()
    box.transport = _Transport(outcomes)
    box.node_id, box.is_owner, box.grant_citations = 7, is_owner, None
    box._clock = time.monotonic
    box._stop = threading.Event()
    box._mlock, box._m = threading.Lock(), {}
    box._send_lock = threading.Lock()
    box._send_slots = threading.Semaphore(box.cfg.max_inflight_sends)
    box._sends_queued = box._sends_inflight = box._sends_abandoned_live = 0
    box._rpc_inflight = {}
    box._cancel_queue, box._cancel_wakeup, box._cancel_thread = collections.deque(), threading.Event(), None
    box._fence_lock, box._inc_lock, box._incarnation = threading.Lock(), threading.Lock(), 1
    box._migration_epoch = {}
    box._offer_resend_hold_s = 0.0
    box._unacked, box._resend_thread = {}, None
    if hold_s:
        box.set_owner_offer_resend(hold_s)             # what the binding does with a sealed quorum_hold_s
    pend = L._Pending(offer_id="offer-1", incarnation=1, fragment_generation=0, version=0, step=24, created_at=0.0)
    slot = SimpleNamespace(fragment_id=0, lock=threading.RLock(), pending=pend, version=0, fragment_generation=0,
                           needs_hydrate=False, hydrating=False, sealed=False, deadline_streak=0, throttled_since=None,
                           send_s_last=0.0, send_s_ema=0.0)
    box._slots = [slot]
    env = SimpleNamespace(offer_id="offer-1")
    packets = {("rda", "fresh"): b"x"}
    return box, slot, pend, env, packets


def _first_send(box, slot, pend, env, packets):
    """The learner's own first send of the offer, through its lane, to its verdict."""
    handle = box._dispatch_send(slot, pend, env, packets, 1)
    assert handle is not None and handle.done.wait(10)
    deadline = time.monotonic() + 10
    while not handle.settled and time.monotonic() < deadline:
        time.sleep(0.01)
    assert handle.settled
    # the offer worker's commit of a send that ended without an acknowledgement
    with slot.lock:
        pend.encoded = True
        pend.uncertain = handle.outcome == "uncertain"
        handle.committed_uncertain = handle.outcome == "uncertain"
    return handle


def _wait(cond, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(L, "OWNER_OFFER_RESEND_PAUSE_S", 0.05)


def test_without_the_sealed_hold_nothing_is_kept(fast):
    box, slot, pend, env, packets = _box(["unreachable"], hold_s=0.0)
    handle = _first_send(box, slot, pend, env, packets)
    time.sleep(0.3)
    assert handle.outcome == "uncertain" and len(box.transport.sent) == 1
    assert box._unacked == {} and box._resend_thread is None
    assert not any(k.startswith("owner_offer") for k in box._m), box._m


def test_a_box_that_is_not_an_owner_keeps_nothing(fast):
    box, slot, pend, env, packets = _box(["unreachable"], hold_s=120.0, is_owner=False)
    _first_send(box, slot, pend, env, packets)
    time.sleep(0.3)
    assert len(box.transport.sent) == 1 and box._unacked == {} and box._resend_thread is None


def test_the_same_envelope_is_sent_again_until_a_relay_acknowledges_it(fast):
    box, slot, pend, env, packets = _box(["unreachable", "unreachable", "unreachable", "ok"], hold_s=120.0)
    handle = _first_send(box, slot, pend, env, packets)
    assert _wait(lambda: box._m.get("owner_offer_resends_acknowledged", 0) == 1), box._m
    assert len(box.transport.sent) == 4
    assert all(e is env and p is packets for e, p in box.transport.sent), "a different envelope was sent"
    assert handle.outcome == "accepted" and pend.uncertain is False and slot.pending is pend
    assert box._m["owner_offers_kept"] == 1 and box._m["owner_offer_resends"] == 3
    assert _wait(lambda: box._unacked == {} and box._resend_thread is None)
    time.sleep(0.3)
    assert len(box.transport.sent) == 4, "an acknowledged offer was sent again"
    assert box._sends_inflight == 0 and box._rpc_inflight == {}


def test_it_is_dropped_when_the_fragment_moved_on(fast):
    box, slot, pend, env, packets = _box(["unreachable"], hold_s=120.0)
    slot.version = 1                                   # before the first send returns: the round closed without it
    _first_send(box, slot, pend, env, packets)
    assert _wait(lambda: box._m.get("owner_offer_resend_dropped_moved_on", 0) == 1), box._m
    assert len(box.transport.sent) == 1 and box._unacked == {}

    box, slot, pend, env, packets = _box(["unreachable"], hold_s=120.0)
    _first_send(box, slot, pend, env, packets)
    with slot.lock:
        slot.pending = None                            # a record settled the pending
    assert _wait(lambda: box._unacked == {}), box._m
    assert box._m.get("owner_offer_resends_acknowledged", 0) == 0


def test_it_is_dropped_when_a_relay_refuses_it_and_the_pending_stays_as_it_was(fast):
    box, slot, pend, env, packets = _box(["unreachable", "stale"], hold_s=120.0)
    handle = _first_send(box, slot, pend, env, packets)
    assert _wait(lambda: box._m.get("owner_offer_resend_refused", 0) == 1), box._m
    time.sleep(0.2)
    assert len(box.transport.sent) == 2 and box._unacked == {}
    # as without the key: the offer stays uncertain and the next record settles it
    assert slot.pending is pend and pend.uncertain is True and handle.outcome == "uncertain"


def test_it_ends_at_the_cap_and_when_the_hold_has_run_out(fast, monkeypatch):
    monkeypatch.setattr(L, "OWNER_OFFER_RESEND_MAX", 3)
    box, slot, pend, env, packets = _box(["unreachable"] * 50, hold_s=120.0)
    _first_send(box, slot, pend, env, packets)
    assert _wait(lambda: box._m.get("owner_offer_resend_dropped_max", 0) == 1), box._m
    time.sleep(0.3)
    assert len(box.transport.sent) == 1 + 3 and box._unacked == {}

    monkeypatch.setattr(L, "OWNER_OFFER_RESEND_MAX", 1000)     # the hold is what ends this one
    box, slot, pend, env, packets = _box(["unreachable"] * 50, hold_s=0.3)
    _first_send(box, slot, pend, env, packets)
    assert _wait(lambda: box._m.get("owner_offer_resend_dropped_hold_elapsed", 0) == 1), box._m
    sent = len(box.transport.sent)
    time.sleep(0.3)
    assert len(box.transport.sent) == sent and 1 <= sent - 1 <= 7 and box._unacked == {}


def test_it_stops_when_the_box_is_no_longer_an_owner_and_when_the_learner_stops(fast):
    box, slot, pend, env, packets = _box(["unreachable"] * 50, hold_s=120.0)
    _first_send(box, slot, pend, env, packets)
    assert _wait(lambda: len(box.transport.sent) >= 2)
    box.set_owner_role(False)
    assert _wait(lambda: box._m.get("owner_offer_resend_dropped_role", 0) == 1), box._m

    box, slot, pend, env, packets = _box(["unreachable"] * 50, hold_s=120.0)
    _first_send(box, slot, pend, env, packets)
    box._stop.set()
    assert _wait(lambda: box._resend_thread is None and box._unacked == {})


def test_after_an_unacknowledged_re_send_the_next_one_is_a_full_pause_away():
    # the real pause (5 s): in one second there is no re-send at all, and after a failed one the entry is not due
    box, slot, pend, env, packets = _box(["unreachable"] * 5, hold_s=120.0)
    assert L.OWNER_OFFER_RESEND_PAUSE_S >= 5.0 and L.OWNER_OFFER_RESEND_MAX <= 32
    _first_send(box, slot, pend, env, packets)
    time.sleep(1.0)
    assert len(box.transport.sent) == 1
    entry = box._unacked[0]
    box._resend_one(0, entry)                          # what the worker does when the entry is due
    assert len(box.transport.sent) == 2 and box._unacked[0] is entry
    assert entry["next_at"] - time.monotonic() > L.OWNER_OFFER_RESEND_PAUSE_S - 0.5
    box._stop.set()
