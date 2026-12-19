"""Blocked-fragment isolation, bounded concurrency and steady page sizing."""
from types import SimpleNamespace
import threading
import time
import pytest

from mesh.runtime.trunk_syncer.learner import TrunkLearner
from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport


@pytest.mark.parametrize("last_poll", [None, -1e20], ids=["fresh-slot", "previous-poll"])
def test_stuck_poll_does_not_block_other_fragments_and_cannot_duplicate(last_poll):
    learner = TrunkLearner.__new__(TrunkLearner)
    learner.cfg = SimpleNamespace(poll_workers=2, poll_interval_s=100.)
    learner._work_lock = threading.Lock()
    learner._stop = threading.Event()
    learner._clock = time.monotonic
    learner._poll_executor = None
    learner._poll_futures = {}
    learner._poll_cursor = 0
    learner._slots = [SimpleNamespace(fragment_id=i, lock=threading.Lock(), last_poll_at=last_poll) for i in range(4)]
    learner.transport = SimpleNamespace(poll_partition=lambda fid: fid % 2)
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    visits = []
    def poll(slot):
        visits.append(slot.fragment_id)
        if slot.fragment_id == 0:
            entered.set()
            assert release.wait(5)
        if slot.fragment_id == 3:
            done.set()
        with slot.lock:
            slot.last_poll_at = time.monotonic()
        return True
    learner._poll_slot = poll
    learner._bump = lambda *args: None
    try:
        learner.process_polls_once()
        assert entered.wait(2)
        deadline = time.monotonic() + 3
        while not done.is_set() and time.monotonic() < deadline:
            learner.process_polls_once()
            assert len(learner._poll_futures) <= 2
            done.wait(.005)
        assert done.is_set(), "healthy fragments must complete before the blocked RPC returns"
        assert visits.count(0) == 1
        learner._stop.set()
        before = list(visits)
        learner.process_polls_once()
        assert visits == before
    finally:
        release.set()
        learner._poll_executor.shutdown(wait=True)


def test_steady_read_requests_one_record_without_limiting_hydrate():
    transport = RelayLearnerTransport.__new__(RelayLearnerTransport)
    calls = []
    transport.poll_records = lambda p, v, **kw: calls.append((p, v, kw)) or []
    assert transport.poll_next_record(7, 8) == []
    assert calls == [(7, 8, {"max_records": 1})]


@pytest.mark.parametrize('latency', [.02, .06])
def test_every_fragment_gets_a_turn_when_partition_rpc_exceeds_poll_interval(latency):
    learner = TrunkLearner.__new__(TrunkLearner)
    learner.cfg = SimpleNamespace(poll_workers=4, poll_interval_s=.02)
    learner._work_lock = threading.Lock()
    learner._stop = threading.Event()
    learner._clock = time.monotonic
    learner._poll_executor = None
    learner._poll_futures = {}
    learner._poll_cursor = 0
    learner._slots = [SimpleNamespace(fragment_id=i, lock=threading.Lock(), last_poll_at=None) for i in range(12)]
    learner.transport = SimpleNamespace(poll_partition=lambda p: p % 2)
    learner._bump = lambda *args: None
    release = threading.Event()
    visits = []
    def poll(slot):
        visits.append(slot.fragment_id)
        if slot.fragment_id % 2 == 0:
            assert release.wait(5)
        else:
            time.sleep(latency)
        slot.last_poll_at = time.monotonic()
        return True
    learner._poll_slot = poll
    try:
        deadline = time.monotonic() + 2
        wanted = {1, 3, 5, 7, 9, 11}
        while time.monotonic() < deadline and not wanted.issubset(visits):
            learner.process_polls_once()
            time.sleep(.002)
        assert wanted.issubset(visits)
        assert len([p for p in visits if p % 2 == 0]) == 1
    finally:
        release.set()
        learner._stop.set()
        learner._poll_executor.shutdown(wait=True)
