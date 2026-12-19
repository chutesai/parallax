"""The sealed grant retry rule: bounded, jittered retries inside a step window and one grant
asked for ahead of need, shared by the real learner's grant loop and the simulator's learner.

Before the rule a simulated learner asked for a grant on every 4th step only, so one refusal
near a grant shard leader change cost it another 40 s. These tests fail on the code before the
rule (the module, the learner's gated path and the reply hint do not exist there).
"""
from __future__ import annotations

import hashlib
import random
import threading
from collections import deque
from types import SimpleNamespace

import pytest

from mesh.data import canon_stream as cs
from mesh.data.trainer import GrpcGrantTransport, Reply
from mesh.participant import grant_retry as GR
from mesh.participant.backends.synthetic import learner as L
from mesh.wire import envelope
from mesh.wire.status import DynError, DynStatus as D

SEALED = {"canon_corpus": {"grant_runtime": {"group_commit": True}}}


# ---------------------------------------------------------------- the rule itself

def test_gate_is_the_sealed_grant_runtime_block_only():
    assert GR.enabled(SEALED)
    assert not GR.enabled(None)
    assert not GR.enabled({})
    assert not GR.enabled({"canon_corpus": {}})
    assert not GR.enabled({"canon_corpus": {"grant_runtime": None}})
    assert not GR.enabled({"open_admission": {}, "learner_tier": {}})


def test_retryable_statuses():
    for st in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.UNKNOWN_COMMIT, D.HEAD_STALE,
               D.HEAD_BELOW_FLOOR, D.REFUSED_DEADLINE, D.RELAY_BUSY, D.RATE_LIMITED, D.PENDING):
        assert GR.is_retryable(st), st
    for st in (D.REFUSED_LEAD, D.REFUSED_AUTH, D.REFUSED_REPLAY, D.REFUSED_STATE, D.REFUSED_BINDING, None):
        assert not GR.is_retryable(st), st


def test_delay_bounds_grow_and_do_not_exceed_the_ceiling():
    assert [GR.delay_bounds(n) for n in (1, 2, 3, 4)] == [(1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 16.0)]
    for n in (5, 6, 50, 10_000):
        assert GR.delay_bounds(n) == (20.0, 30.0) == (GR.STEADY_LO_S, GR.CEIL_S)
    assert (GR.MAX_ATTEMPTS_PER_WINDOW, GR.MAX_ATTEMPTS_PER_MINUTE) == (3, 7)


def test_overload_and_hinted_refusals_are_not_retried_inside_the_window():
    for st in (D.RETRY_NOT_LEADER, D.RETRY_UNAVAILABLE, D.UNKNOWN_COMMIT, D.HEAD_STALE, D.HEAD_BELOW_FLOOR):
        assert GR.retry_in_window(st) and not GR.retry_in_window(st, hint_ms=1)
    for st in (D.RELAY_BUSY, D.RATE_LIMITED, D.PENDING, D.REFUSED_DEADLINE, D.REFUSED_LEAD, None):
        assert not GR.retry_in_window(st)
    for st, hint in ((D.RELAY_BUSY, 0), (D.REFUSED_DEADLINE, 0), (D.RELAY_BUSY, 500), (D.RETRY_UNAVAILABLE, 100)):
        pol = GR.IssueRetry(random.Random(2))
        pol.note_attempt(100.0)
        wait = pol.note_refusal(100.5, st, hint, window_left_s=9.5)
        assert wait >= 9.5 and pol.due >= 110.0, (st, wait)      # no sooner than the next step
    pol = GR.IssueRetry(random.Random(2))
    assert pol.note_refusal(0.0, D.RELAY_BUSY, 25_000, window_left_s=1.0) >= 25.0
    assert pol.note_refusal(0.0, D.RELAY_BUSY, 10 ** 9) <= GR.CEIL_S              # a hint never exceeds the ceiling
    pol = GR.IssueRetry(random.Random(2))
    assert 1.0 <= pol.note_refusal(0.0, D.RETRY_NOT_LEADER, 0, window_left_s=9.5) <= 2.0   # failover: inside the window


def test_jitter_stays_in_range_and_spreads():
    pol = GR.IssueRetry(random.Random(7))
    for n in (1, 2, 3, 4, 9):
        pol.failures = n
        lo, hi = GR.delay_bounds(n)
        draws = [pol.next_delay() for _ in range(2000)]
        assert min(draws) >= lo and max(draws) <= hi
        assert max(draws) - min(draws) > 0.8 * (hi - lo)   # not a fixed delay: learners do not move in step


def _ask_forever(seed, seconds=600.0, step=10.0):
    """A caller that asks as often as the rule lets it and is always refused."""
    pol = GR.IssueRetry(random.Random(seed))
    now, sent = 0.0, []
    while now < seconds:
        if now % step < 0.005:
            pol.new_window()
        if pol.may_attempt(now):
            pol.note_attempt(now)
            sent.append(now)
            assert pol.note_refusal(now, D.RETRY_NOT_LEADER) is not None
        now = round(now + 0.01, 2)
    return pol, sent


def test_caps_hold_and_the_rate_settles_under_endless_refusal():
    for seed in range(10):
        pol, sent = _ask_forever(seed)
        for start in range(0, 600, 10):
            assert sum(1 for t in sent if start <= t < start + 10) <= GR.MAX_ATTEMPTS_PER_WINDOW
        for i, t in enumerate(sent):
            assert sum(1 for u in sent[i:] if u < t + 60.0) <= GR.MAX_ATTEMPTS_PER_MINUTE
        assert sum(1 for t in sent if t < 25.0) <= 5
        later = [t for t in sent if t >= 60.0]
        for i, t in enumerate(later):                        # after the first minute: at most 3 in any 60 s
            assert sum(1 for u in later[i:] if u < t + 60.0) <= 3, (seed, t)
        assert len(later) >= 9 * 2                           # and it does keep asking (every 20 to 30 s)


def test_non_retryable_refusal_sets_no_retry_time():
    pol = GR.IssueRetry(random.Random(1))
    pol.note_attempt(0.0)
    assert pol.note_refusal(0.0, D.REFUSED_LEAD) is None
    assert pol.due == 0.0 and pol.failures == 0


def test_asking_ahead_is_off_and_a_cadence_step_with_no_grant_asks_there():
    assert GR.ASK_AHEAD_STEPS == 0
    assert not any(GR.ask_ahead(n, 0) for n in range(0, 5))


def test_ask_ahead_is_one_step_and_only_when_holding_nothing(monkeypatch):
    monkeypatch.setattr(GR, "ASK_AHEAD_STEPS", 1)
    assert GR.ask_ahead(1, 0)
    assert not GR.ask_ahead(1, 1) and not GR.ask_ahead(2, 0) and not GR.ask_ahead(0, 0) and not GR.ask_ahead(3, 0)


# ---------------------------------------------------------------- the simulator's learner

class _Clock:
    """Stands in for the learner module's ``time``: sleeping advances it, nothing really waits."""

    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t

    def time(self):
        return self.t


class _Transport:
    """A grant transport that refuses Issue while ``refuse(now)`` says so, then grants."""

    def __init__(self, clock, refuse=lambda now: None, hint_ms=0):
        self.clock, self.refuse, self.hint_ms = clock, refuse, hint_ms
        self.issue_times, self.issue_seqs, self.completes, self.acks = [], [], [], []
        self.outstanding = set()
        self.max_outstanding = 0

    def __call__(self, method, body):
        if method == "Issue":
            self.issue_times.append(self.clock.t)
            self.issue_seqs.append(body["request_seq"])
            status = self.refuse(self.clock.t)
            if status is not None:
                return Reply(status, {}, retry_after_ms=self.hint_ms)
            rid = f"range-{body['request_seq']}"
            self.outstanding.add(rid)
            self.max_outstanding = max(self.max_outstanding, len(self.outstanding))
            return Reply(D.OK, {"range_id": rid, "range": {"visit_interval": {
                "kind": "canon_range", "member": "m", "block_indices": [0, 1], "part_tokens": [10, 10]}}})
        assert method == "Complete"
        assert body["range_id"] in self.outstanding, "completed a range that was never granted"
        self.completes.append((body["range_id"], body["part"], self.clock.t))
        if body["part"] == 1:
            self.outstanding.discard(body["range_id"])
        return Reply(D.OK, {})

    def acknowledge(self, method, body):
        self.acks.append(method)


def _learner(monkeypatch, transport, *, sealed=True, step_s=10.0, rng_seed=3):
    clock = transport.clock
    monkeypatch.setattr(L, "time", clock)
    lr = object.__new__(L.SyntheticLearner)
    lr.behavior = L.LearnerBehavior(label="t0", step_time_s=step_s, step_jitter_s=0.0, enable_corpus=False)
    lr.endpoints = SimpleNamespace(trunk_relays=("127.0.0.1:1",), canon_urls=())
    lr.telemetry = L.LearnerTelemetry(label="t0", capacity_class="spark", profile="p")
    lr.telemetry.participant_id, lr.telemetry.incarnation = "ab" * 32, 1
    lr.stop_event = threading.Event()
    lr._grant_transport, lr._grant_seq, lr._active_grants = transport, 0, deque()
    lr._reads, lr._citations, lr._did_mid_grant_crash = None, None, False
    lr._worker_t0 = lr._session_live_t0 = clock.t
    lr._grant_policy = GR.IssueRetry(random.Random(rng_seed)) if sealed else None
    lr._grant_retry_due, lr._grant_work_due, lr._session_has_grant = None, sealed, False   # as a new session sets them
    lr._maybe_heartbeat = lambda **kw: None

    def sleep(seconds):
        if seconds > 0:
            clock.t += seconds
        return False
    lr._sleep = sleep
    return lr


def _cad(n):
    return n == 1 or n % 4 == 0


def _run_steps(lr, n, *, step_s=10.0, first_step=1, check=None):
    """The grant part of the learner's step loop, as ``run`` drives it."""
    for step in range(first_step, first_step + n):
        assert not lr._sleep_step(step_s)
        lr.telemetry.steps = step
        if lr._grant_policy is not None:
            lr._grants_step_gated(_cad(step), _cad(step + 1))
        elif step == 1 or step % 4 == 0 or lr._active_grants:
            lr._exercise_grants_and_corpus()
        if check is not None:
            check(step)


def test_refused_issue_is_retried_inside_the_same_step_window(monkeypatch):
    clock = _Clock()
    t0 = clock.t
    # The shard leader is gone for the first 2.2 s after the learner's first step.
    tr = _Transport(clock, refuse=lambda now: D.RETRY_NOT_LEADER if now < t0 + 10.0 + 2.2 else None)
    lr = _learner(monkeypatch, tr)
    _run_steps(lr, 2)
    granted_at = next(t for t in tr.issue_times if t >= t0 + 12.2)
    assert granted_at - (t0 + 10.0) < 10.0, "the grant must arrive inside the first step's window"
    assert lr.telemetry.grants_completed == 1                      # used at the next step, 10 s later, not 40 s
    assert tr.completes[-1][2] <= t0 + 20.0 + 1e-6
    assert len([t for t in tr.issue_times if t < t0 + 20.0]) <= GR.MAX_ATTEMPTS_PER_WINDOW
    assert set(tr.issue_seqs) == {0}                               # the same request sequence is asked again
    g = lr.telemetry.grant_retry
    assert g["grant_issue_retries_in_window"] >= 1 and g["grant_issue_window_attempts_max"] <= GR.MAX_ATTEMPTS_PER_WINDOW
    assert g["session_first_grant_s"] and g["session_first_grant_s"][0] < 20.0


def test_before_the_rule_one_refusal_costs_forty_seconds(monkeypatch):
    """The unsealed path is unchanged: asked on step 1, refused, asked again only on step 4."""
    clock = _Clock()
    t0 = clock.t
    tr = _Transport(clock, refuse=lambda now: D.RETRY_NOT_LEADER if now < t0 + 12.2 else None)
    lr = _learner(monkeypatch, tr, sealed=False)
    _run_steps(lr, 4)
    assert tr.issue_times == [t0 + 10.0, t0 + 40.0]
    assert lr.telemetry.grants_completed == 1
    assert "grant_retry" not in lr.telemetry.summary_dict()


def test_sixteen_second_outage_bounded_requests_then_prompt_recovery(monkeypatch):
    worst_n, worst_gap = 0, 0.0
    for seed in range(40):
        clock = _Clock()
        t0 = clock.t
        end = t0 + 10.0 + 16.0
        tr = _Transport(clock, refuse=lambda now, end=end: D.RETRY_UNAVAILABLE if now < end else None)
        lr = _learner(monkeypatch, tr, rng_seed=seed)
        _run_steps(lr, 6)
        during = [t for t in tr.issue_times if t < end]
        worst_n = max(worst_n, len(during))
        granted_at = next(t for t in tr.issue_times if t >= end)
        worst_gap = max(worst_gap, granted_at - end)
        assert granted_at - (t0 + 10.0) < 40.0, seed            # sooner than the earlier 40 s penalty
        assert lr.telemetry.grants_completed >= 1
        assert lr.telemetry.grant_retry["grant_issue_minute_attempts_max"] <= GR.MAX_ATTEMPTS_PER_MINUTE
    assert worst_n <= 5                                         # at most 5 requests in a 16 s outage
    assert worst_gap <= 16.0                                    # the fifth request waits 8 to 16 s after the fourth


def test_endless_refusal_never_exceeds_the_caps_and_settles_at_three_a_minute(monkeypatch):
    clock = _Clock()
    tr = _Transport(clock, refuse=lambda now: D.RETRY_NOT_LEADER)
    lr = _learner(monkeypatch, tr)
    _run_steps(lr, 60)                                   # ten minutes of 10 s steps
    times = tr.issue_times
    for i, t in enumerate(times):
        assert sum(1 for u in times[i:] if u < t + 60.0) <= GR.MAX_ATTEMPTS_PER_MINUTE
    t0 = 1000.0
    for w in range(60):
        lo = t0 + 10.0 * (w + 1)
        assert sum(1 for t in times if lo <= t < lo + 10.0) <= GR.MAX_ATTEMPTS_PER_WINDOW
    later = [t for t in times if t >= times[0] + 60.0]
    for i, t in enumerate(later):
        assert sum(1 for u in later[i:] if u < t + 60.0) <= 3
    assert len(later) >= 16                              # it keeps asking
    assert set(tr.issue_seqs) == {0}
    assert lr.telemetry.grants_issued == 0 and not tr.completes


def test_overload_refusal_waits_for_a_later_step(monkeypatch):
    for status in (D.RELAY_BUSY, D.REFUSED_DEADLINE, D.RATE_LIMITED, D.PENDING):
        clock = _Clock()
        tr = _Transport(clock, refuse=lambda now, status=status: status)
        lr = _learner(monkeypatch, tr)
        _run_steps(lr, 12)
        gaps = [b - a for a, b in zip(tr.issue_times, tr.issue_times[1:])]
        assert min(gaps) >= 10.0 - 1e-6, status      # never again before the next step
        assert max(gaps) >= 20.0                     # and spaced by the growing wait
        assert lr.telemetry.grant_retry["grant_issue_window_attempts_max"] == 1


def test_non_retryable_refusal_waits_for_the_next_step(monkeypatch):
    clock = _Clock()
    tr = _Transport(clock, refuse=lambda now: D.REFUSED_LEAD)
    lr = _learner(monkeypatch, tr)
    _run_steps(lr, 5)
    assert tr.issue_times == [1010.0, 1020.0, 1030.0, 1040.0, 1050.0]


def test_server_hint_is_honoured_and_stops_in_window_retry(monkeypatch):
    # An overloaded relay's hint, and the generic 100 ms busy marker on RETRY_UNAVAILABLE: not
    # asked again before the next step. (A hint of 250 ms or more on a failover refusal is an
    # "ask again" hint; see the tests at the end of this file.)
    for status, hint in ((D.RELAY_BUSY, 3000), (D.RETRY_UNAVAILABLE, 100)):
        clock = _Clock()
        t0 = clock.t
        tr = _Transport(clock, refuse=lambda now, status=status: status if now < t0 + 11.0 else None, hint_ms=hint)
        lr = _learner(monkeypatch, tr)
        _run_steps(lr, 2)
        assert tr.issue_times[:2] == [t0 + 10.0, t0 + 20.0], status


def test_next_grant_is_asked_one_step_ahead_and_a_refusal_then_costs_nothing(monkeypatch):
    monkeypatch.setattr(GR, "ASK_AHEAD_STEPS", 1)   # the rule when asking ahead is switched on
    clock = _Clock()
    t0 = clock.t
    # The leader is gone from 28 s to 33 s: it covers the step before the cadence point at step 4 (40 s).
    tr = _Transport(clock, refuse=lambda now: D.RETRY_NOT_LEADER if t0 + 28.0 <= now < t0 + 33.0 else None)
    lr = _learner(monkeypatch, tr)
    _run_steps(lr, 1)
    assert lr.telemetry.grants_completed == 1 and not lr._active_grants            # used; nothing asked right after
    _run_steps(lr, 1, first_step=2)
    assert len(tr.issue_times) == 1
    _run_steps(lr, 1, first_step=3)                                                # one step ahead: asked, refused
    assert tr.issue_times[1] == t0 + 30.0 and lr.telemetry.grants_issued == 1
    _run_steps(lr, 1, first_step=4)
    assert lr.telemetry.grants_completed == 2, "the grant asked ahead and retried in the window is used at the cadence point"
    assert tr.completes[-1][2] == t0 + 40.0
    assert lr.telemetry.grant_retry["grant_prefetches"] == 1
    _run_steps(lr, 4, first_step=5)
    assert lr.telemetry.grants_completed == 3 and tr.max_outstanding == 1
    assert [c[:2] for c in tr.completes] == [(f"range-{i}", p) for i in range(3) for p in (0, 1)]
    rows = lr.telemetry.grant_traces
    assert rows[0]["reserve_hold_ms"] == 0.0 and 0.0 < rows[1]["reserve_hold_ms"] <= 10_000.0 and rows[2]["reserve_hold_ms"] == 10_000.0
    assert rows[2]["e2e_ms"] < 1000.0                                              # the hold is not counted as round trip


def test_ten_minutes_with_three_outages_issued_minus_completed_stays_at_most_one(monkeypatch):
    for seed in range(10):
        clock = _Clock()
        t0 = clock.t
        down = lambda now: any(t0 + a <= now < t0 + a + 16.0 for a in (95.0, 295.0, 495.0))
        tr = _Transport(clock, refuse=lambda now: D.RETRY_NOT_LEADER if down(now) else None)
        lr = _learner(monkeypatch, tr, rng_seed=seed)

        def check(step):
            assert 0 <= lr.telemetry.grants_issued - lr.telemetry.grants_completed <= 1, (seed, step)
            assert len(lr._active_grants) <= 1
        _run_steps(lr, 60, check=check)
        assert tr.max_outstanding == 1
        assert lr.telemetry.grants_completed >= 13                                 # 16 cadence points, 3 outages
        holds = [r["reserve_hold_ms"] for r in lr.telemetry.grant_traces]
        assert max(holds) <= 10_000.0 + 1e-6, (seed, max(holds))                   # at most one step before work starts
        assert len(tr.issue_times) <= lr.telemetry.grants_issued + 3 * 5


def test_summary_keeps_its_keys_and_adds_one(monkeypatch):
    clock = _Clock()
    lr = _learner(monkeypatch, _Transport(clock))
    before = set(L.LearnerTelemetry(label="x", capacity_class="spark", profile="p").summary_dict())
    _run_steps(lr, 4)
    after = lr.telemetry.summary_dict()
    assert before <= set(after) and set(after) - before == {"grant_retry"}
    assert {"grant_issue_attempts", "grant_issue_retries_in_window", "grant_issue_window_attempts_max",
            "grant_issue_minute_attempts_max", "grant_issue_cap_hits",
            "session_first_grant_s"} <= set(after["grant_retry"])   # "grant_prefetches" only when asking ahead is on


# ---------------------------------------------------------------- the real learner's client

class _FakeStub:
    def __init__(self, status, hint):
        self.status, self.hint = status, hint

    def Issue(self, req, timeout=5):
        return SimpleNamespace(status=int(self.status), body=b"", refusal_reason=0, retry_after_ms=self.hint)


class _FakeSigner:
    seed = hashlib.sha256(b"grant-retry-test-signer").digest()
    seq = 0

    def sign(self, method, raw, **kwargs):
        self.seq += 1
        return envelope.sign("rpc-auth", {"method": method, "sequence": self.seq,
                                          "payload_digest": hashlib.sha256(raw).digest()}, self.seed)

    def forget_reply(self, method, sequence, **kwargs):
        pass


class _FakeChannel:
    def unary_unary(self, *args, **kwargs):
        return lambda *a, **k: None


def test_real_transport_reports_head_below_floor_with_the_relay_hint():
    tr = GrpcGrantTransport(channel=_FakeChannel(), sign=_FakeSigner().sign, timeout_s=1.0)
    tr.stub = _FakeStub(D.HEAD_BELOW_FLOOR, 750)
    reply = tr("Issue", {"participant_id": "ab" * 32, "incarnation": 1, "request_seq": 0})
    assert reply.status == D.HEAD_BELOW_FLOOR and not reply.ok
    assert reply.retry_after_ms == 750
    assert GR.is_retryable(reply.status)


def _stream(client, run_object):
    s = object.__new__(cs.CanonFleetStream)
    s.pid, s.inc, s.client, s.run_object = "a" * 64, 1, client, run_object
    s.waits = []
    s._part_queue, s._metrics_lock = [], threading.Lock()
    s._stop_ev = SimpleNamespace(is_set=lambda: False, wait=lambda t: s.waits.append(t) and False)
    s.grant_retries = s.persistent_grant_alarms = 0
    s._grant_retry_initial_backoff_s, s._grant_retry_max_backoff_s = 0.01, 0.02
    s._persistent_grant_alarm_attempts, s._persistent_grant_alarm_s = 1000, 1000.0
    s._wait_training_permitted = lambda: True
    s._enqueue_grant_parts = lambda grant, allow_resume_started=False: s._part_queue.append(grant)
    s._issue_retry = GR.IssueRetry(random.Random(5)) if GR.enabled(run_object) else None
    return s


class _RefusingClient:
    """The trainer grant client as the stream sees it: refusals arrive as DynError."""
    state = {"ranges": {"held": 1}}

    def __init__(self, statuses):
        self.statuses, self.calls = list(statuses), 0

    def issue(self):
        self.calls += 1
        if self.statuses:
            raise DynError(self.statuses.pop(0), "native grant requires the original committed current head", origin="remote")
        return {"range_id": "r"}


@pytest.mark.parametrize("status", [D.HEAD_BELOW_FLOOR, D.HEAD_STALE])
def test_real_grant_loop_survives_a_relay_behind_the_committed_head(status):
    """A relay that has not yet adopted the committed head refuses the grant: the real learner's
    grant loop asks again and trains on. Under the sealed block the waits come from the shared rule."""
    for run_object in ({"max_outstanding_ranges": 2}, dict(SEALED, max_outstanding_ranges=2)):
        client = _RefusingClient([status, status])
        s = _stream(client, run_object)
        assert s._ensure_part_queue() is True
        assert client.calls == 3 and s.grant_retries == 2 and s._part_queue == [{"range_id": "r"}]
        if GR.enabled(run_object):
            assert s._issue_retry.attempts_total == 3 and s._issue_retry.failures == 0
            assert s._issue_retry.minute_attempts_max <= GR.MAX_ATTEMPTS_PER_MINUTE
            assert len(s.waits) == 2 and 1.0 <= s.waits[0] <= 2.0 and 2.0 <= s.waits[1] <= 4.0   # the rule's delays
        else:
            assert s.waits == [0.01, 0.015]                                                    # the earlier waits


def test_real_grant_loop_keeps_its_earlier_wait_for_other_refusals():
    client = _RefusingClient([D.REFUSED_LEAD])
    s = _stream(client, dict(SEALED, max_outstanding_ranges=2))
    assert s._ensure_part_queue() is True
    assert s._issue_retry.failures == 0          # REFUSED_LEAD is not the shared rule's business


# ---------------------------------------------------------------- the relay's "ask again in N ms" hint
#
# A relay that refuses a grant because it is catching up with a newer head, is not the shard
# leader, or lost a store race says when to ask again (250 to 2,000 ms). The learner obeys that
# for the first refusal of a run of refusals, inside the step window and under the same
# caps; anything else about the rule stays. Before this the rule treated every hint as overload
# and waited for the next step (10 s here, 40 s for a learner that asks every fourth step).

HINTED = (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_NOT_LEADER, D.RETRY_UNAVAILABLE)
OVERLOAD = (D.RELAY_BUSY, D.RATE_LIMITED, D.PENDING, D.REFUSED_DEADLINE)


def test_ask_again_hint_is_obeyed_inside_the_step_window():
    for st in HINTED:
        for seed in range(20):
            pol = GR.IssueRetry(random.Random(seed))
            pol.note_attempt(100.0)
            wait = pol.note_refusal(100.2, st, 500, window_left_s=9.8)
            assert 0.5 <= wait <= 0.625, (st, wait)           # at least the hint, at most a quarter more
            assert pol.due == pytest.approx(100.2 + wait)
            assert pol.may_attempt(pol.due)                   # the same window, the second of three
            assert GR.retry_in_window(st, 500)


def test_ask_again_hint_is_clamped_from_above_and_never_stalls():
    for hint in (2000, 2001, 30_000, 10 ** 9, 0xffffffff):
        pol = GR.IssueRetry(random.Random(4))
        pol.note_attempt(0.0)
        wait = pol.note_refusal(0.0, D.HEAD_BELOW_FLOOR, hint, window_left_s=9.0)
        assert 2.0 <= wait <= 2.5, (hint, wait)
    pol = GR.IssueRetry(random.Random(4))
    assert 0.25 <= pol.note_refusal(0.0, D.HEAD_STALE, 250, window_left_s=9.0) <= 0.3125


def test_zero_tiny_or_broken_hint_never_makes_the_learner_spin():
    for hint in (0, None, -1, -10 ** 9):                       # no hint: the growing wait, inside the window
        pol = GR.IssueRetry(random.Random(4))
        assert 1.0 <= pol.note_refusal(0.0, D.HEAD_BELOW_FLOOR, hint, window_left_s=9.0) <= 2.0, hint
    for hint in (1, 100, 249):                                 # below the floor: the relay's busy marker
        pol = GR.IssueRetry(random.Random(4))
        assert pol.note_refusal(0.0, D.RETRY_UNAVAILABLE, hint, window_left_s=9.0) >= 9.0, hint
        assert not GR.retry_in_window(D.RETRY_UNAVAILABLE, hint)
    for bad in ("soon", object(), float("nan"), float("inf"), [500]):
        pol = GR.IssueRetry(random.Random(4))
        wait = pol.note_refusal(0.0, D.HEAD_BELOW_FLOOR, bad, window_left_s=9.0)
        assert 1.0 <= wait <= 2.5, (bad, wait)


def test_overload_statuses_are_never_asked_again_inside_the_window_whatever_the_hint():
    for st in OVERLOAD:
        for hint in (0, 250, 500, 2000, 10 ** 9):
            pol = GR.IssueRetry(random.Random(2))
            pol.note_attempt(100.0)
            wait = pol.note_refusal(100.5, st, hint, window_left_s=9.5)
            assert 9.5 <= wait <= GR.CEIL_S, (st, hint, wait)
            assert not GR.retry_in_window(st, hint)


def test_only_the_first_refusal_of_a_run_takes_the_hint_then_the_wait_grows():
    pol = GR.IssueRetry(random.Random(9))
    waits = [pol.note_refusal(0.0, D.RETRY_NOT_LEADER, 500) for _ in range(7)]
    assert 0.5 <= waits[0] <= 0.625, waits
    for w, (lo, hi) in zip(waits[1:], [(1, 2), (2, 4), (4, 8), (8, 16), (20, 30), (20, 30)]):
        assert lo <= w <= hi, waits
    pol.note_success()                                         # a grant ends the run of refusals
    assert 0.5 <= pol.note_refusal(0.0, D.RETRY_NOT_LEADER, 500) <= 0.625
    # a hint longer than the growing wait is still a lower bound
    pol = GR.IssueRetry(random.Random(9))
    waits = [pol.note_refusal(0.0, D.HEAD_BELOW_FLOOR, 2000) for _ in range(3)]
    assert all(2.0 <= w <= 2.5 for w in waits), waits


def _ask_forever_hinted(seed, hint_ms, status=D.HEAD_BELOW_FLOOR, seconds=600.0, step=10.0):
    pol = GR.IssueRetry(random.Random(seed))
    now, sent = 0.0, []
    while now < seconds:
        if now % step < 0.005:
            pol.new_window()
        if pol.may_attempt(now):
            pol.note_attempt(now)
            sent.append(now)
            assert pol.note_refusal(now, status, hint_ms, window_left_s=step - now % step) is not None
        now = round(now + 0.01, 2)
    return pol, sent


def test_caps_hold_under_endless_hinted_refusals_even_from_a_hostile_relay():
    for hint in (250, 500, 2000, 10 ** 9, 0, 1):
        for seed in range(4):
            pol, sent = _ask_forever_hinted(seed, hint)
            for start in range(0, 600, 10):
                assert sum(1 for t in sent if start <= t < start + 10) <= 3, (hint, seed, start)
            for i, t in enumerate(sent):
                assert sum(1 for u in sent[i:] if u < t + 60.0) <= 7, (hint, seed, t)
            later = [t for t in sent if t >= 60.0]
            for i, t in enumerate(later):                    # after the first minute: at most 3 in any 60 s
                assert sum(1 for u in later[i:] if u < t + 60.0) <= 3, (hint, seed, t)
            assert len(later) >= 9, (hint, seed)             # it does not stall either
            assert pol.window_attempts_max <= 3 and pol.minute_attempts_max <= 7


def test_relay_catching_up_costs_the_learner_about_a_second_not_a_step(monkeypatch):
    """A relay behind the committed head refuses with a 500 ms hint: the learner holds its grant
    within 3 s of first asking, with at most three requests, for any lag up to 1.5 s."""
    for seed, lag in [(s, l) for s in range(20) for l in (0.3, 0.8, 1.2, 1.5)]:
        clock = _Clock()
        t0 = clock.t
        tr = _Transport(clock, refuse=lambda now, lag=lag: D.HEAD_BELOW_FLOOR if now < t0 + 10.0 + lag else None,
                        hint_ms=500)
        lr = _learner(monkeypatch, tr, rng_seed=seed)
        _run_steps(lr, 2)
        granted_at = next(t for t in tr.issue_times if t >= t0 + 10.0 + lag)
        assert granted_at - (t0 + 10.0) <= 3.0, (seed, lag, tr.issue_times)
        if lag <= 0.5:
            assert granted_at - (t0 + 10.0) <= 0.625, (seed, lag, tr.issue_times)
        assert len(tr.issue_times) <= 3 and set(tr.issue_seqs) == {0}
        assert lr.telemetry.grants_completed == 1
        assert lr.telemetry.grant_retry["grant_issue_window_attempts_max"] <= 3


def test_sixteen_second_leader_change_with_hints_is_no_slower_and_no_louder(monkeypatch):
    for seed in range(40):
        clock = _Clock()
        t0 = clock.t
        end = t0 + 10.0 + 16.0
        tr = _Transport(clock, refuse=lambda now, end=end: D.RETRY_NOT_LEADER if now < end else None, hint_ms=1000)
        lr = _learner(monkeypatch, tr, rng_seed=seed)
        _run_steps(lr, 6)
        during = [t for t in tr.issue_times if t < end]
        granted_at = next(t for t in tr.issue_times if t >= end)
        assert len(during) <= 6, (seed, during)
        assert granted_at - end <= 16.0, (seed, tr.issue_times)
        assert lr.telemetry.grant_retry["grant_issue_minute_attempts_max"] <= 7
        assert lr.telemetry.grant_retry["grant_issue_window_attempts_max"] <= 3


def test_overloaded_relay_with_a_hint_is_still_left_alone_until_a_later_step(monkeypatch):
    for status in OVERLOAD:
        clock = _Clock()
        tr = _Transport(clock, refuse=lambda now, status=status: status, hint_ms=500)
        lr = _learner(monkeypatch, tr)
        _run_steps(lr, 12)
        gaps = [b - a for a, b in zip(tr.issue_times, tr.issue_times[1:])]
        assert min(gaps) >= 10.0 - 1e-6, status
        assert lr.telemetry.grant_retry["grant_issue_window_attempts_max"] == 1


def test_without_the_sealed_block_a_hint_changes_nothing_for_the_simulated_learner(monkeypatch):
    clock = _Clock()
    t0 = clock.t
    tr = _Transport(clock, refuse=lambda now: D.HEAD_BELOW_FLOOR if now < t0 + 11.2 else None, hint_ms=500)
    lr = _learner(monkeypatch, tr, sealed=False)
    _run_steps(lr, 4)
    assert tr.issue_times == [t0 + 10.0, t0 + 40.0]
    assert "grant_retry" not in lr.telemetry.summary_dict()


class _HintingClient(_RefusingClient):
    """Refusals as the trainer grant client raises them: the relay's hint rides on the error."""

    def __init__(self, statuses, hint_ms):
        super().__init__(statuses)
        self.hint_ms = hint_ms

    def issue(self):
        self.calls += 1
        if self.statuses:
            exc = DynError(self.statuses.pop(0), "relay is catching up", origin="remote")
            exc.retry_after_ms = self.hint_ms
            raise exc
        return {"range_id": "r"}


@pytest.mark.parametrize("status", HINTED)
def test_real_grant_loop_obeys_the_hint_under_the_sealed_block_only(status):
    for run_object in ({"max_outstanding_ranges": 2}, dict(SEALED, max_outstanding_ranges=2)):
        client = _HintingClient([status, status, status], 500)
        s = _stream(client, run_object)
        assert s._ensure_part_queue() is True
        assert client.calls == 4 and s._part_queue == [{"range_id": "r"}]
        if GR.enabled(run_object):
            assert len(s.waits) == 3
            assert 0.5 <= s.waits[0] <= 0.625, s.waits                      # the hint, once
            assert 1.0 <= s.waits[1] <= 2.0 and 2.0 <= s.waits[2] <= 4.0, s.waits   # then the growing wait
            assert s._issue_retry.minute_attempts_max <= 7
        else:
            assert s.waits == [0.01, 0.015, 0.0225] or s.waits == pytest.approx([0.01, 0.015, 0.02])


def test_real_grant_loop_clamps_a_hostile_hint():
    client = _HintingClient([D.HEAD_BELOW_FLOOR], 10 ** 9)
    s = _stream(client, dict(SEALED, max_outstanding_ranges=2))
    assert s._ensure_part_queue() is True
    assert len(s.waits) == 1 and 2.0 <= s.waits[0] <= 2.5
    client = _HintingClient([D.RELAY_BUSY], 10 ** 9)
    s = _stream(client, dict(SEALED, max_outstanding_ranges=2))
    assert s._ensure_part_queue() is True
    assert len(s.waits) == 1 and s.waits[0] <= GR.CEIL_S
