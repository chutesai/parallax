"""Home terminal drain against the production syncer and in-process relay."""
from collections import Counter, defaultdict, deque
from dataclasses import replace
import math
import threading
from types import SimpleNamespace

import pytest

from ops.a1 import run_syncer_home as home_mod
from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig
from mesh.runtime.canonical_root import canonical_json
from tests.runtime.test_trunk_syncer_s1a import build, loop_cfg, roster_owners, send
from tests.runtime.test_trunk_syncer_s3 import solo, _clean_env


def home_for(s):
    h = object.__new__(home_mod.Home)
    h.syncer, h.loop_cfg, h.fragments = s, s.loop_cfg, s.fragments
    h._lock = threading.RLock()
    h.cfg = SimpleNamespace(tick_s=1)
    h.records_seen = 0
    h.last_record = {}
    h.service = defaultdict(deque)
    h.close_reasons = defaultdict(Counter)
    h.recent = defaultdict(deque)
    return h


def virtual_time(monkeypatch, clock, on_sleep=lambda: None):
    def sleep(seconds):
        clock.advance(seconds)
        on_sleep()
    # Patch only the home module's reference; gRPC keeps the real clock.
    monkeypatch.setattr(home_mod, 'time', SimpleNamespace(monotonic=clock, sleep=sleep))


@pytest.fixture(params=['memory', 'direct', 'relay'])
def terminal_backend(request, tmp_path):
    if request.param == 'memory':
        yield None
        return
    if request.param == 'relay':
        yield request.getfixturevalue('solo')
        return
    # The same production RPC handlers/transport without a listening socket.
    from tests.runtime.test_trunk_lane_stage_a import _solo_servicer
    from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport, RelaySyncerTransport
    from mesh.runtime.trunk_syncer import wire
    svc = _solo_servicer(str(tmp_path / 'relay.db'))
    transports = []
    class Stub:
        def __getattr__(self, name):
            return lambda request, **kwargs: getattr(svc, name)(request, None)
    def transport(cls, **kwargs):
        t = cls(None, stub=Stub(), run_id='run', wire=wire, **kwargs)
        transports.append(t)
        return t
    backend = SimpleNamespace(
        home=lambda _: svc.trunk_home(),
        syncer=lambda _, **kwargs: transport(RelaySyncerTransport, holder_id=100, **kwargs),
        learner=lambda _, **kwargs: transport(RelayLearnerTransport, **kwargs))
    try:
        yield backend
    finally:
        for t in transports:
            t.close()
        svc.shutdown()


def real_home(solo, *, fragments=(0,), **knobs):
    if solo is None:
        s, sender, clock, _ = build(roster=roster_owners(1, 2, 3), fragments=fragments,
            lc=loop_cfg(terminal_drain=True, live_seed_roster=True, **knobs))
        s.start()
        return home_for(s), sender, clock
    solo.home('a').verify_csrc = False  # S1a's deterministic JSON lane codec
    transport = solo.syncer('a', auto_renew=False)
    s, _, clock, _ = build(roster=roster_owners(1, 2, 3), transport=transport,
                          fragments=fragments, lc=loop_cfg(terminal_drain=True,
                              live_seed_roster=True, **knobs))
    s.start()
    learners = {n: solo.learner('a', node_id=n, blocking=True) for n in (1, 2, 3)}
    class Sender:
        def push(self, env, packets):
            learners[env.node_id].send(replace(env, term=s.term), packets)
    return home_for(s), Sender(), clock


def test_open_and_inflight_tail_commit_before_final(terminal_backend, monkeypatch):
    h, sender, clock = real_home(terminal_backend, fragments=(0, 1))
    initial, tails = {}, {}
    for p in h.fragments:
        initial[p] = [send(h.syncer, sender, n, p=p) for n in (1, 2)]
    sent_initial = set()
    sent_tail = set()
    def arrivals():
        for p in h.fragments:
            version = h.syncer.head(p)[0]
            if version == 0 and p not in sent_initial and clock() >= 3:
                initial[p].append(send(h.syncer, sender, 3, p=p))
                sent_initial.add(p)
            if version == 1 and p not in sent_tail:
                tails[p] = [send(h.syncer, sender, n, p=p) for n in (1, 2, 3)]
                sent_tail.add(p)
    virtual_time(monkeypatch, clock, arrivals)
    out = h.finalize(timeout_s=1)  # FINAL timeout must not truncate the drain
    assert set(out) == {0, 1}
    for p in h.fragments:
        records = h.syncer.records(p)
        assert [r.kind for r in records] == ['UPDATE', 'UPDATE', 'NOOP']
        assert records[-1].final and records[-1].reason == 'final'
        assert not records[-1].contributors
        assert {c.offer_id for c in records[0].accepted()} == {e.offer_id for e in initial[p]}
        assert {c.offer_id for c in records[1].accepted()} == {e.offer_id for e in tails[p]}
        assert h.syncer._states[p].sealed
        assert h.syncer.metrics[f'fragment.{p}.trunk_terminal_last_update_version'] == 2
    assert h.syncer.metrics['trunk_terminal_drain_rounds'] == 4
    assert not h.syncer.metrics.get('trunk_terminal_dropped_offers', 0)
    assert h.last_record[0]['final']


@pytest.mark.parametrize('excused', [False, True])
def test_missing_member_hard_close_and_transition_exclusion(terminal_backend, monkeypatch, excused):
    h, sender, clock = real_home(terminal_backend, min_cohort=2)
    for n in (1, 2, 3):
        send(h.syncer, sender, n)
    sent_tail = False
    successor_opened = None
    def arrivals():
        nonlocal sent_tail, successor_opened
        if h.syncer.head(0)[0] == 1 and not sent_tail:
            successor_opened = h.syncer._clocks[0].opened_at
            for n in (1, 2):
                send(h.syncer, sender, n)
            if excused:
                h.syncer.note_transition(3, remaining_s=1000)
            sent_tail = True
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert [r.kind for r in h.syncer.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']
    elapsed = clock() - successor_opened
    assert elapsed == (1 if excused else 100)


def test_drain_budget_discards_open_round_without_early_update(terminal_backend, monkeypatch, caplog):
    h, sender, clock = real_home(terminal_backend, min_cohort=2, terminal_drain_wait_s=2)
    for n in (1, 2):
        send(h.syncer, sender, n)
    virtual_time(monkeypatch, clock)
    h.finalize(timeout_s=1)
    assert clock() == 2
    assert [r.kind for r in h.syncer.records(0)] == ['NOOP']
    assert h.syncer.records(0)[-1].final
    assert h.syncer.metrics['trunk_terminal_dropped_offers'] == 2
    assert h.syncer.metrics['trunk_terminal_drain_timeout'] == 1
    assert 'trunk_terminal_drain_timeout' in caplog.text


def test_budget_expiry_during_successor_discards_admitted_and_rejected(monkeypatch):
    h, sender, clock = real_home(None, min_cohort=2, terminal_drain_wait_s=3)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    sent = False
    def arrivals():
        nonlocal sent
        if s.head(0)[0] == 1 and not sent:
            for n in (1, 2):
                send(s, sender, n)
            send(s, sender, 1, digest='wrong', offer_id='rejected-tail')
            sent = True
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    records = s.records(0)
    assert clock() == 3
    assert [r.kind for r in records] == ['UPDATE', 'NOOP']
    assert records[-1].final
    assert records[-1].stats['n_admitted'] == 2
    assert records[-1].stats['n_rejected'] == 1
    assert s.metrics['trunk_terminal_dropped_offers'] == 3
    assert s._clocks[0].closed == 1  # no early successor _close_round


def test_flag_off_matches_legacy_record_bytes(monkeypatch):
    # Replay the pre-F3a Home.finalize operations with deterministic input.
    from mesh.runtime.trunk_syncer.admission import CloseDecision
    actual, transport, clock, _ = build(lc=loop_cfg(terminal_drain=False, terminal_drain_wait_s=9))
    reference, ref_transport, _, _ = build()
    for s, t in ((actual, transport), (reference, ref_transport)):
        s.start()
        for n in (1, 2, 3):
            send(s, t, n)
    virtual_time(monkeypatch, clock)
    home_for(actual).finalize()
    reference._lease_tick(0)
    reference._ingest(0)
    rc = reference._clocks[0]
    reference._close_round(0, CloseDecision('period', 3, 3, 0, 0, rc.period_s), 0)
    reference.finalize()
    assert [canonical_json(r.to_dict()) for r in actual.records(0)] == [
        canonical_json(r.to_dict()) for r in reference.records(0)]
    assert not any('terminal' in k for k in actual.metrics)
    assert not any('terminal' in k for k in actual.loop_cfg.to_dict())


def test_config_uses_loop_env_parser():
    assert not SyncerLoopConfig.from_env({}).terminal_drain
    cfg = SyncerLoopConfig.from_env({'MESH_TRUNK_TERMINAL_DRAIN': '1',
                                    'MESH_TRUNK_TERMINAL_DRAIN_WAIT_S': '4.5'})
    assert cfg.terminal_drain and cfg.terminal_drain_wait_s == 4.5
    for bad in ('-1', 'nan', 'inf', 'not-a-number'):
        with pytest.raises(ValueError):
            SyncerLoopConfig.from_env({'MESH_TRUNK_TERMINAL_DRAIN': '1',
                                       'MESH_TRUNK_TERMINAL_DRAIN_WAIT_S': bad})
        for flag in ({}, {'MESH_TRUNK_TERMINAL_DRAIN': '0'}):
            off = SyncerLoopConfig.from_env({**flag, 'MESH_TRUNK_TERMINAL_DRAIN_WAIT_S': bad})
            assert off.to_dict() == SyncerLoopConfig.from_env({}).to_dict()
    for bad in (-1, float('nan'), float('inf')):
        assert SyncerLoopConfig(terminal_drain_wait_s=bad).to_dict() == SyncerLoopConfig().to_dict()
        with pytest.raises(ValueError, match='terminal_drain_wait_s'):
            SyncerLoopConfig(terminal_drain=True, terminal_drain_wait_s=bad)


def test_uncertain_successor_commit_does_not_close_a_third_round(monkeypatch):
    h, sender, clock = real_home(None)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    tails_sent = False
    failed = False
    original = s._commit
    def commit(st, record, *args, **kwargs):
        nonlocal failed
        if record.version == 2 and not failed:
            failed = True
            sender.fail_commit = 'refuse'
        return original(st, record, *args, **kwargs)
    s._commit = commit
    def arrivals():
        nonlocal tails_sent
        if s.head(0)[0] == 1 and not tails_sent:
            for n in (1, 2, 3):
                send(s, sender, n)
            tails_sent = True
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert failed and s.metrics['trunk_commit_retry'] == 1
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']
    assert s.metrics['trunk_terminal_drain_rounds'] == 2
    assert h.records_seen == 3
    assert h.close_reasons[0] == {'UPDATE': 2, 'NOOP:final': 1}


def test_seals_each_fragment_before_later_intake_or_tick(monkeypatch):
    h, sender, clock = real_home(None, fragments=(0, 1))
    s = h.syncer
    for p in (0, 1):
        for n in (1, 2, 3):
            send(s, sender, n, p=p)
    sent = False
    def arrivals():
        nonlocal sent
        if s.head(0)[0] == 1 and not sent:
            for n in (1, 2, 3):
                send(s, sender, n, p=0)
            sent = True
        if clock() > 1:
            assert s._states[0].sealed
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']
    assert [r.kind for r in s.records(1)] == ['UPDATE', 'NOOP', 'NOOP']
    assert s.records(1)[1].stats['waited_s'] == 100


def test_unexpected_following_round_offers_are_counted(terminal_backend, monkeypatch, caplog):
    h, sender, clock = real_home(terminal_backend)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    original = s._close_round
    def close(*args, **kwargs):
        rec = original(*args, **kwargs)
        if rec.version == 2:
            for n in (1, 2, 3):
                send(s, sender, n)
        return rec
    s._close_round = close
    tails_sent = False
    def arrivals():
        nonlocal tails_sent
        if s.head(0)[0] == 1 and not tails_sent:
            for n in (1, 2, 3):
                send(s, sender, n)
            tails_sent = True
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert s.metrics['trunk_terminal_dropped_offers'] == 3
    assert 'trunk_terminal_dropped_offers fragment=0 offers=3' in caplog.text
    assert s.records(0)[-1].final


def test_no_open_round_skips_drain(monkeypatch):
    h, sender, clock = real_home(None)
    h.syncer._rounds[0] = None
    h.syncer._clocks[0].abandon()
    virtual_time(monkeypatch, clock)
    h.finalize()
    assert clock() == 0
    assert h.syncer.records(0)[-1].final
    assert not h.syncer.metrics.get('trunk_terminal_drain_rounds', 0)


def test_rejoin_excluded_member_does_not_extend_successor_wait(monkeypatch):
    from mesh.runtime.trunk_syncer.participation import Participation
    h, sender, clock = real_home(None, min_cohort=2, deadline_participation=True)
    s = h.syncer
    for n in (1, 2, 3):
        s._participation[0, n] = Participation(eligible=True, incarnation=1)
    for n in (1, 2, 3):
        send(s, sender, n)
    sent_tail = False
    def arrivals():
        nonlocal sent_tail
        if s.head(0)[0] == 1 and not sent_tail:
            s._participation[0, 3].eligible = False
            for n in (1, 2):
                send(s, sender, n)
            sent_tail = True
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert clock() == 1
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']


def test_final_retry_budget_starts_after_drain(monkeypatch):
    h, sender, clock = real_home(None)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    original = s._commit
    failed = False
    def commit(st, record, *args, **kwargs):
        nonlocal failed
        if record.final and not failed:
            failed = True
            sender.fail_commit = 'refuse'
        return original(st, record, *args, **kwargs)
    s._commit = commit
    virtual_time(monkeypatch, clock)
    h.finalize(timeout_s=2)
    assert clock() == 101  # successor hard close at 100; FINAL retry at 101
    assert h._terminal_finalize_deadline == 102
    assert h._terminal_deadline >= 100  # covers the successor's live hard close
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'NOOP', 'NOOP']
    assert s.records(0)[-1].final


def test_outer_finalize_retry_rearms_expired_final_deadline(monkeypatch):
    h, sender, clock = real_home(None)
    s = h.syncer
    s._rounds[0] = None
    s._clocks[0].abandon()
    sender.fail_commit, sender.fail_commit_persistent = 'refuse', True
    virtual_time(monkeypatch, clock)
    with pytest.raises(home_mod.HomeError, match='after drain'):
        h.finalize(timeout_s=1)
    assert s._states[0].sealed and 0 in s._inflight
    clock.advance(10)
    sender.fail_commit, sender.fail_commit_persistent = None, False
    h.finalize(timeout_s=1)
    assert 0 not in s._inflight
    assert len(s.records(0)) == 1 and s.records(0)[0].final
    assert h.last_record[0]['final']


@pytest.mark.parametrize('refused_version', [1, 2])
def test_permanent_commit_refusal_keeps_the_same_drain_phase(monkeypatch, refused_version):
    h, sender, clock = real_home(None)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    commit = sender.commit_record
    failed = False
    def refuse(record, **kwargs):
        nonlocal failed
        if record.version == refused_version and not record.final and not failed:
            failed = True
            raise ValueError('payload_mismatch')
        return commit(record, **kwargs)
    sender.commit_record = refuse
    submitted = []
    def arrivals():
        rnd = s._rounds[0]
        if rnd is not None and not any(rnd is old for old in submitted):
            submitted.append(rnd)
            for n in (1, 2, 3):
                send(s, sender, n, inc=s.roster[n].incarnation + 1,
                     offer_id=f'retry-{n}-{clock()}')
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert failed and s.metrics['trunk_commit_refused_permanent'] == 1
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']
    assert s.metrics['trunk_terminal_drain_rounds'] == 2
    assert s.records(0)[1].accepted()


@pytest.mark.parametrize('membership', ['eligible', 'rejoin', 'transition'])
def test_production_clock_tracks_live_successor_hard_close(monkeypatch, membership):
    h, sender, clock = real_home(None, min_cohort=2, deadline_participation=True,
        close_budget='period+90', close_gap_factor=0.9, anchored_due=True)
    s = h.syncer
    # Earn eligibility through real committed service, rather than changing
    # Participation by hand. Rejoin below revokes it through intake.
    for _ in range(2):
        clock.advance(s.close_gap_s() + 1)
        for n in (1, 2, 3):
            send(s, sender, n)
        assert len(s.tick()) == 1
    assert set(s._deadline_roster(0, clock())) == {1, 2, 3}
    entry_version = s.head(0)[0]
    entry_time = clock()
    for n in (1, 2):
        send(s, sender, n)
    successor = None
    decisions = []
    close = s._close_round
    def observe_close(p, decision, now, *args, **kwargs):
        decisions.append(decision)
        return close(p, decision, now, *args, **kwargs)
    s._close_round = observe_close
    def arrivals():
        nonlocal successor
        if s.head(0)[0] == entry_version + 1 and successor is None:
            successor = s._clocks[0].opened_at
            for n in (1, 2):
                send(s, sender, n)
            # A live heartbeat reports a slower step without sending for the
            # open version. At 6x, its due is beyond the 2x slow cap.
            send(s, sender, 3, version=0, step_s=48,
                 inc=2 if membership == 'rejoin' else 1)
            if membership == 'transition':
                s._ingest(clock())
                s.note_transition(3, remaining_s=1000)
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    records = s.records(0)[-3:]
    assert [r.kind for r in records] == ['UPDATE', 'UPDATE', 'NOOP']
    elapsed = clock() - successor
    if membership == 'eligible':
        assert elapsed == pytest.approx(474)  # 24 * (2 * 8) + 90
        assert clock() > entry_time + 2 * 282 + 120  # exceeds the old entry snapshot
        assert records[1].stats['period_s'] == 474
        assert records[1].stats['pending_members'] == 1
        assert records[1].stats['close_early'] == 0
    else:
        assert elapsed == math.ceil(s.close_gap_s())
        assert 3 not in s._deadline_roster(0, successor + 1)
    decision = decisions[-1]
    for stat, value in [('period_s', decision.period_s), ('grace_s', decision.grace_s),
                        ('pending_members', decision.pending),
                        ('close_early', float(decision.reason == 'early'))]:
        assert records[1].stats[stat] == value
    assert not s.metrics.get('trunk_terminal_drain_timeout', 0)


def test_all_sent_successor_inside_grace_preserves_clock_fields(monkeypatch):
    h, sender, clock = real_home(None, grace_gamma=0.5,
        close_budget='period+90', anchored_due=True)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    expected = {}
    def arrivals():
        if s.head(0)[0] == 1 and not expected:
            for n in (1, 2, 3):
                send(s, sender, n, step_s=4 if n == 1 else 12)
            s._ingest(clock())
            rc = s._clocks[0]
            assert rc.hard_close_s(s._deadline_roster(0, clock())) > rc.period_s
            expected.update(grace_s=rc.grace(), period_s=rc.period_s,
                            pending_members=0, close_early=1)
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    rec = s.records(0)[1]
    assert rec.stats['waited_s'] == 1 < expected['grace_s']
    assert {key: rec.stats[key] for key in expected} == expected


@pytest.mark.parametrize('refusal', ['retryable', 'permanent'])
def test_drain_entry_tracks_inflight_open_round(monkeypatch, refusal):
    h, sender, clock = real_home(None)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    sender.fail_commit = 'refuse'
    assert s.tick() == []
    assert s._rounds[0] is None and not s._inflight[0][0].final
    if refusal == 'permanent':
        commit = sender.commit_record
        def refuse_once(record, **kwargs):
            sender.commit_record = commit
            raise ValueError('payload_mismatch')
        sender.commit_record = refuse_once
    submitted = set()
    def arrivals():
        rnd = s._rounds[0]
        if rnd is not None and rnd.version not in submitted:
            submitted.add(rnd.version)
            for n in (1, 2, 3):
                send(s, sender, n, inc=2, offer_id=f'tail-{rnd.version}-{n}')
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']
    assert s.records(0)[-1].final
    assert s.metrics['trunk_terminal_drain_rounds'] == 2


def test_expiry_ingests_relay_queued_offers_before_final(terminal_backend, monkeypatch):
    h, sender, clock = real_home(terminal_backend, min_cohort=2, terminal_drain_wait_s=2)
    s = h.syncer
    def arrivals():
        if clock() == 2:
            for n in (1, 2):
                send(s, sender, n)
            send(s, sender, 3, digest='wrong', offer_id='expiry-rejected')
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    records = s.records(0)
    assert [r.kind for r in records] == ['NOOP']
    assert records[0].final
    assert records[0].stats['n_admitted'] == 2
    assert records[0].stats['n_rejected'] == 1
    assert s.metrics['trunk_terminal_dropped_offers'] == 3
    assert s._clocks[0].closed == 0


@pytest.mark.parametrize('hard_due', [False, True])
def test_successor_closes_respect_gap_except_at_hard_close(monkeypatch, hard_due):
    h, sender, clock = real_home(None, fragments=(0, 1), close_gap_factor=0.9,
        close_budget='100' if hard_due else '1000')
    s = h.syncer
    for p in h.fragments:
        for n in (1, 2, 3):
            send(s, sender, n, p=p)
    closes = []
    close = s._close_round
    def observe(p, decision, now, *args, **kwargs):
        rec = close(p, decision, now, *args, **kwargs)
        if rec is not None:
            closes.append((p, rec.version, now))
        return rec
    s._close_round = observe
    submitted = set()
    def arrivals():
        for p in h.fragments:
            if s.head(p)[0] == 1 and p not in submitted:
                submitted.add(p)
                if not hard_due:
                    for n in (1, 2, 3):
                        send(s, sender, n, p=p)
                else:
                    # An unrelated recent close must not postpone a hard due
                    # successor beyond its deadline.
                    s._last_close_at = clock()
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    if hard_due:
        for p in h.fragments:
            first = next(t for frag, v, t in closes if frag == p and v == 1)
            tail = next(t for frag, v, t in closes if frag == p and v == 2)
            assert tail - first == 100
    else:
        assert all(b[2] - a[2] >= s.close_gap_s() for a, b in zip(closes, closes[1:]))
        assert all([r.kind for r in s.records(p)] == ['UPDATE', 'UPDATE', 'NOOP']
                   for p in h.fragments)
    assert s._last_close_at == closes[-1][2]
    assert s._gap_cursor == sorted(h.fragments).index(closes[-1][0]) + 1


def test_run_handles_finalize_request_before_an_ordinary_tick(monkeypatch):
    h, sender, clock = real_home(None)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    h._stop, h._reload, h._finalize = (threading.Event() for _ in range(3))
    h._finalize.set()
    h.finalized = {}
    h.ticks = 0
    h.tick_s_window = deque()
    h.poll_assignment = lambda: None
    h.publish_roster_ack = lambda: None
    tick_sealed = []
    def tick():
        tick_sealed.append(s._states[0].sealed)
        h.ticks += 1
        h.tick_s_window.append(0)
        return s.tick()
    h.tick = tick
    sent_tail = False
    def arrivals():
        nonlocal sent_tail
        if s.head(0)[0] == 1 and not sent_tail:
            for n in (1, 2, 3):
                send(s, sender, n)
            sent_tail = True
    virtual_time(monkeypatch, clock, arrivals)
    assert h.run(max_ticks=1) == 0
    assert tick_sealed == [True]
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']


@pytest.mark.parametrize('reason', ['held', 'no'])
def test_lease_loss_after_snapshot_has_a_bounded_drain(monkeypatch, reason):
    h, sender, clock = real_home(None, terminal_drain_wait_s=3, lease_reacquire_max=1)
    s = h.syncer
    for n in (1, 2):
        send(s, sender, n)
    def lose():
        if not s.lease_lost:
            assert h._terminal_rounds[0][1] is s._rounds[0]
            s._lose_lease('test', clock())
            sender.not_leader = reason
    virtual_time(monkeypatch, clock, lose)
    with pytest.raises(home_mod.HomeError, match='lease terminal' if reason == 'no' else 'after drain'):
        h.finalize(timeout_s=2)
    assert clock() <= 3 + 2
    assert not s.records(0)
    if reason == 'held':
        assert not h._terminal_rounds and h._terminal_timed_out
        assert not s._lease_terminal
    else:
        assert s._lease_terminal and clock() == 1


@pytest.mark.parametrize('members', [1, 2])
def test_router_successor_keeps_snapshots_until_live_hard_close(monkeypatch, members):
    from mesh.runtime.trunk_syncer.participation import Participation
    from tests.runtime.test_router_avg import setup, offer
    from tests.runtime.test_trunk_syncer_s1a import FakeClock
    _, layout, st, sender, s = setup(monkeypatch)
    clock = FakeClock()
    s._clock = clock
    s.loop_cfg = replace(s.loop_cfg, terminal_drain=True, terminal_drain_wait_s=49,
                         deadline_participation=True, live_seed_roster=True)
    h = home_for(s)
    for n in range(4):
        s._participation[0, n] = Participation(eligible=True, incarnation=1)
        sender.push(*offer(st, layout, n, 1.))
    snapshots = []
    successor = None
    def arrivals():
        nonlocal successor
        if st.version == 1 and successor is None:
            successor = s._rounds[0]
            for n in range(4):
                s._participation[0, n].eligible = n < members
            for n in range(members):
                env, packets = offer(st, layout, n, 2., capture=2)
                snapshots.append(env.offer_id)
                sender.push(env, packets)
        if successor is not None and 25 < clock() <= 48:
            assert s._rounds[0] is successor
            assert set(s._deadline_roster(0, clock())) <= s._clocks[0].sent
            assert {a.env.offer_id for a in successor.admitted.values()} == set(snapshots)
            assert len(s.records(0)) == 1
        if members == 2 and clock() == 47:
            env, packets = offer(st, layout, 0, 3., capture=3)
            assert s.intake(env, packets, now=clock()) == 'admitted'
            snapshots[0] = env.offer_id
    closes = []
    close = s._close_round
    def observe(p, decision, now, *args, **kwargs):
        closes.append(now)
        return close(p, decision, now, *args, **kwargs)
    s._close_round = observe
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert closes[:2] == [24, 48]
    if members == 2:
        assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']
        assert {c.offer_id for c in s.records(0)[1].accepted()} == set(snapshots)
    else:
        assert s.metrics['router_avg.sub_quorum_rounds'] == 1
        assert [r.kind for r in s.records(0)] == ['UPDATE', 'NOOP']
        assert not h._terminal_timed_out
        assert clock() == 48


def test_phase_zero_retry_moves_gap_before_other_initial_close(monkeypatch):
    h, sender, clock = real_home(None, fragments=(0, 1), close_gap_factor=0.9)
    s = h.syncer
    for p in h.fragments:
        for n in (1, 2, 3):
            send(s, sender, n, p=p)
    sender.fail_commit = 'refuse'
    s._ingest(clock())
    assert not s._close_due(clock(), fragment_ids=[0]) and 0 in s._inflight
    retry_at = clock()
    closes = []
    close = s._close_round
    def observe(p, decision, now, *args, **kwargs):
        rec = close(p, decision, now, *args, **kwargs)
        if rec is not None:
            closes.append((p, rec.version, now))
        return rec
    s._close_round = observe
    virtual_time(monkeypatch, clock)
    h.finalize()
    other_initial = next(t for p, version, t in closes if p == 1 and version == 1)
    assert other_initial - retry_at >= s.close_gap_s()


def test_seal_counts_discarded_offers_once_after_lease_failure(monkeypatch):
    from mesh.runtime.trunk_syncer.syncer import SyncerError
    h, sender, clock = real_home(None)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    s._ingest(clock())
    h._terminal_last_update = {0: 0}
    finalize = s.finalize
    def lose_before_seal(*args, **kwargs):
        was_lost = s.lease_lost
        s.lease_lost = True
        try:
            return finalize(*args, **kwargs)
        finally:
            s.lease_lost = was_lost
    monkeypatch.setattr(s, 'finalize', lose_before_seal)
    for _ in range(2):
        with pytest.raises(SyncerError, match='lease_lost'):
            h._terminal_seal(0, clock())
    assert not s.metrics.get('trunk_terminal_dropped_offers', 0)
    monkeypatch.setattr(s, 'finalize', finalize)
    sender.fail_commit = 'refuse'
    with pytest.raises(SyncerError, match='in flight'):
        h._terminal_seal(0, clock())
    assert s._states[0].sealed
    assert s.metrics['trunk_terminal_dropped_offers'] == 3
    h._terminal_seal(0, clock())
    s.finalize()
    assert s.metrics['trunk_terminal_dropped_offers'] == 3


@pytest.mark.parametrize('cursor,expected', [(1, 2), (2, 2), (3, 0)])
def test_subset_close_rotation_uses_full_fragment_order(cursor, expected):
    h, sender, clock = real_home(None, fragments=(0, 1, 2), close_gap_factor=0.9)
    s = h.syncer
    for p in h.fragments:
        for n in (1, 2, 3):
            send(s, sender, n, p=p)
    s._ingest(clock())
    s._gap_cursor = cursor
    recs = s._close_due(clock(), fragment_ids=[0, 2])
    assert [r.fragment_id for r in recs] == [expected]
    assert s._gap_cursor == expected + 1


@pytest.mark.parametrize('phase', [0, 1])
@pytest.mark.parametrize('members', [0, 1])
def test_router_default_budget_seals_subquorum_round(monkeypatch, phase, members):
    from tests.runtime.test_router_avg import setup, offer
    from tests.runtime.test_trunk_syncer_s1a import FakeClock
    _, layout, st, sender, s = setup(monkeypatch)
    clock = FakeClock()
    s._clock = clock
    s.loop_cfg = replace(s.loop_cfg, terminal_drain=True, terminal_drain_wait_s=0,
                         live_seed_roster=True)
    h = home_for(s)
    for n in range(4 if phase else members):
        sender.push(*offer(st, layout, n, 1.))
    sent = False
    def arrivals():
        nonlocal sent
        # Bound even the broken implementation so the regression fails fast.
        assert clock() <= 2 * 24 + 120 + h.cfg.tick_s
        if phase and st.version == 1 and not sent:
            for n in range(members):
                sender.push(*offer(st, layout, n, 2., capture=2))
            sent = True
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert clock() == 24 * (phase + 1)
    assert s._states[0].sealed and not h._terminal_rounds
    assert [r.kind for r in s.records(0)] == ['UPDATE'] * phase + ['NOOP']
    assert s.records(0)[-1].final
    assert s._clocks[0].closed == phase + 1
    assert not h._terminal_timed_out
    closed = s._clocks[0].closed
    clock.advance(240)
    assert s.tick() == []
    assert s._clocks[0].closed == closed


def test_retry_commit_ingests_following_offers_before_seal(terminal_backend, monkeypatch):
    h, sender, clock = real_home(terminal_backend)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    publish_method = 'publish' if getattr(s.transport, 'atomic_publish', False) else 'commit_record'
    commit = getattr(s.transport, publish_method)
    refused = False
    def refuse(rec, *args, **kwargs):
        nonlocal refused
        if rec.version == 2 and not rec.final and not refused:
            refused = True
            raise RuntimeError('retryable publication failure')
        return commit(rec, *args, **kwargs)
    monkeypatch.setattr(s.transport, publish_method, refuse)
    retry = s._retry_inflight
    following = []
    def retry_with_arrivals(p, now):
        rec = retry(p, now)
        if rec is not None and rec.version == 2 and not rec.final:
            following.extend(send(s, sender, n) for n in (1, 2, 3))
        return rec
    monkeypatch.setattr(s, '_retry_inflight', retry_with_arrivals)
    sent = False
    def arrivals():
        nonlocal sent
        if s.head(0)[0] == 1 and not sent:
            for n in (1, 2, 3):
                send(s, sender, n)
            sent = True
    virtual_time(monkeypatch, clock, arrivals)
    h.finalize()
    assert refused and len(following) == 3
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']
    final = s.records(0)[-1]
    assert final.final and final.stats['n_admitted'] == 3
    assert {c.offer_id for c in final.contributors} == {e.offer_id for e in following}
    assert s.metrics['trunk_terminal_dropped_offers'] == 3


def test_empty_deadline_roster_ingests_tail_queued_during_initial_commit(terminal_backend, monkeypatch):
    from mesh.runtime.trunk_syncer.participation import Participation
    h, sender, clock = real_home(terminal_backend, deadline_participation=True)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    close = s._close_round
    tails = []
    def close_with_arrivals(*args, **kwargs):
        rec = close(*args, **kwargs)
        if rec is not None and rec.version == 1:
            for n in (1, 2, 3):
                s._participation[0, n] = Participation(eligible=False, incarnation=1)
                tails.append(send(s, sender, n))
            assert not s._deadline_roster(0, clock())
        return rec
    monkeypatch.setattr(s, '_close_round', close_with_arrivals)
    virtual_time(monkeypatch, clock)
    h.finalize()
    assert [r.kind for r in s.records(0)] == ['UPDATE', 'UPDATE', 'NOOP']
    assert {c.offer_id for c in s.records(0)[1].accepted()} == {e.offer_id for e in tails}
    assert not s.records(0)[-1].contributors
    assert not s.metrics.get('trunk_terminal_dropped_offers', 0)


def test_same_version_refusal_retarget_preserves_phase_budget_anchor(monkeypatch):
    h, sender, clock = real_home(None)
    s = h.syncer
    for n in (1, 2, 3):
        send(s, sender, n)
    original = s._rounds[0]
    anchor = s._clocks[0].opened_at
    h._terminal_rounds = {0: [0, original, s.head(0)[0], anchor]}
    h._terminal_finalize_deadline = None
    def refuse(*args, **kwargs):
        raise ValueError('payload_mismatch')
    monkeypatch.setattr(sender, 'commit_record', refuse)
    clock.advance(7)
    assert s.tick() == []
    assert s._rounds[0] is not original
    assert s._clocks[0].opened_at == 7
    h._terminal_observe_closes(discard_same_version=True)
    assert h._terminal_rounds[0] == [0, s._rounds[0], 0, anchor]
