"""One reference machine strike is named in ONE record. With rounds of several fragments closing side by
side (`parallel_fragment_close`), every round that was stamped before the first of them committed named the
same pending strike: one strike became two to four, each its own round for the reputation rule, and an
honest learner was quarantined at once. Home and checker agreed on the inflated count (no divergence).

The rounds here are closed by real threads through the guard's own hooks, in the order the home's close
workers call them (begin the round, build the record with the stamp, commit, ingest)."""
from __future__ import annotations

import threading
from types import SimpleNamespace

from mesh.control.update_guards import UpdateGuardsPolicy, public_v2_production_policy
from mesh.guards.engine import TrunkUpdateGuard
from mesh.guards.recorded_ledger import STAT_REF, RecordedGuardLedger, RecordedLedgerIndex, horizon_ms


def _pol():
    return UpdateGuardsPolicy.from_sealed(public_v2_production_policy())


def _rec(ver, stats, contribs=()):
    return SimpleNamespace(version=ver, kind="UPDATE", final=False, reason="", stats=dict(stats),
                           contributors=[SimpleNamespace(node_id=n, disposition=d) for n, d in contribs])


def test_four_rounds_closing_side_by_side_name_one_strike_once():
    pol = _pol()
    guard = TrunkUpdateGuard(pol)
    guard.recorded._clock_ms = lambda: 1000
    guard._reference_rejection("7", round_id=1, reason="guard_loss_probe")
    stamped, go = threading.Barrier(4), threading.Event()
    recs: dict[int, object] = {}

    def close(g):
        guard.begin_round(g, 1)
        stats = guard.round_stamp_stats(g, 1)         # the record is built while the others are still open
        stamped.wait(timeout=20)
        go.wait(timeout=20)
        recs[g] = _rec(1, stats)
        guard.observe_replayed_record(g, recs[g])     # committed, ingested

    threads = [threading.Thread(target=close, args=(g,)) for g in range(4)]
    for t in threads:
        t.start()
    go.set()
    for t in threads:
        t.join(timeout=30)
    assert len(recs) == 4
    named = [g for g in range(4) if recs[g].stats.get(f"{STAT_REF}7")]
    assert len(named) == 1 and recs[named[0]].stats[f"{STAT_REF}7"] == 1.0
    index = RecordedLedgerIndex(pol, {g: [recs[g]] for g in range(4)})
    assert index.reference == {"7": 1}
    assert guard.recorded.pending_reference == {}


def test_the_reviewer_s_scene_two_fragments():
    pol = _pol()
    led = RecordedGuardLedger(pol, clock_ms=lambda: 1000)
    led.note_reference_strike("7")
    led.begin_round(0, 1)
    led.begin_round(1, 1)
    r0, r1 = _rec(1, led.stamp_stats(0, 1)), _rec(1, led.stamp_stats(1, 1))
    led.ingest_record(0, r0)
    led.ingest_record(1, r1)
    assert RecordedLedgerIndex(pol, {0: [r0], 1: [r1]}).reference == {"7": 1}


def test_a_strike_whose_round_did_not_commit_with_it_is_named_by_a_later_record():
    pol = _pol()
    led = RecordedGuardLedger(pol, clock_ms=lambda: 1000)
    led.note_reference_strike("7")
    led.note_reference_strike("7")
    led.begin_round(0, 1)
    assert led.stamp_stats(0, 1)[f"{STAT_REF}7"] == 2.0
    # the round is stamped again (a retried close): the same strikes, not none and not four
    led.begin_round(0, 1)
    assert led.stamp_stats(0, 1)[f"{STAT_REF}7"] == 2.0
    # version 1 is committed by a record that does not carry them (another home's, or a halt): they wait
    led.ingest_record(0, _rec(1, {"guard.t_ms": 1000.0}))
    led.begin_round(1, 1)
    r = _rec(1, led.stamp_stats(1, 1))
    assert r.stats[f"{STAT_REF}7"] == 2.0
    led.ingest_record(1, r)
    led.begin_round(0, 2)
    assert f"{STAT_REF}7" not in led.stamp_stats(0, 2) and led.pending_reference == {}
    # a strike noted while a round is open goes to the next round that is stamped
    led.note_reference_strike("8")
    assert f"{STAT_REF}8" not in led.stamp_stats(0, 2)
    led.begin_round(1, 2)
    assert led.stamp_stats(1, 2)[f"{STAT_REF}8"] == 1.0


def test_events_a_stamped_round_still_reads_are_not_dropped_when_the_ledger_time_jumps():
    """A round is stamped; before it is read, records with a much later time are ingested (an adoption
    from a home whose clock is ahead). The ledger dropped events older than the NEW time's horizon, among
    them events the stamped round reads: home and checker then disagreed on that round."""
    pol = _pol()
    hz = horizon_ms(pol)
    now = [hz + 2_000_000]
    led = RecordedGuardLedger(pol, clock_ms=lambda: now[0])
    strikes = []
    for v in range(1, 5):                                         # four counted refusals half an hour ago
        r = _rec(v, {"guard.t_ms": float(now[0] - 1_800_000 + v), **({"guard.upto.5": float(v - 1)} if v > 1 else {})},
                 [(9, "rejected:guard_norm_outlier")])
        led.ingest_record(5, r)
        strikes.append(r)
    led.begin_round(0, 1)
    stats = led.stamp_stats(0, 1)
    later = []
    for v in range(1, 65):                                        # 64 ingests reach the prune; time one hour on
        r = _rec(v, {"guard.t_ms": float(now[0] + 3_600_000 + v), **({"guard.upto.6": float(v - 1)} if v > 1 else {})})
        led.ingest_record(6, r)
        later.append(r)
    home = led.read(0, 1, "9")
    r0 = _rec(1, stats)
    checker = RecordedLedgerIndex(pol, {0: [r0], 5: strikes, 6: later}).read(0, 1, 9)
    assert checker.action != "normal"
    assert (home.weight_scale, home.quarantined, home.action) == (checker.weight_scale, checker.quarantined, checker.action)
